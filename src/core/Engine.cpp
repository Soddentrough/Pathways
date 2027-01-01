#include "core/Engine.hpp"
#include "vulkan/GpuDebugLabel.hpp"
#include "core/Logger.hpp"
#include "rt/FfxSdkRuntime.hpp"
#include "ui/GuiManager.hpp"
#include "mgpu/MultiGpuManager.hpp"
#include "scene/GltfLoader.hpp"
#include "scene/UsdLoader.hpp"
#include "scene/LightTree.hpp"
#include "scene/Material.hpp"
#include "scene/EnvMapImportance.hpp"
#include "video/VideoBillboardManager.hpp"
#include "scene/SceneGeometryPipeline.hpp"
#include <glm/detail/type_half.hpp>
#include <glm/gtc/packing.hpp>

#include <fstream>
#include <filesystem>
#include <format>
#include <numeric>
#include <algorithm>
#include <thread>
#include <bit>
#include <cmath>
#include <cstring>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#endif
#ifdef __linux__
    #include <sys/utsname.h>
#endif

namespace pathways {

namespace {
inline float halfToFloat(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h & 0x7C00u) >> 10;
    uint32_t mant = (h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    }
    exp = exp + (127 - 15);
    mant = mant << 13;
    return std::bit_cast<float>(sign | (exp << 23) | mant);
}
} // namespace

Engine::Engine(const Config& config) : m_config(config) {
    m_startTime = std::chrono::high_resolution_clock::now();
    m_lastFrameTime = m_startTime;
    m_lastLogTime = std::chrono::steady_clock::now();

    Logger::info("Initializing Pathways Engine...");

    // Point instancing environment variable overrides
    if (const char* envDensity = std::getenv("PATHWAYS_INSTANCE_DENSITY")) {
        m_config.instance_density = std::clamp(std::stof(envDensity), 0.0f, 1.0f);
    }
    if (const char* envCull = std::getenv("PATHWAYS_CULL_DISTANCE")) {
        m_config.cull_distance = std::max(0.0f, std::stof(envCull));
    }
    if (m_config.instance_density < 0.999f || m_config.cull_distance > 0.0f) {
        Logger::info("Point Instancing Configuration: instance-density={:.2f}, cull-distance={:.1f}m",
                     m_config.instance_density, m_config.cull_distance);
    }
    m_window = std::make_unique<Window>(m_config);

    if (!m_config.headless) {
        m_config.width = m_window->getWidth();
        m_config.height = m_window->getHeight();
    }

    if (!m_config.headless) {
        m_window->setResizeCallback([this](uint32_t w, uint32_t h) {
            onResize(w, h);
        });
        m_window->setHdrStateCallback([this]() {
            onResize(m_config.width, m_config.height, true);
        });
    }

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (!m_config.headless) {
        // Create surface before context physical device selection
        // Create temporary instance or pass window to context
        // In our architecture, context creates instance then window creates surface
    }

    m_context = std::make_unique<VulkanContext>(m_config, VK_NULL_HANDLE, "Primary GPU / Display");

    {
        const bool fsr3Supported = m_context &&
                                   FfxSdkRuntime::instance().isUpscalerVersionSupported(
                                       m_context->getPhysicalDevice(), m_context->getDevice(), 3u);
        const bool fsr4Supported = m_context && m_context->supportsFsr4() &&
                                   FfxSdkRuntime::instance().isUpscalerVersionSupported(
                                       m_context->getPhysicalDevice(), m_context->getDevice(), 4u);
        if (m_config.upscaler_mode == UpscalerMode::FSR) {
            if (m_config.fsr_version == FsrVersion::Fsr4 && !fsr4Supported) {
                Logger::error("FSR 4.1 ML cannot be enabled on this device/runtime (requires FP8/INT8 Cooperative Matrix + native Vulkan FSR 4 provider); disabling upscaling.");
                m_config.upscaler_mode = UpscalerMode::None;
                m_config.render_scale = 1.0f;
                m_config.render_width = 0;
                m_config.render_height = 0;
            } else if (m_config.fsr_version == FsrVersion::Fsr3 && !fsr3Supported) {
                Logger::error("FSR 3.1 cannot be enabled on this device/runtime (requires amd_fidelityfx_upscaler_vk); disabling upscaling.");
                m_config.upscaler_mode = UpscalerMode::None;
                m_config.render_scale = 1.0f;
                m_config.render_width = 0;
                m_config.render_height = 0;
            } else if (m_config.fsr_version == FsrVersion::Auto) {
                if (fsr4Supported) {
                    m_config.fsr_version = FsrVersion::Fsr4;
                } else if (fsr3Supported) {
                    m_config.fsr_version = FsrVersion::Fsr3;
                } else {
                    Logger::error("No FidelityFX Super Resolution version is supported on this device/runtime; disabling upscaling.");
                    m_config.upscaler_mode = UpscalerMode::None;
                    m_config.render_scale = 1.0f;
                    m_config.render_width = 0;
                    m_config.render_height = 0;
                }
            }
        } else if (m_config.upscaler_mode == UpscalerMode::Upways &&
                   (!m_context || !m_context->supportsUpways())) {
            Logger::error("Upways Super-Resolution requires Wave32 VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integerDotProduct (DP4a); disabling upscaling.");
            m_config.upscaler_mode = UpscalerMode::None;
            m_config.render_scale = 1.0f;
            m_config.render_width = 0;
            m_config.render_height = 0;
        }
        m_config.upways_superres = (m_config.upscaler_mode == UpscalerMode::Upways);

        if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
            if (!FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::Denoiser)) {
                Logger::error("AMD FSR Ray Regeneration cannot be enabled (amd_fidelityfx_denoiser_vk is not available); disabling denoiser.");
                m_config.denoiser_mode = DenoiserMode::None;
            }
        } else if (m_config.denoiser_mode == DenoiserMode::Upways &&
                   (!m_context || !m_context->supportsUpways())) {
            Logger::error("Upways Neural Denoiser requires Wave32 VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integerDotProduct (DP4a); disabling denoiser.");
            m_config.denoiser_mode = DenoiserMode::None;
        }

        if (m_config.nrc_backend == NrcBackend::FfxRadianceCache) {
            if (!FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::RadianceCache)) {
                if (m_config.enable_nrc) {
                    Logger::error("AMD FSR Radiance Cache cannot be enabled (amd_fidelityfx_radiancecache_vk is not available); disabling NRC.");
                    m_config.enable_nrc = false;
                }
                m_config.nrc_backend = NrcBackend::Auto;
            }
        }
        if (m_config.enable_nrc && m_config.nrc_backend != NrcBackend::FfxRadianceCache &&
            (!m_context || !m_context->supportsNrcWmma())) {
            Logger::error("Neural Radiance Caching (NRC) requires Wave32 VK_KHR_cooperative_matrix FP16 WMMA; disabling NRC.");
            m_config.enable_nrc = false;
        }
    }

    m_presentation = std::make_unique<PresentationManager>(
        m_window.get(), m_context.get(), m_config, MAX_FRAMES_IN_FLIGHT
    );
    syncPresentationPointers();

    float aspect = static_cast<float>(m_config.width) / static_cast<float>(m_config.height);
    m_camera = std::make_unique<Camera>(
        glm::vec3(0.0f, 1.0f, 3.4f),
        glm::vec3(0.0f, 1.0f, 0.0f),
        45.0f,
        aspect
    );
    m_camera->setAspect(aspect);
    m_camera->setDynamicScaling(m_config.adaptive_speed);

    initVulkan();
    m_videoBillboard = std::make_unique<VideoBillboardManager>();
    initScene();


    if (!m_config.camera_path.empty()) {
        m_cameraPath = CameraPath::loadFromFile(m_config.camera_path);
        if (m_cameraPath && m_cameraPath->isValid()) {
            Logger::info("Initialized CameraPath trajectory: '{}' ({} keyframes, {:.2f}s duration, loop: {})",
                         m_cameraPath->getName(), m_cameraPath->getKeyframeCount(),
                         m_cameraPath->getDuration(), (m_config.camera_path_loop || m_cameraPath->isLoop()));
            CameraSample initSample = m_cameraPath->evaluate(0.0f, m_config.camera_path_loop);
            m_camera->lookAt(initSample.position, initSample.target, initSample.up);
            if (initSample.fov > 1.0f && initSample.fov < 170.0f) {
                m_camera->setFov(initSample.fov);
            }
        } else {
            Logger::error("Failed to load valid CameraPath from: {}", m_config.camera_path);
        }
    }
    auto physicalDevices = VulkanContext::enumeratePhysicalDevices(m_context->getInstance());
    uint32_t hwDeviceCount = 0;
    for (auto pd : physicalDevices) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU) {
            hwDeviceCount++;
        }
    }
    if (isOpenWorldActive() && m_config.mgpu_mode != MultiGpuMode::Off) {
        Logger::info("Open-World Streaming mode active; forcing Single-GPU execution.");
        m_config.mgpu_mode = MultiGpuMode::Off;
    }
    if (!isOpenWorldActive() && hwDeviceCount >= 2 && (!m_config.headless || m_config.mgpu_mode != MultiGpuMode::Off || m_config.benchmark)) {
        const SceneData& mgrScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
        m_mgpu = std::make_unique<MultiGpuManager>(m_config, m_context.get(), mgrScene);
    }
    initPipelines();
    // Pre-cache true geometric divergent area ratio while host triangles are still resident,
    // then immediately reclaim host triangles & uncompressed texture pixel buffers.
    if (m_sceneManager) {
        m_sceneManager->reclaimHostMemory();
    }
    initSyncObjects();
    initQueryPool();

    if (!m_config.headless && m_swapchain) {
        m_gui = std::make_unique<GuiManager>(
            m_window->getSDLWindow(),
            m_context->getInstance(),
            m_context->getPhysicalDevice(),
            m_context->getDevice(),
            m_context->getGraphicsQueueFamily(),
            m_context->getGraphicsQueue(),
            m_swapchain->getFormat(),
            2,
            m_swapchain->getImageCount(),
            m_swapchain->getHdrMode(),
            getEffectiveHdrPaperWhiteNits()
        );

        m_window->setEventCallback([this](const SDL_Event& e) -> bool {
            return handleEvent(e);
        });
    }

    m_inputController = std::make_unique<InputController>(m_window.get(), m_gui.get(), m_config);
    m_inputController->setCamera(m_camera.get());
    m_inputController->setSceneTarget(m_sceneData.centralTarget, m_sceneData.focalRadius);
    const bool initialCoasterTether = m_sceneData.isMineshaftCoaster && !m_config.camera_pos.has_value();
    m_inputController->setCoasterScene(m_sceneData.isMineshaftCoaster, initialCoasterTether);
    m_coasterWasTethered = initialCoasterTether;
    m_inputController->setFullscreenToggleCallback([this]() {
        m_pendingToggleFullscreen = true;
    });
    m_inputController->setScreenshotCallback([this]() {
        m_pendingScreenshot = true;
    });
    m_inputController->setGuiToggleCallback([this]() {
        m_config.enable_gui = !m_config.enable_gui;
        Logger::info("GUI Overlay: {}", m_config.enable_gui ? "ENABLED" : "DISABLED");
        if (m_inputController) {
            m_inputController->syncGuiVisibility(m_config.enable_gui);
        }
    });
    m_inputController->setNextSceneCallback([this]() {
        cycleScene(1);
    });
    m_inputController->setPrevSceneCallback([this]() {
        cycleScene(-1);
    });
    m_inputController->setNextUpwaysModelCallback([this]() {
        cycleUpwaysModel(1);
    });
    m_inputController->setPrevUpwaysModelCallback([this]() {
        cycleUpwaysModel(-1);
    });
    m_inputController->setFlipUpwaysModelABCallback([this]() {
        flipUpwaysModelAB();
    });
    m_inputController->setSaveStaticCameraCallback([this]() {
        if (!m_camera) return;
        std::string curPath = m_sceneManager ? m_sceneManager->getCurrentScenePath() : m_config.scene_path;
        m_authoringPreset.sceneKey = SceneCameraPresets::canonicalSceneKey(curPath);
        m_authoringPreset.staticCam.valid = true;
        m_authoringPreset.staticCam.position = m_camera->getPosition();
        float dist = std::max(m_camera->getCurrentTargetDistance(), 0.5f);
        m_authoringPreset.staticCam.target = m_camera->getPosition() + m_camera->getFront() * dist;
        m_authoringPreset.staticCam.up = glm::vec3(0.0f, 1.0f, 0.0f);
        m_authoringPreset.staticCam.fov = m_camera->getFov();
        Logger::info("Authored static camera for '{}' at pos=({:.3f},{:.3f},{:.3f}), target=({:.3f},{:.3f},{:.3f}), fov={:.1f}",
                     m_authoringPreset.sceneKey,
                     m_authoringPreset.staticCam.position.x, m_authoringPreset.staticCam.position.y, m_authoringPreset.staticCam.position.z,
                     m_authoringPreset.staticCam.target.x, m_authoringPreset.staticCam.target.y, m_authoringPreset.staticCam.target.z,
                     m_authoringPreset.staticCam.fov);
    });
    m_inputController->setAddDemoKeyframeCallback([this]() {
        if (!m_camera) return;
        std::string curPath = m_sceneManager ? m_sceneManager->getCurrentScenePath() : m_config.scene_path;
        m_authoringPreset.sceneKey = SceneCameraPresets::canonicalSceneKey(curPath);
        if (!m_authoringPreset.demoCam.path) {
            m_authoringPreset.demoCam.path = std::make_unique<CameraPath>(m_authoringPreset.sceneKey + "_demo", PathInterpolation::CatmullRom);
            m_authoringPreset.demoCam.path->setLoop(true);
        }
        float nextT = m_authoringPreset.demoCam.path->getKeyframeCount() == 0
            ? 0.0f
            : (m_authoringPreset.demoCam.path->getEndTime() + 4.0f);
        float dist = std::max(m_camera->getCurrentTargetDistance(), 0.5f);
        CameraKeyframe kf{};
        kf.time = nextT;
        kf.position = m_camera->getPosition();
        kf.target = m_camera->getPosition() + m_camera->getFront() * dist;
        kf.up = glm::vec3(0.0f, 1.0f, 0.0f);
        kf.fov = m_camera->getFov();
        m_authoringPreset.demoCam.path->addKeyframe(kf);
        m_authoringPreset.demoCam.valid = true;
        m_authoringPreset.demoCam.mode = DemoCameraMode::Path;
        Logger::info("Added demo keyframe #{} (t={:.1f}s) for '{}'. Press Shift+F8 to save.",
                     m_authoringPreset.demoCam.path->getKeyframeCount(), nextT, m_authoringPreset.sceneKey);
    });
    m_inputController->setWriteCameraPresetCallback([this]() {
        std::string curPath = m_sceneManager ? m_sceneManager->getCurrentScenePath() : m_config.scene_path;
        std::filesystem::path scenesDir = m_sceneManager ? m_sceneManager->getScenesDir() : std::filesystem::path("scenes");
        m_authoringPreset.sceneKey = SceneCameraPresets::canonicalSceneKey(curPath);
        std::filesystem::path outPath = SceneCameraPresets::defaultSidecarWritePath(curPath, scenesDir);
        if (SceneCameraPresets::saveSidecar(outPath.string(), m_authoringPreset)) {
            if (m_config.demo_camera && m_authoringPreset.demoCam.path && m_authoringPreset.demoCam.path->isValid()) {
                initDemoCameraForActiveScene(curPath);
            }
        }
    });
    if (!m_config.headless && m_swapchain) {
        m_inputController->init();
        m_inputController->setRailCameraActive(initialCoasterTether);
        if (!m_config.enable_gui) {
            m_inputController->syncGuiVisibility(false);
        }
    }

    m_hwMonitor = std::make_unique<HwMonitor>(m_context.get(), [this]() -> VulkanContext* {
        return (m_mgpu && m_mgpu->getSecondaryContext()) ? m_mgpu->getSecondaryContext() : nullptr;
    });
    m_hwMonitor->start();

    m_trainingCapture = std::make_unique<TrainingCaptureManager>(this);
    m_telemetryReporter = std::make_unique<TelemetryReporter>(this);

    m_lastRenderScale = m_config.render_scale;
    m_lastUpscalerMode = m_config.upscaler_mode;
    m_lastDenoiserMode = m_config.denoiser_mode;
    m_lastFsrVersion = m_config.fsr_version;
    m_lastUpwaysModel = m_config.upways_model;
    m_lastUpwaysPrecision = m_config.upways_precision;
    m_lastUpwaysWeightsPath = m_config.upways_weights_path;
    if (m_config.render_scale < 0.999f) {
        m_lastAbUpscaleScale = m_config.render_scale;
    }
    rebuildCompareCatalog();
    m_currentAbState = captureAbModelState();
    m_hasCurrentAbState = true;
    m_lastTileSize = m_config.tile_size;
    m_lastBatchCount = m_config.batch_count;
    m_lastBatchPixels = m_config.batch_pixels;
    m_dynamicWavefrontBounces = m_config.max_bounces;

    // Initialize Dynamic Quality Governor
    GovernorConfig govCfg{};
    govCfg.targetFps = m_config.target_fps;
    govCfg.enabled = m_config.adaptive_spp;
    govCfg.minSpp = m_config.min_spp;
    govCfg.maxSpp = m_config.max_spp;
    govCfg.minBounces = m_config.min_bounces;
    govCfg.maxBounces = m_config.max_dynamic_bounces;
    m_governor = std::make_unique<QualityGovernor>(govCfg);
    if (m_config.target_fps > 0) {
        if (m_config.adaptive_spp && m_governor->getState().active) {
            Logger::info("Dynamic Quality Governor ACTIVE: Target {} FPS (Budget: {:.2f} ms), SPP Range [{}..{}], Bounces [{}..{}]",
                         m_config.target_fps, 1000.0f / static_cast<float>(m_config.target_fps),
                         m_config.min_spp, m_config.max_spp, m_config.min_bounces, m_config.max_dynamic_bounces);
        } else {
            Logger::info("Frame Rate Limiter ACTIVE: Target {} FPS (Budget: {:.2f} ms)",
                         m_config.target_fps, 1000.0f / static_cast<float>(m_config.target_fps));
        }
    }

    if (m_window && !m_config.headless) {
        m_window->show();
    }

    Logger::info("Pathways Engine initialization complete. Ready to render.");
}

Engine::~Engine() {
    Logger::info("Shutting down Pathways Engine...");
    if (m_pendingScreenshotFuture.valid()) {
        m_pendingScreenshotFuture.wait();
    }
    if (m_hwMonitor) {
        m_hwMonitor->stop();
    }
    VkDevice device = m_context->getDevice();
    vkDeviceWaitIdle(device);

    if (m_worldStreamer) {
        m_worldStreamer->shutdown(static_cast<uint64_t>(m_totalFramesRendered) + 100ull);
        m_worldStreamer.reset();
    }
    if (m_asyncAsManager) {
        m_asyncAsManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_sceneAsManager) {
        m_sceneAsManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_asyncTransferManager) {
        m_asyncTransferManager->waitIdle();
    }
    if (m_transferManager) {
        m_transferManager->waitIdle();
    }

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        if (m_rtCompleteSemaphores[i]) vkDestroySemaphore(device, m_rtCompleteSemaphores[i], nullptr);
    }
    m_mgpuCoordinator.reset();
    syncMgpuCoordinatorPointers();
    m_geometryPipeline.reset();
    if (m_commandPool) vkDestroyCommandPool(device, m_commandPool, nullptr);

    if (m_queryPool) vkDestroyQueryPool(device, m_queryPool, nullptr);

    m_rtOrchestrator.reset();
    syncRayTracingPointers();
    destroyGBufferResources();
    m_denoiser.reset();
    m_reblurDenoiser.reset();
    m_liveHrGuidePass.reset();
    m_superResolution.reset();
    m_causticsPipeline.reset();
    m_renderTargets.reset();
    syncRenderTargetPointers();
    m_postProcess.reset();
    m_telemetryReporter.reset();

    m_descriptorManager.reset();
    syncDescriptorPointers();

    m_deformBlasPipeline.reset();
    m_openWorldDeformInstances.clear();
    m_openWorldDeformMeshes.clear();
    m_worldStreamer.reset();
    m_dynamicScene.reset();
    m_worldSectorSource.reset();

    m_tlasUpdatePipeline.reset();
    m_openWorldProxyTlasUpdate.reset();
    m_openWorldDynamicTlasUpdate.reset();
    m_spatialLightGrid.reset();
    m_tetCageRuntime.reset();
    m_windSim.reset();

    m_asyncAsManager.reset();
    m_sceneAsManager.reset();
    m_asManager = nullptr;
    m_tlas = nullptr;
    m_instanceBuffer = nullptr;

    m_videoBillboard.reset();
    m_sceneManager.reset();
    syncScenePointers();
    m_sceneEnvironment.reset();
    syncEnvironmentPointers();

    m_descriptorHeap.reset();
    m_asyncTransferManager.reset();
    m_transferManager.reset();
    m_samplerCache.reset();
    if (m_deletionQueue) {
        m_deletionQueue->flushAll();
        m_deletionQueue.reset();
    }

    m_gui.reset();
    m_presentation.reset();
    syncPresentationPointers();
}

void Engine::syncDescriptorPointers() {
    if (m_descriptorManager) {
        m_descriptorPool = m_descriptorManager->getPool();
        m_secTransferBuffer = m_descriptorManager->getSecTransferBuffer();
    } else {
        m_descriptorPool = VK_NULL_HANDLE;
        m_secTransferBuffer = nullptr;
    }
}

void Engine::syncMgpuCoordinatorPointers() {
    if (m_mgpuCoordinator) {
        m_asyncComputeCommandPool = m_mgpuCoordinator->getAsyncComputeCommandPool();
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            m_mergeCommandBuffers[i] = m_mgpuCoordinator->getMergeCommandBuffer(i);
            m_mergeCompleteSemaphores[i] = m_mgpuCoordinator->getMergeCompleteSemaphore(i);
        }
    } else {
        m_asyncComputeCommandPool = VK_NULL_HANDLE;
        m_mergeCommandBuffers.fill(VK_NULL_HANDLE);
        m_mergeCompleteSemaphores.fill(VK_NULL_HANDLE);
    }
}

void Engine::refreshPciStatus() {
    if (m_hwMonitor) {
        m_hwMonitor->refreshPciStatus();
    }
}

void Engine::initVulkan() {
    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();

    // Command pool
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_context->getGraphicsQueueFamily();
    vkCreateCommandPool(device, &poolInfo, nullptr, &m_commandPool);

    m_deletionQueue = std::make_unique<DeletionQueue>();
    m_samplerCache = std::make_unique<SamplerCache>(device);
    m_transferManager = std::make_unique<TransferManager>(
        device,
        allocator,
        m_context->getGraphicsQueue(),
        m_context->getGraphicsQueueFamily(),
        128ull * 1024ull * 1024ull
    );
    if (m_context->hasDescriptorHeap()) {
        m_descriptorHeap = std::make_unique<DescriptorHeap>(*m_context);
    }

    m_geometryPipeline = std::make_unique<SceneGeometryPipeline>(
        device,
        m_context->getGraphicsQueue(),
        allocator,
        m_commandPool,
        m_transferManager.get()
    );

    m_tlasUpdatePipeline = std::make_unique<GpuTlasUpdatePipeline>(
        device,
        allocator,
        m_context->hasSubgroupSizeControl(),
        m_context->getPipelineCache()
    );
    m_tlasUpdatePipeline->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);

    // Command buffers (Double-buffered)
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = m_commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = MAX_FRAMES_IN_FLIGHT;
    vkAllocateCommandBuffers(device, &allocInfo, m_commandBuffers.data());
    vkAllocateCommandBuffers(device, &allocInfo, m_postCommandBuffers.data());

    m_mgpuCoordinator = std::make_unique<MultiGpuCoordinator>();
    m_mgpuCoordinator->init(device, m_context->getAsyncComputeQueueFamily(), m_context->hasDedicatedAsyncCompute(), m_context->getDeviceProperties().limits.timestampPeriod);
    syncMgpuCoordinatorPointers();
    if (m_context->hasDedicatedAsyncCompute()) {
        Logger::info("Async Compute Merge initialized (Family: {})", m_context->getAsyncComputeQueueFamily());
    }

    auto concurrentQueues = getConcurrentQueueFamilies();

    m_renderTargets = std::make_unique<RenderTargetManager>(device, allocator, m_context->getGraphicsQueue());
    m_renderTargets->createRenderTargets(
        m_config.width, m_config.height, m_config.accum_format,
        m_swapchain && !m_config.headless && m_swapchain->isHdr(),
        m_swapchain ? m_swapchain->getFormat() : VK_FORMAT_UNDEFINED,
        concurrentQueues,
        m_commandBuffers[0],
        getEffectiveGbufferWidth(),
        getEffectiveGbufferHeight()
    );
    syncRenderTargetPointers();
}

namespace {

SceneData cloneLightweightSceneMetadata(const SceneData& src) {
    SceneData dst{};
    dst.materials = src.materials;
    dst.lights = src.lights;
    dst.lightTreeNodes = src.lightTreeNodes;
    dst.textures.reserve(src.textures.size());
    for (const auto& t : src.textures) {
        TextureData td{};
        td.width = t.width;
        td.height = t.height;
        td.isSrgb = t.isSrgb;
        dst.textures.push_back(std::move(td));
    }
    dst.meshRanges = src.meshRanges;
    dst.numOpaqueTriangles = src.numOpaqueTriangles;
    dst.numSolidNonOpaqueTriangles = src.numSolidNonOpaqueTriangles;
    dst.blasRanges = src.blasRanges;
    dst.instances = src.instances;
    dst.instanceData = src.instanceData;
    dst.animatedInstances = src.animatedInstances;
    dst.isMineshaftCoaster = src.isMineshaftCoaster;
    dst.coasterRiderCartInst = src.coasterRiderCartInst;
    dst.coasterLeadCart1Inst = src.coasterLeadCart1Inst;
    dst.coasterLeadCart2Inst = src.coasterLeadCart2Inst;
    dst.coasterStaticLights = src.coasterStaticLights;
    dst.hasCamera = src.hasCamera;
    dst.cameraPosition = src.cameraPosition;
    dst.cameraTarget = src.cameraTarget;
    dst.cameraUp = src.cameraUp;
    dst.cameraFov = src.cameraFov;
    dst.boundsMin = src.boundsMin;
    dst.boundsMax = src.boundsMax;
    dst.sceneRadius = src.sceneRadius;
    dst.focalBoundsMin = src.focalBoundsMin;
    dst.focalBoundsMax = src.focalBoundsMax;
    dst.focalRadius = src.focalRadius;
    dst.focalDistance = src.focalDistance;
    dst.centralTarget = src.centralTarget;
    dst.hasDielectrics = src.hasDielectrics;
    dst.dielectricBoundsMin = src.dielectricBoundsMin;
    dst.dielectricBoundsMax = src.dielectricBoundsMax;
    dst.domeLightHdriPath = src.domeLightHdriPath;
    dst.domeLightIntensity = src.domeLightIntensity;
    dst.hasDomeLight = src.hasDomeLight;
    dst.domeLightColor = src.domeLightColor;
    dst.hasSceneMetadata = src.hasSceneMetadata;
    dst.sceneSourceFormat = src.sceneSourceFormat;
    dst.sceneDefaultSpp = src.sceneDefaultSpp;
    dst.sceneDefaultMaxBounces = src.sceneDefaultMaxBounces;
    dst.sceneDefaultWidth = src.sceneDefaultWidth;
    dst.sceneDefaultHeight = src.sceneDefaultHeight;
    dst.hasFallbackSun = src.hasFallbackSun;
    dst.sceneWarnings = src.sceneWarnings;
    return dst;
}

LightGPU makeStreamingWorldSunLight(const std::string& worldTime) {
    LightGPU sun{};
    if (worldTime == "night") {
        const glm::vec3 toMoonDir = glm::normalize(glm::vec3(-0.45f, 0.65f, -0.60f));
        sun.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(0.28f, 0.38f, 0.58f, 1.0f);
        sun.normal = glm::vec4(toMoonDir, 0.0f);
    } else if (worldTime == "dusk") {
        const glm::vec3 toDuskSunDir = glm::normalize(glm::vec3(-0.75f, 0.14f, 0.64f));
        sun.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(2.10f, 0.92f, 0.38f, 1.0f);
        sun.normal = glm::vec4(toDuskSunDir, 0.0f);
    } else {
        const glm::vec3 toSunDir = glm::normalize(glm::vec3(0.45f, 0.72f, 0.52f));
        sun.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(3.8f, 3.45f, 2.95f, 1.0f);
        sun.normal = glm::vec4(toSunDir, 0.0f);
    }
    sun.u = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
    sun.v = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
    return sun;
}

} // namespace

void Engine::syncEnvironmentPointers() {
    if (m_sceneEnvironment) {
        m_environmentMap = m_sceneEnvironment->getEnvironmentMap();
        m_envImportanceBuffer = m_sceneEnvironment->getEnvImportanceBuffer();
        m_envNeeEnabled = m_sceneEnvironment->isEnvNeeEnabled();
        m_dummyWhite = (m_dynamicScene && m_dynamicScene->getDummyWhiteTexture())
            ? const_cast<Texture*>(m_dynamicScene->getDummyWhiteTexture())
            : m_sceneEnvironment->getDummyWhite();
        m_dummyNormal = m_sceneEnvironment->getDummyNormal();
        m_blueNoiseTexture = m_sceneEnvironment->getBlueNoiseTexture();
    } else {
        m_environmentMap = nullptr;
        m_envImportanceBuffer = nullptr;
        m_envNeeEnabled = false;
        m_dummyWhite = (m_dynamicScene && m_dynamicScene->getDummyWhiteTexture())
            ? const_cast<Texture*>(m_dynamicScene->getDummyWhiteTexture())
            : nullptr;
        m_dummyNormal = nullptr;
        m_blueNoiseTexture = nullptr;
    }
}

void Engine::syncScenePointers() {
    if (m_sceneManager) {
        m_numTriangles = m_sceneManager->getNumTriangles();
        m_numInstancedTriangles = m_sceneManager->getNumInstancedTriangles();
        m_numInstances = m_sceneManager->getNumInstances();
        m_numOpaqueTriangles = m_sceneManager->getNumOpaqueTriangles();
        m_numMaterials = m_sceneManager->getNumMaterials();
        m_numLights = m_sceneManager->getNumLights();
        m_sceneHasNonOpaque = m_sceneManager->hasNonOpaque();
        m_sceneHasAlphaMask = m_sceneManager->hasAlphaMask();
        m_sceneHasAlphaShadow = m_sceneManager->hasAlphaShadow();
        m_sceneData = cloneLightweightSceneMetadata(m_sceneManager->getSceneData());
        m_currentSceneIndex = m_sceneManager->getCurrentSceneIndex();
        m_availableScenes = m_sceneManager->getAvailableScenes();
    } else {
        m_numTriangles = 0;
        m_numInstancedTriangles = 0;
        m_numInstances = 1;
        m_numOpaqueTriangles = 0;
        m_numMaterials = 0;
        m_numLights = 0;
        m_sceneHasNonOpaque = false;
        m_sceneHasAlphaMask = false;
        m_sceneHasAlphaShadow = false;
    }
}

void Engine::uploadToDeviceBuffer(Buffer& dstBuffer, const void* srcData, VkDeviceSize dataSize) {
    if (m_geometryPipeline) {
        m_geometryPipeline->uploadToDeviceBuffer(dstBuffer, srcData, dataSize);
    }
}

void Engine::syncPresentationPointers() {
    if (m_presentation) {
        m_swapchain = m_presentation->getSwapchain();
        m_surface = m_presentation->getSurface();
        m_uiDumpBuffer = m_presentation->getUiDumpBuffer();
    } else {
        m_swapchain = nullptr;
        m_surface = VK_NULL_HANDLE;
        m_uiDumpBuffer = nullptr;
    }
}

void Engine::syncRayTracingPointers() {
    if (m_rtOrchestrator) {
        m_wavefrontPipeline = m_rtOrchestrator->getWavefrontPipeline();
        m_nrcManager = m_rtOrchestrator->getNrcManager();
        m_restirManager = m_rtOrchestrator->getRestirManager();
    } else {
        m_wavefrontPipeline = nullptr;
        m_nrcManager = nullptr;
        m_restirManager = nullptr;
    }
}

void Engine::ingestStaticSceneIntoDynamicRegistry(PreparedScenePayload* prebuilt) {
    if (!m_context->hasRayTracing()) {
        throw std::runtime_error("Hardware Ray Tracing is required under Vulkan 1.4 baseline but is not available.");
    }

    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();
    VkQueue queue = m_context->getGraphicsQueue();
    const uint32_t gfxFamily = m_context->getGraphicsQueueFamily();

    initTlasUpdatePipeline();

    const SceneData& srcScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
    const AsBuildPreference blasPref = parseAsBuildPreference(m_config.bvh_blas_policy);
    const AsBuildPreference rawTlasPref = parseAsBuildPreference(m_config.bvh_tlas_policy);
    const bool allowTlasUpdate = (!srcScene.animatedInstances.empty() || srcScene.isMineshaftCoaster);
    const AsBuildPreference tlasPref = (rawTlasPref == AsBuildPreference::Auto && !allowTlasUpdate)
        ? AsBuildPreference::FastTrace
        : rawTlasPref;

    m_sceneAsManager = std::make_unique<AccelerationStructureManager>(device, allocator, queue, gfxFamily);
    m_sceneAsManager->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
    m_sceneAsManager->setBlasBuildPreference(blasPref);
    m_sceneAsManager->setTlasBuildPreference(tlasPref);
    m_sceneAsManager->setTlasFastBuildThreshold(m_config.bvh_tlas_fast_build_threshold);
    m_sceneAsManager->setIndirectBuildSupported(m_context->hasAsIndirectBuild());

    DynamicSceneServices services{
        .device = device,
        .allocator = allocator,
        .transfer = m_transferManager.get(),
        .asyncTransfer = nullptr,
        .samplers = m_samplerCache.get(),
        .asManager = m_sceneAsManager.get(),
        .asyncAsManager = nullptr,
        .deletionQueue = m_deletionQueue.get(),
        .graphicsQueueFamily = gfxFamily,
        .bufferSharingQueueFamilies = {}
    };
    m_dynamicScene = std::make_unique<DynamicSceneRegistry>(services);
    m_dynamicScene->attachTlasUpdatePipeline(m_tlasUpdatePipeline.get());
    if (m_wavefrontPipeline) {
        m_dynamicScene->attachWavefrontPipeline(m_wavefrontPipeline);
    }
    if (m_causticsPipeline) {
        m_dynamicScene->attachCausticsPipeline(m_causticsPipeline.get());
    }

    PreparedScenePayload localPayload;
    const PreparedScenePayload* effectivePayload = prebuilt;
    if (!effectivePayload || !effectivePayload->cpuPrepared) {
        if (m_sceneManager) {
            m_sceneManager->prepareCpuUploadData(localPayload);
        }
        effectivePayload = &localPayload;
    }

    StaticSceneIngestInput ingestIn{};
    ingestIn.sceneData = &srcScene;
    ingestIn.positions = &effectivePayload->positions;
    ingestIn.shadeTriangles = &effectivePayload->shadeTriangles;
    ingestIn.materialArchetypes = &effectivePayload->materialArchetypes;
    ingestIn.shadeMaterials = &effectivePayload->shadeMaterials;
    ingestIn.numTriangles = m_numTriangles;
    ingestIn.numOpaqueTriangles = m_numOpaqueTriangles;
    ingestIn.allowTlasUpdate = allowTlasUpdate;
    ingestIn.blasPref = blasPref;
    ingestIn.tlasPref = tlasPref;

    m_dynamicScene->ingestStaticScene(ingestIn);
    syncDynamicScenePointers();
    Logger::info("Hardware Ray Tracing Pipeline Active. Extensions in use: VK_KHR_ray_query, VK_KHR_acceleration_structure, VK_KHR_buffer_device_address, VK_KHR_deferred_host_operations (SPIR-V: GL_EXT_ray_query)");
}

void Engine::initScene() {
    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();
    VkQueue queue = m_context->getGraphicsQueue();
    VkCommandPool pool = m_commandPool;

    // Camera UBOs (Double-buffered, persistently mapped in ReBAR)
    VkDeviceSize uboSize = sizeof(CameraUniform);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_cameraUBOs[i] = std::make_unique<Buffer>(
            allocator, uboSize,
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
    }

    // Center pixel G-buffer depth readback buffers (Double-buffered, 16 bytes for 1 RGBA16F texel)
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_centerDepthBuffers[i] = std::make_unique<Buffer>(
            allocator, 16,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
    }

    m_sceneEnvironment = std::make_unique<SceneEnvironment>(
        device, allocator, queue, pool, m_transferManager.get()
    );
    m_sceneEnvironment->initUtilityTextures();
    syncEnvironmentPointers();

    m_sceneManager = std::make_unique<SceneManager>();
    m_sceneManager->discoverScenes();
    m_availableScenes = m_sceneManager->getAvailableScenes();

    const ResolvedSceneSpec spec = m_sceneManager->resolveSceneSpec(m_config.scene_path);
    m_activeSceneSpec = spec;
    if (spec.kind != SceneSourceKind::StaticAsset) {
        m_config.scene_path = spec.resolvedPath;
        initStreamingWorldScene(spec);
        syncOpenWorldSceneIndex();
        return;
    }

    const std::string& resolvedScene = spec.resolvedPath;
    if (!m_config.custom_hdri) {
        SceneEnvDefaults envDefaults = m_sceneManager->resolveSceneEnvDefaults(resolvedScene);
        if (!envDefaults.hdriPath.empty() || m_config.hdri_path.empty()) {
            m_config.hdri_path = envDefaults.hdriPath;
        }
        if (!m_config.hdri_ground_explicit) {
            m_config.hdri_ground_projection = envDefaults.groundProjection;
        }
        if (!m_config.hdri_keep_backdrop_explicit) {
            m_config.hdri_strip_backdrop = envDefaults.stripBackdrop;
        }
    }
    if (!m_config.caustics_explicit && !m_config.reference_mode && !m_config.headless) {
        m_config.enable_caustics = (SceneCameraPresets::canonicalSceneKey(resolvedScene) == "cornell_caustic");
    }

    UsdLoadOptions options{};
    options.instanceDensity = m_config.instance_density;
    options.cullDistance = m_config.cull_distance;
    options.cameraPosOverride = m_config.camera_pos;
    options.viewportAspect = (m_config.height > 0) ? (static_cast<float>(m_config.width) / static_cast<float>(m_config.height)) : (16.0f / 9.0f);
    options.suppressFallbackSun = !m_config.hdri_path.empty();
    options.stripStudioBackdrop = m_config.hdri_strip_backdrop;

    SceneData loadedData = SceneManager::loadRawSceneData(resolvedScene, options);
    m_sceneManager->ingestSceneData(std::move(loadedData), resolvedScene, m_config, m_geometryPipeline.get());
    m_sceneManager->updateCamera(m_camera.get(), m_config);

    syncScenePointers();

    if (m_config.adopt_scene_bounces && !m_config.custom_bounces && m_sceneData.sceneDefaultMaxBounces > 0) {
        m_config.max_bounces = std::clamp(m_sceneData.sceneDefaultMaxBounces, 1u, 16u);
        m_dynamicWavefrontBounces = m_config.max_bounces;
        Logger::info("Applied scene default max bounces: {} (from scene metadata)", m_config.max_bounces);
    }

    // Unified Scene Ingestion (GPU buffers, textures, BLASes & TLAS)
    ingestStaticSceneIntoDynamicRegistry();

    // Build per-scene demo camera trajectory while host triangles are still resident
    initDemoCameraForActiveScene(resolvedScene);

    // HDRI Environment Map Initialization
    m_sceneEnvironment->loadForStaticScene(
        m_sceneManager->getSceneData(), m_numLights,
        m_config.hdri_path, resolvedScene, m_config.custom_hdri, &m_config
    );

    syncScenePointers();
    syncDynamicScenePointers();

    if (m_videoBillboard) {
        const SceneData& srcScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
        m_videoBillboard->init(m_config.scene_path, srcScene, m_context.get(), m_samplerCache.get());
    }
}

void Engine::requestSceneChange(const std::string& filepath) {
    if (isSceneLoading()) {
        Logger::warn("Scene loading already in progress; ignoring request for '{}'", filepath);
        return;
    }
    const ResolvedSceneSpec spec = m_sceneManager
        ? m_sceneManager->resolveSceneSpec(filepath)
        : ResolvedSceneSpec{SceneSourceKind::StaticAsset, filepath, filepath};
    if (spec.kind != SceneSourceKind::StaticAsset) {
        if (isOpenWorldActive() &&
            m_activeSceneSpec.kind == spec.kind &&
            m_activeSceneSpec.resolvedPath == spec.resolvedPath) {
            Logger::debug("Streaming world '{}' is already active.", spec.resolvedPath);
            return;
        }
        switchToStreamingWorldScene(spec);
        return;
    }
    if (m_sceneManager) {
        const std::string cachedEnvKey = m_sceneEnvironment ? m_sceneEnvironment->getCachedEnvKey() : "";
        m_sceneManager->requestSceneChange(filepath, m_config, cachedEnvKey);
    }
}

void Engine::cycleScene(int step) {
    if (!m_sceneManager || m_availableScenes.empty()) {
        return;
    }
    if (m_sceneManager->isSceneLoading() || m_pendingSceneChange) {
        Logger::debug("Scene loading already in progress; ignoring scene cycle request.");
        return;
    }
    int totalScenes = static_cast<int>(m_availableScenes.size());
    int curIdx = m_currentSceneIndex >= 0 ? m_currentSceneIndex : 0;
    int newIdx = (curIdx + step) % totalScenes;
    if (newIdx < 0) {
        newIdx += totalScenes;
    }
    if (newIdx == m_currentSceneIndex && totalScenes > 1) {
        return;
    }
    m_pendingSceneChange = true;
    m_pendingScenePath = m_availableScenes[newIdx].filepath;
    Logger::info("Cycling scene ({:+d}) -> Index {}: '{}' ({})",
                 step, newIdx, m_availableScenes[newIdx].label, m_availableScenes[newIdx].filepath);
}

bool Engine::applyLoadedScene(SceneData newScene, const std::string& filepath) {
    PreparedScenePayload payload;
    payload.scene = std::move(newScene);
    payload.cpuPrepared = false;
    return applyLoadedScene(std::move(payload), filepath);
}

bool Engine::applyLoadedScene(PreparedScenePayload prepared, const std::string& filepath) {
    if (prepared.scene.triangles.empty()) {
        Logger::warn("Loaded scene '{}' contains no renderable geometry! Keeping current scene.", filepath);
        return false;
    }

    VkDevice device = m_context->getDevice();
    vkDeviceWaitIdle(device);
    if (m_mgpu && m_mgpu->getSecondaryContext()) {
        vkDeviceWaitIdle(m_mgpu->getSecondaryContext()->getDevice());
    }

    shutdownActiveScene();

    m_config.scene_path = filepath;
    m_activeSceneSpec = ResolvedSceneSpec{
        SceneSourceKind::StaticAsset,
        filepath,
        SceneRegistry::formatSceneName(std::filesystem::path(filepath).stem().string())
    };
    if (!m_config.custom_hdri) {
        SceneEnvDefaults envDefaults = m_sceneManager ? m_sceneManager->resolveSceneEnvDefaults(filepath) : SceneEnvDefaults{};
        m_config.hdri_path = envDefaults.hdriPath;
        if (!m_config.hdri_ground_explicit) {
            m_config.hdri_ground_projection = envDefaults.groundProjection;
        }
        if (!m_config.hdri_keep_backdrop_explicit) {
            m_config.hdri_strip_backdrop = envDefaults.stripBackdrop;
        }
    }
    if (!m_config.caustics_explicit && !m_config.reference_mode && !m_config.headless) {
        m_config.enable_caustics = (SceneCameraPresets::canonicalSceneKey(filepath) == "cornell_caustic");
    }
    if (m_mgpu) {
        m_mgpu->setConfig(m_config);
    }

    if (m_sceneManager) {
        m_sceneManager->ingestSceneData(std::move(prepared.scene), filepath, m_config,
                                        m_geometryPipeline.get(), &prepared);
    }

    syncScenePointers();

    if (m_config.adopt_scene_bounces && !m_config.custom_bounces) {
        if (m_sceneData.sceneDefaultMaxBounces > 0) {
            m_config.max_bounces = std::clamp(m_sceneData.sceneDefaultMaxBounces, 1u, 16u);
            Logger::info("Applied scene default max bounces: {} (from scene metadata)", m_config.max_bounces);
        } else {
            m_config.max_bounces = 4;
        }
    }
    m_dynamicWavefrontBounces = m_config.max_bounces;

    // Unified Scene Ingestion (GPU buffers, textures, BLASes & TLAS)
    ingestStaticSceneIntoDynamicRegistry(&prepared);

    // Reload environment map
    if (m_sceneManager && m_sceneEnvironment) {
        m_sceneEnvironment->loadForStaticScene(
            m_sceneManager->getSceneData(), m_numLights,
            m_config.hdri_path, filepath, m_config.custom_hdri, &m_config, &prepared
        );
    }

    syncScenePointers();
    syncDynamicScenePointers();

    if (m_videoBillboard) {
        const SceneData& srcScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
        m_videoBillboard->init(filepath, srcScene, m_context.get(), m_samplerCache.get());
    }

    // Update primary descriptor sets (ensure caustics pipeline state matches active scene)
    if (m_config.enable_caustics && m_sceneData.hasDielectrics && m_numLights > 0) {
        if (!m_causticsPipeline) {
            initCaustics();
        }
    } else if (!m_config.enable_caustics && m_causticsPipeline) {
        m_causticsPipeline.reset();
    }
    updateSceneDescriptors();
    if (m_sceneHasAlphaMask || m_sceneHasAlphaShadow) {
        ensureWavefrontAlphaPipeline();
    }

    // Secondary GPU reload
    if (m_mgpu && m_mgpu->isSecondaryInitialized()) {
        const SceneData& srcScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
        m_mgpu->loadScene(srcScene, filepath);
    }

    // Clear any initial CLI camera overrides when switching scenes so the new scene's camera takes effect
    m_config.camera_pos.reset();
    m_config.camera_target.reset();
    m_config.camera_up.reset();
    m_config.camera_fov.reset();

    // Update camera framing
    if (m_sceneManager) {
        m_sceneManager->updateCamera(m_camera.get(), m_config);
    }
    if (m_camera) {
        m_camera->setDynamicScaling(m_config.adaptive_speed);
    }

    const bool coasterTether = m_sceneData.isMineshaftCoaster && !m_config.camera_pos.has_value();
    if (m_inputController) {
        m_inputController->setSceneTarget(m_sceneData.centralTarget, m_sceneData.focalRadius);
        m_inputController->setCoasterScene(m_sceneData.isMineshaftCoaster, coasterTether);
    }

    // Reset frame accumulation. --seed offsets the RNG frame counter so repeated
    // headless runs are statistically independent (bias/variance harnesses).
    m_frameIndex = m_config.rng_seed << 20;
    m_coasterSimTime = 0.0f;
    m_coasterLastEvalTime = -999.0f;
    m_coasterLastLookYaw = 0.0f;
    m_coasterLastLookPitch = 0.0f;
    m_coasterWasTethered = coasterTether;
    m_demoPathTime = 0.0f;
    if (m_inputController) {
        m_inputController->setRailCameraActive(coasterTether);
    }
    if (m_sceneData.isMineshaftCoaster) {
        // Automatically parent camera to the second minecart facing forward and ensure looping animation is active
        if (m_cameraPath) {
            m_cameraPath.reset();
        }
        m_config.animate_objects = true;
        if (m_config.animation_speed <= 0.0f) {
            m_config.animation_speed = 1.0f;
        }
        glm::vec3 cCamPos, cCamTarget, cCamUp;
        float cCamFov = 58.0f;
        glm::mat4 riderMat(1.0f), lead1Mat(1.0f), lead2Mat(1.0f);
        float initTime = (m_config.camera_path_freeze_time >= 0.0f) ? m_config.camera_path_freeze_time : 0.0f;
        ProceduralScene::updateMineshaftCoaster(
            m_sceneData, initTime,
            cCamPos, cCamTarget, cCamUp, cCamFov,
            riderMat, lead1Mat, lead2Mat
        );
        if (m_sceneData.coasterRiderCartInst != UINT32_MAX) {
            updateInstanceTransform(m_sceneData.coasterRiderCartInst, riderMat);
        }
        if (m_sceneData.coasterLeadCart1Inst != UINT32_MAX) {
            updateInstanceTransform(m_sceneData.coasterLeadCart1Inst, lead1Mat);
        }
        if (m_sceneData.coasterLeadCart2Inst != UINT32_MAX) {
            updateInstanceTransform(m_sceneData.coasterLeadCart2Inst, lead2Mat);
        }
        if (m_dynamicScene) {
            m_dynamicScene->updateDynamicLights(m_sceneData, /*immediateHostCopy=*/true);
            m_numLights = m_dynamicScene->getActiveLightCount();
        }
        if (m_camera) {
            m_camera->setAnimatedPose(cCamPos, cCamTarget, cCamUp, cCamFov);
            m_camera->resetMoved();
        }
    }
    m_resetAccumulation = true;
    m_temporalResetRequested = true;
    m_hasPrevReblurCamera = false;
    if (m_causticsPipeline) {
        m_causticsPipeline->resetHistory();
    }
    m_frameTimesMs.clear();
    m_lastFrameWasUpwaysBandParallel = false;
    m_lastFrameWasReblurBandParallel = false;
    if (m_mgpuCoordinator) {
        m_mgpuCoordinator->resetUpwaysBandBalance();
    }
    if (m_wavefrontPipeline) {
        m_wavefrontPipeline->resetAdaptiveCoherence();
    }

    // Build per-scene demo camera trajectory BEFORE host memory reclamation clears scene triangles
    initDemoCameraForActiveScene(filepath);

    // Reclaim host memory used for scene geometry & texture ingestion (now safely resident in device VRAM)
    if (m_sceneManager) {
        m_sceneManager->reclaimHostMemory();
    }

    Logger::info("Scene successfully switched to: {} (Index: {})", filepath, m_currentSceneIndex);
    return true;
}

bool Engine::loadScene(const std::string& filepath) {
    const ResolvedSceneSpec spec = m_sceneManager
        ? m_sceneManager->resolveSceneSpec(filepath)
        : ResolvedSceneSpec{SceneSourceKind::StaticAsset, filepath, filepath};
    if (spec.kind != SceneSourceKind::StaticAsset) {
        switchToStreamingWorldScene(spec);
        return isOpenWorldActive();
    }
    m_dynamicWavefrontBounces = m_config.max_bounces;
    const std::string& resolved = spec.resolvedPath;
    std::string activeHdri = m_config.custom_hdri
        ? m_config.hdri_path
        : (m_sceneManager ? m_sceneManager->detectSceneHdri(resolved) : "");
    UsdLoadOptions options{};
    options.instanceDensity = m_config.instance_density;
    options.cullDistance = m_config.cull_distance;
    options.cameraPosOverride = m_config.camera_pos;
    options.viewportAspect = (m_config.height > 0) ? (static_cast<float>(m_config.width) / static_cast<float>(m_config.height)) : (16.0f / 9.0f);
    options.suppressFallbackSun = !activeHdri.empty();
    options.stripStudioBackdrop = m_config.hdri_strip_backdrop;

    SceneData newScene = SceneManager::loadRawSceneData(resolved, options);
    return applyLoadedScene(std::move(newScene), resolved);
}

void Engine::updateSceneTransparencyFlag() {
    if (m_geometryPipeline) {
        m_geometryPipeline->updateSceneTransparency(m_sceneData.materials, m_sceneHasNonOpaque, m_sceneHasAlphaMask, m_sceneHasAlphaShadow);
    }
}

void Engine::clusterInstancesToMacroBlas(SceneData& scene) {
    if (m_geometryPipeline) {
        m_geometryPipeline->clusterInstancesToMacroBlas(scene, m_config);
    }
}

void Engine::partitionSceneGeometry() {
    if (m_geometryPipeline) {
        m_geometryPipeline->partitionSceneGeometry(m_sceneData, m_numOpaqueTriangles, m_config.alpha_far_stochastic_lod);
    }
}

std::vector<char> Engine::loadShaderSPIRV(const std::string& filename) {
    std::filesystem::path exeDir;
#ifdef _WIN32
    char exePathBuf[MAX_PATH] = {0};
    if (GetModuleFileNameA(NULL, exePathBuf, MAX_PATH)) {
        exeDir = std::filesystem::path(exePathBuf).parent_path();
    }
#elif defined(__linux__)
    std::error_code ec;
    auto p = std::filesystem::canonical("/proc/self/exe", ec);
    if (!ec) exeDir = p.parent_path();
#endif

    std::vector<std::string> searchPaths;

    if (!exeDir.empty()) {
        searchPaths.push_back((exeDir / "shaders" / filename).string());
        searchPaths.push_back((exeDir / filename).string());
        searchPaths.push_back((exeDir / ".." / "share" / "pathways" / "shaders" / filename).string());
    }

    searchPaths.push_back(std::string(SHADER_DIR) + "/" + filename);
    searchPaths.push_back(std::string("shaders/") + filename);
    searchPaths.push_back(std::string("build/shaders/") + filename);
    searchPaths.push_back(std::string("../build/shaders/") + filename);
    searchPaths.push_back(std::string("/usr/share/pathways/shaders/") + filename);
    searchPaths.push_back(std::string("/usr/local/share/pathways/shaders/") + filename);
    searchPaths.push_back(filename);

    for (const auto& path : searchPaths) {
        if (std::filesystem::exists(path)) {
            std::ifstream file(path, std::ios::ate | std::ios::binary);
            if (file.is_open()) {
                size_t fileSize = static_cast<size_t>(file.tellg());
                std::vector<char> buffer(fileSize);
                file.seekg(0);
                file.read(buffer.data(), fileSize);
                Logger::debug("Loaded shader SPIR-V from: {}", path);
                return buffer;
            }
        }
    }
    throw std::runtime_error("Could not find compiled SPIR-V file: " + filename);
}

VkShaderModule Engine::createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule;
    VkResult res = vkCreateShaderModule(m_context->getDevice(), &createInfo, nullptr, &shaderModule);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create shader module!");
    }
    return shaderModule;
}

uint32_t Engine::getTargetBatchPixels() const {
    return m_rtOrchestrator ? m_rtOrchestrator->getTargetBatchPixels(m_config) : 0u;
}

uint32_t Engine::getEffectiveBatchCount(uint32_t renderW, uint32_t renderH) const {
    return m_rtOrchestrator ? m_rtOrchestrator->getEffectiveBatchCount(renderW, renderH, m_config) : 1u;
}

uint32_t Engine::getEffectiveBatchPixels(uint32_t renderW, uint32_t renderH, uint32_t batchCount) const {
    return m_rtOrchestrator ? m_rtOrchestrator->getEffectiveBatchPixels(renderW, renderH, batchCount) : (renderW * renderH);
}

void Engine::ensureNrcInitialized() {
    if (m_config.nrc_backend != NrcBackend::FfxRadianceCache &&
        (!m_context || !m_context->supportsNrcWmma())) {
        if (m_config.enable_nrc) {
            Logger::error("Neural Radiance Caching (NRC) requires Wave32 VK_KHR_cooperative_matrix FP16 WMMA; disabling NRC.");
            m_config.enable_nrc = false;
        }
        return;
    }
    if (!m_rtOrchestrator) return;
    WavefrontPipeline* wf = m_rtOrchestrator->getWavefrontPipeline();
    if (wf && !wf->hasNrcPipelines()) {
        try {
            vkDeviceWaitIdle(m_context->getDevice());
            m_rtOrchestrator->initWavefrontNrcVariants(
                loadShaderSPIRV("wavefront_shade_diffuse_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_diffuse_sec_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_complex_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_complex_sec_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_dielectric_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_dielectric_sec_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_diffuse_sec_restir_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_complex_sec_restir_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_dielectric_restir_nrc.comp.spv"),
                loadShaderSPIRV("wavefront_shade_dielectric_sec_restir_nrc.comp.spv")
            );
            m_context->savePipelineCache();
        } catch (const std::exception& e) {
            if (m_config.enable_nrc) {
                throw std::runtime_error(std::string("NRC wavefront variant loading failed: ") + e.what());
            }
            Logger::warn("Wavefront NRC variant pipelines initialization failed: {}", e.what());
        }
    }
    if (m_nrcManager) return;
    try {
        auto nrcInferCode = loadShaderSPIRV("nrc_encode_infer.comp.spv");
        auto nrcTrainCode = loadShaderSPIRV("nrc_train.comp.spv");
        auto nrcResolveCode = loadShaderSPIRV("nrc_resolve.comp.spv");
        m_rtOrchestrator->initNRC(
            m_config.getRenderWidth(), m_config.getRenderHeight(),
            nrcInferCode, nrcTrainCode, nrcResolveCode
        );
        syncRayTracingPointers();
    } catch (const std::exception& e) {
        if (m_config.enable_nrc) {
            throw std::runtime_error(std::string("NRC was explicitly requested (--nrc) but initialization failed: ") + e.what());
        }
        Logger::warn("NRCManager initialization failed: {}", e.what());
    }
}

void Engine::ensureDenoiserInitialized() {
    if (m_denoiser) return;
    try {
        m_denoiser = std::make_unique<DenoiserPipeline>(
            m_context->getDevice(), m_context->getPhysicalDevice(), m_context->getAllocator(),
            m_context->getGraphicsQueue(),
            [this](const std::string& name) { return loadShaderSPIRV(name); },
            m_context->hasSubgroupSizeControl(),
            m_context->getPipelineCache()
        );
        m_denoiser->resize(m_config.getRenderWidth(), m_config.getRenderHeight(), m_config.accum_format, m_commandBuffers[0]);
        m_denoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    } catch (const std::exception& e) {
        if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
            throw std::runtime_error(std::string("DenoiserPipeline requested but initialization failed: ") + e.what());
        }
        Logger::warn("DenoiserPipeline initialization failed: {}", e.what());
    }
}

void Engine::ensureReblurDenoiserInitialized() {
    if (m_reblurDenoiser) return;
    try {
        m_reblurDenoiser = std::make_unique<ReblurDenoiserPipeline>(
            m_context->getDevice(), m_context->getPhysicalDevice(), m_context->getAllocator(),
            m_context->getGraphicsQueue(),
            [this](const std::string& name) { return loadShaderSPIRV(name); },
            m_context->hasSubgroupSizeControl(),
            m_context->getPipelineCache()
        );
        m_reblurDenoiser->resize(m_config.getRenderWidth(), m_config.getRenderHeight(), m_config.accum_format, m_commandBuffers[0]);
        m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    } catch (const std::exception& e) {
        if (m_config.denoiser_mode == DenoiserMode::Reblur) {
            throw std::runtime_error(std::string("ReblurDenoiserPipeline requested but initialization failed: ") + e.what());
        }
        Logger::warn("ReblurDenoiserPipeline initialization failed: {}", e.what());
    }
}

void Engine::ensureWavefrontAlphaPipeline() {
    if (!m_rtOrchestrator || !m_wavefrontPipeline || m_wavefrontPipeline->hasAlphaTraversalPipelines()) return;
    try {
        vkDeviceWaitIdle(m_context->getDevice());
        m_rtOrchestrator->initWavefrontAlphaPipeline(
            loadShaderSPIRV("wavefront_intersect_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_classify_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_shadow_alpha.comp.spv")
        );
        m_context->savePipelineCache();
    } catch (const std::exception& e) {
        Logger::warn("Wavefront alpha traversal pipeline initialization failed: {}", e.what());
    }
}

void Engine::ensureWavefrontRestirPipelines() {
    if (!m_rtOrchestrator || !m_wavefrontPipeline || m_wavefrontPipeline->hasRestirPipelines()) return;
    try {
        vkDeviceWaitIdle(m_context->getDevice());
        m_rtOrchestrator->initWavefrontRestirVariants(
            loadShaderSPIRV("wavefront_shade_diffuse_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_diffuse_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_emissive_restir.comp.spv"),
            loadShaderSPIRV("restir_gi_reuse.comp.spv"),
            loadShaderSPIRV("restir_di_reuse.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_sec_restir.comp.spv")
        );
        m_context->savePipelineCache();
    } catch (const std::exception& e) {
        Logger::warn("Wavefront ReSTIR variant pipelines initialization failed: {}", e.what());
    }
}

void Engine::initPipelines() {
    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();

    // 1. Primary Descriptors Subsystem
    m_descriptorManager = std::make_unique<EngineDescriptorManager>(device, allocator);
    m_descriptorManager->init();
    syncDescriptorPointers();

    m_rtOrchestrator = std::make_unique<RayTracingOrchestrator>(
        device, m_context->getAllocator(),
        m_context->getPhysicalDevice(),
        m_context->getDeviceProperties().deviceType,
        m_context->getPipelineCache()
    );

    // 6. Wavefront Path Tracing Pipeline (Ray Queues & DGC)
    auto wfClassifyCode = loadShaderSPIRV("wavefront_classify.comp.spv");
    auto wfIntersectCode = loadShaderSPIRV("wavefront_intersect.comp.spv");
    auto wfShadowCode = loadShaderSPIRV("wavefront_shadow.comp.spv");
    auto wfShadeDiffuseCode = loadShaderSPIRV("wavefront_shade_diffuse.comp.spv");
    auto wfShadeDielectricCode = loadShaderSPIRV("wavefront_shade_dielectric.comp.spv");
    auto wfShadeComplexCode = loadShaderSPIRV("wavefront_shade_complex.comp.spv");
    auto wfShadeEmissiveCode = loadShaderSPIRV("wavefront_shade_emissive.comp.spv");
    auto wfShadeDiffuseSecCode = loadShaderSPIRV("wavefront_shade_diffuse_sec.comp.spv");
    auto wfShadeComplexSecCode = loadShaderSPIRV("wavefront_shade_complex_sec.comp.spv");
    auto wfShadeDielectricSecCode = loadShaderSPIRV("wavefront_shade_dielectric_sec.comp.spv");

    uint32_t initRenderW = m_config.getRenderWidth();
    uint32_t initRenderH = m_config.getRenderHeight();
    uint32_t initBatchCount = getEffectiveBatchCount(initRenderW, initRenderH);
    uint32_t initBatchPixels = getEffectiveBatchPixels(initRenderW, initRenderH, initBatchCount);
    if (m_config.mgpu_mode != MultiGpuMode::Off) {
        initBatchCount = 1;
        initBatchPixels = initRenderW * initRenderH;
    }
    m_currentBatchCount = initBatchCount;
    m_currentBatchPixels = initBatchPixels;
    m_lastBatchCount = m_config.batch_count;
    m_lastBatchPixels = m_config.batch_pixels;

    bool enableExecSet = m_context->supportsDgcExecutionSet() && Config::dgcExecSetRequested();
    m_dgcPreprocessEnabled = m_config.dgc_preprocess && m_context->supportsDgcPreprocess();

    m_rtOrchestrator->initWavefrontPipeline(
        initRenderW, initRenderH,
        wfClassifyCode, wfIntersectCode, wfShadowCode,
        wfShadeDiffuseCode, wfShadeDielectricCode, wfShadeComplexCode,
        wfShadeEmissiveCode,
        enableExecSet,
        wfShadeDiffuseSecCode, wfShadeComplexSecCode,
        m_dgcPreprocessEnabled,
        m_context->hasSubgroupSizeControl(),
        initBatchPixels,
        wfShadeDielectricSecCode
    );
    const bool needAlphaTraversal = m_sceneHasAlphaMask || m_sceneHasAlphaShadow;
    if (needAlphaTraversal && isRestirActive()) {
        m_rtOrchestrator->initWavefrontSpecializedVariants(
            loadShaderSPIRV("wavefront_intersect_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_shade_diffuse_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_diffuse_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_emissive_restir.comp.spv"),
            loadShaderSPIRV("restir_gi_reuse.comp.spv"),
            loadShaderSPIRV("restir_di_reuse.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_classify_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_shadow_alpha.comp.spv")
        );
    } else if (needAlphaTraversal) {
        m_rtOrchestrator->initWavefrontAlphaPipeline(
            loadShaderSPIRV("wavefront_intersect_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_classify_alpha.comp.spv"),
            loadShaderSPIRV("wavefront_shadow_alpha.comp.spv")
        );
    } else if (isRestirActive()) {
        m_rtOrchestrator->initWavefrontRestirVariants(
            loadShaderSPIRV("wavefront_shade_diffuse_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_diffuse_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_complex_sec_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_restir.comp.spv"),
            loadShaderSPIRV("wavefront_shade_emissive_restir.comp.spv"),
            loadShaderSPIRV("restir_gi_reuse.comp.spv"),
            loadShaderSPIRV("restir_di_reuse.comp.spv"),
            loadShaderSPIRV("wavefront_shade_dielectric_sec_restir.comp.spv")
        );
    }

    // 6c. Neural Radiance Caching (NRC) Manager (Wave32 WMMA — lazily allocated when enabled)
    if (m_config.enable_nrc) {
        ensureNrcInitialized();
    }

    // 6d. ReSTIR PT Subsystem (lazily allocated when enabled)
    createReSTIRResources();
    syncRayTracingPointers();
    if (m_dynamicScene && m_wavefrontPipeline) {
        m_dynamicScene->attachWavefrontPipeline(m_wavefrontPipeline);
    }
    if (m_wavefrontPipeline && !m_wavefrontPipeline->hasCoherenceSortPipelines()) {
        m_wavefrontPipeline->initCoherenceSortPipelines(
            loadShaderSPIRV("wavefront_coherence_sort_prep.comp.spv"),
            loadShaderSPIRV("wavefront_coherence_sort_hist.comp.spv"),
            loadShaderSPIRV("wavefront_coherence_sort_prefix.comp.spv"),
            loadShaderSPIRV("wavefront_coherence_sort_scatter.comp.spv")
        );
    }

    // 7. Post-Processing Pipeline Subsystem (ACES Tonemap, Fused Accum/Tonemap, Running Avg, Blend4K, Multi-GPU Merge)
    auto tonemapCode = loadShaderSPIRV("tonemap_aces.comp.spv");
    auto fusedCode = loadShaderSPIRV("accum_tonemap_fused.comp.spv");
    auto runningAvgCode = loadShaderSPIRV("accum_running_avg.comp.spv");
    auto blendCode = loadShaderSPIRV("fsr3_blend.comp.spv");
    auto mergeCode = loadShaderSPIRV("accum_merge.comp.spv");
    auto restirDebugCode = loadShaderSPIRV("restir_debug_view.comp.spv");

    m_postProcess = std::make_unique<PostProcessPipeline>(
        device, allocator,
        m_context->hasSubgroupSizeControl(),
        m_descriptorPool,
        tonemapCode, fusedCode, runningAvgCode, blendCode, mergeCode, restirDebugCode,
        m_context->getPipelineCache()
    );
    updateMergeDescriptors();

    // 8. G-Buffer Resources (Surface Normals/Depth & Demodulated ML Guides)
    createGBufferResources();

    if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
        m_config.capture_channels >= 44u) {
        ensureSplitSignalResources();
    }

    // 8b. AMD FSR Ray Regeneration & Analytical ReBLUR Denoiser Pipelines (lazily allocated when enabled)
    if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
        ensureDenoiserInitialized();
    } else if (m_config.denoiser_mode == DenoiserMode::Reblur) {
        ensureReblurDenoiserInitialized();
    }

    // 9. Super-Resolution & Neural Reconstruction Subsystem (Upways & AMD FSR)
    m_superResolution = std::make_unique<SuperResolutionManager>(
        device, m_context->getPhysicalDevice(), allocator,
        m_context->getGraphicsQueue(),
        [this](const std::string& name) { return loadShaderSPIRV(name); },
        m_context->getInstance(),
        m_context->getPipelineCache()
    );
    m_superResolution->init(m_config, m_postProcess.get(), m_commandBuffers[0]);

    // 11. GPU TLAS Instance Writer & Refit Pipeline (Tier 3)
    initTlasUpdatePipeline();

    // 12. Real-Time Caustics Subsystem
    initCaustics();
    if (m_config.enable_caustics) {
        if (!m_sceneData.hasDielectrics) {
            Logger::warn("--caustics requested, but active scene contains no dielectric or transmission materials; caustics pass will remain inactive.");
        } else if (m_numLights == 0) {
            Logger::warn("--caustics requested, but active scene contains no analytical lights; caustics pass will remain inactive.");
        }
    }

    if (m_wavefrontPipeline) {
        m_wavefrontPipeline->setPostClassifyCallback([this](VkCommandBuffer cmd, uint32_t frameSlot) {
            if (m_causticsPipeline && m_config.enable_caustics && m_sceneData.hasDielectrics && m_numLights > 0) {
                ScopedGpuDebugLabel lblCausticsSplat(cmd, "Caustics::SplatFilter", 0.95f, 0.85f, 0.30f);
                const bool writeCausticsTs = (m_queryPool != VK_NULL_HANDLE && frameSlot < MAX_FRAMES_IN_FLIGHT);
                const uint32_t qCausticsBase = frameSlot * QUERIES_PER_FRAME;
                if (writeCausticsTs) {
                    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qCausticsBase + 6u);
                }
                m_causticsPipeline->recordSplatAndFilter(
                    cmd, frameSlot,
                    m_normalDepthImage,
                    m_camera ? m_camera->getFov() : 45.0f,
                    m_frameIndex,
                    m_config.progressive_accumulation && (m_config.denoiser_mode == DenoiserMode::None) && (m_config.upscaler_mode != UpscalerMode::Upways),
                    m_cameraMovedLastFrame,
                    m_sceneData.hasDielectrics,
                    m_sceneData.dielectricBoundsMin,
                    m_sceneData.dielectricBoundsMax
                );
                if (writeCausticsTs) {
                    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qCausticsBase + 7u);
                    m_slotWroteCausticsQuery[frameSlot] = true;
                }
            }
            // ReSTIR PT resampling is inline in the wavefront shade passes; no
            // post-classify dispatch is required.
        });
    }

    updateAllImageDescriptors();
    m_context->savePipelineCache();
}

void Engine::updateAllImageDescriptors() {
    if (!m_accumImage || !m_outputImage || !m_descriptorManager) return;

    if (m_postProcess) {
        m_postProcess->updateTonemapDescriptors(m_postProcess->getTonemapDescSet(), m_accumImage, m_outputImage);
        if (m_renderTargets) {
            m_postProcess->updateRunningAvgDescriptors(m_renderTargets->getFrameImages(), m_accumImage);
            m_postProcess->updateFusedAccumTonemapDescriptors(m_renderTargets->getFrameImages(), m_accumImage, m_outputImage);
        }
    }

    if (m_denoiser) {
        m_denoiser->invalidateDescriptors();
        m_denoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    }
    if (m_reblurDenoiser) {
        m_reblurDenoiser->invalidateDescriptors();
        m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    }

    updateWavefrontSceneDescriptors();
    updateUpwaysDescriptors();
    updateFsrDescriptors();
    updateCausticsDescriptors();
}

void Engine::createGBufferResources() {
    auto concurrentQueues = getConcurrentQueueFamilies();
    if (m_renderTargets) {
        m_renderTargets->createGBufferResources(
            getEffectiveGbufferWidth(),
            getEffectiveGbufferHeight(),
            concurrentQueues,
            m_commandBuffers[0]
        );
    }
    syncRenderTargetPointers();
    if (m_denoiser) {
        m_denoiser->invalidateDescriptors();
    }
    if (m_reblurDenoiser) {
        m_reblurDenoiser->invalidateDescriptors();
    }
    updateMergeDescriptors();
}

void Engine::destroyGBufferResources() {
    if (m_renderTargets) {
        m_renderTargets->destroyGBufferResources();
    }
    syncRenderTargetPointers();
}

void Engine::ensureSplitSignalResources() {
    auto concurrentQueues = getConcurrentQueueFamilies();
    if (m_renderTargets) {
        m_renderTargets->ensureSplitSignalResources(
            getEffectiveGbufferWidth(),
            getEffectiveGbufferHeight(),
            concurrentQueues,
            m_commandBuffers[0]
        );
    }
    syncRenderTargetPointers();
    if (m_denoiser) {
        m_denoiser->invalidateDescriptors();
    }
    if (m_reblurDenoiser) {
        m_reblurDenoiser->invalidateDescriptors();
    }
    updateWavefrontSceneDescriptors();
}

void Engine::destroySplitSignalResources() {
    if (m_renderTargets) {
        m_renderTargets->destroySplitSignalResources();
    }
    syncRenderTargetPointers();
    if (m_denoiser) {
        m_denoiser->invalidateDescriptors();
    }
    if (m_reblurDenoiser) {
        m_reblurDenoiser->invalidateDescriptors();
    }
    updateWavefrontSceneDescriptors();
}

void Engine::syncRenderTargetPointers() {
    if (m_renderTargets) {
        m_accumImage = m_renderTargets->getAccumImage();
        m_outputImage = m_renderTargets->getOutputImage();
        m_motionVectorImage = m_renderTargets->getMotionVectorImage();
        m_normalDepthImage = m_renderTargets->getNormalDepthImage();
        m_prevNormalDepthImage = m_renderTargets->getPrevNormalDepthImage();
        m_mlAlbedoRoughnessImage = m_renderTargets->getMlAlbedoRoughnessImage();
        m_mlSpecularMotionImage = m_renderTargets->getMlSpecularMotionImage();
        m_mlDiffuseImage = m_renderTargets->getMlDiffuseImage();
        m_mlSpecularImage = m_renderTargets->getMlSpecularImage();
        m_mlSkipImage = m_renderTargets->getMlSkipImage();
        m_mlSpecAlbedoImage = m_renderTargets->getMlSpecAlbedoImage();
        m_mlIrradianceImage = m_renderTargets->getMlIrradianceImage();
        m_mlPrimaryGuideImage = m_renderTargets->getMlPrimaryGuideImage();
        m_mlSurfaceMvImage = m_renderTargets->getMlSurfaceMvImage();
        m_mlDiffHitDistImage = m_renderTargets->getMlDiffHitDistImage();
        m_mlSpecVmvImage = m_renderTargets->getMlSpecVmvImage();
        m_mlSkipCompactImage = m_renderTargets->getMlSkipCompactImage();
        m_mlDirectDiffuseImage = m_renderTargets->getMlDirectDiffuseImage();
        m_mlIndirectDiffuseImage = m_renderTargets->getMlIndirectDiffuseImage();
        m_mlDirectSpecularImage = m_renderTargets->getMlDirectSpecularImage();
        m_mlIndirectSpecularImage = m_renderTargets->getMlIndirectSpecularImage();
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            m_frameImages[i] = m_renderTargets->getFrameImage(i);
        }
    } else {
        m_accumImage = nullptr;
        m_outputImage = nullptr;
        m_motionVectorImage = nullptr;
        m_normalDepthImage = nullptr;
        m_prevNormalDepthImage = nullptr;
        m_mlAlbedoRoughnessImage = nullptr;
        m_mlSpecularMotionImage = nullptr;
        m_mlDiffuseImage = nullptr;
        m_mlSpecularImage = nullptr;
        m_mlSkipImage = nullptr;
        m_mlSpecAlbedoImage = nullptr;
        m_mlIrradianceImage = nullptr;
        m_mlPrimaryGuideImage = nullptr;
        m_mlSurfaceMvImage = nullptr;
        m_mlDiffHitDistImage = nullptr;
        m_mlSpecVmvImage = nullptr;
        m_mlSkipCompactImage = nullptr;
        m_mlDirectDiffuseImage = nullptr;
        m_mlIndirectDiffuseImage = nullptr;
        m_mlDirectSpecularImage = nullptr;
        m_mlIndirectSpecularImage = nullptr;
        m_frameImages.fill(nullptr);
    }
}

void Engine::updateUpwaysDescriptors() {
    if (m_superResolution) {
        m_superResolution->updateDescriptors(
            m_postProcess.get(), m_accumImage, m_outputImage,
            m_normalDepthImage, m_motionVectorImage,
            m_mlAlbedoRoughnessImage, m_mlSpecularMotionImage,
            m_mlDiffuseImage, m_mlSpecularImage, m_frameImages[0],
            m_mlSkipImage, m_mlSpecAlbedoImage,
            m_mlIrradianceImage, m_mlPrimaryGuideImage, m_mlSurfaceMvImage, m_mlDiffHitDistImage,
            m_mlSpecVmvImage, m_mlSkipCompactImage
        );
    }
    if (m_wavefrontPipeline) {
        UpwaysPipeline* upw = m_superResolution ? m_superResolution->getUpwaysPipeline() : nullptr;
        VkImageView budgetView = (upw && m_config.adaptive_ray_budget_max > 0u)
            ? upw->getAdaptiveRayBudgetView()
            : VK_NULL_HANDLE;
        m_wavefrontPipeline->setAdaptiveRayBudgetView(budgetView);
    }
}

void Engine::updateFsrDescriptors() {
    if (m_superResolution) {
        Image* colorIn = m_accumImage;
        if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration &&
            m_denoiser && m_denoiser->getDenoisedImage()) {
            colorIn = m_denoiser->getDenoisedImage();
        } else if (m_config.denoiser_mode == DenoiserMode::Reblur &&
                   m_reblurDenoiser && m_reblurDenoiser->getDenoisedImage()) {
            colorIn = m_reblurDenoiser->getDenoisedImage();
        } else if (m_config.denoiser_mode == DenoiserMode::Upways &&
                   m_superResolution->getUpwaysPipeline() &&
                   m_superResolution->getUpwaysPipeline()->getOutputImage()) {
            colorIn = m_superResolution->getUpwaysPipeline()->getOutputImage();
        }
        m_superResolution->updateDescriptors(
            m_postProcess.get(), colorIn, m_outputImage,
            m_normalDepthImage, m_motionVectorImage,
            m_mlAlbedoRoughnessImage, m_mlSpecularMotionImage,
            m_mlDiffuseImage, m_mlSpecularImage, m_frameImages[0],
            m_mlSkipImage, m_mlSpecAlbedoImage,
            m_mlIrradianceImage, m_mlPrimaryGuideImage, m_mlSurfaceMvImage, m_mlDiffHitDistImage,
            m_mlSpecVmvImage, m_mlSkipCompactImage
        );
    }
}

void Engine::updateFsr3Descriptors() {
    updateFsrDescriptors();
}



// === REAL-TIME CAUSTICS SUBSYSTEM ===

void Engine::initCaustics() {
    if (m_causticsPipeline) {
        return;
    }
    if (!m_config.enable_caustics) {
        return;
    }

    try {
        vkDeviceWaitIdle(m_context->getDevice());
        auto traceSpv = loadShaderSPIRV("caustic_photon_trace.comp.spv");
        auto splatSpv = loadShaderSPIRV("caustic_splat.comp.spv");
        auto filterSpv = loadShaderSPIRV("caustic_filter.comp.spv");

        m_causticsPipeline = std::make_unique<CausticsPipeline>(
            m_context->getDevice(),
            m_context->getAllocator(),
            m_context->hasSubgroupSizeControl(),
            getEffectiveGbufferWidth(),
            getEffectiveGbufferHeight(),
            m_config.caustic_photons,
            traceSpv, splatSpv, filterSpv,
            [this](auto recordFn) {
                VkCommandBuffer cmd = m_commandBuffers[0];
                vkResetCommandBuffer(cmd, 0);
                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                vkBeginCommandBuffer(cmd, &bi);
                recordFn(cmd);
                vkEndCommandBuffer(cmd);
                VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                csi.commandBuffer = cmd;
                VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                si.commandBufferInfoCount = 1;
                si.pCommandBufferInfos = &csi;
                vkQueueSubmit2(m_context->getGraphicsQueue(), 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(m_context->getGraphicsQueue());
            },
            m_context->getPipelineCache()
        );

        m_context->savePipelineCache();
        if (m_dynamicScene) {
            m_dynamicScene->attachCausticsPipeline(m_causticsPipeline.get());
        }
        updateAllImageDescriptors();
    } catch (const std::exception& e) {
        Logger::warn("CausticsPipeline initialization failed: {}", e.what());
    }
}

void Engine::createReSTIRResources() {
    if (!m_rtOrchestrator) return;
    try {
        m_rtOrchestrator->createReSTIRResources();
        syncRayTracingPointers();
    } catch (const std::exception& e) {
        Logger::warn("ReSTIRManager initialization failed: {}", e.what());
    }
}

void Engine::destroyReSTIRResources() {
    if (m_rtOrchestrator) {
        m_rtOrchestrator->destroyReSTIRResources();
        syncRayTracingPointers();
    }
}

void Engine::updateCausticsDescriptors() {
    if (!m_causticsPipeline) {
        return;
    }
    const VkAccelerationStructureKHR tlasHandle = m_tlas ? m_tlas->getHandle() : VK_NULL_HANDLE;
    if (isOpenWorldActive() && tlasHandle == VK_NULL_HANDLE) {
        return;
    }
    static const std::vector<VkDescriptorImageInfo> s_emptyTexInfos;
    const auto& texInfos = m_dynamicScene ? m_dynamicScene->getBindlessDescriptorInfos() : s_emptyTexInfos;
    m_causticsPipeline->updateDescriptors(
        m_triangleBuffer,
        m_materialBuffer,
        m_lightBuffer,
        tlasHandle,
        texInfos,
        m_dummyWhite,
        m_instanceBuffer,
        m_cameraUBOs,
        m_normalDepthImage,
        m_motionVectorImage,
        m_prevNormalDepthImage
    );
}

void Engine::updateSceneDescriptors() {
    if (!m_descriptorManager || !m_triangleBuffer || !m_materialBuffer || !m_lightBuffer) return;

    updateWavefrontSceneDescriptors();
    updateCausticsDescriptors();
}

void Engine::updateWavefrontSceneDescriptors(int32_t singleFrameSlot) {
    if (!m_wavefrontPipeline || !m_accumImage || !m_triangleBuffer || !m_descriptorManager) return;

    WavefrontDescriptorParams wfParams{};
    wfParams.wavefrontPipeline = m_wavefrontPipeline;
    wfParams.nrcManager = m_nrcManager;
    wfParams.restirManager = m_restirManager;
    wfParams.accumImage = m_accumImage;
    wfParams.frameImages = m_frameImages;
    wfParams.cameraUBOs = &m_cameraUBOs;
    wfParams.triangleBuffer = m_triangleBuffer;
    wfParams.materialBuffer = m_materialBuffer;
    wfParams.lightBuffer = m_lightBuffer;
    wfParams.lightTreeBuffer = m_lightTreeBuffer;
    wfParams.envImportanceBuffer = m_envImportanceBuffer;
    wfParams.instanceBuffer = m_instanceBuffer;
    wfParams.materialArchetypeBuffer = m_materialArchetypeBuffer;
    wfParams.shadeMaterialBuffer = m_shadeMaterialBuffer;
    wfParams.tlasHandle = m_tlas ? m_tlas->getHandle() : VK_NULL_HANDLE;
    wfParams.proxyTlasHandle = (isOpenWorldActive() && m_dynamicScene)
        ? m_dynamicScene->getProxyTlasHandle()
        : VK_NULL_HANDLE;
    wfParams.dynamicTlasHandle = (isOpenWorldActive() && m_dynamicScene)
        ? m_dynamicScene->getDynamicTlasHandle()
        : VK_NULL_HANDLE;
    if (m_useSpatialLightGrid && m_spatialLightGrid) {
        wfParams.spatialLightTreeBuffers = {
            m_spatialLightGrid->getLightTreeBuffer(0),
            m_spatialLightGrid->getLightTreeBuffer(1)
        };
        wfParams.spatialLightGridBuffers = {
            m_spatialLightGrid->getGridBuffer(0),
            m_spatialLightGrid->getGridBuffer(1)
        };
        wfParams.spatialLightCascadeBuffers = {
            m_spatialLightGrid->getCascadeBuffer(0),
            m_spatialLightGrid->getCascadeBuffer(1)
        };
        wfParams.spatialLightVisFeedbackBuffers = {
            m_spatialLightGrid->getVisibilityFeedbackBuffer(0),
            m_spatialLightGrid->getVisibilityFeedbackBuffer(1)
        };
    }
    wfParams.environmentMap = m_environmentMap;
    wfParams.dummyWhite = m_dummyWhite;
    wfParams.sceneTextureInfosOverride = m_dynamicScene ? &m_dynamicScene->getBindlessDescriptorInfos() : nullptr;
    wfParams.sceneTextureMaxMipsOverride = m_dynamicScene ? &m_dynamicScene->getBindlessTexMaxMips() : nullptr;
    wfParams.sceneTextures = nullptr;
    if (!isOpenWorldActive() && m_videoBillboard) {
        wfParams.videoBillboardTextures = {
            m_videoBillboard->getTexture(0),
            m_videoBillboard->getTexture(1)
        };
    }
    wfParams.singleFrameSlot = singleFrameSlot;
    wfParams.motionVectorImage = m_motionVectorImage;
    wfParams.normalDepthImage = m_normalDepthImage;
    wfParams.prevNormalDepthImage = m_prevNormalDepthImage;
    wfParams.mlAlbedoRoughnessImage = m_mlAlbedoRoughnessImage;
    wfParams.mlSpecularMotionImage = m_mlSpecularMotionImage;
    wfParams.mlDiffuseImage = m_mlDiffuseImage;
    wfParams.mlSpecularImage = m_mlSpecularImage;
    wfParams.mlSkipImage = m_mlSkipImage;
    wfParams.mlSpecAlbedoImage = m_mlSpecAlbedoImage;
    wfParams.mlIrradianceImage = m_mlIrradianceImage;
    wfParams.mlPrimaryGuideImage = m_mlPrimaryGuideImage;
    wfParams.mlSurfaceMvImage = m_mlSurfaceMvImage;
    wfParams.mlDiffHitDistImage = m_mlDiffHitDistImage;
    wfParams.mlSpecVmvImage = m_mlSpecVmvImage;
    wfParams.mlSkipCompactImage = m_mlSkipCompactImage;
    wfParams.mlDirectDiffuseImage = m_mlDirectDiffuseImage;
    wfParams.mlIndirectDiffuseImage = m_mlIndirectDiffuseImage;
    wfParams.mlDirectSpecularImage = m_mlDirectSpecularImage;
    wfParams.mlIndirectSpecularImage = m_mlIndirectSpecularImage;
    wfParams.filteredCausticImage = (m_causticsPipeline && m_causticsPipeline->getFilteredCausticImage())
        ? m_causticsPipeline->getFilteredCausticImage() : nullptr;

    m_descriptorManager->updateWavefrontDescriptors(wfParams);
}

std::vector<uint32_t> Engine::getConcurrentQueueFamilies() const {
    if (m_context && m_context->hasDedicatedAsyncCompute()) {
        return { m_context->getGraphicsQueueFamily(), m_context->getAsyncComputeQueueFamily() };
    }
    return {};
}

void Engine::updateMergeDescriptors() {
    if (!m_postProcess || !m_motionVectorImage || !m_normalDepthImage || !m_descriptorManager) {
        return;
    }

    uint32_t renderW = (m_config.upscaler_mode != UpscalerMode::None && m_config.render_scale < 1.0f)
        ? m_config.getRenderWidth()
        : m_config.width;
    uint32_t renderH = (m_config.upscaler_mode != UpscalerMode::None && m_config.render_scale < 1.0f)
        ? m_config.getRenderHeight()
        : m_config.height;
    uint32_t tileSize = (m_config.tile_size == 0u) ? 64u : m_config.tile_size;
    uint32_t numTilesX = (renderW + tileSize - 1u) / tileSize;
    uint32_t maxTilesPerGpuX = (numTilesX + 1u) / 2u;
    MultiGpuMode effectiveMode = m_config.mgpu_mode;
    if (effectiveMode == MultiGpuMode::Auto) {
        effectiveMode = (m_config.spp > 1) ? MultiGpuMode::SampleParallel : MultiGpuMode::CheckerboardTile;
    }
    bool isCheckerboard = (effectiveMode == MultiGpuMode::CheckerboardTile);

    MergeDescriptorParams mergeParams{};
    mergeParams.postProcess = m_postProcess.get();
    mergeParams.mgpu = m_mgpu.get();
    mergeParams.motionVectorImage = m_motionVectorImage;
    mergeParams.normalDepthImage = m_normalDepthImage;
    mergeParams.mlDiffuseImage = m_mlDiffuseImage;
    mergeParams.mlSpecularImage = m_mlSpecularImage;
    mergeParams.mlAlbedoRoughnessImage = m_mlAlbedoRoughnessImage;
    mergeParams.mlSpecularMotionImage = m_mlSpecularMotionImage;
    mergeParams.mlSkipImage = m_mlSkipImage;
    mergeParams.mlSpecAlbedoImage = m_mlSpecAlbedoImage;
    mergeParams.mlIrradianceImage = m_mlIrradianceImage;
    mergeParams.mlPrimaryGuideImage = m_mlPrimaryGuideImage;
    mergeParams.mlSurfaceMvImage = m_mlSurfaceMvImage;
    mergeParams.mlDiffHitDistImage = m_mlDiffHitDistImage;
    mergeParams.mlSpecVmvImage = m_mlSpecVmvImage;
    mergeParams.mlSkipCompactImage = m_mlSkipCompactImage;
    mergeParams.frameImages = m_frameImages;
    mergeParams.width = isCheckerboard ? (maxTilesPerGpuX * tileSize) : renderW;
    mergeParams.height = renderH;
    mergeParams.accumFormat = m_config.accum_format;
    mergeParams.concurrentQueues = getConcurrentQueueFamilies();

    m_descriptorManager->updateMergeDescriptors(mergeParams);
    if (m_mgpu && m_mgpu->isSecondaryInitialized()) {
        m_lastMergedSharedGen = m_mgpu->getSharedBufferGeneration();
    }
    syncDescriptorPointers();
}

void Engine::initTlasBuffers(const std::vector<ASInstanceInput>& asInstances) {
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->initBuffers(asInstances, m_asManager);
    }
}

void Engine::initTlasUpdatePipeline() {
    if (m_tlasUpdatePipeline && m_tlasUpdatePipeline->getPipeline() == VK_NULL_HANDLE) {
        auto compCode = loadShaderSPIRV("update_tlas_instances.comp.spv");
        m_tlasUpdatePipeline->createPipeline(compCode);
    }
}

void Engine::initStreamingWorldScene(const ResolvedSceneSpec& spec) {
    m_activeSceneSpec = spec;
    m_useSpatialLightGrid = true;

    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();
    VkQueue queue = m_context->getGraphicsQueue();
    const uint32_t gfxFamily = m_context->getGraphicsQueueFamily();
    const uint32_t transferFamily = m_context->getTransferQueueFamily();
    const uint32_t asyncComputeFamily = m_context->getAsyncComputeQueueFamily();

    initTlasUpdatePipeline();
    if (m_config.world_proxy_bvh) {
        m_openWorldProxyTlasUpdate = std::make_unique<GpuTlasUpdatePipeline>(
            device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache()
        );
        m_openWorldProxyTlasUpdate->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
        m_openWorldProxyTlasUpdate->createPipeline(loadShaderSPIRV("update_tlas_instances.comp.spv"));
    }
    m_openWorldDynamicTlasUpdate = std::make_unique<GpuTlasUpdatePipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache()
    );
    m_openWorldDynamicTlasUpdate->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
    m_openWorldDynamicTlasUpdate->setAllowTlasUpdate(true);
    m_openWorldDynamicTlasUpdate->createPipeline(loadShaderSPIRV("update_tlas_instances.comp.spv"));

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfProps(qfCount);
    if (qfCount > 0) {
        vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &qfCount, qfProps.data());
    }
    const VkQueueFlags transferQueueFlags = (transferFamily < qfCount)
        ? qfProps[transferFamily].queueFlags
        : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT);

    auto deduplicateFamilies = [](std::initializer_list<uint32_t> candidates) {
        std::vector<uint32_t> unique;
        for (uint32_t f : candidates) {
            if (f != UINT32_MAX && std::find(unique.begin(), unique.end(), f) == unique.end()) {
                unique.push_back(f);
            }
        }
        return unique;
    };
    const std::vector<uint32_t> bufferSharingFamilies = deduplicateFamilies({ gfxFamily, asyncComputeFamily, transferFamily });
    const std::vector<uint32_t> asSharingFamilies = deduplicateFamilies({ gfxFamily, asyncComputeFamily });

    if (m_context->getTransferQueue() != VK_NULL_HANDLE && transferFamily != gfxFamily) {
        m_asyncTransferManager = std::make_unique<TransferManager>(
            device, allocator, m_context->getTransferQueue(), transferFamily,
            TransferManager::DEFAULT_RING_SIZE, transferQueueFlags
        );
    }
    const float tsPeriod = m_context->getDeviceProperties().limits.timestampPeriod;
    const AsBuildPreference blasPref = parseAsBuildPreference(m_config.bvh_blas_policy);
    const AsBuildPreference tlasPref = parseAsBuildPreference(m_config.bvh_tlas_policy);

    m_sceneAsManager = std::make_unique<AccelerationStructureManager>(
        device, allocator, queue, gfxFamily, asSharingFamilies
    );
    m_sceneAsManager->setTimestampPeriod(tsPeriod);
    m_sceneAsManager->setBlasBuildPreference(blasPref);
    m_sceneAsManager->setTlasBuildPreference(tlasPref);
    m_sceneAsManager->setTlasFastBuildThreshold(m_config.bvh_tlas_fast_build_threshold);
    m_sceneAsManager->setIndirectBuildSupported(m_context->hasAsIndirectBuild());
    if (m_context->hasDedicatedAsyncCompute()) {
        m_asyncAsManager = std::make_unique<AccelerationStructureManager>(
            device, allocator, m_context->getAsyncComputeQueue(), asyncComputeFamily, asSharingFamilies
        );
        m_asyncAsManager->setTimestampPeriod(tsPeriod);
        m_asyncAsManager->setBlasBuildPreference(blasPref);
        m_asyncAsManager->setTlasBuildPreference(tlasPref);
        m_asyncAsManager->setTlasFastBuildThreshold(m_config.bvh_tlas_fast_build_threshold);
        m_asyncAsManager->setIndirectBuildSupported(m_context->hasAsIndirectBuild());
    }

    DynamicSceneServices services{
        .device = device,
        .allocator = allocator,
        .transfer = m_transferManager.get(),
        .asyncTransfer = m_asyncTransferManager.get(),
        .samplers = m_samplerCache.get(),
        .asManager = m_sceneAsManager.get(),
        .asyncAsManager = m_asyncAsManager.get(),
        .deletionQueue = m_deletionQueue.get(),
        .graphicsQueueFamily = gfxFamily,
        .bufferSharingQueueFamilies = bufferSharingFamilies
    };
    m_dynamicScene = std::make_unique<DynamicSceneRegistry>(services);
    if (m_wavefrontPipeline) {
        m_dynamicScene->attachWavefrontPipeline(m_wavefrontPipeline);
    }
    if (m_causticsPipeline) {
        m_dynamicScene->attachCausticsPipeline(m_causticsPipeline.get());
    }
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->setAllowTlasUpdate(false);
    }
    m_dynamicScene->attachTlasUpdatePipeline(m_tlasUpdatePipeline.get());
    if (m_openWorldProxyTlasUpdate) {
        m_openWorldProxyTlasUpdate->setAllowTlasUpdate(false);
        m_dynamicScene->attachProxyTlasUpdatePipeline(m_openWorldProxyTlasUpdate.get());
    }
    if (m_openWorldDynamicTlasUpdate) {
        m_openWorldDynamicTlasUpdate->setAllowTlasUpdate(true);
        m_dynamicScene->attachDynamicTlasUpdatePipeline(m_openWorldDynamicTlasUpdate.get());
    }
    if (m_dynamicScene) {
        m_dynamicScene->setSpatialLightGridMode(true);
    }

    m_spatialLightGrid = std::make_unique<SpatialLightGridPipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache()
    );
    m_spatialLightGrid->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
    m_spatialLightGrid->createPipeline(loadShaderSPIRV("build_light_grid.comp.spv"));

    // Zero-idle-cost GPU wind + hierarchical AMD tetrahedral cage runtime:
    // Pipelines are ready for open-world foliage; GPU buffers stay 0 bytes until instances are spawned.
    m_windSim = std::make_unique<WindSimulationPipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache()
    );
    m_windSim->createPipeline(loadShaderSPIRV("wind_update.comp.spv"));
    m_tetCageRuntime = std::make_unique<TetCageRuntimePipeline>(
        device, allocator, m_dynamicScene.get(), m_context->hasSubgroupSizeControl(), m_context->getPipelineCache()
    );
    m_tetCageRuntime->createPipelines(
        loadShaderSPIRV("tet_cage_deform.comp.spv"),
        loadShaderSPIRV("tet_cage_emit_instances.comp.spv")
    );

    std::shared_ptr<CookedBinarySectorSource> preloadedCookedSrc;
    if (spec.kind == SceneSourceKind::CookedWorld && m_config.cook_world_dir.empty()) {
        preloadedCookedSrc = std::make_shared<CookedBinarySectorSource>(spec.resolvedPath, nullptr);
        if (!preloadedCookedSrc->isValid()) {
            throw std::runtime_error("Failed to load cooked world manifest from: " + spec.resolvedPath);
        }
        const CookedWorldMetadata& meta = preloadedCookedSrc->metadata();
        if (meta.hasMetadata) {
            if (!m_config.world_time_explicit) {
                m_config.world_time = meta.worldTime;
            }
            if (!m_config.world_radius_explicit) {
                m_config.world_load_radius = std::clamp(meta.loadRadiusSectors, 1, 8);
            }
            if (m_config.world_lights_per_sector < 0 && meta.lightsPerSector >= 0) {
                m_config.world_lights_per_sector = meta.lightsPerSector;
            }
        }
        if (!m_config.world_sector_size_explicit) {
            m_config.world_sector_size = std::clamp(static_cast<float>(meta.sectorSizeMeters), 32.0f, 1000.0f);
        }
        if (!m_config.world_cascades_explicit) {
            m_config.world_horizon_cascades = meta.supportsHorizonCascades
                ? std::min<uint32_t>(meta.horizonCascadeCount, 8u)
                : 0u;
        }
        Logger::info("Restored Cooked World Manifest Metadata: time={}, loadRadius={}, lightsPerSector={}, sectorSize={:.1f}m, cascades={}",
                     m_config.world_time, m_config.world_load_radius,
                     m_config.world_lights_per_sector, m_config.world_sector_size,
                     m_config.world_horizon_cascades);
    }

    const uint32_t sideSectors = static_cast<uint32_t>(std::max(1, m_config.world_load_radius) * 2 + 4);
    const uint32_t estInstances = sideSectors * sideSectors * (80u + m_config.world_dynamic_swarm) + 4096u;
    uint32_t preReserveCap = 4096u;
    while (preReserveCap < estInstances && preReserveCap < 524288u) {
        preReserveCap <<= 1u;
    }
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->reserveCapacity(preReserveCap, m_sceneAsManager.get());
    }
    if (m_openWorldProxyTlasUpdate) {
        m_openWorldProxyTlasUpdate->reserveCapacity(8192u, m_sceneAsManager.get());
    }

    StreamingBudgetConfig budget{};
    budget.maxUploadBytesPerFrame = 24ull * 1024ull * 1024ull;
    budget.maxBlasTrianglesPerFrame = 350'000u;
    budget.maxBlasBuildsPerFrame = 32u;
    budget.maxTextureUploadsPerFrame = 32u;
    if (m_config.world_vram_budget_mb > 0u) {
        const VkDeviceSize capBytes = static_cast<VkDeviceSize>(m_config.world_vram_budget_mb) * 1024ull * 1024ull;
        budget.softVramBudgetBytes = capBytes;
        budget.hardVramBudgetBytes = capBytes;
    } else if (m_context) {
        const bool isIntegrated =
            (m_context->getDeviceProperties().deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
        const uint64_t totalVram = m_context->getTotalVramBytes();
        const uint64_t budgetVram = m_context->getVramBudgetBytes();
        if (isIntegrated || (totalVram > 0 && totalVram <= 8ULL * 1024 * 1024 * 1024)) {
            const uint64_t refBytes = (budgetVram > 0) ? budgetVram : totalVram;
            budget.softVramBudgetBytes = static_cast<VkDeviceSize>(refBytes * 65 / 100);
            budget.hardVramBudgetBytes = static_cast<VkDeviceSize>(refBytes * 80 / 100);
            if (isIntegrated) {
                budget.maxUploadBytesPerFrame = 8ull * 1024ull * 1024ull;
                budget.maxBlasTrianglesPerFrame = 120'000u;
                budget.maxBlasBuildsPerFrame = 12u;
                budget.maxTextureUploadsPerFrame = 12u;
            }
            Logger::info("Auto-capped Open-World VRAM budget for {} ({} MB heap): soft={} MB, hard={} MB",
                         isIntegrated ? "integrated APU" : "low-VRAM GPU",
                         refBytes / (1024ull * 1024ull),
                         budget.softVramBudgetBytes / (1024ull * 1024ull),
                         budget.hardVramBudgetBytes / (1024ull * 1024ull));
        }
    }
    m_dynamicScene->setStreamingBudget(budget);

    if (m_sceneEnvironment) {
        m_sceneEnvironment->loadForStreamingWorld(m_config.world_time, m_config.hdri_path, m_config);
        syncEnvironmentPointers();
    }

    const bool isNight = (m_config.world_time == "night");
    const bool isDusk = (m_config.world_time == "dusk");
    m_openWorldSunLight = m_dynamicScene->createLight(makeStreamingWorldSunLight(m_config.world_time));

    std::shared_ptr<IWorldSectorSource> baseSectorSource;
    const bool isStress = (spec.kind == SceneSourceKind::BvhStressChurn ||
                           spec.kind == SceneSourceKind::BvhStressSah);
    switch (spec.kind) {
        case SceneSourceKind::BvhStressSah: {
            BvhStressConfig stressCfg{};
            stressCfg.mode = BvhStressMode::SahTorture;
            stressCfg.sectorSizeMeters = static_cast<double>(m_config.world_sector_size);
            baseSectorSource = std::make_shared<BvhStressSectorSource>(stressCfg);
            break;
        }
        case SceneSourceKind::BvhStressChurn: {
            BvhStressConfig stressCfg{};
            stressCfg.mode = BvhStressMode::StreamingChurn100k;
            stressCfg.sectorSizeMeters = static_cast<double>(m_config.world_sector_size);
            baseSectorSource = std::make_shared<BvhStressSectorSource>(stressCfg);
            break;
        }
        case SceneSourceKind::UsdPayloadWorld: {
            UsdPayloadWorldConfig usdCfg{};
            usdCfg.rootStagePath = spec.resolvedPath;
            usdCfg.sectorSizeMeters = static_cast<double>(m_config.world_sector_size);
            usdCfg.enableMeshletClusterLods = true;
            auto usdSrc = std::make_shared<UsdPayloadSectorSource>(usdCfg);
            if (!usdSrc->isOpen()) {
                throw std::runtime_error("Failed to open OpenUSD Payload world stage: " + spec.resolvedPath);
            }
            Logger::info("Open-World OpenUSD Payload Source: '{}' ({} sectors indexed)",
                         spec.resolvedPath, usdSrc->indexedSectorCount());
            baseSectorSource = std::move(usdSrc);
            break;
        }
        case SceneSourceKind::CookedWorld:
        case SceneSourceKind::ProceduralWorld:
        default: {
            ProceduralWorldConfig procCfg{};
            procCfg.sectorSizeMeters = static_cast<double>(m_config.world_sector_size);
            procCfg.terrainSubdivisions = 16u;
            procCfg.buildingsPerSector = 4u;
            procCfg.foliageClustersPerSector = 14u;
            const uint32_t effLightsPerSector = (m_config.world_lights_per_sector >= 0)
                ? static_cast<uint32_t>(m_config.world_lights_per_sector)
                : ((isNight || isDusk) ? 8u : 0u);
            procCfg.localLightsPerSector = effLightsPerSector;
            procCfg.useFiniteRadiusLights = true;
            procCfg.emitHorizonAnalyticalLights = true;
            procCfg.lowResTexSize = 16u;
            procCfg.highResTexSize = 128u;
            procCfg.includeHighResTextureUpgrade = true;
            procCfg.enableMeshletClusterLods = true;
            procCfg.enableVirtualizedClusterDags = true;
            procCfg.enablePartitionedCellBvh = m_config.world_partitioned_cell_bvh;
            procCfg.enableProxyBvh = m_config.world_proxy_bvh;
            procCfg.dynamicSwarmPerSector = m_config.world_dynamic_swarm;
            baseSectorSource = std::make_shared<ProceduralWorldGenerator>(procCfg);
            break;
        }
    }

    if (!m_config.cook_world_dir.empty()) {
        CookedWorldCookConfig cookCfg{};
        cookCfg.outputDir = m_config.cook_world_dir;
        const glm::vec3 cookRefPos = m_config.camera_pos.value_or(glm::vec3(0.0f, 0.0f, -72.0f));
        const double cookSectorSize = std::max(1.0, static_cast<double>(m_config.world_sector_size));
        cookCfg.centerSector = SectorCoord{
            static_cast<int32_t>(std::floor(static_cast<double>(cookRefPos.x) / cookSectorSize)),
            static_cast<int32_t>(std::floor(static_cast<double>(cookRefPos.z) / cookSectorSize))
        };
        cookCfg.loadRadiusSectors = m_config.world_load_radius;
        cookCfg.horizonCascadeCount = isStress ? 0u : m_config.world_horizon_cascades;
        cookCfg.horizonRingRadiusTiles = 2;
        cookCfg.workerThreads = 8u;
        cookCfg.worldTime = m_config.world_time;
        cookCfg.lightsPerSector = static_cast<int32_t>(
            (m_config.world_lights_per_sector >= 0) ? m_config.world_lights_per_sector : ((isNight || isDusk) ? 8 : 0));
        const CookedWorldCookStats cs = cookWorldToDirectory(*baseSectorSource, cookCfg);
        const double rawMb = static_cast<double>(cs.uncompressedBytes) / (1024.0 * 1024.0);
        const double compMb = static_cast<double>(cs.compressedBytes) / (1024.0 * 1024.0);
        const double ratio = (cs.uncompressedBytes > 0ull)
            ? (static_cast<double>(cs.compressedBytes) / static_cast<double>(cs.uncompressedBytes))
            : 1.0;
        Logger::info("Cooked Open-World to '{}': {} LOD0 sectors + {} horizon tiles | {:.2f} MB -> {:.2f} MB ({:.2f}x) in {:.1f} ms",
                     m_config.cook_world_dir, cs.sectorsCooked, cs.horizonTilesCooked, rawMb, compMb, ratio, cs.elapsedMs);
        m_config.cook_world_dir.clear();
    }

    m_cookedWorldSource = nullptr;
    if (spec.kind == SceneSourceKind::CookedWorld) {
        std::shared_ptr<CookedBinarySectorSource> cookedSrc = preloadedCookedSrc;
        if (cookedSrc) {
            cookedSrc->setFallbackSource(baseSectorSource);
        } else {
            cookedSrc = std::make_shared<CookedBinarySectorSource>(spec.resolvedPath, baseSectorSource);
            if (!cookedSrc->isValid()) {
                throw std::runtime_error("Failed to load cooked world manifest from: " + spec.resolvedPath);
            }
        }
        Logger::info("Cooked Binary Sector Source Active: '{}' ({} chunks indexed)",
                     spec.resolvedPath, cookedSrc->indexedChunkCount());
        m_cookedWorldSource = cookedSrc.get();
        m_worldSectorSource = std::move(cookedSrc);
    } else {
        m_worldSectorSource = std::move(baseSectorSource);
    }

    WorldStreamerConfig wsCfg{};
    wsCfg.loadRadiusSectors = m_config.world_load_radius;
    wsCfg.unloadRadiusSectors = m_config.world_load_radius + 1;
    wsCfg.highResTexRadiusSectors = 1;
    wsCfg.originRebaseThresholdMeters = std::max(1024.0, static_cast<double>(m_config.world_sector_size) * 8.0);
    wsCfg.workerThreadCount = 4u;
    wsCfg.maxCompletedSectorsIngestedPerFrame = 16u;
    wsCfg.maxSectorsUnloadedPerFrame = 8u;
    wsCfg.horizonCascadeCount = isStress ? 0u : m_config.world_horizon_cascades;
    wsCfg.horizonRingRadiusTiles = 2;
    wsCfg.enableStochasticLodFade = m_config.world_stochastic_lod;
    wsCfg.lodCrossFadeDurationSec = 0.55f;
    wsCfg.viewportHeightPx = static_cast<float>(std::max(1u, m_config.height));
    wsCfg.cameraFovDegrees = m_config.camera_fov.value_or(60.0f);
    m_worldStreamer = std::make_unique<WorldStreamer>(*m_dynamicScene, *m_worldSectorSource, wsCfg);

    if (m_config.world_deform_meshes > 0u) {
        auto addIndexedRingTube = [](MeshDesc& mesh,
                                     const std::vector<glm::vec3>& centers,
                                     const std::vector<float>& radii,
                                     uint32_t sides,
                                     bool capTop) {
            if (centers.size() < 2u || centers.size() != radii.size() || sides < 3u) return;
            const uint32_t baseV = static_cast<uint32_t>(mesh.positions.size());
            const size_t rings = centers.size();
            for (size_t r = 0u; r < rings; ++r) {
                glm::vec3 tangent = (r + 1u < rings) ? (centers[r + 1u] - centers[r]) : (centers[r] - centers[r - 1u]);
                float tLen = glm::length(tangent);
                tangent = (tLen > 1e-5f) ? (tangent / tLen) : glm::vec3(0.0f, 1.0f, 0.0f);
                glm::vec3 upRef = (std::abs(tangent.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
                glm::vec3 right = glm::normalize(glm::cross(upRef, tangent));
                glm::vec3 fwd = glm::cross(tangent, right);
                for (uint32_t s = 0u; s < sides; ++s) {
                    const float a = (static_cast<float>(s) / static_cast<float>(sides)) * 6.28318530f;
                    const glm::vec3 p = centers[r] + (right * std::cos(a) + fwd * std::sin(a)) * radii[r];
                    mesh.positions.push_back(glm::vec4(p, 1.0f));
                }
            }
            for (size_t r = 0u; r + 1u < rings; ++r) {
                const uint32_t row0 = baseV + static_cast<uint32_t>(r * sides);
                const uint32_t row1 = baseV + static_cast<uint32_t>((r + 1u) * sides);
                for (uint32_t s = 0u; s < sides; ++s) {
                    const uint32_t sn = (s + 1u) % sides;
                    mesh.indices.push_back(row0 + s);
                    mesh.indices.push_back(row1 + s);
                    mesh.indices.push_back(row1 + sn);

                    mesh.indices.push_back(row0 + s);
                    mesh.indices.push_back(row1 + sn);
                    mesh.indices.push_back(row0 + sn);
                }
            }
            if (capTop) {
                const uint32_t topTipIdx = static_cast<uint32_t>(mesh.positions.size());
                const glm::vec3 tipDir = glm::normalize(centers.back() - centers[centers.size() - 2u]);
                mesh.positions.push_back(glm::vec4(centers.back() + tipDir * (radii.back() * 1.1f), 1.0f));
                const uint32_t topRow = baseV + static_cast<uint32_t>((rings - 1u) * sides);
                for (uint32_t s = 0u; s < sides; ++s) {
                    const uint32_t sn = (s + 1u) % sides;
                    mesh.indices.push_back(topRow + s);
                    mesh.indices.push_back(topTipIdx);
                    mesh.indices.push_back(topRow + sn);
                }
            }
        };

        auto addIndexedBoxGridSegment = [](MeshDesc& mesh,
                                           uint32_t spanSteps,
                                           float xStart, float xEnd,
                                           float halfChord, float halfThick,
                                           float zSweep, float yBase) {
            // Articulated wing spanwise lofted airfoil section (rigidly welded along spanwise rings)
            const uint32_t baseV = static_cast<uint32_t>(mesh.positions.size());
            constexpr uint32_t kProf = 6u;
            for (uint32_t i = 0u; i <= spanSteps; ++i) {
                const float u = static_cast<float>(i) / static_cast<float>(spanSteps);
                const float x = glm::mix(xStart, xEnd, u);
                const float taper = 1.0f - 0.55f * u;
                const float zOff = zSweep * u * u;
                const float c = halfChord * taper;
                const float h = halfThick * taper;
                const glm::vec3 prof[kProf] = {
                    { x, yBase,        zOff + c },
                    { x, yBase + h,    zOff + c * 0.25f },
                    { x, yBase + h*0.6f, zOff - c * 0.55f },
                    { x, yBase,        zOff - c },
                    { x, yBase - h*0.5f, zOff - c * 0.50f },
                    { x, yBase - h*0.8f, zOff + c * 0.25f }
                };
                for (uint32_t p = 0u; p < kProf; ++p) {
                    mesh.positions.push_back(glm::vec4(prof[p], 1.0f));
                }
            }
            for (uint32_t i = 0u; i < spanSteps; ++i) {
                const uint32_t r0 = baseV + i * kProf;
                const uint32_t r1 = baseV + (i + 1u) * kProf;
                for (uint32_t p = 0u; p < kProf; ++p) {
                    const uint32_t pn = (p + 1u) % kProf;
                    mesh.indices.push_back(r0 + p);
                    mesh.indices.push_back(r1 + p);
                    mesh.indices.push_back(r1 + pn);

                    mesh.indices.push_back(r0 + p);
                    mesh.indices.push_back(r1 + pn);
                    mesh.indices.push_back(r0 + pn);
                }
            }
            // Tip cap
            const uint32_t tipC = static_cast<uint32_t>(mesh.positions.size());
            const float tipX = xEnd + ((xEnd >= xStart) ? 0.14f : -0.14f);
            mesh.positions.push_back(glm::vec4(tipX, yBase, zSweep, 1.0f));
            const uint32_t lastR = baseV + spanSteps * kProf;
            for (uint32_t p = 0u; p < kProf; ++p) {
                const uint32_t pn = (p + 1u) % kProf;
                mesh.indices.push_back(lastR + p);
                mesh.indices.push_back(tipC);
                mesh.indices.push_back(lastR + pn);
            }
        };

        auto buildDeformArchetypeMesh = [&](uint32_t mode, uint32_t seedIdx) -> MeshDesc {
            MeshDesc m{};
            m.blasPolicy = BLASBuildPolicy::DynamicUpdatable;
            m.isOpaque = true;
            m.deferBlasBuild = false;
            const float varScale = 0.92f + 0.18f * static_cast<float>(seedIdx % 5u) * 0.25f;

            if (mode == 0u) {
                // Grounded wind-flexing alpine willow cluster (~628 tris)
                std::vector<glm::vec3> trunkC;
                std::vector<float> trunkR;
                for (uint32_t r = 0u; r < 16u; ++r) {
                    const float t = static_cast<float>(r) / 15.0f;
                    trunkC.emplace_back(0.0f, -0.8f + t * 6.8f * varScale, 0.0f);
                    trunkR.push_back(0.38f * (1.0f - 0.78f * t));
                }
                addIndexedRingTube(m, trunkC, trunkR, 8u, true);

                for (uint32_t b = 0u; b < 5u; ++b) {
                    const float a = static_cast<float>(b) * 1.256637f + static_cast<float>(seedIdx) * 0.37f;
                    const glm::vec3 dir(std::cos(a), 0.0f, std::sin(a));
                    std::vector<glm::vec3> bc;
                    std::vector<float> br;
                    const float startY = 1.6f + 0.55f * static_cast<float>(b % 3u);
                    for (uint32_t s = 0u; s < 10u; ++s) {
                        const float u = static_cast<float>(s) / 9.0f;
                        bc.push_back(dir * (0.20f + u * 2.25f * varScale) + glm::vec3(0.0f, startY + u * 2.9f - 0.7f * u * u, 0.0f));
                        br.push_back(0.20f * (1.0f - 0.72f * u));
                    }
                    addIndexedRingTube(m, bc, br, 4u, true);
                }
            } else if (mode == 1u) {
                // Articulated flapping aerial manta/glider (~680 tris)
                std::vector<glm::vec3> fuseC;
                std::vector<float> fuseR;
                for (uint32_t r = 0u; r < 14u; ++r) {
                    const float u = static_cast<float>(r) / 13.0f;
                    const float z = -2.1f + u * 4.3f;
                    const float rad = std::max(0.06f, 0.30f * std::sin(u * 3.14159f));
                    fuseC.emplace_back(0.0f, 0.0f, z);
                    fuseR.push_back(rad);
                }
                addIndexedRingTube(m, fuseC, fuseR, 8u, true);
                addIndexedBoxGridSegment(m, 16u,  0.26f,  3.5f * varScale, 0.92f, 0.14f, -1.15f, 0.02f);
                addIndexedBoxGridSegment(m, 16u, -0.26f, -3.5f * varScale, 0.92f, 0.14f, -1.15f, 0.02f);
                addIndexedBoxGridSegment(m,  6u,  0.14f,  1.25f, 0.48f, 0.09f, -0.45f, 0.10f);
                addIndexedBoxGridSegment(m,  6u, -0.14f, -1.25f, 0.48f, 0.09f, -0.45f, 0.10f);
            } else {
                // Kinetic twisting crystalline spire + vanes (~600 tris)
                std::vector<glm::vec3> colC;
                std::vector<float> colR;
                for (uint32_t r = 0u; r < 18u; ++r) {
                    const float t = static_cast<float>(r) / 17.0f;
                    colC.emplace_back(0.0f, -0.8f + t * 6.4f * varScale, 0.0f);
                    colR.push_back(0.75f * (1.0f - 0.68f * t) + 0.12f * std::sin(t * 9.42f));
                }
                addIndexedRingTube(m, colC, colR, 12u, true);
                for (uint32_t v = 0u; v < 3u; ++v) {
                    const float a = static_cast<float>(v) * 2.094395f + static_cast<float>(seedIdx) * 0.5f;
                    const glm::vec3 dir(std::cos(a), 0.0f, std::sin(a));
                    std::vector<glm::vec3> vc;
                    std::vector<float> vr;
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        const float u = static_cast<float>(s) / 7.0f;
                        vc.push_back(dir * (0.55f + 0.95f * std::sin(u * 3.14159f)) + glm::vec3(0.0f, 1.4f + u * 3.6f, 0.0f));
                        vr.push_back(0.18f * (1.0f - 0.5f * u));
                    }
                    addIndexedRingTube(m, vc, vr, 4u, true);
                }
            }
            return m;
        };

        m_deformBlasPipeline = std::make_unique<GpuDeformBlasPipeline>(
            device, allocator, m_context->getPipelineCache());
        m_deformBlasPipeline->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
        m_deformBlasPipeline->setRebuildCadence(m_config.world_deform_rebuild_cadence);
        m_deformBlasPipeline->createPipelines(
            loadShaderSPIRV("deform_mesh_vertices.comp.spv"),
            loadShaderSPIRV("deform_mesh_normals.comp.spv"));

        MaterialGPU willowMat{};
        willowMat.albedo = glm::vec4(0.24f, 0.46f, 0.16f, 1.0f);
        willowMat.roughness = 0.62f;
        willowMat.metallic = 0.05f;
        willowMat.albedoTex = 0u;

        MaterialGPU gliderMat{};
        gliderMat.albedo = glm::vec4(0.32f, 0.48f, 0.64f, 1.0f);
        gliderMat.roughness = 0.28f;
        gliderMat.metallic = 0.72f;
        gliderMat.albedoTex = 0u;

        MaterialGPU spireMat{};
        spireMat.albedo = glm::vec4(0.68f, 0.50f, 0.28f, 1.0f);
        spireMat.roughness = 0.34f;
        spireMat.metallic = 0.58f;
        spireMat.albedoTex = 0u;

        const std::array<MaterialHandle, 3> deformMats = {
            m_dynamicScene->createMaterial(willowMat),
            m_dynamicScene->createMaterial(gliderMat),
            m_dynamicScene->createMaterial(spireMat)
        };

        m_openWorldDeformMeshes.reserve(m_config.world_deform_meshes);
        m_openWorldDeformInstances.reserve(m_config.world_deform_meshes);

        uint32_t gridSide = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(m_config.world_deform_meshes)))));
        for (uint32_t di = 0u; di < m_config.world_deform_meshes; ++di) {
            const uint32_t mode = di % 3u;
            MeshDesc desc = buildDeformArchetypeMesh(mode, di);
            std::vector<glm::vec4> restPos = desc.positions;

            const uint32_t gx = di % gridSide;
            const uint32_t gz = di / gridSide;
            const float fx = (static_cast<float>(gx) + 0.5f) / static_cast<float>(gridSide);
            const float fz = (static_cast<float>(gz) + 0.5f) / static_cast<float>(gridSide);
            const double wx = -45.0 + static_cast<double>(fx) * 155.0;
            const double wz = -15.0 + static_cast<double>(fz) * 215.0;
            const double groundY = ProceduralWorldGenerator::sampleHeight(0x5041544857415953ull, wx, wz);
            const double wy = (mode == 1u)
                ? (groundY + 26.0 + 36.0 * static_cast<double>((di * 37u) % 10u) / 9.0)
                : groundY;

            glm::dmat4 xf(1.0);
            xf = glm::translate(xf, glm::dvec3(wx, wy, wz));
            xf = glm::rotate(xf, static_cast<double>(di) * 0.618, glm::dvec3(0.0, 1.0, 0.0));
            const double scale = (mode == 1u) ? 1.35 : 1.45;
            xf = glm::scale(xf, glm::dvec3(scale));

            MeshHandle mh = m_dynamicScene->createMesh(desc);
            if (!mh.isValid()) {
                continue;
            }
            InstanceDesc idesc{};
            idesc.mesh = mh;
            idesc.material = deformMats[mode];
            idesc.visibilityMask = 0xFFu;
            idesc.domain = BvhDomain::Both;
            InstanceHandle ih = m_dynamicScene->createInstanceWorld(idesc, xf);
            if (!ih.isValid()) {
                continue;
            }

            const float phase = static_cast<float>(di) * 0.73f;
            const float amp = (mode == 0u) ? 0.55f : ((mode == 1u) ? 0.65f : 0.75f);
            const float freq = (mode == 0u) ? 2.1f : ((mode == 1u) ? 3.8f : 1.7f);
            if (m_deformBlasPipeline->registerMesh(*m_dynamicScene, mh, restPos, mode, phase, amp, freq)) {
                m_openWorldDeformMeshes.push_back(mh);
                m_openWorldDeformInstances.push_back(ih);
            }
        }
        const uint64_t initTimeline = static_cast<uint64_t>(m_totalFramesRendered) + 1ull;
        m_deformBlasPipeline->finalizeBatch(m_transferManager.get(), m_sceneAsManager.get());
        m_dynamicScene->flushUploads(initTimeline);
        Logger::info("Deforming ALLOW_UPDATE BLAS Batch Active: {} unique meshes ({} tris, {} verts)",
                     m_deformBlasPipeline->getMeshCount(),
                     m_deformBlasPipeline->getTotalTriangles(),
                     m_deformBlasPipeline->getTotalVertices());
    }

    glm::vec3 defaultCamPos(0.0f, 48.0f, -72.0f);
    glm::vec3 defaultCamTarget(60.0f, 38.0f, 240.0f);
    if (spec.kind == SceneSourceKind::BvhStressSah) {
        defaultCamPos = glm::vec3(0.0f, 28.0f, -60.0f);
        defaultCamTarget = glm::vec3(45.0f, 16.0f, 80.0f);
    } else if (spec.kind == SceneSourceKind::BvhStressChurn) {
        defaultCamPos = glm::vec3(0.0f, 65.0f, -80.0f);
        defaultCamTarget = glm::vec3(60.0f, 15.0f, 180.0f);
    } else if (spec.kind == SceneSourceKind::ProceduralWorld ||
               spec.kind == SceneSourceKind::CookedWorld) {
        const double groundY = ProceduralWorldGenerator::sampleHeight(0x5041544857415953ull, 0.0, -72.0);
        defaultCamPos = glm::vec3(0.0f, static_cast<float>(groundY) + 48.0f, -72.0f);
        defaultCamTarget = glm::vec3(60.0f, static_cast<float>(groundY) + 38.0f, 240.0f);
    }
    const glm::vec3 camPos = m_config.camera_pos.value_or(defaultCamPos);
    const glm::vec3 camTarget = m_config.camera_target.value_or(defaultCamTarget);
    const glm::vec3 camUp = m_config.camera_up.value_or(glm::vec3(0.0f, 1.0f, 0.0f));
    const float camFov = m_config.camera_fov.value_or(60.0f);

    if (m_camera) {
        m_camera->setDefaultFraming(camPos, camTarget, camFov);
        m_camera->lookAt(camPos, camTarget, camUp);
        m_camera->setFov(camFov);
        m_camera->setSceneScale(30000.0f, 120.0f, camTarget);
        m_camera->setDynamicScaling(false);
    }

    m_sceneData = SceneData{};
    m_sceneData.boundsMin = glm::vec3(-30000.0f, -500.0f, -30000.0f);
    m_sceneData.boundsMax = glm::vec3(30000.0f, 2200.0f, 30000.0f);
    m_sceneData.sceneRadius = 30000.0f;
    m_sceneData.focalRadius = 120.0f;
    m_sceneData.focalDistance = 120.0f;
    m_sceneData.centralTarget = camTarget;
    m_sceneData.hasDomeLight = true;
    m_sceneData.domeLightIntensity = 1.0f;
    m_sceneHasNonOpaque = false;
    m_sceneHasAlphaMask = false;
    m_sceneHasAlphaShadow = false;
    m_openWorldSetSecondaryDist = (m_config.distance_clamping && m_config.max_secondary_distance <= 0.0f);

    m_openWorldOrigin = glm::dvec3(0.0, 0.0, 0.0);
    m_openWorldSimTimeSec = 0.0f;
    m_prevOpenWorldSimTimeSec = 0.0f;
    m_resetRawAccumOnly = false;
    m_openWorldLastTlasHandle = VK_NULL_HANDLE;
    m_openWorldLastProxyTlasHandle = VK_NULL_HANDLE;
    m_openWorldLastTexCount = 0u;
    m_openWorldDescriptorsDirtySlots = { true, true };
    m_openWorldLastSceneMutationCount = 0u;

    const uint64_t initTimeline = static_cast<uint64_t>(m_totalFramesRendered) + 1ull;
    const uint64_t initCompleted = (m_totalFramesRendered >= MAX_FRAMES_IN_FLIGHT)
        ? static_cast<uint64_t>(m_totalFramesRendered - MAX_FRAMES_IN_FLIGHT)
        : 0ull;
    const auto startKick = std::chrono::steady_clock::now();
    for (int k = 0; k < 100; ++k) {
        m_worldStreamer->update(glm::dvec3(camPos), initTimeline);
        m_dynamicScene->tickStreaming(initCompleted, initTimeline);
        m_dynamicScene->flushUploads(initTimeline);
        const auto& wsStats = m_worldStreamer->stats();
        const bool innerReady = (wsStats.residentSectors >= 4u);
        const bool horizonReady = (wsCfg.horizonCascadeCount == 0u || !m_worldSectorSource->supportsHorizonCascades() || wsStats.visibleHorizonTiles > 0u);
        if (innerReady && horizonReady && m_dynamicScene->aliveInstanceCount() > 0u) {
            break;
        }
        const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - startKick).count();
        if (elapsedMs > 650) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(3));
    }

    if (m_openWorldSetSecondaryDist) {
        const double horizonM = m_worldStreamer ? m_worldStreamer->stats().horizonDrawDistanceMeters : 0.0;
        const float sectorReachM = static_cast<float>(std::max(1, m_config.world_load_radius) * 2 + 1) * m_config.world_sector_size * 1.25f;
        m_config.max_secondary_distance = std::max({ 2500.0f, sectorReachM, static_cast<float>(horizonM * 1.15) });
    }

    syncDynamicScenePointers();
    Logger::info("Open-World Streaming Mode Active (source: {}, time={}, lightsPerSector={}, loadRadius={}, sectorSize={:.1f}m, horizon={:.1f}km)",
                 getActiveSceneName(), m_config.world_time,
                 (m_config.world_lights_per_sector >= 0) ? m_config.world_lights_per_sector : ((isNight || isDusk) ? 8 : 0),
                 m_config.world_load_radius, m_config.world_sector_size,
                 m_worldStreamer->stats().horizonDrawDistanceMeters * 0.001);
}

void Engine::syncOpenWorldSceneIndex() {
    int owIdx = -1;
    for (size_t i = 0; i < m_availableScenes.size(); ++i) {
        if (m_availableScenes[i].kind == m_activeSceneSpec.kind &&
            m_availableScenes[i].filepath == m_activeSceneSpec.resolvedPath) {
            owIdx = static_cast<int>(i);
            break;
        }
    }
    if (owIdx < 0 && !m_activeSceneSpec.resolvedPath.empty()) {
        std::error_code ec;
        const std::filesystem::path targetPath = std::filesystem::weakly_canonical(m_activeSceneSpec.resolvedPath, ec);
        for (size_t i = 0; i < m_availableScenes.size(); ++i) {
            if (m_availableScenes[i].kind == m_activeSceneSpec.kind) {
                std::error_code entryEc;
                const std::filesystem::path entryPath = std::filesystem::weakly_canonical(m_availableScenes[i].filepath, entryEc);
                if (!ec && !entryEc && entryPath == targetPath) {
                    owIdx = static_cast<int>(i);
                    break;
                }
            }
        }
    }
    m_currentSceneIndex = owIdx;
    if (m_sceneManager) {
        m_sceneManager->setCurrentSceneIndex(owIdx);
    }
}

void Engine::shutdownActiveScene() {
    if (m_context) {
        vkDeviceWaitIdle(m_context->getDevice());
    }
    if (m_worldStreamer) {
        m_worldStreamer->shutdown(static_cast<uint64_t>(m_totalFramesRendered) + 100ull);
        m_worldStreamer.reset();
    }
    if (m_asyncAsManager) {
        m_asyncAsManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_sceneAsManager) {
        m_sceneAsManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_asyncTransferManager) {
        m_asyncTransferManager->waitIdle();
    }
    if (m_transferManager) {
        m_transferManager->waitIdle();
    }

    m_deformBlasPipeline.reset();
    m_openWorldDeformInstances.clear();
    m_openWorldDeformMeshes.clear();
    m_openWorldSunLight = LightHandle{};
    m_dynamicScene.reset();
    m_cookedWorldSource = nullptr;
    m_worldSectorSource.reset();
    m_openWorldProxyTlasUpdate.reset();
    m_openWorldDynamicTlasUpdate.reset();
    m_spatialLightGrid.reset();
    m_tetCageRuntime.reset();
    m_windSim.reset();
    m_useSpatialLightGrid = false;
    m_asyncAsManager.reset();
    m_sceneAsManager.reset();
    m_asyncTransferManager.reset();

    if (m_deletionQueue) {
        m_deletionQueue->flushAll();
    }

    m_tlasUpdatePipeline.reset();
    if (m_context) {
        m_tlasUpdatePipeline = std::make_unique<GpuTlasUpdatePipeline>(
            m_context->getDevice(),
            m_context->getAllocator(),
            m_context->hasSubgroupSizeControl(),
            m_context->getPipelineCache()
        );
        m_tlasUpdatePipeline->setTimestampPeriod(m_context->getDeviceProperties().limits.timestampPeriod);
        initTlasUpdatePipeline();
    }

    m_triangleBuffer = nullptr;
    m_materialBuffer = nullptr;
    m_materialArchetypeBuffer = nullptr;
    m_shadeMaterialBuffer = nullptr;
    m_lightBuffer = nullptr;
    m_lightTreeBuffer = nullptr;
    m_envImportanceBuffer = nullptr;
    m_envNeeEnabled = false;
    m_instanceBuffer = nullptr;
    m_tlas = nullptr;
    m_asManager = nullptr;
    m_environmentMap = nullptr;
    m_dummyWhite = nullptr;
    m_dummyNormal = nullptr;
    m_blueNoiseTexture = nullptr;

    m_numTriangles = 0;
    m_numInstancedTriangles = 0;
    m_numOpaqueTriangles = 0;
    m_numMaterials = 0;
    m_numLights = 0;
    m_numInstances = 1;
    m_sceneHasNonOpaque = false;
    m_sceneHasAlphaMask = false;
    m_sceneHasAlphaShadow = false;

    m_openWorldOrigin = glm::dvec3(0.0, 0.0, 0.0);
    m_openWorldSimTimeSec = 0.0f;
    m_prevOpenWorldSimTimeSec = 0.0f;
    m_resetRawAccumOnly = false;
    m_openWorldLastTlasHandle = VK_NULL_HANDLE;
    m_openWorldLastProxyTlasHandle = VK_NULL_HANDLE;
    m_openWorldLastTexCount = 0u;
    m_openWorldDescriptorsDirtySlots = { true, true };
    m_openWorldLastSceneMutationCount = 0u;
    m_pendingOpenWorldTeleport = 0;
    m_pendingWorldTimeChange = false;
    m_pendingWorldTime.clear();
    m_activeSceneSpec = ResolvedSceneSpec{};
    if (m_openWorldSetSecondaryDist) {
        m_config.max_secondary_distance = 0.0f;
        m_openWorldSetSecondaryDist = false;
    }
}

void Engine::switchToStreamingWorldScene(const ResolvedSceneSpec& spec) {
    if (!m_context) {
        return;
    }
    VkDevice device = m_context->getDevice();
    if (m_mgpu) {
        m_mgpu->waitWorkerIdle();
    }
    vkDeviceWaitIdle(device);
    if (m_mgpu && m_mgpu->getSecondaryContext()) {
        vkDeviceWaitIdle(m_mgpu->getSecondaryContext()->getDevice());
    }

    if (m_config.mgpu_mode != MultiGpuMode::Off) {
        Logger::info("Open-World Streaming mode active; forcing Single-GPU execution.");
        m_config.mgpu_mode = MultiGpuMode::Off;
    }
    if (m_mgpu) {
        m_mgpu->setMode(MultiGpuMode::Off);
    }

    if (m_videoBillboard) {
        m_videoBillboard->reset();
    }
    shutdownActiveScene();
    if (m_sceneManager) {
        m_sceneManager->clearSceneData();
        syncScenePointers();
    }
    if (m_inputController) {
        m_inputController->setCoasterScene(false, false);
        m_inputController->setRailCameraActive(false);
    }

    m_config.camera_pos.reset();
    m_config.camera_target.reset();
    m_config.camera_up.reset();
    m_config.camera_fov.reset();
    m_config.scene_path = spec.resolvedPath;
    if (m_mgpu) {
        m_mgpu->setConfig(m_config);
    }

    initStreamingWorldScene(spec);
    syncOpenWorldSceneIndex();

    if (m_tlas && m_tlas->getHandle() != VK_NULL_HANDLE) {
        updateSceneDescriptors();
    }
    m_openWorldDescriptorsDirtySlots = { true, true };

    if (m_inputController) {
        m_inputController->setSceneTarget(m_sceneData.centralTarget, m_sceneData.focalRadius);
    }

    m_frameIndex = m_config.rng_seed << 20;
    m_coasterSimTime = 0.0f;
    m_coasterLastEvalTime = -999.0f;
    m_coasterLastLookYaw = 0.0f;
    m_coasterLastLookPitch = 0.0f;
    m_coasterWasTethered = false;
    m_dynamicWavefrontBounces = m_config.max_bounces;
    m_resetAccumulation = true;
    m_temporalResetRequested = true;
    m_hasPrevReblurCamera = false;
    if (m_causticsPipeline) {
        m_causticsPipeline->resetHistory();
    }
    m_frameTimesMs.clear();
    m_lastFrameWasUpwaysBandParallel = false;
    m_lastFrameWasReblurBandParallel = false;
    if (m_mgpuCoordinator) {
        m_mgpuCoordinator->resetUpwaysBandBalance();
    }
    if (m_wavefrontPipeline) {
        m_wavefrontPipeline->resetAdaptiveCoherence();
    }

    Logger::info("Switched to Streaming World scene '{}' (Index: {}).", spec.displayName, m_currentSceneIndex);
}

void Engine::syncDynamicScenePointers() {
    if (!m_dynamicScene) {
        m_triangleBuffer = nullptr;
        m_materialBuffer = nullptr;
        m_materialArchetypeBuffer = nullptr;
        m_shadeMaterialBuffer = nullptr;
        m_lightBuffer = nullptr;
        m_lightTreeBuffer = nullptr;
        m_instanceBuffer = nullptr;
        m_tlas = nullptr;
        m_asManager = m_sceneAsManager.get();
        if (m_tlasUpdatePipeline) {
            m_tlasUpdatePipeline->setShaderInstanceBuffer(nullptr);
        }
        syncEnvironmentPointers();
        return;
    }

    m_triangleBuffer = isOpenWorldActive()
        ? m_dynamicScene->getDummyTriangleBuffer()
        : m_dynamicScene->getTriangleBuffer();
    m_materialBuffer = m_dynamicScene->getMaterialBuffer();
    m_materialArchetypeBuffer = m_dynamicScene->getMaterialArchetypeBuffer();
    m_shadeMaterialBuffer = m_dynamicScene->getShadeMaterialBuffer();
    m_lightBuffer = m_dynamicScene->getLightBuffer();
    m_lightTreeBuffer = m_dynamicScene->getLightTreeBuffer();
    m_instanceBuffer = m_dynamicScene->getInstanceBuffer();
    m_tlas = m_dynamicScene->getTlas();
    m_asManager = m_sceneAsManager.get();
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->setShaderInstanceBuffer(m_instanceBuffer);
    }

    syncEnvironmentPointers();

    if (isOpenWorldActive()) {
        m_numTriangles = m_dynamicScene->getTotalTriangleCount();
        m_numInstancedTriangles = m_numTriangles;
        m_numInstances = static_cast<uint32_t>(m_dynamicScene->aliveInstanceCount());
        m_numOpaqueTriangles = m_dynamicScene->getTotalOpaqueTriangleCount();
        m_numMaterials = m_dynamicScene->getMaterialSlotCount();
        m_numLights = m_dynamicScene->getActiveLightCount();
    }
}

void Engine::teleportOpenWorld(int action) {
    if (!isOpenWorldActive() || !m_camera || action == 0) {
        return;
    }
    const glm::dvec3 currentWorldPos = m_openWorldOrigin + glm::dvec3(m_camera->getPosition());
    glm::dvec3 targetWorldPos = currentWorldPos;
    const bool isProceduralTerrain = (m_activeSceneSpec.kind == SceneSourceKind::ProceduralWorld ||
                                      m_activeSceneSpec.kind == SceneSourceKind::CookedWorld);
    auto groundYAt = [&](double wx, double wz) -> double {
        return isProceduralTerrain
            ? ProceduralWorldGenerator::sampleHeight(0x5041544857415953ull, wx, wz)
            : 0.0;
    };

    if (action == 1) {
        const double tx = currentWorldPos.x + 5000.0;
        const double tz = currentWorldPos.z + 2500.0;
        targetWorldPos = glm::dvec3(tx, groundYAt(tx, tz) + 35.0, tz);
    } else if (action == 2) {
        const double tx = 50000.0;
        const double tz = 50000.0;
        targetWorldPos = glm::dvec3(tx, groundYAt(tx, tz) + 35.0, tz);
    } else if (action == 3) {
        targetWorldPos = glm::dvec3(0.0, groundYAt(0.0, -72.0) + 32.0, -72.0);
    }

    const glm::vec3 newRelPos = glm::vec3(targetWorldPos - m_openWorldOrigin);
    m_camera->setPose(newRelPos, m_camera->getYaw(), m_camera->getPitch());
    m_camera->resetPrevViewProj();
    m_hasPrevReblurCamera = false;
    m_resetAccumulation = true;
    m_temporalResetRequested = true;
    Logger::info("Open-World Teleport ({}): target world position ({:.1f}, {:.1f}, {:.1f}) m",
                 action == 1 ? "+5 km" : (action == 2 ? "+50 km" : "Origin"),
                 targetWorldPos.x, targetWorldPos.y, targetWorldPos.z);
}

void Engine::applyOpenWorldTimeOfDay(const std::string& worldTime) {
    std::string norm = worldTime;
    std::transform(norm.begin(), norm.end(), norm.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (norm != "day" && norm != "dusk" && norm != "night") {
        Logger::warn("Ignoring unknown Open-World time of day '{}'", worldTime);
        return;
    }
    if (!isOpenWorldActive()) {
        m_config.world_time = norm;
        return;
    }
    if (m_config.world_time == norm) {
        return;
    }

    if (m_context) {
        vkDeviceWaitIdle(m_context->getDevice());
    }
    m_config.world_time = norm;
    m_config.world_time_explicit = true;

    if (m_sceneEnvironment) {
        m_sceneEnvironment->loadForStreamingWorld(m_config.world_time, m_config.hdri_path, m_config);
        syncEnvironmentPointers();
    }
    if (m_dynamicScene && m_openWorldSunLight.isValid()) {
        m_dynamicScene->updateLight(m_openWorldSunLight, makeStreamingWorldSunLight(m_config.world_time));
        const uint64_t tl = static_cast<uint64_t>(m_totalFramesRendered) + 1ull;
        m_dynamicScene->flushUploads(tl);
    }
    syncDynamicScenePointers();
    m_openWorldDescriptorsDirtySlots = { true, true };
    if (m_tlas && m_tlas->getHandle() != VK_NULL_HANDLE) {
        updateSceneDescriptors();
    }
    m_resetAccumulation = true;
    m_temporalResetRequested = true;
    m_hasPrevReblurCamera = false;
    if (!m_config.headless) {
        m_frameTimesMs.clear();
    }
    Logger::info("Open-World Time of Day switched to '{}'", m_config.world_time);
}

void Engine::updateOpenWorldStreaming(uint64_t completedTimeline, uint64_t currentTimeline, float deltaTimeSec) {
    if (!isOpenWorldActive()) {
        return;
    }
    const glm::vec3 relPos = m_camera ? m_camera->getPosition() : glm::vec3(0.0f);
    const glm::dvec3 camWorldPos = m_openWorldOrigin + glm::dvec3(relPos);

    m_worldStreamer->setStochasticLodFadeEnabled(m_config.world_stochastic_lod);
    m_worldStreamer->update(camWorldPos, currentTimeline, deltaTimeSec);

    const glm::dvec3 newOrigin = m_dynamicScene->getWorldOrigin();
    if (newOrigin != m_openWorldOrigin) {
        const glm::dvec3 originDelta = newOrigin - m_openWorldOrigin;
        if (m_camera) {
            m_camera->shiftOrigin(glm::vec3(originDelta));
        }
        m_openWorldOrigin = newOrigin;
    }

    m_dynamicScene->tickStreaming(completedTimeline, currentTimeline);
    if (m_dynamicScene->flushUploads(currentTimeline)) {
        m_openWorldDescriptorsDirtySlots[0] = true;
        m_openWorldDescriptorsDirtySlots[1] = true;
    }

    const auto& dsStats = m_dynamicScene->getStreamingStats();
    const auto& wsStats = m_worldStreamer->stats();
    const uint64_t mutationCount = dsStats.meshesPromotedTotal + dsStats.texturesPromotedTotal +
                                   dsStats.meshesEvictedTotal + dsStats.texturesEvictedTotal +
                                   wsStats.clusterPromotionsTotal + wsStats.clusterDemotionsTotal +
                                   wsStats.horizonSwapsTotal + wsStats.sectorsUnloadedTotal +
                                   wsStats.crossFadesCompletedTotal;
    if (mutationCount != m_openWorldLastSceneMutationCount ||
        wsStats.activeCrossFades > 0u ||
        (m_deformBlasPipeline && m_deformBlasPipeline->getMeshCount() > 0u)) {
        m_openWorldLastSceneMutationCount = mutationCount;
        m_resetRawAccumOnly = true;
    }
}

void Engine::recordGpuTlasUpdate(VkCommandBuffer cmd, uint32_t frameSlot, bool updateMode) {
    if (m_tlasUpdatePipeline && m_asManager && m_tlas) {
        m_tlasUpdatePipeline->recordGpuTlasUpdate(cmd, frameSlot, m_asManager, m_tlas, updateMode);
    }
}

void Engine::updateInstanceTransform(uint32_t index, const glm::mat4& transform) {
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->updateInstanceTransform(index, transform, m_sceneData.instances);
    }
}

void Engine::markTlasDirty() {
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->markDirty();
    }
}

void Engine::updateAnimatedInstances(float frameDelta) {
    if (m_tlasUpdatePipeline) {
        m_tlasUpdatePipeline->updateAnimatedInstances(
            frameDelta,
            m_config.animate_objects,
            m_config.animation_speed,
            m_sceneData.animatedInstances,
            m_sceneData.instances
        );
    }
}



void Engine::initSyncObjects() {
    VkDevice device = m_context->getDevice();
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        vkCreateSemaphore(device, &semInfo, nullptr, &m_rtCompleteSemaphores[i]);
    }
}

void Engine::initQueryPool() {
    VkDevice device = m_context->getDevice();
    VkQueryPoolCreateInfo queryInfo{};
    queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = QUERIES_PER_FRAME * MAX_FRAMES_IN_FLIGHT; // 6 timestamps per frame in flight
    vkCreateQueryPool(device, &queryInfo, nullptr, &m_queryPool);

    m_timestampPeriod = m_context->getDeviceProperties().limits.timestampPeriod;
    Logger::info("GPU Timestamp Profiler initialized (period: {:.2f} ns/tick, {} queries/frame)", m_timestampPeriod, QUERIES_PER_FRAME);
}

void Engine::setCameraMode(bool active) {
    if (m_inputController) {
        m_inputController->setCameraMode(active);
    }
}

bool Engine::isCameraMode() const {
    return m_inputController ? m_inputController->isCameraMode() : false;
}

void Engine::setMgpuMode(MultiGpuMode mode) {
    m_pendingMgpuModeChange = true;
    m_newMgpuMode = mode;
}

bool Engine::handleEvent(const SDL_Event& e) {
    if (e.type == SDL_EVENT_QUIT) {
        return false;
    }
    if (e.type == SDL_EVENT_WINDOW_MINIMIZED || e.type == SDL_EVENT_WINDOW_OCCLUDED) {
        m_isMinimized = true;
    } else if (e.type == SDL_EVENT_WINDOW_RESTORED || e.type == SDL_EVENT_WINDOW_EXPOSED) {
        m_isMinimized = false;
    }

    if (m_inputController) {
        return m_inputController->handleEvent(e);
    }
    return false;
}

void Engine::updateInput() {
    auto now = std::chrono::high_resolution_clock::now();
    float dt = std::chrono::duration<float>(now - m_lastFrameTime).count();
    m_lastFrameTime = now;
    if (dt <= 0.0f) {
        dt = 0.016f;
    } else if (dt > 0.1f) {
        dt = 0.1f;
    }

    if (m_inputController) {
        m_inputController->update(dt, m_gpuCenterDepth, m_hasGpuCenterDepth);
    }
}

void Engine::renderFrame() {
    if (m_presentation) {
        m_presentation->beginFrame(m_currentFrame, m_totalFramesRendered, m_config);
        m_lastPresentationTimeMs = m_presentation->getLastPresentationTimeMs();
        m_presentationTimesMs = m_presentation->getPresentationTimesMs();
        m_currentFrameStartTime = m_presentation->getCurrentFrameStartTime();
    }
    VkDevice device = m_context->getDevice();
    VkQueue queue = m_context->getGraphicsQueue();

    if (m_transferManager) {
        m_transferManager->reclaimCompleted();
    }
    if (m_asManager) {
        m_asManager->pollAsyncBlasBuilds(m_deletionQueue.get(), m_totalFramesRendered);
    }
    if (m_deletionQueue && m_totalFramesRendered >= MAX_FRAMES_IN_FLIGHT) {
        m_deletionQueue->flush(m_totalFramesRendered - MAX_FRAMES_IN_FLIGHT);
    }

    // Read back center pixel G-buffer depth from completed frame slot
    if (m_totalFramesRendered >= 1 && m_centerDepthBuffers[m_currentFrame]) {
        m_centerDepthBuffers[m_currentFrame]->invalidate();
        const uint16_t* raw16 = static_cast<const uint16_t*>(m_centerDepthBuffers[m_currentFrame]->map());
        if (raw16) {
            float depth = halfToFloat(raw16[3]);
            if (depth > 0.05f && depth < 9000.0f) {
                m_gpuCenterDepth = depth;
                m_hasGpuCenterDepth = true;
            } else {
                m_hasGpuCenterDepth = false;
            }
            m_centerDepthBuffers[m_currentFrame]->unmap();
        }
    }


    // Read back GPU query timestamps from slot m_currentFrame's completed frame
    if (m_totalFramesRendered >= MAX_FRAMES_IN_FLIGHT) {
        uint32_t qBase = m_currentFrame * QUERIES_PER_FRAME;
        uint64_t timestamps[QUERIES_PER_FRAME] = {0};
        vkGetQueryPoolResults(device, m_queryPool, qBase, QUERIES_PER_FRAME, sizeof(timestamps), timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        double gpuRtMs = 0.0;
        if (timestamps[1] > timestamps[0]) {
            gpuRtMs = (timestamps[1] - timestamps[0]) * m_timestampPeriod * 1e-6;
        }
        double gpuTonemapMs = 0.0;
        if (timestamps[3] > timestamps[2]) {
            gpuTonemapMs = (timestamps[3] - timestamps[2]) * m_timestampPeriod * 1e-6;
        }
        double gpuUpwaysMs = 0.0;
        if (timestamps[5] > timestamps[4]) {
            gpuUpwaysMs = (timestamps[5] - timestamps[4]) * m_timestampPeriod * 1e-6;
        }
        double gpuCausticsMs = 0.0;
        if (m_slotWroteCausticsQuery[m_currentFrame] && timestamps[7] > timestamps[6]) {
            gpuCausticsMs = (timestamps[7] - timestamps[6]) * m_timestampPeriod * 1e-6;
        }
        m_slotWroteCausticsQuery[m_currentFrame] = false;
        if (gpuRtMs > 10000.0) gpuRtMs = 0.0;
        if (gpuTonemapMs > 10000.0) gpuTonemapMs = 0.0;
        if (gpuUpwaysMs > 10000.0) gpuUpwaysMs = 0.0;
        if (gpuCausticsMs > 10000.0) gpuCausticsMs = 0.0;


        double secGpuMs = 0.0;
        double secTransferMs = 0.0;
        if (m_mgpu && m_mgpu->isMultiGpuActive()) {
            m_mgpu->collectSecondaryTimestamps(m_currentFrame);
            secGpuMs = m_mgpu->getSecondaryGpuTimeMs();
            secTransferMs = m_mgpu->getSecondaryTransferTimeMs();
        }
        double totalGpuMs = 0.0;
        if (m_mgpu && m_mgpu->isMultiGpuActive()) {
            if (m_slotWasBandParallel[m_currentFrame]) {
                totalGpuMs = m_config.double_buffered_shared_mem
                    ? std::max(gpuRtMs + gpuUpwaysMs + gpuTonemapMs, secGpuMs + secTransferMs)
                    : (std::max(gpuRtMs, secGpuMs + secTransferMs) + gpuTonemapMs + gpuUpwaysMs);
            } else {
                totalGpuMs = std::max(gpuRtMs, secGpuMs) + gpuTonemapMs + gpuUpwaysMs;
            }
        } else {
            totalGpuMs = gpuRtMs + gpuTonemapMs + gpuUpwaysMs;
        }

        bool completedSlotSkipped = m_slotSkippedRayTracing[m_currentFrame];
        m_lastTonemapMs = gpuTonemapMs;
        m_lastUpwaysMs = gpuUpwaysMs;
        m_lastCausticsMs = gpuCausticsMs;
        if (m_denoiser && m_denoiser->isInitialized()) {
            m_denoiser->collectQueryResultsForSlot(m_currentFrame);
        }
        if (m_reblurDenoiser && m_reblurDenoiser->isInitialized()) {
            m_reblurDenoiser->collectQueryResultsForSlot(m_currentFrame);
        }
        if (m_nrcManager && m_nrcManager->isInitialized()) {
            m_nrcManager->collectQueryResultsForSlot(m_currentFrame);
        }
        if (m_superResolution && m_superResolution->getFsrUpscaler()) {
            m_superResolution->getFsrUpscaler()->collectQueryResultsForSlot(m_currentFrame);
        }
        const bool recordBvhTimingSample = (m_totalFramesRendered >= m_config.warmup_frames + MAX_FRAMES_IN_FLIGHT);
        if (m_tlasUpdatePipeline) {
            m_tlasUpdatePipeline->collectTimestampsForSlot(m_currentFrame, recordBvhTimingSample);
        }
        if (m_openWorldProxyTlasUpdate) {
            m_openWorldProxyTlasUpdate->collectTimestampsForSlot(m_currentFrame, recordBvhTimingSample);
        }
        if (m_openWorldDynamicTlasUpdate) {
            m_openWorldDynamicTlasUpdate->collectTimestampsForSlot(m_currentFrame, recordBvhTimingSample);
        }
        if (m_spatialLightGrid) {
            m_spatialLightGrid->collectTimestampsForSlot(m_currentFrame, recordBvhTimingSample);
        }
        if (m_deformBlasPipeline) {
            m_deformBlasPipeline->collectTimestampsForSlot(m_currentFrame, recordBvhTimingSample);
        }
        bool isMgpuActive = m_mgpu && m_mgpu->isMultiGpuActive();

        if (!completedSlotSkipped) {
            m_lastGpuRtMs = gpuRtMs;
            m_lastSecGpuMs = secGpuMs;
            if (isMgpuActive && m_slotWasBandParallel[m_currentFrame] && m_mgpuCoordinator) {
                const double primBandMs = m_config.double_buffered_shared_mem
                    ? (gpuRtMs + gpuUpwaysMs + gpuTonemapMs)
                    : gpuRtMs;
                const double secBandMs = secGpuMs + secTransferMs;
                const bool slotWasReblur = m_slotWasReblurBandParallel[m_currentFrame];
                const uint32_t effHalo = slotWasReblur ? REBLUR_DEFAULT_BAND_HALO_LR : m_config.upways_band_halo;
                const uint32_t fullHrH = slotWasReblur ? m_config.getRenderHeight() : m_config.height;
                m_mgpuCoordinator->updateUpwaysBandBalance(
                    primBandMs, secBandMs,
                    m_config.getRenderHeight(), fullHrH,
                    effHalo, m_config.upways_dynamic_band_balance
                );
            }

            if (m_wavefrontPipeline) {
                if (m_totalFramesRendered >= MAX_FRAMES_IN_FLIGHT) {
                    m_lastWavefrontProfile = m_wavefrontPipeline->getProfilingData(m_currentFrame, m_timestampPeriod, m_config.max_bounces);
                    if (m_lastWavefrontProfile.valid && !m_lastWavefrontProfile.bounces.empty()) {
                        if (m_config.enable_nrc) {
                            // NRC terminates diffuse rays early while specular/dielectric chains
                            // still require full depth; preserve max_bounces.
                            m_dynamicWavefrontBounces = m_config.max_bounces;
                        } else {
                            uint32_t activeBouncesCount = static_cast<uint32_t>(m_lastWavefrontProfile.bounces.size());
                            m_dynamicWavefrontBounces = activeBouncesCount;
                        }
                    }
                    static int wfProfCount = 0;
                    bool isBenchmarkMilestone = m_config.benchmark && (++wfProfCount == 10 || (m_config.frame_limit > 0 && m_totalFramesRendered + 1 >= m_config.frame_limit));
                    if (isBenchmarkMilestone || getenv("PATHWAYS_PROFILE_WF")) {
                        m_wavefrontPipeline->printProfilingBreakdown(m_currentFrame, m_timestampPeriod, m_config.max_bounces);
                    }
                }
            }

            if (totalGpuMs > 0.01) {
                m_lastActiveRenderFrameTimeMs = totalGpuMs;
                m_lastFrameTimeMs = totalGpuMs;
                if (m_totalFramesRendered >= m_config.warmup_frames + MAX_FRAMES_IN_FLIGHT) {
                    m_frameTimesMs.push_back(m_lastFrameTimeMs);
                    if (!m_config.headless && m_frameTimesMs.size() > 60) {
                        m_frameTimesMs.erase(m_frameTimesMs.begin());
                    }
                    WavefrontStageSample wfSample;
                    if (m_lastWavefrontProfile.valid) {
                        wfSample.classifyMs = m_lastWavefrontProfile.classifyMs;
                        uint32_t traceW = (m_config.render_scale < 1.0f && m_config.upscaler_mode != UpscalerMode::None) ?
                            static_cast<uint32_t>(m_config.width * m_config.render_scale) : m_config.width;
                        uint32_t traceH = (m_config.render_scale < 1.0f && m_config.upscaler_mode != UpscalerMode::None) ?
                            static_cast<uint32_t>(m_config.height * m_config.render_scale) : m_config.height;
                        wfSample.primaryRays = static_cast<uint64_t>(traceW) * traceH * m_config.spp;
                        for (const auto& bp : m_lastWavefrontProfile.bounces) {
                            wfSample.bounces.push_back({bp.shadeMs, bp.shadowMs, bp.intersectMs, bp.gapBeforeShadeMs, bp.gapBeforeShadowMs, bp.gapBeforeIntersectMs, bp.activeCount, bp.nextCount, bp.shadowCount});
                        }
                    }
                    recordFrameTally(totalGpuMs, gpuRtMs, secGpuMs, gpuTonemapMs, wfSample.bounces.empty() ? nullptr : &wfSample);
                    if (isOpenWorldActive() && totalGpuMs > 25.0) {
                        static uint32_t s_spikeLogs = 0u;
                        if (s_spikeLogs < 8u) {
                            s_spikeLogs++;
                            const size_t pendingBlas = m_asyncAsManager ? m_asyncAsManager->getPendingAsyncBlasBatchCount() : 0u;
                            const uint32_t tlasCap = m_tlasUpdatePipeline ? m_tlasUpdatePipeline->getInstanceCapacity() : 0u;
                            Logger::warn("[OpenWorld Hitch] frame={} totalGpu={:.2f}ms rt={:.2f}ms classify={:.2f}ms pres={:.2f}ms pendingBlas={} tlasCap={} rebases={}",
                                         m_totalFramesRendered, totalGpuMs, gpuRtMs,
                                         m_lastWavefrontProfile.valid ? m_lastWavefrontProfile.classifyMs : 0.0,
                                         m_lastPresentationTimeMs, pendingBlas, tlasCap,
                                         m_worldStreamer ? m_worldStreamer->stats().originRebasesTotal : 0ull);
                        }
                    }
                }
            }
        } else if (m_lastActiveRenderFrameTimeMs > 0.01) {
            // Keep reported frame time locked to the last active rendering frame
            m_lastFrameTimeMs = m_lastActiveRenderFrameTimeMs;
        }

        // Update Dynamic Quality Governor with measured GPU timings
        if (m_governor && m_config.adaptive_spp) {
            bool isMgpuSample = (m_mgpu && m_mgpu->isMultiGpuActive() &&
                                (m_config.mgpu_mode == MultiGpuMode::SampleParallel));
            float activeRtMs = static_cast<float>((m_mgpu && m_mgpu->isMultiGpuActive()) ? std::max(gpuRtMs, secGpuMs) : gpuRtMs);
            m_governor->update(m_currentFrame, activeRtMs, static_cast<float>(gpuTonemapMs), m_cameraMovedLastFrame, isMgpuSample);
        }
    }

    // Check if background asynchronous scene loading completed
    if (m_sceneManager) {
        PreparedScenePayload loadedPayload;
        std::string loadedPath;
        if (m_sceneManager->pollAsyncLoadingPrepared(loadedPayload, loadedPath)) {
            applyLoadedScene(std::move(loadedPayload), loadedPath);
        }
    }

    if (m_pendingSceneChange) {
        std::string targetPath = m_pendingScenePath;
        m_pendingSceneChange = false;
        requestSceneChange(targetPath);
    }

    if (m_pendingWorldTimeChange) {
        m_pendingWorldTimeChange = false;
        applyOpenWorldTimeOfDay(m_pendingWorldTime);
    }

    if (m_pendingHdriReload && m_sceneEnvironment) {
        m_pendingHdriReload = false;
        m_pendingEnvDomeUpdate = false;
        if (m_mgpu) {
            m_mgpu->waitWorkerIdle();
        }
        vkDeviceWaitIdle(device);
        m_config.custom_hdri = m_pendingHdriCustom;
        if (m_pendingHdriCustom) {
            m_config.hdri_path = m_pendingHdriPath;
        } else if (isOpenWorldActive()) {
            m_config.hdri_path.clear();
        } else if (m_sceneManager) {
            m_config.hdri_path = m_sceneManager->detectSceneHdri(m_sceneManager->resolveScenePath(m_config.scene_path));
        }
        const SceneData& activeSd = (!isOpenWorldActive() && m_sceneManager) ? m_sceneManager->getSceneData() : m_sceneData;
        if (m_sceneEnvironment->reloadHdri(m_config, activeSd, m_numLights, isOpenWorldActive())) {
            syncEnvironmentPointers();
            if (isOpenWorldActive()) {
                m_openWorldDescriptorsDirtySlots = { true, true };
            }
            updateSceneDescriptors();
            if (!isOpenWorldActive() && m_mgpu && m_mgpu->isSecondaryInitialized()) {
                m_mgpu->reloadEnvironmentMap(activeSd, m_config);
            }
        }
        m_resetAccumulation = true;
        if (!m_config.headless) m_frameTimesMs.clear();
    } else if (m_pendingEnvDomeUpdate && m_sceneEnvironment) {
        m_pendingEnvDomeUpdate = false;
        if (m_mgpu) {
            m_mgpu->waitWorkerIdle();
        }
        vkDeviceWaitIdle(device);
        const SceneData& activeSd = (!isOpenWorldActive() && m_sceneManager) ? m_sceneManager->getSceneData() : m_sceneData;
        m_sceneEnvironment->updateDomeHeader(m_config, activeSd, m_numLights, isOpenWorldActive());
        syncEnvironmentPointers();
        if (!isOpenWorldActive() && m_mgpu && m_mgpu->isSecondaryInitialized()) {
            m_mgpu->updateEnvDomeHeader(m_sceneEnvironment->getEnvImportanceTable().header);
        }
        m_resetAccumulation = true;
        if (!m_config.headless) m_frameTimesMs.clear();
    }

    if (m_config.upscaler_mode != m_lastUpscalerMode || m_config.fsr_version != m_lastFsrVersion) {
        const bool fsr3Supported = m_context &&
                                   FfxSdkRuntime::instance().isUpscalerVersionSupported(
                                       m_context->getPhysicalDevice(), m_context->getDevice(), 3u);
        const bool fsr4Supported = m_context && m_context->supportsFsr4() &&
                                   FfxSdkRuntime::instance().isUpscalerVersionSupported(
                                       m_context->getPhysicalDevice(), m_context->getDevice(), 4u);
        if (m_config.upscaler_mode == UpscalerMode::FSR) {
            if (m_config.fsr_version == FsrVersion::Fsr4 && !fsr4Supported) {
                Logger::error("FSR 4.1 ML cannot be enabled on this device/runtime (requires FP8/INT8 Cooperative Matrix + native Vulkan FSR 4 provider); disabling upscaling.");
                m_config.upscaler_mode = UpscalerMode::None;
                m_config.render_scale = 1.0f;
                m_config.render_width = 0;
                m_config.render_height = 0;
            } else if (m_config.fsr_version == FsrVersion::Fsr3 && !fsr3Supported) {
                Logger::error("FSR 3.1 cannot be enabled on this device/runtime (requires amd_fidelityfx_upscaler_vk); disabling upscaling.");
                m_config.upscaler_mode = UpscalerMode::None;
                m_config.render_scale = 1.0f;
                m_config.render_width = 0;
                m_config.render_height = 0;
            } else if (m_config.fsr_version == FsrVersion::Auto) {
                if (fsr4Supported) {
                    m_config.fsr_version = FsrVersion::Fsr4;
                } else if (fsr3Supported) {
                    m_config.fsr_version = FsrVersion::Fsr3;
                } else {
                    Logger::error("No FidelityFX Super Resolution version is supported on this device/runtime; disabling upscaling.");
                    m_config.upscaler_mode = UpscalerMode::None;
                    m_config.render_scale = 1.0f;
                    m_config.render_width = 0;
                    m_config.render_height = 0;
                }
            }
        } else if (m_config.upscaler_mode == UpscalerMode::Upways &&
                   (!m_context || !m_context->supportsUpways())) {
            Logger::error("Upways Super-Resolution requires Wave32 VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integerDotProduct (DP4a); disabling upscaling.");
            m_config.upscaler_mode = UpscalerMode::None;
            m_config.render_scale = 1.0f;
            m_config.render_width = 0;
            m_config.render_height = 0;
        }
    }
    if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
        const bool rrSupported = (m_denoiser && m_denoiser->isUsingSdkProvider()) ||
                                 FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::Denoiser);
        if (!rrSupported) {
            Logger::error("AMD FSR Ray Regeneration cannot be enabled (amd_fidelityfx_denoiser_vk is not available); disabling denoiser.");
            m_config.denoiser_mode = DenoiserMode::None;
        }
    } else if (m_config.denoiser_mode == DenoiserMode::Upways &&
               (!m_context || !m_context->supportsUpways())) {
        Logger::error("Upways Neural Denoiser requires Wave32 VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integerDotProduct (DP4a); disabling denoiser.");
        m_config.denoiser_mode = DenoiserMode::None;
    }
    if (m_config.nrc_backend == NrcBackend::FfxRadianceCache) {
        const bool rcSupported = (m_nrcManager && m_nrcManager->isUsingSdkProvider()) ||
                                 FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::RadianceCache);
        if (!rcSupported) {
            if (m_config.enable_nrc) {
                Logger::error("AMD FSR Radiance Cache cannot be enabled (amd_fidelityfx_radiancecache_vk is not available); disabling NRC.");
                m_config.enable_nrc = false;
            }
            m_config.nrc_backend = NrcBackend::Auto;
        }
    }
    if (m_config.enable_nrc && m_config.nrc_backend != NrcBackend::FfxRadianceCache &&
        (!m_context || !m_context->supportsNrcWmma())) {
        Logger::error("Neural Radiance Caching (NRC) requires Wave32 VK_KHR_cooperative_matrix FP16 WMMA; disabling NRC.");
        m_config.enable_nrc = false;
    }
    m_config.upways_superres = (m_config.upscaler_mode == UpscalerMode::Upways);

    // Lazy allocation & reclamation of optional GPU subsystems (0 MB idle VRAM when inactive)
    if (m_config.enable_nrc && !m_nrcManager) {
        vkDeviceWaitIdle(device);
        ensureNrcInitialized();
        m_context->savePipelineCache();
        updateWavefrontSceneDescriptors();
        m_resetAccumulation = true;
    } else if (!m_config.enable_nrc && m_nrcManager) {
        vkDeviceWaitIdle(device);
        if (m_rtOrchestrator) {
            m_rtOrchestrator->releaseNRC();
            syncRayTracingPointers();
            updateWavefrontSceneDescriptors();
        }
    }

    const bool wantSplitSignals =
        (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) ||
        (m_config.capture_channels >= 44u);
    if (wantSplitSignals && (!m_renderTargets || !m_renderTargets->hasSplitSignalResources())) {
        vkDeviceWaitIdle(device);
        ensureSplitSignalResources();
        updateAllImageDescriptors();
        m_resetAccumulation = true;
    } else if (!wantSplitSignals && m_renderTargets && m_renderTargets->hasSplitSignalResources()) {
        vkDeviceWaitIdle(device);
        destroySplitSignalResources();
        updateAllImageDescriptors();
    }

    const bool wantDenoiserPipeline =
        (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) &&
        m_config.upscaler_mode != UpscalerMode::Upways;
    if (wantDenoiserPipeline && !m_denoiser) {
        vkDeviceWaitIdle(device);
        ensureDenoiserInitialized();
        m_context->savePipelineCache();
        updateFsrDescriptors();
        m_resetAccumulation = true;
    } else if (!wantDenoiserPipeline && m_denoiser) {
        vkDeviceWaitIdle(device);
        m_denoiser.reset();
        updateFsrDescriptors();
    }

    const bool wantReblurPipeline =
        (m_config.denoiser_mode == DenoiserMode::Reblur) &&
        m_config.upscaler_mode != UpscalerMode::Upways;
    if (wantReblurPipeline && !m_reblurDenoiser) {
        vkDeviceWaitIdle(device);
        ensureReblurDenoiserInitialized();
        m_context->savePipelineCache();
        updateFsrDescriptors();
        m_resetAccumulation = true;
    } else if (!wantReblurPipeline && m_reblurDenoiser) {
        vkDeviceWaitIdle(device);
        m_reblurDenoiser.reset();
        updateFsrDescriptors();
    }

    if (!m_config.enable_caustics && m_causticsPipeline) {
        vkDeviceWaitIdle(device);
        m_causticsPipeline.reset();
        updateAllImageDescriptors();
    }

    if (!isRestirActive() && m_restirManager && m_restirManager->isInitialized()) {
        vkDeviceWaitIdle(device);
        destroyReSTIRResources();
        createReSTIRResources();
        updateWavefrontSceneDescriptors();
    }

    // Process deferred UI reconfiguration actions safely at frame boundary (before recording)
    bool scalingOrUpscalerChanged = (m_config.render_scale != m_lastRenderScale) ||
                                    (m_config.upscaler_mode != m_lastUpscalerMode) ||
                                    (m_config.denoiser_mode != m_lastDenoiserMode) ||
                                    (m_config.fsr_version != m_lastFsrVersion) ||
                                    (m_config.upways_model != m_lastUpwaysModel) ||
                                    (m_config.upways_precision != m_lastUpwaysPrecision) ||
                                    (m_config.upways_weights_path != m_lastUpwaysWeightsPath) ||
                                    (m_config.tile_size != m_lastTileSize);
    bool batchingChanged = (m_config.batch_count != m_lastBatchCount) ||
                           (m_config.batch_pixels != m_lastBatchPixels);

    if (m_pendingMgpuModeChange || m_pendingAccumFormatChange ||
        m_pendingDoubleBufferChange || m_pendingTileSizeChange || scalingOrUpscalerChanged || batchingChanged) {
        if (m_mgpu) {
            m_mgpu->waitWorkerIdle();
        }
        vkDeviceWaitIdle(device);
        if (m_mgpu && m_mgpu->getSecondaryContext()) {
            vkDeviceWaitIdle(m_mgpu->getSecondaryContext()->getDevice());
        }

        const bool upwaysVariantChanged = (m_config.upways_model != m_lastUpwaysModel) ||
                                          (m_config.upways_precision != m_lastUpwaysPrecision) ||
                                          (m_config.upways_weights_path != m_lastUpwaysWeightsPath);
        if (upwaysVariantChanged) {
            m_resetAccumulation = true;
        }
        syncAbModelHistory();

        m_lastRenderScale = m_config.render_scale;
        m_lastUpscalerMode = m_config.upscaler_mode;
        m_lastDenoiserMode = m_config.denoiser_mode;
        m_lastFsrVersion = m_config.fsr_version;
        m_lastUpwaysModel = m_config.upways_model;
        m_lastUpwaysPrecision = m_config.upways_precision;
        m_lastUpwaysWeightsPath = m_config.upways_weights_path;
        m_lastTileSize = m_config.tile_size;
        m_lastBatchCount = m_config.batch_count;
        m_lastBatchPixels = m_config.batch_pixels;

        if (m_pendingAccumFormatChange) {
            m_config.accum_format = m_newAccumFormat;
            m_pendingAccumFormatChange = false;

            auto concurrentQueues = getConcurrentQueueFamilies();
            if (m_renderTargets) {
                m_renderTargets->recreateAccumImages(m_config.width, m_config.height, m_config.accum_format, concurrentQueues, m_commandBuffers[0]);
            }
            syncRenderTargetPointers();

            updateAllImageDescriptors();
            if (m_mgpu) {
                m_mgpu->setFormat(m_config.accum_format);
                if (m_mgpu->isMultiGpuActive()) {
                    m_mgpu->resize(m_config.width, m_config.height);
                }
            }
        }

        if (m_pendingMgpuModeChange) {
            if (isOpenWorldActive() && m_newMgpuMode != MultiGpuMode::Off) {
                Logger::info("Open-World Streaming mode active; forcing Single-GPU execution.");
                m_newMgpuMode = MultiGpuMode::Off;
            }
            if (m_mgpu) {
                m_mgpu->waitWorkerIdle();
            }
            vkDeviceWaitIdle(device);
            if (m_mgpu && m_mgpu->getSecondaryContext()) {
                vkDeviceWaitIdle(m_mgpu->getSecondaryContext()->getDevice());
            }
            m_config.mgpu_mode = m_newMgpuMode;
            m_pendingMgpuModeChange = false;

            if (m_config.mgpu_mode != MultiGpuMode::Off) {
                if (!m_mgpu) {
                    SceneData preparedScene = m_sceneManager
                        ? m_sceneManager->reloadPreparedSceneData(m_config.scene_path, m_config, m_geometryPipeline.get())
                        : m_sceneData;
                    m_mgpu = std::make_unique<MultiGpuManager>(m_config, m_context.get(), preparedScene);
                } else {
                    m_mgpu->setMode(m_config.mgpu_mode);
                    m_mgpu->setFormat(m_config.accum_format);
                    m_mgpu->setConfig(m_config);
                    if (!m_mgpu->isSecondaryInitialized() && m_sceneManager) {
                        SceneData preparedScene = m_sceneManager->reloadPreparedSceneData(
                            m_config.scene_path, m_config, m_geometryPipeline.get()
                        );
                        m_mgpu->ensureSecondaryInitialized(m_config, preparedScene);
                    }
                    if (m_mgpu->isSecondaryInitialized()) {
                        m_mgpu->resize(m_config.width, m_config.height);
                    }
                }
                if (!m_mgpu->isSecondaryInitialized()) {
                    m_config.mgpu_mode = MultiGpuMode::Off;
                }
            } else if (m_mgpu) {
                m_mgpu->setMode(MultiGpuMode::Off);
            }
            if (m_mgpuCoordinator) {
                m_mgpuCoordinator->resetUpwaysBandBalance();
            }
            m_lastFrameWasUpwaysBandParallel = false;
            m_lastFrameWasReblurBandParallel = false;
            m_resetAccumulation = true;

            VkCommandBufferBeginInfo clearBegin{};
            clearBegin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            clearBegin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(m_commandBuffers[0], 0);
            vkBeginCommandBuffer(m_commandBuffers[0], &clearBegin);
            VkClearColorValue clearColor = { { 0.0f, 0.0f, 0.0f, 0.0f } };
            VkImageSubresourceRange clearRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            vkCmdClearColorImage(m_commandBuffers[0], m_accumImage->getImage(), VK_IMAGE_LAYOUT_GENERAL, &clearColor, 1, &clearRange);
            vkEndCommandBuffer(m_commandBuffers[0]);
            VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            cmdSubmitInfo.commandBuffer = m_commandBuffers[0];

            VkSubmitInfo2 clearSubmit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            clearSubmit.commandBufferInfoCount = 1;
            clearSubmit.pCommandBufferInfos = &cmdSubmitInfo;
            vkQueueSubmit2(m_context->getGraphicsQueue(), 1, &clearSubmit, VK_NULL_HANDLE);
            vkQueueWaitIdle(m_context->getGraphicsQueue());
            if (m_superResolution) {
                updateUpwaysDescriptors();
            }
        }

        if (m_pendingDoubleBufferChange) {
            m_config.double_buffered_shared_mem = m_newDoubleBuffer;
            m_pendingDoubleBufferChange = false;
        }

        if (m_pendingTileSizeChange) {
            m_config.tile_size = m_newTileSize;
            m_lastTileSize = m_newTileSize;
            m_pendingTileSizeChange = false;
        }

        // Keep explicit 1.0x render_scale when --scaler upways native (or UI 1.0x) is selected;
        // SuperResolutionManager handles native AA Stage 4 HR resolve directly.

        // Resize render-space G-buffers & ML guides first so Upways, FSR, Denoiser, and RT
        // descriptors never bind stale or soon-to-be-destroyed G-buffer VkImageViews.
        {
            const uint32_t targetGbW = getEffectiveGbufferWidth();
            const uint32_t targetGbH = getEffectiveGbufferHeight();
            if (m_renderTargets &&
                (m_renderTargets->getRenderTargetWidth() != targetGbW ||
                 m_renderTargets->getRenderTargetHeight() != targetGbH)) {
                auto concurrentQueues = getConcurrentQueueFamilies();
                m_renderTargets->resizeRenderSpaceTargets(
                    targetGbW, targetGbH, concurrentQueues, m_commandBuffers[0]
                );
                syncRenderTargetPointers();
                // Keep SuperResolutionManager's cached Image* pointers synchronized with the
                // recreated render-space targets before m_superResolution->resize() runs.
                updateUpwaysDescriptors();
                if (m_causticsPipeline) {
                    m_causticsPipeline->resize(targetGbW, targetGbH, [this](auto recordFn) {
                        VkCommandBuffer c = m_commandBuffers[0];
                        vkResetCommandBuffer(c, 0);
                        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                        vkBeginCommandBuffer(c, &bi);
                        recordFn(c);
                        vkEndCommandBuffer(c);
                        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                        csi.commandBuffer = c;
                        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                        si.commandBufferInfoCount = 1;
                        si.pCommandBufferInfos = &csi;
                        vkQueueSubmit2(m_context->getGraphicsQueue(), 1, &si, VK_NULL_HANDLE);
                        vkQueueWaitIdle(m_context->getGraphicsQueue());
                    });
                }
            }
        }

        if (m_superResolution) {
            m_superResolution->releaseInactivePipelines(m_config);
            if (m_config.upscaler_mode != UpscalerMode::None ||
                m_config.denoiser_mode == DenoiserMode::Upways) {
                m_superResolution->resize(
                    m_config.width, m_config.height, m_config.render_scale,
                    m_config.upscaler_mode, m_config.denoiser_mode,
                    m_config.upways_superres, m_config.accum_format,
                    m_postProcess.get(), m_commandBuffers[0],
                    m_config.fsr_version,
                    m_config.upways_precision,
                    m_config.upways_weights_path,
                    m_config.upways_model
                );
            }
        }

        if (m_denoiser && scalingOrUpscalerChanged) {
            uint32_t denoiseW = m_config.getRenderWidth();
            uint32_t denoiseH = m_config.getRenderHeight();
            if (m_denoiser->getWidth() != denoiseW || m_denoiser->getHeight() != denoiseH) {
                m_denoiser->resize(denoiseW, denoiseH, m_config.accum_format, m_commandBuffers[0]);
                m_denoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
            }
        }
        if (m_reblurDenoiser && scalingOrUpscalerChanged) {
            uint32_t denoiseW = m_config.getRenderWidth();
            uint32_t denoiseH = m_config.getRenderHeight();
            if (m_reblurDenoiser->getWidth() != denoiseW || m_reblurDenoiser->getHeight() != denoiseH) {
                m_reblurDenoiser->resize(denoiseW, denoiseH, m_config.accum_format, m_commandBuffers[0]);
                m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
            }
        }

        if (m_rtOrchestrator && (batchingChanged || scalingOrUpscalerChanged)) {
            uint32_t traceW = m_config.getRenderWidth();
            uint32_t traceH = m_config.getRenderHeight();
            m_rtOrchestrator->resize(traceW, traceH, m_config);
            m_currentBatchCount = m_rtOrchestrator->getCurrentBatchCount();
            m_currentBatchPixels = m_rtOrchestrator->getCurrentBatchPixels();
        }

        if (m_mgpu && m_mgpu->isMultiGpuActive()) {
            m_mgpu->setConfig(m_config);
        }

        updateAllImageDescriptors();
        updateMergeDescriptors();
        m_resetAccumulation = true;
        m_frameTimesMs.clear();
    }

    if (!m_config.headless && m_gui && m_swapchain &&
        m_gui->needsPipelineUpdate(m_swapchain->getFormat(), m_swapchain->getHdrMode(), getEffectiveHdrPaperWhiteNits())) {
        vkDeviceWaitIdle(m_context->getDevice());
        m_gui->updateSwapchainFormat(
            m_swapchain->getFormat(),
            m_swapchain->getHdrMode(),
            getEffectiveHdrPaperWhiteNits(),
            m_swapchain->getImageCount()
        );
    }

    if (!m_config.headless && m_swapchain && m_swapchain->isHdr()) {
#ifdef _WIN32
        const bool canUpdateHdrMeta = m_swapchain->isExclusiveModeAcquired();
#else
        const bool canUpdateHdrMeta = true;
#endif
        if (canUpdateHdrMeta) {
            const float effPeak = getEffectiveHdrPeakNits();
            const float effPaperWhite = getEffectiveHdrPaperWhiteNits();
            if (m_lastHdrMetaPeakNits < 0.0f ||
                std::abs(effPeak - m_lastHdrMetaPeakNits) > 0.5f ||
                std::abs(effPaperWhite - m_lastHdrMetaPaperWhiteNits) > 0.5f) {
                const DisplayInfo* disp = m_window ? &m_window->getDisplayInfo() : nullptr;
                float metaMin = disp ? disp->minLuminanceNits : 0.001f;
                if (m_swapchain->getHdrMode() == HdrDisplayMode::HDR10 && disp && disp->compositorHdrLuminanceScale > 0.0f) {
                    metaMin /= disp->compositorHdrLuminanceScale;
                }
                m_swapchain->setHdrMetadata(effPeak, effPaperWhite, metaMin, disp);
                m_lastHdrMetaPeakNits = effPeak;
                m_lastHdrMetaPaperWhiteNits = effPaperWhite;
            }
        }
    }

    bool sceneLoadingActive = isSceneLoading() || m_pendingSceneChange;

    // Update smooth continuous FPS keyboard navigation or camera trajectory
    bool pathActive = (m_cameraPath && m_cameraPath->isValid());
    bool pathMoving = false;
    bool demoPathMoving = false;
    if (!sceneLoadingActive) {
        if (pathActive && m_camera) {
            float dt = 1.0f / (m_config.target_fps > 0 ? static_cast<float>(m_config.target_fps) : 60.0f);
            if (!m_config.headless && m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0) {
                dt = static_cast<float>(m_lastPresentationTimeMs * 0.001);
            }
            m_cameraPathTime += dt * m_config.camera_path_speed;
            float simTime = m_config.headless ? (static_cast<float>(m_totalFramesRendered) * dt * m_config.camera_path_speed) : m_cameraPathTime;
            const bool pathFrozen = (m_config.camera_path_freeze_time >= 0.0f);
            if (pathFrozen) simTime = m_config.camera_path_freeze_time;
            CameraSample sample = m_cameraPath->evaluate(simTime, m_config.camera_path_loop);
            const glm::vec3 originOff = isOpenWorldActive() ? glm::vec3(m_openWorldOrigin) : glm::vec3(0.0f);
            m_camera->setAnimatedPose(sample.position - originOff, sample.target - originOff, sample.up, sample.fov);
            if (sample.isStationary || pathFrozen) {
                m_camera->resetMoved();
                pathMoving = false;
            } else {
                pathMoving = true;
            }
        } else {
            updateInput();

            if (m_config.camera_motion && m_camera) {
                m_camera->processMouseMovement(2.0f, 0.0f);
            }
            if (!m_sceneData.isMineshaftCoaster && m_config.demo_camera && m_demoAutoPath && m_demoAutoPath->isValid() && m_camera) {
                const bool demoFrozen = (m_config.camera_path_freeze_time >= 0.0f);
                if (!demoFrozen) {
                    float dt = 1.0f / (m_config.target_fps > 0 ? static_cast<float>(m_config.target_fps) : 60.0f);
                    if (!m_config.headless && m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0) {
                        dt = std::clamp(static_cast<float>(m_lastPresentationTimeMs * 0.001), 0.001f, 0.1f);
                    }
                    m_demoPathTime += dt;
                }
                const float evalDemoTime = demoFrozen ? m_config.camera_path_freeze_time : m_demoPathTime;
                CameraSample sample = m_demoAutoPath->evaluate(evalDemoTime, true);
                m_camera->setAnimatedPose(sample.position, sample.target, sample.up, sample.fov);
                if (sample.isStationary || demoFrozen) {
                    m_camera->resetMoved();
                    demoPathMoving = false;
                } else {
                    demoPathMoving = true;
                }
            }
        }
    }

    if (isOpenWorldActive() && !sceneLoadingActive) {
        if (m_dynamicScene) {
            m_dynamicScene->advanceFramePrevTransforms();
        }
        if (m_pendingOpenWorldTeleport != 0) {
            const int tpAction = m_pendingOpenWorldTeleport;
            m_pendingOpenWorldTeleport = 0;
            teleportOpenWorld(tpAction);
        }
        const uint64_t openWorldTimeline = static_cast<uint64_t>(m_totalFramesRendered) + 1ull;
        const uint64_t openWorldCompleted = (m_totalFramesRendered >= MAX_FRAMES_IN_FLIGHT)
            ? static_cast<uint64_t>(m_totalFramesRendered - MAX_FRAMES_IN_FLIGHT)
            : 0ull;
        float owDt = 1.0f / 60.0f;
        if (!m_config.headless && m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0) {
            owDt = std::clamp(static_cast<float>(m_lastPresentationTimeMs * 0.001), 0.001f, 0.1f);
        }
        m_openWorldSimTimeSec += m_config.headless ? (1.0f / 60.0f) : owDt;
        updateOpenWorldStreaming(openWorldCompleted, openWorldTimeline, owDt);
        syncDynamicScenePointers();
    }

    const bool coasterFrozen = (m_config.camera_path_freeze_time >= 0.0f);
    const bool allowSceneAnimation = !coasterFrozen && m_config.animate_objects && (m_config.animation_speed > 0.0001f);

    // Advance video billboard decoder if active (pause when scene animation is frozen/disabled)
    if (allowSceneAnimation && m_videoBillboard && m_videoBillboard->isOpen()) {
        float dt = 1.0f / 24.0f;
        if (!m_config.headless && m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0) {
            dt = static_cast<float>(m_lastPresentationTimeMs * 0.001);
        }
        m_videoBillboard->update(dt);
    }

    // Advance dynamic kinematic object animations
    float animDt = 1.0f / (m_config.target_fps > 0 ? static_cast<float>(m_config.target_fps) : 60.0f);
    if (!m_config.headless && m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0) {
        animDt = static_cast<float>(m_lastPresentationTimeMs * 0.001);
    }
    bool isAnimating = allowSceneAnimation &&
                       (!m_sceneData.animatedInstances.empty() || m_sceneData.isMineshaftCoaster);
    if (isAnimating) {
        updateAnimatedInstances(animDt);
    }

    if (!sceneLoadingActive && m_sceneData.isMineshaftCoaster) {
        const bool coasterTethered = (!m_inputController || m_inputController->isCoasterTethered()) &&
                                     !pathActive && !m_config.camera_pos.has_value();
        const float coasterLookYaw   = m_inputController ? m_inputController->getCoasterLookYaw() : 0.0f;
        const float coasterLookPitch = m_inputController ? m_inputController->getCoasterLookPitch() : 0.0f;
        const bool coasterLookChanged = (std::abs(coasterLookYaw - m_coasterLastLookYaw) > 1e-4f) ||
                                        (std::abs(coasterLookPitch - m_coasterLastLookPitch) > 1e-4f) ||
                                        (coasterTethered != m_coasterWasTethered);

        float evalTime = m_coasterSimTime;
        if (coasterFrozen) {
            evalTime = m_config.camera_path_freeze_time;
        } else if (isAnimating) {
            m_coasterSimTime += animDt * m_config.animation_speed;
            evalTime = m_config.headless ? (static_cast<float>(m_totalFramesRendered) * animDt * m_config.animation_speed) : m_coasterSimTime;
        }

        if (isAnimating || std::abs(evalTime - m_coasterLastEvalTime) > 1e-5f || coasterLookChanged) {
            m_coasterLastEvalTime  = evalTime;
            m_coasterLastLookYaw   = coasterLookYaw;
            m_coasterLastLookPitch = coasterLookPitch;
            m_coasterWasTethered    = coasterTethered;

            glm::vec3 cCamPos, cCamTarget, cCamUp;
            float cCamFov = 55.0f;
            glm::mat4 riderMat(1.0f), lead1Mat(1.0f), lead2Mat(1.0f);
            ProceduralScene::updateMineshaftCoaster(
                m_sceneData, evalTime,
                cCamPos, cCamTarget, cCamUp, cCamFov,
                riderMat, lead1Mat, lead2Mat
            );

            if (m_sceneData.coasterRiderCartInst != UINT32_MAX) {
                updateInstanceTransform(m_sceneData.coasterRiderCartInst, riderMat);
            }
            if (m_sceneData.coasterLeadCart1Inst != UINT32_MAX) {
                updateInstanceTransform(m_sceneData.coasterLeadCart1Inst, lead1Mat);
            }
            if (m_sceneData.coasterLeadCart2Inst != UINT32_MAX) {
                updateInstanceTransform(m_sceneData.coasterLeadCart2Inst, lead2Mat);
            }

            if (m_dynamicScene) {
                m_dynamicScene->updateDynamicLights(m_sceneData);
                m_numLights = m_dynamicScene->getActiveLightCount();
            }

            if (coasterTethered && m_camera) {
                // Compose rider's relative head-look (yaw/pitch) inside the second cart's banked local frame
                glm::vec3 cartFwd   = glm::normalize(cCamTarget - cCamPos);
                glm::vec3 cartRight = glm::normalize(glm::cross(cartFwd, cCamUp));
                glm::vec3 cartUp    = glm::normalize(glm::cross(cartRight, cartFwd));

                float yawRad   = glm::radians(coasterLookYaw);
                float pitchRad = glm::radians(coasterLookPitch);
                glm::vec3 horizDir   = std::cos(yawRad) * cartFwd + std::sin(yawRad) * cartRight;
                glm::vec3 lookDir    = glm::normalize(std::cos(pitchRad) * horizDir + std::sin(pitchRad) * cartUp);
                float lookDist       = std::max(glm::length(cCamTarget - cCamPos), 1.0f);
                glm::vec3 lookTarget = cCamPos + lookDir * lookDist;

                m_camera->setAnimatedPose(cCamPos, lookTarget, cCamUp, cCamFov);
                if (coasterFrozen && !coasterLookChanged) {
                    m_camera->resetMoved();
                } else {
                    pathMoving = true;
                }
            }
        }
    }

    bool instanceMovedThisFrame = isAnimating && (m_totalFramesRendered > 0);
    bool instanceJustStopped = (!isAnimating && m_instanceMovedLastFrame);

    // Reset accumulation if camera moved, camera just came to a stop, dynamic instances moved/stopped, or UI settings changed
    bool cameraMovedThisFrame = !sceneLoadingActive && ((m_camera && m_camera->hasMoved() && m_totalFramesRendered > 0) || m_config.camera_motion || pathMoving || demoPathMoving);
    bool cameraJustStopped = (!cameraMovedThisFrame && m_cameraMovedLastFrame);
    bool hardReset = m_resetAccumulation || (m_totalFramesRendered == 0);
    bool accumReset = cameraMovedThisFrame || cameraJustStopped || instanceMovedThisFrame || instanceJustStopped || hardReset || m_resetRawAccumOnly;
    if (hardReset || cameraMovedThisFrame || cameraJustStopped) {
        m_dynamicWavefrontBounces = m_config.max_bounces;
    }
    if (accumReset && !sceneLoadingActive) {
        m_accumulatedSamples = 0;
        if (m_camera) m_camera->resetMoved();
        m_resetAccumulation = false;
        m_resetRawAccumOnly = false;
    }
    if (!sceneLoadingActive) {
        m_cameraMovedLastFrame = cameraMovedThisFrame;
        m_instanceMovedLastFrame = isAnimating;
    }

    if (m_governor) {
        if (m_governor->getConfig().targetFps != m_config.target_fps) {
            m_governor->setTargetFps(m_config.target_fps);
        }
        if (m_governor->getConfig().enabled != m_config.adaptive_spp) {
            m_governor->setEnabled(m_config.adaptive_spp);
        }
        m_governor->setBounds(m_config.min_spp, m_config.max_spp, m_config.min_bounces, m_config.max_dynamic_bounces);
    }

    uint32_t activeSpp = m_config.spp;
    float activeFractionalSpp = 0.0f;
    uint32_t activeBounces = m_config.max_bounces;
    if (m_config.early_bounce_cutoff && !m_config.enable_nrc && m_dynamicWavefrontBounces > 0 && m_totalFramesRendered >= m_config.warmup_frames) {
        activeBounces = std::clamp(m_dynamicWavefrontBounces + 1u, std::min(1u, m_config.max_bounces), m_config.max_bounces);
    }
    if (m_governor && (m_config.adaptive_spp || m_config.target_fps > 0) && m_governor->getState().active) {
        activeSpp = m_governor->getState().currentSpp;
        activeFractionalSpp = m_governor->getState().fractionalSpp;
        activeBounces = std::min(activeBounces, m_governor->getState().currentBounces);
    }
    bool accumReachedCutoff = (m_config.progressive_accumulation &&
                               !isAnimating &&
                               m_config.max_accum_frames > 0 &&
                               m_accumulatedSamples >= m_config.max_accum_frames);
    bool skipRayTracing = accumReachedCutoff || sceneLoadingActive;
    m_accumulationComplete = accumReachedCutoff;
    m_slotSkippedRayTracing[m_currentFrame] = skipRayTracing;
    if (m_config.progressive_accumulation && !isAnimating) {
        if (!skipRayTracing) {
            if (m_config.max_accum_frames == 0 || m_accumulatedSamples < m_config.max_accum_frames) {
                m_accumulatedSamples++;
            }
        }
    } else {
        m_accumulatedSamples = 1;
    }

    // Update Camera Uniform
    uint32_t flags = 0;
    if (m_config.enable_direct_light)   flags |= (1 << 0);
    if (m_config.enable_indirect_light) flags |= (1 << 1);
    flags |= (1 << 2); // Specular
    if (m_config.enable_refraction)     flags |= (1 << 3);
    if (m_config.enable_shadows)        flags |= (1 << 4);
    if (m_sceneHasNonOpaque)            flags |= (1 << 5);
    if (m_sceneHasAlphaMask)            flags |= (1 << 10);
    if (m_sceneHasAlphaShadow)          flags |= (1 << 27);
    if (m_config.inline_primary_shadows) flags |= (1 << 6);
    const bool hasSpatialLightGrid = isSpatialLightGridActive();
    if (hasSpatialLightGrid) {
        flags |= (1u << 22);
    }
    const bool hasActiveLightTree = (m_dynamicScene && m_dynamicScene->hasLightTree());
    if (!hasSpatialLightGrid && m_config.enable_light_tree && hasActiveLightTree) flags |= (1 << 7);
    if (m_config.enable_caustics) {
        if (m_sceneData.hasDielectrics && m_numLights > 0) {
            if (!m_causticsPipeline) {
                initCaustics();
                m_accumulatedSamples = 0;
                m_resetAccumulation = true;
                accumReset = true;
            }
            flags |= (1 << 8);
        } else {
            static bool s_causticsWarned = false;
            if (!s_causticsWarned) {
                if (!m_sceneData.hasDielectrics) {
                    Logger::warn("Real-time caustics enabled, but active scene contains no dielectric or transmission materials; caustics pass bypassed.");
                } else if (m_numLights == 0) {
                    Logger::warn("Real-time caustics enabled, but active scene contains no analytical lights; caustics pass bypassed.");
                }
                s_causticsWarned = true;
            }
        }
    }
    if (isRestirActive()) flags |= (1 << 9); // ReSTIR PT (path-space reservoir resampling)
    if (m_config.reference_mode) flags |= (1 << 25); // Ground truth: NEE weight 0 on hittable (MIS) lights
    {
        // Diagnostics only: PATHWAYS_DEBUG_STRATEGY=no-bsdf-emit|no-nee suppresses one light-transport
        // estimator (see shaders/compute/mis_common.glsl) to measure per-strategy energy and variance.
        static const uint32_t s_dbgStrategyFlags = []() -> uint32_t {
            const char* v = std::getenv("PATHWAYS_DEBUG_STRATEGY");
            if (!v) return 0u;
            const std::string s(v);
            uint32_t f = 0u;
            if (s.find("no-bsdf-emit") != std::string::npos) f |= (1u << 28);
            if (s.find("no-nee") != std::string::npos) f |= (1u << 29);
            if (f) Logger::warn("PATHWAYS_DEBUG_STRATEGY='{}': diagnostic estimator suppression active (biased)", s);
            return f;
        }();
        flags |= s_dbgStrategyFlags;
    }
    if (m_videoBillboard && m_videoBillboard->hasNewFrame()) {
        flags |= (1 << 12); // Dynamic video bypass flag
    }
    if (allowSceneAnimation) {
        flags |= (1u << 13); // UBO scene animation enabled (gates procedural holo time)
    }
    if (isOpenWorldActive() && m_config.world_aerial_perspective) {
        flags |= (1u << 15);
    }
    if ((isOpenWorldActive() && m_config.world_stochastic_lod) ||
        (!isOpenWorldActive() && m_config.alpha_far_stochastic_lod && m_dynamicScene && m_dynamicScene->hasAlphaFarStochasticClusters())) {
        flags |= (1u << 16);
    }
    if (isOpenWorldActive() && m_config.world_cluster_debug_mode == 1u) {
        flags |= (1u << 17);
    } else if (isOpenWorldActive() && m_config.world_cluster_debug_mode == 2u) {
        flags |= (1u << 18);
    }
    if (isOpenWorldActive() && m_config.world_proxy_bvh &&
        m_dynamicScene && m_dynamicScene->getProxyTlasInstanceCount() > 0u &&
        m_worldStreamer && m_worldStreamer->stats().proxyCellBlasCount > 0u) {
        flags |= (1u << 19);
    }
    if (isOpenWorldActive() && m_dynamicScene &&
        m_dynamicScene->getDynamicTlasInstanceCount() > 0u) {
        flags |= (1u << 30);
    }
    const bool needGbufferGuides = (m_config.upscaler_mode == UpscalerMode::Upways ||
                                    m_config.upscaler_mode == UpscalerMode::FSR ||
                                    m_config.denoiser_mode == DenoiserMode::Upways ||
                                    m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                                    m_config.denoiser_mode == DenoiserMode::Reblur ||
                                    isRestirActive() ||
                                    m_config.enable_caustics ||
                                    !m_config.capture_training_data_dir.empty());
    if (needGbufferGuides) {
        flags |= (1u << 14); // Active G-buffer guides (NormalDepth + MotionVector)
    }
    if ((m_config.progressive_accumulation && !m_config.reference_mode) ||
        m_config.denoiser_mode != DenoiserMode::None ||
        m_config.upscaler_mode != UpscalerMode::None) {
        flags |= (1u << 20); // UBO_FLAG_GROUND_SHADOW_1SPP: 1-ray grounded-HDRI shadow catcher under accum/denoising
    }
    bool historyInvalidate = hardReset || sceneLoadingActive;
    if (historyInvalidate) {
        // Hard history reset flag for ReSTIR temporal taps. Camera motion
        // does NOT kill history: MV reprojection plus normal/depth disocclusion gates handle it.
        flags |= (1 << 23);
    }

    uint32_t targetGbW = getEffectiveGbufferWidth();
    uint32_t targetGbH = getEffectiveGbufferHeight();
    if (m_renderTargets &&
        (m_renderTargets->getRenderTargetWidth() != targetGbW ||
         m_renderTargets->getRenderTargetHeight() != targetGbH)) {
        if (m_mgpu) {
            m_mgpu->waitWorkerIdle();
        }
        vkDeviceWaitIdle(device);
        auto concurrentQueues = getConcurrentQueueFamilies();
        m_renderTargets->resizeRenderSpaceTargets(
            targetGbW, targetGbH, concurrentQueues, m_commandBuffers[0]
        );
        syncRenderTargetPointers();
        if (m_causticsPipeline) {
            m_causticsPipeline->resize(targetGbW, targetGbH, [this](auto recordFn) {
                VkCommandBuffer c = m_commandBuffers[0];
                vkResetCommandBuffer(c, 0);
                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                vkBeginCommandBuffer(c, &bi);
                recordFn(c);
                vkEndCommandBuffer(c);
                VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                csi.commandBuffer = c;
                VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                si.commandBufferInfoCount = 1;
                si.pCommandBufferInfos = &csi;
                vkQueueSubmit2(m_context->getGraphicsQueue(), 1, &si, VK_NULL_HANDLE);
                vkQueueWaitIdle(m_context->getGraphicsQueue());
            });
        }
        updateAllImageDescriptors();
        updateMergeDescriptors();
    }

    if (m_sceneHasAlphaMask || m_sceneHasAlphaShadow) {
        ensureWavefrontAlphaPipeline();
    }
    if (isRestirActive()) {
        ensureWavefrontRestirPipelines();
    }

    // Lazy reservoir allocation: the grid only exists while ReSTIR has been
    // enabled at least once, keeping 152 B/pixel (DI 64B + GI 64B + X1 ctx 24B) out of the idle footprint.
    if (isRestirActive() && m_restirManager && !m_restirManager->isInitialized()) {
        vkDeviceWaitIdle(m_context->getDevice());
        m_restirManager->resize(m_config.getRenderWidth(), m_config.getRenderHeight());
        updateWavefrontSceneDescriptors();
    }

    uint32_t imageIndex = 0;
    if (m_presentation) {
        if (!m_presentation->acquireNextImage(m_currentFrame, imageIndex, m_config, [this](uint32_t w, uint32_t h, bool f) { onResize(w, h, f); })) {
            return;
        }
    }

    uint32_t renderW = m_config.getRenderWidth();
    uint32_t renderH = m_config.getRenderHeight();
    bool fsrUpscaling = (m_config.upscaler_mode == UpscalerMode::FSR) &&
                        (renderW < m_config.width || renderH < m_config.height);
    bool hasDenoiser = (m_config.denoiser_mode != DenoiserMode::None ||
                        m_config.upscaler_mode == UpscalerMode::Upways);
    bool isStationaryAccum = m_config.progressive_accumulation && !hasDenoiser && !fsrUpscaling && !m_cameraMovedLastFrame && (m_accumulatedSamples >= 1);
    (void)0;
    bool fsrJitterActive = (m_config.upscaler_mode == UpscalerMode::FSR) &&
                           !(m_config.fsr_version == FsrVersion::Fsr4 && (!m_context || !m_context->supportsFsr4()));
    bool upwaysSuperResActive = m_config.isUpwaysSuperResActive();
    bool analyticalJitterActive = (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration);
    bool enableJitter = !isStationaryAccum && (fsrJitterActive || upwaysSuperResActive || analyticalJitterActive);
    uint32_t jitterSeqLen = (m_config.upscaler_mode == UpscalerMode::FSR)
        ? getFsrJitterPhaseCount(renderW, m_config.width)
        : (analyticalJitterActive ? 16u : 32u);

    if (hardReset && m_camera) {
        m_camera->resetPrevViewProj();
        m_hasPrevReblurCamera = false;
    }
    uint32_t uboSpp = (m_wavefrontPipeline && m_wavefrontPipeline->getWarmupSppOverride() > 0)
        ? m_wavefrontPipeline->getWarmupSppOverride()
        : activeSpp;
    CameraUniform ubo = m_camera->getUniformData(m_frameIndex, uboSpp, activeBounces, flags,
                                                 enableJitter, renderW, renderH, 0, /*updatePrev=*/false,
                                                 jitterSeqLen);
    if ((flags & (1u << 19)) != 0u && m_worldStreamer) {
        const WorldStreamerStats& ws = m_worldStreamer->stats();
        const float fovDeg = std::clamp(m_camera->getFov(), 5.0f, 170.0f);
        const float projScale = (static_cast<float>(std::max(1u, renderH)) * 0.5f) /
                                std::tan(glm::radians(fovDeg) * 0.5f);
        const float effectiveTauPx = std::max({
            0.5f, m_config.world_lod_error_px, static_cast<float>(ws.currentSlidingTauPx)
        });
        const float shadowStretch = m_dynamicScene ? m_dynamicScene->getDirectionalShadowStretch() : 2.0f;
        const float overlapMargin = std::max(ws.proxyOverlapMarginMeters, 0.05f);
        const float keepR = std::max(ws.lod0KeepRadiusMeters, overlapMargin * 2.0f);
        const float rawSpan = (ws.detailOccluderSpanMeters > 0.0f)
            ? (ws.detailOccluderSpanMeters * shadowStretch)
            : keepR;
        const float detailRayMax = std::clamp(rawSpan, overlapMargin * 2.0f, keepR);
        const float featR = (ws.detailFeatureRadiusMeters > 0.0f) ? ws.detailFeatureRadiusMeters : (0.15f * detailRayMax);
        const float tanHalfFov = std::max(0.05f, std::tan(glm::radians(fovDeg) * 0.5f));
        // Bounce 1+ diffuse/glossy GI cone resolution cutoff: where a DetailOnly feature's horizontal radius
        // subtends < 5% of viewport half-angle (beyond which proxyTopLevelAS captures indirect radiosity).
        const float giConeCutoff = featR / (0.05f * tanHalfFov * std::sqrt(effectiveTauPx));
        const float detailSecCutoff = std::clamp(std::max(detailRayMax * 1.25f, giConeCutoff), detailRayMax, keepR);
        // Bounce 0 direct shadow cutoff: where a DetailOnly crown/tower radius subtends < 6 * effectiveTauPx
        // on screen (beyond which canopy-tinted proxy terrain + LOD 1..2 proxy structures take over).
        const float projCutoff = (featR * projScale) / (6.0f * effectiveTauPx);
        const float maxResidentR = std::max(ws.maxDetailResidentRadiusMeters, detailSecCutoff);
        const float detailPrimShdCutoff = std::clamp(
            ws.cameraClearanceToDetailMeters + projCutoff,
            detailSecCutoff,
            maxResidentR
        );
        ubo.position.w = ws.cameraClearanceToDetailMeters;
        ubo.dualTlasParams = glm::vec4(detailRayMax, overlapMargin, detailSecCutoff, detailPrimShdCutoff);
    }
    m_cameraUBOs[m_currentFrame]->copyFrom(&ubo, sizeof(CameraUniform));

    // Track exact sub-pixel camera jitter in UV units across frames for ReBLUR / FFX RR
    // (motion vectors are jitter-free; denoiser cancels currJitterUv - prevJitterUv explicitly)
    const glm::vec2 currJitterUv = (enableJitter && renderW > 0 && renderH > 0)
        ? (glm::vec2(ubo.jitterOffset.x, ubo.jitterOffset.y) / glm::vec2(renderW, renderH))
        : glm::vec2(0.0f);
    if (!m_hasPrevReblurCamera || hardReset) {
        m_prevDenoiseJitterUv = currJitterUv;
    }
    m_denoiseJitterUv = currJitterUv;

    uint32_t groupsX = (m_config.width + 15) / 16;
    uint32_t groupsY = (m_config.height + 15) / 16;
    uint32_t rtGroupsX = (renderW + 7) / 8;
    uint32_t rtGroupsY = (renderH + 3) / 4;

    PostProcessPipeline::TonemapPushConstants tonemapConstants;
    tonemapConstants.exposure = m_config.exposure;
    tonemapConstants.applyACES = m_config.aces_tonemap ? 1 : 0;
    tonemapConstants.visualizeSplit = 0;
    tonemapConstants.tileSize = m_config.tile_size;
    tonemapConstants.displayMode = (m_swapchain && !m_config.headless) ? static_cast<uint32_t>(m_swapchain->getHdrMode()) : 0u;
    tonemapConstants.peakNits = getEffectiveHdrPeakNits();
    tonemapConstants.paperWhiteNits = getEffectiveHdrPaperWhiteNits();

    bool isMgpu = (m_mgpu && m_mgpu->isMultiGpuActive() && m_config.mgpu_mode != MultiGpuMode::Off);
    bool useAsyncComputeMerge = false;
    bool asyncPost = false;
    bool hasPostSubmission = true;


    VkCommandBuffer cmd = m_commandBuffers[m_currentFrame];
    VkCommandBuffer activeCmd = cmd;

    uint32_t hasEnvMap = m_environmentMap ? 1 : 0;
    float envIntensity = m_sceneEnvironment ? m_sceneEnvironment->getEffectiveEnvIntensity() : 1.0f;
    MultiGpuFramePlan mgpuPlan{};
    VkSemaphoreSubmitInfo videoUploadWaitSem{};
    bool hasVideoUploadWait = false;
    uint32_t qBase = m_currentFrame * QUERIES_PER_FRAME;
    m_slotWroteCausticsQuery[m_currentFrame] = false;

    if (!isMgpu) {
        // --- Single GPU Execution Path ---
        m_slotWasBandParallel[m_currentFrame] = false;
        m_slotWasReblurBandParallel[m_currentFrame] = false;
        m_slotWasUpwaysBandParallel[m_currentFrame] = false;
        m_lastFrameWasUpwaysBandParallel = false;
        m_lastFrameWasReblurBandParallel = false;
        if (m_config.denoiser_mode == DenoiserMode::Reblur &&
            m_config.upscaler_mode != UpscalerMode::Upways &&
            m_reblurDenoiser &&
            (m_reblurDenoiser->getWidth() != renderW ||
             m_reblurDenoiser->getHeight() != renderH ||
             m_reblurDenoiser->getOutputFullHeight() != renderH)) {
            vkDeviceWaitIdle(device);
            m_reblurDenoiser->resize(renderW, renderH, m_config.accum_format, VK_NULL_HANDLE, renderH);
            m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
        }
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(cmd, &beginInfo);

        // Refined frame-start barrier: target exact read/write hazards on m_accumImage across frames
        if (m_config.progressive_accumulation && !accumReset && m_accumImage) {
            VkImageMemoryBarrier2 accumStartBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            accumStartBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            accumStartBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            accumStartBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            accumStartBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            accumStartBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            accumStartBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            accumStartBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            accumStartBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            accumStartBarrier.image = m_accumImage->getImage();
            accumStartBarrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

            VkDependencyInfo frameStartDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            frameStartDep.imageMemoryBarrierCount = 1;
            frameStartDep.pImageMemoryBarriers = &accumStartBarrier;
            vkCmdPipelineBarrier2(cmd, &frameStartDep);
        }

        vkCmdResetQueryPool(cmd, m_queryPool, qBase, QUERIES_PER_FRAME);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queryPool, qBase + 0);

        // GPU-Timeline TLAS Update / Refit & Dynamic Light Upload (Tier 3) or Open-World Streaming
        if (isOpenWorldActive()) {
            const uint64_t openWorldTimeline = static_cast<uint64_t>(m_totalFramesRendered) + 1ull;
            m_dynamicScene->recordStreamingBarriers(cmd, openWorldTimeline);
            const float fovDeg = m_camera ? std::clamp(m_camera->getFov(), 5.0f, 170.0f) : 60.0f;
            const float projScale = (static_cast<float>(std::max(1u, renderH)) * 0.5f) /
                                    std::tan(glm::radians(fovDeg) * 0.5f);
            const float aspect = static_cast<float>(std::max(1u, renderW)) / static_cast<float>(std::max(1u, renderH));
            const float tanHalfV = std::tan(glm::radians(fovDeg) * 0.5f);
            const float diagHalfRad = std::atan(tanHalfV * std::sqrt(1.0f + aspect * aspect));
            const float cullHalfRad = std::min(glm::radians(88.0f), diagHalfRad + glm::radians(24.0f));
            glm::vec3 camFwd = m_camera ? m_camera->getFront() : glm::vec3(0.0f, 0.0f, 1.0f);
            const float fwdLen = glm::length(camFwd);
            camFwd = (fwdLen > 1e-6f) ? (camFwd / fwdLen) : glm::vec3(0.0f, 0.0f, 1.0f);

            GpuLodCutParams lodCut{};
            lodCut.enableGpuLodCut = true;
            lodCut.errorThresholdPx = m_config.world_lod_error_px;
            lodCut.cameraPos = m_camera ? m_camera->getPosition() : glm::vec3(0.0f);
            lodCut.projScale = projScale;
            lodCut.cameraForward = camFwd;
            lodCut.frustumCullCos = std::cos(cullHalfRad);
            lodCut.positionDeadbandMeters = 1.5f;
            lodCut.rotationDeadbandCos = std::cos(glm::radians(5.0f));
            lodCut.compactActiveInstances = true;
            lodCut.simTimeSec = m_openWorldSimTimeSec;
            lodCut.prevSimTimeSec = (m_totalFramesRendered == 0) ? m_openWorldSimTimeSec : m_prevOpenWorldSimTimeSec;
            if (m_deformBlasPipeline && m_deformBlasPipeline->getMeshCount() > 0u && !skipRayTracing) {
                m_deformBlasPipeline->recordDeformAndRefit(
                    cmd, m_currentFrame, m_sceneAsManager.get(), m_openWorldSimTimeSec);
                if (m_tlasUpdatePipeline) {
                    m_tlasUpdatePipeline->markDirty();
                }
            }
            if (m_config.bvh_force_tlas_rebuild && m_tlasUpdatePipeline) {
                m_tlasUpdatePipeline->markDirty();
            }
            m_dynamicScene->recordTlasUpdate(cmd, m_currentFrame, openWorldTimeline, &lodCut);
            const VkAccelerationStructureKHR curTlas = m_dynamicScene->getTlasHandle();
            const VkAccelerationStructureKHR curProxyTlas = m_dynamicScene->getProxyTlasHandle();
            const VkAccelerationStructureKHR curDynamicTlas = m_dynamicScene->getDynamicTlasHandle();
            const size_t curTexCount = m_dynamicScene->getBindlessDescriptorInfos().size();
            if (curTlas != m_openWorldLastTlasHandle ||
                curProxyTlas != m_openWorldLastProxyTlasHandle ||
                curDynamicTlas != m_openWorldLastDynamicTlasHandle ||
                curTexCount != m_openWorldLastTexCount) {
                m_openWorldLastTlasHandle = curTlas;
                m_openWorldLastProxyTlasHandle = curProxyTlas;
                m_openWorldLastDynamicTlasHandle = curDynamicTlas;
                m_openWorldLastTexCount = curTexCount;
                m_openWorldDescriptorsDirtySlots[0] = true;
                m_openWorldDescriptorsDirtySlots[1] = true;
            }
            syncDynamicScenePointers();
            if (m_openWorldDescriptorsDirtySlots[m_currentFrame] && curTlas != VK_NULL_HANDLE) {
                updateWavefrontSceneDescriptors(static_cast<int32_t>(m_currentFrame));
                m_openWorldDescriptorsDirtySlots[m_currentFrame] = false;
            }
            if (curTlas == VK_NULL_HANDLE || m_dynamicScene->aliveInstanceCount() == 0u) {
                skipRayTracing = true;
                m_slotSkippedRayTracing[m_currentFrame] = true;
            } else if (m_spatialLightGrid && m_numLights > 0u && !skipRayTracing) {
                const glm::dvec3 wOrig = m_dynamicScene ? m_dynamicScene->getWorldOrigin() : glm::dvec3(0.0);
                m_spatialLightGrid->recordBuild(
                    cmd, m_currentFrame, m_lightBuffer, m_numLights,
                    m_camera ? m_camera->getPosition() : glm::vec3(0.0f),
                    SLG_DEFAULT_CELL_SIZE,
                    true,
                    SLG_CASCADE_BASE_CELL_SIZE,
                    glm::vec2(static_cast<float>(wOrig.x), static_cast<float>(wOrig.z))
                );
            }
            if (!skipRayTracing && m_windSim && m_tetCageRuntime && m_tetCageRuntime->getInstanceCount() > 0u) {
                const glm::vec3 camPos = m_camera ? m_camera->getPosition() : glm::vec3(0.0f);
                WindStepParams windParams{};
                windParams.cameraPos = camPos;
                windParams.dtSec = std::max(1.0f / 240.0f, m_openWorldSimTimeSec - m_prevOpenWorldSimTimeSec);
                windParams.simTimeSec = m_openWorldSimTimeSec;
                m_windSim->recordStep(cmd, m_currentFrame, windParams);

                TetCageDispatchParams tetParams{};
                tetParams.cameraPos = camPos;
                tetParams.projScale = 0.5f * static_cast<float>(std::max(1u, renderH)) /
                                      std::max(0.05f, std::tan(glm::radians(m_camera ? m_camera->getFov() : 60.0f) * 0.5f));
                tetParams.frameIndex = m_frameIndex;
                tetParams.dt = windParams.dtSec;
                m_tetCageRuntime->recordDeformAndEmit(cmd, *m_windSim, tetParams, m_instanceBuffer, m_currentFrame);
            }
        } else {
            const bool alphaStochasticActive = m_config.alpha_far_stochastic_lod &&
                                               m_dynamicScene &&
                                               m_dynamicScene->hasAlphaFarStochasticClusters();
            if (m_tlasUpdatePipeline && m_tlas) {
                if (alphaStochasticActive) {
                    const float fovDeg = m_camera ? std::clamp(m_camera->getFov(), 5.0f, 170.0f) : 60.0f;
                    const float projScale = (static_cast<float>(std::max(1u, renderH)) * 0.5f) /
                                            std::tan(glm::radians(fovDeg) * 0.5f);
                    const bool temporalDitherActive = m_config.progressive_accumulation ||
                                                      m_config.denoiser_mode != DenoiserMode::None ||
                                                      m_config.upscaler_mode != UpscalerMode::None;
                    const float ditherPhase = temporalDitherActive ? static_cast<float>(m_frameIndex) : 0.0f;
                    GpuLodCutParams alphaLodCut{};
                    alphaLodCut.enableGpuLodCut = true;
                    alphaLodCut.errorThresholdPx = m_config.alpha_far_stochastic_px;
                    alphaLodCut.cameraPos = m_camera ? m_camera->getPosition() : glm::vec3(0.0f);
                    alphaLodCut.projScale = projScale;
                    alphaLodCut.compactActiveInstances = false;
                    alphaLodCut.simTimeSec = ditherPhase;
                    alphaLodCut.prevSimTimeSec = ditherPhase;
                    m_tlasUpdatePipeline->recordGpuTlasUpdate(
                        cmd, m_currentFrame, m_asManager, m_tlas, false, &alphaLodCut);
                } else if (m_tlasUpdatePipeline->needsGpuUpdate()) {
                    recordGpuTlasUpdate(cmd, m_currentFrame, true);
                }
            }
            if (m_dynamicScene) {
                m_dynamicScene->recordDynamicLightUpload(cmd, m_currentFrame);
            }
        }

        // Update animated video billboard texture asynchronously on dedicated transfer queue (or inline fallback)
        if (m_videoBillboard && m_videoBillboard->isOpen() && !skipRayTracing) {
            if (m_videoBillboard->usesDedicatedTransferQueue()) {
                hasVideoUploadWait = m_videoBillboard->submitAsyncUpload(m_currentFrame, videoUploadWaitSem);
            } else {
                m_videoBillboard->uploadFrame(cmd, m_currentFrame);
            }
        }

        if (!skipRayTracing && m_rtOrchestrator) {
            RayTracingDispatchParams rtParams{};
            rtParams.frameSlot = m_currentFrame;
            rtParams.dispatchWidth = renderW;
            rtParams.dispatchHeight = renderH;
            rtParams.fullWidth = renderW;
            rtParams.fullHeight = renderH;
            rtParams.tileOffsetX = 0;
            rtParams.tileOffsetY = 0;
            rtParams.spp = activeSpp;
            rtParams.bounces = activeBounces;
            rtParams.fractionalSpp = activeFractionalSpp;
            rtParams.totalCompositeSpp = 0;
            rtParams.cameraFlags = flags;
            rtParams.accumReset = accumReset;
            rtParams.isMultiGpu = false;
            rtParams.mgpuMode = MultiGpuMode::Off;
            rtParams.skipRayTracing = false;
            rtParams.frameIndex = m_frameIndex;
            rtParams.cameraMovedLastFrame = m_cameraMovedLastFrame;
            rtParams.isRestirActive = isRestirActive();
            rtParams.envNeeEnabled = m_envNeeEnabled;

            if (!m_config.adaptive_demand_dir.empty() &&
                m_config.adaptive_ray_budget_max > 0u &&
                m_config.warmup_frames != 100000u &&
                m_superResolution &&
                m_superResolution->getUpwaysPipeline()) {
                UpwaysPipeline* upw = m_superResolution->getUpwaysPipeline();
                const std::string demandPath = std::format("{}/frame_{:05d}_demand.bin", m_config.adaptive_demand_dir, m_frameIndex);
                std::vector<uint8_t> demandR8;
                if (UpwaysPipeline::parseAdaptiveDemandFile(demandPath, upw->getInputWidth(), upw->getInputHeight(), demandR8)) {
                    upw->recordUploadAdaptiveRayBudgetBytes(cmd, m_currentFrame, demandR8.data(), demandR8.size());
                } else if (m_frameIndex == 0u) {
                    upw->recordClearAdaptiveRayBudget(cmd);
                }
                if (m_wavefrontPipeline) {
                    m_wavefrontPipeline->setAdaptiveRayBudgetView(upw->getAdaptiveRayBudgetView(), static_cast<int32_t>(m_currentFrame));
                }
            }

            m_rtOrchestrator->recordRayTracing(
                cmd, rtParams,
                m_frameImages[m_currentFrame],
                m_accumImage,
                m_mlDiffuseImage,
                m_mlSpecularImage,
                m_normalDepthImage,
                m_prevNormalDepthImage,
                m_centerDepthBuffers[m_currentFrame].get(),
                m_causticsPipeline.get(),
                m_governor.get(),
                m_camera.get(),
                m_sceneData,
                m_numTriangles, m_numMaterials, m_numLights, m_numOpaqueTriangles,
                hasEnvMap, envIntensity,
                m_config,
                m_mlSkipImage,
                m_mlSpecAlbedoImage,
                m_mlDirectDiffuseImage,
                m_mlIndirectDiffuseImage,
                m_mlDirectSpecularImage,
                m_mlIndirectSpecularImage,
                m_mlIrradianceImage,
                m_mlPrimaryGuideImage,
                m_mlSurfaceMvImage,
                m_mlDiffHitDistImage,
                m_mlSpecVmvImage,
                m_mlSkipCompactImage,
                m_motionVectorImage
            );
        }

        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queryPool, qBase + 1);

        bool needDecoupledPost = (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                                  m_config.denoiser_mode == DenoiserMode::Reblur ||
                                  m_config.denoiser_mode == DenoiserMode::Upways ||
                                  m_config.upscaler_mode == UpscalerMode::Upways ||
                                  m_config.upscaler_mode == UpscalerMode::FSR);

        if (!needDecoupledPost && m_postProcess && m_postProcess->hasFusedPipeline() && !skipRayTracing) {
            // Fused Accumulation Running Average + ACES Tonemapping (Zero-Copy Register Pass Fusion)
            // Eliminates intermediate compute pipeline barrier and 132.7 MB round-trip VRAM read of m_accumImage.
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2);

            PostProcessPipeline::FusedAccumTonemapPushConstants fusedPC{};
            fusedPC.width = renderW;
            fusedPC.height = renderH;
            const uint32_t rawFusedSamples = (m_config.progressive_accumulation && !accumReset) ? m_accumulatedSamples : 1u;
            fusedPC.sampleCount = (rawFusedSamples & 0x3FFFFFFFu) | (static_cast<uint32_t>(m_config.accum_format) << 30u);
            fusedPC.invSpp = 1.0f;
            fusedPC.exposure = m_config.exposure;
            fusedPC.applyACES = m_config.aces_tonemap ? 1u : 0u;
            fusedPC.displayMode = (m_swapchain && !m_config.headless) ? static_cast<uint32_t>(m_swapchain->getHdrMode()) : 0u;
            fusedPC.peakNits = getEffectiveHdrPeakNits();
            fusedPC.paperWhiteNits = getEffectiveHdrPaperWhiteNits();
            fusedPC.pad = 0;

            m_postProcess->recordFusedAccumTonemap(cmd, m_currentFrame, fusedPC);

            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3);
        } else {
            // Decoupled Path (Used when FFX Ray Regeneration, ReBLUR, Upways, or FSR is active or RT was skipped)
            // Running Average Accumulation Pass
            // Skipped when Upways, ReBLUR, or FFX Ray Regeneration is active because they consume raw split signals directly.
            const bool isDenoisedWithoutRunningAvg =
                (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways) ||
                ((m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                  m_config.denoiser_mode == DenoiserMode::Reblur) &&
                 m_config.capture_training_data_dir.empty());
            if (!skipRayTracing && !isDenoisedWithoutRunningAvg && m_postProcess && m_postProcess->hasRunningAvgPipeline()) {
                PostProcessPipeline::RunningAvgPushConstants avgPC{};
                avgPC.width = renderW;
                avgPC.height = renderH;
                const uint32_t rawAvgSamples = (m_config.progressive_accumulation && !accumReset) ? m_accumulatedSamples : 1u;
                avgPC.sampleCount = (rawAvgSamples & 0x3FFFFFFFu) | (static_cast<uint32_t>(m_config.accum_format) << 30u);
                avgPC.invSpp = 1.0f;

                m_postProcess->recordRunningAvg(cmd, m_currentFrame, avgPC);
            }

            bool resetTemporal = hardReset || m_temporalResetRequested;
            m_temporalResetRequested = false;

            // AMD FSR Ray Regeneration / Analytical ReBLUR Denoisers (run at internal renderW x renderH)
            bool ffxRrRun = false;
            bool reblurRun = false;
            const bool useDenoiserPipeline = (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) &&
                                             m_config.upscaler_mode != UpscalerMode::Upways;
            const bool useReblurPipeline = (m_config.denoiser_mode == DenoiserMode::Reblur) &&
                                           m_config.upscaler_mode != UpscalerMode::Upways;
            const bool useUpwaysPipeline =
                (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways);
            const bool anyDenoiseOrUpscale =
                (useDenoiserPipeline && m_denoiser && m_denoiser->isInitialized()) ||
                (useReblurPipeline && m_reblurDenoiser && m_reblurDenoiser->isInitialized()) ||
                useUpwaysPipeline ||
                (m_config.upscaler_mode == UpscalerMode::FSR && m_superResolution);

            if (anyDenoiseOrUpscale) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 4);
            }

            if (!skipRayTracing && useDenoiserPipeline && m_denoiser && m_denoiser->isInitialized()) {
                m_denoiser->recordDenoise(
                    cmd, m_currentFrame, resetTemporal,
                    m_normalDepthImage, m_motionVectorImage,
                    m_mlAlbedoRoughnessImage, m_mlSpecAlbedoImage,
                    m_mlSkipImage,
                    m_mlDirectDiffuseImage, m_mlIndirectDiffuseImage,
                    m_mlDirectSpecularImage, m_mlIndirectSpecularImage,
                    buildDenoiserCameraMatrices(renderW, renderH)
                );
                ffxRrRun = true;
            } else if (!skipRayTracing && useReblurPipeline && m_reblurDenoiser && m_reblurDenoiser->isInitialized()) {
                ScopedGpuDebugLabel lblReblur(cmd, "ReBLUR::Denoise", 0.65f, 0.45f, 0.90f);
                const bool coupledWithFsr = (m_config.upscaler_mode == UpscalerMode::FSR);
                m_reblurDenoiser->recordDenoise(
                    cmd, m_currentFrame, resetTemporal,
                    m_mlIrradianceImage, m_mlPrimaryGuideImage, m_mlSurfaceMvImage,
                    m_mlDiffHitDistImage, m_mlSpecVmvImage, m_mlSkipCompactImage,
                    buildReblurCameraMatrices(renderW, renderH, coupledWithFsr)
                );
                reblurRun = true;
            }

            // Upways Neural Denoiser & Super-Resolution (Wave32 WMMA)
            bool upwaysRun = false;
            if (!skipRayTracing && !ffxRrRun && !reblurRun && useUpwaysPipeline) {
                if (m_superResolution) {
                    recordLiveHrGuidePassIfNeeded(cmd);
                    upwaysRun = m_superResolution->dispatchUpways(
                        cmd, resetTemporal, m_config, m_camera.get(),
                        m_frameIndex, m_cameraMovedLastFrame, m_accumulatedSamples,
                        m_mlAlbedoRoughnessImage, m_normalDepthImage,
                        m_postProcess.get(), m_outputImage
                    );
                }
            }

            // AMD FidelityFX Super Resolution (FSR 3.1 / FSR 4.1 stub)
            // Decoupled pipeline: when a render-res denoiser ran first, FSR consumes its denoised image (renderW x renderH)
            // and reconstructs to display resolution (m_config.width x m_config.height).
            bool fsrRun = false;
            if (!skipRayTracing && m_config.upscaler_mode == UpscalerMode::FSR) {
                if (m_superResolution) {
                    Image* fsrInputImage = m_accumImage;
                    bool denoisedInput = false;
                    if (ffxRrRun && m_denoiser && m_denoiser->getDenoisedImage()) {
                        fsrInputImage = m_denoiser->getDenoisedImage();
                        denoisedInput = true;
                    } else if (reblurRun && m_reblurDenoiser && m_reblurDenoiser->getDenoisedImage()) {
                        fsrInputImage = m_reblurDenoiser->getDenoisedImage();
                        denoisedInput = true;
                    } else if (upwaysRun && m_superResolution->getUpwaysPipeline() && m_superResolution->getUpwaysPipeline()->getOutputImage()) {
                        fsrInputImage = m_superResolution->getUpwaysPipeline()->getOutputImage();
                        denoisedInput = true;
                    }
                    fsrRun = m_superResolution->dispatchFsr(
                        cmd, resetTemporal, m_config, m_frameIndex,
                        m_cameraMovedLastFrame, denoisedInput ? 1u : m_accumulatedSamples,
                        fsrInputImage, m_normalDepthImage, m_motionVectorImage,
                        m_mgpu.get(), denoisedInput ? nullptr : m_secTransferBuffer, m_currentFrame,
                        m_postProcess.get(), m_outputImage,
                        [this]() { updateFsrDescriptors(); },
                        m_camera.get(),
                        static_cast<float>((m_lastFrameTimeMs > 0.1 && m_lastFrameTimeMs < 1000.0) ? m_lastFrameTimeMs : 16.667),
                        (!denoisedInput && (!m_mgpu || !m_mgpu->isMultiGpuActive())) ? m_frameImages[m_currentFrame] : nullptr,
                        denoisedInput
                    );
                }
            }

            if (anyDenoiseOrUpscale) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 5);
            }

            // Tonemapping (preserve last denoised/upscaled output when skipRayTracing is active)
            const bool useFrozenFsr = skipRayTracing && m_superResolution &&
                (m_config.upscaler_mode == UpscalerMode::FSR) &&
                m_superResolution->getFsrUpscaler() &&
                m_superResolution->getFsrUpscaler()->getOutputImage();
            const bool useFrozenUpways = skipRayTracing && m_superResolution &&
                useUpwaysPipeline &&
                m_superResolution->getUpwaysPipeline() &&
                m_superResolution->getUpwaysPipeline()->getOutputImage();
            const bool useFrozenFfxRr = skipRayTracing && useDenoiserPipeline &&
                m_denoiser && m_denoiser->isInitialized() && m_denoiser->getDenoisedImage();
            const bool useFrozenReblur = skipRayTracing && useReblurPipeline &&
                m_reblurDenoiser && m_reblurDenoiser->isInitialized() && m_reblurDenoiser->getDenoisedImage();

            VkDescriptorSet tmSet = m_postProcess ? m_postProcess->getTonemapDescSet() : VK_NULL_HANDLE;
            if (m_superResolution && (fsrRun || useFrozenFsr)) {
                tmSet = m_superResolution->getTonemapFsrDescSet();
                tonemapConstants.totalSamples = 1u;
            } else if (m_superResolution && (upwaysRun || useFrozenUpways || (m_config.upscaler_mode == UpscalerMode::Upways && m_superResolution->getUpwaysPipeline()))) {
                tmSet = m_superResolution->getTonemapUpwaysDescSet(m_currentFrame);
                tonemapConstants.totalSamples = 1u;
            } else if (ffxRrRun || useFrozenFfxRr) {
                tmSet = m_denoiser->getTonemapDescSet();
                tonemapConstants.totalSamples = 1u;
            } else if (reblurRun || useFrozenReblur) {
                tmSet = m_reblurDenoiser->getTonemapDescSet(m_currentFrame);
                tonemapConstants.totalSamples = 1u;
            } else if (m_superResolution && m_config.upscaler_mode == UpscalerMode::FSR && m_superResolution->getFsrUpscaler()) {
                tmSet = m_superResolution->getTonemapFsrDescSet();
                tonemapConstants.totalSamples = 1u;
            } else if (m_superResolution) {
                tonemapConstants.totalSamples = 1u;
            }

            tonemapConstants.visualizeSplit = 0;
            ScopedGpuDebugLabel lblTonemap(cmd, "PostProcess::Tonemap", 0.85f, 0.40f, 0.40f);
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2);
            if (m_postProcess) {
                m_postProcess->recordTonemap(cmd, tmSet, m_config.width, m_config.height, tonemapConstants);
            }
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3);
        }
    } else {
        // --- Multi-GPU Path (Checkerboard Tiling / Band-Parallel / Sample Parallelism) ---
        hasPostSubmission = true;
        bool resetTemporal = hardReset || m_temporalResetRequested;
        m_temporalResetRequested = false;
        bool bandPrimaryUpwaysOk = false;
        bool bandPrimaryReblurOk = false;

        const bool reblurCoupledWithFsr = (m_config.upscaler_mode == UpscalerMode::FSR);
        const ReblurDenoiserPipeline::CameraMatrices reblurCamMats =
            (m_config.denoiser_mode == DenoiserMode::Reblur && m_config.upscaler_mode != UpscalerMode::Upways)
                ? buildReblurCameraMatrices(renderW, renderH, reblurCoupledWithFsr)
                : ReblurDenoiserPipeline::CameraMatrices{};

        UpwaysCameraMotion upwaysCamMotion{};
        if (m_camera) {
            const glm::vec2 currJitPx(ubo.jitterOffset.x, ubo.jitterOffset.y);
            const bool useReset = resetTemporal || !m_hasPrevReblurCamera ||
                (m_superResolution && m_superResolution->getUpwaysPipeline() &&
                 !m_superResolution->getUpwaysPipeline()->isHistoryValid());
            const glm::vec2 prevJitPx = useReset
                ? currJitPx
                : glm::vec2(m_prevDenoiseJitterUv.x * static_cast<float>(renderW),
                            m_prevDenoiseJitterUv.y * static_cast<float>(renderH));
            const glm::mat4 currView = m_camera->getViewMatrix();
            const glm::mat4 prevView = useReset ? currView : m_camera->getPrevViewMatrix();
            const float tanHalfFovY = std::tan(0.5f * glm::radians(m_camera->getFov()));
            const float aspectRatio = (m_camera->getAspect() > 1e-4f)
                ? m_camera->getAspect()
                : ((renderH > 0u) ? (static_cast<float>(renderW) / static_cast<float>(renderH)) : 1.0f);
            upwaysCamMotion = makeUpwaysCameraMotion(currView, prevView, tanHalfFovY, aspectRatio, prevJitPx);
        }

        MultiGpuPlanParams planParams{
            m_config,
            m_mgpu.get(),
            m_governor.get(),
            m_camera.get(),
            m_secTransferBuffer,
            m_cameraUBOs[m_currentFrame].get(),
            ubo,
            m_currentFrame,
            m_frameIndex,
            activeSpp,
            activeBounces,
            activeFractionalSpp,
            flags,
            accumReset,
            cameraMovedThisFrame,
            m_cameraMovedLastFrame,
            hardReset,
            skipRayTracing,
            renderW,
            renderH,
            m_numTriangles,
            m_numMaterials,
            m_numLights,
            m_numOpaqueTriangles,
            hasEnvMap,
            envIntensity,
            resetTemporal,
            m_accumulatedSamples,
            m_envNeeEnabled,
            reblurCamMats,
            upwaysCamMotion
        };

        const bool useDenoiserPipeline = (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration) &&
                                         m_config.upscaler_mode != UpscalerMode::Upways;
        const bool useReblurPipeline = (m_config.denoiser_mode == DenoiserMode::Reblur) &&
                                       m_config.upscaler_mode != UpscalerMode::Upways;
        const bool anyDenoiseOrUpscale =
            (useDenoiserPipeline && m_denoiser && m_denoiser->isInitialized()) ||
            (useReblurPipeline && m_reblurDenoiser && m_reblurDenoiser->isInitialized()) ||
            (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways) ||
            (m_config.upscaler_mode == UpscalerMode::FSR && m_superResolution);
        const bool needDecoupledMgpuPost = (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                                            m_config.denoiser_mode == DenoiserMode::Reblur ||
                                            m_config.denoiser_mode == DenoiserMode::Upways ||
                                            m_config.upscaler_mode == UpscalerMode::Upways ||
                                            m_config.upscaler_mode == UpscalerMode::FSR);

        if (m_mgpuCoordinator) {
            if (!skipRayTracing && m_mgpu && m_mgpu->isMultiGpuActive() && m_mgpu->isSecondaryInitialized()) {
                if (m_tlasUpdatePipeline && m_tlasUpdatePipeline->needsGpuUpdate()) {
                    m_mgpu->syncDynamicInstances(
                        m_tlasUpdatePipeline->getCpuShaderInstances(),
                        m_tlasUpdatePipeline->getCpuInputInstances(),
                        m_tlasUpdatePipeline->needsTlasRebuild(),
                        true
                    );
                }
                if (m_dynamicScene && m_dynamicScene->hasDynamicLightUpdate()) {
                    m_mgpu->syncDynamicLights(
                        m_dynamicScene->getCpuDynamicLights(),
                        m_dynamicScene->getCpuDynamicLightTree()
                    );
                }
                if (m_videoBillboard && m_videoBillboard->hasNewFrame() && m_videoBillboard->getDecoder()) {
                    m_mgpu->stageVideoFrame(
                        m_videoBillboard->getDecoder()->getRgbaPixels(),
                        m_videoBillboard->getDecoder()->getRgbaSize()
                    );
                }
            }
            const VkBuffer prevSharedBuf0 = (m_mgpu && m_mgpu->isSecondaryInitialized())
                ? m_mgpu->getPrimarySharedBuffer(0)
                : VK_NULL_HANDLE;
            mgpuPlan = m_mgpuCoordinator->planAndLaunchSecondary(planParams, m_accumulatedSamples, accumReset);
            m_slotWasBandParallel[m_currentFrame] = mgpuPlan.isBandParallel;
            m_slotWasReblurBandParallel[m_currentFrame] = mgpuPlan.isReblurBandParallel;
            m_slotWasUpwaysBandParallel[m_currentFrame] = mgpuPlan.isBandParallel;
            if (m_mgpu && m_mgpu->isSecondaryInitialized() &&
                (m_mgpu->getPrimarySharedBuffer(0) != prevSharedBuf0 ||
                 m_mgpu->getSharedBufferGeneration() != m_lastMergedSharedGen)) {
                updateMergeDescriptors();
                if (m_reblurDenoiser && m_postProcess && m_outputImage) {
                    m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
                }
            }

            if (useReblurPipeline && m_reblurDenoiser) {
                const uint32_t targetReblurH = mgpuPlan.isReblurBandParallel ? mgpuPlan.upwaysBand.topLrH : renderH;
                if (m_reblurDenoiser->getWidth() != renderW ||
                    m_reblurDenoiser->getHeight() != targetReblurH ||
                    m_reblurDenoiser->getOutputFullHeight() != renderH) {
                    vkDeviceWaitIdle(device);
                    m_reblurDenoiser->resize(renderW, targetReblurH, m_config.accum_format, VK_NULL_HANDLE, renderH);
                    m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
                }
            }

            auto onPreRecord = [this](VkCommandBuffer c) {
                // GPU-Timeline TLAS Update / Refit & Dynamic Light Upload (Tier 3)
                if (m_tlasUpdatePipeline && m_tlasUpdatePipeline->needsGpuUpdate() && m_tlas) {
                    recordGpuTlasUpdate(c, m_currentFrame, true);
                }
                if (m_dynamicScene) {
                    m_dynamicScene->recordDynamicLightUpload(c, m_currentFrame);
                }
                // Update animated video billboard texture if a new frame is ready
                if (m_videoBillboard && m_videoBillboard->isOpen()) {
                    m_videoBillboard->uploadFrame(c, m_currentFrame);
                }
            };

            std::function<void(VkCommandBuffer)> onPostRecord;
            if (mgpuPlan.isUpwaysBandParallel && !skipRayTracing && m_superResolution) {
                onPostRecord = [&](VkCommandBuffer c) {
                    VkMemoryBarrier2 rtToUpwaysBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    rtToUpwaysBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rtToUpwaysBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    rtToUpwaysBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rtToUpwaysBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    VkDependencyInfo rtToUpwaysDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    rtToUpwaysDep.memoryBarrierCount = 1u;
                    rtToUpwaysDep.pMemoryBarriers = &rtToUpwaysBarrier;
                    vkCmdPipelineBarrier2(c, &rtToUpwaysDep);

                    recordLiveHrGuidePassIfNeeded(c);
                    bandPrimaryUpwaysOk = m_superResolution->dispatchUpways(
                        c, resetTemporal, m_config, m_camera.get(),
                        m_frameIndex, m_cameraMovedLastFrame, m_accumulatedSamples,
                        m_mlAlbedoRoughnessImage, m_normalDepthImage,
                        m_postProcess.get(), m_outputImage,
                        &mgpuPlan.upwaysBand
                    );
                };
            } else if (mgpuPlan.isReblurBandParallel && !skipRayTracing && m_reblurDenoiser && m_reblurDenoiser->isInitialized()) {
                onPostRecord = [&](VkCommandBuffer c) {
                    VkMemoryBarrier2 rtToReblurBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    rtToReblurBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rtToReblurBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    rtToReblurBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rtToReblurBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    VkDependencyInfo rtToReblurDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    rtToReblurDep.memoryBarrierCount = 1u;
                    rtToReblurDep.pMemoryBarriers = &rtToReblurBarrier;
                    vkCmdPipelineBarrier2(c, &rtToReblurDep);

                    ReblurDenoiserPipeline::ReblurBandParams topBand{};
                    topBand.bandY0 = 0u;
                    topBand.fullHeight = renderH;
                    topBand.keepYStart = 0u;
                    topBand.keepYEnd = 0u;
                    topBand.fusedBandPack = false;
                    topBand.bandPackSlot = 0u;

                    m_reblurDenoiser->recordDenoise(
                        c, m_currentFrame, resetTemporal,
                        m_mlIrradianceImage, m_mlPrimaryGuideImage, m_mlSurfaceMvImage,
                        m_mlDiffHitDistImage, m_mlSpecVmvImage, m_mlSkipCompactImage,
                        reblurCamMats,
                        topBand
                    );
                    bandPrimaryReblurOk = true;
                };
            }

            m_mgpuCoordinator->recordPrimaryRayTracing(
                cmd, queue, device,
                mgpuPlan, planParams,
                qBase, m_queryPool,
                m_rtCompleteSemaphores[m_currentFrame],
                m_rtOrchestrator.get(),
                m_frameImages[m_currentFrame],
                m_accumImage,
                m_mlDiffuseImage,
                m_mlSpecularImage,
                m_normalDepthImage,
                m_prevNormalDepthImage,
                m_causticsPipeline.get(),
                m_sceneData,
                onPreRecord,
                m_mlSkipImage,
                m_mlSpecAlbedoImage,
                m_mlDirectDiffuseImage,
                m_mlIndirectDiffuseImage,
                m_mlDirectSpecularImage,
                m_mlIndirectSpecularImage,
                m_mlIrradianceImage,
                m_mlPrimaryGuideImage,
                m_mlSurfaceMvImage,
                m_mlDiffHitDistImage,
                m_mlSpecVmvImage,
                m_mlSkipCompactImage,
                onPostRecord
            );

            if (m_context->hasDedicatedAsyncCompute() && !skipRayTracing && !mgpuPlan.isSampleBlendFsr3 && !mgpuPlan.isBandParallel) {
                useAsyncComputeMerge = m_mgpuCoordinator->executeAsyncMerge(
                    m_context->getAsyncComputeQueue(),
                    mgpuPlan, planParams,
                    m_postProcess.get(),
                    m_frameImages[mgpuPlan.slot],
                    m_mlDiffuseImage,
                    m_rtCompleteSemaphores[m_currentFrame],
                    m_normalDepthImage,
                    m_prevNormalDepthImage
                );
            }

            if (hasPostSubmission) {
                // Record Merge/Post commands on primary GPU into postCmd
                activeCmd = m_postCommandBuffers[m_currentFrame];
                vkResetCommandBuffer(activeCmd, 0);
                VkCommandBufferBeginInfo postBeginInfo{};
                postBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                vkBeginCommandBuffer(activeCmd, &postBeginInfo);

                if (!useAsyncComputeMerge) {
                    m_mgpuCoordinator->recordMergePass(
                        activeCmd, mgpuPlan, planParams,
                        m_postProcess.get(),
                        m_frameImages[mgpuPlan.slot],
                        m_mlDiffuseImage,
                        m_normalDepthImage,
                        m_prevNormalDepthImage
                    );
                }
            }
        }

        // Post-processing passes on activeCmd: FFX RR / ReBLUR / Upways / FSR / Tonemap
        if (hasPostSubmission) {
        // AMD FSR Ray Regeneration / Analytical ReBLUR Denoisers (run at internal renderW x renderH)
        bool ffxRrRun = false;
        bool reblurRun = false;

        if (anyDenoiseOrUpscale) {
            vkCmdWriteTimestamp2(activeCmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 4);
        }

        if (!skipRayTracing && useDenoiserPipeline && m_denoiser && m_denoiser->isInitialized()) {
            m_denoiser->recordDenoise(
                activeCmd, m_currentFrame, resetTemporal,
                m_normalDepthImage, m_motionVectorImage,
                m_mlAlbedoRoughnessImage, m_mlSpecAlbedoImage,
                m_mlSkipImage,
                m_mlDirectDiffuseImage, m_mlIndirectDiffuseImage,
                m_mlDirectSpecularImage, m_mlIndirectSpecularImage,
                buildDenoiserCameraMatrices(renderW, renderH)
            );
            ffxRrRun = true;
        } else if (!skipRayTracing && useReblurPipeline && !mgpuPlan.isReblurBandParallel && m_reblurDenoiser && m_reblurDenoiser->isInitialized()) {
            m_reblurDenoiser->recordDenoise(
                activeCmd, m_currentFrame, resetTemporal,
                m_mlIrradianceImage, m_mlPrimaryGuideImage, m_mlSurfaceMvImage,
                m_mlDiffHitDistImage, m_mlSpecVmvImage, m_mlSkipCompactImage,
                reblurCamMats
            );
            reblurRun = true;
        }

        bool upwaysRun = false;
        bool fusedBandStitchActive = false;
        bool fusedBandStitchReblur = false;
        VkBuffer fusedStitchBuf = VK_NULL_HANDLE;
        VkDeviceSize fusedStitchSize = 0;
        uint32_t fusedStitchYStart = 0;
        uint32_t fusedStitchRowCount = 0;
        if (mgpuPlan.isUpwaysBandParallel) {
            m_lastFrameWasReblurBandParallel = false;
            if (!skipRayTracing && m_superResolution && m_mgpu) {
                VkBuffer stitchBuf = m_mgpu->getPrimarySharedBuffer(mgpuPlan.slot);
                if (stitchBuf == VK_NULL_HANDLE && m_secTransferBuffer) {
                    stitchBuf = m_secTransferBuffer->getBuffer();
                }
                const uint32_t rowCount = m_config.height - mgpuPlan.upwaysBand.splitHrY;
                if (stitchBuf != VK_NULL_HANDLE && rowCount > 0u) {
                    fusedBandStitchActive = true;
                    fusedStitchBuf = stitchBuf;
                    fusedStitchSize = std::max<VkDeviceSize>(mgpuPlan.frameBytes, m_mgpu->getSharedBufferSize());
                    fusedStitchYStart = mgpuPlan.upwaysBand.splitHrY;
                    fusedStitchRowCount = rowCount;
                    m_lastUpwaysBandSplit = mgpuPlan.upwaysBand;
                    m_lastUpwaysBandSlot = mgpuPlan.slot;
                    m_lastUpwaysBandBytes = mgpuPlan.frameBytes;
                    m_lastFrameWasUpwaysBandParallel = true;
                }
            } else if (skipRayTracing && m_lastFrameWasUpwaysBandParallel && m_superResolution && m_mgpu) {
                VkBuffer stitchBuf = m_mgpu->getPrimarySharedBuffer(m_lastUpwaysBandSlot);
                if (stitchBuf == VK_NULL_HANDLE && m_secTransferBuffer) {
                    stitchBuf = m_secTransferBuffer->getBuffer();
                }
                const uint32_t rowCount = (m_config.height > m_lastUpwaysBandSplit.splitHrY)
                    ? (m_config.height - m_lastUpwaysBandSplit.splitHrY)
                    : 0u;
                if (stitchBuf != VK_NULL_HANDLE && rowCount > 0u) {
                    fusedBandStitchActive = true;
                    fusedStitchBuf = stitchBuf;
                    fusedStitchSize = std::max<VkDeviceSize>(m_lastUpwaysBandBytes, m_mgpu->getSharedBufferSize());
                    fusedStitchYStart = m_lastUpwaysBandSplit.splitHrY;
                    fusedStitchRowCount = rowCount;
                }
            } else {
                m_lastFrameWasUpwaysBandParallel = false;
            }
            upwaysRun = bandPrimaryUpwaysOk || (m_superResolution && m_superResolution->getUpwaysPipeline() != nullptr);
        } else if (mgpuPlan.isReblurBandParallel) {
            m_lastFrameWasUpwaysBandParallel = false;
            if (!skipRayTracing && m_reblurDenoiser && m_mgpu) {
                VkBuffer stitchBuf = m_mgpu->getPrimarySharedBuffer(mgpuPlan.slot);
                if (stitchBuf == VK_NULL_HANDLE && m_secTransferBuffer) {
                    stitchBuf = m_secTransferBuffer->getBuffer();
                }
                const uint32_t rowCount = (m_config.height > mgpuPlan.upwaysBand.splitHrY)
                    ? (m_config.height - mgpuPlan.upwaysBand.splitHrY)
                    : 0u;
                if (stitchBuf != VK_NULL_HANDLE && rowCount > 0u) {
                    fusedBandStitchActive = true;
                    fusedBandStitchReblur = true;
                    fusedStitchBuf = stitchBuf;
                    fusedStitchSize = std::max<VkDeviceSize>(mgpuPlan.frameBytes, m_mgpu->getSharedBufferSize());
                    fusedStitchYStart = mgpuPlan.upwaysBand.splitHrY;
                    fusedStitchRowCount = rowCount;
                    m_lastUpwaysBandSplit = mgpuPlan.upwaysBand;
                    m_lastUpwaysBandSlot = mgpuPlan.slot;
                    m_lastUpwaysBandBytes = mgpuPlan.frameBytes;
                    m_lastFrameWasReblurBandParallel = true;
                }
            } else if (skipRayTracing && m_lastFrameWasReblurBandParallel && m_reblurDenoiser && m_mgpu) {
                VkBuffer stitchBuf = m_mgpu->getPrimarySharedBuffer(m_lastUpwaysBandSlot);
                if (stitchBuf == VK_NULL_HANDLE && m_secTransferBuffer) {
                    stitchBuf = m_secTransferBuffer->getBuffer();
                }
                const uint32_t rowCount = (m_config.height > m_lastUpwaysBandSplit.splitHrY)
                    ? (m_config.height - m_lastUpwaysBandSplit.splitHrY)
                    : 0u;
                if (stitchBuf != VK_NULL_HANDLE && rowCount > 0u) {
                    fusedBandStitchActive = true;
                    fusedBandStitchReblur = true;
                    fusedStitchBuf = stitchBuf;
                    fusedStitchSize = std::max<VkDeviceSize>(m_lastUpwaysBandBytes, m_mgpu->getSharedBufferSize());
                    fusedStitchYStart = m_lastUpwaysBandSplit.splitHrY;
                    fusedStitchRowCount = rowCount;
                }
            } else {
                m_lastFrameWasReblurBandParallel = false;
            }
            reblurRun = bandPrimaryReblurOk || (m_reblurDenoiser && m_reblurDenoiser->isInitialized());
        } else {
            m_lastFrameWasUpwaysBandParallel = false;
            m_lastFrameWasReblurBandParallel = false;
            if (!skipRayTracing && !ffxRrRun && !reblurRun && (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways)) {
                if (m_superResolution) {
                    recordLiveHrGuidePassIfNeeded(activeCmd);
                    upwaysRun = m_superResolution->dispatchUpways(
                        activeCmd, resetTemporal, m_config, m_camera.get(),
                        m_frameIndex, m_cameraMovedLastFrame, m_accumulatedSamples,
                        m_mlAlbedoRoughnessImage, m_normalDepthImage,
                        m_postProcess.get(), m_outputImage
                    );
                }
            }
        }

        bool fsrRun = false;
        if (!skipRayTracing && m_config.upscaler_mode == UpscalerMode::FSR) {
            if (m_superResolution) {
                Image* fsrInputImage = m_accumImage;
                bool denoisedInput = false;
                if (ffxRrRun && m_denoiser && m_denoiser->getDenoisedImage()) {
                    fsrInputImage = m_denoiser->getDenoisedImage();
                    denoisedInput = true;
                } else if (reblurRun && m_reblurDenoiser && m_reblurDenoiser->getDenoisedImage()) {
                    fsrInputImage = m_reblurDenoiser->getDenoisedImage();
                    denoisedInput = true;
                } else if (upwaysRun && m_superResolution->getUpwaysPipeline() && m_superResolution->getUpwaysPipeline()->getOutputImage()) {
                    fsrInputImage = m_superResolution->getUpwaysPipeline()->getOutputImage();
                    denoisedInput = true;
                }
                const bool fsrUpscaling = (renderW < m_config.width || renderH < m_config.height);
                fsrRun = m_superResolution->dispatchFsr(
                    activeCmd, resetTemporal, m_config, m_frameIndex,
                    m_cameraMovedLastFrame, denoisedInput ? 1u : m_accumulatedSamples,
                    fsrInputImage, m_normalDepthImage, m_motionVectorImage,
                    m_mgpu.get(), denoisedInput ? nullptr : m_secTransferBuffer, m_currentFrame,
                    m_postProcess.get(), m_outputImage,
                    [this]() { updateFsrDescriptors(); },
                    m_camera.get(),
                    static_cast<float>((m_lastFrameTimeMs > 0.1 && m_lastFrameTimeMs < 1000.0) ? m_lastFrameTimeMs : 16.667),
                    (!denoisedInput && (m_cameraMovedLastFrame || fsrUpscaling)) ? m_frameImages[mgpuPlan.slot] : nullptr,
                    denoisedInput
                );
            }
        }

        if (anyDenoiseOrUpscale) {
            vkCmdWriteTimestamp2(activeCmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 5);
        }

        const bool useUpwaysPipeline =
            (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways);
        const bool useFrozenFsr = skipRayTracing && m_superResolution &&
            (m_config.upscaler_mode == UpscalerMode::FSR) &&
            m_superResolution->getFsrUpscaler() &&
            m_superResolution->getFsrUpscaler()->getOutputImage();
        const bool useFrozenUpways = skipRayTracing && m_superResolution &&
            useUpwaysPipeline &&
            m_superResolution->getUpwaysPipeline() &&
            m_superResolution->getUpwaysPipeline()->getOutputImage();
        const bool useFrozenFfxRr = skipRayTracing && useDenoiserPipeline &&
            m_denoiser && m_denoiser->isInitialized() && m_denoiser->getDenoisedImage();
        const bool useFrozenReblur = skipRayTracing && useReblurPipeline &&
            m_reblurDenoiser && m_reblurDenoiser->isInitialized() && m_reblurDenoiser->getDenoisedImage();

        VkDescriptorSet tmSet = m_postProcess ? m_postProcess->getTonemapDescSet() : VK_NULL_HANDLE;
        if (m_superResolution && (fsrRun || useFrozenFsr)) {
            tmSet = m_superResolution->getTonemapFsrDescSet();
            tonemapConstants.totalSamples = 1u;
        } else if (m_superResolution && (upwaysRun || useFrozenUpways || (m_config.upscaler_mode == UpscalerMode::Upways && m_superResolution->getUpwaysPipeline()))) {
            tmSet = m_superResolution->getTonemapUpwaysDescSet(m_currentFrame);
            tonemapConstants.totalSamples = 1u;
        } else if (ffxRrRun || useFrozenFfxRr) {
            tmSet = m_denoiser->getTonemapDescSet();
            tonemapConstants.totalSamples = 1u;
        } else if (reblurRun || useFrozenReblur) {
            tmSet = m_reblurDenoiser->getTonemapDescSet(m_currentFrame);
            tonemapConstants.totalSamples = 1u;
        } else if (m_superResolution && m_config.upscaler_mode == UpscalerMode::FSR && m_superResolution->getFsrUpscaler()) {
            tmSet = m_superResolution->getTonemapFsrDescSet();
            tonemapConstants.totalSamples = 1u;
        } else if (m_superResolution) {
            tonemapConstants.totalSamples = 1u;
        }

        bool isCheckerboard = (m_mgpu && m_mgpu->isMultiGpuActive() && m_config.mgpu_mode != MultiGpuMode::Off);
        if (isCheckerboard) {
            MultiGpuMode effectiveMode = m_config.mgpu_mode;
            if (effectiveMode == MultiGpuMode::Auto) {
                effectiveMode = (m_config.spp > 1) ? MultiGpuMode::SampleParallel : MultiGpuMode::CheckerboardTile;
            }
            if (effectiveMode == MultiGpuMode::SampleParallel) {
                isCheckerboard = false;
            }
        }
        tonemapConstants.visualizeSplit = fusedBandStitchActive
            ? (m_config.visualize_mgpu_split ? 2u : 0u)
            : ((m_config.visualize_mgpu_split && isCheckerboard) ? 1u : 0u);
        tonemapConstants.tileSize = m_config.tile_size;
        tonemapConstants.displayMode = (m_swapchain && !m_config.headless) ? static_cast<uint32_t>(m_swapchain->getHdrMode()) : 0u;
        tonemapConstants.peakNits = getEffectiveHdrPeakNits();
        tonemapConstants.paperWhiteNits = getEffectiveHdrPaperWhiteNits();
        const bool useFusedMgpuTonemap = !useAsyncComputeMerge && !needDecoupledMgpuPost && !skipRayTracing && !mgpuPlan.isSampleBlendFsr3 &&
                                         !m_config.visualize_mgpu_split && (mgpuPlan.slot == m_currentFrame) &&
                                         m_postProcess && m_postProcess->hasFusedPipeline();
        if (fusedBandStitchActive && !useFusedMgpuTonemap && m_postProcess &&
            (fusedBandStitchReblur ? (m_reblurDenoiser != nullptr) : (m_superResolution != nullptr))) {
            if (fusedBandStitchReblur) {
                m_reblurDenoiser->updateTonemapBandDescriptor(
                    m_currentFrame, m_postProcess.get(), m_outputImage, fusedStitchBuf, fusedStitchSize
                );
                tmSet = m_reblurDenoiser->getTonemapDescSet(m_currentFrame);
            } else {
                m_superResolution->updateTonemapUpwaysBandDescriptor(
                    m_currentFrame, m_postProcess.get(), m_outputImage, fusedStitchBuf, fusedStitchSize
                );
                tmSet = m_superResolution->getTonemapUpwaysDescSet(m_currentFrame);
            }
            tonemapConstants.totalSamples = 1u;
            tonemapConstants.stitchYStart = fusedStitchYStart;
            tonemapConstants.stitchRowCount = fusedStitchRowCount;

            VkMemoryBarrier2 stitchVisBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            stitchVisBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            stitchVisBarrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            stitchVisBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            stitchVisBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;

            VkDependencyInfo stitchVisDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            stitchVisDep.memoryBarrierCount = 1u;
            stitchVisDep.pMemoryBarriers = &stitchVisBarrier;
            vkCmdPipelineBarrier2(activeCmd, &stitchVisDep);
        }
        vkCmdWriteTimestamp2(activeCmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2);
        if (useFusedMgpuTonemap) {
            PostProcessPipeline::FusedAccumTonemapPushConstants fusedPC{};
            fusedPC.width = renderW;
            fusedPC.height = renderH;
            const uint32_t rawMgpuSamples = (m_config.progressive_accumulation && !accumReset) ? m_accumulatedSamples : 1u;
            fusedPC.sampleCount = (rawMgpuSamples & 0x3FFFFFFFu) | (static_cast<uint32_t>(m_config.accum_format) << 30u);
            fusedPC.invSpp = 1.0f;
            fusedPC.exposure = m_config.exposure;
            fusedPC.applyACES = m_config.aces_tonemap ? 1u : 0u;
            fusedPC.displayMode = tonemapConstants.displayMode;
            fusedPC.peakNits = tonemapConstants.peakNits;
            fusedPC.paperWhiteNits = tonemapConstants.paperWhiteNits;
            fusedPC.pad = 0;
            m_postProcess->recordFusedAccumTonemap(activeCmd, m_currentFrame, fusedPC);
        } else if (m_postProcess) {
            m_postProcess->recordTonemap(activeCmd, tmSet, m_config.width, m_config.height, tonemapConstants);
        }
        vkCmdWriteTimestamp2(activeCmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3);
        }
    }

    // 2.9 ReSTIR debug view overlay: overwrites m_outputImage with per-pixel
    // reservoir state (bypasses accumulation and tonemapping entirely).
    if (hasPostSubmission && m_config.debug_view != DebugViewMode::None && m_postProcess && m_outputImage) {
        if (m_restirManager && m_restirManager->isInitialized()) {
            VkMemoryBarrier2 dbgOrderBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            dbgOrderBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            dbgOrderBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            dbgOrderBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            dbgOrderBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dbgDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dbgDep.memoryBarrierCount = 1;
            dbgDep.pMemoryBarriers = &dbgOrderBarrier;
            vkCmdPipelineBarrier2(activeCmd, &dbgDep);

            m_postProcess->updateDebugViewDescriptors(
                m_currentFrame,
                m_restirManager->getReservoirBuffer(m_currentFrame),
                m_restirManager->getGiReservoirBuffer(m_currentFrame),
                m_restirManager->getX1ContextBuffer(),
                m_outputImage
            );
            PostProcessPipeline::DebugViewPushConstants dbgPC{};
            dbgPC.outWidth = m_config.width;
            dbgPC.outHeight = m_config.height;
            dbgPC.resWidth = renderW;
            dbgPC.resHeight = renderH;
            dbgPC.mode = static_cast<uint32_t>(m_config.debug_view);
            m_postProcess->recordDebugView(activeCmd, m_currentFrame, dbgPC);
        } else if (m_frameIndex % 120 == 0) {
            Logger::warn("--debug-view is active but ReSTIR reservoirs are not allocated (enable with --restir).");
        }
    }

    // 3. Interactive Blit & Dear ImGui Overlay
    if (m_presentation && hasPostSubmission) {
        GuiActions guiActions{};
        if (m_presentation->recordPresentation(
            activeCmd, imageIndex, m_outputImage, m_gui.get(), m_config, getStats(),
            isCameraMode(), m_camera.get(), &guiActions, m_availableScenes, m_currentSceneIndex
        )) {
            m_resetAccumulation = true;
            if (!m_config.headless) m_frameTimesMs.clear();
        }
        m_uiDumpBuffer = m_presentation->getUiDumpBuffer();
        if (guiActions.sceneChanged) {
            m_pendingSceneChange = true;
            m_pendingScenePath = guiActions.newScenePath;
        }
        if (guiActions.mgpuModeChanged) {
            m_pendingMgpuModeChange = true;
            m_newMgpuMode = guiActions.newMgpuMode;
        }
        if (guiActions.accumFormatChanged) {
            m_pendingAccumFormatChange = true;
            m_newAccumFormat = guiActions.newAccumFormat;
        }
        if (guiActions.doubleBufferChanged) {
            m_pendingDoubleBufferChange = true;
            m_newDoubleBuffer = guiActions.newDoubleBuffer;
        }
        if (guiActions.tileSizeChanged) {
            m_pendingTileSizeChange = true;
            m_newTileSize = guiActions.newTileSize;
        }
        if (guiActions.hdriReloadRequested) {
            m_pendingHdriReload = true;
            m_pendingHdriPath = guiActions.newHdriPath;
            m_pendingHdriCustom = guiActions.newHdriCustom;
        }
        if (guiActions.envDomeUpdated) {
            m_pendingEnvDomeUpdate = true;
        }
        if (guiActions.resetAccumulation) {
            m_resetAccumulation = true;
            if (!m_config.headless) m_frameTimesMs.clear();
        }
        if (guiActions.rescanUpwaysModels) {
            rebuildCompareCatalog();
        }
        if (guiActions.selectCompareModelIndex >= 0) {
            selectCompareCatalogIndex(guiActions.selectCompareModelIndex);
        }
        if (guiActions.cycleCompareModelDelta != 0) {
            cycleUpwaysModel(guiActions.cycleCompareModelDelta);
        }
        if (guiActions.togglePinModelA) {
            togglePinAbModelA();
        }
        if (guiActions.triggerAbToast) {
            syncAbModelHistory();
            showAbModelToast();
        }
        if (guiActions.flipUpwaysModelAB) {
            flipUpwaysModelAB();
        }
        if (guiActions.exportTelemetry) {
            exportTelemetry(guiActions.exportTelemetryPath);
        }
        if (guiActions.refreshPciStatus) {
            refreshPciStatus();
        }
        if (guiActions.toggleFullscreen) {
            m_pendingToggleFullscreen = true;
        }
        if (guiActions.requestedWidth > 0 && guiActions.requestedHeight > 0) {
            m_pendingResizeW = guiActions.requestedWidth;
            m_pendingResizeH = guiActions.requestedHeight;
        }
        if (guiActions.takeScreenshot) {
            m_pendingScreenshot = true;
        }
        if (guiActions.toggleGui) {
            m_config.enable_gui = !m_config.enable_gui;
            Logger::info("GUI Overlay: {}", m_config.enable_gui ? "ENABLED" : "DISABLED");
            if (m_inputController) {
                m_inputController->syncGuiVisibility(m_config.enable_gui);
            }
        }
        if (guiActions.quitRequested && m_window) {
            m_window->close();
        }
        if (guiActions.cameraModeChanged) {
            setCameraMode(guiActions.newCameraMode);
        }
        if (guiActions.openWorldTeleportAction != 0) {
            m_pendingOpenWorldTeleport = guiActions.openWorldTeleportAction;
        }
        if (guiActions.worldTimeChanged) {
            m_pendingWorldTimeChange = true;
            m_pendingWorldTime = guiActions.newWorldTime;
        }
    }

    if (hasPostSubmission) {
        vkEndCommandBuffer(activeCmd);
    }

    // Wait for secondary GPU completion of slot and PCIe transfer (if MGPU)
    if (isMgpu && !skipRayTracing && m_mgpuCoordinator) {
        m_mgpuCoordinator->syncSecondaryTransfer(m_mgpu.get(), mgpuPlan, skipRayTracing);
    }

    if (hasPostSubmission) {
        // Submit Work
        VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmitInfo.commandBuffer = activeCmd;

        std::vector<VkSemaphoreSubmitInfo> waitSemaphoreInfos;
        std::vector<VkSemaphoreSubmitInfo> signalSemaphoreInfos;

        if (hasVideoUploadWait) {
            waitSemaphoreInfos.push_back(videoUploadWaitSem);
        }

        if (isMgpu && m_mgpuCoordinator) {
            m_mgpuCoordinator->populatePostWaitSemaphores(waitSemaphoreInfos, m_mgpu.get(), m_currentFrame, m_rtCompleteSemaphores[m_currentFrame], skipRayTracing, useAsyncComputeMerge);
        }

        if (!m_config.headless && m_swapchain && m_presentation) {
            VkSemaphoreSubmitInfo waitImg{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
            waitImg.semaphore = m_presentation->getImageAvailableSemaphore(m_currentFrame);
            waitImg.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            waitSemaphoreInfos.push_back(waitImg);

            VkSemaphoreSubmitInfo sigRender{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
            sigRender.semaphore = m_presentation->getRenderFinishedSemaphore(imageIndex);
            sigRender.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            signalSemaphoreInfos.push_back(sigRender);
        }

        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
        submitInfo.waitSemaphoreInfoCount = static_cast<uint32_t>(waitSemaphoreInfos.size());
        submitInfo.pWaitSemaphoreInfos = waitSemaphoreInfos.data();
        submitInfo.signalSemaphoreInfoCount = static_cast<uint32_t>(signalSemaphoreInfos.size());
        submitInfo.pSignalSemaphoreInfos = signalSemaphoreInfos.data();

        VkFence inFlightFence = m_presentation ? m_presentation->getInFlightFence(m_currentFrame) : VK_NULL_HANDLE;
        if (inFlightFence != VK_NULL_HANDLE) {
            vkResetFences(device, 1, &inFlightFence);
        }
        vkQueueSubmit2(queue, 1, &submitInfo, inFlightFence);
    }

    if (m_presentation) {
        m_presentation->present(queue, imageIndex, [this](uint32_t w, uint32_t h, bool f) { onResize(w, h, f); });
    }

    // Execute pending window resolution / fullscreen actions outside of command buffer recording
    if (m_pendingToggleFullscreen) {
        m_pendingToggleFullscreen = false;
        m_window->toggleFullscreen();
    }
    if (m_pendingResizeW > 0 && m_pendingResizeH > 0) {
        uint32_t w = m_pendingResizeW;
        uint32_t h = m_pendingResizeH;
        m_pendingResizeW = 0;
        m_pendingResizeH = 0;
        m_window->setWindowResolution(w, h);
    }

    // High-precision frame pacing if target FPS is set
    if (m_presentation) {
        m_presentation->paceFrame(m_config, m_governor.get(), accumReachedCutoff);
    }

    // Screenshot capture trigger
    if (m_pendingScreenshot) {
        m_pendingScreenshot = false;
        saveScreenshot();
    }

    if (m_screenshotNotificationTimer > 0.0f) {
        float dt = (m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0)
            ? static_cast<float>(m_lastPresentationTimeMs * 0.001)
            : 0.016f;
        m_screenshotNotificationTimer = std::max(0.0f, m_screenshotNotificationTimer - dt);
    }
    if (m_abToastTimer > 0.0f) {
        float dt = (m_lastPresentationTimeMs > 0.01 && m_lastPresentationTimeMs < 1000.0)
            ? static_cast<float>(m_lastPresentationTimeMs * 0.001)
            : 0.016f;
        m_abToastTimer = std::max(0.0f, m_abToastTimer - dt);
    }

    if (m_camera && !sceneLoadingActive) {
        m_prevDenoiseJitterUv = m_denoiseJitterUv;
        m_prevTanHalfFovY = std::tan(glm::radians(m_camera->getFov()) * 0.5f);
        m_prevAspectRatio = m_camera->getAspect();
        m_hasPrevReblurCamera = true;
        m_camera->advanceFrame();
    }
    if (isOpenWorldActive() && !sceneLoadingActive) {
        m_prevOpenWorldSimTimeSec = m_openWorldSimTimeSec;
    }

    m_frameIndex++;
    m_totalFramesRendered++;
    m_currentFrame = (m_currentFrame + 1) % MAX_FRAMES_IN_FLIGHT;

    bool shouldLog = false;
    if (m_config.benchmark) {
        shouldLog = true;
    } else if (m_config.log_interval_sec > 0.0f) {
        auto now = std::chrono::steady_clock::now();
        double elapsedSec = std::chrono::duration<double>(now - m_lastLogTime).count();
        if (elapsedSec >= m_config.log_interval_sec) {
            shouldLog = true;
            m_lastLogTime = now;
        }
    }

    if (shouldLog) {
        double gpuRtMs = m_lastGpuRtMs;
        double secGpuMs = m_lastSecGpuMs;
        double gpuTonemapMs = m_lastTonemapMs;
        double gpuUpwaysMs = m_lastUpwaysMs;
        const uint32_t lastSlot = (m_currentFrame + MAX_FRAMES_IN_FLIGHT - 1u) % MAX_FRAMES_IN_FLIGHT;
        const bool isBandParallel = m_mgpu && m_mgpu->isMultiGpuActive() && m_slotWasBandParallel[lastSlot];
        double secTransferMs = isBandParallel ? m_mgpu->getSecondaryTransferTimeMs() : 0.0;
        double totalGpuMs = 0.0;
        if (m_mgpu && m_mgpu->isMultiGpuActive()) {
            if (isBandParallel) {
                totalGpuMs = m_config.double_buffered_shared_mem
                    ? std::max(gpuRtMs + gpuUpwaysMs + gpuTonemapMs, secGpuMs + secTransferMs)
                    : (std::max(gpuRtMs, secGpuMs + secTransferMs) + gpuTonemapMs + gpuUpwaysMs);
            } else {
                totalGpuMs = std::max(gpuRtMs, secGpuMs) + gpuTonemapMs + gpuUpwaysMs;
            }
        } else {
            totalGpuMs = gpuRtMs + gpuTonemapMs + gpuUpwaysMs;
        }
        if (m_governor && m_config.adaptive_spp && m_governor->getState().active) {
            uint32_t curSpp = m_governor->getState().currentSpp;
            uint32_t curBounces = m_governor->getState().currentBounces;
            if (m_mgpu && m_mgpu->isMultiGpuActive()) {
                Logger::info("Frame {:3d} | Dual-GPU: {:.3f} ms (GPU 0: {:.3f} ms [{} SPP], GPU 1: {:.3f} ms [{} SPP]) | Dynamic: {} SPP, {} Bounces | Target {} FPS",
                             m_totalFramesRendered, totalGpuMs, gpuRtMs, m_governor->getState().primSpp, secGpuMs, m_governor->getState().secSpp,
                             curSpp, curBounces, m_config.target_fps);
            } else {
                Logger::info("Frame {:3d} | Single GPU: {:.3f} ms (RT: {:.3f} ms, Tonemap: {:.3f} ms) | Dynamic: {} SPP, {} Bounces | Target {} FPS",
                             m_totalFramesRendered, totalGpuMs, gpuRtMs, gpuTonemapMs,
                             curSpp, curBounces, m_config.target_fps);
            }
        } else if (m_mgpu && m_mgpu->isMultiGpuActive()) {
            Logger::info("Frame {:3d} | Dual-GPU Total: {:.3f} ms (GPU 0: {:.3f} ms, GPU 1: {:.3f} ms, Tonemap: {:.3f} ms) | Target <{:.1f}ms: {}",
                         m_totalFramesRendered, totalGpuMs, gpuRtMs, secGpuMs, gpuTonemapMs,
                         m_config.target_frame_time_ms,
                         totalGpuMs < m_config.target_frame_time_ms ? "\033[32mPASS\033[0m" : "\033[33mCHECK\033[0m");
        } else {
            Logger::info("Frame {:3d} | Single GPU Total: {:.3f} ms (RT: {:.3f} ms, Tonemap: {:.3f} ms) | Target <{:.1f}ms: {}",
                         m_totalFramesRendered, totalGpuMs, gpuRtMs, gpuTonemapMs,
                         m_config.target_frame_time_ms,
                         totalGpuMs < m_config.target_frame_time_ms ? "\033[32mPASS\033[0m" : "\033[33mCHECK\033[0m");
        }
    }
}

void Engine::dumpOutputFiles() {
    if (m_telemetryReporter) {
        m_telemetryReporter->dumpOutputFiles();
    }
}

FrameStats Engine::getStats() const {
    if (m_telemetryReporter) {
        return m_telemetryReporter->getStats();
    }
    return FrameStats{};
}

std::string Engine::exportTelemetry(const std::string& customPath) {
    if (m_hwMonitor) {
        return m_hwMonitor->exportTelemetry(customPath, getStats());
    }
    return "";
}

// Builds camera matrices and deltas for the 3-stage FFX Ray Regeneration / ReBLUR v2 denoiser pipeline.
DenoiserPipeline::CameraMatrices Engine::buildDenoiserCameraMatrices(uint32_t width, uint32_t height) const {
    DenoiserPipeline::CameraMatrices cm{};
    if (!m_camera) return cm;

    cm.view = m_camera->getViewMatrix();
    cm.prevView = m_camera->getPrevViewMatrix();
    cm.viewInverse = glm::inverse(cm.view);

    glm::mat4 proj = m_camera->getProjectionMatrix();
    proj[1][1] = std::abs(proj[1][1]);
    cm.projection = proj;

    cm.nearZ = std::max(m_camera->getNear(), 0.001f);
    cm.farZ = std::max(m_camera->getFar(), cm.nearZ + 1.0f);

    cm.jitterOffsets[0] = -m_denoiseJitterUv.x * static_cast<float>(width);
    cm.jitterOffsets[1] = -m_denoiseJitterUv.y * static_cast<float>(height);

    const glm::vec3 prevPos = glm::vec3(glm::inverse(cm.prevView)[3]);
    const glm::vec3 currPos = m_camera->getPosition();
    const glm::vec3 delta = prevPos - currPos;
    cm.cameraPositionDelta[0] = delta.x;
    cm.cameraPositionDelta[1] = delta.y;
    cm.cameraPositionDelta[2] = delta.z;
    return cm;
}

float Engine::getEffectiveHdrPaperWhiteNits() const {
    const float base = (m_config.hdr_paper_white_nits > 0.0f) ? m_config.hdr_paper_white_nits : 200.0f;
    if (!m_config.headless && m_swapchain && m_swapchain->getHdrMode() == HdrDisplayMode::HDR10 && m_window) {
        const float scale = m_window->getDisplayInfo().compositorHdrLuminanceScale;
        if (scale > 0.0f) {
            return std::max(10.0f, base / scale);
        }
    }
    return base;
}

float Engine::getEffectiveHdrPeakNits() const {
    const float effPaperWhite = getEffectiveHdrPaperWhiteNits();
    const float base = (m_config.hdr_peak_nits > 0.0f) ? m_config.hdr_peak_nits : 1000.0f;
    if (!m_config.headless && m_swapchain && m_swapchain->getHdrMode() == HdrDisplayMode::HDR10 && m_window) {
        const float scale = m_window->getDisplayInfo().compositorHdrLuminanceScale;
        if (scale > 0.0f) {
            return std::max(effPaperWhite, base / scale);
        }
    }
    return std::max(effPaperWhite, base);
}

ReblurDenoiserPipeline::CameraMatrices Engine::buildReblurCameraMatrices(
    uint32_t width, uint32_t height, bool upscalerCoupled
) const {
    (void)width;
    (void)height;
    ReblurDenoiserPipeline::CameraMatrices cm{};
    if (!m_camera) return cm;

    cm.view = m_camera->getViewMatrix();
    cm.prevView = m_camera->getPrevViewMatrix();
    cm.viewInverse = glm::inverse(cm.view);
    cm.prevViewInverse = glm::inverse(cm.prevView);
    cm.currJitterUv = m_denoiseJitterUv;
    cm.prevJitterUv = m_prevDenoiseJitterUv;
    const float currTanHalfFovY = std::tan(glm::radians(m_camera->getFov()) * 0.5f);
    const float currAspect = m_camera->getAspect();
    cm.tanHalfFovY = currTanHalfFovY;
    cm.aspectRatio = currAspect;
    cm.prevTanHalfFovY = m_hasPrevReblurCamera ? m_prevTanHalfFovY : currTanHalfFovY;
    cm.prevAspectRatio = m_hasPrevReblurCamera ? m_prevAspectRatio : currAspect;
    cm.upscalerCoupled = upscalerCoupled;
    return cm;
}

void Engine::onResize(uint32_t newWidth, uint32_t newHeight, bool forceRecreate) {
    if (m_config.headless || !m_swapchain) return;
    if (newWidth == 0 || newHeight == 0) return;

    newWidth = std::max(64u, newWidth);
    newHeight = std::max(64u, newHeight);

    const bool useComposedSurface = (m_window && m_window->isComposedBorderless() &&
                                     newWidth == m_window->getWidth() &&
                                     newHeight == m_window->getHeight());
    const uint32_t expectedSwapW = useComposedSurface ? m_window->getSurfaceWidth() : newWidth;
    const uint32_t expectedSwapH = useComposedSurface ? m_window->getSurfaceHeight() : newHeight;

    if (!forceRecreate &&
        newWidth == m_config.width && newHeight == m_config.height &&
        m_swapchain->getExtent().width == expectedSwapW && m_swapchain->getExtent().height == expectedSwapH) {
        m_resetAccumulation = true;
        return;
    }

    VkDevice device = m_context->getDevice();
    VkQueue queue = m_context->getGraphicsQueue();

    if (m_mgpu) {
        m_mgpu->waitWorkerIdle();
    }
    vkDeviceWaitIdle(device);
    if (m_mgpu && m_mgpu->getSecondaryContext()) {
        vkDeviceWaitIdle(m_mgpu->getSecondaryContext()->getDevice());
    }

    if (m_presentation) {
        m_presentation->onResize(newWidth, newHeight, m_config, forceRecreate);
        syncPresentationPointers();
        m_lastHdrMetaPeakNits = -1.0f;
        m_lastHdrMetaPaperWhiteNits = -1.0f;
    }

    if (m_gui && m_swapchain) {
        m_gui->updateSwapchainFormat(
            m_swapchain->getFormat(),
            m_swapchain->getHdrMode(),
            getEffectiveHdrPaperWhiteNits(),
            m_swapchain->getImageCount()
        );
    }

    auto concurrentQueues = getConcurrentQueueFamilies();

    // 3. Recreate Accumulation & Output Images
    if (m_renderTargets) {
        m_renderTargets->resize(
            m_config.width, m_config.height, m_config.accum_format,
            m_swapchain && !m_config.headless && m_swapchain->isHdr(),
            m_swapchain ? m_swapchain->getFormat() : VK_FORMAT_UNDEFINED,
            concurrentQueues,
            m_commandBuffers[0],
            getEffectiveGbufferWidth(),
            getEffectiveGbufferHeight()
        );
    }
    syncRenderTargetPointers();

    // 5. Resize secondary GPU if active before updating merge descriptor set
    if (m_mgpu && m_mgpu->isMultiGpuActive()) {
        m_mgpu->resize(m_config.width, m_config.height);
    }

    destroyGBufferResources();
    createGBufferResources();
    // Keep SuperResolutionManager's cached Image* pointers synchronized with the
    // recreated swapchain/G-buffer targets before m_superResolution->resize() runs.
    updateUpwaysDescriptors();
    destroySplitSignalResources();
    if (m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
        m_config.capture_channels >= 44u) {
        ensureSplitSignalResources();
    }
    if (m_superResolution) {
        m_superResolution->releaseInactivePipelines(m_config);
        if (m_config.upscaler_mode != UpscalerMode::None ||
            m_config.denoiser_mode == DenoiserMode::Upways) {
            m_superResolution->resize(
                m_config.width, m_config.height, m_config.render_scale,
                m_config.upscaler_mode, m_config.denoiser_mode,
                m_config.upways_superres, m_config.accum_format,
                m_postProcess.get(), m_commandBuffers[0],
                m_config.fsr_version,
                m_config.upways_precision,
                m_config.upways_weights_path,
                m_config.upways_model
            );
        }
    }
    if (m_denoiser) {
        m_denoiser->resize(m_config.getRenderWidth(), m_config.getRenderHeight(), m_config.accum_format, m_commandBuffers[0]);
        m_denoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    }
    if (m_reblurDenoiser) {
        m_reblurDenoiser->resize(m_config.getRenderWidth(), m_config.getRenderHeight(), m_config.accum_format, m_commandBuffers[0]);
        m_reblurDenoiser->initTonemapDescriptors(m_postProcess.get(), m_outputImage);
    }
    if (m_causticsPipeline) {
        m_causticsPipeline->resize(getEffectiveGbufferWidth(), getEffectiveGbufferHeight(), [this](auto recordFn) {
            VkCommandBuffer cmd = m_commandBuffers[0];
            vkResetCommandBuffer(cmd, 0);
            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            vkBeginCommandBuffer(cmd, &bi);
            recordFn(cmd);
            vkEndCommandBuffer(cmd);
            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &csi;
            vkQueueSubmit2(m_context->getGraphicsQueue(), 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(m_context->getGraphicsQueue());
        });
    }

    if (m_rtOrchestrator) {
        m_rtOrchestrator->resize(m_config.getRenderWidth(), m_config.getRenderHeight(), m_config);
        m_currentBatchCount = m_rtOrchestrator->getCurrentBatchCount();
        m_currentBatchPixels = m_rtOrchestrator->getCurrentBatchPixels();
        m_lastBatchCount = m_config.batch_count;
        m_lastBatchPixels = m_config.batch_pixels;
    }

    updateAllImageDescriptors();
    updateMergeDescriptors();

    // 7. Adapt Camera aspect ratio
    if (m_camera) {
        float aspect = static_cast<float>(m_config.width) / static_cast<float>(m_config.height);
        m_camera->setAspect(aspect);
    }

    // 9. Invalidate accumulation
    m_frameIndex = m_config.rng_seed << 20;
    m_resetAccumulation = true;

    // 10. Prune transient startup tallies if window layout resizes during engine initialization settling phase
    if (m_totalFramesRendered <= m_config.warmup_frames + MAX_FRAMES_IN_FLIGHT + 2) {
        if (m_telemetryReporter) {
            m_telemetryReporter->getConfigTallies().clear();
        }
        m_frameTimesMs.clear();
    }
}

std::string Engine::getActiveSceneName() const {
    if (isOpenWorldActive()) {
        switch (m_activeSceneSpec.kind) {
            case SceneSourceKind::BvhStressChurn:
                return "BVH Stress (Churn 100k)";
            case SceneSourceKind::BvhStressSah:
                return "BVH Stress (SAH Torture)";
            case SceneSourceKind::UsdPayloadWorld:
                return std::string("Open World (") + std::filesystem::path(m_activeSceneSpec.resolvedPath).filename().string() + ")";
            case SceneSourceKind::CookedWorld:
                return std::string("Cooked World (") + std::filesystem::path(m_activeSceneSpec.resolvedPath).filename().string() + ")";
            case SceneSourceKind::ProceduralWorld:
            default:
                return "Open World (Procedural)";
        }
    }
    if (m_sceneManager) {
        return m_sceneManager->getActiveSceneName(m_config.scene_path);
    }
    return "Cornell Box";
}

void Engine::recordFrameTally(double frameTimeMs, double primRtMs, double secRtMs, double tonemapMs,
                              const WavefrontStageSample* wfSample) {
    if (m_telemetryReporter) {
        m_telemetryReporter->recordFrameTally(frameTimeMs, primRtMs, secRtMs, tonemapMs, wfSample);
    }
}

void Engine::printExecutionSummary() const {
    if (m_telemetryReporter) {
        m_telemetryReporter->printExecutionSummary();
    }
}

std::string Engine::generateScreenshotFilename() const {
    std::string sceneSlug;
    if (!m_config.scene_path.empty() && !SceneManager::isProceduralCornellBoxPath(m_config.scene_path)) {
        sceneSlug = std::filesystem::path(m_config.scene_path).stem().string();
    } else {
        sceneSlug = getActiveSceneName();
    }

    std::string cleanScene;
    for (char c : sceneSlug) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            cleanScene += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        } else if (c == ' ' || c == '-' || c == '_') {
            if (!cleanScene.empty() && cleanScene.back() != '_') {
                cleanScene += '_';
            }
        }
    }
    while (!cleanScene.empty() && cleanScene.back() == '_') {
        cleanScene.pop_back();
    }
    if (cleanScene.empty()) {
        cleanScene = "scene";
    }

    uint32_t activeSpp = m_config.spp;
    uint32_t activeBounces = (m_dynamicWavefrontBounces > 0) ? m_dynamicWavefrontBounces : m_config.max_bounces;
    if (m_governor && m_config.adaptive_spp && m_governor->getState().active) {
        activeSpp = m_governor->getState().currentSpp;
        activeBounces = m_governor->getState().currentBounces;
    }

    uint32_t accumSamples = m_accumulatedSamples;
    if (accumSamples == 0) {
        accumSamples = 1;
    }

    std::time_t now = std::time(nullptr);
    std::tm tmNow{};
#ifdef _WIN32
    localtime_s(&tmNow, &now);
#else
    localtime_r(&now, &tmNow);
#endif
    char timeBuf[32];
    std::strftime(timeBuf, sizeof(timeBuf), "%Y%m%d_%H%M%S", &tmNow);

    std::string filename = std::format("pw_{}_{}spp_{}bounce_{}accum_{}.png",
                                       cleanScene, activeSpp, activeBounces, accumSamples, timeBuf);
    return (std::filesystem::path("screenshots") / filename).string();
}

bool Engine::saveScreenshot(const std::string& customPath) {
    if (!m_outputImage || !m_context) {
        Logger::error("saveScreenshot failed: outputImage or VulkanContext is null");
        return false;
    }

    std::string filepath = customPath.empty() ? generateScreenshotFilename() : customPath;

    try {
        std::filesystem::path p(filepath);
        if (p.has_parent_path()) {
            std::filesystem::create_directories(p.parent_path());
        }
    } catch (const std::exception& e) {
        Logger::error("Failed to create directory for screenshot {}: {}", filepath, e.what());
    }

    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();
    VkQueue queue = m_context->getGraphicsQueue();

    vkDeviceWaitIdle(device);

    VkFormat outFmt = m_outputImage->getFormat();
    size_t bpp = (outFmt == VK_FORMAT_R16G16B16A16_SFLOAT) ? 8 : 4;
    VkDeviceSize bufferSize = static_cast<VkDeviceSize>(m_config.width) * m_config.height * bpp;
    Buffer staging(allocator, bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                   VMA_MEMORY_USAGE_AUTO_PREFER_HOST, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);

    vkResetCommandBuffer(m_commandBuffers[0], 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(m_commandBuffers[0], &beginInfo);

    m_outputImage->transitionLayout(
        m_commandBuffers[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
    );

    VkBufferImageCopy copyRegion{};
    copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copyRegion.imageSubresource.layerCount = 1;
    copyRegion.imageExtent = { m_config.width, m_config.height, 1 };

    vkCmdCopyImageToBuffer(m_commandBuffers[0], m_outputImage->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.getBuffer(), 1, &copyRegion);

    m_outputImage->transitionLayout(
        m_commandBuffers[0], VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );

    vkEndCommandBuffer(m_commandBuffers[0]);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = m_commandBuffers[0];

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);

    staging.invalidate();

    // Ensure any previously pending background screenshot has completed
    if (m_pendingScreenshotFuture.valid()) {
        m_pendingScreenshotFuture.wait();
    }

    auto st2084ToLinearNits = [](float pq) -> float {
        constexpr float m1 = 0.1593017578125f;
        constexpr float m2 = 78.84375f;
        constexpr float c1 = 0.8359375f;
        constexpr float c2 = 18.8515625f;
        constexpr float c3 = 18.6875f;
        float vp = std::pow(std::clamp(pq, 0.0f, 1.0f), 1.0f / m2);
        float num = std::max(vp - c1, 0.0f);
        float den = std::max(c2 - c3 * vp, 1e-6f);
        return std::pow(num / den, 1.0f / m1) * 10000.0f;
    };
    auto rec2020ToRec709 = [](glm::vec3 c2020) -> glm::vec3 {
        return glm::vec3(
             1.6604910f * c2020.r - 0.5876411f * c2020.g - 0.0728499f * c2020.b,
            -0.1245505f * c2020.r + 1.1328999f * c2020.g - 0.0083494f * c2020.b,
            -0.0181508f * c2020.r - 0.1005789f * c2020.g + 1.1187297f * c2020.b
        );
    };
    auto shoulderTonemap = [](float x) -> float {
        x = std::max(x, 0.0f);
        constexpr float kKnee = 0.80f;
        if (x <= kKnee) return x;
        float t = x - kKnee;
        return kKnee + (1.0f - kKnee) * (t / (t + (1.0f - kKnee)));
    };
    auto linearToSrgb = [](float u) -> float {
        u = std::clamp(u, 0.0f, 1.0f);
        return (u <= 0.0031308f) ? (12.92f * u) : (1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f);
    };

    const HdrDisplayMode hdrMode = (!m_config.headless && m_swapchain) ? m_swapchain->getHdrMode() : HdrDisplayMode::SDR;
    const float paperWhiteNits = getEffectiveHdrPaperWhiteNits();

    if (outFmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || outFmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32) {
        const uint32_t* src32 = static_cast<const uint32_t*>(staging.map());
        bool isRgb = (outFmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        bool force8bit = m_config.dump_8bit_png;
        const size_t numPixels = static_cast<size_t>(m_config.width) * m_config.height;
        if (hdrMode == HdrDisplayMode::HDR10) {
            const float invPaperWhite = 1.0f / paperWhiteNits;
            if (force8bit) {
                std::vector<uint8_t> rgba8(numPixels * 4);
                for (size_t p = 0; p < numPixels; ++p) {
                    uint32_t px = src32[p];
                    float c0 = static_cast<float>((px >> 20) & 0x3FF) / 1023.0f;
                    float c1 = static_cast<float>((px >> 10) & 0x3FF) / 1023.0f;
                    float c2 = static_cast<float>(px & 0x3FF) / 1023.0f;
                    uint32_t a2 = (px >> 30) & 0x03;
                    glm::vec3 pq2020(isRgb ? c0 : c2, c1, isRgb ? c2 : c0);
                    glm::vec3 lin2020(st2084ToLinearNits(pq2020.r), st2084ToLinearNits(pq2020.g), st2084ToLinearNits(pq2020.b));
                    glm::vec3 lin709 = glm::max(rec2020ToRec709(lin2020) * invPaperWhite, glm::vec3(0.0f));
                    rgba8[p * 4 + 0] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.r)) * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba8[p * 4 + 1] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.g)) * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba8[p * 4 + 2] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.b)) * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba8[p * 4 + 3] = static_cast<uint8_t>((a2 * 255) / 3);
                }
                staging.unmap();
                m_pendingScreenshotFuture = ImageDumper::savePNGAsync(filepath, m_config.width, m_config.height, std::move(rgba8));
            } else {
                std::vector<uint16_t> rgba16(numPixels * 4);
                for (size_t p = 0; p < numPixels; ++p) {
                    uint32_t px = src32[p];
                    float c0 = static_cast<float>((px >> 20) & 0x3FF) / 1023.0f;
                    float c1 = static_cast<float>((px >> 10) & 0x3FF) / 1023.0f;
                    float c2 = static_cast<float>(px & 0x3FF) / 1023.0f;
                    uint32_t a2 = (px >> 30) & 0x03;
                    glm::vec3 pq2020(isRgb ? c0 : c2, c1, isRgb ? c2 : c0);
                    glm::vec3 lin2020(st2084ToLinearNits(pq2020.r), st2084ToLinearNits(pq2020.g), st2084ToLinearNits(pq2020.b));
                    glm::vec3 lin709 = glm::max(rec2020ToRec709(lin2020) * invPaperWhite, glm::vec3(0.0f));
                    rgba16[p * 4 + 0] = static_cast<uint16_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.r)) * 65535.0f + 0.5f, 0.0f, 65535.0f));
                    rgba16[p * 4 + 1] = static_cast<uint16_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.g)) * 65535.0f + 0.5f, 0.0f, 65535.0f));
                    rgba16[p * 4 + 2] = static_cast<uint16_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.b)) * 65535.0f + 0.5f, 0.0f, 65535.0f));
                    rgba16[p * 4 + 3] = static_cast<uint16_t>((a2 * 65535 + 1) / 3);
                }
                staging.unmap();
                m_pendingScreenshotFuture = ImageDumper::savePNG16Async(filepath, m_config.width, m_config.height, std::move(rgba16));
            }
        } else if (force8bit) {
            std::vector<uint8_t> rgba8(numPixels * 4);
            for (size_t p = 0; p < numPixels; ++p) {
                uint32_t px = src32[p];
                uint32_t c0 = (px >> 20) & 0x3FF;
                uint32_t c1 = (px >> 10) & 0x3FF;
                uint32_t c2 = px & 0x3FF;
                uint32_t a2 = (px >> 30) & 0x03;
                uint32_t r10 = isRgb ? c0 : c2;
                uint32_t g10 = c1;
                uint32_t b10 = isRgb ? c2 : c0;
                rgba8[p * 4 + 0] = static_cast<uint8_t>((r10 * 255 + 511) / 1023);
                rgba8[p * 4 + 1] = static_cast<uint8_t>((g10 * 255 + 511) / 1023);
                rgba8[p * 4 + 2] = static_cast<uint8_t>((b10 * 255 + 511) / 1023);
                rgba8[p * 4 + 3] = static_cast<uint8_t>((a2 * 255) / 3);
            }
            staging.unmap();
            m_pendingScreenshotFuture = ImageDumper::savePNGAsync(filepath, m_config.width, m_config.height, std::move(rgba8));
        } else {
            std::vector<uint16_t> rgba16(numPixels * 4);
            for (size_t p = 0; p < numPixels; ++p) {
                uint32_t px = src32[p];
                uint32_t c0 = (px >> 20) & 0x3FF;
                uint32_t c1 = (px >> 10) & 0x3FF;
                uint32_t c2 = px & 0x3FF;
                uint32_t a2 = (px >> 30) & 0x03;
                uint32_t r10 = isRgb ? c0 : c2;
                uint32_t g10 = c1;
                uint32_t b10 = isRgb ? c2 : c0;
                rgba16[p * 4 + 0] = static_cast<uint16_t>((r10 * 65535 + 511) / 1023);
                rgba16[p * 4 + 1] = static_cast<uint16_t>((g10 * 65535 + 511) / 1023);
                rgba16[p * 4 + 2] = static_cast<uint16_t>((b10 * 65535 + 511) / 1023);
                rgba16[p * 4 + 3] = static_cast<uint16_t>((a2 * 65535 + 1) / 3);
            }
            staging.unmap();
            m_pendingScreenshotFuture = ImageDumper::savePNG16Async(filepath, m_config.width, m_config.height, std::move(rgba16));
        }
    } else if (outFmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
        const uint16_t* halfPixels = static_cast<const uint16_t*>(staging.map());
        bool force8bit = m_config.dump_8bit_png;
        const float invPaperWhite = 80.0f / paperWhiteNits;
        const size_t numPixels = static_cast<size_t>(m_config.width) * m_config.height;
        if (force8bit) {
            std::vector<uint8_t> rgba8(numPixels * 4);
            for (size_t p = 0; p < numPixels; ++p) {
                for (int c = 0; c < 3; ++c) {
                    float val = glm::detail::toFloat32(halfPixels[p * 4 + c]);
                    float srgb = linearToSrgb(shoulderTonemap(val * invPaperWhite));
                    rgba8[p * 4 + c] = static_cast<uint8_t>(std::clamp(srgb * 255.0f + 0.5f, 0.0f, 255.0f));
                }
                rgba8[p * 4 + 3] = 255;
            }
            staging.unmap();
            m_pendingScreenshotFuture = ImageDumper::savePNGAsync(filepath, m_config.width, m_config.height, std::move(rgba8));
        } else {
            std::vector<uint16_t> rgba16(numPixels * 4);
            for (size_t p = 0; p < numPixels; ++p) {
                for (int c = 0; c < 3; ++c) {
                    float val = glm::detail::toFloat32(halfPixels[p * 4 + c]);
                    float srgb = linearToSrgb(shoulderTonemap(val * invPaperWhite));
                    rgba16[p * 4 + c] = static_cast<uint16_t>(std::clamp(srgb * 65535.0f + 0.5f, 0.0f, 65535.0f));
                }
                rgba16[p * 4 + 3] = 65535;
            }
            staging.unmap();
            m_pendingScreenshotFuture = ImageDumper::savePNG16Async(filepath, m_config.width, m_config.height, std::move(rgba16));
        }
    } else {
        const uint8_t* rawPixels = static_cast<const uint8_t*>(staging.map());
        std::vector<uint8_t> rgba8(rawPixels, rawPixels + m_config.width * m_config.height * 4);
        staging.unmap();
        m_pendingScreenshotFuture = ImageDumper::savePNGAsync(filepath, m_config.width, m_config.height, std::move(rgba8));
    }

    m_lastScreenshotPath = filepath;
    m_screenshotNotificationTimer = 3.5f;
    Logger::info("Screenshot captured and saving asynchronously to: {}", filepath);
    return true;
}



void Engine::runTrainingDataCapture() {
    if (m_trainingCapture) {
        m_trainingCapture->run();
    }
}

void Engine::run() {
    if (!m_config.capture_training_data_dir.empty()) {
        runTrainingDataCapture();
        return;
    }
    Logger::info("Starting Pathways render loop...");

    // Wake GPU SMU(s) out of post-scene-load deep idle sleep and warm instruction/BVH caches
    // for bounded/benchmark runs (never block interactive viewport startup).
    if ((m_config.headless || m_config.benchmark || m_config.frame_limit >= 10) &&
        (m_config.warmup_frames == 0 || m_config.benchmark) && m_wavefrontPipeline) {
        uint32_t savedWarmup = m_config.warmup_frames;
        bool savedBenchmark = m_config.benchmark;
        bool savedCameraMotion = m_config.camera_motion;
        bool savedAnimateObjects = m_config.animate_objects;
        bool savedDemoCamera = m_config.demo_camera;
        glm::vec3 savedCamPos = m_camera ? m_camera->getPosition() : glm::vec3(0.0f);
        float savedCamYaw = m_camera ? m_camera->getYaw() : -90.0f;
        float savedCamPitch = m_camera ? m_camera->getPitch() : 0.0f;
        float savedCamFov = m_camera ? m_camera->getFov() : 45.0f;

        m_config.warmup_frames = 100000u;
        m_config.benchmark = false;
        m_config.camera_motion = false;
        m_config.animate_objects = false;
        m_config.demo_camera = false;
        m_wavefrontPipeline->setWarmupSppOverride(16u);
        if (m_mgpu) m_mgpu->setWarmupSppOverride(16u);
        auto warmupStart = std::chrono::steady_clock::now();
        for (uint32_t pair = 0; pair < 32u; ++pair) {
            if (m_window && !m_config.headless) m_window->pollEvents();
            renderFrame();
            if (m_window && !m_config.headless) m_window->pollEvents();
            renderFrame();
            auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - warmupStart).count();
            if (pair >= 3u && elapsedMs >= 550) {
                break;
            }
        }
        m_wavefrontPipeline->setWarmupSppOverride(0u);
        if (m_mgpu) m_mgpu->setWarmupSppOverride(0u);
        m_resetAccumulation = true;
        m_temporalResetRequested = true;
        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT * 2; ++i) {
            if (m_window && !m_config.headless) m_window->pollEvents();
            renderFrame();
        }
        m_config.warmup_frames = savedWarmup;
        m_config.benchmark = savedBenchmark;
        m_config.camera_motion = savedCameraMotion;
        m_config.animate_objects = savedAnimateObjects;
        m_config.demo_camera = savedDemoCamera;
        m_demoPathTime = 0.0f;
        if (m_camera) {
            m_camera->setPose(savedCamPos, savedCamYaw, savedCamPitch);
            m_camera->setFov(savedCamFov);
            m_camera->resetMoved();
            m_camera->resetPrevViewProj();
        }
        m_hasPrevReblurCamera = false;
        m_denoiseJitterUv = glm::vec2(0.0f);
        m_prevDenoiseJitterUv = glm::vec2(0.0f);
        m_cameraPathTime = 0.0f;
        m_coasterSimTime = 0.0f;
        m_coasterLastEvalTime = -999.0f;
        m_coasterLastLookYaw = 0.0f;
        m_coasterLastLookPitch = 0.0f;
        m_cameraMovedLastFrame = false;
        m_instanceMovedLastFrame = false;
        m_totalFramesRendered = 0;
        m_frameIndex = m_config.rng_seed << 20;
        m_accumulatedSamples = 0;
        m_accumulationComplete = false;
        m_resetAccumulation = true;
        if (m_causticsPipeline) m_causticsPipeline->resetHistory();
        if (m_tlasUpdatePipeline) m_tlasUpdatePipeline->resetTimingStats();
        if (m_openWorldProxyTlasUpdate) m_openWorldProxyTlasUpdate->resetTimingStats();
        if (m_openWorldDynamicTlasUpdate) m_openWorldDynamicTlasUpdate->resetTimingStats();
        if (m_spatialLightGrid) m_spatialLightGrid->resetTimingStats();
        if (m_deformBlasPipeline) m_deformBlasPipeline->resetTimingStats();
        if (m_nrcManager) m_nrcManager->resetWeights();
        if (m_mgpu) {
            m_mgpu->resetCausticsHistory();
            m_mgpu->resetNrcWeights();
        }
        m_temporalResetRequested = true;
        m_lastFrameTimeMs = 0.0;
        m_lastActiveRenderFrameTimeMs = 0.0;
        m_lastGpuRtMs = 0.0;
        m_lastSecGpuMs = 0.0;
        m_lastTonemapMs = 0.0;
        m_lastUpwaysMs = 0.0;
        m_slotWasUpwaysBandParallel.fill(false);
        m_lastFrameWasUpwaysBandParallel = false;
        if (m_mgpuCoordinator) {
            m_mgpuCoordinator->resetUpwaysBandBalance();
        }
        m_lastPresentationTimeMs = 0.0;
        m_lastWavefrontProfile = {};
        m_frameTimesMs.clear();
        m_presentationTimesMs.clear();
        if (m_presentation) m_presentation->clearPresentationTimes();
        if (m_gui) m_gui->resetHistory();
    }

    auto lastDemoSwitchTime = std::chrono::steady_clock::now();
    bool demoWasLoading = false;
    int demoSceneCursor = m_currentSceneIndex >= 0 ? m_currentSceneIndex : 0;
    int lastObservedSceneIdx = m_currentSceneIndex;

    while (!m_window->shouldClose()) {
        m_window->pollEvents();

        // Check if minimized/occluded: throttle render loop to prevent runaway GPU power draw (OPT-04)
        if (m_isMinimized || (m_window && m_window->isMinimized())) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }

        // Execute pending window resolution / fullscreen actions outside of command buffer recording
        if (m_pendingToggleFullscreen) {
            m_pendingToggleFullscreen = false;
            m_window->toggleFullscreen();
        }
        if (m_pendingResizeW > 0 && m_pendingResizeH > 0) {
            uint32_t w = m_pendingResizeW;
            uint32_t h = m_pendingResizeH;
            m_pendingResizeW = 0;
            m_pendingResizeH = 0;
            m_window->setWindowResolution(w, h);
        }

        renderFrame();

        if (m_config.demo_cycle_seconds > 0.0f && m_sceneManager && m_availableScenes.size() > 1 && !isOpenWorldActive()) {
            const auto now = std::chrono::steady_clock::now();
            if (m_currentSceneIndex >= 0 && m_currentSceneIndex != lastObservedSceneIdx) {
                lastObservedSceneIdx = m_currentSceneIndex;
                demoSceneCursor = m_currentSceneIndex;
                lastDemoSwitchTime = now;
            }
            const bool loadingNow = m_sceneManager->isSceneLoading() || m_pendingSceneChange;
            if (loadingNow) {
                demoWasLoading = true;
            } else if (demoWasLoading) {
                demoWasLoading = false;
                lastDemoSwitchTime = now;
            } else if (std::chrono::duration<float>(now - lastDemoSwitchTime).count() >= m_config.demo_cycle_seconds) {
                demoSceneCursor = (demoSceneCursor + 1) % static_cast<int>(m_availableScenes.size());
                m_pendingSceneChange = true;
                m_pendingScenePath = m_availableScenes[demoSceneCursor].filepath;
                lastDemoSwitchTime = now;
                Logger::info("Demo cycle -> Scene {}/{}: '{}' ({})",
                             demoSceneCursor + 1, m_availableScenes.size(),
                             m_availableScenes[demoSceneCursor].label,
                             m_availableScenes[demoSceneCursor].filepath);
            }
        }

        if (m_config.frame_limit > 0 && m_totalFramesRendered >= (m_config.frame_limit + m_config.warmup_frames)) {
            if (m_config.warmup_frames > 0) {
                Logger::info("Reached frame limit of {} frames ({} measured + {} warmup). Terminating loop.",
                             m_config.frame_limit + m_config.warmup_frames, m_config.frame_limit, m_config.warmup_frames);
            } else {
                Logger::info("Reached frame limit of {} frames. Terminating loop.", m_config.frame_limit);
            }
            break;
        }
    }

    dumpOutputFiles();
}

void Engine::initDemoCameraForActiveScene(const std::string& scenePath) {
    m_demoAutoPath.reset();
    m_demoPathTime = 0.0f;
    m_authoringPreset = SceneCameraPreset{};
    m_authoringPreset.sceneKey = SceneCameraPresets::canonicalSceneKey(scenePath);

    if (m_sceneData.isMineshaftCoaster || !m_config.demo_camera || !m_config.camera_path.empty()) {
        return;
    }

    const std::filesystem::path scenesDir = m_sceneManager ? m_sceneManager->getScenesDir() : std::filesystem::path("scenes");
    SceneCameraPreset preset = SceneCameraPresets::loadForScene(scenePath, scenesDir);

    glm::vec3 basePos = m_camera ? m_camera->getPosition() : m_sceneData.cameraPosition;
    glm::vec3 baseTarget = (m_sceneData.hasCamera && glm::length(m_sceneData.cameraTarget - basePos) > 0.1f)
        ? m_sceneData.cameraTarget
        : (m_camera ? (basePos + m_camera->getFront() * std::max(m_camera->getFocalDistance(), 1.5f)) : m_sceneData.centralTarget);
    float baseFov = m_camera ? m_camera->getFov() : m_sceneData.cameraFov;

    const SceneData& srcScene = m_sceneManager ? m_sceneManager->getSceneData() : m_sceneData;
    const float dwellSec = (m_config.demo_cycle_seconds > 1.0f) ? m_config.demo_cycle_seconds : 20.0f;
    const DemoMotionStyle style = m_config.demo_motion_continuous ? DemoMotionStyle::Continuous : DemoMotionStyle::HoldGlide;
    std::string resolvedMode;

    m_demoAutoPath = SceneCameraPresets::buildDemoPath(
        srcScene, preset, basePos, baseTarget, baseFov,
        dwellSec, m_config.demo_orbit_degrees, style, &resolvedMode
    );
    if (m_demoAutoPath && m_demoAutoPath->isValid()) {
        Logger::info("Demo camera ready for '{}': mode={} ({} keyframes, {:.1f}s, pacing={})",
                     m_authoringPreset.sceneKey, resolvedMode,
                     m_demoAutoPath->getKeyframeCount(), m_demoAutoPath->getDuration(),
                     m_config.demo_motion_continuous ? "continuous" : "hold-glide");
    }
}

Engine::AbModelState Engine::captureAbModelState() const noexcept {
    AbModelState st{};
    st.denoiser = m_config.denoiser_mode;
    st.upscaler = m_config.upscaler_mode;
    st.fsrVersion = m_config.fsr_version;
    st.upwaysModel = m_config.upways_model;
    st.upwaysPrecision = m_config.upways_precision;
    st.upwaysWeightsPath = m_config.upways_weights_path;
    st.upwaysSuperRes = m_config.upways_superres;
    st.renderScale = m_config.render_scale;
    return st;
}

void Engine::applyAbModelState(const AbModelState& st) {
    m_config.denoiser_mode = st.denoiser;
    m_config.upscaler_mode = st.upscaler;
    m_config.fsr_version = st.fsrVersion;
    m_config.upways_model = st.upwaysModel;
    m_config.upways_precision = st.upwaysPrecision;
    m_config.upways_weights_path = st.upwaysWeightsPath;
    m_config.upways_superres = st.upwaysSuperRes;
    m_config.render_scale = st.renderScale;
    m_config.render_width = 0u;
    m_config.render_height = 0u;
    if (st.renderScale < 0.999f) {
        m_lastAbUpscaleScale = st.renderScale;
    }
    m_resetAccumulation = true;
    if (!m_config.headless) {
        m_frameTimesMs.clear();
    }
}

void Engine::syncAbModelHistory() {
    if (m_config.render_scale < 0.999f) {
        m_lastAbUpscaleScale = m_config.render_scale;
    }
    const AbModelState now = captureAbModelState();
    if (!m_hasCurrentAbState) {
        m_currentAbState = now;
        m_hasCurrentAbState = true;
        return;
    }
    if (!now.sameReconstruction(m_currentAbState)) {
        m_prevAbState = m_currentAbState;
        m_hasPrevAbState = true;
        m_currentAbState = now;
    } else {
        m_currentAbState = now;
    }
}

std::string Engine::formatAbStateLabel(const AbModelState& st) const {
    std::string title;
    if (st.denoiser == DenoiserMode::Upways || st.upscaler == UpscalerMode::Upways) {
        const UpwaysModel resolvedModel = m_context
            ? UpwaysPipeline::selectModel(m_context->getPhysicalDevice(), st.upwaysModel, m_context->getInstance())
            : st.upwaysModel;
        const UpwaysComputePrecision prec = m_context
            ? UpwaysPipeline::selectPrecision(m_context->getPhysicalDevice(), st.upwaysPrecision, m_context->getInstance())
            : UpwaysComputePrecision::Fp16;
        switch (resolvedModel) {
            case UpwaysModel::S4cLiteV2b:
                title = "Upways S4c-Lite v2b";
                break;
            case UpwaysModel::Stage3Ssm:
                title = "Upways Stage 3 SSM";
                break;
            case UpwaysModel::V8:
                title = "Upways V8 Exp12a";
                break;
            case UpwaysModel::Student:
                title = "Upways Student";
                break;
            case UpwaysModel::Passthrough:
            default:
                title = std::string("Upways Passthrough [") + upwaysPrecisionDisplayName(prec) + "]";
                break;
        }
        if (resolvedModel != UpwaysModel::Passthrough) {
            const std::string wp = UpwaysPipeline::resolveWeightsPathForModel(resolvedModel, st.upwaysWeightsPath);
            if (!wp.empty()) {
                title += " · " + std::filesystem::path(wp).stem().string();
            }
            title += " [FP16 WMMA]";
        }
        if (st.upscaler == UpscalerMode::FSR) {
            title += " + FSR";
        } else if (st.upscaler != UpscalerMode::Upways) {
            title += " (Native Denoiser)";
        }
    } else if (st.upscaler == UpscalerMode::FSR) {
        title = (st.denoiser == DenoiserMode::Reblur)
            ? "FSR 3.1 + ReBLUR v2"
            : "FSR 3.1 Upscaler";
    } else if (st.denoiser == DenoiserMode::Reblur) {
        title = "ReBLUR v2 (Native 1.0x)";
    } else {
        title = "Off (Pure Monte Carlo)";
    }
    return title;
}

void Engine::rebuildCompareCatalog() {
    m_compareCatalog.clear();
    const bool hasFp16Wmma = m_context && m_context->hasFp16CooperativeMatrix() && m_context->supportsUpwaysWmma();
    const bool hasFp8 = m_context && m_context->hasShaderFloat8() && m_context->hasFp8CooperativeMatrix() && m_context->supportsUpwaysWmma();
    const bool hasInt8Wmma = m_context && m_context->hasInt8CooperativeMatrix() && m_context->supportsUpwaysWmma();
    const bool hasFsr3 = m_context && FfxSdkRuntime::instance().isUpscalerVersionSupported(
        m_context->getPhysicalDevice(), m_context->getDevice(), 3u
    );

    size_t discoveredCount = 0u;
    if (hasFp16Wmma) {
        const auto discovered = UpwaysPipeline::discoverAvailableModels(m_config.upways_weights_path);
        discoveredCount = discovered.size();
        for (const auto& dm : discovered) {
            CompareModelEntry e{};
            e.label = "Upways: " + dm.displayName;
            e.denoiser = DenoiserMode::Upways;
            e.upscaler = UpscalerMode::Upways;
            e.fsrVer = FsrVersion::Auto;
            e.upwaysModel = dm.model;
            e.upwaysPrecision = UpwaysPrecision::Fp16;
            e.upwaysWeightsPath = dm.weightsPath;
            e.usesScale = true;
            m_compareCatalog.push_back(std::move(e));
        }
    }
    if (discoveredCount == 0u) {
        if (hasFp8) {
            m_compareCatalog.push_back({ "Upways Passthrough (FP8)", DenoiserMode::Upways, UpscalerMode::Upways, FsrVersion::Auto, UpwaysModel::Passthrough, UpwaysPrecision::Fp8, "", true });
        }
        if (hasInt8Wmma) {
            m_compareCatalog.push_back({ "Upways Passthrough (INT8)", DenoiserMode::Upways, UpscalerMode::Upways, FsrVersion::Auto, UpwaysModel::Passthrough, UpwaysPrecision::Int8, "", true });
        }
    }
    if (hasFsr3) {
        m_compareCatalog.push_back({ "FSR 3.1 + ReBLUR", DenoiserMode::Reblur, UpscalerMode::FSR, FsrVersion::Fsr3, UpwaysModel::Auto, UpwaysPrecision::Auto, "", true });
    }
    m_compareCatalog.push_back({ "ReBLUR v2 (Native 1.0x)", DenoiserMode::Reblur, UpscalerMode::None, FsrVersion::Auto, UpwaysModel::Auto, UpwaysPrecision::Auto, "", false });
    m_compareCatalog.push_back({ "Off (Pure MC)", DenoiserMode::None, UpscalerMode::None, FsrVersion::Auto, UpwaysModel::Auto, UpwaysPrecision::Auto, "", false });
}

int Engine::findCurrentCompareCatalogIndex() const {
    if (m_compareCatalog.empty()) return -1;
    const bool isUpways = (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways);
    if (isUpways) {
        const UpwaysModel curResolvedModel = m_context
            ? UpwaysPipeline::selectModel(m_context->getPhysicalDevice(), m_config.upways_model, m_context->getInstance())
            : m_config.upways_model;
        const std::string curWeights = UpwaysPipeline::resolveWeightsPathForModel(curResolvedModel, m_config.upways_weights_path);
        const std::string curBase = curWeights.empty() ? "" : std::filesystem::path(curWeights).filename().string();
        const UpwaysComputePrecision curResolvedPrec = m_context
            ? UpwaysPipeline::selectPrecision(m_context->getPhysicalDevice(), m_config.upways_precision, m_context->getInstance())
            : UpwaysComputePrecision::Fp16;

        int fallbackModelIdx = -1;
        for (int i = 0; i < static_cast<int>(m_compareCatalog.size()); ++i) {
            const auto& p = m_compareCatalog[static_cast<size_t>(i)];
            if (p.denoiser != DenoiserMode::Upways) continue;
            if (p.upwaysModel == UpwaysModel::Passthrough && curResolvedModel == UpwaysModel::Passthrough) {
                if ((p.upwaysPrecision == UpwaysPrecision::Fp8 && curResolvedPrec == UpwaysComputePrecision::Fp8) ||
                    (p.upwaysPrecision == UpwaysPrecision::Int8 && curResolvedPrec == UpwaysComputePrecision::Int8)) {
                    return i;
                }
            } else if (p.upwaysModel == curResolvedModel) {
                const std::string pBase = p.upwaysWeightsPath.empty() ? "" : std::filesystem::path(p.upwaysWeightsPath).filename().string();
                if (!curWeights.empty() && (p.upwaysWeightsPath == curWeights || (!curBase.empty() && pBase == curBase))) {
                    return i;
                }
                if (fallbackModelIdx < 0) fallbackModelIdx = i;
            }
        }
        return fallbackModelIdx;
    }
    if (m_config.upscaler_mode == UpscalerMode::FSR) {
        for (int i = 0; i < static_cast<int>(m_compareCatalog.size()); ++i) {
            if (m_compareCatalog[static_cast<size_t>(i)].upscaler == UpscalerMode::FSR) return i;
        }
        return -1;
    }
    if (m_config.denoiser_mode == DenoiserMode::Reblur) {
        for (int i = 0; i < static_cast<int>(m_compareCatalog.size()); ++i) {
            const auto& p = m_compareCatalog[static_cast<size_t>(i)];
            if (p.upscaler == UpscalerMode::None && p.denoiser == DenoiserMode::Reblur) return i;
        }
        return -1;
    }
    for (int i = 0; i < static_cast<int>(m_compareCatalog.size()); ++i) {
        const auto& p = m_compareCatalog[static_cast<size_t>(i)];
        if (p.upscaler == UpscalerMode::None && p.denoiser == DenoiserMode::None) return i;
    }
    return -1;
}

void Engine::selectCompareCatalogIndex(int idx) {
    if (m_compareCatalog.empty()) {
        rebuildCompareCatalog();
    }
    if (idx < 0 || idx >= static_cast<int>(m_compareCatalog.size())) return;

    syncAbModelHistory();
    const float activeScale = (m_config.render_scale < 0.999f) ? m_config.render_scale : m_lastAbUpscaleScale;
    const CompareModelEntry& target = m_compareCatalog[static_cast<size_t>(idx)];
    AbModelState nextState{};
    nextState.denoiser = target.denoiser;
    nextState.upscaler = target.upscaler;
    nextState.fsrVersion = target.fsrVer;
    nextState.upwaysModel = target.upwaysModel;
    nextState.upwaysPrecision = target.upwaysPrecision;
    nextState.upwaysWeightsPath = target.upwaysWeightsPath;
    nextState.upwaysSuperRes = (target.upscaler == UpscalerMode::Upways);
    nextState.renderScale = target.usesScale ? activeScale : 1.0f;

    if (m_hasPinnedAbState && !nextState.sameReconstruction(m_pinnedAbState)) {
        m_lastUnpinnedBState = nextState;
        m_hasLastUnpinnedBState = true;
    }

    applyAbModelState(nextState);
    syncAbModelHistory();
    showAbModelToast();
}

void Engine::togglePinAbModelA() {
    const AbModelState now = captureAbModelState();
    if (m_hasPinnedAbState && m_pinnedAbState.sameReconstruction(now)) {
        m_hasPinnedAbState = false;
        m_hasLastUnpinnedBState = false;
        m_abToastTitle = "Unpinned Slot A";
        m_abToastDetail = "Flip A/B (B) now toggles between the last two models.";
        m_abToastTimer = 2.5f;
        Logger::info("Live A/B: Unpinned Slot A");
        return;
    }
    m_pinnedAbState = now;
    m_hasPinnedAbState = true;
    const std::string lbl = formatAbStateLabel(now);
    m_abToastTitle = "Pinned Slot A: " + lbl;
    m_abToastDetail = "Cycle models with [ / ] or dropdown, then tap B to blink A <-> Current.";
    m_abToastTimer = 3.0f;
    Logger::info("Live A/B: Pinned Slot A -> {}", lbl);
}

void Engine::showAbModelToast() {
    const AbModelState now = captureAbModelState();
    std::string title = formatAbStateLabel(now);
    if (m_hasPinnedAbState) {
        if (now.sameReconstruction(m_pinnedAbState)) {
            title = "[A] " + title;
        } else {
            title = "[B] " + title;
        }
    }

    const uint32_t rW = m_config.getRenderWidth();
    const uint32_t rH = m_config.getRenderHeight();
    const int scalePct = static_cast<int>(std::lround(m_config.render_scale * 100.0f));
    const int catIdx = findCurrentCompareCatalogIndex();
    m_abToastTitle = title;
    if (catIdx >= 0 && !m_compareCatalog.empty()) {
        m_abToastDetail = std::format(
            "[{}/{}]  {}x{} -> {}x{} ({}%)  |  [ / ]: Cycle  |  B: Flip A/B",
            catIdx + 1, m_compareCatalog.size(), rW, rH, m_config.width, m_config.height, scalePct
        );
    } else {
        m_abToastDetail = std::format(
            "{}x{} -> {}x{} ({}%)  |  [ / ]: Cycle  |  B: Flip A/B",
            rW, rH, m_config.width, m_config.height, scalePct
        );
    }
    m_abToastTimer = 3.0f;
    Logger::info("Live A/B Model -> {} ({}x{} -> {}x{}, {}%)", title, rW, rH, m_config.width, m_config.height, scalePct);
}

void Engine::recordLiveHrGuidePassIfNeeded(VkCommandBuffer cmd) {
    if (!m_superResolution || !m_wavefrontPipeline || !m_context) {
        return;
    }
    const bool useUpways = (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways);
    if (!useUpways) {
        if (m_liveHrGuidePass) {
            m_superResolution->setUpwaysHrGuideImages(nullptr, nullptr, nullptr);
            m_liveHrGuidePass.reset();
        }
        return;
    }
    const UpwaysModel targetModel = UpwaysPipeline::selectModel(
        m_context->getPhysicalDevice(), m_config.upways_model, m_context->getInstance()
    );
    const bool isSuperRes = (m_config.upscaler_mode != UpscalerMode::FSR) &&
                            ((m_config.getRenderWidth() < m_config.width) || (m_config.getRenderHeight() < m_config.height));
    if (targetModel != UpwaysModel::V8 || !isSuperRes) {
        m_superResolution->setUpwaysHrGuideImages(nullptr, nullptr, nullptr);
        return;
    }
    if (!m_liveHrGuidePass) {
        auto hrSpv = loadShaderSPIRV("hr_primary_guide.comp.spv");
        auto hrAlphaSpv = loadShaderSPIRV("hr_primary_guide_alpha.comp.spv");
        m_liveHrGuidePass = std::make_unique<HrPrimaryGuidePass>(
            m_context->getDevice(),
            m_context->getAllocator(),
            m_wavefrontPipeline->getSceneDescriptorSetLayout(),
            m_wavefrontPipeline->getBindlessTexDescriptorSetLayout(),
            hrSpv,
            hrAlphaSpv
        );
    }
    const uint32_t hasEnvMap = m_environmentMap ? 1u : 0u;
    const float envIntensity = m_sceneEnvironment ? m_sceneEnvironment->getEffectiveEnvIntensity() : 1.0f;
    const uint32_t hrDeltaUnroll = std::min(m_config.delta_unroll, 8u);
    m_liveHrGuidePass->record(
        cmd,
        m_wavefrontPipeline->getSceneDescriptorSet(m_currentFrame),
        m_wavefrontPipeline->getBindlessTexDescriptorSet(m_currentFrame),
        m_config.width,
        m_config.height,
        m_numMaterials,
        hasEnvMap,
        envIntensity,
        hrDeltaUnroll,
        m_sceneHasAlphaMask
    );
    VkMemoryBarrier2 bar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &bar;
    vkCmdPipelineBarrier2(cmd, &dep);
    m_superResolution->setUpwaysHrGuideImages(
        m_liveHrGuidePass->getPrimaryGuideImage(),
        m_liveHrGuidePass->getSurfaceMvImage(),
        m_liveHrGuidePass->getSkipImage()
    );
}

void Engine::cycleUpwaysModel(int delta) {
    if (m_compareCatalog.empty()) {
        rebuildCompareCatalog();
    }
    if (m_compareCatalog.empty()) {
        return;
    }

    const int curIdx = findCurrentCompareCatalogIndex();
    const int n = static_cast<int>(m_compareCatalog.size());
    const int step = (delta >= 0) ? 1 : -1;
    const int nextIdx = (curIdx < 0)
        ? ((delta >= 0) ? 0 : (n - 1))
        : ((curIdx + step + n) % n);

    selectCompareCatalogIndex(nextIdx);
}

void Engine::flipUpwaysModelAB() {
    syncAbModelHistory();
    if (m_hasPinnedAbState) {
        const AbModelState now = captureAbModelState();
        if (!now.sameReconstruction(m_pinnedAbState)) {
            m_lastUnpinnedBState = now;
            m_hasLastUnpinnedBState = true;
            AbModelState target = m_pinnedAbState;
            if (target.upscaler != UpscalerMode::None && m_config.render_scale < 0.999f) {
                target.renderScale = m_config.render_scale;
            } else if (target.upscaler != UpscalerMode::None && target.renderScale >= 0.999f) {
                target.renderScale = m_lastAbUpscaleScale;
            }
            applyAbModelState(target);
            syncAbModelHistory();
            showAbModelToast();
            return;
        }
        if (m_hasLastUnpinnedBState && !m_lastUnpinnedBState.sameReconstruction(m_pinnedAbState)) {
            AbModelState target = m_lastUnpinnedBState;
            if (target.upscaler != UpscalerMode::None && m_config.render_scale < 0.999f) {
                target.renderScale = m_config.render_scale;
            } else if (target.upscaler != UpscalerMode::None && target.renderScale >= 0.999f) {
                target.renderScale = m_lastAbUpscaleScale;
            }
            applyAbModelState(target);
            syncAbModelHistory();
            showAbModelToast();
            return;
        }
        cycleUpwaysModel(1);
        return;
    }

    if (m_hasPrevAbState && !m_prevAbState.sameReconstruction(m_currentAbState)) {
        AbModelState target = m_prevAbState;
        if (target.upscaler != UpscalerMode::None && m_config.render_scale < 0.999f) {
            target.renderScale = m_config.render_scale;
        } else if (target.upscaler != UpscalerMode::None && target.renderScale >= 0.999f) {
            target.renderScale = m_lastAbUpscaleScale;
        }
        applyAbModelState(target);
        syncAbModelHistory();
        showAbModelToast();
        return;
    }

    // First-press smart A/B default: Stage 3 SSM <-> S4c-Lite v2b (or FSR 3.1 + ReBLUR / Off Pure MC)
    const bool hasWmma = m_context && m_context->supportsUpwaysWmma();
    const bool hasFp16Wmma = m_context && m_context->hasFp16CooperativeMatrix() && m_context->supportsUpwaysWmma();
    const bool hasS3 = hasFp16Wmma && !UpwaysPipeline::resolveS3WeightsPath("").empty();
    const bool hasS4 = hasFp16Wmma && !UpwaysPipeline::resolveS4WeightsPath("").empty();
    const bool hasFsr3 = m_context && FfxSdkRuntime::instance().isUpscalerVersionSupported(
        m_context->getPhysicalDevice(), m_context->getDevice(), 3u
    );
    const float activeScale = (m_config.render_scale < 0.999f) ? m_config.render_scale : m_lastAbUpscaleScale;

    AbModelState alt{};
    if (m_config.denoiser_mode == DenoiserMode::Upways || m_config.upscaler_mode == UpscalerMode::Upways) {
        const UpwaysModel curResolvedModel = m_context
            ? UpwaysPipeline::selectModel(m_context->getPhysicalDevice(), m_config.upways_model, m_context->getInstance())
            : m_config.upways_model;
        if (curResolvedModel == UpwaysModel::Stage3Ssm && hasS4) {
            alt.denoiser = DenoiserMode::Upways;
            alt.upscaler = UpscalerMode::Upways;
            alt.upwaysModel = UpwaysModel::S4cLiteV2b;
            alt.upwaysPrecision = UpwaysPrecision::Fp16;
            alt.upwaysSuperRes = true;
            alt.renderScale = activeScale;
        } else if (curResolvedModel == UpwaysModel::S4cLiteV2b && hasS3) {
            alt.denoiser = DenoiserMode::Upways;
            alt.upscaler = UpscalerMode::Upways;
            alt.upwaysModel = UpwaysModel::Stage3Ssm;
            alt.upwaysPrecision = UpwaysPrecision::Fp16;
            alt.upwaysSuperRes = true;
            alt.renderScale = activeScale;
        } else if (hasFsr3) {
            alt.denoiser = DenoiserMode::Reblur;
            alt.upscaler = UpscalerMode::FSR;
            alt.fsrVersion = FsrVersion::Fsr3;
            alt.renderScale = activeScale;
        } else {
            alt.denoiser = DenoiserMode::None;
            alt.upscaler = UpscalerMode::None;
            alt.renderScale = 1.0f;
        }
    } else if (hasWmma) {
        alt.denoiser = DenoiserMode::Upways;
        alt.upscaler = UpscalerMode::Upways;
        alt.upwaysModel = UpwaysModel::Auto;
        alt.upwaysPrecision = UpwaysPrecision::Auto;
        alt.upwaysSuperRes = true;
        alt.renderScale = activeScale;
    } else {
        return;
    }

    applyAbModelState(alt);
    syncAbModelHistory();
    showAbModelToast();
}

} // namespace pathways
