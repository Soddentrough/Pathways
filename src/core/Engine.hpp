#pragma once

#include "core/Config.hpp"
#include "core/ConfigTally.hpp"
#include "core/Window.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/DescriptorHeap.hpp"
#include "scene/Camera.hpp"
#include "scene/CameraPath.hpp"
#include "scene/SceneCameraPresets.hpp"
#include "scene/ProceduralScene.hpp"
#include "utils/ImageDumper.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/DGCManager.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "rt/NRCManager.hpp"
#include "rt/ReSTIRManager.hpp"
#include "rt/UpwaysPipeline.hpp"
#include "rt/HrPrimaryGuidePass.hpp"
#include "rt/FsrUpscaler.hpp"
#include "rt/Fsr3Upscaler.hpp"
#include "rt/SuperResolutionManager.hpp"
#include "rt/CausticsPipeline.hpp"
#include "rt/RayTracingOrchestrator.hpp"
#include "rt/PostProcessPipeline.hpp"
#include "rt/DenoiserPipeline.hpp"
#include "rt/ReblurDenoiserPipeline.hpp"
#include "core/InputController.hpp"
#include "core/HwMonitor.hpp"
#include "rt/TrainingCaptureManager.hpp"
#include "video/VideoBillboardManager.hpp"
#include "scene/SceneGeometryPipeline.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/SpatialLightGridPipeline.hpp"
#include "rt/GpuDeformBlasPipeline.hpp"
#include "rt/WindSimulationPipeline.hpp"
#include "rt/TetCageRuntimePipeline.hpp"
#include "core/TelemetryReporter.hpp"
#include "vulkan/RenderTargetManager.hpp"
#include "vulkan/Texture.hpp"
#include "scene/SceneRegistry.hpp"
#include "scene/SceneManager.hpp"
#include "scene/SceneEnvironment.hpp"
#include "vulkan/PresentationManager.hpp"
#include "core/QualityGovernor.hpp"
#include "vulkan/EngineDescriptorManager.hpp"
#include "mgpu/MultiGpuCoordinator.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "streaming/WorldStreamer.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/BvhStressSectorSource.hpp"
#include "streaming/UsdPayloadSectorSource.hpp"
#include "streaming/CookedBinarySectorSource.hpp"

#include <memory>
#include <vector>
#include <array>
#include <chrono>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <future>

namespace pathways {

class Engine {
public:
    Engine(const Config& config);
    ~Engine();

    void run();
    void renderFrame();
    void dumpOutputFiles();
    void printExecutionSummary() const;
    const std::vector<ConfigStatsTally>& getConfigTallies() const {
        static const std::vector<ConfigStatsTally> s_empty;
        return m_telemetryReporter ? m_telemetryReporter->getConfigTallies() : s_empty;
    }
    FrameStats getStats() const;
    std::string exportTelemetry(const std::string& customPath = "");

    void setCameraMode(bool active);
    bool isCameraMode() const;
    void setMgpuMode(MultiGpuMode mode);

    bool loadScene(const std::string& filepath);
    bool applyLoadedScene(SceneData newScene, const std::string& filepath);
    bool applyLoadedScene(PreparedScenePayload prepared, const std::string& filepath);
    void requestSceneChange(const std::string& filepath);
    void cycleScene(int step);
    bool isSceneLoading() const { return m_sceneManager ? m_sceneManager->isSceneLoading() : false; }
    const std::string& getLoadingSceneName() const {
        static const std::string s_empty;
        return m_sceneManager ? m_sceneManager->getLoadingSceneName() : s_empty;
    }
    float getSceneLoadingElapsedSec() const {
        return m_sceneManager ? m_sceneManager->getLoadingElapsedSec() : 0.0f;
    }
    const std::vector<SceneEntry>& getAvailableScenes() const {
        static const std::vector<SceneEntry> s_empty;
        return m_sceneManager ? m_sceneManager->getAvailableScenes() : m_availableScenes;
    }
    int getCurrentSceneIndex() const {
        return m_sceneManager ? m_sceneManager->getCurrentSceneIndex() : m_currentSceneIndex;
    }
    std::string getActiveSceneName() const;
    Window* getWindow() const { return m_window.get(); }
    Swapchain* getSwapchain() const { return m_swapchain; }
    PresentationManager* getPresentationManager() const { return m_presentation.get(); }
    QualityGovernor* getGovernor() const { return m_governor.get(); }
    NRCManager* getNrcManager() const { return m_nrcManager; }
    UpwaysPipeline* getUpwaysPipeline() const { return m_superResolution ? m_superResolution->getUpwaysPipeline() : nullptr; }
    FsrUpscaler* getFsrUpscaler() const { return m_superResolution ? m_superResolution->getFsrUpscaler() : nullptr; }
    Fsr3Upscaler* getFsr3Upscaler() const { return m_superResolution ? m_superResolution->getFsr3Upscaler() : nullptr; }
    SuperResolutionManager* getSuperResolution() const { return m_superResolution.get(); }
    CausticsPipeline* getCausticsPipeline() const { return m_causticsPipeline.get(); }
    PostProcessPipeline* getPostProcess() const { return m_postProcess.get(); }
    InputController* getInputController() const { return m_inputController.get(); }
    HwMonitor* getHwMonitor() const { return m_hwMonitor.get(); }
    VideoBillboardManager* getVideoBillboard() const { return m_videoBillboard.get(); }
    SceneGeometryPipeline* getGeometryPipeline() const { return m_geometryPipeline.get(); }
    GpuTlasUpdatePipeline* getTlasUpdatePipeline() const { return m_tlasUpdatePipeline.get(); }
    TelemetryReporter* getTelemetryReporter() const { return m_telemetryReporter.get(); }
    RenderTargetManager* getRenderTargets() const { return m_renderTargets.get(); }
    SceneManager* getSceneManager() const { return m_sceneManager.get(); }
    EngineDescriptorManager* getDescriptorManager() const { return m_descriptorManager.get(); }
    DeletionQueue* getDeletionQueue() const { return m_deletionQueue.get(); }
    SamplerCache* getSamplerCache() const { return m_samplerCache.get(); }
    TransferManager* getTransferManager() const { return m_transferManager.get(); }
    DescriptorHeap* getDescriptorHeap() const { return m_descriptorHeap.get(); }
    MultiGpuCoordinator* getMgpuCoordinator() const { return m_mgpuCoordinator.get(); }
    void refreshPciStatus();

    bool saveScreenshot(const std::string& customPath = "");
    std::string generateScreenshotFilename() const;
    void requestScreenshot() noexcept { m_pendingScreenshot = true; }
    void setBatchCount(uint32_t count) noexcept { m_config.batch_count = count; }
    void setBatchPixels(uint32_t pixels) noexcept { m_config.batch_pixels = pixels; }
    [[nodiscard]] bool isOpenWorldActive() const noexcept { return m_dynamicScene != nullptr && m_worldStreamer != nullptr; }
    [[nodiscard]] bool isSpatialLightGridActive() const noexcept {
        return m_spatialLightGrid != nullptr && m_useSpatialLightGrid && m_numLights > 0u;
    }
    [[nodiscard]] uint32_t getValidationErrors() const noexcept { return m_context ? m_context->getValidationErrors() : 0u; }
    Config& getMutableConfig() noexcept { return m_config; }
    const Config& getConfig() const noexcept { return m_config; }
    float getEffectiveHdrPaperWhiteNits() const;
    float getEffectiveHdrPeakNits() const;
    void requestAccumulationReset() noexcept { m_resetAccumulation = true; }

private:
    void initVulkan();
    void initScene();
    void initPipelines();
    void initSyncObjects();
    void initQueryPool();

    bool handleEvent(const SDL_Event& e);
    void updateInput();

    VkShaderModule createShaderModule(const std::vector<char>& code);
    std::vector<char> loadShaderSPIRV(const std::string& filename);
    void onResize(uint32_t newWidth, uint32_t newHeight, bool forceRecreate = false);

    bool m_resetAccumulation = false;
    bool m_cameraMovedLastFrame = false;
    bool m_instanceMovedLastFrame = false;
    bool m_pendingToggleFullscreen = false;
    uint32_t m_pendingResizeW = 0;
    uint32_t m_pendingResizeH = 0;
    float m_lastHdrMetaPeakNits = -1.0f;
    float m_lastHdrMetaPaperWhiteNits = -1.0f;

    Config m_config;
    std::unique_ptr<Window> m_window;
    std::unique_ptr<VulkanContext> m_context;
    std::unique_ptr<DeletionQueue> m_deletionQueue;
    std::unique_ptr<SamplerCache> m_samplerCache;
    std::unique_ptr<TransferManager> m_transferManager;
    std::unique_ptr<DescriptorHeap> m_descriptorHeap;
    std::unique_ptr<PresentationManager> m_presentation;
    Swapchain* m_swapchain = nullptr;
    Buffer* m_uiDumpBuffer = nullptr;
    void syncPresentationPointers();
    std::unique_ptr<Camera> m_camera;
    std::unique_ptr<CameraPath> m_cameraPath;

    // Analytical ReBLUR & FFX RR denoiser camera jitter/projection state (UV units),
    // kept in lockstep with Camera::advanceFrame()
    glm::vec2 m_denoiseJitterUv{0.0f, 0.0f};
    glm::vec2 m_prevDenoiseJitterUv{0.0f, 0.0f};
    float m_prevTanHalfFovY = 0.41421356f;
    float m_prevAspectRatio = 16.0f / 9.0f;
    bool m_hasPrevReblurCamera = false;
    DenoiserPipeline::CameraMatrices buildDenoiserCameraMatrices(uint32_t width, uint32_t height) const;
    ReblurDenoiserPipeline::CameraMatrices buildReblurCameraMatrices(uint32_t width, uint32_t height, bool upscalerCoupled) const;
    float m_cameraPathTime = 0.0f;
    std::unique_ptr<class GuiManager> m_gui;
    std::unique_ptr<class MultiGpuManager> m_mgpu;

    static constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 2;

    // GPU Buffers & Acceleration Structures (Observing pointers to resources owned by DynamicSceneRegistry)
    Buffer* m_triangleBuffer = nullptr;
    Buffer* m_materialBuffer = nullptr;
    Buffer* m_materialArchetypeBuffer = nullptr;
    Buffer* m_shadeMaterialBuffer = nullptr;
    Buffer* m_lightBuffer = nullptr;
    Buffer* m_lightTreeBuffer = nullptr;
    Buffer* m_envImportanceBuffer = nullptr;
    bool m_envNeeEnabled = false;
    std::array<std::unique_ptr<Buffer>, MAX_FRAMES_IN_FLIGHT> m_cameraUBOs;
    std::array<std::unique_ptr<Buffer>, MAX_FRAMES_IN_FLIGHT> m_centerDepthBuffers;
    float m_gpuCenterDepth = 0.0f;
    bool m_hasGpuCenterDepth = false;

    Buffer* m_instanceBuffer = nullptr;
    AccelerationStructureManager* m_asManager = nullptr;
    AccelerationStructure* m_tlas = nullptr;

    void uploadToDeviceBuffer(Buffer& dstBuffer, const void* srcData, VkDeviceSize dataSize);

    // Textures & Environment Map (Observing pointers to resources owned by DynamicSceneRegistry & SceneEnvironment)
    static constexpr uint32_t MAX_SCENE_TEXTURES = PATHWAYS_MAX_SCENE_TEXTURES;
    Texture* m_dummyWhite = nullptr;
    Texture* m_dummyNormal = nullptr;
    Texture* m_blueNoiseTexture = nullptr;
    Texture* m_environmentMap = nullptr;

    // Render Targets Subsystem
    friend class RenderTargetManager;
    std::unique_ptr<RenderTargetManager> m_renderTargets;
    Image* m_accumImage = nullptr;
    Image* m_outputImage = nullptr;
    Image* m_motionVectorImage = nullptr;
    std::array<Image*, MAX_FRAMES_IN_FLIGHT> m_frameImages = { nullptr, nullptr };

    // Descriptors & Pipelines Subsystem
    friend class EngineDescriptorManager;
    std::unique_ptr<EngineDescriptorManager> m_descriptorManager;
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    Buffer* m_secTransferBuffer = nullptr;
    void syncDescriptorPointers();

    // Ray Tracing Pipeline Subsystem (Wavefront, NRC, ReSTIR)
    friend class RayTracingOrchestrator;
    std::unique_ptr<RayTracingOrchestrator> m_rtOrchestrator;
    WavefrontPipeline* m_wavefrontPipeline = nullptr;
    NRCManager* m_nrcManager = nullptr;
    void syncRayTracingPointers();

    WavefrontPipeline::WavefrontProfilingData m_lastWavefrontProfile;
    uint32_t m_currentBatchCount = 0;
    uint32_t m_currentBatchPixels = 0;
    uint32_t getTargetBatchPixels() const;
    uint32_t getEffectiveBatchCount(uint32_t renderW, uint32_t renderH) const;
    uint32_t getEffectiveBatchPixels(uint32_t renderW, uint32_t renderH, uint32_t batchCount) const;

    // Effective (post-capability) DGC explicit-preprocess state, recorded during
    // pipeline init; telemetry must report this, never a hardcoded true.
    bool isDgcPreprocessEnabled() const { return m_dgcPreprocessEnabled; }

    // GPU-Timeline TLAS Instance Update Pipeline & Dynamic Simulation (Tier 3)
    std::unique_ptr<GpuTlasUpdatePipeline> m_tlasUpdatePipeline;
    void initTlasBuffers(const std::vector<ASInstanceInput>& asInstances);
    void initTlasUpdatePipeline();
    void recordGpuTlasUpdate(VkCommandBuffer cmd, uint32_t frameSlot, bool updateMode = true);
    void updateInstanceTransform(uint32_t index, const glm::mat4& transform);
    void markTlasDirty();
    void updateAnimatedInstances(float frameDelta);
    float m_coasterSimTime = 0.0f;
    float m_coasterLastEvalTime = -999.0f;
    float m_coasterLastLookYaw = 0.0f;
    float m_coasterLastLookPitch = 0.0f;
    bool m_coasterWasTethered = true;

    // Commands & Synchronization
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, MAX_FRAMES_IN_FLIGHT> m_commandBuffers = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkCommandBuffer, MAX_FRAMES_IN_FLIGHT> m_postCommandBuffers = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    std::array<VkSemaphore, MAX_FRAMES_IN_FLIGHT> m_rtCompleteSemaphores = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    uint32_t m_currentFrame = 0;

    // Timestamp Profiling
    static constexpr uint32_t QUERIES_PER_FRAME = 8;
    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriod = 1.0f; // ns per tick

    // Multi-GPU Transfer & Merge Resources (Coordinated by MultiGpuCoordinator)
    friend class MultiGpuCoordinator;
    std::unique_ptr<MultiGpuCoordinator> m_mgpuCoordinator;
    VkCommandPool m_asyncComputeCommandPool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, MAX_FRAMES_IN_FLIGHT> m_mergeCommandBuffers = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkSemaphore, MAX_FRAMES_IN_FLIGHT> m_mergeCompleteSemaphores = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    void syncMgpuCoordinatorPointers();
    std::vector<uint32_t> getConcurrentQueueFamilies() const;
    void updateMergeDescriptors();
    void updateAllImageDescriptors();
    void updateSceneDescriptors();
    void updateWavefrontSceneDescriptors(int32_t singleFrameSlot = -1);

    // Unified Scene & Streaming World Subsystem
    void initStreamingWorldScene(const ResolvedSceneSpec& spec);
    void ingestStaticSceneIntoDynamicRegistry(PreparedScenePayload* prebuilt = nullptr);
    void shutdownActiveScene();
    void switchToStreamingWorldScene(const ResolvedSceneSpec& spec);
    void syncOpenWorldSceneIndex();
    void syncDynamicScenePointers();
    void syncEnvironmentPointers();
    void applyOpenWorldTimeOfDay(const std::string& worldTime);
    void updateOpenWorldStreaming(uint64_t completedTimeline, uint64_t currentTimeline, float deltaTimeSec);
    void teleportOpenWorld(int action);
    std::unique_ptr<TransferManager> m_asyncTransferManager;
    std::unique_ptr<AccelerationStructureManager> m_sceneAsManager;
    std::unique_ptr<AccelerationStructureManager> m_asyncAsManager;
    std::unique_ptr<GpuTlasUpdatePipeline> m_openWorldProxyTlasUpdate;
    std::unique_ptr<GpuTlasUpdatePipeline> m_openWorldDynamicTlasUpdate;
    std::unique_ptr<SpatialLightGridPipeline> m_spatialLightGrid;
    std::unique_ptr<WindSimulationPipeline> m_windSim;
    std::unique_ptr<TetCageRuntimePipeline> m_tetCageRuntime;
    std::unique_ptr<GpuDeformBlasPipeline> m_deformBlasPipeline;
    std::vector<MeshHandle> m_openWorldDeformMeshes;
    std::vector<InstanceHandle> m_openWorldDeformInstances;
    std::unique_ptr<DynamicSceneRegistry> m_dynamicScene;
    std::shared_ptr<IWorldSectorSource> m_worldSectorSource;
    const CookedBinarySectorSource* m_cookedWorldSource = nullptr;
    std::unique_ptr<WorldStreamer> m_worldStreamer;
    ResolvedSceneSpec m_activeSceneSpec{};
    bool m_useSpatialLightGrid = false;
    LightHandle m_openWorldSunLight{};
    glm::dvec3 m_openWorldOrigin{0.0, 0.0, 0.0};
    float m_openWorldSimTimeSec = 0.0f;
    float m_prevOpenWorldSimTimeSec = 0.0f;
    bool m_resetRawAccumOnly = false;
    bool m_openWorldSetSecondaryDist = false;
    VkAccelerationStructureKHR m_openWorldLastTlasHandle = VK_NULL_HANDLE;
    VkAccelerationStructureKHR m_openWorldLastProxyTlasHandle = VK_NULL_HANDLE;
    VkAccelerationStructureKHR m_openWorldLastDynamicTlasHandle = VK_NULL_HANDLE;
    size_t m_openWorldLastTexCount = 0u;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_openWorldDescriptorsDirtySlots = { true, true };
    uint64_t m_openWorldLastSceneMutationCount = 0u;
    int m_pendingOpenWorldTeleport = 0;

    // Post-Processing Subsystem (ACES Tonemap, Fused Accum/Tonemap, Running Avg, Blend4K, Multi-GPU Merge)
    std::unique_ptr<PostProcessPipeline> m_postProcess;

    // G-Buffer & ML Observing Pointers (resources owned by RenderTargetManager)
    Image* m_normalDepthImage = nullptr;
    Image* m_prevNormalDepthImage = nullptr;
    Image* m_mlAlbedoRoughnessImage = nullptr;
    Image* m_mlSpecularMotionImage = nullptr;
    Image* m_mlDiffuseImage = nullptr;
    Image* m_mlSpecularImage = nullptr;
    Image* m_mlSkipImage = nullptr;
    Image* m_mlSpecAlbedoImage = nullptr;
    Image* m_mlIrradianceImage = nullptr;
    Image* m_mlPrimaryGuideImage = nullptr;
    Image* m_mlSurfaceMvImage = nullptr;
    Image* m_mlDiffHitDistImage = nullptr;
    Image* m_mlSpecVmvImage = nullptr;
    Image* m_mlSkipCompactImage = nullptr;
    Image* m_mlDirectDiffuseImage = nullptr;
    Image* m_mlIndirectDiffuseImage = nullptr;
    Image* m_mlDirectSpecularImage = nullptr;
    Image* m_mlIndirectSpecularImage = nullptr;
    void createGBufferResources();
    void destroyGBufferResources();
    void ensureSplitSignalResources();
    void destroySplitSignalResources();
    void syncRenderTargetPointers();
    [[nodiscard]] uint32_t getEffectiveGbufferWidth() const noexcept {
        return m_config.capture_training_data_dir.empty()
            ? m_config.getRenderWidth()
            : m_config.width;
    }
    [[nodiscard]] uint32_t getEffectiveGbufferHeight() const noexcept {
        return m_config.capture_training_data_dir.empty()
            ? m_config.getRenderHeight()
            : m_config.height;
    }

    // ML Training Data Capture Subsystem (Upways neural denoiser & continuous upscaler)
    friend class TrainingCaptureManager;
    std::unique_ptr<TrainingCaptureManager> m_trainingCapture;
    void runTrainingDataCapture();

    bool m_temporalResetRequested = true;
    bool m_dgcPreprocessEnabled = false;

    // Super-Resolution & Neural Reconstruction Subsystem (Upways & AMD FSR)
    friend class SuperResolutionManager;
    std::unique_ptr<SuperResolutionManager> m_superResolution;
    void updateUpwaysDescriptors();
    void updateFsrDescriptors();
    void updateFsr3Descriptors();

    // AMD FSR Ray Regeneration & Analytical ReBLUR Denoiser Subsystems (lazily allocated)
    std::unique_ptr<DenoiserPipeline> m_denoiser;
    std::unique_ptr<ReblurDenoiserPipeline> m_reblurDenoiser;
    void ensureNrcInitialized();
    void ensureDenoiserInitialized();
    void ensureReblurDenoiserInitialized();
    void ensureWavefrontAlphaPipeline();
    void ensureWavefrontRestirPipelines();

    // Real-Time Caustics Subsystem
    std::unique_ptr<CausticsPipeline> m_causticsPipeline;
    void initCaustics();
    void updateCausticsDescriptors();

    // ReSTIR PT Subsystem
    ReSTIRManager* m_restirManager = nullptr;
    void createReSTIRResources();
    void destroyReSTIRResources();
    [[nodiscard]] bool isRestirActive() const noexcept {
        return m_config.enable_restir;
    }

    // Scene Management Subsystem
    friend class SceneManager;
    std::unique_ptr<SceneManager> m_sceneManager;
    std::unique_ptr<SceneEnvironment> m_sceneEnvironment;
    void syncScenePointers();

    // Deferred GUI configuration actions
    bool m_pendingSceneChange = false;
    std::string m_pendingScenePath = "";
    bool m_pendingMgpuModeChange = false;
    MultiGpuMode m_newMgpuMode = MultiGpuMode::Off;
    bool m_pendingAccumFormatChange = false;
    AccumFormat m_newAccumFormat = AccumFormat::RGBA16_SFLOAT;
    bool m_pendingDoubleBufferChange = false;
    bool m_newDoubleBuffer = true;
    bool m_pendingTileSizeChange = false;
    uint32_t m_newTileSize = 64;
    bool m_pendingEnvDomeUpdate = false;
    bool m_pendingHdriReload = false;
    std::string m_pendingHdriPath = "";
    bool m_pendingHdriCustom = false;
    bool m_pendingWorldTimeChange = false;
    std::string m_pendingWorldTime = "";

    // Active configuration tracking for descriptor / resource resynchronization
    float m_lastRenderScale = 1.0f;
    UpscalerMode m_lastUpscalerMode = UpscalerMode::None;
    DenoiserMode m_lastDenoiserMode = DenoiserMode::None;
    FsrVersion m_lastFsrVersion = FsrVersion::Auto;
    UpwaysModel m_lastUpwaysModel = UpwaysModel::Auto;
    UpwaysPrecision m_lastUpwaysPrecision = UpwaysPrecision::Auto;
    std::string m_lastUpwaysWeightsPath = "";
    uint32_t m_lastTileSize = 64;
    uint32_t m_lastBatchCount = 0;
    uint32_t m_lastBatchPixels = 0;
    uint64_t m_lastMergedSharedGen = 0;

    // Available scenes and dynamic selection
    std::vector<SceneEntry> m_availableScenes;
    int m_currentSceneIndex = -1;

    // Per-scene demo trajectory & interactive authoring state
    std::unique_ptr<CameraPath> m_demoAutoPath;
    float m_demoPathTime = 0.0f;
    SceneCameraPreset m_authoringPreset;
    void initDemoCameraForActiveScene(const std::string& scenePath);

    // Scene metadata
    SceneData m_sceneData;
    uint32_t m_numTriangles = 0;
    uint64_t m_numInstancedTriangles = 0;
    uint32_t m_numInstances = 1;
    uint32_t m_numOpaqueTriangles = 0;
    uint32_t m_numMaterials = 0;
    uint32_t m_numLights = 0;
    bool m_sceneHasNonOpaque = false;
    bool m_sceneHasAlphaMask = false;
    bool m_sceneHasAlphaShadow = false;
    std::unique_ptr<SceneGeometryPipeline> m_geometryPipeline;
    void updateSceneTransparencyFlag();
    void partitionSceneGeometry();
    void clusterInstancesToMacroBlas(SceneData& scene);

    // Frame tracking & Quality Governor
    std::unique_ptr<QualityGovernor> m_governor;
    uint32_t m_dynamicWavefrontBounces = 0;
    uint32_t m_accumulatedSamples = 0;
    bool m_accumulationComplete = false;
    std::chrono::high_resolution_clock::time_point m_currentFrameStartTime;
    std::chrono::high_resolution_clock::time_point m_lastWallFrameStartTime;
    double m_lastPresentationTimeMs = 0.0;
    std::vector<double> m_presentationTimesMs;
    uint32_t m_frameIndex = 0;
    uint32_t m_totalFramesRendered = 0;
    MultiGpuMode m_lastActiveMgpuMode = MultiGpuMode::Off;
    std::vector<double> m_frameTimesMs;
    double m_lastFrameTimeMs = 0.0;
    double m_lastActiveRenderFrameTimeMs = 0.0;
    double m_lastGpuRtMs = 0.0;
    double m_lastSecGpuMs = 0.0;
    double m_lastTonemapMs = 0.0;
    double m_lastUpwaysMs = 0.0;
    double m_lastCausticsMs = 0.0;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_slotWroteCausticsQuery = {false, false};
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_slotSkippedRayTracing = {false, false};
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_slotWasBandParallel = {false, false};
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_slotWasReblurBandParallel = {false, false};
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_slotWasUpwaysBandParallel = {false, false};
    bool m_lastFrameWasUpwaysBandParallel = false;
    bool m_lastFrameWasReblurBandParallel = false;
    UpwaysBandSplit m_lastUpwaysBandSplit{};
    uint32_t m_lastUpwaysBandSlot = 0u;
    size_t m_lastUpwaysBandBytes = 0u;
    std::chrono::high_resolution_clock::time_point m_startTime;
    std::chrono::high_resolution_clock::time_point m_lastFrameTime;
    std::chrono::steady_clock::time_point m_lastLogTime;

    // Telemetry & Reporting Subsystem
    friend class TelemetryReporter;
    std::unique_ptr<TelemetryReporter> m_telemetryReporter;
    void recordFrameTally(double frameTimeMs, double primRtMs, double secRtMs, double tonemapMs,
                          const WavefrontStageSample* wfSample = nullptr);

    // Hardware Sensors & Telemetry Subsystem
    std::unique_ptr<HwMonitor> m_hwMonitor;

    // State
    bool m_isMinimized = false;
    bool m_pendingScreenshot = false;
    std::future<bool> m_pendingScreenshotFuture;
    std::string m_lastScreenshotPath = "";
    float m_screenshotNotificationTimer = 0.0f;

    struct AbModelState {
        DenoiserMode denoiser = DenoiserMode::None;
        UpscalerMode upscaler = UpscalerMode::None;
        FsrVersion fsrVersion = FsrVersion::Auto;
        UpwaysModel upwaysModel = UpwaysModel::Auto;
        UpwaysPrecision upwaysPrecision = UpwaysPrecision::Auto;
        std::string upwaysWeightsPath = "";
        bool upwaysSuperRes = false;
        float renderScale = 1.0f;

        bool sameReconstruction(const AbModelState& o) const noexcept {
            return denoiser == o.denoiser &&
                   upscaler == o.upscaler &&
                   fsrVersion == o.fsrVersion &&
                   upwaysModel == o.upwaysModel &&
                   upwaysPrecision == o.upwaysPrecision &&
                   upwaysWeightsPath == o.upwaysWeightsPath &&
                   upwaysSuperRes == o.upwaysSuperRes;
        }
    };
    struct CompareModelEntry {
        std::string label;
        DenoiserMode denoiser = DenoiserMode::None;
        UpscalerMode upscaler = UpscalerMode::None;
        FsrVersion fsrVer = FsrVersion::Auto;
        UpwaysModel upwaysModel = UpwaysModel::Auto;
        UpwaysPrecision upwaysPrecision = UpwaysPrecision::Auto;
        std::string upwaysWeightsPath;
        bool usesScale = false;
    };
    AbModelState captureAbModelState() const noexcept;
    void applyAbModelState(const AbModelState& st);
    void syncAbModelHistory();
    void showAbModelToast();
    void rebuildCompareCatalog();
    int findCurrentCompareCatalogIndex() const;
    void selectCompareCatalogIndex(int idx);
    void togglePinAbModelA();
    std::string formatAbStateLabel(const AbModelState& st) const;
    void cycleUpwaysModel(int delta);
    void flipUpwaysModelAB();
    void recordLiveHrGuidePassIfNeeded(VkCommandBuffer cmd);

    std::unique_ptr<HrPrimaryGuidePass> m_liveHrGuidePass;

    std::vector<CompareModelEntry> m_compareCatalog;
    AbModelState m_currentAbState{};
    bool m_hasCurrentAbState = false;
    AbModelState m_prevAbState{};
    bool m_hasPrevAbState = false;
    AbModelState m_pinnedAbState{};
    bool m_hasPinnedAbState = false;
    AbModelState m_lastUnpinnedBState{};
    bool m_hasLastUnpinnedBState = false;
    float m_lastAbUpscaleScale = 0.6666667f;
    std::string m_abToastTitle = "";
    std::string m_abToastDetail = "";
    float m_abToastTimer = 0.0f;

    // Input & Interaction Subsystem (Keyboard, Mouse, Gamepad)
    std::unique_ptr<InputController> m_inputController;

    // Video Billboard Subsystem
    std::unique_ptr<VideoBillboardManager> m_videoBillboard;
};

} // namespace pathways
