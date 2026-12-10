#pragma once

#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/Camera.hpp"
#include "core/Config.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "rt/FsrUpscaler.hpp"
#include "rt/ReSTIRManager.hpp"
#include "rt/NRCManager.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/CausticsPipeline.hpp"
#include "rt/UpwaysPipeline.hpp"
#include "rt/ReblurDenoiserPipeline.hpp"
#include "vulkan/Texture.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include <memory>
#include <vector>
#include <array>
#include <string>
#include <future>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace pathways {

inline constexpr uint32_t REBLUR_DEFAULT_BAND_HALO_LR = 16u;

struct GpuDeviceNode {
    uint32_t deviceIndex = 0;
    std::string deviceName;
    std::unique_ptr<VulkanContext> context;
    static constexpr uint32_t NUM_IN_FLIGHT = 2;
    std::array<std::unique_ptr<Image>, NUM_IN_FLIGHT> accumTargets;


    // Commands & Sync (Double-buffered)
    VkCommandPool commandPool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, NUM_IN_FLIGHT> commandBuffers = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkFence, NUM_IN_FLIGHT> renderFences = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkQueryPool, NUM_IN_FLIGHT> queryPools = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    float timestampPeriod = 1.0f;
    double lastFrameTimeMs = 0.0;
    double lastTransferTimeMs = 0.0;

    // Cross-GPU Hardware Synchronization (VK_KHR_external_semaphore_fd & Timeline Semaphores)
    std::array<VkSemaphore, NUM_IN_FLIGHT> secSemaphores = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkSemaphore, NUM_IN_FLIGHT> primImportedSemaphores = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkSemaphore secTimelineSemaphore = VK_NULL_HANDLE;
    VkSemaphore primImportedTimelineSemaphore = VK_NULL_HANDLE;
    std::array<int, NUM_IN_FLIGHT> exportedFd = { -1, -1 };
    std::array<bool, NUM_IN_FLIGHT> slotFdReady = { false, false };
    std::array<bool, NUM_IN_FLIGHT> slotHasExecuted = { false, false };

    // Secondary scene buffers
    std::unique_ptr<Buffer> triangleBuffer;
    std::unique_ptr<Buffer> materialBuffer;
    std::unique_ptr<Buffer> materialArchetypeBuffer;
    std::unique_ptr<Buffer> shadeMaterialBuffer;
    std::unique_ptr<Buffer> lightBuffer;
    std::unique_ptr<Buffer> lightTreeBuffer;
    std::unique_ptr<Buffer> envImportanceBuffer;
    bool envNeeEnabled = false;
    EnvImportanceTable envImportanceTable{};
    bool envIsExplicitOrDome = false;
    std::string cachedEnvKey;
    std::array<std::unique_ptr<Buffer>, NUM_IN_FLIGHT> cameraUBOs;

    // Secondary Hardware Acceleration Structures (VK_KHR_ray_query)
    std::unique_ptr<Buffer> positionBuffer;
    std::unique_ptr<Buffer> instanceBuffer;
    std::unique_ptr<AccelerationStructureManager> asManager;
    std::unique_ptr<AccelerationStructure> blas;
    std::vector<std::unique_ptr<AccelerationStructure>> blases;
    std::unique_ptr<AccelerationStructure> tlas;

    // Secondary Textures & Environment Map (Set 0 binding 7 & Set 1 bindless binding 0)
    static constexpr uint32_t MAX_SCENE_TEXTURES = 4095;
    std::unique_ptr<SamplerCache> samplerCache;
    std::unique_ptr<TransferManager> transferManager;
    std::unique_ptr<Texture> dummyWhite;
    std::unique_ptr<Texture> dummyNormal;
    std::unique_ptr<Texture> environmentMap;
    std::vector<std::unique_ptr<Texture>> sceneTextures;
    std::unique_ptr<Texture> blueNoiseTexture;

    // Secondary hardware ray tracing pipeline & descriptors (VK_KHR_ray_query Wavefront)
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    std::unique_ptr<WavefrontPipeline> wavefrontPipeline;

    // G-Buffer Resources (used by ray tracer, ReSTIR temporal validation, and FSR / Upways)
    std::unique_ptr<Image> normalDepthImage;
    std::unique_ptr<Image> prevNormalDepthImage;

    // Screen-Space Motion Vectors (used by ray tracer and denoisers / future FSR)
    std::unique_ptr<Image> motionVectorImage;
    std::unique_ptr<Image> causticImage;

    // Lazy Demodulated ML & Denoiser Guide Images (allocated only when FFX RR / Upways / training capture is active)
    std::unique_ptr<Image> mlDiffuseImage;
    std::unique_ptr<Image> mlSpecularImage;
    std::unique_ptr<Image> mlAlbedoRoughnessImage;
    std::unique_ptr<Image> mlSpecularMotionImage;
    std::unique_ptr<Image> mlSkipImage;
    std::unique_ptr<Image> mlSpecAlbedoImage;
    std::unique_ptr<Image> mlIrradianceImage;
    std::unique_ptr<Image> mlPrimaryGuideImage;
    std::unique_ptr<Image> mlSurfaceMvImage;
    std::unique_ptr<Image> mlDiffHitDistImage;
    std::unique_ptr<Image> mlSpecVmvImage;
    std::unique_ptr<Image> mlSkipCompactImage;

    // Secondary GPU Upways Pipeline & Fused Band-Parallel Pack Binding Cache
    std::unique_ptr<UpwaysPipeline> upwaysPipeline;
    VkImageView upwaysBoundIrrView = VK_NULL_HANDLE;
    VkImageView upwaysBoundPrimView = VK_NULL_HANDLE;
    VkImageView upwaysBoundSurfaceMvView = VK_NULL_HANDLE;
    VkImageView upwaysBoundDiffHitDistView = VK_NULL_HANDLE;
    VkImageView upwaysBoundSpecVmvView = VK_NULL_HANDLE;
    VkImageView upwaysBoundSkipCompactView = VK_NULL_HANDLE;
    std::array<VkBuffer, NUM_IN_FLIGHT> upwaysBoundPackBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDeviceSize upwaysBoundPackSize = 0;

    void resetUpwaysBindingCache() {
        upwaysBoundIrrView = VK_NULL_HANDLE;
        upwaysBoundPrimView = VK_NULL_HANDLE;
        upwaysBoundSurfaceMvView = VK_NULL_HANDLE;
        upwaysBoundDiffHitDistView = VK_NULL_HANDLE;
        upwaysBoundSpecVmvView = VK_NULL_HANDLE;
        upwaysBoundSkipCompactView = VK_NULL_HANDLE;
        upwaysBoundPackBuf.fill(VK_NULL_HANDLE);
        upwaysBoundPackSize = 0;
    }

    // Secondary GPU ReBLUR v2 Denoiser Pipeline & Fused Band-Parallel Pack Binding Cache
    std::unique_ptr<ReblurDenoiserPipeline> reblurDenoiser;
    std::array<VkBuffer, NUM_IN_FLIGHT> reblurBoundPackBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDeviceSize reblurBoundPackSize = 0;

    void resetReblurBindingCache() {
        reblurBoundPackBuf.fill(VK_NULL_HANDLE);
        reblurBoundPackSize = 0;
    }

    // Secondary GPU Dynamic Scene & Caustics Subsystems
    std::unique_ptr<GpuTlasUpdatePipeline> tlasUpdatePipeline;
    std::unique_ptr<CausticsPipeline> causticsPipeline;
    std::array<std::unique_ptr<Buffer>, NUM_IN_FLIGHT> lightStaging;
    std::array<std::unique_ptr<Buffer>, NUM_IN_FLIGHT> lightTreeStaging;
    std::array<std::unique_ptr<Buffer>, NUM_IN_FLIGHT> videoStagingBuffers;

    // Frame-local state read by Wavefront post-classify caustics callback on worker thread
    float currentCameraFov = 45.0f;
    uint32_t currentFrameIndex = 0u;
    bool currentCameraMoved = false;
    uint32_t currentFullScreenWidth = 0u;
    uint32_t currentCbTileSize = 0u;
    uint32_t currentNumLights = 0u;

    // Secondary GPU FSR 3.1 Upscaler (Sample Parallel / Approach 2)
    std::unique_ptr<Fsr3Upscaler> upscaler;
    glm::vec2 prevUpscalerJitter{ 0.0f, 0.0f };
    bool hasPrevUpscalerJitter = false;

    // Secondary GPU ReSTIR Spatiotemporal Resampling Manager
    std::unique_ptr<ReSTIRManager> restirManager;

    // Secondary GPU Neural Radiance Cache Manager
    std::unique_ptr<NRCManager> nrcManager;

    ~GpuDeviceNode();
};

class MultiGpuManager {
public:
    static constexpr uint32_t MAX_SCENE_TEXTURES = 4095;
    MultiGpuManager(const Config& config, VulkanContext* primaryContext, const SceneData& scene);
    ~MultiGpuManager();

    bool isMultiGpuActive() const { return m_active && m_mode != MultiGpuMode::Off; }
    bool isSecondaryInitialized() const { return m_active && !m_devices.empty(); }
    bool ensureSecondaryInitialized(const Config& config, const SceneData& scene);
    uint32_t getDeviceCount() const { return m_hwDeviceCount; }
    MultiGpuMode getMode() const { return m_mode; }
    void setMode(MultiGpuMode mode) { m_mode = mode; m_config.mgpu_mode = mode; }
    void setFormat(AccumFormat format) { m_config.accum_format = format; }
    void setConfig(const Config& config);
    void collectSecondaryTimestamps(uint32_t bufferSlot);
    void setWarmupSppOverride(uint32_t spp);
    void resetNrcWeights();
    void resetCausticsHistory();
    double getSecondaryGpuTimeMs() const;
    double getSecondaryTransferTimeMs() const;
    const std::string& getSecondaryDeviceName() const;
    VulkanContext* getSecondaryContext() const { return m_devices.empty() ? nullptr : m_devices[0]->context.get(); }
    AccelerationStructureManager* getSecondaryAsManager() const { return m_devices.empty() ? nullptr : m_devices[0]->asManager.get(); }
    void resize(uint32_t width, uint32_t height);
    bool loadScene(const SceneData& scene, const std::string& scenePath = "");
    void updateEnvDomeHeader(const EnvImportanceHeader& hdr);
    void reloadEnvironmentMap(const SceneData& scene, const Config& config);

    // Thread-safe dynamic scene synchronization from primary GPU before secondary launch
    void syncDynamicInstances(const std::vector<InstanceGPU>& shaderInstances,
                              const std::vector<ASInstanceGPUData>& primaryInputInstances,
                              bool triggerTlasRebuild,
                              bool updateMode = true);
    void syncDynamicLights(const std::vector<LightGPU>& lights,
                           const std::vector<LightTreeNodeGPU>& lightTree);
    void stageVideoFrame(const uint8_t* rgbaPixels, size_t byteSize);

    // Launch secondary GPU raytracing asynchronously via persistent dedicated worker thread
    void launchSecondaryWork(const CameraUniform& cameraUniform,
                             uint32_t bufferSlot,
                             uint32_t tileOffsetX, uint32_t tileOffsetY,
                             uint32_t tileWidth, uint32_t tileHeight,
                             uint32_t numTriangles,
                             uint32_t numMaterials, uint32_t numLights,
                             uint32_t hasEnvMap = 0,
                             float envMapIntensity = 1.0f,
                             uint32_t accumulateHistory = 1,
                             float fractionalSpp = 0.0f,
                             void* dstHostPtr = nullptr,
                             size_t transferBytes = 0,
                             uint32_t totalCompositeSpp = 0,
                             uint32_t numOpaqueTriangles = 0,
                             bool enableUpscaler = false,
                             uint32_t renderW = 0,
                             uint32_t renderH = 0,
                             uint32_t displayW = 0,
                             uint32_t displayH = 0,
                             glm::vec2 jitter = glm::vec2(0.0f),
                             bool resetUpscaler = false,
                             bool cameraMoved = false,
                             uint32_t frameIndex = 0,
                             bool enableSharpening = false,
                             float sharpness = 0.0f,
                             uint32_t totalSamples = 1u,
                             uint32_t sortMode = 0,
                             bool isUpwaysBandParallel = false,
                             UpwaysBandSplit upwaysBand = {},
                             bool upwaysResetHistory = false,
                             float upwaysExposureScale = 1.0f,
                             bool isReblurBandParallel = false,
                             const ReblurDenoiserPipeline::CameraMatrices& reblurCameraMatrices = {},
                             UpwaysCameraMotion upwaysCameraMotion = {});

    // Wait for secondary GPU completion and copy data to destination host buffer
    void syncAndTransfer(uint32_t slot = 0, void* dstHostPtr = nullptr, size_t byteSize = 0);

    // Wait for secondary GPU worker thread to become completely idle
    void waitWorkerIdle();

    // Wait for secondary GPU to finish execution of a specific slot (discarding old in-flight work)
    void waitSecondarySlot(uint32_t slot);

    enum class InterGpuTransferMode {
        P2P_Direct_BAR,       // Linux DMA-BUF direct PCIe P2P
        ZeroCopy_HostMemory   // VK_EXT_external_memory_host
    };

    InterGpuTransferMode getTransferMode() const { return m_transferMode; }
    const char* getTransferModeString() const {
        switch (m_transferMode) {
            case InterGpuTransferMode::P2P_Direct_BAR: return "P2P Direct BAR (DMA-BUF)";
            case InterGpuTransferMode::ZeroCopy_HostMemory: return "Zero-Copy Host Memory (external_memory_host)";
        }
        return "Unknown";
    }
    bool isP2PDirectBarActive() const { return m_active && (m_transferMode == InterGpuTransferMode::P2P_Direct_BAR); }
    bool isZeroCopyActive() const { return m_active && (m_transferMode == InterGpuTransferMode::ZeroCopy_HostMemory); }
    bool isInterGpuActive() const { return m_active && (m_transferMode == InterGpuTransferMode::P2P_Direct_BAR || m_transferMode == InterGpuTransferMode::ZeroCopy_HostMemory); }
    bool isCrossGpuSyncActive() const { return m_active && m_useCrossGpuSync; }
    VkSemaphore getImportedSemaphore(uint32_t slot = 0) const {
        if (!m_useCrossGpuSync || m_devices.empty()) return VK_NULL_HANDLE;
        return m_devices[0]->primImportedSemaphores[slot % GpuDeviceNode::NUM_IN_FLIGHT];
    }
    VkSemaphore getPrimaryImportedTimelineSemaphore() const {
        if (!m_useCrossGpuSync || m_devices.empty()) return VK_NULL_HANDLE;
        return m_devices[0]->primImportedTimelineSemaphore;
    }
    VkSemaphore getSecondaryTimelineSemaphore() const {
        if (!m_useCrossGpuSync || m_devices.empty()) return VK_NULL_HANDLE;
        return m_devices[0]->secTimelineSemaphore;
    }
    uint64_t getCurrentTimelineValue() const { return m_currentTimelineValue.load(); }
    static constexpr uint32_t NUM_SHARED_BUFFERS = 2;
    VkBuffer getPrimarySharedBuffer(uint32_t slot = 0) const {
        uint32_t idx = slot % NUM_SHARED_BUFFERS;
        if (m_transferMode == InterGpuTransferMode::P2P_Direct_BAR) {
            return (m_p2pBufferPrimary[idx] != VK_NULL_HANDLE) ? m_p2pBufferPrimary[idx] : m_p2pBufferPrimary[0];
        }
        return (m_sharedBufferPrimary[idx] != VK_NULL_HANDLE) ? m_sharedBufferPrimary[idx] : m_sharedBufferPrimary[0];
    }
    VkBuffer getSecondarySharedBuffer(uint32_t slot = 0) const {
        uint32_t idx = slot % NUM_SHARED_BUFFERS;
        if (m_transferMode == InterGpuTransferMode::P2P_Direct_BAR) {
            return (m_p2pBufferSecondary[idx] != VK_NULL_HANDLE) ? m_p2pBufferSecondary[idx] : m_p2pBufferSecondary[0];
        }
        return (m_sharedBufferSecondary[idx] != VK_NULL_HANDLE) ? m_sharedBufferSecondary[idx] : m_sharedBufferSecondary[0];
    }
    void* getSharedHostPointer(uint32_t slot = 0) const {
        uint32_t idx = slot % NUM_SHARED_BUFFERS;
        return m_sharedHostPtr[idx] ? m_sharedHostPtr[idx] : m_sharedHostPtr[0];
    }
    size_t getSharedBufferSize() const { return m_sharedBufferSize; }
    uint64_t getSharedBufferGeneration() const noexcept { return m_sharedBufferGeneration; }

private:
    struct SecondaryWorkPacket {
        CameraUniform cameraUniform{};
        uint32_t bufferSlot = 0;
        uint32_t tileOffsetX = 0;
        uint32_t tileOffsetY = 0;
        uint32_t tileWidth = 0;
        uint32_t tileHeight = 0;
        uint32_t numTriangles = 0;
        uint32_t numMaterials = 0;
        uint32_t numLights = 0;
        uint32_t hasEnvMap = 0;
        float envMapIntensity = 1.0f;
        uint32_t accumulateHistory = 1;
        float fractionalSpp = 0.0f;
        void* dstHostPtr = nullptr;
        size_t transferBytes = 0;
        uint32_t totalCompositeSpp = 0;
        uint32_t numOpaqueTriangles = 0;
        bool enableUpscaler = false;
        uint32_t renderWidth = 0;
        uint32_t renderHeight = 0;
        uint32_t displayWidth = 0;
        uint32_t displayHeight = 0;
        bool resetUpscalerHistory = false;
        bool cameraMoved = false;
        uint32_t frameIndex = 0;
        float jitterX = 0.0f;
        float jitterY = 0.0f;
        bool enableSharpening = false;
        float sharpness = 0.0f;
        uint32_t totalSamples = 1u;
        uint32_t sortMode = 0;
        bool isUpwaysBandParallel = false;
        bool isReblurBandParallel = false;
        bool isBandParallel = false;
        UpwaysBandSplit upwaysBand{};
        bool upwaysResetHistory = false;
        float upwaysExposureScale = 1.0f;
        ReblurDenoiserPipeline::CameraMatrices reblurCameraMatrices{};
        UpwaysCameraMotion upwaysCameraMotion{};
        uint64_t timelineValue = 0;
        bool valid = false;
    };

    void workerLoop();
    void executeSecondaryWork(const SecondaryWorkPacket& packet);

    void initSecondaryDevice(const Config& config, const SceneData& scene);
    void updateSecondaryWavefrontDescriptors(GpuDeviceNode* secNode);
    void ensureSecondaryMlGuides(GpuDeviceNode* secNode);
    void ensureSecondaryCaustics(GpuDeviceNode* secNode);
    void ensureSecondaryNrc(GpuDeviceNode* secNode);
    bool needSecondaryMlGuides() const;

    bool initSharedP2PBuffer(VkDeviceSize bufferSize);
    void destroySharedP2PBuffer();
    void initSharedHostBuffer(VkDeviceSize bufferSize);
    void destroySharedHostBuffer();
    VkDeviceSize calculateSharedBufferSize(uint32_t width, uint32_t height) const;
    std::vector<char> loadShaderSPIRV(const std::string& filename);
    VkShaderModule createShaderModule(VkDevice device, const std::vector<char>& code);

    VulkanContext* m_primaryContext = nullptr;
    uint32_t m_hwDeviceCount = 1;
    std::string m_secondaryDeviceName;
    std::vector<std::unique_ptr<GpuDeviceNode>> m_devices;
    MultiGpuMode m_mode = MultiGpuMode::Off;
    bool m_active = false;
    Config m_config;

    // Persistent dedicated worker thread for secondary GPU queue management
    std::thread m_workerThread;
    std::mutex m_workMutex;
    std::condition_variable m_workCv;
    std::condition_variable m_submitCv;
    bool m_stopWorker = false;
    SecondaryWorkPacket m_pendingWork;
    uint32_t m_waitingSlot = 0;
    bool m_workSubmitted = false;
    std::array<bool, 2> m_slotSubmitted = { false, false };
    bool m_workerBusy = false;

    InterGpuTransferMode m_transferMode = InterGpuTransferMode::ZeroCopy_HostMemory;

    // Direct P2P Device-Local BAR Buffers (Double-buffered via Linux DMA-BUF)
    std::array<VkDeviceMemory, NUM_SHARED_BUFFERS> m_p2pMemSecondary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkBuffer, NUM_SHARED_BUFFERS> m_p2pBufferSecondary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceMemory, NUM_SHARED_BUFFERS> m_p2pMemPrimary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkBuffer, NUM_SHARED_BUFFERS> m_p2pBufferPrimary = { VK_NULL_HANDLE, VK_NULL_HANDLE };

    // Zero-copy host allocation imported into both GPUs via VK_EXT_external_memory_host (Double-buffered fallback)
    std::array<void*, NUM_SHARED_BUFFERS> m_sharedHostPtr = { nullptr, nullptr };
    size_t m_sharedBufferSize = 0;
    uint64_t m_sharedBufferGeneration = 0;
    std::array<VkDeviceMemory, NUM_SHARED_BUFFERS> m_sharedMemPrimary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkBuffer, NUM_SHARED_BUFFERS> m_sharedBufferPrimary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceMemory, NUM_SHARED_BUFFERS> m_sharedMemSecondary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkBuffer, NUM_SHARED_BUFFERS> m_sharedBufferSecondary = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    bool m_useZeroCopyHost = false;
    bool m_useCrossGpuSync = false;
    std::atomic<uint64_t> m_currentTimelineValue{ 0 };
    glm::vec3 m_boundsMin = glm::vec3(-1000.0f);
    glm::vec3 m_boundsMax = glm::vec3(1000.0f);
    glm::vec3 m_focalBoundsMin = glm::vec3(-1000.0f);
    glm::vec3 m_focalBoundsMax = glm::vec3(1000.0f);
    bool m_hasDielectrics = false;
    glm::vec3 m_dielectricBoundsMin = glm::vec3(-1000.0f);
    glm::vec3 m_dielectricBoundsMax = glm::vec3(1000.0f);

    std::mutex m_sceneSyncMutex;
    bool m_pendingInstanceSync = false;
    bool m_pendingTlasRebuild = false;
    bool m_pendingTlasUpdateMode = true;
    std::vector<InstanceGPU> m_stagedShaderInstances;
    std::vector<ASInstanceGPUData> m_stagedInputInstances;
    bool m_pendingLightSync = false;
    std::vector<LightGPU> m_stagedLights;
    std::vector<LightTreeNodeGPU> m_stagedLightTree;
    bool m_pendingVideoFrame = false;
    std::vector<uint8_t> m_stagedVideoPixels;
};

} // namespace pathways
