#pragma once

#include <vulkan/vulkan.h>
#include "vulkan/Buffer.hpp"
#include "rt/DGCManager.hpp"
#include "scene/Camera.hpp"
#include "../../shaders/compute/wavefront_shared.glsl"
#include <memory>
#include <vector>
#include <array>
#include <string>
#include <functional>

namespace pathways {

class Image;

struct WavefrontSceneData {
    uint32_t numTriangles = 0;
    uint32_t numMaterials = 0;
    uint32_t numLights = 0;
    uint32_t hasEnvMap = 0;
    float envMapIntensity = 1.0f;
    uint32_t frameIndex = 0;
    uint32_t useMorton = 0;
    uint32_t accumulateHistory = 1;
    uint32_t sortMode = 0; // 0: None, 1: Archetype, 2: BDA, 3: Dual
    uint32_t numOpaqueTriangles = 0;
    uint32_t secondarySortMode = 0; // 0: None, 1: Directional DGC, 2: Spatial Index
    uint32_t cameraFlags = 0;
    bool enableNrc = false;
    uint32_t nrcBounce = 2;
    float nrcTrainRatio = 0.03f;
    glm::vec3 boundsMin = glm::vec3(-1000.0f);
    glm::vec3 boundsMax = glm::vec3(1000.0f);
    glm::vec3 sceneBoundsMin = glm::vec3(-1000.0f);
    glm::vec3 sceneBoundsMax = glm::vec3(1000.0f);
    bool envNeeEnabled = false;
    bool streamlineSecondaryShading = true;
    bool enableDistanceClamping = true;
    float maxSecondaryRayDistance = 0.0f; // 0 = automatic scene bounding diameter * 1.25
    uint32_t tileOffsetX = 0;             // Multi-GPU Checkerboard: 0 = full frame / sample parallel, 1 = primary even tiles, 2 = secondary odd tiles
    uint32_t tileOffsetY = 0;             // Multi-GPU Checkerboard tile size (16, 32, 64, 128; defaults to 64 if 0)
    uint32_t fullWidth = 0;               // Full unclipped frame resolution width
    uint32_t fullHeight = 0;              // Full unclipped frame resolution height
    uint32_t captureMlData = 0;           // ML training data capture flag (demodulated buffers)
    uint32_t gbufferFlags = 0;            // Bit 0: needNormals, Bit 1: needNdStore, Bit 2: needMvStore
    float indirectClamp = 35.0f;          // Maximum indirect / secondary bounce radiance luminance (0 = disabled)
    bool inlineShadows = false;           // Detached shadow queue evaluation (Default: false for max occupancy & 0 LDS)
    uint32_t batchCount = 0;              // Coarse batch count (0 = auto-detect, 1 = monolithic, 2, 4, 8...)
    uint32_t batchPixels = 0;             // Coarse batch ray budget in pixels (0 = auto-detect)
    uint32_t deltaUnroll = 0;             // Max delta-chain unroll depth for smooth dielectrics (default: 0 = Pure Wavefront)
    uint32_t restirMCap = 30;             // ReSTIR PT temporal reuse M-cap (spatial taps additionally capped at 8 in-shader)
    bool earlyBounceCutoff = true;        // Terminate ray passes when remaining active rays fall below threshold
    float earlyBounceCutoffThreshold = 0.005f; // Fraction of ray pool for cutoff termination (0.005 = 0.5%)
    uint32_t displayHeight = 0;           // Target display height for primary & PSR delta-unrolled ray-cone MIP bias (0 = fullHeight)
    uint32_t adaptiveMaxExtraRays = 0;    // Closed-loop R8_UNORM adaptive wavefront extra ray cap K (0 = disabled)
};

class WavefrontPipeline {
public:
    static constexpr uint32_t MAX_SCENE_TEXTURES = PATHWAYS_MAX_SCENE_TEXTURES;
    static_assert(MAX_SCENE_TEXTURES == PATHWAYS_MAX_SCENE_TEXTURES, "MAX_SCENE_TEXTURES must match shader constant");
    static constexpr uint32_t MAX_WAVEFRONT_TIMESTAMP_QUERIES = 2048;

    WavefrontPipeline(VkDevice device, VmaAllocator allocator,
                      uint32_t width, uint32_t height,
                      const std::vector<char>& classifyCode,
                      const std::vector<char>& intersectCode,
                      const std::vector<char>& shadeCode,
                      const std::vector<char>& shadowCode,
                      const std::vector<char>& shadeDiffuseCode = {},
                      const std::vector<char>& shadeDielectricCode = {},
                      const std::vector<char>& shadeComplexCode = {},
                      const std::vector<char>& shadeEmissiveCode = {},
                      bool supportsExecutionSet = false,
                      const std::vector<char>& shadeDiffuseSecCode = {},
                      const std::vector<char>& shadeComplexSecCode = {},
                      bool enableDgcPreprocess = true,
                      bool supportsSubgroupSizeControl = true,
                      uint32_t maxBatchPixels = 0,
                      VkPipelineCache pipelineCache = VK_NULL_HANDLE,
                      const std::vector<char>& shadeDielectricSecCode = {});
    ~WavefrontPipeline();

    WavefrontPipeline(const WavefrontPipeline&) = delete;
    WavefrontPipeline& operator=(const WavefrontPipeline&) = delete;

    void updateSceneDescriptors(uint32_t frameSlot,
                                VkImageView accumImageView,
                                VkBuffer cameraUBO,
                                VkBuffer triangleBuffer, VkDeviceSize triSize,
                                VkBuffer matBuffer, VkDeviceSize matSize,
                                VkBuffer lightBuffer, VkDeviceSize lightSize,
                                VkAccelerationStructureKHR tlas,
                                VkDescriptorImageInfo envMapInfo,
                                const std::vector<VkDescriptorImageInfo>& sceneTexInfos,
                                VkBuffer nrcQueryBuffer = VK_NULL_HANDLE,
                                VkBuffer nrcTrainBuffer = VK_NULL_HANDLE,
                                VkBuffer nrcCountersBuffer = VK_NULL_HANDLE,
                                VkImageView motionVectorImageView = VK_NULL_HANDLE,
                                VkImageView normalDepthImageView = VK_NULL_HANDLE,
                                VkBuffer lightTreeBuffer = VK_NULL_HANDLE,
                                VkDeviceSize lightTreeSize = 0,
                                VkImageView mlAlbedoRoughnessImageView = VK_NULL_HANDLE,
                                VkImageView mlSpecularMotionImageView = VK_NULL_HANDLE,
                                VkImageView mlDiffuseImageView = VK_NULL_HANDLE,
                                VkImageView mlSpecularImageView = VK_NULL_HANDLE,
                                VkBuffer instanceBuffer = VK_NULL_HANDLE,
                                VkDeviceSize instanceSize = 0,
                                VkImageView causticImageView = VK_NULL_HANDLE,
                                VkBuffer restirReservoirBuffer = VK_NULL_HANDLE,
                                VkBuffer materialArchetypeBuffer = VK_NULL_HANDLE,
                                VkDeviceSize matArchetypeSize = 0,
                                VkBuffer shadeMaterialBuffer = VK_NULL_HANDLE,
                                VkDeviceSize shadeMaterialSize = 0,
                                VkBuffer restirHistoryReservoirBuffer = VK_NULL_HANDLE,
                                VkBuffer x1ContextBuffer = VK_NULL_HANDLE,
                                VkBuffer giReservoirBuffer = VK_NULL_HANDLE,
                                VkBuffer giHistoryReservoirBuffer = VK_NULL_HANDLE,
                                VkImageView prevNormalDepthImageView = VK_NULL_HANDLE,
                                VkImageView mlSkipImageView = VK_NULL_HANDLE,
                                VkImageView mlSpecAlbedoImageView = VK_NULL_HANDLE,
                                VkImageView mlDirectDiffuseImageView = VK_NULL_HANDLE,
                                VkImageView mlIndirectDiffuseImageView = VK_NULL_HANDLE,
                                VkImageView mlDirectSpecularImageView = VK_NULL_HANDLE,
                                VkImageView mlIndirectSpecularImageView = VK_NULL_HANDLE,
                                VkImageView mlIrradianceImageView = VK_NULL_HANDLE,
                                VkImageView mlPrimaryGuideImageView = VK_NULL_HANDLE,
                                VkImageView mlSurfaceMvImageView = VK_NULL_HANDLE,
                                VkImageView mlDiffHitDistImageView = VK_NULL_HANDLE,
                                VkImageView mlSpecVmvImageView = VK_NULL_HANDLE,
                                VkImageView mlSkipCompactImageView = VK_NULL_HANDLE,
                                VkBuffer envImportanceBuffer = VK_NULL_HANDLE,
                                VkDeviceSize envImportanceSize = 0,
                                VkAccelerationStructureKHR proxyTlas = VK_NULL_HANDLE,
                                VkBuffer spatialLightGridBuffer = VK_NULL_HANDLE,
                                VkDeviceSize spatialLightGridSize = 0,
                                VkAccelerationStructureKHR dynamicTlas = VK_NULL_HANDLE,
                                VkBuffer spatialLightCascadeBuffer = VK_NULL_HANDLE,
                                VkDeviceSize spatialLightCascadeSize = 0,
                                VkBuffer spatialLightVisFeedbackBuffer = VK_NULL_HANDLE,
                                VkDeviceSize spatialLightVisFeedbackSize = 0);

    /// Updates a single bindless scene texture slot live using UPDATE_AFTER_BIND.
    /// When frameSlot < 0, updates both per-frame bindless sets; otherwise updates only frameSlot (0 or 1).
    void updateSceneTextureSlot(uint32_t slotIndex, const VkDescriptorImageInfo& texInfo, int32_t frameSlot = -1, uint8_t maxMip = 0u);

    /// Updates packed uint8_t maxMip (mipLevels - 1) table for bindless scene textures (binding 62).
    void setSceneTextureMaxMips(const std::vector<uint8_t>& maxMips, int32_t frameSlot = -1);

    /// Binds the closed-loop R8_UNORM adaptive ray demand image view (or VK_NULL_HANDLE to revert to 1x1 zeroed dummy).
    void setAdaptiveRayBudgetView(VkImageView adaptiveBudgetView, int32_t frameSlot = -1);

    /// Returns the total hardware bounce-0 active surface ray count summed across all sample/adaptive passes of the last recorded frame.
    [[nodiscard]] uint64_t getLastTotalBounce0ActiveRays(uint32_t frameSlot) const;

    void resize(uint32_t width, uint32_t height, uint32_t maxBatchPixels = 0);
    uint32_t getMaxCapacity() const { return m_maxCapacity; }

    void initSpecializedVariants(
        const std::vector<char>& intersectAlphaCode,
        const std::vector<char>& shadeDiffuseRestirCode,
        const std::vector<char>& shadeDiffuseSecRestirCode,
        const std::vector<char>& shadeComplexRestirCode,
        const std::vector<char>& shadeComplexSecRestirCode,
        const std::vector<char>& shadeDielectricRestirCode,
        const std::vector<char>& shadeEmissiveRestirCode,
        const std::vector<char>& restirGiReuseCode = {},
        const std::vector<char>& restirDiReuseCode = {},
        const std::vector<char>& shadeDielectricSecRestirCode = {},
        const std::vector<char>& classifyAlphaCode = {},
        const std::vector<char>& shadowAlphaCode = {});

    void initAlphaIntersectPipeline(
        const std::vector<char>& intersectAlphaCode,
        const std::vector<char>& classifyAlphaCode = {},
        const std::vector<char>& shadowAlphaCode = {});
    void initCoherenceSortPipelines(
        const std::vector<char>& prepCode,
        const std::vector<char>& histCode,
        const std::vector<char>& prefixCode,
        const std::vector<char>& scatterCode);
    void initRestirVariants(
        const std::vector<char>& shadeDiffuseRestirCode,
        const std::vector<char>& shadeDiffuseSecRestirCode,
        const std::vector<char>& shadeComplexRestirCode,
        const std::vector<char>& shadeComplexSecRestirCode,
        const std::vector<char>& shadeDielectricRestirCode,
        const std::vector<char>& shadeEmissiveRestirCode,
        const std::vector<char>& restirGiReuseCode = {},
        const std::vector<char>& restirDiReuseCode = {},
        const std::vector<char>& shadeDielectricSecRestirCode = {});

    void initNrcVariants(
        const std::vector<char>& shadeDiffuseNrcCode,
        const std::vector<char>& shadeDiffuseSecNrcCode,
        const std::vector<char>& shadeComplexNrcCode,
        const std::vector<char>& shadeComplexSecNrcCode,
        const std::vector<char>& shadeDielectricNrcCode,
        const std::vector<char>& shadeDielectricSecNrcCode,
        const std::vector<char>& shadeDiffuseSecRestirNrcCode = {},
        const std::vector<char>& shadeComplexSecRestirNrcCode = {},
        const std::vector<char>& shadeDielectricRestirNrcCode = {},
        const std::vector<char>& shadeDielectricSecRestirNrcCode = {});

    void ensureSecondaryIndexQueue();
    [[nodiscard]] bool hasSecondaryIndexQueue() const noexcept {
        return m_secondaryIndexQueue[0] != nullptr && m_secondaryIndexQueue[1] != nullptr;
    }

    bool hasAlphaIntersectPipeline() const noexcept { return m_intersectAlphaPipeline != VK_NULL_HANDLE; }
    bool hasAlphaTraversalPipelines() const noexcept {
        return m_intersectAlphaPipeline != VK_NULL_HANDLE &&
               m_classifyAlphaPipeline != VK_NULL_HANDLE &&
               m_shadowAlphaPipeline != VK_NULL_HANDLE;
    }
    bool hasCoherenceSortPipelines() const noexcept {
        return m_cohSortPrepPipeline != VK_NULL_HANDLE &&
               m_cohSortHistPipeline != VK_NULL_HANDLE &&
               m_cohSortPrefixPipeline != VK_NULL_HANDLE &&
               m_cohSortScatterPipeline != VK_NULL_HANDLE;
    }
    bool hasRestirPipelines() const noexcept { return !m_restirPrimaryMatPipelines.empty(); }
    bool hasNrcPipelines() const noexcept { return !m_nrcPrimaryMatPipelines.empty(); }

    void recordFrame(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t width, uint32_t height,
                     uint32_t spp, uint32_t maxBounces,
                     const WavefrontSceneData& sceneData);
    void setWarmupSppOverride(uint32_t spp) { m_warmupSppOverride = spp; }
    uint32_t getWarmupSppOverride() const { return m_warmupSppOverride; }

    struct BounceProfilingData {
        uint32_t bounce = 0;
        double shadeMs = 0.0;
        double shadowMs = 0.0;
        double intersectMs = 0.0;
        double gapBeforeShadeMs = 0.0;
        double gapBeforeShadowMs = 0.0;
        double gapBeforeIntersectMs = 0.0;
        double bounceTotalMs = 0.0;
        uint32_t activeCount = 0;
        uint32_t shadowCount = 0;
        uint32_t nextCount = 0;
        uint32_t diffCount = 0;
        uint32_t dielCount = 0;
        uint32_t condCount = 0;
        uint32_t compCount = 0;
        uint32_t emisCount = 0;
        uint32_t passCount = 0;
    };

    struct WavefrontProfilingData {
        bool valid = false;
        double totalMs = 0.0;
        double prologueMs = 0.0;
        double classifyMs = 0.0;
        double preShadeBarrierMs = 0.0;
        double totalBarriersMs = 0.0;
        double resolveMs = 0.0;
        double diReuseMs = 0.0;
        double diReuseShadowMs = 0.0;
        double giReuseMs = 0.0;
        double giReuseShadowMs = 0.0;
        std::vector<BounceProfilingData> bounces;
        double queueMemoryFootprintMb = 0.0;
        double estimatedVramTrafficMb = 0.0;
        uint32_t sortMode = 0;
        uint32_t secondarySortMode = 0;
        uint32_t numBatches = 1;
    };

    void printProfilingBreakdown(uint32_t frameSlot, double timestampPeriodNs, uint32_t maxBounces = 0);
    WavefrontProfilingData getProfilingData(uint32_t frameSlot, double timestampPeriodNs, uint32_t maxBounces = 0);
    double getQueueMemoryFootprintMb() const;

    VkPipelineLayout getPipelineLayout() const { return m_pipelineLayout; }
    DGCManager* getDGCManager() const { return m_dgcManager.get(); }
    bool supportsExecutionSet() const { return m_supportsExecutionSet; }

    Buffer* getRayGeomQueue(uint32_t slot) const { return m_rayGeomQueueA[slot].get(); }
    Buffer* getRayHitQueue(uint32_t slot) const { return m_rayHitQueue[slot].get(); }

    using PostClassifyCallback = std::function<void(VkCommandBuffer cmd, uint32_t frameSlot)>;
    void setPostClassifyCallback(PostClassifyCallback cb) { m_postClassifyCallback = std::move(cb); }

private:
    PostClassifyCallback m_postClassifyCallback = nullptr;
    void createDescriptorLayout();
    void allocateDescriptorSets();
    void allocateQueues(uint32_t capacity);
    void updateQueueDescriptors();
    void createPipelines(const std::vector<char>& classifyCode,
                         const std::vector<char>& intersectCode,
                         const std::vector<char>& shadeCode,
                         const std::vector<char>& shadowCode,
                         const std::vector<char>& shadeDiffuseCode,
                         const std::vector<char>& shadeDielectricCode,
                         const std::vector<char>& shadeComplexCode,
                         const std::vector<char>& shadeEmissiveCode,
                         const std::vector<char>& shadeDiffuseSecCode = {},
                         const std::vector<char>& shadeComplexSecCode = {},
                         const std::vector<char>& shadeDielectricSecCode = {});
    void rebuildMaterialExecutionSets();
    uint32_t getActiveCoherenceSortMask() const;
    void updateAdaptiveCoherence(uint32_t frameSlot, const WavefrontProfilingData& data);
    void recordCoherenceSort(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t sourceMode,
                             uint32_t queueSlot, uint32_t maxCapacity,
                             const glm::vec3& boundsMin, const glm::vec3& boundsMax,
                             uint32_t indirectSlot = UINT32_MAX);

    struct ComputePipelineSpec {
        const std::vector<char>* code = nullptr;
        const char* name = "";
        VkPipeline* outPipeline = nullptr;
        std::array<uint32_t, 5> specConstants = { 0u, 0u, 0u, 0u, 0u };
        bool useSpecConstants = false;
    };
    void buildComputePipelinesBatch(const std::vector<ComputePipelineSpec>& specs);
    void logPipelineExecutableStats(VkPipeline pipeline, const char* name) const;
    VkPipeline buildComputePipeline(const std::vector<char>& code, const char* name);
    VkShaderModule createShaderModule(const std::vector<char>& code);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;
    bool m_capturePipelineStats = false;
    PFN_vkGetPipelineExecutablePropertiesKHR m_pfnGetPipeExecProps = nullptr;
    PFN_vkGetPipelineExecutableStatisticsKHR m_pfnGetPipeExecStats = nullptr;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_maxCapacity = 0;
    uint32_t m_maxBatchPixels = 0;
    uint32_t m_sortMode = 0;
    uint32_t m_secondarySortMode = 0;
    bool m_supportsExecutionSet = false;
    bool m_enableDgcPreprocess = true;

    // Ray Work Queues & Counter SSBOs (SoA Layout) - Double-buffered per in-flight frame slot
    std::array<std::unique_ptr<Buffer>, 2> m_rayGeomQueueA;  // 16B RayGeometry
    std::array<std::unique_ptr<Buffer>, 2> m_rayGeomQueueB;  // 16B RayGeometry
    std::array<std::unique_ptr<Buffer>, 2> m_rayStateQueueA; // 16B PackedRayState
    std::array<std::unique_ptr<Buffer>, 2> m_rayStateQueueB; // 16B PackedRayState
    std::array<std::unique_ptr<Buffer>, 2> m_rayHitQueue;    // 32B PackedRayHit
    std::array<std::unique_ptr<Buffer>, 2> m_materialIndexQueue; // 4B index * 6 archetypes (Index-Based Material Queues)
    std::array<std::unique_ptr<Buffer>, 2> m_secondaryIndexQueue; // 4B index * 8 octants (Directional DGC Queues)
    std::array<std::unique_ptr<Buffer>, 2> m_shadowQueue;    // 32B PackedShadowRay
    std::array<std::unique_ptr<Buffer>, 2> m_queueCounters;
    std::array<std::unique_ptr<Buffer>, 2> m_indirectArgs;     // Pure DEVICE_LOCAL indirect dispatch commands
    std::array<std::unique_ptr<Buffer>, 2> m_indirectReadback; // Host-cached telemetry readback per frame slot
    std::array<std::unique_ptr<Buffer>, 2> m_dgcStream;
    std::array<std::unique_ptr<Buffer>, 2> m_coherenceSortMeta;
    std::array<std::unique_ptr<Buffer>, 2> m_coherenceSortKeys;
    std::array<std::unique_ptr<Buffer>, 2> m_coherenceSortedIndices;
    std::array<std::unique_ptr<Buffer>, 2> m_texMaxMipBuffers;
    std::array<uint8_t*, 2> m_texMaxMipMapped = { nullptr, nullptr };

    // Descriptors
    VkDescriptorPool m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_descSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_bindlessTexSetLayout = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descSetsEven = { VK_NULL_HANDLE, VK_NULL_HANDLE }; // Unified descriptor set per frame slot
    std::array<VkDescriptorSet, 2> m_bindlessTexSets = { VK_NULL_HANDLE, VK_NULL_HANDLE }; // Set 1 per frame slot: Unbounded UPDATE_AFTER_BIND sceneTextures[]

    // Pipelines
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_classifyPipeline = VK_NULL_HANDLE;
    VkPipeline m_intersectPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadePipeline = VK_NULL_HANDLE;
    VkPipeline m_shadowPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffusePipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeEmissivePipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseSecPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexSecPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricSecPipeline = VK_NULL_HANDLE;
    VkPipeline m_intersectAlphaPipeline = VK_NULL_HANDLE;
    VkPipeline m_classifyAlphaPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadowAlphaPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseSecRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexSecRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricSecRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeEmissiveRestirPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseSecNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexSecNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricSecNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseSecRestirNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexSecRestirNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricRestirNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricSecRestirNrcPipeline = VK_NULL_HANDLE;
    VkPipeline m_classifyFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_classifyFastCompactPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseFastProxyPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexFastProxyPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricFastProxyPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeEmissiveFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDiffuseSecFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeComplexSecFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_shadeDielectricSecFastPipeline = VK_NULL_HANDLE;
    VkPipeline m_restirDiReusePipeline = VK_NULL_HANDLE;
    VkPipeline m_restirGiReusePipeline = VK_NULL_HANDLE;
    VkPipeline m_cohSortPrepPipeline = VK_NULL_HANDLE;
    VkPipeline m_cohSortHistPipeline = VK_NULL_HANDLE;
    VkPipeline m_cohSortPrefixPipeline = VK_NULL_HANDLE;
    VkPipeline m_cohSortScatterPipeline = VK_NULL_HANDLE;

    std::vector<VkPipeline> m_primaryMatPipelines;
    std::vector<VkPipeline> m_secondaryMatPipelines;
    std::vector<VkPipeline> m_primaryFastMatPipelines;
    std::vector<VkPipeline> m_primaryFastProxyMatPipelines;
    std::vector<VkPipeline> m_secondaryFastMatPipelines;
    std::vector<VkPipeline> m_restirPrimaryMatPipelines;
    std::vector<VkPipeline> m_restirBounce1MatPipelines;
    std::vector<VkPipeline> m_nrcPrimaryMatPipelines;
    std::vector<VkPipeline> m_nrcSecondaryMatPipelines;
    std::vector<VkPipeline> m_restirPrimaryNrcMatPipelines;
    std::vector<VkPipeline> m_restirBounce1NrcMatPipelines;

    struct BatchBounceTimestamps {
        uint64_t shadeStart = 0;
        uint64_t shadeEnd = 0;
        uint64_t shadowStart = 0;
        uint64_t shadowEnd = 0;
        uint64_t intersectStart = 0;
        uint64_t intersectEnd = 0;
        uint64_t diReuseStart = 0;
        uint64_t diReuseEnd = 0;
        uint64_t diReuseShadowStart = 0;
        uint64_t diReuseShadowEnd = 0;
        uint64_t giReuseStart = 0;
        uint64_t giReuseEnd = 0;
        uint64_t giReuseShadowStart = 0;
        uint64_t giReuseShadowEnd = 0;
    };
    struct BatchTimestamps {
        uint64_t classifyStart = 0;
        uint64_t classifyEnd = 0;
        std::vector<BatchBounceTimestamps> bounces;
    };
    struct SlotTimestampRecord {
        uint64_t frameStart = 0;
        uint64_t frameEnd = 0;
        std::vector<BatchTimestamps> batches;
        std::vector<uint64_t*> destPtrs;
        void reset(uint32_t numBatches, uint32_t maxBounces) {
            frameStart = 0;
            frameEnd = 0;
            batches.clear();
            batches.resize(numBatches);
            for (auto& batch : batches) {
                batch.bounces.resize(maxBounces);
            }
            destPtrs.clear();
        }
    };

    void writeTimestamp(VkCommandBuffer cmd, uint32_t frameSlot, uint64_t* dest,
                        VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);

    std::array<VkQueryPool, 2> m_queryPools = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<SlotTimestampRecord, 2> m_timestampRecords;
    std::array<bool, 2> m_hasRecordedSlot = { false, false };
    std::array<uint32_t, 2> m_slotBounces = { 0, 0 };
    std::array<uint32_t, 2> m_slotBatches = { 1, 1 };
    std::array<uint32_t, 2> m_slotSamplePasses = { 1, 1 };
    std::array<VkImageView, 2> m_adaptiveRayBudgetViews = { VK_NULL_HANDLE, VK_NULL_HANDLE };

    std::unique_ptr<DGCManager> m_dgcManager;
    std::unique_ptr<Image> m_dummyStorageImage;
    std::unique_ptr<Image> m_dummyR32uiImage;
    std::unique_ptr<Image> m_dummyRg32uiImage;
    std::unique_ptr<Image> m_dummyRgba32uiImage;
    std::unique_ptr<Image> m_dummyR8Image;
    std::unique_ptr<Buffer> m_dummyReservoir; // 128B fallback target for ReSTIR reservoir bindings 32/36 & inactive binding 19
    bool m_dummyImageTransitioned = false;
    bool m_supportsSubgroupSizeControl = true;
    bool m_secondaryIndexQueueEnabled = false;
    uint32_t m_warmupSppOverride = 0;
    bool m_coherenceEnvOverride = false;
    uint32_t m_coherenceSortMask = 2u; // Shadow (2): avoids scrambling B0 Intersect's materialIndices locality
    uint32_t m_coherenceKeyMode = 0u;
    uint32_t m_coherenceMinRays = 65536u;

    struct AdaptiveCoherenceStage {
        enum class Phase : uint8_t { MeasureOff, MeasureOn, Steady };
        Phase phase = Phase::MeasureOff;
        bool enabled = false;
        uint32_t sampleCount = 0;
        uint32_t steadyFrames = 0;
        double offSumMs = 0.0;
        double onSumMs = 0.0;
        double offAvgMs = 0.0;
        double refMs = 0.0;
        double emaMs = 0.0;
    };
    AdaptiveCoherenceStage m_adaptShadow;
    uint64_t m_recordFrameSeq = 0;
    std::array<uint64_t, 2> m_slotFrameSeq = { 0, 0 };
    std::array<uint32_t, 2> m_slotCoherenceSortMask = { 0, 0 };
    uint64_t m_lastAdaptProcessedSeq = 0;
};

} // namespace pathways
