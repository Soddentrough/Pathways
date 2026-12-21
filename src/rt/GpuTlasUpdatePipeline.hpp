#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "vulkan/Buffer.hpp"
#include "rt/AccelerationStructure.hpp"
#include "scene/ProceduralScene.hpp"
#include "streaming/ClusterLodTypes.hpp"

#include <glm/glm.hpp>
#include <array>
#include <vector>
#include <memory>
#include <cstdint>

namespace pathways {

class DeletionQueue;

struct TlasTimingMetrics {
    uint32_t updates = 0;
    uint32_t activeInstances = 0;
    uint32_t totalInstances = 0;
    uint32_t capacity = 0;
    double tlasSizeKb = 0.0;
    double scratchSizeKb = 0.0;
    double prepMeanMs = 0.0;
    double prepP95Ms = 0.0;
    double prepP99Ms = 0.0;
    double prepMaxMs = 0.0;
    double buildMeanMs = 0.0;
    double buildP95Ms = 0.0;
    double buildP99Ms = 0.0;
    double buildMaxMs = 0.0;
    double cpuCompactMeanMs = 0.0;
    double cpuCompactP99Ms = 0.0;
    double cpuCompactMaxMs = 0.0;
    AsBuildPreference effectivePolicy = AsBuildPreference::FastTrace;
};

class GpuTlasUpdatePipeline {
public:
    static constexpr float SIMULATION_FIXED_TIMESTEP = 1.0f / 60.0f; // 60 Hz fixed tick

    GpuTlasUpdatePipeline(VkDevice device, VmaAllocator allocator, bool hasSubgroupSizeControl,
                          VkPipelineCache pipelineCache = VK_NULL_HANDLE);
    ~GpuTlasUpdatePipeline();

    GpuTlasUpdatePipeline(const GpuTlasUpdatePipeline&) = delete;
    GpuTlasUpdatePipeline& operator=(const GpuTlasUpdatePipeline&) = delete;

    void initBuffers(const std::vector<ASInstanceInput>& asInstances, AccelerationStructureManager* asManager);
    void initBuffers(uint32_t instanceCount, AccelerationStructureManager* asManager, VkDeviceAddress defaultBlasAddr);
    void initShaderInstances(Buffer* shaderInstBuf, const std::vector<InstanceGPU>& initialInstances);
    void createPipeline(const std::vector<char>& compCode);
    void updateDescriptors();

    void recordGpuTlasUpdate(VkCommandBuffer cmd, uint32_t frameSlot, AccelerationStructureManager* asManager,
                             AccelerationStructure* tlas, bool updateMode = true,
                             const GpuLodCutParams* lodCut = nullptr);
    void recordGpuTlasUpdate(VkCommandBuffer cmd, AccelerationStructureManager* asManager,
                             AccelerationStructure* tlas, bool updateMode = true) {
        recordGpuTlasUpdate(cmd, 0u, asManager, tlas, updateMode, nullptr);
    }
    void updateInstanceTransform(uint32_t index, const glm::mat4& transform, std::vector<SceneInstance>& sceneInstances);
    void updateAnimatedInstances(float frameDelta, bool animateObjects, float animSpeed,
                                const std::vector<AnimatedInstance>& animInstances,
                                std::vector<SceneInstance>& sceneInstances);

    [[nodiscard]] bool needsGpuUpdate() const noexcept { return m_needsGpuUpdate || m_shaderInstancesDirty; }
    [[nodiscard]] bool needsTlasRebuild() const noexcept { return m_needsGpuUpdate; }
    void syncFromCpuTransforms(const std::vector<InstanceGPU>& shaderInstances,
                               const std::vector<ASInstanceGPUData>& primaryInputInstances,
                               bool triggerTlasRebuild);
    void markDirty() noexcept { m_needsGpuUpdate = true; }
    void clearDirty() noexcept { m_needsGpuUpdate = false; m_shaderInstancesDirty = false; }

    // Growable capacity & dynamic instance slot lifecycle
    bool reserveCapacity(uint32_t requiredCapacity, AccelerationStructureManager* asManager,
                         DeletionQueue* deletionQueue = nullptr, uint64_t currentFrame = 0);
    bool ensureTlasMatchesCapacity(AccelerationStructureManager* asManager,
                                   std::unique_ptr<AccelerationStructure>& tlas,
                                   DeletionQueue* deletionQueue = nullptr, uint64_t currentFrame = 0);
    uint32_t addInstance(const ASInstanceInput& inst, AccelerationStructureManager* asManager = nullptr,
                         DeletionQueue* deletionQueue = nullptr, uint64_t currentFrame = 0);
    void removeInstance(uint32_t index);
    void setInstanceVisibilityMask(uint32_t index, uint32_t mask);
    void setInstanceBlasAddress(uint32_t index, VkDeviceAddress blasAddress);
    void setInstanceTransform(uint32_t index, const glm::mat4& transform);
    void setInstanceClusterLodMeta(uint32_t index, const ClusterLodCutMetadata& meta);

    // Periodic TLAS full-rebuild cadence (0 disables periodic rebuilds)
    void setTimestampPeriod(float nsPerTick);
    void collectTimestampsForSlot(uint32_t frameSlot, bool recordSample = true);
    void resetTimingStats();
    [[nodiscard]] TlasTimingMetrics getTimingMetrics(const AccelerationStructure* tlas) const;

    void setAllowTlasUpdate(bool allow) noexcept { m_allowTlasUpdate = allow; }
    [[nodiscard]] bool allowTlasUpdate() const noexcept { return m_allowTlasUpdate; }
    void setFullRebuildCadence(uint32_t cadence) noexcept { m_fullRebuildCadence = cadence; }
    [[nodiscard]] uint32_t getFullRebuildCadence() const noexcept { return m_fullRebuildCadence; }
    [[nodiscard]] uint32_t getRefitsSinceFullRebuild() const noexcept { return m_refitsSinceFullRebuild; }
    [[nodiscard]] bool requiresFullTlasRebuild() const noexcept {
        return m_tlasNeedsFullRebuild || (m_fullRebuildCadence > 0 && m_refitsSinceFullRebuild >= m_fullRebuildCadence);
    }

    [[nodiscard]] uint32_t getGpuUpdateCount() const noexcept { return m_tlasGpuUpdateCount; }
    [[nodiscard]] AsBuildPreference getEffectiveTlasPreference() const noexcept { return m_effectiveTlasPref; }
    [[nodiscard]] uint32_t getInstanceCount() const noexcept { return m_tlasInstanceCount; }
    [[nodiscard]] uint32_t getLastActiveInstanceCount() const;
    [[nodiscard]] uint32_t getInstanceCapacity() const noexcept { return m_tlasCapacity; }
    [[nodiscard]] size_t getActiveFreeSlotCount() const noexcept { return m_freeSlots.size(); }
    [[nodiscard]] uint32_t getLastUploadedInputRanges() const noexcept { return m_lastUploadedInputRanges; }
    [[nodiscard]] VkDeviceSize getLastUploadedBytes() const noexcept { return m_lastUploadedBytes; }

    [[nodiscard]] Buffer* getInstanceBuffer() const noexcept { return m_tlasInstanceBuffer.get(); }
    [[nodiscard]] Buffer* getInputInstancesBuffer() const noexcept { return m_tlasInputInstancesBuffer.get(); }
    [[nodiscard]] Buffer* getScratchBuffer() const noexcept { return m_tlasScratchBuffer.get(); }
    [[nodiscard]] Buffer* getCounterBuffer() const noexcept { return m_tlasCounterBuffer.get(); }
    [[nodiscard]] VkDeviceSize getLastCounterOffset() const noexcept {
        return VkDeviceSize(m_lastWrittenSlot % 2u) * COUNTER_SLOT_STRIDE;
    }
    [[nodiscard]] uint64_t getIndirectTlasBuildCount() const noexcept { return m_indirectTlasBuildCount; }
    void setShaderInstanceBuffer(Buffer* shaderInstBuf) noexcept {
        if (m_shaderInstanceBuffer != shaderInstBuf) {
            m_shaderInstanceBuffer = shaderInstBuf;
            m_descSetDirty = { true, true };
        }
    }
    [[nodiscard]] uint32_t getGpuAnimatedActiveCount() const noexcept { return m_gpuAnimatedActiveCount; }
    [[nodiscard]] const std::vector<InstanceGPU>& getCpuShaderInstances() const noexcept { return m_cpuShaderInstances; }
    [[nodiscard]] const std::vector<ASInstanceGPUData>& getCpuInputInstances() const noexcept { return m_cpuInputInstances; }
    [[nodiscard]] VkPipeline getPipeline() const noexcept { return m_updateTlasPipeline; }
    [[nodiscard]] VkPipelineLayout getPipelineLayout() const noexcept { return m_updateTlasPipelineLayout; }
    [[nodiscard]] VkDescriptorSet getDescriptorSet() const noexcept { return m_updateTlasDescSets[0]; }
    [[nodiscard]] VkDescriptorSet getDescriptorSet(uint32_t frameSlot) const noexcept { return m_updateTlasDescSets[frameSlot % 2u]; }

private:
    struct DirtySpan {
        uint32_t firstIndex = 0;
        uint32_t count = 0;
    };

    static constexpr VkDeviceSize COUNTER_SLOT_STRIDE = 256;

    static std::vector<DirtySpan> buildCoalescedDirtySpans(const std::vector<uint8_t>& dirtyFlags,
                                                           uint32_t activeCount,
                                                           bool allDirty);
    void destroyPipelineResources();
    void ensureCounterBuffers();
    void collectActiveCountFromSlot(uint32_t slot);
    [[nodiscard]] uint32_t peekActiveInstanceCount() const;
    void updateDescriptorSlot(uint32_t slot);
    void allocateTlasStorageBuffers(uint32_t capacity, AccelerationStructureManager* asManager,
                                    DeletionQueue* deletionQueue, uint64_t currentFrame);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    bool m_hasSubgroupSizeControl = false;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    // GPU-Timeline TLAS Instance & Scratch Buffers (Tier 3 + C1 Wave32 Compaction)
    std::unique_ptr<Buffer> m_tlasInstanceBuffer;
    std::unique_ptr<Buffer> m_tlasInputInstancesBuffer;
    std::unique_ptr<Buffer> m_lodMetaBuffer;
    std::unique_ptr<Buffer> m_tlasScratchBuffer;
    std::unique_ptr<Buffer> m_tlasCounterBuffer;
    std::array<std::unique_ptr<Buffer>, 2> m_stagingShaderInstances;
    std::array<std::unique_ptr<Buffer>, 2> m_stagingInputInstances;
    std::array<std::unique_ptr<Buffer>, 2> m_stagingLodMeta;
    std::array<std::unique_ptr<Buffer>, 2> m_activeCountReadback;
    std::vector<InstanceGPU> m_cpuShaderInstances;
    std::vector<ASInstanceGPUData> m_cpuInputInstances;
    std::vector<ClusterLodCutMetadata> m_cpuLodMeta;
    std::vector<uint8_t> m_dirtyInputSlots;
    std::vector<uint8_t> m_dirtyLodMetaSlots;
    std::vector<uint8_t> m_dirtyShaderSlots;
    std::vector<uint32_t> m_freeSlots;
    std::vector<uint8_t> m_slotIsFree;
    Buffer* m_shaderInstanceBuffer = nullptr;
    uint32_t m_tlasInstanceCount = 0;
    uint32_t m_lastActiveInstanceCount = 0;
    std::array<bool, 2> m_slotActiveCountPending = { false, false };
    uint32_t m_lastWrittenSlot = 0u;
    uint32_t m_tlasCapacity = 0;
    uint32_t m_gpuLodCutActiveCount = 0;
    uint32_t m_gpuAnimatedActiveCount = 0;
    uint32_t m_gpuStochasticAlphaActiveCount = 0;
    bool m_needsGpuUpdate = false;
    bool m_shaderInstancesDirty = false;
    bool m_allInputInstancesDirty = true;
    bool m_allLodMetaDirty = true;
    bool m_allShaderInstancesDirty = true;
    bool m_tlasNeedsFullRebuild = false;
    bool m_wasAnimatingLastFrame = false;
    bool m_lastLodCutWasEnabled = false;
    bool m_lastUsedCompactedBuild = false;
    bool m_allowTlasUpdate = true;
    glm::vec3 m_lastLodCamPos{0.0f};
    float m_lastLodErrorThresholdPx = 1.0f;
    float m_lastLodProjScale = 1.0f;
    glm::vec3 m_lastLodCamFwd{0.0f, 0.0f, 1.0f};
    float m_lastLodFrustumCullCos = -2.0f;
    float m_lastLodSimTimeSec = -1.0f;
    float m_lastLodPrevSimTimeSec = -1.0f;
    uint32_t m_tlasGpuUpdateCount = 0;
    uint64_t m_indirectTlasBuildCount = 0;
    uint32_t m_fullRebuildCadence = 60;
    uint32_t m_refitsSinceFullRebuild = 0;
    uint32_t m_lastUploadedInputRanges = 0;
    VkDeviceSize m_lastUploadedBytes = 0;

    // Pipeline & Descriptors (double-buffered per frame-in-flight slot so capacity growth never updates an in-flight set)
    VkDescriptorSetLayout m_updateTlasDescLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_updateTlasDescPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_updateTlasDescSets = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<bool, 2> m_descSetDirty = { true, true };
    VkPipelineLayout m_updateTlasPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_updateTlasPipeline = VK_NULL_HANDLE;

    // Decoupled Simulation & Animation Timing (Fix-Your-Timestep)
    float m_simAccumulator = 0.0f;
    float m_simTime = 0.0f;

    // GPU/CPU TLAS timing instrumentation
    float m_timestampPeriod = 0.0f;
    VkQueryPool m_tsQueryPool = VK_NULL_HANDLE;
    std::array<bool, 2> m_slotHasTimestamps = { false, false };
    std::array<double, 2> m_slotCpuCompactMs = { 0.0, 0.0 };
    std::vector<double> m_prepSamplesMs;
    std::vector<double> m_buildSamplesMs;
    std::vector<double> m_cpuCompactSamplesMs;
    AsBuildPreference m_effectiveTlasPref = AsBuildPreference::FastTrace;
    AsBuildPreference m_tlasCreatedPref = AsBuildPreference::Auto;
};

} // namespace pathways
