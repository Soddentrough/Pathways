#pragma once

#include <vulkan/vulkan.h>
#include "vulkan/Buffer.hpp"
#include "rt/GpuBlasSlabPool.hpp"
#include <chrono>
#include <vector>
#include <deque>
#include <memory>
#include <string>
#include <glm/glm.hpp>

namespace pathways {

class DeletionQueue;

enum class BLASBuildPolicy : uint8_t {
    StaticCompacted = 0,
    DynamicUpdatable = 1
};

enum class AsBuildPreference : uint8_t {
    FastTrace = 0,
    FastBuild = 1,
    Auto = 2
};

inline const char* asBuildPreferenceName(AsBuildPreference pref) noexcept {
    switch (pref) {
        case AsBuildPreference::FastBuild:
            return "fast-build (LBVH)";
        case AsBuildPreference::Auto:
            return "auto (scale-aware)";
        case AsBuildPreference::FastTrace:
        default:
            return "fast-trace (H-PLOC)";
    }
}

inline AsBuildPreference parseAsBuildPreference(const std::string& val) noexcept {
    if (val == "auto") {
        return AsBuildPreference::Auto;
    }
    if (val == "fast-build" || val == "fast_build" || val == "lbvh") {
        return AsBuildPreference::FastBuild;
    }
    return AsBuildPreference::FastTrace;
}

struct BvhAsyncBlasMetrics {
    uint64_t batchesCompleted = 0;
    uint32_t trianglesBuilt = 0;
    double uncompactedBlasKb = 0.0;
    double compactedBlasKb = 0.0;
    double peakScratchKb = 0.0;
    double gpuBuildMeanMs = 0.0;
    double gpuBuildP95Ms = 0.0;
    double gpuBuildP99Ms = 0.0;
    double gpuBuildMaxMs = 0.0;
    double gpuCompactMeanMs = 0.0;
    double gpuCompactP95Ms = 0.0;
    double gpuCompactP99Ms = 0.0;
    double gpuCompactMaxMs = 0.0;
};

struct ASGeometryInput {
    VkDeviceAddress vertexBufferAddress = 0;
    VkDeviceAddress indexBufferAddress = 0;
    uint32_t vertexCount = 0;
    uint32_t triangleCount = 0;
    VkDeviceSize vertexStride = sizeof(glm::vec4) * 2; // pos + normal
    VkIndexType indexType = VK_INDEX_TYPE_UINT32;
    bool isOpaque = true;
};

struct ASInstanceInput {
    VkDeviceAddress blasAddress = 0;
    glm::mat4 transform = glm::mat4(1.0f);
    uint32_t customIndex = 0;
    uint32_t mask = 0xFF;
    uint32_t hitGroupId = 0;
    VkGeometryInstanceFlagsKHR flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
};

// 96-byte GPU input struct matching compute shader update_tlas_instances.comp
struct ASInstanceGPUData {
    glm::mat4 transform = glm::mat4(1.0f); // 64 bytes (column-major transform)
    uint32_t customIndex = 0;              // 4 bytes
    uint32_t mask = 0xFF;                  // 4 bytes
    uint32_t hitGroupId = 0;               // 4 bytes
    uint32_t flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR; // 4 bytes
    uint64_t blasAddress = 0;              // 8 bytes
    uint32_t pad0 = 0;                     // 4 bytes
    uint32_t pad1 = 0;                     // 4 bytes
};
static_assert(sizeof(ASInstanceGPUData) == 96, "ASInstanceGPUData must be exactly 96 bytes (std430 aligned)");

class AccelerationStructure {
public:
    AccelerationStructure(VkDevice device, VmaAllocator allocator);
    ~AccelerationStructure();

    AccelerationStructure(const AccelerationStructure&) = delete;
    AccelerationStructure& operator=(const AccelerationStructure&) = delete;

    AccelerationStructure(AccelerationStructure&& other) noexcept;
    AccelerationStructure& operator=(AccelerationStructure&& other) noexcept;

    struct RetiredAS {
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        std::shared_ptr<Buffer> buffer;
        std::shared_ptr<BlasSlabLease> slabLease;
    };

    VkAccelerationStructureKHR getHandle() const { return m_handle; }
    VkDeviceAddress getDeviceAddress() const { return m_deviceAddress; }
    VkDeviceSize getSize() const noexcept { return m_size; }
    Buffer* getBuffer() { return m_buffer.get(); }

    void setHandle(VkAccelerationStructureKHR handle,
                   VkDeviceAddress addr,
                   std::shared_ptr<Buffer> buffer,
                   VkDeviceSize size = 0,
                   std::shared_ptr<BlasSlabLease> slabLease = nullptr);
    RetiredAS swapHandle(VkAccelerationStructureKHR handle,
                       VkDeviceAddress addr,
                       std::shared_ptr<Buffer> buffer,
                       VkDeviceSize size = 0,
                       std::shared_ptr<BlasSlabLease> slabLease = nullptr);

private:
    void release();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkAccelerationStructureKHR m_handle = VK_NULL_HANDLE;
    VkDeviceAddress m_deviceAddress = 0;
    VkDeviceSize m_size = 0;
    std::shared_ptr<Buffer> m_buffer;
    std::shared_ptr<BlasSlabLease> m_slabLease;
};

class AccelerationStructureManager {
public:
    AccelerationStructureManager(VkDevice device, VmaAllocator allocator, VkQueue queue, uint32_t queueFamily,
                                 std::vector<uint32_t> sharedQueueFamilies = {});
    ~AccelerationStructureManager();

    std::unique_ptr<AccelerationStructure> buildBLAS(const std::vector<ASGeometryInput>& geometries);
    std::vector<std::unique_ptr<AccelerationStructure>> buildBLASBatch(const std::vector<std::vector<ASGeometryInput>>& geometriesList);

    // Non-blocking timeline-synchronized BLAS batch build + deferred compaction.
    // Returned AccelerationStructure objects carry valid uncompacted handles immediately and are
    // seamlessly upgraded in-place to compacted handles inside pollAsyncBlasBuilds().
    std::vector<std::shared_ptr<AccelerationStructure>> beginAsyncBlasBuild(
        const std::vector<std::vector<ASGeometryInput>>& geometriesList);
    std::vector<std::shared_ptr<AccelerationStructure>> beginAsyncBlasBuild(
        const std::vector<std::vector<ASGeometryInput>>& geometriesList,
        VkSemaphore waitSemaphore,
        uint64_t waitValue,
        uint64_t* outBuildTimeline = nullptr);
    uint32_t pollAsyncBlasBuilds(DeletionQueue* deletionQueue = nullptr, uint64_t currentFrame = 0);
    void waitAllAsyncBlasBuilds(DeletionQueue* deletionQueue = nullptr, uint64_t currentFrame = 0);
    [[nodiscard]] size_t getPendingAsyncBlasBatchCount() const noexcept { return m_pendingAsyncBatches.size(); }

    // Dynamic updatable BLAS (PREFER_FAST_BUILD | ALLOW_UPDATE) for skinned/deforming geometry
    struct BlasBatchUpdateEntry {
        ASGeometryInput geometry{};
        AccelerationStructure* blas = nullptr;
        bool updateMode = true;
    };

    VkAccelerationStructureBuildSizesInfoKHR getBLASBuildSizes(
        const std::vector<ASGeometryInput>& geometries,
        BLASBuildPolicy policy = BLASBuildPolicy::DynamicUpdatable);
    std::unique_ptr<AccelerationStructure> buildDynamicBLAS(const std::vector<ASGeometryInput>& geometries);
    void recordUpdateBLAS(VkCommandBuffer cmd,
                          const std::vector<ASGeometryInput>& geometries,
                          AccelerationStructure* blas,
                          Buffer* scratchBuffer,
                          bool updateMode = true);
    void recordUpdateBLASBatch(VkCommandBuffer cmd,
                               const std::vector<BlasBatchUpdateEntry>& entries,
                               Buffer* sharedScratchBuffer);

    std::unique_ptr<AccelerationStructure> buildTLAS(const std::vector<ASInstanceInput>& instances,
                                                     bool allowUpdate = true);

    // Timeline semaphore state for async builds
    [[nodiscard]] VkSemaphore getTimelineSemaphore() const noexcept { return m_timelineSemaphore; }
    [[nodiscard]] uint64_t getCompletedTimelineValue() const;
    [[nodiscard]] bool isTimelineComplete(uint64_t value) const;
    void waitTimeline(uint64_t value, uint64_t timeoutNs = 5'000'000'000ull) const;

    // GPU-timeline TLAS sizing, allocation, and build / update (refit)
    static constexpr uint32_t DEFAULT_TLAS_FAST_BUILD_THRESHOLD = 262144u;
    VkAccelerationStructureBuildSizesInfoKHR getTLASBuildSizes(uint32_t instanceCount,
                                                               bool allowUpdate = true,
                                                               AsBuildPreference prefOverride = AsBuildPreference::Auto);
    std::unique_ptr<AccelerationStructure> createTLAS(uint32_t instanceCount,
                                                      bool allowUpdate = true,
                                                      AsBuildPreference prefOverride = AsBuildPreference::Auto);
    void recordBuildTLAS(VkCommandBuffer cmd,
                         Buffer* instanceBuffer,
                         uint32_t instanceCount,
                         Buffer* scratchBuffer,
                         AccelerationStructure* dstTlas,
                         bool updateMode = false,
                         bool allowUpdate = true,
                         AsBuildPreference prefOverride = AsBuildPreference::Auto);
    void recordBuildTLASIndirect(VkCommandBuffer cmd,
                                 Buffer* instanceBuffer,
                                 uint32_t maxInstanceCount,
                                 Buffer* indirectRangeBuffer,
                                 VkDeviceSize indirectRangeOffset,
                                 Buffer* scratchBuffer,
                                 AccelerationStructure* dstTlas,
                                 bool allowUpdate = false,
                                 AsBuildPreference prefOverride = AsBuildPreference::Auto);

    // Telemetry stats & build preferences
    void setTimestampPeriod(float nsPerTick) noexcept { m_timestampPeriod = nsPerTick; }
    void setIndirectBuildSupported(bool supported) noexcept { m_supportsIndirectBuild = supported; }
    [[nodiscard]] bool supportsIndirectBuild() const noexcept {
        return m_supportsIndirectBuild && (pfn_vkCmdBuildAccelerationStructuresIndirectKHR != nullptr);
    }
    void setBlasBuildPreference(AsBuildPreference pref) noexcept { m_blasBuildPref = pref; }
    void setTlasBuildPreference(AsBuildPreference pref) noexcept { m_tlasBuildPref = pref; }
    void setTlasFastBuildThreshold(uint32_t threshold) noexcept { m_tlasFastBuildThreshold = threshold; }
    [[nodiscard]] AsBuildPreference getBlasBuildPreference() const noexcept { return m_blasBuildPref; }
    [[nodiscard]] AsBuildPreference getTlasBuildPreference() const noexcept { return m_tlasBuildPref; }
    [[nodiscard]] uint32_t getTlasFastBuildThreshold() const noexcept { return m_tlasFastBuildThreshold; }
    [[nodiscard]] AsBuildPreference resolveDynamicTlasPreference(uint32_t capacity) const noexcept {
        if (m_tlasBuildPref == AsBuildPreference::FastBuild) {
            return AsBuildPreference::FastBuild;
        }
        if (m_tlasBuildPref == AsBuildPreference::FastTrace) {
            return AsBuildPreference::FastTrace;
        }
        return (capacity >= m_tlasFastBuildThreshold) ? AsBuildPreference::FastBuild : AsBuildPreference::FastTrace;
    }
    [[nodiscard]] double getPeakScratchKb() const noexcept { return static_cast<double>(m_peakScratchBytes) / 1024.0; }
    [[nodiscard]] BvhAsyncBlasMetrics getAsyncBlasMetrics() const;
    [[nodiscard]] BlasSlabPoolStats getBlasSlabPoolStats() const;

    void resetStats() {
        m_lastBlasBuildTimeMs = 0.0;
        m_blasSizeKb = 0.0;
        m_uncompactedBlasSizeKb = 0.0;
        m_blasCompacted = true;
        m_blasTriangles = 0;
        m_lastTlasBuildTimeMs = 0.0;
        m_tlasSizeKb = 0.0;
        m_tlasInstances = 0;
        m_peakScratchBytes = 0;
        m_asyncBatchesCompleted = 0;
        m_asyncGpuBuildMsSamples.clear();
        m_asyncGpuCompactMsSamples.clear();
    }
    double getLastBlasBuildTimeMs() const { return m_lastBlasBuildTimeMs; }
    double getBlasSizeKb() const { return m_blasSizeKb; }
    double getUncompactedBlasSizeKb() const { return m_uncompactedBlasSizeKb; }
    bool isBlasCompacted() const { return m_blasCompacted; }
    uint32_t getBlasTriangles() const { return m_blasTriangles; }
    double getLastTlasBuildTimeMs() const { return m_lastTlasBuildTimeMs; }
    double getTlasSizeKb() const { return m_tlasSizeKb; }
    uint32_t getTlasInstances() const { return m_tlasInstances; }

private:
    enum class AsyncBatchState : uint8_t {
        Building = 0,
        Compacting = 1
    };

    struct AsyncBlasBatch {
        AsyncBatchState state = AsyncBatchState::Building;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkQueryPool queryPool = VK_NULL_HANDLE;
        VkQueryPool tsBuildQueryPool = VK_NULL_HANDLE;
        VkQueryPool tsCompactQueryPool = VK_NULL_HANDLE;
        std::shared_ptr<Buffer> scratchBuffer;
        std::shared_ptr<Buffer> initialPoolBuffer;
        std::shared_ptr<Buffer> compactPoolBuffer;
        std::vector<std::shared_ptr<BlasSlabLease>> compactSlabLeases;
        std::vector<VkAccelerationStructureKHR> initialBlasHandles;
        std::vector<VkAccelerationStructureKHR> compactBlasHandles;
        std::vector<VkDeviceSize> initialSizes;
        std::vector<VkDeviceSize> compactedSizes;
        std::vector<bool> isCompacted;
        std::vector<std::shared_ptr<AccelerationStructure>> targets;
        uint64_t buildTimeline = 0;
        uint64_t compactTimeline = 0;
        uint32_t totalTriangles = 0;
        double startUncompactedKb = 0.0;
        std::chrono::steady_clock::time_point submitTime{};
    };

    void loadFunctionPointers();
    uint64_t submitCommandBufferAsync(
        VkCommandBuffer cmd,
        VkSemaphore waitSemaphore = VK_NULL_HANDLE,
        uint64_t waitValue = 0,
        VkPipelineStageFlags2 waitStage = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);
    void submitCommandBuffer(VkCommandBuffer cmd);
    void populateBlasGeometry(const std::vector<ASGeometryInput>& geometries,
                              BLASBuildPolicy policy,
                              std::vector<VkAccelerationStructureGeometryKHR>& outGeoms,
                              std::vector<VkAccelerationStructureBuildRangeInfoKHR>& outRanges,
                              std::vector<uint32_t>& outMaxPrims,
                              VkAccelerationStructureBuildGeometryInfoKHR& outBuildInfo,
                              VkAccelerationStructureBuildSizesInfoKHR& outSizeInfo) const;
    AsyncBlasBatch launchBlasBatchAsync(const std::vector<std::vector<ASGeometryInput>>& geometriesList,
                                        bool createSharedTargets,
                                        VkSemaphore waitSemaphore = VK_NULL_HANDLE,
                                        uint64_t waitValue = 0);
    bool recordCompactionStage(AsyncBlasBatch& batch, bool waitForQuery = false);
    uint32_t pollAsyncBlasBuildsInternal(DeletionQueue* deletionQueue, uint64_t currentFrame, bool waitForQueries);

    double m_lastBlasBuildTimeMs = 0.0;
    double m_blasSizeKb = 0.0;
    double m_uncompactedBlasSizeKb = 0.0;
    bool m_blasCompacted = true;
    uint32_t m_blasTriangles = 0;
    double m_lastTlasBuildTimeMs = 0.0;
    double m_tlasSizeKb = 0.0;
    uint32_t m_tlasInstances = 0;
    float m_timestampPeriod = 0.0f;
    AsBuildPreference m_blasBuildPref = AsBuildPreference::FastTrace;
    AsBuildPreference m_tlasBuildPref = AsBuildPreference::FastTrace;
    uint32_t m_tlasFastBuildThreshold = DEFAULT_TLAS_FAST_BUILD_THRESHOLD;
    VkDeviceSize m_peakScratchBytes = 0;
    bool m_supportsIndirectBuild = false;
    uint64_t m_asyncBatchesCompleted = 0;
    std::vector<double> m_asyncGpuBuildMsSamples;
    std::vector<double> m_asyncGpuCompactMsSamples;

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    std::vector<uint32_t> m_sharedQueueFamilies;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkSemaphore m_timelineSemaphore = VK_NULL_HANDLE;
    uint64_t m_timelineValue = 0;
    std::deque<AsyncBlasBatch> m_pendingAsyncBatches;
    std::unique_ptr<GpuBlasSlabPool> m_blasSlabPool;

    // Vulkan KHR function pointers
    PFN_vkCreateAccelerationStructureKHR pfn_vkCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR pfn_vkDestroyAccelerationStructureKHR = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR pfn_vkGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR pfn_vkCmdBuildAccelerationStructuresKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresIndirectKHR pfn_vkCmdBuildAccelerationStructuresIndirectKHR = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR pfn_vkGetAccelerationStructureDeviceAddressKHR = nullptr;
    PFN_vkCmdWriteAccelerationStructuresPropertiesKHR pfn_vkCmdWriteAccelerationStructuresPropertiesKHR = nullptr;
    PFN_vkCmdCopyAccelerationStructureKHR pfn_vkCmdCopyAccelerationStructureKHR = nullptr;
};

} // namespace pathways
