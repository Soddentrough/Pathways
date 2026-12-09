#pragma once

#include "vulkan/Buffer.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/Image.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

namespace pathways {

struct MipUploadSlice {
    const void* data = nullptr;
    VkDeviceSize size = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevel = 0;
};

[[nodiscard]] inline bool isBlockCompressedFormat(VkFormat fmt) noexcept {
    switch (fmt) {
        case VK_FORMAT_BC1_RGB_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGB_SRGB_BLOCK:
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK:
        case VK_FORMAT_BC4_SNORM_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK:
        case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK:
        case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK:
        case VK_FORMAT_BC7_SRGB_BLOCK:
            return true;
        default:
            return false;
    }
}

/// Timeline-semaphore batched async upload engine with a mapped staging ring
/// and overflow deferred reclamation. Eliminates per-upload vkQueueWaitIdle stalls.
class TransferManager {
public:
    static constexpr VkDeviceSize DEFAULT_RING_SIZE = 64ull * 1024ull * 1024ull;

    TransferManager(VkDevice device, VmaAllocator allocator, VkQueue queue, uint32_t queueFamily,
                    VkDeviceSize ringSizeBytes = DEFAULT_RING_SIZE,
                    VkQueueFlags queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT);
    ~TransferManager();

    TransferManager(const TransferManager&) = delete;
    TransferManager& operator=(const TransferManager&) = delete;

    /// Begins a batched transfer command buffer. Must be paired with submitBatch().
    void beginBatch();

    /// Records an execution-only WAR barrier before overwriting buffers read by prior GPU passes on this queue.
    void recordPreTransferBarrier(
        VkPipelineStageFlags2 srcStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                                         VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR);

    /// Records a staged host-to-device buffer upload into the active batch.
    void uploadBuffer(Buffer& dst, const void* srcData, VkDeviceSize size, VkDeviceSize dstOffset = 0,
                      VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                      VkAccessFlags2 dstAccess = VK_ACCESS_2_MEMORY_READ_BIT);

    /// Records a staged 2D image upload (and optional blit mipmap generation for non-BCn formats).
    void uploadImage2D(Image& dst, const void* srcData, VkDeviceSize size, bool generateMips = false,
                       VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                       uint32_t dstQueueFamily = VK_QUEUE_FAMILY_IGNORED);

    /// Records staged uploads for pre-mipped uncompressed or BC1-BC7 block-compressed textures.
    void uploadImage2DMips(Image& dst, const std::vector<MipUploadSlice>& mips,
                           VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                           uint32_t dstQueueFamily = VK_QUEUE_FAMILY_IGNORED);

    /// Submits the active batch, signaling the timeline semaphore, and returns its ticket.
    uint64_t submitBatch();

    [[nodiscard]] uint64_t getCompletedValue() const;
    [[nodiscard]] uint64_t getSubmittedValue() const noexcept { return m_submittedTimeline; }
    [[nodiscard]] bool isComplete(uint64_t ticket) const;
    void wait(uint64_t ticket, uint64_t timeoutNs = 5'000'000'000ull);
    void waitIdle();
    void reclaimCompleted();

    [[nodiscard]] VkSemaphore getTimelineSemaphore() const noexcept { return m_timelineSemaphore; }
    [[nodiscard]] uint32_t getQueueFamily() const noexcept { return m_queueFamily; }
    [[nodiscard]] bool isTransferOnlyQueue() const noexcept {
        return (m_queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0;
    }
    [[nodiscard]] bool supportsGraphicsBlit() const noexcept {
        return (m_queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
    }
    [[nodiscard]] VkDeviceSize getRingSize() const noexcept { return m_ringSize; }
    [[nodiscard]] size_t getPendingOverflowCount() const { return m_deletionQueue.pendingCount(); }

private:
    struct StagingAllocation {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        void* mapped = nullptr;
        bool isRing = false;
        Buffer* overflowBuffer = nullptr;
    };

    struct RingRegion {
        uint64_t ticket = 0;
        VkDeviceSize start = 0;
        VkDeviceSize end = 0;
    };

    struct CmdSlot {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        uint64_t ticket = 0;
    };

    StagingAllocation allocateStaging(VkDeviceSize size, VkDeviceSize alignment);
    VkCommandBuffer activeCmd() const;

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    VkQueueFlags m_queueFlags = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT;

    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkSemaphore m_timelineSemaphore = VK_NULL_HANDLE;
    std::vector<CmdSlot> m_cmdSlots;

    VkDeviceSize m_ringSize = 0;
    std::unique_ptr<Buffer> m_ringBuffer;
    void* m_ringMapped = nullptr;
    VkDeviceSize m_ringHead = 0;
    std::deque<RingRegion> m_inFlightRingRegions;
    DeletionQueue m_deletionQueue;

    uint64_t m_submittedTimeline = 0;
    uint64_t m_pendingTicket = 0;
    size_t m_activeSlotIdx = 0;
    bool m_activeBatch = false;
    bool m_batchUsedRing = false;
    bool m_hasPendingBufferWrites = false;
    VkPipelineStageFlags2 m_pendingDstStageMask = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 m_pendingDstAccessMask = VK_ACCESS_2_NONE;
};

} // namespace pathways
