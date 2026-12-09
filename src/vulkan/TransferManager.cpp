#include "vulkan/TransferManager.hpp"
#include "core/Logger.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pathways {

namespace {

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) noexcept {
    if (alignment <= 1) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

TransferManager::TransferManager(VkDevice device, VmaAllocator allocator, VkQueue queue, uint32_t queueFamily,
                                 VkDeviceSize ringSizeBytes, VkQueueFlags queueFlags)
    : m_device(device),
      m_allocator(allocator),
      m_queue(queue),
      m_queueFamily(queueFamily),
      m_queueFlags(queueFlags),
      m_ringSize(std::max<VkDeviceSize>(ringSizeBytes, 4096)) {

    VkSemaphoreTypeCreateInfo typeInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    typeInfo.initialValue = 0;

    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    semInfo.pNext = &typeInfo;
    if (vkCreateSemaphore(m_device, &semInfo, nullptr, &m_timelineSemaphore) != VK_SUCCESS) {
        throw std::runtime_error("TransferManager: Failed to create timeline semaphore!");
    }

    VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = m_queueFamily;
    if (vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_commandPool) != VK_SUCCESS) {
        vkDestroySemaphore(m_device, m_timelineSemaphore, nullptr);
        m_timelineSemaphore = VK_NULL_HANDLE;
        throw std::runtime_error("TransferManager: Failed to create command pool!");
    }

    m_ringBuffer = std::make_unique<Buffer>(
        m_allocator,
        m_ringSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    m_ringMapped = m_ringBuffer->map();
    if (!m_ringMapped) {
        throw std::runtime_error("TransferManager: Failed to map staging ring buffer!");
    }
}

TransferManager::~TransferManager() {
    waitIdle();
    m_deletionQueue.flushAll();
    m_ringBuffer.reset();
    m_cmdSlots.clear();
    if (m_commandPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(m_device, m_commandPool, nullptr);
        m_commandPool = VK_NULL_HANDLE;
    }
    if (m_timelineSemaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(m_device, m_timelineSemaphore, nullptr);
        m_timelineSemaphore = VK_NULL_HANDLE;
    }
}

uint64_t TransferManager::getCompletedValue() const {
    if (m_device == VK_NULL_HANDLE || m_timelineSemaphore == VK_NULL_HANDLE) {
        return m_submittedTimeline;
    }
    uint64_t val = 0;
    if (vkGetSemaphoreCounterValue(m_device, m_timelineSemaphore, &val) != VK_SUCCESS) {
        return 0;
    }
    return val;
}

bool TransferManager::isComplete(uint64_t ticket) const {
    return ticket == 0 || getCompletedValue() >= ticket;
}

void TransferManager::reclaimCompleted() {
    const uint64_t completed = getCompletedValue();
    while (!m_inFlightRingRegions.empty() && m_inFlightRingRegions.front().ticket <= completed) {
        m_inFlightRingRegions.pop_front();
    }
    if (m_inFlightRingRegions.empty()) {
        m_ringHead = 0;
    }
    m_deletionQueue.flush(completed);
}

void TransferManager::wait(uint64_t ticket, uint64_t timeoutNs) {
    if (ticket == 0 || m_device == VK_NULL_HANDLE || m_timelineSemaphore == VK_NULL_HANDLE) {
        return;
    }
    if (getCompletedValue() < ticket) {
        VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &m_timelineSemaphore;
        waitInfo.pValues = &ticket;
        VkResult res = vkWaitSemaphores(m_device, &waitInfo, timeoutNs);
        if (res != VK_SUCCESS) {
            throw std::runtime_error("TransferManager: vkWaitSemaphores failed or timed out (code: " + std::to_string(res) + ")");
        }
    }
    reclaimCompleted();
}

void TransferManager::waitIdle() {
    if (m_submittedTimeline > 0) {
        wait(m_submittedTimeline);
    }
    reclaimCompleted();
}

void TransferManager::beginBatch() {
    if (m_activeBatch) {
        throw std::runtime_error("TransferManager::beginBatch() called while a batch is already active!");
    }

    reclaimCompleted();
    const uint64_t completed = getCompletedValue();

    size_t chosenIdx = SIZE_MAX;
    for (size_t i = 0; i < m_cmdSlots.size(); ++i) {
        if (m_cmdSlots[i].ticket <= completed) {
            chosenIdx = i;
            break;
        }
    }

    if (chosenIdx == SIZE_MAX) {
        constexpr size_t kMaxPooledCmds = 16;
        if (m_cmdSlots.size() < kMaxPooledCmds) {
            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = m_commandPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            if (vkAllocateCommandBuffers(m_device, &allocInfo, &cmd) != VK_SUCCESS) {
                throw std::runtime_error("TransferManager: Failed to allocate command buffer!");
            }
            chosenIdx = m_cmdSlots.size();
            m_cmdSlots.push_back({ cmd, 0 });
        } else {
            uint64_t oldestTicket = m_cmdSlots[0].ticket;
            chosenIdx = 0;
            for (size_t i = 1; i < m_cmdSlots.size(); ++i) {
                if (m_cmdSlots[i].ticket < oldestTicket) {
                    oldestTicket = m_cmdSlots[i].ticket;
                    chosenIdx = i;
                }
            }
            wait(oldestTicket);
        }
    }

    VkCommandBuffer cmd = m_cmdSlots[chosenIdx].cmd;
    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) {
        throw std::runtime_error("TransferManager: Failed to reset command buffer!");
    }

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &beginInfo) != VK_SUCCESS) {
        throw std::runtime_error("TransferManager: Failed to begin command buffer!");
    }

    m_activeSlotIdx = chosenIdx;
    m_activeBatch = true;
    m_pendingTicket = m_submittedTimeline + 1;
    m_batchUsedRing = false;
    m_hasPendingBufferWrites = false;
    m_pendingDstStageMask = VK_PIPELINE_STAGE_2_NONE;
    m_pendingDstAccessMask = VK_ACCESS_2_NONE;
}

void TransferManager::recordPreTransferBarrier(VkPipelineStageFlags2 srcStage) {
    VkCommandBuffer cmd = activeCmd();
    if (isTransferOnlyQueue()) {
        return;
    }

    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = VK_ACCESS_2_NONE;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_NONE;

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

VkCommandBuffer TransferManager::activeCmd() const {
    if (!m_activeBatch) {
        throw std::runtime_error("TransferManager: Upload recorded outside beginBatch()/submitBatch()!");
    }
    return m_cmdSlots[m_activeSlotIdx].cmd;
}

TransferManager::StagingAllocation TransferManager::allocateStaging(VkDeviceSize size, VkDeviceSize alignment) {
    reclaimCompleted();

    const VkDeviceSize safeAlign = std::max<VkDeviceSize>(alignment, 16);
    if (size <= m_ringSize) {
        if (m_inFlightRingRegions.empty()) {
            const VkDeviceSize aligned = alignUp(m_ringHead, safeAlign);
            if (aligned + size <= m_ringSize) {
                const VkDeviceSize endOffset = aligned + size;
                m_inFlightRingRegions.push_back({ m_pendingTicket, m_ringHead, endOffset });
                m_ringHead = (endOffset == m_ringSize) ? 0 : endOffset;
                m_batchUsedRing = true;
                return { m_ringBuffer->getBuffer(), aligned, static_cast<uint8_t*>(m_ringMapped) + aligned, true, nullptr };
            }
        } else {
            const VkDeviceSize tail = m_inFlightRingRegions.front().start;
            if (m_ringHead > tail) {
                const VkDeviceSize aligned = alignUp(m_ringHead, safeAlign);
                if (aligned + size <= m_ringSize) {
                    const VkDeviceSize endOffset = aligned + size;
                    m_inFlightRingRegions.push_back({ m_pendingTicket, m_ringHead, endOffset });
                    m_ringHead = (endOffset == m_ringSize) ? 0 : endOffset;
                    m_batchUsedRing = true;
                    return { m_ringBuffer->getBuffer(), aligned, static_cast<uint8_t*>(m_ringMapped) + aligned, true, nullptr };
                }
                // Wrap to offset 0 when tail permits
                if (size <= tail) {
                    m_inFlightRingRegions.push_back({ m_pendingTicket, 0, size });
                    m_ringHead = size;
                    m_batchUsedRing = true;
                    return { m_ringBuffer->getBuffer(), 0, m_ringMapped, true, nullptr };
                }
            } else if (m_ringHead < tail) {
                const VkDeviceSize aligned = alignUp(m_ringHead, safeAlign);
                if (aligned + size <= tail) {
                    const VkDeviceSize endOffset = aligned + size;
                    m_inFlightRingRegions.push_back({ m_pendingTicket, m_ringHead, endOffset });
                    m_ringHead = endOffset;
                    m_batchUsedRing = true;
                    return { m_ringBuffer->getBuffer(), aligned, static_cast<uint8_t*>(m_ringMapped) + aligned, true, nullptr };
                }
            }
        }
    }

    // Ring full or upload exceeds ring capacity: allocate a dedicated mapped overflow staging buffer
    auto overflow = std::make_unique<Buffer>(
        m_allocator,
        size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    Buffer* rawPtr = overflow.get();
    void* mapped = rawPtr->map();
    VkBuffer bufHandle = rawPtr->getBuffer();
    m_deletionQueue.defer(m_pendingTicket, std::move(overflow));
    return { bufHandle, 0, mapped, false, rawPtr };
}

void TransferManager::uploadBuffer(Buffer& dst, const void* srcData, VkDeviceSize size, VkDeviceSize dstOffset,
                                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkCommandBuffer cmd = activeCmd();
    if (size == 0 || !srcData) return;
    if (dstOffset + size > dst.getSize()) {
        throw std::runtime_error("TransferManager::uploadBuffer: destination range exceeds buffer size!");
    }

    StagingAllocation staging = allocateStaging(size, 16);
    std::memcpy(staging.mapped, srcData, static_cast<size_t>(size));
    if (!staging.isRing && staging.overflowBuffer) {
        staging.overflowBuffer->flush(0, size);
    }

    VkBufferCopy copyRegion{};
    copyRegion.srcOffset = staging.offset;
    copyRegion.dstOffset = dstOffset;
    copyRegion.size = size;
    vkCmdCopyBuffer(cmd, staging.buffer, dst.getBuffer(), 1, &copyRegion);

    m_hasPendingBufferWrites = true;
    m_pendingDstStageMask |= dstStage;
    m_pendingDstAccessMask |= dstAccess;
}

void TransferManager::uploadImage2D(Image& dst, const void* srcData, VkDeviceSize size, bool generateMips,
                                    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                                    uint32_t dstQueueFamily) {
    VkCommandBuffer cmd = activeCmd();
    if (size == 0 || !srcData) return;

    const uint32_t width = dst.getWidth();
    const uint32_t height = dst.getHeight();
    const uint32_t mipLevels = dst.getMipLevels();
    const bool isCompressed = isBlockCompressedFormat(dst.getFormat());
    const bool transferOnly = isTransferOnlyQueue();
    const bool canBlitMips = supportsGraphicsBlit() && !transferOnly;

    StagingAllocation staging = allocateStaging(size, 16);
    std::memcpy(staging.mapped, srcData, static_cast<size_t>(size));
    if (!staging.isRing && staging.overflowBuffer) {
        staging.overflowBuffer->flush(0, size);
    }

    dst.transitionLayout(
        cmd,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE,
        transferOnly ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    VkBufferImageCopy region{};
    region.bufferOffset = staging.offset;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = { 0, 0, 0 };
    region.imageExtent = { width, height, 1 };

    vkCmdCopyBufferToImage(cmd, staging.buffer, dst.getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    if (canBlitMips && generateMips && mipLevels > 1u && !isCompressed) {
        int32_t mipWidth = static_cast<int32_t>(width);
        int32_t mipHeight = static_cast<int32_t>(height);

        for (uint32_t i = 1; i < mipLevels; ++i) {
            VkImageMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = dst.getImage();
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.baseMipLevel = i - 1;
            barrier.subresourceRange.levelCount = 1;
            barrier.subresourceRange.baseArrayLayer = 0;
            barrier.subresourceRange.layerCount = 1;

            VkDependencyInfo depInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            depInfo.imageMemoryBarrierCount = 1;
            depInfo.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &depInfo);

            const int32_t nextWidth = mipWidth > 1 ? mipWidth / 2 : 1;
            const int32_t nextHeight = mipHeight > 1 ? mipHeight / 2 : 1;

            VkImageBlit blit{};
            blit.srcOffsets[0] = { 0, 0, 0 };
            blit.srcOffsets[1] = { mipWidth, mipHeight, 1 };
            blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.srcSubresource.mipLevel = i - 1;
            blit.srcSubresource.baseArrayLayer = 0;
            blit.srcSubresource.layerCount = 1;
            blit.dstOffsets[0] = { 0, 0, 0 };
            blit.dstOffsets[1] = { nextWidth, nextHeight, 1 };
            blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.dstSubresource.mipLevel = i;
            blit.dstSubresource.baseArrayLayer = 0;
            blit.dstSubresource.layerCount = 1;

            vkCmdBlitImage(
                cmd,
                dst.getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                dst.getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_LINEAR
            );

            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.dstStageMask = dstStage;
            barrier.dstAccessMask = dstAccess;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier2(cmd, &depInfo);

            mipWidth = nextWidth;
            mipHeight = nextHeight;
        }

        VkImageMemoryBarrier2 lastBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        lastBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        lastBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        lastBarrier.dstStageMask = dstStage;
        lastBarrier.dstAccessMask = dstAccess;
        lastBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        lastBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        lastBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        lastBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        lastBarrier.image = dst.getImage();
        lastBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        lastBarrier.subresourceRange.baseMipLevel = mipLevels - 1;
        lastBarrier.subresourceRange.levelCount = 1;
        lastBarrier.subresourceRange.baseArrayLayer = 0;
        lastBarrier.subresourceRange.layerCount = 1;

        VkDependencyInfo lastDepInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        lastDepInfo.imageMemoryBarrierCount = 1;
        lastDepInfo.pImageMemoryBarriers = &lastBarrier;
        vkCmdPipelineBarrier2(cmd, &lastDepInfo);
        dst.setLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    } else if (transferOnly && dstQueueFamily != VK_QUEUE_FAMILY_IGNORED && dstQueueFamily != m_queueFamily) {
        // Queue-family ownership release barrier for dedicated transfer queue -> consumer queue
        VkImageMemoryBarrier2 releaseBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        releaseBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        releaseBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        releaseBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        releaseBarrier.dstAccessMask = VK_ACCESS_2_NONE;
        releaseBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        releaseBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        releaseBarrier.srcQueueFamilyIndex = m_queueFamily;
        releaseBarrier.dstQueueFamilyIndex = dstQueueFamily;
        releaseBarrier.image = dst.getImage();
        releaseBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        releaseBarrier.subresourceRange.baseMipLevel = 0;
        releaseBarrier.subresourceRange.levelCount = mipLevels;
        releaseBarrier.subresourceRange.baseArrayLayer = 0;
        releaseBarrier.subresourceRange.layerCount = 1;

        VkDependencyInfo releaseDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        releaseDep.imageMemoryBarrierCount = 1;
        releaseDep.pImageMemoryBarriers = &releaseBarrier;
        vkCmdPipelineBarrier2(cmd, &releaseDep);
        // Leave tracked layout as TRANSFER_DST_OPTIMAL until the consumer queue records the matching acquire barrier.
        dst.setLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    } else if (transferOnly) {
        dst.transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE
        );
    } else {
        dst.transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dstStage,
            dstAccess
        );
    }
}

void TransferManager::uploadImage2DMips(Image& dst, const std::vector<MipUploadSlice>& mips,
                                        VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess,
                                        uint32_t dstQueueFamily) {
    VkCommandBuffer cmd = activeCmd();
    if (mips.empty()) return;

    const bool transferOnly = isTransferOnlyQueue();
    dst.transitionLayout(
        cmd,
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE,
        VK_ACCESS_2_NONE,
        transferOnly ? VK_PIPELINE_STAGE_2_COPY_BIT : VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    for (const auto& slice : mips) {
        if (!slice.data || slice.size == 0 || slice.mipLevel >= dst.getMipLevels()) {
            continue;
        }
        StagingAllocation staging = allocateStaging(slice.size, 16);
        std::memcpy(staging.mapped, slice.data, static_cast<size_t>(slice.size));
        if (!staging.isRing && staging.overflowBuffer) {
            staging.overflowBuffer->flush(0, slice.size);
        }

        VkBufferImageCopy region{};
        region.bufferOffset = staging.offset;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = slice.mipLevel;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = { 0, 0, 0 };
        region.imageExtent = { std::max(1u, slice.width), std::max(1u, slice.height), 1 };

        vkCmdCopyBufferToImage(cmd, staging.buffer, dst.getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }

    if (transferOnly && dstQueueFamily != VK_QUEUE_FAMILY_IGNORED && dstQueueFamily != m_queueFamily) {
        VkImageMemoryBarrier2 releaseBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        releaseBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        releaseBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        releaseBarrier.dstStageMask = VK_PIPELINE_STAGE_2_NONE;
        releaseBarrier.dstAccessMask = VK_ACCESS_2_NONE;
        releaseBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        releaseBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        releaseBarrier.srcQueueFamilyIndex = m_queueFamily;
        releaseBarrier.dstQueueFamilyIndex = dstQueueFamily;
        releaseBarrier.image = dst.getImage();
        releaseBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        releaseBarrier.subresourceRange.baseMipLevel = 0;
        releaseBarrier.subresourceRange.levelCount = dst.getMipLevels();
        releaseBarrier.subresourceRange.baseArrayLayer = 0;
        releaseBarrier.subresourceRange.layerCount = 1;

        VkDependencyInfo releaseDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        releaseDep.imageMemoryBarrierCount = 1;
        releaseDep.pImageMemoryBarriers = &releaseBarrier;
        vkCmdPipelineBarrier2(cmd, &releaseDep);
        dst.setLayout(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    } else if (transferOnly) {
        dst.transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COPY_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_NONE,
            VK_ACCESS_2_NONE
        );
    } else {
        dst.transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dstStage,
            dstAccess
        );
    }
}

uint64_t TransferManager::submitBatch() {
    VkCommandBuffer cmd = activeCmd();
    const bool transferOnly = isTransferOnlyQueue();

    if (m_hasPendingBufferWrites && !transferOnly) {
        VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = (m_pendingDstStageMask != VK_PIPELINE_STAGE_2_NONE)
            ? m_pendingDstStageMask
            : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = (m_pendingDstAccessMask != VK_ACCESS_2_NONE)
            ? m_pendingDstAccessMask
            : VK_ACCESS_2_MEMORY_READ_BIT;

        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    if (vkEndCommandBuffer(cmd) != VK_SUCCESS) {
        throw std::runtime_error("TransferManager: Failed to end command buffer!");
    }

    if (m_batchUsedRing && m_ringBuffer) {
        m_ringBuffer->flush(0, VK_WHOLE_SIZE);
    }

    const uint64_t signalTicket = m_pendingTicket;

    VkCommandBufferSubmitInfo cmdSubmit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmit.commandBuffer = cmd;

    VkSemaphoreSubmitInfo signalInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    signalInfo.semaphore = m_timelineSemaphore;
    signalInfo.value = signalTicket;
    signalInfo.stageMask = transferOnly ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmit;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos = &signalInfo;

    VkResult res = vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("TransferManager: vkQueueSubmit2 failed with code " + std::to_string(res));
    }

    m_submittedTimeline = signalTicket;
    m_cmdSlots[m_activeSlotIdx].ticket = signalTicket;
    m_activeBatch = false;
    return signalTicket;
}

} // namespace pathways
