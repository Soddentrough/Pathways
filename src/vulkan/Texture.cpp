#include "vulkan/Texture.hpp"
#include "core/Logger.hpp"
#include "assets/BlueNoise64.hpp"

#include "stb_image.h"

#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#include "tinyexr.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <filesystem>
#include <thread>
#include <glm/glm.hpp>

namespace pathways {

Texture::Texture(VkDevice device, VmaAllocator allocator, std::unique_ptr<Image> image, VkSampler sampler,
                 bool ownsSampler)
    : m_device(device),
      m_allocator(allocator),
      m_image(std::move(image)),
      m_sampler(sampler),
      m_ownsSampler(ownsSampler) {
}

Texture::~Texture() {
    release();
}

Texture::Texture(Texture&& other) noexcept {
    m_device = other.m_device;
    m_allocator = other.m_allocator;
    m_image = std::move(other.m_image);
    m_sampler = other.m_sampler;
    m_ownsSampler = other.m_ownsSampler;

    other.m_device = VK_NULL_HANDLE;
    other.m_allocator = VK_NULL_HANDLE;
    other.m_sampler = VK_NULL_HANDLE;
    other.m_ownsSampler = true;
}

Texture& Texture::operator=(Texture&& other) noexcept {
    if (this != &other) {
        release();
        m_device = other.m_device;
        m_allocator = other.m_allocator;
        m_image = std::move(other.m_image);
        m_sampler = other.m_sampler;
        m_ownsSampler = other.m_ownsSampler;

        other.m_device = VK_NULL_HANDLE;
        other.m_allocator = VK_NULL_HANDLE;
        other.m_sampler = VK_NULL_HANDLE;
        other.m_ownsSampler = true;
    }
    return *this;
}

void Texture::release() {
    if (m_ownsSampler && m_sampler != VK_NULL_HANDLE && m_device != VK_NULL_HANDLE) {
        vkDestroySampler(m_device, m_sampler, nullptr);
    }
    m_sampler = VK_NULL_HANDLE;
    m_ownsSampler = true;
    m_image.reset();
}

VkDescriptorImageInfo Texture::getDescriptorInfo() const {
    VkDescriptorImageInfo info{};
    info.sampler = m_sampler;
    info.imageView = m_image ? m_image->getImageView() : VK_NULL_HANDLE;
    info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    return info;
}

void Texture::updatePixelsAsync(
    VkCommandBuffer cmd,
    Buffer& stagingBuffer,
    const void* pixels,
    size_t dataSize,
    bool waitPriorCompute,
    bool transferOnlyQueue
) {
    if (!pixels || dataSize == 0 || !m_image) return;

    stagingBuffer.copyFrom(pixels, dataSize);

    uint32_t width = m_image->getWidth();
    uint32_t height = m_image->getHeight();

    if (!waitPriorCompute && m_image->getMipLevels() == 1) {
        // Full-image overwrite after prior frame fence/semaphore sync: discard prior layout cleanly.
        m_image->setLayout(VK_IMAGE_LAYOUT_UNDEFINED);
    }

    const VkPipelineStageFlags2 srcStage = waitPriorCompute
        ? VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        : VK_PIPELINE_STAGE_2_NONE;
    const VkAccessFlags2 srcAccess = waitPriorCompute
        ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        : VK_ACCESS_2_NONE;
    const VkPipelineStageFlags2 transferStage = transferOnlyQueue
        ? VK_PIPELINE_STAGE_2_COPY_BIT
        : VK_PIPELINE_STAGE_2_TRANSFER_BIT;

    // Transition image -> TRANSFER_DST_OPTIMAL
    m_image->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        srcStage, srcAccess,
        transferStage, VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {width, height, 1};

    vkCmdCopyBufferToImage(cmd, stagingBuffer.getBuffer(), m_image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    // Transition image: TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
    m_image->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        transferStage, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        transferOnlyQueue ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        transferOnlyQueue ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );
}

std::unique_ptr<Texture> Texture::createFromPixels(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, VkFormat format, const void* pixels, size_t dataSize,
    bool isHdr, bool generateMips
) {
    if (!pixels || width == 0 || height == 0 || dataSize == 0) {
        throw std::runtime_error("Texture::createFromPixels: invalid pixel parameters!");
    }

    uint32_t mipLevels = (generateMips && (width > 1 || height > 1))
        ? (static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1u)
        : 1u;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (mipLevels > 1u) {
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }

    auto image = std::make_unique<Image>(
        device, allocator, width, height, format,
        usage, VK_IMAGE_ASPECT_COLOR_BIT, std::vector<uint32_t>{}, mipLevels
    );

    // Staging buffer
    Buffer staging(
        allocator, dataSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    staging.copyFrom(pixels, dataSize);

    // Command buffer for transfer
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    // Transition image (all mip levels): UNDEFINED -> TRANSFER_DST_OPTIMAL
    image->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    VkBufferImageCopy region{};
    region.bufferOffset = 0;
    region.bufferRowLength = 0;
    region.bufferImageHeight = 0;
    region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.imageSubresource.mipLevel = 0;
    region.imageSubresource.baseArrayLayer = 0;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {width, height, 1};

    vkCmdCopyBufferToImage(cmd, staging.getBuffer(), image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

    if (mipLevels > 1u) {
        int32_t mipWidth = static_cast<int32_t>(width);
        int32_t mipHeight = static_cast<int32_t>(height);

        for (uint32_t i = 1; i < mipLevels; ++i) {
            VkImageMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image->getImage();
            barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            barrier.subresourceRange.baseMipLevel = i - 1;
            barrier.subresourceRange.levelCount = 1;
            barrier.subresourceRange.baseArrayLayer = 0;
            barrier.subresourceRange.layerCount = 1;

            VkDependencyInfo depInfo{};
            depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            depInfo.imageMemoryBarrierCount = 1;
            depInfo.pImageMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &depInfo);

            int32_t nextWidth = mipWidth > 1 ? mipWidth / 2 : 1;
            int32_t nextHeight = mipHeight > 1 ? mipHeight / 2 : 1;

            VkImageBlit blit{};
            blit.srcOffsets[0] = {0, 0, 0};
            blit.srcOffsets[1] = {mipWidth, mipHeight, 1};
            blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.srcSubresource.mipLevel = i - 1;
            blit.srcSubresource.baseArrayLayer = 0;
            blit.srcSubresource.layerCount = 1;
            blit.dstOffsets[0] = {0, 0, 0};
            blit.dstOffsets[1] = {nextWidth, nextHeight, 1};
            blit.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            blit.dstSubresource.mipLevel = i;
            blit.dstSubresource.baseArrayLayer = 0;
            blit.dstSubresource.layerCount = 1;

            vkCmdBlitImage(
                cmd,
                image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                image->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                1, &blit, VK_FILTER_LINEAR
            );

            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
            barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            vkCmdPipelineBarrier2(cmd, &depInfo);

            mipWidth = nextWidth;
            mipHeight = nextHeight;
        }

        VkImageMemoryBarrier2 lastBarrier{};
        lastBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        lastBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        lastBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        lastBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        lastBarrier.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        lastBarrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        lastBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        lastBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        lastBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        lastBarrier.image = image->getImage();
        lastBarrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        lastBarrier.subresourceRange.baseMipLevel = mipLevels - 1;
        lastBarrier.subresourceRange.levelCount = 1;
        lastBarrier.subresourceRange.baseArrayLayer = 0;
        lastBarrier.subresourceRange.layerCount = 1;

        VkDependencyInfo lastDepInfo{};
        lastDepInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        lastDepInfo.imageMemoryBarrierCount = 1;
        lastDepInfo.pImageMemoryBarriers = &lastBarrier;
        vkCmdPipelineBarrier2(cmd, &lastDepInfo);
        image->setLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    } else {
        // Transition image: TRANSFER_DST_OPTIMAL -> SHADER_READ_ONLY_OPTIMAL
        image->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );
    }

    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;

    vkQueueSubmit2(queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkFreeCommandBuffers(device, pool, 1, &cmd);

    // Create Sampler
    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = isHdr ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.anisotropyEnable = (!isHdr && mipLevels > 1u) ? VK_TRUE : VK_FALSE;
    samplerInfo.maxAnisotropy = (!isHdr && mipLevels > 1u) ? 8.0f : 1.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = static_cast<float>(mipLevels);
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;

    VkSampler sampler = VK_NULL_HANDLE;
    VkResult res = vkCreateSampler(device, &samplerInfo, nullptr, &sampler);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create texture sampler!");
    }

    return std::make_unique<Texture>(device, allocator, std::move(image), sampler);
}

namespace {

void generateEnvMipsFromBase(
    uint32_t width,
    uint32_t height,
    const float* basePixels,
    std::vector<PreparedEnvMip>& outMips,
    VkDeviceSize& outTotalStagingBytes
) {
    const uint32_t rawMips = (width > 1 || height > 1)
        ? (static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1u)
        : 1u;
    const uint32_t mipLevels = std::min(rawMips, 12u);

    outMips.resize(mipLevels);
    outMips[0].width = width;
    outMips[0].height = height;
    outMips[0].byteOffset = 0;

    const uint32_t maxWorkers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    VkDeviceSize totalStagingBytes = static_cast<VkDeviceSize>(width) * height * 4 * sizeof(float);
    for (uint32_t m = 1; m < mipLevels; ++m) {
        const auto& prev = outMips[m - 1];
        auto& curr = outMips[m];
        curr.width = std::max(1u, prev.width / 2u);
        curr.height = std::max(1u, prev.height / 2u);
        curr.byteOffset = totalStagingBytes;
        curr.pixels.resize(static_cast<size_t>(curr.width) * curr.height * 4);

        const float* prevPixels = (m == 1) ? basePixels : prev.pixels.data();
        const uint32_t prevW = prev.width;
        const uint32_t prevH = prev.height;
        const uint32_t currW = curr.width;
        float* currPixels = curr.pixels.data();

        auto downsampleMipRows = [prevPixels, prevW, prevH, currW, currPixels](uint32_t yBegin, uint32_t yEnd) {
            for (uint32_t y = yBegin; y < yEnd; ++y) {
                const uint32_t sy0 = std::min(y * 2u, prevH - 1u);
                const uint32_t sy1 = std::min(sy0 + 1u, prevH - 1u);
                const float* row0 = prevPixels + static_cast<size_t>(sy0) * prevW * 4u;
                const float* row1 = prevPixels + static_cast<size_t>(sy1) * prevW * 4u;
                float* dstRow = currPixels + static_cast<size_t>(y) * currW * 4u;
                for (uint32_t x = 0; x < currW; ++x) {
                    const uint32_t sx0 = (x * 2u) % prevW;
                    const uint32_t sx1 = (sx0 + 1u) % prevW;
                    const float* p00 = row0 + sx0 * 4u;
                    const float* p10 = row0 + sx1 * 4u;
                    const float* p01 = row1 + sx0 * 4u;
                    const float* p11 = row1 + sx1 * 4u;
                    float* dst = dstRow + x * 4u;
                    dst[0] = 0.25f * (p00[0] + p10[0] + p01[0] + p11[0]);
                    dst[1] = 0.25f * (p00[1] + p10[1] + p01[1] + p11[1]);
                    dst[2] = 0.25f * (p00[2] + p10[2] + p01[2] + p11[2]);
                    dst[3] = 1.0f;
                }
            }
        };

        const size_t currPixCount = static_cast<size_t>(curr.width) * curr.height;
        if (currPixCount < 65536u || curr.height <= 1u || maxWorkers <= 1u) {
            downsampleMipRows(0, curr.height);
        } else {
            const uint32_t threadCount = std::min(maxWorkers, curr.height);
            std::vector<std::thread> workers;
            workers.reserve(threadCount);
            const uint32_t rowsPerThread = (curr.height + threadCount - 1u) / threadCount;
            for (uint32_t t = 0; t < threadCount; ++t) {
                const uint32_t yBegin = t * rowsPerThread;
                if (yBegin >= curr.height) break;
                const uint32_t yEnd = std::min(curr.height, yBegin + rowsPerThread);
                workers.emplace_back(downsampleMipRows, yBegin, yEnd);
            }
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }

        totalStagingBytes += static_cast<VkDeviceSize>(curr.width) * curr.height * 4 * sizeof(float);
    }
    outTotalStagingBytes = totalStagingBytes;
}

std::unique_ptr<Texture> uploadEnvMipsToGpu(
    VkDevice device,
    VmaAllocator allocator,
    VkQueue queue,
    VkCommandPool pool,
    uint32_t width,
    uint32_t height,
    VkDeviceSize totalStagingBytes,
    const std::vector<PreparedEnvMip>& mips,
    const float* level0Override
) {
    const uint32_t mipLevels = static_cast<uint32_t>(mips.size());
    auto image = std::make_unique<Image>(
        device, allocator, width, height, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT, std::vector<uint32_t>{}, mipLevels
    );

    Buffer staging(
        allocator, totalStagingBytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    uint8_t* mapped = static_cast<uint8_t*>(staging.map());
    std::vector<VkBufferImageCopy> regions(mipLevels);
    for (uint32_t m = 0; m < mipLevels; ++m) {
        const VkDeviceSize levelBytes = static_cast<VkDeviceSize>(mips[m].width) * mips[m].height * 4 * sizeof(float);
        const float* srcPtr = (m == 0 && level0Override) ? level0Override : mips[m].pixels.data();
        std::memcpy(mapped + mips[m].byteOffset, srcPtr, static_cast<size_t>(levelBytes));
        VkBufferImageCopy region{};
        region.bufferOffset = mips[m].byteOffset;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = m;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {mips[m].width, mips[m].height, 1};
        regions[m] = region;
    }
    staging.unmap();
    staging.flush();

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    image->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    vkCmdCopyBufferToImage(
        cmd, staging.getBuffer(), image->getImage(),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        static_cast<uint32_t>(regions.size()), regions.data()
    );

    image->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );

    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(queue);
    vkFreeCommandBuffers(device, pool, 1, &cmd);

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = static_cast<float>(mipLevels);
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    samplerInfo.compareEnable = VK_FALSE;

    VkSampler sampler = VK_NULL_HANDLE;
    VkResult res = vkCreateSampler(device, &samplerInfo, nullptr, &sampler);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create environment texture sampler!");
    }

    return std::make_unique<Texture>(device, allocator, std::move(image), sampler);
}

} // namespace

std::unique_ptr<Texture> Texture::createFloatEnvFromPixels(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, const float* rgbaPixels, bool alreadySanitized
) {
    if (!rgbaPixels || width == 0 || height == 0) {
        throw std::runtime_error("Texture::createFloatEnvFromPixels: invalid pixel parameters!");
    }

    std::vector<PreparedEnvMip> mips;
    std::vector<float> sanitizedCopy;
    const float* basePtr = rgbaPixels;
    if (!alreadySanitized) {
        const size_t numFloats = static_cast<size_t>(width) * height * 4u;
        sanitizedCopy.resize(numFloats);
        std::memcpy(sanitizedCopy.data(), rgbaPixels, numFloats * sizeof(float));
        sanitizeHdrRgbaPixels(sanitizedCopy.data(), static_cast<size_t>(width) * height);
        basePtr = sanitizedCopy.data();
    }

    VkDeviceSize totalStagingBytes = 0;
    generateEnvMipsFromBase(width, height, basePtr, mips, totalStagingBytes);
    return uploadEnvMipsToGpu(device, allocator, queue, pool, width, height, totalStagingBytes, mips, basePtr);
}

std::unique_ptr<Texture> Texture::createDummyWhite(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
) {
    uint8_t white[4] = {255, 255, 255, 255};
    return createFromPixels(device, allocator, queue, pool, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, white, sizeof(white), false);
}

std::unique_ptr<Texture> Texture::createDummyNormal(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
) {
    // Normal vector [0, 0, 1] encoded into [128, 128, 255, 255]
    uint8_t flatNormal[4] = {128, 128, 255, 255};
    return createFromPixels(device, allocator, queue, pool, 1, 1, VK_FORMAT_R8G8B8A8_UNORM, flatNormal, sizeof(flatNormal), false);
}

std::unique_ptr<Texture> Texture::createBlueNoise64(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
) {
    return createFromPixels(device, allocator, queue, pool,
                            BLUE_NOISE_WIDTH, BLUE_NOISE_HEIGHT,
                            VK_FORMAT_R8G8B8A8_UNORM,
                            BLUE_NOISE_64X64_RGBA8.data(),
                            BLUE_NOISE_BYTES, false);
}

namespace {

std::vector<float> buildProceduralDaySkyPixels(uint32_t width, uint32_t height) {
    std::vector<float> pixels(static_cast<size_t>(width) * height * 4u);
    const float PI = 3.14159265358979323846f;
    glm::vec3 sunDir = glm::normalize(glm::vec3(0.5f, 0.7f, 0.5f));
    glm::vec3 sunColor = glm::vec3(160.0f, 140.0f, 115.0f); // High dynamic range radiance

    for (uint32_t y = 0; y < height; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        float theta = v * PI;
        float cosTheta = std::cos(theta);
        float sinTheta = std::sin(theta);

        for (uint32_t x = 0; x < width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            float phi = (u * 2.0f - 1.0f) * PI;

            glm::vec3 dir = glm::normalize(glm::vec3(
                sinTheta * std::cos(phi),
                cosTheta,
                sinTheta * std::sin(phi)
            ));

            glm::vec3 radiance(0.0f);
            float cosSun = glm::dot(dir, sunDir);

            if (dir.y > 0.0f) {
                float skyFactor = std::pow(dir.y, 0.45f);
                glm::vec3 zenithColor(0.08f, 0.18f, 0.45f);
                glm::vec3 horizonColor(0.65f, 0.55f, 0.45f);
                radiance = glm::mix(horizonColor, zenithColor, skyFactor);

                float g = 0.85f;
                float mie = 0.12f * (1.0f - g * g) / std::pow(1.0f + g * g - 2.0f * g * cosSun, 1.5f);
                radiance += sunColor * mie * 0.015f;

                if (cosSun > 0.99985f) {
                    radiance += sunColor;
                }
            } else {
                float groundFactor = std::clamp(-dir.y, 0.0f, 1.0f);
                glm::vec3 deepGround = glm::mix(glm::vec3(0.08f, 0.07f, 0.06f), glm::vec3(0.02f, 0.02f, 0.025f), groundFactor);
                glm::vec3 horizonHaze(0.65f, 0.55f, 0.45f);
                float haze = std::exp(-groundFactor * 14.0f);
                radiance = glm::mix(deepGround, horizonHaze, haze);
            }

            const size_t idx = (static_cast<size_t>(y) * width + x) * 4u;
            pixels[idx + 0] = radiance.r;
            pixels[idx + 1] = radiance.g;
            pixels[idx + 2] = radiance.b;
            pixels[idx + 3] = 1.0f;
        }
    }
    return pixels;
}

} // namespace

std::unique_ptr<Texture> Texture::createProceduralHdrSky(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, EnvImportanceTable* outImportance
) {
    std::vector<float> pixels = buildProceduralDaySkyPixels(width, height);
    if (outImportance) {
        *outImportance = buildEnvImportanceTable(pixels.data(), width, height);
    }
    return createFloatEnvFromPixels(device, allocator, queue, pool, width, height, pixels.data(), /*alreadySanitized=*/true);
}

namespace {

void splatSphericalGaussianStar(
    std::vector<glm::vec4>& pixels,
    uint32_t width,
    uint32_t height,
    const glm::vec3& starDir,
    const glm::vec3& starRadiance,
    float sigmaTexels
) {
    if (width == 0u || height == 0u) return;
    constexpr float PI = 3.14159265358979323846f;
    const float theta = std::acos(std::clamp(starDir.y, -1.0f, 1.0f));
    const float phi = std::atan2(starDir.z, starDir.x);
    const float u = phi / (2.0f * PI) + 0.5f;
    const float v = theta / PI;

    const float pixelRad = PI / static_cast<float>(height);
    const float sigmaRad = sigmaTexels * pixelRad;
    const float maxAngle = 2.6f * sigmaRad;
    const float twoSigmaSqRad = 2.0f * sigmaRad * sigmaRad;

    const int cy = static_cast<int>(v * static_cast<float>(height));
    const int cx = static_cast<int>(u * static_cast<float>(width));
    const int ky = std::min(4, static_cast<int>(std::ceil(maxAngle / pixelRad)));
    const float sinTheta = std::max(1e-3f, std::sin(theta));
    const int kx = std::min({
        static_cast<int>(width / 2u),
        24,
        static_cast<int>(std::ceil(maxAngle / (sinTheta * (2.0f * PI / static_cast<float>(width)))))
    });

    for (int dy = -ky; dy <= ky; ++dy) {
        const int py = cy + dy;
        if (py < 0 || py >= static_cast<int>(height)) continue;
        const float pv = (static_cast<float>(py) + 0.5f) / static_cast<float>(height);
        const float pTheta = pv * PI;
        const float pSin = std::sin(pTheta);
        const float pCos = std::cos(pTheta);

        for (int dx = -kx; dx <= kx; ++dx) {
            const int px = ((cx + dx) % static_cast<int>(width) + static_cast<int>(width)) % static_cast<int>(width);
            const float pu = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
            const float pPhi = (pu * 2.0f - 1.0f) * PI;
            const glm::vec3 pDir(pSin * std::cos(pPhi), pCos, pSin * std::sin(pPhi));
            const float ang = std::acos(std::clamp(glm::dot(pDir, starDir), -1.0f, 1.0f));
            if (ang >= maxAngle) continue;

            const float window = 0.5f * (1.0f + std::cos(PI * ang / maxAngle));
            const float w = std::exp(-(ang * ang) / twoSigmaSqRad) * window;
            pixels[static_cast<size_t>(py) * width + static_cast<size_t>(px)] += glm::vec4(starRadiance * w, 0.0f);
        }
    }
}

} // namespace

namespace {

std::vector<float> buildProceduralNightSkyPixels(uint32_t width, uint32_t height) {
    std::vector<glm::vec4> pixels(static_cast<size_t>(width) * height);
    const float PI = 3.14159265358979323846f;
    glm::vec3 moonDir = glm::normalize(glm::vec3(-0.45f, 0.65f, -0.60f));

    for (uint32_t y = 0; y < height; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        float theta = v * PI;
        float cosTheta = std::cos(theta);
        float sinTheta = std::sin(theta);

        for (uint32_t x = 0; x < width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            float phi = (u * 2.0f - 1.0f) * PI;

            glm::vec3 dir = glm::normalize(glm::vec3(
                sinTheta * std::cos(phi),
                cosTheta,
                sinTheta * std::sin(phi)
            ));

            glm::vec3 radiance(0.0f);

            if (dir.y > 0.0f) {
                float skyFactor = std::pow(dir.y, 0.55f);
                glm::vec3 zenithColor(0.0004f, 0.0008f, 0.0022f);
                glm::vec3 horizonColor(0.0080f, 0.0050f, 0.0150f);
                radiance = glm::mix(horizonColor, zenithColor, skyFactor);

                float haze = std::exp(-dir.y * 11.0f);
                float cyanGlow = std::max(0.0f, std::sin(phi * 2.0f + 0.8f));
                float magentaGlow = std::max(0.0f, std::cos(phi * 3.0f - 1.2f));
                float amberGlow = std::max(0.0f, std::sin(phi * 1.5f + 2.5f));
                glm::vec3 cityLight = 0.5f * (glm::vec3(0.006f, 0.022f, 0.032f) * cyanGlow +
                                              glm::vec3(0.028f, 0.004f, 0.018f) * magentaGlow +
                                              glm::vec3(0.022f, 0.014f, 0.003f) * amberGlow) * haze;
                radiance += cityLight;

                float cosMoon = glm::dot(dir, moonDir);
                if (cosMoon > 0.9996f) {
                    float limb = std::pow((cosMoon - 0.9996f) / (1.0f - 0.9996f), 0.35f);
                    radiance += glm::vec3(14.0f, 15.5f, 18.0f) * (0.4f + 0.6f * limb);
                }
                float g = 0.94f;
                float corona = 0.06f * (1.0f - g * g) / std::pow(1.0f + g * g - 2.0f * g * cosMoon, 1.5f);
                radiance += glm::vec3(0.04f, 0.07f, 0.12f) * corona;
            } else {
                float groundFactor = std::clamp(-dir.y, 0.0f, 1.0f);
                radiance = glm::mix(glm::vec3(0.005f, 0.006f, 0.009f), glm::vec3(0.001f, 0.001f, 0.002f), groundFactor);
            }

            pixels[static_cast<size_t>(y) * width + x] = glm::vec4(radiance, 1.0f);
        }
    }

    uint32_t rngState = 0x853c49e6u;
    auto lcg = [&rngState]() -> float {
        rngState = rngState * 1664525u + 1013904223u;
        return static_cast<float>(rngState & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    };

    for (int s = 0; s < 4000; ++s) {
        const float cosTheta = 0.06f + 0.94f * lcg();
        const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
        const float phi = (lcg() * 2.0f - 1.0f) * PI;
        const glm::vec3 sDir(sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi));

        if (glm::dot(sDir, moonDir) > 0.995f) continue;

        const float magRnd = lcg();
        const float brightness = 0.18f + 1.85f * std::pow(magRnd, 5.5f);

        const float colorRnd = lcg();
        glm::vec3 starColor;
        if (colorRnd < 0.45f) {
            starColor = glm::vec3(0.85f, 0.95f, 1.4f);
        } else if (colorRnd < 0.75f) {
            starColor = glm::vec3(1.0f, 1.0f, 1.0f);
        } else if (colorRnd < 0.92f) {
            starColor = glm::vec3(1.3f, 1.1f, 0.8f);
        } else {
            starColor = glm::vec3(1.5f, 0.7f, 0.5f);
        }

        const float sigmaTexels = (brightness > 0.9f) ? 0.52f : 0.38f;
        splatSphericalGaussianStar(pixels, width, height, sDir, starColor * brightness, sigmaTexels);
    }

    std::vector<float> out(pixels.size() * 4u);
    std::memcpy(out.data(), pixels.data(), out.size() * sizeof(float));
    return out;
}

} // namespace

std::unique_ptr<Texture> Texture::createProceduralNightHdrSky(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, EnvImportanceTable* outImportance
) {
    std::vector<float> pixels = buildProceduralNightSkyPixels(width, height);
    if (outImportance) {
        *outImportance = buildEnvImportanceTable(pixels.data(), width, height);
    }
    return createFloatEnvFromPixels(device, allocator, queue, pool, width, height, pixels.data(), /*alreadySanitized=*/true);
}

std::unique_ptr<Texture> Texture::createProceduralDuskHdrSky(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, EnvImportanceTable* outImportance
) {
    std::vector<glm::vec4> pixels(width * height);
    const float PI = 3.14159265358979323846f;
    glm::vec3 sunDir = glm::normalize(glm::vec3(-0.75f, 0.14f, 0.64f));

    for (uint32_t y = 0; y < height; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        float theta = v * PI;
        float cosTheta = std::cos(theta);
        float sinTheta = std::sin(theta);

        for (uint32_t x = 0; x < width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            float phi = (u * 2.0f - 1.0f) * PI;

            glm::vec3 dir = glm::normalize(glm::vec3(
                sinTheta * std::cos(phi),
                cosTheta,
                sinTheta * std::sin(phi)
            ));

            glm::vec3 radiance(0.0f);
            if (dir.y > 0.0f) {
                float elev = std::pow(dir.y, 0.45f);
                glm::vec3 horizonColor(0.28f, 0.12f, 0.10f);
                glm::vec3 midSky(0.06f, 0.055f, 0.14f);
                glm::vec3 zenithColor(0.010f, 0.014f, 0.042f);
                glm::vec3 skyBase = (elev < 0.35f)
                    ? glm::mix(horizonColor, midSky, elev / 0.35f)
                    : glm::mix(midSky, zenithColor, (elev - 0.35f) / 0.65f);

                float cosSun = std::max(glm::dot(dir, sunDir), 0.0f);
                float sunsetAzimuth = std::pow(cosSun, 3.0f) * std::exp(-dir.y * 5.0f);
                skyBase += glm::vec3(0.55f, 0.22f, 0.05f) * sunsetAzimuth;

                // Soft setting solar disk and Mie corona
                float sunDot = glm::dot(dir, sunDir);
                if (sunDot > 0.9994f) {
                    float limb = std::pow((sunDot - 0.9994f) / (1.0f - 0.9994f), 0.45f);
                    skyBase += glm::vec3(24.0f, 11.5f, 4.0f) * (0.45f + 0.55f * limb);
                }
                float g = 0.88f;
                float mie = 0.16f * (1.0f - g * g) / std::pow(1.0f + g * g - 2.0f * g * sunDot, 1.5f);
                radiance = skyBase + glm::vec3(0.65f, 0.26f, 0.08f) * mie;
            } else {
                float groundFactor = std::clamp(-dir.y, 0.0f, 1.0f);
                radiance = glm::mix(glm::vec3(0.10f, 0.055f, 0.045f), glm::vec3(0.012f, 0.012f, 0.018f), std::sqrt(groundFactor));
            }

            pixels[y * width + x] = glm::vec4(radiance, 1.0f);
        }
    }

    // Subtle early evening stars near zenith
    uint32_t rngState = 0x517cc1b7u;
    auto lcg = [&rngState]() -> float {
        rngState = rngState * 1664525u + 1013904223u;
        return static_cast<float>(rngState & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    };
    for (int s = 0; s < 600; ++s) {
        const float cosTheta = 0.45f + 0.55f * lcg();
        const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
        const float phi = (lcg() * 2.0f - 1.0f) * PI;
        const glm::vec3 sDir(sinTheta * std::cos(phi), cosTheta, sinTheta * std::sin(phi));
        const float bright = 0.14f + 0.55f * std::pow(lcg(), 3.0f);
        splatSphericalGaussianStar(pixels, width, height, sDir, glm::vec3(0.85f, 0.92f, 1.15f) * bright, 0.40f);
    }

    const float* rawDuskPtr = &pixels[0].x;
    if (outImportance) {
        *outImportance = buildEnvImportanceTable(rawDuskPtr, width, height);
    }
    return createFloatEnvFromPixels(device, allocator, queue, pool, width, height, rawDuskPtr);
}

namespace {

std::vector<float> buildProceduralStudioSkyPixels(uint32_t width, uint32_t height) {
    std::vector<glm::vec4> pixels(static_cast<size_t>(width) * height);
    const float PI = 3.14159265358979323846f;

    for (uint32_t y = 0; y < height; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
        float theta = v * PI;
        float cosTheta = std::cos(theta);
        float sinTheta = std::sin(theta);

        for (uint32_t x = 0; x < width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
            float phi = (u * 2.0f - 1.0f) * PI;

            glm::vec3 dir = glm::normalize(glm::vec3(
                sinTheta * std::cos(phi),
                cosTheta,
                sinTheta * std::sin(phi)
            ));

            glm::vec3 radiance(0.0f);

            if (dir.y > 0.0f) {
                float skyFactor = std::pow(dir.y, 0.6f);
                glm::vec3 zenithColor(0.0018f, 0.0022f, 0.0040f);
                glm::vec3 horizonColor(0.0055f, 0.0065f, 0.0090f);
                radiance = glm::mix(horizonColor, zenithColor, skyFactor);
            } else {
                float groundFactor = std::clamp(-dir.y, 0.0f, 1.0f);
                glm::vec3 deepGround(0.0008f, 0.0008f, 0.0012f);
                glm::vec3 horizonHaze(0.0055f, 0.0065f, 0.0090f);
                radiance = glm::mix(horizonHaze, deepGround, groundFactor);
            }

            pixels[static_cast<size_t>(y) * width + x] = glm::vec4(radiance, 1.0f);
        }
    }

    uint32_t rngState = 0x9e3779b9u;
    auto lcg = [&rngState]() -> float {
        rngState = rngState * 1664525u + 1013904223u;
        return static_cast<float>(rngState & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
    };

    for (int s = 0; s < 1600; ++s) {
        float u = lcg();
        float elev = lcg();
        if (elev < 0.03f) continue;
        float v = (1.0f - elev) * 0.5f;

        float magRnd = lcg();
        float brightness = 0.15f + 0.65f * std::pow(magRnd, 3.0f);

        float colorRnd = lcg();
        glm::vec3 starColor;
        if (colorRnd < 0.50f) {
            starColor = glm::vec3(0.85f, 0.95f, 1.30f);
        } else if (colorRnd < 0.80f) {
            starColor = glm::vec3(1.0f, 1.0f, 1.0f);
        } else {
            starColor = glm::vec3(1.20f, 1.10f, 0.85f);
        }

        float cx = u * static_cast<float>(width);
        float cy = v * static_cast<float>(height);
        float sigma = 0.45f + 0.10f * (brightness > 0.5f ? 1.0f : 0.0f);
        float twoSigmaSq = 2.0f * sigma * sigma;
        float maxR = 2.2f * sigma;

        int cyi = static_cast<int>(cy);
        int cxi = static_cast<int>(cx);
        int ky = std::min(static_cast<int>(std::ceil(maxR)), 3);

        for (int dy = -ky; dy <= ky; ++dy) {
            int py = cyi + dy;
            if (py < 0 || py >= static_cast<int>(height)) continue;
            float latFactor = std::max(0.15f, std::sin(static_cast<float>(py + 0.5f) / static_cast<float>(height) * PI));
            float dY = static_cast<float>(py) + 0.5f - cy;

            int curKx = std::min(static_cast<int>(std::ceil(maxR / latFactor)), 5);
            for (int dx = -curKx; dx <= curKx; ++dx) {
                int px = (cxi + dx + static_cast<int>(width)) % static_cast<int>(width);
                float dX = (static_cast<float>(cxi + dx) + 0.5f - cx) * latFactor;
                float dist = std::sqrt(dX * dX + dY * dY);
                if (dist >= maxR) continue;

                float window = 0.5f * (1.0f + std::cos(PI * dist / maxR));
                float w = std::exp(-dist * dist / twoSigmaSq) * window;
                pixels[static_cast<size_t>(py) * width + static_cast<size_t>(px)] += glm::vec4(starColor * (brightness * w), 0.0f);
            }
        }
    }

    std::vector<float> out(pixels.size() * 4u);
    std::memcpy(out.data(), pixels.data(), out.size() * sizeof(float));
    return out;
}

std::vector<float> buildProceduralSolidSkyPixels(const glm::vec3& color, uint32_t width, uint32_t height) {
    std::vector<float> pixels(static_cast<size_t>(width) * height * 4, 0.0f);
    const glm::vec3 safeCol(
        (std::isfinite(color.r) && color.r > 0.0f) ? color.r : 0.0f,
        (std::isfinite(color.g) && color.g > 0.0f) ? color.g : 0.0f,
        (std::isfinite(color.b) && color.b > 0.0f) ? color.b : 0.0f
    );
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
        pixels[i * 4 + 0] = safeCol.r;
        pixels[i * 4 + 1] = safeCol.g;
        pixels[i * 4 + 2] = safeCol.b;
        pixels[i * 4 + 3] = 1.0f;
    }
    return pixels;
}

} // namespace

std::unique_ptr<Texture> Texture::createProceduralStudioHdrSky(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    uint32_t width, uint32_t height, EnvImportanceTable* outImportance
) {
    std::vector<float> pixels = buildProceduralStudioSkyPixels(width, height);
    if (outImportance) {
        *outImportance = buildEnvImportanceTable(pixels.data(), width, height);
    }
    return createFloatEnvFromPixels(device, allocator, queue, pool, width, height, pixels.data(), /*alreadySanitized=*/true);
}

std::unique_ptr<Texture> Texture::createProceduralSolidHdrSky(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    const glm::vec3& color, uint32_t width, uint32_t height, EnvImportanceTable* outImportance
) {
    std::vector<float> pixels = buildProceduralSolidSkyPixels(color, width, height);
    if (outImportance) {
        *outImportance = buildEnvImportanceTable(pixels.data(), width, height);
    }
    return createFloatEnvFromPixels(device, allocator, queue, pool, width, height, pixels.data(), /*alreadySanitized=*/true);
}

namespace {

void freeWithStdFree(void* p) {
    std::free(p);
}

void freeWithStbi(void* p) {
    stbi_image_free(p);
}

bool loadHdrFileRgbaFloat(
    const std::string& filepath,
    EnvFloatBuffer& outRgba,
    uint32_t& outW,
    uint32_t& outH,
    const glm::vec3& tint = glm::vec3(1.0f)
) {
    if (!std::filesystem::exists(filepath)) {
        Logger::warn("Texture file not found: {}", filepath);
        return false;
    }

    std::string ext = std::filesystem::path(filepath).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    int w = 0, h = 0, comp = 0;
    if (ext == ".exr") {
        float* rgba = nullptr;
        const char* err = nullptr;
        int ret = LoadEXR(&rgba, &w, &h, filepath.c_str(), &err);
        if (ret != TINYEXR_SUCCESS || !rgba || w <= 0 || h <= 0) {
            Logger::error("Failed to load EXR image: {} ({})", filepath, err ? err : "unknown error");
            if (err) FreeEXRErrorMessage(err);
            return false;
        }
        outW = static_cast<uint32_t>(w);
        outH = static_cast<uint32_t>(h);
        sanitizeHdrRgbaPixels(rgba, static_cast<size_t>(outW) * outH, tint);
        outRgba = EnvFloatBuffer(rgba, { &freeWithStdFree });
        Logger::info("Loaded EXR environment map: {} ({}x{}, 32-bit Float)", filepath, w, h);
        return true;
    }

    float* data = stbi_loadf(filepath.c_str(), &w, &h, &comp, 4);
    if (!data || w <= 0 || h <= 0) {
        Logger::error("Failed to load HDR/Env image: {} ({})", filepath, stbi_failure_reason());
        if (data) stbi_image_free(data);
        return false;
    }
    outW = static_cast<uint32_t>(w);
    outH = static_cast<uint32_t>(h);
    sanitizeHdrRgbaPixels(data, static_cast<size_t>(outW) * outH, tint);
    outRgba = EnvFloatBuffer(data, { &freeWithStbi });
    Logger::info("Loaded {} environment map: {} ({}x{}, 32-bit Float)", (ext == ".hdr") ? "HDRI" : "LDR->Float", filepath, w, h);
    return true;
}

} // namespace

std::unique_ptr<Texture> Texture::loadFromFile(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    const std::string& filepath
) {
    if (!std::filesystem::exists(filepath)) {
        Logger::warn("Texture file not found: {}", filepath);
        return nullptr;
    }

    std::string ext = std::filesystem::path(filepath).extension().string();
    for (auto& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    if (ext == ".hdr" || ext == ".exr") {
        EnvFloatBuffer rgba;
        uint32_t w = 0, h = 0;
        if (!loadHdrFileRgbaFloat(filepath, rgba, w, h)) {
            return nullptr;
        }
        return createFloatEnvFromPixels(device, allocator, queue, pool, w, h, rgba.get(), /*alreadySanitized=*/true);
    }

    int w = 0, h = 0, comp = 0;
    stbi_uc* data = stbi_load(filepath.c_str(), &w, &h, &comp, 4);
    if (!data) {
        Logger::error("Failed to load LDR texture image: {} ({})", filepath, stbi_failure_reason());
        return nullptr;
    }
    size_t byteSize = static_cast<size_t>(w) * h * 4;
    auto tex = createFromPixels(
        device, allocator, queue, pool,
        static_cast<uint32_t>(w), static_cast<uint32_t>(h),
        VK_FORMAT_R8G8B8A8_UNORM, data, byteSize, false, (w >= 64 && h >= 64)
    );
    stbi_image_free(data);
    Logger::info("Loaded texture image: {} ({}x{}, RGBA8)", filepath, w, h);
    return tex;
}

std::string Texture::computeEnvironmentCacheKey(
    const std::string& hdriPath,
    const std::string& scenePath,
    const std::string& domeLightHdriPath,
    const glm::vec3& envTint,
    bool solidColorDome
) {
    const bool isBuiltinKeyword = (hdriPath == "night" || hdriPath == "night-sky" ||
                                   hdriPath == "studio" || hdriPath == "dark");

    auto formatTint = [&envTint]() -> std::string {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%08x_%08x_%08x",
                      std::bit_cast<uint32_t>(envTint.r),
                      std::bit_cast<uint32_t>(envTint.g),
                      std::bit_cast<uint32_t>(envTint.b));
        return buf;
    };

    auto fileKey = [&formatTint](const std::string& p) -> std::string {
        if (p.empty()) return {};
        std::error_code ec;
        if (!std::filesystem::exists(p, ec)) return {};
        std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        std::string pathStr = ec ? p : canon.string();
        uint64_t fsize = std::filesystem::file_size(p, ec);
        auto mtime = std::filesystem::last_write_time(p, ec);
        long long mtimeTicks = ec ? 0LL : static_cast<long long>(mtime.time_since_epoch().count());
        return "file:" + pathStr + "|sz=" + std::to_string(fsize) +
               "|mt=" + std::to_string(mtimeTicks) + "|tint=" + formatTint();
    };

    if (!hdriPath.empty() && !isBuiltinKeyword) {
        std::string k = fileKey(hdriPath);
        if (!k.empty()) return k;
    }
    if (!isBuiltinKeyword && !domeLightHdriPath.empty()) {
        std::string k = fileKey(domeLightHdriPath);
        if (!k.empty()) return k;
    }
    if (!isBuiltinKeyword && solidColorDome) {
        return "solid:" + formatTint();
    }

    const bool isCyber = (hdriPath == "night" || hdriPath == "night-sky" ||
                          scenePath == "cyber-city" || scenePath == "procedural:cyber-city" ||
                          scenePath == "procedural:cyber_city" || scenePath == "cyber_city" ||
                          scenePath == "Procedural Cyber City" || scenePath == "Cyber City");
    const bool isInfinityMirror = (hdriPath == "studio" || hdriPath == "dark" ||
                                   scenePath == "infinity-mirror" || scenePath == "procedural:infinity-mirror" ||
                                   scenePath == "procedural:infinity_mirror" || scenePath == "infinity_mirror" ||
                                   scenePath == "Procedural Infinity Mirror" || scenePath == "Infinity Mirror");
    if (isCyber) return "proc:night";
    if (isInfinityMirror) return "proc:studio";
    return "proc:day";
}

PreparedEnvCpuData Texture::prepareSceneEnvironmentCpu(
    const std::string& hdriPath,
    const std::string& scenePath,
    const std::string& domeLightHdriPath,
    const glm::vec3& envTint,
    bool solidColorDome
) {
    PreparedEnvCpuData prepared{};
    prepared.cacheKey = computeEnvironmentCacheKey(hdriPath, scenePath, domeLightHdriPath, envTint, solidColorDome);

    const bool isBuiltinKeyword = (hdriPath == "night" || hdriPath == "night-sky" ||
                                   hdriPath == "studio" || hdriPath == "dark");

    EnvFloatBuffer externalBase;
    std::vector<float> procBase;
    uint32_t w = 0, h = 0;
    bool loaded = false;

    // 1. Explicit user-provided or scene-associated HDRI path (excluding built-in keywords)
    if (!hdriPath.empty() && !isBuiltinKeyword) {
        loaded = loadHdrFileRgbaFloat(hdriPath, externalBase, w, h, envTint);
        if (loaded) {
            prepared.usedExplicitOrDome = true;
        }
    }

    // 2. USD DomeLight HDRI (when not overridden by explicit HDRI keyword/file)
    if (!loaded && !isBuiltinKeyword && !domeLightHdriPath.empty()) {
        loaded = loadHdrFileRgbaFloat(domeLightHdriPath, externalBase, w, h, envTint);
        if (loaded) {
            Logger::info("Loaded USD DomeLight HDRI from UsdLuxDomeLight schema: {}", domeLightHdriPath);
            prepared.usedExplicitOrDome = true;
        }
    }

    // 3. Untextured UsdLuxDomeLight constant tint
    if (!loaded && !isBuiltinKeyword && solidColorDome) {
        w = 16;
        h = 8;
        procBase = buildProceduralSolidSkyPixels(envTint, w, h);
        loaded = true;
        prepared.usedExplicitOrDome = true;
        Logger::info("Initialized USD DomeLight constant color environment ({:.3f}, {:.3f}, {:.3f}).",
                     envTint.r, envTint.g, envTint.b);
    }

    // 4. Procedural Sky Dome selection based on scene type
    if (!loaded) {
        const bool isCyber = (hdriPath == "night" || hdriPath == "night-sky" ||
                              scenePath == "cyber-city" || scenePath == "procedural:cyber-city" ||
                              scenePath == "procedural:cyber_city" || scenePath == "cyber_city" ||
                              scenePath == "Procedural Cyber City" || scenePath == "Cyber City");
        const bool isInfinityMirror = (hdriPath == "studio" || hdriPath == "dark" ||
                                       scenePath == "infinity-mirror" || scenePath == "procedural:infinity-mirror" ||
                                       scenePath == "procedural:infinity_mirror" || scenePath == "infinity_mirror" ||
                                       scenePath == "Procedural Infinity Mirror" || scenePath == "Infinity Mirror");
        if (isCyber) {
            w = 2048;
            h = 1024;
            procBase = buildProceduralNightSkyPixels(w, h);
            Logger::info("Initialized procedural Cyber Night HDRI sky dome (2048x1024, 32-bit Float).");
        } else if (isInfinityMirror) {
            w = 1024;
            h = 512;
            procBase = buildProceduralStudioSkyPixels(w, h);
            Logger::info("Initialized procedural Starry Void HDRI environment (1024x512, 32-bit Float, Subtle Stars).");
        } else {
            w = 512;
            h = 256;
            procBase = buildProceduralDaySkyPixels(w, h);
            Logger::info("Initialized procedural Day HDRI sky dome (512x256, 32-bit Float).");
        }
    }

    const float* basePtr = externalBase ? externalBase.get()
                                        : (procBase.empty() ? nullptr : procBase.data());
    if (w == 0 || h == 0 || !basePtr) {
        return prepared;
    }

    prepared.width = w;
    prepared.height = h;
    generateEnvMipsFromBase(w, h, basePtr, prepared.mips, prepared.totalStagingBytes);

    const uint32_t targetGridW = std::min(w, 1024u);
    const uint32_t targetGridH = std::min(h, 512u);
    const PreparedEnvMip* exactImportanceMip = nullptr;
    for (size_t m = 1; m < prepared.mips.size(); ++m) {
        const auto& mip = prepared.mips[m];
        if (mip.width == targetGridW && mip.height == targetGridH &&
            (static_cast<uint64_t>(mip.width) << m) == w &&
            (static_cast<uint64_t>(mip.height) << m) == h &&
            !mip.pixels.empty()) {
            exactImportanceMip = &mip;
            break;
        }
    }
    if (exactImportanceMip) {
        prepared.importanceTable = buildEnvImportanceTable(
            exactImportanceMip->pixels.data(), exactImportanceMip->width, exactImportanceMip->height);
    } else {
        prepared.importanceTable = buildEnvImportanceTable(basePtr, w, h);
    }

    if (!prepared.mips.empty()) {
        if (externalBase) {
            prepared.externalLevel0 = std::move(externalBase);
        } else {
            prepared.mips[0].pixels = std::move(procBase);
        }
        prepared.valid = true;
    }
    return prepared;
}

std::unique_ptr<Texture> Texture::uploadPreparedEnvCpu(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    const PreparedEnvCpuData& prepared
) {
    if (!prepared.valid || prepared.width == 0 || prepared.height == 0 ||
        prepared.mips.empty() || !prepared.level0Data()) {
        return nullptr;
    }
    return uploadEnvMipsToGpu(
        device, allocator, queue, pool,
        prepared.width, prepared.height,
        prepared.totalStagingBytes,
        prepared.mips,
        prepared.externalLevel0.get()
    );
}

std::unique_ptr<Texture> Texture::createSceneEnvironmentMap(
    VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
    const std::string& hdriPath, const std::string& scenePath,
    const std::string& domeLightHdriPath,
    EnvImportanceTable* outImportance,
    const glm::vec3& envTint,
    bool solidColorDome,
    bool* outUsedExplicitOrDome
) {
    if (outImportance) {
        *outImportance = EnvImportanceTable{};
    }
    if (outUsedExplicitOrDome) {
        *outUsedExplicitOrDome = false;
    }

    PreparedEnvCpuData prepared = prepareSceneEnvironmentCpu(
        hdriPath, scenePath, domeLightHdriPath, envTint, solidColorDome);
    if (!prepared.valid) {
        return nullptr;
    }

    if (outImportance) {
        *outImportance = std::move(prepared.importanceTable);
    }
    if (outUsedExplicitOrDome) {
        *outUsedExplicitOrDome = prepared.usedExplicitOrDome;
    }
    return uploadPreparedEnvCpu(device, allocator, queue, pool, prepared);
}

std::unique_ptr<Texture> Texture::createBatched(
    VkDevice device, VmaAllocator allocator,
    TransferManager& transfer, SamplerCache& samplers,
    uint32_t width, uint32_t height, VkFormat format, const void* pixels, size_t dataSize,
    bool isHdr, bool generateMips
) {
    if (!pixels || width == 0 || height == 0 || dataSize == 0) {
        throw std::runtime_error("Texture::createBatched: invalid pixel parameters!");
    }

    const bool compressed = isBlockCompressedFormat(format);
    const bool canBlitMips = transfer.supportsGraphicsBlit();
    const uint32_t mipLevels = (generateMips && !compressed && canBlitMips && (width > 1 || height > 1))
        ? (static_cast<uint32_t>(std::floor(std::log2(std::max(width, height)))) + 1u)
        : 1u;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (mipLevels > 1u && !compressed) {
        usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }

    auto image = std::make_unique<Image>(
        device, allocator, width, height, format,
        usage, VK_IMAGE_ASPECT_COLOR_BIT, std::vector<uint32_t>{}, mipLevels
    );

    transfer.uploadImage2D(*image, pixels, static_cast<VkDeviceSize>(dataSize), generateMips && !compressed && canBlitMips);

    const SamplerCache::Entry samp = samplers.getOrCreate(SamplerCache::makeSceneDefault(mipLevels, isHdr));
    return std::make_unique<Texture>(device, allocator, std::move(image), samp.sampler, false);
}

std::unique_ptr<Texture> Texture::createCompressedBatched(
    VkDevice device, VmaAllocator allocator,
    TransferManager& transfer, SamplerCache& samplers,
    uint32_t width, uint32_t height, VkFormat compressedFormat,
    const std::vector<MipUploadSlice>& mips
) {
    if (width == 0 || height == 0 || mips.empty()) {
        throw std::runtime_error("Texture::createCompressedBatched: invalid compressed mip parameters!");
    }

    const uint32_t mipLevels = static_cast<uint32_t>(mips.size());
    constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

    auto image = std::make_unique<Image>(
        device, allocator, width, height, compressedFormat,
        usage, VK_IMAGE_ASPECT_COLOR_BIT, std::vector<uint32_t>{}, mipLevels
    );

    transfer.uploadImage2DMips(*image, mips);

    const SamplerCache::Entry samp = samplers.getOrCreate(SamplerCache::makeSceneDefault(mipLevels, false));
    return std::make_unique<Texture>(device, allocator, std::move(image), samp.sampler, false);
}

} // namespace pathways
