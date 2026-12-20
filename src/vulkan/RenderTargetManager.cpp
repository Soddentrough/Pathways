#include "vulkan/RenderTargetManager.hpp"
#include "core/Logger.hpp"

namespace pathways {

namespace {
VkFormat resolveFrameImageFormat(AccumFormat accumFormat) {
    // Frame images retain an alpha channel for dynamic video billboard flagging (frameVal.a > 0.5)
    return (accumFormat == AccumFormat::RGBA32_SFLOAT)
        ? VK_FORMAT_R32G32B32A32_SFLOAT
        : VK_FORMAT_R16G16B16A16_SFLOAT;
}

VkFormat resolveAccumImageFormat(AccumFormat accumFormat) {
    switch (accumFormat) {
        case AccumFormat::RGBA32_SFLOAT:
            return VK_FORMAT_R32G32B32A32_SFLOAT;
        case AccumFormat::R11G11B10_UFLOAT:
            return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        case AccumFormat::RGBA16_SFLOAT:
        default:
            return VK_FORMAT_R16G16B16A16_SFLOAT;
    }
}
} // namespace

RenderTargetManager::RenderTargetManager(VkDevice device, VmaAllocator allocator, VkQueue queue)
    : m_device(device), m_allocator(allocator), m_queue(queue) {
}

RenderTargetManager::~RenderTargetManager() {
    destroy();
}

void RenderTargetManager::destroy() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    destroyGBufferResources();
    destroySplitSignalResources();
    for (auto& img : m_frameImages) img.reset();
    m_accumImage.reset();
    m_outputImage.reset();
    m_motionVectorImage.reset();
    m_mlAlbedoRoughnessImage.reset();
    m_mlSpecularMotionImage.reset();
    m_mlDiffuseImage.reset();
    m_mlSpecularImage.reset();
    m_mlSkipImage.reset();
    m_mlSpecAlbedoImage.reset();
    m_mlIrradianceImage.reset();
    m_mlPrimaryGuideImage.reset();
    m_mlSurfaceMvImage.reset();
    m_mlDiffHitDistImage.reset();
    m_mlSpecVmvImage.reset();
    m_mlSkipCompactImage.reset();
}

void RenderTargetManager::destroyGBufferResources() {
    m_normalDepthImage.reset();
    m_prevNormalDepthImage.reset();
}

void RenderTargetManager::ensureSplitSignalResources(uint32_t width, uint32_t height,
                                                     const std::vector<uint32_t>& concurrentQueues,
                                                     VkCommandBuffer cmd) {
    if (width == 0 || height == 0) return;
    if (hasSplitSignalResources() &&
        m_mlDirectDiffuseImage->getWidth() == width &&
        m_mlDirectDiffuseImage->getHeight() == height) {
        return;
    }

    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_mlDirectDiffuseImage = std::make_unique<Image>(
        m_device, m_allocator, width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlIndirectDiffuseImage = std::make_unique<Image>(
        m_device, m_allocator, width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlDirectSpecularImage = std::make_unique<Image>(
        m_device, m_allocator, width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlIndirectSpecularImage = std::make_unique<Image>(
        m_device, m_allocator, width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    auto trans = [&](Image* img) {
        img->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    };
    trans(m_mlDirectDiffuseImage.get());
    trans(m_mlIndirectDiffuseImage.get());
    trans(m_mlDirectSpecularImage.get());
    trans(m_mlIndirectSpecularImage.get());

    vkEndCommandBuffer(cmd);
    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);

    Logger::info("4-signal split radiance targets allocated ({}x{}, RGBA16F).", width, height);
}

void RenderTargetManager::destroySplitSignalResources() {
    m_mlDirectDiffuseImage.reset();
    m_mlIndirectDiffuseImage.reset();
    m_mlDirectSpecularImage.reset();
    m_mlIndirectSpecularImage.reset();
}

void RenderTargetManager::transitionAllToGeneral(VkCommandBuffer cmd) {
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        if (m_frameImages[i]) {
            m_frameImages[i]->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
    }

    if (m_accumImage) {
        m_accumImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }

    if (m_outputImage) {
        m_outputImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }

    if (m_motionVectorImage) {
        m_motionVectorImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }

    if (m_mlAlbedoRoughnessImage) {
        m_mlAlbedoRoughnessImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    if (m_mlSpecularMotionImage) {
        m_mlSpecularMotionImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    if (m_mlDiffuseImage) {
        m_mlDiffuseImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    if (m_mlSpecularImage) {
        m_mlSpecularImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    if (m_mlSkipImage) {
        m_mlSkipImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    if (m_mlSpecAlbedoImage) {
        m_mlSpecAlbedoImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    for (Image* compactImg : { m_mlIrradianceImage.get(), m_mlPrimaryGuideImage.get(), m_mlSurfaceMvImage.get(), m_mlDiffHitDistImage.get(), m_mlSpecVmvImage.get(), m_mlSkipCompactImage.get() }) {
        if (compactImg) {
            compactImg->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
    }
    for (Image* splitImg : { m_mlDirectDiffuseImage.get(), m_mlIndirectDiffuseImage.get(),
                             m_mlDirectSpecularImage.get(), m_mlIndirectSpecularImage.get() }) {
        if (splitImg) {
            splitImg->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
    }

    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);
}

void RenderTargetManager::createRenderTargets(uint32_t width, uint32_t height, AccumFormat accumFormat,
                                             bool isHdr, VkFormat swapchainFormat,
                                             const std::vector<uint32_t>& concurrentQueues,
                                             VkCommandBuffer cmd,
                                             uint32_t renderWidth, uint32_t renderHeight) {
    uint32_t rw = (renderWidth > 0) ? renderWidth : width;
    uint32_t rh = (renderHeight > 0) ? renderHeight : height;
    m_renderWidth = rw;
    m_renderHeight = rh;

    VkFormat frameFmt = resolveFrameImageFormat(accumFormat);
    VkFormat accumFmt = resolveAccumImageFormat(accumFormat);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_frameImages[i] = std::make_unique<Image>(
            m_device, m_allocator, width, height,
            frameFmt,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            concurrentQueues
        );
    }
    m_accumImage = std::make_unique<Image>(
        m_device, m_allocator, width, height,
        accumFmt,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    VkFormat outputFmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    if (isHdr && swapchainFormat == VK_FORMAT_R16G16B16A16_SFLOAT) {
        outputFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    m_outputImage = std::make_unique<Image>(
        m_device, m_allocator, width, height,
        outputFmt,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_motionVectorImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_mlAlbedoRoughnessImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_mlSpecularMotionImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlDiffuseImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSpecularImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSkipImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSpecAlbedoImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    const VkImageUsageFlags compactMlUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_mlIrradianceImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R32G32B32A32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlPrimaryGuideImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R32G32B32A32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSurfaceMvImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlDiffHitDistImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R8_UNORM, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSpecVmvImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R32G32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSkipCompactImage = std::make_unique<Image>(
        m_device, m_allocator, rw, rh, VK_FORMAT_R32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );

    if (hasSplitSignalResources()) {
        const VkImageUsageFlags splitUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        m_mlDirectDiffuseImage = std::make_unique<Image>(
            m_device, m_allocator, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, splitUsage,
            VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlIndirectDiffuseImage = std::make_unique<Image>(
            m_device, m_allocator, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, splitUsage,
            VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlDirectSpecularImage = std::make_unique<Image>(
            m_device, m_allocator, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, splitUsage,
            VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlIndirectSpecularImage = std::make_unique<Image>(
            m_device, m_allocator, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, splitUsage,
            VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
    }

    transitionAllToGeneral(cmd);
}

void RenderTargetManager::recreateAccumImages(uint32_t width, uint32_t height, AccumFormat accumFormat,
                                             const std::vector<uint32_t>& concurrentQueues,
                                             VkCommandBuffer cmd) {
    VkFormat frameFmt = resolveFrameImageFormat(accumFormat);
    VkFormat accumFmt = resolveAccumImageFormat(accumFormat);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_frameImages[i] = std::make_unique<Image>(
            m_device, m_allocator, width, height,
            frameFmt,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            concurrentQueues
        );
    }
    m_accumImage = std::make_unique<Image>(
        m_device, m_allocator, width, height,
        accumFmt,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo transBegin{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    transBegin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &transBegin);
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_frameImages[i]->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    m_accumImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    vkEndCommandBuffer(cmd);
    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);
}

void RenderTargetManager::createGBufferResources(uint32_t width, uint32_t height,
                                                 const std::vector<uint32_t>& concurrentQueues,
                                                 VkCommandBuffer cmd) {
    m_normalDepthImage = std::make_unique<Image>(
        m_device, m_allocator, width, height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_prevNormalDepthImage = std::make_unique<Image>(
        m_device, m_allocator, width, height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cmd, &beginInfo);
    m_normalDepthImage->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    m_prevNormalDepthImage->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);

    Logger::info("G-Buffer resources allocated successfully.");
}

void RenderTargetManager::resize(uint32_t width, uint32_t height, AccumFormat accumFormat,
                                bool isHdr, VkFormat swapchainFormat,
                                const std::vector<uint32_t>& concurrentQueues,
                                VkCommandBuffer cmd,
                                uint32_t renderWidth, uint32_t renderHeight) {
    createRenderTargets(width, height, accumFormat, isHdr, swapchainFormat, concurrentQueues, cmd, renderWidth, renderHeight);
}

void RenderTargetManager::resizeRenderSpaceTargets(uint32_t renderWidth, uint32_t renderHeight,
                                                   const std::vector<uint32_t>& concurrentQueues,
                                                   VkCommandBuffer cmd) {
    if (renderWidth == 0 || renderHeight == 0) return;
    if (m_renderWidth == renderWidth && m_renderHeight == renderHeight &&
        m_motionVectorImage && m_mlDiffuseImage && m_normalDepthImage &&
        m_mlIrradianceImage && m_mlPrimaryGuideImage && m_mlSurfaceMvImage &&
        m_mlDiffHitDistImage && m_mlSpecVmvImage && m_mlSkipCompactImage) {
        return;
    }
    m_renderWidth = renderWidth;
    m_renderHeight = renderHeight;

    m_motionVectorImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_mlAlbedoRoughnessImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    m_mlSpecularMotionImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlDiffuseImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSpecularImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSkipImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_mlSpecAlbedoImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    const VkImageUsageFlags compactMlUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_mlIrradianceImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R32G32B32A32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlPrimaryGuideImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R32G32B32A32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSurfaceMvImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlDiffHitDistImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R8_UNORM, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSpecVmvImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R32G32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );
    m_mlSkipCompactImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R32_UINT, compactMlUsage,
        VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
    );

    const bool hadSplitSignals = hasSplitSignalResources();
    if (hadSplitSignals) {
        const VkImageUsageFlags splitUsage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        m_mlDirectDiffuseImage = std::make_unique<Image>(
            m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R16G16B16A16_SFLOAT,
            splitUsage, VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlIndirectDiffuseImage = std::make_unique<Image>(
            m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R16G16B16A16_SFLOAT,
            splitUsage, VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlDirectSpecularImage = std::make_unique<Image>(
            m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R16G16B16A16_SFLOAT,
            splitUsage, VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
        m_mlIndirectSpecularImage = std::make_unique<Image>(
            m_device, m_allocator, renderWidth, renderHeight, VK_FORMAT_R16G16B16A16_SFLOAT,
            splitUsage, VK_IMAGE_ASPECT_COLOR_BIT, concurrentQueues
        );
    }

    m_normalDepthImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );
    m_prevNormalDepthImage = std::make_unique<Image>(
        m_device, m_allocator, renderWidth, renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        VK_IMAGE_ASPECT_COLOR_BIT,
        concurrentQueues
    );

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    m_motionVectorImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlAlbedoRoughnessImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlSpecularMotionImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlDiffuseImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlSpecularImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlSkipImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    m_mlSpecAlbedoImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    for (Image* compactImg : { m_mlIrradianceImage.get(), m_mlPrimaryGuideImage.get(), m_mlSurfaceMvImage.get(), m_mlDiffHitDistImage.get(), m_mlSpecVmvImage.get(), m_mlSkipCompactImage.get() }) {
        if (compactImg) {
            compactImg->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
    }
    m_normalDepthImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    m_prevNormalDepthImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_NONE, 0,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    if (hadSplitSignals) {
        for (Image* splitImg : { m_mlDirectDiffuseImage.get(), m_mlIndirectDiffuseImage.get(),
                                 m_mlDirectSpecularImage.get(), m_mlIndirectSpecularImage.get() }) {
            if (splitImg) {
                splitImg->transitionLayout(
                    cmd, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                );
            }
        }
    }

    vkEndCommandBuffer(cmd);
    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);
}

} // namespace pathways
