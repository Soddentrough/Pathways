#include "video/VideoBillboardManager.hpp"
#include "core/Logger.hpp"
#include "scene/Material.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/VulkanContext.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace pathways {

VideoBillboardManager::~VideoBillboardManager() {
    reset();
}

void VideoBillboardManager::init(const std::string& scenePath, const SceneData& sceneData,
                                 VulkanContext* context, SamplerCache* samplerCache) {
    reset();

    if (!context || context->getDevice() == VK_NULL_HANDLE || context->getAllocator() == VK_NULL_HANDLE) {
        return;
    }

    bool isCyberCity = (scenePath == "cyber-city" || scenePath == "cyber_city" ||
                        scenePath == "procedural:cyber-city" || scenePath == "procedural:cyber_city" ||
                        scenePath == "Procedural Cyber City");
    if (!isCyberCity) {
        for (const auto& mat : sceneData.materials) {
            if ((mat.type & MATERIAL_FLAG_HOLO_VIDEO) != 0) {
                isCyberCity = true;
                break;
            }
        }
    }

    if (!isCyberCity) {
        return;
    }

    std::filesystem::path exeDir;
#ifdef _WIN32
    char exePathBuf[MAX_PATH] = {0};
    if (GetModuleFileNameA(NULL, exePathBuf, MAX_PATH)) {
        exeDir = std::filesystem::path(exePathBuf).parent_path();
    }
#elif defined(__linux__) || defined(__unix__)
    std::error_code ec;
    auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !p.empty()) {
        exeDir = p.parent_path();
    } else {
        p = std::filesystem::canonical("/proc/self/exe", ec);
        if (!ec) exeDir = p.parent_path();
    }
#endif

    std::vector<std::filesystem::path> candidates = {
        "scenes/cyber_city/cyber_city_ad_1.mp4",
        "scenes/cyber_city_ad_1.mp4",
        "../scenes/cyber_city/cyber_city_ad_1.mp4",
        "../../scenes/cyber_city/cyber_city_ad_1.mp4",
    };
    if (!exeDir.empty()) {
        candidates.push_back(exeDir / "scenes" / "cyber_city" / "cyber_city_ad_1.mp4");
        candidates.push_back(exeDir / "scenes" / "cyber_city_ad_1.mp4");
        candidates.push_back(exeDir / ".." / "scenes" / "cyber_city" / "cyber_city_ad_1.mp4");
        candidates.push_back(exeDir / ".." / ".." / "scenes" / "cyber_city" / "cyber_city_ad_1.mp4");
        candidates.push_back(exeDir / ".." / "share" / "pathways" / "scenes" / "cyber_city" / "cyber_city_ad_1.mp4");
        candidates.push_back(exeDir / ".." / "share" / "pathways" / "scenes" / "cyber_city_ad_1.mp4");
    }
#if defined(__linux__) || defined(__unix__)
    candidates.push_back("/usr/share/pathways/scenes/cyber_city/cyber_city_ad_1.mp4");
    candidates.push_back("/usr/share/pathways/scenes/cyber_city_ad_1.mp4");
#endif

    std::filesystem::path foundPath;
    for (const auto& c : candidates) {
        std::error_code err;
        if (std::filesystem::exists(c, err)) {
            foundPath = c;
            break;
        }
    }

    if (foundPath.empty()) {
        Logger::warn("VideoBillboardManager: Video billboard file 'cyber_city_ad_1.mp4' not found in candidate paths.");
        return;
    }

    m_videoDecoder = std::make_unique<VideoDecoder>();
    if (!m_videoDecoder->open(foundPath.string())) {
        Logger::error("VideoBillboardManager: Failed to open video billboard stream from '{}'", foundPath.string());
        m_videoDecoder.reset();
        return;
    }

    m_device = context->getDevice();
    VmaAllocator allocator = context->getAllocator();
    const uint32_t gfxFamily = context->getGraphicsQueueFamily();
    const VkQueue transferQueue = context->getTransferQueue();
    const uint32_t transferFamily = context->getTransferQueueFamily();
    m_useDedicatedTransferQueue = (transferQueue != VK_NULL_HANDLE && transferFamily != gfxFamily);
    m_uploadQueue = m_useDedicatedTransferQueue ? transferQueue : context->getGraphicsQueue();
    m_uploadQueueFamily = m_useDedicatedTransferQueue ? transferFamily : gfxFamily;

    std::vector<uint32_t> queueFamilies;
    auto addQueueFamily = [&](uint32_t fam) {
        if (fam != VK_QUEUE_FAMILY_IGNORED &&
            std::find(queueFamilies.begin(), queueFamilies.end(), fam) == queueFamilies.end()) {
            queueFamilies.push_back(fam);
        }
    };
    addQueueFamily(gfxFamily);
    if (m_useDedicatedTransferQueue) {
        addQueueFamily(transferFamily);
    }
    if (context->hasDedicatedAsyncCompute()) {
        addQueueFamily(context->getAsyncComputeQueueFamily());
    }

    VkSampler sharedSampler = VK_NULL_HANDLE;
    bool ownsSampler = false;
    if (samplerCache) {
        sharedSampler = samplerCache->getOrCreate(SamplerCache::makeSceneDefault(1, false)).sampler;
    } else {
        VkSamplerCreateInfo samplerInfo = SamplerCache::makeSceneDefault(1, false).toCreateInfo();
        if (vkCreateSampler(m_device, &samplerInfo, nullptr, &sharedSampler) != VK_SUCCESS) {
            Logger::error("VideoBillboardManager: Failed to create fallback sampler.");
            reset();
            return;
        }
        ownsSampler = true;
    }

    const uint32_t vidW = std::max<uint32_t>(1u, m_videoDecoder->getWidth());
    const uint32_t vidH = std::max<uint32_t>(1u, m_videoDecoder->getHeight());
    const size_t rgbaSize = m_videoDecoder->getRgbaSize();

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_videoStagingBuffers[i] = std::make_unique<Buffer>(
            allocator, rgbaSize,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );

        auto img = std::make_unique<Image>(
            m_device, allocator, vidW, vidH,
            VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_IMAGE_ASPECT_COLOR_BIT,
            queueFamilies,
            1
        );
        m_videoTextures[i] = std::make_unique<Texture>(
            m_device, allocator, std::move(img), sharedSampler, (i == 0) ? ownsSampler : false
        );
    }

    // Create dedicated command pool, per-slot command buffers, and timeline semaphore for async uploads
    VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT | VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = m_uploadQueueFamily;
    if (vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_uploadPool) != VK_SUCCESS) {
        Logger::error("VideoBillboardManager: Failed to create upload command pool.");
        reset();
        return;
    }

    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = m_uploadPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = MAX_FRAMES_IN_FLIGHT;
    if (vkAllocateCommandBuffers(m_device, &allocInfo, m_uploadCmds.data()) != VK_SUCCESS) {
        Logger::error("VideoBillboardManager: Failed to allocate upload command buffers.");
        reset();
        return;
    }

    VkSemaphoreTypeCreateInfo timelineTypeInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    timelineTypeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    timelineTypeInfo.initialValue = 0;

    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    semInfo.pNext = &timelineTypeInfo;
    if (vkCreateSemaphore(m_device, &semInfo, nullptr, &m_uploadTimelineSem) != VK_SUCCESS) {
        Logger::error("VideoBillboardManager: Failed to create upload timeline semaphore.");
        reset();
        return;
    }

    // Seed both double-buffered textures synchronously with decoded frame 0 before descriptor updates
    const uint8_t* initPixels = m_videoDecoder->getRgbaPixels();
    if (initPixels && rgbaSize > 0 && m_uploadQueue != VK_NULL_HANDLE) {
        VkCommandBuffer initCmd = m_uploadCmds[0];
        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(initCmd, &beginInfo);

        for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
            m_videoTextures[i]->updatePixelsAsync(
                initCmd, *m_videoStagingBuffers[i], initPixels, rgbaSize,
                /*waitPriorCompute=*/false, /*transferOnlyQueue=*/m_useDedicatedTransferQueue
            );
        }

        vkEndCommandBuffer(initCmd);

        const uint64_t initSigVal = ++m_uploadTimelineValue;
        VkCommandBufferSubmitInfo cmdSubmit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmit.commandBuffer = initCmd;

        VkSemaphoreSubmitInfo sigInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        sigInfo.semaphore = m_uploadTimelineSem;
        sigInfo.value = initSigVal;
        sigInfo.stageMask = m_useDedicatedTransferQueue
            ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT
            : VK_PIPELINE_STAGE_2_TRANSFER_BIT;

        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmit;
        submitInfo.signalSemaphoreInfoCount = 1;
        submitInfo.pSignalSemaphoreInfos = &sigInfo;

        if (vkQueueSubmit2(m_uploadQueue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
            Logger::error("VideoBillboardManager: Initial frame upload vkQueueSubmit2 failed.");
            reset();
            return;
        }

        VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        waitInfo.semaphoreCount = 1;
        waitInfo.pSemaphores = &m_uploadTimelineSem;
        waitInfo.pValues = &initSigVal;
        vkWaitSemaphores(m_device, &waitInfo, UINT64_MAX);
        vkResetCommandBuffer(initCmd, 0);

        m_videoFrameGen = 1;
        m_slotUploadedGen = { 1, 1 };
        m_slotTimelineValues = { 0, 0 };
        m_videoDecoder->clearNewFrameFlag();
    }

    Logger::info("VideoBillboardManager: Video billboard initialized ({}x{} @ {:.2f} fps, {}) using '{}'",
                 vidW, vidH, m_videoDecoder->getFps(),
                 m_useDedicatedTransferQueue ? "async dedicated transfer queue" : "inline double-buffered",
                 foundPath.string());
}

void VideoBillboardManager::update(float dt) {
    if (m_videoDecoder && m_videoDecoder->isOpen()) {
        if (m_videoDecoder->update(static_cast<double>(dt))) {
            ++m_videoFrameGen;
        }
    }
}

bool VideoBillboardManager::hasNewFrame() const {
    return m_videoDecoder && m_videoDecoder->hasNewFrame();
}

bool VideoBillboardManager::isOpen() const {
    return m_videoDecoder && m_videoDecoder->isOpen();
}

bool VideoBillboardManager::needsSlotUpload(uint32_t frameSlot) const {
    if (!m_videoDecoder || !m_videoDecoder->isOpen() || frameSlot >= MAX_FRAMES_IN_FLIGHT) {
        return false;
    }
    return m_videoDecoder->hasNewFrame() || (m_slotUploadedGen[frameSlot] < m_videoFrameGen);
}

bool VideoBillboardManager::submitAsyncUpload(uint32_t frameSlot, VkSemaphoreSubmitInfo& waitInfoOut) {
    if (!m_useDedicatedTransferQueue || m_uploadQueue == VK_NULL_HANDLE || m_uploadTimelineSem == VK_NULL_HANDLE) {
        return false;
    }
    if (frameSlot >= MAX_FRAMES_IN_FLIGHT || !m_videoTextures[frameSlot] || !m_videoStagingBuffers[frameSlot]) {
        return false;
    }
    if (!needsSlotUpload(frameSlot)) {
        return false;
    }

    const uint8_t* pixels = m_videoDecoder->getRgbaPixels();
    const size_t size = m_videoDecoder->getRgbaSize();
    if (!pixels || size == 0) {
        return false;
    }

    // Ensure the slot's transfer command buffer and staging buffer from N-2 have completed on transfer queue
    if (m_slotTimelineValues[frameSlot] > 0) {
        VkSemaphoreWaitInfo prevWait{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        prevWait.semaphoreCount = 1;
        prevWait.pSemaphores = &m_uploadTimelineSem;
        prevWait.pValues = &m_slotTimelineValues[frameSlot];
        vkWaitSemaphores(m_device, &prevWait, UINT64_MAX);
    }

    VkCommandBuffer cmd = m_uploadCmds[frameSlot];
    vkResetCommandBuffer(cmd, 0);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    m_videoTextures[frameSlot]->updatePixelsAsync(
        cmd, *m_videoStagingBuffers[frameSlot], pixels, size,
        /*waitPriorCompute=*/false, /*transferOnlyQueue=*/true
    );

    vkEndCommandBuffer(cmd);

    const uint64_t sigVal = ++m_uploadTimelineValue;
    VkCommandBufferSubmitInfo cmdSubmit{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmit.commandBuffer = cmd;

    VkSemaphoreSubmitInfo sigInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    sigInfo.semaphore = m_uploadTimelineSem;
    sigInfo.value = sigVal;
    sigInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmit;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos = &sigInfo;

    if (vkQueueSubmit2(m_uploadQueue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
        Logger::error("VideoBillboardManager: Async video upload vkQueueSubmit2 failed.");
        return false;
    }

    if (m_slotUploadedGen[frameSlot] >= m_videoFrameGen) {
        m_videoFrameGen = m_slotUploadedGen[frameSlot] + 1;
    }
    m_slotTimelineValues[frameSlot] = sigVal;
    m_slotUploadedGen[frameSlot] = m_videoFrameGen;
    m_videoDecoder->clearNewFrameFlag();

    waitInfoOut = VkSemaphoreSubmitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    waitInfoOut.semaphore = m_uploadTimelineSem;
    waitInfoOut.value = sigVal;
    waitInfoOut.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    return true;
}

void VideoBillboardManager::uploadFrame(VkCommandBuffer cmd, uint32_t frameSlot, Texture* targetTexture) {
    if (frameSlot >= MAX_FRAMES_IN_FLIGHT || !m_videoStagingBuffers[frameSlot]) {
        return;
    }
    Texture* dst = targetTexture ? targetTexture : m_videoTextures[frameSlot].get();
    if (!dst || !needsSlotUpload(frameSlot)) {
        return;
    }

    const uint8_t* pixels = m_videoDecoder->getRgbaPixels();
    const size_t size = m_videoDecoder->getRgbaSize();
    if (pixels && size > 0) {
        const bool waitPriorCompute = (targetTexture != nullptr);
        dst->updatePixelsAsync(
            cmd, *m_videoStagingBuffers[frameSlot], pixels, size,
            waitPriorCompute, /*transferOnlyQueue=*/false
        );
        if (m_slotUploadedGen[frameSlot] >= m_videoFrameGen) {
            m_videoFrameGen = m_slotUploadedGen[frameSlot] + 1;
        }
        m_slotUploadedGen[frameSlot] = m_videoFrameGen;
        m_videoDecoder->clearNewFrameFlag();
    }
}

void VideoBillboardManager::reset() {
    if (m_device != VK_NULL_HANDLE) {
        if (m_uploadTimelineSem != VK_NULL_HANDLE && m_uploadTimelineValue > 0) {
            VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
            waitInfo.semaphoreCount = 1;
            waitInfo.pSemaphores = &m_uploadTimelineSem;
            waitInfo.pValues = &m_uploadTimelineValue;
            vkWaitSemaphores(m_device, &waitInfo, UINT64_MAX);
        }
        if (m_uploadTimelineSem != VK_NULL_HANDLE) {
            vkDestroySemaphore(m_device, m_uploadTimelineSem, nullptr);
            m_uploadTimelineSem = VK_NULL_HANDLE;
        }
        if (m_uploadPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(m_device, m_uploadPool, nullptr);
            m_uploadPool = VK_NULL_HANDLE;
        }
    }
    m_uploadCmds = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    m_uploadTimelineValue = 0;
    m_slotTimelineValues = { 0, 0 };
    m_uploadQueue = VK_NULL_HANDLE;
    m_uploadQueueFamily = VK_QUEUE_FAMILY_IGNORED;
    m_useDedicatedTransferQueue = false;
    m_device = VK_NULL_HANDLE;

    m_videoDecoder.reset();
    for (auto& tex : m_videoTextures) {
        tex.reset();
    }
    for (auto& sb : m_videoStagingBuffers) {
        sb.reset();
    }
    m_videoFrameGen = 0;
    m_slotUploadedGen = { 0, 0 };
}

} // namespace pathways
