#pragma once

#include "video/VideoDecoder.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Texture.hpp"
#include "scene/ProceduralScene.hpp"

#include <memory>
#include <array>
#include <cstdint>
#include <string>
#include <vector>
#include <vulkan/vulkan.h>

namespace pathways {

class VulkanContext;
class SamplerCache;

class VideoBillboardManager {
public:
    static constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 2;

    VideoBillboardManager() = default;
    ~VideoBillboardManager();

    VideoBillboardManager(const VideoBillboardManager&) = delete;
    VideoBillboardManager& operator=(const VideoBillboardManager&) = delete;

    /// Initializes video decoder if the scene contains holographic video billboards.
    /// Allocates per-frame staging buffers, double-buffered textures, and async transfer sync.
    void init(const std::string& scenePath, const SceneData& sceneData,
              VulkanContext* context, SamplerCache* samplerCache);

    /// Advances video playback by dt (in seconds) if video is active.
    void update(float dt);

    /// Checks if a new video frame has been decoded and is ready for GPU transfer.
    bool hasNewFrame() const;

    /// Checks if video decoder is open and ready.
    bool isOpen() const;

    /// Returns true when async dedicated transfer queue uploads are active.
    bool usesDedicatedTransferQueue() const { return m_useDedicatedTransferQueue; }

    /// Returns the per-frame double-buffered texture for frameSlot, or nullptr if inactive.
    Texture* getTexture(uint32_t frameSlot) const {
        return (frameSlot < MAX_FRAMES_IN_FLIGHT) ? m_videoTextures[frameSlot].get() : nullptr;
    }

    /// Submits an asynchronous transfer-queue upload for frameSlot if needed.
    /// Populates waitInfoOut (timeline semaphore wait on COMPUTE_SHADER_BIT) and returns true if submitted.
    bool submitAsyncUpload(uint32_t frameSlot, VkSemaphoreSubmitInfo& waitInfoOut);

    /// Uploads decoded frame pixels inline on cmd to frameSlot's texture (or explicit targetTexture).
    void uploadFrame(VkCommandBuffer cmd, uint32_t frameSlot, Texture* targetTexture = nullptr);

    /// Cleans up resources.
    void reset();

    VideoDecoder* getDecoder() const { return m_videoDecoder.get(); }

private:
    bool needsSlotUpload(uint32_t frameSlot) const;

    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_uploadQueue = VK_NULL_HANDLE;
    uint32_t m_uploadQueueFamily = VK_QUEUE_FAMILY_IGNORED;
    bool m_useDedicatedTransferQueue = false;

    VkCommandPool m_uploadPool = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, MAX_FRAMES_IN_FLIGHT> m_uploadCmds = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkSemaphore m_uploadTimelineSem = VK_NULL_HANDLE;
    uint64_t m_uploadTimelineValue = 0;
    std::array<uint64_t, MAX_FRAMES_IN_FLIGHT> m_slotTimelineValues = { 0, 0 };

    std::unique_ptr<VideoDecoder> m_videoDecoder;
    std::array<std::unique_ptr<Buffer>, MAX_FRAMES_IN_FLIGHT> m_videoStagingBuffers;
    std::array<std::unique_ptr<Texture>, MAX_FRAMES_IN_FLIGHT> m_videoTextures;

    uint64_t m_videoFrameGen = 0;
    std::array<uint64_t, MAX_FRAMES_IN_FLIGHT> m_slotUploadedGen = { 0, 0 };
};

} // namespace pathways
