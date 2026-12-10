#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "vulkan/Image.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "scene/EnvMapImportance.hpp"
#include <glm/glm.hpp>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

struct PreparedEnvMip {
    uint32_t width = 0;
    uint32_t height = 0;
    VkDeviceSize byteOffset = 0;
    std::vector<float> pixels;
};

struct EnvFloatBufferDeleter {
    void (*freeFn)(void*) = nullptr;
    void operator()(float* p) const noexcept {
        if (p && freeFn) freeFn(p);
    }
};
using EnvFloatBuffer = std::unique_ptr<float[], EnvFloatBufferDeleter>;

struct PreparedEnvCpuData {
    std::string cacheKey;
    uint32_t width = 0;
    uint32_t height = 0;
    VkDeviceSize totalStagingBytes = 0;
    std::vector<PreparedEnvMip> mips;
    EnvFloatBuffer externalLevel0;
    EnvImportanceTable importanceTable{};
    bool usedExplicitOrDome = false;
    bool valid = false;

    [[nodiscard]] const float* level0Data() const noexcept {
        return externalLevel0 ? externalLevel0.get()
                              : (mips.empty() ? nullptr : mips[0].pixels.data());
    }
};

class Texture {
public:
    Texture(VkDevice device, VmaAllocator allocator, std::unique_ptr<Image> image, VkSampler sampler,
            bool ownsSampler = true);
    ~Texture();

    Texture(const Texture&) = delete;
    Texture& operator=(const Texture&) = delete;

    Texture(Texture&& other) noexcept;
    Texture& operator=(Texture&& other) noexcept;

    VkImage getImage() const { return m_image ? m_image->getImage() : VK_NULL_HANDLE; }
    VkImageView getImageView() const { return m_image ? m_image->getImageView() : VK_NULL_HANDLE; }
    [[nodiscard]] Image* getImageObj() noexcept { return m_image.get(); }
    [[nodiscard]] const Image* getImageObj() const noexcept { return m_image.get(); }
    VkSampler getSampler() const { return m_sampler; }
    [[nodiscard]] bool ownsSampler() const noexcept { return m_ownsSampler; }
    VkDescriptorImageInfo getDescriptorInfo() const;

    uint32_t getWidth() const { return m_image ? m_image->getWidth() : 0; }
    uint32_t getHeight() const { return m_image ? m_image->getHeight() : 0; }

    void updatePixelsAsync(
        VkCommandBuffer cmd,
        Buffer& stagingBuffer,
        const void* pixels,
        size_t dataSize,
        bool waitPriorCompute = true,
        bool transferOnlyQueue = false
    );

    static std::unique_ptr<Texture> createFromPixels(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width, uint32_t height, VkFormat format, const void* pixels, size_t dataSize,
        bool isHdr = false, bool generateMips = false
    );

    /// Records texture upload into an active TransferManager batch using a deduplicated SamplerCache entry.
    static std::unique_ptr<Texture> createBatched(
        VkDevice device, VmaAllocator allocator,
        TransferManager& transfer, SamplerCache& samplers,
        uint32_t width, uint32_t height, VkFormat format, const void* pixels, size_t dataSize,
        bool isHdr = false, bool generateMips = false
    );

    /// Records a pre-mipped BCn block-compressed texture upload into an active TransferManager batch.
    static std::unique_ptr<Texture> createCompressedBatched(
        VkDevice device, VmaAllocator allocator,
        TransferManager& transfer, SamplerCache& samplers,
        uint32_t width, uint32_t height, VkFormat compressedFormat,
        const std::vector<MipUploadSlice>& mips
    );

    static std::unique_ptr<Texture> createDummyWhite(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
    );

    static std::unique_ptr<Texture> createDummyNormal(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
    );

    static std::unique_ptr<Texture> createBlueNoise64(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool
    );

    static std::unique_ptr<Texture> createFloatEnvFromPixels(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width, uint32_t height, const float* rgbaPixels,
        bool alreadySanitized = false
    );

    static std::unique_ptr<Texture> createProceduralHdrSky(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width = 512, uint32_t height = 256,
        EnvImportanceTable* outImportance = nullptr
    );

    static std::unique_ptr<Texture> createProceduralNightHdrSky(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width = 2048, uint32_t height = 1024,
        EnvImportanceTable* outImportance = nullptr
    );

    static std::unique_ptr<Texture> createProceduralDuskHdrSky(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width = 1024, uint32_t height = 512,
        EnvImportanceTable* outImportance = nullptr
    );

    static std::unique_ptr<Texture> createProceduralStudioHdrSky(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        uint32_t width = 1024, uint32_t height = 512,
        EnvImportanceTable* outImportance = nullptr
    );

    static std::unique_ptr<Texture> createProceduralSolidHdrSky(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        const glm::vec3& color, uint32_t width = 16, uint32_t height = 8,
        EnvImportanceTable* outImportance = nullptr
    );

    static std::unique_ptr<Texture> loadFromFile(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        const std::string& filepath
    );

    static std::string computeEnvironmentCacheKey(
        const std::string& hdriPath,
        const std::string& scenePath,
        const std::string& domeLightHdriPath = "",
        const glm::vec3& envTint = glm::vec3(1.0f),
        bool solidColorDome = false
    );

    static PreparedEnvCpuData prepareSceneEnvironmentCpu(
        const std::string& hdriPath,
        const std::string& scenePath,
        const std::string& domeLightHdriPath = "",
        const glm::vec3& envTint = glm::vec3(1.0f),
        bool solidColorDome = false
    );

    static std::unique_ptr<Texture> uploadPreparedEnvCpu(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        const PreparedEnvCpuData& prepared
    );

    static std::unique_ptr<Texture> createSceneEnvironmentMap(
        VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool pool,
        const std::string& hdriPath, const std::string& scenePath,
        const std::string& domeLightHdriPath = "",
        EnvImportanceTable* outImportance = nullptr,
        const glm::vec3& envTint = glm::vec3(1.0f),
        bool solidColorDome = false,
        bool* outUsedExplicitOrDome = nullptr
    );

private:
    void release();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    std::unique_ptr<Image> m_image;
    VkSampler m_sampler = VK_NULL_HANDLE;
    bool m_ownsSampler = true;
};

} // namespace pathways
