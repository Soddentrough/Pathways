#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <memory>
#include <vector>
#include <string>
#include <array>

#include "rt/IUpscaler.hpp"
#include "vulkan/Image.hpp"
#include "core/Config.hpp"

namespace pathways {

struct FfxSdkPrepPushConstants {
    uint32_t renderWidth;
    uint32_t renderHeight;
    float sampleScale;
    float rawSampleScale;
    float nearZ;
    float jitterDeltaX;   // currJitterX - prevJitterX in render pixels
    float jitterDeltaY;   // currJitterY - prevJitterY in render pixels
    uint32_t totalSamples;
    uint32_t flags;       // bit 0: resetHistory, bit 1: cameraMoved, bit 2: inputIsDenoised, bit 3: hasSeparateRaw, bit 4: isUpscaling, bit 5: hasCompactMl
    float currToPrevQuatX;
    float currToPrevQuatY;
    float currToPrevQuatZ;
    float currToPrevQuatW;
};

class FsrUpscaler : public IUpscaler {
public:
    FsrUpscaler(
        VkDevice device,
        VkPhysicalDevice physicalDevice,
        VmaAllocator allocator,
        uint32_t renderWidth,
        uint32_t renderHeight,
        uint32_t displayWidth,
        uint32_t displayHeight,
        const std::vector<char>& sdkPrepSpv,
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT,
        const std::string& instanceName = "GPU 0 Primary Viewport",
        FsrVersion targetVersion = FsrVersion::Auto,
        VkPipelineCache pipelineCache = VK_NULL_HANDLE
    );
    ~FsrUpscaler() override;

    FsrUpscaler(const FsrUpscaler&) = delete;
    FsrUpscaler& operator=(const FsrUpscaler&) = delete;

    void resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH) override;
    void recordUpscale(const UpscalerDispatchDesc& desc) override;

    UpscalerMode getMode() const override { return UpscalerMode::FSR; }
    const char* getName() const override { return "AMD FidelityFX Super Resolution"; }
    bool isTemporal() const override { return true; }

    FsrVersion getTargetVersion() const { return m_targetVersion; }
    void setTargetVersion(FsrVersion version);
    FsrVersion getActiveVersion() const { return m_activeVersion; }
    bool isHardwareMlSupported() const { return m_hwMlSupported; }
    bool isFsr3Supported() const { return m_sdkFsr3Supported; }
    bool isFsr4Supported() const { return m_sdkFsr4Supported; }
    bool isUsingSdkProvider() const { return m_ffxContext != nullptr; }
    const char* getActiveVersionName() const;
    uint64_t getVramUsageBytes() const { return m_vramUsageBytes; }

    struct FsrPassTimings {
        double prepMs = 0.0;
        double upscaleMs = 0.0;
        double totalMs = 0.0;
        bool valid = false;
    };
    void collectQueryResultsForSlot(uint32_t slot, bool waitForResult = false);
    [[nodiscard]] const FsrPassTimings& getLastPassTimings() const { return m_lastTimings; }

    Image* getOutputImage() const { return m_sharpenedImage.get(); }
    uint32_t getRenderWidth() const { return m_renderWidth; }
    uint32_t getRenderHeight() const { return m_renderHeight; }
    uint32_t getDisplayWidth() const { return m_displayWidth; }
    uint32_t getDisplayHeight() const { return m_displayHeight; }

private:
    void probeHardwareCapabilities();
    void resolveActiveVersion();
    void initFfxSdkContext();
    void destroyFfxSdkContext();
    void initImages();
    void createDescriptorSetLayouts();
    void allocateDescriptorSets();
    void updateDescriptorSets(uint32_t slot, VkImageView inputColorView, VkImageView rawColorView, VkImageView motionVectorsView, VkImageView depthView,
                              VkImageView mlPrimaryGuideView = VK_NULL_HANDLE, VkImageView mlSpecVmvView = VK_NULL_HANDLE);
    void createPipelines(const std::vector<char>& sdkPrepSpv);
    VkShaderModule createShaderModule(const std::vector<char>& code);

    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physDevice = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;
    uint32_t m_renderWidth = 0;
    uint32_t m_renderHeight = 0;
    uint32_t m_displayWidth = 0;
    uint32_t m_displayHeight = 0;
    VkFormat m_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    FsrVersion m_targetVersion = FsrVersion::Auto;
    FsrVersion m_activeVersion = FsrVersion::Fsr3;
    bool m_hwMlSupported = false;
    void* m_ffxContext = nullptr;
    bool m_sdkFsr3Supported = false;
    bool m_sdkFsr4Supported = false;
    uint64_t m_providerVersionId = 0;
    std::string m_providerVersionName;
    std::string m_activeVersionLabel;
    uint64_t m_vramUsageBytes = 0;
    uint64_t m_requiredFfxResources = 0;

    std::unique_ptr<Image> m_sharpenedImage;
    std::unique_ptr<Image> m_sdkColorInput;
    std::unique_ptr<Image> m_sdkDepthInput;
    std::unique_ptr<Image> m_sdkMotionVectorsInput;
    std::unique_ptr<Image> m_sdkReactiveInput;
    std::unique_ptr<Image> m_sdkTransparencyInput;
    std::unique_ptr<Image> m_dummyMlPrimaryGuide;
    std::unique_ptr<Image> m_dummyMlSpecVmv;
    std::unique_ptr<Image> m_linearColorHistory[2];
    std::unique_ptr<Image> m_linearGuideHistory[2];
    bool m_historyValid = false;
    bool m_historyImagesInitialized = false;
    uint32_t m_historyParity = 0;

    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_sdkPrepDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_sdkPrepPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_sdkPrepPipeline = VK_NULL_HANDLE;
    VkDescriptorSet m_sdkPrepDescSets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };

    VkImageView m_lastBoundInputViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkImageView m_lastBoundRawViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkImageView m_lastBoundMvViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkImageView m_lastBoundDepthViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkImageView m_lastBoundMlPrimaryViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkImageView m_lastBoundMlSpecVmvViews[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::string m_instanceName = "GPU 0 Primary Viewport";

    static constexpr uint32_t MAX_QUERY_SLOTS = 2u;
    static constexpr uint32_t QUERIES_PER_SLOT = 4u;
    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    double m_timestampPeriodNs = 1.0;
    std::array<uint32_t, MAX_QUERY_SLOTS> m_querySlotMask{ 0u, 0u };
    FsrPassTimings m_lastTimings{};
};

using Fsr3Upscaler = FsrUpscaler;

} // namespace pathways
