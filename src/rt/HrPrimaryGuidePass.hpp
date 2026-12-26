#pragma once

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

class Image;

/**
 * @brief Standalone native-HR primary + deterministic PSR guide pass (Upways V8 Exp 11+).
 *        Reuses WavefrontPipeline Set 0 (scene) & Set 1 (bindless textures) and writes Set 2
 *        (uHrPrimaryGuide RGBA32UI, uHrSurfaceMv R32UI, uHrSkip R32UI) at display resolution.
 */
class HrPrimaryGuidePass {
public:
    HrPrimaryGuidePass(
        VkDevice device,
        VmaAllocator allocator,
        VkDescriptorSetLayout sceneSetLayout,
        VkDescriptorSetLayout bindlessSetLayout,
        const std::vector<char>& spvCode,
        const std::vector<char>& spvAlphaCode = {}
    );
    ~HrPrimaryGuidePass();

    HrPrimaryGuidePass(const HrPrimaryGuidePass&) = delete;
    HrPrimaryGuidePass& operator=(const HrPrimaryGuidePass&) = delete;

    void ensureSize(uint32_t width, uint32_t height);

    void record(
        VkCommandBuffer cmd,
        VkDescriptorSet sceneSet,
        VkDescriptorSet bindlessSet,
        uint32_t width,
        uint32_t height,
        uint32_t numMaterials,
        uint32_t hasEnvMap,
        float envMapIntensity,
        uint32_t deltaUnroll,
        bool hasAlphaMask
    );

    [[nodiscard]] double readLastDispatchMs(double timestampPeriodNs) const;

    [[nodiscard]] Image* getPrimaryGuideImage() const { return m_primaryGuide.get(); }
    [[nodiscard]] Image* getSurfaceMvImage() const { return m_surfaceMv.get(); }
    [[nodiscard]] Image* getSkipImage() const { return m_skip.get(); }
    [[nodiscard]] uint32_t getWidth() const { return m_width; }
    [[nodiscard]] uint32_t getHeight() const { return m_height; }

private:
    void updateDescriptors();
    VkPipeline createPipeline(const std::vector<char>& code);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    uint32_t m_width = 0u;
    uint32_t m_height = 0u;

    VkDescriptorSetLayout m_outSetLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSet m_outSet = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;
    VkPipeline m_pipelineAlpha = VK_NULL_HANDLE;
    VkQueryPool m_queryPool = VK_NULL_HANDLE;

    std::unique_ptr<Image> m_primaryGuide;
    std::unique_ptr<Image> m_surfaceMv;
    std::unique_ptr<Image> m_skip;
};

} // namespace pathways
