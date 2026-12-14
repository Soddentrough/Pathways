#pragma once

#include "rt/UpwaysV6Engine.hpp"

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

class Buffer;
class Image;

/**
 * Upways-Deck Lite INT8 ("GenSS-Deck-v2", 80,704 runtime params, 96,000 B DECK).
 * Pure Vulkan 1.3 + VK_KHR_shader_integer_dot_product (DP4a) + FP16 compute engine.
 * Requires zero VK_KHR_cooperative_matrix (runs natively on Steam Deck RDNA 2 Van Gogh and RDNA 3/4).
 */
class UpwaysDeckEngine {
public:
    static constexpr uint32_t MAX_QUERY_SLOTS = 2u;
    static constexpr uint32_t QUERIES_PER_SLOT = 5u;

    static constexpr uint32_t kDeckMagic       = 0x4B434544u; // "DECK"
    static constexpr uint32_t kDeckVersion     = 2u;
    static constexpr uint32_t kDeckHeaderBytes = 64u;
    static constexpr uint32_t kDeckQ8Bytes     = 75648u;
    static constexpr uint32_t kDeckFp32Bytes   = 20288u;
    static constexpr uint32_t kDeckTotalBytes  = 96000u;

    static constexpr uint32_t NUM_PW_LAYERS = 14u;
    static constexpr uint32_t NUM_DW_LAYERS = 7u;

    struct PwLayerSpec {
        const char* name;
        uint32_t inC, outC, actMode, inMode, outMode, c0, c1Stride;
        uint32_t outPwIdx;
        uint32_t w8Off, sbV4Off;
    };

    struct DwLayerSpec {
        const char* name;
        uint32_t channels, dwC, dilation, upAdd, outInt8;
        uint32_t targetPwIdx;
        uint32_t wV4Off, bV4Off;
    };

    UpwaysDeckEngine(
        VkDevice device,
        VkPhysicalDevice physicalDevice,
        VmaAllocator allocator,
        uint32_t inputWidth,
        uint32_t inputHeight,
        uint32_t outputWidth,
        uint32_t outputHeight,
        const std::vector<char>& prepSpv,
        const std::vector<char>& pwSpv,
        const std::vector<char>& dwSpv,
        const std::vector<char>& l0ResolveSpv,
        const std::vector<char>& s4HrResolveSpv,
        const std::string& weightsPath = "",
        bool enableSuperRes = false,
        VkFormat imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
        uint32_t outputFullHeight = 0u
    );
    ~UpwaysDeckEngine();

    UpwaysDeckEngine(const UpwaysDeckEngine&) = delete;
    UpwaysDeckEngine& operator=(const UpwaysDeckEngine&) = delete;

    void transitionInitialLayouts(VkCommandBuffer cmd);

    void resize(
        uint32_t inputWidth,
        uint32_t inputHeight,
        uint32_t outputWidth,
        uint32_t outputHeight,
        bool enableSuperRes,
        uint32_t outputFullHeight = 0u
    );

    void updateDescriptors(
        VkImageView mlIrradianceView,
        VkImageView mlPrimaryGuideView,
        VkImageView mlSurfaceMvView,
        VkImageView mlDiffHitDistView = VK_NULL_HANDLE,
        VkImageView mlSpecVmvView = VK_NULL_HANDLE,
        VkImageView mlSkipCompactView = VK_NULL_HANDLE
    );

    void setBandPackTargets(
        VkBuffer slot0Buffer,
        VkDeviceSize slot0Size,
        VkBuffer slot1Buffer = VK_NULL_HANDLE,
        VkDeviceSize slot1Size = 0u
    );

    void recordFrame(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        bool coupledWithExternalUpscaler = false,
        bool zeroResidualMode = false,
        float exposureScale = 1.0f,
        const UpwaysBandParams& band = {},
        const UpwaysCameraMotion& cameraMotion = {}
    );

    [[nodiscard]] Image* getOutputImage() const { return m_outputImage.get(); }
    [[nodiscard]] Image* getCleanRadLrImage() const { return m_cleanRadLr.get(); }
    [[nodiscard]] uint32_t getInputWidth() const { return m_inputWidth; }
    [[nodiscard]] uint32_t getInputHeight() const { return m_inputHeight; }
    [[nodiscard]] uint32_t getOutputWidth() const { return m_outputWidth; }
    [[nodiscard]] uint32_t getOutputHeight() const { return m_outputHeight; }
    [[nodiscard]] uint32_t getOutputFullHeight() const { return m_outputFullHeight; }
    [[nodiscard]] bool isSuperResEnabled() const { return m_enableSuperRes; }
    [[nodiscard]] bool isHistoryValid() const { return m_historyValid; }
    [[nodiscard]] bool isInitialized() const {
        if (m_prepPipeline == VK_NULL_HANDLE || m_l0ResPipeline == VK_NULL_HANDLE || m_s4HrPipeline == VK_NULL_HANDLE) {
            return false;
        }
        for (VkPipeline p : m_pwPipelines) {
            if (p == VK_NULL_HANDLE) return false;
        }
        for (VkPipeline p : m_dwPipelines) {
            if (p == VK_NULL_HANDLE) return false;
        }
        return true;
    }
    [[nodiscard]] const UpwaysPassTimings& getLastPassTimings() const { return m_lastTimings; }

private:
    void initLayerTable();
    void initWeights(const std::string& weightsPath);
    void initRenderResources(uint32_t slotMask);
    void initDisplayResources();
    void ensureActiveSlotSized();
    void refreshDescriptors();

    void createDescriptorSetLayouts();
    void allocateDescriptorSets();
    VkShaderModule createShaderModule(const std::vector<char>& code);
    void createPipelines(
        const std::vector<char>& prepSpv,
        const std::vector<char>& pwSpv,
        const std::vector<char>& dwSpv,
        const std::vector<char>& l0ResolveSpv,
        const std::vector<char>& s4HrResolveSpv
    );
    void collectQueryResults(uint32_t targetSlot, bool waitForResult);

    VkDevice         m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physDevice = VK_NULL_HANDLE;
    VmaAllocator     m_allocator = VK_NULL_HANDLE;

    uint32_t m_inputWidth = 1u;
    uint32_t m_inputHeight = 1u;
    uint32_t m_outputWidth = 1u;
    uint32_t m_outputHeight = 1u;
    uint32_t m_outputFullHeight = 1u;
    bool     m_enableSuperRes = false;
    VkFormat m_imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

    uint32_t m_w1 = 1u, m_h1 = 1u;
    uint32_t m_w2 = 1u, m_h2 = 1u;
    uint32_t m_w3 = 1u, m_h3 = 1u;
    uint32_t m_w4 = 1u, m_h4 = 1u;

    bool m_hasSubgroupSizeControl = false;
    bool m_hasComputeFullSubgroups = false;
    bool m_canRequireWave32 = false;
    bool m_useSubgroupQuadPrep = false;

    uint32_t                m_pingPongIndex = 0u;
    bool                    m_historyValid = false;
    bool                    m_hrTransitioned = false;
    bool                    m_transientsTransitioned = false;
    bool                    m_initialLayoutsTransitioned = false;
    std::array<bool, 2>     m_lrSlotTransitioned = { false, false };
    std::array<uint32_t, 2> m_slotWidth = { 0u, 0u };
    std::array<uint32_t, 2> m_slotHeight = { 0u, 0u };

    std::array<PwLayerSpec, NUM_PW_LAYERS> m_pwSpecs{};
    std::array<DwLayerSpec, NUM_DW_LAYERS> m_dwSpecs{};

    // Weights (75,648 B packed int8 + 20,224 B fp32)
    std::unique_ptr<Buffer> m_w8Buf;
    std::unique_ptr<Buffer> m_w32Buf;

    // Ping-pong & transient images
    std::array<std::unique_ptr<Image>, 2> m_accDiffL0;
    std::array<std::unique_ptr<Image>, 2> m_accSpecL0;
    std::array<std::unique_ptr<Image>, 2> m_geomL0;
    std::unique_ptr<Image>                m_l0Pack0;
    std::unique_ptr<Image>                m_l0Pack1;
    std::unique_ptr<Image>                m_dzDnL0;
    std::unique_ptr<Image>                m_lrMeta;
    std::unique_ptr<Image>                m_mvValL2;
    std::unique_ptr<Image>                m_cleanRadLr;
    std::array<std::unique_ptr<Image>, 2> m_colorHr;
    std::unique_ptr<Image>                m_outputImage;

    VkSampler m_linearSampler = VK_NULL_HANDLE;

    // Dummy fallbacks & mGPU band pack targets
    std::unique_ptr<Image>      m_dummyR32uiImage;
    std::unique_ptr<Image>      m_dummyRg32uiImage;
    std::unique_ptr<Image>      m_dummyRgba32uiImage;
    std::unique_ptr<Image>      m_dummyR8Image;
    std::unique_ptr<Buffer>     m_dummyBandPackBuffer;
    std::array<VkBuffer, 2>     m_bandPackBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_bandPackSize = { 0u, 0u };

    // Backbone SSBO workspace
    std::unique_ptr<Buffer>               m_featInL2;
    std::unique_ptr<Buffer>               m_skipCoarseL2;
    std::unique_ptr<Buffer>               m_fineL1;
    std::unique_ptr<Buffer>               m_srGuide;
    std::array<std::unique_ptr<Buffer>, 2> m_latL3;
    std::unique_ptr<Buffer>               m_actA;
    std::unique_ptr<Buffer>               m_actB;
    std::unique_ptr<Buffer>               m_actC;
    std::unique_ptr<Buffer>               m_actD;
    std::unique_ptr<Buffer>               m_actE;
    std::unique_ptr<Buffer>               m_actF;

    // Cached external G-buffer views
    VkImageView m_cachedMlIrradianceView = VK_NULL_HANDLE;
    VkImageView m_cachedMlPrimaryGuideView = VK_NULL_HANDLE;
    VkImageView m_cachedMlSurfaceMvView = VK_NULL_HANDLE;
    VkImageView m_cachedMlDiffHitDistView = VK_NULL_HANDLE;
    VkImageView m_cachedMlSpecVmvView = VK_NULL_HANDLE;
    VkImageView m_cachedMlSkipCompactView = VK_NULL_HANDLE;

    // Descriptors & pipelines
    VkDescriptorPool      m_descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_prepDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_pwDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_dwDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_l0ResDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s4HrDescLayout = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, 2>                          m_prepDescSets{};
    std::array<std::array<VkDescriptorSet, NUM_PW_LAYERS>, 2> m_pwDescSets{};
    std::array<std::array<VkDescriptorSet, NUM_DW_LAYERS>, 2> m_dwDescSets{};
    std::array<std::array<VkDescriptorSet, 2>, 2>           m_l0ResDescSets{}; // [curr][pack]
    std::array<std::array<VkDescriptorSet, 2>, 2>           m_s4HrDescSets{};  // [curr][pack]

    VkPipelineCache  m_pipelineCache = VK_NULL_HANDLE;
    VkPipelineLayout m_prepPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_pwPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_dwPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_l0ResPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s4HrPipeLayout = VK_NULL_HANDLE;

    VkPipeline                               m_prepPipeline = VK_NULL_HANDLE;
    std::array<VkPipeline, NUM_PW_LAYERS>    m_pwPipelines{};
    std::array<VkPipeline, NUM_DW_LAYERS>    m_dwPipelines{};
    VkPipeline                               m_l0ResPipeline = VK_NULL_HANDLE;
    VkPipeline                               m_s4HrPipeline = VK_NULL_HANDLE;

    // Timestamps
    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float       m_timestampPeriodNs = 1.0f;
    uint32_t    m_querySlot = 0u;
    std::array<bool, MAX_QUERY_SLOTS> m_querySlotSubmitted = { false, false };
    UpwaysPassTimings m_lastTimings{};
};

} // namespace pathways
