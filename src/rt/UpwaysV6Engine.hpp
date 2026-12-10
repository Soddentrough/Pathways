#pragma once

#include "rt/UpwaysPipeline.hpp"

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

inline constexpr uint32_t UPWAYS_V6_FLAG_RESET_HISTORY   = 1u;
inline constexpr uint32_t UPWAYS_V6_FLAG_ENABLE_SUPERRES = 2u;
inline constexpr uint32_t UPWAYS_V6_FLAG_TWO_STEP_MID    = 4u;
inline constexpr uint32_t UPWAYS_V6_FLAG_FUSED_BAND_PACK = 8u;

struct alignas(16) UpwaysV6PushConstants {
    uint32_t  lrWidth = 0u;
    uint32_t  lrHeight = 0u;
    uint32_t  hrWidth = 0u;
    uint32_t  hrHeight = 0u;
    float     jitterX = 0.0f;
    float     jitterY = 0.0f;
    uint32_t  frameIndex = 0u;
    uint32_t  flags = 0u;
    uint32_t  inW = 0u;
    uint32_t  inH = 0u;
    uint32_t  outW = 0u;
    uint32_t  outH = 0u;
    uint32_t  off0 = 0u;
    uint32_t  off1 = 0u;
    uint32_t  bandLrY0 = 0u;
    uint32_t  bandHrY0 = 0u;
    uint32_t  fullLrHeight = 0u;
    uint32_t  fullHrHeight = 0u;
    uint32_t  keepHrYStart = 0u;
    uint32_t  keepHrYEnd = 0u;
    glm::vec4 prevToCurrViewQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 currToPrevTransView{ 0.0f, 0.0f, 0.0f, 0.5f };
    glm::vec4 camMotionParams{ 1.0f, 0.0f, 0.0f, 0.0f };
};
static_assert(sizeof(UpwaysV6PushConstants) == 128, "UpwaysV6PushConstants must be 128 bytes");

struct UpwaysV6Dims {
    uint32_t w0 = 1u, h0 = 1u;
    uint32_t w1 = 1u, h1 = 1u;
    uint32_t l2Downshift = 0u;
    uint32_t w2 = 1u, h2 = 1u;
    uint32_t w3 = 1u, h3 = 1u;
    uint32_t s3Downshift = 0u;
    uint32_t w3p = 1u, h3p = 1u;
    uint32_t w4 = 1u, h4 = 1u;
};

[[nodiscard]] constexpr UpwaysV6Dims computeUpwaysV6Dims(uint32_t lrW, uint32_t lrH) noexcept {
    UpwaysV6Dims d{};
    d.w0 = (lrW > 0u) ? lrW : 1u;
    d.h0 = (lrH > 0u) ? lrH : 1u;
    d.l2Downshift = (d.w0 > 2880u || d.h0 > 1620u) ? 1u : 0u;
    d.w1 = (d.w0 + 1u) >> 1u;
    d.h1 = (d.h0 + 1u) >> 1u;
    const uint32_t w2Nat = (d.w1 + 1u) >> 1u;
    const uint32_t h2Nat = (d.h1 + 1u) >> 1u;
    d.w2 = d.l2Downshift ? ((w2Nat + 1u) >> 1u) : w2Nat;
    d.h2 = d.l2Downshift ? ((h2Nat + 1u) >> 1u) : h2Nat;
    d.w3 = (d.w2 + 1u) >> 1u;
    d.h3 = (d.h2 + 1u) >> 1u;
    if (d.w3 > 320u || d.h3 > 180u) {
        d.s3Downshift = 2u;
    } else if (d.w3 > 160u || d.h3 > 90u) {
        d.s3Downshift = 1u;
    } else {
        d.s3Downshift = 0u;
    }
    const uint32_t factor = 1u << d.s3Downshift;
    d.w3p = (d.w3 + factor - 1u) / factor;
    d.h3p = (d.h3 + factor - 1u) / factor;
    d.w4 = (d.w3p + 1u) >> 1u;
    d.h4 = (d.h3p + 1u) >> 1u;
    return d;
}

/**
 * Upways v6.3 ("GenSS-RT-v6.3", 738,340 params, 862,992 B FP8/INT8)
 * Pure Wave32 Cooperative Matrix WMMA + Sana Linear-Attention Flow Spatiotemporal Denoiser & SR Engine.
 */
class UpwaysV6Engine {
public:
    static constexpr uint32_t MAX_QUERY_SLOTS = 2u;
    static constexpr uint32_t QUERIES_PER_SLOT = 5u;

    static constexpr uint32_t NUM_S1_STAGES = 3u;
    static constexpr uint32_t NUM_S2_ENC_STAGES = 2u;
    static constexpr uint32_t NUM_S3_FLOW_STAGES = 6u;
    static constexpr uint32_t NUM_S2_DEC_STAGES = 2u;
    static constexpr uint32_t NUM_ACT_POOL_SLOTS = 12u;

    UpwaysV6Engine(
        VkDevice device,
        VkPhysicalDevice physicalDevice,
        VmaAllocator allocator,
        uint32_t inputWidth,
        uint32_t inputHeight,
        uint32_t outputWidth,
        uint32_t outputHeight,
        const std::vector<char>& prepSpv,
        const std::vector<char>& s1IllumSpv,
        const std::vector<char>& s2EncSpv,
        const std::vector<char>& s3SanaFlowSpv,
        const std::vector<char>& s2DecSpv,
        const std::vector<char>& s2HeadSpv,
        const std::vector<char>& l0ResolveSpv,
        const std::vector<char>& s4HrResolveSpv,
        const std::string& weightsPath = "",
        bool enableSuperRes = false,
        VkFormat imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
        UpwaysComputePrecision precision = UpwaysComputePrecision::Fp8,
        uint32_t outputFullHeight = 0u
    );
    ~UpwaysV6Engine();

    UpwaysV6Engine(const UpwaysV6Engine&) = delete;
    UpwaysV6Engine& operator=(const UpwaysV6Engine&) = delete;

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
    [[nodiscard]] UpwaysComputePrecision getPrecision() const { return m_precision; }
    [[nodiscard]] bool isInitialized() const {
        return m_prepPipelines[0] != VK_NULL_HANDLE &&
               m_prepPipelines[1] != VK_NULL_HANDLE &&
               m_s1Pipelines[0] != VK_NULL_HANDLE &&
               m_s2EncPipelines[0] != VK_NULL_HANDLE &&
               m_s3FlowPipelines[0] != VK_NULL_HANDLE &&
               m_s2DecPipelines[0] != VK_NULL_HANDLE &&
               m_s2HeadPipeline != VK_NULL_HANDLE &&
               m_l0ResPipeline != VK_NULL_HANDLE &&
               m_s4HrPipeline != VK_NULL_HANDLE;
    }
    [[nodiscard]] const UpwaysPassTimings& getLastPassTimings() const { return m_lastTimings; }

private:
    struct AdaLnTable {
        std::array<float, 64u * 16u> fc1W{};
        std::array<float, 64u> fc1B{};
        std::array<float, 1152u * 64u> fc2W{};
        std::array<float, 1152u> fc2B{};
        std::array<float, 2u * 1152u> blkBias{};

        void loadFromFp16Bytes(const uint8_t* ptr);
        [[nodiscard]] std::vector<float> evaluateMods(float t, float log2Sx, float log2Sy, float jx, float jy) const;
    };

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
        const std::vector<char>& s1IllumSpv,
        const std::vector<char>& s2EncSpv,
        const std::vector<char>& s3SanaFlowSpv,
        const std::vector<char>& s2DecSpv,
        const std::vector<char>& s2HeadSpv,
        const std::vector<char>& l0ResolveSpv,
        const std::vector<char>& s4HrResolveSpv
    );
    void collectQueryResults(uint32_t targetSlot, bool waitForResult);

    VkDevice               m_device = VK_NULL_HANDLE;
    VkPhysicalDevice       m_physDevice = VK_NULL_HANDLE;
    VmaAllocator           m_allocator = VK_NULL_HANDLE;

    uint32_t               m_inputWidth = 1u;
    uint32_t               m_inputHeight = 1u;
    uint32_t               m_outputWidth = 1u;
    uint32_t               m_outputHeight = 1u;
    uint32_t               m_outputFullHeight = 1u;
    bool                   m_enableSuperRes = false;
    UpwaysComputePrecision m_precision = UpwaysComputePrecision::Fp8;
    VkFormat               m_imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    UpwaysV6Dims           m_dims{};

    bool                   m_hasSubgroupSizeControl = false;
    bool                   m_hasComputeFullSubgroups = false;

    uint32_t                m_pingPongIndex = 0u;
    bool                    m_historyValid = false;
    bool                    m_hrTransitioned = false;
    bool                    m_transientsTransitioned = false;
    bool                    m_initialLayoutsTransitioned = false;
    std::array<bool, 2>     m_lrSlotTransitioned = { false, false };
    std::array<uint32_t, 2> m_slotWidth = { 0u, 0u };
    std::array<uint32_t, 2> m_slotHeight = { 0u, 0u };

    // Weights (862,992 B total across 9 device SSBOs + CPU AdaLnTable)
    std::unique_ptr<Buffer> m_w8S1;
    std::unique_ptr<Buffer> m_w8S2Enc;
    std::unique_ptr<Buffer> m_w8S2Dec;
    std::unique_ptr<Buffer> m_w8S3;
    std::unique_ptr<Buffer> m_w32S1;
    std::unique_ptr<Buffer> m_w32S2Enc;
    std::unique_ptr<Buffer> m_w32S2Dec;
    std::unique_ptr<Buffer> m_w32S3;
    std::unique_ptr<Buffer> m_w32S4;
    AdaLnTable              m_adaTable{};

    // L0, L1, L2 & HR Images (all RGBA16F except m_lrMeta RG32UI & m_remodL0 RGBA32UI)
    std::array<std::unique_ptr<Image>, 2> m_accDiffL0;
    std::array<std::unique_ptr<Image>, 2> m_accSpecL0;
    std::array<std::unique_ptr<Image>, 2> m_geomL0;
    std::array<std::unique_ptr<Image>, 2> m_momentsL0;
    std::unique_ptr<Image>                m_remodL0;
    std::unique_ptr<Image>                m_geomL1;
    std::unique_ptr<Image>                m_mvValL1;
    std::unique_ptr<Image>                m_geomL2;
    std::unique_ptr<Image>                m_cleanRadLr;
    std::unique_ptr<Image>                m_lrMeta;
    std::array<std::unique_ptr<Image>, 2> m_colorHr;
    std::unique_ptr<Image>                m_outputImage;

    // Linear sampler for Stage 0 Prep, Stage 2 Encoders, L0 Resolve & Stage 4 HR Resolve
    VkSampler m_linearSampler = VK_NULL_HANDLE;

    // Dummy 1x1 fallbacks & mGPU band pack targets
    std::unique_ptr<Image>      m_dummyRgba16fImage;
    std::unique_ptr<Image>      m_dummyR32uiImage;
    std::unique_ptr<Image>      m_dummyRg32uiImage;
    std::unique_ptr<Image>      m_dummyRgba32uiImage;
    std::unique_ptr<Image>      m_dummyR8Image;
    std::unique_ptr<Buffer>     m_dummyBandPackBuffer;
    std::array<VkBuffer, 2>     m_bandPackBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_bandPackSize = { 0u, 0u };

    // Intermediate SSBOs
    std::array<std::unique_ptr<Buffer>, 2>                m_adaBuf;
    std::unique_ptr<Buffer>                               m_kvPartBuf;
    std::unique_ptr<Buffer>                               m_kvGlobBuf;
    std::array<std::unique_ptr<Buffer>, 2>                m_x1PrevBuf;
    std::array<std::unique_ptr<Buffer>, NUM_ACT_POOL_SLOTS> m_actPool;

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
    VkDescriptorSetLayout m_s1DescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s2EncDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s3FlowDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s2DecDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s2HeadDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_l0ResDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_s4HrDescLayout = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, 2>                    m_prepDescSets{};
    std::array<VkDescriptorSet, NUM_S1_STAGES>        m_s1DescSets{};
    VkDescriptorSet                                   m_s2Enc0DescSet = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2>                    m_s2Enc1DescSets{};
    std::array<std::array<VkDescriptorSet, 5>, 2>     m_s3FlowDescSets{}; // [curr][stageSlot]
    std::array<VkDescriptorSet, 2>                    m_s2Dec0DescSets{};
    VkDescriptorSet                                   m_s2Dec1DescSet = VK_NULL_HANDLE;
    VkDescriptorSet                                   m_s2HeadDescSet = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, 2>, 2>     m_l0ResDescSets{};  // [curr][pack]
    std::array<std::array<VkDescriptorSet, 2>, 2>     m_s4HrDescSets{};   // [curr][pack]

    VkPipelineCache  m_pipelineCache = VK_NULL_HANDLE;
    VkPipelineLayout m_prepPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s1PipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s2EncPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s3FlowPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s2DecPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s2HeadPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_l0ResPipeLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_s4HrPipeLayout = VK_NULL_HANDLE;

    std::array<VkPipeline, 2>                      m_prepPipelines{};
    std::array<VkPipeline, NUM_S1_STAGES>          m_s1Pipelines{};
    std::array<VkPipeline, NUM_S2_ENC_STAGES>      m_s2EncPipelines{};
    std::array<VkPipeline, NUM_S3_FLOW_STAGES>     m_s3FlowPipelines{};
    std::array<VkPipeline, NUM_S2_DEC_STAGES>      m_s2DecPipelines{};
    VkPipeline                                     m_s2HeadPipeline = VK_NULL_HANDLE;
    VkPipeline                                     m_l0ResPipeline = VK_NULL_HANDLE;
    VkPipeline                                     m_s4HrPipeline = VK_NULL_HANDLE;

    // Timestamps
    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float       m_timestampPeriodNs = 1.0f;
    uint32_t    m_querySlot = 0u;
    std::array<bool, MAX_QUERY_SLOTS> m_querySlotSubmitted = { false, false };
    UpwaysPassTimings m_lastTimings{};
};

} // namespace pathways
