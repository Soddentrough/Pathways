#pragma once

#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "core/Config.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

class PostProcessPipeline;

struct ReblurBandParams {
    uint32_t bandY0 = 0;        // Full-frame Y offset of band row 0 (0 in full-frame mode)
    uint32_t fullHeight = 0;    // Full-frame height (0 -> defaults to m_height)
    uint32_t keepYStart = 0;    // Band-local first row to pack into RGB9E5 BandPackOut
    uint32_t keepYEnd = 0;      // Band-local exclusive end row to pack (0 = disabled)
    bool     fusedBandPack = false;
    uint32_t bandPackSlot = 0;  // Double-buffered pack slot (0 or 1)
};

/**
 * ReBLUR v2 Compact 3-Dispatch Zero-Smear Analytical Spatiotemporal Denoiser:
 *   Dispatch 1: reblur_temporal.comp       -> fused compact 41 B/px ML unpack + preblur (demod, AREA_3X3 HitT,
 *                                             max-trimmed firefly diffusion) + unbiased temporal accumulation
 *                                             with Welford EMA variance & curved-mirror VMV
 *   Dispatch 2: reblur_history_fix.comp    -> subgroupAll settled fused pre-unpacked LDS s=1 A-Trous + N<3
 *                                             tightened (2,1) disocclusion fix with LDS-seeded lum edge-stopper
 *   Dispatch 3: reblur_atrous_resolve.comp -> fused 20x20 LDS isotropic 3x3 s=2 A-Trous + subgroup-gated
 *                                             axial (+) s=4 wide polish + crisp albedo remodulation resolve
 */
class ReblurDenoiserPipeline {
public:
    static constexpr uint32_t MAX_FRAMES_IN_FLIGHT = 2;
    // Retained as 6 for TelemetryReporter / GuiManager compatibility:
    // [0]=0.0 (fused preblur), [1]=temporal(fused), [2]=historyFix(s=1),
    // [3]=atrous_resolve(s=2_3x3+s=4_axial+resolve), [4]=0.0 (fused resolve), [5]=total
    static constexpr uint32_t NUM_PASSES = 6;

    struct CameraMatrices {
        glm::mat4 view{1.0f};
        glm::mat4 prevView{1.0f};
        glm::mat4 viewInverse{1.0f};
        glm::mat4 prevViewInverse{1.0f};
        glm::vec2 currJitterUv{0.0f};
        glm::vec2 prevJitterUv{0.0f};
        float tanHalfFovY = 0.41421356f;
        float aspectRatio = 16.0f / 9.0f;
        float prevTanHalfFovY = 0.41421356f;
        float prevAspectRatio = 16.0f / 9.0f;
        bool upscalerCoupled = false;
    };

    struct CameraUboData {
        glm::mat4 viewToWorld{1.0f};
        glm::mat4 prevViewToWorld{1.0f};
        glm::mat4 currViewToPrevView{1.0f};
        glm::vec2 currJitterUv{0.0f};
        glm::vec2 prevJitterUv{0.0f};
        float tanHalfFovY = 0.41421356f;
        float aspectRatio = 16.0f / 9.0f;
        float prevTanHalfFovY = 0.41421356f;
        float prevAspectRatio = 16.0f / 9.0f;
    };
    static_assert(sizeof(CameraUboData) == 224, "CameraUboData must match std140 224-byte ReblurCameraUBO");
    static_assert(offsetof(CameraUboData, prevViewToWorld) == 64, "prevViewToWorld offset mismatch");
    static_assert(offsetof(CameraUboData, currViewToPrevView) == 128, "currViewToPrevView offset mismatch");
    static_assert(offsetof(CameraUboData, currJitterUv) == 192, "currJitterUv offset mismatch");
    static_assert(offsetof(CameraUboData, tanHalfFovY) == 208, "tanHalfFovY offset mismatch");

    using ReblurBandParams = pathways::ReblurBandParams;

    struct TemporalPushConstants {
        uint32_t width;
        uint32_t height;
        uint32_t resetHistory;
        uint32_t upscalerCoupled;
        float maxDiffHistory;
        float maxSpecHistory;
        uint32_t bandY0;
        uint32_t fullHeight;
    };
    static_assert(sizeof(TemporalPushConstants) == 32, "TemporalPushConstants must be 32 bytes");

    struct HistoryFixPushConstants {
        uint32_t width;
        uint32_t height;
        uint32_t bandY0;
        uint32_t fullHeight;
    };
    static_assert(sizeof(HistoryFixPushConstants) == 16, "HistoryFixPushConstants must be 16 bytes");

    struct AtrousPushConstants {
        uint32_t width;
        uint32_t height;
        int32_t stepSize;
        uint32_t passIndex;
        float phiNormal;
        float phiPlaneDepth;
        float phiLumDiff;
        float phiLumSpec;
        uint32_t bandY0;
        uint32_t fullHeight;
        uint32_t keepYStart;
        uint32_t keepYEnd;
    };
    static_assert(sizeof(AtrousPushConstants) == 48, "AtrousPushConstants must be 48 bytes");

    using ShaderLoader = std::function<std::vector<char>(const std::string&)>;

    ReblurDenoiserPipeline(
        VkDevice device,
        VkPhysicalDevice physDevice,
        VmaAllocator allocator,
        VkQueue queue,
        ShaderLoader shaderLoader,
        bool forceWave32 = false,
        VkPipelineCache pipelineCache = VK_NULL_HANDLE
    );
    ~ReblurDenoiserPipeline();

    ReblurDenoiserPipeline(const ReblurDenoiserPipeline&) = delete;
    ReblurDenoiserPipeline& operator=(const ReblurDenoiserPipeline&) = delete;

    void resize(uint32_t width, uint32_t height, AccumFormat accumFormat, VkCommandBuffer cmd = VK_NULL_HANDLE, uint32_t outputFullHeight = 0);
    void setBandPackTargets(VkBuffer slot0Buf, VkDeviceSize slot0Size, VkBuffer slot1Buf = VK_NULL_HANDLE, VkDeviceSize slot1Size = 0);
    void initTonemapDescriptors(PostProcessPipeline* postProcess, Image* outputImage);
    void updateTonemapBandDescriptor(uint32_t frameSlot, PostProcessPipeline* postProcess, Image* outputImage, VkBuffer stitchBuffer, VkDeviceSize stitchSize);
    void invalidateDescriptors();

    void recordDenoise(
        VkCommandBuffer cmd,
        uint32_t frameIndex,
        bool resetHistory,
        Image* mlIrradiance,      // RG32UI
        Image* mlPrimaryGuide,    // RGBA32UI
        Image* mlSurfaceMv,       // R32UI
        Image* mlDiffHitDist,     // R8_UNORM
        Image* mlSpecVmv,         // RG32UI
        Image* mlSkipCompact,     // R32UI
        const CameraMatrices& cameraMatrices,
        const ReblurBandParams& band = {}
    );

    void collectQueryResults();
    void collectQueryResultsForSlot(uint32_t slot);
    [[nodiscard]] const std::array<double, NUM_PASSES>& getPassTimingsMs() const { return m_lastPassTimingsMs; }
    [[nodiscard]] Image* getDenoisedImage() const { return m_denoisedImage.get(); }
    [[nodiscard]] VkDescriptorSet getTonemapDescSet(uint32_t frameSlot = 0) const {
        return m_tonemapDescSets[frameSlot % MAX_FRAMES_IN_FLIGHT];
    }
    [[nodiscard]] bool isInitialized() const {
        return m_denoisedImage != nullptr &&
               m_temporalPipeline != VK_NULL_HANDLE &&
               m_historyFixPipeline != VK_NULL_HANDLE &&
               m_atrousResolvePipeline != VK_NULL_HANDLE;
    }
    [[nodiscard]] uint32_t getWidth() const { return m_width; }
    [[nodiscard]] uint32_t getHeight() const { return m_height; }
    [[nodiscard]] uint32_t getOutputFullHeight() const { return m_outputFullHeight; }

private:
    static constexpr uint32_t NUM_DESC_VARIANTS = MAX_FRAMES_IN_FLIGHT * 2; // frameSlot * 2 + historyParity
    static constexpr uint32_t QUERIES_PER_SLOT = 6; // [0..1] temporal, [2..3] historyFix, [4..5] atrous_resolve; total = t[5]-t[0]

    void createSampler();
    void createDescriptorSetLayouts();
    void allocateDescriptorSets();
    void initPipelines();
    void updateVariantDescriptors(uint32_t frameSlot, uint32_t currParity, const std::array<VkImageView, 6>& extViews);
    void ensureGeneralLayout(VkCommandBuffer cmd, Image* img);
    void clearAndTransitionInternalImages(VkCommandBuffer cmd);
    void clearAndTransitionFallbackImages(VkCommandBuffer cmd);

    VkDevice m_device = VK_NULL_HANDLE;
    VkPhysicalDevice m_physDevice = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    ShaderLoader m_shaderLoader;
    bool m_forceWave32 = false;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    uint32_t m_width = 0;
    uint32_t m_height = 0;
    uint32_t m_outputFullHeight = 0;
    AccumFormat m_accumFormat = AccumFormat::RGBA16_SFLOAT;

    bool m_historyValid = false;
    bool m_needsInitialClear = true;
    uint32_t m_historyParity = 0;

    VkSampler m_linearSampler = VK_NULL_HANDLE;

    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_temporalDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_historyFixDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_atrousResolveDescLayout = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, NUM_DESC_VARIANTS> m_temporalDescSets{};
    std::array<VkDescriptorSet, NUM_DESC_VARIANTS> m_historyFixDescSets{};
    std::array<std::array<VkDescriptorSet, 2>, NUM_DESC_VARIANTS> m_atrousResolveDescSets{};
    std::array<VkDescriptorSet, MAX_FRAMES_IN_FLIGHT> m_tonemapDescSets{};
    std::array<VkImageView, MAX_FRAMES_IN_FLIGHT> m_tonemapBoundInView{};
    std::array<VkImageView, MAX_FRAMES_IN_FLIGHT> m_tonemapBoundOutView{};
    std::array<VkBuffer, MAX_FRAMES_IN_FLIGHT> m_tonemapBoundStitchBuf{};
    std::array<VkDeviceSize, MAX_FRAMES_IN_FLIGHT> m_tonemapBoundStitchSize{};

    // Fused RGB9E5 BandPackOut SSBO targets (binding 8 of reblur_atrous_resolve.comp)
    std::unique_ptr<Buffer> m_dummyBandPackBuffer;
    std::array<VkBuffer, 2> m_bandPackBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_bandPackSize = { 0, 0 };

    VkPipelineLayout m_temporalPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_historyFixPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_atrousResolvePipelineLayout = VK_NULL_HANDLE;

    VkPipeline m_temporalPipeline = VK_NULL_HANDLE;
    VkPipeline m_historyFixPipeline = VK_NULL_HANDLE;
    VkPipeline m_atrousResolvePipeline = VK_NULL_HANDLE;

    // Per-frame-in-flight Camera UBOs (224 bytes std140)
    std::array<std::unique_ptr<Buffer>, MAX_FRAMES_IN_FLIGHT> m_cameraUbos;

    // Compact double-buffered temporal history (13 total images, down from 22 in v1 -> saves ~480 MiB @ 4K)
    std::array<std::unique_ptr<Image>, 2> m_packedGeom;    // RG32UI (8 B/px): oct32(worldN), depth16|rough7|zeroDiff|trans|diffHit7
    std::array<std::unique_ptr<Image>, 2> m_histDiff;      // RGBA16F (8 B/px): rgb, Welford varD
    std::array<std::unique_ptr<Image>, 2> m_histSpec;      // RGBA16F (8 B/px): rgb, Welford varS
    std::array<std::unique_ptr<Image>, 2> m_histMeta;      // RGBA8_UNORM (4 B/px): nDiff/32, nSpec/16, fastD, fastS
    std::array<std::unique_ptr<Image>, 2> m_histSpecHit;   // R16F (2 B/px): signed specHitT (<0 = lowRough/glass)

    // Single spatial intermediate (historyFix -> m_spatialDiff/Spec -> atrous_resolve -> m_denoisedImage)
    std::unique_ptr<Image> m_spatialDiff;                  // RGBA16F (8 B/px)
    std::unique_ptr<Image> m_spatialSpec;                  // RGBA16F (8 B/px)

    // Final crisp denoised HDR output
    std::unique_ptr<Image> m_denoisedImage;

    // Format-exact 1x1 zero-initialized fallbacks for optional null compact ML inputs (0 VVL errors)
    std::unique_ptr<Image> m_fallbackRgba32ui1x1;
    std::unique_ptr<Image> m_fallbackRg32ui1x1;
    std::unique_ptr<Image> m_fallbackR32ui1x1;
    std::unique_ptr<Image> m_fallbackR8Unorm1x1;
    bool m_fallbacksCleared = false;

    std::array<bool, NUM_DESC_VARIANTS> m_variantBound{};
    std::array<std::array<VkImageView, 6>, NUM_DESC_VARIANTS> m_cachedVariantViews{};

    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriodNs = 0.0f;
    std::array<bool, MAX_FRAMES_IN_FLIGHT> m_querySlotUsed = { false, false };
    std::array<double, NUM_PASSES> m_lastPassTimingsMs = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
};

} // namespace pathways
