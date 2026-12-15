#pragma once

#include "core/Config.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

class Buffer;
class Image;

inline constexpr uint32_t UPWAYS_FLAG_RESET_HISTORY         = 1u;
inline constexpr uint32_t UPWAYS_FLAG_ENABLE_SUPERRES       = 2u;
inline constexpr uint32_t UPWAYS_FLAG_ZERO_RESIDUAL_MODE    = 4u;
inline constexpr uint32_t UPWAYS_FLAG_FUSED_BAND_PACK       = 8u;
inline constexpr uint32_t UPWAYS_FLAG_SKIP_DISPLAY_IMG      = 16u;
inline constexpr uint32_t UPWAYS_FLAG_WRITE_ADAPTIVE_BUDGET = 32u;

inline constexpr uint32_t UPWAYS_DEFAULT_BAND_HALO_LR     = 24u;
inline constexpr float    UPWAYS_DEFAULT_BAND_TOP_FRACTION = 0.50f;

struct UpwaysCameraMotion {
    glm::vec4 prevToCurrViewQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 currToPrevTransView{ 0.0f, 0.0f, 0.0f, 0.0f };
    glm::vec4 camMotionParams{ 1.0f, 0.0f, 0.0f, 0.0f };
};

inline UpwaysCameraMotion makeUpwaysCameraMotion(
    const glm::mat4& currView,
    const glm::mat4& prevView,
    float tanHalfFovY,
    float aspectRatio,
    glm::vec2 prevJitterPx = glm::vec2(0.0f)
) noexcept {
    UpwaysCameraMotion m{};
    if (!(tanHalfFovY > 1e-4f) || !(aspectRatio > 1e-4f) ||
        !std::isfinite(tanHalfFovY) || !std::isfinite(aspectRatio)) {
        return m;
    }
    const glm::mat3 prevToCurrRot = glm::mat3(currView) * glm::transpose(glm::mat3(prevView));
    const glm::quat q = glm::normalize(glm::quat_cast(prevToCurrRot));
    const glm::mat4 currToPrev = prevView * glm::inverse(currView);
    const glm::vec3 t = glm::vec3(currToPrev[3]);
    if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z) || !std::isfinite(q.w) ||
        !std::isfinite(t.x) || !std::isfinite(t.y) || !std::isfinite(t.z)) {
        return m;
    }
    const float pjX = std::isfinite(prevJitterPx.x) ? prevJitterPx.x : 0.0f;
    const float pjY = std::isfinite(prevJitterPx.y) ? prevJitterPx.y : 0.0f;
    m.prevToCurrViewQuat = glm::vec4(q.x, q.y, q.z, q.w);
    m.currToPrevTransView = glm::vec4(t, tanHalfFovY);
    m.camMotionParams = glm::vec4(aspectRatio, 1.0f, pjX, pjY);
    return m;
}

struct UpwaysBandSplit {
    uint32_t fullLrH = 0u;
    uint32_t fullHrH = 0u;
    uint32_t haloLr = UPWAYS_DEFAULT_BAND_HALO_LR;
    uint32_t splitLrY = 0u;
    uint32_t topLrH = 0u;
    uint32_t botLrY0 = 0u;
    uint32_t botLrH = 0u;
    uint32_t splitHrY = 0u;
    uint32_t topHrH = 0u;
    uint32_t botHrY0 = 0u;
    uint32_t botHrH = 0u;
};

struct UpwaysBandParams {
    uint32_t bandLrY0 = 0u;
    uint32_t bandHrY0 = 0u;
    uint32_t fullLrHeight = 0u;
    uint32_t fullHrHeight = 0u;
    uint32_t keepHrYStart = 0u;
    uint32_t keepHrYEnd = 0u;
    bool fusedBandPack = false;
    uint32_t bandPackSlot = 0u;
};

inline UpwaysBandSplit computeUpwaysBandSplit(
    uint32_t fullLrH,
    uint32_t fullHrH,
    uint32_t haloLr = UPWAYS_DEFAULT_BAND_HALO_LR,
    float topFraction = UPWAYS_DEFAULT_BAND_TOP_FRACTION
) noexcept {
    UpwaysBandSplit s{};
    s.fullLrH = std::max(1u, fullLrH);
    s.fullHrH = std::max(1u, fullHrH);
    const uint32_t effHalo = (haloLr > 0u) ? std::clamp((haloLr + 2u) & ~3u, 8u, 64u) : 0u;
    if (s.fullLrH <= std::max(effHalo * 4u, 32u)) {
        s.haloLr = 0u;
        s.splitLrY = s.fullLrH / 2u;
        s.topLrH = s.fullLrH;
        s.botLrY0 = 0u;
        s.botLrH = s.fullLrH;
        s.splitHrY = (s.splitLrY * s.fullHrH) / s.fullLrH;
        s.topHrH = s.fullHrH;
        s.botHrY0 = 0u;
        s.botHrH = s.fullHrH;
        return s;
    }
    s.haloLr = effHalo;
    const double frac = std::clamp(static_cast<double>(topFraction), 0.25, 0.75);
    const uint32_t targetTop = static_cast<uint32_t>(std::llround(static_cast<double>(s.fullLrH) * frac));
    const uint32_t alignedHalf = (targetTop + 8u) & ~15u;
    s.splitLrY = std::clamp(alignedHalf, effHalo + 16u, s.fullLrH - (effHalo + 16u));
    s.topLrH = std::min(s.fullLrH, s.splitLrY + effHalo);
    s.botLrY0 = (s.splitLrY > effHalo) ? (s.splitLrY - effHalo) : 0u;
    s.botLrH = s.fullLrH - s.botLrY0;

    s.splitHrY = std::clamp((s.splitLrY * s.fullHrH + s.fullLrH / 2u) / s.fullLrH, 1u, s.fullHrH - 1u);
    s.topHrH = std::clamp((s.topLrH * s.fullHrH) / s.fullLrH, s.splitHrY, s.fullHrH);
    s.botHrY0 = std::min((s.botLrY0 * s.fullHrH + s.fullLrH - 1u) / s.fullLrH, s.splitHrY);
    s.botHrH = s.fullHrH - s.botHrY0;
    return s;
}

struct UpwaysPassTimings {
    double prepMs = 0.0;
    double denoiserMs = 0.0;
    double upscalerMs = 0.0;
    double resolveMs = 0.0;
    double totalMs = 0.0;
    bool   valid = false;
};

enum class UpwaysComputePrecision : uint8_t {
    Fp8  = 0,
    Int8 = 1,
    Fp16 = 2
};

inline constexpr const char* upwaysPrecisionName(UpwaysComputePrecision precision) noexcept {
    switch (precision) {
        case UpwaysComputePrecision::Fp8:  return "fp8";
        case UpwaysComputePrecision::Int8: return "int8";
        case UpwaysComputePrecision::Fp16: return "fp16";
    }
    return "fp8";
}

inline constexpr const char* upwaysPrecisionDisplayName(UpwaysComputePrecision precision) noexcept {
    switch (precision) {
        case UpwaysComputePrecision::Fp8:  return "FP8 E4M3fn";
        case UpwaysComputePrecision::Int8: return "INT8 WMMA";
        case UpwaysComputePrecision::Fp16: return "FP16 WMMA";
    }
    return "FP8 E4M3fn";
}

inline constexpr const char* upwaysModelName(UpwaysModel model) noexcept {
    switch (model) {
        case UpwaysModel::Passthrough: return "passthrough";
        case UpwaysModel::Auto:        return "passthrough";
    }
    return "passthrough";
}

inline constexpr const char* upwaysModelDisplayName(UpwaysModel model) noexcept {
    switch (model) {
        case UpwaysModel::Passthrough: return "Passthrough Stub (Wave32 WMMA)";
        case UpwaysModel::Auto:        return "Passthrough Stub (Wave32 WMMA)";
    }
    return "Passthrough Stub (Wave32 WMMA)";
}

struct alignas(16) UpwaysPassthroughPushConstants {
    uint32_t lrWidth;
    uint32_t lrHeight;
    uint32_t hrWidth;
    uint32_t hrHeight;
    float    jitterX;
    float    jitterY;
    uint32_t frameIndex;
    uint32_t flags;
    uint32_t bandLrY0;
    uint32_t bandHrY0;
    uint32_t fullLrHeight;
    uint32_t fullHrHeight;
    uint32_t keepHrYStart;
    uint32_t keepHrYEnd;
    float    exposureScale;
    uint32_t pad0;
};
static_assert(sizeof(UpwaysPassthroughPushConstants) == 64, "UpwaysPassthroughPushConstants must be 64 bytes");

/**
 * Clean Vulkan 1.4+ / RDNA 3-4 (`VK_KHR_cooperative_matrix`, Wave32) interface hook
 * for Upways renderer-reconstructor co-design.
 * Owns the HR HDR output target, LR clean radiance target, and closed-loop
 * `VK_FORMAT_R8_UNORM` `adaptive_ray_budget` demand map consumed by `WavefrontPipeline`.
 */
class UpwaysPipeline {
public:
    static constexpr uint32_t MAX_QUERY_SLOTS = 2u;
    static constexpr uint32_t QUERIES_PER_SLOT = 2u;

    static bool supportsFp8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static bool supportsInt8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static bool supportsFp16CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static UpwaysModel selectModel(
        VkPhysicalDevice physicalDevice,
        UpwaysModel requested = UpwaysModel::Auto,
        VkInstance instance = VK_NULL_HANDLE
    );
    static UpwaysComputePrecision selectPrecision(
        VkPhysicalDevice physicalDevice,
        UpwaysPrecision requested = UpwaysPrecision::Auto,
        VkInstance instance = VK_NULL_HANDLE
    );

    UpwaysPipeline(
        VkDevice device,
        VkPhysicalDevice physicalDevice,
        VmaAllocator allocator,
        uint32_t inputWidth,
        uint32_t inputHeight,
        uint32_t outputWidth,
        uint32_t outputHeight,
        const std::vector<char>& passthroughSpv,
        const std::string& weightsPath = "",
        bool enableSuperRes = false,
        VkFormat imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
        UpwaysComputePrecision precision = UpwaysComputePrecision::Fp8,
        uint32_t outputFullHeight = 0u
    );
    ~UpwaysPipeline();

    UpwaysPipeline(const UpwaysPipeline&) = delete;
    UpwaysPipeline& operator=(const UpwaysPipeline&) = delete;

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

    void setWriteAdaptiveRayBudget(bool enable) noexcept { m_writeAdaptiveRayBudget = enable; }
    [[nodiscard]] bool isWriteAdaptiveRayBudgetEnabled() const noexcept { return m_writeAdaptiveRayBudget; }

    /**
     * Parses a per-frame adaptive ray demand map (`frame_NNNNN_demand.bin`) into `R8_UNORM` bytes `[expectedHeight * expectedWidth]`.
     * Supports:
     *   1. Raw `uint8` (`R8_UNORM`): `expectedWidth * expectedHeight` bytes in `[0..255]`.
     *   2. Raw `float16`: `expectedWidth * expectedHeight * 2` bytes (`[0.0, 1.0] -> [0..255]`).
     *   3. Raw `float32`: `expectedWidth * expectedHeight * 4` bytes (`[0.0, 1.0] -> [0..255]`).
     *   4. `PTTD` 1-channel `.bin` (`64`-byte `PTTD` header + `FP16`/`FP32` payload, auto-resampled if size differs).
     */
    static bool parseAdaptiveDemandFile(
        const std::string& filePath,
        uint32_t expectedWidth,
        uint32_t expectedHeight,
        std::vector<uint8_t>& outR8
    );

    void recordClearAdaptiveRayBudget(VkCommandBuffer cmd);
    void recordUploadAdaptiveRayBudget(
        VkCommandBuffer cmd,
        const Buffer& stagingBuffer,
        uint32_t width,
        uint32_t height
    );
    void recordUploadAdaptiveRayBudgetBytes(
        VkCommandBuffer cmd,
        uint32_t slot,
        const uint8_t* r8Data,
        size_t numBytes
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

    [[nodiscard]] Image* getOutputImage() const noexcept { return m_outputImage.get(); }
    [[nodiscard]] Image* getCleanRadLrImage() const noexcept { return m_cleanRadLrImage.get(); }
    [[nodiscard]] Image* getAdaptiveRayBudgetImage() const noexcept { return m_adaptiveRayBudgetImage.get(); }
    [[nodiscard]] VkImageView getAdaptiveRayBudgetView() const noexcept;
    [[nodiscard]] uint32_t getInputWidth() const noexcept { return m_inputWidth; }
    [[nodiscard]] uint32_t getInputHeight() const noexcept { return m_inputHeight; }
    [[nodiscard]] uint32_t getOutputWidth() const noexcept { return m_outputWidth; }
    [[nodiscard]] uint32_t getOutputHeight() const noexcept { return m_outputHeight; }
    [[nodiscard]] uint32_t getOutputFullHeight() const noexcept { return m_outputFullHeight; }
    [[nodiscard]] bool isSuperResEnabled() const noexcept { return m_enableSuperRes; }
    [[nodiscard]] bool isHistoryValid() const noexcept { return m_historyValid; }
    [[nodiscard]] UpwaysModel getModel() const noexcept { return UpwaysModel::Passthrough; }
    [[nodiscard]] UpwaysComputePrecision getPrecision() const noexcept { return m_precision; }
    [[nodiscard]] bool usesFp8CoopMatrix() const noexcept { return m_precision == UpwaysComputePrecision::Fp8; }
    [[nodiscard]] bool isInitialized() const noexcept { return m_pipeline != VK_NULL_HANDLE && m_outputImage != nullptr; }

    [[nodiscard]] const UpwaysPassTimings& getLastPassTimings() const noexcept { return m_lastTimings; }
    [[nodiscard]] std::array<float, 4> getPassTimingsMs() const noexcept {
        return {
            static_cast<float>(m_lastTimings.prepMs),
            static_cast<float>(m_lastTimings.denoiserMs),
            static_cast<float>(m_lastTimings.upscalerMs),
            static_cast<float>(m_lastTimings.resolveMs)
        };
    }

private:
    void initRenderResources();
    void initDisplayResources();
    void createDescriptorResources();
    void refreshDescriptors();
    void createPipeline(const std::vector<char>& passthroughSpv);
    void collectQueryResults(uint32_t slot);

    VkDevice               m_device = VK_NULL_HANDLE;
    VkPhysicalDevice       m_physicalDevice = VK_NULL_HANDLE;
    VmaAllocator           m_allocator = VK_NULL_HANDLE;
    uint32_t               m_inputWidth = 0u;
    uint32_t               m_inputHeight = 0u;
    uint32_t               m_outputWidth = 0u;
    uint32_t               m_outputHeight = 0u;
    uint32_t               m_outputFullHeight = 0u;
    bool                   m_enableSuperRes = false;
    VkFormat               m_imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    UpwaysComputePrecision m_precision = UpwaysComputePrecision::Fp8;
    double                 m_timestampPeriodNs = 1.0;

    std::unique_ptr<Image>  m_outputImage;
    std::unique_ptr<Image>  m_cleanRadLrImage;
    std::unique_ptr<Image>  m_adaptiveRayBudgetImage;
    std::unique_ptr<Image>  m_dummyR32ui;
    std::unique_ptr<Image>  m_dummyRg32ui;
    std::unique_ptr<Image>  m_dummyRgba32ui;
    std::unique_ptr<Image>  m_dummyR8;
    std::unique_ptr<Buffer> m_dummyBandPackBuf;
    std::array<std::unique_ptr<Buffer>, 2> m_demandStagingBuffers;

    bool m_layoutsInitialized = false;
    bool m_lrLayoutsInitialized = false;
    bool m_displayLayoutInitialized = false;
    bool m_adaptiveCleared = false;
    bool m_writeAdaptiveRayBudget = false;
    bool m_historyValid = false;

    VkImageView m_mlIrradianceView   = VK_NULL_HANDLE;
    VkImageView m_mlPrimaryGuideView = VK_NULL_HANDLE;
    VkImageView m_mlSurfaceMvView    = VK_NULL_HANDLE;
    VkImageView m_mlDiffHitDistView  = VK_NULL_HANDLE;
    VkImageView m_mlSpecVmvView      = VK_NULL_HANDLE;
    VkImageView m_mlSkipCompactView  = VK_NULL_HANDLE;

    std::array<VkBuffer, 2>     m_bandPackBuffers{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_bandPackSizes{ 0u, 0u };

    VkDescriptorSetLayout          m_descLayout = VK_NULL_HANDLE;
    VkDescriptorPool               m_descPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descSets{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkPipelineLayout               m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline                     m_pipeline = VK_NULL_HANDLE;

    VkQueryPool                       m_queryPool = VK_NULL_HANDLE;
    uint32_t                          m_querySlotCursor = 0u;
    std::array<bool, MAX_QUERY_SLOTS> m_querySlotPending{ false, false };
    UpwaysPassTimings                 m_lastTimings{};
};

} // namespace pathways
