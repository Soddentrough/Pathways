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

class Image;
class UpwaysV6Engine;
class UpwaysDeckEngine;

inline constexpr uint32_t UPWAYS_FLAG_RESET_HISTORY      = 1u;
inline constexpr uint32_t UPWAYS_FLAG_ENABLE_SUPERRES    = 2u;
inline constexpr uint32_t UPWAYS_FLAG_ZERO_RESIDUAL_MODE = 4u;
inline constexpr uint32_t UPWAYS_FLAG_FUSED_BAND_PACK    = 8u;
inline constexpr uint32_t UPWAYS_FLAG_RUN_STABILIZE      = 16u;

inline constexpr uint32_t UPWAYS_DEFAULT_BAND_HALO_LR     = 24u;
inline constexpr float    UPWAYS_DEFAULT_BAND_TOP_FRACTION = 0.50f;

/**
 * Optional camera-motion payload for rotation-compensated prev-view normals
 * and affine prev-depth prediction in Upways v6.3 prep passes.
 * Default-constructed state has identity rotation and camMotionValid = 0.0f
 * so synthetic/offline callers and unit tests stay 100% bit-exact.
 */
struct UpwaysCameraMotion {
    glm::vec4 prevToCurrViewQuat{ 0.0f, 0.0f, 0.0f, 1.0f };  // xyzw unit quat rotating prev view -> curr view
    glm::vec4 currToPrevTransView{ 0.0f, 0.0f, 0.0f, 0.0f }; // xyz = (prevView * inverse(currView))[3].xyz, w = tanHalfFovY
    glm::vec4 camMotionParams{ 1.0f, 0.0f, 0.0f, 0.0f };     // x = aspectRatio, y = camMotionValid (1.0 live), z = prevJitterX, w = prevJitterY (LR pixels)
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
        case UpwaysComputePrecision::Int8: return "INT8 QAT";
        case UpwaysComputePrecision::Fp16: return "FP16";
    }
    return "FP8 E4M3fn";
}

inline constexpr const char* upwaysModelName(UpwaysModel model) noexcept {
    switch (model) {
        case UpwaysModel::V6:       return "v6.4";
        case UpwaysModel::DeckLite: return "deck-v1";
        case UpwaysModel::Auto:     return "auto";
    }
    return "v6.4";
}

inline constexpr const char* upwaysModelDisplayName(UpwaysModel model) noexcept {
    switch (model) {
        case UpwaysModel::V6:       return "v6.4 GenSS-RT";
        case UpwaysModel::DeckLite: return "Deck Lite v1";
        case UpwaysModel::Auto:     return "Auto";
    }
    return "v6.4 GenSS-RT";
}

/**
 * Upways v6.3 ("GenSS-RT-v6.3", 738,340 params, 862,992 B FP8/INT8)
 * Pure Wave32 Cooperative Matrix WMMA + Sana Linear-Attention Flow Denoiser & SR Pipeline.
 */
class UpwaysPipeline {
public:
    static bool supportsFp8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static bool supportsInt8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static bool supportsFp16CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance = VK_NULL_HANDLE);
    static bool supportsDeckDp4a(VkPhysicalDevice physicalDevice);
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
        const std::vector<char>& v6PrepSpv,
        const std::vector<char>& v6S1IllumSpv,
        const std::vector<char>& v6S2EncSpv,
        const std::vector<char>& v6S3SanaFlowSpv,
        const std::vector<char>& v6S2DecSpv,
        const std::vector<char>& v6S2HeadSpv,
        const std::vector<char>& v6L0ResolveSpv,
        const std::vector<char>& v6S4HrResolveSpv,
        const std::string& weightsPath = "",
        bool enableSuperRes = false,
        VkFormat imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
        UpwaysComputePrecision precision = UpwaysComputePrecision::Fp8,
        uint32_t outputFullHeight = 0u
    );
    UpwaysPipeline(
        VkDevice device,
        VkPhysicalDevice physicalDevice,
        VmaAllocator allocator,
        uint32_t inputWidth,
        uint32_t inputHeight,
        uint32_t outputWidth,
        uint32_t outputHeight,
        const std::vector<char>& deckPrepSpv,
        const std::vector<char>& deckPwSpv,
        const std::vector<char>& deckDwSpv,
        const std::vector<char>& deckL0ResolveSpv,
        const std::vector<char>& deckS4HrResolveSpv,
        const std::string& weightsPath = "",
        bool enableSuperRes = false,
        VkFormat imageFormat = VK_FORMAT_R16G16B16A16_SFLOAT,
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

    [[nodiscard]] Image* getOutputImage() const;
    [[nodiscard]] Image* getCleanRadLrImage() const;
    [[nodiscard]] uint32_t getInputWidth() const;
    [[nodiscard]] uint32_t getInputHeight() const;
    [[nodiscard]] uint32_t getOutputWidth() const;
    [[nodiscard]] uint32_t getOutputHeight() const;
    [[nodiscard]] uint32_t getOutputFullHeight() const;
    [[nodiscard]] bool isSuperResEnabled() const;
    [[nodiscard]] bool isHistoryValid() const;
    [[nodiscard]] UpwaysModel getModel() const;
    [[nodiscard]] UpwaysComputePrecision getPrecision() const;
    [[nodiscard]] bool usesFp8CoopMatrix() const { return getModel() == UpwaysModel::V6 && getPrecision() == UpwaysComputePrecision::Fp8; }
    [[nodiscard]] bool isInitialized() const;

    [[nodiscard]] const UpwaysPassTimings& getLastPassTimings() const;
    [[nodiscard]] std::array<float, 4> getPassTimingsMs() const {
        const UpwaysPassTimings& t = getLastPassTimings();
        return {
            static_cast<float>(t.prepMs),
            static_cast<float>(t.denoiserMs),
            static_cast<float>(t.upscalerMs),
            static_cast<float>(t.resolveMs)
        };
    }

private:
    std::unique_ptr<UpwaysV6Engine>   m_v6Engine;
    std::unique_ptr<UpwaysDeckEngine> m_deckEngine;
};

} // namespace pathways
