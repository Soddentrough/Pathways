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
#include <functional>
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
        case UpwaysModel::Stage3Ssm:   return "stage3_ssm";
        case UpwaysModel::S4cLiteV2b:  return "s4c_lite_v2b";
        case UpwaysModel::V8:          return "v8";
        case UpwaysModel::Student:     return "student";
        case UpwaysModel::Passthrough: return "passthrough";
        case UpwaysModel::Auto:        return "stage3_ssm";
    }
    return "passthrough";
}

inline constexpr const char* upwaysModelDisplayName(UpwaysModel model) noexcept {
    switch (model) {
        case UpwaysModel::Stage3Ssm:   return "Upways Stage 3 Spatial SSM + SoftMoE (Wave32 FP16 WMMA)";
        case UpwaysModel::S4cLiteV2b:  return "Upways S4c-Lite RegMLP v2b (Wave32 FP16 WMMA)";
        case UpwaysModel::V8:          return "Upways V8 Exp12a (Wave32 FP16 WMMA)";
        case UpwaysModel::Student:     return "UpwaysStudent (Wave32 FP16 WMMA)";
        case UpwaysModel::Passthrough: return "Passthrough Stub (Wave32 WMMA)";
        case UpwaysModel::Auto:        return "Auto (Upways Stage 3 Spatial SSM Wave32 WMMA)";
    }
    return "Passthrough Stub (Wave32 WMMA)";
}

struct UpwaysStudentShaders {
    std::vector<char> preSpv;
    std::vector<char> dwL0Spv;
    std::vector<char> dwL1Spv;
    std::vector<char> pw1Spv;
    std::vector<char> l1FusedSpv;
    std::vector<char> l0FusedSpv;
    std::vector<char> atrous1Spv;
    std::vector<char> lrUpdateSpv;
    std::vector<char> lrOkMomentsSpv;
    std::vector<char> hrResolveSpv;

    // UpwaysStudentMS (slim) Wave32 FP16 WMMA shaders
    std::vector<char> msPreSpv;
    std::vector<char> msPool1Spv;
    std::vector<char> msPool2Spv;
    std::vector<char> msPwL1DownSpv;
    std::vector<char> msBlkL1D1Spv;
    std::vector<char> msPwL2CatSpv;
    std::vector<char> msBlkL2D1Spv;
    std::vector<char> msBlkL2D2Spv;
    std::vector<char> msPwL2HeadSpv;
    std::vector<char> msFiltL2_1Spv;
    std::vector<char> msFiltL2_2Spv;
    std::vector<char> msUpL2L1DecSpv;
    std::vector<char> msPwL1HeadSpv;
    std::vector<char> msFiltL1Spv;
    std::vector<char> msL0DecSpv;
    std::vector<char> msResolveLrSpv;
    std::vector<char> msOkMomentsSpv;
    std::vector<char> msHrResolveSpv;

    // Upways V8 (Exp 12a, UWSW v3) Wave32 FP16 WMMA shaders
    std::vector<char> v8PrepSpv;
    std::vector<char> v8TssmDiffSpv;
    std::vector<char> v8TssmSpecSpv;
    std::vector<char> v8L0StemSpv;
    std::vector<char> v8Pool1Spv;
    std::vector<char> v8Pool2Spv;
    std::vector<char> v8CwgL1Spv;
    std::vector<char> v8CwgL2Spv;
    std::vector<char> v8CwgSpecL1Spv;
    std::vector<char> v8TileVitAttnSpv;
    std::vector<char> v8PwRes48_48Spv;
    std::vector<char> v8PwRes96_48Spv;
    std::vector<char> v8TileMoeSpv;
    std::vector<char> v8AffUp21Spv;
    std::vector<char> v8AffUp10Spv;
    std::vector<char> v8Filt3x3Spv;
    std::vector<char> v8ResolveLrSpv;
    std::vector<char> v8HrResolveSpv;
    std::vector<char> v8Pw48_32_a1Spv;
    std::vector<char> v8Pw48_16_a1Spv;
    std::vector<char> v8Pw48_48_m1_a1Spv;
    std::vector<char> v8Pw48_144_a0Spv;
    std::vector<char> v8Pw48_96_a1Spv;
    std::vector<char> v8Pw32_16_a0Spv;
    std::vector<char> v8Pw48_16_a0Spv;
    std::vector<char> v8Pw80_32_a1Spv;
    std::vector<char> v8Pw32_16_a1Spv;
    std::vector<char> v8Pw32_48_a0Spv;
    std::vector<char> v8Pw16_16_a0Spv;
    std::vector<char> v8Pw32_64_a0Spv;

    // Upways Stage 3 Spatial SSM + SoftMaterialMoE + Phase Oklab HR (UWSW v4) shaders
    std::vector<char> s3PrepTssmInSpv;
    std::vector<char> s3TssmDiffSpv;
    std::vector<char> s3TssmSpecSpv;
    std::vector<char> s3L0StemSpv;
    std::vector<char> s3Pool1Spv;
    std::vector<char> s3Pool2Spv;
    std::vector<char> s3Block48Spv;
    std::vector<char> s3Block64Spv;
    std::vector<char> s3L2SsmPrepSpv;
    std::vector<char> s3L2ScanFeatSpv;
    std::vector<char> s3L2ScanRadSpv;
    std::vector<char> s3L2PostMoeSpv;
    std::vector<char> s3L2RadRefSpv;
    std::vector<char> s3L1DecAffSpv;
    std::vector<char> s3L1SpecFiltSpv;
    std::vector<char> s3L0DecResSpv;
    std::vector<char> s3LrMomentsSpv;
    std::vector<char> s3HrPhaseSpv;
    std::vector<char> s3HrNeuralP1Spv;
    std::vector<char> s3HrNeuralP2Spv;
    std::vector<char> s3HrNeural1PassSpv;

    // Upways S4c_Lite_RegMLP_HR_v2b (UWSW v5) shaders
    std::vector<char> s4PrepStemSpv;
    std::vector<char> s4S2dProj1Spv;
    std::vector<char> s4PartBlk48Spv;
    std::vector<char> s4PartBlk64Spv;
    std::vector<char> s4PartBlk96Spv;
    std::vector<char> s4Down2_48_64Spv;
    std::vector<char> s4Down2_64_96Spv;
    std::vector<char> s4UpCat96_64Spv;
    std::vector<char> s4UpCat64_48Spv;
    std::vector<char> s4L0HeadsAccSpv;
    std::vector<char> s4PyrPool0Spv;
    std::vector<char> s4PyrPool1Spv;
    std::vector<char> s4PyrPool2Spv;
    std::vector<char> s4PyrVcycle3Spv;
    std::vector<char> s4PyrVcycle2Spv;
    std::vector<char> s4PyrVcycle1Spv;
    std::vector<char> s4PyrVcycle0Spv;
    std::vector<char> s4OkMomentsSpv;
    std::vector<char> s4HrRegmlpV2bSpv;

    [[nodiscard]] bool valid() const noexcept {
        auto ok = [](const std::vector<char>& v) { return !v.empty() && (v.size() % 4u) == 0u; };
        return (ok(preSpv) && ok(dwL0Spv) && ok(dwL1Spv) && ok(pw1Spv) &&
                ok(l1FusedSpv) && ok(l0FusedSpv) && ok(atrous1Spv) &&
                ok(lrUpdateSpv) && ok(lrOkMomentsSpv) && ok(hrResolveSpv)) || validMs();
    }

    [[nodiscard]] bool validMs() const noexcept {
        auto ok = [](const std::vector<char>& v) { return !v.empty() && (v.size() % 4u) == 0u; };
        return ok(msPreSpv) && ok(msPool1Spv) && ok(msPool2Spv) &&
               ok(msPwL1DownSpv) && ok(msBlkL1D1Spv) && ok(msPwL2CatSpv) &&
               ok(msBlkL2D1Spv) && ok(msBlkL2D2Spv) && ok(msPwL2HeadSpv) && ok(msFiltL2_1Spv) &&
               ok(msFiltL2_2Spv) && ok(msUpL2L1DecSpv) && ok(msPwL1HeadSpv) &&
               ok(msFiltL1Spv) && ok(msL0DecSpv) && ok(msResolveLrSpv) && ok(msOkMomentsSpv) &&
               ok(msHrResolveSpv);
    }

    [[nodiscard]] bool validV8() const noexcept {
        auto ok = [](const std::vector<char>& v) { return !v.empty() && (v.size() % 4u) == 0u; };
        return ok(v8PrepSpv) && ok(v8TssmDiffSpv) && ok(v8TssmSpecSpv) && ok(v8L0StemSpv) &&
               ok(v8Pool1Spv) && ok(v8Pool2Spv) && ok(v8CwgL1Spv) && ok(v8CwgL2Spv) && ok(v8CwgSpecL1Spv) &&
               ok(v8TileVitAttnSpv) && ok(v8PwRes48_48Spv) && ok(v8PwRes96_48Spv) && ok(v8TileMoeSpv) &&
               ok(v8AffUp21Spv) && ok(v8AffUp10Spv) && ok(v8Filt3x3Spv) && ok(v8ResolveLrSpv) && ok(v8HrResolveSpv) &&
               ok(msPwL1DownSpv) && ok(msBlkL1D1Spv) &&
               ok(v8Pw48_32_a1Spv) && ok(v8Pw48_16_a1Spv) && ok(v8Pw48_48_m1_a1Spv) && ok(v8Pw48_144_a0Spv) &&
               ok(v8Pw48_96_a1Spv) && ok(v8Pw32_16_a0Spv) && ok(v8Pw48_16_a0Spv) && ok(v8Pw80_32_a1Spv) &&
               ok(v8Pw32_16_a1Spv) && ok(v8Pw32_48_a0Spv) && ok(v8Pw16_16_a0Spv) && ok(v8Pw32_64_a0Spv);
    }

    [[nodiscard]] bool validS3() const noexcept {
        auto ok = [](const std::vector<char>& v) { return !v.empty() && (v.size() % 4u) == 0u; };
        return ok(s3PrepTssmInSpv) && ok(s3TssmDiffSpv) && ok(s3TssmSpecSpv) && ok(s3L0StemSpv) &&
               ok(s3Pool1Spv) && ok(s3Pool2Spv) && ok(s3Block48Spv) && ok(s3Block64Spv) &&
               ok(s3L2SsmPrepSpv) && ok(s3L2ScanFeatSpv) && ok(s3L2ScanRadSpv) && ok(s3L2PostMoeSpv) &&
               ok(s3L2RadRefSpv) && ok(s3L1DecAffSpv) && ok(s3L1SpecFiltSpv) && ok(s3L0DecResSpv) &&
               ok(s3LrMomentsSpv) && ok(s3HrPhaseSpv) && ok(s3HrNeuralP1Spv) && ok(s3HrNeuralP2Spv) &&
               ok(s3HrNeural1PassSpv);
    }

    [[nodiscard]] bool validS4() const noexcept {
        auto ok = [](const std::vector<char>& v) { return !v.empty() && (v.size() % 4u) == 0u; };
        return ok(s4PrepStemSpv) && ok(s4S2dProj1Spv) &&
               ok(s4PartBlk48Spv) && ok(s4PartBlk64Spv) && ok(s4PartBlk96Spv) &&
               ok(s4Down2_48_64Spv) && ok(s4Down2_64_96Spv) &&
               ok(s4UpCat96_64Spv) && ok(s4UpCat64_48Spv) &&
               ok(s4L0HeadsAccSpv) &&
               ok(s4PyrPool0Spv) && ok(s4PyrPool1Spv) && ok(s4PyrPool2Spv) &&
               ok(s4PyrVcycle3Spv) && ok(s4PyrVcycle2Spv) && ok(s4PyrVcycle1Spv) && ok(s4PyrVcycle0Spv) &&
               ok(s4OkMomentsSpv) && ok(s4HrRegmlpV2bSpv);
    }
};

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

struct UpwaysDiscoveredModel {
    UpwaysModel model = UpwaysModel::Passthrough;
    uint32_t uwswVersion = 0u;
    std::string weightsPath;
    std::string fileName;
    std::string displayName; // e.g. "S4c-Lite v2b · upways_s4c_lite_v2b"
};

/**
 * Clean Vulkan 1.4+ / RDNA 3-4 (`VK_KHR_cooperative_matrix`, Wave32) interface hook
 * for Upways renderer-reconstructor co-design.
 * Owns the HR HDR output target, LR clean radiance target, and closed-loop
 * `VK_FORMAT_R8_UNORM` `adaptive_ray_budget` demand map consumed by `WavefrontPipeline`.
 */
class UpwaysPipeline {
public:
    static constexpr uint32_t MAX_QUERY_SLOTS = 2u;
    static constexpr uint32_t QUERIES_PER_SLOT = 5u;

    static std::string resolveStudentWeightsPath(const std::string& requestedPath);
    static std::string resolveV8WeightsPath(const std::string& requestedPath);
    static std::string resolveS3WeightsPath(const std::string& requestedPath);
    static std::string resolveS4WeightsPath(const std::string& requestedPath);
    static std::string resolveWeightsPathForModel(UpwaysModel model, const std::string& requestedPath = "");
    static std::vector<UpwaysDiscoveredModel> discoverAvailableModels(const std::string& extraWeightsPath = "");
    static UpwaysStudentShaders loadStudentShaders(
        const std::function<std::vector<char>(const std::string&)>& loader
    );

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
        uint32_t outputFullHeight = 0u,
        const UpwaysStudentShaders& studentShaders = {},
        UpwaysModel requestedModel = UpwaysModel::Auto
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

    void updateHrGuideDescriptors(
        VkImageView hrPrimaryGuideView,
        VkImageView hrSurfaceMvView,
        VkImageView hrSkipView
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
    [[nodiscard]] UpwaysModel getModel() const noexcept { return m_activeModel; }
    [[nodiscard]] UpwaysComputePrecision getPrecision() const noexcept { return m_precision; }
    [[nodiscard]] const std::string& getWeightsPath() const noexcept { return m_weightsPath; }
    [[nodiscard]] bool usesFp8CoopMatrix() const noexcept { return m_activeModel == UpwaysModel::Passthrough && m_precision == UpwaysComputePrecision::Fp8; }
    [[nodiscard]] bool isInitialized() const noexcept {
        return m_outputImage != nullptr &&
               ((m_activeModel == UpwaysModel::S4cLiteV2b)
                    ? (m_s4State != nullptr)
                    : ((m_activeModel == UpwaysModel::Stage3Ssm)
                           ? (m_s3State != nullptr)
                           : ((m_activeModel == UpwaysModel::V8)
                                  ? (m_v8State != nullptr)
                                  : ((m_activeModel == UpwaysModel::Student)
                                         ? (m_stIsMs ? (m_msPrePipe != VK_NULL_HANDLE) : (m_stPrePipeline != VK_NULL_HANDLE))
                                         : (m_pipeline != VK_NULL_HANDLE)))));
    }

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

    void initStudentStaticResources(const UpwaysStudentShaders& shaders, const std::string& weightsPath);
    void initStudentLrBuffers();
    void initStudentHrBuffers();
    void createStudentPipelines(const UpwaysStudentShaders& shaders);
    void refreshStudentDescriptors();
    void destroyStudentResources();
    void recordStudentFrame(
        VkCommandBuffer cmd,
        uint32_t qSlot,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        float exposureScale,
        const UpwaysBandParams& band,
        const UpwaysCameraMotion& cameraMotion,
        uint32_t flags
    );

    void initStudentMsStaticResources(const UpwaysStudentShaders& shaders, const std::vector<uint8_t>& raw, const std::string& weightsPath);
    void initStudentMsLrBuffers();
    void createStudentMsPipelines(const UpwaysStudentShaders& shaders);
    void refreshStudentMsDescriptors();
    void destroyStudentMsResources();
    void recordStudentMsFrame(
        VkCommandBuffer cmd,
        uint32_t qSlot,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        float exposureScale,
        const UpwaysBandParams& band,
        const UpwaysCameraMotion& cameraMotion,
        uint32_t flags
    );

    struct V8State;
    struct V8StateDeleter { void operator()(V8State*) const noexcept; };
    void initV8StaticResources(const UpwaysStudentShaders& shaders, const std::string& weightsPath);
    void initV8LrBuffers();
    void initV8HrBuffers();
    void zeroV8PendingBuffers(VkCommandBuffer cmd);
    void refreshV8Descriptors();
    void destroyV8Resources();
    void recordV8Frame(
        VkCommandBuffer cmd,
        uint32_t qSlot,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        float exposureScale,
        const UpwaysBandParams& band,
        const UpwaysCameraMotion& cameraMotion,
        uint32_t flags
    );

    struct S3State;
    struct S3StateDeleter { void operator()(S3State*) const noexcept; };
    void initS3StaticResources(const UpwaysStudentShaders& shaders, const std::string& weightsPath);
    void initS3LrBuffers();
    void initS3HrBuffers();
    void zeroS3PendingBuffers(VkCommandBuffer cmd);
    void refreshS3Descriptors();
    void destroyS3Resources();
    void recordS3Frame(
        VkCommandBuffer cmd,
        uint32_t qSlot,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        float exposureScale,
        const UpwaysBandParams& band,
        const UpwaysCameraMotion& cameraMotion,
        uint32_t flags
    );

    struct S4State;
    struct S4StateDeleter { void operator()(S4State*) const noexcept; };
    void initS4StaticResources(const UpwaysStudentShaders& shaders, const std::string& weightsPath);
    void initS4LrBuffers();
    void initS4HrBuffers();
    void zeroS4PendingBuffers(VkCommandBuffer cmd);
    void refreshS4Descriptors();
    void destroyS4Resources();
    void recordS4Frame(
        VkCommandBuffer cmd,
        uint32_t qSlot,
        uint32_t frameIndex,
        bool resetHistory,
        glm::vec2 jitter,
        float exposureScale,
        const UpwaysBandParams& band,
        const UpwaysCameraMotion& cameraMotion,
        uint32_t flags
    );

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
    UpwaysModel            m_activeModel = UpwaysModel::Passthrough;
    std::string            m_weightsPath;
    double                 m_timestampPeriodNs = 1.0;
    VkDeviceSize           m_minStorageOffsetAlign = 64u;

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
    VkImageView m_hrPrimaryGuideView = VK_NULL_HANDLE;
    VkImageView m_hrSurfaceMvView    = VK_NULL_HANDLE;
    VkImageView m_hrSkipView         = VK_NULL_HANDLE;

    std::array<VkBuffer, 2>     m_bandPackBuffers{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_bandPackSizes{ 0u, 0u };

    VkDescriptorSetLayout          m_descLayout = VK_NULL_HANDLE;
    VkDescriptorPool               m_descPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descSets{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkPipelineLayout               m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline                     m_pipeline = VK_NULL_HANDLE;

    // Live 10-pass UpwaysStudent Wave32 FP16 WMMA resources
    uint32_t m_stLrStride = 0u;
    uint32_t m_stL1W = 0u;
    uint32_t m_stL1H = 0u;
    uint32_t m_stL1Stride = 0u;
    uint32_t m_stSlot = 0u;
    glm::vec2 m_stPrevJitter{ 0.0f, 0.0f };
    bool m_stLrBuffersZeroed = false;
    bool m_stHrBuffersZeroed = false;

    struct WeightSlice {
        VkDeviceSize offset = 0u;
        VkDeviceSize size = 0u;
    };
    std::unique_ptr<Buffer> m_stWeightsBuffer;
    std::array<WeightSlice, 14> m_stWeightSlices{};

    std::array<std::unique_ptr<Buffer>, 2> m_stLrState;
    std::array<std::unique_ptr<Buffer>, 2> m_stHrState;
    std::unique_ptr<Buffer> m_stXIn;
    std::unique_ptr<Buffer> m_stLrAux;
    std::unique_ptr<Buffer> m_stLrWarp;
    std::unique_ptr<Buffer> m_stLrGeom;
    std::unique_ptr<Buffer> m_stTmp0;
    std::unique_ptr<Buffer> m_stF0;
    std::unique_ptr<Buffer> m_stTmp1;
    std::unique_ptr<Buffer> m_stF1;
    std::unique_ptr<Buffer> m_stAcc;
    std::unique_ptr<Buffer> m_stRawOut;
    std::unique_ptr<Buffer> m_stFilt1;
    std::unique_ptr<Buffer> m_stOkLr;
    std::unique_ptr<Buffer> m_stMoments;
    std::unique_ptr<Buffer> m_stResPack;

    VkDescriptorPool m_stDescPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stPreSl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_st4Sl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stL1Sl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stL0Sl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stAtrSl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stUpdSl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stMomSl = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_stHrSl = VK_NULL_HANDLE;

    VkPipelineLayout m_stPrePl = VK_NULL_HANDLE;
    VkPipelineLayout m_stDwPl = VK_NULL_HANDLE;
    VkPipelineLayout m_stPw1Pl = VK_NULL_HANDLE;
    VkPipelineLayout m_stL1Pl = VK_NULL_HANDLE;
    VkPipelineLayout m_stL0Pl = VK_NULL_HANDLE;
    VkPipelineLayout m_stAtrPl = VK_NULL_HANDLE;
    VkPipelineLayout m_stUpdPl = VK_NULL_HANDLE;
    VkPipelineLayout m_stMomPl = VK_NULL_HANDLE;
    VkPipelineLayout m_stHrPl = VK_NULL_HANDLE;

    VkPipeline m_stPrePipeline = VK_NULL_HANDLE;
    VkPipeline m_stDw0Pipeline = VK_NULL_HANDLE;
    VkPipeline m_stPw1Pipeline = VK_NULL_HANDLE;
    VkPipeline m_stDw1Pipeline = VK_NULL_HANDLE;
    VkPipeline m_stL1Pipeline = VK_NULL_HANDLE;
    VkPipeline m_stL0Pipeline = VK_NULL_HANDLE;
    VkPipeline m_stAtrPipeline = VK_NULL_HANDLE;
    VkPipeline m_stUpdPipeline = VK_NULL_HANDLE;
    VkPipeline m_stMomPipeline = VK_NULL_HANDLE;
    VkPipeline m_stHrPipeline = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, 2> m_stPreSets{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSet m_stDw0Set = VK_NULL_HANDLE;
    VkDescriptorSet m_stPw1Set = VK_NULL_HANDLE;
    VkDescriptorSet m_stDw1Set = VK_NULL_HANDLE;
    VkDescriptorSet m_stL1Set = VK_NULL_HANDLE;
    VkDescriptorSet m_stL0Set = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_stAtrSets{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSet m_stUpdSet = VK_NULL_HANDLE;
    VkDescriptorSet m_stMomSet = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 4> m_stHrSets{ VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE };

    // UpwaysStudentMS (slim, UWSW v2) resources
    bool m_stIsMs = false;
    uint32_t m_stPadH = 0u;
    uint32_t m_stL2W = 0u;
    uint32_t m_stL2H = 0u;
    std::array<float, 6> m_msPenL2{};
    std::array<float, 6> m_msPenL1{};
    std::vector<WeightSlice> m_msWeightSlices;

    std::unique_ptr<Buffer> m_msRadRemod, m_msGuidesL0, m_msRadCurWarp, m_msRadAccBase, m_msPreAux;
    std::unique_ptr<Buffer> m_msGuidesL1, m_msRadL1, m_msAuxL1, m_msGL1;
    std::unique_ptr<Buffer> m_msGuidesL2, m_msRadL2, m_msAuxL2, m_msGL2;
    std::unique_ptr<Buffer> m_msL1A, m_msL1B, m_msL2A, m_msL2B, m_msL2Head, m_msRadL2Tmp, m_msRadL2Filt;
    std::unique_ptr<Buffer> m_msL2AtL1, m_msL1Head, m_msRadFiltL1, m_msH0, m_msRadAcc;

    VkDescriptorPool m_msDescPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_msSl2 = VK_NULL_HANDLE, m_msSl5 = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_msSl7 = VK_NULL_HANDLE, m_msSlPre = VK_NULL_HANDLE, m_msSlResLr = VK_NULL_HANDLE, m_msSl12 = VK_NULL_HANDLE;
    VkPipelineLayout m_msPlPre = VK_NULL_HANDLE, m_msPlPool = VK_NULL_HANDLE;
    VkPipelineLayout m_msPlPw = VK_NULL_HANDLE, m_msPlBlk = VK_NULL_HANDLE, m_msPlFilt = VK_NULL_HANDLE;
    VkPipelineLayout m_msPlUpL2 = VK_NULL_HANDLE, m_msPlL0Dec = VK_NULL_HANDLE, m_msPlResLr = VK_NULL_HANDLE;
    VkPipelineLayout m_msPlOkMom = VK_NULL_HANDLE, m_msPlHr = VK_NULL_HANDLE;

    VkPipeline m_msPrePipe = VK_NULL_HANDLE;
    VkPipeline m_msPool1Pipe = VK_NULL_HANDLE, m_msPool2Pipe = VK_NULL_HANDLE;
    VkPipeline m_msL1DownPipe = VK_NULL_HANDLE, m_msL1BlkD1Pipe = VK_NULL_HANDLE;
    VkPipeline m_msL2CatPipe = VK_NULL_HANDLE, m_msL2BlkD1Pipe = VK_NULL_HANDLE, m_msL2BlkD2Pipe = VK_NULL_HANDLE;
    VkPipeline m_msL2HeadPipe = VK_NULL_HANDLE, m_msFiltL2_1Pipe = VK_NULL_HANDLE, m_msFiltL2_2Pipe = VK_NULL_HANDLE;
    VkPipeline m_msUpL2DecPipe = VK_NULL_HANDLE, m_msL1HeadPipe = VK_NULL_HANDLE;
    VkPipeline m_msFiltL1Pipe = VK_NULL_HANDLE, m_msL0DecPipe = VK_NULL_HANDLE, m_msResLrPipe = VK_NULL_HANDLE;
    VkPipeline m_msOkMomPipe = VK_NULL_HANDLE, m_msHrPipe = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> m_msSets; // 2 phases * 20 sets (18 dispatches + 2 HR bandPack sets)

    std::unique_ptr<V8State, V8StateDeleter> m_v8State;
    std::unique_ptr<S3State, S3StateDeleter> m_s3State;
    std::unique_ptr<S4State, S4StateDeleter> m_s4State;

    VkQueryPool                       m_queryPool = VK_NULL_HANDLE;
    uint32_t                          m_querySlotCursor = 0u;
    std::array<bool, MAX_QUERY_SLOTS> m_querySlotPending{ false, false };
    UpwaysPassTimings                 m_lastTimings{};
};

} // namespace pathways
