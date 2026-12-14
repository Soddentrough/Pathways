#include "UpwaysPipeline.hpp"

#include "core/Logger.hpp"
#include "rt/UpwaysDeckEngine.hpp"
#include "rt/UpwaysV6Engine.hpp"

#include <atomic>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace pathways {

namespace {

struct CoopMatrixSupport {
    bool fp8 = false;
    bool int8 = false;
    bool fp16 = false;
};

CoopMatrixSupport queryCoopMatrixSupport(VkPhysicalDevice physicalDevice, VkInstance instance) {
    CoopMatrixSupport sup{};
    if (physicalDevice == VK_NULL_HANDLE) {
        return sup;
    }

    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> exts(extCount);
    if (extCount > 0) {
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &extCount, exts.data());
    }
    auto hasExt = [&](const char* name) {
        for (const auto& ext : exts) {
            if (std::strcmp(ext.extensionName, name) == 0) {
                return true;
            }
        }
        return false;
    };
    const bool hasCoopExt = hasExt(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
#ifdef VK_EXT_shader_float8
    const bool hasFloat8Ext = hasExt(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
#else
    const bool hasFloat8Ext = false;
#endif
    if (!hasCoopExt) {
        return sup;
    }

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopFeatures{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
    };
    VkPhysicalDeviceVulkan13Features vk13Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
    };
    VkPhysicalDeviceVulkan12Features vk12Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    };
    VkPhysicalDeviceVulkan11Features vk11Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES
    };

    vk11Features.pNext = &vk12Features;
    vk12Features.pNext = &vk13Features;
    vk13Features.pNext = &coopFeatures;
#ifdef VK_EXT_shader_float8
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT
    };
    coopFeatures.pNext = &float8Features;
#endif

    VkPhysicalDeviceFeatures2 features2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    features2.pNext = &vk11Features;
    vkGetPhysicalDeviceFeatures2(physicalDevice, &features2);

    if (vk13Features.subgroupSizeControl != VK_TRUE || coopFeatures.cooperativeMatrix != VK_TRUE) {
        return sup;
    }

#ifdef VK_EXT_shader_float8
    const bool featFp8 = hasFloat8Ext &&
                         (float8Features.shaderFloat8 == VK_TRUE) &&
                         (float8Features.shaderFloat8CooperativeMatrix == VK_TRUE);
#else
    const bool featFp8 = false;
    (void)hasFloat8Ext;
#endif
    const bool featInt8 = (vk12Features.shaderInt8 == VK_TRUE) &&
                          (vk12Features.storageBuffer8BitAccess == VK_TRUE) &&
                          (vk12Features.shaderFloat16 == VK_TRUE);
    const bool featFp16 = (vk12Features.shaderFloat16 == VK_TRUE) &&
                          (vk11Features.storageBuffer16BitAccess == VK_TRUE);

    bool propFp8 = featFp8;
    bool propInt8 = featInt8;
    bool propFp16 = featFp16;

    if (instance != VK_NULL_HANDLE) {
        auto pfnGetCoopProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (pfnGetCoopProps != nullptr) {
            uint32_t propCount = 0;
            if (pfnGetCoopProps(physicalDevice, &propCount, nullptr) == VK_SUCCESS && propCount > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> coopProps(propCount);
                for (auto& cp : coopProps) {
                    cp = {};
                    cp.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                }
                if (pfnGetCoopProps(physicalDevice, &propCount, coopProps.data()) == VK_SUCCESS) {
                    propFp8 = false;
                    propInt8 = false;
                    propFp16 = false;
                    for (const auto& cp : coopProps) {
                        if (cp.scope != VK_SCOPE_SUBGROUP_KHR ||
                            cp.MSize != 16u || cp.NSize != 16u || cp.KSize != 16u) {
                            continue;
                        }
#ifdef VK_EXT_shader_float8
                        if (cp.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                            cp.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                            cp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            propFp8 = true;
                        }
#endif
                        if (cp.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                            propInt8 = true;
                        }
                        if (cp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            propFp16 = true;
                        }
                    }
                }
            }
        }
    }

    sup.fp8 = featFp8 && propFp8;
    sup.int8 = featInt8 && propInt8;
    sup.fp16 = featFp16 && propFp16;
    return sup;
}

} // namespace

bool UpwaysPipeline::supportsFp8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance) {
    return queryCoopMatrixSupport(physicalDevice, instance).fp8;
}

bool UpwaysPipeline::supportsInt8CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance) {
    return queryCoopMatrixSupport(physicalDevice, instance).int8;
}

bool UpwaysPipeline::supportsFp16CoopMatrix(VkPhysicalDevice physicalDevice, VkInstance instance) {
    return queryCoopMatrixSupport(physicalDevice, instance).fp16;
}

bool UpwaysPipeline::supportsDeckDp4a(VkPhysicalDevice physicalDevice) {
    if (physicalDevice == VK_NULL_HANDLE) {
        return false;
    }
    VkPhysicalDeviceVulkan13Features vk13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features vk12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features vk11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    vk11.pNext = &vk12;
    vk12.pNext = &vk13;
    VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &vk11;
    vkGetPhysicalDeviceFeatures2(physicalDevice, &f2);

    VkPhysicalDeviceVulkan13Properties vk13Props{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
    VkPhysicalDeviceSubgroupProperties subgroupProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    subgroupProps.pNext = &vk13Props;
    VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    p2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(physicalDevice, &p2);

    return (vk13.shaderIntegerDotProduct == VK_TRUE) &&
           (vk13Props.integerDotProduct4x8BitPackedSignedAccelerated == VK_TRUE) &&
           (vk12.shaderInt8 == VK_TRUE) &&
           (vk12.storageBuffer8BitAccess == VK_TRUE) &&
           (vk12.shaderFloat16 == VK_TRUE) &&
           (vk11.storageBuffer16BitAccess == VK_TRUE) &&
           ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
           ((subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);
}

UpwaysModel UpwaysPipeline::selectModel(
    VkPhysicalDevice physicalDevice,
    UpwaysModel requested,
    VkInstance instance
) {
    const CoopMatrixSupport wmma = queryCoopMatrixSupport(physicalDevice, instance);
    const bool hasWmma = wmma.fp8 || wmma.int8;
    const bool hasDeck = supportsDeckDp4a(physicalDevice);

    auto pickAuto = [&]() -> UpwaysModel {
        if (hasWmma) return UpwaysModel::V6;
        if (hasDeck) return UpwaysModel::DeckLite;
        throw std::runtime_error(
            "UpwaysPipeline: GPU lacks both Wave32 VK_KHR_cooperative_matrix (v6.4) and Vulkan 1.3 DP4a (Deck Lite)."
        );
    };

    static std::atomic<uint32_t> s_modelWarnMask{ 0u };
    auto warnOnce = [&](uint32_t bit, const char* msg) {
        if ((s_modelWarnMask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
            Logger::warn("{}", msg);
        }
    };

    switch (requested) {
        case UpwaysModel::V6:
            if (hasWmma) return UpwaysModel::V6;
            if (hasDeck) {
                warnOnce(1u, "UpwaysPipeline: Requested model 'v6.4' (WMMA) is unsupported on this GPU; falling back to 'Deck Lite INT8 DP4a'.");
                return UpwaysModel::DeckLite;
            }
            return pickAuto();
        case UpwaysModel::DeckLite:
            if (hasDeck) return UpwaysModel::DeckLite;
            if (hasWmma) {
                warnOnce(2u, "UpwaysPipeline: Requested model 'Deck Lite' (DP4a) is unsupported on this GPU; falling back to 'v6.4 GenSS-RT WMMA'.");
                return UpwaysModel::V6;
            }
            return pickAuto();
        case UpwaysModel::Auto:
        default:
            return pickAuto();
    }
}

UpwaysComputePrecision UpwaysPipeline::selectPrecision(
    VkPhysicalDevice physicalDevice,
    UpwaysPrecision requested,
    VkInstance instance
) {
    const CoopMatrixSupport sup = queryCoopMatrixSupport(physicalDevice, instance);
    auto pickAuto = [&]() -> UpwaysComputePrecision {
        if (sup.fp8) return UpwaysComputePrecision::Fp8;
        if (sup.int8) return UpwaysComputePrecision::Int8;
        throw std::runtime_error(
            "UpwaysPipeline v6.3: GPU lacks Wave32 16x16x16 VK_KHR_cooperative_matrix FP8/INT8 WMMA support."
        );
    };

    auto shouldWarnFallback = [&](UpwaysComputePrecision fallback) -> bool {
        static std::atomic<uint32_t> s_warnedMask{ 0u };
        const uint32_t reqIdx = (requested == UpwaysPrecision::Fp8) ? 1u
                              : (requested == UpwaysPrecision::Int8) ? 2u
                              : 0u;
        const uint32_t fbIdx = (fallback == UpwaysComputePrecision::Fp8) ? 0u
                             : (fallback == UpwaysComputePrecision::Int8) ? 1u
                             : 2u;
        const uint32_t bit = 1u << (reqIdx * 4u + fbIdx);
        return (s_warnedMask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u;
    };

    switch (requested) {
        case UpwaysPrecision::Fp8:
            if (sup.fp8) return UpwaysComputePrecision::Fp8;
            {
                const UpwaysComputePrecision fallback = pickAuto();
                if (shouldWarnFallback(fallback)) {
                    Logger::warn("UpwaysPipeline v6.3: Requested precision 'fp8' is unsupported on this GPU; falling back to '{}'.",
                                 upwaysPrecisionDisplayName(fallback));
                }
                return fallback;
            }
        case UpwaysPrecision::Int8:
            if (sup.int8) return UpwaysComputePrecision::Int8;
            {
                const UpwaysComputePrecision fallback = pickAuto();
                if (shouldWarnFallback(fallback)) {
                    Logger::warn("UpwaysPipeline v6.3: Requested precision 'int8' is unsupported on this GPU; falling back to '{}'.",
                                 upwaysPrecisionDisplayName(fallback));
                }
                return fallback;
            }
        case UpwaysPrecision::Auto:
        default:
            return pickAuto();
    }
}

UpwaysPipeline::UpwaysPipeline(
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
    const std::string& weightsPath,
    bool enableSuperRes,
    VkFormat imageFormat,
    UpwaysComputePrecision precision,
    uint32_t outputFullHeight
)
    : m_v6Engine(std::make_unique<UpwaysV6Engine>(
          device, physicalDevice, allocator,
          inputWidth, inputHeight, outputWidth, outputHeight,
          v6PrepSpv, v6S1IllumSpv, v6S2EncSpv, v6S3SanaFlowSpv,
          v6S2DecSpv, v6S2HeadSpv, v6L0ResolveSpv, v6S4HrResolveSpv,
          weightsPath, enableSuperRes, imageFormat, precision, outputFullHeight
      )) {}

UpwaysPipeline::UpwaysPipeline(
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
    const std::string& weightsPath,
    bool enableSuperRes,
    VkFormat imageFormat,
    uint32_t outputFullHeight
)
    : m_deckEngine(std::make_unique<UpwaysDeckEngine>(
          device, physicalDevice, allocator,
          inputWidth, inputHeight, outputWidth, outputHeight,
          deckPrepSpv, deckPwSpv, deckDwSpv, deckL0ResolveSpv, deckS4HrResolveSpv,
          weightsPath, enableSuperRes, imageFormat, outputFullHeight
      )) {}

UpwaysPipeline::~UpwaysPipeline() = default;

void UpwaysPipeline::transitionInitialLayouts(VkCommandBuffer cmd) {
    if (m_v6Engine) m_v6Engine->transitionInitialLayouts(cmd);
    if (m_deckEngine) m_deckEngine->transitionInitialLayouts(cmd);
}

void UpwaysPipeline::resize(
    uint32_t inputWidth,
    uint32_t inputHeight,
    uint32_t outputWidth,
    uint32_t outputHeight,
    bool enableSuperRes,
    uint32_t outputFullHeight
) {
    if (m_v6Engine) m_v6Engine->resize(inputWidth, inputHeight, outputWidth, outputHeight, enableSuperRes, outputFullHeight);
    if (m_deckEngine) m_deckEngine->resize(inputWidth, inputHeight, outputWidth, outputHeight, enableSuperRes, outputFullHeight);
}

void UpwaysPipeline::updateDescriptors(
    VkImageView mlIrradianceView,
    VkImageView mlPrimaryGuideView,
    VkImageView mlSurfaceMvView,
    VkImageView mlDiffHitDistView,
    VkImageView mlSpecVmvView,
    VkImageView mlSkipCompactView
) {
    if (m_v6Engine) {
        m_v6Engine->updateDescriptors(
            mlIrradianceView, mlPrimaryGuideView, mlSurfaceMvView,
            mlDiffHitDistView, mlSpecVmvView, mlSkipCompactView
        );
    }
    if (m_deckEngine) {
        m_deckEngine->updateDescriptors(
            mlIrradianceView, mlPrimaryGuideView, mlSurfaceMvView,
            mlDiffHitDistView, mlSpecVmvView, mlSkipCompactView
        );
    }
}

void UpwaysPipeline::setBandPackTargets(
    VkBuffer slot0Buffer,
    VkDeviceSize slot0Size,
    VkBuffer slot1Buffer,
    VkDeviceSize slot1Size
) {
    if (m_v6Engine) m_v6Engine->setBandPackTargets(slot0Buffer, slot0Size, slot1Buffer, slot1Size);
    if (m_deckEngine) m_deckEngine->setBandPackTargets(slot0Buffer, slot0Size, slot1Buffer, slot1Size);
}

void UpwaysPipeline::recordFrame(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    bool resetHistory,
    glm::vec2 jitter,
    bool coupledWithExternalUpscaler,
    bool zeroResidualMode,
    float exposureScale,
    const UpwaysBandParams& band,
    const UpwaysCameraMotion& cameraMotion
) {
    if (m_v6Engine) {
        m_v6Engine->recordFrame(
            cmd, frameIndex, resetHistory, jitter,
            coupledWithExternalUpscaler, zeroResidualMode, exposureScale, band, cameraMotion
        );
    }
    if (m_deckEngine) {
        m_deckEngine->recordFrame(
            cmd, frameIndex, resetHistory, jitter,
            coupledWithExternalUpscaler, zeroResidualMode, exposureScale, band, cameraMotion
        );
    }
}

Image* UpwaysPipeline::getOutputImage() const {
    if (m_v6Engine) return m_v6Engine->getOutputImage();
    return m_deckEngine ? m_deckEngine->getOutputImage() : nullptr;
}

Image* UpwaysPipeline::getCleanRadLrImage() const {
    if (m_v6Engine) return m_v6Engine->getCleanRadLrImage();
    return m_deckEngine ? m_deckEngine->getCleanRadLrImage() : nullptr;
}

uint32_t UpwaysPipeline::getInputWidth() const {
    if (m_v6Engine) return m_v6Engine->getInputWidth();
    return m_deckEngine ? m_deckEngine->getInputWidth() : 0u;
}

uint32_t UpwaysPipeline::getInputHeight() const {
    if (m_v6Engine) return m_v6Engine->getInputHeight();
    return m_deckEngine ? m_deckEngine->getInputHeight() : 0u;
}

uint32_t UpwaysPipeline::getOutputWidth() const {
    if (m_v6Engine) return m_v6Engine->getOutputWidth();
    return m_deckEngine ? m_deckEngine->getOutputWidth() : 0u;
}

uint32_t UpwaysPipeline::getOutputHeight() const {
    if (m_v6Engine) return m_v6Engine->getOutputHeight();
    return m_deckEngine ? m_deckEngine->getOutputHeight() : 0u;
}

uint32_t UpwaysPipeline::getOutputFullHeight() const {
    if (m_v6Engine) return m_v6Engine->getOutputFullHeight();
    return m_deckEngine ? m_deckEngine->getOutputFullHeight() : 0u;
}

bool UpwaysPipeline::isSuperResEnabled() const {
    if (m_v6Engine) return m_v6Engine->isSuperResEnabled();
    return m_deckEngine ? m_deckEngine->isSuperResEnabled() : false;
}

bool UpwaysPipeline::isHistoryValid() const {
    if (m_v6Engine) return m_v6Engine->isHistoryValid();
    return m_deckEngine ? m_deckEngine->isHistoryValid() : false;
}

UpwaysModel UpwaysPipeline::getModel() const {
    return m_deckEngine ? UpwaysModel::DeckLite : UpwaysModel::V6;
}

UpwaysComputePrecision UpwaysPipeline::getPrecision() const {
    if (m_v6Engine) return m_v6Engine->getPrecision();
    return UpwaysComputePrecision::Int8;
}

bool UpwaysPipeline::isInitialized() const {
    if (m_v6Engine) return m_v6Engine->isInitialized();
    return m_deckEngine ? m_deckEngine->isInitialized() : false;
}

const UpwaysPassTimings& UpwaysPipeline::getLastPassTimings() const {
    static const UpwaysPassTimings kEmpty{};
    if (m_v6Engine) return m_v6Engine->getLastPassTimings();
    return m_deckEngine ? m_deckEngine->getLastPassTimings() : kEmpty;
}

} // namespace pathways
