#include "rt/UpwaysPipeline.hpp"

#include "core/Logger.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"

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

UpwaysModel UpwaysPipeline::selectModel(
    VkPhysicalDevice physicalDevice,
    UpwaysModel /*requested*/,
    VkInstance instance
) {
    const CoopMatrixSupport wmma = queryCoopMatrixSupport(physicalDevice, instance);
    if (!wmma.fp8 && !wmma.int8 && !wmma.fp16) {
        throw std::runtime_error(
            "UpwaysPipeline: GPU lacks Vulkan 1.4+ Wave32 16x16x16 VK_KHR_cooperative_matrix (RDNA 3/4 required)."
        );
    }
    return UpwaysModel::Passthrough;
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
        if (sup.fp16) return UpwaysComputePrecision::Fp16;
        throw std::runtime_error(
            "UpwaysPipeline: GPU lacks Wave32 16x16x16 VK_KHR_cooperative_matrix FP8/INT8/FP16 WMMA support."
        );
    };

    switch (requested) {
        case UpwaysPrecision::Fp8:
            if (sup.fp8) return UpwaysComputePrecision::Fp8;
            return pickAuto();
        case UpwaysPrecision::Int8:
            if (sup.int8) return UpwaysComputePrecision::Int8;
            return pickAuto();
        case UpwaysPrecision::Fp16:
            if (sup.fp16) return UpwaysComputePrecision::Fp16;
            return pickAuto();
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
    const std::vector<char>& passthroughSpv,
    const std::string& /*weightsPath*/,
    bool enableSuperRes,
    VkFormat imageFormat,
    UpwaysComputePrecision precision,
    uint32_t outputFullHeight
)
    : m_device(device)
    , m_physicalDevice(physicalDevice)
    , m_allocator(allocator)
    , m_inputWidth(std::max(1u, inputWidth))
    , m_inputHeight(std::max(1u, inputHeight))
    , m_outputWidth(std::max(1u, outputWidth))
    , m_outputHeight(std::max(1u, outputHeight))
    , m_outputFullHeight((outputFullHeight >= m_outputHeight) ? outputFullHeight : m_outputHeight)
    , m_enableSuperRes(enableSuperRes)
    , m_imageFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
    , m_precision(precision)
{
    (void)imageFormat;
    const CoopMatrixSupport sup = queryCoopMatrixSupport(m_physicalDevice, VK_NULL_HANDLE);
    if (!sup.fp8 && !sup.int8 && !sup.fp16) {
        throw std::runtime_error(
            "UpwaysPipeline: GPU lacks Vulkan 1.4+ Wave32 VK_KHR_cooperative_matrix support."
        );
    }

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_physicalDevice, &props);
    m_timestampPeriodNs = (props.limits.timestampPeriod > 0.0f)
        ? static_cast<double>(props.limits.timestampPeriod)
        : 1.0;

    constexpr VkImageUsageFlags kDummyUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_dummyR32ui    = std::make_unique<Image>(m_device, m_allocator, 1u, 1u, VK_FORMAT_R32_UINT, kDummyUsage);
    m_dummyRg32ui   = std::make_unique<Image>(m_device, m_allocator, 1u, 1u, VK_FORMAT_R32G32_UINT, kDummyUsage);
    m_dummyRgba32ui = std::make_unique<Image>(m_device, m_allocator, 1u, 1u, VK_FORMAT_R32G32B32A32_UINT, kDummyUsage);
    m_dummyR8       = std::make_unique<Image>(m_device, m_allocator, 1u, 1u, VK_FORMAT_R8_UNORM, kDummyUsage);
    m_dummyBandPackBuf = std::make_unique<Buffer>(
        m_allocator, 256ULL,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );

    initRenderResources();
    initDisplayResources();
    createDescriptorResources();
    refreshDescriptors();
    createPipeline(passthroughSpv);

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        m_queryPool = VK_NULL_HANDLE;
    }

    Logger::info(
        "UpwaysPipeline initialized: Vulkan 1.4+ Wave32 WMMA passthrough hook ({}x{} -> {}x{}, precision={}, adaptiveRayBudget=R8_UNORM).",
        m_inputWidth, m_inputHeight, m_outputWidth, m_outputFullHeight,
        upwaysPrecisionName(m_precision)
    );
}

UpwaysPipeline::~UpwaysPipeline() {
    if (m_device != VK_NULL_HANDLE) {
        if (m_queryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        }
        if (m_pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, m_pipeline, nullptr);
        }
        if (m_pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
        }
        if (m_descPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
        }
        if (m_descLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(m_device, m_descLayout, nullptr);
        }
    }
}

VkImageView UpwaysPipeline::getAdaptiveRayBudgetView() const noexcept {
    return m_adaptiveRayBudgetImage ? m_adaptiveRayBudgetImage->getImageView() : VK_NULL_HANDLE;
}

void UpwaysPipeline::initRenderResources() {
    constexpr VkImageUsageFlags kLrUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    m_cleanRadLrImage = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT, kLrUsage
    );
    m_adaptiveRayBudgetImage = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight,
        VK_FORMAT_R8_UNORM, kLrUsage
    );
    m_lrLayoutsInitialized = false;
    m_adaptiveCleared = false;
}

void UpwaysPipeline::initDisplayResources() {
    constexpr VkImageUsageFlags kOutUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    m_outputImage = std::make_unique<Image>(
        m_device, m_allocator, m_outputWidth, m_outputFullHeight,
        m_imageFormat, kOutUsage
    );
    m_displayLayoutInitialized = false;
}

void UpwaysPipeline::transitionInitialLayouts(VkCommandBuffer cmd) {
    VkClearColorValue zeroClear{};
    VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    if (!m_layoutsInitialized) {
        for (Image* dummy : { m_dummyR32ui.get(), m_dummyRg32ui.get(), m_dummyRgba32ui.get(), m_dummyR8.get() }) {
            if (!dummy) continue;
            dummy->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE, 0,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
            );
            vkCmdClearColorImage(cmd, dummy->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &colorRange);
            dummy->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
        m_layoutsInitialized = true;
    }

    if (!m_lrLayoutsInitialized) {
        if (m_cleanRadLrImage) {
            m_cleanRadLrImage->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
        if (m_adaptiveRayBudgetImage) {
            m_adaptiveRayBudgetImage->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_NONE, 0,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
            );
            vkCmdClearColorImage(cmd, m_adaptiveRayBudgetImage->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &colorRange);
            m_adaptiveRayBudgetImage->transitionLayout(
                cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
            m_adaptiveCleared = true;
        }
        m_lrLayoutsInitialized = true;
    }

    if (!m_displayLayoutInitialized && m_outputImage) {
        m_outputImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        m_displayLayoutInitialized = true;
    }
}

void UpwaysPipeline::createDescriptorResources() {
    std::array<VkDescriptorSetLayoutBinding, 10> bindings{};
    for (uint32_t i = 0; i < 9u; ++i) {
        bindings[i] = { i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    }
    bindings[9] = { 9u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };

    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    dslInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_descLayout) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create descriptor set layout!");
    }

    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0] = { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 24u };
    poolSizes[1] = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4u };
    VkDescriptorPoolCreateInfo dpInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpInfo.maxSets = 2u;
    dpInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &dpInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create descriptor pool!");
    }

    std::array<VkDescriptorSetLayout, 2> layouts{ m_descLayout, m_descLayout };
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 2u;
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, m_descSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to allocate descriptor sets!");
    }
}

void UpwaysPipeline::refreshDescriptors() {
    if (m_descSets[0] == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage || !m_adaptiveRayBudgetImage) {
        return;
    }

    const VkImageView irrView  = (m_mlIrradianceView   != VK_NULL_HANDLE) ? m_mlIrradianceView   : m_dummyRg32ui->getImageView();
    const VkImageView pgView   = (m_mlPrimaryGuideView != VK_NULL_HANDLE) ? m_mlPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView mvView   = (m_mlSurfaceMvView    != VK_NULL_HANDLE) ? m_mlSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView dhdView  = (m_mlDiffHitDistView  != VK_NULL_HANDLE) ? m_mlDiffHitDistView  : m_dummyR8->getImageView();
    const VkImageView vmvView  = (m_mlSpecVmvView      != VK_NULL_HANDLE) ? m_mlSpecVmvView      : m_dummyRg32ui->getImageView();
    const VkImageView skipView = (m_mlSkipCompactView  != VK_NULL_HANDLE) ? m_mlSkipCompactView  : m_dummyR32ui->getImageView();

    std::array<VkDescriptorImageInfo, 9> imgInfos{};
    imgInfos[0] = { VK_NULL_HANDLE, irrView,  VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[1] = { VK_NULL_HANDLE, pgView,   VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[2] = { VK_NULL_HANDLE, mvView,   VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[3] = { VK_NULL_HANDLE, dhdView,  VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[4] = { VK_NULL_HANDLE, vmvView,  VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[5] = { VK_NULL_HANDLE, skipView, VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[6] = { VK_NULL_HANDLE, m_outputImage->getImageView(),             VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[7] = { VK_NULL_HANDLE, m_cleanRadLrImage->getImageView(),         VK_IMAGE_LAYOUT_GENERAL };
    imgInfos[8] = { VK_NULL_HANDLE, m_adaptiveRayBudgetImage->getImageView(),  VK_IMAGE_LAYOUT_GENERAL };

    for (uint32_t slot = 0; slot < 2u; ++slot) {
        const VkBuffer packBuf = (m_bandPackBuffers[slot] != VK_NULL_HANDLE)
            ? m_bandPackBuffers[slot]
            : m_dummyBandPackBuf->getBuffer();
        const VkDeviceSize packSz = (m_bandPackBuffers[slot] != VK_NULL_HANDLE && m_bandPackSizes[slot] > 0u)
            ? m_bandPackSizes[slot]
            : m_dummyBandPackBuf->getSize();
        VkDescriptorBufferInfo bufInfo{ packBuf, 0u, packSz };

        std::array<VkWriteDescriptorSet, 10> writes{};
        for (uint32_t b = 0; b < 9u; ++b) {
            writes[b] = {
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
                m_descSets[slot], b, 0u, 1u,
                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgInfos[b], nullptr, nullptr
            };
        }
        writes[9] = {
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
            m_descSets[slot], 9u, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfo, nullptr
        };
        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void UpwaysPipeline::createPipeline(const std::vector<char>& passthroughSpv) {
    if (passthroughSpv.empty() || (passthroughSpv.size() % 4u) != 0u) {
        throw std::runtime_error("UpwaysPipeline: Invalid SPIR-V byte array provided for upways_passthrough.comp.spv!");
    }

    VkPushConstantRange pcRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(UpwaysPassthroughPushConstants) };
    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &m_descLayout;
    plInfo.pushConstantRangeCount = 1u;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create pipeline layout!");
    }

    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = passthroughSpv.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(passthroughSpv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &sm) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create shader module!");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSubgroup{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    reqSubgroup.requiredSubgroupSize = 32u;

    VkComputePipelineCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpInfo.layout = m_pipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.pNext = &reqSubgroup;
    cpInfo.stage.flags = 0;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = sm;
    cpInfo.stage.pName = "main";

    const VkResult res = vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1u, &cpInfo, nullptr, &m_pipeline);
    vkDestroyShaderModule(m_device, sm, nullptr);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create Wave32 passthrough compute pipeline!");
    }
}

void UpwaysPipeline::resize(
    uint32_t inputWidth,
    uint32_t inputHeight,
    uint32_t outputWidth,
    uint32_t outputHeight,
    bool enableSuperRes,
    uint32_t outputFullHeight
) {
    const uint32_t newInW = std::max(1u, inputWidth);
    const uint32_t newInH = std::max(1u, inputHeight);
    const uint32_t newOutW = std::max(1u, outputWidth);
    const uint32_t newOutH = std::max(1u, outputHeight);
    const uint32_t newOutFullH = (outputFullHeight >= newOutH) ? outputFullHeight : newOutH;

    const bool lrChanged = (newInW != m_inputWidth) || (newInH != m_inputHeight);
    const bool hrChanged = (newOutW != m_outputWidth) || (newOutFullH != m_outputFullHeight);

    m_inputWidth = newInW;
    m_inputHeight = newInH;
    m_outputWidth = newOutW;
    m_outputHeight = newOutH;
    m_outputFullHeight = newOutFullH;
    m_enableSuperRes = enableSuperRes;

    if (lrChanged) {
        initRenderResources();
        m_historyValid = false;
    }
    if (hrChanged) {
        initDisplayResources();
        m_historyValid = false;
    }
    if (lrChanged || hrChanged) {
        refreshDescriptors();
    }
}

void UpwaysPipeline::updateDescriptors(
    VkImageView mlIrradianceView,
    VkImageView mlPrimaryGuideView,
    VkImageView mlSurfaceMvView,
    VkImageView mlDiffHitDistView,
    VkImageView mlSpecVmvView,
    VkImageView mlSkipCompactView
) {
    m_mlIrradianceView   = mlIrradianceView;
    m_mlPrimaryGuideView = mlPrimaryGuideView;
    m_mlSurfaceMvView    = mlSurfaceMvView;
    m_mlDiffHitDistView  = mlDiffHitDistView;
    m_mlSpecVmvView      = mlSpecVmvView;
    m_mlSkipCompactView  = mlSkipCompactView;
    refreshDescriptors();
}

void UpwaysPipeline::setBandPackTargets(
    VkBuffer slot0Buffer,
    VkDeviceSize slot0Size,
    VkBuffer slot1Buffer,
    VkDeviceSize slot1Size
) {
    m_bandPackBuffers[0] = slot0Buffer;
    m_bandPackSizes[0] = slot0Size;
    m_bandPackBuffers[1] = (slot1Buffer != VK_NULL_HANDLE) ? slot1Buffer : slot0Buffer;
    m_bandPackSizes[1] = (slot1Buffer != VK_NULL_HANDLE) ? slot1Size : slot0Size;
    refreshDescriptors();
}

void UpwaysPipeline::collectQueryResults(uint32_t slot) {
    if (m_queryPool == VK_NULL_HANDLE || !m_querySlotPending[slot]) {
        return;
    }
    uint64_t ts[QUERIES_PER_SLOT]{};
    const VkResult qr = vkGetQueryPoolResults(
        m_device, m_queryPool,
        slot * QUERIES_PER_SLOT, QUERIES_PER_SLOT,
        sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );
    if (qr == VK_SUCCESS && ts[1] >= ts[0]) {
        const double ms = static_cast<double>(ts[1] - ts[0]) * m_timestampPeriodNs * 1e-6;
        m_lastTimings.prepMs = 0.0;
        m_lastTimings.denoiserMs = 0.0;
        m_lastTimings.upscalerMs = 0.0;
        m_lastTimings.resolveMs = ms;
        m_lastTimings.totalMs = ms;
        m_lastTimings.valid = true;
        m_querySlotPending[slot] = false;
    }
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
    const UpwaysCameraMotion& /*cameraMotion*/
) {
    transitionInitialLayouts(cmd);

    const uint32_t qSlot = m_querySlotCursor % MAX_QUERY_SLOTS;
    m_querySlotCursor = (m_querySlotCursor + 1u) % MAX_QUERY_SLOTS;
    collectQueryResults(qSlot);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qSlot * QUERIES_PER_SLOT, QUERIES_PER_SLOT);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 0u);
    }

    VkMemoryBarrier2 inBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    inBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    inBar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    inBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    inBar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo inDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    inDep.memoryBarrierCount = 1u;
    inDep.pMemoryBarriers = &inBar;
    vkCmdPipelineBarrier2(cmd, &inDep);

    uint32_t flags = 0u;
    if (resetHistory || !m_historyValid) {
        flags |= UPWAYS_FLAG_RESET_HISTORY;
    }
    const bool effectiveSr = !coupledWithExternalUpscaler &&
                             (m_enableSuperRes || m_inputWidth != m_outputWidth || m_inputHeight != m_outputHeight);
    if (effectiveSr) {
        flags |= UPWAYS_FLAG_ENABLE_SUPERRES;
    }
    if (zeroResidualMode) {
        flags |= UPWAYS_FLAG_ZERO_RESIDUAL_MODE;
    }
    const uint32_t packSlot = band.bandPackSlot % 2u;
    if (band.fusedBandPack && m_bandPackBuffers[packSlot] != VK_NULL_HANDLE) {
        flags |= UPWAYS_FLAG_FUSED_BAND_PACK | UPWAYS_FLAG_SKIP_DISPLAY_IMG;
    }
    if (m_writeAdaptiveRayBudget) {
        flags |= UPWAYS_FLAG_WRITE_ADAPTIVE_BUDGET;
    }

    UpwaysPassthroughPushConstants pc{};
    pc.lrWidth       = m_inputWidth;
    pc.lrHeight      = m_inputHeight;
    pc.hrWidth       = m_outputWidth;
    pc.hrHeight      = m_outputHeight;
    pc.jitterX       = jitter.x;
    pc.jitterY       = jitter.y;
    pc.frameIndex    = frameIndex;
    pc.flags         = flags;
    pc.bandLrY0      = band.bandLrY0;
    pc.bandHrY0      = band.bandHrY0;
    pc.fullLrHeight  = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    pc.fullHrHeight  = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    pc.keepHrYStart  = band.keepHrYStart;
    pc.keepHrYEnd    = (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight;
    pc.exposureScale = exposureScale;
    pc.pad0          = 0u;

    const uint32_t dispatchW = std::max(m_inputWidth, m_outputWidth);
    const uint32_t dispatchH = std::max(m_inputHeight, m_outputHeight);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u, 1u, &m_descSets[packSlot], 0u, nullptr);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (dispatchW + 7u) / 8u, (dispatchH + 7u) / 8u, 1u);

    VkMemoryBarrier2 outBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    outBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    outBar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    outBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    outBar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    VkDependencyInfo outDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    outDep.memoryBarrierCount = 1u;
    outDep.pMemoryBarriers = &outBar;
    vkCmdPipelineBarrier2(cmd, &outDep);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
        m_querySlotPending[qSlot] = true;
    }
    m_historyValid = true;
}

} // namespace pathways
