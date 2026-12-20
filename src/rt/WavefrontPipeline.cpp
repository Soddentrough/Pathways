#include "rt/WavefrontPipeline.hpp"
#include "core/Logger.hpp"
#include "vulkan/GpuDebugLabel.hpp"
#include "vulkan/Image.hpp"
#include <array>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <cstdlib>
#include <sstream>

namespace pathways {

WavefrontPipeline::WavefrontPipeline(VkDevice device, VmaAllocator allocator,
                                     uint32_t width, uint32_t height,
                                     const std::vector<char>& classifyCode,
                                     const std::vector<char>& intersectCode,
                                     const std::vector<char>& shadeCode,
                                     const std::vector<char>& shadowCode,
                                     const std::vector<char>& shadeDiffuseCode,
                                     const std::vector<char>& shadeDielectricCode,
                                     const std::vector<char>& shadeComplexCode,
                                     const std::vector<char>& shadeEmissiveCode,
                                     bool supportsExecutionSet,
                                     const std::vector<char>& shadeDiffuseSecCode,
                                     const std::vector<char>& shadeComplexSecCode,
                                     bool enableDgcPreprocess,
                                     bool supportsSubgroupSizeControl,
                                     uint32_t maxBatchPixels,
                                     VkPipelineCache pipelineCache,
                                     const std::vector<char>& shadeDielectricSecCode)
    : m_device(device), m_allocator(allocator), m_pipelineCache(pipelineCache), m_width(width), m_height(height),
      m_maxBatchPixels(maxBatchPixels),
      m_supportsExecutionSet(supportsExecutionSet), m_enableDgcPreprocess(enableDgcPreprocess),
      m_supportsSubgroupSizeControl(supportsSubgroupSizeControl) {

    const char* statsEnv = std::getenv("PATHWAYS_PIPELINE_STATS");
    if (statsEnv && std::strcmp(statsEnv, "0") != 0 && *statsEnv != '\0') {
        m_pfnGetPipeExecProps = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
            vkGetDeviceProcAddr(m_device, "vkGetPipelineExecutablePropertiesKHR"));
        m_pfnGetPipeExecStats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
            vkGetDeviceProcAddr(m_device, "vkGetPipelineExecutableStatisticsKHR"));
        m_capturePipelineStats = (m_pfnGetPipeExecProps != nullptr && m_pfnGetPipeExecStats != nullptr);
        if (m_capturePipelineStats) {
            Logger::info("WavefrontPipeline: PATHWAYS_PIPELINE_STATS active (VK_KHR_pipeline_executable_properties).");
        } else {
            Logger::warn("WavefrontPipeline: PATHWAYS_PIPELINE_STATS=1 requested, but VK_KHR_pipeline_executable_properties functions are unavailable.");
        }
    }

    if (const char* cohEnv = std::getenv("PATHWAYS_COHERENCE_SORT")) {
        char* endPtr = nullptr;
        unsigned long parsed = std::strtoul(cohEnv, &endPtr, 0);
        if (endPtr != cohEnv) {
            m_coherenceEnvOverride = true;
            m_coherenceSortMask = static_cast<uint32_t>(parsed) & 0x3u;
        }
    }
    if (const char* keyEnv = std::getenv("PATHWAYS_COHERENCE_KEY")) {
        char* endPtr = nullptr;
        unsigned long parsed = std::strtoul(keyEnv, &endPtr, 0);
        if (endPtr != keyEnv) {
            m_coherenceKeyMode = (parsed != 0ul) ? 1u : 0u;
        }
    }
    if (const char* minEnv = std::getenv("PATHWAYS_COHERENCE_MIN")) {
        char* endPtr = nullptr;
        unsigned long parsed = std::strtoul(minEnv, &endPtr, 0);
        if (endPtr != minEnv) {
            m_coherenceMinRays = static_cast<uint32_t>(parsed);
        }
    }

    m_maxCapacity = (maxBatchPixels > 0) ? std::min(m_width * m_height, maxBatchPixels) : (m_width * m_height);

    // Allocate fallback dummy storage images and 128B dummy buffer BEFORE
    // updateQueueDescriptors() so inactive optional bindings (19, 32, 36, compact ML images) have valid targets.
    m_dummyStorageImage = std::make_unique<Image>(
        m_device, m_allocator, 16, 16,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
    );
    m_dummyR32uiImage = std::make_unique<Image>(
        m_device, m_allocator, 1, 1,
        VK_FORMAT_R32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
    );
    m_dummyRg32uiImage = std::make_unique<Image>(
        m_device, m_allocator, 1, 1,
        VK_FORMAT_R32G32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
    );
    m_dummyRgba32uiImage = std::make_unique<Image>(
        m_device, m_allocator, 1, 1,
        VK_FORMAT_R32G32B32A32_UINT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
    );
    m_dummyR8Image = std::make_unique<Image>(
        m_device, m_allocator, 1, 1,
        VK_FORMAT_R8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
    );
    m_dummyImageTransitioned = false;

    // Dedicated fallback target for ReSTIR reservoir bindings (32/36) & inactive binding 19.
    // Previously these aliased the queue-counters buffer —
    // one refactor away from reservoir writes corrupting dispatch bookkeeping
    // (review 2026-10-10 §7).
    m_dummyReservoir = std::make_unique<Buffer>(
        m_allocator, 128,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_GPU_ONLY
    );

    createDescriptorLayout();
    allocateDescriptorSets();
    allocateQueues(m_maxCapacity);
    updateQueueDescriptors();
    createPipelines(classifyCode, intersectCode, shadeCode, shadowCode,
                    shadeDiffuseCode, shadeDielectricCode, shadeComplexCode,
                    shadeEmissiveCode,
                    shadeDiffuseSecCode, shadeComplexSecCode,
                    shadeDielectricSecCode);

    VkQueryPoolCreateInfo qpInfo{};
    qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = MAX_WAVEFRONT_TIMESTAMP_QUERIES;
    for (int i = 0; i < 2; ++i) {
        vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPools[i]);
    }

    Logger::info("Pure WavefrontPipeline created successfully (capacity: {} rays, Wave32 mode, DGC enabled, Material Pipelines: {}, Streamlined Secondary: {}).",
                 m_maxCapacity, (m_shadeDiffusePipeline != VK_NULL_HANDLE ? "enabled" : "disabled"),
                 (m_shadeDiffuseSecPipeline != VK_NULL_HANDLE ? "enabled" : "disabled"));
}

WavefrontPipeline::~WavefrontPipeline() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    m_dummyStorageImage.reset();
    m_dummyR32uiImage.reset();
    m_dummyRg32uiImage.reset();
    m_dummyRgba32uiImage.reset();
    m_dummyR8Image.reset();
    m_dgcManager.reset();

    for (int i = 0; i < 2; ++i) {
        if (m_queryPools[i]) vkDestroyQueryPool(m_device, m_queryPools[i], nullptr);
    }

    if (m_shadeDiffusePipeline) vkDestroyPipeline(m_device, m_shadeDiffusePipeline, nullptr);
    if (m_shadeDielectricPipeline) vkDestroyPipeline(m_device, m_shadeDielectricPipeline, nullptr);
    if (m_shadeComplexPipeline) vkDestroyPipeline(m_device, m_shadeComplexPipeline, nullptr);
    if (m_shadeEmissivePipeline) vkDestroyPipeline(m_device, m_shadeEmissivePipeline, nullptr);
    if (m_shadeDiffuseSecPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseSecPipeline, nullptr);
    if (m_shadeComplexSecPipeline) vkDestroyPipeline(m_device, m_shadeComplexSecPipeline, nullptr);
    if (m_shadeDielectricSecPipeline) vkDestroyPipeline(m_device, m_shadeDielectricSecPipeline, nullptr);
    if (m_intersectAlphaPipeline) vkDestroyPipeline(m_device, m_intersectAlphaPipeline, nullptr);
    if (m_classifyAlphaPipeline) vkDestroyPipeline(m_device, m_classifyAlphaPipeline, nullptr);
    if (m_shadowAlphaPipeline) vkDestroyPipeline(m_device, m_shadowAlphaPipeline, nullptr);
    if (m_shadeDiffuseRestirPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseRestirPipeline, nullptr);
    if (m_shadeDiffuseSecRestirPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseSecRestirPipeline, nullptr);
    if (m_shadeComplexRestirPipeline) vkDestroyPipeline(m_device, m_shadeComplexRestirPipeline, nullptr);
    if (m_shadeComplexSecRestirPipeline) vkDestroyPipeline(m_device, m_shadeComplexSecRestirPipeline, nullptr);
    if (m_shadeDielectricRestirPipeline) vkDestroyPipeline(m_device, m_shadeDielectricRestirPipeline, nullptr);
    if (m_shadeDielectricSecRestirPipeline) vkDestroyPipeline(m_device, m_shadeDielectricSecRestirPipeline, nullptr);
    if (m_shadeEmissiveRestirPipeline) vkDestroyPipeline(m_device, m_shadeEmissiveRestirPipeline, nullptr);
    if (m_shadeDiffuseNrcPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseNrcPipeline, nullptr);
    if (m_shadeDiffuseSecNrcPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseSecNrcPipeline, nullptr);
    if (m_shadeComplexNrcPipeline) vkDestroyPipeline(m_device, m_shadeComplexNrcPipeline, nullptr);
    if (m_shadeComplexSecNrcPipeline) vkDestroyPipeline(m_device, m_shadeComplexSecNrcPipeline, nullptr);
    if (m_shadeDielectricNrcPipeline) vkDestroyPipeline(m_device, m_shadeDielectricNrcPipeline, nullptr);
    if (m_shadeDielectricSecNrcPipeline) vkDestroyPipeline(m_device, m_shadeDielectricSecNrcPipeline, nullptr);
    if (m_shadeDiffuseSecRestirNrcPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseSecRestirNrcPipeline, nullptr);
    if (m_shadeComplexSecRestirNrcPipeline) vkDestroyPipeline(m_device, m_shadeComplexSecRestirNrcPipeline, nullptr);
    if (m_shadeDielectricRestirNrcPipeline) vkDestroyPipeline(m_device, m_shadeDielectricRestirNrcPipeline, nullptr);
    if (m_shadeDielectricSecRestirNrcPipeline) vkDestroyPipeline(m_device, m_shadeDielectricSecRestirNrcPipeline, nullptr);
    if (m_classifyFastPipeline) vkDestroyPipeline(m_device, m_classifyFastPipeline, nullptr);
    if (m_classifyFastCompactPipeline) vkDestroyPipeline(m_device, m_classifyFastCompactPipeline, nullptr);
    if (m_shadeDiffuseFastPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseFastPipeline, nullptr);
    if (m_shadeComplexFastPipeline) vkDestroyPipeline(m_device, m_shadeComplexFastPipeline, nullptr);
    if (m_shadeDielectricFastPipeline) vkDestroyPipeline(m_device, m_shadeDielectricFastPipeline, nullptr);
    if (m_shadeDiffuseFastProxyPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseFastProxyPipeline, nullptr);
    if (m_shadeComplexFastProxyPipeline) vkDestroyPipeline(m_device, m_shadeComplexFastProxyPipeline, nullptr);
    if (m_shadeDielectricFastProxyPipeline) vkDestroyPipeline(m_device, m_shadeDielectricFastProxyPipeline, nullptr);
    if (m_shadeEmissiveFastPipeline) vkDestroyPipeline(m_device, m_shadeEmissiveFastPipeline, nullptr);
    if (m_shadeDiffuseSecFastPipeline) vkDestroyPipeline(m_device, m_shadeDiffuseSecFastPipeline, nullptr);
    if (m_shadeComplexSecFastPipeline) vkDestroyPipeline(m_device, m_shadeComplexSecFastPipeline, nullptr);
    if (m_shadeDielectricSecFastPipeline) vkDestroyPipeline(m_device, m_shadeDielectricSecFastPipeline, nullptr);
    if (m_restirDiReusePipeline) vkDestroyPipeline(m_device, m_restirDiReusePipeline, nullptr);
    if (m_restirGiReusePipeline) vkDestroyPipeline(m_device, m_restirGiReusePipeline, nullptr);
    if (m_cohSortPrepPipeline) vkDestroyPipeline(m_device, m_cohSortPrepPipeline, nullptr);
    if (m_cohSortHistPipeline) vkDestroyPipeline(m_device, m_cohSortHistPipeline, nullptr);
    if (m_cohSortPrefixPipeline) vkDestroyPipeline(m_device, m_cohSortPrefixPipeline, nullptr);
    if (m_cohSortScatterPipeline) vkDestroyPipeline(m_device, m_cohSortScatterPipeline, nullptr);

    if (m_classifyPipeline) vkDestroyPipeline(m_device, m_classifyPipeline, nullptr);
    if (m_intersectPipeline) vkDestroyPipeline(m_device, m_intersectPipeline, nullptr);
    if (m_shadePipeline) vkDestroyPipeline(m_device, m_shadePipeline, nullptr);
    if (m_shadowPipeline) vkDestroyPipeline(m_device, m_shadowPipeline, nullptr);
    if (m_pipelineLayout) vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);

    if (m_descriptorPool) vkDestroyDescriptorPool(m_device, m_descriptorPool, nullptr);
    if (m_bindlessTexSetLayout) vkDestroyDescriptorSetLayout(m_device, m_bindlessTexSetLayout, nullptr);
    if (m_descSetLayout) vkDestroyDescriptorSetLayout(m_device, m_descSetLayout, nullptr);
}

VkShaderModule WavefrontPipeline::createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to create shader module!");
    }
    return shaderModule;
}

void WavefrontPipeline::createDescriptorLayout() {
    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uAccumImage
        { 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // CameraUBO
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // TrianglesBuffer
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // MaterialsBuffer
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // LightsBuffer
        { 6, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },// topLevelAS
        { 7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },    // environmentMap
        { 9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // InRayStateQueue[2] (ping-pong)
        { 10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // OutRayStateQueue[2] (ping-pong)
        { 11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // QueueCounters
        { 12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // ShadowRayQueue
        { 13, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // IndirectCommand
        { 14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // DGCStream
        { 15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // InRayGeomQueue[2] (ping-pong)
        { 16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // OutRayGeomQueue[2] (ping-pong)
        { 17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // RayHitQueue
        { 18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // MaterialIndexQueue
        { 19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // SecondaryIndexQueue
        { 20, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // NRCQueryQueue
        { 21, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // NRCTrainQueue
        { 22, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // NRCCounters
        { 23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uMotionVectorImage
        { 24, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uNormalDepthImage
        { 25, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },           // LightTreeBuffer
        { 26, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uMlAlbedoRoughnessImage
        { 27, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uMlSpecularMotionImage
        { 28, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uMlDiffuseImage
        { 29, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // uMlSpecularImage
        { 30, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // InstancesBuffer
        { 31, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uCausticImage
        { 32, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // ReSTIRReservoirsBuffer
        { 33, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uPrevNormalDepthImage
        { 34, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // MaterialArchetypesBuffer
        { 35, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // ShadeMaterialsBuffer
        { 36, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // HistoryReservoirsBuffer
        { 37, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // X1ContextsBuffer (ReSTIR PT)
        { 38, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // GiCurrentReservoirsBuffer
        { 39, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // GiHistoryReservoirsBuffer
        { 40, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlSkipImage
        { 41, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlSpecAlbedoImage
        { 42, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uDirectDiffuseImage
        { 43, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uIndirectDiffuseImage
        { 44, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uDirectSpecularImage
        { 45, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uIndirectSpecularImage
        { 46, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // EnvImportanceBuffer
        { 47, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlIrradianceImage (rg32ui)
        { 48, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlPrimaryGuideImage (rgba32ui)
        { 49, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlSurfaceMvImage (r32ui)
        { 50, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlDiffHitDistImage (r8)
        { 51, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlSpecVmvImage (rg32ui)
        { 52, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uMlSkipCompactImage (r32ui)
        { 53, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // CoherenceSortMetaBuffer
        { 54, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // CoherenceSortKeysBuffer
        { 55, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // CoherenceSortedIndicesBuffer
        { 56, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }, // proxyTopLevelAS
        { 57, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // SpatialLightGridBuffer
        { 58, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },             // uAdaptiveRayBudgetImage (r8)
        { 59, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }, // activeDynamicTlas
        { 60, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // SpatialLightCascadesBuffer
        { 61, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },            // SpatialLightVisFeedbackBuffer
        { 62, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }             // SceneTexMaxMipsUBO (packed uint8, 4KB)
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_descSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to create descriptor set layout!");
    }

    // Set 1: Unbounded UPDATE_AFTER_BIND bindless scene texture table (replaces static binding 8 array)
    VkDescriptorSetLayoutBinding bindlessBinding{};
    bindlessBinding.binding = 0;
    bindlessBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindlessBinding.descriptorCount = MAX_SCENE_TEXTURES;
    bindlessBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

    VkDescriptorBindingFlags bindlessFlags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
        VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
        VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
    };
    flagsInfo.bindingCount = 1;
    flagsInfo.pBindingFlags = &bindlessFlags;

    VkDescriptorSetLayoutCreateInfo bindlessLayoutInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
    };
    bindlessLayoutInfo.pNext = &flagsInfo;
    bindlessLayoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    bindlessLayoutInfo.bindingCount = 1;
    bindlessLayoutInfo.pBindings = &bindlessBinding;

    if (vkCreateDescriptorSetLayout(m_device, &bindlessLayoutInfo, nullptr, &m_bindlessTexSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to create bindless texture descriptor set layout!");
    }
}

void WavefrontPipeline::allocateDescriptorSets() {
    std::vector<VkDescriptorPoolSize> poolSizes = {
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 224 },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512 },
        { VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 24 },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_SCENE_TEXTURES * 2 + 16 }
    };

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = 16;

    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to create descriptor pool!");
    }

    std::array<VkDescriptorSetLayout, 2> layouts = {
        m_descSetLayout, m_descSetLayout
    };
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = m_descriptorPool;
    allocInfo.descriptorSetCount = 2;
    allocInfo.pSetLayouts = layouts.data();

    if (vkAllocateDescriptorSets(m_device, &allocInfo, m_descSetsEven.data()) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to allocate descriptor sets!");
    }

    std::array<uint32_t, 2> varDescCounts = { MAX_SCENE_TEXTURES, MAX_SCENE_TEXTURES };
    std::array<VkDescriptorSetLayout, 2> bindlessLayouts = { m_bindlessTexSetLayout, m_bindlessTexSetLayout };
    VkDescriptorSetVariableDescriptorCountAllocateInfo varCountInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO
    };
    varCountInfo.descriptorSetCount = 2;
    varCountInfo.pDescriptorCounts = varDescCounts.data();

    VkDescriptorSetAllocateInfo bindlessAllocInfo{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
    };
    bindlessAllocInfo.pNext = &varCountInfo;
    bindlessAllocInfo.descriptorPool = m_descriptorPool;
    bindlessAllocInfo.descriptorSetCount = 2;
    bindlessAllocInfo.pSetLayouts = bindlessLayouts.data();

    if (vkAllocateDescriptorSets(m_device, &bindlessAllocInfo, m_bindlessTexSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to allocate bindless texture descriptor sets!");
    }
}

void WavefrontPipeline::allocateQueues(uint32_t capacity) {
    m_maxCapacity = capacity;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    // Sized to screen capacity without static 8x multiplier
    // RayGeometry = 16 bytes (packed originPackedDir)
    VkDeviceSize geomQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 16;

    // RayState = 16 bytes (packed throughput, flags, seed, pixelIndex)
    VkDeviceSize stateQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 16;

    // RayHit = 16 bytes (4B hitT + 4B instanceId + 4B primitiveId + 4B baryPacked)
    VkDeviceSize hitQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 16;

    // PackedShadowRay = 32 bytes (packed originDist + dirPixelRad)
    VkDeviceSize shadowQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 32;

    // MaterialIndexQueue = 4 archetypes * 4 bytes * maxCapacity (Index-Based Material Queues)
    VkDeviceSize matIndexQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 4 * sizeof(uint32_t);
    VkDeviceSize secIndexQueueSize = static_cast<VkDeviceSize>(capacity) * 8 * sizeof(uint32_t);

    // Double-buffered queues per in-flight frame slot
    for (uint32_t slot = 0; slot < 2; ++slot) {
        m_rayGeomQueueA[slot] = std::make_unique<Buffer>(m_allocator, geomQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_rayGeomQueueB[slot] = std::make_unique<Buffer>(m_allocator, geomQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_rayStateQueueA[slot] = std::make_unique<Buffer>(m_allocator, stateQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_rayStateQueueB[slot] = std::make_unique<Buffer>(m_allocator, stateQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        m_rayHitQueue[slot] = std::make_unique<Buffer>(m_allocator, hitQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_shadowQueue[slot] = std::make_unique<Buffer>(m_allocator, shadowQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_materialIndexQueue[slot] = std::make_unique<Buffer>(m_allocator, matIndexQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        if (m_secondaryIndexQueueEnabled) {
            m_secondaryIndexQueue[slot] = std::make_unique<Buffer>(m_allocator, secIndexQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        } else {
            m_secondaryIndexQueue[slot].reset();
        }

        // QueueCounters = 256 bytes (pure DEVICE_LOCAL so shaders never atomicAdd across PCIe)
        m_queueCounters[slot] = std::make_unique<Buffer>(
            m_allocator, 256, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        // IndirectArgs = 131072 bytes (pure DEVICE_LOCAL for fast command processor & shader access)
        m_indirectArgs[slot] = std::make_unique<Buffer>(
            m_allocator, 131072, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        // Host-cached readback buffer for bounce profiling telemetry
        m_indirectReadback[slot] = std::make_unique<Buffer>(
            m_allocator, 131072, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
        void* pReadback = m_indirectReadback[slot]->map();
        if (pReadback) {
            std::memset(pReadback, 0, 131072);
        }

        // DGCStream = 65536 bytes
        m_dgcStream[slot] = std::make_unique<Buffer>(m_allocator, 65536, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        // Decoupled 10/12-bit (1024/4096-bin) ray coherence sort buffers (uint16_t keys + uint32_t sorted indices)
        m_coherenceSortMeta[slot] = std::make_unique<Buffer>(m_allocator, 40960, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        VkDeviceSize cohKeyBytes = std::max<VkDeviceSize>(static_cast<VkDeviceSize>(m_maxCapacity) * sizeof(uint16_t), 256);
        VkDeviceSize cohIdxBytes = std::max<VkDeviceSize>(static_cast<VkDeviceSize>(m_maxCapacity) * sizeof(uint32_t), 256);
        m_coherenceSortKeys[slot] = std::make_unique<Buffer>(m_allocator, cohKeyBytes, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_coherenceSortedIndices[slot] = std::make_unique<Buffer>(m_allocator, cohIdxBytes, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        if (!m_texMaxMipBuffers[slot]) {
            m_texMaxMipBuffers[slot] = std::make_unique<Buffer>(
                m_allocator, 4096, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
            m_texMaxMipMapped[slot] = static_cast<uint8_t*>(m_texMaxMipBuffers[slot]->map());
            if (m_texMaxMipMapped[slot]) {
                std::memset(m_texMaxMipMapped[slot], 0, 4096);
            }
        }
    }
}

void WavefrontPipeline::updateQueueDescriptors() {
    for (uint32_t slot = 0; slot < 2; ++slot) {
        VkDescriptorBufferInfo stateQueueInfos[2] = {
            { m_rayStateQueueA[slot]->getBuffer(), 0, m_rayStateQueueA[slot]->getSize() },
            { m_rayStateQueueB[slot]->getBuffer(), 0, m_rayStateQueueB[slot]->getSize() }
        };
        VkDescriptorBufferInfo geomQueueInfos[2] = {
            { m_rayGeomQueueA[slot]->getBuffer(), 0, m_rayGeomQueueA[slot]->getSize() },
            { m_rayGeomQueueB[slot]->getBuffer(), 0, m_rayGeomQueueB[slot]->getSize() }
        };
        VkDescriptorBufferInfo hitInfo{ m_rayHitQueue[slot]->getBuffer(), 0, m_rayHitQueue[slot]->getSize() };
        VkDescriptorBufferInfo matIndexInfo{ m_materialIndexQueue[slot]->getBuffer(), 0, m_materialIndexQueue[slot]->getSize() };
        Buffer* secIndexBuf = m_secondaryIndexQueue[slot] ? m_secondaryIndexQueue[slot].get() : m_dummyReservoir.get();
        VkDescriptorBufferInfo secIndexInfo{ secIndexBuf->getBuffer(), 0, secIndexBuf->getSize() };
        VkDescriptorBufferInfo countersInfo{ m_queueCounters[slot]->getBuffer(), 0, m_queueCounters[slot]->getSize() };
        VkDescriptorBufferInfo shadowQueueInfo{ m_shadowQueue[slot]->getBuffer(), 0, m_shadowQueue[slot]->getSize() };
        VkDescriptorBufferInfo dgcStreamInfo{ m_dgcStream[slot]->getBuffer(), 0, m_dgcStream[slot]->getSize() };
        VkDescriptorBufferInfo indirectInfo{ m_indirectArgs[slot]->getBuffer(), 0, m_indirectArgs[slot]->getSize() };
        VkDescriptorBufferInfo cohMetaInfo{ m_coherenceSortMeta[slot]->getBuffer(), 0, m_coherenceSortMeta[slot]->getSize() };
        VkDescriptorBufferInfo cohKeysInfo{ m_coherenceSortKeys[slot]->getBuffer(), 0, m_coherenceSortKeys[slot]->getSize() };
        VkDescriptorBufferInfo cohIndicesInfo{ m_coherenceSortedIndices[slot]->getBuffer(), 0, m_coherenceSortedIndices[slot]->getSize() };
        VkDescriptorBufferInfo texMaxMipInfo{ m_texMaxMipBuffers[slot]->getBuffer(), 0, m_texMaxMipBuffers[slot]->getSize() };

        VkImageView budgetView = (m_adaptiveRayBudgetViews[slot] != VK_NULL_HANDLE)
            ? m_adaptiveRayBudgetViews[slot]
            : (m_dummyR8Image ? m_dummyR8Image->getImageView() : VK_NULL_HANDLE);
        VkDescriptorImageInfo budgetImgInfo{ VK_NULL_HANDLE, budgetView, VK_IMAGE_LAYOUT_GENERAL };

        // Unified descriptor set per frame slot (RayState & RayGeometry ping-pong queues bound as 2-element V# SSBO arrays)
        std::vector<VkWriteDescriptorSet> writes = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 9,  0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, stateQueueInfos, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 10, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, stateQueueInfos, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countersInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &shadowQueueInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &indirectInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dgcStreamInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 15, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, geomQueueInfos, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 16, 0, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, geomQueueInfos, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hitInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 18, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &matIndexInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 19, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &secIndexInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 53, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cohMetaInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 54, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cohKeysInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 55, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cohIndicesInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 58, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  &budgetImgInfo, nullptr, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot], 62, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &texMaxMipInfo, nullptr }
        };
        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void WavefrontPipeline::setAdaptiveRayBudgetView(VkImageView adaptiveBudgetView, int32_t frameSlot) {
    const uint32_t startSlot = (frameSlot >= 0 && frameSlot < 2) ? static_cast<uint32_t>(frameSlot) : 0u;
    const uint32_t endSlot = (frameSlot >= 0 && frameSlot < 2) ? (startSlot + 1u) : 2u;
    VkImageView fallbackR8 = m_dummyR8Image ? m_dummyR8Image->getImageView() : VK_NULL_HANDLE;
    VkImageView actualView = (adaptiveBudgetView != VK_NULL_HANDLE) ? adaptiveBudgetView : fallbackR8;
    if (actualView == VK_NULL_HANDLE) {
        return;
    }
    VkDescriptorImageInfo imgInfo{ VK_NULL_HANDLE, actualView, VK_IMAGE_LAYOUT_GENERAL };
    std::array<VkWriteDescriptorSet, 2> writes{};
    uint32_t writeCount = 0;
    for (uint32_t slot = startSlot; slot < endSlot; ++slot) {
        if (m_adaptiveRayBudgetViews[slot] == adaptiveBudgetView && m_descSetsEven[slot] != VK_NULL_HANDLE && adaptiveBudgetView != VK_NULL_HANDLE) {
            // Even when unchanged, fall through if explicitly requested or update cheaply
        }
        m_adaptiveRayBudgetViews[slot] = adaptiveBudgetView;
        if (m_descSetsEven[slot] == VK_NULL_HANDLE) continue;
        writes[writeCount++] = VkWriteDescriptorSet{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSetsEven[slot],
            58, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgInfo, nullptr, nullptr
        };
    }
    if (writeCount > 0) {
        vkUpdateDescriptorSets(m_device, writeCount, writes.data(), 0, nullptr);
    }
}

void WavefrontPipeline::updateSceneTextureSlot(uint32_t slotIndex, const VkDescriptorImageInfo& texInfo, int32_t frameSlot, uint8_t maxMip) {
    if (slotIndex >= MAX_SCENE_TEXTURES || texInfo.imageView == VK_NULL_HANDLE) {
        return;
    }
    const uint32_t startSlot = (frameSlot >= 0 && frameSlot < 2) ? static_cast<uint32_t>(frameSlot) : 0u;
    const uint32_t endSlot = (frameSlot >= 0 && frameSlot < 2) ? (startSlot + 1u) : 2u;
    std::array<VkWriteDescriptorSet, 2> writes{};
    uint32_t writeCount = 0;
    for (uint32_t slot = startSlot; slot < endSlot; ++slot) {
        if (m_texMaxMipMapped[slot] && slotIndex < 4096u) {
            m_texMaxMipMapped[slot][slotIndex] = maxMip;
        }
        if (m_bindlessTexSets[slot] == VK_NULL_HANDLE) continue;
        writes[writeCount++] = VkWriteDescriptorSet{
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bindlessTexSets[slot],
            0, slotIndex, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &texInfo, nullptr, nullptr
        };
    }
    if (writeCount > 0) {
        vkUpdateDescriptorSets(m_device, writeCount, writes.data(), 0, nullptr);
    }
}

void WavefrontPipeline::setSceneTextureMaxMips(const std::vector<uint8_t>& maxMips, int32_t frameSlot) {
    const uint32_t startSlot = (frameSlot >= 0 && frameSlot < 2) ? static_cast<uint32_t>(frameSlot) : 0u;
    const uint32_t endSlot = (frameSlot >= 0 && frameSlot < 2) ? (startSlot + 1u) : 2u;
    const size_t copyCount = std::min<size_t>(maxMips.size(), 4096u);
    for (uint32_t slot = startSlot; slot < endSlot; ++slot) {
        if (!m_texMaxMipMapped[slot]) continue;
        std::memset(m_texMaxMipMapped[slot], 0, 4096u);
        if (copyCount > 0u) {
            std::memcpy(m_texMaxMipMapped[slot], maxMips.data(), copyCount);
        }
    }
}

void WavefrontPipeline::updateSceneDescriptors(uint32_t frameSlot,
                                             VkImageView accumImageView,
                                             VkBuffer cameraUBO,
                                             VkBuffer triangleBuffer, VkDeviceSize triSize,
                                             VkBuffer matBuffer, VkDeviceSize matSize,
                                             VkBuffer lightBuffer, VkDeviceSize lightSize,
                                             VkAccelerationStructureKHR tlas,
                                             VkDescriptorImageInfo envMapInfo,
                                             const std::vector<VkDescriptorImageInfo>& sceneTexInfos,
                                              VkBuffer nrcQueryBuffer,
                                              VkBuffer nrcTrainBuffer,
                                               VkBuffer nrcCountersBuffer,
                                               VkImageView motionVectorImageView,
                                               VkImageView normalDepthImageView,
                                               VkBuffer lightTreeBuffer,
                                               VkDeviceSize lightTreeSize,
                                               VkImageView mlAlbedoRoughnessImageView,
                                               VkImageView mlSpecularMotionImageView,
                                               VkImageView mlDiffuseImageView,
                                               VkImageView mlSpecularImageView,
                                               VkBuffer instanceBuffer,
                                               VkDeviceSize instanceSize,
                                               VkImageView causticImageView,
                                               VkBuffer restirReservoirBuffer,
                                               VkBuffer materialArchetypeBuffer,
                                               VkDeviceSize matArchetypeSize,
                                               VkBuffer shadeMaterialBuffer,
                                               VkDeviceSize shadeMaterialSize,
                                               VkBuffer restirHistoryReservoirBuffer,
                                               VkBuffer x1ContextBuffer,
                                               VkBuffer giReservoirBuffer,
                                               VkBuffer giHistoryReservoirBuffer,
                                               VkImageView prevNormalDepthImageView,
                                               VkImageView mlSkipImageView,
                                               VkImageView mlSpecAlbedoImageView,
                                               VkImageView mlDirectDiffuseImageView,
                                               VkImageView mlIndirectDiffuseImageView,
                                               VkImageView mlDirectSpecularImageView,
                                               VkImageView mlIndirectSpecularImageView,
                                               VkImageView mlIrradianceImageView,
                                               VkImageView mlPrimaryGuideImageView,
                                               VkImageView mlSurfaceMvImageView,
                                               VkImageView mlDiffHitDistImageView,
                                               VkImageView mlSpecVmvImageView,
                                               VkImageView mlSkipCompactImageView,
                                               VkBuffer envImportanceBuffer,
                                               VkDeviceSize envImportanceSize,
                                               VkAccelerationStructureKHR proxyTlas,
                                               VkBuffer spatialLightGridBuffer,
                                               VkDeviceSize spatialLightGridSize,
                                               VkAccelerationStructureKHR dynamicTlas,
                                               VkBuffer spatialLightCascadeBuffer,
                                               VkDeviceSize spatialLightCascadeSize,
                                               VkBuffer spatialLightVisFeedbackBuffer,
                                               VkDeviceSize spatialLightVisFeedbackSize) {
    if (frameSlot >= 2) frameSlot = 0;
    if (accumImageView == VK_NULL_HANDLE) return;

    VkDescriptorImageInfo accumImageInfo{ VK_NULL_HANDLE, accumImageView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView defaultStorageView = m_dummyStorageImage ? m_dummyStorageImage->getImageView() : accumImageView;
    VkImageView dummyR32uiView = m_dummyR32uiImage ? m_dummyR32uiImage->getImageView() : VK_NULL_HANDLE;
    VkImageView dummyRg32uiView = m_dummyRg32uiImage ? m_dummyRg32uiImage->getImageView() : VK_NULL_HANDLE;
    VkImageView dummyRgba32uiView = m_dummyRgba32uiImage ? m_dummyRgba32uiImage->getImageView() : VK_NULL_HANDLE;
    VkImageView dummyR8View = m_dummyR8Image ? m_dummyR8Image->getImageView() : VK_NULL_HANDLE;
    VkImageView mvView = (motionVectorImageView != VK_NULL_HANDLE) ? motionVectorImageView : defaultStorageView;
    VkDescriptorImageInfo mvImageInfo{ VK_NULL_HANDLE, mvView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView ndView = (normalDepthImageView != VK_NULL_HANDLE) ? normalDepthImageView : defaultStorageView;
    VkDescriptorImageInfo ndImageInfo{ VK_NULL_HANDLE, ndView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView prevNdView = (prevNormalDepthImageView != VK_NULL_HANDLE) ? prevNormalDepthImageView : ndView;
    VkDescriptorImageInfo prevNdImageInfo{ VK_NULL_HANDLE, prevNdView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView arView = (mlAlbedoRoughnessImageView != VK_NULL_HANDLE) ? mlAlbedoRoughnessImageView : defaultStorageView;
    VkDescriptorImageInfo arImageInfo{ VK_NULL_HANDLE, arView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView smView = (mlSpecularMotionImageView != VK_NULL_HANDLE) ? mlSpecularMotionImageView : defaultStorageView;
    VkDescriptorImageInfo smImageInfo{ VK_NULL_HANDLE, smView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView diffView = (mlDiffuseImageView != VK_NULL_HANDLE) ? mlDiffuseImageView : defaultStorageView;
    VkDescriptorImageInfo diffImageInfo{ VK_NULL_HANDLE, diffView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView specView = (mlSpecularImageView != VK_NULL_HANDLE) ? mlSpecularImageView : defaultStorageView;
    VkDescriptorImageInfo specImageInfo{ VK_NULL_HANDLE, specView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView skipView = (mlSkipImageView != VK_NULL_HANDLE) ? mlSkipImageView : defaultStorageView;
    VkDescriptorImageInfo skipImageInfo{ VK_NULL_HANDLE, skipView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView specAlbView = (mlSpecAlbedoImageView != VK_NULL_HANDLE) ? mlSpecAlbedoImageView : defaultStorageView;
    VkDescriptorImageInfo specAlbImageInfo{ VK_NULL_HANDLE, specAlbView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView directDiffView = (mlDirectDiffuseImageView != VK_NULL_HANDLE) ? mlDirectDiffuseImageView : defaultStorageView;
    VkDescriptorImageInfo directDiffImageInfo{ VK_NULL_HANDLE, directDiffView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView indirectDiffView = (mlIndirectDiffuseImageView != VK_NULL_HANDLE) ? mlIndirectDiffuseImageView : defaultStorageView;
    VkDescriptorImageInfo indirectDiffImageInfo{ VK_NULL_HANDLE, indirectDiffView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView directSpecView = (mlDirectSpecularImageView != VK_NULL_HANDLE) ? mlDirectSpecularImageView : defaultStorageView;
    VkDescriptorImageInfo directSpecImageInfo{ VK_NULL_HANDLE, directSpecView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView indirectSpecView = (mlIndirectSpecularImageView != VK_NULL_HANDLE) ? mlIndirectSpecularImageView : defaultStorageView;
    VkDescriptorImageInfo indirectSpecImageInfo{ VK_NULL_HANDLE, indirectSpecView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlIrrView = (mlIrradianceImageView != VK_NULL_HANDLE) ? mlIrradianceImageView : dummyRgba32uiView;
    VkDescriptorImageInfo mlIrrImageInfo{ VK_NULL_HANDLE, mlIrrView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlPrimView = (mlPrimaryGuideImageView != VK_NULL_HANDLE) ? mlPrimaryGuideImageView : dummyRgba32uiView;
    VkDescriptorImageInfo mlPrimImageInfo{ VK_NULL_HANDLE, mlPrimView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlSurfaceMvView = (mlSurfaceMvImageView != VK_NULL_HANDLE) ? mlSurfaceMvImageView : dummyR32uiView;
    VkDescriptorImageInfo mlSurfaceMvImageInfo{ VK_NULL_HANDLE, mlSurfaceMvView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlDiffHitDistView = (mlDiffHitDistImageView != VK_NULL_HANDLE) ? mlDiffHitDistImageView : dummyR8View;
    VkDescriptorImageInfo mlDiffHitDistImageInfo{ VK_NULL_HANDLE, mlDiffHitDistView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlSpecVmvView = (mlSpecVmvImageView != VK_NULL_HANDLE) ? mlSpecVmvImageView : dummyRg32uiView;
    VkDescriptorImageInfo mlSpecVmvImageInfo{ VK_NULL_HANDLE, mlSpecVmvView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView mlSkipCompactView = (mlSkipCompactImageView != VK_NULL_HANDLE) ? mlSkipCompactImageView : dummyR32uiView;
    VkDescriptorImageInfo mlSkipCompactImageInfo{ VK_NULL_HANDLE, mlSkipCompactView, VK_IMAGE_LAYOUT_GENERAL };
    VkImageView causticView = (causticImageView != VK_NULL_HANDLE) ? causticImageView : defaultStorageView;
    VkDescriptorImageInfo causticImageInfo{ VK_NULL_HANDLE, causticView, VK_IMAGE_LAYOUT_GENERAL };

    VkDescriptorBufferInfo camInfo{ cameraUBO, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo triInfo{ triangleBuffer, 0, triSize };
    VkDescriptorBufferInfo matInfo{ matBuffer, 0, matSize };
    VkDescriptorBufferInfo lightInfo{ lightBuffer, 0, lightSize };

    VkBuffer actualMatArchetype = (materialArchetypeBuffer != VK_NULL_HANDLE) ? materialArchetypeBuffer : matBuffer;
    VkDeviceSize actualMatArchetypeSize = (materialArchetypeBuffer != VK_NULL_HANDLE && matArchetypeSize > 0) ? matArchetypeSize : matSize;
    VkDescriptorBufferInfo matArchetypeInfo{ actualMatArchetype, 0, actualMatArchetypeSize };

    VkBuffer actualShadeMat = (shadeMaterialBuffer != VK_NULL_HANDLE) ? shadeMaterialBuffer : matBuffer;
    VkDeviceSize actualShadeMatSize = (shadeMaterialBuffer != VK_NULL_HANDLE && shadeMaterialSize > 0) ? shadeMaterialSize : matSize;
    VkDescriptorBufferInfo shadeMatInfo{ actualShadeMat, 0, actualShadeMatSize };

    VkBuffer actualNrcQuery = (nrcQueryBuffer != VK_NULL_HANDLE) ? nrcQueryBuffer : m_dummyReservoir->getBuffer();
    VkBuffer actualNrcTrain = (nrcTrainBuffer != VK_NULL_HANDLE) ? nrcTrainBuffer : m_dummyReservoir->getBuffer();
    VkBuffer actualNrcCounters = (nrcCountersBuffer != VK_NULL_HANDLE) ? nrcCountersBuffer : m_dummyReservoir->getBuffer();

    VkDescriptorBufferInfo nrcQueryInfo{ actualNrcQuery, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo nrcTrainInfo{ actualNrcTrain, 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo nrcCountersInfo{ actualNrcCounters, 0, VK_WHOLE_SIZE };

    VkBuffer actualLightTree = (lightTreeBuffer != VK_NULL_HANDLE) ? lightTreeBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualLightTreeSize = (lightTreeBuffer != VK_NULL_HANDLE && lightTreeSize > 0) ? lightTreeSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo lightTreeInfo{ actualLightTree, 0, actualLightTreeSize };

    VkBuffer actualEnvImp = (envImportanceBuffer != VK_NULL_HANDLE) ? envImportanceBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualEnvImpSize = (envImportanceBuffer != VK_NULL_HANDLE && envImportanceSize > 0) ? envImportanceSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo envImpInfo{ actualEnvImp, 0, actualEnvImpSize };

    VkBuffer actualSpatialLightGrid = (spatialLightGridBuffer != VK_NULL_HANDLE) ? spatialLightGridBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualSpatialLightGridSize = (spatialLightGridBuffer != VK_NULL_HANDLE && spatialLightGridSize > 0) ? spatialLightGridSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo spatialLightGridInfo{ actualSpatialLightGrid, 0, actualSpatialLightGridSize };

    VkBuffer actualSpatialLightCascade = (spatialLightCascadeBuffer != VK_NULL_HANDLE) ? spatialLightCascadeBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualSpatialLightCascadeSize = (spatialLightCascadeBuffer != VK_NULL_HANDLE && spatialLightCascadeSize > 0) ? spatialLightCascadeSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo spatialLightCascadeInfo{ actualSpatialLightCascade, 0, actualSpatialLightCascadeSize };

    VkBuffer actualSpatialLightVisFb = (spatialLightVisFeedbackBuffer != VK_NULL_HANDLE) ? spatialLightVisFeedbackBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualSpatialLightVisFbSize = (spatialLightVisFeedbackBuffer != VK_NULL_HANDLE && spatialLightVisFeedbackSize > 0) ? spatialLightVisFeedbackSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo spatialLightVisFbInfo{ actualSpatialLightVisFb, 0, actualSpatialLightVisFbSize };

    VkBuffer actualInstanceBuffer = (instanceBuffer != VK_NULL_HANDLE) ? instanceBuffer : m_dummyReservoir->getBuffer();
    VkDeviceSize actualInstanceSize = (instanceBuffer != VK_NULL_HANDLE && instanceSize > 0) ? instanceSize : VK_WHOLE_SIZE;
    VkDescriptorBufferInfo instanceInfo{ actualInstanceBuffer, 0, actualInstanceSize };

    VkBuffer actualRestir = (restirReservoirBuffer != VK_NULL_HANDLE) ? restirReservoirBuffer : m_dummyReservoir->getBuffer();
    VkDescriptorBufferInfo restirInfo{ actualRestir, 0, VK_WHOLE_SIZE };

    VkBuffer actualRestirHistory = (restirHistoryReservoirBuffer != VK_NULL_HANDLE) ? restirHistoryReservoirBuffer : actualRestir;
    VkDescriptorBufferInfo restirHistoryInfo{ actualRestirHistory, 0, VK_WHOLE_SIZE };

    // ReSTIR GI state (bindings 37/38/39): fall back to the 128B dummy so the
    // grid bindings are always valid even before lazy allocation or when
    // ReSTIR is disabled.
    VkBuffer actualX1Ctx = (x1ContextBuffer != VK_NULL_HANDLE) ? x1ContextBuffer : m_dummyReservoir->getBuffer();
    VkDescriptorBufferInfo x1CtxInfo{ actualX1Ctx, 0, VK_WHOLE_SIZE };
    VkBuffer actualGi = (giReservoirBuffer != VK_NULL_HANDLE) ? giReservoirBuffer : m_dummyReservoir->getBuffer();
    VkDescriptorBufferInfo giInfo{ actualGi, 0, VK_WHOLE_SIZE };
    VkBuffer actualGiHistory = (giHistoryReservoirBuffer != VK_NULL_HANDLE) ? giHistoryReservoirBuffer : actualGi;
    VkDescriptorBufferInfo giHistoryInfo{ actualGiHistory, 0, VK_WHOLE_SIZE };

    VkAccelerationStructureKHR actualProxyTlas = (proxyTlas != VK_NULL_HANDLE) ? proxyTlas : tlas;
    VkAccelerationStructureKHR actualDynamicTlas = (dynamicTlas != VK_NULL_HANDLE) ? dynamicTlas : tlas;
    VkWriteDescriptorSetAccelerationStructureKHR asInfo{};
    asInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    asInfo.accelerationStructureCount = 1;
    asInfo.pAccelerationStructures = &tlas;

    VkWriteDescriptorSetAccelerationStructureKHR proxyAsInfo{};
    proxyAsInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    proxyAsInfo.accelerationStructureCount = 1;
    proxyAsInfo.pAccelerationStructures = &actualProxyTlas;

    VkWriteDescriptorSetAccelerationStructureKHR dynamicAsInfo{};
    dynamicAsInfo.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    dynamicAsInfo.accelerationStructureCount = 1;
    dynamicAsInfo.pAccelerationStructures = &actualDynamicTlas;

    VkDescriptorSet dset = m_descSetsEven[frameSlot];
    {
        std::vector<VkWriteDescriptorSet> writes = {
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &accumImageInfo, nullptr, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &camInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &triInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &matInfo, nullptr },
            { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lightInfo, nullptr }
        };

        if (tlas != VK_NULL_HANDLE) {
            VkWriteDescriptorSet asWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asInfo, dset, 6, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr };
            writes.push_back(asWrite);
            VkWriteDescriptorSet proxyAsWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &proxyAsInfo, dset, 56, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr };
            writes.push_back(proxyAsWrite);
            VkWriteDescriptorSet dynamicAsWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &dynamicAsInfo, dset, 59, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr };
            writes.push_back(dynamicAsWrite);
        }

        if (envMapInfo.imageView != VK_NULL_HANDLE) {
            VkWriteDescriptorSet envWrite{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envMapInfo, nullptr, nullptr };
            writes.push_back(envWrite);
        }

        if (!sceneTexInfos.empty() && m_bindlessTexSets[frameSlot] != VK_NULL_HANDLE) {
            uint32_t texCount = std::min<uint32_t>(static_cast<uint32_t>(sceneTexInfos.size()), MAX_SCENE_TEXTURES);
            VkWriteDescriptorSet texWrite{
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bindlessTexSets[frameSlot],
                0, 0, texCount, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sceneTexInfos.data(), nullptr, nullptr
            };
            writes.push_back(texWrite);
        }

        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 20, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &nrcQueryInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 21, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &nrcTrainInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 22, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &nrcCountersInfo, nullptr });

        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 23, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mvImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 24, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ndImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 25, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lightTreeInfo, nullptr });

        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 26, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &arImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 27, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &smImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 28, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diffImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 29, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &specImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 30, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &instanceInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 31, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &causticImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 32, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &restirInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 33, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &prevNdImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 34, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &matArchetypeInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 35, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &shadeMatInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 36, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &restirHistoryInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 37, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &x1CtxInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 38, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &giInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 39, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &giHistoryInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 40, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &skipImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 41, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &specAlbImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 42, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &directDiffImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 43, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectDiffImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 44, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &directSpecImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 45, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &indirectSpecImageInfo, nullptr, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 46, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &envImpInfo, nullptr });
        if (mlIrrView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 47, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlIrrImageInfo, nullptr, nullptr });
        }
        if (mlPrimView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 48, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlPrimImageInfo, nullptr, nullptr });
        }
        if (mlSurfaceMvView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 49, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlSurfaceMvImageInfo, nullptr, nullptr });
        }
        if (mlDiffHitDistView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 50, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlDiffHitDistImageInfo, nullptr, nullptr });
        }
        if (mlSpecVmvView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 51, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlSpecVmvImageInfo, nullptr, nullptr });
        }
        if (mlSkipCompactView != VK_NULL_HANDLE) {
            writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 52, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlSkipCompactImageInfo, nullptr, nullptr });
        }
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 57, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &spatialLightGridInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 60, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &spatialLightCascadeInfo, nullptr });
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, dset, 61, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &spatialLightVisFbInfo, nullptr });

        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}


void WavefrontPipeline::ensureSecondaryIndexQueue() {
    if (m_secondaryIndexQueueEnabled && hasSecondaryIndexQueue()) {
        return;
    }
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    m_secondaryIndexQueueEnabled = true;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                               VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                               VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    VkDeviceSize secIndexQueueSize = static_cast<VkDeviceSize>(m_maxCapacity) * 8 * sizeof(uint32_t);
    for (uint32_t slot = 0; slot < 2; ++slot) {
        m_secondaryIndexQueue[slot] = std::make_unique<Buffer>(
            m_allocator, secIndexQueueSize, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    }
    updateQueueDescriptors();
    Logger::info("WavefrontPipeline: lazily allocated SecondaryIndexQueue ({:.2f} MiB total across 2 slots for Directional DGC).",
                 static_cast<double>(secIndexQueueSize * 2u) / (1024.0 * 1024.0));
}

void WavefrontPipeline::resize(uint32_t width, uint32_t height, uint32_t maxBatchPixels) {
    if (m_width == width && m_height == height && m_maxBatchPixels == maxBatchPixels) return;
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    m_width = width;
    m_height = height;
    m_maxBatchPixels = maxBatchPixels;
    m_maxCapacity = (maxBatchPixels > 0) ? std::min(m_width * m_height, maxBatchPixels) : (m_width * m_height);
    allocateQueues(m_maxCapacity);
    updateQueueDescriptors();
    m_adaptShadow = {};
    m_recordFrameSeq = 0;
    m_slotFrameSeq = { 0, 0 };
    m_slotCoherenceSortMask = { 0, 0 };
    m_lastAdaptProcessedSeq = 0;
    Logger::info("WavefrontPipeline resized to {}x{} (capacity: {} rays, batch budget: {}).",
                 m_width, m_height, m_maxCapacity, maxBatchPixels);
}

void WavefrontPipeline::createPipelines(const std::vector<char>& classifyCode,
                                        const std::vector<char>& intersectCode,
                                        const std::vector<char>& shadeCode,
                                        const std::vector<char>& shadowCode,
                                        const std::vector<char>& shadeDiffuseCode,
                                        const std::vector<char>& shadeDielectricCode,
                                        const std::vector<char>& shadeComplexCode,
                                        const std::vector<char>& shadeEmissiveCode,
                                        const std::vector<char>& shadeDiffuseSecCode,
                                        const std::vector<char>& shadeComplexSecCode,
                                        const std::vector<char>& shadeDielectricSecCode) {
    // Pipeline Layout (128 bytes push constants for all stages)
    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = 128;

    std::array<VkDescriptorSetLayout, 2> setLayouts = { m_descSetLayout, m_bindlessTexSetLayout };
    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    layoutInfo.pSetLayouts = setLayouts.data();
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pcRange;

    if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("WavefrontPipeline: Failed to create pipeline layout!");
    }

    constexpr std::array<uint32_t, 5> kClassifyFastSpec        = { 0u, 0u, 1u, 1u, 0u };
    constexpr std::array<uint32_t, 5> kClassifyFastCompactSpec = { 0u, 0u, 1u, 1u, 1u };
    constexpr std::array<uint32_t, 5> kPrimFastSpec            = { 1u, 1u, 1u, 1u, 0u };
    constexpr std::array<uint32_t, 5> kDielFastSpec            = { 0u, 1u, 1u, 1u, 0u };
    constexpr std::array<uint32_t, 5> kPrimFastProxySpec       = { 1u, 1u, 0u, 1u, 0u };
    constexpr std::array<uint32_t, 5> kDielFastProxySpec       = { 0u, 1u, 0u, 1u, 0u };
    constexpr std::array<uint32_t, 5> kSecFastSpec             = { 0u, 0u, 1u, 1u, 0u };

    buildComputePipelinesBatch({
        { &classifyCode,            "classify",            &m_classifyPipeline },
        { &intersectCode,           "intersect",           &m_intersectPipeline },
        { &shadeCode,               "shade",               &m_shadePipeline },
        { &shadowCode,              "shadow",              &m_shadowPipeline },
        { &shadeDiffuseCode,        "shade_diffuse",       &m_shadeDiffusePipeline },
        { &shadeDielectricCode,     "shade_dielectric",    &m_shadeDielectricPipeline },
        { &shadeComplexCode,        "shade_complex",       &m_shadeComplexPipeline },
        { &shadeEmissiveCode,       "shade_emissive",      &m_shadeEmissivePipeline },
        { &shadeDiffuseSecCode,     "shade_diffuse_sec",   &m_shadeDiffuseSecPipeline },
        { &shadeComplexSecCode,     "shade_complex_sec",   &m_shadeComplexSecPipeline },
        { &shadeDielectricSecCode,  "shade_dielectric_sec",&m_shadeDielectricSecPipeline },
        { &classifyCode,            "classify_fast",       &m_classifyFastPipeline,            kClassifyFastSpec,  true },
        { &classifyCode,            "classify_fast_compact",&m_classifyFastCompactPipeline,    kClassifyFastCompactSpec, true },
        { &shadeDiffuseCode,        "shade_diffuse_fast",  &m_shadeDiffuseFastPipeline,        kPrimFastSpec,      true },
        { &shadeComplexCode,        "shade_complex_fast",  &m_shadeComplexFastPipeline,        kPrimFastSpec,      true },
        { &shadeDielectricCode,     "shade_dielectric_fast",&m_shadeDielectricFastPipeline,    kDielFastSpec,      true },
        { &shadeDiffuseCode,        "shade_diffuse_fast_proxy",    &m_shadeDiffuseFastProxyPipeline,    kPrimFastProxySpec, true },
        { &shadeComplexCode,        "shade_complex_fast_proxy",    &m_shadeComplexFastProxyPipeline,    kPrimFastProxySpec, true },
        { &shadeDielectricCode,     "shade_dielectric_fast_proxy", &m_shadeDielectricFastProxyPipeline, kDielFastProxySpec, true },
        { &shadeEmissiveCode,       "shade_emissive_fast", &m_shadeEmissiveFastPipeline,       kSecFastSpec,       true },
        { &shadeDiffuseSecCode,     "shade_diffuse_sec_fast",  &m_shadeDiffuseSecFastPipeline,  kSecFastSpec,      true },
        { &shadeComplexSecCode,     "shade_complex_sec_fast",  &m_shadeComplexSecFastPipeline,  kSecFastSpec,      true },
        { &shadeDielectricSecCode,  "shade_dielectric_sec_fast",&m_shadeDielectricSecFastPipeline, kSecFastSpec,   true }
    });

    // Initialize DGCManager with Execution Set support flag:
    // [0] classify, [1] intersect, [2] shade, [3] shadow
    m_dgcManager = std::make_unique<DGCManager>(m_device, m_allocator, m_pipelineLayout, m_supportsExecutionSet, m_enableDgcPreprocess);
    m_dgcManager->initExecutionSet({
        m_classifyPipeline,
        m_intersectPipeline,
        m_shadePipeline,
        m_shadowPipeline
    });

    if (m_shadeDiffusePipeline && m_shadeComplexPipeline && m_shadeDielectricPipeline && m_shadeEmissivePipeline) {
        m_primaryMatPipelines = {
            m_shadeDiffusePipeline,     // Slot 0: STANDARD (Diffuse + Conductor)
            m_shadeComplexPipeline,     // Slot 1: COMPLEX
            m_shadeDielectricPipeline,  // Slot 2: DIELECTRIC
            m_shadeEmissivePipeline     // Slot 3: EMISSIVE
        };

        VkPipeline secDiffuse = m_shadeDiffuseSecPipeline ? m_shadeDiffuseSecPipeline : m_shadeDiffusePipeline;
        VkPipeline secComplex = m_shadeComplexSecPipeline ? m_shadeComplexSecPipeline : m_shadeComplexPipeline;
        VkPipeline secDielectric = m_shadeDielectricSecPipeline ? m_shadeDielectricSecPipeline : m_shadeDielectricPipeline;

        m_secondaryMatPipelines = {
            secDiffuse,                 // Slot 0: STANDARD Sec
            secComplex,                 // Slot 1: COMPLEX Sec
            secDielectric,              // Slot 2: DIELECTRIC Sec
            m_shadeEmissivePipeline     // Slot 3: EMISSIVE
        };

        if (m_shadeDiffuseFastPipeline && m_shadeComplexFastPipeline &&
            m_shadeDielectricFastPipeline && m_shadeEmissiveFastPipeline) {
            m_primaryFastMatPipelines = {
                m_shadeDiffuseFastPipeline,
                m_shadeComplexFastPipeline,
                m_shadeDielectricFastPipeline,
                m_shadeEmissiveFastPipeline
            };
            if (m_shadeDiffuseFastProxyPipeline && m_shadeComplexFastProxyPipeline &&
                m_shadeDielectricFastProxyPipeline) {
                m_primaryFastProxyMatPipelines = {
                    m_shadeDiffuseFastProxyPipeline,
                    m_shadeComplexFastProxyPipeline,
                    m_shadeDielectricFastProxyPipeline,
                    m_shadeEmissiveFastPipeline
                };
            }
            VkPipeline secFastDiff = m_shadeDiffuseSecFastPipeline ? m_shadeDiffuseSecFastPipeline : secDiffuse;
            VkPipeline secFastComp = m_shadeComplexSecFastPipeline ? m_shadeComplexSecFastPipeline : secComplex;
            VkPipeline secFastDiel = m_shadeDielectricSecFastPipeline ? m_shadeDielectricSecFastPipeline : secDielectric;
            m_secondaryFastMatPipelines = {
                secFastDiff,
                secFastComp,
                secFastDiel,
                m_shadeEmissiveFastPipeline
            };
        }

        rebuildMaterialExecutionSets();
    }
}

void WavefrontPipeline::buildComputePipelinesBatch(const std::vector<ComputePipelineSpec>& specs) {
    std::vector<const ComputePipelineSpec*> active;
    active.reserve(specs.size());
    for (const auto& s : specs) {
        if (s.code && !s.code->empty() && s.outPipeline && *s.outPipeline == VK_NULL_HANDLE) {
            active.push_back(&s);
        }
    }
    if (active.empty()) {
        return;
    }

    const size_t n = active.size();
    static constexpr std::array<VkSpecializationMapEntry, 5> kSpecMapEntries = {{
        { 0u, 0u * sizeof(uint32_t), sizeof(uint32_t) },
        { 1u, 1u * sizeof(uint32_t), sizeof(uint32_t) },
        { 2u, 2u * sizeof(uint32_t), sizeof(uint32_t) },
        { 3u, 3u * sizeof(uint32_t), sizeof(uint32_t) },
        { 4u, 4u * sizeof(uint32_t), sizeof(uint32_t) }
    }};
    std::vector<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo> subgroupInfos(n);
    std::vector<VkShaderModuleCreateInfo> moduleInfos(n);
    std::vector<VkSpecializationInfo> specInfos(n);
    std::vector<VkPipelineCreateFlags2CreateInfo> flags2Infos(n);
    std::vector<VkComputePipelineCreateInfo> compInfos(n);
    std::vector<VkPipeline> pipes(n, VK_NULL_HANDLE);

    for (size_t i = 0; i < n; ++i) {
        subgroupInfos[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        subgroupInfos[i].pNext = nullptr;
        subgroupInfos[i].requiredSubgroupSize = 32;

        moduleInfos[i].sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        moduleInfos[i].pNext = m_supportsSubgroupSizeControl ? &subgroupInfos[i] : nullptr;
        moduleInfos[i].codeSize = active[i]->code->size();
        moduleInfos[i].pCode = reinterpret_cast<const uint32_t*>(active[i]->code->data());

        if (active[i]->useSpecConstants) {
            specInfos[i].mapEntryCount = static_cast<uint32_t>(kSpecMapEntries.size());
            specInfos[i].pMapEntries = kSpecMapEntries.data();
            specInfos[i].dataSize = sizeof(active[i]->specConstants);
            specInfos[i].pData = active[i]->specConstants.data();
        }

        flags2Infos[i].sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO;
        flags2Infos[i].pNext = nullptr;
        flags2Infos[i].flags = VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT;
        if (m_capturePipelineStats) {
            flags2Infos[i].flags |= VK_PIPELINE_CREATE_2_CAPTURE_STATISTICS_BIT_KHR;
        }

        compInfos[i].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        compInfos[i].pNext = &flags2Infos[i];
        compInfos[i].stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        compInfos[i].stage.pNext = &moduleInfos[i];
        compInfos[i].stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compInfos[i].stage.module = VK_NULL_HANDLE;
        compInfos[i].stage.pName = "main";
        compInfos[i].stage.pSpecializationInfo = active[i]->useSpecConstants ? &specInfos[i] : nullptr;
        compInfos[i].layout = m_pipelineLayout;
    }

    // Create one compute pipeline at a time so Khronos Validation Layers 1.4.357
    // do not crash on batched inline VkShaderModuleCreateInfo (maintenance5) arrays,
    // while still sharing m_pipelineCache across every shader compilation.
    // Bypass m_pipelineCache when capturing executable statistics so the driver compiles fresh.
    VkPipelineCache effectiveCache = m_capturePipelineStats ? VK_NULL_HANDLE : m_pipelineCache;
    for (size_t i = 0; i < n; ++i) {
        if (vkCreateComputePipelines(m_device, effectiveCache, 1, &compInfos[i], nullptr, &pipes[i]) != VK_SUCCESS) {
            for (size_t j = 0; j < i; ++j) {
                if (pipes[j] != VK_NULL_HANDLE) {
                    vkDestroyPipeline(m_device, pipes[j], nullptr);
                }
            }
            throw std::runtime_error(std::string("WavefrontPipeline: Failed to create compute pipeline ") + active[i]->name);
        }
    }

    for (size_t i = 0; i < n; ++i) {
        *active[i]->outPipeline = pipes[i];
        if (m_capturePipelineStats) {
            logPipelineExecutableStats(pipes[i], active[i]->name);
        }
    }
}

void WavefrontPipeline::logPipelineExecutableStats(VkPipeline pipeline, const char* name) const {
    if (!m_capturePipelineStats || !m_pfnGetPipeExecProps || !m_pfnGetPipeExecStats || pipeline == VK_NULL_HANDLE) {
        return;
    }
    VkPipelineInfoKHR pipeInfo{ VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR };
    pipeInfo.pipeline = pipeline;

    uint32_t execCount = 0;
    if (m_pfnGetPipeExecProps(m_device, &pipeInfo, &execCount, nullptr) != VK_SUCCESS || execCount == 0) {
        return;
    }
    std::vector<VkPipelineExecutablePropertiesKHR> execProps(execCount);
    for (auto& ep : execProps) {
        ep = {};
        ep.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR;
    }
    if (m_pfnGetPipeExecProps(m_device, &pipeInfo, &execCount, execProps.data()) != VK_SUCCESS) {
        return;
    }

    for (uint32_t ei = 0; ei < execCount; ++ei) {
        VkPipelineExecutableInfoKHR execInfo{ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR };
        execInfo.pipeline = pipeline;
        execInfo.executableIndex = ei;

        uint32_t statCount = 0;
        if (m_pfnGetPipeExecStats(m_device, &execInfo, &statCount, nullptr) != VK_SUCCESS || statCount == 0) {
            continue;
        }
        std::vector<VkPipelineExecutableStatisticKHR> stats(statCount);
        for (auto& st : stats) {
            st = {};
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR;
        }
        if (m_pfnGetPipeExecStats(m_device, &execInfo, &statCount, stats.data()) != VK_SUCCESS) {
            continue;
        }

        std::ostringstream oss;
        oss << "  [ISA Stats] " << name << " (" << execProps[ei].name << ", wave=" << execProps[ei].subgroupSize << "):";
        for (uint32_t si = 0; si < statCount; ++si) {
            const auto& st = stats[si];
            oss << " | " << st.name << "=";
            switch (st.format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                    oss << (st.value.b32 ? "true" : "false");
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                    oss << st.value.i64;
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                    oss << st.value.u64;
                    break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
                    oss << st.value.f64;
                    break;
                default:
                    oss << "?";
                    break;
            }
        }
        Logger::info("{}", oss.str());
    }
}

VkPipeline WavefrontPipeline::buildComputePipeline(const std::vector<char>& code, const char* name) {
    VkPipeline pipe = VK_NULL_HANDLE;
    buildComputePipelinesBatch({ { &code, name, &pipe } });
    return pipe;
}

void WavefrontPipeline::initAlphaIntersectPipeline(
    const std::vector<char>& intersectAlphaCode,
    const std::vector<char>& classifyAlphaCode,
    const std::vector<char>& shadowAlphaCode) {
    buildComputePipelinesBatch({
        { &intersectAlphaCode,      "intersect_alpha",       &m_intersectAlphaPipeline },
        { &classifyAlphaCode,       "classify_alpha",        &m_classifyAlphaPipeline },
        { &shadowAlphaCode,         "shadow_alpha",          &m_shadowAlphaPipeline }
    });
}

void WavefrontPipeline::initCoherenceSortPipelines(
    const std::vector<char>& prepCode,
    const std::vector<char>& histCode,
    const std::vector<char>& prefixCode,
    const std::vector<char>& scatterCode) {
    buildComputePipelinesBatch({
        { &prepCode,    "coh_sort_prep",    &m_cohSortPrepPipeline },
        { &histCode,    "coh_sort_hist",    &m_cohSortHistPipeline },
        { &prefixCode,  "coh_sort_prefix",  &m_cohSortPrefixPipeline },
        { &scatterCode, "coh_sort_scatter", &m_cohSortScatterPipeline }
    });
    if (hasCoherenceSortPipelines()) {
        if (m_coherenceEnvOverride) {
            Logger::info("WavefrontPipeline: Decoupled 12-bit coherence sort pipelines active (override mask={}, key={}, minRays={}).",
                         m_coherenceSortMask, m_coherenceKeyMode, m_coherenceMinRays);
        } else {
            Logger::info("WavefrontPipeline: Decoupled 12-bit coherence sort pipelines active (mode=adaptive Shadow, key={}, minRays={}).",
                         m_coherenceKeyMode, m_coherenceMinRays);
        }
    }
}

uint32_t WavefrontPipeline::getActiveCoherenceSortMask() const {
    if (m_coherenceEnvOverride) {
        return m_coherenceSortMask;
    }
    auto stageOn = [](const AdaptiveCoherenceStage& st) -> bool {
        return (st.phase == AdaptiveCoherenceStage::Phase::MeasureOn) ||
               (st.phase == AdaptiveCoherenceStage::Phase::Steady && st.enabled);
    };
    uint32_t mask = 0u;
    if (stageOn(m_adaptShadow)) mask |= 2u;
    return mask;
}

static inline void recordMemoryBarrier2(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

void WavefrontPipeline::recordCoherenceSort(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t sourceMode,
                                            uint32_t queueSlot, uint32_t maxCapacity,
                                            const glm::vec3& boundsMin, const glm::vec3& boundsMax,
                                            uint32_t indirectSlot) {
    if (!hasCoherenceSortPipelines()) return;

    const glm::vec3 sbMin = boundsMin;
    const glm::vec3 sbExt = glm::max(boundsMax - boundsMin, glm::vec3(1e-3f));
    const glm::vec3 sbInv = glm::vec3(1.0f) / sbExt;
    uint32_t axes[3] = { 0u, 1u, 2u };
    if (sbExt[axes[0]] < sbExt[axes[1]]) std::swap(axes[0], axes[1]);
    if (sbExt[axes[1]] < sbExt[axes[2]]) std::swap(axes[1], axes[2]);
    if (sbExt[axes[0]] < sbExt[axes[1]]) std::swap(axes[0], axes[1]);

    WavefrontCoherenceSortPC sortPC{
        .sourceMode = sourceMode,
        .queueSlot = queueSlot,
        .maxQueueCapacity = maxCapacity,
        .minSortCount = m_coherenceMinRays,
        .keyMode = m_coherenceKeyMode,
        .longAxis0 = axes[0],
        .longAxis1 = axes[1],
        .pad0 = (indirectSlot != UINT32_MAX) ? (indirectSlot + 1u) : 0u,
        .boundsMinX = sbMin.x,
        .boundsMinY = sbMin.y,
        .boundsMinZ = sbMin.z,
        .boundsInvExtentX = sbInv.x,
        .boundsInvExtentY = sbInv.y,
        .boundsInvExtentZ = sbInv.z
    };
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(sortPC), &sortPC);

    const VkBuffer metaBuf = m_coherenceSortMeta[frameSlot]->getBuffer();

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cohSortPrepPipeline);
    vkCmdDispatch(cmd, 1, 1, 1);
    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cohSortHistPipeline);
    vkCmdDispatchIndirect(cmd, metaBuf, 0);
    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cohSortPrefixPipeline);
    vkCmdDispatch(cmd, 1, 1, 1);
    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_cohSortScatterPipeline);
    vkCmdDispatchIndirect(cmd, metaBuf, 0);
    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
}

void WavefrontPipeline::rebuildMaterialExecutionSets() {
    if (m_restirPrimaryNrcMatPipelines.empty() &&
        m_shadeDiffuseRestirPipeline && m_shadeComplexRestirPipeline && m_shadeEmissiveRestirPipeline &&
        (m_shadeDielectricRestirNrcPipeline || m_shadeDielectricRestirPipeline)) {
        VkPipeline dielPrimNrc = m_shadeDielectricRestirNrcPipeline ? m_shadeDielectricRestirNrcPipeline : m_shadeDielectricRestirPipeline;
        if (m_shadeDiffuseSecRestirNrcPipeline || m_shadeComplexSecRestirNrcPipeline || m_shadeDielectricSecRestirNrcPipeline) {
            m_restirPrimaryNrcMatPipelines = {
                m_shadeDiffuseRestirPipeline,
                m_shadeComplexRestirPipeline,
                dielPrimNrc,
                m_shadeEmissiveRestirPipeline
            };
            VkPipeline secDiffRN = m_shadeDiffuseSecRestirNrcPipeline ? m_shadeDiffuseSecRestirNrcPipeline
                                 : (m_shadeDiffuseSecRestirPipeline ? m_shadeDiffuseSecRestirPipeline : m_shadeDiffuseRestirPipeline);
            VkPipeline secCompRN = m_shadeComplexSecRestirNrcPipeline ? m_shadeComplexSecRestirNrcPipeline
                                 : (m_shadeComplexSecRestirPipeline ? m_shadeComplexSecRestirPipeline : m_shadeComplexRestirPipeline);
            VkPipeline secDielRN = m_shadeDielectricSecRestirNrcPipeline ? m_shadeDielectricSecRestirNrcPipeline
                                 : (m_shadeDielectricSecRestirPipeline ? m_shadeDielectricSecRestirPipeline : dielPrimNrc);
            m_restirBounce1NrcMatPipelines = {
                secDiffRN,
                secCompRN,
                secDielRN,
                m_shadeEmissiveRestirPipeline
            };
        }
    }
    if (m_dgcManager && !m_primaryMatPipelines.empty()) {
        m_dgcManager->initMaterialExecutionSets({
            m_primaryMatPipelines,
            m_secondaryMatPipelines,
            m_restirPrimaryMatPipelines,
            m_restirBounce1MatPipelines,
            m_nrcPrimaryMatPipelines,
            m_nrcSecondaryMatPipelines,
            m_primaryFastMatPipelines,
            m_secondaryFastMatPipelines,
            m_restirPrimaryNrcMatPipelines,
            m_restirBounce1NrcMatPipelines,
            m_primaryFastProxyMatPipelines
        });
    }
}

void WavefrontPipeline::initRestirVariants(
    const std::vector<char>& shadeDiffuseRestirCode,
    const std::vector<char>& shadeDiffuseSecRestirCode,
    const std::vector<char>& shadeComplexRestirCode,
    const std::vector<char>& shadeComplexSecRestirCode,
    const std::vector<char>& shadeDielectricRestirCode,
    const std::vector<char>& shadeEmissiveRestirCode,
    const std::vector<char>& restirGiReuseCode,
    const std::vector<char>& restirDiReuseCode,
    const std::vector<char>& shadeDielectricSecRestirCode) {
    buildComputePipelinesBatch({
        { &shadeDiffuseRestirCode,       "shade_diffuse_restir",       &m_shadeDiffuseRestirPipeline },
        { &shadeDiffuseSecRestirCode,    "shade_diffuse_sec_restir",   &m_shadeDiffuseSecRestirPipeline },
        { &shadeComplexRestirCode,       "shade_complex_restir",       &m_shadeComplexRestirPipeline },
        { &shadeComplexSecRestirCode,    "shade_complex_sec_restir",   &m_shadeComplexSecRestirPipeline },
        { &shadeDielectricRestirCode,    "shade_dielectric_restir",    &m_shadeDielectricRestirPipeline },
        { &shadeDielectricSecRestirCode, "shade_dielectric_sec_restir",&m_shadeDielectricSecRestirPipeline },
        { &shadeEmissiveRestirCode,      "shade_emissive_restir",      &m_shadeEmissiveRestirPipeline },
        { &restirGiReuseCode,            "restir_gi_reuse",            &m_restirGiReusePipeline },
        { &restirDiReuseCode,            "restir_di_reuse",            &m_restirDiReusePipeline }
    });

    if (m_restirPrimaryMatPipelines.empty() &&
        m_shadeDiffuseRestirPipeline && m_shadeComplexRestirPipeline &&
        m_shadeDielectricRestirPipeline && m_shadeEmissiveRestirPipeline) {
        m_restirPrimaryMatPipelines = {
            m_shadeDiffuseRestirPipeline,
            m_shadeComplexRestirPipeline,
            m_shadeDielectricRestirPipeline,
            m_shadeEmissiveRestirPipeline
        };
        VkPipeline secDiffRestir = m_shadeDiffuseSecRestirPipeline ? m_shadeDiffuseSecRestirPipeline : m_shadeDiffuseRestirPipeline;
        VkPipeline secCompRestir = m_shadeComplexSecRestirPipeline ? m_shadeComplexSecRestirPipeline : m_shadeComplexRestirPipeline;
        VkPipeline secDielRestir = m_shadeDielectricSecRestirPipeline ? m_shadeDielectricSecRestirPipeline : m_shadeDielectricRestirPipeline;
        m_restirBounce1MatPipelines = {
            secDiffRestir,
            secCompRestir,
            secDielRestir,
            m_shadeEmissiveRestirPipeline
        };
        rebuildMaterialExecutionSets();
    }
}

void WavefrontPipeline::initSpecializedVariants(
    const std::vector<char>& intersectAlphaCode,
    const std::vector<char>& shadeDiffuseRestirCode,
    const std::vector<char>& shadeDiffuseSecRestirCode,
    const std::vector<char>& shadeComplexRestirCode,
    const std::vector<char>& shadeComplexSecRestirCode,
    const std::vector<char>& shadeDielectricRestirCode,
    const std::vector<char>& shadeEmissiveRestirCode,
    const std::vector<char>& restirGiReuseCode,
    const std::vector<char>& restirDiReuseCode,
    const std::vector<char>& shadeDielectricSecRestirCode,
    const std::vector<char>& classifyAlphaCode,
    const std::vector<char>& shadowAlphaCode) {
    buildComputePipelinesBatch({
        { &intersectAlphaCode,           "intersect_alpha",            &m_intersectAlphaPipeline },
        { &classifyAlphaCode,            "classify_alpha",             &m_classifyAlphaPipeline },
        { &shadowAlphaCode,              "shadow_alpha",               &m_shadowAlphaPipeline },
        { &shadeDiffuseRestirCode,       "shade_diffuse_restir",       &m_shadeDiffuseRestirPipeline },
        { &shadeDiffuseSecRestirCode,    "shade_diffuse_sec_restir",   &m_shadeDiffuseSecRestirPipeline },
        { &shadeComplexRestirCode,       "shade_complex_restir",       &m_shadeComplexRestirPipeline },
        { &shadeComplexSecRestirCode,    "shade_complex_sec_restir",   &m_shadeComplexSecRestirPipeline },
        { &shadeDielectricRestirCode,    "shade_dielectric_restir",    &m_shadeDielectricRestirPipeline },
        { &shadeDielectricSecRestirCode, "shade_dielectric_sec_restir",&m_shadeDielectricSecRestirPipeline },
        { &shadeEmissiveRestirCode,      "shade_emissive_restir",      &m_shadeEmissiveRestirPipeline },
        { &restirGiReuseCode,            "restir_gi_reuse",            &m_restirGiReusePipeline },
        { &restirDiReuseCode,            "restir_di_reuse",            &m_restirDiReusePipeline }
    });

    if (m_restirPrimaryMatPipelines.empty() &&
        m_shadeDiffuseRestirPipeline && m_shadeComplexRestirPipeline &&
        m_shadeDielectricRestirPipeline && m_shadeEmissiveRestirPipeline) {
        m_restirPrimaryMatPipelines = {
            m_shadeDiffuseRestirPipeline,
            m_shadeComplexRestirPipeline,
            m_shadeDielectricRestirPipeline,
            m_shadeEmissiveRestirPipeline
        };
        VkPipeline secDiffRestir = m_shadeDiffuseSecRestirPipeline ? m_shadeDiffuseSecRestirPipeline : m_shadeDiffuseRestirPipeline;
        VkPipeline secCompRestir = m_shadeComplexSecRestirPipeline ? m_shadeComplexSecRestirPipeline : m_shadeComplexRestirPipeline;
        VkPipeline secDielRestir = m_shadeDielectricSecRestirPipeline ? m_shadeDielectricSecRestirPipeline : m_shadeDielectricRestirPipeline;
        m_restirBounce1MatPipelines = {
            secDiffRestir,
            secCompRestir,
            secDielRestir,
            m_shadeEmissiveRestirPipeline
        };
        rebuildMaterialExecutionSets();
    }
}

void WavefrontPipeline::initNrcVariants(
    const std::vector<char>& shadeDiffuseNrcCode,
    const std::vector<char>& shadeDiffuseSecNrcCode,
    const std::vector<char>& shadeComplexNrcCode,
    const std::vector<char>& shadeComplexSecNrcCode,
    const std::vector<char>& shadeDielectricNrcCode,
    const std::vector<char>& shadeDielectricSecNrcCode,
    const std::vector<char>& shadeDiffuseSecRestirNrcCode,
    const std::vector<char>& shadeComplexSecRestirNrcCode,
    const std::vector<char>& shadeDielectricRestirNrcCode,
    const std::vector<char>& shadeDielectricSecRestirNrcCode) {
    buildComputePipelinesBatch({
        { &shadeDiffuseNrcCode,             "shade_diffuse_nrc",              &m_shadeDiffuseNrcPipeline },
        { &shadeDiffuseSecNrcCode,          "shade_diffuse_sec_nrc",          &m_shadeDiffuseSecNrcPipeline },
        { &shadeComplexNrcCode,             "shade_complex_nrc",              &m_shadeComplexNrcPipeline },
        { &shadeComplexSecNrcCode,          "shade_complex_sec_nrc",          &m_shadeComplexSecNrcPipeline },
        { &shadeDielectricNrcCode,          "shade_dielectric_nrc",           &m_shadeDielectricNrcPipeline },
        { &shadeDielectricSecNrcCode,       "shade_dielectric_sec_nrc",       &m_shadeDielectricSecNrcPipeline },
        { &shadeDiffuseSecRestirNrcCode,    "shade_diffuse_sec_restir_nrc",   &m_shadeDiffuseSecRestirNrcPipeline },
        { &shadeComplexSecRestirNrcCode,    "shade_complex_sec_restir_nrc",   &m_shadeComplexSecRestirNrcPipeline },
        { &shadeDielectricRestirNrcCode,    "shade_dielectric_restir_nrc",    &m_shadeDielectricRestirNrcPipeline },
        { &shadeDielectricSecRestirNrcCode, "shade_dielectric_sec_restir_nrc",&m_shadeDielectricSecRestirNrcPipeline }
    });

    if (m_nrcPrimaryMatPipelines.empty() &&
        m_shadeDiffuseNrcPipeline && m_shadeComplexNrcPipeline &&
        m_shadeDielectricNrcPipeline && m_shadeEmissivePipeline) {
        m_nrcPrimaryMatPipelines = {
            m_shadeDiffuseNrcPipeline,
            m_shadeComplexNrcPipeline,
            m_shadeDielectricNrcPipeline,
            m_shadeEmissivePipeline
        };
        VkPipeline secDiffNrc = m_shadeDiffuseSecNrcPipeline ? m_shadeDiffuseSecNrcPipeline : m_shadeDiffuseNrcPipeline;
        VkPipeline secCompNrc = m_shadeComplexSecNrcPipeline ? m_shadeComplexSecNrcPipeline : m_shadeComplexNrcPipeline;
        VkPipeline secDielNrc = m_shadeDielectricSecNrcPipeline ? m_shadeDielectricSecNrcPipeline : m_shadeDielectricNrcPipeline;
        m_nrcSecondaryMatPipelines = {
            secDiffNrc,
            secCompNrc,
            secDielNrc,
            m_shadeEmissivePipeline
        };
        rebuildMaterialExecutionSets();
    }
}

static inline void recordMemoryBarrier2(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess)
{
    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void WavefrontPipeline::writeTimestamp(VkCommandBuffer cmd, uint32_t frameSlot, uint64_t* dest,
                                       VkPipelineStageFlags2 stage) {
    auto& rec = m_timestampRecords[frameSlot];
    if (rec.destPtrs.size() >= MAX_WAVEFRONT_TIMESTAMP_QUERIES) return;
    uint32_t queryIdx = static_cast<uint32_t>(rec.destPtrs.size());
    rec.destPtrs.push_back(dest);
    vkCmdWriteTimestamp2(cmd, stage, m_queryPools[frameSlot], queryIdx);
}

void WavefrontPipeline::recordFrame(VkCommandBuffer cmd, uint32_t frameSlot, uint32_t width, uint32_t height,
                                    uint32_t spp, uint32_t maxBounces,
                                    const WavefrontSceneData& sceneData) {
    if (frameSlot >= 2) frameSlot = 0;
    ++m_recordFrameSeq;
    m_slotFrameSeq[frameSlot] = m_recordFrameSeq;
    const uint32_t activeCohMask = getActiveCoherenceSortMask();
    m_slotCoherenceSortMask[frameSlot] = activeCohMask;
    m_hasRecordedSlot[frameSlot] = true;
    m_slotBounces[frameSlot] = maxBounces;

    // 3. Coarse-Batch or Monolithic Frame Sizing
    uint32_t numBatches = sceneData.batchCount;
    if (numBatches == 0) {
        if (sceneData.batchPixels > 0) {
            numBatches = (width * height + sceneData.batchPixels - 1) / sceneData.batchPixels;
        } else {
            numBatches = 1;
        }
    }
    // In multi-GPU checkerboard mode, do not subdivide tiles
    if (sceneData.tileOffsetX != 0 || sceneData.tileOffsetY != 0) {
        numBatches = 1;
    }
    if (numBatches < 1) numBatches = 1;
    m_slotBatches[frameSlot] = numBatches;

    auto& tsRecord = m_timestampRecords[frameSlot];
    tsRecord.reset(numBatches, maxBounces);

    vkCmdResetQueryPool(cmd, m_queryPools[frameSlot], 0, MAX_WAVEFRONT_TIMESTAMP_QUERIES);
    writeTimestamp(cmd, frameSlot, &tsRecord.frameStart);

    m_sortMode = sceneData.sortMode;
    m_secondarySortMode = sceneData.secondarySortMode;
    uint32_t fw = (sceneData.fullWidth > 0) ? sceneData.fullWidth : width;
    uint32_t fh = (sceneData.fullHeight > 0) ? sceneData.fullHeight : height;
    uint32_t storeWidth = (sceneData.tileOffsetX == 2u || sceneData.tileOffsetX == 3u) ? width : fw;

    const bool dgcExecSetActive = (m_dgcManager && m_dgcManager->isSupported() && m_dgcManager->isMaterialDGCSupported());
    const VkPipelineStageFlags2 indirectDstStages =
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
        VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
        (dgcExecSetActive ? VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT : 0);
    const VkAccessFlags2 indirectDstAccess =
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
        (dgcExecSetActive ? VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT : 0);

    VkDeviceSize indirectClearBytes = std::clamp<VkDeviceSize>(
        static_cast<VkDeviceSize>(maxBounces) * (sceneData.sortMode != 0 ? 256 : 48),
        4096, m_indirectArgs[frameSlot]->getSize());
    VkDeviceSize dgcClearBytes = std::clamp<VkDeviceSize>(
        static_cast<VkDeviceSize>(maxBounces) * (sceneData.sortMode != 0 ? 256 : 48),
        1024, m_dgcStream[frameSlot]->getSize());

    vkCmdFillBuffer(cmd, m_indirectArgs[frameSlot]->getBuffer(), 0, indirectClearBytes, 0);
    if (dgcExecSetActive) {
        vkCmdFillBuffer(cmd, m_dgcStream[frameSlot]->getBuffer(), 0, dgcClearBytes, 0);
    }
    vkCmdFillBuffer(cmd, m_queueCounters[frameSlot]->getBuffer(), 0, 256, 0);

    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    if (!m_dummyImageTransitioned && m_dummyStorageImage) {
        VkClearColorValue zeroClear{};
        VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        m_dummyStorageImage->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        for (Image* intDummy : { m_dummyR32uiImage.get(), m_dummyRg32uiImage.get(), m_dummyRgba32uiImage.get(), m_dummyR8Image.get() }) {
            if (intDummy) {
                intDummy->transitionLayout(cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                vkCmdClearColorImage(cmd, intDummy->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &colorRange);
                intDummy->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
        }
        m_dummyImageTransitioned = true;
    }

    uint32_t numBatchesX = 1, numBatchesY = 1;
    if (numBatches > 1) {
        float screenAspect = static_cast<float>(width) / static_cast<float>(height);
        float bestMetric = 1e9f;
        uint32_t bestNx = 1, bestNy = 1;
        for (uint32_t nx = 1; nx <= numBatches; ++nx) {
            if (numBatches % nx == 0) {
                uint32_t ny = numBatches / nx;
                float tileAspect = screenAspect * (static_cast<float>(ny) / static_cast<float>(nx));
                float metric = std::abs(std::log(tileAspect));
                if (metric < bestMetric) {
                    bestMetric = metric;
                    bestNx = nx;
                    bestNy = ny;
                }
            }
        }
        numBatchesX = bestNx;
        numBatchesY = bestNy;
    }

    uint32_t batchBaseW = width / numBatchesX;
    uint32_t batchRemW  = width % numBatchesX;
    uint32_t batchBaseH = height / numBatchesY;
    uint32_t batchRemH  = height % numBatchesY;

    // Bind unified Set 0 (buffers/images/TLAS) and Set 1 (unbounded bindless sceneTextures[] for frameSlot) ONCE for the frame
    std::array<VkDescriptorSet, 2> wfSets = { m_descSetsEven[frameSlot], m_bindlessTexSets[frameSlot] };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, static_cast<uint32_t>(wfSets.size()), wfSets.data(), 0, nullptr);

    uint32_t effectiveSpp = (m_warmupSppOverride > 0) ? m_warmupSppOverride : spp;
    uint32_t adaptiveExtraCap = std::min(sceneData.adaptiveMaxExtraRays, 8u);
    uint32_t totalSamplePasses = effectiveSpp + adaptiveExtraCap;
    m_slotSamplePasses[frameSlot] = totalSamplePasses;
    uint32_t effDisplayHeight = (sceneData.displayHeight > 0u) ? sceneData.displayHeight : fh;
    uint32_t dgcMatDispatchOrdinal = 0;
    for (uint32_t sampleIdx = 0; sampleIdx < totalSamplePasses; ++sampleIdx) {
        for (uint32_t batch = 0; batch < numBatches; ++batch) {
            uint32_t globalBatchIdx = sampleIdx * numBatches + batch;
            bool canProfileBatch = (sampleIdx == 0);
            auto& batchTs = tsRecord.batches[batch];

            uint32_t bx = (numBatches > 1) ? (batch % numBatchesX) : 0u;
            uint32_t by = (numBatches > 1) ? (batch / numBatchesX) : 0u;

            uint32_t batchOffX = (numBatches > 1) ? (bx * batchBaseW + std::min(bx, batchRemW)) : sceneData.tileOffsetX;
            uint32_t batchOffY = (numBatches > 1) ? (by * batchBaseH + std::min(by, batchRemH)) : sceneData.tileOffsetY;
            uint32_t curBatchW = (numBatches > 1) ? (batchBaseW + (bx < batchRemW ? 1u : 0u)) : width;
            uint32_t curBatchH = (numBatches > 1) ? (batchBaseH + (by < batchRemH ? 1u : 0u)) : height;
            uint32_t tileSzX = (numBatches > 1) ? curBatchW : 0;
            uint32_t tileSzY = (numBatches > 1) ? curBatchH : 0;
            uint32_t activeMaxCapacity = std::min(m_maxCapacity, ((curBatchW * curBatchH + 1023u) & ~1023u));

            if (globalBatchIdx > 0) {
                // Inter-batch / inter-sample barrier: Wait for all previous compute shader passes to complete
                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

                vkCmdFillBuffer(cmd, m_indirectArgs[frameSlot]->getBuffer(), 0, indirectClearBytes, 0);
                if (m_dgcManager->isSupported() && m_dgcManager->isMaterialDGCSupported()) {
                    vkCmdFillBuffer(cmd, m_dgcStream[frameSlot]->getBuffer(), 0, dgcClearBytes, 0);
                }
                vkCmdFillBuffer(cmd, m_queueCounters[frameSlot]->getBuffer(), 0, 256, 0);
                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }

            // 3a. Classify & Primary Ray Generation
            const bool wfHasAlphaMask = (sceneData.cameraFlags & (1u << 10)) != 0u;
            const bool wfHasProxyBvh = (sceneData.cameraFlags & (1u << 19)) != 0u;
            const bool wfNeedComplexShadow = ((sceneData.cameraFlags & (1u << 27)) != 0u) ||
                                             (((sceneData.cameraFlags & (1u << 26)) != 0u) && ((sceneData.cameraFlags & (1u << 8)) != 0u));
            const bool usePureMcFast = (sceneData.captureMlData == 0u) && !wfNeedComplexShadow;
            const bool wfCompactPrimary = (sceneData.gbufferFlags == (1u << 31));
            VkPipeline classifyPipe = (wfHasAlphaMask && m_classifyAlphaPipeline != VK_NULL_HANDLE)
                ? m_classifyAlphaPipeline
                : ((usePureMcFast && !wfHasAlphaMask)
                    ? ((wfCompactPrimary && m_classifyFastCompactPipeline != VK_NULL_HANDLE)
                        ? m_classifyFastCompactPipeline
                        : (m_classifyFastPipeline != VK_NULL_HANDLE ? m_classifyFastPipeline : m_classifyPipeline))
                    : m_classifyPipeline);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, classifyPipe);

            WavefrontClassifyPC classifyPC{
                .numTriangles = sceneData.numTriangles,
                .numMaterials = sceneData.numMaterials,
                .numLights = sceneData.numLights,
                .width = curBatchW,
                .height = curBatchH,
                .useMorton = sceneData.useMorton,
                .hasEnvMap = sceneData.hasEnvMap,
                .envMapIntensity = sceneData.envMapIntensity,
                .maxQueueCapacity = activeMaxCapacity,
                .sppSampleIndex = sampleIdx,
                .tileOffsetX = batchOffX,
                .tileOffsetY = batchOffY,
                .tileSizeX = tileSzX,
                .tileSizeY = tileSzY,
                .sortMode = sceneData.sortMode,
                .numOpaqueTriangles = sceneData.numOpaqueTriangles,
                .fullWidth = fw,
                .fullHeight = fh,
                .captureMlData = sceneData.captureMlData,
                .pad0 = sceneData.gbufferFlags,
                .displayHeight = effDisplayHeight,
                .adaptiveMaxExtraRays = adaptiveExtraCap
            };
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(classifyPC), &classifyPC);
            {
                ScopedGpuDebugLabel lblClassify(cmd, "Wavefront::Classify", 0.25f, 0.55f, 0.90f);
                if (canProfileBatch) writeTimestamp(cmd, frameSlot, &batchTs.classifyStart);
                vkCmdDispatch(cmd, (curBatchW + 7) / 8, (curBatchH + 3) / 4, 1);
                if (canProfileBatch) writeTimestamp(cmd, frameSlot, &batchTs.classifyEnd);
            }

            // Barrier: Classify -> Bounce 0 Shade (Global memory barrier2 covering compute + indirect/DGC preprocess)
            recordMemoryBarrier2(cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                indirectDstStages,
                indirectDstAccess);

            if (sampleIdx == 0 && batch == 0 && m_postClassifyCallback) {
                m_postClassifyCallback(cmd, frameSlot);
                std::array<VkDescriptorSet, 2> wfRebindSets = { m_descSetsEven[frameSlot], m_bindlessTexSets[frameSlot] };
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, static_cast<uint32_t>(wfRebindSets.size()), wfRebindSets.data(), 0, nullptr);
            }

        bool useMaterialSort = (sceneData.sortMode != 0 && m_shadeDiffusePipeline != VK_NULL_HANDLE && !m_primaryMatPipelines.empty());
        uint32_t effectiveSecondarySortMode = (!useMaterialSort && sceneData.secondarySortMode == 1u) ? 0u : sceneData.secondarySortMode;
        if (effectiveSecondarySortMode == 1u && !hasSecondaryIndexQueue()) {
            Logger::warn("WavefrontPipeline: secondarySortMode=1 requested without SecondaryIndexQueue; falling back to mode 0.");
            effectiveSecondarySortMode = 0u;
        }

        uint32_t batchPixels = curBatchW * curBatchH;
        const bool allowEarlyCutoff = sceneData.earlyBounceCutoff && !sceneData.enableNrc && (sceneData.earlyBounceCutoffThreshold > 0.0f);
        uint32_t minRayThreshold = allowEarlyCutoff
            ? std::min(batchPixels > 0 ? batchPixels - 1u : 0u, static_cast<uint32_t>(std::round(batchPixels * sceneData.earlyBounceCutoffThreshold))) : 0u;

        float maxRayDist = 10000.0f;
        if (sceneData.enableDistanceClamping) {
            if (sceneData.maxSecondaryRayDistance > 0.0f) {
                maxRayDist = sceneData.maxSecondaryRayDistance;
            } else {
                glm::vec3 extent = sceneData.sceneBoundsMax - sceneData.sceneBoundsMin;
                float sceneDiameter = glm::length(extent);
                if (sceneDiameter > 0.01f) {
                    maxRayDist = sceneDiameter * 1.25f;
                }
            }
        }

        // 4. Multi-Bounce Loop for this Frame
        for (uint32_t b = 0; b < maxBounces; ++b) {
            auto& bTs = batchTs.bounces[b];
            bool canProfileBounce = (sampleIdx == 0);
            bool needIntersect = (b + 1 < maxBounces);

            // 4a. Shading microkernel(s)
            WavefrontShadePC shadePC{
                .numTriangles = sceneData.numTriangles,
                .numMaterials = sceneData.numMaterials,
                .numLights = sceneData.numLights,
                .width = storeWidth,
                .height = fh,
                .currentBounce = b,
                .maxBounces = maxBounces,
                .maxQueueCapacity = activeMaxCapacity,
                .sppSampleIndex = sampleIdx,
                .hasEnvMap = sceneData.hasEnvMap,
                .envMapIntensity = sceneData.envMapIntensity,
                .secondarySortMode = effectiveSecondarySortMode,
                .enableNrc = sceneData.enableNrc ? 1u : 0u,
                .nrcBounce = sceneData.nrcBounce,
                .nrcTrainRatio = sceneData.nrcTrainRatio,
                .frameIndex = sceneData.frameIndex,
                .numOpaqueTriangles = sceneData.numOpaqueTriangles,
                .captureMlData = sceneData.captureMlData,
                .indirectClamp = sceneData.indirectClamp,
                .deltaUnroll = sceneData.deltaUnroll,
                .restirMCap = sceneData.restirMCap,
                .minRayThreshold = minRayThreshold,
                .pixelOffsetY = (sceneData.tileOffsetX == 3u) ? sceneData.tileOffsetY : 0u,
                .maxRayDistance = maxRayDist,
                .displayHeight = effDisplayHeight,
                .adaptiveMaxExtraRays = adaptiveExtraCap
            };
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadePC), &shadePC);

            if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.shadeStart);

            {
                ScopedGpuDebugLabel lblShade(cmd, "Wavefront::BounceShade", 0.25f, 0.70f, 0.95f);
                if (useMaterialSort) {
                bool isRestirGI = (sceneData.cameraFlags & (1u << 9)) != 0;
                uint32_t execSetIdx = 0u;
                const std::vector<VkPipeline>* matPipelinesPtr = &m_primaryMatPipelines;
                if (isRestirGI && !m_restirPrimaryMatPipelines.empty()) {
                    if (b == 0u) {
                        if (sceneData.enableNrc && !m_restirPrimaryNrcMatPipelines.empty()) {
                            execSetIdx = 8u;
                            matPipelinesPtr = &m_restirPrimaryNrcMatPipelines;
                        } else {
                            execSetIdx = 2u;
                            matPipelinesPtr = &m_restirPrimaryMatPipelines;
                        }
                    } else if (b == 1u) {
                        if (sceneData.streamlineSecondaryShading && !m_restirBounce1MatPipelines.empty()) {
                            if (sceneData.enableNrc && !m_restirBounce1NrcMatPipelines.empty()) {
                                execSetIdx = 9u;
                                matPipelinesPtr = &m_restirBounce1NrcMatPipelines;
                            } else {
                                execSetIdx = 3u;
                                matPipelinesPtr = &m_restirBounce1MatPipelines;
                            }
                        } else if (sceneData.enableNrc && !m_nrcPrimaryMatPipelines.empty()) {
                            execSetIdx = 4u;
                            matPipelinesPtr = &m_nrcPrimaryMatPipelines;
                        } else {
                            execSetIdx = 0u;
                            matPipelinesPtr = &m_primaryMatPipelines;
                        }
                    } else if (sceneData.enableNrc && !m_nrcPrimaryMatPipelines.empty()) {
                        if (sceneData.streamlineSecondaryShading && !m_nrcSecondaryMatPipelines.empty()) {
                            execSetIdx = 5u;
                            matPipelinesPtr = &m_nrcSecondaryMatPipelines;
                        } else {
                            execSetIdx = 4u;
                            matPipelinesPtr = &m_nrcPrimaryMatPipelines;
                        }
                    } else if (sceneData.streamlineSecondaryShading && !m_secondaryMatPipelines.empty()) {
                        if (usePureMcFast && !m_secondaryFastMatPipelines.empty()) {
                            execSetIdx = 7u;
                            matPipelinesPtr = &m_secondaryFastMatPipelines;
                        } else {
                            execSetIdx = 1u;
                            matPipelinesPtr = &m_secondaryMatPipelines;
                        }
                    }
                } else if (sceneData.enableNrc && !m_nrcPrimaryMatPipelines.empty()) {
                    if (b >= 1u && sceneData.streamlineSecondaryShading && !m_nrcSecondaryMatPipelines.empty()) {
                        execSetIdx = 5u;
                        matPipelinesPtr = &m_nrcSecondaryMatPipelines;
                    } else {
                        execSetIdx = 4u;
                        matPipelinesPtr = &m_nrcPrimaryMatPipelines;
                    }
                } else if (b >= 1u && sceneData.streamlineSecondaryShading && !m_secondaryMatPipelines.empty()) {
                    if (usePureMcFast && !m_secondaryFastMatPipelines.empty()) {
                        execSetIdx = 7u;
                        matPipelinesPtr = &m_secondaryFastMatPipelines;
                    } else {
                        execSetIdx = 1u;
                        matPipelinesPtr = &m_secondaryMatPipelines;
                    }
                } else if (b == 0u && usePureMcFast) {
                    if (wfHasProxyBvh && !m_primaryFastProxyMatPipelines.empty()) {
                        execSetIdx = 10u;
                        matPipelinesPtr = &m_primaryFastProxyMatPipelines;
                    } else if (!wfHasProxyBvh && !m_primaryFastMatPipelines.empty()) {
                        execSetIdx = 6u;
                        matPipelinesPtr = &m_primaryFastMatPipelines;
                    }
                }
                const auto& matPipelines = *matPipelinesPtr;

                VkDeviceSize shadeOffset = static_cast<VkDeviceSize>(b * 16 + 0) * 16;
                uint32_t numMatPipes = static_cast<uint32_t>(matPipelines.size());
                uint32_t sliceIdx = DGCManager::getFrameSliceIndex(frameSlot, dgcMatDispatchOrdinal++);
                VkDeviceAddress seqCountAddr = m_queueCounters[frameSlot]->getDeviceAddress(m_device) + offsetof(QueueCountersBuffer, activeMaterialSequenceCount);
                if (m_dgcManager->isSupported() && m_dgcManager->isMaterialDGCSupported()) {
                    m_dgcManager->recordMaterialPreprocess(cmd, matPipelines, m_dgcStream[frameSlot].get(), shadeOffset, sliceIdx, numMatPipes, seqCountAddr, execSetIdx);
                    m_dgcManager->recordPreprocessBarrier(cmd, sliceIdx);
                    m_dgcManager->recordMaterialExecute(cmd, matPipelines, m_dgcStream[frameSlot].get(), shadeOffset, sliceIdx, numMatPipes, true /* isPreprocessed */, seqCountAddr, execSetIdx);
                } else {
                    m_dgcManager->recordMaterialExecute(cmd, matPipelines, m_indirectArgs[frameSlot].get(), shadeOffset, sliceIdx, numMatPipes, false /* isPreprocessed */, seqCountAddr, execSetIdx);
                }
            } else {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_shadePipeline);
                VkDeviceSize shadeOffset = static_cast<VkDeviceSize>(b * 3 + 0) * 16;
                vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), shadeOffset);
            }
            }
            if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.shadeEnd);

            // Determine if shadow and intersect passes are required
            bool hasInlineShadows = sceneData.inlineShadows && ((sceneData.cameraFlags & (1u << 6)) != 0);
            const bool hasAnyNeeLight = (sceneData.numLights > 0) || sceneData.envNeeEnabled;
            const bool allowRestirReuseThisSample = (adaptiveExtraCap == 0u) || (sampleIdx == 0u);
            const bool runRestirDiReusePass = (b == 0) && useMaterialSort &&
                allowRestirReuseThisSample &&
                ((sceneData.cameraFlags & (1u << 9)) != 0) &&
                hasAnyNeeLight &&
                (m_restirDiReusePipeline != VK_NULL_HANDLE);
            const bool runRestirGiReusePass = (b == 1) && useMaterialSort &&
                allowRestirReuseThisSample &&
                ((sceneData.cameraFlags & (1u << 9)) != 0) &&
                (m_restirGiReusePipeline != VK_NULL_HANDLE);

            bool hasRestirPtIndirectShadow = allowRestirReuseThisSample && ((sceneData.cameraFlags & (1u << 9)) != 0) && (b == 1);
            bool needShadowDispatch = (hasAnyNeeLight || hasRestirPtIndirectShadow) &&
                (!hasInlineShadows || b > 0 || hasRestirPtIndirectShadow || runRestirDiReusePass);

            if (!needShadowDispatch && !needIntersect) {
                // Terminal bounce: no downstream shadow or intersect pass runs.
                // Omit s2dBarriers entirely, bypassing an unnecessary pipeline bubble.
                continue;
            }

            // Barrier: Shade -> Downstream (Shadow & Intersect indirect dispatches)
            recordMemoryBarrier2(cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

            uint32_t shadowSlot = useMaterialSort ? (b * 16u + 6u) : (b * 3u + 1u);
            uint32_t intersectSlot = useMaterialSort ? (b * 16u + 7u) : (b * 3u + 2u);
            VkDeviceSize shadowOffset = static_cast<VkDeviceSize>(shadowSlot) * 16;
            VkDeviceSize intersectOffset = static_cast<VkDeviceSize>(intersectSlot) * 16;

            glm::vec3 sbMin = (sceneData.boundsMin.x < sceneData.boundsMax.x) ? sceneData.boundsMin : sceneData.sceneBoundsMin;
            glm::vec3 sbMax = (sceneData.boundsMin.x < sceneData.boundsMax.x) ? sceneData.boundsMax : sceneData.sceneBoundsMax;
            glm::vec3 sbExt = glm::max(sbMax - sbMin, glm::vec3(1e-3f));
            glm::vec3 sbInv = glm::vec3(1.0f) / sbExt;

            const bool useShadowCoh = needShadowDispatch &&
                                      ((activeCohMask & 2u) != 0u) &&
                                      hasCoherenceSortPipelines();
            const bool useIntersectCoh = needIntersect &&
                                         (effectiveSecondarySortMode != 1u) &&
                                         ((activeCohMask & 1u) != 0u) &&
                                         hasCoherenceSortPipelines();

            WavefrontShadowPC shadowPC{
                .numTriangles = sceneData.numTriangles,
                .numMaterials = sceneData.numMaterials,
                .numLights = sceneData.numLights,
                .width = storeWidth,
                .height = fh,
                .frameIndex = sceneData.frameIndex,
                .sppSampleIndex = sampleIdx,
                .numOpaqueTriangles = sceneData.numOpaqueTriangles,
                .captureMlData = sceneData.captureMlData,
                .currentBounce = b,
                .useCoherenceSort = useShadowCoh ? 1u : 0u,
                .adaptiveMaxExtraRays = adaptiveExtraCap
            };
            WavefrontShadowPC shadowPCReuse = shadowPC;
            shadowPCReuse.useCoherenceSort = 0u;

            WavefrontIntersectPC intersectPC{
                .numTriangles = sceneData.numTriangles,
                .numMaterials = sceneData.numMaterials,
                .numLights = sceneData.numLights,
                .width = storeWidth,
                .height = fh,
                .currentBounce = b,
                .maxBounces = maxBounces,
                .maxQueueCapacity = activeMaxCapacity,
                .sppSampleIndex = sampleIdx,
                .hasEnvMap = sceneData.hasEnvMap,
                .envMapIntensity = sceneData.envMapIntensity,
                .sortMode = sceneData.sortMode,
                .numOpaqueTriangles = sceneData.numOpaqueTriangles,
                .secondarySortMode = effectiveSecondarySortMode,
                .octantBin = 0,
                .maxRayDistance = maxRayDist,
                .minRayThreshold = minRayThreshold,
                .boundsMinX = sbMin.x,
                .boundsMinY = sbMin.y,
                .boundsMinZ = sbMin.z,
                .boundsInvExtentX = sbInv.x,
                .boundsInvExtentY = sbInv.y,
                .boundsInvExtentZ = sbInv.z,
                .useCoherenceSort = useIntersectCoh ? 1u : 0u
            };

            const bool needComplexShadow = ((sceneData.cameraFlags & (1u << 27)) != 0u) ||
                                           (((sceneData.cameraFlags & (1u << 26)) != 0u) && ((sceneData.cameraFlags & (1u << 8)) != 0u));
            VkPipeline shadowPipe = (needComplexShadow && m_shadowAlphaPipeline != VK_NULL_HANDLE)
                ? m_shadowAlphaPipeline
                : m_shadowPipeline;

            // 4b. Shadow microkernel (100% coherent hardware ray queries via native vkCmdDispatchIndirect)
            if (needShadowDispatch) {
                ScopedGpuDebugLabel lblShadow(cmd, "Wavefront::BounceShadow", 0.45f, 0.45f, 0.85f);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.shadowStart);
                if (useShadowCoh) {
                    recordCoherenceSort(cmd, frameSlot, 1u, 0u, activeMaxCapacity, sbMin, sbMax, shadowSlot);
                }
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shadowPipe);
                vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadowPC), &shadowPC);
                vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), shadowOffset);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.shadowEnd);
            }

            // 4c. Intersect microkernel (pure BVH traversal for secondary rays)
            // Dispatched consecutively without inter-pass barrier against Shadow (queues and targets are disjoint,
            // except when both Shadow and Intersect share m_coherenceSortedIndices on this bounce).
            if (needIntersect) {
                ScopedGpuDebugLabel lblIntersect(cmd, "Wavefront::BounceIntersect", 0.20f, 0.65f, 0.70f);
                VkPipeline intersectPipe = (((sceneData.cameraFlags & (1u << 10)) != 0u) && m_intersectAlphaPipeline != VK_NULL_HANDLE)
                    ? m_intersectAlphaPipeline
                    : m_intersectPipeline;
                if (effectiveSecondarySortMode == 1u && useMaterialSort) {
                    // Option 1: On-Chip Directional Multi-Queue Binning (8 directional octants)
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, intersectPipe);

                    if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.intersectStart);

                    for (uint32_t oct = 0; oct < 8; ++oct) {
                        intersectPC.octantBin = oct;
                        intersectPC.maxRayDistance = maxRayDist;
                        intersectPC.minRayThreshold = minRayThreshold;
                        vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(intersectPC), &intersectPC);
                        VkDeviceSize octOffset = static_cast<VkDeviceSize>(b * 16 + 8 + oct) * 16;
                        vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), octOffset);
                    }

                    if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.intersectEnd);
                } else {
                    // Secondary sort disabled / single-queue indirect dispatch
                    if (useIntersectCoh && useShadowCoh) {
                        recordMemoryBarrier2(cmd,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                    }
                    if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.intersectStart);
                    if (useIntersectCoh) {
                        recordCoherenceSort(cmd, frameSlot, 0u, (b & 1u) ^ 1u, activeMaxCapacity, sbMin, sbMax, intersectSlot);
                    }
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, intersectPipe);
                    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(intersectPC), &intersectPC);
                    vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), intersectOffset);
                    if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.intersectEnd);
                }

                // Barrier: Shadow & Intersect -> Next Bounce Shade / ReSTIR GI Reuse
                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    indirectDstStages,
                    indirectDstAccess);
            }

            if (runRestirDiReusePass) {
                ScopedGpuDebugLabel lblDiReuse(cmd, "Wavefront::RestirDiReuse", 0.85f, 0.65f, 0.20f);
                if (!needIntersect) {
                    recordMemoryBarrier2(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
                }

                const uint32_t reuseDispatchH = (sceneData.tileOffsetX == 3u) ? curBatchH : fh;
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirDiReusePipeline);
                vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadePC), &shadePC);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.diReuseStart);
                vkCmdDispatch(cmd, (storeWidth + 15) / 16, (reuseDispatchH + 7) / 8, 1);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.diReuseEnd);

                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shadowPipe);
                vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadowPCReuse), &shadowPCReuse);
                const VkDeviceSize diReuseShadowOffset = static_cast<VkDeviceSize>(4) * 16;
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.diReuseShadowStart);
                vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), diReuseShadowOffset);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.diReuseShadowEnd);

                if (needIntersect) {
                    recordMemoryBarrier2(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        indirectDstStages,
                        indirectDstAccess);
                }
            }

            if (runRestirGiReusePass) {
                if (!needIntersect) {
                    recordMemoryBarrier2(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
                }

                const uint32_t reuseDispatchH = (sceneData.tileOffsetX == 3u) ? curBatchH : fh;
                WavefrontShadePC reusePC = shadePC;
                reusePC.currentBounce = (b + 1 < maxBounces) ? 1u : 0u;
                ScopedGpuDebugLabel lblGiReuse(cmd, "Wavefront::RestirGiReuse", 0.90f, 0.55f, 0.20f);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirGiReusePipeline);
                vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(reusePC), &reusePC);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.giReuseStart);
                vkCmdDispatch(cmd, (storeWidth + 7) / 8, (reuseDispatchH + 3) / 4, 1);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.giReuseEnd);

                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, shadowPipe);
                vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shadowPCReuse), &shadowPCReuse);
                const VkDeviceSize giReuseShadowOffset = static_cast<VkDeviceSize>(1 * 16 + 4) * 16;
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.giReuseShadowStart);
                vkCmdDispatchIndirect(cmd, m_indirectArgs[frameSlot]->getBuffer(), giReuseShadowOffset);
                if (canProfileBounce) writeTimestamp(cmd, frameSlot, &bTs.giReuseShadowEnd);

                if (needIntersect) {
                    recordMemoryBarrier2(cmd,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        indirectDstStages,
                        indirectDstAccess);
                }
            }
        } // end multi-bounce loop

            // Copy indirect arguments / ray counts across sample & adaptive passes into host-cached readback buffer
            const uint32_t rbSliceIdx = sampleIdx * numBatches + batch;
            if (m_indirectReadback[frameSlot] &&
                static_cast<VkDeviceSize>(rbSliceIdx + 1u) * 4096 <= m_indirectReadback[frameSlot]->getSize()) {
                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_READ_BIT);

                VkBufferCopy copyRegion{};
                copyRegion.srcOffset = 0;
                copyRegion.dstOffset = static_cast<VkDeviceSize>(rbSliceIdx) * 4096;
                copyRegion.size = 4096;
                vkCmdCopyBuffer(cmd, m_indirectArgs[frameSlot]->getBuffer(), m_indirectReadback[frameSlot]->getBuffer(), 1, &copyRegion);

                recordMemoryBarrier2(cmd,
                    VK_PIPELINE_STAGE_2_COPY_BIT,
                    VK_ACCESS_2_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_HOST_BIT,
                    VK_ACCESS_2_HOST_READ_BIT);
            }
        } // end batch loop
    } // end sampleIdx

    writeTimestamp(cmd, frameSlot, &tsRecord.frameEnd);

    // 5. Final Barrier: Accumulation Image Writes -> Downstream Postprocessing & Tonemapping
    recordMemoryBarrier2(cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT);
}

uint64_t WavefrontPipeline::getLastTotalBounce0ActiveRays(uint32_t frameSlot) const {
    if (frameSlot >= 2 || !m_hasRecordedSlot[frameSlot] || !m_indirectReadback[frameSlot]) {
        return 0ULL;
    }
    const void* pMapped = m_indirectReadback[frameSlot]->map();
    if (!pMapped) {
        return 0ULL;
    }
    m_indirectReadback[frameSlot]->invalidate(0, VK_WHOLE_SIZE);
    const bool isMaterialMode = (m_shadeDiffusePipeline != VK_NULL_HANDLE && m_sortMode != 0);
    const uint32_t numBatches = std::max(1u, m_slotBatches[frameSlot]);
    const uint32_t samplePasses = std::max(1u, m_slotSamplePasses[frameSlot]);

    struct BounceDispatchRead {
        uint32_t shadeX, shadeY, shadeZ, activeCount;
    };
    struct BounceMaterialRead {
        uint32_t diffX, diffY, diffZ, diffCount;
        uint32_t compX, compY, compZ, compCount;
        uint32_t dielX, dielY, dielZ, dielCount;
        uint32_t emisX, emisY, emisZ, emisCount;
    };

    uint64_t totalActive = 0ULL;
    for (uint32_t s = 0; s < samplePasses; ++s) {
        for (uint32_t batch = 0; batch < numBatches; ++batch) {
            const uint32_t slice = s * numBatches + batch;
            if (static_cast<VkDeviceSize>(slice + 1u) * 4096 > m_indirectReadback[frameSlot]->getSize()) {
                break;
            }
            const char* pSlice = static_cast<const char*>(pMapped) + static_cast<VkDeviceSize>(slice) * 4096;
            if (isMaterialMode) {
                const auto* m = reinterpret_cast<const BounceMaterialRead*>(pSlice);
                totalActive += static_cast<uint64_t>(m->diffCount) + m->compCount + m->dielCount + m->emisCount;
            } else {
                const auto* d = reinterpret_cast<const BounceDispatchRead*>(pSlice);
                totalActive += static_cast<uint64_t>(d->activeCount);
            }
        }
    }
    return totalActive;
}

double WavefrontPipeline::getQueueMemoryFootprintMb() const {
    VkDeviceSize totalBytes = 0;
    for (uint32_t slot = 0; slot < 2; ++slot) {
        if (m_rayGeomQueueA[slot]) totalBytes += m_rayGeomQueueA[slot]->getSize();
        if (m_rayGeomQueueB[slot]) totalBytes += m_rayGeomQueueB[slot]->getSize();
        if (m_rayStateQueueA[slot]) totalBytes += m_rayStateQueueA[slot]->getSize();
        if (m_rayStateQueueB[slot]) totalBytes += m_rayStateQueueB[slot]->getSize();
        if (m_rayHitQueue[slot]) totalBytes += m_rayHitQueue[slot]->getSize();
        if (m_shadowQueue[slot]) totalBytes += m_shadowQueue[slot]->getSize();
        if (m_materialIndexQueue[slot]) totalBytes += m_materialIndexQueue[slot]->getSize();
        if (m_secondaryIndexQueue[slot]) totalBytes += m_secondaryIndexQueue[slot]->getSize();
        if (m_queueCounters[slot]) totalBytes += m_queueCounters[slot]->getSize();
        if (m_indirectArgs[slot]) totalBytes += m_indirectArgs[slot]->getSize();
        if (m_dgcStream[slot]) totalBytes += m_dgcStream[slot]->getSize();
    }
    return static_cast<double>(totalBytes) / (1024.0 * 1024.0);
}

WavefrontPipeline::WavefrontProfilingData WavefrontPipeline::getProfilingData(uint32_t frameSlot, double timestampPeriodNs, uint32_t maxBounces) {
    WavefrontProfilingData data{};
    if (frameSlot >= 2 || !m_queryPools[frameSlot] || !m_hasRecordedSlot[frameSlot]) return data;

    uint32_t effectiveBounces = (m_slotBounces[frameSlot] > 0) ? m_slotBounces[frameSlot] : maxBounces;
    uint32_t numBatches = (m_slotBatches[frameSlot] > 0) ? m_slotBatches[frameSlot] : 1;

    auto& tsRecord = m_timestampRecords[frameSlot];
    uint32_t numQueries = static_cast<uint32_t>(tsRecord.destPtrs.size());
    if (numQueries == 0) return data;

    std::vector<uint64_t> ts(numQueries, 0);
    VkResult res = vkGetQueryPoolResults(m_device, m_queryPools[frameSlot], 0, numQueries,
                                         numQueries * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                         VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS) {
        return data;
    }

    // Pointer-scattering timestamp readback (NoGraphicsAPI style)
    for (uint32_t i = 0; i < numQueries; ++i) {
        if (tsRecord.destPtrs[i]) {
            *tsRecord.destPtrs[i] = ts[i];
        }
    }

    auto toMs = [&](uint64_t t1, uint64_t t0) -> double {
        return (t1 > t0 && t0 != 0) ? (t1 - t0) * timestampPeriodNs * 1e-6 : 0.0;
    };

    data.valid = true;
    data.totalMs = toMs(tsRecord.frameEnd, tsRecord.frameStart);
    data.numBatches = numBatches;
    data.prologueMs = !tsRecord.batches.empty() ? toMs(tsRecord.batches[0].classifyStart, tsRecord.frameStart) : 0.0;

    double totalClassifyMs = 0.0;
    for (uint32_t batch = 0; batch < numBatches && batch < tsRecord.batches.size(); ++batch) {
        totalClassifyMs += toMs(tsRecord.batches[batch].classifyEnd, tsRecord.batches[batch].classifyStart);
    }
    data.classifyMs = totalClassifyMs;
    data.resolveMs = 0.0;
    data.sortMode = m_sortMode;
    data.secondarySortMode = m_secondarySortMode;
    data.queueMemoryFootprintMb = getQueueMemoryFootprintMb();

    struct BounceDispatchCPU {
        uint32_t shadeX, shadeY, shadeZ, activeCount;
        uint32_t shadowX, shadowY, shadowZ, shadowCount;
        uint32_t intersectX, intersectY, intersectZ, nextCount;
    };
    struct BounceMaterialDispatchCPU {
        uint32_t diffX, diffY, diffZ, diffCount;     // Slot 0: Standard
        uint32_t compX, compY, compZ, compCount;     // Slot 1: Complex
        uint32_t dielX, dielY, dielZ, dielCount;     // Slot 2: Dielectric
        uint32_t emisX, emisY, emisZ, emisCount;     // Slot 3: Emissive
        uint32_t pad0X, pad0Y, pad0Z, pad0Count;     // Slot 4: Unused (DI/GI Reuse Shadow)
        uint32_t pad1X, pad1Y, pad1Z, pad1Count;     // Slot 5: Reserved (keeps slots 6..15 offsets invariant)
        uint32_t shadowX, shadowY, shadowZ, shadowCount; // Slot 6: Shadow
        uint32_t intersectX, intersectY, intersectZ, nextCount; // Slot 7: Intersect
        struct OctantDispatch {
            uint32_t x, y, z, count;
        } octants[8];
    };
    static_assert(sizeof(BounceMaterialDispatchCPU) == 256, "BounceMaterialDispatchCPU stride must be 256 bytes");

    const void* pMapped = m_indirectReadback[frameSlot] ? m_indirectReadback[frameSlot]->map() : nullptr;
    if (pMapped) {
        m_indirectReadback[frameSlot]->invalidate(0, VK_WHOLE_SIZE);
    }
    bool isMaterialMode = (m_shadeDiffusePipeline != VK_NULL_HANDLE && m_sortMode != 0);

    double totalTrafficBytes = 0.0;

    for (uint32_t b = 0; b < effectiveBounces; ++b) {
        BounceProfilingData bp{};
        bp.bounce = b;
        uint32_t totalIntersectGroups = 0;

        for (uint32_t batch = 0; batch < numBatches && batch < tsRecord.batches.size(); ++batch) {
            const auto& batchTs = tsRecord.batches[batch];
            if (b < batchTs.bounces.size()) {
                const auto& bTs = batchTs.bounces[b];
                bp.shadeMs += toMs(bTs.shadeEnd, bTs.shadeStart);
                bp.shadowMs += toMs(bTs.shadowEnd, bTs.shadowStart);
                data.diReuseMs += toMs(bTs.diReuseEnd, bTs.diReuseStart);
                data.diReuseShadowMs += toMs(bTs.diReuseShadowEnd, bTs.diReuseShadowStart);
                data.giReuseMs += toMs(bTs.giReuseEnd, bTs.giReuseStart);
                data.giReuseShadowMs += toMs(bTs.giReuseShadowEnd, bTs.giReuseShadowStart);
                if (b + 1 < effectiveBounces) {
                    bp.intersectMs += toMs(bTs.intersectEnd, bTs.intersectStart);
                }
                if (b == 0) {
                    bp.gapBeforeShadeMs += toMs(bTs.shadeStart, batchTs.classifyEnd);
                } else {
                    const auto& prevBTs = batchTs.bounces[b - 1];
                    uint64_t prevEnd = prevBTs.giReuseShadowEnd ? prevBTs.giReuseShadowEnd
                                     : (prevBTs.diReuseShadowEnd ? prevBTs.diReuseShadowEnd
                                     : (prevBTs.intersectEnd ? prevBTs.intersectEnd
                                     : (prevBTs.shadowEnd ? prevBTs.shadowEnd : prevBTs.shadeEnd)));
                    bp.gapBeforeShadeMs += toMs(bTs.shadeStart, prevEnd);
                }
                bp.gapBeforeShadowMs += toMs(bTs.shadowStart, bTs.shadeEnd);
                uint64_t preIntersectEnd = bTs.shadowEnd ? bTs.shadowEnd : bTs.shadeEnd;
                bp.gapBeforeIntersectMs += toMs(bTs.intersectStart, preIntersectEnd);
            }

            const uint32_t samplePasses = std::max(1u, m_slotSamplePasses[frameSlot]);
            for (uint32_t s = 0; s < samplePasses; ++s) {
                const uint32_t slice = s * numBatches + batch;
                if (!pMapped || static_cast<VkDeviceSize>(slice + 1u) * 4096 > m_indirectReadback[frameSlot]->getSize()) {
                    continue;
                }
                const char* pSlice = static_cast<const char*>(pMapped) + static_cast<VkDeviceSize>(slice) * 4096;
                if (isMaterialMode) {
                    const BounceMaterialDispatchCPU* matDispatches = reinterpret_cast<const BounceMaterialDispatchCPU*>(pSlice);
                    bp.diffCount += matDispatches[b].diffCount;
                    bp.compCount += matDispatches[b].compCount;
                    bp.dielCount += matDispatches[b].dielCount;
                    bp.emisCount += matDispatches[b].emisCount;
                    bp.shadowCount += matDispatches[b].shadowCount;
                    if (m_secondarySortMode == 1) {
                        for (int k = 0; k < 8; ++k) {
                            bp.nextCount += matDispatches[b].octants[k].count;
                            totalIntersectGroups += matDispatches[b].octants[k].x;
                        }
                    } else {
                        bp.nextCount += matDispatches[b].nextCount;
                        totalIntersectGroups += matDispatches[b].intersectX;
                    }
                } else {
                    const BounceDispatchCPU* dispatches = reinterpret_cast<const BounceDispatchCPU*>(pSlice);
                    bp.activeCount += dispatches[b].activeCount;
                    bp.shadowCount += dispatches[b].shadowCount;
                    bp.nextCount += dispatches[b].nextCount;
                    totalIntersectGroups += dispatches[b].intersectX;
                }
            }
        }

        if (isMaterialMode) {
            bp.activeCount = bp.diffCount + bp.compCount + bp.dielCount + bp.emisCount;
        } else {
            bp.diffCount = bp.activeCount;
        }

        if (pMapped && totalIntersectGroups == 0 && (b + 1 < effectiveBounces)) {
            bp.intersectMs = -1.0;
        }
        double validIntersectMs = (bp.intersectMs >= 0.0) ? bp.intersectMs : 0.0;
        bp.bounceTotalMs = bp.shadeMs + bp.shadowMs + validIntersectMs + bp.gapBeforeShadeMs + bp.gapBeforeShadowMs + bp.gapBeforeIntersectMs;

        if (b > 0 && bp.activeCount == 0 && bp.shadowCount == 0 && bp.nextCount == 0) {
            break;
        }

        const double matIdxBytes = isMaterialMode ? 4.0 : 0.0;
        double shadeRead = bp.activeCount * (48.0 + matIdxBytes);
        double shadeWrite = (bp.shadowCount * 32.0) + (bp.nextCount * 32.0);
        double shadowRead = bp.shadowCount * 32.0;
        double intersectTraffic = 0.0;
        if (b + 1 < effectiveBounces && bp.intersectMs >= 0.0) {
            intersectTraffic = bp.nextCount * (32.0 + matIdxBytes);
        }
        totalTrafficBytes += (shadeRead + shadeWrite + shadowRead + intersectTraffic);

        data.bounces.push_back(bp);
    }

    uint32_t primaryRays = (m_width * m_height);
    totalTrafficBytes += primaryRays * (48.0 + (isMaterialMode ? 4.0 : 0.0));
    data.estimatedVramTrafficMb = totalTrafficBytes / (1024.0 * 1024.0);

    updateAdaptiveCoherence(frameSlot, data);
    return data;
}

void WavefrontPipeline::updateAdaptiveCoherence(uint32_t frameSlot, const WavefrontProfilingData& data) {
    if (m_coherenceEnvOverride || !data.valid || !hasCoherenceSortPipelines() || frameSlot >= 2) {
        return;
    }
    const uint64_t seq = m_slotFrameSeq[frameSlot];
    if (seq <= 3 || seq <= m_lastAdaptProcessedSeq) {
        return;
    }
    m_lastAdaptProcessedSeq = seq;

    double shadowMs = 0.0;
    for (const auto& bp : data.bounces) {
        shadowMs += bp.shadowMs;
    }
    const uint32_t slotMask = m_slotCoherenceSortMask[frameSlot];
    const bool shadowWasOn = (slotMask & 2u) != 0u;

    auto stepStage = [](AdaptiveCoherenceStage& st, const char* name, bool wasOn, double ms, double minFloorMs) {
        if (ms <= 0.001) {
            return;
        }
        using Phase = AdaptiveCoherenceStage::Phase;
        switch (st.phase) {
        case Phase::MeasureOff:
            if (wasOn) return;
            st.offSumMs += ms;
            ++st.sampleCount;
            if (st.sampleCount >= 2u) {
                st.offAvgMs = st.offSumMs / static_cast<double>(st.sampleCount);
                if (st.offAvgMs < minFloorMs) {
                    st.phase = Phase::Steady;
                    st.enabled = false;
                    st.refMs = st.offAvgMs;
                    st.emaMs = st.offAvgMs;
                    st.steadyFrames = 0u;
                    Logger::info("WavefrontPipeline: Adaptive coherence [{}] DISABLED (off={:.3f} ms < {:.2f} ms floor).",
                                 name, st.offAvgMs, minFloorMs);
                } else {
                    st.phase = Phase::MeasureOn;
                    st.sampleCount = 0u;
                    st.onSumMs = 0.0;
                }
            }
            break;
        case Phase::MeasureOn:
            if (!wasOn) return;
            st.onSumMs += ms;
            ++st.sampleCount;
            if (st.sampleCount >= 2u) {
                const double onAvgMs = st.onSumMs / static_cast<double>(st.sampleCount);
                st.enabled = (onAvgMs < st.offAvgMs * 0.985);
                st.refMs = st.enabled ? onAvgMs : st.offAvgMs;
                st.emaMs = st.refMs;
                st.phase = Phase::Steady;
                st.steadyFrames = 0u;
                Logger::info("WavefrontPipeline: Adaptive coherence [{}] {} (off={:.3f} ms -> on={:.3f} ms).",
                             name, st.enabled ? "ENABLED" : "DISABLED", st.offAvgMs, onAvgMs);
            }
            break;
        case Phase::Steady:
            if (wasOn != st.enabled) return;
            st.emaMs = 0.9 * st.emaMs + 0.1 * ms;
            ++st.steadyFrames;
            if (st.steadyFrames >= 60u && std::abs(st.emaMs - st.refMs) > std::max(st.refMs * 0.30, 0.5)) {
                st.phase = Phase::MeasureOff;
                st.sampleCount = 0u;
                st.offSumMs = 0.0;
            }
            break;
        }
    };

    stepStage(m_adaptShadow, "Shadow", shadowWasOn, shadowMs, 0.65);
}

void WavefrontPipeline::printProfilingBreakdown(uint32_t frameSlot, double timestampPeriodNs, uint32_t maxBounces) {
    WavefrontProfilingData data = getProfilingData(frameSlot, timestampPeriodNs, maxBounces);
    if (!data.valid) return;

    const char* secSortStr = (data.secondarySortMode == 1) ? "Directional DGC (8-bin)" :
                             (data.secondarySortMode == 2) ? "Direct Coherent (Xiang 2023, K=4)" :
                             (data.secondarySortMode == 3) ? "Direct Coherent (Xiang 2023, K=8)" : "None";
    Logger::info("    --- Wavefront Sub-Pass GPU Timing Breakdown (Frame Total: {:.3f} ms, Secondary Sort: {}) ---",
                 data.totalMs, secSortStr);
    Logger::info("      [Prologue] Clears & Setup: {:.3f} ms", data.prologueMs);
    Logger::info("      [Primary] Classify: {:.3f} ms | VRAM Traffic: {:.1f} MB",
                 data.classifyMs, data.estimatedVramTrafficMb);

    bool isMaterialMode = (m_shadeDiffusePipeline != VK_NULL_HANDLE && m_sortMode != 0);
    for (const auto& bp : data.bounces) {
        std::string shadowStr = (bp.shadowMs > 0.0005) ? std::format("Shadow: {:.3f} ms ({} rays)", bp.shadowMs, bp.shadowCount)
                                                       : "Shadow: Inline (on-chip)";
        if (isMaterialMode) {
            Logger::info("      [Bounce {}] Gap1: {:.3f} ms | Shade: {:.3f} ms (std: {}, comp: {}, diel: {}, emis: {}) | {} | Intersect: {:.3f} ms ({} rays)",
                         bp.bounce, bp.gapBeforeShadeMs, bp.shadeMs, bp.diffCount, bp.compCount, bp.dielCount, bp.emisCount,
                         shadowStr, bp.intersectMs, bp.nextCount);
        } else {
            Logger::info("      [Bounce {}] Gap1: {:.3f} ms | Shade: {:.3f} ms ({} rays) | {} | Intersect: {:.3f} ms ({} rays)",
                         bp.bounce, bp.gapBeforeShadeMs, bp.shadeMs, bp.activeCount, shadowStr, bp.intersectMs, bp.nextCount);
        }
        if (bp.bounce == 0 && (data.diReuseMs > 0.0005 || data.diReuseShadowMs > 0.0005)) {
            Logger::info("      [ReSTIR DI Reuse] Compute: {:.3f} ms | Fallback Shadow: {:.3f} ms",
                         data.diReuseMs, data.diReuseShadowMs);
        }
        if (bp.bounce == 1 && (data.giReuseMs > 0.0005 || data.giReuseShadowMs > 0.0005)) {
            Logger::info("      [ReSTIR GI Reuse] Compute: {:.3f} ms | Fallback Shadow: {:.3f} ms",
                         data.giReuseMs, data.giReuseShadowMs);
        }
    }
}

} // namespace pathways
