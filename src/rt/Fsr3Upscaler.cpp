#include "rt/FsrUpscaler.hpp"
#include "rt/FfxSdkRuntime.hpp"
#include "vulkan/GpuDebugLabel.hpp"
#include "core/Logger.hpp"

#include <algorithm>
#include <cfloat>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace pathways {

FsrUpscaler::FsrUpscaler(
    VkDevice device,
    VkPhysicalDevice physicalDevice,
    VmaAllocator allocator,
    uint32_t renderWidth,
    uint32_t renderHeight,
    uint32_t displayWidth,
    uint32_t displayHeight,
    const std::vector<char>& sdkPrepSpv,
    VkFormat format,
    const std::string& instanceName,
    FsrVersion targetVersion,
    VkPipelineCache pipelineCache
) : m_device(device),
    m_physDevice(physicalDevice),
    m_allocator(allocator),
    m_pipelineCache(pipelineCache),
    m_renderWidth(renderWidth),
    m_renderHeight(renderHeight),
    m_displayWidth(displayWidth),
    m_displayHeight(displayHeight),
    m_format(format),
    m_targetVersion(targetVersion),
    m_instanceName(instanceName)
{
    probeHardwareCapabilities();
    resolveActiveVersion();

    initImages();
    createDescriptorSetLayouts();
    allocateDescriptorSets();
    createPipelines(sdkPrepSpv);
    if (m_physDevice != VK_NULL_HANDLE) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(m_physDevice, &props);
        m_timestampPeriodNs = (props.limits.timestampPeriod > 0.0f) ? static_cast<double>(props.limits.timestampPeriod) : 1.0;
        VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
        if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
            m_queryPool = VK_NULL_HANDLE;
        }
    }
    initFfxSdkContext();

    Logger::info("FsrUpscaler [{}] initialized: Render {}x{}, Display {}x{}, Active: {} (VRAM: {:.2f} MB)",
                 m_instanceName, m_renderWidth, m_renderHeight, m_displayWidth, m_displayHeight,
                 getActiveVersionName(), static_cast<double>(m_vramUsageBytes) / (1024.0 * 1024.0));
}

FsrUpscaler::~FsrUpscaler() {
    destroyFfxSdkContext();
    if (m_device != VK_NULL_HANDLE) {
        if (m_sdkPrepPipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, m_sdkPrepPipeline, nullptr);
            m_sdkPrepPipeline = VK_NULL_HANDLE;
        }
        if (m_sdkPrepPipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_device, m_sdkPrepPipelineLayout, nullptr);
            m_sdkPrepPipelineLayout = VK_NULL_HANDLE;
        }
        if (m_sdkPrepDescLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(m_device, m_sdkPrepDescLayout, nullptr);
            m_sdkPrepDescLayout = VK_NULL_HANDLE;
        }
        if (m_descPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
            m_descPool = VK_NULL_HANDLE;
        }
        if (m_queryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_device, m_queryPool, nullptr);
            m_queryPool = VK_NULL_HANDLE;
        }
    }
}

void FsrUpscaler::collectQueryResultsForSlot(uint32_t slot, bool /*waitForResult*/) {
    slot %= MAX_QUERY_SLOTS;
    const uint32_t mask = m_querySlotMask[slot];
    if (m_queryPool == VK_NULL_HANDLE || mask == 0u) {
        return;
    }
    std::array<uint64_t, QUERIES_PER_SLOT * 2u> results{};
    const uint32_t qBase = slot * QUERIES_PER_SLOT;
    const VkResult res = vkGetQueryPoolResults(
        m_device, m_queryPool, qBase, QUERIES_PER_SLOT,
        sizeof(results), results.data(), sizeof(uint64_t) * 2u,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res != VK_SUCCESS && res != VK_NOT_READY) {
        return;
    }
    auto pairReady = [&](uint32_t bit, uint32_t i0, uint32_t i1) {
        if ((mask & bit) == 0u) return true;
        return results[i0 * 2u + 1u] != 0ull && results[i1 * 2u + 1u] != 0ull;
    };
    if (!pairReady(1u, 0u, 1u) || !pairReady(2u, 2u, 3u)) {
        return;
    }
    m_querySlotMask[slot] = 0u;
    const double toMs = m_timestampPeriodNs * 1e-6;
    auto deltaMs = [&](uint32_t bit, uint32_t i0, uint32_t i1) {
        const uint64_t t0 = results[i0 * 2u];
        const uint64_t t1 = results[i1 * 2u];
        if ((mask & bit) == 0u || t1 <= t0) return 0.0;
        double d = static_cast<double>(t1 - t0) * toMs;
        return (d < 10000.0) ? d : 0.0;
    };
    m_lastTimings.prepMs    = deltaMs(1u, 0u, 1u);
    m_lastTimings.upscaleMs = deltaMs(2u, 2u, 3u);
    m_lastTimings.totalMs   = m_lastTimings.prepMs + m_lastTimings.upscaleMs;
    m_lastTimings.valid     = true;
}

void FsrUpscaler::probeHardwareCapabilities() {
    m_sdkFsr3Supported = FfxSdkRuntime::instance().isUpscalerVersionSupported(m_physDevice, m_device, 3u);
    m_sdkFsr4Supported = FfxSdkRuntime::instance().isUpscalerVersionSupported(m_physDevice, m_device, 4u);
    m_hwMlSupported = FfxSdkRuntime::supportsHardwareMl(m_physDevice);
}

void FsrUpscaler::resolveActiveVersion() {
    FsrVersion prevActive = m_activeVersion;
    if (m_targetVersion == FsrVersion::Fsr3) {
        m_activeVersion = FsrVersion::Fsr3;
    } else if (m_targetVersion == FsrVersion::Fsr4) {
        m_activeVersion = FsrVersion::Fsr4;
    } else {
        m_activeVersion = m_sdkFsr4Supported ? FsrVersion::Fsr4 : FsrVersion::Fsr3;
    }
    if (prevActive != m_activeVersion) {
        m_historyValid = false;
    }
}

void FsrUpscaler::setTargetVersion(FsrVersion version) {
    if (m_targetVersion == version) {
        return;
    }
    m_targetVersion = version;
    FsrVersion prevActive = m_activeVersion;
    resolveActiveVersion();
    if (prevActive != m_activeVersion || m_ffxContext == nullptr) {
        initFfxSdkContext();
        Logger::info("FsrUpscaler [{}] switched active version to: {}", m_instanceName, getActiveVersionName());
    }
}

const char* FsrUpscaler::getActiveVersionName() const {
    if (m_ffxContext != nullptr && !m_activeVersionLabel.empty()) {
        return m_activeVersionLabel.c_str();
    }
    if (m_ffxContext != nullptr) {
        if (m_activeVersion == FsrVersion::Fsr4) {
            return "AMD FSR 4.1.2 (SDK ML Super-Resolution)";
        }
        return "AMD FSR 3.1.6 (SDK Super-Resolution)";
    }
    if (m_activeVersion == FsrVersion::Fsr4) {
        return "Stub (No Native Vulkan FSR 4 Provider)";
    }
    return "Disabled (Unsupported)";
}

void FsrUpscaler::initFfxSdkContext() {
    destroyFfxSdkContext();

    // Baseline VRAM of Pathways-side output + SDK input prep targets + ping-pong linear pre-integration history
    const uint64_t outBytes = static_cast<uint64_t>(m_displayWidth) * static_cast<uint64_t>(m_displayHeight) * 8ull;
    const uint64_t prepBytes = static_cast<uint64_t>(m_renderWidth) * static_cast<uint64_t>(m_renderHeight) * (8ull + 4ull + 4ull + 1ull + 32ull);
    m_vramUsageBytes = outBytes + prepBytes;

#if defined(PATHWAYS_HAS_FFX_SDK)
    if (!FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::Upscaler)) {
        return;
    }
    if (m_activeVersion == FsrVersion::Fsr4 && !m_sdkFsr4Supported) {
        Logger::error("FsrUpscaler [{}]: FSR 4 ML Upscaler has no native Vulkan provider on this runtime; context creation skipped.",
                      m_instanceName);
        return;
    }
    if (m_activeVersion == FsrVersion::Fsr3 && !m_sdkFsr3Supported) {
        Logger::error("FsrUpscaler [{}]: FSR 3.1 Upscaler is not supported on this device/OS; context creation aborted.",
                      m_instanceName);
        return;
    }

    const uint32_t desiredMajor = (m_activeVersion == FsrVersion::Fsr4) ? 4u : 3u;
    auto queriedVersions = FfxSdkRuntime::instance().queryEffectVersions(
        FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE, m_physDevice, m_device);

    uint64_t selectedVersionId = 0;
    std::string selectedVersionName;
    for (const auto& v : queriedVersions) {
        if (FfxSdkRuntime::parseMajorVersion(v) == desiredMajor) {
            selectedVersionId = v.versionId;
            selectedVersionName = v.versionName;
            break;
        }
    }
    if (selectedVersionId == 0) {
        return;
    }

    auto backendDesc = FfxSdkRuntime::makeBackendVkDesc(m_device, m_physDevice);

    ffx::CreateContextDescOverrideVersion versionOpt{};
    versionOpt.versionId = selectedVersionId;

    ffx::QueryDescUpscaleGetResourceRequirements reqQuery{};
    if (ffx::Query(reqQuery, versionOpt, backendDesc) == ffx::ReturnCode::Ok) {
        m_requiredFfxResources = reqQuery.required_resources;
    }

    ffx::CreateContextDescUpscale createUpscale{};
    createUpscale.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE |
                          FFX_UPSCALE_ENABLE_DEPTH_INVERTED |
                          FFX_UPSCALE_ENABLE_DEPTH_INFINITE |
                          FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    createUpscale.maxRenderSize = { m_renderWidth, m_renderHeight };
    createUpscale.maxUpscaleSize = { m_displayWidth, m_displayHeight };
    createUpscale.fpMessage = nullptr;

    ffx::CreateContextDescUpscaleVersion headerVersion{};
    headerVersion.version = FFX_UPSCALER_VERSION;

    FfxApiEffectMemoryUsage gpuMem{};
    ffx::QueryDescUpscaleGetGPUMemoryUsageV2 memQuery{};
    memQuery.device = &backendDesc.deviceContext;
    memQuery.maxRenderSize = { m_renderWidth, m_renderHeight };
    memQuery.maxUpscaleSize = { m_displayWidth, m_displayHeight };
    memQuery.flags = createUpscale.flags;
    memQuery.gpuMemoryUsageUpscaler = &gpuMem;
    if (ffx::Query(memQuery, versionOpt) == ffx::ReturnCode::Ok && gpuMem.totalUsageInBytes > 0) {
        m_vramUsageBytes += gpuMem.totalUsageInBytes;
    }

    ffxContext ctx = nullptr;
    ffx::ReturnCode createRet = ffx::CreateContext(ctx, nullptr, createUpscale, backendDesc, headerVersion, versionOpt);
    if (createRet != ffx::ReturnCode::Ok || ctx == nullptr) {
        Logger::error("FsrUpscaler [{}]: ffx::CreateContext for {} returned {}; upscaler context could not be created.",
                      m_instanceName, selectedVersionName, static_cast<uint32_t>(createRet));
        return;
    }
    m_ffxContext = ctx;
    m_providerVersionId = selectedVersionId;
    m_providerVersionName = selectedVersionName;

    ffxQueryGetProviderVersion providerVerQuery{};
    providerVerQuery.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    providerVerQuery.header.pNext = nullptr;
    if (ffxQuery(&m_ffxContext, &providerVerQuery.header) == FFX_API_RETURN_OK && providerVerQuery.versionName) {
        m_providerVersionId = providerVerQuery.versionId;
        m_providerVersionName = providerVerQuery.versionName;
    }

    if (m_activeVersion == FsrVersion::Fsr4) {
        m_activeVersionLabel = "AMD FSR " + (m_providerVersionName.empty() ? std::string("4.1.2") : m_providerVersionName) + " (SDK ML Super-Resolution)";
    } else {
        m_activeVersionLabel = "AMD FSR " + (m_providerVersionName.empty() ? std::string("3.1.6") : m_providerVersionName) + " (SDK Super-Resolution)";
    }
#endif
}

void FsrUpscaler::destroyFfxSdkContext() {
#if defined(PATHWAYS_HAS_FFX_SDK)
    if (m_ffxContext != nullptr) {
        ffx::DestroyContext(m_ffxContext);
        m_ffxContext = nullptr;
    }
#else
    m_ffxContext = nullptr;
#endif
    m_providerVersionId = 0;
    m_providerVersionName.clear();
    m_activeVersionLabel.clear();
}

void FsrUpscaler::initImages() {
    m_format = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                              VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    m_sharpenedImage = std::make_unique<Image>(
        m_device, m_allocator,
        m_displayWidth, m_displayHeight,
        m_format,
        usage
    );

    m_sdkColorInput = std::make_unique<Image>(
        m_device, m_allocator,
        m_renderWidth, m_renderHeight,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        usage
    );

    m_sdkDepthInput = std::make_unique<Image>(
        m_device, m_allocator,
        m_renderWidth, m_renderHeight,
        VK_FORMAT_R32_SFLOAT,
        usage
    );

    m_sdkMotionVectorsInput = std::make_unique<Image>(
        m_device, m_allocator,
        m_renderWidth, m_renderHeight,
        VK_FORMAT_R16G16_SFLOAT,
        usage
    );

    m_sdkReactiveInput = std::make_unique<Image>(
        m_device, m_allocator,
        m_renderWidth, m_renderHeight,
        VK_FORMAT_R8_UNORM,
        usage
    );

    m_sdkTransparencyInput = std::make_unique<Image>(
        m_device, m_allocator,
        m_renderWidth, m_renderHeight,
        VK_FORMAT_R8_UNORM,
        usage
    );

    if (!m_dummyMlPrimaryGuide) {
        m_dummyMlPrimaryGuide = std::make_unique<Image>(
            m_device, m_allocator,
            1u, 1u,
            VK_FORMAT_R32G32B32A32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
    if (!m_dummyMlSpecVmv) {
        m_dummyMlSpecVmv = std::make_unique<Image>(
            m_device, m_allocator,
            1u, 1u,
            VK_FORMAT_R32G32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }

    for (int i = 0; i < 2; ++i) {
        m_linearColorHistory[i] = std::make_unique<Image>(
            m_device, m_allocator,
            m_renderWidth, m_renderHeight,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            usage
        );
        m_linearGuideHistory[i] = std::make_unique<Image>(
            m_device, m_allocator,
            m_renderWidth, m_renderHeight,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            usage
        );
        m_lastBoundInputViews[i] = VK_NULL_HANDLE;
        m_lastBoundRawViews[i] = VK_NULL_HANDLE;
        m_lastBoundMvViews[i] = VK_NULL_HANDLE;
        m_lastBoundDepthViews[i] = VK_NULL_HANDLE;
        m_lastBoundMlPrimaryViews[i] = VK_NULL_HANDLE;
        m_lastBoundMlSpecVmvViews[i] = VK_NULL_HANDLE;
    }

    m_historyValid = false;
    m_historyImagesInitialized = false;
    m_historyParity = 0;
}

void FsrUpscaler::createDescriptorSetLayouts() {
    VkDescriptorSetLayoutBinding bindings[15]{};
    for (uint32_t b = 0; b < 15; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[b].descriptorCount = 1;
        bindings[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layoutInfo.bindingCount = 15;
    layoutInfo.pBindings = bindings;

    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_sdkPrepDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("FsrUpscaler: Failed to create SDK prep descriptor set layout!");
    }
}

void FsrUpscaler::allocateDescriptorSets() {
    VkDescriptorPoolSize poolSizes[1]{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    poolSizes[0].descriptorCount = 36;

    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 2;
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = poolSizes;

    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("FsrUpscaler: Failed to create descriptor pool!");
    }

    VkDescriptorSetLayout layouts[2] = { m_sdkPrepDescLayout, m_sdkPrepDescLayout };
    VkDescriptorSetAllocateInfo sdkPrepAlloc{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    sdkPrepAlloc.descriptorPool = m_descPool;
    sdkPrepAlloc.descriptorSetCount = 2;
    sdkPrepAlloc.pSetLayouts = layouts;
    if (vkAllocateDescriptorSets(m_device, &sdkPrepAlloc, m_sdkPrepDescSets) != VK_SUCCESS) {
        throw std::runtime_error("FsrUpscaler: Failed to allocate SDK prep descriptor sets!");
    }
}

void FsrUpscaler::updateDescriptorSets(uint32_t slot, VkImageView inputColorView, VkImageView rawColorView, VkImageView motionVectorsView, VkImageView depthView,
                                       VkImageView mlPrimaryGuideView, VkImageView mlSpecVmvView) {
    slot &= 1u;
    const uint32_t currIdx = slot;
    const uint32_t prevIdx = slot ^ 1u;
    if (inputColorView == VK_NULL_HANDLE || !m_sharpenedImage ||
        !m_sdkColorInput || !m_sdkDepthInput || !m_sdkMotionVectorsInput || !m_sdkReactiveInput || !m_sdkTransparencyInput ||
        !m_dummyMlPrimaryGuide || !m_dummyMlSpecVmv ||
        !m_linearColorHistory[0] || !m_linearColorHistory[1] ||
        !m_linearGuideHistory[0] || !m_linearGuideHistory[1]) {
        return;
    }

    VkImageView rawView = (rawColorView != VK_NULL_HANDLE) ? rawColorView : inputColorView;
    VkImageView mvView = (motionVectorsView != VK_NULL_HANDLE) ? motionVectorsView : inputColorView;
    VkImageView dView = (depthView != VK_NULL_HANDLE) ? depthView : inputColorView;
    VkImageView pgView = (mlPrimaryGuideView != VK_NULL_HANDLE) ? mlPrimaryGuideView : m_dummyMlPrimaryGuide->getImageView();
    VkImageView vmvView = (mlSpecVmvView != VK_NULL_HANDLE) ? mlSpecVmvView : m_dummyMlSpecVmv->getImageView();

    VkDescriptorImageInfo inInfo{ VK_NULL_HANDLE, inputColorView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mvInfo{ VK_NULL_HANDLE, mvView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo dInfo{ VK_NULL_HANDLE, dView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo sdkColorInfo{ VK_NULL_HANDLE, m_sdkColorInput->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo sdkDepthInfo{ VK_NULL_HANDLE, m_sdkDepthInput->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo sdkMvInfo{ VK_NULL_HANDLE, m_sdkMotionVectorsInput->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo rawInfo{ VK_NULL_HANDLE, rawView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo prevColInfo{ VK_NULL_HANDLE, m_linearColorHistory[prevIdx]->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo prevGuideInfo{ VK_NULL_HANDLE, m_linearGuideHistory[prevIdx]->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo currColInfo{ VK_NULL_HANDLE, m_linearColorHistory[currIdx]->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo currGuideInfo{ VK_NULL_HANDLE, m_linearGuideHistory[currIdx]->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo sdkReactInfo{ VK_NULL_HANDLE, m_sdkReactiveInput->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo sdkTranspInfo{ VK_NULL_HANDLE, m_sdkTransparencyInput->getImageView(), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo pgInfo{ VK_NULL_HANDLE, pgView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo vmvInfo{ VK_NULL_HANDLE, vmvView, VK_IMAGE_LAYOUT_GENERAL };

    VkWriteDescriptorSet writes[15]{};
    writes[0] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &inInfo, nullptr, nullptr };
    writes[1] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mvInfo, nullptr, nullptr };
    writes[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dInfo, nullptr, nullptr };
    writes[3] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sdkColorInfo, nullptr, nullptr };
    writes[4] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sdkDepthInfo, nullptr, nullptr };
    writes[5] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sdkMvInfo, nullptr, nullptr };
    writes[6] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &rawInfo, nullptr, nullptr };
    writes[7] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &prevColInfo, nullptr, nullptr };
    writes[8] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &prevGuideInfo, nullptr, nullptr };
    writes[9] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 9, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &currColInfo, nullptr, nullptr };
    writes[10] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &currGuideInfo, nullptr, nullptr };
    writes[11] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sdkReactInfo, nullptr, nullptr };
    writes[12] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &sdkTranspInfo, nullptr, nullptr };
    writes[13] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 13, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &pgInfo, nullptr, nullptr };
    writes[14] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_sdkPrepDescSets[slot], 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &vmvInfo, nullptr, nullptr };

    vkUpdateDescriptorSets(m_device, 15, writes, 0, nullptr);
    m_lastBoundInputViews[slot] = inputColorView;
    m_lastBoundRawViews[slot] = rawView;
    m_lastBoundMvViews[slot] = mvView;
    m_lastBoundDepthViews[slot] = dView;
    m_lastBoundMlPrimaryViews[slot] = pgView;
    m_lastBoundMlSpecVmvViews[slot] = vmvView;
}

VkShaderModule FsrUpscaler::createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        throw std::runtime_error("FsrUpscaler: Failed to create shader module!");
    }
    return shaderModule;
}

void FsrUpscaler::createPipelines(const std::vector<char>& sdkPrepSpv) {
    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(FfxSdkPrepPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &m_sdkPrepDescLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pcRange;

    if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &m_sdkPrepPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("FsrUpscaler: Failed to create SDK prep pipeline layout!");
    }

    VkShaderModule shaderModule = createShaderModule(sdkPrepSpv);
    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.layout = m_sdkPrepPipelineLayout;
    pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = shaderModule;
    pipeInfo.stage.pName = "main";

    if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &pipeInfo, nullptr, &m_sdkPrepPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, shaderModule, nullptr);
        throw std::runtime_error("FsrUpscaler: Failed to create SDK prep compute pipeline!");
    }
    vkDestroyShaderModule(m_device, shaderModule, nullptr);
}

void FsrUpscaler::resize(uint32_t renderW, uint32_t renderH, uint32_t displayW, uint32_t displayH) {
    if (m_renderWidth == renderW && m_renderHeight == renderH &&
        m_displayWidth == displayW && m_displayHeight == displayH &&
        m_sharpenedImage != nullptr && m_ffxContext != nullptr) {
        return;
    }

    m_renderWidth = renderW;
    m_renderHeight = renderH;
    m_displayWidth = displayW;
    m_displayHeight = displayH;

    initImages();
    initFfxSdkContext();
    Logger::info("FsrUpscaler resized: Render {}x{}, Display {}x{} ({})",
                 m_renderWidth, m_renderHeight, m_displayWidth, m_displayHeight, getActiveVersionName());
}

void FsrUpscaler::recordUpscale(const UpscalerDispatchDesc& desc) {
    if (!m_sdkPrepPipeline || !m_sharpenedImage) {
        return;
    }

    VkImageView effRawView = (desc.rawColorIn != VK_NULL_HANDLE) ? desc.rawColorIn : desc.colorIn;
    VkImageView effMvView = (desc.motionVectorsIn != VK_NULL_HANDLE) ? desc.motionVectorsIn : desc.colorIn;
    VkImageView effDepthView = (desc.depthIn != VK_NULL_HANDLE) ? desc.depthIn : desc.colorIn;

    const VkImageView effMlPgView = (desc.mlPrimaryGuideIn != VK_NULL_HANDLE)
        ? desc.mlPrimaryGuideIn
        : (m_dummyMlPrimaryGuide ? m_dummyMlPrimaryGuide->getImageView() : VK_NULL_HANDLE);
    const VkImageView effMlVmvView = (desc.mlSpecVmvIn != VK_NULL_HANDLE)
        ? desc.mlSpecVmvIn
        : (m_dummyMlSpecVmv ? m_dummyMlSpecVmv->getImageView() : VK_NULL_HANDLE);

    const uint32_t prepSlot = m_historyParity & 1u;
    m_historyParity ^= 1u;
    if (desc.colorIn != m_lastBoundInputViews[prepSlot] ||
        effRawView != m_lastBoundRawViews[prepSlot] ||
        effMvView != m_lastBoundMvViews[prepSlot] ||
        effDepthView != m_lastBoundDepthViews[prepSlot] ||
        effMlPgView != m_lastBoundMlPrimaryViews[prepSlot] ||
        effMlVmvView != m_lastBoundMlSpecVmvViews[prepSlot]) {
        updateDescriptorSets(prepSlot, desc.colorIn, effRawView, desc.motionVectorsIn, desc.depthIn, desc.mlPrimaryGuideIn, desc.mlSpecVmvIn);
    }

    if (m_sharpenedImage->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
        m_sharpenedImage->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
    }

#if defined(PATHWAYS_HAS_FFX_SDK)
    if (m_ffxContext != nullptr && m_sdkColorInput && m_sdkDepthInput && m_sdkMotionVectorsInput && m_sdkReactiveInput && m_sdkTransparencyInput && m_sdkPrepDescSets[prepSlot] != VK_NULL_HANDLE) {
        if (m_dummyMlPrimaryGuide && m_dummyMlPrimaryGuide->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            m_dummyMlPrimaryGuide->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
        if (m_dummyMlSpecVmv && m_dummyMlSpecVmv->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            m_dummyMlSpecVmv->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
            );
        }
        if (m_sdkColorInput->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            m_sdkColorInput->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }
        if (m_sdkDepthInput->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            m_sdkDepthInput->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }
        if (m_sdkMotionVectorsInput->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            m_sdkMotionVectorsInput->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }
        if (m_sdkReactiveInput->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            const bool firstReact = (m_sdkReactiveInput->getLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
            m_sdkReactiveInput->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                firstReact ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                firstReact ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }
        if (m_sdkTransparencyInput->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
            const bool firstTransp = (m_sdkTransparencyInput->getLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
            m_sdkTransparencyInput->transitionLayout(
                desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                firstTransp ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                firstTransp ? VK_ACCESS_2_NONE : VK_ACCESS_2_SHADER_READ_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
            );
        }

        if (!m_historyImagesInitialized) {
            for (int i = 0; i < 2; ++i) {
                if (m_linearColorHistory[i] && m_linearColorHistory[i]->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
                    m_linearColorHistory[i]->transitionLayout(
                        desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                    );
                }
                if (m_linearGuideHistory[i] && m_linearGuideHistory[i]->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
                    m_linearGuideHistory[i]->transitionLayout(
                        desc.cmd, VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
                    );
                }
            }
        } else {
            const uint32_t prevSlot = prepSlot ^ 1u;
            VkImageMemoryBarrier2 histBarriers[2]{};
            for (int b = 0; b < 2; ++b) {
                histBarriers[b].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                histBarriers[b].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                histBarriers[b].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                histBarriers[b].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                histBarriers[b].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                histBarriers[b].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                histBarriers[b].newLayout = VK_IMAGE_LAYOUT_GENERAL;
                histBarriers[b].image = (b == 0) ? m_linearColorHistory[prevSlot]->getImage() : m_linearGuideHistory[prevSlot]->getImage();
                histBarriers[b].subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            }
            VkDependencyInfo histDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            histDep.imageMemoryBarrierCount = 2;
            histDep.pImageMemoryBarriers = histBarriers;
            vkCmdPipelineBarrier2(desc.cmd, &histDep);
        }

        const uint32_t qSlot = desc.frameSlot % MAX_QUERY_SLOTS;
        const uint32_t qBase = qSlot * QUERIES_PER_SLOT;
        uint32_t qMask = 0u;
        if (m_queryPool != VK_NULL_HANDLE) {
            collectQueryResultsForSlot(qSlot, false);
            vkCmdResetQueryPool(desc.cmd, m_queryPool, qBase, QUERIES_PER_SLOT);
        }

        {
            ScopedGpuDebugLabel lblPrep(desc.cmd, "FSR::Prep", 0.90f, 0.35f, 0.55f);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(desc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 0u);
            }
            vkCmdBindPipeline(desc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_sdkPrepPipeline);
            vkCmdBindDescriptorSets(desc.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_sdkPrepPipelineLayout, 0, 1, &m_sdkPrepDescSets[prepSlot], 0, nullptr);

            const bool effectiveReset = desc.resetHistory || !m_historyValid || !m_historyImagesInitialized;
            FfxSdkPrepPushConstants prepPC{};
            prepPC.renderWidth = m_renderWidth;
            prepPC.renderHeight = m_renderHeight;
            prepPC.sampleScale = desc.inputIsNormalized ? 1.0f : (1.0f / static_cast<float>(std::max(1u, desc.totalSamples)));
            prepPC.rawSampleScale = (desc.rawColorIn != VK_NULL_HANDLE) ? desc.rawSampleScale : prepPC.sampleScale;
            prepPC.nearZ = std::max(desc.cameraNear, 0.001f);
            prepPC.jitterDeltaX = effectiveReset ? 0.0f : (desc.jitterX - desc.prevJitterX);
            prepPC.jitterDeltaY = effectiveReset ? 0.0f : (desc.jitterY - desc.prevJitterY);
            prepPC.totalSamples = std::max(1u, desc.totalSamples);
            const bool isUpscaling = (m_renderWidth < m_displayWidth || m_renderHeight < m_displayHeight);
            const bool hasCompactMl = (desc.mlPrimaryGuideIn != VK_NULL_HANDLE);
            prepPC.flags = (effectiveReset ? 1u : 0u)
                         | (desc.cameraMoved ? 2u : 0u)
                         | (desc.inputIsDenoised ? 4u : 0u)
                         | ((desc.rawColorIn != VK_NULL_HANDLE) ? 8u : 0u)
                         | (isUpscaling ? 16u : 0u)
                         | (hasCompactMl ? 32u : 0u);
            prepPC.currToPrevQuatX = desc.currToPrevViewQuat.x;
            prepPC.currToPrevQuatY = desc.currToPrevViewQuat.y;
            prepPC.currToPrevQuatZ = desc.currToPrevViewQuat.z;
            prepPC.currToPrevQuatW = desc.currToPrevViewQuat.w;

            vkCmdPushConstants(desc.cmd, m_sdkPrepPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(prepPC), &prepPC);
            uint32_t renderGroupsX = (m_renderWidth + 15) / 16;
            uint32_t renderGroupsY = (m_renderHeight + 15) / 16;
            vkCmdDispatch(desc.cmd, renderGroupsX, renderGroupsY, 1);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(desc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
                qMask |= 1u;
            }
            m_historyImagesInitialized = true;
        }

        m_sdkColorInput->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT
        );
        m_sdkDepthInput->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT
        );
        m_sdkMotionVectorsInput->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT
        );
        m_sdkReactiveInput->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT
        );
        m_sdkTransparencyInput->transitionLayout(
            desc.cmd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT
        );

        ffx::DispatchDescUpscale dispatchUpscale{};
        dispatchUpscale.commandList = reinterpret_cast<void*>(desc.cmd);
        dispatchUpscale.color = FfxSdkRuntime::toFfxResource(m_sdkColorInput.get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatchUpscale.depth = FfxSdkRuntime::toFfxResource(m_sdkDepthInput.get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatchUpscale.motionVectors = FfxSdkRuntime::toFfxResource(m_sdkMotionVectorsInput.get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatchUpscale.exposure = FfxApiResource{};
        dispatchUpscale.reactive = FfxSdkRuntime::toFfxResource(m_sdkReactiveInput.get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatchUpscale.transparencyAndComposition = FfxSdkRuntime::toFfxResource(m_sdkTransparencyInput.get(), FFX_API_RESOURCE_STATE_COMPUTE_READ);
        dispatchUpscale.output = FfxSdkRuntime::toFfxResource(m_sharpenedImage.get(), FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
        dispatchUpscale.jitterOffset = { -desc.jitterX, -desc.jitterY };
        dispatchUpscale.motionVectorScale = { -static_cast<float>(m_renderWidth), -static_cast<float>(m_renderHeight) };
        dispatchUpscale.renderSize = { m_renderWidth, m_renderHeight };
        dispatchUpscale.upscaleSize = { m_displayWidth, m_displayHeight };
        dispatchUpscale.enableSharpening = desc.enableSharpening;
        dispatchUpscale.sharpness = desc.enableSharpening ? desc.sharpness : 0.0f;
        dispatchUpscale.frameTimeDelta = std::max(desc.frameTimeDeltaMs, 1.0f);
        dispatchUpscale.preExposure = std::clamp(desc.preExposure, 0.1f, 4.0f);
        dispatchUpscale.reset = desc.resetHistory || !m_historyValid;
        dispatchUpscale.cameraNear = std::max(desc.cameraNear, 0.001f);
        dispatchUpscale.cameraFar = FLT_MAX;
        dispatchUpscale.cameraFovAngleVertical = (desc.cameraFovY > 0.01f) ? desc.cameraFovY : 0.785398f;
        dispatchUpscale.viewSpaceToMetersFactor = 1.0f;
        dispatchUpscale.flags = 0;

        ffx::ReturnCode ffxRet = ffx::ReturnCode::Ok;
        {
            ScopedGpuDebugLabel lblUpscale(desc.cmd, "FSR::Upscale", 0.95f, 0.25f, 0.45f);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(desc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2u);
            }
            ffxRet = ffx::Dispatch(m_ffxContext, dispatchUpscale);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(desc.cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3u);
                qMask |= 2u;
                m_querySlotMask[qSlot] = qMask;
            }
        }
        if (ffxRet == ffx::ReturnCode::Ok) {
            m_historyValid = true;

            VkImageMemoryBarrier2 sdkPostBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            sdkPostBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            sdkPostBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            sdkPostBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            sdkPostBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            sdkPostBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            sdkPostBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            sdkPostBarrier.image = m_sharpenedImage->getImage();
            sdkPostBarrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

            VkDependencyInfo sdkPostDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            sdkPostDep.imageMemoryBarrierCount = 1;
            sdkPostDep.pImageMemoryBarriers = &sdkPostBarrier;
            vkCmdPipelineBarrier2(desc.cmd, &sdkPostDep);
            return;
        }
        Logger::error("FsrUpscaler [{}]: ffx::Dispatch failed.", m_instanceName);
        return;
    }
#endif
    Logger::error("FsrUpscaler [{}]: FidelityFX SDK Upscaler context is not active; refusing silent fallback.", m_instanceName);
}

} // namespace pathways
