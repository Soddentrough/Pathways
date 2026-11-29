#include "rt/ReblurDenoiserPipeline.hpp"
#include "rt/PostProcessPipeline.hpp"
#include "core/Logger.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pathways {

namespace {

VkDescriptorSetLayoutBinding makeBinding(uint32_t binding, VkDescriptorType type) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = type;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return b;
}

bool isUintFormat(VkFormat fmt) {
    return fmt == VK_FORMAT_R32_UINT ||
           fmt == VK_FORMAT_R32G32_UINT ||
           fmt == VK_FORMAT_R32G32B32A32_UINT;
}

} // namespace

ReblurDenoiserPipeline::ReblurDenoiserPipeline(
    VkDevice device,
    VkPhysicalDevice physDevice,
    VmaAllocator allocator,
    VkQueue queue,
    ShaderLoader shaderLoader,
    bool forceWave32,
    VkPipelineCache pipelineCache
)
    : m_device(device)
    , m_physDevice(physDevice)
    , m_allocator(allocator)
    , m_queue(queue)
    , m_shaderLoader(std::move(shaderLoader))
    , m_forceWave32(forceWave32)
    , m_pipelineCache(pipelineCache)
{
    createSampler();
    createDescriptorSetLayouts();
    initPipelines();

    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        m_cameraUbos[i] = std::make_unique<Buffer>(
            m_allocator,
            sizeof(CameraUboData),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
    }

    // 256-byte dummy SSBO so binding 8 (BandPackOut) of reblur_atrous_resolve.comp is always valid (0 VVL)
    m_dummyBandPackBuffer = std::make_unique<Buffer>(
        m_allocator,
        256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_physDevice, &props);
    m_timestampPeriodNs = props.limits.timestampPeriod;
    if (m_timestampPeriodNs > 0.0f) {
        VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpInfo.queryCount = MAX_FRAMES_IN_FLIGHT * QUERIES_PER_SLOT;
        if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
            Logger::warn("ReblurDenoiserPipeline: failed to create timestamp query pool");
            m_queryPool = VK_NULL_HANDLE;
        }
    }

    Logger::info("ReblurDenoiserPipeline (ReBLUR v2 compact 3-dispatch zero-smear denoiser) initialized.");
}

ReblurDenoiserPipeline::~ReblurDenoiserPipeline() {
    if (m_device == VK_NULL_HANDLE) {
        return;
    }

    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }

    auto destroyPipe = [this](VkPipeline& pipe, VkPipelineLayout& layout, VkDescriptorSetLayout& desc) {
        if (pipe != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, pipe, nullptr);
            pipe = VK_NULL_HANDLE;
        }
        if (layout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_device, layout, nullptr);
            layout = VK_NULL_HANDLE;
        }
        if (desc != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(m_device, desc, nullptr);
            desc = VK_NULL_HANDLE;
        }
    };

    destroyPipe(m_temporalPipeline,      m_temporalPipelineLayout,      m_temporalDescLayout);
    destroyPipe(m_historyFixPipeline,    m_historyFixPipelineLayout,    m_historyFixDescLayout);
    destroyPipe(m_atrousResolvePipeline, m_atrousResolvePipelineLayout, m_atrousResolveDescLayout);

    if (m_descPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
        m_descPool = VK_NULL_HANDLE;
    }
    if (m_linearSampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_device, m_linearSampler, nullptr);
        m_linearSampler = VK_NULL_HANDLE;
    }
}

void ReblurDenoiserPipeline::createSampler() {
    VkSamplerCreateInfo info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    info.magFilter = VK_FILTER_LINEAR;
    info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    info.anisotropyEnable = VK_FALSE;
    info.maxAnisotropy = 1.0f;
    info.compareEnable = VK_FALSE;
    info.minLod = 0.0f;
    info.maxLod = 0.0f;
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    info.unnormalizedCoordinates = VK_FALSE;
    if (vkCreateSampler(m_device, &info, nullptr, &m_linearSampler) != VK_SUCCESS) {
        throw std::runtime_error("ReblurDenoiserPipeline: failed to create linear sampler");
    }
}

void ReblurDenoiserPipeline::createDescriptorSetLayouts() {
    auto createLayout = [this](const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                               VkDescriptorSetLayout& outLayout, const char* name) {
        VkDescriptorSetLayoutCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
        info.bindingCount = static_cast<uint32_t>(bindings.size());
        info.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(m_device, &info, nullptr, &outLayout) != VK_SUCCESS) {
            throw std::runtime_error(std::string("ReblurDenoiserPipeline: failed to create layout ") + name);
        }
    };

    // Dispatch 1 (reblur_temporal.comp):
    //   0 UBO + 1..6 STORAGE_IMAGE + 7..9 COMBINED_IMAGE_SAMPLER + 10..15 STORAGE_IMAGE
    {
        std::vector<VkDescriptorSetLayoutBinding> b;
        b.reserve(16);
        b.push_back(makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
        for (uint32_t i = 1; i <= 6; ++i)   b.push_back(makeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        for (uint32_t i = 7; i <= 9; ++i)   b.push_back(makeBinding(i, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER));
        for (uint32_t i = 10; i <= 15; ++i) b.push_back(makeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        createLayout(b, m_temporalDescLayout, "reblur_temporal");
    }

    // Dispatch 2 (reblur_history_fix.comp): 0 UBO + 1..7 STORAGE_IMAGE
    {
        std::vector<VkDescriptorSetLayoutBinding> b;
        b.reserve(8);
        b.push_back(makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
        for (uint32_t i = 1; i <= 7; ++i) b.push_back(makeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        createLayout(b, m_historyFixDescLayout, "reblur_history_fix");
    }

    // Dispatch 3 (reblur_atrous_resolve.comp): 0 UBO + 1..7 STORAGE_IMAGE + 8 STORAGE_BUFFER (BandPackOut)
    {
        std::vector<VkDescriptorSetLayoutBinding> b;
        b.reserve(9);
        b.push_back(makeBinding(0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER));
        for (uint32_t i = 1; i <= 7; ++i) b.push_back(makeBinding(i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE));
        b.push_back(makeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER));
        createLayout(b, m_atrousResolveDescLayout, "reblur_atrous_resolve");
    }

    std::array<VkDescriptorPoolSize, 4> poolSizes = {
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 32 },
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256 },
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32 },
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32 },
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    poolInfo.maxSets = 32;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("ReblurDenoiserPipeline: failed to create descriptor pool");
    }

    allocateDescriptorSets();
}

void ReblurDenoiserPipeline::allocateDescriptorSets() {
    auto allocOne = [this](VkDescriptorSetLayout layout, VkDescriptorSet& outSet, const char* name) {
        VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocInfo.descriptorPool = m_descPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &layout;
        if (vkAllocateDescriptorSets(m_device, &allocInfo, &outSet) != VK_SUCCESS) {
            throw std::runtime_error(std::string("ReblurDenoiserPipeline: failed to allocate descriptor set ") + name);
        }
    };

    for (uint32_t v = 0; v < NUM_DESC_VARIANTS; ++v) {
        allocOne(m_temporalDescLayout,   m_temporalDescSets[v],   "temporal");
        allocOne(m_historyFixDescLayout, m_historyFixDescSets[v], "history_fix");
        for (uint32_t p = 0; p < 2u; ++p) {
            allocOne(m_atrousResolveDescLayout, m_atrousResolveDescSets[v][p], "atrous_resolve");
        }
    }
}

void ReblurDenoiserPipeline::initPipelines() {
    auto createCompute = [this](
        const std::string& spvName,
        VkDescriptorSetLayout descLayout,
        uint32_t pushSize,
        VkPipelineLayout& outLayout,
        VkPipeline& outPipeline
    ) {
        auto code = m_shaderLoader(spvName);

        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcRange.offset = 0;
        pcRange.size = pushSize;

        VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descLayout;
        layoutInfo.pushConstantRangeCount = pushSize > 0 ? 1u : 0u;
        layoutInfo.pPushConstantRanges = pushSize > 0 ? &pcRange : nullptr;
        if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &outLayout) != VK_SUCCESS) {
            throw std::runtime_error("ReblurDenoiserPipeline: failed to create pipeline layout for " + spvName);
        }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
        };
        subgroupInfo.requiredSubgroupSize = 32;

        VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        smInfo.pNext = m_forceWave32 ? &subgroupInfo : nullptr;
        smInfo.codeSize = code.size();
        smInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkComputePipelineCreateInfo compInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        compInfo.layout = outLayout;
        compInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        compInfo.stage.pNext = &smInfo;
        compInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compInfo.stage.module = VK_NULL_HANDLE;
        compInfo.stage.pName = "main";

        if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &compInfo, nullptr, &outPipeline) != VK_SUCCESS) {
            throw std::runtime_error("ReblurDenoiserPipeline: failed to create compute pipeline for " + spvName);
        }
    };

    createCompute("reblur_temporal.comp.spv",       m_temporalDescLayout,      sizeof(TemporalPushConstants),
                  m_temporalPipelineLayout,         m_temporalPipeline);
    createCompute("reblur_history_fix.comp.spv",    m_historyFixDescLayout,    sizeof(HistoryFixPushConstants),
                  m_historyFixPipelineLayout,       m_historyFixPipeline);
    createCompute("reblur_atrous_resolve.comp.spv", m_atrousResolveDescLayout, sizeof(AtrousPushConstants),
                  m_atrousResolvePipelineLayout,    m_atrousResolvePipeline);
}

void ReblurDenoiserPipeline::resize(
    uint32_t width,
    uint32_t height,
    AccumFormat accumFormat,
    VkCommandBuffer cmd,
    uint32_t outputFullHeight
) {
    (void)cmd;
    if (width == 0 || height == 0) {
        return;
    }
    const uint32_t targetOutFullH = (outputFullHeight > 0u) ? std::max(outputFullHeight, height) : height;
    if (m_width == width && m_height == height && m_outputFullHeight == targetOutFullH &&
        m_accumFormat == accumFormat && m_denoisedImage) {
        return;
    }

    // Preserve full-frame m_denoisedImage across dynamic topFraction band resizes when width/outputFullHeight/format match
    const bool preserveDenoisedImage =
        (m_denoisedImage != nullptr) &&
        (m_width == width) &&
        (m_outputFullHeight == targetOutFullH) &&
        (m_accumFormat == accumFormat);

    m_width = width;
    m_height = height;
    m_outputFullHeight = targetOutFullH;
    m_accumFormat = accumFormat;
    m_historyValid = false;
    m_needsInitialClear = true;
    m_historyParity = 0;
    invalidateDescriptors();

    constexpr VkImageUsageFlags kSampledStorageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    constexpr VkImageUsageFlags kStorageOnlyUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    auto allocSampledImg = [&](uint32_t w, uint32_t h, VkFormat fmt) {
        return std::make_unique<Image>(m_device, m_allocator, w, h, fmt, kSampledStorageUsage);
    };
    auto allocStorageImg = [&](uint32_t w, uint32_t h, VkFormat fmt) {
        return std::make_unique<Image>(m_device, m_allocator, w, h, fmt, kStorageOnlyUsage);
    };

    for (uint32_t i = 0; i < 2; ++i) {
        m_packedGeom[i]  = allocStorageImg(width, height, VK_FORMAT_R32G32_UINT);
        m_histDiff[i]    = allocSampledImg(width, height, VK_FORMAT_R16G16B16A16_SFLOAT);
        m_histSpec[i]    = allocSampledImg(width, height, VK_FORMAT_R16G16B16A16_SFLOAT);
        m_histMeta[i]    = allocSampledImg(width, height, VK_FORMAT_R8G8B8A8_UNORM);
        m_histSpecHit[i] = allocStorageImg(width, height, VK_FORMAT_R16_SFLOAT);
    }

    m_spatialDiff = allocStorageImg(width, height, VK_FORMAT_R16G16B16A16_SFLOAT);
    m_spatialSpec = allocStorageImg(width, height, VK_FORMAT_R16G16B16A16_SFLOAT);

    if (!preserveDenoisedImage) {
        const VkFormat outFmt = (accumFormat == AccumFormat::RGBA32_SFLOAT)
            ? VK_FORMAT_R32G32B32A32_SFLOAT
            : VK_FORMAT_R16G16B16A16_SFLOAT;
        m_denoisedImage = allocSampledImg(width, targetOutFullH, outFmt);
        m_tonemapBoundInView.fill(VK_NULL_HANDLE);
        m_tonemapBoundOutView.fill(VK_NULL_HANDLE);
        m_tonemapBoundStitchBuf.fill(VK_NULL_HANDLE);
        m_tonemapBoundStitchSize.fill(0);
    }

    if (!m_fallbackRgba32ui1x1) {
        m_fallbackRgba32ui1x1 = allocStorageImg(1, 1, VK_FORMAT_R32G32B32A32_UINT);
        m_fallbackRg32ui1x1   = allocStorageImg(1, 1, VK_FORMAT_R32G32_UINT);
        m_fallbackR32ui1x1    = allocStorageImg(1, 1, VK_FORMAT_R32_UINT);
        m_fallbackR8Unorm1x1  = allocStorageImg(1, 1, VK_FORMAT_R8_UNORM);
        m_fallbacksCleared    = false;
    }

    Logger::info("ReblurDenoiserPipeline: allocated ReBLUR v2 compact 3-dispatch buffers ({}x{}, outFullH={}, accumFormat={}).",
                 width, height, targetOutFullH, static_cast<int>(accumFormat));
}

void ReblurDenoiserPipeline::setBandPackTargets(
    VkBuffer slot0Buf,
    VkDeviceSize slot0Size,
    VkBuffer slot1Buf,
    VkDeviceSize slot1Size
) {
    const VkBuffer nextBuf0 = slot0Buf;
    const VkDeviceSize nextSize0 = (slot0Buf != VK_NULL_HANDLE) ? std::max<VkDeviceSize>(slot0Size, 256ull) : 0ull;
    const VkBuffer nextBuf1 = (slot1Buf != VK_NULL_HANDLE) ? slot1Buf : slot0Buf;
    const VkDeviceSize nextSize1 = (slot1Buf != VK_NULL_HANDLE)
        ? std::max<VkDeviceSize>(slot1Size, 256ull)
        : nextSize0;

    if (m_bandPackBuf[0] == nextBuf0 && m_bandPackSize[0] == nextSize0 &&
        m_bandPackBuf[1] == nextBuf1 && m_bandPackSize[1] == nextSize1) {
        return;
    }

    m_bandPackBuf[0] = nextBuf0;
    m_bandPackSize[0] = nextSize0;
    m_bandPackBuf[1] = nextBuf1;
    m_bandPackSize[1] = nextSize1;
    invalidateDescriptors();
}

void ReblurDenoiserPipeline::initTonemapDescriptors(PostProcessPipeline* postProcess, Image* outputImage) {
    if (!postProcess || !m_denoisedImage || !outputImage) {
        return;
    }
    VkDescriptorSetLayout tmLayout = postProcess->getTonemapDescLayout();
    for (uint32_t s = 0; s < MAX_FRAMES_IN_FLIGHT; ++s) {
        if (m_tonemapDescSets[s] == VK_NULL_HANDLE) {
            VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            allocInfo.descriptorPool = m_descPool;
            allocInfo.descriptorSetCount = 1;
            allocInfo.pSetLayouts = &tmLayout;
            if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_tonemapDescSets[s]) != VK_SUCCESS) {
                throw std::runtime_error("ReblurDenoiserPipeline: failed to allocate tonemap descriptor set");
            }
        }
        postProcess->updateTonemapDescriptors(m_tonemapDescSets[s], m_denoisedImage.get(), outputImage);
        m_tonemapBoundInView[s] = m_denoisedImage->getImageView();
        m_tonemapBoundOutView[s] = outputImage->getImageView();
        m_tonemapBoundStitchBuf[s] = VK_NULL_HANDLE;
        m_tonemapBoundStitchSize[s] = 0;
    }
}

void ReblurDenoiserPipeline::updateTonemapBandDescriptor(
    uint32_t frameSlot,
    PostProcessPipeline* postProcess,
    Image* outputImage,
    VkBuffer stitchBuffer,
    VkDeviceSize stitchSize
) {
    if (!postProcess || !m_denoisedImage || !outputImage) {
        return;
    }
    const uint32_t s = frameSlot % MAX_FRAMES_IN_FLIGHT;
    if (m_tonemapDescSets[s] == VK_NULL_HANDLE) {
        VkDescriptorSetLayout tmLayout = postProcess->getTonemapDescLayout();
        VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        allocInfo.descriptorPool = m_descPool;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &tmLayout;
        if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_tonemapDescSets[s]) != VK_SUCCESS) {
            throw std::runtime_error("ReblurDenoiserPipeline: failed to allocate tonemap descriptor set");
        }
    }
    const VkImageView inView = m_denoisedImage->getImageView();
    const VkImageView outView = outputImage->getImageView();
    const VkDeviceSize clampedSize = (stitchBuffer != VK_NULL_HANDLE) ? std::max<VkDeviceSize>(stitchSize, 256ull) : 0ull;
    if (m_tonemapBoundInView[s] == inView &&
        m_tonemapBoundOutView[s] == outView &&
        m_tonemapBoundStitchBuf[s] == stitchBuffer &&
        m_tonemapBoundStitchSize[s] == clampedSize) {
        return;
    }
    postProcess->updateTonemapDescriptors(m_tonemapDescSets[s], m_denoisedImage.get(), outputImage, stitchBuffer, clampedSize);
    m_tonemapBoundInView[s] = inView;
    m_tonemapBoundOutView[s] = outView;
    m_tonemapBoundStitchBuf[s] = stitchBuffer;
    m_tonemapBoundStitchSize[s] = clampedSize;
}

void ReblurDenoiserPipeline::invalidateDescriptors() {
    m_variantBound.fill(false);
    m_cachedVariantViews = {};
}

void ReblurDenoiserPipeline::updateVariantDescriptors(
    uint32_t frameSlot,
    uint32_t currParity,
    const std::array<VkImageView, 6>& extViews
) {
    const uint32_t variantIdx = frameSlot * 2u + currParity;
    const uint32_t prevParity = 1u - currParity;

    std::vector<VkDescriptorBufferInfo> bufInfos;
    std::vector<VkDescriptorImageInfo> imgInfos;
    std::vector<VkWriteDescriptorSet> writes;
    bufInfos.reserve(16);
    imgInfos.reserve(64);
    writes.reserve(64);

    auto addUbo = [&](VkDescriptorSet dstSet, uint32_t binding) {
        bufInfos.push_back({ m_cameraUbos[frameSlot]->getBuffer(), 0, sizeof(CameraUboData) });
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = dstSet;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bufInfos.back();
        writes.push_back(w);
    };

    auto addSsbo = [&](VkDescriptorSet dstSet, uint32_t binding, VkBuffer buf, VkDeviceSize size) {
        bufInfos.push_back({ buf, 0, size });
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = dstSet;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bufInfos.back();
        writes.push_back(w);
    };

    auto addImg = [&](VkDescriptorSet dstSet, uint32_t binding, VkImageView view) {
        imgInfos.push_back({ VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL });
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = dstSet;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &imgInfos.back();
        writes.push_back(w);
    };

    auto addSampledImg = [&](VkDescriptorSet dstSet, uint32_t binding, VkImageView view) {
        imgInfos.push_back({ m_linearSampler, view, VK_IMAGE_LAYOUT_GENERAL });
        VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstSet = dstSet;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &imgInfos.back();
        writes.push_back(w);
    };

    // extViews order (6 compact 41 B/px ML inputs):
    //   0: mlIrradiance (RG32UI), 1: mlPrimaryGuide (RGBA32UI), 2: mlSurfaceMv (R32UI),
    //   3: mlDiffHitDist (R8_UNORM), 4: mlSpecVmv (RG32UI), 5: mlSkipCompact (R32UI)

    // Dispatch 1: reblur_temporal.comp (fused compact preblur + temporal accumulation)
    {
        VkDescriptorSet set = m_temporalDescSets[variantIdx];
        addUbo(set, 0);
        addImg(set, 1,  extViews[0]); // uMlIrradiance
        addImg(set, 2,  extViews[1]); // uMlPrimaryGuide
        addImg(set, 3,  extViews[2]); // uMlSurfaceMv
        addImg(set, 4,  extViews[3]); // uMlDiffHitDist
        addImg(set, 5,  extViews[4]); // uMlSpecVmv
        addImg(set, 6,  m_packedGeom[prevParity]->getImageView());
        addSampledImg(set, 7, m_histDiff[prevParity]->getImageView());
        addSampledImg(set, 8, m_histSpec[prevParity]->getImageView());
        addSampledImg(set, 9, m_histMeta[prevParity]->getImageView());
        addImg(set, 10, m_histSpecHit[prevParity]->getImageView());
        addImg(set, 11, m_packedGeom[currParity]->getImageView());
        addImg(set, 12, m_histDiff[currParity]->getImageView());
        addImg(set, 13, m_histSpec[currParity]->getImageView());
        addImg(set, 14, m_histMeta[currParity]->getImageView());
        addImg(set, 15, m_histSpecHit[currParity]->getImageView());
    }

    // Dispatch 2: reblur_history_fix.comp (+ fused pre-unpacked LDS s=1 A-Trous) -> m_spatialDiff/Spec
    {
        VkDescriptorSet set = m_historyFixDescSets[variantIdx];
        addUbo(set, 0);
        addImg(set, 1, m_histDiff[currParity]->getImageView());
        addImg(set, 2, m_histSpec[currParity]->getImageView());
        addImg(set, 3, m_histMeta[currParity]->getImageView());
        addImg(set, 4, m_packedGeom[currParity]->getImageView());
        addImg(set, 5, m_histSpecHit[currParity]->getImageView());
        addImg(set, 6, m_spatialDiff->getImageView());
        addImg(set, 7, m_spatialSpec->getImageView());
    }

    // Dispatch 3: reblur_atrous_resolve.comp -> m_denoisedImage + double-buffered BandPackOut SSBO
    for (uint32_t p = 0; p < 2u; ++p) {
        VkDescriptorSet set = m_atrousResolveDescSets[variantIdx][p];
        const VkBuffer packBuf = (m_bandPackBuf[p] != VK_NULL_HANDLE)
            ? m_bandPackBuf[p]
            : m_dummyBandPackBuffer->getBuffer();
        const VkDeviceSize packSz = (m_bandPackBuf[p] != VK_NULL_HANDLE)
            ? m_bandPackSize[p]
            : static_cast<VkDeviceSize>(256);

        addUbo(set, 0);
        addImg(set, 1, m_spatialDiff->getImageView());
        addImg(set, 2, m_spatialSpec->getImageView());
        addImg(set, 3, m_packedGeom[currParity]->getImageView());
        addImg(set, 4, m_histSpecHit[currParity]->getImageView());
        addImg(set, 5, extViews[1]); // uMlPrimaryGuide (center pixel crisp albedo)
        addImg(set, 6, extViews[5]); // uMlSkipCompact (center pixel sky/emissive)
        addImg(set, 7, m_denoisedImage->getImageView());
        addSsbo(set, 8, packBuf, packSz);
    }

    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    m_cachedVariantViews[variantIdx] = extViews;
    m_variantBound[variantIdx] = true;
}

void ReblurDenoiserPipeline::ensureGeneralLayout(VkCommandBuffer cmd, Image* img) {
    if (!img || img->getLayout() == VK_IMAGE_LAYOUT_GENERAL) {
        return;
    }
    const bool fromUndefined = (img->getLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
    img->transitionLayout(
        cmd,
        VK_IMAGE_LAYOUT_GENERAL,
        fromUndefined ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        fromUndefined ? VK_ACCESS_2_NONE : (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT),
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );
}

void ReblurDenoiserPipeline::clearAndTransitionInternalImages(VkCommandBuffer cmd) {
    const std::array<Image*, 13> allImages = {
        m_packedGeom[0].get(),  m_packedGeom[1].get(),
        m_histDiff[0].get(),    m_histDiff[1].get(),
        m_histSpec[0].get(),    m_histSpec[1].get(),
        m_histMeta[0].get(),    m_histMeta[1].get(),
        m_histSpecHit[0].get(), m_histSpecHit[1].get(),
        m_spatialDiff.get(),    m_spatialSpec.get(),
        m_denoisedImage.get()
    };

    VkClearColorValue clearZeroF{};
    VkClearColorValue clearZeroU{};
    VkImageSubresourceRange clearRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    for (Image* img : allImages) {
        if (!img) continue;
        const bool fromUndefined = (img->getLayout() == VK_IMAGE_LAYOUT_UNDEFINED);
        img->transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            fromUndefined ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            fromUndefined ? VK_ACCESS_2_NONE : (VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT),
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        const VkClearColorValue& clearVal = isUintFormat(img->getFormat()) ? clearZeroU : clearZeroF;
        vkCmdClearColorImage(cmd, img->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearVal, 1, &clearRange);
        img->transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
        );
    }
    m_needsInitialClear = false;
}

void ReblurDenoiserPipeline::clearAndTransitionFallbackImages(VkCommandBuffer cmd) {
    const std::array<Image*, 4> fallbacks = {
        m_fallbackRgba32ui1x1.get(),
        m_fallbackRg32ui1x1.get(),
        m_fallbackR32ui1x1.get(),
        m_fallbackR8Unorm1x1.get()
    };

    VkClearColorValue clearZeroF{};
    VkClearColorValue clearZeroU{};
    VkImageSubresourceRange clearRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };

    for (Image* img : fallbacks) {
        if (!img) continue;
        img->transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        const VkClearColorValue& clearVal = isUintFormat(img->getFormat()) ? clearZeroU : clearZeroF;
        vkCmdClearColorImage(cmd, img->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clearVal, 1, &clearRange);
        img->transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    m_fallbacksCleared = true;
}

void ReblurDenoiserPipeline::collectQueryResultsForSlot(uint32_t slot) {
    if (m_queryPool == VK_NULL_HANDLE || m_timestampPeriodNs <= 0.0f ||
        slot >= MAX_FRAMES_IN_FLIGHT || !m_querySlotUsed[slot]) {
        return;
    }

    std::array<uint64_t, QUERIES_PER_SLOT * 2> results{};
    const VkResult res = vkGetQueryPoolResults(
        m_device,
        m_queryPool,
        slot * QUERIES_PER_SLOT,
        QUERIES_PER_SLOT,
        sizeof(results),
        results.data(),
        sizeof(uint64_t) * 2,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT
    );

    if (res == VK_SUCCESS) {
        const double ticksToMs = static_cast<double>(m_timestampPeriodNs) * 1e-6;
        // Map 3-dispatch timings onto the 6-slot telemetry contract:
        //   [0]=0.0 (fused preblur), [1]=temporal(fused), [2]=historyFix(s=1),
        //   [3]=atrous_resolve(s=2_3x3+s=4_axial+resolve), [4]=0.0 (fused resolve), [5]=total
        m_lastPassTimingsMs[0] = 0.0;
        m_lastPassTimingsMs[4] = 0.0;

        constexpr std::array<uint32_t, 3> kDstSlot = { 1u, 2u, 3u };
        double sumMs = 0.0;
        for (uint32_t p = 0; p < 3; ++p) {
            const uint64_t t0 = results[(p * 2) * 2];
            const uint64_t a0 = results[(p * 2) * 2 + 1];
            const uint64_t t1 = results[(p * 2 + 1) * 2];
            const uint64_t a1 = results[(p * 2 + 1) * 2 + 1];
            if (a0 != 0 && a1 != 0 && t1 >= t0) {
                const double ms = static_cast<double>(t1 - t0) * ticksToMs;
                m_lastPassTimingsMs[kDstSlot[p]] = ms;
                sumMs += ms;
            }
        }
        const uint64_t firstT = results[0];
        const uint64_t firstA = results[1];
        const uint64_t lastT  = results[(QUERIES_PER_SLOT - 1) * 2];
        const uint64_t lastA  = results[(QUERIES_PER_SLOT - 1) * 2 + 1];
        if (firstA != 0 && lastA != 0 && lastT >= firstT) {
            m_lastPassTimingsMs[5] = static_cast<double>(lastT - firstT) * ticksToMs;
        } else {
            m_lastPassTimingsMs[5] = sumMs;
        }
        m_querySlotUsed[slot] = false;
    }
}

void ReblurDenoiserPipeline::collectQueryResults() {
    for (uint32_t slot = 0; slot < MAX_FRAMES_IN_FLIGHT; ++slot) {
        collectQueryResultsForSlot(slot);
    }
}

void ReblurDenoiserPipeline::recordDenoise(
    VkCommandBuffer cmd,
    uint32_t frameIndex,
    bool resetHistory,
    Image* mlIrradiance,
    Image* mlPrimaryGuide,
    Image* mlSurfaceMv,
    Image* mlDiffHitDist,
    Image* mlSpecVmv,
    Image* mlSkipCompact,
    const CameraMatrices& cameraMatrices,
    const ReblurBandParams& band
) {
    if (!isInitialized() || cmd == VK_NULL_HANDLE || m_width == 0 || m_height == 0) {
        return;
    }

    const uint32_t frameSlot = frameIndex % MAX_FRAMES_IN_FLIGHT;
    const uint32_t currParity = m_historyParity;
    const uint32_t variantIdx = frameSlot * 2u + currParity;
    const bool effectiveReset = resetHistory || !m_historyValid;

    const uint32_t effBandY0 = band.bandY0;
    const uint32_t effFullH  = (band.fullHeight >= m_height && band.fullHeight > 0u) ? band.fullHeight : m_height;
    const uint32_t packSlot  = band.bandPackSlot & 1u;
    const bool enablePack    = band.fusedBandPack &&
                               (band.keepYEnd > band.keepYStart) &&
                               (m_bandPackBuf[packSlot] != VK_NULL_HANDLE);
    const uint32_t effKeepYStart = enablePack ? band.keepYStart : 0u;
    const uint32_t effKeepYEnd   = enablePack ? std::min(band.keepYEnd, m_height) : 0u;

    // Lazy init format-exact 1x1 zero fallback images
    if (!m_fallbacksCleared) {
        clearAndTransitionFallbackImages(cmd);
    }

    // Initial clear & layout transition on first frame after resize
    if (m_needsInitialClear) {
        clearAndTransitionInternalImages(cmd);
    } else {
        for (Image* img : {
            m_packedGeom[0].get(),  m_packedGeom[1].get(),
            m_histDiff[0].get(),    m_histDiff[1].get(),
            m_histSpec[0].get(),    m_histSpec[1].get(),
            m_histMeta[0].get(),    m_histMeta[1].get(),
            m_histSpecHit[0].get(), m_histSpecHit[1].get(),
            m_spatialDiff.get(),    m_spatialSpec.get(),
            m_denoisedImage.get()
        }) {
            ensureGeneralLayout(cmd, img);
        }
    }

    auto resolveView = [](Image* img, Image* fallback) -> VkImageView {
        if (img && img->getImageView() != VK_NULL_HANDLE) {
            return img->getImageView();
        }
        return fallback->getImageView();
    };

    const std::array<VkImageView, 6> extViews = {
        resolveView(mlIrradiance,   m_fallbackRg32ui1x1.get()),
        resolveView(mlPrimaryGuide, m_fallbackRgba32ui1x1.get()),
        resolveView(mlSurfaceMv,    m_fallbackR32ui1x1.get()),
        resolveView(mlDiffHitDist,  m_fallbackR8Unorm1x1.get()),
        resolveView(mlSpecVmv,      m_fallbackRg32ui1x1.get()),
        resolveView(mlSkipCompact,  m_fallbackR32ui1x1.get()),
    };

    if (!m_variantBound[variantIdx] || m_cachedVariantViews[variantIdx] != extViews) {
        updateVariantDescriptors(frameSlot, currParity, extViews);
    }

    // Upload per-frame-in-flight Camera UBO (std140, 224 bytes)
    {
        glm::mat4 S(1.0f);
        S[1][1] = -1.0f;
        S[2][2] = -1.0f;

        CameraUboData ubo{};
        ubo.viewToWorld        = cameraMatrices.viewInverse;
        ubo.prevViewToWorld    = cameraMatrices.prevViewInverse;
        ubo.currViewToPrevView = S * (cameraMatrices.prevView * cameraMatrices.viewInverse) * S;
        ubo.currJitterUv       = cameraMatrices.currJitterUv;
        ubo.prevJitterUv       = cameraMatrices.prevJitterUv;
        ubo.tanHalfFovY        = std::max(cameraMatrices.tanHalfFovY, 1e-4f);
        ubo.aspectRatio        = std::max(cameraMatrices.aspectRatio, 1e-4f);
        ubo.prevTanHalfFovY    = (cameraMatrices.prevTanHalfFovY > 1e-4f) ? cameraMatrices.prevTanHalfFovY : ubo.tanHalfFovY;
        ubo.prevAspectRatio    = (cameraMatrices.prevAspectRatio > 1e-4f) ? cameraMatrices.prevAspectRatio : ubo.aspectRatio;

        m_cameraUbos[frameSlot]->copyFrom(&ubo, sizeof(ubo));
        m_cameraUbos[frameSlot]->flush();
    }

    auto insertComputeBarrier = [&cmd](VkAccessFlags2 srcAccess, VkAccessFlags2 dstAccess) {
        VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.srcAccessMask = srcAccess;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = dstAccess;

        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    };

    // Synchronize upstream wavefront compact ML storage writes (and prior-frame sampled history writes)
    insertComputeBarrier(
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );

    // Harvest previous timestamps for this slot before resetting
    collectQueryResultsForSlot(frameSlot);
    const uint32_t qBase = frameSlot * QUERIES_PER_SLOT;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, QUERIES_PER_SLOT);
        m_querySlotUsed[frameSlot] = true;
    }
    auto writeTs = [&](uint32_t idx) {
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + idx);
        }
    };

    const uint32_t groupsX = (m_width + 15u) / 16u;
    const uint32_t groupsY = (m_height + 15u) / 16u;

    // =========================================================================
    // Dispatch 1: Fused reblur_temporal.comp (compact preblur + temporal accum)
    // =========================================================================
    {
        TemporalPushConstants pc{};
        pc.width = m_width;
        pc.height = m_height;
        pc.resetHistory = effectiveReset ? 1u : 0u;
        pc.upscalerCoupled = cameraMatrices.upscalerCoupled ? 1u : 0u;
        pc.maxDiffHistory = 32.0f;
        pc.maxSpecHistory = 16.0f;
        pc.bandY0 = effBandY0;
        pc.fullHeight = effFullH;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_temporalPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_temporalPipelineLayout,
                                0, 1, &m_temporalDescSets[variantIdx], 0, nullptr);
        vkCmdPushConstants(cmd, m_temporalPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        writeTs(0);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
        writeTs(1);
    }

    insertComputeBarrier(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    // =========================================================================
    // Dispatch 2: reblur_history_fix.comp (N<3 + fused LDS s=1) -> m_spatialDiff/Spec
    // =========================================================================
    {
        HistoryFixPushConstants pc{};
        pc.width = m_width;
        pc.height = m_height;
        pc.bandY0 = effBandY0;
        pc.fullHeight = effFullH;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_historyFixPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_historyFixPipelineLayout,
                                0, 1, &m_historyFixDescSets[variantIdx], 0, nullptr);
        vkCmdPushConstants(cmd, m_historyFixPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        writeTs(2);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
        writeTs(3);
    }

    insertComputeBarrier(VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    // =========================================================================
    // Dispatch 3: Fused reblur_atrous_resolve.comp
    //             (22x22 LDS isotropic 3x3 s=3 + crisp albedo resolve + optional RGB9E5 band pack)
    // =========================================================================
    {
        AtrousPushConstants pc{};
        pc.width = m_width;
        pc.height = m_height;
        pc.stepSize = 2;
        pc.passIndex = 0u;
        pc.phiNormal = 32.0f;
        pc.phiPlaneDepth = 2.0f;
        pc.phiLumDiff = 4.2f;
        pc.phiLumSpec = 2.6f;
        pc.bandY0 = effBandY0;
        pc.fullHeight = effFullH;
        pc.keepYStart = effKeepYStart;
        pc.keepYEnd = effKeepYEnd;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_atrousResolvePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_atrousResolvePipelineLayout,
                                0, 1, &m_atrousResolveDescSets[variantIdx][packSlot], 0, nullptr);
        vkCmdPushConstants(cmd, m_atrousResolvePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

        writeTs(4);
        vkCmdDispatch(cmd, groupsX, groupsY, 1);
        writeTs(5);
    }

    // Make m_denoisedImage visible to FSR upscaler, post-process tonemap, and staging readback
    {
        VkMemoryBarrier2 postBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        postBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                                 | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT
                                 | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT
                                  | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
                                  | VK_ACCESS_2_TRANSFER_READ_BIT;

        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &postBarrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    m_historyValid = true;
    m_historyParity = 1u - currParity;
}

} // namespace pathways
