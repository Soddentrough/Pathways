#include "rt/UpwaysDeckEngine.hpp"

#include "core/Logger.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#else
    #include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <format>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace pathways {

namespace {

using V6PushConstants = UpwaysV6PushConstants;

constexpr uint32_t divCeil(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

void emitBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess
) {
    VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    mb.srcStageMask = srcStage;
    mb.srcAccessMask = srcAccess;
    mb.dstStageMask = dstStage;
    mb.dstAccessMask = dstAccess;

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

void emitComputeBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 dstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
    VkAccessFlags2 dstAccess = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
) {
    emitBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        dstStage,
        dstAccess
    );
}

std::filesystem::path getExecutableDirectory() {
#ifdef _WIN32
    wchar_t buf[MAX_PATH]{};
    DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
    if (len > 0 && len < MAX_PATH) {
        return std::filesystem::path(buf).parent_path();
    }
    return {};
#else
    std::error_code ec;
    std::filesystem::path exePath = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (!ec && !exePath.empty()) {
        return exePath.parent_path();
    }
    return {};
#endif
}

std::unique_ptr<Buffer> makeDeviceSsbo(VmaAllocator allocator, VkDeviceSize bytes) {
    return std::make_unique<Buffer>(
        allocator,
        std::max<VkDeviceSize>(bytes, 256ULL),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );
}

std::unique_ptr<Buffer> makeUploadSsbo(VmaAllocator allocator, const void* data, VkDeviceSize bytes) {
    auto buf = std::make_unique<Buffer>(
        allocator,
        std::max<VkDeviceSize>(bytes, 256ULL),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    buf->copyFrom(data, bytes);
    return buf;
}

VkDescriptorBufferInfo bufInfo(const Buffer* buf) noexcept {
    return { buf->getBuffer(), 0u, buf->getSize() };
}

VkDescriptorSetLayout makeSetLayout(VkDevice device, const std::vector<VkDescriptorType>& types) {
    std::vector<VkDescriptorSetLayoutBinding> b(types.size());
    for (size_t i = 0; i < types.size(); ++i) {
        b[i].binding = static_cast<uint32_t>(i);
        b[i].descriptorType = types[i];
        b[i].descriptorCount = 1u;
        b[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    ci.bindingCount = static_cast<uint32_t>(b.size());
    ci.pBindings = b.data();
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(device, &ci, nullptr, &dsl) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysDeckEngine: Failed to create descriptor set layout!");
    }
    return dsl;
}

} // namespace

UpwaysDeckEngine::UpwaysDeckEngine(
    VkDevice device,
    VkPhysicalDevice physicalDevice,
    VmaAllocator allocator,
    uint32_t inputWidth,
    uint32_t inputHeight,
    uint32_t outputWidth,
    uint32_t outputHeight,
    const std::vector<char>& prepSpv,
    const std::vector<char>& pwSpv,
    const std::vector<char>& dwSpv,
    const std::vector<char>& l0ResolveSpv,
    const std::vector<char>& s4HrResolveSpv,
    const std::string& weightsPath,
    bool enableSuperRes,
    VkFormat imageFormat,
    uint32_t outputFullHeight
)
    : m_device(device)
    , m_physDevice(physicalDevice)
    , m_allocator(allocator)
    , m_inputWidth(std::max(1u, inputWidth))
    , m_inputHeight(std::max(1u, inputHeight))
    , m_outputWidth(std::max(1u, outputWidth))
    , m_outputHeight(std::max(1u, outputHeight))
    , m_outputFullHeight((outputFullHeight > 0u) ? std::max(outputFullHeight, std::max(1u, outputHeight)) : std::max(1u, outputHeight))
    , m_enableSuperRes(enableSuperRes)
    , m_imageFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
{
    VkPhysicalDeviceVulkan13Features vk13Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
    };
    VkPhysicalDeviceVulkan12Features vk12Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES
    };
    vk12Features.pNext = &vk13Features;
    VkPhysicalDeviceFeatures2 features2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    features2.pNext = &vk12Features;
    vkGetPhysicalDeviceFeatures2(m_physDevice, &features2);

    m_hasSubgroupSizeControl = (vk13Features.subgroupSizeControl == VK_TRUE);
    m_hasComputeFullSubgroups = (vk13Features.computeFullSubgroups == VK_TRUE);

    if (vk13Features.shaderIntegerDotProduct != VK_TRUE ||
        vk12Features.shaderInt8 != VK_TRUE ||
        vk12Features.storageBuffer8BitAccess != VK_TRUE ||
        vk12Features.shaderFloat16 != VK_TRUE) {
        throw std::runtime_error(
            "UpwaysDeckEngine: GPU lacks Vulkan 1.3 shaderIntegerDotProduct / FP16 / INT8 support."
        );
    }

    if (imageFormat != VK_FORMAT_UNDEFINED && imageFormat != VK_FORMAT_R16G16B16A16_SFLOAT) {
        Logger::info("UpwaysDeckEngine: normalizing output format to R16G16B16A16_SFLOAT to match rgba16f shader bindings.");
    }

    VkPhysicalDeviceVulkan13Properties vk13Props{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES
    };
    VkPhysicalDeviceSubgroupProperties subgroupProps{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
    };
    subgroupProps.pNext = &vk13Props;
    VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(m_physDevice, &props2);
    m_timestampPeriodNs = (props2.properties.limits.timestampPeriod > 0.0f)
        ? props2.properties.limits.timestampPeriod
        : 1.0f;

    if (vk13Props.integerDotProduct4x8BitPackedSignedAccelerated != VK_TRUE) {
        Logger::warn("UpwaysDeckEngine: Device lacks hardware-accelerated integerDotProduct4x8BitPackedSigned; DP4a will run software-emulated.");
    }

    m_canRequireWave32 =
        m_hasSubgroupSizeControl &&
        ((vk13Props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
        (vk13Props.minSubgroupSize <= 32u) &&
        (vk13Props.maxSubgroupSize >= 32u);

    const bool hasSubgroupShuffle =
        ((subgroupProps.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
        ((subgroupProps.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0u);

    const bool guaranteedSubgroupGe32 =
        m_canRequireWave32 ||
        (m_hasSubgroupSizeControl ? (vk13Props.minSubgroupSize >= 32u)
                                  : (subgroupProps.subgroupSize >= 32u));

    m_useSubgroupQuadPrep = hasSubgroupShuffle && guaranteedSubgroupGe32;

    Logger::info(
        "UpwaysDeckEngine: device='{}', subgroupSize={} (range {}..{}), forceWave32={}, prepQuad={}",
        props2.properties.deviceName,
        subgroupProps.subgroupSize,
        vk13Props.minSubgroupSize,
        vk13Props.maxSubgroupSize,
        m_canRequireWave32 ? "true" : "false",
        m_useSubgroupQuadPrep ? "subgroupShuffleXor" : "ldsFallback"
    );

    initLayerTable();

    VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(m_device, &samplerInfo, nullptr, &m_linearSampler) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysDeckEngine: Failed to create linear sampler!");
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        Logger::warn("UpwaysDeckEngine: Failed to create timestamp query pool; per-pass profiling disabled.");
        m_queryPool = VK_NULL_HANDLE;
    }

    initWeights(weightsPath);
    initRenderResources(0x3u);
    initDisplayResources();
    createDescriptorSetLayouts();
    allocateDescriptorSets();
    refreshDescriptors();
    createPipelines(prepSpv, pwSpv, dwSpv, l0ResolveSpv, s4HrResolveSpv);

    Logger::info(
        "Upways-Deck Lite INT8 (GenSS-Deck-v2) initialized: LR {}x{} -> HR {}x{} (SuperRes: {}, L1 {}x{}, L2 {}x{}, L3 {}x{}, L4 {}x{}).",
        m_inputWidth, m_inputHeight,
        m_outputWidth, m_outputHeight,
        m_enableSuperRes ? "ON" : "OFF",
        m_w1, m_h1, m_w2, m_h2, m_w3, m_h3, m_w4, m_h4
    );
}

UpwaysDeckEngine::~UpwaysDeckEngine() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }

    auto destroyPipe = [this](VkPipeline& p) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    };
    auto destroyPipeLayout = [this](VkPipelineLayout& l) {
        if (l != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(m_device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    };
    auto destroyDescLayout = [this](VkDescriptorSetLayout& l) {
        if (l != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(m_device, l, nullptr);
            l = VK_NULL_HANDLE;
        }
    };

    destroyPipe(m_prepPipeline);
    for (VkPipeline& p : m_pwPipelines) destroyPipe(p);
    for (VkPipeline& p : m_dwPipelines) destroyPipe(p);
    destroyPipe(m_l0ResPipeline);
    destroyPipe(m_s4HrPipeline);

    destroyPipeLayout(m_prepPipeLayout);
    destroyPipeLayout(m_pwPipeLayout);
    destroyPipeLayout(m_dwPipeLayout);
    destroyPipeLayout(m_l0ResPipeLayout);
    destroyPipeLayout(m_s4HrPipeLayout);

    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_descriptorPool, nullptr);
        m_descriptorPool = VK_NULL_HANDLE;
    }

    destroyDescLayout(m_prepDescLayout);
    destroyDescLayout(m_pwDescLayout);
    destroyDescLayout(m_dwDescLayout);
    destroyDescLayout(m_l0ResDescLayout);
    destroyDescLayout(m_s4HrDescLayout);

    if (m_pipelineCache != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
        m_pipelineCache = VK_NULL_HANDLE;
    }
    if (m_linearSampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_device, m_linearSampler, nullptr);
        m_linearSampler = VK_NULL_HANDLE;
    }
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }
}

void UpwaysDeckEngine::initLayerTable() {
    m_pwSpecs = {{
        {"enc_l2_pw",        40,  48, 1, 0, 0,  0,  0, 0, 0, 0},
        {"enc_l3_pw",        64,  64, 1, 2, 0, 48, 64, 0, 0, 0},
        {"bot_down_pw",      64,  64, 1, 1, 0, 64,  0, 0, 0, 0},
        {"bot_l4_blk0_pw1",  64, 128, 1, 0, 3,  0,  0, 4, 0, 0},
        {"bot_l4_blk0_pw2", 128,  64, 0, 0, 1,  0,  0, 0, 0, 0},
        {"bot_l4_blk1_pw1",  64, 128, 1, 0, 3,  0,  0, 6, 0, 0},
        {"bot_l4_blk1_pw2", 128,  64, 0, 0, 1,  0,  0, 0, 0, 0},
        {"bot_l4_blk2_pw1",  64, 128, 1, 0, 3,  0,  0, 8, 0, 0},
        {"bot_l4_blk2_pw2", 128,  64, 0, 0, 1,  0,  0, 0, 0, 0},
        {"bot_l3_blk_pw1",   64,  96, 1, 0, 3,  0,  0,10, 0, 0},
        {"bot_l3_blk_pw2",   96,  64, 0, 0, 1,  0,  0, 0, 0, 0},
        {"dec_l2_pw",        96,  32, 1, 3, 0, 64, 48, 0, 0, 0},
        {"dec_coarse_l2",    32,   8, 0, 4, 2,  0,  0, 0, 0, 0},
        {"dec_head_l1",      48,  16, 0, 3, 0, 32, 16, 0, 0, 0},
    }};
    uint32_t w8Cur = 0u, sbCur = 0u;
    for (auto& s : m_pwSpecs) {
        s.w8Off = w8Cur;
        s.sbV4Off = sbCur;
        w8Cur += (s.inC * s.outC) / 4u;
        sbCur += 2u * (s.outC / 4u);
    }
    if (w8Cur != kDeckQ8Bytes / 4u || sbCur != 484u) {
        throw std::runtime_error("UpwaysDeckEngine: PW layer offset invariant failed");
    }

    m_dwSpecs = {{
        {"enc_l2_dw",      48, 24, 1, 0, 0, 0, 0, 0},
        {"enc_l3_dw",      64, 32, 1, 0, 0, 0, 0, 0},
        {"bot_l4_blk0_dw", 64, 32, 1, 0, 1, 3, 0, 0},
        {"bot_l4_blk1_dw", 64, 32, 2, 0, 1, 5, 0, 0},
        {"bot_l4_blk2_dw", 64, 32, 1, 0, 1, 7, 0, 0},
        {"bot_l3_blk_dw",  64, 32, 1, 1, 1, 9, 0, 0},
        {"dec_l2_dw",      32, 16, 1, 0, 0, 0, 0, 0},
    }};
    uint32_t dwCur = 484u + 4u; // sb + in_max
    for (auto& d : m_dwSpecs) {
        d.wV4Off = dwCur;
        d.bV4Off = dwCur + 9u * (d.dwC / 4u);
        dwCur += 10u * (d.dwC / 4u);
    }
    if (dwCur != 988u) {
        throw std::runtime_error("UpwaysDeckEngine: DW layer offset invariant failed");
    }
}

void UpwaysDeckEngine::initWeights(const std::string& weightsPath) {
    constexpr const char* binName = "upways_deck_weights_int8.bin";

    std::vector<std::string> candidates;
    if (!weightsPath.empty()) {
        candidates.push_back(weightsPath);
    }
    if (std::filesystem::path exeDir = getExecutableDirectory(); !exeDir.empty()) {
        candidates.push_back((exeDir / "data" / "models" / binName).string());
        candidates.push_back((exeDir / binName).string());
        candidates.push_back((exeDir / ".." / "share" / "pathways" / "data" / "models" / binName).string());
    }
    candidates.push_back(std::string("data/models/") + binName);
    candidates.push_back(std::string("../data/models/") + binName);
    candidates.push_back(std::string("../../data/models/") + binName);
    candidates.push_back(std::string("../../../data/models/") + binName);
    candidates.push_back(std::string("/usr/share/pathways/data/models/") + binName);
    candidates.push_back(std::string("/usr/local/share/pathways/data/models/") + binName);
    candidates.push_back(binName);

    std::vector<uint8_t> rawWeights;
    std::string loadedFrom;
    for (const auto& candidate : candidates) {
        if (candidate.empty()) {
            continue;
        }
        std::ifstream f(candidate, std::ios::binary | std::ios::ate);
        if (!f.is_open()) {
            continue;
        }
        const std::streamsize sz = f.tellg();
        if (sz == static_cast<std::streamsize>(kDeckTotalBytes)) {
            std::vector<uint8_t> buf(kDeckTotalBytes);
            f.seekg(0, std::ios::beg);
            if (f.read(reinterpret_cast<char*>(buf.data()), sz)) {
                uint32_t hdr[16]{};
                std::memcpy(hdr, buf.data(), kDeckHeaderBytes);
                if (hdr[0] == kDeckMagic && hdr[1] == kDeckVersion) {
                    rawWeights = std::move(buf);
                    loadedFrom = candidate;
                    break;
                }
            }
        }
    }

    if (rawWeights.size() != kDeckTotalBytes) {
        throw std::runtime_error(
            std::format(
                "UpwaysDeckEngine: Could not locate valid {} ({} B). Ensure data/models/{} is deployed.",
                binName, kDeckTotalBytes, binName
            )
        );
    }

    m_w8Buf  = makeUploadSsbo(m_allocator, rawWeights.data() + kDeckHeaderBytes, kDeckQ8Bytes);
    m_w32Buf = makeUploadSsbo(m_allocator, rawWeights.data() + kDeckHeaderBytes + kDeckQ8Bytes, kDeckFp32Bytes);

    Logger::info("UpwaysDeckEngine loaded {} B INT8 DP4a weights from '{}'.", rawWeights.size(), loadedFrom);
}

void UpwaysDeckEngine::initRenderResources(uint32_t slotMask) {
    m_w1 = (m_inputWidth + 1u) >> 1u;  m_h1 = (m_inputHeight + 1u) >> 1u;
    m_w2 = (m_w1 + 1u) >> 1u;          m_h2 = (m_h1 + 1u) >> 1u;
    m_w3 = (m_w2 + 1u) >> 1u;          m_h3 = (m_h2 + 1u) >> 1u;
    m_w4 = (m_w3 + 1u) >> 1u;          m_h4 = (m_h3 + 1u) >> 1u;

    constexpr VkImageUsageFlags kStorageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    constexpr VkImageUsageFlags kStorageOnlyUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    for (uint32_t s = 0u; s < 2u; ++s) {
        if ((slotMask & (1u << s)) == 0u) {
            continue;
        }
        m_accDiffL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
        );
        m_accSpecL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
        );
        m_geomL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32_UINT, kStorageOnlyUsage
        );
        m_slotWidth[s] = m_inputWidth;
        m_slotHeight[s] = m_inputHeight;
        m_lrSlotTransitioned[s] = false;
    }

    m_l0Pack0 = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32G32B32A32_UINT, kStorageOnlyUsage
    );
    m_l0Pack1 = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32G32B32A32_UINT, kStorageOnlyUsage
    );
    m_dzDnL0 = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32_UINT, kStorageOnlyUsage
    );
    m_lrMeta = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32G32_UINT, kStorageOnlyUsage
    );
    m_mvValL2 = std::make_unique<Image>(
        m_device, m_allocator, m_w2, m_h2, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageOnlyUsage
    );
    m_cleanRadLr = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );

    const VkDeviceSize pxL0 = static_cast<VkDeviceSize>(m_inputWidth) * m_inputHeight;
    const VkDeviceSize pxL1 = static_cast<VkDeviceSize>(m_w1) * m_h1;
    const VkDeviceSize pxL2 = static_cast<VkDeviceSize>(m_w2) * m_h2;
    const VkDeviceSize pxL3 = static_cast<VkDeviceSize>(m_w3) * m_h3;
    const VkDeviceSize pxL4 = static_cast<VkDeviceSize>(m_w4) * m_h4;

    m_featInL2     = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL2 * 40ULL));
    m_skipCoarseL2 = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL2 * 16ULL));
    m_fineL1       = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL1 * 32ULL));
    m_srGuide      = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL0 * 16ULL));
    for (uint32_t s = 0u; s < 2u; ++s) {
        if ((slotMask & (1u << s)) != 0u || !m_latL3[s]) {
            m_latL3[s] = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL3 * 128ULL));
        }
    }

    m_actA = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>({ pxL3 * 128ULL, pxL2 * 96ULL, 4096ULL }));
    m_actB = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>({ pxL2 * 96ULL, pxL3 * 128ULL, 4096ULL }));
    m_actC = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(pxL2 * 96ULL, 4096ULL));
    m_actD = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>({ pxL3 * 128ULL, pxL1 * 32ULL, 4096ULL }));
    m_actE = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(std::max(pxL4, pxL3) * 128ULL, 4096ULL));
    m_actF = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(pxL4 * 128ULL, 4096ULL));

    m_transientsTransitioned = false;
    m_initialLayoutsTransitioned = false;
}

void UpwaysDeckEngine::initDisplayResources() {
    constexpr VkImageUsageFlags kDisplayUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    for (uint32_t s = 0u; s < 2u; ++s) {
        m_colorHr[s] = std::make_unique<Image>(
            m_device, m_allocator, m_outputWidth, m_outputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayUsage
        );
    }

    m_outputImage = std::make_unique<Image>(
        m_device, m_allocator, m_outputWidth, m_outputFullHeight, m_imageFormat, kDisplayUsage
    );

    if (!m_dummyBandPackBuffer) {
        m_dummyBandPackBuffer = makeDeviceSsbo(m_allocator, 256ULL);
    }
    if (!m_dummyR32uiImage) {
        m_dummyR32uiImage = std::make_unique<Image>(
            m_device, m_allocator, 1u, 1u, VK_FORMAT_R32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
    if (!m_dummyRg32uiImage) {
        m_dummyRg32uiImage = std::make_unique<Image>(
            m_device, m_allocator, 1u, 1u, VK_FORMAT_R32G32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
    if (!m_dummyRgba32uiImage) {
        m_dummyRgba32uiImage = std::make_unique<Image>(
            m_device, m_allocator, 1u, 1u, VK_FORMAT_R32G32B32A32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
    if (!m_dummyR8Image) {
        m_dummyR8Image = std::make_unique<Image>(
            m_device, m_allocator, 1u, 1u, VK_FORMAT_R8_UNORM,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }

    m_hrTransitioned = false;
    m_initialLayoutsTransitioned = false;
    m_historyValid = false;
}

void UpwaysDeckEngine::ensureActiveSlotSized() {
    const uint32_t curr = m_pingPongIndex & 1u;
    if (m_slotWidth[curr] == m_inputWidth && m_slotHeight[curr] == m_inputHeight) {
        return;
    }

    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }

    constexpr VkImageUsageFlags kStorageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    constexpr VkImageUsageFlags kStorageOnlyUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    m_accDiffL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_accSpecL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_geomL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_inputWidth, m_inputHeight, VK_FORMAT_R32_UINT, kStorageOnlyUsage
    );
    const VkDeviceSize pxL3 = static_cast<VkDeviceSize>(m_w3) * m_h3;
    m_latL3[curr] = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, pxL3 * 128ULL));

    m_slotWidth[curr] = m_inputWidth;
    m_slotHeight[curr] = m_inputHeight;
    m_lrSlotTransitioned[curr] = false;
    m_initialLayoutsTransitioned = false;
    refreshDescriptors();
}

void UpwaysDeckEngine::transitionInitialLayouts(VkCommandBuffer cmd) {
    if (m_initialLayoutsTransitioned) {
        return;
    }

    VkClearColorValue clearZero{};
    VkImageSubresourceRange range1{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    constexpr VkAccessFlags2 kPostClearAccess =
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;

    auto transitionAndClear = [&](Image* img) {
        if (!img) {
            return;
        }
        img->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        vkCmdClearColorImage(cmd, img->getImage(), VK_IMAGE_LAYOUT_GENERAL, &clearZero, 1, &range1);
        img->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kPostClearAccess
        );
    };

    if (!m_hrTransitioned) {
        transitionAndClear(m_outputImage.get());
        transitionAndClear(m_dummyR32uiImage.get());
        transitionAndClear(m_dummyRg32uiImage.get());
        transitionAndClear(m_dummyRgba32uiImage.get());
        transitionAndClear(m_dummyR8Image.get());
        for (uint32_t i = 0; i < 2u; ++i) {
            transitionAndClear(m_colorHr[i].get());
        }
        m_hrTransitioned = true;
    }

    bool anyBufCleared = false;
    auto clearSsbo = [&](Buffer* buf) {
        if (buf) {
            vkCmdFillBuffer(cmd, buf->getBuffer(), 0, VK_WHOLE_SIZE, 0u);
            anyBufCleared = true;
        }
    };

    if (!m_transientsTransitioned) {
        transitionAndClear(m_l0Pack0.get());
        transitionAndClear(m_l0Pack1.get());
        transitionAndClear(m_dzDnL0.get());
        transitionAndClear(m_lrMeta.get());
        transitionAndClear(m_mvValL2.get());
        transitionAndClear(m_cleanRadLr.get());
        clearSsbo(m_featInL2.get());
        clearSsbo(m_skipCoarseL2.get());
        clearSsbo(m_fineL1.get());
        clearSsbo(m_srGuide.get());
        clearSsbo(m_actA.get());
        clearSsbo(m_actB.get());
        clearSsbo(m_actC.get());
        clearSsbo(m_actD.get());
        clearSsbo(m_actE.get());
        clearSsbo(m_actF.get());
        clearSsbo(m_dummyBandPackBuffer.get());
        m_transientsTransitioned = true;
    }

    for (uint32_t i = 0; i < 2u; ++i) {
        if (!m_lrSlotTransitioned[i]) {
            transitionAndClear(m_accDiffL0[i].get());
            transitionAndClear(m_accSpecL0[i].get());
            transitionAndClear(m_geomL0[i].get());
            clearSsbo(m_latL3[i].get());
            m_lrSlotTransitioned[i] = true;
        }
    }

    if (anyBufCleared) {
        emitBarrier(
            cmd,
            VK_PIPELINE_STAGE_2_CLEAR_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
    }

    m_initialLayoutsTransitioned = true;
}

void UpwaysDeckEngine::createDescriptorSetLayouts() {
    constexpr VkDescriptorType S_IMG = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr VkDescriptorType S_BUF = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType C_TEX = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    // 19 bindings: 0..5 gbufs, 6..7 prevTex, 8 prevGeom, 9 w32, 10..14 L0 imgs, 15..17 L1/L2 bufs, 18 mvValL2
    m_prepDescLayout = makeSetLayout(m_device, {
        S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG,
        C_TEX, C_TEX, S_IMG, S_BUF,
        S_IMG, S_IMG, S_IMG, S_IMG, S_IMG,
        S_BUF, S_BUF, S_BUF, S_IMG
    });

    // 10 bindings: 0..4 inputs/res/skip, 5 mvValL2, 6..7 weights, 8..9 outputs
    m_pwDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_IMG,
        S_BUF, S_BUF, S_BUF, S_BUF
    });

    // 6 bindings: 0..1 in/add, 2 w32, 3..5 upOut/outF16/outI8
    m_dwDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF
    });

    // 13 bindings: 0..2 L2/L1/w32, 3..6 L0 imgs, 7..9 out imgs, 10 srGuide, 11 uOutputColor, 12 g_bandPackOut
    m_l0ResDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF,
        S_IMG, S_IMG, S_IMG, S_IMG,
        S_IMG, S_IMG, S_IMG,
        S_BUF, S_IMG, S_BUF
    });

    // 9 bindings: 0 w32, 1 srGuide, 2 tCleanRadLr, 3 uLrMeta, 4 uCurrGeomL0, 5 uPrevColorHr, 6 uCurrColorHr, 7 uOutputColor, 8 g_bandPackOut
    m_s4HrDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, C_TEX, S_IMG, S_IMG, C_TEX, S_IMG, S_IMG, S_BUF
    });
}

void UpwaysDeckEngine::allocateDescriptorSets() {
    std::array<VkDescriptorPoolSize, 3> poolSizes = { {
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128u },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 480u },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32u }
    } };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 64u;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysDeckEngine: Failed to create descriptor pool!");
    }

    std::vector<VkDescriptorSetLayout> layouts;
    layouts.reserve(52u);
    layouts.push_back(m_prepDescLayout);
    layouts.push_back(m_prepDescLayout);
    for (uint32_t i = 0u; i < 2u * NUM_PW_LAYERS; ++i) layouts.push_back(m_pwDescLayout);
    for (uint32_t i = 0u; i < 2u * NUM_DW_LAYERS; ++i) layouts.push_back(m_dwDescLayout);
    for (uint32_t i = 0u; i < 4u; ++i) layouts.push_back(m_l0ResDescLayout);
    for (uint32_t i = 0u; i < 4u; ++i) layouts.push_back(m_s4HrDescLayout);

    std::vector<VkDescriptorSet> sets(layouts.size(), VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descriptorPool;
    allocInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysDeckEngine: Failed to allocate descriptor sets!");
    }

    size_t idx = 0u;
    m_prepDescSets[0] = sets[idx++];
    m_prepDescSets[1] = sets[idx++];
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t p = 0u; p < NUM_PW_LAYERS; ++p) m_pwDescSets[c][p] = sets[idx++];
    }
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t d = 0u; d < NUM_DW_LAYERS; ++d) m_dwDescSets[c][d] = sets[idx++];
    }
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t pack = 0u; pack < 2u; ++pack) m_l0ResDescSets[c][pack] = sets[idx++];
    }
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t pack = 0u; pack < 2u; ++pack) m_s4HrDescSets[c][pack] = sets[idx++];
    }
}

void UpwaysDeckEngine::updateDescriptors(
    VkImageView mlIrradianceView,
    VkImageView mlPrimaryGuideView,
    VkImageView mlSurfaceMvView,
    VkImageView mlDiffHitDistView,
    VkImageView mlSpecVmvView,
    VkImageView mlSkipCompactView
) {
    m_cachedMlIrradianceView = mlIrradianceView;
    m_cachedMlPrimaryGuideView = mlPrimaryGuideView;
    m_cachedMlSurfaceMvView = mlSurfaceMvView;
    m_cachedMlDiffHitDistView = mlDiffHitDistView;
    m_cachedMlSpecVmvView = mlSpecVmvView;
    m_cachedMlSkipCompactView = mlSkipCompactView;

    refreshDescriptors();
}

void UpwaysDeckEngine::setBandPackTargets(
    VkBuffer slot0Buffer,
    VkDeviceSize slot0Size,
    VkBuffer slot1Buffer,
    VkDeviceSize slot1Size
) {
    const VkBuffer s1Buf = (slot1Buffer != VK_NULL_HANDLE) ? slot1Buffer : slot0Buffer;
    const VkDeviceSize s1Sz = (slot1Buffer != VK_NULL_HANDLE) ? slot1Size : slot0Size;
    if (m_bandPackBuf[0] == slot0Buffer &&
        m_bandPackSize[0] == slot0Size &&
        m_bandPackBuf[1] == s1Buf &&
        m_bandPackSize[1] == s1Sz) {
        return;
    }
    if (m_bandPackBuf[0] != VK_NULL_HANDLE && m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    m_bandPackBuf[0] = slot0Buffer;
    m_bandPackSize[0] = slot0Size;
    m_bandPackBuf[1] = s1Buf;
    m_bandPackSize[1] = s1Sz;
    refreshDescriptors();
}

void UpwaysDeckEngine::refreshDescriptors() {
    if (m_descriptorPool == VK_NULL_HANDLE || !m_outputImage) {
        return;
    }

    const VkImageView irrView = (m_cachedMlIrradianceView != VK_NULL_HANDLE)
        ? m_cachedMlIrradianceView : m_dummyRg32uiImage->getImageView();
    const VkImageView primView = (m_cachedMlPrimaryGuideView != VK_NULL_HANDLE)
        ? m_cachedMlPrimaryGuideView : m_dummyRgba32uiImage->getImageView();
    const VkImageView surfMvView = (m_cachedMlSurfaceMvView != VK_NULL_HANDLE)
        ? m_cachedMlSurfaceMvView : m_dummyR32uiImage->getImageView();
    const VkImageView diffHitDistView = (m_cachedMlDiffHitDistView != VK_NULL_HANDLE)
        ? m_cachedMlDiffHitDistView : m_dummyR8Image->getImageView();
    const VkImageView specVmvView = (m_cachedMlSpecVmvView != VK_NULL_HANDLE)
        ? m_cachedMlSpecVmvView : m_dummyRg32uiImage->getImageView();
    const VkImageView skipCompactView = (m_cachedMlSkipCompactView != VK_NULL_HANDLE)
        ? m_cachedMlSkipCompactView : m_dummyR32uiImage->getImageView();

    std::vector<VkWriteDescriptorSet> writes;
    std::deque<VkDescriptorImageInfo> imgs;
    std::deque<VkDescriptorBufferInfo> bufs;

    auto addImgView = [&](VkDescriptorSet ds, uint32_t b, VkImageView view) {
        imgs.push_back({ VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imgs.back(), nullptr, nullptr
        });
    };
    auto addImg = [&](VkDescriptorSet ds, uint32_t b, const Image* im) {
        addImgView(ds, b, im->getImageView());
    };
    auto addTex = [&](VkDescriptorSet ds, uint32_t b, const Image* im) {
        imgs.push_back({ m_linearSampler, im->getImageView(), VK_IMAGE_LAYOUT_GENERAL });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0u, 1u,
            VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imgs.back(), nullptr, nullptr
        });
    };
    auto addBufRaw = [&](VkDescriptorSet ds, uint32_t b, VkBuffer buf, VkDeviceSize sz) {
        bufs.push_back({ buf, 0u, sz });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs.back(), nullptr
        });
    };
    auto addBuf = [&](VkDescriptorSet ds, uint32_t b, const Buffer* buf) {
        bufs.push_back(bufInfo(buf));
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, b, 0u, 1u,
            VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufs.back(), nullptr
        });
    };

    for (uint32_t curr = 0u; curr < 2u; ++curr) {
        const uint32_t prev = 1u - curr;

        // Stage 0 Prep
        VkDescriptorSet pds = m_prepDescSets[curr];
        addImgView(pds, 0u, irrView);
        addImgView(pds, 1u, primView);
        addImgView(pds, 2u, surfMvView);
        addImgView(pds, 3u, diffHitDistView);
        addImgView(pds, 4u, specVmvView);
        addImgView(pds, 5u, skipCompactView);
        addTex(pds, 6u, m_accDiffL0[prev].get());
        addTex(pds, 7u, m_accSpecL0[prev].get());
        addImg(pds, 8u, m_geomL0[prev].get());
        addBuf(pds, 9u, m_w32Buf.get());
        addImg(pds, 10u, m_l0Pack0.get());
        addImg(pds, 11u, m_l0Pack1.get());
        addImg(pds, 12u, m_dzDnL0.get());
        addImg(pds, 13u, m_geomL0[curr].get());
        addImg(pds, 14u, m_lrMeta.get());
        addBuf(pds, 15u, m_fineL1.get());
        addBuf(pds, 16u, m_featInL2.get());
        addBuf(pds, 17u, m_skipCoarseL2.get());
        addImg(pds, 18u, m_mvValL2.get());

        auto bindPw = [&](uint32_t idx, const Buffer* inI8, const Buffer* inF16a, const Buffer* inF16b,
                          const Buffer* res, const Buffer* outF16, const Buffer* outI8) {
            VkDescriptorSet ds = m_pwDescSets[curr][idx];
            addBuf(ds, 0u, inI8);
            addBuf(ds, 1u, inF16a);
            addBuf(ds, 2u, inF16b);
            addBuf(ds, 3u, res);
            addBuf(ds, 4u, m_skipCoarseL2.get());
            addImg(ds, 5u, m_mvValL2.get());
            addBuf(ds, 6u, m_w8Buf.get());
            addBuf(ds, 7u, m_w32Buf.get());
            addBuf(ds, 8u, outF16);
            addBuf(ds, 9u, outI8);
        };
        auto bindDw = [&](uint32_t idx, const Buffer* inF16, const Buffer* addF16,
                          const Buffer* upOut, const Buffer* outF16, const Buffer* outI8) {
            VkDescriptorSet ds = m_dwDescSets[curr][idx];
            addBuf(ds, 0u, inF16);
            addBuf(ds, 1u, addF16);
            addBuf(ds, 2u, m_w32Buf.get());
            addBuf(ds, 3u, upOut);
            addBuf(ds, 4u, outF16);
            addBuf(ds, 5u, outI8);
        };

        bindPw(0u,  m_featInL2.get(), m_actA.get(),         m_actA.get(),         m_actA.get(), m_actB.get(),        m_actE.get());
        bindDw(0u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actC.get(), m_actE.get());
        bindPw(1u,  m_featInL2.get(), m_actC.get(),         m_latL3[prev].get(),  m_actA.get(), m_actB.get(),        m_actE.get());
        bindDw(1u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actD.get(), m_actE.get());
        bindPw(2u,  m_featInL2.get(), m_actD.get(),         m_actA.get(),         m_actA.get(), m_actA.get(),        m_actE.get());
        // blk0 (actA -> actB I8 -> actE I8 -> actF F16)
        bindDw(2u,  m_actA.get(),     m_actA.get(),         m_actA.get(),         m_actC.get(), m_actB.get());
        bindPw(3u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actC.get(),        m_actE.get());
        bindPw(4u,  m_actE.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actF.get(),        m_actB.get());
        // blk1 (actF -> actB I8 -> actE I8 -> actA F16)
        bindDw(3u,  m_actF.get(),     m_actA.get(),         m_actA.get(),         m_actC.get(), m_actB.get());
        bindPw(5u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actC.get(),        m_actE.get());
        bindPw(6u,  m_actE.get(),     m_actA.get(),         m_actA.get(),         m_actF.get(), m_actA.get(),        m_actB.get());
        // blk2 (actA -> actB I8 -> actE I8 -> actF F16)
        bindDw(4u,  m_actA.get(),     m_actA.get(),         m_actA.get(),         m_actC.get(), m_actB.get());
        bindPw(7u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actC.get(),        m_actE.get());
        bindPw(8u,  m_actE.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actF.get(),        m_actB.get());
        // bot_l3_blk (actF + actD -> actA x_up & actB I8 -> actE I8 -> m_latL3[curr])
        bindDw(5u,  m_actF.get(),     m_actD.get(),         m_actA.get(),         m_actC.get(), m_actB.get());
        bindPw(9u,  m_actB.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_actC.get(),        m_actE.get());
        bindPw(10u, m_actE.get(),     m_actA.get(),         m_actA.get(),         m_actA.get(), m_latL3[curr].get(), m_actB.get());
        // dec_l2_pw -> dec_l2_dw -> dec_coarse_l2 + dec_head_l1
        bindPw(11u, m_featInL2.get(), m_latL3[curr].get(),  m_actC.get(),         m_actA.get(), m_actA.get(),        m_actE.get());
        bindDw(6u,  m_actA.get(),     m_actA.get(),         m_actA.get(),         m_actB.get(), m_actE.get());
        bindPw(12u, m_featInL2.get(), m_actB.get(),         m_actA.get(),         m_actA.get(), m_actC.get(),        m_actE.get());
        bindPw(13u, m_featInL2.get(), m_actB.get(),         m_fineL1.get(),       m_actA.get(), m_actD.get(),        m_actE.get());

        for (uint32_t packSlot = 0u; packSlot < 2u; ++packSlot) {
            const VkBuffer packBuf = (m_bandPackBuf[packSlot] != VK_NULL_HANDLE)
                ? m_bandPackBuf[packSlot] : m_dummyBandPackBuffer->getBuffer();
            const VkDeviceSize packSz = (m_bandPackBuf[packSlot] != VK_NULL_HANDLE)
                ? std::max<VkDeviceSize>(m_bandPackSize[packSlot], 256ULL)
                : m_dummyBandPackBuffer->getSize();

            // L0 Resolve
            VkDescriptorSet l0ds = m_l0ResDescSets[curr][packSlot];
            addBuf(l0ds, 0u, m_actC.get());
            addBuf(l0ds, 1u, m_actD.get());
            addBuf(l0ds, 2u, m_w32Buf.get());
            addImg(l0ds, 3u, m_l0Pack0.get());
            addImg(l0ds, 4u, m_l0Pack1.get());
            addImg(l0ds, 5u, m_dzDnL0.get());
            addImg(l0ds, 6u, m_lrMeta.get());
            addImg(l0ds, 7u, m_accDiffL0[curr].get());
            addImg(l0ds, 8u, m_accSpecL0[curr].get());
            addImg(l0ds, 9u, m_cleanRadLr.get());
            addBuf(l0ds, 10u, m_srGuide.get());
            addImg(l0ds, 11u, m_outputImage.get());
            addBufRaw(l0ds, 12u, packBuf, packSz);

            // Stage 4 HR Resolve (dual write to m_colorHr[curr] + m_outputImage + optional bandPackOut)
            VkDescriptorSet s4ds = m_s4HrDescSets[curr][packSlot];
            addBuf(s4ds, 0u, m_w32Buf.get());
            addBuf(s4ds, 1u, m_srGuide.get());
            addTex(s4ds, 2u, m_cleanRadLr.get());
            addImg(s4ds, 3u, m_lrMeta.get());
            addImg(s4ds, 4u, m_geomL0[curr].get());
            addTex(s4ds, 5u, m_colorHr[prev].get());
            addImg(s4ds, 6u, m_colorHr[curr].get());
            addImg(s4ds, 7u, m_outputImage.get());
            addBufRaw(s4ds, 8u, packBuf, packSz);
        }
    }

    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

VkShaderModule UpwaysDeckEngine::createShaderModule(const std::vector<char>& code) {
    if (code.empty()) {
        throw std::runtime_error("UpwaysDeckEngine: Empty SPIR-V shader binary provided!");
    }
    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysDeckEngine: Failed to create VkShaderModule!");
    }
    return mod;
}

void UpwaysDeckEngine::createPipelines(
    const std::vector<char>& prepSpv,
    const std::vector<char>& pwSpv,
    const std::vector<char>& dwSpv,
    const std::vector<char>& l0ResolveSpv,
    const std::vector<char>& s4HrResolveSpv
) {
    const auto tCompileStart = std::chrono::steady_clock::now();

    auto createPipeLayout = [this](VkDescriptorSetLayout dsl) {
        VkPushConstantRange pcRange{ VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(V6PushConstants) };
        VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        plInfo.setLayoutCount = 1u;
        plInfo.pSetLayouts = &dsl;
        plInfo.pushConstantRangeCount = 1u;
        plInfo.pPushConstantRanges = &pcRange;

        VkPipelineLayout layout = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &layout) != VK_SUCCESS) {
            throw std::runtime_error("UpwaysDeckEngine: Failed to create pipeline layout!");
        }
        return layout;
    };

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_physDevice, &props);

    std::filesystem::path cacheDir;
    std::filesystem::path cachePath;
    if (const char* xdgCache = std::getenv("XDG_CACHE_HOME"); xdgCache && xdgCache[0] != '\0') {
        cacheDir = std::filesystem::path(xdgCache) / "pathways";
    } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
        cacheDir = std::filesystem::path(home) / ".cache" / "pathways";
    } else if (const char* localAppData = std::getenv("LOCALAPPDATA"); localAppData && localAppData[0] != '\0') {
        cacheDir = std::filesystem::path(localAppData) / "pathways";
    }
    if (!cacheDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        if (!ec) {
            cachePath = cacheDir / std::format(
                "upways_deck_v2_vk_pipeline_cache_{:04x}_{:04x}.bin",
                props.vendorID, props.deviceID
            );
        }
    }

    std::vector<uint8_t> initialCacheData;
    if (!cachePath.empty()) {
        std::ifstream f(cachePath, std::ios::binary | std::ios::ate);
        if (f.is_open()) {
            const std::streamsize sz = f.tellg();
            if (sz > 0) {
                initialCacheData.resize(static_cast<size_t>(sz));
                f.seekg(0, std::ios::beg);
                if (!f.read(reinterpret_cast<char*>(initialCacheData.data()), sz)) {
                    initialCacheData.clear();
                }
            }
        }
    }

    VkPipelineCacheCreateInfo cacheInfo{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    cacheInfo.initialDataSize = initialCacheData.size();
    cacheInfo.pInitialData = initialCacheData.empty() ? nullptr : initialCacheData.data();
    if (vkCreatePipelineCache(m_device, &cacheInfo, nullptr, &m_pipelineCache) != VK_SUCCESS) {
        m_pipelineCache = VK_NULL_HANDLE;
    }

    m_prepPipeLayout  = createPipeLayout(m_prepDescLayout);
    m_pwPipeLayout    = createPipeLayout(m_pwDescLayout);
    m_dwPipeLayout    = createPipeLayout(m_dwDescLayout);
    m_l0ResPipeLayout = createPipeLayout(m_l0ResDescLayout);
    m_s4HrPipeLayout  = createPipeLayout(m_s4HrDescLayout);

    VkShaderModule prepMod = createShaderModule(prepSpv);
    VkShaderModule pwMod   = createShaderModule(pwSpv);
    VkShaderModule dwMod   = createShaderModule(dwSpv);
    VkShaderModule l0Mod   = createShaderModule(l0ResolveSpv);
    VkShaderModule s4Mod   = createShaderModule(s4HrResolveSpv);

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup32Info{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    subgroup32Info.requiredSubgroupSize = 32u;

    auto createComputePipe = [this, &subgroup32Info](
        VkShaderModule mod,
        VkPipelineLayout layout,
        bool forceWave32,
        bool requireFullSubgroups,
        const std::vector<uint32_t>& specVals
    ) {
        std::vector<VkSpecializationMapEntry> mapEntries(specVals.size());
        for (uint32_t i = 0u; i < specVals.size(); ++i) {
            mapEntries[i] = { i, i * static_cast<uint32_t>(sizeof(uint32_t)), sizeof(uint32_t) };
        }
        VkSpecializationInfo specInfo{};
        specInfo.mapEntryCount = static_cast<uint32_t>(mapEntries.size());
        specInfo.pMapEntries = mapEntries.data();
        specInfo.dataSize = specVals.size() * sizeof(uint32_t);
        specInfo.pData = specVals.data();

        VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stageInfo.module = mod;
        stageInfo.pName = "main";
        stageInfo.pSpecializationInfo = specVals.empty() ? nullptr : &specInfo;

        if (forceWave32 && m_canRequireWave32) {
            stageInfo.pNext = &subgroup32Info;
            if (requireFullSubgroups && m_hasComputeFullSubgroups) {
                stageInfo.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
        }

        VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        pipeInfo.stage = stageInfo;
        pipeInfo.layout = layout;

        VkPipeline outPipe = VK_NULL_HANDLE;
        if (vkCreateComputePipelines(m_device, m_pipelineCache, 1u, &pipeInfo, nullptr, &outPipe) != VK_SUCCESS) {
            throw std::runtime_error("UpwaysDeckEngine: Failed to create compute pipeline!");
        }
        return outPipe;
    };

    try {
        m_prepPipeline = createComputePipe(prepMod, m_prepPipeLayout, true, false, { m_useSubgroupQuadPrep ? 1u : 0u });
        for (size_t i = 0u; i < NUM_PW_LAYERS; ++i) {
            const auto& sp = m_pwSpecs[i];
            m_pwPipelines[i] = createComputePipe(pwMod, m_pwPipeLayout, true, true,
                { sp.inC, sp.outC, sp.actMode, sp.inMode, sp.outMode, sp.c0, sp.c1Stride });
        }
        for (size_t i = 0u; i < NUM_DW_LAYERS; ++i) {
            const auto& sp = m_dwSpecs[i];
            m_dwPipelines[i] = createComputePipe(dwMod, m_dwPipeLayout, false, false,
                { sp.channels, sp.dwC, sp.dilation, sp.upAdd, sp.outInt8 });
        }
        m_l0ResPipeline = createComputePipe(l0Mod, m_l0ResPipeLayout, false, false, {});
        // SPEC_SINGLE_HR_WRITE = 0 so Stage 4 writes both colorHr[curr] and uOutputColor (+ bandPackOut)
        m_s4HrPipeline  = createComputePipe(s4Mod, m_s4HrPipeLayout, false, false, { 0u });
    } catch (...) {
        vkDestroyShaderModule(m_device, prepMod, nullptr);
        vkDestroyShaderModule(m_device, pwMod, nullptr);
        vkDestroyShaderModule(m_device, dwMod, nullptr);
        vkDestroyShaderModule(m_device, l0Mod, nullptr);
        vkDestroyShaderModule(m_device, s4Mod, nullptr);
        throw;
    }

    vkDestroyShaderModule(m_device, prepMod, nullptr);
    vkDestroyShaderModule(m_device, pwMod, nullptr);
    vkDestroyShaderModule(m_device, dwMod, nullptr);
    vkDestroyShaderModule(m_device, l0Mod, nullptr);
    vkDestroyShaderModule(m_device, s4Mod, nullptr);

    if (m_pipelineCache != VK_NULL_HANDLE && !cachePath.empty()) {
        size_t cacheBytes = 0u;
        if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, nullptr) == VK_SUCCESS && cacheBytes > 0u) {
            std::vector<uint8_t> outCache(cacheBytes);
            if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, outCache.data()) == VK_SUCCESS) {
                std::filesystem::path tmpPath = cacheDir / std::format(
                    "upways_deck_v2_vk_pipeline_cache_{:04x}_{:04x}.tmp.{}",
                    props.vendorID,
                    props.deviceID,
                    static_cast<unsigned long>(std::chrono::steady_clock::now().time_since_epoch().count())
                );
                std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
                if (out.is_open()) {
                    out.write(reinterpret_cast<const char*>(outCache.data()), static_cast<std::streamsize>(cacheBytes));
                    out.close();
                    std::error_code ec;
                    std::filesystem::rename(tmpPath, cachePath, ec);
                    if (ec) {
                        std::filesystem::remove(tmpPath, ec);
                    }
                }
            }
        }
    }

    const double compileMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - tCompileStart
    ).count();
    Logger::info(
        "Upways-Deck Lite compiled 24 DP4a compute pipelines in {:.1f} ms (disk cache: {}).",
        compileMs,
        cachePath.empty() ? "none" : cachePath.filename().string()
    );
}

void UpwaysDeckEngine::resize(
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
    const uint32_t newOutFullH = (outputFullHeight > 0u) ? std::max(outputFullHeight, newOutH) : newOutH;

    const bool lrChanged = (newInW != m_inputWidth || newInH != m_inputHeight);
    const bool hrChanged = (newOutW != m_outputWidth || newOutH != m_outputHeight || newOutFullH != m_outputFullHeight);

    m_enableSuperRes = enableSuperRes;
    if (!lrChanged && !hrChanged) {
        return;
    }

    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }

    if (lrChanged) {
        m_inputWidth = newInW;
        m_inputHeight = newInH;
        initRenderResources(1u << (m_pingPongIndex & 1u));
        m_historyValid = false;
    }
    if (hrChanged) {
        m_outputWidth = newOutW;
        m_outputHeight = newOutH;
        m_outputFullHeight = newOutFullH;
        initDisplayResources();
        m_historyValid = false;
    }
    refreshDescriptors();
}

void UpwaysDeckEngine::collectQueryResults(uint32_t targetSlot, bool waitForResult) {
    if (m_queryPool == VK_NULL_HANDLE || targetSlot >= MAX_QUERY_SLOTS) {
        return;
    }
    if (!m_querySlotSubmitted[targetSlot]) {
        return;
    }

    std::array<uint64_t, QUERIES_PER_SLOT> timestamps{};
    const uint32_t firstQuery = targetSlot * QUERIES_PER_SLOT;
    const VkQueryResultFlags flags = waitForResult
        ? (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)
        : VK_QUERY_RESULT_64_BIT;

    const VkResult res = vkGetQueryPoolResults(
        m_device,
        m_queryPool,
        firstQuery,
        QUERIES_PER_SLOT,
        sizeof(timestamps),
        timestamps.data(),
        sizeof(uint64_t),
        flags
    );
    if (res != VK_SUCCESS) {
        return;
    }

    m_querySlotSubmitted[targetSlot] = false;
    const double toMs = static_cast<double>(m_timestampPeriodNs) * 1e-6;
    const uint64_t t0 = timestamps[0];
    const uint64_t t1 = timestamps[1];
    const uint64_t t2 = timestamps[2];
    const uint64_t t3 = timestamps[3];
    const uint64_t t4 = timestamps[4];

    m_lastTimings.prepMs     = (t1 > t0) ? static_cast<double>(t1 - t0) * toMs : 0.0;
    m_lastTimings.denoiserMs = (t2 > t1) ? static_cast<double>(t2 - t1) * toMs : 0.0;
    m_lastTimings.upscalerMs = (t3 > t2) ? static_cast<double>(t3 - t2) * toMs : 0.0;
    m_lastTimings.resolveMs  = (t4 > t3) ? static_cast<double>(t4 - t3) * toMs : 0.0;
    m_lastTimings.totalMs    = (t4 > t0) ? static_cast<double>(t4 - t0) * toMs : 0.0;
    m_lastTimings.valid      = true;
}

void UpwaysDeckEngine::recordFrame(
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
    (void)zeroResidualMode;
    (void)exposureScale;
    if (!isInitialized()) {
        return;
    }

    collectQueryResults(m_querySlot, true);
    collectQueryResults(1u - m_querySlot, false);

    ensureActiveSlotSized();
    transitionInitialLayouts(cmd);

    const uint32_t curr = m_pingPongIndex & 1u;
    const bool doReset = resetHistory || !m_historyValid;
    const bool runSuperRes =
        (m_enableSuperRes || m_inputWidth != m_outputWidth || m_inputHeight != m_outputHeight) &&
        !coupledWithExternalUpscaler;

    const bool useFusedPack = band.fusedBandPack;
    const uint32_t packSlot = useFusedPack ? (band.bandPackSlot & 1u) : 0u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputHeight;

    V6PushConstants basePc{};
    basePc.lrWidth = m_inputWidth;
    basePc.lrHeight = m_inputHeight;
    basePc.hrWidth = m_outputWidth;
    basePc.hrHeight = m_outputHeight;
    basePc.jitterX = jitter.x;
    basePc.jitterY = jitter.y;
    basePc.frameIndex = frameIndex;
    basePc.flags = 0u;
    if (doReset) basePc.flags |= UPWAYS_V6_FLAG_RESET_HISTORY;
    if (runSuperRes) basePc.flags |= UPWAYS_V6_FLAG_ENABLE_SUPERRES;
    if (useFusedPack) basePc.flags |= UPWAYS_V6_FLAG_FUSED_BAND_PACK;
    basePc.bandLrY0 = band.bandLrY0;
    basePc.bandHrY0 = band.bandHrY0;
    basePc.fullLrHeight = fullLrH;
    basePc.fullHrHeight = fullHrH;
    basePc.keepHrYStart = band.keepHrYStart;
    basePc.keepHrYEnd = (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight;
    basePc.prevToCurrViewQuat = cameraMotion.prevToCurrViewQuat;
    basePc.currToPrevTransView = cameraMotion.currToPrevTransView;
    basePc.camMotionParams = cameraMotion.camMotionParams;

    const uint32_t qSlot = m_querySlot;
    const uint32_t qBase = qSlot * QUERIES_PER_SLOT;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, QUERIES_PER_SLOT);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 0u);
    }

    auto dispatchRaw = [&](
        VkPipeline pipe,
        VkPipelineLayout layout,
        VkDescriptorSet set,
        uint32_t inW, uint32_t inH,
        uint32_t outW, uint32_t outH,
        uint32_t gx, uint32_t gy,
        uint32_t off0, uint32_t off1,
        uint32_t bLr, uint32_t bHr
    ) {
        V6PushConstants pc = basePc;
        pc.inW = inW;
        pc.inH = inH;
        pc.outW = outW;
        pc.outH = outH;
        pc.off0 = off0;
        pc.off1 = off1;
        pc.bandLrY0 = bLr;
        pc.bandHrY0 = bHr;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set, 0u, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(V6PushConstants), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    };

    auto dispatchPw = [&](size_t idx, uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH, bool barrier = true) {
        const auto& sp = m_pwSpecs[idx];
        dispatchRaw(
            m_pwPipelines[idx], m_pwPipeLayout, m_pwDescSets[curr][idx],
            inW, inH, outW, outH,
            divCeil(outW, 32u), divCeil(outH, 2u),
            sp.w8Off, sp.sbV4Off, static_cast<uint32_t>(idx), sp.outPwIdx
        );
        if (barrier) emitComputeBarrier(cmd);
    };

    auto dispatchDw = [&](size_t idx, uint32_t inW, uint32_t inH, uint32_t outW, uint32_t outH) {
        const auto& sp = m_dwSpecs[idx];
        dispatchRaw(
            m_dwPipelines[idx], m_dwPipeLayout, m_dwDescSets[curr][idx],
            inW, inH, outW, outH,
            divCeil(outW, 16u), divCeil(outH, 8u),
            sp.wV4Off, sp.bV4Off, sp.targetPwIdx, 0u
        );
        emitComputeBarrier(cmd);
    };

    // Stage 0: Single-Pass Wave32 Subgroup + LDS Prep (off1=1u: full-res LR uMlSpecVmv in Pathways)
    dispatchRaw(
        m_prepPipeline, m_prepPipeLayout, m_prepDescSets[curr],
        m_w1, m_h1, m_w2, m_h2,
        divCeil(m_inputWidth, 16u), divCeil(m_inputHeight, 8u),
        0u, 1u, band.bandLrY0, band.bandHrY0
    );
    emitComputeBarrier(cmd);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
    }

    // Stage 1: Shared Multi-Scale Encoder (L2 -> L3)
    dispatchPw(0u, m_w2, m_h2, m_w2, m_h2);
    dispatchDw(0u, m_w2, m_h2, m_w2, m_h2);
    dispatchPw(1u, m_w2, m_h2, m_w3, m_h3);
    dispatchDw(1u, m_w3, m_h3, m_w3, m_h3);

    // Stage 2: Lite ConvNeXt / FasterNet Bottleneck (L3 -> L4 -> L3)
    dispatchPw(2u,  m_w3, m_h3, m_w4, m_h4);
    dispatchDw(2u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(3u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(4u,  m_w4, m_h4, m_w4, m_h4);
    dispatchDw(3u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(5u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(6u,  m_w4, m_h4, m_w4, m_h4);
    dispatchDw(4u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(7u,  m_w4, m_h4, m_w4, m_h4);
    dispatchPw(8u,  m_w4, m_h4, m_w4, m_h4);
    dispatchDw(5u,  m_w4, m_h4, m_w3, m_h3);
    dispatchPw(9u,  m_w3, m_h3, m_w3, m_h3);
    dispatchPw(10u, m_w3, m_h3, m_w3, m_h3);

    // Stage 3a: Decoder (L3 -> L2 -> L1; pw12 & pw13 run in parallel!)
    dispatchPw(11u, m_w3, m_h3, m_w2, m_h2);
    dispatchDw(6u,  m_w2, m_h2, m_w2, m_h2);
    dispatchPw(12u, m_w2, m_h2, m_w2, m_h2, false);
    dispatchPw(13u, m_w2, m_h2, m_w1, m_h1, true);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2u);
    }

    // Stage 3b: L0 Pure-ML Resolve (36->16->12 MLP + 1/N temporal recurrence)
    dispatchRaw(
        m_l0ResPipeline, m_l0ResPipeLayout, m_l0ResDescSets[curr][packSlot],
        m_w2, m_h2, m_w1, m_h1,
        divCeil(m_inputWidth, 16u), divCeil(m_inputHeight, 8u),
        0u, 0u, band.bandLrY0, band.bandHrY0
    );

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3u);
    }

    if (runSuperRes) {
        emitComputeBarrier(cmd);
        // Stage 4: 9-Tap Oriented-Gaussian HR Super-Resolver
        dispatchRaw(
            m_s4HrPipeline, m_s4HrPipeLayout, m_s4HrDescSets[curr][packSlot],
            m_inputWidth, m_inputHeight, m_outputWidth, m_outputHeight,
            divCeil(m_outputWidth, 16u), divCeil(m_outputHeight, 8u),
            0u, 0u, band.bandLrY0, band.bandHrY0
        );
    }

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 4u);
    }

    emitComputeBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT
    );

    if (m_queryPool != VK_NULL_HANDLE) {
        m_querySlotSubmitted[qSlot] = true;
        m_querySlot = (qSlot + 1u) % MAX_QUERY_SLOTS;
    }

    m_pingPongIndex = 1u - curr;
    m_historyValid = true;
}

} // namespace pathways
