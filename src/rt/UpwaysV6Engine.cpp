#include "rt/UpwaysV6Engine.hpp"

#include "core/Logger.hpp"
#include "rt/upways_v6_weights.hpp"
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

constexpr uint32_t UPWAYS_V6_FLAG_RESET_HISTORY   = 1u;
constexpr uint32_t UPWAYS_V6_FLAG_ENABLE_SUPERRES = 2u;
constexpr uint32_t UPWAYS_V6_FLAG_TWO_STEP_MID    = 4u;
constexpr uint32_t UPWAYS_V6_FLAG_FUSED_BAND_PACK = 8u;

struct alignas(16) V6PushConstants {
    uint32_t  lrWidth = 0u;
    uint32_t  lrHeight = 0u;
    uint32_t  hrWidth = 0u;
    uint32_t  hrHeight = 0u;
    float     jitterX = 0.0f;
    float     jitterY = 0.0f;
    uint32_t  frameIndex = 0u;
    uint32_t  flags = 0u;
    uint32_t  inW = 0u;
    uint32_t  inH = 0u;
    uint32_t  outW = 0u;
    uint32_t  outH = 0u;
    uint32_t  off0 = 0u;
    uint32_t  off1 = 0u;
    uint32_t  bandLrY0 = 0u;
    uint32_t  bandHrY0 = 0u;
    uint32_t  fullLrHeight = 0u;
    uint32_t  fullHrHeight = 0u;
    uint32_t  keepHrYStart = 0u;
    uint32_t  keepHrYEnd = 0u;
    glm::vec4 prevToCurrViewQuat{ 0.0f, 0.0f, 0.0f, 1.0f };
    glm::vec4 currToPrevTransView{ 0.0f, 0.0f, 0.0f, 0.5f };
    glm::vec4 camMotionParams{ 1.0f, 0.0f, 0.0f, 0.0f };
};
static_assert(sizeof(V6PushConstants) == 128, "V6PushConstants must be 128 bytes");

constexpr uint32_t divCeil(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

uint16_t floatToHalf(float value) noexcept {
    uint32_t f = 0u;
    std::memcpy(&f, &value, sizeof(f));
    const uint32_t sign = (f >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x7FFFFFu;
    if (((f >> 23) & 0xFFu) == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - exp;
        uint32_t sub = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfBit = 1u << (shift - 1);
        if (rem > halfBit || (rem == halfBit && (sub & 1u))) {
            ++sub;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    uint32_t hMant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (hMant & 1u))) {
        ++hMant;
        if (hMant >= 0x400u) {
            hMant = 0u;
            ++exp;
            if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | hMant);
}

float halfToFloat(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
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
        throw std::runtime_error("UpwaysV6Engine: Failed to create descriptor set layout!");
    }
    return dsl;
}

} // namespace

void UpwaysV6Engine::AdaLnTable::loadFromFp16Bytes(const uint8_t* ptr) {
    const uint16_t* h = reinterpret_cast<const uint16_t*>(ptr);
    size_t cur = 0u;
    for (float& v : fc1W) v = halfToFloat(h[cur++]);
    for (float& v : fc1B) v = halfToFloat(h[cur++]);
    for (float& v : fc2W) v = halfToFloat(h[cur++]);
    for (float& v : fc2B) v = halfToFloat(h[cur++]);
    for (float& v : blkBias) v = halfToFloat(h[cur++]);
}

std::vector<float> UpwaysV6Engine::AdaLnTable::evaluateMods(
    float t,
    float log2Sx,
    float log2Sy,
    float jx,
    float jy
) const {
    constexpr float kPi = 3.14159265358979323846f;
    float cv[16]{};
    cv[0]  = t;
    cv[1]  = std::sin(kPi * t);
    cv[2]  = std::cos(kPi * t);
    cv[3]  = std::sin(2.0f * kPi * t);
    cv[4]  = std::cos(2.0f * kPi * t);
    cv[5]  = log2Sx;
    cv[6]  = log2Sy;
    cv[7]  = std::cos(log2Sx);
    cv[8]  = std::cos(log2Sy);
    cv[9]  = jx;
    cv[10] = jy;
    cv[11] = jx * jx + jy * jy + 0.25f;
    cv[12] = std::cos(kPi * jx);
    cv[13] = std::cos(kPi * jy);
    cv[14] = 1.0f;
    cv[15] = 0.5f;

    float h[64]{};
    for (int r = 0; r < 64; ++r) {
        float acc = fc1B[r];
        for (int c = 0; c < 16; ++c) {
            acc += fc1W[r * 16 + c] * cv[c];
        }
        h[r] = acc / (1.0f + std::exp(-acc));
    }

    std::array<float, 1152> base{};
    for (int r = 0; r < 1152; ++r) {
        float acc = fc2B[r];
        for (int c = 0; c < 64; ++c) {
            acc += fc2W[r * 64 + c] * h[c];
        }
        base[r] = acc;
    }

    std::vector<float> out(2u * 1152u);
    for (size_t b = 0u; b < 2u; ++b) {
        for (size_t i = 0u; i < 1152u; ++i) {
            const float v = base[i] + blkBias[b * 1152u + i];
            out[b * 1152u + i] = halfToFloat(floatToHalf(v));
        }
    }
    return out;
}

UpwaysV6Engine::UpwaysV6Engine(
    VkDevice device,
    VkPhysicalDevice physicalDevice,
    VmaAllocator allocator,
    uint32_t inputWidth,
    uint32_t inputHeight,
    uint32_t outputWidth,
    uint32_t outputHeight,
    const std::vector<char>& prepSpv,
    const std::vector<char>& s1IllumSpv,
    const std::vector<char>& s2EncSpv,
    const std::vector<char>& s3SanaFlowSpv,
    const std::vector<char>& s2DecSpv,
    const std::vector<char>& s2HeadSpv,
    const std::vector<char>& l0ResolveSpv,
    const std::vector<char>& s4HrResolveSpv,
    const std::string& weightsPath,
    bool enableSuperRes,
    VkFormat imageFormat,
    UpwaysComputePrecision precision,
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
    , m_precision((precision == UpwaysComputePrecision::Int8) ? UpwaysComputePrecision::Int8 : UpwaysComputePrecision::Fp8)
    , m_imageFormat(VK_FORMAT_R16G16B16A16_SFLOAT)
    , m_dims(computeUpwaysV6Dims(m_inputWidth, m_inputHeight))
{
    if (precision == UpwaysComputePrecision::Fp16) {
        Logger::warn("UpwaysV6Engine: FP16 mode is not compiled in v6.1 shaders; using FP8 E4M3fn.");
    }
    if (imageFormat != VK_FORMAT_UNDEFINED && imageFormat != VK_FORMAT_R16G16B16A16_SFLOAT) {
        Logger::info("UpwaysV6Engine: normalizing output format to R16G16B16A16_SFLOAT to match rgba16f shader bindings.");
    }

    VkPhysicalDeviceVulkan13Features vk13Features{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES
    };
    VkPhysicalDeviceFeatures2 features2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    features2.pNext = &vk13Features;
    vkGetPhysicalDeviceFeatures2(m_physDevice, &features2);
    m_hasSubgroupSizeControl = (vk13Features.subgroupSizeControl == VK_TRUE);
    m_hasComputeFullSubgroups = (vk13Features.computeFullSubgroups == VK_TRUE);

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_physDevice, &props);
    m_timestampPeriodNs = (props.limits.timestampPeriod > 0.0f) ? props.limits.timestampPeriod : 1.0f;

    Logger::info(
        "Upways v6.2 GenSS-RT ({}) initializing: LR {}x{} -> HR {}x{} (SuperRes: {}, L1 {}x{}, L2 {}x{}, L3 {}x{}, S3ds={}, L4 {}x{}).",
        upwaysPrecisionDisplayName(m_precision),
        m_inputWidth, m_inputHeight,
        m_outputWidth, m_outputHeight,
        m_enableSuperRes ? "ON" : "OFF",
        m_dims.w1, m_dims.h1,
        m_dims.w2, m_dims.h2,
        m_dims.w3, m_dims.h3,
        m_dims.s3Downshift,
        m_dims.w4, m_dims.h4
    );

    VkSamplerCreateInfo samplerInfo{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(m_device, &samplerInfo, nullptr, &m_linearSampler) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV6Engine: Failed to create linear sampler!");
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        Logger::warn("UpwaysV6Engine: Failed to create timestamp query pool; per-pass profiling disabled.");
        m_queryPool = VK_NULL_HANDLE;
    }

    initWeights(weightsPath);
    initRenderResources(0x3u);
    initDisplayResources();
    createDescriptorSetLayouts();
    allocateDescriptorSets();
    refreshDescriptors();
    createPipelines(prepSpv, s1IllumSpv, s2EncSpv, s3SanaFlowSpv, s2DecSpv, s2HeadSpv, l0ResolveSpv, s4HrResolveSpv);

    Logger::info(
        "Upways v6.2 initialized ({} active params, {} B {} weights loaded).",
        upways_v6::ACTIVE_PARAMETER_COUNT,
        upways_v6::TOTAL_WEIGHT_BYTES,
        upwaysPrecisionDisplayName(m_precision)
    );
}

UpwaysV6Engine::~UpwaysV6Engine() {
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

    for (VkPipeline& p : m_prepPipelines) destroyPipe(p);
    for (VkPipeline& p : m_s1Pipelines) destroyPipe(p);
    for (VkPipeline& p : m_s2EncPipelines) destroyPipe(p);
    for (VkPipeline& p : m_s3FlowPipelines) destroyPipe(p);
    for (VkPipeline& p : m_s2DecPipelines) destroyPipe(p);
    destroyPipe(m_s2HeadPipeline);
    destroyPipe(m_l0ResPipeline);
    destroyPipe(m_s4HrPipeline);

    destroyPipeLayout(m_prepPipeLayout);
    destroyPipeLayout(m_s1PipeLayout);
    destroyPipeLayout(m_s2EncPipeLayout);
    destroyPipeLayout(m_s3FlowPipeLayout);
    destroyPipeLayout(m_s2DecPipeLayout);
    destroyPipeLayout(m_s2HeadPipeLayout);
    destroyPipeLayout(m_l0ResPipeLayout);
    destroyPipeLayout(m_s4HrPipeLayout);

    if (m_pipelineCache != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
    }
    if (m_descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_descriptorPool, nullptr);
    }
    destroyDescLayout(m_prepDescLayout);
    destroyDescLayout(m_s1DescLayout);
    destroyDescLayout(m_s2EncDescLayout);
    destroyDescLayout(m_s3FlowDescLayout);
    destroyDescLayout(m_s2DecDescLayout);
    destroyDescLayout(m_s2HeadDescLayout);
    destroyDescLayout(m_l0ResDescLayout);
    destroyDescLayout(m_s4HrDescLayout);

    if (m_linearSampler != VK_NULL_HANDLE) {
        vkDestroySampler(m_device, m_linearSampler, nullptr);
    }
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
    }
}

void UpwaysV6Engine::initWeights(const std::string& weightsPath) {
    const char* binName = (m_precision == UpwaysComputePrecision::Fp8)
        ? "upways_v6_weights_fp8.bin"
        : "upways_v6_weights_int8.bin";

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
        if (sz == static_cast<std::streamsize>(upways_v6::TOTAL_WEIGHT_BYTES)) {
            rawWeights.resize(upways_v6::TOTAL_WEIGHT_BYTES);
            f.seekg(0, std::ios::beg);
            if (f.read(reinterpret_cast<char*>(rawWeights.data()), sz)) {
                loadedFrom = candidate;
                break;
            }
            rawWeights.clear();
        } else {
            Logger::warn(
                "UpwaysV6Engine: ignoring '{}' (size {} != expected {} B).",
                candidate, static_cast<size_t>(sz), upways_v6::TOTAL_WEIGHT_BYTES
            );
        }
    }

    if (rawWeights.size() != upways_v6::TOTAL_WEIGHT_BYTES) {
        throw std::runtime_error(
            std::format(
                "UpwaysV6Engine: Could not locate valid {} ({} B). Ensure data/models/{} is deployed.",
                binName, upways_v6::TOTAL_WEIGHT_BYTES, binName
            )
        );
    }

    m_w8S1     = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S1_Q8,     upways_v6::S1_Q8_BYTES);
    m_w8S2Enc  = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S2ENC_Q8,  upways_v6::S2ENC_Q8_BYTES);
    m_w8S2Dec  = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S2DEC_Q8,  upways_v6::S2DEC_Q8_BYTES);
    m_w8S3     = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S3_Q8,     upways_v6::S3_Q8_BYTES);

    m_w32S1    = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S1_FP32,   upways_v6::S1_FP32_BYTES);
    m_w32S2Enc = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S2ENC_FP32, upways_v6::S2ENC_FP32_BYTES);
    m_w32S2Dec = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S2DEC_FP32, upways_v6::S2DEC_FP32_BYTES);
    m_w32S3    = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S3_FP32,   upways_v6::S3_FP32_BYTES);
    m_w32S4    = makeUploadSsbo(m_allocator, rawWeights.data() + upways_v6::BYTE_S4_FP32,   upways_v6::S4_FP32_BYTES);

    m_adaTable.loadFromFp16Bytes(rawWeights.data() + upways_v6::BYTE_ADALN_FP16);

    Logger::info(
        "UpwaysV6Engine loaded {} B {} weights from '{}'.",
        rawWeights.size(), upwaysPrecisionDisplayName(m_precision), loadedFrom
    );
}

void UpwaysV6Engine::initRenderResources(uint32_t slotMask) {
    m_dims = computeUpwaysV6Dims(m_inputWidth, m_inputHeight);

    constexpr VkImageUsageFlags kStorageUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    constexpr VkImageUsageFlags kStorageOnlyUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    for (uint32_t s = 0; s < 2u; ++s) {
        if ((slotMask & (1u << s)) == 0u) {
            continue;
        }
        m_accDiffL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
        );
        m_accSpecL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
        );
        m_geomL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R32_UINT, kStorageOnlyUsage
        );
        m_momentsL0[s] = std::make_unique<Image>(
            m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
        );
        m_slotWidth[s] = m_inputWidth;
        m_slotHeight[s] = m_inputHeight;
        m_lrSlotTransitioned[s] = false;
    }

    m_remodL0 = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R32G32B32A32_UINT, kStorageOnlyUsage
    );
    m_geomL1 = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w1, m_dims.h1, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_mvValL1 = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w1, m_dims.h1, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_geomL2 = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w2, m_dims.h2, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_cleanRadLr = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_lrMeta = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R32G32_UINT, kStorageOnlyUsage
    );

    const VkDeviceSize n0 = static_cast<VkDeviceSize>(m_dims.w0) * m_dims.h0;
    const VkDeviceSize n1 = static_cast<VkDeviceSize>(m_dims.w1) * m_dims.h1;
    const VkDeviceSize n2 = static_cast<VkDeviceSize>(m_dims.w2) * m_dims.h2;
    const VkDeviceSize n3 = static_cast<VkDeviceSize>(m_dims.w3) * m_dims.h3;
    const VkDeviceSize n4 = static_cast<VkDeviceSize>(m_dims.w4) * m_dims.h4;

    const VkDeviceSize numWgsS3 = static_cast<VkDeviceSize>(divCeil(m_dims.w4, 8u)) * divCeil(m_dims.h4, 4u);
    for (uint32_t s = 0u; s < 2u; ++s) {
        if (!m_adaBuf[s]) {
            m_adaBuf[s] = std::make_unique<Buffer>(
                m_allocator,
                2ULL * 1152ULL * sizeof(float),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
        }
    }
    m_kvPartBuf = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(8ULL << 20, numWgsS3 * 6336ULL * sizeof(float)));
    if (!m_kvGlobBuf) {
        m_kvGlobBuf = makeDeviceSsbo(m_allocator, 64ULL * 1024ULL);
    }

    const VkDeviceSize x1Bytes = std::max<VkDeviceSize>(4096ULL, n3 * 32ULL + 256ULL);
    for (uint32_t s = 0; s < 2u; ++s) {
        if ((slotMask & (1u << s)) != 0u || !m_x1PrevBuf[s]) {
            m_x1PrevBuf[s] = makeDeviceSsbo(m_allocator, x1Bytes);
        }
    }

    constexpr VkDeviceSize kPad = 4096ULL;
    const std::array<VkDeviceSize, NUM_ACT_POOL_SLOTS> slotSizes = {
        std::max<VkDeviceSize>({ n2 * 32ULL, n3 * 16ULL, 4096ULL }) + kPad,               // 0: s1In / g_skip
        std::max<VkDeviceSize>({ n2 * 32ULL, n3 * 96ULL, 4096ULL }) + kPad,               // 1: egIn / s3In
        std::max<VkDeviceSize>({ n2 * 32ULL, n3 * 32ULL, 4096ULL }) + kPad,               // 2: ecIn / x0
        std::max<VkDeviceSize>({ n2 * 48ULL, n3 * 64ULL, n4 * 192ULL, 4096ULL }) + kPad,  // 3: e2 / dec0 / flowA
        std::max<VkDeviceSize>({ n3 * 64ULL, n2 * 48ULL, 4096ULL }) + kPad,               // 4: b3In / s1_d2
        std::max<VkDeviceSize>(n3 * 16ULL, 4096ULL) + kPad,                               // 5: b3Out
        std::max<VkDeviceSize>(n1 * 16ULL, 4096ULL) + kPad,                               // 6: fineL1
        std::max<VkDeviceSize>(n3 * 48ULL, 4096ULL) + kPad,                               // 7: s2enc0_c
        std::max<VkDeviceSize>({ n3 * 64ULL, n2 * 32ULL, n4 * 192ULL, 4096ULL }) + kPad,  // 8: b3Up / dec1 / flowB
        std::max<VkDeviceSize>(n2 * 16ULL, 4096ULL) + kPad,                               // 9: i_coarse_l2
        std::max<VkDeviceSize>({ n2 * 32ULL, n0 * 16ULL, 4096ULL }) + kPad,               // 10: s2enc0_skip / sr_guide_L0
        std::max<VkDeviceSize>({ n1 * 32ULL, n3 * 48ULL, n4 * 192ULL, 4096ULL }) + kPad,  // 11: s2enc0_g / flowQ / headL1
    };
    for (uint32_t i = 0; i < NUM_ACT_POOL_SLOTS; ++i) {
        m_actPool[i] = makeDeviceSsbo(m_allocator, slotSizes[i]);
    }

    m_transientsTransitioned = false;
    m_initialLayoutsTransitioned = false;
}

void UpwaysV6Engine::initDisplayResources() {
    constexpr VkImageUsageFlags kDisplayUsage =
        VK_IMAGE_USAGE_STORAGE_BIT |
        VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    for (uint32_t s = 0; s < 2u; ++s) {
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
    if (!m_dummyRgba16fImage) {
        m_dummyRgba16fImage = std::make_unique<Image>(
            m_device, m_allocator, 1u, 1u, VK_FORMAT_R16G16B16A16_SFLOAT, kDisplayUsage
        );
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

void UpwaysV6Engine::ensureActiveSlotSized() {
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
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_accSpecL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    m_geomL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R32_UINT, kStorageOnlyUsage
    );
    m_momentsL0[curr] = std::make_unique<Image>(
        m_device, m_allocator, m_dims.w0, m_dims.h0, VK_FORMAT_R16G16B16A16_SFLOAT, kStorageUsage
    );
    const VkDeviceSize n3 = static_cast<VkDeviceSize>(m_dims.w3) * m_dims.h3;
    m_x1PrevBuf[curr] = makeDeviceSsbo(m_allocator, std::max<VkDeviceSize>(4096ULL, n3 * 32ULL + 256ULL));

    m_slotWidth[curr] = m_inputWidth;
    m_slotHeight[curr] = m_inputHeight;
    m_lrSlotTransitioned[curr] = false;
    m_initialLayoutsTransitioned = false;
    refreshDescriptors();
}

void UpwaysV6Engine::transitionInitialLayouts(VkCommandBuffer cmd) {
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
        transitionAndClear(m_dummyRgba16fImage.get());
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
        transitionAndClear(m_remodL0.get());
        transitionAndClear(m_geomL1.get());
        transitionAndClear(m_mvValL1.get());
        transitionAndClear(m_geomL2.get());
        transitionAndClear(m_cleanRadLr.get());
        transitionAndClear(m_lrMeta.get());
        for (uint32_t s = 0; s < 2u; ++s) {
            clearSsbo(m_adaBuf[s].get());
        }
        clearSsbo(m_kvPartBuf.get());
        clearSsbo(m_kvGlobBuf.get());
        clearSsbo(m_dummyBandPackBuffer.get());
        for (uint32_t i = 0; i < NUM_ACT_POOL_SLOTS; ++i) {
            clearSsbo(m_actPool[i].get());
        }
        m_transientsTransitioned = true;
    }

    for (uint32_t i = 0; i < 2u; ++i) {
        if (!m_lrSlotTransitioned[i]) {
            transitionAndClear(m_accDiffL0[i].get());
            transitionAndClear(m_accSpecL0[i].get());
            transitionAndClear(m_geomL0[i].get());
            transitionAndClear(m_momentsL0[i].get());
            clearSsbo(m_x1PrevBuf[i].get());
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

void UpwaysV6Engine::createDescriptorSetLayouts() {
    constexpr VkDescriptorType S_IMG = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    constexpr VkDescriptorType S_BUF = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType C_TEX = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    m_prepDescLayout = makeSetLayout(m_device, {
        S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG,
        C_TEX, C_TEX, S_IMG, C_TEX,
        S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG,
        S_BUF, S_BUF, S_BUF, S_BUF
    });
    m_s1DescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF
    });
    m_s2EncDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF,
        C_TEX, S_BUF
    });
    m_s3FlowDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF
    });
    m_s2DecDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF, S_BUF,
        S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG, S_IMG
    });
    m_s2HeadDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF, S_BUF, S_BUF, S_BUF
    });
    m_l0ResDescLayout = makeSetLayout(m_device, {
        C_TEX, C_TEX, S_IMG, C_TEX, C_TEX,
        S_IMG, S_IMG,
        S_BUF, S_BUF, S_BUF,
        S_IMG, S_IMG,
        S_BUF
    });
    m_s4HrDescLayout = makeSetLayout(m_device, {
        S_BUF, S_BUF,
        C_TEX, S_IMG, S_IMG, C_TEX, S_IMG, S_IMG,
        S_BUF
    });
}

void UpwaysV6Engine::allocateDescriptorSets() {
    std::array<VkDescriptorPoolSize, 3> poolSizes = { {
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 256u },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 384u },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128u }
    } };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 48u;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV6Engine: Failed to create descriptor pool!");
    }

    std::vector<VkDescriptorSetLayout> layouts = {
        m_prepDescLayout, m_prepDescLayout,
        m_s1DescLayout, m_s1DescLayout, m_s1DescLayout,
        m_s2EncDescLayout, m_s2EncDescLayout, m_s2EncDescLayout,
        m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout,
        m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout, m_s3FlowDescLayout,
        m_s2DecDescLayout, m_s2DecDescLayout, m_s2DecDescLayout,
        m_s2HeadDescLayout,
        m_l0ResDescLayout, m_l0ResDescLayout, m_l0ResDescLayout, m_l0ResDescLayout,
        m_s4HrDescLayout, m_s4HrDescLayout, m_s4HrDescLayout, m_s4HrDescLayout,
    };
    std::vector<VkDescriptorSet> sets(layouts.size(), VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descriptorPool;
    allocInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV6Engine: Failed to allocate descriptor sets!");
    }

    size_t idx = 0u;
    m_prepDescSets[0] = sets[idx++]; m_prepDescSets[1] = sets[idx++];
    for (uint32_t i = 0; i < NUM_S1_STAGES; ++i) m_s1DescSets[i] = sets[idx++];
    m_s2Enc0DescSet = sets[idx++];
    m_s2Enc1DescSets[0] = sets[idx++]; m_s2Enc1DescSets[1] = sets[idx++];
    for (uint32_t c = 0u; c < 2u; ++c) {
        for (uint32_t i = 0u; i < 5u; ++i) m_s3FlowDescSets[c][i] = sets[idx++];
    }
    m_s2Dec0DescSets[0] = sets[idx++]; m_s2Dec0DescSets[1] = sets[idx++];
    m_s2Dec1DescSet = sets[idx++];
    m_s2HeadDescSet = sets[idx++];
    for (uint32_t c = 0; c < 2u; ++c) {
        for (uint32_t p = 0; p < 2u; ++p) {
            m_l0ResDescSets[c][p] = sets[idx++];
        }
    }
    for (uint32_t c = 0; c < 2u; ++c) {
        for (uint32_t p = 0; p < 2u; ++p) {
            m_s4HrDescSets[c][p] = sets[idx++];
        }
    }
}

void UpwaysV6Engine::updateDescriptors(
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

void UpwaysV6Engine::setBandPackTargets(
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

void UpwaysV6Engine::refreshDescriptors() {
    if (m_descriptorPool == VK_NULL_HANDLE || !m_outputImage) {
        return;
    }

    const VkImageView irrView = (m_cachedMlIrradianceView != VK_NULL_HANDLE)
        ? m_cachedMlIrradianceView
        : m_dummyRg32uiImage->getImageView();
    const VkImageView primView = (m_cachedMlPrimaryGuideView != VK_NULL_HANDLE)
        ? m_cachedMlPrimaryGuideView
        : m_dummyRgba32uiImage->getImageView();
    const VkImageView surfMvView = (m_cachedMlSurfaceMvView != VK_NULL_HANDLE)
        ? m_cachedMlSurfaceMvView
        : m_dummyR32uiImage->getImageView();
    const VkImageView diffHitDistView = (m_cachedMlDiffHitDistView != VK_NULL_HANDLE)
        ? m_cachedMlDiffHitDistView
        : m_dummyR8Image->getImageView();
    const VkImageView specVmvView = (m_cachedMlSpecVmvView != VK_NULL_HANDLE)
        ? m_cachedMlSpecVmvView
        : m_dummyRg32uiImage->getImageView();
    const VkImageView skipCompactView = (m_cachedMlSkipCompactView != VK_NULL_HANDLE)
        ? m_cachedMlSkipCompactView
        : m_dummyR32uiImage->getImageView();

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

    // Pass 1: Prep (ping-pong L0 histories + L1/L2 geometry & packed inputs)
    for (uint32_t curr = 0u; curr < 2u; ++curr) {
        const uint32_t prev = 1u - curr;
        VkDescriptorSet ds = m_prepDescSets[curr];
        addImgView(ds, 0u, irrView);
        addImgView(ds, 1u, primView);
        addImgView(ds, 2u, surfMvView);
        addImgView(ds, 3u, diffHitDistView);
        addImgView(ds, 4u, specVmvView);
        addImgView(ds, 5u, skipCompactView);
        addTex(ds, 6u, m_accDiffL0[prev].get());
        addTex(ds, 7u, m_accSpecL0[prev].get());
        addImg(ds, 8u, m_geomL0[prev].get());
        addTex(ds, 9u, m_momentsL0[prev].get());
        addImg(ds, 10u, m_accDiffL0[curr].get());
        addImg(ds, 11u, m_accSpecL0[curr].get());
        addImg(ds, 12u, m_geomL0[curr].get());
        addImg(ds, 13u, m_momentsL0[curr].get());
        addImg(ds, 14u, m_lrMeta.get());
        addImg(ds, 15u, m_remodL0.get());
        addImg(ds, 16u, m_geomL1.get());
        addImg(ds, 17u, m_mvValL1.get());
        addImg(ds, 18u, m_geomL2.get());
        addBuf(ds, 19u, m_actPool[0].get());
        addBuf(ds, 20u, m_actPool[1].get());
        addBuf(ds, 21u, m_actPool[2].get());
        addBuf(ds, 22u, m_actPool[6].get());
    }

    // Stage 1: Illumination Pyramid (stages 0, 1, 2)
    auto bindS1 = [&](VkDescriptorSet ds, uint32_t i0, uint32_t i1, uint32_t o0, uint32_t o1, uint32_t i2) {
        addBuf(ds, 0u, m_w8S1.get());
        addBuf(ds, 1u, m_w32S1.get());
        addBuf(ds, 2u, m_actPool[i0].get());
        addBuf(ds, 3u, m_actPool[i1].get());
        addBuf(ds, 4u, m_actPool[o0].get());
        addBuf(ds, 5u, m_actPool[o1].get());
        addBuf(ds, 6u, m_actPool[i2].get());
    };
    bindS1(m_s1DescSets[0], 0u, 0u, 3u, 4u, 0u);
    bindS1(m_s1DescSets[1], 4u, 4u, 5u, 8u, 0u);
    bindS1(m_s1DescSets[2], 3u, 8u, 4u, 9u, 0u);

    // Stage 2 Encoders: Enc0 (1,2 -> 10,11,7 disjoint from S1!) + Enc1[curr] (11,7,5 + x1Prev[prev] -> 1,2,0)
    auto bindS2Enc = [&](VkDescriptorSet ds, uint32_t i0, uint32_t i1, uint32_t i2,
                         uint32_t o0, uint32_t o1, uint32_t o2, uint32_t prevSlot) {
        addBuf(ds, 0u, m_w8S2Enc.get());
        addBuf(ds, 1u, m_w32S2Enc.get());
        addBuf(ds, 2u, m_actPool[i0].get());
        addBuf(ds, 3u, m_actPool[i1].get());
        addBuf(ds, 4u, m_actPool[i2].get());
        addBuf(ds, 5u, m_actPool[o0].get());
        addBuf(ds, 6u, m_actPool[o1].get());
        addBuf(ds, 7u, m_actPool[o2].get());
        addTex(ds, 8u, m_mvValL1.get());
        addBuf(ds, 9u, m_x1PrevBuf[prevSlot].get());
    };
    bindS2Enc(m_s2Enc0DescSet, 1u, 2u, 5u, 10u, 11u, 7u, 0u);
    for (uint32_t curr = 0u; curr < 2u; ++curr) {
        bindS2Enc(m_s2Enc1DescSets[curr], 11u, 7u, 5u, 1u, 2u, 0u, 1u - curr);
    }

    // Stage 3: Sana Linear-Attention Flow (0=stem, 1=attn, 2=ffn, 3..4=unpatch -> x1Prev[0..1], adaBuf[curr])
    for (uint32_t curr = 0u; curr < 2u; ++curr) {
        auto bindS3 = [&](VkDescriptorSet ds, const Buffer* i0, const Buffer* i1, const Buffer* o0, const Buffer* o1) {
            addBuf(ds, 0u, m_w8S3.get());
            addBuf(ds, 1u, m_w32S3.get());
            addBuf(ds, 2u, i0);
            addBuf(ds, 3u, i1);
            addBuf(ds, 4u, o0);
            addBuf(ds, 5u, o1);
            addBuf(ds, 6u, m_kvPartBuf.get());
            addBuf(ds, 7u, m_kvGlobBuf.get());
            addBuf(ds, 8u, m_adaBuf[curr].get());
        };
        bindS3(m_s3FlowDescSets[curr][0], m_actPool[1].get(), m_actPool[2].get(),  m_actPool[3].get(),   m_actPool[8].get());
        bindS3(m_s3FlowDescSets[curr][1], m_actPool[3].get(), m_actPool[11].get(), m_actPool[8].get(),   m_actPool[11].get());
        bindS3(m_s3FlowDescSets[curr][2], m_actPool[8].get(), m_actPool[11].get(), m_actPool[3].get(),   m_actPool[11].get());
        bindS3(m_s3FlowDescSets[curr][3], m_actPool[3].get(), m_actPool[2].get(),  m_x1PrevBuf[0].get(), m_actPool[8].get());
        bindS3(m_s3FlowDescSets[curr][4], m_actPool[3].get(), m_actPool[2].get(),  m_x1PrevBuf[1].get(), m_actPool[8].get());
    }

    // Stage 2 Decoder (Dec0[curr], Dec1) + S2 Head + L0 Resolve[curr][pack] + S4 HR[curr][pack]
    auto bindDecCommon = [&](VkDescriptorSet ds, const Buffer* i0, const Buffer* i1,
                             const Buffer* i2, const Buffer* o0) {
        addBuf(ds, 0u, m_w8S2Dec.get());
        addBuf(ds, 1u, m_w32S2Dec.get());
        addBuf(ds, 2u, i0);
        addBuf(ds, 3u, i1);
        addBuf(ds, 4u, i2);
        addBuf(ds, 5u, o0);
        addImgView(ds, 6u, irrView);
        addImgView(ds, 7u, primView);
        addImgView(ds, 8u, surfMvView);
        addImgView(ds, 9u, specVmvView);
        addImgView(ds, 10u, skipCompactView);
        addImg(ds, 11u, m_cleanRadLr.get());
        addImg(ds, 12u, m_lrMeta.get());
    };
    bindDecCommon(m_s2Dec0DescSets[0], m_x1PrevBuf[0].get(), m_actPool[0].get(), m_actPool[5].get(), m_actPool[3].get());
    bindDecCommon(m_s2Dec0DescSets[1], m_x1PrevBuf[1].get(), m_actPool[0].get(), m_actPool[5].get(), m_actPool[3].get());
    bindDecCommon(m_s2Dec1DescSet,     m_actPool[3].get(),   m_actPool[10].get(), m_actPool[4].get(), m_actPool[8].get());

    addBuf(m_s2HeadDescSet, 0u, m_w8S2Dec.get());
    addBuf(m_s2HeadDescSet, 1u, m_w32S2Dec.get());
    addBuf(m_s2HeadDescSet, 2u, m_actPool[8].get());
    addBuf(m_s2HeadDescSet, 3u, m_actPool[6].get());
    addBuf(m_s2HeadDescSet, 4u, m_actPool[11].get());

    for (uint32_t curr = 0u; curr < 2u; ++curr) {
        const uint32_t prev = 1u - curr;
        for (uint32_t pack = 0u; pack < 2u; ++pack) {
            const VkBuffer bpBuf = (m_bandPackBuf[pack] != VK_NULL_HANDLE)
                ? m_bandPackBuf[pack]
                : m_dummyBandPackBuffer->getBuffer();
            const VkDeviceSize bpSz = (m_bandPackBuf[pack] != VK_NULL_HANDLE)
                ? std::max<VkDeviceSize>(m_bandPackSize[pack], 256ULL)
                : m_dummyBandPackBuffer->getSize();

            // L0 Bilateral Resolve [curr][pack]
            VkDescriptorSet l0Ds = m_l0ResDescSets[curr][pack];
            addTex(l0Ds, 0u, m_accDiffL0[curr].get());
            addTex(l0Ds, 1u, m_accSpecL0[curr].get());
            addImg(l0Ds, 2u, m_geomL0[curr].get());
            addTex(l0Ds, 3u, m_geomL1.get());
            addTex(l0Ds, 4u, m_geomL2.get());
            addImg(l0Ds, 5u, m_remodL0.get());
            addImg(l0Ds, 6u, m_lrMeta.get());
            addBuf(l0Ds, 7u, m_actPool[9].get());
            addBuf(l0Ds, 8u, m_actPool[11].get());
            addBuf(l0Ds, 9u, m_actPool[10].get());
            addImg(l0Ds, 10u, m_cleanRadLr.get());
            addImg(l0Ds, 11u, m_outputImage.get());
            addBufRaw(l0Ds, 12u, bpBuf, bpSz);

            // Stage 4 HR Resolve [curr][pack]
            VkDescriptorSet rDs = m_s4HrDescSets[curr][pack];
            addBuf(rDs, 0u, m_w32S4.get());
            addBuf(rDs, 1u, m_actPool[10].get());
            addTex(rDs, 2u, m_cleanRadLr.get());
            addImg(rDs, 3u, m_lrMeta.get());
            addImg(rDs, 4u, m_geomL0[curr].get());
            addTex(rDs, 5u, m_colorHr[prev].get());
            addImg(rDs, 6u, m_colorHr[curr].get());
            addImg(rDs, 7u, m_outputImage.get());
            addBufRaw(rDs, 8u, bpBuf, bpSz);
        }
    }

    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

VkShaderModule UpwaysV6Engine::createShaderModule(const std::vector<char>& code) {
    if (code.empty() || (code.size() % 4u) != 0u) {
        throw std::runtime_error("UpwaysV6Engine: Invalid SPIR-V byte array provided to createShaderModule!");
    }
    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule shaderModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV6Engine: Failed to create shader module!");
    }
    return shaderModule;
}

void UpwaysV6Engine::createPipelines(
    const std::vector<char>& prepSpv,
    const std::vector<char>& s1IllumSpv,
    const std::vector<char>& s2EncSpv,
    const std::vector<char>& s3SanaFlowSpv,
    const std::vector<char>& s2DecSpv,
    const std::vector<char>& s2HeadSpv,
    const std::vector<char>& l0ResolveSpv,
    const std::vector<char>& s4HrResolveSpv
) {
    auto createPipeLayout = [this](VkDescriptorSetLayout descLayout) {
        VkPushConstantRange pcRange{};
        pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcRange.offset = 0u;
        pcRange.size = sizeof(V6PushConstants);

        VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        layoutInfo.setLayoutCount = 1u;
        layoutInfo.pSetLayouts = &descLayout;
        layoutInfo.pushConstantRangeCount = 1u;
        layoutInfo.pPushConstantRanges = &pcRange;

        VkPipelineLayout outLayout = VK_NULL_HANDLE;
        if (vkCreatePipelineLayout(m_device, &layoutInfo, nullptr, &outLayout) != VK_SUCCESS) {
            throw std::runtime_error("UpwaysV6Engine: Failed to create compute pipeline layout!");
        }
        return outLayout;
    };

    const auto tCompileStart = std::chrono::steady_clock::now();

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(m_physDevice, &props);

    std::filesystem::path cacheDir;
    if (const char* envDir = std::getenv("PATHWAYS_PIPELINE_CACHE_DIR"); envDir && envDir[0] != '\0') {
        cacheDir = envDir;
    } else {
#ifdef _WIN32
        if (const char* localAppData = std::getenv("LOCALAPPDATA"); localAppData && localAppData[0] != '\0') {
            cacheDir = std::filesystem::path(localAppData) / "pathways";
        }
#else
        if (const char* xdgCache = std::getenv("XDG_CACHE_HOME"); xdgCache && xdgCache[0] != '\0') {
            cacheDir = std::filesystem::path(xdgCache) / "pathways";
        } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
            cacheDir = std::filesystem::path(home) / ".cache" / "pathways";
        }
#endif
    }

    std::filesystem::path cachePath;
    if (!cacheDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        if (!ec) {
            cachePath = cacheDir / std::format(
                "upways_v63_vk_pipeline_cache_{:04x}_{:04x}_{}.bin",
                props.vendorID,
                props.deviceID,
                upwaysPrecisionName(m_precision)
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
        Logger::warn("UpwaysV6Engine: Failed to create VkPipelineCache; proceeding with uncached compilation.");
    }

    m_prepPipeLayout   = createPipeLayout(m_prepDescLayout);
    m_s1PipeLayout     = createPipeLayout(m_s1DescLayout);
    m_s2EncPipeLayout  = createPipeLayout(m_s2EncDescLayout);
    m_s3FlowPipeLayout = createPipeLayout(m_s3FlowDescLayout);
    m_s2DecPipeLayout  = createPipeLayout(m_s2DecDescLayout);
    m_s2HeadPipeLayout = createPipeLayout(m_s2HeadDescLayout);
    m_l0ResPipeLayout  = createPipeLayout(m_l0ResDescLayout);
    m_s4HrPipeLayout   = createPipeLayout(m_s4HrDescLayout);

    VkShaderModule prepMod   = createShaderModule(prepSpv);
    VkShaderModule s1Mod     = createShaderModule(s1IllumSpv);
    VkShaderModule s2EncMod  = createShaderModule(s2EncSpv);
    VkShaderModule s3FlowMod = createShaderModule(s3SanaFlowSpv);
    VkShaderModule s2DecMod  = createShaderModule(s2DecSpv);
    VkShaderModule s2HeadMod = createShaderModule(s2HeadSpv);
    VkShaderModule l0ResMod  = createShaderModule(l0ResolveSpv);
    VkShaderModule s4HrMod   = createShaderModule(s4HrResolveSpv);

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup32Info{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    subgroup32Info.requiredSubgroupSize = 32u;

    auto createComputePipe = [this, &subgroup32Info](
        VkShaderModule mod,
        VkPipelineLayout layout,
        bool forceWave32,
        bool requireFullSubgroups,
        const VkSpecializationInfo* specInfo
    ) {
        VkPipelineShaderStageCreateInfo stageInfo{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
        };
        stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stageInfo.module = mod;
        stageInfo.pName = "main";
        stageInfo.pSpecializationInfo = specInfo;

        if (forceWave32 && m_hasSubgroupSizeControl) {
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
            throw std::runtime_error("UpwaysV6Engine: Failed to create compute pipeline!");
        }
        return outPipe;
    };

    try {
        for (uint32_t ds = 0u; ds < 2u; ++ds) {
            const uint32_t l2DsSpec = ds;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &l2DsSpec };
            m_prepPipelines[ds] = createComputePipe(prepMod, m_prepPipeLayout, true, false, &specInfo);
        }

        for (uint32_t s = 0; s < NUM_S1_STAGES; ++s) {
            const uint32_t stageId = s;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &stageId };
            m_s1Pipelines[s] = createComputePipe(s1Mod, m_s1PipeLayout, true, true, &specInfo);
        }

        for (uint32_t s = 0; s < NUM_S2_ENC_STAGES; ++s) {
            const uint32_t stageId = s;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &stageId };
            m_s2EncPipelines[s] = createComputePipe(s2EncMod, m_s2EncPipeLayout, true, true, &specInfo);
        }

        for (uint32_t s = 0; s < NUM_S3_FLOW_STAGES; ++s) {
            const uint32_t stageId = s;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &stageId };
            m_s3FlowPipelines[s] = createComputePipe(s3FlowMod, m_s3FlowPipeLayout, true, true, &specInfo);
        }

        for (uint32_t s = 0; s < NUM_S2_DEC_STAGES; ++s) {
            const uint32_t stageId = s;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &stageId };
            m_s2DecPipelines[s] = createComputePipe(s2DecMod, m_s2DecPipeLayout, true, true, &specInfo);
        }

        {
            const uint32_t stageId = 2u;
            const VkSpecializationMapEntry entry{ 0u, 0u, sizeof(uint32_t) };
            const VkSpecializationInfo specInfo{ 1u, &entry, sizeof(uint32_t), &stageId };
            m_s2HeadPipeline = createComputePipe(s2HeadMod, m_s2HeadPipeLayout, true, true, &specInfo);
        }

        m_l0ResPipeline = createComputePipe(l0ResMod, m_l0ResPipeLayout, true, false, nullptr);
        m_s4HrPipeline = createComputePipe(s4HrMod, m_s4HrPipeLayout, true, false, nullptr);
    } catch (...) {
        vkDestroyShaderModule(m_device, prepMod, nullptr);
        vkDestroyShaderModule(m_device, s1Mod, nullptr);
        vkDestroyShaderModule(m_device, s2EncMod, nullptr);
        vkDestroyShaderModule(m_device, s3FlowMod, nullptr);
        vkDestroyShaderModule(m_device, s2DecMod, nullptr);
        vkDestroyShaderModule(m_device, s2HeadMod, nullptr);
        vkDestroyShaderModule(m_device, l0ResMod, nullptr);
        vkDestroyShaderModule(m_device, s4HrMod, nullptr);
        throw;
    }

    vkDestroyShaderModule(m_device, prepMod, nullptr);
    vkDestroyShaderModule(m_device, s1Mod, nullptr);
    vkDestroyShaderModule(m_device, s2EncMod, nullptr);
    vkDestroyShaderModule(m_device, s3FlowMod, nullptr);
    vkDestroyShaderModule(m_device, s2DecMod, nullptr);
    vkDestroyShaderModule(m_device, s2HeadMod, nullptr);
    vkDestroyShaderModule(m_device, l0ResMod, nullptr);
    vkDestroyShaderModule(m_device, s4HrMod, nullptr);

    if (m_pipelineCache != VK_NULL_HANDLE && !cachePath.empty()) {
        size_t cacheBytes = 0u;
        if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, nullptr) == VK_SUCCESS && cacheBytes > 0u) {
            std::vector<uint8_t> outCache(cacheBytes);
            if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, outCache.data()) == VK_SUCCESS) {
                std::filesystem::path tmpPath = cacheDir / std::format(
                    "upways_v63_vk_pipeline_cache_{:04x}_{:04x}.tmp.{}",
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
        "Upways v6.2 compiled 17 compute pipelines ({}) in {:.1f} ms (disk cache: {}).",
        upwaysPrecisionDisplayName(m_precision),
        compileMs,
        cachePath.empty() ? "none" : cachePath.filename().string()
    );
}

void UpwaysV6Engine::resize(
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

void UpwaysV6Engine::collectQueryResults(uint32_t targetSlot, bool waitForResult) {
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

void UpwaysV6Engine::recordFrame(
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

    V6PushConstants pc{};
    pc.lrWidth = m_inputWidth;
    pc.lrHeight = m_inputHeight;
    pc.hrWidth = m_outputWidth;
    pc.hrHeight = m_outputHeight;
    pc.jitterX = jitter.x;
    pc.jitterY = jitter.y;
    pc.frameIndex = frameIndex;
    pc.flags = 0u;
    if (doReset) {
        pc.flags |= UPWAYS_V6_FLAG_RESET_HISTORY;
    }
    if (runSuperRes) {
        pc.flags |= UPWAYS_V6_FLAG_ENABLE_SUPERRES;
    }
    if (useFusedPack) {
        pc.flags |= UPWAYS_V6_FLAG_FUSED_BAND_PACK;
    }
    pc.bandLrY0 = band.bandLrY0;
    pc.bandHrY0 = band.bandHrY0;
    pc.fullLrHeight = fullLrH;
    pc.fullHrHeight = fullHrH;
    pc.keepHrYStart = band.keepHrYStart;
    pc.keepHrYEnd = (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight;
    pc.prevToCurrViewQuat = cameraMotion.prevToCurrViewQuat;
    pc.currToPrevTransView = cameraMotion.currToPrevTransView;
    pc.camMotionParams = cameraMotion.camMotionParams;

    const float log2Sx = std::log2(std::clamp(static_cast<float>(m_outputWidth) / static_cast<float>(std::max(1u, m_inputWidth)), 1.0f, 4.0f));
    const float log2Sy = std::log2(std::clamp(static_cast<float>(fullHrH) / static_cast<float>(std::max(1u, fullLrH)), 1.0f, 4.0f));
    const std::vector<float> adaMods = m_adaTable.evaluateMods(0.0f, log2Sx, log2Sy, jitter.x, jitter.y);
    m_adaBuf[curr]->copyFrom(adaMods.data(), adaMods.size() * sizeof(float));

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
        uint32_t off0 = 0u,
        uint32_t off1 = 0u
    ) {
        pc.inW = inW;
        pc.inH = inH;
        pc.outW = outW;
        pc.outH = outH;
        pc.off0 = off0;
        pc.off1 = off1;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &set, 0u, nullptr);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(V6PushConstants), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    };

    auto dispatchStage = [&](
        VkPipeline pipe,
        VkPipelineLayout layout,
        VkDescriptorSet set,
        uint32_t inW, uint32_t inH,
        uint32_t outW, uint32_t outH,
        uint32_t gx, uint32_t gy,
        uint32_t off0 = 0u,
        uint32_t off1 = 0u
    ) {
        dispatchRaw(pipe, layout, set, inW, inH, outW, outH, gx, gy, off0, off1);
        emitComputeBarrier(cmd);
    };

    // Pass 1: Prep (L0 bilateral temporal EMA + L1/L2 subgroup pooled pyramid inputs)
    dispatchStage(
        m_prepPipelines[m_dims.l2Downshift], m_prepPipeLayout, m_prepDescSets[curr],
        m_dims.w0, m_dims.h0, m_dims.w1, m_dims.h1,
        divCeil(m_dims.w1 * 2u, 16u), divCeil(m_dims.h1 * 2u, 8u),
        m_dims.l2Downshift, 0u
    );

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
    }

    // Parallel Batch: S1_E2 (actPool 0 -> 3,4) and S2_Enc0 (actPool 1,2 -> 10,11,7) have zero data conflict!
    dispatchRaw(
        m_s1Pipelines[0], m_s1PipeLayout, m_s1DescSets[0],
        m_dims.w2, m_dims.h2, m_dims.w3, m_dims.h3,
        divCeil(m_dims.w2, 14u), divCeil(m_dims.h2, 6u)
    );
    dispatchRaw(
        m_s2EncPipelines[0], m_s2EncPipeLayout, m_s2Enc0DescSet,
        m_dims.w2, m_dims.h2, m_dims.w3, m_dims.h3,
        divCeil(m_dims.w2, 14u), divCeil(m_dims.h2, 6u)
    );
    emitComputeBarrier(cmd);

    // S1_B3 -> S1_D2 -> S2_Enc1
    dispatchStage(
        m_s1Pipelines[1], m_s1PipeLayout, m_s1DescSets[1],
        m_dims.w3, m_dims.h3, m_dims.w3, m_dims.h3,
        divCeil(m_dims.w3, 12u), divCeil(m_dims.h3, 4u)
    );
    dispatchStage(
        m_s1Pipelines[2], m_s1PipeLayout, m_s1DescSets[2],
        m_dims.w3, m_dims.h3, m_dims.w2, m_dims.h2,
        divCeil(m_dims.w2, 14u), divCeil(m_dims.h2, 6u)
    );
    dispatchStage(
        m_s2EncPipelines[1], m_s2EncPipeLayout, m_s2Enc1DescSets[curr],
        m_dims.w3, m_dims.h3, m_dims.w3, m_dims.h3,
        divCeil(m_dims.w3, 14u), divCeil(m_dims.h3, 6u),
        m_dims.l2Downshift, 0u
    );

    // Stage 3: Sana-Flow (1-step linearized flow @ dynamic L4 tokens, 2 blocks)
    const uint32_t s3Gx = divCeil(m_dims.w4, 8u);
    const uint32_t s3Gy = divCeil(m_dims.h4, 4u);
    const uint32_t s3NumWgs = s3Gx * s3Gy;
    const uint32_t s3TokCount = m_dims.w4 * m_dims.h4;
    const uint32_t ffnGx = divCeil(m_dims.w4, 6u);
    const uint32_t ffnGy = divCeil(m_dims.h4, 6u);

    dispatchStage(
        m_s3FlowPipelines[0], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][0],
        m_dims.w3, m_dims.h3, m_dims.w4, m_dims.h4,
        s3Gx, s3Gy, m_dims.s3Downshift, 0u
    );
    for (uint32_t b = 0u; b < 2u; ++b) {
        dispatchStage(
            m_s3FlowPipelines[1], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][1],
            m_dims.w4, m_dims.h4, m_dims.w4, m_dims.h4,
            s3Gx, s3Gy, b, s3TokCount
        );
        dispatchStage(
            m_s3FlowPipelines[2], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][1],
            m_dims.w4, m_dims.h4, m_dims.w4, m_dims.h4,
            divCeil(3264u, 16u), 1u, s3NumWgs, s3TokCount
        );
        dispatchStage(
            m_s3FlowPipelines[3], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][1],
            m_dims.w4, m_dims.h4, m_dims.w4, m_dims.h4,
            s3Gx, s3Gy, b, s3TokCount
        );
        dispatchStage(
            m_s3FlowPipelines[4], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][2],
            m_dims.w4, m_dims.h4, m_dims.w4, m_dims.h4,
            ffnGx, ffnGy, b, 0u
        );
    }
    dispatchStage(
        m_s3FlowPipelines[5], m_s3FlowPipeLayout, m_s3FlowDescSets[curr][3u + curr],
        m_dims.w4, m_dims.h4, m_dims.w3, m_dims.h3,
        s3Gx, s3Gy, m_dims.s3Downshift, 0u
    );

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2u);
    }

    // Stage 2 Decoder + Head + L0 Edge-Stopped Bilateral Resolve
    dispatchStage(
        m_s2DecPipelines[0], m_s2DecPipeLayout, m_s2Dec0DescSets[curr],
        m_dims.w3, m_dims.h3, m_dims.w3, m_dims.h3,
        divCeil(m_dims.w3, 14u), divCeil(m_dims.h3, 6u)
    );
    dispatchStage(
        m_s2DecPipelines[1], m_s2DecPipeLayout, m_s2Dec1DescSet,
        m_dims.w3, m_dims.h3, m_dims.w2, m_dims.h2,
        divCeil(m_dims.w2, 14u), divCeil(m_dims.h2, 6u)
    );
    dispatchStage(
        m_s2HeadPipeline, m_s2HeadPipeLayout, m_s2HeadDescSet,
        m_dims.w1, m_dims.h1, m_dims.w2, m_dims.h2,
        divCeil(m_dims.w1, 16u), divCeil(m_dims.h1, 8u)
    );
    dispatchStage(
        m_l0ResPipeline, m_l0ResPipeLayout, m_l0ResDescSets[curr][packSlot],
        m_dims.w0, m_dims.h0, m_outputWidth, m_outputHeight,
        divCeil(m_dims.w0, 16u), divCeil(m_dims.h0, 8u),
        m_dims.l2Downshift, 0u
    );

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3u);
    }

    if (runSuperRes) {
        // Stage 4: Continuous Subpixel Super-Resolver (5-tap cardinal attention + 3x3 Oklab variance clamp + HR EMA + BandPackOut)
        dispatchStage(
            m_s4HrPipeline, m_s4HrPipeLayout, m_s4HrDescSets[curr][packSlot],
            m_dims.w0, m_dims.h0, m_outputWidth, m_outputHeight,
            divCeil(m_outputWidth, 16u), divCeil(m_outputHeight, 8u)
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
