#include "rt/UpwaysPipeline.hpp"

#include "core/Logger.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <glm/gtc/packing.hpp>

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

struct StPrePc {
    int32_t w, h, stride, fullW;
    int32_t fullH;
    uint32_t bandLrY0;
    float aspect;
    uint32_t resetHistory;
    float jitterX, jitterY;
    float prevJitterX, prevJitterY;
    float quat[4];
    float transFov[4];
};
static_assert(sizeof(StPrePc) == 80, "StPrePc size mismatch");

struct StDwPc {
    int32_t outW, outH, outStride, inW, inH, inStride;
};
static_assert(sizeof(StDwPc) == 24, "StDwPc size mismatch");

struct StL0Pc {
    int32_t lrW, lrH, lrStride, l1W, l1H, l1Stride;
    uint32_t resetHistory;
};
static_assert(sizeof(StL0Pc) == 28, "StL0Pc size mismatch");

struct StLrPc {
    int32_t w, h, stride;
};
static_assert(sizeof(StLrPc) == 12, "StLrPc size mismatch");

struct StUpdPc {
    int32_t w, h, stride;
    uint32_t flags;
};
static_assert(sizeof(StUpdPc) == 16, "StUpdPc size mismatch");

struct StHrPc {
    int32_t lrW, lrH, lrStride, hrW, hrH, fullLrH, fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0, keepHrYStart, keepHrYEnd;
    float jitterX, jitterY;
    float exposureScale;
    uint32_t flags;
};
static_assert(sizeof(StHrPc) == 64, "StHrPc size mismatch");

struct MsPrePc {
    int32_t w, h, stride, padH, fullW, fullH;
    uint32_t bandLrY0;
    float aspect;
    uint32_t resetHistory, pad0;
    float jitterX, jitterY, prevJitterX, prevJitterY;
    uint32_t pad1, pad2;
    float quat[4], transFov[4];
};
static_assert(sizeof(MsPrePc) == 96, "MsPrePc size mismatch");
struct MsPoolPc { int32_t outW, outH, inW, inH; };
struct MsPwPc { int32_t outW, outH, auxW, auxH; };
struct MsBlkPc { int32_t w, h, dilation; };
struct MsFiltPc { int32_t w, h; };
struct MsUpL2Pc { int32_t l1W, l1H, l2W, l2H; float pen[6]; };
struct MsL0DecPc { int32_t lrStride, lrPadH, l1W, l1H; uint32_t resetHistory; float pen[6]; };
struct MsResLrPc { int32_t lrW, lrH, lrStride, lrPadH, l1W, l1H; uint32_t flags; float pen[6]; };
struct MsOkMomPc { int32_t w, h, stride; };
struct MsHrPc {
    int32_t lrW, lrH, lrStride, hrW, hrH, fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0, keepHrYStart, keepHrYEnd;
    float jitterX, jitterY, exposureScale;
    uint32_t flags;
};
static_assert(sizeof(MsHrPc) == 60, "MsHrPc size mismatch");

VkDescriptorSetLayout makeComputeSetLayout(
    VkDevice dev,
    std::initializer_list<VkDescriptorType> types
) {
    std::vector<VkDescriptorSetLayoutBinding> b;
    b.reserve(types.size());
    uint32_t idx = 0u;
    for (VkDescriptorType t : types) {
        b.push_back({ idx++, t, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
    }
    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(b.size());
    dslInfo.pBindings = b.data();
    VkDescriptorSetLayout sl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(dev, &dslInfo, nullptr, &sl) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create student descriptor set layout!");
    }
    return sl;
}

VkPipelineLayout makeComputePipeLayout(VkDevice dev, VkDescriptorSetLayout sl, uint32_t pcSize) {
    VkPushConstantRange range{ VK_SHADER_STAGE_COMPUTE_BIT, 0u, pcSize };
    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &sl;
    if (pcSize > 0u) {
        plInfo.pushConstantRangeCount = 1u;
        plInfo.pPushConstantRanges = &range;
    }
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev, &plInfo, nullptr, &pl) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create student pipeline layout!");
    }
    return pl;
}

VkPipeline makeWave32Pipeline(
    VkDevice dev,
    VkPipelineLayout pl,
    const std::vector<char>& spv,
    bool requireFullSubgroups
) {
    if (spv.empty() || (spv.size() % 4u) != 0u) {
        throw std::runtime_error("UpwaysPipeline: Invalid SPIR-V byte array for student shader!");
    }
    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = spv.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smInfo, nullptr, &sm) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create student shader module!");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSub{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    reqSub.requiredSubgroupSize = 32u;

    VkComputePipelineCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpInfo.layout = pl;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.pNext = &reqSub;
    cpInfo.stage.flags = requireFullSubgroups
        ? VkPipelineShaderStageCreateFlags(VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
        : VkPipelineShaderStageCreateFlags{ 0u };
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = sm;
    cpInfo.stage.pName = "main";

    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &cpInfo, nullptr, &pipe);
    vkDestroyShaderModule(dev, sm, nullptr);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create student compute pipeline!");
    }
    return pipe;
}

void cmdComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 bar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &bar;
    vkCmdPipelineBarrier2(cmd, &dep);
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

std::string UpwaysPipeline::resolveStudentWeightsPath(const std::string& requestedPath) {
    namespace fs = std::filesystem;
    if (!requestedPath.empty()) {
        return fs::exists(requestedPath) ? requestedPath : std::string{};
    }
    const std::array<const char*, 6> candidates{
        "data/models/upways_student_ms_slim.bin",
        "../data/models/upways_student_ms_slim.bin",
        "../../data/models/upways_student_ms_slim.bin",
        "data/models/upways_student.bin",
        "../data/models/upways_student.bin",
        "../../data/models/upways_student.bin"
    };
    for (const char* p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            return std::string(p);
        }
    }
    return {};
}

std::string UpwaysPipeline::resolveV8WeightsPath(const std::string& requestedPath) {
    namespace fs = std::filesystem;
    if (!requestedPath.empty()) {
        std::error_code ec;
        if (!fs::exists(requestedPath, ec)) return {};
        std::ifstream f(requestedPath, std::ios::binary);
        char hdr[8]{};
        if (f.read(hdr, 8)) {
            uint32_t ver = 0u;
            std::memcpy(&ver, hdr + 4, 4u);
            if (std::memcmp(hdr, "UWSW", 4u) == 0 && ver == 3u) return requestedPath;
        }
        return {};
    }
    const std::array<const char*, 3> candidates{
        "data/models/upways_v8_exp12a.bin",
        "../data/models/upways_v8_exp12a.bin",
        "../../data/models/upways_v8_exp12a.bin"
    };
    for (const char* p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            return std::string(p);
        }
    }
    return {};
}

std::string UpwaysPipeline::resolveS3WeightsPath(const std::string& requestedPath) {
    namespace fs = std::filesystem;
    if (!requestedPath.empty()) {
        std::error_code ec;
        if (!fs::exists(requestedPath, ec)) return {};
        std::ifstream f(requestedPath, std::ios::binary);
        char hdr[8]{};
        if (f.read(hdr, 8)) {
            uint32_t ver = 0u;
            std::memcpy(&ver, hdr + 4, 4u);
            if (std::memcmp(hdr, "UWSW", 4u) == 0 && ver == 4u) return requestedPath;
        }
        return {};
    }
    const std::array<const char*, 3> candidates{
        "data/models/upways_s3_ssm.uwsw4",
        "../data/models/upways_s3_ssm.uwsw4",
        "../../data/models/upways_s3_ssm.uwsw4"
    };
    for (const char* p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            return std::string(p);
        }
    }
    return {};
}

std::string UpwaysPipeline::resolveS4WeightsPath(const std::string& requestedPath) {
    namespace fs = std::filesystem;
    if (!requestedPath.empty()) {
        std::error_code ec;
        if (!fs::exists(requestedPath, ec)) return {};
        std::ifstream f(requestedPath, std::ios::binary);
        char hdr[8]{};
        if (f.read(hdr, 8)) {
            uint32_t ver = 0u;
            std::memcpy(&ver, hdr + 4, 4u);
            if (std::memcmp(hdr, "UWSW", 4u) == 0 && ver == 5u) return requestedPath;
        }
        return {};
    }
    const std::array<const char*, 3> candidates{
        "data/models/upways_s4c_lite_v2b.uwsw5",
        "../data/models/upways_s4c_lite_v2b.uwsw5",
        "../../data/models/upways_s4c_lite_v2b.uwsw5"
    };
    for (const char* p : candidates) {
        std::error_code ec;
        if (fs::exists(p, ec)) {
            return std::string(p);
        }
    }
    return {};
}

std::string UpwaysPipeline::resolveWeightsPathForModel(UpwaysModel model, const std::string& requestedPath) {
    switch (model) {
        case UpwaysModel::S4cLiteV2b:
            return resolveS4WeightsPath(requestedPath);
        case UpwaysModel::Stage3Ssm:
            return resolveS3WeightsPath(requestedPath);
        case UpwaysModel::V8:
            return resolveV8WeightsPath(requestedPath);
        case UpwaysModel::Student:
            return resolveStudentWeightsPath(requestedPath);
        case UpwaysModel::Auto: {
            std::string p = resolveS3WeightsPath(requestedPath);
            if (!p.empty()) return p;
            p = resolveV8WeightsPath(requestedPath);
            if (!p.empty()) return p;
            return resolveStudentWeightsPath(requestedPath);
        }
        case UpwaysModel::Passthrough:
        default:
            return {};
    }
}

std::vector<UpwaysDiscoveredModel> UpwaysPipeline::discoverAvailableModels(const std::string& extraWeightsPath) {
    namespace fs = std::filesystem;
    std::vector<UpwaysDiscoveredModel> out;
    std::vector<std::string> seenNorm;

    auto tryAddFile = [&](const fs::path& p) {
        std::error_code ec;
        if (!fs::is_regular_file(p, ec)) return;

        fs::path normPath = fs::weakly_canonical(p, ec);
        if (ec) normPath = p.lexically_normal();
        const std::string normStr = normPath.string();
        for (const auto& s : seenNorm) {
            if (s == normStr) return;
        }

        std::ifstream f(p, std::ios::binary);
        char hdr[8]{};
        if (!f.read(hdr, 8)) return;
        if (std::memcmp(hdr, "UWSW", 4u) != 0) return;

        uint32_t ver = 0u;
        std::memcpy(&ver, hdr + 4, 4u);

        UpwaysModel model = UpwaysModel::Passthrough;
        const char* archLabel = nullptr;
        switch (ver) {
            case 5u:
                model = UpwaysModel::S4cLiteV2b;
                archLabel = "S4c-Lite v2b";
                break;
            case 4u:
                model = UpwaysModel::Stage3Ssm;
                archLabel = "Stage 3 SSM";
                break;
            case 3u:
                model = UpwaysModel::V8;
                archLabel = "V8 Exp12a";
                break;
            case 2u:
                model = UpwaysModel::Student;
                archLabel = "Student MS";
                break;
            case 1u:
                model = UpwaysModel::Student;
                archLabel = "Student";
                break;
            default:
                return;
        }

        UpwaysDiscoveredModel entry{};
        entry.model = model;
        entry.uwswVersion = ver;
        entry.weightsPath = p.string();
        entry.fileName = p.filename().string();
        entry.displayName = std::string(archLabel) + " · " + p.stem().string();
        seenNorm.push_back(normStr);
        out.push_back(std::move(entry));
    };

    const std::array<const char*, 3> dirCandidates{
        "data/models",
        "../data/models",
        "../../data/models"
    };
    for (const char* d : dirCandidates) {
        std::error_code ec;
        if (fs::is_directory(d, ec)) {
            for (const auto& de : fs::directory_iterator(d, ec)) {
                if (ec) break;
                tryAddFile(de.path());
            }
            break;
        }
    }
    if (!extraWeightsPath.empty()) {
        tryAddFile(fs::path(extraWeightsPath));
    }

    std::sort(out.begin(), out.end(), [](const UpwaysDiscoveredModel& a, const UpwaysDiscoveredModel& b) {
        if (a.uwswVersion != b.uwswVersion) return a.uwswVersion > b.uwswVersion;
        return a.fileName < b.fileName;
    });
    return out;
}

UpwaysStudentShaders UpwaysPipeline::loadStudentShaders(
    const std::function<std::vector<char>(const std::string&)>& loader
) {
    UpwaysStudentShaders out{};
    if (!loader) return out;
    auto tryLoad = [&](const char* name, std::vector<char>& dst) {
        try {
            dst = loader(name);
        } catch (...) {
            dst.clear();
        }
    };
    tryLoad("upways_student_pre.comp.spv", out.preSpv);
    tryLoad("upways_student_dw_l0.comp.spv", out.dwL0Spv);
    tryLoad("upways_student_dw_l1.comp.spv", out.dwL1Spv);
    tryLoad("upways_student_pw1.comp.spv", out.pw1Spv);
    tryLoad("upways_student_l1_fused.comp.spv", out.l1FusedSpv);
    tryLoad("upways_student_l0_fused.comp.spv", out.l0FusedSpv);
    tryLoad("upways_student_atrous1.comp.spv", out.atrous1Spv);
    tryLoad("upways_student_lr_update.comp.spv", out.lrUpdateSpv);
    tryLoad("upways_student_lr_okmoments.comp.spv", out.lrOkMomentsSpv);
    tryLoad("upways_student_hr_resolve.comp.spv", out.hrResolveSpv);
    tryLoad("upways_ms_pre.comp.spv", out.msPreSpv);
    tryLoad("upways_ms_pool_1.comp.spv", out.msPool1Spv);
    tryLoad("upways_ms_pool_2.comp.spv", out.msPool2Spv);
    tryLoad("upways_ms_pw_32_32_m1_a1.comp.spv", out.msPwL1DownSpv);
    tryLoad("upways_ms_block_32_48_d1.comp.spv", out.msBlkL1D1Spv);
    tryLoad("upways_ms_pw_48_48_m3_a0.comp.spv", out.msPwL2CatSpv);
    tryLoad("upways_ms_block_48_64_d1.comp.spv", out.msBlkL2D1Spv);
    tryLoad("upways_ms_block_48_64_d2.comp.spv", out.msBlkL2D2Spv);
    tryLoad("upways_ms_pw_48_32_m0_a0.comp.spv", out.msPwL2HeadSpv);
    tryLoad("upways_ms_filt_l2_1.comp.spv", out.msFiltL2_1Spv);
    tryLoad("upways_ms_filt_l2_2.comp.spv", out.msFiltL2_2Spv);
    tryLoad("upways_ms_up_l2_l1_dec.comp.spv", out.msUpL2L1DecSpv);
    tryLoad("upways_ms_pw_32_32_m0_a0.comp.spv", out.msPwL1HeadSpv);
    tryLoad("upways_ms_filt_l1.comp.spv", out.msFiltL1Spv);
    tryLoad("upways_ms_l0_dec.comp.spv", out.msL0DecSpv);
    tryLoad("upways_ms_resolve_lr.comp.spv", out.msResolveLrSpv);
    tryLoad("upways_ms_okmoments.comp.spv", out.msOkMomentsSpv);
    tryLoad("upways_ms_hr_resolve.comp.spv", out.msHrResolveSpv);
    tryLoad("upways_v8_prep.comp.spv", out.v8PrepSpv);
    tryLoad("upways_v8_tssm_diff.comp.spv", out.v8TssmDiffSpv);
    tryLoad("upways_v8_tssm_spec.comp.spv", out.v8TssmSpecSpv);
    tryLoad("upways_v8_l0_stem.comp.spv", out.v8L0StemSpv);
    tryLoad("upways_v8_pool_1.comp.spv", out.v8Pool1Spv);
    tryLoad("upways_v8_pool_2.comp.spv", out.v8Pool2Spv);
    tryLoad("upways_v8_cwg_l1.comp.spv", out.v8CwgL1Spv);
    tryLoad("upways_v8_cwg_l2.comp.spv", out.v8CwgL2Spv);
    tryLoad("upways_v8_cwg_spec_l1.comp.spv", out.v8CwgSpecL1Spv);
    tryLoad("upways_v8_tile_vit_attn.comp.spv", out.v8TileVitAttnSpv);
    tryLoad("upways_v8_pw_res_48_48.comp.spv", out.v8PwRes48_48Spv);
    tryLoad("upways_v8_pw_res_96_48.comp.spv", out.v8PwRes96_48Spv);
    tryLoad("upways_v8_tile_moe.comp.spv", out.v8TileMoeSpv);
    tryLoad("upways_v8_aff_up_21.comp.spv", out.v8AffUp21Spv);
    tryLoad("upways_v8_aff_up_10.comp.spv", out.v8AffUp10Spv);
    tryLoad("upways_v8_filt_3x3.comp.spv", out.v8Filt3x3Spv);
    tryLoad("upways_v8_resolve_lr.comp.spv", out.v8ResolveLrSpv);
    tryLoad("upways_v8_hr_resolve.comp.spv", out.v8HrResolveSpv);
    tryLoad("upways_ms_pw_48_32_m0_a1.comp.spv", out.v8Pw48_32_a1Spv);
    tryLoad("upways_ms_pw_48_16_m0_a1.comp.spv", out.v8Pw48_16_a1Spv);
    tryLoad("upways_ms_pw_48_48_m1_a1.comp.spv", out.v8Pw48_48_m1_a1Spv);
    tryLoad("upways_ms_pw_48_144_m0_a0.comp.spv", out.v8Pw48_144_a0Spv);
    tryLoad("upways_ms_pw_48_96_m0_a1.comp.spv", out.v8Pw48_96_a1Spv);
    tryLoad("upways_ms_pw_32_16_m0_a0.comp.spv", out.v8Pw32_16_a0Spv);
    tryLoad("upways_ms_pw_48_16_m0_a0.comp.spv", out.v8Pw48_16_a0Spv);
    tryLoad("upways_ms_pw_80_32_m0_a1.comp.spv", out.v8Pw80_32_a1Spv);
    tryLoad("upways_ms_pw_32_16_m0_a1.comp.spv", out.v8Pw32_16_a1Spv);
    tryLoad("upways_ms_pw_32_48_m0_a0.comp.spv", out.v8Pw32_48_a0Spv);
    tryLoad("upways_ms_pw_16_16_m0_a0.comp.spv", out.v8Pw16_16_a0Spv);
    tryLoad("upways_ms_pw_32_64_m0_a0.comp.spv", out.v8Pw32_64_a0Spv);
    tryLoad("upways_s3_prep_tssm_in.comp.spv", out.s3PrepTssmInSpv);
    tryLoad("upways_s3_tssm_diff.comp.spv", out.s3TssmDiffSpv);
    tryLoad("upways_s3_tssm_spec.comp.spv", out.s3TssmSpecSpv);
    tryLoad("upways_s3_l0_stem.comp.spv", out.s3L0StemSpv);
    tryLoad("upways_s3_pool_1.comp.spv", out.s3Pool1Spv);
    tryLoad("upways_s3_pool_2.comp.spv", out.s3Pool2Spv);
    tryLoad("upways_s3_block_48.comp.spv", out.s3Block48Spv);
    tryLoad("upways_s3_block_64.comp.spv", out.s3Block64Spv);
    tryLoad("upways_s3_l2_ssm_prep.comp.spv", out.s3L2SsmPrepSpv);
    tryLoad("upways_s3_l2_scan_feat.comp.spv", out.s3L2ScanFeatSpv);
    tryLoad("upways_s3_l2_scan_rad.comp.spv", out.s3L2ScanRadSpv);
    tryLoad("upways_s3_l2_ssm_post_moe.comp.spv", out.s3L2PostMoeSpv);
    tryLoad("upways_s3_l2_rad_refine.comp.spv", out.s3L2RadRefSpv);
    tryLoad("upways_s3_l1_dec_aff.comp.spv", out.s3L1DecAffSpv);
    tryLoad("upways_s3_l1_spec_filt.comp.spv", out.s3L1SpecFiltSpv);
    tryLoad("upways_s3_l0_dec_resolve.comp.spv", out.s3L0DecResSpv);
    tryLoad("upways_s3_lr_okmoments.comp.spv", out.s3LrMomentsSpv);
    tryLoad("upways_s3_hr_phase_oklab.comp.spv", out.s3HrPhaseSpv);
    tryLoad("upways_s3_hr_neural_p1.comp.spv", out.s3HrNeuralP1Spv);
    tryLoad("upways_s3_hr_neural_p2.comp.spv", out.s3HrNeuralP2Spv);
    tryLoad("upways_s3_hr_neural_1pass.comp.spv", out.s3HrNeural1PassSpv);
    tryLoad("upways_s4_prep_stem.comp.spv", out.s4PrepStemSpv);
    tryLoad("upways_s4_s2d_proj1.comp.spv", out.s4S2dProj1Spv);
    tryLoad("upways_s4_part_blk_48.comp.spv", out.s4PartBlk48Spv);
    tryLoad("upways_s4_part_blk_64.comp.spv", out.s4PartBlk64Spv);
    tryLoad("upways_s4_part_blk_96.comp.spv", out.s4PartBlk96Spv);
    tryLoad("upways_s4_down2_48_64.comp.spv", out.s4Down2_48_64Spv);
    tryLoad("upways_s4_down2_64_96.comp.spv", out.s4Down2_64_96Spv);
    tryLoad("upways_s4_up_cat_96_64.comp.spv", out.s4UpCat96_64Spv);
    tryLoad("upways_s4_up_cat_64_48.comp.spv", out.s4UpCat64_48Spv);
    tryLoad("upways_s4_l0_heads_acc.comp.spv", out.s4L0HeadsAccSpv);
    tryLoad("upways_s4_pyr_pool_0.comp.spv", out.s4PyrPool0Spv);
    tryLoad("upways_s4_pyr_pool_1.comp.spv", out.s4PyrPool1Spv);
    tryLoad("upways_s4_pyr_pool_2.comp.spv", out.s4PyrPool2Spv);
    tryLoad("upways_s4_pyr_vcycle_3.comp.spv", out.s4PyrVcycle3Spv);
    tryLoad("upways_s4_pyr_vcycle_2.comp.spv", out.s4PyrVcycle2Spv);
    tryLoad("upways_s4_pyr_vcycle_1.comp.spv", out.s4PyrVcycle1Spv);
    tryLoad("upways_s4_pyr_vcycle_0.comp.spv", out.s4PyrVcycle0Spv);
    tryLoad("upways_s4_ok_moments.comp.spv", out.s4OkMomentsSpv);
    tryLoad("upways_s4_hr_regmlp_v2b.comp.spv", out.s4HrRegmlpV2bSpv);
    return out;
}

UpwaysModel UpwaysPipeline::selectModel(
    VkPhysicalDevice physicalDevice,
    UpwaysModel requested,
    VkInstance instance
) {
    const CoopMatrixSupport wmma = queryCoopMatrixSupport(physicalDevice, instance);
    if (!wmma.fp8 && !wmma.int8 && !wmma.fp16) {
        throw std::runtime_error(
            "UpwaysPipeline: GPU lacks Vulkan 1.4+ Wave32 16x16x16 VK_KHR_cooperative_matrix (RDNA 3/4 required)."
        );
    }
    if (requested == UpwaysModel::Passthrough) {
        return UpwaysModel::Passthrough;
    }
    if (requested == UpwaysModel::S4cLiteV2b) {
        if (!wmma.fp16) {
            throw std::runtime_error(
                "UpwaysPipeline: Upways S4cLiteV2b requires Wave32 16x16x16 FP16 VK_KHR_cooperative_matrix support."
            );
        }
        return UpwaysModel::S4cLiteV2b;
    }
    if (requested == UpwaysModel::Stage3Ssm) {
        if (!wmma.fp16) {
            throw std::runtime_error(
                "UpwaysPipeline: Upways Stage3Ssm requires Wave32 16x16x16 FP16 VK_KHR_cooperative_matrix support."
            );
        }
        return UpwaysModel::Stage3Ssm;
    }
    if (requested == UpwaysModel::V8) {
        if (!wmma.fp16) {
            throw std::runtime_error(
                "UpwaysPipeline: Upways V8 requires Wave32 16x16x16 FP16 VK_KHR_cooperative_matrix support."
            );
        }
        return UpwaysModel::V8;
    }
    if (requested == UpwaysModel::Student) {
        if (!wmma.fp16) {
            throw std::runtime_error(
                "UpwaysPipeline: UpwaysStudent requires Wave32 16x16x16 FP16 VK_KHR_cooperative_matrix support."
            );
        }
        return UpwaysModel::Student;
    }
    if (wmma.fp16 && !resolveS3WeightsPath("").empty()) {
        return UpwaysModel::Stage3Ssm;
    }
    if (wmma.fp16 && !resolveV8WeightsPath("").empty()) {
        return UpwaysModel::V8;
    }
    if (wmma.fp16 && !resolveStudentWeightsPath("").empty()) {
        return UpwaysModel::Student;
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
    const std::string& weightsPath,
    bool enableSuperRes,
    VkFormat imageFormat,
    UpwaysComputePrecision precision,
    uint32_t outputFullHeight,
    const UpwaysStudentShaders& studentShaders,
    UpwaysModel requestedModel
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
    m_minStorageOffsetAlign = std::max<VkDeviceSize>(64u, props.limits.minStorageBufferOffsetAlignment);

    const std::string resolvedS4Weights = resolveS4WeightsPath(weightsPath);
    const std::string resolvedS3Weights = resolveS3WeightsPath(weightsPath);
    const std::string resolvedV8Weights = resolveV8WeightsPath(weightsPath);
    const std::string resolvedWeights = resolveStudentWeightsPath(weightsPath);
    if (requestedModel == UpwaysModel::S4cLiteV2b) {
        if (!sup.fp16) {
            throw std::runtime_error("UpwaysPipeline: Upways S4cLiteV2b requires Wave32 FP16 VK_KHR_cooperative_matrix.");
        }
        if (!studentShaders.validS4()) {
            throw std::runtime_error("UpwaysPipeline: Upways S4cLiteV2b requested but S4c-Lite SPIR-V shaders are incomplete.");
        }
        if (resolvedS4Weights.empty()) {
            throw std::runtime_error("UpwaysPipeline: Upways S4cLiteV2b requested but UWSW v5 weights file was not found.");
        }
        m_activeModel = UpwaysModel::S4cLiteV2b;
    } else if (requestedModel == UpwaysModel::Stage3Ssm) {
        if (!sup.fp16) {
            throw std::runtime_error("UpwaysPipeline: Upways Stage3Ssm requires Wave32 FP16 VK_KHR_cooperative_matrix.");
        }
        if (!studentShaders.validS3()) {
            throw std::runtime_error("UpwaysPipeline: Upways Stage3Ssm requested but Stage 3 SPIR-V shaders are incomplete.");
        }
        if (resolvedS3Weights.empty()) {
            throw std::runtime_error("UpwaysPipeline: Upways Stage3Ssm requested but UWSW v4 weights file was not found.");
        }
        m_activeModel = UpwaysModel::Stage3Ssm;
    } else if (requestedModel == UpwaysModel::V8) {
        if (!sup.fp16) {
            throw std::runtime_error("UpwaysPipeline: Upways V8 requires Wave32 FP16 VK_KHR_cooperative_matrix.");
        }
        if (!studentShaders.validV8()) {
            throw std::runtime_error("UpwaysPipeline: Upways V8 requested but V8 SPIR-V shaders are incomplete.");
        }
        if (resolvedV8Weights.empty()) {
            throw std::runtime_error("UpwaysPipeline: Upways V8 requested but UWSW v3 weights file was not found.");
        }
        m_activeModel = UpwaysModel::V8;
    } else if (requestedModel == UpwaysModel::Student) {
        if (!sup.fp16) {
            throw std::runtime_error("UpwaysPipeline: UpwaysStudent requires Wave32 FP16 VK_KHR_cooperative_matrix.");
        }
        if (!studentShaders.valid()) {
            throw std::runtime_error("UpwaysPipeline: UpwaysStudent requested but student SPIR-V shaders are incomplete.");
        }
        if (resolvedWeights.empty()) {
            throw std::runtime_error("UpwaysPipeline: UpwaysStudent requested but weights file was not found.");
        }
        m_activeModel = UpwaysModel::Student;
    } else if (requestedModel == UpwaysModel::Auto && sup.fp16 && studentShaders.validS3() && !resolvedS3Weights.empty()) {
        m_activeModel = UpwaysModel::Stage3Ssm;
    } else if (requestedModel == UpwaysModel::Auto && sup.fp16 && studentShaders.validV8() && !resolvedV8Weights.empty()) {
        m_activeModel = UpwaysModel::V8;
    } else if (requestedModel == UpwaysModel::Auto && sup.fp16 && studentShaders.valid() && !resolvedWeights.empty()) {
        m_activeModel = UpwaysModel::Student;
    } else {
        m_activeModel = UpwaysModel::Passthrough;
    }

    if (m_activeModel == UpwaysModel::Student || m_activeModel == UpwaysModel::V8 ||
        m_activeModel == UpwaysModel::Stage3Ssm || m_activeModel == UpwaysModel::S4cLiteV2b) {
        m_precision = UpwaysComputePrecision::Fp16;
    }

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
    if (m_activeModel == UpwaysModel::S4cLiteV2b) {
        m_weightsPath = resolvedS4Weights;
        initS4StaticResources(studentShaders, resolvedS4Weights);
        initS4LrBuffers();
        initS4HrBuffers();
        refreshS4Descriptors();
    } else if (m_activeModel == UpwaysModel::Stage3Ssm) {
        m_weightsPath = resolvedS3Weights;
        initS3StaticResources(studentShaders, resolvedS3Weights);
        initS3LrBuffers();
        initS3HrBuffers();
        refreshS3Descriptors();
    } else if (m_activeModel == UpwaysModel::V8) {
        m_weightsPath = resolvedV8Weights;
        initV8StaticResources(studentShaders, resolvedV8Weights);
        initV8LrBuffers();
        initV8HrBuffers();
        refreshV8Descriptors();
    } else if (m_activeModel == UpwaysModel::Student) {
        m_weightsPath = resolvedWeights;
        initStudentStaticResources(studentShaders, resolvedWeights);
        if (m_stIsMs) {
            initStudentMsLrBuffers();
            initStudentHrBuffers();
            createStudentMsPipelines(studentShaders);
            refreshStudentMsDescriptors();
        } else {
            initStudentLrBuffers();
            initStudentHrBuffers();
            createStudentPipelines(studentShaders);
            refreshStudentDescriptors();
        }
    } else {
        createDescriptorResources();
        refreshDescriptors();
        createPipeline(passthroughSpv);
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        m_queryPool = VK_NULL_HANDLE;
    }

    Logger::info(
        "UpwaysPipeline initialized: Vulkan 1.4+ Wave32 WMMA {} ({}x{} -> {}x{}, precision={}, adaptiveRayBudget=R8_UNORM).",
        (m_activeModel == UpwaysModel::S4cLiteV2b)
            ? "Upways S4c-Lite RegMLP v2b (UWSW v5)"
            : ((m_activeModel == UpwaysModel::Stage3Ssm)
                   ? "Upways Stage 3 Spatial SSM + SoftMoE (UWSW v4)"
                   : ((m_activeModel == UpwaysModel::V8)
                          ? "Upways V8 Exp12a (UWSW v3)"
                          : ((m_activeModel == UpwaysModel::Student)
                                 ? (m_stIsMs ? "UpwaysStudentMS (slim)" : "UpwaysStudent")
                                 : "passthrough hook"))),
        m_inputWidth, m_inputHeight, m_outputWidth, m_outputFullHeight,
        upwaysPrecisionName(m_precision)
    );
}

UpwaysPipeline::~UpwaysPipeline() {
    destroyS4Resources();
    destroyS3Resources();
    destroyV8Resources();
    destroyStudentResources();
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

    if (m_activeModel == UpwaysModel::S4cLiteV2b) {
        zeroS4PendingBuffers(cmd);
    } else if (m_activeModel == UpwaysModel::Stage3Ssm) {
        zeroS3PendingBuffers(cmd);
    } else if (m_activeModel == UpwaysModel::V8) {
        zeroV8PendingBuffers(cmd);
    } else if (m_activeModel == UpwaysModel::Student) {
        bool filled = false;
        if (!m_stLrBuffersZeroed && m_stLrState[0] && m_stLrState[1]) {
            vkCmdFillBuffer(cmd, m_stLrState[0]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, m_stLrState[1]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            m_stLrBuffersZeroed = true;
            filled = true;
        }
        if (!m_stHrBuffersZeroed && m_stHrState[0] && m_stHrState[1]) {
            vkCmdFillBuffer(cmd, m_stHrState[0]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, m_stHrState[1]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            m_stHrBuffersZeroed = true;
            filled = true;
        }
        if (filled) {
            VkMemoryBarrier2 zBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            zBar.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            zBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            zBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            zBar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo zDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            zDep.memoryBarrierCount = 1u;
            zDep.pMemoryBarriers = &zBar;
            vkCmdPipelineBarrier2(cmd, &zDep);
        }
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
    if (m_activeModel == UpwaysModel::S4cLiteV2b) {
        refreshS4Descriptors();
        return;
    }
    if (m_activeModel == UpwaysModel::Stage3Ssm) {
        refreshS3Descriptors();
        return;
    }
    if (m_activeModel == UpwaysModel::V8) {
        refreshV8Descriptors();
        return;
    }
    if (m_activeModel == UpwaysModel::Student) {
        if (m_stIsMs) refreshStudentMsDescriptors();
        else refreshStudentDescriptors();
        return;
    }
    if (m_descSets[0] == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage || !m_adaptiveRayBudgetImage) {
        return;
    }

    const VkImageView irrView  = (m_mlIrradianceView   != VK_NULL_HANDLE) ? m_mlIrradianceView   : m_dummyRgba32ui->getImageView();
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
        if (m_activeModel == UpwaysModel::S4cLiteV2b) {
            initS4LrBuffers();
        } else if (m_activeModel == UpwaysModel::Stage3Ssm) {
            initS3LrBuffers();
        } else if (m_activeModel == UpwaysModel::V8) {
            initV8LrBuffers();
        } else if (m_activeModel == UpwaysModel::Student) {
            if (m_stIsMs) initStudentMsLrBuffers();
            else initStudentLrBuffers();
        }
        m_historyValid = false;
    }
    if (hrChanged) {
        initDisplayResources();
        if (m_activeModel == UpwaysModel::S4cLiteV2b) {
            initS4HrBuffers();
        } else if (m_activeModel == UpwaysModel::Stage3Ssm) {
            initS3HrBuffers();
        } else if (m_activeModel == UpwaysModel::V8) {
            initV8HrBuffers();
        } else if (m_activeModel == UpwaysModel::Student) {
            initStudentHrBuffers();
        }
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

void UpwaysPipeline::updateHrGuideDescriptors(
    VkImageView hrPrimaryGuideView,
    VkImageView hrSurfaceMvView,
    VkImageView hrSkipView
) {
    if (m_hrPrimaryGuideView == hrPrimaryGuideView &&
        m_hrSurfaceMvView == hrSurfaceMvView &&
        m_hrSkipView == hrSkipView) {
        return;
    }
    m_hrPrimaryGuideView = hrPrimaryGuideView;
    m_hrSurfaceMvView    = hrSurfaceMvView;
    m_hrSkipView         = hrSkipView;
    if (m_activeModel == UpwaysModel::V8) {
        refreshV8Descriptors();
    }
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
    const bool fiveTimestamps = (m_activeModel == UpwaysModel::Student || m_activeModel == UpwaysModel::V8 ||
                                 m_activeModel == UpwaysModel::Stage3Ssm || m_activeModel == UpwaysModel::S4cLiteV2b);
    const uint32_t qCount = fiveTimestamps ? 5u : 2u;
    const VkResult qr = vkGetQueryPoolResults(
        m_device, m_queryPool,
        slot * QUERIES_PER_SLOT, qCount,
        qCount * sizeof(uint64_t), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );
    if (qr == VK_SUCCESS) {
        const double toMs = m_timestampPeriodNs * 1e-6;
        if (fiveTimestamps && ts[4] >= ts[0]) {
            m_lastTimings.prepMs     = (ts[1] >= ts[0]) ? static_cast<double>(ts[1] - ts[0]) * toMs : 0.0;
            m_lastTimings.denoiserMs = (ts[2] >= ts[1]) ? static_cast<double>(ts[2] - ts[1]) * toMs : 0.0;
            m_lastTimings.upscalerMs = (ts[3] >= ts[2]) ? static_cast<double>(ts[3] - ts[2]) * toMs : 0.0;
            m_lastTimings.resolveMs  = (ts[4] >= ts[3]) ? static_cast<double>(ts[4] - ts[3]) * toMs : 0.0;
            m_lastTimings.totalMs    = static_cast<double>(ts[4] - ts[0]) * toMs;
            m_lastTimings.valid      = true;
            m_querySlotPending[slot] = false;
        } else if (m_activeModel == UpwaysModel::Passthrough && ts[1] >= ts[0]) {
            const double ms = static_cast<double>(ts[1] - ts[0]) * toMs;
            m_lastTimings.prepMs = 0.0;
            m_lastTimings.denoiserMs = 0.0;
            m_lastTimings.upscalerMs = 0.0;
            m_lastTimings.resolveMs = ms;
            m_lastTimings.totalMs = ms;
            m_lastTimings.valid = true;
            m_querySlotPending[slot] = false;
        }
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
    const UpwaysCameraMotion& cameraMotion
) {
    transitionInitialLayouts(cmd);

    const uint32_t qSlot = m_querySlotCursor % MAX_QUERY_SLOTS;
    m_querySlotCursor = (m_querySlotCursor + 1u) % MAX_QUERY_SLOTS;
    collectQueryResults(qSlot);

    const uint32_t qCount = (m_activeModel == UpwaysModel::Student || m_activeModel == UpwaysModel::V8 ||
                             m_activeModel == UpwaysModel::Stage3Ssm || m_activeModel == UpwaysModel::S4cLiteV2b) ? 5u : 2u;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qSlot * QUERIES_PER_SLOT, qCount);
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

    if (m_activeModel == UpwaysModel::S4cLiteV2b) {
        recordS4Frame(cmd, qSlot, frameIndex, (flags & UPWAYS_FLAG_RESET_HISTORY) != 0u, jitter, exposureScale, band, cameraMotion, flags);
        m_historyValid = true;
        return;
    }
    if (m_activeModel == UpwaysModel::Stage3Ssm) {
        recordS3Frame(cmd, qSlot, frameIndex, (flags & UPWAYS_FLAG_RESET_HISTORY) != 0u, jitter, exposureScale, band, cameraMotion, flags);
        m_historyValid = true;
        return;
    }
    if (m_activeModel == UpwaysModel::V8) {
        recordV8Frame(cmd, qSlot, frameIndex, (flags & UPWAYS_FLAG_RESET_HISTORY) != 0u, jitter, exposureScale, band, cameraMotion, flags);
        m_historyValid = true;
        return;
    }
    if (m_activeModel == UpwaysModel::Student) {
        recordStudentFrame(cmd, qSlot, frameIndex, (flags & UPWAYS_FLAG_RESET_HISTORY) != 0u, jitter, exposureScale, band, cameraMotion, flags);
        m_historyValid = true;
        return;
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

bool UpwaysPipeline::parseAdaptiveDemandFile(
    const std::string& filePath,
    uint32_t expectedWidth,
    uint32_t expectedHeight,
    std::vector<uint8_t>& outR8
) {
    if (expectedWidth == 0u || expectedHeight == 0u) {
        return false;
    }
    std::ifstream in(filePath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        return false;
    }
    const std::streamsize streamSz = in.tellg();
    if (streamSz <= 0) {
        return false;
    }
    const size_t fileSize = static_cast<size_t>(streamSz);
    in.seekg(0, std::ios::beg);

    std::vector<uint8_t> raw(fileSize);
    if (!in.read(reinterpret_cast<char*>(raw.data()), streamSz)) {
        return false;
    }

    auto quantizeUnitFloat = [](float v) -> uint8_t {
        if (!std::isfinite(v) || v <= 0.0f) {
            return 0u;
        }
        const float clamped = std::clamp(v, 0.0f, 1.0f);
        return static_cast<uint8_t>(std::lround(clamped * 255.0f));
    };

    const size_t numPixels = static_cast<size_t>(expectedWidth) * static_cast<size_t>(expectedHeight);
    const bool hasPttdMagic = (fileSize >= 64u && std::memcmp(raw.data(), "PTTD", 4u) == 0);

    if (hasPttdMagic) {
        uint32_t pttdWidth = 0u, pttdHeight = 0u, pttdChannels = 0u, pttdDataType = 0u;
        std::memcpy(&pttdWidth, raw.data() + 8u, sizeof(uint32_t));
        std::memcpy(&pttdHeight, raw.data() + 12u, sizeof(uint32_t));
        std::memcpy(&pttdChannels, raw.data() + 16u, sizeof(uint32_t));
        std::memcpy(&pttdDataType, raw.data() + 20u, sizeof(uint32_t));
        if (pttdWidth == 0u || pttdHeight == 0u || pttdChannels != 1u || pttdDataType > 1u) {
            return false;
        }
        const size_t elemBytes = (pttdDataType == 0u) ? sizeof(uint16_t) : sizeof(float);
        const size_t srcPixels = static_cast<size_t>(pttdWidth) * static_cast<size_t>(pttdHeight);
        if (fileSize < 64u + srcPixels * elemBytes) {
            return false;
        }
        std::vector<float> srcFloats(srcPixels, 0.0f);
        const uint8_t* payload = raw.data() + 64u;
        if (pttdDataType == 0u) {
            for (size_t i = 0; i < srcPixels; ++i) {
                uint16_t h = 0u;
                std::memcpy(&h, payload + i * sizeof(uint16_t), sizeof(uint16_t));
                const float f = glm::unpackHalf1x16(h);
                srcFloats[i] = std::isfinite(f) ? std::clamp(f, 0.0f, 1.0f) : 0.0f;
            }
        } else {
            for (size_t i = 0; i < srcPixels; ++i) {
                float f = 0.0f;
                std::memcpy(&f, payload + i * sizeof(float), sizeof(float));
                srcFloats[i] = std::isfinite(f) ? std::clamp(f, 0.0f, 1.0f) : 0.0f;
            }
        }

        outR8.resize(numPixels);
        if (pttdWidth == expectedWidth && pttdHeight == expectedHeight) {
            for (size_t i = 0; i < numPixels; ++i) {
                outR8[i] = quantizeUnitFloat(srcFloats[i]);
            }
        } else {
            for (uint32_t y = 0u; y < expectedHeight; ++y) {
                const float sy = ((static_cast<float>(y) + 0.5f) * static_cast<float>(pttdHeight) / static_cast<float>(expectedHeight)) - 0.5f;
                const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, static_cast<int>(pttdHeight) - 1);
                const int y1 = std::min(y0 + 1, static_cast<int>(pttdHeight) - 1);
                const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
                for (uint32_t x = 0u; x < expectedWidth; ++x) {
                    const float sx = ((static_cast<float>(x) + 0.5f) * static_cast<float>(pttdWidth) / static_cast<float>(expectedWidth)) - 0.5f;
                    const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, static_cast<int>(pttdWidth) - 1);
                    const int x1 = std::min(x0 + 1, static_cast<int>(pttdWidth) - 1);
                    const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);

                    const float v00 = srcFloats[static_cast<size_t>(y0) * pttdWidth + static_cast<size_t>(x0)];
                    const float v10 = srcFloats[static_cast<size_t>(y0) * pttdWidth + static_cast<size_t>(x1)];
                    const float v01 = srcFloats[static_cast<size_t>(y1) * pttdWidth + static_cast<size_t>(x0)];
                    const float v11 = srcFloats[static_cast<size_t>(y1) * pttdWidth + static_cast<size_t>(x1)];
                    const float v0 = v00 * (1.0f - fx) + v10 * fx;
                    const float v1 = v01 * (1.0f - fx) + v11 * fx;
                    outR8[static_cast<size_t>(y) * expectedWidth + static_cast<size_t>(x)] =
                        quantizeUnitFloat(v0 * (1.0f - fy) + v1 * fy);
                }
            }
        }
        return true;
    }

    if (fileSize == numPixels) {
        outR8 = std::move(raw);
        return true;
    }
    if (fileSize == numPixels * sizeof(uint16_t)) {
        outR8.resize(numPixels);
        for (size_t i = 0; i < numPixels; ++i) {
            uint16_t h = 0u;
            std::memcpy(&h, raw.data() + i * sizeof(uint16_t), sizeof(uint16_t));
            outR8[i] = quantizeUnitFloat(glm::unpackHalf1x16(h));
        }
        return true;
    }
    if (fileSize == numPixels * sizeof(float)) {
        outR8.resize(numPixels);
        for (size_t i = 0; i < numPixels; ++i) {
            float f = 0.0f;
            std::memcpy(&f, raw.data() + i * sizeof(float), sizeof(float));
            outR8[i] = quantizeUnitFloat(f);
        }
        return true;
    }
    return false;
}

void UpwaysPipeline::recordClearAdaptiveRayBudget(VkCommandBuffer cmd) {
    if (!m_adaptiveRayBudgetImage) {
        return;
    }
    transitionInitialLayouts(cmd);
    VkClearColorValue zeroClear{};
    VkImageSubresourceRange colorRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    m_adaptiveRayBudgetImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
    );
    vkCmdClearColorImage(cmd, m_adaptiveRayBudgetImage->getImage(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroClear, 1, &colorRange);
    m_adaptiveRayBudgetImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    m_adaptiveCleared = true;
}

void UpwaysPipeline::recordUploadAdaptiveRayBudget(
    VkCommandBuffer cmd,
    const Buffer& stagingBuffer,
    uint32_t width,
    uint32_t height
) {
    if (!m_adaptiveRayBudgetImage || width != m_inputWidth || height != m_inputHeight) {
        return;
    }
    transitionInitialLayouts(cmd);
    m_adaptiveRayBudgetImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT
    );

    VkBufferImageCopy region{};
    region.bufferOffset = 0u;
    region.bufferRowLength = width;
    region.bufferImageHeight = height;
    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
    region.imageExtent = { width, height, 1u };
    vkCmdCopyBufferToImage(
        cmd,
        stagingBuffer.getBuffer(),
        m_adaptiveRayBudgetImage->getImage(),
        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        1u,
        &region
    );

    m_adaptiveRayBudgetImage->transitionLayout(
        cmd, VK_IMAGE_LAYOUT_GENERAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
    );
    m_adaptiveCleared = true;
}

void UpwaysPipeline::recordUploadAdaptiveRayBudgetBytes(
    VkCommandBuffer cmd,
    uint32_t slot,
    const uint8_t* r8Data,
    size_t numBytes
) {
    const size_t expectedBytes = static_cast<size_t>(m_inputWidth) * static_cast<size_t>(m_inputHeight);
    if (!m_adaptiveRayBudgetImage || !r8Data || numBytes < expectedBytes || expectedBytes == 0u) {
        return;
    }
    const uint32_t sIdx = slot & 1u;
    if (!m_demandStagingBuffers[sIdx] || m_demandStagingBuffers[sIdx]->getSize() < expectedBytes) {
        m_demandStagingBuffers[sIdx] = std::make_unique<Buffer>(
            m_allocator,
            static_cast<VkDeviceSize>(expectedBytes),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
        );
    }
    m_demandStagingBuffers[sIdx]->copyFrom(r8Data, expectedBytes);
    recordUploadAdaptiveRayBudget(cmd, *m_demandStagingBuffers[sIdx], m_inputWidth, m_inputHeight);
}

void UpwaysPipeline::initStudentStaticResources(const UpwaysStudentShaders& shaders, const std::string& weightsPath) {
    std::ifstream wf(weightsPath, std::ios::binary | std::ios::ate);
    if (!wf.is_open()) {
        throw std::runtime_error("UpwaysPipeline: Failed to open student weights file: " + weightsPath);
    }
    const std::streamsize sz = wf.tellg();
    if (sz < 12) {
        throw std::runtime_error("UpwaysPipeline: Truncated UWSW student weights file: " + weightsPath);
    }
    wf.seekg(0, std::ios::beg);
    std::vector<uint8_t> raw(static_cast<size_t>(sz));
    if (!wf.read(reinterpret_cast<char*>(raw.data()), sz)) {
        throw std::runtime_error("UpwaysPipeline: Failed to read student weights file: " + weightsPath);
    }
    uint32_t version = 0u, channels = 0u;
    std::memcpy(&version, raw.data() + 4u, 4u);
    std::memcpy(&channels, raw.data() + 8u, 4u);
    if (std::memcmp(raw.data(), "UWSW", 4u) != 0) {
        throw std::runtime_error("UpwaysPipeline: Invalid UWSW magic in student weights file: " + weightsPath);
    }
    if (version == 2u) {
        initStudentMsStaticResources(shaders, raw, weightsPath);
        return;
    }
    if (sz != 3596 || version != 1u || channels != 16u) {
        throw std::runtime_error("UpwaysPipeline: Invalid UWSW v1 header/size in student weights file: " + weightsPath);
    }
    m_stIsMs = false;

    const std::array<size_t, 14> sliceBytes{
        288u, 64u, // l0_dw
        512u, 64u, // l0_pw1
        288u, 64u, // l1_dw
        512u, 64u, // l1_pw1
        512u, 64u, // l1_pw2
        512u, 64u, // l0_pw2
        512u, 64u  // out_pw
    };
    const VkDeviceSize align = m_minStorageOffsetAlign;
    std::vector<uint8_t> alignedBlob;
    size_t srcOff = 12u;
    for (size_t i = 0; i < 14u; ++i) {
        const VkDeviceSize dstOff = ((static_cast<VkDeviceSize>(alignedBlob.size()) + align - 1u) / align) * align;
        alignedBlob.resize(static_cast<size_t>(dstOff) + sliceBytes[i], 0u);
        std::memcpy(alignedBlob.data() + dstOff, raw.data() + srcOff, sliceBytes[i]);
        m_stWeightSlices[i] = { dstOff, static_cast<VkDeviceSize>(sliceBytes[i]) };
        srcOff += sliceBytes[i];
    }

    m_stWeightsBuffer = std::make_unique<Buffer>(
        m_allocator,
        static_cast<VkDeviceSize>(alignedBlob.size()),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    m_stWeightsBuffer->copyFrom(alignedBlob.data(), alignedBlob.size());

    m_stPreSl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_st4Sl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_stL1Sl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_stL0Sl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_stAtrSl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_stUpdSl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
    });
    m_stMomSl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });
    m_stHrSl = makeComputeSetLayout(m_device, {
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    });

    m_stPrePl = makeComputePipeLayout(m_device, m_stPreSl, sizeof(StPrePc));
    m_stDwPl  = makeComputePipeLayout(m_device, m_st4Sl, sizeof(StDwPc));
    m_stPw1Pl = makeComputePipeLayout(m_device, m_st4Sl, 0u);
    m_stL1Pl  = makeComputePipeLayout(m_device, m_stL1Sl, 0u);
    m_stL0Pl  = makeComputePipeLayout(m_device, m_stL0Sl, sizeof(StL0Pc));
    m_stAtrPl = makeComputePipeLayout(m_device, m_stAtrSl, sizeof(StLrPc));
    m_stUpdPl = makeComputePipeLayout(m_device, m_stUpdSl, sizeof(StUpdPc));
    m_stMomPl = makeComputePipeLayout(m_device, m_stMomSl, sizeof(StLrPc));
    m_stHrPl  = makeComputePipeLayout(m_device, m_stHrSl, sizeof(StHrPc));

    std::array<VkDescriptorPoolSize, 2> poolSizes{
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32u },
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 96u }
    };
    VkDescriptorPoolCreateInfo dpInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpInfo.maxSets = 15u;
    dpInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &dpInfo, nullptr, &m_stDescPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create student descriptor pool!");
    }

    std::array<VkDescriptorSetLayout, 15> allocLayouts{
        m_stPreSl, m_stPreSl,
        m_st4Sl, m_st4Sl, m_st4Sl,
        m_stL1Sl, m_stL0Sl,
        m_stAtrSl, m_stAtrSl,
        m_stUpdSl, m_stMomSl,
        m_stHrSl, m_stHrSl, m_stHrSl, m_stHrSl
    };
    std::array<VkDescriptorSet, 15> sets{};
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_stDescPool;
    allocInfo.descriptorSetCount = static_cast<uint32_t>(allocLayouts.size());
    allocInfo.pSetLayouts = allocLayouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to allocate student descriptor sets!");
    }
    m_stPreSets[0] = sets[0];
    m_stPreSets[1] = sets[1];
    m_stDw0Set     = sets[2];
    m_stPw1Set     = sets[3];
    m_stDw1Set     = sets[4];
    m_stL1Set      = sets[5];
    m_stL0Set      = sets[6];
    m_stAtrSets[0] = sets[7];
    m_stAtrSets[1] = sets[8];
    m_stUpdSet     = sets[9];
    m_stMomSet     = sets[10];
    m_stHrSets[0]  = sets[11];
    m_stHrSets[1]  = sets[12];
    m_stHrSets[2]  = sets[13];
    m_stHrSets[3]  = sets[14];
}

void UpwaysPipeline::initStudentLrBuffers() {
    m_stLrStride = (m_inputWidth + 15u) & ~15u;
    m_stL1W      = (m_inputWidth + 1u) / 2u;
    m_stL1H      = (m_inputHeight + 1u) / 2u;
    m_stL1Stride = (m_stL1W + 15u) & ~15u;

    const VkDeviceSize lrCells = static_cast<VkDeviceSize>(m_stLrStride) * m_inputHeight;
    const VkDeviceSize l1Cells = static_cast<VkDeviceSize>(m_stL1Stride) * m_stL1H;
    const VkDeviceSize lr16Bytes = lrCells * 32u;
    const VkDeviceSize lr8Bytes  = lrCells * 16u;
    const VkDeviceSize l116Bytes = l1Cells * 32u;
    const auto ssboUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    m_stLrState[0] = std::make_unique<Buffer>(m_allocator, lr16Bytes, ssboUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stLrState[1] = std::make_unique<Buffer>(m_allocator, lr16Bytes, ssboUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stXIn        = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stLrAux      = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stLrWarp     = std::make_unique<Buffer>(m_allocator, lr8Bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stLrGeom     = std::make_unique<Buffer>(m_allocator, lr8Bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stTmp0       = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stF0         = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stTmp1       = std::make_unique<Buffer>(m_allocator, l116Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stF1         = std::make_unique<Buffer>(m_allocator, l116Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stAcc        = std::make_unique<Buffer>(m_allocator, lr8Bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stRawOut     = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stFilt1      = std::make_unique<Buffer>(m_allocator, lr8Bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stOkLr       = std::make_unique<Buffer>(m_allocator, lrCells * 8u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stMoments    = std::make_unique<Buffer>(m_allocator, lr8Bytes,  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stResPack    = std::make_unique<Buffer>(m_allocator, lr16Bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stLrBuffersZeroed = false;
}

void UpwaysPipeline::initStudentHrBuffers() {
    const VkDeviceSize hrStateBytes = static_cast<VkDeviceSize>(m_outputWidth) * m_outputHeight * 8u;
    const auto ssboUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    m_stHrState[0] = std::make_unique<Buffer>(m_allocator, hrStateBytes, ssboUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stHrState[1] = std::make_unique<Buffer>(m_allocator, hrStateBytes, ssboUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_stHrBuffersZeroed = false;
}

void UpwaysPipeline::createStudentPipelines(const UpwaysStudentShaders& shaders) {
    m_stPrePipeline = makeWave32Pipeline(m_device, m_stPrePl, shaders.preSpv, false);
    m_stDw0Pipeline = makeWave32Pipeline(m_device, m_stDwPl,  shaders.dwL0Spv, false);
    m_stPw1Pipeline = makeWave32Pipeline(m_device, m_stPw1Pl, shaders.pw1Spv, true);
    m_stDw1Pipeline = makeWave32Pipeline(m_device, m_stDwPl,  shaders.dwL1Spv, false);
    m_stL1Pipeline  = makeWave32Pipeline(m_device, m_stL1Pl,  shaders.l1FusedSpv, true);
    m_stL0Pipeline  = makeWave32Pipeline(m_device, m_stL0Pl,  shaders.l0FusedSpv, true);
    m_stAtrPipeline = makeWave32Pipeline(m_device, m_stAtrPl, shaders.atrous1Spv, false);
    m_stUpdPipeline = makeWave32Pipeline(m_device, m_stUpdPl, shaders.lrUpdateSpv, false);
    m_stMomPipeline = makeWave32Pipeline(m_device, m_stMomPl, shaders.lrOkMomentsSpv, false);
    m_stHrPipeline  = makeWave32Pipeline(m_device, m_stHrPl,  shaders.hrResolveSpv, false);
}

void UpwaysPipeline::refreshStudentDescriptors() {
    if (m_stDescPool == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage || !m_adaptiveRayBudgetImage ||
        !m_stLrState[0] || !m_stHrState[0]) {
        return;
    }

    const VkImageView irrView  = (m_mlIrradianceView   != VK_NULL_HANDLE) ? m_mlIrradianceView   : m_dummyRgba32ui->getImageView();
    const VkImageView pgView   = (m_mlPrimaryGuideView != VK_NULL_HANDLE) ? m_mlPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView mvView   = (m_mlSurfaceMvView    != VK_NULL_HANDLE) ? m_mlSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView dhdView  = (m_mlDiffHitDistView  != VK_NULL_HANDLE) ? m_mlDiffHitDistView  : m_dummyR8->getImageView();
    const VkImageView vmvView  = (m_mlSpecVmvView      != VK_NULL_HANDLE) ? m_mlSpecVmvView      : m_dummyRg32ui->getImageView();
    const VkImageView skipView = (m_mlSkipCompactView  != VK_NULL_HANDLE) ? m_mlSkipCompactView  : m_dummyR32ui->getImageView();

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(96);
    std::vector<VkDescriptorImageInfo> imgInfos;
    imgInfos.reserve(32);
    std::vector<VkDescriptorBufferInfo> bufInfos;
    bufInfos.reserve(96);

    auto addImg = [&](VkDescriptorSet set, uint32_t binding, VkImageView view) {
        imgInfos.push_back({ VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
            set, binding, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &imgInfos.back(), nullptr, nullptr
        });
    };
    auto addBuf = [&](VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize off, VkDeviceSize range) {
        bufInfos.push_back({ buf, off, range });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
            set, binding, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            nullptr, &bufInfos.back(), nullptr
        });
    };
    auto addWhole = [&](VkDescriptorSet set, uint32_t binding, const Buffer& b) {
        addBuf(set, binding, b.getBuffer(), 0u, VK_WHOLE_SIZE);
    };
    auto addWeight = [&](VkDescriptorSet set, uint32_t binding, size_t sliceIdx) {
        const auto& sl = m_stWeightSlices[sliceIdx];
        addBuf(set, binding, m_stWeightsBuffer->getBuffer(), sl.offset, sl.size);
    };

    for (uint32_t s = 0u; s < 2u; ++s) {
        addImg(m_stPreSets[s], 0u, irrView);
        addImg(m_stPreSets[s], 1u, pgView);
        addImg(m_stPreSets[s], 2u, mvView);
        addImg(m_stPreSets[s], 3u, dhdView);
        addImg(m_stPreSets[s], 4u, vmvView);
        addImg(m_stPreSets[s], 5u, skipView);
        addWhole(m_stPreSets[s], 6u, *m_stLrState[s]);
        addWhole(m_stPreSets[s], 7u, *m_stXIn);
        addWhole(m_stPreSets[s], 8u, *m_stLrAux);
        addWhole(m_stPreSets[s], 9u, *m_stLrWarp);
        addWhole(m_stPreSets[s], 10u, *m_stLrGeom);
    }

    addWhole(m_stDw0Set, 0u, *m_stXIn);
    addWeight(m_stDw0Set, 1u, 0u);
    addWeight(m_stDw0Set, 2u, 1u);
    addWhole(m_stDw0Set, 3u, *m_stTmp0);

    addWhole(m_stPw1Set, 0u, *m_stTmp0);
    addWeight(m_stPw1Set, 1u, 2u);
    addWeight(m_stPw1Set, 2u, 3u);
    addWhole(m_stPw1Set, 3u, *m_stF0);

    addWhole(m_stDw1Set, 0u, *m_stF0);
    addWeight(m_stDw1Set, 1u, 4u);
    addWeight(m_stDw1Set, 2u, 5u);
    addWhole(m_stDw1Set, 3u, *m_stTmp1);

    addWhole(m_stL1Set, 0u, *m_stTmp1);
    addWeight(m_stL1Set, 1u, 6u);
    addWeight(m_stL1Set, 2u, 7u);
    addWeight(m_stL1Set, 3u, 8u);
    addWeight(m_stL1Set, 4u, 9u);
    addWhole(m_stL1Set, 5u, *m_stF1);

    addWhole(m_stL0Set, 0u, *m_stF0);
    addWhole(m_stL0Set, 1u, *m_stF1);
    addWhole(m_stL0Set, 2u, *m_stLrAux);
    addWhole(m_stL0Set, 3u, *m_stLrWarp);
    addWeight(m_stL0Set, 4u, 10u);
    addWeight(m_stL0Set, 5u, 11u);
    addWeight(m_stL0Set, 6u, 12u);
    addWeight(m_stL0Set, 7u, 13u);
    addWhole(m_stL0Set, 8u, *m_stAcc);
    addWhole(m_stL0Set, 9u, *m_stRawOut);

    for (uint32_t s = 0u; s < 2u; ++s) {
        addWhole(m_stAtrSets[s], 0u, *m_stAcc);
        addWhole(m_stAtrSets[s], 1u, *m_stLrGeom);
        addWhole(m_stAtrSets[s], 2u, *m_stLrAux);
        addWhole(m_stAtrSets[s], 3u, *m_stLrWarp);
        addWhole(m_stAtrSets[s], 4u, *m_stFilt1);
        addWhole(m_stAtrSets[s], 5u, *m_stLrState[1u - s]);
    }

    addWhole(m_stUpdSet, 0u, *m_stAcc);
    addWhole(m_stUpdSet, 1u, *m_stFilt1);
    addWhole(m_stUpdSet, 2u, *m_stRawOut);
    addWhole(m_stUpdSet, 3u, *m_stLrAux);
    addWhole(m_stUpdSet, 4u, *m_stLrWarp);
    addWhole(m_stUpdSet, 5u, *m_stLrGeom);
    addWhole(m_stUpdSet, 6u, *m_stResPack);
    addWhole(m_stUpdSet, 7u, *m_stOkLr);
    addImg(m_stUpdSet, 8u, m_cleanRadLrImage->getImageView());
    addImg(m_stUpdSet, 9u, m_adaptiveRayBudgetImage->getImageView());

    addWhole(m_stMomSet, 0u, *m_stOkLr);
    addWhole(m_stMomSet, 1u, *m_stMoments);

    for (uint32_t s = 0u; s < 2u; ++s) {
        for (uint32_t p = 0u; p < 2u; ++p) {
            const VkDescriptorSet hs = m_stHrSets[s * 2u + p];
            const VkBuffer packBuf = (m_bandPackBuffers[p] != VK_NULL_HANDLE)
                ? m_bandPackBuffers[p]
                : m_dummyBandPackBuf->getBuffer();
            const VkDeviceSize packSz = (m_bandPackBuffers[p] != VK_NULL_HANDLE && m_bandPackSizes[p] > 0u)
                ? m_bandPackSizes[p]
                : m_dummyBandPackBuf->getSize();
            addWhole(hs, 0u, *m_stResPack);
            addWhole(hs, 1u, *m_stHrState[s]);
            addWhole(hs, 2u, *m_stHrState[1u - s]);
            addWhole(hs, 3u, *m_stMoments);
            addImg(hs, 4u, m_outputImage->getImageView());
            addBuf(hs, 5u, packBuf, 0u, packSz);
        }
    }

    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void UpwaysPipeline::destroyStudentResources() {
    destroyStudentMsResources();
    if (m_device != VK_NULL_HANDLE) {
        auto destroyPipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE) { vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; }
        };
        auto destroyPl = [&](VkPipelineLayout& pl) {
            if (pl != VK_NULL_HANDLE) { vkDestroyPipelineLayout(m_device, pl, nullptr); pl = VK_NULL_HANDLE; }
        };
        auto destroySl = [&](VkDescriptorSetLayout& sl) {
            if (sl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(m_device, sl, nullptr); sl = VK_NULL_HANDLE; }
        };
        destroyPipe(m_stPrePipeline);
        destroyPipe(m_stDw0Pipeline);
        destroyPipe(m_stPw1Pipeline);
        destroyPipe(m_stDw1Pipeline);
        destroyPipe(m_stL1Pipeline);
        destroyPipe(m_stL0Pipeline);
        destroyPipe(m_stAtrPipeline);
        destroyPipe(m_stUpdPipeline);
        destroyPipe(m_stMomPipeline);
        destroyPipe(m_stHrPipeline);

        destroyPl(m_stPrePl);
        destroyPl(m_stDwPl);
        destroyPl(m_stPw1Pl);
        destroyPl(m_stL1Pl);
        destroyPl(m_stL0Pl);
        destroyPl(m_stAtrPl);
        destroyPl(m_stUpdPl);
        destroyPl(m_stMomPl);
        destroyPl(m_stHrPl);

        if (m_stDescPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(m_device, m_stDescPool, nullptr);
            m_stDescPool = VK_NULL_HANDLE;
        }
        destroySl(m_stPreSl);
        destroySl(m_st4Sl);
        destroySl(m_stL1Sl);
        destroySl(m_stL0Sl);
        destroySl(m_stAtrSl);
        destroySl(m_stUpdSl);
        destroySl(m_stMomSl);
        destroySl(m_stHrSl);
    }
    m_stLrState[0].reset();
    m_stLrState[1].reset();
    m_stHrState[0].reset();
    m_stHrState[1].reset();
    m_stWeightsBuffer.reset();
    m_stXIn.reset();
    m_stLrAux.reset();
    m_stLrWarp.reset();
    m_stLrGeom.reset();
    m_stTmp0.reset();
    m_stF0.reset();
    m_stTmp1.reset();
    m_stF1.reset();
    m_stAcc.reset();
    m_stRawOut.reset();
    m_stFilt1.reset();
    m_stOkLr.reset();
    m_stMoments.reset();
    m_stResPack.reset();
}

void UpwaysPipeline::recordStudentFrame(
    VkCommandBuffer cmd,
    uint32_t qSlot,
    uint32_t frameIndex,
    bool resetHistory,
    glm::vec2 jitter,
    float exposureScale,
    const UpwaysBandParams& band,
    const UpwaysCameraMotion& cameraMotion,
    uint32_t flags
) {
    if (m_stIsMs) {
        recordStudentMsFrame(cmd, qSlot, frameIndex, resetHistory, jitter, exposureScale, band, cameraMotion, flags);
        return;
    }
    const uint32_t stSlot = m_stSlot & 1u;
    const uint32_t packSlot = band.bandPackSlot % 2u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    const float aspect = (cameraMotion.camMotionParams.x > 1e-4f)
        ? cameraMotion.camMotionParams.x
        : (static_cast<float>(m_inputWidth) / static_cast<float>(std::max(fullLrH, 1u)));
    const glm::vec2 prevJit = (cameraMotion.camMotionParams.y > 0.5f)
        ? glm::vec2(cameraMotion.camMotionParams.z, cameraMotion.camMotionParams.w)
        : (resetHistory ? jitter : m_stPrevJitter);

    // 1. Pre: live G-buffer unpack + demodulation + reprojection + LR input pack
    {
        StPrePc pc{};
        pc.w = static_cast<int32_t>(m_inputWidth);
        pc.h = static_cast<int32_t>(m_inputHeight);
        pc.stride = static_cast<int32_t>(m_stLrStride);
        pc.fullW = static_cast<int32_t>(m_inputWidth);
        pc.fullH = static_cast<int32_t>(fullLrH);
        pc.bandLrY0 = band.bandLrY0;
        pc.jitterX = jitter.x;
        pc.jitterY = jitter.y;
        pc.prevJitterX = prevJit.x;
        pc.prevJitterY = prevJit.y;
        pc.quat[0] = cameraMotion.prevToCurrViewQuat.x;
        pc.quat[1] = cameraMotion.prevToCurrViewQuat.y;
        pc.quat[2] = cameraMotion.prevToCurrViewQuat.z;
        pc.quat[3] = cameraMotion.prevToCurrViewQuat.w;
        pc.transFov[0] = cameraMotion.currToPrevTransView.x;
        pc.transFov[1] = cameraMotion.currToPrevTransView.y;
        pc.transFov[2] = cameraMotion.currToPrevTransView.z;
        pc.transFov[3] = cameraMotion.currToPrevTransView.w;
        pc.aspect = aspect;
        pc.resetHistory = resetHistory ? 1u : 0u;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stPrePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stPrePl, 0u, 1u, &m_stPreSets[stSlot], 0u, nullptr);
        vkCmdPushConstants(cmd, m_stPrePl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, m_stLrStride / 16u, (m_inputHeight + 7u) / 8u, 1u);
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
        }
        cmdComputeBarrier(cmd);
    }

    // 2. L0 depthwise 3x3
    {
        const StDwPc pc{
            static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride),
            static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride)
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stDw0Pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stDwPl, 0u, 1u, &m_stDw0Set, 0u, nullptr);
        vkCmdPushConstants(cmd, m_stDwPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, m_stLrStride / 16u, (m_inputHeight + 7u) / 8u, 1u);
        cmdComputeBarrier(cmd);
    }

    // 3. L0 pointwise Wave32 FP16 WMMA
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stPw1Pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stPw1Pl, 0u, 1u, &m_stPw1Set, 0u, nullptr);
        vkCmdDispatch(cmd, m_stLrStride / 16u, m_inputHeight, 1u);
        cmdComputeBarrier(cmd);
    }

    // 4. L1 avgpool 2x2 + depthwise 3x3
    {
        const StDwPc pc{
            static_cast<int32_t>(m_stL1W), static_cast<int32_t>(m_stL1H), static_cast<int32_t>(m_stL1Stride),
            static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride)
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stDw1Pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stDwPl, 0u, 1u, &m_stDw1Set, 0u, nullptr);
        vkCmdPushConstants(cmd, m_stDwPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, m_stL1Stride / 16u, (m_stL1H + 7u) / 8u, 1u);
        cmdComputeBarrier(cmd);
    }

    // 5. L1 fused Wave32 FP16 WMMA chain
    {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stL1Pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stL1Pl, 0u, 1u, &m_stL1Set, 0u, nullptr);
        vkCmdDispatch(cmd, m_stL1Stride / 16u, m_stL1H, 1u);
        cmdComputeBarrier(cmd);
    }

    // 6. L0 fused Wave32 FP16 WMMA decoder + EMA
    {
        const StL0Pc pc{
            static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride),
            static_cast<int32_t>(m_stL1W), static_cast<int32_t>(m_stL1H), static_cast<int32_t>(m_stL1Stride),
            resetHistory ? 1u : 0u
        };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stL0Pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stL0Pl, 0u, 1u, &m_stL0Set, 0u, nullptr);
        vkCmdPushConstants(cmd, m_stL0Pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, m_stLrStride / 16u, m_inputHeight, 1u);
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 2u);
        }
        cmdComputeBarrier(cmd);
    }

    // 7. LR dilation-1 bilateral + state commit
    {
        const StLrPc pc{ static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride) };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stAtrPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stAtrPl, 0u, 1u, &m_stAtrSets[stSlot], 0u, nullptr);
        vkCmdPushConstants(cmd, m_stAtrPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (m_inputWidth + 15u) / 16u, (m_inputHeight + 7u) / 8u, 1u);
        cmdComputeBarrier(cmd);
    }

    // 8. LR multiscale bilateral + remodulation + uCleanRadLr + uAdaptiveRayBudget
    {
        const StUpdPc pc{ static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride), flags };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stUpdPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stUpdPl, 0u, 1u, &m_stUpdSet, 0u, nullptr);
        vkCmdPushConstants(cmd, m_stUpdPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (m_inputWidth + 15u) / 16u, (m_inputHeight + 7u) / 8u, 1u);
        cmdComputeBarrier(cmd);
    }

    // 9. LR 3x3 Oklab moments
    {
        const StLrPc pc{ static_cast<int32_t>(m_inputWidth), static_cast<int32_t>(m_inputHeight), static_cast<int32_t>(m_stLrStride) };
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stMomPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stMomPl, 0u, 1u, &m_stMomSet, 0u, nullptr);
        vkCmdPushConstants(cmd, m_stMomPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (m_inputWidth + 15u) / 16u, (m_inputHeight + 7u) / 8u, 1u);
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 3u);
        }
        cmdComputeBarrier(cmd);
    }

    // 10. Compact 4-ch HR resolve + uOutHdr / mGPU band pack
    {
        StHrPc pc{};
        pc.lrW = static_cast<int32_t>(m_inputWidth);
        pc.lrH = static_cast<int32_t>(m_inputHeight);
        pc.lrStride = static_cast<int32_t>(m_stLrStride);
        pc.hrW = static_cast<int32_t>(m_outputWidth);
        pc.hrH = static_cast<int32_t>(m_outputHeight);
        pc.fullLrH = static_cast<int32_t>(fullLrH);
        pc.fullHrW = static_cast<int32_t>(m_outputWidth);
        pc.fullHrH = static_cast<int32_t>(fullHrH);
        pc.bandLrY0 = band.bandLrY0;
        pc.bandHrY0 = band.bandHrY0;
        pc.keepHrYStart = band.keepHrYStart;
        pc.keepHrYEnd = (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight;
        pc.jitterX = jitter.x;
        pc.jitterY = jitter.y;
        pc.exposureScale = exposureScale;
        pc.flags = flags;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stHrPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stHrPl, 0u, 1u, &m_stHrSets[stSlot * 2u + packSlot], 0u, nullptr);
        vkCmdPushConstants(cmd, m_stHrPl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (m_outputWidth + 15u) / 16u, (m_outputHeight + 7u) / 8u, 1u);
    }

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
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 4u);
        m_querySlotPending[qSlot] = true;
    }
    m_stPrevJitter = jitter;
    m_stSlot ^= 1u;
}

void UpwaysPipeline::initStudentMsStaticResources(
    const UpwaysStudentShaders& shaders,
    const std::vector<uint8_t>& raw,
    const std::string& weightsPath
) {
    if (!shaders.validMs()) {
        throw std::runtime_error("UpwaysPipeline: UWSW v2 weights found but UpwaysStudentMS SPIR-V shaders are incomplete.");
    }
    if (raw.size() < 28u) {
        throw std::runtime_error("UpwaysPipeline: Truncated UWSW v2 header in " + weightsPath);
    }
    uint32_t wHdr[6]{};
    std::memcpy(wHdr, raw.data() + 4u, sizeof(wHdr));
    if (wHdr[0] != 2u || wHdr[1] != 1u || wHdr[2] != 16u || wHdr[3] != 32u || wHdr[4] != 48u) {
        throw std::runtime_error("UpwaysPipeline: Expected UWSW v2 slim (16/32/48) weights in " + weightsPath);
    }
    m_stIsMs = true;

    const VkDeviceSize align = m_minStorageOffsetAlign;
    std::vector<uint8_t> alignedBlob;
    m_msWeightSlices.clear();
    size_t srcOff = 28u;
    auto pushSlice = [&](size_t bytes) {
        if (srcOff + bytes > raw.size()) {
            throw std::runtime_error("UpwaysPipeline: Truncated UWSW v2 weights payload in " + weightsPath);
        }
        const VkDeviceSize dstOff = ((static_cast<VkDeviceSize>(alignedBlob.size()) + align - 1u) / align) * align;
        alignedBlob.resize(static_cast<size_t>(dstOff) + bytes, 0u);
        std::memcpy(alignedBlob.data() + dstOff, raw.data() + srcOff, bytes);
        m_msWeightSlices.push_back({ dstOff, static_cast<VkDeviceSize>(bytes) });
        srcOff += bytes;
    };
    auto pushPw = [&](uint32_t inC, uint32_t outC) {
        pushSlice(size_t(inC) * outC * 2u);
        pushSlice(size_t(outC) * 4u);
    };
    auto pushBlk = [&](uint32_t c, uint32_t hid) {
        pushSlice(size_t(9u) * c * 2u);
        pushSlice(size_t(c) * 4u);
        pushSlice(size_t(c) * hid * 2u);
        pushSlice(size_t(hid) * 4u);
        pushSlice(size_t(hid) * c * 2u);
        pushSlice(size_t(c) * 4u);
        pushSlice(size_t(c) * 4u);
    };
    auto readPen = [&](std::array<float, 6>& dst) {
        if (srcOff + sizeof(dst) > raw.size()) {
            throw std::runtime_error("UpwaysPipeline: Truncated UWSW v2 penalty weights in " + weightsPath);
        }
        std::memcpy(dst.data(), raw.data() + srcOff, sizeof(dst));
        srcOff += sizeof(dst);
    };

    pushPw(16u, 16u);      // 0, 1: l0Stem
    pushPw(32u, 32u);      // 2, 3: l1Down
    pushBlk(32u, 48u);     // 4..10: l1Enc0
    pushBlk(48u, 64u);     // 11..17: l2Blk0
    pushBlk(48u, 64u);     // 18..24: l2Blk1
    pushPw(48u, 32u);      // 25, 26: l2Head
    readPen(m_msPenL2);
    pushPw(80u, 32u);      // 27, 28: l1DecPw
    pushBlk(32u, 48u);     // 29..35: l1Dec0
    pushPw(32u, 32u);      // 36, 37: l1Head
    readPen(m_msPenL1);
    pushPw(48u, 32u);      // 38, 39: l0DecPw1
    pushPw(32u, 64u);      // 40, 41: l0OutHead

    m_stWeightsBuffer = std::make_unique<Buffer>(
        m_allocator,
        static_cast<VkDeviceSize>(alignedBlob.size()),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    m_stWeightsBuffer->copyFrom(alignedBlob.data(), alignedBlob.size());

    const auto img = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const auto buf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    m_msSl2     = makeComputeSetLayout(m_device, { buf, buf });
    m_msSl5     = makeComputeSetLayout(m_device, { buf, buf, buf, buf, buf });
    m_msSl7     = makeComputeSetLayout(m_device, { buf, buf, buf, buf, buf, buf, buf });
    m_msSlPre   = makeComputeSetLayout(m_device, { img, img, img, img, img, img, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    m_msSlResLr = makeComputeSetLayout(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, img, img });
    m_msSl12    = makeComputeSetLayout(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    m_stL1Sl    = makeComputeSetLayout(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf });
    m_stHrSl    = makeComputeSetLayout(m_device, { buf, buf, buf, buf, img, buf });

    m_msPlPre   = makeComputePipeLayout(m_device, m_msSlPre,   sizeof(MsPrePc));
    m_msPlPool  = makeComputePipeLayout(m_device, m_msSl7,     sizeof(MsPoolPc));
    m_msPlPw    = makeComputePipeLayout(m_device, m_msSl5,     sizeof(MsPwPc));
    m_msPlBlk   = makeComputePipeLayout(m_device, m_stL1Sl,    sizeof(MsBlkPc));
    m_msPlFilt  = makeComputePipeLayout(m_device, m_msSl5,     sizeof(MsFiltPc));
    m_msPlUpL2  = makeComputePipeLayout(m_device, m_stL1Sl,    sizeof(MsUpL2Pc));
    m_msPlL0Dec = makeComputePipeLayout(m_device, m_msSl12,    sizeof(MsL0DecPc));
    m_msPlResLr = makeComputePipeLayout(m_device, m_msSlResLr, sizeof(MsResLrPc));
    m_msPlOkMom = makeComputePipeLayout(m_device, m_msSl2,     sizeof(MsOkMomPc));
    m_msPlHr    = makeComputePipeLayout(m_device, m_stHrSl,    sizeof(MsHrPc));

    std::array<VkDescriptorPoolSize, 2> poolSizes{
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64u },
        VkDescriptorPoolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512u }
    };
    VkDescriptorPoolCreateInfo dpInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpInfo.maxSets = 40u;
    dpInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    dpInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &dpInfo, nullptr, &m_msDescPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to create MS descriptor pool!");
    }

    std::vector<VkDescriptorSetLayout> allocLayouts;
    allocLayouts.reserve(40u);
    for (int ph = 0; ph < 2; ++ph) {
        for (VkDescriptorSetLayout sl : {
                m_msSlPre, m_msSl7, m_msSl7,
                m_msSl5, m_stL1Sl, m_msSl5, m_stL1Sl, m_stL1Sl, m_msSl5,
                m_msSl5, m_msSl5, m_stL1Sl, m_stL1Sl, m_msSl5, m_msSl5,
                m_msSl12, m_msSlResLr, m_msSl2, m_stHrSl, m_stHrSl }) {
            allocLayouts.push_back(sl);
        }
    }
    m_msSets.resize(40u, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_msDescPool;
    allocInfo.descriptorSetCount = static_cast<uint32_t>(allocLayouts.size());
    allocInfo.pSetLayouts = allocLayouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, m_msSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysPipeline: Failed to allocate MS descriptor sets!");
    }
}

void UpwaysPipeline::initStudentMsLrBuffers() {
    m_stLrStride = (m_inputWidth + 63u) & ~63u;
    m_stPadH     = (m_inputHeight + 7u) & ~7u;
    m_stL1W      = m_stLrStride / 2u;
    m_stL1H      = m_stPadH / 2u;
    m_stL1Stride = m_stL1W;
    m_stL2W      = m_stL1W / 2u;
    m_stL2H      = m_stL1H / 2u;

    const VkDeviceSize lrN = static_cast<VkDeviceSize>(m_stLrStride) * m_stPadH;
    const VkDeviceSize l1N = static_cast<VkDeviceSize>(m_stL1W) * m_stL1H;
    const VkDeviceSize l2N = static_cast<VkDeviceSize>(m_stL2W) * m_stL2H;
    const auto ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto ssboZero = ssbo | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto mk = [&](VkDeviceSize bytes, VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        return std::make_unique<Buffer>(m_allocator, bytes, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    };

    m_stLrState[0] = mk(lrN * 2u * 16u, ssboZero);
    m_stLrState[1] = mk(lrN * 2u * 16u, ssboZero);
    m_msRadRemod   = mk(lrN * 16u);
    m_msGuidesL0   = mk(lrN * 16u);
    m_msRadCurWarp = mk(lrN * 2u * 16u);
    m_msRadAccBase = mk(lrN * 16u);
    m_msPreAux     = mk(lrN * 16u);
    m_stF0         = mk(lrN * 2u * 16u);
    m_msH0         = mk(lrN * 4u * 16u);
    m_msRadAcc     = mk(lrN * 16u);
    m_stResPack    = mk(lrN * 2u * 16u);
    m_stMoments    = mk(lrN * 16u);

    m_msGuidesL1   = mk(l1N * 16u);
    m_msRadL1      = mk(l1N * 2u * 16u);
    m_msAuxL1      = mk(l1N * 4u);
    m_msGL1        = mk(l1N * 2u * 16u);
    m_msL1A        = mk(l1N * 4u * 16u);
    m_msL1B        = mk(l1N * 4u * 16u);
    m_msL2AtL1     = mk(l1N * 16u);
    m_msL1Head     = mk(l1N * 4u * 16u);
    m_msRadFiltL1  = mk(l1N * 2u * 16u);

    m_msGuidesL2   = mk(l2N * 16u);
    m_msRadL2      = mk(l2N * 2u * 16u);
    m_msAuxL2      = mk(l2N * 4u);
    m_msGL2        = mk(l2N * 2u * 16u);
    m_msL2A        = mk(l2N * 6u * 16u);
    m_msL2B        = mk(l2N * 6u * 16u);
    m_msL2Head     = mk(l2N * 4u * 16u);
    m_msRadL2Tmp   = mk(l2N * 16u);
    m_msRadL2Filt  = mk(l2N * 16u);

    m_stLrBuffersZeroed = false;
}

void UpwaysPipeline::createStudentMsPipelines(const UpwaysStudentShaders& s) {
    m_msPrePipe      = makeWave32Pipeline(m_device, m_msPlPre,   s.msPreSpv, false);
    m_msPool1Pipe    = makeWave32Pipeline(m_device, m_msPlPool,  s.msPool1Spv, false);
    m_msPool2Pipe    = makeWave32Pipeline(m_device, m_msPlPool,  s.msPool2Spv, false);
    m_msL1DownPipe   = makeWave32Pipeline(m_device, m_msPlPw,    s.msPwL1DownSpv, true);
    m_msL1BlkD1Pipe  = makeWave32Pipeline(m_device, m_msPlBlk,   s.msBlkL1D1Spv, true);
    m_msL2CatPipe    = makeWave32Pipeline(m_device, m_msPlPw,    s.msPwL2CatSpv, true);
    m_msL2BlkD1Pipe  = makeWave32Pipeline(m_device, m_msPlBlk,   s.msBlkL2D1Spv, true);
    m_msL2BlkD2Pipe  = makeWave32Pipeline(m_device, m_msPlBlk,   s.msBlkL2D2Spv, true);
    m_msL2HeadPipe   = makeWave32Pipeline(m_device, m_msPlPw,    s.msPwL2HeadSpv, true);
    m_msFiltL2_1Pipe = makeWave32Pipeline(m_device, m_msPlFilt,  s.msFiltL2_1Spv, false);
    m_msFiltL2_2Pipe = makeWave32Pipeline(m_device, m_msPlFilt,  s.msFiltL2_2Spv, false);
    m_msUpL2DecPipe  = makeWave32Pipeline(m_device, m_msPlUpL2,  s.msUpL2L1DecSpv, true);
    m_msL1HeadPipe   = makeWave32Pipeline(m_device, m_msPlPw,    s.msPwL1HeadSpv, true);
    m_msFiltL1Pipe   = makeWave32Pipeline(m_device, m_msPlFilt,  s.msFiltL1Spv, false);
    m_msL0DecPipe    = makeWave32Pipeline(m_device, m_msPlL0Dec, s.msL0DecSpv, true);
    m_msResLrPipe    = makeWave32Pipeline(m_device, m_msPlResLr, s.msResolveLrSpv, true);
    m_msOkMomPipe    = makeWave32Pipeline(m_device, m_msPlOkMom, s.msOkMomentsSpv, false);
    m_msHrPipe       = makeWave32Pipeline(m_device, m_msPlHr,    s.msHrResolveSpv, false);
}

void UpwaysPipeline::refreshStudentMsDescriptors() {
    if (m_msDescPool == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage || !m_adaptiveRayBudgetImage ||
        !m_stLrState[0] || !m_stHrState[0]) {
        return;
    }

    const VkImageView irrView  = (m_mlIrradianceView   != VK_NULL_HANDLE) ? m_mlIrradianceView   : m_dummyRgba32ui->getImageView();
    const VkImageView pgView   = (m_mlPrimaryGuideView != VK_NULL_HANDLE) ? m_mlPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView mvView   = (m_mlSurfaceMvView    != VK_NULL_HANDLE) ? m_mlSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView dhdView  = (m_mlDiffHitDistView  != VK_NULL_HANDLE) ? m_mlDiffHitDistView  : m_dummyR8->getImageView();
    const VkImageView vmvView  = (m_mlSpecVmvView      != VK_NULL_HANDLE) ? m_mlSpecVmvView      : m_dummyRg32ui->getImageView();
    const VkImageView skipView = (m_mlSkipCompactView  != VK_NULL_HANDLE) ? m_mlSkipCompactView  : m_dummyR32ui->getImageView();

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(400);
    std::vector<VkDescriptorImageInfo> imgInfos;
    imgInfos.reserve(64);
    std::vector<VkDescriptorBufferInfo> bufInfos;
    bufInfos.reserve(400);

    auto addImg = [&](VkDescriptorSet set, uint32_t binding, VkImageView view) {
        imgInfos.push_back({ VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
            set, binding, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            &imgInfos.back(), nullptr, nullptr
        });
    };
    auto addBuf = [&](VkDescriptorSet set, uint32_t binding, VkBuffer buf, VkDeviceSize off, VkDeviceSize range) {
        bufInfos.push_back({ buf, off, range });
        writes.push_back({
            VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr,
            set, binding, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            nullptr, &bufInfos.back(), nullptr
        });
    };
    auto whole = [&](const Buffer& b) -> std::pair<VkBuffer, VkDeviceSize> {
        return { b.getBuffer(), VK_WHOLE_SIZE };
    };
    auto wSlice = [&](size_t idx) -> std::pair<VkBuffer, VkDeviceSize> {
        return { m_stWeightsBuffer->getBuffer(), idx };
    };
    auto bindBufs = [&](VkDescriptorSet set, std::initializer_list<std::pair<VkBuffer, VkDeviceSize>> list) {
        uint32_t b = 0u;
        for (auto [buf, sz] : list) {
            if (buf == m_stWeightsBuffer->getBuffer() && sz != VK_WHOLE_SIZE) {
                const auto& sl = m_msWeightSlices[static_cast<size_t>(sz)];
                addBuf(set, b++, buf, sl.offset, sl.size);
            } else {
                addBuf(set, b++, buf, 0u, sz);
            }
        }
    };

    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        const uint32_t base = ph * 20u;
        const Buffer& lrPrev = *m_stLrState[ph];
        const Buffer& lrNext = *m_stLrState[1u - ph];
        const Buffer& hrPrev = *m_stHrState[ph];
        const Buffer& hrNext = *m_stHrState[1u - ph];

        // 0: fused pre (6 imgs + 9 bufs)
        addImg(m_msSets[base + 0u], 0u, irrView);
        addImg(m_msSets[base + 0u], 1u, pgView);
        addImg(m_msSets[base + 0u], 2u, mvView);
        addImg(m_msSets[base + 0u], 3u, dhdView);
        addImg(m_msSets[base + 0u], 4u, vmvView);
        addImg(m_msSets[base + 0u], 5u, skipView);
        {
            uint32_t b = 6u;
            for (auto [buf, sz] : { whole(lrPrev), wSlice(0), wSlice(1), whole(*m_stF0), whole(*m_msGuidesL0), whole(*m_msRadRemod), whole(*m_msRadCurWarp), whole(*m_msRadAccBase), whole(*m_msPreAux) }) {
                if (buf == m_stWeightsBuffer->getBuffer() && sz != VK_WHOLE_SIZE) {
                    const auto& sl = m_msWeightSlices[static_cast<size_t>(sz)];
                    addBuf(m_msSets[base + 0u], b++, buf, sl.offset, sl.size);
                } else {
                    addBuf(m_msSets[base + 0u], b++, buf, 0u, sz);
                }
            }
        }

        bindBufs(m_msSets[base + 1u],  { whole(*m_msGuidesL0), whole(*m_msRadAccBase), whole(*m_msPreAux), whole(*m_msGuidesL1), whole(*m_msRadL1), whole(*m_msAuxL1), whole(*m_msGL1) });
        bindBufs(m_msSets[base + 2u],  { whole(*m_msGuidesL1), whole(*m_msRadL1), whole(*m_msAuxL1), whole(*m_msGuidesL2), whole(*m_msRadL2), whole(*m_msAuxL2), whole(*m_msGL2) });
        bindBufs(m_msSets[base + 3u],  { whole(*m_stF0), whole(*m_msGL1), wSlice(2), wSlice(3), whole(*m_msL1A) });
        bindBufs(m_msSets[base + 4u],  { whole(*m_msL1A), wSlice(4), wSlice(5), wSlice(6), wSlice(7), wSlice(8), wSlice(9), wSlice(10), whole(*m_msL1B) });
        bindBufs(m_msSets[base + 5u],  { whole(*m_msL1B), whole(*m_msGL2), wSlice(0), wSlice(1), whole(*m_msL2A) });
        bindBufs(m_msSets[base + 6u],  { whole(*m_msL2A), wSlice(11), wSlice(12), wSlice(13), wSlice(14), wSlice(15), wSlice(16), wSlice(17), whole(*m_msL2B) });
        bindBufs(m_msSets[base + 7u],  { whole(*m_msL2B), wSlice(18), wSlice(19), wSlice(20), wSlice(21), wSlice(22), wSlice(23), wSlice(24), whole(*m_msL2A) });
        bindBufs(m_msSets[base + 8u],  { whole(*m_msL2A), whole(*m_msL2A), wSlice(25), wSlice(26), whole(*m_msL2Head) });
        bindBufs(m_msSets[base + 9u],  { whole(*m_msRadL2), whole(*m_msL2Head), whole(*m_msGuidesL2), whole(*m_msRadL2), whole(*m_msRadL2Tmp) });
        bindBufs(m_msSets[base + 10u], { whole(*m_msRadL2Tmp), whole(*m_msL2Head), whole(*m_msGuidesL2), whole(*m_msRadL2), whole(*m_msRadL2Filt) });
        bindBufs(m_msSets[base + 11u], { whole(*m_msL1B), whole(*m_msL2A), whole(*m_msRadL2Filt), whole(*m_msGuidesL1), whole(*m_msGuidesL2), wSlice(27), wSlice(28), whole(*m_msL1A), whole(*m_msL2AtL1) });
        bindBufs(m_msSets[base + 12u], { whole(*m_msL1A), wSlice(29), wSlice(30), wSlice(31), wSlice(32), wSlice(33), wSlice(34), wSlice(35), whole(*m_msL1B) });
        bindBufs(m_msSets[base + 13u], { whole(*m_msL1B), whole(*m_msL1B), wSlice(36), wSlice(37), whole(*m_msL1Head) });
        bindBufs(m_msSets[base + 14u], { whole(*m_msRadL1), whole(*m_msL1Head), whole(*m_msGuidesL1), whole(*m_msL2AtL1), whole(*m_msRadFiltL1) });
        bindBufs(m_msSets[base + 15u], { whole(*m_stF0), whole(*m_msL1B), whole(*m_msGuidesL0), whole(*m_msGuidesL1), wSlice(38), wSlice(39), wSlice(40), wSlice(41), whole(*m_msRadCurWarp), whole(*m_msPreAux), whole(*m_msH0), whole(*m_msRadAcc) });

        // 16: resolve_lr (11 bufs + 2 imgs)
        bindBufs(m_msSets[base + 16u], { whole(*m_msRadAcc), whole(*m_msH0), wSlice(40), wSlice(41), whole(*m_msGuidesL0), whole(*m_msGuidesL1), whole(*m_msRadFiltL1), whole(*m_msPreAux), whole(*m_msRadRemod), whole(lrNext), whole(*m_stResPack) });
        addImg(m_msSets[base + 16u], 11u, m_cleanRadLrImage->getImageView());
        addImg(m_msSets[base + 16u], 12u, m_adaptiveRayBudgetImage->getImageView());

        // 17: okmoments
        bindBufs(m_msSets[base + 17u], { whole(*m_stResPack), whole(*m_stMoments) });

        // 18, 19: hr_resolve for bandPack slot 0 and 1
        for (uint32_t p = 0u; p < 2u; ++p) {
            const VkDescriptorSet hs = m_msSets[base + 18u + p];
            const VkBuffer packBuf = (m_bandPackBuffers[p] != VK_NULL_HANDLE)
                ? m_bandPackBuffers[p]
                : m_dummyBandPackBuf->getBuffer();
            const VkDeviceSize packSz = (m_bandPackBuffers[p] != VK_NULL_HANDLE && m_bandPackSizes[p] > 0u)
                ? m_bandPackSizes[p]
                : m_dummyBandPackBuf->getSize();
            addBuf(hs, 0u, m_stResPack->getBuffer(), 0u, VK_WHOLE_SIZE);
            addBuf(hs, 1u, m_stMoments->getBuffer(), 0u, VK_WHOLE_SIZE);
            addBuf(hs, 2u, hrPrev.getBuffer(), 0u, VK_WHOLE_SIZE);
            addBuf(hs, 3u, hrNext.getBuffer(), 0u, VK_WHOLE_SIZE);
            addImg(hs, 4u, m_outputImage->getImageView());
            addBuf(hs, 5u, packBuf, 0u, packSz);
        }
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void UpwaysPipeline::destroyStudentMsResources() {
    if (m_device != VK_NULL_HANDLE) {
        auto destroyPipe = [&](VkPipeline& p) {
            if (p != VK_NULL_HANDLE) { vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; }
        };
        auto destroyPl = [&](VkPipelineLayout& pl) {
            if (pl != VK_NULL_HANDLE) { vkDestroyPipelineLayout(m_device, pl, nullptr); pl = VK_NULL_HANDLE; }
        };
        auto destroySl = [&](VkDescriptorSetLayout& sl) {
            if (sl != VK_NULL_HANDLE) { vkDestroyDescriptorSetLayout(m_device, sl, nullptr); sl = VK_NULL_HANDLE; }
        };
        for (VkPipeline* p : {
                &m_msPrePipe, &m_msPool1Pipe, &m_msPool2Pipe,
                &m_msL1DownPipe, &m_msL1BlkD1Pipe, &m_msL2CatPipe,
                &m_msL2BlkD1Pipe, &m_msL2BlkD2Pipe, &m_msL2HeadPipe, &m_msFiltL2_1Pipe,
                &m_msFiltL2_2Pipe, &m_msUpL2DecPipe, &m_msL1HeadPipe,
                &m_msFiltL1Pipe, &m_msL0DecPipe, &m_msResLrPipe, &m_msOkMomPipe, &m_msHrPipe }) {
            destroyPipe(*p);
        }
        for (VkPipelineLayout* pl : {
                &m_msPlPre, &m_msPlPool, &m_msPlPw, &m_msPlBlk, &m_msPlFilt,
                &m_msPlUpL2, &m_msPlL0Dec, &m_msPlResLr, &m_msPlOkMom, &m_msPlHr }) {
            destroyPl(*pl);
        }
        if (m_msDescPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(m_device, m_msDescPool, nullptr);
            m_msDescPool = VK_NULL_HANDLE;
        }
        m_msSets.clear();
        for (VkDescriptorSetLayout* sl : {
                &m_msSl2, &m_msSl5, &m_msSl7, &m_msSlPre, &m_msSlResLr, &m_msSl12 }) {
            destroySl(*sl);
        }
    }
    m_msRadRemod.reset(); m_msGuidesL0.reset(); m_msRadCurWarp.reset(); m_msRadAccBase.reset(); m_msPreAux.reset();
    m_msGuidesL1.reset(); m_msRadL1.reset(); m_msAuxL1.reset(); m_msGL1.reset();
    m_msGuidesL2.reset(); m_msRadL2.reset(); m_msAuxL2.reset(); m_msGL2.reset();
    m_msL1A.reset(); m_msL1B.reset(); m_msL2A.reset(); m_msL2B.reset();
    m_msL2Head.reset(); m_msRadL2Tmp.reset(); m_msRadL2Filt.reset();
    m_msL2AtL1.reset(); m_msL1Head.reset(); m_msRadFiltL1.reset();
    m_msH0.reset(); m_msRadAcc.reset();
}

void UpwaysPipeline::recordStudentMsFrame(
    VkCommandBuffer cmd,
    uint32_t qSlot,
    uint32_t /*frameIndex*/,
    bool resetHistory,
    glm::vec2 jitter,
    float exposureScale,
    const UpwaysBandParams& band,
    const UpwaysCameraMotion& cameraMotion,
    uint32_t flags
) {
    const uint32_t stSlot = m_stSlot & 1u;
    const uint32_t packSlot = band.bandPackSlot % 2u;
    const uint32_t base = stSlot * 20u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    const float aspect = (cameraMotion.camMotionParams.x > 1e-4f)
        ? cameraMotion.camMotionParams.x
        : (static_cast<float>(m_inputWidth) / static_cast<float>(std::max(fullLrH, 1u)));
    const glm::vec2 prevJit = (cameraMotion.camMotionParams.y > 0.5f)
        ? glm::vec2(cameraMotion.camMotionParams.z, cameraMotion.camMotionParams.w)
        : (resetHistory ? jitter : m_stPrevJitter);

    auto disp = [&](uint32_t off, VkPipeline pipe, VkPipelineLayout pl, uint32_t gx, uint32_t gy, const auto& pc) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &m_msSets[base + off], 0u, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
        cmdComputeBarrier(cmd);
    };
    const uint32_t gxLrPad = (m_stLrStride + 15u) / 16u, gyLrPad = (m_stPadH + 7u) / 8u;
    const uint32_t gxLr = (m_inputWidth + 15u) / 16u, gyLr = (m_inputHeight + 7u) / 8u;
    const uint32_t gxL1 = (m_stL1W + 15u) / 16u, gyL1 = (m_stL1H + 7u) / 8u;
    const uint32_t gxL2 = (m_stL2W + 15u) / 16u, gyL2 = (m_stL2H + 7u) / 8u;

    // 1. Fused Demod + Pre + L0 Stem (prepMs)
    MsPrePc prePc{
        int32_t(m_inputWidth), int32_t(m_inputHeight), int32_t(m_stLrStride), int32_t(m_stPadH),
        int32_t(m_inputWidth), int32_t(fullLrH), band.bandLrY0, aspect, resetHistory ? 1u : 0u, 0u,
        jitter.x, jitter.y, prevJit.x, prevJit.y, 0u, 0u,
        { cameraMotion.prevToCurrViewQuat.x, cameraMotion.prevToCurrViewQuat.y, cameraMotion.prevToCurrViewQuat.z, cameraMotion.prevToCurrViewQuat.w },
        { cameraMotion.currToPrevTransView.x, cameraMotion.currToPrevTransView.y, cameraMotion.currToPrevTransView.z, cameraMotion.currToPrevTransView.w }
    };
    disp(0u, m_msPrePipe, m_msPlPre, gxLrPad, gyLrPad, prePc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
    }

    // 2. Multiscale Pool + Encoder + L2 Bottleneck + Decoder + L1/L2 Filters (denoiserMs)
    disp(1u, m_msPool1Pipe, m_msPlPool, gxL1, gyL1, MsPoolPc{ int32_t(m_stL1W), int32_t(m_stL1H), int32_t(m_stLrStride), int32_t(m_stPadH) });
    disp(2u, m_msPool2Pipe, m_msPlPool, gxL2, gyL2, MsPoolPc{ int32_t(m_stL2W), int32_t(m_stL2H), int32_t(m_stL1W), int32_t(m_stL1H) });
    disp(3u, m_msL1DownPipe, m_msPlPw, m_stL1W / 16u, m_stL1H, MsPwPc{ int32_t(m_stL1W), int32_t(m_stL1H), int32_t(m_stLrStride), int32_t(m_stPadH) });
    disp(4u, m_msL1BlkD1Pipe, m_msPlBlk, m_stL1W / 16u, m_stL1H / 2u, MsBlkPc{ int32_t(m_stL1W), int32_t(m_stL1H), 1 });
    disp(5u, m_msL2CatPipe, m_msPlPw, m_stL2W / 16u, m_stL2H, MsPwPc{ int32_t(m_stL2W), int32_t(m_stL2H), int32_t(m_stL1W), int32_t(m_stL1H) });
    disp(6u, m_msL2BlkD1Pipe, m_msPlBlk, m_stL2W / 16u, m_stL2H / 2u, MsBlkPc{ int32_t(m_stL2W), int32_t(m_stL2H), 1 });
    disp(7u, m_msL2BlkD2Pipe, m_msPlBlk, m_stL2W / 16u, m_stL2H / 2u, MsBlkPc{ int32_t(m_stL2W), int32_t(m_stL2H), 2 });
    disp(8u, m_msL2HeadPipe, m_msPlPw, m_stL2W / 16u, m_stL2H, MsPwPc{ int32_t(m_stL2W), int32_t(m_stL2H), int32_t(m_stL2W), int32_t(m_stL2H) });
    disp(9u, m_msFiltL2_1Pipe, m_msPlFilt, gxL2, gyL2, MsFiltPc{ int32_t(m_stL2W), int32_t(m_stL2H) });
    disp(10u, m_msFiltL2_2Pipe, m_msPlFilt, gxL2, gyL2, MsFiltPc{ int32_t(m_stL2W), int32_t(m_stL2H) });
    MsUpL2Pc upL2Pc{ int32_t(m_stL1W), int32_t(m_stL1H), int32_t(m_stL2W), int32_t(m_stL2H),
                     { m_msPenL2[0], m_msPenL2[1], m_msPenL2[2], m_msPenL2[3], m_msPenL2[4], m_msPenL2[5] } };
    disp(11u, m_msUpL2DecPipe, m_msPlUpL2, m_stL1W / 16u, m_stL1H / 2u, upL2Pc);
    disp(12u, m_msL1BlkD1Pipe, m_msPlBlk, m_stL1W / 16u, m_stL1H / 2u, MsBlkPc{ int32_t(m_stL1W), int32_t(m_stL1H), 1 });
    disp(13u, m_msL1HeadPipe, m_msPlPw, m_stL1W / 16u, m_stL1H, MsPwPc{ int32_t(m_stL1W), int32_t(m_stL1H), int32_t(m_stL1W), int32_t(m_stL1H) });
    disp(14u, m_msFiltL1Pipe, m_msPlFilt, gxL1, gyL1, MsFiltPc{ int32_t(m_stL1W), int32_t(m_stL1H) });
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 2u);
    }

    // 3. L0 Decoder (h0 + radAcc) + Wave32 WMMA Resolve LR + Oklab Moments (upscalerMs)
    MsL0DecPc l0Pc{ int32_t(m_stLrStride), int32_t(m_stPadH), int32_t(m_stL1W), int32_t(m_stL1H), resetHistory ? 1u : 0u,
                    { m_msPenL1[0], m_msPenL1[1], m_msPenL1[2], m_msPenL1[3], m_msPenL1[4], m_msPenL1[5] } };
    disp(15u, m_msL0DecPipe, m_msPlL0Dec, m_stLrStride / 16u, m_stPadH / 2u, l0Pc);
    MsResLrPc resLrPc{ int32_t(m_inputWidth), int32_t(m_inputHeight), int32_t(m_stLrStride), int32_t(m_stPadH),
                       int32_t(m_stL1W), int32_t(m_stL1H), m_writeAdaptiveRayBudget ? 2u : 0u,
                       { m_msPenL1[0], m_msPenL1[1], m_msPenL1[2], m_msPenL1[3], m_msPenL1[4], m_msPenL1[5] } };
    disp(16u, m_msResLrPipe, m_msPlResLr, m_stLrStride / 16u, m_stPadH / 2u, resLrPc);
    disp(17u, m_msOkMomPipe, m_msPlOkMom, gxLr, gyLr, MsOkMomPc{ int32_t(m_inputWidth), int32_t(m_inputHeight), int32_t(m_stLrStride) });
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 3u);
    }

    // 4. Compact 4-ch HR resolve + uOutHdr / mGPU band pack (resolveMs)
    MsHrPc hrPc{};
    hrPc.lrW = int32_t(m_inputWidth);
    hrPc.lrH = int32_t(m_inputHeight);
    hrPc.lrStride = int32_t(m_stLrStride);
    hrPc.hrW = int32_t(m_outputWidth);
    hrPc.hrH = int32_t(m_outputHeight);
    hrPc.fullHrW = int32_t(m_outputWidth);
    hrPc.fullHrH = int32_t(fullHrH);
    hrPc.bandLrY0 = band.bandLrY0;
    hrPc.bandHrY0 = band.bandHrY0;
    hrPc.keepHrYStart = band.keepHrYStart;
    hrPc.keepHrYEnd = (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight;
    hrPc.jitterX = jitter.x;
    hrPc.jitterY = jitter.y;
    hrPc.exposureScale = exposureScale;
    hrPc.flags = flags;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_msHrPipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_msPlHr, 0u, 1u, &m_msSets[base + 18u + packSlot], 0u, nullptr);
    vkCmdPushConstants(cmd, m_msPlHr, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(hrPc), &hrPc);
    vkCmdDispatch(cmd, (m_outputWidth + 15u) / 16u, (m_outputHeight + 7u) / 8u, 1u);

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
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 4u);
        m_querySlotPending[qSlot] = true;
    }
    m_stPrevJitter = jitter;
    m_stSlot ^= 1u;
}

} // namespace pathways
