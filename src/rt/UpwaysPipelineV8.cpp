#include "rt/UpwaysPipeline.hpp"

#include "core/Logger.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace pathways {

namespace {

inline uint32_t alignUp(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline void v8Barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 bar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    bar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    bar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    bar.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                        VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &bar;
    vkCmdPipelineBarrier2(cmd, &dep);
}

VkDescriptorSetLayout mkDsl(VkDevice dev, const std::vector<VkDescriptorType>& types) {
    std::vector<VkDescriptorSetLayoutBinding> b;
    b.reserve(types.size());
    for (uint32_t i = 0u; i < types.size(); ++i) {
        b.push_back({ i, types[i], 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr });
    }
    VkDescriptorSetLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    ci.bindingCount = static_cast<uint32_t>(b.size());
    ci.pBindings = b.data();
    VkDescriptorSetLayout sl = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(dev, &ci, nullptr, &sl) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreateDescriptorSetLayout failed");
    }
    return sl;
}

VkPipelineLayout mkPl(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pcBytes) {
    VkPushConstantRange pr{ VK_SHADER_STAGE_COMPUTE_BIT, 0u, pcBytes };
    VkPipelineLayoutCreateInfo ci{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    ci.setLayoutCount = 1u;
    ci.pSetLayouts = &dsl;
    if (pcBytes > 0u) {
        ci.pushConstantRangeCount = 1u;
        ci.pPushConstantRanges = &pr;
    }
    VkPipelineLayout pl = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(dev, &ci, nullptr, &pl) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreatePipelineLayout failed");
    }
    return pl;
}

VkPipeline mkPipe(
    VkDevice dev,
    VkPipelineLayout pl,
    const std::vector<char>& spv,
    bool requireWave32,
    const VkSpecializationInfo* spec = nullptr
) {
    VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreateShaderModule failed");
    }
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgInfo{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    sgInfo.requiredSubgroupSize = 32u;

    VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.layout = pl;
    cpi.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = "main";
    cpi.stage.pSpecializationInfo = spec;
    if (requireWave32) {
        cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        cpi.stage.pNext = &sgInfo;
    }
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &cpi, nullptr, &p);
    vkDestroyShaderModule(dev, sm, nullptr);
    if (r != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreateComputePipelines failed");
    }
    return p;
}

struct V8PrepPc {
    int32_t w, h, stride, padH, fullW, fullH;
    uint32_t bandLrY0;
    float aspect;
    uint32_t resetHistory, drsChanged;
    float jitterX, jitterY, prevJitterX, prevJitterY;
    uint32_t pad0, pad1;
    float quat[4];
    float transFov[4];
};
static_assert(sizeof(V8PrepPc) == 96, "V8PrepPc");

struct V8DimPc { int32_t w, h, stride, padH; };
struct V8PwPc { int32_t outW, outH, auxW, auxH; };
struct V8BlkPc { int32_t w, h, dilation; };
struct V8PoolPc { int32_t outW, outH, outStride, outPadH, inW, inH, inStride, inPadH; };
struct V8CwgPc { int32_t w, h, stride, padH; uint32_t resetHistory; };
struct V8AffPc { int32_t cW, cH, cStride, cPadH, pW, pH, pStride, pPadH; };
struct V8ResLrPc {
    int32_t lrW, lrH, lrStride, lrPadH;
    uint32_t flags;
    float exposureScale;
    uint32_t keepHrYStart, keepHrYEnd;
    uint32_t bandHrY0, fullHrW;
    uint32_t pad0, pad1;
};
struct V8HrPc {
    int32_t lrW, lrH, hrW, hrH;
    int32_t fullLrH, fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0, keepHrYStart, keepHrYEnd;
    float jitterX, jitterY, exposureScale;
    uint32_t flags, pad0;
};
static_assert(sizeof(V8HrPc) == 64, "V8HrPc");

struct Slice { VkDeviceSize off = 0u, sz = 0u; };

struct DescBind {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize off = 0u;
    VkDeviceSize range = VK_WHOLE_SIZE;
    VkImageView img = VK_NULL_HANDLE;
    VkSampler smp = VK_NULL_HANDLE;
};

DescBind bBuf(const Buffer& b) {
    return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.getBuffer(), 0u, VK_WHOLE_SIZE, VK_NULL_HANDLE, VK_NULL_HANDLE };
}
DescBind bRaw(VkBuffer b, VkDeviceSize off, VkDeviceSize sz) {
    return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b, off, sz, VK_NULL_HANDLE, VK_NULL_HANDLE };
}
DescBind bImg(VkImageView v) {
    return { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, 0u, 0u, v, VK_NULL_HANDLE };
}
DescBind bSmp(VkImageView v, VkSampler s) {
    return { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_NULL_HANDLE, 0u, 0u, v, s };
}

} // namespace

struct UpwaysPipeline::V8State {
    uint32_t modelFlags = 0u;
    float taaMaxWPrev = 0.85f;
    uint32_t slot = 0u;
    glm::vec2 prevJitter{ 0.0f, 0.0f };
    bool lrZeroed = false;
    bool hrZeroed = false;
    bool lrImgsInitialized = false;

    uint32_t lrW = 0u, lrH = 0u, lrStride = 0u, lrPadH = 0u;
    uint32_t l1W = 0u, l1H = 0u, l1Stride = 0u, l1PadH = 0u;
    uint32_t l2W = 0u, l2H = 0u, l2Stride = 0u, l2PadH = 0u;

    std::unique_ptr<Buffer> weights;
    std::vector<Slice> wSlices; // 98 slices
    VkSampler linearSampler = VK_NULL_HANDLE;

    // Persistent ping-pong state (LR, L1, L2, HR)
    std::array<std::unique_ptr<Buffer>, 2> lrRad, lrMeta, lrHDiff, lrHSpec;
    std::array<std::unique_ptr<Buffer>, 2> guidesL1, l1HState, l1HSpec;
    std::array<std::unique_ptr<Buffer>, 2> l2HState, l2Geom;
    std::array<std::unique_ptr<Image>, 2> hrHist;

    // Intermediate LR images consumed by HR resolve
    std::unique_ptr<Image> irrLrImg, geomL0Img, remodL0Img, kp0Img, kp1Img, surfMvLrImg;

    // Scratch buffers (LR)
    std::unique_ptr<Buffer> guidesL0, specMvL0, radRemod, rawCur, rawWarp, confCold;
    std::unique_ptr<Buffer> tssmDiffIn, tssmSpecIn, tssmDiffX, tssmSpecX, uncert;
    std::unique_ptr<Buffer> xL0, f0, qL0, up10Cat, radL1Up, radL2Up, h0d, lrFeat, l0Out, diagU, kpRaw;

    // Scratch buffers (L1)
    std::unique_ptr<Buffer> radL1, uncertL1, gL1, surfMvL1, specMvL1;
    std::unique_ptr<Buffer> f1, f1G, f1Enc, qL1, up21Cat, radL2AtL1, dec1Pre, dec1, dec1G, l1FiltLogits, radFiltL1;

    // Scratch buffers (L2)
    std::unique_ptr<Buffer> guidesL2, radL2, uncertL2, gL2, surfMvL2;
    std::unique_ptr<Buffer> f2, f2G, qkvL2, attnL2, radFiltL2, f2A, ffn1L2, f2B, kL2;

    // Descriptor set layouts & pipeline layouts
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPrep = VK_NULL_HANDLE, dslPw = VK_NULL_HANDLE, dslTssm = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslStem = VK_NULL_HANDLE, dslPool = VK_NULL_HANDLE, dslCwg = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslBlk = VK_NULL_HANDLE, dslVit = VK_NULL_HANDLE, dslPwRes = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslMoe = VK_NULL_HANDLE, dslAff = VK_NULL_HANDLE, dslFilt = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslResLr = VK_NULL_HANDLE, dslHr = VK_NULL_HANDLE;

    VkPipelineLayout plPrep = VK_NULL_HANDLE, plPw = VK_NULL_HANDLE, plTssm = VK_NULL_HANDLE;
    VkPipelineLayout plStem = VK_NULL_HANDLE, plPool = VK_NULL_HANDLE, plCwg = VK_NULL_HANDLE;
    VkPipelineLayout plBlk = VK_NULL_HANDLE, plVit = VK_NULL_HANDLE, plPwRes = VK_NULL_HANDLE;
    VkPipelineLayout plMoe = VK_NULL_HANDLE, plAff = VK_NULL_HANDLE, plFilt = VK_NULL_HANDLE;
    VkPipelineLayout plResLr = VK_NULL_HANDLE, plHr = VK_NULL_HANDLE;

    // Pipelines
    VkPipeline pPrep = VK_NULL_HANDLE;
    VkPipeline pTssmDiff = VK_NULL_HANDLE, pTssmSpec = VK_NULL_HANDLE;
    VkPipeline pStemIn = VK_NULL_HANDLE;
    VkPipeline pPool1 = VK_NULL_HANDLE, pPool2 = VK_NULL_HANDLE;
    VkPipeline pCwgL1 = VK_NULL_HANDLE, pCwgL2 = VK_NULL_HANDLE, pCwgSpecL1 = VK_NULL_HANDLE;
    VkPipeline pBlk32_48 = VK_NULL_HANDLE;
    VkPipeline pVitAttn = VK_NULL_HANDLE;
    VkPipeline pPwRes48 = VK_NULL_HANDLE, pPwRes96 = VK_NULL_HANDLE;
    VkPipeline pMoe = VK_NULL_HANDLE;
    VkPipeline pAff21 = VK_NULL_HANDLE, pAff10 = VK_NULL_HANDLE;
    VkPipeline pFiltL1 = VK_NULL_HANDLE;
    VkPipeline pResLr = VK_NULL_HANDLE;
    VkPipeline pHrGuide = VK_NULL_HANDLE, pHrFallback = VK_NULL_HANDLE;
    VkPipeline pPw48_32_a1 = VK_NULL_HANDLE, pPw48_16_a1 = VK_NULL_HANDLE;
    VkPipeline pPw32_32_m1_a1 = VK_NULL_HANDLE, pPw48_48_m1_a1 = VK_NULL_HANDLE;
    VkPipeline pPw48_144_a0 = VK_NULL_HANDLE, pPw48_96_a1 = VK_NULL_HANDLE;
    VkPipeline pPw32_16_a0 = VK_NULL_HANDLE, pPw48_16_a0 = VK_NULL_HANDLE;
    VkPipeline pPw80_32_a1 = VK_NULL_HANDLE, pPw32_16_a1 = VK_NULL_HANDLE;
    VkPipeline pPw32_48_a0 = VK_NULL_HANDLE, pPw16_16_a0 = VK_NULL_HANDLE;
    VkPipeline pPw32_64_a0 = VK_NULL_HANDLE;

    // 2 ping-pong phases * 39 descriptor sets (indices 37..38 = HR guide/bandPack slots, wait: 0..36 + 2 HR sets = 39; we allocate 42/phase)
    static constexpr uint32_t SETS_PER_PHASE = 42u;
    std::vector<VkDescriptorSet> sets;
};

void UpwaysPipeline::V8StateDeleter::operator()(V8State* p) const noexcept {
    delete p;
}

void UpwaysPipeline::initV8StaticResources(const UpwaysStudentShaders& s, const std::string& weightsPath) {
    m_v8State.reset(new V8State());
    V8State& v = *m_v8State;

    std::ifstream ifs(weightsPath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("UpwaysV8: Failed to open UWSW v3 weights: " + weightsPath);
    }
    const size_t fileSz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> raw(fileSz);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fileSz));
    if (raw.size() < 40u || std::memcmp(raw.data(), "UWSW", 4u) != 0) {
        throw std::runtime_error("UpwaysV8: Invalid UWSW v3 magic in " + weightsPath);
    }
    uint32_t hdr[8]{};
    std::memcpy(hdr, raw.data() + 4u, sizeof(hdr));
    std::memcpy(&v.taaMaxWPrev, raw.data() + 36u, 4u);
    if (hdr[0] != 3u || hdr[2] != 16u || hdr[3] != 32u || hdr[4] != 48u || hdr[5] != 16u || hdr[6] != 16u || hdr[7] != 32u) {
        throw std::runtime_error("UpwaysV8: Unsupported UWSW v3 header in " + weightsPath);
    }
    v.modelFlags = hdr[1];

    const VkDeviceSize align = m_minStorageOffsetAlign;
    std::vector<uint8_t> blob;
    size_t srcOff = 40u;
    auto push = [&](size_t bytes) {
        if (srcOff + bytes > raw.size()) {
            throw std::runtime_error("UpwaysV8: Truncated UWSW v3 payload in " + weightsPath);
        }
        const VkDeviceSize dst = ((static_cast<VkDeviceSize>(blob.size()) + align - 1u) / align) * align;
        blob.resize(static_cast<size_t>(dst) + bytes, 0u);
        std::memcpy(blob.data() + dst, raw.data() + srcOff, bytes);
        v.wSlices.push_back({ dst, static_cast<VkDeviceSize>(bytes) });
        srcOff += bytes;
    };
    auto pushPw = [&](uint32_t inC, uint32_t outC) { push(size_t(inC) * outC * 2u); push(size_t(outC) * 4u); };
    auto pushDw = [&](uint32_t c) { push(size_t(9u) * c * 2u); push(size_t(c) * 4u); };
    auto pushBlk = [&](uint32_t c, uint32_t h) { pushDw(c); pushPw(c, h); pushPw(h, c); push(size_t(c) * 4u); };
    auto pushTssm = [&]() { push(16u * 4u); pushPw(48u, 32u); pushDw(32u); pushPw(32u, 32u); pushPw(32u, 32u); pushPw(32u, 16u); };

    pushTssm();             // 0..10  diff
    pushTssm();             // 11..21 spec
    pushPw(48u, 16u);       // 22..23 l0_stem_pw
    pushPw(32u, 32u);       // 24..25 l1_down_pw
    pushPw(32u, 32u);       // 26..27 l1_state_gate
    pushBlk(32u, 48u);      // 28..34 l1_enc_blocks[0]
    pushPw(48u, 48u);       // 35..36 l2_in_pw
    pushPw(48u, 48u);       // 37..38 l2_state_gate
    pushPw(48u, 144u);      // 39..40 vit.qkv
    push(3u * 225u * 4u);   // 41     rel_pos_bias
    push(3u * 4u * 4u);     // 42     vit.w_geom
    push(4u * 4u * 4u);     // 43     vit.head_mix
    pushPw(48u, 48u);       // 44..45 vit.proj
    push(48u * 4u);         // 46     vit.ls_attn
    pushPw(48u, 96u);       // 47..48 vit.ffn1
    pushPw(96u, 48u);       // 49..50 vit.ffn2
    push(48u * 4u);         // 51     vit.ls_ffn
    push(4u * 8u * 4u);     // 52     moe.router_w
    push(4u * 4u);          // 53     moe.router_b
    push(48u * 4u);         // 54     moe.layer_scale
    for (int e = 0; e < 4; ++e) pushPw(48u, 48u); // 55..62 moe.experts[0..3]
    pushPw(32u, 16u);       // 63..64 up21.q
    pushPw(48u, 16u);       // 65..66 up21.k
    push(4u * 4u);          // 67     up21.w_geom
    pushPw(80u, 32u);       // 68..69 l1_dec_pw
    pushBlk(32u, 48u);      // 70..76 l1_dec_blocks[0]
    pushPw(16u, 32u);       // 77..78 l1_spec_state_gate
    pushPw(32u, 16u);       // 79..80 l1_spec_proj
    pushPw(32u, 48u);       // 81..82 l1_filt_head
    pushPw(16u, 16u);       // 83..84 up10.q
    pushPw(32u, 16u);       // 85..86 up10.k
    push(4u * 4u);          // 87     up10.w_geom
    pushPw(48u, 32u);       // 88..89 l0_dec_pw1
    pushPw(32u, 16u);       // 90..91 l0_feat_proj
    pushPw(32u, 64u);       // 92..93 l0_out_head
    pushPw(32u, 16u);       // 94..95 diag_uncert_head
    pushPw(16u, 16u);       // 96..97 lr_kernel_head
    if (srcOff != raw.size() || v.wSlices.size() != 98u) {
        throw std::runtime_error("UpwaysV8: UWSW v3 payload size mismatch (" + std::to_string(srcOff) + " vs " + std::to_string(raw.size()) + ")");
    }

    v.weights = std::make_unique<Buffer>(
        m_allocator, static_cast<VkDeviceSize>(blob.size()),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    v.weights->copyFrom(blob.data(), blob.size());

    VkSamplerCreateInfo sci{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(m_device, &sci, nullptr, &v.linearSampler) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreateSampler failed");
    }

    const auto img = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const auto smp = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    const auto buf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    v.dslPrep  = mkDsl(m_device, { img, img, img, img, img, img, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslPw    = mkDsl(m_device, { buf, buf, buf, buf, buf });
    v.dslTssm  = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslStem  = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf });
    v.dslPool  = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslCwg   = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslBlk   = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslVit   = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslPwRes = mkDsl(m_device, { buf, buf, buf, buf, buf, buf });
    v.dslMoe   = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslAff   = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf, buf });
    v.dslFilt  = mkDsl(m_device, { buf, buf, buf, buf });
    v.dslResLr = mkDsl(m_device, { buf, buf, buf, buf, buf, buf, buf, buf, buf, img, img, img, img, img, img, img, img, img, buf });
    v.dslHr    = mkDsl(m_device, { smp, img, smp, smp, smp, smp, img, img, img, img, img, img, img, img, buf });

    v.plPrep  = mkPl(m_device, v.dslPrep, sizeof(V8PrepPc));
    v.plPw    = mkPl(m_device, v.dslPw, sizeof(V8PwPc));
    v.plTssm  = mkPl(m_device, v.dslTssm, sizeof(V8DimPc));
    v.plStem  = mkPl(m_device, v.dslStem, sizeof(V8DimPc));
    v.plPool  = mkPl(m_device, v.dslPool, sizeof(V8PoolPc));
    v.plCwg   = mkPl(m_device, v.dslCwg, sizeof(V8CwgPc));
    v.plBlk   = mkPl(m_device, v.dslBlk, sizeof(V8BlkPc));
    v.plVit   = mkPl(m_device, v.dslVit, sizeof(V8DimPc));
    v.plPwRes = mkPl(m_device, v.dslPwRes, sizeof(V8DimPc));
    v.plMoe   = mkPl(m_device, v.dslMoe, sizeof(V8DimPc));
    v.plAff   = mkPl(m_device, v.dslAff, sizeof(V8AffPc));
    v.plFilt  = mkPl(m_device, v.dslFilt, sizeof(V8DimPc));
    v.plResLr = mkPl(m_device, v.dslResLr, sizeof(V8ResLrPc));
    v.plHr    = mkPl(m_device, v.dslHr, sizeof(V8HrPc));

    v.pPrep       = mkPipe(m_device, v.plPrep, s.v8PrepSpv, false);
    v.pTssmDiff   = mkPipe(m_device, v.plTssm, s.v8TssmDiffSpv, true);
    v.pTssmSpec   = mkPipe(m_device, v.plTssm, s.v8TssmSpecSpv, true);
    v.pStemIn     = mkPipe(m_device, v.plStem, s.v8L0StemSpv, false);
    v.pPool1      = mkPipe(m_device, v.plPool, s.v8Pool1Spv, false);
    v.pPool2      = mkPipe(m_device, v.plPool, s.v8Pool2Spv, false);
    v.pCwgL1      = mkPipe(m_device, v.plCwg, s.v8CwgL1Spv, true);
    v.pCwgL2      = mkPipe(m_device, v.plCwg, s.v8CwgL2Spv, true);
    v.pCwgSpecL1  = mkPipe(m_device, v.plCwg, s.v8CwgSpecL1Spv, true);
    v.pBlk32_48   = mkPipe(m_device, v.plBlk, s.msBlkL1D1Spv, true);
    v.pVitAttn    = mkPipe(m_device, v.plVit, s.v8TileVitAttnSpv, false);
    v.pPwRes48    = mkPipe(m_device, v.plPwRes, s.v8PwRes48_48Spv, true);
    v.pPwRes96    = mkPipe(m_device, v.plPwRes, s.v8PwRes96_48Spv, true);
    v.pMoe        = mkPipe(m_device, v.plMoe, s.v8TileMoeSpv, true);
    v.pAff21      = mkPipe(m_device, v.plAff, s.v8AffUp21Spv, false);
    v.pAff10      = mkPipe(m_device, v.plAff, s.v8AffUp10Spv, false);
    v.pFiltL1     = mkPipe(m_device, v.plFilt, s.v8Filt3x3Spv, false);
    v.pResLr      = mkPipe(m_device, v.plResLr, s.v8ResolveLrSpv, false);

    v.pPw48_32_a1    = mkPipe(m_device, v.plPw, s.v8Pw48_32_a1Spv, true);
    v.pPw48_16_a1    = mkPipe(m_device, v.plPw, s.v8Pw48_16_a1Spv, true);
    v.pPw32_32_m1_a1 = mkPipe(m_device, v.plPw, s.msPwL1DownSpv, true);
    v.pPw48_48_m1_a1 = mkPipe(m_device, v.plPw, s.v8Pw48_48_m1_a1Spv, true);
    v.pPw48_144_a0   = mkPipe(m_device, v.plPw, s.v8Pw48_144_a0Spv, true);
    v.pPw48_96_a1    = mkPipe(m_device, v.plPw, s.v8Pw48_96_a1Spv, true);
    v.pPw32_16_a0    = mkPipe(m_device, v.plPw, s.v8Pw32_16_a0Spv, true);
    v.pPw48_16_a0    = mkPipe(m_device, v.plPw, s.v8Pw48_16_a0Spv, true);
    v.pPw80_32_a1    = mkPipe(m_device, v.plPw, s.v8Pw80_32_a1Spv, true);
    v.pPw32_16_a1    = mkPipe(m_device, v.plPw, s.v8Pw32_16_a1Spv, true);
    v.pPw32_48_a0    = mkPipe(m_device, v.plPw, s.v8Pw32_48_a0Spv, true);
    v.pPw16_16_a0    = mkPipe(m_device, v.plPw, s.v8Pw16_16_a0Spv, true);
    v.pPw32_64_a0    = mkPipe(m_device, v.plPw, s.v8Pw32_64_a0Spv, true);

    struct HrSpec { uint32_t taa; uint32_t innov; float maxW; uint32_t hrGuide; };
    std::array<VkSpecializationMapEntry, 4> entries{{
        { 0u, offsetof(HrSpec, taa), 4u },
        { 1u, offsetof(HrSpec, innov), 4u },
        { 2u, offsetof(HrSpec, maxW), 4u },
        { 3u, offsetof(HrSpec, hrGuide), 4u },
    }};
    HrSpec spG{ (v.modelFlags & 2u) ? 1u : 0u, (v.modelFlags & 4u) ? 1u : 0u, v.taaMaxWPrev, 1u };
    VkSpecializationInfo siG{ 4u, entries.data(), sizeof(HrSpec), &spG };
    v.pHrGuide = mkPipe(m_device, v.plHr, s.v8HrResolveSpv, false, &siG);
    HrSpec spF{ (v.modelFlags & 2u) ? 1u : 0u, (v.modelFlags & 4u) ? 1u : 0u, v.taaMaxWPrev, 0u };
    VkSpecializationInfo siF{ 4u, entries.data(), sizeof(HrSpec), &spF };
    v.pHrFallback = mkPipe(m_device, v.plHr, s.v8HrResolveSpv, false, &siF);

    std::array<VkDescriptorPoolSize, 3> ps{{
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1200u },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128u },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64u },
    }};
    VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = V8State::SETS_PER_PHASE * 2u;
    dpi.poolSizeCount = static_cast<uint32_t>(ps.size());
    dpi.pPoolSizes = ps.data();
    if (vkCreateDescriptorPool(m_device, &dpi, nullptr, &v.descPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkCreateDescriptorPool failed");
    }

    std::vector<VkDescriptorSetLayout> layouts;
    layouts.reserve(V8State::SETS_PER_PHASE * 2u);
    for (int ph = 0; ph < 2; ++ph) {
        const VkDescriptorSetLayout perPh[V8State::SETS_PER_PHASE] = {
            v.dslPrep,  // 0: prep
            v.dslPw,    // 1: diff in_pw
            v.dslPw,    // 2: spec in_pw
            v.dslTssm,  // 3: tssm diff core
            v.dslTssm,  // 4: tssm spec core
            v.dslStem,  // 5: l0 stem in
            v.dslPw,    // 6: l0 stem pw
            v.dslPool,  // 7: pool1
            v.dslPw,    // 8: l1_down_pw
            v.dslCwg,   // 9: l1_state_gate
            v.dslBlk,   // 10: l1_enc_blk0
            v.dslPool,  // 11: pool2
            v.dslPw,    // 12: l2_in_pw
            v.dslCwg,   // 13: l2_state_gate
            v.dslPw,    // 14: vit.qkv
            v.dslVit,   // 15: vit.attn
            v.dslPwRes, // 16: vit.proj
            v.dslPw,    // 17: vit.ffn1
            v.dslPwRes, // 18: vit.ffn2
            v.dslMoe,   // 19: l2_moe
            v.dslPw,    // 20: up21.q
            v.dslPw,    // 21: up21.k
            v.dslAff,   // 22: aff_up_21
            v.dslPw,    // 23: l1_dec_pw
            v.dslBlk,   // 24: l1_dec_blk0
            v.dslCwg,   // 25: l1_spec_state_gate
            v.dslPw,    // 26: l1_spec_proj
            v.dslPw,    // 27: l1_filt_head
            v.dslFilt,  // 28: filt_l1
            v.dslPw,    // 29: up10.q
            v.dslPw,    // 30: up10.k
            v.dslAff,   // 31: aff_up_10
            v.dslPw,    // 32: l0_dec_pw1
            v.dslPw,    // 33: l0_feat_proj
            v.dslPw,    // 34: l0_out_head
            v.dslPw,    // 35: diag_uncert_head
            v.dslPw,    // 36: lr_kernel_head
            v.dslResLr, // 37: resolve_lr slot0
            v.dslResLr, // 38: resolve_lr slot1
            v.dslHr,    // 39: hr_resolve slot0
            v.dslHr,    // 40: hr_resolve slot1
            v.dslHr,    // 41: reserved
        };
        for (VkDescriptorSetLayout l : perPh) layouts.push_back(l);
    }
    v.sets.resize(layouts.size(), VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = v.descPool;
    ai.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    ai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &ai, v.sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysV8: vkAllocateDescriptorSets failed");
    }
}

void UpwaysPipeline::initV8LrBuffers() {
    if (!m_v8State) return;
    V8State& v = *m_v8State;
    v.lrW = m_inputWidth;
    v.lrH = m_inputHeight;
    v.lrStride = alignUp(v.lrW, 64u);
    v.lrPadH = alignUp(v.lrH, 32u);
    v.l1W = (v.lrW + 1u) / 2u;
    v.l1H = (v.lrH + 1u) / 2u;
    v.l1Stride = v.lrStride / 2u;
    v.l1PadH = v.lrPadH / 2u;
    v.l2W = (v.l1W + 1u) / 2u;
    v.l2H = (v.l1H + 1u) / 2u;
    v.l2Stride = v.lrStride / 4u;
    v.l2PadH = v.lrPadH / 4u;

    const VkDeviceSize lrN = static_cast<VkDeviceSize>(v.lrStride) * v.lrPadH;
    const VkDeviceSize l1N = static_cast<VkDeviceSize>(v.l1Stride) * v.l1PadH;
    const VkDeviceSize l2N = static_cast<VkDeviceSize>(v.l2Stride) * v.l2PadH;
    const auto ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto ssboZ = ssbo | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto mk = [&](VkDeviceSize bytes, VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        return std::make_unique<Buffer>(m_allocator, std::max<VkDeviceSize>(bytes, 256u), u, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    };

    for (int i = 0; i < 2; ++i) {
        v.lrRad[i]   = mk(lrN * 16u, ssboZ);
        v.lrMeta[i]  = mk(lrN * 16u, ssboZ);
        v.lrHDiff[i] = mk(lrN * 32u, ssboZ);
        v.lrHSpec[i] = mk(lrN * 32u, ssboZ);
        v.l1HState[i] = mk(l1N * 64u, ssboZ);
        v.l1HSpec[i]  = mk(l1N * 32u, ssboZ);
        v.guidesL1[i] = mk(l1N * 16u, ssboZ);
        v.l2HState[i] = mk(l2N * 96u, ssboZ);
        v.l2Geom[i]   = mk(l2N * 16u, ssboZ);
    }

    const VkImageUsageFlags iu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    v.irrLrImg    = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R32G32_UINT, iu);
    v.geomL0Img   = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R32_UINT, iu);
    v.remodL0Img  = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R32G32B32A32_UINT, iu);
    v.kp0Img      = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R16G16B16A16_SFLOAT, iu);
    v.kp1Img      = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R16G16B16A16_SFLOAT, iu);
    v.surfMvLrImg = std::make_unique<Image>(m_device, m_allocator, v.lrW, v.lrH, VK_FORMAT_R32_UINT, iu);

    v.guidesL0 = mk(lrN * 16u); v.specMvL0 = mk(lrN * 4u); v.radRemod = mk(lrN * 16u);
    v.rawCur = mk(lrN * 16u); v.rawWarp = mk(lrN * 16u); v.confCold = mk(lrN * 16u);
    v.tssmDiffIn = mk(lrN * 96u); v.tssmSpecIn = mk(lrN * 96u);
    v.tssmDiffX = mk(lrN * 64u); v.tssmSpecX = mk(lrN * 64u);
    v.uncert = mk(lrN * 4u);
    v.xL0 = mk(lrN * 96u); v.f0 = mk(lrN * 32u); v.qL0 = mk(lrN * 32u);
    v.up10Cat = mk(lrN * 96u); v.radL1Up = mk(lrN * 16u); v.radL2Up = mk(lrN * 16u);
    v.h0d = mk(lrN * 64u); v.lrFeat = mk(lrN * 32u); v.l0Out = mk(lrN * 128u);
    v.diagU = mk(lrN * 32u); v.kpRaw = mk(lrN * 32u);

    v.radL1 = mk(l1N * 16u); v.uncertL1 = mk(l1N * 4u);
    v.gL1 = mk(l1N * 32u); v.surfMvL1 = mk(l1N * 4u); v.specMvL1 = mk(l1N * 4u);
    v.f1 = mk(l1N * 64u); v.f1G = mk(l1N * 64u); v.f1Enc = mk(l1N * 64u);
    v.qL1 = mk(l1N * 32u); v.up21Cat = mk(l1N * 160u); v.radL2AtL1 = mk(l1N * 16u);
    v.dec1Pre = mk(l1N * 64u); v.dec1 = mk(l1N * 64u); v.dec1G = mk(l1N * 64u);
    v.l1FiltLogits = mk(l1N * 96u); v.radFiltL1 = mk(l1N * 16u);

    v.guidesL2 = mk(l2N * 16u); v.radL2 = mk(l2N * 16u); v.uncertL2 = mk(l2N * 4u);
    v.gL2 = mk(l2N * 32u); v.surfMvL2 = mk(l2N * 4u);
    v.f2 = mk(l2N * 96u); v.f2G = mk(l2N * 96u); v.qkvL2 = mk(l2N * 288u);
    v.attnL2 = mk(l2N * 96u); v.radFiltL2 = mk(l2N * 16u);
    v.f2A = mk(l2N * 96u); v.ffn1L2 = mk(l2N * 192u); v.f2B = mk(l2N * 96u); v.kL2 = mk(l2N * 32u);

    v.lrZeroed = false;
    v.lrImgsInitialized = false;
}

void UpwaysPipeline::initV8HrBuffers() {
    if (!m_v8State) return;
    V8State& v = *m_v8State;
    const VkImageUsageFlags iu = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < 2; ++i) {
        v.hrHist[i] = std::make_unique<Image>(m_device, m_allocator, m_outputWidth, m_outputHeight, VK_FORMAT_R16G16B16A16_SFLOAT, iu);
    }
    v.hrZeroed = false;
}

void UpwaysPipeline::zeroV8PendingBuffers(VkCommandBuffer cmd) {
    if (!m_v8State) return;
    V8State& v = *m_v8State;
    bool did = false;
    if (!v.lrImgsInitialized && v.irrLrImg) {
        for (Image* im : { v.irrLrImg.get(), v.geomL0Img.get(), v.remodL0Img.get(), v.kp0Img.get(), v.kp1Img.get(), v.surfMvLrImg.get() }) {
            im->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                 VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        v.lrImgsInitialized = true;
    }
    if (!v.lrZeroed && v.lrRad[0]) {
        for (int i = 0; i < 2; ++i) {
            vkCmdFillBuffer(cmd, v.lrRad[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.lrMeta[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.lrHDiff[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.lrHSpec[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.l1HState[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.l1HSpec[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.guidesL1[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.l2HState[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, v.l2Geom[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
        }
        v.lrZeroed = true;
        did = true;
    }
    if (!v.hrZeroed && v.hrHist[0]) {
        VkClearColorValue z{};
        VkImageSubresourceRange rng{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        for (int i = 0; i < 2; ++i) {
            v.hrHist[i]->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                          VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, v.hrHist[i]->getImage(), VK_IMAGE_LAYOUT_GENERAL, &z, 1u, &rng);
            v.hrHist[i]->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        v.hrZeroed = true;
        did = true;
    }
    if (did) {
        VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_READ_BIT;
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
}

void UpwaysPipeline::refreshV8Descriptors() {
    if (!m_v8State || m_v8State->descPool == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage ||
        !m_adaptiveRayBudgetImage || !m_v8State->lrRad[0] || !m_v8State->hrHist[0]) {
        return;
    }
    V8State& v = *m_v8State;
    const VkImageView irrV  = m_mlIrradianceView   ? m_mlIrradianceView   : m_dummyRgba32ui->getImageView();
    const VkImageView pgV   = m_mlPrimaryGuideView ? m_mlPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView mvV   = m_mlSurfaceMvView    ? m_mlSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView dhdV  = m_mlDiffHitDistView  ? m_mlDiffHitDistView  : m_dummyR8->getImageView();
    const VkImageView vmvV  = m_mlSpecVmvView      ? m_mlSpecVmvView      : m_dummyRg32ui->getImageView();
    const VkImageView skpV  = m_mlSkipCompactView  ? m_mlSkipCompactView  : m_dummyR32ui->getImageView();
    const VkImageView hrPgV = m_hrPrimaryGuideView ? m_hrPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView hrMvV = m_hrSurfaceMvView    ? m_hrSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView hrSkV = m_hrSkipView         ? m_hrSkipView         : m_dummyR32ui->getImageView();

    auto wS = [&](size_t idx) -> DescBind {
        return bRaw(v.weights->getBuffer(), v.wSlices[idx].off, v.wSlices[idx].sz);
    };
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bInfos;
    std::vector<VkDescriptorImageInfo> iInfos;
    writes.reserve(1200); bInfos.reserve(1100); iInfos.reserve(160);

    auto writeSet = [&](VkDescriptorSet ds, std::initializer_list<DescBind> list) {
        uint32_t binding = 0u;
        for (const auto& db : list) {
            VkWriteDescriptorSet w{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
            w.dstSet = ds;
            w.dstBinding = binding++;
            w.descriptorCount = 1u;
            w.descriptorType = db.type;
            if (db.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) {
                bInfos.push_back({ db.buf, db.off, db.range });
                w.pBufferInfo = &bInfos.back();
            } else {
                iInfos.push_back({ db.smp, db.img, VK_IMAGE_LAYOUT_GENERAL });
                w.pImageInfo = &iInfos.back();
            }
            writes.push_back(w);
        }
    };

    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        const uint32_t base = ph * V8State::SETS_PER_PHASE;
        const uint32_t nx = 1u - ph;
        // 0: prep
        writeSet(v.sets[base + 0], {
            bImg(irrV), bImg(pgV), bImg(mvV), bImg(dhdV), bImg(vmvV), bImg(skpV),
            bBuf(*v.lrRad[ph]), bBuf(*v.lrMeta[ph]), bBuf(*v.lrHDiff[ph]), bBuf(*v.lrHSpec[ph]),
            bBuf(*v.guidesL0), bBuf(*v.specMvL0), bBuf(*v.radRemod), bBuf(*v.rawCur), bBuf(*v.rawWarp),
            bBuf(*v.confCold), bBuf(*v.tssmDiffIn), bBuf(*v.tssmSpecIn)
        });
        // 1..2: tssm in_pw
        writeSet(v.sets[base + 1], { bBuf(*v.tssmDiffIn), bBuf(*v.tssmDiffIn), wS(1), wS(2), bBuf(*v.tssmDiffX) });
        writeSet(v.sets[base + 2], { bBuf(*v.tssmSpecIn), bBuf(*v.tssmSpecIn), wS(12), wS(13), bBuf(*v.tssmSpecX) });
        // 3..4: tssm cores
        writeSet(v.sets[base + 3], {
            bBuf(*v.tssmDiffX), bBuf(*v.tssmDiffIn), bBuf(*v.rawCur), bBuf(*v.rawWarp), bBuf(*v.confCold), bBuf(*v.guidesL0),
            wS(0), wS(3), wS(4), wS(5), wS(6), wS(7), wS(8), wS(9), wS(10),
            bBuf(*v.lrHDiff[nx]), bBuf(*v.lrRad[nx]), bBuf(*v.uncert)
        });
        writeSet(v.sets[base + 4], {
            bBuf(*v.tssmSpecX), bBuf(*v.tssmSpecIn), bBuf(*v.rawCur), bBuf(*v.rawWarp), bBuf(*v.confCold), bBuf(*v.guidesL0),
            wS(11), wS(14), wS(15), wS(16), wS(17), wS(18), wS(19), wS(20), wS(21),
            bBuf(*v.lrHSpec[nx]), bBuf(*v.lrRad[nx]), bBuf(*v.uncert)
        });
        // 5..6: l0 stem
        writeSet(v.sets[base + 5], { bBuf(*v.lrRad[nx]), bBuf(*v.uncert), bBuf(*v.guidesL0), bBuf(*v.lrHDiff[nx]), bBuf(*v.lrHSpec[nx]), bBuf(*v.xL0), bBuf(*v.lrMeta[nx]) });
        writeSet(v.sets[base + 6], { bBuf(*v.xL0), bBuf(*v.xL0), wS(22), wS(23), bBuf(*v.f0) });
        // 7..10: L1 enc
        writeSet(v.sets[base + 7], { bBuf(*v.guidesL0), bBuf(*v.lrRad[nx]), bBuf(*v.uncert), bBuf(*v.specMvL0), bBuf(*v.guidesL1[nx]), bBuf(*v.radL1), bBuf(*v.uncertL1), bBuf(*v.gL1), bBuf(*v.surfMvL1), bBuf(*v.specMvL1) });
        writeSet(v.sets[base + 8], { bBuf(*v.f0), bBuf(*v.gL1), wS(24), wS(25), bBuf(*v.f1) });
        writeSet(v.sets[base + 9], { bBuf(*v.f1), bBuf(*v.l1HState[ph]), bBuf(*v.guidesL1[ph]), bBuf(*v.guidesL1[nx]), bBuf(*v.surfMvL1), wS(26), wS(27), bBuf(*v.f1G) });
        writeSet(v.sets[base + 10], { bBuf(*v.f1G), wS(28), wS(29), wS(30), wS(31), wS(32), wS(33), wS(34), bBuf(*v.f1Enc) });
        // 11..19: L2 + Tile-ViT + MoE
        writeSet(v.sets[base + 11], { bBuf(*v.guidesL1[nx]), bBuf(*v.radL1), bBuf(*v.uncertL1), bBuf(*v.surfMvL1), bBuf(*v.guidesL2), bBuf(*v.radL2), bBuf(*v.uncertL2), bBuf(*v.gL2), bBuf(*v.surfMvL2), bBuf(*v.surfMvL2) });
        writeSet(v.sets[base + 12], { bBuf(*v.f1Enc), bBuf(*v.gL2), wS(35), wS(36), bBuf(*v.f2) });
        writeSet(v.sets[base + 13], { bBuf(*v.f2), bBuf(*v.l2HState[ph]), bBuf(*v.l2Geom[ph]), bBuf(*v.guidesL2), bBuf(*v.surfMvL2), wS(37), wS(38), bBuf(*v.f2G) });
        writeSet(v.sets[base + 14], { bBuf(*v.f2G), bBuf(*v.f2G), wS(39), wS(40), bBuf(*v.qkvL2) });
        writeSet(v.sets[base + 15], { bBuf(*v.qkvL2), bBuf(*v.guidesL2), bBuf(*v.radL2), wS(41), wS(42), wS(43), bBuf(*v.attnL2), bBuf(*v.radFiltL2) });
        writeSet(v.sets[base + 16], { bBuf(*v.attnL2), bBuf(*v.f2G), wS(44), wS(45), wS(46), bBuf(*v.f2A) });
        writeSet(v.sets[base + 17], { bBuf(*v.f2A), bBuf(*v.f2A), wS(47), wS(48), bBuf(*v.ffn1L2) });
        writeSet(v.sets[base + 18], { bBuf(*v.ffn1L2), bBuf(*v.f2A), wS(49), wS(50), wS(51), bBuf(*v.f2B) });
        writeSet(v.sets[base + 19], { bBuf(*v.f2B), bBuf(*v.guidesL2), bBuf(*v.uncertL2), wS(52), wS(53), wS(54), wS(55), wS(56), wS(57), wS(58), wS(59), wS(60), wS(61), wS(62), bBuf(*v.l2HState[nx]), bBuf(*v.l2Geom[nx]) });
        // 20..22: aff_up L2->L1
        writeSet(v.sets[base + 20], { bBuf(*v.f1Enc), bBuf(*v.f1Enc), wS(63), wS(64), bBuf(*v.qL1) });
        writeSet(v.sets[base + 21], { bBuf(*v.l2HState[nx]), bBuf(*v.l2HState[nx]), wS(65), wS(66), bBuf(*v.kL2) });
        writeSet(v.sets[base + 22], { bBuf(*v.qL1), bBuf(*v.kL2), bBuf(*v.f1Enc), bBuf(*v.l2HState[nx]), bBuf(*v.radFiltL2), bBuf(*v.radFiltL2), bBuf(*v.guidesL1[nx]), bBuf(*v.guidesL2), wS(67), bBuf(*v.up21Cat), bBuf(*v.radL2AtL1), bBuf(*v.radL2AtL1) });
        // 23..28: L1 dec + spec branch + filt3x3
        writeSet(v.sets[base + 23], { bBuf(*v.up21Cat), bBuf(*v.up21Cat), wS(68), wS(69), bBuf(*v.dec1Pre) });
        writeSet(v.sets[base + 24], { bBuf(*v.dec1Pre), wS(70), wS(71), wS(72), wS(73), wS(74), wS(75), wS(76), bBuf(*v.dec1) });
        writeSet(v.sets[base + 25], { bBuf(*v.dec1), bBuf(*v.l1HSpec[ph]), bBuf(*v.guidesL1[ph]), bBuf(*v.guidesL1[nx]), bBuf(*v.specMvL1), wS(77), wS(78), bBuf(*v.l1HState[nx]) });
        writeSet(v.sets[base + 26], { bBuf(*v.l1HState[nx]), bBuf(*v.l1HState[nx]), wS(79), wS(80), bBuf(*v.l1HSpec[nx]) });
        writeSet(v.sets[base + 27], { bBuf(*v.l1HState[nx]), bBuf(*v.l1HState[nx]), wS(81), wS(82), bBuf(*v.l1FiltLogits) });
        writeSet(v.sets[base + 28], { bBuf(*v.radL1), bBuf(*v.l1FiltLogits), bBuf(*v.guidesL1[nx]), bBuf(*v.radFiltL1) });
        // 29..31: aff_up L1->L0
        writeSet(v.sets[base + 29], { bBuf(*v.f0), bBuf(*v.f0), wS(83), wS(84), bBuf(*v.qL0) });
        writeSet(v.sets[base + 30], { bBuf(*v.l1HState[nx]), bBuf(*v.l1HState[nx]), wS(85), wS(86), bBuf(*v.qL1) });
        writeSet(v.sets[base + 31], { bBuf(*v.qL0), bBuf(*v.qL1), bBuf(*v.f0), bBuf(*v.l1HState[nx]), bBuf(*v.radFiltL1), bBuf(*v.radL2AtL1), bBuf(*v.guidesL0), bBuf(*v.guidesL1[nx]), wS(87), bBuf(*v.up10Cat), bBuf(*v.radL1Up), bBuf(*v.radL2Up) });
        // 32..36: L0 dec + heads
        writeSet(v.sets[base + 32], { bBuf(*v.up10Cat), bBuf(*v.up10Cat), wS(88), wS(89), bBuf(*v.h0d) });
        writeSet(v.sets[base + 33], { bBuf(*v.h0d), bBuf(*v.h0d), wS(90), wS(91), bBuf(*v.lrFeat) });
        writeSet(v.sets[base + 34], { bBuf(*v.h0d), bBuf(*v.h0d), wS(92), wS(93), bBuf(*v.l0Out) });
        writeSet(v.sets[base + 35], { bBuf(*v.h0d), bBuf(*v.h0d), wS(94), wS(95), bBuf(*v.diagU) });
        writeSet(v.sets[base + 36], { bBuf(*v.lrFeat), bBuf(*v.lrFeat), wS(96), wS(97), bBuf(*v.kpRaw) });

        for (uint32_t p = 0u; p < 2u; ++p) {
            const VkBuffer bp = (m_bandPackBuffers[p] != VK_NULL_HANDLE) ? m_bandPackBuffers[p] : m_dummyBandPackBuf->getBuffer();
            const VkDeviceSize bs = (m_bandPackBuffers[p] != VK_NULL_HANDLE && m_bandPackSizes[p] > 0u) ? m_bandPackSizes[p] : m_dummyBandPackBuf->getSize();
            writeSet(v.sets[base + 37u + p], {
                bBuf(*v.lrRad[nx]), bBuf(*v.l0Out), bBuf(*v.radL1Up), bBuf(*v.radL2Up), bBuf(*v.radRemod), bBuf(*v.guidesL0),
                bBuf(*v.confCold), bBuf(*v.diagU), bBuf(*v.kpRaw),
                bImg(m_cleanRadLrImage->getImageView()), bImg(m_adaptiveRayBudgetImage->getImageView()),
                bImg(v.irrLrImg->getImageView()), bImg(v.geomL0Img->getImageView()), bImg(v.remodL0Img->getImageView()),
                bImg(v.kp0Img->getImageView()), bImg(v.kp1Img->getImageView()), bImg(v.surfMvLrImg->getImageView()),
                bImg(m_outputImage->getImageView()), bRaw(bp, 0u, bs)
            });
            writeSet(v.sets[base + 39u + p], {
                bSmp(m_cleanRadLrImage->getImageView(), v.linearSampler),
                bImg(v.geomL0Img->getImageView()),
                bSmp(v.kp0Img->getImageView(), v.linearSampler),
                bSmp(v.kp1Img->getImageView(), v.linearSampler),
                bSmp(v.hrHist[ph]->getImageView(), v.linearSampler),
                bSmp(m_cleanRadLrImage->getImageView(), v.linearSampler),
                bImg(m_outputImage->getImageView()),
                bImg(v.hrHist[nx]->getImageView()),
                bImg(v.irrLrImg->getImageView()),
                bImg(v.remodL0Img->getImageView()),
                bImg(hrPgV), bImg(hrSkV), bImg(hrMvV),
                bImg(v.surfMvLrImg->getImageView()),
                bRaw(bp, 0u, bs)
            });
        }
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void UpwaysPipeline::destroyV8Resources() {
    if (!m_v8State) return;
    V8State& v = *m_v8State;
    if (m_device != VK_NULL_HANDLE) {
        auto dp = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; } };
        auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        auto dsl = [&](VkDescriptorSetLayout& l) { if (l) { vkDestroyDescriptorSetLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        for (VkPipeline* p : {
                &v.pPrep, &v.pTssmDiff, &v.pTssmSpec, &v.pStemIn, &v.pPool1, &v.pPool2,
                &v.pCwgL1, &v.pCwgL2, &v.pCwgSpecL1, &v.pBlk32_48, &v.pVitAttn, &v.pPwRes48, &v.pPwRes96,
                &v.pMoe, &v.pAff21, &v.pAff10, &v.pFiltL1, &v.pResLr, &v.pHrGuide, &v.pHrFallback,
                &v.pPw48_32_a1, &v.pPw48_16_a1, &v.pPw32_32_m1_a1, &v.pPw48_48_m1_a1, &v.pPw48_144_a0,
                &v.pPw48_96_a1, &v.pPw32_16_a0, &v.pPw48_16_a0, &v.pPw80_32_a1, &v.pPw32_16_a1,
                &v.pPw32_48_a0, &v.pPw16_16_a0, &v.pPw32_64_a0 }) dp(*p);
        for (VkPipelineLayout* l : {
                &v.plPrep, &v.plPw, &v.plTssm, &v.plStem, &v.plPool, &v.plCwg,
                &v.plBlk, &v.plVit, &v.plPwRes, &v.plMoe, &v.plAff, &v.plFilt, &v.plResLr, &v.plHr }) dpl(*l);
        if (v.descPool) vkDestroyDescriptorPool(m_device, v.descPool, nullptr);
        for (VkDescriptorSetLayout* l : {
                &v.dslPrep, &v.dslPw, &v.dslTssm, &v.dslStem, &v.dslPool, &v.dslCwg,
                &v.dslBlk, &v.dslVit, &v.dslPwRes, &v.dslMoe, &v.dslAff, &v.dslFilt, &v.dslResLr, &v.dslHr }) dsl(*l);
        if (v.linearSampler) vkDestroySampler(m_device, v.linearSampler, nullptr);
    }
    m_v8State.reset();
}

void UpwaysPipeline::recordV8Frame(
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
    V8State& v = *m_v8State;
    const uint32_t ph = v.slot & 1u;
    const uint32_t base = ph * V8State::SETS_PER_PHASE;
    const uint32_t packSlot = band.bandPackSlot % 2u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    const float aspect = (cameraMotion.camMotionParams.x > 1e-4f)
        ? cameraMotion.camMotionParams.x
        : (static_cast<float>(v.lrW) / static_cast<float>(std::max(fullLrH, 1u)));
    const glm::vec2 prevJit = (cameraMotion.camMotionParams.y > 0.5f)
        ? glm::vec2(cameraMotion.camMotionParams.z, cameraMotion.camMotionParams.w)
        : (resetHistory ? jitter : v.prevJitter);
    const bool isSuperRes = (flags & UPWAYS_FLAG_ENABLE_SUPERRES) != 0u;

    auto disp = [&](uint32_t off, VkPipeline pipe, VkPipelineLayout pl, uint32_t gx, uint32_t gy, const auto& pc) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &v.sets[base + off], 0u, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
        v8Barrier(cmd);
    };

    const uint32_t gxLrPad = (v.lrStride + 15u) / 16u, gyLrPad = (v.lrPadH + 7u) / 8u;
    const uint32_t gxLr = (v.lrW + 15u) / 16u, gyLr = (v.lrH + 7u) / 8u;
    const uint32_t gxL1Pad = (v.l1Stride + 15u) / 16u, gyL1Pad = (v.l1PadH + 7u) / 8u;
    const uint32_t gxL2Pad = (v.l2Stride + 15u) / 16u, gyL2Pad = (v.l2PadH + 7u) / 8u;

    V8DimPc dLr{ int32_t(v.lrW), int32_t(v.lrH), int32_t(v.lrStride), int32_t(v.lrPadH) };
    V8DimPc dL1{ int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH) };
    V8DimPc dL2{ int32_t(v.l2W), int32_t(v.l2H), int32_t(v.l2Stride), int32_t(v.l2PadH) };

    // 1. Prep + Dual-MV T-SSM (prepMs)
    V8PrepPc prepPc{
        int32_t(v.lrW), int32_t(v.lrH), int32_t(v.lrStride), int32_t(v.lrPadH),
        int32_t(v.lrW), int32_t(fullLrH), band.bandLrY0, aspect, resetHistory ? 1u : 0u, 0u,
        jitter.x, jitter.y, prevJit.x, prevJit.y, 0u, 0u,
        { cameraMotion.prevToCurrViewQuat.x, cameraMotion.prevToCurrViewQuat.y, cameraMotion.prevToCurrViewQuat.z, cameraMotion.prevToCurrViewQuat.w },
        { cameraMotion.currToPrevTransView.x, cameraMotion.currToPrevTransView.y, cameraMotion.currToPrevTransView.z, cameraMotion.currToPrevTransView.w }
    };
    disp(0u, v.pPrep, v.plPrep, gxLrPad, gyLrPad, prepPc);
    disp(1u, v.pPw48_32_a1, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(2u, v.pPw48_32_a1, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(3u, v.pTssmDiff, v.plTssm, v.lrStride / 16u, v.lrPadH / 2u, dLr);
    disp(4u, v.pTssmSpec, v.plTssm, v.lrStride / 16u, v.lrPadH / 2u, dLr);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
    }

    // 2. Stem + L1 enc + L2 Tile-ViT + MoE + L1 dec + L1 filter (denoiserMs)
    disp(5u, v.pStemIn, v.plStem, gxLrPad, gyLrPad, dLr);
    disp(6u, v.pPw48_16_a1, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(7u, v.pPool1, v.plPool, gxL1Pad, gyL1Pad, V8PoolPc{ int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH), int32_t(v.lrW), int32_t(v.lrH), int32_t(v.lrStride), int32_t(v.lrPadH) });
    disp(8u, v.pPw32_32_m1_a1, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), int32_t(v.lrStride), int32_t(v.lrPadH) });
    disp(9u, v.pCwgL1, v.plCwg, v.l1Stride / 16u, v.l1PadH, V8CwgPc{ int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH), resetHistory ? 1u : 0u });
    disp(10u, v.pBlk32_48, v.plBlk, v.l1Stride / 16u, v.l1PadH / 2u, V8BlkPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 1 });
    disp(11u, v.pPool2, v.plPool, gxL2Pad, gyL2Pad, V8PoolPc{ int32_t(v.l2W), int32_t(v.l2H), int32_t(v.l2Stride), int32_t(v.l2PadH), int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH) });
    disp(12u, v.pPw48_48_m1_a1, v.plPw, v.l2Stride / 16u, v.l2PadH, V8PwPc{ int32_t(v.l2Stride), int32_t(v.l2PadH), int32_t(v.l1Stride), int32_t(v.l1PadH) });
    disp(13u, v.pCwgL2, v.plCwg, v.l2Stride / 16u, v.l2PadH, V8CwgPc{ int32_t(v.l2W), int32_t(v.l2H), int32_t(v.l2Stride), int32_t(v.l2PadH), resetHistory ? 1u : 0u });
    disp(14u, v.pPw48_144_a0, v.plPw, v.l2Stride / 16u, v.l2PadH, V8PwPc{ int32_t(v.l2Stride), int32_t(v.l2PadH), 0, 0 });
    disp(15u, v.pVitAttn, v.plVit, (v.l2W + 7u) / 8u, (v.l2H + 7u) / 8u, dL2);
    disp(16u, v.pPwRes48, v.plPwRes, v.l2Stride / 16u, v.l2PadH, dL2);
    disp(17u, v.pPw48_96_a1, v.plPw, v.l2Stride / 16u, v.l2PadH, V8PwPc{ int32_t(v.l2Stride), int32_t(v.l2PadH), 0, 0 });
    disp(18u, v.pPwRes96, v.plPwRes, v.l2Stride / 16u, v.l2PadH, dL2);
    disp(19u, v.pMoe, v.plMoe, (v.l2W + 3u) / 4u, (v.l2H + 3u) / 4u, dL2);
    disp(20u, v.pPw32_16_a0, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 0, 0 });
    disp(21u, v.pPw48_16_a0, v.plPw, v.l2Stride / 16u, v.l2PadH, V8PwPc{ int32_t(v.l2Stride), int32_t(v.l2PadH), 0, 0 });
    disp(22u, v.pAff21, v.plAff, gxL1Pad, gyL1Pad, V8AffPc{ int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH), int32_t(v.l2W), int32_t(v.l2H), int32_t(v.l2Stride), int32_t(v.l2PadH) });
    disp(23u, v.pPw80_32_a1, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 0, 0 });
    disp(24u, v.pBlk32_48, v.plBlk, v.l1Stride / 16u, v.l1PadH / 2u, V8BlkPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 1 });
    disp(25u, v.pCwgSpecL1, v.plCwg, v.l1Stride / 16u, v.l1PadH, V8CwgPc{ int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH), resetHistory ? 1u : 0u });
    disp(26u, v.pPw32_16_a1, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 0, 0 });
    disp(27u, v.pPw32_48_a0, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 0, 0 });
    disp(28u, v.pFiltL1, v.plFilt, gxL1Pad, gyL1Pad, dL1);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 2u);
    }

    // 3. L1->L0 aff up + L0 dec + Resolve LR (upscalerMs)
    disp(29u, v.pPw16_16_a0, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(30u, v.pPw32_16_a0, v.plPw, v.l1Stride / 16u, v.l1PadH, V8PwPc{ int32_t(v.l1Stride), int32_t(v.l1PadH), 0, 0 });
    disp(31u, v.pAff10, v.plAff, gxLrPad, gyLrPad, V8AffPc{ int32_t(v.lrW), int32_t(v.lrH), int32_t(v.lrStride), int32_t(v.lrPadH), int32_t(v.l1W), int32_t(v.l1H), int32_t(v.l1Stride), int32_t(v.l1PadH) });
    disp(32u, v.pPw48_32_a1, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(33u, v.pPw32_16_a1, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(34u, v.pPw32_64_a0, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(35u, v.pPw32_16_a0, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });
    disp(36u, v.pPw16_16_a0, v.plPw, v.lrStride / 16u, v.lrPadH, V8PwPc{ int32_t(v.lrStride), int32_t(v.lrPadH), 0, 0 });

    uint32_t lrFlags = (m_writeAdaptiveRayBudget ? 2u : 0u);
    if (!isSuperRes) {
        lrFlags |= 4u;
        if ((flags & UPWAYS_FLAG_FUSED_BAND_PACK) != 0u) lrFlags |= 8u;
    }
    V8ResLrPc rlPc{
        int32_t(v.lrW), int32_t(v.lrH), int32_t(v.lrStride), int32_t(v.lrPadH),
        lrFlags, exposureScale, band.keepHrYStart, (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
        band.bandHrY0, m_outputWidth, 0u, 0u
    };
    disp(37u + packSlot, v.pResLr, v.plResLr, gxLr, gyLr, rlPc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 3u);
    }

    // 4. Native-HR Guide Rational 9-Tap Resolve + Guarded Paired HR TAA (resolveMs)
    if (isSuperRes) {
        const bool hasHrGuide = (m_hrPrimaryGuideView != VK_NULL_HANDLE &&
                                 m_hrSurfaceMvView != VK_NULL_HANDLE &&
                                 m_hrSkipView != VK_NULL_HANDLE);
        V8HrPc hrPc{
            int32_t(v.lrW), int32_t(v.lrH), int32_t(m_outputWidth), int32_t(m_outputHeight),
            int32_t(fullLrH), int32_t(m_outputWidth), int32_t(fullHrH),
            band.bandLrY0, band.bandHrY0, band.keepHrYStart,
            (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
            jitter.x, jitter.y, exposureScale, flags, 0u
        };
        disp(39u + packSlot, hasHrGuide ? v.pHrGuide : v.pHrFallback, v.plHr,
             (m_outputWidth + 15u) / 16u, (m_outputHeight + 7u) / 8u, hrPc);
    }

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 4u);
        m_querySlotPending[qSlot] = true;
    }
    v.prevJitter = jitter;
    v.slot ^= 1u;
}

} // namespace pathways
