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

inline uint32_t alignUpS4(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline void s4Barrier(VkCommandBuffer cmd) {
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

VkDescriptorSetLayout mkS4Dsl(VkDevice dev, const std::vector<VkDescriptorType>& types) {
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
        throw std::runtime_error("UpwaysS4: vkCreateDescriptorSetLayout failed");
    }
    return sl;
}

VkPipelineLayout mkS4Pl(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pcBytes) {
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
        throw std::runtime_error("UpwaysS4: vkCreatePipelineLayout failed");
    }
    return pl;
}

VkPipeline mkS4Pipe(VkDevice dev, VkPipelineLayout pl, const std::vector<char>& spv, bool requireWave32) {
    VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS4: vkCreateShaderModule failed");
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
    if (requireWave32) {
        cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        cpi.stage.pNext = &sgInfo;
    }
    VkPipeline p = VK_NULL_HANDLE;
    const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1u, &cpi, nullptr, &p);
    vkDestroyShaderModule(dev, sm, nullptr);
    if (r != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS4: vkCreateComputePipelines failed");
    }
    return p;
}

enum S4BlobIdx : uint32_t {
    B_STEM_W = 0, B_STEM_B,
    B_PROJ1_W, B_PROJ1_B,
    B_ENC1_0_PC_W, B_ENC1_0_PC_B, B_ENC1_0_P1_W, B_ENC1_0_P1_B, B_ENC1_0_P2_W, B_ENC1_0_P2_B,
    B_ENC1_1_PC_W, B_ENC1_1_PC_B, B_ENC1_1_P1_W, B_ENC1_1_P1_B, B_ENC1_1_P2_W, B_ENC1_1_P2_B,
    B_DOWN2_W, B_DOWN2_B,
    B_ENC2_0_PC_W, B_ENC2_0_PC_B, B_ENC2_0_P1_W, B_ENC2_0_P1_B, B_ENC2_0_P2_W, B_ENC2_0_P2_B,
    B_ENC2_1_PC_W, B_ENC2_1_PC_B, B_ENC2_1_P1_W, B_ENC2_1_P1_B, B_ENC2_1_P2_W, B_ENC2_1_P2_B,
    B_DOWN3_W, B_DOWN3_B,
    B_BOT_0_PC_W, B_BOT_0_PC_B, B_BOT_0_P1_W, B_BOT_0_P1_B, B_BOT_0_P2_W, B_BOT_0_P2_B,
    B_BOT_1_PC_W, B_BOT_1_PC_B, B_BOT_1_P1_W, B_BOT_1_P1_B, B_BOT_1_P2_W, B_BOT_1_P2_B,
    B_BOT_2_PC_W, B_BOT_2_PC_B, B_BOT_2_P1_W, B_BOT_2_P1_B, B_BOT_2_P2_W, B_BOT_2_P2_B,
    B_UP2_W, B_UP2_B,
    B_DEC2_0_PC_W, B_DEC2_0_PC_B, B_DEC2_0_P1_W, B_DEC2_0_P1_B, B_DEC2_0_P2_W, B_DEC2_0_P2_B,
    B_DEC2_1_PC_W, B_DEC2_1_PC_B, B_DEC2_1_P1_W, B_DEC2_1_P1_B, B_DEC2_1_P2_W, B_DEC2_1_P2_B,
    B_UP1_W, B_UP1_B,
    B_DEC1_0_PC_W, B_DEC1_0_PC_B, B_DEC1_0_P1_W, B_DEC1_0_P1_B, B_DEC1_0_P2_W, B_DEC1_0_P2_B,
    B_DEC1_1_PC_W, B_DEC1_1_PC_B, B_DEC1_1_P1_W, B_DEC1_1_P1_B, B_DEC1_1_P2_W, B_DEC1_1_P2_B,
    B_STATE_HEAD_W, B_STATE_HEAD_B,
    B_MIX0_W, B_MIX0_B,
    B_L0_HEADS_W, B_L0_HEADS_B,
    B_PART1_W, B_PART1_B,
    B_PART2_W, B_PART2_B,
    B_FILT3_W, B_FILT3_B,
    B_VC2_W, B_VC2_B,
    B_VC1_W, B_VC1_B,
    B_VC0_W, B_VC0_B,
    B_HR_SP1_W, B_HR_SP1_B,
    B_HR_SP2_W, B_HR_SP2_B,
    B_HR_SPH_W, B_HR_SPH_B,
    B_HR_TMP1_W, B_HR_TMP1_B,
    B_HR_TMPH_W, B_HR_TMPH_B,
    B_COUNT
};
static_assert(B_COUNT == 106, "S4BlobIdx B_COUNT mismatch");

struct S4UwswHeader {
    char magic[4];
    uint32_t version, flags;
    uint32_t cS0, c1, c2, c3, cState, cMix;
    uint32_t numBlobs, payloadBase, totalBytes;
    uint32_t pad[4];
};
static_assert(sizeof(S4UwswHeader) == 64, "S4UwswHeader");

struct S4TocEntry { uint32_t offset, size; };

struct S4PrepPc {
    int32_t w, h, stride, padH, fullW, fullH;
    uint32_t bandLrY0, resetHistory;
    float jitterX, jitterY, prevJitterX, prevJitterY;
    float aspect, tanHalfFovY;
    uint32_t camValid, drsChanged;
    float quat[4], transFov[4];
};
static_assert(sizeof(S4PrepPc) == 96, "S4PrepPc");

struct S4S2dPc {
    int32_t l0W, l0H, l0S, l1W, l1H, l1S, l1PH;
    uint32_t resetHistory;
    float dJitX, dJitY;
    uint32_t p0, p1;
};
struct S4DimPc { int32_t w, h, stride, padH; };
struct S4ScalePc { int32_t aW, aH, aS, bW, bH, bS, bPH, pad0; };
struct S4L0Pc { int32_t l0W, l0H, l0S, l0PH, l1W, l1H, l1S, pad0; };
struct S4VcPc { int32_t w, h, s, pH, cW, cH, cS, flags; float exposureScale; uint32_t p0, p1, p2; };
struct S4HrPc {
    int32_t lrW, lrH, lrS, hrW, hrH, hrS, hrPH, fullLrH, fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0, keepHrYStart, keepHrYEnd;
    float jitterX, jitterY, exposureScale;
    uint32_t flags, p0, p1;
};
static_assert(sizeof(S4HrPc) == 80, "S4HrPc");

struct S4Slice { VkDeviceSize off = 0u, sz = 0u; };

struct S4Bind {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize off = 0u;
    VkDeviceSize range = VK_WHOLE_SIZE;
    VkImageView img = VK_NULL_HANDLE;
};

S4Bind s4Buf(const Buffer& b) { return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.getBuffer(), 0u, VK_WHOLE_SIZE, VK_NULL_HANDLE }; }
S4Bind s4Raw(VkBuffer b, VkDeviceSize off, VkDeviceSize sz) { return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b, off, sz, VK_NULL_HANDLE }; }
S4Bind s4Img(VkImageView v) { return { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, 0u, 0u, v }; }

void writeS4Set(VkDevice dev, VkDescriptorSet dst, const std::vector<S4Bind>& binds) {
    std::vector<VkDescriptorBufferInfo> bis(binds.size());
    std::vector<VkDescriptorImageInfo> iis(binds.size());
    std::vector<VkWriteDescriptorSet> ws(binds.size());
    for (size_t i = 0; i < binds.size(); ++i) {
        ws[i] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        ws[i].dstSet = dst;
        ws[i].dstBinding = static_cast<uint32_t>(i);
        ws[i].descriptorCount = 1u;
        ws[i].descriptorType = binds[i].type;
        if (binds[i].type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) {
            iis[i] = { VK_NULL_HANDLE, binds[i].img, VK_IMAGE_LAYOUT_GENERAL };
            ws[i].pImageInfo = &iis[i];
        } else {
            bis[i] = { binds[i].buf, binds[i].off, binds[i].range };
            ws[i].pBufferInfo = &bis[i];
        }
    }
    vkUpdateDescriptorSets(dev, static_cast<uint32_t>(ws.size()), ws.data(), 0u, nullptr);
}

} // namespace

struct UpwaysPipeline::S4State {
    uint32_t slot = 0u;
    glm::vec2 prevJitter{ 0.0f, 0.0f };
    bool lrZeroed = false;
    bool hrZeroed = false;

    uint32_t lrW = 0u, lrH = 0u, lrS = 0u, lrPH = 0u;
    uint32_t l1W = 0u, l1H = 0u, l1S = 0u, l1PH = 0u;
    uint32_t l2W = 0u, l2H = 0u, l2S = 0u, l2PH = 0u;
    uint32_t l3W = 0u, l3H = 0u, l3S = 0u, l3PH = 0u;
    uint32_t hrS = 0u, hrPH = 0u;

    std::unique_ptr<Buffer> weights;
    std::vector<S4Slice> wSlices;

    // Persistent ping-pong states [2]
    std::array<std::unique_ptr<Buffer>, 2> rad, meta, mvv, hHalf, hrSt;

    // LR transients
    std::unique_ptr<Buffer> guidesL0, specMvL0, radRemod, rawCurD, rawCurS, rawWarpD, rawWarpS, confN;
    std::unique_ptr<Buffer> s0, d0, lrComp, cleanRad, okLr, lrAux;
    std::unique_ptr<Buffer> diff0, spec0, m0, p0;
    std::unique_ptr<Buffer> f1, l1A, l1B, skyH1, diff1, spec1, m1, diff1F, spec1F;
    std::unique_ptr<Buffer> f2, l2A, l2B, diff2, spec2, m2, diff2F, spec2F;
    std::unique_ptr<Buffer> f3, l3A, l3B, diff3, spec3, m3, diff3F, spec3F;

    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPrep = VK_NULL_HANDLE, dslS2d = VK_NULL_HANDLE, dslBlk = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslDown = VK_NULL_HANDLE, dslUp = VK_NULL_HANDLE, dslL0 = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPool = VK_NULL_HANDLE, dslVc = VK_NULL_HANDLE, dslMom = VK_NULL_HANDLE, dslHr = VK_NULL_HANDLE;

    VkPipelineLayout plPrep = VK_NULL_HANDLE, plS2d = VK_NULL_HANDLE, plBlk = VK_NULL_HANDLE;
    VkPipelineLayout plDown = VK_NULL_HANDLE, plUp = VK_NULL_HANDLE, plL0 = VK_NULL_HANDLE;
    VkPipelineLayout plPool = VK_NULL_HANDLE, plVc = VK_NULL_HANDLE, plMom = VK_NULL_HANDLE, plHr = VK_NULL_HANDLE;

    VkPipeline pPrep = VK_NULL_HANDLE, pS2d = VK_NULL_HANDLE;
    VkPipeline pBlk48 = VK_NULL_HANDLE, pBlk64 = VK_NULL_HANDLE, pBlk96 = VK_NULL_HANDLE;
    VkPipeline pDown2 = VK_NULL_HANDLE, pDown3 = VK_NULL_HANDLE;
    VkPipeline pUp2 = VK_NULL_HANDLE, pUp1 = VK_NULL_HANDLE;
    VkPipeline pL0 = VK_NULL_HANDLE;
    VkPipeline pPool0 = VK_NULL_HANDLE, pPool1 = VK_NULL_HANDLE, pPool2 = VK_NULL_HANDLE;
    VkPipeline pVc3 = VK_NULL_HANDLE, pVc2 = VK_NULL_HANDLE, pVc1 = VK_NULL_HANDLE, pVc0 = VK_NULL_HANDLE;
    VkPipeline pMom = VK_NULL_HANDLE, pHr = VK_NULL_HANDLE;

    std::array<VkDescriptorSet, 2> dsPrep{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDescriptorSet, 2> dsS2d{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSet dsE1_0 = VK_NULL_HANDLE, dsE1_1 = VK_NULL_HANDLE, dsD2 = VK_NULL_HANDLE;
    VkDescriptorSet dsE2_0 = VK_NULL_HANDLE, dsE2_1 = VK_NULL_HANDLE, dsD3 = VK_NULL_HANDLE;
    VkDescriptorSet dsB0 = VK_NULL_HANDLE, dsB1 = VK_NULL_HANDLE, dsB2 = VK_NULL_HANDLE;
    VkDescriptorSet dsU2 = VK_NULL_HANDLE, dsDe2_0 = VK_NULL_HANDLE, dsDe2_1 = VK_NULL_HANDLE;
    VkDescriptorSet dsU1 = VK_NULL_HANDLE, dsDe1_0 = VK_NULL_HANDLE, dsDe1_1 = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> dsL0{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSet dsPool0 = VK_NULL_HANDLE, dsPool1 = VK_NULL_HANDLE, dsPool2 = VK_NULL_HANDLE;
    VkDescriptorSet dsVc3 = VK_NULL_HANDLE, dsVc2 = VK_NULL_HANDLE, dsVc0 = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> dsVc1{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkDescriptorSet dsMom = VK_NULL_HANDLE;
    std::array<std::array<VkDescriptorSet, 2>, 2> dsHr{};
};

void UpwaysPipeline::S4StateDeleter::operator()(S4State* p) const noexcept {
    delete p;
}

void UpwaysPipeline::initS4StaticResources(const UpwaysStudentShaders& sh, const std::string& weightsPath) {
    m_s4State.reset(new S4State());
    S4State& st = *m_s4State;

    std::ifstream f(weightsPath, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        throw std::runtime_error("UpwaysS4: Failed to open weights file: " + weightsPath);
    }
    const size_t fsz = static_cast<size_t>(f.tellg());
    if (fsz < sizeof(S4UwswHeader)) {
        throw std::runtime_error("UpwaysS4: Weights file too small: " + weightsPath);
    }
    std::vector<uint8_t> raw(fsz);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fsz));

    S4UwswHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "UWSW", 4u) != 0 || hdr.version != 5u || hdr.numBlobs != B_COUNT) {
        throw std::runtime_error("UpwaysS4: Invalid UWSW v5 header in " + weightsPath);
    }
    if (sizeof(S4UwswHeader) + hdr.numBlobs * sizeof(S4TocEntry) > raw.size() || hdr.totalBytes > raw.size()) {
        throw std::runtime_error("UpwaysS4: Truncated UWSW v5 weights file: " + weightsPath);
    }

    st.wSlices.resize(hdr.numBlobs);
    for (uint32_t i = 0u; i < hdr.numBlobs; ++i) {
        S4TocEntry e{};
        std::memcpy(&e, raw.data() + sizeof(S4UwswHeader) + i * sizeof(S4TocEntry), sizeof(e));
        if (static_cast<size_t>(e.offset) + e.size > raw.size()) {
            throw std::runtime_error("UpwaysS4: Out-of-range TOC entry in " + weightsPath);
        }
        st.wSlices[i] = { static_cast<VkDeviceSize>(e.offset), static_cast<VkDeviceSize>(e.size) };
    }

    st.weights = std::make_unique<Buffer>(
        m_allocator,
        static_cast<VkDeviceSize>(raw.size()),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    st.weights->copyFrom(raw.data(), static_cast<VkDeviceSize>(raw.size()));
    st.weights->flush(0u, static_cast<VkDeviceSize>(raw.size()));

    constexpr VkDescriptorType SB = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    constexpr VkDescriptorType SI = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

    st.dslPrep = mkS4Dsl(m_device, { SI,SI,SI,SI,SI,SI, SB,SB,SB,SB,SB, SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB });
    st.dslS2d  = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB });
    st.dslBlk  = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB });
    st.dslDown = mkS4Dsl(m_device, { SB,SB,SB,SB });
    st.dslUp   = mkS4Dsl(m_device, { SB,SB,SB,SB,SB });
    st.dslL0   = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB, SB,SB,SB,SB,SB,SB,SB,SB });
    st.dslPool = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB,SB });
    st.dslVc   = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SI });
    st.dslMom  = mkS4Dsl(m_device, { SB,SB,SB });
    st.dslHr   = mkS4Dsl(m_device, { SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SB,SI,SB });

    st.plPrep = mkS4Pl(m_device, st.dslPrep, sizeof(S4PrepPc));
    st.plS2d  = mkS4Pl(m_device, st.dslS2d,  sizeof(S4S2dPc));
    st.plBlk  = mkS4Pl(m_device, st.dslBlk,  sizeof(S4DimPc));
    st.plDown = mkS4Pl(m_device, st.dslDown, sizeof(S4ScalePc));
    st.plUp   = mkS4Pl(m_device, st.dslUp,   sizeof(S4ScalePc));
    st.plL0   = mkS4Pl(m_device, st.dslL0,   sizeof(S4L0Pc));
    st.plPool = mkS4Pl(m_device, st.dslPool, sizeof(S4ScalePc));
    st.plVc   = mkS4Pl(m_device, st.dslVc,   sizeof(S4VcPc));
    st.plMom  = mkS4Pl(m_device, st.dslMom,  sizeof(S4DimPc));
    st.plHr   = mkS4Pl(m_device, st.dslHr,   sizeof(S4HrPc));

    st.pPrep  = mkS4Pipe(m_device, st.plPrep, sh.s4PrepStemSpv, true);
    st.pS2d   = mkS4Pipe(m_device, st.plS2d,  sh.s4S2dProj1Spv, true);
    st.pBlk48 = mkS4Pipe(m_device, st.plBlk,  sh.s4PartBlk48Spv, true);
    st.pBlk64 = mkS4Pipe(m_device, st.plBlk,  sh.s4PartBlk64Spv, true);
    st.pBlk96 = mkS4Pipe(m_device, st.plBlk,  sh.s4PartBlk96Spv, true);
    st.pDown2 = mkS4Pipe(m_device, st.plDown, sh.s4Down2_48_64Spv, true);
    st.pDown3 = mkS4Pipe(m_device, st.plDown, sh.s4Down2_64_96Spv, true);
    st.pUp2   = mkS4Pipe(m_device, st.plUp,   sh.s4UpCat96_64Spv, true);
    st.pUp1   = mkS4Pipe(m_device, st.plUp,   sh.s4UpCat64_48Spv, true);
    st.pL0    = mkS4Pipe(m_device, st.plL0,   sh.s4L0HeadsAccSpv, true);
    st.pPool0 = mkS4Pipe(m_device, st.plPool, sh.s4PyrPool0Spv, false);
    st.pPool1 = mkS4Pipe(m_device, st.plPool, sh.s4PyrPool1Spv, false);
    st.pPool2 = mkS4Pipe(m_device, st.plPool, sh.s4PyrPool2Spv, false);
    st.pVc3   = mkS4Pipe(m_device, st.plVc,   sh.s4PyrVcycle3Spv, true);
    st.pVc2   = mkS4Pipe(m_device, st.plVc,   sh.s4PyrVcycle2Spv, true);
    st.pVc1   = mkS4Pipe(m_device, st.plVc,   sh.s4PyrVcycle1Spv, true);
    st.pVc0   = mkS4Pipe(m_device, st.plVc,   sh.s4PyrVcycle0Spv, true);
    st.pMom   = mkS4Pipe(m_device, st.plMom,  sh.s4OkMomentsSpv, false);
    st.pHr    = mkS4Pipe(m_device, st.plHr,   sh.s4HrRegmlpV2bSpv, true);

    std::array<VkDescriptorPoolSize, 2> ps{};
    ps[0] = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 512u };
    ps[1] = { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 64u };
    VkDescriptorPoolCreateInfo dpci{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpci.maxSets = 64u;
    dpci.poolSizeCount = static_cast<uint32_t>(ps.size());
    dpci.pPoolSizes = ps.data();
    if (vkCreateDescriptorPool(m_device, &dpci, nullptr, &st.descPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS4: vkCreateDescriptorPool failed");
    }

    auto allocSet = [&](VkDescriptorSetLayout dsl) {
        VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
        ai.descriptorPool = st.descPool;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(m_device, &ai, &ds) != VK_SUCCESS) {
            throw std::runtime_error("UpwaysS4: vkAllocateDescriptorSets failed");
        }
        return ds;
    };

    for (uint32_t s = 0u; s < 2u; ++s) {
        st.dsPrep[s] = allocSet(st.dslPrep);
        st.dsS2d[s]  = allocSet(st.dslS2d);
        st.dsL0[s]   = allocSet(st.dslL0);
        st.dsVc1[s]  = allocSet(st.dslVc);
        for (uint32_t p = 0u; p < 2u; ++p) st.dsHr[s][p] = allocSet(st.dslHr);
    }
    for (VkDescriptorSet* ds : { &st.dsE1_0, &st.dsE1_1, &st.dsE2_0, &st.dsE2_1,
                                 &st.dsB0, &st.dsB1, &st.dsB2, &st.dsDe2_0, &st.dsDe2_1, &st.dsDe1_0, &st.dsDe1_1 }) {
        *ds = allocSet(st.dslBlk);
    }
    st.dsD2 = allocSet(st.dslDown);
    st.dsD3 = allocSet(st.dslDown);
    st.dsU2 = allocSet(st.dslUp);
    st.dsU1 = allocSet(st.dslUp);
    st.dsPool0 = allocSet(st.dslPool);
    st.dsPool1 = allocSet(st.dslPool);
    st.dsPool2 = allocSet(st.dslPool);
    st.dsVc3 = allocSet(st.dslVc);
    st.dsVc2 = allocSet(st.dslVc);
    st.dsVc0 = allocSet(st.dslVc);
    st.dsMom = allocSet(st.dslMom);
}

void UpwaysPipeline::initS4LrBuffers() {
    S4State& st = *m_s4State;
    st.lrW = m_inputWidth;  st.lrH = m_inputHeight;
    st.lrS = alignUpS4(st.lrW, 16u); st.lrPH = alignUpS4(st.lrH, 2u);
    st.l1W = (st.lrW + 1u) / 2u; st.l1H = (st.lrH + 1u) / 2u;
    st.l1S = alignUpS4(st.l1W, 16u); st.l1PH = alignUpS4(st.l1H, 2u);
    st.l2W = (st.l1W + 1u) / 2u; st.l2H = (st.l1H + 1u) / 2u;
    st.l2S = alignUpS4(st.l2W, 16u); st.l2PH = alignUpS4(st.l2H, 2u);
    st.l3W = (st.l2W + 1u) / 2u; st.l3H = (st.l2H + 1u) / 2u;
    st.l3S = alignUpS4(st.l3W, 16u); st.l3PH = alignUpS4(st.l3H, 2u);

    const VkDeviceSize l0N = VkDeviceSize(st.lrS) * st.lrPH;
    const VkDeviceSize l1N = VkDeviceSize(st.l1S) * st.l1PH;
    const VkDeviceSize l2N = VkDeviceSize(st.l2S) * st.l2PH;
    const VkDeviceSize l3N = VkDeviceSize(st.l3S) * st.l3PH;

    auto mk = [&](VkDeviceSize bytes) {
        return std::make_unique<Buffer>(
            m_allocator,
            std::max<VkDeviceSize>(bytes, 256u),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );
    };
    for (uint32_t s = 0u; s < 2u; ++s) {
        st.rad[s]   = mk(l0N * 16u);
        st.meta[s]  = mk(l0N * 16u);
        st.mvv[s]   = mk(l0N * 16u);
        st.hHalf[s] = mk(l1N * 32u);
    }
    st.guidesL0 = mk(l0N * 16u); st.specMvL0 = mk(l0N * 4u);  st.radRemod = mk(l0N * 16u);
    st.rawCurD  = mk(l0N * 8u);  st.rawCurS  = mk(l0N * 8u);  st.rawWarpD = mk(l0N * 8u); st.rawWarpS = mk(l0N * 8u);
    st.confN    = mk(l0N * 8u);
    st.s0       = mk(l0N * 32u); st.d0       = mk(l0N * 64u);
    st.lrComp   = mk(l0N * 16u); st.cleanRad = mk(l0N * 8u);  st.okLr     = mk(l0N * 8u); st.lrAux = mk(l0N * 32u);
    st.diff0    = mk(l0N * 8u);  st.spec0    = mk(l0N * 8u);  st.m0       = mk(l0N * 4u); st.p0    = mk(l0N * 4u);

    st.f1 = mk(l1N * 96u); st.l1A = mk(l1N * 96u); st.l1B = mk(l1N * 96u); st.skyH1 = mk(l1N * 4u);
    st.diff1 = mk(l1N * 8u); st.spec1 = mk(l1N * 8u); st.m1 = mk(l1N * 4u);
    st.diff1F = mk(l1N * 8u); st.spec1F = mk(l1N * 8u);

    st.f2 = mk(l2N * 128u); st.l2A = mk(l2N * 128u); st.l2B = mk(l2N * 128u);
    st.diff2 = mk(l2N * 8u); st.spec2 = mk(l2N * 8u); st.m2 = mk(l2N * 4u);
    st.diff2F = mk(l2N * 8u); st.spec2F = mk(l2N * 8u);

    st.f3 = mk(l3N * 192u); st.l3A = mk(l3N * 192u); st.l3B = mk(l3N * 192u);
    st.diff3 = mk(l3N * 8u); st.spec3 = mk(l3N * 8u); st.m3 = mk(l3N * 4u);
    st.diff3F = mk(l3N * 8u); st.spec3F = mk(l3N * 8u);

    st.lrZeroed = false;
    st.slot = 0u;
    st.prevJitter = glm::vec2(0.0f, 0.0f);
}

void UpwaysPipeline::initS4HrBuffers() {
    S4State& st = *m_s4State;
    st.hrS = alignUpS4(m_outputWidth, 16u);
    st.hrPH = alignUpS4(m_outputHeight, 2u);
    const VkDeviceSize hrN = VkDeviceSize(st.hrS) * st.hrPH;
    for (uint32_t s = 0u; s < 2u; ++s) {
        st.hrSt[s] = std::make_unique<Buffer>(
            m_allocator,
            std::max<VkDeviceSize>(hrN * 8u, 256u),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );
    }
    st.hrZeroed = false;
}

void UpwaysPipeline::zeroS4PendingBuffers(VkCommandBuffer cmd) {
    if (!m_s4State) return;
    S4State& st = *m_s4State;
    bool filled = false;
    if (!st.lrZeroed && st.rad[0]) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            vkCmdFillBuffer(cmd, st.rad[s]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.meta[s]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.mvv[s]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hHalf[s]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
        }
        st.lrZeroed = true;
        filled = true;
    }
    if (!st.hrZeroed && st.hrSt[0]) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            vkCmdFillBuffer(cmd, st.hrSt[s]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
        }
        st.hrZeroed = true;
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

void UpwaysPipeline::refreshS4Descriptors() {
    if (!m_s4State || !m_outputImage || !m_cleanRadLrImage) return;
    S4State& st = *m_s4State;
    VkBuffer wb = st.weights->getBuffer();
    auto ws = [&](uint32_t i) { return s4Raw(wb, st.wSlices[i].off, st.wSlices[i].sz); };
    auto viewOr = [](VkImageView v, const std::unique_ptr<Image>& d) { return v ? v : d->getImageView(); };

    VkImageView vIrr = viewOr(m_mlIrradianceView, m_dummyRgba32ui);
    VkImageView vPg  = viewOr(m_mlPrimaryGuideView, m_dummyRgba32ui);
    VkImageView vSmv = viewOr(m_mlSurfaceMvView, m_dummyR32ui);
    VkImageView vDhd = viewOr(m_mlDiffHitDistView, m_dummyR8);
    VkImageView vSvm = viewOr(m_mlSpecVmvView, m_dummyRg32ui);
    VkImageView vSkp = viewOr(m_mlSkipCompactView, m_dummyR32ui);
    VkImageView vClr = m_cleanRadLrImage->getImageView();
    VkImageView vOut = m_outputImage->getImageView();

    for (uint32_t s = 0u; s < 2u; ++s) {
        uint32_t p = 1u - s;
        writeS4Set(m_device, st.dsPrep[s], {
            s4Img(vIrr), s4Img(vPg), s4Img(vSmv), s4Img(vDhd), s4Img(vSvm), s4Img(vSkp),
            s4Buf(*st.rad[p]), s4Buf(*st.meta[p]), s4Buf(*st.mvv[p]), ws(B_STEM_W), ws(B_STEM_B),
            s4Buf(*st.guidesL0), s4Buf(*st.specMvL0), s4Buf(*st.radRemod),
            s4Buf(*st.rawCurD), s4Buf(*st.rawCurS), s4Buf(*st.rawWarpD), s4Buf(*st.rawWarpS),
            s4Buf(*st.confN), s4Buf(*st.meta[s]), s4Buf(*st.mvv[s]), s4Buf(*st.s0),
        });
        writeS4Set(m_device, st.dsS2d[s], {
            s4Buf(*st.s0), s4Buf(*st.guidesL0), s4Buf(*st.confN), s4Buf(*st.hHalf[p]),
            ws(B_PROJ1_W), ws(B_PROJ1_B), s4Buf(*st.f1), s4Buf(*st.skyH1),
        });
        writeS4Set(m_device, st.dsL0[s], {
            s4Buf(*st.l1A), s4Buf(*st.s0), s4Buf(*st.guidesL0),
            s4Buf(*st.rawCurD), s4Buf(*st.rawCurS), s4Buf(*st.rawWarpD), s4Buf(*st.rawWarpS),
            s4Buf(*st.confN), ws(B_MIX0_W), ws(B_MIX0_B), ws(B_L0_HEADS_W), ws(B_L0_HEADS_B),
            s4Buf(*st.d0), s4Buf(*st.rad[s]), s4Buf(*st.meta[s]),
            s4Buf(*st.diff0), s4Buf(*st.spec0), s4Buf(*st.m0), s4Buf(*st.p0), s4Buf(*st.lrComp),
        });
        writeS4Set(m_device, st.dsVc1[s], {
            s4Buf(*st.l1A), ws(B_VC1_W), ws(B_VC1_B), s4Buf(*st.diff1), s4Buf(*st.spec1),
            s4Buf(*st.diff2F), s4Buf(*st.spec2F), ws(B_STATE_HEAD_W), ws(B_STATE_HEAD_B), s4Buf(*st.skyH1),
            s4Buf(*st.guidesL0), s4Buf(*st.radRemod), s4Buf(*st.diff1F), s4Buf(*st.spec1F), s4Buf(*st.hHalf[s]),
            s4Buf(*st.cleanRad), s4Buf(*st.okLr), s4Img(vClr),
        });
        for (uint32_t pk = 0u; pk < 2u; ++pk) {
            VkBuffer bp = m_bandPackBuffers[pk] ? m_bandPackBuffers[pk] : m_dummyBandPackBuf->getBuffer();
            VkDeviceSize bpSz = m_bandPackBuffers[pk] ? m_bandPackSizes[pk] : VK_WHOLE_SIZE;
            writeS4Set(m_device, st.dsHr[s][pk], {
                s4Buf(*st.cleanRad), s4Buf(*st.guidesL0), s4Buf(*st.specMvL0), s4Buf(*st.confN),
                s4Buf(*st.lrAux), s4Buf(*st.hrSt[p]),
                ws(B_HR_SP1_W), ws(B_HR_SP1_B), ws(B_HR_SP2_W), ws(B_HR_SP2_B),
                ws(B_HR_SPH_W), ws(B_HR_SPH_B), ws(B_HR_TMP1_W), ws(B_HR_TMP1_B),
                ws(B_HR_TMPH_W), ws(B_HR_TMPH_B),
                s4Buf(*st.hrSt[s]), s4Img(vOut), s4Raw(bp, 0u, bpSz),
            });
        }
    }

    auto bindBlk = [&](VkDescriptorSet ds, const Buffer& in, uint32_t baseB, const Buffer& out) {
        writeS4Set(m_device, ds, { s4Buf(in), ws(baseB), ws(baseB + 1u), ws(baseB + 2u), ws(baseB + 3u), ws(baseB + 4u), ws(baseB + 5u), s4Buf(out) });
    };
    bindBlk(st.dsE1_0, *st.f1,  B_ENC1_0_PC_W, *st.l1A);
    bindBlk(st.dsE1_1, *st.l1A, B_ENC1_1_PC_W, *st.l1B);
    writeS4Set(m_device, st.dsD2, { s4Buf(*st.l1B), ws(B_DOWN2_W), ws(B_DOWN2_B), s4Buf(*st.f2) });
    bindBlk(st.dsE2_0, *st.f2,  B_ENC2_0_PC_W, *st.l2A);
    bindBlk(st.dsE2_1, *st.l2A, B_ENC2_1_PC_W, *st.l2B);
    writeS4Set(m_device, st.dsD3, { s4Buf(*st.l2B), ws(B_DOWN3_W), ws(B_DOWN3_B), s4Buf(*st.f3) });
    bindBlk(st.dsB0,   *st.f3,  B_BOT_0_PC_W,  *st.l3A);
    bindBlk(st.dsB1,   *st.l3A, B_BOT_1_PC_W,  *st.l3B);
    bindBlk(st.dsB2,   *st.l3B, B_BOT_2_PC_W,  *st.l3A);
    writeS4Set(m_device, st.dsU2, { s4Buf(*st.l3A), s4Buf(*st.l2B), ws(B_UP2_W), ws(B_UP2_B), s4Buf(*st.l2A) });
    bindBlk(st.dsDe2_0, *st.l2A, B_DEC2_0_PC_W, *st.f2);
    bindBlk(st.dsDe2_1, *st.f2,  B_DEC2_1_PC_W, *st.l2A);
    writeS4Set(m_device, st.dsU1, { s4Buf(*st.l2A), s4Buf(*st.l1B), ws(B_UP1_W), ws(B_UP1_B), s4Buf(*st.l1A) });
    bindBlk(st.dsDe1_0, *st.l1A, B_DEC1_0_PC_W, *st.f1);
    bindBlk(st.dsDe1_1, *st.f1,  B_DEC1_1_PC_W, *st.l1A);

    writeS4Set(m_device, st.dsPool0, { s4Buf(*st.diff0), s4Buf(*st.spec0), s4Buf(*st.m0), s4Buf(*st.p0), s4Buf(*st.p0), s4Buf(*st.p0), s4Buf(*st.diff1), s4Buf(*st.spec1), s4Buf(*st.m1) });
    writeS4Set(m_device, st.dsPool1, { s4Buf(*st.diff1), s4Buf(*st.spec1), s4Buf(*st.m1), s4Buf(*st.l1B), ws(B_PART1_W), ws(B_PART1_B), s4Buf(*st.diff2), s4Buf(*st.spec2), s4Buf(*st.m2) });
    writeS4Set(m_device, st.dsPool2, { s4Buf(*st.diff2), s4Buf(*st.spec2), s4Buf(*st.m2), s4Buf(*st.l2B), ws(B_PART2_W), ws(B_PART2_B), s4Buf(*st.diff3), s4Buf(*st.spec3), s4Buf(*st.m3) });

    VkBuffer dummy = m_dummyBandPackBuf->getBuffer();
    writeS4Set(m_device, st.dsVc3, {
        s4Buf(*st.l3A), ws(B_FILT3_W), ws(B_FILT3_B), s4Buf(*st.diff3), s4Buf(*st.spec3),
        s4Buf(*st.diff3), s4Buf(*st.spec3), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u),
        s4Buf(*st.guidesL0), s4Buf(*st.radRemod), s4Buf(*st.diff3F), s4Buf(*st.spec3F),
        s4Raw(dummy, 0u, 16u), s4Buf(*st.cleanRad), s4Buf(*st.okLr), s4Img(vClr),
    });
    writeS4Set(m_device, st.dsVc2, {
        s4Buf(*st.l2A), ws(B_VC2_W), ws(B_VC2_B), s4Buf(*st.diff2), s4Buf(*st.spec2),
        s4Buf(*st.diff3F), s4Buf(*st.spec3F), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u),
        s4Buf(*st.guidesL0), s4Buf(*st.radRemod), s4Buf(*st.diff2F), s4Buf(*st.spec2F),
        s4Raw(dummy, 0u, 16u), s4Buf(*st.cleanRad), s4Buf(*st.okLr), s4Img(vClr),
    });
    writeS4Set(m_device, st.dsVc0, {
        s4Buf(*st.d0), ws(B_VC0_W), ws(B_VC0_B), s4Buf(*st.diff0), s4Buf(*st.spec0),
        s4Buf(*st.diff1F), s4Buf(*st.spec1F), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u), s4Raw(dummy, 0u, 16u),
        s4Buf(*st.guidesL0), s4Buf(*st.radRemod), s4Buf(*st.diff1F), s4Buf(*st.spec1F),
        s4Raw(dummy, 0u, 16u), s4Buf(*st.cleanRad), s4Buf(*st.okLr), s4Img(vClr),
    });
    writeS4Set(m_device, st.dsMom, { s4Buf(*st.lrComp), s4Buf(*st.okLr), s4Buf(*st.lrAux) });
}

void UpwaysPipeline::destroyS4Resources() {
    if (!m_s4State) return;
    S4State& st = *m_s4State;
    if (m_device != VK_NULL_HANDLE) {
        auto dp = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; } };
        auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        auto dsl = [&](VkDescriptorSetLayout& l) { if (l) { vkDestroyDescriptorSetLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        for (VkPipeline* p : { &st.pPrep, &st.pS2d, &st.pBlk48, &st.pBlk64, &st.pBlk96,
                               &st.pDown2, &st.pDown3, &st.pUp2, &st.pUp1, &st.pL0,
                               &st.pPool0, &st.pPool1, &st.pPool2,
                               &st.pVc3, &st.pVc2, &st.pVc1, &st.pVc0, &st.pMom, &st.pHr }) dp(*p);
        for (VkPipelineLayout* l : { &st.plPrep, &st.plS2d, &st.plBlk, &st.plDown, &st.plUp,
                                     &st.plL0, &st.plPool, &st.plVc, &st.plMom, &st.plHr }) dpl(*l);
        if (st.descPool) vkDestroyDescriptorPool(m_device, st.descPool, nullptr);
        for (VkDescriptorSetLayout* l : { &st.dslPrep, &st.dslS2d, &st.dslBlk, &st.dslDown, &st.dslUp,
                                          &st.dslL0, &st.dslPool, &st.dslVc, &st.dslMom, &st.dslHr }) dsl(*l);
    }
    m_s4State.reset();
}

void UpwaysPipeline::recordS4Frame(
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
    S4State& st = *m_s4State;
    const uint32_t ph = st.slot & 1u;
    const uint32_t packSlot = band.bandPackSlot % 2u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    const bool camValid = (cameraMotion.camMotionParams.y > 0.5f);
    const float aspect = (cameraMotion.camMotionParams.x > 1e-4f)
        ? cameraMotion.camMotionParams.x
        : (static_cast<float>(st.lrW) / static_cast<float>(std::max(fullLrH, 1u)));
    const float tanHalfFovY = (cameraMotion.currToPrevTransView.w > 1e-4f)
        ? cameraMotion.currToPrevTransView.w : 0.41421356f;
    const glm::vec2 prevJit = camValid
        ? glm::vec2(cameraMotion.camMotionParams.z, cameraMotion.camMotionParams.w)
        : (resetHistory ? jitter : st.prevJitter);

    auto disp = [&](VkPipeline pipe, VkPipelineLayout pl, VkDescriptorSet ds, uint32_t gx, uint32_t gy, const auto& pc) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &ds, 0u, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
        s4Barrier(cmd);
    };

    auto gW = [](uint32_t w) { return (w + 15u) / 16u; };
    auto gH = [](uint32_t h) { return (h + 1u) / 2u; };

    const S4PrepPc ppc{
        int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH),
        int32_t(st.lrW), int32_t(fullLrH), band.bandLrY0, resetHistory ? 1u : 0u,
        jitter.x, jitter.y, prevJit.x, prevJit.y,
        aspect, tanHalfFovY, camValid ? 1u : 0u, 0u,
        { cameraMotion.prevToCurrViewQuat.x, cameraMotion.prevToCurrViewQuat.y, cameraMotion.prevToCurrViewQuat.z, cameraMotion.prevToCurrViewQuat.w },
        { cameraMotion.currToPrevTransView.x, cameraMotion.currToPrevTransView.y, cameraMotion.currToPrevTransView.z, tanHalfFovY }
    };
    const S4S2dPc spc{
        int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS),
        int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH),
        resetHistory ? 1u : 0u,
        resetHistory ? 0.0f : (jitter.x - prevJit.x),
        resetHistory ? 0.0f : (jitter.y - prevJit.y), 0u, 0u
    };
    const S4DimPc d0pc{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH) };
    const S4DimPc d1pc{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH) };
    const S4DimPc d2pc{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH) };
    const S4DimPc d3pc{ int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), int32_t(st.l3PH) };
    const S4ScalePc dn2pc{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), 0 };
    const S4ScalePc dn3pc{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), int32_t(st.l3PH), 0 };
    const S4ScalePc up2pc{ int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), 0 };
    const S4ScalePc up1pc{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH), 0 };
    const S4L0Pc l0pc{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH), int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), 0 };
    const S4ScalePc pl0pc{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH), 0 };
    const S4ScalePc pl1pc{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), 0 };
    const S4ScalePc pl2pc{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), int32_t(st.l3PH), 0 };
    const uint32_t vc0Flags = (flags & UPWAYS_FLAG_SKIP_DISPLAY_IMG) ? 16u : 0u;
    const S4VcPc vc3pc{ int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), int32_t(st.l3PH), int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), 0, 1.0f, 0,0,0 };
    const S4VcPc vc2pc{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), int32_t(st.l3W), int32_t(st.l3H), int32_t(st.l3S), 0, 1.0f, 0,0,0 };
    const S4VcPc vc1pc{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH), int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), 0, 1.0f, 0,0,0 };
    const S4VcPc vc0pc{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH), int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(vc0Flags), 1.0f, 0,0,0 };
    const uint32_t hrFlags = (flags & ~1u) | (resetHistory ? 1u : 0u);
    const S4HrPc hrpc{
        int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(m_outputWidth),
        int32_t(m_outputHeight), int32_t(st.hrS), int32_t(st.hrPH), int32_t(fullLrH),
        int32_t(m_outputWidth), int32_t(fullHrH),
        band.bandLrY0, band.bandHrY0, band.keepHrYStart,
        (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
        jitter.x, jitter.y, exposureScale, hrFlags, 0u, 0u
    };

    // 1. Prep + Dual-MV Reproj + 1x1 Stem (prepMs)
    disp(st.pPrep, st.plPrep, st.dsPrep[ph], gW(st.lrW), gH(st.lrH), ppc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
    }

    // 2. S2D FasterNet U-Net + L0 Heads / InvVar LR TAA (denoiserMs)
    disp(st.pS2d,   st.plS2d,  st.dsS2d[ph], gW(st.l1W), gH(st.l1H), spc);
    disp(st.pBlk48, st.plBlk,  st.dsE1_0,    gW(st.l1W), gH(st.l1H), d1pc);
    disp(st.pBlk48, st.plBlk,  st.dsE1_1,    gW(st.l1W), gH(st.l1H), d1pc);
    disp(st.pDown2, st.plDown, st.dsD2,      gW(st.l2W), gH(st.l2H), dn2pc);
    disp(st.pBlk64, st.plBlk,  st.dsE2_0,    gW(st.l2W), gH(st.l2H), d2pc);
    disp(st.pBlk64, st.plBlk,  st.dsE2_1,    gW(st.l2W), gH(st.l2H), d2pc);
    disp(st.pDown3, st.plDown, st.dsD3,      gW(st.l3W), gH(st.l3H), dn3pc);
    disp(st.pBlk96, st.plBlk,  st.dsB0,      gW(st.l3W), gH(st.l3H), d3pc);
    disp(st.pBlk96, st.plBlk,  st.dsB1,      gW(st.l3W), gH(st.l3H), d3pc);
    disp(st.pBlk96, st.plBlk,  st.dsB2,      gW(st.l3W), gH(st.l3H), d3pc);
    disp(st.pUp2,   st.plUp,   st.dsU2,      gW(st.l2W), gH(st.l2H), up2pc);
    disp(st.pBlk64, st.plBlk,  st.dsDe2_0,   gW(st.l2W), gH(st.l2H), d2pc);
    disp(st.pBlk64, st.plBlk,  st.dsDe2_1,   gW(st.l2W), gH(st.l2H), d2pc);
    disp(st.pUp1,   st.plUp,   st.dsU1,      gW(st.l1W), gH(st.l1H), up1pc);
    disp(st.pBlk48, st.plBlk,  st.dsDe1_0,   gW(st.l1W), gH(st.l1H), d1pc);
    disp(st.pBlk48, st.plBlk,  st.dsDe1_1,   gW(st.l1W), gH(st.l1H), d1pc);
    disp(st.pL0,    st.plL0,   st.dsL0[ph],  gW(st.lrW), gH(st.lrH), l0pc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 2u);
    }

    // 3. Convex V-Cycle Pyramid + Oklab Moments (upscalerMs)
    disp(st.pPool0, st.plPool, st.dsPool0, (st.l1W + 15u) / 16u, (st.l1H + 15u) / 16u, pl0pc);
    disp(st.pPool1, st.plPool, st.dsPool1, (st.l2W + 15u) / 16u, (st.l2H + 15u) / 16u, pl1pc);
    disp(st.pPool2, st.plPool, st.dsPool2, (st.l3W + 15u) / 16u, (st.l3H + 15u) / 16u, pl2pc);
    disp(st.pVc3,   st.plVc,   st.dsVc3,    gW(st.l3W), gH(st.l3H), vc3pc);
    disp(st.pVc2,   st.plVc,   st.dsVc2,    gW(st.l2W), gH(st.l2H), vc2pc);
    disp(st.pVc1,   st.plVc,   st.dsVc1[ph], gW(st.l1W), gH(st.l1H), vc1pc);
    disp(st.pVc0,   st.plVc,   st.dsVc0,    gW(st.lrW), gH(st.lrH), vc0pc);
    disp(st.pMom,   st.plMom,  st.dsMom,   (st.lrW + 15u) / 16u, (st.lrH + 15u) / 16u, d0pc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 3u);
    }

    // 4. Single-Pass Fused RegisterMLPHRResolverV2b (resolveMs; runs at 1.0x AND >1.0x!)
    disp(st.pHr, st.plHr, st.dsHr[ph][packSlot], gW(m_outputWidth), gH(m_outputHeight), hrpc);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 4u);
        m_querySlotPending[qSlot] = true;
    }
    st.prevJitter = jitter;
    st.slot ^= 1u;
}

} // namespace pathways
