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

inline uint32_t alignUp32(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline void s3Barrier(VkCommandBuffer cmd) {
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

VkDescriptorSetLayout mkS3Dsl(VkDevice dev, const std::vector<VkDescriptorType>& types) {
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
        throw std::runtime_error("UpwaysS3: vkCreateDescriptorSetLayout failed");
    }
    return sl;
}

VkPipelineLayout mkS3Pl(VkDevice dev, VkDescriptorSetLayout dsl, uint32_t pcBytes) {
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
        throw std::runtime_error("UpwaysS3: vkCreatePipelineLayout failed");
    }
    return pl;
}

VkPipeline mkS3Pipe(VkDevice dev, VkPipelineLayout pl, const std::vector<char>& spv, bool requireWave32) {
    VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = spv.size();
    smi.pCode = reinterpret_cast<const uint32_t*>(spv.data());
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smi, nullptr, &sm) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS3: vkCreateShaderModule failed");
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
        throw std::runtime_error("UpwaysS3: vkCreateComputePipelines failed");
    }
    return p;
}

enum S3BlobIdx : uint32_t {
    B_TSSM_D_IN_W = 0, B_TSSM_D_IN_B, B_TSSM_D_DW_W, B_TSSM_D_DW_B, B_TSSM_D_MID_W, B_TSSM_D_MID_B,
    B_TSSM_D_ST_W, B_TSSM_D_ST_B, B_TSSM_D_GT_W, B_TSSM_D_GT_B, B_TSSM_D_LOGA,
    B_TSSM_S_IN_W, B_TSSM_S_IN_B, B_TSSM_S_DW_W, B_TSSM_S_DW_B, B_TSSM_S_MID_W, B_TSSM_S_MID_B,
    B_TSSM_S_ST_W, B_TSSM_S_ST_B, B_TSSM_S_GT_W, B_TSSM_S_GT_B, B_TSSM_S_LOGA,
    B_L0_STEM_W, B_L0_STEM_B,
    B_L1_DOWN_W, B_L1_DOWN_B, B_L1_SGATE_W, B_L1_SGATE_B,
    B_L1_E0_DW_W, B_L1_E0_DW_B, B_L1_E0_PW1_W, B_L1_E0_PW1_B, B_L1_E0_PW2_W, B_L1_E0_PW2_B, B_L1_E0_LS,
    B_L2_IN_W, B_L2_IN_B, B_L2_SGATE_W, B_L2_SGATE_B,
    B_L2_B0_DW_W, B_L2_B0_DW_B, B_L2_B0_PW1_W, B_L2_B0_PW1_B, B_L2_B0_PW2_W, B_L2_B0_PW2_B, B_L2_B0_LS,
    B_L2_B1_DW_W, B_L2_B1_DW_B, B_L2_B1_PW1_W, B_L2_B1_PW1_B, B_L2_B1_PW2_W, B_L2_B1_PW2_B, B_L2_B1_LS,
    B_L2_SSM_FIN_W, B_L2_SSM_FIN_B, B_L2_SSM_FGATE_W, B_L2_SSM_FGATE_B, B_L2_SSM_FOUT_W, B_L2_SSM_FOUT_B,
    B_L2_SSM_RGATE_W, B_L2_SSM_RGATE_B, B_L2_SSM_REF_W, B_L2_SSM_REF_B, B_L2_SSM_GFEAT, B_L2_SSM_GRAD,
    B_L2_MOE_RF_W, B_L2_MOE_RF_B, B_L2_MOE_RMAT,
    B_L2_MOE_UP0_W, B_L2_MOE_UP0_B, B_L2_MOE_DN0_W, B_L2_MOE_DN0_B,
    B_L2_MOE_UP1_W, B_L2_MOE_UP1_B, B_L2_MOE_DN1_W, B_L2_MOE_DN1_B,
    B_L2_MOE_UP2_W, B_L2_MOE_UP2_B, B_L2_MOE_DN2_W, B_L2_MOE_DN2_B,
    B_L2_MOE_UP3_W, B_L2_MOE_UP3_B, B_L2_MOE_DN3_W, B_L2_MOE_DN3_B,
    B_UP21_Q_W, B_UP21_Q_B, B_UP21_K_W, B_UP21_K_B, B_UP21_WGEOM,
    B_L1_DEC_PW_W, B_L1_DEC_PW_B,
    B_L1_D0_DW_W, B_L1_D0_DW_B, B_L1_D0_PW1_W, B_L1_D0_PW1_B, B_L1_D0_PW2_W, B_L1_D0_PW2_B, B_L1_D0_LS,
    B_L1_SPG_W, B_L1_SPG_B, B_L1_SPP_W, B_L1_SPP_B, B_L1_FILT_W, B_L1_FILT_B,
    B_UP10_Q_W, B_UP10_Q_B, B_UP10_K_W, B_UP10_K_B, B_UP10_WGEOM,
    B_L0_DPW1_W, B_L0_DPW1_B, B_L0_OUT_W, B_L0_OUT_B, B_DIAG_U_W, B_DIAG_U_B,
    B_LEGACY_COUNT,
    // Optional Pure-ML NeuralSubpixHRResolve v2 blobs (present when header flags bit5 is set)
    B_L0_FPROJ_W = B_LEGACY_COUNT, B_L0_FPROJ_B,
    B_HR_LPROJ_W, B_HR_LPROJ_B,
    B_HR_MLP1_W, B_HR_MLP1_B,
    B_HR_DW_W, B_HR_DW_B,
    B_HR_MLP2_W, B_HR_MLP2_B,
    B_HR_GEOM_W, B_HR_EXPA,
    B_NEURAL_HR_COUNT
};
static_assert(B_LEGACY_COUNT == 115, "B_LEGACY_COUNT");
static_assert(B_NEURAL_HR_COUNT == 127, "B_NEURAL_HR_COUNT");

struct S3UwswHeader {
    char magic[4];
    uint32_t version, flags, c0, c1, c2, cStateDiff, cStateSpec, tHidden, numBlobs, payloadBase, totalBytes;
    float maxHrWeight;
    uint32_t pad[3];
};
static_assert(sizeof(S3UwswHeader) == 64, "S3UwswHeader");

struct S3TocEntry { uint32_t offset, size; };

struct S3PrepPc {
    int32_t w, h, stride, padH;
    int32_t fullW, fullH;
    uint32_t bandLrY0, resetHistory;
    float jitterX, jitterY, prevJitterX, prevJitterY;
    float aspect, tanHalfFovY;
    uint32_t camValid, drsChanged;
    float quat[4];
    float transFov[4];
};
static_assert(sizeof(S3PrepPc) == 96, "S3PrepPc");

struct S3DimPc { int32_t w, h, stride, padH; };
struct S3TssmDimPc { int32_t w, h, stride, padH; uint32_t flags; };
struct S3StemPoolPc { int32_t w, h, stride, padH, l1W, l1H, l1Stride, l1PadH; };
struct S3PoolInPc { int32_t outW, outH, outStride, outPadH, inW, inH, inStride, inPadH; uint32_t resetHistory, p0, p1, p2; };
struct S3ScanPc { int32_t w, h, stride, padH; uint32_t axis, blendMode, p0, p1; };
struct S3AffDecPc { int32_t cW, cH, cStride, cPadH, pW, pH, pStride, pPadH; };
struct S3L1SpecPc { int32_t w, h, stride, padH; uint32_t resetHistory, p0, p1, p2; };
struct S3L0DecResPc {
    int32_t cW, cH, cStride, cPadH;
    int32_t pW, pH, pStride, pPadH;
    uint32_t flags;
    float exposureScale;
    uint32_t keepHrYStart, keepHrYEnd;
    uint32_t fullHrW, p0, p1, p2;
};
static_assert(sizeof(S3L0DecResPc) == 64, "S3L0DecResPc");

struct S3HrPhasePc {
    int32_t lrW, lrH, lrStride, hrW;
    int32_t hrH, fullLrH, fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0, keepHrYStart, keepHrYEnd;
    float jitterX, jitterY, maxHrWeight, hrClampSigma;
    float exposureScale;
    uint32_t flags, p0, p1;
};
static_assert(sizeof(S3HrPhasePc) == 80, "S3HrPhasePc");

struct S3HrNeuralPc {
    int32_t lrW, lrH, lrStride, hrW;
    int32_t hrH, hrStride, hrPadH, fullLrH;
    int32_t fullHrW, fullHrH;
    uint32_t bandLrY0, bandHrY0;
    uint32_t keepHrYStart, keepHrYEnd;
    float jitterX, jitterY;
    float exposureScale;
    uint32_t flags, p0, p1;
};
static_assert(sizeof(S3HrNeuralPc) == 80, "S3HrNeuralPc");

struct S3Slice { VkDeviceSize off = 0u, sz = 0u; };

struct S3Bind {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize off = 0u;
    VkDeviceSize range = VK_WHOLE_SIZE;
    VkImageView img = VK_NULL_HANDLE;
};

S3Bind sBuf(const Buffer& b) { return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b.getBuffer(), 0u, VK_WHOLE_SIZE, VK_NULL_HANDLE }; }
S3Bind sRaw(VkBuffer b, VkDeviceSize off, VkDeviceSize sz) { return { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, b, off, sz, VK_NULL_HANDLE }; }
S3Bind sImg(VkImageView v) { return { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_NULL_HANDLE, 0u, 0u, v }; }

} // namespace

struct UpwaysPipeline::S3State {
    float maxHrWeight = 8.0f;
    bool usePureMlTssm = false;
    bool usePureMlSpecFilter = false;
    bool useNeuralHr = false;
    bool useNeuralHr1Pass = false;
    uint32_t slot = 0u;
    glm::vec2 prevJitter{ 0.0f, 0.0f };
    bool lrZeroed = false;
    bool hrZeroed = false;

    uint32_t lrW = 0u, lrH = 0u, lrS = 0u, lrPH = 0u;
    uint32_t l1W = 0u, l1H = 0u, l1S = 0u, l1PH = 0u;
    uint32_t l2W = 0u, l2H = 0u, l2S = 0u, l2PH = 0u;
    uint32_t hrS = 0u, hrPH = 0u;

    std::unique_ptr<Buffer> weights;
    std::vector<S3Slice> wSlices; // 115 (legacy v4) or 127 (pure-ML neural HR v2) aligned slices

    // Persistent ping-pong states [2]
    std::array<std::unique_ptr<Buffer>, 2> rad4, meta, hDiff, hSpec;
    std::array<std::unique_ptr<Buffer>, 2> hL1, hSpecL1, guidesL1;
    std::array<std::unique_ptr<Buffer>, 2> hL2, guidesL2;
    std::array<std::unique_ptr<Buffer>, 2> hrHist, hrState;

    // L0 transients
    std::unique_ptr<Buffer> guidesL0, specMvL0, radRemod, rawCurD, rawCurS, rawWarpD, rawWarpS, confCold, curvL0;
    std::unique_ptr<Buffer> hDiffW, hSpecW, tssmDiffMid, tssmSpecMid;
    std::unique_ptr<Buffer> accDiff, accSpec, uDiff, uSpec, nDiff, nSpec;
    std::unique_ptr<Buffer> f0Out, cleanRadLr, lrMoments, lrFeat16, hrHid16;

    // L1 transients
    std::unique_ptr<Buffer> f0PoolL1, f1In, radL1, uncertL1, mvL1, specMvL1, f1Enc;
    std::unique_ptr<Buffer> dec1Pre, radL2AtL1, dec1Post, radFiltL1, kL1;

    // L2 transients
    std::unique_ptr<Buffer> f2In, radL2, uncertL2, mvL2, specMvL2;
    std::unique_ptr<Buffer> f2Blk0, f2Local, uFeatL2, aFeatL2, edgeL2;
    std::unique_ptr<Buffer> tmpFeatX, tmpFeatY, sySxFeat, sxSyFeat;
    std::unique_ptr<Buffer> radCtrlL2, refineL2, radF32In, kL2;
    std::unique_ptr<Buffer> tmpRadX, tmpRadY, sySxRad, sxSyRad, radFiltL2;

    // Layouts & pipelines
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPrep = VK_NULL_HANDLE, dslTssm = VK_NULL_HANDLE, dslStem = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslPool = VK_NULL_HANDLE, dslBlk = VK_NULL_HANDLE, dslL2Prep = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslScan = VK_NULL_HANDLE, dslPostMoe = VK_NULL_HANDLE, dslRadRef = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslL1DecAff = VK_NULL_HANDLE, dslL1Spec = VK_NULL_HANDLE, dslL0Dec = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslMom = VK_NULL_HANDLE, dslHr = VK_NULL_HANDLE;
    VkDescriptorSetLayout dslHrNeuralP1 = VK_NULL_HANDLE, dslHrNeuralP2 = VK_NULL_HANDLE;

    VkPipelineLayout plPrep = VK_NULL_HANDLE, plTssm = VK_NULL_HANDLE, plStem = VK_NULL_HANDLE;
    VkPipelineLayout plPool = VK_NULL_HANDLE, plBlk = VK_NULL_HANDLE, plL2Prep = VK_NULL_HANDLE;
    VkPipelineLayout plScan = VK_NULL_HANDLE, plPostMoe = VK_NULL_HANDLE, plRadRef = VK_NULL_HANDLE;
    VkPipelineLayout plL1DecAff = VK_NULL_HANDLE, plL1Spec = VK_NULL_HANDLE, plL0Dec = VK_NULL_HANDLE;
    VkPipelineLayout plMom = VK_NULL_HANDLE, plHr = VK_NULL_HANDLE;
    VkPipelineLayout plHrNeuralP1 = VK_NULL_HANDLE, plHrNeuralP2 = VK_NULL_HANDLE;

    VkPipeline pPrepTssmIn = VK_NULL_HANDLE, pTssmCore0 = VK_NULL_HANDLE, pTssmCore1 = VK_NULL_HANDLE, pL0Stem = VK_NULL_HANDLE;
    VkPipeline pPool1 = VK_NULL_HANDLE, pPool2 = VK_NULL_HANDLE, pBlock48 = VK_NULL_HANDLE, pBlock64 = VK_NULL_HANDLE;
    VkPipeline pL2Prep = VK_NULL_HANDLE, pL2Scan0 = VK_NULL_HANDLE, pL2Scan1 = VK_NULL_HANDLE;
    VkPipeline pL2PostMoe = VK_NULL_HANDLE, pL2RadRef = VK_NULL_HANDLE;
    VkPipeline pL1DecAff = VK_NULL_HANDLE, pL1SpecFilt = VK_NULL_HANDLE, pL0DecRes = VK_NULL_HANDLE;
    VkPipeline pLrMoments = VK_NULL_HANDLE, pHrPhase = VK_NULL_HANDLE;
    VkPipeline pHrNeuralP1 = VK_NULL_HANDLE, pHrNeuralP2 = VK_NULL_HANDLE, pHrNeural1Pass = VK_NULL_HANDLE;

    static constexpr uint32_t SETS_PER_PHASE = 31u;
    std::vector<VkDescriptorSet> sets;
};

void UpwaysPipeline::S3StateDeleter::operator()(S3State* p) const noexcept {
    delete p;
}

void UpwaysPipeline::initS3StaticResources(const UpwaysStudentShaders& s, const std::string& weightsPath) {
    m_s3State.reset(new S3State());
    S3State& st = *m_s3State;

    std::ifstream ifs(weightsPath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("UpwaysS3: Failed to open UWSW v4 weights: " + weightsPath);
    }
    const size_t fileSz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> raw(fileSz);
    ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(fileSz));
    if (raw.size() < sizeof(S3UwswHeader)) {
        throw std::runtime_error("UpwaysS3: Truncated UWSW v4 file: " + weightsPath);
    }
    S3UwswHeader hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "UWSW", 4u) != 0 || hdr.version != 4u ||
        (hdr.numBlobs != B_LEGACY_COUNT && hdr.numBlobs != B_NEURAL_HR_COUNT)) {
        throw std::runtime_error("UpwaysS3: Unsupported UWSW v4 header in " + weightsPath);
    }
    st.maxHrWeight = (hdr.maxHrWeight > 1.0f) ? hdr.maxHrWeight : 8.0f;
    st.usePureMlTssm = (hdr.flags & (1u << 3)) != 0u;
    st.usePureMlSpecFilter = (hdr.flags & (1u << 4)) != 0u;
    st.useNeuralHr = ((hdr.flags & (1u << 5)) != 0u) && (hdr.numBlobs == B_NEURAL_HR_COUNT);
    st.useNeuralHr1Pass = st.useNeuralHr && ((hdr.flags & (1u << 6)) != 0u);
    Logger::info("UpwaysS3: Loaded UWSW v4 ({} blobs, flags=0x{:x} [mlTssm={} mlSpec={} neuralHr={} hr1Pass={}])",
                 hdr.numBlobs, hdr.flags, int(st.usePureMlTssm), int(st.usePureMlSpecFilter), int(st.useNeuralHr), int(st.useNeuralHr1Pass));

    std::vector<S3TocEntry> toc(hdr.numBlobs);
    std::memcpy(toc.data(), raw.data() + sizeof(S3UwswHeader), hdr.numBlobs * sizeof(S3TocEntry));

    // Re-pack TOC blobs aligned to m_minStorageOffsetAlign for strict Vulkan spec compliance
    const VkDeviceSize align = m_minStorageOffsetAlign;
    std::vector<uint8_t> blob;
    st.wSlices.reserve(hdr.numBlobs);
    for (uint32_t i = 0u; i < hdr.numBlobs; ++i) {
        if (size_t(toc[i].offset) + size_t(toc[i].size) > raw.size()) {
            throw std::runtime_error("UpwaysS3: Corrupt UWSW v4 TOC entry in " + weightsPath);
        }
        const VkDeviceSize dst = ((static_cast<VkDeviceSize>(blob.size()) + align - 1u) / align) * align;
        blob.resize(static_cast<size_t>(dst) + toc[i].size, 0u);
        std::memcpy(blob.data() + dst, raw.data() + toc[i].offset, toc[i].size);
        st.wSlices.push_back({ dst, static_cast<VkDeviceSize>(toc[i].size) });
    }

    st.weights = std::make_unique<Buffer>(
        m_allocator, static_cast<VkDeviceSize>(blob.size()),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    st.weights->copyFrom(blob.data(), blob.size());

    const auto img = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    const auto buf = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    auto allBufs = [&](uint32_t n) { return std::vector<VkDescriptorType>(n, buf); };

    std::vector<VkDescriptorType> prepTypes(27u, buf);
    for (uint32_t i = 0u; i < 6u; ++i) prepTypes[i] = img;
    st.dslPrep = mkS3Dsl(m_device, prepTypes);
    st.dslTssm = mkS3Dsl(m_device, allBufs(19u));
    st.dslStem = mkS3Dsl(m_device, allBufs(22u));
    st.dslPool = mkS3Dsl(m_device, allBufs(17u));
    st.dslBlk  = mkS3Dsl(m_device, allBufs(9u));
    st.dslL2Prep  = mkS3Dsl(m_device, allBufs(11u));
    st.dslScan    = mkS3Dsl(m_device, allBufs(5u));
    st.dslPostMoe = mkS3Dsl(m_device, allBufs(38u));
    st.dslRadRef  = mkS3Dsl(m_device, allBufs(7u));
    st.dslL1DecAff = mkS3Dsl(m_device, allBufs(13u));
    st.dslL1Spec   = mkS3Dsl(m_device, allBufs(18u));

    std::vector<VkDescriptorType> l0DecTypes(30u, buf);
    l0DecTypes[21] = img; l0DecTypes[22] = img; l0DecTypes[23] = img;
    st.dslL0Dec = mkS3Dsl(m_device, l0DecTypes);
    st.dslMom   = mkS3Dsl(m_device, allBufs(2u));
    st.dslHr    = mkS3Dsl(m_device, { buf, buf, buf, buf, buf, img, buf });
    st.dslHrNeuralP1 = mkS3Dsl(m_device, allBufs(8u));
    std::vector<VkDescriptorType> hrP2Types(15u, buf);
    hrP2Types[13] = img;
    st.dslHrNeuralP2 = mkS3Dsl(m_device, hrP2Types);

    st.plPrep      = mkS3Pl(m_device, st.dslPrep,      sizeof(S3PrepPc));
    st.plTssm      = mkS3Pl(m_device, st.dslTssm,      sizeof(S3TssmDimPc));
    st.plStem      = mkS3Pl(m_device, st.dslStem,      sizeof(S3StemPoolPc));
    st.plPool      = mkS3Pl(m_device, st.dslPool,      sizeof(S3PoolInPc));
    st.plBlk       = mkS3Pl(m_device, st.dslBlk,       sizeof(S3DimPc));
    st.plL2Prep    = mkS3Pl(m_device, st.dslL2Prep,    sizeof(S3DimPc));
    st.plScan      = mkS3Pl(m_device, st.dslScan,      sizeof(S3ScanPc));
    st.plPostMoe   = mkS3Pl(m_device, st.dslPostMoe,   sizeof(S3DimPc));
    st.plRadRef    = mkS3Pl(m_device, st.dslRadRef,    sizeof(S3DimPc));
    st.plL1DecAff  = mkS3Pl(m_device, st.dslL1DecAff,  sizeof(S3AffDecPc));
    st.plL1Spec    = mkS3Pl(m_device, st.dslL1Spec,    sizeof(S3L1SpecPc));
    st.plL0Dec     = mkS3Pl(m_device, st.dslL0Dec,     sizeof(S3L0DecResPc));
    st.plMom       = mkS3Pl(m_device, st.dslMom,       sizeof(S3DimPc));
    st.plHr        = mkS3Pl(m_device, st.dslHr,        sizeof(S3HrPhasePc));
    st.plHrNeuralP1 = mkS3Pl(m_device, st.dslHrNeuralP1, sizeof(S3HrNeuralPc));
    st.plHrNeuralP2 = mkS3Pl(m_device, st.dslHrNeuralP2, sizeof(S3HrNeuralPc));

    st.pPrepTssmIn = mkS3Pipe(m_device, st.plPrep,     s.s3PrepTssmInSpv, true);
    st.pTssmCore0  = mkS3Pipe(m_device, st.plTssm,     s.s3TssmDiffSpv,   true);
    st.pTssmCore1  = mkS3Pipe(m_device, st.plTssm,     s.s3TssmSpecSpv,   true);
    st.pL0Stem     = mkS3Pipe(m_device, st.plStem,     s.s3L0StemSpv,     true);
    st.pPool1      = mkS3Pipe(m_device, st.plPool,     s.s3Pool1Spv,      true);
    st.pPool2      = mkS3Pipe(m_device, st.plPool,     s.s3Pool2Spv,      true);
    st.pBlock48    = mkS3Pipe(m_device, st.plBlk,      s.s3Block48Spv,    true);
    st.pBlock64    = mkS3Pipe(m_device, st.plBlk,      s.s3Block64Spv,    true);
    st.pL2Prep     = mkS3Pipe(m_device, st.plL2Prep,   s.s3L2SsmPrepSpv,  true);
    st.pL2Scan0    = mkS3Pipe(m_device, st.plScan,     s.s3L2ScanFeatSpv, true);
    st.pL2Scan1    = mkS3Pipe(m_device, st.plScan,     s.s3L2ScanRadSpv,  true);
    st.pL2PostMoe  = mkS3Pipe(m_device, st.plPostMoe,  s.s3L2PostMoeSpv,  true);
    st.pL2RadRef   = mkS3Pipe(m_device, st.plRadRef,   s.s3L2RadRefSpv,   false);
    st.pL1DecAff   = mkS3Pipe(m_device, st.plL1DecAff, s.s3L1DecAffSpv,   true);
    st.pL1SpecFilt = mkS3Pipe(m_device, st.plL1Spec,   s.s3L1SpecFiltSpv, true);
    st.pL0DecRes   = mkS3Pipe(m_device, st.plL0Dec,    s.s3L0DecResSpv,   true);
    st.pLrMoments  = mkS3Pipe(m_device, st.plMom,      s.s3LrMomentsSpv,  false);
    st.pHrPhase    = mkS3Pipe(m_device, st.plHr,       s.s3HrPhaseSpv,    false);
    if (st.useNeuralHr1Pass) {
        st.pHrNeural1Pass = mkS3Pipe(m_device, st.plHrNeuralP2, s.s3HrNeural1PassSpv, true);
    } else if (st.useNeuralHr) {
        st.pHrNeuralP1 = mkS3Pipe(m_device, st.plHrNeuralP1, s.s3HrNeuralP1Spv, true);
        st.pHrNeuralP2 = mkS3Pipe(m_device, st.plHrNeuralP2, s.s3HrNeuralP2Spv, true);
    }

    std::array<VkDescriptorPoolSize, 2> ps{{
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1500u },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  80u },
    }};
    VkDescriptorPoolCreateInfo dpi{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    dpi.maxSets = S3State::SETS_PER_PHASE * 2u;
    dpi.poolSizeCount = static_cast<uint32_t>(ps.size());
    dpi.pPoolSizes = ps.data();
    if (vkCreateDescriptorPool(m_device, &dpi, nullptr, &st.descPool) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS3: vkCreateDescriptorPool failed");
    }

    std::vector<VkDescriptorSetLayout> layouts;
    layouts.reserve(S3State::SETS_PER_PHASE * 2u);
    for (int ph = 0; ph < 2; ++ph) {
        const VkDescriptorSetLayout perPh[S3State::SETS_PER_PHASE] = {
            st.dslPrep,     // 0
            st.dslTssm,     // 1: diff
            st.dslTssm,     // 2: spec
            st.dslStem,     // 3
            st.dslPool,     // 4: pool1
            st.dslBlk,      // 5: l1_enc0
            st.dslPool,     // 6: pool2
            st.dslBlk,      // 7: l2_blk0
            st.dslBlk,      // 8: l2_blk1
            st.dslL2Prep,   // 9
            st.dslScan,     // 10: fscan X
            st.dslScan,     // 11: fscan Y
            st.dslScan,     // 12: fscan YX
            st.dslScan,     // 13: fscan XY
            st.dslPostMoe,  // 14
            st.dslScan,     // 15: rscan X
            st.dslScan,     // 16: rscan Y
            st.dslScan,     // 17: rscan YX
            st.dslScan,     // 18: rscan XY
            st.dslRadRef,   // 19
            st.dslL1DecAff, // 20
            st.dslBlk,      // 21: l1_dec0
            st.dslL1Spec,   // 22
            st.dslL0Dec,    // 23: l0_dec slot0
            st.dslL0Dec,    // 24: l0_dec slot1
            st.dslMom,      // 25: lr_moments
            st.dslHr,       // 26: hr_phase slot0
            st.dslHr,       // 27: hr_phase slot1
            st.dslHrNeuralP1, // 28: hr_neural_p1
            st.dslHrNeuralP2, // 29: hr_neural_p2 slot0
            st.dslHrNeuralP2, // 30: hr_neural_p2 slot1
        };
        for (VkDescriptorSetLayout l : perPh) layouts.push_back(l);
    }
    st.sets.resize(layouts.size(), VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo ai{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    ai.descriptorPool = st.descPool;
    ai.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    ai.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &ai, st.sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("UpwaysS3: vkAllocateDescriptorSets failed");
    }
}

void UpwaysPipeline::initS3LrBuffers() {
    if (!m_s3State) return;
    S3State& st = *m_s3State;
    st.lrW = m_inputWidth;
    st.lrH = m_inputHeight;
    st.lrS = alignUp32(st.lrW, 16u);
    st.lrPH = alignUp32(st.lrH, 2u);
    st.l1W = (st.lrW + 1u) / 2u;
    st.l1H = (st.lrH + 1u) / 2u;
    st.l1S = alignUp32(st.l1W, 16u);
    st.l1PH = alignUp32(st.l1H, 2u);
    st.l2W = (st.l1W + 1u) / 2u;
    st.l2H = (st.l1H + 1u) / 2u;
    st.l2S = alignUp32(st.l2W, 16u);
    st.l2PH = alignUp32(st.l2H, 2u);

    const VkDeviceSize n0 = static_cast<VkDeviceSize>(st.lrS) * st.lrPH;
    const VkDeviceSize n1 = static_cast<VkDeviceSize>(st.l1S) * st.l1PH;
    const VkDeviceSize n2 = static_cast<VkDeviceSize>(st.l2S) * st.l2PH;
    const auto ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto ssboZ = ssbo | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    auto mk = [&](VkDeviceSize bytes, VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) {
        return std::make_unique<Buffer>(m_allocator, std::max<VkDeviceSize>(bytes, 256u), u, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    };

    for (int i = 0; i < 2; ++i) {
        st.rad4[i]     = mk(n0 * 16u, ssboZ);
        st.meta[i]     = mk(n0 * 16u, ssboZ);
        st.hDiff[i]    = mk(n0 * 16u, ssboZ);
        st.hSpec[i]    = mk(n0 * 16u, ssboZ);
        st.hL1[i]      = mk(n1 * 48u, ssboZ);
        st.hSpecL1[i]  = mk(n1 * 32u, ssboZ);
        st.guidesL1[i] = mk(n1 * 16u, ssboZ);
        st.hL2[i]      = mk(n2 * 64u, ssboZ);
        st.guidesL2[i] = mk(n2 * 16u, ssboZ);
    }

    st.guidesL0    = mk(n0 * 16u); st.specMvL0 = mk(n0 * 4u);  st.radRemod   = mk(n0 * 16u);
    st.rawCurD     = mk(n0 * 8u);  st.rawCurS  = mk(n0 * 8u);  st.rawWarpD   = mk(n0 * 8u);  st.rawWarpS = mk(n0 * 8u);
    st.confCold    = mk(n0 * 8u);  st.curvL0   = mk(n0 * 2u);
    st.hDiffW      = mk(n0 * 16u); st.hSpecW   = mk(n0 * 16u);
    st.tssmDiffMid = mk(n0 * 32u); st.tssmSpecMid = mk(n0 * 32u);
    st.accDiff     = mk(n0 * 8u);  st.accSpec  = mk(n0 * 8u);
    st.uDiff       = mk(n0 * 2u);  st.uSpec    = mk(n0 * 2u);  st.nDiff = mk(n0 * 2u); st.nSpec = mk(n0 * 2u);
    st.f0Out       = mk(n0 * 32u); st.cleanRadLr = mk(n0 * 8u); st.lrMoments = mk(n0 * 16u);
    st.lrFeat16    = mk(st.useNeuralHr ? (n0 * 16u) : 256u);

    st.f0PoolL1   = mk(n1 * 32u); st.f1In = mk(n1 * 48u); st.radL1 = mk(n1 * 16u);
    st.uncertL1   = mk(n1 * 4u);  st.mvL1 = mk(n1 * 4u);  st.specMvL1 = mk(n1 * 4u);
    st.f1Enc      = mk(n1 * 48u); st.dec1Pre = mk(n1 * 48u); st.radL2AtL1 = mk(n1 * 16u);
    st.dec1Post   = mk(n1 * 48u); st.radFiltL1 = mk(n1 * 16u); st.kL1 = mk(n1 * 32u);

    st.f2In       = mk(n2 * 64u); st.radL2 = mk(n2 * 16u); st.uncertL2 = mk(n2 * 4u);
    st.mvL2       = mk(n2 * 4u);  st.specMvL2 = mk(n2 * 4u);
    st.f2Blk0     = mk(n2 * 64u); st.f2Local = mk(n2 * 64u);
    st.uFeatL2    = mk(n2 * 64u); st.aFeatL2 = mk(n2 * 64u); st.edgeL2 = mk(n2 * 8u);
    st.tmpFeatX   = mk(n2 * 64u); st.tmpFeatY = mk(n2 * 64u); st.sySxFeat = mk(n2 * 64u); st.sxSyFeat = mk(n2 * 64u);
    st.radCtrlL2  = mk(n2 * 32u); st.refineL2 = mk(n2 * 96u); st.radF32In = mk(n2 * 64u); st.kL2 = mk(n2 * 32u);
    st.tmpRadX    = mk(n2 * 64u); st.tmpRadY  = mk(n2 * 64u); st.sySxRad  = mk(n2 * 64u); st.sxSyRad = mk(n2 * 64u);
    st.radFiltL2  = mk(n2 * 16u);

    st.lrZeroed = false;
}

void UpwaysPipeline::initS3HrBuffers() {
    if (!m_s3State) return;
    S3State& st = *m_s3State;
    st.hrS = alignUp32(m_outputWidth, 16u);
    st.hrPH = alignUp32(m_outputHeight, 2u);
    const VkDeviceSize nHr = static_cast<VkDeviceSize>(st.hrS) * st.hrPH;
    const auto ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const auto ssboZ = ssbo | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < 2; ++i) {
        st.hrHist[i] = std::make_unique<Buffer>(
            m_allocator, std::max<VkDeviceSize>(nHr * 8u, 256u), ssboZ, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );
        if (st.useNeuralHr) {
            st.hrState[i] = std::make_unique<Buffer>(
                m_allocator, std::max<VkDeviceSize>(nHr * 8u, 256u), ssboZ, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
            );
        }
    }
    if (st.useNeuralHr && !st.useNeuralHr1Pass) {
        st.hrHid16 = std::make_unique<Buffer>(
            m_allocator, std::max<VkDeviceSize>(nHr * 16u, 256u), ssbo, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );
    }
    st.hrZeroed = false;
}

void UpwaysPipeline::zeroS3PendingBuffers(VkCommandBuffer cmd) {
    if (!m_s3State) return;
    S3State& st = *m_s3State;
    bool did = false;
    if (!st.lrZeroed && st.rad4[0]) {
        for (int i = 0; i < 2; ++i) {
            vkCmdFillBuffer(cmd, st.rad4[i]->getBuffer(),     0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.meta[i]->getBuffer(),     0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hDiff[i]->getBuffer(),    0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hSpec[i]->getBuffer(),    0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hL1[i]->getBuffer(),      0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hSpecL1[i]->getBuffer(),  0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.guidesL1[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.hL2[i]->getBuffer(),      0u, VK_WHOLE_SIZE, 0u);
            vkCmdFillBuffer(cmd, st.guidesL2[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
        }
        st.lrZeroed = true;
        did = true;
    }
    if (!st.hrZeroed && st.hrHist[0]) {
        for (int i = 0; i < 2; ++i) {
            vkCmdFillBuffer(cmd, st.hrHist[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            if (st.hrState[i]) {
                vkCmdFillBuffer(cmd, st.hrState[i]->getBuffer(), 0u, VK_WHOLE_SIZE, 0u);
            }
        }
        st.hrZeroed = true;
        did = true;
    }
    if (did) {
        VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1u;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }
}

void UpwaysPipeline::refreshS3Descriptors() {
    if (!m_s3State || m_s3State->descPool == VK_NULL_HANDLE || !m_outputImage || !m_cleanRadLrImage ||
        !m_adaptiveRayBudgetImage || !m_s3State->rad4[0] || !m_s3State->hrHist[0]) {
        return;
    }
    S3State& st = *m_s3State;
    const VkImageView irrV = m_mlIrradianceView   ? m_mlIrradianceView   : m_dummyRgba32ui->getImageView();
    const VkImageView pgV  = m_mlPrimaryGuideView ? m_mlPrimaryGuideView : m_dummyRgba32ui->getImageView();
    const VkImageView mvV  = m_mlSurfaceMvView    ? m_mlSurfaceMvView    : m_dummyR32ui->getImageView();
    const VkImageView dhdV = m_mlDiffHitDistView  ? m_mlDiffHitDistView  : m_dummyR8->getImageView();
    const VkImageView vmvV = m_mlSpecVmvView      ? m_mlSpecVmvView      : m_dummyRg32ui->getImageView();
    const VkImageView skpV = m_mlSkipCompactView  ? m_mlSkipCompactView  : m_dummyR32ui->getImageView();

    auto wS = [&](S3BlobIdx id) -> S3Bind {
        return sRaw(st.weights->getBuffer(), st.wSlices[id].off, st.wSlices[id].sz);
    };

    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bInfos;
    std::vector<VkDescriptorImageInfo> iInfos;
    writes.reserve(1300); bInfos.reserve(1250); iInfos.reserve(80);

    auto writeSet = [&](VkDescriptorSet ds, std::initializer_list<S3Bind> list) {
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
                iInfos.push_back({ VK_NULL_HANDLE, db.img, VK_IMAGE_LAYOUT_GENERAL });
                w.pImageInfo = &iInfos.back();
            }
            writes.push_back(w);
        }
    };

    for (uint32_t ph = 0u; ph < 2u; ++ph) {
        const uint32_t base = ph * S3State::SETS_PER_PHASE;
        const uint32_t nx = 1u - ph;

        // 0: prep_tssm_in
        writeSet(st.sets[base + 0], {
            sImg(irrV), sImg(pgV), sImg(mvV), sImg(dhdV), sImg(vmvV), sImg(skpV),
            sBuf(*st.rad4[ph]), sBuf(*st.meta[ph]), sBuf(*st.hDiff[ph]), sBuf(*st.hSpec[ph]),
            wS(B_TSSM_D_IN_W), wS(B_TSSM_D_IN_B), wS(B_TSSM_S_IN_W), wS(B_TSSM_S_IN_B),
            sBuf(*st.guidesL0), sBuf(*st.specMvL0), sBuf(*st.radRemod),
            sBuf(*st.rawCurD), sBuf(*st.rawCurS), sBuf(*st.rawWarpD), sBuf(*st.rawWarpS),
            sBuf(*st.confCold), sBuf(*st.curvL0), sBuf(*st.hDiffW), sBuf(*st.hSpecW),
            sBuf(*st.tssmDiffMid), sBuf(*st.tssmSpecMid)
        });
        // 1..2: tssm_core diff & spec
        writeSet(st.sets[base + 1], {
            sBuf(*st.tssmDiffMid), sBuf(*st.hDiffW), sBuf(*st.rawCurD), sBuf(*st.rawWarpD), sBuf(*st.confCold), sBuf(*st.guidesL0),
            wS(B_TSSM_D_LOGA), wS(B_TSSM_D_DW_W), wS(B_TSSM_D_DW_B),
            wS(B_TSSM_D_MID_W), wS(B_TSSM_D_MID_B), wS(B_TSSM_D_ST_W), wS(B_TSSM_D_ST_B),
            wS(B_TSSM_D_GT_W), wS(B_TSSM_D_GT_B),
            sBuf(*st.hDiff[nx]), sBuf(*st.accDiff), sBuf(*st.uDiff), sBuf(*st.nDiff)
        });
        writeSet(st.sets[base + 2], {
            sBuf(*st.tssmSpecMid), sBuf(*st.hSpecW), sBuf(*st.rawCurS), sBuf(*st.rawWarpS), sBuf(*st.confCold), sBuf(*st.guidesL0),
            wS(B_TSSM_S_LOGA), wS(B_TSSM_S_DW_W), wS(B_TSSM_S_DW_B),
            wS(B_TSSM_S_MID_W), wS(B_TSSM_S_MID_B), wS(B_TSSM_S_ST_W), wS(B_TSSM_S_ST_B),
            wS(B_TSSM_S_GT_W), wS(B_TSSM_S_GT_B),
            sBuf(*st.hSpec[nx]), sBuf(*st.accSpec), sBuf(*st.uSpec), sBuf(*st.nSpec)
        });
        // 3: l0_stem (+ LDS pool L0->L1)
        writeSet(st.sets[base + 3], {
            sBuf(*st.accDiff), sBuf(*st.accSpec), sBuf(*st.guidesL0), sBuf(*st.specMvL0),
            sBuf(*st.uDiff), sBuf(*st.uSpec), sBuf(*st.nDiff), sBuf(*st.nSpec), sBuf(*st.curvL0),
            sBuf(*st.hDiff[nx]), sBuf(*st.hSpec[nx]),
            wS(B_L0_STEM_W), wS(B_L0_STEM_B),
            sBuf(*st.f0Out), sBuf(*st.rad4[nx]), sBuf(*st.meta[nx]),
            sBuf(*st.f0PoolL1), sBuf(*st.radL1), sBuf(*st.guidesL1[nx]), sBuf(*st.uncertL1), sBuf(*st.mvL1), sBuf(*st.specMvL1)
        });
        // 4..5: L1 pool_in + enc0
        writeSet(st.sets[base + 4], {
            sBuf(*st.f0PoolL1), sBuf(*st.radL1), sBuf(*st.guidesL1[nx]), sBuf(*st.uncertL1), sBuf(*st.mvL1),
            sBuf(*st.hL1[ph]), sBuf(*st.guidesL1[ph]),
            wS(B_L1_DOWN_W), wS(B_L1_DOWN_B), wS(B_L1_SGATE_W), wS(B_L1_SGATE_B),
            sBuf(*st.f1In), sBuf(*st.radL1), sBuf(*st.guidesL1[nx]), sBuf(*st.uncertL1), sBuf(*st.mvL1), sBuf(*st.specMvL1)
        });
        writeSet(st.sets[base + 5], {
            sBuf(*st.f1In), wS(B_L1_E0_DW_W), wS(B_L1_E0_DW_B),
            wS(B_L1_E0_PW1_W), wS(B_L1_E0_PW1_B), wS(B_L1_E0_PW2_W), wS(B_L1_E0_PW2_B),
            wS(B_L1_E0_LS), sBuf(*st.f1Enc)
        });
        // 6..8: L2 pool_in + local_blocks[0..1]
        writeSet(st.sets[base + 6], {
            sBuf(*st.f1Enc), sBuf(*st.radL1), sBuf(*st.guidesL1[nx]), sBuf(*st.uncertL1), sBuf(*st.mvL1),
            sBuf(*st.hL2[ph]), sBuf(*st.guidesL2[ph]),
            wS(B_L2_IN_W), wS(B_L2_IN_B), wS(B_L2_SGATE_W), wS(B_L2_SGATE_B),
            sBuf(*st.f2In), sBuf(*st.radL2), sBuf(*st.guidesL2[nx]), sBuf(*st.uncertL2), sBuf(*st.mvL2), sBuf(*st.specMvL2)
        });
        writeSet(st.sets[base + 7], {
            sBuf(*st.f2In), wS(B_L2_B0_DW_W), wS(B_L2_B0_DW_B),
            wS(B_L2_B0_PW1_W), wS(B_L2_B0_PW1_B), wS(B_L2_B0_PW2_W), wS(B_L2_B0_PW2_B),
            wS(B_L2_B0_LS), sBuf(*st.f2Blk0)
        });
        writeSet(st.sets[base + 8], {
            sBuf(*st.f2Blk0), wS(B_L2_B1_DW_W), wS(B_L2_B1_DW_B),
            wS(B_L2_B1_PW1_W), wS(B_L2_B1_PW1_B), wS(B_L2_B1_PW2_W), wS(B_L2_B1_PW2_B),
            wS(B_L2_B1_LS), sBuf(*st.f2Local)
        });
        // 9..13: L2 SSM prep + 2D feature associative prefix scans
        writeSet(st.sets[base + 9], {
            sBuf(*st.f2Local), wS(B_L2_SSM_FIN_W), wS(B_L2_SSM_FIN_B),
            wS(B_L2_SSM_FGATE_W), wS(B_L2_SSM_FGATE_B), sBuf(*st.uFeatL2), sBuf(*st.aFeatL2),
            sBuf(*st.guidesL2[nx]), wS(B_L2_SSM_GFEAT), wS(B_L2_SSM_GRAD), sBuf(*st.edgeL2)
        });
        writeSet(st.sets[base + 10], { sBuf(*st.edgeL2), wS(B_L2_SSM_GFEAT), sBuf(*st.uFeatL2),  sBuf(*st.aFeatL2), sBuf(*st.tmpFeatX) });
        writeSet(st.sets[base + 11], { sBuf(*st.edgeL2), wS(B_L2_SSM_GFEAT), sBuf(*st.uFeatL2),  sBuf(*st.aFeatL2), sBuf(*st.tmpFeatY) });
        writeSet(st.sets[base + 12], { sBuf(*st.edgeL2), wS(B_L2_SSM_GFEAT), sBuf(*st.tmpFeatX), sBuf(*st.aFeatL2), sBuf(*st.sySxFeat) });
        writeSet(st.sets[base + 13], { sBuf(*st.edgeL2), wS(B_L2_SSM_GFEAT), sBuf(*st.tmpFeatY), sBuf(*st.aFeatL2), sBuf(*st.sxSyFeat) });
        // 14: L2 post + SoftMaterialMoE + up21.k
        writeSet(st.sets[base + 14], {
            sBuf(*st.f2Local), sBuf(*st.sySxFeat), sBuf(*st.sxSyFeat), sBuf(*st.radL2), sBuf(*st.guidesL2[nx]), sBuf(*st.uncertL2),
            wS(B_L2_SSM_FOUT_W), wS(B_L2_SSM_FOUT_B), wS(B_L2_SSM_RGATE_W), wS(B_L2_SSM_RGATE_B),
            wS(B_L2_SSM_REF_W), wS(B_L2_SSM_REF_B), wS(B_L2_MOE_RF_W), wS(B_L2_MOE_RF_B), wS(B_L2_MOE_RMAT),
            wS(B_L2_MOE_UP0_W), wS(B_L2_MOE_UP0_B), wS(B_L2_MOE_DN0_W), wS(B_L2_MOE_DN0_B),
            wS(B_L2_MOE_UP1_W), wS(B_L2_MOE_UP1_B), wS(B_L2_MOE_DN1_W), wS(B_L2_MOE_DN1_B),
            wS(B_L2_MOE_UP2_W), wS(B_L2_MOE_UP2_B), wS(B_L2_MOE_DN2_W), wS(B_L2_MOE_DN2_B),
            wS(B_L2_MOE_UP3_W), wS(B_L2_MOE_UP3_B), wS(B_L2_MOE_DN3_W), wS(B_L2_MOE_DN3_B),
            wS(B_UP21_K_W), wS(B_UP21_K_B),
            sBuf(*st.hL2[nx]), sBuf(*st.radCtrlL2), sBuf(*st.refineL2), sBuf(*st.radF32In), sBuf(*st.kL2)
        });
        // 15..19: L2 2D radiance associative scans + 3x3 refine
        writeSet(st.sets[base + 15], { sBuf(*st.edgeL2), wS(B_L2_SSM_GRAD), sBuf(*st.radF32In), sBuf(*st.radCtrlL2), sBuf(*st.tmpRadX) });
        writeSet(st.sets[base + 16], { sBuf(*st.edgeL2), wS(B_L2_SSM_GRAD), sBuf(*st.radF32In), sBuf(*st.radCtrlL2), sBuf(*st.tmpRadY) });
        writeSet(st.sets[base + 17], { sBuf(*st.edgeL2), wS(B_L2_SSM_GRAD), sBuf(*st.tmpRadX),  sBuf(*st.radCtrlL2), sBuf(*st.sySxRad) });
        writeSet(st.sets[base + 18], { sBuf(*st.edgeL2), wS(B_L2_SSM_GRAD), sBuf(*st.tmpRadY),  sBuf(*st.radCtrlL2), sBuf(*st.sxSyRad) });
        writeSet(st.sets[base + 19], { sBuf(*st.radL2), sBuf(*st.sySxRad), sBuf(*st.sxSyRad), sBuf(*st.radCtrlL2), sBuf(*st.refineL2), sBuf(*st.guidesL2[nx]), sBuf(*st.radFiltL2) });
        // 20..22: L1 dec affinity + dec0 + spec_filt
        writeSet(st.sets[base + 20], {
            sBuf(*st.f1Enc), sBuf(*st.hL2[nx]), sBuf(*st.kL2), sBuf(*st.radFiltL2), sBuf(*st.guidesL1[nx]), sBuf(*st.guidesL2[nx]),
            wS(B_UP21_Q_W), wS(B_UP21_Q_B), wS(B_UP21_WGEOM), wS(B_L1_DEC_PW_W), wS(B_L1_DEC_PW_B),
            sBuf(*st.dec1Pre), sBuf(*st.radL2AtL1)
        });
        writeSet(st.sets[base + 21], {
            sBuf(*st.dec1Pre), wS(B_L1_D0_DW_W), wS(B_L1_D0_DW_B),
            wS(B_L1_D0_PW1_W), wS(B_L1_D0_PW1_B), wS(B_L1_D0_PW2_W), wS(B_L1_D0_PW2_B),
            wS(B_L1_D0_LS), sBuf(*st.dec1Post)
        });
        writeSet(st.sets[base + 22], {
            sBuf(*st.dec1Post), sBuf(*st.hSpecL1[ph]), sBuf(*st.guidesL1[ph]), sBuf(*st.guidesL1[nx]), sBuf(*st.specMvL1), sBuf(*st.radL1),
            wS(B_L1_SPG_W), wS(B_L1_SPG_B), wS(B_L1_SPP_W), wS(B_L1_SPP_B),
            wS(B_L1_FILT_W), wS(B_L1_FILT_B), wS(B_UP10_K_W), wS(B_UP10_K_B),
            sBuf(*st.hL1[nx]), sBuf(*st.hSpecL1[nx]), sBuf(*st.radFiltL1), sBuf(*st.kL1)
        });
        // 25: lr_moments
        writeSet(st.sets[base + 25], { sBuf(*st.cleanRadLr), sBuf(*st.lrMoments) });

        // 23..24 (L0 dec) & 26..27 (HR phase) & 28..30 (HR neural v2/v4) for bandPack slots 0 & 1
        if (st.useNeuralHr && !st.useNeuralHr1Pass && st.hrState[0] && st.hrHid16) {
            writeSet(st.sets[base + 28u], {
                sBuf(*st.cleanRadLr), sBuf(*st.guidesL0), sBuf(*st.lrFeat16),
                sBuf(*st.hrHist[ph]), sBuf(*st.hrState[ph]),
                wS(B_HR_MLP1_W), wS(B_HR_MLP1_B),
                sBuf(*st.hrHid16)
            });
        }
        for (uint32_t p = 0u; p < 2u; ++p) {
            const VkBuffer bp = (m_bandPackBuffers[p] != VK_NULL_HANDLE) ? m_bandPackBuffers[p] : m_dummyBandPackBuf->getBuffer();
            const VkDeviceSize bs = (m_bandPackBuffers[p] != VK_NULL_HANDLE && m_bandPackSizes[p] > 0u) ? m_bandPackSizes[p] : m_dummyBandPackBuf->getSize();
            writeSet(st.sets[base + 23u + p], {
                sBuf(*st.f0Out), sBuf(*st.hL1[nx]), sBuf(*st.kL1), sBuf(*st.radFiltL1), sBuf(*st.radL2AtL1), sBuf(*st.rad4[nx]),
                sBuf(*st.guidesL0), sBuf(*st.guidesL1[nx]), sBuf(*st.specMvL0), sBuf(*st.radRemod), sBuf(*st.confCold),
                wS(B_UP10_Q_W), wS(B_UP10_Q_B), wS(B_UP10_WGEOM),
                wS(B_L0_DPW1_W), wS(B_L0_DPW1_B), wS(B_L0_OUT_W), wS(B_L0_OUT_B), wS(B_DIAG_U_W), wS(B_DIAG_U_B),
                sBuf(*st.cleanRadLr),
                sImg(m_cleanRadLrImage->getImageView()),
                sImg(m_adaptiveRayBudgetImage->getImageView()),
                sImg(m_outputImage->getImageView()),
                sRaw(bp, 0u, bs),
                st.useNeuralHr ? wS(B_L0_FPROJ_W) : wS(B_DIAG_U_W),
                st.useNeuralHr ? wS(B_L0_FPROJ_B) : wS(B_DIAG_U_B),
                st.useNeuralHr ? wS(B_HR_LPROJ_W) : wS(B_DIAG_U_W),
                st.useNeuralHr ? wS(B_HR_LPROJ_B) : wS(B_DIAG_U_B),
                sBuf(*st.lrFeat16)
            });
            writeSet(st.sets[base + 26u + p], {
                sBuf(*st.cleanRadLr), sBuf(*st.guidesL0), sBuf(*st.lrMoments),
                sBuf(*st.hrHist[ph]), sBuf(*st.hrHist[nx]),
                sImg(m_outputImage->getImageView()),
                sRaw(bp, 0u, bs)
            });
            if (st.useNeuralHr1Pass && st.hrState[0]) {
                writeSet(st.sets[base + 29u + p], {
                    sBuf(*st.cleanRadLr), sBuf(*st.guidesL0), sBuf(*st.lrFeat16),
                    sBuf(*st.hrHist[ph]), sBuf(*st.hrState[ph]),
                    wS(B_HR_MLP1_W), wS(B_HR_MLP1_B),
                    wS(B_HR_MLP2_W), wS(B_HR_MLP2_B),
                    wS(B_HR_GEOM_W), wS(B_HR_EXPA),
                    sBuf(*st.hrHist[nx]), sBuf(*st.hrState[nx]),
                    sImg(m_outputImage->getImageView()),
                    sRaw(bp, 0u, bs)
                });
            } else if (st.useNeuralHr && st.hrState[0] && st.hrHid16) {
                writeSet(st.sets[base + 29u + p], {
                    sBuf(*st.hrHid16), sBuf(*st.cleanRadLr), sBuf(*st.guidesL0),
                    sBuf(*st.hrHist[ph]), sBuf(*st.hrState[ph]),
                    wS(B_HR_DW_W), wS(B_HR_DW_B),
                    wS(B_HR_MLP2_W), wS(B_HR_MLP2_B),
                    wS(B_HR_GEOM_W), wS(B_HR_EXPA),
                    sBuf(*st.hrHist[nx]), sBuf(*st.hrState[nx]),
                    sImg(m_outputImage->getImageView()),
                    sRaw(bp, 0u, bs)
                });
            }
        }
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void UpwaysPipeline::destroyS3Resources() {
    if (!m_s3State) return;
    S3State& st = *m_s3State;
    if (m_device != VK_NULL_HANDLE) {
        auto dp  = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(m_device, p, nullptr); p = VK_NULL_HANDLE; } };
        auto dpl = [&](VkPipelineLayout& l) { if (l) { vkDestroyPipelineLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        auto dsl = [&](VkDescriptorSetLayout& l) { if (l) { vkDestroyDescriptorSetLayout(m_device, l, nullptr); l = VK_NULL_HANDLE; } };
        for (VkPipeline* p : {
                &st.pPrepTssmIn, &st.pTssmCore0, &st.pTssmCore1, &st.pL0Stem,
                &st.pPool1, &st.pPool2, &st.pBlock48, &st.pBlock64,
                &st.pL2Prep, &st.pL2Scan0, &st.pL2Scan1, &st.pL2PostMoe, &st.pL2RadRef,
                &st.pL1DecAff, &st.pL1SpecFilt, &st.pL0DecRes, &st.pLrMoments, &st.pHrPhase,
                &st.pHrNeuralP1, &st.pHrNeuralP2, &st.pHrNeural1Pass }) dp(*p);
        for (VkPipelineLayout* l : {
                &st.plPrep, &st.plTssm, &st.plStem, &st.plPool, &st.plBlk, &st.plL2Prep,
                &st.plScan, &st.plPostMoe, &st.plRadRef, &st.plL1DecAff, &st.plL1Spec,
                &st.plL0Dec, &st.plMom, &st.plHr, &st.plHrNeuralP1, &st.plHrNeuralP2 }) dpl(*l);
        if (st.descPool) vkDestroyDescriptorPool(m_device, st.descPool, nullptr);
        for (VkDescriptorSetLayout* l : {
                &st.dslPrep, &st.dslTssm, &st.dslStem, &st.dslPool, &st.dslBlk, &st.dslL2Prep,
                &st.dslScan, &st.dslPostMoe, &st.dslRadRef, &st.dslL1DecAff, &st.dslL1Spec,
                &st.dslL0Dec, &st.dslMom, &st.dslHr, &st.dslHrNeuralP1, &st.dslHrNeuralP2 }) dsl(*l);
    }
    m_s3State.reset();
}

void UpwaysPipeline::recordS3Frame(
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
    S3State& st = *m_s3State;
    const uint32_t ph = st.slot & 1u;
    const uint32_t base = ph * S3State::SETS_PER_PHASE;
    const uint32_t packSlot = band.bandPackSlot % 2u;
    const uint32_t fullLrH = (band.fullLrHeight > 0u) ? band.fullLrHeight : m_inputHeight;
    const uint32_t fullHrH = (band.fullHrHeight > 0u) ? band.fullHrHeight : m_outputFullHeight;
    const bool camValid = (cameraMotion.camMotionParams.y > 0.5f);
    const float aspect = (cameraMotion.camMotionParams.x > 1e-4f)
        ? cameraMotion.camMotionParams.x
        : (static_cast<float>(st.lrW) / static_cast<float>(std::max(fullLrH, 1u)));
    const float tanHalfFovY = (cameraMotion.currToPrevTransView.w > 1e-4f)
        ? cameraMotion.currToPrevTransView.w : 0.5f;
    const glm::vec2 prevJit = camValid
        ? glm::vec2(cameraMotion.camMotionParams.z, cameraMotion.camMotionParams.w)
        : (resetHistory ? jitter : st.prevJitter);
    const bool doHr = (flags & UPWAYS_FLAG_ENABLE_SUPERRES) != 0u &&
                      (m_outputWidth != st.lrW || m_outputHeight != st.lrH);

    auto dispNoBar = [&](uint32_t off, VkPipeline pipe, VkPipelineLayout pl, uint32_t gx, uint32_t gy, const auto& pc) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0u, 1u, &st.sets[base + off], 0u, nullptr);
        vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1u);
    };
    auto disp = [&](uint32_t off, VkPipeline pipe, VkPipelineLayout pl, uint32_t gx, uint32_t gy, const auto& pc) {
        dispNoBar(off, pipe, pl, gx, gy, pc);
        s3Barrier(cmd);
    };

    const uint32_t g0x = (st.lrS + 15u) / 16u, g0y = (st.lrPH + 1u) / 2u;
    const uint32_t g1x = (st.l1S + 15u) / 16u, g1y = (st.l1PH + 1u) / 2u;
    const uint32_t g2x = (st.l2S + 15u) / 16u, g2y = (st.l2PH + 1u) / 2u;
    const S3DimPc d0{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH) };
    const S3DimPc d1{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH) };
    const S3DimPc d2{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH) };

    // 1. Prep + Dual-MV Reproj + TSSM Core (prepMs)
    S3PrepPc prepPc{
        int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH),
        int32_t(st.lrW), int32_t(fullLrH), band.bandLrY0, resetHistory ? 1u : 0u,
        jitter.x, jitter.y, prevJit.x, prevJit.y,
        aspect, tanHalfFovY, camValid ? 1u : 0u, 0u,
        { cameraMotion.prevToCurrViewQuat.x, cameraMotion.prevToCurrViewQuat.y, cameraMotion.prevToCurrViewQuat.z, cameraMotion.prevToCurrViewQuat.w },
        { cameraMotion.currToPrevTransView.x, cameraMotion.currToPrevTransView.y, cameraMotion.currToPrevTransView.z, tanHalfFovY }
    };
    disp(0u, st.pPrepTssmIn, st.plPrep, g0x, g0y, prepPc);
    const S3TssmDimPc td0{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH), st.usePureMlTssm ? 1u : 0u };
    dispNoBar(1u, st.pTssmCore0, st.plTssm, g0x, g0y, td0);
    dispNoBar(2u, st.pTssmCore1, st.plTssm, g0x, g0y, td0);
    s3Barrier(cmd);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 1u);
    }

    // 2. Stem + L1 Enc + L2 2D Spatial SSM + SoftMaterialMoE + L1 Dec (denoiserMs)
    S3StemPoolPc sp0{ int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH),
                      int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH) };
    disp(3u, st.pL0Stem, st.plStem, g0x, g0y, sp0);

    S3PoolInPc p1{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH),
                   int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH),
                   resetHistory ? 1u : 0u, 0u, 0u, 0u };
    disp(4u, st.pPool1, st.plPool, g1x, g1y, p1);
    disp(5u, st.pBlock48, st.plBlk, g1x, g1y, d1);

    S3PoolInPc p2{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH),
                   int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH),
                   resetHistory ? 1u : 0u, 0u, 0u, 0u };
    disp(6u, st.pPool2, st.plPool, g2x, g2y, p2);
    disp(7u, st.pBlock64, st.plBlk, g2x, g2y, d2);
    disp(8u, st.pBlock64, st.plBlk, g2x, g2y, d2);
    disp(9u, st.pL2Prep, st.plL2Prep, g2x, g2y, d2);

    const S3ScanPc scX{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), 0u, 0u, 0u, 0u };
    const S3ScanPc scY{ int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH), 1u, 0u, 0u, 0u };
    dispNoBar(10u, st.pL2Scan0, st.plScan, st.l2H * 8u, 1u, scX);
    dispNoBar(11u, st.pL2Scan0, st.plScan, st.l2W * 8u, 1u, scY);
    s3Barrier(cmd);
    dispNoBar(12u, st.pL2Scan0, st.plScan, st.l2W * 8u, 1u, scY);
    dispNoBar(13u, st.pL2Scan0, st.plScan, st.l2H * 8u, 1u, scX);
    s3Barrier(cmd);

    disp(14u, st.pL2PostMoe, st.plPostMoe, g2x, g2y, d2);
    dispNoBar(15u, st.pL2Scan1, st.plScan, st.l2H * 4u, 1u, scX);
    dispNoBar(16u, st.pL2Scan1, st.plScan, st.l2W * 4u, 1u, scY);
    s3Barrier(cmd);
    dispNoBar(17u, st.pL2Scan1, st.plScan, st.l2W * 4u, 1u, scY);
    dispNoBar(18u, st.pL2Scan1, st.plScan, st.l2H * 4u, 1u, scX);
    s3Barrier(cmd);
    disp(19u, st.pL2RadRef, st.plRadRef, (st.l2S + 15u) / 16u, (st.l2PH + 7u) / 8u, d2);

    S3AffDecPc a21{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH),
                    int32_t(st.l2W), int32_t(st.l2H), int32_t(st.l2S), int32_t(st.l2PH) };
    disp(20u, st.pL1DecAff, st.plL1DecAff, g1x, g1y, a21);
    disp(21u, st.pBlock48, st.plBlk, g1x, g1y, d1);
    S3L1SpecPc sp1{ int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH), resetHistory ? 1u : 0u, 0u, 0u, 0u };
    disp(22u, st.pL1SpecFilt, st.plL1Spec, g1x, g1y, sp1);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 2u);
    }

    // 3. Super-Fused L0 Affinity + Decoder + 3x3 Filter + 4-Scale Mix + Remod (+ optional lr_feat16) (upscalerMs)
    uint32_t l0Flags = (m_writeAdaptiveRayBudget ? 2u : 0u) |
                       (st.usePureMlSpecFilter ? 32u : 0u) |
                       ((st.useNeuralHr && doHr) ? 64u : 0u);
    if (!doHr) {
        l0Flags |= 4u;
        if ((flags & UPWAYS_FLAG_FUSED_BAND_PACK) != 0u) l0Flags |= 8u;
        if ((flags & UPWAYS_FLAG_SKIP_DISPLAY_IMG) != 0u) l0Flags |= 16u;
    }
    S3L0DecResPc a10{
        int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(st.lrPH),
        int32_t(st.l1W), int32_t(st.l1H), int32_t(st.l1S), int32_t(st.l1PH),
        l0Flags, exposureScale, band.keepHrYStart,
        (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
        m_outputWidth, 0u, 0u, 0u
    };
    disp(23u + packSlot, st.pL0DecRes, st.plL0Dec, g0x, g0y, a10);
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 3u);
    }

    // 4. HR Resolve (resolveMs; skipped at 1.0x!)
    if (doHr) {
        const uint32_t hrFlags = (flags & ~1u) | (resetHistory ? 1u : 0u);
        if (st.useNeuralHr) {
            const uint32_t ghrX = (st.hrS + 15u) / 16u;
            const uint32_t ghrY = (st.hrPH + 1u) / 2u;
            S3HrNeuralPc npc{
                int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(m_outputWidth),
                int32_t(m_outputHeight), int32_t(st.hrS), int32_t(st.hrPH), int32_t(fullLrH),
                int32_t(m_outputWidth), int32_t(fullHrH),
                band.bandLrY0, band.bandHrY0, band.keepHrYStart,
                (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
                jitter.x, jitter.y, exposureScale, hrFlags, 0u, 0u
            };
            if (st.useNeuralHr1Pass) {
                disp(29u + packSlot, st.pHrNeural1Pass, st.plHrNeuralP2, ghrX, ghrY, npc);
            } else {
                disp(28u, st.pHrNeuralP1, st.plHrNeuralP1, ghrX, ghrY, npc);
                disp(29u + packSlot, st.pHrNeuralP2, st.plHrNeuralP2, ghrX, ghrY, npc);
            }
        } else {
            disp(25u, st.pLrMoments, st.plMom, (st.lrS + 15u) / 16u, (st.lrPH + 7u) / 8u, d0);
            S3HrPhasePc hpc{
                int32_t(st.lrW), int32_t(st.lrH), int32_t(st.lrS), int32_t(m_outputWidth),
                int32_t(m_outputHeight), int32_t(fullLrH), int32_t(m_outputWidth), int32_t(fullHrH),
                band.bandLrY0, band.bandHrY0, band.keepHrYStart,
                (band.keepHrYEnd > 0u) ? band.keepHrYEnd : m_outputHeight,
                jitter.x, jitter.y, st.maxHrWeight, 1.5f,
                exposureScale, hrFlags, 0u, 0u
            };
            disp(26u + packSlot, st.pHrPhase, st.plHr, (m_outputWidth + 15u) / 16u, (m_outputHeight + 7u) / 8u, hpc);
        }
    }

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, m_queryPool, qSlot * QUERIES_PER_SLOT + 4u);
        m_querySlotPending[qSlot] = true;
    }
    st.prevJitter = jitter;
    st.slot ^= 1u;
}

} // namespace pathways
