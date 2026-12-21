#include "rt/SpatialLightGridPipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pathways {

namespace {

void computePercentileStats(std::vector<double> samples,
                            double& outMean,
                            double& outP95,
                            double& outMax) {
    outMean = 0.0;
    outP95 = 0.0;
    outMax = 0.0;
    if (samples.empty()) {
        return;
    }
    double sum = 0.0;
    for (double v : samples) {
        sum += v;
    }
    outMean = sum / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    const double idx = 0.95 * static_cast<double>(samples.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(samples.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    outP95 = samples[lo] * (1.0 - frac) + samples[hi] * frac;
    outMax = samples.back();
}

void recordStorageComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

uint32_t packWorldOriginXZ4m(const glm::vec2& worldOriginXZ) noexcept {
    const long ox4 = std::clamp(std::lround(worldOriginXZ.x * 0.25f), -32767L, 32767L);
    const long oz4 = std::clamp(std::lround(worldOriginXZ.y * 0.25f), -32767L, 32767L);
    const uint32_t ux = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(ox4)));
    const uint32_t uz = static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(oz4)));
    return ux | (uz << 16u);
}

} // namespace

SpatialLightGridPipeline::SpatialLightGridPipeline(
    VkDevice device,
    VmaAllocator allocator,
    bool hasSubgroupSizeControl,
    VkPipelineCache pipelineCache)
    : m_device(device),
      m_allocator(allocator),
      m_hasSubgroupSizeControl(hasSubgroupSizeControl),
      m_pipelineCache(pipelineCache) {
    m_stagePipelines.fill(VK_NULL_HANDLE);
}

SpatialLightGridPipeline::~SpatialLightGridPipeline() {
    destroyResources();
}

void SpatialLightGridPipeline::destroyResources() {
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }
    for (VkPipeline& p : m_stagePipelines) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_device, p, nullptr);
            p = VK_NULL_HANDLE;
        }
    }
    if (m_pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
        m_pipelineLayout = VK_NULL_HANDLE;
    }
    if (m_descLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_device, m_descLayout, nullptr);
        m_descLayout = VK_NULL_HANDLE;
    }
    if (m_descPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
        m_descPool = VK_NULL_HANDLE;
    }
    m_descSets = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    m_boundLightsBuf = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    m_boundLightsSize = { 0ull, 0ull };
    m_slotHasTimestamps = { false, false };
    m_slotHasHeaderReadback = { false, false };
    m_visFeedbackNeedsClear = true;
    m_gridBuffers = {};
    m_cascadeBuffers = {};
    m_lightTreeBuffers = {};
    m_visFeedbackBuffer.reset();
    m_sortScratchBuffer.reset();
    m_headerReadback = {};
}

void SpatialLightGridPipeline::createPipeline(const std::vector<char>& compCode) {
    destroyResources();
    if (compCode.empty()) {
        throw std::runtime_error("SpatialLightGridPipeline: Empty compute SPIR-V code!");
    }

    const VkBufferUsageFlags storageUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                            VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    for (uint32_t s = 0u; s < 2u; ++s) {
        m_gridBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            GRID_BUFFER_BYTES,
            storageUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_cascadeBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            CASCADE_BUFFER_BYTES,
            storageUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_lightTreeBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            LIGHT_TREE_BUFFER_BYTES,
            storageUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_headerReadback[s] = std::make_unique<Buffer>(
            m_allocator,
            sizeof(SpatialLightGridHeader),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
        if (void* mapped = m_headerReadback[s]->map()) {
            std::memset(mapped, 0, sizeof(SpatialLightGridHeader));
            m_headerReadback[s]->flush(0, sizeof(SpatialLightGridHeader));
        }
    }

    // Single-instance double-banked visibility feedback buffer & transient GPU sort scratch buffer
    m_visFeedbackBuffer = std::make_unique<Buffer>(
        m_allocator,
        VIS_FEEDBACK_BUFFER_BYTES,
        storageUsage,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        128
    );
    m_visFeedbackNeedsClear = true;

    m_sortScratchBuffer = std::make_unique<Buffer>(
        m_allocator,
        SORT_SCRATCH_BUFFER_BYTES,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        128
    );

    // Descriptor set layout (0: Lights, 1: Header+Rank, 2: Cascades, 3: LightTree, 4: VisFeedback, 5: SortScratch)
    std::array<VkDescriptorSetLayoutBinding, 6> bindings = {
        VkDescriptorSetLayoutBinding{ 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 4u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 5u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    dslInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_descLayout) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create descriptor set layout!");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 12u };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 2u;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create descriptor pool!");
    }

    std::array<VkDescriptorSetLayout, 2> layouts{ m_descLayout, m_descLayout };
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 2u;
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, m_descSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to allocate descriptor sets!");
    }

    for (uint32_t s = 0u; s < 2u; ++s) {
        VkDescriptorBufferInfo gridInfo{ m_gridBuffers[s]->getBuffer(), 0, m_gridBuffers[s]->getSize() };
        VkDescriptorBufferInfo cascInfo{ m_cascadeBuffers[s]->getBuffer(), 0, m_cascadeBuffers[s]->getSize() };
        VkDescriptorBufferInfo treeInfo{ m_lightTreeBuffers[s]->getBuffer(), 0, m_lightTreeBuffers[s]->getSize() };
        VkDescriptorBufferInfo fbInfo{ m_visFeedbackBuffer->getBuffer(), 0, m_visFeedbackBuffer->getSize() };
        VkDescriptorBufferInfo scratchInfo{ m_sortScratchBuffer->getBuffer(), 0, m_sortScratchBuffer->getSize() };

        std::array<VkWriteDescriptorSet, 5> writes{};
        const std::array<const VkDescriptorBufferInfo*, 5> infos = {
            &gridInfo, &cascInfo, &treeInfo, &fbInfo, &scratchInfo
        };
        for (uint32_t b = 0u; b < 5u; ++b) {
            writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[b].dstSet = m_descSets[s];
            writes[b].dstBinding = b + 1u;
            writes[b].descriptorCount = 1u;
            writes[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[b].pBufferInfo = infos[b];
        }
        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0u;
    pcRange.size = sizeof(SpatialLightGridBuildPC);

    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &m_descLayout;
    plInfo.pushConstantRangeCount = 1u;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create pipeline layout!");
    }

    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = compCode.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(compCode.data());
    VkShaderModule shaderMod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &shaderMod) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create shader module!");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sgInfo{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    sgInfo.requiredSubgroupSize = 32u;

    std::array<uint32_t, NUM_BUILD_STAGES> stageConsts{};
    std::array<VkSpecializationMapEntry, NUM_BUILD_STAGES> specEntries{};
    std::array<VkSpecializationInfo, NUM_BUILD_STAGES> specInfos{};
    std::array<VkComputePipelineCreateInfo, NUM_BUILD_STAGES> pipeInfos{};

    for (uint32_t st = 0u; st < NUM_BUILD_STAGES; ++st) {
        stageConsts[st] = st;
        specEntries[st] = VkSpecializationMapEntry{ 0u, 0u, sizeof(uint32_t) };
        specInfos[st].mapEntryCount = 1u;
        specInfos[st].pMapEntries = &specEntries[st];
        specInfos[st].dataSize = sizeof(uint32_t);
        specInfos[st].pData = &stageConsts[st];

        VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
        stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stageInfo.module = shaderMod;
        stageInfo.pName = "main";
        stageInfo.pSpecializationInfo = &specInfos[st];
        if (m_hasSubgroupSizeControl) {
            stageInfo.pNext = &sgInfo;
        }

        pipeInfos[st].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeInfos[st].stage = stageInfo;
        pipeInfos[st].layout = m_pipelineLayout;
    }

    VkResult pipeRes = vkCreateComputePipelines(
        m_device,
        m_pipelineCache,
        NUM_BUILD_STAGES,
        pipeInfos.data(),
        nullptr,
        m_stagePipelines.data()
    );
    vkDestroyShaderModule(m_device, shaderMod, nullptr);
    if (pipeRes != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create specialized compute pipelines!");
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = 4u;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        m_queryPool = VK_NULL_HANDLE;
    }
}

void SpatialLightGridPipeline::recordBuild(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    Buffer* lightsBuffer,
    uint32_t numLights,
    const glm::vec3& cameraPos,
    float /*cellSize*/,
    bool /*enableCascades*/,
    float cascadeBaseCellSize,
    const glm::vec2& worldOriginXZ)
{
    if (cmd == VK_NULL_HANDLE || m_stagePipelines[0] == VK_NULL_HANDLE || !lightsBuffer) {
        return;
    }
    const uint32_t slot = frameSlot % 2u;
    Buffer* gridBuf = m_gridBuffers[slot].get();
    Buffer* cascBuf = m_cascadeBuffers[slot].get();
    Buffer* treeBuf = m_lightTreeBuffers[slot].get();
    if (!gridBuf || !cascBuf || !treeBuf || !m_visFeedbackBuffer || !m_sortScratchBuffer) {
        return;
    }

    if (m_boundLightsBuf[slot] != lightsBuffer->getBuffer() ||
        m_boundLightsSize[slot] != lightsBuffer->getSize()) {
        VkDescriptorBufferInfo lightInfo{ lightsBuffer->getBuffer(), 0, lightsBuffer->getSize() };
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_descSets[slot];
        write.dstBinding = 0u;
        write.descriptorCount = 1u;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &lightInfo;
        vkUpdateDescriptorSets(m_device, 1u, &write, 0u, nullptr);
        m_boundLightsBuf[slot] = lightsBuffer->getBuffer();
        m_boundLightsSize[slot] = lightsBuffer->getSize();
    }

    const uint32_t qBase = slot * 2u;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, m_queryPool, qBase);
        m_slotHasTimestamps[slot] = true;
    }

    // Minimal zero-fills: 128B header + 16B scratch counters (instead of 2.2 MB flat grid clear!)
    vkCmdFillBuffer(cmd, gridBuf->getBuffer(), 0ull, sizeof(SpatialLightGridHeader), 0u);
    vkCmdFillBuffer(cmd, m_sortScratchBuffer->getBuffer(), 0ull, 16ull, 0u);
    if (m_visFeedbackNeedsClear) {
        vkCmdFillBuffer(cmd, m_visFeedbackBuffer->getBuffer(), 0ull, VIS_FEEDBACK_BUFFER_BYTES, 0u);
        m_visFeedbackNeedsClear = false;
    }

    {
        VkMemoryBarrier2 preBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        preBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        preBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        preBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        preBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        preDep.memoryBarrierCount = 1u;
        preDep.pMemoryBarriers = &preBarrier;
        vkCmdPipelineBarrier2(cmd, &preDep);
    }

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u, 1u, &m_descSets[slot], 0u, nullptr);

    const float safeBaseCellSize = (cascadeBaseCellSize > 0.05f) ? cascadeBaseCellSize : SLG_CASCADE_BASE_CELL_SIZE;
    const uint32_t clampedLights = std::min(numLights, SLG_MAX_HIERARCHY_LIGHTS);
    const uint32_t numSortWGs = std::clamp(( std::max(1u, clampedLights) + 255u) / 256u, 1u, 256u);
    const uint32_t treeDepth = slgComputeTreeDepthCpu(std::max(1u, clampedLights));
    const uint32_t numLeafSlots = 1u << (2u * treeDepth);
    const uint32_t leafInitWGs = std::max(1u, (numLeafSlots + 255u) / 256u);

    SpatialLightGridBuildPC pc{};
    pc.gridOriginAndCellSize = glm::vec4(cameraPos, safeBaseCellSize);
    pc.numLights = clampedLights;
    pc.pad0 = 0u;
    pc.pad1 = (treeDepth & 0xFFFFu) | (numSortWGs << 16u);
    pc.pad2 = packWorldOriginXZ4m(worldOriginXZ);

    // Stage 0: Extract directional lights & Log-Morton 30-bit keys
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[0]);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, numSortWGs, 1u, 1u);
    recordStorageComputeBarrier(cmd);

    // Stages 1..3: 3-pass 10-bit stable Wave32 GPU Radix Sort (A->B, B->A, A->B => sorted result in sortBufB)
    if (clampedLights > 0u) {
        for (uint32_t pass = 0u; pass < 3u; ++pass) {
            const uint32_t shift = pass * 10u;
            const uint32_t srcIsB = (pass == 1u) ? 1u : 0u;
            pc.pad0 = shift | (srcIsB << 8u);
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[1]);
            vkCmdDispatch(cmd, numSortWGs, 1u, 1u);
            recordStorageComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[2]);
            vkCmdDispatch(cmd, 1u, 1u, 1u);
            recordStorageComputeBarrier(cmd);

            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[3]);
            vkCmdDispatch(cmd, numSortWGs, 1u, 1u);
            recordStorageComputeBarrier(cmd);
        }
    }

    // Stage 4: Initialize sorted LightTree leaves, lightRank[], and SpatialLightGridHeader
    pc.pad0 = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[4]);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, leafInitWGs, 1u, 1u);
    recordStorageComputeBarrier(cmd);

    // Stage 5: Bottom-up 4-ary LightTree pull-up
    if (treeDepth > 0u) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[5]);
        for (int d = static_cast<int>(treeDepth) - 1; d >= 5; --d) {
            pc.pad0 = static_cast<uint32_t>(d);
            vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
            const uint32_t lvlNodes = 1u << (2u * static_cast<uint32_t>(d));
            vkCmdDispatch(cmd, (lvlNodes + 255u) / 256u, 1u, 1u);
            recordStorageComputeBarrier(cmd);
        }
        pc.pad0 = 0u;
        vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, 1u, 1u);
        recordStorageComputeBarrier(cmd);
    }

    // Stage 6: 14-level (1m -> ±32.8km) top-down greedy Lightcut Cluster-Cut + visFeedback snapshot/decay
    pc.pad0 = 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_stagePipelines[6]);
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, SLG_CASCADE_TOTAL_CELLS / 256u, 1u, 1u);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
    }

    {
        VkMemoryBarrier2 postBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        postBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        postBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo postDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        postDep.memoryBarrierCount = 1u;
        postDep.pMemoryBarriers = &postBarrier;
        vkCmdPipelineBarrier2(cmd, &postDep);
    }

    if (m_headerReadback[slot]) {
        VkBufferCopy hdrCopy{ 0ull, 0ull, sizeof(SpatialLightGridHeader) };
        vkCmdCopyBuffer(cmd, gridBuf->getBuffer(), m_headerReadback[slot]->getBuffer(), 1u, &hdrCopy);
        m_slotHasHeaderReadback[slot] = true;
    }
}

void SpatialLightGridPipeline::collectTimestampsForSlot(uint32_t frameSlot, bool recordSample) {
    const uint32_t slot = frameSlot % 2u;
    if (m_slotHasHeaderReadback[slot] && m_headerReadback[slot]) {
        m_slotHasHeaderReadback[slot] = false;
        m_headerReadback[slot]->invalidate(0ull, sizeof(SpatialLightGridHeader));
        if (const void* mapped = m_headerReadback[slot]->map()) {
            std::memcpy(&m_lastHeader, mapped, sizeof(SpatialLightGridHeader));
        }
    }

    if (!m_slotHasTimestamps[slot] || m_queryPool == VK_NULL_HANDLE) {
        return;
    }
    m_slotHasTimestamps[slot] = false;

    uint64_t timestamps[2] = { 0ull, 0ull };
    VkResult res = vkGetQueryPoolResults(
        m_device, m_queryPool, slot * 2u, 2u,
        sizeof(timestamps), timestamps, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );
    if (res == VK_SUCCESS && timestamps[1] >= timestamps[0]) {
        const double ms = static_cast<double>(timestamps[1] - timestamps[0]) *
                          static_cast<double>(m_timestampPeriodNs) * 1e-6;
        if (recordSample) {
            m_updateCount++;
            m_buildSamplesMs.push_back(ms);
        }
    }
}

void SpatialLightGridPipeline::resetTimingStats() {
    m_updateCount = 0u;
    m_buildSamplesMs.clear();
}

SpatialLightGridMetrics SpatialLightGridPipeline::getTimingMetrics() const {
    SpatialLightGridMetrics out{};
    out.updates = m_updateCount;
    out.activeLights = m_lastHeader.statsAndParams.x;
    out.sortedLocalLights = m_lastHeader.gridDimsAndGlobalCount.z;
    out.overflowCount = m_lastHeader.statsAndParams.y;
    out.totalBinnedEntries = m_lastHeader.statsAndParams.z;
    out.clusterEntries = m_lastHeader.pad[2];
    out.maxCellOccupancy = m_lastHeader.statsAndParams.w;
    out.globalLights = std::min<uint32_t>(m_lastHeader.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);
    computePercentileStats(m_buildSamplesMs, out.buildMeanMs, out.buildP95Ms, out.buildMaxMs);
    return out;
}

} // namespace pathways
