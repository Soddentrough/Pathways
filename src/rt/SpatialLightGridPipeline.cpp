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
}

SpatialLightGridPipeline::~SpatialLightGridPipeline() {
    destroyResources();
}

void SpatialLightGridPipeline::destroyResources() {
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }
    if (m_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_device, m_pipeline, nullptr);
        m_pipeline = VK_NULL_HANDLE;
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
    m_visFeedbackNeedsClear = { true, true };
    m_gridBuffers = {};
    m_cascadeBuffers = {};
    m_visFeedbackBuffers = {};
    m_headerReadback = {};
}

void SpatialLightGridPipeline::createPipeline(const std::vector<char>& compCode) {
    destroyResources();
    if (compCode.empty()) {
        throw std::runtime_error("SpatialLightGridPipeline: Empty compute SPIR-V code!");
    }

    // 1. Allocate double-buffered GPU grids (~2.0 MB each) + 128B host header readback
    const VkBufferUsageFlags gridUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    for (uint32_t s = 0u; s < 2u; ++s) {
        m_gridBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            GRID_BUFFER_BYTES,
            gridUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_cascadeBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            CASCADE_BUFFER_BYTES,
            gridUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_visFeedbackBuffers[s] = std::make_unique<Buffer>(
            m_allocator,
            VIS_FEEDBACK_BUFFER_BYTES,
            gridUsage,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            128
        );
        m_visFeedbackNeedsClear[s] = true;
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

    // 2. Descriptor set layout & pool (binding 0: LightsBuffer, binding 1: SpatialLightGridBuffer, binding 2: SpatialLightCascadeBuffer)
    std::array<VkDescriptorSetLayoutBinding, 3> bindings = {
        VkDescriptorSetLayoutBinding{ 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        VkDescriptorSetLayoutBinding{ 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    dslInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_descLayout) != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create descriptor set layout!");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6u };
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

    // Pre-bind output grid buffer slot 1 and cascade buffer slot 2 per frame slot
    for (uint32_t s = 0u; s < 2u; ++s) {
        VkDescriptorBufferInfo gridInfo{ m_gridBuffers[s]->getBuffer(), 0, m_gridBuffers[s]->getSize() };
        VkDescriptorBufferInfo cascInfo{ m_cascadeBuffers[s]->getBuffer(), 0, m_cascadeBuffers[s]->getSize() };
        std::array<VkWriteDescriptorSet, 2> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = m_descSets[s];
        writes[0].dstBinding = 1u;
        writes[0].descriptorCount = 1u;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &gridInfo;
        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = m_descSets[s];
        writes[1].dstBinding = 2u;
        writes[1].descriptorCount = 1u;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &cascInfo;
        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
    }

    // 3. Pipeline layout & compute pipeline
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

    VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = shaderMod;
    stageInfo.pName = "main";
    if (m_hasSubgroupSizeControl) {
        stageInfo.pNext = &sgInfo;
    }

    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = m_pipelineLayout;
    VkResult pipeRes = vkCreateComputePipelines(m_device, m_pipelineCache, 1u, &pipeInfo, nullptr, &m_pipeline);
    vkDestroyShaderModule(m_device, shaderMod, nullptr);
    if (pipeRes != VK_SUCCESS) {
        throw std::runtime_error("SpatialLightGridPipeline: Failed to create compute pipeline!");
    }

    // 4. Timestamp query pool (2 timestamps per frame slot)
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
    float cellSize,
    bool enableCascades,
    float cascadeBaseCellSize)
{
    if (cmd == VK_NULL_HANDLE || m_pipeline == VK_NULL_HANDLE || !lightsBuffer) {
        return;
    }
    const uint32_t slot = frameSlot % 2u;
    Buffer* gridBuf = m_gridBuffers[slot].get();
    Buffer* cascBuf = m_cascadeBuffers[slot].get();
    Buffer* fbBuf = m_visFeedbackBuffers[slot].get();
    if (!gridBuf || !cascBuf) {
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

    const float safeCellSize = (cellSize > 0.1f) ? cellSize : SLG_DEFAULT_CELL_SIZE;
    const glm::vec3 snappedCell = glm::floor(cameraPos / safeCellSize);
    const glm::vec3 halfGrid(
        static_cast<float>(SLG_GRID_DIM_X / 2u),
        static_cast<float>(SLG_GRID_DIM_Y / 2u),
        static_cast<float>(SLG_GRID_DIM_Z / 2u)
    );
    const glm::vec3 gridOrigin = (snappedCell - halfGrid) * safeCellSize;

    const uint32_t qBase = slot * 2u;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, m_queryPool, qBase);
        m_slotHasTimestamps[slot] = true;
    }

    // Zero-fill entire grid buffer (header + 16384 cell counts & slots) + cascade buffer
    vkCmdFillBuffer(cmd, gridBuf->getBuffer(), 0ull, GRID_BUFFER_BYTES, 0u);
    if (enableCascades) {
        vkCmdFillBuffer(cmd, cascBuf->getBuffer(), 0ull, CASCADE_BUFFER_BYTES, 0u);
    }
    if (fbBuf && m_visFeedbackNeedsClear[slot]) {
        vkCmdFillBuffer(cmd, fbBuf->getBuffer(), 0ull, VIS_FEEDBACK_BUFFER_BYTES, 0u);
        m_visFeedbackNeedsClear[slot] = false;
    }

    std::array<VkBufferMemoryBarrier2, 2> clearBarriers{};
    clearBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    clearBarriers[0].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    clearBarriers[0].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    clearBarriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    clearBarriers[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    clearBarriers[0].buffer = gridBuf->getBuffer();
    clearBarriers[0].offset = 0ull;
    clearBarriers[0].size = GRID_BUFFER_BYTES;

    clearBarriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    clearBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    clearBarriers[1].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    clearBarriers[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    clearBarriers[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    clearBarriers[1].buffer = cascBuf->getBuffer();
    clearBarriers[1].offset = 0ull;
    clearBarriers[1].size = CASCADE_BUFFER_BYTES;

    VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preDep.bufferMemoryBarrierCount = enableCascades ? 2u : 1u;
    preDep.pBufferMemoryBarriers = clearBarriers.data();
    vkCmdPipelineBarrier2(cmd, &preDep);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u, 1u, &m_descSets[slot], 0u, nullptr);

    const float safeCascadeSize = (cascadeBaseCellSize > 0.1f) ? cascadeBaseCellSize : SLG_CASCADE_BASE_CELL_SIZE;
    uint32_t cascadeSizeBits = 0u;
    std::memcpy(&cascadeSizeBits, &safeCascadeSize, sizeof(uint32_t));

    SpatialLightGridBuildPC pc{};
    pc.gridOriginAndCellSize = glm::vec4(gridOrigin, safeCellSize);
    pc.numLights = numLights;
    pc.pad0 = enableCascades ? 1u : 0u;
    pc.pad1 = cascadeSizeBits;
    pc.pad2 = 0u;
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);

    const uint32_t groupsX = std::max(1u, (numLights + 63u) / 64u);
    vkCmdDispatch(cmd, groupsX, 1u, 1u);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
    }

    std::array<VkBufferMemoryBarrier2, 2> postBarriers{};
    postBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    postBarriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarriers[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    postBarriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    postBarriers[0].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    postBarriers[0].buffer = gridBuf->getBuffer();
    postBarriers[0].offset = 0ull;
    postBarriers[0].size = GRID_BUFFER_BYTES;

    postBarriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    postBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarriers[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    postBarriers[1].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    postBarriers[1].dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
    postBarriers[1].buffer = cascBuf->getBuffer();
    postBarriers[1].offset = 0ull;
    postBarriers[1].size = CASCADE_BUFFER_BYTES;

    VkDependencyInfo postDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    postDep.bufferMemoryBarrierCount = enableCascades ? 2u : 1u;
    postDep.pBufferMemoryBarriers = postBarriers.data();
    vkCmdPipelineBarrier2(cmd, &postDep);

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
    out.overflowCount = m_lastHeader.statsAndParams.y;
    out.totalBinnedEntries = m_lastHeader.statsAndParams.z;
    out.maxCellOccupancy = m_lastHeader.statsAndParams.w;
    out.globalLights = std::min<uint32_t>(m_lastHeader.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);
    computePercentileStats(m_buildSamplesMs, out.buildMeanMs, out.buildP95Ms, out.buildMaxMs);
    return out;
}

} // namespace pathways
