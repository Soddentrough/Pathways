#include "rt/WindSimulationPipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pathways {

WindSimulationPipeline::WindSimulationPipeline(
    VkDevice device,
    VmaAllocator allocator,
    bool hasSubgroupSizeControl,
    VkPipelineCache pipelineCache)
    : m_device(device),
      m_allocator(allocator),
      m_hasSubgroupSizeControl(hasSubgroupSizeControl),
      m_pipelineCache(pipelineCache) {
}

WindSimulationPipeline::~WindSimulationPipeline() {
    destroyResources();
}

void WindSimulationPipeline::destroyResources() {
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
    m_descSets = {};
    m_gridBuffers = {};
    m_paramsUbos = {};
    m_allocated = false;
    m_slotHasTimestamps = { false, false };
}

void WindSimulationPipeline::createPipeline(const std::vector<char>& compCode) {
    if (compCode.empty()) {
        throw std::runtime_error("WindSimulationPipeline: empty SPIR-V shader code");
    }

    const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
        { 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    }};

    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    dslInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_descLayout) != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to create descriptor set layout");
    }

    const std::array<VkDescriptorPoolSize, 2> poolSizes = {{
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8u },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4u }
    }};
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 4u;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to create descriptor pool");
    }

    const std::array<VkDescriptorSetLayout, 4> layouts = {
        m_descLayout, m_descLayout, m_descLayout, m_descLayout
    };
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 4u;
    allocInfo.pSetLayouts = layouts.data();
    std::array<VkDescriptorSet, 4> flatSets{};
    if (vkAllocateDescriptorSets(m_device, &allocInfo, flatSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to allocate descriptor sets");
    }
    m_descSets[0][0] = flatSets[0];
    m_descSets[0][1] = flatSets[1];
    m_descSets[1][0] = flatSets[2];
    m_descSets[1][1] = flatSets[3];

    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &m_descLayout;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to create pipeline layout");
    }

    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = compCode.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(compCode.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to create shader module");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subSizeInfo{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    subSizeInfo.requiredSubgroupSize = 32u;

    VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = mod;
    stageInfo.pName = "main";
    if (m_hasSubgroupSizeControl) {
        stageInfo.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stageInfo.pNext = &subSizeInfo;
    }

    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = m_pipelineLayout;
    const VkResult res = vkCreateComputePipelines(m_device, m_pipelineCache, 1u, &pipeInfo, nullptr, &m_pipeline);
    vkDestroyShaderModule(m_device, mod, nullptr);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("WindSimulationPipeline: failed to create compute pipeline");
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = 4u; // 2 per frameSlot
    vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool);
}

void WindSimulationPipeline::ensureAllocated() {
    if (m_allocated) {
        return;
    }
    const VkBufferUsageFlags gridUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    for (uint32_t i = 0u; i < 2u; ++i) {
        m_gridBuffers[i] = std::make_unique<Buffer>(
            m_allocator, GRID_BUFFER_BYTES, gridUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
        m_paramsUbos[i] = std::make_unique<Buffer>(
            m_allocator, sizeof(WindParamsUBO),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    }

    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        VkDescriptorBufferInfo uboInfo{ m_paramsUbos[slot]->getBuffer(), 0ull, sizeof(WindParamsUBO) };
        for (uint32_t writeIdx = 0u; writeIdx < 2u; ++writeIdx) {
            const uint32_t readIdx = 1u - writeIdx;
            VkDescriptorBufferInfo prevInfo{ m_gridBuffers[readIdx]->getBuffer(), 0ull, GRID_BUFFER_BYTES };
            VkDescriptorBufferInfo currInfo{ m_gridBuffers[writeIdx]->getBuffer(), 0ull, GRID_BUFFER_BYTES };
            const std::array<VkWriteDescriptorSet, 3> writes = {{
                { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSets[slot][writeIdx], 0u, 0u, 1u,
                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &prevInfo, nullptr },
                { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSets[slot][writeIdx], 1u, 0u, 1u,
                  VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &currInfo, nullptr },
                { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_descSets[slot][writeIdx], 2u, 0u, 1u,
                  VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &uboInfo, nullptr }
            }};
            vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
        }
    }

    m_allocated = true;
}

VkDeviceSize WindSimulationPipeline::getAllocatedVramBytes() const noexcept {
    if (!m_allocated) {
        return 0ull;
    }
    VkDeviceSize total = 0ull;
    for (uint32_t i = 0u; i < 2u; ++i) {
        if (m_gridBuffers[i]) total += m_gridBuffers[i]->getSize();
        if (m_paramsUbos[i]) total += m_paramsUbos[i]->getSize();
    }
    return total;
}

void WindSimulationPipeline::recordStep(VkCommandBuffer cmd, uint32_t frameSlot, const WindStepParams& params) {
    if (m_pipeline == VK_NULL_HANDLE || cmd == VK_NULL_HANDLE) {
        return;
    }

    const bool firstAlloc = !m_allocated;
    ensureAllocated();

    const uint32_t slot = frameSlot % 2u;
    const uint32_t writeIdx = (m_stepIndex == 0u) ? 0u : (1u - m_currentGridIdx);
    const float cellSize = std::max(0.25f, params.cellSize);
    const float halfSpan = 0.5f * static_cast<float>(WIND_GRID_DIM) * cellSize;
    const glm::vec2 snappedOrigin(
        std::floor(params.cameraPos.x / cellSize) * cellSize - halfSpan,
        std::floor(params.cameraPos.z / cellSize) * cellSize - halfSpan
    );

    const bool doReset = firstAlloc || params.forceReset || (m_stepIndex == 0u);
    const glm::vec2 prevOrigin = doReset ? snappedOrigin : m_prevOriginXZ;

    WindParamsUBO ubo{};
    ubo.header.originCellSize = glm::vec4(snappedOrigin.x, snappedOrigin.y, prevOrigin.x, prevOrigin.y);
    ubo.header.cellAndAmbient = glm::vec4(cellSize, params.ambientWindXZ.x, params.ambientWindXZ.y, params.gustAmplitude);
    ubo.header.simParams = glm::vec4(params.simTimeSec, params.dtSec, params.damping, params.maxSpeed);
    ubo.header.gustParams = glm::vec4(params.gustFrequency, params.gustWavelength, params.peakDecayRate, 0.0f);
    const uint32_t emCount = std::min<uint32_t>(static_cast<uint32_t>(params.emitters.size()), WIND_MAX_EMITTERS);
    ubo.header.gridMeta = glm::uvec4(WIND_GRID_DIM, emCount, m_stepIndex, doReset ? 1u : 0u);
    for (uint32_t i = 0u; i < emCount; ++i) {
        ubo.emitters[i] = params.emitters[i];
    }

    std::memcpy(m_paramsUbos[slot]->map(), &ubo, sizeof(WindParamsUBO));
    m_paramsUbos[slot]->flush(0ull, sizeof(WindParamsUBO));
    m_lastHeader = ubo.header;

    if (m_queryPool != VK_NULL_HANDLE) {
        const uint32_t qBase = slot * 2u;
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout,
                            0u, 1u, &m_descSets[slot][writeIdx], 0u, nullptr);
    const uint32_t groupsX = (WIND_GRID_DIM + 31u) / 32u;
    const uint32_t groupsY = (WIND_GRID_DIM + 1u) / 2u;
    vkCmdDispatch(cmd, groupsX, groupsY, 1u);

    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    if (m_queryPool != VK_NULL_HANDLE) {
        const uint32_t qBase = slot * 2u;
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
        m_slotHasTimestamps[slot] = true;
    }

    m_currentGridIdx = writeIdx;
    m_prevOriginXZ = snappedOrigin;
    m_stepIndex++;
}

void WindSimulationPipeline::collectTimestampsForSlot(uint32_t frameSlot, bool recordSample) {
    const uint32_t slot = frameSlot % 2u;
    if (m_queryPool == VK_NULL_HANDLE || !m_slotHasTimestamps[slot]) {
        return;
    }
    uint64_t ts[2]{};
    const VkResult res = vkGetQueryPoolResults(
        m_device, m_queryPool, slot * 2u, 2u, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    m_slotHasTimestamps[slot] = false;
    if (res == VK_SUCCESS && recordSample && ts[1] >= ts[0]) {
        const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriodNs) * 1e-6;
        m_samplesMs.push_back(ms);
    }
}

void WindSimulationPipeline::resetTimingStats() {
    m_samplesMs.clear();
}

WindTimingMetrics WindSimulationPipeline::getTimingMetrics() const {
    WindTimingMetrics m{};
    m.updates = static_cast<uint32_t>(m_samplesMs.size());
    if (m_samplesMs.empty()) {
        return m;
    }
    double sum = 0.0;
    double mx = 0.0;
    for (double v : m_samplesMs) {
        sum += v;
        mx = std::max(mx, v);
    }
    m.meanMs = sum / static_cast<double>(m_samplesMs.size());
    m.maxMs = mx;
    return m;
}

} // namespace pathways
