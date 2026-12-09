#include "rt/GpuDeformBlasPipeline.hpp"

#include <algorithm>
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

VkDeviceSize alignUp256(VkDeviceSize val) noexcept {
    return (val + 255ull) & ~VkDeviceSize(255ull);
}

} // namespace

GpuDeformBlasPipeline::GpuDeformBlasPipeline(
    VkDevice device,
    VmaAllocator allocator,
    VkPipelineCache pipelineCache)
    : m_device(device),
      m_allocator(allocator),
      m_pipelineCache(pipelineCache) {
}

GpuDeformBlasPipeline::~GpuDeformBlasPipeline() {
    clear();
    destroyPipelines();
}

void GpuDeformBlasPipeline::destroyPipelines() {
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }
    if (m_vertexPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_device, m_vertexPipeline, nullptr);
        m_vertexPipeline = VK_NULL_HANDLE;
    }
    if (m_normalPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_device, m_normalPipeline, nullptr);
        m_normalPipeline = VK_NULL_HANDLE;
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
    m_descSet = VK_NULL_HANDLE;
    m_slotHasTimestamps = { false, false };
}

void GpuDeformBlasPipeline::clear() {
    m_stagedRestPositions.clear();
    m_jobs.clear();
    m_batchEntries.clear();
    m_restPositionsBuffer.reset();
    m_jobsBuffer.reset();
    m_sharedScratchBuffer.reset();
    m_totalVertices = 0u;
    m_totalTriangles = 0u;
    m_finalized = false;
    m_slotHasTimestamps = { false, false };
    resetTimingStats();
}

VkPipeline GpuDeformBlasPipeline::createComputePipeline(const std::vector<char>& code) {
    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = code.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shaderMod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &shaderMod) != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to create shader module!");
    }

    VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = shaderMod;
    stageInfo.pName = "main";

    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = m_pipelineLayout;

    VkPipeline pipeline = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines(m_device, m_pipelineCache, 1u, &pipeInfo, nullptr, &pipeline);
    vkDestroyShaderModule(m_device, shaderMod, nullptr);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to create compute pipeline!");
    }
    return pipeline;
}

void GpuDeformBlasPipeline::createPipelines(const std::vector<char>& vertexSpv, const std::vector<char>& normalSpv) {
    destroyPipelines();
    if (vertexSpv.empty() || normalSpv.empty()) {
        throw std::runtime_error("GpuDeformBlasPipeline: Empty compute SPIR-V code!");
    }

    VkDescriptorSetLayoutBinding binding{
        0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr
    };
    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = 1u;
    dslInfo.pBindings = &binding;
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_descLayout) != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to create descriptor set layout!");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to create descriptor pool!");
    }

    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 1u;
    allocInfo.pSetLayouts = &m_descLayout;
    if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_descSet) != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to allocate descriptor set!");
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0u;
    pcRange.size = sizeof(DeformMeshPushConstants);

    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1u;
    plInfo.pSetLayouts = &m_descLayout;
    plInfo.pushConstantRangeCount = 1u;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("GpuDeformBlasPipeline: Failed to create pipeline layout!");
    }

    m_vertexPipeline = createComputePipeline(vertexSpv);
    m_normalPipeline = createComputePipeline(normalSpv);

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = 6u; // 3 timestamps x 2 frames in flight
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        m_queryPool = VK_NULL_HANDLE;
    }
}

bool GpuDeformBlasPipeline::registerMesh(
    DynamicSceneRegistry& registry,
    MeshHandle mesh,
    const std::vector<glm::vec4>& restPositions,
    uint32_t deformMode,
    float phaseOffset,
    float amplitude,
    float frequency)
{
    const uint32_t vCount = registry.getMeshVertexCount(mesh);
    const uint32_t tCount = registry.getMeshTriangleCount(mesh);
    const VkDeviceAddress vAddr = registry.getMeshVertexBufferAddress(mesh);
    const VkDeviceAddress iAddr = registry.getMeshIndexBufferAddress(mesh);
    const VkDeviceAddress sAddr = registry.getMeshShadeTriangleAddress(mesh);
    AccelerationStructure* blas = registry.getMeshBlas(mesh);

    if (!blas || vCount == 0u || tCount == 0u || restPositions.size() != vCount ||
        vAddr == 0ull || iAddr == 0ull || sAddr == 0ull) {
        return false;
    }

    DeformMeshJobGPU job{};
    job.restPosAddr = 0ull; // Populated inside finalizeBatch()
    job.deformPosAddr = vAddr;
    job.indexAddr = iAddr;
    job.shadeTriAddr = sAddr;
    job.vertexOffset = m_totalVertices;
    job.vertexCount = vCount;
    job.triOffset = m_totalTriangles;
    job.triCount = tCount;
    job.deformMode = deformMode;
    job.phaseOffset = phaseOffset;
    job.amplitude = amplitude;
    job.frequency = frequency;
    m_jobs.push_back(job);

    m_stagedRestPositions.insert(m_stagedRestPositions.end(), restPositions.begin(), restPositions.end());

    AccelerationStructureManager::BlasBatchUpdateEntry entry{};
    entry.geometry.vertexBufferAddress = vAddr;
    entry.geometry.indexBufferAddress = iAddr;
    entry.geometry.vertexCount = vCount;
    entry.geometry.triangleCount = tCount;
    entry.geometry.vertexStride = sizeof(glm::vec4);
    entry.geometry.indexType = VK_INDEX_TYPE_UINT32;
    entry.geometry.isOpaque = registry.isMeshOpaque(mesh);
    entry.blas = blas;
    entry.updateMode = true;
    m_batchEntries.push_back(entry);

    m_totalVertices += vCount;
    m_totalTriangles += tCount;
    m_finalized = false;
    return true;
}

bool GpuDeformBlasPipeline::registerMesh(DynamicSceneRegistry& registry, const DeformMeshRegistration& reg) {
    return registerMesh(registry, reg.mesh, reg.restPositions,
                        reg.deformMode, reg.phaseOffset, reg.amplitude, reg.frequency);
}

void GpuDeformBlasPipeline::finalizeBatch(TransferManager* transfer, AccelerationStructureManager* asManager) {
    if (m_jobs.empty() || !transfer || !asManager) {
        m_finalized = false;
        return;
    }

    const VkDeviceSize restBytes = static_cast<VkDeviceSize>(m_stagedRestPositions.size()) * sizeof(glm::vec4);
    m_restPositionsBuffer = std::make_unique<Buffer>(
        m_allocator,
        restBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        16
    );
    const VkDeviceAddress restBaseAddr = m_restPositionsBuffer->getDeviceAddress(m_device);
    for (DeformMeshJobGPU& job : m_jobs) {
        job.restPosAddr = restBaseAddr + static_cast<VkDeviceSize>(job.vertexOffset) * sizeof(glm::vec4);
    }

    const VkDeviceSize jobsBytes = static_cast<VkDeviceSize>(m_jobs.size()) * sizeof(DeformMeshJobGPU);
    m_jobsBuffer = std::make_unique<Buffer>(
        m_allocator,
        jobsBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        16
    );

    transfer->beginBatch();
    transfer->uploadBuffer(
        *m_restPositionsBuffer, m_stagedRestPositions.data(), restBytes, 0ull,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    transfer->uploadBuffer(
        *m_jobsBuffer, m_jobs.data(), jobsBytes, 0ull,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );
    const uint64_t ticket = transfer->submitBatch();
    transfer->wait(ticket);
    std::vector<glm::vec4>().swap(m_stagedRestPositions);

    if (m_descSet != VK_NULL_HANDLE) {
        VkDescriptorBufferInfo jobsInfo{ m_jobsBuffer->getBuffer(), 0ull, m_jobsBuffer->getSize() };
        VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        write.dstSet = m_descSet;
        write.dstBinding = 0u;
        write.descriptorCount = 1u;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = &jobsInfo;
        vkUpdateDescriptorSets(m_device, 1u, &write, 0u, nullptr);
    }

    // Sum per-BLAS 256B-aligned scratch sizes for non-overlapping parallel batch update/rebuild
    VkDeviceSize totalScratchBytes = 256ull;
    for (const auto& entry : m_batchEntries) {
        const auto sz = asManager->getBLASBuildSizes({ entry.geometry }, BLASBuildPolicy::DynamicUpdatable);
        totalScratchBytes += alignUp256(std::max<VkDeviceSize>(256ull, std::max(sz.buildScratchSize, sz.updateScratchSize)));
    }
    m_sharedScratchBuffer = std::make_unique<Buffer>(
        m_allocator,
        totalScratchBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        256
    );

    m_finalized = true;
}

void GpuDeformBlasPipeline::recordDeformAndRefit(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    AccelerationStructureManager* asManager,
    float simTimeSec,
    bool forceFullRebuild)
{
    if (!cmd || !asManager || !m_finalized || m_jobs.empty() ||
        m_vertexPipeline == VK_NULL_HANDLE || m_normalPipeline == VK_NULL_HANDLE ||
        !m_sharedScratchBuffer) {
        return;
    }

    const uint32_t slot = frameSlot % 2u;

    // Execution barrier ensuring prior frames reading deformed vertices/triangles/BLAS finish before overwrite
    VkMemoryBarrier2 preBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    preBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                              VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    preBarrier.srcAccessMask = VK_ACCESS_2_NONE;
    preBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    preBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preDep.memoryBarrierCount = 1u;
    preDep.pMemoryBarriers = &preBarrier;
    vkCmdPipelineBarrier2(cmd, &preDep);

    const uint32_t qBase = slot * 3u;
    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, 3u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 0u);
        m_slotHasTimestamps[slot] = true;
    }

    const uint32_t jobCount = static_cast<uint32_t>(m_jobs.size());

    // Pass 0: Deform vertex positions
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_vertexPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u, 1u, &m_descSet, 0u, nullptr);
    DeformMeshPushConstants pcVert{ jobCount, m_totalVertices, simTimeSec, 0u };
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pcVert), &pcVert);
    vkCmdDispatch(cmd, std::max(1u, (m_totalVertices + 63u) / 64u), 1u, 1u);

    VkMemoryBarrier2 vertToNormalBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    vertToNormalBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    vertToNormalBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    vertToNormalBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    vertToNormalBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo vtnDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    vtnDep.memoryBarrierCount = 1u;
    vtnDep.pMemoryBarriers = &vertToNormalBarrier;
    vkCmdPipelineBarrier2(cmd, &vtnDep);

    // Pass 1: Recompute octahedral face normals directly in TriangleShadeGPU
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_normalPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u, 1u, &m_descSet, 0u, nullptr);
    DeformMeshPushConstants pcNorm{ jobCount, m_totalTriangles, simTimeSec, 0u };
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pcNorm), &pcNorm);
    vkCmdDispatch(cmd, std::max(1u, (m_totalTriangles + 63u) / 64u), 1u, 1u);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
    }

    const bool doRebuild = forceFullRebuild ||
                           (m_rebuildCadence > 0u && ((m_dispatchCount + 1u) % m_rebuildCadence) == 0u);
    m_dispatchCount++;
    if (doRebuild) {
        m_rebuildCount++;
    } else {
        m_refitCount++;
    }
    for (auto& entry : m_batchEntries) {
        entry.updateMode = !doRebuild;
    }

    asManager->recordUpdateBLASBatch(cmd, m_batchEntries, m_sharedScratchBuffer.get());

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, m_queryPool, qBase + 2u);
    }
}

void GpuDeformBlasPipeline::collectTimestampsForSlot(uint32_t frameSlot, bool recordSample) {
    const uint32_t slot = frameSlot % 2u;
    if (!m_slotHasTimestamps[slot] || m_queryPool == VK_NULL_HANDLE) {
        return;
    }
    m_slotHasTimestamps[slot] = false;

    uint64_t timestamps[3] = { 0ull, 0ull, 0ull };
    VkResult res = vkGetQueryPoolResults(
        m_device, m_queryPool, slot * 3u, 3u,
        sizeof(timestamps), timestamps, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT
    );
    if (res == VK_SUCCESS && timestamps[2] >= timestamps[0] && timestamps[1] >= timestamps[0]) {
        const double scaleMs = static_cast<double>(m_timestampPeriodNs) * 1e-6;
        const double deformMs = static_cast<double>(timestamps[1] - timestamps[0]) * scaleMs;
        const double refitMs = static_cast<double>(timestamps[2] - timestamps[1]) * scaleMs;
        const double totalMs = static_cast<double>(timestamps[2] - timestamps[0]) * scaleMs;
        if (recordSample && totalMs < 10000.0) {
            m_updateCount++;
            m_deformSamplesMs.push_back(deformMs);
            m_refitSamplesMs.push_back(refitMs);
            m_totalSamplesMs.push_back(totalMs);
        }
    }
}

void GpuDeformBlasPipeline::resetTimingStats() {
    m_dispatchCount = 0u;
    m_refitCount = 0u;
    m_rebuildCount = 0u;
    m_updateCount = 0u;
    m_deformSamplesMs.clear();
    m_refitSamplesMs.clear();
    m_totalSamplesMs.clear();
}

DeformBlasTimingMetrics GpuDeformBlasPipeline::getTimingMetrics() const {
    DeformBlasTimingMetrics out{};
    out.updates = m_updateCount;
    out.meshCount = static_cast<uint32_t>(m_jobs.size());
    out.totalVertices = m_totalVertices;
    out.totalTriangles = m_totalTriangles;
    out.refitCount = m_refitCount;
    out.rebuildCount = m_rebuildCount;
    out.scratchKb = m_sharedScratchBuffer
        ? (static_cast<double>(m_sharedScratchBuffer->getSize()) / 1024.0)
        : 0.0;
    computePercentileStats(m_deformSamplesMs, out.deformMeanMs, out.deformP95Ms, out.deformMaxMs);
    computePercentileStats(m_refitSamplesMs, out.blasRefitMeanMs, out.blasRefitP95Ms, out.blasRefitMaxMs);
    computePercentileStats(m_totalSamplesMs, out.totalMeanMs, out.totalP95Ms, out.totalMaxMs);
    return out;
}

} // namespace pathways
