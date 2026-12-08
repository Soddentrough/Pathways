#include "rt/GpuTlasUpdatePipeline.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <array>

namespace pathways {

namespace {

template <typename T, typename SpanVec>
VkDeviceSize recordDirtyStagingUpload(
    VkCommandBuffer cmd,
    VmaAllocator allocator,
    std::unique_ptr<Buffer>& stagingBuf,
    Buffer* dstBuf,
    const std::vector<T>& cpuData,
    const SpanVec& spans,
    bool& outIssuedTransfer)
{
    if (!dstBuf || spans.empty() || cpuData.empty()) {
        return 0;
    }

    VkDeviceSize totalBytes = 0;
    for (const auto& span : spans) {
        totalBytes += VkDeviceSize(span.count) * sizeof(T);
    }
    if (totalBytes == 0) {
        return 0;
    }

    if (!stagingBuf || stagingBuf->getSize() < totalBytes) {
        stagingBuf = std::make_unique<Buffer>(
            allocator, std::max(totalBytes, dstBuf->getSize()),
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
    }

    auto* mapped = static_cast<uint8_t*>(stagingBuf->map());
    std::vector<VkBufferCopy> copyRegions;
    copyRegions.reserve(spans.size());

    VkDeviceSize stagingOffset = 0;
    for (const auto& span : spans) {
        const VkDeviceSize spanBytes = VkDeviceSize(span.count) * sizeof(T);
        std::memcpy(mapped + stagingOffset, cpuData.data() + span.firstIndex, spanBytes);
        copyRegions.push_back(VkBufferCopy{
            stagingOffset,
            VkDeviceSize(span.firstIndex) * sizeof(T),
            spanBytes
        });
        stagingOffset += spanBytes;
    }

    stagingBuf->flush(0, totalBytes);
    vkCmdCopyBuffer(cmd, stagingBuf->getBuffer(), dstBuf->getBuffer(),
                    static_cast<uint32_t>(copyRegions.size()), copyRegions.data());
    outIssuedTransfer = true;
    return totalBytes;
}

ASInstanceGPUData toGpuInputData(const ASInstanceInput& in) {
    ASInstanceGPUData out{};
    out.transform = in.transform;
    out.customIndex = in.customIndex;
    out.mask = in.mask;
    out.hitGroupId = in.hitGroupId;
    out.flags = in.flags;
    out.blasAddress = in.blasAddress;
    out.pad0 = 0;
    out.pad1 = 0;
    return out;
}

} // namespace

GpuTlasUpdatePipeline::GpuTlasUpdatePipeline(VkDevice device, VmaAllocator allocator, bool hasSubgroupSizeControl,
                                             VkPipelineCache pipelineCache)
    : m_device(device), m_allocator(allocator), m_hasSubgroupSizeControl(hasSubgroupSizeControl),
      m_pipelineCache(pipelineCache) {
}

GpuTlasUpdatePipeline::~GpuTlasUpdatePipeline() {
    destroyPipelineResources();
}

void GpuTlasUpdatePipeline::destroyPipelineResources() {
    if (m_updateTlasPipeline) {
        vkDestroyPipeline(m_device, m_updateTlasPipeline, nullptr);
        m_updateTlasPipeline = VK_NULL_HANDLE;
    }
    if (m_updateTlasPipelineLayout) {
        vkDestroyPipelineLayout(m_device, m_updateTlasPipelineLayout, nullptr);
        m_updateTlasPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_updateTlasDescLayout) {
        vkDestroyDescriptorSetLayout(m_device, m_updateTlasDescLayout, nullptr);
        m_updateTlasDescLayout = VK_NULL_HANDLE;
    }
    if (m_updateTlasDescPool) {
        vkDestroyDescriptorPool(m_device, m_updateTlasDescPool, nullptr);
        m_updateTlasDescPool = VK_NULL_HANDLE;
    }
    m_updateTlasDescSets = { VK_NULL_HANDLE, VK_NULL_HANDLE };
    m_descSetDirty = { true, true };
    m_tlasInstanceBuffer.reset();
    m_tlasInputInstancesBuffer.reset();
    m_lodMetaBuffer.reset();
    m_tlasScratchBuffer.reset();
    m_stagingShaderInstances = {};
    m_stagingInputInstances = {};
    m_stagingLodMeta = {};
    m_cpuLodMeta.clear();
    m_dirtyLodMetaSlots.clear();
    m_tlasCapacity = 0;
    m_tlasInstanceCount = 0;
    m_gpuLodCutActiveCount = 0;
    m_lastLodCutWasEnabled = false;
    m_freeSlots.clear();
}

void GpuTlasUpdatePipeline::initShaderInstances(Buffer* shaderInstBuf, const std::vector<InstanceGPU>& initialInstances) {
    m_shaderInstanceBuffer = shaderInstBuf;
    m_cpuShaderInstances = initialInstances;
    m_dirtyShaderSlots.assign(initialInstances.size(), 0);
    m_stagingShaderInstances = {};
    m_shaderInstancesDirty = false;
    m_allShaderInstancesDirty = false;
}

std::vector<GpuTlasUpdatePipeline::DirtySpan> GpuTlasUpdatePipeline::buildCoalescedDirtySpans(
    const std::vector<uint8_t>& dirtyFlags,
    uint32_t activeCount,
    bool allDirty)
{
    std::vector<DirtySpan> spans;
    if (activeCount == 0) {
        return spans;
    }
    if (allDirty) {
        spans.push_back({ 0u, activeCount });
        return spans;
    }

    const uint32_t limit = std::min<uint32_t>(activeCount, static_cast<uint32_t>(dirtyFlags.size()));
    uint32_t i = 0;
    while (i < limit) {
        if (dirtyFlags[i] == 0) {
            ++i;
            continue;
        }
        const uint32_t start = i;
        while (i < limit && dirtyFlags[i] != 0) {
            ++i;
        }
        spans.push_back({ start, i - start });
    }
    return spans;
}

void GpuTlasUpdatePipeline::allocateTlasStorageBuffers(
    uint32_t capacity,
    AccelerationStructureManager* asManager,
    DeletionQueue* deletionQueue,
    uint64_t currentFrame)
{
    if (!asManager || capacity == 0) {
        return;
    }

    auto retireOld = [&](std::unique_ptr<Buffer>& buf) {
        if (!buf) return;
        if (deletionQueue) {
            deletionQueue->defer(currentFrame, std::move(buf));
        } else {
            buf.reset();
        }
    };

    retireOld(m_tlasInstanceBuffer);
    retireOld(m_tlasInputInstancesBuffer);
    retireOld(m_lodMetaBuffer);
    retireOld(m_tlasScratchBuffer);

    const VkDeviceSize instanceBufferSize = sizeof(VkAccelerationStructureInstanceKHR) * capacity;
    m_tlasInstanceBuffer = std::make_unique<Buffer>(
        m_allocator, instanceBufferSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        64
    );

    const VkDeviceSize inputBufferSize = sizeof(ASInstanceGPUData) * capacity;
    m_tlasInputInstancesBuffer = std::make_unique<Buffer>(
        m_allocator, inputBufferSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    const VkDeviceSize lodMetaBufferSize = sizeof(ClusterLodCutMetadata) * capacity;
    m_lodMetaBuffer = std::make_unique<Buffer>(
        m_allocator, lodMetaBufferSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );
    m_allLodMetaDirty = true;

    const auto sizeInfo = asManager->getTLASBuildSizes(capacity);
    VkDeviceSize scratchSize = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    if (scratchSize > 0) {
        scratchSize = (scratchSize + 255) & ~VkDeviceSize(255);
        m_tlasScratchBuffer = std::make_unique<Buffer>(
            m_allocator, scratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            256
        );
    }

    m_tlasCapacity = capacity;
    m_descSetDirty = { true, true };
    if (m_tlasGpuUpdateCount == 0u) {
        updateDescriptors();
    }
}

void GpuTlasUpdatePipeline::initBuffers(const std::vector<ASInstanceInput>& asInstances, AccelerationStructureManager* asManager) {
    if (!asManager || asInstances.empty()) return;
    const uint32_t instanceCount = static_cast<uint32_t>(asInstances.size());
    m_tlasInstanceCount = instanceCount;
    m_freeSlots.clear();

    allocateTlasStorageBuffers(instanceCount, asManager, nullptr, 0);

    m_cpuInputInstances.resize(instanceCount);
    for (uint32_t i = 0; i < instanceCount; ++i) {
        m_cpuInputInstances[i] = toGpuInputData(asInstances[i]);
    }
    m_cpuLodMeta.assign(instanceCount, ClusterLodCutMetadata{});
    m_dirtyInputSlots.assign(instanceCount, 1);
    m_dirtyLodMetaSlots.assign(instanceCount, 1);
    m_stagingInputInstances = {};
    m_stagingLodMeta = {};
    m_gpuLodCutActiveCount = 0;
    m_needsGpuUpdate = false;
    m_allInputInstancesDirty = true;
    m_allLodMetaDirty = true;
    m_tlasNeedsFullRebuild = false;
    m_refitsSinceFullRebuild = 0;
    m_lastUploadedInputRanges = 0;
    m_lastUploadedBytes = 0;
}

void GpuTlasUpdatePipeline::initBuffers(uint32_t instanceCount, AccelerationStructureManager* asManager, VkDeviceAddress defaultBlasAddr) {
    std::vector<ASInstanceInput> dummy(instanceCount);
    for (uint32_t i = 0; i < instanceCount; ++i) {
        dummy[i].blasAddress = defaultBlasAddr;
        dummy[i].transform = glm::mat4(1.0f);
        dummy[i].customIndex = i;
    }
    initBuffers(dummy, asManager);
}

void GpuTlasUpdatePipeline::createPipeline(const std::vector<char>& compCode) {
    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_updateTlasDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS update descriptor set layout!");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.poolSizeCount = 1;
    poolInfo.pPoolSizes = &poolSize;
    poolInfo.maxSets = 2;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_updateTlasDescPool) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS update descriptor pool!");
    }

    std::array<VkDescriptorSetLayout, 2> layouts = { m_updateTlasDescLayout, m_updateTlasDescLayout };
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_updateTlasDescPool;
    allocInfo.descriptorSetCount = 2;
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocInfo, m_updateTlasDescSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("Failed to allocate TLAS update descriptor sets!");
    }
    m_descSetDirty = { true, true };

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(uint32_t) * 12;

    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = 1;
    plInfo.pSetLayouts = &m_updateTlasDescLayout;
    plInfo.pushConstantRangeCount = 1;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_updateTlasPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS update pipeline layout!");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupSize32{};
    subgroupSize32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    subgroupSize32.requiredSubgroupSize = 32;

    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = compCode.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(compCode.data());
    VkShaderModule compModule = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &compModule) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS update shader module!");
    }

    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipeInfo.stage.module = compModule;
    pipeInfo.stage.pName = "main";
    if (m_hasSubgroupSizeControl) {
        pipeInfo.stage.pNext = &subgroupSize32;
    }
    pipeInfo.layout = m_updateTlasPipelineLayout;

    if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &pipeInfo, nullptr, &m_updateTlasPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, compModule, nullptr);
        throw std::runtime_error("Failed to create TLAS update compute pipeline!");
    }
    vkDestroyShaderModule(m_device, compModule, nullptr);

    updateDescriptors();
    Logger::info("GPU TLAS Instance Writer & Refit Pipeline initialized successfully.");
}

void GpuTlasUpdatePipeline::updateDescriptorSlot(uint32_t slot) {
    const uint32_t s = slot % 2u;
    if (m_updateTlasDescSets[s] != VK_NULL_HANDLE && m_tlasInputInstancesBuffer && m_tlasInstanceBuffer && m_lodMetaBuffer) {
        VkDescriptorBufferInfo inInfo{ m_tlasInputInstancesBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo outInfo{ m_tlasInstanceBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo metaInfo{ m_lodMetaBuffer->getBuffer(), 0, VK_WHOLE_SIZE };

        std::array<VkWriteDescriptorSet, 3> writes{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = m_updateTlasDescSets[s];
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].pBufferInfo = &inInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = m_updateTlasDescSets[s];
        writes[1].dstBinding = 1;
        writes[1].descriptorCount = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].pBufferInfo = &outInfo;

        writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[2].dstSet = m_updateTlasDescSets[s];
        writes[2].dstBinding = 2;
        writes[2].descriptorCount = 1;
        writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[2].pBufferInfo = &metaInfo;

        vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        m_descSetDirty[s] = false;
    }
}

void GpuTlasUpdatePipeline::updateDescriptors() {
    m_descSetDirty = { true, true };
    if (m_tlasGpuUpdateCount == 0u) {
        updateDescriptorSlot(0u);
        updateDescriptorSlot(1u);
    }
}

void GpuTlasUpdatePipeline::recordGpuTlasUpdate(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    AccelerationStructureManager* asManager,
    AccelerationStructure* tlas,
    bool updateMode,
    const GpuLodCutParams* lodCut)
{
    const uint32_t slot = frameSlot % 2u;
    bool issuedTransfer = false;
    m_lastUploadedInputRanges = 0;
    m_lastUploadedBytes = 0;

    const bool lodCutActive = (lodCut != nullptr && lodCut->enableGpuLodCut && m_gpuLodCutActiveCount > 0u);
    const bool hadLodToggle = (lodCutActive != m_lastLodCutWasEnabled);
    const bool lodParamsChanged = lodCutActive && (
        hadLodToggle ||
        glm::length(lodCut->cameraPos - m_lastLodCamPos) > 1e-4f ||
        std::abs(lodCut->errorThresholdPx - m_lastLodErrorThresholdPx) > 1e-4f ||
        std::abs(lodCut->projScale - m_lastLodProjScale) > 1e-2f ||
        glm::dot(lodCut->cameraForward, m_lastLodCamFwd) < 0.9995f ||
        std::abs(lodCut->frustumCullCos - m_lastLodFrustumCullCos) > 1e-4f);
    if (lodParamsChanged || hadLodToggle) {
        m_needsGpuUpdate = true;
    }

    if (m_shaderInstancesDirty && m_shaderInstanceBuffer && !m_cpuShaderInstances.empty()) {
        const uint32_t maxDstElems = static_cast<uint32_t>(m_shaderInstanceBuffer->getSize() / sizeof(InstanceGPU));
        const uint32_t activeCount = std::min<uint32_t>(static_cast<uint32_t>(m_cpuShaderInstances.size()), maxDstElems);
        const auto spans = buildCoalescedDirtySpans(m_dirtyShaderSlots, activeCount, m_allShaderInstancesDirty);
        recordDirtyStagingUpload(
            cmd, m_allocator, m_stagingShaderInstances[slot], m_shaderInstanceBuffer,
            m_cpuShaderInstances, spans, issuedTransfer);
        m_shaderInstancesDirty = false;
        m_allShaderInstancesDirty = false;
        std::fill(m_dirtyShaderSlots.begin(), m_dirtyShaderSlots.end(), 0);
    }

    if (m_needsGpuUpdate && m_tlasInputInstancesBuffer && !m_cpuInputInstances.empty()) {
        const uint32_t maxDstElems = static_cast<uint32_t>(m_tlasInputInstancesBuffer->getSize() / sizeof(ASInstanceGPUData));
        const uint32_t activeCount = std::min<uint32_t>({ m_tlasInstanceCount, static_cast<uint32_t>(m_cpuInputInstances.size()), maxDstElems });
        const auto spans = buildCoalescedDirtySpans(m_dirtyInputSlots, activeCount, m_allInputInstancesDirty);
        m_lastUploadedInputRanges = static_cast<uint32_t>(spans.size());
        m_lastUploadedBytes = recordDirtyStagingUpload(
            cmd, m_allocator, m_stagingInputInstances[slot], m_tlasInputInstancesBuffer.get(),
            m_cpuInputInstances, spans, issuedTransfer);
        m_allInputInstancesDirty = false;
        std::fill(m_dirtyInputSlots.begin(), m_dirtyInputSlots.end(), 0);
    }

    if (m_needsGpuUpdate && m_lodMetaBuffer && !m_cpuLodMeta.empty()) {
        const uint32_t maxDstElems = static_cast<uint32_t>(m_lodMetaBuffer->getSize() / sizeof(ClusterLodCutMetadata));
        const uint32_t activeCount = std::min<uint32_t>({ m_tlasInstanceCount, static_cast<uint32_t>(m_cpuLodMeta.size()), maxDstElems });
        const auto spans = buildCoalescedDirtySpans(m_dirtyLodMetaSlots, activeCount, m_allLodMetaDirty);
        if (!spans.empty()) {
            m_lastUploadedBytes += recordDirtyStagingUpload(
                cmd, m_allocator, m_stagingLodMeta[slot], m_lodMetaBuffer.get(),
                m_cpuLodMeta, spans, issuedTransfer);
        }
        m_allLodMetaDirty = false;
        std::fill(m_dirtyLodMetaSlots.begin(), m_dirtyLodMetaSlots.end(), 0);
    }

    if (issuedTransfer) {
        VkMemoryBarrier2 xferBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        xferBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        xferBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        xferBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        xferBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo xferDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        xferDep.memoryBarrierCount = 1;
        xferDep.pMemoryBarriers = &xferBarrier;
        vkCmdPipelineBarrier2(cmd, &xferDep);
    }

    if (!m_needsGpuUpdate) {
        return;
    }
    if (!m_updateTlasPipeline || !m_tlasInstanceBuffer || !m_tlasScratchBuffer || !tlas || m_tlasInstanceCount == 0 || !asManager) {
        return;
    }

    const bool effectiveUpdateMode = updateMode && !requiresFullTlasRebuild() && !lodCutActive && !hadLodToggle;

    if (m_descSetDirty[slot]) {
        updateDescriptorSlot(slot);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_updateTlasPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_updateTlasPipelineLayout, 0, 1, &m_updateTlasDescSets[slot], 0, nullptr);

    struct PushConstants {
        uint32_t instanceCount;
        uint32_t updateMode;
        uint32_t enableGpuLodCut;
        float errorThresholdPx;
        float camPosX;
        float camPosY;
        float camPosZ;
        float projScale;
        float camFwdX;
        float camFwdY;
        float camFwdZ;
        float frustumCullCos;
    } pc{
        m_tlasInstanceCount,
        effectiveUpdateMode ? 1u : 0u,
        lodCutActive ? 1u : 0u,
        lodCut ? std::max(0.0f, lodCut->errorThresholdPx) : 1.0f,
        lodCut ? lodCut->cameraPos.x : 0.0f,
        lodCut ? lodCut->cameraPos.y : 0.0f,
        lodCut ? lodCut->cameraPos.z : 0.0f,
        lodCut ? std::max(1.0f, lodCut->projScale) : 1.0f,
        lodCut ? lodCut->cameraForward.x : 0.0f,
        lodCut ? lodCut->cameraForward.y : 0.0f,
        lodCut ? lodCut->cameraForward.z : 1.0f,
        lodCut ? lodCut->frustumCullCos : -2.0f
    };
    static_assert(sizeof(PushConstants) == 48, "TLAS push constants must be 48 bytes");
    vkCmdPushConstants(cmd, m_updateTlasPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    const uint32_t groupCountX = (m_tlasInstanceCount + 63) / 64;
    vkCmdDispatch(cmd, groupCountX, 1, 1);

    asManager->recordBuildTLAS(cmd, m_tlasInstanceBuffer.get(), m_tlasInstanceCount, m_tlasScratchBuffer.get(), tlas, effectiveUpdateMode);
    if (effectiveUpdateMode) {
        m_refitsSinceFullRebuild++;
    } else {
        m_refitsSinceFullRebuild = 0;
        m_tlasNeedsFullRebuild = false;
    }
    m_lastLodCutWasEnabled = lodCutActive;
    if (lodCutActive) {
        m_lastLodCamPos = lodCut->cameraPos;
        m_lastLodErrorThresholdPx = lodCut->errorThresholdPx;
        m_lastLodProjScale = lodCut->projScale;
        m_lastLodCamFwd = lodCut->cameraForward;
        m_lastLodFrustumCullCos = lodCut->frustumCullCos;
    }
    m_tlasGpuUpdateCount++;
    m_needsGpuUpdate = false;
}

bool GpuTlasUpdatePipeline::reserveCapacity(
    uint32_t requiredCapacity,
    AccelerationStructureManager* asManager,
    DeletionQueue* deletionQueue,
    uint64_t currentFrame)
{
    if (!asManager || requiredCapacity == 0) {
        return false;
    }
    if (requiredCapacity <= m_tlasCapacity && m_tlasInstanceBuffer && m_tlasInputInstancesBuffer && m_tlasScratchBuffer) {
        return false;
    }

    const uint32_t newCapacity = (m_tlasCapacity == 0)
        ? requiredCapacity
        : std::max(requiredCapacity, m_tlasCapacity * 2u);
    allocateTlasStorageBuffers(newCapacity, asManager, deletionQueue, currentFrame);
    m_allInputInstancesDirty = true;
    m_tlasNeedsFullRebuild = true;
    return true;
}

bool GpuTlasUpdatePipeline::ensureTlasMatchesCapacity(
    AccelerationStructureManager* asManager,
    std::unique_ptr<AccelerationStructure>& tlas,
    DeletionQueue* deletionQueue,
    uint64_t currentFrame)
{
    if (!asManager || m_tlasInstanceCount == 0) {
        return false;
    }
    if (m_tlasCapacity < m_tlasInstanceCount) {
        reserveCapacity(m_tlasInstanceCount, asManager, deletionQueue, currentFrame);
    }

    const uint32_t targetCount = std::max(m_tlasCapacity, m_tlasInstanceCount);
    const VkDeviceSize requiredSize = asManager->getTLASBuildSizes(targetCount).accelerationStructureSize;
    if (tlas && tlas->getHandle() != VK_NULL_HANDLE && tlas->getSize() >= requiredSize) {
        return false;
    }

    auto newTlas = asManager->createTLAS(targetCount);
    if (tlas) {
        if (deletionQueue) {
            deletionQueue->defer(currentFrame, std::move(tlas));
        } else {
            tlas.reset();
        }
    }
    tlas = std::move(newTlas);
    m_tlasNeedsFullRebuild = true;
    m_needsGpuUpdate = true;
    return true;
}

uint32_t GpuTlasUpdatePipeline::addInstance(
    const ASInstanceInput& inst,
    AccelerationStructureManager* asManager,
    DeletionQueue* deletionQueue,
    uint64_t currentFrame)
{
    const ASInstanceGPUData data = toGpuInputData(inst);

    if (!m_freeSlots.empty()) {
        const uint32_t slot = m_freeSlots.back();
        m_freeSlots.pop_back();
        if (slot < m_cpuInputInstances.size()) {
            m_cpuInputInstances[slot] = data;
            if (slot < m_cpuLodMeta.size()) {
                if (m_cpuLodMeta[slot].enabled != 0u && m_gpuLodCutActiveCount > 0u) {
                    m_gpuLodCutActiveCount--;
                }
                m_cpuLodMeta[slot] = ClusterLodCutMetadata{};
            }
            if (slot >= m_dirtyInputSlots.size()) {
                m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
            }
            if (slot >= m_dirtyLodMetaSlots.size()) {
                m_dirtyLodMetaSlots.resize(m_tlasInstanceCount, 0);
            }
            m_dirtyInputSlots[slot] = 1;
            m_dirtyLodMetaSlots[slot] = 1;
            m_needsGpuUpdate = true;
            m_tlasNeedsFullRebuild = true;
            return slot;
        }
    }

    const uint32_t slot = m_tlasInstanceCount++;
    if (m_tlasInstanceCount > m_tlasCapacity && asManager) {
        reserveCapacity(m_tlasInstanceCount, asManager, deletionQueue, currentFrame);
    }
    if (m_cpuInputInstances.size() < m_tlasInstanceCount) {
        m_cpuInputInstances.resize(m_tlasInstanceCount);
    }
    if (m_cpuLodMeta.size() < m_tlasInstanceCount) {
        m_cpuLodMeta.resize(m_tlasInstanceCount);
    }
    if (m_dirtyInputSlots.size() < m_tlasInstanceCount) {
        m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
    }
    if (m_dirtyLodMetaSlots.size() < m_tlasInstanceCount) {
        m_dirtyLodMetaSlots.resize(m_tlasInstanceCount, 0);
    }
    m_cpuInputInstances[slot] = data;
    m_cpuLodMeta[slot] = ClusterLodCutMetadata{};
    m_dirtyInputSlots[slot] = 1;
    m_dirtyLodMetaSlots[slot] = 1;
    m_needsGpuUpdate = true;
    m_tlasNeedsFullRebuild = true;
    return slot;
}

void GpuTlasUpdatePipeline::removeInstance(uint32_t index) {
    if (index >= m_tlasInstanceCount || index >= m_cpuInputInstances.size()) {
        return;
    }
    m_cpuInputInstances[index].mask = 0u;
    m_cpuInputInstances[index].blasAddress = 0ull;
    if (index < m_cpuLodMeta.size()) {
        if (m_cpuLodMeta[index].enabled != 0u && m_gpuLodCutActiveCount > 0u) {
            m_gpuLodCutActiveCount--;
        }
        m_cpuLodMeta[index] = ClusterLodCutMetadata{};
        if (index >= m_dirtyLodMetaSlots.size()) {
            m_dirtyLodMetaSlots.resize(m_tlasInstanceCount, 0);
        }
        m_dirtyLodMetaSlots[index] = 1;
    }
    if (std::find(m_freeSlots.begin(), m_freeSlots.end(), index) == m_freeSlots.end()) {
        m_freeSlots.push_back(index);
    }
    if (index >= m_dirtyInputSlots.size()) {
        m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
    }
    m_dirtyInputSlots[index] = 1;
    m_needsGpuUpdate = true;
    m_tlasNeedsFullRebuild = true;
}

void GpuTlasUpdatePipeline::setInstanceClusterLodMeta(uint32_t index, const ClusterLodCutMetadata& meta) {
    if (index >= m_tlasInstanceCount) {
        return;
    }
    if (m_cpuLodMeta.size() < m_tlasInstanceCount) {
        m_cpuLodMeta.resize(m_tlasInstanceCount);
    }
    const bool wasEnabled = (m_cpuLodMeta[index].enabled != 0u);
    const bool nowEnabled = (meta.enabled != 0u);
    if (!wasEnabled && nowEnabled) {
        m_gpuLodCutActiveCount++;
    } else if (wasEnabled && !nowEnabled && m_gpuLodCutActiveCount > 0u) {
        m_gpuLodCutActiveCount--;
    }
    if (std::memcmp(&m_cpuLodMeta[index], &meta, sizeof(ClusterLodCutMetadata)) != 0) {
        m_cpuLodMeta[index] = meta;
        if (index >= m_dirtyLodMetaSlots.size()) {
            m_dirtyLodMetaSlots.resize(m_tlasInstanceCount, 0);
        }
        m_dirtyLodMetaSlots[index] = 1;
        m_needsGpuUpdate = true;
        m_tlasNeedsFullRebuild = true;
    }
}

void GpuTlasUpdatePipeline::setInstanceVisibilityMask(uint32_t index, uint32_t mask) {
    if (index >= m_tlasInstanceCount || index >= m_cpuInputInstances.size()) {
        return;
    }
    const uint32_t oldMask = m_cpuInputInstances[index].mask;
    if (oldMask != mask) {
        m_cpuInputInstances[index].mask = mask;
        if (index >= m_dirtyInputSlots.size()) {
            m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
        }
        m_dirtyInputSlots[index] = 1;
        m_needsGpuUpdate = true;
        if ((oldMask == 0u) != (mask == 0u)) {
            // Active<->inactive transitions change TLAS leaf structure; intermediate
            // non-zero stochastic mask transitions stay on the fast GPU TLAS refit path.
            m_tlasNeedsFullRebuild = true;
        }
    }
}

void GpuTlasUpdatePipeline::setInstanceBlasAddress(uint32_t index, VkDeviceAddress blasAddress) {
    if (index >= m_tlasInstanceCount || index >= m_cpuInputInstances.size()) {
        return;
    }
    if (m_cpuInputInstances[index].blasAddress != blasAddress) {
        m_cpuInputInstances[index].blasAddress = blasAddress;
        if (index >= m_dirtyInputSlots.size()) {
            m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
        }
        m_dirtyInputSlots[index] = 1;
        m_needsGpuUpdate = true;
        m_tlasNeedsFullRebuild = true;
    }
}

void GpuTlasUpdatePipeline::setInstanceTransform(uint32_t index, const glm::mat4& transform) {
    if (index >= m_tlasInstanceCount || index >= m_cpuInputInstances.size()) {
        return;
    }
    m_cpuInputInstances[index].transform = transform;
    if (index >= m_dirtyInputSlots.size()) {
        m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
    }
    m_dirtyInputSlots[index] = 1;
    m_needsGpuUpdate = true;
}

void GpuTlasUpdatePipeline::syncFromCpuTransforms(const std::vector<InstanceGPU>& shaderInstances,
                                                  const std::vector<ASInstanceGPUData>& primaryInputInstances,
                                                  bool triggerTlasRebuild) {
    if (!shaderInstances.empty()) {
        if (m_cpuShaderInstances.size() != shaderInstances.size()) {
            m_cpuShaderInstances = shaderInstances;
            m_dirtyShaderSlots.assign(shaderInstances.size(), 1);
            m_allShaderInstancesDirty = true;
            m_shaderInstancesDirty = true;
        } else {
            if (m_dirtyShaderSlots.size() < shaderInstances.size()) {
                m_dirtyShaderSlots.resize(shaderInstances.size(), 0);
            }
            for (size_t i = 0; i < shaderInstances.size(); ++i) {
                const uint64_t localTriAddr = m_cpuShaderInstances[i].triangleBufferAddress;
                InstanceGPU synced = shaderInstances[i];
                if (localTriAddr != 0) {
                    synced.triangleBufferAddress = localTriAddr;
                }
                if (std::memcmp(&m_cpuShaderInstances[i], &synced, sizeof(InstanceGPU)) != 0) {
                    m_cpuShaderInstances[i] = synced;
                    m_dirtyShaderSlots[i] = 1;
                    m_shaderInstancesDirty = true;
                }
            }
        }
    }

    const size_t count = std::min(m_cpuInputInstances.size(), primaryInputInstances.size());
    if (m_dirtyInputSlots.size() < count) {
        m_dirtyInputSlots.resize(count, 0);
    }
    for (size_t i = 0; i < count; ++i) {
        const auto& src = primaryInputInstances[i];
        auto& dst = m_cpuInputInstances[i];
        const bool transformChanged = std::memcmp(&dst.transform, &src.transform, sizeof(glm::mat4)) != 0;
        const bool metaChanged = (dst.customIndex != src.customIndex) ||
                                 (dst.mask != src.mask) ||
                                 (dst.hitGroupId != src.hitGroupId) ||
                                 (dst.flags != src.flags);
        if (transformChanged || metaChanged) {
            dst.transform = src.transform;
            dst.customIndex = src.customIndex;
            dst.mask = src.mask;
            dst.hitGroupId = src.hitGroupId;
            dst.flags = src.flags;
            m_dirtyInputSlots[i] = 1;
        }
    }
    if (triggerTlasRebuild && count > 0) {
        m_needsGpuUpdate = true;
    }
}

void GpuTlasUpdatePipeline::updateInstanceTransform(uint32_t index, const glm::mat4& transform, std::vector<SceneInstance>& sceneInstances) {
    glm::mat4 prevTransform = (index < sceneInstances.size()) ? sceneInstances[index].transform : transform;
    if (index < sceneInstances.size()) {
        sceneInstances[index].transform = transform;
    }
    if (index < m_cpuShaderInstances.size()) {
        m_cpuShaderInstances[index].transform = transform;
        m_cpuShaderInstances[index].invTransform = prevTransform;
        if (index >= m_dirtyShaderSlots.size()) {
            m_dirtyShaderSlots.resize(m_cpuShaderInstances.size(), 0);
        }
        m_dirtyShaderSlots[index] = 1;
        m_shaderInstancesDirty = true;
    }
    if (index >= m_tlasInstanceCount || index >= m_cpuInputInstances.size()) {
        return;
    }
    m_cpuInputInstances[index].transform = transform;
    if (index >= m_dirtyInputSlots.size()) {
        m_dirtyInputSlots.resize(m_tlasInstanceCount, 0);
    }
    m_dirtyInputSlots[index] = 1;
    m_needsGpuUpdate = true;
}

void GpuTlasUpdatePipeline::updateAnimatedInstances(float frameDelta, bool animateObjects, float animSpeed,
                                                   const std::vector<AnimatedInstance>& animInstances,
                                                   std::vector<SceneInstance>& sceneInstances) {
    if (!animateObjects || animSpeed <= 0.0001f || animInstances.empty()) {
        if (m_wasAnimatingLastFrame) {
            for (const auto& anim : animInstances) {
                uint32_t idx = anim.instanceIndex;
                if (idx < sceneInstances.size() && idx < m_cpuShaderInstances.size()) {
                    m_cpuShaderInstances[idx].invTransform = sceneInstances[idx].transform;
                    m_shaderInstancesDirty = true;
                }
            }
            m_wasAnimatingLastFrame = false;
        }
        return;
    }
    m_wasAnimatingLastFrame = true;

    // Fixed timestep accumulator (Fix-Your-Timestep decoupled from display rate)
    float effectiveDelta = std::min(frameDelta, 0.1f) * animSpeed;
    m_simAccumulator += effectiveDelta;
    while (m_simAccumulator >= SIMULATION_FIXED_TIMESTEP) {
        m_simTime += SIMULATION_FIXED_TIMESTEP;
        m_simAccumulator -= SIMULATION_FIXED_TIMESTEP;
    }

    float alpha = m_simAccumulator / SIMULATION_FIXED_TIMESTEP;
    float renderTime = m_simTime + alpha * SIMULATION_FIXED_TIMESTEP;

    for (const auto& anim : animInstances) {
        if (anim.instanceIndex >= m_tlasInstanceCount) continue;
        float angle = renderTime * anim.rotationSpeed;
        glm::mat4 rotation = glm::rotate(glm::mat4(1.0f), angle, anim.rotationAxis);
        glm::mat4 transform = glm::translate(glm::mat4(1.0f), anim.basePosition) * rotation * anim.baseTransform;
        updateInstanceTransform(anim.instanceIndex, transform, sceneInstances);
    }
}

} // namespace pathways
