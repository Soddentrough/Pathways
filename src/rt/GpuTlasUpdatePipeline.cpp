#include "rt/GpuTlasUpdatePipeline.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pathways {

namespace {

void computeTlasPercentileStats(std::vector<double> samples,
                                double& outMean,
                                double& outP95,
                                double& outP99,
                                double& outMax) {
    outMean = 0.0;
    outP95 = 0.0;
    outP99 = 0.0;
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
    auto pct = [&](double q) -> double {
        const double idx = q * static_cast<double>(samples.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(samples.size() - 1, lo + 1);
        const double frac = idx - static_cast<double>(lo);
        return samples[lo] * (1.0 - frac) + samples[hi] * frac;
    };
    outP95 = pct(0.95);
    outP99 = pct(0.99);
    outMax = samples.back();
}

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
    if (m_tsQueryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_tsQueryPool, nullptr);
        m_tsQueryPool = VK_NULL_HANDLE;
    }
    m_slotHasTimestamps = { false, false };
    m_slotCpuCompactMs = { 0.0, 0.0 };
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
    m_tlasCounterBuffer.reset();
    m_stagingShaderInstances = {};
    m_stagingInputInstances = {};
    m_stagingLodMeta = {};
    m_activeCountReadback = {};
    m_cpuLodMeta.clear();
    m_dirtyLodMetaSlots.clear();
    m_tlasCapacity = 0;
    m_tlasInstanceCount = 0;
    m_lastActiveInstanceCount = 0;
    m_slotActiveCountPending = { false, false };
    m_lastWrittenSlot = 0u;
    m_gpuLodCutActiveCount = 0;
    m_gpuAnimatedActiveCount = 0;
    m_gpuStochasticAlphaActiveCount = 0;
    m_lastLodCutWasEnabled = false;
    m_lastUsedCompactedBuild = false;
    m_effectiveTlasPref = AsBuildPreference::FastTrace;
    m_tlasCreatedPref = AsBuildPreference::Auto;
    m_freeSlots.clear();
}

void GpuTlasUpdatePipeline::ensureCounterBuffers() {
    if (!m_allocator) {
        return;
    }
    if (!m_tlasCounterBuffer) {
        m_tlasCounterBuffer = std::make_unique<Buffer>(
            m_allocator,
            COUNTER_SLOT_STRIDE * 2u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            256
        );
    }
    for (uint32_t s = 0u; s < 2u; ++s) {
        if (!m_activeCountReadback[s]) {
            m_activeCountReadback[s] = std::make_unique<Buffer>(
                m_allocator,
                16u,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
            void* mapped = m_activeCountReadback[s]->map();
            if (mapped) {
                std::memset(mapped, 0, 16u);
                m_activeCountReadback[s]->flush(0, 16u);
            }
        }
    }
}

void GpuTlasUpdatePipeline::collectActiveCountFromSlot(uint32_t slot) {
    const uint32_t s = slot % 2u;
    if (!m_slotActiveCountPending[s] || !m_activeCountReadback[s]) {
        return;
    }
    m_activeCountReadback[s]->invalidate(0, sizeof(uint32_t));
    if (void* mapped = m_activeCountReadback[s]->map()) {
        uint32_t activeCount = 0u;
        std::memcpy(&activeCount, mapped, sizeof(uint32_t));
        m_lastActiveInstanceCount = std::min(activeCount, m_tlasInstanceCount);
    }
    m_slotActiveCountPending[s] = false;
}

uint32_t GpuTlasUpdatePipeline::peekActiveInstanceCount() const {
    const uint32_t s = m_lastWrittenSlot % 2u;
    if (m_slotActiveCountPending[s] && m_activeCountReadback[s]) {
        m_activeCountReadback[s]->invalidate(0, sizeof(uint32_t));
        if (void* mapped = m_activeCountReadback[s]->map()) {
            uint32_t activeCount = 0u;
            std::memcpy(&activeCount, mapped, sizeof(uint32_t));
            return std::min(activeCount, m_tlasInstanceCount);
        }
    }
    return m_lastActiveInstanceCount;
}

uint32_t GpuTlasUpdatePipeline::getLastActiveInstanceCount() const {
    return peekActiveInstanceCount();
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
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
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

    m_effectiveTlasPref = asManager->resolveDynamicTlasPreference(capacity);
    const auto sizeInfo = asManager->getTLASBuildSizes(capacity, m_allowTlasUpdate, m_effectiveTlasPref);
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

    ensureCounterBuffers();

    m_tlasCapacity = capacity;
    m_lastActiveInstanceCount = 0u;
    m_slotActiveCountPending = { false, false };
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
    m_slotIsFree.assign(instanceCount, 0u);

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
    m_gpuAnimatedActiveCount = 0;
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
    ensureCounterBuffers();

    std::vector<VkDescriptorSetLayoutBinding> bindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };

    VkDescriptorSetLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &layoutInfo, nullptr, &m_updateTlasDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS update descriptor set layout!");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 10 };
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
    pcRange.size = sizeof(uint32_t) * 18;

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
    ensureCounterBuffers();
    if (m_updateTlasDescSets[s] != VK_NULL_HANDLE && m_tlasInputInstancesBuffer && m_tlasInstanceBuffer && m_lodMetaBuffer && m_tlasCounterBuffer) {
        VkDescriptorBufferInfo inInfo{ m_tlasInputInstancesBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo outInfo{ m_tlasInstanceBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo metaInfo{ m_lodMetaBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
        VkDescriptorBufferInfo cntInfo{ m_tlasCounterBuffer->getBuffer(), VkDeviceSize(s) * COUNTER_SLOT_STRIDE, 32u };
        VkDescriptorBufferInfo shaderInstInfo{
            m_shaderInstanceBuffer ? m_shaderInstanceBuffer->getBuffer() : m_tlasCounterBuffer->getBuffer(),
            0,
            m_shaderInstanceBuffer ? VK_WHOLE_SIZE : 16u
        };

        std::array<VkWriteDescriptorSet, 5> writes{};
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

        writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[3].dstSet = m_updateTlasDescSets[s];
        writes[3].dstBinding = 3;
        writes[3].descriptorCount = 1;
        writes[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[3].pBufferInfo = &cntInfo;

        writes[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4].dstSet = m_updateTlasDescSets[s];
        writes[4].dstBinding = 4;
        writes[4].descriptorCount = 1;
        writes[4].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[4].pBufferInfo = &shaderInstInfo;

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
    m_slotHasTimestamps[slot] = false;
    m_slotCpuCompactMs[slot] = 0.0;
    bool issuedTransfer = false;
    m_lastUploadedInputRanges = 0;
    m_lastUploadedBytes = 0;

    const bool lodCutActive = (lodCut != nullptr && lodCut->enableGpuLodCut && m_gpuLodCutActiveCount > 0u);
    const bool hadLodToggle = (lodCutActive != m_lastLodCutWasEnabled);
    const float posEps = std::max(1e-4f, lodCut ? lodCut->positionDeadbandMeters : 1e-4f);
    const float rotCos = lodCut ? std::clamp(lodCut->rotationDeadbandCos, -2.0f, 0.9999f) : 0.9995f;
    const bool lodParamsChanged = lodCutActive && (
        hadLodToggle ||
        glm::length(lodCut->cameraPos - m_lastLodCamPos) > posEps ||
        std::abs(lodCut->errorThresholdPx - m_lastLodErrorThresholdPx) > 1e-4f ||
        std::abs(lodCut->projScale - m_lastLodProjScale) > 1e-2f ||
        glm::dot(lodCut->cameraForward, m_lastLodCamFwd) < rotCos ||
        std::abs(lodCut->frustumCullCos - m_lastLodFrustumCullCos) > 1e-4f ||
        ((m_gpuAnimatedActiveCount > 0u || m_gpuStochasticAlphaActiveCount > 0u) &&
         (std::abs(lodCut->simTimeSec - m_lastLodSimTimeSec) > 1e-5f ||
          std::abs(lodCut->prevSimTimeSec - m_lastLodPrevSimTimeSec) > 1e-5f)));
    const bool useCompactedPath = lodCutActive && lodCut->compactActiveInstances;
    if (!useCompactedPath && m_lastUsedCompactedBuild) {
        m_allInputInstancesDirty = true;
        m_allLodMetaDirty = true;
        m_needsGpuUpdate = true;
    }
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
        if (!spans.empty() && m_tlasGpuUpdateCount > 0u) {
            VkBufferMemoryBarrier2 warIn{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            warIn.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            warIn.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            warIn.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            warIn.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            warIn.buffer = m_tlasInputInstancesBuffer->getBuffer();
            warIn.offset = 0;
            warIn.size = VK_WHOLE_SIZE;
            VkDependencyInfo warDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            warDep.bufferMemoryBarrierCount = 1;
            warDep.pBufferMemoryBarriers = &warIn;
            vkCmdPipelineBarrier2(cmd, &warDep);
        }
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
            if (m_tlasGpuUpdateCount > 0u) {
                VkBufferMemoryBarrier2 warMeta{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
                warMeta.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                warMeta.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                warMeta.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                warMeta.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                warMeta.buffer = m_lodMetaBuffer->getBuffer();
                warMeta.offset = 0;
                warMeta.size = VK_WHOLE_SIZE;
                VkDependencyInfo warDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                warDep.bufferMemoryBarrierCount = 1;
                warDep.pBufferMemoryBarriers = &warMeta;
                vkCmdPipelineBarrier2(cmd, &warDep);
            }
            m_lastUploadedBytes += recordDirtyStagingUpload(
                cmd, m_allocator, m_stagingLodMeta[slot], m_lodMetaBuffer.get(),
                m_cpuLodMeta, spans, issuedTransfer);
        }
        m_allLodMetaDirty = false;
        std::fill(m_dirtyLodMetaSlots.begin(), m_dirtyLodMetaSlots.end(), 0);
    }

    if (m_needsGpuUpdate && useCompactedPath) {
        ensureCounterBuffers();
        if (m_tlasCounterBuffer) {
            const VkDeviceSize counterOffset = VkDeviceSize(slot) * COUNTER_SLOT_STRIDE;
            VkBufferMemoryBarrier2 cntPre{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
            cntPre.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            cntPre.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
            cntPre.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            cntPre.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            cntPre.buffer = m_tlasCounterBuffer->getBuffer();
            cntPre.offset = counterOffset;
            cntPre.size = 32u;
            VkDependencyInfo cntDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            cntDep.bufferMemoryBarrierCount = 1;
            cntDep.pBufferMemoryBarriers = &cntPre;
            vkCmdPipelineBarrier2(cmd, &cntDep);

            vkCmdFillBuffer(cmd, m_tlasCounterBuffer->getBuffer(), counterOffset, 32u, 0u);
            issuedTransfer = true;
        }
    }

    if (issuedTransfer) {
        VkMemoryBarrier2 xferBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        xferBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        xferBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        xferBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        xferBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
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

    const bool effectiveUpdateMode = m_allowTlasUpdate && updateMode && !requiresFullTlasRebuild() && !lodCutActive && !hadLodToggle;
    const bool useIndirectTlasBuild = useCompactedPath && asManager->supportsIndirectBuild();
    const uint32_t shaderUpdateMode = useIndirectTlasBuild
        ? 3u
        : (useCompactedPath ? 2u : (effectiveUpdateMode ? 1u : 0u));

    if (m_descSetDirty[slot]) {
        updateDescriptorSlot(slot);
    }

    // Prevent WAR hazard if m_tlasInstanceBuffer is still in flight from a previous frame's AS build or compute write
    {
        VkBufferMemoryBarrier2 warOut{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        warOut.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        warOut.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        warOut.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        warOut.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        warOut.buffer = m_tlasInstanceBuffer->getBuffer();
        warOut.offset = 0;
        warOut.size = VK_WHOLE_SIZE;
        VkDependencyInfo warDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        warDep.bufferMemoryBarrierCount = 1;
        warDep.pBufferMemoryBarriers = &warOut;
        vkCmdPipelineBarrier2(cmd, &warDep);
    }

    if (m_tsQueryPool != VK_NULL_HANDLE) {
        const uint32_t qBase = slot * 4u;
        vkCmdResetQueryPool(cmd, m_tsQueryPool, qBase, 4u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_tsQueryPool, qBase + 0u);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_updateTlasPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_updateTlasPipelineLayout, 0, 1, &m_updateTlasDescSets[slot], 0, nullptr);

    const bool writeAnimPrevTransform = (lodCutActive && m_shaderInstanceBuffer != nullptr && m_gpuAnimatedActiveCount > 0u);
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
        float simTime;
        float prevSimTime;
        uint32_t writeAnimPrevTransform;
        float innerKeepRadius;
        float outerCullRadius;
        float minProjectedPx;
    } pc{
        m_tlasInstanceCount,
        shaderUpdateMode,
        lodCutActive ? 1u : 0u,
        lodCut ? std::max(0.0f, lodCut->errorThresholdPx) : 1.0f,
        lodCut ? lodCut->cameraPos.x : 0.0f,
        lodCut ? lodCut->cameraPos.y : 0.0f,
        lodCut ? lodCut->cameraPos.z : 0.0f,
        lodCut ? std::max(1.0f, lodCut->projScale) : 1.0f,
        lodCut ? lodCut->cameraForward.x : 0.0f,
        lodCut ? lodCut->cameraForward.y : 0.0f,
        lodCut ? lodCut->cameraForward.z : 1.0f,
        lodCut ? lodCut->frustumCullCos : -2.0f,
        lodCut ? lodCut->simTimeSec : 0.0f,
        lodCut ? lodCut->prevSimTimeSec : 0.0f,
        writeAnimPrevTransform ? 1u : 0u,
        lodCut ? std::max(0.0f, lodCut->innerKeepRadius) : 0.0f,
        lodCut ? std::max(0.0f, lodCut->outerCullRadius) : 0.0f,
        lodCut ? std::max(0.0f, lodCut->minProjectedPx) : 0.0f
    };
    static_assert(sizeof(PushConstants) == 72, "TLAS push constants must be 72 bytes");
    vkCmdPushConstants(cmd, m_updateTlasPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    const uint32_t groupCountX = (m_tlasInstanceCount + 63u) / 64u;
    vkCmdDispatch(cmd, groupCountX, 1, 1);

    if (writeAnimPrevTransform) {
        VkBufferMemoryBarrier2 shInstPost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        shInstPost.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        shInstPost.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        shInstPost.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        shInstPost.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        shInstPost.buffer = m_shaderInstanceBuffer->getBuffer();
        shInstPost.offset = 0u;
        shInstPost.size = VK_WHOLE_SIZE;
        VkDependencyInfo shInstDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        shInstDep.bufferMemoryBarrierCount = 1;
        shInstDep.pBufferMemoryBarriers = &shInstPost;
        vkCmdPipelineBarrier2(cmd, &shInstDep);
    }

    if (m_tsQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_tsQueryPool, slot * 4u + 1u);
    }

    if (useCompactedPath && m_tlasCounterBuffer && m_activeCountReadback[slot]) {
        const VkDeviceSize counterOffset = VkDeviceSize(slot) * COUNTER_SLOT_STRIDE;
        VkBufferMemoryBarrier2 cntReadPre{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        cntReadPre.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        cntReadPre.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        cntReadPre.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        cntReadPre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        cntReadPre.buffer = m_tlasCounterBuffer->getBuffer();
        cntReadPre.offset = counterOffset;
        cntReadPre.size = sizeof(uint32_t);
        VkDependencyInfo cntReadDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        cntReadDep.bufferMemoryBarrierCount = 1;
        cntReadDep.pBufferMemoryBarriers = &cntReadPre;
        vkCmdPipelineBarrier2(cmd, &cntReadDep);

        VkBufferCopy cntCopy{ counterOffset, 0u, sizeof(uint32_t) };
        vkCmdCopyBuffer(cmd, m_tlasCounterBuffer->getBuffer(), m_activeCountReadback[slot]->getBuffer(), 1u, &cntCopy);

        VkBufferMemoryBarrier2 hostReadPost{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        hostReadPost.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        hostReadPost.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        hostReadPost.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        hostReadPost.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        hostReadPost.buffer = m_activeCountReadback[slot]->getBuffer();
        hostReadPost.offset = 0u;
        hostReadPost.size = sizeof(uint32_t);
        VkDependencyInfo hostDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        hostDep.bufferMemoryBarrierCount = 1;
        hostDep.pBufferMemoryBarriers = &hostReadPost;
        vkCmdPipelineBarrier2(cmd, &hostDep);

        m_slotActiveCountPending[slot] = true;
        m_lastWrittenSlot = slot;
    } else {
        m_slotActiveCountPending[slot] = false;
        m_lastActiveInstanceCount = m_tlasInstanceCount;
    }

    const bool tlasBuildUpdateFlag = useCompactedPath ? false : effectiveUpdateMode;
    if (useIndirectTlasBuild && m_tlasCounterBuffer) {
        const VkDeviceSize counterOffset = VkDeviceSize(slot) * COUNTER_SLOT_STRIDE;
        asManager->recordBuildTLASIndirect(
            cmd, m_tlasInstanceBuffer.get(), m_tlasInstanceCount,
            m_tlasCounterBuffer.get(), counterOffset, m_tlasScratchBuffer.get(),
            tlas, m_allowTlasUpdate, m_effectiveTlasPref);
        m_indirectTlasBuildCount++;
    } else {
        asManager->recordBuildTLAS(cmd, m_tlasInstanceBuffer.get(), m_tlasInstanceCount, m_tlasScratchBuffer.get(), tlas, tlasBuildUpdateFlag, m_allowTlasUpdate, m_effectiveTlasPref);
    }

    if (m_tsQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, m_tsQueryPool, slot * 4u + 2u);
        m_slotHasTimestamps[slot] = true;
    }
    if (tlasBuildUpdateFlag) {
        m_refitsSinceFullRebuild++;
    } else {
        m_refitsSinceFullRebuild = 0;
        m_tlasNeedsFullRebuild = false;
    }
    m_lastLodCutWasEnabled = lodCutActive;
    m_lastUsedCompactedBuild = useCompactedPath;
    if (lodCutActive) {
        m_lastLodCamPos = lodCut->cameraPos;
        m_lastLodErrorThresholdPx = lodCut->errorThresholdPx;
        m_lastLodProjScale = lodCut->projScale;
        m_lastLodCamFwd = lodCut->cameraForward;
        m_lastLodFrustumCullCos = lodCut->frustumCullCos;
        m_lastLodSimTimeSec = lodCut->simTimeSec;
        m_lastLodPrevSimTimeSec = lodCut->prevSimTimeSec;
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
    const AsBuildPreference targetPref = asManager->resolveDynamicTlasPreference(targetCount);
    if (targetPref != m_effectiveTlasPref) {
        m_effectiveTlasPref = targetPref;
    }
    const auto sizeInfo = asManager->getTLASBuildSizes(targetCount, m_allowTlasUpdate, m_effectiveTlasPref);
    VkDeviceSize neededScratch = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    if (neededScratch > 0) {
        neededScratch = (neededScratch + 255) & ~VkDeviceSize(255);
        if (!m_tlasScratchBuffer || m_tlasScratchBuffer->getSize() < neededScratch) {
            if (m_tlasScratchBuffer && deletionQueue) {
                deletionQueue->defer(currentFrame, std::move(m_tlasScratchBuffer));
            }
            m_tlasScratchBuffer = std::make_unique<Buffer>(
                m_allocator, neededScratch,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                0,
                256
            );
        }
    }
    const VkDeviceSize requiredSize = sizeInfo.accelerationStructureSize;
    if (tlas && tlas->getHandle() != VK_NULL_HANDLE &&
        tlas->getSize() >= requiredSize &&
        m_tlasCreatedPref == m_effectiveTlasPref) {
        return false;
    }

    auto newTlas = asManager->createTLAS(targetCount, m_allowTlasUpdate, m_effectiveTlasPref);
    if (tlas) {
        if (deletionQueue) {
            deletionQueue->defer(currentFrame, std::move(tlas));
        } else {
            tlas.reset();
        }
    }
    tlas = std::move(newTlas);
    m_tlasCreatedPref = m_effectiveTlasPref;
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
        if (slot < m_slotIsFree.size()) {
            m_slotIsFree[slot] = 0u;
        }
        if (slot < m_cpuInputInstances.size()) {
            m_cpuInputInstances[slot] = data;
            if (slot < m_cpuLodMeta.size()) {
                if (m_cpuLodMeta[slot].enabled != 0u && m_gpuLodCutActiveCount > 0u) {
                    m_gpuLodCutActiveCount--;
                }
                if (m_cpuLodMeta[slot].enabled == 3u && m_gpuAnimatedActiveCount > 0u) {
                    m_gpuAnimatedActiveCount--;
                }
                if (m_cpuLodMeta[slot].enabled == 4u && m_gpuStochasticAlphaActiveCount > 0u) {
                    m_gpuStochasticAlphaActiveCount--;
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
    if (m_slotIsFree.size() < m_tlasInstanceCount) {
        m_slotIsFree.resize(m_tlasInstanceCount, 0u);
    }
    m_slotIsFree[slot] = 0u;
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
        if (m_cpuLodMeta[index].enabled == 3u && m_gpuAnimatedActiveCount > 0u) {
            m_gpuAnimatedActiveCount--;
        }
        if (m_cpuLodMeta[index].enabled == 4u && m_gpuStochasticAlphaActiveCount > 0u) {
            m_gpuStochasticAlphaActiveCount--;
        }
        m_cpuLodMeta[index] = ClusterLodCutMetadata{};
        if (index >= m_dirtyLodMetaSlots.size()) {
            m_dirtyLodMetaSlots.resize(m_tlasInstanceCount, 0);
        }
        m_dirtyLodMetaSlots[index] = 1;
    }
    if (m_slotIsFree.size() < m_tlasInstanceCount) {
        m_slotIsFree.resize(m_tlasInstanceCount, 0u);
    }
    if (m_slotIsFree[index] == 0u) {
        m_slotIsFree[index] = 1u;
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
    const bool wasAnim = (m_cpuLodMeta[index].enabled == 3u);
    const bool nowAnim = (meta.enabled == 3u);
    if (!wasAnim && nowAnim) {
        m_gpuAnimatedActiveCount++;
    } else if (wasAnim && !nowAnim && m_gpuAnimatedActiveCount > 0u) {
        m_gpuAnimatedActiveCount--;
    }
    const bool wasStochAlpha = (m_cpuLodMeta[index].enabled == 4u);
    const bool nowStochAlpha = (meta.enabled == 4u);
    if (!wasStochAlpha && nowStochAlpha) {
        m_gpuStochasticAlphaActiveCount++;
    } else if (wasStochAlpha && !nowStochAlpha && m_gpuStochasticAlphaActiveCount > 0u) {
        m_gpuStochasticAlphaActiveCount--;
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
        glm::mat4 transform = evaluateAnimatedInstanceTransform(anim, renderTime);
        updateInstanceTransform(anim.instanceIndex, transform, sceneInstances);
    }
}

void GpuTlasUpdatePipeline::setTimestampPeriod(float nsPerTick) {
    m_timestampPeriod = nsPerTick;
    if (m_tsQueryPool == VK_NULL_HANDLE && m_device != VK_NULL_HANDLE && nsPerTick > 0.0f) {
        VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpInfo.queryCount = 8u; // 4 timestamps x 2 frame slots
        if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_tsQueryPool) != VK_SUCCESS) {
            m_tsQueryPool = VK_NULL_HANDLE;
        }
    }
}

void GpuTlasUpdatePipeline::collectTimestampsForSlot(uint32_t frameSlot, bool recordSample) {
    const uint32_t slot = frameSlot % 2u;
    collectActiveCountFromSlot(slot);
    if (!m_slotHasTimestamps[slot]) {
        return;
    }
    m_slotHasTimestamps[slot] = false;

    if (recordSample && m_slotCpuCompactMs[slot] > 0.0) {
        m_cpuCompactSamplesMs.push_back(m_slotCpuCompactMs[slot]);
    }
    m_slotCpuCompactMs[slot] = 0.0;

    if (m_tsQueryPool == VK_NULL_HANDLE || m_timestampPeriod <= 0.0f) {
        return;
    }
    uint64_t ts[3] = { 0, 0, 0 };
    if (vkGetQueryPoolResults(m_device, m_tsQueryPool, slot * 4u, 3u, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return;
    }
    if (!recordSample) {
        return;
    }
    if (ts[1] > ts[0]) {
        const double prepMs = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriod) * 1e-6;
        if (prepMs < 10000.0) {
            m_prepSamplesMs.push_back(prepMs);
        }
    }
    if (ts[2] > ts[1]) {
        const double buildMs = static_cast<double>(ts[2] - ts[1]) * static_cast<double>(m_timestampPeriod) * 1e-6;
        if (buildMs < 10000.0) {
            m_buildSamplesMs.push_back(buildMs);
        }
    }
}

void GpuTlasUpdatePipeline::resetTimingStats() {
    m_prepSamplesMs.clear();
    m_buildSamplesMs.clear();
    m_cpuCompactSamplesMs.clear();
}

TlasTimingMetrics GpuTlasUpdatePipeline::getTimingMetrics(const AccelerationStructure* tlas) const {
    TlasTimingMetrics out{};
    out.updates = m_tlasGpuUpdateCount;
    out.activeInstances = peekActiveInstanceCount();
    out.totalInstances = m_tlasInstanceCount;
    out.capacity = m_tlasCapacity;
    out.effectivePolicy = m_effectiveTlasPref;
    out.tlasSizeKb = tlas ? (static_cast<double>(tlas->getSize()) / 1024.0) : 0.0;
    out.scratchSizeKb = m_tlasScratchBuffer ? (static_cast<double>(m_tlasScratchBuffer->getSize()) / 1024.0) : 0.0;
    computeTlasPercentileStats(m_prepSamplesMs, out.prepMeanMs, out.prepP95Ms, out.prepP99Ms, out.prepMaxMs);
    computeTlasPercentileStats(m_buildSamplesMs, out.buildMeanMs, out.buildP95Ms, out.buildP99Ms, out.buildMaxMs);
    double dummyP95 = 0.0;
    computeTlasPercentileStats(m_cpuCompactSamplesMs, out.cpuCompactMeanMs, dummyP95, out.cpuCompactP99Ms, out.cpuCompactMaxMs);
    return out;
}

} // namespace pathways
