#include "NRCManager.hpp"
#include "rt/FfxSdkRuntime.hpp"
#include "vulkan/GpuDebugLabel.hpp"
#include "core/Logger.hpp"

#include <stdexcept>
#include <random>
#include <cstring>
#include <algorithm>
#include <glm/gtc/packing.hpp>

namespace pathways {

NRCManager::NRCManager(VkDevice device, VmaAllocator allocator,
                       uint32_t width, uint32_t height,
                       const std::vector<char>& inferSpv,
                       const std::vector<char>& trainSpv,
                       const std::vector<char>& resolveSpv,
                       VkPhysicalDevice physDevice,
                       VkPipelineCache pipelineCache)
    : m_device(device), m_physDevice(physDevice), m_allocator(allocator), m_pipelineCache(pipelineCache), m_width(width), m_height(height)
{
    initBuffers();
    initWeights();
    createDescriptorSetLayouts();
    allocateDescriptorSets();
    createPipelines(inferSpv, trainSpv, resolveSpv);
    if (m_physDevice != VK_NULL_HANDLE) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(m_physDevice, &props);
        m_timestampPeriodNs = (props.limits.timestampPeriod > 0.0f) ? static_cast<double>(props.limits.timestampPeriod) : 1.0;
        VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpInfo.queryCount = MAX_QUERY_SLOTS * QUERIES_PER_SLOT;
        if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
            m_queryPool = VK_NULL_HANDLE;
        }
    }
    initFfxRadianceCacheContext();
    m_initialized = true;
    Logger::info("NRCManager initialized: {}x{} cache resolution ({}).", width, height, getActiveBackendName());
}

NRCManager::~NRCManager() {
    destroyFfxRadianceCacheContext();
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
        if (m_inferPipeline != VK_NULL_HANDLE) vkDestroyPipeline(m_device, m_inferPipeline, nullptr);
        if (m_inferPipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(m_device, m_inferPipelineLayout, nullptr);
        if (m_inferDescLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(m_device, m_inferDescLayout, nullptr);

        if (m_trainPipeline != VK_NULL_HANDLE) vkDestroyPipeline(m_device, m_trainPipeline, nullptr);
        if (m_trainPipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(m_device, m_trainPipelineLayout, nullptr);
        if (m_trainDescLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(m_device, m_trainDescLayout, nullptr);

        if (m_resolvePipeline != VK_NULL_HANDLE) vkDestroyPipeline(m_device, m_resolvePipeline, nullptr);
        if (m_resolvePipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(m_device, m_resolvePipelineLayout, nullptr);
        if (m_resolveDescLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(m_device, m_resolveDescLayout, nullptr);

        if (m_queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(m_device, m_queryPool, nullptr);
        if (m_descriptorPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(m_device, m_descriptorPool, nullptr);
    }
}

void NRCManager::collectQueryResultsForSlot(uint32_t slot, bool /*waitForResult*/) {
    slot %= MAX_QUERY_SLOTS;
    const uint32_t mask = m_querySlotMask[slot];
    if (m_queryPool == VK_NULL_HANDLE || mask == 0u) {
        return;
    }
    std::array<uint64_t, QUERIES_PER_SLOT * 2u> results{};
    const uint32_t qBase = slot * QUERIES_PER_SLOT;
    const VkResult res = vkGetQueryPoolResults(
        m_device, m_queryPool, qBase, QUERIES_PER_SLOT,
        sizeof(results), results.data(), sizeof(uint64_t) * 2u,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (res != VK_SUCCESS && res != VK_NOT_READY) {
        return;
    }
    auto pairReady = [&](uint32_t bit, uint32_t i0, uint32_t i1) {
        if ((mask & bit) == 0u) return true;
        return results[i0 * 2u + 1u] != 0ull && results[i1 * 2u + 1u] != 0ull;
    };
    if (!pairReady(1u, 0u, 1u) || !pairReady(2u, 2u, 3u) || !pairReady(4u, 4u, 5u)) {
        return;
    }
    m_querySlotMask[slot] = 0u;
    const double toMs = m_timestampPeriodNs * 1e-6;
    auto deltaMs = [&](uint32_t bit, uint32_t i0, uint32_t i1) {
        const uint64_t t0 = results[i0 * 2u];
        const uint64_t t1 = results[i1 * 2u];
        if ((mask & bit) == 0u || t1 <= t0) return 0.0;
        double d = static_cast<double>(t1 - t0) * toMs;
        return (d < 10000.0) ? d : 0.0;
    };
    m_lastTimings.trainMs   = deltaMs(1u, 0u, 1u);
    m_lastTimings.inferMs   = deltaMs(2u, 2u, 3u);
    m_lastTimings.resolveMs = deltaMs(4u, 4u, 5u);
    m_lastTimings.totalMs   = m_lastTimings.trainMs + m_lastTimings.inferMs + m_lastTimings.resolveMs;
    m_lastTimings.valid     = true;
}

void NRCManager::setBackend(NrcBackend backend) {
    if (m_backend == backend) return;
    m_backend = backend;
    initFfxRadianceCacheContext();
}

const char* NRCManager::getActiveBackendName() const {
    if (m_ffxRcContext != nullptr) {
        return "AMD FSR Radiance Cache 0.9.0 (SDK Provider)";
    }
    if (m_backend == NrcBackend::FfxRadianceCache) {
        return "Stub (No Native Vulkan Radiance Cache Provider)";
    }
    return "Native Wave32 WMMA Hash-Grid MLP";
}

void NRCManager::initFfxRadianceCacheContext() {
    destroyFfxRadianceCacheContext();
    if (m_backend == NrcBackend::NativeWave32) {
        return;
    }
#if defined(PATHWAYS_HAS_FFX_SDK)
    if (!FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::RadianceCache) ||
        m_physDevice == VK_NULL_HANDLE) {
        return;
    }
    auto backendDesc = FfxSdkRuntime::makeBackendVkDesc(m_device, m_physDevice);
    ffxCreateContextDescRadianceCache createRc{};
    createRc.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_RADIANCECACHE;
    createRc.header.pNext = &backendDesc.header;
    createRc.version = FFX_RADIANCECACHE_VERSION;
    createRc.maxInferenceSampleCount = m_maxQueries;
    createRc.maxTrainingSampleCount = m_maxTrainRecords;
    createRc.flags = FFX_RADIANCE_CACHE_CONTEXT_TRY_FORCE_WMMA;

    ffxContext ctx = nullptr;
    if (ffxCreateContext(&ctx, &createRc.header, nullptr) == FFX_API_RETURN_OK && ctx != nullptr) {
        m_ffxRcContext = ctx;
    }
#endif
}

void NRCManager::destroyFfxRadianceCacheContext() {
#if defined(PATHWAYS_HAS_FFX_SDK)
    if (m_ffxRcContext != nullptr) {
        ffxDestroyContext(&m_ffxRcContext, nullptr);
        m_ffxRcContext = nullptr;
    }
#else
    m_ffxRcContext = nullptr;
#endif
}

void NRCManager::initBuffers() {
    m_maxQueries = m_width * m_height;
    m_maxTrainRecords = std::max(16384u, m_maxQueries / 16u);

    VkBufferUsageFlags queueUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    // 1. Query Queue: 80 bytes per query
    VkDeviceSize querySize = static_cast<VkDeviceSize>(m_maxQueries) * sizeof(NRCQuery);
    m_queryQueue = std::make_unique<Buffer>(m_allocator, querySize, queueUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 2. Training Queue: 128 bytes per record (with self-training tail vertex)
    VkDeviceSize trainSize = static_cast<VkDeviceSize>(m_maxTrainRecords) * sizeof(NRCTrainingRecord);
    m_trainQueue = std::make_unique<Buffer>(m_allocator, trainSize, queueUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 3. Queue Counters: 256 bytes (Device-Local VRAM for fast atomicAdd & Indirect Dispatch)
    m_counters = std::make_unique<Buffer>(m_allocator, 256, queueUsage | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                                          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 4. Weights buffer: 9360 * 2 bytes = 18,720 bytes (aligned to 19,200 bytes in Device-Local VRAM)
    VkDeviceSize weightsSize = 19200;
    m_weights = std::make_unique<Buffer>(m_allocator, weightsSize, queueUsage,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_inferWeights = std::make_unique<Buffer>(m_allocator, weightsSize, queueUsage,
                                              VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 5. Adam Momentum + FP32 Master Weights buffer: 3 * 9360 * sizeof(float) = 112,320 bytes (Device-Local VRAM)
    VkDeviceSize momentumSize = 3ull * 9360ull * sizeof(float);
    m_weightMomentum = std::make_unique<Buffer>(m_allocator, momentumSize, queueUsage,
                                                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 5b. Multi-Resolution Hash Grid (262,144 x f16vec2 = 1 MiB) + FP32 Adam State (m, v, master = 6 MiB)
    constexpr VkDeviceSize kHashEntries = 262144ull;
    m_hashGrid = std::make_unique<Buffer>(m_allocator, kHashEntries * 4ull, queueUsage,
                                          VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_inferHashGrid = std::make_unique<Buffer>(m_allocator, kHashEntries * 4ull, queueUsage,
                                               VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_hashGridState = std::make_unique<Buffer>(m_allocator, 3ull * kHashEntries * 8ull, queueUsage,
                                               VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 5c. Multi-WG NRC training gradient reduction buffer:
    // retiredWgs+pad(16B) + dWFixed[9360](37,440B) + wgHashCount[32](128B) + wgHashKey[4096](16,384B) + wgHashGrad[4096](32,768B)
    constexpr VkDeviceSize kGradAccumBytes = 16ull + 9360ull * 4ull + (4ull * 8ull) * 4ull + (4ull * 8ull * 128ull) * (4ull + 8ull);
    m_trainGradAccum = std::make_unique<Buffer>(m_allocator, kGradAccumBytes, queueUsage,
                                                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // 6. Atomic Accumulation Buffer: 6 channels (diffuse RGB + specular RGB) * width * height * sizeof(uint32_t) bytes in Device-Local VRAM
    VkDeviceSize atomicAccumSize = static_cast<VkDeviceSize>(m_width) * m_height * 6ull * sizeof(uint32_t);
    m_atomicAccumBuffer = std::make_unique<Buffer>(m_allocator, atomicAccumSize, queueUsage,
                                                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_atomicAccumNeedsClear = true;

    // 7. 1x1 RGBA16F / RG32UI fallback storage images for optional resolve bindings 2..8
    if (!m_dummyStorageImage) {
        m_dummyStorageImage = std::make_unique<Image>(
            m_device, m_allocator, 1, 1,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
    if (!m_dummyRg32uiImage) {
        m_dummyRg32uiImage = std::make_unique<Image>(
            m_device, m_allocator, 1, 1,
            VK_FORMAT_R32G32B32A32_UINT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
    }
}

void NRCManager::initWeights() {
    m_adamStep = 0;
    std::mt19937 rng(42);
    std::normal_distribution<float> weightDist(0.0f, std::sqrt(2.0f / 64.0f)); // Kaiming He normal

    m_initialWeights.assign(19200 / sizeof(uint16_t), 0u);
    m_initialMasterWeights.assign(9360, 0.0f);
    uint16_t* pWeights = m_initialWeights.data();

    auto setParam = [&](size_t idx, float val) {
        m_initialMasterWeights[idx] = val;
        pWeights[idx] = glm::packHalf1x16(val);
    };

    // Layer 0: 64 x 64 weights
    for (size_t i = 0; i < 4096; ++i) {
        setParam(i, weightDist(rng));
    }
    // Layer 0: 64 biases
    for (size_t i = 0; i < 64; ++i) {
        setParam(4096 + i, 0.0f);
    }
    // Layer 1: 64 x 64 weights
    for (size_t i = 0; i < 4096; ++i) {
        setParam(4160 + i, weightDist(rng));
    }
    // Layer 1: 64 biases
    for (size_t i = 0; i < 64; ++i) {
        setParam(8256 + i, 0.0f);
    }
    // Layer 2: 64 x 16 weights (scaled by 0.02 so initial predictions start near 0 without frame-1 blotches)
    for (size_t i = 0; i < 1024; ++i) {
        setParam(8320 + i, weightDist(rng) * 0.02f);
    }
    // Layer 2: 16 biases (small positive RGB prior accelerates warm-start convergence)
    for (size_t i = 0; i < 16; ++i) {
        setParam(9344 + i, (i < 3) ? 0.02f : 0.0f);
    }

    m_needsGpuInit = true;
    m_inferSnapshotDirty = false;
}

void NRCManager::createDescriptorSetLayouts() {
    // Inference Layout: AtomicBuffer(0), QueryQueue(1), Weights(2), Counters(3), HashGrid(4)
    std::vector<VkDescriptorSetLayoutBinding> inferBindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo inferLayoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    inferLayoutInfo.bindingCount = static_cast<uint32_t>(inferBindings.size());
    inferLayoutInfo.pBindings = inferBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &inferLayoutInfo, nullptr, &m_inferDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create inference descriptor set layout!");
    }

    // Training Layout: TrainQueue(0), Weights(1), Momentum(2), Counters(3), HashGrid(4), HashGridState(5), TrainGradAccum(6)
    std::vector<VkDescriptorSetLayoutBinding> trainBindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo trainLayoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    trainLayoutInfo.bindingCount = static_cast<uint32_t>(trainBindings.size());
    trainLayoutInfo.pBindings = trainBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &trainLayoutInfo, nullptr, &m_trainDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create training descriptor set layout!");
    }

    // Resolve Layout: uAccumImage(0), AtomicBuffer(1), uMlDiffuseImage(2), uMlSpecularImage(3),
    // uMlAlbedoRoughnessImage(4), uMlSpecAlbedoImage(5), uIndirectDiffuseImage(6), uIndirectSpecularImage(7),
    // uMlIrradianceImage(8)
    std::vector<VkDescriptorSetLayoutBinding> resolveBindings = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr }
    };
    VkDescriptorSetLayoutCreateInfo resolveLayoutInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    resolveLayoutInfo.bindingCount = static_cast<uint32_t>(resolveBindings.size());
    resolveLayoutInfo.pBindings = resolveBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &resolveLayoutInfo, nullptr, &m_resolveDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create resolve descriptor set layout!");
    }
}

void NRCManager::allocateDescriptorSets() {
    std::vector<VkDescriptorPoolSize> poolSizes = {
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 24 },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 20 }
    };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 4;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descriptorPool) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create descriptor pool!");
    }

    VkDescriptorSetAllocateInfo allocInfer{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfer.descriptorPool = m_descriptorPool;
    allocInfer.descriptorSetCount = 1;
    allocInfer.pSetLayouts = &m_inferDescLayout;
    if (vkAllocateDescriptorSets(m_device, &allocInfer, &m_inferDescSet) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to allocate inference descriptor set!");
    }

    VkDescriptorSetAllocateInfo allocTrain{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocTrain.descriptorPool = m_descriptorPool;
    allocTrain.descriptorSetCount = 1;
    allocTrain.pSetLayouts = &m_trainDescLayout;
    if (vkAllocateDescriptorSets(m_device, &allocTrain, &m_trainDescSet) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to allocate training descriptor set!");
    }

    std::array<VkDescriptorSetLayout, 2> resolveLayouts = { m_resolveDescLayout, m_resolveDescLayout };
    VkDescriptorSetAllocateInfo allocResolve{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocResolve.descriptorPool = m_descriptorPool;
    allocResolve.descriptorSetCount = 2;
    allocResolve.pSetLayouts = resolveLayouts.data();
    if (vkAllocateDescriptorSets(m_device, &allocResolve, m_resolveDescSets.data()) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to allocate resolve descriptor sets!");
    }

    // Write persistent buffer bindings for inference descriptor set (0: AtomicBuffer, 2: inferWeights, 4: inferHashGrid)
    VkDescriptorBufferInfo atomicAccumInfo{ m_atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo queryQueueInfo{ m_queryQueue->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo weightsInfo{ m_weights->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo inferWeightsInfo{ m_inferWeights->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo countersInfo{ m_counters->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo hashGridInfo{ m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo inferHashGridInfo{ m_inferHashGrid->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo hashStateInfo{ m_hashGridState->getBuffer(), 0, VK_WHOLE_SIZE };

    std::vector<VkWriteDescriptorSet> inferWrites = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &queryQueueInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inferWeightsInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countersInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inferHashGridInfo, nullptr }
    };
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(inferWrites.size()), inferWrites.data(), 0, nullptr);

    // Write persistent buffer bindings for training descriptor set
    VkDescriptorBufferInfo trainQueueInfo{ m_trainQueue->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo momInfo{ m_weightMomentum->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo gradAccumInfo{ m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE };

    std::vector<VkWriteDescriptorSet> trainWrites = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &trainQueueInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &weightsInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &momInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countersInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hashGridInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hashStateInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gradAccumInfo, nullptr }
    };
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(trainWrites.size()), trainWrites.data(), 0, nullptr);

    // Write persistent buffer binding for resolve descriptor sets (binding 1: AtomicBuffer)
    std::array<VkWriteDescriptorSet, 2> resolveBufWrites = {{
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr }
    }};
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(resolveBufWrites.size()), resolveBufWrites.data(), 0, nullptr);

    if (m_dummyStorageImage) {
        updateDescriptors(m_dummyStorageImage->getImageView());
    }
}

void NRCManager::updateDescriptors(VkImageView accumImageView,
                                   VkImageView mlDiffuseImageView,
                                   VkImageView mlSpecularImageView,
                                   VkImageView mlAlbedoRoughnessView,
                                   VkImageView mlSpecAlbedoView,
                                   VkImageView mlIndirectDiffuseView,
                                   VkImageView mlIndirectSpecularView,
                                   VkImageView mlIrradianceView) {
    updateDescriptors(0, accumImageView, mlDiffuseImageView, mlSpecularImageView,
                      mlAlbedoRoughnessView, mlSpecAlbedoView,
                      mlIndirectDiffuseView, mlIndirectSpecularView,
                      mlIrradianceView);
    updateDescriptors(1, accumImageView, mlDiffuseImageView, mlSpecularImageView,
                      mlAlbedoRoughnessView, mlSpecAlbedoView,
                      mlIndirectDiffuseView, mlIndirectSpecularView,
                      mlIrradianceView);
}

void NRCManager::updateDescriptors(uint32_t slot, VkImageView accumImageView,
                                   VkImageView mlDiffuseImageView,
                                   VkImageView mlSpecularImageView,
                                   VkImageView mlAlbedoRoughnessView,
                                   VkImageView mlSpecAlbedoView,
                                   VkImageView mlIndirectDiffuseView,
                                   VkImageView mlIndirectSpecularView,
                                   VkImageView mlIrradianceView) {
    if (accumImageView == VK_NULL_HANDLE || !m_atomicAccumBuffer || slot >= m_resolveDescSets.size()) return;
    VkImageView dummyView = m_dummyStorageImage ? m_dummyStorageImage->getImageView() : VK_NULL_HANDLE;
    VkImageView dummyRg32uiView = m_dummyRg32uiImage ? m_dummyRg32uiImage->getImageView() : VK_NULL_HANDLE;
    auto orDummy = [dummyView](VkImageView view) {
        return (view != VK_NULL_HANDLE) ? view : dummyView;
    };
    VkImageView irrView = (mlIrradianceView != VK_NULL_HANDLE) ? mlIrradianceView : dummyRg32uiView;

    VkDescriptorImageInfo imageInfo{ VK_NULL_HANDLE, accumImageView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlDiffInfo{ VK_NULL_HANDLE, orDummy(mlDiffuseImageView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlSpecInfo{ VK_NULL_HANDLE, orDummy(mlSpecularImageView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlArInfo{ VK_NULL_HANDLE, orDummy(mlAlbedoRoughnessView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlSaInfo{ VK_NULL_HANDLE, orDummy(mlSpecAlbedoView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlIndDiffInfo{ VK_NULL_HANDLE, orDummy(mlIndirectDiffuseView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlIndSpecInfo{ VK_NULL_HANDLE, orDummy(mlIndirectSpecularView), VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorImageInfo mlIrrInfo{ VK_NULL_HANDLE, irrView, VK_IMAGE_LAYOUT_GENERAL };
    VkDescriptorBufferInfo atomicAccumInfo{ m_atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE };

    std::vector<VkWriteDescriptorSet> writes = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imageInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlDiffInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlSpecInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlArInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlSaInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlIndDiffInfo, nullptr, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 7, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlIndSpecInfo, nullptr, nullptr }
    };
    if (irrView != VK_NULL_HANDLE) {
        writes.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[slot], 8, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mlIrrInfo, nullptr, nullptr });
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

VkShaderModule NRCManager::createShaderModule(const std::vector<char>& code) {
    VkShaderModuleCreateInfo createInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    createInfo.codeSize = code.size();
    createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &createInfo, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create shader module!");
    }
    return mod;
}

void NRCManager::createPipelines(const std::vector<char>& inferSpv, const std::vector<char>& trainSpv, const std::vector<char>& resolveSpv) {
    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = sizeof(uint32_t) * 4 + sizeof(float) * 8; // 48 bytes

    // Inference Pipeline (set 0 = infer descriptors, set 1 = direct-resolve storage images)
    std::array<VkDescriptorSetLayout, 2> inferSetLayouts = { m_inferDescLayout, m_resolveDescLayout };
    VkPipelineLayoutCreateInfo inferLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    inferLayoutInfo.setLayoutCount = static_cast<uint32_t>(inferSetLayouts.size());
    inferLayoutInfo.pSetLayouts = inferSetLayouts.data();
    inferLayoutInfo.pushConstantRangeCount = 1;
    inferLayoutInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &inferLayoutInfo, nullptr, &m_inferPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create inference pipeline layout!");
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupSize32{};
    subgroupSize32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    subgroupSize32.requiredSubgroupSize = 32;

    VkShaderModule inferMod = createShaderModule(inferSpv);
    VkComputePipelineCreateInfo inferPipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    inferPipeInfo.layout = m_inferPipelineLayout;
    inferPipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    inferPipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    inferPipeInfo.stage.module = inferMod;
    inferPipeInfo.stage.pName = "main";
    inferPipeInfo.stage.pNext = &subgroupSize32;
    if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &inferPipeInfo, nullptr, &m_inferPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, inferMod, nullptr);
        throw std::runtime_error("NRCManager: Failed to create inference compute pipeline!");
    }
    vkDestroyShaderModule(m_device, inferMod, nullptr);

    // Training Pipeline (64-byte push constants for multi-step bias-corrected Adam)
    VkPushConstantRange trainPcRange{};
    trainPcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    trainPcRange.offset = 0;
    trainPcRange.size = sizeof(uint32_t) * 8 + sizeof(float) * 8; // 64 bytes

    VkPipelineLayoutCreateInfo trainLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    trainLayoutInfo.setLayoutCount = 1;
    trainLayoutInfo.pSetLayouts = &m_trainDescLayout;
    trainLayoutInfo.pushConstantRangeCount = 1;
    trainLayoutInfo.pPushConstantRanges = &trainPcRange;
    if (vkCreatePipelineLayout(m_device, &trainLayoutInfo, nullptr, &m_trainPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("NRCManager: Failed to create training pipeline layout!");
    }

    VkShaderModule trainMod = createShaderModule(trainSpv);
    VkComputePipelineCreateInfo trainPipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    trainPipeInfo.layout = m_trainPipelineLayout;
    trainPipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    trainPipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    trainPipeInfo.stage.module = trainMod;
    trainPipeInfo.stage.pName = "main";
    trainPipeInfo.stage.pNext = &subgroupSize32;
    if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &trainPipeInfo, nullptr, &m_trainPipeline) != VK_SUCCESS) {
        vkDestroyShaderModule(m_device, trainMod, nullptr);
        throw std::runtime_error("NRCManager: Failed to create training compute pipeline!");
    }
    vkDestroyShaderModule(m_device, trainMod, nullptr);

    // Resolve Pipeline (CRIT-05)
    if (!resolveSpv.empty()) {
        VkPushConstantRange resPcRange{};
        resPcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        resPcRange.offset = 0;
        resPcRange.size = sizeof(uint32_t) * 4; // width, height, captureMlData, pad (16 bytes)

        VkPipelineLayoutCreateInfo resLayoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
        resLayoutInfo.setLayoutCount = 1;
        resLayoutInfo.pSetLayouts = &m_resolveDescLayout;
        resLayoutInfo.pushConstantRangeCount = 1;
        resLayoutInfo.pPushConstantRanges = &resPcRange;
        if (vkCreatePipelineLayout(m_device, &resLayoutInfo, nullptr, &m_resolvePipelineLayout) != VK_SUCCESS) {
            throw std::runtime_error("NRCManager: Failed to create resolve pipeline layout!");
        }

        VkShaderModule resMod = createShaderModule(resolveSpv);
        VkComputePipelineCreateInfo resPipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
        resPipeInfo.layout = m_resolvePipelineLayout;
        resPipeInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        resPipeInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        resPipeInfo.stage.module = resMod;
        resPipeInfo.stage.pName = "main";
        resPipeInfo.stage.pNext = &subgroupSize32;
        if (vkCreateComputePipelines(m_device, m_pipelineCache, 1, &resPipeInfo, nullptr, &m_resolvePipeline) != VK_SUCCESS) {
            vkDestroyShaderModule(m_device, resMod, nullptr);
            throw std::runtime_error("NRCManager: Failed to create resolve compute pipeline!");
        }
        vkDestroyShaderModule(m_device, resMod, nullptr);
    }
}

void NRCManager::resize(uint32_t width, uint32_t height) {
    if (m_width == width && m_height == height) return;
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
    }
    Logger::info("NRCManager resized: updating cache resolution to {}x{}", width, height);
    m_width = width;
    m_height = height;
    initBuffers();
    initWeights();

    // Re-bind updated buffer handles to persistent descriptor sets
    VkDescriptorBufferInfo atomicAccumInfo{ m_atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo queryQueueInfo{ m_queryQueue->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo weightsInfo{ m_weights->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo inferWeightsInfo{ m_inferWeights->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo countersInfo{ m_counters->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo trainQueueInfo{ m_trainQueue->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo momInfo{ m_weightMomentum->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo hashGridInfo{ m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo inferHashGridInfo{ m_inferHashGrid->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo hashStateInfo{ m_hashGridState->getBuffer(), 0, VK_WHOLE_SIZE };
    VkDescriptorBufferInfo gradAccumInfo{ m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE };

    std::vector<VkWriteDescriptorSet> writes = {
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &queryQueueInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inferWeightsInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countersInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_inferDescSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &inferHashGridInfo, nullptr },

        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &trainQueueInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &weightsInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &momInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &countersInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hashGridInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hashStateInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_trainDescSet, 6, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gradAccumInfo, nullptr },

        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[0], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_resolveDescSets[1], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &atomicAccumInfo, nullptr }
    };
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

static void ensureAtomicAccumCleared(VkCommandBuffer cmd, Buffer* atomicAccumBuffer, bool& needsClear) {
    if (!needsClear || !atomicAccumBuffer) return;
    vkCmdFillBuffer(cmd, atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE, 0);
    VkBufferMemoryBarrier2 clearBar{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE
    };
    VkDependencyInfo clearDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    clearDep.bufferMemoryBarrierCount = 1;
    clearDep.pBufferMemoryBarriers = &clearBar;
    vkCmdPipelineBarrier2(cmd, &clearDep);
    needsClear = false;
}

void NRCManager::syncInferenceSnapshot(VkCommandBuffer cmd) {
    if (!m_inferSnapshotDirty || !m_weights || !m_inferWeights || !m_hashGrid || !m_inferHashGrid) return;
    VkBufferCopy wCopy{ 0, 0, 19200 };
    vkCmdCopyBuffer(cmd, m_weights->getBuffer(), m_inferWeights->getBuffer(), 1, &wCopy);
    VkBufferCopy hCopy{ 0, 0, 262144ull * 4ull };
    vkCmdCopyBuffer(cmd, m_hashGrid->getBuffer(), m_inferHashGrid->getBuffer(), 1, &hCopy);

    std::array<VkBufferMemoryBarrier2, 2> copyBars = {
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_inferWeights->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_inferHashGrid->getBuffer(), 0, VK_WHOLE_SIZE
        }
    };
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.bufferMemoryBarrierCount = static_cast<uint32_t>(copyBars.size());
    dep.pBufferMemoryBarriers = copyBars.data();
    vkCmdPipelineBarrier2(cmd, &dep);
    m_inferSnapshotDirty = false;
}

void NRCManager::resetCounters(VkCommandBuffer cmd) {
    if (m_needsGpuInit) {
        if (!m_initialWeights.empty()) {
            vkCmdUpdateBuffer(cmd, m_weights->getBuffer(), 0,
                              m_initialWeights.size() * sizeof(uint16_t),
                              m_initialWeights.data());
            vkCmdUpdateBuffer(cmd, m_inferWeights->getBuffer(), 0,
                              m_initialWeights.size() * sizeof(uint16_t),
                              m_initialWeights.data());
        }
        const VkDeviceSize adamStateBytes = 2ull * 9360ull * sizeof(float);
        vkCmdFillBuffer(cmd, m_weightMomentum->getBuffer(), 0, adamStateBytes, 0);
        if (!m_initialMasterWeights.empty()) {
            vkCmdUpdateBuffer(cmd, m_weightMomentum->getBuffer(), adamStateBytes,
                              m_initialMasterWeights.size() * sizeof(float),
                              m_initialMasterWeights.data());
        }
        vkCmdFillBuffer(cmd, m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, m_inferHashGrid->getBuffer(), 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, m_hashGridState->getBuffer(), 0, VK_WHOLE_SIZE, 0);
        vkCmdFillBuffer(cmd, m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE, 0);
        m_needsGpuInit = false;
        m_inferSnapshotDirty = false;
    } else if (m_inferSnapshotDirty) {
        VkBufferCopy wCopy{ 0, 0, 19200 };
        vkCmdCopyBuffer(cmd, m_weights->getBuffer(), m_inferWeights->getBuffer(), 1, &wCopy);
        VkBufferCopy hCopy{ 0, 0, 262144ull * 4ull };
        vkCmdCopyBuffer(cmd, m_hashGrid->getBuffer(), m_inferHashGrid->getBuffer(), 1, &hCopy);
        m_inferSnapshotDirty = false;
    }

    if (m_dummyStorageImage && m_dummyStorageImage->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
        m_dummyStorageImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        VkClearColorValue zeroClear{};
        VkImageSubresourceRange clrRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cmd, m_dummyStorageImage->getImage(), VK_IMAGE_LAYOUT_GENERAL, &zeroClear, 1, &clrRange);
    }
    if (m_dummyRg32uiImage && m_dummyRg32uiImage->getLayout() != VK_IMAGE_LAYOUT_GENERAL) {
        m_dummyRg32uiImage->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        VkClearColorValue zeroUintClear{};
        VkImageSubresourceRange clrRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        vkCmdClearColorImage(cmd, m_dummyRg32uiImage->getImage(), VK_IMAGE_LAYOUT_GENERAL, &zeroUintClear, 1, &clrRange);
    }

    // Initialize NRCCountersBuffer + VkDispatchIndirectCommand at offset 8:
    // [0]=queryCount(0), [1]=trainCount(0), [2]=dispatchX(0), [3]=dispatchY(1), [4]=dispatchZ(1)
    const uint32_t initCounters[8] = { 0u, 0u, 0u, 1u, 1u, 0u, 0u, 0u };
    vkCmdUpdateBuffer(cmd, m_counters->getBuffer(), 0, sizeof(initCounters), initCounters);

    VkMemoryBarrier2 transferBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    transferBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT;
    transferBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    transferBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    transferBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                    VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;

    VkDependencyInfo depInfo{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    depInfo.memoryBarrierCount = 1;
    depInfo.pMemoryBarriers = &transferBarrier;
    vkCmdPipelineBarrier2(cmd, &depInfo);
}

void NRCManager::recordInference(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                glm::vec3 worldMin, glm::vec3 worldMax, uint32_t queryCountOverride,
                                uint32_t frameSlot, uint32_t captureMlData, float maxRadiance)
{
    if (!m_initialized || m_inferPipeline == VK_NULL_HANDLE) return;

    syncInferenceSnapshot(cmd);
    ensureAtomicAccumCleared(cmd, m_atomicAccumBuffer.get(), m_atomicAccumNeedsClear);

    // Buffer memory barrier: Wavefront writes query queue & indirect dispatch count -> Inference reads
    std::array<VkBufferMemoryBarrier2, 2> inBarriers = {
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_queryQueue->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_counters->getBuffer(), 0, 256
        }
    };
    VkDependencyInfo inDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    inDep.bufferMemoryBarrierCount = static_cast<uint32_t>(inBarriers.size());
    inDep.pBufferMemoryBarriers = inBarriers.data();
    vkCmdPipelineBarrier2(cmd, &inDep);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_inferPipeline);
    std::array<VkDescriptorSet, 2> inferSets = { m_inferDescSet, m_resolveDescSets[frameSlot % 2u] };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_inferPipelineLayout, 0,
                            static_cast<uint32_t>(inferSets.size()), inferSets.data(), 0, nullptr);

    glm::vec3 extent = worldMax - worldMin;
    glm::vec3 invExtent = glm::vec3(
        extent.x > 1e-4f ? 1.0f / extent.x : 1.0f,
        extent.y > 1e-4f ? 1.0f / extent.y : 1.0f,
        extent.z > 1e-4f ? 1.0f / extent.z : 1.0f
    );

    uint32_t queryCount = queryCountOverride > 0 ? queryCountOverride : m_maxQueries;

    struct InferPushConstants {
        uint32_t width;
        uint32_t height;
        uint32_t queryCount;
        float maxRadiance;
        glm::vec4 worldMin;
        glm::vec4 invWorldExtent;
    } pc;
    pc.width = width;
    pc.height = height;
    pc.queryCount = queryCount;
    pc.maxRadiance = (maxRadiance > 0.0f) ? maxRadiance : 10.0f;
    uint32_t resolveFlags = (captureMlData & 0xFFu);
    float resolveFlagsFloat = 0.0f;
    std::memcpy(&resolveFlagsFloat, &resolveFlags, sizeof(resolveFlagsFloat));
    pc.worldMin = glm::vec4(worldMin, (captureMlData != 0u) ? 1.0f : 0.0f);
    pc.invWorldExtent = glm::vec4(invExtent, resolveFlagsFloat);

    vkCmdPushConstants(cmd, m_inferPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    // Each workgroup handles 4 Wave32 subgroups = 64 queries.
    // Use GPU-driven vkCmdDispatchIndirect (offset 8 = NRCCountersBuffer::dispatchX) so only active query batches run.
    if (queryCountOverride > 0) {
        uint32_t dispatchCount = (queryCountOverride + 63u) / 64u;
        vkCmdDispatch(cmd, dispatchCount, 1, 1);
    } else {
        vkCmdDispatchIndirect(cmd, m_counters->getBuffer(), 8);
    }

    // Barrier: Inference writes atomic buffer -> Resolve reads and resets atomic buffer (CRIT-05)
    VkBufferMemoryBarrier2 inferToResolveBarrier{
        VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
        m_atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE
    };
    VkDependencyInfo inferToResolveDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    inferToResolveDep.bufferMemoryBarrierCount = 1;
    inferToResolveDep.pBufferMemoryBarriers = &inferToResolveBarrier;
    vkCmdPipelineBarrier2(cmd, &inferToResolveDep);

    // Resolve: Single-thread-per-pixel atomic buffer -> uAccumImage & uMlDiffuseImage (CRIT-05)
    if (m_resolvePipeline != VK_NULL_HANDLE) {
        uint32_t slot = frameSlot % 2u;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipelineLayout, 0, 1, &m_resolveDescSets[slot], 0, nullptr);

        struct ResolvePushConstants {
            uint32_t width;
            uint32_t height;
            uint32_t captureMlData;
            uint32_t pad;
        } rpc{ width, height, captureMlData, 0u };
        vkCmdPushConstants(cmd, m_resolvePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
        vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1);
    }

    // Barrier: Resolve writes uAccumImage / uMlDiffuseImage -> downstream tonemapping / denoiser reads
    // Also orders m_inferWeights/m_inferHashGrid reads before any subsequent snapshot copy.
    VkMemoryBarrier2 outBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    outBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    outBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    outBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    outBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                               VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo outDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    outDep.memoryBarrierCount = 1;
    outDep.pMemoryBarriers = &outBarrier;
    vkCmdPipelineBarrier2(cmd, &outDep);
}

void NRCManager::recordTraining(VkCommandBuffer cmd, uint32_t frameIndex,
                               glm::vec3 worldMin, glm::vec3 worldMax, float learningRate,
                               uint32_t batchSize)
{
    if (!m_initialized || m_trainPipeline == VK_NULL_HANDLE) return;

    // Buffer memory barrier: Wavefront writes train records -> Training reads train records,
    // and prior Inference reads weights -> Training updates weights (WAR + WAW syncval).
    std::array<VkBufferMemoryBarrier2, 4> inBarriers = {
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_trainQueue->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_counters->getBuffer(), 0, 256
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_weights->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE
        }
    };
    VkDependencyInfo inDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    inDep.bufferMemoryBarrierCount = static_cast<uint32_t>(inBarriers.size());
    inDep.pBufferMemoryBarriers = inBarriers.data();
    vkCmdPipelineBarrier2(cmd, &inDep);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_trainPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_trainPipelineLayout, 0, 1, &m_trainDescSet, 0, nullptr);

    glm::vec3 extent = worldMax - worldMin;
    glm::vec3 invExtent = glm::vec3(
        extent.x > 1e-4f ? 1.0f / extent.x : 1.0f,
        extent.y > 1e-4f ? 1.0f / extent.y : 1.0f,
        extent.z > 1e-4f ? 1.0f / extent.z : 1.0f
    );

    const uint32_t numSteps = (batchSize > 0u) ? std::clamp((batchSize + 127u) / 128u, 1u, 8u) : 0u;

    struct TrainPushConstants {
        uint32_t trainCount;
        uint32_t batchSize;
        float learningRate;
        uint32_t frameIndex;
        uint32_t adamStepBase;
        uint32_t numSteps;
        uint32_t pad0;
        uint32_t pad1;
        glm::vec4 worldMin;
        glm::vec4 invWorldExtent;
    } pc;
    pc.trainCount = m_maxTrainRecords;
    pc.batchSize = batchSize;
    pc.learningRate = learningRate;
    pc.frameIndex = frameIndex;
    pc.pad1 = 0u;
    pc.worldMin = glm::vec4(worldMin, 0.0f);
    pc.invWorldExtent = glm::vec4(invExtent, 0.0f);

    // K = 4 workgroups x 32 samples/WG = 128 samples per step.
    if (numSteps > 0u && m_maxTrainRecords > 0u) {
        for (uint32_t stepIdx = 0u; stepIdx < numSteps; ++stepIdx) {
            if (stepIdx > 0u) {
                std::array<VkBufferMemoryBarrier2, 5> stepBars = {
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_weights->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_weightMomentum->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_hashGridState->getBuffer(), 0, VK_WHOLE_SIZE }
                };
                VkDependencyInfo stepDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                stepDep.bufferMemoryBarrierCount = static_cast<uint32_t>(stepBars.size());
                stepDep.pBufferMemoryBarriers = stepBars.data();
                vkCmdPipelineBarrier2(cmd, &stepDep);
            }
            pc.adamStepBase = m_adamStep + stepIdx;
            pc.numSteps = 1u;
            pc.pad0 = stepIdx;
            vkCmdPushConstants(cmd, m_trainPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cmd, 4u, 1u, 1u);
        }
        m_adamStep += numSteps;
        m_inferSnapshotDirty = true;
    }

    // Barrier: Training updates weights & hash grid -> next frame inference snapshot copy or direct read
    std::array<VkBufferMemoryBarrier2, 3> outBarriers = {
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_weights->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE
        }
    };
    VkDependencyInfo outDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    outDep.bufferMemoryBarrierCount = static_cast<uint32_t>(outBarriers.size());
    outDep.pBufferMemoryBarriers = outBarriers.data();
    vkCmdPipelineBarrier2(cmd, &outDep);
}

void NRCManager::recordInferenceAndTraining(VkCommandBuffer cmd, uint32_t width, uint32_t height,
                                            glm::vec3 worldMin, glm::vec3 worldMax,
                                            uint32_t queryCountOverride, uint32_t frameSlot,
                                            uint32_t captureMlData, float maxRadiance,
                                            uint32_t frameIndex, float learningRate,
                                            uint32_t batchSize, bool singleQueryPerPixel)
{
    if (!m_initialized || m_inferPipeline == VK_NULL_HANDLE) return;

    syncInferenceSnapshot(cmd);

    const bool useDirectResolve = singleQueryPerPixel && (queryCountOverride == 0u);
    if (!useDirectResolve) {
        ensureAtomicAccumCleared(cmd, m_atomicAccumBuffer.get(), m_atomicAccumNeedsClear);
    }

    // Wait for Wavefront shader writes to queryQueue, trainQueue, and counters.
    std::array<VkBufferMemoryBarrier2, 3> preNrcBarriers = {
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_queryQueue->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_trainQueue->getBuffer(), 0, VK_WHOLE_SIZE
        },
        VkBufferMemoryBarrier2{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_counters->getBuffer(), 0, 256
        }
    };
    VkDependencyInfo preNrcDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preNrcDep.bufferMemoryBarrierCount = static_cast<uint32_t>(preNrcBarriers.size());
    preNrcDep.pBufferMemoryBarriers = preNrcBarriers.data();
    vkCmdPipelineBarrier2(cmd, &preNrcDep);

    glm::vec3 extent = worldMax - worldMin;
    glm::vec3 invExtent = glm::vec3(
        extent.x > 1e-4f ? 1.0f / extent.x : 1.0f,
        extent.y > 1e-4f ? 1.0f / extent.y : 1.0f,
        extent.z > 1e-4f ? 1.0f / extent.z : 1.0f
    );

    // 1. Dispatch 4-WG Parallel Training FIRST (reads live weights & accumulates gradients into m_trainGradAccum
    //    while m_inferPipeline reads frozen snapshot m_inferWeights / m_inferHashGrid; zero WAR hazard).
    const uint32_t qSlot = frameSlot % MAX_QUERY_SLOTS;
    const uint32_t qBase = qSlot * QUERIES_PER_SLOT;
    uint32_t qMask = 0u;
    if (m_queryPool != VK_NULL_HANDLE) {
        collectQueryResultsForSlot(qSlot, false);
        vkCmdResetQueryPool(cmd, m_queryPool, qBase, QUERIES_PER_SLOT);
    }

    const uint32_t numSteps = (batchSize > 0u) ? std::clamp((batchSize + 127u) / 128u, 1u, 8u) : 0u;
    if (m_trainPipeline != VK_NULL_HANDLE && numSteps > 0u && m_maxTrainRecords > 0u) {
        ScopedGpuDebugLabel lblTrain(cmd, "NRC::Train", 0.90f, 0.55f, 0.20f);
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 0u);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_trainPipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_trainPipelineLayout, 0, 1, &m_trainDescSet, 0, nullptr);

        struct TrainPushConstants {
            uint32_t trainCount;
            uint32_t batchSize;
            float learningRate;
            uint32_t frameIndex;
            uint32_t adamStepBase;
            uint32_t numSteps;
            uint32_t pad0;
            uint32_t pad1;
            glm::vec4 worldMin;
            glm::vec4 invWorldExtent;
        } tpc;
        tpc.trainCount = m_maxTrainRecords;
        tpc.batchSize = batchSize;
        tpc.learningRate = learningRate;
        tpc.frameIndex = frameIndex;
        tpc.pad1 = 0u;
        tpc.worldMin = glm::vec4(worldMin, 0.0f);
        tpc.invWorldExtent = glm::vec4(invExtent, 0.0f);

        for (uint32_t stepIdx = 0u; stepIdx < numSteps; ++stepIdx) {
            if (stepIdx > 0u) {
                std::array<VkBufferMemoryBarrier2, 5> stepBars = {
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_trainGradAccum->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_weights->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_weightMomentum->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_hashGrid->getBuffer(), 0, VK_WHOLE_SIZE },
                    VkBufferMemoryBarrier2{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, m_hashGridState->getBuffer(), 0, VK_WHOLE_SIZE }
                };
                VkDependencyInfo stepDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                stepDep.bufferMemoryBarrierCount = static_cast<uint32_t>(stepBars.size());
                stepDep.pBufferMemoryBarriers = stepBars.data();
                vkCmdPipelineBarrier2(cmd, &stepDep);
            }
            tpc.adamStepBase = m_adamStep + stepIdx;
            tpc.numSteps = 1u;
            tpc.pad0 = stepIdx;
            vkCmdPushConstants(cmd, m_trainPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
            vkCmdDispatch(cmd, 4u, 1u, 1u);
        }
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 1u);
            qMask |= 1u;
        }
        m_adamStep += numSteps;
        m_inferSnapshotDirty = true;
    }

    // 2. Immediately (NO barrier) dispatch Inference across remaining CUs
    {
        ScopedGpuDebugLabel lblInfer(cmd, "NRC::Infer", 0.30f, 0.75f, 0.90f);
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 2u);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_inferPipeline);
        std::array<VkDescriptorSet, 2> inferSets = { m_inferDescSet, m_resolveDescSets[frameSlot % 2u] };
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_inferPipelineLayout, 0,
                                static_cast<uint32_t>(inferSets.size()), inferSets.data(), 0, nullptr);

        uint32_t resolveFlags = (useDirectResolve ? 0x80000000u : 0u) | (captureMlData & 0xFFu);
        float resolveFlagsFloat = 0.0f;
        std::memcpy(&resolveFlagsFloat, &resolveFlags, sizeof(resolveFlagsFloat));

        struct InferPushConstants {
            uint32_t width;
            uint32_t height;
            uint32_t queryCount;
            float maxRadiance;
            glm::vec4 worldMin;
            glm::vec4 invWorldExtent;
        } ipc;
        ipc.width = width;
        ipc.height = height;
        ipc.queryCount = queryCountOverride > 0 ? queryCountOverride : m_maxQueries;
        ipc.maxRadiance = (maxRadiance > 0.0f) ? maxRadiance : 10.0f;
        ipc.worldMin = glm::vec4(worldMin, (captureMlData != 0u) ? 1.0f : 0.0f);
        ipc.invWorldExtent = glm::vec4(invExtent, resolveFlagsFloat);
        vkCmdPushConstants(cmd, m_inferPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ipc), &ipc);

        if (queryCountOverride > 0) {
            uint32_t dispatchCount = (queryCountOverride + 63u) / 64u;
            vkCmdDispatch(cmd, dispatchCount, 1, 1);
        } else {
            vkCmdDispatchIndirect(cmd, m_counters->getBuffer(), 8);
        }
        if (m_queryPool != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 3u);
            qMask |= 2u;
        }
    }

    if (!useDirectResolve) {
        VkBufferMemoryBarrier2 inferToResolveBarrier{
            VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2, nullptr,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
            m_atomicAccumBuffer->getBuffer(), 0, VK_WHOLE_SIZE
        };
        VkDependencyInfo inferToResolveDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        inferToResolveDep.bufferMemoryBarrierCount = 1;
        inferToResolveDep.pBufferMemoryBarriers = &inferToResolveBarrier;
        vkCmdPipelineBarrier2(cmd, &inferToResolveDep);

        if (m_resolvePipeline != VK_NULL_HANDLE) {
            ScopedGpuDebugLabel lblResolve(cmd, "NRC::Resolve", 0.35f, 0.85f, 0.65f);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 4u);
            }
            uint32_t slot = frameSlot % 2u;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_resolvePipelineLayout, 0, 1, &m_resolveDescSets[slot], 0, nullptr);

            struct ResolvePushConstants {
                uint32_t width;
                uint32_t height;
                uint32_t captureMlData;
                uint32_t pad;
            } rpc{ width, height, captureMlData, 0u };
            vkCmdPushConstants(cmd, m_resolvePipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
            vkCmdDispatch(cmd, (width + 15u) / 16u, (height + 15u) / 16u, 1);
            if (m_queryPool != VK_NULL_HANDLE) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, qBase + 5u);
                qMask |= 4u;
            }
        }
    }
    if (m_queryPool != VK_NULL_HANDLE) {
        m_querySlotMask[qSlot] = qMask;
    }

    // Unified post-NRC barrier: makes direct/resolved image writes visible to tonemap/denoiser
    // and orders train writes & infer snapshot reads before next frame's snapshot copy.
    VkMemoryBarrier2 outBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    outBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    outBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    outBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    outBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                               VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo outDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    outDep.memoryBarrierCount = 1;
    outDep.pMemoryBarriers = &outBarrier;
    vkCmdPipelineBarrier2(cmd, &outDep);
}

} // namespace pathways
