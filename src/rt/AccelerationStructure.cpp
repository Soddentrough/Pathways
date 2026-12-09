#include "rt/AccelerationStructure.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "core/Logger.hpp"
#include <stdexcept>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <array>

namespace pathways {

namespace {

void computeSampleStats(std::vector<double> samples,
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

} // namespace

AccelerationStructure::AccelerationStructure(VkDevice device, VmaAllocator allocator)
    : m_device(device), m_allocator(allocator) {}

AccelerationStructure::~AccelerationStructure() {
    release();
}

AccelerationStructure::AccelerationStructure(AccelerationStructure&& other) noexcept {
    m_device = other.m_device;
    m_allocator = other.m_allocator;
    m_handle = other.m_handle;
    m_deviceAddress = other.m_deviceAddress;
    m_size = other.m_size;
    m_buffer = std::move(other.m_buffer);
    m_slabLease = std::move(other.m_slabLease);

    other.m_device = VK_NULL_HANDLE;
    other.m_allocator = VK_NULL_HANDLE;
    other.m_handle = VK_NULL_HANDLE;
    other.m_deviceAddress = 0;
    other.m_size = 0;
}

AccelerationStructure& AccelerationStructure::operator=(AccelerationStructure&& other) noexcept {
    if (this != &other) {
        release();
        m_device = other.m_device;
        m_allocator = other.m_allocator;
        m_handle = other.m_handle;
        m_deviceAddress = other.m_deviceAddress;
        m_size = other.m_size;
        m_buffer = std::move(other.m_buffer);
        m_slabLease = std::move(other.m_slabLease);

        other.m_device = VK_NULL_HANDLE;
        other.m_allocator = VK_NULL_HANDLE;
        other.m_handle = VK_NULL_HANDLE;
        other.m_deviceAddress = 0;
        other.m_size = 0;
    }
    return *this;
}

void AccelerationStructure::setHandle(VkAccelerationStructureKHR handle,
                                      VkDeviceAddress addr,
                                      std::shared_ptr<Buffer> buffer,
                                      VkDeviceSize size,
                                      std::shared_ptr<BlasSlabLease> slabLease) {
    release();
    m_handle = handle;
    m_deviceAddress = addr;
    m_size = (size > 0) ? size : (buffer ? buffer->getSize() : 0);
    m_buffer = std::move(buffer);
    m_slabLease = std::move(slabLease);
}

AccelerationStructure::RetiredAS AccelerationStructure::swapHandle(VkAccelerationStructureKHR handle,
                                                                   VkDeviceAddress addr,
                                                                   std::shared_ptr<Buffer> buffer,
                                                                   VkDeviceSize size,
                                                                   std::shared_ptr<BlasSlabLease> slabLease) {
    RetiredAS retired;
    retired.handle = m_handle;
    retired.buffer = std::move(m_buffer);
    retired.slabLease = std::move(m_slabLease);

    m_handle = handle;
    m_deviceAddress = addr;
    m_size = (size > 0) ? size : (buffer ? buffer->getSize() : 0);
    m_buffer = std::move(buffer);
    m_slabLease = std::move(slabLease);
    return retired;
}

void AccelerationStructure::release() {
    if (m_handle && m_device) {
        auto pfn = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(m_device, "vkDestroyAccelerationStructureKHR");
        if (pfn) {
            pfn(m_device, m_handle, nullptr);
        }
        m_handle = VK_NULL_HANDLE;
    }
    m_deviceAddress = 0;
    m_size = 0;
    m_slabLease.reset();
    m_buffer.reset();
}

AccelerationStructureManager::AccelerationStructureManager(VkDevice device, VmaAllocator allocator, VkQueue queue, uint32_t queueFamily,
                                                           std::vector<uint32_t> sharedQueueFamilies)
    : m_device(device), m_allocator(allocator), m_queue(queue), m_queueFamily(queueFamily) {

    for (uint32_t qf : sharedQueueFamilies) {
        if (qf != UINT32_MAX &&
            std::find(m_sharedQueueFamilies.begin(), m_sharedQueueFamilies.end(), qf) == m_sharedQueueFamilies.end()) {
            m_sharedQueueFamilies.push_back(qf);
        }
    }

    loadFunctionPointers();

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_queueFamily;
    vkCreateCommandPool(m_device, &poolInfo, nullptr, &m_commandPool);

    VkSemaphoreTypeCreateInfo typeInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    typeInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    typeInfo.initialValue = 0;
    VkSemaphoreCreateInfo semInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    semInfo.pNext = &typeInfo;
    if (vkCreateSemaphore(m_device, &semInfo, nullptr, &m_timelineSemaphore) != VK_SUCCESS) {
        throw std::runtime_error("AccelerationStructureManager: failed to create timeline semaphore!");
    }

    m_blasSlabPool = std::make_unique<GpuBlasSlabPool>(
        m_allocator, 32ull * 1024ull * 1024ull, m_sharedQueueFamilies);
}

AccelerationStructureManager::~AccelerationStructureManager() {
    waitAllAsyncBlasBuilds(nullptr, 0);
    for (auto& batch : m_pendingAsyncBatches) {
        if (batch.tsBuildQueryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_device, batch.tsBuildQueryPool, nullptr);
            batch.tsBuildQueryPool = VK_NULL_HANDLE;
        }
        if (batch.tsCompactQueryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(m_device, batch.tsCompactQueryPool, nullptr);
            batch.tsCompactQueryPool = VK_NULL_HANDLE;
        }
    }
    if (m_timelineSemaphore != VK_NULL_HANDLE) {
        vkDestroySemaphore(m_device, m_timelineSemaphore, nullptr);
        m_timelineSemaphore = VK_NULL_HANDLE;
    }
    if (m_commandPool) {
        vkDestroyCommandPool(m_device, m_commandPool, nullptr);
        m_commandPool = VK_NULL_HANDLE;
    }
}

void AccelerationStructureManager::loadFunctionPointers() {
    pfn_vkCreateAccelerationStructureKHR = (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(m_device, "vkCreateAccelerationStructureKHR");
    pfn_vkDestroyAccelerationStructureKHR = (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(m_device, "vkDestroyAccelerationStructureKHR");
    pfn_vkGetAccelerationStructureBuildSizesKHR = (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(m_device, "vkGetAccelerationStructureBuildSizesKHR");
    pfn_vkCmdBuildAccelerationStructuresKHR = (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(m_device, "vkCmdBuildAccelerationStructuresKHR");
    pfn_vkCmdBuildAccelerationStructuresIndirectKHR = (PFN_vkCmdBuildAccelerationStructuresIndirectKHR)vkGetDeviceProcAddr(m_device, "vkCmdBuildAccelerationStructuresIndirectKHR");
    pfn_vkGetAccelerationStructureDeviceAddressKHR = (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(m_device, "vkGetAccelerationStructureDeviceAddressKHR");
    pfn_vkCmdWriteAccelerationStructuresPropertiesKHR = (PFN_vkCmdWriteAccelerationStructuresPropertiesKHR)vkGetDeviceProcAddr(m_device, "vkCmdWriteAccelerationStructuresPropertiesKHR");
    pfn_vkCmdCopyAccelerationStructureKHR = (PFN_vkCmdCopyAccelerationStructureKHR)vkGetDeviceProcAddr(m_device, "vkCmdCopyAccelerationStructureKHR");

    if (!pfn_vkCreateAccelerationStructureKHR || !pfn_vkCmdBuildAccelerationStructuresKHR) {
        throw std::runtime_error("Failed to load Vulkan Ray Tracing KHR function pointers!");
    }
}

uint64_t AccelerationStructureManager::submitCommandBufferAsync(
    VkCommandBuffer cmd,
    VkSemaphore waitSemaphore,
    uint64_t waitValue,
    VkPipelineStageFlags2 waitStage)
{
    const uint64_t signalValue = ++m_timelineValue;

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;

    VkSemaphoreSubmitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    waitInfo.semaphore = waitSemaphore;
    waitInfo.value = waitValue;
    waitInfo.stageMask = waitStage;

    VkSemaphoreSubmitInfo sigInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    sigInfo.semaphore = m_timelineSemaphore;
    sigInfo.value = signalValue;
    sigInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    if (waitSemaphore != VK_NULL_HANDLE && waitValue > 0) {
        submitInfo.waitSemaphoreInfoCount = 1;
        submitInfo.pWaitSemaphoreInfos = &waitInfo;
    }
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    submitInfo.signalSemaphoreInfoCount = 1;
    submitInfo.pSignalSemaphoreInfos = &sigInfo;

    if (vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
        throw std::runtime_error("AccelerationStructureManager: vkQueueSubmit2 failed!");
    }
    return signalValue;
}

uint64_t AccelerationStructureManager::getCompletedTimelineValue() const {
    uint64_t val = 0;
    if (m_timelineSemaphore != VK_NULL_HANDLE) {
        vkGetSemaphoreCounterValue(m_device, m_timelineSemaphore, &val);
    }
    return val;
}

bool AccelerationStructureManager::isTimelineComplete(uint64_t value) const {
    return value == 0 || getCompletedTimelineValue() >= value;
}

void AccelerationStructureManager::waitTimeline(uint64_t value, uint64_t timeoutNs) const {
    if (value == 0 || m_timelineSemaphore == VK_NULL_HANDLE || isTimelineComplete(value)) {
        return;
    }
    VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    waitInfo.semaphoreCount = 1;
    waitInfo.pSemaphores = &m_timelineSemaphore;
    waitInfo.pValues = &value;
    vkWaitSemaphores(m_device, &waitInfo, timeoutNs);
}

void AccelerationStructureManager::submitCommandBuffer(VkCommandBuffer cmd) {
    const uint64_t ticket = submitCommandBufferAsync(cmd);
    waitTimeline(ticket);
}

void AccelerationStructureManager::populateBlasGeometry(
    const std::vector<ASGeometryInput>& geometries,
    BLASBuildPolicy policy,
    std::vector<VkAccelerationStructureGeometryKHR>& outGeoms,
    std::vector<VkAccelerationStructureBuildRangeInfoKHR>& outRanges,
    std::vector<uint32_t>& outMaxPrims,
    VkAccelerationStructureBuildGeometryInfoKHR& outBuildInfo,
    VkAccelerationStructureBuildSizesInfoKHR& outSizeInfo) const
{
    outGeoms.clear();
    outRanges.clear();
    outMaxPrims.clear();
    outGeoms.reserve(geometries.size());
    outRanges.reserve(geometries.size());
    outMaxPrims.reserve(geometries.size());

    for (const auto& g : geometries) {
        VkAccelerationStructureGeometryKHR asGeom{};
        asGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        asGeom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        asGeom.flags = g.isOpaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;

        asGeom.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        asGeom.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        asGeom.geometry.triangles.vertexData.deviceAddress = g.vertexBufferAddress;
        asGeom.geometry.triangles.vertexStride = g.vertexStride;
        asGeom.geometry.triangles.maxVertex = g.vertexCount;
        if (g.indexBufferAddress != 0) {
            asGeom.geometry.triangles.indexType = g.indexType;
            asGeom.geometry.triangles.indexData.deviceAddress = g.indexBufferAddress;
        } else {
            asGeom.geometry.triangles.indexType = VK_INDEX_TYPE_NONE_KHR;
            asGeom.geometry.triangles.indexData.deviceAddress = 0;
        }
        outGeoms.push_back(asGeom);

        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = g.triangleCount;
        range.primitiveOffset = 0;
        range.firstVertex = 0;
        range.transformOffset = 0;
        outRanges.push_back(range);

        outMaxPrims.push_back(g.triangleCount);
    }

    outBuildInfo = {};
    outBuildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    outBuildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    const VkBuildAccelerationStructureFlagsKHR staticPrefFlag =
        (m_blasBuildPref == AsBuildPreference::FastBuild)
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    outBuildInfo.flags = (policy == BLASBuildPolicy::DynamicUpdatable)
        ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)
        : (staticPrefFlag | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);
    outBuildInfo.geometryCount = static_cast<uint32_t>(outGeoms.size());
    outBuildInfo.pGeometries = outGeoms.data();

    outSizeInfo = {};
    outSizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfn_vkGetAccelerationStructureBuildSizesKHR(
        m_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &outBuildInfo, outMaxPrims.data(), &outSizeInfo
    );
}

AccelerationStructureManager::AsyncBlasBatch AccelerationStructureManager::launchBlasBatchAsync(
    const std::vector<std::vector<ASGeometryInput>>& geometriesList,
    bool createSharedTargets,
    VkSemaphore waitSemaphore,
    uint64_t waitValue)
{
    AsyncBlasBatch batch;
    const uint32_t numBlases = static_cast<uint32_t>(geometriesList.size());

    std::vector<std::vector<VkAccelerationStructureGeometryKHR>> allAsGeometries(numBlases);
    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> allAsBuildRanges(numBlases);
    std::vector<std::vector<uint32_t>> allMaxPrimitiveCounts(numBlases);
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos(numBlases);
    std::vector<VkAccelerationStructureBuildSizesInfoKHR> sizeInfos(numBlases);

    batch.initialSizes.resize(numBlases, 0);
    for (uint32_t i = 0; i < numBlases; ++i) {
        populateBlasGeometry(
            geometriesList[i], BLASBuildPolicy::StaticCompacted,
            allAsGeometries[i], allAsBuildRanges[i], allMaxPrimitiveCounts[i],
            buildInfos[i], sizeInfos[i]
        );
        batch.initialSizes[i] = sizeInfos[i].accelerationStructureSize;
        batch.startUncompactedKb += sizeInfos[i].accelerationStructureSize / 1024.0;
        for (const auto& g : geometriesList[i]) {
            batch.totalTriangles += g.triangleCount;
        }
    }

    constexpr VkDeviceSize scratchAlignment = 256;
    std::vector<VkDeviceSize> scratchOffsets(numBlases, 0);
    VkDeviceSize totalScratchSize = 0;
    for (uint32_t i = 0; i < numBlases; ++i) {
        scratchOffsets[i] = totalScratchSize;
        VkDeviceSize alignedScratch = (sizeInfos[i].buildScratchSize + (scratchAlignment - 1)) & ~(scratchAlignment - 1);
        totalScratchSize += alignedScratch;
    }
    if (totalScratchSize == 0) {
        totalScratchSize = scratchAlignment;
    }
    m_peakScratchBytes = std::max(m_peakScratchBytes, totalScratchSize + scratchAlignment);

    batch.scratchBuffer = std::make_shared<Buffer>(
        m_allocator, totalScratchSize + scratchAlignment,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, scratchAlignment
    );

    VkDeviceAddress rawScratch = batch.scratchBuffer->getDeviceAddress(m_device);
    VkDeviceAddress alignedScratchBase = (rawScratch + (scratchAlignment - 1)) & ~(scratchAlignment - 1);

    constexpr VkDeviceSize blasAlignment = 256;
    std::vector<VkDeviceSize> initialOffsets(numBlases, 0);
    VkDeviceSize totalInitialSize = 0;
    for (uint32_t i = 0; i < numBlases; ++i) {
        initialOffsets[i] = totalInitialSize;
        VkDeviceSize alignedSize = (sizeInfos[i].accelerationStructureSize + (blasAlignment - 1)) & ~(blasAlignment - 1);
        totalInitialSize += alignedSize;
    }
    if (totalInitialSize == 0) {
        totalInitialSize = blasAlignment;
    }

    const std::vector<uint32_t> emptyQueues{};
    const std::vector<uint32_t>& poolQueues = (m_sharedQueueFamilies.size() > 1) ? m_sharedQueueFamilies : emptyQueues;
    batch.initialPoolBuffer = std::make_shared<Buffer>(
        m_allocator, totalInitialSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, blasAlignment, 0, poolQueues
    );

    batch.initialBlasHandles.resize(numBlases, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < numBlases; ++i) {
        buildInfos[i].scratchData.deviceAddress = alignedScratchBase + scratchOffsets[i];

        VkAccelerationStructureCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        createInfo.buffer = batch.initialPoolBuffer->getBuffer();
        createInfo.offset = initialOffsets[i];
        createInfo.size = sizeInfos[i].accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

        VkResult res = pfn_vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &batch.initialBlasHandles[i]);
        if (res != VK_SUCCESS) {
            throw std::runtime_error("Failed to create BLAS handle in batch build!");
        }
        buildInfos[i].dstAccelerationStructure = batch.initialBlasHandles[i];
    }

    if (pfn_vkCmdWriteAccelerationStructuresPropertiesKHR && pfn_vkCmdCopyAccelerationStructureKHR) {
        VkQueryPoolCreateInfo qpInfo{};
        qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpInfo.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qpInfo.queryCount = numBlases;
        if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &batch.queryPool) != VK_SUCCESS) {
            batch.queryPool = VK_NULL_HANDLE;
        }
    }
    if (m_timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo tsQpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        tsQpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        tsQpInfo.queryCount = 2u;
        if (vkCreateQueryPool(m_device, &tsQpInfo, nullptr, &batch.tsBuildQueryPool) != VK_SUCCESS) {
            batch.tsBuildQueryPool = VK_NULL_HANDLE;
        }
    }

    VkCommandBufferAllocateInfo cmdAlloc{};
    cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdAlloc.commandPool = m_commandPool;
    cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdAlloc.commandBufferCount = 1;
    vkAllocateCommandBuffers(m_device, &cmdAlloc, &batch.cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(batch.cmd, &beginInfo);

    if (batch.queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(batch.cmd, batch.queryPool, 0, numBlases);
    }
    if (batch.tsBuildQueryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(batch.cmd, batch.tsBuildQueryPool, 0, 2u);
        vkCmdWriteTimestamp2(batch.cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, batch.tsBuildQueryPool, 0u);
    }

    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> pRangeInfosList(numBlases);
    for (uint32_t i = 0; i < numBlases; ++i) {
        pRangeInfosList[i] = allAsBuildRanges[i].data();
    }
    pfn_vkCmdBuildAccelerationStructuresKHR(batch.cmd, numBlases, buildInfos.data(), pRangeInfosList.data());

    if (batch.tsBuildQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(batch.cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, batch.tsBuildQueryPool, 1u);
    }

    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo depInfo{};
    depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.memoryBarrierCount = 1;
    depInfo.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(batch.cmd, &depInfo);

    if (batch.queryPool != VK_NULL_HANDLE) {
        pfn_vkCmdWriteAccelerationStructuresPropertiesKHR(
            batch.cmd, numBlases, batch.initialBlasHandles.data(),
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
            batch.queryPool, 0
        );
    }

    vkEndCommandBuffer(batch.cmd);
    batch.submitTime = std::chrono::steady_clock::now();
    batch.buildTimeline = submitCommandBufferAsync(
        batch.cmd,
        waitSemaphore,
        waitValue,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
    );

    if (createSharedTargets) {
        batch.targets.resize(numBlases);
        for (uint32_t i = 0; i < numBlases; ++i) {
            VkAccelerationStructureDeviceAddressInfoKHR addrInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
            addrInfo.accelerationStructure = batch.initialBlasHandles[i];
            const VkDeviceAddress blasAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addrInfo);

            batch.targets[i] = std::make_shared<AccelerationStructure>(m_device, m_allocator);
            batch.targets[i]->setHandle(
                batch.initialBlasHandles[i], blasAddr, batch.initialPoolBuffer, batch.initialSizes[i]);
        }
    }

    return batch;
}

bool AccelerationStructureManager::recordCompactionStage(AsyncBlasBatch& batch, bool waitForQuery) {
    const uint32_t numBlases = static_cast<uint32_t>(batch.initialBlasHandles.size());
    batch.compactedSizes.assign(numBlases, 0);
    batch.isCompacted.assign(numBlases, false);
    batch.compactBlasHandles.assign(numBlases, VK_NULL_HANDLE);

    if (batch.queryPool == VK_NULL_HANDLE || !pfn_vkCmdCopyAccelerationStructureKHR) {
        return true;
    }

    VkQueryResultFlags qFlags = VK_QUERY_RESULT_64_BIT;
    if (waitForQuery) {
        qFlags |= VK_QUERY_RESULT_WAIT_BIT;
    }
    const VkResult qRes = vkGetQueryPoolResults(
        m_device, batch.queryPool, 0, numBlases,
        numBlases * sizeof(VkDeviceSize), batch.compactedSizes.data(), sizeof(VkDeviceSize), qFlags
    );
    if (qRes == VK_NOT_READY && !waitForQuery) {
        return false;
    }
    if (qRes != VK_SUCCESS) {
        std::fill(batch.compactedSizes.begin(), batch.compactedSizes.end(), 0);
        return true;
    }

    constexpr VkDeviceSize blasAlignment = 256;
    batch.compactSlabLeases.assign(numBlases, nullptr);
    uint32_t numEligibleCompact = 0;

    for (uint32_t i = 0; i < numBlases; ++i) {
        if (batch.compactedSizes[i] > 0 && batch.compactedSizes[i] < batch.initialSizes[i]) {
            numEligibleCompact++;
        }
    }

    if (numEligibleCompact == 0) {
        return true;
    }

    std::vector<VkDeviceSize> compactOffsets(numBlases, 0);
    uint32_t numCompacted = 0;
    if (m_blasSlabPool) {
        for (uint32_t i = 0; i < numBlases; ++i) {
            if (batch.compactedSizes[i] > 0 && batch.compactedSizes[i] < batch.initialSizes[i]) {
                auto lease = m_blasSlabPool->allocate(batch.compactedSizes[i], blasAlignment);
                if (!lease || !lease->slabBuffer) {
                    continue;
                }
                VkAccelerationStructureCreateInfoKHR compactCreateInfo{};
                compactCreateInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                compactCreateInfo.buffer = lease->slabBuffer->getBuffer();
                compactCreateInfo.offset = lease->offset;
                compactCreateInfo.size = batch.compactedSizes[i];
                compactCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

                VkAccelerationStructureKHR compactHandle = VK_NULL_HANDLE;
                if (pfn_vkCreateAccelerationStructureKHR(m_device, &compactCreateInfo, nullptr, &compactHandle) == VK_SUCCESS) {
                    batch.compactBlasHandles[i] = compactHandle;
                    batch.compactSlabLeases[i] = std::move(lease);
                    batch.isCompacted[i] = true;
                    numCompacted++;
                }
            }
        }
    } else {
        VkDeviceSize totalCompactSize = 0;
        for (uint32_t i = 0; i < numBlases; ++i) {
            if (batch.compactedSizes[i] > 0 && batch.compactedSizes[i] < batch.initialSizes[i]) {
                compactOffsets[i] = totalCompactSize;
                const VkDeviceSize alignedCompact = (batch.compactedSizes[i] + (blasAlignment - 1)) & ~(blasAlignment - 1);
                totalCompactSize += alignedCompact;
            }
        }

        if (totalCompactSize == 0) {
            return true;
        }

        const std::vector<uint32_t> emptyQueues{};
        const std::vector<uint32_t>& poolQueues = (m_sharedQueueFamilies.size() > 1) ? m_sharedQueueFamilies : emptyQueues;
        batch.compactPoolBuffer = std::make_shared<Buffer>(
            m_allocator, totalCompactSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, blasAlignment, 0, poolQueues
        );

        for (uint32_t i = 0; i < numBlases; ++i) {
            if (batch.compactedSizes[i] > 0 && batch.compactedSizes[i] < batch.initialSizes[i]) {
                VkAccelerationStructureCreateInfoKHR compactCreateInfo{};
                compactCreateInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
                compactCreateInfo.buffer = batch.compactPoolBuffer->getBuffer();
                compactCreateInfo.offset = compactOffsets[i];
                compactCreateInfo.size = batch.compactedSizes[i];
                compactCreateInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

                VkAccelerationStructureKHR compactHandle = VK_NULL_HANDLE;
                if (pfn_vkCreateAccelerationStructureKHR(m_device, &compactCreateInfo, nullptr, &compactHandle) == VK_SUCCESS) {
                    batch.compactBlasHandles[i] = compactHandle;
                    batch.isCompacted[i] = true;
                    numCompacted++;
                }
            }
        }
    }

    if (numCompacted == 0) {
        batch.compactPoolBuffer.reset();
        return true;
    }

    if (m_timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo tsQpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        tsQpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        tsQpInfo.queryCount = 2u;
        if (vkCreateQueryPool(m_device, &tsQpInfo, nullptr, &batch.tsCompactQueryPool) != VK_SUCCESS) {
            batch.tsCompactQueryPool = VK_NULL_HANDLE;
        }
    }

    vkResetCommandBuffer(batch.cmd, 0);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(batch.cmd, &beginInfo);

    if (batch.tsCompactQueryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(batch.cmd, batch.tsCompactQueryPool, 0, 2u);
        vkCmdWriteTimestamp2(batch.cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, batch.tsCompactQueryPool, 0u);
    }

    for (uint32_t i = 0; i < numBlases; ++i) {
        if (batch.isCompacted[i]) {
            VkCopyAccelerationStructureInfoKHR copyInfo{};
            copyInfo.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
            copyInfo.src = batch.initialBlasHandles[i];
            copyInfo.dst = batch.compactBlasHandles[i];
            copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
            pfn_vkCmdCopyAccelerationStructureKHR(batch.cmd, &copyInfo);
        }
    }

    if (batch.tsCompactQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(batch.cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, batch.tsCompactQueryPool, 1u);
    }

    VkMemoryBarrier2 copyBarrier{};
    copyBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    copyBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    copyBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    copyBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    copyBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo copyDep{};
    copyDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    copyDep.memoryBarrierCount = 1;
    copyDep.pMemoryBarriers = &copyBarrier;
    vkCmdPipelineBarrier2(batch.cmd, &copyDep);

    vkEndCommandBuffer(batch.cmd);
    batch.compactTimeline = submitCommandBufferAsync(batch.cmd);
    batch.state = AsyncBatchState::Compacting;
    return true;
}

std::vector<std::unique_ptr<AccelerationStructure>> AccelerationStructureManager::buildBLASBatch(
    const std::vector<std::vector<ASGeometryInput>>& geometriesList)
{
    if (geometriesList.empty()) {
        return {};
    }

    AsyncBlasBatch batch = launchBlasBatchAsync(geometriesList, false);
    waitTimeline(batch.buildTimeline);
    batch.scratchBuffer.reset();

    recordCompactionStage(batch, true);
    if (batch.state == AsyncBatchState::Compacting) {
        waitTimeline(batch.compactTimeline);
    }

    const uint32_t numBlases = static_cast<uint32_t>(geometriesList.size());
    std::vector<std::unique_ptr<AccelerationStructure>> results(numBlases);
    double totalFinalKb = 0.0;
    uint32_t numCompacted = 0;

    for (uint32_t i = 0; i < numBlases; ++i) {
        VkAccelerationStructureKHR finalHandle = batch.isCompacted[i] ? batch.compactBlasHandles[i] : batch.initialBlasHandles[i];
        std::shared_ptr<BlasSlabLease> finalLease =
            (batch.isCompacted[i] && i < batch.compactSlabLeases.size()) ? batch.compactSlabLeases[i] : nullptr;
        std::shared_ptr<Buffer> finalBuf = batch.isCompacted[i]
            ? (finalLease ? finalLease->slabBuffer : batch.compactPoolBuffer)
            : batch.initialPoolBuffer;
        VkDeviceSize finalSize = batch.isCompacted[i] ? batch.compactedSizes[i] : batch.initialSizes[i];

        if (batch.isCompacted[i]) {
            pfn_vkDestroyAccelerationStructureKHR(m_device, batch.initialBlasHandles[i], nullptr);
            numCompacted++;
        }

        VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
        addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addressInfo.accelerationStructure = finalHandle;
        const VkDeviceAddress blasAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addressInfo);

        results[i] = std::make_unique<AccelerationStructure>(m_device, m_allocator);
        results[i]->setHandle(finalHandle, blasAddr, std::move(finalBuf), finalSize, std::move(finalLease));

        totalFinalKb += finalSize / 1024.0;
        m_blasCompacted = m_blasCompacted && batch.isCompacted[i];
    }

    if (batch.queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, batch.queryPool, nullptr);
    }
    if (batch.tsBuildQueryPool != VK_NULL_HANDLE) {
        uint64_t ts[2] = { 0, 0 };
        if (m_timestampPeriod > 0.0f &&
            vkGetQueryPoolResults(m_device, batch.tsBuildQueryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts[1] > ts[0]) {
            const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriod) * 1e-6;
            if (ms < 10000.0) {
                m_asyncGpuBuildMsSamples.push_back(ms);
            }
        }
        vkDestroyQueryPool(m_device, batch.tsBuildQueryPool, nullptr);
        batch.tsBuildQueryPool = VK_NULL_HANDLE;
    }
    if (batch.tsCompactQueryPool != VK_NULL_HANDLE) {
        uint64_t ts[2] = { 0, 0 };
        if (m_timestampPeriod > 0.0f &&
            vkGetQueryPoolResults(m_device, batch.tsCompactQueryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts[1] > ts[0]) {
            const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriod) * 1e-6;
            if (ms < 10000.0) {
                m_asyncGpuCompactMsSamples.push_back(ms);
            }
        }
        vkDestroyQueryPool(m_device, batch.tsCompactQueryPool, nullptr);
        batch.tsCompactQueryPool = VK_NULL_HANDLE;
    }
    if (batch.cmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(m_device, m_commandPool, 1, &batch.cmd);
    }

    const auto tEnd = std::chrono::steady_clock::now();
    const double buildDurationMs = std::chrono::duration<double, std::milli>(tEnd - batch.submitTime).count();
    m_lastBlasBuildTimeMs += buildDurationMs;
    m_uncompactedBlasSizeKb += batch.startUncompactedKb;
    m_blasSizeKb += totalFinalKb;
    m_blasTriangles += batch.totalTriangles;

    if (numCompacted > 0) {
        const double ratio = (batch.startUncompactedKb > 0.0)
            ? (1.0 - (totalFinalKb / batch.startUncompactedKb)) * 100.0
            : 0.0;
        Logger::info("Batch built & compacted {} BLASes successfully (uncompacted: {:.2f} KB -> compacted: {:.2f} KB, -{:.1f}%, time: {:.3f} ms, triangles: {}) [Total Scene BLAS: {:.2f} KB]",
                     numBlases, batch.startUncompactedKb, totalFinalKb, ratio, buildDurationMs, batch.totalTriangles, m_blasSizeKb);
    } else {
        Logger::info("Batch built {} BLASes successfully (size: {:.2f} KB, time: {:.3f} ms, triangles: {}) [Total Scene BLAS: {:.2f} KB]",
                     numBlases, totalFinalKb, buildDurationMs, batch.totalTriangles, m_blasSizeKb);
    }

    return results;
}

std::vector<std::shared_ptr<AccelerationStructure>> AccelerationStructureManager::beginAsyncBlasBuild(
    const std::vector<std::vector<ASGeometryInput>>& geometriesList)
{
    return beginAsyncBlasBuild(geometriesList, VK_NULL_HANDLE, 0, nullptr);
}

std::vector<std::shared_ptr<AccelerationStructure>> AccelerationStructureManager::beginAsyncBlasBuild(
    const std::vector<std::vector<ASGeometryInput>>& geometriesList,
    VkSemaphore waitSemaphore,
    uint64_t waitValue,
    uint64_t* outBuildTimeline)
{
    if (geometriesList.empty()) {
        if (outBuildTimeline) *outBuildTimeline = 0;
        return {};
    }

    AsyncBlasBatch batch = launchBlasBatchAsync(geometriesList, true, waitSemaphore, waitValue);
    auto targets = batch.targets;
    if (outBuildTimeline) {
        *outBuildTimeline = batch.buildTimeline;
    }

    m_uncompactedBlasSizeKb += batch.startUncompactedKb;
    m_blasSizeKb += batch.startUncompactedKb;
    m_blasTriangles += batch.totalTriangles;
    m_blasCompacted = false;

    m_pendingAsyncBatches.push_back(std::move(batch));
    return targets;
}

uint32_t AccelerationStructureManager::pollAsyncBlasBuilds(DeletionQueue* deletionQueue, uint64_t currentFrame) {
    return pollAsyncBlasBuildsInternal(deletionQueue, currentFrame, false);
}

uint32_t AccelerationStructureManager::pollAsyncBlasBuildsInternal(DeletionQueue* deletionQueue,
                                                                   uint64_t currentFrame,
                                                                   bool waitForQueries) {
    uint32_t finalizedBatches = 0;

    auto it = m_pendingAsyncBatches.begin();
    while (it != m_pendingAsyncBatches.end()) {
        AsyncBlasBatch& batch = *it;

        if (batch.state == AsyncBatchState::Building) {
            if (!isTimelineComplete(batch.buildTimeline)) {
                ++it;
                continue;
            }
            if (batch.tsBuildQueryPool != VK_NULL_HANDLE) {
                uint64_t ts[2] = { 0, 0 };
                if (m_timestampPeriod > 0.0f &&
                    vkGetQueryPoolResults(m_device, batch.tsBuildQueryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                    ts[1] > ts[0]) {
                    const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriod) * 1e-6;
                    if (ms < 10000.0) {
                        m_asyncGpuBuildMsSamples.push_back(ms);
                    }
                }
                vkDestroyQueryPool(m_device, batch.tsBuildQueryPool, nullptr);
                batch.tsBuildQueryPool = VK_NULL_HANDLE;
            }
            batch.scratchBuffer.reset();

            if (!recordCompactionStage(batch, waitForQueries)) {
                ++it;
                continue;
            }
            if (batch.state == AsyncBatchState::Building) {
                if (batch.queryPool != VK_NULL_HANDLE) {
                    vkDestroyQueryPool(m_device, batch.queryPool, nullptr);
                    batch.queryPool = VK_NULL_HANDLE;
                }
                if (batch.cmd != VK_NULL_HANDLE) {
                    vkFreeCommandBuffers(m_device, m_commandPool, 1, &batch.cmd);
                    batch.cmd = VK_NULL_HANDLE;
                }
                m_asyncBatchesCompleted++;
                it = m_pendingAsyncBatches.erase(it);
                finalizedBatches++;
                continue;
            }
        }

        if (batch.state == AsyncBatchState::Compacting) {
            if (!isTimelineComplete(batch.compactTimeline)) {
                ++it;
                continue;
            }
            if (batch.tsCompactQueryPool != VK_NULL_HANDLE) {
                uint64_t ts[2] = { 0, 0 };
                if (m_timestampPeriod > 0.0f &&
                    vkGetQueryPoolResults(m_device, batch.tsCompactQueryPool, 0, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
                    ts[1] > ts[0]) {
                    const double ms = static_cast<double>(ts[1] - ts[0]) * static_cast<double>(m_timestampPeriod) * 1e-6;
                    if (ms < 10000.0) {
                        m_asyncGpuCompactMsSamples.push_back(ms);
                    }
                }
                vkDestroyQueryPool(m_device, batch.tsCompactQueryPool, nullptr);
                batch.tsCompactQueryPool = VK_NULL_HANDLE;
            }

            const uint32_t numBlases = static_cast<uint32_t>(batch.targets.size());
            for (uint32_t i = 0; i < numBlases; ++i) {
                if (!batch.isCompacted[i]) {
                    continue;
                }

                VkAccelerationStructureDeviceAddressInfoKHR addrInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
                addrInfo.accelerationStructure = batch.compactBlasHandles[i];
                const VkDeviceAddress newAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addrInfo);

                std::shared_ptr<BlasSlabLease> lease =
                    (i < batch.compactSlabLeases.size()) ? batch.compactSlabLeases[i] : nullptr;
                std::shared_ptr<Buffer> finalBuf = lease ? lease->slabBuffer : batch.compactPoolBuffer;
                auto retired = batch.targets[i]->swapHandle(
                    batch.compactBlasHandles[i], newAddr, std::move(finalBuf), batch.compactedSizes[i], std::move(lease));

                if (deletionQueue) {
                    VkDevice dev = m_device;
                    auto pfnDestroy = pfn_vkDestroyAccelerationStructureKHR;
                    deletionQueue->defer(
                        currentFrame,
                        [dev, pfnDestroy, handle = retired.handle, leaseRetired = std::move(retired.slabLease), buf = std::move(retired.buffer)]() mutable {
                            if (handle != VK_NULL_HANDLE && pfnDestroy) {
                                pfnDestroy(dev, handle, nullptr);
                            }
                            leaseRetired.reset();
                            buf.reset();
                        });
                } else {
                    if (retired.handle != VK_NULL_HANDLE && pfn_vkDestroyAccelerationStructureKHR) {
                        pfn_vkDestroyAccelerationStructureKHR(m_device, retired.handle, nullptr);
                    }
                    retired.slabLease.reset();
                    retired.buffer.reset();
                }

                const double savedKb = (batch.initialSizes[i] > batch.compactedSizes[i])
                    ? static_cast<double>(batch.initialSizes[i] - batch.compactedSizes[i]) / 1024.0
                    : 0.0;
                m_blasSizeKb = std::max(0.0, m_blasSizeKb - savedKb);
            }

            if (batch.queryPool != VK_NULL_HANDLE) {
                vkDestroyQueryPool(m_device, batch.queryPool, nullptr);
                batch.queryPool = VK_NULL_HANDLE;
            }
            if (batch.cmd != VK_NULL_HANDLE) {
                vkFreeCommandBuffers(m_device, m_commandPool, 1, &batch.cmd);
                batch.cmd = VK_NULL_HANDLE;
            }

            m_asyncBatchesCompleted++;
            it = m_pendingAsyncBatches.erase(it);
            finalizedBatches++;
            continue;
        }

        ++it;
    }

    if (m_pendingAsyncBatches.empty() && finalizedBatches > 0) {
        m_blasCompacted = true;
    }
    return finalizedBatches;
}

void AccelerationStructureManager::waitAllAsyncBlasBuilds(DeletionQueue* deletionQueue, uint64_t currentFrame) {
    while (!m_pendingAsyncBatches.empty()) {
        const auto& front = m_pendingAsyncBatches.front();
        if (front.state == AsyncBatchState::Building) {
            waitTimeline(front.buildTimeline);
        } else {
            waitTimeline(front.compactTimeline);
        }
        pollAsyncBlasBuildsInternal(deletionQueue, currentFrame, true);
    }
}

VkAccelerationStructureBuildSizesInfoKHR AccelerationStructureManager::getBLASBuildSizes(
    const std::vector<ASGeometryInput>& geometries,
    BLASBuildPolicy policy)
{
    std::vector<VkAccelerationStructureGeometryKHR> asGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> asRanges;
    std::vector<uint32_t> maxPrims;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    populateBlasGeometry(geometries, policy, asGeoms, asRanges, maxPrims, buildInfo, sizeInfo);
    return sizeInfo;
}

std::unique_ptr<AccelerationStructure> AccelerationStructureManager::buildDynamicBLAS(
    const std::vector<ASGeometryInput>& geometries)
{
    if (geometries.empty()) {
        return nullptr;
    }

    std::vector<VkAccelerationStructureGeometryKHR> asGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> asRanges;
    std::vector<uint32_t> maxPrims;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    populateBlasGeometry(geometries, BLASBuildPolicy::DynamicUpdatable, asGeoms, asRanges, maxPrims, buildInfo, sizeInfo);

    constexpr VkDeviceSize alignment = 256;
    const VkDeviceSize scratchSize = std::max<VkDeviceSize>(alignment, sizeInfo.buildScratchSize) + alignment;
    Buffer scratchBuffer(
        m_allocator, scratchSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, alignment
    );
    const VkDeviceAddress alignedScratch = (scratchBuffer.getDeviceAddress(m_device) + (alignment - 1)) & ~(alignment - 1);

    const VkDeviceSize blasBufSize = std::max<VkDeviceSize>(alignment, sizeInfo.accelerationStructureSize);
    const std::vector<uint32_t> emptyQueues{};
    const std::vector<uint32_t>& poolQueues = (m_sharedQueueFamilies.size() > 1) ? m_sharedQueueFamilies : emptyQueues;
    auto blasBuffer = std::make_shared<Buffer>(
        m_allocator, blasBufSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, alignment, 0, poolQueues
    );

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = blasBuffer->getBuffer();
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    if (pfn_vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &handle) != VK_SUCCESS) {
        throw std::runtime_error("Failed to create dynamic BLAS handle!");
    }

    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.dstAccelerationStructure = handle;
    buildInfo.scratchData.deviceAddress = alignedScratch;

    VkCommandBufferAllocateInfo cmdAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cmdAlloc.commandPool = m_commandPool;
    cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdAlloc.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &cmdAlloc, &cmd);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    const VkAccelerationStructureBuildRangeInfoKHR* pRanges = asRanges.data();
    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRanges);

    VkMemoryBarrier2 postBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    postBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo postDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    postDep.memoryBarrierCount = 1;
    postDep.pMemoryBarriers = &postBarrier;
    vkCmdPipelineBarrier2(cmd, &postDep);

    vkEndCommandBuffer(cmd);
    submitCommandBuffer(cmd);
    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR };
    addrInfo.accelerationStructure = handle;
    const VkDeviceAddress blasAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addrInfo);

    auto result = std::make_unique<AccelerationStructure>(m_device, m_allocator);
    result->setHandle(handle, blasAddr, std::move(blasBuffer), sizeInfo.accelerationStructureSize);
    return result;
}

void AccelerationStructureManager::recordUpdateBLAS(
    VkCommandBuffer cmd,
    const std::vector<ASGeometryInput>& geometries,
    AccelerationStructure* blas,
    Buffer* scratchBuffer,
    bool updateMode)
{
    if (!cmd || !blas || !blas->getHandle() || !scratchBuffer || geometries.empty()) {
        return;
    }

    VkMemoryBarrier2 preBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    preBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    preBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    preBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    preBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT;

    VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preDep.memoryBarrierCount = 1;
    preDep.pMemoryBarriers = &preBarrier;
    vkCmdPipelineBarrier2(cmd, &preDep);

    std::vector<VkAccelerationStructureGeometryKHR> asGeoms;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> asRanges;
    std::vector<uint32_t> maxPrims;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    populateBlasGeometry(geometries, BLASBuildPolicy::DynamicUpdatable, asGeoms, asRanges, maxPrims, buildInfo, sizeInfo);

    constexpr VkDeviceSize alignment = 256;
    const VkDeviceAddress alignedScratch = (scratchBuffer->getDeviceAddress(m_device) + (alignment - 1)) & ~(alignment - 1);

    buildInfo.mode = updateMode ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = updateMode ? blas->getHandle() : VK_NULL_HANDLE;
    buildInfo.dstAccelerationStructure = blas->getHandle();
    buildInfo.scratchData.deviceAddress = alignedScratch;

    const VkAccelerationStructureBuildRangeInfoKHR* pRanges = asRanges.data();
    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRanges);

    VkMemoryBarrier2 postBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    postBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo postDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    postDep.memoryBarrierCount = 1;
    postDep.pMemoryBarriers = &postBarrier;
    vkCmdPipelineBarrier2(cmd, &postDep);
}

void AccelerationStructureManager::recordUpdateBLASBatch(
    VkCommandBuffer cmd,
    const std::vector<BlasBatchUpdateEntry>& entries,
    Buffer* sharedScratchBuffer)
{
    if (!cmd || entries.empty() || !sharedScratchBuffer) {
        return;
    }

    const size_t n = entries.size();
    std::vector<std::vector<VkAccelerationStructureGeometryKHR>> allGeoms(n);
    std::vector<std::vector<VkAccelerationStructureBuildRangeInfoKHR>> allRanges(n);
    std::vector<std::vector<uint32_t>> allMaxPrims(n);
    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> rangePtrs;
    buildInfos.reserve(n);
    rangePtrs.reserve(n);

    constexpr VkDeviceSize alignment = 256;
    const VkDeviceAddress scratchBase = sharedScratchBuffer->getDeviceAddress(m_device);
    const VkDeviceAddress alignedStart = (scratchBase + (alignment - 1)) & ~(alignment - 1);
    const VkDeviceSize alignLead = alignedStart - scratchBase;
    VkDeviceSize scratchOffset = alignLead;
    const VkDeviceSize scratchCapacity = sharedScratchBuffer->getSize();

    for (size_t i = 0; i < n; ++i) {
        const BlasBatchUpdateEntry& entry = entries[i];
        if (!entry.blas || entry.blas->getHandle() == VK_NULL_HANDLE || entry.geometry.triangleCount == 0) {
            continue;
        }

        const size_t slot = buildInfos.size();
        VkAccelerationStructureBuildGeometryInfoKHR info{};
        VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
        populateBlasGeometry({ entry.geometry }, BLASBuildPolicy::DynamicUpdatable,
                             allGeoms[slot], allRanges[slot], allMaxPrims[slot], info, sizeInfo);

        const VkDeviceSize reqScratch = std::max<VkDeviceSize>(
            alignment, std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize));
        const VkDeviceSize alignedSlice = (reqScratch + (alignment - 1)) & ~(alignment - 1);
        if (scratchOffset + alignedSlice > scratchCapacity) {
            Logger::error("recordUpdateBLASBatch: shared scratch overflow (need >= {}, cap={})",
                          scratchOffset + alignedSlice, scratchCapacity);
            return;
        }

        info.mode = entry.updateMode
            ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        info.srcAccelerationStructure = entry.updateMode ? entry.blas->getHandle() : VK_NULL_HANDLE;
        info.dstAccelerationStructure = entry.blas->getHandle();
        info.scratchData.deviceAddress = scratchBase + scratchOffset;
        scratchOffset += alignedSlice;

        buildInfos.push_back(info);
        rangePtrs.push_back(allRanges[slot].data());
    }

    if (buildInfos.empty()) {
        return;
    }

    VkMemoryBarrier2 preBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    preBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    preBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    preBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    preBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT;

    VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preDep.memoryBarrierCount = 1;
    preDep.pMemoryBarriers = &preBarrier;
    vkCmdPipelineBarrier2(cmd, &preDep);

    pfn_vkCmdBuildAccelerationStructuresKHR(
        cmd, static_cast<uint32_t>(buildInfos.size()), buildInfos.data(), rangePtrs.data());

    VkMemoryBarrier2 postBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    postBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo postDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    postDep.memoryBarrierCount = 1;
    postDep.pMemoryBarriers = &postBarrier;
    vkCmdPipelineBarrier2(cmd, &postDep);
}

std::unique_ptr<AccelerationStructure> AccelerationStructureManager::buildBLAS(const std::vector<ASGeometryInput>& geometries) {
    auto results = buildBLASBatch({ geometries });
    if (results.empty()) {
        return nullptr;
    }
    return std::move(results[0]);
}

std::unique_ptr<AccelerationStructure> AccelerationStructureManager::buildTLAS(const std::vector<ASInstanceInput>& instances,
                                                                               bool allowUpdate) {
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    for (const auto& inst : instances) {
        VkAccelerationStructureInstanceKHR vkInst{};
        VkTransformMatrixKHR vkTransform{};
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                vkTransform.matrix[r][c] = inst.transform[c][r];
            }
        }
        vkInst.transform = vkTransform;

        vkInst.instanceCustomIndex = inst.customIndex;
        vkInst.mask = inst.mask;
        vkInst.instanceShaderBindingTableRecordOffset = inst.hitGroupId;
        vkInst.flags = inst.flags;
        vkInst.accelerationStructureReference = inst.blasAddress;

        vkInstances.push_back(vkInst);
    }

    // Upload instance buffer (64-byte alignment)
    VkDeviceSize instanceBufferSize = sizeof(VkAccelerationStructureInstanceKHR) * vkInstances.size();
    Buffer instanceBuffer(
        m_allocator, instanceBufferSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
        64
    );
    instanceBuffer.copyFrom(vkInstances.data(), instanceBufferSize);

    VkAccelerationStructureGeometryKHR tlasGeom{};
    tlasGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlasGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeom.geometry.instances.arrayOfPointers = VK_FALSE;
    tlasGeom.geometry.instances.data.deviceAddress = instanceBuffer.getDeviceAddress(m_device);

    const VkBuildAccelerationStructureFlagsKHR tlasPrefFlag =
        (m_tlasBuildPref == AsBuildPreference::FastBuild)
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = tlasPrefFlag |
                      (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0);
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &tlasGeom;

    uint32_t primitiveCount = static_cast<uint32_t>(vkInstances.size());
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfn_vkGetAccelerationStructureBuildSizesKHR(
        m_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo, &primitiveCount, &sizeInfo
    );

    // Allocate TLAS buffer with 256-byte alignment
    auto tlasBuffer = std::make_unique<Buffer>(
        m_allocator, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 256
    );

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = tlasBuffer->getBuffer();
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VkAccelerationStructureKHR tlasHandle;
    VkResult res = pfn_vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &tlasHandle);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create TLAS handle!");
    }

    // Allocate Scratch buffer with 256-byte alignment per Vulkan spec VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03710
    constexpr VkDeviceSize scratchAlignment = 256;
    m_peakScratchBytes = std::max(m_peakScratchBytes, sizeInfo.buildScratchSize + scratchAlignment);
    Buffer scratchBuffer(
        m_allocator, sizeInfo.buildScratchSize + scratchAlignment,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, scratchAlignment
    );

    VkDeviceAddress rawScratch = scratchBuffer.getDeviceAddress(m_device);
    VkDeviceAddress alignedScratch = (rawScratch + (scratchAlignment - 1)) & ~(scratchAlignment - 1);
    buildInfo.dstAccelerationStructure = tlasHandle;
    buildInfo.scratchData.deviceAddress = alignedScratch;

    VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
    rangeInfo.primitiveCount = primitiveCount;
    rangeInfo.primitiveOffset = 0;
    rangeInfo.firstVertex = 0;
    rangeInfo.transformOffset = 0;

    VkCommandBufferAllocateInfo cmdAlloc{};
    cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cmdAlloc.commandPool = m_commandPool;
    cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cmdAlloc.commandBufferCount = 1;

    VkCommandBuffer cmd;
    vkAllocateCommandBuffers(m_device, &cmdAlloc, &cmd);

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &rangeInfo;
    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo depInfo{};
    depInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    depInfo.memoryBarrierCount = 1;
    depInfo.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &depInfo);

    vkEndCommandBuffer(cmd);
    auto tStart = std::chrono::steady_clock::now();
    submitCommandBuffer(cmd);
    auto tEnd = std::chrono::steady_clock::now();
    m_lastTlasBuildTimeMs = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
    m_tlasSizeKb = sizeInfo.accelerationStructureSize / 1024.0;
    m_tlasInstances = primitiveCount;
    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = tlasHandle;
    VkDeviceAddress tlasAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addressInfo);

    auto result = std::make_unique<AccelerationStructure>(m_device, m_allocator);
    result->setHandle(tlasHandle, tlasAddr, std::move(tlasBuffer), sizeInfo.accelerationStructureSize);

    Logger::info("Built TLAS successfully (size: {:.2f} KB, address: 0x{:x}, instances: {}, time: {:.3f} ms)",
                 m_tlasSizeKb, tlasAddr, primitiveCount, m_lastTlasBuildTimeMs);
    return result;
}

VkAccelerationStructureBuildSizesInfoKHR AccelerationStructureManager::getTLASBuildSizes(uint32_t instanceCount,
                                                                                           bool allowUpdate,
                                                                                           AsBuildPreference prefOverride) {
    VkAccelerationStructureGeometryKHR tlasGeom{};
    tlasGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlasGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeom.geometry.instances.arrayOfPointers = VK_FALSE;
    tlasGeom.geometry.instances.data.deviceAddress = 0;

    const AsBuildPreference effPref = (prefOverride == AsBuildPreference::Auto)
        ? resolveDynamicTlasPreference(instanceCount)
        : prefOverride;
    const VkBuildAccelerationStructureFlagsKHR tlasPrefFlag =
        (effPref == AsBuildPreference::FastBuild)
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = tlasPrefFlag |
                      (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0);
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &tlasGeom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    pfn_vkGetAccelerationStructureBuildSizesKHR(
        m_device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo, &instanceCount, &sizeInfo
    );
    return sizeInfo;
}

std::unique_ptr<AccelerationStructure> AccelerationStructureManager::createTLAS(uint32_t instanceCount,
                                                                                bool allowUpdate,
                                                                                AsBuildPreference prefOverride) {
    auto sizeInfo = getTLASBuildSizes(instanceCount, allowUpdate, prefOverride);

    auto tlasBuffer = std::make_unique<Buffer>(
        m_allocator, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 256
    );

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = tlasBuffer->getBuffer();
    createInfo.size = sizeInfo.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    VkAccelerationStructureKHR tlasHandle;
    VkResult res = pfn_vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &tlasHandle);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create GPU TLAS handle!");
    }

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = tlasHandle;
    VkDeviceAddress tlasAddr = pfn_vkGetAccelerationStructureDeviceAddressKHR(m_device, &addressInfo);

    auto result = std::make_unique<AccelerationStructure>(m_device, m_allocator);
    result->setHandle(tlasHandle, tlasAddr, std::move(tlasBuffer), sizeInfo.accelerationStructureSize);
    return result;
}

void AccelerationStructureManager::recordBuildTLAS(VkCommandBuffer cmd,
                                                   Buffer* instanceBuffer,
                                                   uint32_t instanceCount,
                                                   Buffer* scratchBuffer,
                                                   AccelerationStructure* dstTlas,
                                                   bool updateMode,
                                                   bool allowUpdate,
                                                   AsBuildPreference prefOverride) {
    if (!instanceBuffer || !scratchBuffer || !dstTlas || instanceCount == 0) return;

    // 1. Pipeline barrier: Wait for GPU instance updates (compute shader or host staging copy) to write out instances
    VkBufferMemoryBarrier2 instBarrier{};
    instBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    instBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    instBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    instBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    instBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    instBarrier.buffer = instanceBuffer->getBuffer();
    instBarrier.offset = 0;
    instBarrier.size = VK_WHOLE_SIZE;

    VkDependencyInfo preDep{};
    preDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    preDep.bufferMemoryBarrierCount = 1;
    preDep.pBufferMemoryBarriers = &instBarrier;
    vkCmdPipelineBarrier2(cmd, &preDep);

    // 2. Geometry specification
    VkAccelerationStructureGeometryKHR tlasGeom{};
    tlasGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlasGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeom.geometry.instances.arrayOfPointers = VK_FALSE;
    tlasGeom.geometry.instances.data.deviceAddress = instanceBuffer->getDeviceAddress(m_device);

    const bool effectiveUpdate = updateMode && allowUpdate;
    const AsBuildPreference effPref = (prefOverride == AsBuildPreference::Auto)
        ? resolveDynamicTlasPreference(instanceCount)
        : prefOverride;
    const VkBuildAccelerationStructureFlagsKHR tlasPrefFlag =
        (effPref == AsBuildPreference::FastBuild)
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = tlasPrefFlag |
                      (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0);
    buildInfo.mode = effectiveUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = effectiveUpdate ? dstTlas->getHandle() : VK_NULL_HANDLE;
    buildInfo.dstAccelerationStructure = dstTlas->getHandle();
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &tlasGeom;

    constexpr VkDeviceSize scratchAlignment = 256;
    VkDeviceAddress rawScratch = scratchBuffer->getDeviceAddress(m_device);
    VkDeviceAddress alignedScratch = (rawScratch + (scratchAlignment - 1)) & ~(scratchAlignment - 1);
    buildInfo.scratchData.deviceAddress = alignedScratch;

    VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
    rangeInfo.primitiveCount = instanceCount;
    rangeInfo.primitiveOffset = 0;
    rangeInfo.firstVertex = 0;
    rangeInfo.transformOffset = 0;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &rangeInfo;

    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

    // 3. Post-barrier: Ensure TLAS build finishes before subsequent ray queries / compute
    VkMemoryBarrier2 postBarrier{};
    postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    postBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo postDep{};
    postDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    postDep.memoryBarrierCount = 1;
    postDep.pMemoryBarriers = &postBarrier;
    vkCmdPipelineBarrier2(cmd, &postDep);
}

void AccelerationStructureManager::recordBuildTLASIndirect(VkCommandBuffer cmd,
                                                           Buffer* instanceBuffer,
                                                           uint32_t maxInstanceCount,
                                                           Buffer* indirectRangeBuffer,
                                                           VkDeviceSize indirectRangeOffset,
                                                           Buffer* scratchBuffer,
                                                           AccelerationStructure* dstTlas,
                                                           bool allowUpdate,
                                                           AsBuildPreference prefOverride) {
    if (!supportsIndirectBuild() || !instanceBuffer || !indirectRangeBuffer || !scratchBuffer || !dstTlas || maxInstanceCount == 0) {
        return;
    }

    // 1. Barrier: wait for compute shader writes to both instances & indirect VkAccelerationStructureBuildRangeInfoKHR
    std::array<VkBufferMemoryBarrier2, 2> barriers{};
    barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barriers[0].srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barriers[0].dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barriers[0].dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    barriers[0].buffer = instanceBuffer->getBuffer();
    barriers[0].offset = 0;
    barriers[0].size = VK_WHOLE_SIZE;

    barriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barriers[1].srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barriers[1].dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    barriers[1].dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT;
    barriers[1].buffer = indirectRangeBuffer->getBuffer();
    barriers[1].offset = indirectRangeOffset;
    barriers[1].size = sizeof(VkAccelerationStructureBuildRangeInfoKHR);

    VkDependencyInfo preDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    preDep.bufferMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
    preDep.pBufferMemoryBarriers = barriers.data();
    vkCmdPipelineBarrier2(cmd, &preDep);

    // 2. Geometry & indirect build specification
    VkAccelerationStructureGeometryKHR tlasGeom{};
    tlasGeom.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    tlasGeom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    tlasGeom.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    tlasGeom.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    tlasGeom.geometry.instances.arrayOfPointers = VK_FALSE;
    tlasGeom.geometry.instances.data.deviceAddress = instanceBuffer->getDeviceAddress(m_device);

    const AsBuildPreference effPref = (prefOverride == AsBuildPreference::Auto)
        ? resolveDynamicTlasPreference(maxInstanceCount)
        : prefOverride;
    const VkBuildAccelerationStructureFlagsKHR tlasPrefFlag =
        (effPref == AsBuildPreference::FastBuild)
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{};
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = tlasPrefFlag |
                      (allowUpdate ? VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR : 0);
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;
    buildInfo.dstAccelerationStructure = dstTlas->getHandle();
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &tlasGeom;

    constexpr VkDeviceSize scratchAlignment = 256;
    const VkDeviceAddress rawScratch = scratchBuffer->getDeviceAddress(m_device);
    buildInfo.scratchData.deviceAddress = (rawScratch + (scratchAlignment - 1)) & ~(scratchAlignment - 1);

    const VkDeviceAddress indirectAddr = indirectRangeBuffer->getDeviceAddress(m_device) + indirectRangeOffset;
    const uint32_t indirectStride = sizeof(VkAccelerationStructureBuildRangeInfoKHR);
    const uint32_t maxPrimCount = maxInstanceCount;
    const uint32_t* pMaxPrim = &maxPrimCount;

    pfn_vkCmdBuildAccelerationStructuresIndirectKHR(
        cmd, 1u, &buildInfo, &indirectAddr, &indirectStride, &pMaxPrim);

    // 3. Post-barrier
    VkMemoryBarrier2 postBarrier{};
    postBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    postBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    postBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    postBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    postBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

    VkDependencyInfo postDep{};
    postDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    postDep.memoryBarrierCount = 1;
    postDep.pMemoryBarriers = &postBarrier;
    vkCmdPipelineBarrier2(cmd, &postDep);
}

BvhAsyncBlasMetrics AccelerationStructureManager::getAsyncBlasMetrics() const {
    BvhAsyncBlasMetrics m{};
    m.batchesCompleted = m_asyncBatchesCompleted;
    m.trianglesBuilt = m_blasTriangles;
    m.uncompactedBlasKb = m_uncompactedBlasSizeKb;
    m.compactedBlasKb = m_blasSizeKb;
    m.peakScratchKb = static_cast<double>(m_peakScratchBytes) / 1024.0;
    computeSampleStats(m_asyncGpuBuildMsSamples, m.gpuBuildMeanMs, m.gpuBuildP95Ms, m.gpuBuildP99Ms, m.gpuBuildMaxMs);
    computeSampleStats(m_asyncGpuCompactMsSamples, m.gpuCompactMeanMs, m.gpuCompactP95Ms, m.gpuCompactP99Ms, m.gpuCompactMaxMs);
    return m;
}

BlasSlabPoolStats AccelerationStructureManager::getBlasSlabPoolStats() const {
    return m_blasSlabPool ? m_blasSlabPool->getStats() : BlasSlabPoolStats{};
}

} // namespace pathways
