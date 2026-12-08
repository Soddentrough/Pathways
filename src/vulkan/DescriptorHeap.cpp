#include "vulkan/DescriptorHeap.hpp"
#include "core/Logger.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace pathways {

namespace {

VkDeviceSize alignUpHeap(VkDeviceSize value, VkDeviceSize alignment) noexcept {
    if (alignment <= 1) return value;
    return ((value + alignment - 1) / alignment) * alignment;
}

} // namespace

DescriptorHeap::DescriptorHeap(const VulkanContext& context,
                               uint32_t maxResources,
                               uint32_t maxSamplers)
    : m_context(context),
      m_maxResources(std::max(1u, maxResources)),
      m_maxSamplers(std::max(1u, maxSamplers)) {
#ifdef VK_EXT_descriptor_heap
    if (!m_context.hasDescriptorHeap() ||
        !m_context.pfnWriteResourceDescriptorsEXT ||
        !m_context.pfnWriteSamplerDescriptorsEXT ||
        !m_context.pfnCmdBindResourceHeapEXT ||
        !m_context.pfnCmdBindSamplerHeapEXT) {
        Logger::warn("DescriptorHeap: VK_EXT_descriptor_heap unavailable on this device/driver.");
        return;
    }

    const auto& props = m_context.getDescriptorHeapProperties();
    const VkPhysicalDevice pd = m_context.getPhysicalDevice();

    auto queryDescSize = [&](VkDescriptorType type, VkDeviceSize fallback) -> VkDeviceSize {
        if (m_context.pfnGetPhysicalDeviceDescriptorSizeEXT) {
            VkDeviceSize s = m_context.pfnGetPhysicalDeviceDescriptorSizeEXT(pd, type);
            if (s > 0) return s;
        }
        return fallback;
    };

    const VkDeviceSize sampledImgSize = queryDescSize(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, props.imageDescriptorSize);
    const VkDeviceSize storageImgSize = queryDescSize(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, props.imageDescriptorSize);
    const VkDeviceSize storageBufSize = queryDescSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, props.bufferDescriptorSize);
    const VkDeviceSize uniformBufSize = queryDescSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, props.bufferDescriptorSize);
    const VkDeviceSize accelSize      = queryDescSize(VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, props.bufferDescriptorSize);
    const VkDeviceSize samplerSize    = queryDescSize(VK_DESCRIPTOR_TYPE_SAMPLER, props.samplerDescriptorSize);

    const VkDeviceSize maxResSize = std::max({
        props.imageDescriptorSize,
        props.bufferDescriptorSize,
        sampledImgSize,
        storageImgSize,
        storageBufSize,
        uniformBufSize,
        accelSize,
        VkDeviceSize(32)
    });
    const VkDeviceSize maxResAlign = std::max({
        props.imageDescriptorAlignment,
        props.bufferDescriptorAlignment,
        VkDeviceSize(16)
    });
    m_resourceStride = alignUpHeap(maxResSize, maxResAlign);

    const VkDeviceSize maxSampSize = std::max({ props.samplerDescriptorSize, samplerSize, VkDeviceSize(16) });
    const VkDeviceSize maxSampAlign = std::max(props.samplerDescriptorAlignment, VkDeviceSize(16));
    m_samplerStride = alignUpHeap(maxSampSize, maxSampAlign);

    const VkDeviceSize resHeapAlign = std::max<VkDeviceSize>(props.resourceHeapAlignment, 256);
    const VkDeviceSize sampHeapAlign = std::max<VkDeviceSize>(props.samplerHeapAlignment, 256);

    m_resourceReservedOffset = alignUpHeap(static_cast<VkDeviceSize>(m_maxResources) * m_resourceStride, resHeapAlign);
    m_resourceReservedSize = props.minResourceHeapReservedRange;
    m_resourceHeapSize = alignUpHeap(m_resourceReservedOffset + m_resourceReservedSize, resHeapAlign);

    m_samplerReservedOffset = alignUpHeap(static_cast<VkDeviceSize>(m_maxSamplers) * m_samplerStride, sampHeapAlign);
    m_samplerReservedSize = props.minSamplerHeapReservedRange;
    m_samplerHeapSize = alignUpHeap(m_samplerReservedOffset + m_samplerReservedSize, sampHeapAlign);

    if (props.maxResourceHeapSize > 0 && m_resourceHeapSize > props.maxResourceHeapSize) {
        throw std::runtime_error("DescriptorHeap: Requested resource heap exceeds maxResourceHeapSize!");
    }
    if (props.maxSamplerHeapSize > 0 && m_samplerHeapSize > props.maxSamplerHeapSize) {
        throw std::runtime_error("DescriptorHeap: Requested sampler heap exceeds maxSamplerHeapSize!");
    }

    const VmaAllocator allocator = m_context.getAllocator();
    const VkDevice device = m_context.getDevice();

    m_resourceHeapBuffer = std::make_unique<Buffer>(
        allocator,
        m_resourceHeapSize,
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        resHeapAlign,
        VK_BUFFER_USAGE_2_DESCRIPTOR_HEAP_BIT_EXT
    );
    m_resourceMapped = m_resourceHeapBuffer->map();
    if (!m_resourceMapped) {
        throw std::runtime_error("DescriptorHeap: Failed to map resource heap buffer!");
    }
    std::memset(m_resourceMapped, 0, static_cast<size_t>(m_resourceHeapSize));
    m_resourceHeapBuffer->flush(0, m_resourceHeapSize);
    m_resourceHeapAddress = m_resourceHeapBuffer->getDeviceAddress(device);

    m_samplerHeapBuffer = std::make_unique<Buffer>(
        allocator,
        m_samplerHeapSize,
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
        sampHeapAlign,
        VK_BUFFER_USAGE_2_DESCRIPTOR_HEAP_BIT_EXT
    );
    m_samplerMapped = m_samplerHeapBuffer->map();
    if (!m_samplerMapped) {
        throw std::runtime_error("DescriptorHeap: Failed to map sampler heap buffer!");
    }
    std::memset(m_samplerMapped, 0, static_cast<size_t>(m_samplerHeapSize));
    m_samplerHeapBuffer->flush(0, m_samplerHeapSize);
    m_samplerHeapAddress = m_samplerHeapBuffer->getDeviceAddress(device);

    m_valid = true;
    Logger::info("DescriptorHeap initialized (Resource: {} slots x {} B = {:.1f} KB, Sampler: {} slots x {} B = {:.1f} KB)",
                 m_maxResources, m_resourceStride, static_cast<double>(m_resourceHeapSize) / 1024.0,
                 m_maxSamplers, m_samplerStride, static_cast<double>(m_samplerHeapSize) / 1024.0);
#else
    (void)m_context;
    Logger::warn("DescriptorHeap: Built against Vulkan headers without VK_EXT_descriptor_heap.");
#endif
}

DescriptorHeap::~DescriptorHeap() {
    destroy();
}

void DescriptorHeap::destroy() {
    m_resourceHeapBuffer.reset();
    m_samplerHeapBuffer.reset();
    m_resourceMapped = nullptr;
    m_samplerMapped = nullptr;
    m_resourceHeapAddress = 0;
    m_samplerHeapAddress = 0;
    m_valid = false;
}

uint32_t DescriptorHeap::allocateResourceSlot() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_freeResourceSlots.empty()) {
        uint32_t slot = m_freeResourceSlots.back();
        m_freeResourceSlots.pop_back();
        return slot;
    }
    if (m_nextResourceSlot >= m_maxResources) {
        return UINT32_MAX;
    }
    return m_nextResourceSlot++;
}

void DescriptorHeap::freeResourceSlot(uint32_t slot) {
    if (slot >= m_maxResources) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_freeResourceSlots.push_back(slot);
}

uint32_t DescriptorHeap::allocateSamplerSlot() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_freeSamplerSlots.empty()) {
        uint32_t slot = m_freeSamplerSlots.back();
        m_freeSamplerSlots.pop_back();
        return slot;
    }
    if (m_nextSamplerSlot >= m_maxSamplers) {
        return UINT32_MAX;
    }
    return m_nextSamplerSlot++;
}

void DescriptorHeap::freeSamplerSlot(uint32_t slot) {
    if (slot >= m_maxSamplers) return;
    std::lock_guard<std::mutex> lock(m_mutex);
    m_freeSamplerSlots.push_back(slot);
}

void DescriptorHeap::writeSampledImage(uint32_t slot,
                                       const VkImageViewCreateInfo& viewInfo,
                                       VkImageLayout layout) {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid || slot >= m_maxResources) return;

    VkImageDescriptorInfoEXT imgInfo{ VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT };
    imgInfo.pView = &viewInfo;
    imgInfo.layout = layout;

    VkResourceDescriptorInfoEXT resInfo{ VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT };
    resInfo.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    resInfo.data.pImage = &imgInfo;

    const VkDeviceSize offset = static_cast<VkDeviceSize>(slot) * m_resourceStride;
    VkHostAddressRangeEXT dstRange{};
    dstRange.address = static_cast<uint8_t*>(m_resourceMapped) + offset;
    dstRange.size = static_cast<size_t>(m_resourceStride);

    VkResult res = m_context.pfnWriteResourceDescriptorsEXT(m_context.getDevice(), 1, &resInfo, &dstRange);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("DescriptorHeap::writeSampledImage failed with code " + std::to_string(res));
    }
    m_resourceHeapBuffer->flush(offset, m_resourceStride);
#else
    (void)slot;
    (void)viewInfo;
    (void)layout;
#endif
}

void DescriptorHeap::writeStorageImage(uint32_t slot,
                                       const VkImageViewCreateInfo& viewInfo,
                                       VkImageLayout layout) {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid || slot >= m_maxResources) return;

    VkImageDescriptorInfoEXT imgInfo{ VK_STRUCTURE_TYPE_IMAGE_DESCRIPTOR_INFO_EXT };
    imgInfo.pView = &viewInfo;
    imgInfo.layout = layout;

    VkResourceDescriptorInfoEXT resInfo{ VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT };
    resInfo.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    resInfo.data.pImage = &imgInfo;

    const VkDeviceSize offset = static_cast<VkDeviceSize>(slot) * m_resourceStride;
    VkHostAddressRangeEXT dstRange{};
    dstRange.address = static_cast<uint8_t*>(m_resourceMapped) + offset;
    dstRange.size = static_cast<size_t>(m_resourceStride);

    VkResult res = m_context.pfnWriteResourceDescriptorsEXT(m_context.getDevice(), 1, &resInfo, &dstRange);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("DescriptorHeap::writeStorageImage failed with code " + std::to_string(res));
    }
    m_resourceHeapBuffer->flush(offset, m_resourceStride);
#else
    (void)slot;
    (void)viewInfo;
    (void)layout;
#endif
}

void DescriptorHeap::writeBuffer(uint32_t slot,
                                 VkDescriptorType type,
                                 VkDeviceAddress address,
                                 VkDeviceSize size) {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid || slot >= m_maxResources) return;

    VkDeviceAddressRangeEXT addrRange{ address, size };
    VkResourceDescriptorInfoEXT resInfo{ VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT };
    resInfo.type = type;
    resInfo.data.pAddressRange = &addrRange;

    const VkDeviceSize offset = static_cast<VkDeviceSize>(slot) * m_resourceStride;
    VkHostAddressRangeEXT dstRange{};
    dstRange.address = static_cast<uint8_t*>(m_resourceMapped) + offset;
    dstRange.size = static_cast<size_t>(m_resourceStride);

    VkResult res = m_context.pfnWriteResourceDescriptorsEXT(m_context.getDevice(), 1, &resInfo, &dstRange);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("DescriptorHeap::writeBuffer failed with code " + std::to_string(res));
    }
    m_resourceHeapBuffer->flush(offset, m_resourceStride);
#else
    (void)slot;
    (void)type;
    (void)address;
    (void)size;
#endif
}

void DescriptorHeap::writeAccelerationStructure(uint32_t slot,
                                                VkDeviceAddress asAddress,
                                                VkDeviceSize size) {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid || slot >= m_maxResources) return;

    VkDeviceAddressRangeEXT addrRange{ asAddress, size };
    VkResourceDescriptorInfoEXT resInfo{ VK_STRUCTURE_TYPE_RESOURCE_DESCRIPTOR_INFO_EXT };
    resInfo.type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    resInfo.data.pAddressRange = &addrRange;

    const VkDeviceSize offset = static_cast<VkDeviceSize>(slot) * m_resourceStride;
    VkHostAddressRangeEXT dstRange{};
    dstRange.address = static_cast<uint8_t*>(m_resourceMapped) + offset;
    dstRange.size = static_cast<size_t>(m_resourceStride);

    VkResult res = m_context.pfnWriteResourceDescriptorsEXT(m_context.getDevice(), 1, &resInfo, &dstRange);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("DescriptorHeap::writeAccelerationStructure failed with code " + std::to_string(res));
    }
    m_resourceHeapBuffer->flush(offset, m_resourceStride);
#else
    (void)slot;
    (void)asAddress;
    (void)size;
#endif
}

void DescriptorHeap::writeSampler(uint32_t slot, const VkSamplerCreateInfo& samplerInfo) {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid || slot >= m_maxSamplers) return;

    const VkDeviceSize offset = static_cast<VkDeviceSize>(slot) * m_samplerStride;
    VkHostAddressRangeEXT dstRange{};
    dstRange.address = static_cast<uint8_t*>(m_samplerMapped) + offset;
    dstRange.size = static_cast<size_t>(m_samplerStride);

    VkResult res = m_context.pfnWriteSamplerDescriptorsEXT(m_context.getDevice(), 1, &samplerInfo, &dstRange);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("DescriptorHeap::writeSampler failed with code " + std::to_string(res));
    }
    m_samplerHeapBuffer->flush(offset, m_samplerStride);
#else
    (void)slot;
    (void)samplerInfo;
#endif
}

void DescriptorHeap::bind(VkCommandBuffer cmd) const {
#ifdef VK_EXT_descriptor_heap
    if (!m_valid) return;

    VkBindHeapInfoEXT resBind{ VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT };
    resBind.heapRange = { m_resourceHeapAddress, m_resourceHeapSize };
    resBind.reservedRangeOffset = m_resourceReservedOffset;
    resBind.reservedRangeSize = m_resourceReservedSize;
    m_context.pfnCmdBindResourceHeapEXT(cmd, &resBind);

    VkBindHeapInfoEXT sampBind{ VK_STRUCTURE_TYPE_BIND_HEAP_INFO_EXT };
    sampBind.heapRange = { m_samplerHeapAddress, m_samplerHeapSize };
    sampBind.reservedRangeOffset = m_samplerReservedOffset;
    sampBind.reservedRangeSize = m_samplerReservedSize;
    m_context.pfnCmdBindSamplerHeapEXT(cmd, &sampBind);
#else
    (void)cmd;
#endif
}

uint32_t DescriptorHeap::getActiveResourceCount() const noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_nextResourceSlot - static_cast<uint32_t>(m_freeResourceSlots.size());
}

uint32_t DescriptorHeap::getActiveSamplerCount() const noexcept {
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_nextSamplerSlot - static_cast<uint32_t>(m_freeSamplerSlots.size());
}

} // namespace pathways
