#pragma once

#include "vulkan/Buffer.hpp"
#include "vulkan/VulkanContext.hpp"

#include <vulkan/vulkan.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace pathways {

/// Native Vulkan 1.4+ VK_EXT_descriptor_heap manager owning unified GPU resource
/// and sampler descriptor heaps with O(1) slot allocation and direct CPU writes.
class DescriptorHeap {
public:
    DescriptorHeap(const VulkanContext& context,
                   uint32_t maxResources = 16384,
                   uint32_t maxSamplers = 256);
    ~DescriptorHeap();

    DescriptorHeap(const DescriptorHeap&) = delete;
    DescriptorHeap& operator=(const DescriptorHeap&) = delete;

    [[nodiscard]] bool isValid() const noexcept { return m_valid; }

    [[nodiscard]] uint32_t allocateResourceSlot();
    void freeResourceSlot(uint32_t slot);

    [[nodiscard]] uint32_t allocateSamplerSlot();
    void freeSamplerSlot(uint32_t slot);

    void writeSampledImage(uint32_t slot,
                           const VkImageViewCreateInfo& viewInfo,
                           VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    void writeStorageImage(uint32_t slot,
                           const VkImageViewCreateInfo& viewInfo,
                           VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL);
    void writeBuffer(uint32_t slot,
                     VkDescriptorType type,
                     VkDeviceAddress address,
                     VkDeviceSize size);
    void writeAccelerationStructure(uint32_t slot,
                                    VkDeviceAddress asAddress,
                                    VkDeviceSize size = 0);
    void writeSampler(uint32_t slot, const VkSamplerCreateInfo& samplerInfo);

    /// Binds both resource and sampler descriptor heaps to the command buffer.
    void bind(VkCommandBuffer cmd) const;

    [[nodiscard]] VkDeviceSize getResourceStride() const noexcept { return m_resourceStride; }
    [[nodiscard]] VkDeviceSize getSamplerStride() const noexcept { return m_samplerStride; }
    [[nodiscard]] VkDeviceAddress getResourceHeapAddress() const noexcept { return m_resourceHeapAddress; }
    [[nodiscard]] VkDeviceAddress getSamplerHeapAddress() const noexcept { return m_samplerHeapAddress; }
    [[nodiscard]] VkDeviceSize getResourceHeapSize() const noexcept { return m_resourceHeapSize; }
    [[nodiscard]] VkDeviceSize getSamplerHeapSize() const noexcept { return m_samplerHeapSize; }
    [[nodiscard]] uint32_t getMaxResources() const noexcept { return m_maxResources; }
    [[nodiscard]] uint32_t getMaxSamplers() const noexcept { return m_maxSamplers; }
    [[nodiscard]] uint32_t getActiveResourceCount() const noexcept;
    [[nodiscard]] uint32_t getActiveSamplerCount() const noexcept;

private:
    void destroy();

    const VulkanContext& m_context;
    bool m_valid = false;

    uint32_t m_maxResources = 0;
    uint32_t m_maxSamplers = 0;
    VkDeviceSize m_resourceStride = 0;
    VkDeviceSize m_samplerStride = 0;
    VkDeviceSize m_resourceReservedOffset = 0;
    VkDeviceSize m_resourceReservedSize = 0;
    VkDeviceSize m_resourceHeapSize = 0;
    VkDeviceSize m_samplerReservedOffset = 0;
    VkDeviceSize m_samplerReservedSize = 0;
    VkDeviceSize m_samplerHeapSize = 0;

    std::unique_ptr<Buffer> m_resourceHeapBuffer;
    std::unique_ptr<Buffer> m_samplerHeapBuffer;
    void* m_resourceMapped = nullptr;
    void* m_samplerMapped = nullptr;
    VkDeviceAddress m_resourceHeapAddress = 0;
    VkDeviceAddress m_samplerHeapAddress = 0;

    mutable std::mutex m_mutex;
    uint32_t m_nextResourceSlot = 0;
    uint32_t m_nextSamplerSlot = 0;
    std::vector<uint32_t> m_freeResourceSlots;
    std::vector<uint32_t> m_freeSamplerSlots;
};

} // namespace pathways
