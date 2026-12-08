#include "vulkan/SamplerCache.hpp"

#include <stdexcept>
#include <string>

namespace pathways {

SamplerCache::SamplerCache(VkDevice device)
    : m_device(device) {
}

SamplerCache::~SamplerCache() {
    destroy();
}

void SamplerCache::destroy() {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_device != VK_NULL_HANDLE) {
        for (const auto& entry : m_entries) {
            if (entry.sampler != VK_NULL_HANDLE) {
                vkDestroySampler(m_device, entry.sampler, nullptr);
            }
        }
    }
    m_entries.clear();
    m_lookup.clear();
}

SamplerCache::Entry SamplerCache::getOrCreate(const SamplerDesc& desc) {
    std::lock_guard<std::mutex> lock(m_mutex);
    if (auto it = m_lookup.find(desc); it != m_lookup.end()) {
        return m_entries[it->second];
    }

    VkSamplerCreateInfo ci = desc.toCreateInfo();
    VkSampler sampler = VK_NULL_HANDLE;
    VkResult res = vkCreateSampler(m_device, &ci, nullptr, &sampler);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("SamplerCache: vkCreateSampler failed with code " + std::to_string(res));
    }

    uint32_t index = static_cast<uint32_t>(m_entries.size());
    Entry entry{ sampler, index, ci };
    m_entries.push_back(entry);
    m_lookup.emplace(desc, index);
    return entry;
}

SamplerDesc SamplerCache::makeSceneDefault(uint32_t mipLevels, bool isHdr) noexcept {
    SamplerDesc desc{};
    desc.magFilter = VK_FILTER_LINEAR;
    desc.minFilter = VK_FILTER_LINEAR;
    desc.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    desc.addressU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    desc.addressV = isHdr ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
    desc.addressW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    const bool enableAniso = (!isHdr && mipLevels > 1u);
    desc.anisotropyEnable = enableAniso;
    desc.maxAnisotropy = enableAniso ? 8.0f : 1.0f;
    desc.minLod = 0.0f;
    desc.maxLod = static_cast<float>(mipLevels > 0u ? mipLevels : 1u);
    desc.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    return desc;
}

uint32_t SamplerCache::getCount() const {
    std::lock_guard<std::mutex> lock(m_mutex);
    return static_cast<uint32_t>(m_entries.size());
}

} // namespace pathways
