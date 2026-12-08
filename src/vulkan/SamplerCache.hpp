#pragma once

#include <vulkan/vulkan.h>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace pathways {

struct SamplerDesc {
    VkFilter magFilter = VK_FILTER_LINEAR;
    VkFilter minFilter = VK_FILTER_LINEAR;
    VkSamplerMipmapMode mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    VkSamplerAddressMode addressU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    VkSamplerAddressMode addressW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    bool anisotropyEnable = false;
    float maxAnisotropy = 1.0f;
    float minLod = 0.0f;
    float maxLod = VK_LOD_CLAMP_NONE;
    VkBorderColor borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;

    bool operator==(const SamplerDesc&) const = default;

    [[nodiscard]] VkSamplerCreateInfo toCreateInfo() const noexcept {
        VkSamplerCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        info.magFilter = magFilter;
        info.minFilter = minFilter;
        info.mipmapMode = mipmapMode;
        info.addressModeU = addressU;
        info.addressModeV = addressV;
        info.addressModeW = addressW;
        info.mipLodBias = 0.0f;
        info.anisotropyEnable = anisotropyEnable ? VK_TRUE : VK_FALSE;
        info.maxAnisotropy = anisotropyEnable ? maxAnisotropy : 1.0f;
        info.compareEnable = VK_FALSE;
        info.compareOp = VK_COMPARE_OP_ALWAYS;
        info.minLod = minLod;
        info.maxLod = maxLod;
        info.borderColor = borderColor;
        info.unnormalizedCoordinates = VK_FALSE;
        return info;
    }
};

struct SamplerDescHash {
    size_t operator()(const SamplerDesc& d) const noexcept {
        auto hashCombine = [](size_t& seed, uint64_t val) {
            seed ^= static_cast<size_t>(val) + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        };
        auto fBits = [](float f) -> uint32_t {
            return (f == 0.0f) ? 0u : std::bit_cast<uint32_t>(f);
        };
        size_t h = 0;
        hashCombine(h, static_cast<uint64_t>(d.magFilter));
        hashCombine(h, static_cast<uint64_t>(d.minFilter));
        hashCombine(h, static_cast<uint64_t>(d.mipmapMode));
        hashCombine(h, static_cast<uint64_t>(d.addressU));
        hashCombine(h, static_cast<uint64_t>(d.addressV));
        hashCombine(h, static_cast<uint64_t>(d.addressW));
        hashCombine(h, static_cast<uint64_t>(d.anisotropyEnable ? 1u : 0u));
        hashCombine(h, static_cast<uint64_t>(fBits(d.maxAnisotropy)));
        hashCombine(h, static_cast<uint64_t>(fBits(d.minLod)));
        hashCombine(h, static_cast<uint64_t>(fBits(d.maxLod)));
        hashCombine(h, static_cast<uint64_t>(d.borderColor));
        return h;
    }
};

/// Deduplicated immutable sampler pool indexed sequentially for descriptor heaps.
class SamplerCache {
public:
    struct Entry {
        VkSampler sampler = VK_NULL_HANDLE;
        uint32_t index = 0;
        VkSamplerCreateInfo createInfo{};
    };

    explicit SamplerCache(VkDevice device);
    ~SamplerCache();

    SamplerCache(const SamplerCache&) = delete;
    SamplerCache& operator=(const SamplerCache&) = delete;

    Entry getOrCreate(const SamplerDesc& desc);

    /// Matches Pathways' standard scene texture sampler configuration.
    [[nodiscard]] static SamplerDesc makeSceneDefault(uint32_t mipLevels, bool isHdr) noexcept;

    [[nodiscard]] uint32_t getCount() const;
    [[nodiscard]] const std::vector<Entry>& getEntries() const noexcept { return m_entries; }

    void destroy();

private:
    VkDevice m_device = VK_NULL_HANDLE;
    mutable std::mutex m_mutex;
    std::vector<Entry> m_entries;
    std::unordered_map<SamplerDesc, uint32_t, SamplerDescHash> m_lookup;
};

} // namespace pathways
