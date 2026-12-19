#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

namespace pathways {

struct HeightStampDelta {
    uint32_t x0 = 0u;
    uint32_t y0 = 0u;
    uint32_t width = 0u;
    uint32_t height = 0u;
    std::vector<uint16_t> xorMask;
};

/// 16-bit quantized terrain heightfield supporting self-inverse XOR elevation
/// stamps (`base ^ mask ^ mask == base`) and pure-geometry vertex extraction.
class TerrainXorStampMap {
public:
    TerrainXorStampMap(uint32_t width, uint32_t height, float minHeightMeters, float maxHeightMeters);

    void initializeFromFloatHeights(const std::vector<float>& heights);

    [[nodiscard]] HeightStampDelta bakeStampFromHeightDelta(
        uint32_t x0,
        uint32_t y0,
        uint32_t w,
        uint32_t h,
        const std::vector<float>& deltaMeters) const;

    void applyStampXor(const HeightStampDelta& stamp);

    [[nodiscard]] float sampleHeight(uint32_t x, uint32_t y) const noexcept;
    [[nodiscard]] uint16_t sampleQuantized(uint32_t x, uint32_t y) const noexcept;
    [[nodiscard]] const std::vector<uint16_t>& quantizedData() const noexcept { return m_quantized; }

    void extractVertexPositions(
        std::vector<glm::vec4>& outPositions,
        float cellSizeMeters,
        const glm::vec3& originWorld = glm::vec3(0.0f)) const;

    [[nodiscard]] uint32_t countBitMismatches(const std::vector<uint16_t>& reference) const noexcept;

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] float lsbMeters() const noexcept;

private:
    [[nodiscard]] uint16_t quantizeHeight(float h) const noexcept;
    [[nodiscard]] float dequantizeHeight(uint16_t q) const noexcept;

    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    float m_minHeight = 0.0f;
    float m_maxHeight = 1.0f;
    std::vector<uint16_t> m_quantized;
};

} // namespace pathways
