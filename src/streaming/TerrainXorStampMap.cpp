#include "streaming/TerrainXorStampMap.hpp"

#include <algorithm>
#include <cmath>

namespace pathways {

TerrainXorStampMap::TerrainXorStampMap(
    uint32_t width,
    uint32_t height,
    float minHeightMeters,
    float maxHeightMeters)
    : m_width(width),
      m_height(height),
      m_minHeight(minHeightMeters),
      m_maxHeight(std::max(maxHeightMeters, minHeightMeters + 1e-3f)),
      m_quantized(static_cast<size_t>(width) * height, 0u) {
}

uint16_t TerrainXorStampMap::quantizeHeight(float h) const noexcept {
    const float t = std::clamp((h - m_minHeight) / (m_maxHeight - m_minHeight), 0.0f, 1.0f);
    return static_cast<uint16_t>(std::lround(t * 65535.0f));
}

float TerrainXorStampMap::dequantizeHeight(uint16_t q) const noexcept {
    const float t = static_cast<float>(q) / 65535.0f;
    return m_minHeight + t * (m_maxHeight - m_minHeight);
}

float TerrainXorStampMap::lsbMeters() const noexcept {
    return (m_maxHeight - m_minHeight) / 65535.0f;
}

void TerrainXorStampMap::initializeFromFloatHeights(const std::vector<float>& heights) {
    const size_t n = static_cast<size_t>(m_width) * m_height;
    m_quantized.resize(n, 0u);
    const size_t count = std::min(n, heights.size());
    for (size_t i = 0; i < count; ++i) {
        m_quantized[i] = quantizeHeight(heights[i]);
    }
}

HeightStampDelta TerrainXorStampMap::bakeStampFromHeightDelta(
    uint32_t x0,
    uint32_t y0,
    uint32_t w,
    uint32_t h,
    const std::vector<float>& deltaMeters) const
{
    HeightStampDelta stamp{};
    stamp.x0 = x0;
    stamp.y0 = y0;
    stamp.width = w;
    stamp.height = h;
    stamp.xorMask.resize(static_cast<size_t>(w) * h, 0u);

    for (uint32_t dy = 0; dy < h; ++dy) {
        const uint32_t gy = y0 + dy;
        if (gy >= m_height) {
            continue;
        }
        for (uint32_t dx = 0; dx < w; ++dx) {
            const uint32_t gx = x0 + dx;
            if (gx >= m_width) {
                continue;
            }
            const size_t si = static_cast<size_t>(dy) * w + dx;
            const size_t gi = static_cast<size_t>(gy) * m_width + gx;
            const uint16_t qBase = m_quantized[gi];
            const float delta = (si < deltaMeters.size()) ? deltaMeters[si] : 0.0f;
            const uint16_t qStamped = quantizeHeight(dequantizeHeight(qBase) + delta);
            stamp.xorMask[si] = static_cast<uint16_t>(qStamped ^ qBase);
        }
    }
    return stamp;
}

void TerrainXorStampMap::applyStampXor(const HeightStampDelta& stamp) {
    for (uint32_t dy = 0; dy < stamp.height; ++dy) {
        const uint32_t gy = stamp.y0 + dy;
        if (gy >= m_height) {
            continue;
        }
        for (uint32_t dx = 0; dx < stamp.width; ++dx) {
            const uint32_t gx = stamp.x0 + dx;
            if (gx >= m_width) {
                continue;
            }
            const size_t si = static_cast<size_t>(dy) * stamp.width + dx;
            const size_t gi = static_cast<size_t>(gy) * m_width + gx;
            if (si < stamp.xorMask.size()) {
                m_quantized[gi] ^= stamp.xorMask[si];
            }
        }
    }
}

uint16_t TerrainXorStampMap::sampleQuantized(uint32_t x, uint32_t y) const noexcept {
    if (m_width == 0u || m_height == 0u) {
        return 0u;
    }
    const uint32_t cx = std::min(x, m_width - 1u);
    const uint32_t cy = std::min(y, m_height - 1u);
    return m_quantized[static_cast<size_t>(cy) * m_width + cx];
}

float TerrainXorStampMap::sampleHeight(uint32_t x, uint32_t y) const noexcept {
    return dequantizeHeight(sampleQuantized(x, y));
}

void TerrainXorStampMap::extractVertexPositions(
    std::vector<glm::vec4>& outPositions,
    float cellSizeMeters,
    const glm::vec3& originWorld) const
{
    outPositions.clear();
    outPositions.reserve(static_cast<size_t>(m_width) * m_height);
    for (uint32_t iz = 0; iz < m_height; ++iz) {
        for (uint32_t ix = 0; ix < m_width; ++ix) {
            outPositions.emplace_back(
                originWorld.x + static_cast<float>(ix) * cellSizeMeters,
                originWorld.y + sampleHeight(ix, iz),
                originWorld.z + static_cast<float>(iz) * cellSizeMeters,
                1.0f);
        }
    }
}

uint32_t TerrainXorStampMap::countBitMismatches(const std::vector<uint16_t>& reference) const noexcept {
    const size_t n = std::min(m_quantized.size(), reference.size());
    uint32_t mismatches = static_cast<uint32_t>(
        (m_quantized.size() > reference.size()) ? (m_quantized.size() - reference.size()) : (reference.size() - m_quantized.size()));
    for (size_t i = 0; i < n; ++i) {
        if (m_quantized[i] != reference[i]) {
            ++mismatches;
        }
    }
    return mismatches;
}

} // namespace pathways
