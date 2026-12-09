#pragma once

#include "streaming/WorldSector.hpp"

#include <cstdint>

namespace pathways {

enum class BvhStressMode : uint8_t {
    StreamingChurn100k = 0,
    SahTorture = 1
};

struct BvhStressConfig {
    BvhStressMode mode = BvhStressMode::StreamingChurn100k;
    uint64_t worldSeed = 0x4256485354524553ull; // "BVHSTRES"
    double sectorSizeMeters = 160.0;
    uint32_t instancesPerSector = 4000u; // Used by StreamingChurn100k (25 sectors x 4000 = 100k)
};

/// Pure-geometry open-world BVH stress test generator (100% opaque triangles, zero alpha cards).
/// - StreamingChurn100k: 100k+ shared-BLAS & unique-landmark instances for TLAS/streaming churn.
/// - SahTorture: Long diagonal 3D cables, teapot-in-stadium cages, and oblique overlapping slabs.
class BvhStressSectorSource final : public IWorldSectorSource {
public:
    explicit BvhStressSectorSource(const BvhStressConfig& config = {});

    [[nodiscard]] double sectorSizeMeters() const noexcept override { return m_config.sectorSizeMeters; }
    [[nodiscard]] const std::vector<SharedMeshPrototype>& sharedMeshPrototypes() const noexcept override {
        return m_sharedMeshes;
    }
    [[nodiscard]] SectorPayload generateSector(SectorCoord coord) const override;
    [[nodiscard]] bool supportsHorizonCascades() const noexcept override { return false; }
    [[nodiscard]] const BvhStressConfig& config() const noexcept { return m_config; }

private:
    BvhStressConfig m_config{};
    std::vector<SharedMeshPrototype> m_sharedMeshes;
};

} // namespace pathways
