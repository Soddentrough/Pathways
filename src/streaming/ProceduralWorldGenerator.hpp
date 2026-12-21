#pragma once

#include "streaming/WorldSector.hpp"

#include <cstdint>

namespace pathways {

struct ProceduralWorldConfig {
    uint64_t worldSeed = 0x5041544857415953ull; // "PATHWAYS"
    double sectorSizeMeters = 250.0;
    uint32_t terrainSubdivisions = 16u;
    uint32_t buildingsPerSector = 4u;
    uint32_t foliageClustersPerSector = 6u;
    uint32_t localLightsPerSector = 2u;
    uint32_t lowResTexSize = 16u;
    uint32_t highResTexSize = 128u;
    bool includeHighResTextureUpgrade = true;
    bool enableMeshletClusterLods = true;
    bool enableVirtualizedClusterDags = false;
    bool enablePartitionedCellBvh = true;
    bool enableProxyBvh = true;
    bool useFiniteRadiusLights = false;
    bool emitHorizonAnalyticalLights = false;
    uint32_t dynamicSwarmPerSector = 0u;
};

/// Deterministic, thread-safe procedural open-world sector generator using purely geometric
/// terrain tiles, architectural landmarks, and 3D canopy clusters (zero legacy alpha cards).
class ProceduralWorldGenerator final : public IWorldSectorSource {
public:
    explicit ProceduralWorldGenerator(const ProceduralWorldConfig& config = {});

    [[nodiscard]] double sectorSizeMeters() const noexcept override { return m_config.sectorSizeMeters; }
    [[nodiscard]] const std::vector<SharedDagPrototype>& sharedDagPrototypes() const noexcept override {
        return m_sharedPrototypes;
    }
    [[nodiscard]] const std::vector<SharedMeshPrototype>& sharedMeshPrototypes() const noexcept override {
        return m_sharedMeshes;
    }
    [[nodiscard]] SectorPayload generateSector(SectorCoord coord) const override;
    [[nodiscard]] bool supportsHorizonCascades() const noexcept override { return true; }
    [[nodiscard]] SectorPayload generateHorizonTile(HorizonTileCoord coord) const override;
    [[nodiscard]] const ProceduralWorldConfig& config() const noexcept { return m_config; }

    /// Continuous multi-octave heightfield sampled in double precision so neighboring
    /// sector tiles and cascaded LOD rings stitch seamlessly across 64-bit world coordinates.
    [[nodiscard]] static double sampleHeight(uint64_t seed, double wx, double wz) noexcept;

    /// Continuous world-space biome/elevation albedo lookup so neighboring sectors and
    /// cross-LOD horizon tiles share seamless terrain coloration with zero grid borders.
    [[nodiscard]] static glm::vec3 sampleBiomeColor(uint64_t seed, double wx, double wz, double height) noexcept;

    /// Smooth multi-frequency forest density in [0, 1] used to blend distant LOD 5..6
    /// terrain albedo with aggregate canopy cover.
    [[nodiscard]] static float sampleForestDensity(uint64_t seed, double wx, double wz, double height) noexcept;

private:
    ProceduralWorldConfig m_config{};
    std::vector<SharedDagPrototype> m_sharedPrototypes;
    std::vector<SharedMeshPrototype> m_sharedMeshes;
};

} // namespace pathways
