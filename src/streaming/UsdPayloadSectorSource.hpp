#pragma once

#include "streaming/WorldSector.hpp"
#include "streaming/MeshletClusterBuilder.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace pathways {

struct UsdPayloadWorldConfig {
    std::string rootStagePath;
    double sectorSizeMeters = 250.0;
    bool enableMeshletClusterLods = true;
    MeshletClusterConfig clusterConfig{};
};

/// Native OpenUSD Payload sector source. Opens the root stage with UsdStage::LoadNone
/// and streams individual `/World/Sector_<x>_<z>` payloads on demand via Load/Unload
/// so multi-kilometer USD stages never reside fully in CPU memory.
class UsdPayloadSectorSource final : public IWorldSectorSource {
public:
    explicit UsdPayloadSectorSource(const UsdPayloadWorldConfig& config);
    ~UsdPayloadSectorSource() override;

    UsdPayloadSectorSource(const UsdPayloadSectorSource&) = delete;
    UsdPayloadSectorSource& operator=(const UsdPayloadSectorSource&) = delete;

    [[nodiscard]] double sectorSizeMeters() const noexcept override { return m_config.sectorSizeMeters; }
    [[nodiscard]] SectorPayload generateSector(SectorCoord coord) const override;

    [[nodiscard]] bool isOpen() const noexcept;
    [[nodiscard]] size_t indexedSectorCount() const noexcept;
    static bool isUsdPayloadWorldStage(const std::string& stagePath);

private:
    struct Impl;
    UsdPayloadWorldConfig m_config{};
    std::unique_ptr<Impl> m_impl;
};

} // namespace pathways
