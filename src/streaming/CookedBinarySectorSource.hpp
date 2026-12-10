#pragma once

#include "streaming/WorldSector.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace pathways {

struct CookedWorldCookConfig {
    std::string outputDir;
    SectorCoord centerSector{ 0, 0 };
    int32_t loadRadiusSectors = 4;
    uint32_t horizonCascadeCount = 6u;
    int32_t horizonRingRadiusTiles = 2;
    uint32_t workerThreads = 8u;
    std::string worldTime = "day";
    int32_t lightsPerSector = -1;
};

struct CookedWorldMetadata {
    bool hasMetadata = false;
    std::string worldTime = "day";
    int32_t loadRadiusSectors = 2;
    int32_t lightsPerSector = -1;
    double sectorSizeMeters = 160.0;
    bool supportsHorizonCascades = false;
    uint32_t horizonCascadeCount = 0u;
    int32_t horizonRingRadiusTiles = 2;
};

struct CookedWorldCookStats {
    uint32_t sectorsCooked = 0u;
    uint32_t horizonTilesCooked = 0u;
    uint64_t uncompressedBytes = 0ull;
    uint64_t compressedBytes = 0ull;
    double elapsedMs = 0.0;
};

struct CookedStreamingStats {
    uint64_t chunksLoadedFromDisk = 0ull;
    uint64_t chunksFallbackGenerated = 0ull;
    uint64_t checksumFailures = 0ull;
    uint64_t diskCompressedBytesRead = 0ull;
    uint64_t diskUncompressedBytesRead = 0ull;
    double totalReadTimeMs = 0.0;
};

/// Offline/CLI helper: cooks an IWorldSectorSource (procedural or USD) into
/// zlib-compressed `.pwchunk` sector/horizon files + `world.pwmanifest`.
[[nodiscard]] CookedWorldCookStats cookWorldToDirectory(
    const IWorldSectorSource& source,
    const CookedWorldCookConfig& cfg);

/// Reads pre-cooked `.pwmanifest` + zlib `.pwchunk` files from disk with FNV-1a
/// checksum verification and zero runtime Cluster-DAG construction overhead.
/// Optionally falls back to another `IWorldSectorSource` if a tile outside the
/// cooked bounds is requested.
class CookedBinarySectorSource final : public IWorldSectorSource {
public:
    explicit CookedBinarySectorSource(
        const std::string& cookedDir,
        std::shared_ptr<const IWorldSectorSource> fallbackSource = nullptr);
    ~CookedBinarySectorSource() override = default;

    CookedBinarySectorSource(const CookedBinarySectorSource&) = delete;
    CookedBinarySectorSource& operator=(const CookedBinarySectorSource&) = delete;

    [[nodiscard]] bool isValid() const noexcept { return m_valid; }
    [[nodiscard]] double sectorSizeMeters() const noexcept override { return m_sectorSizeMeters; }
    [[nodiscard]] bool supportsHorizonCascades() const noexcept override { return m_supportsHorizonCascades; }

    [[nodiscard]] const std::vector<SharedDagPrototype>& sharedDagPrototypes() const noexcept override {
        return m_sharedDagPrototypes;
    }
    [[nodiscard]] const std::vector<SharedMeshPrototype>& sharedMeshPrototypes() const noexcept override {
        return m_sharedMeshPrototypes;
    }

    [[nodiscard]] SectorPayload generateSector(SectorCoord coord) const override;
    [[nodiscard]] SectorPayload generateHorizonTile(HorizonTileCoord coord) const override;

    [[nodiscard]] CookedStreamingStats getStats() const noexcept;
    [[nodiscard]] uint32_t indexedChunkCount() const noexcept { return m_indexedChunks; }
    [[nodiscard]] const CookedWorldMetadata& metadata() const noexcept { return m_worldMeta; }
    void setFallbackSource(std::shared_ptr<const IWorldSectorSource> fallback) noexcept {
        m_fallbackSource = std::move(fallback);
    }

    static std::string sectorChunkFilename(SectorCoord coord);
    static std::string horizonChunkFilename(HorizonTileCoord coord);

private:
    bool loadManifest();
    bool readAndDecodeChunk(const std::string& filePath,
                            int32_t expectedX,
                            int32_t expectedZ,
                            uint32_t expectedLod,
                            SectorPayload& outPayload) const;

    std::string m_cookedDir;
    std::shared_ptr<const IWorldSectorSource> m_fallbackSource;
    bool m_valid = false;
    double m_sectorSizeMeters = 160.0;
    uint64_t m_worldSeed = 0ull;
    bool m_supportsHorizonCascades = false;
    uint32_t m_maxHorizonLod = 0u;
    uint32_t m_indexedChunks = 0u;
    CookedWorldMetadata m_worldMeta{};

    std::vector<SharedDagPrototype> m_sharedDagPrototypes;
    std::vector<SharedMeshPrototype> m_sharedMeshPrototypes;

    mutable std::atomic<uint64_t> m_chunksLoadedFromDisk{ 0ull };
    mutable std::atomic<uint64_t> m_chunksFallbackGenerated{ 0ull };
    mutable std::atomic<uint64_t> m_checksumFailures{ 0ull };
    mutable std::atomic<uint64_t> m_diskCompressedBytesRead{ 0ull };
    mutable std::atomic<uint64_t> m_diskUncompressedBytesRead{ 0ull };
    mutable std::atomic<uint64_t> m_totalReadNs{ 0ull };
};

} // namespace pathways
