#pragma once

#include "streaming/WorldSector.hpp"
#include "scene/DynamicSceneRegistry.hpp"

#include <glm/glm.hpp>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pathways {

struct WorldStreamerConfig {
    int32_t loadRadiusSectors = 2;
    int32_t unloadRadiusSectors = 3;
    int32_t highResTexRadiusSectors = 1;
    double originRebaseThresholdMeters = 512.0;
    uint32_t workerThreadCount = 2u;
    uint32_t maxCompletedSectorsIngestedPerFrame = 2u;
    uint32_t maxSectorsUnloadedPerFrame = 0u; // 0 = unlimited (unit-test compatible); Engine caps per-frame unloads

    // Cascaded Horizon LOD rings (LOD 1..horizonCascadeCount cover distant terrain/HLODs out to 25+ km)
    uint32_t horizonCascadeCount = 0u;    // 0 = flat LOD 0 only; >0 enables nested quadtree cascades
    int32_t horizonRingRadiusTiles = 2;   // Half-width in tiles per cascade ring (2 -> 5x5 tiles per ring)

    // Hardware 6-bit complementary stochastic RT LOD cross-fade (opt-in via Config::world_stochastic_lod)
    bool enableStochasticLodFade = false;
    float lodCrossFadeDurationSec = 0.45f;

    // Screen-space projected geometric error hysteresis for Cluster-LOD cuts
    float lodPromoteErrorPx = 1.5f;
    float lodDemoteErrorPx = 0.8f;
    float viewportHeightPx = 1080.0f;
    float cameraFovDegrees = 60.0f;

    // Opt-in continuous Page-DAG sliding tau_budget VRAM controller
    bool enableContinuousPageBudget = false;
    uint64_t pageDagVramBudgetBytes = 512ull * 1024ull * 1024ull;
    float slidingTauMinPx = 0.5f;
    float slidingTauMaxPx = 8.0f;
    float slidingTauMaxStepPerFrame = 0.25f;
};

struct WorldStreamerStats {
    uint32_t activeSectors = 0u;
    uint32_t generatingSectors = 0u;
    uint32_t streamingSectors = 0u;
    uint32_t residentSectors = 0u;
    uint32_t highResUpgradedSectors = 0u;
    uint32_t activeHorizonTiles = 0u;
    uint32_t residentHorizonTiles = 0u;
    uint32_t visibleHorizonTiles = 0u;
    uint64_t horizonSwapsTotal = 0u;
    uint32_t activeCrossFades = 0u;
    uint64_t crossFadesCompletedTotal = 0u;
    double horizonDrawDistanceMeters = 0.0;
    uint32_t activeClusterGroups = 0u;
    uint32_t fineClustersResident = 0u;
    uint64_t clusterPromotionsTotal = 0u;
    uint64_t clusterDemotionsTotal = 0u;
    uint32_t activeDagNodes = 0u;
    uint32_t sharedPrototypeBlasCount = 0u;
    uint32_t sharedGroveBlasCount = 0u;
    uint32_t detailCellBlasCount = 0u;
    uint32_t proxyCellBlasCount = 0u;
    uint32_t forestGroveInstances = 0u;
    uint64_t visibleTrees = 0u;
    uint64_t viewportTrees = 0u;
    uint64_t sectorsLoadedTotal = 0u;
    uint64_t sectorsUnloadedTotal = 0u;
    uint64_t originRebasesTotal = 0u;
    double currentSlidingTauPx = 1.0;
    float detailOccluderSpanMeters = 0.0f;
    float detailFeatureRadiusMeters = 0.0f;
    float proxyOverlapMarginMeters = 0.0f;
    float lod0KeepRadiusMeters = 0.0f;
    float cameraClearanceToDetailMeters = 0.0f;
    float maxDetailResidentRadiusMeters = 0.0f;
    SectorCoord currentCameraSector{};
    glm::dvec3 currentWorldOrigin{0.0};
};

/// Standalone, engine-agnostic multi-threaded open-world sector streamer driving
/// DynamicSceneRegistry with hysteresis loading, background worker generation,
/// near-ring mip upgrades, and floating-origin rebasing.
class WorldStreamer {
public:
    WorldStreamer(DynamicSceneRegistry& registry,
                  const IWorldSectorSource& source,
                  const WorldStreamerConfig& config = {});
    ~WorldStreamer();

    WorldStreamer(const WorldStreamer&) = delete;
    WorldStreamer& operator=(const WorldStreamer&) = delete;

    void update(const glm::dvec3& cameraWorldPos, uint64_t frameIndex, float deltaTimeSec = 1.0f / 60.0f);
    void shutdown(uint64_t retireTimeline);
    void setStochasticLodFadeEnabled(bool enabled) noexcept { m_config.enableStochasticLodFade = enabled; }

    [[nodiscard]] const WorldStreamerStats& stats() const noexcept { return m_stats; }
    [[nodiscard]] const WorldStreamerConfig& config() const noexcept { return m_config; }
    [[nodiscard]] SectorCoord worldPosToSectorCoord(const glm::dvec3& worldPos) const noexcept;
    [[nodiscard]] uint64_t countTreesInFrustum(const glm::dvec3& camWorldPos,
                                               const glm::vec3& camForward,
                                               const glm::vec3& camRight,
                                               const glm::vec3& camUp,
                                               float fovYDeg,
                                               float aspect) const noexcept;

private:
    enum class SectorStage : uint8_t {
        Generating = 0,
        Streaming = 1,
        Resident = 2
    };

    struct PendingJob {
        SectorCoord coord{};
        uint32_t lod = 0u;
        uint64_t jobToken = 0u;
    };

    struct CompletedJob {
        uint64_t jobToken = 0u;
        uint32_t lod = 0u;
        SectorPayload payload{};
    };

    enum class ClusterLodState : uint8_t {
        CoarseOnly = 0,
        StreamingFine = 1,
        FadingToFine = 2,
        FineActive = 3,
        FadingToCoarse = 4
    };

    struct ClusterGroupRuntime {
        ClusterLodState state = ClusterLodState::CoarseOnly;
        MeshHandle coarseMesh{};
        InstanceHandle coarseInstance{};
        MaterialHandle material{};
        glm::dmat4 worldTransform{1.0};
        glm::vec3 localBoundsCenter{0.0f};
        float localBoundsRadius = 1.0f;
        double coarseErrorMeters = 0.0;
        uint32_t visibilityMask = 0xFFu;
        uint32_t basePriority = 100u;
        float fadeProgress = 0.0f;
        uint32_t coarseFadeMask = 0xFFu;
        uint32_t fineFadeMask = 0u;

        std::vector<MeshDesc> fineClusterPayloads;
        std::vector<MeshHandle> fineMeshes;
        std::vector<InstanceHandle> fineInstances;
    };

    struct CrossFadeTransition {
        bool refining = true; // true: parent -> 4 children; false: 4 children -> parent
        float progress = 0.0f;
        uint32_t seedHash = 0u;
    };

    struct SharedPrototypeRuntime {
        const ClusterDag* dag = nullptr;
        std::vector<MeshHandle> nodeMeshes;
        glm::vec3 localMin{0.0f};
        glm::vec3 localMax{0.0f};
        float verticalSpan = 0.0f;
        float featureRadius = 0.0f;
        float maxSelfError = 0.0f;
    };

    struct SharedMeshRuntime {
        MeshHandle mesh{};
        uint32_t lodTier = 0u;
        uint32_t treeCount = 0u;
        float footprintRadius = 0.0f;
        glm::vec3 localMin{0.0f};
        glm::vec3 localMax{0.0f};
        float verticalSpan = 0.0f;
        float featureRadius = 0.0f;
    };

    struct SharedMeshInstRuntime {
        InstanceHandle handle{};
        uint32_t prototypeId = 0u;
        glm::dvec3 worldCenter{0.0};
        float boundsRadius = 1.0f;
        uint32_t treeCount = 0u;
        uint32_t visibilityMask = 0xFFu;
    };

    struct DagInstanceRuntime {
        bool isSharedPrototype = false;
        uint32_t prototypeId = 0u;
        std::vector<MeshHandle> ownedNodeMeshes;
        std::vector<InstanceHandle> nodeInstances;
        std::vector<ClusterLodCutMetadata> nodeMetas;
        std::vector<uint8_t> nodeIsRoot;
        uint32_t visibilityMask = 0xFFu;
        bool allNodesResident = false;
    };

    struct SectorEntry {
        SectorCoord coord{};
        uint32_t lod = 0u;
        SectorStage stage = SectorStage::Generating;
        uint64_t jobToken = 0u;
        uint32_t basePriority = 100u;
        bool visible = true;
        uint32_t visibilityMask = 0xFFu;
        bool highResRequested = false;
        bool highResPromoted = false;

        std::vector<TextureHandle> textures;
        std::vector<SectorTextureAsset> highResPendingTextures;
        std::vector<MaterialHandle> materials;
        std::vector<MeshHandle> meshes;
        std::vector<InstanceHandle> instances;
        std::vector<SectorLightAsset> lightAssets;
        std::vector<LightHandle> lights;
        std::vector<ClusterGroupRuntime> clusterGroups;
        std::vector<DagInstanceRuntime> dagInstances;
        std::vector<SharedMeshInstRuntime> sharedMeshInstances;
        std::vector<MergedTreeSubclusterBounds> mergedTreeClusters;
        std::vector<glm::dvec3> heroTreePositions;
        uint32_t detailCellMeshes = 0u;
        uint32_t proxyCellMeshes = 0u;
        bool hasDetailOnly = false;
        glm::dvec3 detailOnlyAabbMin{0.0};
        glm::dvec3 detailOnlyAabbMax{0.0};
        float maxDetailOccluderSpan = 0.0f;
        float maxDetailFeatureRadius = 0.0f;
        float maxProxyDiscrepancy = 0.0f;
    };

    void workerLoop();
    void ingestPayload(SectorEntry& entry, SectorPayload&& payload, uint32_t basePrio, bool createHidden);
    void evaluateEntryResidency(SectorEntry& entry, bool allowHighRes, uint64_t frameIndex,
                                uint64_t retireTimeline, const glm::dvec3& cameraWorldPos,
                                double projScale, float deltaTimeSec);
    void applyEntryVisibilityMask(SectorEntry& entry, uint32_t mask, bool countSwap = false);
    void releaseSectorResources(SectorEntry& entry, uint64_t retireTimeline, bool countAsEviction = false);

    DynamicSceneRegistry& m_registry;
    const IWorldSectorSource& m_source;
    WorldStreamerConfig m_config{};
    WorldStreamerStats m_stats{};

    std::unordered_map<uint32_t, SharedPrototypeRuntime> m_sharedPrototypes;
    std::unordered_map<uint32_t, SharedMeshRuntime> m_sharedMeshes;
    std::unordered_map<SectorCoord, SectorEntry, SectorCoordHash> m_sectors;
    std::unordered_map<HorizonTileCoord, SectorEntry, HorizonTileCoordHash> m_horizonTiles;
    std::unordered_map<HorizonTileCoord, CrossFadeTransition, HorizonTileCoordHash> m_activeFades;
    uint64_t m_nextJobToken = 0u;
    uint64_t m_lastFrameIndex = 0u;
    bool m_isShutdown = false;

    std::mutex m_queueMutex;
    std::condition_variable m_queueCv;
    std::deque<PendingJob> m_pendingJobs;
    std::deque<CompletedJob> m_completedJobs;
    bool m_stopWorkers = false;
    std::vector<std::thread> m_workers;
};

} // namespace pathways
