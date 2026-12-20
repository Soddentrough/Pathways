#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace pathways {

struct PageDagNodeDesc {
    uint32_t pageId = 0u;
    uint32_t parentPageId = UINT32_MAX; // UINT32_MAX = root page (always pinned resident)
    uint32_t level = 0u;
    glm::dvec3 boundsCenter{0.0};
    double boundsRadius = 1.0;
    double geomErrorMeters = 1.0;
    uint64_t estimatedGpuBytes = 0u;
};

enum class ContinuousPageState : uint8_t {
    Unloaded = 0,
    Loading = 1,
    Resident = 2
};

struct ContinuousBudgetConfig {
    uint64_t vramBudgetBytes = 512ull * 1024ull * 1024ull;
    double baseTauPx = 1.0;
    double minTauPx = 0.5;
    double maxTauPx = 8.0;
    double hysteresisRatio = 1.25;
    double highWaterPressure = 0.88;
    double lowWaterPressure = 0.72;
    double kp = 0.35;
    double maxTauStepPerFrame = 0.25;
    uint32_t maxPageLoadsPerFrame = 8u;
    uint32_t maxPageEvictionsPerFrame = 8u;
    bool hitBasedStreaming = false;      // Opt-in GPC 2026 hit-based feedback + ray-cone error weighting
    uint32_t hitGraceFrames = 16u;       // Frames a hit page stays protected from unhit demotion
    double unhitErrorScale = 0.15;       // Distance-error multiplier for unhit pages when hitBasedStreaming is enabled
    double hitDemandDecay = 0.85;        // Per-frame decay applied to cone-weighted hit priority
};

struct ContinuousStreamerStats {
    double currentTauPx = 1.0;
    uint64_t residentBytes = 0u;
    uint64_t budgetBytes = 0u;
    uint32_t residentPages = 0u;
    uint32_t loadingPages = 0u;
    uint32_t activeCutPages = 0u;
    uint32_t hitProtectedPages = 0u;
    uint64_t promotionsTotal = 0u;
    uint64_t evictionsTotal = 0u;
    bool prefixInvariantValid = true;
};

/// Monotonic prefix Page-DAG streamer with sliding tau_budget VRAM regulation
/// and watertight active cut extraction.
class ContinuousPageDagStreamer {
public:
    explicit ContinuousPageDagStreamer(const ContinuousBudgetConfig& cfg = {});

    void registerPage(const PageDagNodeDesc& desc);
    void markPageLoaded(uint32_t pageId);

    /// Records GPU ray-hit demand for a page/cluster-group (GPC 2026 hit-based streaming).
    /// coneErrorScale: 1.0 = normal primary ray, <1.0 = sharper detail needed (zoom/mirror/shadow),
    ///                 >1.0 = relaxed detail acceptable (rough diffuse/blurry reflection/AO).
    void recordHitDemand(uint32_t pageId, double coneErrorScale = 1.0);
    void setHitBasedStreaming(bool enabled) noexcept { m_config.hitBasedStreaming = enabled; }

    void update(
        const glm::dvec3& cameraWorldPos,
        double projScale,
        uint64_t externalUsedBytes = 0u,
        bool immediateLoad = false);

    [[nodiscard]] bool verifyPrefixAndCutInvariant() const noexcept;

    [[nodiscard]] const ContinuousStreamerStats& stats() const noexcept { return m_stats; }
    [[nodiscard]] const std::vector<uint32_t>& activeCut() const noexcept { return m_activeCut; }
    [[nodiscard]] ContinuousPageState getPageState(uint32_t pageId) const noexcept;

    void setBudgetBytes(uint64_t budgetBytes) noexcept {
        m_config.vramBudgetBytes = budgetBytes;
        m_stats.budgetBytes = budgetBytes;
    }

private:
    struct NodeRuntime {
        PageDagNodeDesc desc{};
        ContinuousPageState state = ContinuousPageState::Unloaded;
        double lastErrPx = 0.0;
        double hitDemandScale = 0.0;     // Inverse coneErrorScale (higher = needs sharper detail)
        uint32_t framesSinceHit = 1000u; // Frames elapsed since last ray hit on this node or descendant
        std::vector<uint32_t> children;
    };

    void propagateHitDemandToAncestors(uint32_t pageId, double propagatedScale) noexcept;

    void rebuildActiveCut() noexcept;
    void collectCutRecursive(uint32_t pageId, std::vector<uint32_t>& outCut) const;
    [[nodiscard]] bool verifySubtreeCutCoverage(uint32_t pageId, const std::unordered_map<uint32_t, bool>& cutSet) const noexcept;

    ContinuousBudgetConfig m_config{};
    ContinuousStreamerStats m_stats{};
    double m_currentTauPx = 1.0;

    std::unordered_map<uint32_t, NodeRuntime> m_nodes;
    std::vector<uint32_t> m_roots;
    std::vector<uint32_t> m_activeCut;
};

} // namespace pathways
