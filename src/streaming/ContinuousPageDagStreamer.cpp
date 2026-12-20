#include "streaming/ContinuousPageDagStreamer.hpp"

#include <algorithm>
#include <cmath>

namespace pathways {

ContinuousPageDagStreamer::ContinuousPageDagStreamer(const ContinuousBudgetConfig& cfg)
    : m_config(cfg),
      m_currentTauPx(std::clamp(cfg.baseTauPx, cfg.minTauPx, cfg.maxTauPx)) {
    m_stats.currentTauPx = m_currentTauPx;
    m_stats.budgetBytes = m_config.vramBudgetBytes;
}

void ContinuousPageDagStreamer::registerPage(const PageDagNodeDesc& desc) {
    auto [it, inserted] = m_nodes.try_emplace(desc.pageId);
    NodeRuntime& node = it->second;
    node.desc = desc;

    if (desc.parentPageId == UINT32_MAX) {
        if (inserted || node.state != ContinuousPageState::Resident) {
            node.state = ContinuousPageState::Resident;
            m_stats.residentBytes += desc.estimatedGpuBytes;
            ++m_stats.residentPages;
        }
        if (std::find(m_roots.begin(), m_roots.end(), desc.pageId) == m_roots.end()) {
            m_roots.push_back(desc.pageId);
        }
    } else {
        if (inserted) {
            node.state = ContinuousPageState::Unloaded;
        }
        auto pIt = m_nodes.find(desc.parentPageId);
        if (pIt != m_nodes.end()) {
            auto& ch = pIt->second.children;
            if (std::find(ch.begin(), ch.end(), desc.pageId) == ch.end()) {
                ch.push_back(desc.pageId);
            }
        }
    }

    // Link any already-registered children waiting for this parent
    for (auto& [cid, cnode] : m_nodes) {
        if (cnode.desc.parentPageId == desc.pageId) {
            if (std::find(node.children.begin(), node.children.end(), cid) == node.children.end()) {
                node.children.push_back(cid);
            }
        }
    }
}

void ContinuousPageDagStreamer::markPageLoaded(uint32_t pageId) {
    auto it = m_nodes.find(pageId);
    if (it == m_nodes.end()) {
        return;
    }
    if (it->second.state == ContinuousPageState::Loading) {
        it->second.state = ContinuousPageState::Resident;
        m_stats.residentBytes += it->second.desc.estimatedGpuBytes;
        ++m_stats.residentPages;
        if (m_stats.loadingPages > 0u) {
            --m_stats.loadingPages;
        }
    }
}

ContinuousPageState ContinuousPageDagStreamer::getPageState(uint32_t pageId) const noexcept {
    auto it = m_nodes.find(pageId);
    if (it == m_nodes.end()) {
        return ContinuousPageState::Unloaded;
    }
    return it->second.state;
}

void ContinuousPageDagStreamer::propagateHitDemandToAncestors(uint32_t pageId, double propagatedScale) noexcept {
    uint32_t curId = pageId;
    for (uint32_t depth = 0u; depth < 64u && curId != UINT32_MAX; ++depth) {
        auto it = m_nodes.find(curId);
        if (it == m_nodes.end()) {
            break;
        }
        it->second.framesSinceHit = 0u;
        it->second.hitDemandScale = std::max(it->second.hitDemandScale, propagatedScale);
        curId = it->second.desc.parentPageId;
    }
}

void ContinuousPageDagStreamer::recordHitDemand(uint32_t pageId, double coneErrorScale) {
    auto it = m_nodes.find(pageId);
    if (it == m_nodes.end()) {
        return;
    }
    const double safeConeScale = std::clamp(coneErrorScale, 0.125, 16.0);
    const double demand = 1.0 / safeConeScale;
    propagateHitDemandToAncestors(pageId, demand);
}

void ContinuousPageDagStreamer::update(
    const glm::dvec3& cameraWorldPos,
    double projScale,
    uint64_t externalUsedBytes,
    bool immediateLoad)
{
    // 1. Sliding tau_budget proportional-damped feedback
    const uint64_t totalUsed = m_stats.residentBytes + externalUsedBytes;
    const double budget = static_cast<double>(std::max<uint64_t>(1ull, m_config.vramBudgetBytes));
    const double pressure = static_cast<double>(totalUsed) / budget;

    if (pressure > m_config.highWaterPressure) {
        const double delta = std::min(
            m_config.maxTauStepPerFrame,
            m_config.kp * (pressure - m_config.highWaterPressure) * m_config.maxTauPx);
        m_currentTauPx = std::min(m_config.maxTauPx, m_currentTauPx + delta);
    } else if (pressure < m_config.lowWaterPressure) {
        const double delta = std::min(
            m_config.maxTauStepPerFrame,
            m_config.kp * (m_config.lowWaterPressure - pressure) * m_config.baseTauPx);
        m_currentTauPx = std::max(m_config.baseTauPx, m_currentTauPx - delta);
    }
    m_currentTauPx = std::clamp(m_currentTauPx, m_config.minTauPx, m_config.maxTauPx);
    m_stats.currentTauPx = m_currentTauPx;
    m_stats.budgetBytes = m_config.vramBudgetBytes;

    // 2. Evaluate projected screen-space geometric error for all registered pages
    uint32_t hitProtected = 0u;
    for (auto& [id, node] : m_nodes) {
        const double dist = std::max(
            glm::length(cameraWorldPos - node.desc.boundsCenter) - node.desc.boundsRadius,
            0.1);
        double errPx = (node.desc.geomErrorMeters / dist) * projScale;
        if (m_config.hitBasedStreaming) {
            if (node.framesSinceHit <= m_config.hitGraceFrames && node.hitDemandScale > 0.0) {
                errPx *= std::max(node.hitDemandScale, m_config.unhitErrorScale);
                ++hitProtected;
            } else {
                errPx *= m_config.unhitErrorScale;
            }
            node.framesSinceHit = (node.framesSinceHit < UINT32_MAX) ? (node.framesSinceHit + 1u) : UINT32_MAX;
            node.hitDemandScale *= m_config.hitDemandDecay;
        }
        node.lastErrPx = errPx;
    }
    m_stats.hitProtectedPages = hitProtected;

    // 3. Monotonic prefix eviction (only leaves of the resident/loading prefix)
    auto isLeafOfPrefix = [&](const NodeRuntime& node) -> bool {
        for (uint32_t cid : node.children) {
            auto cit = m_nodes.find(cid);
            if (cit != m_nodes.end() && cit->second.state != ContinuousPageState::Unloaded) {
                return false;
            }
        }
        return true;
    };

    const double demoteThresh = m_currentTauPx / std::max(1.01, m_config.hysteresisRatio);
    uint32_t evictionsThisFrame = 0u;
    while (evictionsThisFrame < m_config.maxPageEvictionsPerFrame) {
        const bool overBudget = (m_stats.residentBytes + externalUsedBytes) > m_config.vramBudgetBytes;

        uint32_t bestEvictId = UINT32_MAX;
        double lowestErr = 1e30;
        for (const auto& [id, node] : m_nodes) {
            if (node.desc.parentPageId == UINT32_MAX || node.state != ContinuousPageState::Resident) {
                continue;
            }
            if (!isLeafOfPrefix(node)) {
                continue;
            }
            if (overBudget || node.lastErrPx < demoteThresh) {
                if (node.lastErrPx < lowestErr) {
                    lowestErr = node.lastErrPx;
                    bestEvictId = id;
                }
            }
        }

        if (bestEvictId == UINT32_MAX) {
            break;
        }

        NodeRuntime& ev = m_nodes.at(bestEvictId);
        ev.state = ContinuousPageState::Unloaded;
        if (m_stats.residentBytes >= ev.desc.estimatedGpuBytes) {
            m_stats.residentBytes -= ev.desc.estimatedGpuBytes;
        } else {
            m_stats.residentBytes = 0u;
        }
        if (m_stats.residentPages > 0u) {
            --m_stats.residentPages;
        }
        ++m_stats.evictionsTotal;
        ++evictionsThisFrame;
    }

    // 4. Monotonic prefix promotion (only unloaded nodes whose parent is Resident)
    const double promoteThresh = m_currentTauPx * std::max(1.0, m_config.hysteresisRatio);
    struct PromoteCandidate {
        uint32_t pageId = 0u;
        double priority = 0.0;
    };
    std::vector<PromoteCandidate> candidates;
    for (const auto& [id, node] : m_nodes) {
        if (node.desc.parentPageId == UINT32_MAX || node.state != ContinuousPageState::Unloaded) {
            continue;
        }
        auto pIt = m_nodes.find(node.desc.parentPageId);
        if (pIt == m_nodes.end() || pIt->second.state != ContinuousPageState::Resident) {
            continue;
        }
        if (node.lastErrPx > promoteThresh) {
            candidates.push_back({ id, node.lastErrPx / std::max(0.01, m_currentTauPx) });
        }
    }

    std::sort(candidates.begin(), candidates.end(),
              [](const PromoteCandidate& a, const PromoteCandidate& b) {
                  return a.priority > b.priority;
              });

    uint32_t loadsThisFrame = 0u;
    for (const auto& cand : candidates) {
        if (loadsThisFrame >= m_config.maxPageLoadsPerFrame) {
            break;
        }
        NodeRuntime& node = m_nodes.at(cand.pageId);
        if ((m_stats.residentBytes + externalUsedBytes + node.desc.estimatedGpuBytes) > m_config.vramBudgetBytes) {
            continue;
        }
        if (immediateLoad) {
            node.state = ContinuousPageState::Resident;
            m_stats.residentBytes += node.desc.estimatedGpuBytes;
            ++m_stats.residentPages;
        } else {
            node.state = ContinuousPageState::Loading;
            ++m_stats.loadingPages;
        }
        ++m_stats.promotionsTotal;
        ++loadsThisFrame;
    }

    // 5. Recompute watertight active cut and verify prefix invariant
    rebuildActiveCut();
    m_stats.activeCutPages = static_cast<uint32_t>(m_activeCut.size());
    m_stats.prefixInvariantValid = verifyPrefixAndCutInvariant();
}

void ContinuousPageDagStreamer::collectCutRecursive(uint32_t pageId, std::vector<uint32_t>& outCut) const {
    auto it = m_nodes.find(pageId);
    if (it == m_nodes.end() || it->second.state != ContinuousPageState::Resident) {
        return;
    }
    const NodeRuntime& node = it->second;

    bool canRefine = !node.children.empty() && (node.lastErrPx > m_currentTauPx);
    if (canRefine) {
        for (uint32_t cid : node.children) {
            auto cit = m_nodes.find(cid);
            if (cit == m_nodes.end() || cit->second.state != ContinuousPageState::Resident) {
                canRefine = false;
                break;
            }
        }
    }

    if (canRefine) {
        for (uint32_t cid : node.children) {
            collectCutRecursive(cid, outCut);
        }
    } else {
        outCut.push_back(pageId);
    }
}

void ContinuousPageDagStreamer::rebuildActiveCut() noexcept {
    m_activeCut.clear();
    for (uint32_t rootId : m_roots) {
        collectCutRecursive(rootId, m_activeCut);
    }
}

bool ContinuousPageDagStreamer::verifySubtreeCutCoverage(
    uint32_t pageId,
    const std::unordered_map<uint32_t, bool>& cutSet) const noexcept
{
    if (cutSet.contains(pageId)) {
        // Ensure no descendant is also in the cut
        auto it = m_nodes.find(pageId);
        if (it == m_nodes.end()) {
            return false;
        }
        for (uint32_t cid : it->second.children) {
            if (cutSet.contains(cid)) {
                return false;
            }
        }
        return true;
    }
    auto it = m_nodes.find(pageId);
    if (it == m_nodes.end() || it->second.children.empty()) {
        return false;
    }
    for (uint32_t cid : it->second.children) {
        if (!verifySubtreeCutCoverage(cid, cutSet)) {
            return false;
        }
    }
    return true;
}

bool ContinuousPageDagStreamer::verifyPrefixAndCutInvariant() const noexcept {
    // 1. Every root must be Resident
    for (uint32_t rootId : m_roots) {
        auto it = m_nodes.find(rootId);
        if (it == m_nodes.end() || it->second.state != ContinuousPageState::Resident) {
            return false;
        }
    }

    // 2. Every non-root Resident or Loading node must have a Resident parent
    for (const auto& [id, node] : m_nodes) {
        if (node.desc.parentPageId == UINT32_MAX) {
            continue;
        }
        if (node.state != ContinuousPageState::Unloaded) {
            auto pIt = m_nodes.find(node.desc.parentPageId);
            if (pIt == m_nodes.end() || pIt->second.state != ContinuousPageState::Resident) {
                return false;
            }
        }
    }

    // 3. Watertight cut coverage: every root is covered without overlap
    std::unordered_map<uint32_t, bool> cutSet;
    cutSet.reserve(m_activeCut.size());
    for (uint32_t id : m_activeCut) {
        if (cutSet.contains(id)) {
            return false;
        }
        cutSet[id] = true;
    }
    for (uint32_t rootId : m_roots) {
        if (!verifySubtreeCutCoverage(rootId, cutSet)) {
            return false;
        }
    }
    return true;
}

} // namespace pathways
