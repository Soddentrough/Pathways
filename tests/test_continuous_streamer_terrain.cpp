#include "streaming/ContinuousPageDagStreamer.hpp"
#include "streaming/TerrainXorStampMap.hpp"

#include <glm/glm.hpp>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace pathways;

namespace {

void checkTrue(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

void buildQuadtreePageDag(ContinuousPageDagStreamer& streamer, uint64_t bytesPerPage) {
    // 4-level quadtree: L0 (1 root) + L1 (4) + L2 (16) + L3 (64) = 85 pages
    uint32_t nextId = 0u;
    struct GridNode {
        uint32_t id;
        double cx;
        double cz;
        double halfSize;
    };

    std::vector<GridNode> parents;
    PageDagNodeDesc root{};
    root.pageId = nextId++;
    root.parentPageId = UINT32_MAX;
    root.level = 0u;
    root.boundsCenter = glm::dvec3(0.0, 0.0, 0.0);
    root.boundsRadius = 1000.0;
    root.geomErrorMeters = 32.0;
    root.estimatedGpuBytes = bytesPerPage;
    streamer.registerPage(root);
    parents.push_back({ root.pageId, 0.0, 0.0, 500.0 });

    for (uint32_t level = 1u; level <= 3u; ++level) {
        std::vector<GridNode> nextParents;
        const double err = 32.0 / static_cast<double>(1u << level);
        for (const auto& p : parents) {
            const double childHalf = p.halfSize * 0.5;
            for (int dz = -1; dz <= 1; dz += 2) {
                for (int dx = -1; dx <= 1; dx += 2) {
                    const double cx = p.cx + static_cast<double>(dx) * childHalf;
                    const double cz = p.cz + static_cast<double>(dz) * childHalf;
                    PageDagNodeDesc desc{};
                    desc.pageId = nextId++;
                    desc.parentPageId = p.id;
                    desc.level = level;
                    desc.boundsCenter = glm::dvec3(cx, 0.0, cz);
                    desc.boundsRadius = childHalf * 1.41421356;
                    desc.geomErrorMeters = err;
                    desc.estimatedGpuBytes = bytesPerPage;
                    streamer.registerPage(desc);
                    nextParents.push_back({ desc.pageId, cx, cz, childHalf });
                }
            }
        }
        parents = std::move(nextParents);
    }
}

} // namespace

int main() {
    std::cout << "=== WP-1F Continuous Page-DAG Streamer, Sliding tau_budget & XOR Terrain Stamps Test ===" << std::endl;

    // -------------------------------------------------------------------------
    // Test 1: 4-level Quadtree Page-DAG Monotonic Prefix & Watertight Cut
    // -------------------------------------------------------------------------
    {
        ContinuousBudgetConfig cfg{};
        cfg.vramBudgetBytes = 128ull * 1024ull * 1024ull; // generous budget
        cfg.baseTauPx = 1.0;
        cfg.maxPageLoadsPerFrame = 8u;
        cfg.maxPageEvictionsPerFrame = 8u;
        ContinuousPageDagStreamer streamer(cfg);
        buildQuadtreePageDag(streamer, 1024ull * 1024ull); // 1 MB/page -> 85 MB max

        // Fly in from 3000m -> 20m over 30 frames, then fly out to 4000m over 30 frames
        uint32_t peakResident = 0u;
        for (int f = 0; f < 60; ++f) {
            const double dist = (f < 30)
                ? (3000.0 - static_cast<double>(f) * 98.0)
                : (60.0 + static_cast<double>(f - 30) * 130.0);
            streamer.update(glm::dvec3(0.0, 20.0, dist), 600.0, 0ull, true);
            checkTrue(streamer.verifyPrefixAndCutInvariant(), "Prefix & cut invariant must hold every frame");
            peakResident = std::max(peakResident, streamer.stats().residentPages);
        }
        checkTrue(peakResident > 20u, "Fly-in must monotonically promote deep pages");
        checkTrue(streamer.stats().residentPages < peakResident, "Fly-out must demote leaves cleanly");
        checkTrue(streamer.stats().promotionsTotal > 0u && streamer.stats().evictionsTotal > 0u,
                  "Must observe both promotions and evictions");
        std::cout << "[PASS] Test 1: 4-level Page-DAG prefix/cut invariant (peakResident=" << peakResident
                  << ", finalResident=" << streamer.stats().residentPages
                  << ", cutPages=" << streamer.stats().activeCutPages << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 2: Sliding tau_budget VRAM Regulation
    // -------------------------------------------------------------------------
    {
        ContinuousBudgetConfig cfg{};
        cfg.vramBudgetBytes = 20ull * 1024ull * 1024ull; // tight 20 MB cap (full tree is 85 MB)
        cfg.baseTauPx = 1.0;
        cfg.minTauPx = 0.5;
        cfg.maxTauPx = 8.0;
        cfg.maxTauStepPerFrame = 0.25;
        cfg.maxPageLoadsPerFrame = 12u;
        cfg.maxPageEvictionsPerFrame = 12u;
        ContinuousPageDagStreamer streamer(cfg);
        buildQuadtreePageDag(streamer, 1024ull * 1024ull);

        double prevTau = streamer.stats().currentTauPx;
        for (int f = 0; f < 40; ++f) {
            streamer.update(glm::dvec3(120.0, 15.0, 120.0), 800.0, 0ull, true);
            const auto& st = streamer.stats();
            checkTrue(st.prefixInvariantValid, "Prefix invariant must hold under tight VRAM budget");
            checkTrue(st.residentBytes <= cfg.vramBudgetBytes, "Resident bytes must stay within budget");
            checkTrue(std::abs(st.currentTauPx - prevTau) <= cfg.maxTauStepPerFrame + 1e-6,
                      "Sliding tau step must be bounded by maxTauStepPerFrame");
            prevTau = st.currentTauPx;
        }
        const double peakTau = streamer.stats().currentTauPx;
        checkTrue(peakTau > cfg.baseTauPx, "Tight budget pressure must raise sliding tau_budget");

        // Move camera far away -> pressure drops -> tau recovers toward baseTauPx
        for (int f = 0; f < 60; ++f) {
            streamer.update(glm::dvec3(0.0, 500.0, 20000.0), 800.0, 0ull, true);
            checkTrue(streamer.stats().prefixInvariantValid, "Prefix invariant must hold during tau recovery");
        }
        checkTrue(streamer.stats().currentTauPx < peakTau, "Sliding tau must recover when pressure drops");
        std::cout << "[PASS] Test 2: Sliding tau_budget regulation (peakTau=" << peakTau
                  << ", recoveredTau=" << streamer.stats().currentTauPx
                  << ", residentMB=" << (streamer.stats().residentBytes / (1024.0 * 1024.0)) << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 2b: Hit-Based DAG Streaming & Ray-Cone Error Correction (GPC 2026)
    // -------------------------------------------------------------------------
    {
        ContinuousBudgetConfig cfg{};
        cfg.vramBudgetBytes = 64ull * 1024ull * 1024ull;
        cfg.hitBasedStreaming = true;
        cfg.unhitErrorScale = 0.05;
        cfg.hitGraceFrames = 10u;
        cfg.maxPageLoadsPerFrame = 8u;
        cfg.maxPageEvictionsPerFrame = 8u;

        ContinuousPageDagStreamer hitStreamer(cfg);
        buildQuadtreePageDag(hitStreamer, 1024ull * 1024ull);

        // Without hits, close camera keeps unhit pages strongly down-weighted
        hitStreamer.update(glm::dvec3(0.0, 15.0, 0.0), 800.0, 0ull, true);
        const uint64_t unhitBytes = hitStreamer.stats().residentBytes;

        // Hit root + child 1 with a tight scope/mirror cone (0.25x error scale -> 4x priority)
        for (int f = 0; f < 4; ++f) {
            hitStreamer.recordHitDemand(1u, 0.25);
            hitStreamer.update(glm::dvec3(0.0, 15.0, 0.0), 800.0, 0ull, true);
        }
        checkTrue(hitStreamer.stats().prefixInvariantValid, "Prefix invariant holds under hit-based streaming");
        checkTrue(hitStreamer.stats().hitProtectedPages >= 2u, "Hit page and its root ancestor must be protected");
        checkTrue(hitStreamer.stats().residentBytes >= unhitBytes, "Hit demand promotes or preserves hit pages");
        std::cout << "[PASS] Test 2b: Hit-based DAG streaming & cone weighting (unhitMB="
                  << (unhitBytes / (1024.0 * 1024.0))
                  << ", hitProtected=" << hitStreamer.stats().hitProtectedPages << ")" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Test 3: TerrainXorStampMap Bit-Exact Self-Inverse Round-Trip
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t kW = 64u;
        constexpr uint32_t kH = 64u;
        TerrainXorStampMap terrain(kW, kH, -10.0f, 120.0f);

        std::vector<float> baseHeights(static_cast<size_t>(kW) * kH);
        for (uint32_t z = 0; z < kH; ++z) {
            for (uint32_t x = 0; x < kW; ++x) {
                baseHeights[static_cast<size_t>(z) * kW + x] =
                    15.0f + 8.0f * std::sin(static_cast<float>(x) * 0.15f) * std::cos(static_cast<float>(z) * 0.15f);
            }
        }
        terrain.initializeFromFloatHeights(baseHeights);
        const std::vector<uint16_t> originalQuantized = terrain.quantizedData();

        // Bake 3 overlapping stamps (mounds & root ridges)
        auto makeRadialStamp = [&](uint32_t x0, uint32_t y0, uint32_t w, uint32_t h, float peakMeters) {
            std::vector<float> deltas(static_cast<size_t>(w) * h, 0.0f);
            const float cx = 0.5f * static_cast<float>(w);
            const float cy = 0.5f * static_cast<float>(h);
            const float rMax = std::max(1.0f, 0.5f * static_cast<float>(std::min(w, h)));
            for (uint32_t dy = 0; dy < h; ++dy) {
                for (uint32_t dx = 0; dx < w; ++dx) {
                    const float dist = std::hypot(static_cast<float>(dx) - cx, static_cast<float>(dy) - cy);
                    const float t = std::max(0.0f, 1.0f - dist / rMax);
                    deltas[static_cast<size_t>(dy) * w + dx] = peakMeters * t * t;
                }
            }
            return terrain.bakeStampFromHeightDelta(x0, y0, w, h, deltas);
        };

        const HeightStampDelta s0 = makeRadialStamp(8u, 8u, 16u, 16u, 2.5f);
        terrain.applyStampXor(s0);
        const float expectedCenterH =
            (15.0f + 8.0f * std::sin(16.0f * 0.15f) * std::cos(16.0f * 0.15f)) + 2.5f;
        checkTrue(std::abs(terrain.sampleHeight(16u, 16u) - expectedCenterH) <= terrain.lsbMeters() * 2.0f,
                  "Stamped height must match target within 2 LSB");

        const HeightStampDelta s1 = makeRadialStamp(14u, 14u, 18u, 18u, 1.2f);
        terrain.applyStampXor(s1);
        const HeightStampDelta s2 = makeRadialStamp(32u, 24u, 14u, 14u, -1.8f);
        terrain.applyStampXor(s2);

        // Extract pure-geometry terrain vertices
        std::vector<glm::vec4> verts;
        terrain.extractVertexPositions(verts, 1.0f);
        checkTrue(verts.size() == static_cast<size_t>(kW) * kH, "Extracted vertex count must match 64x64");

        // Unapply in reverse order (or any order, XOR is commutative & self-inverse!)
        terrain.applyStampXor(s2);
        terrain.applyStampXor(s1);
        terrain.applyStampXor(s0);

        checkTrue(terrain.countBitMismatches(originalQuantized) == 0u,
                  "Double-XOR stamp application must restore bit-exact uint16_t heightfield");
        std::cout << "[PASS] Test 3: TerrainXorStampMap bit-exact self-inverse round-trip (0/4096 mismatches, lsb="
                  << terrain.lsbMeters() << " m)" << std::endl;
    }

    std::cout << "=== ALL WP-1F TESTS PASSED ===" << std::endl;
    return 0;
}
