#include "streaming/ClusterDagBuilder.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace pathways {

namespace {

struct QuantizedPosKey {
    int64_t x = 0;
    int64_t y = 0;
    int64_t z = 0;

    bool operator==(const QuantizedPosKey& o) const noexcept {
        return x == o.x && y == o.y && z == o.z;
    }
};

struct QuantizedPosHash {
    size_t operator()(const QuantizedPosKey& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 73856093ull;
        h ^= static_cast<uint64_t>(k.y) * 19349663ull;
        h ^= static_cast<uint64_t>(k.z) * 83492791ull;
        h ^= (h >> 33u);
        h *= 0xff51afd7ed558ccdull;
        return static_cast<size_t>(h ^ (h >> 33u));
    }
};

QuantizedPosKey makePosKey(const glm::vec3& p) noexcept {
    constexpr double kInvQuant = 10000.0; // 0.1 mm weld tolerance
    return QuantizedPosKey{
        static_cast<int64_t>(std::llround(static_cast<double>(p.x) * kInvQuant)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.y) * kInvQuant)),
        static_cast<int64_t>(std::llround(static_cast<double>(p.z) * kInvQuant))
    };
}

uint64_t makeEdgeKey(uint32_t a, uint32_t b) noexcept {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    return (static_cast<uint64_t>(lo) << 32u) | static_cast<uint64_t>(hi);
}

uint32_t expandBits10(uint32_t v) noexcept {
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v << 8u))  & 0x0300F00Fu;
    v = (v | (v << 4u))  & 0x030C30C3u;
    v = (v | (v << 2u))  & 0x09249249u;
    return v;
}

uint32_t morton3D10(const glm::vec3& p, const glm::vec3& bMin, const glm::vec3& bMax) noexcept {
    const glm::vec3 extent = glm::max(bMax - bMin, glm::vec3(1e-5f));
    const glm::vec3 u = glm::clamp((p - bMin) / extent, glm::vec3(0.0f), glm::vec3(1.0f));
    const uint32_t x = std::min(1023u, static_cast<uint32_t>(u.x * 1023.0f));
    const uint32_t y = std::min(1023u, static_cast<uint32_t>(u.y * 1023.0f));
    const uint32_t z = std::min(1023u, static_cast<uint32_t>(u.z * 1023.0f));
    return (expandBits10(x) << 2u) | (expandBits10(y) << 1u) | expandBits10(z);
}

struct CornerAttr {
    glm::vec3 pos{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    glm::vec2 uv{0.0f};
};

struct ClusterTri {
    CornerAttr v[3];
    uint32_t materialId = 0u;
    uint32_t spatial[3]{0u, 0u, 0u};
};

struct SphereBounds {
    glm::vec3 center{0.0f};
    float radius = 0.0f;
};

SphereBounds computeTriListBounds(const std::vector<ClusterTri>& tris) {
    if (tris.empty()) return {};
    glm::vec3 bMin(std::numeric_limits<float>::max());
    glm::vec3 bMax(std::numeric_limits<float>::lowest());
    for (const ClusterTri& t : tris) {
        for (int i = 0; i < 3; ++i) {
            bMin = glm::min(bMin, t.v[i].pos);
            bMax = glm::max(bMax, t.v[i].pos);
        }
    }
    const glm::vec3 center = 0.5f * (bMin + bMax);
    float maxR2 = 0.0f;
    for (const ClusterTri& t : tris) {
        for (int i = 0; i < 3; ++i) {
            const glm::vec3 d = t.v[i].pos - center;
            maxR2 = std::max(maxR2, glm::dot(d, d));
        }
    }
    return { center, std::max(std::sqrt(maxR2), 1e-4f) };
}

SphereBounds encloseSpheres(const std::vector<SphereBounds>& spheres) {
    if (spheres.empty()) return {};
    glm::vec3 bMin(std::numeric_limits<float>::max());
    glm::vec3 bMax(std::numeric_limits<float>::lowest());
    for (const SphereBounds& s : spheres) {
        bMin = glm::min(bMin, s.center - glm::vec3(s.radius));
        bMax = glm::max(bMax, s.center + glm::vec3(s.radius));
    }
    const glm::vec3 center = 0.5f * (bMin + bMax);
    float radius = 1e-4f;
    for (const SphereBounds& s : spheres) {
        radius = std::max(radius, glm::length(s.center - center) + s.radius);
    }
    return { center, radius };
}

// Symmetric 4x4 double-precision Garland-Heckbert plane quadric (upper triangle 10 scalars).
struct Quadric {
    double m[10]{}; // [a2, ab, ac, ad, b2, bc, bd, c2, cd, d2]
    double weight = 0.0;

    void addPlane(const glm::dvec3& n, double d, double w) noexcept {
        const double a = n.x;
        const double b = n.y;
        const double c = n.z;
        m[0] += w * a * a;
        m[1] += w * a * b;
        m[2] += w * a * c;
        m[3] += w * a * d;
        m[4] += w * b * b;
        m[5] += w * b * c;
        m[6] += w * b * d;
        m[7] += w * c * c;
        m[8] += w * c * d;
        m[9] += w * d * d;
        weight += w;
    }

    Quadric& operator+=(const Quadric& o) noexcept {
        for (int i = 0; i < 10; ++i) m[i] += o.m[i];
        weight += o.weight;
        return *this;
    }

    Quadric operator+(const Quadric& o) const noexcept {
        Quadric r = *this;
        r += o;
        return r;
    }

    double evaluate(const glm::dvec3& p) const noexcept {
        const double x = p.x;
        const double y = p.y;
        const double z = p.z;
        return m[0] * x * x + 2.0 * m[1] * x * y + 2.0 * m[2] * x * z + 2.0 * m[3] * x +
               m[4] * y * y + 2.0 * m[5] * y * z + 2.0 * m[6] * y +
               m[7] * z * z + 2.0 * m[8] * z + m[9];
    }

    bool solveOptimal(glm::dvec3& outPos) const noexcept {
        // Upper-left 3x3 symmetric matrix A and RHS -b = [-m[3], -m[6], -m[8]]
        const double a00 = m[0], a01 = m[1], a02 = m[2];
        const double a11 = m[4], a12 = m[5], a22 = m[7];

        const double c00 = a11 * a22 - a12 * a12;
        const double c01 = a02 * a12 - a01 * a22;
        const double c02 = a01 * a12 - a02 * a11;
        const double det = a00 * c00 + a01 * c01 + a02 * c02;
        if (std::abs(det) < 1e-12 * std::max(1.0, weight * weight * weight)) {
            return false;
        }
        const double invDet = 1.0 / det;
        const double c11 = a00 * a22 - a02 * a02;
        const double c12 = a01 * a02 - a00 * a12;
        const double c22 = a00 * a11 - a01 * a01;

        const double rhs0 = -m[3];
        const double rhs1 = -m[6];
        const double rhs2 = -m[8];

        outPos.x = invDet * (c00 * rhs0 + c01 * rhs1 + c02 * rhs2);
        outPos.y = invDet * (c01 * rhs0 + c11 * rhs1 + c12 * rhs2);
        outPos.z = invDet * (c02 * rhs0 + c12 * rhs1 + c22 * rhs2);
        return std::isfinite(outPos.x) && std::isfinite(outPos.y) && std::isfinite(outPos.z);
    }
};

std::vector<ClusterTri> extractNormalizedTris(const MeshDesc& in) {
    std::vector<ClusterTri> out;
    if (!in.triangles.empty()) {
        out.reserve(in.triangles.size());
        for (const TriangleGPU& t : in.triangles) {
            const glm::vec3 p0(t.v0.position);
            const glm::vec3 p1(t.v1.position);
            const glm::vec3 p2(t.v2.position);
            const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
            const float len = glm::length(cr);
            if (!(len > 1e-8f)) continue;
            const glm::vec3 faceN = cr / len;
            auto safeNorm = [&](const glm::vec3& n) {
                const float nl = glm::length(n);
                return (nl > 1e-5f) ? (n / nl) : faceN;
            };
            ClusterTri ct{};
            ct.v[0] = { p0, safeNorm(glm::vec3(t.v0.normal)), t.v0.tangent, glm::vec2(t.v0.position.w, t.v0.normal.w) };
            ct.v[1] = { p1, safeNorm(glm::vec3(t.v1.normal)), t.v1.tangent, glm::vec2(t.v1.position.w, t.v1.normal.w) };
            ct.v[2] = { p2, safeNorm(glm::vec3(t.v2.normal)), t.v2.tangent, glm::vec2(t.v2.position.w, t.v2.normal.w) };
            ct.materialId = t.materialId;
            out.push_back(ct);
        }
        return out;
    }

    const size_t triCount = in.indices.size() / 3u;
    out.reserve(triCount);
    for (size_t i = 0; i < triCount; ++i) {
        const uint32_t i0 = in.indices[i * 3u + 0u];
        const uint32_t i1 = in.indices[i * 3u + 1u];
        const uint32_t i2 = in.indices[i * 3u + 2u];
        if (i0 >= in.positions.size() || i1 >= in.positions.size() || i2 >= in.positions.size()) continue;
        const glm::vec3 p0(in.positions[i0]);
        const glm::vec3 p1(in.positions[i1]);
        const glm::vec3 p2(in.positions[i2]);
        const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
        const float len = glm::length(cr);
        if (!(len > 1e-8f)) continue;
        const glm::vec3 n = cr / len;
        ClusterTri ct{};
        ct.v[0] = { p0, n, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f), glm::vec2(0.0f) };
        ct.v[1] = { p1, n, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f), glm::vec2(1.0f, 0.0f) };
        ct.v[2] = { p2, n, glm::vec4(1.0f, 0.0f, 0.0f, 1.0f), glm::vec2(0.5f, 1.0f) };
        ct.materialId = 0u;
        out.push_back(ct);
    }
    return out;
}

MeshDesc buildMeshDescFromTris(const std::vector<ClusterTri>& tris, BLASBuildPolicy policy, bool isOpaque) {
    MeshDesc mesh{};
    mesh.blasPolicy = policy;
    mesh.isOpaque = isOpaque;
    mesh.positions.reserve(tris.size() * 3u);
    mesh.indices.reserve(tris.size() * 3u);
    mesh.triangles.reserve(tris.size());

    // Keep clean weld by position for compact BLAS vertex buffer
    std::unordered_map<QuantizedPosKey, uint32_t, QuantizedPosHash> posToVert;
    posToVert.reserve(tris.size() * 2u);

    auto internPos = [&](const glm::vec3& p) -> uint32_t {
        const QuantizedPosKey key = makePosKey(p);
        auto it = posToVert.find(key);
        if (it != posToVert.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(mesh.positions.size());
        mesh.positions.push_back(glm::vec4(p, 1.0f));
        posToVert.emplace(key, idx);
        return idx;
    };

    for (const ClusterTri& ct : tris) {
        const uint32_t i0 = internPos(ct.v[0].pos);
        const uint32_t i1 = internPos(ct.v[1].pos);
        const uint32_t i2 = internPos(ct.v[2].pos);
        if (i0 == i1 || i1 == i2 || i2 == i0) continue;

        mesh.indices.push_back(i0);
        mesh.indices.push_back(i1);
        mesh.indices.push_back(i2);

        TriangleGPU tgpu{};
        tgpu.v0.position = glm::vec4(ct.v[0].pos, ct.v[0].uv.x);
        tgpu.v1.position = glm::vec4(ct.v[1].pos, ct.v[1].uv.x);
        tgpu.v2.position = glm::vec4(ct.v[2].pos, ct.v[2].uv.x);
        tgpu.v0.normal   = glm::vec4(ct.v[0].normal, ct.v[0].uv.y);
        tgpu.v1.normal   = glm::vec4(ct.v[1].normal, ct.v[1].uv.y);
        tgpu.v2.normal   = glm::vec4(ct.v[2].normal, ct.v[2].uv.y);
        tgpu.v0.tangent  = ct.v[0].tangent;
        tgpu.v1.tangent  = ct.v[1].tangent;
        tgpu.v2.tangent  = ct.v[2].tangent;
        tgpu.materialId  = ct.materialId;
        mesh.triangles.push_back(tgpu);
    }

    return mesh;
}

std::vector<std::vector<ClusterTri>> partitionMortonClusters(
    std::vector<ClusterTri> tris,
    uint32_t maxTrianglesPerCluster)
{
    std::vector<std::vector<ClusterTri>> result;
    if (tris.empty()) return result;
    const uint32_t cap = std::max(8u, maxTrianglesPerCluster);

    glm::vec3 bMin(std::numeric_limits<float>::max());
    glm::vec3 bMax(std::numeric_limits<float>::lowest());
    std::vector<glm::vec3> centroids(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        const glm::vec3 c = (tris[i].v[0].pos + tris[i].v[1].pos + tris[i].v[2].pos) / 3.0f;
        centroids[i] = c;
        bMin = glm::min(bMin, c);
        bMax = glm::max(bMax, c);
    }

    std::vector<uint32_t> order(tris.size());
    std::iota(order.begin(), order.end(), 0u);
    std::vector<uint32_t> codes(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        codes[i] = morton3D10(centroids[i], bMin, bMax);
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        if (codes[a] != codes[b]) return codes[a] < codes[b];
        return a < b;
    });

    const size_t total = order.size();
    const size_t numClusters = (total + cap - 1u) / cap;
    result.resize(numClusters);
    for (size_t c = 0; c < numClusters; ++c) {
        const size_t begin = (c * total) / numClusters;
        const size_t end = ((c + 1u) * total) / numClusters;
        result[c].reserve(end - begin);
        for (size_t k = begin; k < end; ++k) {
            result[c].push_back(std::move(tris[order[k]]));
        }
    }
    return result;
}

struct SimplifiedGroupResult {
    std::vector<ClusterTri> tris;
    float measuredRmsError = 0.0f;
    bool reducedMeaningfully = false;
};

SimplifiedGroupResult simplifyGroupBoundaryLockedQem(
    const std::vector<std::vector<ClusterTri>>& groupClusterTris,
    const std::unordered_map<uint64_t, uint32_t>& globalEdgeCounts,
    const std::unordered_map<QuantizedPosKey, uint32_t, QuantizedPosHash>& globalPosIds,
    const ClusterDagConfig& cfg)
{
    SimplifiedGroupResult out{};
    size_t totalInputTris = 0u;
    for (const auto& ct : groupClusterTris) totalInputTris += ct.size();
    if (totalInputTris == 0u) return out;

    // Gather group triangles and map local vertices [0..N-1] via global spatial vertex IDs.
    std::vector<ClusterTri> tris;
    tris.reserve(totalInputTris);
    std::unordered_map<uint32_t, uint32_t> globalToLocal;
    std::vector<uint32_t> localToGlobal;
    std::vector<glm::vec3> localPos;
    std::unordered_map<uint64_t, uint32_t> groupEdgeCounts;

    auto getLocalVert = [&](const glm::vec3& p) -> uint32_t {
        const auto gIt = globalPosIds.find(makePosKey(p));
        const uint32_t gId = (gIt != globalPosIds.end()) ? gIt->second : 0u;
        auto lIt = globalToLocal.find(gId);
        if (lIt != globalToLocal.end()) return lIt->second;
        const uint32_t lId = static_cast<uint32_t>(localPos.size());
        globalToLocal.emplace(gId, lId);
        localToGlobal.push_back(gId);
        localPos.push_back(p);
        return lId;
    };

    for (const auto& clusterTris : groupClusterTris) {
        for (ClusterTri t : clusterTris) {
            t.spatial[0] = getLocalVert(t.v[0].pos);
            t.spatial[1] = getLocalVert(t.v[1].pos);
            t.spatial[2] = getLocalVert(t.v[2].pos);
            if (t.spatial[0] == t.spatial[1] || t.spatial[1] == t.spatial[2] || t.spatial[2] == t.spatial[0]) {
                continue;
            }
            groupEdgeCounts[makeEdgeKey(localToGlobal[t.spatial[0]], localToGlobal[t.spatial[1]])]++;
            groupEdgeCounts[makeEdgeKey(localToGlobal[t.spatial[1]], localToGlobal[t.spatial[2]])]++;
            groupEdgeCounts[makeEdgeKey(localToGlobal[t.spatial[2]], localToGlobal[t.spatial[0]])]++;
            tris.push_back(std::move(t));
        }
    }

    const size_t numVerts = localPos.size();
    const size_t startActiveTris = tris.size();
    if (startActiveTris <= 8u || numVerts < 4u) {
        out.tris = std::move(tris);
        return out;
    }

    // Lock every spatial vertex incident to an edge whose incidence differs from the level-wide
    // global mesh (group-exterior inter-cluster seam), or open border when configured.
    std::vector<bool> locked(numVerts, false);
    for (const auto& kv : groupEdgeCounts) {
        const auto gIt = globalEdgeCounts.find(kv.first);
        const uint32_t globalCnt = (gIt != globalEdgeCounts.end()) ? gIt->second : kv.second;
        const bool exteriorShared = (kv.second < globalCnt);
        const bool openBorder = (globalCnt == 1u) && cfg.lockOpenMeshBorders;
        if (exteriorShared || openBorder) {
            const uint32_t ga = static_cast<uint32_t>(kv.first >> 32u);
            const uint32_t gb = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
            auto ita = globalToLocal.find(ga);
            auto itb = globalToLocal.find(gb);
            if (ita != globalToLocal.end()) locked[ita->second] = true;
            if (itb != globalToLocal.end()) locked[itb->second] = true;
        }
    }

    // Build initial Garland-Heckbert plane quadrics + crease/material boundary penalty quadrics.
    std::vector<Quadric> quadrics(numVerts);
    std::vector<std::vector<uint32_t>> vertTris(numVerts);
    std::vector<bool> triAlive(tris.size(), true);
    std::vector<glm::vec3> triFaceNormals(tris.size());

    struct EdgeFace {
        uint32_t triIdx;
    };
    std::unordered_map<uint64_t, std::vector<uint32_t>> localEdgeTris;
    localEdgeTris.reserve(tris.size() * 2u);

    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(tris.size()); ++ti) {
        const ClusterTri& t = tris[ti];
        const glm::dvec3 p0(localPos[t.spatial[0]]);
        const glm::dvec3 p1(localPos[t.spatial[1]]);
        const glm::dvec3 p2(localPos[t.spatial[2]]);
        const glm::dvec3 cr = glm::cross(p1 - p0, p2 - p0);
        const double area2 = glm::length(cr);
        if (!(area2 > 1e-12)) {
            triAlive[ti] = false;
            continue;
        }
        const glm::dvec3 n = cr / area2;
        const double area = 0.5 * area2;
        const double d = -glm::dot(n, p0);
        triFaceNormals[ti] = glm::vec3(n);

        for (int k = 0; k < 3; ++k) {
            const uint32_t v = t.spatial[k];
            quadrics[v].addPlane(n, d, area);
            vertTris[v].push_back(ti);
            const uint32_t vNext = t.spatial[(k + 1) % 3];
            localEdgeTris[makeEdgeKey(v, vNext)].push_back(ti);
        }
    }

    // Add perpendicular crease/material-seam quadrics to preserve crisp ridges & checker borders.
    for (const auto& kv : localEdgeTris) {
        const uint32_t va = static_cast<uint32_t>(kv.first >> 32u);
        const uint32_t vb = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
        const std::vector<uint32_t>& adj = kv.second;
        bool isCrease = (adj.size() != 2u);
        if (adj.size() == 2u) {
            const float dNorm = glm::dot(triFaceNormals[adj[0]], triFaceNormals[adj[1]]);
            if (dNorm < cfg.creaseAngleCosThreshold || tris[adj[0]].materialId != tris[adj[1]].materialId) {
                isCrease = true;
            }
        }
        if (isCrease && !adj.empty()) {
            const glm::dvec3 pa(localPos[va]);
            const glm::dvec3 pb(localPos[vb]);
            const glm::dvec3 eVec = pb - pa;
            const double eLen = glm::length(eVec);
            if (eLen > 1e-8) {
                const glm::dvec3 fn(triFaceNormals[adj[0]]);
                glm::dvec3 perp = glm::cross(eVec / eLen, fn);
                const double plen = glm::length(perp);
                if (plen > 1e-6) {
                    perp /= plen;
                    const double dCrease = -glm::dot(perp, pa);
                    const double w = 4.0 * eLen * eLen;
                    quadrics[va].addPlane(perp, dCrease, w);
                    quadrics[vb].addPlane(perp, dCrease, w);
                }
            }
        }
    }

    // Priority queue entries for edge collapse candidates.
    struct CollapseCandidate {
        double cost = 0.0;
        uint32_t u = 0u;
        uint32_t v = 0u;
        uint32_t versionU = 0u;
        uint32_t versionV = 0u;
        glm::vec3 targetPos{0.0f};
        bool operator>(const CollapseCandidate& o) const noexcept { return cost > o.cost; }
    };

    std::vector<uint32_t> vertVersion(numVerts, 0u);
    std::vector<bool> vertRemoved(numVerts, false);

    auto evaluateEdge = [&](uint32_t a, uint32_t b, CollapseCandidate& cand) -> bool {
        if (a == b || vertRemoved[a] || vertRemoved[b]) return false;
        const bool lockA = locked[a];
        const bool lockB = locked[b];
        if (lockA && lockB) return false;

        // Normalize direction: if A is locked, swap so U (moved/removed) is unlocked and V (kept) is locked.
        uint32_t u = a;
        uint32_t v = b;
        if (lockA) std::swap(u, v);

        const Quadric Q = quadrics[u] + quadrics[v];
        glm::dvec3 pOpt(0.0);
        if (locked[v]) {
            pOpt = glm::dvec3(localPos[v]);
        } else if (!Q.solveOptimal(pOpt)) {
            const glm::dvec3 pa(localPos[u]);
            const glm::dvec3 pb(localPos[v]);
            const glm::dvec3 pm = 0.5 * (pa + pb);
            const double ca = Q.evaluate(pa);
            const double cb = Q.evaluate(pb);
            const double cm = Q.evaluate(pm);
            pOpt = (ca <= cb && ca <= cm) ? pa : ((cb <= cm) ? pb : pm);
        }

        // Clamp erratic optimal solve beyond 2x edge length to midpoint.
        const double edgeLen = glm::length(glm::dvec3(localPos[u]) - glm::dvec3(localPos[v]));
        const double moveDist = std::max(glm::length(pOpt - glm::dvec3(localPos[u])),
                                         glm::length(pOpt - glm::dvec3(localPos[v])));
        if (!locked[v] && moveDist > std::max(edgeLen * 2.0, 1e-3)) {
            pOpt = 0.5 * (glm::dvec3(localPos[u]) + glm::dvec3(localPos[v]));
        }

        const double rawErr = std::max(0.0, Q.evaluate(pOpt));
        const double normDenom = std::max(Q.weight, 1e-8);
        // RMS distance error^2 weighted with small preference against collapsing long edges blindly
        const double cost = rawErr / normDenom;

        cand.cost = cost;
        cand.u = u;
        cand.v = v;
        cand.versionU = vertVersion[u];
        cand.versionV = vertVersion[v];
        cand.targetPos = glm::vec3(pOpt);
        return true;
    };

    std::priority_queue<CollapseCandidate, std::vector<CollapseCandidate>, std::greater<CollapseCandidate>> pq;
    std::unordered_set<uint64_t> seenEdges;
    seenEdges.reserve(localEdgeTris.size());
    for (const auto& kv : localEdgeTris) {
        if (!seenEdges.insert(kv.first).second) continue;
        const uint32_t a = static_cast<uint32_t>(kv.first >> 32u);
        const uint32_t b = static_cast<uint32_t>(kv.first & 0xFFFFFFFFull);
        CollapseCandidate cand{};
        if (evaluateEdge(a, b, cand)) pq.push(cand);
    }

    const size_t targetTris = std::max<size_t>(
        8u, static_cast<size_t>(std::floor(static_cast<double>(startActiveTris) * cfg.simplifyTargetRatio)));
    size_t liveTris = startActiveTris;
    double maxCollapsedRms = 0.0;

    auto validateCollapseNoFlip = [&](uint32_t u, uint32_t v, const glm::vec3& targetPos) -> bool {
        auto checkRing = [&](uint32_t centerVert) -> bool {
            for (uint32_t ti : vertTris[centerVert]) {
                if (!triAlive[ti]) continue;
                const ClusterTri& t = tris[ti];
                const uint32_t s0 = t.spatial[0];
                const uint32_t s1 = t.spatial[1];
                const uint32_t s2 = t.spatial[2];
                // Skip triangles on the edge (u, v) — they degenerate and are removed cleanly.
                const bool hasU = (s0 == u || s1 == u || s2 == u);
                const bool hasV = (s0 == v || s1 == v || s2 == v);
                if (hasU && hasV) continue;

                const glm::vec3 p0 = (s0 == u || s0 == v) ? targetPos : localPos[s0];
                const glm::vec3 p1 = (s1 == u || s1 == v) ? targetPos : localPos[s1];
                const glm::vec3 p2 = (s2 == u || s2 == v) ? targetPos : localPos[s2];
                const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
                const float len = glm::length(cr);
                if (!(len > 1e-8f)) return false;
                const glm::vec3 newN = cr / len;
                if (glm::dot(triFaceNormals[ti], newN) < 0.25f) return false;
            }
            return true;
        };
        return checkRing(u) && checkRing(v);
    };

    while (!pq.empty() && liveTris > targetTris) {
        const CollapseCandidate cand = pq.top();
        pq.pop();
        if (vertRemoved[cand.u] || vertRemoved[cand.v]) continue;
        if (vertVersion[cand.u] != cand.versionU || vertVersion[cand.v] != cand.versionV) continue;
        if (!validateCollapseNoFlip(cand.u, cand.v, cand.targetPos)) continue;

        const uint32_t u = cand.u;
        const uint32_t v = cand.v;
        const glm::vec3 oldPosU = localPos[u];
        const glm::vec3 oldPosV = localPos[v];
        const float edgeLen = glm::length(oldPosV - oldPosU);
        const float tLerp = (edgeLen > 1e-6f)
            ? std::clamp(glm::dot(cand.targetPos - oldPosU, (oldPosV - oldPosU) / edgeLen) / edgeLen, 0.0f, 1.0f)
            : 1.0f;

        maxCollapsedRms = std::max(maxCollapsedRms, std::sqrt(std::max(0.0, cand.cost)));

        // Capture a representative corner attribute of v per materialId from ring of v for clean UV blending.
        CornerAttr vRefAttr{};
        bool hasVRef = false;
        for (uint32_t ti : vertTris[v]) {
            if (!triAlive[ti]) continue;
            const ClusterTri& t = tris[ti];
            for (int k = 0; k < 3; ++k) {
                if (t.spatial[k] == v) {
                    vRefAttr = t.v[k];
                    hasVRef = true;
                    break;
                }
            }
            if (hasVRef) break;
        }

        // Collapse u into v at cand.targetPos.
        localPos[v] = cand.targetPos;
        quadrics[v] += quadrics[u];
        vertRemoved[u] = true;
        vertVersion[v]++;

        std::vector<uint32_t> movedTris;
        movedTris.reserve(vertTris[u].size());
        for (uint32_t ti : vertTris[u]) {
            if (!triAlive[ti]) continue;
            ClusterTri& t = tris[ti];
            bool hasV = false;
            int idxU = -1;
            for (int k = 0; k < 3; ++k) {
                if (t.spatial[k] == u) idxU = k;
                if (t.spatial[k] == v) hasV = true;
            }
            if (hasV || idxU < 0) {
                triAlive[ti] = false;
                if (liveTris > 0u) --liveTris;
                continue;
            }
            t.spatial[idxU] = v;
            t.v[idxU].pos = cand.targetPos;
            if (hasVRef) {
                t.v[idxU].uv = glm::mix(t.v[idxU].uv, vRefAttr.uv, tLerp);
                // Keep crisp crease shading if corner differed sharply from face normal; else blend smoothly.
                if (glm::dot(t.v[idxU].normal, vRefAttr.normal) > cfg.creaseAngleCosThreshold) {
                    const glm::vec3 bn = glm::mix(t.v[idxU].normal, vRefAttr.normal, tLerp);
                    const float nl = glm::length(bn);
                    if (nl > 1e-5f) t.v[idxU].normal = bn / nl;
                }
            }
            movedTris.push_back(ti);
        }

        // Update surviving v ring positions, normals, and re-enqueue incident edges.
        std::unordered_set<uint32_t> neighborVerts;
        for (uint32_t ti : vertTris[v]) {
            if (!triAlive[ti]) continue;
            ClusterTri& t = tris[ti];
            for (int k = 0; k < 3; ++k) {
                if (t.spatial[k] == v) t.v[k].pos = cand.targetPos;
                else neighborVerts.insert(t.spatial[k]);
            }
            const glm::vec3 cr = glm::cross(t.v[1].pos - t.v[0].pos, t.v[2].pos - t.v[0].pos);
            const float cl = glm::length(cr);
            if (cl > 1e-8f) triFaceNormals[ti] = cr / cl;
        }
        for (uint32_t ti : movedTris) {
            vertTris[v].push_back(ti);
            const ClusterTri& t = tris[ti];
            for (int k = 0; k < 3; ++k) {
                if (t.spatial[k] != v) neighborVerts.insert(t.spatial[k]);
            }
        }
        vertTris[u].clear();

        for (uint32_t nb : neighborVerts) {
            CollapseCandidate nextCand{};
            if (evaluateEdge(v, nb, nextCand)) {
                pq.push(nextCand);
            }
        }
    }

    out.tris.reserve(liveTris);
    for (size_t ti = 0; ti < tris.size(); ++ti) {
        if (!triAlive[ti]) continue;
        const ClusterTri& t = tris[ti];
        if (glm::length(glm::cross(t.v[1].pos - t.v[0].pos, t.v[2].pos - t.v[0].pos)) > 1e-7f) {
            out.tris.push_back(t);
        }
    }
    out.measuredRmsError = static_cast<float>(maxCollapsedRms);
    out.reducedMeaningfully = out.tris.size() < static_cast<size_t>(std::floor(static_cast<double>(startActiveTris) * 0.92));
    return out;
}

void computeTriAreaAndNormal(const ClusterTri& t, float& outArea, glm::vec3& outNormal) noexcept {
    const glm::vec3 e1 = t.v[1].pos - t.v[0].pos;
    const glm::vec3 e2 = t.v[2].pos - t.v[0].pos;
    const glm::vec3 c = glm::cross(e1, e2);
    const float len = glm::length(c);
    outArea = 0.5f * len;
    outNormal = (len > 1e-8f) ? (c / len) : glm::vec3(0.0f, 1.0f, 0.0f);
}

void computeTriListAreaAndNormalVar(const std::vector<ClusterTri>& tris,
                                    float& outTotalArea,
                                    float& outNormalVar) noexcept {
    outTotalArea = 0.0f;
    outNormalVar = 0.0f;
    if (tris.empty()) {
        return;
    }

    glm::vec3 sumWeightedN(0.0f);
    glm::vec3 refN(0.0f);
    bool hasRef = false;
    for (const ClusterTri& t : tris) {
        float area = 0.0f;
        glm::vec3 n(0.0f, 1.0f, 0.0f);
        computeTriAreaAndNormal(t, area, n);
        if (area <= 1e-9f) {
            continue;
        }
        if (!hasRef) {
            refN = n;
            hasRef = true;
        } else if (glm::dot(n, refN) < 0.0f) {
            n = -n;
        }
        sumWeightedN += n * area;
        outTotalArea += area;
    }

    if (outTotalArea > 1e-8f) {
        const float meanLen = std::clamp(glm::length(sumWeightedN) / outTotalArea, 0.0f, 1.0f);
        outNormalVar = std::clamp(1.0f - meanLen * meanLen, 0.0f, 0.95f);
    }
}

SimplifiedGroupResult simplifyGroupFoliageAreaPreserving(
    const std::vector<std::vector<ClusterTri>>& groupTris,
    const ClusterDagConfig& config)
{
    SimplifiedGroupResult res{};
    std::vector<ClusterTri> allTris;
    size_t totalCount = 0u;
    for (const auto& vec : groupTris) {
        totalCount += vec.size();
    }
    allTris.reserve(totalCount);
    for (const auto& vec : groupTris) {
        allTris.insert(allTris.end(), vec.begin(), vec.end());
    }
    if (allTris.size() <= 6u) {
        res.tris = std::move(allTris);
        res.measuredRmsError = 0.0f;
        res.reducedMeaningfully = false;
        return res;
    }

    float origArea = 0.0f;
    glm::vec3 gMin(std::numeric_limits<float>::max());
    glm::vec3 gMax(std::numeric_limits<float>::lowest());
    std::vector<float> triAreas(allTris.size(), 0.0f);
    std::vector<glm::vec3> triCentroids(allTris.size(), glm::vec3(0.0f));
    for (size_t i = 0; i < allTris.size(); ++i) {
        float area = 0.0f;
        glm::vec3 n(0.0f, 1.0f, 0.0f);
        computeTriAreaAndNormal(allTris[i], area, n);
        triAreas[i] = area;
        origArea += area;
        const glm::vec3 c = (allTris[i].v[0].pos + allTris[i].v[1].pos + allTris[i].v[2].pos) * (1.0f / 3.0f);
        triCentroids[i] = c;
        gMin = glm::min(gMin, c);
        gMax = glm::max(gMax, c);
    }

    const size_t targetCount = std::max<size_t>(
        4u,
        static_cast<size_t>(std::round(static_cast<double>(allTris.size()) *
                                       std::clamp(static_cast<double>(config.simplifyTargetRatio), 0.2, 0.85))));
    if (targetCount >= allTris.size()) {
        res.tris = std::move(allTris);
        res.measuredRmsError = 0.0f;
        res.reducedMeaningfully = false;
        return res;
    }

    std::vector<uint32_t> order(allTris.size());
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        const uint32_t ma = morton3D10(triCentroids[a], gMin, gMax);
        const uint32_t mb = morton3D10(triCentroids[b], gMin, gMax);
        if (ma != mb) return ma < mb;
        return a < b;
    });

    res.tris.reserve(targetCount);
    double sumSqDist = 0.0;
    const float maxScaleClamp = std::max(1.0f, config.foliageAreaPreserveClampMax);

    for (size_t b = 0; b < targetCount; ++b) {
        const size_t bStart = (b * order.size()) / targetCount;
        const size_t bEnd = ((b + 1u) * order.size()) / targetCount;
        if (bStart >= bEnd) continue;

        float bucketArea = 0.0f;
        glm::vec3 weightedCentroid(0.0f);
        uint32_t repIdx = order[bStart];
        float repArea = -1.0f;

        for (size_t k = bStart; k < bEnd; ++k) {
            const uint32_t idx = order[k];
            const float a = triAreas[idx];
            bucketArea += a;
            weightedCentroid += triCentroids[idx] * std::max(a, 1e-8f);
            if (a > repArea) {
                repArea = a;
                repIdx = idx;
            }
        }

        const float denom = std::max(bucketArea, 1e-8f * static_cast<float>(bEnd - bStart));
        const glm::vec3 bucketCentroid = weightedCentroid / denom;
        ClusterTri rep = allTris[repIdx];
        const glm::vec3 repCenter = triCentroids[repIdx];
        const float scale = std::clamp(std::sqrt(bucketArea / std::max(repArea, 1e-8f)), 1.0f, maxScaleClamp);
        const glm::vec3 dstCenter = glm::mix(repCenter, bucketCentroid, 0.5f);

        for (int vi = 0; vi < 3; ++vi) {
            rep.v[vi].pos = dstCenter + (rep.v[vi].pos - repCenter) * scale;
        }
        res.tris.push_back(rep);

        for (size_t k = bStart; k < bEnd; ++k) {
            const glm::vec3 d = triCentroids[order[k]] - dstCenter;
            sumSqDist += static_cast<double>(glm::dot(d, d));
        }
    }

    float outArea = 0.0f;
    float dummyVar = 0.0f;
    computeTriListAreaAndNormalVar(res.tris, outArea, dummyVar);
    if (outArea > 1e-8f && outArea < 0.98f * origArea) {
        const float fixScale = std::clamp(std::sqrt(origArea / outArea), 1.0f, 1.35f);
        for (ClusterTri& t : res.tris) {
            const glm::vec3 c = (t.v[0].pos + t.v[1].pos + t.v[2].pos) * (1.0f / 3.0f);
            for (int vi = 0; vi < 3; ++vi) {
                t.v[vi].pos = c + (t.v[vi].pos - c) * fixScale;
            }
        }
    }

    res.measuredRmsError = std::max(
        static_cast<float>(std::sqrt(sumSqDist / static_cast<double>(std::max<size_t>(allTris.size(), 1u)))),
        1e-3f);
    res.reducedMeaningfully = (res.tris.size() < allTris.size());
    return res;
}

} // namespace

ClusterDag ClusterDagBuilder::build(const MeshDesc& inputMesh, const ClusterDagConfig& config) {
    ClusterDag dag{};
    std::vector<ClusterTri> baseTris = extractNormalizedTris(inputMesh);
    if (baseTris.empty()) return dag;

    const SphereBounds wholeBounds = computeTriListBounds(baseTris);
    dag.boundsCenter = wholeBounds.center;
    dag.boundsRadius = wholeBounds.radius;

    const uint32_t maxTrisPerCluster = std::max(8u, config.maxTrianglesPerCluster);
    const uint32_t clustersPerGroup = std::max(2u, config.clustersPerGroup);
    const uint32_t maxLevels = std::max(1u, config.maxLevels);

    struct WorkingCluster {
        uint32_t nodeId = 0u;
        std::vector<ClusterTri> tris;
    };

    // Level 0: partition normalized triangles via Morton Z-order curves into leaf clusters.
    std::vector<std::vector<ClusterTri>> level0Parts = partitionMortonClusters(std::move(baseTris), maxTrisPerCluster);
    std::vector<WorkingCluster> currentClusters;
    currentClusters.reserve(level0Parts.size());

    for (auto& part : level0Parts) {
        const SphereBounds sb = computeTriListBounds(part);
        ClusterDagNode node{};
        node.nodeId = static_cast<uint32_t>(dag.nodes.size());
        node.level = 0u;
        node.groupId = 0u;
        node.boundsCenter = sb.center;
        node.boundsRadius = sb.radius;
        node.selfError = 0.0f;
        node.parentBoundsCenter = sb.center;
        node.parentBoundsRadius = sb.radius;
        node.parentError = 1e30f;
        float l0Var = 0.0f;
        computeTriListAreaAndNormalVar(part, node.totalSurfaceArea, l0Var);
        node.normalVariance = config.enableBrdfVarianceTransfer ? (0.25f * l0Var) : 0.0f;
        node.cavityAo = 1.0f;
        node.mesh = buildMeshDescFromTris(part, inputMesh.blasPolicy, inputMesh.isOpaque);

        WorkingCluster wc{};
        wc.nodeId = node.nodeId;
        wc.tris = std::move(part);
        dag.nodes.push_back(std::move(node));
        currentClusters.push_back(std::move(wc));
    }

    uint32_t currentLevel = 0u;

    while (currentClusters.size() > 1u && currentLevel + 1u < maxLevels) {
        // Compute level-wide spatial vertex weld table & edge incidence counts BEFORE grouping
        // so exterior boundaries between sibling groups are detected cleanly.
        std::unordered_map<QuantizedPosKey, uint32_t, QuantizedPosHash> globalPosIds;
        std::unordered_map<uint64_t, uint32_t> globalEdgeCounts;
        if (config.simplifyMode == ClusterSimplifyMode::ManifoldQem) {
            uint32_t nextGlobalPosId = 0u;
            auto getGlobalId = [&](const glm::vec3& p) -> uint32_t {
                const QuantizedPosKey key = makePosKey(p);
                auto it = globalPosIds.find(key);
                if (it != globalPosIds.end()) return it->second;
                const uint32_t id = nextGlobalPosId++;
                globalPosIds.emplace(key, id);
                return id;
            };

            for (const WorkingCluster& wc : currentClusters) {
                for (const ClusterTri& t : wc.tris) {
                    const uint32_t g0 = getGlobalId(t.v[0].pos);
                    const uint32_t g1 = getGlobalId(t.v[1].pos);
                    const uint32_t g2 = getGlobalId(t.v[2].pos);
                    if (g0 == g1 || g1 == g2 || g2 == g0) continue;
                    globalEdgeCounts[makeEdgeKey(g0, g1)]++;
                    globalEdgeCounts[makeEdgeKey(g1, g2)]++;
                    globalEdgeCounts[makeEdgeKey(g2, g0)]++;
                }
            }
        }

        // Order clusters by Morton code of their boundsCenter so spatial groups have short boundaries.
        glm::vec3 cMin(std::numeric_limits<float>::max());
        glm::vec3 cMax(std::numeric_limits<float>::lowest());
        for (const WorkingCluster& wc : currentClusters) {
            const glm::vec3& ctr = dag.nodes[wc.nodeId].boundsCenter;
            cMin = glm::min(cMin, ctr);
            cMax = glm::max(cMax, ctr);
        }
        std::vector<uint32_t> clusterOrder(currentClusters.size());
        std::iota(clusterOrder.begin(), clusterOrder.end(), 0u);
        std::sort(clusterOrder.begin(), clusterOrder.end(), [&](uint32_t a, uint32_t b) {
            const uint32_t ma = morton3D10(dag.nodes[currentClusters[a].nodeId].boundsCenter, cMin, cMax);
            const uint32_t mb = morton3D10(dag.nodes[currentClusters[b].nodeId].boundsCenter, cMin, cMax);
            if (ma != mb) return ma < mb;
            return a < b;
        });

        // Partition sorted clusters into balanced groups of ~clustersPerGroup (avoid trailing group of 1).
        std::vector<std::vector<uint32_t>> groups;
        const size_t nClusters = clusterOrder.size();
        for (size_t i = 0; i < nClusters;) {
            const size_t rem = nClusters - i;
            size_t take = std::min<size_t>(clustersPerGroup, rem);
            if (rem == clustersPerGroup + 1u && clustersPerGroup >= 3u) {
                take = clustersPerGroup - 1u;
            }
            groups.emplace_back(clusterOrder.begin() + static_cast<std::ptrdiff_t>(i),
                                clusterOrder.begin() + static_cast<std::ptrdiff_t>(i + take));
            i += take;
        }

        std::vector<WorkingCluster> nextClusters;
        bool anyGroupReduced = false;
        const uint32_t nextLevel = currentLevel + 1u;

        for (uint32_t gIdx = 0u; gIdx < static_cast<uint32_t>(groups.size()); ++gIdx) {
            const std::vector<uint32_t>& memberIndices = groups[gIdx];
            std::vector<std::vector<ClusterTri>> groupTris;
            std::vector<SphereBounds> childSpheres;
            std::vector<uint32_t> childNodeIds;
            float maxChildSelfError = 0.0f;
            float maxChildNormalVar = 0.0f;
            float minChildCavityAo = 1.0f;
            size_t totalInTris = 0u;

            groupTris.reserve(memberIndices.size());
            childSpheres.reserve(memberIndices.size());
            childNodeIds.reserve(memberIndices.size());

            for (uint32_t mIdx : memberIndices) {
                const WorkingCluster& wc = currentClusters[mIdx];
                const ClusterDagNode& cn = dag.nodes[wc.nodeId];
                groupTris.push_back(wc.tris);
                totalInTris += wc.tris.size();
                childSpheres.push_back({ cn.boundsCenter, cn.boundsRadius });
                childNodeIds.push_back(wc.nodeId);
                maxChildSelfError = std::max(maxChildSelfError, cn.selfError);
                maxChildNormalVar = std::max(maxChildNormalVar, cn.normalVariance);
                minChildCavityAo = std::min(minChildCavityAo, cn.cavityAo);
            }

            SimplifiedGroupResult simp = (config.simplifyMode == ClusterSimplifyMode::FoliageAreaPreserving)
                ? simplifyGroupFoliageAreaPreserving(groupTris, config)
                : simplifyGroupBoundaryLockedQem(groupTris, globalEdgeCounts, globalPosIds, config);
            if (simp.reducedMeaningfully) {
                anyGroupReduced = true;
            }
            const size_t totalOutTris = simp.tris.size();
            float groupChildVar = 0.0f;
            if (config.enableBrdfVarianceTransfer) {
                std::vector<ClusterTri> flatChildren;
                flatChildren.reserve(totalInTris);
                for (const auto& gt : groupTris) {
                    flatChildren.insert(flatChildren.end(), gt.begin(), gt.end());
                }
                float dummyArea = 0.0f;
                computeTriListAreaAndNormalVar(flatChildren, dummyArea, groupChildVar);
            }

            // Enclose both all child cluster spheres AND all simplified vertices so groupSphere
            // strictly contains every descendant sphere (triangle-inequality monotonic distance).
            const SphereBounds simpVertBounds = computeTriListBounds(simp.tris);
            childSpheres.push_back(simpVertBounds);
            const SphereBounds groupSphere = encloseSpheres(childSpheres);

            const float groupError = std::max(maxChildSelfError * 1.35f + 0.005f, simp.measuredRmsError);

            // Stamp every child in group G with identical (parentBounds, parentError).
            for (uint32_t cid : childNodeIds) {
                dag.nodes[cid].groupId = gIdx;
                dag.nodes[cid].parentBoundsCenter = groupSphere.center;
                dag.nodes[cid].parentBoundsRadius = groupSphere.radius;
                dag.nodes[cid].parentError = groupError;
            }

            // Re-pack simplified geometry into parent clusters at nextLevel.
            std::vector<std::vector<ClusterTri>> parentParts =
                partitionMortonClusters(std::move(simp.tris), maxTrisPerCluster);
            for (auto& part : parentParts) {
                ClusterDagNode pNode{};
                pNode.nodeId = static_cast<uint32_t>(dag.nodes.size());
                pNode.level = nextLevel;
                pNode.groupId = 0u;
                // Parent shares bit-exact (bounds, selfError) with all children's (parentBounds, parentError)
                // so E_G > thresh vs E_G <= thresh are exact complements across the entire group cut.
                pNode.boundsCenter = groupSphere.center;
                pNode.boundsRadius = groupSphere.radius;
                pNode.selfError = groupError;
                pNode.parentBoundsCenter = groupSphere.center;
                pNode.parentBoundsRadius = groupSphere.radius;
                pNode.parentError = 1e30f;
                pNode.childNodeIds = childNodeIds;
                float partVar = 0.0f;
                computeTriListAreaAndNormalVar(part, pNode.totalSurfaceArea, partVar);
                if (config.enableBrdfVarianceTransfer) {
                    pNode.normalVariance = std::clamp(
                        std::max({ maxChildNormalVar, groupChildVar, partVar }), 0.0f, 0.95f);
                    const float reductionFrac = 1.0f -
                        (static_cast<float>(totalOutTris) / static_cast<float>(std::max<size_t>(totalInTris, 1u)));
                    pNode.cavityAo = std::clamp(minChildCavityAo * (1.0f - 0.10f * std::max(0.0f, reductionFrac)),
                                                0.35f, 1.0f);
                }
                pNode.mesh = buildMeshDescFromTris(part, inputMesh.blasPolicy, inputMesh.isOpaque);

                WorkingCluster nextWc{};
                nextWc.nodeId = pNode.nodeId;
                nextWc.tris = std::move(part);
                dag.nodes.push_back(std::move(pNode));
                nextClusters.push_back(std::move(nextWc));
            }
        }

        currentClusters = std::move(nextClusters);
        currentLevel = nextLevel;

        if (!anyGroupReduced) {
            // Locked boundary geometry reached minimum representable coarsening.
            break;
        }
    }

    // Mark remaining top-level clusters as roots (always pass parentTooCoarse via parentError = 1e30f).
    dag.rootNodeIds.reserve(currentClusters.size());
    for (const WorkingCluster& wc : currentClusters) {
        ClusterDagNode& root = dag.nodes[wc.nodeId];
        root.isRoot = true;
        root.parentBoundsCenter = root.boundsCenter;
        root.parentBoundsRadius = root.boundsRadius;
        root.parentError = 1e30f;
        dag.rootNodeIds.push_back(root.nodeId);
    }
    dag.levelCount = currentLevel + 1u;

    return dag;
}

bool ClusterDag::validateMonotonicInvariants(std::string* outReason) const {
    auto fail = [&](const std::string& msg) -> bool {
        if (outReason) *outReason = msg;
        return false;
    };

    if (nodes.empty()) return fail("ClusterDag has zero nodes");
    if (rootNodeIds.empty()) return fail("ClusterDag has zero rootNodeIds");

    for (uint32_t rId : rootNodeIds) {
        if (rId >= nodes.size()) return fail("rootNodeId out of range");
        if (!nodes[rId].isRoot) return fail("rootNodeId node is not marked isRoot");
        if (nodes[rId].parentError < 1e20f) return fail("root node parentError < 1e20f");
    }

    for (size_t i = 0; i < nodes.size(); ++i) {
        const ClusterDagNode& n = nodes[i];
        if (n.nodeId != static_cast<uint32_t>(i)) return fail("nodeId mismatch");
        if (n.mesh.positions.empty() || n.mesh.indices.empty() || n.mesh.triangles.empty()) {
            return fail("node has empty mesh buffers");
        }
        if (n.level == 0u && n.selfError != 0.0f) {
            return fail("level-0 node selfError must be 0.0");
        }
        if (!(n.boundsRadius > 0.0f) || !std::isfinite(n.boundsRadius)) {
            return fail("invalid boundsRadius");
        }
        if (!n.isRoot) {
            if (!(n.parentError > n.selfError)) {
                std::ostringstream ss;
                ss << "non-monotonic error at node " << n.nodeId
                   << " (level " << n.level << "): self=" << n.selfError
                   << ", parent=" << n.parentError;
                return fail(ss.str());
            }
            const float centerDist = glm::length(n.parentBoundsCenter - n.boundsCenter);
            if (centerDist + n.boundsRadius > n.parentBoundsRadius + 1e-3f) {
                std::ostringstream ss;
                ss << "parent bounds do not enclose child bounds at node " << n.nodeId;
                return fail(ss.str());
            }
        }
        for (uint32_t cid : n.childNodeIds) {
            if (cid >= nodes.size()) return fail("childNodeId out of range");
            const ClusterDagNode& c = nodes[cid];
            if (c.parentBoundsCenter != n.boundsCenter ||
                c.parentBoundsRadius != n.boundsRadius ||
                c.parentError != n.selfError) {
                std::ostringstream ss;
                ss << "child " << cid << " parent metadata != parent " << n.nodeId << " self metadata";
                return fail(ss.str());
            }
        }
    }

    // Verify exact monotonic cut property over dense range of camera distances & thresholds:
    // On every root-to-leaf path (via childNodeIds), EXACTLY ONE node passes the cut condition!
    const std::array<float, 6> testDists = { 1.5f, 8.0f, 35.0f, 120.0f, 450.0f, 2000.0f };
    const float projScale = 720.0f / (2.0f * std::tan(glm::radians(45.0f) * 0.5f));
    const float threshPx = 1.0f;

    auto evalNodeActive = [&](const ClusterDagNode& n, const glm::vec3& camPos) -> bool {
        const float dSelf = std::max(glm::length(camPos - n.boundsCenter) - n.boundsRadius, 1e-3f);
        const float selfPx = (n.selfError / dSelf) * projScale;
        const float dPar = std::max(glm::length(camPos - n.parentBoundsCenter) - n.parentBoundsRadius, 1e-3f);
        const float parPx = (n.parentError / dPar) * projScale;
        return (selfPx <= threshPx) && (parPx > threshPx);
    };

    for (float dist : testDists) {
        const glm::vec3 camPos = boundsCenter + glm::vec3(0.0f, 0.2f * dist, dist);
        // Verify from every root along arbitrary child chain that active count == 1 on each path.
        struct PathCheck {
            static bool check(const std::vector<ClusterDagNode>& all,
                              uint32_t nodeId,
                              uint32_t activeAncestors,
                              const glm::vec3& cam,
                              const decltype(evalNodeActive)& fn) {
                const ClusterDagNode& node = all[nodeId];
                const uint32_t here = fn(node, cam) ? 1u : 0u;
                const uint32_t total = activeAncestors + here;
                if (total > 1u) return false;
                if (node.childNodeIds.empty()) {
                    return total == 1u;
                }
                for (uint32_t cid : node.childNodeIds) {
                    if (!check(all, cid, total, cam, fn)) return false;
                }
                return true;
            }
        };
        for (uint32_t rId : rootNodeIds) {
            if (!PathCheck::check(nodes, rId, 0u, camPos, evalNodeActive)) {
                std::ostringstream ss;
                ss << "DAG cut invariant violated (hole or overlap along path) at dist=" << dist;
                return fail(ss.str());
            }
        }
    }

    return true;
}

} // namespace pathways
