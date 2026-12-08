#include "streaming/MeshletClusterBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace pathways {

namespace {

uint32_t expandBits10(uint32_t v) noexcept {
    v &= 0x3FFu;
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

uint32_t morton3D10(const glm::vec3& normPos) noexcept {
    const uint32_t x = static_cast<uint32_t>(std::clamp(normPos.x * 1023.0f, 0.0f, 1023.0f));
    const uint32_t y = static_cast<uint32_t>(std::clamp(normPos.y * 1023.0f, 0.0f, 1023.0f));
    const uint32_t z = static_cast<uint32_t>(std::clamp(normPos.z * 1023.0f, 0.0f, 1023.0f));
    return (expandBits10(x) << 2u) | (expandBits10(y) << 1u) | expandBits10(z);
}

uint64_t packGridCellKey(int32_t gx, int32_t gy, int32_t gz) noexcept {
    const uint64_t ux = static_cast<uint64_t>(gx & 0x1FFFFF);
    const uint64_t uy = static_cast<uint64_t>(gy & 0x1FFFFF);
    const uint64_t uz = static_cast<uint64_t>(gz & 0x1FFFFF);
    return (ux << 42u) | (uy << 21u) | uz;
}

void ensureNormalizedInput(const MeshDesc& in,
                           std::vector<glm::vec4>& outPositions,
                           std::vector<uint32_t>& outIndices,
                           std::vector<TriangleGPU>& outTris)
{
    outPositions = in.positions;
    outIndices = in.indices;
    outTris = in.triangles;

    if (outPositions.empty() && !outTris.empty()) {
        outPositions.reserve(outTris.size() * 3u);
        outIndices.reserve(outTris.size() * 3u);
        for (const auto& t : outTris) {
            const uint32_t base = static_cast<uint32_t>(outPositions.size());
            outPositions.push_back(glm::vec4(glm::vec3(t.v0.position), 1.0f));
            outPositions.push_back(glm::vec4(glm::vec3(t.v1.position), 1.0f));
            outPositions.push_back(glm::vec4(glm::vec3(t.v2.position), 1.0f));
            outIndices.push_back(base + 0u);
            outIndices.push_back(base + 1u);
            outIndices.push_back(base + 2u);
        }
    }

    if (outIndices.empty() && !outPositions.empty()) {
        const uint32_t triCount = static_cast<uint32_t>(outPositions.size() / 3u);
        outIndices.resize(triCount * 3u);
        for (uint32_t i = 0; i < triCount * 3u; ++i) {
            outIndices[i] = i;
        }
    }

    const uint32_t triCount = static_cast<uint32_t>(outIndices.size() / 3u);
    if (outTris.empty() && triCount > 0u) {
        outTris.resize(triCount);
        for (uint32_t t = 0; t < triCount; ++t) {
            const glm::vec3 p0 = glm::vec3(outPositions[outIndices[t * 3u + 0u]]);
            const glm::vec3 p1 = glm::vec3(outPositions[outIndices[t * 3u + 1u]]);
            const glm::vec3 p2 = glm::vec3(outPositions[outIndices[t * 3u + 2u]]);
            const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
            const float len = glm::length(cr);
            const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);

            TriangleGPU g{};
            g.v0.position = glm::vec4(p0, 0.0f);
            g.v1.position = glm::vec4(p1, 1.0f);
            g.v2.position = glm::vec4(p2, 0.0f);
            g.v0.normal = glm::vec4(n, 0.0f);
            g.v1.normal = glm::vec4(n, 0.0f);
            g.v2.normal = glm::vec4(n, 1.0f);
            g.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.materialId = 0u;
            outTris[t] = g;
        }
    }
}

MeshDesc buildGridClusteredCoarseMesh(
    const std::vector<glm::vec4>& positions,
    const std::vector<uint32_t>& indices,
    const std::vector<TriangleGPU>& tris,
    const glm::vec3& aabbMin,
    float cellSize,
    BLASBuildPolicy blasPolicy,
    bool isOpaque)
{
    struct CellAccum {
        glm::vec3 sumPos{0.0f};
        glm::vec3 sumNormal{0.0f};
        glm::vec3 sumTangent{0.0f};
        glm::vec2 sumUv{0.0f};
        uint32_t count = 0u;
    };

    const uint32_t vertCount = static_cast<uint32_t>(positions.size());
    std::vector<uint64_t> vertCellKeys(vertCount, 0ull);
    std::unordered_map<uint64_t, CellAccum> cells;
    cells.reserve(vertCount / 2u + 1u);

    auto quantizePos = [&](const glm::vec3& p) -> uint64_t {
        const int32_t gx = static_cast<int32_t>(std::floor((p.x - aabbMin.x) / cellSize));
        const int32_t gy = static_cast<int32_t>(std::floor((p.y - aabbMin.y) / cellSize));
        const int32_t gz = static_cast<int32_t>(std::floor((p.z - aabbMin.z) / cellSize));
        return packGridCellKey(gx, gy, gz);
    };

    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);
    std::vector<uint8_t> vertFilled(vertCount, 0u);
    for (uint32_t t = 0; t < triCount; ++t) {
        const Vertex* verts[3] = { &tris[t].v0, &tris[t].v1, &tris[t].v2 };
        for (int k = 0; k < 3; ++k) {
            const uint32_t vi = indices[t * 3u + k];
            if (vi >= vertCount || vertFilled[vi]) continue;
            vertFilled[vi] = 1u;
            const glm::vec3 p = glm::vec3(positions[vi]);
            const uint64_t key = quantizePos(p);
            vertCellKeys[vi] = key;
            auto& acc = cells[key];
            acc.sumPos += p;
            acc.sumNormal += glm::vec3(verts[k]->normal);
            acc.sumTangent += glm::vec3(verts[k]->tangent);
            acc.sumUv += glm::vec2(verts[k]->position.w, verts[k]->normal.w);
            acc.count++;
        }
    }

    std::unordered_map<uint64_t, uint32_t> cellToNewVert;
    cellToNewVert.reserve(cells.size());
    MeshDesc out{};
    out.blasPolicy = blasPolicy;
    out.isOpaque = isOpaque;
    out.positions.reserve(cells.size());

    struct NewVertAttr {
        glm::vec3 pos{};
        glm::vec3 normal{};
        glm::vec3 tangent{};
        glm::vec2 uv{};
    };
    std::vector<NewVertAttr> newAttrs;
    newAttrs.reserve(cells.size());

    for (const auto& [key, acc] : cells) {
        if (acc.count == 0u) continue;
        const float inv = 1.0f / static_cast<float>(acc.count);
        NewVertAttr attr{};
        attr.pos = acc.sumPos * inv;
        const float nLen = glm::length(acc.sumNormal);
        attr.normal = (nLen > 1e-6f) ? (acc.sumNormal / nLen) : glm::vec3(0.0f, 1.0f, 0.0f);
        const float tLen = glm::length(acc.sumTangent);
        attr.tangent = (tLen > 1e-6f) ? (acc.sumTangent / tLen) : glm::vec3(1.0f, 0.0f, 0.0f);
        attr.uv = acc.sumUv * inv;

        const uint32_t newIdx = static_cast<uint32_t>(out.positions.size());
        cellToNewVert.emplace(key, newIdx);
        out.positions.push_back(glm::vec4(attr.pos, 1.0f));
        newAttrs.push_back(attr);
    }

    for (uint32_t t = 0; t < triCount; ++t) {
        const uint32_t i0 = indices[t * 3u + 0u];
        const uint32_t i1 = indices[t * 3u + 1u];
        const uint32_t i2 = indices[t * 3u + 2u];
        if (i0 >= vertCount || i1 >= vertCount || i2 >= vertCount) continue;

        const uint64_t k0 = vertCellKeys[i0];
        const uint64_t k1 = vertCellKeys[i1];
        const uint64_t k2 = vertCellKeys[i2];
        if (k0 == k1 || k1 == k2 || k0 == k2) continue;

        const uint32_t n0 = cellToNewVert[k0];
        const uint32_t n1 = cellToNewVert[k1];
        const uint32_t n2 = cellToNewVert[k2];
        const NewVertAttr& a0 = newAttrs[n0];
        const NewVertAttr& a1 = newAttrs[n1];
        const NewVertAttr& a2 = newAttrs[n2];
        if (glm::length(glm::cross(a1.pos - a0.pos, a2.pos - a0.pos)) < 1e-8f) continue;

        out.indices.push_back(n0);
        out.indices.push_back(n1);
        out.indices.push_back(n2);

        TriangleGPU g{};
        g.v0.position = glm::vec4(a0.pos, a0.uv.x);
        g.v1.position = glm::vec4(a1.pos, a1.uv.x);
        g.v2.position = glm::vec4(a2.pos, a2.uv.x);
        g.v0.normal = glm::vec4(a0.normal, a0.uv.y);
        g.v1.normal = glm::vec4(a1.normal, a1.uv.y);
        g.v2.normal = glm::vec4(a2.normal, a2.uv.y);
        g.v0.tangent = glm::vec4(a0.tangent, 1.0f);
        g.v1.tangent = glm::vec4(a1.tangent, 1.0f);
        g.v2.tangent = glm::vec4(a2.tangent, 1.0f);
        g.materialId = tris[t].materialId;
        out.triangles.push_back(g);
    }

    return out;
}

} // namespace

BuiltClusterLodGroup MeshletClusterBuilder::buildClusterLodGroup(
    const MeshDesc& inputMesh,
    const MeshletClusterConfig& cfg)
{
    BuiltClusterLodGroup result{};

    std::vector<glm::vec4> positions;
    std::vector<uint32_t> indices;
    std::vector<TriangleGPU> tris;
    ensureNormalizedInput(inputMesh, positions, indices, tris);

    const uint32_t triCount = static_cast<uint32_t>(tris.size());
    if (triCount == 0u || positions.empty()) {
        return result;
    }

    glm::vec3 aabbMin(std::numeric_limits<float>::max());
    glm::vec3 aabbMax(std::numeric_limits<float>::lowest());
    for (const auto& p : positions) {
        const glm::vec3 v(p);
        aabbMin = glm::min(aabbMin, v);
        aabbMax = glm::max(aabbMax, v);
    }
    const glm::vec3 extent = glm::max(aabbMax - aabbMin, glm::vec3(1e-4f));
    result.boundsCenter = 0.5f * (aabbMin + aabbMax);
    result.boundsRadius = std::max(0.05f, 0.5f * glm::length(aabbMax - aabbMin));

    const uint32_t maxTrisPerMeshlet = std::max(1u, cfg.maxTrianglesPerMeshlet);
    const uint32_t meshletsPerPage = std::max(1u, cfg.meshletsPerClusterPage);

    // 1. Sort triangles along 30-bit 3D Morton Z-order curve
    struct TriMorton {
        uint32_t code = 0u;
        uint32_t triIdx = 0u;
    };
    std::vector<TriMorton> order(triCount);
    for (uint32_t t = 0; t < triCount; ++t) {
        const glm::vec3 c = (glm::vec3(tris[t].v0.position) +
                             glm::vec3(tris[t].v1.position) +
                             glm::vec3(tris[t].v2.position)) / 3.0f;
        order[t] = { morton3D10((c - aabbMin) / extent), t };
    }
    std::sort(order.begin(), order.end(), [](const TriMorton& a, const TriMorton& b) {
        return (a.code != b.code) ? (a.code < b.code) : (a.triIdx < b.triIdx);
    });

    // 2. Slice into spatial meshlets & compute MeshletBounds
    const uint32_t numMeshlets = (triCount + maxTrisPerMeshlet - 1u) / maxTrisPerMeshlet;
    result.meshletBounds.reserve(numMeshlets);
    for (uint32_t m = 0; m < numMeshlets; ++m) {
        const uint32_t begin = m * maxTrisPerMeshlet;
        const uint32_t end = std::min(triCount, begin + maxTrisPerMeshlet);
        glm::vec3 mMin(std::numeric_limits<float>::max());
        glm::vec3 mMax(std::numeric_limits<float>::lowest());
        for (uint32_t i = begin; i < end; ++i) {
            const auto& tri = tris[order[i].triIdx];
            mMin = glm::min(mMin, glm::vec3(tri.v0.position));
            mMin = glm::min(mMin, glm::vec3(tri.v1.position));
            mMin = glm::min(mMin, glm::vec3(tri.v2.position));
            mMax = glm::max(mMax, glm::vec3(tri.v0.position));
            mMax = glm::max(mMax, glm::vec3(tri.v1.position));
            mMax = glm::max(mMax, glm::vec3(tri.v2.position));
        }
        MeshletBounds b{};
        b.aabbMin = mMin;
        b.aabbMax = mMax;
        b.center = 0.5f * (mMin + mMax);
        b.radius = 0.5f * glm::length(mMax - mMin);
        b.triangleCount = end - begin;
        result.meshletBounds.push_back(b);
    }

    // 3. Pack groups of meshletsPerPage meshlets into standalone BLAS-ready MeshDesc pages
    const uint32_t trisPerPage = maxTrisPerMeshlet * meshletsPerPage;
    const uint32_t numPages = (triCount + trisPerPage - 1u) / trisPerPage;
    result.fineClusterPages.reserve(numPages);
    for (uint32_t p = 0; p < numPages; ++p) {
        const uint32_t begin = p * trisPerPage;
        const uint32_t end = std::min(triCount, begin + trisPerPage);

        MeshDesc page{};
        page.blasPolicy = inputMesh.blasPolicy;
        page.isOpaque = inputMesh.isOpaque;
        std::unordered_map<uint32_t, uint32_t> remap;
        remap.reserve((end - begin) * 2u);

        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t origTri = order[i].triIdx;
            for (int k = 0; k < 3; ++k) {
                const uint32_t origVert = indices[origTri * 3u + k];
                auto [it, inserted] = remap.emplace(origVert, static_cast<uint32_t>(page.positions.size()));
                if (inserted) {
                    page.positions.push_back(positions[origVert]);
                }
                page.indices.push_back(it->second);
            }
            page.triangles.push_back(tris[origTri]);
        }
        result.fineClusterPages.push_back(std::move(page));
    }

    // 4. Build coarse LOD 1 proxy mesh via grid vertex clustering
    if (triCount < cfg.minTrianglesForClustering) {
        result.coarseMesh = result.fineClusterPages.front();
        result.coarseErrorMeters = static_cast<double>(result.boundsRadius) * 0.05;
        return result;
    }

    const float maxAxis = std::max({ extent.x, extent.y, extent.z });
    const double targetTris = std::max(8.0, static_cast<double>(triCount) * std::clamp(cfg.coarseTargetRatio, 0.05f, 0.75f));
    uint32_t gridRes = static_cast<uint32_t>(std::clamp(std::round(std::cbrt(targetTris) * 1.4), 4.0, 28.0));
    float cellSize = std::max(1e-4f, maxAxis / static_cast<float>(gridRes));

    for (int attempt = 0; attempt < 4; ++attempt) {
        MeshDesc candidate = buildGridClusteredCoarseMesh(
            positions, indices, tris, aabbMin, cellSize, inputMesh.blasPolicy, inputMesh.isOpaque);
        const uint32_t candTris = static_cast<uint32_t>(candidate.triangles.size());
        if (candTris >= 4u && candTris < triCount) {
            result.coarseMesh = std::move(candidate);
            result.coarseErrorMeters = static_cast<double>(cellSize) * 0.5;
            return result;
        }
        if (candTris < 4u) {
            cellSize *= 0.6f; // Too coarse -> refine cell
        } else {
            cellSize *= 1.6f; // Still too fine -> coarsen cell
        }
    }

    // Fallback strided proxy guaranteed smaller than fine
    const uint32_t stride = std::max<uint32_t>(2u, triCount / std::max<uint32_t>(4u, static_cast<uint32_t>(targetTris)));
    MeshDesc fallback{};
    fallback.blasPolicy = inputMesh.blasPolicy;
    fallback.isOpaque = inputMesh.isOpaque;
    for (uint32_t i = 0; i < triCount; i += stride) {
        const auto& tri = tris[order[i].triIdx];
        const uint32_t base = static_cast<uint32_t>(fallback.positions.size());
        fallback.positions.push_back(glm::vec4(glm::vec3(tri.v0.position), 1.0f));
        fallback.positions.push_back(glm::vec4(glm::vec3(tri.v1.position), 1.0f));
        fallback.positions.push_back(glm::vec4(glm::vec3(tri.v2.position), 1.0f));
        fallback.indices.push_back(base + 0u);
        fallback.indices.push_back(base + 1u);
        fallback.indices.push_back(base + 2u);
        fallback.triangles.push_back(tri);
    }
    result.coarseMesh = std::move(fallback);
    result.coarseErrorMeters = static_cast<double>(cellSize) * 0.5;
    return result;
}

} // namespace pathways
