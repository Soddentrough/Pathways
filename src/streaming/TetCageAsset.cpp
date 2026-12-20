#include "TetCageAsset.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>

namespace pathways {
namespace {

struct ClipVertex {
    glm::vec3 pos{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    glm::vec2 uv{0.0f};
};

struct TetPlane {
    glm::vec3 normal{0.0f}; // inward-pointing unit normal
    float d = 0.0f;         // dot(normal, p) + d >= 0 is inside
};

ClipVertex lerpClipVertex(const ClipVertex& a, const ClipVertex& b, float t) {
    ClipVertex out{};
    out.pos = glm::mix(a.pos, b.pos, t);
    glm::vec3 n = glm::mix(a.normal, b.normal, t);
    float nLen = glm::length(n);
    out.normal = (nLen > 1e-8f) ? (n / nLen) : a.normal;

    glm::vec3 tg = glm::mix(glm::vec3(a.tangent), glm::vec3(b.tangent), t);
    float tgLen = glm::length(tg);
    out.tangent = glm::vec4((tgLen > 1e-8f) ? (tg / tgLen) : glm::vec3(a.tangent), a.tangent.w);

    out.uv = glm::mix(a.uv, b.uv, t);
    return out;
}

float triangleArea(const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    return 0.5f * glm::length(glm::cross(b - a, c - a));
}

// Build 4 inward-facing planes for a tetrahedron (v0, v1, v2, v3)
std::array<TetPlane, 4> buildTetPlanes(const std::array<glm::vec3, 4>& v) {
    static constexpr std::array<std::array<int, 4>, 4> kFaces = {{
        {0, 1, 2, 3},
        {0, 2, 3, 1},
        {0, 3, 1, 2},
        {1, 3, 2, 0},
    }};
    std::array<TetPlane, 4> planes{};
    for (size_t i = 0; i < 4; ++i) {
        const glm::vec3& a = v[kFaces[i][0]];
        const glm::vec3& b = v[kFaces[i][1]];
        const glm::vec3& c = v[kFaces[i][2]];
        const glm::vec3& opp = v[kFaces[i][3]];

        glm::vec3 n = glm::cross(b - a, c - a);
        float len = glm::length(n);
        if (len > 1e-12f) {
            n /= len;
        }
        // Orient inward toward opposite vertex
        if (glm::dot(n, opp - a) < 0.0f) {
            n = -n;
        }
        planes[i].normal = n;
        planes[i].d = -glm::dot(n, a);
    }
    return planes;
}

// Sutherland-Hodgman clip of a polygon against a single inward half-space
std::vector<ClipVertex> clipPolygonAgainstPlane(
    const std::vector<ClipVertex>& poly,
    const TetPlane& plane)
{
    if (poly.empty()) {
        return {};
    }

    constexpr float kEps = 1e-6f;
    // Deterministic coplanar tie-breaker so polygons lying exactly on a shared
    // internal face between two tets are claimed by only one tet.
    bool allOnPlane = true;
    for (const auto& v : poly) {
        if (std::abs(glm::dot(plane.normal, v.pos) + plane.d) > kEps) {
            allOnPlane = false;
            break;
        }
    }
    if (allOnPlane) {
        const float dirScore = plane.normal.x * 1.0f + plane.normal.y * 1.31f + plane.normal.z * 1.73f;
        if (dirScore <= 0.0f) {
            return {};
        }
        return poly;
    }

    std::vector<ClipVertex> out;
    out.reserve(poly.size() + 2);

    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const ClipVertex& cur = poly[i];
        const ClipVertex& nxt = poly[(i + 1) % n];

        const float dCur = glm::dot(plane.normal, cur.pos) + plane.d;
        const float dNxt = glm::dot(plane.normal, nxt.pos) + plane.d;
        const bool inCur = (dCur >= -kEps);
        const bool inNxt = (dNxt >= -kEps);

        if (inCur && inNxt) {
            out.push_back(nxt);
        } else if (inCur && !inNxt) {
            const float denom = dCur - dNxt;
            const float t = (std::abs(denom) > 1e-12f) ? std::clamp(dCur / denom, 0.0f, 1.0f) : 0.0f;
            out.push_back(lerpClipVertex(cur, nxt, t));
        } else if (!inCur && inNxt) {
            const float denom = dCur - dNxt;
            const float t = (std::abs(denom) > 1e-12f) ? std::clamp(dCur / denom, 0.0f, 1.0f) : 0.0f;
            out.push_back(lerpClipVertex(cur, nxt, t));
            out.push_back(nxt);
        }
    }
    return out;
}

std::vector<ClipVertex> clipTriangleToTet(
    const ClipVertex& a,
    const ClipVertex& b,
    const ClipVertex& c,
    const std::array<TetPlane, 4>& planes)
{
    std::vector<ClipVertex> poly = {a, b, c};
    for (const auto& plane : planes) {
        poly = clipPolygonAgainstPlane(poly, plane);
        if (poly.size() < 3) {
            return {};
        }
    }
    return poly;
}

TetCageTet makeEmptyTet(std::array<glm::vec3, 4> verts) {
    // Ensure positive orientation: det(v1-v0, v2-v0, v3-v0) > 0
    glm::mat3 basis(verts[1] - verts[0], verts[2] - verts[0], verts[3] - verts[0]);
    float det = glm::determinant(basis);
    if (det < 0.0f) {
        std::swap(verts[1], verts[2]);
        basis = glm::mat3(verts[1] - verts[0], verts[2] - verts[0], verts[3] - verts[0]);
        det = glm::determinant(basis);
    }

    TetCageTet tet{};
    tet.restVertices = verts;
    tet.restDet = det;
    tet.invRestBasis = (std::abs(det) > 1e-12f) ? glm::inverse(basis) : glm::mat3(1.0f);
    tet.centroid = 0.25f * (verts[0] + verts[1] + verts[2] + verts[3]);
    return tet;
}

} // namespace

TetCageAsset TetCageCooker::build(
    const std::vector<glm::vec4>& positions,
    const std::vector<glm::vec3>& normals,
    const std::vector<glm::vec4>& tangents,
    const std::vector<glm::vec2>& uvs,
    const std::vector<uint32_t>& indices,
    const std::vector<uint32_t>& materialIndices,
    const TetCageBuildConfig& config)
{
    TetCageAsset asset{};
    asset.topology = config.topology;
    asset.gridDimX = std::max(1u, config.gridDimX);
    asset.gridDimY = (config.topology == TetCageTopology::VoxelGrid3D) ? std::max(1u, config.gridDimY) : 1u;
    asset.gridDimZ = std::max(1u, config.gridDimZ);

    if (positions.empty() || indices.size() < 3 || (indices.size() % 3) != 0) {
        return asset;
    }

    glm::vec3 bMin(std::numeric_limits<float>::max());
    glm::vec3 bMax(std::numeric_limits<float>::lowest());
    for (const auto& p : positions) {
        const glm::vec3 p3(p);
        bMin = glm::min(bMin, p3);
        bMax = glm::max(bMax, p3);
    }
    asset.boundsMin = bMin;
    asset.boundsMax = bMax;

    const glm::vec3 pMin = bMin - glm::vec3(config.padding);
    const glm::vec3 pMax = bMax + glm::vec3(config.padding);
    const glm::vec3 span = glm::max(pMax - pMin, glm::vec3(1e-3f));

    // 1. Construct enclosing tetrahedra
    if (config.topology == TetCageTopology::SingleTet) {
        // Ground-anchored enclosing tetrahedron:
        // Base triangle sits flat at y = pMin.y around (cx, cz), apex directly above crown.
        const float cx = 0.5f * (pMin.x + pMax.x);
        const float cz = 0.5f * (pMin.z + pMax.z);
        const float horizDiag = std::sqrt(span.x * span.x + span.z * span.z);
        const float baseR = std::max(2.0f * horizDiag, 0.25f);
        const float apexY = pMin.y + 3.0f * span.y;

        std::array<glm::vec3, 4> verts = {{
            glm::vec3(cx + baseR, pMin.y, cz),
            glm::vec3(cx - 0.5f * baseR, pMin.y, cz + 0.8660254f * baseR),
            glm::vec3(cx - 0.5f * baseR, pMin.y, cz - 0.8660254f * baseR),
            glm::vec3(cx, apexY, cz),
        }};
        asset.tets.push_back(makeEmptyTet(verts));
    } else {
        // SubdividedGrid (nx x 1 x nz) or VoxelGrid3D (nx x ny x nz) with empty-voxel pruning
        // before splitting each occupied voxel into 6 Kuhn tetrahedra (GPC 2026 / HPG 2026 AMD).
        const uint32_t nx = asset.gridDimX;
        const uint32_t ny = (config.topology == TetCageTopology::VoxelGrid3D) ? asset.gridDimY : 1u;
        const uint32_t nz = asset.gridDimZ;

        std::vector<uint8_t> voxelOccupied(static_cast<size_t>(nx) * ny * nz,
                                           (config.topology == TetCageTopology::VoxelGrid3D) ? 0u : 1u);
        if (config.topology == TetCageTopology::VoxelGrid3D) {
            const size_t triCnt = indices.size() / 3u;
            const glm::vec3 invSpan = 1.0f / span;
            for (size_t tri = 0; tri < triCnt; ++tri) {
                const uint32_t i0 = indices[tri * 3 + 0];
                const uint32_t i1 = indices[tri * 3 + 1];
                const uint32_t i2 = indices[tri * 3 + 2];
                if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) continue;
                const glm::vec3 p0(positions[i0]), p1(positions[i1]), p2(positions[i2]);
                const glm::vec3 tMin = glm::clamp((glm::min(p0, glm::min(p1, p2)) - pMin) * invSpan, glm::vec3(0.0f), glm::vec3(0.99999f));
                const glm::vec3 tMax = glm::clamp((glm::max(p0, glm::max(p1, p2)) - pMin) * invSpan, glm::vec3(0.0f), glm::vec3(0.99999f));
                const uint32_t xLo = std::min(nx - 1u, static_cast<uint32_t>(tMin.x * nx));
                const uint32_t xHi = std::min(nx - 1u, static_cast<uint32_t>(tMax.x * nx));
                const uint32_t yLo = std::min(ny - 1u, static_cast<uint32_t>(tMin.y * ny));
                const uint32_t yHi = std::min(ny - 1u, static_cast<uint32_t>(tMax.y * ny));
                const uint32_t zLo = std::min(nz - 1u, static_cast<uint32_t>(tMin.z * nz));
                const uint32_t zHi = std::min(nz - 1u, static_cast<uint32_t>(tMax.z * nz));
                for (uint32_t vz = zLo; vz <= zHi; ++vz) {
                    for (uint32_t vy = yLo; vy <= yHi; ++vy) {
                        for (uint32_t vx = xLo; vx <= xHi; ++vx) {
                            voxelOccupied[(static_cast<size_t>(vz) * ny + vy) * nx + vx] = 1u;
                        }
                    }
                }
            }
        }

        asset.tets.reserve(static_cast<size_t>(nx) * ny * nz * 6u);

        static constexpr std::array<std::array<uint32_t, 4>, 6> kKuhn = {{
            {0, 1, 3, 7},
            {0, 1, 5, 7},
            {0, 4, 5, 7},
            {0, 4, 6, 7},
            {0, 2, 6, 7},
            {0, 2, 3, 7},
        }};

        for (uint32_t iz = 0; iz < nz; ++iz) {
            const float z0 = pMin.z + (static_cast<float>(iz) / static_cast<float>(nz)) * span.z;
            const float z1 = pMin.z + (static_cast<float>(iz + 1u) / static_cast<float>(nz)) * span.z;
            for (uint32_t iy = 0; iy < ny; ++iy) {
                const float y0 = pMin.y + (static_cast<float>(iy) / static_cast<float>(ny)) * span.y;
                const float y1 = pMin.y + (static_cast<float>(iy + 1u) / static_cast<float>(ny)) * span.y;
                for (uint32_t ix = 0; ix < nx; ++ix) {
                    if (!voxelOccupied[(static_cast<size_t>(iz) * ny + iy) * nx + ix]) {
                        continue;
                    }
                    const float x0 = pMin.x + (static_cast<float>(ix) / static_cast<float>(nx)) * span.x;
                    const float x1 = pMin.x + (static_cast<float>(ix + 1u) / static_cast<float>(nx)) * span.x;

                    const std::array<glm::vec3, 8> corners = {{
                        {x0, y0, z0}, // 0: 000
                        {x1, y0, z0}, // 1: 100
                        {x0, y1, z0}, // 2: 010
                        {x1, y1, z0}, // 3: 110
                        {x0, y0, z1}, // 4: 001
                        {x1, y0, z1}, // 5: 101
                        {x0, y1, z1}, // 6: 011
                        {x1, y1, z1}, // 7: 111
                    }};

                    for (const auto& k : kKuhn) {
                        asset.tets.push_back(makeEmptyTet({
                            corners[k[0]], corners[k[1]], corners[k[2]], corners[k[3]]
                        }));
                    }
                }
            }
        }
    }

    // 2. Precompute tet inward planes (+ optional outward ribbon expansion to prevent FP seam cracks)
    std::vector<std::array<TetPlane, 4>> tetPlanes(asset.tets.size());
    const float ribbonDist = std::max(0.0f, config.ribbonExpand);
    for (size_t t = 0; t < asset.tets.size(); ++t) {
        tetPlanes[t] = buildTetPlanes(asset.tets[t].restVertices);
        if (ribbonDist > 0.0f) {
            for (auto& pl : tetPlanes[t]) {
                pl.d += ribbonDist; // expands inward half-space dot(n, p) + d >= 0 outward by ribbonDist
            }
        }
    }

    // 3. Clip each source triangle against each tet via exact 4-plane Sutherland-Hodgman
    const size_t triCount = indices.size() / 3;
    const bool hasNormals = normals.size() == positions.size();
    const bool hasTangents = tangents.size() == positions.size();
    const bool hasUvs = uvs.size() == positions.size();
    const bool hasMats = materialIndices.size() == triCount;

    for (size_t tri = 0; tri < triCount; ++tri) {
        const uint32_t i0 = indices[tri * 3 + 0];
        const uint32_t i1 = indices[tri * 3 + 1];
        const uint32_t i2 = indices[tri * 3 + 2];
        if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) {
            continue;
        }

        auto makeVert = [&](uint32_t idx) {
            ClipVertex v{};
            v.pos = glm::vec3(positions[idx]);
            v.normal = hasNormals ? normals[idx] : glm::vec3(0.0f, 1.0f, 0.0f);
            v.tangent = hasTangents ? tangents[idx] : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            v.uv = hasUvs ? uvs[idx] : glm::vec2(0.0f);
            return v;
        };

        const ClipVertex va = makeVert(i0);
        const ClipVertex vb = makeVert(i1);
        const ClipVertex vc = makeVert(i2);
        const float srcArea = triangleArea(va.pos, vb.pos, vc.pos);
        if (srcArea <= 1e-12f) {
            continue;
        }
        asset.sourceSurfaceArea += srcArea;

        const uint32_t matIdx = hasMats ? materialIndices[tri] : 0u;

        for (size_t t = 0; t < asset.tets.size(); ++t) {
            auto poly = clipTriangleToTet(va, vb, vc, tetPlanes[t]);
            if (poly.size() < 3) {
                continue;
            }

            auto& tet = asset.tets[t];
            const glm::vec3 v0Rest = tet.restVertices[0];
            const uint32_t baseVert = static_cast<uint32_t>(tet.positions.size());

            for (const auto& pv : poly) {
                // Store rest-tet-local coordinates (pos - v0_rest)
                tet.positions.emplace_back(pv.pos - v0Rest, 1.0f);
                tet.normals.push_back(pv.normal);
                tet.tangents.push_back(pv.tangent);
                tet.uvs.push_back(pv.uv);
            }

            for (size_t k = 1; k + 1 < poly.size(); ++k) {
                const float subArea = triangleArea(poly[0].pos, poly[k].pos, poly[k + 1].pos);
                if (subArea <= 1e-12f) {
                    continue;
                }
                tet.indices.push_back(baseVert);
                tet.indices.push_back(baseVert + static_cast<uint32_t>(k));
                tet.indices.push_back(baseVert + static_cast<uint32_t>(k + 1));
                tet.materialIndices.push_back(matIdx);
                tet.clippedSurfaceArea += subArea;
                asset.clippedSurfaceArea += subArea;
            }
        }
    }

    // 4. Prune empty tets that contain no clipped triangles
    asset.tets.erase(
        std::remove_if(asset.tets.begin(), asset.tets.end(),
                       [](const TetCageTet& t) { return t.indices.empty(); }),
        asset.tets.end());

    return asset;
}

} // namespace pathways
