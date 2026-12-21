#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/ClusterDagBuilder.hpp"
#include "streaming/MeshletClusterBuilder.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace pathways {

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

float randFloat01(uint64_t& rng) noexcept {
    return static_cast<float>((splitmix64(rng) >> 40u) & 0xFFFFFFu) / static_cast<float>(1u << 24u);
}

uint64_t sectorSeed(uint64_t worldSeed, SectorCoord coord) noexcept {
    uint64_t s = worldSeed ^ 0xa0761d6478bd642full;
    s ^= static_cast<uint64_t>(static_cast<uint32_t>(coord.x)) * 0xe7037ed1a0b428dbull;
    s ^= (static_cast<uint64_t>(static_cast<uint32_t>(coord.z)) << 32u) * 0x8ebc6af09c88c6e3ull;
    (void)splitmix64(s);
    return s;
}

void appendTriangle(MeshDesc& mesh,
                    const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2,
                    const glm::vec3& n0, const glm::vec3& n1, const glm::vec3& n2,
                    const glm::vec2& uv0, const glm::vec2& uv1, const glm::vec2& uv2)
{
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size());
    mesh.positions.push_back(glm::vec4(p0, 1.0f));
    mesh.positions.push_back(glm::vec4(p1, 1.0f));
    mesh.positions.push_back(glm::vec4(p2, 1.0f));
    mesh.indices.push_back(base + 0u);
    mesh.indices.push_back(base + 1u);
    mesh.indices.push_back(base + 2u);

    glm::vec3 e1 = p1 - p0;
    glm::vec3 e2 = p2 - p0;
    glm::vec2 duv1 = uv1 - uv0;
    glm::vec2 duv2 = uv2 - uv0;
    float det = duv1.x * duv2.y - duv2.x * duv1.y;
    glm::vec3 tan(1.0f, 0.0f, 0.0f);
    if (std::abs(det) > 1e-6f) {
        const float invDet = 1.0f / det;
        tan = glm::normalize(glm::vec3(
            (duv2.y * e1.x - duv1.y * e2.x) * invDet,
            (duv2.y * e1.y - duv1.y * e2.y) * invDet,
            (duv2.y * e1.z - duv1.y * e2.z) * invDet
        ));
    }

    TriangleGPU tri{};
    tri.v0.position = glm::vec4(p0, uv0.x);
    tri.v1.position = glm::vec4(p1, uv1.x);
    tri.v2.position = glm::vec4(p2, uv2.x);
    tri.v0.normal = glm::vec4(glm::normalize(n0), uv0.y);
    tri.v1.normal = glm::vec4(glm::normalize(n1), uv1.y);
    tri.v2.normal = glm::vec4(glm::normalize(n2), uv2.y);
    tri.v0.tangent = glm::vec4(tan, 1.0f);
    tri.v1.tangent = glm::vec4(tan, 1.0f);
    tri.v2.tangent = glm::vec4(tan, 1.0f);
    tri.materialId = 0u;
    mesh.triangles.push_back(tri);
}

void appendQuad(MeshDesc& mesh,
                const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& d,
                const glm::vec2& uva = {0.0f, 0.0f}, const glm::vec2& uvb = {1.0f, 0.0f},
                const glm::vec2& uvc = {1.0f, 1.0f}, const glm::vec2& uvd = {0.0f, 1.0f})
{
    const glm::vec3 cr = glm::cross(b - a, c - a);
    const float len = glm::length(cr);
    const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
    appendTriangle(mesh, a, b, c, n, n, n, uva, uvb, uvc);
    appendTriangle(mesh, a, c, d, n, n, n, uva, uvc, uvd);
}

void appendBox(MeshDesc& mesh, const glm::vec3& minP, const glm::vec3& maxP, const glm::mat4* transform = nullptr) {
    const glm::vec3 p[8] = {
        { minP.x, minP.y, minP.z },
        { maxP.x, minP.y, minP.z },
        { maxP.x, maxP.y, minP.z },
        { minP.x, maxP.y, minP.z },
        { minP.x, minP.y, maxP.z },
        { maxP.x, minP.y, maxP.z },
        { maxP.x, maxP.y, maxP.z },
        { minP.x, maxP.y, maxP.z }
    };
    glm::vec3 tp[8];
    for (int i = 0; i < 8; ++i) {
        tp[i] = transform ? glm::vec3((*transform) * glm::vec4(p[i], 1.0f)) : p[i];
    }

    appendQuad(mesh, tp[4], tp[5], tp[6], tp[7]); // +Z
    appendQuad(mesh, tp[1], tp[0], tp[3], tp[2]); // -Z
    appendQuad(mesh, tp[5], tp[1], tp[2], tp[6]); // +X
    appendQuad(mesh, tp[0], tp[4], tp[7], tp[3]); // -X
    appendQuad(mesh, tp[7], tp[6], tp[2], tp[3]); // +Y
    appendQuad(mesh, tp[0], tp[1], tp[5], tp[4]); // -Y
}

void appendOctahedron(MeshDesc& mesh, const glm::vec3& center, float radiusXZ, float radiusY, const glm::mat4* transform = nullptr) {
    auto xform = [&](const glm::vec3& v) {
        return transform ? glm::vec3((*transform) * glm::vec4(v, 1.0f)) : v;
    };
    const glm::vec3 top = xform(center + glm::vec3(0.0f, radiusY, 0.0f));
    const glm::vec3 bot = xform(center - glm::vec3(0.0f, radiusY, 0.0f));
    const glm::vec3 px  = xform(center + glm::vec3(radiusXZ, 0.0f, 0.0f));
    const glm::vec3 nx  = xform(center - glm::vec3(radiusXZ, 0.0f, 0.0f));
    const glm::vec3 pz  = xform(center + glm::vec3(0.0f, 0.0f, radiusXZ));
    const glm::vec3 nz  = xform(center - glm::vec3(0.0f, 0.0f, radiusXZ));

    auto addFace = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
        const glm::vec3 cr = glm::cross(b - a, c - a);
        const float len = glm::length(cr);
        const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
        appendTriangle(mesh, a, b, c, n, n, n, {0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f});
    };

    addFace(top, pz, px);
    addFace(top, px, nz);
    addFace(top, nz, nx);
    addFace(top, nx, pz);

    addFace(bot, px, pz);
    addFace(bot, nz, px);
    addFace(bot, nx, nz);
    addFace(bot, pz, nx);
}

void appendGroundedTowerPrism(MeshDesc& mesh, const glm::vec3& basePos, float halfW, float height, float yawRad = 0.0f) {
    const float baseY = basePos.y - 1.5f;
    const float topY = basePos.y + height;
    const float c = std::cos(yawRad);
    const float s = std::sin(yawRad);

    auto rotCorner = [&](float lx, float lz, float y) -> glm::vec3 {
        return glm::vec3(basePos.x + lx * c + lz * s, y, basePos.z - lx * s + lz * c);
    };

    const glm::vec3 b0 = rotCorner(-halfW, -halfW, baseY);
    const glm::vec3 b1 = rotCorner( halfW, -halfW, baseY);
    const glm::vec3 b2 = rotCorner( halfW,  halfW, baseY);
    const glm::vec3 b3 = rotCorner(-halfW,  halfW, baseY);

    const glm::vec3 t0 = rotCorner(-halfW, -halfW, topY);
    const glm::vec3 t1 = rotCorner( halfW, -halfW, topY);
    const glm::vec3 t2 = rotCorner( halfW,  halfW, topY);
    const glm::vec3 t3 = rotCorner(-halfW,  halfW, topY);

    appendQuad(mesh, b3, b2, t2, t3); // +Z
    appendQuad(mesh, b1, b0, t0, t1); // -Z
    appendQuad(mesh, b2, b1, t1, t2); // +X
    appendQuad(mesh, b0, b3, t3, t0); // -X
    appendQuad(mesh, t3, t2, t1, t0); // +Y cap
}

void appendGroundedTreePyramid(MeshDesc& mesh, const glm::vec3& basePos, float radiusXZ, float heightY) {
    const float baseY = basePos.y - 1.5f;
    const float topY = basePos.y + heightY;

    const glm::vec3 top(basePos.x, topY, basePos.z);
    const glm::vec3 c0(basePos.x - radiusXZ, baseY, basePos.z - radiusXZ);
    const glm::vec3 c1(basePos.x + radiusXZ, baseY, basePos.z - radiusXZ);
    const glm::vec3 c2(basePos.x + radiusXZ, baseY, basePos.z + radiusXZ);
    const glm::vec3 c3(basePos.x - radiusXZ, baseY, basePos.z + radiusXZ);

    auto addFace = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
        const glm::vec3 cr = glm::cross(b - a, c - a);
        const float len = glm::length(cr);
        const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
        appendTriangle(mesh, a, b, c, n, n, n, {0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f});
    };

    addFace(top, c3, c2);
    addFace(top, c2, c1);
    addFace(top, c1, c0);
    addFace(top, c0, c3);
}

MeshDesc makeDenseIndexedSphereMesh(uint32_t stacks, uint32_t slices, float radius) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    const uint32_t vertsPerRing = slices + 1u;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec2> uvs;
    mesh.positions.reserve(size_t(stacks + 1u) * vertsPerRing);
    normals.reserve(size_t(stacks + 1u) * vertsPerRing);
    uvs.reserve(size_t(stacks + 1u) * vertsPerRing);

    for (uint32_t st = 0u; st <= stacks; ++st) {
        const float v = static_cast<float>(st) / static_cast<float>(stacks);
        const float phi = v * 3.14159265f;
        const float sp = std::sin(phi);
        const float cp = std::cos(phi);
        for (uint32_t sl = 0u; sl <= slices; ++sl) {
            const float u = static_cast<float>(sl) / static_cast<float>(slices);
            const float theta = u * 6.28318530f;
            const glm::vec3 n = glm::normalize(glm::vec3(sp * std::cos(theta), cp, sp * std::sin(theta)));
            mesh.positions.push_back(glm::vec4(n * radius, 1.0f));
            normals.push_back(n);
            uvs.push_back(glm::vec2(u, v));
        }
    }

    auto pushTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        const glm::vec3 pa = glm::vec3(mesh.positions[a]);
        const glm::vec3 pb = glm::vec3(mesh.positions[b]);
        const glm::vec3 pc = glm::vec3(mesh.positions[c]);
        if (glm::length(glm::cross(pb - pa, pc - pa)) < 1e-7f) {
            return;
        }
        mesh.indices.push_back(a);
        mesh.indices.push_back(b);
        mesh.indices.push_back(c);

        TriangleGPU tri{};
        tri.v0.position = glm::vec4(pa, uvs[a].x);
        tri.v1.position = glm::vec4(pb, uvs[b].x);
        tri.v2.position = glm::vec4(pc, uvs[c].x);
        tri.v0.normal = glm::vec4(normals[a], uvs[a].y);
        tri.v1.normal = glm::vec4(normals[b], uvs[b].y);
        tri.v2.normal = glm::vec4(normals[c], uvs[c].y);
        tri.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.materialId = 0u;
        mesh.triangles.push_back(tri);
    };

    for (uint32_t st = 0u; st < stacks; ++st) {
        for (uint32_t sl = 0u; sl < slices; ++sl) {
            const uint32_t i0 = st * vertsPerRing + sl;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + vertsPerRing + 1u;
            const uint32_t i3 = i0 + vertsPerRing;
            if (st != 0u) {
                pushTri(i0, i1, i2);
            }
            if (st + 1u != stacks) {
                pushTri(i0, i2, i3);
            }
        }
    }
    return mesh;
}

double hashLattice2D(uint64_t seed, int64_t ix, int64_t iz) noexcept {
    uint64_t h = seed ^ (static_cast<uint64_t>(ix) * 0x9e3779b97f4a7c15ull)
                      ^ (static_cast<uint64_t>(iz) * 0xc2b2ae3d27d4eb4full);
    h ^= h >> 30u;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27u;
    h ^= h >> 31u;
    return static_cast<double>((h >> 40u) & 0xFFFFFFu) / static_cast<double>(1u << 24u);
}

double valueNoise2D(uint64_t seed, double x, double z) noexcept {
    const double fx = std::floor(x);
    const double fz = std::floor(z);
    const int64_t ix = static_cast<int64_t>(fx);
    const int64_t iz = static_cast<int64_t>(fz);
    const double tx = x - fx;
    const double tz = z - fz;
    const double ux = tx * tx * tx * (tx * (tx * 6.0 - 15.0) + 10.0);
    const double uz = tz * tz * tz * (tz * (tz * 6.0 - 15.0) + 10.0);
    const double a = hashLattice2D(seed, ix, iz);
    const double b = hashLattice2D(seed, ix + 1, iz);
    const double c = hashLattice2D(seed, ix, iz + 1);
    const double d = hashLattice2D(seed, ix + 1, iz + 1);
    const double nx0 = a + (b - a) * ux;
    const double nx1 = c + (d - c) * ux;
    return nx0 + (nx1 - nx0) * uz;
}

double smoothstepD(double edge0, double edge1, double x) noexcept {
    const double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

float sampleTerrainSlope(uint64_t seed, double wx, double wz, double eps) noexcept {
    const double inv2Eps = 0.5 / std::max(0.5, eps);
    const double hx = (ProceduralWorldGenerator::sampleHeight(seed, wx + eps, wz)
                     - ProceduralWorldGenerator::sampleHeight(seed, wx - eps, wz)) * inv2Eps;
    const double hz = (ProceduralWorldGenerator::sampleHeight(seed, wx, wz + eps)
                     - ProceduralWorldGenerator::sampleHeight(seed, wx, wz - eps)) * inv2Eps;
    return static_cast<float>(std::sqrt(hx * hx + hz * hz));
}

bool isBuildableStructureSite(uint64_t worldSeed, double wx, double wz, double wy) noexcept {
    return wy <= 130.0 && sampleTerrainSlope(worldSeed, wx, wz, 10.0) <= 0.34f;
}

void appendGroundedTaperedTowerHlod(MeshDesc& mesh,
                                    const glm::vec3& basePos,
                                    float baseR,
                                    float topR,
                                    float height,
                                    float yawRad = 0.0f)
{
    constexpr uint32_t kSides = 6u;
    const float baseY = basePos.y - 1.5f;
    const float topY = basePos.y + height;
    glm::vec3 botPts[kSides];
    glm::vec3 topPts[kSides];
    for (uint32_t s = 0u; s < kSides; ++s) {
        const float ang = yawRad + (static_cast<float>(s) / static_cast<float>(kSides)) * 6.28318530f;
        const float ca = std::cos(ang);
        const float sa = std::sin(ang);
        botPts[s] = glm::vec3(basePos.x + baseR * ca, baseY, basePos.z + baseR * sa);
        topPts[s] = glm::vec3(basePos.x + topR * ca, topY, basePos.z + topR * sa);
    }
    for (uint32_t s = 0u; s < kSides; ++s) {
        const uint32_t sn = (s + 1u) % kSides;
        appendQuad(mesh, botPts[sn], botPts[s], topPts[s], topPts[sn]);
    }
    const glm::vec3 topCenter(basePos.x, topY, basePos.z);
    for (uint32_t s = 0u; s < kSides; ++s) {
        const uint32_t sn = (s + 1u) % kSides;
        appendTriangle(mesh, topCenter, topPts[s], topPts[sn],
                       glm::vec3(0.0f, 1.0f, 0.0f),
                       glm::vec3(0.0f, 1.0f, 0.0f),
                       glm::vec3(0.0f, 1.0f, 0.0f),
                       {0.5f, 0.5f}, {0.0f, 1.0f}, {1.0f, 1.0f});
    }
}

glm::vec3 sampleBiomeColorWithSlope(uint64_t seed, double wx, double wz, double height, float slope) noexcept {
    const double phaseX = static_cast<double>(seed & 0xFFFFu) * 1e-4;
    const double phaseZ = static_cast<double>((seed >> 16u) & 0xFFFFu) * 1e-4;
    const float biomeWave = 0.5f + 0.5f * std::sin(static_cast<float>(wx * 0.0014 + wz * 0.0011 + phaseX + phaseZ));
    const glm::vec3 lushValley(0.20f, 0.44f, 0.19f);
    const glm::vec3 savannahFoothill(0.32f, 0.43f, 0.21f);
    const glm::vec3 forestFloor(0.11f, 0.28f, 0.12f);
    const glm::vec3 highlandRock(0.37f, 0.35f, 0.32f);
    const glm::vec3 cliffSlate(0.27f, 0.26f, 0.25f);
    const glm::vec3 alpineSnow(0.86f, 0.89f, 0.94f);

    const float forestDensity = ProceduralWorldGenerator::sampleForestDensity(seed, wx, wz, height);
    const glm::vec3 grassMix = glm::mix(glm::mix(lushValley, savannahFoothill, biomeWave), forestFloor, forestDensity * 0.65f);
    const float elevRock = std::clamp(static_cast<float>((height - 520.0) / 240.0), 0.0f, 1.0f);
    const float slopeRock = std::clamp((slope - 0.52f) / 0.38f, 0.0f, 1.0f);
    const float rockBlend = std::max(elevRock, slopeRock);
    const glm::vec3 rockCol = glm::mix(highlandRock, cliffSlate, slopeRock);

    const float snowElev = std::clamp(static_cast<float>((height - 740.0) / 200.0), 0.0f, 1.0f);
    const float cliffSnowSuppress = 1.0f - std::clamp((slope - 0.54f) / 0.36f, 0.0f, 0.85f);
    const float snowBlend = snowElev * cliffSnowSuppress;

    glm::vec3 col = glm::mix(grassMix, rockCol, rockBlend);
    return glm::mix(col, alpineSnow, snowBlend);
}

std::vector<uint8_t> makeWorldTerrainTexture(
    uint32_t size, uint64_t worldSeed, double originX, double originZ, double tileSize, bool proxyCanopyTint = false) {
    std::vector<uint8_t> out(size_t(size) * size * 4u);
    const uint32_t gridW = size + 2u;
    const double cellStep = tileSize / static_cast<double>(std::max(1u, size));
    std::vector<double> hGrid(size_t(gridW) * gridW);
    for (uint32_t gy = 0; gy < gridW; ++gy) {
        const double wz = originZ + (static_cast<double>(gy) - 0.5) * cellStep;
        for (uint32_t gx = 0; gx < gridW; ++gx) {
            const double wx = originX + (static_cast<double>(gx) - 0.5) * cellStep;
            hGrid[size_t(gy) * gridW + gx] = ProceduralWorldGenerator::sampleHeight(worldSeed, wx, wz);
        }
    }

    const double inv2Step = 0.5 / std::max(0.25, cellStep);
    for (uint32_t y = 0; y < size; ++y) {
        const double wz = originZ + (static_cast<double>(y) + 0.5) * cellStep;
        const size_t row = size_t(y + 1u) * gridW;
        for (uint32_t x = 0; x < size; ++x) {
            const double wx = originX + (static_cast<double>(x) + 0.5) * cellStep;
            const double h = hGrid[row + (x + 1u)];
            const double hx = (hGrid[row + (x + 2u)] - hGrid[row + x]) * inv2Step;
            const double hz = (hGrid[row + gridW + (x + 1u)] - hGrid[row - gridW + (x + 1u)]) * inv2Step;
            const float slope = static_cast<float>(std::sqrt(hx * hx + hz * hz));
            glm::vec3 baseCol = sampleBiomeColorWithSlope(worldSeed, wx, wz, h, slope);
            if (proxyCanopyTint && slope <= 0.85f) {
                const float fDens = ProceduralWorldGenerator::sampleForestDensity(worldSeed, wx, wz, h);
                baseCol = glm::mix(baseCol, glm::vec3(0.08f, 0.24f, 0.07f), 0.50f * fDens);
            }
            const float micro = 0.94f + 0.06f * std::sin(static_cast<float>(wx) * 0.22f) * std::cos(static_cast<float>(wz) * 0.22f);
            const glm::vec3 c = glm::clamp(baseCol * micro, glm::vec3(0.03f), glm::vec3(1.0f));
            const size_t idx = (size_t(y) * size + x) * 4u;
            out[idx + 0u] = static_cast<uint8_t>(c.r * 255.0f);
            out[idx + 1u] = static_cast<uint8_t>(c.g * 255.0f);
            out[idx + 2u] = static_cast<uint8_t>(c.b * 255.0f);
            out[idx + 3u] = 255u;
        }
    }
    return out;
}

std::vector<uint8_t> makeFacadeTexture(uint32_t size, const glm::vec3& wallTint, const glm::vec3& accentTint) {
    std::vector<uint8_t> out(size_t(size) * size * 4u);
    for (uint32_t y = 0; y < size; ++y) {
        for (uint32_t x = 0; x < size; ++x) {
            const uint32_t gx = (x * 8u) / std::max(1u, size);
            const uint32_t gy = (y * 8u) / std::max(1u, size);
            const bool isPanel = ((gx + gy) % 2u == 0u);
            const glm::vec3 c = isPanel ? wallTint : accentTint;
            const size_t idx = (size_t(y) * size + x) * 4u;
            out[idx + 0u] = static_cast<uint8_t>(std::clamp(c.r, 0.0f, 1.0f) * 255.0f);
            out[idx + 1u] = static_cast<uint8_t>(std::clamp(c.g, 0.0f, 1.0f) * 255.0f);
            out[idx + 2u] = static_cast<uint8_t>(std::clamp(c.b, 0.0f, 1.0f) * 255.0f);
            out[idx + 3u] = 255u;
        }
    }
    return out;
}

MeshDesc buildSkirtedTerrainMesh(uint64_t worldSeed,
                                 double originX,
                                 double originZ,
                                 double tileSize,
                                 uint32_t subdivisions,
                                 float skirtDepth)
{
    MeshDesc terrainMesh{};
    const uint32_t N = subdivisions;
    const uint32_t stride = N + 1u;
    const size_t topVertCount = size_t(stride) * stride;
    terrainMesh.positions.resize(topVertCount);
    std::vector<glm::vec3> normals(topVertCount, glm::vec3(0.0f, 1.0f, 0.0f));
    const double cellStep = tileSize / static_cast<double>(std::max(1u, N));
    const uint32_t hStride = N + 3u;
    std::vector<double> hGrid(size_t(hStride) * hStride);
    for (uint32_t iz = 0; iz <= N + 2u; ++iz) {
        const double wz = originZ + (static_cast<double>(iz) - 1.0) * cellStep;
        for (uint32_t ix = 0; ix <= N + 2u; ++ix) {
            const double wx = originX + (static_cast<double>(ix) - 1.0) * cellStep;
            hGrid[size_t(iz) * hStride + ix] = ProceduralWorldGenerator::sampleHeight(worldSeed, wx, wz);
        }
    }

    for (uint32_t iz = 0; iz <= N; ++iz) {
        const double lz = (static_cast<double>(iz) / static_cast<double>(N)) * tileSize;
        const size_t hRow = size_t(iz + 1u) * hStride;
        for (uint32_t ix = 0; ix <= N; ++ix) {
            const double lx = (static_cast<double>(ix) / static_cast<double>(N)) * tileSize;
            const double h = hGrid[hRow + (ix + 1u)];
            const double hx = hGrid[hRow + (ix + 2u)] - hGrid[hRow + ix];
            const double hz = hGrid[hRow + hStride + (ix + 1u)] - hGrid[hRow - hStride + (ix + 1u)];
            const glm::vec3 n = glm::normalize(glm::vec3(
                static_cast<float>(-hx), static_cast<float>(2.0 * cellStep), static_cast<float>(-hz)));

            const size_t idx = size_t(iz) * stride + ix;
            terrainMesh.positions[idx] = glm::vec4(static_cast<float>(lx), static_cast<float>(h), static_cast<float>(lz), 1.0f);
            normals[idx] = n;
        }
    }

    terrainMesh.indices.reserve(size_t(N) * N * 6u + size_t(N) * 24u);
    terrainMesh.triangles.reserve(size_t(N) * N * 2u + size_t(N) * 8u);

    auto pushTerrainTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        terrainMesh.indices.push_back(a);
        terrainMesh.indices.push_back(b);
        terrainMesh.indices.push_back(c);

        const glm::vec3 pa = glm::vec3(terrainMesh.positions[a]);
        const glm::vec3 pb = glm::vec3(terrainMesh.positions[b]);
        const glm::vec3 pc = glm::vec3(terrainMesh.positions[c]);
        TriangleGPU tri{};
        tri.v0.position = glm::vec4(pa, pa.x / static_cast<float>(tileSize));
        tri.v1.position = glm::vec4(pb, pb.x / static_cast<float>(tileSize));
        tri.v2.position = glm::vec4(pc, pc.x / static_cast<float>(tileSize));
        tri.v0.normal = glm::vec4(normals[a], pa.z / static_cast<float>(tileSize));
        tri.v1.normal = glm::vec4(normals[b], pb.z / static_cast<float>(tileSize));
        tri.v2.normal = glm::vec4(normals[c], pc.z / static_cast<float>(tileSize));
        tri.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.materialId = 0u;
        terrainMesh.triangles.push_back(tri);
    };

    for (uint32_t iz = 0; iz < N; ++iz) {
        for (uint32_t ix = 0; ix < N; ++ix) {
            const uint32_t i00 = iz * stride + ix;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i11 = i00 + stride + 1u;
            const uint32_t i01 = i00 + stride;
            pushTerrainTri(i00, i01, i11);
            pushTerrainTri(i00, i11, i10);
        }
    }

    // Perimeter skirts to guarantee zero seams across LOD ring boundaries.
    if (skirtDepth > 0.01f) {
        auto addSkirtStrip = [&](uint32_t topIdxA, uint32_t topIdxB) {
            const uint32_t bA = static_cast<uint32_t>(terrainMesh.positions.size());
            const uint32_t bB = bA + 1u;
            const glm::vec3 pA = glm::vec3(terrainMesh.positions[topIdxA]);
            const glm::vec3 pB = glm::vec3(terrainMesh.positions[topIdxB]);
            const glm::vec3 nA = normals[topIdxA];
            const glm::vec3 nB = normals[topIdxB];
            terrainMesh.positions.push_back(glm::vec4(pA.x, pA.y - skirtDepth, pA.z, 1.0f));
            terrainMesh.positions.push_back(glm::vec4(pB.x, pB.y - skirtDepth, pB.z, 1.0f));
            normals.push_back(nA);
            normals.push_back(nB);
            pushTerrainTri(topIdxA, topIdxB, bB);
            pushTerrainTri(topIdxA, bB, bA);
        };
        for (uint32_t ix = 0; ix < N; ++ix) {
            addSkirtStrip(ix, ix + 1u);
            const uint32_t zMaxRow = N * stride;
            addSkirtStrip(zMaxRow + ix + 1u, zMaxRow + ix);
        }
        for (uint32_t iz = 0; iz < N; ++iz) {
            addSkirtStrip((iz + 1u) * stride, iz * stride);
            addSkirtStrip(iz * stride + N, (iz + 1u) * stride + N);
        }
    }

    terrainMesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    terrainMesh.isOpaque = true;
    return terrainMesh;
}

template <typename FnTower, typename FnTree>
void forEachSectorPlacement(const ProceduralWorldConfig& cfg,
                            SectorCoord coord,
                            bool evalTerrainHeight,
                            FnTower&& onTower,
                            FnTree&& onTree)
{
    const double S = cfg.sectorSizeMeters;
    const double originX = static_cast<double>(coord.x) * S;
    const double originZ = static_cast<double>(coord.z) * S;
    uint64_t rng = sectorSeed(cfg.worldSeed, coord);
    // Advance past texture & foliage material RNG draws to stay bit-exact with generateSector.
    for (int i = 0; i < 8; ++i) {
        (void)randFloat01(rng);
    }
    (void)randFloat01(rng);
    (void)randFloat01(rng);

    for (uint32_t b = 0; b < cfg.buildingsPerSector; ++b) {
        const double lx = (0.15 + 0.70 * randFloat01(rng)) * S;
        const double lz = (0.15 + 0.70 * randFloat01(rng)) * S;
        const double wx = originX + lx;
        const double wz = originZ + lz;
        const double wy = evalTerrainHeight ? ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz) : 0.0;
        const double scaleXZ = 0.8 + 0.9 * randFloat01(rng);
        const double scaleY = 0.7 + 1.4 * randFloat01(rng);
        const double yaw = static_cast<double>(randFloat01(rng) * 6.2831853f);
        onTower(wx, wz, wy, scaleXZ, scaleY, yaw);
    }

    for (uint32_t f = 0; f < cfg.foliageClustersPerSector; ++f) {
        const double lx = (0.08 + 0.84 * randFloat01(rng)) * S;
        const double lz = (0.08 + 0.84 * randFloat01(rng)) * S;
        const double wx = originX + lx;
        const double wz = originZ + lz;
        const double wy = evalTerrainHeight ? ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz) : 0.0;
        const double s = 0.8 + 0.8 * randFloat01(rng);
        onTree(wx, wz, wy, s);
    }
}

void appendTransformedMesh(MeshDesc& dst, const MeshDesc& src, const glm::mat4& xf) {
    const uint32_t basePos = static_cast<uint32_t>(dst.positions.size());
    const glm::mat3 normalMat = glm::transpose(glm::inverse(glm::mat3(xf)));
    dst.positions.reserve(dst.positions.size() + src.positions.size());
    for (const glm::vec4& p : src.positions) {
        dst.positions.push_back(xf * glm::vec4(glm::vec3(p), 1.0f));
    }
    dst.indices.reserve(dst.indices.size() + src.indices.size());
    for (uint32_t idx : src.indices) {
        dst.indices.push_back(basePos + idx);
    }
    dst.triangles.reserve(dst.triangles.size() + src.triangles.size());
    for (TriangleGPU t : src.triangles) {
        const glm::vec3 p0(xf * glm::vec4(glm::vec3(t.v0.position), 1.0f));
        const glm::vec3 p1(xf * glm::vec4(glm::vec3(t.v1.position), 1.0f));
        const glm::vec3 p2(xf * glm::vec4(glm::vec3(t.v2.position), 1.0f));
        t.v0.position = glm::vec4(p0, t.v0.position.w);
        t.v1.position = glm::vec4(p1, t.v1.position.w);
        t.v2.position = glm::vec4(p2, t.v2.position.w);
        t.v0.normal = glm::vec4(glm::normalize(normalMat * glm::vec3(t.v0.normal)), t.v0.normal.w);
        t.v1.normal = glm::vec4(glm::normalize(normalMat * glm::vec3(t.v1.normal)), t.v1.normal.w);
        t.v2.normal = glm::vec4(glm::normalize(normalMat * glm::vec3(t.v2.normal)), t.v2.normal.w);
        dst.triangles.push_back(t);
    }
}

void appendRingStackClosed(
    MeshDesc& mesh,
    const std::vector<std::vector<glm::vec3>>& rings,
    const std::vector<float>& ringV,
    float uScale,
    bool capBottom,
    bool capTop)
{
    if (rings.size() < 2u || rings.front().size() < 3u) return;
    const size_t segs = rings.front().size();

    auto appendQuadVerts = [&](const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& d,
                               const glm::vec2& uva, const glm::vec2& uvb, const glm::vec2& uvc, const glm::vec2& uvd) {
        const glm::vec3 cr0 = glm::cross(b - a, c - a);
        const float l0 = glm::length(cr0);
        if (l0 > 1e-6f) {
            const glm::vec3 n0 = cr0 / l0;
            const uint32_t ia = static_cast<uint32_t>(mesh.positions.size());
            mesh.positions.push_back(glm::vec4(a, 1.0f));
            mesh.positions.push_back(glm::vec4(b, 1.0f));
            mesh.positions.push_back(glm::vec4(c, 1.0f));
            mesh.indices.push_back(ia);
            mesh.indices.push_back(ia + 1u);
            mesh.indices.push_back(ia + 2u);
            TriangleGPU tri{};
            tri.v0.position = glm::vec4(a, uva.x);
            tri.v1.position = glm::vec4(b, uvb.x);
            tri.v2.position = glm::vec4(c, uvc.x);
            tri.v0.normal = glm::vec4(n0, uva.y);
            tri.v1.normal = glm::vec4(n0, uvb.y);
            tri.v2.normal = glm::vec4(n0, uvc.y);
            tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            tri.materialId = 0u;
            mesh.triangles.push_back(tri);
        }
        const glm::vec3 cr1 = glm::cross(c - a, d - a);
        const float l1 = glm::length(cr1);
        if (l1 > 1e-6f) {
            const glm::vec3 n1 = cr1 / l1;
            const uint32_t ia = static_cast<uint32_t>(mesh.positions.size());
            mesh.positions.push_back(glm::vec4(a, 1.0f));
            mesh.positions.push_back(glm::vec4(c, 1.0f));
            mesh.positions.push_back(glm::vec4(d, 1.0f));
            mesh.indices.push_back(ia);
            mesh.indices.push_back(ia + 1u);
            mesh.indices.push_back(ia + 2u);
            TriangleGPU tri{};
            tri.v0.position = glm::vec4(a, uva.x);
            tri.v1.position = glm::vec4(c, uvc.x);
            tri.v2.position = glm::vec4(d, uvd.x);
            tri.v0.normal = glm::vec4(n1, uva.y);
            tri.v1.normal = glm::vec4(n1, uvc.y);
            tri.v2.normal = glm::vec4(n1, uvd.y);
            tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            tri.materialId = 0u;
            mesh.triangles.push_back(tri);
        }
    };

    for (size_t r = 0; r + 1u < rings.size(); ++r) {
        const float v0 = ringV[r];
        const float v1 = ringV[r + 1u];
        for (size_t s = 0; s < segs; ++s) {
            const size_t sn = (s + 1u) % segs;
            const float u0 = (static_cast<float>(s) / static_cast<float>(segs)) * uScale;
            const float u1 = (static_cast<float>(s + 1u) / static_cast<float>(segs)) * uScale;
            appendQuadVerts(
                rings[r][s], rings[r][sn], rings[r + 1u][sn], rings[r + 1u][s],
                glm::vec2(u0, v0), glm::vec2(u1, v0), glm::vec2(u1, v1), glm::vec2(u0, v1));
        }
    }

    auto appendCap = [&](const std::vector<glm::vec3>& ring, bool flip) {
        glm::vec3 center(0.0f);
        for (const glm::vec3& p : ring) center += p;
        center /= static_cast<float>(ring.size());
        const glm::vec3 n = flip ? glm::vec3(0.0f, -1.0f, 0.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
        for (size_t s = 0; s < segs; ++s) {
            const size_t sn = (s + 1u) % segs;
            const glm::vec3& pa = center;
            const glm::vec3& pb = flip ? ring[sn] : ring[s];
            const glm::vec3& pc = flip ? ring[s] : ring[sn];
            const uint32_t ia = static_cast<uint32_t>(mesh.positions.size());
            mesh.positions.push_back(glm::vec4(pa, 1.0f));
            mesh.positions.push_back(glm::vec4(pb, 1.0f));
            mesh.positions.push_back(glm::vec4(pc, 1.0f));
            mesh.indices.push_back(ia);
            mesh.indices.push_back(ia + 1u);
            mesh.indices.push_back(ia + 2u);
            TriangleGPU tri{};
            tri.v0.position = glm::vec4(pa, 0.5f);
            tri.v1.position = glm::vec4(pb, 0.0f);
            tri.v2.position = glm::vec4(pc, 1.0f);
            tri.v0.normal = tri.v1.normal = tri.v2.normal = glm::vec4(n, 0.5f);
            tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            tri.materialId = 0u;
            mesh.triangles.push_back(tri);
        }
    };
    if (capBottom) appendCap(rings.front(), true);
    if (capTop) appendCap(rings.back(), false);
}

MeshDesc buildDenseTowerPrototypeMesh() {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    constexpr size_t kSegs = 24u;
    const std::array<float, 14> heights = {
        -1.2f, 0.4f, 2.2f, 2.8f,
        4.6f, 6.8f, 9.0f, 11.2f, 13.4f, 15.6f,
        16.2f, 17.2f, 18.0f, 19.8f
    };
    const std::array<float, 14> baseRadii = {
        4.3f, 4.1f, 3.7f, 3.2f,
        3.05f, 3.00f, 2.95f, 2.90f, 2.85f, 2.95f,
        3.50f, 3.35f, 2.15f, 0.35f
    };

    std::vector<std::vector<glm::vec3>> rings(heights.size());
    std::vector<float> ringV(heights.size());
    for (size_t r = 0; r < heights.size(); ++r) {
        rings[r].resize(kSegs);
        ringV[r] = heights[r] * 0.14f;
        const bool isShaft = (r >= 4u && r <= 9u);
        const bool isCornice = (r == 10u || r == 11u);
        for (size_t s = 0; s < kSegs; ++s) {
            const float ang = (static_cast<float>(s) / static_cast<float>(kSegs)) * 6.28318530f;
            float rad = baseRadii[r];
            if (isShaft) {
                rad += ((s % 2u) == 0u) ? 0.24f : -0.14f;
            } else if (isCornice) {
                rad += ((s % 2u) == 0u) ? 0.16f : 0.0f;
            }
            rings[r][s] = glm::vec3(rad * std::cos(ang), heights[r], rad * std::sin(ang));
        }
    }
    appendRingStackClosed(mesh, rings, ringV, 3.0f, true, true);

    for (int p = 0; p < 4; ++p) {
        const float ang = static_cast<float>(p) * 1.5707963f + 0.7853981f;
        const float cx = 3.1f * std::cos(ang);
        const float cz = 3.1f * std::sin(ang);
        std::vector<std::vector<glm::vec3>> pier(4);
        std::vector<float> pv = { -0.2f, 0.6f, 1.4f, 2.0f };
        const std::array<float, 4> py = { -1.2f, 2.6f, 6.4f, 9.6f };
        const std::array<float, 4> pr = { 0.85f, 0.78f, 0.64f, 0.35f };
        for (size_t r = 0; r < 4; ++r) {
            pier[r].resize(8);
            for (size_t s = 0; s < 8; ++s) {
                const float pa = (static_cast<float>(s) / 8.0f) * 6.28318530f;
                pier[r][s] = glm::vec3(cx + pr[r] * std::cos(pa), py[r], cz + pr[r] * std::sin(pa));
            }
        }
        appendRingStackClosed(mesh, pier, pv, 1.0f, true, true);
    }

    return mesh;
}

MeshDesc buildDenseConiferPrototypeMesh() {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    {
        constexpr size_t kTrunkSegs = 12u;
        const std::array<float, 5> ty = { -0.6f, 0.6f, 1.8f, 3.0f, 4.2f };
        const std::array<float, 5> tr = { 0.54f, 0.44f, 0.36f, 0.28f, 0.18f };
        std::vector<std::vector<glm::vec3>> rings(5);
        std::vector<float> rv = { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f };
        for (size_t r = 0; r < 5; ++r) {
            rings[r].resize(kTrunkSegs);
            for (size_t s = 0; s < kTrunkSegs; ++s) {
                const float a = (static_cast<float>(s) / static_cast<float>(kTrunkSegs)) * 6.28318530f;
                const float flute = (r == 0u && (s % 2u) == 0u) ? 0.10f : 0.0f;
                rings[r][s] = glm::vec3((tr[r] + flute) * std::cos(a), ty[r], (tr[r] + flute) * std::sin(a));
            }
        }
        appendRingStackClosed(mesh, rings, rv, 1.0f, true, true);
    }

    constexpr size_t kFoliageSegs = 16u;
    struct Tier { float yBot; float yMid; float yTop; float rBot; float rMid; float rTop; float phase; };
    const std::array<Tier, 5> tiers = {{
        { 1.7f, 2.9f, 4.2f, 2.95f, 2.15f, 0.55f, 0.00f },
        { 3.1f, 4.3f, 5.6f, 2.50f, 1.80f, 0.48f, 0.39f },
        { 4.5f, 5.6f, 6.8f, 2.02f, 1.45f, 0.40f, 0.19f },
        { 5.8f, 6.8f, 7.9f, 1.50f, 1.05f, 0.30f, 0.58f },
        { 7.0f, 8.1f, 9.3f, 0.96f, 0.62f, 0.08f, 0.12f }
    }};
    for (const Tier& t : tiers) {
        std::vector<std::vector<glm::vec3>> rings(3);
        std::vector<float> rv = { 0.0f, 0.5f, 1.0f };
        const std::array<float, 3> ys = { t.yBot, t.yMid, t.yTop };
        const std::array<float, 3> rs = { t.rBot, t.rMid, t.rTop };
        for (size_t r = 0; r < 3; ++r) {
            rings[r].resize(kFoliageSegs);
            for (size_t s = 0; s < kFoliageSegs; ++s) {
                const float a = (static_cast<float>(s) / static_cast<float>(kFoliageSegs)) * 6.28318530f + t.phase;
                const bool tip = ((s % 2u) == 0u);
                const float lobeR = rs[r] * (tip ? 1.12f : 0.72f);
                const float droopY = ys[r] + (r == 0u ? (tip ? -0.22f : 0.10f) : 0.0f);
                rings[r][s] = glm::vec3(lobeR * std::cos(a), droopY, lobeR * std::sin(a));
            }
        }
        appendRingStackClosed(mesh, rings, rv, 2.0f, true, true);
    }

    return mesh;
}

MeshDesc buildDenseMonumentPrototypeMesh() {
    MeshDesc mesh = makeDenseIndexedSphereMesh(26u, 32u, 5.0f);
    constexpr size_t kSegs = 24u;
    std::vector<std::vector<glm::vec3>> collar(4);
    std::vector<float> cv = { 0.0f, 0.33f, 0.66f, 1.0f };
    const std::array<float, 4> cy = { -0.45f, -0.35f, 0.35f, 0.45f };
    const std::array<float, 4> cr = { 4.95f, 5.45f, 5.45f, 4.95f };
    for (size_t r = 0; r < 4; ++r) {
        collar[r].resize(kSegs);
        for (size_t s = 0; s < kSegs; ++s) {
            const float a = (static_cast<float>(s) / static_cast<float>(kSegs)) * 6.28318530f;
            collar[r][s] = glm::vec3(cr[r] * std::cos(a), cy[r], cr[r] * std::sin(a));
        }
    }
    appendRingStackClosed(mesh, collar, cv, 4.0f, false, false);
    return mesh;
}

MeshDesc buildForestGroveMesh(uint64_t seed,
                              uint32_t treeCount,
                              float halfExtent,
                              uint32_t detailTier,
                              float baseExtendDown)
{
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    const uint32_t gridSide = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(treeCount)))));
    const float cellW = (2.0f * halfExtent) / static_cast<float>(gridSide);
    uint64_t rng = seed ^ 0x6c8e9cf570932bd5ull;

    std::vector<uint32_t> perm(size_t(gridSide) * gridSide);
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = static_cast<uint32_t>(i);
    for (size_t i = perm.size(); i > 1u; --i) {
        const size_t j = static_cast<size_t>(splitmix64(rng) % i);
        std::swap(perm[i - 1u], perm[j]);
    }

    auto appendPyramidSides = [&](const glm::vec3& tip, float baseY, float cx, float cz, float radiusXZ, uint32_t sides, float yaw) {
        for (uint32_t s = 0u; s < sides; ++s) {
            const float a0 = yaw + (static_cast<float>(s) / static_cast<float>(sides)) * 6.28318530f;
            const float a1 = yaw + (static_cast<float>(s + 1u) / static_cast<float>(sides)) * 6.28318530f;
            const glm::vec3 p0(cx + radiusXZ * std::cos(a0), baseY, cz + radiusXZ * std::sin(a0));
            const glm::vec3 p1(cx + radiusXZ * std::cos(a1), baseY, cz + radiusXZ * std::sin(a1));
            const glm::vec3 cr = glm::cross(p1 - tip, p0 - tip);
            const float len = glm::length(cr);
            const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
            appendTriangle(mesh, tip, p1, p0, n, n, n, {0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f});
        }
    };

    for (uint32_t t = 0u; t < treeCount; ++t) {
        const uint32_t cellIdx = perm[t % perm.size()];
        const uint32_t gx = cellIdx % gridSide;
        const uint32_t gz = cellIdx / gridSide;
        const float jx = 0.14f + 0.72f * randFloat01(rng);
        const float jz = 0.14f + 0.72f * randFloat01(rng);
        const float cx = -halfExtent + (static_cast<float>(gx) + jx) * cellW;
        const float cz = -halfExtent + (static_cast<float>(gz) + jz) * cellW;
        const float scaleH = 0.78f + 0.56f * randFloat01(rng);
        const float scaleR = 0.75f + 0.50f * randFloat01(rng);
        const float yaw = randFloat01(rng) * 6.28318530f;
        const float hTotal = (detailTier >= 2u ? 13.0f : 12.2f) * scaleH;
        const float rBase = (detailTier >= 2u ? 3.8f : 3.1f) * scaleR;

        if (detailTier == 0u) {
            // 2-tier 6-sided conifer crown + rooted trunk box (28 tris/tree)
            const float trunkW = 0.42f * scaleR;
            appendBox(mesh,
                      glm::vec3(cx - trunkW, -baseExtendDown, cz - trunkW),
                      glm::vec3(cx + trunkW, 3.8f * scaleH, cz + trunkW));
            appendPyramidSides(glm::vec3(cx, hTotal * 0.70f, cz), -baseExtendDown * 0.35f + 2.0f * scaleH, cx, cz, rBase, 6u, yaw);
            appendPyramidSides(glm::vec3(cx, hTotal, cz), hTotal * 0.44f, cx, cz, rBase * 0.72f, 6u, yaw + 0.5236f);
        } else if (detailTier == 1u) {
            // 2-tier 4-sided conifer (16 tris/tree)
            appendPyramidSides(glm::vec3(cx, hTotal * 0.70f, cz), -baseExtendDown, cx, cz, rBase, 4u, yaw);
            appendPyramidSides(glm::vec3(cx, hTotal, cz), hTotal * 0.42f, cx, cz, rBase * 0.72f, 4u, yaw + 0.7854f);
        } else if (detailTier == 2u) {
            // 6-sided full conifer spire (6 tris/tree)
            appendPyramidSides(glm::vec3(cx, hTotal, cz), -baseExtendDown, cx, cz, rBase, 6u, yaw);
        } else {
            // 3-sided 3D conifer spire grounded deep into underlying terrain (3 tris/tree -> crisp distant silhouettes + fast BVH traversal)
            appendPyramidSides(glm::vec3(cx, hTotal, cz), -baseExtendDown, cx, cz, rBase, 3u, yaw);
        }
    }

    return mesh;
}

void appendPyramidSidesToMesh(
    MeshDesc& mesh,
    const glm::vec3& tip,
    float baseY,
    float cx,
    float cz,
    float radiusXZ,
    uint32_t sides,
    float yaw)
{
    for (uint32_t s = 0u; s < sides; ++s) {
        const float a0 = yaw + (static_cast<float>(s) / static_cast<float>(sides)) * 6.28318530f;
        const float a1 = yaw + (static_cast<float>(s + 1u) / static_cast<float>(sides)) * 6.28318530f;
        const glm::vec3 p0(cx + radiusXZ * std::cos(a0), baseY, cz + radiusXZ * std::sin(a0));
        const glm::vec3 p1(cx + radiusXZ * std::cos(a1), baseY, cz + radiusXZ * std::sin(a1));
        const glm::vec3 cr = glm::cross(p1 - tip, p0 - tip);
        const float len = glm::length(cr);
        const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
        appendTriangle(mesh, tip, p1, p0, n, n, n, {0.5f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f});
    }
}

void appendGroundedSubcellForestAssets(
    const ProceduralWorldConfig& cfg,
    uint32_t targetLod,
    double originX,
    double originZ,
    double tileSize,
    uint32_t foliageMatIdx,
    BvhDomain detailDomain,
    bool emitProxyCones,
    SectorPayload& outPayload)
{
    const uint32_t gridN = 3u;
    const uint32_t treesPerSubcluster = (targetLod == 0u) ? 24u : 72u;
    const float baseExtendDown = (targetLod == 0u) ? 1.8f : 2.0f;

    const double cellSize = tileSize / static_cast<double>(gridN);
    const double halfCell = 0.5 * cellSize;
    const double slopeEps = std::max(3.5, halfCell * 0.35);
    const double S = cfg.sectorSizeMeters;
    const uint32_t sideCount = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(treesPerSubcluster)))));
    const double subStep = cellSize / static_cast<double>(sideCount);

    struct PlacedTree {
        double wx = 0.0;
        double wz = 0.0;
        double wy = 0.0;
        float scaleR = 1.0f;
        float yaw = 0.0f;
        float hTotal = 12.0f;
        float rBase = 3.2f;
        float baseExt = 1.8f;
    };
    std::vector<PlacedTree> placedTrees;
    placedTrees.reserve(treesPerSubcluster);

    for (uint32_t gz = 0u; gz < gridN; ++gz) {
        for (uint32_t gx = 0u; gx < gridN; ++gx) {
            const double cxWorld = originX + (static_cast<double>(gx) + 0.5) * cellSize;
            const double czWorld = originZ + (static_cast<double>(gz) + 0.5) * cellSize;
            const double hC = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, cxWorld, czWorld);
            const float density = ProceduralWorldGenerator::sampleForestDensity(cfg.worldSeed, cxWorld, czWorld, hC);
            if (density < 0.16f) {
                continue;
            }
            const float slope = sampleTerrainSlope(cfg.worldSeed, cxWorld, czWorld, slopeEps);
            if (slope > 0.58f) {
                continue;
            }

            const uint32_t actualCount = std::max(4u, static_cast<uint32_t>(std::round(static_cast<double>(treesPerSubcluster) * std::clamp(density * 1.15f, 0.35f, 1.0f))));
            uint64_t rng = cfg.worldSeed ^ (static_cast<uint64_t>(std::llround(cxWorld * 0.25)) * 0x9e3779b97f4a7c15ull)
                                           ^ (static_cast<uint64_t>(std::llround(czWorld * 0.25)) * 0xc2b2ae3d27d4eb4full)
                                           ^ (uint64_t(targetLod + 1u) * 0x517cc1b727220a95ull);
            (void)splitmix64(rng);

            const uint32_t cellTotal = sideCount * sideCount;
            double minY = 1e9;
            double maxY = -1e9;
            placedTrees.clear();

            for (uint32_t t = 0u; t < actualCount; ++t) {
                const uint32_t slot = static_cast<uint32_t>((uint64_t(t) * 2654435761ull + splitmix64(rng)) % cellTotal);
                const uint32_t sxIdx = slot % sideCount;
                const uint32_t szIdx = slot / sideCount;
                const double wx = (originX + static_cast<double>(gx) * cellSize) + (static_cast<double>(sxIdx) + 0.16 + 0.68 * randFloat01(rng)) * subStep;
                const double wz = (originZ + static_cast<double>(gz) * cellSize) + (static_cast<double>(szIdx) + 0.16 + 0.68 * randFloat01(rng)) * subStep;

                if (targetLod == 0u) {
                    const double slx = wx - std::floor(wx / S) * S;
                    const double slz = wz - std::floor(wz / S) * S;
                    const double dMonSq = (slx - 0.5 * S) * (slx - 0.5 * S) + (slz - 0.5 * S) * (slz - 0.5 * S);
                    if (dMonSq < 34.0 * 34.0) {
                        continue;
                    }
                }

                const double wy = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz);
                const float tSlope = sampleTerrainSlope(cfg.worldSeed, wx, wz, 3.0);
                const float scaleH = 0.85f + 0.55f * randFloat01(rng);
                const float scaleR = 0.85f + 0.45f * randFloat01(rng);
                const float yaw = randFloat01(rng) * 6.28318530f;
                const float hTotal = 12.2f * scaleH;
                const float rBase = 3.2f * scaleR;
                if (tSlope > 0.58f) {
                    continue;
                }
                if (ProceduralWorldGenerator::sampleForestDensity(cfg.worldSeed, wx, wz, wy) < 0.14f) {
                    continue;
                }
                const float treeBaseExt = std::max(baseExtendDown, 3.2f * tSlope + 0.8f);

                minY = std::min(minY, wy - static_cast<double>(treeBaseExt));
                maxY = std::max(maxY, wy + static_cast<double>(hTotal));
                placedTrees.push_back(PlacedTree{ wx, wz, wy, scaleR, yaw, hTotal, rBase, treeBaseExt });
            }

            if (placedTrees.empty()) {
                continue;
            }

            const double midY = 0.5 * (minY + maxY);
            const double halfY = std::max(8.0, 0.5 * (maxY - minY));
            const float boundsR = static_cast<float>(std::sqrt(2.0 * halfCell * halfCell + halfY * halfY));

            SectorMeshAsset cellAsset{};
            cellAsset.lodLevel = targetLod;
            cellAsset.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
            cellAsset.mesh.isOpaque = true;

            SectorMeshAsset proxyAsset{};
            proxyAsset.lodLevel = targetLod;
            proxyAsset.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
            proxyAsset.mesh.isOpaque = true;

            for (size_t i = 0; i < placedTrees.size(); ++i) {
                const PlacedTree& pt = placedTrees[i];
                const float lx = static_cast<float>(pt.wx - cxWorld);
                const float fy = static_cast<float>(pt.wy - midY);
                const float lz = static_cast<float>(pt.wz - czWorld);
                if (targetLod == 0u) {
                    const float trunkR = 0.50f * pt.scaleR;
                    appendPyramidSidesToMesh(cellAsset.mesh, glm::vec3(lx, fy + pt.hTotal * 0.36f, lz), fy - pt.baseExt, lx, lz, trunkR, 4u, pt.yaw);
                    appendPyramidSidesToMesh(cellAsset.mesh, glm::vec3(lx, fy + pt.hTotal * 0.72f, lz), fy - pt.baseExt * 0.25f + pt.hTotal * 0.15f, lx, lz, pt.rBase, 5u, pt.yaw);
                    appendPyramidSidesToMesh(cellAsset.mesh, glm::vec3(lx, fy + pt.hTotal, lz), fy + pt.hTotal * 0.44f, lx, lz, pt.rBase * 0.72f, 4u, pt.yaw + 0.4f);
                } else {
                    appendPyramidSidesToMesh(cellAsset.mesh, glm::vec3(lx, fy + pt.hTotal * 0.72f, lz), fy - pt.baseExt, lx, lz, pt.rBase, 4u, pt.yaw);
                    appendPyramidSidesToMesh(cellAsset.mesh, glm::vec3(lx, fy + pt.hTotal, lz), fy + pt.hTotal * 0.44f, lx, lz, pt.rBase * 0.72f, 4u, pt.yaw + 0.7854f);
                }

                // Separating-Hyperplane Convex Inset Proxy Core (every 2nd tree in LOD 0 only):
                if (emitProxyCones && targetLod == 0u && ((i & 1u) == 0u)) {
                    const float pBaseY = fy + pt.hTotal * 0.20f;
                    const float pTipY = fy + pt.hTotal * 0.76f;
                    const float pRadius = pt.rBase * 0.42f;
                    appendPyramidSidesToMesh(proxyAsset.mesh, glm::vec3(lx, pTipY, lz), pBaseY, lx, lz, pRadius, 3u, pt.yaw);
                }
            }

            glm::dmat4 cellXf(1.0);
            cellXf[3] = glm::dvec4(cxWorld, midY, czWorld, 1.0);
            const uint32_t cellFlags = ((targetLod + 1u) << 8u) | (((gz * gridN + gx) & 0xFFu) << 16u);
            ClusterLodCutMetadata cellCull{};
            cellCull.enabled = 2u;
            cellCull.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, boundsR);
            cellCull.selfError = 0.0f; // Derived dynamically from streamer LOD 0 keep radius

            const uint32_t mIdx = static_cast<uint32_t>(outPayload.meshes.size());
            outPayload.meshes.push_back(std::move(cellAsset));
            outPayload.instances.push_back({ mIdx, foliageMatIdx, cellXf, 0xFFu, cellFlags, detailDomain, cellCull });

            if (emitProxyCones && targetLod == 0u && !proxyAsset.mesh.triangles.empty()) {
                const uint32_t pmIdx = static_cast<uint32_t>(outPayload.meshes.size());
                outPayload.meshes.push_back(std::move(proxyAsset));
                outPayload.instances.push_back({ pmIdx, foliageMatIdx, cellXf, 0xFFu, cellFlags, BvhDomain::ProxyOnly, {} });
            }

            outPayload.mergedTreeClusters.push_back(MergedTreeSubclusterBounds{
                .worldCenter = glm::dvec3(cxWorld, midY, czWorld),
                .boundsRadius = boundsR,
                .treeCount = static_cast<uint32_t>(placedTrees.size())
            });
        }
    }
}

void appendBakedLod1ForestHlodForChildSector(
    const ProceduralWorldConfig& cfg,
    SectorCoord sc,
    uint32_t foliageMatIdx,
    BvhDomain detailDomain,
    SectorPayload& outPayload)
{
    const double S = cfg.sectorSizeMeters;
    const double childOriginX = static_cast<double>(sc.x) * S;
    const double childOriginZ = static_cast<double>(sc.z) * S;
    constexpr uint32_t gridN = 3u;
    constexpr uint32_t treesPerSubcluster = 24u;
    constexpr float baseExtendDown = 1.8f;

    const double cellSize = S / static_cast<double>(gridN);
    const double halfCell = 0.5 * cellSize;
    const double slopeEps = std::max(3.5, halfCell * 0.35);
    const uint32_t sideCount = 5u;
    const double subStep = cellSize / static_cast<double>(sideCount);

    struct KeptTree {
        double wx = 0.0;
        double wz = 0.0;
        double wy = 0.0;
        float yaw = 0.0f;
        float hTotal = 12.0f;
        float rBase = 3.2f;
        float baseExt = 1.8f;
    };
    std::vector<KeptTree> keptTrees;
    keptTrees.reserve(108u);
    double minY = 1e9;
    double maxY = -1e9;
    uint32_t validIdx = 0u;

    for (uint32_t gz = 0u; gz < gridN; ++gz) {
        for (uint32_t gx = 0u; gx < gridN; ++gx) {
            const double cxWorld = childOriginX + (static_cast<double>(gx) + 0.5) * cellSize;
            const double czWorld = childOriginZ + (static_cast<double>(gz) + 0.5) * cellSize;
            const double hC = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, cxWorld, czWorld);
            const float density = ProceduralWorldGenerator::sampleForestDensity(cfg.worldSeed, cxWorld, czWorld, hC);
            if (density < 0.16f) {
                continue;
            }
            const float slope = sampleTerrainSlope(cfg.worldSeed, cxWorld, czWorld, slopeEps);
            if (slope > 0.58f) {
                continue;
            }

            const uint32_t actualCount = std::max(4u, static_cast<uint32_t>(std::round(static_cast<double>(treesPerSubcluster) * std::clamp(density * 1.15f, 0.35f, 1.0f))));
            uint64_t rng = cfg.worldSeed ^ (static_cast<uint64_t>(std::llround(cxWorld * 0.25)) * 0x9e3779b97f4a7c15ull)
                                           ^ (static_cast<uint64_t>(std::llround(czWorld * 0.25)) * 0xc2b2ae3d27d4eb4full)
                                           ^ (uint64_t(1u) * 0x517cc1b727220a95ull);
            (void)splitmix64(rng);

            const uint32_t cellTotal = sideCount * sideCount;
            for (uint32_t t = 0u; t < actualCount; ++t) {
                const uint32_t slot = static_cast<uint32_t>((uint64_t(t) * 2654435761ull + splitmix64(rng)) % cellTotal);
                const uint32_t sxIdx = slot % sideCount;
                const uint32_t szIdx = slot / sideCount;
                const double wx = (childOriginX + static_cast<double>(gx) * cellSize) + (static_cast<double>(sxIdx) + 0.16 + 0.68 * randFloat01(rng)) * subStep;
                const double wz = (childOriginZ + static_cast<double>(gz) * cellSize) + (static_cast<double>(szIdx) + 0.16 + 0.68 * randFloat01(rng)) * subStep;

                const double slx = wx - std::floor(wx / S) * S;
                const double slz = wz - std::floor(wz / S) * S;
                const double dMonSq = (slx - 0.5 * S) * (slx - 0.5 * S) + (slz - 0.5 * S) * (slz - 0.5 * S);
                if (dMonSq < 34.0 * 34.0) {
                    continue;
                }

                const double wy = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz);
                const float tSlope = sampleTerrainSlope(cfg.worldSeed, wx, wz, 3.0);
                const float scaleH = 0.85f + 0.55f * randFloat01(rng);
                const float scaleR = 0.85f + 0.45f * randFloat01(rng);
                const float yaw = randFloat01(rng) * 6.28318530f;
                const float hTotal = 12.2f * scaleH;
                const float rBase = 3.2f * scaleR;
                if (tSlope > 0.58f) {
                    continue;
                }
                if (ProceduralWorldGenerator::sampleForestDensity(cfg.worldSeed, wx, wz, wy) < 0.14f) {
                    continue;
                }
                const float treeBaseExt = std::max(baseExtendDown, 3.2f * tSlope + 0.8f);
                if ((validIdx++ & 1u) != 0u) {
                    continue;
                }
                minY = std::min(minY, wy - static_cast<double>(treeBaseExt));
                maxY = std::max(maxY, wy + static_cast<double>(hTotal));
                keptTrees.push_back(KeptTree{ wx, wz, wy, yaw, hTotal, rBase * 1.12f, treeBaseExt });
            }
        }
    }

    if (keptTrees.empty()) {
        return;
    }

    const double sectorCenterX = childOriginX + 0.5 * S;
    const double sectorCenterZ = childOriginZ + 0.5 * S;
    const double midY = 0.5 * (minY + maxY);
    const double halfY = std::max(8.0, 0.5 * (maxY - minY));
    const float boundsR = static_cast<float>(std::sqrt(0.5 * S * S + halfY * halfY));

    SectorMeshAsset hlodAsset{};
    hlodAsset.lodLevel = 1u;
    hlodAsset.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    hlodAsset.mesh.isOpaque = true;

    for (const KeptTree& kt : keptTrees) {
        const float lx = static_cast<float>(kt.wx - sectorCenterX);
        const float fy = static_cast<float>(kt.wy - midY);
        const float lz = static_cast<float>(kt.wz - sectorCenterZ);
        appendPyramidSidesToMesh(hlodAsset.mesh, glm::vec3(lx, fy + kt.hTotal, lz), fy - kt.baseExt, lx, lz, kt.rBase, 3u, kt.yaw);
    }

    glm::dmat4 sectorXf(1.0);
    sectorXf[3] = glm::dvec4(sectorCenterX, midY, sectorCenterZ, 1.0);
    const uint32_t cellFlags = (2u << 8u) | (static_cast<uint32_t>((sc.x * 31 + sc.z) & 0xFF) << 16u);
    ClusterLodCutMetadata cellCull{};
    cellCull.enabled = 2u;
    cellCull.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, boundsR);
    cellCull.selfError = 0.0f; // Derived dynamically from streamer LOD 0 keep radius

    const uint32_t mIdx = static_cast<uint32_t>(outPayload.meshes.size());
    outPayload.meshes.push_back(std::move(hlodAsset));
    outPayload.instances.push_back({ mIdx, foliageMatIdx, sectorXf, 0xFFu, cellFlags, detailDomain, cellCull });
    outPayload.mergedTreeClusters.push_back(MergedTreeSubclusterBounds{
        .worldCenter = glm::dvec3(sectorCenterX, midY, sectorCenterZ),
        .boundsRadius = boundsR,
        .treeCount = static_cast<uint32_t>(keptTrees.size())
    });
}

void appendForestGrovesForTile(
    const ProceduralWorldConfig& cfg,
    uint32_t targetLod,
    double originX,
    double originZ,
    double tileSize,
    const std::vector<SharedMeshPrototype>& sharedMeshes,
    std::vector<SectorSharedMeshInstance>& outInstances)
{
    if (!cfg.enableVirtualizedClusterDags || sharedMeshes.size() < 12u) {
        return;
    }

    const uint32_t tierIdx = std::min<uint32_t>(targetLod, 5u);
    uint32_t gridN = 3u;
    switch (targetLod) {
        case 0u: gridN = 3u; break;
        case 1u: gridN = 3u; break;
        case 2u: gridN = 4u; break;
        case 3u: gridN = 5u; break;
        case 4u: gridN = 7u; break;
        case 5u: gridN = 8u; break;
        default: gridN = 8u; break;
    }

    const double cellSize = tileSize / static_cast<double>(gridN);
    const double halfCell = 0.5 * cellSize;
    const uint32_t baseProtoIdx = tierIdx * 2u;
    const double baseHalfExt = std::max(1.0, static_cast<double>(sharedMeshes[baseProtoIdx].footprintRadius));
    const double scaleXZ = halfCell / baseHalfExt;
    const double scaleY = (scaleXZ > 1.0) ? (1.0 + 0.30 * (scaleXZ - 1.0)) : (0.90 + 0.10 * scaleXZ);

    const double slopeEps = std::max(4.0, halfCell * 0.45);
    for (uint32_t gz = 0u; gz < gridN; ++gz) {
        for (uint32_t gx = 0u; gx < gridN; ++gx) {
            const double wx = originX + (static_cast<double>(gx) + 0.5) * cellSize;
            const double wz = originZ + (static_cast<double>(gz) + 0.5) * cellSize;

            // Keep LOD 0 monument plaza & spawn corridor clear while densely filling foothills & slopes
            if (targetLod == 0u) {
                const double sectorLocalX = wx - std::floor(wx / tileSize) * tileSize;
                const double sectorLocalZ = wz - std::floor(wz / tileSize) * tileSize;
                const double dMonSq = (sectorLocalX - 0.5 * tileSize) * (sectorLocalX - 0.5 * tileSize) +
                                      (sectorLocalZ - 0.5 * tileSize) * (sectorLocalZ - 0.5 * tileSize);
                if (dMonSq < 34.0 * 34.0) {
                    continue;
                }
            }

            const double hC = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz);
            const float density = ProceduralWorldGenerator::sampleForestDensity(cfg.worldSeed, wx, wz, hC);
            if (density < 0.16f) {
                continue;
            }
            const float slope = sampleTerrainSlope(cfg.worldSeed, wx, wz, slopeEps);
            const float maxSlope = 0.60f;
            if (slope > maxSlope) {
                continue;
            }

            const double sampleR = std::min(halfCell * 0.72, 160.0);
            const double hE = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx + sampleR, wz);
            const double hW = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx - sampleR, wz);
            const double hN = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz + sampleR);
            const double hS = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx, wz - sampleR);
            const double gxSlope = (hE - hW) / (2.0 * sampleR);
            const double gzSlope = (hN - hS) / (2.0 * sampleR);

            // Minimax vertical anchor + local slope so trees stay grounded even on convex mountain ridges
            const double h00 = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx - sampleR, wz - sampleR);
            const double h10 = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx + sampleR, wz - sampleR);
            const double h01 = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx - sampleR, wz + sampleR);
            const double h11 = ProceduralWorldGenerator::sampleHeight(cfg.worldSeed, wx + sampleR, wz + sampleR);
            const double avgCornerH = 0.25 * (h00 + h10 + h01 + h11);
            const double wy = 0.5 * (hC + avgCornerH) - 0.9;

            uint64_t cellHash = cfg.worldSeed ^ (static_cast<uint64_t>(std::llround(wx * 0.1)) * 0x9e3779b97f4a7c15ull)
                                              ^ (static_cast<uint64_t>(std::llround(wz * 0.1)) * 0xc2b2ae3d27d4eb4full);
            (void)splitmix64(cellHash);
            const uint32_t variant = static_cast<uint32_t>(cellHash & 1ull);
            const double yaw = static_cast<double>((cellHash >> 8u) & 3u) * 1.57079632679;
            const double c = std::cos(yaw);
            const double s = std::sin(yaw);

            // Vertical-shear matrix keeping Y strictly upright while base plane tracks terrain (gxSlope, gzSlope).
            glm::dmat4 xf(1.0);
            xf[0] = glm::dvec4(scaleXZ * c, (gxSlope * c + gzSlope * s) * scaleXZ, scaleXZ * s, 0.0);
            xf[1] = glm::dvec4(0.0, scaleY, 0.0, 0.0);
            xf[2] = glm::dvec4(-scaleXZ * s, (gxSlope * (-s) + gzSlope * c) * scaleXZ, scaleXZ * c, 0.0);
            xf[3] = glm::dvec4(wx, wy, wz, 1.0);

            const SharedMeshPrototype& chosen = sharedMeshes[baseProtoIdx + variant];
            outInstances.push_back(SectorSharedMeshInstance{
                .prototypeId = chosen.prototypeId,
                .materialIndex = 2u,
                .worldTransform = xf,
                .visibilityMask = 0xFFu,
                .instanceSeed = static_cast<uint32_t>(cellHash & 0xFFFFu)
            });
        }
    }
}

} // namespace

ProceduralWorldGenerator::ProceduralWorldGenerator(const ProceduralWorldConfig& config)
    : m_config(config)
{
    m_config.sectorSizeMeters = std::max(16.0, m_config.sectorSizeMeters);
    m_config.terrainSubdivisions = std::clamp(m_config.terrainSubdivisions, 2u, 64u);
    m_config.lowResTexSize = std::clamp(m_config.lowResTexSize, 4u, 64u);
    m_config.highResTexSize = std::max(m_config.lowResTexSize, std::clamp(m_config.highResTexSize, 16u, 512u));

    if (m_config.enableVirtualizedClusterDags) {
        ClusterDagConfig protoCfg = ClusterDagConfig::rtOptimal();
        protoCfg.lockOpenMeshBorders = false;

        m_sharedPrototypes.push_back({ 0u, ClusterDagBuilder::build(buildDenseTowerPrototypeMesh(), protoCfg) });
        m_sharedPrototypes.push_back({ 1u, ClusterDagBuilder::build(buildDenseConiferPrototypeMesh(), protoCfg) });
        m_sharedPrototypes.push_back({ 2u, ClusterDagBuilder::build(buildDenseMonumentPrototypeMesh(), protoCfg) });

        struct GroveTierSpec { uint32_t tier; uint32_t trees; float halfExt; float baseExtendDown; };
        const std::array<GroveTierSpec, 6> groveTiers = {{
            { 0u,   32u,  26.0f, 1.5f },
            { 1u,  128u,  53.0f, 2.2f },
            { 2u,  256u,  80.0f, 3.0f },
            { 3u,  512u, 128.0f, 4.2f },
            { 4u, 1408u, 183.0f, 5.5f },
            { 5u, 2816u, 320.0f, 7.0f },
        }};
        for (const GroveTierSpec& spec : groveTiers) {
            for (uint32_t v = 0u; v < 2u; ++v) {
                const uint32_t pid = spec.tier * 2u + v;
                const uint64_t seed = m_config.worldSeed ^ (uint64_t(pid + 1u) * 0x9e3779b97f4a7c15ull);
                m_sharedMeshes.push_back(SharedMeshPrototype{
                    .prototypeId = pid,
                    .lodTier = spec.tier,
                    .treeCount = spec.trees,
                    .footprintRadius = spec.halfExt,
                    .mesh = buildForestGroveMesh(seed, spec.trees, spec.halfExt, spec.tier, spec.baseExtendDown)
                });
            }
        }
    }

    if (m_config.dynamicSwarmPerSector > 0u) {
        // 100u: Cohesive swept-wing pure-geometry aerial glider (local pivot transforms, zero detached winglets)
        {
            MeshDesc m{};
            m.blasPolicy = BLASBuildPolicy::StaticCompacted;
            m.isOpaque = true;
            appendBox(m, glm::vec3(-0.28f, -0.20f, -1.55f), glm::vec3(0.28f, 0.20f, 1.40f));
            const glm::mat4 noseXf = glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, 1.35f)),
                                                 1.5707963f, glm::vec3(1.0f, 0.0f, 0.0f));
            appendOctahedron(m, glm::vec3(0.0f), 0.26f, 0.75f, &noseXf);
            const glm::mat4 lWing = glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(-0.22f, 0.0f, 0.25f)),
                                                -0.28f, glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::mat4 rWing = glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(0.22f, 0.0f, 0.25f)),
                                                0.28f, glm::vec3(0.0f, 1.0f, 0.0f));
            appendBox(m, glm::vec3(-2.10f, -0.05f, -0.35f), glm::vec3(0.05f, 0.05f, 0.35f), &lWing);
            appendBox(m, glm::vec3(-0.05f, -0.05f, -0.35f), glm::vec3(2.10f, 0.05f, 0.35f), &rWing);
            const glm::mat4 lFin = glm::rotate(glm::translate(lWing, glm::vec3(-2.02f, 0.0f, 0.0f)),
                                               0.25f, glm::vec3(0.0f, 0.0f, 1.0f));
            const glm::mat4 rFin = glm::rotate(glm::translate(rWing, glm::vec3(2.02f, 0.0f, 0.0f)),
                                               -0.25f, glm::vec3(0.0f, 0.0f, 1.0f));
            appendBox(m, glm::vec3(-0.05f, -0.02f, -0.32f), glm::vec3(0.05f, 0.58f, 0.28f), &lFin);
            appendBox(m, glm::vec3(-0.05f, -0.02f, -0.32f), glm::vec3(0.05f, 0.58f, 0.28f), &rFin);
            appendBox(m, glm::vec3(-0.05f, 0.14f, -1.50f), glm::vec3(0.05f, 0.85f, -0.85f));
            appendBox(m, glm::vec3(-0.85f, 0.08f, -1.45f), glm::vec3(0.85f, 0.16f, -0.95f));
            m_sharedMeshes.push_back(SharedMeshPrototype{
                .prototypeId = 100u,
                .lodTier = 0u,
                .treeCount = 0u,
                .footprintRadius = 2.8f,
                .mesh = std::move(m)
            });
        }
        // 101u: Deeply rooted layered alpine boulder / rock outcrop
        {
            MeshDesc m{};
            m.blasPolicy = BLASBuildPolicy::StaticCompacted;
            m.isOpaque = true;
            appendBox(m, glm::vec3(-1.35f, -1.80f, -1.35f), glm::vec3(1.35f, 0.55f, 1.35f));
            appendOctahedron(m, glm::vec3(0.0f, 0.35f, 0.0f), 1.65f, 1.25f);
            const glm::mat4 s1 = glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(0.55f, 0.20f, -0.35f)),
                                             0.45f, glm::vec3(0.3f, 0.9f, 0.2f));
            const glm::mat4 s2 = glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(-0.60f, 0.15f, 0.40f)),
                                             -0.52f, glm::vec3(0.5f, 0.7f, -0.3f));
            appendOctahedron(m, glm::vec3(0.0f), 1.15f, 0.95f, &s1);
            appendOctahedron(m, glm::vec3(0.0f), 1.10f, 0.85f, &s2);
            const glm::mat4 capXf = glm::rotate(glm::mat4(1.0f), 0.38f, glm::vec3(0.0f, 1.0f, 0.0f));
            appendBox(m, glm::vec3(-0.75f, 0.25f, -0.65f), glm::vec3(0.65f, 1.35f, 0.65f), &capXf);
            m_sharedMeshes.push_back(SharedMeshPrototype{
                .prototypeId = 101u,
                .lodTier = 0u,
                .treeCount = 0u,
                .footprintRadius = 2.2f,
                .mesh = std::move(m)
            });
        }
        // 102u: Grounded articulated outpost relay / wind-spire structure
        {
            MeshDesc m{};
            m.blasPolicy = BLASBuildPolicy::StaticCompacted;
            m.isOpaque = true;
            appendBox(m, glm::vec3(-1.25f, -2.00f, -1.25f), glm::vec3(1.25f, 0.70f, 1.25f));
            appendBox(m, glm::vec3(-0.85f, 0.65f, -0.85f), glm::vec3(0.85f, 1.15f, 0.85f));
            appendBox(m, glm::vec3(-0.28f, 0.60f, -0.28f), glm::vec3(0.28f, 5.40f, 0.28f));
            for (int d = 0; d < 4; ++d) {
                const float yaw = 1.5707963f * float(d) + 0.7853981f;
                glm::mat4 xf = glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0.0f, 1.0f, 0.0f));
                xf = glm::translate(xf, glm::vec3(0.0f, 1.75f, 0.55f));
                xf = glm::rotate(xf, -0.36f, glm::vec3(1.0f, 0.0f, 0.0f));
                appendBox(m, glm::vec3(-0.12f, -1.25f, -0.12f), glm::vec3(0.12f, 1.25f, 0.12f), &xf);
            }
            appendBox(m, glm::vec3(-0.55f, 5.10f, -0.22f), glm::vec3(0.55f, 5.65f, 0.22f));
            appendBox(m, glm::vec3(-0.18f, 5.30f, -0.18f), glm::vec3(1.15f, 5.85f, 0.18f));
            m_sharedMeshes.push_back(SharedMeshPrototype{
                .prototypeId = 102u,
                .lodTier = 0u,
                .treeCount = 0u,
                .footprintRadius = 2.5f,
                .mesh = std::move(m)
            });
        }
    }
}

double ProceduralWorldGenerator::sampleHeight(uint64_t seed, double wx, double wz) noexcept {
    const double phaseX = static_cast<double>(seed & 0xFFFFu) * 1e-4;
    const double phaseZ = static_cast<double>((seed >> 16u) & 0xFFFFu) * 1e-4;

    // Gentle valley bowl around (40, 40) so Sector (0,0) spawns in a traversable alpine basin
    const double dvx = wx - 40.0;
    const double dvz = wz - 40.0;
    const double spawnDist = std::sqrt(dvx * dvx + dvz * dvz);
    const double valleyBlend = smoothstepD(240.0, 1400.0, spawnDist);

    // Domain warp for organic tectonic mountain belts & glacial valleys
    const double warpX = (valueNoise2D(seed ^ 0x1047a9ull, wx * 0.00038, wz * 0.00038) - 0.5) * 860.0;
    const double warpZ = (valueNoise2D(seed ^ 0x9183e2ull, wx * 0.00038, wz * 0.00038) - 0.5) * 860.0;
    const double xw = wx + warpX;
    const double zw = wz + warpZ;

    // 6-octave domain-warped ridged multifractal mountain ranges (800 - 1,250 m alpine peaks)
    double freq = 0.00028;
    double amp = 1.0;
    double weight = 1.0;
    double ridgeSum = 0.0;
    for (int oct = 0; oct < 6; ++oct) {
        const uint64_t oSeed = seed ^ (0x517cc1b727220a95ull * static_cast<uint64_t>(oct + 1));
        const double n = valueNoise2D(oSeed, xw * freq, zw * freq) * 2.0 - 1.0;
        const double r = 1.0 - std::abs(n);
        const double r2 = r * r;
        ridgeSum += r2 * weight * amp;
        weight = std::clamp(r2 * 1.85, 0.22, 1.0);
        freq *= 2.08;
        amp *= 0.50;
    }

    // Amphitheater elevation envelope framing massive peaks North/East/West beyond the valley
    const double northBackdrop = smoothstepD(-200.0, 2400.0, wz);
    const double flankBackdrop = smoothstepD(800.0, 3200.0, std::abs(wx));
    const double rangeEnvelope = 0.68 + 0.38 * std::max(northBackdrop, flankBackdrop);
    const double alpineMountains = valleyBlend * ridgeSum * 640.0 * rangeEnvelope;

    // Foothills & mid-range spurs
    const double foothill = 36.0 * smoothstepD(160.0, 900.0, spawnDist)
                          * valueNoise2D(seed ^ 0x3b81f4ull, wx * 0.0022, wz * 0.0022);
    const double h0 = 7.5 * std::sin(wx * 0.0085 + phaseX) * std::cos(wz * 0.0085 + phaseZ);
    const double h1 = 2.4 * std::sin((wx + wz) * 0.023 - phaseX * 0.5);
    const double h2 = 0.75 * std::cos(wx * 0.055 + phaseZ) * std::sin(wz * 0.049);
    return alpineMountains + foothill + h0 + h1 + h2;
}

float ProceduralWorldGenerator::sampleForestDensity(uint64_t seed, double wx, double wz, double height) noexcept {
    const double n0 = valueNoise2D(seed ^ 0x7a12f5ull, wx * 0.0014, wz * 0.0014);
    const double n1 = valueNoise2D(seed ^ 0xc91e83ull, wx * 0.0038, wz * 0.0038);
    const double patch = 0.58 * n0 + 0.42 * n1;
    // Dense conifer cover carpeting valleys & mountain flanks up to ~520-660 m timberline
    const double treelineOffset = (n0 - 0.5) * 60.0;
    const double elevFade = 1.0 - smoothstepD(520.0 + treelineOffset, 660.0 + treelineOffset, height);
    return static_cast<float>(std::clamp((0.40 + 0.60 * patch) * elevFade, 0.0, 1.0));
}

glm::vec3 ProceduralWorldGenerator::sampleBiomeColor(uint64_t seed, double wx, double wz, double height) noexcept {
    return sampleBiomeColorWithSlope(seed, wx, wz, height, sampleTerrainSlope(seed, wx, wz, 10.0));
}

SectorPayload ProceduralWorldGenerator::generateSector(SectorCoord coord) const {
    SectorPayload out{};
    out.coord = coord;
    out.lodLevel = 0u;
    out.seed = sectorSeed(m_config.worldSeed, coord);
    out.sectorSizeMeters = m_config.sectorSizeMeters;

    const double S = m_config.sectorSizeMeters;
    const double originX = static_cast<double>(coord.x) * S;
    const double originZ = static_cast<double>(coord.z) * S;
    out.worldCenter = glm::dvec3(
        originX + 0.5 * S,
        sampleHeight(m_config.worldSeed, originX + 0.5 * S, originZ + 0.5 * S),
        originZ + 0.5 * S
    );

    uint64_t rng = out.seed;

    // Consume 8 uniform RNG draws cleanly before material / placement generation
    const float f0 = randFloat01(rng);
    const glm::vec3 wallTint(0.55f + 0.18f * randFloat01(rng), 0.56f + 0.16f * randFloat01(rng), 0.60f + 0.15f * randFloat01(rng));
    const glm::vec3 trimTint(0.18f + 0.20f * randFloat01(rng), 0.24f + 0.20f * randFloat01(rng), 0.34f + 0.22f * randFloat01(rng));
    (void)f0;
    (void)randFloat01(rng);

    SectorTextureAsset terrainTex{};
    terrainTex.lowResWidth = m_config.lowResTexSize;
    terrainTex.lowResHeight = m_config.lowResTexSize;
    terrainTex.lowResPixels = makeWorldTerrainTexture(m_config.lowResTexSize, m_config.worldSeed, originX, originZ, S);
    if (m_config.includeHighResTextureUpgrade) {
        terrainTex.highResWidth = m_config.highResTexSize;
        terrainTex.highResHeight = m_config.highResTexSize;
        terrainTex.highResPixels = makeWorldTerrainTexture(m_config.highResTexSize, m_config.worldSeed, originX, originZ, S);
    }
    out.textures.push_back(std::move(terrainTex));

    SectorTextureAsset facadeTex{};
    facadeTex.lowResWidth = m_config.lowResTexSize;
    facadeTex.lowResHeight = m_config.lowResTexSize;
    facadeTex.lowResPixels = makeFacadeTexture(m_config.lowResTexSize, wallTint, trimTint);
    if (m_config.includeHighResTextureUpgrade) {
        facadeTex.highResWidth = m_config.highResTexSize;
        facadeTex.highResHeight = m_config.highResTexSize;
        facadeTex.highResPixels = makeFacadeTexture(m_config.highResTexSize, wallTint, trimTint);
    }
    out.textures.push_back(std::move(facadeTex));

    // 2. Materials (terrain=0, building=1, foliage=2)
    {
        SectorMaterialAsset terrainMat{};
        terrainMat.material.albedo = glm::vec4(1.0f);
        terrainMat.material.roughness = 0.88f;
        terrainMat.material.metallic = 0.0f;
        terrainMat.albedoTextureIndex = 0;
        out.materials.push_back(terrainMat);

        SectorMaterialAsset buildingMat{};
        buildingMat.material.albedo = glm::vec4(1.0f);
        buildingMat.material.roughness = 0.35f;
        buildingMat.material.metallic = 0.25f;
        buildingMat.albedoTextureIndex = 1;
        out.materials.push_back(buildingMat);

        SectorMaterialAsset foliageMat{};
        const float fTint = randFloat01(rng);
        foliageMat.material.albedo = m_config.enableVirtualizedClusterDags
            ? glm::vec4(0.115f + 0.02f * fTint, 0.275f + 0.03f * fTint, 0.105f, 1.0f)
            : glm::vec4(0.10f + 0.05f * fTint, 0.25f + 0.08f * fTint, 0.11f, 1.0f);
        foliageMat.material.roughness = m_config.enableVirtualizedClusterDags ? 0.73f : 0.72f;
        foliageMat.material.metallic = 0.0f;
        foliageMat.albedoTextureIndex = -1;
        out.materials.push_back(foliageMat);

        if (m_config.dynamicSwarmPerSector > 0u) {
            SectorMaterialAsset gliderMat{};
            gliderMat.material.albedo = glm::vec4(0.28f, 0.32f, 0.38f, 1.0f);
            gliderMat.material.roughness = 0.30f;
            gliderMat.material.metallic = 0.70f;
            gliderMat.albedoTextureIndex = -1;
            out.materials.push_back(gliderMat); // material 3: aerial glider titanium

            SectorMaterialAsset rockMat{};
            rockMat.material.albedo = glm::vec4(0.34f, 0.33f, 0.31f, 1.0f);
            rockMat.material.roughness = 0.88f;
            rockMat.material.metallic = 0.0f;
            rockMat.albedoTextureIndex = -1;
            out.materials.push_back(rockMat); // material 4: alpine granite/slate outcrop

            SectorMaterialAsset outpostMat{};
            outpostMat.material.albedo = glm::vec4(0.42f, 0.39f, 0.34f, 1.0f);
            outpostMat.material.roughness = 0.45f;
            outpostMat.material.metallic = 0.45f;
            outpostMat.albedoTextureIndex = -1;
            out.materials.push_back(outpostMat); // material 5: weathered relay structure
        }
    }

    uint32_t lanternEmissiveMatIdx = 1u;
    uint32_t lanternCoolEmissiveMatIdx = 1u;
    if (m_config.localLightsPerSector > 0u && m_config.useFiniteRadiusLights) {
        SectorMaterialAsset warmLanternMat{};
        warmLanternMat.material.albedo = glm::vec4(0.18f, 0.12f, 0.06f, 1.0f);
        warmLanternMat.material.emissive = glm::vec4(7.5f, 4.2f, 1.5f, 1.0f);
        warmLanternMat.material.roughness = 0.45f;
        warmLanternMat.material.metallic = 0.0f;
        warmLanternMat.material.type = 3u; // MATERIAL_EMISSIVE
        warmLanternMat.albedoTextureIndex = -1;
        lanternEmissiveMatIdx = static_cast<uint32_t>(out.materials.size());
        out.materials.push_back(warmLanternMat);

        SectorMaterialAsset coolLanternMat{};
        coolLanternMat.material.albedo = glm::vec4(0.08f, 0.14f, 0.20f, 1.0f);
        coolLanternMat.material.emissive = glm::vec4(2.4f, 4.8f, 7.8f, 1.0f);
        coolLanternMat.material.roughness = 0.45f;
        coolLanternMat.material.metallic = 0.0f;
        coolLanternMat.material.type = 3u; // MATERIAL_EMISSIVE
        coolLanternMat.albedoTextureIndex = -1;
        lanternCoolEmissiveMatIdx = static_cast<uint32_t>(out.materials.size());
        out.materials.push_back(coolLanternMat);
    }

    const bool useCellBvh = m_config.enableVirtualizedClusterDags && m_config.enablePartitionedCellBvh;
    const bool useProxyBvh = m_config.enableVirtualizedClusterDags && m_config.enableProxyBvh;
    const BvhDomain detailDomain = useProxyBvh ? BvhDomain::DetailOnly : BvhDomain::Both;

    // 3. Stitched terrain heightfield (32x32 boundary-locked Cluster-DAG when virtualized DAGs enabled)
    if (m_config.enableVirtualizedClusterDags) {
        const uint32_t terrainSubdiv = std::max(32u, m_config.terrainSubdivisions);
        MeshDesc terrainMesh = buildSkirtedTerrainMesh(
            m_config.worldSeed, originX, originZ, S, terrainSubdiv, 0.0f);
        ClusterDagConfig terrainDagCfg = ClusterDagConfig::rtOptimal();
        terrainDagCfg.maxTrianglesPerCluster = 2048u;
        terrainDagCfg.lockOpenMeshBorders = true;

        SectorInlineDag terrainDag{};
        terrainDag.dag = ClusterDagBuilder::build(terrainMesh, terrainDagCfg);
        terrainDag.materialIndex = 0u;
        terrainDag.worldTransform = glm::dmat4(1.0);
        terrainDag.worldTransform[3] = glm::dvec4(originX, 0.0, originZ, 1.0);
        terrainDag.visibilityMask = 0xFFu;
        terrainDag.domain = BvhDomain::Both;
        out.inlineDags.push_back(std::move(terrainDag));
    } else {
        SectorMeshAsset terrainMesh{};
        terrainMesh.mesh = buildSkirtedTerrainMesh(
            m_config.worldSeed, originX, originZ, S, m_config.terrainSubdivisions, 2.5f);
        out.meshes.push_back(std::move(terrainMesh));

        glm::dmat4 terrainXf(1.0);
        terrainXf[3] = glm::dvec4(originX, 0.0, originZ, 1.0);
        out.instances.push_back({ 0u, 0u, terrainXf, 0xFFu });
    }

    std::vector<glm::dmat4> towerTransforms;
    std::vector<glm::dmat4> treeTransforms;
    towerTransforms.reserve(m_config.buildingsPerSector);
    treeTransforms.reserve(m_config.foliageClustersPerSector);
    forEachSectorPlacement(
        m_config, coord, true,
        [&](double wx, double wz, double wy, double scaleXZ, double scaleY, double yaw) {
            if (m_config.enableVirtualizedClusterDags && !isBuildableStructureSite(m_config.worldSeed, wx, wz, wy)) {
                return;
            }
            glm::dmat4 xf(1.0);
            xf = glm::translate(xf, glm::dvec3(wx, wy, wz));
            xf = glm::rotate(xf, yaw, glm::dvec3(0.0, 1.0, 0.0));
            xf = glm::scale(xf, glm::dvec3(scaleXZ, scaleY, scaleXZ));
            towerTransforms.push_back(xf);
        },
        [&](double wx, double wz, double wy, double s) {
            glm::dmat4 xf(1.0);
            xf = glm::translate(xf, glm::dvec3(wx, wy, wz));
            xf = glm::scale(xf, glm::dvec3(s));
            treeTransforms.push_back(xf);
        }
    );

    if (m_config.enableVirtualizedClusterDags) {
        // Instance shared sculpted Cluster-DAG prototypes (tower=0, conifer=1, hero monument=2)
        for (const glm::dmat4& xf : towerTransforms) {
            out.dagInstances.push_back({ 0u, 1u, xf, 0xFFu, detailDomain });
        }
        for (const glm::dmat4& xf : treeTransforms) {
            out.dagInstances.push_back({ 1u, 2u, xf, 0xFFu, detailDomain });
        }

        if (useCellBvh) {
            appendGroundedSubcellForestAssets(m_config, 0u, originX, originZ, S, 2u, detailDomain, false, out);
        } else {
            appendForestGrovesForTile(m_config, 0u, originX, originZ, S, m_sharedMeshes, out.sharedMeshInstances);
        }
    } else {
        // 4. Shared architectural tower prototype (mesh 1) instantiated across sector
        if (!towerTransforms.empty()) {
            SectorMeshAsset towerMesh{};
            appendBox(towerMesh.mesh, glm::vec3(-4.0f, -1.0f, -4.0f), glm::vec3(4.0f, 3.0f, 4.0f));
            appendBox(towerMesh.mesh, glm::vec3(-2.6f, 3.0f, -2.6f), glm::vec3(2.6f, 16.0f, 2.6f));
            appendBox(towerMesh.mesh, glm::vec3(-3.2f, 16.0f, -3.2f), glm::vec3(3.2f, 18.0f, 3.2f));
            towerMesh.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
            towerMesh.mesh.isOpaque = true;
            const uint32_t towerMeshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(towerMesh));

            for (const glm::dmat4& xf : towerTransforms) {
                out.instances.push_back({ towerMeshIdx, 1u, xf, 0xFFu });
            }
        }

        // 5. Purely geometric 3D foliage cluster prototype (zero alpha cards, opaque multi-tier faceted geometry)
        if (!treeTransforms.empty()) {
            SectorMeshAsset treeMesh{};
            appendBox(treeMesh.mesh, glm::vec3(-0.45f, -0.5f, -0.45f), glm::vec3(0.45f, 3.2f, 0.45f));
            appendOctahedron(treeMesh.mesh, glm::vec3(0.0f, 4.4f, 0.0f), 2.8f, 2.2f);
            appendOctahedron(treeMesh.mesh, glm::vec3(0.0f, 6.4f, 0.0f), 2.0f, 1.8f);
            appendOctahedron(treeMesh.mesh, glm::vec3(0.0f, 7.9f, 0.0f), 1.1f, 1.3f);
            treeMesh.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
            treeMesh.mesh.isOpaque = true;
            const uint32_t treeMeshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(treeMesh));

            for (const glm::dmat4& xf : treeTransforms) {
                out.instances.push_back({ treeMeshIdx, 2u, xf, 0xFFu });
            }
        }
    }

    // Re-sync local rng after tower & foliage placement draws so localLights stay deterministic
    for (uint32_t b = 0; b < m_config.buildingsPerSector * 5u; ++b) (void)randFloat01(rng);
    for (uint32_t f = 0; f < m_config.foliageClustersPerSector * 3u; ++f) (void)randFloat01(rng);

    const double monWx = originX + 0.5 * S;
    const double monWz = originZ + 0.5 * S;
    const double monWyGround = sampleHeight(m_config.worldSeed, monWx, monWz);
    const bool monumentPlaced = !m_config.enableVirtualizedClusterDags ||
                                isBuildableStructureSite(m_config.worldSeed, monWx, monWz, monWyGround);

    // 6. Local sector lights positioned in world coordinates
    if (m_config.localLightsPerSector > 0u && m_config.useFiniteRadiusLights) {
        SectorMeshAsset lanternPostMesh{};
        appendBox(lanternPostMesh.mesh, glm::vec3(-0.28f, -0.4f, -0.28f), glm::vec3(0.28f, 0.25f, 0.28f));
        appendBox(lanternPostMesh.mesh, glm::vec3(-0.14f, 0.25f, -0.14f), glm::vec3(0.14f, 3.05f, 0.14f));
        appendBox(lanternPostMesh.mesh, glm::vec3(-0.34f, 3.05f, -0.34f), glm::vec3(0.34f, 3.22f, 0.34f));
        lanternPostMesh.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        lanternPostMesh.mesh.isOpaque = true;
        const uint32_t postMeshIdx = static_cast<uint32_t>(out.meshes.size());
        out.meshes.push_back(std::move(lanternPostMesh));

        SectorMeshAsset lanternOrbMesh{};
        appendOctahedron(lanternOrbMesh.mesh, glm::vec3(0.0f, 0.0f, 0.0f), 0.42f, 0.42f);
        lanternOrbMesh.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        lanternOrbMesh.mesh.isOpaque = true;
        const uint32_t orbMeshIdx = static_cast<uint32_t>(out.meshes.size());
        out.meshes.push_back(std::move(lanternOrbMesh));

        out.lights.reserve(out.lights.size() + m_config.localLightsPerSector);
        uint32_t placed = 0u;

        // 6a. Tower crown beacons (warm amber-gold uplights above each architectural tower)
        for (size_t ti = 0; ti < towerTransforms.size() && placed < m_config.localLightsPerSector; ++ti, ++placed) {
            const glm::dmat4& txf = towerTransforms[ti];
            const double tx = txf[3].x;
            const double tz = txf[3].z;
            const double scaleY = std::max(0.5, static_cast<double>(glm::length(glm::dvec3(txf[1]))));
            const double crownY = txf[3].y + 18.2 * scaleY;

            out.instances.push_back({
                orbMeshIdx,
                lanternEmissiveMatIdx,
                glm::translate(glm::dmat4(1.0), glm::dvec3(tx, crownY, tz)),
                0xFFu
            });

            LightGPU lg{};
            lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
            lg.emission = glm::vec4(340.0f, 195.0f, 78.0f, 0.0f);
            lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
            lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f); // Omnidirectional point light
            lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
            lg.pad1 = glm::vec4(72.0f, 0.85f, 0.0f, 0.0f); // x = effectiveRadius, y = minSoftRadius
            out.lights.push_back({ lg, glm::dvec3(tx, crownY + 0.65, tz) });
        }

        // 6b. Central hero monument alpine beacon (cool cyan-white accent light)
        if (monumentPlaced && placed < m_config.localLightsPerSector) {
            const double wy = monWyGround + 9.2;

            out.instances.push_back({
                orbMeshIdx,
                lanternCoolEmissiveMatIdx,
                glm::translate(glm::dmat4(1.0), glm::dvec3(monWx, wy, monWz)),
                0xFFu
            });

            LightGPU lg{};
            lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
            lg.emission = glm::vec4(185.0f, 270.0f, 390.0f, 0.0f);
            lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
            lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
            lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
            lg.pad1 = glm::vec4(68.0f, 0.85f, 0.0f, 0.0f);
            out.lights.push_back({ lg, glm::dvec3(monWx, wy + 0.65, monWz) });
            placed++;
        }

        // 6c. Grounded trail / village lanterns placed on flat-to-moderate terrain slopes
        while (placed < m_config.localLightsPerSector) {
            double wx = originX + (0.08 + 0.84 * randFloat01(rng)) * S;
            double wz = originZ + (0.08 + 0.84 * randFloat01(rng)) * S;
            float slope = sampleTerrainSlope(m_config.worldSeed, wx, wz, 3.0);
            for (int attempt = 0; attempt < 4 && slope > 0.45f; ++attempt) {
                wx = originX + (0.08 + 0.84 * randFloat01(rng)) * S;
                wz = originZ + (0.08 + 0.84 * randFloat01(rng)) * S;
                slope = sampleTerrainSlope(m_config.worldSeed, wx, wz, 3.0);
            }
            const double groundY = sampleHeight(m_config.worldSeed, wx, wz);
            const glm::dmat4 postXf = glm::translate(glm::dmat4(1.0), glm::dvec3(wx, groundY, wz));
            const bool coolAccent = (randFloat01(rng) < 0.14f);

            out.instances.push_back({ postMeshIdx, 1u, postXf, 0xFFu });
            out.instances.push_back({
                orbMeshIdx,
                coolAccent ? lanternCoolEmissiveMatIdx : lanternEmissiveMatIdx,
                glm::translate(glm::dmat4(1.0), glm::dvec3(wx, groundY + 3.55, wz)),
                0xFFu
            });

            const float tint = randFloat01(rng);
            LightGPU lg{};
            lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
            if (coolAccent) {
                lg.emission = glm::vec4(95.0f, 195.0f, 285.0f, 0.0f);
            } else {
                lg.emission = glm::vec4(220.0f + 85.0f * tint, 118.0f + 62.0f * tint, 42.0f + 38.0f * tint, 0.0f);
            }
            lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
            lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
            lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
            lg.pad1 = glm::vec4(52.0f, 0.55f, 0.0f, 0.0f);
            out.lights.push_back({ lg, glm::dvec3(wx, groundY + 4.18, wz) });
            placed++;
        }
    } else {
        for (uint32_t l = 0; l < m_config.localLightsPerSector; ++l) {
            const double lx = (0.20 + 0.60 * randFloat01(rng)) * S;
            const double lz = (0.20 + 0.60 * randFloat01(rng)) * S;
            const double wx = originX + lx;
            const double wz = originZ + lz;
            const double wy = sampleHeight(m_config.worldSeed, wx, wz) + 22.0;

            LightGPU lg{};
            lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_AREA_QUAD));
            lg.emission = glm::vec4(12.0f + 8.0f * randFloat01(rng), 11.0f, 9.5f, 16.0f);
            lg.u = glm::vec4(4.0f, 0.0f, 0.0f, 0.0f);
            lg.v = glm::vec4(0.0f, 0.0f, 4.0f, 0.0f);
            lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);

            out.lights.push_back({ lg, glm::dvec3(wx, wy, wz) });
        }
    }

    // 7. Virtualized Hero Monuments (Cluster-DAG when enabled, else legacy MeshletClusterBuilder)
    if (m_config.enableVirtualizedClusterDags) {
        if (monumentPlaced) {
            const double wy = monWyGround + 6.0;
            const glm::dmat4 monXf = glm::translate(glm::dmat4(1.0), glm::dvec3(monWx, wy, monWz));
            out.dagInstances.push_back({ 2u, 1u, monXf, 0xFFu, detailDomain });
        }

        if (useProxyBvh) {
            // Exact terrainDag is shared across Both TLASes (0 extra BLAS, 0 valley chord error).
            // Emit 1 apothem-inscribed convex structure proxy BLAS per LOD 0 sector (strictly inside QEM tower & monument).
            glm::dmat4 sectorXf(1.0);
            sectorXf[3] = glm::dvec4(originX, 0.0, originZ, 1.0);

            SectorMeshAsset proxyStruct{};
            proxyStruct.lodLevel = 0u;
            proxyStruct.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
            proxyStruct.mesh.isOpaque = true;
            for (const glm::dmat4& xf : towerTransforms) {
                glm::dmat4 localXf = xf;
                localXf[3].x -= originX;
                localXf[3].z -= originZ;
                const glm::mat4 m(localXf);
                appendBox(proxyStruct.mesh, glm::vec3(-1.55f, 0.0f, -1.55f), glm::vec3(1.55f, 14.5f, 1.55f), &m);
            }
            if (monumentPlaced) {
                const glm::vec3 monRel(static_cast<float>(monWx - originX), static_cast<float>(monWyGround + 6.0), static_cast<float>(monWz - originZ));
                appendBox(proxyStruct.mesh, monRel + glm::vec3(-2.0f), monRel + glm::vec3(2.0f));
            }
            if (!proxyStruct.mesh.triangles.empty()) {
                const uint32_t psIdx = static_cast<uint32_t>(out.meshes.size());
                out.meshes.push_back(std::move(proxyStruct));
                out.instances.push_back({ psIdx, 1u, sectorXf, 0xFFu, 0u, BvhDomain::ProxyOnly });
            }
        }
    } else if (m_config.enableMeshletClusterLods) {
        const MeshDesc heroDenseMesh = makeDenseIndexedSphereMesh(12u, 16u, 5.0f);
        MeshletClusterConfig clusterCfg{};
        clusterCfg.maxVerticesPerMeshlet = 64u;
        clusterCfg.maxTrianglesPerMeshlet = 64u;
        clusterCfg.meshletsPerClusterPage = 2u;
        clusterCfg.minTrianglesForClustering = 96u;
        clusterCfg.coarseTargetRatio = 0.25f;

        const BuiltClusterLodGroup built = MeshletClusterBuilder::buildClusterLodGroup(heroDenseMesh, clusterCfg);
        if (!built.fineClusterPages.empty()) {
            const double wx = originX + 0.5 * S;
            const double wz = originZ + 0.5 * S;
            const double wy = sampleHeight(m_config.worldSeed, wx, wz) + 6.0;

            SectorClusterLodGroup grp{};
            grp.coarseMesh = built.coarseMesh;
            grp.coarseErrorMeters = built.coarseErrorMeters;
            grp.localBoundsCenter = built.boundsCenter;
            grp.localBoundsRadius = built.boundsRadius;
            grp.fineClusterPages = built.fineClusterPages;
            grp.materialIndex = 1u; // Facade textured material
            grp.worldTransform = glm::translate(glm::dmat4(1.0), glm::dvec3(wx, wy, wz));
            grp.visibilityMask = 0xFFu;
            out.clusterLodGroups.push_back(std::move(grp));
        }
    }

    if (m_config.dynamicSwarmPerSector > 0u) {
        uint64_t swarmRng = out.seed ^ 0xd1b54a32d192ed03ull;
        (void)splitmix64(swarmRng);
        out.sharedMeshInstances.reserve(out.sharedMeshInstances.size() + m_config.dynamicSwarmPerSector);
        for (uint32_t i = 0u; i < m_config.dynamicSwarmPerSector; ++i) {
            const uint32_t roleBucket = i % 20u;
            const bool isGlider = (roleBucket < 3u);     // 15% high-altitude aerial gliders
            const bool isOutpost = (roleBucket >= 16u);  // 20% grounded outpost spires (65% boulders)

            double wx = originX + (0.04 + 0.92 * randFloat01(swarmRng)) * S;
            double wz = originZ + (0.04 + 0.92 * randFloat01(swarmRng)) * S;
            const double uScale = randFloat01(swarmRng);
            const double uYaw = randFloat01(swarmRng);
            const double uAlt = randFloat01(swarmRng);
            const float uOrbit = randFloat01(swarmRng);
            const float uBob = randFloat01(swarmRng);
            const float uSpeed = randFloat01(swarmRng);
            const uint32_t seedHash = static_cast<uint32_t>(splitmix64(swarmRng) & 0xFFFFu);

            uint32_t protoId = 101u;
            uint32_t matIdx = 4u;
            double wy = 0.0;
            double scale = 1.0;
            bool gpuAnim = false;
            glm::vec3 animParams(0.0f);

            if (isGlider) {
                protoId = 100u;
                matIdx = 3u;
                double maxLocalH = sampleHeight(m_config.worldSeed, wx, wz);
                for (double dx : { -24.0, 0.0, 24.0 }) {
                    for (double dz : { -24.0, 0.0, 24.0 }) {
                        maxLocalH = std::max(maxLocalH, sampleHeight(m_config.worldSeed, wx + dx, wz + dz));
                    }
                }
                wy = maxLocalH + 55.0 + 95.0 * uAlt;
                scale = 0.90 + 0.70 * uScale;
                gpuAnim = true;
                animParams = glm::vec3(8.0f + 10.0f * uOrbit, 2.0f + 3.0f * uBob, 0.45f + 0.70f * uSpeed);
            } else {
                float slope = sampleTerrainSlope(m_config.worldSeed, wx, wz, 4.0);
                for (int attempt = 0; attempt < 3 && slope > 0.52f; ++attempt) {
                    wx = originX + (0.04 + 0.92 * randFloat01(swarmRng)) * S;
                    wz = originZ + (0.04 + 0.92 * randFloat01(swarmRng)) * S;
                    slope = sampleTerrainSlope(m_config.worldSeed, wx, wz, 4.0);
                }
                if (slope > 0.60f) {
                    continue;
                }
                const double groundH = sampleHeight(m_config.worldSeed, wx, wz);
                if (isOutpost && slope <= 0.35f) {
                    protoId = 102u;
                    matIdx = 5u;
                    scale = 0.75 + 0.55 * uScale;
                    wy = groundH - 0.35 - static_cast<double>(slope) * scale * 1.4;
                    gpuAnim = true;
                    animParams = glm::vec3(0.0f, 0.0f, 0.35f + 0.55f * uSpeed);
                } else {
                    protoId = 101u;
                    matIdx = 4u;
                    scale = 0.65 + 1.05 * uScale;
                    wy = groundH - 0.35 - static_cast<double>(slope) * scale * 1.4;
                    gpuAnim = false;
                }
            }

            const double yaw = 6.28318530718 * uYaw;
            glm::dmat4 xf(1.0);
            xf = glm::translate(xf, glm::dvec3(wx, wy, wz));
            xf = glm::rotate(xf, yaw, glm::dvec3(0.0, 1.0, 0.0));
            xf = glm::scale(xf, glm::dvec3(scale));

            out.sharedMeshInstances.push_back(SectorSharedMeshInstance{
                .prototypeId = protoId,
                .materialIndex = matIdx,
                .worldTransform = xf,
                .visibilityMask = 0xFFu,
                .instanceSeed = seedHash,
                .gpuAnimated = gpuAnim,
                .animParams = animParams,
                .cullProtectDist = 0.0f
            });
        }
    }

    return out;
}

SectorPayload ProceduralWorldGenerator::generateHorizonTile(HorizonTileCoord coord) const {
    const uint32_t lod = std::max(1u, coord.lod);
    const int32_t spanSectors = (lod < 20u) ? (1 << lod) : (1 << 20);
    const double S = m_config.sectorSizeMeters;
    const double tileSize = S * static_cast<double>(spanSectors);
    const double originX = static_cast<double>(coord.x) * tileSize;
    const double originZ = static_cast<double>(coord.z) * tileSize;

    SectorPayload out{};
    out.coord = { coord.x, coord.z };
    out.lodLevel = lod;
    out.seed = sectorSeed(m_config.worldSeed, { coord.x, coord.z }) ^ (uint64_t(lod) * 0x9e3779b97f4a7c15ull);
    out.sectorSizeMeters = tileSize;
    out.worldCenter = glm::dvec3(
        originX + 0.5 * tileSize,
        sampleHeight(m_config.worldSeed, originX + 0.5 * tileSize, originZ + 0.5 * tileSize),
        originZ + 0.5 * tileSize
    );

    // 1. World-aligned terrain texture (higher res when mountain relief active, zero borders)
    const uint32_t texRes = m_config.enableVirtualizedClusterDags
        ? std::max(48u, std::min(64u, m_config.highResTexSize))
        : std::max(16u, std::min(32u, m_config.highResTexSize));
    SectorTextureAsset terrainTex{};
    terrainTex.lowResWidth = texRes;
    terrainTex.lowResHeight = texRes;
    terrainTex.lowResPixels = makeWorldTerrainTexture(texRes, m_config.worldSeed, originX, originZ, tileSize);
    out.textures.push_back(std::move(terrainTex));

    const bool texturedHlodStructures = (m_config.enableVirtualizedClusterDags && lod <= 2u && m_sharedPrototypes.size() >= 3u);
    if (texturedHlodStructures) {
        SectorTextureAsset facadeTex{};
        facadeTex.lowResWidth = texRes;
        facadeTex.lowResHeight = texRes;
        facadeTex.lowResPixels = makeFacadeTexture(
            texRes,
            glm::vec3(0.64f, 0.64f, 0.68f),
            glm::vec3(0.28f, 0.34f, 0.45f));
        out.textures.push_back(std::move(facadeTex));
    }

    // Materials: 0 = terrain, 1 = distant HLOD structures, 2 = distant HLOD canopies
    {
        SectorMaterialAsset terrainMat{};
        terrainMat.material.albedo = glm::vec4(1.0f);
        terrainMat.material.roughness = 0.88f;
        terrainMat.material.metallic = 0.0f;
        terrainMat.albedoTextureIndex = 0;
        out.materials.push_back(terrainMat);

        SectorMaterialAsset structureHlodMat{};
        if (texturedHlodStructures) {
            structureHlodMat.material.albedo = glm::vec4(1.0f);
            structureHlodMat.material.roughness = 0.35f;
            structureHlodMat.material.metallic = 0.25f;
            structureHlodMat.albedoTextureIndex = 1;
        } else if (m_config.enableVirtualizedClusterDags) {
            structureHlodMat.material.albedo = glm::vec4(0.46f, 0.49f, 0.56f, 1.0f);
            structureHlodMat.material.roughness = 0.38f;
            structureHlodMat.material.metallic = 0.22f;
            structureHlodMat.albedoTextureIndex = -1;
        } else {
            structureHlodMat.material.albedo = glm::vec4(0.56f, 0.58f, 0.62f, 1.0f);
            structureHlodMat.material.roughness = 0.48f;
            structureHlodMat.material.metallic = 0.15f;
            structureHlodMat.albedoTextureIndex = -1;
        }
        out.materials.push_back(structureHlodMat);

        SectorMaterialAsset canopyHlodMat{};
        canopyHlodMat.material.albedo = m_config.enableVirtualizedClusterDags
            ? glm::vec4(0.125f, 0.290f, 0.105f, 1.0f)
            : glm::vec4(0.18f, 0.42f, 0.16f, 1.0f);
        canopyHlodMat.material.roughness = m_config.enableVirtualizedClusterDags ? 0.73f : 0.78f;
        canopyHlodMat.material.metallic = 0.0f;
        canopyHlodMat.albedoTextureIndex = -1;
        out.materials.push_back(canopyHlodMat);
    }

    uint32_t warmBeaconMatIdx = 1u;
    uint32_t coolBeaconMatIdx = 1u;
    const bool emitHorizonBeacons = (m_config.localLightsPerSector > 0u && m_config.useFiniteRadiusLights && lod <= 2u);
    if (emitHorizonBeacons) {
        SectorMaterialAsset warmLanternMat{};
        warmLanternMat.material.albedo = glm::vec4(0.18f, 0.12f, 0.06f, 1.0f);
        warmLanternMat.material.emissive = glm::vec4(7.5f, 4.2f, 1.5f, 1.0f);
        warmLanternMat.material.roughness = 0.45f;
        warmLanternMat.material.metallic = 0.0f;
        warmLanternMat.material.type = 3u;
        warmLanternMat.albedoTextureIndex = -1;
        warmBeaconMatIdx = static_cast<uint32_t>(out.materials.size());
        out.materials.push_back(warmLanternMat);

        SectorMaterialAsset coolLanternMat{};
        coolLanternMat.material.albedo = glm::vec4(0.08f, 0.14f, 0.20f, 1.0f);
        coolLanternMat.material.emissive = glm::vec4(2.4f, 4.8f, 7.8f, 1.0f);
        coolLanternMat.material.roughness = 0.45f;
        coolLanternMat.material.metallic = 0.0f;
        coolLanternMat.material.type = 3u;
        coolLanternMat.albedoTextureIndex = -1;
        coolBeaconMatIdx = static_cast<uint32_t>(out.materials.size());
        out.materials.push_back(coolLanternMat);
    }

    const bool useCellBvh = m_config.enableVirtualizedClusterDags && m_config.enablePartitionedCellBvh;
    const bool useProxyBvh = m_config.enableVirtualizedClusterDags && m_config.enableProxyBvh;
    const BvhDomain detailDomain = useProxyBvh ? BvhDomain::DetailOnly : BvhDomain::Both;

    // 2. Skirted terrain tile in local [0..tileSize] coordinates (dyadic power-of-2 grid: LOD 1 = 64 aligns 1:1 with LOD 0 = 32)
    const uint32_t subDiv = m_config.enableVirtualizedClusterDags
        ? ((lod == 1u) ? 64u : 32u)
        : std::max(8u, m_config.terrainSubdivisions);
    const float skirtDepth = m_config.enableVirtualizedClusterDags
        ? std::min(160.0f, std::max(18.0f, 12.0f * static_cast<float>(spanSectors)))
        : (3.0f * static_cast<float>(spanSectors));
    glm::dmat4 tileOriginXf(1.0);
    tileOriginXf[3] = glm::dvec4(originX, 0.0, originZ, 1.0);
    {
        SectorMeshAsset terrainMesh{};
        terrainMesh.lodLevel = lod;
        terrainMesh.mesh = buildSkirtedTerrainMesh(
            m_config.worldSeed, originX, originZ, tileSize, subDiv, skirtDepth);
        out.meshes.push_back(std::move(terrainMesh));

        if (!useProxyBvh) {
            out.instances.push_back({ 0u, 0u, tileOriginXf, 0xFFu, 0u, BvhDomain::Both });
        } else {
            out.instances.push_back({ 0u, 0u, tileOriginXf, 0xFFu, 0u, BvhDomain::DetailOnly });

            SectorTextureAsset proxyTex{};
            proxyTex.lowResWidth = 24u;
            proxyTex.lowResHeight = 24u;
            proxyTex.lowResPixels = makeWorldTerrainTexture(24u, m_config.worldSeed, originX, originZ, tileSize, true);
            const int32_t proxyTexIdx = static_cast<int32_t>(out.textures.size());
            out.textures.push_back(std::move(proxyTex));

            SectorMaterialAsset proxyTerrainMat{};
            proxyTerrainMat.material.albedo = glm::vec4(1.0f);
            proxyTerrainMat.material.roughness = 0.90f;
            proxyTerrainMat.material.metallic = 0.0f;
            proxyTerrainMat.albedoTextureIndex = proxyTexIdx;
            const uint32_t proxyMatIdx = static_cast<uint32_t>(out.materials.size());
            out.materials.push_back(proxyTerrainMat);

            // Reference the same meshIndex=0u terrain BLAS with canopy-darkened material in ProxyOnly across LOD 1..6
            out.instances.push_back({ 0u, proxyMatIdx, tileOriginXf, 0xFFu, 0u, BvhDomain::ProxyOnly });
        }
    }

    // 3. Exact child-aligned Baked Forest HLODs (LOD 1) + Compact Shared Groves (LOD 2..6) + HLOD structures.
    const int32_t baseSx = coord.x * spanSectors;
    const int32_t baseSz = coord.z * spanSectors;
    if (m_config.enableVirtualizedClusterDags) {
        if (useCellBvh && lod == 1u) {
            for (int32_t dz = 0; dz < spanSectors; ++dz) {
                for (int32_t dx = 0; dx < spanSectors; ++dx) {
                    appendBakedLod1ForestHlodForChildSector(
                        m_config, SectorCoord{ baseSx + dx, baseSz + dz }, 2u, detailDomain, out);
                }
            }
        } else {
            appendForestGrovesForTile(m_config, lod, originX, originZ, tileSize, m_sharedMeshes, out.sharedMeshInstances);
        }
    }
    if (lod <= 4u) {
        SectorMeshAsset towersHlod{};
        towersHlod.lodLevel = lod;
        towersHlod.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        towersHlod.mesh.isOpaque = true;

        SectorMeshAsset towersProxy{};
        towersProxy.lodLevel = lod;
        towersProxy.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        towersProxy.mesh.isOpaque = true;

        SectorMeshAsset treesHlod{};
        treesHlod.lodLevel = lod;
        treesHlod.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        treesHlod.mesh.isOpaque = true;

        SectorMeshAsset warmBeaconsHlod{};
        warmBeaconsHlod.lodLevel = lod;
        warmBeaconsHlod.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        warmBeaconsHlod.mesh.isOpaque = true;

        SectorMeshAsset coolBeaconsHlod{};
        coolBeaconsHlod.lodLevel = lod;
        coolBeaconsHlod.mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        coolBeaconsHlod.mesh.isOpaque = true;

        if (lod <= 2u) {
            // Preserve individual deterministic trees & towers cleanly across LOD 0 -> LOD 1 -> LOD 2
            const bool useDagRootHlod = texturedHlodStructures;
            const bool fullBoxTower = (lod == 1u);
            for (int32_t dz = 0; dz < spanSectors; ++dz) {
                for (int32_t dx = 0; dx < spanSectors; ++dx) {
                    const SectorCoord sc{ baseSx + dx, baseSz + dz };
                    uint32_t sectorBeacons = 0u;
                    forEachSectorPlacement(
                        m_config, sc, true,
                        [&](double wx, double wz, double wy, double scaleXZ, double scaleY, double yaw) {
                            if (m_config.enableVirtualizedClusterDags &&
                                !isBuildableStructureSite(m_config.worldSeed, wx, wz, wy)) {
                                return;
                            }
                            if (emitHorizonBeacons && sectorBeacons < m_config.localLightsPerSector) {
                                const double crownY = wy + 18.2 * scaleY;
                                appendOctahedron(
                                    warmBeaconsHlod.mesh,
                                    glm::vec3(static_cast<float>(wx - originX), static_cast<float>(crownY), static_cast<float>(wz - originZ)),
                                    0.50f, 0.50f);
                                if (m_config.emitHorizonAnalyticalLights) {
                                    LightGPU lg{};
                                    lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
                                    lg.emission = glm::vec4(340.0f, 195.0f, 78.0f, 0.0f);
                                    lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
                                    lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
                                    lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                                    lg.pad1 = glm::vec4(38.0f, 0.95f, 0.0f, 0.0f);
                                    out.lights.push_back({ lg, glm::dvec3(wx, crownY + 0.65, wz) });
                                }
                                sectorBeacons++;
                            }
                            if (useDagRootHlod) {
                                glm::dmat4 relXf(1.0);
                                relXf = glm::translate(relXf, glm::dvec3(wx - originX, wy, wz - originZ));
                                relXf = glm::rotate(relXf, yaw, glm::dvec3(0.0, 1.0, 0.0));
                                relXf = glm::scale(relXf, glm::dvec3(scaleXZ, scaleY, scaleXZ));
                                const glm::mat4 m(relXf);
                                const ClusterDag& towerDag = m_sharedPrototypes[0].dag;
                                for (uint32_t rId : towerDag.rootNodeIds) {
                                    appendTransformedMesh(towersHlod.mesh, towerDag.nodes[rId].mesh, m);
                                }
                                if (useProxyBvh) {
                                    appendBox(towersProxy.mesh, glm::vec3(-1.55f, 0.0f, -1.55f), glm::vec3(1.55f, 14.5f, 1.55f), &m);
                                }
                            } else {
                                const glm::vec3 basePos(static_cast<float>(wx - originX), static_cast<float>(wy), static_cast<float>(wz - originZ));
                                if (fullBoxTower) {
                                    glm::dmat4 relXf(1.0);
                                    relXf = glm::translate(relXf, glm::dvec3(wx - originX, wy, wz - originZ));
                                    relXf = glm::rotate(relXf, yaw, glm::dvec3(0.0, 1.0, 0.0));
                                    relXf = glm::scale(relXf, glm::dvec3(scaleXZ, scaleY, scaleXZ));
                                    const glm::mat4 m(relXf);
                                    appendBox(towersHlod.mesh, glm::vec3(-3.4f, -1.5f, -3.4f), glm::vec3(3.4f, 18.0f, 3.4f), &m);
                                } else {
                                    appendGroundedTowerPrism(towersHlod.mesh, basePos,
                                                             static_cast<float>(scaleXZ) * 3.4f,
                                                             static_cast<float>(scaleY) * 18.0f,
                                                             static_cast<float>(yaw));
                                }
                            }
                        },
                        [&](double wx, double wz, double wy, double s) {
                            if (m_config.enableVirtualizedClusterDags) {
                                (void)wx; (void)wz; (void)wy; (void)s;
                            } else {
                                const glm::vec3 basePos(static_cast<float>(wx - originX), static_cast<float>(wy), static_cast<float>(wz - originZ));
                                const float rXZ = static_cast<float>(s) * (lod == 1u ? 2.8f : 2.9f);
                                const float hY = static_cast<float>(s) * 9.2f;
                                appendGroundedTreePyramid(treesHlod.mesh, basePos, rXZ, hY);
                            }
                        }
                    );
                    if (useDagRootHlod) {
                        const double wx = (static_cast<double>(sc.x) + 0.5) * S;
                        const double wz = (static_cast<double>(sc.z) + 0.5) * S;
                        const double wyGround = sampleHeight(m_config.worldSeed, wx, wz);
                        if (isBuildableStructureSite(m_config.worldSeed, wx, wz, wyGround)) {
                            const double wy = wyGround + 6.0;
                            const glm::mat4 m = glm::translate(glm::mat4(1.0f),
                                glm::vec3(static_cast<float>(wx - originX), static_cast<float>(wy), static_cast<float>(wz - originZ)));
                            const ClusterDag& monDag = m_sharedPrototypes[2].dag;
                            for (uint32_t rId : monDag.rootNodeIds) {
                                appendTransformedMesh(towersHlod.mesh, monDag.nodes[rId].mesh, m);
                            }
                            if (useProxyBvh) {
                                const glm::vec3 monRel(static_cast<float>(wx - originX), static_cast<float>(wy), static_cast<float>(wz - originZ));
                                appendBox(towersProxy.mesh, monRel + glm::vec3(-2.0f), monRel + glm::vec3(2.0f));
                            }
                            if (emitHorizonBeacons && sectorBeacons < m_config.localLightsPerSector) {
                                appendOctahedron(
                                    coolBeaconsHlod.mesh,
                                    glm::vec3(static_cast<float>(wx - originX), static_cast<float>(wyGround + 9.2), static_cast<float>(wz - originZ)),
                                    0.50f, 0.50f);
                                if (m_config.emitHorizonAnalyticalLights) {
                                    LightGPU lg{};
                                    lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
                                    lg.emission = glm::vec4(185.0f, 270.0f, 390.0f, 0.0f);
                                    lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
                                    lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
                                    lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                                    lg.pad1 = glm::vec4(34.0f, 0.95f, 0.0f, 0.0f);
                                    out.lights.push_back({ lg, glm::dvec3(wx, wyGround + 9.85, wz) });
                                }
                            }
                        }
                    } else if (m_config.enableMeshletClusterLods) {
                        const double wx = (static_cast<double>(sc.x) + 0.5) * S;
                        const double wz = (static_cast<double>(sc.z) + 0.5) * S;
                        const double wyGround = sampleHeight(m_config.worldSeed, wx, wz);
                        if (!m_config.enableVirtualizedClusterDags ||
                            isBuildableStructureSite(m_config.worldSeed, wx, wz, wyGround)) {
                            const double wy = wyGround + 6.0;
                            appendOctahedron(towersHlod.mesh, glm::vec3(static_cast<float>(wx - originX), static_cast<float>(wy), static_cast<float>(wz - originZ)), 5.0f, 5.0f);
                            if (emitHorizonBeacons && sectorBeacons < m_config.localLightsPerSector) {
                                appendOctahedron(
                                    coolBeaconsHlod.mesh,
                                    glm::vec3(static_cast<float>(wx - originX), static_cast<float>(wyGround + 9.2), static_cast<float>(wz - originZ)),
                                    0.50f, 0.50f);
                                if (m_config.emitHorizonAnalyticalLights) {
                                    LightGPU lg{};
                                    lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
                                    lg.emission = glm::vec4(185.0f, 270.0f, 390.0f, 0.0f);
                                    lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
                                    lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
                                    lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                                    lg.pad1 = glm::vec4(34.0f, 0.95f, 0.0f, 0.0f);
                                    out.lights.push_back({ lg, glm::dvec3(wx, wyGround + 9.85, wz) });
                                }
                            }
                        }
                    }
                }
            }
        } else if (lod == 3u) {
            // Up to 2 tallest trees & tallest buildable tower + monument HLOD per sector
            struct TreePick { double wx = 0.0; double wz = 0.0; double s = 0.0; };
            struct TowerPick { bool valid = false; double wx = 0.0; double wz = 0.0; double wy = 0.0; double sXZ = 1.0; double sY = 0.0; double yaw = 0.0; };

            for (int32_t dz = 0; dz < spanSectors; ++dz) {
                for (int32_t dx = 0; dx < spanSectors; ++dx) {
                    const SectorCoord sc{ baseSx + dx, baseSz + dz };
                    TreePick bestTrees[2]{};
                    TowerPick bestTower{};
                    forEachSectorPlacement(
                        m_config, sc, m_config.enableVirtualizedClusterDags,
                        [&](double wx, double wz, double wy, double scaleXZ, double scaleY, double yaw) {
                            if (m_config.enableVirtualizedClusterDags &&
                                !isBuildableStructureSite(m_config.worldSeed, wx, wz, wy)) {
                                return;
                            }
                            if (!bestTower.valid || scaleY > bestTower.sY) {
                                bestTower = { true, wx, wz, wy, scaleXZ, scaleY, yaw };
                            }
                        },
                        [&](double wx, double wz, double /*wy*/, double s) {
                            TreePick cand{ wx, wz, s };
                            for (int slot = 0; slot < 2; ++slot) {
                                if (cand.s > bestTrees[slot].s) {
                                    std::swap(cand, bestTrees[slot]);
                                }
                            }
                        }
                    );
                    if (bestTower.valid) {
                        const double wy = m_config.enableVirtualizedClusterDags
                            ? bestTower.wy
                            : sampleHeight(m_config.worldSeed, bestTower.wx, bestTower.wz);
                        const glm::vec3 basePos(
                            static_cast<float>(bestTower.wx - originX),
                            static_cast<float>(wy),
                            static_cast<float>(bestTower.wz - originZ));
                        if (m_config.enableVirtualizedClusterDags) {
                            appendGroundedTaperedTowerHlod(
                                towersHlod.mesh, basePos,
                                static_cast<float>(bestTower.sXZ) * 3.35f,
                                static_cast<float>(bestTower.sXZ) * 2.35f,
                                static_cast<float>(bestTower.sY) * 19.2f,
                                static_cast<float>(bestTower.yaw));
                        } else {
                            appendGroundedTowerPrism(
                                towersHlod.mesh, basePos,
                                static_cast<float>(bestTower.sXZ) * 3.8f,
                                static_cast<float>(bestTower.sY) * 18.0f,
                                static_cast<float>(bestTower.yaw));
                        }
                    }
                    if (m_config.enableVirtualizedClusterDags) {
                        const double wx = (static_cast<double>(sc.x) + 0.5) * S;
                        const double wz = (static_cast<double>(sc.z) + 0.5) * S;
                        const double wyGround = sampleHeight(m_config.worldSeed, wx, wz);
                        if (isBuildableStructureSite(m_config.worldSeed, wx, wz, wyGround)) {
                            appendOctahedron(
                                towersHlod.mesh,
                                glm::vec3(static_cast<float>(wx - originX), static_cast<float>(wyGround + 6.0), static_cast<float>(wz - originZ)),
                                5.0f, 5.0f);
                        }
                    } else {
                        for (int slot = 0; slot < 2; ++slot) {
                            if (bestTrees[slot].s <= 0.0) continue;
                            const double wy = sampleHeight(m_config.worldSeed, bestTrees[slot].wx, bestTrees[slot].wz);
                            appendGroundedTreePyramid(treesHlod.mesh,
                                                      glm::vec3(static_cast<float>(bestTrees[slot].wx - originX), static_cast<float>(wy), static_cast<float>(bestTrees[slot].wz - originZ)),
                                                      static_cast<float>(bestTrees[slot].s) * 4.2f,
                                                      static_cast<float>(bestTrees[slot].s) * 9.8f);
                        }
                    }
                }
            }
        } else {
            // LOD 4 (16x16 sectors, ~2.6-5.1 km): compact vertical woodland tufts (8x8) & tapered landmark spires (6x6)
            struct TuftCell {
                uint32_t count = 0u;
                double sumX = 0.0;
                double sumZ = 0.0;
                double maxScale = 0.0;
            };
            struct LandmarkCell {
                bool valid = false;
                double wx = 0.0;
                double wz = 0.0;
                double wy = 0.0;
                double scaleXZ = 1.0;
                double scaleY = 1.0;
                double yaw = 0.0;
            };

            constexpr uint32_t kTuftGrid = 8u;
            constexpr uint32_t kLandmarkGrid = 6u;
            std::vector<TuftCell> tuftCells(size_t(kTuftGrid) * kTuftGrid);
            std::vector<LandmarkCell> landmarkCells(size_t(kLandmarkGrid) * kLandmarkGrid);

            auto cellIndexFor = [&](double lx, double lz, uint32_t grid) noexcept -> size_t {
                const uint32_t cx = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor((lx / tileSize) * grid)), 0, static_cast<int>(grid) - 1));
                const uint32_t cz = static_cast<uint32_t>(std::clamp(static_cast<int>(std::floor((lz / tileSize) * grid)), 0, static_cast<int>(grid) - 1));
                return size_t(cz) * grid + cx;
            };

            for (int32_t dz = 0; dz < spanSectors; ++dz) {
                for (int32_t dx = 0; dx < spanSectors; ++dx) {
                    const SectorCoord sc{ baseSx + dx, baseSz + dz };
                    forEachSectorPlacement(
                        m_config, sc, m_config.enableVirtualizedClusterDags,
                        [&](double wx, double wz, double wy, double scaleXZ, double scaleY, double yaw) {
                            if (m_config.enableVirtualizedClusterDags &&
                                !isBuildableStructureSite(m_config.worldSeed, wx, wz, wy)) {
                                return;
                            }
                            LandmarkCell& cur = landmarkCells[cellIndexFor(wx - originX, wz - originZ, kLandmarkGrid)];
                            if (!cur.valid || scaleY > cur.scaleY) {
                                cur = { true, wx, wz, wy, scaleXZ, scaleY, yaw };
                            }
                        },
                        [&](double wx, double wz, double /*wy*/, double s) {
                            const double lx = wx - originX;
                            const double lz = wz - originZ;
                            TuftCell& cell = tuftCells[cellIndexFor(lx, lz, kTuftGrid)];
                            cell.count++;
                            cell.sumX += lx;
                            cell.sumZ += lz;
                            cell.maxScale = std::max(cell.maxScale, s);
                        }
                    );
                }
            }

            if (!m_config.enableVirtualizedClusterDags) {
                for (const TuftCell& cell : tuftCells) {
                    if (cell.count == 0u) continue;
                    const double cx = cell.sumX / static_cast<double>(cell.count);
                    const double cz = cell.sumZ / static_cast<double>(cell.count);
                    const double cy = sampleHeight(m_config.worldSeed, originX + cx, originZ + cz);
                    const float rXZ = std::clamp(5.5f + std::sqrt(static_cast<float>(cell.count)) * 1.4f, 6.0f, 14.0f);
                    const float hY = std::clamp(static_cast<float>(cell.maxScale) * 9.5f, 9.0f, 15.0f);
                    appendGroundedTreePyramid(treesHlod.mesh, glm::vec3(static_cast<float>(cx), static_cast<float>(cy), static_cast<float>(cz)), rXZ, hY);
                }
            }

            for (const LandmarkCell& lm : landmarkCells) {
                if (!lm.valid) continue;
                const double wy = m_config.enableVirtualizedClusterDags
                    ? lm.wy
                    : sampleHeight(m_config.worldSeed, lm.wx, lm.wz);
                const glm::vec3 basePos(
                    static_cast<float>(lm.wx - originX),
                    static_cast<float>(wy),
                    static_cast<float>(lm.wz - originZ));
                if (m_config.enableVirtualizedClusterDags) {
                    appendGroundedTaperedTowerHlod(
                        towersHlod.mesh, basePos,
                        static_cast<float>(lm.scaleXZ) * 3.35f,
                        static_cast<float>(lm.scaleXZ) * 2.35f,
                        static_cast<float>(lm.scaleY) * 19.2f,
                        static_cast<float>(lm.yaw));
                } else {
                    appendGroundedTowerPrism(
                        towersHlod.mesh, basePos,
                        static_cast<float>(lm.scaleXZ) * 4.5f,
                        static_cast<float>(lm.scaleY) * 18.5f,
                        static_cast<float>(lm.yaw));
                }
            }
        }

        glm::dmat4 tileXf(1.0);
        tileXf[3] = glm::dvec4(originX, 0.0, originZ, 1.0);

        if (!towersHlod.mesh.triangles.empty()) {
            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(towersHlod));
            out.instances.push_back({ meshIdx, 1u, tileXf, 0xFFu, 0u, detailDomain });
        }
        if (useProxyBvh && lod <= 2u && !towersProxy.mesh.triangles.empty()) {
            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(towersProxy));
            out.instances.push_back({ meshIdx, 1u, tileXf, 0xFFu, 0u, BvhDomain::ProxyOnly });
        }
        if (!treesHlod.mesh.triangles.empty()) {
            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(treesHlod));
            out.instances.push_back({ meshIdx, 2u, tileXf, 0xFFu, 0u, detailDomain });
        }
        if (!warmBeaconsHlod.mesh.triangles.empty()) {
            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(warmBeaconsHlod));
            out.instances.push_back({ meshIdx, warmBeaconMatIdx, tileXf, 0xFFu, 0u, BvhDomain::DetailOnly });
        }
        if (!coolBeaconsHlod.mesh.triangles.empty()) {
            const uint32_t meshIdx = static_cast<uint32_t>(out.meshes.size());
            out.meshes.push_back(std::move(coolBeaconsHlod));
            out.instances.push_back({ meshIdx, coolBeaconMatIdx, tileXf, 0xFFu, 0u, BvhDomain::DetailOnly });
        }
    }

    return out;
}

} // namespace pathways
