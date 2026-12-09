#include "streaming/BvhStressSectorSource.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>

namespace pathways {

namespace {

uint64_t splitmix64(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31u);
}

float rand01(uint64_t& rng) noexcept {
    return static_cast<float>((splitmix64(rng) >> 40u) & 0xFFFFFFu) / static_cast<float>(1u << 24u);
}

uint64_t hashSectorSeed(uint64_t worldSeed, SectorCoord coord) noexcept {
    uint64_t s = worldSeed ^ 0xa0761d6478bd642full;
    s ^= static_cast<uint64_t>(static_cast<uint32_t>(coord.x)) * 0xe7037ed1a0b428dbull;
    s ^= (static_cast<uint64_t>(static_cast<uint32_t>(coord.z)) << 32u) * 0x8ebc6af09c88c6e3ull;
    (void)splitmix64(s);
    return s;
}

double stressTerrainHeight(uint64_t seed, double wx, double wz) noexcept {
    const double phase = static_cast<double>(seed & 0xFFFFu) * 0.001;
    const double h1 = std::sin(wx * 0.011 + phase) * std::cos(wz * 0.013 - phase) * 4.5;
    const double h2 = std::sin((wx + wz) * 0.027) * 1.5;
    return h1 + h2;
}

void addTri(MeshDesc& mesh,
            const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2,
            const glm::vec3& n0, const glm::vec3& n1, const glm::vec3& n2)
{
    const uint32_t base = static_cast<uint32_t>(mesh.positions.size());
    mesh.positions.push_back(glm::vec4(p0, 1.0f));
    mesh.positions.push_back(glm::vec4(p1, 1.0f));
    mesh.positions.push_back(glm::vec4(p2, 1.0f));
    mesh.indices.push_back(base + 0u);
    mesh.indices.push_back(base + 1u);
    mesh.indices.push_back(base + 2u);

    TriangleGPU tri{};
    tri.v0.position = glm::vec4(p0, 0.0f);
    tri.v1.position = glm::vec4(p1, 1.0f);
    tri.v2.position = glm::vec4(p2, 0.0f);
    tri.v0.normal = glm::vec4(glm::normalize(n0), 0.0f);
    tri.v1.normal = glm::vec4(glm::normalize(n1), 0.0f);
    tri.v2.normal = glm::vec4(glm::normalize(n2), 1.0f);
    tri.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    tri.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    tri.materialId = 0u;
    mesh.triangles.push_back(tri);
}

void addFlatQuad(MeshDesc& mesh,
                 const glm::vec3& a, const glm::vec3& b, const glm::vec3& c, const glm::vec3& d)
{
    const glm::vec3 cr = glm::cross(b - a, c - a);
    const float len = glm::length(cr);
    const glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);
    addTri(mesh, a, b, c, n, n, n);
    addTri(mesh, a, c, d, n, n, n);
}

void addSolidBox(MeshDesc& mesh, const glm::vec3& minP, const glm::vec3& maxP, const glm::mat4* xform = nullptr) {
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
        tp[i] = xform ? glm::vec3((*xform) * glm::vec4(p[i], 1.0f)) : p[i];
    }
    addFlatQuad(mesh, tp[4], tp[5], tp[6], tp[7]); // +Z
    addFlatQuad(mesh, tp[1], tp[0], tp[3], tp[2]); // -Z
    addFlatQuad(mesh, tp[5], tp[1], tp[2], tp[6]); // +X
    addFlatQuad(mesh, tp[0], tp[4], tp[7], tp[3]); // -X
    addFlatQuad(mesh, tp[7], tp[6], tp[2], tp[3]); // +Y
    addFlatQuad(mesh, tp[0], tp[1], tp[5], tp[4]); // -Y
}

void addPrismBeam(MeshDesc& mesh, const glm::vec3& a, const glm::vec3& b, float radius, uint32_t sides = 3u) {
    glm::vec3 dir = b - a;
    const float len = glm::length(dir);
    if (len < 1e-4f) {
        return;
    }
    dir /= len;
    const glm::vec3 up = (std::abs(dir.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 t = glm::normalize(glm::cross(up, dir));
    const glm::vec3 bit = glm::cross(dir, t);

    constexpr float kTwoPi = 6.28318530718f;
    for (uint32_t i = 0; i < sides; ++i) {
        const float th0 = kTwoPi * static_cast<float>(i) / static_cast<float>(sides);
        const float th1 = kTwoPi * static_cast<float>(i + 1u) / static_cast<float>(sides);
        const glm::vec3 off0 = (t * std::cos(th0) + bit * std::sin(th0)) * radius;
        const glm::vec3 off1 = (t * std::cos(th1) + bit * std::sin(th1)) * radius;
        addFlatQuad(mesh, a + off0, a + off1, b + off1, b + off0);
    }
}

void addGeodesicSphere(MeshDesc& mesh, const glm::vec3& center, float radius, uint32_t rings = 5u, uint32_t segs = 10u) {
    constexpr float kPi = 3.14159265359f;
    constexpr float kTwoPi = 6.28318530718f;
    for (uint32_t r = 0; r < rings; ++r) {
        const float phi0 = kPi * static_cast<float>(r) / static_cast<float>(rings);
        const float phi1 = kPi * static_cast<float>(r + 1u) / static_cast<float>(rings);
        for (uint32_t s = 0; s < segs; ++s) {
            const float th0 = kTwoPi * static_cast<float>(s) / static_cast<float>(segs);
            const float th1 = kTwoPi * static_cast<float>(s + 1u) / static_cast<float>(segs);
            auto pt = [&](float phi, float th) {
                return glm::vec3(
                    std::sin(phi) * std::cos(th),
                    std::cos(phi),
                    std::sin(phi) * std::sin(th)
                );
            };
            const glm::vec3 n00 = pt(phi0, th0);
            const glm::vec3 n10 = pt(phi0, th1);
            const glm::vec3 n11 = pt(phi1, th1);
            const glm::vec3 n01 = pt(phi1, th0);
            if (r > 0u) {
                addTri(mesh, center + n00 * radius, center + n10 * radius, center + n11 * radius, n00, n10, n11);
            }
            if (r + 1u < rings) {
                addTri(mesh, center + n00 * radius, center + n11 * radius, center + n01 * radius, n00, n11, n01);
            }
        }
    }
}

MeshDesc buildChurnPrototype(uint32_t variant) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    const uint32_t kind = variant % 4u;
    const float w = 0.6f + 0.15f * static_cast<float>(variant % 4u);
    const float h = 2.0f + 0.9f * static_cast<float>(variant / 4u);

    if (kind == 0u) {
        // Stepped brutalist tower (4 stacked boxes = 48 tris)
        for (int tier = 0; tier < 4; ++tier) {
            const float s = w * (1.0f - 0.16f * static_cast<float>(tier));
            const float y0 = h * (0.25f * static_cast<float>(tier));
            const float y1 = h * (0.25f * static_cast<float>(tier + 1));
            addSolidBox(mesh, { -s, y0, -s }, { s, y1, s });
        }
    } else if (kind == 1u) {
        // Faceted monolith + cross fin (3 boxes = 36 tris)
        addSolidBox(mesh, { -w * 0.6f, 0.0f, -w * 0.6f }, { w * 0.6f, h, w * 0.6f });
        addSolidBox(mesh, { -w * 1.2f, h * 0.35f, -w * 0.25f }, { w * 1.2f, h * 0.55f, w * 0.25f });
        addSolidBox(mesh, { -w * 0.25f, h * 0.65f, -w * 1.1f }, { w * 0.25f, h * 0.85f, w * 1.1f });
    } else if (kind == 2u) {
        // Geodesic boulder cluster (80 tris)
        addGeodesicSphere(mesh, { 0.0f, w * 1.1f, 0.0f }, w * 1.25f, 5u, 8u);
        addSolidBox(mesh, { -w * 0.8f, 0.0f, -w * 0.8f }, { w * 0.8f, w * 0.5f, w * 0.8f });
    } else {
        // Cantilevered twin-pillar arch (5 boxes = 60 tris)
        addSolidBox(mesh, { -w, 0.0f, -w * 0.4f }, { -w * 0.45f, h, w * 0.4f });
        addSolidBox(mesh, { w * 0.45f, 0.0f, -w * 0.4f }, { w, h, w * 0.4f });
        addSolidBox(mesh, { -w * 1.1f, h * 0.82f, -w * 0.45f }, { w * 1.1f, h, w * 0.45f });
    }
    return mesh;
}

MeshDesc buildTerrainSlab(uint64_t seed, double centerX, double centerZ, double sectorSize, uint32_t subdivs) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;

    const uint32_t stride = subdivs + 1u;
    const double halfS = sectorSize * 0.5;
    std::vector<glm::vec3> pts(size_t(stride) * stride);
    std::vector<glm::vec3> norms(size_t(stride) * stride, glm::vec3(0.0f, 1.0f, 0.0f));

    for (uint32_t z = 0; z <= subdivs; ++z) {
        const double lz = -halfS + sectorSize * (static_cast<double>(z) / static_cast<double>(subdivs));
        for (uint32_t x = 0; x <= subdivs; ++x) {
            const double lx = -halfS + sectorSize * (static_cast<double>(x) / static_cast<double>(subdivs));
            const double ly = stressTerrainHeight(seed, centerX + lx, centerZ + lz);
            pts[size_t(z) * stride + x] = glm::vec3(static_cast<float>(lx), static_cast<float>(ly), static_cast<float>(lz));
        }
    }
    for (uint32_t z = 0; z < subdivs; ++z) {
        for (uint32_t x = 0; x < subdivs; ++x) {
            const glm::vec3& p00 = pts[size_t(z) * stride + x];
            const glm::vec3& p10 = pts[size_t(z) * stride + x + 1u];
            const glm::vec3& p01 = pts[size_t(z + 1u) * stride + x];
            const glm::vec3& p11 = pts[size_t(z + 1u) * stride + x + 1u];
            addFlatQuad(mesh, p00, p01, p11, p10);
        }
    }
    return mesh;
}

} // namespace

BvhStressSectorSource::BvhStressSectorSource(const BvhStressConfig& config)
    : m_config(config)
{
    if (m_config.mode == BvhStressMode::StreamingChurn100k) {
        m_sharedMeshes.reserve(16u);
        for (uint32_t i = 0; i < 16u; ++i) {
            SharedMeshPrototype proto{};
            proto.prototypeId = i;
            proto.lodTier = 0u;
            proto.treeCount = 1u;
            proto.footprintRadius = 2.0f;
            proto.mesh = buildChurnPrototype(i);
            m_sharedMeshes.push_back(std::move(proto));
        }
    }
}

SectorPayload BvhStressSectorSource::generateSector(SectorCoord coord) const {
    SectorPayload payload{};
    payload.coord = coord;
    payload.lodLevel = 0u;
    payload.seed = hashSectorSeed(m_config.worldSeed, coord);
    payload.sectorSizeMeters = m_config.sectorSizeMeters;
    payload.worldCenter = glm::dvec3(
        static_cast<double>(coord.x) * m_config.sectorSizeMeters,
        0.0,
        static_cast<double>(coord.z) * m_config.sectorSizeMeters
    );

    uint64_t rng = payload.seed;

    // 2 purely opaque materials (matte stone + brushed architectural alloy)
    {
        SectorMaterialAsset stone{};
        stone.material.albedo = glm::vec4(0.56f, 0.54f, 0.50f, 1.0f);
        stone.material.metallic = 0.0f;
        stone.material.roughness = 0.82f;
        stone.material.alphaMode = ALPHA_MODE_OPAQUE;
        stone.material.type = MATERIAL_DIFFUSE;
        payload.materials.push_back(stone);

        SectorMaterialAsset alloy{};
        alloy.material.albedo = glm::vec4(0.72f, 0.75f, 0.79f, 1.0f);
        alloy.material.metallic = 0.65f;
        alloy.material.roughness = 0.38f;
        alloy.material.alphaMode = ALPHA_MODE_OPAQUE;
        alloy.material.type = MATERIAL_DIFFUSE;
        payload.materials.push_back(alloy);
    }

    // Ground slab (unique BLAS per sector)
    {
        SectorMeshAsset terrain{};
        terrain.mesh = buildTerrainSlab(m_config.worldSeed, payload.worldCenter.x, payload.worldCenter.z,
                                        m_config.sectorSizeMeters, 10u);
        payload.meshes.push_back(std::move(terrain));

        SectorInstanceAsset terrainInst{};
        terrainInst.meshIndex = 0u;
        terrainInst.materialIndex = 0u;
        terrainInst.worldTransform = glm::translate(glm::dmat4(1.0), payload.worldCenter);
        terrainInst.domain = BvhDomain::Both;
        payload.instances.push_back(terrainInst);
    }

    if (m_config.mode == BvhStressMode::StreamingChurn100k) {
        // 4 unique per-sector architectural landmarks to keep async BLAS build+compaction active on churn
        const float halfS = static_cast<float>(m_config.sectorSizeMeters * 0.42);
        for (uint32_t l = 0; l < 4u; ++l) {
            MeshDesc landmark{};
            landmark.blasPolicy = BLASBuildPolicy::StaticCompacted;
            landmark.isOpaque = true;
            const float bh = 10.0f + 16.0f * rand01(rng);
            const float bw = 2.5f + 2.0f * rand01(rng);
            addSolidBox(landmark, { -bw, 0.0f, -bw }, { bw, bh, bw });
            addSolidBox(landmark, { -bw * 1.4f, bh * 0.55f, -bw * 0.5f }, { bw * 1.4f, bh * 0.72f, bw * 0.5f });
            addGeodesicSphere(landmark, { 0.0f, bh + bw * 0.65f, 0.0f }, bw * 0.8f, 4u, 8u);

            SectorMeshAsset sm{};
            sm.mesh = std::move(landmark);
            const uint32_t meshIdx = static_cast<uint32_t>(payload.meshes.size());
            payload.meshes.push_back(std::move(sm));

            const double lx = static_cast<double>((rand01(rng) * 2.0f - 1.0f) * halfS);
            const double lz = static_cast<double>((rand01(rng) * 2.0f - 1.0f) * halfS);
            const double wx = payload.worldCenter.x + lx;
            const double wz = payload.worldCenter.z + lz;
            const double wy = stressTerrainHeight(m_config.worldSeed, wx, wz);

            SectorInstanceAsset inst{};
            inst.meshIndex = meshIdx;
            inst.materialIndex = 1u;
            inst.worldTransform = glm::translate(glm::dmat4(1.0), glm::dvec3(wx, wy, wz));
            inst.domain = BvhDomain::Both;
            payload.instances.push_back(inst);
        }

        // Dense grid of shared-prototype instances (default 4,000/sector -> 100,000 across 5x5 sectors)
        const uint32_t count = m_config.instancesPerSector;
        const uint32_t cols = std::max(1u, static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(count)))));
        const double step = (m_config.sectorSizeMeters - 4.0) / static_cast<double>(cols);
        const double originOff = -(m_config.sectorSizeMeters - 4.0) * 0.5;

        payload.sharedMeshInstances.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t gx = i % cols;
            const uint32_t gz = i / cols;
            const double jx = (static_cast<double>(rand01(rng)) - 0.5) * step * 0.65;
            const double jz = (static_cast<double>(rand01(rng)) - 0.5) * step * 0.65;
            const double wx = payload.worldCenter.x + originOff + static_cast<double>(gx) * step + jx;
            const double wz = payload.worldCenter.z + originOff + static_cast<double>(gz) * step + jz;
            const double wy = stressTerrainHeight(m_config.worldSeed, wx, wz);
            const double yaw = static_cast<double>(rand01(rng)) * 6.28318530718;
            const double scale = 0.75 + 0.55 * static_cast<double>(rand01(rng));

            glm::dmat4 xform = glm::translate(glm::dmat4(1.0), glm::dvec3(wx, wy, wz));
            xform = glm::rotate(xform, yaw, glm::dvec3(0.0, 1.0, 0.0));
            xform = glm::scale(xform, glm::dvec3(scale));

            SectorSharedMeshInstance smi{};
            smi.prototypeId = static_cast<uint32_t>(splitmix64(rng) % m_sharedMeshes.size());
            smi.materialIndex = (i & 3u) == 0u ? 1u : 0u;
            smi.worldTransform = xform;
            smi.visibilityMask = 0xFFu;
            smi.instanceSeed = static_cast<uint32_t>(i);
            payload.sharedMeshInstances.push_back(smi);
        }
    } else {
        // SahTorture: adversarial SAH geometry
        const float halfS = static_cast<float>(m_config.sectorSizeMeters * 0.46);

        // 1) Long diagonal 3D suspension cables & cross-braces spanning 110-150m diagonally
        {
            MeshDesc cables{};
            cables.blasPolicy = BLASBuildPolicy::StaticCompacted;
            cables.isOpaque = true;
            for (uint32_t c = 0; c < 24u; ++c) {
                const float yA = 3.0f + 52.0f * rand01(rng);
                const float yB = 3.0f + 52.0f * rand01(rng);
                const bool flip = (c & 1u) != 0u;
                const float off = -halfS + (2.0f * halfS) * (static_cast<float>(c) / 23.0f);
                const glm::vec3 pA = flip ? glm::vec3(-halfS, yA, off * 0.75f) : glm::vec3(off * 0.75f, yA, -halfS);
                const glm::vec3 pB = flip ? glm::vec3(halfS, yB, -off * 0.75f) : glm::vec3(-off * 0.75f, yB, halfS);
                addPrismBeam(cables, pA, pB, 0.11f, 3u);
            }
            SectorMeshAsset sm{};
            sm.mesh = std::move(cables);
            const uint32_t meshIdx = static_cast<uint32_t>(payload.meshes.size());
            payload.meshes.push_back(std::move(sm));

            SectorInstanceAsset inst{};
            inst.meshIndex = meshIdx;
            inst.materialIndex = 1u;
            inst.worldTransform = glm::translate(glm::dmat4(1.0), payload.worldCenter);
            inst.domain = BvhDomain::Both;
            payload.instances.push_back(inst);
        }

        // 2) Teapot-in-stadium hollow cages enclosing dense clusters of small geodesic spheres
        for (uint32_t f = 0; f < 4u; ++f) {
            const float cx = (f & 1u ? 1.0f : -1.0f) * halfS * 0.48f;
            const float cz = (f & 2u ? 1.0f : -1.0f) * halfS * 0.48f;
            const glm::vec3 frameCenter(cx, 22.0f, cz);

            MeshDesc cage{};
            cage.blasPolicy = BLASBuildPolicy::StaticCompacted;
            cage.isOpaque = true;
            const float r = 24.0f;
            const glm::vec3 corners[8] = {
                frameCenter + glm::vec3(-r, -16.0f, -r),
                frameCenter + glm::vec3( r, -16.0f, -r),
                frameCenter + glm::vec3( r,  16.0f, -r),
                frameCenter + glm::vec3(-r,  16.0f, -r),
                frameCenter + glm::vec3(-r, -16.0f,  r),
                frameCenter + glm::vec3( r, -16.0f,  r),
                frameCenter + glm::vec3( r,  16.0f,  r),
                frameCenter + glm::vec3(-r,  16.0f,  r)
            };
            constexpr int edges[12][2] = {
                {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},{6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
            };
            for (const auto& e : edges) {
                addPrismBeam(cage, corners[e[0]], corners[e[1]], 0.35f, 4u);
            }
            // Diagonal cage braces + 32 tiny dense inner props
            addPrismBeam(cage, corners[0], corners[6], 0.25f, 4u);
            addPrismBeam(cage, corners[1], corners[7], 0.25f, 4u);
            for (uint32_t p = 0; p < 32u; ++p) {
                const glm::vec3 off(
                    (rand01(rng) - 0.5f) * 8.0f,
                    (rand01(rng) - 0.5f) * 6.0f,
                    (rand01(rng) - 0.5f) * 8.0f
                );
                addGeodesicSphere(cage, frameCenter + off, 0.45f, 4u, 8u);
            }

            SectorMeshAsset sm{};
            sm.mesh = std::move(cage);
            const uint32_t meshIdx = static_cast<uint32_t>(payload.meshes.size());
            payload.meshes.push_back(std::move(sm));

            SectorInstanceAsset inst{};
            inst.meshIndex = meshIdx;
            inst.materialIndex = 0u;
            inst.worldTransform = glm::translate(glm::dmat4(1.0), payload.worldCenter);
            inst.domain = BvhDomain::Both;
            payload.instances.push_back(inst);
        }

        // 3) Oblique overlapping rotated slabs & struts (35-55 deg rotations maximizing AABB overlap)
        {
            MeshDesc oblique{};
            oblique.blasPolicy = BLASBuildPolicy::StaticCompacted;
            oblique.isOpaque = true;
            for (uint32_t s = 0; s < 24u; ++s) {
                const glm::vec3 pos(
                    (rand01(rng) - 0.5f) * halfS * 1.4f,
                    10.0f + rand01(rng) * 32.0f,
                    (rand01(rng) - 0.5f) * halfS * 1.4f
                );
                glm::mat4 m = glm::translate(glm::mat4(1.0f), pos);
                m = glm::rotate(m, 0.7854f + 0.4f * (rand01(rng) - 0.5f), glm::normalize(glm::vec3(1.0f, 0.7f, 0.6f)));
                addSolidBox(oblique, { -18.0f, -0.25f, -1.2f }, { 18.0f, 0.25f, 1.2f }, &m);
            }
            SectorMeshAsset sm{};
            sm.mesh = std::move(oblique);
            const uint32_t meshIdx = static_cast<uint32_t>(payload.meshes.size());
            payload.meshes.push_back(std::move(sm));

            SectorInstanceAsset inst{};
            inst.meshIndex = meshIdx;
            inst.materialIndex = 1u;
            inst.worldTransform = glm::translate(glm::dmat4(1.0), payload.worldCenter);
            inst.domain = BvhDomain::Both;
            payload.instances.push_back(inst);
        }
    }

    return payload;
}

} // namespace pathways
