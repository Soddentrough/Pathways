#include "streaming/WorldStreamer.hpp"

#include <algorithm>
#include <cmath>
#include <unordered_set>

namespace pathways {

namespace {

int32_t chebyshevDistance(SectorCoord a, SectorCoord b) noexcept {
    return std::max(std::abs(a.x - b.x), std::abs(a.z - b.z));
}

int32_t distanceSquared(SectorCoord a, SectorCoord b) noexcept {
    const int32_t dx = a.x - b.x;
    const int32_t dz = a.z - b.z;
    return dx * dx + dz * dz;
}

int32_t floorDivPow2(int32_t v, uint32_t shift) noexcept {
    const int32_t scale = 1 << shift;
    const int32_t rem = v % scale;
    int32_t q = v / scale;
    if (rem != 0 && ((rem < 0) != (scale < 0))) {
        --q;
    }
    return q;
}

SectorCoord floorDivPow2Coord(SectorCoord c, uint32_t shift) noexcept {
    return { floorDivPow2(c.x, shift), floorDivPow2(c.z, shift) };
}

uint32_t hashHorizonCoord(HorizonTileCoord tc) noexcept {
    uint64_t h = (static_cast<uint64_t>(static_cast<uint32_t>(tc.x)) << 32u) |
                  static_cast<uint64_t>(static_cast<uint32_t>(tc.z));
    h ^= static_cast<uint64_t>(tc.lod) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 30u;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27u;
    return static_cast<uint32_t>(h ^ (h >> 31u));
}

void computeComplementary6BitMasks(float progress, uint64_t frameIndex, uint32_t seedHash,
                                   uint32_t& outMaskIn, uint32_t& outMaskOut) noexcept {
    // 6 stochastic ray buckets live in TLAS bits 2..7 (bits 0..1 remain RAY_MASK_OPAQUE / NON_OPAQUE).
    // Clamp active fade coverage strictly to 1..5 bits so BOTH representations stay non-zero
    // throughout the transition, keeping updates on the fast GPU TLAS refit path.
    const float golden = static_cast<float>(frameIndex) * 0.61803398875f +
                         static_cast<float>(seedHash & 0xFFFFu) * (1.0f / 65536.0f);
    const float dither = golden - std::floor(golden);
    const int s = std::clamp(static_cast<int>(std::floor(progress * 6.0f + dither)), 1, 5);
    const uint32_t inBits = (1u << static_cast<uint32_t>(s)) - 1u;
    outMaskIn = inBits << 2u;
    outMaskOut = (0x3Fu ^ inBits) << 2u;
}

} // namespace

WorldStreamer::WorldStreamer(DynamicSceneRegistry& registry,
                             const IWorldSectorSource& source,
                             const WorldStreamerConfig& config)
    : m_registry(registry),
      m_source(source),
      m_config(config)
{
    m_config.loadRadiusSectors = std::max(0, m_config.loadRadiusSectors);
    m_config.unloadRadiusSectors = std::max(m_config.loadRadiusSectors, m_config.unloadRadiusSectors);
    m_config.highResTexRadiusSectors = std::clamp(m_config.highResTexRadiusSectors, 0, m_config.loadRadiusSectors);
    m_config.horizonCascadeCount = std::min<uint32_t>(m_config.horizonCascadeCount, 8u);
    m_config.horizonRingRadiusTiles = std::clamp(m_config.horizonRingRadiusTiles, 1, 6);
    m_config.workerThreadCount = std::max(1u, m_config.workerThreadCount);
    m_config.maxCompletedSectorsIngestedPerFrame = std::max(1u, m_config.maxCompletedSectorsIngestedPerFrame);

    auto measurePositionsAabb = [](const std::vector<glm::vec4>& positions,
                                   glm::vec3& outMin, glm::vec3& outMax) noexcept -> bool {
        if (positions.empty()) {
            outMin = glm::vec3(0.0f);
            outMax = glm::vec3(0.0f);
            return false;
        }
        glm::vec3 bMin(positions[0]);
        glm::vec3 bMax(positions[0]);
        for (size_t i = 1; i < positions.size(); ++i) {
            const glm::vec3 p(positions[i]);
            bMin = glm::min(bMin, p);
            bMax = glm::max(bMax, p);
        }
        outMin = bMin;
        outMax = bMax;
        return true;
    };

    uint32_t sharedBlasCount = 0u;
    for (const SharedDagPrototype& proto : m_source.sharedDagPrototypes()) {
        SharedPrototypeRuntime rt{};
        rt.dag = &proto.dag;
        rt.nodeMeshes.reserve(proto.dag.nodes.size());
        bool hasBounds = false;
        glm::vec3 pMin(0.0f), pMax(0.0f);
        for (const ClusterDagNode& node : proto.dag.nodes) {
            rt.maxSelfError = std::max(rt.maxSelfError, node.selfError);
            glm::vec3 nMin(0.0f), nMax(0.0f);
            if (measurePositionsAabb(node.mesh.positions, nMin, nMax)) {
                if (!hasBounds) {
                    pMin = nMin;
                    pMax = nMax;
                    hasBounds = true;
                } else {
                    pMin = glm::min(pMin, nMin);
                    pMax = glm::max(pMax, nMax);
                }
            }
            MeshHandle mh = m_registry.requestMeshAsync(MeshDesc(node.mesh), 5000u, /*evictable=*/false);
            rt.nodeMeshes.push_back(mh);
            sharedBlasCount++;
        }
        if (hasBounds) {
            rt.localMin = pMin;
            rt.localMax = pMax;
            rt.verticalSpan = std::max(0.0f, pMax.y - pMin.y);
            // Horizontal silhouette cross-section radius governs screen-projected width of upright occluders
            const float horizSpan = std::max(pMax.x - pMin.x, pMax.z - pMin.z);
            rt.featureRadius = 0.5f * std::max(horizSpan, 0.25f * rt.verticalSpan);
        }
        m_sharedPrototypes.emplace(proto.prototypeId, std::move(rt));
    }
    m_stats.sharedPrototypeBlasCount = sharedBlasCount;

    uint32_t sharedGroveCount = 0u;
    for (const SharedMeshPrototype& smp : m_source.sharedMeshPrototypes()) {
        SharedMeshRuntime rt{};
        if (measurePositionsAabb(smp.mesh.positions, rt.localMin, rt.localMax)) {
            rt.verticalSpan = std::max(0.0f, rt.localMax.y - rt.localMin.y);
            const float horizSpan = std::max(rt.localMax.x - rt.localMin.x, rt.localMax.z - rt.localMin.z);
            rt.featureRadius = 0.5f * std::max(horizSpan, 0.25f * rt.verticalSpan);
        }
        rt.mesh = m_registry.requestMeshAsync(MeshDesc(smp.mesh), 5000u, /*evictable=*/false);
        rt.lodTier = smp.lodTier;
        rt.treeCount = smp.treeCount;
        rt.footprintRadius = smp.footprintRadius;
        m_sharedMeshes.emplace(smp.prototypeId, std::move(rt));
        sharedGroveCount++;
    }
    m_stats.sharedGroveBlasCount = sharedGroveCount;

    m_workers.reserve(m_config.workerThreadCount);
    for (uint32_t i = 0u; i < m_config.workerThreadCount; ++i) {
        m_workers.emplace_back(&WorldStreamer::workerLoop, this);
    }
}

WorldStreamer::~WorldStreamer() {
    shutdown(m_lastFrameIndex + 2u);
}

SectorCoord WorldStreamer::worldPosToSectorCoord(const glm::dvec3& worldPos) const noexcept {
    const double S = std::max(1.0, m_source.sectorSizeMeters());
    return {
        static_cast<int32_t>(std::floor(worldPos.x / S)),
        static_cast<int32_t>(std::floor(worldPos.z / S))
    };
}

uint64_t WorldStreamer::countTreesInFrustum(
    const glm::dvec3& camWorldPos,
    const glm::vec3& camForward,
    const glm::vec3& camRight,
    const glm::vec3& camUp,
    float fovYDeg,
    float aspect) const noexcept
{
    const glm::dvec3 fwd = glm::normalize(glm::dvec3(camForward));
    const glm::dvec3 right = glm::normalize(glm::dvec3(camRight));
    const glm::dvec3 up = glm::normalize(glm::dvec3(camUp));

    const double halfFovYRad = glm::radians(std::clamp(static_cast<double>(fovYDeg), 5.0, 170.0)) * 0.5;
    const double tanY = std::tan(halfFovYRad);
    const double tanX = tanY * static_cast<double>(std::max(0.1f, aspect));
    const double invCosY = std::sqrt(1.0 + tanY * tanY);
    const double invCosX = std::sqrt(1.0 + tanX * tanX);

    auto sphereInFrustum = [&](const glm::dvec3& center, double radius) noexcept -> bool {
        const glm::dvec3 delta = center - camWorldPos;
        const double z = glm::dot(delta, fwd);
        if (z < -radius) return false;
        const double x = glm::dot(delta, right);
        if (std::abs(x) - z * tanX > radius * invCosX) return false;
        const double y = glm::dot(delta, up);
        if (std::abs(y) - z * tanY > radius * invCosY) return false;
        return true;
    };

    uint64_t total = 0u;
    auto accumulateEntry = [&](const SectorEntry& entry) noexcept {
        if (!entry.visible || entry.visibilityMask == 0u || entry.stage != SectorStage::Resident) {
            return;
        }
        for (const glm::dvec3& p : entry.heroTreePositions) {
            if (sphereInFrustum(p, 8.0)) {
                total += 1u;
            }
        }
        for (const SharedMeshInstRuntime& sm : entry.sharedMeshInstances) {
            if (sphereInFrustum(sm.worldCenter, static_cast<double>(sm.boundsRadius))) {
                total += static_cast<uint64_t>(sm.treeCount);
            }
        }
        for (const MergedTreeSubclusterBounds& tc : entry.mergedTreeClusters) {
            if (sphereInFrustum(tc.worldCenter, static_cast<double>(tc.boundsRadius))) {
                total += static_cast<uint64_t>(tc.treeCount);
            }
        }
    };

    for (const auto& [coord, entry] : m_sectors) {
        (void)coord;
        accumulateEntry(entry);
    }
    for (const auto& [tc, entry] : m_horizonTiles) {
        (void)tc;
        accumulateEntry(entry);
    }
    return total;
}

void WorldStreamer::workerLoop() {
    for (;;) {
        PendingJob job{};
        {
            std::unique_lock<std::mutex> lock(m_queueMutex);
            m_queueCv.wait(lock, [&]() { return m_stopWorkers || !m_pendingJobs.empty(); });
            if (m_stopWorkers && m_pendingJobs.empty()) {
                return;
            }
            job = m_pendingJobs.front();
            m_pendingJobs.pop_front();
        }

        SectorPayload payload = (job.lod == 0u)
            ? m_source.generateSector(job.coord)
            : m_source.generateHorizonTile({ job.coord.x, job.coord.z, job.lod });

        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            if (!m_stopWorkers) {
                m_completedJobs.push_back({ job.jobToken, job.lod, std::move(payload) });
            }
        }
    }
}

void WorldStreamer::ingestPayload(SectorEntry& entry, SectorPayload&& payload, uint32_t basePrio, bool createHidden) {
    entry.basePriority = basePrio;
    entry.visible = !createHidden;
    entry.visibilityMask = createHidden ? 0u : 0xFFu;

    entry.textures.reserve(payload.textures.size());
    entry.highResPendingTextures.reserve(payload.textures.size());
    for (SectorTextureAsset& texAsset : payload.textures) {
        TextureHandle th = m_registry.requestTextureAsync(
            texAsset.lowResWidth, texAsset.lowResHeight, texAsset.format,
            texAsset.lowResPixels.data(), texAsset.lowResPixels.size(),
            texAsset.isHdr, false, basePrio + 50u, true
        );
        entry.textures.push_back(th);
        texAsset.lowResPixels.clear();
        entry.highResPendingTextures.push_back(std::move(texAsset));
    }

    entry.materials.reserve(payload.materials.size());
    for (SectorMaterialAsset& matAsset : payload.materials) {
        if (matAsset.albedoTextureIndex >= 0 &&
            static_cast<size_t>(matAsset.albedoTextureIndex) < entry.textures.size()) {
            matAsset.material.albedoTex =
                m_registry.getTextureShaderId(entry.textures[static_cast<size_t>(matAsset.albedoTextureIndex)]);
        }
        entry.materials.push_back(m_registry.createMaterial(matAsset.material));
    }

    struct LocalAabb {
        glm::vec3 bMin{0.0f};
        glm::vec3 bMax{0.0f};
        bool valid = false;
    };
    auto computeMeshLocalAabb = [](const MeshDesc& m) noexcept -> LocalAabb {
        LocalAabb box{};
        if (m.positions.empty()) return box;
        box.bMin = glm::vec3(m.positions[0]);
        box.bMax = box.bMin;
        for (size_t i = 1; i < m.positions.size(); ++i) {
            const glm::vec3 p(m.positions[i]);
            box.bMin = glm::min(box.bMin, p);
            box.bMax = glm::max(box.bMax, p);
        }
        box.valid = true;
        return box;
    };
    auto expandDetailAabb = [&](const glm::dmat4& xf, const glm::vec3& lMin, const glm::vec3& lMax) noexcept {
        for (int c = 0; c < 8; ++c) {
            const glm::dvec3 lp(
                (c & 1) ? lMax.x : lMin.x,
                (c & 2) ? lMax.y : lMin.y,
                (c & 4) ? lMax.z : lMin.z);
            const glm::dvec3 wp = glm::dvec3(xf * glm::dvec4(lp, 1.0));
            if (!entry.hasDetailOnly) {
                entry.detailOnlyAabbMin = wp;
                entry.detailOnlyAabbMax = wp;
                entry.hasDetailOnly = true;
            } else {
                entry.detailOnlyAabbMin = glm::min(entry.detailOnlyAabbMin, wp);
                entry.detailOnlyAabbMax = glm::max(entry.detailOnlyAabbMax, wp);
            }
        }
    };
    const float sectorSizeF = static_cast<float>(std::max(1.0, m_source.sectorSizeMeters()));
    // Omnidirectional behind-camera guard radius: 1 sector width around the camera protects backward
    // sun-shadow and GI casters while allowing behind-frustum instances >1 sector behind the lens to cull.
    const float behindFrustumKeepRadius = sectorSizeF;
    const float lod0KeepRadius = (static_cast<float>(m_config.loadRadiusSectors) + 0.5f) * sectorSizeF;

    std::vector<LocalAabb> meshLocalAabbs;
    meshLocalAabbs.reserve(payload.meshes.size());
    entry.meshes.reserve(payload.meshes.size());
    for (SectorMeshAsset& meshAsset : payload.meshes) {
        meshLocalAabbs.push_back(computeMeshLocalAabb(meshAsset.mesh));
        entry.meshes.push_back(m_registry.requestMeshAsync(std::move(meshAsset.mesh), basePrio, true));
    }

    std::vector<bool> meshSharedWithProxy(payload.meshes.size(), false);
    for (const SectorInstanceAsset& ia : payload.instances) {
        if (ia.domain == BvhDomain::ProxyOnly && ia.meshIndex < meshSharedWithProxy.size()) {
            meshSharedWithProxy[ia.meshIndex] = true;
        }
    }
    const bool payloadHasProxy = std::any_of(
        meshSharedWithProxy.begin(),
        meshSharedWithProxy.end(),
        [](bool shared) noexcept { return shared; });

    entry.detailCellMeshes = 0u;
    entry.proxyCellMeshes = 0u;
    entry.instances.reserve(payload.instances.size());
    for (const SectorInstanceAsset& instAsset : payload.instances) {
        if (instAsset.meshIndex >= entry.meshes.size() || instAsset.materialIndex >= entry.materials.size()) {
            continue;
        }
        InstanceDesc idesc{};
        idesc.mesh = entry.meshes[instAsset.meshIndex];
        idesc.material = entry.materials[instAsset.materialIndex];
        idesc.visibilityMask = createHidden ? 0u : instAsset.visibilityMask;
        idesc.flags = instAsset.flags;
        idesc.domain = instAsset.domain;
        idesc.clusterLodMeta = instAsset.clusterLodMeta;
        if ((idesc.clusterLodMeta.enabled == 2u || idesc.clusterLodMeta.enabled == 3u) &&
            idesc.clusterLodMeta.selfError <= 0.0f) {
            idesc.clusterLodMeta.selfError = behindFrustumKeepRadius;
        }
        // Only measure true DetailOnly-exclusive geometry (exclude terrain BLASes also instanced in ProxyOnly)
        if (instAsset.domain == BvhDomain::DetailOnly &&
            instAsset.meshIndex < meshLocalAabbs.size() &&
            !meshSharedWithProxy[instAsset.meshIndex] &&
            meshLocalAabbs[instAsset.meshIndex].valid) {
            const LocalAabb& lb = meshLocalAabbs[instAsset.meshIndex];
            expandDetailAabb(instAsset.worldTransform, lb.bMin, lb.bMax);
            if (entry.lod == 0u && payload.mergedTreeClusters.empty()) {
                const double sx = glm::length(glm::dvec3(instAsset.worldTransform[0]));
                const double sy = glm::length(glm::dvec3(instAsset.worldTransform[1]));
                const double sz = glm::length(glm::dvec3(instAsset.worldTransform[2]));
                const float vSpan = static_cast<float>(std::max(0.0, static_cast<double>(lb.bMax.y - lb.bMin.y) * sy));
                const float hSpan = static_cast<float>(std::max(
                    static_cast<double>(lb.bMax.x - lb.bMin.x) * sx,
                    static_cast<double>(lb.bMax.z - lb.bMin.z) * sz));
                // Ignore sector-wide merged meshes when sizing single-occluder silhouette radius
                if (hSpan <= 0.5f * sectorSizeF) {
                    entry.maxDetailOccluderSpan = std::max(entry.maxDetailOccluderSpan, vSpan);
                    entry.maxDetailFeatureRadius = std::max(entry.maxDetailFeatureRadius, 0.5f * hSpan);
                }
            }
        }
        InstanceHandle ih = m_registry.createInstanceWorld(idesc, instAsset.worldTransform);
        if (ih.isValid()) {
            entry.instances.push_back(ih);
            if (instAsset.domain == BvhDomain::ProxyOnly) {
                entry.proxyCellMeshes++;
            } else if (instAsset.flags != 0u) {
                entry.detailCellMeshes++;
            }
        }
    }

    entry.lightAssets = std::move(payload.lights);
    if (!createHidden && !entry.lightAssets.empty()) {
        entry.lights.reserve(entry.lightAssets.size());
        for (const SectorLightAsset& lightAsset : entry.lightAssets) {
            LightHandle lh = m_registry.createLightWorld(lightAsset.light, lightAsset.worldPosition);
            if (lh.isValid()) {
                entry.lights.push_back(lh);
            }
        }
    }

    entry.clusterGroups.reserve(payload.clusterLodGroups.size());
    for (SectorClusterLodGroup& grp : payload.clusterLodGroups) {
        if (entry.materials.empty()) break;
        ClusterGroupRuntime cg{};
        cg.state = ClusterLodState::CoarseOnly;
        cg.material = (grp.materialIndex < entry.materials.size())
            ? entry.materials[grp.materialIndex]
            : entry.materials.front();
        cg.coarseMesh = m_registry.requestMeshAsync(std::move(grp.coarseMesh), basePrio + 20u, true);
        cg.coarseInstance = m_registry.createInstanceWorld(
            { .mesh = cg.coarseMesh, .material = cg.material, .visibilityMask = createHidden ? 0u : grp.visibilityMask },
            grp.worldTransform
        );
        cg.worldTransform = grp.worldTransform;
        cg.localBoundsCenter = grp.localBoundsCenter;
        cg.localBoundsRadius = grp.localBoundsRadius;
        cg.coarseErrorMeters = grp.coarseErrorMeters;
        cg.visibilityMask = grp.visibilityMask;
        cg.basePriority = basePrio + 30u;
        cg.fineClusterPayloads = std::move(grp.fineClusterPages);
        entry.clusterGroups.push_back(std::move(cg));
    }

    entry.dagInstances.reserve(payload.dagInstances.size() + payload.inlineDags.size());
    for (const SectorDagInstance& dinst : payload.dagInstances) {
        if (entry.materials.empty()) break;
        auto pIt = m_sharedPrototypes.find(dinst.prototypeId);
        if (pIt == m_sharedPrototypes.end() || !pIt->second.dag) continue;
        const SharedPrototypeRuntime& proto = pIt->second;
        const ClusterDag& dag = *proto.dag;
        if (proto.nodeMeshes.size() != dag.nodes.size() || dag.nodes.empty()) continue;

        bool allReady = true;
        for (MeshHandle mh : proto.nodeMeshes) {
            if (m_registry.getMeshResidency(mh) != ResidencyState::Resident) {
                allReady = false;
                break;
            }
        }

        const MaterialHandle matHandle = (dinst.materialIndex < entry.materials.size())
            ? entry.materials[dinst.materialIndex]
            : entry.materials.front();

        DagInstanceRuntime dr{};
        dr.isSharedPrototype = true;
        dr.prototypeId = dinst.prototypeId;
        dr.visibilityMask = dinst.visibilityMask;
        dr.allNodesResident = allReady;
        dr.nodeInstances.reserve(dag.nodes.size());
        dr.nodeMetas.reserve(dag.nodes.size());
        dr.nodeIsRoot.reserve(dag.nodes.size());

        const uint32_t effBaseMask = createHidden ? 0u : dinst.visibilityMask;
        for (size_t i = 0; i < dag.nodes.size(); ++i) {
            const ClusterDagNode& node = dag.nodes[i];
            const ClusterLodCutMetadata activeMeta = node.makeLodMetadata(true);
            const ClusterLodCutMetadata initialMeta = allReady ? activeMeta : node.makeLodMetadata(false);
            const uint32_t initMask = allReady ? effBaseMask : (node.isRoot ? effBaseMask : 0u);

            InstanceDesc idesc{};
            idesc.mesh = proto.nodeMeshes[i];
            idesc.material = matHandle;
            idesc.visibilityMask = initMask;
            idesc.flags = ((node.level + 1u) << 8u) | ((node.nodeId & 0xFFFFu) << 16u);
            idesc.domain = dinst.domain;
            idesc.clusterLodMeta = initialMeta;

            dr.nodeInstances.push_back(m_registry.createInstanceWorld(idesc, dinst.worldTransform));
            dr.nodeMetas.push_back(activeMeta);
            dr.nodeIsRoot.push_back(node.isRoot ? 1u : 0u);
        }
        if (dinst.prototypeId == 1u) {
            entry.heroTreePositions.push_back(glm::dvec3(dinst.worldTransform[3]));
        }
        const double dsx = glm::length(glm::dvec3(dinst.worldTransform[0]));
        const double dsy = glm::length(glm::dvec3(dinst.worldTransform[1]));
        const double dsz = glm::length(glm::dvec3(dinst.worldTransform[2]));
        const float dHorizScale = static_cast<float>(std::max(dsx, dsz));
        const float dMaxScale = static_cast<float>(std::max({ dsx, dsy, dsz }));
        entry.maxProxyDiscrepancy = std::max(entry.maxProxyDiscrepancy, proto.maxSelfError * dMaxScale);
        if (dinst.domain == BvhDomain::DetailOnly && proto.featureRadius > 0.0f) {
            expandDetailAabb(dinst.worldTransform, proto.localMin, proto.localMax);
            entry.maxDetailOccluderSpan = std::max(entry.maxDetailOccluderSpan, proto.verticalSpan * static_cast<float>(dsy));
            entry.maxDetailFeatureRadius = std::max(entry.maxDetailFeatureRadius, proto.featureRadius * dHorizScale);
        }
        entry.dagInstances.push_back(std::move(dr));
    }

    for (SectorInlineDag& inlineDag : payload.inlineDags) {
        if (entry.materials.empty() || inlineDag.dag.nodes.empty()) continue;
        const MaterialHandle matHandle = (inlineDag.materialIndex < entry.materials.size())
            ? entry.materials[inlineDag.materialIndex]
            : entry.materials.front();

        DagInstanceRuntime dr{};
        dr.isSharedPrototype = false;
        dr.visibilityMask = inlineDag.visibilityMask;
        dr.allNodesResident = false;
        dr.ownedNodeMeshes.reserve(inlineDag.dag.nodes.size());
        dr.nodeInstances.reserve(inlineDag.dag.nodes.size());
        dr.nodeMetas.reserve(inlineDag.dag.nodes.size());
        dr.nodeIsRoot.reserve(inlineDag.dag.nodes.size());

        const uint32_t effBaseMask = createHidden ? 0u : inlineDag.visibilityMask;
        for (ClusterDagNode& node : inlineDag.dag.nodes) {
            entry.maxProxyDiscrepancy = std::max(entry.maxProxyDiscrepancy, node.selfError);
            if (inlineDag.domain == BvhDomain::DetailOnly && node.isRoot) {
                const LocalAabb nb = computeMeshLocalAabb(node.mesh);
                if (nb.valid) {
                    expandDetailAabb(inlineDag.worldTransform, nb.bMin, nb.bMax);
                    entry.maxDetailOccluderSpan = std::max(entry.maxDetailOccluderSpan, nb.bMax.y - nb.bMin.y);
                    entry.maxDetailFeatureRadius = std::max(entry.maxDetailFeatureRadius, 0.5f * glm::length(nb.bMax - nb.bMin));
                }
            }
            const ClusterLodCutMetadata activeMeta = node.makeLodMetadata(true);
            const ClusterLodCutMetadata initialMeta = node.makeLodMetadata(false);
            const uint32_t initMask = node.isRoot ? effBaseMask : 0u;
            const uint32_t nodeFlags = ((node.level + 1u) << 8u) | ((node.nodeId & 0xFFFFu) << 16u);

            MeshHandle mh = m_registry.requestMeshAsync(std::move(node.mesh), basePrio + 15u, true);
            InstanceDesc idesc{};
            idesc.mesh = mh;
            idesc.material = matHandle;
            idesc.visibilityMask = initMask;
            idesc.flags = nodeFlags;
            idesc.domain = inlineDag.domain;
            idesc.clusterLodMeta = initialMeta;

            dr.ownedNodeMeshes.push_back(mh);
            dr.nodeInstances.push_back(m_registry.createInstanceWorld(idesc, inlineDag.worldTransform));
            dr.nodeMetas.push_back(activeMeta);
            dr.nodeIsRoot.push_back(node.isRoot ? 1u : 0u);
        }
        entry.dagInstances.push_back(std::move(dr));
    }

    entry.sharedMeshInstances.reserve(payload.sharedMeshInstances.size());
    for (const SectorSharedMeshInstance& smi : payload.sharedMeshInstances) {
        if (entry.materials.empty()) break;
        auto smIt = m_sharedMeshes.find(smi.prototypeId);
        if (smIt == m_sharedMeshes.end()) continue;
        const SharedMeshRuntime& sm = smIt->second;
        const MaterialHandle matHandle = (smi.materialIndex < entry.materials.size())
            ? entry.materials[smi.materialIndex]
            : entry.materials.front();

        const double sx = glm::length(glm::dvec3(smi.worldTransform[0]));
        const double sy = glm::length(glm::dvec3(smi.worldTransform[1]));
        const double sz = glm::length(glm::dvec3(smi.worldTransform[2]));
        const double xzExtent = std::max(0.5, static_cast<double>(sm.footprintRadius) * std::max(sx, sz));
        const double rawVertSpan = (sm.verticalSpan > 0.0f) ? static_cast<double>(sm.verticalSpan) : static_cast<double>(sm.footprintRadius * 2.0f);
        const double yExtent = std::max(0.5, std::abs(smi.worldTransform[0].y) * sm.footprintRadius +
                                             std::abs(smi.worldTransform[2].y) * sm.footprintRadius +
                                             rawVertSpan * sy);
        const float boundsR = static_cast<float>(std::sqrt(2.0 * xzExtent * xzExtent + yExtent * yExtent));
        const float effCullProtect = (smi.cullProtectDist > 0.0f) ? smi.cullProtectDist : behindFrustumKeepRadius;

        InstanceDesc idesc{};
        idesc.mesh = sm.mesh;
        idesc.material = matHandle;
        idesc.visibilityMask = createHidden ? 0u : smi.visibilityMask;
        idesc.flags = ((sm.lodTier + 1u) << 8u) | ((smi.instanceSeed & 0xFFFFu) << 16u);
        // Multi-tree forest groves are proxied by canopy-tinted ProxyOnly terrain; standalone dynamic/prop
        // meshes (treeCount == 0, e.g. boulders/outposts/gliders) have no separate proxy and stay in Both.
        idesc.domain = (payloadHasProxy && sm.treeCount > 0u) ? BvhDomain::DetailOnly : BvhDomain::Both;
        if (smi.gpuAnimated) {
            idesc.clusterLodMeta.enabled = 3u;
            idesc.clusterLodMeta.selfBounds = glm::vec4(smi.animParams, boundsR);
            idesc.clusterLodMeta.selfError = effCullProtect;
            idesc.clusterLodMeta.level = smi.instanceSeed;
        } else {
            idesc.clusterLodMeta.enabled = 2u;
            idesc.clusterLodMeta.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, boundsR);
            idesc.clusterLodMeta.selfError = effCullProtect;
        }

        if (idesc.domain == BvhDomain::DetailOnly) {
            const glm::dvec3 wc(smi.worldTransform[3]);
            const glm::dvec3 radVec(static_cast<double>(boundsR + (smi.gpuAnimated ? smi.animParams.x : 0.0f)));
            if (!entry.hasDetailOnly) {
                entry.detailOnlyAabbMin = wc - radVec;
                entry.detailOnlyAabbMax = wc + radVec;
                entry.hasDetailOnly = true;
            } else {
                entry.detailOnlyAabbMin = glm::min(entry.detailOnlyAabbMin, wc - radVec);
                entry.detailOnlyAabbMax = glm::max(entry.detailOnlyAabbMax, wc + radVec);
            }
            const float singleSpan = static_cast<float>(rawVertSpan * sy);
            const float singleFeatR = static_cast<float>(xzExtent) / std::sqrt(static_cast<float>(std::max(1u, sm.treeCount)));
            entry.maxDetailOccluderSpan = std::max(entry.maxDetailOccluderSpan, singleSpan);
            entry.maxDetailFeatureRadius = std::max(entry.maxDetailFeatureRadius, singleFeatR);
        }

        InstanceHandle ih = m_registry.createInstanceWorld(idesc, smi.worldTransform);
        if (ih.isValid()) {
            entry.sharedMeshInstances.push_back(SharedMeshInstRuntime{
                .handle = ih,
                .prototypeId = smi.prototypeId,
                .worldCenter = glm::dvec3(smi.worldTransform[3]),
                .boundsRadius = boundsR,
                .treeCount = sm.treeCount,
                .visibilityMask = smi.visibilityMask
            });
        }
    }

    entry.mergedTreeClusters = std::move(payload.mergedTreeClusters);
    for (const MergedTreeSubclusterBounds& tc : entry.mergedTreeClusters) {
        // An N-tree horizontal sub-cell patch of radius R covers ~pi*R^2 area; mean single-tree crown radius is ~R / (2*sqrt(N))
        const float singleTreeR = 0.5f * tc.boundsRadius / std::sqrt(static_cast<float>(std::max(1u, tc.treeCount)));
        entry.maxDetailFeatureRadius = std::max(entry.maxDetailFeatureRadius, singleTreeR);
        entry.maxDetailOccluderSpan = std::max(entry.maxDetailOccluderSpan, 3.0f * singleTreeR);
    }
    entry.stage = SectorStage::Streaming;
}

void WorldStreamer::applyEntryVisibilityMask(SectorEntry& entry, uint32_t mask, bool countSwap) {
    const uint32_t clampedMask = mask & 0xFFu;
    if (entry.visibilityMask == clampedMask) {
        return;
    }
    const bool wasVisible = (entry.visibilityMask != 0u);
    const bool nowVisible = (clampedMask != 0u);
    entry.visibilityMask = clampedMask;
    entry.visible = nowVisible;

    for (InstanceHandle ih : entry.instances) {
        m_registry.setInstanceVisibilityMask(ih, clampedMask);
    }
    for (ClusterGroupRuntime& cg : entry.clusterGroups) {
        if (clampedMask == 0u) {
            m_registry.setInstanceVisibilityMask(cg.coarseInstance, 0u);
            for (InstanceHandle fi : cg.fineInstances) {
                m_registry.setInstanceVisibilityMask(fi, 0u);
            }
            continue;
        }
        const uint32_t effGroupMask = clampedMask & cg.visibilityMask;
        if (cg.state == ClusterLodState::FineActive) {
            m_registry.setInstanceVisibilityMask(cg.coarseInstance, 0u);
            for (InstanceHandle fi : cg.fineInstances) {
                m_registry.setInstanceVisibilityMask(fi, effGroupMask);
            }
        } else if (cg.state == ClusterLodState::FadingToFine || cg.state == ClusterLodState::FadingToCoarse) {
            // Preserve the local cluster fade unless parent tile is itself stochastic-mask fading
            const uint32_t cMask = (clampedMask == 0xFFu) ? (cg.coarseFadeMask & cg.visibilityMask) : (effGroupMask);
            const uint32_t fMask = (clampedMask == 0xFFu) ? (cg.fineFadeMask & cg.visibilityMask) : 0u;
            m_registry.setInstanceVisibilityMask(cg.coarseInstance, cMask);
            for (InstanceHandle fi : cg.fineInstances) {
                m_registry.setInstanceVisibilityMask(fi, fMask);
            }
        } else {
            m_registry.setInstanceVisibilityMask(cg.coarseInstance, effGroupMask);
            for (InstanceHandle fi : cg.fineInstances) {
                m_registry.setInstanceVisibilityMask(fi, 0u);
            }
        }
    }
    for (DagInstanceRuntime& dr : entry.dagInstances) {
        const uint32_t effDagMask = clampedMask & dr.visibilityMask;
        for (size_t i = 0; i < dr.nodeInstances.size(); ++i) {
            const uint32_t nodeMask = dr.allNodesResident
                ? effDagMask
                : (dr.nodeIsRoot[i] ? effDagMask : 0u);
            m_registry.setInstanceVisibilityMask(dr.nodeInstances[i], nodeMask);
        }
    }
    for (const SharedMeshInstRuntime& sm : entry.sharedMeshInstances) {
        m_registry.setInstanceVisibilityMask(sm.handle, clampedMask & sm.visibilityMask);
    }
    if (!wasVisible && nowVisible) {
        if (entry.lights.empty() && !entry.lightAssets.empty()) {
            entry.lights.reserve(entry.lightAssets.size());
            for (const SectorLightAsset& lightAsset : entry.lightAssets) {
                LightHandle lh = m_registry.createLightWorld(lightAsset.light, lightAsset.worldPosition);
                if (lh.isValid()) {
                    entry.lights.push_back(lh);
                }
            }
        }
    } else if (wasVisible && !nowVisible) {
        for (LightHandle lh : entry.lights) {
            m_registry.destroyLight(lh, 0ull);
        }
        entry.lights.clear();
    }
    if (countSwap && (wasVisible != nowVisible)) {
        m_stats.horizonSwapsTotal++;
    }
}

void WorldStreamer::evaluateEntryResidency(
    SectorEntry& entry,
    bool allowHighRes,
    uint64_t frameIndex,
    uint64_t retireTimeline,
    const glm::dvec3& cameraWorldPos,
    double projScale,
    float deltaTimeSec)
{
    for (MeshHandle mh : entry.meshes) {
        m_registry.touchMesh(mh, frameIndex);
    }
    for (TextureHandle th : entry.textures) {
        m_registry.touchTexture(th, frameIndex);
    }

    bool allClusterCoarseResident = true;
    for (ClusterGroupRuntime& cg : entry.clusterGroups) {
        if (entry.lod == 0u) {
            m_stats.activeClusterGroups++;
        }
        m_registry.touchMesh(cg.coarseMesh, frameIndex);
        for (MeshHandle fm : cg.fineMeshes) {
            m_registry.touchMesh(fm, frameIndex);
        }

        if (m_registry.getMeshResidency(cg.coarseMesh) != ResidencyState::Resident) {
            allClusterCoarseResident = false;
        }

        const double sx = glm::length(glm::dvec3(cg.worldTransform[0]));
        const double sy = glm::length(glm::dvec3(cg.worldTransform[1]));
        const double sz = glm::length(glm::dvec3(cg.worldTransform[2]));
        const double scaleFactor = std::max({ 1e-4, sx, sy, sz });
        const glm::dvec3 worldCenter = glm::dvec3(cg.worldTransform * glm::dvec4(cg.localBoundsCenter, 1.0));
        const double dist = std::max(0.25, glm::length(worldCenter - cameraWorldPos) -
                                           static_cast<double>(cg.localBoundsRadius) * scaleFactor);
        const double projectedErrorPx = (cg.coarseErrorMeters * scaleFactor * projScale) / dist;

        auto destroyFinePages = [&]() {
            for (InstanceHandle fi : cg.fineInstances) {
                m_registry.destroyInstance(fi, retireTimeline);
            }
            for (MeshHandle fm : cg.fineMeshes) {
                m_registry.destroyMesh(fm, retireTimeline);
            }
            cg.fineInstances.clear();
            cg.fineMeshes.clear();
        };

        const float fadeStep = std::clamp(deltaTimeSec, 0.001f, 0.1f) / std::max(0.05f, m_config.lodCrossFadeDurationSec);

        if (cg.state == ClusterLodState::CoarseOnly) {
            cg.coarseFadeMask = 0xFFu;
            cg.fineFadeMask = 0u;
            if (projectedErrorPx > static_cast<double>(m_config.lodPromoteErrorPx) &&
                !cg.fineClusterPayloads.empty() &&
                m_registry.getMeshResidency(cg.coarseMesh) == ResidencyState::Resident) {
                cg.fineMeshes.reserve(cg.fineClusterPayloads.size());
                cg.fineInstances.reserve(cg.fineClusterPayloads.size());
                for (const MeshDesc& pageDesc : cg.fineClusterPayloads) {
                    MeshHandle fm = m_registry.requestMeshAsync(MeshDesc(pageDesc), cg.basePriority + 100u, true);
                    InstanceHandle fi = m_registry.createInstanceWorld(
                        { .mesh = fm, .material = cg.material, .visibilityMask = 0u },
                        cg.worldTransform
                    );
                    cg.fineMeshes.push_back(fm);
                    cg.fineInstances.push_back(fi);
                }
                cg.state = ClusterLodState::StreamingFine;
            }
        } else if (cg.state == ClusterLodState::StreamingFine) {
            if (projectedErrorPx < static_cast<double>(m_config.lodDemoteErrorPx)) {
                destroyFinePages();
                cg.state = ClusterLodState::CoarseOnly;
                cg.coarseFadeMask = 0xFFu;
                cg.fineFadeMask = 0u;
            } else {
                bool allFineReady = !cg.fineMeshes.empty();
                for (MeshHandle fm : cg.fineMeshes) {
                    if (m_registry.getMeshResidency(fm) != ResidencyState::Resident) {
                        allFineReady = false;
                        break;
                    }
                }
                if (allFineReady) {
                    if (m_config.enableStochasticLodFade && entry.visibilityMask == 0xFFu) {
                        cg.state = ClusterLodState::FadingToFine;
                        cg.fadeProgress = 0.0f;
                    } else {
                        m_registry.setInstanceVisibilityMask(cg.coarseInstance, 0u);
                        const uint32_t visMask = entry.visibilityMask & cg.visibilityMask;
                        for (InstanceHandle fi : cg.fineInstances) {
                            m_registry.setInstanceVisibilityMask(fi, visMask);
                        }
                        cg.coarseFadeMask = 0u;
                        cg.fineFadeMask = 0xFFu;
                        cg.state = ClusterLodState::FineActive;
                        m_stats.clusterPromotionsTotal++;
                        m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
                    }
                }
            }
        } else if (cg.state == ClusterLodState::FadingToFine) {
            if (!m_config.enableStochasticLodFade || entry.visibilityMask != 0xFFu) {
                m_registry.setInstanceVisibilityMask(cg.coarseInstance, 0u);
                const uint32_t visMask = entry.visibilityMask & cg.visibilityMask;
                for (InstanceHandle fi : cg.fineInstances) {
                    m_registry.setInstanceVisibilityMask(fi, visMask);
                }
                cg.coarseFadeMask = 0u;
                cg.fineFadeMask = 0xFFu;
                cg.state = ClusterLodState::FineActive;
                m_stats.clusterPromotionsTotal++;
                m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
            } else if (projectedErrorPx < static_cast<double>(m_config.lodDemoteErrorPx)) {
                cg.state = ClusterLodState::FadingToCoarse;
                cg.fadeProgress = std::clamp(1.0f - cg.fadeProgress, 0.0f, 1.0f);
                m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
            } else {
                cg.fadeProgress += fadeStep;
                if (cg.fadeProgress >= 1.0f) {
                    m_registry.setInstanceVisibilityMask(cg.coarseInstance, 0u);
                    const uint32_t visMask = cg.visibilityMask;
                    for (InstanceHandle fi : cg.fineInstances) {
                        m_registry.setInstanceVisibilityMask(fi, visMask);
                    }
                    cg.coarseFadeMask = 0u;
                    cg.fineFadeMask = 0xFFu;
                    cg.state = ClusterLodState::FineActive;
                    m_stats.clusterPromotionsTotal++;
                    m_stats.crossFadesCompletedTotal++;
                } else {
                    computeComplementary6BitMasks(
                        cg.fadeProgress, frameIndex, cg.coarseInstance.index ^ 0x517cc1b7u,
                        cg.fineFadeMask, cg.coarseFadeMask);
                    m_registry.setInstanceVisibilityMask(cg.coarseInstance, cg.coarseFadeMask & cg.visibilityMask);
                    for (InstanceHandle fi : cg.fineInstances) {
                        m_registry.setInstanceVisibilityMask(fi, cg.fineFadeMask & cg.visibilityMask);
                    }
                    m_stats.activeCrossFades++;
                }
                m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
            }
        } else if (cg.state == ClusterLodState::FadingToCoarse) {
            if (!m_config.enableStochasticLodFade || entry.visibilityMask != 0xFFu) {
                m_registry.setInstanceVisibilityMask(cg.coarseInstance, entry.visibilityMask & cg.visibilityMask);
                destroyFinePages();
                cg.coarseFadeMask = 0xFFu;
                cg.fineFadeMask = 0u;
                cg.state = ClusterLodState::CoarseOnly;
                m_stats.clusterDemotionsTotal++;
            } else if (projectedErrorPx > static_cast<double>(m_config.lodPromoteErrorPx)) {
                cg.state = ClusterLodState::FadingToFine;
                cg.fadeProgress = std::clamp(1.0f - cg.fadeProgress, 0.0f, 1.0f);
                m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
            } else {
                cg.fadeProgress += fadeStep;
                if (cg.fadeProgress >= 1.0f) {
                    m_registry.setInstanceVisibilityMask(cg.coarseInstance, cg.visibilityMask);
                    destroyFinePages();
                    cg.coarseFadeMask = 0xFFu;
                    cg.fineFadeMask = 0u;
                    cg.state = ClusterLodState::CoarseOnly;
                    m_stats.clusterDemotionsTotal++;
                    m_stats.crossFadesCompletedTotal++;
                } else {
                    computeComplementary6BitMasks(
                        cg.fadeProgress, frameIndex, cg.coarseInstance.index ^ 0x517cc1b7u,
                        cg.coarseFadeMask, cg.fineFadeMask);
                    m_registry.setInstanceVisibilityMask(cg.coarseInstance, cg.coarseFadeMask & cg.visibilityMask);
                    for (InstanceHandle fi : cg.fineInstances) {
                        m_registry.setInstanceVisibilityMask(fi, cg.fineFadeMask & cg.visibilityMask);
                    }
                    m_stats.activeCrossFades++;
                    m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
                }
            }
        } else { // ClusterLodState::FineActive
            if (projectedErrorPx < static_cast<double>(m_config.lodDemoteErrorPx)) {
                if (m_config.enableStochasticLodFade && entry.visibilityMask == 0xFFu) {
                    cg.state = ClusterLodState::FadingToCoarse;
                    cg.fadeProgress = 0.0f;
                    m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
                } else {
                    m_registry.setInstanceVisibilityMask(cg.coarseInstance, entry.visibilityMask & cg.visibilityMask);
                    destroyFinePages();
                    cg.coarseFadeMask = 0xFFu;
                    cg.fineFadeMask = 0u;
                    cg.state = ClusterLodState::CoarseOnly;
                    m_stats.clusterDemotionsTotal++;
                }
            } else {
                m_stats.fineClustersResident += static_cast<uint32_t>(cg.fineMeshes.size());
            }
        }
    }

    bool allTexturesUsable = true;
    bool allTexturesFullyResident = true;
    for (TextureHandle th : entry.textures) {
        if (!m_registry.isTextureUsable(th)) {
            allTexturesUsable = false;
        }
        if (m_registry.getTextureResidency(th) != ResidencyState::Resident) {
            allTexturesFullyResident = false;
        }
        if (!allTexturesUsable && !allTexturesFullyResident) {
            break;
        }
    }

    if (allowHighRes && !entry.highResRequested && allTexturesFullyResident) {
        bool anyUpgraded = false;
        for (size_t i = 0; i < entry.textures.size() && i < entry.highResPendingTextures.size(); ++i) {
            SectorTextureAsset& pending = entry.highResPendingTextures[i];
            if (!pending.highResPixels.empty() && pending.highResWidth > 0u && pending.highResHeight > 0u) {
                if (m_registry.upgradeTextureAsync(
                        entry.textures[i],
                        pending.highResWidth, pending.highResHeight, pending.format,
                        pending.highResPixels.data(), pending.highResPixels.size(),
                        pending.isHdr, false, entry.basePriority + 200u)) {
                    anyUpgraded = true;
                }
                std::vector<uint8_t>().swap(pending.highResPixels);
            }
        }
        entry.highResRequested = true;
        if (anyUpgraded) {
            allTexturesFullyResident = false;
        }
    }

    bool allMeshesResident = allClusterCoarseResident;
    for (MeshHandle mh : entry.meshes) {
        if (m_registry.getMeshResidency(mh) != ResidencyState::Resident) {
            allMeshesResident = false;
            break;
        }
    }
    for (const SharedMeshInstRuntime& sm : entry.sharedMeshInstances) {
        auto smIt = m_sharedMeshes.find(sm.prototypeId);
        if (smIt == m_sharedMeshes.end()) {
            allMeshesResident = false;
        } else {
            m_registry.touchMesh(smIt->second.mesh, frameIndex);
            if (m_registry.getMeshResidency(smIt->second.mesh) != ResidencyState::Resident) {
                allMeshesResident = false;
            }
        }
    }

    for (DagInstanceRuntime& dr : entry.dagInstances) {
        bool nowReady = true;
        if (dr.isSharedPrototype) {
            auto pIt = m_sharedPrototypes.find(dr.prototypeId);
            if (pIt == m_sharedPrototypes.end()) {
                nowReady = false;
            } else {
                for (MeshHandle mh : pIt->second.nodeMeshes) {
                    m_registry.touchMesh(mh, frameIndex);
                    if (m_registry.getMeshResidency(mh) != ResidencyState::Resident) {
                        nowReady = false;
                    }
                }
            }
        } else {
            for (MeshHandle mh : dr.ownedNodeMeshes) {
                m_registry.touchMesh(mh, frameIndex);
                if (m_registry.getMeshResidency(mh) != ResidencyState::Resident) {
                    nowReady = false;
                }
            }
        }

        if (!dr.allNodesResident && nowReady) {
            dr.allNodesResident = true;
            const uint32_t targetMask = entry.visible ? (entry.visibilityMask & dr.visibilityMask) : 0u;
            for (size_t i = 0; i < dr.nodeInstances.size(); ++i) {
                m_registry.setInstanceClusterLodMeta(dr.nodeInstances[i], dr.nodeMetas[i]);
                m_registry.setInstanceVisibilityMask(dr.nodeInstances[i], targetMask);
            }
        }

        if (!dr.allNodesResident) {
            allMeshesResident = false;
        }
        if (entry.lod == 0u) {
            m_stats.activeDagNodes += static_cast<uint32_t>(dr.nodeInstances.size());
        }
    }

    if (allMeshesResident && allTexturesUsable) {
        entry.stage = SectorStage::Resident;
        if (entry.highResRequested && allTexturesFullyResident) {
            entry.highResPromoted = true;
        }
    } else {
        entry.stage = SectorStage::Streaming;
    }
}

void WorldStreamer::releaseSectorResources(SectorEntry& entry, uint64_t retireTimeline, bool countAsEviction) {
    uint64_t evictedMeshes = 0ull;
    uint64_t evictedTextures = 0ull;
    auto tallyEvictMesh = [&](MeshHandle mh) noexcept {
        if (!countAsEviction || !mh.isValid()) return;
        const ResidencyState st = m_registry.getMeshResidency(mh);
        if (st == ResidencyState::Resident || st == ResidencyState::BuildingBlas) {
            evictedMeshes++;
        }
    };
    auto tallyEvictTex = [&](TextureHandle th) noexcept {
        if (!countAsEviction || !th.isValid()) return;
        const ResidencyState st = m_registry.getTextureResidency(th);
        if (st == ResidencyState::Resident || st == ResidencyState::StagingDma) {
            evictedTextures++;
        }
    };

    for (auto& cg : entry.clusterGroups) {
        if (cg.coarseInstance.isValid()) {
            m_registry.destroyInstance(cg.coarseInstance, retireTimeline);
        }
        for (InstanceHandle fi : cg.fineInstances) {
            m_registry.destroyInstance(fi, retireTimeline);
        }
        if (cg.coarseMesh.isValid()) {
            tallyEvictMesh(cg.coarseMesh);
            m_registry.destroyMesh(cg.coarseMesh, retireTimeline);
        }
        for (MeshHandle fm : cg.fineMeshes) {
            tallyEvictMesh(fm);
            m_registry.destroyMesh(fm, retireTimeline);
        }
    }
    entry.clusterGroups.clear();

    for (auto& dr : entry.dagInstances) {
        for (InstanceHandle ih : dr.nodeInstances) {
            m_registry.destroyInstance(ih, retireTimeline);
        }
        for (MeshHandle mh : dr.ownedNodeMeshes) {
            tallyEvictMesh(mh);
            m_registry.destroyMesh(mh, retireTimeline);
        }
    }
    entry.dagInstances.clear();

    for (const SharedMeshInstRuntime& sm : entry.sharedMeshInstances) {
        m_registry.destroyInstance(sm.handle, retireTimeline);
    }
    entry.sharedMeshInstances.clear();
    entry.mergedTreeClusters.clear();
    entry.heroTreePositions.clear();
    entry.detailCellMeshes = 0u;
    entry.proxyCellMeshes = 0u;

    for (InstanceHandle ih : entry.instances) {
        m_registry.destroyInstance(ih, retireTimeline);
    }
    for (LightHandle lh : entry.lights) {
        m_registry.destroyLight(lh, retireTimeline);
    }
    for (MaterialHandle mh : entry.materials) {
        m_registry.destroyMaterial(mh, retireTimeline);
    }
    for (MeshHandle mh : entry.meshes) {
        tallyEvictMesh(mh);
        m_registry.destroyMesh(mh, retireTimeline);
    }
    for (TextureHandle th : entry.textures) {
        tallyEvictTex(th);
        m_registry.destroyTexture(th, retireTimeline);
    }

    if (countAsEviction && (evictedMeshes > 0ull || evictedTextures > 0ull)) {
        m_registry.recordExternalEviction(evictedMeshes, evictedTextures);
    }

    entry.instances.clear();
    entry.lightAssets.clear();
    entry.lights.clear();
    entry.materials.clear();
    entry.meshes.clear();
    entry.textures.clear();
    entry.highResPendingTextures.clear();
}

void WorldStreamer::shutdown(uint64_t retireTimeline) {
    if (m_isShutdown) {
        return;
    }
    m_isShutdown = true;

    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_stopWorkers = true;
        m_pendingJobs.clear();
    }
    m_queueCv.notify_all();

    for (auto& w : m_workers) {
        if (w.joinable()) {
            w.join();
        }
    }
    m_workers.clear();

    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        m_completedJobs.clear();
    }

    for (auto& [coord, entry] : m_sectors) {
        (void)coord;
        releaseSectorResources(entry, retireTimeline);
    }
    m_sectors.clear();

    for (auto& [coord, entry] : m_horizonTiles) {
        (void)coord;
        releaseSectorResources(entry, retireTimeline);
    }
    m_horizonTiles.clear();
    m_activeFades.clear();

    for (auto& [pid, proto] : m_sharedPrototypes) {
        (void)pid;
        for (MeshHandle mh : proto.nodeMeshes) {
            m_registry.destroyMesh(mh, retireTimeline);
        }
    }
    m_sharedPrototypes.clear();

    for (auto& [pid, sm] : m_sharedMeshes) {
        (void)pid;
        m_registry.destroyMesh(sm.mesh, retireTimeline);
    }
    m_sharedMeshes.clear();

    m_stats.activeSectors = 0u;
    m_stats.generatingSectors = 0u;
    m_stats.streamingSectors = 0u;
    m_stats.residentSectors = 0u;
    m_stats.activeHorizonTiles = 0u;
    m_stats.residentHorizonTiles = 0u;
    m_stats.visibleHorizonTiles = 0u;
    m_stats.activeCrossFades = 0u;
    m_stats.activeClusterGroups = 0u;
    m_stats.fineClustersResident = 0u;
    m_stats.activeDagNodes = 0u;
    m_stats.sharedPrototypeBlasCount = 0u;
    m_stats.sharedGroveBlasCount = 0u;
    m_stats.forestGroveInstances = 0u;
    m_stats.visibleTrees = 0u;
    m_stats.viewportTrees = 0u;
}

void WorldStreamer::update(const glm::dvec3& cameraWorldPos, uint64_t frameIndex, float deltaTimeSec) {
    if (m_isShutdown) {
        return;
    }
    m_lastFrameIndex = frameIndex;

    if (m_config.enableContinuousPageBudget && m_config.pageDagVramBudgetBytes > 0ull) {
        const double usedBytes = static_cast<double>(m_registry.getTrackedStreamingVramBytes());
        const double budgetBytes = static_cast<double>(m_config.pageDagVramBudgetBytes);
        const double pressure = usedBytes / std::max(1.0, budgetBytes);
        const double maxStep = static_cast<double>(m_config.slidingTauMaxStepPerFrame);
        const double minTau = static_cast<double>(m_config.slidingTauMinPx);
        const double maxTau = static_cast<double>(m_config.slidingTauMaxPx);
        double tau = m_stats.currentSlidingTauPx;
        if (pressure > 0.88) {
            tau = std::min(maxTau, tau + std::min(maxStep, 0.35 * (pressure - 0.88) * maxTau));
        } else if (pressure < 0.72) {
            tau = std::max(minTau, tau - std::min(maxStep, 0.35 * (0.72 - pressure) * minTau));
        }
        m_stats.currentSlidingTauPx = std::clamp(tau, minTau, maxTau);
        m_config.lodPromoteErrorPx = static_cast<float>(m_stats.currentSlidingTauPx * 1.25);
        m_config.lodDemoteErrorPx = static_cast<float>(m_stats.currentSlidingTauPx / 1.25);
    }

    const double S = std::max(1.0, m_source.sectorSizeMeters());
    const SectorCoord camSector = worldPosToSectorCoord(cameraWorldPos);
    const bool horizonEnabled = (m_config.horizonCascadeCount > 0u && m_source.supportsHorizonCascades());
    const int32_t lod0ParentR = std::max(1, (m_config.loadRadiusSectors + 1) / 2);
    const int32_t horizonParentR = std::max(1, std::max(lod0ParentR, m_config.horizonRingRadiusTiles / 2));

    // 1. Automatic double-precision horizontal XZ floating-origin rebase (snappedOrigin.y is always 0)
    const glm::dvec3 currentOrigin = m_registry.getWorldOrigin();
    const glm::dvec3 deltaFromOrigin = cameraWorldPos - currentOrigin;
    const double distSqFromOrigin = deltaFromOrigin.x * deltaFromOrigin.x + deltaFromOrigin.z * deltaFromOrigin.z;
    const double threshSq = m_config.originRebaseThresholdMeters * m_config.originRebaseThresholdMeters;
    if (distSqFromOrigin > threshSq) {
        glm::dvec3 snappedOrigin(static_cast<double>(camSector.x) * S, 0.0, static_cast<double>(camSector.z) * S);
        const glm::dvec3 snappedDelta = cameraWorldPos - snappedOrigin;
        const double snappedDistSq = snappedDelta.x * snappedDelta.x + snappedDelta.z * snappedDelta.z;
        if (snappedDistSq > threshSq || snappedOrigin == currentOrigin) {
            snappedOrigin = glm::dvec3(cameraWorldPos.x, 0.0, cameraWorldPos.z);
        }
        m_registry.setWorldOrigin(snappedOrigin);
        m_stats.originRebasesTotal++;
    }

    // 2. Hysteresis unload for LOD 0 sectors and horizon cascades
    const uint64_t retireTimeline = frameIndex + 2u;
    const SectorCoord camLod1 = floorDivPow2Coord(camSector, 1u);

    std::unordered_set<SectorCoord, SectorCoordHash> fadePinnedSectors;
    std::unordered_set<HorizonTileCoord, HorizonTileCoordHash> fadePinnedHorizon;
    if (horizonEnabled && !m_activeFades.empty()) {
        const int32_t R = m_config.horizonRingRadiusTiles;
        for (auto it = m_activeFades.begin(); it != m_activeFades.end();) {
            const HorizonTileCoord& tc = it->first;
            bool farOut = (!m_config.enableStochasticLodFade || tc.lod > m_config.horizonCascadeCount);
            if (!farOut) {
                if (tc.lod < m_config.horizonCascadeCount) {
                    const SectorCoord pCoord = floorDivPow2Coord({ tc.x, tc.z }, 1u);
                    const SectorCoord camParent = floorDivPow2Coord(camSector, tc.lod + 1u);
                    farOut = (chebyshevDistance(pCoord, camParent) > (horizonParentR + 2));
                } else {
                    const SectorCoord camTile = floorDivPow2Coord(camSector, tc.lod);
                    farOut = (chebyshevDistance({ tc.x, tc.z }, camTile) > R + 2);
                }
            }
            if (farOut) {
                it = m_activeFades.erase(it);
            } else {
                fadePinnedHorizon.insert(tc);
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const int32_t cx = tc.x * 2 + ox;
                        const int32_t cz = tc.z * 2 + oz;
                        if (tc.lod == 1u) {
                            fadePinnedSectors.insert(SectorCoord{ cx, cz });
                        } else {
                            fadePinnedHorizon.insert(HorizonTileCoord{ cx, cz, tc.lod - 1u });
                        }
                    }
                }
                ++it;
            }
        }
    } else if (!horizonEnabled || !m_config.enableStochasticLodFade) {
        m_activeFades.clear();
    }

    uint32_t unloadedSectors = 0u;
    for (auto it = m_sectors.begin(); it != m_sectors.end();) {
        if (m_config.maxSectorsUnloadedPerFrame > 0u && unloadedSectors >= m_config.maxSectorsUnloadedPerFrame) {
            break;
        }
        bool unload = false;
        if (horizonEnabled) {
            const SectorCoord pCoord = floorDivPow2Coord(it->first, 1u);
            const int32_t pd = chebyshevDistance(pCoord, camLod1);
            unload = (pd > (lod0ParentR + 1)) && (pd > (lod0ParentR + 2) || !fadePinnedSectors.contains(it->first));
        } else {
            unload = (chebyshevDistance(it->first, camSector) > m_config.unloadRadiusSectors);
        }
        if (unload) {
            if (it->second.stage != SectorStage::Generating) {
                releaseSectorResources(it->second, retireTimeline);
                m_stats.sectorsUnloadedTotal++;
                unloadedSectors++;
            }
            it = m_sectors.erase(it);
        } else {
            ++it;
        }
    }

    if (horizonEnabled) {
        const int32_t R = m_config.horizonRingRadiusTiles;
        const uint32_t maxHorizonUnloads = (m_config.maxSectorsUnloadedPerFrame > 0u)
            ? (m_config.maxSectorsUnloadedPerFrame * 2u)
            : 0u;
        uint32_t unloadedHorizon = 0u;
        for (auto it = m_horizonTiles.begin(); it != m_horizonTiles.end();) {
            if (maxHorizonUnloads > 0u && unloadedHorizon >= maxHorizonUnloads) {
                break;
            }
            const uint32_t lod = it->first.lod;
            bool dropOutOfRange = (lod > m_config.horizonCascadeCount);
            if (!dropOutOfRange) {
                if (lod < m_config.horizonCascadeCount) {
                    const SectorCoord pCoord = floorDivPow2Coord({ it->first.x, it->first.z }, 1u);
                    const SectorCoord camParent = floorDivPow2Coord(camSector, lod + 1u);
                    const int32_t pd = chebyshevDistance(pCoord, camParent);
                    const bool outOfFadePin = !fadePinnedHorizon.contains(it->first) || (pd > horizonParentR + 2);
                    dropOutOfRange = (pd > horizonParentR + 1) && outOfFadePin;
                } else {
                    const SectorCoord camTile = floorDivPow2Coord(camSector, lod);
                    const int32_t d = chebyshevDistance({ it->first.x, it->first.z }, camTile);
                    const bool outOfFadePin = !fadePinnedHorizon.contains(it->first) || (d > R + 2);
                    dropOutOfRange = (d > R + 1) && outOfFadePin;
                }
            }
            if (dropOutOfRange) {
                if (it->second.stage != SectorStage::Generating) {
                    releaseSectorResources(it->second, retireTimeline);
                    unloadedHorizon++;
                }
                it = m_horizonTiles.erase(it);
            } else {
                ++it;
            }
        }
    }

    // 2b. Zero-hole LRU eviction of outer-ring LOD 0 sectors and outer horizon tiles when VRAM exceeds budget
    const StreamingBudgetConfig vramBudget = m_registry.getStreamingBudget();
    const VkDeviceSize softCap = vramBudget.softVramBudgetBytes;
    const VkDeviceSize hardCap = (vramBudget.hardVramBudgetBytes > 0ull) ? vramBudget.hardVramBudgetBytes : softCap;
    const VkDeviceSize evictTarget = (softCap * 90ull) / 100ull;
    const VkDeviceSize admitCap = (softCap * 92ull) / 100ull;
    const VkDeviceSize hiResCap = (softCap * 85ull) / 100ull;

    if (softCap > 0ull && m_registry.getTrackedStreamingVramBytes() > hardCap) {
        // Throttle bulk eviction per frame so retire/deallocation overhead never stalls frame pacing.
        constexpr uint32_t kMaxEvictGroupsPerFrame = 6u;
        uint32_t evictedGroupsThisFrame = 0u;

        if (horizonEnabled) {
            struct ParentEvictGroup {
                HorizonTileCoord parentTc{};
                bool parentResident = false;
                int32_t maxDistSq = 0;
                std::vector<SectorCoord> children;
            };
            std::unordered_map<HorizonTileCoord, size_t, HorizonTileCoordHash> groupIdxMap;
            std::vector<ParentEvictGroup> groups;

            for (const auto& [coord, entry] : m_sectors) {
                if (entry.stage == SectorStage::Generating) continue;
                if (chebyshevDistance(coord, camSector) <= 1) continue;
                const HorizonTileCoord ptc{ floorDivPow2(coord.x, 1u), floorDivPow2(coord.z, 1u), 1u };
                auto [it, inserted] = groupIdxMap.emplace(ptc, groups.size());
                if (inserted) {
                    auto hIt = m_horizonTiles.find(ptc);
                    const bool pRes = (hIt != m_horizonTiles.end() && hIt->second.stage == SectorStage::Resident);
                    groups.push_back(ParentEvictGroup{ ptc, pRes, distanceSquared(coord, camSector), { coord } });
                } else {
                    ParentEvictGroup& grp = groups[it->second];
                    grp.maxDistSq = std::max(grp.maxDistSq, distanceSquared(coord, camSector));
                    grp.children.push_back(coord);
                }
            }

            std::sort(groups.begin(), groups.end(), [](const ParentEvictGroup& a, const ParentEvictGroup& b) {
                if (a.parentResident != b.parentResident) {
                    return a.parentResident && !b.parentResident;
                }
                return a.maxDistSq > b.maxDistSq;
            });

            for (const ParentEvictGroup& grp : groups) {
                if (m_registry.getTrackedStreamingVramBytes() <= evictTarget ||
                    evictedGroupsThisFrame >= kMaxEvictGroupsPerFrame) {
                    break;
                }
                m_activeFades.erase(grp.parentTc);
                for (const SectorCoord& sc : grp.children) {
                    auto sIt = m_sectors.find(sc);
                    if (sIt != m_sectors.end() && sIt->second.stage != SectorStage::Generating) {
                        releaseSectorResources(sIt->second, retireTimeline, /*countAsEviction=*/true);
                        m_sectors.erase(sIt);
                        m_stats.sectorsUnloadedTotal++;
                    }
                }
                evictedGroupsThisFrame++;
            }
        }

        if (m_registry.getTrackedStreamingVramBytes() > evictTarget &&
            evictedGroupsThisFrame < kMaxEvictGroupsPerFrame) {
            std::vector<std::pair<int32_t, SectorCoord>> remSectors;
            for (const auto& [coord, entry] : m_sectors) {
                if (entry.stage == SectorStage::Generating) continue;
                if (chebyshevDistance(coord, camSector) <= 1) continue;
                remSectors.emplace_back(distanceSquared(coord, camSector), coord);
            }
            std::sort(remSectors.begin(), remSectors.end(), [](const auto& a, const auto& b) {
                return a.first > b.first;
            });
            for (const auto& [d2, sc] : remSectors) {
                (void)d2;
                if (m_registry.getTrackedStreamingVramBytes() <= evictTarget ||
                    evictedGroupsThisFrame >= kMaxEvictGroupsPerFrame) {
                    break;
                }
                auto sIt = m_sectors.find(sc);
                if (sIt != m_sectors.end() && sIt->second.stage != SectorStage::Generating) {
                    releaseSectorResources(sIt->second, retireTimeline, /*countAsEviction=*/true);
                    m_sectors.erase(sIt);
                    m_stats.sectorsUnloadedTotal++;
                    evictedGroupsThisFrame++;
                }
            }
        }

        if (horizonEnabled &&
            m_registry.getTrackedStreamingVramBytes() > evictTarget &&
            evictedGroupsThisFrame < kMaxEvictGroupsPerFrame) {
            struct HorizonParentEvictGroup {
                HorizonTileCoord parentTc{};
                uint32_t childLod = 1u;
                int32_t maxDistSq = 0;
                bool hasProtectedOrGeneratingChild = false;
                std::vector<HorizonTileCoord> children;
            };
            std::unordered_map<HorizonTileCoord, size_t, HorizonTileCoordHash> hGroupIdxMap;
            std::vector<HorizonParentEvictGroup> hGroups;

            for (const auto& [tc, entry] : m_horizonTiles) {
                if (tc.lod == 0u || tc.lod >= m_config.horizonCascadeCount) continue;
                const SectorCoord camTile = floorDivPow2Coord(camSector, tc.lod);
                const HorizonTileCoord ptc{ floorDivPow2(tc.x, 1u), floorDivPow2(tc.z, 1u), tc.lod + 1u };
                auto pIt = m_horizonTiles.find(ptc);
                if (pIt == m_horizonTiles.end() || pIt->second.stage != SectorStage::Resident) {
                    continue;
                }
                const bool protectedOrGen =
                    (entry.stage == SectorStage::Generating) ||
                    (chebyshevDistance({ tc.x, tc.z }, camTile) <= 1);
                const int32_t d2 = distanceSquared({ tc.x, tc.z }, camTile);
                auto [it, inserted] = hGroupIdxMap.emplace(ptc, hGroups.size());
                if (inserted) {
                    hGroups.push_back(HorizonParentEvictGroup{
                        ptc, tc.lod, d2, protectedOrGen, { tc }
                    });
                } else {
                    HorizonParentEvictGroup& grp = hGroups[it->second];
                    grp.maxDistSq = std::max(grp.maxDistSq, d2);
                    grp.hasProtectedOrGeneratingChild = grp.hasProtectedOrGeneratingChild || protectedOrGen;
                    grp.children.push_back(tc);
                }
            }

            std::erase_if(hGroups, [](const HorizonParentEvictGroup& g) {
                return g.hasProtectedOrGeneratingChild || g.children.empty();
            });

            // Evict finest cascades first and farthest groups within each cascade first.
            std::sort(hGroups.begin(), hGroups.end(), [](const HorizonParentEvictGroup& a, const HorizonParentEvictGroup& b) {
                if (a.childLod != b.childLod) {
                    return a.childLod < b.childLod;
                }
                return a.maxDistSq > b.maxDistSq;
            });

            for (const HorizonParentEvictGroup& grp : hGroups) {
                if (m_registry.getTrackedStreamingVramBytes() <= evictTarget ||
                    evictedGroupsThisFrame >= kMaxEvictGroupsPerFrame) {
                    break;
                }
                m_activeFades.erase(grp.parentTc);
                for (const HorizonTileCoord& ctc : grp.children) {
                    m_activeFades.erase(ctc);
                    auto hIt = m_horizonTiles.find(ctc);
                    if (hIt != m_horizonTiles.end() && hIt->second.stage != SectorStage::Generating) {
                        releaseSectorResources(hIt->second, retireTimeline, /*countAsEviction=*/true);
                        m_horizonTiles.erase(hIt);
                    }
                }
                evictedGroupsThisFrame++;
            }
        }
    }

    // 3. Distance-prioritized enqueue inside LOD 0 load window + 2x2 sibling-aligned Horizon Cascades
    const bool vramTight = (admitCap > 0ull && m_registry.getTrackedStreamingVramBytes() >= admitCap);
    struct EnqueueCandidate {
        SectorCoord coord{};
        uint32_t lod = 0u;
        int32_t sortKey = 0;
    };
    std::vector<EnqueueCandidate> enqueueList;

    if (horizonEnabled) {
        const int32_t nearRingBase = 100 + static_cast<int32_t>(m_config.horizonCascadeCount) * 200;
        const int32_t outerRingBase = 500 + static_cast<int32_t>(m_config.horizonCascadeCount) * 200;
        for (int32_t pz = -lod0ParentR; pz <= lod0ParentR; ++pz) {
            for (int32_t px = -lod0ParentR; px <= lod0ParentR; ++px) {
                const SectorCoord p{ camLod1.x + px, camLod1.z + pz };
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const SectorCoord c{ p.x * 2 + ox, p.z * 2 + oz };
                        if (vramTight && chebyshevDistance(c, camSector) >= 2) {
                            continue;
                        }
                        if (m_sectors.find(c) == m_sectors.end()) {
                            const int32_t cheb = chebyshevDistance(c, camSector);
                            const int32_t d2 = distanceSquared(c, camSector);
                            int32_t sortKey = d2;
                            if (cheb == 2) {
                                sortKey = nearRingBase + d2;
                            } else if (cheb > 2) {
                                sortKey = outerRingBase + d2;
                            }
                            enqueueList.push_back({ c, 0u, sortKey });
                        }
                    }
                }
            }
        }
        const int32_t R = m_config.horizonRingRadiusTiles;
        for (uint32_t lod = m_config.horizonCascadeCount; lod >= 1u; --lod) {
            const SectorCoord camTile = floorDivPow2Coord(camSector, lod);
            const int32_t invLod = static_cast<int32_t>(m_config.horizonCascadeCount - lod);
            if (lod < m_config.horizonCascadeCount) {
                const SectorCoord camParent = floorDivPow2Coord(camSector, lod + 1u);
                for (int32_t pz = -horizonParentR; pz <= horizonParentR; ++pz) {
                    for (int32_t px = -horizonParentR; px <= horizonParentR; ++px) {
                        const SectorCoord p{ camParent.x + px, camParent.z + pz };
                        for (int32_t oz = 0; oz < 2; ++oz) {
                            for (int32_t ox = 0; ox < 2; ++ox) {
                                const HorizonTileCoord tc{ p.x * 2 + ox, p.z * 2 + oz, lod };
                                if (vramTight && chebyshevDistance({ tc.x, tc.z }, camTile) >= 2) {
                                    continue;
                                }
                                if (m_horizonTiles.find(tc) == m_horizonTiles.end()) {
                                    const int32_t key = 100 + invLod * 200 +
                                                        distanceSquared({ tc.x, tc.z }, camTile);
                                    enqueueList.push_back({ { tc.x, tc.z }, lod, key });
                                }
                            }
                        }
                    }
                }
            } else {
                for (int32_t dz = -R; dz <= R; ++dz) {
                    for (int32_t dx = -R; dx <= R; ++dx) {
                        const HorizonTileCoord tc{ camTile.x + dx, camTile.z + dz, lod };
                        if (m_horizonTiles.find(tc) == m_horizonTiles.end()) {
                            const int32_t key = 100 + invLod * 200 +
                                                distanceSquared({ tc.x, tc.z }, camTile);
                            enqueueList.push_back({ { tc.x, tc.z }, lod, key });
                        }
                    }
                }
            }
        }
    } else {
        for (int32_t dz = -m_config.loadRadiusSectors; dz <= m_config.loadRadiusSectors; ++dz) {
            for (int32_t dx = -m_config.loadRadiusSectors; dx <= m_config.loadRadiusSectors; ++dx) {
                const SectorCoord c{ camSector.x + dx, camSector.z + dz };
                if (vramTight && chebyshevDistance(c, camSector) >= 2) {
                    continue;
                }
                if (m_sectors.find(c) == m_sectors.end()) {
                    enqueueList.push_back({ c, 0u, distanceSquared(c, camSector) });
                }
            }
        }
    }

    if (!enqueueList.empty()) {
        std::sort(enqueueList.begin(), enqueueList.end(), [](const EnqueueCandidate& a, const EnqueueCandidate& b) {
            return a.sortKey < b.sortKey;
        });

        {
            std::lock_guard<std::mutex> lock(m_queueMutex);
            for (const EnqueueCandidate& item : enqueueList) {
                const uint64_t token = ++m_nextJobToken;
                SectorEntry entry{};
                entry.coord = item.coord;
                entry.lod = item.lod;
                entry.stage = SectorStage::Generating;
                entry.jobToken = token;
                entry.visible = !horizonEnabled;
                entry.visibilityMask = horizonEnabled ? 0u : 0xFFu;
                if (item.lod == 0u) {
                    m_sectors.emplace(item.coord, std::move(entry));
                } else {
                    m_horizonTiles.emplace(HorizonTileCoord{ item.coord.x, item.coord.z, item.lod }, std::move(entry));
                }
                m_pendingJobs.push_back({ item.coord, item.lod, token });
            }
        }
        m_queueCv.notify_all();
    }

    // 4. Budgeted ingestion of completed worker payloads into DynamicSceneRegistry
    std::vector<CompletedJob> toIngest;
    {
        std::lock_guard<std::mutex> lock(m_queueMutex);
        const uint32_t count = std::min<uint32_t>(
            m_config.maxCompletedSectorsIngestedPerFrame,
            static_cast<uint32_t>(m_completedJobs.size()));
        toIngest.reserve(count);
        for (uint32_t i = 0u; i < count; ++i) {
            toIngest.push_back(std::move(m_completedJobs.front()));
            m_completedJobs.pop_front();
        }
    }

    const bool vramAdmitFull = (admitCap > 0ull && m_registry.getTrackedStreamingVramBytes() >= admitCap);
    for (CompletedJob& cj : toIngest) {
        if (cj.lod == 0u) {
            auto it = m_sectors.find(cj.payload.coord);
            if (it == m_sectors.end() ||
                it->second.stage != SectorStage::Generating ||
                it->second.jobToken != cj.jobToken) {
                continue;
            }
            if (vramAdmitFull && chebyshevDistance(cj.payload.coord, camSector) >= 2) {
                m_sectors.erase(it);
                continue;
            }
            const int32_t d2 = distanceSquared(cj.payload.coord, camSector);
            uint32_t basePrio = static_cast<uint32_t>(std::max<int32_t>(10, 1000 - d2 * 25));
            if (horizonEnabled) {
                const int32_t cheb = chebyshevDistance(cj.payload.coord, camSector);
                if (cheb <= 1) {
                    basePrio = static_cast<uint32_t>(std::max<int32_t>(1100, 1200 - d2 * 30));
                } else if (cheb == 2) {
                    basePrio = static_cast<uint32_t>(std::max<int32_t>(520, 620 - d2 * 10));
                } else {
                    basePrio = static_cast<uint32_t>(std::max<int32_t>(20, 460 - d2 * 8));
                }
            }
            ingestPayload(it->second, std::move(cj.payload), basePrio, horizonEnabled);
            m_stats.sectorsLoadedTotal++;
        } else if (horizonEnabled) {
            const HorizonTileCoord tc{ cj.payload.coord.x, cj.payload.coord.z, cj.lod };
            auto it = m_horizonTiles.find(tc);
            if (it == m_horizonTiles.end() ||
                it->second.stage != SectorStage::Generating ||
                it->second.jobToken != cj.jobToken) {
                continue;
            }
            const SectorCoord camTile = floorDivPow2Coord(camSector, cj.lod);
            const bool vramFullNow = (admitCap > 0ull && m_registry.getTrackedStreamingVramBytes() >= admitCap);
            if (cj.lod < m_config.horizonCascadeCount &&
                vramFullNow &&
                chebyshevDistance(cj.payload.coord, camTile) >= 2) {
                m_horizonTiles.erase(it);
                continue;
            }
            const int32_t d2 = distanceSquared(cj.payload.coord, camTile);
            const uint32_t basePrio = static_cast<uint32_t>(
                std::max<int32_t>(600, 760 + static_cast<int32_t>(cj.lod) * 45 - d2 * 12));
            ingestPayload(it->second, std::move(cj.payload), basePrio, true);
        }
    }

    // 5. Evaluate residency, cluster-LOD error cuts, near-ring texture upgrades, & stats
    m_stats.activeSectors = static_cast<uint32_t>(m_sectors.size());
    m_stats.generatingSectors = 0u;
    m_stats.streamingSectors = 0u;
    m_stats.residentSectors = 0u;
    m_stats.highResUpgradedSectors = 0u;
    m_stats.activeHorizonTiles = static_cast<uint32_t>(m_horizonTiles.size());
    m_stats.residentHorizonTiles = 0u;
    m_stats.visibleHorizonTiles = 0u;
    m_stats.activeCrossFades = 0u;
    m_stats.activeClusterGroups = 0u;
    m_stats.fineClustersResident = 0u;
    m_stats.activeDagNodes = 0u;
    m_stats.horizonDrawDistanceMeters = horizonEnabled
        ? (static_cast<double>(1u << m_config.horizonCascadeCount) * S * (static_cast<double>(m_config.horizonRingRadiusTiles) + 0.5))
        : (static_cast<double>(m_config.loadRadiusSectors) * S);

    const double halfFovRad = glm::radians(std::clamp(static_cast<double>(m_config.cameraFovDegrees), 5.0, 170.0)) * 0.5;
    const double projScale = (static_cast<double>(std::max(1.0f, m_config.viewportHeightPx)) * 0.5) / std::tan(halfFovRad);

    const bool vramAllowHiRes = !(hiResCap > 0ull && m_registry.getTrackedStreamingVramBytes() >= hiResCap);
    for (auto& [coord, entry] : m_sectors) {
        if (entry.stage == SectorStage::Generating) {
            m_stats.generatingSectors++;
            continue;
        }
        const bool allowHiRes = (chebyshevDistance(coord, camSector) <= m_config.highResTexRadiusSectors) && vramAllowHiRes;
        evaluateEntryResidency(entry, allowHiRes, frameIndex, retireTimeline, cameraWorldPos, projScale, deltaTimeSec);
        if (entry.stage == SectorStage::Resident) {
            m_stats.residentSectors++;
        } else {
            m_stats.streamingSectors++;
        }
        if (entry.highResPromoted) {
            m_stats.highResUpgradedSectors++;
        }
    }

    if (horizonEnabled) {
        for (auto& [tc, entry] : m_horizonTiles) {
            (void)tc;
            if (entry.stage == SectorStage::Generating) {
                continue;
            }
            evaluateEntryResidency(entry, false, frameIndex, retireTimeline, cameraWorldPos, projScale, deltaTimeSec);
            if (entry.stage == SectorStage::Resident) {
                m_stats.residentHorizonTiles++;
            }
        }

        // 6. Overlap-free, zero-hole atomic parent<->child quadtree visibility cut
        // Bottom-up pass: a parent can refine iff all 4 children exist and are Resident (or themselves refined).
        std::unordered_map<HorizonTileCoord, bool, HorizonTileCoordHash> canRefine;
        canRefine.reserve(m_horizonTiles.size());

        for (uint32_t lod = 1u; lod <= m_config.horizonCascadeCount; ++lod) {
            for (const auto& [tc, entry] : m_horizonTiles) {
                (void)entry;
                if (tc.lod != lod) {
                    continue;
                }
                bool allChildrenCovered = true;
                for (int32_t oz = 0; oz < 2 && allChildrenCovered; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const int32_t cx = tc.x * 2 + ox;
                        const int32_t cz = tc.z * 2 + oz;
                        if (lod == 1u) {
                            auto cit = m_sectors.find(SectorCoord{ cx, cz });
                            if (cit == m_sectors.end() || cit->second.stage != SectorStage::Resident) {
                                allChildrenCovered = false;
                                break;
                            }
                        } else {
                            const HorizonTileCoord childTc{ cx, cz, lod - 1u };
                            auto cit = m_horizonTiles.find(childTc);
                            if (cit == m_horizonTiles.end()) {
                                allChildrenCovered = false;
                                break;
                            }
                            const bool childReady = (cit->second.stage == SectorStage::Resident);
                            const bool childRefined = canRefine[childTc];
                            if (!childReady && !childRefined) {
                                allChildrenCovered = false;
                                break;
                            }
                        }
                    }
                }
                canRefine[tc] = allChildrenCovered;
            }
        }

        // Top-down pass: pick the finest contiguous level where no ancestor is already drawing.
        std::unordered_map<HorizonTileCoord, bool, HorizonTileCoordHash> ancestorDraws;
        ancestorDraws.reserve(m_horizonTiles.size());

        for (uint32_t lod = m_config.horizonCascadeCount; lod >= 1u; --lod) {
            for (auto& [tc, entry] : m_horizonTiles) {
                if (tc.lod != lod) {
                    continue;
                }
                const bool parentDraws = (lod < m_config.horizonCascadeCount)
                    ? ancestorDraws[HorizonTileCoord{ floorDivPow2(tc.x, 1u), floorDivPow2(tc.z, 1u), lod + 1u }]
                    : false;

                bool wantVisible = false;
                bool subtreeCoveredByAncestor = parentDraws;
                if (!parentDraws && !canRefine[tc] && entry.stage == SectorStage::Resident) {
                    wantVisible = true;
                    subtreeCoveredByAncestor = true;
                }
                ancestorDraws[tc] = subtreeCoveredByAncestor;
                if (!m_config.enableStochasticLodFade) {
                    applyEntryVisibilityMask(entry, wantVisible ? 0xFFu : 0x00u, true);
                    if (wantVisible) {
                        m_stats.visibleHorizonTiles++;
                    }
                }
            }
        }

        if (!m_config.enableStochasticLodFade) {
            m_activeFades.clear();
            for (auto& [coord, entry] : m_sectors) {
                const HorizonTileCoord parentTc{ floorDivPow2(coord.x, 1u), floorDivPow2(coord.z, 1u), 1u };
                const bool parentDraws = ancestorDraws[parentTc];
                const bool wantVisible = (!parentDraws && entry.stage == SectorStage::Resident);
                applyEntryVisibilityMask(entry, wantVisible ? 0xFFu : 0x00u, false);
            }
        } else {
            auto areDirectChildrenResident = [&](HorizonTileCoord ptc) -> bool {
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const int32_t cx = ptc.x * 2 + ox;
                        const int32_t cz = ptc.z * 2 + oz;
                        if (ptc.lod == 1u) {
                            auto cit = m_sectors.find(SectorCoord{ cx, cz });
                            if (cit == m_sectors.end() || cit->second.stage != SectorStage::Resident) {
                                return false;
                            }
                        } else {
                            auto cit = m_horizonTiles.find(HorizonTileCoord{ cx, cz, ptc.lod - 1u });
                            if (cit == m_horizonTiles.end() || cit->second.stage != SectorStage::Resident) {
                                return false;
                            }
                        }
                    }
                }
                return true;
            };

            const float fadeStep = std::clamp(deltaTimeSec, 0.001f, 0.1f) / std::max(0.05f, m_config.lodCrossFadeDurationSec);

            // Advance existing cross-fades & finalize completed transitions
            for (auto it = m_activeFades.begin(); it != m_activeFades.end();) {
                const HorizonTileCoord ptc = it->first;
                auto pit = m_horizonTiles.find(ptc);
                if (pit == m_horizonTiles.end() || pit->second.stage != SectorStage::Resident || !areDirectChildrenResident(ptc)) {
                    it = m_activeFades.erase(it);
                    continue;
                }
                it->second.progress += fadeStep;
                if (it->second.progress >= 1.0f) {
                    const uint32_t parentFinal = it->second.refining ? 0x00u : 0xFFu;
                    const uint32_t childFinal  = it->second.refining ? 0xFFu : 0x00u;
                    applyEntryVisibilityMask(pit->second, parentFinal, true);
                    for (int32_t oz = 0; oz < 2; ++oz) {
                        for (int32_t ox = 0; ox < 2; ++ox) {
                            const int32_t cx = ptc.x * 2 + ox;
                            const int32_t cz = ptc.z * 2 + oz;
                            if (ptc.lod == 1u) {
                                auto cit = m_sectors.find(SectorCoord{ cx, cz });
                                if (cit != m_sectors.end()) applyEntryVisibilityMask(cit->second, childFinal, false);
                            } else {
                                auto cit = m_horizonTiles.find(HorizonTileCoord{ cx, cz, ptc.lod - 1u });
                                if (cit != m_horizonTiles.end()) applyEntryVisibilityMask(cit->second, childFinal, false);
                            }
                        }
                    }
                    m_stats.crossFadesCompletedTotal++;
                    it = m_activeFades.erase(it);
                } else {
                    ++it;
                }
            }

            // Build busy sets so a tile never engages in two overlapping fades simultaneously
            std::unordered_set<HorizonTileCoord, HorizonTileCoordHash> busyHorizon;
            std::unordered_set<SectorCoord, SectorCoordHash> busySectors;
            auto markFadeBusy = [&](HorizonTileCoord ptc) {
                busyHorizon.insert(ptc);
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const int32_t cx = ptc.x * 2 + ox;
                        const int32_t cz = ptc.z * 2 + oz;
                        if (ptc.lod == 1u) {
                            busySectors.insert(SectorCoord{ cx, cz });
                        } else {
                            busyHorizon.insert(HorizonTileCoord{ cx, cz, ptc.lod - 1u });
                        }
                    }
                }
            };
            for (const auto& [ptc, _] : m_activeFades) {
                markFadeBusy(ptc);
            }

            // Detect new 1 <-> 4 transitions from target quadtree cut
            for (uint32_t lod = 1u; lod <= m_config.horizonCascadeCount; ++lod) {
                for (const auto& [tc, entry] : m_horizonTiles) {
                    if (tc.lod != lod || entry.stage != SectorStage::Resident || busyHorizon.contains(tc)) {
                        continue;
                    }
                    if (!areDirectChildrenResident(tc)) {
                        continue;
                    }
                    bool childBusy = false;
                    for (int32_t oz = 0; oz < 2 && !childBusy; ++oz) {
                        for (int32_t ox = 0; ox < 2; ++ox) {
                            const int32_t cx = tc.x * 2 + ox;
                            const int32_t cz = tc.z * 2 + oz;
                            if (lod == 1u) {
                                if (busySectors.contains(SectorCoord{ cx, cz })) { childBusy = true; break; }
                            } else {
                                if (busyHorizon.contains(HorizonTileCoord{ cx, cz, lod - 1u })) { childBusy = true; break; }
                            }
                        }
                    }
                    if (childBusy) {
                        continue;
                    }

                    const bool parentDraws = (lod < m_config.horizonCascadeCount)
                        ? ancestorDraws[HorizonTileCoord{ floorDivPow2(tc.x, 1u), floorDivPow2(tc.z, 1u), lod + 1u }]
                        : false;

                    // Case A: Start Refine Fade (P 0xFF -> 4 children 0x00)
                    if (!parentDraws && canRefine[tc] && entry.visibilityMask == 0xFFu) {
                        bool childrenAllHiddenSteady = true;
                        for (int32_t oz = 0; oz < 2 && childrenAllHiddenSteady; ++oz) {
                            for (int32_t ox = 0; ox < 2; ++ox) {
                                const int32_t cx = tc.x * 2 + ox;
                                const int32_t cz = tc.z * 2 + oz;
                                if (lod == 1u) {
                                    auto cit = m_sectors.find(SectorCoord{ cx, cz });
                                    if (cit == m_sectors.end() || cit->second.visibilityMask != 0u) {
                                        childrenAllHiddenSteady = false;
                                        break;
                                    }
                                } else {
                                    const HorizonTileCoord ctc{ cx, cz, lod - 1u };
                                    auto cit = m_horizonTiles.find(ctc);
                                    if (cit == m_horizonTiles.end() || cit->second.visibilityMask != 0u || canRefine[ctc]) {
                                        childrenAllHiddenSteady = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (childrenAllHiddenSteady) {
                            m_activeFades.emplace(tc, CrossFadeTransition{ true, 0.0f, hashHorizonCoord(tc) });
                            markFadeBusy(tc);
                            continue;
                        }
                    }

                    // Case B: Start Coarsen Fade (4 children 0xFF -> P 0x00)
                    if (!parentDraws && !canRefine[tc] && entry.visibilityMask == 0x00u) {
                        bool childrenAllVisibleSteady = true;
                        for (int32_t oz = 0; oz < 2 && childrenAllVisibleSteady; ++oz) {
                            for (int32_t ox = 0; ox < 2; ++ox) {
                                const int32_t cx = tc.x * 2 + ox;
                                const int32_t cz = tc.z * 2 + oz;
                                if (lod == 1u) {
                                    auto cit = m_sectors.find(SectorCoord{ cx, cz });
                                    if (cit == m_sectors.end() || cit->second.visibilityMask != 0xFFu) {
                                        childrenAllVisibleSteady = false;
                                        break;
                                    }
                                } else {
                                    auto cit = m_horizonTiles.find(HorizonTileCoord{ cx, cz, lod - 1u });
                                    if (cit == m_horizonTiles.end() || cit->second.visibilityMask != 0xFFu) {
                                        childrenAllVisibleSteady = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (childrenAllVisibleSteady) {
                            m_activeFades.emplace(tc, CrossFadeTransition{ false, 0.0f, hashHorizonCoord(tc) });
                            markFadeBusy(tc);
                        }
                    }
                }
            }

            // Apply complementary 6-bit stochastic masks to active fades
            std::unordered_set<HorizonTileCoord, HorizonTileCoordHash> fadeOwnedHorizon;
            std::unordered_set<SectorCoord, SectorCoordHash> fadeOwnedSectors;
            for (const auto& [ptc, fade] : m_activeFades) {
                uint32_t maskIn = 0u;
                uint32_t maskOut = 0u;
                computeComplementary6BitMasks(fade.progress, frameIndex, fade.seedHash, maskIn, maskOut);
                const uint32_t parentMask = fade.refining ? maskOut : maskIn;
                const uint32_t childMask  = fade.refining ? maskIn  : maskOut;

                auto pit = m_horizonTiles.find(ptc);
                if (pit != m_horizonTiles.end()) {
                    applyEntryVisibilityMask(pit->second, parentMask, false);
                    fadeOwnedHorizon.insert(ptc);
                }
                for (int32_t oz = 0; oz < 2; ++oz) {
                    for (int32_t ox = 0; ox < 2; ++ox) {
                        const int32_t cx = ptc.x * 2 + ox;
                        const int32_t cz = ptc.z * 2 + oz;
                        if (ptc.lod == 1u) {
                            const SectorCoord sc{ cx, cz };
                            auto cit = m_sectors.find(sc);
                            if (cit != m_sectors.end()) {
                                applyEntryVisibilityMask(cit->second, childMask, false);
                                fadeOwnedSectors.insert(sc);
                            }
                        } else {
                            const HorizonTileCoord ctc{ cx, cz, ptc.lod - 1u };
                            auto cit = m_horizonTiles.find(ctc);
                            if (cit != m_horizonTiles.end()) {
                                applyEntryVisibilityMask(cit->second, childMask, false);
                                fadeOwnedHorizon.insert(ctc);
                            }
                        }
                    }
                }
            }

            // Apply steady cut to all non-fading horizon tiles & sectors
            for (auto& [tc, entry] : m_horizonTiles) {
                if (!fadeOwnedHorizon.contains(tc)) {
                    const bool parentDraws = (tc.lod < m_config.horizonCascadeCount)
                        ? ancestorDraws[HorizonTileCoord{ floorDivPow2(tc.x, 1u), floorDivPow2(tc.z, 1u), tc.lod + 1u }]
                        : false;
                    const bool wantVisible = (!parentDraws && !canRefine[tc] && entry.stage == SectorStage::Resident);
                    applyEntryVisibilityMask(entry, wantVisible ? 0xFFu : 0x00u, true);
                }
                if (entry.visible) {
                    m_stats.visibleHorizonTiles++;
                }
            }
            for (auto& [coord, entry] : m_sectors) {
                if (!fadeOwnedSectors.contains(coord)) {
                    const HorizonTileCoord parentTc{ floorDivPow2(coord.x, 1u), floorDivPow2(coord.z, 1u), 1u };
                    const bool parentDraws = ancestorDraws[parentTc];
                    const bool wantVisible = (!parentDraws && entry.stage == SectorStage::Resident);
                    applyEntryVisibilityMask(entry, wantVisible ? 0xFFu : 0x00u, false);
                }
            }
            m_stats.activeCrossFades += static_cast<uint32_t>(m_activeFades.size());
        }
    }

    m_stats.detailCellBlasCount = 0u;
    m_stats.proxyCellBlasCount = 0u;
    m_stats.forestGroveInstances = 0u;
    m_stats.visibleTrees = 0u;
    m_stats.lod0KeepRadiusMeters = (static_cast<float>(m_config.loadRadiusSectors) + 0.5f) * static_cast<float>(S);
    float maxLod0Span = 0.0f;
    float maxAnySpan = 0.0f;
    float maxFeatR = 0.0f;
    float maxDiscrepancy = 0.0f;
    double minDetailDistSq = 1e30;
    double maxDetailDistSq = 0.0;
    bool sawDetailEntry = false;

    auto tallyVisibleTrees = [&](const SectorEntry& entry) noexcept {
        if (!entry.visible || entry.visibilityMask == 0u || entry.stage != SectorStage::Resident) {
            return;
        }
        m_stats.detailCellBlasCount += entry.detailCellMeshes;
        m_stats.proxyCellBlasCount += entry.proxyCellMeshes;
        m_stats.visibleTrees += static_cast<uint64_t>(entry.heroTreePositions.size());
        m_stats.forestGroveInstances += static_cast<uint32_t>(entry.sharedMeshInstances.size());
        for (const SharedMeshInstRuntime& sm : entry.sharedMeshInstances) {
            m_stats.visibleTrees += static_cast<uint64_t>(sm.treeCount);
        }
        for (const MergedTreeSubclusterBounds& tc : entry.mergedTreeClusters) {
            m_stats.visibleTrees += static_cast<uint64_t>(tc.treeCount);
        }
        maxDiscrepancy = std::max(maxDiscrepancy, entry.maxProxyDiscrepancy);
        if (entry.hasDetailOnly) {
            if (entry.lod == 0u) {
                sawDetailEntry = true;
                maxLod0Span = std::max(maxLod0Span, entry.maxDetailOccluderSpan);
                maxFeatR = std::max(maxFeatR, entry.maxDetailFeatureRadius);
                const glm::dvec3 clamped = glm::clamp(cameraWorldPos, entry.detailOnlyAabbMin, entry.detailOnlyAabbMax);
                const glm::dvec3 nearDelta = cameraWorldPos - clamped;
                minDetailDistSq = std::min(minDetailDistSq, glm::dot(nearDelta, nearDelta));
            }
            if (entry.lod <= 1u) {
                maxAnySpan = std::max(maxAnySpan, entry.maxDetailOccluderSpan);
                const glm::dvec3 farCorner(
                    (std::abs(cameraWorldPos.x - entry.detailOnlyAabbMin.x) > std::abs(cameraWorldPos.x - entry.detailOnlyAabbMax.x))
                        ? entry.detailOnlyAabbMin.x : entry.detailOnlyAabbMax.x,
                    (std::abs(cameraWorldPos.y - entry.detailOnlyAabbMin.y) > std::abs(cameraWorldPos.y - entry.detailOnlyAabbMax.y))
                        ? entry.detailOnlyAabbMin.y : entry.detailOnlyAabbMax.y,
                    (std::abs(cameraWorldPos.z - entry.detailOnlyAabbMin.z) > std::abs(cameraWorldPos.z - entry.detailOnlyAabbMax.z))
                        ? entry.detailOnlyAabbMin.z : entry.detailOnlyAabbMax.z);
                const glm::dvec3 farDelta = cameraWorldPos - farCorner;
                maxDetailDistSq = std::max(maxDetailDistSq, glm::dot(farDelta, farDelta));
            }
        }
    };
    for (const auto& [coord, entry] : m_sectors) {
        (void)coord;
        tallyVisibleTrees(entry);
    }
    for (const auto& [tc, entry] : m_horizonTiles) {
        (void)tc;
        tallyVisibleTrees(entry);
    }

    m_stats.detailOccluderSpanMeters = (maxLod0Span > 0.0f) ? maxLod0Span : maxAnySpan;
    m_stats.detailFeatureRadiusMeters = maxFeatR;
    m_stats.proxyOverlapMarginMeters = maxDiscrepancy;
    m_stats.cameraClearanceToDetailMeters = sawDetailEntry ? static_cast<float>(std::sqrt(std::max(0.0, minDetailDistSq))) : 0.0f;
    m_stats.maxDetailResidentRadiusMeters = sawDetailEntry ? static_cast<float>(std::sqrt(std::max(0.0, maxDetailDistSq))) : m_stats.lod0KeepRadiusMeters;

    m_stats.currentCameraSector = camSector;
    m_stats.currentWorldOrigin = m_registry.getWorldOrigin();
}

} // namespace pathways
