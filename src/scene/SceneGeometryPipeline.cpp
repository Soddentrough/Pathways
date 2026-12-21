#include "scene/SceneGeometryPipeline.hpp"
#include "vulkan/TransferManager.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace pathways {

SceneGeometryPipeline::SceneGeometryPipeline(
    VkDevice device,
    VkQueue queue,
    VmaAllocator allocator,
    VkCommandPool commandPool,
    TransferManager* transferManager
) : m_device(device),
    m_queue(queue),
    m_allocator(allocator),
    m_commandPool(commandPool),
    m_transferManager(transferManager)
{
}

void SceneGeometryPipeline::updateSceneTransparency(
    const std::vector<MaterialGPU>& materials,
    bool& outHasNonOpaque,
    bool& outHasAlphaMask
) {
    bool unusedAlphaShadow = false;
    updateSceneTransparency(materials, outHasNonOpaque, outHasAlphaMask, unusedAlphaShadow);
}

void SceneGeometryPipeline::updateSceneTransparency(
    const std::vector<MaterialGPU>& materials,
    bool& outHasNonOpaque,
    bool& outHasAlphaMask,
    bool& outHasAlphaShadow
) {
    outHasNonOpaque = false;
    outHasAlphaMask = false;
    outHasAlphaShadow = false;
    for (const auto& mat : materials) {
        if (mat.alphaMode != ALPHA_MODE_OPAQUE) {
            outHasAlphaShadow = true;
            outHasNonOpaque = true;
            if (mat.alphaMode == ALPHA_MODE_MASK) {
                outHasAlphaMask = true;
            }
        } else if (mat.transmission > 0.05f || mat.type == MATERIAL_DIELECTRIC) {
            outHasNonOpaque = true;
        }
    }
}

void SceneGeometryPipeline::partitionSceneGeometry(SceneData& sceneData, uint32_t& outNumOpaqueTriangles, bool splitAlphaClusters) {
    outNumOpaqueTriangles = 0;
    sceneData.numOpaqueTriangles = 0;
    sceneData.numSolidNonOpaqueTriangles = 0;
    sceneData.alphaClusterRanges.clear();

    bool anyNonOpaqueMat = false;
    bool anyAlphaMat = false;
    bool anyDielectricMat = false;
    for (const auto& mat : sceneData.materials) {
        if (mat.alphaMode != ALPHA_MODE_OPAQUE) {
            anyNonOpaqueMat = true;
            anyAlphaMat = true;
        }
        if (mat.transmission > 0.05f || mat.type == MATERIAL_DIELECTRIC) {
            anyNonOpaqueMat = true;
            anyDielectricMat = true;
        }
    }

    if (!sceneData.triangles.empty()) {
        auto isOpaqueTriangle = [&sceneData](const TriangleGPU& tri) {
        if (tri.materialId >= sceneData.materials.size()) {
            return true;
        }
        const auto& mat = sceneData.materials[tri.materialId];
        return (mat.alphaMode == ALPHA_MODE_OPAQUE && mat.transmission <= 0.05f && mat.type != MATERIAL_DIELECTRIC);
    };

    if (!sceneData.blasRanges.empty()) {
        uint32_t totalOpaque = 0;
        for (auto& range : sceneData.blasRanges) {
            if (range.firstTriangle + range.triangleCount <= sceneData.triangles.size()) {
                if (!anyNonOpaqueMat) {
                    range.numOpaqueTriangles = range.triangleCount;
                } else {
                    auto rangeBegin = sceneData.triangles.begin() + range.firstTriangle;
                    auto rangeEnd = rangeBegin + range.triangleCount;
                    auto it = std::stable_partition(rangeBegin, rangeEnd, isOpaqueTriangle);
                    range.numOpaqueTriangles = static_cast<uint32_t>(std::distance(rangeBegin, it));
                }
                totalOpaque += range.numOpaqueTriangles;
            }
        }
        for (size_t i = 0; i < sceneData.instances.size(); ++i) {
            uint32_t bIdx = sceneData.instances[i].blasIndex;
            if (bIdx < sceneData.blasRanges.size() && i < sceneData.instanceData.size()) {
                sceneData.instanceData[i].firstTriangle = sceneData.blasRanges[bIdx].firstTriangle;
                sceneData.instanceData[i].numOpaqueTriangles = sceneData.blasRanges[bIdx].numOpaqueTriangles;
                sceneData.instanceData[i].transform = sceneData.instances[i].transform;
                sceneData.instanceData[i].invTransform = sceneData.instances[i].transform;
            }
        }
        outNumOpaqueTriangles = totalOpaque;
        sceneData.numOpaqueTriangles = totalOpaque;
        Logger::info("Geometry Partitioning: {} Opaque triangles, {} Non-Opaque triangles (Total: {})",
                     outNumOpaqueTriangles, sceneData.triangles.size() - outNumOpaqueTriangles, sceneData.triangles.size());
    } else {
        if (!anyNonOpaqueMat) {
            outNumOpaqueTriangles = static_cast<uint32_t>(sceneData.triangles.size());
            sceneData.numOpaqueTriangles = outNumOpaqueTriangles;
            sceneData.numSolidNonOpaqueTriangles = 0;
            Logger::info("Geometry Partitioning: {} Opaque, 0 Solid Non-Opaque, 0 Alpha Non-Opaque triangles (Total: {})",
                         outNumOpaqueTriangles, sceneData.triangles.size());
        } else {
            auto it = std::stable_partition(sceneData.triangles.begin(), sceneData.triangles.end(), isOpaqueTriangle);
            outNumOpaqueTriangles = static_cast<uint32_t>(std::distance(sceneData.triangles.begin(), it));
            sceneData.numOpaqueTriangles = outNumOpaqueTriangles;

            uint32_t numAlphaNonOpaque = 0;
            if (!anyAlphaMat) {
                sceneData.numSolidNonOpaqueTriangles = static_cast<uint32_t>(std::distance(it, sceneData.triangles.end()));
            } else {
                auto isSolidNonOpaqueTriangle = [&sceneData](const TriangleGPU& tri) {
                    if (tri.materialId >= sceneData.materials.size()) {
                        return true;
                    }
                    return sceneData.materials[tri.materialId].alphaMode == ALPHA_MODE_OPAQUE;
                };
                auto itSolid = std::stable_partition(it, sceneData.triangles.end(), isSolidNonOpaqueTriangle);
                sceneData.numSolidNonOpaqueTriangles = static_cast<uint32_t>(std::distance(it, itSolid));
                numAlphaNonOpaque = static_cast<uint32_t>(std::distance(itSolid, sceneData.triangles.end()));

                // Spatially partition legacy non-opaque (ALPHA_MODE_BLEND and ALPHA_MODE_MASK) triangles
                // into localized 3D Morton BLAS clusters instead of one scene-spanning non-opaque BLAS.
                if (numAlphaNonOpaque > 0u) {
                    auto expandBits10 = [](uint32_t v) noexcept -> uint32_t {
                        v = (v * 0x00010001u) & 0xFF0000FFu;
                        v = (v * 0x00000101u) & 0x0F00F00Fu;
                        v = (v * 0x00000011u) & 0xC30C30C3u;
                        v = (v * 0x00000005u) & 0x49249249u;
                        return v;
                    };
                    auto estimateMaterialCoverage = [&sceneData](uint32_t matId) noexcept -> float {
                        if (matId >= sceneData.materials.size()) return 1.0f;
                        const MaterialGPU& m = sceneData.materials[matId];
                        float cov = std::clamp(m.albedo.a, 0.05f, 1.0f);
                        if (m.albedoTex > 0u && m.albedoTex <= sceneData.textures.size()) {
                            const TextureData& td = sceneData.textures[m.albedoTex - 1u];
                            cov = td.alphaCoverage;
                            if (m.alphaMode == ALPHA_MODE_MASK && m.alphaCutoff > 0.0f && std::abs(m.alphaCutoff - 0.5f) > 0.05f) {
                                // Smoothly adjust coverage estimate when material alphaCutoff differs from 0.5
                                cov = std::clamp(cov + 0.5f * (0.5f - m.alphaCutoff), 0.05f, 0.98f);
                            }
                        } else if (m.alphaMode == ALPHA_MODE_MASK) {
                            cov = std::clamp(1.0f - m.alphaCutoff, 0.05f, 0.98f);
                        }
                        return std::clamp(cov, 0.05f, 0.98f);
                    };

                    auto isBlendTriangle = [&sceneData](const TriangleGPU& tri) noexcept -> bool {
                        if (tri.materialId >= sceneData.materials.size()) return false;
                        return sceneData.materials[tri.materialId].alphaMode != ALPHA_MODE_MASK;
                    };
                    auto itMask = std::stable_partition(itSolid, sceneData.triangles.end(), isBlendTriangle);

                    const uint32_t alphaBaseIdx = outNumOpaqueTriangles + sceneData.numSolidNonOpaqueTriangles;
                    const uint32_t blendCount = static_cast<uint32_t>(std::distance(itSolid, itMask));
                    const uint32_t maskCount  = static_cast<uint32_t>(std::distance(itMask, sceneData.triangles.end()));

                    auto buildSpatialGridClusters = [&](uint32_t subFirst, uint32_t subCount, bool isMaskMode) {
                        if (subCount == 0u) return;

                        struct AlphaTriItem {
                            uint32_t relIdx;
                            uint32_t cellId;
                            uint32_t morton;
                            uint32_t matId;
                            glm::vec3 bMin;
                            glm::vec3 bMax;
                            glm::vec3 centroid;
                            float triRadius;
                            float coverage;
                        };
                        std::vector<AlphaTriItem> items(subCount);
                        glm::vec3 cMin(1e30f), cMax(-1e30f);
                        for (uint32_t k = 0u; k < subCount; ++k) {
                            const TriangleGPU& t = sceneData.triangles[subFirst + k];
                            const glm::vec3 p0(t.v0.position);
                            const glm::vec3 p1(t.v1.position);
                            const glm::vec3 p2(t.v2.position);
                            const float area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
                            items[k].relIdx = k;
                            items[k].matId = t.materialId;
                            items[k].bMin = glm::min(p0, glm::min(p1, p2));
                            items[k].bMax = glm::max(p0, glm::max(p1, p2));
                            items[k].centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
                            items[k].triRadius = std::max(1e-4f, std::sqrt(std::max(area, 0.0f) * 0.318309886f));
                            items[k].coverage = estimateMaterialCoverage(t.materialId);
                            cMin = glm::min(cMin, items[k].centroid);
                            cMax = glm::max(cMax, items[k].centroid);
                        }

                        // Always 3D-Morton + materialId sort triangles within ALPHA_MODE_BLEND and ALPHA_MODE_MASK
                        // for intra-BLAS H-PLOC leaf coherence and bindless texture cache locality.
                        // Only split into 4x2x4 spatial grid BLASes when splitAlphaClusters (--alpha-far-stochastic)
                        // is active, preserving full single-BLAS H-PLOC spatial splits by default.
                        const glm::vec3 span = glm::max(cMax - cMin, glm::vec3(1e-4f));
                        const uint32_t gxDim = splitAlphaClusters ? ((subCount >= 1024u && span.x > 4.0f) ? 4u : ((subCount >= 256u && span.x > 2.0f) ? 2u : 1u)) : 1u;
                        const uint32_t gyDim = splitAlphaClusters ? ((subCount >= 2048u && span.y > 4.0f) ? 2u : 1u) : 1u;
                        const uint32_t gzDim = splitAlphaClusters ? ((subCount >= 1024u && span.z > 4.0f) ? 4u : ((subCount >= 256u && span.z > 2.0f) ? 2u : 1u)) : 1u;
                        const uint32_t numCells = gxDim * gyDim * gzDim;
                        const glm::vec3 invSpan = 1.0f / span;

                        std::vector<uint32_t> cellCounts(numCells, 0u);
                        std::vector<glm::vec3> cellCenters(numCells, glm::vec3(0.0f));
                        for (uint32_t k = 0u; k < subCount; ++k) {
                            const glm::vec3 u = glm::clamp((items[k].centroid - cMin) * invSpan, glm::vec3(0.0f), glm::vec3(0.99999f));
                            const uint32_t cx = static_cast<uint32_t>(u.x * static_cast<float>(gxDim));
                            const uint32_t cy = static_cast<uint32_t>(u.y * static_cast<float>(gyDim));
                            const uint32_t cz = static_cast<uint32_t>(u.z * static_cast<float>(gzDim));
                            const uint32_t cid = (cz * gyDim + cy) * gxDim + cx;
                            items[k].cellId = cid;
                            items[k].morton = expandBits10(static_cast<uint32_t>(u.x * 1023.0f)) |
                                              (expandBits10(static_cast<uint32_t>(u.y * 1023.0f)) << 1u) |
                                              (expandBits10(static_cast<uint32_t>(u.z * 1023.0f)) << 2u);
                            cellCounts[cid]++;
                            cellCenters[cid] += items[k].centroid;
                        }
                        for (uint32_t c = 0u; c < numCells; ++c) {
                            if (cellCounts[c] > 0u) {
                                cellCenters[c] /= static_cast<float>(cellCounts[c]);
                            }
                        }

                        // Merge sparse cells (< 64 triangles) into nearest populated cell >= 64 triangles
                        constexpr uint32_t kMinCellTris = 64u;
                        std::vector<uint32_t> remapCell(numCells);
                        for (uint32_t c = 0u; c < numCells; ++c) remapCell[c] = c;
                        for (uint32_t c = 0u; c < numCells; ++c) {
                            if (cellCounts[c] == 0u || cellCounts[c] >= kMinCellTris) continue;
                            uint32_t bestDst = c;
                            float bestDistSq = 1e30f;
                            for (uint32_t d = 0u; d < numCells; ++d) {
                                if (d == c || cellCounts[d] < kMinCellTris) continue;
                                const glm::vec3 diff = cellCenters[c] - cellCenters[d];
                                const float d2 = glm::dot(diff, diff);
                                if (d2 < bestDistSq) {
                                    bestDistSq = d2;
                                    bestDst = d;
                                }
                            }
                            if (bestDst == c) {
                                // Fallback: merge into largest non-empty cell
                                uint32_t bestCnt = cellCounts[c];
                                for (uint32_t d = 0u; d < numCells; ++d) {
                                    if (cellCounts[d] > bestCnt) {
                                        bestCnt = cellCounts[d];
                                        bestDst = d;
                                    }
                                }
                            }
                            remapCell[c] = bestDst;
                        }
                        for (uint32_t k = 0u; k < subCount; ++k) {
                            items[k].cellId = remapCell[items[k].cellId];
                        }

                        std::sort(items.begin(), items.end(), [](const AlphaTriItem& a, const AlphaTriItem& b) noexcept {
                            if (a.cellId != b.cellId) return a.cellId < b.cellId;
                            if (a.morton != b.morton) return a.morton < b.morton;
                            if (a.matId != b.matId) return a.matId < b.matId;
                            return a.relIdx < b.relIdx;
                        });

                        uint32_t start = 0u;
                        while (start < subCount) {
                            const uint32_t cid = items[start].cellId;
                            uint32_t end = start + 1u;
                            while (end < subCount && items[end].cellId == cid) {
                                ++end;
                            }
                            glm::vec3 lbMin(1e30f), lbMax(-1e30f);
                            double sumTriR = 0.0;
                            double sumCov = 0.0;
                            for (uint32_t i = start; i < end; ++i) {
                                lbMin = glm::min(lbMin, items[i].bMin);
                                lbMax = glm::max(lbMax, items[i].bMax);
                                sumTriR += static_cast<double>(items[i].triRadius);
                                sumCov += static_cast<double>(items[i].coverage);
                            }
                            const uint32_t cnt = end - start;
                            SceneData::AlphaClusterRange cr{};
                            cr.firstTriangle = subFirst + start;
                            cr.triangleCount = cnt;
                            cr.boundsCenter = 0.5f * (lbMin + lbMax);
                            cr.boundsRadius = std::max(1e-3f, 0.5f * glm::length(lbMax - lbMin));
                            cr.meanTriRadius = static_cast<float>(sumTriR / static_cast<double>(cnt));
                            cr.meanCoverage = std::clamp(static_cast<float>(sumCov / static_cast<double>(cnt)), 0.05f, 0.98f);
                            cr.isAlphaMask = isMaskMode;
                            sceneData.alphaClusterRanges.push_back(cr);
                            start = end;
                        }

                        std::vector<TriangleGPU> sortedTris(subCount);
                        for (uint32_t k = 0u; k < subCount; ++k) {
                            sortedTris[k] = std::move(sceneData.triangles[subFirst + items[k].relIdx]);
                        }
                        for (uint32_t k = 0u; k < subCount; ++k) {
                            sceneData.triangles[subFirst + k] = std::move(sortedTris[k]);
                        }
                    };

                    buildSpatialGridClusters(alphaBaseIdx, blendCount, /*isMaskMode=*/false);
                    buildSpatialGridClusters(alphaBaseIdx + blendCount, maskCount, /*isMaskMode=*/true);
                }
            }

            Logger::info("Geometry Partitioning: {} Opaque, {} Solid Non-Opaque, {} Alpha Non-Opaque triangles across {} spatial clusters (Total: {})",
                         outNumOpaqueTriangles, sceneData.numSolidNonOpaqueTriangles, numAlphaNonOpaque,
                         sceneData.alphaClusterRanges.size(), sceneData.triangles.size());
        }
    }
    }

    // Compute Dielectric Target Bounding Box for Caustic Photon Injection
    if (!anyDielectricMat) {
        return;
    }
    if (sceneData.instances.empty() && sceneData.hasDielectrics) {
        return;
    }
    bool foundDielectric = false;
    glm::vec3 dMin(1e30f);
    glm::vec3 dMax(-1e30f);

    auto isDielectricMat = [&sceneData](uint32_t matId) {
        if (matId >= sceneData.materials.size()) return false;
        const auto& mat = sceneData.materials[matId];
        return (mat.type == MATERIAL_DIELECTRIC || mat.transmission > 0.05f);
    };

    if (!sceneData.instances.empty() && !sceneData.blasRanges.empty()) {
        std::vector<glm::vec3> blasDielectricMin(sceneData.blasRanges.size(), glm::vec3(1e30f));
        std::vector<glm::vec3> blasDielectricMax(sceneData.blasRanges.size(), glm::vec3(-1e30f));
        std::vector<bool> blasHasDielectric(sceneData.blasRanges.size(), false);

        for (size_t b = 0; b < sceneData.blasRanges.size(); ++b) {
            const auto& range = sceneData.blasRanges[b];
            for (uint32_t t = 0; t < range.triangleCount; ++t) {
                uint32_t triIdx = range.firstTriangle + t;
                if (triIdx < sceneData.triangles.size()) {
                    const auto& tri = sceneData.triangles[triIdx];
                    if (isDielectricMat(tri.materialId)) {
                        blasHasDielectric[b] = true;
                        blasDielectricMin[b] = glm::min(blasDielectricMin[b], glm::vec3(tri.v0.position));
                        blasDielectricMin[b] = glm::min(blasDielectricMin[b], glm::vec3(tri.v1.position));
                        blasDielectricMin[b] = glm::min(blasDielectricMin[b], glm::vec3(tri.v2.position));
                        blasDielectricMax[b] = glm::max(blasDielectricMax[b], glm::vec3(tri.v0.position));
                        blasDielectricMax[b] = glm::max(blasDielectricMax[b], glm::vec3(tri.v1.position));
                        blasDielectricMax[b] = glm::max(blasDielectricMax[b], glm::vec3(tri.v2.position));
                    }
                }
            }
        }

        for (const auto& inst : sceneData.instances) {
            if (inst.blasIndex < sceneData.blasRanges.size() && blasHasDielectric[inst.blasIndex]) {
                foundDielectric = true;
                const glm::vec3& lMin = blasDielectricMin[inst.blasIndex];
                const glm::vec3& lMax = blasDielectricMax[inst.blasIndex];
                for (int c = 0; c < 8; ++c) {
                    glm::vec3 corner(
                        (c & 1) ? lMax.x : lMin.x,
                        (c & 2) ? lMax.y : lMin.y,
                        (c & 4) ? lMax.z : lMin.z
                    );
                    glm::vec3 wCorner = glm::vec3(inst.transform * glm::vec4(corner, 1.0f));
                    dMin = glm::min(dMin, wCorner);
                    dMax = glm::max(dMax, wCorner);
                }
            }
        }
    } else {
        for (const auto& tri : sceneData.triangles) {
            if (isDielectricMat(tri.materialId)) {
                foundDielectric = true;
                glm::vec3 p0(tri.v0.position);
                glm::vec3 p1(tri.v1.position);
                glm::vec3 p2(tri.v2.position);
                dMin = glm::min(dMin, glm::min(p0, glm::min(p1, p2)));
                dMax = glm::max(dMax, glm::max(p0, glm::max(p1, p2)));
            }
        }
    }

    if (foundDielectric) {
        sceneData.hasDielectrics = true;
        sceneData.dielectricBoundsMin = dMin;
        sceneData.dielectricBoundsMax = dMax;
        Logger::info("Dielectric Caustic Target Bounding Box: [({:.3f}, {:.3f}, {:.3f}) to ({:.3f}, {:.3f}, {:.3f})]",
                     dMin.x, dMin.y, dMin.z, dMax.x, dMax.y, dMax.z);
    }
}

void SceneGeometryPipeline::clusterInstancesToMacroBlas(SceneData& scene, const Config& config) {
    if (!config.enable_macro_blas || scene.instances.size() <= 16 || scene.blasRanges.empty()) {
        return;
    }

    const uint32_t origInstanceCount = static_cast<uint32_t>(scene.instances.size());
    const uint32_t origBlasCount = static_cast<uint32_t>(scene.blasRanges.size());

    // Identify dynamic/animated instances that must remain individual TLAS entries
    std::vector<bool> isDynamicInst(origInstanceCount, false);
    uint32_t dynamicCount = 0;
    auto markDynamic = [&](uint32_t idx) {
        if (idx < origInstanceCount && !isDynamicInst[idx]) {
            isDynamicInst[idx] = true;
            ++dynamicCount;
        }
    };
    for (const auto& anim : scene.animatedInstances) {
        markDynamic(anim.instanceIndex);
    }
    markDynamic(scene.coasterRiderCartInst);
    markDynamic(scene.coasterLeadCart1Inst);
    markDynamic(scene.coasterLeadCart2Inst);

    // 1. Calculate local bounding boxes and use counts for all prototype BLASes
    struct ProtoBounds {
        glm::vec3 minBound{ 1e30f };
        glm::vec3 maxBound{ -1e30f };
        bool hasAlphaCutout = false;
        uint32_t useCount = 0;
    };
    std::vector<ProtoBounds> protoBounds(scene.blasRanges.size());
    for (size_t b = 0; b < scene.blasRanges.size(); ++b) {
        const auto& range = scene.blasRanges[b];
        for (uint32_t t = 0; t < range.triangleCount; ++t) {
            uint32_t triIdx = range.firstTriangle + t;
            if (triIdx < scene.triangles.size()) {
                const auto& tri = scene.triangles[triIdx];
                protoBounds[b].minBound = glm::min(protoBounds[b].minBound, glm::vec3(tri.v0.position));
                protoBounds[b].minBound = glm::min(protoBounds[b].minBound, glm::vec3(tri.v1.position));
                protoBounds[b].minBound = glm::min(protoBounds[b].minBound, glm::vec3(tri.v2.position));
                protoBounds[b].maxBound = glm::max(protoBounds[b].maxBound, glm::vec3(tri.v0.position));
                protoBounds[b].maxBound = glm::max(protoBounds[b].maxBound, glm::vec3(tri.v1.position));
                protoBounds[b].maxBound = glm::max(protoBounds[b].maxBound, glm::vec3(tri.v2.position));
                if (tri.materialId < scene.materials.size() &&
                    scene.materials[tri.materialId].alphaMode != ALPHA_MODE_OPAQUE) {
                    protoBounds[b].hasAlphaCutout = true;
                }
            }
        }
    }
    for (const auto& inst : scene.instances) {
        if (inst.blasIndex < protoBounds.size()) {
            protoBounds[inst.blasIndex].useCount++;
        }
    }

    auto calcSurfaceArea = [](const glm::vec3& bMin, const glm::vec3& bMax) -> float {
        glm::vec3 d = glm::max(bMax - bMin, glm::vec3(0.0f));
        return 2.0f * (d.x * d.y + d.y * d.z + d.z * d.x);
    };

    // 2. Compute tight world-space AABBs, centers, and SAH surface area for all instances
    struct InstInfo {
        uint32_t origIdx;
        uint32_t bIdx;
        glm::vec3 worldMin;
        glm::vec3 worldMax;
        glm::vec3 worldCenter;
        float surfaceArea;
        uint32_t triCount;
        uint64_t singletonExtraCost;
        bool hasAlphaCutout;
        bool isDynamic;
    };
    std::vector<InstInfo> instInfos;
    instInfos.reserve(scene.instances.size());
    glm::vec3 fullSceneMin{ 1e30f };
    glm::vec3 fullSceneMax{ -1e30f };
    uint32_t staticInstCount = 0;

    for (uint32_t i = 0; i < scene.instances.size(); ++i) {
        const auto& inst = scene.instances[i];
        if (inst.blasIndex >= scene.blasRanges.size()) continue;
        const auto& pb = protoBounds[inst.blasIndex];
        glm::vec3 wMin(1e30f);
        glm::vec3 wMax(-1e30f);
        if (pb.minBound.x <= pb.maxBound.x) {
            for (int c = 0; c < 8; ++c) {
                glm::vec3 corner(
                    (c & 1) ? pb.maxBound.x : pb.minBound.x,
                    (c & 2) ? pb.maxBound.y : pb.minBound.y,
                    (c & 4) ? pb.maxBound.z : pb.minBound.z
                );
                glm::vec3 wc = glm::vec3(inst.transform * glm::vec4(corner, 1.0f));
                wMin = glm::min(wMin, wc);
                wMax = glm::max(wMax, wc);
            }
        } else {
            wMin = glm::vec3(inst.transform[3]);
            wMax = wMin;
        }
        glm::vec3 worldCenter = (wMin + wMax) * 0.5f;
        float sa = calcSurfaceArea(wMin, wMax);

        bool instHasAlpha = pb.hasAlphaCutout;
        uint32_t matOffset = (i < scene.instanceData.size()) ? scene.instanceData[i].materialOffset : 0;
        if (matOffset != 0) {
            instHasAlpha = false;
            const auto& range = scene.blasRanges[inst.blasIndex];
            for (uint32_t t = 0; t < range.triangleCount; ++t) {
                uint32_t triIdx = range.firstTriangle + t;
                if (triIdx < scene.triangles.size()) {
                    uint32_t matId = scene.triangles[triIdx].materialId + matOffset;
                    if (matId < scene.materials.size() &&
                        scene.materials[matId].alphaMode != ALPHA_MODE_OPAQUE) {
                        instHasAlpha = true;
                        break;
                    }
                }
            }
        }

        const bool isDyn = isDynamicInst[i];
        uint32_t triCount = scene.blasRanges[inst.blasIndex].triangleCount;
        // Single-use prototypes already consume their triangles once; only multi-use prototypes add expansion cost
        uint64_t extraCost = (pb.useCount > 1u) ? static_cast<uint64_t>(triCount) : 0ull;
        instInfos.push_back({ i, inst.blasIndex, wMin, wMax, worldCenter, sa, triCount, extraCost, instHasAlpha, isDyn });

        fullSceneMin = glm::min(fullSceneMin, wMin);
        fullSceneMax = glm::max(fullSceneMax, wMax);
        if (!isDyn) {
            ++staticInstCount;
        }
    }

    if (instInfos.empty() || staticInstCount <= 1) return;

    // 3. Filter eligible static instances vs unmerged guards (dynamic + large multi-instanced structures)
    const uint64_t maxMacroTrisBudget = static_cast<uint64_t>(config.macro_blas_max_tris);
    const uint32_t maxTrisPerMacroBlas = 65536u;
    const uint32_t maxClusterInsts = std::max(2u, config.macro_blas_target_cluster);

    std::vector<uint32_t> unmergedInstIndices;
    std::vector<uint32_t> unmergedGuardIndices;
    std::vector<uint32_t> eligibleByAlpha[2];

    for (uint32_t k = 0; k < static_cast<uint32_t>(instInfos.size()); ++k) {
        const auto& info = instInfos[k];
        const bool tooLargeForInstancedCopy = (protoBounds[info.bIdx].useCount > 1u && info.triCount > config.macro_blas_max_prop_tris);
        if (info.isDynamic || info.triCount == 0 || info.triCount > maxTrisPerMacroBlas || tooLargeForInstancedCopy) {
            unmergedInstIndices.push_back(k);
            unmergedGuardIndices.push_back(k);
        } else {
            eligibleByAlpha[info.hasAlphaCutout ? 1 : 0].push_back(k);
        }
    }

    if (eligibleByAlpha[0].size() <= 1 && eligibleByAlpha[1].size() <= 1) {
        return;
    }

    // 4. Build O(1) 3D spatial grid over unmerged guard AABBs to forbid merges that newly enclose
    //    or overlap dynamic or large unmerged instances.
    constexpr uint32_t kGuardGridX = 16u;
    constexpr uint32_t kGuardGridY = 8u;
    constexpr uint32_t kGuardGridZ = 16u;
    const glm::vec3 guardSpan = glm::max(fullSceneMax - fullSceneMin, glm::vec3(1e-3f));
    const glm::vec3 invGuardSpan = 1.0f / guardSpan;
    std::vector<std::vector<uint32_t>> guardGrid(kGuardGridX * kGuardGridY * kGuardGridZ);
    std::vector<uint32_t> hugeGuardIndices;

    auto mapToCell = [&](const glm::vec3& p, uint32_t& gx, uint32_t& gy, uint32_t& gz) {
        glm::vec3 u = glm::clamp((p - fullSceneMin) * invGuardSpan, glm::vec3(0.0f), glm::vec3(0.99999f));
        gx = static_cast<uint32_t>(u.x * static_cast<float>(kGuardGridX));
        gy = static_cast<uint32_t>(u.y * static_cast<float>(kGuardGridY));
        gz = static_cast<uint32_t>(u.z * static_cast<float>(kGuardGridZ));
    };

    for (uint32_t gIdx = 0; gIdx < static_cast<uint32_t>(unmergedGuardIndices.size()); ++gIdx) {
        const auto& gInfo = instInfos[unmergedGuardIndices[gIdx]];
        uint32_t x0, y0, z0, x1, y1, z1;
        mapToCell(gInfo.worldMin, x0, y0, z0);
        mapToCell(gInfo.worldMax, x1, y1, z1);
        uint32_t cellCount = (x1 - x0 + 1u) * (y1 - y0 + 1u) * (z1 - z0 + 1u);
        if (cellCount > 64u) {
            hugeGuardIndices.push_back(unmergedGuardIndices[gIdx]);
        } else {
            for (uint32_t cz = z0; cz <= z1; ++cz) {
                for (uint32_t cy = y0; cy <= y1; ++cy) {
                    for (uint32_t cx = x0; cx <= x1; ++cx) {
                        guardGrid[(cz * kGuardGridY + cy) * kGuardGridX + cx].push_back(unmergedGuardIndices[gIdx]);
                    }
                }
            }
        }
    }

    auto aabbOverlaps = [](const glm::vec3& aMin, const glm::vec3& aMax,
                           const glm::vec3& bMin, const glm::vec3& bMax) -> bool {
        return aMin.x <= bMax.x && aMax.x >= bMin.x &&
               aMin.y <= bMax.y && aMax.y >= bMin.y &&
               aMin.z <= bMax.z && aMax.z >= bMin.z;
    };

    std::vector<uint32_t> guardStamp(instInfos.size(), 0u);
    uint32_t curStamp = 1u;

    auto newlyIntersectsUnmerged = [&](const glm::vec3& aMin, const glm::vec3& aMax,
                                       const glm::vec3& bMin, const glm::vec3& bMax,
                                       const glm::vec3& uMin, const glm::vec3& uMax) -> bool {
        auto checkGuard = [&](uint32_t gInstIdx) -> bool {
            const auto& g = instInfos[gInstIdx];
            if (!aabbOverlaps(uMin, uMax, g.worldMin, g.worldMax)) {
                return false;
            }
            // Allow only if at least one child already intersected this unmerged guard
            return !aabbOverlaps(aMin, aMax, g.worldMin, g.worldMax) &&
                   !aabbOverlaps(bMin, bMax, g.worldMin, g.worldMax);
        };

        for (uint32_t gInstIdx : hugeGuardIndices) {
            if (checkGuard(gInstIdx)) return true;
        }

        if (curStamp == UINT32_MAX) {
            std::fill(guardStamp.begin(), guardStamp.end(), 0u);
            curStamp = 1u;
        }
        const uint32_t stamp = curStamp++;

        uint32_t x0, y0, z0, x1, y1, z1;
        mapToCell(uMin, x0, y0, z0);
        mapToCell(uMax, x1, y1, z1);
        for (uint32_t cz = z0; cz <= z1; ++cz) {
            for (uint32_t cy = y0; cy <= y1; ++cy) {
                for (uint32_t cx = x0; cx <= x1; ++cx) {
                    const auto& bucket = guardGrid[(cz * kGuardGridY + cy) * kGuardGridX + cx];
                    for (uint32_t gInstIdx : bucket) {
                        if (guardStamp[gInstIdx] == stamp) continue;
                        guardStamp[gInstIdx] = stamp;
                        if (checkGuard(gInstIdx)) {
                            return true;
                        }
                    }
                }
            }
        }
        return false;
    };

    // 5. 3D Morton-ordered, SAH-bloat-guarded & overlap-aware agglomerative clustering.
    //    Keep non-alpha-cutout separate from alpha-cutout so solid glass never inherits any-hit overhead.
    auto expandBits10 = [](uint32_t v) -> uint32_t {
        v = (v * 0x00010001u) & 0xFF0000FFu;
        v = (v * 0x00000101u) & 0x0F00F00Fu;
        v = (v * 0x00000011u) & 0xC30C30C3u;
        v = (v * 0x00000005u) & 0x49249249u;
        return v;
    };

    std::vector<std::vector<uint32_t>> macroClusters;
    uint64_t accumulatedMacroTris = 0;
    uint64_t usedExtraBudget = 0;

    for (int alphaPass = 0; alphaPass < 2; ++alphaPass) {
        const auto& candidates = eligibleByAlpha[alphaPass];
        if (candidates.size() <= 1) {
            for (uint32_t id : candidates) {
                unmergedInstIndices.push_back(id);
            }
            continue;
        }

        glm::vec3 eligMin(1e30f);
        glm::vec3 eligMax(-1e30f);
        for (uint32_t id : candidates) {
            eligMin = glm::min(eligMin, instInfos[id].worldCenter);
            eligMax = glm::max(eligMax, instInfos[id].worldCenter);
        }
        const glm::vec3 invEligSpan = 1.0f / glm::max(eligMax - eligMin, glm::vec3(1e-3f));

        struct MortonItem {
            uint32_t infoIdx;
            uint32_t morton;
        };
        std::vector<MortonItem> sorted;
        sorted.reserve(candidates.size());
        for (uint32_t id : candidates) {
            glm::vec3 u = glm::clamp((instInfos[id].worldCenter - eligMin) * invEligSpan, glm::vec3(0.0f), glm::vec3(0.99999f));
            uint32_t mx = static_cast<uint32_t>(u.x * 1023.0f);
            uint32_t my = static_cast<uint32_t>(u.y * 1023.0f);
            uint32_t mz = static_cast<uint32_t>(u.z * 1023.0f);
            uint32_t code = expandBits10(mx) | (expandBits10(my) << 1u) | (expandBits10(mz) << 2u);
            sorted.push_back({ id, code });
        }
        std::sort(sorted.begin(), sorted.end(), [&](const MortonItem& a, const MortonItem& b) {
            if (a.morton != b.morton) return a.morton < b.morton;
            return instInfos[a.infoIdx].origIdx < instInfos[b.infoIdx].origIdx;
        });

        struct Cluster {
            std::vector<uint32_t> insts;
            glm::vec3 bMin;
            glm::vec3 bMax;
            float sa;
            float sumMemberSA;
            uint32_t tris;
            uint64_t singletonExtra; // non-zero only while insts.size() == 1
            bool alive;
        };
        std::vector<Cluster> clusters;
        clusters.reserve(sorted.size());
        for (const auto& item : sorted) {
            const auto& info = instInfos[item.infoIdx];
            clusters.push_back({
                { item.infoIdx },
                info.worldMin,
                info.worldMax,
                info.surfaceArea,
                info.surfaceArea,
                info.triCount,
                info.singletonExtraCost,
                true
            });
        }

        constexpr uint32_t kMaxMergePasses = 4u;
        constexpr uint32_t kNeighborWindow = 16u;
        constexpr float kPairwiseSahBloatLimit = 1.25f;
        constexpr float kCumulativeSahBloatLimit = 1.50f;

        for (uint32_t pass = 0; pass < kMaxMergePasses; ++pass) {
            bool mergedAny = false;
            const size_t n = clusters.size();
            for (size_t i = 0; i < n; ++i) {
                Cluster& ca = clusters[i];
                if (!ca.alive || ca.insts.size() >= maxClusterInsts) continue;

                size_t bestJ = SIZE_MAX;
                float bestCostRatio = 1e30f;
                glm::vec3 bestMin(0.0f), bestMax(0.0f);
                float bestSaU = 0.0f;
                uint64_t bestMergeCost = 0ull;

                const size_t jEnd = std::min(n, i + 1u + static_cast<size_t>(kNeighborWindow));
                for (size_t j = i + 1; j < jEnd; ++j) {
                    const Cluster& cb = clusters[j];
                    if (!cb.alive) continue;
                    if (ca.insts.size() + cb.insts.size() > maxClusterInsts) continue;
                    if (ca.tris + cb.tris > maxTrisPerMacroBlas) continue;

                    const uint64_t mergeCost = (ca.insts.size() == 1u ? ca.singletonExtra : 0ull) +
                                               (cb.insts.size() == 1u ? cb.singletonExtra : 0ull);
                    if (usedExtraBudget + mergeCost > maxMacroTrisBudget) continue;

                    const glm::vec3 uMin = glm::min(ca.bMin, cb.bMin);
                    const glm::vec3 uMax = glm::max(ca.bMax, cb.bMax);
                    const float saU = calcSurfaceArea(uMin, uMax);
                    const float pairLimit = kPairwiseSahBloatLimit * (ca.sa + cb.sa) + 1e-4f;
                    const float cumLimit  = kCumulativeSahBloatLimit * (ca.sumMemberSA + cb.sumMemberSA) + 1e-4f;
                    if (saU > pairLimit || saU > cumLimit) continue;

                    if (newlyIntersectsUnmerged(ca.bMin, ca.bMax, cb.bMin, cb.bMax, uMin, uMax)) {
                        continue;
                    }

                    const float ratio = saU / std::max(ca.sa + cb.sa, 1e-4f);
                    if (ratio < bestCostRatio) {
                        bestCostRatio = ratio;
                        bestJ = j;
                        bestMin = uMin;
                        bestMax = uMax;
                        bestSaU = saU;
                        bestMergeCost = mergeCost;
                    }
                }

                if (bestJ != SIZE_MAX) {
                    Cluster& cb = clusters[bestJ];
                    ca.insts.insert(ca.insts.end(), cb.insts.begin(), cb.insts.end());
                    ca.bMin = bestMin;
                    ca.bMax = bestMax;
                    ca.sa = bestSaU;
                    ca.sumMemberSA += cb.sumMemberSA;
                    ca.tris += cb.tris;
                    ca.singletonExtra = 0ull;
                    cb.alive = false;
                    usedExtraBudget += bestMergeCost;
                    mergedAny = true;
                }
            }

            if (!mergedAny) break;

            // Compact alive clusters for next pass
            std::vector<Cluster> nextClusters;
            nextClusters.reserve(clusters.size());
            for (auto& c : clusters) {
                if (c.alive) {
                    nextClusters.push_back(std::move(c));
                }
            }
            clusters = std::move(nextClusters);
        }

        for (auto& c : clusters) {
            if (!c.alive) continue;
            if (c.insts.size() > 1u) {
                accumulatedMacroTris += c.tris;
                macroClusters.push_back(std::move(c.insts));
            } else {
                unmergedInstIndices.push_back(c.insts[0]);
            }
        }
    }

    if (macroClusters.empty()) {
        Logger::info("Macro-BLAS: Geometry budget ({} tris) precluded clustering; retained fine-grained instancing.", maxMacroTrisBudget);
        return;
    }

    // 5. Construct new SceneData structures
    std::vector<TriangleGPU> newTriangles;
    std::vector<BlasGeometryRange> newBlasRanges;
    std::vector<MeshRange> newMeshRanges;
    std::vector<SceneInstance> newInstances;
    std::vector<InstanceGPU> newInstanceData;

    // Track which original prototype BLASes are still referenced by unmerged instances
    std::vector<int32_t> oldProtoToNew(origBlasCount, -1);
    for (uint32_t idx : unmergedInstIndices) {
        uint32_t oldB = instInfos[idx].bIdx;
        if (oldProtoToNew[oldB] == -1) {
            const auto& srcRange = scene.blasRanges[oldB];
            uint32_t newStart = static_cast<uint32_t>(newTriangles.size());
            for (uint32_t t = 0; t < srcRange.triangleCount; ++t) {
                newTriangles.push_back(scene.triangles[srcRange.firstTriangle + t]);
            }
            BlasGeometryRange dstRange{};
            dstRange.firstTriangle = newStart;
            dstRange.triangleCount = srcRange.triangleCount;
            dstRange.numOpaqueTriangles = srcRange.numOpaqueTriangles;
            oldProtoToNew[oldB] = static_cast<int32_t>(newBlasRanges.size());
            newBlasRanges.push_back(dstRange);

            MeshRange mr{};
            mr.name = (oldB < scene.meshRanges.size()) ? scene.meshRanges[oldB].name : ("Prototype_" + std::to_string(oldB));
            mr.firstTriangle = newStart;
            mr.triangleCount = srcRange.triangleCount;
            mr.minBound = protoBounds[oldB].minBound;
            mr.maxBound = protoBounds[oldB].maxBound;
            newMeshRanges.push_back(std::move(mr));
        }
    }

    // Bake Macro-BLAS clusters
    for (size_t c = 0; c < macroClusters.size(); ++c) {
        const auto& cluster = macroClusters[c];
        uint32_t macroStartTri = static_cast<uint32_t>(newTriangles.size());
        glm::vec3 macroMin(1e30f);
        glm::vec3 macroMax(-1e30f);

        for (uint32_t k : cluster) {
            const auto& info = instInfos[k];
            const auto& inst = scene.instances[info.origIdx];
            const auto& protoRange = scene.blasRanges[info.bIdx];
            glm::mat4 M = inst.transform;
            float det = glm::determinant(glm::mat3(M));
            glm::mat3 normMat = (std::abs(det) > 1e-6f) ? glm::transpose(glm::inverse(glm::mat3(M))) : glm::mat3(1.0f);
            glm::mat3 tanMat = glm::mat3(M);
            const bool flipWinding = (det < 0.0f);
            uint32_t matOffset = (info.origIdx < scene.instanceData.size()) ? scene.instanceData[info.origIdx].materialOffset : 0;

            auto xformPos = [&](glm::vec4 p) {
                glm::vec4 worldPos = M * glm::vec4(glm::vec3(p), 1.0f);
                macroMin = glm::min(macroMin, glm::vec3(worldPos));
                macroMax = glm::max(macroMax, glm::vec3(worldPos));
                return glm::vec4(glm::vec3(worldPos), p.w);
            };

            auto xformNorm = [&](glm::vec4 n) {
                glm::vec3 v = normMat * glm::vec3(n);
                float l = glm::length(v);
                return glm::vec4(l > 1e-6f ? (v / l) : glm::vec3(0, 1, 0), n.w);
            };

            auto xformTan = [&](glm::vec4 tan) {
                glm::vec3 v = tanMat * glm::vec3(tan);
                float l = glm::length(v);
                return glm::vec4(l > 1e-6f ? (v / l) : glm::vec3(1, 0, 0), tan.w);
            };

            for (uint32_t t = 0; t < protoRange.triangleCount; ++t) {
                const auto& src = scene.triangles[protoRange.firstTriangle + t];
                TriangleGPU dst{};
                // Position (transform 3D pos with homogeneous w=1.0, preserving texture coord u in .w)
                dst.v0.position = xformPos(src.v0.position);
                dst.v1.position = xformPos(src.v1.position);
                dst.v2.position = xformPos(src.v2.position);

                // Normal
                dst.v0.normal = xformNorm(src.v0.normal);
                dst.v1.normal = xformNorm(src.v1.normal);
                dst.v2.normal = xformNorm(src.v2.normal);

                // Tangent
                dst.v0.tangent = xformTan(src.v0.tangent);
                dst.v1.tangent = xformTan(src.v1.tangent);
                dst.v2.tangent = xformTan(src.v2.tangent);

                if (flipWinding) {
                    std::swap(dst.v1, dst.v2);
                }
                dst.materialId = src.materialId + matOffset;
                newTriangles.push_back(dst);
            }
        }

        uint32_t macroTriCount = static_cast<uint32_t>(newTriangles.size() - macroStartTri);
        uint32_t macroBlasIdx = static_cast<uint32_t>(newBlasRanges.size());

        BlasGeometryRange macroRange{};
        macroRange.firstTriangle = macroStartTri;
        macroRange.triangleCount = macroTriCount;
        macroRange.numOpaqueTriangles = macroTriCount; // Updated during partitionSceneGeometry
        newBlasRanges.push_back(macroRange);

        MeshRange macroMr{};
        macroMr.name = "MacroBLAS_" + std::to_string(c);
        macroMr.firstTriangle = macroStartTri;
        macroMr.triangleCount = macroTriCount;
        macroMr.minBound = macroMin;
        macroMr.maxBound = macroMax;
        newMeshRanges.push_back(std::move(macroMr));

        SceneInstance macroInst{};
        macroInst.blasIndex = macroBlasIdx;
        macroInst.transform = glm::mat4(1.0f); // Identity
        macroInst.customIndex = static_cast<uint32_t>(newInstances.size());
        newInstances.push_back(macroInst);

        InstanceGPU macroGpu{};
        macroGpu.firstTriangle = macroStartTri;
        macroGpu.numOpaqueTriangles = macroTriCount;
        macroGpu.materialOffset = 0;
        macroGpu.flags = 0;
        macroGpu.transform = macroInst.transform;
        macroGpu.invTransform = glm::mat4(1.0f);
        newInstanceData.push_back(macroGpu);
    }

    // Append unmerged instances and track remapped indices for dynamic objects
    std::vector<uint32_t> oldInstToNew(origInstanceCount, UINT32_MAX);
    for (uint32_t idx : unmergedInstIndices) {
        const auto& info = instInfos[idx];
        const auto& origInst = scene.instances[info.origIdx];
        uint32_t newBIdx = static_cast<uint32_t>(oldProtoToNew[info.bIdx]);
        uint32_t newInstIdx = static_cast<uint32_t>(newInstances.size());
        oldInstToNew[info.origIdx] = newInstIdx;

        SceneInstance remInst{};
        remInst.blasIndex = newBIdx;
        remInst.transform = origInst.transform;
        remInst.customIndex = newInstIdx;
        newInstances.push_back(remInst);

        InstanceGPU remGpu{};
        remGpu.firstTriangle = newBlasRanges[newBIdx].firstTriangle;
        remGpu.numOpaqueTriangles = newBlasRanges[newBIdx].triangleCount;
        remGpu.materialOffset = (info.origIdx < scene.instanceData.size()) ? scene.instanceData[info.origIdx].materialOffset : 0;
        remGpu.flags = (info.origIdx < scene.instanceData.size()) ? scene.instanceData[info.origIdx].flags : 0;
        remGpu.transform = remInst.transform;
        remGpu.invTransform = remInst.transform;
        newInstanceData.push_back(remGpu);
    }

    uint32_t finalInstanceCount = static_cast<uint32_t>(newInstances.size());
    uint32_t finalBlasCount = static_cast<uint32_t>(newBlasRanges.size());

    scene.triangles = std::move(newTriangles);
    scene.blasRanges = std::move(newBlasRanges);
    scene.meshRanges = std::move(newMeshRanges);
    scene.instances = std::move(newInstances);
    scene.instanceData = std::move(newInstanceData);

    auto remapIndex = [&](uint32_t& idx) {
        if (idx < origInstanceCount && oldInstToNew[idx] != UINT32_MAX) {
            idx = oldInstToNew[idx];
        }
    };
    for (auto& anim : scene.animatedInstances) {
        remapIndex(anim.instanceIndex);
    }
    remapIndex(scene.coasterRiderCartInst);
    remapIndex(scene.coasterLeadCart1Inst);
    remapIndex(scene.coasterLeadCart2Inst);

    float compressionPct = (1.0f - static_cast<float>(finalInstanceCount) / static_cast<float>(origInstanceCount)) * 100.0f;
    Logger::info("Macro-BLAS Merging: Clustered {} instances -> {} TLAS instances across {} BLASes ({:.1f}% TLAS reduction, {} dynamic preserved, +{:.2f}M baked tris, budget: {:.2f}M)",
                 origInstanceCount, finalInstanceCount, finalBlasCount, compressionPct, dynamicCount,
                 static_cast<double>(accumulatedMacroTris) / 1e6, static_cast<double>(maxMacroTrisBudget) / 1e6);
}

void SceneGeometryPipeline::uploadToDeviceBuffer(Buffer& dstBuffer, const void* srcData, VkDeviceSize dataSize) {
    if (dataSize == 0 || !srcData) return;

    if (m_transferManager) {
        m_transferManager->beginBatch();
        m_transferManager->uploadBuffer(dstBuffer, srcData, dataSize);
        const uint64_t ticket = m_transferManager->submitBatch();
        m_transferManager->wait(ticket);
        return;
    }

    const VkDeviceSize maxChunkSize = 64 * 1024 * 1024; // 64 MB bounded staging buffer
    VkDeviceSize stagingSize = std::min(dataSize, maxChunkSize);

    Buffer stagingBuffer(
        m_allocator, stagingSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = m_commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

    VkDeviceSize offset = 0;
    while (offset < dataSize) {
        VkDeviceSize currentChunk = std::min(maxChunkSize, dataSize - offset);
        std::memcpy(stagingBuffer.map(), static_cast<const uint8_t*>(srcData) + offset, currentChunk);
        stagingBuffer.flush(0, currentChunk);

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        VkBufferCopy copyRegion{};
        copyRegion.srcOffset = 0;
        copyRegion.dstOffset = offset;
        copyRegion.size = currentChunk;
        vkCmdCopyBuffer(cmd, stagingBuffer.getBuffer(), dstBuffer.getBuffer(), 1, &copyRegion);

        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmitInfo.commandBuffer = cmd;
        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
        vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_queue);

        offset += currentChunk;
    }

    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);
}

void SceneGeometryPipeline::uploadIndexBuffer(Buffer& dstBuffer, uint32_t triangleCount) {
    if (triangleCount == 0) {
        uint32_t dummy[3] = { 0, 1, 2 };
        uploadToDeviceBuffer(dstBuffer, dummy, sizeof(dummy));
        return;
    }

    const uint32_t chunkTriangles = 1048576; // 1M triangles = 12 MB chunk
    VkDeviceSize stagingSize = std::min(static_cast<VkDeviceSize>(triangleCount), static_cast<VkDeviceSize>(chunkTriangles)) * 3 * sizeof(uint32_t);

    Buffer stagingBuffer(
        m_allocator, stagingSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );

    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = m_commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

    uint32_t* mappedStaging = static_cast<uint32_t*>(stagingBuffer.map());

    uint32_t triOffset = 0;
    while (triOffset < triangleCount) {
        uint32_t currentChunkTriangles = std::min(chunkTriangles, triangleCount - triOffset);
        for (uint32_t i = 0; i < currentChunkTriangles; ++i) {
            uint32_t k = triOffset + i;
            mappedStaging[i * 3 + 0] = 3 * k + 0;
            mappedStaging[i * 3 + 1] = 3 * k + 1;
            mappedStaging[i * 3 + 2] = 3 * k + 2;
        }
        VkDeviceSize currentBytes = currentChunkTriangles * 3 * sizeof(uint32_t);
        stagingBuffer.flush(0, currentBytes);

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        VkBufferCopy copyRegion{};
        copyRegion.srcOffset = 0;
        copyRegion.dstOffset = static_cast<VkDeviceSize>(triOffset) * 3 * sizeof(uint32_t);
        copyRegion.size = currentBytes;
        vkCmdCopyBuffer(cmd, stagingBuffer.getBuffer(), dstBuffer.getBuffer(), 1, &copyRegion);

        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmitInfo.commandBuffer = cmd;
        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
        vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_queue);

        triOffset += currentChunkTriangles;
    }

    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);
}

} // namespace pathways
