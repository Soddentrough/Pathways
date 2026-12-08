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

void SceneGeometryPipeline::partitionSceneGeometry(SceneData& sceneData, uint32_t& outNumOpaqueTriangles) {
    outNumOpaqueTriangles = 0;
    sceneData.numOpaqueTriangles = 0;
    sceneData.numSolidNonOpaqueTriangles = 0;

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
                auto rangeBegin = sceneData.triangles.begin() + range.firstTriangle;
                auto rangeEnd = rangeBegin + range.triangleCount;
                auto it = std::stable_partition(rangeBegin, rangeEnd, isOpaqueTriangle);
                range.numOpaqueTriangles = static_cast<uint32_t>(std::distance(rangeBegin, it));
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
        auto it = std::stable_partition(sceneData.triangles.begin(), sceneData.triangles.end(), isOpaqueTriangle);
        outNumOpaqueTriangles = static_cast<uint32_t>(std::distance(sceneData.triangles.begin(), it));
        sceneData.numOpaqueTriangles = outNumOpaqueTriangles;

        auto isSolidNonOpaqueTriangle = [&sceneData](const TriangleGPU& tri) {
            if (tri.materialId >= sceneData.materials.size()) {
                return true;
            }
            return sceneData.materials[tri.materialId].alphaMode == ALPHA_MODE_OPAQUE;
        };
        auto itSolid = std::stable_partition(it, sceneData.triangles.end(), isSolidNonOpaqueTriangle);
        sceneData.numSolidNonOpaqueTriangles = static_cast<uint32_t>(std::distance(it, itSolid));
        uint32_t numAlphaNonOpaque = static_cast<uint32_t>(std::distance(itSolid, sceneData.triangles.end()));

        Logger::info("Geometry Partitioning: {} Opaque, {} Solid Non-Opaque, {} Alpha Non-Opaque triangles (Total: {})",
                     outNumOpaqueTriangles, sceneData.numSolidNonOpaqueTriangles, numAlphaNonOpaque, sceneData.triangles.size());
    }
    }

    // Compute Dielectric Target Bounding Box for Caustic Photon Injection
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

    // 1. Calculate local bounding boxes for all prototype BLASes
    struct ProtoBounds {
        glm::vec3 minBound{ 1e30f };
        glm::vec3 maxBound{ -1e30f };
        bool hasAlphaCutout = false;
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

    // 2. Compute world-space bounds and centers for all instances
    struct InstInfo {
        uint32_t origIdx;
        uint32_t bIdx;
        glm::vec3 worldCenter;
        uint32_t triCount;
        bool hasAlphaCutout;
        bool isDynamic;
    };
    std::vector<InstInfo> instInfos;
    instInfos.reserve(scene.instances.size());
    glm::vec3 sceneMin{ 1e30f };
    glm::vec3 sceneMax{ -1e30f };
    uint32_t staticInstCount = 0;

    for (uint32_t i = 0; i < scene.instances.size(); ++i) {
        const auto& inst = scene.instances[i];
        if (inst.blasIndex >= scene.blasRanges.size()) continue;
        const auto& pb = protoBounds[inst.blasIndex];
        glm::vec3 localCenter = (pb.minBound + pb.maxBound) * 0.5f;
        glm::vec3 worldCenter = glm::vec3(inst.transform * glm::vec4(localCenter, 1.0f));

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
        instInfos.push_back({ i, inst.blasIndex, worldCenter, triCount, instHasAlpha, isDyn });
        if (!isDyn) {
            sceneMin = glm::min(sceneMin, worldCenter);
            sceneMax = glm::max(sceneMax, worldCenter);
            ++staticInstCount;
        }
    }

    if (instInfos.empty() || staticInstCount <= 1) return;

    // 3. Partition static subset into spatial 2D grid along (X, Z); keep dynamic instances unmerged
    glm::vec3 extent = sceneMax - sceneMin;
    float extentX = std::max(extent.x, 1.0f);
    float extentZ = std::max(extent.z, 1.0f);

    uint32_t targetClusterCount = std::max(1u, static_cast<uint32_t>(staticInstCount / std::max(1u, config.macro_blas_target_cluster)));
    float aspect = extentX / extentZ;
    uint32_t gridX = std::clamp(static_cast<uint32_t>(std::round(std::sqrt(static_cast<float>(targetClusterCount) * aspect))), 2u, 32u);
    uint32_t gridZ = std::clamp(static_cast<uint32_t>(std::round(std::sqrt(static_cast<float>(targetClusterCount) / std::max(aspect, 1e-4f)))), 2u, 32u);

    std::vector<uint32_t> unmergedInstIndices;
    std::vector<std::vector<uint32_t>> cells(gridX * gridZ);
    for (uint32_t k = 0; k < instInfos.size(); ++k) {
        if (instInfos[k].isDynamic) {
            unmergedInstIndices.push_back(k);
            continue;
        }
        float u = std::clamp((instInfos[k].worldCenter.x - sceneMin.x) / extentX, 0.0f, 0.99999f);
        float v = std::clamp((instInfos[k].worldCenter.z - sceneMin.z) / extentZ, 0.0f, 0.99999f);
        uint32_t gx = static_cast<uint32_t>(u * gridX);
        uint32_t gz = static_cast<uint32_t>(v * gridZ);
        cells[gz * gridX + gx].push_back(k);
    }

    // 4. Decide which cells to merge into Macro-BLASes vs keep unmerged.
    // Separate non-alpha-cutout (solid opaque / solid dielectric) from alpha-cutout
    // instances so solid glass never inherits non-opaque BVH flags from nearby foliage.
    std::vector<std::vector<uint32_t>> macroClusters;
    uint64_t accumulatedMacroTris = 0;
    const uint64_t maxMacroTrisBudget = static_cast<uint64_t>(config.macro_blas_max_tris);

    const uint32_t maxTrisPerMacroBlas = 65536;

    for (const auto& cell : cells) {
        if (cell.empty()) continue;
        if (cell.size() == 1) {
            // Single instance in cell: keeping prototype reference is optimal
            unmergedInstIndices.push_back(cell[0]);
            continue;
        }

        for (int alphaPass = 0; alphaPass < 2; ++alphaPass) {
            const bool wantAlpha = (alphaPass == 1);
            std::vector<uint32_t> currentSubCluster;
            uint32_t currentSubTris = 0;

            for (uint32_t idx : cell) {
                if (instInfos[idx].hasAlphaCutout != wantAlpha) {
                    continue;
                }
                uint32_t instTris = instInfos[idx].triCount;
                // Keep large structural instances (e.g. multi-thousand tri skyscrapers) as clean prototype references
                if (instTris > config.macro_blas_max_prop_tris) {
                    unmergedInstIndices.push_back(idx);
                    continue;
                }
                if (currentSubTris + instTris > maxTrisPerMacroBlas && !currentSubCluster.empty()) {
                    if (currentSubCluster.size() > 1 && (accumulatedMacroTris + currentSubTris <= maxMacroTrisBudget)) {
                        macroClusters.push_back(currentSubCluster);
                        accumulatedMacroTris += currentSubTris;
                    } else {
                        for (uint32_t id : currentSubCluster) {
                            unmergedInstIndices.push_back(id);
                        }
                    }
                    currentSubCluster.clear();
                    currentSubTris = 0;
                }
                currentSubCluster.push_back(idx);
                currentSubTris += instTris;
            }

            if (!currentSubCluster.empty()) {
                if (currentSubCluster.size() > 1 && (accumulatedMacroTris + currentSubTris <= maxMacroTrisBudget)) {
                    macroClusters.push_back(currentSubCluster);
                    accumulatedMacroTris += currentSubTris;
                } else {
                    for (uint32_t id : currentSubCluster) {
                        unmergedInstIndices.push_back(id);
                    }
                }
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
        }
    }

    // Bake Macro-BLAS clusters
    for (size_t c = 0; c < macroClusters.size(); ++c) {
        const auto& cluster = macroClusters[c];
        uint32_t macroStartTri = static_cast<uint32_t>(newTriangles.size());

        for (uint32_t k : cluster) {
            const auto& info = instInfos[k];
            const auto& inst = scene.instances[info.origIdx];
            const auto& protoRange = scene.blasRanges[info.bIdx];
            glm::mat4 M = inst.transform;
            float det = glm::determinant(glm::mat3(M));
            glm::mat3 normMat = (std::abs(det) > 1e-6f) ? glm::transpose(glm::inverse(glm::mat3(M))) : glm::mat3(1.0f);
            glm::mat3 tanMat = glm::mat3(M);
            uint32_t matOffset = (info.origIdx < scene.instanceData.size()) ? scene.instanceData[info.origIdx].materialOffset : 0;

            auto xformPos = [&](glm::vec4 p) {
                glm::vec4 worldPos = M * glm::vec4(glm::vec3(p), 1.0f);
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
