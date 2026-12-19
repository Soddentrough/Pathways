#pragma once

#include "streaming/ClusterLodTypes.hpp"
#include "scene/DynamicSceneRegistry.hpp"

#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace pathways {

enum class ClusterSimplifyMode : uint8_t {
    ManifoldQem = 0,
    FoliageAreaPreserving = 1
};

struct ClusterDagConfig {
    uint32_t maxTrianglesPerCluster = 128u;
    uint32_t clustersPerGroup = 4u;
    uint32_t maxLevels = 6u;
    float simplifyTargetRatio = 0.5f;
    float creaseAngleCosThreshold = 0.7f; // Edges across dihedral cos < threshold get crease penalty
    bool lockOpenMeshBorders = false;     // True for terrain sectors so tile edges stay bit-identical
    ClusterSimplifyMode simplifyMode = ClusterSimplifyMode::ManifoldQem;
    bool enableBrdfVarianceTransfer = false;
    float foliageAreaPreserveClampMax = 2.0f;

    [[nodiscard]] static ClusterDagConfig rtOptimal(
        ClusterSimplifyMode mode = ClusterSimplifyMode::ManifoldQem) noexcept {
        ClusterDagConfig cfg{};
        cfg.maxTrianglesPerCluster = 384u;
        cfg.clustersPerGroup = 4u;
        cfg.maxLevels = 6u;
        cfg.simplifyTargetRatio = 0.5f;
        cfg.simplifyMode = mode;
        cfg.enableBrdfVarianceTransfer = (mode == ClusterSimplifyMode::FoliageAreaPreserving);
        return cfg;
    }
};

struct ClusterDagNode {
    uint32_t nodeId = 0u;
    uint32_t level = 0u;
    uint32_t groupId = 0u;
    bool isRoot = false;

    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 0.0f;
    float selfError = 0.0f;

    glm::vec3 parentBoundsCenter{0.0f};
    float parentBoundsRadius = 0.0f;
    float parentError = 1e30f;

    std::vector<uint32_t> childNodeIds;
    MeshDesc mesh;
    float normalVariance = 0.0f;   // Toksvig/SGGX lost normal variance sigma_N^2 in [0, 0.95]
    float cavityAo = 1.0f;         // Baked canopy self-occlusion factor in [0.35, 1.0]
    float totalSurfaceArea = 0.0f; // Exact triangle surface area of this cluster mesh (m^2)

    [[nodiscard]] float effectiveRoughness(float baseRoughness) const noexcept {
        const float r = std::clamp(baseRoughness, 0.0f, 1.0f);
        return std::clamp(std::sqrt(r * r + std::max(0.0f, normalVariance)), r, 1.0f);
    }

    [[nodiscard]] ClusterLodCutMetadata makeLodMetadata(bool enabled = true) const noexcept {
        ClusterLodCutMetadata meta{};
        meta.selfBounds = glm::vec4(boundsCenter, boundsRadius);
        meta.parentBounds = glm::vec4(parentBoundsCenter, parentBoundsRadius);
        meta.selfError = selfError;
        meta.parentError = parentError;
        meta.enabled = enabled ? 1u : 0u;
        meta.level = level;
        return meta;
    }
};

struct ClusterDag {
    std::vector<ClusterDagNode> nodes;
    std::vector<uint32_t> rootNodeIds;
    uint32_t levelCount = 0u;
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 0.0f;

    [[nodiscard]] bool empty() const noexcept { return nodes.empty(); }

    /// Verifies monotonic group containment, bit-exact group (parentBounds, parentError)
    /// vs parent (selfBounds, selfError) equality, strict error growth across levels,
    /// valid geometry buffers, and cut partition completeness across reference camera distances.
    [[nodiscard]] bool validateMonotonicInvariants(std::string* outReason = nullptr) const;
};

} // namespace pathways
