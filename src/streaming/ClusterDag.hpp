#pragma once

#include "streaming/ClusterLodTypes.hpp"
#include "scene/DynamicSceneRegistry.hpp"

#include <glm/glm.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace pathways {

struct ClusterDagConfig {
    uint32_t maxTrianglesPerCluster = 128u;
    uint32_t clustersPerGroup = 4u;
    uint32_t maxLevels = 6u;
    float simplifyTargetRatio = 0.5f;
    float creaseAngleCosThreshold = 0.7f; // Edges across dihedral cos < threshold get crease penalty
    bool lockOpenMeshBorders = false;     // True for terrain sectors so tile edges stay bit-identical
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
