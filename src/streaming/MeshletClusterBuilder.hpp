#pragma once

#include "scene/DynamicSceneRegistry.hpp"

#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

namespace pathways {

struct MeshletClusterConfig {
    uint32_t maxVerticesPerMeshlet = 64u; // Aligned with AMD DGF 64-vert / 64-tri block granularity
    uint32_t maxTrianglesPerMeshlet = 64u;
    uint32_t meshletsPerClusterPage = 4u;
    uint32_t minTrianglesForClustering = 96u;
    float coarseTargetRatio = 0.30f;
};

struct MeshletBounds {
    glm::vec3 center{0.0f};
    float radius = 0.0f;
    glm::vec3 aabbMin{0.0f};
    glm::vec3 aabbMax{0.0f};
    uint32_t triangleCount = 0u;
};

struct BuiltClusterLodGroup {
    MeshDesc coarseMesh{};
    double coarseErrorMeters = 0.0;
    glm::vec3 boundsCenter{0.0f};
    float boundsRadius = 1.0f;
    std::vector<MeshDesc> fineClusterPages;
    std::vector<MeshletBounds> meshletBounds;
};

/// Morton Z-order spatial meshlet partitioner and grid-clustered LOD builder
/// for virtualized geometry streaming (pure geometry, zero alpha cards).
class MeshletClusterBuilder {
public:
    [[nodiscard]] static BuiltClusterLodGroup buildClusterLodGroup(
        const MeshDesc& inputMesh,
        const MeshletClusterConfig& cfg = {});
};

} // namespace pathways
