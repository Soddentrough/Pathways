#pragma once

#include "streaming/ClusterDag.hpp"

namespace pathways {

class ClusterDagBuilder {
public:
    /// Builds a bottom-up boundary-locked QEM Cluster DAG from an input mesh.
    /// Level 0 partitions input triangles via 3D Morton codes (<= maxTrianglesPerCluster).
    /// Subsequent levels spatially group <= clustersPerGroup sibling clusters, lock
    /// group-exterior (and optionally open-border) vertices, collapse interior edges
    /// using double-precision Garland-Heckbert QEM with crease/UV preservation and normal-flip
    /// rejection, and stamp bit-exact monotonic (groupBounds, groupError) across every edge.
    [[nodiscard]] static ClusterDag build(const MeshDesc& inputMesh,
                                          const ClusterDagConfig& config = {});
};

} // namespace pathways
