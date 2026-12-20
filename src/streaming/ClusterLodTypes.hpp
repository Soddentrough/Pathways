#pragma once

#include <glm/glm.hpp>
#include <cstddef>
#include <cstdint>

namespace pathways {

/// Per-instance GPU DAG-cut metadata (48 bytes, std430 / scalar compatible).
/// Shared between C++ (GpuTlasUpdatePipeline / DynamicSceneRegistry), ClusterDag,
/// and shaders/compute/update_tlas_instances.comp.
struct alignas(16) ClusterLodCutMetadata {
    glm::vec4 selfBounds{0.0f};    // xyz = local bounding sphere center, w = radius
    glm::vec4 parentBounds{0.0f};  // xyz = parent group bounding sphere center, w = radius
    float selfError = 0.0f;        // geometric error threshold in meters (0 for finest leaf)
    float parentError = 1e30f;     // parent group geometric error in meters (1e30 for root)
    uint32_t enabled = 0u;         // 0 = bypass GPU cut (always active), 1 = evaluate DAG cut, 2 = frustum cull, 3 = GPU-animated orbit/bob/yaw + frustum cull
    uint32_t level = 0u;           // DAG hierarchy level (0 = finest leaf)
};
static_assert(sizeof(ClusterLodCutMetadata) == 48, "ClusterLodCutMetadata must be exactly 48 bytes");
static_assert(offsetof(ClusterLodCutMetadata, selfBounds) == 0, "selfBounds offset mismatch");
static_assert(offsetof(ClusterLodCutMetadata, parentBounds) == 16, "parentBounds offset mismatch");
static_assert(offsetof(ClusterLodCutMetadata, selfError) == 32, "selfError offset mismatch");
static_assert(offsetof(ClusterLodCutMetadata, parentError) == 36, "parentError offset mismatch");
static_assert(offsetof(ClusterLodCutMetadata, enabled) == 40, "enabled offset mismatch");
static_assert(offsetof(ClusterLodCutMetadata, level) == 44, "level offset mismatch");

enum class ClusterLodCutMode : uint32_t {
    Bypass = 0u,
    DagErrorCut = 1u,
    FrustumCull = 2u,
    GpuAnimatedSwarm = 3u,
    UnifiedGeoMotionTetCage = 4u,
    ContinuousPageDagCut = 5u
};

/// Optional 16-byte side-buffer metadata for Unified Geo+Motion Tet-Cage cuts (WP-1E).
struct alignas(16) MotionCutMetadataGPU {
    float motionErrorMeters = 0.0f;
    float unitWindSwayMeters = 0.0f;
    uint32_t cageIndex = 0xFFFFFFFFu;
    uint32_t groupIndex = 0xFFFFFFFFu;
};
static_assert(sizeof(MotionCutMetadataGPU) == 16, "MotionCutMetadataGPU must be exactly 16 bytes");

struct GpuLodCutParams {
    bool enableGpuLodCut = false;
    float errorThresholdPx = 1.0f;
    glm::vec3 cameraPos{0.0f};
    float projScale = 1.0f;
    glm::vec3 cameraForward{0.0f, 0.0f, 1.0f};
    float frustumCullCos = -2.0f;
    float positionDeadbandMeters = 0.0f;   // 0 -> 1e-4 m (immediate); Open World sets hysteresis deadband
    float rotationDeadbandCos = 0.9995f;   // ~1.8 deg default; Open World sets cos(5 deg)
    bool compactActiveInstances = false;   // Compact active instances & skip byte-identical TLAS rebuilds
    float simTimeSec = 0.0f;               // Elapsed world simulation time (s) for GPU-animated instances
    float prevSimTimeSec = 0.0f;           // Previous frame world simulation time (s) for animated MVs
    // Two-tier GPU TLAS culling (GPC 2026 Scalable Path Tracing):
    //   dist < innerKeepRadius -> always keep; dist > outerCullRadius -> discard;
    //   in between -> cull if projected sphere diameter < minProjectedPx.
    //   outerCullRadius <= 0 disables two-tier culling (zero overhead).
    float innerKeepRadius = 0.0f;
    float outerCullRadius = 0.0f;
    float minProjectedPx = 0.0f;
};

} // namespace pathways
