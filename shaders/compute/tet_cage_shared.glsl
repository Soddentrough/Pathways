#ifndef TET_CAGE_SHARED_GLSL
#define TET_CAGE_SHARED_GLSL

#ifdef __cplusplus
#include <cstdint>
#include <glm/glm.hpp>
namespace pathways {
using vec2 = glm::vec2;
using vec3 = glm::vec3;
using vec4 = glm::vec4;
using uvec4 = glm::uvec4;
using mat4 = glm::mat4;
using uint = uint32_t;
#endif

// -----------------------------------------------------------------------------
// Hierarchical AMD Tetrahedral Cage (WP-1E) Shared GPU/CPU ABI
// -----------------------------------------------------------------------------
// Design:
//   - Rest-tet-local vertex coordinates: each tetrahedralized sub-mesh's
//     vertices are transformed into the cage's rest basis:
//       p_local = pos_local_to_cage - v0_rest
//     so that any affine deformation of the cage tet's 4 vertices
//       (v0', v1', v2', v3')
//     maps directly to a 3x4 affine matrix per tet:
//       M_tet = [ (v1'-v0'), (v2'-v0'), (v3'-v0'), v0' ] * invRestBasis
//   - Dual-motion support: each deformed tet maintains M_prev and M_cur
//     (packed as 3x4 row-major vec4 rows = 48 bytes each) so RT shaders can
//     evaluate exact per-tet motion vectors without per-vertex skinning.
// -----------------------------------------------------------------------------

// 32 bytes: per-tet rest-space vertex (optional diagnostic / future direct-deform)
struct TetCageVertexRestGPU {
    vec4 posLocalAndRestDet; // xyz = pos_rest - v0_rest, w = unused/padding
    uint tetIndex;
    uint materialIndex;
    uint flags;
    uint pad0;
};

// 96 bytes: per-instance cage state & wind coupling parameters
struct TetCageInstanceGPU {
    mat4 worldTransform;       // 64B: instance world matrix (root -> world)
    vec4 worldPosAndScale;     // 16B: xyz = world origin, w = uniform scale / radius
    uint firstTetIndex;        //  4B: offset into TetCageTetGPU buffer
    uint tetCount;             //  4B: number of tets in this cage instance
    uint gridDimX;             //  4B: cage grid X subdivisions (1 for SingleTet)
    uint gridDimZ;             //  4B: cage grid Z subdivisions (1 for SingleTet)
    float stiffness;           //  4B: crown bending compliance (m / (m/s))
    float swayDampLowPx;       //  4B: lower screen-space sway damping threshold (px)
    float swayDampHighPx;      //  4B: upper screen-space sway damping threshold (px)
    float minDetRatio;         //  4B: singular volume guard threshold (detCur/restDet)
};

// 112 bytes: per-tet rest geometry + current/previous 3x4 affine transforms
// Each tet references a static unit-rest-tet BLAS (or clipped sub-mesh BLAS)
// whose InstanceKHR transform is updated every active frame in Pass 2.
struct TetCageTetGPU {
    // 48B: invRestBasis columns (3x3 inverse of [v1-v0, v2-v0, v3-v0]) + v0_rest
    // Packed as 3 rows of vec4:
    //   row0.xyz = invRestRow0, row0.w = v0_rest.x
    //   row1.xyz = invRestRow1, row1.w = v0_rest.y
    //   row2.xyz = invRestRow2, row2.w = v0_rest.z
    vec4 invRestRow0;
    vec4 invRestRow1;
    vec4 invRestRow2;

    // 48B: current 3x4 row-major world-space affine transform (for VkAccelerationStructureInstanceKHR)
    vec4 curRow0;
    vec4 curRow1;
    vec4 curRow2;

    // 16B: metadata & topology
    vec4 centroidAndRestDet;   // xyz = rest centroid (instance-local), w = restDet
    uint instanceIndex;        // index into TetCageInstanceGPU[]
    uint blasAddressLo;        // low 32 bits of VkDeviceAddress for this tet's BLAS
    uint blasAddressHi;        // high 32 bits of VkDeviceAddress for this tet's BLAS
    uint instanceCustomIndex;  // 24-bit base InstanceGPU index + 8-bit flags
};

// 48 bytes: push constants for tet_cage_deform.comp and tet_cage_emit_instances.comp
struct TetCageDeformPushConstants {
    vec4 cameraPosAndFovScale; // xyz = camera world pos, w = projScale (0.5 * H / tan(fov/2))
    uint tetCount;             // total active tets across all spawned cage instances
    uint instanceCount;        // total active cage instances
    uint frameIndex;           // monotonic frame counter (for temporal phase / prev swap)
    float dt;                  // frame delta time (seconds)
    float windScale;           // global wind multiplier
    float maxLeanAngleRad;     // maximum crown tilt clamp (radians)
    uint tlasSlotOffset;       // starting slot in dynamic TLAS instance buffer
    uint emitInstanceGpuFlag;  // non-zero to also patch InstanceGPU transform/prevTransform
};

#ifdef __cplusplus
static_assert(sizeof(TetCageVertexRestGPU) == 32, "TetCageVertexRestGPU must be 32 bytes");
static_assert(sizeof(TetCageTetGPU) == 128, "TetCageTetGPU size check");
static_assert(sizeof(TetCageInstanceGPU) == 112, "TetCageInstanceGPU size check");
static_assert(sizeof(TetCageDeformPushConstants) == 48, "TetCageDeformPushConstants must be 48 bytes");
} // namespace pathways
#endif

#endif // TET_CAGE_SHARED_GLSL
