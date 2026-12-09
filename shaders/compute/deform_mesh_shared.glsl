#ifndef DEFORM_MESH_SHARED_GLSL
#define DEFORM_MESH_SHARED_GLSL

#ifdef __cplusplus
#include <cstdint>
namespace pathways {
using df_uint = uint32_t;
using df_u64 = uint64_t;
#else
#define df_uint uint
#define df_u64 uint64_t
#endif

// 80-byte std430-aligned batched deformation descriptor (per DynamicUpdatable BLAS)
struct DeformMeshJobGPU {
    df_u64 restPosAddr;
    df_u64 deformPosAddr;
    df_u64 indexAddr;
    df_u64 shadeTriAddr;
    df_uint vertexOffset;
    df_uint vertexCount;
    df_uint triOffset;
    df_uint triCount;
    df_uint deformMode; // 0 = grounded wind flora, 1 = flapping aerial wing, 2 = twisting kinetic spire
    float phaseOffset;
    float amplitude;
    float frequency;
    df_uint pad0;
    df_uint pad1;
    df_uint pad2;
    df_uint pad3;
};

// 16-byte push constants for deform_mesh_vertices.comp and deform_mesh_normals.comp
struct DeformMeshPushConstants {
    df_uint jobCount;
    df_uint totalElements; // totalVertices in pass 0, totalTriangles in pass 1
    float simTime;
    df_uint pad0;
};

#ifdef __cplusplus
static_assert(sizeof(DeformMeshJobGPU) == 80, "DeformMeshJobGPU must be exactly 80 bytes");
static_assert(sizeof(DeformMeshPushConstants) == 16, "DeformMeshPushConstants must be exactly 16 bytes");
} // namespace pathways
#else
#undef df_uint
#undef df_u64
#endif

#endif // DEFORM_MESH_SHARED_GLSL
