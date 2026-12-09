#ifndef SPATIAL_LIGHT_GRID_SHARED_GLSL
#define SPATIAL_LIGHT_GRID_SHARED_GLSL

#define SLG_GRID_DIM_X 32u
#define SLG_GRID_DIM_Y 16u
#define SLG_GRID_DIM_Z 32u
#define SLG_TOTAL_CELLS (SLG_GRID_DIM_X * SLG_GRID_DIM_Y * SLG_GRID_DIM_Z)
#define SLG_MAX_LIGHTS_PER_CELL 31u
#define SLG_MAX_GLOBAL_LIGHTS 16u
#define SLG_DEFAULT_CELL_SIZE 24.0f

#ifdef __cplusplus
#include <glm/glm.hpp>
#include <cstdint>
namespace pathways {
using slg_uint = uint32_t;
using slg_vec4 = glm::vec4;
using slg_uvec4 = glm::uvec4;
#else
#define slg_uint uint
#define slg_vec4 vec4
#define slg_uvec4 uvec4
#endif

// 128-byte RDNA4 cache-line aligned spatial light grid header
struct SpatialLightGridHeader {
    slg_vec4 gridOriginAndCellSize;      // xyz = snapped min corner, w = cellSize
    slg_uvec4 gridDimsAndGlobalCount;    // xyz = (32, 16, 32), w = globalLightCount
    slg_uvec4 statsAndParams;            // x = numLights, y = overflowCellCount, z = totalBinnedEntries, w = maxCellOccupancy
    slg_uint globalLightIndices[SLG_MAX_GLOBAL_LIGHTS]; // 64 bytes
    slg_uint pad[4];                     // 16 bytes
};

// 128-byte RDNA4 cache-line aligned spatial light grid cell
struct SpatialLightGridCell {
    slg_uint count;
    slg_uint lightIndices[SLG_MAX_LIGHTS_PER_CELL];
};

// 32-byte push constants for build_light_grid.comp
struct SpatialLightGridBuildPC {
    slg_vec4 gridOriginAndCellSize;
    slg_uint numLights;
    slg_uint pad0;
    slg_uint pad1;
    slg_uint pad2;
};

#ifdef __cplusplus
static_assert(sizeof(SpatialLightGridHeader) == 128, "SpatialLightGridHeader must be 128 bytes");
static_assert(sizeof(SpatialLightGridCell) == 128, "SpatialLightGridCell must be 128 bytes");
static_assert(sizeof(SpatialLightGridBuildPC) == 32, "SpatialLightGridBuildPC must be 32 bytes");
static_assert(SLG_TOTAL_CELLS == 16384u, "SLG_TOTAL_CELLS must be 16384");
} // namespace pathways
#else
#undef slg_uint
#undef slg_vec4
#undef slg_uvec4
#endif

#endif // SPATIAL_LIGHT_GRID_SHARED_GLSL
