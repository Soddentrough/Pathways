#ifndef SPATIAL_LIGHT_GRID_SHARED_GLSL
#define SPATIAL_LIGHT_GRID_SHARED_GLSL

#define SLG_GRID_DIM_X 32u
#define SLG_GRID_DIM_Y 16u
#define SLG_GRID_DIM_Z 32u
#define SLG_TOTAL_CELLS (SLG_GRID_DIM_X * SLG_GRID_DIM_Y * SLG_GRID_DIM_Z)
#define SLG_MAX_LIGHTS_PER_CELL 31u
#define SLG_MAX_GLOBAL_LIGHTS 16u
#define SLG_DEFAULT_CELL_SIZE 24.0f

// Nested camera-centered light cascades (GPC 2026 scalable path tracing):
// 6 cascades x (8 x 4 x 8) cells, cell size doubling outward from 8m to 256m
// (±32m indoor-fine up to ±1024m city/horizon coverage in only 192 KB of cell data).
#define SLG_CASCADE_COUNT 6u
#define SLG_CASCADE_DIM_X 8u
#define SLG_CASCADE_DIM_Y 4u
#define SLG_CASCADE_DIM_Z 8u
#define SLG_CASCADE_CELLS_PER_LEVEL (SLG_CASCADE_DIM_X * SLG_CASCADE_DIM_Y * SLG_CASCADE_DIM_Z)
#define SLG_CASCADE_TOTAL_CELLS (SLG_CASCADE_COUNT * SLG_CASCADE_CELLS_PER_LEVEL)
#define SLG_CASCADE_BASE_CELL_SIZE 8.0f

#ifdef __cplusplus
#include <glm/glm.hpp>
#include <algorithm>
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
// pad0: bit 0 = enable nested cascade binning (camera pos reconstructed from gridOrigin + halfExtent)
// pad1: floatBitsToUint(cascadeBaseCellSize) when > 0, else SLG_CASCADE_BASE_CELL_SIZE
// pad2: feedback buffer decay shift (unused in base pass, reserved for cascade feedback reset)
struct SpatialLightGridBuildPC {
    slg_vec4 gridOriginAndCellSize;
    slg_uint numLights;
    slg_uint pad0;
    slg_uint pad1;
    slg_uint pad2;
};

// 8-byte per-(cascadeCell, lightSlot) visibility feedback entry.
// Tracks how often a light was selected after resampling vs. how often it passed
// the shadow ray test, modulating next frame's NEE selection weight with a safe
// Bayesian prior & exploration floor so shadowed lights never cause bias.
struct SpatialLightVisFeedbackEntry {
    slg_uint selectedCount;
    slg_uint visibleCount;
};

#ifdef __cplusplus
static_assert(sizeof(SpatialLightGridHeader) == 128, "SpatialLightGridHeader must be 128 bytes");
static_assert(sizeof(SpatialLightGridCell) == 128, "SpatialLightGridCell must be 128 bytes");
static_assert(sizeof(SpatialLightGridBuildPC) == 32, "SpatialLightGridBuildPC must be 32 bytes");
static_assert(sizeof(SpatialLightVisFeedbackEntry) == 8, "SpatialLightVisFeedbackEntry must be 8 bytes");
static_assert(SLG_TOTAL_CELLS == 16384u, "SLG_TOTAL_CELLS must be 16384");
static_assert(SLG_CASCADE_TOTAL_CELLS == 1536u, "SLG_CASCADE_TOTAL_CELLS must be 1536");

/// Bayesian-smoothed visibility weight factor in [0.10, 1.0].
inline float evalSpatialLightVisWeightCpu(uint32_t selectedCount,
                                          uint32_t visibleCount,
                                          float prior = 2.0f,
                                          float minFloor = 0.10f) noexcept {
    const float sel = static_cast<float>(selectedCount);
    const float vis = static_cast<float>(std::min(visibleCount, selectedCount));
    const float ratio = (vis + prior) / (sel + prior);
    return std::clamp(ratio, minFloor, 1.0f);
}

/// Computes the finest nested cascade index + flat cell index containing worldPos.
/// Returns UINT32_MAX if outside the outermost cascade.
inline uint32_t computeSpatialLightCascadeCellCpu(const glm::vec3& worldPos,
                                                  const glm::vec3& cameraPos,
                                                  float baseCellSize = SLG_CASCADE_BASE_CELL_SIZE,
                                                  uint32_t* outCascadeLevel = nullptr) noexcept {
    if (baseCellSize <= 0.0f) return UINT32_MAX;
    const glm::vec3 halfCells(
        static_cast<float>(SLG_CASCADE_DIM_X) * 0.5f,
        static_cast<float>(SLG_CASCADE_DIM_Y) * 0.5f,
        static_cast<float>(SLG_CASCADE_DIM_Z) * 0.5f
    );
    float cellSize = baseCellSize;
    for (uint32_t lvl = 0u; lvl < SLG_CASCADE_COUNT; ++lvl) {
        const glm::vec3 snappedOrigin = (glm::floor(cameraPos / cellSize) - halfCells) * cellSize;
        const glm::ivec3 c = glm::ivec3(glm::floor((worldPos - snappedOrigin) / cellSize));
        if (c.x >= 0 && c.x < static_cast<int>(SLG_CASCADE_DIM_X) &&
            c.y >= 0 && c.y < static_cast<int>(SLG_CASCADE_DIM_Y) &&
            c.z >= 0 && c.z < static_cast<int>(SLG_CASCADE_DIM_Z)) {
            if (outCascadeLevel) *outCascadeLevel = lvl;
            const uint32_t localIdx =
                (static_cast<uint32_t>(c.z) * SLG_CASCADE_DIM_Y + static_cast<uint32_t>(c.y)) *
                SLG_CASCADE_DIM_X + static_cast<uint32_t>(c.x);
            return lvl * SLG_CASCADE_CELLS_PER_LEVEL + localIdx;
        }
        cellSize *= 2.0f;
    }
    return UINT32_MAX;
}
} // namespace pathways
#else
float evalSpatialLightVisWeight(uint selectedCount, uint visibleCount) {
    const float prior = 2.0;
    float sel = float(selectedCount);
    float vis = float(min(visibleCount, selectedCount));
    return clamp((vis + prior) / (sel + prior), 0.10, 1.0);
}

uint spatialLightCascadeCellIndex(vec3 worldPos, vec3 camPos, float baseCellSize, out uint outCascadeLevel) {
    outCascadeLevel = 0u;
    if (baseCellSize <= 0.0) return 0xFFFFFFFFu;
    const vec3 halfCells = vec3(float(SLG_CASCADE_DIM_X), float(SLG_CASCADE_DIM_Y), float(SLG_CASCADE_DIM_Z)) * 0.5;
    float cellSize = baseCellSize;
    for (uint lvl = 0u; lvl < SLG_CASCADE_COUNT; ++lvl) {
        vec3 snappedOrigin = (floor(camPos / cellSize) - halfCells) * cellSize;
        ivec3 c = ivec3(floor((worldPos - snappedOrigin) / cellSize));
        if (all(greaterThanEqual(c, ivec3(0))) &&
            all(lessThan(c, ivec3(int(SLG_CASCADE_DIM_X), int(SLG_CASCADE_DIM_Y), int(SLG_CASCADE_DIM_Z))))) {
            outCascadeLevel = lvl;
            uint localIdx = (uint(c.z) * SLG_CASCADE_DIM_Y + uint(c.y)) * SLG_CASCADE_DIM_X + uint(c.x);
            return lvl * SLG_CASCADE_CELLS_PER_LEVEL + localIdx;
        }
        cellSize *= 2.0;
    }
    return 0xFFFFFFFFu;
}

#undef slg_uint
#undef slg_vec4
#undef slg_uvec4
#endif

#endif // SPATIAL_LIGHT_GRID_SHARED_GLSL
