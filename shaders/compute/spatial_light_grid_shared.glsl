#ifndef SPATIAL_LIGHT_GRID_SHARED_GLSL
#define SPATIAL_LIGHT_GRID_SHARED_GLSL

// Legacy flat-grid dimensions retained only for backward-compatible constants
#define SLG_GRID_DIM_X 32u
#define SLG_GRID_DIM_Y 16u
#define SLG_GRID_DIM_Z 32u
#define SLG_TOTAL_CELLS (SLG_GRID_DIM_X * SLG_GRID_DIM_Y * SLG_GRID_DIM_Z)
#define SLG_MAX_LIGHTS_PER_CELL 31u
#define SLG_MAX_GLOBAL_LIGHTS 16u
#define SLG_DEFAULT_CELL_SIZE 24.0f

// High bit on SpatialLightGridCell::lightIndices[] entries:
//   bit 31 == 0 -> direct leaf lightIdx in LightsBuffer
//   bit 31 == 1 -> LightTree macro-cluster nodeIdx = (entry & 0x7FFFFFFFu) in LightTreeBuffer
#define SLG_CLUSTER_ENTRY_BIT 0x80000000u

// Unified Multi-Scale Camera-Centered Cluster-Cut Cascades (0.1m indoor -> ±32.8km open world):
// 14 cascades x (8 x 4 x 8 = 256) cells = 3,584 cells (448 KB total),
// cell size doubling outward from 1.0 m (±4 m XZ, ±2 m Y) to 8,192 m (±32,768 m XZ, ±16,384 m Y).
// Points beyond ±32.8 km fall back seamlessly to the GPU LightTree root node (O(log4 N)).
#define SLG_CASCADE_COUNT 14u
#define SLG_CASCADE_DIM_X 8u
#define SLG_CASCADE_DIM_Y 4u
#define SLG_CASCADE_DIM_Z 8u
#define SLG_CASCADE_CELLS_PER_LEVEL (SLG_CASCADE_DIM_X * SLG_CASCADE_DIM_Y * SLG_CASCADE_DIM_Z)
#define SLG_CASCADE_TOTAL_CELLS (SLG_CASCADE_COUNT * SLG_CASCADE_CELLS_PER_LEVEL)
#define SLG_CASCADE_BASE_CELL_SIZE 1.0f

// Complete implicit 4-ary GPU Log-Morton LightTree capacity (depth D <= 8 -> up to 65,536 local lights):
// Total nodes across depths 0..8 = (4^9 - 1) / 3 = 87,381, padded to 87,384 (2.67 MB at 32 B/node).
#define SLG_MAX_HIERARCHY_LIGHTS 65536u
#define SLG_MAX_TREE_DEPTH 8u
#define SLG_MAX_LIGHT_TREE_NODES 87384u

// World-snapped double-banked Bayesian visibility feedback hash table:
// Bank 0 [0 .. SLG_VIS_HASH_ENTRIES - 1]: immutable read-only snapshot during Wavefront (exact MIS w_NEE + w_BSDF == 1)
// Bank 1 [SLG_VIS_HASH_ENTRIES .. 2*SLG_VIS_HASH_ENTRIES - 1]: live atomic accumulators, snapshotted & EMA-decayed in build_light_grid
#define SLG_VIS_HASH_ENTRIES 32768u
#define SLG_VIS_TOTAL_BUFFER_ENTRIES (SLG_VIS_HASH_ENTRIES * 2u)

#ifdef __cplusplus
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>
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

// 128-byte RDNA4 cache-line aligned spatial light hierarchy header
// gridOriginAndCellSize:   xyz = cameraPos (render space), w = cascadeBaseCellSize
// gridDimsAndGlobalCount:  x = treeDepth (0..8), y = treeLeafOffset, z = sortedLocalCount, w = globalLightCount
// statsAndParams:          x = numLights, y = overflowCellCount (0), z = totalBinnedEntries, w = maxCellOccupancy
// pad[0..1]:               floatBitsToUint(worldOrigin.x), floatBitsToUint(worldOrigin.z)
// pad[2]:                  totalClusterEntries emitted across cascade cells
// pad[3]:                  activeTreeNodeSpan (treeLeafOffset + 4^treeDepth)
struct SpatialLightGridHeader {
    slg_vec4 gridOriginAndCellSize;
    slg_uvec4 gridDimsAndGlobalCount;
    slg_uvec4 statsAndParams;
    slg_uint globalLightIndices[SLG_MAX_GLOBAL_LIGHTS]; // 64 bytes
    slg_uint pad[4];                                    // 16 bytes
};

// 128-byte RDNA4 cache-line aligned cascade cell (stores leaf lightIdx or SLG_CLUSTER_ENTRY_BIT | nodeIdx)
struct SpatialLightGridCell {
    slg_uint count;
    slg_uint lightIndices[SLG_MAX_LIGHTS_PER_CELL];
};

// 32-byte push constants for build_light_grid.comp
struct SpatialLightGridBuildPC {
    slg_vec4 gridOriginAndCellSize; // xyz = cameraPos, w = cascadeBaseCellSize
    slg_uint numLights;
    slg_uint pad0;                  // stageParam: radix shift | (srcIsB << 8), or pull-up level d
    slg_uint pad1;                  // treeParams: (treeDepth & 0xFFFF) | (numSortWGs << 16)
    slg_uint pad2;                  // worldOriginPacked: int16(round(worldOrigin.x / 4)) | (int16(round(worldOrigin.z / 4)) << 16)
};

// 8-byte Bayesian visibility feedback entry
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
static_assert(SLG_CASCADE_TOTAL_CELLS == 3584u, "SLG_CASCADE_TOTAL_CELLS must be 3584");

/// Starting node offset of depth d (0 <= d <= 8) in a complete 4-ary BFS LightTree.
inline constexpr uint32_t slgTreeLevelOffsetCpu(uint32_t d) noexcept {
    return ((1u << (2u * d)) - 1u) / 3u;
}

/// Smallest complete 4-ary tree depth D in [0, SLG_MAX_TREE_DEPTH] such that 4^D >= max(1, count).
inline constexpr uint32_t slgComputeTreeDepthCpu(uint32_t count) noexcept {
    uint32_t d = 0u;
    uint32_t cap = 1u;
    while (cap < count && d < SLG_MAX_TREE_DEPTH) {
        cap <<= 2u;
        ++d;
    }
    return d;
}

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

/// World-snapped visibility feedback hash slot in [0, SLG_VIS_HASH_ENTRIES - 1].
inline uint32_t computeSpatialLightVisHashCpu(const glm::vec3& worldPos,
                                              uint32_t cascadeLevel,
                                              float baseCellSize,
                                              uint32_t lightIdx) noexcept {
    const float cellSize = std::max(baseCellSize * static_cast<float>(1u << std::min(cascadeLevel, 20u)), 1.0f);
    const glm::ivec3 wc(glm::floor(worldPos / cellSize));
    uint32_t h = static_cast<uint32_t>(wc.x) * 73856093u ^
                 static_cast<uint32_t>(wc.y) * 19349663u ^
                 static_cast<uint32_t>(wc.z) * 83492791u ^
                 (cascadeLevel * 2654435761u) ^
                 (lightIdx * 1664525u + 1013904223u);
    h = (h ^ 61u) ^ (h >> 16u);
    h *= 9u;
    h = h ^ (h >> 4u);
    h *= 0x27d4eb2du;
    h = h ^ (h >> 15u);
    return h & (SLG_VIS_HASH_ENTRIES - 1u);
}

/// Computes the finest nested cascade index + flat cell index containing worldPos.
/// Returns UINT32_MAX if outside the outermost cascade (±32.8 km at baseCellSize = 1.0 m).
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
uint slgTreeLevelOffset(uint d) {
    return ((1u << (2u * d)) - 1u) / 3u;
}

float evalSpatialLightVisWeight(uint selectedCount, uint visibleCount) {
    const float prior = 2.0;
    float sel = float(selectedCount);
    float vis = float(min(visibleCount, selectedCount));
    return clamp((vis + prior) / (sel + prior), 0.10, 1.0);
}

uint computeSpatialLightVisHash(vec3 worldPos, uint cascadeLevel, float baseCellSize, uint lightIdx) {
    float cellSize = max(baseCellSize * float(1u << min(cascadeLevel, 20u)), 1.0);
    ivec3 wc = ivec3(floor(worldPos / cellSize));
    uint h = uint(wc.x) * 73856093u ^
             uint(wc.y) * 19349663u ^
             uint(wc.z) * 83492791u ^
             (cascadeLevel * 2654435761u) ^
             (lightIdx * 1664525u + 1013904223u);
    h = (h ^ 61u) ^ (h >> 16u);
    h *= 9u;
    h = h ^ (h >> 4u);
    h *= 0x27d4eb2du;
    h = h ^ (h >> 15u);
    return h & (SLG_VIS_HASH_ENTRIES - 1u);
}

uint spatialLightCascadeCellIndex(vec3 worldPos, vec3 camPos, float baseCellSize, out uint outCascadeLevel) {
    outCascadeLevel = 0u;
    if (baseCellSize <= 0.0) return 0xFFFFFFFFu;
    const vec3 halfCells = vec3(float(SLG_CASCADE_DIM_X), float(SLG_CASCADE_DIM_Y), float(SLG_CASCADE_DIM_Z)) * 0.5;

    // Exact analytic lower-bound cascade level: level L covers at most (< 5*S in XZ, < 3*S in Y) from camPos,
    // and guarantees coverage by at most lvlMin + 2 (reducing 14 unrolled loop steps to at most 3 checks).
    vec3 rel = abs(worldPos - camPos) / baseCellSize;
    float rOuter = max(max(rel.x, rel.z) * 0.2, rel.y * 0.33333334);
    uint lvlMin = (rOuter >= 1.0) ? min(uint(findMSB(uint(min(rOuter, 1e8)))) + 1u, SLG_CASCADE_COUNT) : 0u;
    float cellSize = baseCellSize * float(1u << min(lvlMin, 20u));

    for (uint step = 0u; step < 3u; ++step) {
        uint lvl = lvlMin + step;
        if (lvl >= SLG_CASCADE_COUNT) break;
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
