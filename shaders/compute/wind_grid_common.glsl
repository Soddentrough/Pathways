#ifndef WIND_GRID_COMMON_GLSL
#define WIND_GRID_COMMON_GLSL

#include "wind_grid_shared.glsl"

// Expects `WIND_CELL_ARRAY` to be defined as the WindCellGPU[] buffer identifier
// (e.g. `#define WIND_CELL_ARRAY prevCells` before including, or defaults to `windCells`).
#ifndef WIND_CELL_ARRAY
#define WIND_CELL_ARRAY windCells
#endif

vec4 sampleWindGridBilinearOrigin(vec2 worldXZ, vec2 gridOriginXZ, float cellSize, uint gridDim, vec2 fallbackAmbient) {
    vec4 ambientFallback = vec4(fallbackAmbient, length(fallbackAmbient), 0.0);
    if (cellSize <= 1e-5 || gridDim < 2u) {
        return ambientFallback;
    }

    vec2 localCoord = (worldXZ - gridOriginXZ) / cellSize - vec2(0.5);
    float maxCoord = float(gridDim - 1u);

    // Smooth 10% edge fade so objects near/outside grid boundary transition seamlessly to ambient wind.
    vec2 normPos = (worldXZ - gridOriginXZ) / (cellSize * float(gridDim));
    float edgeDist = min(min(normPos.x, 1.0 - normPos.x), min(normPos.y, 1.0 - normPos.y));
    if (edgeDist <= 0.0) {
        return ambientFallback;
    }
    float blendW = smoothstep(0.0, 0.10, edgeDist);

    vec2 clamped = clamp(localCoord, vec2(0.0), vec2(maxCoord));
    ivec2 i0 = ivec2(floor(clamped));
    ivec2 i1 = min(i0 + ivec2(1), ivec2(int(gridDim) - 1));
    vec2 f = clamp(clamped - vec2(i0), vec2(0.0), vec2(1.0));

    uint stride = gridDim;
    vec4 c00 = WIND_CELL_ARRAY[uint(i0.y) * stride + uint(i0.x)].state;
    vec4 c10 = WIND_CELL_ARRAY[uint(i0.y) * stride + uint(i1.x)].state;
    vec4 c01 = WIND_CELL_ARRAY[uint(i1.y) * stride + uint(i0.x)].state;
    vec4 c11 = WIND_CELL_ARRAY[uint(i1.y) * stride + uint(i1.x)].state;

    vec4 bilinear = mix(mix(c00, c10, f.x), mix(c01, c11, f.x), f.y);
    return mix(ambientFallback, bilinear, blendW);
}

vec4 sampleWindGridBilinear(vec2 worldXZ, WindGridHeader hdr) {
    return sampleWindGridBilinearOrigin(
        worldXZ, hdr.originCellSize.xy, hdr.cellAndAmbient.x, hdr.gridMeta.x, hdr.cellAndAmbient.yz);
}

#endif // WIND_GRID_COMMON_GLSL
