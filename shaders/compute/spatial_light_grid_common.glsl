#ifndef SPATIAL_LIGHT_GRID_COMMON_GLSL
#define SPATIAL_LIGHT_GRID_COMMON_GLSL

#include "spatial_light_grid_shared.glsl"

#ifndef UBO_FLAG_SPATIAL_LIGHT_GRID
#define UBO_FLAG_SPATIAL_LIGHT_GRID (1u << 22u)
#endif
#define WAVEFRONT_HAS_SPATIAL_LIGHT_GRID 1

layout(std430, binding = 57) readonly buffer SpatialLightGridBuffer {
    SpatialLightGridHeader header;
    SpatialLightGridCell cells[];
} spatialLightGrid;

float evalLightRangeWindow(float dist, float effRadius) {
    if (effRadius <= 0.0) return 1.0;
    if (dist >= effRadius) return 0.0;
    float r = dist / effRadius;
    float r2 = r * r;
    float w = max(1.0 - r2 * r2, 0.0);
    return w * w;
}

float evalSpotLightFactor(float cosSpot, float innerCos, float outerCos) {
    if (outerCos <= -0.99) return 1.0;
    if (cosSpot < outerCos) return 0.0;
    return clamp((cosSpot - outerCos) / max(innerCos - outerCos, 1e-4), 0.0, 1.0);
}

float evalLightMinDistSq(in Light l) {
    return max(l.pad1.y * l.pad1.y, 1e-4);
}

float evalSpatialGridLightWeightIdx(uint lightIdx, vec3 x) {
    float flux = max(lights[lightIdx].sampling.w, 0.0);
    if (flux <= 1e-7) return 0.0;

    vec4 posW = lights[lightIdx].position;
    uint lType = uint(posW.w + 0.5);
    if (lType == 2u /* DIRECTIONAL */) {
        return flux;
    }

    vec2 radMin = lights[lightIdx].pad1.xy;
    vec3 pos = posW.xyz;
    if (lType == 0u) {
        pos += 0.5 * (lights[lightIdx].u.xyz + lights[lightIdx].v.xyz);
    } else if (lType == 3u) {
        pos += (lights[lightIdx].u.xyz + lights[lightIdx].v.xyz) * 0.33333334;
    }

    vec3 toL = pos - x;
    float distSq = dot(toL, toL);
    float dist = sqrt(max(distSq, 1e-8));
    float win = evalLightRangeWindow(dist, radMin.x);
    if (win <= 0.0) return 0.0;

    float dirFactor = 1.0;
    if (lType == 1u) {
        float outerCos = lights[lightIdx].v.w;
        if (outerCos > -0.99) {
            float cosSpot = dot(-toL / max(dist, 1e-4), lights[lightIdx].normal.xyz);
            dirFactor = evalSpotLightFactor(cosSpot, lights[lightIdx].u.w, outerCos);
            if (dirFactor <= 0.0) return 0.0;
        }
    } else if (lType == 0u || lType == 3u) {
        if (dot(-toL, lights[lightIdx].normal.xyz) <= 0.0) return 0.0;
    }

    float minDistSq = max(radMin.y * radMin.y, 1.0);
    return (flux * win * dirFactor) / max(distSq, minDistSq);
}

uint spatialLightGridCellIndex(vec3 x) {
    vec3 origin = spatialLightGrid.header.gridOriginAndCellSize.xyz;
    float cellSize = spatialLightGrid.header.gridOriginAndCellSize.w;
    if (cellSize <= 0.0) return 0xFFFFFFFFu;

    ivec3 c = ivec3(floor((x - origin) / cellSize));
    ivec3 dims = ivec3(spatialLightGrid.header.gridDimsAndGlobalCount.xyz);
    if (any(lessThan(c, ivec3(0))) || any(greaterThanEqual(c, dims))) {
        return 0xFFFFFFFFu;
    }
    return (uint(c.z) * uint(dims.y) + uint(c.y)) * uint(dims.x) + uint(c.x);
}

bool sampleSpatialLightGrid(vec3 x, inout uint seed, out uint outIdx, out float outPdf) {
    float wSum = 0.0;
    uint selIdx = 0u;
    float selW = 0.0;

    uint gCount = min(spatialLightGrid.header.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);
    uint cellIdx = spatialLightGridCellIndex(x);
    uint lCount = (cellIdx != 0xFFFFFFFFu)
        ? min(spatialLightGrid.cells[cellIdx].count, SLG_MAX_LIGHTS_PER_CELL)
        : 0u;

    uint totalCount = gCount + lCount;
    for (uint k = 0u; k < totalCount; ++k) {
        uint idx = (k < gCount)
            ? spatialLightGrid.header.globalLightIndices[k]
            : spatialLightGrid.cells[cellIdx].lightIndices[k - gCount];
        float w = evalSpatialGridLightWeightIdx(idx, x);
        if (w > 0.0) {
            wSum += w;
            if (randFloat(seed) * wSum <= w) {
                selIdx = idx;
                selW = w;
            }
        }
    }

    if (wSum <= 0.0 || selW <= 0.0) {
        outIdx = 0u;
        outPdf = 0.0;
        return false;
    }

    outIdx = selIdx;
    outPdf = max(selW / wSum, 1e-20);
    return true;
}

float spatialLightGridSelectPdf(uint lightIdx, vec3 x) {
    float wTarget = evalSpatialGridLightWeightIdx(lightIdx, x);
    if (wTarget <= 0.0) return 0.0;

    float wSum = 0.0;
    uint gCount = min(spatialLightGrid.header.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);
    uint cellIdx = spatialLightGridCellIndex(x);
    uint lCount = (cellIdx != 0xFFFFFFFFu)
        ? min(spatialLightGrid.cells[cellIdx].count, SLG_MAX_LIGHTS_PER_CELL)
        : 0u;

    uint totalCount = gCount + lCount;
    for (uint k = 0u; k < totalCount; ++k) {
        uint idx = (k < gCount)
            ? spatialLightGrid.header.globalLightIndices[k]
            : spatialLightGrid.cells[cellIdx].lightIndices[k - gCount];
        wSum += evalSpatialGridLightWeightIdx(idx, x);
    }

    if (wSum <= 0.0) return 0.0;
    return max(wTarget / wSum, 1e-20);
}

#endif // SPATIAL_LIGHT_GRID_COMMON_GLSL
