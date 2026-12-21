#ifndef SPATIAL_LIGHT_GRID_COMMON_GLSL
#define SPATIAL_LIGHT_GRID_COMMON_GLSL

#include "spatial_light_grid_shared.glsl"
#include "light_tree_common.glsl"

#ifndef UBO_FLAG_SPATIAL_LIGHT_GRID
#define UBO_FLAG_SPATIAL_LIGHT_GRID (1u << 22u)
#endif
#define WAVEFRONT_HAS_SPATIAL_LIGHT_GRID 1
#define WAVEFRONT_HAS_SLG_CASCADES 1

layout(std430, binding = 57) readonly buffer SpatialLightGridBuffer {
    SpatialLightGridHeader header;
    uint lightRank[];
} spatialLightGrid;

layout(std430, binding = 60) readonly buffer SpatialLightCascadesBuffer {
    SpatialLightGridCell cascadeCells[];
} spatialLightCascades;

layout(std430, binding = 61) coherent buffer SpatialLightVisFeedbackBuffer {
    SpatialLightVisFeedbackEntry visFeedback[];
} spatialLightVisFeedback;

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
    float fluxScale = 1.0;
    if (lType == 1u) {
        float outerCos = lights[lightIdx].v.w;
        float solidOverPi = (outerCos <= -0.99) ? 4.0 : max(2.0 * (1.0 - clamp(outerCos, -1.0, 1.0)), 0.05);
        fluxScale = 1.0 / solidOverPi;
        if (outerCos > -0.99) {
            float cosSpot = dot(-toL / max(dist, 1e-4), lights[lightIdx].normal.xyz);
            dirFactor = evalSpotLightFactor(cosSpot, lights[lightIdx].u.w, outerCos);
            if (dirFactor <= 0.0) return 0.0;
        }
    } else if (lType == 0u || lType == 3u) {
        if (dot(-toL, lights[lightIdx].normal.xyz) <= 0.0) return 0.0;
    }

    float minDistSq = max(radMin.y * radMin.y, 1.0);
    return (flux * fluxScale * win * dirFactor) / max(distSq, minDistSq);
}

// Lightweight 32B-only LightTree node importance (never fetches 128B Light records -> keeps shade kernels <= 96 VGPRs / 16 waves per SIMD).
float evalSlgTreeNodeWeight(in LightTreeNode node, vec3 x) {
    uint cw = node.extentConeChild.w;
    if (cw == LIGHT_TREE_INVALID_CHILD || node.centerFlux.w <= 1e-7) {
        return 0.0;
    }
    vec2 heXY = unpackHalf2x16(node.extentConeChild.x);
    vec2 heZC = unpackHalf2x16(node.extentConeChild.y);
    vec3 halfExt = vec3(heXY.x, heXY.y, heZC.x);
    vec3 toNode = node.centerFlux.xyz - x;
    vec3 delta = max(abs(toNode) - halfExt, vec3(0.0));
    float distSq = max(dot(delta, delta), 1.0);

    float win = 1.0;
    if ((cw & LIGHT_TREE_LEAF_BIT) == 0u) {
        uint radCode14 = (cw >> 17u) & 0x3FFFu;
        if (radCode14 != 0u) {
            float maxEffRad = unpackHalf2x16(radCode14 << 1u).x;
            win = evalLightRangeWindow(sqrt(dot(delta, delta)), maxEffRad);
            if (win <= 0.0) return 0.0;
        }
    }

    float coneCos = heZC.y;
    float cosCone = 1.0;
    if (coneCos > -0.99) {
        float centerDistSq = dot(toNode, toNode);
        if (centerDistSq > 1e-8) {
            vec3 dir = toNode * inversesqrt(centerDistSq);
            vec3 coneAxis = unpackOct32(node.extentConeChild.z);
            float cosLightDir = dot(coneAxis, -dir);
            cosCone = clamp((cosLightDir - coneCos) / max(1.0 - coneCos, 1e-3), 0.05, 1.0);
        }
    }
    return (node.centerFlux.w * win * cosCone) / distSq;
}

float lookupSpatialLightVisWeight(vec3 x, uint cascadeLvl, float baseCellSize, uint lightIdx) {
    vec3 worldPos = x + vec3(
        uintBitsToFloat(spatialLightGrid.header.pad[0]),
        0.0,
        uintBitsToFloat(spatialLightGrid.header.pad[1])
    );
    uint h = computeSpatialLightVisHash(worldPos, cascadeLvl, baseCellSize, lightIdx);
    SpatialLightVisFeedbackEntry fb = spatialLightVisFeedback.visFeedback[h]; // immutable Bank 0
    return evalSpatialLightVisWeight(fb.selectedCount, fb.visibleCount);
}

void recordSpatialLightVisFeedback(vec3 x, uint lightIdx, bool wasVisible) {
    // 1-in-16 rotating Wave32 lane subsampling eliminates atomic L2 contention while collecting smooth world-space visibility
    if ((gl_SubgroupInvocationID & 15u) != (ubo.frameIndex & 15u)) {
        return;
    }
    if (uint(lights[lightIdx].position.w + 0.5) == 2u) {
        return;
    }
    vec3 camPos = spatialLightGrid.header.gridOriginAndCellSize.xyz;
    float baseCellSize = spatialLightGrid.header.gridOriginAndCellSize.w;
    uint lvl = 0u;
    uint cCell = spatialLightCascadeCellIndex(x, camPos, baseCellSize, lvl);
    if (cCell == 0xFFFFFFFFu) {
        return;
    }
    vec3 worldPos = x + vec3(
        uintBitsToFloat(spatialLightGrid.header.pad[0]),
        0.0,
        uintBitsToFloat(spatialLightGrid.header.pad[1])
    );
    uint h = computeSpatialLightVisHash(worldPos, lvl, baseCellSize, lightIdx);
    uint writeIdx = SLG_VIS_HASH_ENTRIES + h; // atomic Bank 1 (snapshotted next frame)
    atomicAdd(spatialLightVisFeedback.visFeedback[writeIdx].selectedCount, 1u);
    if (wasVisible) {
        atomicAdd(spatialLightVisFeedback.visFeedback[writeIdx].visibleCount, 1u);
    }
}

void descendSpatialLightCluster(
    uint startNodeIdx,
    uint treeDepth,
    vec3 x,
    inout uint seed,
    out uint outLightIdx,
    out float outCondPdf
) {
    uint d = uint(findMSB(3u * startNodeIdx + 1u)) >> 1u;
    uint remDepth = (treeDepth > d) ? (treeDepth - d) : 0u;
    uint curr = startNodeIdx;
    float pathProb = 1.0;

    for (uint step = 0u; step < remDepth; ++step) {
        uint firstChild = 4u * curr + 1u;
        uint validMask = 0u;
        vec4 imp = vec4(0.0);
        for (uint c = 0u; c < 4u; ++c) {
            LightTreeNode cn = lightNodes[firstChild + c];
            if (cn.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) {
                validMask |= (1u << c);
                imp[c] = evalSlgTreeNodeWeight(cn, x);
            }
        }
        if (validMask == 0u) {
            break;
        }
        vec4 p = normalizeLightTreeChildProbs4(imp, validMask);
        uint sel = 0u;
        float pSel = p.x;
        float r = randFloat(seed);
        if (r < p.x && (validMask & 1u) != 0u) {
            sel = 0u;
            pSel = p.x;
        } else if (r < (p.x + p.y) && (validMask & 2u) != 0u) {
            sel = 1u;
            pSel = p.y;
        } else if (r < (p.x + p.y + p.z) && (validMask & 4u) != 0u) {
            sel = 2u;
            pSel = p.z;
        } else if ((validMask & 8u) != 0u) {
            sel = 3u;
            pSel = p.w;
        } else if ((validMask & 4u) != 0u) {
            sel = 2u;
            pSel = p.z;
        } else if ((validMask & 2u) != 0u) {
            sel = 1u;
            pSel = p.y;
        }
        pathProb *= pSel;
        curr = firstChild + sel;
    }

    uint leafWord = lightNodes[curr].extentConeChild.w;
    outLightIdx = leafWord & 0x3FFFFFFFu;
    outCondPdf = max(pathProb, 1e-20);
}

float spatialLightClusterDescentPdf(uint startNodeIdx, uint targetRank, uint treeDepth, vec3 x) {
    uint d = uint(findMSB(3u * startNodeIdx + 1u)) >> 1u;
    if (d >= treeDepth) {
        return 0.0;
    }
    uint remDepth = treeDepth - d;
    uint curr = startNodeIdx;
    float p = 1.0;

    for (uint step = 0u; step < remDepth; ++step) {
        uint shift = 2u * (remDepth - 1u - step);
        uint choice = (targetRank >> shift) & 3u;
        uint firstChild = 4u * curr + 1u;
        uint validMask = 0u;
        vec4 imp = vec4(0.0);
        for (uint c = 0u; c < 4u; ++c) {
            LightTreeNode cn = lightNodes[firstChild + c];
            if (cn.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) {
                validMask |= (1u << c);
                imp[c] = evalSlgTreeNodeWeight(cn, x);
            }
        }
        if (((validMask >> choice) & 1u) == 0u) {
            return 0.0;
        }
        vec4 probs = normalizeLightTreeChildProbs4(imp, validMask);
        float pChoice = (choice == 0u) ? probs.x :
                        (choice == 1u) ? probs.y :
                        (choice == 2u) ? probs.z : probs.w;
        p *= pChoice;
        curr = firstChild + choice;
    }
    return max(p, 1e-20);
}

bool sampleSpatialLightGrid(vec3 x, inout uint seed, out uint outIdx, out float outPdf) {
    vec3 camPos = spatialLightGrid.header.gridOriginAndCellSize.xyz;
    float baseCellSize = spatialLightGrid.header.gridOriginAndCellSize.w;
    uint treeDepth = spatialLightGrid.header.gridDimsAndGlobalCount.x;
    uint localTotal = spatialLightGrid.header.gridDimsAndGlobalCount.z;
    uint gCount = min(spatialLightGrid.header.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);

    uint lvl = 0u;
    uint cCell = spatialLightCascadeCellIndex(x, camPos, baseCellSize, lvl);
    bool useRootFallback = (cCell == 0xFFFFFFFFu);
    uint lCount = useRootFallback
        ? ((localTotal > 0u) ? 1u : 0u)
        : min(spatialLightCascades.cascadeCells[cCell].count, SLG_MAX_LIGHTS_PER_CELL);

    float wSum = 0.0;
    uint selEntry = 0u;
    float selW = 0.0;

    uint totalCount = gCount + lCount;
    for (uint k = 0u; k < totalCount; ++k) {
        uint entry;
        if (k < gCount) {
            entry = spatialLightGrid.header.globalLightIndices[k];
        } else if (useRootFallback) {
            uint rw = lightNodes[0u].extentConeChild.w;
            entry = ((rw & LIGHT_TREE_LEAF_BIT) != 0u) ? (rw & 0x3FFFFFFFu) : (SLG_CLUSTER_ENTRY_BIT | 0u);
        } else {
            entry = spatialLightCascades.cascadeCells[cCell].lightIndices[k - gCount];
        }

        float w = 0.0;
        if ((entry & SLG_CLUSTER_ENTRY_BIT) != 0u) {
            w = evalSlgTreeNodeWeight(lightNodes[entry & 0x7FFFFFFFu], x);
        } else {
            w = evalSpatialGridLightWeightIdx(entry, x);
            if (w > 0.0 && k >= gCount && !useRootFallback) {
                w *= lookupSpatialLightVisWeight(x, lvl, baseCellSize, entry);
            }
        }

        if (w > 0.0) {
            wSum += w;
            if (randFloat(seed) * wSum <= w) {
                selEntry = entry;
                selW = w;
            }
        }
    }

    if (wSum <= 0.0 || selW <= 0.0) {
        outIdx = 0u;
        outPdf = 0.0;
        return false;
    }

    float entryProb = selW / wSum;
    if ((selEntry & SLG_CLUSTER_ENTRY_BIT) != 0u) {
        float condPdf = 1.0;
        descendSpatialLightCluster(selEntry & 0x7FFFFFFFu, treeDepth, x, seed, outIdx, condPdf);
        outPdf = max(entryProb * condPdf, 1e-20);
    } else {
        outIdx = selEntry;
        outPdf = max(entryProb, 1e-20);
    }
    return true;
}

float spatialLightGridSelectPdf(uint lightIdx, vec3 x) {
    bool isDir = (uint(lights[lightIdx].position.w + 0.5) == 2u);
    uint targetRank = (!isDir && lightIdx < SLG_MAX_HIERARCHY_LIGHTS)
        ? spatialLightGrid.lightRank[lightIdx]
        : 0xFFFFFFFFu;
    if (!isDir && targetRank == 0xFFFFFFFFu) {
        return 0.0;
    }

    vec3 camPos = spatialLightGrid.header.gridOriginAndCellSize.xyz;
    float baseCellSize = spatialLightGrid.header.gridOriginAndCellSize.w;
    uint treeDepth = spatialLightGrid.header.gridDimsAndGlobalCount.x;
    uint localTotal = spatialLightGrid.header.gridDimsAndGlobalCount.z;
    uint gCount = min(spatialLightGrid.header.gridDimsAndGlobalCount.w, SLG_MAX_GLOBAL_LIGHTS);

    uint lvl = 0u;
    uint cCell = spatialLightCascadeCellIndex(x, camPos, baseCellSize, lvl);
    bool useRootFallback = (cCell == 0xFFFFFFFFu);
    uint lCount = useRootFallback
        ? ((localTotal > 0u) ? 1u : 0u)
        : min(spatialLightCascades.cascadeCells[cCell].count, SLG_MAX_LIGHTS_PER_CELL);

    float wSum = 0.0;
    float targetEntryW = 0.0;
    uint totalCount = gCount + lCount;

    for (uint k = 0u; k < totalCount; ++k) {
        uint entry;
        if (k < gCount) {
            entry = spatialLightGrid.header.globalLightIndices[k];
        } else if (useRootFallback) {
            uint rw = lightNodes[0u].extentConeChild.w;
            entry = ((rw & LIGHT_TREE_LEAF_BIT) != 0u) ? (rw & 0x3FFFFFFFu) : (SLG_CLUSTER_ENTRY_BIT | 0u);
        } else {
            entry = spatialLightCascades.cascadeCells[cCell].lightIndices[k - gCount];
        }

        if ((entry & SLG_CLUSTER_ENTRY_BIT) != 0u) {
            uint nIdx = entry & 0x7FFFFFFFu;
            float w = evalSlgTreeNodeWeight(lightNodes[nIdx], x);
            wSum += w;
            if (!isDir && w > 0.0) {
                uint d = uint(findMSB(3u * nIdx + 1u)) >> 1u;
                if (d < treeDepth) {
                    uint remD = treeDepth - d;
                    uint idxInLvl = nIdx - slgTreeLevelOffset(d);
                    if ((targetRank >> (2u * remD)) == idxInLvl) {
                        targetEntryW += w * spatialLightClusterDescentPdf(nIdx, targetRank, treeDepth, x);
                    }
                }
            }
        } else {
            float w = evalSpatialGridLightWeightIdx(entry, x);
            if (w > 0.0 && k >= gCount && !useRootFallback) {
                w *= lookupSpatialLightVisWeight(x, lvl, baseCellSize, entry);
            }
            wSum += w;
            if (entry == lightIdx) {
                targetEntryW += w;
            }
        }
    }

    if (wSum <= 0.0 || targetEntryW <= 0.0) {
        return 0.0;
    }
    return max(targetEntryW / wSum, 1e-20);
}

#endif // SPATIAL_LIGHT_GRID_COMMON_GLSL
