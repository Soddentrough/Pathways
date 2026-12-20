#ifndef SHADING_CORE_GLSL
#define SHADING_CORE_GLSL

// =============================================================================
// Shared Wavefront Traversal & NEE Core (Phase 4)
// =============================================================================
// Requires before inclusion:
//   - wavefront_common.glsl
//   - CameraUBO `ubo` (with `.flags`)
//   - topLevelAS, triangles[], spheres[], instances[], shadeMaterials[],
//     DECLARE_SCENE_TEXTURES_BINDING(8)
// Optional (when SHADING_CORE_ENABLE_NEE is defined):
//   - lights[], lightNodes[], bsdf_standard.glsl, mis_common.glsl
// =============================================================================

#ifndef ENABLE_ALPHA_MASK
#define ENABLE_ALPHA_MASK 1
#endif

#ifndef SHADING_CORE_SKIP_SCENE_HIT
void traceSingleAsMasked(
    in accelerationStructureEXT targetAS,
    vec3 origin,
    vec3 dir,
    float tMin,
    uint rayMask,
    inout float closestT,
    inout int closestTri,
    inout vec2 closestBary,
    inout uint hitInstIdx,
    inout uint hitInstMatOffset,
    inout mat4x3 hitO2w,
    inout mat4x3 hitW2o
) {
    rayQueryEXT rq;
#if ENABLE_ALPHA_MASK
    bool hasAlphaMask = (ubo.flags & (1u << 10)) != 0u;
    if (!hasAlphaMask) {
        rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsOpaqueEXT, rayMask, origin, tMin, dir, closestT);
        rayQueryProceedEXT(rq);
    } else {
        rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsNoneEXT, rayMask, origin, tMin, dir, closestT);
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint cInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint cGeomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
                uint cPrimIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                InstanceGPU cInst = instances[cInstIdx];
                uint cTriIdx = cInst.firstTriangle + ((cGeomIdx == 0u) ? cPrimIdx : (cPrimIdx + cInst.numOpaqueTriangles));
                Triangle cTri = fetchInstanceTriangle(cInst, cTriIdx);
                uint cMatId = cTri.materialId + cInst.materialOffset;
                ShadeMaterial sm = shadeMaterials[cMatId];
                if (smGetAlphaMode(sm) == 1u /* ALPHA_MODE_MASK */) {
                    vec2 cBary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                    float cw = 1.0 - cBary.x - cBary.y;
                    vec2 cUv = cw * vec2(cTri.uv0x, cTri.uv0y)
                             + cBary.x * vec2(cTri.uv1x, cTri.uv1y)
                             + cBary.y * vec2(cTri.uv2x, cTri.uv2y);
                    float cAlpha = sm.albedo.a;
                    uint albTex = smGetAlbedoTex(sm);
                    if (albTex > 0u && albTex <= PATHWAYS_MAX_SCENE_TEXTURES) {
                        cAlpha *= SAMPLE_SCENE_TEXTURE(albTex, cUv).a;
                    }
                    if (cAlpha < smGetAlphaCutoff(sm)) {
                        continue;
                    }
                }
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
#else
    rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsOpaqueEXT, rayMask, origin, tMin, dir, closestT);
    rayQueryProceedEXT(rq);
#endif

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        closestT = rayQueryGetIntersectionTEXT(rq, true);
        hitInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        InstanceGPU inst = instances[hitInstIdx];
        hitInstMatOffset = inst.materialOffset;
        closestTri = int(inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles)));
        closestBary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        hitO2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        hitW2o = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
    }
}

#ifdef ENABLE_RAY_TRACING_POSITION_FETCH
// Exact object-space hit reconstruction using VK_KHR_ray_tracing_position_fetch (zero extra vertex buffer reads).
void traceSingleAsWithPositionFetch(
    in accelerationStructureEXT targetAS,
    vec3 origin,
    vec3 dir,
    float tMin,
    uint rayMask,
    inout float closestT,
    inout int closestTri,
    inout vec2 closestBary,
    inout uint hitInstIdx,
    inout uint hitInstMatOffset,
    inout mat4x3 hitO2w,
    inout mat4x3 hitW2o,
    out vec3 outExactWorldPos
) {
    outExactWorldPos = origin + dir * closestT;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsOpaqueEXT, rayMask, origin, tMin, dir, closestT);
    rayQueryProceedEXT(rq);
    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        closestT = rayQueryGetIntersectionTEXT(rq, true);
        hitInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        InstanceGPU inst = instances[hitInstIdx];
        hitInstMatOffset = inst.materialOffset;
        closestTri = int(inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles)));
        closestBary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        hitO2w = rayQueryGetIntersectionObjectToWorldEXT(rq, true);
        hitW2o = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
        vec3 triVerts[3];
        rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, triVerts);
        float w = 1.0 - closestBary.x - closestBary.y;
        vec3 objPos = w * triVerts[0] + closestBary.x * triVerts[1] + closestBary.y * triVerts[2];
        outExactWorldPos = hitO2w * vec4(objPos, 1.0);
    }
}
#endif

void traceSingleAsCompactMasked(
    in accelerationStructureEXT targetAS,
    vec3 origin,
    vec3 dir,
    float tMin,
    uint rayMask,
    inout float closestT,
    inout int closestTri,
    inout vec2 closestBary,
    inout uint hitInstIdx,
    inout uint hitInstMatOffset,
    inout uint64_t hitTriBufAddr
) {
    rayQueryEXT rq;
#if ENABLE_ALPHA_MASK
    bool hasAlphaMask = (ubo.flags & (1u << 10)) != 0u;
    if (!hasAlphaMask) {
        rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT, rayMask, origin, tMin, dir, closestT);
        rayQueryProceedEXT(rq);
    } else {
        rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsSkipClosestHitShaderEXT, rayMask, origin, tMin, dir, closestT);
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint cInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint cGeomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
                uint cPrimIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                InstanceGPU cInst = instances[cInstIdx];
                uint cTriIdx = cInst.firstTriangle + ((cGeomIdx == 0u) ? cPrimIdx : (cPrimIdx + cInst.numOpaqueTriangles));
                Triangle cTri = fetchInstanceTriangle(cInst, cTriIdx);
                uint cMatId = cTri.materialId + cInst.materialOffset;
                ShadeMaterial sm = shadeMaterials[cMatId];
                if (smGetAlphaMode(sm) == 1u /* ALPHA_MODE_MASK */) {
                    vec2 cBary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                    float cw = 1.0 - cBary.x - cBary.y;
                    vec2 cUv = cw * vec2(cTri.uv0x, cTri.uv0y)
                             + cBary.x * vec2(cTri.uv1x, cTri.uv1y)
                             + cBary.y * vec2(cTri.uv2x, cTri.uv2y);
                    float cAlpha = sm.albedo.a;
                    uint albTex = smGetAlbedoTex(sm);
                    if (albTex > 0u && albTex <= PATHWAYS_MAX_SCENE_TEXTURES) {
                        cAlpha *= SAMPLE_SCENE_TEXTURE(albTex, cUv).a;
                    }
                    if (cAlpha < smGetAlphaCutoff(sm)) {
                        continue;
                    }
                }
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
#else
    rayQueryInitializeEXT(rq, targetAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT, rayMask, origin, tMin, dir, closestT);
    rayQueryProceedEXT(rq);
#endif

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        closestT = rayQueryGetIntersectionTEXT(rq, true);
        hitInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        InstanceGPU inst = instances[hitInstIdx];
        hitInstMatOffset = inst.materialOffset;
        hitTriBufAddr = inst.triangleBufferAddress;
        closestTri = int(inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles)));
        closestBary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    }
}

void traceClosestSceneHitCompactMasked(
    vec3 origin,
    vec3 dir,
    float tMin,
    float tMax,
    uint rayMask,
    out float closestT,
    out int closestTri,
    out vec2 closestBary,
    out uint hitInstIdx,
    out uint hitInstMatOffset,
    out uint64_t hitTriBufAddr
) {
    closestT = tMax;
    closestTri = -1;
    closestBary = vec2(0.0);
    hitInstIdx = 0u;
    hitInstMatOffset = 0u;
    hitTriBufAddr = 0ul;

#ifdef WAVEFRONT_HAS_PROXY_TLAS
    const bool useProxyBvh = (WF_SPEC_NO_PROXY_BVH == 0u) && ((ubo.flags & UBO_FLAG_PROXY_BVH) != 0u);
    if (useProxyBvh) {
        traceSingleAsCompactMasked(proxyTopLevelAS, origin, dir, tMin, rayMask,
                                   closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitTriBufAddr);
        return;
    }
#endif
#ifdef WAVEFRONT_HAS_DYNAMIC_TLAS
    if ((ubo.flags & UBO_FLAG_DYNAMIC_TLAS) != 0u) {
        traceSingleAsCompactMasked(activeDynamicTlas, origin, dir, tMin, rayMask,
                                   closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitTriBufAddr);
    }
#endif
    traceSingleAsCompactMasked(topLevelAS, origin, dir, tMin, rayMask,
                               closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitTriBufAddr);
}

void traceClosestSceneHitMasked(
    vec3 origin,
    vec3 dir,
    float tMin,
    float tMax,
    uint rayMask,
    out float closestT,
    out int closestTri,
    out vec2 closestBary,
    out uint hitInstIdx,
    out uint hitInstMatOffset,
    out mat4x3 hitO2w,
    out mat4x3 hitW2o
) {
    closestT = tMax;
    closestTri = -1;
    closestBary = vec2(0.0);
    hitInstIdx = 0u;
    hitInstMatOffset = 0u;
    hitO2w = mat4x3(1.0);
    hitW2o = mat4x3(1.0);

#ifdef WAVEFRONT_HAS_PROXY_TLAS
    const bool useProxyBvh = (WF_SPEC_NO_PROXY_BVH == 0u) && ((ubo.flags & UBO_FLAG_PROXY_BVH) != 0u);
    if (useProxyBvh) {
        traceSingleAsMasked(proxyTopLevelAS, origin, dir, tMin, rayMask,
                            closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitO2w, hitW2o);
        return;
    }
#endif
#ifdef WAVEFRONT_HAS_DYNAMIC_TLAS
    if ((ubo.flags & UBO_FLAG_DYNAMIC_TLAS) != 0u) {
        traceSingleAsMasked(activeDynamicTlas, origin, dir, tMin, rayMask,
                            closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitO2w, hitW2o);
    }
#endif
    traceSingleAsMasked(topLevelAS, origin, dir, tMin, rayMask,
                        closestT, closestTri, closestBary, hitInstIdx, hitInstMatOffset, hitO2w, hitW2o);
}

void traceClosestSceneHit(
    vec3 origin,
    vec3 dir,
    float tMin,
    float tMax,
    out float closestT,
    out int closestTri,
    out vec2 closestBary,
    out uint hitInstIdx,
    out uint hitInstMatOffset,
    out mat4x3 hitO2w,
    out mat4x3 hitW2o
) {
    traceClosestSceneHitMasked(
        origin, dir, tMin, tMax, RAY_MASK_ALL,
        closestT, closestTri, closestBary,
        hitInstIdx, hitInstMatOffset, hitO2w, hitW2o
    );
}

void traceClosestSceneHitCompact(
    vec3 origin,
    vec3 dir,
    float tMin,
    float tMax,
    out float closestT,
    out int closestTri,
    out vec2 closestBary,
    out uint hitInstIdx,
    out uint hitInstMatOffset
) {
    closestT = tMax;
    closestTri = -1;
    closestBary = vec2(0.0);
    hitInstIdx = 0u;
    hitInstMatOffset = 0u;

    rayQueryEXT rq;
#if ENABLE_ALPHA_MASK
    bool hasAlphaMask = (ubo.flags & (1u << 10)) != 0u;
    if (!hasAlphaMask) {
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
        rayQueryProceedEXT(rq);
    } else {
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsNoneEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint cInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint cGeomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
                uint cPrimIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                InstanceGPU cInst = instances[cInstIdx];
                uint cTriIdx = cInst.firstTriangle + ((cGeomIdx == 0u) ? cPrimIdx : (cPrimIdx + cInst.numOpaqueTriangles));
                Triangle cTri = fetchInstanceTriangle(cInst, cTriIdx);
                uint cMatId = cTri.materialId + cInst.materialOffset;
                ShadeMaterial sm = shadeMaterials[cMatId];
                if (smGetAlphaMode(sm) == 1u /* ALPHA_MODE_MASK */) {
                    vec2 cBary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                    float cw = 1.0 - cBary.x - cBary.y;
                    vec2 cUv = cw * vec2(cTri.uv0x, cTri.uv0y)
                             + cBary.x * vec2(cTri.uv1x, cTri.uv1y)
                             + cBary.y * vec2(cTri.uv2x, cTri.uv2y);
                    float cAlpha = sm.albedo.a;
                    uint albTex = smGetAlbedoTex(sm);
                    if (albTex > 0u && albTex <= PATHWAYS_MAX_SCENE_TEXTURES) {
                        cAlpha *= SAMPLE_SCENE_TEXTURE(albTex, cUv).a;
                    }
                    if (cAlpha < smGetAlphaCutoff(sm)) {
                        continue;
                    }
                }
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
#else
    rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
    rayQueryProceedEXT(rq);
#endif

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        closestT = rayQueryGetIntersectionTEXT(rq, true);
        hitInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        InstanceGPU inst = instances[hitInstIdx];
        hitInstMatOffset = inst.materialOffset;
        closestTri = int(inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles)));
        closestBary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
    }
}

void traceClosestSceneHitWithMotion(
    vec3 origin,
    vec3 dir,
    float tMin,
    float tMax,
    out float closestT,
    out int closestTri,
    out vec2 closestBary,
    out uint hitInstIdx,
    out uint hitInstMatOffset,
    out vec3 outWorldMotion
) {
    closestT = tMax;
    closestTri = -1;
    closestBary = vec2(0.0);
    hitInstIdx = 0u;
    hitInstMatOffset = 0u;
    outWorldMotion = vec3(0.0);

    rayQueryEXT rq;
#if ENABLE_ALPHA_MASK
    bool hasAlphaMask = (ubo.flags & (1u << 10)) != 0u;
    if (!hasAlphaMask) {
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
        rayQueryProceedEXT(rq);
    } else {
        rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsNoneEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint cInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint cGeomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, false);
                uint cPrimIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                InstanceGPU cInst = instances[cInstIdx];
                uint cTriIdx = cInst.firstTriangle + ((cGeomIdx == 0u) ? cPrimIdx : (cPrimIdx + cInst.numOpaqueTriangles));
                Triangle cTri = fetchInstanceTriangle(cInst, cTriIdx);
                uint cMatId = cTri.materialId + cInst.materialOffset;
                ShadeMaterial sm = shadeMaterials[cMatId];
                if (smGetAlphaMode(sm) == 1u /* ALPHA_MODE_MASK */) {
                    vec2 cBary = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                    float cw = 1.0 - cBary.x - cBary.y;
                    vec2 cUv = cw * vec2(cTri.uv0x, cTri.uv0y)
                             + cBary.x * vec2(cTri.uv1x, cTri.uv1y)
                             + cBary.y * vec2(cTri.uv2x, cTri.uv2y);
                    float cAlpha = sm.albedo.a;
                    uint albTex = smGetAlbedoTex(sm);
                    if (albTex > 0u && albTex <= PATHWAYS_MAX_SCENE_TEXTURES) {
                        cAlpha *= SAMPLE_SCENE_TEXTURE(albTex, cUv).a;
                    }
                    if (cAlpha < smGetAlphaCutoff(sm)) {
                        continue;
                    }
                }
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
    }
#else
    rayQueryInitializeEXT(rq, topLevelAS, gl_RayFlagsOpaqueEXT, RAY_MASK_ALL, origin, tMin, dir, closestT);
    rayQueryProceedEXT(rq);
#endif

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        closestT = rayQueryGetIntersectionTEXT(rq, true);
        hitInstIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        InstanceGPU inst = instances[hitInstIdx];
        hitInstMatOffset = inst.materialOffset;
        closestTri = int(inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles)));
        closestBary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        if (inst.transform != inst.invTransform) {
            vec3 hitPt = origin + closestT * dir;
            mat4x3 w2o = rayQueryGetIntersectionWorldToObjectEXT(rq, true);
            vec3 localPos = w2o * vec4(hitPt, 1.0);
            outWorldMotion = (inst.invTransform * vec4(localPos, 1.0)).xyz - hitPt;
        }
    }
}
#endif // SHADING_CORE_SKIP_SCENE_HIT

#ifdef SHADING_CORE_ENABLE_NEE
bool evalStandardDirectNEEScaled(
    StdBsdf bsdf,
    vec3 hitPoint,
    vec3 hitNormal,
    vec3 V,
    uint numLights,
    float envIntensity,
    uint numCandidates,
    bool canContinue,
    float lightSampleScale,
    inout uint seed,
    out vec3 outShadowOrigin,
    out vec3 outLightDir,
    out float outLightDist,
    out vec3 outDiffContrib,
    out vec3 outSpecContrib
) {
    outShadowOrigin = vec3(0.0);
    outLightDir = vec3(0.0);
    outLightDist = 0.0;
    outDiffContrib = vec3(0.0);
    outSpecContrib = vec3(0.0);

    float pEnv = (envNeeActive() && envIntensity > 0.0)
        ? ((numLights == 0u) ? 1.0 : envNeeSelectProb())
        : 0.0;
    if (numLights == 0u && pEnv <= 0.0) return false;

    bool useLightTree = ((ubo.flags & UBO_FLAG_LIGHT_TREE) != 0u) && (numLights > 1u);
    uint M = max(numCandidates, 1u);
    float wSum = 0.0;
    float selTarget = 0.0;
    vec3 selDiffScaled = vec3(0.0);
    vec3 selSpecScaled = vec3(0.0);
    vec3 selDir = vec3(0.0);
    float selDist = 0.0;

    for (uint c = 0u; c < M; ++c) {
        bool pickEnv = (numLights == 0u) || (pEnv > 0.0 && randFloat(seed) < pEnv);
        uint lightIdx = RESTIR_LIGHT_IDX_ENV;
        float lightPickPdf = pEnv;
        vec3 lightDir = vec3(0.0, 1.0, 0.0);
        float lightDist = 0.0;
        vec3 candEmission = vec3(0.0);
        float candPdfSolidAngle = 1.0;
        uint lightType = 2u;
        bool validCand = false;

        if (pickEnv) {
            vec2 envUv;
            if (sampleEnvMapImportance(randVec3(seed), lightDir, envUv, candPdfSolidAngle)) {
                candEmission = textureLod(environmentMap, envUv, 0.0).rgb * envIntensity;
                lightDist = 10000.0;
                validCand = true;
            }
        } else {
            float explicitPickPdf = 1.0;
#ifdef WAVEFRONT_HAS_SPATIAL_LIGHT_GRID
            if ((ubo.flags & UBO_FLAG_SPATIAL_LIGHT_GRID) != 0u) {
                if (!sampleSpatialLightGrid(hitPoint, seed, lightIdx, explicitPickPdf)) {
                    continue;
                }
            } else
#endif
            if (useLightTree) {
                SAMPLE_LIGHT_TREE(numLights, hitPoint, hitNormal, seed, lightIdx, explicitPickPdf);
            } else {
                SAMPLE_LIGHT_ALIAS(numLights, seed, lightIdx, explicitPickPdf);
            }
            lightPickPdf = explicitPickPdf * max(1.0 - pEnv, 1e-20);
            Light light = lights[lightIdx];
            lightType = uint(light.position.w + 0.5);
            candEmission = light.emission.rgb;

            if (lightType == 2u /* DIRECTIONAL */) {
                lightDir = normalize(light.normal.xyz);
                lightDist = 10000.0;
                candPdfSolidAngle = 1.0;
                validCand = true;
            } else if (lightType == 1u /* SPOT */) {
                vec3 toLight = light.position.xyz - hitPoint;
                float distSq = max(dot(toLight, toLight), 1e-4);
                lightDist = sqrt(distSq);
                lightDir = toLight / lightDist;
                float thetaCos = dot(-lightDir, light.normal.xyz);
                float innerCos = light.u.w;
                float outerCos = light.v.w;
                float spotAtten = (outerCos <= -0.99)
                    ? 1.0
                    : ((thetaCos >= outerCos) ? clamp((thetaCos - outerCos) / max(innerCos - outerCos, 1e-4), 0.0, 1.0) : 0.0);
                float rangeWin = 1.0;
                float minDistSq = 1e-4;
#ifdef WAVEFRONT_HAS_SPATIAL_LIGHT_GRID
                rangeWin = evalLightRangeWindow(lightDist, light.pad1.x);
                minDistSq = evalLightMinDistSq(light);
#endif
                if (spotAtten > 0.0 && rangeWin > 0.0) {
                    candEmission *= (spotAtten * rangeWin) / max(distSq, minDistSq);
                    candPdfSolidAngle = 1.0;
                    validCand = true;
                }
            } else /* AREA QUAD or AREA TRIANGLE */ {
                vec2 ruv = randVec2(seed);
                if (lightType == 3u /* AREA TRIANGLE */) {
                    float r1 = sqrt(ruv.x);
                    ruv = vec2(1.0 - r1, ruv.y * r1);
                }
                vec3 lightPos = light.position.xyz + light.u.xyz * ruv.x + light.v.xyz * ruv.y;
                vec3 toLight = lightPos - hitPoint;
                float distSq = max(dot(toLight, toLight), 1e-4);
                lightDist = sqrt(distSq);
                lightDir = toLight / lightDist;
                float cosLight = dot(light.normal.xyz, -lightDir);
                float rangeWin = 1.0;
#ifdef WAVEFRONT_HAS_SPATIAL_LIGHT_GRID
                rangeWin = evalLightRangeWindow(lightDist, light.pad1.x);
#endif
                if (cosLight > 0.0 && light.emission.w > 0.0 && rangeWin > 0.0) {
                    candEmission *= rangeWin;
                    candPdfSolidAngle = distSq / max(light.emission.w * cosLight, 1e-12);
                    validCand = true;
                }
            }
        }

        if (!validCand) continue;

        float bsdfPdf = 0.0;
        vec3 specFCos = vec3(0.0);
        vec3 totalFCos = stdBsdfEvalSplit(bsdf, hitNormal, V, lightDir, bsdfPdf, specFCos);
        if (dot(totalFCos, totalFCos) <= 1e-14) continue;

        float sourcePdf = max(candPdfSolidAngle * lightPickPdf, 1e-20);
        float misW = pickEnv
            ? envNeeMisWeightScaled(sourcePdf, bsdfPdf, canContinue, lightSampleScale)
            : ((lightType == 0u || lightType == 3u)
                ? neeMisWeightScaled(lightIdx, sourcePdf, bsdfPdf, canContinue, lightSampleScale)
                : 1.0);
        if (misW <= 0.0) continue;

        vec3 candDiff = max(totalFCos - specFCos, vec3(0.0)) * candEmission * misW;
        vec3 candSpec = specFCos * candEmission * misW;
        float pHat = max(dot(candDiff + candSpec, vec3(0.2126, 0.7152, 0.0722)), 0.0);
        if (pHat <= 0.0) continue;

        float risW = pHat / sourcePdf;
        wSum += risW;
        if (randFloat(seed) * wSum <= risW || selTarget <= 0.0) {
            selTarget = pHat;
            selDiffScaled = candDiff;
            selSpecScaled = candSpec;
            selDir = lightDir;
            selDist = lightDist;
        }
    }

    if (selTarget <= 0.0 || wSum <= 0.0) return false;
    float risScale = wSum / (float(M) * selTarget);
    vec3 nOff = (dot(hitNormal, selDir) >= 0.0) ? hitNormal : -hitNormal;
    outShadowOrigin = offsetRayOrigin(hitPoint, nOff);
    outLightDir = selDir;
    outLightDist = selDist;
    outDiffContrib = selDiffScaled * risScale;
    outSpecContrib = selSpecScaled * risScale;
    return true;
}

bool evalStandardDirectNEE(
    StdBsdf bsdf,
    vec3 hitPoint,
    vec3 hitNormal,
    vec3 V,
    uint numLights,
    float envIntensity,
    uint numCandidates,
    bool canContinue,
    inout uint seed,
    out vec3 outShadowOrigin,
    out vec3 outLightDir,
    out float outLightDist,
    out vec3 outDiffContrib,
    out vec3 outSpecContrib
) {
    return evalStandardDirectNEEScaled(
        bsdf, hitPoint, hitNormal, V, numLights, envIntensity, numCandidates, canContinue, 1.0, seed,
        outShadowOrigin, outLightDir, outLightDist, outDiffContrib, outSpecContrib
    );
}
#endif // SHADING_CORE_ENABLE_NEE

#endif // SHADING_CORE_GLSL
