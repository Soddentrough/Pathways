// Hybrid Inline Shadow Ray Evaluation for Primary Hit Points (Bounce 0)
// Evaluates direct shadow occlusion via hardware rayQueryEXT directly on-chip.
//
// Occlusion semantics must match wavefront_shadow.comp: by default every surface
// occludes except alpha cutouts (unbiased: BSDF-sampled paths refract through /
// terminate on dielectrics and emitters). UBO bit 26 (--transparent-shadows) is the
// biased fast mode in which dielectrics and emissives do not occlude NEE.

#ifndef SIMPLE_OPAQUE_INLINE_SHADOW
#define SIMPLE_OPAQUE_INLINE_SHADOW 0
#endif

#ifdef USE_GLOBAL_RAY_QUERY
#define LOCAL_RQ_DECL /* reuse g_rq */
#define RQ_OBJ g_rq
#else
#define LOCAL_RQ_DECL rayQueryEXT rq;
#define RQ_OBJ rq
#endif

bool traceShadowRayInline(vec3 origin, vec3 dir, float maxDist, bool hasNonOpaque, uint numOpaqueTriangles) {
    bool transparentShadows = (ubo.flags & (1u << 26)) != 0u;
    uint shadowLodHash = floatBitsToUint(origin.x) ^ (floatBitsToUint(origin.z) * 1664525u) ^ (ubo.frameIndex * 2654435761u);
    float segMax = maxDist - EPSILON * 2.0;
    if (segMax <= EPSILON) {
        return false;
    }
#if SIMPLE_OPAQUE_INLINE_SHADOW
    bool simpleOpaque = true;
    uint baseMask = (transparentShadows && hasNonOpaque) ? RAY_MASK_OPAQUE : RAY_MASK_ALL;
#else
    bool enableCaustics = (ubo.flags & (1u << 8)) != 0u && (ubo.flags & (1u << 6)) != 0u;
    bool hasAlphaShadow = (ubo.flags & (1u << 27)) != 0u;
    bool simpleOpaque = !hasAlphaShadow && (!transparentShadows || !enableCaustics);
    uint baseMask = (simpleOpaque && transparentShadows && hasNonOpaque) ? RAY_MASK_OPAQUE : RAY_MASK_ALL;
#endif
    uint rayMask = computeStochasticLodRayMask(baseMask, ubo.flags, shadowLodHash);

    if (simpleOpaque) {
        LOCAL_RQ_DECL
        uint rqFlags = gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT;
        bool occluded = false;
#ifdef WAVEFRONT_HAS_PROXY_TLAS
        if ((ubo.flags & UBO_FLAG_PROXY_BVH) != 0u) {
#if defined(IS_TAIL_MEGAKERNEL) && IS_TAIL_MEGAKERNEL
            rayQueryInitializeEXT(RQ_OBJ, proxyTopLevelAS, rqFlags, rayMask, origin, EPSILON, dir, segMax);
            rayQueryProceedEXT(RQ_OBJ);
            occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
#else
            vec3 camDelta = origin - ubo.position.xyz;
            if (dot(camDelta, camDelta) >= (96.0 * 96.0)) {
                rayQueryInitializeEXT(RQ_OBJ, proxyTopLevelAS, rqFlags, rayMask, origin, EPSILON, dir, segMax);
                rayQueryProceedEXT(RQ_OBJ);
                occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
            } else {
                float nearMax = min(segMax, 64.0);
                rayQueryInitializeEXT(RQ_OBJ, topLevelAS, rqFlags, rayMask, origin, EPSILON, dir, nearMax);
                rayQueryProceedEXT(RQ_OBJ);
                occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
                if (!occluded && segMax > 64.0) {
                    rayQueryInitializeEXT(RQ_OBJ, proxyTopLevelAS, rqFlags, rayMask, origin, 62.0, dir, segMax);
                    rayQueryProceedEXT(RQ_OBJ);
                    occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
                }
            }
#endif
        } else {
            rayQueryInitializeEXT(RQ_OBJ, topLevelAS, rqFlags, rayMask, origin, EPSILON, dir, segMax);
            rayQueryProceedEXT(RQ_OBJ);
            occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
        }
#else
        rayQueryInitializeEXT(RQ_OBJ, topLevelAS, rqFlags, rayMask, origin, EPSILON, dir, segMax);
        rayQueryProceedEXT(RQ_OBJ);
        occluded = (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
#endif
        return occluded;
    }

#if SIMPLE_OPAQUE_INLINE_SHADOW
    return false;
#else
    LOCAL_RQ_DECL
    uint rqFlags = gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT
                 | (transparentShadows ? gl_RayFlagsNoOpaqueEXT : 0u);
    rayQueryInitializeEXT(RQ_OBJ, topLevelAS, rqFlags, rayMask, origin, EPSILON, dir, segMax);
    while (rayQueryProceedEXT(RQ_OBJ)) {
        if (rayQueryGetIntersectionTypeEXT(RQ_OBJ, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint instIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(RQ_OBJ, false);
            uint geomIdx = rayQueryGetIntersectionGeometryIndexEXT(RQ_OBJ, false);
            uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(RQ_OBJ, false);
            InstanceGPU inst = instances[instIdx];
            uint triIdx = inst.firstTriangle + ((geomIdx == 0u) ? primIdx : (primIdx + inst.numOpaqueTriangles));
            Triangle candTri = fetchInstanceTriangle(inst, triIdx);
            uint matId = candTri.materialId + inst.materialOffset;
            uint arch = materialArchetypes[matId];
            ShadeMaterial sm = shadeMaterials[matId];
            if (transparentShadows) {
                if (arch == 3u || (!enableCaustics && arch == 2u)) {
                    continue;
                }
                if (enableCaustics && arch == 2u) {
                    if (smIsThin(sm)) {
                        continue;
                    }
                }
            }
            uint alphaMode = smGetAlphaMode(sm);
            if (alphaMode != 0u) {
                vec2 bary = rayQueryGetIntersectionBarycentricsEXT(RQ_OBJ, false);
                float cw = 1.0 - bary.x - bary.y;
                vec2 cuv = cw * vec2(candTri.uv0x, candTri.uv0y)
                         + bary.x * vec2(candTri.uv1x, candTri.uv1y)
                         + bary.y * vec2(candTri.uv2x, candTri.uv2y);
                float calpha = sm.albedo.a;
                uint albTex = smGetAlbedoTex(sm);
                if (albTex > 0u && albTex <= PATHWAYS_MAX_SCENE_TEXTURES) {
                    calpha *= SAMPLE_SCENE_TEXTURE(albTex, cuv).a;
                }
                float cutoff = (alphaMode == 1u) ? smGetAlphaCutoff(sm) : 0.5;
                if (calpha < cutoff) {
                    continue;
                }
            }
            rayQueryConfirmIntersectionEXT(RQ_OBJ);
            rayQueryTerminateEXT(RQ_OBJ);
        }
    }
    return (rayQueryGetIntersectionTypeEXT(RQ_OBJ, true) != gl_RayQueryCommittedIntersectionNoneEXT);
#endif
}
