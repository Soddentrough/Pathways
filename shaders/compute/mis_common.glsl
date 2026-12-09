#ifndef MIS_COMMON_GLSL
#define MIS_COMMON_GLSL

#include "env_importance.glsl"

// =============================================================================
// Consistent NEE <-> BSDF-sampling multiple importance sampling (plan P1a).
// =============================================================================
// The balance heuristic is unbiased only when, for every emitter point y seen
// from a vertex x, the NEE weight and the BSDF-hit weight are computed from
// the SAME pair of densities and therefore sum to exactly one:
//
//   w_light(y) = p_l(y) / (p_l(y) + p_b(y)),  w_bsdf(y) = p_b(y) / (p_l(y) + p_b(y))
//
//   p_l = lightSelectPdf(i, x) * d^2 / (A_i * cosL)    (solid-angle measure)
//   p_b = quantized mixture pdf of the BSDF sampler at x
//
// The BSDF side learns p_b through the ray state (12-bit log2 code, see
// packRayState); NEE quantizes its p_b with the same codec so both sides use
// bit-identical values. RIS on the NEE side does not change this: the RIS
// estimator is unbiased for ∫ f·w_light for any target function.
//
// Emitter triangles carry their light index in Triangle.padding0
// (src/scene/LightMapping.hpp):
//   TRI_LIGHT_NONE      no light covers it -> BSDF hit is the only estimator
//   lightIdx + 1        balance heuristic against light lightIdx
//   TRI_LIGHT_NEE_ONLY  NEE owns it (light without LIGHT_FLAG_MIS) -> weight 0
//
// Known approximation: the BSDF side evaluates p_l from the epsilon-offset ray
// origin, NEE from the surface point (relative error ~ EPSILON / distance).
//
// Requires before inclusion: `lights[]`, `lightNodes[]`, `triangles[]` storage
// buffers and the camera UBO `ubo` (for flags).
// =============================================================================

#define TRI_LIGHT_NONE        0u
#define TRI_LIGHT_NEE_ONLY    0xFFFFFFFFu
#define TRI_LIGHT_INSTANCED_BIT 0x80000000u // low 31 bits: quad index within the prototype
#define LIGHT_FLAG_MIS        1u
#define UBO_FLAG_DIRECT_LIGHT (1u << 0)
#define UBO_FLAG_INDIRECT_LIGHT (1u << 1)
#define UBO_FLAG_LIGHT_TREE   (1u << 7)
#define UBO_FLAG_REFERENCE    (1u << 25)
// Diagnostics only (PATHWAYS_DEBUG_STRATEGY env var, Engine.cpp): suppress one
// estimator so per-strategy energy / variance can be measured. Biased by design.
#define UBO_FLAG_DBG_NO_BSDF_EMIT (1u << 28) // drop emission found by BSDF-sampled rays (pdfCode != 0)
#define UBO_FLAG_DBG_NO_NEE_AREA  (1u << 29) // drop NEE to area lights

// ---- BSDF pdf codec (shared by NEE and the ray state) -----------------------
// code 0 is reserved for "no MIS at the previous vertex" (camera ray, delta
// lobe, or a shader that performs no NEE). Codes 1..4095 cover
// pdf in [2^-20, 2^44) with 1/64-octave (~1.1 %) steps.
uint encodeBsdfPdf(float pdf) {
    return envEncodeBsdfPdf(pdf);
}

float decodeBsdfPdf(uint code) {
    return envDecodeBsdfPdf(code);
}

float quantizeBsdfPdf(float pdf) {
    return decodeBsdfPdf(encodeBsdfPdf(pdf));
}

bool misReferenceMode() {
    return (ubo.flags & UBO_FLAG_REFERENCE) != 0u;
}

bool lightUsesMis(uint lightIdx) {
    return (floatBitsToUint(lights[lightIdx].pad0.x) & LIGHT_FLAG_MIS) != 0u;
}

// ---- Light selection pdf -----------------------------------------------------
// Replays the SAMPLE_LIGHT_TREE descent along the light's stored path
// (pad0.y = branch bits, 2 bits per level at depth d; pad0.z = depth; pad1.z = in-leaf pdf),
// using the exact same importance, fallback, clamping, and in-leaf PDF as SAMPLE_LIGHT_TREE.
float lightTreeSelectPdf(uint lightIdx, vec3 x) {
    uint bits = floatBitsToUint(lights[lightIdx].pad0.y);
    uint depth = floatBitsToUint(lights[lightIdx].pad0.z);
    if (depth > LIGHT_TREE_MAX_DEPTH) return 0.0;
    LightTreeNode n = lightNodes[0u];
    float p = 1.0;
    for (uint d = 0u; d < depth; ++d) {
        uint childWord = n.extentConeChild.w;
        if ((childWord & LIGHT_TREE_LEAF_BIT) != 0u || childWord == LIGHT_TREE_INVALID_CHILD) return 0.0;
        uint firstChild = childWord & 0x7FFFFFFFu;
        LightTreeNode c0 = lightNodes[firstChild];
        LightTreeNode c1 = lightNodes[firstChild + 1u];
        LightTreeNode c2 = lightNodes[firstChild + 2u];
        LightTreeNode c3 = lightNodes[firstChild + 3u];
        uint validMask =
            ((c0.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 1u : 0u) |
            ((c1.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 2u : 0u) |
            ((c2.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 4u : 0u) |
            ((c3.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 8u : 0u);
        vec4 imp = vec4(
            ((validMask & 1u) != 0u) ? evalLightTreeNodeImportance(x, vec3(0.0), c0) : 0.0,
            ((validMask & 2u) != 0u) ? evalLightTreeNodeImportance(x, vec3(0.0), c1) : 0.0,
            ((validMask & 4u) != 0u) ? evalLightTreeNodeImportance(x, vec3(0.0), c2) : 0.0,
            ((validMask & 8u) != 0u) ? evalLightTreeNodeImportance(x, vec3(0.0), c3) : 0.0
        );
        uint choice = (bits >> (2u * d)) & 3u;
        if (((validMask >> choice) & 1u) == 0u) return 0.0;
        vec4 probs = normalizeLightTreeChildProbs4(imp, validMask);
        float pChoice = (choice == 0u) ? probs.x :
                        (choice == 1u) ? probs.y :
                        (choice == 2u) ? probs.z : probs.w;
        p *= pChoice;
        n = lightNodes[firstChild + choice];
    }
    uint leafWord = n.extentConeChild.w;
    if ((leafWord & LIGHT_TREE_LEAF_BIT) == 0u) return 0.0;
    if ((leafWord & LIGHT_TREE_SINGLE_LEAF_BIT) != 0u) {
        if ((leafWord & 0x3FFFFFFFu) != lightIdx) return 0.0;
        return max(p, 1e-20);
    }
    float inLeafPdf = lights[lightIdx].pad1.z;
    if (inLeafPdf <= 0.0) return 0.0;
    return max(p * inLeafPdf, 1e-20);
}

float misLightSelectPdf(uint lightIdx, vec3 x, uint numLights) {
    float pExplicit = (numLights > 0u) ? max(1.0 - envNeeSelectProb(), 0.0) : 0.0;
    if (pExplicit <= 0.0) return 0.0;
    if (numLights <= 1u) return pExplicit;
#ifdef WAVEFRONT_HAS_SPATIAL_LIGHT_GRID
    if ((ubo.flags & UBO_FLAG_SPATIAL_LIGHT_GRID) != 0u) {
        return spatialLightGridSelectPdf(lightIdx, x) * pExplicit;
    }
#endif
    float condPdf = ((ubo.flags & UBO_FLAG_LIGHT_TREE) != 0u)
        ? lightTreeSelectPdf(lightIdx, x)
        : max(lights[lightIdx].sampling.z, 1e-20);
    return condPdf * pExplicit;
}

uint restirEffectiveLightCount(uint numLights) {
    return envNeeActive() ? max(numLights, 8u) : numLights;
}

// ---- NEE side ------------------------------------------------------------------
// lightPdfSolidAngle: the full NEE pdf of the sample (selection x area->solid
// angle), bsdfPdf: unquantized mixture pdf of the BSDF sampler at x.
// canContinue: whether this vertex can spawn a continuation ray at all
// (bounce + 1 < maxBounces). Both strategies must cover the same set of path
// lengths: on the last vertex BSDF sampling cannot reach a hittable emitter
// (and the BSDF-only reference cannot either), so NEE to MIS lights would add
// paths one segment longer than the budget -> weight 0. NEE-only lights keep
// weight 1 (they are NEE'd at every vertex in the reference as well).
// With indirect lighting disabled there is no BSDF strategy -> weight 1.
// Deterministic effective light-sample multiplier for Bounce-0 ReSTIR DI vs Bounce-1 BSDF emitter hits.
// Depends solely on uniform frame/scene parameters so NEE and BSDF-hit weights sum to 1.0 pointwise.
float restirDiMisLightScale(uint numLights) {
    uint effLights = restirEffectiveLightCount(numLights);
    float freshM = float(max(min(effLights, 8u), 1u));
    bool hasHistory = (ubo.frameIndex > 0u) && ((ubo.flags & (1u << 23)) == 0u);
    if (!hasHistory) return freshM;
    return min(freshM * 3.0, 40.0);
}

#ifndef ML_CAPTURE_ML_DENOISER_MASK
#define ML_CAPTURE_ML_DENOISER_MASK 12u
#endif

uint restirDiFreshM(uint numLights, uint captureMlData) {
    uint effLights = restirEffectiveLightCount(numLights);
    if ((captureMlData & ML_CAPTURE_ML_DENOISER_MASK) != 0u) return max(min(effLights, 8u), 1u);
    if (effLights <= 1u) return 1u;
    if (effLights > 4096u) {
        bool noHistory = (ubo.frameIndex == 0u) || ((ubo.flags & (1u << 23)) != 0u);
        return noHistory ? 4u : 2u;
    }
    return min(effLights, 8u);
}

float restirDiMisLightScale(uint numLights, uint captureMlData) {
    uint effLights = restirEffectiveLightCount(numLights);
    if ((captureMlData & ML_CAPTURE_ML_DENOISER_MASK) != 0u) return float(max(min(effLights, 8u), 1u));
    float freshM = float(restirDiFreshM(numLights, captureMlData));
    bool hasHistory = (ubo.frameIndex > 0u) && ((ubo.flags & (1u << 23)) == 0u);
    if (!hasHistory || effLights <= 4u) return freshM;
    if (captureMlData != 0u || effLights > 4096u) {
        return min(freshM * 2.5, 24.0);
    }
    return min(freshM * 4.0, 64.0);
}

uint restirSecondaryFreshM(uint bounce, uint numLights, bool isSpecularPath, uint captureMlData) {
    uint effLights = restirEffectiveLightCount(numLights);
    if (effLights <= 1u) return 1u;
    bool rawRestirMode = (captureMlData == 0u);
    if (effLights > 4096u) {
        if (bounce == 1u) {
            return isSpecularPath ? 2u : 1u;
        }
        return 1u;
    }
    if (bounce == 1u) {
        return min(effLights, isSpecularPath ? (rawRestirMode ? 8u : 6u) : (rawRestirMode ? 4u : 4u));
    }
    if (bounce == 2u) {
        return min(effLights, isSpecularPath ? 4u : 2u);
    }
    return min(effLights, 2u);
}

float restirSecondaryMisLightScale(uint spawnBounce, uint numLights, uint captureMlData, uint enableNrc) {
    uint effLights = restirEffectiveLightCount(numLights);
    if (captureMlData != 0u || enableNrc != 0u || effLights <= 1u) return 1.0;
    if ((ubo.flags & (1u << 9)) == 0u || (ubo.flags & (1u << 10)) != 0u) return 1.0;
    if (spawnBounce == 1u) {
        bool hasHistory = (ubo.frameIndex > 0u) && ((ubo.flags & (1u << 23)) == 0u);
        float freshM1 = float(restirSecondaryFreshM(1u, numLights, false, captureMlData));
        return (freshM1 <= 1.0) ? 1.0 : (hasHistory ? min(freshM1 * 2.5, 40.0) : freshM1);
    }
    return float(restirSecondaryFreshM(spawnBounce, numLights, false, captureMlData));
}

float envNeeMisWeightScaled(float envPdfSolidAngle, float bsdfPdf, bool canContinue, float lightSampleScale) {
    if ((ubo.flags & UBO_FLAG_DBG_NO_NEE_AREA) != 0u) return 0.0;
    if ((ubo.flags & UBO_FLAG_INDIRECT_LIGHT) == 0u) return 1.0;
    if (!canContinue) return 0.0;
    if (misReferenceMode()) return 0.0;
    float pl = envPdfSolidAngle * max(lightSampleScale, 1.0);
    float pb = quantizeBsdfPdf(bsdfPdf);
    return pl / (pl + pb);
}

float neeMisWeightScaled(uint lightIdx, float lightPdfSolidAngle, float bsdfPdf, bool canContinue, float lightSampleScale) {
    if ((ubo.flags & UBO_FLAG_DBG_NO_NEE_AREA) != 0u) return 0.0;
    if (!lightUsesMis(lightIdx)) return 1.0;
    if ((ubo.flags & UBO_FLAG_INDIRECT_LIGHT) == 0u) return 1.0;
    if (!canContinue) return 0.0;
    if (misReferenceMode()) return 0.0;
    float pl = lightPdfSolidAngle * max(lightSampleScale, 1.0);
    float pb = quantizeBsdfPdf(bsdfPdf);
    return pl / (pl + pb);
}

float neeMisWeight(uint lightIdx, float lightPdfSolidAngle, float bsdfPdf, bool canContinue) {
    return neeMisWeightScaled(lightIdx, lightPdfSolidAngle, bsdfPdf, canContinue, 1.0);
}

// ---- BSDF-hit side ------------------------------------------------------------
// Weight of emission found by a BSDF-sampled ray (origin, dir, hitT) whose
// previous vertex encoded its sampling pdf as pdfCode.
float emitterHitMisWeightScaled(uint hitType, uint primId, uint instId, vec3 origin, vec3 dir, float hitT,
                                uint pdfCode, uint numLights, float lightSampleScale) {
    if (hitType != 0u || pdfCode == 0u) return 1.0;
    if ((ubo.flags & UBO_FLAG_DBG_NO_BSDF_EMIT) != 0u) return 0.0;
    if ((ubo.flags & UBO_FLAG_DIRECT_LIGHT) == 0u || numLights == 0u) return 1.0;
    uint m = fetchInstanceTriangle(instances[instId], primId).padding0;
    if (m == TRI_LIGHT_NONE) return 1.0;
    if (m == TRI_LIGHT_NEE_ONLY) return 0.0;
    uint li;
    if ((m & TRI_LIGHT_INSTANCED_BIT) != 0u) {
        // Emissive-geometry light (EmissiveGeometryLights.hpp): one light per emitting quad per
        // instance. InstanceGPU::flags holds (firstLightOfInstance + 1); the low 31 bits of the
        // triangle tag are the quad's index within its prototype.
        uint base = instances[instId].flags;
        if (base == 0u) return 1.0;
        li = base - 1u + (m & ~TRI_LIGHT_INSTANCED_BIT);
        if (li >= numLights) return 1.0;
    } else {
        li = m - 1u;
        if (li >= numLights) return 1.0;
    }
    Light L = lights[li];
    float cosL = dot(-dir, L.normal.xyz);
    if (cosL <= 0.0) return 1.0;       // back side: NEE never samples it
    if (misReferenceMode()) return 1.0;
    float pl = misLightSelectPdf(li, origin, numLights) * (hitT * hitT) / max(L.emission.w * cosL, 1e-12);
    pl *= max(lightSampleScale, 1.0);
    float pb = decodeBsdfPdf(pdfCode);
    return pb / (pb + pl);
}

float emitterHitMisWeight(uint hitType, uint primId, uint instId, vec3 origin, vec3 dir, float hitT,
                          uint pdfCode, uint numLights) {
    return emitterHitMisWeightScaled(hitType, primId, instId, origin, dir, hitT, pdfCode, numLights, 1.0);
}

float envHitMisWeightScaled(vec3 dir, uint pdfCode, uint numLights, float lightSampleScale) {
    return envHitMisWeightForFlags(dir, pdfCode, numLights, ubo.flags, lightSampleScale);
}

#endif // MIS_COMMON_GLSL
