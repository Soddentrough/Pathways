#ifndef REBLUR_COMMON_GLSL
#define REBLUR_COMMON_GLSL

// =============================================================================
// Pathways ReBLUR v2 Compact 3-Dispatch Zero-Smear Denoiser — Shared Helpers
// =============================================================================

#include "rgb9e5.glsl"

const float REBLUR_SKY_DEPTH     = 65000.0;
const float REBLUR_SKY_SENTINEL  = 65504.0;
const float REBLUR_ALBEDO_FLOOR  = 0.02;
const float REBLUR_MAX_FP16      = 65000.0;
const float REBLUR_LOG2E         = 1.4426950408889634;
const float REBLUR_MAX_DIFF_HIST = 128.0;
const float REBLUR_MAX_SPEC_HIST = 96.0;

// Shared Camera UBO (std140, 224 bytes, set 0 binding 0)
#ifdef REBLUR_USE_CAMERA_UBO
layout(std140, set = 0, binding = 0) uniform ReblurCameraUBO {
    mat4  viewToWorld;         // offset 0   (64 B): camera viewInverse
    mat4  prevViewToWorld;     // offset 64  (64 B): camera prevViewInverse
    mat4  currViewToPrevView;  // offset 128 (64 B): S * (prevView * viewInverse) * S
    vec2  currJitterUv;        // offset 192 (8 B)
    vec2  prevJitterUv;        // offset 200 (8 B)
    float tanHalfFovY;         // offset 208 (4 B)
    float aspectRatio;         // offset 212 (4 B)
    float prevTanHalfFovY;     // offset 216 (4 B)
    float prevAspectRatio;     // offset 220 (4 B)
} uCam;
#endif

// -----------------------------------------------------------------------------
// Numeric sanitization, compact packing & color utilities
// -----------------------------------------------------------------------------

float reblurSanitizeScalar(float v, float fallbackVal) {
    return (isnan(v) || isinf(v)) ? fallbackVal : v;
}

vec2 reblurSanitizeVec2(vec2 v) {
    return vec2(
        (isnan(v.x) || isinf(v.x)) ? 0.0 : v.x,
        (isnan(v.y) || isinf(v.y)) ? 0.0 : v.y
    );
}

vec3 reblurSanitizeRgb(vec3 v) {
    bvec3 bad = bvec3(
        isnan(v.x) || isinf(v.x),
        isnan(v.y) || isinf(v.y),
        isnan(v.z) || isinf(v.z)
    );
    vec3 clean = vec3(
        bad.x ? 0.0 : max(v.x, 0.0),
        bad.y ? 0.0 : max(v.y, 0.0),
        bad.z ? 0.0 : max(v.z, 0.0)
    );
    return min(clean, vec3(REBLUR_MAX_FP16));
}

uvec2 reblurPackHalf4(vec4 v) {
    return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}

vec4 reblurUnpackHalf4(uvec2 p) {
    return vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
}

// 32-bit Octahedral normal encoding/decoding (bit-identical to wavefront_common.glsl)
vec2 reblurOctSign(vec2 v) {
    return mix(vec2(-1.0), vec2(1.0), greaterThanEqual(v, vec2(0.0)));
}

vec2 reblurOctEncode(vec3 v) {
    float invL1 = 1.0 / max(abs(v.x) + abs(v.y) + abs(v.z), 1e-6);
    vec2 p = v.xy * invL1;
    vec2 wrapped = (vec2(1.0) - abs(p.yx)) * reblurOctSign(p);
    return mix(wrapped, p, greaterThanEqual(vec2(v.z), vec2(0.0)));
}

vec3 reblurOctDecode(vec2 f) {
    f = clamp(f, vec2(-1.0), vec2(1.0));
    float z = 1.0 - abs(f.x) - abs(f.y);
    vec2 wrapped = (vec2(1.0) - abs(f.yx)) * reblurOctSign(f);
    vec2 xy = mix(wrapped, f, greaterThanEqual(vec2(z), vec2(0.0)));
    vec3 n = vec3(xy, z);
    float l2 = dot(n, n);
    return (l2 > 1e-12) ? (n * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
}

uint reblurPackOct32(vec3 v) {
    float l2 = dot(v, v);
    vec3 n = (l2 > 1e-12) ? (v * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
    return packSnorm2x16(reblurOctEncode(n));
}

vec3 reblurUnpackOct32(uint p) {
    return reblurOctDecode(unpackSnorm2x16(p));
}

// -----------------------------------------------------------------------------
// Compact 41 B/px live ML G-buffer unpacking helpers (matching #107 contract)
// -----------------------------------------------------------------------------

// Decode rational-compressed R8_UNORM diffuse hit distance: d / (1 + d) -> meters
float reblurDecodeNormHitDist(float normD) {
    if (isnan(normD) || isinf(normD) || normD <= 1e-4) {
        return 0.0;
    }
    if (normD >= 0.996) {
        return 1000.0;
    }
    return clamp(normD / max(1.0 - normD, 0.001), 0.0, 1000.0);
}

// Unpack uMlPrimaryGuideImage (RGBA32UI):
//   .x = oct32(viewNormal)
//   .y = fp16(linDepth) [0..15] | transBit [16] | zeroDiffAlb [17] | reactive8 [24..31]
//   .z = unorm4x8(aDiff.rgb, roughness)
//   .w = unorm4x8(aSpec.rgb, matClass)
void reblurUnpackCompactPrimary(
    uvec4 pg,
    out vec3 viewNormal,
    out float linDepth,
    out vec3 aDiff,
    out float roughness,
    out vec3 aSpec,
    out float matClass,
    out bool transBit,
    out bool zeroDiffBit
) {
    viewNormal  = reblurUnpackOct32(pg.x);
    float rawD  = unpackHalf2x16(pg.y).x;
    linDepth    = reblurSanitizeScalar(rawD, REBLUR_SKY_SENTINEL);
    transBit    = (pg.y & (1u << 16u)) != 0u;
    zeroDiffBit = (pg.y & (1u << 17u)) != 0u;
    vec4 albR   = unpackUnorm4x8(pg.z);
    vec4 sAlb   = unpackUnorm4x8(pg.w);
    aDiff       = albR.rgb;
    roughness   = albR.a;
    aSpec       = sAlb.rgb;
    matClass    = sAlb.a;
}

vec3 reblurUnpackCompactSkip(uint skipWord) {
    return (skipWord != 0u) ? reblurSanitizeRgb(unpackRGB9E5(skipWord)) : vec3(0.0);
}

// Unpack uMlSpecVmvImage (RG32UI): .y == 0u means no bounce-1 specular VMV (curvTerm only)
void reblurUnpackCompactSpecVmv(
    uvec2 specVmvRaw,
    vec2 surfMv,
    out vec2 specMv,
    out float specDist
) {
    if (specVmvRaw.y != 0u) {
        vec2 sMv = unpackHalf2x16(specVmvRaw.x);
        vec2 sYz = unpackHalf2x16(specVmvRaw.y);
        specMv   = vec2(reblurSanitizeScalar(sMv.x, surfMv.x), reblurSanitizeScalar(sMv.y, surfMv.y));
        specDist = clamp(reblurSanitizeScalar(sYz.y, 0.0), 0.0, 10000.0);
    } else {
        specMv   = surfMv;
        specDist = 0.0;
    }
}

// -----------------------------------------------------------------------------
// Compact 8 B/px m_packedGeom (RG32UI) pack & unpack:
//   .x = oct32(worldN)
//   .y = fp16(depth) [0..15] | rough7 [16..22] | zeroDiff [23] | trans [24] | diffHit7 [25..31]
// -----------------------------------------------------------------------------

uint reblurEncodeDiffHit7(float hitT) {
    if (isnan(hitT) || isinf(hitT) || hitT <= 1e-4) {
        return 0u;
    }
    float normD = clamp(hitT / (1.0 + hitT), 0.0, 1.0);
    return clamp(uint(normD * 127.0 + 0.5), 1u, 127u);
}

float reblurDecodeDiffHit7(uint u7) {
    if (u7 == 0u) {
        return 0.0;
    }
    if (u7 >= 127u) {
        return 1000.0;
    }
    float n = float(u7) * (1.0 / 127.0);
    return n / max(1.0 - n, 1e-3);
}

struct ReblurGeom {
    vec3  worldN;
    float depth;
    float rough;
    bool  zeroDiff;
    bool  isTrans;
    float diffHitT;
};

uvec2 reblurPackGeom(vec3 worldN, float depth, float rough, bool zeroDiff, bool isTrans, float diffHitT) {
    uint d16 = packHalf2x16(vec2(clamp(reblurSanitizeScalar(depth, REBLUR_SKY_SENTINEL), 0.0, REBLUR_SKY_SENTINEL), 0.0)) & 0xFFFFu;
    uint r7  = uint(clamp(reblurSanitizeScalar(rough, 1.0), 0.0, 1.0) * 127.0 + 0.5) & 0x7Fu;
    uint h7  = reblurEncodeDiffHit7(diffHitT) & 0x7Fu;
    uint wordY = d16
               | (r7 << 16u)
               | (zeroDiff ? (1u << 23u) : 0u)
               | (isTrans  ? (1u << 24u) : 0u)
               | (h7 << 25u);
    return uvec2(reblurPackOct32(worldN), wordY);
}

ReblurGeom reblurUnpackGeom(uvec2 packed) {
    ReblurGeom g;
    g.worldN   = reblurUnpackOct32(packed.x);
    float rawD = unpackHalf2x16(packed.y).x;
    g.depth    = reblurSanitizeScalar(rawD, REBLUR_SKY_SENTINEL);
    g.rough    = float((packed.y >> 16u) & 0x7Fu) * (1.0 / 127.0);
    g.zeroDiff = (packed.y & (1u << 23u)) != 0u;
    g.isTrans  = (packed.y & (1u << 24u)) != 0u;
    g.diffHitT = reblurDecodeDiffHit7((packed.y >> 25u) & 0x7Fu);
    return g;
}

// Lightweight partial unpack (depth + worldN only) to keep VGPR count minimal in inner loops
void reblurUnpackGeomND(uvec2 packed, out vec3 worldN, out float depth) {
    float rawD = unpackHalf2x16(packed.y).x;
    depth  = reblurSanitizeScalar(rawD, REBLUR_SKY_SENTINEL);
    worldN = reblurUnpackOct32(packed.x);
}

// Compact 4 B/px RGBA8_UNORM history meta: (nDiff/128, nSpec/96, log2(1+fastD)/16, log2(1+fastS)/16)
vec4 reblurPackMeta(float nDiff, float nSpec, float fastDiffLum, float fastSpecLum) {
    return vec4(
        clamp(nDiff * (1.0 / REBLUR_MAX_DIFF_HIST), 0.0, 1.0),
        clamp(nSpec * (1.0 / REBLUR_MAX_SPEC_HIST), 0.0, 1.0),
        clamp(log2(1.0 + max(fastDiffLum, 0.0)) * (1.0 / 16.0), 0.0, 1.0),
        clamp(log2(1.0 + max(fastSpecLum, 0.0)) * (1.0 / 16.0), 0.0, 1.0)
    );
}

vec4 reblurUnpackMeta(vec4 m) {
    return vec4(
        m.r * REBLUR_MAX_DIFF_HIST,
        m.g * REBLUR_MAX_SPEC_HIST,
        max(exp2(m.b * 16.0) - 1.0, 0.0),
        max(exp2(m.a * 16.0) - 1.0, 0.0)
    );
}

float reblurLuminance(vec3 c) {
    return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}

bool reblurIsSky(float linearDepth) {
    return (isnan(linearDepth) || isinf(linearDepth) || linearDepth <= 0.0 || linearDepth >= REBLUR_SKY_DEPTH);
}

// Floor 0.02 for non-zero albedo, identity vec3(1.0) on sky / zero-albedo emitters
// so demodulation and remodulation are strictly inverse and energy-exact.
vec3 reblurEffectiveAlbedo(vec3 rawAlb, float linearDepth) {
    if (reblurIsSky(linearDepth)) {
        return vec3(1.0);
    }
    vec3 safeAlb = reblurSanitizeRgb(rawAlb);
    return any(greaterThan(safeAlb, vec3(1e-3))) ? max(safeAlb, vec3(REBLUR_ALBEDO_FLOOR)) : vec3(1.0);
}

vec3 reblurEffectiveAlbedoCompact(vec3 rawAlb, float linearDepth, bool zeroAlbBit) {
    if (reblurIsSky(linearDepth) || zeroAlbBit) {
        return vec3(1.0);
    }
    vec3 safeAlb = reblurSanitizeRgb(rawAlb);
    return any(greaterThan(safeAlb, vec3(1e-3))) ? max(safeAlb, vec3(REBLUR_ALBEDO_FLOOR)) : vec3(1.0);
}

// -----------------------------------------------------------------------------
// Coordinate & geometric edge-stopping utilities
// -----------------------------------------------------------------------------

vec3 reblurWorldNormalToVkView(vec3 worldN, mat4 viewToWorld) {
    vec3 nGlm = transpose(mat3(viewToWorld)) * worldN;
    return vec3(nGlm.x, -nGlm.y, -nGlm.z);
}

vec3 reblurUnprojectToView(ivec2 pixelCoord, float linearDepth, float tanHalfFovY, float aspectRatio, vec2 resolution) {
    if (reblurIsSky(linearDepth)) {
        return vec3(0.0);
    }
    vec2 ndc = (vec2(pixelCoord) + 0.5) / resolution * 2.0 - 1.0;
    float x = ndc.x * aspectRatio * tanHalfFovY * linearDepth;
    float y = ndc.y * tanHalfFovY * linearDepth;
    return vec3(x, y, linearDepth);
}

vec3 reblurUnprojectUvToView(vec2 uv, float linearDepth, float tanHalfFovY, float aspectRatio) {
    if (reblurIsSky(linearDepth)) {
        return vec3(0.0);
    }
    vec2 ndc = uv * 2.0 - 1.0;
    return vec3(ndc.x * aspectRatio * tanHalfFovY * linearDepth,
                ndc.y * tanHalfFovY * linearDepth,
                linearDepth);
}

float reblurEvaluatePlaneDepthWeight(
    vec3 pViewPos,
    vec3 qViewPos,
    vec3 nVkView,
    float phiPlaneDepth,
    int stepSize,
    float tanHalfFovY,
    float screenHeight)
{
    if (pViewPos.z <= 1e-4 || qViewPos.z <= 1e-4) {
        return 0.0;
    }
    float planeDist = abs(dot(qViewPos - pViewPos, nVkView));
    float pixelFootprint = 2.0 * pViewPos.z * tanHalfFovY / max(screenHeight, 1.0);
    float fp16Floor = max(pViewPos.z * 0.0009765625, 1e-4);
    float depthTol = max(phiPlaneDepth * float(max(stepSize, 1)) * pixelFootprint, fp16Floor);
    return exp2(-(planeDist / depthTol) * REBLUR_LOG2E);
}

float reblurPow32(float x) {
    float x2  = x * x;
    float x4  = x2 * x2;
    float x8  = x4 * x4;
    float x16 = x8 * x8;
    return x16 * x16;
}

vec3 reblurClipAABB(vec3 aabbMin, vec3 aabbMax, vec3 hist) {
    vec3 pClip = 0.5 * (aabbMax + aabbMin);
    vec3 eClip = 0.5 * (aabbMax - aabbMin) + vec3(1e-5);
    vec3 vClip = hist - pClip;
    vec3 vUnit = vClip / eClip;
    vec3 aUnit = abs(vUnit);
    float maxUnit = max(aUnit.x, max(aUnit.y, aUnit.z));
    if (maxUnit > 1.0) {
        return pClip + vClip / maxUnit;
    }
    return hist;
}

const float REBLUR_ATROUS_1D[3] = float[3](0.25, 0.375, 0.25);

// Normalized sparse direct-light temporal gradient (GPC 2026 Scalable Path Tracing / SVGF):
// Normalizing by full denoised luminance prevents 0/0 NaNs in pure-indirect pixels while
// enabling instant shadow/occluder history reset when dynamic lighting shifts.
float reblurComputeNormalizedGradient(float currDirectLum, float prevDirectLum, float fullDenoisedLum) {
    float num = abs(max(currDirectLum, 0.0) - max(prevDirectLum, 0.0));
    float den = max(max(fullDenoisedLum, max(currDirectLum, prevDirectLum)), 1e-3);
    return clamp(num / den, 0.0, 1.0);
}

float reblurModulateMaxHistoryByGradient(float baseMaxHistory, float normalizedGrad, float sensitivity) {
    float decay = clamp(normalizedGrad * sensitivity, 0.0, 1.0);
    return max(1.0, baseMaxHistory * (1.0 - decay));
}

#endif // REBLUR_COMMON_GLSL
