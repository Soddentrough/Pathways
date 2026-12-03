// Upways V5-Turbo Variant H (52,264 params, 66,912 B INT8 QAT) shared GLSL definitions.
// Strictly bit-faithful with Upways/upways/models/{turbo,ops,quantization}.py & export.py.

#ifndef UPWAYS_V5T_COMMON_GLSL
#define UPWAYS_V5T_COMMON_GLSL

#ifndef UPWAYS_PRECISION_MODE
#define UPWAYS_PRECISION_MODE 1
#endif

#define UPWAYS_IS_FP8  (UPWAYS_PRECISION_MODE == 0)
#define UPWAYS_IS_INT8 (UPWAYS_PRECISION_MODE == 1)

#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require

#include "rgb9e5.glsl"

// -----------------------------------------------------------------------------
// Push Constants (128 bytes exact, matching UpwaysV5PushConstants)
// -----------------------------------------------------------------------------
layout(push_constant) uniform UpwaysV5TPushConstants {
    uint  lrWidth;        // 0  (active band/full LR width)
    uint  lrHeight;       // 4  (active band/full LR height)
    uint  hrWidth;        // 8  (active band/full HR width)
    uint  hrHeight;       // 12 (active band/full HR height)
    float jitterX;        // 16 (LR pixels)
    float jitterY;        // 20 (LR pixels)
    uint  frameIndex;     // 24
    uint  flags;          // 28: bit 0=RESET, bit 1=SR, bit 2=ZERO_RESIDUAL, bit 3=FUSED_BAND_PACK
    uint  inW;            // 32 (stage input width)
    uint  inH;            // 36 (stage input height)
    uint  outW;           // 40 (stage output width)
    uint  outH;           // 44 (stage output height)
    uint  off0;           // 48 (stage-specific param / offset 0)
    uint  off1;           // 52 (stage-specific param / offset 1)
    uint  bandLrY0;       // 56 (band start Y in full LR frame)
    uint  bandHrY0;       // 60 (band start Y in full HR frame)
    uint  fullLrHeight;   // 64 (full LR frame height)
    uint  fullHrHeight;   // 68 (full HR frame height)
    uint  keepHrYStart;   // 72 (first band-local output row for band pack / uOutputColor)
    uint  keepHrYEnd;     // 76 (exclusive band-local output row)
    vec4  prevToCurrViewQuat;   // 80  (xyzw unit quat rotating prev view -> curr view)
    vec4  currToPrevTransView;  // 96  (xyz = (prevView * inverse(currView))[3].xyz, w = tanHalfFovY)
    vec4  camMotionParams;      // 112 (x = aspectRatio, y = camMotionValid [1.0 live], z = prevJitterX, w = prevJitterY)
} pc;

const uint UPWAYS_V5T_FLAG_RESET_HISTORY      = 1u;
const uint UPWAYS_V5T_FLAG_ENABLE_SUPERRES    = 2u;
const uint UPWAYS_V5T_FLAG_ZERO_RESIDUAL_MODE = 4u;
const uint UPWAYS_V5T_FLAG_FUSED_BAND_PACK    = 8u;

bool hasUpwaysLiveCamV5T() {
    return (pc.camMotionParams.y > 0.5);
}

// -----------------------------------------------------------------------------
// Weight Offsets (66,912 B total: 48,384 B INT8 PW + 18,528 B FP32)
// Matches upways/export.py pack_turbo_int8_weights_bytes() exact constants.
// -----------------------------------------------------------------------------
const uint U32_WT_RAD_ENC2_PW   = 0u;      // 16  -> 32
const uint U32_WT_GUIDE_ENC2_PW = 128u;    // 16  -> 16
const uint U32_WT_ENC2_PW2      = 192u;    // 48  -> 48
const uint U32_WT_ENC3_PW       = 768u;    // 48  -> 96
const uint U32_WT_BOT_PW1       = 1920u;   // 96  -> 96
const uint U32_WT_BOT_PW2       = 4224u;   // 96  -> 96
const uint U32_WT_KHEAD_L3      = 6528u;   // 96  -> 32
const uint U32_WT_DEC2_UP_PW    = 7296u;   // 144 -> 48
const uint U32_WT_DEC2_PW       = 9024u;   // 48  -> 48
const uint U32_WT_KHEAD_L2      = 9600u;   // 48  -> 16
const uint U32_WT_DEC1_PW       = 9792u;   // 80  -> 32
const uint U32_WT_DEN_HEAD      = 10432u;  // 32  -> 64
const uint U32_WT_SR_PW1        = 10944u;  // 48  -> 32
const uint U32_WT_SR_PW2        = 11328u;  // 32  -> 32
const uint U32_WT_SR_HEAD       = 11584u;  // 32  -> 64

// FP32 vec4 offsets inside WeightFp32Buf (1,158 vec4s = 18,528 B)
const uint V4_ST_RAD_ENC2_PW    = 0u;
const uint V4_ST_GUIDE_ENC2_PW  = 8u;
const uint V4_ST_ENC2_PW2       = 12u;
const uint V4_ST_ENC3_PW        = 24u;
const uint V4_ST_BOT_PW1        = 48u;
const uint V4_ST_BOT_PW2        = 72u;
const uint V4_ST_KHEAD_L3       = 96u;
const uint V4_ST_DEC2_UP_PW     = 104u;
const uint V4_ST_DEC2_PW        = 116u;
const uint V4_ST_KHEAD_L2       = 128u;
const uint V4_ST_DEC1_PW        = 132u;
const uint V4_ST_DEN_HEAD       = 140u;
const uint V4_ST_SR_PW1         = 156u;
const uint V4_ST_SR_PW2         = 164u;
const uint V4_ST_SR_HEAD        = 172u;

const uint V4_BT_OFFSET         = 188u;

const uint V4_DWT_RAD_ENC2_W    = 376u;    // 9 * 4  = 36 vec4
const uint V4_DWT_GUIDE_ENC2_W  = 412u;    // 9 * 4  = 36 vec4
const uint V4_DWT_BOT_1_W       = 448u;    // 9 * 24 = 216 vec4
const uint V4_DWT_BOT_2_W       = 664u;    // 9 * 24 = 216 vec4
const uint V4_DWT_DEC2_W        = 880u;    // 9 * 12 = 108 vec4
const uint V4_DWT_SR_W          = 988u;    // 9 * 8  = 72 vec4

const uint V4_DWT_RAD_ENC2_B    = 1060u;   // 4 vec4
const uint V4_DWT_GUIDE_ENC2_B  = 1064u;   // 4 vec4
const uint V4_DWT_BOT_1_B       = 1068u;   // 24 vec4
const uint V4_DWT_BOT_2_B       = 1092u;   // 24 vec4
const uint V4_DWT_DEC2_B        = 1116u;   // 12 vec4
const uint V4_DWT_SR_B          = 1128u;   // 8 vec4

const uint V4_T_HR_MLP1         = 1136u;   // 16 vec4 (8x8 row-major)
const uint V4_T_HR_MLP2         = 1152u;   // 6 vec4  (3x8 row-major)

// -----------------------------------------------------------------------------
// Scalar, Math & Pure-ML Gate Helpers
// -----------------------------------------------------------------------------
float upwaysLrelu(float x) {
    return (x >= 0.0) ? x : (0.125 * x);
}

vec4 upwaysLrelu4(vec4 v) {
    return mix(0.125 * v, v, greaterThanEqual(v, vec4(0.0)));
}

float zeroCenteredGate(float z) {
    float zp = max(z, 0.0);
    float zp2 = zp * zp;
    return zp2 / (1.0 + zp2);
}

vec2 zeroCenteredGate2(vec2 z) {
    vec2 zp = max(z, vec2(0.0));
    vec2 zp2 = zp * zp;
    return zp2 / (vec2(1.0) + zp2);
}

float upwaysLuma(vec3 c) {
    return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}

float safeLog1pF(float x) {
    return log(1.0 + clamp(x, 0.0, 65504.0));
}

vec3 safeLog1p(vec3 v) {
    return log(vec3(1.0) + clamp(v, vec3(0.0), vec3(65504.0)));
}

vec3 clampFp16Rgb(vec3 c) {
    return clamp(c, vec3(0.0), vec3(65504.0));
}

vec3 sanitizeRgb(vec3 c) {
    return mix(vec3(0.0), max(c, vec3(0.0)), lessThan(floatBitsToUint(c), uvec3(0x7F800000u)));
}

float sanitizeFloat(float v, float fallback) {
    return ((floatBitsToUint(v) & 0x7FFFFFFFu) < 0x7F800000u) ? v : fallback;
}

vec3 normalizeNormalV5T(vec3 n) {
    float l2 = dot(n, n);
    return (l2 > 1e-10) ? (n * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
}

vec3 rotateByQuatV5T(vec4 q, vec3 v) {
    float qLen2 = dot(q, q);
    vec4 qn = (qLen2 > 1e-16) ? (q * inversesqrt(qLen2)) : vec4(0.0, 0.0, 0.0, 1.0);
    vec3 t = 2.0 * cross(qn.xyz, v);
    return v + qn.w * t + cross(qn.xyz, t);
}

bool isSkyOrEmissiveOnly(float linearDepth, float matClass, vec3 aDiff, vec3 aSpec) {
    if (linearDepth >= 9999.0) {
        return true;
    }
    float maxA = max(max(aDiff.r, max(aDiff.g, aDiff.b)), max(aSpec.r, max(aSpec.g, aSpec.b)));
    return (matClass < 0.05 && maxA < 1e-5);
}

// -----------------------------------------------------------------------------
// Symmetric INT8 Quantization & FP16 Helpers
// -----------------------------------------------------------------------------
const float UPWAYS_V5T_INT8_MAX_HIDDEN = 4.0;
const float UPWAYS_V5T_INT8_DYN_FLOOR  = 1e-6;

const vec4 V5T_X0_INT8_MAX_0 = vec4(12.0, 12.0, 12.0, 12.0); // ch 0..3
const vec4 V5T_X0_INT8_MAX_1 = vec4(12.0, 12.0, 12.0, 12.0); // ch 4..7
const vec4 V5T_X0_INT8_MAX_2 = vec4(12.0, 12.0, 12.0, 12.0); // ch 8..11
const vec4 V5T_X0_INT8_MAX_3 = vec4(12.0, 12.0, 12.0, 4.0);  // ch 12..15
const vec4 V5T_X0_INT8_MAX_4 = vec4(4.0,  4.0,  12.0, 4.0);  // ch 16..19
const vec4 V5T_X0_INT8_MAX_5 = vec4(4.0,  4.0,  4.0,  4.0);  // ch 20..23
const vec4 V5T_X0_INT8_MAX_6 = vec4(4.0,  4.0,  4.0,  4.0);  // ch 24..27
const vec4 V5T_X0_INT8_MAX_7 = vec4(4.0,  4.0,  4.0,  4.0);  // ch 28..31

uint packInt8Vec4Inv(vec4 v, vec4 invScale) {
    ivec4 q = clamp(ivec4(roundEven(v * invScale)), ivec4(-127), ivec4(127));
    uvec4 u = uvec4(q) & uvec4(0xFFu);
    return u.x | (u.y << 8u) | (u.z << 16u) | (u.w << 24u);
}

uint packInt8Vec4(vec4 v, vec4 maxAbs) {
    return packInt8Vec4Inv(v, vec4(127.0) / maxAbs);
}

vec4 unpackInt8Vec4Scale(uint u, vec4 scale) {
    ivec4 q = ivec4(
        bitfieldExtract(int(u), 0, 8),
        bitfieldExtract(int(u), 8, 8),
        bitfieldExtract(int(u), 16, 8),
        bitfieldExtract(int(u), 24, 8)
    );
    return vec4(q) * scale;
}

vec4 unpackInt8Vec4(uint u, vec4 maxAbs) {
    return unpackInt8Vec4Scale(u, maxAbs * (1.0 / 127.0));
}

float dynInt8AbsMax4(vec4 v) {
    vec4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

vec4 quantizeStaticInt8Vec4(vec4 v, float maxAbs) {
    return unpackInt8Vec4(packInt8Vec4(v, vec4(maxAbs)), vec4(maxAbs));
}

uvec2 packHalf4(vec4 v) {
    return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}

vec4 unpackHalf4(uvec2 u) {
    return vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
}

// -----------------------------------------------------------------------------
// Bilinear Gather Helper & Compact 41 B/px G-Buffer Unpacking
// -----------------------------------------------------------------------------
struct BilinearTaps {
    ivec2 i00;
    ivec2 i10;
    ivec2 i01;
    ivec2 i11;
    vec4  w;
    bvec4 inBounds4;
};

BilinearTaps computeBilinearTaps(vec2 coord, ivec2 dims) {
    vec2 f = floor(coord);
    vec2 frac = clamp(coord - f, vec2(0.0), vec2(1.0));
    int x0 = int(f.x);
    int y0 = int(f.y);
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    ivec2 hi = dims - ivec2(1);
    BilinearTaps t;
    t.i00 = ivec2(clamp(x0, 0, hi.x), clamp(y0, 0, hi.y));
    t.i10 = ivec2(clamp(x1, 0, hi.x), clamp(y0, 0, hi.y));
    t.i01 = ivec2(clamp(x0, 0, hi.x), clamp(y1, 0, hi.y));
    t.i11 = ivec2(clamp(x1, 0, hi.x), clamp(y1, 0, hi.y));
    bool x0Ok = (x0 >= 0) && (x0 < dims.x);
    bool x1Ok = (x1 >= 0) && (x1 < dims.x);
    bool y0Ok = (y0 >= 0) && (y0 < dims.y);
    bool y1Ok = (y1 >= 0) && (y1 < dims.y);
    t.inBounds4 = bvec4(x0Ok && y0Ok, x1Ok && y0Ok, x0Ok && y1Ok, x1Ok && y1Ok);
    t.w = vec4(
        (1.0 - frac.x) * (1.0 - frac.y),
        frac.x * (1.0 - frac.y),
        (1.0 - frac.x) * frac.y,
        frac.x * frac.y
    );
    return t;
}

vec3 demodulateMlSafe(vec3 rad, vec3 demodFactor) {
    bool valid = any(greaterThan(demodFactor, vec3(1e-4)));
    vec3 safeDenom = valid ? max(demodFactor, vec3(0.02)) : vec3(1.0);
    return min(rad / safeDenom, vec3(65000.0));
}

vec3 octDecodeUpways(vec2 f) {
    f = clamp(f, vec2(-1.0), vec2(1.0));
    vec3 n = vec3(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    float t = max(-n.z, 0.0);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    float l2 = dot(n, n);
    return (l2 > 1e-12) ? (n * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
}

vec3 unpackOct32Upways(uint p) {
    return octDecodeUpways(unpackSnorm2x16(p));
}

void unpackCompactNormalDepth(uvec4 pg, out vec3 viewNormal, out float linDepth) {
    viewNormal = unpackOct32Upways(pg.x);
    float rawD = unpackHalf2x16(pg.y).x;
    linDepth = ((floatBitsToUint(rawD) & 0x7FFFFFFFu) < 0x7F800000u) ? clamp(rawD, 0.0, 10000.0) : 10000.0;
}

void unpackCompactPrimary(
    uvec4 pg,
    out vec3 viewNormal,
    out float linDepth,
    out float reactiveMask,
    out vec3 aDiff,
    out float roughness,
    out vec3 aSpec,
    out float matClass,
    out bool transBit
) {
    unpackCompactNormalDepth(pg, viewNormal, linDepth);
    transBit     = (pg.y & (1u << 16u)) != 0u;
    reactiveMask = float((pg.y >> 24u) & 0xFFu) * (1.0 / 255.0);
    vec4 albR = unpackUnorm4x8(pg.z);
    vec4 sAlb = unpackUnorm4x8(pg.w);
    aDiff     = albR.rgb;
    roughness = albR.a;
    aSpec     = sAlb.rgb;
    matClass  = sAlb.a;
}

vec3 unpackCompactSkip(uint skipWord) {
    return (skipWord != 0u) ? sanitizeRgb(unpackRGB9E5(skipWord)) : vec3(0.0);
}

void unpackCompactSpecVmv(
    uvec2 specVmvRaw,
    vec2 surfMv,
    float linDepth,
    bool transBit,
    bool isSky,
    out vec2 specMv,
    out float specInvZ,
    out float specDist
) {
    if (specVmvRaw.y != 0u) {
        vec2 sMv = unpackHalf2x16(specVmvRaw.x);
        vec2 sYz = unpackHalf2x16(specVmvRaw.y);
        specMv   = vec2(sanitizeFloat(sMv.x, surfMv.x), sanitizeFloat(sMv.y, surfMv.y));
        specInvZ = sanitizeFloat(sYz.x, 0.0);
        specDist = clamp(sanitizeFloat(sYz.y, 0.0), 0.0, 10000.0);
    } else {
        specMv   = surfMv;
        specInvZ = isSky ? (transBit ? -1e-4 : 0.0) : ((transBit ? -1.0 : 1.0) / (1.0 + max(linDepth, 0.0)));
        specDist = 0.0;
    }
}

void demodulateAndFoldV5T(
    uvec2 irr,
    vec3 aDiff,
    vec3 aSpec,
    vec3 skipRad,
    float linDepth,
    float matClass,
    bool transBit,
    float specInvZ,
    out vec3 rawDiff,
    out vec3 rawSpec,
    out vec3 aDiffEff,
    out vec3 aSpecEff,
    out vec3 skipEff,
    out bool isSky,
    out bool isDiel
) {
    vec3 irrD = (irr.x != 0u) ? sanitizeRgb(unpackRGB9E5(irr.x)) : vec3(0.0);
    vec3 irrS = (irr.y != 0u) ? sanitizeRgb(unpackRGB9E5(irr.y)) : vec3(0.0);
    rawDiff = (irr.x != 0u) ? clampFp16Rgb(demodulateMlSafe(irrD, aDiff)) : vec3(0.0);
    rawSpec = (irr.y != 0u) ? clampFp16Rgb(demodulateMlSafe(irrS, aSpec)) : vec3(0.0);
    isSky   = isSkyOrEmissiveOnly(linDepth, matClass, aDiff, aSpec);
    isDiel  = (!isSky) && (transBit || (specInvZ < -1e-5) || ((matClass > 0.55) && (matClass < 0.79)));

    vec3 rawSky = (isSky && transBit)
        ? clampFp16Rgb(irrD + irrS + sanitizeRgb(skipRad))
        : clampFp16Rgb(aDiff * rawDiff + aSpec * rawSpec + sanitizeRgb(skipRad));
    if (isSky) {
        rawDiff  = vec3(0.0);
        rawSpec  = rawSky;
        aDiffEff = vec3(0.0);
        aSpecEff = vec3(1.0);
        skipEff  = vec3(0.0);
    } else if (isDiel) {
        vec3 dContrib = any(greaterThan(aDiff, vec3(1e-4))) ? (aDiff * rawDiff) : irrD;
        vec3 sContrib = any(greaterThan(aSpec, vec3(1e-4))) ? (aSpec * rawSpec) : irrS;
        rawDiff  = vec3(0.0);
        rawSpec  = clampFp16Rgb(dContrib + sContrib + sanitizeRgb(skipRad));
        aDiffEff = vec3(0.0);
        aSpecEff = vec3(1.0);
        skipEff  = vec3(0.0);
    } else {
        aDiffEff = aDiff;
        aSpecEff = aSpec;
        skipEff  = sanitizeRgb(skipRad);
    }
}

// -----------------------------------------------------------------------------
// H1 Geometry-Validated 4-Tap Warp Helpers (matches turbo.py:168-319 exact)
// -----------------------------------------------------------------------------
bool computeBandWarpCoordV5T(
    ivec2 localPos,
    vec2 mvUv,
    int bandW,
    int bandH,
    ivec2 prevDims,
    uint bandY0,
    uint fullH_u,
    bool allowSample,
    float jitScale,
    out vec2 localCoord
) {
    int fullH = int(max(fullH_u, uint(bandH)));
    vec2 fullSizeF = vec2(float(bandW), float(fullH));
    vec2 currFullUV = (vec2(float(localPos.x), float(localPos.y + int(bandY0))) + vec2(0.5)) / fullSizeF;
    vec2 prevFullUV = currFullUV - vec2(sanitizeFloat(mvUv.x, 0.0), sanitizeFloat(mvUv.y, 0.0));
    if (pc.camMotionParams.y > 0.5) {
        vec2 currJitPx = jitScale * vec2(sanitizeFloat(pc.jitterX, 0.0), sanitizeFloat(pc.jitterY, 0.0));
        vec2 prevJitPx = jitScale * vec2(sanitizeFloat(pc.camMotionParams.z, 0.0), sanitizeFloat(pc.camMotionParams.w, 0.0));
        prevFullUV += (currJitPx - prevJitPx) / fullSizeF;
    }
    float sx = float(prevDims.x) / float(max(bandW, 1));
    float sy = float(prevDims.y) / float(max(bandH, 1));
    localCoord = vec2(
        prevFullUV.x * float(bandW) * sx,
        (prevFullUV.y * float(fullH) - float(bandY0)) * sy
    ) - vec2(0.5);
    return allowSample
        && all(greaterThanEqual(prevFullUV, vec2(0.0)))
        && all(lessThan(prevFullUV, vec2(1.0)))
        && (localCoord.y >= -0.5)
        && (localCoord.y < float(prevDims.y) - 0.5);
}

float computeExpectedPrevZV5T(
    ivec2 localPos,
    int bandW,
    int bandH,
    uint bandY0,
    uint fullH_u,
    float linDepth,
    float jitScale
) {
    if (pc.camMotionParams.y <= 0.5 || linDepth >= 9999.0) {
        return linDepth;
    }
    int fullH = int(max(fullH_u, uint(bandH)));
    vec2 fullSizeF = vec2(float(bandW), float(fullH));
    vec2 currRayUV = (vec2(float(localPos.x), float(localPos.y + int(bandY0))) + vec2(0.5)) / fullSizeF;
    vec2 currJitPx = jitScale * vec2(sanitizeFloat(pc.jitterX, 0.0), sanitizeFloat(pc.jitterY, 0.0));
    currRayUV += currJitPx / fullSizeF;

    vec2 ndc = currRayUV * 2.0 - vec2(1.0);
    float tanHalfFovY = max(pc.currToPrevTransView.w, 1e-4);
    float aspect = max(pc.camMotionParams.x, 1e-4);
    vec3 currViewPos = vec3(ndc.x * aspect * tanHalfFovY * linDepth, -ndc.y * tanHalfFovY * linDepth, -linDepth);
    vec4 invQ = vec4(-pc.prevToCurrViewQuat.xyz, pc.prevToCurrViewQuat.w);
    vec3 prevViewPos = rotateByQuatV5T(invQ, currViewPos) + pc.currToPrevTransView.xyz;
    return clamp(-prevViewPos.z, 1e-2, 10000.0);
}

void decodePrevGeomV5T(
    vec4 pg,
    out vec3 prevNrm,
    out float prevDepth,
    out bool prevLowRough
) {
    float rawA = sanitizeFloat(pg.a, 10000.0);
    prevLowRough = (rawA < 0.0);
    prevDepth = clamp(abs(rawA), 0.0, 10000.0);
    vec3 n = normalizeNormalV5T(vec3(
        sanitizeFloat(pg.r, 0.0),
        sanitizeFloat(pg.g, 0.0),
        sanitizeFloat(pg.b, 1.0)
    ));
    if (pc.camMotionParams.y > 0.5) {
        n = normalizeNormalV5T(rotateByQuatV5T(pc.prevToCurrViewQuat, n));
    }
    prevNrm = n;
}

float computeGrazingFactorV5T(vec3 currViewNormal) {
    return 1.0 + 3.0 * (1.0 - clamp(abs(currViewNormal.z), 0.0, 1.0));
}

bool validateSurfaceTapV5T(
    vec3 currViewNormal,
    float expectedPrevZ,
    float grazingFactor,
    bool isDiel,
    bool inBoundsTap,
    vec4 prevGeom,
    out vec3 prevNrm,
    out float prevDepth
) {
    bool prevLowRough;
    decodePrevGeomV5T(prevGeom, prevNrm, prevDepth, prevLowRough);
    if (!inBoundsTap || prevDepth <= 1e-4 || prevDepth >= 9999.0) {
        return false;
    }
    if (isDiel) {
        return prevLowRough;
    }
    float nDot = dot(currViewNormal, prevNrm);
    float relZ = abs(expectedPrevZ - prevDepth) / max(expectedPrevZ, 0.05);
    return (nDot >= 0.85) && (relZ < 0.06 * grazingFactor);
}

bool validateSpecVmvTapV5T(
    vec3 currViewNormal,
    float expectedPrevZ,
    float grazingFactor,
    float currRough,
    bool isDiel,
    bool inBoundsTap,
    vec4 prevGeom
) {
    vec3 prevNrm;
    float prevDepth;
    bool prevLowRough;
    decodePrevGeomV5T(prevGeom, prevNrm, prevDepth, prevLowRough);
    if (!inBoundsTap || prevDepth <= 1e-4 || prevDepth >= 9999.0) {
        return false;
    }
    if (isDiel) {
        return prevLowRough;
    }
    if (currRough < 0.04) {
        if (!prevLowRough || dot(currViewNormal, prevNrm) < 0.40) {
            return false;
        }
        float relZ = abs(expectedPrevZ - prevDepth) / max(expectedPrevZ, 0.05);
        return (relZ < 0.25 * grazingFactor);
    }
    if (dot(currViewNormal, prevNrm) < 0.80) {
        return false;
    }
    float relZ = abs(expectedPrevZ - prevDepth) / max(expectedPrevZ, 0.05);
    return (relZ < 0.12 * grazingFactor);
}

vec4 evalValidatedSurfWeightsV5T(
    BilinearTaps bt,
    vec4 g00, vec4 g10, vec4 g01, vec4 g11,
    vec3 currViewNormal,
    float expectedPrevZ,
    float grazingFactor,
    bool isDiel,
    out vec3 wNrm,
    out float wDepth,
    out float validOut
) {
    vec3  n0, n1, n2, n3;
    float d0, d1, d2, d3;
    bool ok0 = validateSurfaceTapV5T(currViewNormal, expectedPrevZ, grazingFactor, isDiel, bt.inBounds4.x, g00, n0, d0);
    bool ok1 = validateSurfaceTapV5T(currViewNormal, expectedPrevZ, grazingFactor, isDiel, bt.inBounds4.y, g10, n1, d1);
    bool ok2 = validateSurfaceTapV5T(currViewNormal, expectedPrevZ, grazingFactor, isDiel, bt.inBounds4.z, g01, n2, d2);
    bool ok3 = validateSurfaceTapV5T(currViewNormal, expectedPrevZ, grazingFactor, isDiel, bt.inBounds4.w, g11, n3, d3);

    vec4 wv = vec4(ok0 ? bt.w.x : 0.0, ok1 ? bt.w.y : 0.0, ok2 ? bt.w.z : 0.0, ok3 ? bt.w.w : 0.0);
    float wSum = wv.x + wv.y + wv.z + wv.w;
    vec4 rw = vec4(0.0);
    validOut = 0.0;

    if (wSum > 1e-4) {
        rw = wv / wSum;
        validOut = 1.0;
    } else if (ok0 || ok1 || ok2 || ok3) {
        float bw = -1.0;
        uint bi = 0u;
        if (ok0 && bt.w.x > bw) { bw = bt.w.x; bi = 0u; }
        if (ok1 && bt.w.y > bw) { bw = bt.w.y; bi = 1u; }
        if (ok2 && bt.w.z > bw) { bw = bt.w.z; bi = 2u; }
        if (ok3 && bt.w.w > bw) { bw = bt.w.w; bi = 3u; }
        rw[bi] = 1.0;
        validOut = 1.0;
    }

    if (validOut > 0.5) {
        wNrm = normalizeNormalV5T(rw.x * n0 + rw.y * n1 + rw.z * n2 + rw.w * n3);
        wDepth = clamp(rw.x * d0 + rw.y * d1 + rw.z * d2 + rw.w * d3, 0.0, 10000.0);
    } else {
        wNrm = currViewNormal;
        wDepth = expectedPrevZ;
    }
    return rw;
}

vec4 evalValidatedSpecWeightsV5T(
    BilinearTaps bt,
    vec4 g00, vec4 g10, vec4 g01, vec4 g11,
    vec3 currViewNormal,
    float expectedPrevZ,
    float grazingFactor,
    float currRough,
    bool isDiel,
    out float validOut
) {
    bool ok0 = validateSpecVmvTapV5T(currViewNormal, expectedPrevZ, grazingFactor, currRough, isDiel, bt.inBounds4.x, g00);
    bool ok1 = validateSpecVmvTapV5T(currViewNormal, expectedPrevZ, grazingFactor, currRough, isDiel, bt.inBounds4.y, g10);
    bool ok2 = validateSpecVmvTapV5T(currViewNormal, expectedPrevZ, grazingFactor, currRough, isDiel, bt.inBounds4.z, g01);
    bool ok3 = validateSpecVmvTapV5T(currViewNormal, expectedPrevZ, grazingFactor, currRough, isDiel, bt.inBounds4.w, g11);

    vec4 wv = vec4(ok0 ? bt.w.x : 0.0, ok1 ? bt.w.y : 0.0, ok2 ? bt.w.z : 0.0, ok3 ? bt.w.w : 0.0);
    float wSum = wv.x + wv.y + wv.z + wv.w;
    vec4 rw = vec4(0.0);
    validOut = 0.0;

    if (wSum > 1e-4) {
        rw = wv / wSum;
        validOut = 1.0;
    } else if (ok0 || ok1 || ok2 || ok3) {
        float bw = -1.0;
        uint bi = 0u;
        if (ok0 && bt.w.x > bw) { bw = bt.w.x; bi = 0u; }
        if (ok1 && bt.w.y > bw) { bw = bt.w.y; bi = 1u; }
        if (ok2 && bt.w.z > bw) { bw = bt.w.z; bi = 2u; }
        if (ok3 && bt.w.w > bw) { bw = bt.w.w; bi = 3u; }
        rw[bi] = 1.0;
        validOut = 1.0;
    }
    return rw;
}

#endif // UPWAYS_V5T_COMMON_GLSL
