// Upways v6 ("GenSS-RT") Shared GLSL Definitions (Vulkan 1.4 / RDNA 4 Wave32).
// Supports FLOAT8_E4M3 -> FLOAT32 (mode 0, primary) and SINT8 -> SINT32 (mode 1, fallback).
#ifndef UPWAYS_V6_COMMON_GLSL
#define UPWAYS_V6_COMMON_GLSL

#ifndef UPWAYS_PRECISION_MODE
#define UPWAYS_PRECISION_MODE 0
#endif

#define UPWAYS_IS_FP8  (UPWAYS_PRECISION_MODE == 0)
#define UPWAYS_IS_INT8 (UPWAYS_PRECISION_MODE == 1)

#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_control_flow_attributes : enable
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#if UPWAYS_IS_FP8
#extension GL_EXT_float_e4m3 : require
#endif

#include "rgb9e5.glsl"

// -----------------------------------------------------------------------------
// Push Constants (128 bytes exact, matching Pathways UpwaysV5PushConstants)
// -----------------------------------------------------------------------------
layout(push_constant) uniform UpwaysV6PushConstants {
    uint  lrWidth;        // 0  (active band/full LR width)
    uint  lrHeight;       // 4  (active band/full LR height)
    uint  hrWidth;        // 8  (active band/full HR width)
    uint  hrHeight;       // 12 (active band/full HR height)
    float jitterX;        // 16 (LR pixels)
    float jitterY;        // 20 (LR pixels)
    uint  frameIndex;     // 24
    uint  flags;          // 28: bit 0=RESET, bit 1=SR, bit 2=TWO_STEP_HALF, bit 3=FUSED_BAND_PACK
    uint  inW;            // 32 (stage input width)
    uint  inH;            // 36 (stage input height)
    uint  outW;           // 40 (stage output width)
    uint  outH;           // 44 (stage output height)
    uint  off0;           // 48 (stage-specific param / block index / step param)
    uint  off1;           // 52 (stage-specific param / packed half2x16 / token count)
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

const uint UPWAYS_V6_FLAG_RESET_HISTORY   = 1u;
const uint UPWAYS_V6_FLAG_ENABLE_SUPERRES = 2u;
const uint UPWAYS_V6_FLAG_TWO_STEP_MID    = 4u;
const uint UPWAYS_V6_FLAG_FUSED_BAND_PACK = 8u;

bool hasUpwaysLiveCamV6() {
    return (pc.camMotionParams.y > 0.5);
}

// -----------------------------------------------------------------------------
// Math, Activation & Guard Helpers
// -----------------------------------------------------------------------------
float upwaysLrelu(float x) {
    return (x >= 0.0) ? x : (0.125 * x);
}

vec4 upwaysLrelu4(vec4 v) {
    return mix(0.125 * v, v, greaterThanEqual(v, vec4(0.0)));
}

float upwaysSigmoid(float z) {
    return 1.0 / (1.0 + exp2(-1.4426950409 * clamp(z, -16.0, 16.0)));
}

float zeroCenteredGate(float z) {
    float zp = max(z, 0.0);
    float zp2 = zp * zp;
    return zp2 / (1.0 + zp2);
}

vec4 zeroCenteredGate4(vec4 z) {
    vec4 zp = max(z, vec4(0.0));
    vec4 zp2 = zp * zp;
    return zp2 / (vec4(1.0) + zp2);
}

float fastPow8(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return x4 * x4;
}

float fastPow12(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    return x4 * x4 * x4;
}

float fastPow16(float x) {
    float x2 = x * x;
    float x4 = x2 * x2;
    float x8 = x4 * x4;
    return x8 * x8;
}

float fastPow32(float x) {
    float x16 = fastPow16(x);
    return x16 * x16;
}

float upwaysLuma(vec3 c) {
    return dot(max(c, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722));
}

float safeLog1pF(float x) {
    return log2(1.0 + clamp(x, 0.0, 65504.0)) * 0.69314718056;
}

vec3 safeLog1p(vec3 v) {
    return log2(vec3(1.0) + clamp(v, vec3(0.0), vec3(65504.0))) * 0.69314718056;
}

float upwaysLog1pLuma(vec3 c) {
    return dot(log2(vec3(1.0) + clamp(c, vec3(0.0), vec3(65504.0))), vec3(0.1473630906, 0.4957388635, 0.0500452264));
}

vec4 bilinearCoordsAlignFalse(ivec2 dstPx, ivec2 dstDim, ivec2 srcDim, out ivec2 c0, out ivec2 c1) {
    vec2 sc = (vec2(dstPx) + vec2(0.5)) * (vec2(srcDim) / vec2(dstDim)) - vec2(0.5);
    ivec2 i0 = ivec2(floor(sc));
    vec2 f = clamp(sc - vec2(i0), vec2(0.0), vec2(1.0));
    c0 = clamp(i0, ivec2(0), srcDim - 1);
    c1 = clamp(i0 + 1, ivec2(0), srcDim - 1);
    vec2 omf = vec2(1.0) - f;
    return vec4(omf.x * omf.y, f.x * omf.y, omf.x * f.y, f.x * f.y);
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

vec3 normalizeNormalV6(vec3 n) {
    float l2 = dot(n, n);
    return (l2 > 1e-10) ? (n * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
}

vec3 rotateByQuatV6(vec4 q, vec3 v) {
    float qLen2 = dot(q, q);
    vec4 qn = (qLen2 > 1e-16) ? (q * inversesqrt(qLen2)) : vec4(0.0, 0.0, 0.0, 1.0);
    vec3 t = 2.0 * cross(qn.xyz, v);
    return v + qn.w * t + cross(qn.xyz, t);
}

float computeExpectedPrevZV6(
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
    vec3 prevViewPos = rotateByQuatV6(invQ, currViewPos) + pc.currToPrevTransView.xyz;
    return clamp(-prevViewPos.z, 1e-2, 10000.0);
}

bool isSkyOrEmissiveOnly(float linearDepth, float matClass, vec3 aDiff, vec3 aSpec) {
    if (linearDepth >= 9999.0) {
        return true;
    }
    float maxA = max(max(aDiff.r, max(aDiff.g, aDiff.b)), max(aSpec.r, max(aSpec.g, aSpec.b)));
    return (matClass < 0.05 && maxA < 1e-5);
}

// -----------------------------------------------------------------------------
// Bounded Invertible HDR Perceptual Log-Oklab (Section 5.1)
// L in [0, 11.09], a in [-0.87, +1.10], b in [-1.45, +0.73] for r in [0, 65504]^3
// -----------------------------------------------------------------------------
vec3 hdrLogOklab(vec3 r) {
    vec3 rc = clampFp16Rgb(sanitizeRgb(r));
    vec3 lms = vec3(
        0.4122214708 * rc.r + 0.5363325363 * rc.g + 0.0514459929 * rc.b,
        0.2119034982 * rc.r + 0.6806995451 * rc.g + 0.1073969566 * rc.b,
        0.0883024619 * rc.r + 0.2817188376 * rc.g + 0.6299787005 * rc.b
    );
    vec3 ll = log2(vec3(1.0) + max(lms, vec3(0.0)));
    return vec3(
        0.1458757741 * ll.x + 0.5500939278 * ll.y - 0.0028225278 * ll.z,
        1.3710440789 * ll.x - 1.6833717844 * ll.y + 0.3123277055 * ll.z,
        0.0179553104 * ll.x + 0.5425760542 * ll.y - 0.5605313388 * ll.z
    );
}

vec3 hdrLogOklabInv(vec3 oklab) {
    vec3 ll = vec3(
        oklab.x + 0.3963377774 * oklab.y + 0.2158037573 * oklab.z,
        oklab.x - 0.1055613458 * oklab.y - 0.0638541728 * oklab.z,
        oklab.x - 0.0894841775 * oklab.y - 1.2914855480 * oklab.z
    );
    vec3 lms = max(exp2(clamp(ll, vec3(-10.0), vec3(11.15)) * 1.4426950409) - vec3(1.0), vec3(0.0));
    vec3 rgb = vec3(
        +4.0767416621 * lms.x - 3.3077115913 * lms.y + 0.2309699292 * lms.z,
        -1.2684380046 * lms.x + 2.6097574011 * lms.y - 0.3413193965 * lms.z,
        -0.0041960863 * lms.x - 0.7034186147 * lms.y + 1.7076147010 * lms.z
    );
    return clampFp16Rgb(rgb);
}

// -----------------------------------------------------------------------------
// Hardware FP8 E4M3fn & Static INT8 Quantization Helpers
// -----------------------------------------------------------------------------
const float UPWAYS_V6_INT8_ACT_MAX = 12.0;

uint encodeE4M3Byte(float x) {
#if UPWAYS_IS_FP8
    float xc = clamp(x, -448.0, 448.0);
    return uint(uint8_t(floate4m3BitsToIntEXT(floate4m3_t(xc))));
#else
    if (isnan(x)) return 0x7Fu;
    uint signBit = (x < 0.0) ? 0x80u : 0x00u;
    float ax = min(abs(x), 448.0);
    if (ax < 0.0009765625) return signBit;
    if (ax < 0.015625) {
        uint q = uint(roundEven(ax * 512.0));
        if (q >= 8u) return signBit | (1u << 3u);
        return signBit | (q & 0x7u);
    }
    int exp2v;
    float mant = frexp(ax, exp2v);
    int e = exp2v - 1 + 7;
    uint m = uint(roundEven((mant * 2.0 - 1.0) * 8.0));
    if (m >= 8u) { m = 0u; e += 1; }
    if (e > 15 || (e == 15 && m > 6u)) { e = 15; m = 6u; }
    return signBit | (uint(e) << 3u) | (m & 0x7u);
#endif
}

float decodeE4M3Byte(uint b) {
#if UPWAYS_IS_FP8
    return float(intBitsToFloate4m3EXT(int8_t(uint8_t(b & 0xFFu))));
#else
    uint u = b & 0xFFu;
    float s = ((u & 0x80u) != 0u) ? -1.0 : 1.0;
    uint e = (u >> 3u) & 0xFu;
    uint m = u & 0x7u;
    if (e == 0u) return s * (float(m) / 512.0);
    if (e == 15u && m == 7u) return 0.0;
    return s * exp2(float(int(e) - 7)) * (1.0 + float(m) / 8.0);
#endif
}

uint packFp8Vec4(vec4 v) {
#if UPWAYS_IS_FP8
    vec4 vc = clamp(v, vec4(-448.0), vec4(448.0));
    return pack32(floate4m3BitsToUintEXT(fe4m3vec4(vc)));
#else
    return encodeE4M3Byte(v.x)
         | (encodeE4M3Byte(v.y) << 8u)
         | (encodeE4M3Byte(v.z) << 16u)
         | (encodeE4M3Byte(v.w) << 24u);
#endif
}

vec4 unpackFp8Vec4(uint u) {
#if UPWAYS_IS_FP8
    return vec4(uintBitsToFloate4m3EXT(unpack8(u)));
#else
    return vec4(
        decodeE4M3Byte(u),
        decodeE4M3Byte(u >> 8u),
        decodeE4M3Byte(u >> 16u),
        decodeE4M3Byte(u >> 24u)
    );
#endif
}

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

uint packAct4(vec4 v) {
#if UPWAYS_IS_FP8
    return packFp8Vec4(v);
#else
    return packInt8Vec4(v, vec4(UPWAYS_V6_INT8_ACT_MAX));
#endif
}

vec4 unpackAct4(uint u) {
#if UPWAYS_IS_FP8
    return unpackFp8Vec4(u);
#else
    return unpackInt8Vec4(u, vec4(UPWAYS_V6_INT8_ACT_MAX));
#endif
}

uvec2 packHalf4(vec4 v) {
    return uvec2(packHalf2x16(v.xy), packHalf2x16(v.zw));
}

vec4 unpackHalf4(uvec2 u) {
    return vec4(unpackHalf2x16(u.x), unpackHalf2x16(u.y));
}

// -----------------------------------------------------------------------------
// Bilinear Gather & 41 B/px Compact G-Buffer Unpacking (Pathways Contract)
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
    out bool transBit,
    out bool zeroDiffAlb
) {
    unpackCompactNormalDepth(pg, viewNormal, linDepth);
    transBit     = (pg.y & (1u << 16u)) != 0u;
    zeroDiffAlb  = (pg.y & (1u << 17u)) != 0u;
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

void demodulateAndFoldV6(
    uvec2 irr,
    vec3 aDiff,
    vec3 aSpec,
    vec3 skipRad,
    float linDepth,
    float matClass,
    bool transBit,
    bool zeroDiffAlb,
    float specInvZ,
    out vec3 rawDiff,
    out vec3 rawSpec,
    out vec3 aDiffEff,
    out vec3 aSpecEff,
    out vec3 skipEff,
    out bool isSky,
    out bool isDiel,
    out bool isTrans
) {
    vec3 irrD = (irr.x != 0u) ? sanitizeRgb(unpackRGB9E5(irr.x)) : vec3(0.0);
    vec3 irrS = (irr.y != 0u) ? sanitizeRgb(unpackRGB9E5(irr.y)) : vec3(0.0);
    rawDiff = (irr.x != 0u) ? clampFp16Rgb(demodulateMlSafe(irrD, aDiff)) : vec3(0.0);
    rawSpec = (irr.y != 0u) ? clampFp16Rgb(demodulateMlSafe(irrS, aSpec)) : vec3(0.0);
    isSky   = (!transBit) && isSkyOrEmissiveOnly(linDepth, matClass, aDiff, aSpec);
    isTrans = (!isSky) && (transBit || (specInvZ < -1e-5) || ((matClass > 0.55) && (matClass < 0.79)));
    isDiel  = isTrans || ((!isSky) && zeroDiffAlb);

    vec3 rawSky = (linDepth >= 9999.0 && !isTrans)
        ? sanitizeRgb(skipRad)
        : ((isSky && transBit)
            ? clampFp16Rgb(irrD + irrS + sanitizeRgb(skipRad))
            : clampFp16Rgb(aDiff * rawDiff + aSpec * rawSpec + sanitizeRgb(skipRad)));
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

void demodulateAndFoldV6(
    uvec2 irr,
    vec3 aDiff,
    vec3 aSpec,
    vec3 skipRad,
    float linDepth,
    float matClass,
    bool transBit,
    bool zeroDiffAlb,
    float specInvZ,
    out vec3 rawDiff,
    out vec3 rawSpec,
    out vec3 aDiffEff,
    out vec3 aSpecEff,
    out vec3 skipEff,
    out bool isSky,
    out bool isDiel
) {
    bool unusedTrans;
    demodulateAndFoldV6(
        irr, aDiff, aSpec, skipRad, linDepth, matClass, transBit, zeroDiffAlb, specInvZ,
        rawDiff, rawSpec, aDiffEff, aSpecEff, skipEff, isSky, isDiel, unusedTrans
    );
}

vec2 octEncodeV6(vec3 n) {
    vec3 an = abs(n);
    float invL1 = 1.0 / max(an.x + an.y + an.z, 1e-8);
    vec2 e = n.xy * invL1;
    if (n.z < 0.0) {
        float ox = (1.0 - abs(e.y)) * (e.x >= 0.0 ? 1.0 : -1.0);
        float oy = (1.0 - abs(e.x)) * (e.y >= 0.0 ? 1.0 : -1.0);
        e = vec2(ox, oy);
    }
    return clamp(e, vec2(-1.0), vec2(1.0));
}

vec3 octDecodeV6(vec2 e) {
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        float ox = (1.0 - abs(v.y)) * (v.x >= 0.0 ? 1.0 : -1.0);
        float oy = (1.0 - abs(v.x)) * (v.y >= 0.0 ? 1.0 : -1.0);
        v.x = ox;
        v.y = oy;
    }
    return v * inversesqrt(dot(v, v));
}

uint packGeomL0V6(vec3 nrm, float packedZ) {
    vec2 e = octEncodeV6(nrm);
    ivec2 q = clamp(ivec2(roundEven(e * 127.0)), ivec2(-127), ivec2(127));
    uvec2 u = uvec2(q) & uvec2(0xFFu);
    uint pz16 = packHalf2x16(vec2(packedZ, 0.0)) & 0xFFFFu;
    return u.x | (u.y << 8u) | (pz16 << 16u);
}

void unpackGeomL0V6(uint g, out vec3 nrm, out float packedZ) {
    vec2 e = vec2(
        float(bitfieldExtract(int(g), 0, 8)),
        float(bitfieldExtract(int(g), 8, 8))
    ) * (1.0 / 127.0);
    nrm = octDecodeV6(e);
    packedZ = unpackHalf2x16(g >> 16u).x;
}

#endif // UPWAYS_V6_COMMON_GLSL
