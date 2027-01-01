#ifndef UPWAYS_S4_COMMON_GLSL
#define UPWAYS_S4_COMMON_GLSL

// Shared math, packing, and color utilities for Upways S4c_Lite_RegMLP_HR_v2b (UWSW v5).
// Exact 1:1 parity with upways/models/ops.py, frontend3d.py, and models_s2_cache.py.

uint packRGB9E5(vec3 rgb) {
    const float MAX_RGB9E5 = 65408.0;
    vec3 c = clamp(rgb, vec3(0.0), vec3(MAX_RGB9E5));
    float maxc = max(c.r, max(c.g, c.b));
    if (maxc <= 0.0) return 0u;
    int expShared = max(-15 - 1, int(floor(log2(maxc)))) + 1 + 15;
    float denom = exp2(float(expShared - 15 - 9));
    int maxm = int(floor(maxc / denom + 0.5));
    if (maxm == 512) {
        denom *= 2.0;
        expShared += 1;
    }
    expShared = clamp(expShared, 0, 31);
    uint rm = uint(clamp(int(floor(c.r / denom + 0.5)), 0, 511));
    uint gm = uint(clamp(int(floor(c.g / denom + 0.5)), 0, 511));
    uint bm = uint(clamp(int(floor(c.b / denom + 0.5)), 0, 511));
    return rm | (gm << 9u) | (bm << 18u) | (uint(expShared) << 27u);
}

vec3 unpackRGB9E5(uint v) {
    if (v == 0u) return vec3(0.0);
    int expShared = int(v >> 27u);
    float scale = exp2(float(expShared - 15 - 9));
    return vec3(
        float(v & 0x1FFu) * scale,
        float((v >> 9u) & 0x1FFu) * scale,
        float((v >> 18u) & 0x1FFu) * scale
    );
}

uvec4 packUvec4(vec4 a, vec4 b) {
    return uvec4(packHalf2x16(a.xy), packHalf2x16(a.zw), packHalf2x16(b.xy), packHalf2x16(b.zw));
}

void unpackUvec4(uvec4 r, out vec4 a, out vec4 b) {
    vec2 p0 = unpackHalf2x16(r.x);
    vec2 p1 = unpackHalf2x16(r.y);
    vec2 p2 = unpackHalf2x16(r.z);
    vec2 p3 = unpackHalf2x16(r.w);
    a = vec4(p0.x, p0.y, p1.x, p1.y);
    b = vec4(p2.x, p2.y, p3.x, p3.y);
}

uvec4 packRad4Rgb9e5(vec3 a, vec3 b, vec3 c, vec3 d) {
    return uvec4(
        any(greaterThan(a, vec3(0.0))) ? packRGB9E5(a) : 0u,
        any(greaterThan(b, vec3(0.0))) ? packRGB9E5(b) : 0u,
        any(greaterThan(c, vec3(0.0))) ? packRGB9E5(c) : 0u,
        any(greaterThan(d, vec3(0.0))) ? packRGB9E5(d) : 0u
    );
}

void unpackRad4Rgb9e5(uvec4 r, out vec3 a, out vec3 b, out vec3 c, out vec3 d) {
    a = (r.x != 0u) ? unpackRGB9E5(r.x) : vec3(0.0);
    b = (r.y != 0u) ? unpackRGB9E5(r.y) : vec3(0.0);
    c = (r.z != 0u) ? unpackRGB9E5(r.z) : vec3(0.0);
    d = (r.w != 0u) ? unpackRGB9E5(r.w) : vec3(0.0);
}

uvec2 packRad2Rgb9e5(vec3 a, vec3 b) {
    return uvec2(
        any(greaterThan(a, vec3(0.0))) ? packRGB9E5(a) : 0u,
        any(greaterThan(b, vec3(0.0))) ? packRGB9E5(b) : 0u
    );
}

void unpackRad2Rgb9e5(uvec2 r, out vec3 a, out vec3 b) {
    a = (r.x != 0u) ? unpackRGB9E5(r.x) : vec3(0.0);
    b = (r.y != 0u) ? unpackRGB9E5(r.y) : vec3(0.0);
}

float sanScalar(float x, float dflt) {
    return (isnan(x) || isinf(x)) ? dflt : x;
}

vec3 sanRgb(vec3 v) {
    v.x = isnan(v.x) ? 0.0 : clamp(v.x, 0.0, 65504.0);
    v.y = isnan(v.y) ? 0.0 : clamp(v.y, 0.0, 65504.0);
    v.z = isnan(v.z) ? 0.0 : clamp(v.z, 0.0, 65504.0);
    return v;
}

vec3 clampFp16Rgb(vec3 v) {
    return clamp(v, vec3(0.0), vec3(65504.0));
}

vec3 normSafe(vec3 n) {
    n = vec3(sanScalar(n.x, 0.0), sanScalar(n.y, 0.0), sanScalar(n.z, 1.0));
    float l2 = dot(n, n);
    return (l2 > 1e-8) ? (n * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
}

uint packOct32(vec3 n) {
    n = normSafe(n);
    vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    if (n.z < 0.0) {
        vec2 sgn = mix(vec2(-1.0), vec2(1.0), greaterThanEqual(p, vec2(0.0)));
        p = (1.0 - abs(p.yx)) * sgn;
    }
    return packSnorm2x16(clamp(p, vec2(-1.0), vec2(1.0)));
}

vec3 unpackOct32(uint p) {
    vec2 f = clamp(unpackSnorm2x16(p), vec2(-1.0), vec2(1.0));
    float z = 1.0 - abs(f.x) - abs(f.y);
    vec2 sgn = mix(vec2(-1.0), vec2(1.0), greaterThanEqual(f, vec2(0.0)));
    vec2 xy = mix((vec2(1.0) - abs(f.yx)) * sgn, f, greaterThanEqual(vec2(z), vec2(0.0)));
    return normSafe(vec3(xy, z));
}

uvec4 packGuideL0(vec3 nrm, float linDepth, float specHit, float rough, float diffHitNorm, float hitFeat, bool isSky, bool isPsr, bool isCond, vec2 surfMv) {
    uint flagBits = (isSky ? 1u : 0u) | (isPsr ? 2u : 0u) | (isCond ? 4u : 0u);
    return uvec4(
        packOct32(nrm),
        packHalf2x16(vec2(linDepth, specHit)),
        packUnorm4x8(vec4(rough, diffHitNorm, hitFeat, float(flagBits) * (1.0 / 255.0))),
        packHalf2x16(surfMv)
    );
}

void unpackGuideL0(uvec4 g, out vec3 nrm, out float linDepth, out float rough, out bool isSky, out bool isPsr, out vec2 surfMv) {
    nrm = unpackOct32(g.x);
    vec2 dh = unpackHalf2x16(g.y);
    linDepth = dh.x;
    vec4 u = unpackUnorm4x8(g.z);
    rough = u.x;
    uint fb = (g.z >> 24u) & 0xFFu;
    isSky = (fb & 1u) != 0u;
    isPsr = (fb & 2u) != 0u;
    surfMv = unpackHalf2x16(g.w);
}

bool guideL0IsSky(uvec4 g) {
    return ((g.z & 0x01000000u) != 0u);
}

uvec4 packRadRemodFp16(vec3 aDiffRemod, vec3 aSpecRemod, vec3 skipEff) {
    return uvec4(
        packHalf2x16(aDiffRemod.xy),
        packHalf2x16(vec2(aDiffRemod.z, aSpecRemod.x)),
        packHalf2x16(aSpecRemod.yz),
        any(greaterThan(skipEff, vec3(0.0))) ? packRGB9E5(skipEff) : 0u
    );
}

void unpackRadRemodFp16(uvec4 r, out vec3 ad, out vec3 asp, out vec3 skip) {
    vec2 p0 = unpackHalf2x16(r.x);
    vec2 p1 = unpackHalf2x16(r.y);
    vec2 p2 = unpackHalf2x16(r.z);
    ad = clamp(vec3(p0.x, p0.y, p1.x), vec3(0.0), vec3(1.0));
    asp = clamp(vec3(p1.y, p2.x, p2.y), vec3(0.0), vec3(1.0));
    skip = (r.w != 0u) ? unpackRGB9E5(r.w) : vec3(0.0);
}

vec3 rotQuat(vec4 q, vec3 v) {
    vec3 u = q.xyz;
    float s = q.w;
    return 2.0 * dot(u, v) * u + (s * s - dot(u, u)) * v + 2.0 * s * cross(u, v);
}

vec3 hdrLogOklab(vec3 rgb) {
    vec3 r = clamp(rgb, vec3(0.0), vec3(65504.0));
    float l = max(0.4122214708 * r.r + 0.5363325363 * r.g + 0.0514459929 * r.b, 0.0);
    float m = max(0.2119034982 * r.r + 0.6806995451 * r.g + 0.1073969566 * r.b, 0.0);
    float s = max(0.0883024619 * r.r + 0.2817188376 * r.g + 0.6299787005 * r.b, 0.0);
    float ll = log(1.0 + l);
    float lm = log(1.0 + m);
    float ls = log(1.0 + s);
    return vec3(
        0.2104542553 * ll + 0.7936177850 * lm - 0.0040720468 * ls,
        1.9779984951 * ll - 2.4285922050 * lm + 0.4505937099 * ls,
        0.0259040371 * ll + 0.7827717662 * lm - 0.8086757660 * ls
    );
}

float sigm(float x) {
    return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

float geluF(float x) {
    float xc = clamp(x, -10.0, 10.0);
    float k = clamp(0.7978845608028654 * (xc + 0.044715 * xc * xc * xc), -10.0, 10.0);
    return 0.5 * x * (1.0 + tanh(k));
}

float computeThinLensVirtualDepth(float reflDist, float curvTerm) {
    float denom = 1.0 + reflDist * curvTerm;
    if (curvTerm >= 0.0) {
        return reflDist / max(denom, 1e-6);
    }
    return (denom > 0.25) ? min(reflDist / max(denom, 0.25), 4.0 * reflDist) : 0.0;
}

#endif // UPWAYS_S4_COMMON_GLSL
