#ifndef UPWAYS_S3_COMMON_GLSL
#define UPWAYS_S3_COMMON_GLSL

// Shared RGB9E5, FP16, Oct32, Guide, and HDR Log-Oklab utilities for Upways Stage 3 Vulkan 1.4.
// Exact 1:1 math parity with upways/models/ops.py and upways/models/v8_hybrid.py.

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

float upwaysLuma(vec3 rgb) {
    return 0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b;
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

void unpackGuideL0(uvec4 g, out vec4 ga, out vec4 gb, out float diffHitNorm, out bool isCond, out vec2 surfMv, out float specHit) {
    vec3 nrm = unpackOct32(g.x);
    vec2 dh = unpackHalf2x16(g.y);
    vec4 u = unpackUnorm4x8(g.z);
    uint fb = (g.z >> 24u) & 0xFFu;
    bool isSky = (fb & 1u) != 0u;
    bool isPsr = (fb & 2u) != 0u;
    isCond = (fb & 4u) != 0u;
    ga = vec4(dh.x, nrm);
    gb = vec4(u.x, u.z, isSky ? 1.0 : 0.0, isPsr ? 1.0 : 0.0);
    diffHitNorm = u.y;
    specHit = dh.y;
    surfMv = unpackHalf2x16(g.w);
}

uvec4 packGuideCoarse(vec3 nNorm, float linDepth, float rough, float hitFeat, bool allSky, float psrAvg, float condAvg) {
    return uvec4(
        packOct32(nNorm),
        packHalf2x16(vec2(linDepth, rough)),
        packUnorm4x8(vec4(hitFeat, allSky ? 1.0 : 0.0, psrAvg, condAvg)),
        0u
    );
}

void unpackGuideCoarse(uvec4 g, out vec4 ga, out vec4 gb, out float condAvg) {
    vec3 nrm = unpackOct32(g.x);
    vec2 dr = unpackHalf2x16(g.y);
    vec4 u = unpackUnorm4x8(g.z);
    ga = vec4(dr.x, nrm);
    gb = vec4(dr.y, u.x, u.y, u.z);
    condAvg = u.w;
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

vec3 hdrLogOklabInv(vec3 ok) {
    float ll = clamp(0.9999999985 * ok.x + 0.3963377922 * ok.y + 0.2158037581 * ok.z, -20.0, 11.5);
    float lm = clamp(1.0000000089 * ok.x - 0.1055613423 * ok.y - 0.0638541748 * ok.z, -20.0, 11.5);
    float ls = clamp(1.0000000547 * ok.x - 0.0894841821 * ok.y - 1.2914855379 * ok.z, -20.0, 11.5);
    float l = exp(ll) - 1.0;
    float m = exp(lm) - 1.0;
    float s = exp(ls) - 1.0;
    return clamp(vec3(
         4.0767416613 * l - 3.3077115904 * m + 0.2309699287 * s,
        -1.2684380041 * l + 2.6097574007 * m - 0.3413193963 * s,
        -0.0041960865 * l - 0.7034186145 * m + 1.7076147010 * s
    ), vec3(0.0), vec3(65504.0));
}

float sigm(float x) {
    return 1.0 / (1.0 + exp(-clamp(x, -20.0, 20.0)));
}

float softplusF(float x) {
    float xc = clamp(x, -16.0, 16.0);
    return (xc > 12.0) ? xc : log(1.0 + exp(xc));
}

float lreluF(float x) {
    return (x >= 0.0) ? x : (0.125 * x);
}

// Hardware 1-instruction SNORM8 feature/state packing (2x less L0 VRAM bandwidth & footprint!)
uvec4 packSnorm8x16(uvec4 fp0, uvec4 fp1, float invScale) {
    vec4 a0, a1, b0, b1;
    unpackUvec4(fp0, a0, a1);
    unpackUvec4(fp1, b0, b1);
    return uvec4(
        packSnorm4x8(clamp(a0 * invScale, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(a1 * invScale, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(b0 * invScale, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(b1 * invScale, vec4(-1.0), vec4(1.0)))
    );
}

void unpackSnorm8x16(uvec4 q, float scale, out uvec4 fp0, out uvec4 fp1) {
    fp0 = packUvec4(unpackSnorm4x8(q.x) * scale, unpackSnorm4x8(q.y) * scale);
    fp1 = packUvec4(unpackSnorm4x8(q.z) * scale, unpackSnorm4x8(q.w) * scale);
}

uvec4 packSnorm8x16Vec(vec4 a0, vec4 a1, vec4 b0, vec4 b1) {
    return uvec4(
        packSnorm4x8(clamp(a0, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(a1, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(b0, vec4(-1.0), vec4(1.0))),
        packSnorm4x8(clamp(b1, vec4(-1.0), vec4(1.0)))
    );
}

void unpackSnorm8x16Vec(uvec4 q, out vec4 a0, out vec4 a1, out vec4 b0, out vec4 b1) {
    a0 = unpackSnorm4x8(q.x);
    a1 = unpackSnorm4x8(q.y);
    b0 = unpackSnorm4x8(q.z);
    b1 = unpackSnorm4x8(q.w);
}

bool guideL0IsSky(uvec4 g) {
    return ((g.z & 0x01000000u) != 0u);
}

#endif // UPWAYS_S3_COMMON_GLSL
