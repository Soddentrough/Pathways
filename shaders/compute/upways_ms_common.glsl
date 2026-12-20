#ifndef UPWAYS_MS_COMMON_GLSL
#define UPWAYS_MS_COMMON_GLSL

#include "rgb9e5.glsl"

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

uvec4 packRadRemodCompact(vec3 aDiffRemod, vec3 aSpecRemod, vec3 skipEff) {
    return uvec4(
        packUnorm4x8(vec4(aDiffRemod, 0.0)),
        packUnorm4x8(vec4(aSpecRemod, 0.0)),
        any(greaterThan(skipEff, vec3(0.0))) ? packRGB9E5(skipEff) : 0u,
        0u
    );
}

void unpackRadRemodCompact(uvec4 r, out vec3 aDiffRemod, out vec3 aSpecRemod, out vec3 skipEff) {
    aDiffRemod = unpackUnorm4x8(r.x).xyz;
    aSpecRemod = unpackUnorm4x8(r.y).xyz;
    skipEff = (r.z != 0u) ? unpackRGB9E5(r.z) : vec3(0.0);
}

uvec4 packPreAuxCompact(float histSurf, float histSpec, float m1Id, float m2Id, float stdIdUcb, float spatialVarId, float pHitId, float disoccLr, float disoccSpec, float reactive) {
    return uvec4(
        packHalf2x16(vec2(histSurf, histSpec)),
        packHalf2x16(vec2(m1Id, m2Id)),
        packHalf2x16(vec2(stdIdUcb, spatialVarId)),
        packUnorm4x8(vec4(pHitId, disoccLr, disoccSpec, reactive))
    );
}

void unpackPreAuxCompact(
    uvec4 a,
    out float histSurf, out float histSpec, out float pHitId, out float m1Id, out float m2Id,
    out float stdIdUcb, out float spatialVarId, out float disoccLr, out float disoccSpec,
    out float reactive, out float invSqrtHs, out float hNzId
) {
    vec2 hs = unpackHalf2x16(a.x);
    vec2 ms = unpackHalf2x16(a.y);
    vec2 sv = unpackHalf2x16(a.z);
    vec4 u = unpackUnorm4x8(a.w);
    histSurf = hs.x;
    histSpec = hs.y;
    m1Id = ms.x;
    m2Id = ms.y;
    stdIdUcb = sv.x;
    spatialVarId = sv.y;
    pHitId = u.x;
    disoccLr = u.y;
    disoccSpec = u.z;
    reactive = u.w;
    invSqrtHs = inversesqrt(max(histSurf, 1.0));
    hNzId = histSurf * clamp(pHitId, 0.05, 1.0);
}

uvec4 packLrStateMeta(vec3 nrm, float linDepth, float specHit, bool isSky, float histSurf, float histSpec, float pHitId, float rough, float m1Id, float m2Id) {
    return uvec4(
        packOct32(nrm),
        packHalf2x16(vec2(linDepth, isSky ? -1.0 : max(specHit, 0.0))),
        packUnorm4x8(vec4(clamp(histSurf / 24.0, 0.0, 1.0), clamp(histSpec / 16.0, 0.0, 1.0), clamp(pHitId, 0.0, 1.0), clamp(rough, 0.0, 1.0))),
        packHalf2x16(vec2(m1Id, m2Id))
    );
}

void unpackLrStateMeta(
    uvec4 m,
    out vec3 nrm, out float linDepth, out float specHit, out bool isSky,
    out float histSurf, out float histSpec, out float pHitId, out float rough, out float m1Id, out float m2Id
) {
    nrm = unpackOct32(m.x);
    vec2 ds = unpackHalf2x16(m.y);
    linDepth = clamp(sanScalar(ds.x, 10000.0), 0.0, 10000.0);
    isSky = (ds.y < -0.5);
    specHit = isSky ? 0.0 : max(sanScalar(ds.y, 0.0), 0.0);
    vec4 u = unpackUnorm4x8(m.z);
    histSurf = u.x * 24.0;
    histSpec = u.y * 16.0;
    pHitId = u.z;
    rough = clamp(u.w, 0.0, 1.0);
    vec2 ms = unpackHalf2x16(m.w);
    m1Id = ms.x;
    m2Id = ms.y;
}

void onlineSoftmaxTap(float ck, vec3 tap, inout float m, inout float wSum, inout vec3 acc) {
    if (ck > m) {
        float sc = exp(m - ck);
        wSum *= sc;
        acc *= sc;
        m = ck;
    }
    float e = exp(ck - m);
    wSum += e;
    acc += tap * e;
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

vec3 karisExpandHdr(vec3 muK) {
    float lumaK = clamp(upwaysLuma(muK), 0.0, 0.99999);
    float scale = 1.0 / max(1.0 - lumaK, 1e-4);
    return clamp(muK * scale, vec3(0.0), vec3(65504.0));
}

void computeGeom3x3Tap(
    float zC, vec3 nC, bool skyC,
    float zN, vec3 nN, bool skyN,
    out float logPriorUnit, out float wFirefly, out bool skyMismatch
) {
    skyMismatch = (skyC != skyN);
    if (skyMismatch) {
        logPriorUnit = -30.0;
        wFirefly = 0.0;
        return;
    }
    if (skyC) {
        logPriorUnit = 0.0;
        wFirefly = 1.0;
        return;
    }
    float cosView = clamp(abs(nC.z), 0.15, 1.0);
    float relDz = (abs(zN - zC) / max(zC, 0.10)) * cosView;
    float nd = clamp(dot(nN, nC), 0.0, 1.0);
    float dzTerm = relDz / 0.05;
    float dnTerm = (1.0 - nd) / 0.25;
    logPriorUnit = -clamp(dzTerm * dzTerm + dnTerm * dnTerm, 0.0, 20.0);
    float dzFf = relDz / 0.04;
    wFirefly = exp(-dzFf * dzFf) * (nd * nd * nd * nd);
}

float computeUpsampleLogWeight(
    vec4 gFineA, vec4 gFineB,
    vec4 gCoarseA, vec4 gCoarseB,
    float wBilin,
    float pen[6],
    out float affOut,
    out float skyCompatOut
) {
    float zF = gFineA.x, zC = gCoarseA.x;
    vec3 nF = gFineA.yzw, nC = gCoarseA.yzw;
    float rF = gFineB.x, rC = gCoarseB.x;
    float hF = gFineB.y, hC = gCoarseB.y;
    bool skyF = gFineB.z > 0.5, skyC = gCoarseB.z > 0.5;
    float psrF = gFineB.w, psrC = gCoarseB.w;
    float cosView = clamp(abs(nF.z), 0.15, 1.0);
    float effRelDz = (abs(zC - zF) / max(zF, 0.10)) * cosView;
    float oneMinusNd = clamp(1.0 - dot(nC, nF), 0.0, 2.0);
    float dRough = abs(rC - rF);
    float dHit = abs(hC - hF);
    float dPsr = abs(psrC - psrF);
    float zRatio = effRelDz / 0.06;
    float cost = pen[0] * zRatio * zRatio
               + pen[1] * oneMinusNd
               + pen[2] * dRough
               + pen[3] * dHit
               + pen[4] * dPsr;
    skyCompatOut = (skyF == skyC) ? 1.0 : 0.0;
    float costSoft = 40.0 * (cost / (40.0 + cost));
    affOut = exp(-costSoft);
    return log(max(wBilin, 1e-6)) - costSoft - 35.0 * (1.0 - skyCompatOut);
}

#endif // UPWAYS_MS_COMMON_GLSL
