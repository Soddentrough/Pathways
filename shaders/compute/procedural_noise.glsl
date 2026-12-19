#ifndef PROCEDURAL_NOISE_GLSL
#define PROCEDURAL_NOISE_GLSL

// =============================================================================
// Pathways Procedural Noise & Terrain Shading Module
// Optimized for AMD RDNA 4 (gfx1201) Wave32 Execution
// Continuous 3D noise functions with analytical gradients and zero memory lookups
// =============================================================================

// Pure ALU 3D integer bit-permutation hash (zero memory / LDS lookups)
vec3 hash33(vec3 p) {
    uvec3 u = uvec3(floatBitsToInt(p));
    u = (u ^ (u.yzx >> 15u)) * 0x45d9f3bu;
    u = (u ^ (u.zxy >> 15u)) * 0x45d9f3bu;
    u = u ^ (u >> 16u);
    return vec3(u) * (2.0 / 4294967295.0) - 1.0;
}

// 3D Simplex noise with simultaneous analytical gradient
// Sequential corner evaluation minimizes simultaneously live temporaries (saves VGPRs on RDNA 3/4)
float simplex3D_grad(vec3 p, out vec3 grad) {
    const float F3 = 1.0 / 3.0;
    const float G3 = 1.0 / 6.0;

    // 1. Skew space to determine simplex origin
    vec3 s = floor(p + dot(p, vec3(F3)));
    vec3 x0 = p - s + dot(s, vec3(G3));

    // 2. Simplex traversal order (step-based branchless sort)
    vec3 e = step(x0.yzx, x0.xyz);
    vec3 i1 = e * (1.0 - e.zxy);
    vec3 i2 = 1.0 - e.zxy * (1.0 - e.xyz);

    // 3. Evaluate the 4 simplex corners sequentially to avoid holding 4 corners live simultaneously
    float val = 0.0;
    grad = vec3(0.0);

    for (int corner = 0; corner < 4; ++corner) {
        vec3 off = (corner == 0) ? vec3(0.0)
                 : ((corner == 1) ? i1
                 : ((corner == 2) ? i2 : vec3(1.0)));
        vec3 xc = x0 - off + float(corner) * G3;
        float w = max(0.6 - dot(xc, xc), 0.0);
        float w2 = w * w;
        float w4 = w2 * w2;
        vec3 g = hash33(s + off);
        float gdotx = dot(g, xc);
        val += w4 * gdotx;
        grad += g * w4 + xc * ((w * w2) * gdotx * -8.0);
    }

    grad *= 32.0;
    return 32.0 * val;
}

// Low-register 2D Voronoi (9-cell neighborhood) for cracks, rock fissures, and pebble patterns
void voronoi2D(vec2 p, out float f1, out float f2) {
    vec2 cell = floor(p);
    vec2 frac = fract(p);
    f1 = 8.0;
    f2 = 8.0;

    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            vec2 neighbor = vec2(float(i), float(j));
            vec2 pt = neighbor + 0.5 + 0.4 * hash33(vec3(cell + neighbor, 1.0)).xy;
            vec2 diff = pt - frac;
            float d = dot(diff, diff);
            if (d < f1) {
                f2 = f1;
                f1 = d;
            } else if (d < f2) {
                f2 = d;
            }
        }
    }
    f1 = sqrt(f1);
    f2 = sqrt(f2);
}

float voronoi2D(vec2 p) {
    float f1, f2;
    voronoi2D(p, f1, f2);
    return f1;
}

// Multi-scale Fractal Brownian Motion (fBM) with fixed orthogonal 3D domain rotation
// Breaks axis alignment and eliminates visible grid artifacts using minimal octaves
float fbm3D_grad(vec3 p, int octaves, out vec3 outGrad) {
    float value = 0.0;
    float amplitude = 0.5;
    float frequency = 1.0;
    outGrad = vec3(0.0);

    const mat3 rot = mat3(
        0.00,  0.80,  0.60,
       -0.80,  0.36, -0.48,
       -0.60, -0.48,  0.64
    );
    const mat3 rotT = transpose(rot);

    vec3 currentP = p;

    for (int i = 0; i < octaves; ++i) {
        vec3 g;
        float n = simplex3D_grad(currentP * frequency, g);
        value += amplitude * n;
        vec3 gWorld = g;
        for (int r = 0; r < i; ++r) {
            gWorld = rotT * gWorld;
        }
        outGrad += (amplitude * frequency) * gWorld;
        currentP = rot * currentP;
        frequency *= 2.0;
        amplitude *= 0.5;
    }
    return value;
}

// Directional water wave spectrum (Gerstner/sinusoidal superposition)
// Accumulates 6 directional wave components across deep swell, cross chop, and capillary ripples
vec3 evaluateWaterWaves(vec3 pos, float time, out vec3 normalOffset) {
    const vec2 D[6] = vec2[6](
        vec2(0.7071, 0.7071),
        vec2(-0.6000, 0.8000),
        vec2(0.9138, -0.4061),
        vec2(-0.3162, -0.9487),
        vec2(0.8660, 0.5000),
        vec2(-0.5000, -0.8660)
    );
    // (spatial frequency k, temporal angular frequency w, amplitude A)
    const vec3 waveP[6] = vec3[6](
        vec3(0.7854, 0.9425, 0.0750), // lambda=8.0m, c=1.2m/s, amp=0.075 (deep swell)
        vec3(1.2566, 1.8849, 0.0900), // lambda=5.0m, c=1.5m/s, amp=0.090 (deep swell)
        vec3(3.1416, 6.5973, 0.0600), // lambda=2.0m, c=2.1m/s, amp=0.060 (cross chop)
        vec3(5.2360, 14.660, 0.0375), // lambda=1.2m, c=2.8m/s, amp=0.0375 (cross chop)
        vec3(10.472, 33.510, 0.0150), // lambda=0.6m, capillary, amp=0.015 (fine specular glints)
        vec3(15.708, 55.000, 0.0075)  // lambda=0.4m, capillary, amp=0.0075 (fine specular glints)
    );

    vec2 dH = vec2(0.0);
    for (int w = 0; w < 6; ++w) {
        float ph = dot(D[w], pos.xz) * waveP[w].x + time * waveP[w].y;
        dH += D[w] * (waveP[w].x * waveP[w].z * cos(ph));
    }
    normalOffset = vec3(-dH.x, 0.0, -dH.y);
    return normalize(vec3(-dH.x, 1.0, -dH.y));
}

vec3 evalProceduralWaterNormal(vec2 xzPos, float time) {
    vec3 dummyOffset;
    return evaluateWaterWaves(vec3(xzPos.x, 0.0, xzPos.y), time, dummyOffset);
}

// Band-limited world-space terrain break-up (WP-1F)
float terrainBandFade(float dist, float fadeStart, float fadeEnd) {
    return 1.0 - smoothstep(fadeStart, fadeEnd, dist);
}

void applyTerrainBandLimitedBreakup(
    vec3 worldPos,
    float hitDist,
    inout vec3 albedoRgb,
    inout float roughness,
    inout vec3 shadingNormal)
{
    vec3 gMacro;
    float macroNoise = simplex3D_grad(worldPos * 0.015625, gMacro);

    float mesoFade = terrainBandFade(hitDist, 60.0, 280.0);
    vec3 gMeso = vec3(0.0);
    float mesoNoise = (mesoFade > 0.001) ? simplex3D_grad(worldPos * 0.11, gMeso) : 0.0;

    float microFade = terrainBandFade(hitDist, 12.0, 45.0);
    vec3 gMicro = vec3(0.0);
    float microNoise = (microFade > 0.001) ? simplex3D_grad(worldPos * 0.85, gMicro) : 0.0;

    float albedoMod = 1.0 + 0.16 * macroNoise + 0.14 * mesoFade * mesoNoise + 0.10 * microFade * microNoise;
    albedoRgb = max(albedoRgb * albedoMod, vec3(0.01));
    roughness = clamp(roughness + 0.08 * macroNoise + 0.12 * mesoFade * mesoNoise, 0.15, 0.98);

    if (microFade > 0.001) {
        vec3 gradProj = gMicro - dot(gMicro, shadingNormal) * shadingNormal;
        shadingNormal = normalize(shadingNormal - gradProj * (0.14 * microFade));
    }
}

#endif // PROCEDURAL_NOISE_GLSL
