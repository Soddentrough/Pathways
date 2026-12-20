#ifndef WAVEFRONT_COMMON_GLSL
#define WAVEFRONT_COMMON_GLSL

#extension GL_EXT_ray_query : enable
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_EXT_nonuniform_qualifier : enable
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#include "nrc_common.glsl"
#include "wavefront_shared.glsl"

layout(constant_id = 0) const uint WF_SPEC_PRIMARY_ONLY = 0u;
layout(constant_id = 1) const uint WF_SPEC_SIMPLE_OPAQUE_SHADOW = 0u;
layout(constant_id = 2) const uint WF_SPEC_NO_PROXY_BVH = 0u;
layout(constant_id = 3) const uint WF_SPEC_NO_ML_CAPTURE = 0u;
layout(constant_id = 4) const uint WF_SPEC_COMPACT_PRIMARY = 0u;

#define WF_EFFECTIVE_CAPTURE_ML(pcCaptureMl) ((WF_SPEC_NO_ML_CAPTURE != 0u) ? 0u : (pcCaptureMl))

#ifdef WAVEFRONT_HAS_TEX_MAX_MIPS
layout(std140, binding = 62) uniform SceneTexMaxMipsUBO {
    uvec4 sceneTexMaxMipsPacked[256];
};
uint sceneTexMaxMip(uint idx) {
    uint wordIdx = idx >> 2u;
    uint word = sceneTexMaxMipsPacked[wordIdx >> 2u][wordIdx & 3u];
    return (word >> ((idx & 3u) * 8u)) & 0xFFu;
}
#define WF_QUERY_MAX_MIP(texArr, idxExpr) float(sceneTexMaxMip(idxExpr))
#else
#define WF_QUERY_MAX_MIP(texArr, idxExpr) float(max(textureQueryLevels((texArr)[nonuniformEXT(idxExpr)]) - 1, 0))
#endif

#define DECLARE_SCENE_TEXTURES_BINDING(bind_idx) \
    layout(set = 1, binding = 0) uniform sampler2D sceneTextures[]; \
    vec4 sampleSceneTexture(uint texId, vec2 uv) { \
        uint idx = texId - 1u; \
        return textureLod(sceneTextures[nonuniformEXT(idx)], uv, 0.0); \
    } \
    vec4 sampleSceneTextureLod(uint texId, vec2 uv, float baseLod) { \
        uint idx = texId - 1u; \
        vec4 result = vec4(0.0); \
        while (true) { \
            uint firstIdx = subgroupBroadcastFirst(idx); \
            if (firstIdx == idx) { \
                float lod = clamp(baseLod + WF_QUERY_MAX_MIP(sceneTextures, firstIdx), 0.0, 12.0); \
                result = textureLod(sceneTextures[nonuniformEXT(firstIdx)], uv, lod); \
                break; \
            } \
        } \
        return result; \
    }

#define SAMPLE_SCENE_TEXTURE(texId, uv) sampleSceneTexture((texId), (uv))
#define SAMPLE_SCENE_TEXTURE_LOD(texId, uv, baseLod) sampleSceneTextureLod((texId), (uv), (baseLod))

// Ray Cone texture LOD base offset (Akenine-Möller et al. / RTXPT RayCones.hlsli):
// Returns C_Delta + log2(coneWidth) - 0.5 * log2(|N.V|) so adding log2(max(W_tex, H_tex)) yields mip level.
float computeRayConeBaseLod(uint packedTriLodHalf, float hitT, vec3 rayDir, vec3 hitNormal, float pixelSpreadAngle, uint bounce, uint pdfCode) {
    if (packedTriLodHalf == 0u) return -16.0;
    float triLod = unpackHalf2x16(packedTriLodHalf).x;
    float spreadAngle = max(pixelSpreadAngle, 1e-6);
    if (bounce > 0u && pdfCode > 0u) {
        float log2Pdf = float(pdfCode) * (1.0 / 64.0) - 20.0;
        spreadAngle = max(spreadAngle, exp2(-0.826 - 0.5 * log2Pdf));
    }
    float coneWidth = max(hitT * spreadAngle, 1e-6);
    float absNdotV = max(abs(dot(hitNormal, rayDir)), 0.25);
    float bounceBias = (bounce == 0u || pdfCode == 0u) ? -0.5 : 0.0;
    return triLod + 0.5 * log2((coneWidth * coneWidth) / absNdotV) + bounceBias;
}

// Primary (bounce == 0) and delta-unrolled specular/refraction continuations (pdfCode == 0)
// scale pixelSpreadAngle by max(displayHeight, renderHeight), applying exact negative MIP bias
// log2(renderHeight / displayHeight) for super-resolution targets while keeping rough secondary
// bounce cones (bounce > 0 && pdfCode > 0) anchored to renderHeight + BSDF cone widening.
float computeBouncePixelSpreadAngle(float absProjInvY, uint renderHeight, uint displayHeight, uint bounce, uint pdfCode) {
    bool isSharpPrimaryOrDelta = (bounce == 0u) || (pdfCode == 0u);
    uint effH = (isSharpPrimaryOrDelta && displayHeight > renderHeight)
        ? displayHeight
        : max(renderHeight, 1u);
    return 2.0 * absProjInvY / float(effH);
}

// Analytic Geometric Roughness (GPC 2026 Scalable Path Tracing / Kaplanyan-Toksvig normal variance):
// Folds curvature-induced normal variation across the pixel ray-cone footprint into roughness
// to suppress sub-pixel specular aliasing without requiring 2x2 quad derivatives.
float computeGeometricRoughness(float baseRoughness, float absKappaWorld, float hitT, float spreadAngle, float ndotv) {
    if (absKappaWorld <= 1e-4 || hitT <= 0.0 || spreadAngle <= 0.0) {
        return baseRoughness;
    }
    float coneRadius = (hitT * spreadAngle) / max(abs(ndotv), 0.2);
    float dTheta = min(absKappaWorld * coneRadius, 1.0);
    float geomVar = clamp(0.5 * dTheta * dTheta, 0.0, 0.35);
    return clamp(sqrt(baseRoughness * baseRoughness + geomVar), baseRoughness, 1.0);
}

#define PI 3.14159265358979323846
#define TWO_PI 6.28318530717958647692
#define INV_PI 0.31830988618379067154
#define EPSILON 0.0005

// Magnitude-scaled ray origin offset (RTXPT DonutGeometryHelpers/ComputeRayOrigin):
// Preserves exact EPSILON for standard scenes (|p| <= 32m) while scaling proportionally
// with floating-point coordinate magnitude at large world coordinates to prevent self-intersection.
vec3 offsetRayOrigin(vec3 p, vec3 n) {
    float maxCoord = max(1.0, max(abs(p.x), max(abs(p.y), abs(p.z))) * 0.03125);
    return p + n * (EPSILON * maxCoord);
}

// Pull normal-mapped shading normal toward view vector at extreme grazing angles
// (RTXPT ShadingData::AdjustShadingNormalAndComputeTangentSpace) to prevent black normal-map fringes.
vec3 adjustShadingNormal(vec3 N, vec3 V) {
    const float k = 0.05;
    float backFacing = (max(-k, dot(-V, N) + 1e-4) + k) * (1.0 / (1.0 + k));
    return (backFacing > 0.0) ? normalize(N + backFacing * V) : N;
}

// 3x3 Orthogonal Householder Reflection Matrix (I - 2 * N * N^T) for Primary Surface Replacement (PSR)
mat3 buildReflectionMatrix(vec3 n) {
    return mat3(1.0) - 2.0 * outerProduct(n, n);
}

// 3x3 Orthogonal Rotation Matrix rotating unit vector 'from' to unit vector 'to' (Rodrigues / Möller-Hughes)
// Used by RTXPT SplitDeltaPath (MatrixRotateFromTo) to accumulate refractive bending in the 3x3 PSR imageXform.
mat3 buildRotationMatrixFromTo(vec3 from, vec3 to) {
    vec3 v = cross(from, to);
    float c = dot(from, to);
    float k = 1.0 / max(1.0 + c, 1e-4);
    return mat3(
        v.x * v.x * k + c,     v.y * v.x * k + v.z,   v.z * v.x * k - v.y,
        v.x * v.y * k - v.z,   v.y * v.y * k + c,     v.z * v.y * k + v.x,
        v.x * v.z * k + v.y,   v.y * v.z * k - v.x,   v.z * v.z * k + c
    );
}

// =============================================================================
// 2-Slot Register-Resident Nested Dielectrics Priority Stack (RTXPT InteriorList)
// Each slot packs: [31:16] fp16 IOR (positive IEEE-754 fp16 is monotonically ordered
// as uint16, serving as both priority and exact IOR without extra Material fetches),
// [15:0] materialId.
// =============================================================================
uint packInteriorSlot(uint matId, float ior) {
    uint iorHalf = packHalf2x16(vec2(max(ior, 1.0), 0.0)) & 0xFFFFu;
    return (iorHalf << 16u) | (matId & 0xFFFFu);
}

uint interiorSlotPriority(uint slot) {
    return slot >> 16u;
}

uint interiorSlotMatId(uint slot) {
    return slot & 0xFFFFu;
}

float interiorSlotIor(uint slot) {
    return (slot != 0u) ? unpackHalf2x16(slot >> 16u).x : 1.0;
}

bool handleNestedDielectricIntersection(
    in uvec2 stack,
    uint hitMatId,
    float hitIor,
    bool frontFace,
    out float extIor,
    out float intIor
) {
    uint hitSlot = packInteriorSlot(hitMatId, hitIor);
    uint hitPrio = interiorSlotPriority(hitSlot);
    uint topPrio = interiorSlotPriority(stack.x);
    uint topMat  = interiorSlotMatId(stack.x);
    bool isTrueInterface = (hitPrio >= topPrio);

    if (frontFace) {
        extIor = interiorSlotIor(stack.x);
        intIor = hitIor;
    } else {
        extIor = hitIor;
        bool leavingTop = (topPrio > 0u && topMat == hitMatId);
        uint nextSlot = leavingTop ? stack.y : stack.x;
        intIor = interiorSlotIor(nextSlot);
    }
    return isTrueInterface;
}

void commitNestedDielectricStack(inout uvec2 stack, uint hitMatId, float hitIor, bool frontFace) {
    uint entry = packInteriorSlot(hitMatId, hitIor);
    uint hitPrio = interiorSlotPriority(entry);
    if (frontFace) {
        if (interiorSlotPriority(stack.x) > 0u && interiorSlotMatId(stack.x) == hitMatId) {
            stack.x = entry;
        } else if (interiorSlotPriority(stack.y) > 0u && interiorSlotMatId(stack.y) == hitMatId) {
            stack.y = entry;
        } else if (hitPrio >= interiorSlotPriority(stack.x)) {
            stack.y = stack.x;
            stack.x = entry;
        } else if (hitPrio >= interiorSlotPriority(stack.y)) {
            stack.y = entry;
        }
    } else {
        if (interiorSlotPriority(stack.x) > 0u && interiorSlotMatId(stack.x) == hitMatId) {
            stack.x = stack.y;
            stack.y = 0u;
        } else if (interiorSlotPriority(stack.y) > 0u && interiorSlotMatId(stack.y) == hitMatId) {
            stack.y = 0u;
        }
    }
}

#define RAY_MASK_OPAQUE 0x01
#define RAY_MASK_NON_OPAQUE 0x02
#define RAY_MASK_ALL 0xFF

#define UBO_FLAG_AERIAL_PERSPECTIVE       (1u << 15u)
#define UBO_FLAG_STOCHASTIC_LOD           (1u << 16u)
#define UBO_FLAG_DEBUG_CLUSTER_LOD_LEVELS (1u << 17u)
#define UBO_FLAG_DEBUG_CLUSTER_IDS        (1u << 18u)
#define UBO_FLAG_PROXY_BVH                (1u << 19u)
#define UBO_FLAG_GROUND_SHADOW_1SPP       (1u << 20u)
#define UBO_FLAG_DYNAMIC_TLAS             (1u << 30u)

void applyClusterDebugOverride(uint uboFlags, uint instFlags, uint instIdx, inout vec3 baseRgb, inout float metallic) {
    if ((uboFlags & (UBO_FLAG_DEBUG_CLUSTER_LOD_LEVELS | UBO_FLAG_DEBUG_CLUSTER_IDS)) == 0u) {
        return;
    }
    vec3 dbgColor = vec3(0.45);
    uint dagLevelPlus1 = (instFlags >> 8u) & 0xFFu;
    if ((uboFlags & UBO_FLAG_DEBUG_CLUSTER_IDS) != 0u) {
        uint dagNodeId = (instFlags >> 16u) & 0xFFFFu;
        uint h = (instIdx * 747796405u) ^ (dagNodeId * 2891336453u) ^ 0x9e3779b9u;
        h ^= h >> 16u;
        h *= 0x85ebca6bu;
        h ^= h >> 13u;
        vec3 raw = vec3(
            float((h >> 0u) & 255u),
            float((h >> 8u) & 255u),
            float((h >> 16u) & 255u)
        ) / 255.0;
        dbgColor = 0.22 + 0.78 * raw;
    } else {
        if (dagLevelPlus1 == 0u) {
            dbgColor = vec3(0.42, 0.44, 0.48); // Non-DAG / horizon proxy
        } else if (dagLevelPlus1 == 1u) {
            dbgColor = vec3(0.10, 0.88, 0.25); // Level 0 (Finest leaf)
        } else if (dagLevelPlus1 == 2u) {
            dbgColor = vec3(0.08, 0.78, 0.92); // Level 1
        } else if (dagLevelPlus1 == 3u) {
            dbgColor = vec3(0.95, 0.85, 0.12); // Level 2
        } else if (dagLevelPlus1 == 4u) {
            dbgColor = vec3(0.98, 0.45, 0.08); // Level 3
        } else {
            dbgColor = vec3(0.90, 0.16, 0.82); // Level 4+ (Root)
        }
    }
    baseRgb = dbgColor;
    metallic = 0.0;
}

// Picks one of 6 mutually-exclusive ray visibility bits (TLAS bits 2..7) per ray
// while keeping steady opaque/non-opaque filter bits (0..1) intact.
uint computeStochasticLodRayMask(uint baseMask, uint uboFlags, uint hashVal) {
    if ((uboFlags & UBO_FLAG_STOCHASTIC_LOD) == 0u) {
        return baseMask;
    }
    uint h = hashVal * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    uint bucket = (h ^ (h >> 22u)) % 6u;
    return (baseMask & 0x03u) | (1u << (2u + bucket));
}

// 32-bit Octahedral normal/direction encoding (Cigolle et al.)
vec2 octSign(vec2 v) {
    return mix(vec2(-1.0), vec2(1.0), greaterThanEqual(v, vec2(0.0)));
}

vec2 octEncode(vec3 v) {
    float invL1 = 1.0 / max(abs(v.x) + abs(v.y) + abs(v.z), 1e-6);
    vec2 p = v.xy * invL1;
    vec2 wrapped = (vec2(1.0) - abs(p.yx)) * octSign(p);
    return mix(wrapped, p, greaterThanEqual(vec2(v.z), vec2(0.0)));
}

vec3 octDecode(vec2 f) {
    float z = 1.0 - abs(f.x) - abs(f.y);
    vec2 wrapped = (vec2(1.0) - abs(f.yx)) * octSign(f);
    vec2 xy = mix(wrapped, f, greaterThanEqual(vec2(z), vec2(0.0)));
    return normalize(vec3(xy, z));
}

#include "rgb9e5.glsl"

uint packOct32(vec3 v) {
    float l2 = dot(v, v);
    vec3 n = (l2 > 1e-12) ? (v * inversesqrt(l2)) : vec3(0.0, 0.0, 1.0);
    return packSnorm2x16(octEncode(n));
}

vec3 unpackOct32(uint p) {
    return octDecode(unpackSnorm2x16(p));
}

// AMD FidelityFX Ray Regeneration 1.2.0 Octahedral Normal & BRDF Helpers (denoising.md §5.3.1, §5.5.2)
vec2 ffxNormalToOctahedronUv(vec3 N) {
    return octEncode(N) * 0.5 + 0.5;
}

vec3 ffxOctahedronUvToNormal(vec2 uv) {
    return octDecode(uv * 2.0 - 1.0);
}

vec3 ffxApproximateBRDF(vec3 specularAlbedo, float roughness, vec3 N, vec3 V) {
    float NoV = clamp(abs(dot(N, V)), 1e-5, 1.0);
    const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
    const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
    vec4 r = roughness * c0 + c1;
    float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    vec2 AB = vec2(-1.04, 1.04) * a004 + r.zw;
    return specularAlbedo * AB.x + AB.y;
}

vec3 demodulateMlSafe(vec3 rad, vec3 demodFactor) {
    // Sky/emissive/pure-metal/pure-dielectric channels store 0.0 and fall back to identity.
    bool valid = any(greaterThan(demodFactor, vec3(1e-4)));
    vec3 safeDenom = valid ? max(demodFactor, vec3(1e-3)) : vec3(1.0);
    return min(rad / safeDenom, vec3(65000.0));
}

// 64-byte cache-line aligned shading triangle (2 triangles per 128B RDNA 4 vector cache line)
struct Triangle {
    uint octNormal0;
    uint octNormal1;
    uint octNormal2;
    uint octTan0;

    uint octTan1;
    uint octTan2;
    uint tanSigns;
    uint materialId;

    float uv0x;
    float uv0y;
    float uv1x;
    float uv1y;

    float uv2x;
    float uv2y;
    uint padding0;
    uint reserved0;
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer TriangleBufferRef {
    Triangle tris[];
};

vec3 getTriangleNormal(in Triangle tri, in vec2 bary) {
    float u = bary.x;
    float v = bary.y;
    float w = 1.0 - u - v;
    vec3 n0 = unpackOct32(tri.octNormal0);
    vec3 n1 = unpackOct32(tri.octNormal1);
    vec3 n2 = unpackOct32(tri.octNormal2);
    return normalize(w * n0 + u * n1 + v * n2);
}

vec2 getTriangleUV(in Triangle tri, in vec2 bary) {
    float u = bary.x;
    float v = bary.y;
    float w = 1.0 - u - v;
    vec2 uv0 = vec2(tri.uv0x, tri.uv0y);
    vec2 uv1 = vec2(tri.uv1x, tri.uv1y);
    vec2 uv2 = vec2(tri.uv2x, tri.uv2y);
    return w * uv0 + u * uv1 + v * uv2;
}

vec3 getTriangleTangent(in Triangle tri, in vec2 bary) {
    float u = bary.x;
    float v = bary.y;
    float w = 1.0 - u - v;
    vec3 t0 = unpackOct32(tri.octTan0);
    vec3 t1 = unpackOct32(tri.octTan1);
    vec3 t2 = unpackOct32(tri.octTan2);
    vec3 geomTan = w * t0 + u * t1 + v * t2;
    float len = length(geomTan);
    return len > 1e-4 ? (geomTan / len) : vec3(1.0, 0.0, 0.0);
}

float getTriangleTangentSign(in Triangle tri) {
    return ((tri.tanSigns & 1u) != 0u) ? 1.0 : -1.0;
}

struct InstanceGPU {
    uint firstTriangle;
    uint numOpaqueTriangles;
    uint materialOffset;
    uint flags;
    mat4 transform;
    mat4 invTransform;
    uint64_t triangleBufferAddress;
    uint meshId;
    uint pad0;
};

layout(std430, binding = 30) readonly buffer InstancesBuffer {
    InstanceGPU instances[];
};

Triangle fetchInstanceTriangle(in InstanceGPU inst, uint triIdx) {
    return TriangleBufferRef(inst.triangleBufferAddress).tris[triIdx];
}

layout(std430, binding = 34) readonly buffer MaterialArchetypesBuffer {
    uint materialArchetypes[];
};

struct ShadeMaterial {
    vec4 albedo;
    vec4 emissive_spec;
    vec4 pbrParams;
    uvec4 tex_flags;
};

layout(std430, binding = 35) readonly buffer ShadeMaterialsBuffer {
    ShadeMaterial shadeMaterials[];
};

uint  smGetAlbedoTex(in ShadeMaterial sm)        { return sm.tex_flags.x & 0x0FFFu; }
uint  smGetAlphaMode(in ShadeMaterial sm)        { return (sm.tex_flags.x >> 12u) & 0x3u; }
bool  smIsThin(in ShadeMaterial sm)              { return ((sm.tex_flags.x >> 14u) & 1u) != 0u; }
bool  smIsTransmissive(in ShadeMaterial sm)      { return ((sm.tex_flags.x >> 15u) & 1u) != 0u; }
uint  smGetNormalTex(in ShadeMaterial sm)        { return (sm.tex_flags.x >> 16u) & 0x0FFFu; }
uint  smGetMrTex(in ShadeMaterial sm)            { return sm.tex_flags.y & 0x0FFFu; }
uint  smGetEmissiveTex(in ShadeMaterial sm)      { return (sm.tex_flags.y >> 16u) & 0x0FFFu; }
uint  smGetDiffTransTex(in ShadeMaterial sm)     { return sm.tex_flags.z & 0x0FFFu; }
uint  smGetSpecularTex(in ShadeMaterial sm)      { return (sm.tex_flags.z >> 12u) & 0x0FFFu; }
float smGetRhoMax(in ShadeMaterial sm)           { return float((sm.tex_flags.z >> 24u) & 0xFFu) * (1.0 / 255.0); }
uint  smGetTypeFlags(in ShadeMaterial sm)        { return sm.tex_flags.w & 0xFFFFu; }
float smGetNormalScale(in ShadeMaterial sm)      { return unpackHalf2x16(sm.tex_flags.w).y; }
float smGetAlphaCutoff(in ShadeMaterial sm) {
    uint c8 = ((sm.tex_flags.x >> 28u) & 0xFu) | (((sm.tex_flags.y >> 12u) & 0xFu) << 4u);
    return float(c8) * (1.0 / 254.0);
}

struct Material {
    vec4 albedo;
    vec4 emissive;
    float roughness;
    float metallic;
    float ior;
    float transmission;
    uint type; // 0: diffuse, 1: metallic, 2: dielectric, 3: emissive
    uint albedoTex;
    uint normalTex;
    uint mrTex;
    uint emissiveTex;
    uint occlusionTex;
    uint transmissionTex;
    float alphaCutoff;
    uint alphaMode;
    float occlusionStrength;
    float normalScale;
    uint thicknessTex;

    // Extended glTF 2.0 PBR Properties (offsets 96-144)
    vec4 attenuationColor;
    float clearcoat;
    float clearcoatRoughness;
    uint clearcoatTex;
    uint clearcoatRoughnessTex;
    uint clearcoatNormalTex;
    float thickness;
    float specularFactor;
    uint specularTex;

    // Tier 2 glTF Extensions (offsets 144-192)
    float anisotropyStrength;
    float anisotropyRotation;
    uint anisotropyTex;
    float dispersion;
    vec3 sheenColor;
    float sheenRoughness;
    float iridescence;
    float iridescenceIor;
    float iridescenceThickness;
    uint sheenTex;

    // Thin-Walled Diffuse Transmission (offsets 192-208)
    float diffuseTransmission;
    uint diffuseTransmissionTex;
    vec2 diffuseTransPad;
};

// 128-byte record: one RDNA 4 vector cache line per light (no straddling fetches)
struct Light {
    vec4 position; // xyz: pos/corner, w: type (0: area, 1: spot, 2: directional)
    vec4 emission; // rgb: color, w: area
    vec4 u;        // xyz: edge1, w: spot inner cos
    vec4 v;        // xyz: edge2, w: spot outer cos
    vec4 normal;   // xyz: normal/dir, w: padding
    vec4 sampling; // x: q (prob threshold), y: as uint aliasIdx, z: discrete selection pdf, w: flux
    vec4 pad0;    // cache-line padding (128 bytes total)
    vec4 pad1;    // cache-line padding (128 bytes total)
};

// O(1) Vose Alias Table sampling for discrete radiant flux distribution
#define SAMPLE_LIGHT_ALIAS(numLights, seed, outIdx, outPdf) \
    do { \
        if ((numLights) <= 1u) { \
            outIdx = 0u; \
            outPdf = 1.0; \
        } else { \
            float u_alias_ = randFloat(seed); \
            float f_alias_ = u_alias_ * float(numLights); \
            uint b_alias_ = min(uint(f_alias_), (numLights) - 1u); \
            float remap_alias_ = f_alias_ - float(b_alias_); \
            vec4 samp_ = lights[b_alias_].sampling; \
            if (remap_alias_ < samp_.x) { \
                outIdx = b_alias_; \
                outPdf = samp_.z; \
            } else { \
                outIdx = floatBitsToUint(samp_.y); \
                outPdf = lights[outIdx].sampling.z; \
            } \
            outPdf = max(outPdf, 1e-20); \
        } \
    } while(false)

#include "light_tree_common.glsl"


// Classify 3D ray direction into 8 octants based on sign
uint getDirectionalOctant(vec3 dir) {
    return (dir.x >= 0.0 ? 1u : 0u) | (dir.y >= 0.0 ? 2u : 0u) | (dir.z >= 0.0 ? 4u : 0u);
}

// Build orthonormal basis (b1, b2) from unit normal n (Duff et al.)
void buildOrthonormalBasis(vec3 n, out vec3 b1, out vec3 b2) {
    float sign = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (sign + n.z);
    float b = n.x * n.y * a;
    b1 = vec3(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    b2 = vec3(b, sign + n.y * n.y * a, -n.y);
}

uint packTangentAngle13(vec3 normal, vec3 tangent) {
    vec3 b1, b2;
    buildOrthonormalBasis(normal, b1, b2);
    float x = dot(tangent, b1);
    float y = dot(tangent, b2);
    float angle = atan(y, x);
    float u = (angle + 3.141592653589793) * (8192.0 / 6.283185307179586);
    return uint(clamp(u, 0.0, 8191.0));
}

vec3 unpackTangentAngle13(vec3 normal, uint code) {
    vec3 b1, b2;
    buildOrthonormalBasis(normal, b1, b2);
    float angle = (float(code) + 0.5) * (6.283185307179586 / 8192.0) - 3.141592653589793;
    return normalize(b1 * cos(angle) + b2 * sin(angle));
}

// 16-byte Hit atom: the canonical geometry hit traded across trace, shift, and shade kernels
struct Hit {
    uint instanceId;    // TLAS instance custom index
    uint primitiveId;   // Triangle index in BLAS geometry (or sphere index)
    uint baryPacked;    // packUnorm2x16(bary.xy) for triangles, or floatBitsToUint(spPos.z) for spheres
    uint flags;         // [0]: isTriangle (0: triangle, 1: sphere), [1]: frontFace, [6:2]: lobe/mat flags
};

Hit makeHit(uint instId, uint primId, vec2 bary, uint flags) {
    Hit h;
    h.instanceId = instId;
    h.primitiveId = primId;
    h.baryPacked = packUnorm2x16(bary);
    h.flags = flags;
    return h;
}

Hit invalidHit() {
    Hit h;
    h.instanceId = 0xFFFFFFFFu;
    h.primitiveId = 0xFFFFFFFFu;
    h.baryPacked = 0u;
    h.flags = 0u;
    return h;
}

bool hitIsValid(Hit h) {
    return h.instanceId != 0xFFFFFFFFu && h.primitiveId != 0xFFFFFFFFu;
}

vec2 hitGetBary(Hit h) {
    return unpackUnorm2x16(h.baryPacked);
}

// Suppress backward DS+L caustic paths when forward photon caustics already integrated LS+D.
bool shouldSuppressCausticEmitterHit(bool causticApplied, bool isSpecularPath, uint inPdfCode, uint bounce) {
    return causticApplied && !isSpecularPath && (inPdfCode == 0u) && (bounce >= 2u);
}

// 16-byte packed ray geometry (read by intersect & shade)
struct RayGeometry {
    vec4 originPackedDir; // xyz: origin, w: uintBitsToFloat(packOct32(direction)) (16 bytes)
};

// 16-byte packed geometric ray hit (written by intersect/classify, read by shade)
struct RayHit {
    uvec4 hitData;
    // x: floatBitsToUint(hitT)
    // y: instanceId (0xFFFFFFFFu on miss)
    // z: primitiveId (global index in triangles[]; 0xFFFFFFFFu on miss)
    // w: baryPacked = packUnorm2x16(bary.xy)
};

RayHit packRayHitGeom(float hitT, uint instIdx, uint triIdx, vec2 bary) {
    RayHit hit;
    hit.hitData = uvec4(floatBitsToUint(hitT), instIdx, triIdx, packUnorm2x16(bary));
    return hit;
}

RayHit packRayHitMiss(float hitT) {
    RayHit hit;
    hit.hitData = uvec4(floatBitsToUint(hitT), 0xFFFFFFFFu, 0xFFFFFFFFu, 0u);
    return hit;
}

bool rayHitIsMiss(in RayHit hit) {
    return hit.hitData.z == 0xFFFFFFFFu;
}

vec3 transformNormalByMat3(in mat3 m, in vec3 localN) {
    vec3 c0 = cross(m[1], m[2]);
    vec3 c1 = cross(m[2], m[0]);
    vec3 c2 = cross(m[0], m[1]);
    float detSign = (dot(m[0], c0) < 0.0) ? -1.0 : 1.0;
    vec3 wn = mat3(c0, c1, c2) * localN;
    float lenSq = dot(wn, wn);
    return (lenSq > 0.0) ? (wn * (detSign * inversesqrt(lenSq))) : vec3(0.0, 1.0, 0.0);
}

Hit getRayHitAtom(in RayHit hit) {
    Hit h;
    h.instanceId = hit.hitData.y;
    h.primitiveId = hit.hitData.z;
    h.baryPacked = hit.hitData.w;
    h.flags = 0u;
    return h;
}

// 16-byte packed ray state (read/written by shade, NEVER touched by intersect)
struct RayState {
    uvec4 stateData;
    // x: packHalf2x16(throughput.rg)
    // y: [15:0] half(throughput.b), [16] nrcSkip, [17] primaryTransmissive, [19:18] dispersionChannel,
    //    [31:20] BSDF pdf code of the vertex that spawned this ray (mis_common.glsl; 0 = no MIS, full weight)
    // z: seed
    // w: pixelIndex | specularFlag | causticApplied
};

// Ping-pong RayState and RayGeometry queues indexed via uniform scalar bounce parity (single descriptor set)
#ifndef WF_IN_QUEUE_IDX
#define WF_IN_QUEUE_IDX (pc.currentBounce & 1u)
#endif
#ifndef WF_OUT_QUEUE_IDX
#define WF_OUT_QUEUE_IDX ((pc.currentBounce & 1u) ^ 1u)
#endif

#undef WAVEFRONT_QUEUE_COUNTERS_BINDING
#define WAVEFRONT_QUEUE_COUNTERS_BINDING(bind_idx) \
    layout(std430, binding = 9) readonly restrict buffer InRayStateQueue { RayState d[]; } wfInStateQueues[2]; \
    layout(std430, binding = 10) writeonly restrict buffer OutRayStateQueue { RayState d[]; } wfOutStateQueues[2]; \
    layout(std430, binding = 15) readonly restrict buffer InRayGeomQueue { RayGeometry d[]; } wfInGeomQueues[2]; \
    layout(std430, binding = 16) writeonly restrict buffer OutRayGeomQueue { RayGeometry d[]; } wfOutGeomQueues[2]; \
    layout(std430, binding = bind_idx) coherent buffer QueueCounters { QueueCountersBuffer queueCounters; }

#define inStates  wfInStateQueues[WF_IN_QUEUE_IDX].d
#define outStates wfOutStateQueues[WF_OUT_QUEUE_IDX].d
#define inGeoms   wfInGeomQueues[WF_IN_QUEUE_IDX].d
#define inGeom    wfInGeomQueues[WF_IN_QUEUE_IDX].d
#define outGeoms  wfOutGeomQueues[WF_OUT_QUEUE_IDX].d

#define SPECULAR_FLAG_BIT             (1u << 31)
#define CAUSTIC_APPLIED_BIT           (1u << 30)
#define PATH_SPREAD_SHIFT             25u
#define PATH_SPREAD_MASK              (0x1Fu << PATH_SPREAD_SHIFT)
#define PIXEL_INDEX_MASK              (0x01FFFFFFu)

RayState packRayStateSpread(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied, uint dispersionChannel, uint pdfCode, bool nrcSkip, bool primaryTransmissive, uint spreadCode) {
    RayState s;
    s.stateData.x = packHalf2x16(vec2(throughput.rg));
    uint flags = (nrcSkip ? 1u : 0u) | (primaryTransmissive ? 2u : 0u) | ((dispersionChannel & 3u) << 2u);
    s.stateData.y = (packHalf2x16(vec2(throughput.b, 0.0)) & 0xFFFFu) | (flags << 16u) | ((pdfCode & 0xFFFu) << 20u);
    s.stateData.z = seed;
    s.stateData.w = (pixelIndex & PIXEL_INDEX_MASK)
                  | ((spreadCode & 0x1Fu) << PATH_SPREAD_SHIFT)
                  | (isSpecularPath ? SPECULAR_FLAG_BIT : 0u)
                  | (causticApplied ? CAUSTIC_APPLIED_BIT : 0u);
    return s;
}

RayState packRayState(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied, uint dispersionChannel, uint pdfCode, bool nrcSkip, bool primaryTransmissive) {
    return packRayStateSpread(throughput, seed, pixelIndex, isSpecularPath, causticApplied, dispersionChannel, pdfCode, nrcSkip, primaryTransmissive, 0u);
}

RayState packRayState(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied, uint dispersionChannel, uint pdfCode, bool nrcSkip) {
    return packRayState(throughput, seed, pixelIndex, isSpecularPath, causticApplied, dispersionChannel, pdfCode, nrcSkip, false);
}

RayState packRayState(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied, uint dispersionChannel, uint pdfCode) {
    return packRayState(throughput, seed, pixelIndex, isSpecularPath, causticApplied, dispersionChannel, pdfCode, isSpecularPath, false);
}

RayState packRayState(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied, uint dispersionChannel) {
    return packRayState(throughput, seed, pixelIndex, isSpecularPath, causticApplied, dispersionChannel, 0u, isSpecularPath, false);
}

RayState packRayState(f16vec3 throughput, uint seed, uint pixelIndex, bool isSpecularPath, bool causticApplied) {
    return packRayState(throughput, seed, pixelIndex, isSpecularPath, causticApplied, 0u, 0u, isSpecularPath, false);
}

uint unpackRayPdfCode(RayState s) {
    return (s.stateData.y >> 20u) & 0xFFFu;
}

bool unpackRayNrcSkip(RayState s) {
    return ((s.stateData.y >> 16u) & 1u) != 0u;
}

bool unpackRayPrimaryTransmissive(RayState s) {
    return ((s.stateData.y >> 17u) & 1u) != 0u;
}

uint unpackRaySpreadCode(RayState s) {
    return (s.stateData.w >> PATH_SPREAD_SHIFT) & 0x1Fu;
}

// Müller et al. 2021 path-spread area termination quantized into 5 bits [29:25] of stateData.w.
float wfDecodePathSpread(uint code) {
    if (code == 0u) return 0.0;
    return max(0.0, (exp2(float(code) * 0.25) - 1.0) * 0.25);
}

uint wfEncodePathSpread(float spreadRatio) {
    if (!(spreadRatio > 0.0) || isnan(spreadRatio) || isinf(spreadRatio)) return 0u;
    float enc = log2(1.0 + clamp(spreadRatio, 0.0, 500.0) * 4.0) * 4.0;
    return clamp(uint(round(enc)), 1u, 31u);
}

uint wfUpdatePathSpread(uint prevCode, float segDist, float bsdfPdf, float primaryDepth, float tanHalfFovY) {
    float safeDist = max(segDist, 0.0);
    float solidCone = max(tanHalfFovY * max(primaryDepth, 0.25), 0.05);
    float stepSpread = (bsdfPdf > 1e-5)
        ? (safeDist * inversesqrt(4.0 * 3.14159265 * bsdfPdf) / solidCone)
        : 0.0;
    return wfEncodePathSpread(wfDecodePathSpread(prevCode) + min(stepSpread, 32.0));
}

bool wfPathSpreadExceeded(uint spreadCode, uint bounce) {
    return (bounce >= 1u) && (wfDecodePathSpread(spreadCode) >= 1.5);
}

void unpackRayState(RayState s, out f16vec3 throughput, out uint seed, out uint pixelIndex, out bool isSpecularPath, out bool causticApplied, out uint dispersionChannel) {
    vec2 rg = unpackHalf2x16(s.stateData.x);
    vec2 bz = unpackHalf2x16(s.stateData.y & 0xFFFFu);
    throughput = f16vec3(rg.x, rg.y, bz.x);
    seed = s.stateData.z;
    uint rawPixel = s.stateData.w;
    pixelIndex = rawPixel & PIXEL_INDEX_MASK;
    isSpecularPath = (rawPixel & SPECULAR_FLAG_BIT) != 0u;
    causticApplied = (rawPixel & CAUSTIC_APPLIED_BIT) != 0u;
    uint flags = (s.stateData.y >> 16u) & 0xFu;
    dispersionChannel = (flags >> 2u) & 3u;
}

// Record First-Bounce Specular Virtual Motion Vector & Disparity (VMV)
// Asynchronously emits secondary hit kinematics and depth to uMlSpecularMotionImage (legacy/4-sig)
// or uMlSpecVmvImage (compact live) for ReBLUR/Upways.
// Uses exact bounce-0 signed surface curvature (handed off via uMlSpecVmvImage.x with .y == 0u)
// to compute the NRD thin-lens virtual image point x_virt = x_primary + d_virt * r_primary along
// the primary viewing ray, while retaining true reflDist for HitT bilateral filtering.
#define RECORD_SPECULAR_VMV(pixelIdx, pt, hitDist, isMiss) \
    do { \
        uint capMlVmv_ = WF_EFFECTIVE_CAPTURE_ML(pc.captureMlData); \
        if (WF_SPEC_PRIMARY_ONLY == 0u && pc.currentBounce == 1u && isSpecularPath && capMlVmv_ != 0u && pc.sppSampleIndex == 0u) { \
            ivec2 pCoord_ = ivec2(int((pixelIdx) % pc.width), int((pixelIdx) / pc.width)); \
            wfStoreIndirectSpecularHitDist(pCoord_, float(hitDist), (isMiss), capMlVmv_, pc.sppSampleIndex); \
            const bool isCompact_ = (capMlVmv_ & ML_CAPTURE_COMPACT_LIVE_BIT) != 0u; \
            bool skipVmv_ = false; \
            vec2 vSurf_ = vec2(0.0); \
            if (isCompact_) { \
                skipVmv_ = unpackRayPrimaryTransmissive(state); \
            } else { \
                vec4 smPrev_ = imageLoad(uMlSpecularMotionImage, pCoord_); \
                skipVmv_ = (smPrev_.z < 0.0); \
                vSurf_ = smPrev_.xy; \
            } \
            if (!skipVmv_) { \
                float reflDist_ = (isMiss) ? 1000.0 : clamp(float(hitDist), 0.0, 10000.0); \
                uvec2 prevVmv_ = imageLoad(uMlSpecVmvImage, pCoord_).xy; \
                float curvTerm_ = (prevVmv_.y == 0u) ? unpackHalf2x16(prevVmv_.x).x : 0.0; \
                float denom_ = 1.0 + reflDist_ * curvTerm_; \
                float dVirt_ = (curvTerm_ >= 0.0) \
                    ? (reflDist_ / denom_) \
                    : ((denom_ > 0.25) ? min(reflDist_ / denom_, 4.0 * reflDist_) : 0.0); \
                vec3 toSurf_ = origin - ubo.position.xyz; \
                float surfDist_ = length(toSurf_); \
                vec3 primDir_ = (surfDist_ > 1e-4) ? (toSurf_ / surfDist_) : normalize((pt) - ubo.position.xyz); \
                vec3 xVirt_ = origin + primDir_ * dVirt_; \
                vec3 prevXVirt_ = xVirt_; \
                uint rInstIdx_ = hit.hitData.y; \
                if (!(isMiss) && hit.hitData.z != 0xFFFFFFFFu && \
                    (instances[rInstIdx_].transform[0] != instances[rInstIdx_].invTransform[0] || \
                     instances[rInstIdx_].transform[1] != instances[rInstIdx_].invTransform[1] || \
                     instances[rInstIdx_].transform[2] != instances[rInstIdx_].invTransform[2] || \
                     instances[rInstIdx_].transform[3] != instances[rInstIdx_].invTransform[3])) { \
                    vec3 rLocalPos_ = (inverse(instances[rInstIdx_].transform) * vec4((pt), 1.0)).xyz; \
                    vec3 rPrevWorld_ = (instances[rInstIdx_].invTransform * vec4(rLocalPos_, 1.0)).xyz; \
                    vec3 rDeltaWorld_ = (pt) - rPrevWorld_; \
                    vec3 reflAxis_ = rayDir - primDir_; \
                    float axisLenSq_ = dot(reflAxis_, reflAxis_); \
                    vec3 nMirror_ = (axisLenSq_ > 1e-6) ? (reflAxis_ * inversesqrt(axisLenSq_)) : vec3(0.0, 1.0, 0.0); \
                    vec3 virtDelta_ = rDeltaWorld_ - 2.0 * dot(rDeltaWorld_, nMirror_) * nMirror_; \
                    prevXVirt_ = xVirt_ - virtDelta_ * (dVirt_ / max(reflDist_, 1e-4)); \
                } \
                vec4 cClip_ = ubo.unjitteredViewProj * vec4(xVirt_, 1.0); \
                vec4 pClip_ = ubo.prevViewProj * vec4(prevXVirt_, 1.0); \
                vec2 vS_ = vSurf_; \
                if (cClip_.w > 1e-4) { \
                    if (pClip_.w > 1e-2) { \
                        vS_ = clamp((cClip_.xy / cClip_.w - pClip_.xy / pClip_.w) * 0.5, vec2(-2.0), vec2(2.0)); \
                    } else { \
                        vS_ = vec2(2.0); \
                    } \
                } \
                float dS_ = (isMiss) ? 0.0 : (1.0 / (1.0 + reflDist_)); \
                if (isCompact_) { \
                    if (cClip_.w > 1e-4) { \
                        float storedDist_ = (isMiss) ? 1000.0 : clamp(reflDist_, 0.0, 65504.0); \
                        imageStore(uMlSpecVmvImage, pCoord_, uvec4(packHalf2x16(vS_), packHalf2x16(vec2(dS_, storedDist_)), 0u, 0u)); \
                    } \
                } else { \
                    imageStore(uMlSpecularMotionImage, pCoord_, vec4(vS_, dS_, reflDist_)); \
                } \
            } \
        } \
    } while(false)

// Records normalized first-bounce diffuse indirect hit distance into uMlDiffuseImage.a (legacy)
// or write-only uMlDiffHitDistImage (compact live r8, avoiding RMW on rgba32ui) for Upways and raw hit distance into uIndirectDiffuseImage.a for 4-signal.
#define RECORD_DIFFUSE_HIT_DIST(pixelIdx, hitDist, isMiss) \
    do { \
        uint capMlDhd_ = WF_EFFECTIVE_CAPTURE_ML(pc.captureMlData); \
        if (WF_SPEC_PRIMARY_ONLY == 0u && pc.currentBounce == 1u && !isSpecularPath && \
            ((capMlDhd_ & ML_CAPTURE_ML_DENOISER_MASK) != 0u) && \
            pc.sppSampleIndex == 0u) { \
            ivec2 dCoord_ = ivec2(int((pixelIdx) % pc.width), int((pixelIdx) / pc.width)); \
            if ((capMlDhd_ & ML_CAPTURE_COMPACT_LIVE_BIT) != 0u) { \
                float normDist_ = (isMiss) ? 1.0 : clamp(float(hitDist) / (1.0 + max(float(hitDist), 0.0)), 0.0, 1.0); \
                imageStore(uMlDiffHitDistImage, dCoord_, vec4(normDist_, 0.0, 0.0, 0.0)); \
            } else { \
                if ((capMlDhd_ & ML_CAPTURE_UPWAYS_V4_BIT) != 0u) { \
                    vec4 dPrev_ = imageLoad(uMlDiffuseImage, dCoord_); \
                    float normDist_ = (isMiss) ? 1.0 : clamp(float(hitDist) / (1.0 + max(float(hitDist), 0.0)), 0.0, 1.0); \
                    imageStore(uMlDiffuseImage, dCoord_, vec4(dPrev_.rgb, normDist_)); \
                } \
                wfStoreIndirectDiffuseHitDist(dCoord_, float(hitDist), (isMiss), capMlDhd_, pc.sppSampleIndex); \
            } \
        } \
    } while(false)

void unpackRayState(RayState s, out f16vec3 throughput, out uint seed, out uint pixelIndex, out bool isSpecularPath, out bool causticApplied) {
    uint dummyDisp;
    unpackRayState(s, throughput, seed, pixelIndex, isSpecularPath, causticApplied, dummyDisp);
}

#define MATERIAL_ARCHETYPE_STANDARD   0u
#define MATERIAL_ARCHETYPE_COMPLEX    1u
#define MATERIAL_ARCHETYPE_DIELECTRIC 2u
#define MATERIAL_ARCHETYPE_EMISSIVE   3u
#define NUM_MATERIAL_ARCHETYPES       4u

// Backward compatibility aliases
#define MATERIAL_ARCHETYPE_DIFFUSE    0u
#define MATERIAL_ARCHETYPE_CONDUCTOR  0u
#define MATERIAL_ARCHETYPE_ALPHAMASK  0u

#define MATERIAL_TYPE_MASK               0x000000FFu
#define MATERIAL_FLAG_PROCEDURAL_TERRAIN   (1u << 9)
#define MATERIAL_FLAG_TERRAIN_BAND_BREAKUP (1u << 10)
#define MATERIAL_FLAG_PROCEDURAL_WATER     (1u << 11)
#define MATERIAL_FLAG_PROCEDURAL_PUDDLE  (1u << 12)
#define MATERIAL_FLAG_PROCEDURAL_HOLO    (1u << 13)
#define MATERIAL_FLAG_HOLO_VIDEO         (1u << 14)

uint getMaterialArchetype(Material mat) {
    // 1. Pure emissive mesh lights: pure emitters without scattering BSDF
    if ((mat.type & 0xFFu) == 3u /* MATERIAL_EMISSIVE */ ||
        (length(mat.emissive.rgb) > 0.1 && mat.albedoTex == 0u && length(mat.albedo.rgb) < 0.05 && mat.metallic < 0.01 && mat.transmission < 0.01)) {
        return MATERIAL_ARCHETYPE_EMISSIVE;
    }
    // 2. Multi-layer complex PBR (Clearcoat on top of substrate, Sheen, Anisotropy, or Iridescence)
    if (mat.clearcoat > 0.001 || mat.clearcoatTex > 0u || length(mat.sheenColor) > 0.001 || mat.sheenTex > 0u ||
        mat.anisotropyStrength > 0.001 || mat.anisotropyTex > 0u || mat.iridescence > 0.001) {
        return MATERIAL_ARCHETYPE_COMPLEX;
    }
    // 3. Pure dielectric transmission / refraction / glass / dispersion / procedural water
    if (mat.transmission > 0.001 || (mat.type & 0xFFu) == 2u /* MATERIAL_DIELECTRIC */ || (mat.type & (1u << 11)) != 0u || mat.dispersion > 0.001) {
        return MATERIAL_ARCHETYPE_DIELECTRIC;
    }
    // 4. Standard PBR (Dielectric diffuse base + GGX specular dual-lobe reflection, and Metallic conductors)
    return MATERIAL_ARCHETYPE_STANDARD;
}

// Dynamic reactivity mask for temporal denoisers (Upways):
// Non-zero ONLY for unrepresented / non-rigid temporal invalidators
// (active video billboards, animated procedural holograms/water).
// Static rigid PBR materials return 0.0 so temporal history is preserved.
float computeDynamicReactiveMask(in Material mat, uint uboFlags) {
    bool dynamicVideoActive = (uboFlags & (1u << 12)) != 0u;
    bool sceneAnimActive = (uboFlags & (1u << 13)) != 0u;
    if (dynamicVideoActive && (((mat.type & MATERIAL_FLAG_HOLO_VIDEO) != 0u) || (mat.emissiveTex == 1u))) {
        return 1.0;
    }
    if (sceneAnimActive && ((mat.type & MATERIAL_FLAG_PROCEDURAL_HOLO) != 0u)) {
        return 0.75;
    }
    bool isWater = ((mat.type & MATERIAL_FLAG_PROCEDURAL_WATER) != 0u) || (mat.normalTex == 0xFFFFFF03u);
    if (sceneAnimActive && isWater) {
        return 0.6;
    }
    return 0.0;
}

// 32-byte clean aligned packed shadow ray
struct PackedShadowRay {
    vec4 originDist;   // xyz: origin, w: lightDist (16 bytes)
    uvec4 dirPixelRad; // x: packOct32(direction), y: pixelIndex, z: packHalf2x16(radiance.rg), w: packHalf2x16(vec2(radiance.b, 0.0)) (16 bytes)
};

// Legacy 96-byte ray payload preserved for compatibility
struct RayPayload {
    vec4 origin;     // xyz: origin, w: uintBitsToFloat(flags: active=1)
    vec4 direction;  // xyz: direction, w: uintBitsToFloat(bounce)
    vec4 throughput; // rgb: throughput, w: uintBitsToFloat(seed)
    vec4 radiance;   // rgb: accumulated radiance, w: uintBitsToFloat(pixelIndex)
    vec4 hitNormal;  // xyz: shading normal, w: uintBitsToFloat(materialId)
    vec4 hitExtra;   // xy: uv, z: hit t, w: uintBitsToFloat(frontFace | hitType)
};

struct DispatchCommand {
    uint x;
    uint y;
    uint z;
    uint pad;
};

struct DGCCommand {
    uint pipelineIndex; // Token 0: EXECUTION_SET_EXT
    uint x;             // Token 1: DISPATCH_EXT (strictly last!)
    uint y;
    uint z;
};

struct BounceDispatch {
    DispatchCommand shadeDispatch;     // Offset 0
    DispatchCommand shadowDispatch;    // Offset 16
    DispatchCommand intersectDispatch; // Offset 32
};

struct BounceDGC {
    DGCCommand shadeCmd;     // Offset 0
    DGCCommand shadowCmd;    // Offset 16
    DGCCommand intersectCmd; // Offset 32
};

struct BounceMaterialDispatch {
    DispatchCommand shadeDiffuse;      // Offset 0
    DispatchCommand shadeDielectric;   // Offset 16
    DispatchCommand shadeConductor;    // Offset 32
    DispatchCommand shadeComplex;      // Offset 48
    DispatchCommand shadeEmissive;     // Offset 64
    DispatchCommand shadeAlphamask;    // Offset 80
    DispatchCommand shadowDispatch;    // Offset 96
    DispatchCommand intersectDispatch; // Offset 112
};

struct BounceMaterialDGC {
    DGCCommand shadeDiffuse;      // Offset 0
    DGCCommand shadeDielectric;   // Offset 16
    DGCCommand shadeConductor;    // Offset 32
    DGCCommand shadeComplex;      // Offset 48
    DGCCommand shadeEmissive;     // Offset 64
    DGCCommand shadeAlphamask;    // Offset 80
    DGCCommand shadowCmd;         // Offset 96
    DGCCommand intersectCmd;      // Offset 112
};

struct VkDispatchIndirectCommand {
    uint x;
    uint y;
    uint z;
};

// PCG Random Number Generator
uint pcg_hash(inout uint seed) {
    seed = seed * 747796405u + 2891336453u;
    uint word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (word >> 22u) ^ word;
}

float randFloat(inout uint seed) {
    return float(pcg_hash(seed)) / 4294967296.0;
}

vec2 randVec2(inout uint seed) {
    return vec2(randFloat(seed), randFloat(seed));
}

vec3 randVec3(inout uint seed) {
    return vec3(randFloat(seed), randFloat(seed), randFloat(seed));
}

// Clean floating-point radiance accumulation.
vec3 addFp16Stochastic(vec3 accum, vec3 val, inout uint seed) {
    if (isnan(val.r) || isnan(val.g) || isnan(val.b) || isinf(val.r) || isinf(val.g) || isinf(val.b)) return accum;
    return accum + max(val, vec3(0.0));
}

vec2 directionToEquirectangular(vec3 dir) {
    float phi = atan(dir.z, dir.x);
    float theta = acos(clamp(dir.y, -1.0, 1.0));
    return vec2((phi + PI) / TWO_PI, theta / PI);
}

// 2D Morton Z-curve mapping with 2D Macro-Tile Workgroup Swizzling
ivec2 getPixelCoordsMorton8x4(uint linearIdx, uint width, uint height) {
    uint tilesX = (width + 7u) / 8u;
    uint tilesY = (height + 3u) / 4u;
    uint tileIdx = linearIdx / 32u;
    uint inTile = linearIdx % 32u;

    // Macro-Tile Swizzle: Cluster workgroups into 8x8 2D macro-tiles (64x32 pixels)
    // to maximize L0/L1/L2 cache locality during BVH traversal without host barriers
    uint TW = 8u;
    uint TH = 8u;
    uint chunkSize = 64u;
    uint stripSize = TW * tilesY;
    uint stripIdx = (stripSize > 0u) ? (tileIdx / stripSize) : 0u;
    uint inStrip = (stripSize > 0u) ? (tileIdx % stripSize) : 0u;
    uint fullStripsX = tilesX / TW;
    uint fullChunksH = tilesY / TH;
    uint remainderStart = fullChunksH * chunkSize;

    uint tileX;
    uint tileY;
    if (stripIdx >= fullStripsX) {
        uint remTW = tilesX - fullStripsX * TW;
        tileX = fullStripsX * TW + ((remTW > 0u) ? (inStrip % remTW) : 0u);
        tileY = (remTW > 0u) ? (inStrip / remTW) : 0u;
    } else if (inStrip < remainderStart) {
        uint chunkIdx = inStrip / chunkSize;
        uint inChunk = inStrip % chunkSize;
        uint localX = ((inChunk >> 0u) & 1u) | (((inChunk >> 2u) & 1u) << 1u) | (((inChunk >> 4u) & 1u) << 2u);
        uint localY = ((inChunk >> 1u) & 1u) | (((inChunk >> 3u) & 1u) << 1u) | (((inChunk >> 5u) & 1u) << 2u);
        tileX = stripIdx * TW + localX;
        tileY = chunkIdx * TH + localY;
    } else {
        uint rem = inStrip - remainderStart;
        tileX = stripIdx * TW + (rem % TW);
        tileY = fullChunksH * TH + (rem / TW);
    }

    if (tileX >= tilesX || tileY >= tilesY) {
        tileX = (tilesX > 0u) ? (tileIdx % tilesX) : 0u;
        tileY = (tilesX > 0u) ? (tileIdx / tilesX) : 0u;
    }

    // Intra-wave 2D Morton Z-curve mapping (8x4 pixels per 32-lane wave)
    uint mx = ((inTile >> 0u) & 1u) | (((inTile >> 2u) & 1u) << 1u) | (((inTile >> 4u) & 1u) << 2u);
    uint my = ((inTile >> 1u) & 1u) | (((inTile >> 3u) & 1u) << 1u);

    return ivec2(int(tileX * 8u + mx), int(tileY * 4u + my));
}

// 3D Morton encoding (10 bits per axis, 30-bit total code)
uint part1By2(uint x) {
    x &= 0x000003ffu;
    x = (x ^ (x << 16u)) & 0xff0000ffu;
    x = (x ^ (x <<  8u)) & 0x0300f00fu;
    x = (x ^ (x <<  4u)) & 0x030c30c3u;
    x = (x ^ (x <<  2u)) & 0x09249249u;
    return x;
}

uint morton3D_10bit(uvec3 v) {
    return (part1By2(v.z) << 2u) | (part1By2(v.y) << 1u) | part1By2(v.x);
}

// 2D Morton encoding for 8-bit coordinates (16-bit total code)
uint morton2D_8bit(uvec2 v) {
    uint x = v.x & 0x000000FFu;
    x = (x | (x << 4u)) & 0x0F0Fu;
    x = (x | (x << 2u)) & 0x3333u;
    x = (x | (x << 1u)) & 0x5555u;

    uint y = v.y & 0x000000FFu;
    y = (y | (y << 4u)) & 0x0F0Fu;
    y = (y | (y << 2u)) & 0x3333u;
    y = (y | (y << 1u)) & 0x5555u;

    return x | (y << 1u);
}

// =============================================================================
// Stateless Bounce-Adaptive Owen-Scrambled Sobol (Burley 2020 / Psychopath 2021)
// Uses 2D Morton pixel indexing for screen-space blue-noise stratification on
// Bounce 0 without lookup tables, falling back to PCG hash on secondary bounces.
// =============================================================================
uint owenHash(uint x, uint seed) {
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return x;
}

float sampleSobolOwen1DCoord(uvec2 px, uint frameIndex, uint dimSalt) {
    uint sobolIdx = (morton2D_8bit(px) << 8u) | (frameIndex & 0xFFu);
    uint tileSeed = ((px.x >> 8u) * 0x9E3779B9u) ^ ((px.y >> 8u) * 0x85EBCA6Bu) ^
                    ((frameIndex >> 8u) * 0xC2B2AE35u) ^ (dimSalt * 0x27D4EB2Fu);
    uint shuffledIdx = bitfieldReverse(owenHash(bitfieldReverse(sobolIdx), tileSeed ^ 0xA511E9B3u));
    uint x = bitfieldReverse(owenHash(shuffledIdx, tileSeed ^ 0x63D83595u));
    return float(x >> 8u) * (1.0 / 16777216.0);
}

vec2 sampleSobolOwen2DCoord(uvec2 px, uint frameIndex, uint dimSalt) {
    uint sobolIdx = (morton2D_8bit(px) << 8u) | (frameIndex & 0xFFu);
    uint tileSeed = ((px.x >> 8u) * 0x9E3779B9u) ^ ((px.y >> 8u) * 0x85EBCA6Bu) ^
                    ((frameIndex >> 8u) * 0xC2B2AE35u) ^ (dimSalt * 0x27D4EB2Fu);
    uint shuffledIdx = bitfieldReverse(owenHash(bitfieldReverse(sobolIdx), tileSeed ^ 0xA511E9B3u));
    uint x = bitfieldReverse(owenHash(shuffledIdx, tileSeed ^ 0x63D83595u));

    // Fast 5-step butterfly for Sobol dimension 1 (Sierpinski (0,2)-net generator matrix)
    uint v = shuffledIdx;
    v ^= (v & 0xAAAAAAAAu) >> 1u;
    v ^= (v & 0xCCCCCCCCu) >> 2u;
    v ^= (v & 0xF0F0F0F0u) >> 4u;
    v ^= (v & 0xFF00FF00u) >> 8u;
    v ^= (v & 0xFFFF0000u) >> 16u;
    uint y = bitfieldReverse(owenHash(v, tileSeed ^ 0xB5297A4Du));
    return vec2(float(x >> 8u) * (1.0 / 16777216.0), float(y >> 8u) * (1.0 / 16777216.0));
}

float sampleSobolOwen1D(uint pixelIndex, uint width, uint frameIndex, uint dimSalt) {
    return sampleSobolOwen1DCoord(uvec2(pixelIndex % width, pixelIndex / width), frameIndex, dimSalt);
}

vec2 sampleSobolOwen2D(uint pixelIndex, uint width, uint frameIndex, uint dimSalt) {
    return sampleSobolOwen2DCoord(uvec2(pixelIndex % width, pixelIndex / width), frameIndex, dimSalt);
}

// Cosine-weighted hemisphere sampling from an explicit 2D sample r in [0,1)^2
vec3 sampleCosineHemisphereVec2(vec3 normal, vec2 r) {
    float phi = TWO_PI * r.x;
    float cosTheta = sqrt(r.y);
    float sinTheta = sqrt(max(0.0, 1.0 - r.y));

    vec3 tangent, bitangent;
    buildOrthonormalBasis(normal, tangent, bitangent);

    return tangent * (cos(phi) * sinTheta) +
           bitangent * (sin(phi) * sinTheta) +
           normal * cosTheta;
}

// Cosine-weighted hemisphere sampling
vec3 sampleCosineHemisphere(vec3 normal, inout uint seed) {
    return sampleCosineHemisphereVec2(normal, randVec2(seed));
}

// Direct Coherent Cosine-Weighted Hemisphere Sampling (Xiang et al. 2023)
// Interleaved Subgroup Grouping: Partitions 32-lane wave into 8 disjoint groups of 4 lanes (or 4 of 8)
// 2D Spatial Stride Leader Lane Computation for On-Chip Subgroup Shuffle
// Uses a 2D spatial stride (min pixel dist >= 2.23) to eliminate spatial correlation in 3x3 filter windows
// while preserving SIMD execution coherence during BVH traversal.
uint getCoherentLeaderLane(uint clusterSize, uint frameIndex) {
    uint k = (clusterSize == 8u) ? 8u : 4u;
    uint lane = gl_SubgroupInvocationID;
    uint lane32 = lane & 31u;
    uint waveBase = lane & ~31u;
    uint row = lane32 >> 3u;
    uint col = lane32 & 7u;

    uvec4 activeLanes = subgroupBallot(true);

    uint leaderLane = lane;
    if (k == 4u) {
        // 8 groups of 4 lanes. Spatial stride: (col + row * 5) % 8
        uint g = (col + row * 5u) & 7u;
        uint rot = frameIndex & 3u;
        const uint colShifts[4] = uint[4](0u, 3u, 6u, 1u);
        uint preferred = waveBase + ((g + colShifts[rot]) & 7u) + (rot << 3u);

        bool prefActive = ((activeLanes[preferred >> 5u] >> (preferred & 31u)) & 1u) != 0u;
        if (prefActive) {
            leaderLane = preferred;
        } else {
            leaderLane = preferred;
            for (uint i = 1u; i < 4u; ++i) {
                uint tryRot = (rot + i) & 3u;
                uint cand = waveBase + ((g + colShifts[tryRot]) & 7u) + (tryRot << 3u);
                if (((activeLanes[cand >> 5u] >> (cand & 31u)) & 1u) != 0u) {
                    leaderLane = cand;
                    break;
                }
            }
        }
    } else {
        // 4 groups of 8 lanes. Spatial stride: (col + row * 3) % 4
        uint g = (col + row * 3u) & 3u;
        uint rot = frameIndex & 7u;
        uint rotRow = rot >> 1u;
        uint rotColBase = (g + (rotRow * 1u)) & 3u;
        uint rotCol = rotColBase + ((rot & 1u) << 2u);
        uint preferred = waveBase + (rotRow << 3u) + rotCol;

        bool prefActive = ((activeLanes[preferred >> 5u] >> (preferred & 31u)) & 1u) != 0u;
        if (prefActive) {
            leaderLane = preferred;
        } else {
            leaderLane = preferred;
            for (uint i = 1u; i < 8u; ++i) {
                uint tryRot = (rot + i) & 7u;
                uint tryRow = tryRot >> 1u;
                uint tryCol = ((g + (tryRow * 1u)) & 3u) + ((tryRot & 1u) << 2u);
                uint cand = waveBase + (tryRow << 3u) + tryCol;
                if (((activeLanes[cand >> 5u] >> (cand & 31u)) & 1u) != 0u) {
                    leaderLane = cand;
                    break;
                }
            }
        }
    }
    return leaderLane;
}

// Coherent Cosine Hemisphere Sampling via On-Chip Subgroup Shuffle (Xiang et al. 2023)
// Uses Duff et al. continuous orthonormal basis to eliminate tangent frame boundary flips.
vec3 sampleCosineHemisphereCoherent(vec3 normal, inout uint seed, uint clusterSize, uint frameIndex) {
    uint leaderLane = getCoherentLeaderLane(clusterSize, frameIndex);

    // Advance PRNG for every lane (guarantees cross-bounce randomness)
    vec2 rLocal = randVec2(seed);

    // Broadcast leader's tangent-space sample across the coherent cluster
    vec2 rLeader;
    rLeader.x = subgroupShuffle(rLocal.x, leaderLane);
    rLeader.y = subgroupShuffle(rLocal.y, leaderLane);
    vec2 r = rLeader;

    // Continuous orthonormal basis projection (Duff et al.)
    float phi = TWO_PI * r.x;
    float cosTheta = sqrt(r.y);
    float sinTheta = sqrt(max(0.0, 1.0 - r.y));

    vec3 b1, b2;
    buildOrthonormalBasis(normal, b1, b2);

    return normalize(b1 * (cos(phi) * sinTheta) +
                     b2 * (sin(phi) * sinTheta) +
                     normal * cosTheta);
}

// Coherent PRNG Float Sample via Subgroup Shuffle (for coherent Fresnel reflection/refraction coin-flips)
float randFloatCoherent(inout uint seed, uint clusterSize, uint frameIndex) {
    uint leaderLane = getCoherentLeaderLane(clusterSize, frameIndex);
    float rLocal = randFloat(seed);
    return subgroupShuffle(rLocal, leaderLane);
}

// Schlick's approximation for Fresnel reflectance
float fresnelSchlick(float cosTheta, float refIdx) {
    float r0 = (1.0 - refIdx) / (1.0 + refIdx);
    r0 = r0 * r0;
    float omc = clamp(1.0 - cosTheta, 0.0, 1.0);
    float omc2 = omc * omc;
    return r0 + (1.0 - r0) * (omc2 * omc2 * omc);
}

// Physically correct dielectric Fresnel supporting internal and external boundaries
float fresnelDielectric(float cosThetaI, float eta) {
    float sinThetaI2 = max(0.0, 1.0 - cosThetaI * cosThetaI);
    float sinThetaT2 = (eta * eta) * sinThetaI2;
    if (sinThetaT2 >= 1.0) {
        return 1.0; // Total Internal Reflection (TIR)
    }
    float cosT = sqrt(max(0.0, 1.0 - sinThetaT2));
    float r0 = (1.0 - eta) / (1.0 + eta);
    r0 = r0 * r0;
    float cosEval = (eta > 1.0) ? cosT : cosThetaI;
    float x = clamp(1.0 - cosEval, 0.0, 1.0);
    return r0 + (1.0 - r0) * (x * x * x * x * x);
}

// Fresnel-Schlick approximation with vector F0 (Cook-Torrance PBR)
vec3 fresnelSchlickVec(float cosTheta, vec3 F0) {
    float omc = clamp(1.0 - cosTheta, 0.0, 1.0);
    float omc2 = omc * omc;
    return F0 + (vec3(1.0) - F0) * (omc2 * omc2 * omc);
}

f16vec3 fresnelSchlickVec(float16_t cosTheta, f16vec3 F0) {
    float16_t omc = clamp(float16_t(1.0) - cosTheta, float16_t(0.0), float16_t(1.0));
    float16_t omc2 = omc * omc;
    float16_t omc5 = omc2 * omc2 * omc;
    return F0 + (f16vec3(1.0) - F0) * omc5;
}

// GGX / Trowbridge-Reitz Normal Distribution Function D
float distributionGGX(float NdotH, float alpha) {
    float a2 = max(alpha * alpha, 1e-6);
    float d = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    return a2 / (PI * d * d);
}

// Smith Joint Correlated Visibility Function V = G / (4 * NdotL * NdotV)
float visibilitySmithGGXCorrelated(float NdotL, float NdotV, float alpha) {
    float a2 = max(alpha * alpha, 1e-6);
    float gv = NdotL * sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float gl = NdotV * sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-6);
}

// Importance sample GGX microfacet distribution for half-vector H in world space
vec3 sampleGGXVec2(vec3 N, float alpha, vec2 xi) {
    float a2 = max(alpha * alpha, 1e-6);
    float phi = TWO_PI * xi.x;
    float cosTheta = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-7), 0.0, 1.0));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));

    vec3 H_local = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);

    vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 tangent = normalize(cross(up, N));
    vec3 bitangent = cross(N, tangent);

    return normalize(tangent * H_local.x + bitangent * H_local.y + N * H_local.z);
}

vec3 sampleGGX(vec3 N, float alpha, inout uint seed) {
    return sampleGGXVec2(N, alpha, randVec2(seed));
}

// Visible Normal Distribution Function (VNDF) Sampling (Dupuy & Heitz 2023)
vec3 sampleVNDF_GGX_Vec2(vec3 V_local, float alpha_x, float alpha_y, vec2 u) {
    vec3 Vh = normalize(vec3(alpha_x * V_local.x, alpha_y * V_local.y, V_local.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = lensq > 1e-7 ? vec3(-Vh.y, Vh.x, 0.0) / sqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);
    float r = sqrt(u.x);
    float phi = TWO_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(vec3(alpha_x * Nh.x, alpha_y * Nh.y, max(0.0, Nh.z)));
}

vec3 sampleVNDF_GGX(vec3 V_local, float alpha_x, float alpha_y, inout uint seed) {
    return sampleVNDF_GGX_Vec2(V_local, alpha_x, alpha_y, randVec2(seed));
}

// Height-correlated Smith G2 / G1 ratio for exact VNDF Monte Carlo estimator weighting
float ratioSmithG2OverG1(float NdotV, float NdotL, float alpha) {
    float a2 = max(alpha * alpha, 1e-6);
    float sqV = sqrt(NdotV * NdotV * (1.0 - a2) + a2);
    float sqL = sqrt(NdotL * NdotL * (1.0 - a2) + a2);
    float G1_V_denom = NdotV + sqV;
    float num = NdotL * G1_V_denom;
    float den = NdotL * sqV + NdotV * sqL;
    return clamp(num / max(den, 1e-6), 0.0, 1.0);
}

// Anisotropic GGX Normal Distribution Function D
float distributionAnisotropicGGX(float TdotH, float BdotH, float NdotH, float ax, float ay) {
    float d = (TdotH * TdotH) / max(ax * ax, 1e-6) + (BdotH * BdotH) / max(ay * ay, 1e-6) + NdotH * NdotH;
    return 1.0 / max(PI * ax * ay * d * d, 1e-6);
}

// Sample Anisotropic GGX microfacet normal
vec3 sampleAnisotropicGGX(vec3 N, vec3 T, vec3 B, float ax, float ay, inout uint seed) {
    vec2 xi = randVec2(seed);
    float phi = atan(ay * sin(TWO_PI * xi.x), ax * cos(TWO_PI * xi.x));
    if (phi < 0.0) phi += TWO_PI;
    float cosTheta = sqrt(clamp((1.0 - xi.y) / max(xi.y * (ax * cos(phi) * ax * cos(phi) + ay * sin(phi) * ay * sin(phi) - 1.0) + 1.0, 1e-7), 0.0, 1.0));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    vec3 H_local = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    return normalize(T * H_local.x + B * H_local.y + N * H_local.z);
}

// Coherent GGX Microfacet Sampling via Subgroup Shuffle (Xiang et al. 2023)
vec3 sampleGGXCoherent(vec3 N, float alpha, inout uint seed, uint clusterSize, uint frameIndex) {
    uint leaderLane = getCoherentLeaderLane(clusterSize, frameIndex);
    vec2 rLocal = randVec2(seed);

    vec2 rLeader;
    rLeader.x = subgroupShuffle(rLocal.x, leaderLane);
    rLeader.y = subgroupShuffle(rLocal.y, leaderLane);
    vec2 xi = rLeader;

    float a2 = max(alpha * alpha, 1e-6);
    float phi = TWO_PI * xi.x;
    float cosTheta = sqrt(clamp((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-7), 0.0, 1.0));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));

    vec3 H_local = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);

    vec3 b1, b2;
    buildOrthonormalBasis(N, b1, b2);

    return normalize(b1 * H_local.x + b2 * H_local.y + N * H_local.z);
}

// Coherent Anisotropic GGX Microfacet Sampling via Subgroup Shuffle
vec3 sampleAnisotropicGGXCoherent(vec3 N, vec3 T, vec3 B, float ax, float ay, inout uint seed, uint clusterSize, uint frameIndex) {
    uint leaderLane = getCoherentLeaderLane(clusterSize, frameIndex);
    vec2 rLocal = randVec2(seed);

    vec2 rLeader;
    rLeader.x = subgroupShuffle(rLocal.x, leaderLane);
    rLeader.y = subgroupShuffle(rLocal.y, leaderLane);
    vec2 xi = rLeader;

    float phi = atan(ay * sin(TWO_PI * xi.x), ax * cos(TWO_PI * xi.x));
    if (phi < 0.0) phi += TWO_PI;
    float cosTheta = sqrt(clamp((1.0 - xi.y) / max(xi.y * (ax * cos(phi) * ax * cos(phi) + ay * sin(phi) * ay * sin(phi) - 1.0) + 1.0, 1e-7), 0.0, 1.0));
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    vec3 H_local = vec3(cos(phi) * sinTheta, sin(phi) * sinTheta, cosTheta);
    return normalize(T * H_local.x + B * H_local.y + N * H_local.z);
}

// Charlie Micro-Fiber Sheen Distribution (glTF KHR_materials_sheen)
float evalSheenCharlie(float NdotH, float sheenRoughness) {
    float invR = 1.0 / max(sheenRoughness, 0.01);
    float cos2 = NdotH * NdotH;
    float sin2 = max(1.0 - cos2, 1e-6);
    return (2.0 + invR) * pow(sin2, invR * 0.5) / TWO_PI;
}

// Airy Thin-Film Iridescence Phase Interference (glTF KHR_materials_iridescence)
vec3 evalThinFilmIridescence(float cosTheta, float iridIor, float thicknessNm) {
    float sinTheta2 = 1.0 - cosTheta * cosTheta;
    float cosThetaT2 = 1.0 - sinTheta2 / max(iridIor * iridIor, 1e-4);
    float cosThetaT = sqrt(max(0.0, cosThetaT2));
    float opd = 2.0 * iridIor * thicknessNm * cosThetaT; // Optical Path Difference in nm
    // Constructive/destructive interference for RGB center wavelengths (650nm, 530nm, 460nm)
    vec3 phase = (TWO_PI * opd) / vec3(650.0, 530.0, 460.0);
    return clamp(0.5 + 0.5 * cos(phase), 0.0, 1.0);
}

// Evaluate combined BSDF PDF for Multiple Importance Sampling (MIS)
float evalBSDFPdf(vec3 V, vec3 L, vec3 N, vec3 Nc, float alphaRoughness, float clearcoatAlpha, float clearcoatProb, float baseSpecProb, float clearcoat) {
    float NdotL = dot(N, L);
    if (NdotL <= 0.0) return 0.0;

    vec3 H = normalize(V + L);
    float NdotH = clamp(dot(N, H), 0.0, 1.0);
    float VdotH = clamp(dot(V, H), 0.0, 1.0);

    float diffPdf = NdotL * INV_PI;

    float D = distributionGGX(NdotH, alphaRoughness);
    float specPdf = (D * NdotH) / max(4.0 * VdotH, 1e-4);

    float clearcoatPdf = 0.0;
    if (clearcoat > 0.001) {
        float NcDotL = dot(Nc, L);
        if (NcDotL > 0.0) {
            float NcDotH = clamp(dot(Nc, H), 0.0, 1.0);
            float VDotHc = clamp(dot(V, H), 0.0, 1.0);
            float Dc = distributionGGX(NcDotH, clearcoatAlpha);
            clearcoatPdf = (Dc * NcDotH) / max(4.0 * VDotHc, 1e-4);
        }
    }

    float diffProb = max(1.0 - clearcoatProb - baseSpecProb, 0.0);
    return diffProb * diffPdf + baseSpecProb * specPdf + clearcoatProb * clearcoatPdf;
}





// RTXPT-inspired PDF-adaptive firefly clamp: modulates indirectClamp using the
// previous bounce's 12-bit packed BSDF PDF code (0 = camera/delta/unclamped specular).
float computeAdaptiveFireflyClamp(float baseClamp, uint pdfCode) {
    if (baseClamp <= 0.0 || pdfCode == 0u) return baseClamp;
    float log2Pdf = float(pdfCode) * (1.0 / 64.0) - 20.0;
    // Scale clamp smoothly around log2(pdf) = -1.0 (pdf ~ 0.5 sr^-1):
    // low-PDF diffuse/glossy tail events tighten down to 0.5x baseClamp to suppress
    // caustics/fireflies; high-PDF glossy reflections relax up to 2.0x baseClamp.
    float factor = clamp(1.0 + 0.20 * (log2Pdf + 1.0), 0.5, 2.0);
    return baseClamp * factor;
}

// Chromaticity-preserving luminance clamping for indirect / secondary bounces
vec3 clampIndirectRadiance(vec3 rad, float maxLum) {
    if (maxLum <= 0.0) return rad;
    float lum = dot(rad, vec3(0.2126, 0.7152, 0.0722));
    if (lum > maxLum) {
        return rad * (maxLum / lum);
    }
    return rad;
}

#ifdef GL_EXT_shader_explicit_arithmetic_types_float16
f16vec3 clampIndirectRadiance(f16vec3 rad, float maxLum) {
    if (maxLum <= 0.0) return rad;
    float lum = float(dot(rad, f16vec3(0.2126, 0.7152, 0.0722)));
    if (lum > maxLum) {
        return rad * float16_t(maxLum / lum);
    }
    return rad;
}
#endif

// Progressive depth-aware Russian Roulette for unbiased path termination (deferred to bounce >= 2)
bool applyRussianRoulette(inout vec3 throughput, float pathLum, uint bounce, inout uint seed) {
    float maxThresh = max(pathLum, max(throughput.x, max(throughput.y, throughput.z)));
    if (!(maxThresh > 0.0)) { // only zero-throughput paths die uncompensated
        return true;
    }
    if (bounce >= 2u) {
        float minP = (bounce == 2u) ? 0.25 : 0.10;
        float depthDecay = (bounce >= 3u) ? pow(0.85, float(bounce - 2u)) : 1.0;
        float p = clamp(maxThresh * depthDecay, minP, 0.95);
        if (randFloat(seed) > p) {
            return true;
        }
        throughput /= p;
    }
    return false;
}

#ifdef GL_EXT_shader_explicit_arithmetic_types_float16
bool applyRussianRoulette16(inout f16vec3 throughput, float pathLum, uint bounce, inout uint seed) {
    float maxThresh = max(pathLum, float(max(throughput.x, max(throughput.y, throughput.z))));
    if (!(maxThresh > 0.0)) { // only zero-throughput paths die uncompensated
        return true;
    }
    if (bounce >= 2u) {
        float minP = (bounce == 2u) ? 0.25 : 0.10;
        float depthDecay = (bounce >= 3u) ? pow(0.85, float(bounce - 2u)) : 1.0;
        float p = clamp(maxThresh * depthDecay, minP, 0.95);
        if (randFloat(seed) > p) {
            return true;
        }
        throughput /= float16_t(p);
    }
    return false;
}
#endif // GL_EXT_shader_explicit_arithmetic_types_float16

// Shared atomic workgroup retirement for material shade microkernels:
// prepares Shadow dispatch (slot +6), Wavefront Intersect (slot +7 / octants +8..15),
// and zeroes next-bounce slots when stopping (no remaining rays or early bounce cutoff).
#define WF_RETIRE_SHADE_WORKGROUP() \
    do { \
        memoryBarrierBuffer(); \
        if (gl_LocalInvocationIndex == 0u) { \
            uint retired_ = atomicAdd(queueCounters.retiredWorkgroups, 1u); \
            if (retired_ == queueCounters.totalShadeWorkgroups - 1u) { \
                uint shadowCount_ = queueCounters.shadowRayCount; \
                uint shadowGroups_ = (shadowCount_ + 31u) / 32u; \
                uint b_ = pc.currentBounce; \
                \
                indirect.commands[b_ * 16u + 6u].x = shadowGroups_; \
                indirect.commands[b_ * 16u + 6u].y = 1u; \
                indirect.commands[b_ * 16u + 6u].z = 1u; \
                indirect.commands[b_ * 16u + 6u].pad = shadowCount_; \
                \
                dgcStream.commands[b_ * 16u + 6u].pipelineIndex = 3u; \
                dgcStream.commands[b_ * 16u + 6u].x = shadowGroups_; \
                dgcStream.commands[b_ * 16u + 6u].y = 1u; \
                dgcStream.commands[b_ * 16u + 6u].z = 1u; \
                \
                uint nextCount_ = queueCounters.nextActiveCount; \
                bool skipNextBounce_ = (b_ > 0u && pc.enableNrc == 0u && pc.minRayThreshold > 0u && nextCount_ <= pc.minRayThreshold); \
                bool canContinue_ = (b_ + 1u < pc.maxBounces) && !skipNextBounce_ && (nextCount_ > 0u); \
                uint intersectGroups_ = canContinue_ ? ((nextCount_ + 31u) / 32u) : 0u; \
                \
                indirect.commands[b_ * 16u + 7u].x = intersectGroups_; \
                indirect.commands[b_ * 16u + 7u].y = 1u; \
                indirect.commands[b_ * 16u + 7u].z = 1u; \
                indirect.commands[b_ * 16u + 7u].pad = canContinue_ ? nextCount_ : 0u; \
                \
                dgcStream.commands[b_ * 16u + 7u].pipelineIndex = 1u; \
                dgcStream.commands[b_ * 16u + 7u].x = intersectGroups_; \
                dgcStream.commands[b_ * 16u + 7u].y = 1u; \
                dgcStream.commands[b_ * 16u + 7u].z = 1u; \
                \
                uint totalIntersectWgs_ = 0u; \
                uint totalOctantRays_ = 0u; \
                if (pc.secondarySortMode == 1u) { \
                    for (uint k_ = 0u; k_ < 8u; ++k_) { \
                        uint octCnt_ = queueCounters.octantCounts[k_]; \
                        queueCounters.currentOctantCounts[k_] = canContinue_ ? octCnt_ : 0u; \
                        uint octGroups_ = canContinue_ ? ((octCnt_ + 31u) / 32u) : 0u; \
                        totalIntersectWgs_ += octGroups_; \
                        totalOctantRays_ += octCnt_; \
                        \
                        indirect.commands[b_ * 16u + 8u + k_].x = octGroups_; \
                        indirect.commands[b_ * 16u + 8u + k_].y = 1u; \
                        indirect.commands[b_ * 16u + 8u + k_].z = 1u; \
                        indirect.commands[b_ * 16u + 8u + k_].pad = canContinue_ ? octCnt_ : 0u; \
                        \
                        dgcStream.commands[b_ * 16u + 8u + k_].pipelineIndex = 1u; \
                        dgcStream.commands[b_ * 16u + 8u + k_].x = octGroups_; \
                        dgcStream.commands[b_ * 16u + 8u + k_].y = 1u; \
                        dgcStream.commands[b_ * 16u + 8u + k_].z = 1u; \
                        \
                        queueCounters.octantCounts[k_] = 0u; \
                    } \
                } else { \
                    totalIntersectWgs_ = intersectGroups_; \
                    totalOctantRays_ = nextCount_; \
                } \
                queueCounters.totalIntersectWorkgroups = totalIntersectWgs_; \
                queueCounters.secondaryRayCount = canContinue_ ? totalOctantRays_ : 0u; \
                \
                if (pc.secondarySortMode == 2u) { \
                    indirect.commands[b_ * 16u + 8u].x = intersectGroups_; \
                    indirect.commands[b_ * 16u + 8u].y = 1u; \
                    indirect.commands[b_ * 16u + 8u].z = 1u; \
                    indirect.commands[b_ * 16u + 8u].pad = canContinue_ ? nextCount_ : 0u; \
                } \
                \
                if (!canContinue_ && b_ + 1u < pc.maxBounces) { \
                    uint nextB_ = b_ + 1u; \
                    for (uint c_ = 0u; c_ < 16u; ++c_) { \
                        indirect.commands[nextB_ * 16u + c_].x = 0u; \
                        indirect.commands[nextB_ * 16u + c_].pad = 0u; \
                    } \
                    for (uint c_ = 0u; c_ < 4u; ++c_) { \
                        dgcStream.commands[nextB_ * 16u + c_].x = 0u; \
                    } \
                    queueCounters.activeMaterialSequenceCount = 0u; \
                    queueCounters.totalShadeWorkgroups = 0u; \
                } \
                \
                queueCounters.currentShadowCount = shadowCount_; \
                queueCounters.activeRayCount = canContinue_ ? totalOctantRays_ : 0u; \
                queueCounters.nextActiveCount = 0u; \
                queueCounters.shadowRayCount = 0u; \
                queueCounters.retiredWorkgroups = 0u; \
            } \
        } \
    } while (false)

#endif // WAVEFRONT_COMMON_GLSL

