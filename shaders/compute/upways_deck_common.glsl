// Shared GLSL helpers for Upways-Deck Lite INT8 ("GenSS-Deck-v1") Vulkan 1.3 pipeline.
// All FP16 SSBO tensors use NHWC layout where every 4 channels = 1 uvec2 (2x packed uint32 half2x16).
// All INT8 SSBO tensors use NHWC layout where every 4 channels = 1 int32 (4x signed int8 bytes).
#ifndef UPWAYS_DECK_COMMON_GLSL
#define UPWAYS_DECK_COMMON_GLSL

#include "upways_v6_common.glsl"

const uint DECK_V4_IN_MAX_BASE = 484u; // 1936 / 4 vec4s
const uint DECK_V4_L0_MLP_BASE = 988u; // 484 + 4 + 500 vec4s (3952 / 4)
const uint DECK_V4_S4_MLP_BASE = 1183u; // 988 + 195 vec4s (4732 / 4)

vec4 deckUnpackF16x4(uvec2 p) {
    return vec4(unpackHalf2x16(p.x), unpackHalf2x16(p.y));
}

uvec2 deckPackF16x4(vec4 v) {
    vec4 vc = clamp(v, vec4(-65504.0), vec4(65504.0));
    return uvec2(packHalf2x16(vc.xy), packHalf2x16(vc.zw));
}

// Compute exact F.interpolate(..., mode='bilinear', align_corners=False) 4-tap coords & weights
void deckBilinearAlignFalseCoords(
    uint outX, uint outY,
    uint inW, uint inH,
    uint outW, uint outH,
    out int x0, out int x1, out float wx,
    out int y0, out int y1, out float wy
) {
    float maxX = float(max(int(inW) - 1, 0));
    float maxY = float(max(int(inH) - 1, 0));
    float fx = clamp((float(outX) + 0.5) * (float(inW) / float(max(outW, 1u))) - 0.5, 0.0, maxX);
    float fy = clamp((float(outY) + 0.5) * (float(inH) / float(max(outH, 1u))) - 0.5, 0.0, maxY);
    x0 = int(floor(fx));
    y0 = int(floor(fy));
    x1 = min(x0 + 1, int(inW) - 1);
    y1 = min(y0 + 1, int(inH) - 1);
    wx = fx - float(x0);
    wy = fy - float(y0);
}

#endif
