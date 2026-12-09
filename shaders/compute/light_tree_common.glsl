#ifndef LIGHT_TREE_COMMON_GLSL
#define LIGHT_TREE_COMMON_GLSL

#define LIGHT_TREE_INVALID_CHILD   0x7FFFFFFFu
#define LIGHT_TREE_LEAF_BIT        0x80000000u
#define LIGHT_TREE_SINGLE_LEAF_BIT 0x40000000u
#define LIGHT_TREE_MAX_DEPTH       16u

// 32-byte BFS-ordered 4-ary hierarchical Light Tree node / leaf alias block
struct LightTreeNode {
    vec4 centerFlux;       // xyz: bbox center, w: radiant flux (Phi)
    uvec4 extentConeChild; // x: halfExt.xy (fp16x2), y: halfExt.z + coneCos (fp16x2)
                           // z: oct32(coneAxis), w: tagged child/leaf descriptor
};

// Evaluate spatial importance metric of a LightTree node from surface point x.
// Position-only by design (plan P1a): MIS needs the selection pdf at emitter
// hits found by BSDF sampling, where the previous vertex normal is unknown, so
// the importance must not depend on it. hitNormal is kept for the signature.
float evalLightTreeNodeImportance(vec3 hitPoint, vec3 hitNormal, LightTreeNode node) {
    float flux = node.centerFlux.w;
    if (flux <= 1e-7) return 0.0;

    vec2 heXY = unpackHalf2x16(node.extentConeChild.x);
    vec2 heZC = unpackHalf2x16(node.extentConeChild.y);
    vec3 halfExt = vec3(heXY.x, heXY.y, heZC.x);

    vec3 toNode = node.centerFlux.xyz - hitPoint;
    vec3 delta = max(abs(toNode) - halfExt, vec3(0.0));
    float distSq = max(dot(delta, delta), 1e-4);

    // Light orientation bounding cone weighting (only compute length/oct when bounded)
    float coneCos = heZC.y;
    float cosCone = 1.0;
    if (coneCos > -0.99) {
        float centerDistSq = dot(toNode, toNode);
        if (centerDistSq > 1e-8) {
            vec3 dir = toNode * inversesqrt(centerDistSq);
            vec3 coneAxis = unpackOct32(node.extentConeChild.z);
            float cosLightDir = dot(coneAxis, -dir);
            cosCone = clamp((cosLightDir - coneCos) / max(1.0 - coneCos, 1e-3), 0.05, 1.0);
        }
    }

    return (flux * cosCone) / distSq;
}

// Compute normalized branching probabilities across the 4 children of an internal node.
// Only bits set in validMask receive non-zero probability; unused slots stay 0.0.
vec4 normalizeLightTreeChildProbs4(vec4 imp, uint validMask) {
    bool v0 = (validMask & 1u) != 0u;
    bool v1 = (validMask & 2u) != 0u;
    bool v2 = (validMask & 4u) != 0u;
    bool v3 = (validMask & 8u) != 0u;

    float tot = imp.x + imp.y + imp.z + imp.w;
    vec4 w;
    if (tot <= 1e-12) {
        w = vec4(v0 ? 1.0 : 0.0, v1 ? 1.0 : 0.0, v2 ? 1.0 : 0.0, v3 ? 1.0 : 0.0);
    } else {
        float invTot = 1.0 / tot;
        w = vec4(
            v0 ? max(imp.x * invTot, 0.001) : 0.0,
            v1 ? max(imp.y * invTot, 0.001) : 0.0,
            v2 ? max(imp.z * invTot, 0.001) : 0.0,
            v3 ? max(imp.w * invTot, 0.001) : 0.0
        );
    }
    float wSum = w.x + w.y + w.z + w.w;
    return (wSum > 0.0) ? (w / wSum) : vec4(1.0, 0.0, 0.0, 0.0);
}

uvec2 unpackLightTreeLeafSlot(LightTreeNode b, uint slot) {
    uint sub = slot & 3u;
    if (sub == 0u) return uvec2(floatBitsToUint(b.centerFlux.x), floatBitsToUint(b.centerFlux.y));
    if (sub == 1u) return uvec2(floatBitsToUint(b.centerFlux.z), floatBitsToUint(b.centerFlux.w));
    if (sub == 2u) return uvec2(b.extentConeChild.x, b.extentConeChild.y);
    return uvec2(b.extentConeChild.z, b.extentConeChild.w);
}

// O(log4 N) stochastic descent down the 4-ary BFS Light Tree with O(1) multi-light alias leaves
#define SAMPLE_LIGHT_TREE(numLights, hitPoint, hitNormal, seed, outIdx, outPdf) \
    do { \
        if ((numLights) <= 1u) { \
            outIdx = 0u; \
            outPdf = 1.0; \
        } else { \
            LightTreeNode node_ = lightNodes[0u]; \
            float pathProb_ = 1.0; \
            outIdx = 0u; \
            for (uint depth_ = 0u; depth_ < LIGHT_TREE_MAX_DEPTH; ++depth_) { \
                uint childWord_ = node_.extentConeChild.w; \
                if ((childWord_ & LIGHT_TREE_LEAF_BIT) != 0u || childWord_ == LIGHT_TREE_INVALID_CHILD) { \
                    break; \
                } \
                uint firstChild_ = childWord_ & 0x7FFFFFFFu; \
                LightTreeNode c0_ = lightNodes[firstChild_]; \
                LightTreeNode c1_ = lightNodes[firstChild_ + 1u]; \
                LightTreeNode c2_ = lightNodes[firstChild_ + 2u]; \
                LightTreeNode c3_ = lightNodes[firstChild_ + 3u]; \
                uint validMask_ = \
                    ((c0_.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 1u : 0u) | \
                    ((c1_.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 2u : 0u) | \
                    ((c2_.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 4u : 0u) | \
                    ((c3_.extentConeChild.w != LIGHT_TREE_INVALID_CHILD) ? 8u : 0u); \
                vec4 imp_ = vec4( \
                    ((validMask_ & 1u) != 0u) ? evalLightTreeNodeImportance(hitPoint, hitNormal, c0_) : 0.0, \
                    ((validMask_ & 2u) != 0u) ? evalLightTreeNodeImportance(hitPoint, hitNormal, c1_) : 0.0, \
                    ((validMask_ & 4u) != 0u) ? evalLightTreeNodeImportance(hitPoint, hitNormal, c2_) : 0.0, \
                    ((validMask_ & 8u) != 0u) ? evalLightTreeNodeImportance(hitPoint, hitNormal, c3_) : 0.0 \
                ); \
                vec4 p_ = normalizeLightTreeChildProbs4(imp_, validMask_); \
                uint sel_ = 0u; \
                float pSel_ = p_.x; \
                float r_ = randFloat(seed); \
                if (r_ < p_.x && (validMask_ & 1u) != 0u) { \
                    sel_ = 0u; \
                    pSel_ = p_.x; \
                } else if (r_ < (p_.x + p_.y) && (validMask_ & 2u) != 0u) { \
                    sel_ = 1u; \
                    pSel_ = p_.y; \
                } else if (r_ < (p_.x + p_.y + p_.z) && (validMask_ & 4u) != 0u) { \
                    sel_ = 2u; \
                    pSel_ = p_.z; \
                } else if ((validMask_ & 8u) != 0u) { \
                    sel_ = 3u; \
                    pSel_ = p_.w; \
                } else if ((validMask_ & 4u) != 0u) { \
                    sel_ = 2u; \
                    pSel_ = p_.z; \
                } else if ((validMask_ & 2u) != 0u) { \
                    sel_ = 1u; \
                    pSel_ = p_.y; \
                } \
                pathProb_ *= pSel_; \
                node_ = lightNodes[firstChild_ + sel_]; \
            } \
            uint leafWord_ = node_.extentConeChild.w; \
            if ((leafWord_ & LIGHT_TREE_LEAF_BIT) != 0u) { \
                if ((leafWord_ & LIGHT_TREE_SINGLE_LEAF_BIT) != 0u) { \
                    outIdx = leafWord_ & 0x3FFFFFFFu; \
                } else { \
                    uint leafCount_ = ((leafWord_ >> 27u) & 7u) + 1u; \
                    uint blockOff_ = leafWord_ & 0x07FFFFFFu; \
                    float uLeaf_ = randFloat(seed) * float(leafCount_); \
                    uint slot_ = min(uint(uLeaf_), leafCount_ - 1u); \
                    float frac_ = clamp(uLeaf_ - float(slot_), 0.0, 0.99999994); \
                    LightTreeNode leafB_ = lightNodes[blockOff_ + (slot_ >> 2u)]; \
                    uvec2 entry_ = unpackLightTreeLeafSlot(leafB_, slot_); \
                    float q_ = uintBitsToFloat(entry_.x); \
                    if (frac_ < q_) { \
                        outIdx = entry_.y & 0x1FFFFFFFu; \
                    } else { \
                        uint aliasSlot_ = (entry_.y >> 29u) & 7u; \
                        if ((aliasSlot_ >> 2u) != (slot_ >> 2u)) { \
                            leafB_ = lightNodes[blockOff_ + (aliasSlot_ >> 2u)]; \
                        } \
                        outIdx = unpackLightTreeLeafSlot(leafB_, aliasSlot_).y & 0x1FFFFFFFu; \
                    } \
                    pathProb_ *= lights[outIdx].pad1.z; \
                } \
            } \
            outPdf = max(pathProb_, 1e-20); \
        } \
    } while(false)

#endif // LIGHT_TREE_COMMON_GLSL
