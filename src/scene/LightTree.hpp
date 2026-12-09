#pragma once

#include "scene/Light.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <array>
#include <vector>
#include <cmath>
#include <algorithm>
#include <bit>
#include <cstdint>

namespace pathways {

inline constexpr uint32_t LIGHT_TREE_INVALID_CHILD = 0x7FFFFFFFu;
inline constexpr uint32_t LIGHT_TREE_LEAF_BIT = 0x80000000u;
inline constexpr uint32_t LIGHT_TREE_SINGLE_LEAF_BIT = 0x40000000u;
inline constexpr uint32_t LIGHT_TREE_MAX_LEAF_LIGHTS = 8u;
inline constexpr uint32_t LIGHT_TREE_MAX_DEPTH = 16u;

// 32-byte BFS-ordered 4-ary Light Tree node / multi-light alias leaf block
// Internal node (isLeaf == false, != LIGHT_TREE_INVALID_CHILD):
//   extentConeChild.w[30:0] = firstChild index of 4 contiguous 32B child slots
// Unused child slot (in an internal group with 2 or 3 children):
//   extentConeChild.w == LIGHT_TREE_INVALID_CHILD (0x7FFFFFFF)
// Single-light leaf (isLeaf == true, bit 30 == 1):
//   extentConeChild.w[29:0] = lightIdx (zero leaf-block entries needed)
// Multi-light leaf (isLeaf == true, bit 30 == 0):
//   extentConeChild.w[29:27] = leafCount - 1 (1..7 -> 2..8 lights)
//   extentConeChild.w[26:0]  = leafBlockOffset in nodes[] (ceil(count / 4) 32B slots)
struct alignas(16) LightTreeNodeGPU {
    glm::vec4 centerFlux;       // xyz: bbox center, w: radiant flux (Phi)
    glm::uvec4 extentConeChild; // x: packHalf2x16(halfExt.x, halfExt.y)
                                // y: packHalf2x16(halfExt.z, coneAngleCos)
                                // z: packOct32(coneAxis)
                                // w: tagged child/leaf descriptor

    [[nodiscard]] bool isLeaf() const noexcept { return (extentConeChild.w & LIGHT_TREE_LEAF_BIT) != 0u; }
    [[nodiscard]] bool isUnused() const noexcept { return extentConeChild.w == LIGHT_TREE_INVALID_CHILD; }
    [[nodiscard]] bool isSingleLeaf() const noexcept { return (extentConeChild.w & 0xC0000000u) == 0xC0000000u; }
    [[nodiscard]] uint32_t lightIndex() const noexcept { return extentConeChild.w & 0x3FFFFFFFu; }
    [[nodiscard]] uint32_t leafCount() const noexcept {
        return isSingleLeaf() ? 1u : (((extentConeChild.w >> 27u) & 7u) + 1u);
    }
    [[nodiscard]] uint32_t leafBlockOffset() const noexcept { return extentConeChild.w & 0x07FFFFFFu; }
    [[nodiscard]] uint32_t firstChild() const noexcept { return extentConeChild.w & 0x7FFFFFFFu; }
    [[nodiscard]] float flux() const noexcept { return centerFlux.w; }
    [[nodiscard]] glm::vec3 center() const noexcept { return glm::vec3(centerFlux); }
    [[nodiscard]] glm::vec3 halfExtent() const noexcept {
        glm::vec2 xy = glm::unpackHalf2x16(extentConeChild.x);
        glm::vec2 zc = glm::unpackHalf2x16(extentConeChild.y);
        return glm::vec3(xy.x, xy.y, zc.x);
    }
    [[nodiscard]] float coneAngleCos() const noexcept { return glm::unpackHalf2x16(extentConeChild.y).y; }
    [[nodiscard]] glm::vec3 bboxMin() const noexcept { return center() - halfExtent(); }
    [[nodiscard]] glm::vec3 bboxMax() const noexcept { return center() + halfExtent(); }
};
static_assert(sizeof(LightTreeNodeGPU) == 32, "LightTreeNodeGPU must be exactly 32 bytes");

inline void packLeafAliasEntry(
    std::vector<LightTreeNodeGPU>& nodes,
    uint32_t leafBlockOffset,
    uint32_t slot,
    float q,
    uint32_t aliasSlot,
    uint32_t lightIdx)
{
    LightTreeNodeGPU& block = nodes[leafBlockOffset + (slot >> 2u)];
    const uint32_t qBits = std::bit_cast<uint32_t>(q);
    const uint32_t packed = ((aliasSlot & 7u) << 29u) | (lightIdx & 0x1FFFFFFFu);
    switch (slot & 3u) {
        case 0u:
            block.centerFlux.x = std::bit_cast<float>(qBits);
            block.centerFlux.y = std::bit_cast<float>(packed);
            break;
        case 1u:
            block.centerFlux.z = std::bit_cast<float>(qBits);
            block.centerFlux.w = std::bit_cast<float>(packed);
            break;
        case 2u:
            block.extentConeChild.x = qBits;
            block.extentConeChild.y = packed;
            break;
        default:
            block.extentConeChild.z = qBits;
            block.extentConeChild.w = packed;
            break;
    }
}

inline void unpackLeafAliasEntry(
    const std::vector<LightTreeNodeGPU>& nodes,
    uint32_t leafBlockOffset,
    uint32_t slot,
    float& outQ,
    uint32_t& outAliasSlot,
    uint32_t& outLightIdx)
{
    const LightTreeNodeGPU& block = nodes[leafBlockOffset + (slot >> 2u)];
    uint32_t qBits = 0u;
    uint32_t packed = 0u;
    switch (slot & 3u) {
        case 0u:
            qBits = std::bit_cast<uint32_t>(block.centerFlux.x);
            packed = std::bit_cast<uint32_t>(block.centerFlux.y);
            break;
        case 1u:
            qBits = std::bit_cast<uint32_t>(block.centerFlux.z);
            packed = std::bit_cast<uint32_t>(block.centerFlux.w);
            break;
        case 2u:
            qBits = block.extentConeChild.x;
            packed = block.extentConeChild.y;
            break;
        default:
            qBits = block.extentConeChild.z;
            packed = block.extentConeChild.w;
            break;
    }
    outQ = std::bit_cast<float>(qBits);
    outAliasSlot = (packed >> 29u) & 7u;
    outLightIdx = packed & 0x1FFFFFFFu;
}

namespace detail {

inline uint32_t packOct32Cone(glm::vec3 v) {
    float len = glm::length(v);
    if (len > 1e-6f) {
        v /= len;
    } else {
        v = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    float l1 = std::abs(v.x) + std::abs(v.y) + std::abs(v.z);
    if (l1 > 1e-6f) {
        v /= l1;
    } else {
        v = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    glm::vec2 enc(v.x, v.y);
    if (v.z < 0.0f) {
        glm::vec2 s((enc.x >= 0.0f) ? 1.0f : -1.0f, (enc.y >= 0.0f) ? 1.0f : -1.0f);
        enc = (glm::vec2(1.0f) - glm::abs(glm::vec2(v.y, v.x))) * s;
    }
    return glm::packSnorm2x16(enc);
}

struct MergedBounds {
    glm::vec3 bMin = glm::vec3(0.0f);
    glm::vec3 bMax = glm::vec3(0.0f);
    float flux = 0.0f;
    glm::vec3 coneAxis = glm::vec3(0.0f, 1.0f, 0.0f);
    float coneAngleCos = -1.0f;
};

inline LightTreeNodeGPU packLightTreeNode(
    const glm::vec3& bMin,
    const glm::vec3& bMax,
    float flux,
    const glm::vec3& coneAxis,
    float coneCos,
    bool isLeaf,
    uint32_t childOrLight,
    glm::vec3* outActualMin = nullptr,
    glm::vec3* outActualMax = nullptr)
{
    glm::vec3 center = 0.5f * (bMin + bMax);
    glm::vec3 rawHalf = glm::max(bMax - center, center - bMin);
    glm::vec3 paddedHalf = glm::clamp(rawHalf * 1.002f + glm::vec3(1e-4f), glm::vec3(0.0f), glm::vec3(65504.0f));
    float clampedCos = std::clamp(coneCos, -1.0f, 1.0f);

    LightTreeNodeGPU node{};
    node.centerFlux = glm::vec4(center, flux);
    node.extentConeChild.x = glm::packHalf2x16(glm::vec2(paddedHalf.x, paddedHalf.y));
    node.extentConeChild.y = glm::packHalf2x16(glm::vec2(paddedHalf.z, clampedCos));
    node.extentConeChild.z = packOct32Cone(coneAxis);
    node.extentConeChild.w = (isLeaf ? 0x80000000u : 0u) | (childOrLight & 0x7FFFFFFFu);

    if (outActualMin || outActualMax) {
        glm::vec3 actualHalf = node.halfExtent();
        if (outActualMin) *outActualMin = center - actualHalf;
        if (outActualMax) *outActualMax = center + actualHalf;
    }
    return node;
}

struct LightPrimInfo {
    uint32_t lightIdx = 0;
    glm::vec3 bboxMin = glm::vec3(0.0f);
    glm::vec3 bboxMax = glm::vec3(0.0f);
    glm::vec3 centroid = glm::vec3(0.0f);
    glm::vec3 coneAxis = glm::vec3(0.0f, 1.0f, 0.0f);
    float coneAngleCos = 1.0f; // cosine of half-angle
    float flux = 0.0f;
};

inline LightPrimInfo makePrimInfo(uint32_t idx, const LightGPU& light) {
    LightPrimInfo info;
    info.lightIdx = idx;
    info.flux = calculateLightFlux(light);

    uint32_t type = static_cast<uint32_t>(light.position.w);
    glm::vec3 pos(light.position);

    if (type == LIGHT_AREA_QUAD || type == LIGHT_AREA_TRIANGLE) {
        glm::vec3 u(light.u);
        glm::vec3 v(light.v);
        glm::vec3 p0 = pos;
        glm::vec3 p1 = pos + u;
        glm::vec3 p2 = pos + v;
        if (type == LIGHT_AREA_TRIANGLE) {
            info.bboxMin = glm::min(glm::min(p0, p1), p2) - glm::vec3(0.005f);
            info.bboxMax = glm::max(glm::max(p0, p1), p2) + glm::vec3(0.005f);
            info.centroid = (p0 + p1 + p2) / 3.0f;
        } else {
            glm::vec3 p3 = pos + u + v;
            info.bboxMin = glm::min(glm::min(p0, p1), glm::min(p2, p3)) - glm::vec3(0.005f);
            info.bboxMax = glm::max(glm::max(p0, p1), glm::max(p2, p3)) + glm::vec3(0.005f);
            info.centroid = 0.25f * (p0 + p1 + p2 + p3);
        }
        info.coneAxis = glm::normalize(glm::vec3(light.normal));
        info.coneAngleCos = 0.0f; // Front hemisphere emission (cos 90 deg = 0.0)
    } else if (type == LIGHT_SPOT) {
        info.bboxMin = pos - glm::vec3(0.05f);
        info.bboxMax = pos + glm::vec3(0.05f);
        info.centroid = pos;
        info.coneAxis = glm::normalize(glm::vec3(light.normal));
        info.coneAngleCos = std::clamp(light.v.w, -1.0f, 1.0f); // Outer cone angle cos
    } else { // LIGHT_DIRECTIONAL
        info.bboxMin = pos - glm::vec3(1000.0f);
        info.bboxMax = pos + glm::vec3(1000.0f);
        info.centroid = pos;
        info.coneAxis = glm::normalize(glm::vec3(light.normal));
        info.coneAngleCos = 0.999f; // Directional beam
    }

    return info;
}

inline void combineBoundingCones(
    const glm::vec3& axisA, float cosA,
    const glm::vec3& axisB, float cosB,
    glm::vec3& outAxis, float& outCos)
{
    if (cosA <= -0.999f || cosB <= -0.999f) {
        outAxis = glm::vec3(0.0f, 1.0f, 0.0f);
        outCos = -1.0f; // Omnidirectional
        return;
    }

    float dotVal = std::clamp(glm::dot(axisA, axisB), -1.0f, 1.0f);
    float angleAB = std::acos(dotVal);
    float thetaA = std::acos(std::clamp(cosA, -1.0f, 1.0f));
    float thetaB = std::acos(std::clamp(cosB, -1.0f, 1.0f));

    if (angleAB + thetaB <= thetaA) {
        outAxis = axisA;
        outCos = cosA;
        return;
    }
    if (angleAB + thetaA <= thetaB) {
        outAxis = axisB;
        outCos = cosB;
        return;
    }

    float newTheta = 0.5f * (thetaA + thetaB + angleAB);
    if (newTheta >= 3.14159265f) {
        outAxis = glm::vec3(0.0f, 1.0f, 0.0f);
        outCos = -1.0f;
        return;
    }

    float rotAngle = newTheta - thetaA;
    glm::vec3 ortho = axisB - dotVal * axisA;
    float orthoLen = glm::length(ortho);
    if (orthoLen > 1e-5f) {
        outAxis = glm::normalize(axisA * std::cos(rotAngle) + (ortho / orthoLen) * std::sin(rotAngle));
    } else {
        outAxis = axisA;
    }
    outCos = std::cos(newTheta);
}

inline LightTreeNodeGPU packUnusedLightTreeNode() {
    LightTreeNodeGPU node{};
    node.centerFlux = glm::vec4(0.0f);
    node.extentConeChild = glm::uvec4(0u, 0u, 0u, LIGHT_TREE_INVALID_CHILD);
    return node;
}

inline MergedBounds computeRangeBounds(
    const std::vector<LightPrimInfo>& prims,
    size_t start,
    size_t end)
{
    const auto& p0 = prims[start];
    MergedBounds out{};
    out.bMin = p0.bboxMin;
    out.bMax = p0.bboxMax;
    double sumFlux = std::max(0.0f, p0.flux);
    out.coneAxis = p0.coneAxis;
    out.coneAngleCos = p0.coneAngleCos;

    for (size_t i = start + 1; i < end; ++i) {
        const auto& pi = prims[i];
        out.bMin = glm::min(out.bMin, pi.bboxMin);
        out.bMax = glm::max(out.bMax, pi.bboxMax);
        sumFlux += std::max(0.0f, pi.flux);
        glm::vec3 mergedAxis;
        float mergedCos;
        combineBoundingCones(
            out.coneAxis, out.coneAngleCos,
            pi.coneAxis, pi.coneAngleCos,
            mergedAxis, mergedCos
        );
        out.coneAxis = mergedAxis;
        out.coneAngleCos = mergedCos;
    }
    out.flux = static_cast<float>(sumFlux);
    return out;
}

inline size_t splitMedianLongestAxis(
    std::vector<LightPrimInfo>& prims,
    size_t start,
    size_t end)
{
    glm::vec3 cMin = prims[start].centroid;
    glm::vec3 cMax = prims[start].centroid;
    for (size_t i = start + 1; i < end; ++i) {
        cMin = glm::min(cMin, prims[i].centroid);
        cMax = glm::max(cMax, prims[i].centroid);
    }
    glm::vec3 extent = cMax - cMin;
    int axis = 0;
    if (extent.y > extent.x && extent.y > extent.z) axis = 1;
    else if (extent.z > extent.x && extent.z > extent.y) axis = 2;

    size_t mid = start + (end - start) / 2;
    std::nth_element(
        prims.begin() + start,
        prims.begin() + mid,
        prims.begin() + end,
        [axis](const LightPrimInfo& a, const LightPrimInfo& b) {
            return a.centroid[axis] < b.centroid[axis];
        }
    );
    return mid;
}

inline uint32_t buildLeafAliasBlock(
    const std::vector<LightPrimInfo>& prims,
    size_t start,
    size_t end,
    float leafFlux,
    std::vector<LightTreeNodeGPU>& nodes)
{
    const uint32_t count = static_cast<uint32_t>(end - start);
    const uint32_t blockOffset = static_cast<uint32_t>(nodes.size());
    const uint32_t blockNodes = (count + 3u) / 4u;
    nodes.resize(blockOffset + blockNodes);

    if (leafFlux <= 0.0f) {
        for (uint32_t j = 0; j < count; ++j) {
            packLeafAliasEntry(nodes, blockOffset, j, 1.0f, j, prims[start + j].lightIdx);
        }
        return blockOffset;
    }

    std::array<double, LIGHT_TREE_MAX_LEAF_LIGHTS> prob{};
    std::array<float, LIGHT_TREE_MAX_LEAF_LIGHTS> q{};
    std::array<uint32_t, LIGHT_TREE_MAX_LEAF_LIGHTS> alias{};
    std::array<uint32_t, LIGHT_TREE_MAX_LEAF_LIGHTS> smallList{};
    std::array<uint32_t, LIGHT_TREE_MAX_LEAF_LIGHTS> largeList{};
    uint32_t smallCount = 0u;
    uint32_t largeCount = 0u;
    uint32_t firstPositiveSlot = 0u;
    bool foundPositive = false;

    for (uint32_t j = 0; j < count; ++j) {
        float fl = std::max(0.0f, prims[start + j].flux);
        prob[j] = (static_cast<double>(fl) / static_cast<double>(leafFlux)) * static_cast<double>(count);
        if (fl > 0.0f && !foundPositive) {
            firstPositiveSlot = j;
            foundPositive = true;
        }
        if (prob[j] < 1.0) {
            smallList[smallCount++] = j;
        } else {
            largeList[largeCount++] = j;
        }
    }

    // Pop zero-flux slots first so they always alias into strictly positive slots.
    std::stable_partition(smallList.begin(), smallList.begin() + smallCount, [&](uint32_t slot) {
        return prob[slot] > 0.0;
    });

    while (smallCount > 0u && largeCount > 0u) {
        uint32_t s = smallList[--smallCount];
        uint32_t l = largeList[--largeCount];
        q[s] = (prob[s] > 0.0) ? static_cast<float>(prob[s]) : 0.0f;
        alias[s] = l;
        prob[l] = (prob[l] + prob[s]) - 1.0;
        if (prob[l] < 1.0) {
            smallList[smallCount++] = l;
        } else {
            largeList[largeCount++] = l;
        }
    }

    while (largeCount > 0u) {
        uint32_t l = largeList[--largeCount];
        q[l] = 1.0f;
        alias[l] = l;
    }
    while (smallCount > 0u) {
        uint32_t s = smallList[--smallCount];
        if (prob[s] > 0.0) {
            q[s] = 1.0f;
            alias[s] = s;
        } else {
            q[s] = 0.0f;
            alias[s] = firstPositiveSlot;
        }
    }

    for (uint32_t j = 0; j < count; ++j) {
        packLeafAliasEntry(nodes, blockOffset, j, q[j], alias[j], prims[start + j].lightIdx);
    }
    return blockOffset;
}

} // namespace detail

inline void buildLightTree(const std::vector<LightGPU>& lights, std::vector<LightTreeNodeGPU>& nodes) {
    nodes.clear();
    if (lights.empty()) {
        nodes.push_back(detail::packLightTreeNode(
            glm::vec3(-1.0f), glm::vec3(1.0f), 0.0f, glm::vec3(0.0f, 1.0f, 0.0f), -1.0f,
            true, LIGHT_TREE_SINGLE_LEAF_BIT | 0u
        ));
        return;
    }

    std::vector<detail::LightPrimInfo> prims(lights.size());
    for (size_t i = 0; i < lights.size(); ++i) {
        prims[i] = detail::makePrimInfo(static_cast<uint32_t>(i), lights[i]);
    }

    struct BuildEntry {
        size_t start = 0;
        size_t end = 0;
        uint32_t nodeIdx = 0u;
        uint32_t depth = 0u;
        uint32_t childBase = LIGHT_TREE_INVALID_CHILD;
        std::array<uint32_t, 4> childEntryIdx{ UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX };
        bool isLeaf = false;
        detail::MergedBounds bounds{};
    };

    std::vector<BuildEntry> queue;
    queue.reserve(lights.size() / 2u + 8u);
    nodes.reserve(lights.size() / 2u + 16u);
    nodes.resize(1u);

    queue.push_back(BuildEntry{ 0, prims.size(), 0u, 0u });

    // 1. Top-down BFS expansion: keeps levels 0..5 hot and contiguous in L1/L2 cache
    for (size_t qi = 0; qi < queue.size(); ++qi) {
        const size_t start = queue[qi].start;
        const size_t end = queue[qi].end;
        const uint32_t depth = queue[qi].depth;
        const size_t count = end - start;

        bool makeLeaf = (count <= 4u) || (depth + 1u >= LIGHT_TREE_MAX_DEPTH);
        detail::MergedBounds leafCandidateBounds{};
        if (!makeLeaf && count <= LIGHT_TREE_MAX_LEAF_LIGHTS) {
            leafCandidateBounds = detail::computeRangeBounds(prims, start, end);
            // Area lights have coneAngleCos == 0 (90 deg hemisphere); -0.25 allows ~30 deg normal spread
            // while still splitting orthogonal/opposite faces (<= -0.707) down to <= 4 lights.
            if (leafCandidateBounds.coneAngleCos >= -0.25f) {
                makeLeaf = true;
            }
        }

        if (makeLeaf) {
            queue[qi].isLeaf = true;
            if (count > 4u && count <= LIGHT_TREE_MAX_LEAF_LIGHTS) {
                queue[qi].bounds = leafCandidateBounds;
            } else {
                queue[qi].bounds = detail::computeRangeBounds(prims, start, end);
            }
            continue;
        }

        // 2-level quadrant split: median on longest axis, then each half on its longest axis
        size_t mid = detail::splitMedianLongestAxis(prims, start, end);
        std::array<std::pair<size_t, size_t>, 4> childRanges{};
        uint32_t numChildren = 0u;
        if (mid - start >= 2u) {
            size_t q1 = detail::splitMedianLongestAxis(prims, start, mid);
            childRanges[numChildren++] = { start, q1 };
            childRanges[numChildren++] = { q1, mid };
        } else {
            childRanges[numChildren++] = { start, mid };
        }
        if (end - mid >= 2u) {
            size_t q3 = detail::splitMedianLongestAxis(prims, mid, end);
            childRanges[numChildren++] = { mid, q3 };
            childRanges[numChildren++] = { q3, end };
        } else {
            childRanges[numChildren++] = { mid, end };
        }

        const uint32_t childBase = static_cast<uint32_t>(nodes.size());
        nodes.resize(childBase + 4u);
        queue[qi].childBase = childBase;

        for (uint32_t c = 0u; c < 4u; ++c) {
            if (c < numChildren) {
                uint32_t childQueueIdx = static_cast<uint32_t>(queue.size());
                queue[qi].childEntryIdx[c] = childQueueIdx;
                queue.push_back(BuildEntry{
                    childRanges[c].first,
                    childRanges[c].second,
                    childBase + c,
                    depth + 1u
                });
            } else {
                nodes[childBase + c] = detail::packUnusedLightTreeNode();
            }
        }
    }

    // 2. Bottom-up reverse pass: pack leaves (and their tail alias blocks) and pull up internal bounds
    for (size_t rev = queue.size(); rev > 0u; --rev) {
        BuildEntry& e = queue[rev - 1u];
        if (e.isLeaf) {
            const size_t count = e.end - e.start;
            if (count == 1u) {
                const uint32_t payload = LIGHT_TREE_SINGLE_LEAF_BIT | (prims[e.start].lightIdx & 0x3FFFFFFFu);
                nodes[e.nodeIdx] = detail::packLightTreeNode(
                    e.bounds.bMin, e.bounds.bMax, e.bounds.flux,
                    e.bounds.coneAxis, e.bounds.coneAngleCos,
                    true, payload, &e.bounds.bMin, &e.bounds.bMax
                );
            } else if (count <= LIGHT_TREE_MAX_LEAF_LIGHTS) {
                const uint32_t blockOffset = detail::buildLeafAliasBlock(
                    prims, e.start, e.end, e.bounds.flux, nodes
                );
                const uint32_t payload = ((static_cast<uint32_t>(count) - 1u) << 27u) | (blockOffset & 0x07FFFFFFu);
                nodes[e.nodeIdx] = detail::packLightTreeNode(
                    e.bounds.bMin, e.bounds.bMax, e.bounds.flux,
                    e.bounds.coneAxis, e.bounds.coneAngleCos,
                    true, payload, &e.bounds.bMin, &e.bounds.bMax
                );
            } else {
                // Defensive fallback only if tree somehow exceeds depth 16 (>4B leaves): build alias over first 8
                // (Wait: for any scene < 1B lights, 4-way split never reaches depth 15 with count > 8)
                const size_t cappedEnd = e.start + LIGHT_TREE_MAX_LEAF_LIGHTS;
                detail::MergedBounds capped = detail::computeRangeBounds(prims, e.start, cappedEnd);
                const uint32_t blockOffset = detail::buildLeafAliasBlock(
                    prims, e.start, cappedEnd, capped.flux, nodes
                );
                const uint32_t payload = ((LIGHT_TREE_MAX_LEAF_LIGHTS - 1u) << 27u) | (blockOffset & 0x07FFFFFFu);
                nodes[e.nodeIdx] = detail::packLightTreeNode(
                    capped.bMin, capped.bMax, capped.flux,
                    capped.coneAxis, capped.coneAngleCos,
                    true, payload, &e.bounds.bMin, &e.bounds.bMax
                );
                e.bounds.flux = capped.flux;
                e.bounds.coneAxis = capped.coneAxis;
                e.bounds.coneAngleCos = capped.coneAngleCos;
            }
            continue;
        }

        bool firstValid = true;
        glm::vec3 bMin(0.0f), bMax(0.0f);
        double totalFlux = 0.0;
        glm::vec3 mergedAxis(0.0f, 1.0f, 0.0f);
        float mergedCos = -1.0f;

        for (uint32_t c = 0u; c < 4u; ++c) {
            uint32_t cqi = e.childEntryIdx[c];
            if (cqi == UINT32_MAX) continue;
            const detail::MergedBounds& cb = queue[cqi].bounds;
            if (firstValid) {
                bMin = cb.bMin;
                bMax = cb.bMax;
                totalFlux = std::max(0.0f, cb.flux);
                mergedAxis = cb.coneAxis;
                mergedCos = cb.coneAngleCos;
                firstValid = false;
            } else {
                bMin = glm::min(bMin, cb.bMin);
                bMax = glm::max(bMax, cb.bMax);
                totalFlux += std::max(0.0f, cb.flux);
                glm::vec3 nextAxis;
                float nextCos;
                detail::combineBoundingCones(
                    mergedAxis, mergedCos,
                    cb.coneAxis, cb.coneAngleCos,
                    nextAxis, nextCos
                );
                mergedAxis = nextAxis;
                mergedCos = nextCos;
            }
        }

        e.bounds.flux = static_cast<float>(totalFlux);
        e.bounds.coneAxis = mergedAxis;
        e.bounds.coneAngleCos = mergedCos;
        nodes[e.nodeIdx] = detail::packLightTreeNode(
            bMin, bMax, e.bounds.flux, mergedAxis, mergedCos,
            false, e.childBase, &e.bounds.bMin, &e.bounds.bMax
        );
    }
}

// Writes each light's root-to-leaf descent into LightGPU::pad0 and in-leaf PDF into LightGPU::pad1.z:
//   pad0.y: uintBitsToFloat(path bits, 2 bits per level at depth d: (childChoice & 3u) << (2u * d))
//   pad0.z: uintBitsToFloat(depth)  (<= 16 for 4-ary 32-bit paths)
//   pad1.z: inLeafPdf (1.0 for single-light leaf; flux / leafFlux or 1/count for multi-light leaf)
inline bool computeLightTreePaths(const std::vector<LightTreeNodeGPU>& nodes, std::vector<LightGPU>& lights) {
    if (nodes.empty() || lights.empty()) return true;
    bool ok = true;
    struct Item { uint32_t node, bits, depth; };
    std::vector<Item> stack{{0u, 0u, 0u}};
    while (!stack.empty()) {
        Item it = stack.back();
        stack.pop_back();
        const auto& n = nodes[it.node];
        if (n.isUnused()) continue;
        if (n.isLeaf()) {
            const bool validDepth = (it.depth <= LIGHT_TREE_MAX_DEPTH);
            if (!validDepth) ok = false;
            const uint32_t encDepth = validDepth ? it.depth : 0xFFFFFFFFu;
            if (n.isSingleLeaf()) {
                uint32_t li = n.lightIndex();
                if (li < lights.size()) {
                    lights[li].pad0.y = std::bit_cast<float>(it.bits);
                    lights[li].pad0.z = std::bit_cast<float>(encDepth);
                    lights[li].pad1.z = 1.0f;
                }
            } else {
                const uint32_t count = n.leafCount();
                const uint32_t blockOffset = n.leafBlockOffset();
                const float leafFlux = n.flux();
                for (uint32_t j = 0u; j < count; ++j) {
                    float q = 0.0f;
                    uint32_t aliasSlot = 0u;
                    uint32_t li = 0u;
                    unpackLeafAliasEntry(nodes, blockOffset, j, q, aliasSlot, li);
                    if (li < lights.size()) {
                        lights[li].pad0.y = std::bit_cast<float>(it.bits);
                        lights[li].pad0.z = std::bit_cast<float>(encDepth);
                        lights[li].pad1.z = (leafFlux > 0.0f)
                            ? (std::max(0.0f, calculateLightFlux(lights[li])) / leafFlux)
                            : (1.0f / static_cast<float>(count));
                    }
                }
            }
            continue;
        }
        uint32_t d = it.depth;
        if (d >= LIGHT_TREE_MAX_DEPTH) {
            ok = false;
            continue;
        }
        uint32_t first = n.firstChild();
        for (uint32_t c = 0u; c < 4u; ++c) {
            if (first + c < nodes.size() && !nodes[first + c].isUnused()) {
                stack.push_back({first + c, it.bits | ((c & 3u) << (2u * d)), d + 1u});
            }
        }
    }
    return ok;
}

} // namespace pathways
