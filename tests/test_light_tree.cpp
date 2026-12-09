#include "scene/LightTree.hpp"
#include "scene/SceneGeometryPipeline.hpp"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <random>
#include <unordered_set>

using namespace pathways;

void assert_near(float a, float b, float eps = 0.01f, const char* msg = "") {
    if (std::abs(a - b) > eps) {
        std::cerr << "Assertion failed: " << a << " != " << b << " (eps: " << eps << ") " << msg << std::endl;
        std::exit(1);
    }
}

void check_true(bool cond, const char* msg = "") {
    if (!cond) {
        std::cerr << "Assertion failed: condition is false! " << msg << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Testing Hierarchical Light Tree (FEAT-02)" << std::endl;
    std::cout << "==========================================================" << std::endl;

    // 1. Empty light list
    {
        std::vector<LightGPU> lights;
        std::vector<LightTreeNodeGPU> nodes;
        buildLightTree(lights, nodes);
        check_true(nodes.size() == 1, "Empty tree should have 1 dummy node");
        check_true(nodes[0].isLeaf(), "Dummy node is marked leaf");
        std::cout << "[PASS] Empty tree initialization verified." << std::endl;
    }

    // 2. Single light
    {
        std::vector<LightGPU> lights;
        LightGPU l{};
        l.position = glm::vec4(1.0f, 2.0f, 3.0f, static_cast<float>(LIGHT_AREA_QUAD));
        l.u = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
        l.v = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
        l.normal = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
        l.emission = glm::vec4(10.0f, 10.0f, 10.0f, 1.0f); // area = 1.0
        lights.push_back(l);

        std::vector<LightTreeNodeGPU> nodes;
        buildLightTree(lights, nodes);
        check_true(nodes.size() == 1, "Single light tree has 1 node");
        check_true(nodes[0].isLeaf(), "Single node is leaf");
        check_true(nodes[0].lightIndex() == 0u, "Leaf light index is 0");
        float expectedFlux = calculateLightFlux(l);
        assert_near(nodes[0].flux(), expectedFlux, 0.01f, "Single light flux matches");
        std::cout << "[PASS] Single light tree verified." << std::endl;
    }

    // 3. Multi-light hierarchy (64 lights across 3D space)
    {
        std::vector<LightGPU> lights;
        float totalExpectedFlux = 0.0f;
        for (int i = 0; i < 64; ++i) {
            LightGPU l{};
            float x = static_cast<float>(i % 4) * 5.0f;
            float y = static_cast<float>((i / 4) % 4) * 5.0f;
            float z = static_cast<float>(i / 16) * 5.0f;

            if (i % 3 == 0) {
                l.position = glm::vec4(x, y, z, static_cast<float>(LIGHT_AREA_QUAD));
                l.u = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
                l.v = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
                l.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
                l.emission = glm::vec4(5.0f + static_cast<float>(i), 5.0f, 5.0f, 1.0f);
            } else if (i % 3 == 1) {
                l.position = glm::vec4(x, y, z, static_cast<float>(LIGHT_SPOT));
                l.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                l.u = glm::vec4(0.0f, 0.0f, 0.0f, 0.8f); // inner cos
                l.v = glm::vec4(0.0f, 0.0f, 0.0f, 0.6f); // outer cos
                l.emission = glm::vec4(20.0f, 20.0f, 20.0f, 1.0f);
            } else {
                l.position = glm::vec4(x, y, z, static_cast<float>(LIGHT_DIRECTIONAL));
                l.normal = glm::vec4(0.577f, 0.577f, 0.577f, 0.0f);
                l.emission = glm::vec4(15.0f, 15.0f, 15.0f, 1.0f);
            }
            lights.push_back(l);
            totalExpectedFlux += calculateLightFlux(l);
        }

        std::vector<LightTreeNodeGPU> nodes;
        buildLightTree(lights, nodes);
        check_true(computeLightTreePaths(nodes, lights), "All 64 lights must encode valid root-to-leaf paths");

        check_true(!nodes.empty(), "Nodes vector not empty");
        check_true(nodes.size() < lights.size() * 2, "4-ary multi-leaf tree uses substantially fewer nodes than 2*N binary");
        // Root is at index 0
        assert_near(nodes[0].flux(), totalExpectedFlux, 0.25f, "Root total radiant flux matches");

        // Verify 4-ary BFS leaf nodes, alias block bounds, flux conservation, and exact path replay
        std::unordered_set<uint32_t> coveredLightIndices;
        int leafCount = 0;
        int maxDepth = 0;

        auto traverse = [&](auto& self, uint32_t nodeIdx, int depth) -> void {
            if (depth > maxDepth) maxDepth = depth;
            check_true(nodeIdx < nodes.size(), "Valid node index");
            const auto& node = nodes[nodeIdx];
            check_true(!node.isUnused(), "Visited node must not be unused");

            if (node.isLeaf()) {
                leafCount++;
                const uint32_t count = node.leafCount();
                check_true(count >= 1u && count <= LIGHT_TREE_MAX_LEAF_LIGHTS, "Leaf count within 1..K");

                auto checkLightInLeaf = [&](uint32_t lIdx) {
                    check_true(lIdx < lights.size(), "Valid leaf light index");
                    check_true(coveredLightIndices.find(lIdx) == coveredLightIndices.end(), "Each light visited exactly once");
                    coveredLightIndices.insert(lIdx);
                    uint32_t pathDepth = std::bit_cast<uint32_t>(lights[lIdx].pad0.z);
                    check_true(pathDepth <= LIGHT_TREE_MAX_DEPTH, "Leaf path depth valid and <= 16");
                };

                if (node.isSingleLeaf()) {
                    checkLightInLeaf(node.lightIndex());
                } else {
                    const uint32_t blockOff = node.leafBlockOffset();
                    const uint32_t blockSlots = (count + 3u) / 4u;
                    check_true(blockOff + blockSlots <= nodes.size(), "Leaf alias block within nodes bounds");
                    float sumInLeafPdf = 0.0f;
                    for (uint32_t j = 0u; j < count; ++j) {
                        float q = 0.0f;
                        uint32_t aliasSlot = 0u;
                        uint32_t lIdx = 0u;
                        unpackLeafAliasEntry(nodes, blockOff, j, q, aliasSlot, lIdx);
                        check_true(aliasSlot < count, "Alias slot within leaf count");
                        checkLightInLeaf(lIdx);
                        sumInLeafPdf += lights[lIdx].pad1.z;
                    }
                    assert_near(sumInLeafPdf, 1.0f, 1e-4f, "In-leaf PDFs sum to 1.0");
                }
            } else {
                // Internal node: 4 contiguous child slots at firstChild >= 1 in BFS order (> parent index)
                uint32_t first = node.firstChild();
                check_true(first >= 1u && first > nodeIdx, "BFS 4-ary child block follows parent");
                check_true(first + 3u < nodes.size(), "4-child block within bounds");

                const glm::vec3 nMin = node.bboxMin();
                const glm::vec3 nMax = node.bboxMax();
                float childFluxSum = 0.0f;
                int validChildren = 0;

                for (uint32_t c = 0u; c < 4u; ++c) {
                    const auto& cNode = nodes[first + c];
                    if (cNode.isUnused()) continue;
                    validChildren++;
                    const glm::vec3 cMin = cNode.bboxMin();
                    const glm::vec3 cMax = cNode.bboxMax();
                    check_true(nMin.x <= cMin.x + 1e-3f && nMin.y <= cMin.y + 1e-3f && nMin.z <= cMin.z + 1e-3f, "BBox bounds child min");
                    check_true(nMax.x >= cMax.x - 1e-3f && nMax.y >= cMax.y - 1e-3f && nMax.z >= cMax.z - 1e-3f, "BBox bounds child max");
                    childFluxSum += cNode.flux();
                    self(self, first + c, depth + 1);
                }
                check_true(validChildren >= 2, "Internal node must have at least 2 valid children");
                assert_near(node.flux(), childFluxSum, 0.25f, "Flux conservation in 4-ary internal node");
            }
        };

        traverse(traverse, 0u, 0);

        check_true(leafCount >= 8 && leafCount <= 64, "Multi-light leaves coalesce 64 lights");
        check_true(coveredLightIndices.size() == 64, "All 64 lights covered");
        check_true(maxDepth <= 4, "4-ary multi-leaf tree depth for 64 lights <= 4");

        // Replay 2-bit-per-level path for all 64 lights
        for (uint32_t li = 0u; li < lights.size(); ++li) {
            uint32_t bits = std::bit_cast<uint32_t>(lights[li].pad0.y);
            uint32_t depth = std::bit_cast<uint32_t>(lights[li].pad0.z);
            uint32_t cur = 0u;
            for (uint32_t d = 0u; d < depth; ++d) {
                check_true(!nodes[cur].isLeaf(), "Internal node along path");
                cur = nodes[cur].firstChild() + ((bits >> (2u * d)) & 3u);
                check_true(cur < nodes.size() && !nodes[cur].isUnused(), "Path step valid");
            }
            check_true(nodes[cur].isLeaf(), "Path reaches leaf");
        }
        std::cout << "[PASS] 64-light 4-ary BFS multi-leaf tree hierarchy, flux conservation, and bounds verified (depth: " << maxDepth << ", leaves: " << leafCount << ")." << std::endl;
    }

    // 3b. Unbiased multi-light leaf Vose alias sampling verification (mixed + zero-flux lights)
    {
        std::vector<LightGPU> lights(8);
        const float scales[8] = { 1.0f, 5.0f, 0.0f, 12.0f, 3.0f, 0.0f, 20.0f, 9.0f };
        for (size_t i = 0; i < 8; ++i) {
            lights[i].position = glm::vec4(static_cast<float>(i) * 0.1f, 2.0f, 0.0f, static_cast<float>(LIGHT_AREA_QUAD));
            lights[i].u = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
            lights[i].v = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
            lights[i].normal = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f); // same normal -> coneCos = 1.0 -> single 8-light leaf
            lights[i].emission = glm::vec4(scales[i], scales[i], scales[i], 1.0f);
        }
        std::vector<LightTreeNodeGPU> nodes;
        buildLightTree(lights, nodes);
        check_true(computeLightTreePaths(nodes, lights), "8-light coherent cluster encodes paths");
        check_true(nodes[0].isLeaf() && !nodes[0].isSingleLeaf() && nodes[0].leafCount() == 8u,
                   "8 co-oriented lights form single multi-light leaf at root");

        const uint32_t count = nodes[0].leafCount();
        const uint32_t blockOff = nodes[0].leafBlockOffset();
        std::array<uint32_t, 8> hits{};
        std::mt19937 rng(1337u);
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        constexpr uint32_t kDraws = 200000u;
        for (uint32_t n = 0u; n < kDraws; ++n) {
            float u = dist(rng) * static_cast<float>(count);
            uint32_t slot = std::min(static_cast<uint32_t>(u), count - 1u);
            float frac = std::clamp(u - static_cast<float>(slot), 0.0f, 0.99999994f);
            float q = 0.0f;
            uint32_t aliasSlot = 0u, outIdx = 0u;
            unpackLeafAliasEntry(nodes, blockOff, slot, q, aliasSlot, outIdx);
            if (frac >= q) {
                float qDummy = 0.0f;
                uint32_t aDummy = 0u;
                unpackLeafAliasEntry(nodes, blockOff, aliasSlot, qDummy, aDummy, outIdx);
            }
            check_true(outIdx < 8u, "Sampled light index in range");
            hits[outIdx]++;
        }
        check_true(hits[2] == 0u && hits[5] == 0u, "Zero-flux lights must never be drawn in positive-flux leaf");
        for (size_t i = 0; i < 8; ++i) {
            float emp = static_cast<float>(hits[i]) / static_cast<float>(kDraws);
            assert_near(emp, lights[i].pad1.z, 3e-3f, "Empirical Vose leaf draw matches pad1.z inLeafPdf");
        }
        std::cout << "[PASS] Unbiased multi-light leaf alias sampling vs inLeafPdf verified (200k draws, 0 zero-flux leaks)." << std::endl;
    }

    // 4. SceneGeometryPipeline partitioning + dynamic LightTree rebuild flux conservation
    {
        SceneData scene;
        MaterialGPU opaqueMat{};
        opaqueMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        opaqueMat.emissive = glm::vec4(25.0f, 20.0f, 15.0f, 1.0f);
        opaqueMat.type = MATERIAL_DIFFUSE;
        MaterialGPU glassMat{};
        glassMat.albedo = glm::vec4(1.0f);
        glassMat.ior = 1.5f;
        glassMat.transmission = 1.0f;
        glassMat.type = MATERIAL_DIELECTRIC;
        scene.materials = { opaqueMat, glassMat };

        TriangleGPU glassTri{};
        glassTri.v0.position = glm::vec4(-1.0f, 0.0f, -1.0f, 0.0f);
        glassTri.v1.position = glm::vec4( 1.0f, 0.0f, -1.0f, 1.0f);
        glassTri.v2.position = glm::vec4( 0.0f, 1.0f, -1.0f, 0.5f);
        glassTri.materialId = 1u;

        TriangleGPU emitTri{};
        emitTri.v0.position = glm::vec4(-0.5f, 2.0f, -0.5f, 0.0f);
        emitTri.v1.position = glm::vec4( 0.5f, 2.0f, -0.5f, 1.0f);
        emitTri.v2.position = glm::vec4( 0.5f, 2.0f,  0.5f, 1.0f);
        emitTri.materialId = 0u;

        // Place non-opaque triangle first to verify partitionSceneGeometry reorders opaque first
        scene.triangles = { glassTri, emitTri };

        LightGPU quadLight{};
        quadLight.position = glm::vec4(-0.5f, 2.0f, -0.5f, static_cast<float>(LIGHT_AREA_QUAD));
        quadLight.u = glm::vec4(1.0f, 0.0f, 0.0f, 0.0f);
        quadLight.v = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
        quadLight.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
        quadLight.emission = glm::vec4(25.0f, 20.0f, 15.0f, 1.0f);
        scene.lights = { quadLight };

        SceneGeometryPipeline geomPipe(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
        uint32_t numOpaque = 0;
        geomPipe.partitionSceneGeometry(scene, numOpaque);
        check_true(numOpaque == 1u, "partitionSceneGeometry must partition 1 opaque + 1 non-opaque triangle");
        check_true(scene.triangles[0].materialId == 0u && scene.triangles[1].materialId == 1u,
                   "Opaque emissive triangle must precede dielectric triangle after partitioning");

        bool hasNonOpaque = false, hasAlphaMask = false;
        geomPipe.updateSceneTransparency(scene.materials, hasNonOpaque, hasAlphaMask);
        check_true(hasNonOpaque && !hasAlphaMask, "Dielectric detected as non-opaque without alpha mask");

        std::vector<LightTreeNodeGPU> nodesA, nodesB;
        buildLightTree(scene.lights, nodesA);
        scene.lights[0].emission *= 3.0f;
        scene.lights[0].emission.w = 1.0f;
        buildLightTree(scene.lights, nodesB);
        assert_near(nodesB[0].flux(), nodesA[0].flux() * 3.0f, 0.05f,
                    "Dynamic light intensity scaling by 3x scales LightTree root flux by 3x");
        std::cout << "[PASS] SceneGeometryPipeline partitioning & dynamic LightTree rebuild verified." << std::endl;
    }

    std::cout << "\nALL HIERARCHICAL LIGHT TREE TESTS PASSED SUCCESSFULLY!" << std::endl;
    return 0;
}
