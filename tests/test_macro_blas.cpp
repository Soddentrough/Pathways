#include "scene/SceneGeometryPipeline.hpp"
#include "scene/ProceduralScene.hpp"
#include "core/Config.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <unordered_set>
#include <vector>

using namespace pathways;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

TriangleGPU makeUnitTri(uint32_t matId, float zOffset = 0.0f) {
    TriangleGPU t{};
    t.v0.position = glm::vec4(0.0f, 0.0f, zOffset, 0.0f);
    t.v1.position = glm::vec4(1.0f, 0.0f, zOffset, 1.0f);
    t.v2.position = glm::vec4(0.0f, 1.0f, zOffset, 0.0f);
    t.v0.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
    t.v1.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
    t.v2.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
    t.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    t.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    t.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    t.materialId = matId;
    return t;
}

bool matricesNearlyEqual(const glm::mat4& a, const glm::mat4& b, float eps = 1e-5f) {
    for (int c = 0; c < 4; ++c) {
        for (int r = 0; r < 4; ++r) {
            if (std::abs(a[c][r] - b[c][r]) > eps) {
                return false;
            }
        }
    }
    return true;
}

uint64_t countInstancedTriangles(const SceneData& scene) {
    uint64_t total = 0;
    for (const auto& inst : scene.instances) {
        check_true(inst.blasIndex < scene.blasRanges.size(), "inst.blasIndex in range");
        total += scene.blasRanges[inst.blasIndex].triangleCount;
    }
    return total;
}

void testSyntheticMixedStaticAndDynamic() {
    SceneData scene;
    for (int m = 0; m < 4; ++m) {
        MaterialGPU mat{};
        mat.albedo = glm::vec4(0.2f * (m + 1), 0.5f, 0.7f, 1.0f);
        mat.alphaMode = ALPHA_MODE_OPAQUE;
        scene.materials.push_back(mat);
    }

    // Prototype 0: 2 triangles, Prototype 1: 4 triangles
    scene.triangles.push_back(makeUnitTri(0, 0.0f));
    scene.triangles.push_back(makeUnitTri(0, 0.1f));
    scene.blasRanges.push_back({ 0u, 2u, 2u });

    for (int i = 0; i < 4; ++i) {
        scene.triangles.push_back(makeUnitTri(1, 0.1f * i));
    }
    scene.blasRanges.push_back({ 2u, 4u, 4u });

    auto pushInst = [&](uint32_t blasIdx, const glm::mat4& xform, uint32_t matOffset) -> uint32_t {
        uint32_t idx = static_cast<uint32_t>(scene.instances.size());
        scene.instances.push_back({ blasIdx, xform, idx });
        InstanceGPU gpu{};
        gpu.firstTriangle = scene.blasRanges[blasIdx].firstTriangle;
        gpu.numOpaqueTriangles = scene.blasRanges[blasIdx].numOpaqueTriangles;
        gpu.materialOffset = matOffset;
        gpu.flags = 0u;
        gpu.transform = xform;
        gpu.invTransform = xform;
        scene.instanceData.push_back(gpu);
        return idx;
    };

    // 48 static instances clustered into 4 tight groups
    for (int i = 0; i < 48; ++i) {
        float gx = static_cast<float>((i / 12) % 2) * 50.0f;
        float gz = static_cast<float>((i / 12) / 2) * 50.0f;
        glm::mat4 xf = glm::translate(glm::mat4(1.0f), glm::vec3(gx + (i % 3) * 0.2f, 0.0f, gz + ((i / 3) % 4) * 0.2f));
        pushInst(static_cast<uint32_t>(i % 2), xf, static_cast<uint32_t>(i % 3));
    }

    // 4 animated instances + 1 coaster cart instance interspersed in the same spatial bounds
    struct DynSnapshot {
        glm::mat4 transform;
        uint32_t triCount;
        uint32_t matOffset;
    };
    std::vector<DynSnapshot> animSnapshots;
    for (int a = 0; a < 4; ++a) {
        glm::mat4 xf = glm::translate(glm::mat4(1.0f), glm::vec3(a * 12.0f, 2.0f, a * 8.0f));
        uint32_t matOff = static_cast<uint32_t>(a % 2 + 1);
        uint32_t bIdx = static_cast<uint32_t>(a % 2);
        uint32_t idx = pushInst(bIdx, xf, matOff);
        AnimatedInstance anim{};
        anim.instanceIndex = idx;
        anim.basePosition = glm::vec3(a * 12.0f, 2.0f, a * 8.0f);
        anim.baseTransform = glm::mat4(1.0f);
        scene.animatedInstances.push_back(anim);
        animSnapshots.push_back({ xf, scene.blasRanges[bIdx].triangleCount, matOff });
    }

    glm::mat4 cartXf = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 3.0f, 5.0f));
    uint32_t cartIdx = pushInst(1u, cartXf, 2u);
    scene.coasterRiderCartInst = cartIdx;
    DynSnapshot cartSnapshot{ cartXf, scene.blasRanges[1u].triangleCount, 2u };

    const uint32_t origInstances = static_cast<uint32_t>(scene.instances.size());
    const uint64_t origInstTris = countInstancedTriangles(scene);
    check_true(origInstances == 53u, "synthetic origInstances == 53");

    Config cfg;
    cfg.enable_macro_blas = true;
    cfg.macro_blas_max_tris = 250000;
    cfg.macro_blas_max_prop_tris = 800;
    cfg.macro_blas_target_cluster = 12;

    SceneGeometryPipeline geom(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    geom.clusterInstancesToMacroBlas(scene, cfg);

    check_true(scene.instances.size() < origInstances, "synthetic TLAS instance count shrank");
    check_true(scene.instances.size() == scene.instanceData.size(), "synthetic instanceData size matches instances");
    check_true(countInstancedTriangles(scene) == origInstTris, "synthetic instanced triangle count conserved");

    for (size_t i = 0; i < scene.instances.size(); ++i) {
        const auto& si = scene.instances[i];
        const auto& ig = scene.instanceData[i];
        check_true(si.customIndex == i, "synthetic customIndex == i");
        check_true(si.blasIndex < scene.blasRanges.size(), "synthetic blasIndex valid");
        check_true(ig.firstTriangle == scene.blasRanges[si.blasIndex].firstTriangle, "synthetic firstTriangle matches");
        check_true(matricesNearlyEqual(ig.transform, si.transform), "synthetic instanceData.transform matches");
        check_true(matricesNearlyEqual(ig.invTransform, si.transform), "synthetic instanceData.invTransform matches");
    }

    std::unordered_set<uint32_t> seenDyn;
    for (size_t a = 0; a < scene.animatedInstances.size(); ++a) {
        uint32_t newIdx = scene.animatedInstances[a].instanceIndex;
        check_true(newIdx < scene.instances.size(), "synthetic remapped anim index in range");
        check_true(seenDyn.insert(newIdx).second, "synthetic remapped anim index unique");
        const auto& si = scene.instances[newIdx];
        const auto& ig = scene.instanceData[newIdx];
        check_true(scene.blasRanges[si.blasIndex].triangleCount == animSnapshots[a].triCount, "synthetic anim triCount preserved");
        check_true(ig.materialOffset == animSnapshots[a].matOffset, "synthetic anim materialOffset preserved");
        check_true(matricesNearlyEqual(si.transform, animSnapshots[a].transform), "synthetic anim transform preserved");
    }

    check_true(scene.coasterRiderCartInst < scene.instances.size(), "synthetic coaster cart index in range");
    check_true(seenDyn.insert(scene.coasterRiderCartInst).second, "synthetic coaster cart index unique");
    const auto& cartInst = scene.instances[scene.coasterRiderCartInst];
    const auto& cartGpu = scene.instanceData[scene.coasterRiderCartInst];
    check_true(scene.blasRanges[cartInst.blasIndex].triangleCount == cartSnapshot.triCount, "synthetic cart triCount preserved");
    check_true(cartGpu.materialOffset == cartSnapshot.matOffset, "synthetic cart materialOffset preserved");
    check_true(matricesNearlyEqual(cartInst.transform, cartSnapshot.transform), "synthetic cart transform preserved");

    std::cout << "[PASS] Synthetic mixed static+dynamic Macro-BLAS: "
              << origInstances << " -> " << scene.instances.size() << " TLAS instances ("
              << scene.blasRanges.size() << " BLASes, " << origInstTris << " instanced tris preserved)."
              << std::endl;
}

void testMineshaftMixedStaticAndDynamic() {
    SceneData scene = ProceduralScene::createMineshaftScene();
    check_true(!scene.instances.empty(), "mineshaft instances non-empty");
    check_true(!scene.blasRanges.empty(), "mineshaft blasRanges non-empty");
    check_true(!scene.animatedInstances.empty(), "mineshaft animatedInstances non-empty");
    check_true(scene.coasterRiderCartInst < scene.instances.size(), "mineshaft rider cart valid");
    check_true(scene.coasterLeadCart1Inst < scene.instances.size(), "mineshaft lead cart 1 valid");
    check_true(scene.coasterLeadCart2Inst < scene.instances.size(), "mineshaft lead cart 2 valid");

    const uint32_t origInstances = static_cast<uint32_t>(scene.instances.size());
    const uint32_t origBlases = static_cast<uint32_t>(scene.blasRanges.size());
    const uint64_t origInstTris = countInstancedTriangles(scene);

    std::cout << "[INFO] Mineshaft prototypes (" << origBlases << " BLASes):";
    for (size_t b = 0; b < scene.blasRanges.size(); ++b) {
        std::cout << " [" << b << "]=" << scene.blasRanges[b].triangleCount << "t";
    }
    std::cout << std::endl;

    struct Snap {
        glm::mat4 xform;
        uint32_t triCount;
    };
    auto snapOf = [&](uint32_t idx) -> Snap {
        const auto& si = scene.instances[idx];
        return { si.transform, scene.blasRanges[si.blasIndex].triangleCount };
    };

    std::vector<Snap> animSnaps;
    animSnaps.reserve(scene.animatedInstances.size());
    for (const auto& anim : scene.animatedInstances) {
        animSnaps.push_back(snapOf(anim.instanceIndex));
    }
    Snap riderSnap = snapOf(scene.coasterRiderCartInst);
    Snap lead1Snap = snapOf(scene.coasterLeadCart1Inst);
    Snap lead2Snap = snapOf(scene.coasterLeadCart2Inst);

    Config cfg;
    cfg.enable_macro_blas = true;
    cfg.macro_blas_max_tris = 250000;
    cfg.macro_blas_max_prop_tris = 800;
    cfg.macro_blas_target_cluster = 64;

    SceneGeometryPipeline geom(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    geom.clusterInstancesToMacroBlas(scene, cfg);

    uint32_t numOpaque = 0;
    geom.partitionSceneGeometry(scene, numOpaque);

    check_true(scene.instances.size() < origInstances, "mineshaft TLAS instance count shrank");
    check_true(scene.instances.size() == scene.instanceData.size(), "mineshaft instanceData size matches");
    check_true(scene.meshRanges.size() == scene.blasRanges.size(), "mineshaft meshRanges matches blasRanges");
    check_true(countInstancedTriangles(scene) == origInstTris, "mineshaft instanced triangle count conserved");

    std::unordered_set<uint32_t> dynSet;
    for (size_t a = 0; a < scene.animatedInstances.size(); ++a) {
        uint32_t newIdx = scene.animatedInstances[a].instanceIndex;
        check_true(newIdx < scene.instances.size(), "mineshaft anim index in range");
        check_true(dynSet.insert(newIdx).second, "mineshaft anim index unique");
        const auto& si = scene.instances[newIdx];
        check_true(scene.blasRanges[si.blasIndex].triangleCount == animSnaps[a].triCount, "mineshaft anim triCount preserved");
        check_true(matricesNearlyEqual(si.transform, animSnaps[a].xform), "mineshaft anim transform preserved");
    }

    auto verifyCart = [&](uint32_t newIdx, const Snap& expected) {
        check_true(newIdx < scene.instances.size(), "mineshaft cart index in range");
        check_true(dynSet.insert(newIdx).second, "mineshaft cart index unique");
        const auto& si = scene.instances[newIdx];
        check_true(scene.blasRanges[si.blasIndex].triangleCount == expected.triCount, "mineshaft cart triCount preserved");
        check_true(matricesNearlyEqual(si.transform, expected.xform), "mineshaft cart transform preserved");
    };
    verifyCart(scene.coasterRiderCartInst, riderSnap);
    verifyCart(scene.coasterLeadCart1Inst, lead1Snap);
    verifyCart(scene.coasterLeadCart2Inst, lead2Snap);

    std::cout << "[PASS] Mineshaft static-subset Macro-BLAS (max_prop_tris=800): "
              << origInstances << " -> " << scene.instances.size() << " TLAS instances ("
              << origBlases << " -> " << scene.blasRanges.size() << " BLASes, "
              << dynSet.size() << " dynamic preserved, " << origInstTris << " instanced tris)."
              << std::endl;
}

void testCyberCityMacroBlas() {
    SceneData scene = ProceduralScene::createCyberCityScene();
    const uint32_t origInstances = static_cast<uint32_t>(scene.instances.size());
    const uint64_t origInstTris = countInstancedTriangles(scene);

    Config cfg;
    cfg.enable_macro_blas = true;
    cfg.macro_blas_max_tris = 250000;
    cfg.macro_blas_max_prop_tris = 800;
    cfg.macro_blas_target_cluster = 64;

    SceneGeometryPipeline geom(VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE);
    geom.clusterInstancesToMacroBlas(scene, cfg);

    uint32_t numOpaque = 0;
    geom.partitionSceneGeometry(scene, numOpaque);

    check_true(scene.instances.size() <= origInstances, "cyber-city TLAS instance count non-increasing");
    check_true(scene.instances.size() == scene.instanceData.size(), "cyber-city instanceData size matches");
    check_true(scene.meshRanges.size() == scene.blasRanges.size(), "cyber-city meshRanges matches blasRanges");
    check_true(countInstancedTriangles(scene) == origInstTris, "cyber-city instanced triangle count conserved");

    std::cout << "[PASS] Cyber City SAH Macro-BLAS: "
              << origInstances << " -> " << scene.instances.size() << " TLAS instances ("
              << scene.blasRanges.size() << " BLASes, " << origInstTris << " instanced tris conserved)."
              << std::endl;
}

} // namespace

int main() {
    Logger::setLogLevel(LogLevel::Warn);
    testSyntheticMixedStaticAndDynamic();
    testMineshaftMixedStaticAndDynamic();
    testCyberCityMacroBlas();
    return 0;
}
