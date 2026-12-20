#include "streaming/TetCageAsset.hpp"
#include "rt/TetCageRuntimePipeline.hpp"
#include "rt/WindSimulationPipeline.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "core/Config.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "rt/AccelerationStructure.hpp"

#include "../../shaders/compute/tet_cage_shared.glsl"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace pathways;

namespace {

void checkTrue(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

std::vector<char> loadSpv(const std::string& name) {
    const std::vector<std::filesystem::path> cands = {
#ifdef SHADER_DIR
        std::filesystem::path(SHADER_DIR) / name,
#endif
        std::filesystem::current_path() / "build" / "linux-release" / "shaders" / name,
        std::filesystem::current_path() / "build" / "linux-release" / "bin" / "shaders" / name,
        std::filesystem::current_path() / "shaders" / name
    };
    for (const auto& p : cands) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
        if (f.is_open()) {
            const size_t sz = static_cast<size_t>(f.tellg());
            std::vector<char> buf(sz);
            f.seekg(0);
            f.read(buf.data(), static_cast<std::streamsize>(sz));
            return buf;
        }
    }
    return {};
}

struct TestMeshData {
    std::vector<glm::vec4> positions;
    std::vector<glm::vec3> normals;
    std::vector<glm::vec4> tangents;
    std::vector<glm::vec2> uvs;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> materialIndices;
};

TestMeshData buildCanopyTestMesh() {
    TestMeshData m{};
    // Build a 3D crown of 12 crossed/tilted foliage cards spanning y in [1.0, 6.0], x/z in [-1.5, 1.5]
    const int layers = 4;
    for (int ly = 0; ly < layers; ++ly) {
        const float y0 = 1.0f + static_cast<float>(ly) * 1.15f;
        const float y1 = y0 + 1.10f;
        for (int c = 0; c < 3; ++c) {
            const float ang = static_cast<float>(c) * 1.04719755f + static_cast<float>(ly) * 0.25f;
            const float dx = std::cos(ang) * 1.35f;
            const float dz = std::sin(ang) * 1.35f;
            const glm::vec3 n = glm::normalize(glm::vec3(-dz, 0.35f, dx));
            const uint32_t base = static_cast<uint32_t>(m.positions.size());

            m.positions.emplace_back(-dx, y0, -dz, 1.0f);
            m.positions.emplace_back( dx, y0,  dz, 1.0f);
            m.positions.emplace_back( dx * 0.85f, y1,  dz * 0.85f, 1.0f);
            m.positions.emplace_back(-dx * 0.85f, y1, -dz * 0.85f, 1.0f);

            for (int k = 0; k < 4; ++k) {
                m.normals.push_back(n);
                m.tangents.emplace_back(dx, 0.0f, dz, 1.0f);
            }
            m.uvs.emplace_back(0.0f, 0.0f);
            m.uvs.emplace_back(1.0f, 0.0f);
            m.uvs.emplace_back(1.0f, 1.0f);
            m.uvs.emplace_back(0.0f, 1.0f);

            m.indices.push_back(base + 0);
            m.indices.push_back(base + 1);
            m.indices.push_back(base + 2);
            m.indices.push_back(base + 0);
            m.indices.push_back(base + 2);
            m.indices.push_back(base + 3);

            m.materialIndices.push_back(0u);
            m.materialIndices.push_back(0u);
        }
    }
    return m;
}

void submitAndWait(VkDevice device, VkQueue queue, VkCommandPool pool, auto&& recordFn) {
    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1u;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    checkTrue(vkAllocateCommandBuffers(device, &allocInfo, &cmd) == VK_SUCCESS, "allocate cmd");

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    checkTrue(vkBeginCommandBuffer(cmd, &beginInfo) == VK_SUCCESS, "begin cmd");
    recordFn(cmd);
    checkTrue(vkEndCommandBuffer(cmd) == VK_SUCCESS, "end cmd");

    VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    submit.commandBufferCount = 1u;
    submit.pCommandBuffers = &cmd;
    checkTrue(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "submit cmd");
    checkTrue(vkQueueWaitIdle(queue) == VK_SUCCESS, "wait queue idle");
    vkFreeCommandBuffers(device, pool, 1u, &cmd);
}

} // namespace

int main() {
    std::cout << "=== WP-1E Hierarchical AMD Tetrahedral Cage Runtime Test ===" << std::endl;

    // -------------------------------------------------------------------------
    // Test 1: CPU Cooker Area Conservation (SingleTet & SubdividedGrid 2x2)
    // -------------------------------------------------------------------------
    const TestMeshData canopy = buildCanopyTestMesh();

    TetCageBuildConfig singleCfg{};
    singleCfg.topology = TetCageTopology::SingleTet;
    const TetCageAsset singleAsset = TetCageCooker::build(
        canopy.positions, canopy.normals, canopy.tangents, canopy.uvs,
        canopy.indices, canopy.materialIndices, singleCfg);
    checkTrue(singleAsset.isValid(), "SingleTet asset must be valid");
    checkTrue(singleAsset.tets.size() == 1u, "SingleTet must produce 1 non-empty tet");
    checkTrue(std::abs(singleAsset.areaConservationRatio() - 1.0f) < 0.01f,
              "SingleTet must conserve surface area within +/-1%");

    TetCageBuildConfig gridCfg{};
    gridCfg.topology = TetCageTopology::SubdividedGrid;
    gridCfg.gridDimX = 2u;
    gridCfg.gridDimZ = 2u;
    const TetCageAsset gridAsset = TetCageCooker::build(
        canopy.positions, canopy.normals, canopy.tangents, canopy.uvs,
        canopy.indices, canopy.materialIndices, gridCfg);
    checkTrue(gridAsset.isValid(), "SubdividedGrid asset must be valid");
    checkTrue(gridAsset.tets.size() >= 6u, "SubdividedGrid 2x2 must produce multiple non-empty tets");
    checkTrue(std::abs(gridAsset.areaConservationRatio() - 1.0f) < 0.01f,
              "SubdividedGrid 2x2 must conserve surface area within +/-1%");
    for (const auto& t : gridAsset.tets) {
        checkTrue(t.restDet > 1e-6f, "Every cooked tet must have positive rest determinant");
    }
    std::cout << "[PASS] Test 1: Cooker area conservation (SingleTet="
              << singleAsset.areaConservationRatio()
              << ", Grid2x2=" << gridAsset.areaConservationRatio()
              << ", tets=" << gridAsset.tets.size() << ")" << std::endl;

    // Test 1b: VoxelGrid3D empty-voxel pruning & watertight ribbon expansion (GPC 2026 / HPG 2026 AMD)
    TetCageBuildConfig voxelCfg = TetCageBuildConfig::forLodLevel(1u, 1.0f / 64.0f);
    const TetCageAsset voxelAsset = TetCageCooker::build(
        canopy.positions, canopy.normals, canopy.tangents, canopy.uvs,
        canopy.indices, canopy.materialIndices, voxelCfg);
    checkTrue(voxelAsset.isValid(), "VoxelGrid3D asset must be valid");
    checkTrue(voxelAsset.topology == TetCageTopology::VoxelGrid3D, "VoxelGrid3D topology preserved");
    checkTrue(voxelAsset.areaConservationRatio() >= 0.99f,
              "Watertight ribbon expansion must not lose surface area (>= 0.99)");
    std::cout << "[PASS] Test 1b: VoxelGrid3D + ribbon expansion (areaRatio="
              << voxelAsset.areaConservationRatio()
              << ", tets=" << voxelAsset.tets.size() << ")" << std::endl;

    // -------------------------------------------------------------------------
    // Vulkan Headless Context + Pipelines Setup
    // -------------------------------------------------------------------------
    Config cfg{};
    cfg.headless = true;
    cfg.validation_layers = true;
    VulkanContext context(cfg, VK_NULL_HANDLE, "TetCage Runtime Test");
    VkDevice device = context.getDevice();
    VmaAllocator allocator = context.getAllocator();
    VkQueue queue = context.getGraphicsQueue();
    const uint32_t queueFamily = context.getGraphicsQueueFamily();

    VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    poolInfo.queueFamilyIndex = queueFamily;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    checkTrue(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "create cmdPool");

    const std::vector<char> windSpv = loadSpv("wind_update.comp.spv");
    const std::vector<char> deformSpv = loadSpv("tet_cage_deform.comp.spv");
    const std::vector<char> emitSpv = loadSpv("tet_cage_emit_instances.comp.spv");
    checkTrue(!windSpv.empty(), "wind_update.comp.spv must load");
    checkTrue(!deformSpv.empty(), "tet_cage_deform.comp.spv must load");
    checkTrue(!emitSpv.empty(), "tet_cage_emit_instances.comp.spv must load");

    WindSimulationPipeline wind(device, allocator, true);
    wind.createPipeline(windSpv);

    TransferManager transfer(device, allocator, queue, queueFamily, 8ull * 1024ull * 1024ull);
    SamplerCache samplerCache(device);
    AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);
    DeletionQueue deletionQueue;

    DynamicSceneServices services{
        .device = device,
        .allocator = allocator,
        .transfer = &transfer,
        .samplers = &samplerCache,
        .asManager = &asMgr,
        .deletionQueue = &deletionQueue,
        .graphicsQueueFamily = queueFamily
    };

    DynamicSceneRegistry registry(services);
    const MaterialHandle defaultMat = registry.createMaterial(MaterialGPU{});

    TetCageRuntimePipeline tetRuntime(device, allocator, &registry, true);
    tetRuntime.createPipelines(deformSpv, emitSpv);

    // -------------------------------------------------------------------------
    // Test 2: Zero-Idle-Cost Guarantee
    // -------------------------------------------------------------------------
    checkTrue(!tetRuntime.isAllocated(), "TetCageRuntime must not allocate before spawn");
    checkTrue(tetRuntime.getAllocatedGpuBytes() == 0u, "TetCageRuntime idle VRAM must be 0 bytes");
    std::cout << "[PASS] Test 2: Zero-idle-cost verified (0 bytes allocated before spawn)" << std::endl;

    // -------------------------------------------------------------------------
    // Register & Spawn SubdividedGrid Asset (with real compacted BLAS per tet)
    // -------------------------------------------------------------------------
    const uint32_t assetId = tetRuntime.registerAsset(gridAsset, defaultMat);
    const glm::mat4 worldXform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, 0.0f, -2.0f));
    TetCageInstanceParams instParams{};
    instParams.stiffness = 0.12f;
    instParams.swayDampLowPx = 0.5f;
    instParams.swayDampHighPx = 2.0f;
    instParams.minDetRatio = 0.20f;
    tetRuntime.spawnInstance(assetId, worldXform, instParams);
    tetRuntime.finalizeBatch();

    checkTrue(tetRuntime.isAllocated(), "TetCageRuntime must allocate after finalizeBatch");
    checkTrue(tetRuntime.getTetCount() == static_cast<uint32_t>(gridAsset.tets.size()), "tetCount matches");
    checkTrue(tetRuntime.getAllocatedGpuBytes() > 0u, "allocated GPU bytes > 0");

    // -------------------------------------------------------------------------
    // Test 3: Far-Camera Sway Damping -> Exact Identity
    // -------------------------------------------------------------------------
    WindStepParams windCfg{};
    windCfg.cameraPos = glm::vec3(0.0f);
    windCfg.ambientWindXZ = glm::vec2(10.0f, 0.0f);
    windCfg.gustAmplitude = 0.0f;
    windCfg.dtSec = 1.0f / 60.0f;

    submitAndWait(device, queue, cmdPool, [&](VkCommandBuffer cmd) {
        for (int s = 0; s < 5; ++s) {
            windCfg.simTimeSec = static_cast<float>(s) * windCfg.dtSec;
            wind.recordStep(cmd, 0u, windCfg);
        }
        TetCageDispatchParams dp{};
        dp.cameraPos = glm::vec3(0.0f, 10.0f, 2000.0f); // far -> swayPx < swayDampLowPx
        dp.projScale = 600.0f;
        dp.frameIndex = 0u;
        dp.windScale = 1.0f;
        dp.emitInstanceGpu = true;
        tetRuntime.recordDeformAndEmit(cmd, wind, dp, registry.getInstanceBuffer(), 0u);
    });

    {
        std::vector<TetCageTetGPU> tetsOut(tetRuntime.getTetCount());
        std::memcpy(tetsOut.data(), tetRuntime.getTetsBuffer()->map(),
                    tetsOut.size() * sizeof(TetCageTetGPU));
        tetRuntime.getTetsBuffer()->unmap();

        for (size_t i = 0; i < tetsOut.size(); ++i) {
            const auto& gt = tetsOut[i];
            const glm::vec3 v0Rest = gridAsset.tets[i].restVertices[0];
            const glm::vec3 expectedWorldV0 = glm::vec3(worldXform * glm::vec4(v0Rest, 1.0f));
            checkTrue(std::abs(gt.curRow0.w - expectedWorldV0.x) < 1e-4f, "Identity X translation");
            checkTrue(std::abs(gt.curRow1.w - expectedWorldV0.y) < 1e-4f, "Identity Y translation");
            checkTrue(std::abs(gt.curRow2.w - expectedWorldV0.z) < 1e-4f, "Identity Z translation");
            checkTrue(std::abs(gt.curRow0.x - 1.0f) < 1e-4f && std::abs(gt.curRow1.y - 1.0f) < 1e-4f &&
                      std::abs(gt.curRow2.z - 1.0f) < 1e-4f, "Identity linear basis");
        }
    }
    std::cout << "[PASS] Test 3: Far-camera screen-space sway damping yields exact identity" << std::endl;

    // -------------------------------------------------------------------------
    // Test 4 & 5: Near-Camera Live Wind Deformation + Dynamic TLAS Build
    // -------------------------------------------------------------------------
    windCfg.ambientWindXZ = glm::vec2(14.0f, 0.0f);
    WindEmitterGPU blast{};
    blast.posRadius = glm::vec4(4.0f, -2.0f, 25.0f, 0.0f);
    blast.dirStrength = glm::vec4(1.0f, 0.0f, 18.0f, 1.0f);
    windCfg.emitters.push_back(blast);

    submitAndWait(device, queue, cmdPool, [&](VkCommandBuffer cmd) {
        for (int s = 0; s < 10; ++s) {
            windCfg.simTimeSec += windCfg.dtSec;
            wind.recordStep(cmd, 0u, windCfg);
        }
        TetCageDispatchParams dp{};
        dp.cameraPos = glm::vec3(4.0f, 3.0f, 12.0f); // near -> full sway
        dp.projScale = 600.0f;
        dp.frameIndex = 1u;
        dp.windScale = 1.2f;
        dp.emitInstanceGpu = true;
        tetRuntime.recordDeformAndEmit(cmd, wind, dp, registry.getInstanceBuffer(), 0u);
        tetRuntime.recordBuildDynamicTlas(cmd);
    });

    {
        uint32_t emittedCount = 0u;
        std::memcpy(&emittedCount, tetRuntime.getCountersBuffer()->map(), sizeof(uint32_t));
        tetRuntime.getCountersBuffer()->unmap();
        checkTrue(emittedCount == tetRuntime.getTetCount(), "All active tets must be emitted via subgroup compaction");
        checkTrue(tetRuntime.getTlas() != VK_NULL_HANDLE, "Dynamic TLAS handle must be created");

        std::vector<TetCageTetGPU> tetsOut(tetRuntime.getTetCount());
        std::memcpy(tetsOut.data(), tetRuntime.getTetsBuffer()->map(),
                    tetsOut.size() * sizeof(TetCageTetGPU));
        tetRuntime.getTetsBuffer()->unmap();

        float maxDx = 0.0f;
        for (size_t i = 0; i < tetsOut.size(); ++i) {
            const auto& gt = tetsOut[i];
            const glm::mat3 curLinear(
                glm::vec3(gt.curRow0.x, gt.curRow1.x, gt.curRow2.x),
                glm::vec3(gt.curRow0.y, gt.curRow1.y, gt.curRow2.y),
                glm::vec3(gt.curRow0.z, gt.curRow1.z, gt.curRow2.z));
            const float det = glm::determinant(curLinear);
            checkTrue(det > instParams.minDetRatio * 0.5f, "Deformed tet linear determinant must stay positive");

            const glm::vec3 v0Rest = gridAsset.tets[i].restVertices[0];
            const glm::vec3 restWorldV0 = glm::vec3(worldXform * glm::vec4(v0Rest, 1.0f));
            // Check deformation at crown height (transforming local crown point)
            const glm::vec3 localCrown(0.0f, 3.0f, 0.0f);
            const glm::vec3 pRest = glm::vec3(worldXform * glm::vec4(v0Rest + localCrown, 1.0f));
            const glm::vec3 pDef(
                gt.curRow0.x * localCrown.x + gt.curRow0.y * localCrown.y + gt.curRow0.z * localCrown.z + gt.curRow0.w,
                gt.curRow1.x * localCrown.x + gt.curRow1.y * localCrown.y + gt.curRow1.z * localCrown.z + gt.curRow1.w,
                gt.curRow2.x * localCrown.x + gt.curRow2.y * localCrown.y + gt.curRow2.z * localCrown.z + gt.curRow2.w);
            maxDx = std::max(maxDx, pDef.x - pRest.x);
            (void)restWorldV0;
        }
        checkTrue(maxDx > 0.02f, "Crown must bend noticeably in +X under +X wind");
        std::cout << "[PASS] Test 4 & 5: Live GPU wind deformation (+X crown delta=" << maxDx
                  << " m, emitted=" << emittedCount << ", TLAS valid)" << std::endl;
    }

    tetRuntime.destroyResources();
    deletionQueue.flush(UINT64_MAX);
    vkDestroyCommandPool(device, cmdPool, nullptr);

    std::cout << "=== ALL WP-1E TESTS PASSED ===" << std::endl;
    return 0;
}
