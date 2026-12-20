#include "rt/SpatialLightGridPipeline.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "rt/AccelerationStructure.hpp"

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cmath>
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

uint32_t probeHardwareGpus() {
    uint32_t hwGpuCount = 0;
    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instInfo.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&instInfo, nullptr, &inst) == VK_SUCCESS) {
        uint32_t devCount = 0;
        vkEnumeratePhysicalDevices(inst, &devCount, nullptr);
        std::vector<VkPhysicalDevice> devs(devCount);
        vkEnumeratePhysicalDevices(inst, &devCount, devs.data());
        for (VkPhysicalDevice pd : devs) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && props.apiVersion >= VK_API_VERSION_1_4) {
                ++hwGpuCount;
            }
        }
        vkDestroyInstance(inst, nullptr);
    }
    return hwGpuCount;
}

LightGPU makePointLight(const glm::vec3& emission, float effectiveRadius, float softRadius = 0.6f) {
    LightGPU lg{};
    lg.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_SPOT));
    lg.emission = glm::vec4(emission, 0.0f);
    lg.u = glm::vec4(1.0f, 0.0f, 0.0f, -1.0f);
    lg.v = glm::vec4(0.0f, 0.0f, 1.0f, -1.0f);
    lg.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
    lg.pad1 = glm::vec4(effectiveRadius, softRadius, 0.0f, 0.0f);
    return lg;
}

} // namespace

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Testing Spatial Light Grid & O(1) Streaming" << std::endl;
    std::cout << "==========================================================" << std::endl;

    checkTrue(sizeof(SpatialLightGridHeader) == 128, "SpatialLightGridHeader size == 128B");
    checkTrue(sizeof(SpatialLightGridCell) == 128, "SpatialLightGridCell size == 128B");
    checkTrue(sizeof(SpatialLightGridBuildPC) == 32, "SpatialLightGridBuildPC size == 32B");

    const uint32_t hwGpus = probeHardwareGpus();
    if (hwGpus == 0u) {
        std::cout << "[SKIP] No Vulkan 1.4 hardware GPU detected." << std::endl;
        return 0;
    }

    Config cfg{};
    cfg.headless = true;
    cfg.validation_layers = true;
    cfg.gpu_index = (hwGpus >= 2u) ? 1u : 0u;

    VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "Spatial Light Grid Test");
    VkDevice device = vkCtx.getDevice();
    VmaAllocator allocator = vkCtx.getAllocator();
    VkQueue queue = vkCtx.getGraphicsQueue();
    const uint32_t queueFamily = vkCtx.getGraphicsQueueFamily();

    {
        TransferManager transfer(device, allocator, queue, queueFamily);
        SamplerCache samplers(device);
        AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);
        DeletionQueue deletionQueue;

        DynamicSceneServices services{};
        services.device = device;
        services.allocator = allocator;
        services.transfer = &transfer;
        services.samplers = &samplers;
        services.asManager = &asMgr;
        services.deletionQueue = &deletionQueue;
        services.graphicsQueueFamily = queueFamily;

        DynamicSceneRegistry registry(services);
        registry.setSpatialLightGridMode(true);

        std::cout << "[TEST 1] Zero-Stall Incremental Light Table & Origin Rebase..." << std::endl;
        LightGPU dirLight{};
        dirLight.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        dirLight.emission = glm::vec4(0.35f, 0.45f, 0.65f, 1.0f);
        dirLight.normal = glm::normalize(glm::vec4(-0.45f, 0.65f, -0.60f, 0.0f));
        LightHandle dirHandle = registry.createLight(dirLight);
        checkTrue(dirHandle.isValid(), "Directional light created");

        std::vector<LightHandle> localHandles;
        localHandles.reserve(612);
        // Cluster of 512 local finite-radius lights near origin + known beacon at (10, 50, 10)
        for (uint32_t i = 0; i < 512u; ++i) {
            const float fx = static_cast<float>((i % 16u)) - 8.0f;
            const float fz = static_cast<float>(((i / 16u) % 16u)) - 8.0f;
            const float fy = static_cast<float>(i / 256u) * 24.0f;
            glm::dvec3 pos(fx * 28.0 + 4.0, 42.0 + fy, fz * 28.0 + 4.0);
            if (i == 0u) {
                pos = glm::dvec3(10.0, 50.0, 10.0);
            }
            LightHandle h = registry.createLightWorld(makePointLight(glm::vec3(240.0f, 150.0f, 60.0f), 22.0f), pos);
            localHandles.push_back(h);
        }
        // Extra 400 lights to destroy right away + 100 distant lights (> 1000 m outside grid)
        std::vector<LightHandle> churnHandles;
        for (uint32_t i = 0; i < 400u; ++i) {
            churnHandles.push_back(registry.createLightWorld(makePointLight(glm::vec3(100.0f), 30.0f), glm::dvec3(20.0, 10.0, 20.0)));
        }
        for (uint32_t i = 0; i < 100u; ++i) {
            localHandles.push_back(registry.createLightWorld(
                makePointLight(glm::vec3(200.0f), 40.0f),
                glm::dvec3(1800.0 + i * 5.0, 40.0, 1800.0)
            ));
        }

        registry.flushUploads(1ull);
        checkTrue(registry.getActiveLightCount() == 1013u, "Expected 1013 active lights before churn");

        for (LightHandle ch : churnHandles) {
            checkTrue(registry.destroyLight(ch, 2ull), "Churn light destroyed");
        }
        registry.flushUploads(2ull);
        checkTrue(registry.getActiveLightCount() == 613u, "Expected 613 active lights after swap-remove churn");
        checkTrue(registry.getLightTreeRebuildCount() == 0ull, "LightTree must NOT be rebuilt in SpatialLightGrid mode");

        // Verify origin rebase shifts packed light positions cleanly without LightTree rebuild
        const glm::dvec3 originShift(500.0, 0.0, -300.0);
        registry.setWorldOrigin(originShift);
        registry.flushUploads(3ull);
        checkTrue(registry.getLightTreeRebuildCount() == 0ull, "Origin rebase must NOT trigger LightTree rebuild");
        // Light 1 in m_packedLights should still be our local light 0 at world (10, 50, 10) -> rel (-490, 50, 310)
        const auto& packed = registry.getPackedLights();
        checkTrue(packed.size() == 613u, "Packed lights size remains 613");
        const glm::vec3 rel0 = glm::vec3(packed[1].position);
        checkTrue(std::abs(rel0.x - (-490.0f)) < 1e-3f && std::abs(rel0.z - 310.0f) < 1e-3f,
                  "Rebased light position matches worldPosition - m_worldOrigin");
        checkTrue(packed[1].sampling.w > 0.0f, "Packed light flux computed in spatial light grid mode");

        // Rebase back to origin for GPU binning test with camera at (0, 50, 0)
        registry.setWorldOrigin(glm::dvec3(0.0));
        registry.flushUploads(4ull);

        std::cout << "[TEST 2] GPU Spatial Light Grid Binning & Overflow Check..." << std::endl;
        std::vector<char> spv = loadSpv("build_light_grid.comp.spv");
        checkTrue(!spv.empty(), "build_light_grid.comp.spv loaded");

        SpatialLightGridPipeline slgPipeline(device, allocator, vkCtx.hasSubgroupSizeControl());
        slgPipeline.setTimestampPeriod(vkCtx.getDeviceProperties().limits.timestampPeriod);
        slgPipeline.createPipeline(spv);

        VkCommandPool cmdPool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpInfo.queueFamilyIndex = queueFamily;
        cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        checkTrue(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

        VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbInfo.commandPool = cmdPool;
        cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbInfo.commandBufferCount = 1u;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        checkTrue(vkAllocateCommandBuffers(device, &cbInfo, &cmd) == VK_SUCCESS, "Command buffer allocated");

        Buffer readbackBuf(
            allocator,
            SpatialLightGridPipeline::GRID_BUFFER_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        const glm::vec3 camPos(0.0f, 50.0f, 0.0f);
        slgPipeline.recordBuild(cmd, 0u, registry.getLightBuffer(), registry.getActiveLightCount(), camPos);

        VkBufferCopy copyFull{ 0ull, 0ull, SpatialLightGridPipeline::GRID_BUFFER_BYTES };
        vkCmdCopyBuffer(cmd, slgPipeline.getGridBuffer(0u)->getBuffer(), readbackBuf.getBuffer(), 1u, &copyFull);

        vkEndCommandBuffer(cmd);
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1u;
        submit.pCommandBuffers = &cmd;
        checkTrue(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "Grid build submitted");
        vkQueueWaitIdle(queue);

        slgPipeline.collectTimestampsForSlot(0u, true);
        readbackBuf.invalidate(0ull, SpatialLightGridPipeline::GRID_BUFFER_BYTES);
        const auto* hdr = reinterpret_cast<const SpatialLightGridHeader*>(readbackBuf.map());
        const auto* cells = reinterpret_cast<const SpatialLightGridCell*>(
            reinterpret_cast<const uint8_t*>(readbackBuf.map()) + sizeof(SpatialLightGridHeader)
        );

        std::cout << "  -> Metrics: activeLights=" << hdr->statsAndParams.x
                  << ", globalLights=" << hdr->gridDimsAndGlobalCount.w
                  << ", totalBinnedEntries=" << hdr->statsAndParams.z
                  << ", maxCellOccupancy=" << hdr->statsAndParams.w
                  << ", overflows=" << hdr->statsAndParams.y << std::endl;

        checkTrue(hdr->statsAndParams.x == 613u, "Header numLights == 613");
        checkTrue(hdr->gridDimsAndGlobalCount.w == 1u, "Header globalLightCount == 1 (directional sun/moon)");
        checkTrue(hdr->globalLightIndices[0] == 0u, "Global light 0 is directional light index 0");
        checkTrue(hdr->statsAndParams.y == 0u, "Zero cell overflows");
        checkTrue(hdr->statsAndParams.z > 0u, "Local lights binned into cells");

        // Locate cell for known test point (10, 50, 10) and confirm light index 1 is present
        const glm::vec3 gridOrigin(hdr->gridOriginAndCellSize);
        const float cellSize = hdr->gridOriginAndCellSize.w;
        const glm::ivec3 tc = glm::ivec3(glm::floor((glm::vec3(10.0f, 50.0f, 10.0f) - gridOrigin) / cellSize));
        checkTrue(tc.x >= 0 && tc.x < static_cast<int>(SLG_GRID_DIM_X) &&
                  tc.y >= 0 && tc.y < static_cast<int>(SLG_GRID_DIM_Y) &&
                  tc.z >= 0 && tc.z < static_cast<int>(SLG_GRID_DIM_Z),
                  "Test point inside grid bounds");
        const uint32_t cellIdx = (static_cast<uint32_t>(tc.z) * SLG_GRID_DIM_Y + static_cast<uint32_t>(tc.y)) * SLG_GRID_DIM_X +
                                 static_cast<uint32_t>(tc.x);
        bool foundLight1 = false;
        const uint32_t cnt = std::min<uint32_t>(cells[cellIdx].count, SLG_MAX_LIGHTS_PER_CELL);
        for (uint32_t i = 0u; i < cnt; ++i) {
            if (cells[cellIdx].lightIndices[i] == 1u) {
                foundLight1 = true;
            }
            // Distant lights are indices 513..612 and must NEVER be inside cells near origin
            checkTrue(cells[cellIdx].lightIndices[i] < 513u, "Distant lights outside grid must not appear in cell");
        }
        checkTrue(foundLight1, "Light 1 at (10, 50, 10) must be present in its cell");

        // Verify distant light indices never appear in ANY cell
        for (uint32_t c = 0u; c < SLG_TOTAL_CELLS; ++c) {
            const uint32_t cCnt = std::min<uint32_t>(cells[c].count, SLG_MAX_LIGHTS_PER_CELL);
            for (uint32_t i = 0u; i < cCnt; ++i) {
                checkTrue(cells[c].lightIndices[i] < 513u, "No distant >1000m light binned into grid");
            }
        }

        // Verify nested camera-centered cascades + visibility feedback helper invariants
        std::cout << "[TEST 3] Nested Light Cascades & Visibility Feedback Weighting..." << std::endl;
        checkTrue(sizeof(SpatialLightVisFeedbackEntry) == 8, "SpatialLightVisFeedbackEntry size == 8B");
        checkTrue(std::abs(evalSpatialLightVisWeightCpu(0u, 0u) - 1.0f) < 1e-5f, "Unseen light has prior weight 1.0");
        checkTrue(evalSpatialLightVisWeightCpu(100u, 0u) <= 0.101f, "Fully shadowed light clamped to floor 0.10");
        checkTrue(evalSpatialLightVisWeightCpu(100u, 95u) > evalSpatialLightVisWeightCpu(100u, 10u),
                  "Visible light strictly outweighs occluded light");

        uint32_t lvlNear = 99u, lvlFar = 99u;
        const uint32_t cellNear = computeSpatialLightCascadeCellCpu(glm::vec3(10.0f, 50.0f, 10.0f), camPos, SLG_CASCADE_BASE_CELL_SIZE, &lvlNear);
        const uint32_t cellFar = computeSpatialLightCascadeCellCpu(glm::vec3(400.0f, 50.0f, 0.0f), camPos, SLG_CASCADE_BASE_CELL_SIZE, &lvlFar);
        checkTrue(cellNear != UINT32_MAX && lvlNear == 0u, "Near point selects finest cascade 0");
        checkTrue(cellFar != UINT32_MAX && lvlFar > lvlNear, "Far point selects coarser cascade");

        Buffer cascReadbackBuf(
            allocator,
            SpatialLightGridPipeline::CASCADE_BUFFER_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &beginInfo);
        slgPipeline.recordBuild(cmd, 0u, registry.getLightBuffer(), registry.getActiveLightCount(), camPos, SLG_DEFAULT_CELL_SIZE, true, SLG_CASCADE_BASE_CELL_SIZE);
        VkBufferCopy copyCasc{ 0ull, 0ull, SpatialLightGridPipeline::CASCADE_BUFFER_BYTES };
        vkCmdCopyBuffer(cmd, slgPipeline.getCascadeBuffer(0u)->getBuffer(), cascReadbackBuf.getBuffer(), 1u, &copyCasc);
        vkEndCommandBuffer(cmd);
        checkTrue(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "Cascade build submitted");
        vkQueueWaitIdle(queue);
        cascReadbackBuf.invalidate(0ull, SpatialLightGridPipeline::CASCADE_BUFFER_BYTES);
        const auto* cascCells = reinterpret_cast<const SpatialLightGridCell*>(cascReadbackBuf.map());
        bool foundInCascade0 = false;
        const uint32_t ccCnt = std::min<uint32_t>(cascCells[cellNear].count, SLG_MAX_LIGHTS_PER_CELL);
        for (uint32_t i = 0u; i < ccCnt; ++i) {
            if (cascCells[cellNear].lightIndices[i] == 1u) {
                foundInCascade0 = true;
                break;
            }
        }
        checkTrue(foundInCascade0, "Light 1 at (10, 50, 10) must be binned into finest cascade 0");

        vkDestroyCommandPool(device, cmdPool, nullptr);
        deletionQueue.flushAll();
    }

    checkTrue(vkCtx.getValidationErrors() == 0u, "Zero Vulkan validation errors");
    std::cout << "[PASS] SpatialLightGrid tests passed with 0 validation errors." << std::endl;
    return 0;
}
