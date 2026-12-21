#include "rt/SpatialLightGridPipeline.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "scene/LightTree.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "rt/AccelerationStructure.hpp"

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <unordered_set>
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

// Collect all leaf light indices covered by a cascade cell entry (direct leaf or LightTree cluster subtree)
void collectEntryLeaves(uint32_t entry,
                        uint32_t treeDepth,
                        const LightTreeNodeGPU* treeNodes,
                        std::unordered_set<uint32_t>& outLeafLights,
                        uint32_t& outDuplicateCount) {
    if ((entry & SLG_CLUSTER_ENTRY_BIT) == 0u) {
        if (!outLeafLights.insert(entry).second) {
            ++outDuplicateCount;
        }
        return;
    }
    const uint32_t nodeIdx = entry & 0x7FFFFFFFu;
    const uint32_t msb = 31u - static_cast<uint32_t>(std::countl_zero(3u * nodeIdx + 1u));
    const uint32_t d = msb >> 1u;
    const uint32_t remD = (treeDepth > d) ? (treeDepth - d) : 0u;
    const uint32_t idxInLvl = nodeIdx - slgTreeLevelOffsetCpu(d);
    const uint32_t rankBegin = idxInLvl << (2u * remD);
    const uint32_t rankEnd = rankBegin + (1u << (2u * remD));
    const uint32_t leafOff = slgTreeLevelOffsetCpu(treeDepth);
    for (uint32_t r = rankBegin; r < rankEnd; ++r) {
        const LightTreeNodeGPU& ln = treeNodes[leafOff + r];
        if (!ln.isUnused() && ln.isLeaf()) {
            const uint32_t lIdx = ln.lightIndex();
            if (!outLeafLights.insert(lIdx).second) {
                ++outDuplicateCount;
            }
        }
    }
}

} // namespace

int main() {
    std::cout << "=================================================================" << std::endl;
    std::cout << "  Pathways: Testing GPU Log-Morton LightTree & 14-Level Cascades" << std::endl;
    std::cout << "=================================================================" << std::endl;

    checkTrue(sizeof(SpatialLightGridHeader) == 128, "SpatialLightGridHeader size == 128B");
    checkTrue(sizeof(SpatialLightGridCell) == 128, "SpatialLightGridCell size == 128B");
    checkTrue(sizeof(SpatialLightGridBuildPC) == 32, "SpatialLightGridBuildPC size == 32B");
    checkTrue(sizeof(SpatialLightVisFeedbackEntry) == 8, "SpatialLightVisFeedbackEntry size == 8B");
    checkTrue(SLG_CASCADE_COUNT == 14u, "14-level cascade hierarchy active");

    const uint32_t hwGpus = probeHardwareGpus();
    if (hwGpus == 0u) {
        std::cout << "[SKIP] No Vulkan 1.4 hardware GPU detected." << std::endl;
        return 0;
    }

    Config cfg{};
    cfg.headless = true;
    cfg.validation_layers = true;
    cfg.gpu_index = (hwGpus >= 2u) ? 1u : 0u;

    VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "Spatial Light Hierarchy Test");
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
        localHandles.reserve(820);
        // Light index 1: close indoor/near light at (2.5, 50.5, 2.5) within Cascade 0 (1m cells = ±4m XZ, ±2m Y)
        localHandles.push_back(registry.createLightWorld(
            makePointLight(glm::vec3(240.0f, 150.0f, 60.0f), 22.0f),
            glm::dvec3(2.5, 50.5, 2.5)
        ));

        // 511 valley lights spread across ±220 m
        for (uint32_t i = 1u; i < 512u; ++i) {
            const float fx = static_cast<float>((i % 16u)) - 8.0f;
            const float fz = static_cast<float>(((i / 16u) % 16u)) - 8.0f;
            const float fy = static_cast<float>(i / 256u) * 24.0f;
            glm::dvec3 pos(fx * 28.0 + 4.0, 42.0 + fy, fz * 28.0 + 4.0);
            localHandles.push_back(registry.createLightWorld(
                makePointLight(glm::vec3(200.0f, 140.0f, 60.0f), 24.0f), pos
            ));
        }

        // Churn test: 400 transient lights created & destroyed
        std::vector<LightHandle> churnHandles;
        for (uint32_t i = 0u; i < 400u; ++i) {
            churnHandles.push_back(registry.createLightWorld(
                makePointLight(glm::vec3(100.0f), 30.0f), glm::dvec3(20.0, 10.0, 20.0)
            ));
        }

        // Distant alpine ridge beacon at 15,000 m (15 km!) to verify multi-km outer cascade coverage
        const glm::dvec3 farBeaconPos(15000.0, 420.0, -8000.0);
        LightHandle farBeaconHandle = registry.createLightWorld(
            makePointLight(glm::vec3(600.0f, 380.0f, 150.0f), 250.0f),
            farBeaconPos
        );
        localHandles.push_back(farBeaconHandle);

        // Dense 200-light cluster inside a tight 2 m room around (-60, 50, -60) (> 6x 31-slot cell budget!)
        const glm::vec3 denseRoomCenter(-60.0f, 50.0f, -60.0f);
        for (uint32_t i = 0u; i < 200u; ++i) {
            const float ox = static_cast<float>(i % 10u) * 0.18f - 0.9f;
            const float oy = static_cast<float>((i / 10u) % 4u) * 0.25f - 0.4f;
            const float oz = static_cast<float>(i / 40u) * 0.30f - 0.6f;
            localHandles.push_back(registry.createLightWorld(
                makePointLight(glm::vec3(90.0f, 110.0f, 160.0f), 14.0f),
                glm::dvec3(denseRoomCenter) + glm::dvec3(ox, oy, oz)
            ));
        }

        registry.flushUploads(1ull);
        checkTrue(registry.getActiveLightCount() == 1114u, "Expected 1114 active lights before churn");

        for (LightHandle ch : churnHandles) {
            checkTrue(registry.destroyLight(ch, 2ull), "Churn light destroyed");
        }
        registry.flushUploads(2ull);
        checkTrue(registry.getActiveLightCount() == 714u, "Expected 714 active lights after swap-remove churn");
        checkTrue(registry.getLightTreeRebuildCount() == 0ull, "CPU LightTree must NOT be rebuilt in SpatialLightGrid mode");

        // Verify floating-origin rebase shifts packed light positions cleanly without CPU LightTree rebuild
        const glm::dvec3 originShift(512.0, 0.0, -256.0);
        registry.setWorldOrigin(originShift);
        registry.flushUploads(3ull);
        checkTrue(registry.getLightTreeRebuildCount() == 0ull, "Origin rebase must NOT trigger CPU LightTree rebuild");
        const auto& packedRebased = registry.getPackedLights();
        checkTrue(packedRebased.size() == 714u, "Packed lights size remains 714");
        checkTrue(std::abs(packedRebased[1].position.x - (2.5f - 512.0f)) < 1e-3f &&
                  std::abs(packedRebased[1].position.z - (2.5f + 256.0f)) < 1e-3f,
                  "Rebased light position matches worldPosition - m_worldOrigin");

        registry.setWorldOrigin(glm::dvec3(0.0));
        registry.flushUploads(4ull);

        // Locate packed index of our 15 km beacon after swap-remove churn
        uint32_t farBeaconIdx = UINT32_MAX;
        std::unordered_set<uint32_t> expectedDenseRoomIndices;
        const auto& packed = registry.getPackedLights();
        for (uint32_t i = 0u; i < static_cast<uint32_t>(packed.size()); ++i) {
            const glm::vec3 p(packed[i].position);
            if (glm::length(p - glm::vec3(farBeaconPos)) < 1.0f) {
                farBeaconIdx = i;
            }
            if (uint32_t(packed[i].position.w + 0.5f) != LIGHT_DIRECTIONAL &&
                glm::length(p - denseRoomCenter) <= 14.0f) {
                expectedDenseRoomIndices.insert(i);
            }
        }
        checkTrue(farBeaconIdx != UINT32_MAX, "Located 15 km beacon in packed light buffer");
        checkTrue(expectedDenseRoomIndices.size() >= 200u, "At least 200 lights affect dense room center");

        std::cout << "[TEST 2] GPU Log-Morton Sort, Implicit 4-ary LightTree & 14-Level Cluster-Cut..." << std::endl;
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

        Buffer gridReadback(
            allocator, SpatialLightGridPipeline::GRID_BUFFER_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
        Buffer cascReadback(
            allocator, SpatialLightGridPipeline::CASCADE_BUFFER_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
        Buffer treeReadback(
            allocator, SpatialLightGridPipeline::LIGHT_TREE_BUFFER_BYTES,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        const glm::vec3 camPos(0.0f, 50.0f, 0.0f);
        slgPipeline.recordBuild(
            cmd, 0u, registry.getLightBuffer(), registry.getActiveLightCount(),
            camPos, SLG_DEFAULT_CELL_SIZE, true, SLG_CASCADE_BASE_CELL_SIZE, glm::vec2(1024.0f, -512.0f)
        );

        VkBufferCopy copyGrid{ 0ull, 0ull, SpatialLightGridPipeline::GRID_BUFFER_BYTES };
        VkBufferCopy copyCasc{ 0ull, 0ull, SpatialLightGridPipeline::CASCADE_BUFFER_BYTES };
        VkBufferCopy copyTree{ 0ull, 0ull, SpatialLightGridPipeline::LIGHT_TREE_BUFFER_BYTES };
        vkCmdCopyBuffer(cmd, slgPipeline.getGridBuffer(0u)->getBuffer(), gridReadback.getBuffer(), 1u, &copyGrid);
        vkCmdCopyBuffer(cmd, slgPipeline.getCascadeBuffer(0u)->getBuffer(), cascReadback.getBuffer(), 1u, &copyCasc);
        vkCmdCopyBuffer(cmd, slgPipeline.getLightTreeBuffer(0u)->getBuffer(), treeReadback.getBuffer(), 1u, &copyTree);

        vkEndCommandBuffer(cmd);
        VkSubmitInfo submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        submit.commandBufferCount = 1u;
        submit.pCommandBuffers = &cmd;
        checkTrue(vkQueueSubmit(queue, 1u, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "Hierarchy build submitted");
        vkQueueWaitIdle(queue);

        slgPipeline.collectTimestampsForSlot(0u, true);
        gridReadback.invalidate(0ull, SpatialLightGridPipeline::GRID_BUFFER_BYTES);
        cascReadback.invalidate(0ull, SpatialLightGridPipeline::CASCADE_BUFFER_BYTES);
        treeReadback.invalidate(0ull, SpatialLightGridPipeline::LIGHT_TREE_BUFFER_BYTES);

        const auto* hdr = reinterpret_cast<const SpatialLightGridHeader*>(gridReadback.map());
        const auto* lightRanks = reinterpret_cast<const uint32_t*>(
            reinterpret_cast<const uint8_t*>(gridReadback.map()) + sizeof(SpatialLightGridHeader)
        );
        const auto* cascCells = reinterpret_cast<const SpatialLightGridCell*>(cascReadback.map());
        const auto* treeNodes = reinterpret_cast<const LightTreeNodeGPU*>(treeReadback.map());

        const SpatialLightGridMetrics metrics = slgPipeline.getTimingMetrics();
        std::cout << "  -> Metrics: activeLights=" << hdr->statsAndParams.x
                  << ", sortedLocal=" << hdr->gridDimsAndGlobalCount.z
                  << ", globalLights=" << hdr->gridDimsAndGlobalCount.w
                  << ", treeDepth=" << hdr->gridDimsAndGlobalCount.x
                  << ", totalCascadeEntries=" << hdr->statsAndParams.z
                  << ", clusterEntries=" << hdr->pad[2]
                  << ", maxCellOcc=" << hdr->statsAndParams.w
                  << ", overflows=" << hdr->statsAndParams.y
                  << ", gpuBuildMs=" << metrics.buildMeanMs << std::endl;

        checkTrue(hdr->statsAndParams.x == 714u, "Header numLights == 714");
        checkTrue(hdr->gridDimsAndGlobalCount.w == 1u, "Header globalLightCount == 1 (directional sun)");
        checkTrue(hdr->globalLightIndices[0] == 0u, "Global light 0 is directional light index 0");
        checkTrue(hdr->gridDimsAndGlobalCount.z == 713u, "All 713 local lights sorted into LightTree leaves");
        checkTrue(hdr->statsAndParams.y == 0u, "Zero cell overflows across all 3,584 cascade cells");
        checkTrue(hdr->statsAndParams.w <= SLG_MAX_LIGHTS_PER_CELL, "Max cell occupancy <= 31");
        checkTrue(hdr->pad[2] > 0u, "Macro-cluster LightTree entries emitted for dense cells");

        // Verify bijection between lightRank[1..713] and LightTree leaf nodes
        const uint32_t treeDepth = hdr->gridDimsAndGlobalCount.x;
        const uint32_t leafOff = hdr->gridDimsAndGlobalCount.y;
        checkTrue(leafOff == slgTreeLevelOffsetCpu(treeDepth), "Header leafOffset matches slgTreeLevelOffsetCpu");
        checkTrue(!treeNodes[0].isUnused() && treeNodes[0].flux() > 0.0f, "Root LightTree node has positive total flux");

        std::unordered_set<uint32_t> seenRanks;
        for (uint32_t lIdx = 1u; lIdx < 714u; ++lIdx) {
            const uint32_t r = lightRanks[lIdx];
            checkTrue(r < 713u, "Every active local light has valid sorted rank < 713");
            checkTrue(seenRanks.insert(r).second, "Sorted ranks are strictly unique");
            const LightTreeNodeGPU& ln = treeNodes[leafOff + r];
            checkTrue(ln.isSingleLeaf() && ln.lightIndex() == lIdx, "Leaf node points back to exact lightIdx");
        }

        // Verify 1m fine Cascade 0 contains near light 1 at (2.5, 50.5, 2.5) without 15 km beacon leak
        uint32_t lvlNear = 99u;
        const uint32_t cellNear = computeSpatialLightCascadeCellCpu(
            glm::vec3(2.5f, 50.5f, 2.5f), camPos, SLG_CASCADE_BASE_CELL_SIZE, &lvlNear
        );
        checkTrue(cellNear != UINT32_MAX && lvlNear == 0u, "2.5m point selects finest 1m Cascade 0");
        std::unordered_set<uint32_t> nearCovered;
        uint32_t nearDups = 0u;
        for (uint32_t s = 0u; s < cascCells[cellNear].count; ++s) {
            collectEntryLeaves(cascCells[cellNear].lightIndices[s], treeDepth, treeNodes, nearCovered, nearDups);
        }
        checkTrue(nearDups == 0u, "Cascade 0 cut entries are mutually disjoint subtrees");
        checkTrue(nearCovered.contains(1u), "Light 1 at (2.5, 50.5, 2.5) covered in Cascade 0");
        checkTrue(!nearCovered.contains(farBeaconIdx), "15 km distant beacon pruned from near Cascade 0");

        // Verify 15 km distant alpine beacon IS covered in outer cascade (no 384m cutoff!)
        uint32_t lvlFar15km = 99u;
        const uint32_t cellFar15km = computeSpatialLightCascadeCellCpu(
            glm::vec3(farBeaconPos), camPos, SLG_CASCADE_BASE_CELL_SIZE, &lvlFar15km
        );
        checkTrue(cellFar15km != UINT32_MAX && lvlFar15km >= 11u && lvlFar15km < SLG_CASCADE_COUNT,
                  "15 km point resolves inside outer 14-level cascade");
        std::unordered_set<uint32_t> farCovered;
        uint32_t farDups = 0u;
        for (uint32_t s = 0u; s < cascCells[cellFar15km].count; ++s) {
            collectEntryLeaves(cascCells[cellFar15km].lightIndices[s], treeDepth, treeNodes, farCovered, farDups);
        }
        checkTrue(farDups == 0u, "Outer 15 km cascade cut entries are mutually disjoint");
        checkTrue(farCovered.contains(farBeaconIdx), "15 km alpine beacon is covered by outer cascade cut!");

        // [TEST 3] Dense 200-light room Partition-of-Unity & Zero-Overflow Macro-Clustering
        std::cout << "[TEST 3] Dense 200-Light Cluster Zero-Overflow Cut & Disjoint Partition Check..." << std::endl;
        uint32_t lvlDense = 99u;
        const uint32_t cellDense = computeSpatialLightCascadeCellCpu(
            denseRoomCenter, camPos, SLG_CASCADE_BASE_CELL_SIZE, &lvlDense
        );
        checkTrue(cellDense != UINT32_MAX, "Dense room resolves to valid cascade cell");
        checkTrue(cascCells[cellDense].count > 0u && cascCells[cellDense].count <= SLG_MAX_LIGHTS_PER_CELL,
                  "Dense 200-light cell fits within <= 31 cut slots");

        std::unordered_set<uint32_t> denseCovered;
        uint32_t denseDups = 0u;
        uint32_t denseClusterSlots = 0u;
        for (uint32_t s = 0u; s < cascCells[cellDense].count; ++s) {
            const uint32_t entry = cascCells[cellDense].lightIndices[s];
            if ((entry & SLG_CLUSTER_ENTRY_BIT) != 0u) {
                ++denseClusterSlots;
            }
            collectEntryLeaves(entry, treeDepth, treeNodes, denseCovered, denseDups);
        }
        checkTrue(denseClusterSlots > 0u, "Dense 200-light cell emits LightTree macro-clusters instead of dropping lights");
        checkTrue(denseDups == 0u, "Dense 200-light cell cut entries form a strictly disjoint tree cut (exact MIS)");
        for (uint32_t expectedIdx : expectedDenseRoomIndices) {
            checkTrue(denseCovered.contains(expectedIdx), "Every one of the 200 dense lights is covered with zero drops!");
        }

        // [TEST 4] Visibility Feedback Bayesian Prior & Double-Banked Snapshot Invariants
        std::cout << "[TEST 4] World-Hashed Double-Banked Visibility Feedback..." << std::endl;
        checkTrue(std::abs(evalSpatialLightVisWeightCpu(0u, 0u) - 1.0f) < 1e-5f, "Unseen light has prior weight 1.0");
        checkTrue(evalSpatialLightVisWeightCpu(100u, 0u) <= 0.101f, "Fully shadowed light clamped to floor 0.10");
        checkTrue(evalSpatialLightVisWeightCpu(100u, 95u) > evalSpatialLightVisWeightCpu(100u, 10u),
                  "Visible light strictly outweighs occluded light");
        const uint32_t hA = computeSpatialLightVisHashCpu(glm::vec3(1026.5f, 50.5f, -509.5f), 0u, 1.0f, 1u);
        checkTrue(hA < SLG_VIS_HASH_ENTRIES, "World visibility feedback hash in bounds");

        vkDestroyCommandPool(device, cmdPool, nullptr);
        deletionQueue.flushAll();
    }

    checkTrue(vkCtx.getValidationErrors() == 0u, "Zero Vulkan validation errors");
    std::cout << "[PASS] All GPU Log-Morton LightTree & 14-Level Cascade tests passed with 0 validation errors." << std::endl;
    return 0;
}
