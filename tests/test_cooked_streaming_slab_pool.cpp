#include "core/Config.hpp"
#include "core/Logger.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "streaming/CookedBinarySectorSource.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/WorldStreamer.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using namespace pathways;

namespace {

void checkTrue(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

uint32_t probeHardwareVk14Gpus() {
    uint32_t hwGpuCount = 0u;
    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instInfo.pApplicationInfo = &appInfo;
    VkInstance inst = VK_NULL_HANDLE;
    if (vkCreateInstance(&instInfo, nullptr, &inst) == VK_SUCCESS) {
        uint32_t devCount = 0u;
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

std::vector<uint8_t> makeRgba8Pattern(uint32_t w, uint32_t h, uint8_t rBase, uint8_t gBase, uint8_t bBase) {
    std::vector<uint8_t> px(size_t(w) * h * 4u, 255u);
    for (uint32_t y = 0u; y < h; ++y) {
        for (uint32_t x = 0u; x < w; ++x) {
            const size_t idx = (size_t(y) * w + x) * 4u;
            const uint8_t chk = (((x >> 2u) ^ (y >> 2u)) & 1u) ? 40u : 0u;
            px[idx + 0u] = static_cast<uint8_t>(std::min<uint32_t>(255u, rBase + chk));
            px[idx + 1u] = static_cast<uint8_t>(std::min<uint32_t>(255u, gBase + chk));
            px[idx + 2u] = static_cast<uint8_t>(std::min<uint32_t>(255u, bBase + chk));
            px[idx + 3u] = 255u;
        }
    }
    return px;
}

} // namespace

int main() {
    std::cout << "========================================================================" << std::endl;
    std::cout << "  Pathways: Cooked Streaming, BLAS Slab Pool, Mip-Demotion & Indirect TLAS" << std::endl;
    std::cout << "========================================================================" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: CookedBinarySectorSource Round-Trip & FNV-1a Corruption Detection
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] Cooked .pwchunk / .pwmanifest round-trip & checksum validation..." << std::endl;
    {
        const std::filesystem::path testDir =
            std::filesystem::temp_directory_path() / "pathways_test_cooked_unit";
        std::error_code ec;
        std::filesystem::remove_all(testDir, ec);

        ProceduralWorldConfig procCfg{};
        procCfg.sectorSizeMeters = 160.0;
        procCfg.terrainSubdivisions = 16u;
        procCfg.buildingsPerSector = 2u;
        procCfg.foliageClustersPerSector = 6u;
        procCfg.localLightsPerSector = 4u;
        procCfg.useFiniteRadiusLights = true;
        procCfg.enableMeshletClusterLods = true;
        procCfg.enableVirtualizedClusterDags = true;
        procCfg.enablePartitionedCellBvh = true;
        procCfg.enableProxyBvh = true;
        ProceduralWorldGenerator procGen(procCfg);

        CookedWorldCookConfig cookCfg{};
        cookCfg.outputDir = testDir.string();
        cookCfg.centerSector = SectorCoord{ 0, 0 };
        cookCfg.loadRadiusSectors = 1;
        cookCfg.horizonCascadeCount = 2u;
        cookCfg.horizonRingRadiusTiles = 2;
        cookCfg.workerThreads = 4u;
        cookCfg.worldTime = "night";
        cookCfg.lightsPerSector = 4;
        const CookedWorldCookStats cookStats = cookWorldToDirectory(procGen, cookCfg);

        std::cout << "  -> Cooked " << cookStats.sectorsCooked << " LOD0 sectors + "
                  << cookStats.horizonTilesCooked << " horizon tiles ("
                  << (cookStats.uncompressedBytes / (1024.0 * 1024.0)) << " MB -> "
                  << (cookStats.compressedBytes / (1024.0 * 1024.0)) << " MB in "
                  << cookStats.elapsedMs << " ms)" << std::endl;
        checkTrue(cookStats.sectorsCooked >= 9u, "Expected at least 9 LOD0 sectors cooked");
        checkTrue(cookStats.horizonTilesCooked > 0u, "Expected horizon cascade tiles cooked");
        checkTrue(cookStats.compressedBytes < cookStats.uncompressedBytes, "zlib compression should shrink payload size");

        CookedBinarySectorSource cookedSrc(testDir.string(), nullptr);
        checkTrue(cookedSrc.isValid(), "CookedBinarySectorSource manifest must load cleanly");
        checkTrue(cookedSrc.supportsHorizonCascades(), "Cooked manifest must preserve horizon cascade support");
        const CookedWorldMetadata& meta = cookedSrc.metadata();
        checkTrue(meta.hasMetadata, "Cooked manifest must carry world metadata");
        checkTrue(meta.worldTime == "night", "Cooked manifest must preserve worldTime='night'");
        checkTrue(meta.loadRadiusSectors == 1, "Cooked manifest must preserve loadRadiusSectors=1");
        checkTrue(meta.lightsPerSector == 4, "Cooked manifest must preserve lightsPerSector=4");
        checkTrue(meta.horizonCascadeCount == 2u, "Cooked manifest must preserve horizonCascadeCount=2");
        checkTrue(cookedSrc.sharedDagPrototypes().size() == procGen.sharedDagPrototypes().size(),
                  "Cooked shared DAG prototypes count must match");
        checkTrue(cookedSrc.sharedMeshPrototypes().size() == procGen.sharedMeshPrototypes().size(),
                  "Cooked shared mesh prototypes count must match");

        const SectorPayload expectedLod0 = procGen.generateSector(SectorCoord{ 0, 0 });
        const SectorPayload decodedLod0 = cookedSrc.generateSector(SectorCoord{ 0, 0 });
        checkTrue(decodedLod0.meshes.size() == expectedLod0.meshes.size(), "LOD0 mesh count mismatch");
        checkTrue(decodedLod0.instances.size() == expectedLod0.instances.size(), "LOD0 instance count mismatch");
        checkTrue(decodedLod0.inlineDags.size() == expectedLod0.inlineDags.size(), "LOD0 inline DAG count mismatch");
        checkTrue(decodedLod0.lights.size() == expectedLod0.lights.size(), "LOD0 light count mismatch");
        checkTrue(decodedLod0.textures.size() == expectedLod0.textures.size(), "LOD0 texture count mismatch");

        const SectorPayload expectedH1 = procGen.generateHorizonTile(HorizonTileCoord{ 0, 0, 1u });
        const SectorPayload decodedH1 = cookedSrc.generateHorizonTile(HorizonTileCoord{ 0, 0, 1u });
        checkTrue(decodedH1.meshes.size() == expectedH1.meshes.size(), "LOD1 horizon mesh count mismatch");
        checkTrue(decodedH1.instances.size() == expectedH1.instances.size(), "LOD1 horizon instance count mismatch");
        checkTrue(cookedSrc.getStats().chunksLoadedFromDisk == 2u, "Disk chunk read counter should equal 2");

        // Corrupt 1 byte inside compressed payload of s_0_0.pwchunk and verify FNV-1a / zlib detects it
        const std::filesystem::path chunk0Path = testDir / CookedBinarySectorSource::sectorChunkFilename({ 0, 0 });
        {
            std::fstream fs(chunk0Path, std::ios::in | std::ios::out | std::ios::binary);
            checkTrue(fs.is_open(), "Chunk file should open for corruption test");
            fs.seekp(64, std::ios::beg);
            char b = 0;
            fs.read(&b, 1);
            b ^= 0x5A;
            fs.seekp(64, std::ios::beg);
            fs.write(&b, 1);
        }
        (void)cookedSrc.generateSector(SectorCoord{ 0, 0 });
        checkTrue(cookedSrc.getStats().checksumFailures >= 1u, "Corrupted chunk must trigger checksum failure");
        std::filesystem::remove_all(testDir, ec);
    }

    const uint32_t hwGpus = probeHardwareVk14Gpus();
    if (hwGpus == 0u) {
        std::cout << "[INFO] No Vulkan 1.4 hardware GPU found; skipping live GPU subtests." << std::endl;
        return 0;
    }

    Config cfg;
    cfg.headless = true;
    cfg.validation_layers = true;
    cfg.gpu_index = (hwGpus >= 2u) ? 1 : 0;

    VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "CookedStreamingSlabPool Test");
    VkDevice device = vkCtx.getDevice();
    VmaAllocator allocator = vkCtx.getAllocator();
    VkQueue queue = vkCtx.getGraphicsQueue();
    const uint32_t qFamily = vkCtx.getGraphicsQueueFamily();
    DeletionQueue deletionQueue;
    SamplerCache samplerCache(device);
    TransferManager transferMgr(device, allocator, queue, qFamily);

    // -------------------------------------------------------------------------
    // TEST 2: GpuBlasSlabPool Sub-Allocation Reuse & Coalescing
    // -------------------------------------------------------------------------
    std::cout << "[TEST 2] GpuBlasSlabPool coalescing free-list & BLAS slot reuse..." << std::endl;
    {
        AccelerationStructureManager asMgr(device, allocator, queue, qFamily);

        std::vector<glm::vec4> verts;
        std::vector<uint32_t> indices;
        constexpr uint32_t kRings = 12u;
        constexpr uint32_t kSides = 16u;
        for (uint32_t r = 0u; r <= kRings; ++r) {
            for (uint32_t s = 0u; s < kSides; ++s) {
                const float a = static_cast<float>(s) / static_cast<float>(kSides) * 6.2831853f;
                verts.emplace_back(std::cos(a), static_cast<float>(r), std::sin(a), 1.0f);
            }
        }
        for (uint32_t r = 0u; r < kRings; ++r) {
            for (uint32_t s = 0u; s < kSides; ++s) {
                const uint32_t sn = (s + 1u) % kSides;
                indices.push_back(r * kSides + s);
                indices.push_back((r + 1u) * kSides + s);
                indices.push_back((r + 1u) * kSides + sn);
                indices.push_back(r * kSides + s);
                indices.push_back((r + 1u) * kSides + sn);
                indices.push_back(r * kSides + sn);
            }
        }

        Buffer vBuf(allocator, verts.size() * sizeof(glm::vec4),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        vBuf.copyFrom(verts.data(), verts.size() * sizeof(glm::vec4));

        Buffer iBuf(allocator, indices.size() * sizeof(uint32_t),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        iBuf.copyFrom(indices.data(), indices.size() * sizeof(uint32_t));

        ASGeometryInput geom{};
        geom.vertexBufferAddress = vBuf.getDeviceAddress(device);
        geom.indexBufferAddress = iBuf.getDeviceAddress(device);
        geom.vertexCount = static_cast<uint32_t>(verts.size());
        geom.triangleCount = static_cast<uint32_t>(indices.size() / 3u);
        geom.vertexStride = sizeof(glm::vec4);
        geom.isOpaque = true;

        std::vector<std::vector<ASGeometryInput>> batchGeoms(12u, std::vector<ASGeometryInput>{ geom });
        auto blasBatchA = asMgr.buildBLASBatch(batchGeoms);
        auto blasBatchB = asMgr.buildBLASBatch(batchGeoms);
        const BlasSlabPoolStats statsMid = asMgr.getBlasSlabPoolStats();
        checkTrue(statsMid.slabCount == 1u, "Both batches should sub-allocate inside 1 shared slab");
        checkTrue(statsMid.activeLeases == 24u, "24 compacted BLAS leases should be active");

        // Free alternating BLASes out-of-order across Batch A and Batch B
        for (size_t i = 0; i < blasBatchA.size(); i += 2u) {
            blasBatchA[i].reset();
            blasBatchB[i].reset();
        }
        const BlasSlabPoolStats statsAfterFree = asMgr.getBlasSlabPoolStats();
        checkTrue(statsAfterFree.totalFrees == 12u, "Expected 12 leases freed cleanly");
        checkTrue(statsAfterFree.activeLeases == 12u, "Expected 12 leases remaining");

        // Allocate a new batch and verify slab reuse keeps slabCount == 1
        auto blasBatchC = asMgr.buildBLASBatch(batchGeoms);
        const BlasSlabPoolStats statsFinal = asMgr.getBlasSlabPoolStats();
        std::cout << "  -> BLAS Slab Pool: slabs=" << statsFinal.slabCount
                  << ", activeLeases=" << statsFinal.activeLeases
                  << ", subAllocs=" << statsFinal.totalSubAllocs
                  << ", frees=" << statsFinal.totalFrees
                  << ", frag=" << statsFinal.fragmentationPct << "%" << std::endl;
        checkTrue(statsFinal.slabCount == 1u, "Freed slab slots must be reused without extra slab allocation");
        checkTrue(statsFinal.activeLeases == 24u, "Expected 24 active leases after third batch");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Non-Destructive Texture Mip-Demotion Under Hard VRAM Budget
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] DynamicSceneRegistry non-destructive mip-demotion under tight VRAM cap..." << std::endl;
    {
        AccelerationStructureManager asMgr(device, allocator, queue, qFamily);
        std::vector<uint32_t> sharedQueueFamilies;
        sharedQueueFamilies.reserve(3u);
        sharedQueueFamilies.push_back(qFamily);
        if (vkCtx.hasDedicatedAsyncCompute() && vkCtx.getAsyncComputeQueueFamily() != qFamily) {
            sharedQueueFamilies.push_back(vkCtx.getAsyncComputeQueueFamily());
        }

        std::unique_ptr<TransferManager> asyncTransfer;
        if (vkCtx.getTransferQueue() != VK_NULL_HANDLE && vkCtx.getTransferQueueFamily() != qFamily) {
            uint32_t qfCount = 0u;
            vkGetPhysicalDeviceQueueFamilyProperties(vkCtx.getPhysicalDevice(), &qfCount, nullptr);
            std::vector<VkQueueFamilyProperties> qfProps(qfCount);
            if (qfCount > 0u) {
                vkGetPhysicalDeviceQueueFamilyProperties(vkCtx.getPhysicalDevice(), &qfCount, qfProps.data());
            }
            const VkQueueFlags xferFlags = (vkCtx.getTransferQueueFamily() < qfCount)
                ? qfProps[vkCtx.getTransferQueueFamily()].queueFlags
                : VkQueueFlags(VK_QUEUE_TRANSFER_BIT);
            asyncTransfer = std::make_unique<TransferManager>(
                device, allocator, vkCtx.getTransferQueue(), vkCtx.getTransferQueueFamily(),
                TransferManager::DEFAULT_RING_SIZE, xferFlags);
            if (std::find(sharedQueueFamilies.begin(), sharedQueueFamilies.end(), vkCtx.getTransferQueueFamily()) == sharedQueueFamilies.end()) {
                sharedQueueFamilies.push_back(vkCtx.getTransferQueueFamily());
            }
        }

        DynamicSceneServices services{
            .device = device,
            .allocator = allocator,
            .transfer = &transferMgr,
            .asyncTransfer = asyncTransfer.get(),
            .samplers = &samplerCache,
            .asManager = &asMgr,
            .asyncAsManager = nullptr,
            .deletionQueue = &deletionQueue,
            .graphicsQueueFamily = qFamily,
            .bufferSharingQueueFamilies = sharedQueueFamilies
        };
        DynamicSceneRegistry scene(services);

        VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpInfo.queueFamilyIndex = qFamily;
        cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cmdPool = VK_NULL_HANDLE;
        checkTrue(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");
        VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbAlloc.commandPool = cmdPool;
        cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbAlloc.commandBufferCount = 1u;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        checkTrue(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Command buffer allocated");

        uint64_t frameIdx = 1ull;
        auto stepRegistry = [&]() {
            const uint64_t completed = (frameIdx > 2ull) ? (frameIdx - 2ull) : 0ull;
            scene.tickStreaming(completed, frameIdx);
            scene.flushUploads(frameIdx);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0u);
            vkBeginCommandBuffer(cmd, &bi);
            scene.recordStreamingBarriers(cmd, frameIdx);
            vkEndCommandBuffer(cmd);

            VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            sub.commandBufferCount = 1u;
            sub.pCommandBuffers = &cmd;
            checkTrue(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit streaming barrier");
            vkQueueWaitIdle(queue);
            if (asyncTransfer) {
                asyncTransfer->waitIdle();
            }
            deletionQueue.flush(completed);
            frameIdx++;
        };

        const auto lowPx = makeRgba8Pattern(16u, 16u, 60u, 160u, 80u);   // 1 KB each
        const auto hiPx = makeRgba8Pattern(256u, 256u, 80u, 180u, 90u);  // 256 KB each
        std::vector<TextureHandle> texHandles;
        for (uint32_t i = 0u; i < 8u; ++i) {
            TextureHandle th = scene.requestTextureAsync(
                16u, 16u, VK_FORMAT_R8G8B8A8_UNORM, lowPx.data(), lowPx.size(), false, false, 100u, true);
            checkTrue(th.isValid(), "Low-res texture handle valid");
            texHandles.push_back(th);
        }
        for (int k = 0; k < 6; ++k) stepRegistry();

        const VkDeviceSize lowResTotalVram = scene.getTrackedStreamingVramBytes();
        MaterialGPU liveMat{};
        liveMat.albedoTex = scene.getTextureShaderId(texHandles[0]);
        checkTrue(liveMat.albedoTex != 0u, "Referenced texture shader ID must be valid");
        MaterialHandle liveMatHandle = scene.createMaterial(liveMat);
        checkTrue(liveMatHandle.isValid(), "Live material handle must be valid");

        for (uint32_t i = 0u; i < 8u; ++i) {
            scene.touchTexture(texHandles[i], frameIdx + i);
            checkTrue(scene.upgradeTextureAsync(
                texHandles[i], 256u, 256u, VK_FORMAT_R8G8B8A8_UNORM, hiPx.data(), hiPx.size(), false, true, 100u + i),
                "Upgrade request must succeed");
        }
        for (int k = 0; k < 10; ++k) stepRegistry();

        const VkDeviceSize hiResTotalVram = scene.getTrackedStreamingVramBytes();
        checkTrue(hiResTotalVram > lowResTotalVram, "Upgraded 256x256 textures must occupy more VRAM");

        // Enforce a tight budget that retains ~2 hi-res textures + low-res tails, forcing Pass 1 mip-demotion
        StreamingBudgetConfig tight{};
        tight.softVramBudgetBytes = lowResTotalVram + 700ull * 1024ull;
        tight.hardVramBudgetBytes = tight.softVramBudgetBytes + 128ull * 1024ull;
        scene.setStreamingBudget(tight);
        stepRegistry();

        const StreamingStats& s = scene.getStreamingStats();
        std::cout << "  -> Mip-demotion stats: lowVram=" << (lowResTotalVram / 1024.0) << " KB"
                  << ", softCap=" << (tight.softVramBudgetBytes / 1024.0) << " KB"
                  << ", hardCap=" << (tight.hardVramBudgetBytes / 1024.0) << " KB"
                  << ", demoted=" << s.texturesDemotedTotal
                  << ", evicted=" << s.texturesEvictedTotal
                  << ", hiVram=" << (hiResTotalVram / 1024.0) << " KB"
                  << " -> clampedVram=" << (s.trackedTotalVramBytes / 1024.0) << " KB" << std::endl;

        checkTrue(s.texturesDemotedTotal > 0u, "Tight VRAM budget must trigger non-destructive mip-demotion");
        checkTrue(s.texturesEvictedTotal == 0u, "Mip-demotion should reclaim budget before destructive eviction");
        checkTrue(s.trackedTotalVramBytes <= tight.hardVramBudgetBytes, "Tracked VRAM must drop within budget");
        for (TextureHandle th : texHandles) {
            checkTrue(scene.isAlive(th) && scene.isTextureUsable(th),
                      "Every demoted texture must stay alive and usable via lowResFallback");
        }

        // Ultra-tight Pass 2 cap (512B < 1KB 16x16 texture): unreferenced textures evict cleanly while material-referenced texHandles[0] stays alive
        StreamingBudgetConfig ultraTight{};
        ultraTight.softVramBudgetBytes = 512ull;
        ultraTight.hardVramBudgetBytes = 512ull;
        scene.setStreamingBudget(ultraTight);
        stepRegistry();
        const StreamingStats& sPass2 = scene.getStreamingStats();
        checkTrue(sPass2.texturesEvictedTotal == 7u, "All 7 unreferenced textures should be evicted under ultra-tight cap");
        checkTrue(scene.isAlive(texHandles[0]) && scene.isTextureUsable(texHandles[0]),
                  "Material-referenced texture must remain protected from Pass 2 eviction");

        checkTrue(scene.destroyMaterial(liveMatHandle, frameIdx), "Destroying live material must succeed");
        stepRegistry();
        checkTrue(!scene.isAlive(texHandles[0]), "Unreferenced texture should evict after material destruction");
        checkTrue(scene.getStreamingStats().texturesEvictedTotal == 8u, "All 8 textures evicted once unreferenced");

        deletionQueue.flushAll();
        vkDestroyCommandPool(device, cmdPool, nullptr);
    }

    // -------------------------------------------------------------------------
    // TEST 4: Indirect-Ready GPU TLAS Build Range Buffer (VkAccelerationStructureBuildRangeInfoKHR)
    // -------------------------------------------------------------------------
    std::cout << "[TEST 4] Indirect-ready GPU TLAS compaction range buffer verification..." << std::endl;
    {
        AccelerationStructureManager asMgr(device, allocator, queue, qFamily);
        asMgr.setIndirectBuildSupported(vkCtx.hasAsIndirectBuild());

        std::vector<glm::vec4> verts = {
            {-1.0f, -1.0f, 0.0f, 1.0f},
            { 1.0f, -1.0f, 0.0f, 1.0f},
            { 0.0f,  1.0f, 0.0f, 1.0f}
        };
        std::vector<uint32_t> idx = { 0u, 1u, 2u };
        Buffer vBuf(allocator, verts.size() * sizeof(glm::vec4),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        vBuf.copyFrom(verts.data(), verts.size() * sizeof(glm::vec4));
        Buffer iBuf(allocator, idx.size() * sizeof(uint32_t),
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
        iBuf.copyFrom(idx.data(), idx.size() * sizeof(uint32_t));

        ASGeometryInput geom{};
        geom.vertexBufferAddress = vBuf.getDeviceAddress(device);
        geom.indexBufferAddress = iBuf.getDeviceAddress(device);
        geom.vertexCount = 3u;
        geom.triangleCount = 1u;
        geom.vertexStride = sizeof(glm::vec4);
        geom.isOpaque = true;
        auto blas = asMgr.buildBLAS({ geom });

        constexpr uint32_t kTotal = 64u;
        constexpr uint32_t kExpectedActive = 40u;
        std::vector<ASInstanceInput> insts(kTotal);
        for (uint32_t i = 0u; i < kTotal; ++i) {
            insts[i].blasAddress = blas->getDeviceAddress();
            insts[i].transform = glm::translate(glm::mat4(1.0f), glm::vec3(float(i) * 2.0f, 0.0f, 5.0f));
            insts[i].customIndex = i;
            insts[i].mask = (i < kExpectedActive) ? 0xFFu : 0x00u;
        }

        const auto spv = loadSpv("update_tlas_instances.comp.spv");
        checkTrue(!spv.empty(), "update_tlas_instances.comp.spv must exist");

        GpuTlasUpdatePipeline gpuTlas(device, allocator, vkCtx.hasSubgroupSizeControl());
        gpuTlas.setAllowTlasUpdate(false);
        gpuTlas.initBuffers(insts, &asMgr);
        gpuTlas.createPipeline(spv);
        gpuTlas.updateDescriptors();
        for (uint32_t i = 0u; i < kTotal; ++i) {
            ClusterLodCutMetadata meta{};
            meta.enabled = 2u;
            meta.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            meta.selfError = 100.0f;
            gpuTlas.setInstanceClusterLodMeta(i, meta);
            if (i >= kExpectedActive) {
                gpuTlas.setInstanceVisibilityMask(i, 0u);
            }
        }

        auto tlas = asMgr.createTLAS(kTotal, false);
        GpuLodCutParams lodCut{};
        lodCut.enableGpuLodCut = true;
        lodCut.errorThresholdPx = 1.0f;
        lodCut.cameraPos = glm::vec3(0.0f);
        lodCut.projScale = 500.0f;
        lodCut.cameraForward = glm::vec3(0.0f, 0.0f, 1.0f);
        lodCut.frustumCullCos = -2.0f;
        lodCut.compactActiveInstances = true;

        VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpInfo.queueFamilyIndex = qFamily;
        cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cmdPool = VK_NULL_HANDLE;
        checkTrue(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");
        VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbAlloc.commandPool = cmdPool;
        cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbAlloc.commandBufferCount = 1u;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        checkTrue(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Command buffer allocated");

        Buffer rangeReadback(
            allocator, sizeof(VkAccelerationStructureBuildRangeInfoKHR),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        gpuTlas.recordGpuTlasUpdate(cmd, 0u, &asMgr, tlas.get(), false, &lodCut);

        Buffer* cntBuf = gpuTlas.getCounterBuffer();
        checkTrue(cntBuf != nullptr, "Counter buffer must exist");
        VkBufferMemoryBarrier2 rbPre{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2 };
        rbPre.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        rbPre.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        rbPre.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        rbPre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        rbPre.buffer = cntBuf->getBuffer();
        rbPre.offset = gpuTlas.getLastCounterOffset();
        rbPre.size = sizeof(VkAccelerationStructureBuildRangeInfoKHR);
        VkDependencyInfo rbDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        rbDep.bufferMemoryBarrierCount = 1u;
        rbDep.pBufferMemoryBarriers = &rbPre;
        vkCmdPipelineBarrier2(cmd, &rbDep);

        VkBufferCopy cp{ gpuTlas.getLastCounterOffset(), 0ull, sizeof(VkAccelerationStructureBuildRangeInfoKHR) };
        vkCmdCopyBuffer(cmd, cntBuf->getBuffer(), rangeReadback.getBuffer(), 1u, &cp);
        vkEndCommandBuffer(cmd);

        VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
        sub.commandBufferCount = 1u;
        sub.pCommandBuffers = &cmd;
        checkTrue(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit indirect TLAS test");
        vkQueueWaitIdle(queue);

        rangeReadback.invalidate(0ull, sizeof(VkAccelerationStructureBuildRangeInfoKHR));
        VkAccelerationStructureBuildRangeInfoKHR range{};
        std::memcpy(&range, rangeReadback.map(), sizeof(range));

        std::cout << "  -> Indirect TLAS BuildRangeInfo: primitiveCount=" << range.primitiveCount
                  << ", primitiveOffset=" << range.primitiveOffset
                  << ", firstVertex=" << range.firstVertex
                  << ", transformOffset=" << range.transformOffset
                  << " (IndirectAS=" << (vkCtx.hasAsIndirectBuild() ? "HW" : "DualEndFallback") << ")" << std::endl;
        checkTrue(range.primitiveCount == kExpectedActive, "Indirect range primitiveCount must equal active count (40)");
        checkTrue(range.primitiveOffset == 0u && range.firstVertex == 0u && range.transformOffset == 0u,
                  "Indirect range offsets must all be 0");

        vkDestroyCommandPool(device, cmdPool, nullptr);
    }

    // -------------------------------------------------------------------------
    // TEST 5: WorldStreamer Outer-Sector VRAM Eviction Under Tight Budget
    // -------------------------------------------------------------------------
    std::cout << "[TEST 5] WorldStreamer outer-sector eviction under tight VRAM budget..." << std::endl;
    {
        AccelerationStructureManager asMgr(device, allocator, queue, qFamily);
        DynamicSceneServices services{
            .device = device,
            .allocator = allocator,
            .transfer = &transferMgr,
            .asyncTransfer = nullptr,
            .samplers = &samplerCache,
            .asManager = &asMgr,
            .asyncAsManager = nullptr,
            .deletionQueue = &deletionQueue,
            .graphicsQueueFamily = qFamily,
            .bufferSharingQueueFamilies = { qFamily }
        };
        DynamicSceneRegistry scene(services);

        StreamingBudgetConfig uncap{};
        uncap.maxUploadBytesPerFrame = 32ull * 1024ull * 1024ull;
        uncap.maxBlasTrianglesPerFrame = 500'000u;
        uncap.maxBlasBuildsPerFrame = 32u;
        uncap.maxTextureUploadsPerFrame = 32u;
        scene.setStreamingBudget(uncap);

        ProceduralWorldConfig procCfg{};
        procCfg.sectorSizeMeters = 160.0;
        procCfg.terrainSubdivisions = 8u;
        procCfg.buildingsPerSector = 2u;
        procCfg.foliageClustersPerSector = 4u;
        procCfg.localLightsPerSector = 0u;
        procCfg.enableMeshletClusterLods = false;
        procCfg.enableVirtualizedClusterDags = false;
        procCfg.enablePartitionedCellBvh = false;
        procCfg.enableProxyBvh = false;
        ProceduralWorldGenerator procGen(procCfg);

        WorldStreamerConfig wsCfg{};
        wsCfg.loadRadiusSectors = 2;
        wsCfg.unloadRadiusSectors = 3;
        wsCfg.highResTexRadiusSectors = 1;
        wsCfg.horizonCascadeCount = 2u;
        wsCfg.horizonRingRadiusTiles = 2;
        wsCfg.workerThreadCount = 2u;
        wsCfg.maxCompletedSectorsIngestedPerFrame = 8u;
        WorldStreamer streamer(scene, procGen, wsCfg);

        VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        cpInfo.queueFamilyIndex = qFamily;
        cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool cmdPool = VK_NULL_HANDLE;
        checkTrue(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");
        VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbAlloc.commandPool = cmdPool;
        cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbAlloc.commandBufferCount = 1u;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        checkTrue(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Command buffer allocated");

        uint64_t frameIdx = 1ull;
        auto tickFrames = [&](uint32_t count) {
            for (uint32_t i = 0u; i < count; ++i) {
                streamer.update(glm::dvec3(0.0, 20.0, 0.0), frameIdx, 1.0f / 60.0f);
                const uint64_t completed = (frameIdx > 2ull) ? (frameIdx - 2ull) : 0ull;
                scene.tickStreaming(completed, frameIdx);
                scene.flushUploads(frameIdx);

                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cmd, 0u);
                vkBeginCommandBuffer(cmd, &bi);
                scene.recordStreamingBarriers(cmd, frameIdx);
                vkEndCommandBuffer(cmd);
                VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                sub.commandBufferCount = 1u;
                sub.pCommandBuffers = &cmd;
                checkTrue(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit streaming");
                vkQueueWaitIdle(queue);
                deletionQueue.flush(completed);
                frameIdx++;
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        };

        tickFrames(20u);
        const VkDeviceSize peakUnbudgeted = scene.getTrackedStreamingVramBytes();
        const uint32_t beforeSectors = streamer.stats().activeSectors;
        checkTrue(peakUnbudgeted > 0ull && beforeSectors >= 9u, "Expected streaming sectors loaded before budgeting");

        // Enforce a cap slightly below peakUnbudgeted so outer LOD0 sectors must evict cleanly
        StreamingBudgetConfig tight = uncap;
        tight.softVramBudgetBytes = (peakUnbudgeted * 75ull) / 100ull;
        tight.hardVramBudgetBytes = tight.softVramBudgetBytes;
        scene.setStreamingBudget(tight);

        tickFrames(10u);
        const VkDeviceSize clampedVram = scene.getTrackedStreamingVramBytes();
        const StreamingStats& s = scene.getStreamingStats();
        std::cout << "  -> WorldStreamer eviction: unbudgeted=" << (peakUnbudgeted / (1024.0 * 1024.0))
                  << " MB, cap=" << (tight.hardVramBudgetBytes / (1024.0 * 1024.0))
                  << " MB, clamped=" << (clampedVram / (1024.0 * 1024.0))
                  << " MB, activeSectors=" << beforeSectors << " -> " << streamer.stats().activeSectors
                  << ", evictedMesh=" << s.meshesEvictedTotal << ", evictedTex=" << s.texturesEvictedTotal
                  << std::endl;
        checkTrue(clampedVram <= tight.hardVramBudgetBytes, "Tracked VRAM must drop within hard cap after outer eviction");
        checkTrue(s.meshesEvictedTotal > 0ull || s.texturesEvictedTotal > 0ull, "Expected outer-sector resources evicted");
        checkTrue(streamer.stats().activeSectors >= 9u, "Near ring (3x3) must stay resident");

        streamer.shutdown(frameIdx + 4u);
        deletionQueue.flushAll();
        vkDestroyCommandPool(device, cmdPool, nullptr);
    }

    checkTrue(vkCtx.getValidationErrors() == 0u, "Zero Vulkan validation errors expected");
    std::cout << "[PASS] All 5 Cooked Streaming, BLAS Slab Pool, Mip-Demotion, Eviction & Indirect TLAS checks PASSED." << std::endl;
    return 0;
}
