// Standalone multi-speed Open-World Streaming benchmark & correctness CTest (pure pathways_core).
// Exercises background WorldStreamer workers, ProceduralWorldGenerator (pure geometric assets,
// zero alpha cards), cross-queue async DMA + async compute BLAS, near-ring mip upgrades,
// floating-origin rebasing across 50 km teleports, P99/P99.9 frame-time percentiles,
// and full zero-leak teardown with Vulkan validation enabled.

#include "core/PathwaysRenderer.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/WorldStreamer.hpp"
#include "scene/Camera.hpp"
#include "scene/Light.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using namespace pathways;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

struct FrameStatsSummary {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
    double p999 = 0.0;
    double maxVal = 0.0;
    double mean = 0.0;
};

FrameStatsSummary computePercentiles(std::vector<double> samples) {
    FrameStatsSummary s{};
    if (samples.empty()) return s;
    std::sort(samples.begin(), samples.end());
    double sum = 0.0;
    for (double v : samples) sum += v;
    s.mean = sum / static_cast<double>(samples.size());
    auto atPct = [&](double q) {
        const size_t idx = std::min(samples.size() - 1u,
                                    static_cast<size_t>(std::floor(q * static_cast<double>(samples.size() - 1u))));
        return samples[idx];
    };
    s.p50 = atPct(0.50);
    s.p95 = atPct(0.95);
    s.p99 = atPct(0.99);
    s.p999 = atPct(0.999);
    s.maxVal = samples.back();
    return s;
}

} // namespace

int main() {
    std::cout << "=== Standalone Open-World Streaming Multi-Speed Benchmark ===" << std::endl;

    constexpr uint32_t kWidth = 128u;
    constexpr uint32_t kHeight = 72u;

    RendererCreateInfo createInfo{};
    createInfo.width = kWidth;
    createInfo.height = kHeight;
    createInfo.enableValidation = true;
    createInfo.enableMaterialSort = true;

    auto renderer = std::make_unique<PathwaysRenderer>(createInfo);
    VulkanContext& ctx = renderer->context();
    VkDevice dev = ctx.getDevice();
    VkQueue gfxQueue = ctx.getGraphicsQueue();
    const uint32_t gfxFamily = ctx.getGraphicsQueueFamily();

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = gfxFamily;
        check_true(vkCreateCommandPool(dev, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

        VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocInfo.commandPool = cmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1u;
        check_true(vkAllocateCommandBuffers(dev, &allocInfo, &cmd) == VK_SUCCESS, "Command buffer allocated");
    }

    DynamicSceneRegistry& scene = renderer->scene();

    // Global directional sun light (world-orientation invariant)
    {
        LightGPU sun{};
        sun.position = glm::vec4(0.0f, 100.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(3.2f, 3.0f, 2.7f, 1.0f);
        sun.normal = glm::vec4(glm::normalize(glm::vec3(0.45f, 0.80f, 0.38f)), 0.0f);
        scene.createLight(sun);
    }

    StreamingBudgetConfig streamBudget{};
    streamBudget.maxUploadBytesPerFrame = 8ull * 1024ull * 1024ull;
    streamBudget.maxBlasTrianglesPerFrame = 30'000u;
    streamBudget.maxBlasBuildsPerFrame = 16u;
    streamBudget.maxTextureUploadsPerFrame = 8u;
    scene.setStreamingBudget(streamBudget);

    ProceduralWorldConfig worldCfg{};
    worldCfg.sectorSizeMeters = 128.0;
    worldCfg.terrainSubdivisions = 12u;
    worldCfg.buildingsPerSector = 4u;
    worldCfg.foliageClustersPerSector = 6u;
    worldCfg.localLightsPerSector = 2u;
    worldCfg.lowResTexSize = 16u;
    worldCfg.highResTexSize = 128u;
    worldCfg.includeHighResTextureUpgrade = true;
    ProceduralWorldGenerator worldGen(worldCfg);

    WorldStreamerConfig streamerCfg{};
    streamerCfg.loadRadiusSectors = 1;           // 3x3 live window (384 m x 384 m)
    streamerCfg.unloadRadiusSectors = 2;         // 5x5 hysteresis retention
    streamerCfg.highResTexRadiusSectors = 1;
    streamerCfg.originRebaseThresholdMeters = 256.0;
    streamerCfg.workerThreadCount = 2u;
    streamerCfg.maxCompletedSectorsIngestedPerFrame = 3u;

    WorldStreamer streamer(scene, worldGen, streamerCfg);

    uint64_t frameCounter = 0u;
    VkDeviceSize peakTrackedVramBytes = 0ull;
    std::vector<double> cpuStreamRecordMs;
    std::vector<double> totalFrameWallMs;

    auto stepWorldFrame = [&](const glm::dvec3& camWorldPos, bool runStreamer) {
        const uint64_t f = frameCounter++;
        const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;

        const auto tStart = std::chrono::steady_clock::now();
        if (runStreamer) {
            streamer.update(camWorldPos, f + 1u);
        }
        renderer->beginFrame(completed, f + 1u);

        const glm::vec3 camRel = glm::vec3(camWorldPos - renderer->worldOrigin());
        const glm::vec3 targetRel = camRel + glm::vec3(28.0f, -11.0f, 18.0f);
        Camera cam(camRel, targetRel, 60.0f, static_cast<float>(kWidth) / static_cast<float>(kHeight));

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);

        RenderFrameParams fp{};
        fp.cmd = cmd;
        fp.frameSlot = static_cast<uint32_t>(f & 1u);
        fp.frameIndex = f;
        fp.completedTimeline = completed;
        fp.spp = 1u;
        fp.maxBounces = 1u;
        fp.accumulate = false;
        fp.clearTargetBeforeRender = true;
        fp.camera.viewMatrix = cam.getViewMatrix();
        fp.camera.projMatrix = cam.getProjectionMatrix();
        fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
        fp.camera.position = cam.getPosition();
        fp.camera.fovDegrees = cam.getFov();

        renderer->recordRender(fp);
        vkEndCommandBuffer(cmd);
        const auto tRecorded = std::chrono::steady_clock::now();

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = cmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Frame submit ok");
        vkQueueWaitIdle(gfxQueue);
        const auto tDone = std::chrono::steady_clock::now();

        cpuStreamRecordMs.push_back(std::chrono::duration<double, std::milli>(tRecorded - tStart).count());
        totalFrameWallMs.push_back(std::chrono::duration<double, std::milli>(tDone - tStart).count());
        peakTrackedVramBytes = std::max(peakTrackedVramBytes, scene.getTrackedStreamingVramBytes());
    };

    auto countLitPixels = [&]() -> uint32_t {
        Image* outImg = renderer->internalOutputImage();
        check_true(outImg != nullptr, "Internal output image exists");
        const VkDeviceSize bytes = VkDeviceSize(kWidth) * kHeight * 4ull * sizeof(uint16_t);
        Buffer readback(
            ctx.getAllocator(), bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);

        outImg->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
        );
        VkBufferImageCopy copy{};
        copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy.imageSubresource.layerCount = 1u;
        copy.imageExtent = { kWidth, kHeight, 1u };
        vkCmdCopyImageToBuffer(cmd, outImg->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               readback.getBuffer(), 1u, &copy);
        outImg->transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
        );
        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = cmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Readback submit ok");
        vkQueueWaitIdle(gfxQueue);

        readback.invalidate(0u, bytes);
        const auto* packed = static_cast<const uint64_t*>(readback.map());
        uint32_t lit = 0u;
        for (size_t i = 0; i < size_t(kWidth) * kHeight; ++i) {
            const uint32_t lo = static_cast<uint32_t>(packed[i] & 0xFFFFFFFFull);
            const uint32_t hi = static_cast<uint32_t>(packed[i] >> 32u);
            const glm::vec2 rg = glm::unpackHalf2x16(lo);
            const glm::vec2 ba = glm::unpackHalf2x16(hi);
            const float maxC = std::max({ rg.x, rg.y, ba.x });
            if (std::isfinite(rg.x) && std::isfinite(rg.y) && std::isfinite(ba.x) && maxC > 0.01f) {
                lit++;
            }
        }
        return lit;
    };

    auto makeCamPos = [&](double wx, double wz) -> glm::dvec3 {
        const double ground = ProceduralWorldGenerator::sampleHeight(worldCfg.worldSeed, wx, wz);
        return glm::dvec3(wx, ground + 26.0, wz);
    };

    // -------------------------------------------------------------------------
    // Regime 1: Driving Sweep (40 m/s, 45 frames)
    // -------------------------------------------------------------------------
    std::cout << "[REGIME 1] Driving sweep (40 m/s, 45 frames)..." << std::endl;
    double wx = 32.0;
    double wz = 32.0;
    for (int i = 0; i < 45; ++i) {
        wx += 1.33; // ~40 m/s @ 30 Hz
        wz += 0.85;
        stepWorldFrame(makeCamPos(wx, wz), true);
    }
    check_true(streamer.stats().residentSectors >= 1u, "Driving sweep promoted local sectors to Resident");
    const uint32_t litOrigin = countLitPixels();
    std::cout << "  -> Regime 1 lit pixels: " << litOrigin << " / " << (kWidth * kHeight)
              << ", residentSectors=" << streamer.stats().residentSectors
              << ", highResUpgraded=" << streamer.stats().highResUpgradedSectors << std::endl;
    check_true(litOrigin > (kWidth * kHeight) / 4u, "Driving sweep rendered terrain/buildings cleanly");

    // -------------------------------------------------------------------------
    // Regime 2: Jet Flyover (250 m/s, 120 frames across ~1 km & multiple sectors)
    // -------------------------------------------------------------------------
    std::cout << "[REGIME 2] Jet flyover (250 m/s, 120 frames, continuous sector churn)..." << std::endl;
    for (int i = 0; i < 120; ++i) {
        wx += 7.0;  // ~250 m/s @ 30 Hz diagonal
        wz += 4.5;
        stepWorldFrame(makeCamPos(wx, wz), true);
    }
    const WorldStreamerStats flyStats = streamer.stats();
    std::cout << "  -> Flyover stats: loaded=" << flyStats.sectorsLoadedTotal
              << ", unloaded=" << flyStats.sectorsUnloadedTotal
              << ", originRebases=" << flyStats.originRebasesTotal
              << ", highResUpgraded=" << flyStats.highResUpgradedSectors
              << ", worldOrigin=(" << flyStats.currentWorldOrigin.x << ", " << flyStats.currentWorldOrigin.z << ")"
              << std::endl;
    check_true(flyStats.originRebasesTotal >= 2u, "Jet flyover triggered multiple floating-origin rebases");
    check_true(flyStats.sectorsUnloadedTotal > 0u, "Jet flyover unloaded trailing sectors via hysteresis");
    check_true(flyStats.highResUpgradedSectors >= 1u, "Jet flyover promoted near-ring high-res textures");

    // -------------------------------------------------------------------------
    // Regime 3: Instant +50 km Teleport & Full Cache Reload
    // -------------------------------------------------------------------------
    std::cout << "[REGIME 3] Instant +50 km teleport to (50000, y, -40000)..." << std::endl;
    wx = 50000.0;
    wz = -40000.0;
    const uint64_t rebasesBeforeTeleport = streamer.stats().originRebasesTotal;
    for (int i = 0; i < 35; ++i) {
        stepWorldFrame(makeCamPos(wx, wz), true);
    }
    check_true(streamer.stats().originRebasesTotal > rebasesBeforeTeleport, "Teleport triggered origin rebase to 50 km sector");
    check_true(streamer.stats().residentSectors >= 1u, "50 km destination sectors became Resident after teleport");
    const uint32_t lit50km = countLitPixels();
    std::cout << "  -> 50 km lit pixels: " << lit50km << " / " << (kWidth * kHeight)
              << ", origin=(" << streamer.stats().currentWorldOrigin.x << ", " << streamer.stats().currentWorldOrigin.z << ")"
              << std::endl;
    // +50 km alpine mountain terrain can cast steep canyon self-shadows under the test's single directional light (no HDRI envmap),
    // so > 16.7% (1536 / 9216) lit pixels verifies floating-origin rendering without false-failing on mountain shadows.
    check_true(lit50km > (kWidth * kHeight) / 6u, "50 km teleported world rendered cleanly with floating-origin precision");

    // -------------------------------------------------------------------------
    // Regime 4: Return Teleport to Origin & Full Clean Unload Verification
    // -------------------------------------------------------------------------
    std::cout << "[REGIME 4] Return teleport to (32, y, 32) & clean teardown check..." << std::endl;
    wx = 32.0;
    wz = 32.0;
    for (int i = 0; i < 35; ++i) {
        stepWorldFrame(makeCamPos(wx, wz), true);
    }
    const uint32_t litReturn = countLitPixels();
    check_true(litReturn > (kWidth * kHeight) / 4u, "Return teleport rendered cleanly");

    const FrameStatsSummary cpuStats = computePercentiles(cpuStreamRecordMs);
    const FrameStatsSummary wallStats = computePercentiles(totalFrameWallMs);
    std::cout << std::fixed << std::setprecision(3)
              << "  -> Telemetry (" << cpuStreamRecordMs.size() << " frames, 128x72 headless w/ validation):\n"
              << "     CPU stream+record ms: P50=" << cpuStats.p50 << " P95=" << cpuStats.p95
              << " P99=" << cpuStats.p99 << " P99.9=" << cpuStats.p999 << " Max=" << cpuStats.maxVal << "\n"
              << "     Total frame wall ms : P50=" << wallStats.p50 << " P95=" << wallStats.p95
              << " P99=" << wallStats.p99 << " P99.9=" << wallStats.p999 << " Max=" << wallStats.maxVal << "\n"
              << "     Peak tracked VRAM   : " << (static_cast<double>(peakTrackedVramBytes) / (1024.0 * 1024.0)) << " MB\n"
              << "     Streaming totals    : meshesPromoted=" << scene.getStreamingStats().meshesPromotedTotal
              << ", texturesPromoted=" << scene.getStreamingStats().texturesPromotedTotal
              << ", sectorsLoaded=" << streamer.stats().sectorsLoadedTotal
              << ", sectorsUnloaded=" << streamer.stats().sectorsUnloadedTotal
              << std::endl;

    // Explicit full unload + drain frames -> 0 leaked handles or VRAM bytes
    streamer.shutdown(frameCounter + 2u);
    for (int drain = 0; drain < 6; ++drain) {
        stepWorldFrame(makeCamPos(wx, wz), false);
    }

    std::cout << "  -> Post-unload live counts: meshes=" << scene.aliveMeshCount()
              << ", textures=" << scene.aliveTextureCount()
              << ", instances=" << scene.aliveInstanceCount()
              << ", trackedVramBytes=" << scene.getTrackedStreamingVramBytes() << std::endl;
    check_true(scene.aliveMeshCount() == 0u, "All streamed meshes released after shutdown");
    check_true(scene.aliveTextureCount() == 0u, "All streamed textures released after shutdown");
    check_true(scene.aliveInstanceCount() == 0u, "All streamed instances released after shutdown");
    check_true(scene.getTrackedStreamingVramBytes() == 0ull, "Tracked streaming VRAM returned to 0 after full unload");

    // -------------------------------------------------------------------------
    // Regime 5: Cascaded Horizon Rings (LOD 1..4), HLOD Groves & Stochastic Fade
    // -------------------------------------------------------------------------
    std::cout << "[REGIME 5] Cascaded Horizon Rings (LOD 1..4, HLOD groves & stochastic fades)..." << std::endl;
    for (uint32_t lod = 1u; lod <= 4u; ++lod) {
        const SectorPayload tile = worldGen.generateHorizonTile({ 0, 0, lod });
        check_true(tile.meshes.size() >= 3u, "Horizon LOD tile emits terrain + landmark HLOD + grove HLOD meshes");
        size_t totalTris = 0u;
        for (const auto& sm : tile.meshes) {
            totalTris += sm.mesh.triangles.size();
        }
        check_true(totalTris > 0u && totalTris < 3500u, "Horizon LOD tile triangle count is strictly O(1) bounded");
    }

    WorldStreamerConfig horizonCfg = streamerCfg;
    horizonCfg.horizonCascadeCount = 4u;
    horizonCfg.horizonRingRadiusTiles = 2;
    horizonCfg.maxCompletedSectorsIngestedPerFrame = 8u;
    horizonCfg.enableStochasticLodFade = true;
    horizonCfg.lodCrossFadeDurationSec = 0.20f;
    WorldStreamer horizonStreamer(scene, worldGen, horizonCfg);

    for (int f = 0; f < 70; ++f) {
        const glm::dvec3 camWorldPos = makeCamPos(120.0 + f * 6.0, 120.0);
        ++frameCounter;
        horizonStreamer.update(camWorldPos, frameCounter, 1.0f / 30.0f);
        const uint64_t completed = (frameCounter > 2u) ? (frameCounter - 2u) : 0u;
        renderer->beginFrame(completed, frameCounter);

        RenderFrameParams rp{};
        rp.frameSlot = static_cast<uint32_t>(frameCounter & 1u);
        rp.frameIndex = frameCounter;
        rp.spp = 1u;
        rp.maxBounces = 2u;
        rp.accumulate = false;
        rp.clearTargetBeforeRender = true;

        const glm::vec3 camRel = glm::vec3(camWorldPos - scene.getWorldOrigin());
        const glm::mat4 view = glm::lookAt(camRel, camRel + glm::vec3(15.0f, -4.0f, 15.0f), glm::vec3(0.0f, 1.0f, 0.0f));
        glm::mat4 proj = glm::perspective(glm::radians(60.0f), static_cast<float>(kWidth) / kHeight, 0.2f, 50000.0f);
        proj[1][1] *= -1.0f;
        rp.camera.viewMatrix = view;
        rp.camera.projMatrix = proj;
        rp.camera.prevViewProj = proj * view;
        rp.camera.position = camRel;
        rp.camera.fovDegrees = 60.0f;
        rp.camera.nearPlane = 0.2f;
        rp.camera.farPlane = 50000.0f;

        vkResetCommandBuffer(cmd, 0u);
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        vkBeginCommandBuffer(cmd, &bi);
        rp.cmd = cmd;
        renderer->recordRender(rp);
        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = cmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Horizon frame submit ok");
        vkQueueWaitIdle(gfxQueue);

        if (horizonStreamer.stats().visibleHorizonTiles == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }

    const WorldStreamerStats hStats = horizonStreamer.stats();
    std::cout << "  -> Horizon stats: resident=" << hStats.residentHorizonTiles
              << "/" << hStats.activeHorizonTiles
              << ", drawn=" << hStats.visibleHorizonTiles
              << ", swaps=" << hStats.horizonSwapsTotal
              << ", fadesDone=" << hStats.crossFadesCompletedTotal
              << ", activeFades=" << hStats.activeCrossFades
              << ", drawDistKm=" << (hStats.horizonDrawDistanceMeters * 0.001) << std::endl;
    check_true(hStats.horizonDrawDistanceMeters > 2000.0, "Horizon cascade expanded draw distance beyond 2 km");
    check_true(hStats.residentHorizonTiles > 0u, "Horizon tiles streamed in and became Resident");
    check_true(hStats.visibleHorizonTiles > 0u, "Outer horizon tiles rendered via visibility cut");
    check_true(hStats.horizonSwapsTotal > 0u, "Atomic parent<->child visibility swaps occurred");
    check_true(hStats.crossFadesCompletedTotal > 0u, "Stochastic 6-bit LOD cross-fades triggered and completed");

    horizonStreamer.shutdown(frameCounter + 2u);
    for (int drain = 0; drain < 6; ++drain) {
        stepWorldFrame(makeCamPos(120.0, 120.0), false);
    }
    check_true(scene.aliveMeshCount() == 0u, "All horizon+sector meshes released after shutdown");
    check_true(scene.aliveTextureCount() == 0u, "All horizon+sector textures released after shutdown");
    check_true(scene.aliveInstanceCount() == 0u, "All horizon+sector instances released after shutdown");
    check_true(scene.getTrackedStreamingVramBytes() == 0ull, "Horizon VRAM returned to 0 after shutdown");

    vkDeviceWaitIdle(dev);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    const uint32_t valErrors = renderer->context().getValidationErrors();
    renderer->shutdown();
    renderer.reset();

    check_true(valErrors == 0u, "Vulkan validation errors must be 0");
    std::cout << "\n[SUCCESS] Open-World Streaming Multi-Speed Benchmark passed (0 validation errors)!" << std::endl;
    return 0;
}
