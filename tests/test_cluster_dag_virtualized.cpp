// Virtualized Boundary-Locked QEM Cluster DAG + GPU-Driven < 1 px TLAS Cut Verification Test

#include "core/PathwaysRenderer.hpp"
#include "streaming/ClusterDag.hpp"
#include "streaming/ClusterDagBuilder.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/WorldStreamer.hpp"
#include "scene/Camera.hpp"
#include "scene/Light.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

MeshDesc makeDenseSphere(uint32_t stacks, uint32_t slices, float radius) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;
    const uint32_t vertsPerRing = slices + 1u;
    std::vector<glm::vec3> normals;
    for (uint32_t st = 0u; st <= stacks; ++st) {
        const float phi = (static_cast<float>(st) / static_cast<float>(stacks)) * 3.14159265f;
        const float sp = std::sin(phi);
        const float cp = std::cos(phi);
        for (uint32_t sl = 0u; sl <= slices; ++sl) {
            const float theta = (static_cast<float>(sl) / static_cast<float>(slices)) * 6.28318530f;
            const glm::vec3 n = glm::normalize(glm::vec3(sp * std::cos(theta), cp, sp * std::sin(theta)));
            mesh.positions.push_back(glm::vec4(n * radius, 1.0f));
            normals.push_back(n);
        }
    }
    auto pushTri = [&](uint32_t a, uint32_t b, uint32_t c) {
        const glm::vec3 pa(mesh.positions[a]);
        const glm::vec3 pb(mesh.positions[b]);
        const glm::vec3 pc(mesh.positions[c]);
        if (glm::length(glm::cross(pb - pa, pc - pa)) < 1e-7f) return;
        mesh.indices.push_back(a);
        mesh.indices.push_back(b);
        mesh.indices.push_back(c);

        TriangleGPU tri{};
        tri.v0.position = glm::vec4(pa, 0.0f);
        tri.v1.position = glm::vec4(pb, 1.0f);
        tri.v2.position = glm::vec4(pc, 0.5f);
        tri.v0.normal = glm::vec4(normals[a], 0.0f);
        tri.v1.normal = glm::vec4(normals[b], 0.5f);
        tri.v2.normal = glm::vec4(normals[c], 1.0f);
        tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.materialId = 0u;
        mesh.triangles.push_back(tri);
    };
    for (uint32_t st = 0u; st < stacks; ++st) {
        for (uint32_t sl = 0u; sl < slices; ++sl) {
            const uint32_t i0 = st * vertsPerRing + sl;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + vertsPerRing + 1u;
            const uint32_t i3 = i0 + vertsPerRing;
            if (st != 0u) pushTri(i0, i1, i2);
            if (st + 1u != stacks) pushTri(i0, i2, i3);
        }
    }
    return mesh;
}

MeshDesc makeTerrainGrid(uint32_t N, float tileSize) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;
    const uint32_t stride = N + 1u;
    mesh.positions.resize(size_t(stride) * stride);
    std::vector<glm::vec3> normals(size_t(stride) * stride, glm::vec3(0.0f, 1.0f, 0.0f));
    for (uint32_t iz = 0; iz <= N; ++iz) {
        const float z = (static_cast<float>(iz) / static_cast<float>(N)) * tileSize;
        for (uint32_t ix = 0; ix <= N; ++ix) {
            const float x = (static_cast<float>(ix) / static_cast<float>(N)) * tileSize;
            const float y = 6.0f * std::sin(x * 0.04f) * std::cos(z * 0.04f) + 1.5f * std::sin(x * 0.11f + z * 0.08f);
            mesh.positions[size_t(iz) * stride + ix] = glm::vec4(x, y, z, 1.0f);
        }
    }
    for (uint32_t iz = 0; iz < N; ++iz) {
        for (uint32_t ix = 0; ix < N; ++ix) {
            const uint32_t i00 = iz * stride + ix;
            const uint32_t i10 = i00 + 1u;
            const uint32_t i11 = i00 + stride + 1u;
            const uint32_t i01 = i00 + stride;
            auto addTri = [&](uint32_t a, uint32_t b, uint32_t c) {
                mesh.indices.push_back(a);
                mesh.indices.push_back(b);
                mesh.indices.push_back(c);
                const glm::vec3 pa(mesh.positions[a]);
                const glm::vec3 pb(mesh.positions[b]);
                const glm::vec3 pc(mesh.positions[c]);
                const glm::vec3 n = glm::normalize(glm::cross(pb - pa, pc - pa));
                TriangleGPU tri{};
                tri.v0.position = glm::vec4(pa, pa.x / tileSize);
                tri.v1.position = glm::vec4(pb, pb.x / tileSize);
                tri.v2.position = glm::vec4(pc, pc.x / tileSize);
                tri.v0.normal = glm::vec4(n, pa.z / tileSize);
                tri.v1.normal = glm::vec4(n, pb.z / tileSize);
                tri.v2.normal = glm::vec4(n, pc.z / tileSize);
                tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                tri.materialId = 0u;
                mesh.triangles.push_back(tri);
            };
            addTri(i00, i01, i11);
            addTri(i00, i11, i10);
        }
    }
    return mesh;
}

} // namespace

int main() {
    std::cout << "=== Virtualized Boundary-Locked QEM Cluster DAG & GPU Cut Verification ===" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: CPU Multi-Level Boundary-Locked QEM DAG Builder + Open-Border Lock
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] ClusterDagBuilder monotonic invariants & boundary-lock verification..." << std::endl;
    {
        ClusterDagConfig closedCfg{};
        closedCfg.maxTrianglesPerCluster = 128u;
        closedCfg.clustersPerGroup = 4u;
        closedCfg.maxLevels = 6u;
        closedCfg.simplifyTargetRatio = 0.5f;
        closedCfg.lockOpenMeshBorders = false;

        const MeshDesc sphere = makeDenseSphere(26u, 32u, 5.0f);
        const ClusterDag sphereDag = ClusterDagBuilder::build(sphere, closedCfg);
        std::string reason;
        check_true(sphereDag.levelCount >= 2u, "Dense sphere DAG builds >= 2 levels");
        check_true(sphereDag.validateMonotonicInvariants(&reason), reason.c_str());

        // Check total triangles decrease monotonically from finest level to coarser levels.
        std::vector<uint32_t> trisPerLevel(sphereDag.levelCount, 0u);
        for (const ClusterDagNode& n : sphereDag.nodes) {
            trisPerLevel[n.level] += static_cast<uint32_t>(n.mesh.triangles.size());
        }
        check_true(trisPerLevel[0] == static_cast<uint32_t>(sphere.triangles.size()),
                   "Level 0 conserves full input sphere triangle count");
        for (uint32_t l = 1u; l < sphereDag.levelCount; ++l) {
            check_true(trisPerLevel[l] < trisPerLevel[l - 1u],
                       "Sphere DAG triangle count strictly decreases across levels");
        }
        std::cout << "  -> Dense sphere DAG: nodes=" << sphereDag.nodes.size()
                  << ", levels=" << sphereDag.levelCount
                  << ", L0_tris=" << trisPerLevel[0]
                  << ", root_tris=" << trisPerLevel.back() << std::endl;

        // Terrain patch with open-mesh border locking (matches sector tile seams at 250 m).
        ClusterDagConfig terrainCfg = closedCfg;
        terrainCfg.lockOpenMeshBorders = true;
        const MeshDesc terrain = makeTerrainGrid(32u, 250.0f);
        const ClusterDag terrainDag = ClusterDagBuilder::build(terrain, terrainCfg);
        check_true(terrainDag.levelCount >= 2u, "32x32 terrain DAG builds >= 2 levels");
        check_true(terrainDag.validateMonotonicInvariants(&reason), reason.c_str());

        // Check that all perimeter vertices along x=0, x=250, z=0, z=250 are preserved intact at every level.
        for (uint32_t l = 0u; l < terrainDag.levelCount; ++l) {
            uint32_t perimeterVertHits = 0u;
            for (const ClusterDagNode& n : terrainDag.nodes) {
                if (n.level != l) continue;
                for (const glm::vec4& p : n.mesh.positions) {
                    const bool onBorder = (std::abs(p.x) < 1e-3f || std::abs(p.x - 250.0f) < 1e-3f ||
                                           std::abs(p.z) < 1e-3f || std::abs(p.z - 250.0f) < 1e-3f);
                    if (onBorder) perimeterVertHits++;
                }
            }
            check_true(perimeterVertHits >= 128u, "Locked terrain perimeter vertices preserved across every DAG level");
        }

        // Verify ProceduralWorldGenerator builds valid shared prototypes with invariants intact.
        ProceduralWorldConfig worldCfg{};
        worldCfg.enableVirtualizedClusterDags = true;
        ProceduralWorldGenerator gen(worldCfg);
        check_true(gen.sharedDagPrototypes().size() == 3u, "ProceduralWorldGenerator exposes 3 shared DAG prototypes");
        for (const SharedDagPrototype& proto : gen.sharedDagPrototypes()) {
            std::string protoReason;
            check_true(proto.dag.levelCount >= 2u, "Shared prototype has >= 2 DAG levels");
            check_true(proto.dag.validateMonotonicInvariants(&protoReason), protoReason.c_str());
            std::cout << "  -> Shared Prototype #" << proto.prototypeId
                      << ": nodes=" << proto.dag.nodes.size()
                      << ", levels=" << proto.dag.levelCount
                      << ", roots=" << proto.dag.rootNodeIds.size() << std::endl;
        }

        check_true(gen.sharedMeshPrototypes().size() == 12u,
                   "ProceduralWorldGenerator exposes 12 shared forest grove BLAS prototypes");
        for (const SharedMeshPrototype& smp : gen.sharedMeshPrototypes()) {
            check_true(smp.treeCount > 0u && !smp.mesh.triangles.empty(),
                       "Shared forest grove prototype has >0 trees and valid geometry");
        }

        const double valleyH = ProceduralWorldGenerator::sampleHeight(worldCfg.worldSeed, 80.0, 80.0);
        double maxMountainH = 0.0;
        for (int gz = -8; gz <= 8; ++gz) {
            for (int gx = -8; gx <= 8; ++gx) {
                const double h = ProceduralWorldGenerator::sampleHeight(
                    worldCfg.worldSeed, static_cast<double>(gx) * 1000.0, static_cast<double>(gz) * 1000.0);
                maxMountainH = std::max(maxMountainH, h);
            }
        }
        std::cout << "  -> Terrain relief: valley(80,80)=" << valleyH
                  << " m, alpinePeakMax=" << maxMountainH << " m" << std::endl;
        check_true(valleyH < 80.0, "Central valley around Sector (0,0) remains gentle");
        check_true(maxMountainH >= 500.0, "Distant alpine mountain ranges reach >= 500 m");
    }

    // -------------------------------------------------------------------------
    // TEST 2: GPU Headless PathwaysRenderer + < 1 px TLAS DAG Cut Sweep (0 Val Errors)
    // -------------------------------------------------------------------------
    std::cout << "[TEST 2] GPU headless < 1 px TLAS DAG cut sweep (400 m -> 8 m)..." << std::endl;
    {
        constexpr uint32_t kWidth = 160u;
        constexpr uint32_t kHeight = 90u;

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
        {
            LightGPU sun{};
            sun.position = glm::vec4(0.0f, 200.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
            sun.emission = glm::vec4(3.2f, 3.0f, 2.8f, 1.0f);
            sun.normal = glm::vec4(glm::normalize(glm::vec3(0.45f, 0.85f, 0.30f)), 0.0f);
            scene.createLight(sun);
        }

        ProceduralWorldConfig procCfg{};
        procCfg.sectorSizeMeters = 160.0;
        procCfg.terrainSubdivisions = 32u;
        procCfg.buildingsPerSector = 2u;
        procCfg.foliageClustersPerSector = 4u;
        procCfg.localLightsPerSector = 1u;
        procCfg.lowResTexSize = 16u;
        procCfg.highResTexSize = 32u;
        procCfg.includeHighResTextureUpgrade = false;
        procCfg.enableMeshletClusterLods = false;
        procCfg.enableVirtualizedClusterDags = true;

        ProceduralWorldGenerator worldSource(procCfg);

        WorldStreamerConfig wsCfg{};
        wsCfg.loadRadiusSectors = 0; // Stream camera's own sector cleanly for fast headless test
        wsCfg.unloadRadiusSectors = 4; // Keep Sector (0,0) resident across 400 m -> 14 m sweep
        wsCfg.horizonCascadeCount = 0u;
        wsCfg.workerThreadCount = 1u;
        wsCfg.maxCompletedSectorsIngestedPerFrame = 4u;

        WorldStreamer streamer(scene, worldSource, wsCfg);

        uint64_t frameCounter = 0u;
        auto renderOneFrame = [&](WorldStreamer* activeStreamer,
                                  const glm::dvec3& camWorldPos,
                                  const glm::dvec3& lookTargetWorld,
                                  uint32_t debugMode) {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            if (activeStreamer) {
                activeStreamer->update(camWorldPos, f + 1u);
            }
            renderer->beginFrame(completed, f + 1u);

            const glm::vec3 camRel = glm::vec3(camWorldPos - renderer->worldOrigin());
            const glm::vec3 tgtRel = glm::vec3(lookTargetWorld - renderer->worldOrigin());
            Camera cam(camRel, tgtRel, 60.0f, static_cast<float>(kWidth) / static_cast<float>(kHeight));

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
            fp.enableGpuLodCut = true;
            fp.lodErrorThresholdPx = 1.0f;
            fp.clusterDebugMode = debugMode;
            fp.camera.viewMatrix = cam.getViewMatrix();
            fp.camera.projMatrix = cam.getProjectionMatrix();
            fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
            fp.camera.position = cam.getPosition();
            fp.camera.fovDegrees = cam.getFov();

            renderer->recordRender(fp);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Frame submit ok");
            vkQueueWaitIdle(gfxQueue);
        };

        const double centerY = ProceduralWorldGenerator::sampleHeight(0x5041544857415953ull, 80.0, 80.0) + 6.0;
        const glm::dvec3 monumentPos(80.0, centerY, 80.0);

        for (int iter = 0; iter < 60 && streamer.stats().residentSectors == 0u; ++iter) {
            renderOneFrame(&streamer, monumentPos + glm::dvec3(0.0, 12.0, -30.0), monumentPos, 0u);
            if (streamer.stats().generatingSectors > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        check_true(streamer.stats().residentSectors == 1u, "Sector (0,0) DAG assets streamed to Resident");
        check_true(streamer.stats().sharedPrototypeBlasCount > 0u, "Shared prototype BLAS count > 0");
        check_true(streamer.stats().activeDagNodes > 0u, "Active DAG nodes > 0");

        // Sweep camera across 400 m -> 8 m from the sunward side in normal and LOD-debug modes
        const std::vector<double> sweepDists = { 400.0, 220.0, 120.0, 55.0, 24.0, 14.0 };
        for (size_t i = 0; i < sweepDists.size(); ++i) {
            const glm::dvec3 camP = monumentPos + glm::dvec3(sweepDists[i] * 0.25, std::max(4.0, sweepDists[i] * 0.22), sweepDists[i]);
            renderOneFrame(&streamer, camP, monumentPos, (i % 2u == 1u) ? 1u : 0u);
        }

        // Verify non-empty rendered output image
        {
            Image* outImg = renderer->internalOutputImage();
            check_true(outImg != nullptr, "Output image valid");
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
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Readback ok");
            vkQueueWaitIdle(gfxQueue);

            readback.invalidate(0u, bytes);
            const uint64_t* packed = static_cast<const uint64_t*>(readback.map());
            uint32_t nonZeroFinitePixels = 0u;
            for (uint32_t p = 0u; p < kWidth * kHeight; ++p) {
                const uint32_t lo = static_cast<uint32_t>(packed[p] & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(packed[p] >> 32u);
                const glm::vec2 rg = glm::unpackHalf2x16(lo);
                const glm::vec2 ba = glm::unpackHalf2x16(hi);
                if (std::isfinite(rg.x) && std::isfinite(rg.y) && std::isfinite(ba.x) &&
                    std::max({ rg.x, rg.y, ba.x }) > 0.01f) {
                    nonZeroFinitePixels++;
                }
            }
            std::cout << "  -> nonZeroFinitePixels=" << nonZeroFinitePixels
                      << " / " << (kWidth * kHeight) << std::endl;
            check_true(nonZeroFinitePixels > 200u, "Rendered pixels valid and non-empty");
        }

        std::cout << "  -> activeDagNodes=" << streamer.stats().activeDagNodes
                  << ", sharedProtoBlases=" << streamer.stats().sharedPrototypeBlasCount << std::endl;

        streamer.shutdown(frameCounter + 2u);
        for (int d = 0; d < 6; ++d) {
            renderOneFrame(nullptr, monumentPos + glm::dvec3(0.0, 10.0, -25.0), monumentPos, 0u);
        }
        check_true(scene.aliveMeshCount() == 0u && scene.aliveInstanceCount() == 0u,
                   "Cluster DAG streamer unloaded cleanly with 0 leaked meshes/instances");

        vkDeviceWaitIdle(dev);
        vkDestroyCommandPool(dev, cmdPool, nullptr);
        const uint32_t valErrors = renderer->context().getValidationErrors();
        renderer->shutdown();
        renderer.reset();
        check_true(valErrors == 0u, "Vulkan validation errors must be 0");
    }

    // -------------------------------------------------------------------------
    // TEST 3: GPU TLAS Buffer Readback Exact Partition & Monotonic Scaling
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] GPU TLAS instance buffer readback partition & monotonic scaling..." << std::endl;
    {
        constexpr uint32_t kWidth = 640u;
        constexpr uint32_t kHeight = 360u;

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
            check_true(vkCreateCommandPool(dev, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Test 3 command pool created");

            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = cmdPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;
            check_true(vkAllocateCommandBuffers(dev, &allocInfo, &cmd) == VK_SUCCESS, "Test 3 command buffer allocated");
        }

        DynamicSceneRegistry& scene = renderer->scene();
        {
            LightGPU sun{};
            sun.position = glm::vec4(0.0f, 200.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
            sun.emission = glm::vec4(3.2f, 3.0f, 2.8f, 1.0f);
            sun.normal = glm::vec4(glm::normalize(glm::vec3(0.45f, 0.85f, 0.30f)), 0.0f);
            scene.createLight(sun);
        }

        MaterialGPU defaultMat{};
        defaultMat.albedo = glm::vec4(0.75f, 0.78f, 0.80f, 1.0f);
        defaultMat.roughness = 0.6f;
        defaultMat.type = MATERIAL_DIFFUSE;
        MaterialHandle matHandle = scene.createMaterial(defaultMat);
        check_true(matHandle.isValid(), "Test 3 material created");

        ClusterDagConfig closedCfg{};
        closedCfg.maxTrianglesPerCluster = 128u;
        closedCfg.clustersPerGroup = 4u;
        closedCfg.maxLevels = 6u;
        closedCfg.simplifyTargetRatio = 0.5f;
        closedCfg.lockOpenMeshBorders = false;

        ClusterDagConfig terrainCfg = closedCfg;
        terrainCfg.lockOpenMeshBorders = true;

        const ClusterDag sphereDag = ClusterDagBuilder::build(makeDenseSphere(26u, 32u, 5.0f), closedCfg);
        const ClusterDag terrainDag = ClusterDagBuilder::build(makeTerrainGrid(32u, 250.0f), terrainCfg);
        check_true(sphereDag.levelCount >= 2u && terrainDag.levelCount >= 2u, "Controlled DAGs built >= 2 levels");

        struct RegisteredDag {
            const ClusterDag* dag = nullptr;
            std::vector<MeshHandle> meshes;
            std::vector<InstanceHandle> instances;
            std::vector<uint32_t> nodeToTlasSlot;
            std::vector<uint32_t> nodeTris;
        };

        auto registerDag = [&](const ClusterDag& dag, const glm::mat4& xform) -> RegisteredDag {
            RegisteredDag reg{};
            reg.dag = &dag;
            reg.meshes.reserve(dag.nodes.size());
            reg.instances.reserve(dag.nodes.size());
            reg.nodeToTlasSlot.reserve(dag.nodes.size());
            reg.nodeTris.reserve(dag.nodes.size());

            for (const ClusterDagNode& node : dag.nodes) {
                MeshHandle mh = scene.createMesh(node.mesh);
                check_true(mh.isValid(), "DAG node mesh created");
                InstanceDesc idesc{};
                idesc.mesh = mh;
                idesc.material = matHandle;
                idesc.transform = xform;
                idesc.visibilityMask = 0xFFu;
                idesc.clusterLodMeta = node.makeLodMetadata(true);
                InstanceHandle ih = scene.createInstance(idesc);
                check_true(ih.isValid(), "DAG node instance created");
                scene.setInstanceClusterLodMeta(ih, idesc.clusterLodMeta);

                const uint32_t slot = scene.getInstanceTlasSlot(ih);
                check_true(slot != UINT32_MAX, "DAG node TLAS slot valid");

                reg.meshes.push_back(mh);
                reg.instances.push_back(ih);
                reg.nodeToTlasSlot.push_back(slot);
                reg.nodeTris.push_back(static_cast<uint32_t>(node.mesh.triangles.size()));
            }
            return reg;
        };

        RegisteredDag regSphere = registerDag(sphereDag, glm::mat4(1.0f));
        RegisteredDag regTerrain = registerDag(
            terrainDag, glm::translate(glm::mat4(1.0f), glm::vec3(-125.0f, -10.0f, -125.0f)));

        uint64_t frameCounter = 0u;
        auto evaluateGpuCutAndReadback = [&](const glm::vec3& camPos,
                                             float errorThresholdPx) -> std::vector<VkAccelerationStructureInstanceKHR> {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            renderer->beginFrame(completed, f + 1u);

            Camera cam(camPos, glm::vec3(0.0f, 0.0f, 0.0f), 60.0f,
                       static_cast<float>(kWidth) / static_cast<float>(kHeight));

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
            fp.enableGpuLodCut = true;
            fp.lodErrorThresholdPx = errorThresholdPx;
            fp.camera.viewMatrix = cam.getViewMatrix();
            fp.camera.projMatrix = cam.getProjectionMatrix();
            fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
            fp.camera.position = cam.getPosition();
            fp.camera.fovDegrees = cam.getFov();

            renderer->recordRender(fp);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Test 3 render submit ok");
            vkQueueWaitIdle(gfxQueue);

            GpuTlasUpdatePipeline* tlasPipe = renderer->tlasUpdatePipeline();
            check_true(tlasPipe != nullptr, "tlasUpdatePipeline valid");
            Buffer* instBuf = tlasPipe->getInstanceBuffer();
            const uint32_t count = tlasPipe->getInstanceCount();
            check_true(instBuf != nullptr && count > 0u, "TLAS instance buffer populated");

            std::vector<VkAccelerationStructureInstanceKHR> outInstances(count);
            {
                const VkDeviceSize bytes = VkDeviceSize(count) * sizeof(VkAccelerationStructureInstanceKHR);
                Buffer staging(
                    ctx.getAllocator(), bytes,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
                );

                vkResetCommandBuffer(cmd, 0u);
                vkBeginCommandBuffer(cmd, &bi);
                VkBufferCopy region{};
                region.size = bytes;
                vkCmdCopyBuffer(cmd, instBuf->getBuffer(), staging.getBuffer(), 1u, &region);
                vkEndCommandBuffer(cmd);

                check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "TLAS readback submit ok");
                vkQueueWaitIdle(gfxQueue);

                staging.invalidate(0u, bytes);
                std::memcpy(outInstances.data(), staging.map(), static_cast<size_t>(bytes));
            }
            return outInstances;
        };

        auto verifyGpuDagPartition = [&](const RegisteredDag& reg,
                                         const std::vector<VkAccelerationStructureInstanceKHR>& gpuInstances,
                                         uint32_t& outActiveNodes,
                                         uint32_t& outActiveTris) {
            outActiveNodes = 0u;
            outActiveTris = 0u;
            const ClusterDag& dag = *reg.dag;
            std::vector<uint8_t> nodeActive(dag.nodes.size(), 0u);

            for (size_t i = 0; i < dag.nodes.size(); ++i) {
                const uint32_t slot = reg.nodeToTlasSlot[i];
                check_true(slot < gpuInstances.size(), "TLAS slot within readback bounds");
                const VkAccelerationStructureInstanceKHR& inst = gpuInstances[slot];
                const uint32_t mask = static_cast<uint32_t>(inst.mask);
                const bool hasBlas = (inst.accelerationStructureReference != 0ull);
                check_true((mask != 0u) == hasBlas,
                           "GPU TLAS instance slot active mask matches non-zero BLAS address");
                if (hasBlas) {
                    nodeActive[i] = 1u;
                    outActiveNodes++;
                    outActiveTris += reg.nodeTris[i];
                }
            }

            struct PartitionDfs {
                static void verify(const ClusterDag& d,
                                   const std::vector<uint8_t>& active,
                                   uint32_t nodeId,
                                   uint32_t activeOnPath) {
                    const ClusterDagNode& n = d.nodes[nodeId];
                    const uint32_t total = activeOnPath + static_cast<uint32_t>(active[nodeId]);
                    check_true(total <= 1u, "GPU TLAS cut has overlap (>1 active node along root-to-leaf path)");
                    if (n.childNodeIds.empty()) {
                        check_true(total == 1u, "GPU TLAS cut has hole (0 active nodes along root-to-leaf path)");
                        return;
                    }
                    for (uint32_t cid : n.childNodeIds) {
                        verify(d, active, cid, total);
                    }
                }
            };

            for (uint32_t rootId : dag.rootNodeIds) {
                PartitionDfs::verify(dag, nodeActive, rootId, 0u);
            }
        };

        // Distance sweep at 1.0 px error threshold
        const glm::vec3 camDir = glm::normalize(glm::vec3(0.4f, 0.35f, 0.85f));
        const std::vector<float> testDists = { 8.0f, 25.0f, 75.0f, 200.0f, 600.0f, 1500.0f };
        std::vector<uint32_t> distTris;
        for (float dist : testDists) {
            const auto gpuInst = evaluateGpuCutAndReadback(camDir * dist, 1.0f);
            uint32_t sNodes = 0u, sTris = 0u, tNodes = 0u, tTris = 0u;
            verifyGpuDagPartition(regSphere, gpuInst, sNodes, sTris);
            verifyGpuDagPartition(regTerrain, gpuInst, tNodes, tTris);
            const uint32_t totalTris = sTris + tTris;
            if (!distTris.empty()) {
                check_true(totalTris <= distTris.back(),
                           "GPU active triangle count monotonically non-increasing across distance");
            }
            distTris.push_back(totalTris);
            std::cout << "  -> dist=" << dist << " m @ 1.0px: activeNodes=" << (sNodes + tNodes)
                      << ", activeTris=" << totalTris << std::endl;
        }
        check_true(distTris.back() < distTris.front(),
                   "GPU active triangle count strictly decreases from 8 m to 1500 m");

        // Error-threshold sweep at fixed 80 m distance (including exact 0.0 px L0 reference cut)
        const std::vector<float> testThresholds = { 0.0f, 0.25f, 1.0f, 2.0f, 4.0f };
        std::vector<uint32_t> threshTris;
        for (float thresh : testThresholds) {
            const auto gpuInst = evaluateGpuCutAndReadback(camDir * 80.0f, thresh);
            uint32_t sNodes = 0u, sTris = 0u, tNodes = 0u, tTris = 0u;
            verifyGpuDagPartition(regSphere, gpuInst, sNodes, sTris);
            verifyGpuDagPartition(regTerrain, gpuInst, tNodes, tTris);

            if (thresh == 0.0f) {
                auto assertOnlyLeavesActive = [&](const RegisteredDag& reg) {
                    for (size_t i = 0; i < reg.dag->nodes.size(); ++i) {
                        const bool isLeaf = (reg.dag->nodes[i].level == 0u);
                        const bool isActive = (gpuInst[reg.nodeToTlasSlot[i]].accelerationStructureReference != 0ull);
                        check_true(isActive == isLeaf, "0.0 px L0 reference activates strictly level-0 leaves");
                    }
                };
                assertOnlyLeavesActive(regSphere);
                assertOnlyLeavesActive(regTerrain);
            }

            const uint32_t totalTris = sTris + tTris;
            if (!threshTris.empty()) {
                check_true(totalTris <= threshTris.back(),
                           "GPU active triangle count monotonically non-increasing as threshold relaxes");
            }
            threshTris.push_back(totalTris);
            std::cout << "  -> thresh=" << thresh << " px @ 80m: activeNodes=" << (sNodes + tNodes)
                      << ", activeTris=" << totalTris << std::endl;
        }
        check_true(threshTris.back() < threshTris.front(),
                   "GPU active triangle count strictly decreases from 0.0 px to 4.0 px");

        auto destroyDag = [&](RegisteredDag& reg) {
            for (InstanceHandle ih : reg.instances) {
                scene.destroyInstance(ih, frameCounter + 1u);
            }
            for (MeshHandle mh : reg.meshes) {
                scene.destroyMesh(mh, frameCounter + 1u);
            }
        };
        destroyDag(regSphere);
        destroyDag(regTerrain);
        scene.destroyMaterial(matHandle, frameCounter + 1u);

        for (int d = 0; d < 6; ++d) {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            renderer->beginFrame(completed, f + 1u);
            scene.tickStreaming(completed, f + 1u);
        }
        check_true(scene.aliveMeshCount() == 0u && scene.aliveInstanceCount() == 0u,
                   "Test 3 cleaned up with 0 leaked meshes/instances");

        vkDeviceWaitIdle(dev);
        vkDestroyCommandPool(dev, cmdPool, nullptr);
        const uint32_t valErrors = renderer->context().getValidationErrors();
        renderer->shutdown();
        renderer.reset();
        check_true(valErrors == 0u, "Test 3 Vulkan validation errors must be 0");
    }

    // -------------------------------------------------------------------------
    // Test 4: Dual-TLAS Detail/Proxy Split & Partitioned Spatial Cell Forest BLASes
    // -------------------------------------------------------------------------
    {
        std::cout << "[Test 4] Dual-TLAS Detail/Proxy Split & Partitioned Spatial Cell Forest BLASes..." << std::endl;
        constexpr uint32_t kWidth = 320u;
        constexpr uint32_t kHeight = 180u;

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
            check_true(vkCreateCommandPool(dev, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Test 4 command pool ok");

            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = cmdPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;
            check_true(vkAllocateCommandBuffers(dev, &allocInfo, &cmd) == VK_SUCCESS, "Test 4 command buffer ok");
        }

        DynamicSceneRegistry& scene = renderer->scene();
        check_true(renderer->proxyTlasUpdatePipeline() != nullptr, "Proxy TLAS update pipeline valid");
        {
            LightGPU sun{};
            sun.position = glm::vec4(0.0f, 200.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
            sun.emission = glm::vec4(3.2f, 3.0f, 2.8f, 1.0f);
            sun.normal = glm::vec4(glm::normalize(glm::vec3(0.45f, 0.85f, 0.30f)), 0.0f);
            scene.createLight(sun);
        }

        ProceduralWorldConfig procCfg{};
        procCfg.sectorSizeMeters = 160.0;
        procCfg.terrainSubdivisions = 16u;
        procCfg.buildingsPerSector = 2u;
        procCfg.foliageClustersPerSector = 6u;
        procCfg.localLightsPerSector = 0u;
        procCfg.lowResTexSize = 16u;
        procCfg.highResTexSize = 32u;
        procCfg.includeHighResTextureUpgrade = false;
        procCfg.enableMeshletClusterLods = false;
        procCfg.enableVirtualizedClusterDags = true;
        procCfg.enablePartitionedCellBvh = true;
        procCfg.enableProxyBvh = true;

        ProceduralWorldGenerator worldSource(procCfg);

        WorldStreamerConfig wsCfg{};
        wsCfg.loadRadiusSectors = 0;
        wsCfg.unloadRadiusSectors = 2;
        wsCfg.horizonCascadeCount = 2u;
        wsCfg.horizonRingRadiusTiles = 2;
        wsCfg.workerThreadCount = 2u;
        wsCfg.maxCompletedSectorsIngestedPerFrame = 16u;

        WorldStreamer streamer(scene, worldSource, wsCfg);

        uint64_t frameCounter = 0u;
        auto pumpFrame = [&](const glm::dvec3& camWorldPos, const glm::dvec3& lookTargetWorld, bool runStreamer = true) {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            if (runStreamer) {
                streamer.update(camWorldPos, f + 1u);
            }
            renderer->beginFrame(completed, f + 1u);

            const glm::vec3 camRel = glm::vec3(camWorldPos - renderer->worldOrigin());
            const glm::vec3 tgtRel = glm::vec3(lookTargetWorld - renderer->worldOrigin());
            Camera cam(camRel, tgtRel, 60.0f, static_cast<float>(kWidth) / static_cast<float>(kHeight));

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
            fp.maxBounces = 3u;
            fp.accumulate = false;
            fp.clearTargetBeforeRender = true;
            fp.enableGpuLodCut = true;
            fp.lodErrorThresholdPx = 1.0f;
            fp.enableProxyBvh = true;
            fp.camera.viewMatrix = cam.getViewMatrix();
            fp.camera.projMatrix = cam.getProjectionMatrix();
            fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
            fp.camera.position = cam.getPosition();
            fp.camera.fovDegrees = cam.getFov();

            renderer->recordRender(fp);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Test 4 submit ok");
            vkQueueWaitIdle(gfxQueue);
        };

        const double groundY = ProceduralWorldGenerator::sampleHeight(0x5041544857415953ull, 80.0, 80.0);
        const glm::dvec3 camWorld(0.0, groundY + 42.0, -40.0);
        const glm::dvec3 lookTarget(80.0, groundY + 12.0, 140.0);

        for (int iter = 0; iter < 120; ++iter) {
            pumpFrame(camWorld, lookTarget);
            const auto& wsStats = streamer.stats();
            if (wsStats.residentSectors >= 1u &&
                wsStats.visibleHorizonTiles > 0u &&
                wsStats.detailCellBlasCount > 0u &&
                wsStats.proxyCellBlasCount > 0u &&
                scene.getProxyTlasHandle() != VK_NULL_HANDLE) {
                break;
            }
            if (wsStats.generatingSectors > 0u) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }

        const auto& wsStats = streamer.stats();
        const uint32_t detailInstances = renderer->tlasUpdatePipeline()->getInstanceCount();
        const uint32_t proxyInstances = scene.getProxyTlasInstanceCount();
        std::cout << "  -> residentSectors=" << wsStats.residentSectors
                  << ", visibleHorizonTiles=" << wsStats.visibleHorizonTiles
                  << ", detailCellBlasCount=" << wsStats.detailCellBlasCount
                  << ", proxyCellBlasCount=" << wsStats.proxyCellBlasCount
                  << ", detailTlasInstances=" << detailInstances
                  << ", proxyTlasInstances=" << proxyInstances << std::endl;

        check_true(wsStats.residentSectors >= 1u, "Test 4 Sector (0,0) resident");
        check_true(wsStats.visibleHorizonTiles > 0u, "Test 4 horizon tiles visible");
        check_true(wsStats.detailCellBlasCount > 0u, "Test 4 partitioned detail cell BLAS count > 0");
        check_true(wsStats.proxyCellBlasCount > 0u, "Test 4 proxy cell BLAS count > 0");
        check_true(scene.getTlasHandle() != VK_NULL_HANDLE, "Test 4 Detail TLAS handle valid");
        check_true(scene.getProxyTlasHandle() != VK_NULL_HANDLE, "Test 4 Proxy TLAS handle valid");
        check_true(proxyInstances > 0u && proxyInstances < detailInstances,
                   "Test 4 Proxy TLAS strictly omits detail-only foliage/DAG clusters");

        // Drain any already-queued async mesh/BLAS uploads while stationary (without enqueuing new sectors)
        for (int settle = 0; settle < 128; ++settle) {
            pumpFrame(camWorld, lookTarget, false);
            const auto& st = scene.getStreamingStats();
            if (st.meshesQueued == 0u && st.meshesInFlight == 0u) {
                break;
            }
            vkDeviceWaitIdle(dev);
        }
        // Complete all async BLAS compaction stages (Building -> Compacting -> swapHandle)
        // and flush final compacted BLAS addresses into Proxy TLAS before testing camera motion
        for (int flush = 0; flush < 3; ++flush) {
            vkDeviceWaitIdle(dev);
            pumpFrame(camWorld, lookTarget, false);
        }

        // Render one additional multi-bounce frame exercising bounce >= 1 & inline shadow Proxy TLAS traversal
        pumpFrame(camWorld + glm::dvec3(4.0, 0.0, 4.0), lookTarget, false);

        // Verify GpuLodCutParams hysteresis deadband + active-instance TLAS compaction on Detail & Proxy TLASes
        {
            GpuTlasUpdatePipeline* detailPipe = renderer->tlasUpdatePipeline();
            GpuTlasUpdatePipeline* proxyPipe = renderer->proxyTlasUpdatePipeline();
            check_true(detailPipe != nullptr, "Test 4 Detail TLAS pipeline valid");
            check_true(proxyPipe != nullptr, "Test 4 Proxy TLAS pipeline valid");
            const uint32_t detailTotalSlots = detailPipe->getInstanceCount();
            const uint32_t proxyTotalSlots = proxyPipe->getInstanceCount();
            check_true(detailTotalSlots > 0u, "Test 4 Detail TLAS has instances");
            check_true(proxyTotalSlots > 0u, "Test 4 Proxy TLAS has instances");

            auto runCompactedCut = [&](const glm::dvec3& worldPos, const glm::dvec3& targetPos) {
                const uint64_t f = frameCounter++;
                const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
                renderer->beginFrame(completed, f + 1u);

                const glm::vec3 camRel = glm::vec3(worldPos - renderer->worldOrigin());
                const glm::vec3 tgtRel = glm::vec3(targetPos - renderer->worldOrigin());
                Camera cam(camRel, tgtRel, 60.0f, static_cast<float>(kWidth) / static_cast<float>(kHeight));
                glm::vec3 fwd = glm::normalize(cam.getFront());

                GpuLodCutParams cut{};
                cut.enableGpuLodCut = true;
                cut.errorThresholdPx = 1.0f;
                cut.cameraPos = cam.getPosition();
                cut.projScale = (static_cast<float>(kHeight) * 0.5f) / std::tan(glm::radians(60.0f) * 0.5f);
                cut.cameraForward = fwd;
                cut.frustumCullCos = std::cos(glm::radians(75.0f));
                cut.positionDeadbandMeters = 1.5f;
                cut.rotationDeadbandCos = std::cos(glm::radians(5.0f));
                cut.compactActiveInstances = true;

                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cmd, 0u);
                vkBeginCommandBuffer(cmd, &bi);
                scene.recordTlasUpdate(cmd, static_cast<uint32_t>(f & 1u), f + 1ull, &cut);
                vkEndCommandBuffer(cmd);

                VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                csi.commandBuffer = cmd;
                VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                si.commandBufferInfoCount = 1u;
                si.pCommandBufferInfos = &csi;
                check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Test 4 compacted TLAS submit ok");
                vkQueueWaitIdle(gfxQueue);
            };

            const glm::dvec3 basePos = camWorld + glm::dvec3(4.0, 0.0, 4.0);
            runCompactedCut(basePos, lookTarget);
            const uint32_t updatesAfterInitial = detailPipe->getGpuUpdateCount();
            const uint32_t proxyUpdatesAfterInitial = proxyPipe->getGpuUpdateCount();
            const uint32_t detailActive = detailPipe->getLastActiveInstanceCount();
            const uint32_t proxyActive = proxyPipe->getLastActiveInstanceCount();
            std::cout << "  -> Compacted Detail TLAS: active=" << detailActive << " / " << detailTotalSlots << " slots" << std::endl;
            std::cout << "  -> Compacted Proxy TLAS: active=" << proxyActive << " / " << proxyTotalSlots << " slots" << std::endl;
            check_true(detailActive > 0u && detailActive < detailTotalSlots,
                       "Test 4 Compacted Detail TLAS active count strictly smaller than total slots");
            check_true(proxyActive > 0u && proxyActive <= proxyTotalSlots,
                       "Test 4 Compacted Proxy TLAS active count within total slots");

            // Small camera move (0.2 m) inside 1.5 m deadband must skip TLAS rebuild on both Detail and Proxy
            runCompactedCut(basePos + glm::dvec3(0.2, 0.0, 0.0), lookTarget);
            check_true(detailPipe->getGpuUpdateCount() == updatesAfterInitial,
                       "Test 4 Small camera move (0.2 m) inside deadband skips Detail TLAS rebuild");
            check_true(proxyPipe->getGpuUpdateCount() == proxyUpdatesAfterInitial,
                       "Test 4 Small camera move (0.2 m) inside deadband skips Proxy TLAS rebuild");

            // Pure camera rotation (> 20 deg yaw, 0 m translation) must skip Proxy TLAS rebuild
            runCompactedCut(basePos, lookTarget + glm::dvec3(150.0, 0.0, -100.0));
            check_true(proxyPipe->getGpuUpdateCount() == proxyUpdatesAfterInitial,
                       "Test 4 Pure camera rotation skips Proxy TLAS rebuild (rotation-invariant)");

            // Large camera move + pan outside 1.5 m / 5 deg deadband triggers compacted Detail TLAS update
            runCompactedCut(basePos + glm::dvec3(30.0, 0.0, 20.0), lookTarget + glm::dvec3(50.0, 0.0, -40.0));
            check_true(detailPipe->getGpuUpdateCount() > updatesAfterInitial,
                       "Test 4 Large camera move outside deadband triggers Detail TLAS update");
        }

        streamer.shutdown(frameCounter + 1u);
        for (int d = 0; d < 8; ++d) {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            renderer->beginFrame(completed, f + 1u);
        }
        check_true(scene.aliveInstanceCount() == 0u, "Test 4 cleaned up with 0 leaked instances");

        // ---------------------------------------------------------------------
        // Test 5: WP-1A Logical Multi-Level Hierarchy Seam, ActivityClass & Leaf-Only Mask Invariant
        // ---------------------------------------------------------------------
        std::cout << "[Test 5] WP-1A logical multi-level hierarchy seam & leaf-only mask invariant..." << std::endl;
        {
            MeshDesc boxMesh = makeDenseSphere(8u, 12u, 0.5f);
            MeshHandle leafMesh = scene.createMesh(boxMesh);
            MaterialGPU leafMat{};
            leafMat.albedo = glm::vec4(0.3f, 0.7f, 0.25f, 1.0f);
            MaterialHandle matH = scene.createMaterial(leafMat);
            check_true(leafMesh.isValid() && matH.isValid(), "Test 5 mesh & material valid");

            HierarchyGroupDesc sectorDesc{};
            sectorDesc.worldTransform = glm::translate(glm::dmat4(1.0), glm::dvec3(10.0, 0.0, 20.0));
            sectorDesc.localBoundsRadius = 50.0f;
            sectorDesc.customGroupIndex = 100u;
            HierarchyGroupHandle sectorGroup = scene.createHierarchyGroup(sectorDesc);
            check_true(sectorGroup.isValid() && scene.getHierarchyGroupDepth(sectorGroup) == 0u,
                       "Test 5 depth-0 sectorGroup created");

            HierarchyGroupDesc treeDesc{};
            treeDesc.parentGroup = sectorGroup;
            treeDesc.worldTransform = glm::translate(glm::dmat4(1.0), glm::dvec3(12.0, 0.0, 25.0));
            treeDesc.localBoundsRadius = 5.0f;
            treeDesc.customGroupIndex = 200u;
            HierarchyGroupHandle treeGroup = scene.createHierarchyGroup(treeDesc);
            check_true(treeGroup.isValid() && scene.getHierarchyGroupDepth(treeGroup) == 1u,
                       "Test 5 depth-1 treeGroup created");

            HierarchyGroupDesc tooDeepDesc{};
            tooDeepDesc.parentGroup = treeGroup;
            HierarchyGroupHandle badGroup = scene.createHierarchyGroup(tooDeepDesc);
            check_true(!badGroup.isValid(), "Test 5 depth-2 group (exceeding 2-level MDLAS limit) rejected");

            InstanceDesc instDescA{};
            instDescA.mesh = leafMesh;
            instDescA.material = matH;
            instDescA.hierarchyGroup = treeGroup;
            instDescA.visibilityMask = 0xFFu;
            InstanceHandle leafA = scene.createInstanceWorld(
                instDescA, glm::translate(glm::dmat4(1.0), glm::dvec3(12.0, 1.0, 25.0)));

            InstanceDesc instDescB = instDescA;
            InstanceHandle leafB = scene.createInstanceWorld(
                instDescB, glm::translate(glm::dmat4(1.0), glm::dvec3(13.5, 2.0, 25.0)));
            check_true(leafA.isValid() && leafB.isValid(), "Test 5 leaf instances created");

            std::string reason;
            check_true(scene.validateLeafOnlyMaskInvariant(&reason),
                       ("Test 5 invariant failed: " + reason).c_str());

            const glm::dmat4 movedTree = glm::translate(glm::dmat4(1.0), glm::dvec3(17.0, 3.0, 29.0));
            check_true(scene.updateHierarchyGroupWorldTransform(treeGroup, movedTree),
                       "Test 5 updateHierarchyGroupWorldTransform succeeded");

            const auto& gpuInsts = scene.getGpuInstances();
            const glm::vec3 posA = glm::vec3(gpuInsts[leafA.index].transform[3]);
            const glm::vec3 posB = glm::vec3(gpuInsts[leafB.index].transform[3]);
            const glm::vec3 prevPosA = glm::vec3(gpuInsts[leafA.index].invTransform[3]);
            const glm::vec3 worldOriginF = glm::vec3(scene.getWorldOrigin());
            check_true(glm::length(posA - (glm::vec3(17.0f, 4.0f, 29.0f) - worldOriginF)) < 1e-4f,
                       "Test 5 leafA world transform propagated from group");
            check_true(glm::length((posB - posA) - glm::vec3(1.5f, 1.0f, 0.0f)) < 1e-4f,
                       "Test 5 leafA/leafB relative offset preserved");
            check_true(glm::length(prevPosA - (glm::vec3(12.0f, 1.0f, 25.0f) - worldOriginF)) < 1e-4f,
                       "Test 5 prevTransform preserved during group move");

            check_true(scene.setHierarchyGroupActivityClass(treeGroup, ActivityClass::ActiveDynamic),
                       "Test 5 setHierarchyGroupActivityClass succeeded");
            check_true(scene.getActiveDynamicInstanceCount() == 2u,
                       "Test 5 activeDynamicInstanceCount == 2");
            check_true(scene.setInstanceActivityClass(leafA, ActivityClass::QuasiStatic),
                       "Test 5 setInstanceActivityClass(QuasiStatic) succeeded");
            check_true(scene.getActiveDynamicInstanceCount() == 1u,
                       "Test 5 activeDynamicInstanceCount == 1");

            check_true(scene.destroyHierarchyGroup(treeGroup, true, frameCounter + 1u),
                       "Test 5 destroyHierarchyGroup(treeGroup, true) succeeded");
            check_true(scene.destroyHierarchyGroup(sectorGroup, false, frameCounter + 1u),
                       "Test 5 destroyHierarchyGroup(sectorGroup, false) succeeded");
            check_true(scene.destroyMesh(leafMesh, frameCounter + 1u), "Test 5 destroyMesh succeeded");
            check_true(scene.destroyMaterial(matH, frameCounter + 1u), "Test 5 destroyMaterial succeeded");
            check_true(scene.aliveHierarchyGroupCount() == 0u &&
                       scene.aliveInstanceCount() == 0u &&
                       scene.getActiveDynamicInstanceCount() == 0u,
                       "Test 5 cleaned up with 0 leaked groups/instances/dynamic counts");
            check_true(scene.validateLeafOnlyMaskInvariant(&reason),
                       ("Test 5 post-cleanup invariant failed: " + reason).c_str());
        }

        vkDeviceWaitIdle(dev);
        vkDestroyCommandPool(dev, cmdPool, nullptr);
        const uint32_t valErrors = renderer->context().getValidationErrors();
        renderer->shutdown();
        renderer.reset();
        check_true(valErrors == 0u, "Test 4 Vulkan validation errors must be 0");
    }

    // -------------------------------------------------------------------------
    // TEST 6: WP-1B Activity-Split Dual-TLAS (0 static rebuilds & tMax hit arbitration)
    // -------------------------------------------------------------------------
    std::cout << "[TEST 6] WP-1B Activity-Split Dual-TLAS (0 static rebuilds & tMax hit arbitration)..." << std::endl;
    {
        constexpr uint32_t kWidth = 128u;
        constexpr uint32_t kHeight = 128u;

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
            check_true(vkCreateCommandPool(dev, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Test 6 command pool created");

            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = cmdPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1u;
            check_true(vkAllocateCommandBuffers(dev, &allocInfo, &cmd) == VK_SUCCESS, "Test 6 command buffer allocated");
        }

        DynamicSceneRegistry& scene = renderer->scene();
        LightGPU sun{};
        sun.position = glm::vec4(0.0f, 50.0f, 50.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(3.0f, 3.0f, 3.0f, 1.0f);
        sun.normal = glm::vec4(glm::normalize(glm::vec3(0.0f, 0.25f, 0.96f)), 0.0f);
        LightHandle sunH = scene.createLight(sun);

        MaterialGPU redMat{};
        redMat.albedo = glm::vec4(0.9f, 0.05f, 0.05f, 1.0f);
        redMat.roughness = 0.9f;
        MaterialHandle redMatH = scene.createMaterial(redMat);

        MaterialGPU greenMat{};
        greenMat.albedo = glm::vec4(0.05f, 0.9f, 0.05f, 1.0f);
        greenMat.roughness = 0.9f;
        MaterialHandle greenMatH = scene.createMaterial(greenMat);

        MeshDesc wallMesh = makeDenseSphere(12u, 16u, 5.0f);
        MeshHandle wallMeshH = scene.createMesh(wallMesh);

        MeshDesc sphereMesh = makeDenseSphere(12u, 16u, 1.5f);
        MeshHandle sphereMeshH = scene.createMesh(sphereMesh);

        InstanceDesc wallDesc{};
        wallDesc.mesh = wallMeshH;
        wallDesc.material = redMatH;
        wallDesc.domain = BvhDomain::DetailOnly;
        wallDesc.activityClass = ActivityClass::QuasiStatic;
        wallDesc.transform = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -10.0f));
        InstanceHandle wallH = scene.createInstance(wallDesc);

        InstanceDesc sphereDesc{};
        sphereDesc.mesh = sphereMeshH;
        sphereDesc.material = greenMatH;
        sphereDesc.domain = BvhDomain::DetailOnly;
        sphereDesc.activityClass = ActivityClass::ActiveDynamic;
        sphereDesc.transform = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -4.0f));
        InstanceHandle sphereH = scene.createInstance(sphereDesc);

        check_true(wallH.isValid() && sphereH.isValid(), "Test 6 instances valid");
        check_true(scene.getActiveDynamicInstanceCount() == 1u, "Test 6 activeDynamicInstanceCount == 1");
        check_true(scene.getDynamicTlasInstanceCount() == 1u, "Test 6 dynamicTlasInstanceCount == 1");

        uint64_t frameCounter = 0u;
        auto renderTest6Frame = [&]() {
            const uint64_t f = frameCounter++;
            const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
            renderer->beginFrame(completed, f + 1u);

            Camera cam(glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 0.0f, -10.0f), 60.0f, 1.0f);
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
            fp.enableProxyBvh = false;
            fp.camera.viewMatrix = cam.getViewMatrix();
            fp.camera.projMatrix = cam.getProjectionMatrix();
            fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
            fp.camera.position = cam.getPosition();
            fp.camera.fovDegrees = cam.getFov();

            renderer->recordRender(fp);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Test 6 frame submit ok");
            vkQueueWaitIdle(gfxQueue);
        };

        auto readCenterPixel = [&]() -> glm::vec3 {
            Image* outImg = renderer->internalOutputImage();
            check_true(outImg != nullptr, "Test 6 output image valid");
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
            check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Test 6 readback ok");
            vkQueueWaitIdle(gfxQueue);

            readback.invalidate(0u, bytes);
            const uint64_t* packed = static_cast<const uint64_t*>(readback.map());
            const uint32_t centerIdx = (kHeight / 2u) * kWidth + (kWidth / 2u);
            const uint32_t lo = static_cast<uint32_t>(packed[centerIdx] & 0xFFFFFFFFull);
            const uint32_t hi = static_cast<uint32_t>(packed[centerIdx] >> 32u);
            const glm::vec2 rg = glm::unpackHalf2x16(lo);
            const glm::vec2 ba = glm::unpackHalf2x16(hi);
            return glm::vec3(rg.x, rg.y, ba.x);
        };

        renderTest6Frame();
        const glm::vec3 center0 = readCenterPixel();
        std::cout << "  -> Center pixel (dynamic sphere in front): ("
                  << center0.r << ", " << center0.g << ", " << center0.b << ")" << std::endl;
        check_true(center0.g > center0.r * 2.0f && center0.g > 0.05f,
                   "Test 6 closer ActiveDynamic green sphere must win tMax arbitration over QuasiStatic red wall");

        const uint32_t staticUpdates0 = renderer->tlasUpdatePipeline()->getGpuUpdateCount();
        const uint32_t dynUpdates0 = renderer->dynamicTlasUpdatePipeline()->getGpuUpdateCount();

        for (int step = 1; step <= 3; ++step) {
            const float xShift = static_cast<float>(step) * 3.0f;
            scene.updateInstanceTransform(sphereH, glm::translate(glm::mat4(1.0f), glm::vec3(xShift, 0.0f, -4.0f)));
            renderTest6Frame();
        }

        const uint32_t staticUpdates1 = renderer->tlasUpdatePipeline()->getGpuUpdateCount();
        const uint32_t dynUpdates1 = renderer->dynamicTlasUpdatePipeline()->getGpuUpdateCount();
        const glm::vec3 center1 = readCenterPixel();
        std::cout << "  -> Center pixel (after dynamic sphere moved aside): ("
                  << center1.r << ", " << center1.g << ", " << center1.b << ")"
                  << ", staticUpdates=" << (staticUpdates1 - staticUpdates0)
                  << ", dynUpdates=" << (dynUpdates1 - dynUpdates0) << std::endl;

        check_true(staticUpdates1 == staticUpdates0,
                   "Test 6 quasiStaticTlas must have 0 rebuilds when only ActiveDynamic instances move");
        check_true(dynUpdates1 > dynUpdates0,
                   "Test 6 activeDynamicTlas must update when ActiveDynamic instance moves");
        check_true(center1.r > center1.g * 2.0f && center1.r > 0.05f,
                   "Test 6 QuasiStatic red wall visible after ActiveDynamic sphere moves out of center ray");

        check_true(scene.setInstanceActivityClass(sphereH, ActivityClass::QuasiStatic),
                   "Test 6 live migration ActiveDynamic -> QuasiStatic succeeded");
        check_true(scene.getActiveDynamicInstanceCount() == 0u &&
                   scene.getInstanceDynamicTlasSlot(sphereH) == UINT32_MAX &&
                   scene.getInstanceTlasSlot(sphereH) != UINT32_MAX,
                   "Test 6 dynamic TLAS slot removed after migration to QuasiStatic");

        scene.destroyInstance(sphereH, frameCounter + 1u);
        scene.destroyInstance(wallH, frameCounter + 1u);
        scene.destroyMesh(sphereMeshH, frameCounter + 1u);
        scene.destroyMesh(wallMeshH, frameCounter + 1u);
        scene.destroyMaterial(greenMatH, frameCounter + 1u);
        scene.destroyMaterial(redMatH, frameCounter + 1u);
        scene.destroyLight(sunH, frameCounter + 1u);

        vkDeviceWaitIdle(dev);
        vkDestroyCommandPool(dev, cmdPool, nullptr);
        const uint32_t valErrors = renderer->context().getValidationErrors();
        renderer->shutdown();
        renderer.reset();
        check_true(valErrors == 0u, "Test 6 Vulkan validation errors must be 0");
    }

    // -------------------------------------------------------------------------
    // TEST 7: WP-1C Foliage-Aware Pure-Geometry Cluster-DAG & Continuous BRDF Transfer
    // -------------------------------------------------------------------------
    std::cout << "[TEST 7] WP-1C Foliage-Aware Pure-Geometry Cluster-DAG & BRDF Variance Transfer..." << std::endl;
    {
        MeshDesc foliageMesh{};
        foliageMesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
        foliageMesh.isOpaque = true;
        constexpr uint32_t kNumLeaves = 2400u;
        foliageMesh.positions.reserve(kNumLeaves * 3u);
        foliageMesh.indices.reserve(kNumLeaves * 3u);
        foliageMesh.triangles.reserve(kNumLeaves);

        auto hash01 = [](uint32_t x) -> float {
            x ^= x >> 16u;
            x *= 0x7feb352du;
            x ^= x >> 15u;
            x *= 0x846ca68bu;
            x ^= x >> 16u;
            return static_cast<float>(x & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
        };

        for (uint32_t i = 0u; i < kNumLeaves; ++i) {
            const float u1 = hash01(i * 6u + 1u);
            const float u2 = hash01(i * 6u + 2u);
            const float u3 = hash01(i * 6u + 3u);
            const float u4 = hash01(i * 6u + 4u);
            const float u5 = hash01(i * 6u + 5u);

            const float rad = 1.5f * std::cbrt(u1);
            const float cosTheta = 2.0f * u2 - 1.0f;
            const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - cosTheta * cosTheta));
            const float phi = u3 * 6.28318530f;
            const glm::vec3 center(
                rad * sinTheta * std::cos(phi),
                2.5f + rad * cosTheta,
                rad * sinTheta * std::sin(phi)
            );

            const float nCos = 2.0f * u4 - 1.0f;
            const float nSin = std::sqrt(std::max(0.0f, 1.0f - nCos * nCos));
            const float nPhi = u5 * 6.28318530f;
            const glm::vec3 n = glm::normalize(glm::vec3(
                nSin * std::cos(nPhi), nCos, nSin * std::sin(nPhi)));
            const glm::vec3 ref = (std::abs(n.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 t = glm::normalize(glm::cross(ref, n));
            const glm::vec3 b = glm::cross(n, t);

            const float leafSize = 0.06f + 0.03f * u1;
            const glm::vec3 p0 = center - t * (leafSize * 0.5f) - b * (leafSize * 0.35f);
            const glm::vec3 p1 = center + t * (leafSize * 0.5f) - b * (leafSize * 0.35f);
            const glm::vec3 p2 = center + b * (leafSize * 0.65f);

            const uint32_t baseV = static_cast<uint32_t>(foliageMesh.positions.size());
            foliageMesh.positions.push_back(glm::vec4(p0, 1.0f));
            foliageMesh.positions.push_back(glm::vec4(p1, 1.0f));
            foliageMesh.positions.push_back(glm::vec4(p2, 1.0f));
            foliageMesh.indices.push_back(baseV + 0u);
            foliageMesh.indices.push_back(baseV + 1u);
            foliageMesh.indices.push_back(baseV + 2u);

            TriangleGPU tri{};
            tri.v0.position = glm::vec4(p0, 0.0f);
            tri.v1.position = glm::vec4(p1, 1.0f);
            tri.v2.position = glm::vec4(p2, 0.5f);
            tri.v0.normal = tri.v1.normal = tri.v2.normal = glm::vec4(n, 0.0f);
            tri.v0.tangent = tri.v1.tangent = tri.v2.tangent = glm::vec4(t, 1.0f);
            tri.materialId = 0u;
            foliageMesh.triangles.push_back(tri);
        }

        const ClusterDagConfig foliageCfg = ClusterDagConfig::rtOptimal(ClusterSimplifyMode::FoliageAreaPreserving);
        const ClusterDag foliageDag = ClusterDagBuilder::build(foliageMesh, foliageCfg);

        std::string reason;
        check_true(foliageDag.validateMonotonicInvariants(&reason),
                   ("Test 7 foliage DAG monotonic invariant failed: " + reason).c_str());
        check_true(foliageDag.levelCount >= 3u, "Test 7 foliage DAG must have >= 3 levels");

        std::vector<float> levelArea(foliageDag.levelCount, 0.0f);
        std::vector<uint32_t> levelTris(foliageDag.levelCount, 0u);
        std::vector<float> levelVarSum(foliageDag.levelCount, 0.0f);
        std::vector<float> levelAoSum(foliageDag.levelCount, 0.0f);
        std::vector<uint32_t> levelNodeCount(foliageDag.levelCount, 0u);

        for (const ClusterDagNode& node : foliageDag.nodes) {
            check_true(node.level < foliageDag.levelCount, "Test 7 node level in range");
            levelArea[node.level] += node.totalSurfaceArea;
            levelTris[node.level] += static_cast<uint32_t>(node.mesh.triangles.size());
            levelVarSum[node.level] += node.normalVariance;
            levelAoSum[node.level] += node.cavityAo;
            levelNodeCount[node.level]++;
        }

        const float l0Area = levelArea[0];
        const uint32_t l0Tris = levelTris[0];
        const uint32_t rootLvl = foliageDag.levelCount - 1u;
        const float l0MeanVar = levelVarSum[0] / static_cast<float>(levelNodeCount[0]);
        const float rootMeanVar = levelVarSum[rootLvl] / static_cast<float>(levelNodeCount[rootLvl]);
        const float rootMeanAo = levelAoSum[rootLvl] / static_cast<float>(levelNodeCount[rootLvl]);

        std::cout << "  -> Foliage DAG: levels=" << foliageDag.levelCount
                  << ", L0_tris=" << l0Tris << ", root_tris=" << levelTris[rootLvl]
                  << ", L0_area=" << l0Area << ", root_area=" << levelArea[rootLvl]
                  << ", root_normVar=" << rootMeanVar << ", root_cavityAo=" << rootMeanAo << std::endl;

        check_true(levelTris[rootLvl] < static_cast<uint32_t>(0.30f * static_cast<float>(l0Tris)),
                   "Test 7 disconnected foliage root triangles < 30% of L0");

        for (uint32_t l = 0u; l < foliageDag.levelCount; ++l) {
            const float ratio = levelArea[l] / std::max(l0Area, 1e-6f);
            check_true(ratio >= 0.85f && ratio <= 1.15f,
                       "Test 7 foliage projected surface area conserved within [0.85, 1.15]");
        }

        check_true(rootMeanVar > l0MeanVar && rootMeanVar <= 0.95f,
                   "Test 7 normal variance increases monotonically across foliage simplification");
        check_true(rootMeanAo < 1.0f && rootMeanAo >= 0.35f,
                   "Test 7 cavity AO decreases smoothly into [0.35, 1.0)");
    }

    std::cout << "\n[SUCCESS] ClusterDagVirtualized passed (0 validation errors)!" << std::endl;
    return 0;
}
