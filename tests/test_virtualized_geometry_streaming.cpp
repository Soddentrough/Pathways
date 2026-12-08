// Step 3 Open-World Streaming verification CTest (pure pathways_core):
// 1. Morton Z-order MeshletClusterBuilder & grid-clustering LOD simplification checks
// 2. Screen-space error-driven atomic Coarse <-> Fine Cluster-LOD promotion & demotion
// 3. Atomic 1:1 DynamicSceneRegistry::updateInstanceMesh swap verification
// 4. Native OpenUSD Payload sector streaming (UsdStage::LoadNone -> per-sector Load/Unload)

#include "core/PathwaysRenderer.hpp"
#include "streaming/MeshletClusterBuilder.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "streaming/UsdPayloadSectorSource.hpp"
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
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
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
        tri.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        tri.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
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

MeshDesc makeBoxMesh(float halfExtent) {
    MeshDesc mesh{};
    mesh.blasPolicy = BLASBuildPolicy::StaticCompacted;
    mesh.isOpaque = true;
    const float h = halfExtent;
    mesh.positions = {
        {-h, -h, -h, 1.0f}, {h, -h, -h, 1.0f}, {h, h, -h, 1.0f}, {-h, h, -h, 1.0f},
        {-h, -h,  h, 1.0f}, {h, -h,  h, 1.0f}, {h, h,  h, 1.0f}, {-h, h,  h, 1.0f},
    };
    mesh.indices = {
        4, 5, 6, 4, 6, 7,
        1, 0, 3, 1, 3, 2,
        5, 1, 2, 5, 2, 6,
        0, 4, 7, 0, 7, 3,
        7, 6, 2, 7, 2, 3,
        0, 1, 5, 0, 5, 4
    };
    return mesh;
}

struct ScopedTempDir {
    std::filesystem::path dir;
    ~ScopedTempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(dir, ec);
        }
    }
};

#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD
void writeTextFile(const std::filesystem::path& path, const std::string& content) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    check_true(out.is_open(), "Failed to write temporary USD file");
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    check_true(static_cast<bool>(out), "Failed flushing temporary USD file");
}

std::string buildUsdSectorPayloadText(int32_t sx, int32_t sz, double sectorSize, float r, float g, float b) {
    const double ox = static_cast<double>(sx) * sectorSize;
    const double oz = static_cast<double>(sz) * sectorSize;
    const double cx = ox + 0.5 * sectorSize;
    const double cz = oz + 0.5 * sectorSize;

    // Dense 8x8 subdivided monument prism (>120 tris) so UsdPayloadSectorSource triggers Cluster-LOD
    const MeshDesc monument = makeDenseSphere(8u, 10u, 8.0f);

    std::ostringstream ss;
    ss << "#usda 1.0\n(\n    defaultPrim = \"SectorRoot\"\n    metersPerUnit = 1.0\n    upAxis = \"Y\"\n)\n\n"
       << "def Xform \"SectorRoot\" {\n"
       << "    def Material \"SectorMat\" {\n"
       << "        token outputs:surface.connect = </SectorRoot/SectorMat/PreviewSurface.outputs:surface>\n"
       << "        def Shader \"PreviewSurface\" {\n"
       << "            uniform token info:id = \"UsdPreviewSurface\"\n"
       << "            color3f inputs:diffuseColor = (" << r << ", " << g << ", " << b << ")\n"
       << "            float inputs:roughness = 0.6\n"
       << "            float inputs:metallic = 0.1\n"
       << "            token outputs:surface\n"
       << "        }\n"
       << "    }\n\n"
       << "    def Mesh \"Floor\" {\n"
       << "        rel material:binding = </SectorRoot/SectorMat>\n"
       << "        int[] faceVertexCounts = [4]\n"
       << "        int[] faceVertexIndices = [0, 1, 2, 3]\n"
       << "        point3f[] points = [(" << ox << ", 0, " << oz << "), (" << (ox + sectorSize) << ", 0, " << oz
       << "), (" << (ox + sectorSize) << ", 0, " << (oz + sectorSize) << "), (" << ox << ", 0, " << (oz + sectorSize) << ")]\n"
       << "        normal3f[] normals = [(0, 1, 0), (0, 1, 0), (0, 1, 0), (0, 1, 0)] (interpolation = \"vertex\")\n"
       << "    }\n\n"
       << "    def Mesh \"Monument\" {\n"
       << "        rel material:binding = </SectorRoot/SectorMat>\n"
       << "        double3 xformOp:translate = (" << cx << ", 8.0, " << cz << ")\n"
       << "        uniform token[] xformOpOrder = [\"xformOp:translate\"]\n"
       << "        int[] faceVertexCounts = [";
    const size_t triCount = monument.indices.size() / 3u;
    for (size_t t = 0; t < triCount; ++t) {
        if (t > 0) ss << ", ";
        ss << "3";
    }
    ss << "]\n        int[] faceVertexIndices = [";
    for (size_t i = 0; i < monument.indices.size(); ++i) {
        if (i > 0) ss << ", ";
        ss << monument.indices[i];
    }
    ss << "]\n        point3f[] points = [";
    for (size_t i = 0; i < monument.positions.size(); ++i) {
        if (i > 0) ss << ", ";
        const glm::vec4& p = monument.positions[i];
        ss << "(" << p.x << ", " << p.y << ", " << p.z << ")";
    }
    ss << "]\n    }\n}\n";
    return ss.str();
}
#endif

} // namespace

int main() {
    std::cout << "=== Step 3: Virtualized Meshlet-Cluster LOD & OpenUSD Payload Streaming Test ===" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: MeshletClusterBuilder Unit Verification
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] MeshletClusterBuilder spatial Morton partitioning & grid LOD..." << std::endl;
    {
        const MeshDesc denseSphere = makeDenseSphere(14u, 16u, 5.0f);
        const uint32_t origTris = static_cast<uint32_t>(denseSphere.triangles.size());
        check_true(origTris >= 384u, "Dense test sphere has >= 384 triangles");

        MeshletClusterConfig cfg{};
        cfg.maxTrianglesPerMeshlet = 64u;
        cfg.meshletsPerClusterPage = 2u;
        cfg.minTrianglesForClustering = 96u;
        cfg.coarseTargetRatio = 0.25f;

        const BuiltClusterLodGroup built = MeshletClusterBuilder::buildClusterLodGroup(denseSphere, cfg);
        check_true(!built.meshletBounds.empty(), "Meshlet bounds generated");
        check_true(built.fineClusterPages.size() >= 2u, "Multiple fine cluster pages created");
        check_true(built.coarseErrorMeters > 0.0, "Positive coarse geometric error bound computed");

        uint32_t totalFineTris = 0u;
        for (const MeshDesc& page : built.fineClusterPages) {
            check_true(!page.triangles.empty() && !page.positions.empty() && !page.indices.empty(),
                       "Each cluster page has valid geometry buffers");
            totalFineTris += static_cast<uint32_t>(page.triangles.size());
        }
        check_true(totalFineTris == origTris, "Fine cluster pages conserve exact total triangle count");

        for (const MeshletBounds& mb : built.meshletBounds) {
            check_true(mb.triangleCount >= 1u && mb.triangleCount <= cfg.maxTrianglesPerMeshlet,
                       "Every meshlet respects maxTrianglesPerMeshlet cap");
            check_true(mb.radius > 0.0f && std::isfinite(mb.radius), "Meshlet bounding sphere is valid");
        }

        const uint32_t coarseTris = static_cast<uint32_t>(built.coarseMesh.triangles.size());
        check_true(coarseTris >= 4u && coarseTris < origTris,
                   "Coarse LOD proxy has valid decimated triangle count < original");
        std::cout << "  -> origTris=" << origTris << ", coarseTris=" << coarseTris
                  << ", finePages=" << built.fineClusterPages.size()
                  << ", meshlets=" << built.meshletBounds.size()
                  << ", coarseError=" << built.coarseErrorMeters << " m" << std::endl;
    }

    // -------------------------------------------------------------------------
    // Shared Headless PathwaysRenderer Setup (with Vulkan Validation Enabled)
    // -------------------------------------------------------------------------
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
    {
        LightGPU sun{};
        sun.position = glm::vec4(0.0f, 100.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        sun.emission = glm::vec4(3.0f, 2.9f, 2.7f, 1.0f);
        sun.normal = glm::vec4(glm::normalize(glm::vec3(0.4f, 0.85f, 0.35f)), 0.0f);
        scene.createLight(sun);
    }

    uint64_t frameCounter = 0u;
    auto renderOneFrame = [&](WorldStreamer* activeStreamer,
                              const glm::dvec3& camWorldPos,
                              const glm::dvec3& lookTargetWorld) {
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

    auto readBackPixels = [&]() -> std::vector<glm::vec4> {
        Image* outImg = renderer->internalOutputImage();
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
        std::vector<glm::vec4> pixels(size_t(kWidth) * kHeight);
        for (size_t i = 0; i < pixels.size(); ++i) {
            const uint32_t lo = static_cast<uint32_t>(packed[i] & 0xFFFFFFFFull);
            const uint32_t hi = static_cast<uint32_t>(packed[i] >> 32u);
            const glm::vec2 rg = glm::unpackHalf2x16(lo);
            const glm::vec2 ba = glm::unpackHalf2x16(hi);
            pixels[i] = glm::vec4(rg.x, rg.y, ba.x, ba.y);
        }
        return pixels;
    };

    auto countLit = [](const std::vector<glm::vec4>& px) {
        uint32_t lit = 0u;
        for (const auto& c : px) {
            if (std::isfinite(c.r) && std::isfinite(c.g) && std::isfinite(c.b) &&
                std::max({ c.r, c.g, c.b }) > 0.01f) {
                lit++;
            }
        }
        return lit;
    };

    // -------------------------------------------------------------------------
    // TEST 2: Screen-Space Error-Driven Atomic Cluster-LOD Promotion & Demotion
    // -------------------------------------------------------------------------
    std::cout << "[TEST 2] Live Cluster-LOD promotion & demotion in WorldStreamer..." << std::endl;
    {
        ProceduralWorldConfig wCfg{};
        wCfg.sectorSizeMeters = 128.0;
        wCfg.terrainSubdivisions = 10u;
        wCfg.buildingsPerSector = 2u;
        wCfg.foliageClustersPerSector = 2u;
        wCfg.localLightsPerSector = 1u;
        wCfg.enableMeshletClusterLods = true;
        ProceduralWorldGenerator worldGen(wCfg);

        WorldStreamerConfig sCfg{};
        sCfg.loadRadiusSectors = 0;       // Single sector (0,0) for clean isolated LOD verification
        sCfg.unloadRadiusSectors = 1;
        sCfg.highResTexRadiusSectors = 0;
        sCfg.lodPromoteErrorPx = 8.0f;    // Promote when screen-space geometric error > 8 px
        sCfg.lodDemoteErrorPx = 4.0f;     // Demote when < 4 px
        sCfg.viewportHeightPx = 1080.0f;
        sCfg.cameraFovDegrees = 60.0f;

        WorldStreamer streamer(scene, worldGen, sCfg);

        const double groundCenter = ProceduralWorldGenerator::sampleHeight(wCfg.worldSeed, 64.0, 64.0);
        const glm::dvec3 heroTarget(64.0, groundCenter + 6.0, 64.0);
        const glm::dvec3 farCam(64.0, groundCenter + 450.0, 64.5);
        const glm::dvec3 nearCam(64.0, groundCenter + 7.5, 79.0);

        // Phase A: Far altitude -> coarse only
        for (int i = 0; i < 120; ++i) {
            renderOneFrame(&streamer, farCam, heroTarget);
            if (i >= 1 && streamer.stats().residentSectors >= 1u && streamer.stats().activeClusterGroups >= 1u) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check_true(streamer.stats().activeClusterGroups >= 1u, "Sector cluster LOD group registered");
        check_true(streamer.stats().residentSectors >= 1u, "Coarse sector became Resident");
        check_true(streamer.stats().fineClustersResident == 0u, "Far view must keep fine cluster pages unloaded (CoarseOnly)");
        const VkDeviceSize vramCoarse = scene.getTrackedStreamingVramBytes();
        const uint32_t litFar = countLit(readBackPixels());
        check_true(litFar > 200u, "Far view renders coarse world geometry cleanly");

        // Phase B: Close approach -> promote fine cluster pages atomically
        for (int i = 0; i < 120; ++i) {
            renderOneFrame(&streamer, nearCam, heroTarget);
            check_true(countLit(readBackPixels()) > 500u, "Near view must never go black during atomic LOD flip");
            if (i >= 1 && streamer.stats().clusterPromotionsTotal >= 1u && streamer.stats().fineClustersResident >= 2u) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check_true(streamer.stats().clusterPromotionsTotal >= 1u, "Close camera promoted cluster group to FineActive");
        check_true(streamer.stats().fineClustersResident >= 2u, "Fine cluster pages are resident");
        const VkDeviceSize vramFine = scene.getTrackedStreamingVramBytes();
        check_true(vramFine > vramCoarse, "Fine cluster pages increased resident VRAM");

        // Phase C: Retreat far away -> demote back to coarse and reclaim fine VRAM
        for (int i = 0; i < 60; ++i) {
            renderOneFrame(&streamer, farCam, heroTarget);
            if (streamer.stats().clusterDemotionsTotal >= 1u && streamer.stats().fineClustersResident == 0u) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check_true(streamer.stats().clusterDemotionsTotal >= 1u, "Far retreat demoted cluster group back to CoarseOnly");
        check_true(streamer.stats().fineClustersResident == 0u, "Fine cluster pages released after demotion");
        const VkDeviceSize vramReclaimed = scene.getTrackedStreamingVramBytes();
        check_true(vramReclaimed < vramFine, "Fine cluster VRAM reclaimed after demotion");

        std::cout << "  -> Cluster LOD stats: promotions=" << streamer.stats().clusterPromotionsTotal
                  << ", demotions=" << streamer.stats().clusterDemotionsTotal
                  << ", VRAM coarse=" << (vramCoarse / 1024.0) << " KB -> fine=" << (vramFine / 1024.0)
                  << " KB -> reclaimed=" << (vramReclaimed / 1024.0) << " KB" << std::endl;

        streamer.shutdown(frameCounter + 2u);
        for (int d = 0; d < 6; ++d) {
            renderOneFrame(nullptr, farCam, heroTarget);
        }
        check_true(scene.getTrackedStreamingVramBytes() == 0ull, "Test 2 unloaded cleanly to 0 VRAM");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Direct Atomic Instance Mesh Swap (updateInstanceMesh)
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] Direct DynamicSceneRegistry::updateInstanceMesh check..." << std::endl;
    {
        renderer->setWorldOrigin(glm::dvec3(0.0));
        MeshHandle meshA = scene.createMesh(makeBoxMesh(0.4f));
        MeshHandle meshB = scene.createMesh(makeDenseSphere(6u, 8u, 1.4f));

        MaterialGPU brightMatDesc{};
        brightMatDesc.albedo = glm::vec4(0.15f, 0.90f, 0.25f, 1.0f);
        brightMatDesc.roughness = 0.6f;
        MaterialHandle brightMat = scene.createMaterial(brightMatDesc);

        InstanceHandle inst = scene.createInstance({ .mesh = meshA, .material = brightMat });
        check_true(inst.isValid(), "Swap test instance created");

        auto countGreenForeground = [](const std::vector<glm::vec4>& px) {
            uint32_t hits = 0u;
            for (const auto& c : px) {
                if (std::isfinite(c.g) && c.g > 0.15f && c.g > c.r * 2.0f && c.g > c.b * 1.5f) {
                    hits++;
                }
            }
            return hits;
        };

        const glm::dvec3 camP(0.0, 0.0, 3.5);
        const glm::dvec3 tgtP(0.0, 0.0, 0.0);
        renderOneFrame(nullptr, camP, tgtP);
        const uint32_t litSmall = countGreenForeground(readBackPixels());

        check_true(scene.updateInstanceMesh(inst, meshB), "updateInstanceMesh succeeded atomically");
        renderOneFrame(nullptr, camP, tgtP);
        const uint32_t litLarge = countGreenForeground(readBackPixels());
        std::cout << "  -> Atomic mesh swap green silhouette pixels: smallBox=" << litSmall
                  << " -> largeSphere=" << litLarge << std::endl;
        check_true(litSmall > 20u && litLarge > litSmall * 2u,
                   "Swapped mesh expanded green traced silhouette immediately");

        scene.destroyInstance(inst, frameCounter + 2u);
        scene.destroyMaterial(brightMat, frameCounter + 2u);
        scene.destroyMesh(meshA, frameCounter + 2u);
        scene.destroyMesh(meshB, frameCounter + 2u);
        for (int d = 0; d < 6; ++d) {
            renderOneFrame(nullptr, camP, tgtP);
        }
        check_true(scene.getTrackedStreamingVramBytes() == 0ull, "Test 3 resources freed cleanly");
    }

    // -------------------------------------------------------------------------
    // TEST 4: Native OpenUSD Payload Sector Streaming
    // -------------------------------------------------------------------------
#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD
    std::cout << "[TEST 4] Native OpenUSD Payload sector streaming (UsdStage::LoadNone + Load/Unload)..." << std::endl;
    {
        ScopedTempDir tempDir{};
        tempDir.dir = std::filesystem::temp_directory_path() / "pathways_usd_payload_stream_test";
        std::error_code ec;
        std::filesystem::remove_all(tempDir.dir, ec);
        std::filesystem::create_directories(tempDir.dir);

        constexpr double kUsdSectorSize = 128.0;
        writeTextFile(tempDir.dir / "sector_0_0.usda", buildUsdSectorPayloadText(0, 0, kUsdSectorSize, 0.85f, 0.25f, 0.20f));
        writeTextFile(tempDir.dir / "sector_1_0.usda", buildUsdSectorPayloadText(1, 0, kUsdSectorSize, 0.20f, 0.80f, 0.30f));
        writeTextFile(tempDir.dir / "sector_0_1.usda", buildUsdSectorPayloadText(0, 1, kUsdSectorSize, 0.20f, 0.35f, 0.90f));
        writeTextFile(tempDir.dir / "sector_1_1.usda", buildUsdSectorPayloadText(1, 1, kUsdSectorSize, 0.90f, 0.78f, 0.15f));

        std::string rootUsda =
            "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1.0\n    upAxis = \"Y\"\n)\n\n"
            "def Xform \"World\" {\n"
            "    def Xform \"Sector_0_0\" (\n        prepend payload = @./sector_0_0.usda@\n    ) {}\n"
            "    def Xform \"Sector_1_0\" (\n        prepend payload = @./sector_1_0.usda@\n    ) {}\n"
            "    def Xform \"Sector_0_1\" (\n        prepend payload = @./sector_0_1.usda@\n    ) {}\n"
            "    def Xform \"Sector_1_1\" (\n        prepend payload = @./sector_1_1.usda@\n    ) {}\n"
            "}\n";
        const std::filesystem::path rootPath = tempDir.dir / "world.usda";
        writeTextFile(rootPath, rootUsda);

        UsdPayloadWorldConfig uCfg{};
        uCfg.rootStagePath = rootPath.string();
        uCfg.sectorSizeMeters = kUsdSectorSize;
        uCfg.enableMeshletClusterLods = true;
        uCfg.clusterConfig.maxTrianglesPerMeshlet = 64u;
        uCfg.clusterConfig.meshletsPerClusterPage = 1u;
        uCfg.clusterConfig.minTrianglesForClustering = 96u;

        UsdPayloadSectorSource usdSource(uCfg);
        check_true(usdSource.isOpen(), "UsdPayloadSectorSource opened root stage");
        check_true(usdSource.indexedSectorCount() == 4u, "UsdPayloadSectorSource indexed all 4 unloaded payload sectors");

        {
            const SectorPayload probe = usdSource.generateSector({ 0, 0 });
            std::cout << "  -> USD probe sector (0,0): meshes=" << probe.meshes.size()
                      << ", clusterGroups=" << probe.clusterLodGroups.size()
                      << ", materials=" << probe.materials.size() << std::endl;
            check_true(!probe.meshes.empty(), "USD probe extracted Floor mesh");
            check_true(!probe.clusterLodGroups.empty(), "USD probe extracted Cluster-LOD Monument mesh");
            check_true(!probe.materials.empty() && probe.materials[0].material.albedo.r > 0.7f,
                       "USD probe extracted red UsdPreviewSurface material");
        }

        WorldStreamerConfig sCfg{};
        sCfg.loadRadiusSectors = 0;
        sCfg.unloadRadiusSectors = 0;
        sCfg.lodPromoteErrorPx = 3.0f;
        sCfg.lodDemoteErrorPx = 1.5f;
        sCfg.originRebaseThresholdMeters = 100.0;

        WorldStreamer usdStreamer(scene, usdSource, sCfg);

        auto countWarmForegroundRed = [](const std::vector<glm::vec4>& px) {
            uint32_t hits = 0u;
            for (const auto& c : px) {
                if (std::isfinite(c.r) && c.r > 0.15f && c.r > c.b * 1.5f) {
                    hits++;
                }
            }
            return hits;
        };
        auto countWarmForegroundYellow = [](const std::vector<glm::vec4>& px) {
            uint32_t hits = 0u;
            for (const auto& c : px) {
                if (std::isfinite(c.r) && c.r > 0.15f && c.g > 0.12f && c.r > c.b * 1.5f) {
                    hits++;
                }
            }
            return hits;
        };

        auto settleUsdSector = [&](const glm::dvec3& cam, const glm::dvec3& tgt, uint64_t expectedPromotions) {
            for (int iter = 0; iter < 200; ++iter) {
                renderOneFrame(&usdStreamer, cam, tgt);
                const auto& st = usdStreamer.stats();
                if (st.residentSectors == 1u && st.clusterPromotionsTotal >= expectedPromotions) {
                    renderOneFrame(&usdStreamer, cam, tgt);
                    return;
                }
                if (st.generatingSectors > 0u) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        };

        // Stream Sector (0,0) near its monument
        const glm::dvec3 cam00(64.0, 14.0, 90.0);
        const glm::dvec3 tgt00(64.0, 8.0, 64.0);
        settleUsdSector(cam00, tgt00, 1u);
        if (usdStreamer.stats().residentSectors != 1u) {
            const auto& st = usdStreamer.stats();
            std::cerr << "  -> USD Sector (0,0) settle stats: active=" << st.activeSectors
                      << ", generating=" << st.generatingSectors
                      << ", streaming=" << st.streamingSectors
                      << ", resident=" << st.residentSectors
                      << ", promotions=" << st.clusterPromotionsTotal
                      << ", fineRes=" << st.fineClustersResident << std::endl;
        }
        check_true(usdStreamer.stats().residentSectors == 1u, "USD Sector (0,0) streamed cleanly");
        check_true(usdStreamer.stats().clusterPromotionsTotal >= 1u, "USD monument promoted fine cluster pages");
        const uint32_t litUsd00 = countWarmForegroundRed(readBackPixels());
        check_true(litUsd00 > 200u, "USD Sector (0,0) rendered red monument & terrain pixels");

        // Move to Sector (1,1) -> unloads (0,0), loads & renders (1,1)
        const glm::dvec3 cam11(192.0, 14.0, 218.0);
        const glm::dvec3 tgt11(192.0, 8.0, 192.0);
        settleUsdSector(cam11, tgt11, 2u);
        if (usdStreamer.stats().residentSectors != 1u) {
            const auto& st = usdStreamer.stats();
            std::cerr << "  -> USD Sector (1,1) settle stats: active=" << st.activeSectors
                      << ", generating=" << st.generatingSectors
                      << ", streaming=" << st.streamingSectors
                      << ", resident=" << st.residentSectors
                      << ", unloaded=" << st.sectorsUnloadedTotal << std::endl;
        }
        check_true(usdStreamer.stats().sectorsUnloadedTotal >= 1u, "USD Sector (0,0) unloaded cleanly on crossing");
        check_true(usdStreamer.stats().residentSectors == 1u, "USD Sector (1,1) became Resident");
        const uint32_t litUsd11 = countWarmForegroundYellow(readBackPixels());
        std::cout << "  -> USD Payload sectors foreground pixels: (0,0)=" << litUsd00
                  << ", (1,1)=" << litUsd11
                  << ", loadedTotal=" << usdStreamer.stats().sectorsLoadedTotal
                  << ", unloadedTotal=" << usdStreamer.stats().sectorsUnloadedTotal << std::endl;
        check_true(litUsd11 > 200u, "USD Sector (1,1) rendered gold monument & terrain pixels");

        usdStreamer.shutdown(frameCounter + 2u);
        for (int d = 0; d < 6; ++d) {
            renderOneFrame(nullptr, cam11, tgt11);
        }
        check_true(scene.aliveMeshCount() == 0u && scene.aliveInstanceCount() == 0u &&
                   scene.getTrackedStreamingVramBytes() == 0ull,
                   "USD Payload streamer unloaded cleanly with 0 leaked resources");
    }
#else
    std::cout << "[TEST 4] Skipped (built without PATHWAYS_ENABLE_USD)" << std::endl;
#endif

    vkDeviceWaitIdle(dev);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    const uint32_t valErrors = renderer->context().getValidationErrors();
    renderer->shutdown();
    renderer.reset();

    check_true(valErrors == 0u, "Vulkan validation errors must be 0");
    std::cout << "\n[SUCCESS] Virtualized Meshlet-Cluster LOD & OpenUSD Payload Streaming passed (0 validation errors)!" << std::endl;
    return 0;
}
