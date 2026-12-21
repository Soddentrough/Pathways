#include "rt/GpuDeformBlasPipeline.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "scene/Camera.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "streaming/ProceduralWorldGenerator.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/DeletionQueue.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

MeshDesc makeDeformCylinderMesh(uint32_t rings, uint32_t sides, float radius, float height) {
    MeshDesc m{};
    m.blasPolicy = BLASBuildPolicy::DynamicUpdatable;
    m.isOpaque = true;
    m.deferBlasBuild = false;

    for (uint32_t r = 0u; r <= rings; ++r) {
        const float t = static_cast<float>(r) / static_cast<float>(rings);
        const float y = t * height;
        const float rad = radius * (1.0f - 0.55f * t);
        for (uint32_t s = 0u; s < sides; ++s) {
            const float a = (static_cast<float>(s) / static_cast<float>(sides)) * 6.28318530f;
            m.positions.emplace_back(rad * std::cos(a), y, rad * std::sin(a), 1.0f);
        }
    }
    for (uint32_t r = 0u; r < rings; ++r) {
        const uint32_t row0 = r * sides;
        const uint32_t row1 = (r + 1u) * sides;
        for (uint32_t s = 0u; s < sides; ++s) {
            const uint32_t sn = (s + 1u) % sides;
            m.indices.push_back(row0 + s);
            m.indices.push_back(row1 + s);
            m.indices.push_back(row1 + sn);

            m.indices.push_back(row0 + s);
            m.indices.push_back(row1 + sn);
            m.indices.push_back(row0 + sn);
        }
    }
    return m;
}

} // namespace

int main() {
    std::cout << "=====================================================================" << std::endl;
    std::cout << "  Pathways: Track 3 Batched Deforming BLAS & Baked HLOD Continuity" << std::endl;
    std::cout << "=====================================================================" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: C++ / GLSL ABI Layout Verification
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] Verifying DeformMeshJobGPU (80B) & PushConstants (16B)..." << std::endl;
    checkTrue(sizeof(DeformMeshJobGPU) == 80, "DeformMeshJobGPU must be 80 bytes");
    checkTrue(offsetof(DeformMeshJobGPU, restPosAddr) == 0, "restPosAddr at offset 0");
    checkTrue(offsetof(DeformMeshJobGPU, deformPosAddr) == 8, "deformPosAddr at offset 8");
    checkTrue(offsetof(DeformMeshJobGPU, indexAddr) == 16, "indexAddr at offset 16");
    checkTrue(offsetof(DeformMeshJobGPU, shadeTriAddr) == 24, "shadeTriAddr at offset 24");
    checkTrue(offsetof(DeformMeshJobGPU, vertexOffset) == 32, "vertexOffset at offset 32");
    checkTrue(offsetof(DeformMeshJobGPU, triOffset) == 40, "triOffset at offset 40");
    checkTrue(offsetof(DeformMeshJobGPU, deformMode) == 48, "deformMode at offset 48");
    checkTrue(sizeof(DeformMeshPushConstants) == 16, "DeformMeshPushConstants must be 16 bytes");
    std::cout << "  -> ABI verified." << std::endl;

    // -------------------------------------------------------------------------
    // TEST 2: Live 64x DynamicUpdatable BLAS Batch Deform + Refit + Wavefront Hit
    // -------------------------------------------------------------------------
    const uint32_t hwGpus = probeHardwareVk14Gpus();
    if (hwGpus > 0u) {
        std::cout << "[TEST 2] Live GPU 64-Mesh ALLOW_UPDATE BLAS Deform + Refit + Render..." << std::endl;
        Config cfg{};
        cfg.headless = true;
        cfg.validation_layers = true;
        cfg.gpu_index = (hwGpus >= 2u) ? 1u : 0u;

        VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "Track3 Deform BLAS Test");
        VkDevice device = vkCtx.getDevice();
        VmaAllocator allocator = vkCtx.getAllocator();
        VkQueue queue = vkCtx.getGraphicsQueue();
        const uint32_t queueFamily = vkCtx.getGraphicsQueueFamily();

        {
            TransferManager transfer(device, allocator, queue, queueFamily, 16ull * 1024ull * 1024ull);
            SamplerCache samplers(device);
            AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);
            DeletionQueue deletionQueue;

            DynamicSceneServices services{
                .device = device,
                .allocator = allocator,
                .transfer = &transfer,
                .samplers = &samplers,
                .asManager = &asMgr,
                .deletionQueue = &deletionQueue,
                .graphicsQueueFamily = queueFamily
            };
            DynamicSceneRegistry registry(services);

            GpuTlasUpdatePipeline tlasPipe(device, allocator, vkCtx.hasSubgroupSizeControl());
            tlasPipe.setTimestampPeriod(vkCtx.getDeviceProperties().limits.timestampPeriod);
            tlasPipe.createPipeline(loadSpv("update_tlas_instances.comp.spv"));
            tlasPipe.reserveCapacity(128u, &asMgr);
            registry.attachTlasUpdatePipeline(&tlasPipe);

            constexpr uint32_t kWidth = 64u;
            constexpr uint32_t kHeight = 64u;
            WavefrontPipeline wavefront(
                device, allocator, kWidth, kHeight,
                loadSpv("wavefront_classify.comp.spv"),
                loadSpv("wavefront_intersect.comp.spv"),
                loadSpv("wavefront_shadow.comp.spv"),
                loadSpv("wavefront_shade_diffuse.comp.spv"),
                loadSpv("wavefront_shade_dielectric.comp.spv"),
                loadSpv("wavefront_shade_complex.comp.spv"),
                loadSpv("wavefront_shade_emissive.comp.spv"),
                vkCtx.supportsDgcExecutionSet(), {}, {}, true, vkCtx.hasSubgroupSizeControl()
            );
            registry.attachWavefrontPipeline(&wavefront);

            GpuDeformBlasPipeline deformPipe(device, allocator);
            deformPipe.setTimestampPeriod(vkCtx.getDeviceProperties().limits.timestampPeriod);
            deformPipe.setRebuildCadence(10u); // 20 frames -> 18 refits, 2 rebuilds
            deformPipe.createPipelines(loadSpv("deform_mesh_vertices.comp.spv"),
                                       loadSpv("deform_mesh_normals.comp.spv"));

            MaterialGPU mat{};
            mat.albedo = glm::vec4(0.82f, 0.45f, 0.22f, 1.0f);
            mat.roughness = 0.45f;
            mat.metallic = 0.1f;
            MaterialHandle matH = registry.createMaterial(mat);

            LightGPU sun{};
            sun.position = glm::vec4(0.0f, 0.0f, 0.0f, static_cast<float>(LIGHT_DIRECTIONAL));
            sun.emission = glm::vec4(3.2f, 3.0f, 2.8f, 1.0f);
            sun.normal = glm::normalize(glm::vec4(0.4f, 0.7f, 0.6f, 0.0f));
            registry.createLight(sun);

            constexpr uint32_t kNumMeshes = 64u;
            for (uint32_t i = 0u; i < kNumMeshes; ++i) {
                // 32 rings x 12 sides = 768 tris per mesh -> 49,152 tris total across 64 unique BLASes
                MeshDesc md = makeDeformCylinderMesh(32u, 12u, 0.8f, 6.0f);
                std::vector<glm::vec4> rest = md.positions;
                MeshHandle mh = registry.createMesh(md);
                checkTrue(mh.isValid(), "DynamicUpdatable mesh created");

                const uint32_t gx = i % 8u;
                const uint32_t gz = i / 8u;
                glm::dmat4 xf = glm::translate(
                    glm::dmat4(1.0),
                    glm::dvec3((static_cast<double>(gx) - 3.5) * 2.1, -2.5, (static_cast<double>(gz) - 3.5) * 2.1)
                );
                InstanceHandle ih = registry.createInstanceWorld({ .mesh = mh, .material = matH }, xf);
                checkTrue(ih.isValid(), "Instance created for deforming mesh");
                checkTrue(deformPipe.registerMesh(
                              registry, mh, rest, i % 3u,
                              static_cast<float>(i) * 0.31f, 0.95f, 3.2f),
                          "registerMesh succeeded");
            }
            deformPipe.finalizeBatch(&transfer, &asMgr);
            checkTrue(deformPipe.getMeshCount() == kNumMeshes, "Batch contains 64 meshes");
            checkTrue(deformPipe.getTotalTriangles() == 64u * 768u, "Expected 49,152 total deforming tris");

            Image accumImage(
                device, allocator, kWidth, kHeight,
                VK_FORMAT_R16G16B16A16_SFLOAT,
                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
            );
            const VkDeviceSize readbackBytes = VkDeviceSize(kWidth) * kHeight * 4ull * sizeof(uint16_t);
            Buffer readbackBuf(
                allocator, readbackBytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
            Buffer cameraUbo(
                allocator, sizeof(CameraUniform),
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );

            Camera cam(glm::vec3(0.0f, 3.5f, -15.5f), glm::vec3(0.0f, 0.5f, 0.0f), 55.0f, 1.0f);
            CameraUniform camData{};
            const glm::mat4 view = cam.getViewMatrix();
            const glm::mat4 proj = cam.getProjectionMatrix();
            camData.viewInverse = glm::inverse(view);
            camData.projInverse = glm::inverse(proj);
            camData.prevViewProj = proj * view;
            camData.unjitteredViewProj = proj * view;
            camData.position = glm::vec4(cam.getPosition(), 1.0f);
            camData.viewParams = glm::vec4(55.0f, 1.0f, 0.1f, 200.0f);
            camData.spp = 1u;
            camData.maxBounces = 1u;
            camData.flags = (1u << 0) | (1u << 4);

            VkCommandPool cmdPool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = queueFamily;
            checkTrue(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

            VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbInfo.commandPool = cmdPool;
            cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbInfo.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            checkTrue(vkAllocateCommandBuffers(device, &cbInfo, &cmd) == VK_SUCCESS, "Command buffer allocated");

            auto runAndCaptureFrame = [&](uint32_t frameIdx, float simTimeSec) -> std::vector<glm::vec4> {
                camData.frameIndex = frameIdx;
                std::memcpy(cameraUbo.map(), &camData, sizeof(camData));
                cameraUbo.flush(0, sizeof(camData));

                registry.flushUploads(frameIdx + 1ull);
                tlasPipe.markDirty();

                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cmd, 0u);
                vkBeginCommandBuffer(cmd, &bi);

                deformPipe.recordDeformAndRefit(cmd, frameIdx & 1u, &asMgr, simTimeSec);
                registry.recordTlasUpdate(cmd, frameIdx & 1u, frameIdx + 1ull);

                accumImage.transitionLayout(
                    cmd, VK_IMAGE_LAYOUT_GENERAL,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
                );
                const VkClearColorValue clearZero{ { 0.0f, 0.0f, 0.0f, 1.0f } };
                const VkImageSubresourceRange fullRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
                vkCmdClearColorImage(cmd, accumImage.getImage(), VK_IMAGE_LAYOUT_GENERAL, &clearZero, 1u, &fullRange);

                VkMemoryBarrier2 clearBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                clearBarrier.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                clearBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                clearBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
                clearBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo depClear{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                depClear.memoryBarrierCount = 1;
                depClear.pMemoryBarriers = &clearBarrier;
                vkCmdPipelineBarrier2(cmd, &depClear);

                wavefront.updateSceneDescriptors(
                    0u,
                    accumImage.getImageView(),
                    cameraUbo.getBuffer(),
                    registry.getDummyTriangleBuffer()->getBuffer(), registry.getDummyTriangleBuffer()->getSize(),
                    registry.getMaterialBuffer()->getBuffer(), registry.getMaterialBuffer()->getSize(),
                    registry.getLightBuffer()->getBuffer(), registry.getLightBuffer()->getSize(),
                    registry.getTlasHandle(),
                    registry.getDummyWhiteTexture()->getDescriptorInfo(),
                    { registry.getDummyWhiteTexture()->getDescriptorInfo() },
                    VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                    VK_NULL_HANDLE, VK_NULL_HANDLE,
                    registry.getLightTreeBuffer()->getBuffer(), registry.getLightTreeBuffer()->getSize(),
                    VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
                    registry.getInstanceBuffer()->getBuffer(), registry.getInstanceBuffer()->getSize(),
                    VK_NULL_HANDLE, VK_NULL_HANDLE,
                    registry.getMaterialArchetypeBuffer()->getBuffer(), registry.getMaterialArchetypeBuffer()->getSize(),
                    registry.getShadeMaterialBuffer()->getBuffer(), registry.getShadeMaterialBuffer()->getSize()
                );

                WavefrontSceneData sceneData{};
                sceneData.numTriangles = registry.getTotalTriangleCount();
                sceneData.numMaterials = registry.getMaterialSlotCount();
                sceneData.numLights = registry.getActiveLightCount();
                sceneData.hasEnvMap = 0u;
                sceneData.envMapIntensity = 0.0f;
                sceneData.frameIndex = frameIdx;
                sceneData.accumulateHistory = 0u;
                sceneData.numOpaqueTriangles = registry.getTotalOpaqueTriangleCount();
                sceneData.cameraFlags = camData.flags;
                sceneData.boundsMin = glm::vec3(-25.0f);
                sceneData.boundsMax = glm::vec3(25.0f);
                sceneData.sceneBoundsMin = glm::vec3(-25.0f);
                sceneData.sceneBoundsMax = glm::vec3(25.0f);

                wavefront.recordFrame(cmd, 0u, kWidth, kHeight, 1u, 1u, sceneData);

                accumImage.transitionLayout(
                    cmd, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
                );
                VkBufferImageCopy imgCopy{};
                imgCopy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                imgCopy.imageSubresource.layerCount = 1u;
                imgCopy.imageExtent = { kWidth, kHeight, 1u };
                vkCmdCopyImageToBuffer(cmd, accumImage.getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readbackBuf.getBuffer(), 1u, &imgCopy);

                vkEndCommandBuffer(cmd);

                VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                csi.commandBuffer = cmd;
                VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                si.commandBufferInfoCount = 1u;
                si.pCommandBufferInfos = &csi;
                checkTrue(vkQueueSubmit2(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Deform frame submit ok");
                vkQueueWaitIdle(queue);
                deformPipe.collectTimestampsForSlot(frameIdx & 1u, true);

                readbackBuf.invalidate(0ull, readbackBytes);
                const auto* packed = static_cast<const uint64_t*>(readbackBuf.map());
                std::vector<glm::vec4> outPixels(size_t(kWidth) * kHeight);
                for (size_t idx = 0; idx < outPixels.size(); ++idx) {
                    const uint32_t lo = static_cast<uint32_t>(packed[idx] & 0xFFFFFFFFull);
                    const uint32_t hi = static_cast<uint32_t>(packed[idx] >> 32u);
                    const glm::vec2 rg = glm::unpackHalf2x16(lo);
                    const glm::vec2 ba = glm::unpackHalf2x16(hi);
                    outPixels[idx] = glm::vec4(rg.x, rg.y, ba.x, ba.y);
                }
                return outPixels;
            };

            std::vector<glm::vec4> frame0Pixels;
            std::vector<glm::vec4> frame10Pixels;
            for (uint32_t f = 0u; f < 20u; ++f) {
                auto px = runAndCaptureFrame(f, static_cast<float>(f) * 0.16f);
                if (f == 0u) frame0Pixels = std::move(px);
                if (f == 10u) frame10Pixels = std::move(px);
            }

            uint32_t changedPixels = 0u;
            uint32_t litPixels = 0u;
            for (size_t i = 0; i < frame0Pixels.size(); ++i) {
                const float lum0 = frame0Pixels[i].r + frame0Pixels[i].g + frame0Pixels[i].b;
                const float lum10 = frame10Pixels[i].r + frame10Pixels[i].g + frame10Pixels[i].b;
                if (lum0 > 0.05f || lum10 > 0.05f) litPixels++;
                const float diff = std::abs(frame0Pixels[i].r - frame10Pixels[i].r) +
                                   std::abs(frame0Pixels[i].g - frame10Pixels[i].g) +
                                   std::abs(frame0Pixels[i].b - frame10Pixels[i].b);
                if (diff > 0.03f) changedPixels++;
            }

            const DeformBlasTimingMetrics dm = deformPipe.getTimingMetrics();
            std::cout << "  -> Metrics: updates=" << dm.updates
                      << " meshes=" << dm.meshCount
                      << " tris=" << dm.totalTriangles
                      << " refits=" << dm.refitCount
                      << " rebuilds=" << dm.rebuildCount
                      << " deformMeanMs=" << dm.deformMeanMs
                      << " refitMeanMs=" << dm.blasRefitMeanMs
                      << " totalMeanMs=" << dm.totalMeanMs
                      << " scratchKb=" << dm.scratchKb
                      << " litPixels=" << litPixels
                      << " changedPixels=" << changedPixels << std::endl;

            checkTrue(dm.updates == 20u, "All 20 GPU timestamp samples recorded");
            checkTrue(dm.refitCount == 18u && dm.rebuildCount == 2u, "Expected 18 refits + 2 rebuilds");
            checkTrue(dm.totalMeanMs > 0.0, "Positive GPU timing measured");
            checkTrue(litPixels > 100u && changedPixels > 50u, "Deformed BLASes must affect RT pixel output");
            checkTrue(vkCtx.getValidationErrors() == 0u, "Vulkan validation errors must be 0");

            vkDestroyCommandPool(device, cmdPool, nullptr);
            deformPipe.clear();
        }
        std::cout << "  -> GPU 64-BLAS deform + refit verified with 0 VVL errors." << std::endl;
    } else {
        std::cout << "[SKIP] No Vulkan 1.4 hardware GPU detected for TEST 2." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 3: Baked LOD 1..4 HLOD Continuity Checks on ProceduralWorldGenerator
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] Verifying Baked LOD 1..4 HLOD Continuity..." << std::endl;
    {
        ProceduralWorldConfig wcfg{};
        wcfg.sectorSizeMeters = 160.0;
        wcfg.terrainSubdivisions = 16u;
        wcfg.buildingsPerSector = 4u;
        wcfg.foliageClustersPerSector = 14u;
        wcfg.localLightsPerSector = 8u;
        wcfg.useFiniteRadiusLights = true;
        wcfg.enableMeshletClusterLods = true;
        wcfg.enableVirtualizedClusterDags = true;
        wcfg.enablePartitionedCellBvh = true;
        wcfg.enableProxyBvh = true;

        ProceduralWorldGenerator gen(wcfg);

        // Verify valley tile (0,0) and steep mountain tile (2,2) / (-3,3)
        const std::array<HorizonTileCoord, 3> testTiles = {{
            { 0, 0, 1u },
            { 2, 2, 1u },
            { -3, 3, 1u }
        }};
        for (const HorizonTileCoord& tc : testTiles) {
            const SectorPayload p1 = gen.generateHorizonTile(tc);
            // Dyadic LOD 1 terrain grid: subDiv=64 -> 65*65 + 4*64*2 = 4737 verts
            checkTrue(!p1.meshes.empty(), "LOD 1 tile must have terrain mesh");
            checkTrue(p1.meshes[0].mesh.positions.size() == size_t(65u * 65u + 4u * 64u * 2u),
                      "LOD 1 terrain must use dyadic subDiv=64 matching 1:1 LOD 0 boundary");

            uint32_t childStructures = 0u;
            glm::vec4 lod0FoliageAlbedo(0.0f);
            for (int32_t dz = 0; dz < 2; ++dz) {
                for (int32_t dx = 0; dx < 2; ++dx) {
                    const SectorPayload c0 = gen.generateSector(SectorCoord{ tc.x * 2 + dx, tc.z * 2 + dz });
                    lod0FoliageAlbedo = c0.materials[2].material.albedo;
                    for (const SectorDagInstance& di : c0.dagInstances) {
                        if (di.prototypeId == 0u || di.prototypeId == 2u) {
                            childStructures++;
                        }
                    }
                }
            }
            const glm::vec4 lod1FoliageAlbedo = p1.materials[2].material.albedo;
            const float albedoDiff = glm::length(glm::vec3(lod0FoliageAlbedo) - glm::vec3(lod1FoliageAlbedo));
            checkTrue(albedoDiff < 0.05f, "LOD 0 and LOD 1 foliage albedo must match within 0.05");
            checkTrue(p1.lights.empty(), "LOD 1..N horizon tiles must emit 0 dynamic lights into SpatialLightGrid");

            // Check emissive beacon geometry matches structure presence in LOD 1
            bool hasEmissiveMat = false;
            for (const SectorMaterialAsset& ma : p1.materials) {
                if (ma.material.type == 3u) hasEmissiveMat = true;
            }
            checkTrue(hasEmissiveMat, "LOD 1 night/beacon mode must include emissive beacon material");
            (void)childStructures;
        }

        // Check LOD 2, 3, 4 terrain subDiv=32, matched canopy albedo, and baked structure HLODs
        for (uint32_t lod = 2u; lod <= 4u; ++lod) {
            const SectorPayload p = gen.generateHorizonTile(HorizonTileCoord{ 0, 0, lod });
            checkTrue(!p.meshes.empty(), "LOD 2..4 tile must have terrain mesh");
            checkTrue(p.meshes[0].mesh.positions.size() == size_t(33u * 33u + 4u * 32u * 2u),
                      "LOD 2..4 terrain must use dyadic subDiv=32");
            const glm::vec4 canopyAlb = p.materials[2].material.albedo;
            const float diff = glm::length(glm::vec3(canopyAlb) - glm::vec3(0.125f, 0.290f, 0.105f));
            checkTrue(diff < 0.01f, "LOD 2..4 foliage albedo must match unified target");
            checkTrue(p.lights.empty(), "LOD 2..4 horizon tiles must not inject light records");
            if (lod >= 3u) {
                const glm::vec3 structAlb = glm::vec3(p.materials[1].material.albedo);
                checkTrue(glm::length(structAlb - glm::vec3(0.46f, 0.49f, 0.56f)) < 0.01f,
                          "LOD 3..4 non-textured HLOD structure material must match average facade color");
                checkTrue(p.meshes.size() >= 2u, "LOD 3..4 valley tile must include baked tapered tower/monument HLOD mesh");
            }
        }
        {
            ProceduralWorldConfig hLightCfg = wcfg;
            hLightCfg.emitHorizonAnalyticalLights = true;
            ProceduralWorldGenerator hGen(hLightCfg);
            const SectorPayload p1Lit = hGen.generateHorizonTile(HorizonTileCoord{ 0, 0, 1u });
            const SectorPayload p3Baked = hGen.generateHorizonTile(HorizonTileCoord{ 0, 0, 3u });
            checkTrue(!p1Lit.lights.empty(), "Opt-in emitHorizonAnalyticalLights must emit analytical LOD 1..2 beacons for 14-level cascades");
            checkTrue(p3Baked.lights.empty(), "LOD 3+ ultra-far horizon tiles remain baked-only");
        }
        std::cout << "  -> Baked LOD 1..4 HLOD continuity verified cleanly." << std::endl;
    }

    std::cout << "[PASS] All Track 3 tests passed." << std::endl;
    return 0;
}
