#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/Texture.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "scene/Camera.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "scene/Light.hpp"
#include "scene/Material.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/SceneHandles.hpp"
#include "core/Config.hpp"
#include "core/Logger.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace pathways;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

uint32_t probeHardwareVk14GpuCount() {
    uint32_t hwGpuCount = 0;
    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.apiVersion = VK_API_VERSION_1_4;
    VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instInfo.pApplicationInfo = &appInfo;
    VkInstance probeInst = VK_NULL_HANDLE;
    if (vkCreateInstance(&instInfo, nullptr, &probeInst) == VK_SUCCESS) {
        uint32_t devCount = 0;
        vkEnumeratePhysicalDevices(probeInst, &devCount, nullptr);
        std::vector<VkPhysicalDevice> devs(devCount);
        vkEnumeratePhysicalDevices(probeInst, &devCount, devs.data());
        for (VkPhysicalDevice pd : devs) {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(pd, &props);
            if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && props.apiVersion >= VK_API_VERSION_1_4) {
                ++hwGpuCount;
            }
        }
        vkDestroyInstance(probeInst, nullptr);
    }
    return hwGpuCount;
}

std::vector<char> loadSpvFile(const std::string& filename) {
    std::vector<std::filesystem::path> candidates;
#ifdef SHADER_DIR
    candidates.push_back(std::filesystem::path(SHADER_DIR) / filename);
#endif
    candidates.push_back(std::filesystem::path("build/windows-clang-release/shaders") / filename);
    candidates.push_back(std::filesystem::path("shaders/spv") / filename);
    for (const auto& path : candidates) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (f.is_open()) {
            const auto sz = f.tellg();
            if (sz > 0) {
                std::vector<char> buf(static_cast<size_t>(sz));
                f.seekg(0);
                f.read(buf.data(), static_cast<std::streamsize>(sz));
                return buf;
            }
        }
    }
    return {};
}

MeshDesc makeFacingQuadMesh(float minX, float maxX, float minY, float maxY, float z, uint32_t localMatId = 0u) {
    MeshDesc desc{};
    desc.positions = {
        { minX, minY, z, 1.0f },
        { maxX, minY, z, 1.0f },
        { maxX, maxY, z, 1.0f },
        { minX, maxY, z, 1.0f },
    };
    desc.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    desc.triangles.resize(2);
    const std::array<glm::vec2, 4> uvs = {
        glm::vec2(0.0f, 0.0f), glm::vec2(1.0f, 0.0f),
        glm::vec2(1.0f, 1.0f), glm::vec2(0.0f, 1.0f)
    };
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t i0 = desc.indices[t * 3u + 0u];
        const uint32_t i1 = desc.indices[t * 3u + 1u];
        const uint32_t i2 = desc.indices[t * 3u + 2u];
        TriangleGPU g{};
        g.v0.position = glm::vec4(glm::vec3(desc.positions[i0]), uvs[i0].x);
        g.v1.position = glm::vec4(glm::vec3(desc.positions[i1]), uvs[i1].x);
        g.v2.position = glm::vec4(glm::vec3(desc.positions[i2]), uvs[i2].x);
        g.v0.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i0].y);
        g.v1.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i1].y);
        g.v2.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i2].y);
        g.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.materialId = localMatId;
        desc.triangles[t] = g;
    }
    desc.isOpaque = true;
    return desc;
}

MaterialGPU makeDiffuseMat(const glm::vec3& rgb) {
    MaterialGPU m{};
    m.albedo = glm::vec4(rgb, 1.0f);
    m.roughness = 0.85f;
    m.metallic = 0.0f;
    m.type = MATERIAL_DIFFUSE;
    m.alphaMode = ALPHA_MODE_OPAQUE;
    return m;
}

} // namespace

int main() {
    Logger::setLogLevel(LogLevel::Warn);

    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Dynamic Scene Streaming & BDA Geometry Tests  " << std::endl;
    std::cout << "==========================================================" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: Generational Handle Safety & SlotTable Reclamation
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] Generational handles across all resource domains..." << std::endl;
    {
        auto testSlotTable = [](auto& table, const char* domainName) {
            using TableT = std::decay_t<decltype(table)>;
            using HandleT = decltype(table.emplace(0));

            HandleT invalidH{};
            check_true(!invalidH.isValid(), "Default handle must be invalid");
            check_true(!table.isAlive(invalidH) && table.get(invalidH) == nullptr,
                       "Default handle must not be alive");

            HandleT h0 = table.emplace(100);
            HandleT h1 = table.emplace(200);
            check_true(h0.isValid() && h1.isValid() && h0.index == 0u && h1.index == 1u,
                       "Initial handles must receive sequential indices");
            check_true(table.aliveCount() == 2u, "Table aliveCount must be 2");
            check_true(*table.get(h0) == 100 && *table.get(h1) == 200, "Stored values must match");

            int releasedVal = 0;
            check_true(table.release(h0, &releasedVal) && releasedVal == 100, "Release must move value out");
            check_true(!table.isAlive(h0) && table.get(h0) == nullptr, "Released handle must become stale");
            check_true(!table.release(h0), "Double-release must fail cleanly");

            HandleT h0Reused = table.emplace(300);
            check_true(h0Reused.index == 0u && h0Reused.generation == h0.generation + 1u,
                       "Reused slot must bump generation");
            check_true(!table.isAlive(h0), "Stale generation handle must remain rejected after slot reuse");
            check_true(table.isAlive(h0Reused) && *table.get(h0Reused) == 300,
                       "New generation handle must resolve cleanly");
            (void)domainName;
            (void)sizeof(TableT);
        };

        SlotTable<MeshHandle, int> meshes;
        SlotTable<TextureHandle, int> textures;
        SlotTable<MaterialHandle, int> materials;
        SlotTable<LightHandle, int> lights;
        SlotTable<InstanceHandle, int> instances;

        testSlotTable(meshes, "MeshHandle");
        testSlotTable(textures, "TextureHandle");
        testSlotTable(materials, "MaterialHandle");
        testSlotTable(lights, "LightHandle");
        testSlotTable(instances, "InstanceHandle");
        std::cout << "  -> Generational handle safety verified (all 5 handle domains)." << std::endl;
    }

    if (probeHardwareVk14GpuCount() == 0) {
        std::cout << "  -> [SKIP] No hardware Vulkan 1.4 GPU detected." << std::endl;
        return 0;
    }

    Config config;
    config.headless = true;
    config.validation_layers = true;
    config.gpu_index = 0;

    VulkanContext context(config, VK_NULL_HANDLE, "Dynamic Scene Streaming Test");
    VkDevice device = context.getDevice();
    VmaAllocator allocator = context.getAllocator();
    VkQueue queue = context.getGraphicsQueue();
    uint32_t queueFamily = context.getGraphicsQueueFamily();

    // -------------------------------------------------------------------------
    // TEST 2: Live 3-Mesh BDA Pixel Readback & Material Hot-Swap via WavefrontPipeline
    // -------------------------------------------------------------------------
    std::cout << "[TEST 2] Live 3-mesh BDA geometry render & pixel readback..." << std::endl;
    {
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
            .deletionQueue = &deletionQueue
        };
        DynamicSceneRegistry registry(services);

        constexpr uint32_t kWidth = 64u;
        constexpr uint32_t kHeight = 64u;

        const auto classifySpv = loadSpvFile("wavefront_classify.comp.spv");
        const auto intersectSpv = loadSpvFile("wavefront_intersect.comp.spv");
        const auto shadeSpv = loadSpvFile("wavefront_shade.comp.spv");
        const auto shadowSpv = loadSpvFile("wavefront_shadow.comp.spv");
        const auto shadeDiffSpv = loadSpvFile("wavefront_shade_diffuse.comp.spv");
        const auto shadeDielSpv = loadSpvFile("wavefront_shade_dielectric.comp.spv");
        const auto shadeCompSpv = loadSpvFile("wavefront_shade_complex.comp.spv");
        const auto shadeEmisSpv = loadSpvFile("wavefront_shade_emissive.comp.spv");
        check_true(!classifySpv.empty() && !intersectSpv.empty() && !shadeSpv.empty() && !shadowSpv.empty(),
                   "Wavefront SPIR-V binaries must be loadable");

        WavefrontPipeline wavefront(
            device, allocator, kWidth, kHeight,
            classifySpv, intersectSpv, shadeSpv, shadowSpv,
            shadeDiffSpv, shadeDielSpv, shadeCompSpv, shadeEmisSpv,
            context.supportsDgcExecutionSet(), {}, {}, true, context.hasSubgroupSizeControl()
        );
        registry.attachWavefrontPipeline(&wavefront);

        // Material 0 = black trap (ensures dummy 64B binding-2 fallback would render black, not colored)
        MaterialHandle blackTrapMat = registry.createMaterial(makeDiffuseMat({ 0.0f, 0.0f, 0.0f }));
        MaterialHandle redMat = registry.createMaterial(makeDiffuseMat({ 0.95f, 0.02f, 0.02f }));
        MaterialHandle greenMat = registry.createMaterial(makeDiffuseMat({ 0.02f, 0.95f, 0.02f }));
        MaterialHandle blueMat = registry.createMaterial(makeDiffuseMat({ 0.02f, 0.02f, 0.95f }));
        MaterialHandle yellowMat = registry.createMaterial(makeDiffuseMat({ 0.95f, 0.95f, 0.02f }));
        (void)blackTrapMat;

        // 3 distinct meshes each in its own device-local shadeTriangleBuffer (distinct BDA addresses!)
        // Left mesh intentionally encodes redMat.index inside per-triangle materialId with materialOffset=0
        // to test per-mesh BDA Triangle::materialId + zero-offset instancing.
        MeshHandle leftMesh = registry.createMesh(makeFacingQuadMesh(-1.15f, -0.45f, -0.60f, 0.60f, 0.0f, redMat.index));
        MeshHandle centerMesh = registry.createMesh(makeFacingQuadMesh(-0.35f, 0.35f, -0.60f, 0.60f, 0.0f, 0u));
        MeshHandle rightMesh = registry.createMesh(makeFacingQuadMesh(0.45f, 1.15f, -0.60f, 0.60f, 0.0f, 0u));

        check_true(registry.getMeshShadeTriangleAddress(leftMesh) != 0 &&
                   registry.getMeshShadeTriangleAddress(centerMesh) != 0 &&
                   registry.getMeshShadeTriangleAddress(rightMesh) != 0,
                   "All 3 meshes must have valid non-zero BDA triangle addresses");
        check_true(registry.getMeshShadeTriangleAddress(leftMesh) != registry.getMeshShadeTriangleAddress(centerMesh) &&
                   registry.getMeshShadeTriangleAddress(centerMesh) != registry.getMeshShadeTriangleAddress(rightMesh),
                   "Distinct meshes must own distinct BDA triangle buffers");

        InstanceHandle leftInst = registry.createInstance({ .mesh = leftMesh, .material = MaterialHandle{}, .materialOffsetOverride = 0u });
        InstanceHandle centerInst = registry.createInstance({ .mesh = centerMesh, .material = greenMat });
        InstanceHandle rightInst = registry.createInstance({ .mesh = rightMesh, .material = blueMat });
        (void)leftInst;
        (void)rightInst;

        LightGPU dirLight{};
        dirLight.position = glm::vec4(0.0f, 0.0f, 10.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        dirLight.emission = glm::vec4(2.5f, 2.5f, 2.5f, 1.0f);
        dirLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f); // Direction TO light (+Z)
        LightHandle sunLight = registry.createLight(dirLight);
        check_true(registry.isAlive(sunLight), "Directional light handle must be alive");

        // Allocate render target + camera UBO + readback buffer
        Image accumImage(
            device, allocator, kWidth, kHeight,
            VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        );
        const VkDeviceSize pixelReadbackBytes = VkDeviceSize(kWidth) * kHeight * 4ull * sizeof(uint16_t);
        Buffer readbackBuf(
            allocator, pixelReadbackBytes,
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

        Camera cam(glm::vec3(0.0f, 0.0f, 3.0f), glm::vec3(0.0f, 0.0f, 0.0f), 45.0f, 1.0f);
        CameraUniform camData{};
        const glm::mat4 view = cam.getViewMatrix();
        const glm::mat4 proj = cam.getProjectionMatrix();
        camData.viewInverse = glm::inverse(view);
        camData.projInverse = glm::inverse(proj);
        camData.prevViewProj = proj * view;
        camData.unjitteredViewProj = proj * view;
        camData.position = glm::vec4(cam.getPosition(), 1.0f);
        camData.viewParams = glm::vec4(45.0f, 1.0f, 0.1f, 100.0f);
        camData.frameIndex = 0u;
        camData.spp = 1u;
        camData.maxBounces = 1u;
        camData.flags = (1u << 0) | (1u << 4); // Direct light + Shadows
        std::memcpy(cameraUbo.map(), &camData, sizeof(camData));
        cameraUbo.flush(0, sizeof(camData));

        VkCommandPool cmdPool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamily;
        check_true(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

        VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbInfo.commandPool = cmdPool;
        cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check_true(vkAllocateCommandBuffers(device, &cbInfo, &cmd) == VK_SUCCESS, "Command buffer allocated");

        auto renderAndReadPixels = [&](uint32_t frameIdx) -> std::vector<glm::vec4> {
            registry.flushUploads(frameIdx + 1u);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &bi);

            registry.recordTlasUpdate(cmd, 0u, frameIdx + 1u);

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

            // Bind dummy 64B SSBO to binding 2 so any non-BDA triangle read returns zeros (black)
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
            sceneData.sortMode = 1u;
            sceneData.numOpaqueTriangles = registry.getTotalOpaqueTriangleCount();
            sceneData.cameraFlags = camData.flags;
            sceneData.boundsMin = glm::vec3(-5.0f);
            sceneData.boundsMax = glm::vec3(5.0f);
            sceneData.sceneBoundsMin = glm::vec3(-5.0f);
            sceneData.sceneBoundsMax = glm::vec3(5.0f);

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
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Render submit succeeded");
            vkQueueWaitIdle(queue);

            readbackBuf.invalidate(0, pixelReadbackBytes);
            const auto* packed = static_cast<const uint64_t*>(readbackBuf.map());
            std::vector<glm::vec4> outPixels(size_t(kWidth) * kHeight);
            for (size_t i = 0; i < outPixels.size(); ++i) {
                const uint32_t lo = static_cast<uint32_t>(packed[i] & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(packed[i] >> 32u);
                const glm::vec2 rg = glm::unpackHalf2x16(lo);
                const glm::vec2 ba = glm::unpackHalf2x16(hi);
                outPixels[i] = glm::vec4(rg.x, rg.y, ba.x, ba.y);
            }
            return outPixels;
        };

        auto pixels0 = renderAndReadPixels(0u);
        auto samplePx = [&](const std::vector<glm::vec4>& buf, uint32_t x, uint32_t y) -> glm::vec4 {
            return buf[size_t(y) * kWidth + x];
        };

        // Sample centers of left (x=11), center (x=32), right (x=52) quads at y=32
        const glm::vec4 pLeft = samplePx(pixels0, 11u, 32u);
        const glm::vec4 pCenter = samplePx(pixels0, 32u, 32u);
        const glm::vec4 pRight = samplePx(pixels0, 52u, 32u);

        std::cout << "  -> BDA pixels pass 0: L=(" << pLeft.r << "," << pLeft.g << "," << pLeft.b
                  << ") C=(" << pCenter.r << "," << pCenter.g << "," << pCenter.b
                  << ") R=(" << pRight.r << "," << pRight.g << "," << pRight.b << ")" << std::endl;

        check_true(pLeft.r > 0.25f && pLeft.r > pLeft.g * 4.0f && pLeft.r > pLeft.b * 4.0f,
                   "Left quad must render red strictly via BDA TriangleBufferRef");
        check_true(pCenter.g > 0.25f && pCenter.g > pCenter.r * 4.0f && pCenter.g > pCenter.b * 4.0f,
                   "Center quad must render green strictly via BDA TriangleBufferRef");
        check_true(pRight.b > 0.25f && pRight.b > pRight.r * 4.0f && pRight.b > pRight.g * 4.0f,
                   "Right quad must render blue strictly via BDA TriangleBufferRef");

        // Hot-swap center instance material to Yellow and verify re-render reflects live change
        check_true(registry.updateInstanceMaterial(centerInst, yellowMat),
                   "updateInstanceMaterial must succeed on live handle");
        auto pixels1 = renderAndReadPixels(1u);
        const glm::vec4 pCenterYellow = samplePx(pixels1, 32u, 32u);
        std::cout << "  -> BDA pixels pass 1 (center hot-swap): C=(" << pCenterYellow.r
                  << "," << pCenterYellow.g << "," << pCenterYellow.b << ")" << std::endl;
        check_true(pCenterYellow.r > 0.25f && pCenterYellow.g > 0.25f && pCenterYellow.b < pCenterYellow.r * 0.25f,
                   "Center quad must render yellow after live updateInstanceMaterial");

        vkDeviceWaitIdle(device);
        vkDestroyCommandPool(device, cmdPool, nullptr);
        deletionQueue.flushAll();
        check_true(context.getValidationErrors() == 0u,
                   "Test 2 (Wavefront BDA pixel readback) must produce 0 Vulkan validation errors");
    }

    // -------------------------------------------------------------------------
    // TEST 3: 30-Frame Dynamic Chunk Streaming + GpuTlasUpdatePipeline + BLAS Refit
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] 30-frame chunk streaming, async BLAS compaction & dynamic BLAS refit..." << std::endl;
    {
        TransferManager transfer(device, allocator, queue, queueFamily, 8ull * 1024ull * 1024ull);
        SamplerCache samplerCache(device);
        AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);
        DeletionQueue deletionQueue;

        const auto updateTlasSpv = loadSpvFile("update_tlas_instances.comp.spv");
        check_true(!updateTlasSpv.empty(), "update_tlas_instances.comp.spv must be loadable");

        GpuTlasUpdatePipeline tlasUpdate(device, allocator, context.hasSubgroupSizeControl());
        tlasUpdate.createPipeline(updateTlasSpv);
        tlasUpdate.setFullRebuildCadence(8u);

        DynamicSceneServices services{
            .device = device,
            .allocator = allocator,
            .transfer = &transfer,
            .samplers = &samplerCache,
            .asManager = &asMgr,
            .deletionQueue = &deletionQueue
        };
        DynamicSceneRegistry registry(services);
        registry.attachTlasUpdatePipeline(&tlasUpdate);

        // Hero dynamic updatable mesh whose BLAS gets refitted in-place mid-stream
        MeshDesc heroDesc = makeFacingQuadMesh(-0.5f, 0.5f, -0.5f, 0.5f, 0.0f);
        heroDesc.blasPolicy = BLASBuildPolicy::DynamicUpdatable;
        MeshHandle heroMesh = registry.createMesh(heroDesc);
        MaterialHandle heroMat = registry.createMaterial(makeDiffuseMat({ 0.9f, 0.8f, 0.2f }));
        InstanceHandle heroInst = registry.createInstance({
            .mesh = heroMesh,
            .material = heroMat,
            .transform = glm::mat4(1.0f)
        });
        check_true(registry.isAlive(heroMesh) && registry.isAlive(heroInst),
                   "Dynamic updatable hero mesh and instance must be alive");

        struct StreamedChunk {
            uint64_t spawnFrame = 0;
            MeshHandle mesh{};
            TextureHandle tex{};
            MaterialHandle mat{};
            LightHandle light{};
            InstanceHandle inst{};
        };
        std::deque<StreamedChunk> activeChunks;
        constexpr size_t kWindowSize = 6u;

        VkCommandPool cmdPool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamily;
        check_true(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Streaming cmd pool created");

        VkCommandBufferAllocateInfo cbInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        cbInfo.commandPool = cmdPool;
        cbInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        check_true(vkAllocateCommandBuffers(device, &cbInfo, &cmd) == VK_SUCCESS, "Streaming cmd buffer allocated");

        uint32_t blasRefitCount = 0u;
        for (uint64_t frame = 1; frame <= 30; ++frame) {
            const uint64_t retireTimeline = frame + 2u;

            // Stream out oldest chunk beyond sliding window
            if (activeChunks.size() >= kWindowSize) {
                StreamedChunk old = activeChunks.front();
                activeChunks.pop_front();
                check_true(registry.destroyInstance(old.inst, retireTimeline), "destroyInstance must succeed");
                check_true(registry.destroyLight(old.light, retireTimeline), "destroyLight must succeed");
                check_true(registry.destroyMaterial(old.mat, retireTimeline), "destroyMaterial must succeed");
                check_true(registry.destroyTexture(old.tex, retireTimeline), "destroyTexture must succeed");
                check_true(registry.destroyMesh(old.mesh, retireTimeline), "destroyMesh must succeed");
                check_true(!registry.isAlive(old.mesh) && !registry.isAlive(old.inst),
                           "Destroyed chunk handles must immediately turn stale");
            }

            // Stream in 1 new chunk per frame (alternating sync and async-compacted static BLAS)
            StreamedChunk chunk{};
            chunk.spawnFrame = frame;
            const std::array<uint8_t, 16> texPixels = {
                static_cast<uint8_t>((frame * 37u) & 255u), 180u, 90u, 255u,
                90u, static_cast<uint8_t>((frame * 71u) & 255u), 200u, 255u,
                200u, 110u, static_cast<uint8_t>((frame * 53u) & 255u), 255u,
                255u, 255u, 255u, 255u
            };
            chunk.tex = registry.createTexture(
                2u, 2u, VK_FORMAT_R8G8B8A8_UNORM, texPixels.data(), texPixels.size(), false, false
            );
            MaterialGPU chunkMat = makeDiffuseMat({ 0.8f, 0.8f, 0.8f });
            chunkMat.albedoTex = registry.getTextureShaderId(chunk.tex);
            chunk.mat = registry.createMaterial(chunkMat);

            MeshDesc chunkMeshDesc = makeFacingQuadMesh(-0.25f, 0.25f, -0.25f, 0.25f, 0.0f);
            chunkMeshDesc.deferBlasBuild = (frame % 2u == 0u);
            chunk.mesh = registry.createMesh(chunkMeshDesc);

            const float chunkX = static_cast<float>(frame % 10u) - 5.0f;
            chunk.inst = registry.createInstance({
                .mesh = chunk.mesh,
                .material = chunk.mat,
                .transform = glm::translate(glm::mat4(1.0f), glm::vec3(chunkX, 1.0f, -2.0f))
            });

            LightGPU chunkLight{};
            chunkLight.position = glm::vec4(chunkX, 2.0f, -1.0f, static_cast<float>(LIGHT_SPOT));
            chunkLight.emission = glm::vec4(1.0f, 0.9f, 0.8f, 1.0f);
            chunkLight.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
            chunkLight.u.w = 0.9f;
            chunkLight.v.w = 0.7f;
            chunk.light = registry.createLight(chunkLight);

            check_true(chunk.tex.isValid() && chunk.mat.isValid() && chunk.mesh.isValid() &&
                       chunk.inst.isValid() && chunk.light.isValid(),
                       "Streamed chunk resources must all allocate valid handles");
            activeChunks.push_back(chunk);

            // Animate hero & streamed instances
            const glm::mat4 heroXform = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, std::sin(float(frame) * 0.2f), 0.0f));
            check_true(registry.updateInstanceTransform(heroInst, heroXform), "Hero transform update must succeed");
            for (const auto& c : activeChunks) {
                const float x = static_cast<float>(c.spawnFrame % 10u) - 5.0f;
                const glm::mat4 xf = glm::translate(glm::mat4(1.0f), glm::vec3(x, std::cos(float(frame) * 0.15f), -2.0f));
                check_true(registry.updateInstanceTransform(c.inst, xf), "Chunk transform update must succeed");
            }

            registry.pollAsyncUpdates(frame);
            registry.flushUploads(frame);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &bi);

            // Mid-stream in-place BLAS refit on DynamicUpdatable hero mesh
            if (frame == 10u || frame == 15u || frame == 20u) {
                const float dy = 0.05f * static_cast<float>(frame);
                std::vector<glm::vec4> refitPos = heroDesc.positions;
                for (auto& p : refitPos) {
                    p.y += dy;
                }
                check_true(registry.refitDynamicMesh(cmd, heroMesh, refitPos, retireTimeline),
                           "refitDynamicMesh must succeed mid-stream");
                ++blasRefitCount;
            }

            registry.recordTlasUpdate(cmd, static_cast<uint32_t>(frame & 1u), frame);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Streaming frame submit succeeded");
            vkQueueWaitIdle(queue);

            // Advance timeline & reclaim retired GPU objects >= retireTimeline
            deletionQueue.flush(frame);
        }

        asMgr.waitAllAsyncBlasBuilds(&deletionQueue, 100u);
        vkDeviceWaitIdle(device);
        deletionQueue.flushAll();
        vkDestroyCommandPool(device, cmdPool, nullptr);

        check_true(blasRefitCount == 3u, "Must have executed 3 mid-stream dynamic BLAS refits");
        check_true(deletionQueue.pendingCount() == 0u,
                   "DeletionQueue must have zero leaked allocations after flushAll()");
        check_true(registry.aliveMeshCount() == kWindowSize + 1u, "Expected hero + 6 window meshes alive");
        check_true(registry.aliveInstanceCount() == kWindowSize + 1u, "Expected hero + 6 window instances alive");
        check_true(registry.aliveTextureCount() == kWindowSize, "Expected 6 window textures alive");
        check_true(registry.aliveMaterialCount() == kWindowSize + 1u, "Expected hero + 6 window materials alive");
        check_true(registry.aliveLightCount() == kWindowSize, "Expected 6 window lights alive");
        check_true(registry.getTlasHandle() != VK_NULL_HANDLE, "Streaming TLAS handle must remain valid");
        check_true(context.getValidationErrors() == 0u,
                   "Test 3 (30-frame streaming + refit) must produce 0 Vulkan validation errors");
        std::cout << "  -> 30-frame chunk streaming & dynamic BLAS refit verified ("
                  << "alive instances=" << registry.aliveInstanceCount()
                  << ", BLAS refits=" << blasRefitCount << ", 0 validation errors)." << std::endl;
    }

    // -------------------------------------------------------------------------
    // TEST 4: prevTransform Motion Vectors & Origin-Rebase Camera Continuity
    // -------------------------------------------------------------------------
    {
        std::cout << "\n[TEST 4] prevTransform Motion Vectors & Origin-Rebase Camera Continuity" << std::endl;

        DeletionQueue deletionQueue;
        SamplerCache samplerCache(device);
        TransferManager transfer(device, allocator, queue, queueFamily, 8ull * 1024ull * 1024ull);
        AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);

        DynamicSceneServices services{
            .device = device,
            .allocator = allocator,
            .transfer = &transfer,
            .samplers = &samplerCache,
            .asManager = &asMgr,
            .deletionQueue = &deletionQueue
        };
        DynamicSceneRegistry registry(services);

        MeshHandle boxMesh = registry.createMesh(makeFacingQuadMesh(-0.5f, 0.5f, -0.5f, 0.5f, 0.0f));
        MaterialHandle boxMat = registry.createMaterial(makeDiffuseMat({ 0.7f, 0.5f, 0.3f }));
        const glm::dmat4 xf0 = glm::translate(glm::dmat4(1.0), glm::dvec3(200.0, 50.0, -120.0));
        InstanceHandle inst = registry.createInstanceWorld({
            .mesh = boxMesh,
            .material = boxMat
        }, xf0);
        check_true(inst.isValid() && inst.index < registry.getGpuInstances().size(),
                   "Instance slot must be populated in m_gpuInstances");

        auto matNear = [](const glm::mat4& a, const glm::mat4& b, float eps = 1e-4f) -> bool {
            for (int c = 0; c < 4; ++c) {
                for (int r = 0; r < 4; ++r) {
                    if (std::abs(a[c][r] - b[c][r]) > eps) return false;
                }
            }
            return true;
        };

        // 1. Static instance creation: invTransform == transform (M_{t-1} == M_t, NOT glm::inverse)
        const InstanceGPU& g0 = registry.getGpuInstances()[inst.index];
        check_true(matNear(g0.transform, glm::mat4(xf0)) && matNear(g0.invTransform, g0.transform),
                   "Newly created instance must have gpu.invTransform == gpu.transform");

        // 2. Transform update: invTransform == oldTransform, then settle after advanceFramePrevTransforms()
        const glm::dmat4 xf1 = glm::translate(glm::dmat4(1.0), glm::dvec3(212.0, 55.0, -110.0));
        check_true(registry.updateInstanceWorldTransform(inst, xf1), "updateInstanceWorldTransform must succeed");
        const InstanceGPU& g1 = registry.getGpuInstances()[inst.index];
        check_true(matNear(g1.transform, glm::mat4(xf1)) && matNear(g1.invTransform, glm::mat4(xf0)),
                   "Moved instance must retain oldTransform in gpu.invTransform before advance");

        registry.advanceFramePrevTransforms();
        const InstanceGPU& g2 = registry.getGpuInstances()[inst.index];
        check_true(matNear(g2.transform, glm::mat4(xf1)) && matNear(g2.invTransform, glm::mat4(xf1)),
                   "advanceFramePrevTransforms() must settle gpu.invTransform == newTransform");

        // 3. Origin rebase invariance across registry & Camera::shiftOrigin
        Camera cam(glm::vec3(210.0f, 60.0f, -80.0f), glm::vec3(212.0f, 55.0f, -110.0f), 60.0f, 16.0f / 9.0f);
        cam.advanceFrame();
        const glm::mat4 oldPrevVP = cam.getPrevViewProjMatrix();
        const glm::vec4 worldPtPre(212.0f, 55.0f, -110.0f, 1.0f);
        const glm::vec4 oldClip = oldPrevVP * worldPtPre;

        const glm::dvec3 newOrigin(1280.0, 0.0, 0.0);
        registry.setWorldOrigin(newOrigin);
        cam.shiftOrigin(glm::vec3(newOrigin));

        const glm::dmat4 expectedRelXf = glm::translate(glm::dmat4(1.0), glm::dvec3(212.0 - 1280.0, 55.0, -110.0));
        const InstanceGPU& g3 = registry.getGpuInstances()[inst.index];
        check_true(matNear(g3.transform, glm::mat4(expectedRelXf)) && matNear(g3.invTransform, glm::mat4(expectedRelXf)),
                   "setWorldOrigin must shift both transform[3] and invTransform[3] identically");

        const glm::mat4 newPrevVP = cam.getPrevViewProjMatrix();
        const glm::vec4 worldPtPost = worldPtPre - glm::vec4(glm::vec3(newOrigin), 0.0f);
        const glm::vec4 newClip = newPrevVP * worldPtPost;
        const float clipDiff = glm::length(newClip - oldClip);
        check_true(clipDiff < 1e-3f,
                   "Camera::shiftOrigin must preserve exact prevViewProj reprojection across rebases");

        deletionQueue.flushAll();
        std::cout << "  -> prevTransform MV contract & origin-rebase continuity verified (clipDelta="
                  << clipDiff << ")." << std::endl;
    }

    std::cout << "\n[SUCCESS] All DynamicSceneRegistry, BDA geometry & streaming tests passed!" << std::endl;
    return 0;
}
