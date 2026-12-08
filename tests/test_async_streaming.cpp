// Pure pathways_core verification test for Open-World Streaming Step 1:
// cross-queue TransferManager DMA, async compute BLAS builds, per-frame budgets,
// atomic mip-upgrade descriptor swaps, VRAM LRU eviction, and floating-origin precision.

#include "core/PathwaysRenderer.hpp"
#include "core/Logger.hpp"
#include "scene/Camera.hpp"
#include "scene/Light.hpp"
#include "scene/Material.hpp"
#include "scene/ProceduralScene.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>

using namespace pathways;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

MeshDesc makeQuad(float x0, float x1, float y0, float y1, float z = 0.0f) {
    MeshDesc desc{};
    desc.positions = {
        glm::vec4(x0, y0, z, 1.0f),
        glm::vec4(x1, y0, z, 1.0f),
        glm::vec4(x1, y1, z, 1.0f),
        glm::vec4(x0, y1, z, 1.0f),
    };
    desc.indices = { 0u, 1u, 2u, 0u, 2u, 3u };

    const glm::vec3 n(0.0f, 0.0f, 1.0f);
    const glm::vec4 t(1.0f, 0.0f, 0.0f, 1.0f);
    auto makeTri = [&](uint32_t i0, uint32_t i1, uint32_t i2,
                       glm::vec2 uv0, glm::vec2 uv1, glm::vec2 uv2) {
        TriangleGPU g{};
        g.v0.position = glm::vec4(glm::vec3(desc.positions[i0]), uv0.x);
        g.v1.position = glm::vec4(glm::vec3(desc.positions[i1]), uv1.x);
        g.v2.position = glm::vec4(glm::vec3(desc.positions[i2]), uv2.x);
        g.v0.normal = glm::vec4(n, uv0.y);
        g.v1.normal = glm::vec4(n, uv1.y);
        g.v2.normal = glm::vec4(n, uv2.y);
        g.v0.tangent = t;
        g.v1.tangent = t;
        g.v2.tangent = t;
        g.materialId = 0u;
        return g;
    };
    desc.triangles = {
        makeTri(0u, 1u, 2u, {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}),
        makeTri(0u, 2u, 3u, {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}),
    };
    desc.blasPolicy = BLASBuildPolicy::StaticCompacted;
    desc.isOpaque = true;
    return desc;
}

MeshDesc makeSubdividedGridMesh(uint32_t cells, float halfExtent, float z = -5.0f) {
    MeshDesc desc{};
    const uint32_t vertsPerRow = cells + 1u;
    desc.positions.reserve(size_t(vertsPerRow) * vertsPerRow);
    for (uint32_t y = 0; y <= cells; ++y) {
        for (uint32_t x = 0; x <= cells; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(cells);
            const float v = static_cast<float>(y) / static_cast<float>(cells);
            desc.positions.push_back(glm::vec4(
                -halfExtent + u * (2.0f * halfExtent),
                -halfExtent + v * (2.0f * halfExtent),
                z, 1.0f));
        }
    }
    desc.indices.reserve(size_t(cells) * cells * 6u);
    for (uint32_t y = 0; y < cells; ++y) {
        for (uint32_t x = 0; x < cells; ++x) {
            const uint32_t i0 = y * vertsPerRow + x;
            const uint32_t i1 = i0 + 1u;
            const uint32_t i2 = i0 + vertsPerRow + 1u;
            const uint32_t i3 = i0 + vertsPerRow;
            desc.indices.push_back(i0);
            desc.indices.push_back(i1);
            desc.indices.push_back(i2);
            desc.indices.push_back(i0);
            desc.indices.push_back(i2);
            desc.indices.push_back(i3);
        }
    }
    desc.blasPolicy = BLASBuildPolicy::StaticCompacted;
    desc.isOpaque = true;
    return desc;
}

std::vector<uint8_t> makeSolidRgba8Pixels(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    std::vector<uint8_t> px(size_t(w) * h * 4u);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        px[i * 4u + 0u] = r;
        px[i * 4u + 1u] = g;
        px[i * 4u + 2u] = b;
        px[i * 4u + 3u] = a;
    }
    return px;
}

} // namespace

int main() {
    std::cout << "=== Pure Core Async Open-World Streaming Verification Test ===" << std::endl;

    constexpr uint32_t kWidth = 64u;
    constexpr uint32_t kHeight = 64u;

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

    std::cout << "  -> Vulkan Device: " << ctx.getDeviceName()
              << " | Queue families: gfx=" << gfxFamily
              << ", transfer=" << ctx.getTransferQueueFamily()
              << ", asyncCompute=" << ctx.getAsyncComputeQueueFamily()
              << " (dedicatedAsyncCompute=" << (ctx.hasDedicatedAsyncCompute() ? "yes" : "no") << ")"
              << std::endl;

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

    uint64_t frameCounter = 0u;
    Camera cam(glm::vec3(0.0f, 0.0f, 3.0f), glm::vec3(0.0f, 0.0f, 0.0f), 45.0f, 1.0f);

    auto submitOneFrame = [&](bool clearTarget = true) {
        const uint64_t f = frameCounter++;
        const uint64_t completed = (f >= 2u) ? (f - 2u) : 0u;
        renderer->beginFrame(completed, f + 1u);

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
        fp.clearTargetBeforeRender = clearTarget;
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
        check_true(vkQueueSubmit2(gfxQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Render submit ok");
        vkQueueWaitIdle(gfxQueue);
    };

    auto readBackInternalPixels = [&]() -> std::vector<glm::vec4> {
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

    DynamicSceneRegistry& scene = renderer->scene();

    // Directional light facing the scene
    {
        LightGPU dirLight{};
        dirLight.position = glm::vec4(0.0f, 0.0f, 10.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        dirLight.emission = glm::vec4(2.5f, 2.5f, 2.5f, 1.0f);
        dirLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
        scene.createLight(dirLight);
    }

    // -------------------------------------------------------------------------
    // TEST 1: Budgeted Async Mesh + Texture Streaming & Deferred Instance Activation
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] Budgeted cross-queue async mesh/texture streaming..." << std::endl;
    StreamingBudgetConfig budget{};
    budget.maxUploadBytesPerFrame = 4ull * 1024ull * 1024ull;
    budget.maxBlasTrianglesPerFrame = 50'000u;
    budget.maxBlasBuildsPerFrame = 2u;
    budget.maxTextureUploadsPerFrame = 1u; // Strictly 1 texture per frame to prove budget gating
    scene.setStreamingBudget(budget);

    const auto redPx4 = makeSolidRgba8Pixels(4u, 4u, 255u, 20u, 20u, 255u);
    const auto greenPx4 = makeSolidRgba8Pixels(4u, 4u, 20u, 255u, 20u, 255u);

    TextureHandle lowPrioTex = scene.requestTextureAsync(4u, 4u, VK_FORMAT_R8G8B8A8_UNORM, redPx4.data(), redPx4.size(), false, false, 10u, true);
    TextureHandle heroTex = scene.requestTextureAsync(4u, 4u, VK_FORMAT_R8G8B8A8_UNORM, greenPx4.data(), greenPx4.size(), false, false, 500u, true);
    check_true(lowPrioTex.isValid() && heroTex.isValid(), "Async texture handles allocated");
    check_true(scene.getTextureResidency(lowPrioTex) == ResidencyState::Queued, "lowPrioTex starts Queued");
    check_true(scene.getTextureResidency(heroTex) == ResidencyState::Queued, "heroTex starts Queued");

    MaterialGPU heroMatDesc{};
    heroMatDesc.albedo = glm::vec4(1.0f);
    heroMatDesc.roughness = 0.8f;
    heroMatDesc.albedoTex = scene.getTextureShaderId(heroTex);
    const uint32_t heroTexSlotId = heroMatDesc.albedoTex;
    check_true(heroTexSlotId > 0u, "Bindless shader texture ID assigned eagerly");
    MaterialHandle heroMat = scene.createMaterial(heroMatDesc);

    MaterialGPU matteGrayDesc{};
    matteGrayDesc.albedo = glm::vec4(0.4f, 0.4f, 0.4f, 1.0f);
    matteGrayDesc.roughness = 0.9f;
    MaterialHandle matteGray = scene.createMaterial(matteGrayDesc);

    MeshHandle m0 = scene.requestMeshAsync(makeQuad(-3.0f, -2.5f, -0.5f, 0.5f, -4.0f), 1u, true);
    MeshHandle heroMesh = scene.requestMeshAsync(makeQuad(-0.7f, 0.7f, -0.7f, 0.7f, 0.0f), 500u, true);
    MeshHandle m2 = scene.requestMeshAsync(makeQuad(2.5f, 3.0f, -0.5f, 0.5f, -4.0f), 20u, true);
    MeshHandle m3 = scene.requestMeshAsync(makeQuad(-3.0f, -2.5f, 1.0f, 1.5f, -4.0f), 5u, true);
    check_true(m0.isValid() && heroMesh.isValid() && m2.isValid() && m3.isValid(), "Async mesh handles allocated");

    // Attach instance BEFORE heroMesh is Resident (must stay masked off until promotion)
    InstanceHandle heroInst = scene.createInstance({ .mesh = heroMesh, .material = heroMat });
    check_true(heroInst.isValid(), "Deferred-activation instance created while mesh Queued");

    // Step frame 1: budget limits textures to 1/frame and BLAS to 2/frame
    submitOneFrame();
    check_true(scene.getTextureResidency(lowPrioTex) == ResidencyState::Queued,
               "Budget gate kept lower-priority lowPrioTex queued on frame 1");

    bool allPromoted = false;
    for (int step = 0; step < 30; ++step) {
        submitOneFrame();
        if (scene.getMeshResidency(m0) == ResidencyState::Resident &&
            scene.getMeshResidency(heroMesh) == ResidencyState::Resident &&
            scene.getMeshResidency(m2) == ResidencyState::Resident &&
            scene.getMeshResidency(m3) == ResidencyState::Resident &&
            scene.getTextureResidency(lowPrioTex) == ResidencyState::Resident &&
            scene.getTextureResidency(heroTex) == ResidencyState::Resident) {
            allPromoted = true;
            break;
        }
    }
    check_true(allPromoted, "All async meshes and textures promoted to Resident");

    // Render one settled frame and confirm green textured quad at center
    submitOneFrame();
    {
        auto px = readBackInternalPixels();
        const glm::vec4 center = px[size_t(32) * kWidth + 32u];
        std::cout << "  -> Promoted async center pixel RGB=("
                  << center.r << ", " << center.g << ", " << center.b << ")" << std::endl;
        check_true(center.g > 0.25f && center.g > center.r * 3.0f && center.g > center.b * 3.0f,
                   "Async streamed hero quad + bindless green texture rendered accurately");
    }

    // -------------------------------------------------------------------------
    // TEST 2: Atomic Texture Mip-Upgrade on Same Bindless Slot
    // -------------------------------------------------------------------------
    std::cout << "[TEST 2] Atomic bindless texture upgrade..." << std::endl;
    const auto cyanPx16 = makeSolidRgba8Pixels(16u, 16u, 20u, 255u, 255u, 255u);
    check_true(scene.upgradeTextureAsync(heroTex, 16u, 16u, VK_FORMAT_R8G8B8A8_UNORM, cyanPx16.data(), cyanPx16.size(), false, false, 999u),
               "upgradeTextureAsync accepted");
    check_true(scene.getTextureShaderId(heroTex) == heroTexSlotId,
               "Upgraded texture preserves bindless shader ID");

    bool upgradeDone = false;
    for (int step = 0; step < 20; ++step) {
        submitOneFrame();
        if (scene.getTextureResidency(heroTex) == ResidencyState::Resident) {
            upgradeDone = true;
            break;
        }
    }
    check_true(upgradeDone, "Texture upgrade completed to Resident");
    submitOneFrame();
    {
        auto px = readBackInternalPixels();
        const glm::vec4 center = px[size_t(32) * kWidth + 32u];
        std::cout << "  -> Post-upgrade center pixel RGB=("
                  << center.r << ", " << center.g << ", " << center.b << ")" << std::endl;
        check_true(center.g > 0.25f && center.b > 0.25f && center.r < center.g * 0.25f,
                   "Upgraded bindless slot switched seamlessly to cyan mip");
    }

    // -------------------------------------------------------------------------
    // TEST 3: Tight VRAM Budget & LRU Eviction Under Churn
    // -------------------------------------------------------------------------
    std::cout << "[TEST 3] Hard VRAM budget & LRU eviction..." << std::endl;
    scene.pinMesh(heroMesh, true);
    scene.pinTexture(heroTex, true);

    const VkDeviceSize baseVram = scene.getTrackedStreamingVramBytes();
    StreamingBudgetConfig vramBudget = scene.getStreamingBudget();
    vramBudget.maxBlasBuildsPerFrame = 8u;
    vramBudget.maxTextureUploadsPerFrame = 8u;
    vramBudget.softVramBudgetBytes = baseVram + 64ull * 1024ull;
    vramBudget.hardVramBudgetBytes = baseVram + 128ull * 1024ull;
    scene.setStreamingBudget(vramBudget);

    const auto churnPx = makeSolidRgba8Pixels(128u, 128u, 200u, 120u, 60u, 255u); // 64 KB each
    std::vector<MeshHandle> churnMeshes;
    std::vector<TextureHandle> churnTextures;
    for (int i = 0; i < 16; ++i) {
        scene.touchMesh(heroMesh, frameCounter);
        scene.touchTexture(heroTex, frameCounter);
        churnMeshes.push_back(scene.requestMeshAsync(makeSubdividedGridMesh(16u, 0.2f, -6.0f), 1u, true));
        churnTextures.push_back(scene.requestTextureAsync(128u, 128u, VK_FORMAT_R8G8B8A8_UNORM, churnPx.data(), churnPx.size(), false, false, 1u, true));
        submitOneFrame();
    }
    for (int settle = 0; settle < 24; ++settle) {
        scene.touchMesh(heroMesh, frameCounter);
        scene.touchTexture(heroTex, frameCounter);
        submitOneFrame();
    }

    const StreamingStats& stats = scene.getStreamingStats();
    std::cout << "  -> Eviction stats: meshesEvicted=" << stats.meshesEvictedTotal
              << ", texturesEvicted=" << stats.texturesEvictedTotal
              << ", trackedVram=" << (stats.trackedTotalVramBytes / 1024.0) << " KB"
              << " (hardCap=" << (vramBudget.hardVramBudgetBytes / 1024.0) << " KB)" << std::endl;
    check_true(scene.isAlive(heroMesh) && scene.isAlive(heroTex), "Pinned hero assets must survive LRU eviction");
    check_true(stats.meshesEvictedTotal > 0u, "Unreferenced LRU meshes must be evicted under tight VRAM budget");
    check_true(stats.texturesEvictedTotal > 0u, "Oldest LRU textures must be evicted under tight VRAM budget");
    check_true(stats.trackedTotalVramBytes <= vramBudget.hardVramBudgetBytes,
               "Tracked VRAM must remain bounded within hard cap");

    // -------------------------------------------------------------------------
    // TEST 4: Floating-Origin World Precision at 100 km
    // -------------------------------------------------------------------------
    std::cout << "[TEST 4] Floating-origin world rebasing at 100 km..." << std::endl;
    const glm::dvec3 farSectorOrigin(100000.0, 50000.0, -80000.0);
    // Destroy previous center instance so only the far-world instance sits at camera origin after rebase
    scene.destroyInstance(heroInst, frameCounter + 2u);

    MeshHandle farMesh = scene.createMesh(makeQuad(-0.7f, 0.7f, -0.7f, 0.7f, 0.0f));
    glm::dmat4 worldXf(1.0);
    worldXf[3] = glm::dvec4(farSectorOrigin, 1.0);
    MaterialGPU yellowMatDesc{};
    yellowMatDesc.albedo = glm::vec4(0.95f, 0.85f, 0.1f, 1.0f);
    yellowMatDesc.roughness = 0.8f;
    MaterialHandle yellowMat = scene.createMaterial(yellowMatDesc);

    InstanceHandle farInst = scene.createInstanceWorld({ .mesh = farMesh, .material = yellowMat }, worldXf);
    check_true(farInst.isValid(), "Far-world instance at 100 km created");

    renderer->setWorldOrigin(farSectorOrigin);
    check_true(renderer->worldOrigin() == farSectorOrigin, "World origin updated accurately");
    submitOneFrame();
    {
        auto px = readBackInternalPixels();
        const glm::vec4 center = px[size_t(32) * kWidth + 32u];
        std::cout << "  -> 100 km rebased center pixel RGB=("
                  << center.r << ", " << center.g << ", " << center.b << ")" << std::endl;
        check_true(center.r > 0.25f && center.g > 0.20f && center.b < center.r * 0.25f,
                   "100 km double-precision floating-origin rebasing renders yellow quad at camera origin");
    }

    (void)matteGray;
    vkDeviceWaitIdle(dev);
    vkDestroyCommandPool(dev, cmdPool, nullptr);
    const uint32_t valErrors = renderer->context().getValidationErrors();
    renderer->shutdown();
    renderer.reset();

    check_true(valErrors == 0u, "Vulkan validation errors must be 0");
    std::cout << "\n[SUCCESS] Async Open-World Streaming test passed (0 validation errors)!" << std::endl;
    return 0;
}
