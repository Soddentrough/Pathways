#include "core/PathwaysRenderer.hpp"
#include "core/Config.hpp"
#include "core/Logger.hpp"
#include "scene/Camera.hpp"

#include <glm/gtc/matrix_inverse.hpp>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace pathways {

PathwaysRenderer::PathwaysRenderer(const RendererCreateInfo& info)
    : m_shaderDir(info.shaderDir),
      m_width(std::max(1u, info.width)),
      m_height(std::max(1u, info.height)),
      m_enableMaterialSort(info.enableMaterialSort)
{
    if (info.external.device != VK_NULL_HANDLE) {
        m_context = std::make_unique<VulkanContext>(info.external, "Pathways Core (External)");
    } else {
        Config cfg{};
        cfg.headless = true;
        cfg.validation_layers = info.enableValidation;
        cfg.gpu_index = info.gpuIndex;
        cfg.width = m_width;
        cfg.height = m_height;
        m_context = std::make_unique<VulkanContext>(cfg, VK_NULL_HANDLE, "Pathways Core (Headless)");
    }

    VkDevice device = m_context->getDevice();
    VmaAllocator allocator = m_context->getAllocator();
    VkQueue queue = m_context->getGraphicsQueue();
    uint32_t queueFamily = m_context->getGraphicsQueueFamily();
    const uint32_t transferFamily = m_context->getTransferQueueFamily();
    const uint32_t asyncComputeFamily = m_context->getAsyncComputeQueueFamily();

    uint32_t qfCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &qfCount, nullptr);
    std::vector<VkQueueFamilyProperties> qfProps(qfCount);
    if (qfCount > 0) {
        vkGetPhysicalDeviceQueueFamilyProperties(m_context->getPhysicalDevice(), &qfCount, qfProps.data());
    }
    const VkQueueFlags transferQueueFlags = (transferFamily < qfCount)
        ? qfProps[transferFamily].queueFlags
        : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT);

    auto deduplicateFamilies = [](std::initializer_list<uint32_t> candidates) {
        std::vector<uint32_t> unique;
        for (uint32_t f : candidates) {
            if (f != UINT32_MAX && std::find(unique.begin(), unique.end(), f) == unique.end()) {
                unique.push_back(f);
            }
        }
        return unique;
    };
    const std::vector<uint32_t> bufferSharingFamilies = deduplicateFamilies({ queueFamily, asyncComputeFamily, transferFamily });
    const std::vector<uint32_t> asSharingFamilies = deduplicateFamilies({ queueFamily, asyncComputeFamily });

    m_deletionQueue = std::make_unique<DeletionQueue>();
    m_samplers = std::make_unique<SamplerCache>(device);
    m_transfer = std::make_unique<TransferManager>(device, allocator, queue, queueFamily);
    if (m_context->getTransferQueue() != VK_NULL_HANDLE && transferFamily != queueFamily) {
        m_asyncTransfer = std::make_unique<TransferManager>(
            device, allocator, m_context->getTransferQueue(), transferFamily,
            TransferManager::DEFAULT_RING_SIZE, transferQueueFlags);
    }
    m_asManager = std::make_unique<AccelerationStructureManager>(device, allocator, queue, queueFamily, asSharingFamilies);
    if (m_context->hasDedicatedAsyncCompute()) {
        m_asyncAsManager = std::make_unique<AccelerationStructureManager>(
            device, allocator, m_context->getAsyncComputeQueue(), asyncComputeFamily, asSharingFamilies);
    }

    const std::vector<char> updateTlasSpv = loadShaderBinary("update_tlas_instances.comp.spv");
    if (updateTlasSpv.empty()) {
        throw std::runtime_error("PathwaysRenderer: failed to load update_tlas_instances.comp.spv");
    }
    m_tlasUpdate = std::make_unique<GpuTlasUpdatePipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache());
    m_tlasUpdate->createPipeline(updateTlasSpv);

    m_proxyTlasUpdate = std::make_unique<GpuTlasUpdatePipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache());
    m_proxyTlasUpdate->createPipeline(updateTlasSpv);

    m_dynamicTlasUpdate = std::make_unique<GpuTlasUpdatePipeline>(
        device, allocator, m_context->hasSubgroupSizeControl(), m_context->getPipelineCache());
    m_dynamicTlasUpdate->setAllowTlasUpdate(true);
    m_dynamicTlasUpdate->createPipeline(updateTlasSpv);

    DynamicSceneServices sceneServices{
        .device = device,
        .allocator = allocator,
        .transfer = m_transfer.get(),
        .asyncTransfer = m_asyncTransfer.get(),
        .samplers = m_samplers.get(),
        .asManager = m_asManager.get(),
        .asyncAsManager = m_asyncAsManager.get(),
        .deletionQueue = m_deletionQueue.get(),
        .graphicsQueueFamily = queueFamily,
        .bufferSharingQueueFamilies = bufferSharingFamilies
    };
    m_scene = std::make_unique<DynamicSceneRegistry>(sceneServices);
    m_scene->attachTlasUpdatePipeline(m_tlasUpdate.get());
    m_scene->attachProxyTlasUpdatePipeline(m_proxyTlasUpdate.get());
    m_scene->attachDynamicTlasUpdatePipeline(m_dynamicTlasUpdate.get());

    const std::vector<char> classifySpv = loadShaderBinary("wavefront_classify.comp.spv");
    const std::vector<char> intersectSpv = loadShaderBinary("wavefront_intersect.comp.spv");
    const std::vector<char> shadowSpv = loadShaderBinary("wavefront_shadow.comp.spv");
    const std::vector<char> shadeDiffSpv = loadShaderBinary("wavefront_shade_diffuse.comp.spv");
    const std::vector<char> shadeDielSpv = loadShaderBinary("wavefront_shade_dielectric.comp.spv");
    const std::vector<char> shadeCompSpv = loadShaderBinary("wavefront_shade_complex.comp.spv");
    const std::vector<char> shadeEmisSpv = loadShaderBinary("wavefront_shade_emissive.comp.spv");
    if (classifySpv.empty() || intersectSpv.empty() || shadowSpv.empty() ||
        shadeDiffSpv.empty() || shadeDielSpv.empty() || shadeCompSpv.empty() || shadeEmisSpv.empty()) {
        throw std::runtime_error("PathwaysRenderer: failed to load core wavefront SPIR-V binaries");
    }
    (void)m_enableMaterialSort;

    const std::vector<char> shadeDiffSecSpv = loadShaderBinary("wavefront_shade_diffuse_sec.comp.spv");
    const std::vector<char> shadeCompSecSpv = loadShaderBinary("wavefront_shade_complex_sec.comp.spv");
    const std::vector<char> shadeDielSecSpv = loadShaderBinary("wavefront_shade_dielectric_sec.comp.spv");

    m_wavefront = std::make_unique<WavefrontPipeline>(
        device, allocator, m_width, m_height,
        classifySpv, intersectSpv, shadowSpv,
        shadeDiffSpv, shadeDielSpv, shadeCompSpv, shadeEmisSpv,
        m_context->supportsDgcExecutionSet() && Config::dgcExecSetRequested(),
        shadeDiffSecSpv, shadeCompSecSpv,
        true,
        m_context->hasSubgroupSizeControl(),
        0u,
        m_context->getPipelineCache(),
        shadeDielSecSpv
    );
    const std::vector<char> cohPrepSpv = loadShaderBinary("wavefront_coherence_sort_prep.comp.spv");
    const std::vector<char> cohHistSpv = loadShaderBinary("wavefront_coherence_sort_hist.comp.spv");
    const std::vector<char> cohPrefixSpv = loadShaderBinary("wavefront_coherence_sort_prefix.comp.spv");
    const std::vector<char> cohScatterSpv = loadShaderBinary("wavefront_coherence_sort_scatter.comp.spv");
    if (!cohPrepSpv.empty() && !cohHistSpv.empty() && !cohPrefixSpv.empty() && !cohScatterSpv.empty()) {
        m_wavefront->initCoherenceSortPipelines(cohPrepSpv, cohHistSpv, cohPrefixSpv, cohScatterSpv);
    }
    m_scene->attachWavefrontPipeline(m_wavefront.get());

    for (auto& ubo : m_cameraUbos) {
        ubo = std::make_unique<Buffer>(
            allocator,
            sizeof(CameraUniform),
            VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
    }

    createInternalOutputImage(m_width, m_height);
    m_initialized = true;
}

PathwaysRenderer::~PathwaysRenderer() {
    shutdown();
}

void PathwaysRenderer::shutdown() {
    if (m_shutdown) {
        return;
    }
    m_shutdown = true;

    if (m_context && m_context->getDevice() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_context->getDevice());
    }
    if (m_asyncAsManager) {
        m_asyncAsManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_asManager) {
        m_asManager->waitAllAsyncBlasBuilds(m_deletionQueue.get(), 1'000'000ull);
    }
    if (m_asyncTransfer) {
        m_asyncTransfer->waitIdle();
    }
    if (m_transfer) {
        m_transfer->waitIdle();
    }

    m_internalOutputImage.reset();
    for (auto& ubo : m_cameraUbos) {
        ubo.reset();
    }
    m_wavefront.reset();
    m_scene.reset();
    m_tlasUpdate.reset();
    m_proxyTlasUpdate.reset();
    m_dynamicTlasUpdate.reset();
    m_asyncAsManager.reset();
    m_asManager.reset();
    m_asyncTransfer.reset();
    m_transfer.reset();
    m_samplers.reset();
    if (m_deletionQueue) {
        m_deletionQueue->flushAll();
        m_deletionQueue.reset();
    }
    m_context.reset();
}

void PathwaysRenderer::resize(uint32_t newWidth, uint32_t newHeight, uint64_t retireTimeline) {
    if (m_shutdown || newWidth == 0u || newHeight == 0u) {
        return;
    }
    if (newWidth == m_width && newHeight == m_height) {
        return;
    }

    m_width = newWidth;
    m_height = newHeight;

    if (m_internalOutputImage) {
        if (m_deletionQueue) {
            m_deletionQueue->defer(retireTimeline, std::move(m_internalOutputImage));
        } else {
            m_internalOutputImage.reset();
        }
    }
    createInternalOutputImage(m_width, m_height);
    if (m_wavefront) {
        m_wavefront->resize(m_width, m_height);
    }
}

void PathwaysRenderer::beginFrame(uint64_t completedTimeline, uint64_t currentTimeline) {
    if (m_shutdown) {
        return;
    }
    if (m_deletionQueue) {
        m_deletionQueue->flush(completedTimeline);
    }
    if (m_scene) {
        m_scene->tickStreaming(completedTimeline, currentTimeline);
        m_scene->flushUploads(currentTimeline);
    }
}

void PathwaysRenderer::recordRender(const RenderFrameParams& params) {
    if (m_shutdown || params.cmd == VK_NULL_HANDLE) {
        return;
    }

    const uint32_t slot = params.frameSlot & 1u;
    VkCommandBuffer cmd = params.cmd;

    CameraUniform camUbo{};
    camUbo.viewInverse = glm::inverse(params.camera.viewMatrix);
    camUbo.projInverse = glm::inverse(params.camera.projMatrix);
    camUbo.prevViewProj = params.camera.prevViewProj;
    camUbo.unjitteredViewProj = params.camera.projMatrix * params.camera.viewMatrix;
    camUbo.position = glm::vec4(params.camera.position, 1.0f);
    const float aspect = (m_height > 0u)
        ? (static_cast<float>(m_width) / static_cast<float>(m_height))
        : 1.0f;
    camUbo.viewParams = glm::vec4(params.camera.fovDegrees, aspect, params.camera.nearPlane, params.camera.farPlane);
    camUbo.frameIndex = static_cast<uint32_t>(params.frameIndex);
    camUbo.spp = std::max(1u, params.spp);
    camUbo.maxBounces = std::max(1u, params.maxBounces);
    camUbo.jitterOffset = glm::vec4(
        params.camera.jitterPx.x,
        params.camera.jitterPx.y,
        (m_width > 0u) ? (-2.0f * params.camera.jitterPx.x / static_cast<float>(m_width)) : 0.0f,
        (m_height > 0u) ? (2.0f * params.camera.jitterPx.y / static_cast<float>(m_height)) : 0.0f
    );
    camUbo.prevJitterOffset = glm::vec4(params.camera.jitterPx.x, params.camera.jitterPx.y, 0.0f, 0.0f);
    uint32_t flags = 0u;
    if (params.enableDirectLighting)   flags |= (1u << 0);
    if (params.enableIndirectLighting) flags |= (1u << 1);
    if (params.enableSpecular)         flags |= (1u << 2);
    if (params.enableRefraction)       flags |= (1u << 3);
    if (params.enableShadows)          flags |= (1u << 4);
    if (!params.accumulate)            flags |= (1u << 23);
    if (params.clusterDebugMode == 1u) flags |= (1u << 17);
    else if (params.clusterDebugMode == 2u) flags |= (1u << 18);
    if (params.enableProxyBvh && m_scene->getProxyTlasInstanceCount() > 0u && m_scene->hasProxyOnlyInstances()) {
        flags |= (1u << 19);
        const float fovDeg = std::clamp(params.camera.fovDegrees, 5.0f, 170.0f);
        const float projScale = (static_cast<float>(std::max(1u, m_height)) * 0.5f) /
                                std::tan(glm::radians(fovDeg) * 0.5f);
        const float tauPx = std::max(0.5f, params.lodErrorThresholdPx);
        const float shadowStretch = m_scene->getDirectionalShadowStretch();
        const float farPlane = std::max(100.0f, params.camera.farPlane);
        const float overlapMargin = std::max(0.05f, farPlane * 1e-4f);
        const float detailRayMax = std::clamp(overlapMargin * 25.0f * shadowStretch, overlapMargin * 2.0f, farPlane * 0.25f);
        const float detailSecCutoff = std::max(detailRayMax * 2.0f, (detailRayMax * 0.25f * projScale) / (4.0f * tauPx));
        const float detailPrimShdCutoff = std::max(detailSecCutoff, (detailRayMax * 0.25f * projScale) / (2.0f * tauPx));
        camUbo.position.w = 0.0f;
        camUbo.dualTlasParams = glm::vec4(detailRayMax, overlapMargin, detailSecCutoff, detailPrimShdCutoff);
    }
    if (m_scene->getDynamicTlasInstanceCount() > 0u) {
        flags |= (1u << 30);
    }
    camUbo.flags = flags;

    std::memcpy(m_cameraUbos[slot]->map(), &camUbo, sizeof(CameraUniform));
    m_cameraUbos[slot]->flush(0, sizeof(CameraUniform));

    m_scene->recordStreamingBarriers(cmd, params.frameIndex);
    if (params.enableGpuLodCut) {
        const float fovDeg = std::clamp(params.camera.fovDegrees, 5.0f, 170.0f);
        const float projScale = (static_cast<float>(std::max(1u, m_height)) * 0.5f) /
                                std::tan(glm::radians(fovDeg) * 0.5f);
        GpuLodCutParams lodCut{};
        lodCut.enableGpuLodCut = true;
        lodCut.errorThresholdPx = params.lodErrorThresholdPx;
        lodCut.cameraPos = params.camera.position;
        lodCut.projScale = projScale;
        m_scene->recordTlasUpdate(cmd, slot, params.frameIndex, &lodCut);
    } else {
        m_scene->recordTlasUpdate(cmd, slot, params.frameIndex);
    }

    const bool useExternalTarget = (params.targetImage != VK_NULL_HANDLE && params.targetImageView != VK_NULL_HANDLE);
    VkImage targetImg = useExternalTarget ? params.targetImage : m_internalOutputImage->getImage();
    VkImageView targetView = useExternalTarget ? params.targetImageView : m_internalOutputImage->getImageView();

    if (useExternalTarget) {
        VkImageMemoryBarrier2 imgBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        imgBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        imgBarrier.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        imgBarrier.dstStageMask = params.clearTargetBeforeRender
            ? VK_PIPELINE_STAGE_2_CLEAR_BIT
            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        imgBarrier.dstAccessMask = params.clearTargetBeforeRender
            ? VK_ACCESS_2_TRANSFER_WRITE_BIT
            : (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        imgBarrier.oldLayout = params.clearTargetBeforeRender
            ? VK_IMAGE_LAYOUT_UNDEFINED
            : VK_IMAGE_LAYOUT_GENERAL;
        imgBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        imgBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imgBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imgBarrier.image = targetImg;
        imgBarrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = 1u;
        dep.pImageMemoryBarriers = &imgBarrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    } else {
        m_internalOutputImage->transitionLayout(
            cmd,
            VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
            params.clearTargetBeforeRender
                ? VK_PIPELINE_STAGE_2_CLEAR_BIT
                : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            params.clearTargetBeforeRender
                ? VK_ACCESS_2_TRANSFER_WRITE_BIT
                : (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
        );
    }

    if (params.clearTargetBeforeRender) {
        const VkClearColorValue clearZero{ { 0.0f, 0.0f, 0.0f, 1.0f } };
        const VkImageSubresourceRange fullRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
        vkCmdClearColorImage(cmd, targetImg, VK_IMAGE_LAYOUT_GENERAL, &clearZero, 1u, &fullRange);

        VkMemoryBarrier2 postClear{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        postClear.srcStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
        postClear.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        postClear.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        postClear.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        VkDependencyInfo depClear{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        depClear.memoryBarrierCount = 1u;
        depClear.pMemoryBarriers = &postClear;
        vkCmdPipelineBarrier2(cmd, &depClear);
    }

    const VkAccelerationStructureKHR staticTlas = m_scene->getTlasHandle();
    const VkAccelerationStructureKHR dynTlas = m_scene->getDynamicTlasHandle();
    const VkAccelerationStructureKHR primaryTlas = (staticTlas != VK_NULL_HANDLE) ? staticTlas : dynTlas;
    if (primaryTlas == VK_NULL_HANDLE || m_scene->aliveInstanceCount() == 0u) {
        return;
    }

    std::vector<VkDescriptorImageInfo> bindlessTexInfos = m_scene->getBindlessDescriptorInfos();
    if (bindlessTexInfos.empty()) {
        bindlessTexInfos.push_back(m_scene->getDummyWhiteTexture()->getDescriptorInfo());
    }

    m_wavefront->updateSceneDescriptors(
        slot,
        targetView,
        m_cameraUbos[slot]->getBuffer(),
        m_scene->getDummyTriangleBuffer()->getBuffer(), m_scene->getDummyTriangleBuffer()->getSize(),
        m_scene->getMaterialBuffer()->getBuffer(), m_scene->getMaterialBuffer()->getSize(),
        m_scene->getLightBuffer()->getBuffer(), m_scene->getLightBuffer()->getSize(),
        primaryTlas,
        m_scene->getDummyWhiteTexture()->getDescriptorInfo(),
        bindlessTexInfos,
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE,
        m_scene->getLightTreeBuffer()->getBuffer(), m_scene->getLightTreeBuffer()->getSize(),
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        m_scene->getInstanceBuffer()->getBuffer(), m_scene->getInstanceBuffer()->getSize(),
        VK_NULL_HANDLE, VK_NULL_HANDLE,
        m_scene->getMaterialArchetypeBuffer()->getBuffer(), m_scene->getMaterialArchetypeBuffer()->getSize(),
        m_scene->getShadeMaterialBuffer()->getBuffer(), m_scene->getShadeMaterialBuffer()->getSize(),
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE, 0,
        m_scene->getProxyTlasHandle(),
        VK_NULL_HANDLE, 0,
        dynTlas
    );

    m_wavefront->setAdaptiveRayBudgetView(params.adaptiveRayBudgetView, static_cast<int32_t>(slot));

    WavefrontSceneData sceneData{};
    sceneData.numTriangles = m_scene->getTotalTriangleCount();
    sceneData.numMaterials = m_scene->getMaterialSlotCount();
    sceneData.numLights = m_scene->getActiveLightCount();
    sceneData.hasEnvMap = 0u;
    sceneData.envMapIntensity = 0.0f;
    sceneData.frameIndex = static_cast<uint32_t>(params.frameIndex);
    sceneData.accumulateHistory = params.accumulate ? 1u : 0u;
    sceneData.numOpaqueTriangles = m_scene->getTotalOpaqueTriangleCount();
    sceneData.cameraFlags = camUbo.flags;
    sceneData.boundsMin = glm::vec3(-500.0f);
    sceneData.boundsMax = glm::vec3(500.0f);
    sceneData.sceneBoundsMin = glm::vec3(-500.0f);
    sceneData.sceneBoundsMax = glm::vec3(500.0f);
    sceneData.displayHeight = params.displayHeight;
    sceneData.adaptiveMaxExtraRays = params.adaptiveMaxExtraRays;

    m_wavefront->recordFrame(cmd, slot, m_width, m_height, camUbo.spp, camUbo.maxBounces, sceneData);
}

std::vector<char> PathwaysRenderer::loadShaderBinary(const std::string& filename) const {
    std::vector<std::filesystem::path> candidates;
    if (!m_shaderDir.empty()) {
        candidates.push_back(std::filesystem::path(m_shaderDir) / filename);
    }
#ifdef SHADER_DIR
    candidates.push_back(std::filesystem::path(SHADER_DIR) / filename);
#endif
    candidates.push_back(std::filesystem::path("build/windows-clang-release/shaders") / filename);
    candidates.push_back(std::filesystem::path("shaders") / filename);
    candidates.push_back(std::filesystem::path("shaders/spv") / filename);

    for (const auto& p : candidates) {
        std::ifstream f(p, std::ios::binary | std::ios::ate);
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

void PathwaysRenderer::createInternalOutputImage(uint32_t width, uint32_t height) {
    m_internalOutputImage = std::make_unique<Image>(
        m_context->getDevice(),
        m_context->getAllocator(),
        width,
        height,
        VK_FORMAT_R16G16B16A16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
    );
}

} // namespace pathways
