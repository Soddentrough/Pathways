#include "scene/SceneEnvironment.hpp"
#include "scene/SceneManager.hpp"
#include "core/Logger.hpp"
#include "vulkan/TransferManager.hpp"

#include <algorithm>

namespace pathways {

SceneEnvironment::SceneEnvironment(VkDevice device,
                                   VmaAllocator allocator,
                                   VkQueue queue,
                                   VkCommandPool commandPool,
                                   TransferManager* transferManager)
    : m_device(device),
      m_allocator(allocator),
      m_queue(queue),
      m_commandPool(commandPool),
      m_transferManager(transferManager) {
}

void SceneEnvironment::initUtilityTextures() {
    if (!m_dummyWhite) {
        m_dummyWhite = Texture::createDummyWhite(m_device, m_allocator, m_queue, m_commandPool);
    }
    if (!m_dummyNormal) {
        m_dummyNormal = Texture::createDummyNormal(m_device, m_allocator, m_queue, m_commandPool);
    }
    if (!m_blueNoiseTexture) {
        m_blueNoiseTexture = Texture::createBlueNoise64(m_device, m_allocator, m_queue, m_commandPool);
    }
}

void SceneEnvironment::uploadImportanceBufferFull() {
    const std::vector<uint8_t> bytes = packEnvImportanceBufferBytes(m_envImportanceTable);
    const VkDeviceSize bufSize = static_cast<VkDeviceSize>(bytes.size());

    if (m_transferManager) {
        m_envImportanceBuffer = std::make_unique<Buffer>(
            m_allocator, bufSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0
        );
        m_transferManager->beginBatch();
        m_transferManager->uploadBuffer(
            *m_envImportanceBuffer, bytes.data(), bufSize, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        const uint64_t ticket = m_transferManager->submitBatch();
        m_transferManager->wait(ticket);
        Logger::info("Env Importance Table: {}x{}, totalFlux={:.3f}, envSelectProb={:.3f}, intensity={:.3f}",
                     m_envImportanceTable.header.width,
                     m_envImportanceTable.header.height,
                     m_envImportanceTable.header.envTotalFlux,
                     m_envImportanceTable.header.envSelectProb,
                     m_activeEnvIntensity);
        return;
    }

    if (m_device != VK_NULL_HANDLE && m_queue != VK_NULL_HANDLE) {
        vkQueueWaitIdle(m_queue);
    }
    m_envImportanceBuffer = std::make_unique<Buffer>(
        m_allocator, bufSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    Buffer staging(
        m_allocator, bufSize,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    staging.copyFrom(bytes.data(), bufSize);

    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = m_commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    VkBufferCopy copyRegion{ 0, 0, bufSize };
    vkCmdCopyBuffer(cmd, staging.getBuffer(), m_envImportanceBuffer->getBuffer(), 1, &copyRegion);

    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;
    VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submitInfo.commandBufferInfoCount = 1;
    submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
    vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
    vkQueueWaitIdle(m_queue);
    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);

    Logger::info("Env Importance Table: {}x{}, totalFlux={:.3f}, envSelectProb={:.3f}, intensity={:.3f}",
                 m_envImportanceTable.header.width,
                 m_envImportanceTable.header.height,
                 m_envImportanceTable.header.envTotalFlux,
                 m_envImportanceTable.header.envSelectProb,
                 m_activeEnvIntensity);
}

void SceneEnvironment::uploadImportanceHeaderOnly() {
    if (!m_envImportanceBuffer) return;

    if (m_transferManager) {
        m_transferManager->beginBatch();
        m_transferManager->uploadBuffer(
            *m_envImportanceBuffer,
            &m_envImportanceTable.header,
            sizeof(EnvImportanceHeader),
            0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
        const uint64_t ticket = m_transferManager->submitBatch();
        m_transferManager->wait(ticket);
        return;
    }

    if (m_device != VK_NULL_HANDLE && m_queue != VK_NULL_HANDLE) {
        vkQueueWaitIdle(m_queue);
        VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocInfo.commandPool = m_commandPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

        VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &beginInfo);

        vkCmdUpdateBuffer(cmd, m_envImportanceBuffer->getBuffer(), 0, sizeof(EnvImportanceHeader), &m_envImportanceTable.header);

        VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
        barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);

        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmitInfo.commandBuffer = cmd;
        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
        vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(m_queue);
        vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);
    }
}

void SceneEnvironment::loadForStaticScene(const SceneData& sceneData,
                                            uint32_t numLights,
                                            const std::string& hdriPath,
                                            const std::string& scenePath,
                                            bool customHdri,
                                            const Config* config,
                                            const PreparedScenePayload* prebuilt) {
    initUtilityTextures();

    const bool useDomeAttrs = (!customHdri && sceneData.hasDomeLight);
    const glm::vec3 envTint = useDomeAttrs ? sceneData.domeLightColor : glm::vec3(1.0f);
    const bool solidColorDome = useDomeAttrs && sceneData.domeLightHdriPath.empty();
    m_baseEnvIntensity = useDomeAttrs ? sceneData.domeLightIntensity : 1.0f;
    m_activeEnvIntensity = m_baseEnvIntensity * (config ? std::max(0.0f, config->hdri_intensity) : 1.0f);

    const std::string envKey = Texture::computeEnvironmentCacheKey(
        hdriPath, scenePath, sceneData.domeLightHdriPath, envTint, solidColorDome);
    if (m_environmentMap != nullptr && m_envImportanceBuffer != nullptr &&
        !envKey.empty() && envKey == m_cachedEnvKey) {
        if (config) {
            updateDomeHeader(*config, sceneData, numLights, false);
        } else {
            Config defaultCfg{};
            updateDomeHeader(defaultCfg, sceneData, numLights, false);
        }
        Logger::info("Env Importance Table (cached): {}x{}, totalFlux={:.3f}, envSelectProb={:.3f}, intensity={:.3f}",
                     m_envImportanceTable.header.width,
                     m_envImportanceTable.header.height,
                     m_envImportanceTable.header.envTotalFlux,
                     m_envImportanceTable.header.envSelectProb,
                     m_activeEnvIntensity);
        return;
    }

    if (prebuilt && prebuilt->cpuPrepared && prebuilt->preparedEnv.valid &&
        !envKey.empty() && prebuilt->preparedEnv.cacheKey == envKey) {
        m_environmentMap = Texture::uploadPreparedEnvCpu(
            m_device, m_allocator, m_queue, m_commandPool,
            prebuilt->preparedEnv
        );
        m_envImportanceTable = prebuilt->preparedEnv.importanceTable;
        m_envIsExplicitOrDome = prebuilt->preparedEnv.usedExplicitOrDome;
    } else {
        m_environmentMap = Texture::createSceneEnvironmentMap(
            m_device, m_allocator, m_queue, m_commandPool,
            hdriPath, scenePath, sceneData.domeLightHdriPath,
            &m_envImportanceTable, envTint, solidColorDome, &m_envIsExplicitOrDome
        );
    }

    const float explicitIrr = computeExplicitLightIrradianceEstimate(sceneData.lights, sceneData.sceneRadius);
    m_envImportanceTable.header.envSelectProb = computeEnvSelectProb(
        m_environmentMap != nullptr,
        m_envImportanceTable.header.envTotalFlux,
        m_activeEnvIntensity,
        numLights,
        explicitIrr,
        m_envIsExplicitOrDome,
        sceneData.hasFallbackSun
    );
    populateEnvDomeHeader(
        m_envImportanceTable.header,
        sceneData.focalBoundsMin,
        sceneData.focalBoundsMax,
        sceneData.focalRadius,
        config ? config->hdri_ground_projection : false,
        config ? config->hdri_rotation_deg : 0.0f,
        config ? config->hdri_dome_height : 0.0f,
        config ? config->hdri_dome_radius : 0.0f,
        config ? config->hdri_shadow_strength : 1.0f
    );
    uploadImportanceBufferFull();
    m_cachedEnvKey = m_environmentMap ? envKey : std::string();
}

void SceneEnvironment::loadForStreamingWorld(const std::string& worldTime,
                                               const std::string& hdriPath,
                                               const Config& config) {
    initUtilityTextures();

    m_envImportanceTable = EnvImportanceTable{};
    m_baseEnvIntensity = 1.0f;
    m_activeEnvIntensity = std::max(0.0f, config.hdri_intensity);

    const bool isNight = (worldTime == "night");
    const bool isDusk = (worldTime == "dusk");

    if (!hdriPath.empty()) {
        bool envIsExplicit = true;
        m_environmentMap = Texture::createSceneEnvironmentMap(
            m_device, m_allocator, m_queue, m_commandPool,
            hdriPath, "", "",
            &m_envImportanceTable, glm::vec3(1.0f), false, &envIsExplicit
        );
        m_envImportanceTable.header.envSelectProb = 0.25f;
        m_envIsExplicitOrDome = envIsExplicit;
    } else if (isNight) {
        m_environmentMap = Texture::createProceduralNightHdrSky(
            m_device, m_allocator, m_queue, m_commandPool, 4096u, 2048u, &m_envImportanceTable
        );
        m_envImportanceTable.header.envSelectProb = 0.12f;
        m_envIsExplicitOrDome = false;
    } else if (isDusk) {
        m_environmentMap = Texture::createProceduralDuskHdrSky(
            m_device, m_allocator, m_queue, m_commandPool, 2048u, 1024u, &m_envImportanceTable
        );
        m_envImportanceTable.header.envSelectProb = 0.18f;
        m_envIsExplicitOrDome = false;
    } else {
        m_environmentMap = Texture::createProceduralHdrSky(
            m_device, m_allocator, m_queue, m_commandPool, 1024u, 512u, &m_envImportanceTable
        );
        m_envImportanceTable.header.envSelectProb = 0.25f;
        m_envIsExplicitOrDome = false;
    }

    populateEnvDomeHeader(
        m_envImportanceTable.header,
        glm::vec3(-30000.0f, -500.0f, -30000.0f),
        glm::vec3(30000.0f, 2200.0f, 30000.0f),
        120.0f,
        config.hdri_ground_projection,
        config.hdri_rotation_deg,
        config.hdri_dome_height,
        config.hdri_dome_radius,
        config.hdri_shadow_strength
    );
    uploadImportanceBufferFull();
    m_cachedEnvKey = "__streaming__:" + worldTime + ":" + hdriPath;
}

void SceneEnvironment::updateDomeHeader(const Config& config,
                                        const SceneData& sceneData,
                                        uint32_t numLights,
                                        bool isStreamingWorld) {
    m_activeEnvIntensity = m_baseEnvIntensity * std::max(0.0f, config.hdri_intensity);
    if (!isStreamingWorld) {
        const float explicitIrr = computeExplicitLightIrradianceEstimate(sceneData.lights, sceneData.sceneRadius);
        m_envImportanceTable.header.envSelectProb = computeEnvSelectProb(
            m_environmentMap != nullptr,
            m_envImportanceTable.header.envTotalFlux,
            m_activeEnvIntensity,
            numLights,
            explicitIrr,
            m_envIsExplicitOrDome,
            sceneData.hasFallbackSun
        );
    }
    const glm::vec3 domeBoundsMin = isStreamingWorld
        ? glm::vec3(-30000.0f, -500.0f, -30000.0f)
        : sceneData.focalBoundsMin;
    const glm::vec3 domeBoundsMax = isStreamingWorld
        ? glm::vec3(30000.0f, 2200.0f, 30000.0f)
        : sceneData.focalBoundsMax;
    const float domeFocalRadius = isStreamingWorld ? 120.0f : sceneData.focalRadius;

    populateEnvDomeHeader(
        m_envImportanceTable.header,
        domeBoundsMin,
        domeBoundsMax,
        domeFocalRadius,
        config.hdri_ground_projection,
        config.hdri_rotation_deg,
        config.hdri_dome_height,
        config.hdri_dome_radius,
        config.hdri_shadow_strength
    );
    uploadImportanceHeaderOnly();
}

bool SceneEnvironment::reloadHdri(const Config& config,
                                  const SceneData& sceneData,
                                  uint32_t numLights,
                                  bool isStreamingWorld) {
    if (isStreamingWorld) {
        loadForStreamingWorld(config.world_time, config.custom_hdri ? config.hdri_path : std::string(), config);
        return m_environmentMap != nullptr;
    }

    const bool useDomeAttrs = (!config.custom_hdri && sceneData.hasDomeLight);
    const glm::vec3 envTint = useDomeAttrs ? sceneData.domeLightColor : glm::vec3(1.0f);
    const bool solidColorDome = useDomeAttrs && sceneData.domeLightHdriPath.empty();
    m_baseEnvIntensity = useDomeAttrs ? sceneData.domeLightIntensity : 1.0f;
    m_activeEnvIntensity = m_baseEnvIntensity * std::max(0.0f, config.hdri_intensity);

    auto nextEnv = Texture::createSceneEnvironmentMap(
        m_device, m_allocator, m_queue, m_commandPool,
        config.hdri_path, config.scene_path, sceneData.domeLightHdriPath,
        &m_envImportanceTable, envTint, solidColorDome, &m_envIsExplicitOrDome
    );
    if (!nextEnv) {
        return false;
    }
    m_environmentMap = std::move(nextEnv);
    m_cachedEnvKey = Texture::computeEnvironmentCacheKey(
        config.hdri_path, config.scene_path, sceneData.domeLightHdriPath, envTint, solidColorDome);

    const float explicitIrr = computeExplicitLightIrradianceEstimate(sceneData.lights, sceneData.sceneRadius);
    m_envImportanceTable.header.envSelectProb = computeEnvSelectProb(
        m_environmentMap != nullptr,
        m_envImportanceTable.header.envTotalFlux,
        m_activeEnvIntensity,
        numLights,
        explicitIrr,
        m_envIsExplicitOrDome,
        sceneData.hasFallbackSun
    );
    populateEnvDomeHeader(
        m_envImportanceTable.header,
        sceneData.focalBoundsMin,
        sceneData.focalBoundsMax,
        sceneData.focalRadius,
        config.hdri_ground_projection,
        config.hdri_rotation_deg,
        config.hdri_dome_height,
        config.hdri_dome_radius,
        config.hdri_shadow_strength
    );
    uploadImportanceBufferFull();
    return true;
}

} // namespace pathways
