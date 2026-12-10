#pragma once

#include "core/Config.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/EnvMapImportance.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Texture.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

class TransferManager;
struct PreparedScenePayload;

/// Unified owner of environment sky maps, HDRI importance tables, and shared utility textures
/// across both static scenes and streaming worlds.
class SceneEnvironment {
public:
    SceneEnvironment(VkDevice device,
                     VmaAllocator allocator,
                     VkQueue queue,
                     VkCommandPool commandPool,
                     TransferManager* transferManager = nullptr);
    ~SceneEnvironment() = default;

    SceneEnvironment(const SceneEnvironment&) = delete;
    SceneEnvironment& operator=(const SceneEnvironment&) = delete;

    void initUtilityTextures();

    void loadForStaticScene(const SceneData& sceneData,
                            uint32_t numLights,
                            const std::string& hdriPath,
                            const std::string& scenePath,
                            bool customHdri,
                            const Config* config,
                            const PreparedScenePayload* prebuilt = nullptr);

    void loadForStreamingWorld(const std::string& worldTime,
                               const std::string& hdriPath,
                               const Config& config);

    void updateDomeHeader(const Config& config,
                          const SceneData& sceneData,
                          uint32_t numLights,
                          bool isStreamingWorld = false);

    bool reloadHdri(const Config& config,
                    const SceneData& sceneData,
                    uint32_t numLights,
                    bool isStreamingWorld = false);

    [[nodiscard]] Texture* getEnvironmentMap() const noexcept { return m_environmentMap.get(); }
    [[nodiscard]] Buffer* getEnvImportanceBuffer() const noexcept { return m_envImportanceBuffer.get(); }
    [[nodiscard]] const EnvImportanceTable& getEnvImportanceTable() const noexcept { return m_envImportanceTable; }
    [[nodiscard]] bool isEnvNeeEnabled() const noexcept {
        return m_envImportanceTable.header.width > 0u && m_envImportanceTable.header.envSelectProb > 0.0f;
    }
    [[nodiscard]] float getEffectiveEnvIntensity() const noexcept { return m_activeEnvIntensity; }
    [[nodiscard]] const std::string& getCachedEnvKey() const noexcept { return m_cachedEnvKey; }

    [[nodiscard]] Texture* getDummyWhite() const noexcept { return m_dummyWhite.get(); }
    [[nodiscard]] Texture* getDummyNormal() const noexcept { return m_dummyNormal.get(); }
    [[nodiscard]] Texture* getBlueNoiseTexture() const noexcept { return m_blueNoiseTexture.get(); }

private:
    void uploadImportanceBufferFull();
    void uploadImportanceHeaderOnly();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    TransferManager* m_transferManager = nullptr;

    std::unique_ptr<Texture> m_environmentMap;
    std::unique_ptr<Buffer> m_envImportanceBuffer;
    EnvImportanceTable m_envImportanceTable{};
    bool m_envIsExplicitOrDome = false;
    std::string m_cachedEnvKey;
    float m_baseEnvIntensity = 1.0f;
    float m_activeEnvIntensity = 1.0f;

    std::unique_ptr<Texture> m_dummyWhite;
    std::unique_ptr<Texture> m_dummyNormal;
    std::unique_ptr<Texture> m_blueNoiseTexture;
};

} // namespace pathways
