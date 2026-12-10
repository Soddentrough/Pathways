#pragma once

#include "core/Config.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/SceneRegistry.hpp"
#include "scene/GltfLoader.hpp"
#include "scene/UsdLoader.hpp"
#include "scene/EnvMapImportance.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Texture.hpp"
#include "scene/Camera.hpp"
#include "scene/LightMapping.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <memory>
#include <array>
#include <vector>
#include <string>
#include <future>
#include <atomic>
#include <filesystem>

namespace pathways {

class SceneGeometryPipeline;
class TransferManager;
class SamplerCache;

struct PreparedScenePayload {
    SceneData scene;
    std::vector<glm::vec4> positions;
    std::vector<TriangleShadeGPU> shadeTriangles;
    std::vector<uint32_t> materialArchetypes;
    std::vector<ShadeMaterialGPU> shadeMaterials;
    LightMappingStats lightMappingStats{};
    uint32_t numOpaqueTriangles = 0;
    bool hasNonOpaque = false;
    bool hasAlphaMask = false;
    bool hasAlphaShadow = false;
    bool cpuPrepared = false;
    PreparedEnvCpuData preparedEnv{};
};

class SceneManager {
public:
    SceneManager(VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool commandPool,
                 TransferManager* transferManager = nullptr, SamplerCache* samplerCache = nullptr);
    ~SceneManager();

    SceneManager(const SceneManager&) = delete;
    SceneManager& operator=(const SceneManager&) = delete;

    // Discovery & Path Resolution
    static std::filesystem::path discoverScenesDirectory();
    void discoverScenes(const std::filesystem::path& scenesDir = "");
    static bool isProceduralCornellBoxPath(const std::string& path);
    std::string resolveScenePath(const std::string& inputPath) const;
    std::string detectSceneHdri(const std::string& scenePath) const;
    std::string getActiveSceneName(const std::string& fallbackPath = "") const;

    // Available scenes queries
    [[nodiscard]] const std::vector<SceneEntry>& getAvailableScenes() const noexcept { return m_availableScenes; }
    [[nodiscard]] int getCurrentSceneIndex() const noexcept { return m_currentSceneIndex; }
    void setCurrentSceneIndex(int idx) noexcept { m_currentSceneIndex = idx; }

    // Scene loading (synchronous)
    static SceneData loadRawSceneData(const std::string& filepath, const UsdLoadOptions& usdOptions);

    // Asynchronous scene loading
    void requestSceneChange(const std::string& filepath, const Config& config);
    [[nodiscard]] bool isSceneLoading() const noexcept { return m_isSceneLoading.load(); }
    [[nodiscard]] const std::string& getLoadingSceneName() const noexcept { return m_loadingSceneName; }
    [[nodiscard]] const std::string& getLoadingScenePath() const noexcept { return m_loadingScenePath; }
    [[nodiscard]] std::chrono::steady_clock::time_point getLoadingStartTime() const noexcept { return m_sceneLoadingStartTime; }
    [[nodiscard]] float getLoadingElapsedSec() const noexcept {
        if (!m_isSceneLoading.load()) return 0.0f;
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<float>(now - m_sceneLoadingStartTime).count();
    }
    bool pollAsyncLoading(SceneData& outScene, std::string& outPath);
    bool pollAsyncLoadingPrepared(PreparedScenePayload& outPayload, std::string& outPath);

    // Ingest & Apply Scene
    bool ingestSceneData(SceneData newScene, const std::string& filepath, const Config& config,
                         SceneGeometryPipeline* geomPipeline,
                         PreparedScenePayload* prebuilt = nullptr);

    void uploadGpuBuffers(SceneGeometryPipeline* geomPipeline,
                          PreparedScenePayload* prebuilt = nullptr);
    void updateDynamicLights(SceneData& sceneData, bool immediateHostCopy = false);
    void recordDynamicLightUpload(VkCommandBuffer cmd, uint32_t frameSlot);
    void releasePositionBuffer() noexcept { m_positionBuffer.reset(); }
    void loadTextures(const std::string& hdriPath, const std::string& scenePath, bool customHdri = false,
                      const Config* config = nullptr, PreparedScenePayload* prebuilt = nullptr);
    void updateEnvDomeHeader(const Config& config);
    bool reloadEnvironmentMap(const Config& config);
    void updateCamera(Camera* camera, const Config& config);

    // Accessors for Scene Data
    [[nodiscard]] const SceneData& getSceneData() const noexcept { return m_sceneData; }
    [[nodiscard]] SceneData& getSceneData() noexcept { return m_sceneData; }
    [[nodiscard]] uint32_t getNumTriangles() const noexcept { return m_numTriangles; }
    [[nodiscard]] uint64_t getNumInstancedTriangles() const noexcept { return m_numInstancedTriangles; }
    [[nodiscard]] uint32_t getNumInstances() const noexcept { return m_numInstances; }
    [[nodiscard]] uint32_t getNumOpaqueTriangles() const noexcept { return m_numOpaqueTriangles; }
    [[nodiscard]] uint32_t getNumMaterials() const noexcept { return m_numMaterials; }
    [[nodiscard]] uint32_t getNumLights() const noexcept { return m_numLights; }
    [[nodiscard]] bool hasNonOpaque() const noexcept { return m_sceneHasNonOpaque; }
    [[nodiscard]] bool hasAlphaMask() const noexcept { return m_sceneHasAlphaMask; }
    [[nodiscard]] bool hasAlphaShadow() const noexcept { return m_sceneHasAlphaShadow; }
    [[nodiscard]] float getCachedDivergentAreaRatio() const noexcept { return m_cachedDivergentAreaRatio; }
    void setCachedDivergentAreaRatio(float r) noexcept { m_cachedDivergentAreaRatio = r; }

    // Accessors for Scene GPU Buffers
    [[nodiscard]] Buffer* getPositionBuffer() const noexcept { return m_positionBuffer.get(); }
    [[nodiscard]] Buffer* getTriangleBuffer() const noexcept { return m_triangleBuffer.get(); }
    [[nodiscard]] Buffer* getMaterialBuffer() const noexcept { return m_materialBuffer.get(); }
    [[nodiscard]] Buffer* getMaterialArchetypeBuffer() const noexcept { return m_materialArchetypeBuffer.get(); }
    [[nodiscard]] Buffer* getShadeMaterialBuffer() const noexcept { return m_shadeMaterialBuffer.get(); }
    [[nodiscard]] Buffer* getLightBuffer() const noexcept { return m_lightBuffer.get(); }
    [[nodiscard]] Buffer* getLightTreeBuffer() const noexcept { return m_lightTreeBuffer.get(); }
    [[nodiscard]] Buffer* getEnvImportanceBuffer() const noexcept { return m_envImportanceBuffer.get(); }
    [[nodiscard]] const EnvImportanceTable& getEnvImportanceTable() const noexcept { return m_envImportanceTable; }
    [[nodiscard]] bool isEnvNeeEnabled() const noexcept {
        return m_envImportanceTable.header.width > 0u && m_envImportanceTable.header.envSelectProb > 0.0f;
    }
    [[nodiscard]] float getEffectiveEnvIntensity() const noexcept { return m_activeEnvIntensity; }
    [[nodiscard]] bool hasDynamicLightUpdate() const noexcept { return m_dynamicLightsDirty; }
    [[nodiscard]] const std::vector<LightGPU>& getCpuDynamicLights() const noexcept { return m_cpuDynamicLights; }
    [[nodiscard]] const std::vector<LightTreeNodeGPU>& getCpuDynamicLightTree() const noexcept { return m_cpuDynamicLightTree; }

    // Accessors for Textures
    [[nodiscard]] Texture* getEnvironmentMap() const noexcept { return m_environmentMap.get(); }
    [[nodiscard]] Texture* getDummyWhite() const noexcept { return m_dummyWhite.get(); }
    [[nodiscard]] Texture* getDummyNormal() const noexcept { return m_dummyNormal.get(); }
    [[nodiscard]] Texture* getBlueNoiseTexture() const noexcept { return m_blueNoiseTexture.get(); }
    [[nodiscard]] const std::vector<std::unique_ptr<Texture>>& getSceneTextures() const noexcept { return m_sceneTextures; }

    // Reclaims host-side triangles and uncompressed texture pixels after upload
    void reclaimHostMemory() noexcept {
        m_sceneData.triangles.clear();
        m_sceneData.triangles.shrink_to_fit();
        for (auto& tex : m_sceneData.textures) {
            tex.pixels.clear();
            tex.pixels.shrink_to_fit();
            tex.hdrPixels.clear();
            tex.hdrPixels.shrink_to_fit();
        }
    }
    void reclaimHostTriangles() noexcept { reclaimHostMemory(); }

    // Reloads and prepares SceneData on demand (e.g. lazy secondary GPU init after host memory reclamation)
    SceneData reloadPreparedSceneData(const std::string& filepath, const Config& config,
                                      SceneGeometryPipeline* geomPipeline) const;

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    TransferManager* m_transferManager = nullptr;
    SamplerCache* m_samplerCache = nullptr;

    std::filesystem::path m_scenesDir;
    std::vector<SceneEntry> m_availableScenes;
    int m_currentSceneIndex = -1;

    // Asynchronous loading state
    std::future<PreparedScenePayload> m_sceneLoadingFuture;
    std::atomic<bool> m_isSceneLoading{false};
    std::string m_loadingScenePath;
    std::string m_loadingSceneName;
    std::chrono::steady_clock::time_point m_sceneLoadingStartTime;

    // Scene metadata
    SceneData m_sceneData;
    uint32_t m_numTriangles = 0;
    uint64_t m_numInstancedTriangles = 0;
    uint32_t m_numInstances = 1;
    uint32_t m_numOpaqueTriangles = 0;
    uint32_t m_numMaterials = 0;
    uint32_t m_numLights = 0;
    bool m_sceneHasNonOpaque = false;
    bool m_sceneHasAlphaMask = false;
    bool m_sceneHasAlphaShadow = false;
    float m_cachedDivergentAreaRatio = -1.0f;

    // Scene GPU Buffers
    std::unique_ptr<Buffer> m_positionBuffer;
    std::unique_ptr<Buffer> m_triangleBuffer;
    std::unique_ptr<Buffer> m_materialBuffer;
    std::unique_ptr<Buffer> m_materialArchetypeBuffer;
    std::unique_ptr<Buffer> m_shadeMaterialBuffer;
    std::unique_ptr<Buffer> m_lightBuffer;
    std::unique_ptr<Buffer> m_lightTreeBuffer;
    std::unique_ptr<Buffer> m_envImportanceBuffer;
    EnvImportanceTable m_envImportanceTable{};
    bool m_envIsExplicitOrDome = false;
    std::string m_cachedEnvKey;
    float m_baseEnvIntensity = 1.0f;
    float m_activeEnvIntensity = 1.0f;
    struct StagedBufferUpload {
        Buffer* dst = nullptr;
        const void* data = nullptr;
        VkDeviceSize size = 0;
    };
    void uploadBuffersStaged(const std::vector<StagedBufferUpload>& uploads);
    void uploadEnvImportanceBuffer(const Config* config = nullptr);
    std::array<std::unique_ptr<Buffer>, 2> m_lightStaging;
    std::array<std::unique_ptr<Buffer>, 2> m_lightTreeStaging;
    std::vector<LightGPU> m_cpuDynamicLights;
    std::vector<LightTreeNodeGPU> m_cpuDynamicLightTree;
    bool m_dynamicLightsDirty = false;

    // Scene Textures
    std::vector<std::unique_ptr<Texture>> m_sceneTextures;
    std::unique_ptr<Texture> m_environmentMap;
    std::unique_ptr<Texture> m_dummyWhite;
    std::unique_ptr<Texture> m_dummyNormal;
    std::unique_ptr<Texture> m_blueNoiseTexture;
};

} // namespace pathways
