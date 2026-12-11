#pragma once

#include "core/Config.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/SceneRegistry.hpp"
#include "scene/GltfLoader.hpp"
#include "scene/UsdLoader.hpp"
#include "scene/EnvMapImportance.hpp"
#include "scene/Camera.hpp"
#include "scene/LightMapping.hpp"
#include "vulkan/Texture.hpp"

#include <memory>
#include <array>
#include <vector>
#include <string>
#include <future>
#include <atomic>
#include <filesystem>

namespace pathways {

class SceneGeometryPipeline;
class Buffer;

struct SceneEnvDefaults {
    std::string hdriPath;
    bool groundProjection = false;
    bool stripBackdrop = false;
};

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

struct ResolvedSceneSpec {
    SceneSourceKind kind = SceneSourceKind::StaticAsset;
    std::string resolvedPath;
    std::string displayName;
};

class SceneManager {
public:
    SceneManager() = default;
    ~SceneManager();

    SceneManager(const SceneManager&) = delete;
    SceneManager& operator=(const SceneManager&) = delete;

    // Discovery & Path Resolution
    static std::filesystem::path discoverScenesDirectory();
    void discoverScenes(const std::filesystem::path& scenesDir = "");
    static bool isProceduralCornellBoxPath(const std::string& path);
    static bool isOpenWorldPath(const std::string& path);
    static bool isStreamingWorldPath(const std::string& path);
    ResolvedSceneSpec resolveSceneSpec(const std::string& inputPath) const;
    std::string resolveScenePath(const std::string& inputPath) const;
    SceneEnvDefaults resolveSceneEnvDefaults(const std::string& scenePath) const;
    std::string detectSceneHdri(const std::string& scenePath) const;
    std::string getActiveSceneName(const std::string& fallbackPath = "") const;

    // Available scenes queries
    [[nodiscard]] const std::vector<SceneEntry>& getAvailableScenes() const noexcept { return m_availableScenes; }
    [[nodiscard]] int getCurrentSceneIndex() const noexcept { return m_currentSceneIndex; }
    void setCurrentSceneIndex(int idx) noexcept { m_currentSceneIndex = idx; }
    [[nodiscard]] const std::string& getCurrentScenePath() const noexcept { return m_currentScenePath; }
    [[nodiscard]] const std::filesystem::path& getScenesDir() const noexcept { return m_scenesDir; }

    // Scene loading (synchronous)
    static SceneData loadRawSceneData(const std::string& filepath, const UsdLoadOptions& usdOptions);

    // Asynchronous scene loading
    void requestSceneChange(const std::string& filepath, const Config& config, const std::string& cachedEnvKey = "");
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

    // Ingest & Prepare Scene
    bool ingestSceneData(SceneData newScene, const std::string& filepath, const Config& config,
                         SceneGeometryPipeline* geomPipeline,
                         PreparedScenePayload* prebuilt = nullptr);

    void prepareCpuUploadData(PreparedScenePayload& outPayload);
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
    void clearSceneData() noexcept;

    // Reloads and prepares SceneData on demand (e.g. lazy secondary GPU init after host memory reclamation)
    SceneData reloadPreparedSceneData(const std::string& filepath, const Config& config,
                                      SceneGeometryPipeline* geomPipeline) const;

private:
    std::filesystem::path m_scenesDir;
    std::vector<SceneEntry> m_availableScenes;
    int m_currentSceneIndex = -1;
    std::string m_currentScenePath;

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
};

} // namespace pathways
