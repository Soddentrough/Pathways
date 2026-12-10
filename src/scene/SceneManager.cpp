#include "scene/SceneManager.hpp"
#include "core/Logger.hpp"
#include "scene/SceneGeometryPipeline.hpp"
#include "scene/LightMapping.hpp"
#include "scene/EmissiveGeometryLights.hpp"
#include "scene/LightTree.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"

#include <algorithm>
#include <system_error>
#include <thread>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
#endif

namespace pathways {

SceneManager::SceneManager(VkDevice device, VmaAllocator allocator, VkQueue queue, VkCommandPool commandPool,
                           TransferManager* transferManager, SamplerCache* samplerCache)
    : m_device(device),
      m_allocator(allocator),
      m_queue(queue),
      m_commandPool(commandPool),
      m_transferManager(transferManager),
      m_samplerCache(samplerCache) {
}

SceneManager::~SceneManager() = default;

std::filesystem::path SceneManager::discoverScenesDirectory() {
    std::filesystem::path scenesDir = "scenes";
    if (!std::filesystem::exists(scenesDir) || !std::filesystem::is_directory(scenesDir)) {
        std::filesystem::path exeDir;
#ifdef _WIN32
        char exePathBuf[MAX_PATH] = {0};
        if (GetModuleFileNameA(NULL, exePathBuf, MAX_PATH)) {
            exeDir = std::filesystem::path(exePathBuf).parent_path();
        }
#elif defined(__linux__) || defined(__unix__)
        std::error_code ec;
        auto p = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec && !p.empty()) {
            exeDir = p.parent_path();
        } else {
            p = std::filesystem::canonical("/proc/self/exe", ec);
            if (!ec) exeDir = p.parent_path();
        }
#endif
        if (!exeDir.empty()) {
            auto adjacentScenes = exeDir / "scenes";
            auto parentScenes = exeDir / ".." / "scenes";
            auto relShare = exeDir / ".." / "share" / "pathways" / "scenes";
            auto devScenes = exeDir / ".." / ".." / "scenes";
            if (std::filesystem::exists(adjacentScenes) && std::filesystem::is_directory(adjacentScenes)) {
                scenesDir = adjacentScenes;
            } else if (std::filesystem::exists(parentScenes) && std::filesystem::is_directory(parentScenes)) {
                scenesDir = parentScenes;
            } else if (std::filesystem::exists(relShare) && std::filesystem::is_directory(relShare)) {
                scenesDir = relShare;
            } else if (std::filesystem::exists(devScenes) && std::filesystem::is_directory(devScenes)) {
                scenesDir = devScenes;
            }
        }
        if ((!std::filesystem::exists(scenesDir) || !std::filesystem::is_directory(scenesDir)) &&
            std::filesystem::exists("/usr/share/pathways/scenes")) {
            scenesDir = "/usr/share/pathways/scenes";
        }
    }
    return scenesDir;
}

void SceneManager::discoverScenes(const std::filesystem::path& scenesDir) {
    if (scenesDir.empty()) {
        m_scenesDir = discoverScenesDirectory();
    } else {
        m_scenesDir = scenesDir;
    }

    if (std::filesystem::exists(m_scenesDir) && std::filesystem::is_directory(m_scenesDir)) {
        m_availableScenes = SceneRegistry::scan(m_scenesDir.string());
    } else {
        m_availableScenes = SceneRegistry::scan("");
    }
    m_currentSceneIndex = 0;
}

bool SceneManager::isProceduralCornellBoxPath(const std::string& path) {
    return path.empty() || path == "__procedural_cornell_box__" ||
           path == "cornell-box" || path == "cornell_box" ||
           path == "procedural:cornell-box" || path == "procedural:cornell_box" ||
           path == "Cornell Box" || path == "Procedural Cornell Box";
}

std::string SceneManager::resolveScenePath(const std::string& inputPath) const {
    if (inputPath.empty()) {
        return "";
    }
    if (isProceduralCornellBoxPath(inputPath) ||
        inputPath == "many-lights" || inputPath == "many_lights" || inputPath == "procedural:many-lights" ||
        inputPath == "cyber-city" || inputPath == "cyber_city" || inputPath == "procedural:cyber-city" ||
        inputPath == "procedural:cyber_city" || inputPath == "Procedural Cyber City" ||
        inputPath == "infinity-mirror" || inputPath == "procedural:infinity-mirror" ||
        inputPath == "infinity_mirror" || inputPath == "procedural:infinity_mirror" ||
        inputPath == "Infinity Mirror" || inputPath == "Procedural Infinity Mirror" ||
        inputPath == "mineshaft" || inputPath == "procedural:mineshaft" ||
        inputPath == "Mineshaft" || inputPath == "Mineshaft Coaster" ||
        inputPath.rfind("mineshaft-", 0) == 0 || inputPath.rfind("procedural:mineshaft-", 0) == 0) {
        return inputPath;
    }

    std::string resolvedScene = inputPath;
    if (!std::filesystem::exists(resolvedScene)) {
        auto candidate = m_scenesDir / resolvedScene;
        if (std::filesystem::exists(candidate)) {
            resolvedScene = candidate.string();
        } else if (resolvedScene.rfind("scenes/", 0) == 0) {
            auto subCandidate = m_scenesDir / resolvedScene.substr(7);
            if (std::filesystem::exists(subCandidate)) {
                resolvedScene = subCandidate.string();
            }
        } else {
            std::string stem = std::filesystem::path(resolvedScene).stem().string();
            auto nested = m_scenesDir / stem / resolvedScene;
            if (std::filesystem::exists(nested)) {
                resolvedScene = nested.string();
            }
        }
    }

    // Map legacy ClassicCar aliases to BuickRiviera
    if (!std::filesystem::exists(resolvedScene) || (std::filesystem::is_regular_file(resolvedScene) && std::filesystem::file_size(resolvedScene) < 100)) {
        if (resolvedScene.find("ClassicCar") != std::string::npos || resolvedScene.find("classic_car") != std::string::npos) {
            auto buickCandidate = m_scenesDir / "BuickRiviera" / "BuickRiviera.usdc";
            if (std::filesystem::exists(buickCandidate)) {
                resolvedScene = buickCandidate.string();
            }
        }
    }

    // If resolvedScene is a directory, find primary file
    if (std::filesystem::exists(resolvedScene) && std::filesystem::is_directory(resolvedScene)) {
        std::filesystem::path dirPath(resolvedScene);
        std::string dirName = dirPath.filename().string();
        std::string underscoreDir = dirName;
        std::replace(underscoreDir.begin(), underscoreDir.end(), '-', '_');

        std::vector<std::filesystem::path> candidates = {
            dirPath / (dirName + ".usd"),
            dirPath / (underscoreDir + ".usd"),
            dirPath / (dirName + "_extended.glb"),
            dirPath / (underscoreDir + "_extended.glb"),
            dirPath / (dirName + ".glb"),
            dirPath / (underscoreDir + ".glb"),
            dirPath / (dirName + ".usda"),
            dirPath / (dirName + ".usdc")
        };
        for (const auto& c : candidates) {
            if (std::filesystem::exists(c)) {
                resolvedScene = c.string();
                break;
            }
        }
    }

    return resolvedScene;
}

std::string SceneManager::detectSceneHdri(const std::string& scenePath) const {
    if (scenePath.empty()) return "";
    std::filesystem::path sp(scenePath);
    std::filesystem::path sceneDir = sp.has_parent_path() ? sp.parent_path() : std::filesystem::current_path();
    std::vector<std::filesystem::path> hdriCandidates = {
        sceneDir / "textures and hdri" / "golden_gate_hills_2k.exr",
        sceneDir / "textures" / "studio_small_08_4k.exr",
        sceneDir / "textures" / "studio_small_08_4k.hdr",
        sceneDir / ".." / "textures" / "studio_small_08_4k.exr",
        sceneDir / "textures and hdri" / "golden_gate_hills_2k.hdr",
    };
    for (const auto& cand : hdriCandidates) {
        std::error_code ec;
        if (std::filesystem::exists(cand, ec)) {
            Logger::info("SceneManager: Auto-detected scene HDRI environment map: '{}'", cand.string());
            return cand.string();
        }
    }
    return "";
}

std::string SceneManager::getActiveSceneName(const std::string& fallbackPath) const {
    if (m_currentSceneIndex >= 0 && m_currentSceneIndex < static_cast<int>(m_availableScenes.size())) {
        if (!m_availableScenes[m_currentSceneIndex].label.empty()) {
            return m_availableScenes[m_currentSceneIndex].label;
        }
    }
    if (isProceduralCornellBoxPath(fallbackPath)) {
        return "Cornell Box";
    }
    if (fallbackPath == "many-lights" || fallbackPath == "many_lights" || fallbackPath == "procedural:many-lights") {
        return "Many-Lights (64 Lights)";
    }
    if (fallbackPath == "cyber-city" || fallbackPath == "cyber_city" || fallbackPath == "procedural:cyber-city" || fallbackPath == "procedural:cyber_city" || fallbackPath == "Procedural Cyber City") {
        return "Cyber City";
    }
    if (fallbackPath == "infinity-mirror" || fallbackPath == "infinity_mirror" || fallbackPath == "procedural:infinity-mirror" || fallbackPath == "procedural:infinity_mirror" || fallbackPath == "Infinity Mirror" || fallbackPath == "Procedural Infinity Mirror") {
        return "Infinity Mirror";
    }
    if (fallbackPath == "mineshaft" || fallbackPath == "procedural:mineshaft" || fallbackPath == "Mineshaft" || fallbackPath == "Mineshaft Coaster") {
        return "Mineshaft Coaster";
    }
    if (fallbackPath.rfind("mineshaft-", 0) == 0 || fallbackPath.rfind("procedural:mineshaft-", 0) == 0) {
        return "Mineshaft Model Showcase";
    }
    std::filesystem::path p(fallbackPath);
    return SceneRegistry::formatSceneName(p.stem().string());
}

SceneData SceneManager::loadRawSceneData(const std::string& filepath, const UsdLoadOptions& usdOptions) {
    if (isProceduralCornellBoxPath(filepath)) {
        Logger::info("Loading Cornell Box...");
        return ProceduralScene::createCornellBox();
    } else if (filepath == "procedural:many-lights" || filepath == "many-lights" || filepath == "many_lights") {
        Logger::info("Loading Procedural Many-Lights Cornell Box (64 Lights)...");
        return ProceduralScene::createManyLightsScene();
    } else if (filepath == "procedural:cyber-city" || filepath == "procedural:cyber_city" || filepath == "cyber-city" || filepath == "cyber_city" || filepath == "Procedural Cyber City") {
        Logger::info("Loading Procedural Cyber City Megastructure...");
        return ProceduralScene::createCyberCityScene();
    } else if (filepath == "procedural:infinity-mirror" || filepath == "procedural:infinity_mirror" || filepath == "infinity-mirror" || filepath == "infinity_mirror" || filepath == "Procedural Infinity Mirror" || filepath == "Infinity Mirror") {
        Logger::info("Loading Infinity Mirror Corridor...");
        return ProceduralScene::createInfinityMirrorScene();
    } else if (filepath == "procedural:mineshaft" || filepath == "mineshaft" || filepath == "Mineshaft" || filepath == "Mineshaft Coaster") {
        Logger::info("Loading Procedural Mineshaft Coaster...");
        return ProceduralScene::createMineshaftScene();
    } else if (filepath.rfind("mineshaft-", 0) == 0) {
        std::string modelName = filepath.substr(10);
        Logger::info("Loading Mineshaft Model Showcase: '{}'...", modelName);
        return ProceduralScene::createMineshaftModelShowcase(modelName);
    } else if (filepath.rfind("procedural:mineshaft-", 0) == 0) {
        std::string modelName = filepath.substr(21);
        Logger::info("Loading Mineshaft Model Showcase: '{}'...", modelName);
        return ProceduralScene::createMineshaftModelShowcase(modelName);
    } else {
        Logger::info("Loading user specified scene: {}", filepath);
        if (UsdLoader::isUsdFile(filepath)) {
            return UsdLoader::loadSceneData(filepath, usdOptions);
        } else {
            return GltfLoader::loadSceneData(filepath, usdOptions.suppressFallbackSun, usdOptions.stripStudioBackdrop);
        }
    }
}

namespace {

LightMappingStats packTriangleGpuData(SceneData& scene,
                                      std::vector<glm::vec4>& outPositions,
                                      std::vector<TriangleShadeGPU>& outShadeTriangles) {
    const size_t numTris = scene.triangles.size();
    outPositions.resize(numTris * 3);
    outShadeTriangles.resize(numTris);

    std::vector<uint32_t> triLightMap;
    LightMappingStats lmStats = buildEmissiveLightMapping(scene, triLightMap);

    auto packRange = [&](size_t begin, size_t end) {
        for (size_t t = begin; t < end; ++t) {
            auto& tri = scene.triangles[t];
            tri.padding[0] = triLightMap[t]; // light index + 1, 0 = none, 0xFFFFFFFF = NEE-only
            outPositions[t * 3 + 0] = glm::vec4(glm::vec3(tri.v0.position), 1.0f);
            outPositions[t * 3 + 1] = glm::vec4(glm::vec3(tri.v1.position), 1.0f);
            outPositions[t * 3 + 2] = glm::vec4(glm::vec3(tri.v2.position), 1.0f);
            outShadeTriangles[t] = createTriangleShadeGPU(tri);
        }
    };
    const uint32_t maxWorkers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    if (numTris < 32768u || maxWorkers <= 1u) {
        packRange(0, numTris);
    } else {
        const uint32_t threadCount = std::min<uint32_t>(maxWorkers, static_cast<uint32_t>((numTris + 16383u) / 16384u));
        std::vector<std::thread> workers;
        workers.reserve(threadCount);
        const size_t chunk = (numTris + threadCount - 1u) / threadCount;
        for (uint32_t w = 0; w < threadCount; ++w) {
            const size_t begin = static_cast<size_t>(w) * chunk;
            if (begin >= numTris) break;
            const size_t end = std::min(numTris, begin + chunk);
            workers.emplace_back(packRange, begin, end);
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }
    return lmStats;
}

void prepareMaterialAndLightTables(SceneData& scene,
                                   std::vector<uint32_t>& outArchetypes,
                                   std::vector<ShadeMaterialGPU>& outShadeMaterials) {
    outArchetypes.resize(scene.materials.size());
    outShadeMaterials.resize(scene.materials.size());
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        outArchetypes[i] = computeMaterialArchetype(scene.materials[i]);
        outShadeMaterials[i] = createShadeMaterial(scene.materials[i]);
    }
    if (!scene.lights.empty()) {
        buildLightAliasTable(scene.lights);
        buildLightTree(scene.lights, scene.lightTreeNodes);
        if (!computeLightTreePaths(scene.lightTreeNodes, scene.lights)) {
            Logger::warn("Light tree deeper than 32 levels: tree pdf evaluation unavailable for some lights");
        }
    }
}

} // namespace

void SceneManager::requestSceneChange(const std::string& filepath, const Config& config) {
    if (m_isSceneLoading.load()) {
        Logger::warn("Scene loading already in progress; ignoring request for '{}'", filepath);
        return;
    }
    m_loadingScenePath = filepath;

    std::string prettyName;
    for (const auto& sc : m_availableScenes) {
        if (sc.filepath == filepath) {
            prettyName = sc.label;
            break;
        }
    }
    if (prettyName.empty()) {
        std::string stem = std::filesystem::path(filepath).stem().string();
        if (isProceduralCornellBoxPath(filepath) || stem.empty()) {
            prettyName = "Procedural Cornell Box";
        } else if (filepath == "procedural:many-lights" || filepath == "many-lights" || filepath == "many_lights") {
            prettyName = "Procedural Many-Lights";
        } else if (filepath == "procedural:cyber-city" || filepath == "procedural:cyber_city" || filepath == "cyber-city" || filepath == "cyber_city" || filepath == "Procedural Cyber City") {
            prettyName = "Cyber City";
        } else if (filepath == "procedural:infinity-mirror" || filepath == "procedural:infinity_mirror" || filepath == "infinity-mirror" || filepath == "infinity_mirror" || filepath == "Procedural Infinity Mirror" || filepath == "Infinity Mirror") {
            prettyName = "Infinity Mirror";
        } else if (filepath == "procedural:mineshaft" || filepath == "mineshaft" || filepath == "Mineshaft" || filepath == "Mineshaft Coaster") {
            prettyName = "Mineshaft Coaster";
        } else {
            prettyName = SceneRegistry::formatSceneName(stem);
        }
    }
    m_loadingSceneName = prettyName;
    m_sceneLoadingStartTime = std::chrono::steady_clock::now();
    m_isSceneLoading.store(true);
    Logger::info("Initiating asynchronous scene load for '{}' ({})...", filepath, m_loadingSceneName);

    UsdLoadOptions usdOptions{};
    usdOptions.instanceDensity = config.instance_density;
    usdOptions.cullDistance = config.cull_distance;
    usdOptions.cameraPosOverride = config.camera_pos;
    usdOptions.viewportAspect = (config.height > 0) ? (static_cast<float>(config.width) / static_cast<float>(config.height)) : (16.0f / 9.0f);
    std::string resolvedNext = resolveScenePath(filepath);
    std::string nextHdri = config.custom_hdri ? config.hdri_path : detectSceneHdri(resolvedNext);
    usdOptions.suppressFallbackSun = !nextHdri.empty();
    usdOptions.stripStudioBackdrop = config.hdri_strip_backdrop;

    const Config cfgCopy = config;
    const std::string cachedEnvKey = m_cachedEnvKey;
    m_sceneLoadingFuture = std::async(std::launch::async,
        [filepath, nextHdri, usdOptions, cfgCopy, cachedEnvKey]() -> PreparedScenePayload {
            PreparedScenePayload payload;
            payload.scene = SceneManager::loadRawSceneData(filepath, usdOptions);
            if (payload.scene.triangles.empty()) {
                return payload;
            }

            if (cfgCopy.enable_macro_blas) {
                SceneGeometryPipeline::clusterInstancesToMacroBlas(payload.scene, cfgCopy);
            }
            SceneGeometryPipeline::updateSceneTransparency(
                payload.scene.materials, payload.hasNonOpaque, payload.hasAlphaMask, payload.hasAlphaShadow);
            SceneGeometryPipeline::partitionSceneGeometry(payload.scene, payload.numOpaqueTriangles);

            if (cfgCopy.emissive_geometry_lights) {
                EmissiveGeometryLightStats egl = appendEmissiveGeometryLights(payload.scene);
                if (egl.skipReason) {
                    Logger::info("Emissive geometry lights: not applied ({})", egl.skipReason);
                } else {
                    Logger::info("Emissive geometry lights: {} prototype quads -> {} MIS area lights "
                                 "({} unpaired + {} non-constant-emission triangles left BSDF-only)",
                                 egl.protoQuads, egl.addedLights, egl.unpairedTriangles, egl.textured);
                }
            }

            payload.lightMappingStats = packTriangleGpuData(
                payload.scene, payload.positions, payload.shadeTriangles);
            prepareMaterialAndLightTables(
                payload.scene, payload.materialArchetypes, payload.shadeMaterials);

            const bool useDomeAttrs = (!cfgCopy.custom_hdri && payload.scene.hasDomeLight);
            const glm::vec3 envTint = useDomeAttrs ? payload.scene.domeLightColor : glm::vec3(1.0f);
            const bool solidColorDome = useDomeAttrs && payload.scene.domeLightHdriPath.empty();
            const std::string envKey = Texture::computeEnvironmentCacheKey(
                nextHdri, filepath, payload.scene.domeLightHdriPath, envTint, solidColorDome);
            if (envKey.empty() || envKey != cachedEnvKey) {
                payload.preparedEnv = Texture::prepareSceneEnvironmentCpu(
                    nextHdri, filepath, payload.scene.domeLightHdriPath, envTint, solidColorDome);
            }

            payload.cpuPrepared = true;
            return payload;
        });
}

bool SceneManager::pollAsyncLoadingPrepared(PreparedScenePayload& outPayload, std::string& outPath) {
    if (m_isSceneLoading.load()) {
        if (m_sceneLoadingFuture.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
            outPayload = m_sceneLoadingFuture.get();
            outPath = m_loadingScenePath;
            m_isSceneLoading.store(false);
            m_loadingScenePath.clear();
            m_loadingSceneName.clear();
            return true;
        }
    }
    return false;
}

bool SceneManager::pollAsyncLoading(SceneData& outScene, std::string& outPath) {
    PreparedScenePayload payload;
    if (pollAsyncLoadingPrepared(payload, outPath)) {
        outScene = std::move(payload.scene);
        return true;
    }
    return false;
}

bool SceneManager::ingestSceneData(SceneData newScene, const std::string& filepath, const Config& config,
                                   SceneGeometryPipeline* geomPipeline,
                                   PreparedScenePayload* prebuilt) {
    if (newScene.triangles.empty()) {
        Logger::warn("Loaded scene contains no renderable geometry! Falling back to procedural Cornell Box.");
        newScene = ProceduralScene::createCornellBox();
    }

    m_sceneData = std::move(newScene);
    m_cachedDivergentAreaRatio = -1.0f;
    const bool usePrebuilt = (prebuilt != nullptr && prebuilt->cpuPrepared);

    if (!usePrebuilt && config.enable_macro_blas && geomPipeline) {
        geomPipeline->clusterInstancesToMacroBlas(m_sceneData, config);
    }

    m_numTriangles = static_cast<uint32_t>(m_sceneData.triangles.size());
    m_numMaterials = static_cast<uint32_t>(m_sceneData.materials.size());
    m_numLights = static_cast<uint32_t>(m_sceneData.lights.size());

    uint64_t totalInstTris = 0;
    if (!m_sceneData.instances.empty() && !m_sceneData.blasRanges.empty()) {
        for (const auto& inst : m_sceneData.instances) {
            if (inst.blasIndex < m_sceneData.blasRanges.size()) {
                totalInstTris += m_sceneData.blasRanges[inst.blasIndex].triangleCount;
            }
        }
        m_numInstances = static_cast<uint32_t>(m_sceneData.instances.size());
    } else {
        totalInstTris = m_numTriangles;
        m_numInstances = 1;
    }
    m_numInstancedTriangles = totalInstTris;

    if (usePrebuilt) {
        m_sceneHasNonOpaque = prebuilt->hasNonOpaque;
        m_sceneHasAlphaMask = prebuilt->hasAlphaMask;
        m_sceneHasAlphaShadow = prebuilt->hasAlphaShadow;
        m_numOpaqueTriangles = prebuilt->numOpaqueTriangles;
    } else {
        if (geomPipeline) {
            geomPipeline->updateSceneTransparency(m_sceneData.materials, m_sceneHasNonOpaque, m_sceneHasAlphaMask, m_sceneHasAlphaShadow);
            geomPipeline->partitionSceneGeometry(m_sceneData, m_numOpaqueTriangles);
        }
        if (config.emissive_geometry_lights) {
            EmissiveGeometryLightStats egl = appendEmissiveGeometryLights(m_sceneData);
            if (egl.skipReason) {
                Logger::info("Emissive geometry lights: not applied ({})", egl.skipReason);
            } else {
                Logger::info("Emissive geometry lights: {} prototype quads -> {} MIS area lights "
                             "({} unpaired + {} non-constant-emission triangles left BSDF-only)",
                             egl.protoQuads, egl.addedLights, egl.unpairedTriangles, egl.textured);
            }
            m_numLights = static_cast<uint32_t>(m_sceneData.lights.size());
        }
    }

    if (m_numInstancedTriangles > m_numTriangles) {
        Logger::info("Active Scene: {} Base Triangles ({} Instanced across {} Instances), {} Materials, {} Lights (Non-Opaque: {})",
                     m_numTriangles, m_numInstancedTriangles, m_numInstances, m_numMaterials, m_numLights, m_sceneHasNonOpaque ? "YES" : "NO");
    } else {
        Logger::info("Active Scene: {} Triangles, {} Materials, {} Lights (Non-Opaque: {})",
                     m_numTriangles, m_numMaterials, m_numLights, m_sceneHasNonOpaque ? "YES" : "NO");
    }

    m_currentSceneIndex = -1;
    for (size_t i = 0; i < m_availableScenes.size(); ++i) {
        std::error_code ec;
        const auto& scenePath = m_availableScenes[i].filepath;
        if (scenePath == filepath ||
            (isProceduralCornellBoxPath(scenePath) && isProceduralCornellBoxPath(filepath)) ||
            (scenePath == "many-lights" &&
             (filepath == "many-lights" || filepath == "many_lights" || filepath == "procedural:many-lights")) ||
            (scenePath == "cyber-city" &&
             (filepath == "cyber-city" || filepath == "cyber_city" || filepath == "procedural:cyber-city" || filepath == "procedural:cyber_city" || filepath == "Procedural Cyber City")) ||
            (scenePath == "infinity-mirror" &&
             (filepath == "infinity-mirror" || filepath == "infinity_mirror" || filepath == "procedural:infinity-mirror" || filepath == "procedural:infinity_mirror" || filepath == "Infinity Mirror" || filepath == "Procedural Infinity Mirror")) ||
            (scenePath == "mineshaft" &&
             (filepath == "mineshaft" || filepath == "mine-shaft" || filepath == "mine_shaft" || filepath == "procedural:mineshaft" || filepath == "procedural:mine-shaft" || filepath == "procedural:mine_shaft" || filepath == "Mineshaft" || filepath == "Mineshaft Coaster" || filepath == "Procedural Mineshaft")) ||
            (!scenePath.empty() && !filepath.empty() &&
             std::filesystem::exists(scenePath) &&
             std::filesystem::exists(filepath) &&
             std::filesystem::equivalent(scenePath, filepath, ec))) {
            m_currentSceneIndex = static_cast<int>(i);
            break;
        }
    }
    return true;
}

void SceneManager::uploadGpuBuffers(SceneGeometryPipeline* geomPipeline,
                                    PreparedScenePayload* prebuilt) {
    const bool usePrebuilt = (prebuilt != nullptr && prebuilt->cpuPrepared);
    std::vector<glm::vec4> localPositions;
    std::vector<TriangleShadeGPU> localShadeTriangles;
    std::vector<uint32_t> localMatArchetypes;
    std::vector<ShadeMaterialGPU> localShadeMaterials;

    LightMappingStats lmStats{};
    if (usePrebuilt) {
        lmStats = prebuilt->lightMappingStats;
    } else {
        lmStats = packTriangleGpuData(m_sceneData, localPositions, localShadeTriangles);
        prepareMaterialAndLightTables(m_sceneData, localMatArchetypes, localShadeMaterials);
    }
    Logger::info("Light/MIS mapping: {} emissive triangles ({} matched to MIS lights, {} NEE-only), "
                 "{} MIS area lights, {} NEE-only area lights",
                 lmStats.emissiveTriangles, lmStats.matchedTriangles, lmStats.neeOnlyTriangles,
                 lmStats.misLights, lmStats.neeOnlyAreaLights);

    const auto& positions = usePrebuilt ? prebuilt->positions : localPositions;
    const auto& shadeTriangles = usePrebuilt ? prebuilt->shadeTriangles : localShadeTriangles;
    const auto& matArchetypes = usePrebuilt ? prebuilt->materialArchetypes : localMatArchetypes;
    const auto& shadeMaterials = usePrebuilt ? prebuilt->shadeMaterials : localShadeMaterials;

    VkDeviceSize posSize = std::max(sizeof(glm::vec4) * positions.size(), sizeof(glm::vec4) * 3);
    m_positionBuffer = std::make_unique<Buffer>(
        m_allocator, posSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );
    const glm::vec4 dummyVerts[3] = {
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)
    };
    if (!m_transferManager && geomPipeline) {
        if (!positions.empty()) {
            geomPipeline->uploadToDeviceBuffer(*m_positionBuffer, positions.data(), sizeof(glm::vec4) * positions.size());
        } else {
            geomPipeline->uploadToDeviceBuffer(*m_positionBuffer, dummyVerts, sizeof(dummyVerts));
        }
    }

    VkDeviceSize triSize = std::max(sizeof(TriangleShadeGPU) * shadeTriangles.size(), sizeof(TriangleShadeGPU));
    m_triangleBuffer = std::make_unique<Buffer>(
        m_allocator, triSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );
    if (!m_transferManager && !shadeTriangles.empty() && geomPipeline) {
        geomPipeline->uploadToDeviceBuffer(*m_triangleBuffer, shadeTriangles.data(), sizeof(TriangleShadeGPU) * shadeTriangles.size());
    }

    VkDeviceSize matSize = std::max(sizeof(MaterialGPU) * m_sceneData.materials.size(), sizeof(MaterialGPU));
    m_materialBuffer = std::make_unique<Buffer>(
        m_allocator, matSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    VkDeviceSize archSize = std::max(sizeof(uint32_t) * matArchetypes.size(), sizeof(uint32_t));
    m_materialArchetypeBuffer = std::make_unique<Buffer>(
        m_allocator, archSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    VkDeviceSize shadeMatSize = std::max(sizeof(ShadeMaterialGPU) * shadeMaterials.size(), sizeof(ShadeMaterialGPU));
    m_shadeMaterialBuffer = std::make_unique<Buffer>(
        m_allocator, shadeMatSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    VkDeviceSize lightSize = std::max(sizeof(LightGPU) * m_sceneData.lights.size(), sizeof(LightGPU));
    m_lightBuffer = std::make_unique<Buffer>(
        m_allocator, lightSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    VkDeviceSize lightTreeSize = std::max(sizeof(LightTreeNodeGPU) * m_sceneData.lightTreeNodes.size(),
                                          sizeof(LightTreeNodeGPU) * std::max<size_t>(1, 2 * m_sceneData.lights.size()));
    m_lightTreeBuffer = std::make_unique<Buffer>(
        m_allocator, lightTreeSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0
    );

    std::vector<StagedBufferUpload> stagedUploads;
    if (m_transferManager) {
        if (!positions.empty()) {
            stagedUploads.push_back({ m_positionBuffer.get(), positions.data(), sizeof(glm::vec4) * positions.size() });
        } else {
            stagedUploads.push_back({ m_positionBuffer.get(), dummyVerts, sizeof(dummyVerts) });
        }
        if (!shadeTriangles.empty()) {
            stagedUploads.push_back({ m_triangleBuffer.get(), shadeTriangles.data(), sizeof(TriangleShadeGPU) * shadeTriangles.size() });
        }
    }
    if (!m_sceneData.materials.empty()) {
        stagedUploads.push_back({ m_materialBuffer.get(), m_sceneData.materials.data(), sizeof(MaterialGPU) * m_sceneData.materials.size() });
    }
    if (!matArchetypes.empty()) {
        stagedUploads.push_back({ m_materialArchetypeBuffer.get(), matArchetypes.data(), sizeof(uint32_t) * matArchetypes.size() });
    }
    if (!shadeMaterials.empty()) {
        stagedUploads.push_back({ m_shadeMaterialBuffer.get(), shadeMaterials.data(), sizeof(ShadeMaterialGPU) * shadeMaterials.size() });
    }
    if (!m_sceneData.lights.empty()) {
        stagedUploads.push_back({ m_lightBuffer.get(), m_sceneData.lights.data(), sizeof(LightGPU) * m_sceneData.lights.size() });
    }
    if (!m_sceneData.lightTreeNodes.empty()) {
        stagedUploads.push_back({ m_lightTreeBuffer.get(), m_sceneData.lightTreeNodes.data(), sizeof(LightTreeNodeGPU) * m_sceneData.lightTreeNodes.size() });
    }
    uploadBuffersStaged(stagedUploads);

    m_lightStaging = {};
    m_lightTreeStaging = {};
    m_cpuDynamicLights.clear();
    m_cpuDynamicLightTree.clear();
    m_dynamicLightsDirty = false;
}

void SceneManager::uploadBuffersStaged(const std::vector<StagedBufferUpload>& uploads) {
    if (m_transferManager) {
        const VkDeviceSize maxBatchBytes = std::max<VkDeviceSize>(
            m_transferManager->getRingSize() / 2, 16ull * 1024ull * 1024ull);
        VkDeviceSize batchBytes = 0;
        bool batchOpen = false;
        uint64_t prevTicket = 0;
        uint64_t lastTicket = 0;

        auto flushAndWaitPrev = [&]() {
            if (!batchOpen) return;
            const uint64_t curTicket = m_transferManager->submitBatch();
            lastTicket = curTicket;
            if (prevTicket != 0) {
                m_transferManager->wait(prevTicket);
            }
            prevTicket = curTicket;
            batchOpen = false;
            batchBytes = 0;
        };

        for (const auto& u : uploads) {
            if (!u.dst || !u.data || u.size == 0 || u.size > u.dst->getSize()) {
                continue;
            }
            const uint8_t* srcBytes = static_cast<const uint8_t*>(u.data);
            VkDeviceSize offset = 0;
            while (offset < u.size) {
                const VkDeviceSize remaining = u.size - offset;
                const VkDeviceSize chunkSize = std::min(remaining, maxBatchBytes);
                if (batchOpen && batchBytes > 0 && (batchBytes + chunkSize > maxBatchBytes)) {
                    flushAndWaitPrev();
                }
                if (!batchOpen) {
                    m_transferManager->beginBatch();
                    batchOpen = true;
                }
                m_transferManager->uploadBuffer(
                    *u.dst, srcBytes + offset, chunkSize, offset,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                    VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                );
                batchBytes += chunkSize;
                offset += chunkSize;
            }
        }
        flushAndWaitPrev();
        if (lastTicket != 0) {
            m_transferManager->wait(lastTicket);
        }
        return;
    }

    if (m_device == VK_NULL_HANDLE || m_allocator == VK_NULL_HANDLE ||
        m_queue == VK_NULL_HANDLE || m_commandPool == VK_NULL_HANDLE) {
        return;
    }

    struct ResolvedUpload {
        VkBuffer dstBuffer = VK_NULL_HANDLE;
        const void* data = nullptr;
        VkDeviceSize size = 0;
        VkDeviceSize srcOffset = 0;
    };
    std::vector<ResolvedUpload> resolved;
    resolved.reserve(uploads.size());

    VkDeviceSize totalStagingBytes = 0;
    for (const auto& u : uploads) {
        if (!u.dst || !u.data || u.size == 0 || u.size > u.dst->getSize()) {
            continue;
        }
        VkDeviceSize alignedOffset = (totalStagingBytes + 15u) & ~VkDeviceSize(15u);
        resolved.push_back({ u.dst->getBuffer(), u.data, u.size, alignedOffset });
        totalStagingBytes = alignedOffset + u.size;
    }
    if (resolved.empty() || totalStagingBytes == 0) {
        return;
    }

    Buffer staging(
        m_allocator, totalStagingBytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
    );
    uint8_t* mapped = static_cast<uint8_t*>(staging.map());
    for (const auto& r : resolved) {
        std::memcpy(mapped + r.srcOffset, r.data, static_cast<size_t>(r.size));
    }
    staging.flush(0, totalStagingBytes);
    staging.unmap();

    VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    allocInfo.commandPool = m_commandPool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(m_device, &allocInfo, &cmd);

    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    for (const auto& r : resolved) {
        VkBufferCopy copyRegion{ r.srcOffset, 0, r.size };
        vkCmdCopyBuffer(cmd, staging.getBuffer(), r.dstBuffer, 1, &copyRegion);
    }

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

void SceneManager::updateDynamicLights(SceneData& sceneData, bool immediateHostCopy) {
    if (sceneData.lights.empty() || !m_lightBuffer) return;
    buildLightAliasTable(sceneData.lights);
    buildLightTree(sceneData.lights, sceneData.lightTreeNodes);
    computeLightTreePaths(sceneData.lightTreeNodes, sceneData.lights);
    m_numLights = static_cast<uint32_t>(sceneData.lights.size());

    if (immediateHostCopy) {
        std::vector<StagedBufferUpload> uploads;
        VkDeviceSize lightBytes = sizeof(LightGPU) * sceneData.lights.size();
        if (lightBytes <= m_lightBuffer->getSize()) {
            uploads.push_back({ m_lightBuffer.get(), sceneData.lights.data(), lightBytes });
        }
        if (m_lightTreeBuffer && !sceneData.lightTreeNodes.empty()) {
            VkDeviceSize treeBytes = sizeof(LightTreeNodeGPU) * sceneData.lightTreeNodes.size();
            if (treeBytes <= m_lightTreeBuffer->getSize()) {
                uploads.push_back({ m_lightTreeBuffer.get(), sceneData.lightTreeNodes.data(), treeBytes });
            }
        }
        if (!uploads.empty()) {
            if (m_device != VK_NULL_HANDLE && m_queue != VK_NULL_HANDLE) {
                vkQueueWaitIdle(m_queue);
            }
            uploadBuffersStaged(uploads);
        }
        m_dynamicLightsDirty = false;
    } else {
        m_cpuDynamicLights = sceneData.lights;
        m_cpuDynamicLightTree = sceneData.lightTreeNodes;
        m_dynamicLightsDirty = true;
    }
}

void SceneManager::recordDynamicLightUpload(VkCommandBuffer cmd, uint32_t frameSlot) {
    if (!m_dynamicLightsDirty || !m_lightBuffer || m_cpuDynamicLights.empty()) return;
    uint32_t slot = frameSlot % 2u;

    VkDeviceSize lightBytes = std::min<VkDeviceSize>(
        sizeof(LightGPU) * m_cpuDynamicLights.size(), m_lightBuffer->getSize());
    if (lightBytes > 0) {
        if (!m_lightStaging[slot] || m_lightStaging[slot]->getSize() < lightBytes) {
            m_lightStaging[slot] = std::make_unique<Buffer>(
                m_allocator, std::max(lightBytes, m_lightBuffer->getSize()),
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
        }
        m_lightStaging[slot]->copyFrom(m_cpuDynamicLights.data(), lightBytes);
        VkBufferCopy copyRegion{ 0, 0, lightBytes };
        vkCmdCopyBuffer(cmd, m_lightStaging[slot]->getBuffer(), m_lightBuffer->getBuffer(), 1, &copyRegion);
    }

    if (m_lightTreeBuffer && !m_cpuDynamicLightTree.empty()) {
        VkDeviceSize treeBytes = std::min<VkDeviceSize>(
            sizeof(LightTreeNodeGPU) * m_cpuDynamicLightTree.size(), m_lightTreeBuffer->getSize());
        if (treeBytes > 0) {
            if (!m_lightTreeStaging[slot] || m_lightTreeStaging[slot]->getSize() < treeBytes) {
                m_lightTreeStaging[slot] = std::make_unique<Buffer>(
                    m_allocator, std::max(treeBytes, m_lightTreeBuffer->getSize()),
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
                );
            }
            m_lightTreeStaging[slot]->copyFrom(m_cpuDynamicLightTree.data(), treeBytes);
            VkBufferCopy copyRegion{ 0, 0, treeBytes };
            vkCmdCopyBuffer(cmd, m_lightTreeStaging[slot]->getBuffer(), m_lightTreeBuffer->getBuffer(), 1, &copyRegion);
        }
    }

    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);

    m_dynamicLightsDirty = false;
}

void SceneManager::uploadEnvImportanceBuffer(const Config* config) {
    const float explicitIrr = computeExplicitLightIrradianceEstimate(m_sceneData.lights, m_sceneData.sceneRadius);
    m_envImportanceTable.header.envSelectProb = computeEnvSelectProb(
        m_environmentMap != nullptr,
        m_envImportanceTable.header.envTotalFlux,
        m_activeEnvIntensity,
        m_numLights,
        explicitIrr,
        m_envIsExplicitOrDome,
        m_sceneData.hasFallbackSun
    );
    populateEnvDomeHeader(
        m_envImportanceTable.header,
        m_sceneData.focalBoundsMin,
        m_sceneData.focalBoundsMax,
        m_sceneData.focalRadius,
        config ? config->hdri_ground_projection : false,
        config ? config->hdri_rotation_deg : 0.0f,
        config ? config->hdri_dome_height : 0.0f,
        config ? config->hdri_dome_radius : 0.0f,
        config ? config->hdri_shadow_strength : 1.0f
    );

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

void SceneManager::loadTextures(const std::string& hdriPath, const std::string& scenePath, bool customHdri,
                                const Config* config, PreparedScenePayload* prebuilt) {
    if (!m_dummyWhite) {
        m_dummyWhite = Texture::createDummyWhite(m_device, m_allocator, m_queue, m_commandPool);
    }
    if (!m_dummyNormal) {
        m_dummyNormal = Texture::createDummyNormal(m_device, m_allocator, m_queue, m_commandPool);
    }
    if (!m_blueNoiseTexture) {
        m_blueNoiseTexture = Texture::createBlueNoise64(m_device, m_allocator, m_queue, m_commandPool);
    }

    const bool useDomeAttrs = (!customHdri && m_sceneData.hasDomeLight);
    const glm::vec3 envTint = useDomeAttrs ? m_sceneData.domeLightColor : glm::vec3(1.0f);
    const bool solidColorDome = useDomeAttrs && m_sceneData.domeLightHdriPath.empty();
    m_baseEnvIntensity = useDomeAttrs ? m_sceneData.domeLightIntensity : 1.0f;
    m_activeEnvIntensity = m_baseEnvIntensity * (config ? std::max(0.0f, config->hdri_intensity) : 1.0f);

    const std::string envKey = Texture::computeEnvironmentCacheKey(
        hdriPath, scenePath, m_sceneData.domeLightHdriPath, envTint, solidColorDome);
    if (m_environmentMap != nullptr && m_envImportanceBuffer != nullptr &&
        !envKey.empty() && envKey == m_cachedEnvKey) {
        if (config) {
            updateEnvDomeHeader(*config);
        } else {
            Config defaultCfg{};
            updateEnvDomeHeader(defaultCfg);
        }
        Logger::info("Env Importance Table (cached): {}x{}, totalFlux={:.3f}, envSelectProb={:.3f}, intensity={:.3f}",
                     m_envImportanceTable.header.width,
                     m_envImportanceTable.header.height,
                     m_envImportanceTable.header.envTotalFlux,
                     m_envImportanceTable.header.envSelectProb,
                     m_activeEnvIntensity);
    } else if (prebuilt && prebuilt->cpuPrepared && prebuilt->preparedEnv.valid &&
               !envKey.empty() && prebuilt->preparedEnv.cacheKey == envKey) {
        m_environmentMap = Texture::uploadPreparedEnvCpu(
            m_device, m_allocator, m_queue, m_commandPool,
            prebuilt->preparedEnv
        );
        m_envImportanceTable = std::move(prebuilt->preparedEnv.importanceTable);
        m_envIsExplicitOrDome = prebuilt->preparedEnv.usedExplicitOrDome;
        uploadEnvImportanceBuffer(config);
        m_cachedEnvKey = m_environmentMap ? envKey : std::string();
    } else {
        m_environmentMap = Texture::createSceneEnvironmentMap(
            m_device, m_allocator, m_queue, m_commandPool,
            hdriPath, scenePath, m_sceneData.domeLightHdriPath,
            &m_envImportanceTable, envTint, solidColorDome, &m_envIsExplicitOrDome
        );
        uploadEnvImportanceBuffer(config);
        m_cachedEnvKey = m_environmentMap ? envKey : std::string();
    }

    m_sceneTextures.clear();
    if (m_transferManager && m_samplerCache && !m_sceneData.textures.empty()) {
        const VkDeviceSize maxBatchBytes = std::max<VkDeviceSize>(
            m_transferManager->getRingSize() / 2, 16ull * 1024ull * 1024ull);
        VkDeviceSize batchBytes = 0;
        bool batchOpen = false;
        uint64_t prevTicket = 0;
        uint64_t lastTicket = 0;

        auto flushAndWaitPrev = [&]() {
            if (!batchOpen) return;
            const uint64_t curTicket = m_transferManager->submitBatch();
            lastTicket = curTicket;
            if (prevTicket != 0) {
                m_transferManager->wait(prevTicket);
            }
            prevTicket = curTicket;
            batchOpen = false;
            batchBytes = 0;
        };

        m_sceneTextures.reserve(m_sceneData.textures.size());
        static constexpr uint8_t kFallbackWhite[4] = { 255, 255, 255, 255 };
        for (const auto& texData : m_sceneData.textures) {
            VkDeviceSize texBytes = sizeof(kFallbackWhite);
            if (texData.isHdr && !texData.hdrPixels.empty() && texData.width > 0 && texData.height > 0) {
                texBytes = static_cast<VkDeviceSize>(texData.hdrPixels.size()) * sizeof(uint16_t);
            } else if (!texData.pixels.empty() && texData.width > 0 && texData.height > 0) {
                texBytes = static_cast<VkDeviceSize>(texData.pixels.size());
            }

            if (batchOpen && batchBytes > 0 && (batchBytes + texBytes > maxBatchBytes)) {
                flushAndWaitPrev();
            }
            if (!batchOpen) {
                m_transferManager->beginBatch();
                batchOpen = true;
            }

            if (texData.isHdr && !texData.hdrPixels.empty() && texData.width > 0 && texData.height > 0) {
                const bool genMips = (texData.width >= 64 && texData.height >= 64);
                m_sceneTextures.push_back(Texture::createBatched(
                    m_device, m_allocator, *m_transferManager, *m_samplerCache,
                    texData.width, texData.height,
                    VK_FORMAT_R16G16B16A16_SFLOAT, texData.hdrPixels.data(),
                    texData.hdrPixels.size() * sizeof(uint16_t), true, genMips
                ));
            } else if (!texData.pixels.empty() && texData.width > 0 && texData.height > 0) {
                const VkFormat fmt = texData.isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                const bool genMips = (texData.width >= 64 && texData.height >= 64);
                m_sceneTextures.push_back(Texture::createBatched(
                    m_device, m_allocator, *m_transferManager, *m_samplerCache,
                    texData.width, texData.height,
                    fmt, texData.pixels.data(),
                    texData.pixels.size(), false, genMips
                ));
            } else {
                m_sceneTextures.push_back(Texture::createBatched(
                    m_device, m_allocator, *m_transferManager, *m_samplerCache,
                    1, 1, VK_FORMAT_R8G8B8A8_UNORM, kFallbackWhite, sizeof(kFallbackWhite), false, false
                ));
            }
            batchBytes += texBytes;
            if (texBytes > maxBatchBytes) {
                flushAndWaitPrev();
            }
        }
        flushAndWaitPrev();
        if (lastTicket != 0) {
            m_transferManager->wait(lastTicket);
        }
    } else {
        for (const auto& texData : m_sceneData.textures) {
            if (texData.isHdr && !texData.hdrPixels.empty() && texData.width > 0 && texData.height > 0) {
                bool genMips = (texData.width >= 64 && texData.height >= 64);
                auto tex = Texture::createFromPixels(
                    m_device, m_allocator, m_queue, m_commandPool,
                    texData.width, texData.height,
                    VK_FORMAT_R16G16B16A16_SFLOAT, texData.hdrPixels.data(),
                    texData.hdrPixels.size() * sizeof(uint16_t), true, genMips
                );
                m_sceneTextures.push_back(std::move(tex));
            } else if (!texData.pixels.empty() && texData.width > 0 && texData.height > 0) {
                VkFormat fmt = texData.isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                bool genMips = (texData.width >= 64 && texData.height >= 64);
                auto tex = Texture::createFromPixels(
                    m_device, m_allocator, m_queue, m_commandPool,
                    texData.width, texData.height,
                    fmt, texData.pixels.data(),
                    texData.pixels.size(), false, genMips
                );
                m_sceneTextures.push_back(std::move(tex));
            } else {
                m_sceneTextures.push_back(Texture::createDummyWhite(m_device, m_allocator, m_queue, m_commandPool));
            }
        }
    }
    Logger::info("Scene textures loaded: {} texture(s).", m_sceneTextures.size());
}

void SceneManager::updateEnvDomeHeader(const Config& config) {
    m_activeEnvIntensity = m_baseEnvIntensity * std::max(0.0f, config.hdri_intensity);
    const float explicitIrr = computeExplicitLightIrradianceEstimate(m_sceneData.lights, m_sceneData.sceneRadius);
    m_envImportanceTable.header.envSelectProb = computeEnvSelectProb(
        m_environmentMap != nullptr,
        m_envImportanceTable.header.envTotalFlux,
        m_activeEnvIntensity,
        m_numLights,
        explicitIrr,
        m_envIsExplicitOrDome,
        m_sceneData.hasFallbackSun
    );
    populateEnvDomeHeader(
        m_envImportanceTable.header,
        m_sceneData.focalBoundsMin,
        m_sceneData.focalBoundsMax,
        m_sceneData.focalRadius,
        config.hdri_ground_projection,
        config.hdri_rotation_deg,
        config.hdri_dome_height,
        config.hdri_dome_radius,
        config.hdri_shadow_strength
    );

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

bool SceneManager::reloadEnvironmentMap(const Config& config) {
    const bool useDomeAttrs = (!config.custom_hdri && m_sceneData.hasDomeLight);
    const glm::vec3 envTint = useDomeAttrs ? m_sceneData.domeLightColor : glm::vec3(1.0f);
    const bool solidColorDome = useDomeAttrs && m_sceneData.domeLightHdriPath.empty();
    m_baseEnvIntensity = useDomeAttrs ? m_sceneData.domeLightIntensity : 1.0f;
    m_activeEnvIntensity = m_baseEnvIntensity * std::max(0.0f, config.hdri_intensity);

    auto nextEnv = Texture::createSceneEnvironmentMap(
        m_device, m_allocator, m_queue, m_commandPool,
        config.hdri_path, config.scene_path, m_sceneData.domeLightHdriPath,
        &m_envImportanceTable, envTint, solidColorDome, &m_envIsExplicitOrDome
    );
    if (!nextEnv) {
        return false;
    }
    m_environmentMap = std::move(nextEnv);
    m_cachedEnvKey = Texture::computeEnvironmentCacheKey(
        config.hdri_path, config.scene_path, m_sceneData.domeLightHdriPath, envTint, solidColorDome);
    uploadEnvImportanceBuffer(&config);
    return true;
}

void SceneManager::updateCamera(Camera* camera, const Config& config) {
    if (!camera) return;

    camera->setSceneScale(m_sceneData.sceneRadius, m_sceneData.focalDistance, m_sceneData.centralTarget);

    glm::vec3 camPos = m_sceneData.cameraPosition;
    glm::vec3 camTarget = m_sceneData.cameraTarget;
    glm::vec3 camUp = m_sceneData.cameraUp;
    float camFov = m_sceneData.cameraFov;
    bool hasOverride = false;

    if (config.camera_pos.has_value()) {
        camPos = *config.camera_pos;
        hasOverride = true;
    }
    if (config.camera_target.has_value()) {
        camTarget = *config.camera_target;
        hasOverride = true;
    }
    if (config.camera_up.has_value()) {
        camUp = *config.camera_up;
        hasOverride = true;
    }
    if (config.camera_fov.has_value()) {
        camFov = *config.camera_fov;
        hasOverride = true;
    }

    if (m_sceneData.hasCamera || hasOverride) {
        camera->lookAt(camPos, camTarget, camUp);
        camera->setFov(camFov);
        if (config.camera_fov.has_value()) {
            camera->setAdaptiveFov(false);
        }
        camera->setDefaultFraming(camPos, camTarget, camFov);
        Logger::info("Active Camera: pos=({:.3f}, {:.3f}, {:.3f}), target=({:.3f}, {:.3f}, {:.3f}), up=({:.3f}, {:.3f}, {:.3f}), fov={:.1f}°{}",
                     camPos.x, camPos.y, camPos.z,
                     camTarget.x, camTarget.y, camTarget.z,
                     camUp.x, camUp.y, camUp.z,
                     camFov,
                     hasOverride ? " [CLI Override]" : "");
    }
}

SceneData SceneManager::reloadPreparedSceneData(const std::string& filepath, const Config& config,
                                                SceneGeometryPipeline* geomPipeline) const {
    UsdLoadOptions usdOptions{};
    usdOptions.instanceDensity = config.instance_density;
    usdOptions.cullDistance = config.cull_distance;
    usdOptions.cameraPosOverride = config.camera_pos;
    usdOptions.viewportAspect = (config.height > 0)
        ? (static_cast<float>(config.width) / static_cast<float>(config.height))
        : (16.0f / 9.0f);

    std::string resolvedPath = resolveScenePath(filepath);
    std::string activeHdri = config.custom_hdri ? config.hdri_path : detectSceneHdri(resolvedPath);
    usdOptions.suppressFallbackSun = !activeHdri.empty();
    usdOptions.stripStudioBackdrop = config.hdri_strip_backdrop;
    SceneData prepared = loadRawSceneData(resolvedPath, usdOptions);
    if (prepared.triangles.empty()) {
        prepared = ProceduralScene::createCornellBox();
    }
    if (config.enable_macro_blas && geomPipeline) {
        geomPipeline->clusterInstancesToMacroBlas(prepared, config);
    }
    if (geomPipeline) {
        bool hasNonOpaque = false;
        bool hasAlphaMask = false;
        uint32_t numOpaque = 0;
        geomPipeline->updateSceneTransparency(prepared.materials, hasNonOpaque, hasAlphaMask);
        geomPipeline->partitionSceneGeometry(prepared, numOpaque);
    }
    if (config.emissive_geometry_lights) {
        appendEmissiveGeometryLights(prepared);
    }
    std::vector<uint32_t> triLightMap;
    buildEmissiveLightMapping(prepared, triLightMap);
    for (size_t t = 0; t < prepared.triangles.size() && t < triLightMap.size(); ++t) {
        prepared.triangles[t].padding[0] = triLightMap[t];
    }
    if (!prepared.lights.empty()) {
        buildLightAliasTable(prepared.lights);
        buildLightTree(prepared.lights, prepared.lightTreeNodes);
        computeLightTreePaths(prepared.lightTreeNodes, prepared.lights);
    }
    return prepared;
}

} // namespace pathways
