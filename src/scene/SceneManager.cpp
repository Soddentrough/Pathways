#include "scene/SceneManager.hpp"
#include "streaming/UsdPayloadSectorSource.hpp"
#include "scene/SceneCameraPresets.hpp"
#include "core/Logger.hpp"
#include "scene/SceneGeometryPipeline.hpp"
#include "scene/LightMapping.hpp"
#include "scene/EmissiveGeometryLights.hpp"
#include "scene/LightTree.hpp"
#include "vulkan/Texture.hpp"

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

bool SceneManager::isOpenWorldPath(const std::string& path) {
    return path == "open-world" || path == "open_world" ||
           path == "procedural:open-world" || path == "procedural:open_world" ||
           path == "Open World" || path == "Open World (Streaming)" ||
           path == "Open World (Procedural)";
}

namespace {

bool isBvhStressChurnPath(const std::string& path) {
    return path == "bvh-stress-churn" || path == "bvh_stress_churn" ||
           path == "bvh-stress:churn" || path == "procedural:bvh-stress-churn" ||
           path == "streaming-churn-100k" || path == "streaming_churn_100k" ||
           path == "BVH Stress: 100k Churn";
}

bool isBvhStressSahPath(const std::string& path) {
    return path == "bvh-stress-sah" || path == "bvh_stress_sah" ||
           path == "bvh-stress:sah" || path == "procedural:bvh-stress-sah" ||
           path == "sah-torture" || path == "sah_torture" ||
           path == "BVH Stress: SAH Torture";
}

std::filesystem::path findCookedWorldDirectory(const std::string& inputPath,
                                               const std::filesystem::path& scenesDir) {
    if (inputPath.empty()) return {};
    namespace fs = std::filesystem;
    auto checkCandidate = [](const fs::path& p) -> fs::path {
        std::error_code ec;
        if (!fs::exists(p, ec)) return {};
        if (fs::is_regular_file(p, ec) && p.filename() == "world.pwmanifest") {
            fs::path parent = fs::weakly_canonical(p.parent_path(), ec);
            return ec || parent.empty() ? p.parent_path().lexically_normal() : parent;
        }
        if (fs::is_directory(p, ec) && fs::exists(p / "world.pwmanifest", ec)) {
            fs::path dir = fs::weakly_canonical(p, ec);
            return ec || dir.empty() ? p.lexically_normal() : dir;
        }
        return {};
    };
    if (fs::path direct = checkCandidate(inputPath); !direct.empty()) {
        return direct;
    }
    if (!scenesDir.empty()) {
        if (fs::path sub = checkCandidate(scenesDir / inputPath); !sub.empty()) {
            return sub;
        }
    }
    return {};
}

} // namespace

bool SceneManager::isStreamingWorldPath(const std::string& path) {
    return isOpenWorldPath(path) || isBvhStressChurnPath(path) || isBvhStressSahPath(path);
}

ResolvedSceneSpec SceneManager::resolveSceneSpec(const std::string& inputPath) const {
    if (inputPath.empty() || isProceduralCornellBoxPath(inputPath)) {
        return { SceneSourceKind::StaticAsset, inputPath, "Cornell Box" };
    }
    if (isOpenWorldPath(inputPath)) {
        return { SceneSourceKind::ProceduralWorld, "open-world", "Open World (Procedural)" };
    }
    if (isBvhStressChurnPath(inputPath)) {
        return { SceneSourceKind::BvhStressChurn, "bvh-stress-churn", "BVH Stress (100k Churn)" };
    }
    if (isBvhStressSahPath(inputPath)) {
        return { SceneSourceKind::BvhStressSah, "bvh-stress-sah", "BVH Stress (SAH Torture)" };
    }
    if (auto cookedDir = findCookedWorldDirectory(inputPath, m_scenesDir); !cookedDir.empty()) {
        std::string dirName = cookedDir.filename().string();
        std::string title = SceneRegistry::formatSceneName(dirName.empty() ? "Cooked" : dirName);
        return { SceneSourceKind::CookedWorld, cookedDir.string(), "Open World (" + title + ")" };
    }
    std::string resolved = resolveScenePath(inputPath);
    if (UsdLoader::isUsdFile(resolved) && UsdPayloadSectorSource::isUsdPayloadWorldStage(resolved)) {
        return {
            SceneSourceKind::UsdPayloadWorld,
            resolved,
            "Open World (" + std::filesystem::path(resolved).filename().string() + ")"
        };
    }
    return { SceneSourceKind::StaticAsset, resolved, getActiveSceneName(resolved) };
}

std::string SceneManager::resolveScenePath(const std::string& inputPath) const {
    if (inputPath.empty()) {
        return "";
    }
    if (isOpenWorldPath(inputPath)) {
        return "open-world";
    }
    if (isBvhStressChurnPath(inputPath)) {
        return "bvh-stress-churn";
    }
    if (isBvhStressSahPath(inputPath)) {
        return "bvh-stress-sah";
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

SceneEnvDefaults SceneManager::resolveSceneEnvDefaults(const std::string& scenePath) const {
    SceneEnvDefaults res{};
    if (scenePath.empty()) return res;

    std::error_code ec;
    const std::string key = SceneCameraPresets::canonicalSceneKey(scenePath);
    const std::filesystem::path scenesRoot = m_scenesDir.empty() ? discoverScenesDirectory() : m_scenesDir;

    if (key == "bmw_m6") {
        std::vector<std::filesystem::path> bmwHdris = {
            scenesRoot / "hdri" / "small_hangar_01_4k.exr",
            std::filesystem::path("scenes/hdri/small_hangar_01_4k.exr")
        };
        for (const auto& cand : bmwHdris) {
            if (std::filesystem::exists(cand, ec)) {
                res.hdriPath = cand.string();
                res.groundProjection = true;
                res.stripBackdrop = true;
                Logger::info("SceneManager: Applying default BMW hangar HDRI '{}' (ground projection + backdrop strip)", res.hdriPath);
                return res;
            }
        }
    } else if (key == "point_instanced_med_city") {
        std::vector<std::filesystem::path> medHdris = {
            scenesRoot / "Scanlands" / "textures" / "versveldpas_1k.hdr",
            std::filesystem::path("scenes/Scanlands/textures/versveldpas_1k.hdr"),
            scenesRoot / "hdri" / "abandoned_greenhouse_4k.exr"
        };
        for (const auto& cand : medHdris) {
            if (std::filesystem::exists(cand, ec)) {
                res.hdriPath = cand.string();
                res.groundProjection = false;
                res.stripBackdrop = false;
                Logger::info("SceneManager: Applying default sky HDRI '{}' for Mediterranean City", res.hdriPath);
                return res;
            }
        }
    }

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
        if (std::filesystem::exists(cand, ec)) {
            Logger::info("SceneManager: Auto-detected scene HDRI environment map: '{}'", cand.string());
            res.hdriPath = cand.string();
            return res;
        }
    }
    return res;
}

std::string SceneManager::detectSceneHdri(const std::string& scenePath) const {
    return resolveSceneEnvDefaults(scenePath).hdriPath;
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
    if (isOpenWorldPath(fallbackPath)) {
        return "Open World";
    }
    if (isBvhStressChurnPath(fallbackPath)) {
        return "BVH Stress: 100k Churn";
    }
    if (isBvhStressSahPath(fallbackPath)) {
        return "BVH Stress: SAH Torture";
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

void SceneManager::requestSceneChange(const std::string& filepath, const Config& config, const std::string& cachedEnvKey) {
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
    Config cfgCopy = config;
    std::string nextHdri = cfgCopy.hdri_path;
    if (!cfgCopy.custom_hdri) {
        SceneEnvDefaults envDefaults = resolveSceneEnvDefaults(resolvedNext);
        nextHdri = envDefaults.hdriPath;
        cfgCopy.hdri_path = nextHdri;
        if (!cfgCopy.hdri_ground_explicit) {
            cfgCopy.hdri_ground_projection = envDefaults.groundProjection;
        }
        if (!cfgCopy.hdri_keep_backdrop_explicit) {
            cfgCopy.hdri_strip_backdrop = envDefaults.stripBackdrop;
        }
    }
    usdOptions.suppressFallbackSun = !nextHdri.empty();
    usdOptions.stripStudioBackdrop = cfgCopy.hdri_strip_backdrop;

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
            SceneGeometryPipeline::partitionSceneGeometry(payload.scene, payload.numOpaqueTriangles, cfgCopy.alpha_far_stochastic_lod);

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
    m_currentScenePath = filepath;
    m_cachedDivergentAreaRatio = -1.0f;
    const bool usePrebuilt = (prebuilt != nullptr && prebuilt->cpuPrepared);

    if (!usePrebuilt && config.capture_dynamic_occluders > 0u) {
        glm::vec3 occCamPos = m_sceneData.cameraPosition;
        glm::vec3 occCamTarget = m_sceneData.cameraTarget;
        glm::vec3 occCamUp = m_sceneData.cameraUp;
        float occCamFov = m_sceneData.cameraFov;
        const SceneCameraPreset camPreset = SceneCameraPresets::loadForScene(filepath, m_scenesDir);
        if (camPreset.staticCam.valid) {
            occCamPos = camPreset.staticCam.position;
            occCamTarget = camPreset.staticCam.target;
            occCamUp = camPreset.staticCam.up;
            occCamFov = camPreset.staticCam.fov;
        }
        if (config.camera_pos.has_value()) occCamPos = *config.camera_pos;
        if (config.camera_target.has_value()) occCamTarget = *config.camera_target;
        if (config.camera_up.has_value()) occCamUp = *config.camera_up;
        if (config.camera_fov.has_value()) occCamFov = *config.camera_fov;
        const uint32_t injected = ProceduralScene::injectDynamicOccluders(
            m_sceneData, config.capture_dynamic_occluders,
            occCamPos, occCamTarget, occCamUp, occCamFov, config.rng_seed
        );
        if (injected > 0u) {
            Logger::info("Injected {} dynamic occluder instances for animated training capture.", injected);
        }
    }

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
            geomPipeline->partitionSceneGeometry(m_sceneData, m_numOpaqueTriangles, config.alpha_far_stochastic_lod);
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

void SceneManager::prepareCpuUploadData(PreparedScenePayload& outPayload) {
    if (outPayload.cpuPrepared) {
        return;
    }
    outPayload.lightMappingStats = packTriangleGpuData(
        m_sceneData, outPayload.positions, outPayload.shadeTriangles);
    prepareMaterialAndLightTables(
        m_sceneData, outPayload.materialArchetypes, outPayload.shadeMaterials);
    outPayload.numOpaqueTriangles = m_numOpaqueTriangles;
    outPayload.hasNonOpaque = m_sceneHasNonOpaque;
    outPayload.hasAlphaMask = m_sceneHasAlphaMask;
    outPayload.hasAlphaShadow = m_sceneHasAlphaShadow;
    outPayload.cpuPrepared = true;

    Logger::info("Light/MIS mapping: {} emissive triangles ({} matched to MIS lights, {} NEE-only), "
                 "{} MIS area lights, {} NEE-only area lights",
                 outPayload.lightMappingStats.emissiveTriangles,
                 outPayload.lightMappingStats.matchedTriangles,
                 outPayload.lightMappingStats.neeOnlyTriangles,
                 outPayload.lightMappingStats.misLights,
                 outPayload.lightMappingStats.neeOnlyAreaLights);
}

void SceneManager::updateCamera(Camera* camera, const Config& config) {
    if (!camera) return;

    camera->setSceneScale(m_sceneData.sceneRadius, m_sceneData.focalDistance, m_sceneData.centralTarget);

    glm::vec3 camPos = m_sceneData.cameraPosition;
    glm::vec3 camTarget = m_sceneData.cameraTarget;
    glm::vec3 camUp = m_sceneData.cameraUp;
    float camFov = m_sceneData.cameraFov;
    bool hasOverride = false;
    bool usedStaticPreset = false;

    const SceneCameraPreset camPreset = SceneCameraPresets::loadForScene(m_currentScenePath, m_scenesDir);
    if (camPreset.staticCam.valid) {
        camPos = camPreset.staticCam.position;
        camTarget = camPreset.staticCam.target;
        camUp = camPreset.staticCam.up;
        camFov = camPreset.staticCam.fov;
        m_sceneData.cameraPosition = camPos;
        m_sceneData.cameraTarget = camTarget;
        m_sceneData.cameraUp = camUp;
        m_sceneData.cameraFov = camFov;
        m_sceneData.hasCamera = true;
        usedStaticPreset = true;
    }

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
                     hasOverride ? " [CLI Override]" : (usedStaticPreset ? " [Static Preset]" : ""));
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
    Config effectiveCfg = config;
    std::string activeHdri = effectiveCfg.hdri_path;
    if (!effectiveCfg.custom_hdri) {
        SceneEnvDefaults envDefaults = resolveSceneEnvDefaults(resolvedPath);
        activeHdri = envDefaults.hdriPath;
        if (!effectiveCfg.hdri_keep_backdrop_explicit) {
            effectiveCfg.hdri_strip_backdrop = envDefaults.stripBackdrop;
        }
    }
    usdOptions.suppressFallbackSun = !activeHdri.empty();
    usdOptions.stripStudioBackdrop = effectiveCfg.hdri_strip_backdrop;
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

void SceneManager::clearSceneData() noexcept {
    if (m_sceneLoadingFuture.valid()) {
        m_sceneLoadingFuture.wait();
    }
    m_isSceneLoading.store(false);
    m_loadingScenePath.clear();
    m_loadingSceneName.clear();

    m_sceneData = SceneData{};

    m_numTriangles = 0;
    m_numInstancedTriangles = 0;
    m_numOpaqueTriangles = 0;
    m_numMaterials = 0;
    m_numLights = 0;
    m_numInstances = 1;
    m_sceneHasNonOpaque = false;
    m_sceneHasAlphaMask = false;
    m_sceneHasAlphaShadow = false;
    m_cachedDivergentAreaRatio = -1.0f;
}

} // namespace pathways
