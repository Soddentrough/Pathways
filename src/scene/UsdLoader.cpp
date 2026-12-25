#include "scene/UsdLoader.hpp"
#include "core/Logger.hpp"

#include <filesystem>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <unordered_set>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <thread>
#include <atomic>
#include <vector>
#include <array>
#include <cstdlib>
#include <mutex>

#include "stb_image.h"

#define TINYEXR_USE_MINIZ 0
#include <zlib.h>
#include "tinyexr.h"

#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD

// OpenUSD's <pxr/base/tf/hashset.h> unconditionally includes <ext/hash_set> on
// Linux/GCC to preserve libusd_tf ABI (ARCH_HAS_GNU_STL_EXTENSIONS). Guard only
// libstdc++'s preprocessor #warning banner here rather than passing -Wno-deprecated,
// so all deprecation diagnostics remain enabled across UsdLoader.cpp itself.
#ifndef _BACKWARD_BACKWARD_WARNING_H
#define _BACKWARD_BACKWARD_WARNING_H 1
#endif

#include <tbb/version.h>
#include <pxr/pxr.h>
#include <pxr/usd/usd/primDefinition.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usd/usd/primRange.h>
#include <pxr/usd/usdGeom/mesh.h>
#include <pxr/usd/usdGeom/pointInstancer.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/xform.h>
#include <pxr/usd/usdGeom/xformCache.h>
#include <pxr/usd/usdGeom/metrics.h>
#include <pxr/usd/usdGeom/primvarsAPI.h>
#include <pxr/usd/usdGeom/subset.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/materialBindingAPI.h>
#include <pxr/usd/usdShade/shader.h>
#include <pxr/usd/usdShade/connectableAPI.h>
#include <pxr/usd/usdLux/rectLight.h>
#include <pxr/usd/usdLux/diskLight.h>
#include <pxr/usd/usdLux/sphereLight.h>
#include <pxr/usd/usdLux/distantLight.h>
#include <pxr/usd/usdLux/domeLight.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/plug/registry.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

PXR_NAMESPACE_USING_DIRECTIVE

static inline glm::mat4 gfToGlmMatrix(const pxr::GfMatrix4d& m) {
    const double* src = m.GetArray();
    float dst[16];
    for (int i = 0; i < 16; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
    return glm::make_mat4(dst);
}

static void ensurePluginsRegistered() {
    static std::once_flag once;
    std::call_once(once, []() {
        namespace fs = std::filesystem;
        std::vector<fs::path> searchCandidates;

        // 1. Candidate paths relative to running executable
#ifdef _WIN32
        wchar_t exePathBuf[MAX_PATH];
        if (GetModuleFileNameW(NULL, exePathBuf, MAX_PATH) > 0) {
            fs::path exeDir = fs::path(exePathBuf).parent_path();
            searchCandidates.push_back(exeDir / "usd" / "plugInfo.json");
            searchCandidates.push_back(exeDir / ".." / "lib" / "usd" / "plugInfo.json");
        }
#else
        std::error_code ec;
        fs::path exeDir = fs::canonical("/proc/self/exe", ec).parent_path();
        if (!ec) {
            searchCandidates.push_back(exeDir / "usd" / "plugInfo.json");
            searchCandidates.push_back(exeDir / ".." / "lib" / "usd" / "plugInfo.json");
        }
#endif

        // 2. Environment variables USD_ROOT or PXR_ROOT
        const char* usdRootEnv = std::getenv("USD_ROOT");
        if (usdRootEnv && *usdRootEnv) {
            searchCandidates.push_back(fs::path(usdRootEnv) / "lib" / "usd" / "plugInfo.json");
        }
        const char* pxrRootEnv = std::getenv("PXR_ROOT");
        if (pxrRootEnv && *pxrRootEnv) {
            searchCandidates.push_back(fs::path(pxrRootEnv) / "lib" / "usd" / "plugInfo.json");
        }

        // 3. Known installation candidate paths
#ifdef _WIN32
        if (const char* userProfile = std::getenv("USERPROFILE"); userProfile && *userProfile) {
            searchCandidates.push_back(fs::path(userProfile) / "Development" / "USD" / "lib" / "usd" / "plugInfo.json");
        }
#else
        searchCandidates.push_back("/usr/lib64/usd/plugInfo.json");
        searchCandidates.push_back("/usr/lib/usd/plugInfo.json");
        searchCandidates.push_back("/usr/local/lib/usd/plugInfo.json");
#endif

        for (const auto& candidate : searchCandidates) {
            if (fs::exists(candidate)) {
                auto registered = PlugRegistry::GetInstance().RegisterPlugins(candidate.generic_string());
                pathways::Logger::info("UsdLoader: Discovered OpenUSD plugins at '{}' (registered {} plugins)",
                             candidate.generic_string(), registered.size());
                return;
            }
        }
        pathways::Logger::warn("UsdLoader: No plugInfo.json found in candidate paths. OpenUSD plugin loading may fail.");
    });
}

#endif

namespace pathways {

bool UsdLoader::isUsdFile(const std::string& filepath) {
    std::filesystem::path p(filepath);
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
    return (ext == ".usd" || ext == ".usda" || ext == ".usdc" || ext == ".usdz");
}

SceneData UsdLoader::loadSceneData(const std::string& filepath, const UsdLoadOptions& options) {
#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD
    if (!std::filesystem::exists(filepath)) {
        Logger::error("UsdLoader: File not found: '{}'", filepath);
        return ProceduralScene::createCornellBox();
    }

    Logger::info("UsdLoader: Opening OpenUSD Stage: '{}'", filepath);
    ensurePluginsRegistered();
    UsdStageRefPtr stage = UsdStage::Open(filepath);
    if (!stage) {
        Logger::error("UsdLoader: Failed to open USD stage: '{}'", filepath);
        return ProceduralScene::createCornellBox();
    }

    SceneData data;

    // 1. Stage Metrics: Coordinate Axis & Units
    TfToken upAxis = UsdGeomGetStageUpAxis(stage);
    glm::mat4 upAxisMatrix(1.0f);
    if (upAxis == UsdGeomTokens->z) {
        upAxisMatrix = glm::rotate(glm::mat4(1.0f), glm::radians(-90.0f), glm::vec3(1.0f, 0.0f, 0.0f));
        Logger::info("UsdLoader: Detected Z-up stage orientation; converting to Pathways Y-up coordinate basis.");
    }

    double metersPerUnit = 1.0;
    if (stage->HasAuthoredMetadata(TfToken("metersPerUnit"))) {
        metersPerUnit = UsdGeomGetStageMetersPerUnit(stage);
    }
    float scaleFactor = static_cast<float>(metersPerUnit);
    glm::mat4 scaleMatrix = glm::scale(glm::mat4(1.0f), glm::vec3(scaleFactor));
    glm::mat4 stageTransform = upAxisMatrix * scaleMatrix;

    // 2. Texture & Material Caches
    std::unordered_map<std::string, uint32_t> loadedTextures;
    std::unordered_map<std::string, uint32_t> packedMrTextures;

    auto canonicalizeTexPath = [](const std::filesystem::path& p) -> std::filesystem::path {
        if (p.empty()) return {};
        std::error_code ec;
        std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
        return (!ec && !canon.empty()) ? canon : p.lexically_normal();
    };

    auto resolveTexturePath = [&](const std::string& authoredPath) -> std::filesystem::path {
        if (authoredPath.empty()) return {};
        namespace fs = std::filesystem;
        fs::path authored(authoredPath);
        if (authored.is_absolute() && fs::exists(authored)) {
            return canonicalizeTexPath(authored);
        }

        fs::path baseDir = fs::path(filepath).parent_path();

        std::string cleanStr = authored.generic_string();
        if (cleanStr.rfind("./", 0) == 0) {
            cleanStr = cleanStr.substr(2);
        }
        fs::path relPath(cleanStr);

        // 1. Relative to baseDir
        fs::path p1 = baseDir / relPath;
        if (fs::exists(p1)) return canonicalizeTexPath(p1);

        // 2. In textures/, "textures and hdri"/, or usd/textures/ subdirectories
        fs::path p2 = baseDir / "textures" / relPath.filename();
        if (fs::exists(p2)) return canonicalizeTexPath(p2);
        fs::path p3 = baseDir / "textures and hdri" / relPath.filename();
        if (fs::exists(p3)) return canonicalizeTexPath(p3);
        fs::path p4 = baseDir / "usd" / "textures" / relPath.filename();
        if (fs::exists(p4)) return canonicalizeTexPath(p4);

        // 3. Handle Blender export suffixes like foo.jpg.001.jpg or foo.001.png
        std::string stem = relPath.filename().stem().string();
        std::string ext = relPath.filename().extension().string();

        size_t dotPos = stem.rfind('.');
        if (dotPos != std::string::npos) {
            std::string stripped = stem.substr(0, dotPos);
            for (const auto& dir : {baseDir, baseDir / "textures", baseDir / "textures and hdri", baseDir / "usd" / "textures"}) {
                fs::path p = dir / (stripped + ext);
                if (fs::exists(p)) return canonicalizeTexPath(p);
                fs::path pBase = dir / stripped;
                if (fs::exists(pBase)) return canonicalizeTexPath(pBase);
            }
        }

        // 4. Try alternate image extensions (.png <-> .jpg <-> .jpeg <-> .exr)
        for (const auto& altExt : {".png", ".jpg", ".jpeg", ".exr"}) {
            for (const auto& dir : {baseDir, baseDir / "textures", baseDir / "textures and hdri", baseDir / "usd" / "textures"}) {
                fs::path p = dir / (stem + altExt);
                if (fs::exists(p)) return canonicalizeTexPath(p);
                if (dotPos != std::string::npos) {
                    std::string stripped = stem.substr(0, dotPos);
                    fs::path pStrip = dir / (stripped + altExt);
                    if (fs::exists(pStrip)) return canonicalizeTexPath(pStrip);
                }
            }
        }

        return {};
    };

    auto loadSingleImage = [](const std::filesystem::path& imgPath, TextureData& outTex, bool isSrgb) -> bool {
        outTex.isSrgb = isSrgb;
        std::string ext = imgPath.extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });

        if (ext == ".exr") {
            float* rgba = nullptr;
            int w = 0, h = 0;
            const char* err = nullptr;
            int ret = LoadEXR(&rgba, &w, &h, imgPath.string().c_str(), &err);
            if (ret == TINYEXR_SUCCESS && rgba && w > 0 && h > 0) {
                outTex.width = static_cast<uint32_t>(w);
                outTex.height = static_cast<uint32_t>(h);
                outTex.isHdr = true;
                outTex.isSrgb = false;
                const size_t numVals = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
                outTex.hdrPixels.resize(numVals);
                for (size_t i = 0; i < numVals; ++i) {
                    float v = std::isfinite(rgba[i]) ? std::clamp(rgba[i], -65504.0f, 65504.0f) : 0.0f;
                    outTex.hdrPixels[i] = glm::packHalf1x16(v);
                }
                free(rgba);
                return true;
            } else {
                if (rgba) free(rgba);
                if (err) {
                    FreeEXRErrorMessage(err);
                }
                return false;
            }
        } else if (ext == ".hdr") {
            int w = 0, h = 0, comp = 0;
            float* rgba = stbi_loadf(imgPath.string().c_str(), &w, &h, &comp, 4);
            if (rgba && w > 0 && h > 0) {
                outTex.width = static_cast<uint32_t>(w);
                outTex.height = static_cast<uint32_t>(h);
                outTex.isHdr = true;
                outTex.isSrgb = false;
                const size_t numVals = static_cast<size_t>(w) * static_cast<size_t>(h) * 4u;
                outTex.hdrPixels.resize(numVals);
                for (size_t i = 0; i < numVals; ++i) {
                    float v = std::isfinite(rgba[i]) ? std::clamp(rgba[i], -65504.0f, 65504.0f) : 0.0f;
                    outTex.hdrPixels[i] = glm::packHalf1x16(v);
                }
                stbi_image_free(rgba);
                return true;
            }
            if (rgba) stbi_image_free(rgba);
        } else {
            int w = 0, h = 0, comp = 0;
            stbi_uc* rawPixels = stbi_load(imgPath.string().c_str(), &w, &h, &comp, 4);
            if (rawPixels && w > 0 && h > 0) {
                outTex.width = static_cast<uint32_t>(w);
                outTex.height = static_cast<uint32_t>(h);
                outTex.pixels.assign(rawPixels, rawPixels + (static_cast<size_t>(w) * static_cast<size_t>(h) * 4u));
                stbi_image_free(rawPixels);
                return true;
            }
        }
        return false;
    };

    struct PendingUsdTextureJob {
        size_t texSlot = 0;
        std::filesystem::path primaryPath;
        std::filesystem::path secondaryPath;
        bool isSrgb = false;
        bool isMrPack = false;
        float defaultRoughness = 0.5f;
        float defaultMetallic = 0.0f;
    };
    std::vector<PendingUsdTextureJob> pendingTextureJobs;

    auto getOrCreateTexture = [&](const std::filesystem::path& imgPath, bool isSrgb) -> uint32_t {
        if (imgPath.empty()) return 0;
        std::filesystem::path canon = canonicalizeTexPath(imgPath);
        std::string key = canon.string() + (isSrgb ? "_srgb" : "_linear");
        auto it = loadedTextures.find(key);
        if (it != loadedTextures.end()) return it->second;

        size_t slot = data.textures.size();
        uint32_t idx = static_cast<uint32_t>(slot) + 1; // 1-based index
        data.textures.emplace_back();
        loadedTextures[key] = idx;
        pendingTextureJobs.push_back(PendingUsdTextureJob{
            slot, std::move(canon), {}, isSrgb, false, 0.5f, 0.0f
        });
        return idx;
    };

    auto getOrCreateMrTexture = [&](const std::filesystem::path& roughPath,
                                    const std::filesystem::path& metalPath,
                                    float defaultRoughness,
                                    float defaultMetallic) -> uint32_t {
        if (roughPath.empty() && metalPath.empty()) return 0;

        std::filesystem::path canonRough = canonicalizeTexPath(roughPath);
        std::filesystem::path canonMetal = canonicalizeTexPath(metalPath);
        std::string key = canonRough.string() + "|" + canonMetal.string();
        auto it = packedMrTextures.find(key);
        if (it != packedMrTextures.end()) return it->second;

        size_t slot = data.textures.size();
        uint32_t idx = static_cast<uint32_t>(slot) + 1; // 1-based index
        data.textures.emplace_back();
        packedMrTextures[key] = idx;
        pendingTextureJobs.push_back(PendingUsdTextureJob{
            slot, std::move(canonRough), std::move(canonMetal), false, true, defaultRoughness, defaultMetallic
        });
        return idx;
    };

    auto getTextureFileFromInput = [](const UsdShadeInput& input) -> std::string {
        if (!input) return "";
        UsdShadeSourceInfoVector sources = input.GetConnectedSources();
        if (sources.empty()) return "";
        UsdPrim srcPrim = sources[0].source.GetPrim();
        if (!srcPrim || !srcPrim.IsA<UsdShadeShader>()) return "";
        UsdShadeShader texShader(srcPrim);
        UsdShadeInput fileIn = texShader.GetInput(TfToken("file"));
        if (!fileIn) return "";

        SdfAssetPath assetPath;
        if (fileIn.Get(&assetPath)) {
            std::string p = assetPath.GetResolvedPath();
            if (p.empty()) p = assetPath.GetAssetPath();
            return p;
        }
        std::string strPath;
        if (fileIn.Get(&strPath)) {
            return strPath;
        }
        return "";
    };

    struct TextureTransform2D {
        glm::vec2 scale{1.0f, 1.0f};
        glm::vec2 translation{0.0f, 0.0f};
        float rotation{0.0f};
    };
    std::vector<TextureTransform2D> materialTransforms;

    auto getTextureTransformFromInput = [](const UsdShadeInput& input) -> TextureTransform2D {
        TextureTransform2D xform{};
        if (!input) return xform;
        UsdShadeSourceInfoVector sources = input.GetConnectedSources();
        if (sources.empty()) return xform;
        UsdPrim texPrim = sources[0].source.GetPrim();
        if (!texPrim || !texPrim.IsA<UsdShadeShader>()) return xform;
        UsdShadeShader texShader(texPrim);

        UsdShadeInput stIn = texShader.GetInput(TfToken("st"));
        if (!stIn) stIn = texShader.GetInput(TfToken("uv"));
        if (!stIn) return xform;

        UsdShadeSourceInfoVector stSources = stIn.GetConnectedSources();
        if (stSources.empty()) return xform;
        UsdPrim xformPrim = stSources[0].source.GetPrim();
        if (!xformPrim || !xformPrim.IsA<UsdShadeShader>()) return xform;

        UsdShadeShader xformShader(xformPrim);
        TfToken shaderId;
        if (xformShader.GetIdAttr().Get(&shaderId) && shaderId == TfToken("UsdTransform2d")) {
            UsdShadeInput scaleIn = xformShader.GetInput(TfToken("scale"));
            if (scaleIn) {
                GfVec2f s(1.0f, 1.0f);
                if (scaleIn.Get(&s)) {
                    xform.scale = glm::vec2(s[0], s[1]);
                }
            }
            UsdShadeInput transIn = xformShader.GetInput(TfToken("translation"));
            if (transIn) {
                GfVec2f t(0.0f, 0.0f);
                if (transIn.Get(&t)) {
                    xform.translation = glm::vec2(t[0], t[1]);
                }
            }
            UsdShadeInput rotIn = xformShader.GetInput(TfToken("rotation"));
            if (rotIn) {
                float r = 0.0f;
                if (rotIn.Get(&r)) {
                    xform.rotation = r;
                }
            }
        }
        return xform;
    };

    std::unordered_map<std::string, uint32_t> materialCache;
    auto getOrCreateMaterial = [&](const UsdShadeMaterial& usdMat) -> uint32_t {
        if (!usdMat) return 0;
        std::string matPath = usdMat.GetPath().GetString();
        auto it = materialCache.find(matPath);
        if (it != materialCache.end()) {
            return it->second;
        }

        MaterialGPU gpuMat{};
        gpuMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        gpuMat.roughness = 0.5f;
        gpuMat.metallic = 0.0f;
        gpuMat.ior = 1.5f;
        gpuMat.type = MATERIAL_DIFFUSE;

        std::string matName = usdMat.GetPath().GetName();
        std::string primName = usdMat.GetPrim().GetName().GetString();
        std::string lowerMatName = matName;
        std::transform(lowerMatName.begin(), lowerMatName.end(), lowerMatName.begin(), [](unsigned char c) { return std::tolower(c); });
        std::string lowerMatPath = matPath;
        std::transform(lowerMatPath.begin(), lowerMatPath.end(), lowerMatPath.begin(), [](unsigned char c) { return std::tolower(c); });
        std::string lowerPrimName = primName;
        std::transform(lowerPrimName.begin(), lowerPrimName.end(), lowerPrimName.begin(), [](unsigned char c) { return std::tolower(c); });

        TextureTransform2D matXform{};

        UsdShadeShader surfaceShader = usdMat.ComputeSurfaceSource();
        if (surfaceShader) {
            // Check UsdPreviewSurface attributes
            UsdShadeInput diffuseInput = surfaceShader.GetInput(TfToken("diffuseColor"));
            if (!diffuseInput) diffuseInput = surfaceShader.GetInput(TfToken("baseColor"));
            if (diffuseInput) {
                GfVec3f color(0.8f, 0.8f, 0.8f);
                bool hasAuthoredColor = diffuseInput.Get(&color);
                gpuMat.albedo = glm::vec4(color[0], color[1], color[2], 1.0f);

                matXform = getTextureTransformFromInput(diffuseInput);

                std::string texFile = getTextureFileFromInput(diffuseInput);
                std::string lowerTex = texFile;
                std::transform(lowerTex.begin(), lowerTex.end(), lowerTex.begin(), [](unsigned char c) { return std::tolower(c); });

                if (lowerTex.find("anisotropy") != std::string::npos || lowerMatName.find("fiber") != std::string::npos || lowerMatName.find("carbon") != std::string::npos) {
                    // Anisotropy level masks are mistakenly connected as diffuseColor in some Blender USD exports.
                    // Carbon fiber roof has a dark charcoal base albedo.
                    gpuMat.albedo = glm::vec4(0.04f, 0.04f, 0.04f, 1.0f);
                    gpuMat.roughness = 0.35f;
                } else if (!texFile.empty()) {
                    auto resolved = resolveTexturePath(texFile);
                    if (!resolved.empty()) {
                        gpuMat.albedoTex = getOrCreateTexture(resolved, true);
                        if (!hasAuthoredColor) {
                            gpuMat.albedo = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
                        }

                        // Foliage alpha mask mode (ALPHA_MODE_MASK) for leaf cards and botanical cutouts
                        if (lowerMatName.find("leaf") != std::string::npos ||
                            lowerMatName.find("leaves") != std::string::npos ||
                            lowerMatName.find("branch") != std::string::npos ||
                            lowerMatName.find("foliage") != std::string::npos ||
                            lowerMatName.find("plant") != std::string::npos ||
                            lowerTex.find("leaf") != std::string::npos ||
                            lowerTex.find("leaves") != std::string::npos ||
                            lowerTex.find("branch") != std::string::npos ||
                            lowerTex.find("foliage") != std::string::npos) {
                            gpuMat.alphaMode = ALPHA_MODE_MASK;
                            gpuMat.alphaCutoff = 0.5f;
                        }
                    }
                }
            }

            UsdShadeInput metallicInput = surfaceShader.GetInput(TfToken("metallic"));
            if (metallicInput) {
                float metallic = 0.0f;
                metallicInput.Get(&metallic);
                gpuMat.metallic = metallic;
                if (gpuMat.metallic > 0.5f) {
                    gpuMat.type = MATERIAL_METALLIC;
                }
            }

            UsdShadeInput roughnessInput = surfaceShader.GetInput(TfToken("roughness"));
            if (roughnessInput) {
                float roughness = 0.5f;
                roughnessInput.Get(&roughness);
                gpuMat.roughness = roughness;
            }

            // Metallic / Roughness textures
            std::string roughFile = roughnessInput ? getTextureFileFromInput(roughnessInput) : "";
            std::string metalFile = metallicInput ? getTextureFileFromInput(metallicInput) : "";
            if (!roughFile.empty() || !metalFile.empty()) {
                auto resolvedRough = resolveTexturePath(roughFile);
                auto resolvedMetal = resolveTexturePath(metalFile);
                gpuMat.mrTex = getOrCreateMrTexture(resolvedRough, resolvedMetal, gpuMat.roughness, gpuMat.metallic);
            }

            UsdShadeInput normalInput = surfaceShader.GetInput(TfToken("normal"));
            if (normalInput) {
                if (matXform.scale == glm::vec2(1.0f, 1.0f)) {
                    matXform = getTextureTransformFromInput(normalInput);
                }
                std::string normFile = getTextureFileFromInput(normalInput);
                if (!normFile.empty()) {
                    auto resolved = resolveTexturePath(normFile);
                    if (!resolved.empty()) {
                        gpuMat.normalTex = getOrCreateTexture(resolved, false);
                    }
                }
            }

            UsdShadeInput iorInput = surfaceShader.GetInput(TfToken("ior"));
            if (iorInput) {
                float ior = 1.5f;
                iorInput.Get(&ior);
                gpuMat.ior = ior;
            }

            UsdShadeInput opacityInput = surfaceShader.GetInput(TfToken("opacity"));
            if (opacityInput) {
                float opacity = 1.0f;
                opacityInput.Get(&opacity);
                if (opacity < 0.95f) {
                    gpuMat.transmission = 1.0f - opacity;
                    gpuMat.type = MATERIAL_DIELECTRIC;
                }
            }

            UsdShadeInput opacityThresholdInput = surfaceShader.GetInput(TfToken("opacityThreshold"));
            if (opacityThresholdInput) {
                float ot = 0.0f;
                opacityThresholdInput.Get(&ot);
                if (ot > 0.0f) {
                    gpuMat.alphaMode = ALPHA_MODE_MASK;
                    gpuMat.alphaCutoff = ot;
                }
            }

            // Glass material heuristic (name-based, tag-based, or low roughness dielectric)
            bool isGlass = (lowerMatName.find("glass") != std::string::npos ||
                            primName.find("glass") != std::string::npos ||
                            lowerMatName.find("window") != std::string::npos ||
                            lowerMatName.find("windshield") != std::string::npos ||
                            (lowerMatName.rfind("g4", 0) == 0) ||
                            (lowerMatName.size() == 2 && lowerMatName[0] == 'g' && std::isdigit(lowerMatName[1])) ||
                            (gpuMat.roughness <= 0.05f && gpuMat.metallic == 0.0f && gpuMat.ior >= 1.4f && (lowerMatName[0] == 'g' || lowerMatName[0] == 'w')));

            if (isGlass) {
                gpuMat.type = MATERIAL_DIELECTRIC;
                gpuMat.transmission = 1.0f;
                gpuMat.ior = 1.5f;
                gpuMat.roughness = 0.0f;
                gpuMat.thickness = 0.0f; // Explicitly thin-walled transmission
                // Preserve color tint for colored glass (e.g. taillights, turn signals), default clear to white
                if (std::abs(gpuMat.albedo.r - 0.8f) < 0.05f && std::abs(gpuMat.albedo.g - 0.8f) < 0.05f && std::abs(gpuMat.albedo.b - 0.8f) < 0.05f) {
                    gpuMat.albedo = glm::vec4(1.0f, 1.0f, 1.0f, 1.0f);
                }
            }

            UsdShadeInput clearcoatInput = surfaceShader.GetInput(TfToken("clearcoat"));
            if (clearcoatInput) {
                float cc = 0.0f;
                clearcoatInput.Get(&cc);
                gpuMat.clearcoat = std::clamp(cc, 0.0f, 1.0f);
            }

            UsdShadeInput clearcoatRoughnessInput = surfaceShader.GetInput(TfToken("clearcoatRoughness"));
            if (clearcoatRoughnessInput) {
                float ccr = 0.0f;
                clearcoatRoughnessInput.Get(&ccr);
                gpuMat.clearcoatRoughness = std::clamp(ccr, 0.04f, 1.0f);
            }

            UsdShadeInput emissiveInput = surfaceShader.GetInput(TfToken("emissiveColor"));
            if (emissiveInput) {
                GfVec3f emission(0.0f, 0.0f, 0.0f);
                emissiveInput.Get(&emission);
                gpuMat.emissive = glm::vec4(emission[0], emission[1], emission[2], 1.0f);
                if (glm::length(glm::vec3(gpuMat.emissive)) > 1e-3f) {
                    gpuMat.type = MATERIAL_EMISSIVE;
                }
                std::string emissiveFile = getTextureFileFromInput(emissiveInput);
                if (!emissiveFile.empty()) {
                    auto resolved = resolveTexturePath(emissiveFile);
                    if (!resolved.empty()) {
                        gpuMat.emissiveTex = getOrCreateTexture(resolved, true);
                    }
                }
            }

            // Parse thin-walled diffuse transmission from USD shader inputs
            UsdShadeInput diffTransInput = surfaceShader.GetInput(TfToken("diffuseTransmission"));
            if (!diffTransInput) {
                diffTransInput = surfaceShader.GetInput(TfToken("diffuse_transmission"));
            }
            if (diffTransInput) {
                float dt = 0.0f;
                diffTransInput.Get(&dt);
                gpuMat.diffuseTransmission = std::clamp(dt, 0.0f, 1.0f);
            }

            UsdShadeInput diffTransColorInput = surfaceShader.GetInput(TfToken("diffuseTransmissionColor"));
            if (diffTransColorInput) {
                GfVec3f dtc(1.0f, 1.0f, 1.0f);
                diffTransColorInput.Get(&dtc);
                // When diffuseTransmissionColor is provided, modulate diffuseTransmission
                if (gpuMat.diffuseTransmission <= 0.001f) {
                    gpuMat.diffuseTransmission = std::clamp((dtc[0] + dtc[1] + dtc[2]) / 3.0f, 0.0f, 1.0f);
                }
            }
        }

        // Botanical & foliage heuristics for thin-walled forward transmission
        bool isFoliage = (lowerMatName.find("leaf") != std::string::npos ||
                          lowerMatName.find("leaves") != std::string::npos ||
                          lowerMatName.find("foliage") != std::string::npos ||
                          lowerMatName.find("branch") != std::string::npos ||
                          lowerMatName.find("flora") != std::string::npos ||
                          lowerMatName.find("needle") != std::string::npos ||
                          lowerMatName.find("plant") != std::string::npos ||
                          lowerMatPath.find("leaf") != std::string::npos ||
                          lowerMatPath.find("branch") != std::string::npos ||
                          lowerPrimName.find("leaf") != std::string::npos ||
                          lowerPrimName.find("branch") != std::string::npos);

        if (isFoliage) {
            if (gpuMat.diffuseTransmission <= 0.001f) {
                gpuMat.diffuseTransmission = 0.40f; // Physical thin-walled forward transmission for leaves
            }
            // For branch leaf cards with textures, enforce ALPHA_MODE_MASK
            if (gpuMat.alphaMode == ALPHA_MODE_OPAQUE && (gpuMat.albedoTex != 0 || gpuMat.transmissionTex != 0)) {
                gpuMat.alphaMode = ALPHA_MODE_MASK;
                gpuMat.alphaCutoff = 0.5f;
            }
        }

        // Foliage and bark heuristics for untextured botanical materials (e.g. Botaniq assets without exported shader networks)
        if (gpuMat.albedoTex == 0 && gpuMat.type == MATERIAL_DIFFUSE) {
            if (lowerMatName.find("leaf") != std::string::npos || lowerMatName.find("leaves") != std::string::npos || lowerMatName.find("foliage") != std::string::npos) {
                if (lowerMatName.find("autumn") != std::string::npos || lowerMatName.find("orange") != std::string::npos || lowerMatName.find("yellow") != std::string::npos) {
                    gpuMat.albedo = glm::vec4(0.82f, 0.48f, 0.12f, 1.0f); // Warm autumn foliage
                } else {
                    gpuMat.albedo = glm::vec4(0.12f, 0.28f, 0.08f, 1.0f); // Lush summer green foliage
                }
                gpuMat.roughness = 0.65f;
            } else if (lowerMatName.find("bark") != std::string::npos || lowerMatName.find("trunk") != std::string::npos) {
                if (lowerMatName.find("populus") != std::string::npos || lowerMatName.find("birch") != std::string::npos) {
                    gpuMat.albedo = glm::vec4(0.48f, 0.45f, 0.40f, 1.0f); // Light birch/aspen bark
                } else {
                    gpuMat.albedo = glm::vec4(0.16f, 0.12f, 0.08f, 1.0f); // Dark oak bark
                }
                gpuMat.roughness = 0.85f;
            }
        }

        // Procedural Water & Terrain auto-tagging
        auto isSpecificWater = [](const std::string& str) {
            if (str.empty()) return false;
            // Exclude seabed/underwater terrain
            if (str.find("underwater") != std::string::npos) return false;
            return (str.find("water") != std::string::npos ||
                    str.find("ocean") != std::string::npos ||
                    str.find("lake") != std::string::npos ||
                    str.find("sea") != std::string::npos ||
                    str.find("river") != std::string::npos);
        };

        bool isWaterKeyword = isSpecificWater(lowerMatName) ||
                              isSpecificWater(lowerMatPath) ||
                              isSpecificWater(lowerPrimName);

        bool isTerrainKeyword = (lowerMatName.find("terrain") != std::string::npos ||
                                 lowerMatName.find("underwater") != std::string::npos || // Seabed is terrain
                                 lowerMatName.find("landscape") != std::string::npos ||
                                 lowerMatName.find("ground") != std::string::npos ||
                                 lowerMatName.find("rock") != std::string::npos ||
                                 lowerMatName.find("cliff") != std::string::npos ||
                                 lowerMatName.find("sand") != std::string::npos ||
                                 lowerMatName.find("seabed") != std::string::npos ||
                                 lowerMatPath.find("terrain") != std::string::npos ||
                                 lowerMatPath.find("underwater") != std::string::npos ||
                                 lowerPrimName.find("terrain") != std::string::npos);

        if (isWaterKeyword) {
            gpuMat.type = MATERIAL_DIELECTRIC | MATERIAL_FLAG_PROCEDURAL_WATER;
            gpuMat.transmission = 1.0f;
            gpuMat.ior = 1.333f;
            gpuMat.roughness = 0.02f;
            if (gpuMat.thickness <= 0.001f) {
                gpuMat.thickness = 1.0f; // Enable volumetric Beer-Lambert absorption
            }
            if (gpuMat.attenuationColor.w <= 0.0f) {
                // Natural water attenuation: absorbs red exponentially, preserves deep cyan/blue
                gpuMat.attenuationColor = glm::vec4(0.3f, 0.7f, 0.9f, 4.0f);
            }
        } else if (isTerrainKeyword) {
            gpuMat.type |= MATERIAL_FLAG_PROCEDURAL_TERRAIN;
        }

        uint32_t newId = static_cast<uint32_t>(data.materials.size());
        data.materials.push_back(gpuMat);
        materialTransforms.push_back(matXform);
        materialCache[matPath] = newId;
        return newId;
    };

    std::unordered_map<uint32_t, uint32_t> colorMaterialCache;
    auto getOrCreateColorMaterial = [&](const GfVec3f& c) -> uint32_t {
        uint32_t r = static_cast<uint32_t>(std::clamp(c[0], 0.0f, 1.0f) * 255.0f);
        uint32_t g = static_cast<uint32_t>(std::clamp(c[1], 0.0f, 1.0f) * 255.0f);
        uint32_t b = static_cast<uint32_t>(std::clamp(c[2], 0.0f, 1.0f) * 255.0f);
        uint32_t key = (r << 16) | (g << 8) | b;
        auto it = colorMaterialCache.find(key);
        if (it != colorMaterialCache.end()) return it->second;

        MaterialGPU gpuMat{};
        gpuMat.albedo = glm::vec4(c[0], c[1], c[2], 1.0f);
        gpuMat.roughness = 0.5f;
        gpuMat.metallic = 0.0f;
        gpuMat.ior = 1.5f;
        gpuMat.type = MATERIAL_DIFFUSE;
        uint32_t newId = static_cast<uint32_t>(data.materials.size());
        data.materials.push_back(gpuMat);
        materialTransforms.push_back(TextureTransform2D{});
        colorMaterialCache[key] = newId;
        return newId;
    };

    if (data.materials.empty()) {
        MaterialGPU defaultMat{};
        defaultMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        defaultMat.roughness = 0.5f;
        defaultMat.metallic = 0.0f;
        defaultMat.type = MATERIAL_DIFFUSE;
        data.materials.push_back(defaultMat);
        materialTransforms.push_back(TextureTransform2D{});
    }

    // Determine initial evaluation time code
    UsdTimeCode evalTime = UsdTimeCode::Default();
    if (stage->HasAuthoredTimeCodeRange()) {
        evalTime = UsdTimeCode(stage->GetStartTimeCode());
    }

    // 3. Scan for PointInstancers and their Prototype targets
    UsdGeomXformCache xformCache(evalTime);
    std::vector<UsdGeomPointInstancer> pointInstancers;
    std::vector<SdfPath> allPrototypeTargets;

    for (const UsdPrim& prim : stage->Traverse(UsdTraverseInstanceProxies())) {
        if (prim.IsA<UsdGeomPointInstancer>()) {
            UsdGeomPointInstancer inst(prim);
            pointInstancers.push_back(inst);
            SdfPathVector targets;
            inst.GetPrototypesRel().GetTargets(&targets);
            for (const auto& tgt : targets) {
                allPrototypeTargets.push_back(tgt);
            }
        }
    }

    // 4. Traverse Stage Prims: Regular Geometry & Lights
    bool hasDomeLight = false;
    for (const UsdPrim& prim : stage->Traverse(UsdTraverseInstanceProxies())) {
        // --- Process Meshes ---
        if (prim.IsA<UsdGeomMesh>()) {
            std::string primPathStr = prim.GetPath().GetString();
            std::string lowerPrimPath = primPathStr;
            std::transform(lowerPrimPath.begin(), lowerPrimPath.end(), lowerPrimPath.begin(),
                           [](unsigned char c) { return std::tolower(c); });

            if (options.stripStudioBackdrop &&
                (lowerPrimPath.find("cyclorama") != std::string::npos ||
                 lowerPrimPath.find("backdrop") != std::string::npos ||
                 lowerPrimPath.find("studiofloor") != std::string::npos ||
                 lowerPrimPath.find("studio_floor") != std::string::npos)) {
                Logger::info("UsdLoader: Stripped studio backdrop mesh '{}' for grounded HDRI dome.", primPathStr);
                continue;
            }


            // If this mesh is part of any PointInstancer prototype hierarchy, skip it here
            bool isPrototypePrim = false;
            for (const auto& tgt : allPrototypeTargets) {
                if (prim.GetPath().HasPrefix(tgt)) {
                    isPrototypePrim = true;
                    break;
                }
            }
            if (isPrototypePrim) {
                continue;
            }

            UsdGeomMesh mesh(prim);
            GfMatrix4d usdWorldMat = xformCache.GetLocalToWorldTransform(prim);
            glm::mat4 primWorldMat = gfToGlmMatrix(usdWorldMat);
            glm::mat4 M = stageTransform * primWorldMat;
            glm::mat3 normalMatrix = glm::transpose(glm::inverse(glm::mat3(M)));

            // Extract geometry points
            VtArray<GfVec3f> points;
            mesh.GetPointsAttr().Get(&points, evalTime);
            if (points.empty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetPointsAttr().Get(&points, UsdTimeCode::Default());
            }
            if (points.empty()) continue;

            VtArray<int> faceVertexCounts;
            mesh.GetFaceVertexCountsAttr().Get(&faceVertexCounts, evalTime);
            if (faceVertexCounts.empty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetFaceVertexCountsAttr().Get(&faceVertexCounts, UsdTimeCode::Default());
            }
            VtArray<int> faceVertexIndices;
            mesh.GetFaceVertexIndicesAttr().Get(&faceVertexIndices, evalTime);
            if (faceVertexIndices.empty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetFaceVertexIndicesAttr().Get(&faceVertexIndices, UsdTimeCode::Default());
            }
            if (faceVertexCounts.empty() || faceVertexIndices.empty()) continue;

            // Extract normals
            VtArray<GfVec3f> normals;
            mesh.GetNormalsAttr().Get(&normals, evalTime);
            if (normals.empty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetNormalsAttr().Get(&normals, UsdTimeCode::Default());
            }
            TfToken normInterp = mesh.GetNormalsInterpolation();
            TfToken orientation = UsdGeomTokens->rightHanded;
            mesh.GetOrientationAttr().Get(&orientation, evalTime);
            if (orientation.IsEmpty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetOrientationAttr().Get(&orientation, UsdTimeCode::Default());
            }
            bool isLeftHanded = (orientation == UsdGeomTokens->leftHanded);

            // Extract UV coordinates
            VtArray<GfVec2f> uvs;
            TfToken uvInterp = UsdGeomTokens->constant;
            UsdGeomPrimvarsAPI primvarsAPI(mesh);
            UsdGeomPrimvar stPrimvar = primvarsAPI.GetPrimvar(TfToken("st"));
            if (!stPrimvar) stPrimvar = primvarsAPI.GetPrimvar(TfToken("uv"));
            if (!stPrimvar) stPrimvar = primvarsAPI.GetPrimvar(TfToken("UVMap"));
            if (stPrimvar) {
                stPrimvar.ComputeFlattened(&uvs, evalTime);
                if (uvs.empty() && evalTime != UsdTimeCode::Default()) {
                    stPrimvar.ComputeFlattened(&uvs, UsdTimeCode::Default());
                }
                uvInterp = stPrimvar.GetInterpolation();
            }

            // Extract Material Binding or displayColor
            uint32_t defaultMatId = 0;
            UsdShadeMaterialBindingAPI bindingAPI(prim);
            UsdShadeMaterial boundMat = bindingAPI.ComputeBoundMaterial();
            if (boundMat) {
                defaultMatId = getOrCreateMaterial(boundMat);
            } else {
                // If mesh has no bound material, check for a matching Material_001 on the stage
                UsdPrim mat001 = stage->GetPrimAtPath(SdfPath("/root/_materials/Material_001"));
                if (mat001 && mat001.IsA<UsdShadeMaterial>()) {
                    boundMat = UsdShadeMaterial(mat001);
                    defaultMatId = getOrCreateMaterial(boundMat);
                }
            }

            UsdGeomPrimvar dispColorPrim = primvarsAPI.GetPrimvar(TfToken("displayColor"));
            VtArray<GfVec3f> dispColors;
            TfToken dispColorInterp = UsdGeomTokens->constant;
            if (dispColorPrim) {
                dispColorPrim.Get(&dispColors, evalTime);
                if (dispColors.empty() && evalTime != UsdTimeCode::Default()) {
                    dispColorPrim.Get(&dispColors, UsdTimeCode::Default());
                }
                dispColorInterp = dispColorPrim.GetInterpolation();
            }
            if (!boundMat && !dispColors.empty()) {
                if (dispColorInterp == UsdGeomTokens->constant || dispColors.size() == 1) {
                    defaultMatId = getOrCreateColorMaterial(dispColors[0]);
                }
            }

            // Check for per-face GeomSubsets
            std::vector<uint32_t> faceMaterials(faceVertexCounts.size(), defaultMatId);
            std::vector<UsdGeomSubset> subsets = UsdGeomSubset::GetAllGeomSubsets(mesh);
            for (const auto& subset : subsets) {
                UsdShadeMaterialBindingAPI subBinding(subset.GetPrim());
                UsdShadeMaterial subMat = subBinding.ComputeBoundMaterial();
                if (subMat) {
                    uint32_t subMatId = getOrCreateMaterial(subMat);
                    VtIntArray subIndices;
                    subset.GetIndicesAttr().Get(&subIndices, evalTime);
                    if (subIndices.empty() && evalTime != UsdTimeCode::Default()) {
                        subset.GetIndicesAttr().Get(&subIndices, UsdTimeCode::Default());
                    }
                    for (int fIdx : subIndices) {
                        if (fIdx >= 0 && static_cast<size_t>(fIdx) < faceMaterials.size()) {
                            faceMaterials[fIdx] = subMatId;
                        }
                    }
                }
            }

            // Polygon Triangulation & Vertex Assembly
            size_t meshTris = 0;
            for (int count : faceVertexCounts) {
                if (count >= 3) meshTris += static_cast<size_t>(count - 2);
            }
            if (meshTris > 0) {
                size_t needed = data.triangles.size() + meshTris;
                if (needed > data.triangles.capacity()) {
                    data.triangles.reserve(std::max(needed, data.triangles.capacity() * 2));
                }
            }
            size_t indexOffset = 0;
            for (size_t f = 0; f < faceVertexCounts.size(); ++f) {
                int count = faceVertexCounts[f];
                if (count < 3) {
                    indexOffset += count;
                    continue;
                }

                uint32_t faceMatId = faceMaterials[f];
                if (!boundMat && subsets.empty() && !dispColors.empty() && dispColorInterp == UsdGeomTokens->uniform && f < dispColors.size()) {
                    faceMatId = getOrCreateColorMaterial(dispColors[f]);
                }

                auto getVertex = [&](int localIdx) -> Vertex {
                    int globalIdx = faceVertexIndices[indexOffset + localIdx];
                    Vertex v{};

                    // Position
                    GfVec3f p = points[globalIdx];
                    v.position = glm::vec4(p[0], p[1], p[2], 0.0f);

                    // Normal
                    glm::vec3 n(0.0f, 0.0f, 0.0f);
                    if (!normals.empty()) {
                        if (normInterp == UsdGeomTokens->uniform && f < normals.size()) {
                            GfVec3f usdNorm = normals[f];
                            n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                        } else if ((normInterp == UsdGeomTokens->vertex || normInterp == UsdGeomTokens->varying) && globalIdx < static_cast<int>(normals.size())) {
                            GfVec3f usdNorm = normals[globalIdx];
                            n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                        } else if (normInterp == UsdGeomTokens->faceVarying && (indexOffset + localIdx) < normals.size()) {
                            GfVec3f usdNorm = normals[indexOffset + localIdx];
                            n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                        }
                    }
                    v.normal = glm::vec4(n, 0.0f);

                    // UV
                    glm::vec2 uv(0.0f);
                    if (!uvs.empty()) {
                        if ((uvInterp == UsdGeomTokens->vertex || uvInterp == UsdGeomTokens->varying) && globalIdx < static_cast<int>(uvs.size())) {
                            uv = glm::vec2(uvs[globalIdx][0], uvs[globalIdx][1]);
                        } else if (uvInterp == UsdGeomTokens->faceVarying && (indexOffset + localIdx) < uvs.size()) {
                            uv = glm::vec2(uvs[indexOffset + localIdx][0], uvs[indexOffset + localIdx][1]);
                        }
                    }
                    if (faceMatId < materialTransforms.size()) {
                        const auto& xf = materialTransforms[faceMatId];
                        uv = uv * xf.scale;
                        if (xf.rotation != 0.0f) {
                            float rad = glm::radians(xf.rotation);
                            float cosR = std::cos(rad);
                            float sinR = std::sin(rad);
                            uv = glm::vec2(uv.x * cosR - uv.y * sinR, uv.x * sinR + uv.y * cosR);
                        }
                        uv = uv + xf.translation;
                    }
                    v.position.w = uv.x;
                    v.normal.w = 1.0f - uv.y;
                    v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);

                    return v;
                };

                // Fan triangulation: (0, i, i + 1) for CCW rightHanded, (0, i + 1, i) for CW leftHanded
                for (int i = 1; i < count - 1; ++i) {
                    int idx1 = isLeftHanded ? (i + 1) : i;
                    int idx2 = isLeftHanded ? i : (i + 1);
                    Vertex v0 = getVertex(0);
                    Vertex v1 = getVertex(idx1);
                    Vertex v2 = getVertex(idx2);

                    TriangleGPU tri{};
                    glm::vec4 p0 = M * glm::vec4(glm::vec3(v0.position), 1.0f);
                    glm::vec4 p1 = M * glm::vec4(glm::vec3(v1.position), 1.0f);
                    glm::vec4 p2 = M * glm::vec4(glm::vec3(v2.position), 1.0f);

                    tri.v0.position = glm::vec4(glm::vec3(p0), v0.position.w);
                    tri.v1.position = glm::vec4(glm::vec3(p1), v1.position.w);
                    tri.v2.position = glm::vec4(glm::vec3(p2), v2.position.w);

                    glm::vec3 p0_3 = glm::vec3(p0);
                    glm::vec3 p1_3 = glm::vec3(p1);
                    glm::vec3 p2_3 = glm::vec3(p2);
                    glm::vec3 geoNormal = glm::cross(p1_3 - p0_3, p2_3 - p0_3);
                    if (glm::length(geoNormal) > 1e-7f) {
                        geoNormal = glm::normalize(geoNormal);
                    } else {
                        geoNormal = glm::vec3(0.0f, 1.0f, 0.0f);
                    }

                    glm::vec3 n0 = glm::vec3(v0.normal);
                    glm::vec3 n1 = glm::vec3(v1.normal);
                    glm::vec3 n2 = glm::vec3(v2.normal);
                    tri.v0.normal = glm::vec4(glm::length(n0) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n0), v0.normal.w);
                    tri.v1.normal = glm::vec4(glm::length(n1) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n1), v1.normal.w);
                    tri.v2.normal = glm::vec4(glm::length(n2) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n2), v2.normal.w);

                    // Compute tangents
                    glm::vec3 e1 = p1_3 - p0_3;
                    glm::vec3 e2 = p2_3 - p0_3;
                    glm::vec2 uv0(v0.position.w, v0.normal.w);
                    glm::vec2 uv1(v1.position.w, v1.normal.w);
                    glm::vec2 uv2(v2.position.w, v2.normal.w);
                    glm::vec2 duv1 = uv1 - uv0;
                    glm::vec2 duv2 = uv2 - uv0;
                    float det = duv1.x * duv2.y - duv2.x * duv1.y;
                    glm::vec3 tanDir;
                    if (std::abs(det) > 1e-6f) {
                        tanDir = glm::normalize((e1 * duv2.y - e2 * duv1.y) / det);
                    } else {
                        glm::vec3 up = std::abs(geoNormal.z) < 0.999f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                        tanDir = glm::normalize(glm::cross(up, geoNormal));
                    }
                    tri.v0.tangent = glm::vec4(tanDir, 1.0f);
                    tri.v1.tangent = glm::vec4(tanDir, 1.0f);
                    tri.v2.tangent = glm::vec4(tanDir, 1.0f);

                    tri.materialId = faceMatId;
                    data.triangles.push_back(tri);
                }

                indexOffset += count;
            }
        }
        // --- Process Lights (UsdLux) ---
        else if (prim.IsA<UsdLuxDomeLight>()) {
            hasDomeLight = true;
            data.hasDomeLight = true;
            UsdLuxDomeLight dome(prim);
            Logger::info("UsdLoader: Detected UsdLuxDomeLight at '{}'", prim.GetPath().GetString());

            SdfAssetPath texAsset;
            dome.GetTextureFileAttr().Get(&texAsset, evalTime);
            if (texAsset.GetAssetPath().empty() && evalTime != UsdTimeCode::Default()) {
                dome.GetTextureFileAttr().Get(&texAsset, UsdTimeCode::Default());
            }

            std::string rawPath = texAsset.GetAssetPath();
            if (!rawPath.empty()) {
                auto resolved = resolveTexturePath(rawPath);
                if (!resolved.empty() && std::filesystem::exists(resolved)) {
                    data.domeLightHdriPath = resolved.string();
                    Logger::info("UsdLoader: Resolved UsdLuxDomeLight HDRI texture: '{}'", data.domeLightHdriPath);
                } else {
                    Logger::warn("UsdLoader: DomeLight texture '{}' could not be resolved", rawPath);
                }
            }

            GfVec3f domeColor(1.0f, 1.0f, 1.0f);
            dome.GetColorAttr().Get(&domeColor, evalTime);
            data.domeLightColor = glm::vec3(domeColor[0], domeColor[1], domeColor[2]);

            float intensity = 1.0f;
            dome.GetIntensityAttr().Get(&intensity);
            float exposure = 0.0f;
            dome.GetExposureAttr().Get(&exposure);
            data.domeLightIntensity = intensity * std::pow(2.0f, exposure);
        }
        else if (prim.IsA<UsdLuxRectLight>() || prim.IsA<UsdLuxDiskLight>() ||
                 prim.IsA<UsdLuxSphereLight>() || prim.IsA<UsdLuxDistantLight>()) {
            if (options.stripStudioBackdrop) {
                std::string lightPathStr = prim.GetPath().GetString();
                std::string lowerLightPath = lightPathStr;
                std::transform(lowerLightPath.begin(), lowerLightPath.end(), lowerLightPath.begin(),
                               [](unsigned char c) { return std::tolower(c); });
                if (lowerLightPath.find("softbox") != std::string::npos) {
                    Logger::info("UsdLoader: Stripped studio softbox light '{}' for grounded HDRI dome.", lightPathStr);
                    continue;
                }
            }
            GfMatrix4d usdWorldMat = xformCache.GetLocalToWorldTransform(prim);
            glm::mat4 M = stageTransform * gfToGlmMatrix(usdWorldMat);
            glm::vec3 pos = glm::vec3(M[3]);

            LightGPU gpuLight{};
            GfVec3f color(1.0f, 1.0f, 1.0f);
            float intensity = 1.0f;
            float exposure = 0.0f;

            float fluxScale = intensity * std::pow(2.0f, exposure);

            if (prim.IsA<UsdLuxRectLight>()) {
                UsdLuxRectLight rl(prim);
                rl.GetColorAttr().Get(&color);
                rl.GetIntensityAttr().Get(&intensity);
                rl.GetExposureAttr().Get(&exposure);
                float width = 1.0f, height = 1.0f;
                rl.GetWidthAttr().Get(&width);
                rl.GetHeightAttr().Get(&height);

                glm::vec3 uVec = glm::vec3(M[0]) * width;
                glm::vec3 vVec = glm::vec3(M[1]) * height;
                glm::vec3 corner = pos - 0.5f * (uVec + vVec);
                float area = glm::length(glm::cross(uVec, vVec));

                gpuLight.position = glm::vec4(corner, LIGHT_AREA_QUAD);
                gpuLight.u = glm::vec4(uVec, 0.0f);
                gpuLight.v = glm::vec4(vVec, 0.0f);
                gpuLight.normal = glm::vec4(-glm::normalize(glm::vec3(M[2])), 0.0f);
                fluxScale = intensity * std::pow(2.0f, exposure);
                gpuLight.emission = glm::vec4(color[0] * fluxScale, color[1] * fluxScale, color[2] * fluxScale, area);
                data.lights.push_back(gpuLight);
            } else if (prim.IsA<UsdLuxDistantLight>()) {
                UsdLuxDistantLight dl(prim);
                dl.GetColorAttr().Get(&color);
                dl.GetIntensityAttr().Get(&intensity);
                dl.GetExposureAttr().Get(&exposure);

                glm::vec3 dirToLight = glm::normalize(glm::vec3(M[2]));
                gpuLight.position = glm::vec4(pos, LIGHT_DIRECTIONAL);
                gpuLight.normal = glm::vec4(dirToLight, 0.0f);
                fluxScale = intensity * std::pow(2.0f, exposure);
                gpuLight.emission = glm::vec4(color[0] * fluxScale, color[1] * fluxScale, color[2] * fluxScale, 1.0f);
                data.lights.push_back(gpuLight);
            } else if (prim.IsA<UsdLuxDiskLight>()) {
                UsdLuxDiskLight dkl(prim);
                dkl.GetColorAttr().Get(&color);
                dkl.GetIntensityAttr().Get(&intensity);
                dkl.GetExposureAttr().Get(&exposure);
                float radius = 0.5f;
                dkl.GetRadiusAttr().Get(&radius);
                radius = std::max(radius, 1e-3f);
                fluxScale = intensity * std::pow(2.0f, exposure);

                MaterialGPU emMat{};
                emMat.albedo = glm::vec4(color[0], color[1], color[2], 1.0f);
                emMat.emissive = glm::vec4(color[0] * fluxScale, color[1] * fluxScale, color[2] * fluxScale, 1.0f);
                emMat.roughness = 1.0f;
                emMat.type = MATERIAL_EMISSIVE;
                uint32_t matId = static_cast<uint32_t>(data.materials.size());
                data.materials.push_back(emMat);

                constexpr int kSegments = 16;
                constexpr float kTwoPi = 6.28318530718f;
                const float rPoly = radius * std::sqrt(kTwoPi / (static_cast<float>(kSegments) * std::sin(kTwoPi / static_cast<float>(kSegments))));
                const bool flipWinding = (glm::determinant(glm::mat3(M)) < 0.0f);
                const glm::vec3 worldN = glm::normalize(glm::mat3(glm::transpose(glm::inverse(M))) * glm::vec3(0.0f, 0.0f, -1.0f));
                const glm::vec3 worldT = glm::normalize(glm::vec3(M[0]));

                auto makeVert = [&](const glm::vec3& localP, const glm::vec2& uv) {
                    Vertex v{};
                    glm::vec3 wp = glm::vec3(M * glm::vec4(localP, 1.0f));
                    v.position = glm::vec4(wp, uv.x);
                    v.normal = glm::vec4(worldN, uv.y);
                    v.tangent = glm::vec4(worldT, 1.0f);
                    return v;
                };

                Vertex centerV = makeVert(glm::vec3(0.0f), glm::vec2(0.5f));
                for (int s = 0; s < kSegments; ++s) {
                    float a0 = kTwoPi * static_cast<float>(s) / static_cast<float>(kSegments);
                    float a1 = kTwoPi * static_cast<float>(s + 1) / static_cast<float>(kSegments);
                    glm::vec3 lp0(rPoly * std::cos(a0), rPoly * std::sin(a0), 0.0f);
                    glm::vec3 lp1(rPoly * std::cos(a1), rPoly * std::sin(a1), 0.0f);
                    Vertex vA = makeVert(lp1, glm::vec2(0.5f + 0.5f * std::cos(a1), 0.5f + 0.5f * std::sin(a1)));
                    Vertex vB = makeVert(lp0, glm::vec2(0.5f + 0.5f * std::cos(a0), 0.5f + 0.5f * std::sin(a0)));
                    TriangleGPU tri{};
                    tri.v0 = centerV;
                    tri.v1 = flipWinding ? vB : vA;
                    tri.v2 = flipWinding ? vA : vB;
                    tri.materialId = matId;
                    data.triangles.push_back(tri);
                }
            } else if (prim.IsA<UsdLuxSphereLight>()) {
                UsdLuxSphereLight spl(prim);
                spl.GetColorAttr().Get(&color);
                spl.GetIntensityAttr().Get(&intensity);
                spl.GetExposureAttr().Get(&exposure);
                float radius = 0.5f;
                spl.GetRadiusAttr().Get(&radius);
                bool treatAsPoint = false;
                spl.GetTreatAsPointAttr().Get(&treatAsPoint);
                float effRadius = (treatAsPoint || radius < 1e-3f) ? 0.02f : radius;
                fluxScale = intensity * std::pow(2.0f, exposure);
                if (!treatAsPoint && radius > 0.0f && radius < 1e-3f) {
                    float ratio = radius / effRadius;
                    fluxScale *= (ratio * ratio);
                }

                MaterialGPU emMat{};
                emMat.albedo = glm::vec4(color[0], color[1], color[2], 1.0f);
                emMat.emissive = glm::vec4(color[0] * fluxScale, color[1] * fluxScale, color[2] * fluxScale, 1.0f);
                emMat.roughness = 1.0f;
                emMat.type = MATERIAL_EMISSIVE;
                uint32_t matId = static_cast<uint32_t>(data.materials.size());
                data.materials.push_back(emMat);

                const float phi = 0.5f * (1.0f + std::sqrt(5.0f));
                const float invNorm = 1.0f / std::sqrt(1.0f + phi * phi);
                const float a = invNorm;
                const float b = phi * invNorm;
                const std::array<glm::vec3, 12> unitVerts = {{
                    {-a,  b,  0.0f}, { a,  b,  0.0f}, {-a, -b,  0.0f}, { a, -b,  0.0f},
                    { 0.0f, -a,  b}, { 0.0f,  a,  b}, { 0.0f, -a, -b}, { 0.0f,  a, -b},
                    { b,  0.0f, -a}, { b,  0.0f,  a}, {-b,  0.0f, -a}, {-b,  0.0f,  a}
                }};
                constexpr std::array<std::array<int, 3>, 20> faces = {{
                    {{0, 11, 5}}, {{0, 5, 1}}, {{0, 1, 7}}, {{0, 7, 10}}, {{0, 10, 11}},
                    {{1, 5, 9}}, {{5, 11, 4}}, {{11, 10, 2}}, {{10, 7, 6}}, {{7, 1, 8}},
                    {{3, 9, 4}}, {{3, 4, 2}}, {{3, 2, 6}}, {{3, 6, 8}}, {{3, 8, 9}},
                    {{4, 9, 5}}, {{2, 4, 11}}, {{6, 2, 10}}, {{8, 6, 7}}, {{9, 8, 1}}
                }};
                float unitArea = 0.0f;
                for (const auto& f : faces) {
                    unitArea += 0.5f * glm::length(glm::cross(unitVerts[f[1]] - unitVerts[f[0]], unitVerts[f[2]] - unitVerts[f[0]]));
                }
                const float rScale = effRadius * std::sqrt((4.0f * 3.14159265359f) / unitArea);
                const bool flipWinding = (glm::determinant(glm::mat3(M)) < 0.0f);
                const glm::mat3 normMat = glm::mat3(glm::transpose(glm::inverse(M)));

                for (const auto& f : faces) {
                    glm::vec3 lp0 = unitVerts[f[0]] * rScale;
                    glm::vec3 lp1 = unitVerts[flipWinding ? f[2] : f[1]] * rScale;
                    glm::vec3 lp2 = unitVerts[flipWinding ? f[1] : f[2]] * rScale;
                    glm::vec3 wp0 = glm::vec3(M * glm::vec4(lp0, 1.0f));
                    glm::vec3 wp1 = glm::vec3(M * glm::vec4(lp1, 1.0f));
                    glm::vec3 wp2 = glm::vec3(M * glm::vec4(lp2, 1.0f));
                    glm::vec3 wn = glm::cross(wp1 - wp0, wp2 - wp0);
                    float wnLen = glm::length(wn);
                    wn = (wnLen > 1e-7f) ? (wn / wnLen) : glm::normalize(normMat * unitVerts[f[0]]);
                    glm::vec3 upRef = (std::abs(wn.y) < 0.99f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                    glm::vec3 wt = glm::normalize(glm::cross(upRef, wn));

                    TriangleGPU tri{};
                    tri.v0.position = glm::vec4(wp0, 0.0f);
                    tri.v0.normal = glm::vec4(wn, 0.0f);
                    tri.v0.tangent = glm::vec4(wt, 1.0f);
                    tri.v1.position = glm::vec4(wp1, 1.0f);
                    tri.v1.normal = glm::vec4(wn, 0.0f);
                    tri.v1.tangent = glm::vec4(wt, 1.0f);
                    tri.v2.position = glm::vec4(wp2, 0.0f);
                    tri.v2.normal = glm::vec4(wn, 1.0f);
                    tri.v2.tangent = glm::vec4(wt, 1.0f);
                    tri.materialId = matId;
                    data.triangles.push_back(tri);
                }
            }
        }
        // --- Process Cameras (UsdGeomCamera) ---
        else if (prim.IsA<UsdGeomCamera>()) {
            if (!data.hasCamera) {
                UsdGeomCamera usdCam(prim);
                GfMatrix4d usdWorldMat = xformCache.GetLocalToWorldTransform(prim);
                glm::mat4 M = stageTransform * gfToGlmMatrix(usdWorldMat);

                glm::vec3 pos = glm::vec3(M[3]);
                // In USD convention, camera looks along -Z with +Y up in local space
                glm::vec3 forward = -glm::normalize(glm::vec3(M[2]));
                glm::vec3 up = glm::normalize(glm::vec3(M[1]));

                GfCamera gfCam = usdCam.GetCamera(evalTime);
                float fov = gfCam.GetFieldOfView(GfCamera::FOVVertical);
                if (fov <= 0.0f || std::isnan(fov)) {
                    fov = 45.0f;
                }

                float focusDistance = gfCam.GetFocusDistance();
                float focalDist = (focusDistance > 0.01f) ? (focusDistance * scaleFactor) : 10.0f;

                data.hasCamera = true;
                data.cameraPosition = pos;
                data.cameraTarget = pos + forward * focalDist;
                data.cameraUp = up;
                data.cameraFov = fov;
                data.focalDistance = focalDist;
                Logger::info("UsdLoader: Authored camera '{}' loaded at pos ({:.2f}, {:.2f}, {:.2f}), forward ({:.2f}, {:.2f}, {:.2f}), fov {:.1f} deg",
                             prim.GetPath().GetString(), pos.x, pos.y, pos.z, forward.x, forward.y, forward.z, fov);
            }
        }
    }

    // 5. Ingest UsdGeomPointInstancer Prims
    struct LocalProtoTriangle {
        Vertex v0;
        Vertex v1;
        Vertex v2;
        uint32_t materialId = 0;
    };

    std::unordered_map<std::string, uint32_t> protoPathToBlas;

    if (!pointInstancers.empty() && !data.triangles.empty() && data.blasRanges.empty()) {
        BlasGeometryRange regRange{};
        regRange.firstTriangle = 0;
        regRange.triangleCount = static_cast<uint32_t>(data.triangles.size());
        regRange.numOpaqueTriangles = regRange.triangleCount;
        data.blasRanges.push_back(regRange);

        SceneInstance regInst{};
        regInst.blasIndex = 0;
        regInst.transform = glm::mat4(1.0f);
        regInst.customIndex = static_cast<uint32_t>(data.instanceData.size());
        data.instances.push_back(regInst);

        InstanceGPU regInstGPU{};
        regInstGPU.firstTriangle = 0;
        regInstGPU.numOpaqueTriangles = regRange.numOpaqueTriangles;
        regInstGPU.materialOffset = 0;
        regInstGPU.flags = 0;
        data.instanceData.push_back(regInstGPU);
    }

    for (const auto& inst : pointInstancers) {
        UsdPrim instPrim = inst.GetPrim();
        GfMatrix4d instWorldMat = xformCache.GetLocalToWorldTransform(instPrim);
        glm::mat4 instWorld = gfToGlmMatrix(instWorldMat);

        // Determine evaluation time for instancer
        UsdTimeCode instEvalTime = evalTime;
        VtVec3fArray testPos;
        inst.GetPositionsAttr().Get(&testPos, instEvalTime);
        if (testPos.empty()) {
            std::vector<double> samples;
            if (inst.GetPositionsAttr().GetTimeSamples(&samples) && !samples.empty()) {
                instEvalTime = UsdTimeCode(samples[0]);
            }
        }

        SdfPathVector targets;
        inst.GetPrototypesRel().GetTargets(&targets);
        if (targets.empty()) continue;

        VtIntArray protoIndices;
        inst.GetProtoIndicesAttr().Get(&protoIndices, instEvalTime);
        if (protoIndices.empty() && instEvalTime != UsdTimeCode::Default()) {
            inst.GetProtoIndicesAttr().Get(&protoIndices, UsdTimeCode::Default());
        }
        if (protoIndices.empty()) continue;

        VtArray<GfMatrix4d> xforms;
        bool ok = inst.ComputeInstanceTransformsAtTime(&xforms, instEvalTime, instEvalTime, UsdGeomPointInstancer::IncludeProtoXform);
        if (!ok || xforms.empty()) {
            Logger::warn("UsdLoader: Failed to compute instance transforms for PointInstancer '{}'", instPrim.GetPath().GetString());
            continue;
        }

        // Pre-triangulate all prototype geometries in prototype-root local space
        std::vector<std::vector<LocalProtoTriangle>> prototypeLocalTriangles(targets.size());
        for (size_t t = 0; t < targets.size(); ++t) {
            UsdPrim protoPrim = stage->GetPrimAtPath(targets[t]);
            if (!protoPrim) continue;
            GfMatrix4d protoRootWorld = xformCache.GetLocalToWorldTransform(protoPrim);
            GfMatrix4d protoRootWorldInv = protoRootWorld.GetInverse();

            for (const UsdPrim& childPrim : UsdPrimRange(protoPrim)) {
                if (!childPrim.IsA<UsdGeomMesh>()) continue;
                UsdGeomMesh protoMesh(childPrim);
                GfMatrix4d childWorld = xformCache.GetLocalToWorldTransform(childPrim);
                GfMatrix4d meshLocalToProtoGf = childWorld * protoRootWorldInv;
                glm::mat4 meshLocalToProto = gfToGlmMatrix(meshLocalToProtoGf);
                glm::mat3 protoNormalMatrix = glm::transpose(glm::inverse(glm::mat3(meshLocalToProto)));

                VtArray<GfVec3f> pts;
                protoMesh.GetPointsAttr().Get(&pts, instEvalTime);
                if (pts.empty() && instEvalTime != UsdTimeCode::Default()) {
                    protoMesh.GetPointsAttr().Get(&pts, UsdTimeCode::Default());
                }
                if (pts.empty()) continue;

                VtArray<int> fvc;
                protoMesh.GetFaceVertexCountsAttr().Get(&fvc, instEvalTime);
                if (fvc.empty() && instEvalTime != UsdTimeCode::Default()) {
                    protoMesh.GetFaceVertexCountsAttr().Get(&fvc, UsdTimeCode::Default());
                }
                VtArray<int> fvi;
                protoMesh.GetFaceVertexIndicesAttr().Get(&fvi, instEvalTime);
                if (fvi.empty() && instEvalTime != UsdTimeCode::Default()) {
                    protoMesh.GetFaceVertexIndicesAttr().Get(&fvi, UsdTimeCode::Default());
                }
                if (fvc.empty() || fvi.empty()) continue;

                VtArray<GfVec3f> normals;
                protoMesh.GetNormalsAttr().Get(&normals, instEvalTime);
                if (normals.empty() && instEvalTime != UsdTimeCode::Default()) {
                    protoMesh.GetNormalsAttr().Get(&normals, UsdTimeCode::Default());
                }
                TfToken normInterp = protoMesh.GetNormalsInterpolation();
                TfToken orientation = UsdGeomTokens->rightHanded;
                protoMesh.GetOrientationAttr().Get(&orientation, instEvalTime);
                if (orientation.IsEmpty() && instEvalTime != UsdTimeCode::Default()) {
                    protoMesh.GetOrientationAttr().Get(&orientation, UsdTimeCode::Default());
                }
                bool isLeftHanded = (orientation == UsdGeomTokens->leftHanded);

                VtArray<GfVec2f> uvs;
                TfToken uvInterp = UsdGeomTokens->constant;
                UsdGeomPrimvarsAPI pAPI(protoMesh);
                UsdGeomPrimvar stPrim = pAPI.GetPrimvar(TfToken("st"));
                if (!stPrim) stPrim = pAPI.GetPrimvar(TfToken("uv"));
                if (!stPrim) stPrim = pAPI.GetPrimvar(TfToken("UVMap"));
                if (stPrim) {
                    stPrim.ComputeFlattened(&uvs, instEvalTime);
                    if (uvs.empty() && instEvalTime != UsdTimeCode::Default()) {
                        stPrim.ComputeFlattened(&uvs, UsdTimeCode::Default());
                    }
                    uvInterp = stPrim.GetInterpolation();
                }

                uint32_t defaultMeshMatId = 0;
                UsdShadeMaterialBindingAPI bAPI(childPrim);
                UsdShadeMaterial boundMat = bAPI.ComputeBoundMaterial();
                if (boundMat) {
                    defaultMeshMatId = getOrCreateMaterial(boundMat);
                }

                UsdGeomPrimvar dispColorPrim = pAPI.GetPrimvar(TfToken("displayColor"));
                VtArray<GfVec3f> dispColors;
                TfToken dispColorInterp = UsdGeomTokens->constant;
                if (dispColorPrim) {
                    dispColorPrim.Get(&dispColors, instEvalTime);
                    if (dispColors.empty() && instEvalTime != UsdTimeCode::Default()) {
                        dispColorPrim.Get(&dispColors, UsdTimeCode::Default());
                    }
                    dispColorInterp = dispColorPrim.GetInterpolation();
                }
                if (!boundMat && !dispColors.empty()) {
                    if (dispColorInterp == UsdGeomTokens->constant || dispColors.size() == 1) {
                        defaultMeshMatId = getOrCreateColorMaterial(dispColors[0]);
                    }
                }

                // Check for per-face GeomSubsets in prototype mesh
                std::vector<uint32_t> protoFaceMaterials(fvc.size(), defaultMeshMatId);
                std::vector<UsdGeomSubset> pSubsets = UsdGeomSubset::GetAllGeomSubsets(protoMesh);
                for (const auto& subset : pSubsets) {
                    UsdShadeMaterialBindingAPI subBinding(subset.GetPrim());
                    UsdShadeMaterial subMat = subBinding.ComputeBoundMaterial();
                    if (subMat) {
                        uint32_t subMatId = getOrCreateMaterial(subMat);
                        VtIntArray subIndices;
                        subset.GetIndicesAttr().Get(&subIndices, instEvalTime);
                        if (subIndices.empty() && instEvalTime != UsdTimeCode::Default()) {
                            subset.GetIndicesAttr().Get(&subIndices, UsdTimeCode::Default());
                        }
                        for (int fIdx : subIndices) {
                            if (fIdx >= 0 && static_cast<size_t>(fIdx) < protoFaceMaterials.size()) {
                                protoFaceMaterials[fIdx] = subMatId;
                            }
                        }
                    }
                }

                size_t indexOffset = 0;
                for (size_t f = 0; f < fvc.size(); ++f) {
                    int count = fvc[f];
                    if (count < 3) {
                        indexOffset += count;
                        continue;
                    }

                    uint32_t faceMatId = protoFaceMaterials[f];
                    if (!boundMat && pSubsets.empty() && !dispColors.empty() && dispColorInterp == UsdGeomTokens->uniform && f < dispColors.size()) {
                        faceMatId = getOrCreateColorMaterial(dispColors[f]);
                    }

                    auto getLocalVertex = [&](int localIdx) -> Vertex {
                        int gIdx = fvi[indexOffset + localIdx];
                        Vertex v{};
                        GfVec3f p = pts[gIdx];
                        v.position = meshLocalToProto * glm::vec4(p[0], p[1], p[2], 1.0f);

                        glm::vec3 n(0.0f, 0.0f, 0.0f);
                        if (!normals.empty()) {
                            if (normInterp == UsdGeomTokens->uniform && f < normals.size()) {
                                GfVec3f usdNorm = normals[f];
                                n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                            } else if ((normInterp == UsdGeomTokens->vertex || normInterp == UsdGeomTokens->varying) && gIdx < static_cast<int>(normals.size())) {
                                GfVec3f usdNorm = normals[gIdx];
                                n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                            } else if (normInterp == UsdGeomTokens->faceVarying && (indexOffset + localIdx) < normals.size()) {
                                GfVec3f usdNorm = normals[indexOffset + localIdx];
                                n = glm::vec3(usdNorm[0], usdNorm[1], usdNorm[2]);
                            }
                        }
                        v.normal = glm::vec4(glm::length(n) > 1e-4f ? glm::normalize(protoNormalMatrix * n) : n, 0.0f);

                        glm::vec2 uv(0.0f);
                        if (!uvs.empty()) {
                            if ((uvInterp == UsdGeomTokens->vertex || uvInterp == UsdGeomTokens->varying) && gIdx < static_cast<int>(uvs.size())) {
                                uv = glm::vec2(uvs[gIdx][0], uvs[gIdx][1]);
                            } else if (uvInterp == UsdGeomTokens->faceVarying && (indexOffset + localIdx) < uvs.size()) {
                                uv = glm::vec2(uvs[indexOffset + localIdx][0], uvs[indexOffset + localIdx][1]);
                            }
                        }
                        v.position.w = uv.x;
                        v.normal.w = 1.0f - uv.y;
                        v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                        return v;
                    };

                    // Fan triangulation: (0, i, i + 1) for CCW rightHanded, (0, i + 1, i) for CW leftHanded
                    for (int i = 1; i < count - 1; ++i) {
                        int idx1 = isLeftHanded ? (i + 1) : i;
                        int idx2 = isLeftHanded ? i : (i + 1);
                        Vertex v0 = getLocalVertex(0);
                        Vertex v1 = getLocalVertex(idx1);
                        Vertex v2 = getLocalVertex(idx2);

                        glm::vec3 p0_3 = glm::vec3(v0.position);
                        glm::vec3 p1_3 = glm::vec3(v1.position);
                        glm::vec3 p2_3 = glm::vec3(v2.position);
                        glm::vec3 geoNormal = glm::cross(p1_3 - p0_3, p2_3 - p0_3);
                        if (glm::length(geoNormal) > 1e-7f) {
                            geoNormal = glm::normalize(geoNormal);
                        } else {
                            geoNormal = glm::vec3(0.0f, 1.0f, 0.0f);
                        }

                        if (glm::length(glm::vec3(v0.normal)) < 1e-4f) v0.normal = glm::vec4(geoNormal, v0.normal.w);
                        if (glm::length(glm::vec3(v1.normal)) < 1e-4f) v1.normal = glm::vec4(geoNormal, v1.normal.w);
                        if (glm::length(glm::vec3(v2.normal)) < 1e-4f) v2.normal = glm::vec4(geoNormal, v2.normal.w);

                        glm::vec3 e1 = p1_3 - p0_3;
                        glm::vec3 e2 = p2_3 - p0_3;
                        glm::vec2 uv0(v0.position.w, v0.normal.w);
                        glm::vec2 uv1(v1.position.w, v1.normal.w);
                        glm::vec2 uv2(v2.position.w, v2.normal.w);
                        glm::vec2 duv1 = uv1 - uv0;
                        glm::vec2 duv2 = uv2 - uv0;
                        float det = duv1.x * duv2.y - duv2.x * duv1.y;
                        glm::vec3 tanDir;
                        if (std::abs(det) > 1e-6f) {
                            tanDir = glm::normalize((e1 * duv2.y - e2 * duv1.y) / det);
                        } else {
                            glm::vec3 up = std::abs(geoNormal.z) < 0.999f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                            tanDir = glm::normalize(glm::cross(up, geoNormal));
                        }
                        v0.tangent = glm::vec4(tanDir, 1.0f);
                        v1.tangent = glm::vec4(tanDir, 1.0f);
                        v2.tangent = glm::vec4(tanDir, 1.0f);

                        LocalProtoTriangle ltri{};
                        ltri.v0 = v0;
                        ltri.v1 = v1;
                        ltri.v2 = v2;
                        ltri.materialId = faceMatId;
                        prototypeLocalTriangles[t].push_back(ltri);
                    }
                    indexOffset += count;
                }
            }
        }

        // Register prototype geometries as BLAS ranges (deduplicated across instancers)
        for (size_t t = 0; t < targets.size(); ++t) {
            std::string targetPath = targets[t].GetString();
            if (protoPathToBlas.find(targetPath) != protoPathToBlas.end()) {
                continue;
            }
            if (!prototypeLocalTriangles[t].empty()) {
                uint32_t startTri = static_cast<uint32_t>(data.triangles.size());
                for (const auto& ltri : prototypeLocalTriangles[t]) {
                    TriangleGPU tri{};
                    tri.v0 = ltri.v0;
                    tri.v1 = ltri.v1;
                    tri.v2 = ltri.v2;
                    tri.materialId = ltri.materialId;
                    data.triangles.push_back(tri);
                }
                uint32_t triCount = static_cast<uint32_t>(prototypeLocalTriangles[t].size());
                uint32_t protoBlasIdx = static_cast<uint32_t>(data.blasRanges.size());
                BlasGeometryRange range{};
                range.firstTriangle = startTri;
                range.triangleCount = triCount;
                range.numOpaqueTriangles = triCount; // Partitioned by Engine::partitionSceneGeometry
                data.blasRanges.push_back(range);
                protoPathToBlas[targetPath] = protoBlasIdx;
            } else {
                protoPathToBlas[targetPath] = UINT32_MAX;
            }
        }

        // Check optional instance limit via PATHWAYS_USD_MAX_INSTANCES
        size_t numInstances = xforms.size();
        if (protoIndices.size() < numInstances) numInstances = protoIndices.size();

        const char* maxInstEnv = std::getenv("PATHWAYS_USD_MAX_INSTANCES");
        if (maxInstEnv) {
            size_t maxLimit = std::strtoul(maxInstEnv, nullptr, 10);
            if (maxLimit > 0 && maxLimit < numInstances) {
                numInstances = maxLimit;
                Logger::info("UsdLoader: Capping PointInstancer to {} instances per PATHWAYS_USD_MAX_INSTANCES", numInstances);
            }
        }

        Logger::info("UsdLoader: Instancing PointInstancer '{}': {} instances referencing {} prototype BLASes (Total Unique Prototypes: {})",
                     instPrim.GetPath().GetString(), numInstances, targets.size(), protoPathToBlas.size());

        // Density downsampling and camera-relative distance culling
        glm::vec3 cameraRef = options.cameraPosOverride.value_or(data.cameraPosition);
        bool hasDensityCull = (options.instanceDensity < 0.999f);
        bool hasCullDist = (options.cullDistance > 0.0f);

        size_t keptCount = 0;
        for (size_t i = 0; i < numInstances; ++i) {
            // 1. Deterministic density downsampling using instance ID hashing
            if (hasDensityCull) {
                uint32_t h = (static_cast<uint32_t>(i) * 0x85ebca6bu) ^ (static_cast<uint32_t>(i) >> 13);
                h = (h * 0xc2b2ae35u) ^ (h >> 16);
                float norm = static_cast<float>(h & 0xFFFF) / 65535.0f;
                if (norm > options.instanceDensity) {
                    continue;
                }
            }

            int pIdx = protoIndices[i];
            if (pIdx < 0 || static_cast<size_t>(pIdx) >= targets.size()) continue;
            std::string tPath = targets[pIdx].GetString();
            auto bit = protoPathToBlas.find(tPath);
            if (bit == protoPathToBlas.end() || bit->second == UINT32_MAX) continue;
            uint32_t bIdx = bit->second;

            GfMatrix4d xf = xforms[i];
            glm::mat4 instMat = gfToGlmMatrix(xf);
            glm::mat4 M = stageTransform * instWorld * instMat;

            // 2. Camera-relative distance culling
            if (hasCullDist) {
                glm::vec3 instPos = glm::vec3(M[3]);
                float d = glm::distance(instPos, cameraRef);
                if (d > options.cullDistance) {
                    continue;
                }
            }

            uint32_t customIdx = static_cast<uint32_t>(data.instanceData.size());
            SceneInstance sInst{};
            sInst.blasIndex = bIdx;
            sInst.transform = M;
            sInst.customIndex = customIdx;
            data.instances.push_back(sInst);

            InstanceGPU instGPU{};
            instGPU.firstTriangle = data.blasRanges[bIdx].firstTriangle;
            instGPU.numOpaqueTriangles = data.blasRanges[bIdx].numOpaqueTriangles;
            instGPU.materialOffset = 0;
            instGPU.flags = 0;
            instGPU.transform = M;
            instGPU.invTransform = M;
            data.instanceData.push_back(instGPU);
            keptCount++;
        }

        if (hasDensityCull || hasCullDist) {
            Logger::info("UsdLoader: Filtered PointInstancer '{}': {} active instances retained out of {} (density={:.2f}, cullDistance={:.1f}m)",
                         instPrim.GetPath().GetString(), keptCount, numInstances, options.instanceDensity, options.cullDistance);
        }
    }

    // 6. Compute Scene Spatial Bounds and Setup Default Camera & Lighting
    if (!data.triangles.empty() || !data.instances.empty()) {
        glm::vec3 bMin(1e30f);
        glm::vec3 bMax(-1e30f);
        if (!data.instances.empty() && !data.blasRanges.empty()) {
            std::vector<glm::vec3> blasMin(data.blasRanges.size(), glm::vec3(1e30f));
            std::vector<glm::vec3> blasMax(data.blasRanges.size(), glm::vec3(-1e30f));
            for (size_t b = 0; b < data.blasRanges.size(); ++b) {
                const auto& range = data.blasRanges[b];
                for (uint32_t t = 0; t < range.triangleCount; ++t) {
                    const auto& tri = data.triangles[range.firstTriangle + t];
                    blasMin[b] = glm::min(blasMin[b], glm::vec3(tri.v0.position));
                    blasMin[b] = glm::min(blasMin[b], glm::vec3(tri.v1.position));
                    blasMin[b] = glm::min(blasMin[b], glm::vec3(tri.v2.position));
                    blasMax[b] = glm::max(blasMax[b], glm::vec3(tri.v0.position));
                    blasMax[b] = glm::max(blasMax[b], glm::vec3(tri.v1.position));
                    blasMax[b] = glm::max(blasMax[b], glm::vec3(tri.v2.position));
                }
            }
            for (const auto& inst : data.instances) {
                if (inst.blasIndex >= data.blasRanges.size()) continue;
                const glm::vec3& lMin = blasMin[inst.blasIndex];
                const glm::vec3& lMax = blasMax[inst.blasIndex];
                for (int c = 0; c < 8; ++c) {
                    glm::vec3 corner(
                        (c & 1) ? lMax.x : lMin.x,
                        (c & 2) ? lMax.y : lMin.y,
                        (c & 4) ? lMax.z : lMin.z
                    );
                    glm::vec3 wCorner = glm::vec3(inst.transform * glm::vec4(corner, 1.0f));
                    bMin = glm::min(bMin, wCorner);
                    bMax = glm::max(bMax, wCorner);
                }
            }
        } else {
            for (const auto& tri : data.triangles) {
                bMin = glm::min(bMin, glm::vec3(tri.v0.position));
                bMin = glm::min(bMin, glm::vec3(tri.v1.position));
                bMin = glm::min(bMin, glm::vec3(tri.v2.position));
                bMax = glm::max(bMax, glm::vec3(tri.v0.position));
                bMax = glm::max(bMax, glm::vec3(tri.v1.position));
                bMax = glm::max(bMax, glm::vec3(tri.v2.position));
            }
        }
        data.boundsMin = bMin;
        data.boundsMax = bMax;
        data.focalBoundsMin = bMin;
        data.focalBoundsMax = bMax;
        glm::vec3 center = (bMin + bMax) * 0.5f;
        glm::vec3 extent = bMax - bMin;
        data.centralTarget = center;
        float maxDim = std::max({extent.x, extent.y, extent.z});
        if (maxDim < 1e-4f) maxDim = 2.0f;
        data.sceneRadius = maxDim * 0.5f;
        data.focalRadius = maxDim * 0.5f;

        if (data.hasCamera) {
            // If an authored camera had fallback focus distance, project towards scene central target
            if (data.focalDistance <= 0.01f || data.focalDistance == 10.0f) {
                glm::vec3 camFront = glm::normalize(data.cameraTarget - data.cameraPosition);
                glm::vec3 toCenter = center - data.cameraPosition;
                float projDist = glm::dot(toCenter, camFront);
                float focalDist = projDist > 0.2f ? projDist : glm::length(toCenter);
                if (focalDist < 0.1f) focalDist = data.focalRadius;
                data.focalDistance = focalDist;
                data.cameraTarget = data.cameraPosition + camFront * focalDist;
            }
        } else {
            // Robust aspect-ratio-aware bounding box frustum fitting
            data.hasCamera = true;
            data.cameraFov = 45.0f;
            float fovRad = glm::radians(data.cameraFov);
            float tanHalfFovV = std::tan(fovRad * 0.5f);
            float aspect = (options.viewportAspect > 0.01f) ? options.viewportAspect : (16.0f / 9.0f);
            float tanHalfFovH = tanHalfFovV * aspect;

            // Compute viewing direction: elevated 3/4 vantage
            // Wide outdoor scenes benefit from an azimuth angle for 3/4 depth parallax
            float azimuthDeg = (extent.x > 50.0f) ? 18.0f : 28.0f;
            float pitchDeg = (extent.y < extent.x * 0.4f) ? 14.0f : 12.0f;

            float radAzimuth = glm::radians(azimuthDeg);
            float radPitch = glm::radians(pitchDeg);

            // Unit direction from scene center to camera
            glm::vec3 viewDir(
                std::sin(radAzimuth) * std::cos(radPitch),
                std::sin(radPitch),
                std::cos(radAzimuth) * std::cos(radPitch)
            );
            glm::vec3 fwd = -viewDir;
            glm::vec3 upWorld(0.0f, 1.0f, 0.0f);
            glm::vec3 right = glm::normalize(glm::cross(fwd, upWorld));
            glm::vec3 camUp = glm::normalize(glm::cross(right, fwd));

            // Test all 8 corners of the scene bounding box to compute exact required distance
            float requiredDist = 0.0f;
            glm::vec3 corners[8] = {
                {bMin.x, bMin.y, bMin.z}, {bMax.x, bMin.y, bMin.z},
                {bMin.x, bMax.y, bMin.z}, {bMax.x, bMax.y, bMin.z},
                {bMin.x, bMin.y, bMax.z}, {bMax.x, bMin.y, bMax.z},
                {bMin.x, bMax.y, bMax.z}, {bMax.x, bMax.y, bMax.z}
            };

            for (int i = 0; i < 8; ++i) {
                glm::vec3 delta = corners[i] - center;
                float projDir = glm::dot(delta, viewDir);
                float projRight = std::abs(glm::dot(delta, right));
                float projUp = std::abs(glm::dot(delta, camUp));

                float distH = projDir + projRight / tanHalfFovH;
                float distV = projDir + projUp / tanHalfFovV;
                requiredDist = std::max({requiredDist, distH, distV});
            }

            // Apply 10% framing margin for aesthetic breathing room
            float finalDist = requiredDist * 1.10f;
            if (finalDist < maxDim * 0.5f) {
                finalDist = maxDim * 0.5f;
            }

            data.cameraPosition = center + viewDir * finalDist;
            data.cameraTarget = center;
            data.cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
            data.focalDistance = finalDist;
            Logger::info("UsdLoader: Default camera framed at pos ({:.2f}, {:.2f}, {:.2f}), target ({:.2f}, {:.2f}, {:.2f}), dist {:.2f} m",
                         data.cameraPosition.x, data.cameraPosition.y, data.cameraPosition.z,
                         data.cameraTarget.x, data.cameraTarget.y, data.cameraTarget.z, finalDist);
        }

        // Scan baked world-space triangles for emissive materials
        // and convert them to physical area lights for direct MIS sampling.
        // Coplanar adjacent triangle pairs sharing a diagonal are paired into exact LIGHT_AREA_QUADs
        // to prevent diagonal stretching and phantom light penetration through occluders.
        struct EmissiveTriInfo {
            glm::vec3 v0, v1, v2;
            glm::vec3 geoNormal;
            glm::vec3 em;
            uint32_t materialId;
            float area;
            bool paired = false;
        };
        std::vector<EmissiveTriInfo> candTris;
        std::vector<uint8_t> isExplicitEmissiveMat(data.materials.size(), 0);
        bool anyExplicitEmissiveMat = false;
        for (size_t mIdx = 0; mIdx < data.materials.size(); ++mIdx) {
            const auto& mat = data.materials[mIdx];
            float emPower = glm::length(glm::vec3(mat.emissive));
            if ((mat.type == MATERIAL_EMISSIVE) || (emPower >= 2.0f && mat.albedoTex == 0 && mat.mrTex == 0)) {
                isExplicitEmissiveMat[mIdx] = 1;
                anyExplicitEmissiveMat = true;
            }
        }

        if (anyExplicitEmissiveMat) {
            for (const auto& tri : data.triangles) {
                if (tri.materialId < data.materials.size() && isExplicitEmissiveMat[tri.materialId]) {
                    const auto& mat = data.materials[tri.materialId];
                    glm::vec3 em = glm::vec3(mat.emissive);
                    glm::vec3 p0 = glm::vec3(tri.v0.position);
                    glm::vec3 p1 = glm::vec3(tri.v1.position);
                    glm::vec3 p2 = glm::vec3(tri.v2.position);
                    glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
                    float lenN = glm::length(n);
                    if (lenN > 1e-6f) {
                        EmissiveTriInfo info{};
                        info.v0 = p0;
                        info.v1 = p1;
                        info.v2 = p2;
                        info.geoNormal = n / lenN;
                        info.em = em;
                        info.materialId = tri.materialId;
                        info.area = 0.5f * lenN;
                        info.paired = false;
                        candTris.push_back(info);
                    }
                }
            }
        }

        std::vector<LightGPU> emissiveMeshLights;
        auto closePts = [](const glm::vec3& a, const glm::vec3& b) {
            return glm::dot(a - b, a - b) < 1e-6f;
        };

        // 1. Pair coplanar adjacent triangles that form planar parallelograms / rectangles
        for (size_t i = 0; i < candTris.size(); ++i) {
            if (candTris[i].paired) continue;
            const auto& t1 = candTris[i];
            std::array<glm::vec3, 3> v1 = { t1.v0, t1.v1, t1.v2 };

            for (size_t j = i + 1; j < candTris.size(); ++j) {
                if (candTris[j].paired) continue;
                const auto& t2 = candTris[j];
                if (t1.materialId != t2.materialId) continue;
                if (glm::dot(t1.geoNormal, t2.geoNormal) < 0.999f) continue;

                std::array<glm::vec3, 3> v2 = { t2.v0, t2.v1, t2.v2 };
                std::vector<glm::vec3> shared;
                std::vector<glm::vec3> unshared1;
                for (const auto& a : v1) {
                    bool matched = false;
                    for (const auto& b : v2) {
                        if (closePts(a, b)) {
                            shared.push_back(a);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) unshared1.push_back(a);
                }

                if (shared.size() == 2 && unshared1.size() == 1) {
                    std::vector<glm::vec3> unshared2;
                    for (const auto& b : v2) {
                        bool matched = false;
                        for (const auto& s : shared) {
                            if (closePts(b, s)) {
                                matched = true;
                                break;
                            }
                        }
                        if (!matched) unshared2.push_back(b);
                    }

                    if (unshared2.size() == 1) {
                        glm::vec3 e0 = shared[0];
                        glm::vec3 e1 = shared[1];
                        glm::vec3 vA = unshared1[0];
                        glm::vec3 vB = unshared2[0];

                        // Parallelogram diagonal bisection check:
                        // Diagonals e0-e1 and vA-vB bisect each other <=> e0 + e1 == vA + vB
                        float diagErr = glm::length((e0 + e1) - (vA + vB));
                        float scale = std::max({ glm::length(vA - e0), glm::length(vB - e0), glm::length(e1 - e0), 1e-4f });

                        if (diagErr / scale <= 1e-3f) {
                            glm::vec3 u = vA - e0;
                            glm::vec3 v = vB - e0;
                            glm::vec3 quadN = glm::cross(u, v);
                            float quadArea = glm::length(quadN);
                            if (quadArea > 1e-6f) {
                                if (glm::dot(quadN, t1.geoNormal) < 0.0f) {
                                    std::swap(u, v);
                                    quadN = -quadN;
                                }
                                LightGPU light{};
                                light.position = glm::vec4(e0, LIGHT_AREA_QUAD);
                                light.u = glm::vec4(u, 0.0f);
                                light.v = glm::vec4(v, 0.0f);
                                light.normal = glm::vec4(quadN / quadArea, 0.0f);
                                light.emission = glm::vec4(t1.em, quadArea);
                                emissiveMeshLights.push_back(light);

                                candTris[i].paired = true;
                                candTris[j].paired = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // 2. Fallback for remaining unpaired isolated triangles
        for (size_t i = 0; i < candTris.size(); ++i) {
            if (!candTris[i].paired) {
                const auto& t = candTris[i];
                glm::vec3 p0 = t.v0;
                glm::vec3 u = t.v1 - t.v0;
                glm::vec3 v = t.v2 - t.v0;
                glm::vec3 n = glm::cross(u, v);
                float lenN = glm::length(n);
                if (lenN > 1e-6f) {
                    LightGPU light{};
                    light.position = glm::vec4(p0, LIGHT_AREA_TRIANGLE);
                    light.u = glm::vec4(u, 0.0f);
                    light.v = glm::vec4(v, 0.0f);
                    light.normal = glm::vec4(n / lenN, 0.0f);
                    light.emission = glm::vec4(t.em, t.area);
                    emissiveMeshLights.push_back(light);
                }
            }
        }

        if (!emissiveMeshLights.empty()) {
            Logger::info("UsdLoader: Extracted {} physical emissive mesh lights from scene geometry", emissiveMeshLights.size());
            if (emissiveMeshLights.size() > 512) {
                std::sort(emissiveMeshLights.begin(), emissiveMeshLights.end(), [](const LightGPU& a, const LightGPU& b) {
                    float fluxA = (a.emission.r + a.emission.g + a.emission.b) * a.emission.w;
                    float fluxB = (b.emission.r + b.emission.g + b.emission.b) * b.emission.w;
                    return fluxA > fluxB;
                });
                emissiveMeshLights.resize(512);
            }
            for (const auto& l : emissiveMeshLights) {
                data.lights.push_back(l);
            }
        }

        if (data.lights.empty() && !hasDomeLight && !options.suppressFallbackSun) {
            glm::vec3 sunDir = glm::normalize(glm::vec3(0.5f, 0.7f, 0.5f));
            LightGPU sunLight{};
            sunLight.position = glm::vec4(0.0f, 0.0f, 0.0f, LIGHT_DIRECTIONAL);
            sunLight.normal = glm::vec4(sunDir, 0.0f);
            sunLight.emission = glm::vec4(12.0f, 11.5f, 10.0f, 1.0f);
            data.lights.push_back(sunLight);
            data.hasFallbackSun = true;
            Logger::info("UsdLoader: Scene had no lights; added directional sun light matching sky dome");
        } else if (data.lights.empty() && !hasDomeLight && options.suppressFallbackSun) {
            Logger::info("UsdLoader: Skipping fallback directional sun because an HDRI environment map is active.");
        }

        MeshRange range{};
        range.name = "SceneGeometry";
        range.minBound = bMin;
        range.maxBound = bMax;
        range.firstTriangle = 0;
        range.triangleCount = static_cast<uint32_t>(data.triangles.size());
        data.meshRanges.push_back(range);
    }

    if (!pendingTextureJobs.empty()) {
        auto runTextureJob = [&](size_t jobIdx) {
            const auto& job = pendingTextureJobs[jobIdx];
            if (!job.isMrPack) {
                TextureData texData{};
                if (loadSingleImage(job.primaryPath, texData, job.isSrgb)) {
                    data.textures[job.texSlot] = std::move(texData);
                }
                return;
            }

            TextureData roughTex{};
            TextureData metalTex{};
            bool hasRough = !job.primaryPath.empty() && loadSingleImage(job.primaryPath, roughTex, false);
            bool hasMetal = !job.secondaryPath.empty() && loadSingleImage(job.secondaryPath, metalTex, false);
            if (!hasRough && !hasMetal) return;

            uint32_t w = hasRough ? roughTex.width : metalTex.width;
            uint32_t h = hasRough ? roughTex.height : metalTex.height;

            TextureData packedTex{};
            packedTex.width = w;
            packedTex.height = h;
            packedTex.isSrgb = false;
            packedTex.pixels.resize(static_cast<size_t>(w) * h * 4u);

            uint8_t defR = static_cast<uint8_t>(std::clamp(job.defaultRoughness * 255.0f, 0.0f, 255.0f));
            uint8_t defM = static_cast<uint8_t>(std::clamp(job.defaultMetallic * 255.0f, 0.0f, 255.0f));

            for (uint32_t y = 0; y < h; ++y) {
                for (uint32_t x = 0; x < w; ++x) {
                    size_t dstIdx = (static_cast<size_t>(y) * w + x) * 4u;

                    uint8_t rVal = defR;
                    if (hasRough) {
                        uint32_t rx = (x * roughTex.width) / w;
                        uint32_t ry = (y * roughTex.height) / h;
                        size_t srcIdx = (static_cast<size_t>(ry) * roughTex.width + rx) * 4u;
                        rVal = roughTex.pixels[srcIdx];
                    }

                    uint8_t mVal = defM;
                    if (hasMetal) {
                        uint32_t mx = (x * metalTex.width) / w;
                        uint32_t my = (y * metalTex.height) / h;
                        size_t srcIdx = (static_cast<size_t>(my) * metalTex.width + mx) * 4u;
                        mVal = metalTex.pixels[srcIdx];
                    }

                    packedTex.pixels[dstIdx + 0] = 255;  // R: Occlusion
                    packedTex.pixels[dstIdx + 1] = rVal; // G: Roughness
                    packedTex.pixels[dstIdx + 2] = mVal; // B: Metallic
                    packedTex.pixels[dstIdx + 3] = 255;  // A: 1.0
                }
            }
            data.textures[job.texSlot] = std::move(packedTex);
        };

        const uint32_t numWorkers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        if (pendingTextureJobs.size() <= 1 || numWorkers <= 1u) {
            for (size_t i = 0; i < pendingTextureJobs.size(); ++i) {
                runTextureJob(i);
            }
        } else {
            const uint32_t threadCount = std::min<uint32_t>(numWorkers, static_cast<uint32_t>(pendingTextureJobs.size()));
            std::vector<std::thread> workers;
            workers.reserve(threadCount);
            std::atomic<size_t> nextJob{0};
            for (uint32_t w = 0; w < threadCount; ++w) {
                workers.emplace_back([&]() {
                    while (true) {
                        size_t idx = nextJob.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= pendingTextureJobs.size()) break;
                        runTextureJob(idx);
                    }
                });
            }
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }
    }

    if (!data.blasRanges.empty()) {
        Logger::info("UsdLoader: Successfully ingested OpenUSD asset: {} Triangles ({} BLASes, {} Instances), {} Materials, {} Lights",
                     data.triangles.size(), data.blasRanges.size(), data.instances.size(), data.materials.size(), data.lights.size());
    } else {
        Logger::info("UsdLoader: Successfully ingested OpenUSD asset: {} Triangles, {} Materials, {} Lights",
                     data.triangles.size(), data.materials.size(), data.lights.size());
    }
    return data;
#else
    Logger::warn("UsdLoader: OpenUSD support is disabled in this build. Cannot load '{}'", filepath);
    return ProceduralScene::createCornellBox();
#endif
}

bool UsdLoader::populateMetadata(const std::string& filepath, uint64_t& outTriangles, uint32_t& outMaterials) {
#if defined(PATHWAYS_ENABLE_USD) && PATHWAYS_ENABLE_USD
    if (!std::filesystem::exists(filepath)) return false;
    ensurePluginsRegistered();
    UsdStageRefPtr stage = UsdStage::Open(filepath);
    if (!stage) return false;

    uint32_t totalTris = 0;
    uint32_t matCount = 0;
    std::unordered_map<std::string, uint32_t> protoTris;
    std::unordered_set<std::string> uniqueDisplayColors;

    UsdTimeCode evalTime = stage->HasAuthoredTimeCodeRange() ? UsdTimeCode(stage->GetStartTimeCode()) : UsdTimeCode::Default();
    std::vector<UsdGeomPointInstancer> pointInstancers;
    std::vector<SdfPath> allPrototypeTargets;

    for (const UsdPrim& prim : stage->Traverse(UsdTraverseInstanceProxies())) {
        if (prim.IsA<UsdGeomPointInstancer>()) {
            UsdGeomPointInstancer inst(prim);
            pointInstancers.push_back(inst);
            SdfPathVector targets;
            inst.GetPrototypesRel().GetTargets(&targets);
            for (const auto& tgt : targets) {
                allPrototypeTargets.push_back(tgt);
            }
        }
    }

    for (const UsdPrim& prim : stage->Traverse(UsdTraverseInstanceProxies())) {
        if (prim.IsA<UsdShadeMaterial>()) {
            matCount++;
        } else if (prim.IsA<UsdGeomMesh>()) {
            bool isPointInstancerProto = false;
            for (const auto& tgt : allPrototypeTargets) {
                if (prim.GetPath().HasPrefix(tgt)) {
                    isPointInstancerProto = true;
                    break;
                }
            }

            UsdGeomMesh mesh(prim);
            VtIntArray faceVertexCounts;
            mesh.GetFaceVertexCountsAttr().Get(&faceVertexCounts, evalTime);
            if (faceVertexCounts.empty() && evalTime != UsdTimeCode::Default()) {
                mesh.GetFaceVertexCountsAttr().Get(&faceVertexCounts, UsdTimeCode::Default());
            }
            uint32_t meshTris = 0;
            for (int count : faceVertexCounts) {
                if (count >= 3) meshTris += (count - 2);
            }
            std::string pathStr = prim.GetPath().GetString();
            protoTris[pathStr] = meshTris;
            if (!isPointInstancerProto &&
                pathStr.find("/Prototypes") == std::string::npos &&
                pathStr.find("/prototypes") == std::string::npos &&
                pathStr.find("prototype") == std::string::npos) {
                totalTris += meshTris;
            }

            UsdGeomPrimvarsAPI pAPI(mesh);
            UsdGeomPrimvar dispColorPrim = pAPI.GetPrimvar(TfToken("displayColor"));
            if (dispColorPrim) {
                VtArray<GfVec3f> dispColors;
                dispColorPrim.Get(&dispColors, evalTime);
                if (dispColors.empty() && evalTime != UsdTimeCode::Default()) {
                    dispColorPrim.Get(&dispColors, UsdTimeCode::Default());
                }
                for (const auto& c : dispColors) {
                    char colKey[64];
                    std::snprintf(colKey, sizeof(colKey), "%.3f_%.3f_%.3f", c[0], c[1], c[2]);
                    uniqueDisplayColors.insert(colKey);
                }
            }
        }
    }

    for (const auto& instancer : pointInstancers) {
        VtIntArray protoIndices;
        instancer.GetProtoIndicesAttr().Get(&protoIndices, evalTime);
        if (protoIndices.empty() && evalTime != UsdTimeCode::Default()) {
            instancer.GetProtoIndicesAttr().Get(&protoIndices, UsdTimeCode::Default());
        }
        if (protoIndices.empty()) {
            std::vector<double> samples;
            if (instancer.GetPositionsAttr().GetTimeSamples(&samples) && !samples.empty()) {
                instancer.GetProtoIndicesAttr().Get(&protoIndices, UsdTimeCode(samples[0]));
            }
        }
        SdfPathVector targets;
        instancer.GetPrototypesRel().GetTargets(&targets);

        size_t numInstances = protoIndices.size();
        const char* maxInstEnv = std::getenv("PATHWAYS_USD_MAX_INSTANCES");
        if (maxInstEnv) {
            size_t maxLimit = std::strtoul(maxInstEnv, nullptr, 10);
            if (maxLimit > 0 && maxLimit < numInstances) {
                numInstances = maxLimit;
            }
        }

        std::vector<uint32_t> targetTris(targets.size(), 0);
        for (size_t t = 0; t < targets.size(); ++t) {
            std::string pPath = targets[t].GetString();
            for (const auto& [meshPath, tris] : protoTris) {
                if (meshPath.rfind(pPath, 0) == 0) {
                    targetTris[t] += tris;
                }
            }
        }

        size_t projectedTriangles = 0;
        for (size_t i = 0; i < numInstances; ++i) {
            int pIdx = protoIndices[i];
            if (pIdx >= 0 && static_cast<size_t>(pIdx) < targetTris.size()) {
                projectedTriangles += targetTris[pIdx];
            }
        }
        totalTris += static_cast<uint32_t>(projectedTriangles);
    }

    outTriangles = totalTris;
    uint32_t totalMats = matCount + static_cast<uint32_t>(uniqueDisplayColors.size());
    if (!uniqueDisplayColors.empty()) {
        totalMats += 1; // Default fallback material at slot 0
    }
    outMaterials = (totalMats > 0) ? totalMats : 1;
    return (totalTris > 0);
#else
    (void)filepath;
    outTriangles = 0;
    outMaterials = 0;
    return false;
#endif
}

} // namespace pathways
