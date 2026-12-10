#include "scene/SceneRegistry.hpp"
#include "scene/UsdLoader.hpp"
#include "streaming/UsdPayloadSectorSource.hpp"
#include "core/Logger.hpp"
#include "cgltf.h"

#include <filesystem>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
#endif

namespace pathways {

std::string SceneEntry::formatTriangles() const {
    if (isStreamingWorld() || filepath == "open-world" ||
        filepath == "bvh-stress-churn" || filepath == "bvh-stress-sah") {
        return "Streamed";
    }
    if (triangleCount == 0) return "0 tris";
    if (instancedTriangleCount > triangleCount) {
        char buf[64];
        if (instancedTriangleCount >= 1'000'000) {
            std::snprintf(buf, sizeof(buf), "%.1fK Base / %.2fM Inst",
                          static_cast<double>(triangleCount) / 1'000.0,
                          static_cast<double>(instancedTriangleCount) / 1'000'000.0);
        } else {
            std::snprintf(buf, sizeof(buf), "%llu Base / %llu Inst",
                          static_cast<unsigned long long>(triangleCount),
                          static_cast<unsigned long long>(instancedTriangleCount));
        }
        return buf;
    }
    if (triangleCount >= 1'000'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2fM tris", static_cast<double>(triangleCount) / 1'000'000.0);
        return buf;
    }
    if (triangleCount >= 1'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1fK tris", static_cast<double>(triangleCount) / 1'000.0);
        return buf;
    }
    return std::to_string(triangleCount) + " tris";
}

std::string SceneEntry::formatFileSize() const {
    if (fileSizeBytes == 0) return "";
    if (fileSizeBytes >= 1024 * 1024) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(fileSizeBytes) / (1024.0 * 1024.0));
        return buf;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f KB", static_cast<double>(fileSizeBytes) / 1024.0);
    return buf;
}

std::string SceneEntry::formatComboPreview() const {
    std::string out = label + "  [" + formatTriangles();
    if (materialCount > 0) {
        out += ", " + std::to_string(materialCount) + (materialCount == 1 ? " mat" : " mats");
    }
    out += "]";
    return out;
}

std::string SceneRegistry::formatSceneName(const std::string& rawName) {
    if (rawName == "ClassicCar" || rawName == "classic_car" || rawName == "classic-car" ||
        rawName == "BuickRiviera" || rawName == "buick_riviera" || rawName == "buick-riviera" ||
        rawName == "buick_rivera" || rawName == "buick-rivera") {
        return "Buick Riviera";
    }

    std::string out;
    bool capitalizeNext = true;
    for (size_t i = 0; i < rawName.size(); ++i) {
        char c = rawName[i];
        if (c == '-' || c == '_') {
            out += ' ';
            capitalizeNext = true;
        } else if (i > 0 && std::islower(static_cast<unsigned char>(rawName[i - 1])) &&
                   std::isupper(static_cast<unsigned char>(c))) {
            out += ' ';
            out += c;
            capitalizeNext = false;
        } else if (capitalizeNext) {
            out += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
            capitalizeNext = false;
        } else {
            out += c;
        }
    }
    return out;
}

namespace {

struct RegistryCacheRecord {
    uint64_t fileSizeBytes = 0;
    long long mtimeTicks = 0;
    uint64_t triangleCount = 0;
    uint32_t materialCount = 0;
    bool valid = false;
};

using RegistryCacheMap = std::unordered_map<std::string, RegistryCacheRecord>;

std::filesystem::path getRegistryCachePath() {
    namespace fs = std::filesystem;
#ifdef _WIN32
    const char* localAppData = std::getenv("LOCALAPPDATA");
    if (localAppData && *localAppData) {
        return fs::path(localAppData) / "pathways" / "scene_registry_v1.cache";
    }
    const char* userProfile = std::getenv("USERPROFILE");
    if (userProfile && *userProfile) {
        return fs::path(userProfile) / ".cache" / "pathways" / "scene_registry_v1.cache";
    }
#else
    const char* xdgCache = std::getenv("XDG_CACHE_HOME");
    if (xdgCache && *xdgCache) {
        return fs::path(xdgCache) / "pathways" / "scene_registry_v1.cache";
    }
    const char* home = std::getenv("HOME");
    if (home && *home) {
        return fs::path(home) / ".cache" / "pathways" / "scene_registry_v1.cache";
    }
#endif
    return {};
}

bool isCacheableScenePath(const std::filesystem::path& filepath, const std::filesystem::path& canonPath) {
    std::string ext = filepath.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext != ".glb" && ext != ".usd" && ext != ".usda" && ext != ".usdc" && ext != ".usdz") {
        return false; // Never cache .gltf (external .bin files must be validated live)
    }
    std::error_code ec;
    std::filesystem::path tmpDir = std::filesystem::weakly_canonical(std::filesystem::temp_directory_path(ec), ec);
    if (!ec && !tmpDir.empty()) {
        std::string tmpStr = tmpDir.generic_string();
        std::string canonStr = canonPath.generic_string();
        if (!tmpStr.empty() && canonStr.rfind(tmpStr, 0) == 0) {
            return false;
        }
    }
    return true;
}

RegistryCacheMap loadRegistryCache(const std::filesystem::path& cachePath) {
    RegistryCacheMap map;
    if (cachePath.empty()) return map;
    std::ifstream in(cachePath);
    if (!in.is_open()) return map;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string pathStr;
        std::string sizeStr, mtimeStr, triStr, matStr, validStr;
        if (!std::getline(iss, pathStr, '\t') ||
            !std::getline(iss, sizeStr, '\t') ||
            !std::getline(iss, mtimeStr, '\t') ||
            !std::getline(iss, triStr, '\t') ||
            !std::getline(iss, matStr, '\t') ||
            !std::getline(iss, validStr)) {
            continue;
        }
        try {
            RegistryCacheRecord rec{};
            rec.fileSizeBytes = std::stoull(sizeStr);
            rec.mtimeTicks = std::stoll(mtimeStr);
            rec.triangleCount = std::stoull(triStr);
            rec.materialCount = static_cast<uint32_t>(std::stoul(matStr));
            rec.valid = (validStr == "1");
            map[pathStr] = rec;
        } catch (...) {
            continue;
        }
    }
    return map;
}

void saveRegistryCache(const std::filesystem::path& cachePath, const RegistryCacheMap& map) {
    if (cachePath.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(cachePath.parent_path(), ec);
    if (ec) return;

    std::filesystem::path tmpPath = cachePath.parent_path() / (
        cachePath.filename().string() + ".tmp." +
        std::to_string(static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count()))
    );
    std::ofstream out(tmpPath, std::ios::trunc);
    if (!out.is_open()) return;
    for (const auto& [pathStr, rec] : map) {
        if (pathStr.find('\t') != std::string::npos || pathStr.find('\n') != std::string::npos) {
            continue;
        }
        out << pathStr << '\t'
            << rec.fileSizeBytes << '\t'
            << rec.mtimeTicks << '\t'
            << rec.triangleCount << '\t'
            << rec.materialCount << '\t'
            << (rec.valid ? '1' : '0') << '\n';
    }
    out.close();
    if (!out) {
        std::filesystem::remove(tmpPath, ec);
        return;
    }
#ifdef _WIN32
    if (MoveFileExW(tmpPath.c_str(), cachePath.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) == 0) {
        std::filesystem::remove(tmpPath, ec);
    }
#else
    std::filesystem::rename(tmpPath, cachePath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
    }
#endif
}

cgltf_result parseGltfMetadataFast(const std::string& filepath, cgltf_data** outData) {
    cgltf_options options{};
    std::string ext = std::filesystem::path(filepath).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if (ext == ".glb") {
        std::ifstream f(filepath, std::ios::binary);
        if (f.is_open()) {
            uint32_t hdr[5] = { 0, 0, 0, 0, 0 };
            if (f.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
                constexpr uint32_t kGlbMagic = 0x46546C67u;  // "glTF"
                constexpr uint32_t kGlbJsonType = 0x4E4F534Au; // "JSON"
                constexpr uint32_t kMaxJsonChunkBytes = 64u * 1024u * 1024u;
                const uint32_t magic = hdr[0];
                const uint32_t version = hdr[1];
                const uint32_t chunk0Len = hdr[3];
                const uint32_t chunk0Type = hdr[4];
                if (magic == kGlbMagic && version == 2u && chunk0Type == kGlbJsonType &&
                    chunk0Len > 0u && chunk0Len <= kMaxJsonChunkBytes) {
                    std::vector<char> jsonBuf(chunk0Len);
                    if (f.read(jsonBuf.data(), static_cast<std::streamsize>(chunk0Len))) {
                        cgltf_result res = cgltf_parse(&options, jsonBuf.data(), jsonBuf.size(), outData);
                        if (res == cgltf_result_success) {
                            return res;
                        }
                    }
                }
            }
        }
    }

    return cgltf_parse_file(&options, filepath.c_str(), outData);
}

} // namespace

static bool populateSceneMetadata(SceneEntry& entry, RegistryCacheMap& cache, bool& cacheDirty) {
    if (entry.filepath.empty()) return false;

    std::error_code ec;
    if (!std::filesystem::exists(entry.filepath, ec)) {
        return false;
    }
    entry.fileSizeBytes = std::filesystem::file_size(entry.filepath, ec);
    const auto mtime = std::filesystem::last_write_time(entry.filepath, ec);
    const long long mtimeTicks = ec ? 0LL : static_cast<long long>(mtime.time_since_epoch().count());

    std::filesystem::path canonPath = std::filesystem::weakly_canonical(entry.filepath, ec);
    if (ec || canonPath.empty()) {
        canonPath = std::filesystem::path(entry.filepath).lexically_normal();
    }
    const bool useCache = isCacheableScenePath(entry.filepath, canonPath);
    const std::string cacheKey = canonPath.string();

    if (useCache) {
        auto it = cache.find(cacheKey);
        if (it != cache.end() &&
            it->second.fileSizeBytes == entry.fileSizeBytes &&
            it->second.mtimeTicks == mtimeTicks) {
            entry.triangleCount = it->second.triangleCount;
            entry.materialCount = it->second.materialCount;
            return it->second.valid;
        }
    }

    if (UsdLoader::isUsdFile(entry.filepath)) {
        // Attempt metadata extraction; if it fails (e.g. non-USD build or Windows resolver fallback),
        // retain the entry with 0 counts so USD scenes remain in the UI dropdown list by default.
        if (!UsdLoader::populateMetadata(entry.filepath, entry.triangleCount, entry.materialCount) || entry.triangleCount == 0) {
            entry.triangleCount = 0;
            entry.materialCount = 0;
        }
        if (useCache) {
            cache[cacheKey] = RegistryCacheRecord{
                entry.fileSizeBytes, mtimeTicks, entry.triangleCount, entry.materialCount, true
            };
            cacheDirty = true;
        }
        return true;
    }

    cgltf_data* data = nullptr;
    cgltf_result res = parseGltfMetadataFast(entry.filepath, &data);
    if (res != cgltf_result_success || !data) {
        Logger::warn("SceneRegistry: Failed to parse glTF manifest '{}'.", entry.filepath);
        return false;
    }

    // Validate that all declared external buffers actually exist on disk
    std::filesystem::path parentDir = std::filesystem::path(entry.filepath).parent_path();
    for (cgltf_size b = 0; b < data->buffers_count; ++b) {
        const char* uri = data->buffers[b].uri;
        if (uri && std::strncmp(uri, "data:", 5) != 0) {
            std::string rawUri(uri);
            std::string decodedUri;
            for (size_t i = 0; i < rawUri.length(); ++i) {
                if (rawUri[i] == '%' && i + 2 < rawUri.length()) {
                    std::string hex = rawUri.substr(i + 1, 2);
                    char ch = static_cast<char>(std::strtol(hex.c_str(), nullptr, 16));
                    decodedUri += ch;
                    i += 2;
                } else {
                    decodedUri += rawUri[i];
                }
            }
            if (!std::filesystem::exists(parentDir / rawUri) && !std::filesystem::exists(parentDir / decodedUri)) {
                Logger::warn("SceneRegistry: Skipping scene '{}' because external buffer '{}' does not exist.",
                             entry.filepath, uri);
                cgltf_free(data);
                return false;
            }
        }
    }

    uint64_t tris = 0;
    for (cgltf_size m = 0; m < data->meshes_count; ++m) {
        const auto& mesh = data->meshes[m];
        for (cgltf_size p = 0; p < mesh.primitives_count; ++p) {
            const auto& prim = mesh.primitives[p];
            if (prim.indices) {
                tris += prim.indices->count / 3;
            } else {
                for (cgltf_size a = 0; a < prim.attributes_count; ++a) {
                    if (prim.attributes[a].type == cgltf_attribute_type_position && prim.attributes[a].data) {
                        tris += prim.attributes[a].data->count / 3;
                        break;
                    }
                }
            }
        }
    }
    entry.triangleCount = tris;
    entry.materialCount = static_cast<uint32_t>(data->materials_count);
    cgltf_free(data);
    const bool valid = (tris > 0);
    if (useCache) {
        cache[cacheKey] = RegistryCacheRecord{
            entry.fileSizeBytes, mtimeTicks, entry.triangleCount, entry.materialCount, valid
        };
        cacheDirty = true;
    }
    return valid;
}

std::vector<SceneEntry> SceneRegistry::scan(const std::string& scenesDir) {
    std::vector<SceneEntry> entries;
    namespace fs = std::filesystem;

    // 0. Always add Cornell Box as index 0
    SceneEntry cornellBox;
    cornellBox.label = "Cornell Box";
    cornellBox.filepath = "cornell-box";
    cornellBox.group = "Scenes";
    cornellBox.triangleCount = 2048;
    cornellBox.materialCount = 7;
    cornellBox.fileSizeBytes = 0;
    entries.push_back(cornellBox);

    // 0b. Add Many-Lights Cornell Box as index 1
    SceneEntry manyLights;
    manyLights.label = "Many-Lights (64 Lights)";
    manyLights.filepath = "many-lights";
    manyLights.group = "Scenes";
    manyLights.triangleCount = 2176;
    manyLights.materialCount = 7;
    manyLights.fileSizeBytes = 0;
    entries.push_back(manyLights);

    // 0c. Add Cyber City as index 2
    SceneEntry cyberCity;
    cyberCity.label = "Cyber City";
    cyberCity.filepath = "cyber-city";
    cyberCity.group = "Scenes";
    cyberCity.triangleCount = 26552; // 19 modular BLAS prototypes
    cyberCity.instancedTriangleCount = 13587182; // Over 13.5M instanced triangles
    cyberCity.instanceCount = 5521; // Hardware TLAS instances
    cyberCity.materialCount = 48;
    cyberCity.fileSizeBytes = 0;
    entries.push_back(cyberCity);

    // 0d. Add Infinity Mirror as index 3
    SceneEntry infinityMirror;
    infinityMirror.label = "Infinity Mirror";
    infinityMirror.filepath = "infinity-mirror";
    infinityMirror.group = "Scenes";
    infinityMirror.triangleCount = 22142;
    infinityMirror.materialCount = 18;
    infinityMirror.fileSizeBytes = 0;
    entries.push_back(infinityMirror);

    // 0e. Add Mineshaft Coaster as index 4
    SceneEntry mineshaft;
    mineshaft.label = "Mineshaft Coaster";
    mineshaft.filepath = "mineshaft";
    mineshaft.group = "Scenes";
    mineshaft.triangleCount = 14800;
    mineshaft.instancedTriangleCount = 185000;
    mineshaft.instanceCount = 240;
    mineshaft.materialCount = 15;
    mineshaft.fileSizeBytes = 0;
    entries.push_back(mineshaft);

    // 0f. Add Open World as index 5
    SceneEntry openWorld;
    openWorld.label = "Open World";
    openWorld.filepath = "open-world";
    openWorld.group = "Scenes";
    openWorld.triangleCount = 0; // Dynamically streamed per sector
    openWorld.materialCount = 12;
    openWorld.fileSizeBytes = 0;
    openWorld.kind = SceneSourceKind::ProceduralWorld;
    entries.push_back(openWorld);

    // 0g. Add BVH Stress: 100k Churn as index 6
    SceneEntry stressChurn;
    stressChurn.label = "BVH Stress: 100k Churn";
    stressChurn.filepath = "bvh-stress-churn";
    stressChurn.group = "Scenes";
    stressChurn.triangleCount = 0;
    stressChurn.materialCount = 8;
    stressChurn.fileSizeBytes = 0;
    stressChurn.kind = SceneSourceKind::BvhStressChurn;
    entries.push_back(stressChurn);

    // 0h. Add BVH Stress: SAH Torture as index 7
    SceneEntry stressSah;
    stressSah.label = "BVH Stress: SAH Torture";
    stressSah.filepath = "bvh-stress-sah";
    stressSah.group = "Scenes";
    stressSah.triangleCount = 0;
    stressSah.materialCount = 8;
    stressSah.fileSizeBytes = 0;
    stressSah.kind = SceneSourceKind::BvhStressSah;
    entries.push_back(stressSah);

    if (scenesDir.empty()) {
        return entries;
    }

    if (!fs::exists(scenesDir) || !fs::is_directory(scenesDir)) {
        Logger::warn("SceneRegistry: Directory '{}' does not exist.", scenesDir);
        return entries;
    }

    std::vector<SceneEntry> fileEntries;
    std::unordered_set<std::string> seenCanonicalPaths;
    std::unordered_set<std::string> seenLabels;
    const std::filesystem::path cachePath = getRegistryCachePath();
    RegistryCacheMap registryCache = loadRegistryCache(cachePath);
    bool cacheDirty = false;

    auto addUniqueEntry = [&](const SceneEntry& e) {
        std::error_code ec;
        std::string canon = fs::canonical(e.filepath, ec).string();
        if (canon.empty()) canon = e.filepath;
        if (seenCanonicalPaths.insert(canon).second) {
            if (seenLabels.insert(e.label).second) {
                fileEntries.push_back(e);
            }
        }
    };

    // 1. Scan standalone scenes directly under scenes/ (Showcase & USD)
    for (const auto& item : fs::directory_iterator(scenesDir)) {
        if (item.is_regular_file()) {
            std::error_code ec;
            if (fs::file_size(item.path(), ec) < 100) {
                continue; // Skip broken symlinks / small text stubs
            }
            std::string ext = item.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return std::tolower(c); });
            if (ext == ".glb" || ext == ".gltf" || ext == ".usd" || ext == ".usda" || ext == ".usdc") {
                std::string stem = item.path().stem().string();
                std::string lowerStem = stem;
                std::transform(lowerStem.begin(), lowerStem.end(), lowerStem.begin(), [](unsigned char c) { return std::tolower(c); });
                if (lowerStem == "scanlands") {
                    continue; // In-development testbed: not included in default scene registry
                }
                std::string label = formatSceneName(stem);
                if (UsdLoader::isUsdFile(item.path().string()) &&
                    UsdPayloadSectorSource::isUsdPayloadWorldStage(item.path().string())) {
                    SceneEntry e{};
                    e.label = label;
                    e.filepath = item.path().string();
                    e.group = "Scenes";
                    e.materialCount = 8;
                    e.fileSizeBytes = fs::file_size(item.path(), ec);
                    e.kind = SceneSourceKind::UsdPayloadWorld;
                    addUniqueEntry(e);
                } else {
                    SceneEntry e{ label, item.path().string(), "Scenes" };
                    if (populateSceneMetadata(e, registryCache, cacheDirty)) {
                        addUniqueEntry(e);
                    }
                }
            }
        }
    }

    // 2. Scan subdirectories (scenes/<name>/)
    for (const auto& item : fs::directory_iterator(scenesDir)) {
        if (item.is_directory()) {
            std::string dirName = item.path().filename().string();
            std::string lowerDir = dirName;
            std::transform(lowerDir.begin(), lowerDir.end(), lowerDir.begin(), [](unsigned char c) { return std::tolower(c); });
            if (lowerDir == "scanlands") {
                continue; // In-development testbed: not included in default scene registry
            }
            std::string dirTitle = formatSceneName(dirName);

            // Cooked Open-World directory check (contains world.pwmanifest)
            const fs::path cookedManifest = item.path() / "world.pwmanifest";
            if (fs::exists(cookedManifest)) {
                std::error_code mEc;
                SceneEntry e{};
                e.label = dirTitle;
                e.filepath = item.path().string();
                e.group = "Scenes";
                e.materialCount = 12;
                e.fileSizeBytes = fs::file_size(cookedManifest, mEc);
                e.kind = SceneSourceKind::CookedWorld;
                addUniqueEntry(e);
                continue;
            }

            // Look for extended and core models or usd scenes
            fs::path extGlb = item.path() / (dirName + "_extended.glb");
            fs::path coreGlb = item.path() / (dirName + "_core.glb");
            fs::path usdScene;

            // Handle underscore variations (e.g. coffee-maker vs coffee_maker)
            std::string underscoreDir = dirName;
            std::replace(underscoreDir.begin(), underscoreDir.end(), '-', '_');
            if (!fs::exists(extGlb)) extGlb = item.path() / (underscoreDir + "_extended.glb");
            if (!fs::exists(coreGlb)) coreGlb = item.path() / (underscoreDir + "_core.glb");

            // Priority for primary USD: .usdc (binary crate), then .usd, then .usda
            for (const auto& ext : {".usdc", ".usd", ".usda"}) {
                fs::path p1 = item.path() / (dirName + ext);
                if (fs::exists(p1)) { usdScene = p1; break; }
                fs::path p2 = item.path() / (underscoreDir + ext);
                if (fs::exists(p2)) { usdScene = p2; break; }
            }

            bool hasExt = fs::exists(extGlb);
            bool hasCore = fs::exists(coreGlb);
            bool hasUsd = !usdScene.empty();

            if (hasUsd) {
                if (UsdPayloadSectorSource::isUsdPayloadWorldStage(usdScene.string())) {
                    std::error_code uEc;
                    SceneEntry e{};
                    e.label = dirTitle;
                    e.filepath = usdScene.string();
                    e.group = "Scenes";
                    e.materialCount = 8;
                    e.fileSizeBytes = fs::file_size(usdScene, uEc);
                    e.kind = SceneSourceKind::UsdPayloadWorld;
                    addUniqueEntry(e);
                } else {
                    SceneEntry e{ dirTitle, usdScene.string(), "Scenes" };
                    if (populateSceneMetadata(e, registryCache, cacheDirty)) {
                        addUniqueEntry(e);
                    }
                }
            }

            // For research scenes, prefer the full-fidelity extended model, falling back to core
            if (hasExt) {
                SceneEntry e{ dirTitle, extGlb.string(), "Scenes" };
                if (populateSceneMetadata(e, registryCache, cacheDirty)) {
                    addUniqueEntry(e);
                }
            } else if (hasCore) {
                SceneEntry e{ dirTitle, coreGlb.string(), "Scenes" };
                if (populateSceneMetadata(e, registryCache, cacheDirty)) {
                    addUniqueEntry(e);
                }
            }

            // Also check for any other distinct glb/gltf/usd files in this directory (e.g. Bistro Interior vs Exterior)
            for (const auto& subItem : fs::directory_iterator(item.path())) {
                if (subItem.is_regular_file()) {
                    std::error_code ec;
                    if (fs::file_size(subItem.path(), ec) < 100) {
                        continue; // Skip Windows Git symlink text files (e.g. 17-byte ClassicCar.usdc)
                    }
                    std::string subExt = subItem.path().extension().string();
                    std::transform(subExt.begin(), subExt.end(), subExt.begin(), [](unsigned char c) { return std::tolower(c); });
                    if (subExt == ".glb" || subExt == ".gltf" || subExt == ".usd" || subExt == ".usda" || subExt == ".usdc") {
                        if (subItem.path() != extGlb && subItem.path() != coreGlb && subItem.path() != usdScene) {
                            std::string subStem = subItem.path().stem().string();

                            // Skip alternate file formats or instanced duplicates of already registered primary scenes
                            if (hasUsd && (subStem == usdScene.stem().string() || subStem == dirName || subStem == underscoreDir ||
                                           subStem.ends_with("_instanced") || subStem.ends_with("-instanced"))) {
                                continue;
                            }
                            if ((hasExt || hasCore) && (subStem == dirName || subStem == underscoreDir ||
                                                        subStem.ends_with("_core") || subStem.ends_with("_extended"))) {
                                continue;
                            }

                            std::string labelName;
                            if (subStem.rfind(dirName, 0) == 0 || subStem.rfind(underscoreDir, 0) == 0) {
                                labelName = formatSceneName(subStem);
                            } else {
                                labelName = dirTitle + " - " + formatSceneName(subStem);
                            }
                            if (labelName == dirTitle || seenLabels.contains(labelName)) {
                                continue;
                            }
                            if (UsdLoader::isUsdFile(subItem.path().string()) &&
                                UsdPayloadSectorSource::isUsdPayloadWorldStage(subItem.path().string())) {
                                SceneEntry e{};
                                e.label = labelName;
                                e.filepath = subItem.path().string();
                                e.group = "Scenes";
                                e.materialCount = 8;
                                e.fileSizeBytes = fs::file_size(subItem.path(), ec);
                                e.kind = SceneSourceKind::UsdPayloadWorld;
                                addUniqueEntry(e);
                            } else {
                                SceneEntry e{ labelName, subItem.path().string(), "Scenes" };
                                if (populateSceneMetadata(e, registryCache, cacheDirty)) {
                                    addUniqueEntry(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Sort file entries alphabetically within the unified "Scenes" group
    std::sort(fileEntries.begin(), fileEntries.end(), [](const SceneEntry& a, const SceneEntry& b) {
        return a.label < b.label;
    });

    entries.insert(entries.end(), fileEntries.begin(), fileEntries.end());

    // Disambiguate any duplicate scene labels using a concise format/kind tag
    std::unordered_map<std::string, int> labelCounts;
    for (const auto& e : entries) {
        labelCounts[e.label]++;
    }
    auto disambigTag = [](const SceneEntry& e) -> const char* {
        switch (e.kind) {
            case SceneSourceKind::CookedWorld: return "Cooked";
            case SceneSourceKind::UsdPayloadWorld: return "USD World";
            case SceneSourceKind::ProceduralWorld:
            case SceneSourceKind::BvhStressChurn:
            case SceneSourceKind::BvhStressSah:
                return "Procedural";
            case SceneSourceKind::StaticAsset:
            default:
                if (UsdLoader::isUsdFile(e.filepath)) return "USD";
                if (e.filepath.find('.') == std::string::npos) return "Procedural";
                return "glTF";
        }
    };
    for (auto& e : entries) {
        if (labelCounts[e.label] > 1) {
            e.label += std::string(" (") + disambigTag(e) + ")";
        }
    }

    if (cacheDirty) {
        saveRegistryCache(cachePath, registryCache);
    }

    Logger::info("SceneRegistry: Discovered and indexed {} canonical scene(s) in '{}':", entries.size(), scenesDir);
    for (size_t i = 0; i < entries.size(); ++i) {
        Logger::info("  Scene #{:02d}: [{}] {} ({})", i + 1, entries[i].group, entries[i].label, entries[i].filepath.empty() ? "Built-in" : entries[i].filepath);
    }
    return entries;
}

} // namespace pathways
