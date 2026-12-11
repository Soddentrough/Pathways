#include "scene/SceneCameraPresets.hpp"
#include "core/Logger.hpp"
#include "utils/MiniJson.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <vector>

namespace pathways {

namespace {

std::string toLowerAscii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

std::string normalizeToken(const std::string& raw) {
    std::string spaced;
    spaced.reserve(raw.size() + 8);
    for (size_t i = 0; i < raw.size(); ++i) {
        char c = raw[i];
        if (c == '-' || c == ' ') {
            spaced.push_back('_');
        } else {
            if (i > 0 && std::islower(static_cast<unsigned char>(raw[i - 1])) &&
                std::isupper(static_cast<unsigned char>(c))) {
                spaced.push_back('_');
            }
            spaced.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    auto stripSuffix = [&](const std::string& suffix) {
        if (spaced.size() > suffix.size() &&
            spaced.compare(spaced.size() - suffix.size(), suffix.size(), suffix) == 0) {
            spaced.erase(spaced.size() - suffix.size());
        }
    };
    stripSuffix("_extended");
    stripSuffix("_core");
    return spaced;
}

bool parseVec3Val(const JsonVal& obj, const char* key, glm::vec3& out) {
    if (!obj.contains(key) || !obj.at(key).is_array()) return false;
    const auto& arr = obj.at(key).arr;
    if (arr.size() < 3) return false;
    if (!arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) return false;
    out = glm::vec3(arr[0].as_float(), arr[1].as_float(), arr[2].as_float());
    return true;
}

DemoCameraMode parseDemoMode(const std::string& raw) {
    std::string m = toLowerAscii(raw);
    if (m == "path") return DemoCameraMode::Path;
    if (m == "orbit") return DemoCameraMode::Orbit;
    if (m == "slider" || m == "dolly") return DemoCameraMode::Slider;
    if (m == "static" || m == "none") return DemoCameraMode::Static;
    return DemoCameraMode::Auto;
}

std::unique_ptr<CameraPath> cloneCameraPath(const CameraPath& src) {
    auto copy = std::make_unique<CameraPath>(src.getName(), src.getInterpolation());
    copy->setLoop(src.isLoop());
    for (const auto& kf : src.getKeyframes()) {
        copy->addKeyframe(kf);
    }
    return copy;
}

std::unique_ptr<CameraPath> parseCameraPathFromDemoObj(const JsonVal& demoObj, const std::string& defaultName) {
    if (!demoObj.contains("keyframes") || !demoObj.at("keyframes").is_array()) {
        return nullptr;
    }
    std::string name = demoObj.contains("name") ? demoObj.at("name").as_string(defaultName) : defaultName;
    PathInterpolation interp = PathInterpolation::CatmullRom;
    if (demoObj.contains("interpolation") && demoObj.at("interpolation").is_string()) {
        std::string modeStr = toLowerAscii(demoObj.at("interpolation").strVal);
        if (modeStr == "bezier") interp = PathInterpolation::Bezier;
        else if (modeStr == "linear") interp = PathInterpolation::Linear;
    }
    auto path = std::make_unique<CameraPath>(name, interp);
    path->setLoop(demoObj.contains("loop") ? demoObj.at("loop").as_bool(true) : true);

    for (const auto& elem : demoObj.at("keyframes").arr) {
        if (!elem.is_object()) continue;
        CameraKeyframe kf{};
        if (elem.contains("time") && elem.at("time").is_number()) {
            kf.time = elem.at("time").as_float();
        }
        parseVec3Val(elem, "position", kf.position) || parseVec3Val(elem, "pos", kf.position);
        parseVec3Val(elem, "target", kf.target) || parseVec3Val(elem, "look_at", kf.target);
        kf.up = glm::vec3(0.0f, 1.0f, 0.0f);
        parseVec3Val(elem, "up", kf.up);
        if (glm::length(kf.up) > 1e-4f) kf.up = glm::normalize(kf.up);
        else kf.up = glm::vec3(0.0f, 1.0f, 0.0f);
        kf.fov = elem.contains("fov") ? elem.at("fov").as_float(45.0f) : 45.0f;
        parseVec3Val(elem, "inTangent", kf.inTangent);
        parseVec3Val(elem, "outTangent", kf.outTangent);
        parseVec3Val(elem, "targetInTangent", kf.targetInTangent);
        parseVec3Val(elem, "targetOutTangent", kf.targetOutTangent);
        path->addKeyframe(kf);
    }
    if (!path->isValid()) {
        return nullptr;
    }
    return path;
}

void mergePresetJsonObj(const JsonVal& obj, SceneCameraPreset& out, const std::string& sourceTag) {
    if (!obj.is_object()) return;

    if (!out.staticCam.valid && obj.contains("static") && obj.at("static").is_object()) {
        const auto& st = obj.at("static");
        StaticCameraPreset sc{};
        if (parseVec3Val(st, "position", sc.position) && parseVec3Val(st, "target", sc.target)) {
            sc.up = glm::vec3(0.0f, 1.0f, 0.0f);
            parseVec3Val(st, "up", sc.up);
            if (glm::length(sc.up) > 1e-4f) sc.up = glm::normalize(sc.up);
            else sc.up = glm::vec3(0.0f, 1.0f, 0.0f);
            sc.fov = st.contains("fov") ? std::clamp(st.at("fov").as_float(45.0f), 10.0f, 140.0f) : 45.0f;
            sc.valid = true;
            out.staticCam = sc;
            if (out.sourcePath.empty()) out.sourcePath = sourceTag;
        }
    }

    if (!out.demoCam.valid && obj.contains("demo") && obj.at("demo").is_object()) {
        const auto& dm = obj.at("demo");
        DemoCameraPreset dc{};
        dc.valid = true;
        if (dm.contains("mode") && dm.at("mode").is_string()) {
            dc.mode = parseDemoMode(dm.at("mode").strVal);
        }
        if (dm.contains("duration") && dm.at("duration").is_number()) {
            dc.durationSeconds = std::max(1.0f, dm.at("duration").as_float(20.0f));
        }
        if (dm.contains("arc_degrees") && dm.at("arc_degrees").is_number()) {
            dc.arcDegrees = std::clamp(dm.at("arc_degrees").as_float(45.0f), 1.0f, 360.0f);
        }
        if (dm.contains("hold_seconds") && dm.at("hold_seconds").is_number()) {
            dc.holdSeconds = std::max(0.0f, dm.at("hold_seconds").as_float(4.0f));
        }
        if (parseVec3Val(dm, "pivot", dc.pivot)) {
            dc.hasExplicitPivot = true;
        }
        auto parsedPath = parseCameraPathFromDemoObj(dm, out.sceneKey + "_demo");
        if (parsedPath) {
            dc.path = std::move(parsedPath);
            if (dc.mode == DemoCameraMode::Auto) {
                dc.mode = DemoCameraMode::Path;
            }
        }
        out.demoCam = std::move(dc);
        if (out.sourcePath.empty()) out.sourcePath = sourceTag;
    }
}

bool readFileText(const std::filesystem::path& p, std::string& outText) {
    std::error_code ec;
    if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
        return false;
    }
    std::ifstream in(p);
    if (!in.is_open()) return false;
    std::ostringstream ss;
    ss << in.rdbuf();
    outText = ss.str();
    return !outText.empty();
}

// Double-sided Moller-Trumbore ray-triangle intersection (both front & back walls count as boundaries)
bool intersectRayTriDoubleSided(
    const glm::vec3& orig, const glm::vec3& dir,
    const glm::vec3& v0, const glm::vec3& v1, const glm::vec3& v2,
    float maxT, float& outT
) {
    const glm::vec3 e1 = v1 - v0;
    const glm::vec3 e2 = v2 - v0;
    const glm::vec3 h = glm::cross(dir, e2);
    const float a = glm::dot(e1, h);
    if (std::abs(a) < 1e-7f) return false;

    const float f = 1.0f / a;
    const glm::vec3 s = orig - v0;
    const float u = f * glm::dot(s, h);
    if (u < 0.0f || u > 1.0f) return false;

    const glm::vec3 q = glm::cross(s, e1);
    const float v = f * glm::dot(dir, q);
    if (v < 0.0f || u + v > 1.0f) return false;

    const float t = f * glm::dot(e2, q);
    if (t > 0.02f && t < maxT) {
        outT = t;
        return true;
    }
    return false;
}

} // namespace

std::string SceneCameraPresets::canonicalSceneKey(const std::string& scenePath) {
    std::string lower = toLowerAscii(scenePath);
    if (lower.empty() || lower == "cornell-box" || lower == "cornell_box" ||
        lower == "procedural:cornell-box" || lower == "procedural:cornell_box" ||
        lower == "cornell box" || lower == "default") {
        return "cornell_box";
    }
    if (lower == "many-lights" || lower == "many_lights" || lower == "procedural:many-lights" ||
        lower == "many-lights (64 lights)") {
        return "many_lights";
    }
    if (lower == "cyber-city" || lower == "cyber_city" || lower == "procedural:cyber-city" ||
        lower == "procedural:cyber_city" || lower == "procedural cyber city" || lower == "cyber city") {
        return "cyber_city";
    }
    if (lower == "infinity-mirror" || lower == "infinity_mirror" || lower == "procedural:infinity-mirror" ||
        lower == "procedural:infinity_mirror" || lower == "infinity mirror" || lower == "procedural infinity mirror") {
        return "infinity_mirror";
    }
    if (lower == "mineshaft" || lower == "mine-shaft" || lower == "mine_shaft" ||
        lower == "procedural:mineshaft" || lower == "mineshaft coaster") {
        return "mineshaft";
    }
    std::filesystem::path p(scenePath);
    return normalizeToken(p.stem().string());
}

SceneCameraPreset SceneCameraPresets::loadForScene(
    const std::string& scenePath,
    const std::filesystem::path& scenesDir
) {
    SceneCameraPreset preset;
    preset.sceneKey = canonicalSceneKey(scenePath);

    std::filesystem::path sp(scenePath);
    std::filesystem::path baseDir = scenesDir.empty() ? std::filesystem::path("scenes") : scenesDir;
    std::string stem = sp.stem().string();
    std::string dirName = sp.has_parent_path() ? sp.parent_path().filename().string() : "";

    // 1. Per-scene authored sidecar JSONs
    std::vector<std::filesystem::path> sidecarCandidates;
    std::error_code ec;
    if (sp.has_parent_path() && std::filesystem::exists(sp.parent_path(), ec)) {
        std::filesystem::path assetDir = sp.parent_path();
        if (!stem.empty()) sidecarCandidates.push_back(assetDir / (stem + "_camera.json"));
        if (!dirName.empty()) sidecarCandidates.push_back(assetDir / (dirName + "_camera.json"));
        sidecarCandidates.push_back(assetDir / "camera.json");
    } else {
        sidecarCandidates.push_back(baseDir / "procedural" / (preset.sceneKey + "_camera.json"));
    }

    for (const auto& cand : sidecarCandidates) {
        std::string txt;
        if (readFileText(cand, txt)) {
            try {
                MiniJsonParser parser(txt);
                JsonVal root = parser.parseVal();
                mergePresetJsonObj(root, preset, cand.string());
            } catch (const std::exception& e) {
                Logger::warn("SceneCameraPresets: Failed parsing '{}': {}", cand.string(), e.what());
            }
        }
    }

    // 2. Shared catalog <scenesDir>/scene_cameras.json
    if (!preset.staticCam.valid || !preset.demoCam.valid) {
        std::filesystem::path catalogPath = baseDir / "scene_cameras.json";
        std::string catalogTxt;
        if (readFileText(catalogPath, catalogTxt)) {
            try {
                MiniJsonParser parser(catalogTxt);
                JsonVal root = parser.parseVal();
                const JsonVal& table = root.contains("scenes") ? root.at("scenes") : root;
                if (table.is_object()) {
                    std::vector<std::string> lookupKeys = {
                        preset.sceneKey,
                        toLowerAscii(stem),
                        normalizeToken(stem),
                        toLowerAscii(dirName),
                        normalizeToken(dirName)
                    };
                    for (const auto& k : lookupKeys) {
                        if (!k.empty() && table.contains(k)) {
                            mergePresetJsonObj(table.at(k), preset, catalogPath.string() + "#" + k);
                        }
                    }
                }
            } catch (const std::exception& e) {
                Logger::warn("SceneCameraPresets: Failed parsing '{}': {}", catalogPath.string(), e.what());
            }
        }
    }

    // 3. Auto-discover existing *_flight.json trajectories if demoCam still unset
    if (!preset.demoCam.valid) {
        std::vector<std::filesystem::path> flightCandidates;
        if (sp.has_parent_path()) {
            std::filesystem::path assetDir = sp.parent_path();
            if (!stem.empty()) flightCandidates.push_back(assetDir / (stem + "_flight.json"));
            if (!dirName.empty()) {
                flightCandidates.push_back(assetDir / (dirName + "_flight.json"));
                std::string underDir = dirName;
                std::replace(underDir.begin(), underDir.end(), '-', '_');
                flightCandidates.push_back(assetDir / (underDir + "_flight.json"));
            }
        }
        if (preset.sceneKey == "cyber_city") {
            flightCandidates.push_back(baseDir / "cyber_city" / "cyber_city_flight.json");
        }
        for (const auto& fc : flightCandidates) {
            std::error_code ec;
            if (std::filesystem::exists(fc, ec)) {
                auto flightPath = CameraPath::loadFromFile(fc.string());
                if (flightPath && flightPath->isValid()) {
                    preset.demoCam.valid = true;
                    preset.demoCam.mode = DemoCameraMode::Path;
                    preset.demoCam.path = std::move(flightPath);
                    if (preset.sourcePath.empty()) preset.sourcePath = fc.string();
                    break;
                }
            }
        }
    }

    return preset;
}

std::filesystem::path SceneCameraPresets::defaultSidecarWritePath(
    const std::string& scenePath,
    const std::filesystem::path& scenesDir
) {
    std::filesystem::path sp(scenePath);
    std::filesystem::path baseDir = scenesDir.empty() ? std::filesystem::path("scenes") : scenesDir;
    std::error_code ec;
    if (!scenePath.empty() && std::filesystem::exists(sp, ec) && sp.has_parent_path()) {
        return sp.parent_path() / (sp.stem().string() + "_camera.json");
    }
    return baseDir / "procedural" / (canonicalSceneKey(scenePath) + "_camera.json");
}

RoomClearanceProbe SceneCameraPresets::probeClearance(
    const SceneData& scene,
    const glm::vec3& origin,
    const glm::vec3& front,
    const glm::vec3& right,
    const glm::vec3& up,
    float maxProbeDist
) {
    RoomClearanceProbe res;
    res.left = maxProbeDist;
    res.right = maxProbeDist;
    res.forward = maxProbeDist;
    res.backward = maxProbeDist;
    res.up = maxProbeDist;
    res.down = maxProbeDist;

    if (scene.triangles.empty() || maxProbeDist <= 0.05f) {
        return res;
    }

    // Skip brute-force CPU scan on large procedural city / multi-instance foliage worlds (> 64 instances)
    if (!scene.instances.empty() && scene.instances.size() > 64) {
        return res;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const glm::vec3 dirs[6] = {
        -glm::normalize(right),
         glm::normalize(right),
         glm::normalize(front),
        -glm::normalize(front),
         glm::normalize(up),
        -glm::normalize(up)
    };
    float minDists[6] = {
        maxProbeDist, maxProbeDist, maxProbeDist,
        maxProbeDist, maxProbeDist, maxProbeDist
    };

    const glm::vec3 boxMin = origin - glm::vec3(maxProbeDist);
    const glm::vec3 boxMax = origin + glm::vec3(maxProbeDist);

    if (scene.instances.empty()) {
        for (const auto& tri : scene.triangles) {
            const glm::vec3 p0 = glm::vec3(tri.v0.position);
            const glm::vec3 p1 = glm::vec3(tri.v1.position);
            const glm::vec3 p2 = glm::vec3(tri.v2.position);
            const glm::vec3 tMin = glm::min(p0, glm::min(p1, p2));
            const glm::vec3 tMax = glm::max(p0, glm::max(p1, p2));
            if (tMax.x < boxMin.x || tMin.x > boxMax.x ||
                tMax.y < boxMin.y || tMin.y > boxMax.y ||
                tMax.z < boxMin.z || tMin.z > boxMax.z) {
                continue;
            }
            for (int r = 0; r < 6; ++r) {
                float hitT = 0.0f;
                if (intersectRayTriDoubleSided(origin, dirs[r], p0, p1, p2, minDists[r], hitT)) {
                    minDists[r] = hitT;
                }
            }
        }
    } else if (!scene.blasRanges.empty()) {
        for (const auto& inst : scene.instances) {
            if (inst.blasIndex >= scene.blasRanges.size()) continue;
            const auto& br = scene.blasRanges[inst.blasIndex];
            const glm::mat4& M = inst.transform;
            const uint32_t endIdx = std::min<uint32_t>(br.firstTriangle + br.triangleCount,
                                                       static_cast<uint32_t>(scene.triangles.size()));
            for (uint32_t ti = br.firstTriangle; ti < endIdx; ++ti) {
                const auto& tri = scene.triangles[ti];
                const glm::vec3 p0 = glm::vec3(M * glm::vec4(glm::vec3(tri.v0.position), 1.0f));
                const glm::vec3 p1 = glm::vec3(M * glm::vec4(glm::vec3(tri.v1.position), 1.0f));
                const glm::vec3 p2 = glm::vec3(M * glm::vec4(glm::vec3(tri.v2.position), 1.0f));
                const glm::vec3 tMin = glm::min(p0, glm::min(p1, p2));
                const glm::vec3 tMax = glm::max(p0, glm::max(p1, p2));
                if (tMax.x < boxMin.x || tMin.x > boxMax.x ||
                    tMax.y < boxMin.y || tMin.y > boxMax.y ||
                    tMax.z < boxMin.z || tMin.z > boxMax.z) {
                    continue;
                }
                for (int r = 0; r < 6; ++r) {
                    float hitT = 0.0f;
                    if (intersectRayTriDoubleSided(origin, dirs[r], p0, p1, p2, minDists[r], hitT)) {
                        minDists[r] = hitT;
                    }
                }
            }
        }
    }

    res.left = minDists[0];
    res.right = minDists[1];
    res.forward = minDists[2];
    res.backward = minDists[3];
    res.up = minDists[4];
    res.down = minDists[5];

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    Logger::info("SceneCameraPresets: Clearance probe ({:.2f}ms) -> L={:.2f}m, R={:.2f}m, F={:.2f}m, B={:.2f}m, U={:.2f}m, D={:.2f}m",
                 ms, res.left, res.right, res.forward, res.backward, res.up, res.down);
    return res;
}

std::unique_ptr<CameraPath> SceneCameraPresets::buildDemoPath(
    const SceneData& scene,
    const SceneCameraPreset& preset,
    const glm::vec3& basePos,
    const glm::vec3& baseTarget,
    float baseFov,
    float durationSeconds,
    float orbitArcOverrideDeg,
    DemoMotionStyle motionStyle,
    std::string* outResolvedMode
) {
    const float dur = std::max(4.0f, durationSeconds > 1.0f ? durationSeconds : 20.0f);
    const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);

    // Priority 1: Authored keyframe trajectory (*_camera.json or *_flight.json)
    if (preset.demoCam.valid && preset.demoCam.mode == DemoCameraMode::Path &&
        preset.demoCam.path && preset.demoCam.path->isValid()) {
        if (outResolvedMode) *outResolvedMode = "authored-path";
        return cloneCameraPath(*preset.demoCam.path);
    }

    // Priority 2: Explicit static demo mode
    if (preset.demoCam.valid && preset.demoCam.mode == DemoCameraMode::Static) {
        if (outResolvedMode) *outResolvedMode = "static";
        auto p = std::make_unique<CameraPath>("AutoStatic", PathInterpolation::Linear);
        p->setLoop(true);
        p->addKeyframe({ 0.0f, basePos, baseTarget, worldUp, baseFov });
        p->addKeyframe({ dur,  basePos, baseTarget, worldUp, baseFov });
        return p;
    }

    // Priority 3: Classify single standalone subject vs enclosed interior
    const bool hasBounds = glm::length(scene.boundsMax - scene.boundsMin) > 1e-4f;
    const bool insideRoomBounds = hasBounds &&
        basePos.x >= scene.boundsMin.x && basePos.x <= scene.boundsMax.x &&
        basePos.y >= scene.boundsMin.y && basePos.y <= scene.boundsMax.y &&
        basePos.z >= scene.boundsMin.z && basePos.z <= scene.boundsMax.z;
    const bool hasFocalBox = glm::length(scene.focalBoundsMax - scene.focalBoundsMin) > 1e-4f;
    const glm::vec3 focalCenter = hasFocalBox
        ? 0.5f * (scene.focalBoundsMin + scene.focalBoundsMax)
        : scene.centralTarget;
    const float camToCenterDist = glm::length(basePos - focalCenter);
    const bool isStandaloneSubject = !insideRoomBounds && hasFocalBox && (camToCenterDist > scene.focalRadius * 0.95f);

    DemoCameraMode resolvedMode = preset.demoCam.valid ? preset.demoCam.mode : DemoCameraMode::Auto;
    if (resolvedMode == DemoCameraMode::Auto) {
        resolvedMode = isStandaloneSubject ? DemoCameraMode::Orbit : DemoCameraMode::Slider;
    }

    const float holdSec = (motionStyle == DemoMotionStyle::HoldGlide)
        ? std::clamp(preset.demoCam.valid ? preset.demoCam.holdSeconds : dur * 0.22f, 0.0f, dur * 0.32f)
        : 0.0f;
    const float glideDur = std::max(1.0f, dur - 2.0f * holdSec);

    if (resolvedMode == DemoCameraMode::Orbit) {
        if (outResolvedMode) *outResolvedMode = "auto-object-orbit";
        const bool hasAuthoredTarget = (scene.hasCamera || preset.staticCam.valid) && glm::length(baseTarget - basePos) > 0.1f;
        const glm::vec3 pivot = preset.demoCam.hasExplicitPivot
            ? preset.demoCam.pivot
            : (hasAuthoredTarget ? baseTarget : focalCenter);
        const float arcDeg = (orbitArcOverrideDeg > 0.0f)
            ? orbitArcOverrideDeg
            : (preset.demoCam.valid ? preset.demoCam.arcDegrees : 45.0f);
        const glm::vec3 baseOffset = basePos - pivot;
        const float radius = std::max(glm::length(baseOffset), 0.25f);
        const float halfArcRad = glm::radians(0.5f * arcDeg);

        auto path = std::make_unique<CameraPath>("AutoSubjectOrbit", PathInterpolation::CatmullRom);
        path->setLoop(true);

        auto evalOrbitPose = [&](float yawRad, float elevFactor) {
            float cy = std::cos(yawRad);
            float sy = std::sin(yawRad);
            glm::vec3 rot(
                baseOffset.x * cy + baseOffset.z * sy,
                baseOffset.y + 0.012f * radius * elevFactor,
                -baseOffset.x * sy + baseOffset.z * cy
            );
            return pivot + rot;
        };

        if (holdSec > 0.05f) {
            // Start at authored 0 deg hero pose and hold so Pure MC converges cleanly
            path->addKeyframe({ 0.0f, basePos, pivot, worldUp, baseFov });
            path->addKeyframe({ holdSec, basePos, pivot, worldUp, baseFov });
            // Smooth cosine-eased glide across +arc -> -0.5*arc (second hero three-quarter view)
            constexpr int kGlideSteps = 8;
            for (int i = 1; i <= kGlideSteps; ++i) {
                float u = static_cast<float>(i) / static_cast<float>(kGlideSteps);
                // Smooth ease-in-out S-curve from 0 -> +halfArcRad (or -halfArcRad at u=1 for crisp 3/4 view)
                float ease = 0.5f - 0.5f * std::cos(3.14159265f * u);
                // Sweep cleanly 0 -> +arcDeg*0.5 -> +arcDeg (ending at 2*halfArcRad? Better: 0 -> +halfArcRad or -halfArcRad)
                float yaw = halfArcRad * ease * 1.6f; // ~36 deg hero orbit from default pose
                float elev = std::sin(3.14159265f * u);
                float t = holdSec + u * glideDur;
                path->addKeyframe({ t, evalOrbitPose(yaw, elev), pivot, worldUp, baseFov });
            }
            glm::vec3 endPos = evalOrbitPose(halfArcRad * 1.6f, 0.0f);
            path->addKeyframe({ dur, endPos, pivot, worldUp, baseFov });
        } else {
            // Continuous loop starting cleanly on the default hero pose (0 -> +halfArc -> 0 -> -halfArc -> 0)
            constexpr int kSteps = 12;
            for (int i = 0; i <= kSteps; ++i) {
                float u = static_cast<float>(i) / static_cast<float>(kSteps);
                float ang = halfArcRad * std::sin(2.0f * 3.14159265f * u);
                float elev = 0.5f * (1.0f - std::cos(2.0f * 3.14159265f * u));
                path->addKeyframe({ u * dur, evalOrbitPose(ang, elev), pivot, worldUp, baseFov });
            }
        }
        return path;
    }

    // Room / Interior Clearance-Probed Slider
    if (outResolvedMode) *outResolvedMode = "auto-interior-slider";
    glm::vec3 front = baseTarget - basePos;
    float focalDist = glm::length(front);
    if (focalDist > 1e-4f) {
        front /= focalDist;
    } else {
        front = glm::vec3(0.0f, 0.0f, -1.0f);
        focalDist = std::max(scene.focalDistance, 2.0f);
    }
    glm::vec3 right = glm::cross(front, worldUp);
    if (glm::length(right) < 1e-4f) right = glm::vec3(1.0f, 0.0f, 0.0f);
    else right = glm::normalize(right);
    const glm::vec3 camUp = glm::normalize(glm::cross(right, front));

    const float unitScale = (focalDist > 50.0f) ? (focalDist / 10.0f) : 1.0f;
    RoomClearanceProbe probe = probeClearance(scene, basePos, front, right, camUp, 4.0f * unitScale);
    const float margin = std::clamp(0.10f * focalDist, 0.28f * unitScale, 0.55f * unitScale);
    const float safeLeft  = std::clamp(probe.left     - margin, 0.0f, std::min(0.65f * unitScale, 0.14f * focalDist));
    const float safeRight = std::clamp(probe.right    - margin, 0.0f, std::min(0.65f * unitScale, 0.14f * focalDist));
    const float safeFwd   = std::clamp(probe.forward  - margin, 0.0f, std::min(0.75f * unitScale, 0.16f * focalDist));
    const float safeUp    = std::clamp(probe.up       - margin, 0.0f, std::min(0.16f * unitScale, 0.04f * focalDist));

    // Anchor target at a comfortable depth along view ray so parallax feels grounded
    const glm::vec3 lookPivot = basePos + front * std::max(focalDist, 2.0f * unitScale);
    const float panOffset = std::clamp(0.07f * focalDist, 0.12f * unitScale, 0.55f * unitScale);

    glm::vec3 poseA = basePos;
    glm::vec3 tgtA  = lookPivot;

    // Choose direction with greater lateral clearance first
    const bool preferRight = (safeRight >= safeLeft);
    const float primarySide = preferRight ? safeRight : -safeLeft;
    const float secondarySide = preferRight ? -safeLeft : safeRight;

    glm::vec3 poseMid = basePos
        + right * (0.65f * primarySide)
        + front * (0.45f * safeFwd)
        + camUp * (0.25f * safeUp);
    glm::vec3 tgtMid = lookPivot - right * (preferRight ? 0.5f * panOffset : -0.5f * panOffset);

    glm::vec3 poseB = (std::abs(secondarySide) > 0.10f)
        ? (basePos + right * (0.75f * secondarySide) + front * (0.55f * safeFwd) + camUp * (0.35f * safeUp))
        : (basePos + right * (0.85f * primarySide)   + front * (0.65f * safeFwd) + camUp * (0.30f * safeUp));
    glm::vec3 tgtB = (std::abs(secondarySide) > 0.10f)
        ? (lookPivot - right * (preferRight ? -0.65f * panOffset : 0.65f * panOffset))
        : (lookPivot - right * (preferRight ? 0.75f * panOffset : -0.75f * panOffset));

    // Ultra-tight doorway fallback (both left & right clearance < 0.10m): safe tripod pan + tiny dolly
    if (safeLeft < 0.10f && safeRight < 0.10f) {
        poseMid = basePos + front * (0.25f * safeFwd);
        tgtMid  = lookPivot + right * panOffset;
        poseB   = basePos + front * (0.45f * safeFwd);
        tgtB    = lookPivot - right * panOffset;
    }

    auto path = std::make_unique<CameraPath>("AutoInteriorSlider", PathInterpolation::CatmullRom);
    path->setLoop(true);

    if (holdSec > 0.05f) {
        path->addKeyframe({ 0.0f, poseA, tgtA, worldUp, baseFov });
        path->addKeyframe({ holdSec, poseA, tgtA, worldUp, baseFov });
        // Dense smooth ease-in/out waypoints along A -> Mid -> B so spline never overshoots into walls
        constexpr int kSteps = 8;
        for (int i = 1; i <= kSteps; ++i) {
            float u = static_cast<float>(i) / static_cast<float>(kSteps);
            float s = 0.5f - 0.5f * std::cos(3.14159265f * u);
            glm::vec3 pos = (s < 0.5f)
                ? glm::mix(poseA, poseMid, s * 2.0f)
                : glm::mix(poseMid, poseB, (s - 0.5f) * 2.0f);
            glm::vec3 tgt = (s < 0.5f)
                ? glm::mix(tgtA, tgtMid, s * 2.0f)
                : glm::mix(tgtMid, tgtB, (s - 0.5f) * 2.0f);
            path->addKeyframe({ holdSec + u * glideDur, pos, tgt, worldUp, baseFov });
        }
        path->addKeyframe({ dur, poseB, tgtB, worldUp, baseFov });
    } else {
        path->addKeyframe({ 0.0f,        poseA,   tgtA,   worldUp, baseFov });
        path->addKeyframe({ dur * 0.25f, poseMid, tgtMid, worldUp, baseFov });
        path->addKeyframe({ dur * 0.55f, poseB,   tgtB,   worldUp, baseFov });
        path->addKeyframe({ dur * 0.80f, poseMid, tgtMid, worldUp, baseFov });
        path->addKeyframe({ dur,         poseA,   tgtA,   worldUp, baseFov });
    }
    return path;
}

bool SceneCameraPresets::saveSidecar(const std::string& targetPath, const SceneCameraPreset& preset) {
    std::filesystem::path p(targetPath);
    std::error_code ec;
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::ofstream out(targetPath, std::ios::trunc);
    if (!out.is_open()) {
        Logger::error("SceneCameraPresets: Failed to open '{}' for writing.", targetPath);
        return false;
    }

    out << std::fixed << std::setprecision(4);
    out << "{\n";
    out << "  \"scene\": \"" << preset.sceneKey << "\"";

    if (preset.staticCam.valid) {
        out << ",\n  \"static\": {\n";
        out << "    \"position\": [" << preset.staticCam.position.x << ", " << preset.staticCam.position.y << ", " << preset.staticCam.position.z << "],\n";
        out << "    \"target\": [" << preset.staticCam.target.x << ", " << preset.staticCam.target.y << ", " << preset.staticCam.target.z << "],\n";
        out << "    \"up\": [" << preset.staticCam.up.x << ", " << preset.staticCam.up.y << ", " << preset.staticCam.up.z << "],\n";
        out << "    \"fov\": " << preset.staticCam.fov << "\n";
        out << "  }";
    }

    if (preset.demoCam.valid || (preset.demoCam.path && preset.demoCam.path->isValid())) {
        const char* modeStr = "auto";
        if (preset.demoCam.path && preset.demoCam.path->isValid()) modeStr = "path";
        else if (preset.demoCam.mode == DemoCameraMode::Orbit) modeStr = "orbit";
        else if (preset.demoCam.mode == DemoCameraMode::Slider) modeStr = "slider";
        else if (preset.demoCam.mode == DemoCameraMode::Static) modeStr = "static";

        out << ",\n  \"demo\": {\n";
        out << "    \"mode\": \"" << modeStr << "\"";
        if (preset.demoCam.path && preset.demoCam.path->isValid()) {
            const auto& kfs = preset.demoCam.path->getKeyframes();
            out << ",\n    \"interpolation\": \"catmull_rom\",\n";
            out << "    \"loop\": " << (preset.demoCam.path->isLoop() ? "true" : "false") << ",\n";
            out << "    \"keyframes\": [\n";
            for (size_t i = 0; i < kfs.size(); ++i) {
                const auto& kf = kfs[i];
                out << "      {\n";
                out << "        \"time\": " << kf.time << ",\n";
                out << "        \"position\": [" << kf.position.x << ", " << kf.position.y << ", " << kf.position.z << "],\n";
                out << "        \"target\": [" << kf.target.x << ", " << kf.target.y << ", " << kf.target.z << "],\n";
                out << "        \"up\": [" << kf.up.x << ", " << kf.up.y << ", " << kf.up.z << "],\n";
                out << "        \"fov\": " << kf.fov << "\n";
                out << "      }" << (i + 1 < kfs.size() ? "," : "") << "\n";
            }
            out << "    ]\n";
        } else {
            out << ",\n    \"duration\": " << preset.demoCam.durationSeconds << ",\n";
            out << "    \"arc_degrees\": " << preset.demoCam.arcDegrees << ",\n";
            out << "    \"hold_seconds\": " << preset.demoCam.holdSeconds << "\n";
        }
        out << "  }";
    }

    out << "\n}\n";
    out.close();
    Logger::info("SceneCameraPresets: Saved camera preset to '{}'.", targetPath);
    return true;
}

} // namespace pathways
