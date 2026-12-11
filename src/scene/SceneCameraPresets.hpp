#pragma once

#include "scene/CameraPath.hpp"
#include "scene/ProceduralScene.hpp"

#include <glm/glm.hpp>
#include <filesystem>
#include <memory>
#include <string>

namespace pathways {

struct StaticCameraPreset {
    bool valid = false;
    glm::vec3 position{ 0.0f, 1.0f, 2.7f };
    glm::vec3 target{ 0.0f, 1.0f, 0.0f };
    glm::vec3 up{ 0.0f, 1.0f, 0.0f };
    float fov = 45.0f;
};

enum class DemoCameraMode {
    Auto = 0,
    Path,
    Orbit,
    Slider,
    Static
};

enum class DemoMotionStyle {
    HoldGlide = 0,
    Continuous
};

struct DemoCameraPreset {
    bool valid = false;
    DemoCameraMode mode = DemoCameraMode::Auto;
    float durationSeconds = 20.0f;
    float arcDegrees = 45.0f;
    float holdSeconds = 4.0f;
    bool hasExplicitPivot = false;
    glm::vec3 pivot{ 0.0f };
    std::unique_ptr<CameraPath> path;
};

struct SceneCameraPreset {
    std::string sceneKey;
    std::string sourcePath;
    StaticCameraPreset staticCam;
    DemoCameraPreset demoCam;
};

struct RoomClearanceProbe {
    float left = 4.0f;
    float right = 4.0f;
    float forward = 4.0f;
    float backward = 4.0f;
    float up = 4.0f;
    float down = 4.0f;
};

class SceneCameraPresets {
public:
    static std::string canonicalSceneKey(const std::string& scenePath);

    static SceneCameraPreset loadForScene(
        const std::string& scenePath,
        const std::filesystem::path& scenesDir
    );

    static std::filesystem::path defaultSidecarWritePath(
        const std::string& scenePath,
        const std::filesystem::path& scenesDir
    );

    static RoomClearanceProbe probeClearance(
        const SceneData& scene,
        const glm::vec3& origin,
        const glm::vec3& front,
        const glm::vec3& right,
        const glm::vec3& up,
        float maxProbeDist = 4.0f
    );

    static std::unique_ptr<CameraPath> buildDemoPath(
        const SceneData& scene,
        const SceneCameraPreset& preset,
        const glm::vec3& basePos,
        const glm::vec3& baseTarget,
        float baseFov,
        float durationSeconds,
        float orbitArcOverrideDeg,
        DemoMotionStyle motionStyle,
        std::string* outResolvedMode = nullptr
    );

    static bool saveSidecar(
        const std::string& targetPath,
        const SceneCameraPreset& preset
    );
};

} // namespace pathways
