#pragma once

#include <SDL3/SDL.h>
#include <glm/glm.hpp>
#include <functional>
#include <algorithm>

namespace pathways {

class Window;
class Camera;
class GuiManager;
struct Config;

/**
 * @brief Subsystem encapsulating keyboard, mouse, and SDL3 gamepad navigation and interaction mode.
 */
class InputController {
public:
    struct SceneNavInfo {
        glm::vec3 centralTarget{ 0.0f };
        float focalRadius = 1.0f;
        float gpuCenterDepth = 0.0f;
        bool hasGpuCenterDepth = false;
    };

    InputController(Window* window, GuiManager* gui, const Config& config);
    ~InputController();

    InputController(const InputController&) = delete;
    InputController& operator=(const InputController&) = delete;

    void init();
    void setCamera(Camera* camera) noexcept { m_camera = camera; }
    void setSceneTarget(const glm::vec3& target, float focalRadius) noexcept {
        m_centralTarget = target;
        m_focalRadius = focalRadius;
    }
    void setFullscreenToggleCallback(std::function<void()> cb) { m_onToggleFullscreen = std::move(cb); }
    void setScreenshotCallback(std::function<void()> cb) { m_onScreenshot = std::move(cb); }
    void setGuiToggleCallback(std::function<void()> cb) { m_onToggleGui = std::move(cb); }
    void setNextSceneCallback(std::function<void()> cb) { m_onNextScene = std::move(cb); }
    void setPrevSceneCallback(std::function<void()> cb) { m_onPrevScene = std::move(cb); }
    void setNextUpwaysModelCallback(std::function<void()> cb) { m_onNextUpwaysModel = std::move(cb); }
    void setPrevUpwaysModelCallback(std::function<void()> cb) { m_onPrevUpwaysModel = std::move(cb); }
    void setFlipUpwaysModelABCallback(std::function<void()> cb) { m_onFlipUpwaysModelAB = std::move(cb); }
    void setSaveStaticCameraCallback(std::function<void()> cb) { m_onSaveStaticCamera = std::move(cb); }
    void setAddDemoKeyframeCallback(std::function<void()> cb) { m_onAddDemoKeyframe = std::move(cb); }
    void setWriteCameraPresetCallback(std::function<void()> cb) { m_onWriteCameraPreset = std::move(cb); }

    /**
     * @brief Process an incoming SDL event.
     * @return true if the event was fully consumed and should not be processed further.
     */
    bool handleEvent(const SDL_Event& e);

    /**
     * @brief Updates camera pose, gamepad look/movement, and keyboard navigation for current frame.
     */
    void update(float dt, float gpuCenterDepth, bool hasGpuCenterDepth);

    void setCameraMode(bool active);
    [[nodiscard]] bool isCameraMode() const noexcept { return m_cameraMode; }

    /**
     * @brief Suspend FPS camera mode while an on-rails scene camera is active,
     *        restoring flight controls once the rail camera finishes.
     */
    void setRailCameraActive(bool active);
    [[nodiscard]] bool isRailCameraActive() const noexcept { return m_railCameraActive; }

    // Mineshaft Coaster rider tether & relative head-look controls
    void setCoasterScene(bool isCoaster, bool tethered = true) noexcept;
    void setCoasterTethered(bool tethered);
    void toggleCoasterTether();
    [[nodiscard]] bool isCoasterScene() const noexcept { return m_isCoasterScene; }
    [[nodiscard]] bool isCoasterTethered() const noexcept { return m_isCoasterScene && m_coasterTethered; }
    [[nodiscard]] float getCoasterLookYaw() const noexcept { return m_coasterLookYaw; }
    [[nodiscard]] float getCoasterLookPitch() const noexcept { return m_coasterLookPitch; }
    void resetCoasterLook() noexcept { m_coasterLookYaw = 0.0f; m_coasterLookPitch = 0.0f; }

    /**
     * @brief Synchronize FPS camera mode with UI overlay visibility changes.
     */
    void syncGuiVisibility(bool guiEnabled);

    void rumble(uint16_t lowFreq, uint16_t highFreq, uint32_t durationMs);
    void updateLed();

    [[nodiscard]] SDL_Gamepad* getGamepad() const noexcept { return m_gamepad; }
    [[nodiscard]] bool isGamepadPs5() const noexcept { return m_gamepadIsPs5; }

private:
    void initGamepad();
    void handleGamepadAdded(SDL_JoystickID which);
    void handleGamepadRemoved(SDL_JoystickID which);

    Window* m_window = nullptr;
    GuiManager* m_gui = nullptr;
    const Config& m_config;
    Camera* m_camera = nullptr;

    glm::vec3 m_centralTarget{ 0.0f };
    float m_focalRadius = 1.0f;
    float m_lastGpuCenterDepth = 0.0f;
    bool m_hasGpuCenterDepth = false;
    std::function<void()> m_onToggleFullscreen;
    std::function<void()> m_onScreenshot;
    std::function<void()> m_onToggleGui;
    std::function<void()> m_onNextScene;
    std::function<void()> m_onPrevScene;
    std::function<void()> m_onNextUpwaysModel;
    std::function<void()> m_onPrevUpwaysModel;
    std::function<void()> m_onFlipUpwaysModelAB;
    std::function<void()> m_onSaveStaticCamera;
    std::function<void()> m_onAddDemoKeyframe;
    std::function<void()> m_onWriteCameraPreset;

    bool m_cameraMode = false;
    bool m_railCameraActive = false;
    bool m_resumeCameraModeAfterRail = false;
    bool m_isCoasterScene = false;
    bool m_coasterTethered = true;
    float m_coasterLookYaw = 0.0f;
    float m_coasterLookPitch = 0.0f;

    // Gamepad controller state (SDL3 Gamepad API)
    SDL_Gamepad* m_gamepad = nullptr;
    bool m_gamepadIsPs5 = false;
    float m_gamepadLeftX = 0.0f;
    float m_gamepadLeftY = 0.0f;
    float m_gamepadRightX = 0.0f;
    float m_gamepadRightY = 0.0f;
    float m_gamepadLeftTrigger = 0.0f;
    float m_gamepadRightTrigger = 0.0f;
    bool m_gamepadBtnA = false;
    bool m_gamepadBtnB = false;
    bool m_gamepadBtnOrbit = false;
    bool m_gamepadBtnBumperUp = false;
    bool m_gamepadBtnBumperDown = false;
};

} // namespace pathways
