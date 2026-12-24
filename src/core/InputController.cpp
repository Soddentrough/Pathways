#include "InputController.hpp"
#include "core/Window.hpp"
#include "core/Config.hpp"
#include "core/Logger.hpp"
#include "scene/Camera.hpp"
#include "ui/GuiManager.hpp"

#include <cmath>
#include <algorithm>

namespace pathways {

namespace {
float applyDeadzone(Sint16 rawAxis, float deadzone) {
    float rawVal = static_cast<float>(rawAxis) / 32767.0f;
    if (std::abs(rawVal) < deadzone) {
        return 0.0f;
    }
    return std::clamp(std::copysign((std::abs(rawVal) - deadzone) / (1.0f - deadzone), rawVal), -1.0f, 1.0f);
}
} // namespace

InputController::InputController(Window* window, GuiManager* gui, const Config& config)
    : m_window(window), m_gui(gui), m_config(config)
{
}

InputController::~InputController() {
    if (m_gamepad) {
        SDL_CloseGamepad(m_gamepad);
        m_gamepad = nullptr;
    }
}

void InputController::init() {
    initGamepad();
    if (m_gui) {
        m_gui->setInputSuppressed(m_cameraMode);
    }
}

void InputController::initGamepad() {
    if (m_gamepad) return;
    int count = 0;
    SDL_JoystickID* gamepads = SDL_GetGamepads(&count);
    if (gamepads && count > 0) {
        m_gamepad = SDL_OpenGamepad(gamepads[0]);
        if (m_gamepad) {
            m_gamepadIsPs5 = (SDL_GetGamepadType(m_gamepad) == SDL_GAMEPAD_TYPE_PS5);
            Logger::info("Gamepad connected (at startup): {} ({})",
                         SDL_GetGamepadName(m_gamepad),
                         m_gamepadIsPs5 ? "PS5 DualSense" : "Standard Gamepad");
            updateLed();
        }
    }
    SDL_free(gamepads);
}

void InputController::handleGamepadAdded(SDL_JoystickID which) {
    if (!m_gamepad) {
        m_gamepad = SDL_OpenGamepad(which);
        if (m_gamepad) {
            m_gamepadIsPs5 = (SDL_GetGamepadType(m_gamepad) == SDL_GAMEPAD_TYPE_PS5);
            Logger::info("Gamepad connected: {} ({})",
                         SDL_GetGamepadName(m_gamepad),
                         m_gamepadIsPs5 ? "PS5 DualSense" : "Standard Gamepad");
            updateLed();
        }
    }
}

void InputController::handleGamepadRemoved(SDL_JoystickID which) {
    if (m_gamepad && which == SDL_GetGamepadID(m_gamepad)) {
        Logger::info("Gamepad disconnected.");
        SDL_CloseGamepad(m_gamepad);
        m_gamepad = nullptr;
        m_gamepadIsPs5 = false;
        m_gamepadLeftX = 0.0f;
        m_gamepadLeftY = 0.0f;
        m_gamepadRightX = 0.0f;
        m_gamepadRightY = 0.0f;
        m_gamepadLeftTrigger = 0.0f;
        m_gamepadRightTrigger = 0.0f;
        m_gamepadBtnA = false;
        m_gamepadBtnB = false;
        m_gamepadBtnOrbit = false;
        m_gamepadBtnBumperUp = false;
        m_gamepadBtnBumperDown = false;

        int count = 0;
        SDL_JoystickID* gamepads = SDL_GetGamepads(&count);
        if (gamepads && count > 0) {
            for (int i = 0; i < count; ++i) {
                if (gamepads[i] == which) continue;
                m_gamepad = SDL_OpenGamepad(gamepads[i]);
                if (m_gamepad) {
                    m_gamepadIsPs5 = (SDL_GetGamepadType(m_gamepad) == SDL_GAMEPAD_TYPE_PS5);
                    Logger::info("Fallback gamepad selected: {} ({})",
                                 SDL_GetGamepadName(m_gamepad),
                                 m_gamepadIsPs5 ? "PS5 DualSense" : "Standard Gamepad");
                    updateLed();
                    break;
                }
            }
        }
        SDL_free(gamepads);
    }
}

void InputController::updateLed() {
    if (!m_gamepad) return;
    if (m_cameraMode) {
        if (m_gamepadBtnOrbit || (m_camera && m_camera->isOrbiting())) {
            // Amber / Orange in Target Orbit mode
            SDL_SetGamepadLED(m_gamepad, 255, 140, 0);
        } else {
            // Emerald Cyan in 3D Scene Navigation mode
            SDL_SetGamepadLED(m_gamepad, 0, 220, 180);
        }
    } else {
        // Royal Blue in UI Control Panel mode
        SDL_SetGamepadLED(m_gamepad, 30, 80, 255);
    }
}

void InputController::rumble(uint16_t lowFreq, uint16_t highFreq, uint32_t durationMs) {
    if (m_gamepad) {
        SDL_RumbleGamepad(m_gamepad, lowFreq, highFreq, durationMs);
    }
}

void InputController::setCoasterScene(bool isCoaster, bool tethered) noexcept {
    m_isCoasterScene = isCoaster;
    m_coasterTethered = isCoaster && tethered;
    m_coasterLookYaw = 0.0f;
    m_coasterLookPitch = 0.0f;
    updateLed();
}

void InputController::setCoasterTethered(bool tethered) {
    if (!m_isCoasterScene) {
        m_coasterTethered = false;
        return;
    }
    if (m_coasterTethered == tethered) {
        return;
    }
    m_coasterTethered = tethered;
    if (m_coasterTethered) {
        m_coasterLookYaw = 0.0f;
        m_coasterLookPitch = 0.0f;
        setRailCameraActive(true);
        rumble(0x2800, 0x4500, 80);
        Logger::info("Mineshaft Coaster: Tethered to 2nd Minecart (Head-look active; Right-Click / Gamepad X-Square / T to untether)");
    } else {
        m_railCameraActive = false;
        m_resumeCameraModeAfterRail = false;
        if (m_camera) {
            m_camera->lookAt(m_camera->getPosition(), m_camera->getPosition() + m_camera->getFront(), glm::vec3(0.0f, 1.0f, 0.0f));
        }
        if (!m_config.headless) {
            setCameraMode(true);
        }
        rumble(0x4000, 0x7000, 100);
        Logger::info("Mineshaft Coaster: Untethered from Minecart -> Free-Fly Navigation (Right-Click / Gamepad X-Square / T to re-tether)");
    }
    updateLed();
}

void InputController::toggleCoasterTether() {
    if (!m_isCoasterScene) return;
    setCoasterTethered(!m_coasterTethered);
}

void InputController::setCameraMode(bool active) {
    if (m_cameraMode == active) return;
    m_cameraMode = active;
    m_gamepadLeftX = 0.0f;
    m_gamepadLeftY = 0.0f;
    m_gamepadRightX = 0.0f;
    m_gamepadRightY = 0.0f;
    m_gamepadLeftTrigger = 0.0f;
    m_gamepadRightTrigger = 0.0f;
    m_gamepadBtnA = false;
    m_gamepadBtnB = false;
    m_gamepadBtnOrbit = false;
    m_gamepadBtnBumperUp = false;
    m_gamepadBtnBumperDown = false;
    if (!m_cameraMode && m_camera && m_camera->isOrbiting()) {
        m_camera->endOrbit();
    }
    if (m_gui) {
        m_gui->setInputSuppressed(m_cameraMode);
    }
    if (m_window) {
        m_window->setRelativeMouseMode(m_cameraMode);
    }
    updateLed();
    if (m_cameraMode) {
        rumble(0x3500, 0x6000, 90); // Crisp confirmation haptic pulse on entering 3D flight
    } else {
        rumble(0x2000, 0x2000, 70); // Gentle confirmation pulse on returning to UI
    }
    Logger::info("Interaction Mode: {}", m_cameraMode ? "FPS Scene Navigation (Mouse grabbed, WASD active)" : "UI Control Panel (Mouse released)");
}

void InputController::setRailCameraActive(bool active) {
    if (m_railCameraActive == active) {
        if (active) {
            setCameraMode(false);
        }
        return;
    }
    m_railCameraActive = active;
    if (active) {
        m_resumeCameraModeAfterRail = m_cameraMode || !m_config.enable_gui;
        setCameraMode(false);
    } else {
        const bool shouldRestore = m_resumeCameraModeAfterRail || (!m_config.headless && !m_config.enable_gui);
        m_resumeCameraModeAfterRail = false;
        if (!m_config.headless && shouldRestore) {
            setCameraMode(true);
        }
    }
}

void InputController::syncGuiVisibility(bool guiEnabled) {
    if (m_railCameraActive) {
        m_resumeCameraModeAfterRail = !guiEnabled;
        if (guiEnabled && m_cameraMode) {
            setCameraMode(false);
        }
    } else if (!m_config.headless) {
        setCameraMode(!guiEnabled);
    }
}

bool InputController::handleEvent(const SDL_Event& e) {
    if (e.type == SDL_EVENT_QUIT) {
        return false;
    }

    // 0. F1 key: toggle GUI overlay visibility (intercepted first so ImGui never swallows F1)
    if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_F1 && !e.key.repeat) {
        Logger::info("Received SDLK_F1 -> toggling GUI overlay visibility.");
        if (m_onToggleGui) {
            m_onToggleGui();
        }
        return true;
    }
    if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_F1) {
        return true;
    }

    // 1. F11 key: toggle fullscreen (intercepted first so ImGui never swallows F11)
    if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_F11 && !e.key.repeat) {
        Logger::info("Received SDLK_F11 -> queueing fullscreen toggle.");
        if (m_onToggleFullscreen) {
            m_onToggleFullscreen();
        }
        return true;
    }
    if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_F11) {
        return true;
    }

    // 2. F12 or PrintScreen key: save current frame to high quality PNG (intercepted first so ImGui never swallows it)
    if (e.type == SDL_EVENT_KEY_DOWN && (e.key.key == SDLK_F12 || e.key.key == SDLK_PRINTSCREEN) && !e.key.repeat) {
        Logger::info("Screenshot hotkey pressed (F12 / PrintScreen) -> capturing high-quality frame.");
        if (m_onScreenshot) {
            m_onScreenshot();
        }
        return true;
    }
    if (e.type == SDL_EVENT_KEY_UP && (e.key.key == SDLK_F12 || e.key.key == SDLK_PRINTSCREEN)) {
        return true;
    }

    // 2b. Shift+F6 / Shift+F7 / Shift+F8: Author per-scene static & demo camera presets interactively
    if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && (e.key.mod & SDL_KMOD_SHIFT)) {
        if (e.key.key == SDLK_F6 && m_onSaveStaticCamera) {
            m_onSaveStaticCamera();
            return true;
        }
        if (e.key.key == SDLK_F7 && m_onAddDemoKeyframe) {
            m_onAddDemoKeyframe();
            return true;
        }
        if (e.key.key == SDLK_F8 && m_onWriteCameraPreset) {
            m_onWriteCameraPreset();
            return true;
        }
    }

    // 2. Window-level events
    if (e.type >= SDL_EVENT_WINDOW_FIRST && e.type <= SDL_EVENT_WINDOW_LAST) {
        if (e.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
            if (m_cameraMode) {
                setCameraMode(false);
            }
        }
        if (m_gui && m_config.enable_gui) {
            m_gui->processEvent(e);
        }
        return false;
    }

    // 3. TAB key toggles between UI control panel and FPS scene navigation
    if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_TAB) {
        setCameraMode(!m_cameraMode);
        return true; // Consume event so ImGui navigation does not swallow TAB
    }

    // 4. ESC key: if in camera mode, return to UI mode; if in UI mode with an open ImGui popup
    //    or active input widget, forward ESC to ImGui to dismiss it; otherwise exit the application.
    if (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE) {
        if (m_cameraMode) {
            setCameraMode(false);
            return true;
        }
        if (m_gui && m_config.enable_gui && m_gui->hasOpenPopupOrActiveItem()) {
            m_gui->processEvent(e);
            return true;
        }
        Logger::info("ESC pressed in UI mode -> exiting application.");
        if (m_window) {
            m_window->close();
        }
        return true;
    }
    if (e.type == SDL_EVENT_KEY_UP && e.key.key == SDLK_ESCAPE) {
        if (!m_cameraMode && m_gui && m_config.enable_gui) {
            m_gui->processEvent(e);
            return true;
        }
    }

    // 6. Gamepad Hotplug Events (Universal across UI and Camera modes)
    if (e.type == SDL_EVENT_GAMEPAD_ADDED) {
        handleGamepadAdded(e.gdevice.which);
        if (m_gui && m_config.enable_gui) {
            m_gui->processEvent(e);
        }
        return true;
    }
    if (e.type == SDL_EVENT_GAMEPAD_REMOVED) {
        handleGamepadRemoved(e.gdevice.which);
        if (m_gui && m_config.enable_gui) {
            m_gui->processEvent(e);
        }
        return true;
    }

    // 7. Universal Mode, Scene, Quit & Overlay Gamepad Buttons (RustTracker-aligned)
    if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
        // Start / Menu: Toggle UI overlay visibility (hiding UI enters full-screen flight; pressing again shows UI)
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_START) {
            if (m_onToggleGui) {
                m_onToggleGui();
                rumble(0x2500, 0x4000, 70);
            } else {
                setCameraMode(!m_cameraMode);
            }
            return true;
        }
        // Back / Select / View: Quit application cleanly (matches RustTracker Select/View -> Quit)
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_BACK) {
            Logger::info("Gamepad Select/View pressed -> exiting application.");
            if (m_window) {
                m_window->close();
            }
            return true;
        }
        // L3 (Left Stick Click) or Touchpad: Toggle GUI Overlay visibility on / off (matches RustTracker L3 -> Toggle HUD)
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_STICK ||
            e.gbutton.button == SDL_GAMEPAD_BUTTON_TOUCHPAD) {
            if (m_onToggleGui) {
                m_onToggleGui();
                rumble(0x2500, 0x4000, 70);
            }
            return true;
        }
        // L1 / R1 (Left / Right Bumpers): Universal Previous / Next Scene (matches RustTracker L1/R1)
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_SHOULDER) {
            if (m_onPrevScene) {
                m_onPrevScene();
                rumble(0x2000, 0x3000, 60);
            }
            return true;
        }
        if (e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER) {
            if (m_onNextScene) {
                m_onNextScene();
                rumble(0x2000, 0x3000, 60);
            }
            return true;
        }
        // In Mineshaft Coaster: West (Square / X) toggles cart tether vs normal free-fly mode
        if (m_isCoasterScene && e.gbutton.button == SDL_GAMEPAD_BUTTON_WEST) {
            toggleCoasterTether();
            return true;
        }
        // When tethered to the cart, Right Stick Click (R3) or North (Triangle / Y) resets head-look forward
        if (isCoasterTethered() &&
            (e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_STICK ||
             e.gbutton.button == SDL_GAMEPAD_BUTTON_NORTH)) {
            resetCoasterLook();
            rumble(0x2000, 0x3000, 60);
            return true;
        }
    }

    // Track Gamepad Right Stick axes universally when tethered to the coaster cart so the rider can look around anytime
    if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && isCoasterTethered()) {
        float deadzone = std::clamp(m_config.gamepad_deadzone, 0.01f, 0.50f);
        if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHTX) {
            m_gamepadRightX = applyDeadzone(e.gaxis.value, deadzone);
            return true;
        } else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHTY) {
            m_gamepadRightY = applyDeadzone(e.gaxis.value, deadzone);
            return true;
        }
    }

    // 8. In Camera Mode (FPS navigation or Coaster Mouse Head-Look)
    if (m_cameraMode) {
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
            if (e.key.key == SDLK_T && m_isCoasterScene) {
                toggleCoasterTether();
                return true;
            }
            if (e.key.key == SDLK_F) {
                if (isCoasterTethered()) {
                    resetCoasterLook();
                } else if (m_camera) {
                    if (m_hasGpuCenterDepth && m_lastGpuCenterDepth > 0.05f) {
                        glm::vec3 hitTarget = m_camera->getPosition() + m_camera->getFront() * m_lastGpuCenterDepth;
                        float hitRadius = std::clamp(m_lastGpuCenterDepth * 0.45f, 0.25f, std::max(m_focalRadius, 0.25f));
                        m_camera->focusOnTarget(hitTarget, hitRadius);
                    } else {
                        m_camera->focusOnTarget(m_centralTarget, m_focalRadius);
                    }
                }
                return true;
            }
            if (e.key.key == SDLK_G || e.key.key == SDLK_H) {
                if (m_onToggleGui) {
                    m_onToggleGui();
                }
                return true;
            }
            if (e.key.key == SDLK_N) {
                if (m_onNextScene) {
                    m_onNextScene();
                }
                return true;
            }
            if (e.key.key == SDLK_P) {
                if (m_onPrevScene) {
                    m_onPrevScene();
                }
                return true;
            }
            if (e.key.key == SDLK_RIGHTBRACKET) {
                if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_LEFTBRACKET) {
                if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_M) {
                if (e.key.mod & SDL_KMOD_SHIFT) {
                    if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                } else {
                    if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                }
                return true;
            }
            if (e.key.key == SDLK_B) {
                if (m_onFlipUpwaysModelAB) m_onFlipUpwaysModelAB();
                return true;
            }
        }
        if (e.type == SDL_EVENT_KEY_UP &&
            (e.key.key == SDLK_N || e.key.key == SDLK_P || e.key.key == SDLK_G || e.key.key == SDLK_H ||
             e.key.key == SDLK_M || e.key.key == SDLK_B || e.key.key == SDLK_T ||
             e.key.key == SDLK_LEFTBRACKET || e.key.key == SDLK_RIGHTBRACKET)) {
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_MOTION) {
            if (isCoasterTethered()) {
                float sens = m_camera ? m_camera->getSensitivity() : 0.1f;
                m_coasterLookYaw += e.motion.xrel * sens;
                m_coasterLookPitch = std::clamp(m_coasterLookPitch - e.motion.yrel * sens, -85.0f, 85.0f);
            } else if (m_camera) {
                const bool* keyState = SDL_GetKeyboardState(nullptr);
                bool ctrl = keyState && (keyState[SDL_SCANCODE_LCTRL] || keyState[SDL_SCANCODE_RCTRL]);
                m_camera->processMouseMovement(e.motion.xrel, e.motion.yrel, ctrl);
            }
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_WHEEL) {
            if (m_camera) {
                float wheelY = (e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) ? -e.wheel.y : e.wheel.y;
                if (!std::isnan(wheelY)) {
                    m_camera->adjustSpeedByWheel(wheelY);
                }
            }
            return true;
        }
        // Right-click in Camera Mode toggles coaster cart tether vs free-fly mode
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_RIGHT && m_isCoasterScene) {
            toggleCoasterTether();
            return true;
        }
        // Consume mouse clicks in FPS mode so they don't hit underlying ImGui elements
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN || e.type == SDL_EVENT_MOUSE_BUTTON_UP) {
            return true;
        }

        // Gamepad Axis Motion (Analog Sticks & Triggers)
        if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION) {
            float deadzone = std::clamp(m_config.gamepad_deadzone, 0.01f, 0.50f);
            float trigDeadzone = std::min(deadzone, 0.08f);

            if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX) m_gamepadLeftX = applyDeadzone(e.gaxis.value, deadzone);
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTY) m_gamepadLeftY = -applyDeadzone(e.gaxis.value, deadzone);
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHTX) m_gamepadRightX = applyDeadzone(e.gaxis.value, deadzone);
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHTY) m_gamepadRightY = applyDeadzone(e.gaxis.value, deadzone);
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER) m_gamepadLeftTrigger = std::max(0.0f, applyDeadzone(e.gaxis.value, trigDeadzone));
            else if (e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) m_gamepadRightTrigger = std::max(0.0f, applyDeadzone(e.gaxis.value, trigDeadzone));
            return true;
        }

        // Gamepad Buttons in Camera Mode
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH) {
                m_gamepadBtnA = true;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST) {
                // Circle / B: If UI is hidden, bring UI back cleanly; otherwise return to UI Mode
                if (!m_config.enable_gui && m_onToggleGui) {
                    m_onToggleGui();
                    rumble(0x2000, 0x2000, 70);
                } else {
                    setCameraMode(false);
                }
                return true;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_WEST) {
                m_gamepadBtnOrbit = true;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_STICK) {
                if (m_camera) {
                    if (m_hasGpuCenterDepth && m_lastGpuCenterDepth > 0.05f) {
                        glm::vec3 hitTarget = m_camera->getPosition() + m_camera->getFront() * m_lastGpuCenterDepth;
                        float hitRadius = std::clamp(m_lastGpuCenterDepth * 0.45f, 0.25f, std::max(m_focalRadius, 0.25f));
                        m_camera->focusOnTarget(hitTarget, hitRadius);
                    } else {
                        m_camera->focusOnTarget(m_centralTarget, m_focalRadius);
                    }
                    rumble(0x4000, 0x6000, 100);
                }
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1 ||
                       e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2) {
                m_gamepadBtnBumperUp = true;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_PADDLE1 ||
                       e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_PADDLE2) {
                m_gamepadBtnBumperDown = true;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_UP) {
                if (m_camera) {
                    m_camera->adjustSpeedByWheel(1.0f);
                    rumble(0x1500, 0x2500, 40);
                }
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_DOWN) {
                if (m_camera) {
                    m_camera->adjustSpeedByWheel(-1.0f);
                    rumble(0x1500, 0x2500, 40);
                }
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_RIGHT) {
                if (m_onNextUpwaysModel) {
                    m_onNextUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onNextScene) {
                    m_onNextScene();
                    rumble(0x2000, 0x3000, 60);
                }
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_LEFT) {
                if (m_onPrevUpwaysModel) {
                    m_onPrevUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onPrevScene) {
                    m_onPrevScene();
                    rumble(0x2000, 0x3000, 60);
                }
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_NORTH) {
                if (m_camera) {
                    m_camera->setPose(m_camera->getPosition(), m_camera->getYaw(), 0.0f);
                    rumble(0x2000, 0x3000, 60);
                }
                return true;
            }
            return true;
        }

        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_UP) {
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH) m_gamepadBtnA = false;
            else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST) m_gamepadBtnB = false;
            else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_WEST) m_gamepadBtnOrbit = false;
            else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1 ||
                     e.gbutton.button == SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2) {
                m_gamepadBtnBumperUp = false;
            } else if (e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_PADDLE1 ||
                       e.gbutton.button == SDL_GAMEPAD_BUTTON_LEFT_PADDLE2) {
                m_gamepadBtnBumperDown = false;
            }
            return true;
        }

        return false;
    }

    // 9. In UI Mode: route events to ImGui if GUI is enabled
    if (m_gui && m_config.enable_gui) {
        // Forward all events to Dear ImGui first so it maintains accurate input state and hover tracking
        m_gui->processEvent(e);

        // If mouse wheel happened outside ImGui windows, adjust camera speed
        if (e.type == SDL_EVENT_MOUSE_WHEEL && !m_gui->wantCaptureMouse()) {
            if (m_camera) {
                float wheelY = e.wheel.y;
                if (e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) {
                    wheelY = -wheelY;
                }
                m_camera->adjustSpeedByWheel(wheelY);
            }
            return true;
        }

        // If left click happened outside ImGui windows, capture mouse for FPS navigation / Coaster Head-Look
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_LEFT) {
            if (!m_gui->wantCaptureMouse()) {
                setCameraMode(true);
                return true;
            }
            return true;
        }

        // If right click happened outside ImGui windows in Mineshaft Coaster, toggle cart tether vs free-fly mode
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_RIGHT && m_isCoasterScene) {
            if (!m_gui->wantCaptureMouse()) {
                toggleCoasterTether();
                return true;
            }
            return true;
        }

        // If South (Cross/A) pressed outside ImGui windows/controls, enter FPS navigation / Coaster Head-Look
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH) {
            if (!m_gui->wantCaptureMouse() && !m_gui->wantCaptureKeyboard()) {
                setCameraMode(true);
                return true;
            }
            return true;
        }

        // Gamepad D-pad left/right live model A/B cycling outside ImGui controls
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && (!m_gui->wantCaptureKeyboard() && !m_gui->wantCaptureMouse())) {
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_RIGHT) {
                if (m_onNextUpwaysModel) {
                    m_onNextUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onNextScene) {
                    m_onNextScene();
                    rumble(0x2000, 0x3000, 60);
                }
                return true;
            }
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_LEFT) {
                if (m_onPrevUpwaysModel) {
                    m_onPrevUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onPrevScene) {
                    m_onPrevScene();
                    rumble(0x2000, 0x3000, 60);
                }
                return true;
            }
        }

        // G / H keys toggle GUI overlay, T toggles Coaster Tether, N / P cycle scenes, [/]/M/B switch Upways A/B models when not typing
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat && !m_gui->wantTextInput()) {
            if (e.key.key == SDLK_T && m_isCoasterScene) {
                toggleCoasterTether();
                return true;
            }
            if (e.key.key == SDLK_F && isCoasterTethered()) {
                resetCoasterLook();
                return true;
            }
            if (e.key.key == SDLK_G || e.key.key == SDLK_H) {
                if (m_onToggleGui) {
                    m_onToggleGui();
                }
                return true;
            }
            if (e.key.key == SDLK_N) {
                if (m_onNextScene) {
                    m_onNextScene();
                }
                return true;
            }
            if (e.key.key == SDLK_P) {
                if (m_onPrevScene) {
                    m_onPrevScene();
                }
                return true;
            }
            if (e.key.key == SDLK_RIGHTBRACKET) {
                if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_LEFTBRACKET) {
                if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_M) {
                if (e.key.mod & SDL_KMOD_SHIFT) {
                    if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                } else {
                    if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                }
                return true;
            }
            if (e.key.key == SDLK_B) {
                if (m_onFlipUpwaysModelAB) m_onFlipUpwaysModelAB();
                return true;
            }
        }
        if (e.type == SDL_EVENT_KEY_UP && !m_gui->wantTextInput() &&
            (e.key.key == SDLK_N || e.key.key == SDLK_P || e.key.key == SDLK_G || e.key.key == SDLK_H ||
             e.key.key == SDLK_M || e.key.key == SDLK_B || e.key.key == SDLK_T ||
             e.key.key == SDLK_LEFTBRACKET || e.key.key == SDLK_RIGHTBRACKET)) {
            return true;
        }

        if (m_gui->wantCaptureMouse() || m_gui->wantCaptureKeyboard()) {
            return true;
        }
    } else {
        // GUI overlay disabled/hidden: handle camera speed and click-to-navigate directly
        if (e.type == SDL_EVENT_MOUSE_WHEEL) {
            if (m_camera) {
                float wheelY = e.wheel.y;
                if (e.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) {
                    wheelY = -wheelY;
                }
                m_camera->adjustSpeedByWheel(wheelY);
            }
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_LEFT) {
            setCameraMode(true);
            return true;
        }
        if (e.type == SDL_EVENT_MOUSE_BUTTON_DOWN && e.button.button == SDL_BUTTON_RIGHT && m_isCoasterScene) {
            toggleCoasterTether();
            return true;
        }
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH) {
            setCameraMode(true);
            return true;
        }
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && e.gbutton.button == SDL_GAMEPAD_BUTTON_EAST) {
            if (m_onToggleGui) {
                m_onToggleGui();
                rumble(0x2000, 0x2000, 70);
            }
            return true;
        }
        if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && !m_railCameraActive && !m_config.headless && !m_config.enable_gui) {
            float deadzone = std::clamp(m_config.gamepad_deadzone, 0.01f, 0.50f);
            float trigDeadzone = std::min(deadzone, 0.08f);
            float val = 0.0f;
            bool wake = false;
            switch (e.gaxis.axis) {
                case SDL_GAMEPAD_AXIS_LEFTX:
                    val = applyDeadzone(e.gaxis.value, deadzone);
                    wake = (std::abs(val) > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadLeftX = val;
                    }
                    break;
                case SDL_GAMEPAD_AXIS_LEFTY:
                    val = -applyDeadzone(e.gaxis.value, deadzone);
                    wake = (std::abs(val) > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadLeftY = val;
                    }
                    break;
                case SDL_GAMEPAD_AXIS_RIGHTX:
                    val = applyDeadzone(e.gaxis.value, deadzone);
                    wake = (std::abs(val) > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadRightX = val;
                    }
                    break;
                case SDL_GAMEPAD_AXIS_RIGHTY:
                    val = applyDeadzone(e.gaxis.value, deadzone);
                    wake = (std::abs(val) > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadRightY = val;
                    }
                    break;
                case SDL_GAMEPAD_AXIS_LEFT_TRIGGER:
                    val = std::max(0.0f, applyDeadzone(e.gaxis.value, trigDeadzone));
                    wake = (val > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadLeftTrigger = val;
                    }
                    break;
                case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER:
                    val = std::max(0.0f, applyDeadzone(e.gaxis.value, trigDeadzone));
                    wake = (val > 0.0f);
                    if (wake) {
                        setCameraMode(true);
                        m_gamepadRightTrigger = val;
                    }
                    break;
                default:
                    break;
            }
            if (wake) {
                return true;
            }
        }
        if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_RIGHT) {
                if (m_onNextUpwaysModel) {
                    m_onNextUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onNextScene) {
                    m_onNextScene();
                    rumble(0x2000, 0x3000, 60);
                }
                return true;
            }
            if (e.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_LEFT) {
                if (m_onPrevUpwaysModel) {
                    m_onPrevUpwaysModel();
                    rumble(0x2800, 0x4500, 55);
                } else if (m_onPrevScene) {
                    m_onPrevScene();
                    rumble(0x2000, 0x3000, 60);
                }
                return true;
            }
        }
        if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat) {
            if (e.key.key == SDLK_T && m_isCoasterScene) {
                toggleCoasterTether();
                return true;
            }
            if (e.key.key == SDLK_F && isCoasterTethered()) {
                resetCoasterLook();
                return true;
            }
            if (e.key.key == SDLK_G || e.key.key == SDLK_H) {
                if (m_onToggleGui) {
                    m_onToggleGui();
                }
                return true;
            }
            if (e.key.key == SDLK_N) {
                if (m_onNextScene) {
                    m_onNextScene();
                }
                return true;
            }
            if (e.key.key == SDLK_P) {
                if (m_onPrevScene) {
                    m_onPrevScene();
                }
                return true;
            }
            if (e.key.key == SDLK_RIGHTBRACKET) {
                if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_LEFTBRACKET) {
                if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                return true;
            }
            if (e.key.key == SDLK_M) {
                if (e.key.mod & SDL_KMOD_SHIFT) {
                    if (m_onPrevUpwaysModel) m_onPrevUpwaysModel();
                } else {
                    if (m_onNextUpwaysModel) m_onNextUpwaysModel();
                }
                return true;
            }
            if (e.key.key == SDLK_B) {
                if (m_onFlipUpwaysModelAB) m_onFlipUpwaysModelAB();
                return true;
            }
        }
        if (e.type == SDL_EVENT_KEY_UP &&
            (e.key.key == SDLK_N || e.key.key == SDLK_P || e.key.key == SDLK_G || e.key.key == SDLK_H ||
             e.key.key == SDLK_M || e.key.key == SDLK_B || e.key.key == SDLK_T ||
             e.key.key == SDLK_LEFTBRACKET || e.key.key == SDLK_RIGHTBRACKET)) {
            return true;
        }
    }

    return false;
}

void InputController::update(float dt, float gpuCenterDepth, bool hasGpuCenterDepth) {
    m_lastGpuCenterDepth = gpuCenterDepth;
    m_hasGpuCenterDepth = hasGpuCenterDepth;
    if (m_config.headless || !m_camera) {
        return;
    }

    // When tethered to the Mineshaft Coaster cart, decouple look from translation:
    // the cart spline drives camera position while the rider can freely look around from the seat
    // using the gamepad right stick (even in UI mode) or the mouse (in Camera Mode).
    if (isCoasterTethered()) {
        if (m_gamepad) {
            float deadzone = std::clamp(m_config.gamepad_deadzone, 0.01f, 0.50f);
            m_gamepadRightX = applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_RIGHTX), deadzone);
            m_gamepadRightY = applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_RIGHTY), deadzone);
        }
        if (std::abs(m_gamepadRightX) > 0.05f || std::abs(m_gamepadRightY) > 0.05f) {
            constexpr float BASE_GAMEPAD_YAW_SPEED = 400.0f;
            constexpr float BASE_GAMEPAD_PITCH_SPEED = 240.0f;
            float sensitivity = std::clamp(m_config.gamepad_sensitivity, 0.10f, 5.00f);
            float yawSpeed = BASE_GAMEPAD_YAW_SPEED * sensitivity;
            float pitchSpeed = BASE_GAMEPAD_PITCH_SPEED * sensitivity;
            float pitchDir = m_config.gamepad_invert_y ? -1.0f : 1.0f;

            float rx = std::copysign(std::pow(std::abs(m_gamepadRightX), 1.25f), m_gamepadRightX);
            float ry = std::copysign(std::pow(std::abs(m_gamepadRightY), 1.25f), m_gamepadRightY);

            m_coasterLookYaw += rx * yawSpeed * dt;
            m_coasterLookPitch = std::clamp(m_coasterLookPitch - pitchDir * ry * pitchSpeed * dt, -85.0f, 85.0f);
        }
        return;
    }

    if (!m_cameraMode) {
        return;
    }

    const bool* keyState = SDL_GetKeyboardState(nullptr);
    if (!keyState) return;

    glm::vec3 camPos = m_camera->getPosition();
    glm::vec3 camFront = m_camera->getFront();
    bool hitGeometry = false;
    glm::vec3 hitPoint = camPos + camFront * m_camera->getFocalDistance();
    if (hasGpuCenterDepth && gpuCenterDepth > 0.05f) {
        m_camera->setLookDistance(gpuCenterDepth);
        hitGeometry = true;
        hitPoint = camPos + camFront * gpuCenterDepth;
    } else {
        // Looking at open sky or empty space: use cruising scale distance
        float fallbackDist = std::max(m_camera->getFocalDistance() * 2.5f, m_camera->getSceneScale());
        m_camera->setLookDistance(fallbackDist);
    }

    float kbdForward = 0.0f;
    float kbdStrafe = 0.0f;
    float kbdVertical = 0.0f;

    if (keyState[SDL_SCANCODE_W]) kbdForward += 1.0f;
    if (keyState[SDL_SCANCODE_S]) kbdForward -= 1.0f;
    if (keyState[SDL_SCANCODE_D]) kbdStrafe += 1.0f;
    if (keyState[SDL_SCANCODE_A]) kbdStrafe -= 1.0f;
    if (keyState[SDL_SCANCODE_SPACE] || keyState[SDL_SCANCODE_E]) kbdVertical += 1.0f;
    if (keyState[SDL_SCANCODE_C] || keyState[SDL_SCANCODE_Q]) kbdVertical -= 1.0f;

    if (m_gamepad) {
        float deadzone = std::clamp(m_config.gamepad_deadzone, 0.01f, 0.50f);
        float trigDeadzone = std::min(deadzone, 0.08f);
        m_gamepadLeftX = applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_LEFTX), deadzone);
        m_gamepadLeftY = -applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_LEFTY), deadzone);
        m_gamepadRightX = applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_RIGHTX), deadzone);
        m_gamepadRightY = applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_RIGHTY), deadzone);
        m_gamepadLeftTrigger = std::max(0.0f, applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER), trigDeadzone));
        m_gamepadRightTrigger = std::max(0.0f, applyDeadzone(SDL_GetGamepadAxis(m_gamepad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), trigDeadzone));
    }

    bool kbdMoving = (std::abs(kbdForward) > 0.001f || std::abs(kbdStrafe) > 0.001f || std::abs(kbdVertical) > 0.001f);
    bool sprint = keyState[SDL_SCANCODE_LSHIFT] || keyState[SDL_SCANCODE_RSHIFT] || m_gamepadBtnA;
    bool crawl = keyState[SDL_SCANCODE_LALT] || keyState[SDL_SCANCODE_RALT];
    bool ctrl = keyState[SDL_SCANCODE_LCTRL] || keyState[SDL_SCANCODE_RCTRL] || m_gamepadBtnOrbit;

    if (ctrl) {
        if (!m_camera->isOrbiting()) {
            if (hitGeometry) {
                m_camera->startOrbit(hitPoint);
            } else {
                // Fallback: project centralTarget or use focal distance along view ray
                glm::vec3 toCenter = m_centralTarget - camPos;
                float proj = glm::dot(toCenter, camFront);
                float dist = (proj > 0.1f) ? proj : m_camera->getFocalDistance();
                m_camera->startOrbit(camPos + camFront * dist);
            }
            updateLed();
        }
    } else {
        if (m_camera->isOrbiting()) {
            m_camera->endOrbit();
            updateLed();
        }
    }

    // Incorporate analog gamepad sticks & triggers:
    // RT/R2 = Fly Up (world +Y), LT/L2 = Fly Down (world -Y), A/Cross = Sprint boost, L4/R4 paddles = backup Fly Down/Up
    float forward = kbdForward + m_gamepadLeftY;
    float strafe = kbdStrafe + m_gamepadLeftX;
    float trigUp = (m_gamepadRightTrigger > 0.001f) ? std::pow(m_gamepadRightTrigger, 1.25f) : 0.0f;
    float trigDown = (m_gamepadLeftTrigger > 0.001f) ? std::pow(m_gamepadLeftTrigger, 1.25f) : 0.0f;
    float vertical = kbdVertical + (trigUp - trigDown);
    if (m_gamepadBtnBumperUp) vertical += 1.0f;
    if (m_gamepadBtnBumperDown) vertical -= 1.0f;
    vertical = std::clamp(vertical, -1.0f, 1.0f);

    float analogSpeedScale = 1.0f;

    // Dynamic distance-adaptive speed is reserved for binary keyboard inputs.
    // For gamepad analog inputs, speed maps strictly and proportionally to stick deflection and trigger depth.
    bool applyDynamicScaling = kbdMoving;

    if (std::abs(m_gamepadRightX) > 0.05f || std::abs(m_gamepadRightY) > 0.05f) {
        constexpr float BASE_GAMEPAD_YAW_SPEED = 400.0f; // degrees per second direct rate
        constexpr float BASE_GAMEPAD_PITCH_SPEED = 240.0f; // degrees per second direct rate
        float sensitivity = std::clamp(m_config.gamepad_sensitivity, 0.10f, 5.00f);
        float yawSpeed = BASE_GAMEPAD_YAW_SPEED * sensitivity;
        float pitchSpeed = BASE_GAMEPAD_PITCH_SPEED * sensitivity;
        float pitchDir = m_config.gamepad_invert_y ? -1.0f : 1.0f;

        // Smooth ergonomic response curve: slight exponent for fine center control + fast turn at edge
        float rx = std::copysign(std::pow(std::abs(m_gamepadRightX), 1.25f), m_gamepadRightX);
        float ry = std::copysign(std::pow(std::abs(m_gamepadRightY), 1.25f), m_gamepadRightY);

        m_camera->processGamepadLook(rx * yawSpeed * dt, pitchDir * ry * pitchSpeed * dt, ctrl);
    }

    m_camera->processFpsInput(forward, strafe, vertical, dt, sprint, crawl, ctrl, applyDynamicScaling, analogSpeedScale);
    m_camera->update(dt);
}

} // namespace pathways
