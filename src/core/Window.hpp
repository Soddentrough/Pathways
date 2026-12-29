#pragma once

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>
#include "core/Config.hpp"
#include <string>
#include <functional>

namespace pathways {

struct DisplayInfo {
    std::string displayName = "Default Display";
    uint32_t nativeWidth = 1920;
    uint32_t nativeHeight = 1080;
    float refreshRate = 60.0f;
    float contentScale = 1.0f;
    uint32_t usableWidth = 1920;
    uint32_t usableHeight = 1080;
    float displayAspect = 16.0f / 9.0f;
    float windowAspect = 16.0f / 9.0f;
    bool isPortrait = false;
    bool isUltraWide = false;
    bool isDesktopHdr = false;
    bool isDisplayHdrCapable = false;
    bool hasQueriedPeakLuminance = false;
    float maxLuminanceNits = 1000.0f;
    float minLuminanceNits = 0.001f;
    float maxFullFrameLuminanceNits = 800.0f;
    float sdrWhiteLevelNits = 203.0f;
    float compositorHdrLuminanceScale = 1.0f;
    float redPrimary[2] = { 0.680f, 0.320f };
    float greenPrimary[2] = { 0.265f, 0.690f };
    float bluePrimary[2] = { 0.150f, 0.060f };
    float whitePoint[2] = { 0.3127f, 0.3290f };
    void* hmonitor = nullptr; // HMONITOR on Windows
};

class Window {
public:
    Window(const Config& config);
    ~Window();

    bool isHeadless() const { return m_headless; }
    bool shouldClose() const { return m_shouldClose; }
    void close() { m_shouldClose = true; }

    uint32_t getWidth() const { return m_width; }
    uint32_t getHeight() const { return m_height; }
    uint32_t getSurfaceWidth() const { return m_composedBorderlessActive ? m_surfaceWidth : m_width; }
    uint32_t getSurfaceHeight() const { return m_composedBorderlessActive ? m_surfaceHeight : m_height; }
    bool isComposedBorderless() const { return m_composedBorderlessActive; }
    void queryViewportAndSurfacePixels(uint32_t& outViewW, uint32_t& outViewH,
                                       uint32_t& outSurfW, uint32_t& outSurfH) const;
    SDL_Window* getSDLWindow() const { return m_window; }
    const DisplayInfo& getDisplayInfo() const { return m_displayInfo; }

    VkSurfaceKHR createSurface(VkInstance instance);
    void show();
    void pollEvents();

    void setWindowResolution(uint32_t width, uint32_t height);
    void setTitle(const std::string& title);
    void toggleFullscreen();
    bool isFullscreen() const { return m_isFullscreen; }
    bool isMinimized() const;
    float getPixelDensity() const;
    float getDisplayScale() const;
    void getWindowSizeInPoints(int* w, int* h) const;

    // Event callbacks
    using KeyCallback = std::function<void(SDL_Keycode key, bool isDown)>;
    using MouseMoveCallback = std::function<void(float xrel, float yrel)>;
    using EventCallback = std::function<bool(const SDL_Event&)>;
    using ResizeCallback = std::function<void(uint32_t width, uint32_t height)>;
    using HdrStateCallback = std::function<void()>;

    void setKeyCallback(KeyCallback cb) { m_keyCallback = cb; }
    void setMouseMoveCallback(MouseMoveCallback cb) { m_mouseCallback = cb; }
    void setEventCallback(EventCallback cb) { m_eventCallback = cb; }
    void setResizeCallback(ResizeCallback cb) { m_resizeCallback = cb; }
    void setHdrStateCallback(HdrStateCallback cb) { m_hdrStateCallback = std::move(cb); }
    void setRelativeMouseMode(bool enabled);

private:
#ifdef _WIN32
    void queryDxgiHdrInfo();
    void applyWin32ComposedBorderless(bool showGuard);
    void releaseWin32ComposedBorderless();
    void* m_composedGuardHwnd = nullptr;
#elif defined(__linux__)
    void queryLinuxEdidHdrInfo();
#endif
    bool m_headless = false;
    bool m_shouldClose = false;
    bool m_shown = false;
    bool m_isFullscreen = false;
    bool m_exclusiveFullscreen = false;
    bool m_composedBorderlessActive = false;
    uint32_t m_width = 3840;
    uint32_t m_height = 2160;
    uint32_t m_surfaceWidth = 3840;
    uint32_t m_surfaceHeight = 2160;
    DisplayInfo m_displayInfo;

    SDL_Window* m_window = nullptr;
    KeyCallback m_keyCallback;
    MouseMoveCallback m_mouseCallback;
    EventCallback m_eventCallback;
    ResizeCallback m_resizeCallback;
    HdrStateCallback m_hdrStateCallback;
};

} // namespace pathways
