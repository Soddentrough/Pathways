#pragma once

#include <vulkan/vulkan.h>
#include <SDL3/SDL.h>
#include "core/Config.hpp"
#include "utils/ImageDumper.hpp"
#include "vulkan/Swapchain.hpp"

#include "scene/SceneRegistry.hpp"

namespace pathways {

class Camera;
struct DisplayInfo;

struct GuiActions {
    bool resetAccumulation = false;
    bool flipUpwaysModelAB = false;
    bool triggerAbToast = false;
    int selectCompareModelIndex = -1;
    int cycleCompareModelDelta = 0;
    bool togglePinModelA = false;
    bool rescanUpwaysModels = false;
    bool toggleFullscreen = false;
    bool takeScreenshot = false;
    bool toggleGui = false;
    bool quitRequested = false;
    uint32_t requestedWidth = 0;
    uint32_t requestedHeight = 0;
    bool exportTelemetry = false;
    std::string exportTelemetryPath = "";
    bool refreshPciStatus = false;
    bool mgpuModeChanged = false;
    MultiGpuMode newMgpuMode = MultiGpuMode::Off;
    bool accumFormatChanged = false;
    AccumFormat newAccumFormat = AccumFormat::RGBA16_SFLOAT;
    bool doubleBufferChanged = false;
    bool newDoubleBuffer = true;
    bool tileSizeChanged = false;
    uint32_t newTileSize = 64;
    bool sceneChanged = false;
    std::string newScenePath = "";
    int newSceneIndex = -1;
    bool cameraModeChanged = false;
    bool newCameraMode = false;
    bool envDomeUpdated = false;
    bool hdriReloadRequested = false;
    std::string newHdriPath = "";
    bool newHdriCustom = false;
    // Open-world interactive teleport actions: 0 = none, 1 = +5 km, 2 = +50 km, 3 = return to origin
    int openWorldTeleportAction = 0;
    bool worldTimeChanged = false;
    std::string newWorldTime = "";
};

class GuiManager {
public:
    GuiManager(SDL_Window* window, VkInstance instance, VkPhysicalDevice physicalDevice,
               VkDevice device, uint32_t queueFamily, VkQueue queue,
               VkFormat colorFormat, uint32_t minImageCount, uint32_t imageCount,
               HdrDisplayMode hdrMode = HdrDisplayMode::SDR, float paperWhiteNits = 200.0f);
    ~GuiManager();

    bool processEvent(const SDL_Event& event);
    void setInputSuppressed(bool suppressed);
    [[nodiscard]] bool isInputSuppressed() const noexcept { return m_inputSuppressed; }
    void newFrame();
    bool render(VkCommandBuffer cmd, VkImageView targetView, uint32_t width, uint32_t height,
                Config& config, const FrameStats& stats, bool& cameraMode, Camera* camera = nullptr,
                const DisplayInfo* displayInfo = nullptr, bool isFullscreen = false,
                GuiActions* actions = nullptr,
                const std::vector<SceneEntry>& availableScenes = {}, int currentSceneIndex = -1);

    void updateSwapchainFormat(VkFormat colorFormat, HdrDisplayMode hdrMode, float paperWhiteNits, uint32_t imageCount);
    bool needsPipelineUpdate(VkFormat colorFormat, HdrDisplayMode hdrMode, float paperWhiteNits) const;

    bool wantCaptureMouse() const;
    bool wantCaptureKeyboard() const;
    bool wantTextInput() const;
    bool hasOpenPopupOrActiveItem() const;
    bool closeOpenPopupOrActiveItem();
    void resetHistory();
    float getUiScale() const { return m_uiScale; }

private:
    float computeUiScale() const;
    void applyStyleAndDpiScale(float uiScale);

    SDL_Window* m_window = nullptr;
    VkDevice m_device = VK_NULL_HANDLE;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
    HdrDisplayMode m_hdrMode = HdrDisplayMode::SDR;
    float m_paperWhiteNits = 200.0f;
    uint32_t m_imageCount = 2;
    bool m_initialized = false;
    bool m_layoutInitialized = false;
    bool m_lastWasPortrait = false;
    uint32_t m_lastWidth = 0;
    uint32_t m_lastHeight = 0;
    float m_lastDispW = 0.0f;
    float m_lastDispH = 0.0f;
    float m_uiScale = 1.0f;
    float m_lastUiScale = 1.0f;

    // Rolling latency history for live profiler HUD (60-frame rolling window)
    static constexpr size_t HISTORY_SIZE = 60;
    float m_frameTimeHistory[HISTORY_SIZE] = {0};
    int m_historyOffset = 0;
    float m_smoothedFrameTime = 0.0f;
    float m_smoothedPresTime = 0.0f;

    // Telemetry export user notification banner
    std::string m_lastExportNotification;
    float m_exportNotificationTimer = 0.0f;

    // Tracks explicit UI selection of the FSR 4 stub pass-through when native Vulkan FSR 4 is unavailable
    bool m_fsr4StubSelected = false;
    bool m_inputSuppressed = false;
};

} // namespace pathways
