#include "ui/GuiManager.hpp"
#include "ui/imgui_hdr_frag_spv.hpp"
#include "core/Logger.hpp"
#include "core/ConfigTally.hpp"
#include "core/Window.hpp"
#include "scene/Camera.hpp"

#include "imgui.h"
#include "backends/imgui_impl_sdl3.h"
#include "backends/imgui_impl_vulkan.h"

#include <stdexcept>
#include <format>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>

namespace pathways {

namespace {
struct ImGuiFragSpecData {
    uint32_t hdrMode = 0u;
    float paperWhiteNits = 200.0f;
};
} // namespace

static std::string formatInstCount(uint64_t count) {
    if (count >= 1'000'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.2fM", static_cast<double>(count) / 1'000'000.0);
        return buf;
    }
    if (count >= 1'000) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%.1fK", static_cast<double>(count) / 1'000.0);
        return buf;
    }
    return std::to_string(count);
}

GuiManager::GuiManager(SDL_Window* window, VkInstance instance, VkPhysicalDevice physicalDevice,
                       VkDevice device, uint32_t queueFamily, VkQueue queue,
                       VkFormat colorFormat, uint32_t minImageCount, uint32_t imageCount,
                       HdrDisplayMode hdrMode, float paperWhiteNits)
    : m_window(window),
      m_device(device),
      m_colorFormat(colorFormat),
      m_hdrMode(hdrMode),
      m_paperWhiteNits(paperWhiteNits > 0.0f ? paperWhiteNits : 200.0f),
      m_imageCount(imageCount) {

    Logger::info("Initializing Dear ImGui UI subsystem...");

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    io.IniFilename = nullptr; // Ensure dynamic responsive docking without stale ini overrides
    ImGui::StyleColorsDark();

    // Dark style customization with modern translucent glass aesthetic:
    // Mild transparency (~0.76 alpha) reveals the real-time path-traced scene behind the HUD and controls.
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.Colors[ImGuiCol_WindowBg]         = ImVec4(0.06f, 0.08f, 0.12f, 0.76f);
    style.Colors[ImGuiCol_TitleBg]          = ImVec4(0.04f, 0.06f, 0.09f, 0.82f);
    style.Colors[ImGuiCol_TitleBgActive]    = ImVec4(0.08f, 0.14f, 0.22f, 0.88f);
    style.Colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.04f, 0.06f, 0.09f, 0.60f);
    style.Colors[ImGuiCol_PopupBg]          = ImVec4(0.07f, 0.09f, 0.13f, 0.88f);
    style.Colors[ImGuiCol_Border]           = ImVec4(0.25f, 0.35f, 0.45f, 0.55f);

    applyStyleAndDpiScale(computeUiScale());

    // High-DPI font initialization:
    // When fractional display scaling is active (e.g. 1.25x on 5120x2160),
    // Dear ImGui's default 13px bitmap font is resampled with bilinear filtering,
    // causing text to appear soft or blurry. Explicitly loading the scalable vector font
    // (ProggyForever) with oversampling guarantees sharp, crisp glyph contours at any DPI scale.
    ImFontConfig fontCfg;
    fontCfg.OversampleH = 2;
    fontCfg.OversampleV = 2;
    fontCfg.PixelSnapH = true;
    io.Fonts->AddFontDefaultVector(&fontCfg);

    ImGui_ImplSDL3_InitForVulkan(window);

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &m_colorFormat;

    ImGuiFragSpecData specData{
        static_cast<uint32_t>(m_hdrMode),
        m_paperWhiteNits
    };
    const std::array<VkSpecializationMapEntry, 2> specEntries = {{
        { 0u, offsetof(ImGuiFragSpecData, hdrMode), sizeof(uint32_t) },
        { 1u, offsetof(ImGuiFragSpecData, paperWhiteNits), sizeof(float) }
    }};
    VkSpecializationInfo fragSpec{};
    fragSpec.mapEntryCount = static_cast<uint32_t>(specEntries.size());
    fragSpec.pMapEntries = specEntries.data();
    fragSpec.dataSize = sizeof(ImGuiFragSpecData);
    fragSpec.pData = &specData;

    VkShaderModuleCreateInfo customFragInfo{};
    customFragInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    customFragInfo.codeSize = sizeof(kImGuiHdrFragSpv);
    customFragInfo.pCode = kImGuiHdrFragSpv;

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.ApiVersion = VK_API_VERSION_1_4;
    initInfo.Instance = instance;
    initInfo.PhysicalDevice = physicalDevice;
    initInfo.Device = device;
    initInfo.QueueFamily = queueFamily;
    initInfo.Queue = queue;
    initInfo.DescriptorPoolSize = 100;
    initInfo.MinImageCount = minImageCount;
    initInfo.ImageCount = imageCount;
    initInfo.UseDynamicRendering = true;
    initInfo.CustomShaderFragCreateInfo = customFragInfo;
    initInfo.PipelineInfoMain.PipelineRenderingCreateInfo = renderingInfo;
    initInfo.PipelineInfoMain.FragSpecializationInfo = &fragSpec;

    if (!ImGui_ImplVulkan_Init(&initInfo)) {
        throw std::runtime_error("Failed to initialize ImGui Vulkan backend!");
    }

    m_initialized = true;
    Logger::info("Dear ImGui initialized with dynamic rendering (UI DPI scale: {:.2f}x, HDR mode: {}, paperWhite: {:.0f} nits).",
                 m_uiScale, static_cast<uint32_t>(m_hdrMode), m_paperWhiteNits);
}

float GuiManager::computeUiScale() const {
    if (!m_window) return 1.0f;
    float displayScale = SDL_GetWindowDisplayScale(m_window);
    if (displayScale <= 0.0f) displayScale = 1.0f;
    float pixelDensity = SDL_GetWindowPixelDensity(m_window);
    if (pixelDensity <= 0.0f) pixelDensity = 1.0f;
    return std::clamp(displayScale / pixelDensity, 0.5f, 4.0f);
}

void GuiManager::applyStyleAndDpiScale(float uiScale) {
    m_uiScale = std::clamp(uiScale, 0.5f, 4.0f);

    ImGuiStyle& style = ImGui::GetStyle();
    style = ImGuiStyle();
    ImGui::StyleColorsDark(&style);

    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.Colors[ImGuiCol_WindowBg]         = ImVec4(0.06f, 0.08f, 0.12f, 0.76f);
    style.Colors[ImGuiCol_TitleBg]          = ImVec4(0.04f, 0.06f, 0.09f, 0.82f);
    style.Colors[ImGuiCol_TitleBgActive]    = ImVec4(0.08f, 0.14f, 0.22f, 0.88f);
    style.Colors[ImGuiCol_TitleBgCollapsed] = ImVec4(0.04f, 0.06f, 0.09f, 0.60f);
    style.Colors[ImGuiCol_PopupBg]          = ImVec4(0.07f, 0.09f, 0.13f, 0.88f);
    style.Colors[ImGuiCol_Border]           = ImVec4(0.25f, 0.35f, 0.45f, 0.55f);

    if (std::abs(m_uiScale - 1.0f) > 0.001f) {
        style.ScaleAllSizes(m_uiScale);
    }
    style.FontScaleDpi = m_uiScale;
}

bool GuiManager::needsPipelineUpdate(VkFormat colorFormat, HdrDisplayMode hdrMode, float paperWhiteNits) const {
    if (!m_initialized) return false;
    const float clampedPw = (paperWhiteNits > 0.0f) ? paperWhiteNits : 200.0f;
    if (colorFormat != m_colorFormat || hdrMode != m_hdrMode) {
        return true;
    }
    if (hdrMode != HdrDisplayMode::SDR && std::abs(clampedPw - m_paperWhiteNits) > 0.5f) {
        return true;
    }
    return false;
}

void GuiManager::updateSwapchainFormat(VkFormat colorFormat, HdrDisplayMode hdrMode, float paperWhiteNits, uint32_t imageCount) {
    if (!m_initialized) return;
    const float clampedPw = (paperWhiteNits > 0.0f) ? paperWhiteNits : 200.0f;
    const bool pipeChanged = needsPipelineUpdate(colorFormat, hdrMode, clampedPw);
    if (!pipeChanged && imageCount == m_imageCount) {
        return;
    }

    if (imageCount != m_imageCount && imageCount >= 2u) {
        ImGui_ImplVulkan_SetMinImageCount(2u);
        m_imageCount = imageCount;
    }
    if (!pipeChanged) {
        return;
    }

    m_colorFormat = colorFormat;
    m_hdrMode = hdrMode;
    m_paperWhiteNits = clampedPw;

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.colorAttachmentCount = 1;
    renderingInfo.pColorAttachmentFormats = &m_colorFormat;

    ImGuiFragSpecData specData{
        static_cast<uint32_t>(m_hdrMode),
        m_paperWhiteNits
    };
    const std::array<VkSpecializationMapEntry, 2> specEntries = {{
        { 0u, offsetof(ImGuiFragSpecData, hdrMode), sizeof(uint32_t) },
        { 1u, offsetof(ImGuiFragSpecData, paperWhiteNits), sizeof(float) }
    }};
    VkSpecializationInfo fragSpec{};
    fragSpec.mapEntryCount = static_cast<uint32_t>(specEntries.size());
    fragSpec.pMapEntries = specEntries.data();
    fragSpec.dataSize = sizeof(ImGuiFragSpecData);
    fragSpec.pData = &specData;

    ImGui_ImplVulkan_PipelineInfo pipeInfo{};
    pipeInfo.PipelineRenderingCreateInfo = renderingInfo;
    pipeInfo.FragSpecializationInfo = &fragSpec;
    ImGui_ImplVulkan_CreateMainPipeline(&pipeInfo);
}

GuiManager::~GuiManager() {
    if (m_initialized) {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        Logger::info("Dear ImGui shutdown.");
    }
}

bool GuiManager::processEvent(const SDL_Event& event) {
    if (m_initialized) {
        if (event.type == SDL_EVENT_WINDOW_DISPLAY_SCALE_CHANGED ||
            event.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED) {
            float newScale = computeUiScale();
            if (std::abs(newScale - m_uiScale) > 0.005f) {
                Logger::info("ImGui DPI UI scale updated: {:.2f}x -> {:.2f}x", m_uiScale, newScale);
                applyStyleAndDpiScale(newScale);
            }
        }
        return ImGui_ImplSDL3_ProcessEvent(&event);
    }
    return false;
}

void GuiManager::setInputSuppressed(bool suppressed) {
    m_inputSuppressed = suppressed;
    if (!m_initialized) return;
    ImGuiIO& io = ImGui::GetIO();
    if (suppressed) {
        io.ConfigFlags &= ~(ImGuiConfigFlags_NavEnableGamepad | ImGuiConfigFlags_NavEnableKeyboard);
        io.ConfigFlags |= ImGuiConfigFlags_NoMouse;
    } else {
        io.ConfigFlags |= (ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad);
        io.ConfigFlags &= ~ImGuiConfigFlags_NoMouse;
    }
}

void GuiManager::newFrame() {
    if (!m_initialized) return;
    setInputSuppressed(m_inputSuppressed);
    float currentScale = computeUiScale();
    if (std::abs(currentScale - m_uiScale) > 0.005f) {
        Logger::info("ImGui DPI UI scale synchronized on frame start: {:.2f}x -> {:.2f}x", m_uiScale, currentScale);
        applyStyleAndDpiScale(currentScale);
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
}

bool GuiManager::wantCaptureMouse() const {
    if (!m_initialized) return false;
    return ImGui::GetIO().WantCaptureMouse;
}

bool GuiManager::wantCaptureKeyboard() const {
    if (!m_initialized) return false;
    return ImGui::GetIO().WantCaptureKeyboard;
}

bool GuiManager::wantTextInput() const {
    if (!m_initialized) return false;
    return ImGui::GetIO().WantTextInput;
}

bool GuiManager::hasOpenPopupOrActiveItem() const {
    if (!m_initialized) return false;
    return ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel) ||
           ImGui::IsAnyItemActive();
}

bool GuiManager::closeOpenPopupOrActiveItem() {
    if (!m_initialized) return false;
    return hasOpenPopupOrActiveItem();
}

void GuiManager::resetHistory() {
    for (size_t i = 0; i < HISTORY_SIZE; ++i) {
        m_frameTimeHistory[i] = 0.0f;
    }
    m_historyOffset = 0;
    m_smoothedFrameTime = 0.0f;
}

// Renders an unobtrusive, stylish visual indicator at the bottom edge of an informational panel's
// bounding box whenever lower content is obscured/clipped, with click-to-scroll and pulse animations.
static void renderMoreDataBelowIndicator(const char* panelId, float s = 1.0f) {
    (void)panelId;
    float scrollY = ImGui::GetScrollY();
    float scrollMaxY = ImGui::GetScrollMaxY();

    // Only display when lower content is obscured below the bottom of the bounding box
    if (scrollMaxY > 2.0f && scrollY < (scrollMaxY - 2.0f)) {
        ImVec2 winPos = ImGui::GetWindowPos();
        ImVec2 winSize = ImGui::GetWindowSize();
        ImDrawList* drawList = ImGui::GetWindowDrawList();

        // 1. Subtle bottom edge fade-out gradient to soften obscured content at the boundary
        float fadeH = 26.0f * s;
        ImVec2 fadeMin(winPos.x + 2.0f, winPos.y + winSize.y - fadeH - 2.0f);
        ImVec2 fadeMax(winPos.x + winSize.x - 2.0f, winPos.y + winSize.y - 2.0f);
        drawList->AddRectFilledMultiColor(
            fadeMin, fadeMax,
            IM_COL32(8, 12, 18, 0),     // Top: transparent
            IM_COL32(8, 12, 18, 0),
            IM_COL32(8, 12, 18, 240),   // Bottom: dark window background
            IM_COL32(8, 12, 18, 240)
        );

        // 2. Centered small visual icon pill pinned to the bottom of the bounding box
        float pillW = 44.0f * s;
        float pillH = 18.0f * s;
        float centerX = winPos.x + winSize.x * 0.5f;
        float pillBottomY = winPos.y + winSize.y - 6.0f * s;
        float pillTopY = pillBottomY - pillH;

        ImVec2 pillMin(centerX - pillW * 0.5f, pillTopY);
        ImVec2 pillMax(centerX + pillW * 0.5f, pillBottomY);

        // Subtle dynamic breath pulse
        float time = static_cast<float>(ImGui::GetTime());
        float pulse = 0.82f + 0.18f * std::sin(time * 3.5f);

        ImU32 pillBg = IM_COL32(14, 22, 34, static_cast<int>(230 * pulse));
        ImU32 pillBorder = IM_COL32(40, 160, 240, static_cast<int>(180 * pulse));
        ImU32 arrowColor = IM_COL32(80, 220, 255, static_cast<int>(255 * pulse));

        // Hover & Click interaction
        ImVec2 mousePos = ImGui::GetIO().MousePos;
        bool hovered = (mousePos.x >= pillMin.x && mousePos.x <= pillMax.x &&
                        mousePos.y >= pillMin.y && mousePos.y <= pillMax.y);
        if (hovered) {
            pillBg = IM_COL32(20, 36, 56, 250);
            pillBorder = IM_COL32(100, 240, 255, 255);
            arrowColor = IM_COL32(255, 255, 255, 255);
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                ImGui::SetScrollY(std::min(scrollMaxY, scrollY + 140.0f * s));
            }
            ImGui::SetTooltip("More content below (use mouse scroll wheel)");
        }

        // Rounded pill background & border
        drawList->AddRectFilled(pillMin, pillMax, pillBg, 9.0f * s);
        drawList->AddRect(pillMin, pillMax, pillBorder, 9.0f * s, 0, 1.2f * s);

        // Crisp down chevron icon
        float arrowCenterY = (pillMin.y + pillMax.y) * 0.5f - 1.0f * s;
        float arrowHalfW = 6.0f * s;
        float arrowH = 5.0f * s;

        ImVec2 p1(centerX - arrowHalfW, arrowCenterY - arrowH * 0.5f);
        ImVec2 p2(centerX, arrowCenterY + arrowH * 0.5f);
        ImVec2 p3(centerX + arrowHalfW, arrowCenterY - arrowH * 0.5f);

        drawList->AddLine(p1, p2, arrowColor, 2.0f * s);
        drawList->AddLine(p2, p3, arrowColor, 2.0f * s);
    }
}

bool GuiManager::render(VkCommandBuffer cmd, VkImageView targetView, uint32_t width, uint32_t height,

                        Config& config, const FrameStats& stats, bool& cameraMode, Camera* camera,
                        const DisplayInfo* displayInfo, bool isFullscreen,
                        GuiActions* actions,
                        const std::vector<SceneEntry>& availableScenes, int currentSceneIndex) {
    if (!m_initialized) return false;

    bool settingsChanged = false;

    // Record true instantaneous frame time from GPU execution
    float currentFrameTime = static_cast<float>(
        stats.current_frame_time_ms > 0.001 ? stats.current_frame_time_ms :
        ((stats.primary_gpu_time_ms + stats.upways_time_ms + stats.tonemap_time_ms > 0.001) ?
         (stats.primary_gpu_time_ms + stats.upways_time_ms + stats.tonemap_time_ms) : stats.avg_frame_time_ms));
    const bool hasValidGpuTiming = (currentFrameTime > 0.001f);

    if (hasValidGpuTiming) {
        // Fast-adapting exponential moving average (alpha = 0.25) for responsive yet rock-solid, flicker-free HUD readout
        if (m_smoothedFrameTime <= 0.001f) {
            m_smoothedFrameTime = currentFrameTime;
        } else {
            m_smoothedFrameTime = m_smoothedFrameTime * 0.75f + currentFrameTime * 0.25f;
        }

        m_frameTimeHistory[m_historyOffset] = currentFrameTime;
        m_historyOffset = (m_historyOffset + 1) % HISTORY_SIZE;
    }

    float currentPresTime = static_cast<float>(stats.presentation_time_ms > 0.001 ? stats.presentation_time_ms : currentFrameTime);
    if (currentPresTime > 0.001f) {
        if (m_smoothedPresTime <= 0.001f) {
            m_smoothedPresTime = currentPresTime;
        } else {
            m_smoothedPresTime = m_smoothedPresTime * 0.75f + currentPresTime * 0.25f;
        }
    }

    // Compute min, max, avg across recent rolling history (last 60 frames)
    float historyMin = 1e9f, historyMax = 0.0f, historySum = 0.0f;
    int validCount = 0;
    for (size_t i = 0; i < HISTORY_SIZE; ++i) {
        if (m_frameTimeHistory[i] > 0.001f) {
            historyMin = std::min(historyMin, m_frameTimeHistory[i]);
            historyMax = std::max(historyMax, m_frameTimeHistory[i]);
            historySum += m_frameTimeHistory[i];
            validCount++;
        }
    }
    float historyAvg = validCount > 0 ? (historySum / validCount) : currentFrameTime;
    if (historyMin > 1e8f) historyMin = currentFrameTime;

    // =========================================================================
    // Responsive Layout Calculation (Using ImGui Virtual Canvas DisplaySize)
    // =========================================================================
    ImGuiIO& io = ImGui::GetIO();
    float dispW = (io.DisplaySize.x > 0.0f) ? io.DisplaySize.x : static_cast<float>(width);
    float dispH = (io.DisplaySize.y > 0.0f) ? io.DisplaySize.y : static_cast<float>(height);

    float aspect = (height > 0) ? (static_cast<float>(width) / static_cast<float>(height)) : 1.0f;
    bool isPortrait = (aspect < 1.05f);
    const float s = m_uiScale;

    std::string modelFullLabel;
    std::string modelGraphTag;
    ImVec4 modelBadgeColor(0.35f, 0.95f, 0.55f, 1.0f);
    if (config.upscaler_mode == UpscalerMode::Upways || config.denoiser_mode == DenoiserMode::Upways) {
        const bool isDeck = (stats.upways_model_str == "deck-v1");
        const bool isFp8 = (!isDeck && stats.upways_precision_str == "fp8");
        const char* modeRole = (config.upscaler_mode == UpscalerMode::Upways)
            ? "SR"
            : ((config.upscaler_mode == UpscalerMode::FSR) ? "Denoiser + FSR" : "Native Denoiser");
        if (isDeck) {
            modelFullLabel = std::format("Upways Deck Lite v1 (INT8 DP4a · {})", modeRole);
            modelGraphTag = "Deck Lite v1 [INT8 DP4a]";
        } else {
            const char* precType = isFp8 ? "FP8 WMMA" : "INT8 WMMA";
            modelFullLabel = std::format("Upways v6.4 GenSS-RT ({} · {})", precType, modeRole);
            modelGraphTag = std::format("Upways v6.4 [{}]", precType);
        }
    } else if (config.upscaler_mode == UpscalerMode::FSR) {
        modelBadgeColor = ImVec4(0.55f, 0.85f, 1.0f, 1.0f);
        if (config.denoiser_mode == DenoiserMode::Reblur) {
            modelFullLabel = std::format("{} + ReBLUR v2 (Analytical SR)", stats.upscaler_mode_str);
            modelGraphTag = std::format("{} + ReBLUR", stats.upscaler_mode_str);
        } else {
            modelFullLabel = std::format("{} (Analytical SR)", stats.upscaler_mode_str);
            modelGraphTag = stats.upscaler_mode_str;
        }
    } else if (config.denoiser_mode == DenoiserMode::Reblur) {
        modelBadgeColor = ImVec4(0.55f, 0.85f, 1.0f, 1.0f);
        modelFullLabel = "ReBLUR v2 (Analytical Denoiser)";
        modelGraphTag = "ReBLUR v2 [Analytical]";
    } else if (config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
        modelBadgeColor = ImVec4(0.55f, 0.85f, 1.0f, 1.0f);
        modelFullLabel = "FSR Ray Regeneration (4-Signal)";
        modelGraphTag = "FSR Ray Regen";
    } else {
        modelBadgeColor = ImVec4(0.75f, 0.80f, 0.86f, 1.0f);
        modelFullLabel = "Pure Monte Carlo (Native 1.0x)";
        modelGraphTag = "Pure MC [Native]";
    }

    if (!config.enable_gui && config.mini_hud) {
        float fps = (m_smoothedFrameTime > 0.0001f) ? (1000.0f / m_smoothedFrameTime) : 0.0f;
        float presFps = (m_smoothedPresTime > 0.0001f) ? (1000.0f / m_smoothedPresTime) : fps;
        ImGui::SetNextWindowPos(ImVec2(16.0f * s, 16.0f * s), ImGuiCond_Always);
        ImGui::SetNextWindowBgAlpha(0.66f);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * s, 8.0f * s));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.32f, 0.42f, 0.54f, 0.65f));
        ImGuiWindowFlags miniFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                     ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                     ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoInputs;
        if (ImGui::Begin("##MiniPerfHud", nullptr, miniFlags)) {
            if (currentSceneIndex >= 0 && static_cast<size_t>(currentSceneIndex) < availableScenes.size()) {
                if (stats.is_scene_loading) {
                    ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s  [Loading...]",
                                       availableScenes[currentSceneIndex].label.c_str());
                } else {
                    ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s",
                                       availableScenes[currentSceneIndex].label.c_str());
                }
            }
            ImVec4 fpsColor = (m_smoothedFrameTime <= 16.67f) ? ImVec4(0.25f, 1.0f, 0.48f, 1.0f)
                            : ((m_smoothedFrameTime <= 33.33f) ? ImVec4(1.0f, 0.82f, 0.25f, 1.0f)
                                                               : ImVec4(1.0f, 0.35f, 0.35f, 1.0f));
            ImGui::SetWindowFontScale(1.45f);
            ImGui::TextColored(fpsColor, "%.0f FPS", presFps);
            ImGui::SetWindowFontScale(1.0f);
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(0.86f, 0.90f, 0.96f, 1.0f), " (%.2f ms)", m_smoothedFrameTime);

            if (config.upscaler_mode == UpscalerMode::Upways || config.denoiser_mode == DenoiserMode::Upways) {
                ImGui::TextColored(modelBadgeColor, "%s  [%.2f ms]", modelFullLabel.c_str(), stats.upways_time_ms);
            } else {
                ImGui::TextColored(modelBadgeColor, "%s", modelFullLabel.c_str());
            }

            char overlayBuf[96];
            std::snprintf(overlayBuf, sizeof(overlayBuf), "%s | %.2f ms", modelGraphTag.c_str(), currentFrameTime);
            float graphMax = std::max(16.0f, historyMax * 1.25f);
            ImGui::PlotLines("##MiniFrameTime", m_frameTimeHistory, static_cast<int>(HISTORY_SIZE), m_historyOffset,
                             overlayBuf, 0.0f, graphMax, ImVec2(280.0f * s, 46.0f * s));
            ImGui::TextDisabled("Min %.1f | Avg %.1f | Max %.1f ms", historyMin, historyAvg, historyMax);
            ImGui::TextDisabled("D-Pad L/R or [/]: A/B Model | Start/H: Menu");
        }
        ImGui::End();
        ImGui::PopStyleColor();
        ImGui::PopStyleVar(2);
    } else if (config.enable_gui) {

    ImGuiCond layoutCond = ImGuiCond_FirstUseEver;
    if (!m_layoutInitialized || m_lastWasPortrait != isPortrait ||
        m_lastWidth != width || m_lastHeight != height ||
        m_lastDispW != dispW || m_lastDispH != dispH || std::abs(m_lastUiScale - s) > 0.005f) {
        layoutCond = ImGuiCond_Always;
        m_layoutInitialized = true;
        m_lastWasPortrait = isPortrait;
        m_lastWidth = width;
        m_lastHeight = height;
        m_lastDispW = dispW;
        m_lastDispH = dispH;
        m_lastUiScale = s;
    }

    float hudX = 20.0f * s;
    float hudY = 20.0f * s;
    float hudW = std::min(460.0f * s, dispW - 40.0f * s);
    float hudH = std::min(dispH - 40.0f * s, 1100.0f * s);

    float ctrlW = std::min(480.0f * s, dispW - 40.0f * s);
    float ctrlX = std::max(20.0f * s, dispW - ctrlW - 20.0f * s);
    float ctrlY = 20.0f * s;
    float ctrlH = std::min(dispH - 40.0f * s, 1550.0f * s);

    const bool isCompactLandscape = !isPortrait && (dispW <= 1360.0f * s);
    if (isPortrait) {
        // Vertical stacked layout on the left: leaves the right side unobstructed for the 3D scene
        float sidebarW = std::min(440.0f * s, dispW * 0.45f);
        if (sidebarW < 320.0f * s) sidebarW = std::max(260.0f * s, dispW - 24.0f * s);

        hudX = 12.0f * s;
        hudY = 12.0f * s;
        hudW = sidebarW;
        hudH = std::min(dispH * 0.45f, 750.0f * s);

        ctrlX = 12.0f * s;
        ctrlY = hudY + hudH + 12.0f * s;
        ctrlW = sidebarW;
        ctrlH = std::max(200.0f * s, dispH - ctrlY - 12.0f * s);
    } else if (isCompactLandscape) {
        // Handheld / compact landscape (e.g. Steam Deck 1280x800): compact open telemetry card + narrow sidebar
        hudX = 10.0f * s;
        hudY = 10.0f * s;
        hudW = std::min(400.0f * s, dispW * 0.34f);
        hudH = std::min(dispH - 20.0f * s, 385.0f * s);

        ctrlW = std::min(360.0f * s, dispW * 0.32f);
        ctrlX = std::max(hudX + hudW + 10.0f * s, dispW - ctrlW - 10.0f * s);
        ctrlY = 10.0f * s;
        ctrlH = dispH - 20.0f * s;
    } else {
        // Landscape layout: HUD on left, Control panel docked safely on right edge
        hudX = 20.0f * s;
        hudY = 20.0f * s;
        hudW = std::min(460.0f * s, (dispW - 60.0f * s) * 0.5f);
        hudH = std::min(dispH - 40.0f * s, 1100.0f * s);

        ctrlW = std::min(480.0f * s, (dispW - 60.0f * s) * 0.5f);
        ctrlX = std::max(hudX + hudW + 20.0f * s, dispW - ctrlW - 20.0f * s);
        ctrlY = 20.0f * s;
        ctrlH = std::min(dispH - 40.0f * s, 1550.0f * s);
    }

    // =========================================================================
    // WINDOW 1: Pathways Live Profiler & Telemetry HUD
    // =========================================================================
    float fps = (m_smoothedFrameTime > 0.0001f) ? (1000.0f / m_smoothedFrameTime) : 0.0f;
    float presFps = (m_smoothedPresTime > 0.0001f) ? (1000.0f / m_smoothedPresTime) : fps;
    float avgFps = (historyAvg > 0.0001f) ? (1000.0f / historyAvg) : 0.0f;

    char hudTitle[200];
    if (config.target_fps > 0) {
        std::snprintf(hudTitle, sizeof(hudTitle), "%.0f FPS (%.2f ms) | %s  [GPU %.2f ms]###TelemetryHUD",
                      presFps, currentPresTime, modelGraphTag.c_str(), currentFrameTime);
    } else {
        std::snprintf(hudTitle, sizeof(hudTitle), "%.0f FPS (%.2f ms) | %s###TelemetryHUD",
                      fps, currentFrameTime, modelGraphTag.c_str());
    }

    ImGui::SetNextWindowPos(ImVec2(hudX, hudY), layoutCond);
    ImGui::SetNextWindowSize(ImVec2(hudW, hudH), layoutCond);
    ImGui::SetNextWindowCollapsed(false, layoutCond);

    ImGuiWindowFlags hudFlags = ImGuiWindowFlags_NoScrollbar;
    ImGui::SetNextWindowBgAlpha(0.76f);
    if (ImGui::Begin(hudTitle, nullptr, hudFlags)) {
        if (stats.mgpu_mode_str != "off" && stats.secondary_gpu_time_ms > 0.001) {
            ImGui::TextColored(ImVec4(0.2f, 0.8f, 1.0f, 1.0f), "Dual %s Pure Vulkan 1.4 Path Tracer", stats.arch_name.c_str());
        } else {
            ImGui::TextColored(ImVec4(0.2f, 0.8f, 1.0f, 1.0f), "%s Pure Vulkan 1.4 Path Tracer", stats.arch_name.c_str());
        }
        if (cameraMode) {
            float camSpeed = camera ? camera->getEffectiveSpeed() : 3.5f;
            float targetDist = camera ? camera->getCurrentTargetDistance() : 2.0f;
            if (camera && camera->isOrbiting()) {
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1.0f), "[MODE] CTRL ARC ORBIT (Radius: %.2f m | A/D: Arc | W/S: Dolly | Q/E/Space/C: Elev)", camera->getOrbitRadius());
            } else {
                ImGui::TextColored(ImVec4(1.0f, 0.45f, 0.35f, 1.0f), "[MODE] FPS Navigation (Speed: %.2f m/s | Target Dist: %.2f m | LT/RT: Down/Up | A/Shift: Sprint | Start/H/F1: Toggle UI)", camSpeed, targetDist);
            }
        } else {
            ImGui::TextColored(ImVec4(0.35f, 1.0f, 0.45f, 1.0f), "[MODE] UI Control Panel Active (Start/H/F1: Hide UI & Fly | TAB/Click: Fly w/ HUD)");
        }
        ImGui::Separator();

        // 0. Prominent Obvious FPS Hero Display Card
        ImGui::Spacing();
        ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.06f, 0.10f, 0.16f, 0.55f));
        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f * s, 8.0f * s));
        if (ImGui::BeginChild("FpsHeroCard", ImVec2(hudW - 40.0f * s, 62.0f * s), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar)) {

            ImGui::BeginGroup();
            ImGui::SetWindowFontScale(2.0f);
            if (config.target_fps > 0) {
                // When frame pacing is active, hero metric is the display presentation framerate
                if (presFps >= static_cast<float>(config.target_fps) - 1.5f) {
                    ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.45f, 1.0f), "%.0f FPS", presFps);
                } else if (presFps >= 30.0f) {
                    ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1.0f), "%.0f FPS", presFps);
                } else {
                    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%.0f FPS", presFps);
                }
                ImGui::SetWindowFontScale(0.82f);
                ImGui::TextDisabled("Paced Display Rate");
            } else {
                // Uncapped mode: hero metric is execution throughput
                if (fps >= 60.0f) {
                    ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.45f, 1.0f), "%.0f FPS", fps);
                } else if (fps >= 30.0f) {
                    ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.2f, 1.0f), "%.0f FPS", fps);
                } else {
                    ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%.0f FPS", fps);
                }
                ImGui::SetWindowFontScale(0.82f);
                ImGui::TextDisabled("GPU Exec Time");
            }
            ImGui::SetWindowFontScale(1.0f);
            ImGui::EndGroup();

            ImGui::SameLine(hudW * 0.42f);
            ImGui::BeginGroup();
            if (config.target_fps > 0) {
                float targetBudgetMs = 1000.0f / static_cast<float>(config.target_fps);
                float idleMs = std::max(0.0f, targetBudgetMs - currentFrameTime);
                if (stats.accumulation_complete && config.max_accum_frames > 0) {
                    ImGui::TextColored(ImVec4(0.35f, 0.90f, 1.0f, 1.0f), "GPU Latency:  %.2f ms (Idle/Paused)", currentFrameTime);
                } else {
                    ImGui::TextColored(ImVec4(0.35f, 0.90f, 1.0f, 1.0f), "GPU Latency:  %.2f ms (%.0f FPS)", currentFrameTime, fps);
                }
                if (config.adaptive_spp) {
                    ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.5f, 1.0f), "Dynamic:      %u SPP, %u Bounces", stats.dynamic_spp, stats.dynamic_bounces);
                } else {
                    ImGui::TextColored(ImVec4(0.85f, 0.85f, 0.85f, 1.0f), "Static:       %u SPP, %u Bounces", config.spp, config.max_bounces);
                }
                ImGui::TextColored(ImVec4(0.7f, 0.85f, 1.0f, 1.0f), "Headroom:     %.2f ms idle", idleMs);
            } else {
                ImGui::TextColored(ImVec4(0.85f, 0.85f, 0.85f, 1.0f), "Presentation: %.1f FPS", presFps);
                ImGui::TextColored(ImVec4(0.85f, 0.85f, 0.85f, 1.0f), "GPU Latency:  %.2f ms", currentFrameTime);
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Rolling Avg:  %.1f FPS", avgFps);
            }
            ImGui::EndGroup();
        }
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();
        if (config.upscaler_mode == UpscalerMode::Upways || config.denoiser_mode == DenoiserMode::Upways) {
            ImGui::TextColored(modelBadgeColor, "Model: %s  |  Upways: %.2f ms", modelFullLabel.c_str(), stats.upways_time_ms);
        } else {
            ImGui::TextColored(modelBadgeColor, "Model: %s", modelFullLabel.c_str());
        }
        ImGui::Spacing();

        // 1. Target Status Banner
        if (config.target_fps > 0) {
            float targetBudgetMs = 1000.0f / static_cast<float>(config.target_fps);
            float idleHeadroom = std::max(0.0f, targetBudgetMs - currentFrameTime);
            if (stats.accumulation_complete && config.max_accum_frames > 0) {
                ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f),
                    "[PACED %u FPS | CONVERGED %u/%u] Display: %.1f FPS (%.2f ms) | GPU: Idle (Paused) | %u SPP, %u Bounces",
                    config.target_fps, stats.total_samples, config.max_accum_frames, presFps, m_smoothedPresTime, stats.dynamic_spp, stats.dynamic_bounces);
            } else if (config.adaptive_spp) {
                ImGui::TextColored(ImVec4(0.2f, 0.95f, 0.4f, 1.0f),
                    "[PACED %u FPS | ADAPTIVE] Display: %.1f FPS (%.2f ms) | GPU: %.2f ms (%.2f ms idle) | Dynamic: %u SPP, %u Bounces",
                    config.target_fps, presFps, m_smoothedPresTime, currentFrameTime, idleHeadroom, stats.dynamic_spp, stats.dynamic_bounces);
            } else {
                ImGui::TextColored(ImVec4(0.2f, 0.95f, 0.4f, 1.0f),
                    "[PACED %u FPS] Display: %.1f FPS (%.2f ms) | GPU Work: %.2f ms (%.2f ms idle)",
                    config.target_fps, presFps, m_smoothedPresTime, currentFrameTime, idleHeadroom);
            }
        } else {
            if (stats.accumulation_complete && config.max_accum_frames > 0) {
                ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f), "[CONVERGED %u/%u] Display: %.1f FPS | GPU: Idle (Paused)",
                                   stats.total_samples, config.max_accum_frames, presFps);
            } else {
                bool targetPass = currentFrameTime < config.target_frame_time_ms;
                if (targetPass) {
                    ImGui::TextColored(ImVec4(0.2f, 0.95f, 0.4f, 1.0f), "[BUDGET ACHIEVED] Sub-%.1fms Target (<%.1f ms): %.2f ms | %.1f FPS",
                                       config.target_frame_time_ms, config.target_frame_time_ms,
                                       currentFrameTime, currentFrameTime > 0.0f ? 1000.0f / currentFrameTime : 0.0f);
                } else {
                    ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1.0f), "[CONVERGING] Frame Latency: %.2f ms | %.1f FPS (Target: <%.1f ms)",
                                       currentFrameTime, currentFrameTime > 0.0f ? 1000.0f / currentFrameTime : 0.0f, config.target_frame_time_ms);
                }
            }
        }

        float displayFps = m_smoothedFrameTime > 0.0001f ? (1000.0f / m_smoothedFrameTime) : 0.0f;
        ImGui::Text("GPU Exec Time: %5.2f ms | FPS: %5.1f", m_smoothedFrameTime, displayFps);
        ImGui::Text("Min: %5.2f ms | Max: %5.2f ms | Avg: %5.2f ms (%4.0f FPS)",
                    historyMin, historyMax, historyAvg, historyAvg > 0.0f ? 1000.0f / historyAvg : 0.0f);

        ImGui::Separator();

        // 2. Latency Rolling Graph with Target Budget Line
        char overlayBuf[128];
        std::snprintf(overlayBuf, sizeof(overlayBuf), "%s  |  %.2f ms", modelGraphTag.c_str(), currentFrameTime);
        float graphMax = std::max(16.0f, historyMax * 1.2f);
        ImGui::PlotLines("Latency", m_frameTimeHistory, static_cast<int>(HISTORY_SIZE), m_historyOffset,
                         overlayBuf, 0.0f, graphMax, ImVec2(hudW - 60.0f * s, 75.0f * s));
        ImGui::TextDisabled("%.1fms Budget Line (%.0f FPS Target)", config.target_frame_time_ms, 1000.0f / config.target_frame_time_ms);

        ImGui::Separator();

        if (stats.open_world.active) {
            if (ImGui::CollapsingHeader("Open-World Streaming Telemetry", ImGuiTreeNodeFlags_DefaultOpen)) {
                const auto& ow = stats.open_world;
                ImGui::TextColored(ImVec4(0.35f, 0.90f, 1.0f, 1.0f), "Source: %s", ow.world_source.c_str());
                const bool showKm = (std::abs(ow.cam_world_pos[0]) > 1000.0 || std::abs(ow.cam_world_pos[2]) > 1000.0);
                if (showKm) {
                    ImGui::Text("World Pos: (%.2f km, %.1f m, %.2f km)",
                                ow.cam_world_pos[0] * 0.001, ow.cam_world_pos[1], ow.cam_world_pos[2] * 0.001);
                } else {
                    ImGui::Text("World Pos: (%.1f, %.1f, %.1f) m",
                                ow.cam_world_pos[0], ow.cam_world_pos[1], ow.cam_world_pos[2]);
                }
                ImGui::Text("Origin:    (%.1f, %.1f, %.1f) m | Sector (%d, %d)",
                            ow.world_origin[0], ow.world_origin[1], ow.world_origin[2],
                            ow.cam_sector[0], ow.cam_sector[1]);
                ImGui::Text("Sectors:   %u/%u Res (%u Str / %u Gen) | HiRes: %u",
                            ow.resident_sectors, ow.active_sectors, ow.streaming_sectors, ow.generating_sectors,
                            ow.high_res_sectors);
                if (ow.active_horizon_tiles > 0 || ow.horizon_draw_dist_km > 0.5) {
                    ImGui::Text("Horizon:   %.1f km | %u/%u Res (%u Drawn) | Swaps %llu",
                                ow.horizon_draw_dist_km, ow.resident_horizon_tiles, ow.active_horizon_tiles,
                                ow.visible_horizon_tiles, static_cast<unsigned long long>(ow.horizon_swaps_total));
                    ImGui::Text("           Fades %u active (%llu done)",
                                ow.active_cross_fades, static_cast<unsigned long long>(ow.cross_fades_completed));
                }
                if (ImGui::Checkbox("Aerial Perspective", &config.world_aerial_perspective)) {
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                ImGui::SameLine();
                if (ImGui::Checkbox("Stochastic LOD Fade", &config.world_stochastic_lod)) {
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (ImGui::SliderFloat("DAG Error (px)", &config.world_lod_error_px, 0.25f, 4.0f, "%.2f px")) {
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                const char* clusterViewItems[] = { "Off", "DAG LOD Levels", "Cluster IDs" };
                int clusterViewIdx = static_cast<int>(std::min<uint32_t>(config.world_cluster_debug_mode, 2u));
                if (ImGui::Combo("Cluster View", &clusterViewIdx, clusterViewItems, 3)) {
                    config.world_cluster_debug_mode = static_cast<uint32_t>(clusterViewIdx);
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                ImGui::Text("History:   Loaded %llu | Unloaded %llu | Rebases %llu",
                            static_cast<unsigned long long>(ow.sectors_loaded_total),
                            static_cast<unsigned long long>(ow.sectors_unloaded_total),
                            static_cast<unsigned long long>(ow.origin_rebases_total));
                ImGui::Text("ClusterDAG: %u Nodes (%u Shared BLAS) | Legacy %u Groups",
                            ow.active_dag_nodes, ow.shared_prototype_blases, ow.active_cluster_groups);
                ImGui::Text("Meshes:    %u Res / %u Flight / %u Queued (Evict %llu)",
                            ow.meshes_resident, ow.meshes_in_flight, ow.meshes_queued,
                            static_cast<unsigned long long>(ow.meshes_evicted_total));
                ImGui::Text("Textures:  %u Res / %u Flight / %u Queued (Evict %llu)",
                            ow.textures_resident, ow.textures_in_flight, ow.textures_queued,
                            static_cast<unsigned long long>(ow.textures_evicted_total));
                if (ow.soft_vram_budget_mb > 0.0) {
                    ImGui::Text("StreamVRAM: %.1f / %.0f MB", ow.tracked_vram_mb, ow.soft_vram_budget_mb);
                } else {
                    ImGui::Text("StreamVRAM: %.1f MB (Unlimited)", ow.tracked_vram_mb);
                }

                ImGui::PushID("OpenWorldTeleportBar");
                if (ImGui::SmallButton("+5 km Jump")) {
                    if (actions) {
                        actions->openWorldTeleportAction = 1;
                        actions->resetAccumulation = true;
                    }
                    settingsChanged = true;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("+50 km Teleport")) {
                    if (actions) {
                        actions->openWorldTeleportAction = 2;
                        actions->resetAccumulation = true;
                    }
                    settingsChanged = true;
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Origin (0,0)")) {
                    if (actions) {
                        actions->openWorldTeleportAction = 3;
                        actions->resetAccumulation = true;
                    }
                    settingsChanged = true;
                }
                ImGui::PopID();

                ImGui::PushID("OpenWorldTimeBar");
                ImGui::Text("Time:");
                ImGui::SameLine();
                auto drawTimeBtn = [&](const char* label, const char* key) {
                    const bool active = (config.world_time == key);
                    if (active) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.60f, 0.96f, 1.0f));
                    }
                    if (ImGui::SmallButton(label) && !active) {
                        config.world_time = key;
                        config.world_time_explicit = true;
                        if (actions) {
                            actions->worldTimeChanged = true;
                            actions->newWorldTime = key;
                            actions->resetAccumulation = true;
                        }
                        settingsChanged = true;
                    }
                    if (active) ImGui::PopStyleColor(2);
                };
                drawTimeBtn("Day", "day");
                ImGui::SameLine();
                drawTimeBtn("Dusk", "dusk");
                ImGui::SameLine();
                drawTimeBtn("Night", "night");
                ImGui::PopID();
            }
            ImGui::Separator();
        }

        // 3. Multi-GPU Subsystem Telemetry
        if (ImGui::CollapsingHeader("Multi-GPU Subsystem Telemetry", (stats.is_mgpu_active || !stats.secondary_gpu_name.empty()) ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None)) {
            ImGui::Text("Active Topology: %s", stats.topology_name.c_str());
            ImGui::Text("Multi-GPU Mode:  %s", stats.mgpu_mode_str.c_str());

            // Quick 1-Click Mode Switcher right inside the Telemetry HUD
            ImGui::PushID("HudMgpuQuickSwitch");
            auto drawHudMgpuBtn = [&](MultiGpuMode mode, const char* label, const char* tip) {
                bool isActive = (config.mgpu_mode == mode);
                if (isActive) {
                    ImVec4 activeCol = (mode == MultiGpuMode::Off)
                        ? ImVec4(0.22f, 0.44f, 0.68f, 1.0f)
                        : ImVec4(0.14f, 0.62f, 0.42f, 1.0f);
                    ImGui::PushStyleColor(ImGuiCol_Button, activeCol);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(activeCol.x + 0.08f, activeCol.y + 0.08f, activeCol.z + 0.08f, 1.0f));
                }
                if (ImGui::SmallButton(label)) {
                    if (mode != config.mgpu_mode) {
                        if (actions) {
                            actions->mgpuModeChanged = true;
                            actions->newMgpuMode = mode;
                            actions->resetAccumulation = true;
                        }
                        config.mgpu_mode = mode;
                        settingsChanged = true;
                    }
                }
                if (isActive) ImGui::PopStyleColor(2);
                if (ImGui::IsItemHovered() && tip) ImGui::SetTooltip("%s", tip);
            };
            ImGui::TextDisabled("Mode:");
            ImGui::SameLine();
            drawHudMgpuBtn(MultiGpuMode::Off, "Single GPU", "Run on GPU 0 only (GPU 1 in low-power standby)");
            ImGui::SameLine();
            drawHudMgpuBtn(MultiGpuMode::CheckerboardTile, "Dual: Tile", "Dual-GPU spatial checkerboard tiling (optimal at 1 SPP)");
            ImGui::SameLine();
            drawHudMgpuBtn(MultiGpuMode::SampleParallel, "Dual: Sample", "Dual-GPU sample parallelism (splits SPP across GPUs)");
            ImGui::SameLine();
            drawHudMgpuBtn(MultiGpuMode::Auto, "Auto", "Automatically select Checkerboard (1 SPP) or Sample Parallel (>1 SPP)");
            ImGui::PopID();

            // Hardware PCIe Link & Live Telemetry
            ImGui::Separator();
            ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "GPU 0 (Primary):");
            ImGui::Text("  PCIe:    %s", stats.primary_pci_link.c_str());
            if (stats.primary_pci_degraded) {
                ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.2f, 1.0f), "  [WARNING: GPU 0 PCIe Link Degraded]");
            }
            if (stats.primary_gpu_clock_mhz > 0 || stats.primary_gpu_temp_c > 0) {
                ImGui::Text("  Sensors: %u MHz | %u C", stats.primary_gpu_clock_mhz, stats.primary_gpu_temp_c);
            }

            if (stats.is_mgpu_active || !stats.secondary_gpu_name.empty()) {
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "GPU 1 (Secondary):");
                if (!stats.secondary_pci_link.empty()) {
                    ImGui::Text("  PCIe:    %s", stats.secondary_pci_link.c_str());
                    if (stats.secondary_pci_degraded) {
                        ImGui::TextColored(ImVec4(1.0f, 0.4f, 0.2f, 1.0f), "  [WARNING: GPU 1 PCIe Link Degraded]");
                    }
                }
                if (stats.secondary_gpu_clock_mhz > 0 || stats.secondary_gpu_temp_c > 0) {
                    ImGui::Text("  Sensors: %u MHz | %u C", stats.secondary_gpu_clock_mhz, stats.secondary_gpu_temp_c);
                }
                if (!stats.mgpu_transfer_mode_str.empty() && stats.mgpu_transfer_mode_str != "N/A") {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.7f, 1.0f), "  Link:    %s", stats.mgpu_transfer_mode_str.c_str());
                }
            }
            ImGui::Separator();

            if (config.visualize_mgpu_split && config.mgpu_mode != MultiGpuMode::Off) {
                ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.5f, 1.0f), "Load Split Visualizer: ACTIVE");
            }

            if (stats.secondary_gpu_time_ms > 0.001) {
                ImGui::Text("  GPU 0 Ray Tracing:     %.3f ms", stats.primary_gpu_time_ms);
                ImGui::Text("  GPU 1 Ray Tracing:     %.3f ms", stats.secondary_gpu_time_ms);

                if (stats.mgpu_bottleneck_gpu == -1) {
                    ImGui::TextColored(ImVec4(0.2f, 1.0f, 0.4f, 1.0f), "  Workload Balance:      Balanced (Skew: %.3f ms)", stats.mgpu_skew_ms);
                } else {
                    ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "  Workload Balance:      Skew %.3f ms (%.1f%%) [GPU %d Bottleneck]",
                                       stats.mgpu_skew_ms, stats.mgpu_imbalance_pct, stats.mgpu_bottleneck_gpu);
                }

                ImGui::Separator();
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "PCIe Interconnect Transfers:");
                double secToPrimMb = static_cast<double>(stats.mgpu_sec_to_prim_bytes) / (1024.0 * 1024.0);
                if (stats.pcie_transfer_time_ms > 0.0001) {
                    ImGui::Text("  GPU 1 -> GPU 0 (Image): %.2f MB @ %.1f GB/s (%.3f ms)",
                                secToPrimMb, stats.mgpu_sec_to_prim_gbps, stats.pcie_transfer_time_ms);
                } else if (secToPrimMb > 0.0) {
                    ImGui::Text("  GPU 1 -> GPU 0 (Image): %.2f MB (P2P Direct BAR)", secToPrimMb);
                }
                ImGui::Text("  GPU 0 -> GPU 1 (UBO):   %zu B @ %.1f GB/s (<0.001 ms)",
                            stats.mgpu_prim_to_sec_bytes, stats.mgpu_prim_to_sec_gbps);

                ImGui::Separator();
                if (stats.mgpu_async_merge_active) {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.7f, 1.0f), "  Async Compute Merge:   %.3f ms [Family 1, Non-blocking]", stats.mgpu_async_merge_time_ms);
                    ImGui::Text("  Tonemap & Present:     %.3f ms [Family 0]", stats.tonemap_time_ms);
                } else {
                    ImGui::Text("  Tonemap & Merge Pass:  %.3f ms [Inline Graphics]", stats.tonemap_time_ms);
                }

            } else {
                ImGui::Text("  GPU 0 Ray Tracing:     %.3f ms", stats.primary_gpu_time_ms > 0.0 ? stats.primary_gpu_time_ms : currentFrameTime);
                if (stats.denoiser_profiler_stats.valid || stats.upways_time_ms > 0.0005) {
                    const auto& dp = stats.denoiser_profiler_stats;
                    const double totMs = dp.total_pass_ms > 0.0001 ? dp.total_pass_ms : stats.upways_time_ms;
                    if (dp.mode == "upways") {
                        if (stats.upways_model_str == "deck-v1") {
                            ImGui::Text("  Upways Deck Lite v1: %.3f ms", totMs);
                        } else {
                            ImGui::Text("  Upways v6.4 GenSS-RT:  %.3f ms", totMs);
                        }
                        ImGui::TextDisabled("    - Prep (L0 EMA):     %.3f ms", dp.temporal_ms);
                        ImGui::TextDisabled(
                            (stats.upways_model_str == "deck-v1") ? "    - DP4a+DW Backbone:  %.3f ms" : "    - S1/S2Enc/S3Flow:   %.3f ms",
                            dp.neural_guide_ms);
                        ImGui::TextDisabled(
                            (stats.upways_model_str == "deck-v1") ? "    - L0 Resolve MLP:    %.3f ms" : "    - Dec+L0 Resolve:    %.3f ms",
                            dp.upscale_resolve_ms);
                        ImGui::TextDisabled("    - Stage 4 HR SR:     %.3f ms", dp.history_copy_ms);
                    } else if (dp.mode == "reblur") {
                        ImGui::Text("  ReBLUR v2 (3-Pass):    %.3f ms", totMs);
                        ImGui::TextDisabled("    - Temporal + VMV:    %.3f ms", dp.temporal_ms);
                        ImGui::TextDisabled("    - History Fix:       %.3f ms", dp.atrous_step2_ms);
                        ImGui::TextDisabled("    - A-Trous + Resolve: %.3f ms", dp.atrous_step6_ms);
                    } else {
                        ImGui::Text("  Denoiser / Upscaler:   %.3f ms", totMs);
                    }
                }
                ImGui::Text("  ACES Filmic Tonemap:   %.3f ms", stats.tonemap_time_ms);
                if (!stats.secondary_gpu_name.empty()) {
                    ImGui::TextDisabled("  GPU 1 (Secondary):     Standby / Offline (0.000 ms)");
                }
            }

            if (stats.total_vram_mb > 0.0) {
                ImGui::Text("  VRAM Allocated: %.0f MB / %.0f MB", stats.vram_used_mb, stats.total_vram_mb);
            }
        }

        // 4. Hardware Pipeline & Architecture Telemetry
        if (ImGui::CollapsingHeader("Hardware Architecture & Execution Mode", ImGuiTreeNodeFlags_None)) {
            ImGui::Text("Subgroup Execution: Native Wave32 SIMD (%s)", stats.short_arch.c_str());
            ImGui::TextColored(ImVec4(0.25f, 0.95f, 0.45f, 1.0f), "RT Pipeline: Hardware BVH Accelerated");
            ImGui::TextColored(ImVec4(0.65f, 0.82f, 1.0f, 1.0f), "  Active Pipeline Extensions:");
            ImGui::BulletText("VK_KHR_ray_query (In-Shader Ray Queries)");
            ImGui::BulletText("VK_KHR_acceleration_structure (BLAS + TLAS)");
            ImGui::BulletText("VK_KHR_buffer_device_address (64-bit BDA)");
            ImGui::BulletText("VK_KHR_deferred_host_operations (Host Build)");
            ImGui::Text("Pipeline:           Wavefront Path Tracing (Ray Queues & DGC)");
            {
                const char* wfSortStr = "Auto (Adaptive)";
                if (config.wavefront_sort_mode == WavefrontSortMode::None) wfSortStr = "None (Monolithic)";
                else if (config.wavefront_sort_mode == WavefrontSortMode::Archetype) wfSortStr = "Archetype (BSDF Buckets)";
                else if (config.wavefront_sort_mode == WavefrontSortMode::Dual) wfSortStr = "Dual (Spatial-Morton + Material)";

                const char* secSortStr = "None (Linear Queue)";
                if (config.secondary_sort_mode == SecondarySortMode::DirectionalDGC) secSortStr = "Directional DGC (Producer-Side Binning)";

                ImGui::Text("Material Sort:      %s", wfSortStr);
                ImGui::Text("Secondary Sort:     %s", secSortStr);
                ImGui::Text("Secondary Shading:  %s", config.streamline_secondary_shading ? "Streamlined (1-Sample NEE + Lambertian)" : "Full Primary Math (4-Cand RIS + GGX)");
                ImGui::Text("Distance Clamping:  %s", config.distance_clamping ? "Scene-Scale Invariant (D_scene * 1.25)" : "Disabled (10,000m)");
            }
            ImGui::Text("Ray Scheduling:     %s (Wave%u)", stats.ray_accelerator_name.c_str(), stats.subgroup_size > 0 ? stats.subgroup_size : 32u);
            ImGui::Text("ML Support:         CoopMatrix %s (FP8: %s, INT8: %s, WMMA: %s) | DP4a Deck: %s | FSR4 ML: %s",
                        stats.has_cooperative_matrix ? "YES" : "NO",
                        stats.has_fp8_coop_matrix ? "YES" : "NO",
                        stats.has_int8_coop_matrix ? "YES" : "NO",
                        stats.supports_upways_wmma ? "YES" : "NO",
                        stats.supports_upways_deck ? "YES" : "NO",
                        stats.supports_fsr4 ? "SUPPORTED" : "UNSUPPORTED");
            ImGui::Text("Command Execution:  %s", stats.has_dgc ? "GPU-Driven Indirect (VK_EXT_dgc)" : "Host Recorded Dispatch");
            ImGui::Text("Ray Throughput:     %.2f GigaRays/sec", stats.rays_per_second * 1e-9);
            ImGui::Text("Validation Errors:  %u", stats.validation_errors);
        }

        // 5. Scene Complexity Telemetry
        if (ImGui::CollapsingHeader("Scene Complexity", ImGuiTreeNodeFlags_None)) {
            if (stats.num_instanced_triangles > stats.num_triangles) {
                ImGui::Text("Geometry:     %u Base Tris (%s Instanced across %u Instances)",
                            stats.num_triangles, formatInstCount(stats.num_instanced_triangles).c_str(),
                            stats.num_instances);
            } else {
                ImGui::Text("Geometry:     %u Triangles", stats.num_triangles);
            }
            ImGui::Text("Shading:      %u Materials, %u Area Lights", stats.num_materials, stats.num_lights);
            ImGui::Text("Textures:     %u Texture Maps + HDRI Sky", stats.num_textures);
            if (stats.has_scene_metadata) {
                if (stats.scene_default_width > 0 && stats.scene_default_height > 0) {
                    ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Authoring:    %s (%u SPP, %u Bounces, %ux%u)",
                                       stats.scene_source_format.empty() ? "Asset" : stats.scene_source_format.c_str(),
                                       stats.scene_default_spp, stats.scene_default_max_bounces,
                                       stats.scene_default_width, stats.scene_default_height);
                } else {
                    ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Authoring:    %s (%u SPP, %u Bounces)",
                                       stats.scene_source_format.empty() ? "Asset" : stats.scene_source_format.c_str(),
                                       stats.scene_default_spp, stats.scene_default_max_bounces);
                }
            }
            if (stats.has_fallback_sun) {
                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.2f, 1.0f), "Lighting:     Fallback Synthetic Sun (0 lights in asset)");
            }
            const char* verStr = (stats.upways_version_str.empty() || stats.upways_version_str == "none")
                ? "6.4"
                : stats.upways_version_str.c_str();
            const char* backendTag = (stats.upways_model_str == "deck-v1") ? "DP4a" : "WMMA";
            if (config.denoiser_mode == DenoiserMode::Upways) {
                ImGui::Text("Denoising:    Upways %s %s (%s)", verStr, backendTag, stats.upways_precision_str.c_str());
            } else if (config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
                ImGui::Text("Denoising:    AMD FSR Ray Regeneration (4-Signal)");
            } else if (config.denoiser_mode == DenoiserMode::Reblur) {
                ImGui::Text("Denoising:    Analytical ReBLUR v2 (3-Dispatch, All GPUs)");
            } else {
                ImGui::Text("Denoising:    Off (Pure Monte Carlo)");
            }
            if (config.upscaler_mode == UpscalerMode::FSR) {
                ImGui::Text("Upscaling:    AMD %s Temporal Upscaler (%.2fx)", stats.upscaler_mode_str.c_str(), config.render_scale);
            } else if (config.upscaler_mode == UpscalerMode::Upways) {
                ImGui::Text("Upscaling:    Upways %s %s SR (%s, %.2fx)", verStr, backendTag, stats.upways_precision_str.c_str(), config.render_scale);
            }
            if (config.progressive_accumulation) {
                uint32_t activeSpp = (stats.dynamic_spp > 0) ? stats.dynamic_spp : config.spp;
                if (stats.is_animating) {
                    ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f),
                        "Mode: Real-Time Interactive (Objects Animating | %u SPP)", activeSpp);
                } else if (stats.accumulation_complete && config.max_accum_frames > 0) {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f),
                        "Mode: Progressive Reference (Converged: %u Frames)", stats.total_samples);
                } else if (config.max_accum_frames > 0) {
                    ImGui::Text("Mode: Progressive Reference (Frame %u / %u | %u Samples)",
                        stats.total_samples, config.max_accum_frames, stats.total_samples * activeSpp);
                } else {
                    ImGui::Text("Mode: Progressive Reference (Frame %u | Unlimited)",
                        stats.total_samples);
                }
            } else {
                ImGui::Text("Accumulation: Disabled (Real-Time 1 SPP)");
            }
        }

        // 6. Offline Telemetry Export
        if (ImGui::CollapsingHeader("Offline Telemetry Comparison", ImGuiTreeNodeFlags_None)) {
            ImGui::TextDisabled("Save hardware, driver, support & performance data:");
            if (ImGui::Button("Export Telemetry Data (.json)", ImVec2(hudW - 40.0f * s, 28.0f * s))) {
                std::string path = ImageDumper::generateDefaultTelemetryPath();
                if (actions) {
                    actions->exportTelemetry = true;
                    actions->exportTelemetryPath = path;
                }
                m_lastExportNotification = "Saved: " + path;
                m_exportNotificationTimer = 4.0f;
            }
            if (m_exportNotificationTimer > 0.0f) {
                ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f), "%s", m_lastExportNotification.c_str());
            }
        }

        // 7. Session Configuration Tallies
        if (!stats.configurations_breakdown.empty() && ImGui::CollapsingHeader("Session Configurations Tested", ImGuiTreeNodeFlags_None)) {
            ImGui::TextDisabled("Tallied performance across %zu unique configuration(s):", stats.configurations_breakdown.size());
            for (size_t i = 0; i < stats.configurations_breakdown.size(); ++i) {
                const auto& c = stats.configurations_breakdown[i];
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "[%zu] %s", i + 1, c.label.c_str());
                ImGui::BulletText("Frames: %u | Avg: %.2f ms (%.1f FPS)", c.frame_count, c.avg_frame_time_ms, c.avg_fps);
                if (c.secondary_gpu_time_ms > 0.001) {
                    ImGui::BulletText("GPU 0: %.2f ms | GPU 1: %.2f ms | Merge: %.2f ms", c.primary_gpu_time_ms, c.secondary_gpu_time_ms, c.tonemap_time_ms);
                } else if (!stats.secondary_gpu_name.empty()) {
                    ImGui::BulletText("GPU 0: %.2f ms | Tonemap: %.2f ms | GPU 1: Standby", c.primary_gpu_time_ms, c.tonemap_time_ms);
                } else {
                    ImGui::BulletText("GPU 0: %.2f ms | Tonemap: %.2f ms (Single GPU)", c.primary_gpu_time_ms, c.tonemap_time_ms);
                }
                if (c.pipeline_stages.is_wavefront && !c.pipeline_stages.bounces.empty()) {
                    ImGui::Indent(15.0f * s);
                    if (c.pipeline_stages.primary_rays > 0) {
                        ImGui::TextDisabled("Stages: Classify: %.2f ms | %s rays left (100.0%%)",
                                            c.pipeline_stages.classify_ms,
                                            formatRayCount(c.pipeline_stages.primary_rays).c_str());
                    } else {
                        ImGui::TextDisabled("Stages: Classify: %.2f ms", c.pipeline_stages.classify_ms);
                    }
                    for (const auto& b : c.pipeline_stages.bounces) {
                        double pct = (c.pipeline_stages.primary_rays > 0)
                            ? (100.0 * static_cast<double>(b.rays_left) / c.pipeline_stages.primary_rays)
                            : 0.0;
                        std::string shadowStr = (b.shadow_ms > 0.0005f) ? std::format("Shadow: {:.2f} ms", b.shadow_ms) : "Shadow: Inline";
                        std::string intersectStr = (b.intersect_ms > 0.0001f) ? std::format("Intersect: {:.2f} ms", b.intersect_ms) : "Intersect: None";
                        ImGui::TextDisabled("  Bounce %u: Shade: %.2f ms | %s | %s | %s rays left (%.1f%%)",
                                            b.bounce, b.shade_ms, shadowStr.c_str(), intersectStr.c_str(),
                                            formatRayCount(b.rays_left).c_str(), pct);
                    }
                    ImGui::Unindent(15.0f * s);
                }
                ImGui::BulletText("Throughput: %.2f GigaRays/s | %s", c.gigarays_per_second, c.target_achieved ? "ACHIEVED" : "EXCEEDED");
            }
        }
        renderMoreDataBelowIndicator("TelemetryHUD", s);
    }
    ImGui::End();

    // =========================================================================
    // WINDOW 2: Pathways Interactive Control Panel
    // =========================================================================
    ImGui::SetNextWindowPos(ImVec2(ctrlX, ctrlY), layoutCond);
    ImGui::SetNextWindowSize(ImVec2(ctrlW, ctrlH), layoutCond);
    ImGui::SetNextWindowBgAlpha(0.76f);

    ImGuiWindowFlags ctrlFlags = ImGuiWindowFlags_None;
    if (ImGui::Begin("Pathways Control Panel", nullptr, ctrlFlags)) {
        ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.5f, 1.0f), "Real-Time Pipeline Configuration");

        ImGui::Separator();

        // Mode Toggle Banner & Quick Action Bar (2x2 grid)
        float halfBtnW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (cameraMode) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.75f, 0.22f, 0.22f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.9f, 0.3f, 0.3f, 1.0f));
            if (ImGui::Button("SCENE NAV [TAB]", ImVec2(halfBtnW, 32.0f * s))) {
                cameraMode = false;
            }
            ImGui::PopStyleColor(2);
        } else {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.55f, 0.28f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.68f, 0.35f, 1.0f));
            if (ImGui::Button("SCENE NAV [TAB]", ImVec2(halfBtnW, 32.0f * s))) {
                cameraMode = true;
            }
            ImGui::PopStyleColor(2);
        }
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.32f, 0.40f, 0.54f, 1.0f));
        if (ImGui::Button("HIDE UI [Start / H / F1]", ImVec2(halfBtnW, 32.0f * s))) {
            if (actions) actions->toggleGui = true;
        }
        ImGui::PopStyleColor(2);

        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.30f, 0.50f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.42f, 0.68f, 1.0f));
        if (ImGui::Button("RESET ACCUM", ImVec2(halfBtnW, 32.0f * s))) {
            settingsChanged = true;
            if (actions) actions->resetAccumulation = true;
        }
        ImGui::PopStyleColor(2);
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.62f, 0.16f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.80f, 0.24f, 0.26f, 1.0f));
        if (ImGui::Button("QUIT [View / ESC]", ImVec2(halfBtnW, 32.0f * s))) {
            if (actions) actions->quitRequested = true;
        }
        ImGui::PopStyleColor(2);
        ImGui::Checkbox("Keep FPS / Model / Graph HUD when UI Hidden", &config.mini_hud);

        // 1. UNIFIED SCENE SELECTOR (TOP-LEVEL ZERO-SCROLL ACCESS)
        if (!availableScenes.empty()) {
            char hdrBuf[64];
            std::snprintf(hdrBuf, sizeof(hdrBuf), "SCENES (%zu)###SceneSelection", availableScenes.size());
            ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.12f, 0.28f, 0.48f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.18f, 0.38f, 0.62f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.24f, 0.48f, 0.75f, 1.0f));
            bool sceneHeaderOpen = ImGui::CollapsingHeader(hdrBuf, ImGuiTreeNodeFlags_DefaultOpen);
            ImGui::PopStyleColor(3);

            if (sceneHeaderOpen) {
                // Closed combo preview text with geometry stats
                std::string previewText;
                if (currentSceneIndex >= 0 && currentSceneIndex < static_cast<int>(availableScenes.size())) {
                    const auto& cur = availableScenes[currentSceneIndex];
                    previewText = cur.label + "  [" + cur.formatTriangles();
                    if (cur.materialCount > 0) {
                        previewText += ", " + std::to_string(cur.materialCount) + (cur.materialCount == 1 ? " mat" : " mats");
                    }
                    previewText += "]";
                } else {
                    previewText = "Cornell Box  [2.0K tris, 7 mats]";
                }

                // If a scene load is currently in-flight, disable selection controls to prevent duplicate requests
                ImGui::BeginDisabled(stats.is_scene_loading);

                // Styled prominent dropdown combo
                ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(10.0f * s, 8.0f * s));
                ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.10f, 0.16f, 0.26f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, ImVec4(0.16f, 0.25f, 0.38f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.35f, 0.70f, 1.0f, 0.9f));
                ImGui::SetNextItemWidth(-1);

                if (ImGui::BeginCombo("##SceneSelector", previewText.c_str(), ImGuiComboFlags_HeightLarge)) {
                    if (ImGui::BeginTable("##SceneSelectTable", 3, ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("Scene", ImGuiTableColumnFlags_WidthStretch, 0.56f);
                        ImGui::TableSetupColumn("Geometry", ImGuiTableColumnFlags_WidthFixed, 95.0f * s);
                        ImGui::TableSetupColumn("Materials", ImGuiTableColumnFlags_WidthFixed, 70.0f * s);
                        ImGui::TableHeadersRow();

                        for (int i = 0; i < static_cast<int>(availableScenes.size()); ++i) {
                            const auto& sc = availableScenes[i];

                            ImGui::TableNextRow();
                            ImGui::TableNextColumn();
                            ImGui::PushID(i);
                            bool isSelected = (currentSceneIndex == i);
                            if (ImGui::Selectable(sc.label.c_str(), isSelected, ImGuiSelectableFlags_SpanAllColumns)) {
                                if (i != currentSceneIndex && actions) {
                                    actions->sceneChanged = true;
                                    actions->newScenePath = sc.filepath;
                                    actions->newSceneIndex = i;
                                    settingsChanged = true;
                                }
                            }
                            if (isSelected) {
                                ImGui::SetItemDefaultFocus();
                            }

                            ImGui::TableNextColumn();
                            ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "%s", sc.formatTriangles().c_str());

                            ImGui::TableNextColumn();
                            ImGui::TextColored(ImVec4(0.85f, 0.85f, 0.85f, 1.0f), "%u mats", sc.materialCount);
                            ImGui::PopID();
                        }
                        ImGui::EndTable();
                    }
                    ImGui::EndCombo();
                }
                ImGui::PopStyleColor(3);
                ImGui::PopStyleVar();

                // Quick Navigation Stepper Buttons
                float navBtnW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x * 2.0f) / 3.0f;
                if (ImGui::Button("< Prev (L1)", ImVec2(navBtnW, 26.0f * s))) {
                    int newIdx = (currentSceneIndex - 1 + static_cast<int>(availableScenes.size())) % static_cast<int>(availableScenes.size());
                    if (actions) {
                        actions->sceneChanged = true;
                        actions->newScenePath = availableScenes[newIdx].filepath;
                        actions->newSceneIndex = newIdx;
                        settingsChanged = true;
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Next (R1) >", ImVec2(navBtnW, 26.0f * s))) {
                    int newIdx = (currentSceneIndex + 1) % static_cast<int>(availableScenes.size());
                    if (actions) {
                        actions->sceneChanged = true;
                        actions->newScenePath = availableScenes[newIdx].filepath;
                        actions->newSceneIndex = newIdx;
                        settingsChanged = true;
                    }
                }
                ImGui::SameLine();
                if (ImGui::Button("Cornell Box", ImVec2(navBtnW, 26.0f * s))) {
                    if (actions) {
                        actions->sceneChanged = true;
                        actions->newScenePath = "";
                        actions->newSceneIndex = 0;
                        settingsChanged = true;
                    }
                }

                ImGui::EndDisabled();

                // Scene Authoring Reference Info & Quick Sync (Contextual to selected scene)
                if (stats.has_scene_metadata && (stats.scene_default_spp > 0 || stats.scene_default_max_bounces > 0)) {
                    ImGui::Spacing();
                    std::string metaStr = std::format("Author Reference ({}): {} SPP, {} Bounces",
                        stats.scene_source_format.empty() ? "Asset" : stats.scene_source_format.c_str(),
                        stats.scene_default_spp, stats.scene_default_max_bounces);
                    if (stats.scene_default_width > 0 && stats.scene_default_height > 0) {
                        metaStr += std::format(" ({}x{})", stats.scene_default_width, stats.scene_default_height);
                    }
                    ImGui::TextColored(ImVec4(0.45f, 0.82f, 1.0f, 1.0f), "%s", metaStr.c_str());

                    uint32_t targetSpp = std::clamp(stats.scene_default_spp, 1u, 64u);
                    uint32_t targetBnc = std::clamp(stats.scene_default_max_bounces, 1u, 16u);
                    bool canApply = (stats.scene_default_spp > 0 && config.spp != targetSpp) ||
                                    (stats.scene_default_max_bounces > 0 && config.max_bounces != targetBnc);

                    ImGui::BeginDisabled(!canApply);
                    std::string applyLabel = canApply
                        ? std::format("Apply Reference Settings ({} SPP, {} Bounces)", targetSpp, targetBnc)
                        : "Reference Settings Active (Matched)";
                    if (ImGui::Button(applyLabel.c_str(), ImVec2(-1.0f, 26.0f * s))) {
                        if (stats.scene_default_spp > 0) config.spp = targetSpp;
                        if (stats.scene_default_max_bounces > 0) {
                            config.max_bounces = targetBnc;
                            config.custom_bounces = false;
                        }
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    if (canApply && ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Set ray budget and bounce depth to match author's reference scene settings (clamped to real-time limits).");
                    }
                    ImGui::EndDisabled();
                }

                // Scene Notices & Fallbacks (Contextual to active scene asset)
                if (stats.has_fallback_sun || !stats.scene_warnings.empty()) {
                    ImGui::Spacing();
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.82f, 0.30f, 1.0f));
                    if (stats.has_fallback_sun) {
                        ImGui::BulletText("Lighting: Fallback Synthetic Sun active (0 lights in asset)");
                    }
                    for (const auto& warn : stats.scene_warnings) {
                        ImGui::BulletText("%s", warn.c_str());
                    }
                    ImGui::PopStyleColor();
                }

                // Prominent Activity Banner when Scene Loading is in Progress
                if (stats.is_scene_loading) {
                    ImGui::Spacing();
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.14f, 0.10f, 0.04f, 0.70f));
                    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(1.0f, 0.78f, 0.25f, 0.90f));
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 4.0f * s);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(10.0f * s, 6.0f * s));

                    if (ImGui::BeginChild("##SceneLoadingBanner", ImVec2(0, 48.0f * s), true, ImGuiWindowFlags_NoScrollbar)) {
                        int dotCount = static_cast<int>(ImGui::GetTime() * 4.0) % 4;
                        std::string dots(dotCount, '.');
                        ImGui::TextColored(ImVec4(1.0f, 0.85f, 0.25f, 1.0f),
                            "LOADING SCENE%s  [%.1fs]", dots.c_str(), stats.loading_elapsed_sec);
                        ImGui::TextColored(ImVec4(0.40f, 0.85f, 1.0f, 1.0f), "Target: %s", stats.loading_scene_name.c_str());
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(2);
                    ImGui::PopStyleColor(2);
                }

                // Scene Dynamic Animation Controls (placed right with the scene)
                ImGui::Spacing();
                if (ImGui::Checkbox("Animate Scene Objects", &config.animate_objects)) {
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Enable or pause dynamic kinematic object animations (e.g. rotating reflective gold torus in mirror scene). Pausing enables progressive convergence.");
                }
                if (config.animate_objects) {
                    ImGui::SameLine();
                    ImGui::SetNextItemWidth(140.0f * s);
                    if (ImGui::SliderFloat("Speed##AnimSpeed", &config.animation_speed, 0.0f, 5.0f, "%.2fx")) {
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                }
                ImGui::Spacing();
            }
            ImGui::Separator();
        }

        // 2. FIDELITYFX & RECONSTRUCTION QUICK BAR
        ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.14f, 0.34f, 0.24f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.18f, 0.46f, 0.32f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.22f, 0.56f, 0.40f, 1.0f));
        bool ffxQuickOpen = ImGui::CollapsingHeader("UPSCALER, DENOISER & RADIANCE CACHE (QUICK ACCESS)", ImGuiTreeNodeFlags_DefaultOpen);
        ImGui::PopStyleColor(3);

        if (ffxQuickOpen) {
            ImGui::PushID("QuickFfxBar");
            const float availW = ImGui::GetContentRegionAvail().x;
            const float spacingX = ImGui::GetStyle().ItemSpacing.x;
            const bool hwMl = stats.supports_fsr4;

            if (config.upscaler_mode == UpscalerMode::FSR) {
                if (!hwMl && config.fsr_version == FsrVersion::Fsr4) {
                    config.upscaler_mode = UpscalerMode::None;
                    config.render_scale = 1.0f;
                    m_fsr4StubSelected = true;
                } else if (!stats.supports_fsr3 && config.fsr_version == FsrVersion::Fsr3) {
                    config.upscaler_mode = UpscalerMode::None;
                    config.render_scale = 1.0f;
                }
            }
            if (config.upscaler_mode != UpscalerMode::None || hwMl) {
                m_fsr4StubSelected = false;
            }
            if (config.denoiser_mode == DenoiserMode::FfxRayRegeneration && !stats.supports_fsr_rr) {
                config.denoiser_mode = DenoiserMode::None;
            }

            // --- Row 1: Upscaler 1-Click Selector ---
            ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "Upscaler:");
            const float upBtnW = (availW - spacingX * 3.0f) / 4.0f;
            auto drawQuickUpscalerBtn = [&](const char* label, bool isSelected, bool isSupported, bool isStubStyle, const char* tooltip, auto onClick) {
                if (!isSupported) {
                    ImGui::BeginDisabled(true);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.42f, 0.44f, 0.48f, 0.55f));
                } else if (isSelected && isStubStyle) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.72f, 0.46f, 0.10f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.82f, 0.54f, 0.14f, 1.0f));
                } else if (isSelected) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.58f, 0.38f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.68f, 0.46f, 1.0f));
                } else if (isStubStyle) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.19f, 0.12f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.34f, 0.26f, 0.16f, 1.0f));
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                }
                if (ImGui::Button(label, ImVec2(upBtnW, 28.0f * s)) && isSupported) {
                    onClick();
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (!isSupported) {
                    ImGui::PopStyleColor(4);
                    ImGui::EndDisabled();
                } else {
                    ImGui::PopStyleColor(2);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tooltip) {
                    ImGui::SetTooltip("%s", tooltip);
                }
            };

            const bool isFsr4Selected = hwMl
                ? ((config.upscaler_mode == UpscalerMode::FSR) &&
                   (config.fsr_version == FsrVersion::Fsr4 || config.fsr_version == FsrVersion::Auto))
                : m_fsr4StubSelected;
            const bool isFsr3Selected = (config.upscaler_mode == UpscalerMode::FSR) && stats.supports_fsr3 &&
                                        (config.fsr_version == FsrVersion::Fsr3 || (config.fsr_version == FsrVersion::Auto && !hwMl));

            drawQuickUpscalerBtn("Native 1.0x", config.upscaler_mode == UpscalerMode::None && !m_fsr4StubSelected, true, false,
                "Render at full native display resolution (no upscaling).", [&]() {
                    m_fsr4StubSelected = false;
                    config.upscaler_mode = UpscalerMode::None;
                    config.upways_superres = false;
                    config.render_scale = 1.0f;
                });
            ImGui::SameLine();
            drawQuickUpscalerBtn(hwMl ? "FSR 4.1 ML" : "FSR 4 (Stub)", isFsr4Selected, true, !hwMl,
                hwMl ? "AMD FidelityFX Super Resolution 4.1.2 (Native Vulkan ML Cooperative Matrix Super-Resolution)."
                     : "FSR 4 Native Vulkan Stub (Native 1.0x Pass-Through): AMD FidelityFX SDK 2.4.0 ships FSR 4 only as a closed-source Windows DX12/relocated DLL; no native Linux Vulkan FSR 4 provider exists yet.", [&]() {
                    if (hwMl) {
                        m_fsr4StubSelected = false;
                        config.upscaler_mode = UpscalerMode::FSR;
                        config.fsr_version = FsrVersion::Fsr4;
                        config.upways_superres = false;
                        if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                    } else {
                        m_fsr4StubSelected = true;
                        config.upscaler_mode = UpscalerMode::None;
                        config.upways_superres = false;
                        config.render_scale = 1.0f;
                    }
                });
            ImGui::SameLine();
            drawQuickUpscalerBtn("FSR 3.1", isFsr3Selected, stats.supports_fsr3, false,
                stats.supports_fsr3 ? "AMD FidelityFX Super Resolution 3.1.6 (Native C++ Vulkan SDK Super-Resolution)."
                                    : "Unavailable: Requires AMD FidelityFX Upscaler Vulkan provider (amd_fidelityfx_upscaler_vk).", [&]() {
                    m_fsr4StubSelected = false;
                    config.upscaler_mode = UpscalerMode::FSR;
                    config.fsr_version = FsrVersion::Fsr3;
                    config.upways_superres = false;
                    if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                });
            ImGui::SameLine();
            drawQuickUpscalerBtn("Upways SR", config.upscaler_mode == UpscalerMode::Upways, stats.supports_upways, false,
                "Upways Neural SR: v6.4 GenSS-RT WMMA (RDNA 3/4) or Deck Lite INT8 DP4a (all Vulkan 1.3 DP4a GPUs including Steam Deck).", [&]() {
                    m_fsr4StubSelected = false;
                    config.upscaler_mode = UpscalerMode::Upways;
                    config.denoiser_mode = DenoiserMode::Upways;
                    config.upways_superres = true;
                    if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                    if (actions) actions->triggerAbToast = true;
                });

            if (config.upscaler_mode != UpscalerMode::None) {
                const float scaleBtnW = (availW - spacingX * 3.0f) * 0.25f;
                auto drawScaleBtn = [&](float scaleVal, const char* lbl) {
                    bool isCur = (std::abs(config.render_scale - scaleVal) < 0.015f);
                    if (isCur) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.82f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.24f, 0.56f, 0.92f, 1.0f));
                    } else {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                    }
                    if (ImGui::Button(lbl, ImVec2(scaleBtnW, 24.0f * s))) {
                        config.render_scale = scaleVal;
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    ImGui::PopStyleColor(2);
                };
                drawScaleBtn(0.6666667f, "Quality (0.67x)");
                ImGui::SameLine();
                drawScaleBtn(0.5882353f, "Balanced (0.59x)");
                ImGui::SameLine();
                drawScaleBtn(0.5f, "Perf (0.50x)");
                ImGui::SameLine();
                drawScaleBtn(0.3333333f, "UltraPerf (0.33x)");

                uint32_t rW = config.getRenderWidth();
                uint32_t rH = config.getRenderHeight();
                const char* activeUpscalerDesc =
                    (hwMl && isFsr4Selected) ? "AMD FSR 4.1.2 ML" :
                    isFsr3Selected ? "AMD FSR 3.1.6" :
                    (config.upscaler_mode == UpscalerMode::Upways)
                        ? ((stats.upways_model_str == "deck-v1") ? "Upways Deck Lite [INT8 DP4a] SR" : "Upways v6.4 WMMA Neural SR")
                        : "Disabled";
                ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                   "Active: %s  |  %ux%u -> %ux%u (%.0f%% Scale)",
                                   activeUpscalerDesc, rW, rH, config.width, config.height, config.render_scale * 100.0f);
            } else if (m_fsr4StubSelected && !hwMl) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.96f, 0.74f, 0.26f, 1.0f));
                ImGui::TextWrapped(
                    "Stub Active (Native 1.0x Pass-Through, %ux%u): AMD FidelityFX SDK 2.4.0 has no native Linux Vulkan FSR 4 provider yet.",
                    config.width, config.height
                );
                ImGui::PopStyleColor();
            }

            ImGui::Spacing();
            // --- Row 2: Denoiser 1-Click Selector ---
            ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "Denoiser:");
            const float denBtnW = (availW - spacingX * 3.0f) / 4.0f;
            auto drawQuickDenoiserBtn = [&](DenoiserMode mode, const char* label, bool isSupported, const char* tooltip) {
                bool isCur = isSupported && (config.denoiser_mode == mode);
                if (!isSupported) {
                    ImGui::BeginDisabled(true);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.42f, 0.44f, 0.48f, 0.55f));
                } else if (isCur) {
                    ImVec4 activeBg = (mode == DenoiserMode::None)
                        ? ImVec4(0.20f, 0.42f, 0.68f, 1.0f)
                        : ImVec4(0.14f, 0.58f, 0.38f, 1.0f);
                    ImGui::PushStyleColor(ImGuiCol_Button, activeBg);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(activeBg.x + 0.08f, activeBg.y + 0.08f, activeBg.z + 0.08f, 1.0f));
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                }
                if (ImGui::Button(label, ImVec2(denBtnW, 28.0f * s)) && isSupported) {
                    if (config.denoiser_mode != mode ||
                        (config.upscaler_mode == UpscalerMode::Upways && mode != DenoiserMode::Upways)) {
                        config.denoiser_mode = mode;
                        if (config.upscaler_mode == UpscalerMode::Upways && mode != DenoiserMode::Upways) {
                            config.upways_superres = false;
                            if (config.render_scale < 0.999f && (stats.supports_fsr4 || stats.supports_fsr3)) {
                                config.upscaler_mode = UpscalerMode::FSR;
                            } else {
                                config.upscaler_mode = UpscalerMode::None;
                                config.render_scale = 1.0f;
                            }
                        }
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                }
                if (!isSupported) {
                    ImGui::PopStyleColor(4);
                    ImGui::EndDisabled();
                } else {
                    ImGui::PopStyleColor(2);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tooltip) {
                    ImGui::SetTooltip("%s", tooltip);
                }
            };

            drawQuickDenoiserBtn(DenoiserMode::None, "Off (MC)", true,
                "Unbiased pure Monte Carlo path tracing with progressive temporal accumulation.");
            ImGui::SameLine();
            drawQuickDenoiserBtn(DenoiserMode::Reblur, "ReBLUR", true,
                "Analytical NRD ReBLUR v2 3-dispatch spatiotemporal denoiser (works on all Vulkan 1.4 GPUs; supports Native 1.0x and FSR coupling).");
            ImGui::SameLine();
            drawQuickDenoiserBtn(DenoiserMode::Upways, "Upways", stats.supports_upways,
                "Upways Neural Denoiser / Super-Resolution: supports v6.4 GenSS-RT WMMA (FP8/INT8) and Deck Lite INT8 DP4a.");
            ImGui::SameLine();
            drawQuickDenoiserBtn(DenoiserMode::FfxRayRegeneration, "Ray Regen", stats.supports_fsr_rr,
                stats.supports_fsr_rr ? "AMD FSR Ray Regeneration 1.2.1 (Vulkan SDK Denoiser Provider)."
                                      : "Unavailable on Vulkan: FidelityFX SDK 2.4.0 does not ship amd_fidelityfx_denoiser_vk (stub active).");

            if (stats.supports_upways) {
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "Upways Model (Live A/B | D-Pad L/R or B):");
                const float abBtnW = (availW - spacingX * 3.0f) * 0.25f;
                const bool upwaysOn = (config.denoiser_mode == DenoiserMode::Upways || config.upscaler_mode == UpscalerMode::Upways);
                const bool fp8Supp = stats.has_shader_float8 && stats.has_fp8_coop_matrix;
                const bool int8WmmaSupp = stats.has_int8_coop_matrix;
                const bool deckSupp = stats.supports_upways_deck;
                const bool activeFp8 = upwaysOn && stats.upways_model_str != "deck-v1" && stats.upways_precision_str == "fp8";
                const bool activeInt8 = upwaysOn && stats.upways_model_str != "deck-v1" && stats.upways_precision_str == "int8";
                const bool activeDeck = upwaysOn && stats.upways_model_str == "deck-v1";

                auto activateUpwaysModelBtn = [&](const char* lbl, bool active, bool supported, const char* tip, auto applyFn) {
                    if (!supported) {
                        ImGui::BeginDisabled(true);
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.42f, 0.44f, 0.48f, 0.55f));
                    } else if (active) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.54f, 0.42f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.64f, 0.50f, 1.0f));
                    } else {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                    }
                    if (ImGui::Button(lbl, ImVec2(abBtnW, 26.0f * s)) && supported) {
                        applyFn();
                        settingsChanged = true;
                        if (actions) {
                            actions->resetAccumulation = true;
                            actions->triggerAbToast = true;
                        }
                    }
                    if (!supported) {
                        ImGui::PopStyleColor(4);
                        ImGui::EndDisabled();
                    } else {
                        ImGui::PopStyleColor(2);
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tip) {
                        ImGui::SetTooltip("%s", tip);
                    }
                };

                auto ensureUpwaysActive = [&]() {
                    m_fsr4StubSelected = false;
                    config.denoiser_mode = DenoiserMode::Upways;
                    if (config.upscaler_mode != UpscalerMode::FSR && config.upscaler_mode != UpscalerMode::Upways) {
                        config.upscaler_mode = UpscalerMode::Upways;
                        config.upways_superres = true;
                        if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                    }
                };

                activateUpwaysModelBtn("v6.4 FP8", activeFp8, fp8Supp,
                    "Upways v6.4 GenSS-RT FP8 E4M3fn WMMA (RDNA 4 primary tier).", [&]() {
                        ensureUpwaysActive();
                        config.upways_model = UpwaysModel::V6;
                        config.upways_precision = UpwaysPrecision::Fp8;
                    });
                ImGui::SameLine();
                activateUpwaysModelBtn("v6.4 INT8", activeInt8, int8WmmaSupp,
                    "Upways v6.4 GenSS-RT INT8 QAT WMMA (RDNA 3/3.5/4 cooperative matrix).", [&]() {
                        ensureUpwaysActive();
                        config.upways_model = UpwaysModel::V6;
                        config.upways_precision = UpwaysPrecision::Int8;
                    });
                ImGui::SameLine();
                activateUpwaysModelBtn("Deck Lite", activeDeck, deckSupp,
                    "Upways-Deck Lite INT8 DP4a (GenSS-Deck-v1, 95 KB pure Vulkan 1.3 DP4a for Steam Deck & all GPUs).", [&]() {
                        ensureUpwaysActive();
                        config.upways_model = UpwaysModel::DeckLite;
                    });
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.24f, 0.36f, 0.64f, 1.0f));
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.32f, 0.46f, 0.78f, 1.0f));
                if (ImGui::Button("Flip A/B", ImVec2(abBtnW, 26.0f * s))) {
                    if (actions) actions->flipUpwaysModelAB = true;
                }
                ImGui::PopStyleColor(2);
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Instant blink A/B toggle between the current model and previous model (Key: B).");
                }
            }

            if (config.denoiser_mode != DenoiserMode::None || config.upscaler_mode == UpscalerMode::Upways) {
                uint32_t rW = config.getRenderWidth();
                uint32_t rH = config.getRenderHeight();
                const char* activeVer = (stats.upways_version_str.empty() || stats.upways_version_str == "none")
                    ? "6.4"
                    : stats.upways_version_str.c_str();
                const char* backendKind = (stats.upways_model_str == "deck-v1") ? "DP4a" : "WMMA";
                if (config.upscaler_mode == UpscalerMode::Upways) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                       "Active: Upways %s %s [%s] SR (%ux%u -> %ux%u | %.2f ms)",
                                       activeVer, backendKind, stats.upways_precision_str.c_str(),
                                       rW, rH, config.width, config.height, stats.upways_time_ms);
                } else if (config.denoiser_mode == DenoiserMode::Upways && config.upscaler_mode == UpscalerMode::FSR) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                       "Active: Upways %s %s [%s] Denoiser (%ux%u -> %s | %.2f ms)",
                                       activeVer, backendKind, stats.upways_precision_str.c_str(), rW, rH,
                                       isFsr4Selected ? "FSR 4.1.2 ML" : "FSR 3.1.6", stats.upways_time_ms);
                } else if (config.denoiser_mode == DenoiserMode::Upways) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                       "Active: Upways %s %s [%s] Denoiser (Native %ux%u | %.2f ms)",
                                       activeVer, backendKind, stats.upways_precision_str.c_str(),
                                       rW, rH, stats.upways_time_ms);
                } else if (config.denoiser_mode == DenoiserMode::Reblur && config.upscaler_mode == UpscalerMode::FSR) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                       "Active Denoiser: Analytical ReBLUR v2 (%ux%u, Jitter-Preserving -> %s)",
                                       rW, rH, isFsr4Selected ? "FSR 4.1.2 ML" : "FSR 3.1.6");
                } else if (config.denoiser_mode == DenoiserMode::Reblur) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f),
                                       "Active Denoiser: Analytical ReBLUR v2 (Native %ux%u)",
                                       rW, rH);
                }
            }

            ImGui::Spacing();
            // --- Row 3: GI & Caching 1-Click Toggle Buttons ---
            ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "GI & Caching:");
            const float giBtnW = (availW - spacingX * 2.0f) / 3.0f;
            auto drawQuickToggleBtn = [&](const char* labelOn, const char* labelOff, bool& flag, bool isSupported, const char* tooltip) {
                if (!isSupported) {
                    ImGui::BeginDisabled(true);
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.42f, 0.44f, 0.48f, 0.55f));
                } else if (flag) {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.58f, 0.38f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.20f, 0.68f, 0.46f, 1.0f));
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                }
                if (ImGui::Button((flag && isSupported) ? labelOn : labelOff, ImVec2(giBtnW, 28.0f * s)) && isSupported) {
                    flag = !flag;
                    if (&flag == &config.enable_caustics) {
                        config.caustics_explicit = true;
                    }
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (!isSupported) {
                    ImGui::PopStyleColor(4);
                    ImGui::EndDisabled();
                } else {
                    ImGui::PopStyleColor(2);
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tooltip) {
                    ImGui::SetTooltip("%s", tooltip);
                }
            };

            drawQuickToggleBtn("Neural Cache: ON", "Neural Cache: OFF", config.enable_nrc, stats.has_cooperative_matrix,
                "In-house Wave32 WMMA Neural Direct-Light Cache (Requires VK_KHR_cooperative_matrix).");
            ImGui::SameLine();
            drawQuickToggleBtn("ReSTIR PT: ON", "ReSTIR PT: OFF", config.enable_restir, true,
                "Path-Space Reservoir Resampling (Spatiotemporal Direct + Indirect GI Reuse).");
            ImGui::SameLine();
            drawQuickToggleBtn("Caustics: ON", "Caustics: OFF", config.enable_caustics, true,
                "Real-time forward photon splatting for refractive caustics.");

            ImGui::PopID();
            ImGui::Separator();
        }

        // 3. PRIMARY RAY BUDGET & PROGRESSIVE ACCUMULATION
        ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.14f, 0.32f, 0.24f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.20f, 0.44f, 0.32f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.26f, 0.54f, 0.40f, 1.0f));
        bool qualityHeaderOpen = ImGui::CollapsingHeader("PRIMARY RAY BUDGET & ACCUMULATION", ImGuiTreeNodeFlags_DefaultOpen);
        ImGui::PopStyleColor(3);

        if (qualityHeaderOpen) {
            // Samples Per Pixel (SPP)
            int spp = static_cast<int>(config.spp);
            int maxSppSlider = static_cast<int>(std::max(64u, config.spp));
            ImGui::Text("Samples/Pixel (SPP)");
            if (ImGui::SliderInt("##SppSlider", &spp, 1, maxSppSlider)) {
                config.spp = static_cast<uint32_t>(spp);
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Primary ray sample count per pixel per frame. Higher values increase visual fidelity and reduce noise.");
            }

            // Quick SPP presets
            ImGui::PushID("QuickSPP");
            ImGui::TextDisabled("Quick SPP:");
            ImGui::SameLine();
            if (ImGui::SmallButton("-##SppDec") && config.spp > 1) {
                config.spp--;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Decrement SPP by 1 (supports any integer / odd numbers)");
            ImGui::SameLine();
            if (ImGui::SmallButton("+##SppInc") && config.spp < static_cast<uint32_t>(maxSppSlider)) {
                config.spp++;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Increment SPP by 1 (supports any integer / odd numbers)");
            ImGui::SameLine();
            auto drawSppPreset = [&](uint32_t val, const char* label) {
                bool isCurrent = (config.spp == val);
                if (isCurrent) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                if (ImGui::SmallButton(label)) {
                    config.spp = val;
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (isCurrent) ImGui::PopStyleColor();
                ImGui::SameLine();
            };
            drawSppPreset(1, "1 (RT)");
            drawSppPreset(2, "2");
            drawSppPreset(4, "4");
            drawSppPreset(8, "8");
            drawSppPreset(16, "16");
            drawSppPreset(32, "32");
            drawSppPreset(64, "64");
            ImGui::PopID();
            ImGui::NewLine();

            ImGui::Spacing();

            // Ray Bounces
            int bounces = static_cast<int>(config.max_bounces);
            int maxBouncesSlider = static_cast<int>(std::max(16u, config.max_bounces));
            ImGui::Text("Max Ray Bounces");
            if (ImGui::SliderInt("##BncSlider", &bounces, 1, maxBouncesSlider)) {
                config.max_bounces = static_cast<uint32_t>(bounces);
                config.custom_bounces = true;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Maximum path tracing indirect bounce depth (1 = Direct only, 4 = Default, 16 = Deep caustics/dielectrics).");
            }

            // Quick Bounce presets
            ImGui::PushID("QuickBNC");
            ImGui::TextDisabled("Quick Bounces:");
            ImGui::SameLine();
            if (ImGui::SmallButton("-##BncDec") && config.max_bounces > 1) {
                config.max_bounces--;
                config.custom_bounces = true;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Decrement bounce depth by 1");
            ImGui::SameLine();
            if (ImGui::SmallButton("+##BncInc") && config.max_bounces < static_cast<uint32_t>(maxBouncesSlider)) {
                config.max_bounces++;
                config.custom_bounces = true;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) ImGui::SetTooltip("Increment bounce depth by 1");
            ImGui::SameLine();
            auto drawBncPreset = [&](uint32_t val, const char* label) {
                bool isCurrent = (config.max_bounces == val);
                if (isCurrent) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                if (ImGui::SmallButton(label)) {
                    config.max_bounces = val;
                    config.custom_bounces = true;
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (isCurrent) ImGui::PopStyleColor();
                ImGui::SameLine();
            };
            drawBncPreset(1, "1 (Direct)");
            drawBncPreset(2, "2");
            drawBncPreset(4, "4 (Default)");
            drawBncPreset(8, "8");
            drawBncPreset(16, "16 (Max)");
            ImGui::PopID();
            ImGui::NewLine();

            ImGui::Spacing();
            if (ImGui::Checkbox("Early Bounce Cutoff", &config.early_bounce_cutoff)) {
                settingsChanged = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Terminate remaining ray bounces when active surviving rays fall below a fractional threshold (e.g. <0.5%% rays remaining). Avoids dispatching underpopulated GPU queues.");
            }
            if (config.early_bounce_cutoff) {
                ImGui::Indent();
                float cutoffPct = config.early_bounce_cutoff_threshold * 100.0f;
                if (ImGui::SliderFloat("Cutoff Threshold", &cutoffPct, 0.05f, 5.0f, "%.2f%%")) {
                    config.early_bounce_cutoff_threshold = cutoffPct / 100.0f;
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Fractional ray threshold (percentage of total initial rays) below which subsequent ray passes are skipped. Default: 0.50%%.");
                }
                ImGui::Unindent();
            }

            if (ImGui::Checkbox("Dielectric Delta Unrolling", &config.enable_delta_unroll)) {
                if (config.enable_delta_unroll && config.delta_unroll == 0) {
                    config.delta_unroll = 4;
                } else if (!config.enable_delta_unroll) {
                    config.delta_unroll = 0;
                }
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Trace up to N consecutive smooth dielectric (glass/mirror) bounces inline in registers without writing back to global Wavefront queues.");
            }
            if (config.enable_delta_unroll) {
                ImGui::Indent();
                int unrollSteps = static_cast<int>(config.delta_unroll > 0 ? config.delta_unroll : 4);
                if (ImGui::SliderInt("Unroll Depth", &unrollSteps, 1, 8, "%d Bounces")) {
                    config.delta_unroll = static_cast<uint32_t>(std::clamp(unrollSteps, 1, 8));
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Maximum consecutive smooth dielectric reflections/refractions unrolled inline per Wavefront bounce.");
                }
                ImGui::Unindent();
            }

            ImGui::Spacing();
            ImGui::SeparatorText("Stationary Frame Accumulation");

            if (ImGui::Checkbox("Progressive Accumulation", &config.progressive_accumulation)) {
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Continuously accumulate static frames for ground-truth convergence. Uncheck to evaluate real-time 1-SPP noise.");
            }

            if (config.progressive_accumulation) {
                ImGui::Indent();
                int cutoff = static_cast<int>(config.max_accum_frames);
                const char* cutoffFmt = (cutoff == 0) ? "Cutoff: Unlimited" : "Cutoff: %d Frames";
                if (ImGui::SliderInt("Accumulation Cutoff", &cutoff, 0, 4096, cutoffFmt)) {
                    config.max_accum_frames = static_cast<uint32_t>(std::max(0, cutoff));
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Maximum frames to accumulate while camera is stationary (0 = Unlimited, default: 2048). Once reached, rendering freezes to conserve GPU power.");
                }

                uint32_t activeSpp = (stats.dynamic_spp > 0) ? stats.dynamic_spp : config.spp;
                if (stats.is_animating) {
                    ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f),
                        "Status: Real-Time Interactive (Objects Animating | %u SPP)", activeSpp);
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("Dynamic animation mode: rendering real-time frames with zero temporal ghosting or reflection lag.\n"
                                          "Pause animation or stop camera to enable unbounded progressive reference convergence.");
                    }
                } else if (stats.accumulation_complete && config.max_accum_frames > 0) {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f),
                        "Status: Progressive Reference (Converged: %u Frames)", stats.total_samples);
                } else if (config.max_accum_frames > 0) {
                    ImGui::TextDisabled("Status: Progressive Reference (Frame %u / %u | %u Samples)",
                        stats.total_samples, config.max_accum_frames, stats.total_samples * activeSpp);
                } else {
                    ImGui::TextDisabled("Status: Progressive Reference (Frame %u | Unlimited)",
                        stats.total_samples);
                }
                ImGui::Unindent();
            }

            // Adaptive Framerate Governor (Auto-Pacing) sub-fold
            ImGui::Spacing();
            if (ImGui::TreeNode("Adaptive Framerate Governor (Auto-Pacing)")) {
                if (ImGui::Checkbox("Enable Quality Governor", &config.adaptive_spp)) {
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Autonomously adjusts sample count (SPP) and bounce depth to maximize quality within target framerate.");
                }

                const char* targetFpsLabels[] = { "Uncapped", "30 FPS (33.3 ms)", "60 FPS (16.7 ms)", "90 FPS (11.1 ms)", "120 FPS (8.3 ms)", "144 FPS (6.9 ms)", "240 FPS (4.2 ms)" };
                const uint32_t targetFpsValues[] = { 0, 30, 60, 90, 120, 144, 240 };
                int currentTargetIdx = 0;
                for (int idx = 0; idx < 7; ++idx) {
                    if (config.target_fps == targetFpsValues[idx]) {
                        currentTargetIdx = idx;
                        break;
                    }
                }
                if (ImGui::Combo("Target Frame Rate", &currentTargetIdx, targetFpsLabels, 7)) {
                    config.target_fps = targetFpsValues[currentTargetIdx];
                    if (config.target_fps > 0) config.adaptive_spp = true;
                    settingsChanged = true;
                }

                if (config.adaptive_spp && config.target_fps > 0) {
                    ImGui::TextColored(ImVec4(0.3f, 1.0f, 0.4f, 1.0f),
                        "[Governor ACTIVE | Dynamic: %u SPP, %u Bounces]",
                        stats.dynamic_spp, stats.dynamic_bounces);
                    ImGui::TextDisabled("Target Budget: %.2f ms | Current RT: %.2f ms",
                        1000.0f / config.target_fps, stats.primary_gpu_time_ms);

                    uint32_t activeSppVal = stats.dynamic_spp > 0 ? stats.dynamic_spp : config.spp;
                    float sppFraction = (config.max_spp > config.min_spp) ?
                        static_cast<float>(activeSppVal - config.min_spp) / static_cast<float>(config.max_spp - config.min_spp) : 1.0f;
                    char sppBuf[64];
                    std::snprintf(sppBuf, sizeof(sppBuf), "Active Dynamic SPP: %u (Range: %u..%u)", activeSppVal, config.min_spp, config.max_spp);
                    ImGui::ProgressBar(std::clamp(sppFraction, 0.0f, 1.0f), ImVec2(-1, 22.0f * s), sppBuf);

                    int minSpp = static_cast<int>(config.min_spp);
                    if (ImGui::SliderInt("Min SPP Floor", &minSpp, 1, static_cast<int>(config.max_spp))) {
                        config.min_spp = static_cast<uint32_t>(minSpp);
                        settingsChanged = true;
                    }
                    int maxSpp = static_cast<int>(config.max_spp);
                    if (ImGui::SliderInt("Max SPP Ceiling", &maxSpp, static_cast<int>(config.min_spp), 32)) {
                        config.max_spp = static_cast<uint32_t>(maxSpp);
                        settingsChanged = true;
                    }

                    uint32_t activeBouncesVal = stats.dynamic_bounces > 0 ? stats.dynamic_bounces : config.max_bounces;
                    float bounceFraction = (config.max_dynamic_bounces > config.min_bounces) ?
                        static_cast<float>(activeBouncesVal - config.min_bounces) / static_cast<float>(config.max_dynamic_bounces - config.min_bounces) : 1.0f;
                    char bncBuf[64];
                    std::snprintf(bncBuf, sizeof(bncBuf), "Active Dynamic Bounces: %u (Range: %u..%u)", activeBouncesVal, config.min_bounces, config.max_dynamic_bounces);
                    ImGui::ProgressBar(std::clamp(bounceFraction, 0.0f, 1.0f), ImVec2(-1, 22.0f * s), bncBuf);

                    int minB = static_cast<int>(config.min_bounces);
                    if (ImGui::SliderInt("Min Bounces Floor", &minB, 1, static_cast<int>(config.max_dynamic_bounces))) {
                        config.min_bounces = static_cast<uint32_t>(minB);
                        settingsChanged = true;
                    }
                    int maxB = static_cast<int>(config.max_dynamic_bounces);
                    if (ImGui::SliderInt("Max Bounces Ceiling", &maxB, static_cast<int>(config.min_bounces), 16)) {
                        config.max_dynamic_bounces = static_cast<uint32_t>(maxB);
                        settingsChanged = true;
                    }
                }
                ImGui::TreePop();
            }
        }
        ImGui::Separator();

        // 4. MULTI-GPU & HARDWARE SCALING (collapsed by default; quick switcher also in Telemetry HUD)
        ImGui::PushStyleColor(ImGuiCol_Header, ImVec4(0.10f, 0.30f, 0.44f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderHovered, ImVec4(0.16f, 0.42f, 0.60f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_HeaderActive, ImVec4(0.22f, 0.52f, 0.72f, 1.0f));
        bool mgpuHeaderOpen = ImGui::CollapsingHeader("MULTI-GPU & HARDWARE SCALING", ImGuiTreeNodeFlags_None);
        ImGui::PopStyleColor(3);

        if (mgpuHeaderOpen) {
            ImGui::PushID("CtrlPanelMgpu");
            float availW = ImGui::GetContentRegionAvail().x;
            float spacingX = ImGui::GetStyle().ItemSpacing.x;
            float modeBtnW = (availW - spacingX * 3.0f) * 0.25f;

            auto drawMgpuModeBtn = [&](MultiGpuMode mode, const char* label, const char* tooltip) {
                bool isCurrent = (config.mgpu_mode == mode);
                if (isCurrent) {
                    ImVec4 activeBg = (mode == MultiGpuMode::Off)
                        ? ImVec4(0.20f, 0.42f, 0.68f, 1.0f)
                        : ImVec4(0.14f, 0.60f, 0.38f, 1.0f);
                    ImGui::PushStyleColor(ImGuiCol_Button, activeBg);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(activeBg.x + 0.08f, activeBg.y + 0.08f, activeBg.z + 0.08f, 1.0f));
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.18f, 0.24f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.22f, 0.28f, 0.38f, 1.0f));
                }
                if (ImGui::Button(label, ImVec2(modeBtnW, 30.0f * s))) {
                    if (mode != config.mgpu_mode) {
                        if (actions) {
                            actions->mgpuModeChanged = true;
                            actions->newMgpuMode = mode;
                            actions->resetAccumulation = true;
                        }
                        config.mgpu_mode = mode;
                        settingsChanged = true;
                    }
                }
                ImGui::PopStyleColor(2);
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tooltip) {
                    ImGui::SetTooltip("%s", tooltip);
                }
            };

            drawMgpuModeBtn(MultiGpuMode::Off, "Single GPU", "Run solely on Primary GPU (GPU 0). Secondary GPU (GPU 1) remains in low-power standby.");
            ImGui::SameLine();
            drawMgpuModeBtn(MultiGpuMode::CheckerboardTile, "Checkerboard", "Dual-GPU spatial checkerboard tiling (even tiles on GPU 0, odd tiles on GPU 1). Optimal for 1 SPP real-time path tracing.");
            ImGui::SameLine();
            drawMgpuModeBtn(MultiGpuMode::SampleParallel, "Sample Split", "Dual-GPU temporal sample parallelism (each GPU traces half the SPP over the full frame). Best when SPP >= 2.");
            ImGui::SameLine();
            drawMgpuModeBtn(MultiGpuMode::Auto, "Auto (Adaptive)", "Automatically chooses Checkerboard Tiling at 1 SPP and Sample Parallelism when SPP >= 2.");

            if (config.mgpu_mode == MultiGpuMode::Off) {
                ImGui::TextDisabled("Active: Single GPU (GPU 0)  |  Click 'Checkerboard' or 'Sample Split' to engage Dual GPU");
            } else {
                ImGui::Spacing();
                if (config.mgpu_mode == MultiGpuMode::CheckerboardTile || config.mgpu_mode == MultiGpuMode::Auto) {
                    ImGui::TextDisabled("Tile Size:");
                    ImGui::SameLine();
                    auto drawTilePreset = [&](uint32_t sz, const char* lbl) {
                        bool isCur = (config.tile_size == sz);
                        if (isCur) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                        if (ImGui::SmallButton(lbl)) {
                            if (sz != config.tile_size) {
                                if (actions) {
                                    actions->tileSizeChanged = true;
                                    actions->newTileSize = sz;
                                    actions->resetAccumulation = true;
                                }
                                config.tile_size = sz;
                                settingsChanged = true;
                            }
                        }
                        if (isCur) ImGui::PopStyleColor();
                        ImGui::SameLine();
                    };
                    drawTilePreset(16, "16x16");
                    drawTilePreset(32, "32x32");
                    drawTilePreset(64, "64x64 (Default)");
                    drawTilePreset(128, "128x128");
                    ImGui::NewLine();
                } else if (config.mgpu_mode == MultiGpuMode::SampleParallel) {
                    uint32_t currentTotalSpp = config.spp;
                    uint32_t primSpp = std::max(1u, (currentTotalSpp + 1) / 2);
                    uint32_t secSpp = std::max(1u, currentTotalSpp / 2);
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.55f, 1.0f), "Sample Split: GPU 0 = %u SPP  |  GPU 1 = %u SPP", primSpp, secSpp);
                }

                if (ImGui::Checkbox("Visualize GPU Load Split (GPU 0 Cyan / GPU 1 Amber)", &config.visualize_mgpu_split)) {
                    // Immediate push constant update
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Overlays on-screen color tints (GPU 0 Cyan, GPU 1 Amber) to visually inspect multi-GPU work distribution.");
                }
            }

            if (ImGui::TreeNode("Advanced Multi-GPU Memory & Transfer Settings")) {
                const char* accumFormats[] = {
                    "RGBA16_SFLOAT (64-bit Half Float HDR) [Default]",
                    "RGBA32_SFLOAT (128-bit Full Float HDR)",
                    "R11G11B10_UFLOAT (32-bit Packed Float HDR) [High-Speed mGPU]"
                };
                int currentFormat = (config.accum_format == AccumFormat::RGBA32_SFLOAT) ? 1 :
                                    (config.accum_format == AccumFormat::R11G11B10_UFLOAT) ? 2 : 0;
                if (ImGui::Combo("Accumulation Format##MgpuFormat", &currentFormat, accumFormats, IM_ARRAYSIZE(accumFormats))) {
                    AccumFormat selectedFormat = (currentFormat == 1) ? AccumFormat::RGBA32_SFLOAT :
                                                 (currentFormat == 2) ? AccumFormat::R11G11B10_UFLOAT : AccumFormat::RGBA16_SFLOAT;
                    if (actions && selectedFormat != config.accum_format) {
                        actions->accumFormatChanged = true;
                        actions->newAccumFormat = selectedFormat;
                    }
                    config.accum_format = selectedFormat;
                    settingsChanged = true;
                }

                if (ImGui::Checkbox("Double-Buffered Shared Memory", &config.double_buffered_shared_mem)) {
                    if (actions) {
                        actions->doubleBufferChanged = true;
                        actions->newDoubleBuffer = config.double_buffered_shared_mem;
                    }
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Pipelined zero-copy DMA buffers to overlap Secondary GPU execution with Primary GPU present.");
                }
                ImGui::TreePop();
            }
            ImGui::PopID();
            ImGui::Separator();
        }

        // 3. Lighting & Shading Components
        if (ImGui::CollapsingHeader("Lighting & Shading Components", ImGuiTreeNodeFlags_DefaultOpen)) {
            if (ImGui::Checkbox("Direct Lighting (Area Lights)", &config.enable_direct_light)) {
                settingsChanged = true;
            }
            if (ImGui::Checkbox("Indirect Diffuse GI", &config.enable_indirect_light)) {
                settingsChanged = true;
            }
            if (ImGui::Checkbox("Dielectric Refraction & Fresnel", &config.enable_refraction)) {
                settingsChanged = true;
            }
            if (ImGui::Checkbox("Soft Area Shadows", &config.enable_shadows)) {
                settingsChanged = true;
            }
            if (ImGui::Checkbox("Real-Time Caustics (Photon Splatting)", &config.enable_caustics)) {
                config.caustics_explicit = true;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Forward ray-traced photon injection and cross-bilateral filtered caustics for dielectric surfaces. Opt-in via --caustics.");
            }

            ImGui::Separator();
            ImGui::TextDisabled("Neural Radiance Caching (Wave32 WMMA):");
            if (ImGui::Checkbox("Enable Neural Radiance Cache", &config.enable_nrc)) {
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Caches indirect GI radiance using an online-trained Wave32 cooperative matrix Multi-Res Hash MLP with Bellman self-training.");
            }
            if (config.enable_nrc) {
                ImGui::Indent();
                if (config.mgpu_mode == MultiGpuMode::CheckerboardTile) {
                    ImGui::TextColored(ImVec4(1.0f, 0.78f, 0.25f, 1.0f),
                                       "Note: NRC is paused while Checkerboard Dual-GPU mode is active for GPU 0/1 parity.");
                }
                static const char* nrcBackendLabels[] = {
                    "Auto (FSR Radiance Cache 0.9.0 + Wave32 WMMA)",
                    "Native Wave32 WMMA Multi-Res Hash MLP",
                    "AMD FSR Radiance Cache (0.9.0)"
                };
                int nrcBackendIdx = static_cast<int>(config.nrc_backend);
                if (nrcBackendIdx < 0 || nrcBackendIdx >= IM_ARRAYSIZE(nrcBackendLabels)) {
                    nrcBackendIdx = 0;
                }
                if (ImGui::BeginCombo("NRC Backend", nrcBackendLabels[nrcBackendIdx])) {
                    for (int n = 0; n < IM_ARRAYSIZE(nrcBackendLabels); ++n) {
                        const bool isSdkRc = (n == static_cast<int>(NrcBackend::FfxRadianceCache));
                        if (isSdkRc && !stats.supports_fsr_rc) ImGui::BeginDisabled(true);
                        const bool isSelected = (nrcBackendIdx == n);
                        if (ImGui::Selectable(nrcBackendLabels[n], isSelected)) {
                            nrcBackendIdx = n;
                            config.nrc_backend = static_cast<NrcBackend>(nrcBackendIdx);
                            settingsChanged = true;
                            if (actions) actions->resetAccumulation = true;
                        }
                        if (isSelected) ImGui::SetItemDefaultFocus();
                        if (isSdkRc && !stats.supports_fsr_rc) {
                            ImGui::EndDisabled();
                            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                                ImGui::SetTooltip("Unavailable on Vulkan: FidelityFX SDK 2.4.0 does not ship amd_fidelityfx_radiancecache_vk (stub active).");
                            }
                        }
                    }
                    ImGui::EndCombo();
                }

                int nrcBounce = static_cast<int>(config.nrc_bounce);
                if (ImGui::SliderInt("NRC Cutoff Bounce", &nrcBounce, 1, 4)) {
                    config.nrc_bounce = static_cast<uint32_t>(nrcBounce);
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Bounce index at which indirect rays query the neural radiance cache.");
                }

                float trainRatioPct = config.nrc_train_ratio * 100.0f;
                if (ImGui::SliderFloat("Training Ray Ratio (%)", &trainRatioPct, 1.0f, 10.0f, "%.1f%%")) {
                    config.nrc_train_ratio = trainRatioPct / 100.0f;
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Percentage of rays that continue tracing to provide real-time training samples.");
                }
                ImGui::Unindent();
            }

            ImGui::Separator();
            ImGui::TextDisabled("Direct Lighting & Importance Sampling:");
            if (ImGui::Checkbox("Hierarchical Light Tree (3D BVH)", &config.enable_light_tree)) {
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("O(log N) hierarchical 3D BVH importance sampling for many-light scenes. Opt-in via --light-tree.");
            }

            ImGui::Separator();
            ImGui::TextDisabled("ReSTIR PT (Path-Space Reservoir Resampling):");
            if (ImGui::Checkbox("Enable ReSTIR PT", &config.enable_restir)) {
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("ReSTIR PT: inline spatiotemporal path-space reservoir resampling combining direct light and secondary bounce path reuse with temporal reprojection and spatial resampling. Opt-in via --restir.");
            }
            if (config.enable_restir) {
                ImGui::Indent();
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.3f, 1.0f, 0.4f, 1.0f));
                ImGui::TextWrapped("Status: Active (ReSTIR PT Path-Space Resampling)");
                ImGui::PopStyleColor();

                int mCap = static_cast<int>(config.restir_m_cap);
                if (ImGui::SliderInt("Temporal M-Cap", &mCap, 1, 100)) {
                    config.restir_m_cap = static_cast<uint32_t>(mCap);
                    settingsChanged = true;
                    if (actions) actions->resetAccumulation = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Maximum temporal history sample count M cap to prevent lag and bias. Spatial taps are additionally capped at 8.");
                }

                static const char* debugViewLabels[] = {
                    "None",
                    "ReSTIR PT: Direct Sample Count M",
                    "ReSTIR PT: Direct Weight w",
                    "ReSTIR PT: Winner Light Index",
                    "ReSTIR PT: Indirect Sample Count M",
                    "ReSTIR PT: Indirect Weight w",
                    "ReSTIR PT: Path Validity Coverage"
                };
                int debugViewIdx = static_cast<int>(config.debug_view);
                if (ImGui::Combo("Debug View", &debugViewIdx, debugViewLabels, IM_ARRAYSIZE(debugViewLabels))) {
                    config.debug_view = static_cast<DebugViewMode>(debugViewIdx);
                    settingsChanged = true;
                }
                if (ImGui::IsItemHovered()) {
                    ImGui::SetTooltip("Overwrite the frame with per-pixel reservoir state (bypasses accumulation & tonemap).\n"
                                      "Direct/Indirect M: reuse depth (dark = taps failing / disocclusion, saturates ~64).\n"
                                      "Weight w: w = wSum/(p_hat*M), log scale centered at w=1 (bright = high-variance pixels).\n"
                                      "Light Index: winner hue per light. Coverage: R=Direct valid, G=Indirect valid, B=X1 context valid.");
                }
                ImGui::Unindent();
            }
        }

        if (ImGui::CollapsingHeader("HDRI Environment & Grounding", config.custom_hdri ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_None)) {
            struct HdriChoice {
                std::string label;
                std::string path;
            };
            static bool hdriScanDone = false;
            static std::vector<HdriChoice> discoveredHdris;
            auto runHdriScan = [&]() {
                discoveredHdris.clear();
                std::error_code ec;
                auto addIfHdri = [&](const std::filesystem::path& p, const char* sourceTag) {
                    if (!std::filesystem::is_regular_file(p, ec)) return;
                    std::string ext = p.extension().string();
                    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (ext == ".exr" || ext == ".hdr") {
                        discoveredHdris.push_back({ std::string("[") + sourceTag + "] " + p.filename().string(), p.string() });
                    }
                };
                const char* home = std::getenv("HOME");
                if (home && *home) {
                    std::filesystem::path dlDir = std::filesystem::path(home) / "Downloads";
                    if (std::filesystem::exists(dlDir, ec)) {
                        for (const auto& entry : std::filesystem::directory_iterator(dlDir, std::filesystem::directory_options::skip_permission_denied, ec)) {
                            addIfHdri(entry.path(), "Downloads");
                        }
                    }
                }
                if (std::filesystem::exists("scenes", ec)) {
                    for (const auto& entry : std::filesystem::recursive_directory_iterator("scenes", std::filesystem::directory_options::skip_permission_denied, ec)) {
                        addIfHdri(entry.path(), "Scenes");
                    }
                }
                std::sort(discoveredHdris.begin(), discoveredHdris.end(), [](const HdriChoice& a, const HdriChoice& b) {
                    return a.label < b.label;
                });
                hdriScanDone = true;
            };
            if (!hdriScanDone) {
                runHdriScan();
            }

            std::string activeHdriLabel = config.hdri_path.empty()
                ? "Procedural Sky"
                : std::filesystem::path(config.hdri_path).filename().string();
            ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "Active HDRI: %s", activeHdriLabel.c_str());
            if (!config.hdri_path.empty() && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", config.hdri_path.c_str());
            }

            const float availW = ImGui::GetContentRegionAvail().x;
            const float spacingX = ImGui::GetStyle().ItemSpacing.x;
            const float actionBtnW = 86.0f * s;
            ImGui::SetNextItemWidth(std::max(120.0f * s, availW - actionBtnW * 2.0f - spacingX * 2.0f));
            if (ImGui::BeginCombo("##HdriSelector", activeHdriLabel.c_str(), ImGuiComboFlags_HeightLarge)) {
                for (const auto& h : discoveredHdris) {
                    bool isSel = (config.hdri_path == h.path);
                    if (ImGui::Selectable(h.label.c_str(), isSel)) {
                        if (actions) {
                            actions->hdriReloadRequested = true;
                            actions->newHdriCustom = true;
                            actions->newHdriPath = h.path;
                            actions->resetAccumulation = true;
                        }
                        settingsChanged = true;
                    }
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s", h.path.c_str());
                    }
                }
                if (discoveredHdris.empty()) {
                    ImGui::TextDisabled("No .exr / .hdr files found in ~/Downloads or scenes/");
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ImGui::Button("Rescan", ImVec2(actionBtnW, 0.0f))) {
                runHdriScan();
            }
            ImGui::SameLine();
            if (ImGui::Button("Default", ImVec2(actionBtnW, 0.0f))) {
                if (actions) {
                    actions->hdriReloadRequested = true;
                    actions->newHdriCustom = false;
                    actions->newHdriPath = "";
                    actions->resetAccumulation = true;
                }
                settingsChanged = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Restore the scene's default HDRI or procedural sky.");
            }

            if (ImGui::Checkbox("Grounded HDRI Dome (Floor + Shadows)", &config.hdri_ground_projection)) {
                config.hdri_ground_explicit = true;
                settingsChanged = true;
                if (actions) {
                    actions->envDomeUpdated = true;
                    actions->resetAccumulation = true;
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Projects the lower hemisphere of the HDRI onto a finite ground disk below the focal object with contact/cast shadows.");
            }

            if (ImGui::Checkbox("Hide Studio Backdrop", &config.hdri_strip_backdrop)) {
                config.hdri_keep_backdrop_explicit = !config.hdri_strip_backdrop;
                settingsChanged = true;
                if (actions) {
                    actions->sceneChanged = true;
                    actions->newScenePath = config.scene_path;
                    actions->resetAccumulation = true;
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Reloads the current scene with authored studio cyclorama/backdrop meshes and softboxes hidden.");
            }

            if (ImGui::SliderFloat("HDRI Rotation", &config.hdri_rotation_deg, 0.0f, 360.0f, "%.1f deg")) {
                settingsChanged = true;
                if (actions) {
                    actions->envDomeUpdated = true;
                    actions->resetAccumulation = true;
                }
            }
            if (ImGui::SliderFloat("HDRI Intensity", &config.hdri_intensity, 0.1f, 5.0f, "%.2fx")) {
                settingsChanged = true;
                if (actions) {
                    actions->envDomeUpdated = true;
                    actions->resetAccumulation = true;
                }
            }
            if (config.hdri_ground_projection) {
                const char* heightFmt = (config.hdri_dome_height <= 0.0f) ? "Auto" : "%.2f m";
                if (ImGui::SliderFloat("Ground Camera Height", &config.hdri_dome_height, 0.0f, 10.0f, heightFmt)) {
                    settingsChanged = true;
                    if (actions) {
                        actions->envDomeUpdated = true;
                        actions->resetAccumulation = true;
                    }
                }
                const char* radiusFmt = (config.hdri_dome_radius <= 0.0f) ? "Auto" : "%.1f m";
                if (ImGui::SliderFloat("Dome Radius", &config.hdri_dome_radius, 0.0f, 150.0f, radiusFmt)) {
                    settingsChanged = true;
                    if (actions) {
                        actions->envDomeUpdated = true;
                        actions->resetAccumulation = true;
                    }
                }
                if (ImGui::SliderFloat("Floor Shadow Strength", &config.hdri_shadow_strength, 0.0f, 1.0f, "%.2f")) {
                    settingsChanged = true;
                    if (actions) {
                        actions->envDomeUpdated = true;
                        actions->resetAccumulation = true;
                    }
                }
            }
        }

        // 4. Post-Processing, Denoising & Super-Resolution
        if (ImGui::CollapsingHeader("Post-Processing, Denoising & Super-Resolution")) {
            static const char* denoiserModeLabels[] = {
                "Off (Pure Monte Carlo)",
                "Upways Neural Reconstructor (Wave32 WMMA)",
                "AMD FSR Ray Regeneration (1.2.1 4-Signal)",
                "Analytical ReBLUR v2 (3-Dispatch Spatiotemporal)"
            };
            int denoiserIdx = static_cast<int>(config.denoiser_mode);
            if (denoiserIdx < 0 || denoiserIdx >= IM_ARRAYSIZE(denoiserModeLabels)) {
                denoiserIdx = 0;
            }

            if (ImGui::BeginCombo("Denoiser Mode", denoiserModeLabels[denoiserIdx])) {
                for (int n = 0; n < IM_ARRAYSIZE(denoiserModeLabels); ++n) {
                    const DenoiserMode candMode = static_cast<DenoiserMode>(n);
                    const bool needsUpways = (candMode == DenoiserMode::Upways);
                    const bool needsFfxRr = (candMode == DenoiserMode::FfxRayRegeneration);
                    const bool itemDisabled = (needsUpways && !stats.supports_upways) || (needsFfxRr && !stats.supports_fsr_rr);
                    if (itemDisabled) ImGui::BeginDisabled(true);
                    const bool isSelected = (denoiserIdx == n);
                    if (ImGui::Selectable(denoiserModeLabels[n], isSelected)) {
                        denoiserIdx = n;
                        config.denoiser_mode = candMode;
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    if (isSelected) ImGui::SetItemDefaultFocus();
                    if (itemDisabled) {
                        ImGui::EndDisabled();
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                            ImGui::SetTooltip("%s", needsFfxRr
                                ? "Unavailable on Vulkan: FidelityFX SDK 2.4.0 does not ship amd_fidelityfx_denoiser_vk (stub active)."
                                : "Unavailable: Requires VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integer dot product (DP4a).");
                        }
                    }
                }
                ImGui::EndCombo();
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Real-time spatiotemporal reconstruction filter:\n"
                                  "- Off: Unbiased pure Monte Carlo with progressive accumulation.\n"
                                  "- Upways: v6.3 GenSS-RT WMMA multi-scale backbone + Sana-Flow (FP8 E4M3fn / INT8 QAT).\n"
                                  "- AMD FSR Ray Regeneration (1.2.1): 4-Signal AMD FidelityFX Denoiser provider.\n"
                                  "- Analytical ReBLUR v2: 3-dispatch compact analytical spatiotemporal denoiser (all Vulkan 1.4 GPUs).");
            }
            if (config.denoiser_mode == DenoiserMode::FfxRayRegeneration) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.3f, 0.95f, 0.55f, 1.0f));
                ImGui::TextWrapped("Active Denoiser: AMD FSR Ray Regeneration 1.2.1 (Vulkan SDK Denoiser Provider)");
                ImGui::PopStyleColor();
            } else if (config.denoiser_mode == DenoiserMode::Reblur) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.3f, 0.95f, 0.55f, 1.0f));
                ImGui::TextWrapped("Active Denoiser: Analytical ReBLUR v2 (3-Dispatch Spatiotemporal, All Vulkan GPUs)");
                ImGui::PopStyleColor();
            }

            const bool hwMl = stats.supports_fsr4;
            const bool isFsr4ComboSelected = hwMl
                ? ((config.upscaler_mode == UpscalerMode::FSR) &&
                   (config.fsr_version == FsrVersion::Fsr4 || config.fsr_version == FsrVersion::Auto))
                : (config.upscaler_mode == UpscalerMode::None && m_fsr4StubSelected);
            const bool isFsr3ComboSelected = (config.upscaler_mode == UpscalerMode::FSR) && stats.supports_fsr3 &&
                                             (config.fsr_version == FsrVersion::Fsr3 || (config.fsr_version == FsrVersion::Auto && !hwMl));

            enum class UpscalerChoiceId : uint8_t {
                NativeNone = 0,
                Fsr4 = 1,
                Fsr3 = 2,
                UpwaysSr = 3
            };
            struct UpscalerComboItem {
                UpscalerChoiceId choice;
                const char* label;
                bool selected;
                bool supported;
                const char* disabledReason;
            };
            const UpscalerComboItem upscalerItems[] = {
                { UpscalerChoiceId::NativeNone, "None (Native 1.0x)",
                  config.upscaler_mode == UpscalerMode::None && !m_fsr4StubSelected, true, nullptr },
                { UpscalerChoiceId::Fsr4,
                  hwMl ? "AMD FSR 4.1 ML (SDK ML Super-Resolution)"
                       : "AMD FSR 4.1 ML [Stub — Native 1.0x Pass-Through]",
                  isFsr4ComboSelected, true, nullptr },
                { UpscalerChoiceId::Fsr3, "AMD FSR 3.1 (SDK Super-Resolution)",
                  isFsr3ComboSelected, stats.supports_fsr3,
                  "Unavailable: Requires AMD FidelityFX Upscaler Vulkan provider (amd_fidelityfx_upscaler_vk)." },
                { UpscalerChoiceId::UpwaysSr, "Upways Neural SR (v6.4 WMMA / Deck Lite DP4a)",
                  config.upscaler_mode == UpscalerMode::Upways, stats.supports_upways,
                  "Unavailable: Requires VK_KHR_cooperative_matrix WMMA or Vulkan 1.3 integer dot product (DP4a)." }
            };
            const char* curUpscalerLabel = upscalerItems[0].label;
            for (const auto& item : upscalerItems) {
                if (item.selected) {
                    curUpscalerLabel = item.label;
                    break;
                }
            }
            if (ImGui::BeginCombo("Upscaler Mode", curUpscalerLabel)) {
                for (const auto& item : upscalerItems) {
                    if (!item.supported) ImGui::BeginDisabled(true);
                    if (ImGui::Selectable(item.label, item.selected) && item.supported) {
                        switch (item.choice) {
                            case UpscalerChoiceId::NativeNone:
                                m_fsr4StubSelected = false;
                                config.upscaler_mode = UpscalerMode::None;
                                config.upways_superres = false;
                                config.render_scale = 1.0f;
                                break;
                            case UpscalerChoiceId::Fsr4:
                                if (hwMl) {
                                    m_fsr4StubSelected = false;
                                    config.upscaler_mode = UpscalerMode::FSR;
                                    config.fsr_version = FsrVersion::Fsr4;
                                    config.upways_superres = false;
                                    if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                                } else {
                                    m_fsr4StubSelected = true;
                                    config.upscaler_mode = UpscalerMode::None;
                                    config.upways_superres = false;
                                    config.render_scale = 1.0f;
                                }
                                break;
                            case UpscalerChoiceId::Fsr3:
                                m_fsr4StubSelected = false;
                                config.upscaler_mode = UpscalerMode::FSR;
                                config.fsr_version = FsrVersion::Fsr3;
                                config.upways_superres = false;
                                if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                                break;
                            case UpscalerChoiceId::UpwaysSr:
                                m_fsr4StubSelected = false;
                                config.upscaler_mode = UpscalerMode::Upways;
                                config.denoiser_mode = DenoiserMode::Upways;
                                config.upways_superres = true;
                                if (config.render_scale >= 0.999f) config.render_scale = 0.6666667f;
                                break;
                        }
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    if (item.selected) ImGui::SetItemDefaultFocus();
                    if (!item.supported) {
                        ImGui::EndDisabled();
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && item.disabledReason) {
                            ImGui::SetTooltip("%s", item.disabledReason);
                        }
                    }
                }
                ImGui::EndCombo();
            }

            if (m_fsr4StubSelected && !hwMl) {
                ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.96f, 0.74f, 0.26f, 1.0f));
                ImGui::TextWrapped(
                    "Stub Active: Native 1.0x Pass-Through (AMD FidelityFX SDK 2.4.0 ships FSR 4 only as a closed-source Windows DX12/relocated DLL; native Linux Vulkan FSR 4 provider is not yet available)."
                );
                ImGui::PopStyleColor();
            }

            if (config.upscaler_mode == UpscalerMode::FSR) {
                ImGui::PushID("FsrVerSelect");
                ImGui::TextDisabled("FSR Target Version:");
                ImGui::SameLine();
                auto drawFsrVerBtn = [&](FsrVersion ver, const char* lbl, bool isSupported, const char* tip) {
                    bool isCur = isSupported && (config.fsr_version == ver);
                    if (!isSupported) {
                        ImGui::BeginDisabled(true);
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.16f, 0.16f, 0.18f, 0.35f));
                        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.42f, 0.44f, 0.48f, 0.55f));
                    } else if (isCur) {
                        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                    }
                    if (ImGui::SmallButton(lbl) && isSupported) {
                        m_fsr4StubSelected = false;
                        config.fsr_version = ver;
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    if (!isSupported) {
                        ImGui::PopStyleColor(4);
                        ImGui::EndDisabled();
                    } else if (isCur) {
                        ImGui::PopStyleColor();
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled) && tip) {
                        ImGui::SetTooltip("%s", tip);
                    }
                    ImGui::SameLine();
                };
                drawFsrVerBtn(FsrVersion::Auto, "Auto", stats.supports_fsr3 || stats.supports_fsr4,
                              "Automatically select highest supported FidelityFX Super Resolution version on this device.");
                drawFsrVerBtn(FsrVersion::Fsr3, "FSR 3.1", stats.supports_fsr3,
                              stats.supports_fsr3 ? "AMD FidelityFX Super Resolution 3.1.6 (Native C++ Vulkan SDK Super-Resolution)."
                                                  : "Unavailable: Requires amd_fidelityfx_upscaler_vk.");
                if (hwMl) {
                    drawFsrVerBtn(FsrVersion::Fsr4, "FSR 4.1 ML", true,
                                  "AMD FidelityFX Super Resolution 4.1.2 (Native Vulkan ML Super-Resolution).");
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.28f, 0.21f, 0.12f, 1.0f));
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.40f, 0.30f, 0.16f, 1.0f));
                    if (ImGui::SmallButton("FSR 4 (Stub)")) {
                        m_fsr4StubSelected = true;
                        config.upscaler_mode = UpscalerMode::None;
                        config.upways_superres = false;
                        config.render_scale = 1.0f;
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    ImGui::PopStyleColor(2);
                    if (ImGui::IsItemHovered()) {
                        ImGui::SetTooltip("%s", "Switch to FSR 4 Native Vulkan Stub (Native 1.0x Pass-Through).");
                    }
                }

                ImGui::NewLine();
                ImGui::PopID();

                const bool useFsr4 = hwMl && (config.fsr_version == FsrVersion::Fsr4 || config.fsr_version == FsrVersion::Auto);
                const bool useFsr3 = !useFsr4 && stats.supports_fsr3 && (config.fsr_version == FsrVersion::Fsr3 || config.fsr_version == FsrVersion::Auto);
                ImGui::PushStyleColor(ImGuiCol_Text, useFsr4 ? ImVec4(0.3f, 0.95f, 0.55f, 1.0f) : ImVec4(0.35f, 0.90f, 1.0f, 1.0f));
                ImGui::TextWrapped("Active Upscaler: %s",
                                   useFsr4 ? "AMD FSR 4.1.2 (SDK ML Super-Resolution)"
                                           : (useFsr3 ? "AMD FSR 3.1.6 (SDK Super-Resolution)"
                                                      : "Disabled (Unsupported)"));
                ImGui::PopStyleColor();
            }

            if (config.upscaler_mode != UpscalerMode::None) {
                ImGui::PushID("ScalePresetBtns");
                ImGui::TextDisabled("Quality Preset:");
                ImGui::SameLine();
                auto drawScalePreset = [&](float scaleVal, const char* lbl) {
                    bool isCur = (std::abs(config.render_scale - scaleVal) < 0.015f);
                    if (isCur) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.52f, 0.90f, 1.0f));
                    if (ImGui::SmallButton(lbl)) {
                        config.render_scale = scaleVal;
                        settingsChanged = true;
                        if (actions) actions->resetAccumulation = true;
                    }
                    if (isCur) ImGui::PopStyleColor();
                    ImGui::SameLine();
                };
                drawScalePreset(1.0f, "Native (1.0x)");
                drawScalePreset(0.6666667f, "Quality (0.67x)");
                drawScalePreset(0.5882353f, "Balanced (0.59x)");
                drawScalePreset(0.5f, "Perf (0.50x)");
                drawScalePreset(0.3333333f, "UltraPerf (0.33x)");
                ImGui::NewLine();
                ImGui::PopID();
            }

            if (config.denoiser_mode == DenoiserMode::Upways || config.upscaler_mode == UpscalerMode::Upways) {
                struct ModelOption {
                    UpwaysModel model;
                    const char* label;
                    bool supported;
                    const char* tooltip;
                };
                const ModelOption modelOptions[] = {
                    { UpwaysModel::Auto, "Auto (v6.4 WMMA -> Deck Lite DP4a)", stats.supports_upways,
                      "Uses v6.4 GenSS-RT WMMA when supported, automatically selecting Deck Lite INT8 DP4a on GPUs without cooperative matrix." },
                    { UpwaysModel::V6, "v6.4 GenSS-RT (Wave32 WMMA)", stats.supports_upways_wmma,
                      "Full 739K-param Sana-Flow + WMMA neural denoiser & upscaler (FP8 E4M3fn / INT8 QAT)." },
                    { UpwaysModel::DeckLite, "Deck Lite v1 (Pure Vulkan 1.3 DP4a)", stats.supports_upways_deck,
                      "Compact 80.7K-param INT8 DP4a neural denoiser & upscaler engineered for Steam Deck Van Gogh & all Vulkan 1.3 GPUs." },
                };
                const char* modelPreview = modelOptions[0].label;
                for (const auto& mo : modelOptions) {
                    if (mo.model == config.upways_model) {
                        modelPreview = mo.label;
                        break;
                    }
                }
                if (ImGui::BeginCombo("Upways Model", modelPreview)) {
                    for (const auto& mo : modelOptions) {
                        const bool isSelected = (config.upways_model == mo.model);
                        if (!mo.supported) ImGui::BeginDisabled(true);
                        if (ImGui::Selectable(mo.label, isSelected)) {
                            config.upways_model = mo.model;
                            settingsChanged = true;
                            if (actions) {
                                actions->resetAccumulation = true;
                                actions->triggerAbToast = true;
                            }
                        }
                        if (isSelected) ImGui::SetItemDefaultFocus();
                        if (!mo.supported) {
                            ImGui::EndDisabled();
                            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                                ImGui::SetTooltip("%s", mo.tooltip);
                            }
                        } else if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("%s", mo.tooltip);
                        }
                    }
                    ImGui::EndCombo();
                }

                struct PrecisionOption {
                    UpwaysPrecision mode;
                    const char* label;
                    bool supported;
                    const char* tooltip;
                };
                const bool fp8Supported = stats.has_shader_float8 && stats.has_fp8_coop_matrix;
                const bool autoSupported = fp8Supported || stats.has_int8_coop_matrix;
                const PrecisionOption options[] = {
                    { UpwaysPrecision::Auto, "Auto (FP8 -> INT8)", autoSupported,
                      "Automatically selects FP8 E4M3fn on RDNA 4, falling back to INT8 QAT on RDNA 3/3.5 for Upways v6.4 GenSS-RT." },
                    { UpwaysPrecision::Fp8, "FP8 E4M3fn", fp8Supported,
                      "Native FP8 E4M3fn cooperative matrix WMMA (primary RDNA 4 tier for Upways v6.4 GenSS-RT)." },
                    { UpwaysPrecision::Int8, "INT8 QAT", stats.has_int8_coop_matrix,
                      "Dedicated QAT-trained INT8 cooperative matrix WMMA (RDNA 3/3.5 & RDNA 4 fallback tier)." },
                    { UpwaysPrecision::Fp16, "FP16 (Unsupported in v6.4)", false,
                      "Unavailable in Upways v6.4 GenSS-RT (FP8 E4M3fn and INT8 QAT only; falls back to Auto)." },
                };
                const char* previewLabel = options[0].label;
                for (const auto& opt : options) {
                    if (opt.mode == config.upways_precision) {
                        previewLabel = opt.label;
                        break;
                    }
                }
                const bool deckOnlySelected = (stats.upways_model_str == "deck-v1");
                if (deckOnlySelected) ImGui::BeginDisabled(true);
                if (ImGui::BeginCombo("Upways WMMA Precision", deckOnlySelected ? "INT8 DP4a (Fixed in Deck Lite)" : previewLabel)) {
                    for (const auto& opt : options) {
                        const bool isSelected = (config.upways_precision == opt.mode);
                        if (!opt.supported) ImGui::BeginDisabled(true);
                        if (ImGui::Selectable(opt.label, isSelected)) {
                            config.upways_precision = opt.mode;
                            settingsChanged = true;
                            if (actions) {
                                actions->resetAccumulation = true;
                                actions->triggerAbToast = true;
                            }
                        }
                        if (isSelected) ImGui::SetItemDefaultFocus();
                        if (!opt.supported) {
                            ImGui::EndDisabled();
                            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                                ImGui::SetTooltip("%s",
                                    (opt.mode == UpwaysPrecision::Fp8 || opt.mode == UpwaysPrecision::Fp16)
                                        ? opt.tooltip
                                        : "Unavailable on this GPU.");
                            }
                        } else if (ImGui::IsItemHovered()) {
                            ImGui::SetTooltip("%s", opt.tooltip);
                        }
                    }
                    ImGui::EndCombo();
                }
                if (deckOnlySelected) ImGui::EndDisabled();
                ImGui::TextDisabled("Active model: Upways %s [%s] (%.2f ms)",
                                    (stats.upways_version_str.empty() || stats.upways_version_str == "none") ? "6.4" : stats.upways_version_str.c_str(),
                                    stats.upways_precision_str.c_str(),
                                    stats.upways_time_ms);
            }

            if (ImGui::Checkbox("ACES Filmic Tonemapping", &config.aces_tonemap)) {
                // Tonemap toggle doesn't invalidate accumulation
            }
        }

        // 5. Camera & Scene Navigation
        if (ImGui::CollapsingHeader("Camera & Scene Navigation")) {
            if (camera) {
                float speed = camera->getSpeed();
                if (ImGui::SliderFloat("Move Speed", &speed, camera->getMinSpeed(), camera->getMaxSpeed(), "%.2f m/s", ImGuiSliderFlags_Logarithmic)) {
                    camera->setSpeed(speed);
                }
                ImGui::SameLine();
                if (ImGui::SmallButton("Reset Speed")) {
                    camera->setSpeed(camera->getBaseSpeed());
                }

                ImGui::Text("Speed Presets:");
                ImGui::SameLine();
                if (ImGui::SmallButton("0.25x (Fine)")) camera->setSpeed(camera->getBaseSpeed() * 0.25f);
                ImGui::SameLine();
                if (ImGui::SmallButton("0.5x"))        camera->setSpeed(camera->getBaseSpeed() * 0.50f);
                ImGui::SameLine();
                if (ImGui::SmallButton("1.0x (Default)")) camera->setSpeed(camera->getBaseSpeed());
                ImGui::SameLine();
                if (ImGui::SmallButton("2.0x (Fast)")) camera->setSpeed(camera->getBaseSpeed() * 2.0f);
                ImGui::SameLine();
                if (ImGui::SmallButton("4.0x (Turbo)")) camera->setSpeed(camera->getBaseSpeed() * 4.0f);

                bool dynScaling = camera->isDynamicScaling();
                if (ImGui::Checkbox("Distance-Adaptive Speed (Smooth Approach to Focus)", &dynScaling)) {
                    camera->setDynamicScaling(dynScaling);
                }

                ImGui::TextDisabled("Focal scale: %.2f m | Target dist: %.2f m | Base speed: %.2f m/s",
                                    camera->getSceneScale(), camera->getCurrentTargetDistance(), camera->getBaseSpeed());

                float sens = camera->getSensitivity();
                if (ImGui::SliderFloat("Mouse Sensitivity", &sens, 0.02f, 0.5f, "%.2f")) {
                    camera->setSensitivity(sens);
                }

                if (ImGui::SliderFloat("Gamepad Deadzone", &config.gamepad_deadzone, 0.02f, 0.40f, "%.2f")) {
                    config.gamepad_deadzone = std::clamp(config.gamepad_deadzone, 0.01f, 0.50f);
                }

                if (ImGui::SliderFloat("Gamepad Sensitivity", &config.gamepad_sensitivity, 0.20f, 3.00f, "%.2fx")) {
                    config.gamepad_sensitivity = std::clamp(config.gamepad_sensitivity, 0.10f, 5.00f);
                }

                ImGui::Checkbox("Gamepad Invert Y-Axis", &config.gamepad_invert_y);

                float fov = camera->getFov();
                if (ImGui::SliderFloat("Field of View", &fov, 20.0f, 100.0f, "%.1f deg")) {
                    camera->setFov(fov);
                    settingsChanged = true;
                }

                glm::vec3 pos = camera->getPosition();
                ImGui::Text("Position: (%.2f, %.2f, %.2f)", pos.x, pos.y, pos.z);
                ImGui::Text("Look Angles: Yaw: %.1f deg, Pitch: %.1f deg", camera->getYaw(), camera->getPitch());

                if (ImGui::Button("Focus on Center (F)", ImVec2(180.0f * s, 26.0f * s))) {
                    camera->focusOnTarget(camera->getCentralTarget());
                    settingsChanged = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Reset Camera", ImVec2(140.0f * s, 26.0f * s))) {
                    camera->resetToDefault();
                    settingsChanged = true;
                }
            }
            ImGui::Spacing();
            if (ImGui::TreeNode("Navigation Keybindings Reference")) {
                ImGui::BulletText("H, F1, or G: Hide / Show UI Overlay");
                ImGui::BulletText("TAB: Toggle UI Options / FPS Navigation");
                ImGui::BulletText("W / A / S / D: Forward / Left / Back / Right");
                ImGui::BulletText("Space / C (or E / Q): Move Up / Down");
                ImGui::BulletText("Ctrl (Hold): Arc-Strafe / Turntable Orbit around Target");
                ImGui::BulletText("  -> A / D: Arc-Strafe Left / Right around Target");
                ImGui::BulletText("  -> W / S: Dolly In / Out along Line of Sight");
                ImGui::BulletText("  -> Space / C (or E / Q): Elevate Up / Down in Arc");
                ImGui::BulletText("  -> Mouse: Turntable Orbit around Target");
                ImGui::BulletText("Alt (Hold): Precision Crawl (0.25x Speed for Object Centering)");
                ImGui::BulletText("Shift (Hold): Sprint Boost (3.0x Speed for Fast Relocation)");
                ImGui::BulletText("F Key: Focus on Central Object");
                ImGui::BulletText("N / P: Next / Previous Scene");
                ImGui::BulletText("] / [ (or M / Shift+M): Cycle Upways / A/B Model");
                ImGui::BulletText("B: Instant A/B Flip Between Current & Previous Model");
                ImGui::BulletText("Mouse Wheel: Continuously Scale Camera Speed");
                ImGui::BulletText("Mouse: Freelook Orientation (FPS Mode)");
                ImGui::BulletText("ESC: Release Mouse (FPS Mode) / Exit (UI)");
                ImGui::TreePop();
            }
            if (ImGui::TreeNode("Gamepad Controls Reference")) {
                ImGui::BulletText("Start / Menu (or L3 / Touchpad): Hide / Show UI Overlay & Toggle Flight");
                ImGui::BulletText("Select / View: Quit Pathways");
                ImGui::BulletText("L1 / R1 (Bumpers): Previous / Next Scene (All Modes)");
                ImGui::BulletText("Left Stick: Fly Forward / Backward, Strafe Left / Right");
                ImGui::BulletText("Right Stick: Look / Turn Freelook Camera (3x Yaw Speed)");
                ImGui::BulletText("RT / R2: Fly Up (Analog Z-Axis Elevation)");
                ImGui::BulletText("LT / L2: Fly Down (Analog Z-Axis Elevation)");
                ImGui::BulletText("Cross / A: Sprint Boost (3.0x speed in Flight) / Enter Flight from UI");
                ImGui::BulletText("R4/R5 & L4/L5 Paddles: Backup Fly Up / Down");
                ImGui::BulletText("Circle / B: Return to UI Mode (Shows UI if Hidden)");
                ImGui::BulletText("Right Stick Click (R3): Focus on Targeted Object");
                ImGui::BulletText("Square / X: Hold to Orbit around Target");
                ImGui::BulletText("D-Pad Up / Down: Increase / Decrease Camera Fly Speed");
                ImGui::BulletText("D-Pad Left / Right (Flight / HUD Off): Cycle Upways A/B Model");
                ImGui::BulletText("Triangle / Y: Level Horizon / Camera Pitch");
                ImGui::BulletText("D-Pad / Left Stick (in UI): Navigate Controls & Menus");
                ImGui::TreePop();
            }
        }

        // 6. Display & Viewport Setup
        if (displayInfo && ImGui::CollapsingHeader("Display & Viewport Setup")) {
            if (ImGui::Button(isFullscreen ? "Exit Fullscreen (F11)" : "Toggle Fullscreen (F11)", ImVec2(180.0f * s, 26.0f * s))) {
                if (actions) actions->toggleFullscreen = true;
            }

            ImGui::Spacing();
            ImGui::TextDisabled("Resolution Presets:");
            float presetBtnW = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

            // Row 1: Native Full Display | DualUp (1280x2048)
            std::string nativeBtnLabel = std::format("Native ({}x{})", displayInfo->nativeWidth > 0 ? displayInfo->nativeWidth : 3840,
                                                                         displayInfo->nativeHeight > 0 ? displayInfo->nativeHeight : 2160);
            if (ImGui::Button(nativeBtnLabel.c_str(), ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = displayInfo->nativeWidth > 0 ? displayInfo->nativeWidth : displayInfo->usableWidth;
                    actions->requestedHeight = displayInfo->nativeHeight > 0 ? displayInfo->nativeHeight : displayInfo->usableHeight;
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("DualUp (1280x2048)", ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = 1280;
                    actions->requestedHeight = 2048;
                }
            }

            // Row 2: Square Aspect (1440x1440) | FHD (1920x1080)
            if (ImGui::Button("Square Aspect (1440x1440)", ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = 1440;
                    actions->requestedHeight = 1440;
                }
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Sets window viewport to a 1440x1440 1:1 square aspect ratio (e.g. for DualUp monitors).");
            }
            ImGui::SameLine();
            if (ImGui::Button("FHD (1920x1080)", ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = 1920;
                    actions->requestedHeight = 1080;
                }
            }

            // Row 3: QHD (2560x1440) | 4K UHD (3840x2160)
            if (ImGui::Button("QHD (2560x1440)", ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = 2560;
                    actions->requestedHeight = 1440;
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("4K (3840x2160)", ImVec2(presetBtnW, 26.0f * s))) {
                if (actions) {
                    actions->requestedWidth = 3840;
                    actions->requestedHeight = 2160;
                }
            }

            if (camera) {
                bool adaptive = camera->isAdaptiveFov();
                if (ImGui::Checkbox("Adaptive Aspect FOV (Auto-frame scene)", &adaptive)) {
                    camera->setAdaptiveFov(adaptive);
                    camera->adaptFovForAspect(aspect);
                    settingsChanged = true;
                }
                if (ImGui::Button("Re-frame Scene (Auto FOV)", ImVec2(180.0f * s, 26.0f * s))) {
                    camera->adaptFovForAspect(aspect);
                    settingsChanged = true;
                }
            }

            if (stats.is_hdr_display) {
                ImGui::Spacing();
                ImGui::TextDisabled("HDR Calibration:");
                if (ImGui::SliderFloat("Peak Luminance", &config.hdr_peak_nits, 400.0f, 4000.0f, "%.0f nits")) {
                    settingsChanged = true;
                }
                if (ImGui::SliderFloat("Paper White", &config.hdr_paper_white_nits, 80.0f, 500.0f, "%.0f nits")) {
                    settingsChanged = true;
                }
            }

            if (ImGui::TreeNode("Physical Display Hardware Info")) {
                ImGui::BulletText("Device:   %s", displayInfo->displayName.c_str());
                ImGui::BulletText("Native:   %u x %u @ %.2f Hz", displayInfo->nativeWidth, displayInfo->nativeHeight, displayInfo->refreshRate);
                ImGui::BulletText("Usable:   %u x %u (Scale: %.2f)", displayInfo->usableWidth, displayInfo->usableHeight, displayInfo->contentScale);
                ImGui::BulletText("Aspect:   %.3f (%s)", displayInfo->displayAspect, displayInfo->isPortrait ? "Portrait (DualUp 16:18)" : (displayInfo->isUltraWide ? "Ultrawide (21:9 / 32:9)" : "Landscape (16:9 / 16:10)"));
                ImGui::BulletText("Color Space: %s", stats.swapchain_color_space_str.c_str());
                ImGui::BulletText("Swap Format: %s", stats.swapchain_format_str.c_str());
                ImGui::BulletText("HDR Mode:    %s", stats.hdr_mode_str.c_str());
                ImGui::TreePop();
            }
        }

        // 7. Wavefront Engine & Ray Scheduling
        if (ImGui::CollapsingHeader("Wavefront Engine & Ray Scheduling")) {
            ImGui::TextColored(ImVec4(0.4f, 0.8f, 1.0f, 1.0f), "Pipeline Architecture: Wavefront Path Tracing (Ray Queues & DGC)");
            ImGui::TextDisabled("Ray Scheduling: %s (Wave%u)", stats.ray_accelerator_name.c_str(), stats.subgroup_size > 0 ? stats.subgroup_size : 32u);

            {
                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.7f, 0.85f, 1.0f, 1.0f), "Wavefront Material Sorting:");
                const char* sortModes[] = {
                    "Auto (Scene & Architecture Adaptive)",
                    "None (Monolithic Shading Kernel)",
                    "Archetype (BSDF Buckets via Wave-Ballot)",
                    "Dual (3D Spatial-Morton + Material Dual-Binning)"
                };
                int currentSort = 0;
                if (config.wavefront_sort_mode == WavefrontSortMode::Auto) currentSort = 0;
                else if (config.wavefront_sort_mode == WavefrontSortMode::None) currentSort = 1;
                else if (config.wavefront_sort_mode == WavefrontSortMode::Archetype) currentSort = 2;
                else if (config.wavefront_sort_mode == WavefrontSortMode::Dual) currentSort = 3;

                if (ImGui::Combo("Material Sort Mode##WfSort", &currentSort, sortModes, IM_ARRAYSIZE(sortModes))) {
                    if (currentSort == 0) config.wavefront_sort_mode = WavefrontSortMode::Auto;
                    else if (currentSort == 1) config.wavefront_sort_mode = WavefrontSortMode::None;
                    else if (currentSort == 2) config.wavefront_sort_mode = WavefrontSortMode::Archetype;
                    else if (currentSort == 3) config.wavefront_sort_mode = WavefrontSortMode::Dual;
                    settingsChanged = true;
                }

                ImGui::Spacing();
                ImGui::TextColored(ImVec4(0.7f, 0.85f, 1.0f, 1.0f), "Secondary Ray Coherency Sort:");
                const char* secSortModes[] = {
                    "None (Linear Unsorted Queue)",
                    "Directional DGC (Producer-Side Binning, 8 Bins)",
                    "Direct Coherent (Xiang 2023, 4-Lane Cluster)",
                    "Direct Coherent (Xiang 2023, 8-Lane Cluster)"
                };
                int currentSecSort = 0;
                if (config.secondary_sort_mode == SecondarySortMode::None) currentSecSort = 0;
                else if (config.secondary_sort_mode == SecondarySortMode::DirectionalDGC) currentSecSort = 1;
                else if (config.secondary_sort_mode == SecondarySortMode::DirectCoherent) currentSecSort = 2;
                else if (config.secondary_sort_mode == SecondarySortMode::DirectCoherentK8) currentSecSort = 3;

                if (ImGui::Combo("Secondary Ray Sort##SecSort", &currentSecSort, secSortModes, IM_ARRAYSIZE(secSortModes))) {
                    if (currentSecSort == 0) config.secondary_sort_mode = SecondarySortMode::None;
                    else if (currentSecSort == 1) config.secondary_sort_mode = SecondarySortMode::DirectionalDGC;
                    else if (currentSecSort == 2) config.secondary_sort_mode = SecondarySortMode::DirectCoherent;
                    else if (currentSecSort == 3) config.secondary_sort_mode = SecondarySortMode::DirectCoherentK8;
                    settingsChanged = true;
                }

                if (config.secondary_sort_mode == SecondarySortMode::DirectionalDGC) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "  -> 8 Dedicated Octant Sub-Queues (Zero Indirection Buffer, Contiguous)");
                } else if (config.secondary_sort_mode == SecondarySortMode::DirectCoherent || config.secondary_sort_mode == SecondarySortMode::DirectCoherentK8) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "  -> On-Chip Subgroup Tangent-Space Coherent Sampling (0 VRAM sorting overhead)");
                } else {
                    ImGui::TextDisabled("  -> Standard in-flight ray order (no sorting overhead)");
                }

                if (ImGui::Checkbox("Streamline Secondary Shading##SecShade", &config.streamline_secondary_shading)) {
                    settingsChanged = true;
                }
                if (config.streamline_secondary_shading) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "  -> 1-Sample NEE + Lambertian (Bounces >= 1, -17%% ISA footprint)");
                } else {
                    ImGui::TextDisabled("  -> Full 4-candidate RIS & microfacet GGX on all bounces");
                }

                if (ImGui::Checkbox("Scene-Scale Distance Clamping##DistClamp", &config.distance_clamping)) {
                    settingsChanged = true;
                }
                if (config.distance_clamping) {
                    ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "  -> Clamped to D_scene * 1.25 (Unit-invariant BVH early-out)");
                } else {
                    ImGui::TextDisabled("  -> Default static bound (10,000m)");
                }
            }

            ImGui::Spacing();
            if (ImGui::SliderFloat("Secondary Ray Clamping##IndClamp", &config.indirect_clamp, 0.0f, 200.0f, config.indirect_clamp <= 0.0f ? "Disabled (Unclamped)" : "%.1f cd/m²")) {
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }

            ImGui::Spacing();
            ImGui::TextColored(ImVec4(0.7f, 0.85f, 1.0f, 1.0f), "Coarse Batch Partitioning:");
            const char* batchModes[] = {
                "Auto (Device Adaptive)",
                "Monolithic (1 Batch - Full Screen)",
                "2 Batches (2x1 Grid)",
                "4 Batches (2x2 Grid - Optimal for 4K)",
                "8 Batches (4x2 Grid - Bounded VRAM)",
                "16 Batches (4x4 Grid - Ultra High-Res)"
            };
            int currentBatchMode = 0;
            if (config.batch_count == 0) currentBatchMode = 0;
            else if (config.batch_count == 1) currentBatchMode = 1;
            else if (config.batch_count == 2) currentBatchMode = 2;
            else if (config.batch_count == 4) currentBatchMode = 3;
            else if (config.batch_count == 8) currentBatchMode = 4;
            else if (config.batch_count == 16) currentBatchMode = 5;
            else currentBatchMode = 0;

            if (ImGui::Combo("Batching Mode##WfBatch", &currentBatchMode, batchModes, IM_ARRAYSIZE(batchModes))) {
                if (currentBatchMode == 0) config.batch_count = 0;
                else if (currentBatchMode == 1) config.batch_count = 1;
                else if (currentBatchMode == 2) config.batch_count = 2;
                else if (currentBatchMode == 3) config.batch_count = 4;
                else if (currentBatchMode == 4) config.batch_count = 8;
                else if (currentBatchMode == 5) config.batch_count = 16;
                settingsChanged = true;
                if (actions) actions->resetAccumulation = true;
            }
        }

        // 8. Diagnostics & Console Logging
        if (ImGui::CollapsingHeader("Diagnostics & Logging")) {
            bool loggingEnabled = (config.log_interval_sec > 0.0f);
            if (ImGui::Checkbox("Console Telemetry Output", &loggingEnabled)) {
                config.log_interval_sec = loggingEnabled ? 10.0f : 0.0f;
            }
            if (loggingEnabled) {
                ImGui::SliderFloat("Log Interval (sec)", &config.log_interval_sec, 1.0f, 60.0f, "%.1f s");
            } else {
                ImGui::TextDisabled("Console logging disabled (clean terminal)");
            }

            ImGui::Spacing();
            if (ImGui::Button("Capture Screenshot (F12)", ImVec2(-1.0f, 28.0f * s))) {
                if (actions) actions->takeScreenshot = true;
            }
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("Saves the current frame to a high-quality PNG in screenshots/\n(pw_<scene>_<Xspp>_<bounce>_<accum>_<timestamp>.png)\nShortcut: F12 or PrintScreen");
            }
        }

        renderMoreDataBelowIndicator("ControlPanel", s);
    }
    ImGui::End();


    // On-screen load split visualization overlay badges
    if (config.visualize_mgpu_split && config.mgpu_mode != MultiGpuMode::Off) {
        ImGuiWindowFlags overlayFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                        ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
        ImGui::SetNextWindowBgAlpha(0.70f);

        float midX = isPortrait ? (dispW * 0.5f) : ((hudX + hudW + ctrlX) * 0.5f);

        if (config.mgpu_mode == MultiGpuMode::CheckerboardTile ||
            config.mgpu_mode == MultiGpuMode::Auto) {
            float badgeW = 420.0f * s;
            ImGui::SetNextWindowPos(ImVec2(midX - badgeW * 0.5f, 18.0f * s), ImGuiCond_Always);
            if (ImGui::Begin("##MgpuCheckerboardBadge", nullptr, overlayFlags)) {
                ImGui::TextColored(ImVec4(0.2f, 0.9f, 1.0f, 1.0f), "[GPU 0: Cyan (Even)]");
                ImGui::SameLine();
                ImGui::TextColored(ImVec4(1.0f, 0.75f, 0.2f, 1.0f), "[GPU 1: Amber (Odd)]");
                ImGui::SameLine();
                ImGui::TextDisabled("| %ux%u Tiling", config.tile_size, config.tile_size);
            }
            ImGui::End();
        } else if (config.mgpu_mode == MultiGpuMode::SampleParallel) {
            float badgeW = 420.0f * s;
            ImGui::SetNextWindowPos(ImVec2(midX - badgeW * 0.5f, 18.0f * s), ImGuiCond_Always);
            if (ImGui::Begin("##MgpuSampleParallelBadge", nullptr, overlayFlags)) {
                uint32_t primSpp = (config.spp + 1) / 2;
                uint32_t secSpp = config.spp / 2;
                ImGui::TextColored(ImVec4(0.4f, 1.0f, 0.4f, 1.0f), "[Sample-Parallel Dual GPU: %u + %u = %u SPP]", primSpp, secSpp, config.spp);
            }
            ImGui::End();
        }
    }

    // Live Upways A/B model switch toast notification badge (visible even when GUI is hidden)
    if (stats.ab_toast_timer > 0.0f && !stats.ab_toast_title.empty()) {
        ImGuiWindowFlags toastFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
        float alpha = std::min(1.0f, stats.ab_toast_timer * 1.5f);
        ImGui::SetNextWindowBgAlpha(0.90f * alpha);
        float toastW = std::min(620.0f * s, dispW - 40.0f * s);
        float topY = (stats.screenshot_notification_timer > 0.0f) ? 88.0f * s : 22.0f * s;
        ImGui::SetNextWindowPos(ImVec2((dispW - toastW) * 0.5f, topY), ImGuiCond_Always);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.09f, 0.14f, 0.94f * alpha));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.28f, 0.85f, 1.0f, 0.85f * alpha));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18.0f * s, 10.0f * s));
        if (ImGui::Begin("##AbModelToast", nullptr, toastFlags)) {
            ImGui::TextColored(ImVec4(0.35f, 0.92f, 1.0f, alpha), "LIVE A/B MODEL:  %s", stats.ab_toast_title.c_str());
            if (!stats.ab_toast_detail.empty()) {
                ImGui::TextColored(ImVec4(0.84f, 0.88f, 0.94f, alpha), "%s", stats.ab_toast_detail.c_str());
            }
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);
    }

    // On-screen screenshot captured toast notification badge
    if (stats.screenshot_notification_timer > 0.0f && !stats.last_screenshot_path.empty()) {
        ImGuiWindowFlags toastFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
        float alpha = std::min(1.0f, stats.screenshot_notification_timer * 1.5f);
        ImGui::SetNextWindowBgAlpha(0.88f * alpha);
        float toastW = std::min(580.0f * s, dispW - 40.0f * s);
        ImGui::SetNextWindowPos(ImVec2((dispW - toastW) * 0.5f, 22.0f * s), ImGuiCond_Always);
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.12f, 0.10f, 0.92f * alpha));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.2f, 0.95f, 0.45f, 0.85f * alpha));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 6.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.5f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(16.0f * s, 10.0f * s));
        if (ImGui::Begin("##ScreenshotNotificationToast", nullptr, toastFlags)) {
            ImGui::TextColored(ImVec4(0.25f, 1.0f, 0.5f, alpha), "SCREENSHOT CAPTURED [F12 / PrintScreen]");
            ImGui::TextColored(ImVec4(0.85f, 0.90f, 0.95f, alpha), "%s", stats.last_screenshot_path.c_str());
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);
    }

    // 5. Global Viewport Scene Loading Overlay & Scrim
    if (stats.is_scene_loading) {
        // Subtle dark scrim over the viewport to dim the paused/frozen previous scene
        ImDrawList* bgDraw = ImGui::GetBackgroundDrawList();
        if (bgDraw) {
            bgDraw->AddRectFilled(ImVec2(0, 0), ImVec2(dispW, dispH), IM_COL32(6, 10, 16, 160));
        }

        float modalW = std::min(520.0f * s, dispW - 40.0f * s);
        float modalX = (dispW - modalW) * 0.5f;
        float modalY = std::max(60.0f * s, dispH * 0.36f);

        ImGui::SetNextWindowPos(ImVec2(modalX, modalY), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(modalW, 0.0f));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.09f, 0.15f, 0.96f));
        ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(0.35f, 0.75f, 1.0f, 0.90f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 8.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 2.0f * s);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(24.0f * s, 20.0f * s));

        ImGuiWindowFlags modalFlags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing |
                                      ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoMove;
        if (ImGui::Begin("##SceneLoadingModal", nullptr, modalFlags)) {
            int dotCount = static_cast<int>(ImGui::GetTime() * 4.0) % 4;
            std::string dots(dotCount, '.');

            ImGui::TextColored(ImVec4(0.35f, 0.85f, 1.0f, 1.0f), "PATHWAYS SCENE LOADER");
            ImGui::SameLine(ImGui::GetContentRegionAvail().x - 60.0f * s);
            ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.28f, 1.0f), "[%.1fs]", stats.loading_elapsed_sec);

            ImGui::Separator();
            ImGui::Spacing();

            ImGui::TextColored(ImVec4(0.70f, 0.75f, 0.80f, 1.0f), "Target Scene:");
            ImGui::SameLine();
            ImGui::TextColored(ImVec4(1.0f, 1.0f, 1.0f, 1.0f), "%s", stats.loading_scene_name.c_str());

            // Look up asset metadata from availableScenes if matching
            for (const auto& sc : availableScenes) {
                if (sc.label == stats.loading_scene_name || sc.filepath == stats.loading_scene_name) {
                    ImGui::TextDisabled("Asset Catalog: %s triangles | %u materials | [%s]",
                        sc.formatTriangles().c_str(), sc.materialCount, sc.group.c_str());
                    break;
                }
            }

            ImGui::Spacing();

            // Smooth animated activity pulse bar
            float t = static_cast<float>(ImGui::GetTime());
            float progressFraction = 0.5f + 0.5f * std::sin(t * 3.5f);
            char timerBuf[64];
            std::snprintf(timerBuf, sizeof(timerBuf), "Loading: %.1fs", stats.loading_elapsed_sec);
            ImGui::ProgressBar(progressFraction, ImVec2(-1.0f, 16.0f * s), timerBuf);

            ImGui::Spacing();
            char statusBuf[128];
            std::snprintf(statusBuf, sizeof(statusBuf), "Parsing asset & staging GPU buffers%s", dots.c_str());
            ImGui::TextColored(ImVec4(0.35f, 0.95f, 0.45f, 1.0f), "%s", statusBuf);
            ImGui::TextDisabled("Ray tracing is paused on all GPUs to eliminate contention.");
        }
        ImGui::End();
        ImGui::PopStyleVar(3);
        ImGui::PopStyleColor(2);

        ImGui::SetMouseCursor(ImGuiMouseCursor_Wait);
    }
    } // end full UI vs mini HUD

    ImGui::Render();

    // Render using Vulkan 1.4 Dynamic Rendering
    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = targetView;
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo renderInfo{};
    renderInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    renderInfo.renderArea = { {0, 0}, {width, height} };
    renderInfo.layerCount = 1;
    renderInfo.colorAttachmentCount = 1;
    renderInfo.pColorAttachments = &colorAttachment;

    vkCmdBeginRendering(cmd, &renderInfo);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);

    if (settingsChanged || (actions && actions->resetAccumulation)) {
        resetHistory();
    }

    return settingsChanged;
}

} // namespace pathways
