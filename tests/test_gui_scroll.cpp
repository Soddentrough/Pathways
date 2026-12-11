#include <iostream>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>
#include <SDL3/SDL.h>
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "ui/GuiManager.hpp"
#include "vulkan/VulkanContext.hpp"

using namespace pathways;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] Assertion failed: " << msg << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Testing GUI Mouse Wheel Scrolling & Indicator" << std::endl;
    std::cout << "==========================================================" << std::endl;

    IMGUI_CHECKVERSION();
    ImGuiContext* ctx = ImGui::CreateContext();
    check_true(ctx != nullptr, "ImGui context created");

    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(1920.0f, 1080.0f);
    io.DeltaTime = 1.0f / 60.0f;
    // Enable keyboard & gamepad navigation matching GuiManager::init
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;

    // Build default font texture so metrics are valid
    unsigned char* pixels;
    int width, height;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);

    ImGuiWindowFlags panelFlags = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoNav;

    auto renderWindowContent = [&]() {
        // Top button (previously captured NavId focus and snapped scroll back)
        if (ImGui::Button("ENTER SCENE NAVIGATION", ImVec2(200.0f, 32.0f))) {}
        ImGui::SameLine();
        if (ImGui::Button("RESET ACCUMULATION", ImVec2(160.0f, 32.0f))) {}

        // Embedded child card without NoScrollWithMouse
        if (ImGui::BeginChild("FpsHeroCard", ImVec2(360.0f, 50.0f), ImGuiChildFlags_Borders, ImGuiWindowFlags_NoScrollbar)) {
            ImGui::Text("HERO METRIC: 120 FPS (8.33 ms)");
        }
        ImGui::EndChild();

        // 40 telemetry lines to ensure vertical content height > 1000px
        for (int i = 0; i < 40; ++i) {
            ImGui::Text("Informational Data Line #%d: Telemetry Metric = 123.45", i);
            if (i == 10) {
                static float sliderVal = 1.0f;
                ImGui::SliderFloat("##TestSlider", &sliderVal, 0.0f, 10.0f);
            }
        }
    };

    // Frame 1: Initial layout and measurement of tall content
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 1");
    renderWindowContent();
    float scrollY_f1 = ImGui::GetScrollY();
    float scrollMaxY_f1 = ImGui::GetScrollMaxY();
    ImGui::End();
    ImGui::Render();
    std::cout << "[PASS] Frame 1 rendered. ScrollY: " << scrollY_f1 << ", ScrollMaxY: " << scrollMaxY_f1 << std::endl;

    // Frame 2a: Hover over window at top button position and click down
    io.AddMousePosEvent(100.0f, 65.0f);
    io.AddMouseButtonEvent(0, true);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 2a (click)");
    renderWindowContent();
    ImGui::End();
    ImGui::Render();

    // Frame 2b: Release click
    io.AddMouseButtonEvent(0, false);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 2b (release)");
    renderWindowContent();
    float scrollY = ImGui::GetScrollY();
    float scrollMaxY = ImGui::GetScrollMaxY();
    check_true(scrollMaxY > 100.0f, "Content exceeds window height, scrollMaxY > 100px");
    check_true(scrollY == 0.0f, "Initial scroll position is at top (0px)");
    bool hasMoreBelow = (scrollMaxY > 2.0f) && (scrollY < (scrollMaxY - 2.0f));
    check_true(hasMoreBelow, "Indicator MUST be visible when content is obscured below");
    std::cout << "[PASS] Frame 2: Top button clicked, indicator ACTIVE (ScrollMax: " << scrollMaxY << " px)." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 3: Mouse wheel scroll down 2 notches (mouse already hovering window at 100, 65)
    io.AddMouseWheelEvent(0.0f, -2.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 3");
    renderWindowContent();
    float scrollY_f3 = ImGui::GetScrollY();
    check_true(scrollY_f3 > 0.0f, "Mouse wheel successfully scrolled window down");
    std::cout << "[PASS] Frame 3: Scrolled down 2 notches! ScrollY: " << scrollY_f3 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 4: Next frame with NO mouse wheel input (CRITICAL: previously snapped back to top here!)
    io.AddMouseWheelEvent(0.0f, 0.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 4");
    renderWindowContent();
    float scrollY_f4 = ImGui::GetScrollY();
    check_true(scrollY_f4 == scrollY_f3, "Scroll position MUST remain stable without snap-back on subsequent frame");
    std::cout << "[PASS] Frame 4: Multi-frame scroll retention verified (No snap-back)! ScrollY: " << scrollY_f4 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 5a: Move cursor over child card (FpsHeroCard) at (100.0f, 110.0f)
    io.AddMousePosEvent(100.0f, 110.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 5a");
    renderWindowContent();
    ImGui::End();
    ImGui::Render();

    // Frame 5b: Mouse wheel scroll while hovering directly over child card (FpsHeroCard)
    // Verifies that child windows without NoScrollWithMouse forward scroll to parent
    io.AddMouseWheelEvent(0.0f, -2.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 5b");
    renderWindowContent();
    float scrollY_f5b = ImGui::GetScrollY();
    check_true(scrollY_f5b > scrollY_f4, "Mouse wheel over child card forwarded to parent window");
    std::cout << "[PASS] Frame 5: Child card scroll bubbling verified! ScrollY: " << scrollY_f5b << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 6: Click an item inside the scrolled content area
    io.AddMouseWheelEvent(0.0f, 0.0f);
    io.AddMouseButtonEvent(0, true);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 6");
    renderWindowContent();
    float scrollY_f6 = ImGui::GetScrollY();
    check_true(scrollY_f6 == scrollY_f5b, "Clicking widget inside scrolled area maintains scroll position");
    std::cout << "[PASS] Frame 6: Widget interaction inside scrolled viewport verified! ScrollY: " << scrollY_f6 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();
    io.AddMouseButtonEvent(0, false);

    // Frame 7: Scroll to bottom programmatically and verify bottom state
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 7a");
    renderWindowContent();
    ImGui::SetScrollY(scrollMaxY);
    ImGui::End();
    ImGui::Render();

    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 7b");
    renderWindowContent();
    float scrollY_bottom = ImGui::GetScrollY();
    float currentScrollMaxY = ImGui::GetScrollMaxY();
    bool hasMoreBelow_bottom = (currentScrollMaxY > 2.0f) && (scrollY_bottom < (currentScrollMaxY - 2.0f));
    check_true(!hasMoreBelow_bottom, "Indicator MUST disappear when scrolled to bottom");
    std::cout << "[PASS] Frame 7: Indicator correctly INACTIVE at bottom (ScrollY: " << scrollY_bottom << " px)." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 8: Mouse wheel scroll UP back towards the top
    io.AddMouseWheelEvent(0.0f, 4.0f); // Scroll up
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(20.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("TestInformationalPanel", nullptr, panelFlags), "Begin window frame 8");
    renderWindowContent();
    float scrollY_f8 = ImGui::GetScrollY();
    check_true(scrollY_f8 < scrollY_bottom, "Mouse wheel successfully scrolled window back UP");
    bool hasMoreBelow_f8 = (scrollMaxY > 2.0f) && (scrollY_f8 < (scrollMaxY - 2.0f));
    check_true(hasMoreBelow_f8, "Indicator reappears when scrolled back up from bottom");
    std::cout << "[PASS] Frame 8: Upward scrolling and indicator reactivation verified! ScrollY: " << scrollY_f8 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 8b-8d: Gamepad left-stick scroll suppression regression test (Camera mode vs UI mode)
    io.AddMouseWheelEvent(0.0f, 0.0f);
    io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    ImGuiWindowFlags gamepadNavFlags = ImGuiWindowFlags_None;

    // Focus the scrollable gamepad test window with a click
    io.AddMousePosEvent(500.0f, 65.0f);
    io.AddMouseButtonEvent(0, true);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(450.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("GamepadScrollPanel", nullptr, gamepadNavFlags), "Begin gamepad panel focus frame");
    renderWindowContent();
    ImGui::End();
    ImGui::Render();

    io.AddMouseButtonEvent(0, false);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(450.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("GamepadScrollPanel", nullptr, gamepadNavFlags), "Begin gamepad panel release frame");
    renderWindowContent();
    float gpScrollInit = ImGui::GetScrollY();
    ImGui::End();
    ImGui::Render();

    // Camera mode (suppressed): clearing NavEnableGamepad must block LStick scrolling
    io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableGamepad;
    io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickDown, true, 1.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(450.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("GamepadScrollPanel", nullptr, gamepadNavFlags), "Begin gamepad panel suppressed frame");
    renderWindowContent();
    float gpScrollSuppressed = ImGui::GetScrollY();
    ImGui::End();
    ImGui::Render();
    check_true(gpScrollSuppressed == gpScrollInit, "Clearing NavEnableGamepad prevents left stick from scrolling UI");

    // UI mode (enabled): restoring NavEnableGamepad allows LStick scrolling again
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
    io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickDown, true, 1.0f);
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(450.0f, 20.0f));
    ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
    check_true(ImGui::Begin("GamepadScrollPanel", nullptr, gamepadNavFlags), "Begin gamepad panel enabled frame");
    renderWindowContent();
    float gpScrollEnabled = ImGui::GetScrollY();
    ImGui::End();
    ImGui::Render();
    check_true(gpScrollEnabled > gpScrollSuppressed, "Enabling NavEnableGamepad allows left stick scrolling in UI mode");
    io.AddKeyAnalogEvent(ImGuiKey_GamepadLStickDown, false, 0.0f);
    std::cout << "[PASS] Frame 8b-8d: Gamepad left-stick scroll suppression verified (suppressed="
              << gpScrollSuppressed << "px, enabled=" << gpScrollEnabled << "px)." << std::endl;

    ImGui::DestroyContext(ctx);

    // =========================================================================
    // PART 2: SDL3 Backend Event Translation & Robustness Tests
    // (Testing SDL_MOUSEWHEEL_FLIPPED, Dual-Axis Noise Filter #4559, and NaN Resilience #7546)
    // =========================================================================
    std::cout << "\n--- Testing SDL3 Platform Backend Wheel Handling & Normalization ---" << std::endl;
    SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "offscreen");
    check_true(SDL_Init(SDL_INIT_VIDEO), "SDL_Init(SDL_INIT_VIDEO)");
    SDL_Window* sdlWin = SDL_CreateWindow("ScrollTestWin", 800, 600, SDL_WINDOW_HIDDEN);
    check_true(sdlWin != nullptr, "SDL_CreateWindow for backend test");
    SDL_WindowID winId = SDL_GetWindowID(sdlWin);

    ImGuiContext* ctx2 = ImGui::CreateContext();
    check_true(ctx2 != nullptr, "ImGui second context created");
    ImGuiIO& io2 = ImGui::GetIO();
    io2.DisplaySize = ImVec2(800.0f, 600.0f);
    io2.DeltaTime = 1.0f / 60.0f;
    check_true(ImGui_ImplSDL3_InitForOther(sdlWin), "ImGui_ImplSDL3_InitForOther");

    unsigned char* px2;
    int w2, h2;
    io2.Fonts->GetTexDataAsRGBA32(&px2, &w2, &h2);

    auto renderPanelContent = [&]() {
        for (int i = 0; i < 40; ++i) {
            ImGui::Text("Backend Test Row #%d: Performance Metric = 123.45", i);
        }
    };

    // Frame 9: Initial layout & sizing
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 9");
    renderPanelContent();
    ImGui::End();
    ImGui::Render();

    // Frame 10: Mouse motion to hover window
    SDL_Event motionEv{};
    motionEv.type = SDL_EVENT_MOUSE_MOTION;
    motionEv.motion.windowID = winId;
    motionEv.motion.x = 50.0f;
    motionEv.motion.y = 50.0f;
    ImGui_ImplSDL3_ProcessEvent(&motionEv);

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 10");
    renderPanelContent();
    check_true(ImGui::GetScrollMaxY() > 100.0f, "Content overflows window on frame 10");
    check_true(ImGui::IsWindowHovered(ImGuiHoveredFlags_RootAndChildWindows), "Window hovered on frame 10");
    ImGui::End();
    ImGui::Render();

    // Frame 11: Normal SDL3 wheel scroll DOWN (SDL: y = -1.0f, NORMAL)
    SDL_Event wheelNorm{};
    wheelNorm.type = SDL_EVENT_MOUSE_WHEEL;
    wheelNorm.wheel.windowID = winId;
    wheelNorm.wheel.x = 0.0f;
    wheelNorm.wheel.y = -1.0f;
    wheelNorm.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
    ImGui_ImplSDL3_ProcessEvent(&wheelNorm);

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 11");
    renderPanelContent();
    float sY_f11 = ImGui::GetScrollY();
    check_true(sY_f11 > 0.0f, "Normal wheel scroll DOWN increased ScrollY");
    std::cout << "[PASS] Frame 11: Normal wheel scroll DOWN verified! ScrollY: " << sY_f11 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 12: FLIPPED SDL3 wheel scroll DOWN (SDL3 already pre-flips wheel.y = -1.0f when SDL_MOUSEWHEEL_FLIPPED)
    // Backend MUST NOT double-invert SDL3's pre-flipped sign!
    SDL_Event wheelFlip{};
    wheelFlip.type = SDL_EVENT_MOUSE_WHEEL;
    wheelFlip.wheel.windowID = winId;
    wheelFlip.wheel.x = 0.0f;
    wheelFlip.wheel.y = -1.0f;
    wheelFlip.wheel.direction = SDL_MOUSEWHEEL_FLIPPED;
    ImGui_ImplSDL3_ProcessEvent(&wheelFlip);

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 12");
    renderPanelContent();
    float sY_f12 = ImGui::GetScrollY();
    check_true(sY_f12 > sY_f11, "FLIPPED wheel scroll DOWN preserved SDL3 pre-flipped sign (no double-inversion)");
    std::cout << "[PASS] Frame 12: FLIPPED natural wheel scroll DOWN verified (no double-inversion)! ScrollY: " << sY_f12 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 13: Dual-axis noise filter (Issue #4559: tiny x drift e.g. 0.05f alongside vertical wheel)
    SDL_Event wheelDual{};
    wheelDual.type = SDL_EVENT_MOUSE_WHEEL;
    wheelDual.wheel.windowID = winId;
    wheelDual.wheel.x = 0.05f;
    wheelDual.wheel.y = -1.0f;
    wheelDual.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
    ImGui_ImplSDL3_ProcessEvent(&wheelDual);

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 13");
    renderPanelContent();
    float sY_f13 = ImGui::GetScrollY();
    check_true(sY_f13 > sY_f12, "Dual-axis input successfully scrolled vertically without horizontal locking");
    std::cout << "[PASS] Frame 13: Dual-axis noise filter (Issue #4559) verified! ScrollY: " << sY_f13 << " px." << std::endl;
    ImGui::End();
    ImGui::Render();

    // Frame 14: NaN resilience (Issue #7546: NaN wheel values safely neutralized to 0.0f)
    SDL_Event wheelNaN{};
    wheelNaN.type = SDL_EVENT_MOUSE_WHEEL;
    wheelNaN.wheel.windowID = winId;
    wheelNaN.wheel.x = std::numeric_limits<float>::quiet_NaN();
    wheelNaN.wheel.y = std::numeric_limits<float>::quiet_NaN();
    wheelNaN.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
    ImGui_ImplSDL3_ProcessEvent(&wheelNaN);

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f));
    ImGui::SetNextWindowSize(ImVec2(300.0f, 200.0f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 14");
    renderPanelContent();
    float sY_f14 = ImGui::GetScrollY();
    check_true(sY_f14 == sY_f13, "NaN event safely neutralized; scroll position preserved without corruption");
    std::cout << "[PASS] Frame 14: NaN resilience (#7546) verified! ScrollY: " << sY_f14 << " px." << std::endl;
    float font1x = ImGui::GetFontSize();
    ImGui::End();
    ImGui::Render();

    // Frame 15: Windows High-DPI UI Scaling (1.50x = 150% Display Scale)
    ImGuiStyle& style2 = ImGui::GetStyle();
    style2 = ImGuiStyle();
    style2.ScaleAllSizes(1.5f);
    style2.FontScaleDpi = 1.5f;

    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(10.0f * 1.5f, 10.0f * 1.5f));
    ImGui::SetNextWindowSize(ImVec2(300.0f * 1.5f, 200.0f * 1.5f));
    check_true(ImGui::Begin("BackendTestPanel", nullptr, panelFlags), "Begin frame 15 (1.5x DPI)");
    renderPanelContent();
    float font15x = ImGui::GetFontSize();
    check_true(std::abs(font15x - font1x * 1.5f) < 1.0f, "FontScaleDpi=1.5f scaled effective font size by 1.5x");
    std::cout << "[PASS] Frame 15: High-DPI UI scaling verified (1.0x font=" << font1x << "px -> 1.5x font=" << font15x << "px)." << std::endl;

    ImGui::End();
    ImGui::Render();

    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(ctx2);

    // -------------------------------------------------------------------------
    // Real GuiManager HDR Pipeline Recreation & Popup State Verification
    // -------------------------------------------------------------------------
    {
        uint32_t hwGpuCount = 0;
        VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        appInfo.apiVersion = VK_API_VERSION_1_4;
        VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        instInfo.pApplicationInfo = &appInfo;
        VkInstance probeInst = VK_NULL_HANDLE;
        if (vkCreateInstance(&instInfo, nullptr, &probeInst) == VK_SUCCESS) {
            uint32_t devCount = 0;
            vkEnumeratePhysicalDevices(probeInst, &devCount, nullptr);
            std::vector<VkPhysicalDevice> devs(devCount);
            vkEnumeratePhysicalDevices(probeInst, &devCount, devs.data());
            for (VkPhysicalDevice pd : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(pd, &props);
                if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && props.apiVersion >= VK_API_VERSION_1_4) {
                    ++hwGpuCount;
                }
            }
            vkDestroyInstance(probeInst, nullptr);
        }

        if (hwGpuCount > 0) {
            std::cout << "[TEST] Real GuiManager Vulkan 1.4 HDR Pipeline & State Transitions..." << std::endl;
            Config cfg;
            cfg.headless = true;
            cfg.validation_layers = true;
            cfg.gpu_index = (hwGpuCount >= 2) ? 1 : 0;

            VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "GuiManager Test");
            GuiManager guiMgr(
                sdlWin,
                vkCtx.getInstance(),
                vkCtx.getPhysicalDevice(),
                vkCtx.getDevice(),
                vkCtx.getGraphicsQueueFamily(),
                vkCtx.getGraphicsQueue(),
                VK_FORMAT_B8G8R8A8_UNORM,
                2, 2,
                HdrDisplayMode::SDR,
                200.0f
            );

            check_true(!guiMgr.needsPipelineUpdate(VK_FORMAT_B8G8R8A8_UNORM, HdrDisplayMode::SDR, 200.0f),
                       "GuiManager must not need pipeline update for matching SDR format/mode/nits");
            check_true(!guiMgr.needsPipelineUpdate(VK_FORMAT_B8G8R8A8_UNORM, HdrDisplayMode::SDR, 250.0f),
                       "GuiManager must ignore paper-white nits changes while in SDR mode");
            check_true(guiMgr.needsPipelineUpdate(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 200.0f),
                       "GuiManager must detect HDR10 PQ format/mode change");

            guiMgr.updateSwapchainFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 200.0f, 2);
            check_true(!guiMgr.needsPipelineUpdate(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 200.0f),
                       "GuiManager HDR10 PQ 200 nits pipeline recreation updated state cleanly");
            check_true(guiMgr.needsPipelineUpdate(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 250.0f),
                       "GuiManager must detect paper-white nits change in HDR mode");

            guiMgr.updateSwapchainFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 250.0f, 2);
            check_true(!guiMgr.needsPipelineUpdate(VK_FORMAT_A2B10G10R10_UNORM_PACK32, HdrDisplayMode::HDR10, 250.0f),
                       "GuiManager HDR10 PQ 250 nits pipeline recreation updated state cleanly");

            guiMgr.updateSwapchainFormat(VK_FORMAT_R16G16B16A16_SFLOAT, HdrDisplayMode::scRGB, 203.0f, 2);
            check_true(!guiMgr.needsPipelineUpdate(VK_FORMAT_R16G16B16A16_SFLOAT, HdrDisplayMode::scRGB, 203.0f),
                       "GuiManager scRGB Linear pipeline recreation updated state cleanly");

            check_true(!guiMgr.hasOpenPopupOrActiveItem(), "No popup open initially");
            check_true(!guiMgr.closeOpenPopupOrActiveItem(), "closeOpenPopupOrActiveItem returns false when idle");

            guiMgr.setInputSuppressed(true);
            guiMgr.newFrame();
            ImGuiIO& realIo = ImGui::GetIO();
            check_true(guiMgr.isInputSuppressed(), "GuiManager reports input suppressed");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NavEnableGamepad) == 0, "Real GuiManager clears NavEnableGamepad when suppressed");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) == 0, "Real GuiManager clears NavEnableKeyboard when suppressed");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NoMouse) != 0, "Real GuiManager sets NoMouse when suppressed");
            ImGui::EndFrame();

            guiMgr.setInputSuppressed(false);
            guiMgr.newFrame();
            check_true(!guiMgr.isInputSuppressed(), "GuiManager reports input restored");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NavEnableGamepad) != 0, "Real GuiManager restores NavEnableGamepad");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0, "Real GuiManager restores NavEnableKeyboard");
            check_true((realIo.ConfigFlags & ImGuiConfigFlags_NoMouse) == 0, "Real GuiManager clears NoMouse");
            ImGui::EndFrame();

            check_true(vkCtx.getValidationErrors() == 0, "Zero Vulkan validation errors during GuiManager HDR pipeline switches");
            std::cout << "[PASS] Real GuiManager HDR10 PQ & scRGB Linear pipeline recreation verified (0 validation errors)." << std::endl;
        }
    }

    SDL_DestroyWindow(sdlWin);
    SDL_Quit();

    std::cout << "==========================================================" << std::endl;
    std::cout << "[SUCCESS] ALL GUI MOUSE WHEEL & SCROLL TESTS PASSED!" << std::endl;
    std::cout << "==========================================================" << std::endl;
    return 0;
}
