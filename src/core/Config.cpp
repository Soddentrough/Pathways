#include "core/Config.hpp"
#include "core/Logger.hpp"
#include <algorithm>
#include <iostream>
#include <cstring>
#include <cctype>
#include <string_view>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace pathways {

namespace {

static inline std::string expandUserPath(const std::string& p) {
    if (p.size() >= 2 && p[0] == '~' && (p[1] == '/' || p[1] == '\\')) {
        const char* home = std::getenv("HOME");
#if defined(_WIN32)
        if (!home || !*home) home = std::getenv("USERPROFILE");
#endif
        if (home && *home) {
            return std::string(home) + p.substr(1);
        }
    }
    return p;
}

static inline void setEnvVar(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}
bool parseResolutionString(std::string_view str, uint32_t& outW, uint32_t& outH) {
    while (!str.empty() && (str.front() == ' ' || str.front() == '\t')) str.remove_prefix(1);
    while (!str.empty() && (str.back() == ' ' || str.back() == '\t')) str.remove_suffix(1);
    if (str.empty()) return false;

    std::string s;
    s.reserve(str.size());
    for (char c : str) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    if (s == "720" || s == "720p" || s == "hd") {
        outW = 1280; outH = 720;
        return true;
    }
    if (s == "800" || s == "800p" || s == "deck" || s == "steamdeck") {
        outW = 1280; outH = 800;
        return true;
    }
    if (s == "1080" || s == "1080p" || s == "fhd") {
        outW = 1920; outH = 1080;
        return true;
    }
    if (s == "1440" || s == "1440p" || s == "qhd" || s == "2k") {
        outW = 2560; outH = 1440;
        return true;
    }
    if (s == "4k" || s == "4kp" || s == "uhd" || s == "2160" || s == "2160p") {
        outW = 3840; outH = 2160;
        return true;
    }
    if (s == "5k" || s == "5kp" || s == "5k2k" || s == "uw5k") {
        outW = 5120; outH = 2160;
        return true;
    }
    if (s == "8k" || s == "8kp" || s == "4320" || s == "4320p") {
        outW = 7680; outH = 4320;
        return true;
    }
    if (s == "dualup") {
        outW = 1280; outH = 2048;
        return true;
    }
    if (s == "square" || s == "1:1") {
        outW = 1440; outH = 1440;
        return true;
    }
    if (s == "native") {
        outW = 0; outH = 0;
        return true;
    }

    size_t sep = s.find_first_of("x*,");
    if (sep != std::string::npos && sep > 0 && sep + 1 < s.size()) {
        try {
            unsigned long w = std::stoul(s.substr(0, sep));
            unsigned long h = std::stoul(s.substr(sep + 1));
            if (w > 0 && h > 0) {
                outW = static_cast<uint32_t>(w);
                outH = static_cast<uint32_t>(h);
                return true;
            }
        } catch (...) {
            return false;
        }
    }

    return false;
}

bool parseUpscaleRatioOrResolution(std::string_view val, float& outScale, uint32_t& outW, uint32_t& outH) {
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
    if (val.empty()) return false;

    std::string s;
    s.reserve(val.size());
    for (char c : val) s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    // Standard presets / ratios
    if (s == "native" || s == "1x" || s == "1:1") {
        outScale = 1.0f;
        outW = 0; outH = 0;
        return true;
    }
    if (s == "quality" || s == "q") {
        outScale = 1.0f / 1.5f; // 1.5x upscaling (e.g. 1440p -> 4K, 0.666667f)
        outW = 0; outH = 0;
        return true;
    }
    if (s == "balanced" || s == "bal") {
        outScale = 1.0f / 1.7f; // ~1.7x upscaling (~0.588235f)
        outW = 0; outH = 0;
        return true;
    }
    if (s == "performance" || s == "perf" || s == "p" || s == "2x") {
        outScale = 1.0f / 2.0f; // 2.0x upscaling (e.g. 1080p -> 4K, 0.5f)
        outW = 0; outH = 0;
        return true;
    }
    if (s == "ultra-performance" || s == "ultra_performance" || s == "ultra" || s == "up" || s == "3x" || s == "ultra performance") {
        outScale = 1.0f / 3.0f; // 3.0x upscaling (e.g. 720p -> 4K, 0.333333f)
        outW = 0; outH = 0;
        return true;
    }

    // Check for arbitrary resolution string (e.g. 1080p, 1440p, 720p, 1920x1080, 1280x720, etc.)
    uint32_t rw = 0, rh = 0;
    if (parseResolutionString(val, rw, rh) && rw > 0 && rh > 0) {
        outScale = 0.0f;
        outW = rw;
        outH = rh;
        return true;
    }

    // Check for arbitrary numeric float / ratio (e.g. 0.75, 0.5, 0.6667, 1.5, 2.0)
    try {
        size_t idx = 0;
        float scale = std::stof(std::string(val), &idx);
        if (idx > 0 && scale > 0.05f && scale <= 4.0f) {
            if (scale > 1.0f) {
                scale = 1.0f / scale;
            }
            outScale = scale;
            outW = 0; outH = 0;
            return true;
        }
    } catch (...) {}

    return false;
}

bool parseCutoffThreshold(std::string_view str, float& outThreshold) {
    while (!str.empty() && (str.front() == ' ' || str.front() == '\t')) str.remove_prefix(1);
    while (!str.empty() && (str.back() == ' ' || str.back() == '\t')) str.remove_suffix(1);
    if (str.empty()) return false;
    bool isPercent = false;
    if (str.back() == '%') {
        isPercent = true;
        str.remove_suffix(1);
        while (!str.empty() && (str.back() == ' ' || str.back() == '\t')) str.remove_suffix(1);
    }
    try {
        size_t idx = 0;
        float val = std::stof(std::string(str), &idx);
        if (idx == 0) return false;
        if (isPercent || val > 1.0f) {
            val /= 100.0f;
        }
        if (val < 0.0f) val = 0.0f;
        if (val > 1.0f) val = 1.0f;
        outThreshold = val;
        return true;
    } catch (...) {
        return false;
    }
}

bool applyScaler(Config& cfg, std::string_view algo, std::string_view param = {}) {
    std::string a;
    a.reserve(algo.size());
    for (char c : algo) a.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    if (a == "upways" || a == "upways-sr" || a == "upways_sr" || a == "upways4" || a == "kpn") {
        cfg.upscaler_mode = UpscalerMode::Upways;
        cfg.upways_superres = true;
        cfg.denoiser_mode = DenoiserMode::Upways;
        if (cfg.render_scale >= 1.0f && cfg.render_width == 0) cfg.render_scale = 0.5f; // Default Performance (2.0x / 1080p)
    } else if (a == "fsr" || a == "fsr3" || a == "fsr3.1" || a == "fsr4") {
        cfg.upscaler_mode = UpscalerMode::FSR;
        if (a == "fsr3" || a == "fsr3.1") cfg.fsr_version = FsrVersion::Fsr3;
        else if (a == "fsr4") cfg.fsr_version = FsrVersion::Fsr4;
        else cfg.fsr_version = FsrVersion::Auto;
        if (cfg.render_scale >= 1.0f && cfg.render_width == 0) cfg.render_scale = 0.6667f; // Default Quality (1.5x)
    } else if (a == "none" || a == "off" || a == "disable") {
        cfg.upscaler_mode = UpscalerMode::None;
        cfg.upways_superres = false;
        cfg.render_scale = 1.0f;
        cfg.render_width = 0;
        cfg.render_height = 0;
        return true;
    } else {
        throw std::runtime_error("Unsupported scaler mode '" + std::string(algo) + "'. Available: upways, fsr (fsr3, fsr4), none");
    }

    if (!param.empty()) {
        float scale = 0.0f;
        uint32_t rw = 0, rh = 0;
        if (parseUpscaleRatioOrResolution(param, scale, rw, rh)) {
            if (rw > 0 && rh > 0) {
                cfg.render_width = rw;
                cfg.render_height = rh;
                cfg.render_scale = 0.0f;
            } else {
                cfg.render_scale = scale;
                cfg.render_width = 0;
                cfg.render_height = 0;
                if (scale >= 0.999f) {
                    if (cfg.upscaler_mode == UpscalerMode::Upways) {
                        cfg.upways_superres = true;
                        cfg.render_scale = 1.0f;
                    } else {
                        cfg.upways_superres = false;
                    }
                } else if (cfg.upscaler_mode == UpscalerMode::Upways) {
                    cfg.upways_superres = true;
                }
            }
        } else {
            Logger::warn("Unknown scaler preset / resolution '{}'. Expected quality, balanced, performance, ultra, native, or resolution (e.g. 1080, 1440, 1920x1080)", param);
        }
    }
    return true;
}

std::vector<float> parseNumbers(std::string_view str) {
    std::vector<float> numbers;
    while (!str.empty() && (str.front() == ' ' || str.front() == '\t' || str.front() == '[' || str.front() == '(')) {
        str.remove_prefix(1);
    }
    while (!str.empty() && (str.back() == ' ' || str.back() == '\t' || str.back() == ']' || str.back() == ')')) {
        str.remove_suffix(1);
    }
    if (str.empty()) return numbers;

    std::string s(str);
    for (char& c : s) {
        if (c == ',' || c == ';' || c == '/' || c == '[' || c == ']' || c == '(' || c == ')') {
            c = ' ';
        }
    }

    size_t start = 0;
    while (start < s.size()) {
        while (start < s.size() && (s[start] == ' ' || s[start] == '\t')) ++start;
        if (start >= s.size()) break;
        size_t end = start;
        while (end < s.size() && s[end] != ' ' && s[end] != '\t') ++end;
        try {
            numbers.push_back(std::stof(s.substr(start, end - start)));
        } catch (...) {
            return {};
        }
        start = end;
    }
    return numbers;
}

bool parseVec3(std::string_view str, glm::vec3& outVec) {
    auto nums = parseNumbers(str);
    if (nums.size() == 3) {
        outVec = glm::vec3(nums[0], nums[1], nums[2]);
        return true;
    }
    return false;
}
} // namespace

bool Config::dgcExecSetRequested() {
    // Default policy: Multi-dispatch indirect is the default, fully standard, reliable path.
    // Vulkan compute Indirect Execution Sets (VkIndirectExecutionSetEXT) on Linux drivers (e.g. Mesa RADV)
    // currently suffer from dynamic compute pipeline switching defects (only initial pipeline executes,
    // dropping non-diffuse material queues). Require explicit opt-in via --dgc-execset or PATHWAYS_DGC_EXECSET=1.
    const char* execsetEnv = getenv("PATHWAYS_DGC_EXECSET");
    if (execsetEnv && execsetEnv[0] == '1') {
        return true;
    }
    return false;
}

void Config::printUsage(const char* progName) {
    std::cout << "Usage: " << progName << " [options]\n\n"
              << "General & Display:\n"
              << "  --headless              Run in headless offscreen mode (no window)\n"
              << "  --fullscreen            Run in fullscreen borderless windowed mode [default]\n"
              << "  --windowed              Run in windowed / non-fullscreen mode\n"
              << "  --exclusive-fullscreen  Acquire hardware exclusive display scanout (bypasses DWM; may interrupt HDMI/DP audio)\n"
              << "  --no-gui                Disable Dear ImGui HUD and control panel overlay\n"
              << "  --demo-cycle <sec>      Auto-cycle through all discovered scenes every N seconds (default: 0 = off)\n"
              << "  --demo-camera           Enable per-scene curated or geometry-aware demo camera (auto-discovers *_camera/*_flight.json)\n"
              << "  --demo-motion <mode>    Demo camera pacing: 'hold-glide' (Pure MC friendly [default]) or 'continuous'\n"
              << "  --demo-orbit [deg]      Override subject orbit arc in degrees (default: 45 deg; enables --demo-camera)\n"
              << "  --mini-hud              Show compact top-left FPS counter, model tag, and frame-time graph when UI is hidden [default: on]\n"
              << "  --no-mini-hud           Disable compact top-left Mini HUD when UI is hidden\n"
              << "  -r, --res <preset>      Resolution preset: 720p, deck (800p), 1080, 1440, 4k, 5k, 8k, dualup, square, or <W>x<H>\n"
              << "  --width <int>           Viewport width in pixels (default: native display, or 3840 in headless)\n"
              << "  --height <int>          Viewport height in pixels (default: native display, or 2160 in headless)\n"
              << "  --exposure <float>      Display exposure scale factor (default: 1.0)\n"
              << "  --no-hdr                Disable HDR display auto-negotiation (force SDR sRGB)\n"
              << "  --hdr-peak <float>      Display peak luminance in nits (default: 1000.0)\n"
              << "  --hdr-white <float>     Reference paper white luminance in nits (default: 200.0)\n"
              << "  --dump-frame <path.png> Save tonemapped frame to PNG (10/16-bit by default)\n"
              << "  --dump-8bit             Force 8-bit PNG dump instead of default 10/16-bit\n"
              << "  --dump-ui <path.png>    Save full window framebuffer with UI overlay to PNG\n"
              << "  --dump-hdr <path.exr>   Save linear HDR radiance buffer to OpenEXR\n"
              << "  --dump-stats <path.json> Export per-frame telemetry breakdown to JSON\n\n"
              << "Rendering & Path Tracing:\n"
              << "  --pipeline <type>       Path tracing pipeline: 'wavefront' (Wavefront Ray Queues & DGC [default])\n"
              << "  --spp <int>             Samples per pixel to accumulate (default: 1)\n"
              << "  --max-bounces <int>     Maximum ray bounces / depth (or --bounces, default: 4)\n"
              << "  --scene-bounces         Adopt scene metadata default max bounces if present [default: disabled]\n"
              << "  --no-scene-bounces      Disable adopting scene metadata default max bounces [default: enabled]\n"
              << "  --early-bounce-cutoff   Terminate remaining ray bounces when active rays fall below threshold [default: enabled]\n"
              << "  --no-early-bounce-cutoff Disable early bounce cutoff (force all bounces to completion)\n"
              << "  --early-bounce-threshold <val> Ray fraction threshold for early bounce cutoff (default: 0.5% / 0.005)\n"
              << "  --scene <target>        Scene to load: cornell-box [default], many-lights, cyber-city,\n"
              << "                          infinity-mirror, mineshaft, open-world, bvh-stress-churn, bvh-stress-sah,\n"
              << "                          <file.glb|.gltf|.usd*>, or <cooked_world_dir>\n"
              << "  --hdri <path>           Path to HDR/EXR environment map (supports ~/ expansion; defaults to grounded dome)\n"
              << "  --hdri-ground           Enable Ground-Projected HDRI dome floor + shadow catcher\n"
              << "  --no-hdri-ground        Disable Ground-Projected HDRI dome (infinite sphere backdrop)\n"
              << "  --keep-backdrop         Keep authored studio backdrop/cyclorama meshes when using --hdri-ground\n"
              << "  --hdri-rotation <deg>   Rotate HDRI environment horizontally in degrees (default: 0.0)\n"
              << "  --hdri-intensity <val>  HDRI environment intensity multiplier (default: 1.0)\n"
              << "  --hdri-height <m>       Ground-projected HDRI camera/tripod height in meters (0 = auto)\n"
              << "  --hdri-radius <m>       Ground-projected HDRI dome radius in meters (0 = auto)\n"
              << "  --hdri-shadow <0..1>    Ground shadow catcher strength (default: 1.0)\n"
              << "  --no-accumulation, --realtime  Disable progressive static frame accumulation (evaluate real-time noise)\n"
              << "  --accum-cutoff <int>    Max progressive accumulation frames before freeze (default: 2048, alias: --max-accum-frames)\n"
              << "  --no-indirect           Disable indirect illumination (direct-only path tracing, alias: --direct-only)\n"
              << "  --reference             Ground-truth mode: BSDF sampling only for hittable lights, NEE only for unhittable\n"
              << "                          (delta / NEE-only) lights; no clamps/ReSTIR/approximations, FP32 accumulation.\n"
              << "  --transparent-shadows   Fast (biased) mode: dielectric surfaces do not occlude shadow rays\n"
              << "  --seed <0-4095>         RNG stream offset for statistically independent runs (default: 0)\n"
              << "  --render-scale <float>  Continuous internal render scale factor (e.g. 0.6667 for 1.5x, 0.5 for 2.0x)\n"
              << "  --no-light-tree         Disable Hierarchical Light Tree importance sampling (fallback to flat Vose alias table)\n"
              << "  --nrc                   Enable Neural Radiance Caching (experimental) with Wave32 WMMA.\n"
              << "                            Uses an 8-level multi-resolution hash grid + 3-layer MLP with shadowed\n"
              << "                            Bellman self-training (docs/NRC.md) [default: disabled]\n"
              << "  --nrc-bounce <int>      Path bounce depth where NRC terminates tracing (default: 2)\n"
              << "  --nrc-train-ratio <float> Ratio of paths continuing to ground truth for training (default: 0.04)\n"
              << "  --caustics              Enable real-time forward ray-traced caustics [default: disabled]\n"
              << "  --caustic-photons <int> Number of caustic photons traced per frame (default: 1048576)\n"
              << "  --restir                Enable ReSTIR PT: unified spatiotemporal path-space reservoir resampling [default: disabled]\n"
              << "  --restir-m-cap <int>    ReSTIR PT temporal reuse M-cap (default: 60)\n"
              << "  --debug-view <name>     Reservoir debug overlay (requires --restir): restir-m | restir-w |\n"
              << "                          restir-light | restir-indirect-m | restir-indirect-w | restir-coverage | none\n"
              << "  --denoiser <mode>       Real-time denoiser: 'reblur' (Analytical 3-dispatch ReBLUR v2), 'upways' (Wave32 WMMA), 'rayregen' (FFX 1.2.1), or 'none' [default: none]\n"
              << "  --reblur                Shortcut to enable Analytical ReBLUR real-time denoiser\n"
              << "  --upways                Shortcut to enable Upways real-time denoiser\n"
              << "  --scaler <algo> [preset] Super-resolution upscaler: 'upways', 'fsr' ('fsr3'/'fsr4'), or 'none' [default: none]\n"
              << "  --upways-model <m>      Upways neural model: 'auto' [default], 'v6', 'v6-fp8', 'v6-int8', or 'deck-lite'\n"
              << "  --upways-precision <m>  Upways v6.3 GenSS-RT WMMA precision: 'auto' [default: FP8->INT8], 'fp8', 'int8' ('fp16' falls back to auto)\n"
              << "  --upways-band-halo <n>  mGPU Upways Band-Parallel LR halo rows per side (8..64, multiple of 4; default: 24)\n"
              << "  --upways-band-balance   Enable dynamic top/bottom band load balancing for mGPU Upways [default: enabled]\n"
              << "  --no-upways-band-balance Disable dynamic band load balancing (fixed 50/50 split)\n\n"
              << "Frame Pacing & Dynamic Governor:\n"
              << "  --target-fps <int>      Target frame rate limit (e.g. 30, 60, 90, 120, 240; 0 = uncapped [default])\n"
              << "  --target-frame-time <float> Target frame time budget in ms (default: 8.3)\n"
              << "  --adaptive-spp          Enable dynamic 3-axis sample rate governor to track target FPS\n"
              << "  --min-spp <int>         Minimum dynamic SPP floor (default: 1)\n"
              << "  --max-spp <int>         Maximum dynamic SPP ceiling (default: 16)\n"
              << "  --min-bounces <int>     Minimum dynamic bounce floor (default: 2)\n"
              << "  --max-dynamic-bounces <int> Maximum dynamic bounce ceiling (default: 8)\n\n"
              << "Multi-GPU Subsystem:\n"
              << "  --gpu <int>             Device index of primary GPU (default: 0)\n"
              << "  --mgpu                  Enable Multi-GPU mode (default: CheckerboardTile [50/50 balanced load])\n"
              << "  --mgpu-mode <mode>      Multi-GPU mode: 'tile' (Checkerboard [default]), 'sample' (Sample Parallel), 'auto', or 'off'\n"
              << "  --mgpu-transfer <mode>  Multi-GPU transfer mode: 'p2p' (Direct BAR via Linux DMA-BUF), 'host' (Zero-Copy Host Memory) [default: auto-detects Resizable BAR vs small-BAR fallback]\n"
              << "  --accum-format <fmt>    Accumulation & inter-GPU transfer precision: 'fp16' [default], 'fp32', or 'r11g11b10' (bandwidth-optimized packed float)\n"
              << "  --tile-size <int>       Tile size for tile mode: 16, 32, 64, or 128 (default: 64)\n"
              << "  --no-double-buffer      Disable double-buffering for inter-GPU shared host memory\n"
              << "  --visualize-split       Visualize real-time workload split between Dual GPUs (overlay)\n\n"
              << "Wavefront Architecture:\n"
              << "  --wavefront-sort <mode> Wavefront material sorting mode: 'auto' [default], 'dual' (D), 'none', or 'archetype' (A & B)\n"
              << "  --use-morton            Enable 2D Morton Z-curve mapping for wavefront classification (default: disabled / linear raster)\n"
              << "  --sec-sort <mode>       Secondary ray coherency mode: 'coherent-k8' (Xiang 2023, K=8) [default], 'direct'/'coherent' (K=4), 'directional'/'octant' (On-chip 8-bin Directional DGC), or 'none'\n"
              << "  --macro-blas            Merge static instance clusters into spatial Macro-BLASes (cuts 35-50% ray-box tests) [default: disabled, opt-in]\n"
              << "  --no-macro-blas         Disable Macro-BLAS merging (fine-grained TLAS prototype instancing) [default]\n"
              << "  --macro-blas-max-tris <N> Maximum geometry expansion budget for Macro-BLAS merging (default: 250000)\n"
              << "  --macro-blas-max-prop-tris <N> Maximum prototype triangle count to consider for merging (default: 800)\n"
              << "  --no-streamlined-secondary Disable streamlined secondary bounce shading (keep primary shading math on all bounces)\n"
              << "  --no-distance-clamping  Disable scene-scale intelligent secondary ray distance clamping\n"
              << "  --sec-max-dist <float>  Override maximum secondary ray distance in world units (default: 0 = auto)\n"
              << "  --indirect-clamp <float> Maximum indirect / secondary bounce radiance luminance (default: 35.0, 0 = disabled)\n"
              << "  --delta-unroll [N]      Enable inline rayQuery delta-chain unrolling for smooth dielectrics (default: enabled, N=6)\n"
              << "  --no-delta-unroll       Disable inline rayQuery delta-chain unrolling (pure Wavefront bounces)\n"
              << "  --no-dgc-preprocess     Disable explicit DGC preprocessing and unordered flags (fallback to baseline implicit DGC)\n"
              << "  --no-dgc-batch-preprocess Disable batched DGC preprocessing (fallback to sequential stop-and-wait preprocessing)\n"
              << "  --batches <int|auto>    Number of coarse 2D batches / tiles (default: auto, 1 = monolithic, alias: --macro-tiles)\n"
              << "  --macro-tiles <int|auto> Alias for --batches\n"
              << "  --batch-size <int|auto> Coarse batch pixel budget (e.g. 1000000, 2000000; default: auto)\n"
              << "  --batch-pixels <int>    Alias for --batch-size\n"
              << "  --dgc-execset           Force-enable DGC Execution Sets for material archetypes.\n"
              << "                            What it is: Uses VK_EXT_device_generated_commands Indirect Execution\n"
              << "                            Sets (VkIndirectExecutionSetEXT) to dynamically bind specialized\n"
              << "                            compute material pipelines on the GPU via indirect token streams\n"
              << "                            in a single vkCmdExecuteGeneratedCommandsEXT call.\n"
              << "                            Default: DISABLED (multi-dispatch indirect queues are the default\n"
              << "                            reliable path; avoids driver dynamic switching stalls on Mesa RADV).\n"
              << "  --no-dgc-execset        Disable DGC Execution Sets (force GPU multi-dispatch indirect queues) [default]\n\n"
              << "Asset Ingestion & Point Instancing:\n"
              << "  --instance-density <float> Scale factor for point instancing (default: 1.0, alias: --density)\n"
              << "  --cull-distance <float> Max camera distance in meters to cull instances (default: 0 = disabled, alias: --cull-dist)\n\n"
              << "Streaming World Options:\n"
              << "  --cook-world <dir>      Cook streaming world sectors & horizon cascades to .pwchunk/.pwmanifest\n"
              << "  --world-radius <int>    Sector streaming radius around camera [1..8] (default: 2 -> 5x5 sectors)\n"
              << "  --world-sector-size <m> Sector width/depth in meters [32..1000] (default: 160.0)\n"
              << "  --world-cascades <0..8> Cascaded horizon LOD rings (default: 6 -> ~25+ km draw distance, 0 = off)\n"
              << "  --world-vram-budget-mb <int> Optional soft streaming VRAM budget in MB (default: 0 = unlimited)\n"
              << "  --no-world-aerial       Disable physical Rayleigh/Mie aerial perspective in streaming worlds\n"
              << "  --no-world-stochastic-lod Disable 6-bit stochastic RT LOD cross-fade in streaming worlds\n"
              << "  --world-lod-error <px>  Target GPU Cluster-DAG screen-space error threshold in px (default: 1.0)\n"
              << "  --world-cluster-debug <0|1|2> Cluster visualization: 0=off, 1=DAG LOD levels, 2=cluster IDs\n"
              << "  --no-world-proxy-bvh    Disable Dual-TLAS Detail/Proxy BVH split in streaming worlds\n"
              << "  --no-world-cell-bvh     Disable Partitioned Spatial Cell Forest BLASes in streaming worlds\n"
              << "  --world-dynamic-swarm <N> Spawn N GPU-animated opaque pure-geometry instances per LOD 0 sector (default: 0)\n"
              << "  --world-deform-meshes <N> Spawn N unique GPU-deforming ALLOW_UPDATE BLAS meshes (0..512, default: 0)\n"
              << "  --world-deform-rebuild-cadence <K> Periodic full BLAS rebuild cadence for deforming meshes (0 = pure refit)\n"
              << "  --world-time <mode>     Open-world time-of-day preset: day (default) | dusk | night\n"
              << "  --world-lights <N>      Local lights per LOD 0 sector (0..128; auto: 0 in day, 8 in dusk/night)\n"
              << "  --bvh-blas-policy <p>   Static BLAS build preference: fast-trace (H-PLOC, default) | fast-build (LBVH)\n"
              << "  --bvh-tlas-policy <p>   TLAS build preference: auto (scale-aware, default) | fast-trace (H-PLOC) | fast-build (LBVH)\n"
              << "  --bvh-tlas-fast-build-threshold <N> Auto TLAS switch threshold in instance capacity (default: 65536)\n"
              << "  --bvh-force-tlas-rebuild Force per-frame streaming TLAS rebuild for steady-state profiling\n\n"
              << "Camera & Navigation:\n"
              << "  --adaptive-speed        Enable distance-adaptive camera speed (smooth approach) [default: enabled]\n"
              << "  --no-adaptive-speed     Disable distance-adaptive camera speed (constant velocity)\n"
              << "  --camera-motion         Simulate continuous camera motion\n"
              << "  --camera-path <file>    Follow space/time camera trajectory JSON (waypoints/Catmull-Rom/Bezier)\n"
              << "  --camera-path-loop      Loop camera trajectory continuously\n"
              << "  --camera-path-speed <float> Speed multiplier for camera path playback (default: 1.0)\n"
              << "  --camera-path-time <sec> Freeze the camera path at time <sec> (static pose; reference renders)\n"
              << "  --animate               Enable dynamic scene object animations [default: enabled]\n"
              << "  --no-animate            Disable scene object animations (freeze pose)\n"
              << "  --anim-speed <float>    Animation playback speed multiplier (default: 1.0)\n"
              << "  --gamepad-deadzone <float> Analog stick deadzone threshold [0.01 - 0.50] (default: 0.15)\n"
              << "  --gamepad-sensitivity <float> Analog look sensitivity multiplier [0.1 - 5.0] (default: 1.0)\n"
              << "  --gamepad-invert-y      Invert vertical look axis for gamepad\n"
              << "  --no-gamepad-invert-y   Do not invert vertical look axis for gamepad (default)\n"
              << "  --camera <px,py,pz,tx,ty,tz[,fov]> Set camera position, target look-at, and optional FOV\n"
              << "  --camera-pos <x,y,z>    Set camera position (or --cam-pos, space or comma separated)\n"
              << "  --camera-target <x,y,z> Set camera target look-at point (or --cam-target)\n"
              << "  --camera-up <x,y,z>     Set camera world up vector (default: 0,1,0)\n"
              << "  --camera-fov <degrees>  Set camera vertical field of view in degrees (or --fov)\n"
              << "  --demo [sec]            Shorthand for --fullscreen --no-gui --mini-hud --demo-cycle <sec> --demo-camera (default: 20s)\n"
              << "  --demo-camera           Use per-scene authored or geometry-aware animated demo camera\n"
              << "  --demo-motion <mode>    Demo camera pacing: continuous (default) | hold-glide\n"
              << "  --demo-orbit [deg]      Override standalone object orbit arc angle in degrees (enables --demo-camera)\n"
              << "  --demo-cycle <sec>      Automatically cycle through all discovered scenes every N seconds\n"
              << "  --mini-hud              Show compact top-left FPS counter, model tag, and frame time graph when UI is hidden [default: on]\n"
              << "  --no-mini-hud           Disable compact top-left Mini HUD when UI is hidden\n\n"
              << "Benchmarking & Diagnostics:\n"
              << "  --benchmark             Enable per-frame latency logging and verification\n"
              << "  --frames <int>          Number of frames to execute (default: 0 = infinite, 1 in headless)\n"
              << "  --warmup-frames <int>   Initial frames to exclude from benchmark stats (default: 0)\n"
              << "  --log-interval <float>  Console frame stats log interval in seconds (default: 0 = disabled)\n"
              << "  --inline-shadows        Enable hybrid inline hardware shadow queries on primary bounce (default: enabled)\n"
              << "  --no-inline-shadows     Enforce detached shadow queue evaluation\n"
              << "  --diagnostic-half-tiles Benchmark diagnostic: trace only even 64x64 checkerboard tiles on single GPU\n"
              << "  --test-scene-switching  Run headless dynamic scene switching verification test\n"
              << "  --no-validation         Disable Vulkan validation layers\n"
              << "  --debug                 Enable verbose debug logging\n"
              << "  -h, --help              Show this help message\n";
}

Config Config::parse(int argc, char* argv[]) {
    Config cfg;

    bool fullscreen_explicit = false;
    bool frame_time_explicit = false;
    bool gui_explicit = false;
    bool mini_hud_explicit = false;
    bool demo_cycle_explicit = false;
    bool demo_camera_explicit = false;
    bool demo_preset = false;
    float demo_preset_cycle = 20.0f;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--headless") {
            cfg.headless = true;
            continue;
        }
        if (arg == "--fullscreen") {
            cfg.fullscreen = true;
            fullscreen_explicit = true;
            continue;
        }
        if (arg == "--exclusive-fullscreen") {
            cfg.exclusive_fullscreen = true;
            cfg.fullscreen = true;
            fullscreen_explicit = true;
            continue;
        }
        if (arg == "--windowed" || arg == "--no-fullscreen") {
            cfg.fullscreen = false;
            fullscreen_explicit = true;
            continue;
        }
        if (arg == "--no-gui" || arg == "--disable-gui" || arg == "--no-ui" || arg == "--no-overlay") {
            cfg.enable_gui = false;
            gui_explicit = true;
            continue;
        }
        if (arg == "--gui" || arg == "--enable-gui") {
            cfg.enable_gui = true;
            gui_explicit = true;
            continue;
        }
        if ((arg == "-r" || arg == "--res" || arg == "--resolution") && i + 1 < argc) {
            std::string val = argv[++i];
            uint32_t rw = 0, rh = 0;
            if (parseResolutionString(val, rw, rh)) {
                if (rw == 0 && rh == 0) {
                    cfg.custom_resolution = false;
                } else {
                    cfg.width = rw;
                    cfg.height = rh;
                    cfg.custom_resolution = true;
                }
            } else {
                Logger::warn("Unknown resolution preset '{}'. Expected 1080, 1440, 4k, 5k, 8k, dualup, square, or <W>x<H>.", val);
            }
            continue;
        }
        if (arg.starts_with("--res=") || arg.starts_with("--resolution=") || arg.starts_with("-r=")) {
            size_t eq = arg.find('=');
            std::string val = arg.substr(eq + 1);
            uint32_t rw = 0, rh = 0;
            if (parseResolutionString(val, rw, rh)) {
                if (rw == 0 && rh == 0) {
                    cfg.custom_resolution = false;
                } else {
                    cfg.width = rw;
                    cfg.height = rh;
                    cfg.custom_resolution = true;
                }
            } else {
                Logger::warn("Unknown resolution preset '{}'. Expected 1080, 1440, 4k, 5k, 8k, dualup, square, or <W>x<H>.", val);
            }
            continue;
        }
        if (arg == "--width" && i + 1 < argc) {
            cfg.width = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.custom_resolution = true;
            continue;
        }
        if (arg == "--height" && i + 1 < argc) {
            cfg.height = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.custom_resolution = true;
            continue;
        }
        if (arg == "--spp" && i + 1 < argc) {
            cfg.spp = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--spp=")) {
            cfg.spp = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if ((arg == "--max-bounces" || arg == "--bounces") && i + 1 < argc) {
            cfg.max_bounces = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.custom_bounces = true;
            continue;
        }
        if (arg.starts_with("--max-bounces=")) {
            cfg.max_bounces = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            cfg.custom_bounces = true;
            continue;
        }
        if (arg.starts_with("--bounces=")) {
            cfg.max_bounces = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            cfg.custom_bounces = true;
            continue;
        }
        if (arg == "--scene-bounces") {
            cfg.adopt_scene_bounces = true;
            continue;
        }
        if (arg == "--no-scene-bounces") {
            cfg.adopt_scene_bounces = false;
            continue;
        }
        if (arg == "--early-bounce-cutoff") {
            cfg.early_bounce_cutoff = true;
            continue;
        }
        if (arg == "--no-early-bounce-cutoff" || arg == "--disable-early-bounce-cutoff") {
            cfg.early_bounce_cutoff = false;
            continue;
        }
        if ((arg == "--early-bounce-threshold" || arg == "--early-bounce-cutoff-threshold") && i + 1 < argc) {
            float thresh = 0.005f;
            if (parseCutoffThreshold(argv[++i], thresh)) {
                cfg.early_bounce_cutoff_threshold = thresh;
            } else {
                Logger::warn("Invalid cutoff threshold '{}'. Expected decimal (e.g. 0.005) or percentage (e.g. 0.5%).", argv[i]);
            }
            continue;
        }
        if (arg.starts_with("--early-bounce-threshold=") || arg.starts_with("--early-bounce-cutoff-threshold=")) {
            std::string_view val = std::string_view(arg).substr(arg.find('=') + 1);
            float thresh = 0.005f;
            if (parseCutoffThreshold(val, thresh)) {
                cfg.early_bounce_cutoff_threshold = thresh;
            } else {
                Logger::warn("Invalid cutoff threshold '{}'. Expected decimal (e.g. 0.005) or percentage (e.g. 0.5%).", val);
            }
            continue;
        }
        if ((arg == "--frames" || arg == "--frame-limit") && i + 1 < argc) {
            cfg.frame_limit = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--warmup-frames" && i + 1 < argc) {
            cfg.warmup_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--exposure" && i + 1 < argc) {
            cfg.exposure = std::stof(argv[++i]);
            continue;
        }
        if (arg == "--scene" && i + 1 < argc) {
            cfg.scene_path = argv[++i];
            continue;
        }
        if (arg == "--hdri" && i + 1 < argc) {
            cfg.hdri_path = expandUserPath(argv[++i]);
            cfg.custom_hdri = true;
            continue;
        }
        if (arg == "--hdri-ground") {
            cfg.hdri_ground_projection = true;
            cfg.hdri_ground_explicit = true;
            continue;
        }
        if (arg == "--no-hdri-ground") {
            cfg.hdri_ground_projection = false;
            cfg.hdri_ground_explicit = true;
            continue;
        }
        if (arg == "--keep-backdrop") {
            cfg.hdri_strip_backdrop = false;
            cfg.hdri_keep_backdrop_explicit = true;
            continue;
        }
        if (arg == "--hdri-rotation" && i + 1 < argc) {
            cfg.hdri_rotation_deg = std::stof(argv[++i]);
            continue;
        }
        if (arg == "--hdri-intensity" && i + 1 < argc) {
            cfg.hdri_intensity = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg == "--hdri-height" && i + 1 < argc) {
            cfg.hdri_dome_height = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg == "--hdri-radius" && i + 1 < argc) {
            cfg.hdri_dome_radius = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg == "--hdri-shadow" && i + 1 < argc) {
            cfg.hdri_shadow_strength = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
            continue;
        }
        if (arg == "--dump-frame" && i + 1 < argc) {
            cfg.dump_frame_path = argv[++i];
            continue;
        }
        if (arg == "--dump-8bit" || arg == "--png-8bit") {
            cfg.dump_8bit_png = true;
            continue;
        }
        if (arg == "--dump-ui" && i + 1 < argc) {
            cfg.dump_ui_path = argv[++i];
            continue;
        }
        if (arg == "--dump-hdr" && i + 1 < argc) {
            cfg.dump_hdr_path = argv[++i];
            continue;
        }
        if (arg == "--dump-stats" && i + 1 < argc) {
            cfg.dump_stats_path = argv[++i];
            continue;
        }
        if ((arg == "--capture-training-data" || arg == "--capture-training-data-dir" || arg == "--capture-data") && i + 1 < argc) {
            cfg.capture_training_data_dir = argv[++i];
            continue;
        }
        if (arg == "--capture-frames" && i + 1 < argc) {
            cfg.capture_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--capture-input-spp" && i + 1 < argc) {
            cfg.capture_input_spp = std::max(1u, static_cast<uint32_t>(std::stoul(argv[++i])));
            continue;
        }
        if (arg.starts_with("--capture-input-spp=")) {
            cfg.capture_input_spp = std::max(1u, static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1))));
            continue;
        }
        if (arg == "--capture-reference-spp" && i + 1 < argc) {
            cfg.capture_reference_spp = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--capture-channels" && i + 1 < argc) {
            cfg.capture_channels = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.capture_normals = (cfg.capture_channels >= 19);
            continue;
        }
        if (arg == "--no-capture-normals") {
            cfg.capture_normals = false;
            cfg.capture_channels = 16;
            continue;
        }
        if (arg == "--capture-camera-mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
            if (mode == "static") cfg.capture_camera_mode = CaptureCameraMode::Static;
            else if (mode == "rotate" || mode == "rotation" || mode == "pan") cfg.capture_camera_mode = CaptureCameraMode::Rotate;
            else if (mode == "translate" || mode == "translation" || mode == "dolly") cfg.capture_camera_mode = CaptureCameraMode::Translate;
            else if (mode == "orbit") cfg.capture_camera_mode = CaptureCameraMode::Orbit;
            else cfg.capture_camera_mode = CaptureCameraMode::Gaming;
            continue;
        }
        if (arg == "--capture-halton-length" && i + 1 < argc) {
            cfg.capture_halton_length = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if ((arg == "--capture-input-res" || arg == "--input-res") && i + 1 < argc) {
            std::string resStr = argv[++i];
            auto xPos = resStr.find('x');
            if (xPos != std::string::npos) {
                cfg.capture_input_width = static_cast<uint32_t>(std::stoul(resStr.substr(0, xPos)));
                cfg.capture_input_height = static_cast<uint32_t>(std::stoul(resStr.substr(xPos + 1)));
            } else if (resStr == "540" || resStr == "540p") {
                cfg.capture_input_width = 960; cfg.capture_input_height = 540;
            } else if (resStr == "720" || resStr == "720p") {
                cfg.capture_input_width = 1280; cfg.capture_input_height = 720;
            } else if (resStr == "1080" || resStr == "1080p") {
                cfg.capture_input_width = 1920; cfg.capture_input_height = 1080;
            } else if (resStr == "1440" || resStr == "1440p") {
                cfg.capture_input_width = 2560; cfg.capture_input_height = 1440;
            } else if (resStr == "4k" || resStr == "2160" || resStr == "2160p") {
                cfg.capture_input_width = 3840; cfg.capture_input_height = 2160;
            }
            continue;
        }
        if ((arg == "--capture-ref-res" || arg == "--ref-res") && i + 1 < argc) {
            std::string resStr = argv[++i];
            auto xPos = resStr.find('x');
            if (xPos != std::string::npos) {
                cfg.capture_ref_width = static_cast<uint32_t>(std::stoul(resStr.substr(0, xPos)));
                cfg.capture_ref_height = static_cast<uint32_t>(std::stoul(resStr.substr(xPos + 1)));
            } else if (resStr == "1080" || resStr == "1080p") {
                cfg.capture_ref_width = 1920; cfg.capture_ref_height = 1080;
            } else if (resStr == "1440" || resStr == "1440p") {
                cfg.capture_ref_width = 2560; cfg.capture_ref_height = 1440;
            } else if (resStr == "4k" || resStr == "2160" || resStr == "2160p") {
                cfg.capture_ref_width = 3840; cfg.capture_ref_height = 2160;
            }
            continue;
        }
        if (arg == "--gpu" && i + 1 < argc) {
            cfg.gpu_index = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--mgpu") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string mode = argv[++i];
                if (mode == "off" || mode == "none") cfg.mgpu_mode = MultiGpuMode::Off;
                else if (mode == "interleave" || mode == "interleaved" || mode == "scanline" || mode == "line") {
                    Logger::info("Interleaved scanline mode deprecated; defaulting to CheckerboardTile.");
                    cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                    cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
                }
                else if (mode == "tile" || mode == "split" || mode == "checkerboard") {
                    cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                    cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
                }
                else if (mode == "sample" || mode == "sample_parallel") {
                    cfg.mgpu_mode = MultiGpuMode::SampleParallel;
                    cfg.mgpu_upscale_mode = MgpuUpscaleMode::SampleBlend;
                }
                else if (mode == "auto") cfg.mgpu_mode = MultiGpuMode::Auto;
                else cfg.mgpu_mode = MultiGpuMode::Off;
            } else {
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
            }
            continue;
        }
        if (arg.starts_with("--mgpu=")) {
            std::string mode = arg.substr(7);
            if (mode == "off" || mode == "none") cfg.mgpu_mode = MultiGpuMode::Off;
            else if (mode == "interleave" || mode == "interleaved" || mode == "scanline" || mode == "line") {
                Logger::info("Interleaved scanline mode deprecated; defaulting to CheckerboardTile.");
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
            }
            else if (mode == "tile" || mode == "split" || mode == "checkerboard") {
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
            }
            else if (mode == "sample" || mode == "sample_parallel") {
                cfg.mgpu_mode = MultiGpuMode::SampleParallel;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::SampleBlend;
            }
            else if (mode == "auto") cfg.mgpu_mode = MultiGpuMode::Auto;
            else cfg.mgpu_mode = MultiGpuMode::Off;
            continue;
        }
        if (arg == "--mgpu-mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            if (mode == "off" || mode == "none") cfg.mgpu_mode = MultiGpuMode::Off;
            else if (mode == "interleave" || mode == "interleaved" || mode == "scanline" || mode == "line") {
                Logger::info("Interleaved scanline mode deprecated; defaulting to CheckerboardTile.");
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
            }
            else if (mode == "tile" || mode == "split" || mode == "checkerboard") {
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
            }
            else if (mode == "sample" || mode == "sample_parallel") {
                cfg.mgpu_mode = MultiGpuMode::SampleParallel;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::SampleBlend;
            }
            else if (mode == "auto") cfg.mgpu_mode = MultiGpuMode::Auto;
            else cfg.mgpu_mode = MultiGpuMode::Off;
            continue;
        }
        if (arg.starts_with("--mgpu-mode=")) {
            std::string mode = arg.substr(12);
            if (mode == "off" || mode == "none") cfg.mgpu_mode = MultiGpuMode::Off;
            else if (mode == "interleave" || mode == "interleaved" || mode == "scanline" || mode == "line") {
                Logger::info("Interleaved scanline mode deprecated; defaulting to CheckerboardTile.");
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
            }
            else if (mode == "tile" || mode == "split" || mode == "checkerboard") {
                cfg.mgpu_mode = MultiGpuMode::CheckerboardTile;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::PostMerge;
            }
            else if (mode == "sample" || mode == "sample_parallel") {
                cfg.mgpu_mode = MultiGpuMode::SampleParallel;
                cfg.mgpu_upscale_mode = MgpuUpscaleMode::SampleBlend;
            }
            else if (mode == "auto") cfg.mgpu_mode = MultiGpuMode::Auto;
            else cfg.mgpu_mode = MultiGpuMode::Off;
            continue;
        }
        if (arg == "--mgpu-transfer" && i + 1 < argc) {
            std::string tmode = argv[++i];
            cfg.mgpu_transfer_explicit = true;
            if (tmode == "p2p" || tmode == "bar" || tmode == "dma-buf" || tmode == "dmabuf") {
                cfg.mgpu_transfer_mode = Config::MgpuTransferMode::P2P;
            } else if (tmode == "staging" || tmode == "cpu") {
                throw std::runtime_error("CPU staging transfer mode has been eliminated under Vulkan 1.4 baseline. Slower workarounds are not supported.");
            } else {
                cfg.mgpu_transfer_mode = Config::MgpuTransferMode::Host;
            }
            continue;
        }
        if (arg.starts_with("--mgpu-transfer=")) {
            std::string tmode = arg.substr(16);
            cfg.mgpu_transfer_explicit = true;
            if (tmode == "p2p" || tmode == "bar" || tmode == "dma-buf" || tmode == "dmabuf") {
                cfg.mgpu_transfer_mode = Config::MgpuTransferMode::P2P;
            } else if (tmode == "staging" || tmode == "cpu") {
                throw std::runtime_error("CPU staging transfer mode has been eliminated under Vulkan 1.4 baseline. Slower workarounds are not supported.");
            } else {
                cfg.mgpu_transfer_mode = Config::MgpuTransferMode::Host;
            }
            continue;
        }
        if ((arg == "--macro-tile" || arg == "--macro-tile-size") && i + 1 < argc) {
            cfg.macro_tile_size = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--macro-tile=") || arg.starts_with("--macro-tile-size=")) {
            cfg.macro_tile_size = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if ((arg == "--batches" || arg == "--macro-tiles") && i + 1 < argc) {
            std::string val = argv[++i];
            if (val == "auto") {
                cfg.batch_count = 0;
            } else {
                cfg.batch_count = static_cast<uint32_t>(std::stoul(val));
            }
            continue;
        }
        if (arg.starts_with("--batches=") || arg.starts_with("--macro-tiles=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            if (val == "auto") {
                cfg.batch_count = 0;
            } else {
                cfg.batch_count = static_cast<uint32_t>(std::stoul(val));
            }
            continue;
        }
        if ((arg == "--batch-size" || arg == "--batch-pixels") && i + 1 < argc) {
            std::string val = argv[++i];
            if (val == "auto") {
                cfg.batch_pixels = 0;
            } else {
                cfg.batch_pixels = static_cast<uint32_t>(std::stoul(val));
            }
            continue;
        }
        if (arg.starts_with("--batch-size=") || arg.starts_with("--batch-pixels=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            if (val == "auto") {
                cfg.batch_pixels = 0;
            } else {
                cfg.batch_pixels = static_cast<uint32_t>(std::stoul(val));
            }
            continue;
        }
        if (arg == "--denoiser" && i + 1 < argc) {
            std::string mode = argv[++i];
            std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
            if (mode == "reblur" || mode == "analytical") {
                if (cfg.upscaler_mode != UpscalerMode::Upways) {
                    cfg.upways_superres = false;
                }
                cfg.denoiser_mode = DenoiserMode::Reblur;
            } else if (mode == "upways") {
                if (cfg.upscaler_mode != UpscalerMode::Upways) {
                    cfg.upways_superres = false;
                }
                cfg.denoiser_mode = DenoiserMode::Upways;
            } else if (mode == "upways_sr" || mode == "upways-sr" || mode == "upways_2x") {
                cfg.upscaler_mode = UpscalerMode::Upways;
                cfg.upways_superres = true;
                cfg.denoiser_mode = DenoiserMode::Upways;
                if (cfg.render_scale >= 1.0f && cfg.render_width == 0) cfg.render_scale = 0.5f;
            } else if (mode == "ffx" || mode == "fsr" || mode == "fsr-rr" || mode == "ffx-rr" || mode == "rayregen" || mode == "ray-regeneration" || mode == "ray_regeneration") {
                cfg.denoiser_mode = DenoiserMode::FfxRayRegeneration;
            } else if (mode == "none" || mode == "off") {
                cfg.denoiser_mode = DenoiserMode::None;
            } else {
                throw std::runtime_error("Unsupported denoiser mode '" + mode + "'. Expected reblur, upways, rayregen, or none.");
            }
            continue;
        }
        if (arg.starts_with("--denoiser=")) {
            std::string mode = arg.substr(arg.find('=') + 1);
            std::transform(mode.begin(), mode.end(), mode.begin(), ::tolower);
            if (mode == "reblur" || mode == "analytical") {
                if (cfg.upscaler_mode != UpscalerMode::Upways) {
                    cfg.upways_superres = false;
                }
                cfg.denoiser_mode = DenoiserMode::Reblur;
            } else if (mode == "upways") {
                if (cfg.upscaler_mode != UpscalerMode::Upways) {
                    cfg.upways_superres = false;
                }
                cfg.denoiser_mode = DenoiserMode::Upways;
            } else if (mode == "upways_sr" || mode == "upways-sr" || mode == "upways_2x") {
                cfg.upscaler_mode = UpscalerMode::Upways;
                cfg.upways_superres = true;
                cfg.denoiser_mode = DenoiserMode::Upways;
                if (cfg.render_scale >= 1.0f && cfg.render_width == 0) cfg.render_scale = 0.5f;
            } else if (mode == "ffx" || mode == "fsr" || mode == "fsr-rr" || mode == "ffx-rr" || mode == "rayregen" || mode == "ray-regeneration" || mode == "ray_regeneration") {
                cfg.denoiser_mode = DenoiserMode::FfxRayRegeneration;
            } else if (mode == "none" || mode == "off") {
                cfg.denoiser_mode = DenoiserMode::None;
            } else {
                throw std::runtime_error("Unsupported denoiser mode '" + mode + "'. Expected reblur, upways, rayregen, or none.");
            }
            continue;
        }
        // Consolidated Scaler / Upscaler CLI flag:
        //   --scaler <upways|fsr|none> [preset|WxH]
        // Examples:
        //   --res 4k --scaler upways quality
        //   --res 4k --scaler fsr quality
        //   --res 4k --scaler upways 1080
        //   --res 4k --scaler fsr 1080
        if ((arg == "--scaler" || arg == "--upscaler") && i + 1 < argc) {
            std::string algo = argv[++i];
            std::string param;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                std::string testParam = argv[i + 1];
                if (testParam == "ultra" && i + 2 < argc && std::string_view(argv[i + 2]) == "performance") {
                    testParam = "ultra-performance";
                    i++;
                }
                float dummyScale = 0.0f;
                uint32_t dummyW = 0, dummyH = 0;
                if (parseUpscaleRatioOrResolution(testParam, dummyScale, dummyW, dummyH)) {
                    param = testParam;
                    ++i;
                }
            }
            applyScaler(cfg, algo, param);
            continue;
        }
        if (arg.starts_with("--scaler=") || arg.starts_with("--upscaler=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            std::string algo, param;
            size_t sep = val.find_first_of(",: =");
            if (sep != std::string::npos) {
                algo = val.substr(0, sep);
                param = val.substr(sep + 1);
            } else {
                algo = val;
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    std::string testParam = argv[i + 1];
                    float dummyScale = 0.0f;
                    uint32_t dummyW = 0, dummyH = 0;
                    if (parseUpscaleRatioOrResolution(testParam, dummyScale, dummyW, dummyH)) {
                        param = testParam;
                        ++i;
                    }
                }
            }
            applyScaler(cfg, algo, param);
            continue;
        }

        // Preset ratio / internal resolution override:
        if ((arg == "--preset" || arg == "--upscaler-preset" || arg == "--scale-preset" || arg == "--upscaler-quality") && i + 1 < argc) {
            std::string param = argv[++i];
            if (param == "ultra" && i + 1 < argc && std::string_view(argv[i + 1]) == "performance") {
                param = "ultra-performance";
                i++;
            }
            float scale = 0.0f;
            uint32_t rw = 0, rh = 0;
            if (parseUpscaleRatioOrResolution(param, scale, rw, rh)) {
                if (rw > 0 && rh > 0) {
                    cfg.render_width = rw;
                    cfg.render_height = rh;
                    cfg.render_scale = 0.0f;
                } else {
                    cfg.render_scale = scale;
                    cfg.render_width = 0;
                    cfg.render_height = 0;
                }
            }
            continue;
        }

        // Standalone shortcuts:
        if (arg == "--reblur") {
            cfg.denoiser_mode = DenoiserMode::Reblur;
            continue;
        }
        if (arg == "--upways") {
            cfg.denoiser_mode = DenoiserMode::Upways;
            continue;
        }
        if (arg == "--upways-heuristic") {
            cfg.upways_heuristic_fallback = true;
            continue;
        }
        if (arg == "--ray-regeneration" || arg == "--ffx-denoiser" || arg == "--fsr-ray-regeneration" || arg == "--ffx-rr") {
            cfg.denoiser_mode = DenoiserMode::FfxRayRegeneration;
            continue;
        }
        if (arg == "--upways-sr" || arg == "--upways-superres") {
            applyScaler(cfg, "upways");
            continue;
        }
        if (arg == "--fsr") {
            applyScaler(cfg, "fsr");
            continue;
        }
        if (arg == "--fsr3" || arg == "--fsr3.1") {
            applyScaler(cfg, "fsr3");
            continue;
        }
        if (arg == "--fsr4") {
            applyScaler(cfg, "fsr4");
            continue;
        }
        if (arg == "--fsr-version" && i + 1 < argc) {
            std::string v = argv[++i];
            std::transform(v.begin(), v.end(), v.begin(), ::tolower);
            if (v == "3" || v == "3.1" || v == "fsr3") cfg.fsr_version = FsrVersion::Fsr3;
            else if (v == "4" || v == "4.1" || v == "fsr4") cfg.fsr_version = FsrVersion::Fsr4;
            else cfg.fsr_version = FsrVersion::Auto;
            continue;
        }
        if (arg.starts_with("--fsr-version=")) {
            std::string v = arg.substr(arg.find('=') + 1);
            std::transform(v.begin(), v.end(), v.begin(), ::tolower);
            if (v == "3" || v == "3.1" || v == "fsr3") cfg.fsr_version = FsrVersion::Fsr3;
            else if (v == "4" || v == "4.1" || v == "fsr4") cfg.fsr_version = FsrVersion::Fsr4;
            else cfg.fsr_version = FsrVersion::Auto;
            continue;
        }
        if (arg == "--upscaler-sharpening") {
            cfg.upscaler_sharpening = true;
            if (cfg.upscaler_sharpness <= 0.0f) {
                cfg.upscaler_sharpness = 0.5f;
            }
            continue;
        }
        if (arg == "--upscaler-sharpness" && i + 1 < argc) {
            cfg.upscaler_sharpness = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
            cfg.upscaler_sharpening = (cfg.upscaler_sharpness > 0.0f);
            continue;
        }
        if (arg.starts_with("--upscaler-sharpness=")) {
            cfg.upscaler_sharpness = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.0f, 1.0f);
            cfg.upscaler_sharpening = (cfg.upscaler_sharpness > 0.0f);
            continue;
        }
        if (arg == "--upways-weights" && i + 1 < argc) {
            cfg.upways_weights_path = argv[++i];
            continue;
        }
        if (arg.starts_with("--upways-weights=")) {
            cfg.upways_weights_path = arg.substr(arg.find('=') + 1);
            continue;
        }
        auto parseUpwaysPrecision = [](const std::string& raw) -> UpwaysPrecision {
            std::string v = raw;
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (v == "fp8") return UpwaysPrecision::Fp8;
            if (v == "int8") return UpwaysPrecision::Int8;
            if (v == "fp16") return UpwaysPrecision::Fp16;
            return UpwaysPrecision::Auto;
        };
        if (arg == "--upways-precision" && i + 1 < argc) {
            cfg.upways_precision = parseUpwaysPrecision(argv[++i]);
            continue;
        }
        if (arg.starts_with("--upways-precision=")) {
            cfg.upways_precision = parseUpwaysPrecision(arg.substr(arg.find('=') + 1));
            continue;
        }
        auto applyUpwaysModelArg = [&](const std::string& raw) {
            std::string v = raw;
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (v == "v6" || v == "v6.3" || v == "v6.4" || v == "genss") {
                cfg.upways_model = UpwaysModel::V6;
            } else if (v == "v6-fp8" || v == "v6_fp8" || v == "fp8") {
                cfg.upways_model = UpwaysModel::V6;
                cfg.upways_precision = UpwaysPrecision::Fp8;
            } else if (v == "v6-int8" || v == "v6_int8" || v == "int8") {
                cfg.upways_model = UpwaysModel::V6;
                cfg.upways_precision = UpwaysPrecision::Int8;
            } else if (v == "deck" || v == "deck-lite" || v == "deck_lite" || v == "deck-v1" || v == "lite") {
                cfg.upways_model = UpwaysModel::DeckLite;
            } else {
                cfg.upways_model = UpwaysModel::Auto;
            }
        };
        if (arg == "--upways-model" && i + 1 < argc) {
            applyUpwaysModelArg(argv[++i]);
            continue;
        }
        if (arg.starts_with("--upways-model=")) {
            applyUpwaysModelArg(arg.substr(arg.find('=') + 1));
            continue;
        }
        // --upways-version was removed with Upways 4.0; handled in the removed-flags reject list below.
        auto parseUpwaysBandHalo = [](const std::string& raw, uint32_t fallback) -> uint32_t {
            try {
                int parsed = std::stoi(raw);
                uint32_t clamped = static_cast<uint32_t>(std::clamp(parsed, 8, 64));
                return std::clamp((clamped + 2u) & ~3u, 8u, 64u);
            } catch (...) {
                return fallback;
            }
        };
        if (arg == "--upways-band-halo" && i + 1 < argc) {
            cfg.upways_band_halo = parseUpwaysBandHalo(argv[++i], cfg.upways_band_halo);
            continue;
        }
        if (arg.starts_with("--upways-band-halo=")) {
            cfg.upways_band_halo = parseUpwaysBandHalo(arg.substr(arg.find('=') + 1), cfg.upways_band_halo);
            continue;
        }
        if (arg == "--upways-band-balance") {
            cfg.upways_dynamic_band_balance = true;
            continue;
        }
        if (arg == "--no-upways-band-balance") {
            cfg.upways_dynamic_band_balance = false;
            continue;
        }
        if (arg == "--light-tree") {
            cfg.enable_light_tree = true;
            continue;
        }
        if (arg == "--no-light-tree") {
            cfg.enable_light_tree = false;
            continue;
        }
        if (arg == "--nrc" || arg == "--radiance-cache") {
            cfg.enable_nrc = true;
            continue;
        }
        if (arg == "--render-scale" && i + 1 < argc) {
            cfg.render_scale = Config::normalizeRenderScale(std::clamp(std::stof(argv[++i]), 0.25f, 1.0f));
            cfg.render_width = 0;
            cfg.render_height = 0;
            continue;
        }
        if (arg.starts_with("--render-scale=")) {
            cfg.render_scale = Config::normalizeRenderScale(std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.25f, 1.0f));
            cfg.render_width = 0;
            cfg.render_height = 0;
            continue;
        }
        if (arg == "--ffx-radiance-cache" || arg == "--fsr-radiance-cache") {
            cfg.enable_nrc = true;
            cfg.nrc_backend = NrcBackend::FfxRadianceCache;
            continue;
        }
        if ((arg == "--nrc-backend" || arg == "--radiance-cache-backend") && i + 1 < argc) {
            std::string b = argv[++i];
            std::transform(b.begin(), b.end(), b.begin(), ::tolower);
            cfg.enable_nrc = true;
            if (b == "ffx" || b == "fsr" || b == "fidelityfx") {
                cfg.nrc_backend = NrcBackend::FfxRadianceCache;
            } else if (b == "native" || b == "wave32" || b == "wmma") {
                cfg.nrc_backend = NrcBackend::NativeWave32;
            } else {
                cfg.nrc_backend = NrcBackend::Auto;
            }
            continue;
        }
        if (arg.starts_with("--nrc-backend=") || arg.starts_with("--radiance-cache-backend=")) {
            std::string b = arg.substr(arg.find('=') + 1);
            std::transform(b.begin(), b.end(), b.begin(), ::tolower);
            cfg.enable_nrc = true;
            if (b == "ffx" || b == "fsr" || b == "fidelityfx") {
                cfg.nrc_backend = NrcBackend::FfxRadianceCache;
            } else if (b == "native" || b == "wave32" || b == "wmma") {
                cfg.nrc_backend = NrcBackend::NativeWave32;
            } else {
                cfg.nrc_backend = NrcBackend::Auto;
            }
            continue;
        }
        if (arg == "--nrc-bounce" && i + 1 < argc) {
            cfg.nrc_bounce = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--nrc-bounce=")) {
            cfg.nrc_bounce = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--nrc-train-ratio" && i + 1 < argc) {
            cfg.nrc_train_ratio = std::stof(argv[++i]);
            continue;
        }
        if (arg.starts_with("--nrc-train-ratio=")) {
            cfg.nrc_train_ratio = std::stof(arg.substr(arg.find('=') + 1));
            continue;
        }
        if (arg == "--caustics") {
            cfg.enable_caustics = true;
            cfg.caustics_explicit = true;
            continue;
        }
        if (arg == "--no-caustics") {
            cfg.enable_caustics = false;
            cfg.caustics_explicit = true;
            continue;
        }
        if (arg == "--caustic-photons" && i + 1 < argc) {
            cfg.caustic_photons = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--caustic-photons=")) {
            cfg.caustic_photons = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--restir" || arg == "--restir-pt") {
            cfg.enable_restir = true;
            Logger::info("ReSTIR PT enabled: unified spatiotemporal path-space reservoir resampling.");
            continue;
        }
        if (arg == "--restir-m-cap" && i + 1 < argc) {
            cfg.restir_m_cap = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--restir-m-cap=")) {
            cfg.restir_m_cap = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--restir-min-lights" && i + 1 < argc) {
            ++i; // Deprecated, ignore
            continue;
        }
        if (arg.starts_with("--restir-min-lights=")) {
            continue; // Deprecated, ignore
        }
        if (arg == "--debug-view" || arg.starts_with("--debug-view=")) {
            std::string v = (arg == "--debug-view") ? (i + 1 < argc ? argv[++i] : "none")
                                                    : arg.substr(arg.find('=') + 1);
            if (v == "none") cfg.debug_view = DebugViewMode::None;
            else if (v == "restir-m" || v == "restir-di-m") cfg.debug_view = DebugViewMode::RestirM;
            else if (v == "restir-w" || v == "restir-di-w") cfg.debug_view = DebugViewMode::RestirW;
            else if (v == "restir-light" || v == "restir-di-light") cfg.debug_view = DebugViewMode::RestirLight;
            else if (v == "restir-indirect-m" || v == "restir-gi-m") cfg.debug_view = DebugViewMode::RestirIndirectM;
            else if (v == "restir-indirect-w" || v == "restir-gi-w") cfg.debug_view = DebugViewMode::RestirIndirectW;
            else if (v == "restir-coverage") cfg.debug_view = DebugViewMode::RestirCoverage;
            else Logger::warn("Unknown --debug-view '{}': using none. Options: none, restir-m, restir-w, restir-light, restir-indirect-m, restir-indirect-w, restir-coverage", v);
            continue;
        }
        if ((arg == "--tile-size" || arg == "--checker-tile-size") && i + 1 < argc) {
            uint32_t sz = static_cast<uint32_t>(std::stoul(argv[++i]));
            if (sz == 16 || sz == 32 || sz == 64 || sz == 128) {
                cfg.tile_size = sz;
            } else {
                Logger::warn("Invalid tile size {} specified. Must be 16, 32, 64, or 128. Defaulting to 64.", sz);
                cfg.tile_size = 64;
            }
            continue;
        }
        if ((arg == "--wavefront-sort" || arg == "--wf-sort" || arg == "--material-sort") && i + 1 < argc) {
            std::string s = argv[++i];
            if (s == "auto" || s == "adaptive" || s == "default") cfg.wavefront_sort_mode = WavefrontSortMode::Auto;
            else if (s == "archetype" || s == "a" || s == "b" || s == "ab") cfg.wavefront_sort_mode = WavefrontSortMode::Archetype;
            else if (s == "dual" || s == "d") cfg.wavefront_sort_mode = WavefrontSortMode::Dual;
            else cfg.wavefront_sort_mode = WavefrontSortMode::None;
            continue;
        }
        if (arg.starts_with("--wavefront-sort=") || arg.starts_with("--wf-sort=") || arg.starts_with("--material-sort=")) {
            std::string s = arg.substr(arg.find('=') + 1);
            if (s == "auto" || s == "adaptive" || s == "default") cfg.wavefront_sort_mode = WavefrontSortMode::Auto;
            else if (s == "archetype" || s == "a" || s == "b" || s == "ab") cfg.wavefront_sort_mode = WavefrontSortMode::Archetype;
            else if (s == "dual" || s == "d") cfg.wavefront_sort_mode = WavefrontSortMode::Dual;
            else cfg.wavefront_sort_mode = WavefrontSortMode::None;
            continue;
        }
        if (arg == "--use-morton" || arg == "--morton") {
            cfg.use_morton = true;
            continue;
        }
        if ((arg == "--sec-sort" || arg == "--secondary-sort" || arg == "-ss") && i + 1 < argc) {
            std::string s = argv[++i];
            if (s == "directional" || s == "dir" || s == "dgc" || s == "octant" || s == "1") cfg.secondary_sort_mode = SecondarySortMode::DirectionalDGC;
            else if (s == "coherent" || s == "direct" || s == "direct-coherent" || s == "xiang" || s == "2") cfg.secondary_sort_mode = SecondarySortMode::DirectCoherent;
            else if (s == "coherent-k8" || s == "direct-k8" || s == "3") cfg.secondary_sort_mode = SecondarySortMode::DirectCoherentK8;
            else cfg.secondary_sort_mode = SecondarySortMode::None;
            continue;
        }
        if (arg.starts_with("--sec-sort=") || arg.starts_with("--secondary-sort=") || arg.starts_with("-ss=")) {
            std::string s = arg.substr(arg.find('=') + 1);
            if (s == "directional" || s == "dir" || s == "dgc" || s == "octant" || s == "1") cfg.secondary_sort_mode = SecondarySortMode::DirectionalDGC;
            else if (s == "coherent" || s == "direct" || s == "direct-coherent" || s == "xiang" || s == "2") cfg.secondary_sort_mode = SecondarySortMode::DirectCoherent;
            else if (s == "coherent-k8" || s == "direct-k8" || s == "3") cfg.secondary_sort_mode = SecondarySortMode::DirectCoherentK8;
            else cfg.secondary_sort_mode = SecondarySortMode::None;
            continue;
        }
        if (arg == "--macro-blas" || arg == "--enable-macro-blas") {
            cfg.enable_macro_blas = true;
            continue;
        }
        if (arg == "--no-macro-blas" || arg == "--disable-macro-blas") {
            cfg.enable_macro_blas = false;
            continue;
        }
        if ((arg == "--macro-blas-max-tris" || arg == "--macro-max-tris") && i + 1 < argc) {
            cfg.macro_blas_max_tris = std::stoul(argv[++i]);
            continue;
        }
        if (arg.starts_with("--macro-blas-max-tris=") || arg.starts_with("--macro-max-tris=")) {
            cfg.macro_blas_max_tris = std::stoul(arg.substr(arg.find('=') + 1));
            continue;
        }
        if ((arg == "--macro-blas-max-prop-tris" || arg == "--macro-max-prop-tris") && i + 1 < argc) {
            cfg.macro_blas_max_prop_tris = std::stoul(argv[++i]);
            continue;
        }
        if (arg.starts_with("--macro-blas-max-prop-tris=") || arg.starts_with("--macro-max-prop-tris=")) {
            cfg.macro_blas_max_prop_tris = std::stoul(arg.substr(arg.find('=') + 1));
            continue;
        }
        if ((arg == "--instance-density" || arg == "--density") && i + 1 < argc) {
            cfg.instance_density = std::clamp(std::stof(argv[++i]), 0.0f, 1.0f);
            continue;
        }
        if (arg.starts_with("--instance-density=") || arg.starts_with("--density=")) {
            cfg.instance_density = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.0f, 1.0f);
            continue;
        }
        if ((arg == "--cull-distance" || arg == "--cull-dist") && i + 1 < argc) {
            cfg.cull_distance = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg.starts_with("--cull-distance=") || arg.starts_with("--cull-dist=")) {
            cfg.cull_distance = std::max(0.0f, std::stof(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--no-streamlined-secondary" || arg == "--no-secondary-shading-opt") {
            cfg.streamline_secondary_shading = false;
            continue;
        }
        if (arg == "--no-emissive-geometry-lights") {
            cfg.emissive_geometry_lights = false;
            continue;
        }
        if (arg == "--emissive-geometry-lights") {
            cfg.emissive_geometry_lights = true;
            continue;
        }
        if (arg == "--no-distance-clamping" || arg == "--no-ray-clamping") {
            cfg.distance_clamping = false;
            continue;
        }
        if ((arg == "--sec-max-dist" || arg == "--secondary-max-distance") && i + 1 < argc) {
            cfg.max_secondary_distance = std::stof(argv[++i]);
            continue;
        }
        if (arg.starts_with("--sec-max-dist=") || arg.starts_with("--secondary-max-distance=")) {
            cfg.max_secondary_distance = std::stof(arg.substr(arg.find('=') + 1));
            continue;
        }
        if ((arg == "--indirect-clamp" || arg == "--sec-clamp") && i + 1 < argc) {
            cfg.indirect_clamp = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg.starts_with("--indirect-clamp=") || arg.starts_with("--sec-clamp=")) {
            cfg.indirect_clamp = std::max(0.0f, std::stof(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if ((arg == "--delta-unroll" || arg == "-du") && i + 1 < argc && argv[i + 1][0] != '-') {
            cfg.delta_unroll = std::stoul(argv[++i]);
            cfg.enable_delta_unroll = (cfg.delta_unroll > 0);
            continue;
        }
        if (arg == "--delta-unroll" || arg == "-du") {
            cfg.enable_delta_unroll = true;
            if (cfg.delta_unroll == 0) cfg.delta_unroll = 4;
            continue;
        }
        if (arg.starts_with("--delta-unroll=") || arg.starts_with("-du=")) {
            cfg.delta_unroll = std::stoul(arg.substr(arg.find('=') + 1));
            cfg.enable_delta_unroll = (cfg.delta_unroll > 0);
            continue;
        }
        if (arg == "--no-delta-unroll" || arg == "--disable-delta-unroll") {
            cfg.enable_delta_unroll = false;
            cfg.delta_unroll = 0;
            continue;
        }
        if ((arg == "--accum-format" || arg == "--format") && i + 1 < argc) {
            std::string fmt = argv[++i];
            std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);
            cfg.explicit_accum_format = true;
            if (fmt == "rgba32" || fmt == "fp32" || fmt == "r32g32b32a32_sfloat" || fmt == "32") {
                cfg.accum_format = AccumFormat::RGBA32_SFLOAT;
            } else if (fmt == "r11g11b10" || fmt == "r11g11b10f" || fmt == "b10g11r11" || fmt == "rg11" || fmt == "rg11b10" || fmt == "r11" || fmt == "compact" || fmt == "fp11") {
                cfg.accum_format = AccumFormat::R11G11B10_UFLOAT;
            } else if (fmt == "rgba16" || fmt == "fp16" || fmt == "r16g16b16a16_sfloat" || fmt == "16") {
                cfg.accum_format = AccumFormat::RGBA16_SFLOAT;
            } else {
                Logger::warn("Unknown accumulation format '{}'. Expected fp16, fp32, or r11g11b10 (rg11); defaulting to fp16.", fmt);
                cfg.accum_format = AccumFormat::RGBA16_SFLOAT;
            }
            continue;
        }
        if (arg.starts_with("--accum-format=") || arg.starts_with("--format=")) {
            std::string fmt = arg.substr(arg.find('=') + 1);
            std::transform(fmt.begin(), fmt.end(), fmt.begin(), ::tolower);
            cfg.explicit_accum_format = true;
            if (fmt == "rgba32" || fmt == "fp32" || fmt == "r32g32b32a32_sfloat" || fmt == "32") {
                cfg.accum_format = AccumFormat::RGBA32_SFLOAT;
            } else if (fmt == "r11g11b10" || fmt == "r11g11b10f" || fmt == "b10g11r11" || fmt == "rg11" || fmt == "rg11b10" || fmt == "r11" || fmt == "compact" || fmt == "fp11") {
                cfg.accum_format = AccumFormat::R11G11B10_UFLOAT;
            } else if (fmt == "rgba16" || fmt == "fp16" || fmt == "r16g16b16a16_sfloat" || fmt == "16") {
                cfg.accum_format = AccumFormat::RGBA16_SFLOAT;
            } else {
                Logger::warn("Unknown accumulation format '{}'. Expected fp16, fp32, or r11g11b10 (rg11); defaulting to fp16.", fmt);
                cfg.accum_format = AccumFormat::RGBA16_SFLOAT;
            }
            continue;
        }
        if (arg == "--no-dgc-preprocess" || arg == "--no-dgc-tier1") {
            cfg.dgc_preprocess = false;
            setEnvVar("PATHWAYS_DISABLE_DGC_PREPROCESS", "1");
            continue;
        }
        if (arg == "--no-dgc-batch-preprocess" || arg == "--no-dgc-tier2-batch") {
            cfg.dgc_batch_preprocess = false;
            setEnvVar("PATHWAYS_DISABLE_DGC_BATCH_PREPROCESS", "1");
            continue;
        }
        if (arg == "--no-inline-shadows") {
            cfg.inline_primary_shadows = false;
            continue;
        }
        if (arg == "--inline-shadows") {
            cfg.inline_primary_shadows = true;
            continue;
        }
        if (arg == "--dgc-execset" || arg == "--dgc-tier2-execset") {
            setEnvVar("PATHWAYS_DGC_EXECSET", "1");
            Logger::info("--dgc-execset: DGC compute execution sets force-enabled (if supported by the driver).");
            continue;
        }
        if (arg == "--no-dgc-execset" || arg == "--no-dgc-tier2-execset") {
            setEnvVar("PATHWAYS_DGC_EXECSET", "0");
            continue;
        }
        if (arg == "--no-double-buffer" || arg == "--no-double-buffer-shared" || arg == "--single-buffer-shared") {
            cfg.double_buffered_shared_mem = false;
            continue;
        }
        if (arg == "--camera-motion") {
            cfg.camera_motion = true;
            continue;
        }
        if (arg == "--camera-path" && i + 1 < argc) {
            cfg.camera_path = argv[++i];
            continue;
        }
        if (arg.starts_with("--camera-path=")) {
            cfg.camera_path = arg.substr(arg.find('=') + 1);
            continue;
        }
        if (arg == "--camera-path-loop" || arg == "--camera-loop") {
            cfg.camera_path_loop = true;
            continue;
        }
        if (arg == "--camera-path-speed" && i + 1 < argc) {
            cfg.camera_path_speed = std::max(std::stof(argv[++i]), 0.01f);
            continue;
        }
        if (arg.starts_with("--camera-path-speed=")) {
            cfg.camera_path_speed = std::max(std::stof(arg.substr(arg.find('=') + 1)), 0.01f);
            continue;
        }
        if (arg == "--camera-path-time" && i + 1 < argc) {
            cfg.camera_path_freeze_time = std::stof(argv[++i]);
            continue;
        }
        if (arg.starts_with("--camera-path-time=")) {
            cfg.camera_path_freeze_time = std::stof(arg.substr(arg.find('=') + 1));
            continue;
        }
        if (arg == "--animate") {
            cfg.animate_objects = true;
            continue;
        }
        if (arg == "--no-animate") {
            cfg.animate_objects = false;
            continue;
        }
        if ((arg == "--anim-speed" || arg == "--animation-speed") && i + 1 < argc) {
            cfg.animation_speed = std::max(0.0f, std::stof(argv[++i]));
            continue;
        }
        if (arg.starts_with("--anim-speed=") || arg.starts_with("--animation-speed=")) {
            cfg.animation_speed = std::max(0.0f, std::stof(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--adaptive-speed" || arg == "--distance-adaptive-speed") {
            cfg.adaptive_speed = true;
            continue;
        }
        if (arg == "--no-adaptive-speed" || arg == "--no-distance-adaptive-speed") {
            cfg.adaptive_speed = false;
            continue;
        }
        if (arg == "--gamepad-deadzone" && i + 1 < argc) {
            cfg.gamepad_deadzone = std::clamp(std::stof(argv[++i]), 0.01f, 0.50f);
            continue;
        }
        if (arg.starts_with("--gamepad-deadzone=")) {
            cfg.gamepad_deadzone = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.01f, 0.50f);
            continue;
        }
        if (arg == "--gamepad-sensitivity" && i + 1 < argc) {
            cfg.gamepad_sensitivity = std::clamp(std::stof(argv[++i]), 0.1f, 5.0f);
            continue;
        }
        if (arg.starts_with("--gamepad-sensitivity=")) {
            cfg.gamepad_sensitivity = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.1f, 5.0f);
            continue;
        }
        if (arg == "--gamepad-invert-y") {
            cfg.gamepad_invert_y = true;
            continue;
        }
        if (arg == "--no-gamepad-invert-y") {
            cfg.gamepad_invert_y = false;
            continue;
        }
        if ((arg == "--camera" || arg == "-c") && i + 1 < argc) {
            std::string combinedStr = argv[++i];
            auto nums = parseNumbers(combinedStr);
            while (nums.size() < 6 && i + 1 < argc) {
                std::string nextArg = argv[i + 1];
                if (nextArg.starts_with("--") || (nextArg.starts_with("-") && nextArg.size() > 1 && !std::isdigit(static_cast<unsigned char>(nextArg[1])) && nextArg[1] != '.')) {
                    break;
                }
                combinedStr += " " + nextArg;
                nums = parseNumbers(combinedStr);
                ++i;
            }
            if (nums.size() == 6 && i + 1 < argc) {
                std::string nextArg = argv[i + 1];
                if (!nextArg.starts_with("--") && (!nextArg.starts_with("-") || (nextArg.size() > 1 && (std::isdigit(static_cast<unsigned char>(nextArg[1])) || nextArg[1] == '.')))) {
                    auto testNums = parseNumbers(combinedStr + " " + nextArg);
                    if (testNums.size() == 7) {
                        nums = testNums;
                        combinedStr += " " + nextArg;
                        ++i;
                    }
                }
            }
            if (nums.size() >= 6) {
                cfg.camera_pos = glm::vec3(nums[0], nums[1], nums[2]);
                cfg.camera_target = glm::vec3(nums[3], nums[4], nums[5]);
                if (nums.size() == 7) {
                    cfg.camera_fov = nums[6];
                } else if (nums.size() == 9) {
                    cfg.camera_up = glm::vec3(nums[6], nums[7], nums[8]);
                } else if (nums.size() >= 10) {
                    cfg.camera_up = glm::vec3(nums[6], nums[7], nums[8]);
                    cfg.camera_fov = nums[9];
                }
            } else {
                Logger::warn("Invalid --camera argument '{}'. Expected at least 6 values: px,py,pz,tx,ty,tz[,fov]", combinedStr);
            }
            continue;
        }
        if (arg.starts_with("--camera=") || arg.starts_with("-c=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            auto nums = parseNumbers(val);
            if (nums.size() >= 6) {
                cfg.camera_pos = glm::vec3(nums[0], nums[1], nums[2]);
                cfg.camera_target = glm::vec3(nums[3], nums[4], nums[5]);
                if (nums.size() == 7) {
                    cfg.camera_fov = nums[6];
                } else if (nums.size() == 9) {
                    cfg.camera_up = glm::vec3(nums[6], nums[7], nums[8]);
                } else if (nums.size() >= 10) {
                    cfg.camera_up = glm::vec3(nums[6], nums[7], nums[8]);
                    cfg.camera_fov = nums[9];
                }
            } else {
                Logger::warn("Invalid --camera argument '{}'. Expected at least 6 values: px,py,pz,tx,ty,tz[,fov]", val);
            }
            continue;
        }
        if ((arg == "--camera-pos" || arg == "--cam-pos" || arg == "--camera-position" || arg == "--cam-position") && i + 1 < argc) {
            std::string combinedStr = argv[++i];
            glm::vec3 pos;
            if (parseVec3(combinedStr, pos)) {
                cfg.camera_pos = pos;
            } else if (i + 2 < argc) {
                std::string s3 = combinedStr + " " + argv[i + 1] + " " + argv[i + 2];
                if (parseVec3(s3, pos)) {
                    cfg.camera_pos = pos;
                    i += 2;
                } else {
                    Logger::warn("Invalid camera position '{}'. Expected x,y,z", combinedStr);
                }
            } else {
                Logger::warn("Invalid camera position '{}'. Expected x,y,z", combinedStr);
            }
            continue;
        }
        if (arg.starts_with("--camera-pos=") || arg.starts_with("--cam-pos=") ||
                   arg.starts_with("--camera-position=") || arg.starts_with("--cam-position=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            glm::vec3 pos;
            if (parseVec3(val, pos)) {
                cfg.camera_pos = pos;
            } else {
                Logger::warn("Invalid camera position '{}'. Expected x,y,z", val);
            }
            continue;
        }
        if ((arg == "--camera-target" || arg == "--cam-target" || arg == "--camera-lookat" || arg == "--cam-lookat") && i + 1 < argc) {
            std::string combinedStr = argv[++i];
            glm::vec3 target;
            if (parseVec3(combinedStr, target)) {
                cfg.camera_target = target;
            } else if (i + 2 < argc) {
                std::string s3 = combinedStr + " " + argv[i + 1] + " " + argv[i + 2];
                if (parseVec3(s3, target)) {
                    cfg.camera_target = target;
                    i += 2;
                } else {
                    Logger::warn("Invalid camera target '{}'. Expected x,y,z", combinedStr);
                }
            } else {
                Logger::warn("Invalid camera target '{}'. Expected x,y,z", combinedStr);
            }
            continue;
        }
        if (arg.starts_with("--camera-target=") || arg.starts_with("--cam-target=") ||
                   arg.starts_with("--camera-lookat=") || arg.starts_with("--cam-lookat=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            glm::vec3 target;
            if (parseVec3(val, target)) {
                cfg.camera_target = target;
            } else {
                Logger::warn("Invalid camera target '{}'. Expected x,y,z", val);
            }
            continue;
        }
        if ((arg == "--camera-up" || arg == "--cam-up") && i + 1 < argc) {
            std::string combinedStr = argv[++i];
            glm::vec3 up;
            if (parseVec3(combinedStr, up)) {
                cfg.camera_up = up;
            } else if (i + 2 < argc) {
                std::string s3 = combinedStr + " " + argv[i + 1] + " " + argv[i + 2];
                if (parseVec3(s3, up)) {
                    cfg.camera_up = up;
                    i += 2;
                } else {
                    Logger::warn("Invalid camera up vector '{}'. Expected x,y,z", combinedStr);
                }
            } else {
                Logger::warn("Invalid camera up vector '{}'. Expected x,y,z", combinedStr);
            }
            continue;
        }
        if (arg.starts_with("--camera-up=") || arg.starts_with("--cam-up=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            glm::vec3 up;
            if (parseVec3(val, up)) {
                cfg.camera_up = up;
            } else {
                Logger::warn("Invalid camera up vector '{}'. Expected x,y,z", val);
            }
            continue;
        }
        if ((arg == "--camera-fov" || arg == "--cam-fov" || arg == "--fov") && i + 1 < argc) {
            try {
                cfg.camera_fov = std::stof(argv[++i]);
            } catch (...) {
                Logger::warn("Invalid camera fov '{}'. Expected degrees float", argv[i]);
            }
            continue;
        }
        if (arg.starts_with("--camera-fov=") || arg.starts_with("--cam-fov=") || arg.starts_with("--fov=")) {
            std::string val = arg.substr(arg.find('=') + 1);
            try {
                cfg.camera_fov = std::stof(val);
            } catch (...) {
                Logger::warn("Invalid camera fov '{}'. Expected degrees float", val);
            }
            continue;
        }
        if ((arg == "--pipeline" || arg == "-p") && i + 1 < argc) {
            std::string pipeStr = argv[++i];
            std::transform(pipeStr.begin(), pipeStr.end(), pipeStr.begin(), ::tolower);
            if (pipeStr == "wavefront") {
                cfg.pipeline_type = PipelineType::Wavefront;
            } else {
                throw std::runtime_error("Unsupported pipeline '" + pipeStr + "'. Only 'wavefront' is supported.");
            }
            continue;
        }
        if (arg.starts_with("--pipeline=")) {
            std::string pipeStr = arg.substr(arg.find('=') + 1);
            std::transform(pipeStr.begin(), pipeStr.end(), pipeStr.begin(), ::tolower);
            if (pipeStr == "wavefront") {
                cfg.pipeline_type = PipelineType::Wavefront;
            } else {
                throw std::runtime_error("Unsupported pipeline '" + pipeStr + "'. Only 'wavefront' is supported.");
            }
            continue;
        }
        if (arg == "--visualize-split" || arg == "--show-split") {
            cfg.visualize_mgpu_split = true;
            continue;
        }
        if (arg == "--diagnostic-half-tiles" || arg == "--single-gpu-half-tiles") {
            cfg.diagnostic_half_tiles = true;
            continue;
        }
        if (arg == "--log-interval") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.log_interval_sec = std::stof(argv[++i]);
            } else {
                cfg.log_interval_sec = 10.0f;
            }
            continue;
        }
        if (arg == "--benchmark") {
            cfg.benchmark = true;
            continue;
        }
        if (arg == "--test-scene-switching") {
            cfg.test_scene_switching = true;
            cfg.headless = true;
            continue;
        }
        if (arg == "--test-dynamic-options") {
            cfg.test_dynamic_options = true;
            cfg.headless = true;
            continue;
        }
        if (arg == "--demo") {
            demo_preset = true;
            if (i + 1 < argc && (std::isdigit(static_cast<unsigned char>(argv[i + 1][0])) || argv[i + 1][0] == '.')) {
                try {
                    demo_preset_cycle = std::max(0.1f, std::stof(argv[++i]));
                } catch (...) {
                    Logger::warn("Invalid --demo cycle duration '{}'; using default {:.1f}s", argv[i], demo_preset_cycle);
                }
            }
            continue;
        }
        if (arg.starts_with("--demo=")) {
            demo_preset = true;
            std::string val = arg.substr(arg.find('=') + 1);
            try {
                demo_preset_cycle = std::max(0.1f, std::stof(val));
            } catch (...) {
                Logger::warn("Invalid --demo= cycle duration '{}'; using default {:.1f}s", val, demo_preset_cycle);
            }
            continue;
        }
        if (arg == "--demo-cycle" || arg == "--cycle-scenes" || arg == "--demo-loop") {
            demo_cycle_explicit = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.demo_cycle_seconds = std::max(0.1f, std::stof(argv[++i]));
            } else {
                cfg.demo_cycle_seconds = 20.0f;
            }
            continue;
        }
        if (arg.starts_with("--demo-cycle=")) {
            demo_cycle_explicit = true;
            cfg.demo_cycle_seconds = std::max(0.1f, std::stof(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--demo-camera") {
            cfg.demo_camera = true;
            demo_camera_explicit = true;
            continue;
        }
        if (arg == "--no-demo-camera") {
            cfg.demo_camera = false;
            demo_camera_explicit = true;
            continue;
        }
        if (arg == "--demo-motion" && i + 1 < argc) {
            std::string m = argv[++i];
            std::transform(m.begin(), m.end(), m.begin(), ::tolower);
            if (m == "continuous" || m == "cont" || m == "smooth") {
                cfg.demo_motion_continuous = true;
            } else if (m == "hold-glide" || m == "hold" || m == "stop-go") {
                cfg.demo_motion_continuous = false;
            } else {
                Logger::warn("Unknown --demo-motion value '{}'. Expected 'continuous' or 'hold-glide'.", m);
            }
            continue;
        }
        if (arg.starts_with("--demo-motion=")) {
            std::string m = arg.substr(arg.find('=') + 1);
            std::transform(m.begin(), m.end(), m.begin(), ::tolower);
            if (m == "continuous" || m == "cont" || m == "smooth") {
                cfg.demo_motion_continuous = true;
            } else if (m == "hold-glide" || m == "hold" || m == "stop-go") {
                cfg.demo_motion_continuous = false;
            } else {
                Logger::warn("Unknown --demo-motion value '{}'. Expected 'continuous' or 'hold-glide'.", m);
            }
            continue;
        }
        if (arg == "--demo-orbit") {
            cfg.demo_camera = true;
            demo_camera_explicit = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                cfg.demo_orbit_degrees = std::clamp(std::stof(argv[++i]), 1.0f, 360.0f);
            } else {
                cfg.demo_orbit_degrees = 45.0f;
            }
            continue;
        }
        if (arg == "--mini-hud" || arg == "--fps-hud" || arg == "--fps-overlay") {
            cfg.mini_hud = true;
            mini_hud_explicit = true;
            continue;
        }
        if (arg == "--no-mini-hud") {
            cfg.mini_hud = false;
            mini_hud_explicit = true;
            continue;
        }
        if (arg == "--target-fps" && i + 1 < argc) {
            cfg.target_fps = static_cast<uint32_t>(std::stoul(argv[++i]));
            cfg.adaptive_spp = (cfg.target_fps > 0);
            if (!frame_time_explicit && cfg.target_fps > 0) {
                cfg.target_frame_time_ms = 1000.0f / static_cast<float>(cfg.target_fps);
            }
            continue;
        }
        if (arg.starts_with("--target-fps=")) {
            cfg.target_fps = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            cfg.adaptive_spp = (cfg.target_fps > 0);
            if (!frame_time_explicit && cfg.target_fps > 0) {
                cfg.target_frame_time_ms = 1000.0f / static_cast<float>(cfg.target_fps);
            }
            continue;
        }
        if ((arg == "--target-frame-time" || arg == "--frame-budget") && i + 1 < argc) {
            cfg.target_frame_time_ms = std::stof(argv[++i]);
            frame_time_explicit = true;
            continue;
        }
        if (arg.starts_with("--target-frame-time=") || arg.starts_with("--frame-budget=")) {
            cfg.target_frame_time_ms = std::stof(arg.substr(arg.find('=') + 1));
            frame_time_explicit = true;
            continue;
        }
        if (arg == "--adaptive-spp") {
            cfg.adaptive_spp = true;
            continue;
        }
        if (arg == "--min-spp" && i + 1 < argc) {
            cfg.min_spp = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--max-spp" && i + 1 < argc) {
            cfg.max_spp = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--min-bounces" && i + 1 < argc) {
            cfg.min_bounces = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--max-dynamic-bounces" && i + 1 < argc) {
            cfg.max_dynamic_bounces = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg == "--no-accumulation" || arg == "--no-accum" || arg == "--realtime") {
            cfg.progressive_accumulation = false;
            continue;
        }
        if ((arg == "--accum-cutoff" || arg == "--max-accum-frames" || arg == "--accum-limit") && i + 1 < argc) {
            cfg.max_accum_frames = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--accum-cutoff=") || arg.starts_with("--max-accum-frames=") || arg.starts_with("--accum-limit=")) {
            size_t eq = arg.find('=');
            cfg.max_accum_frames = static_cast<uint32_t>(std::stoul(arg.substr(eq + 1)));
            continue;
        }
        if (arg == "--no-indirect" || arg == "--direct-only") {
            cfg.enable_indirect_light = false;
            continue;
        }
        if (arg == "--reference") {
            cfg.reference_mode = true;
            continue;
        }
        if (arg == "--world-radius" && i + 1 < argc) {
            cfg.world_load_radius = std::clamp(std::stoi(argv[++i]), 1, 8);
            cfg.world_radius_explicit = true;
            continue;
        }
        if (arg.starts_with("--world-radius=")) {
            cfg.world_load_radius = std::clamp(std::stoi(arg.substr(arg.find('=') + 1)), 1, 8);
            cfg.world_radius_explicit = true;
            continue;
        }
        if (arg == "--world-sector-size" && i + 1 < argc) {
            cfg.world_sector_size = std::clamp(std::stof(argv[++i]), 32.0f, 1000.0f);
            cfg.world_sector_size_explicit = true;
            continue;
        }
        if (arg.starts_with("--world-sector-size=")) {
            cfg.world_sector_size = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 32.0f, 1000.0f);
            cfg.world_sector_size_explicit = true;
            continue;
        }
        if (arg == "--world-cascades" && i + 1 < argc) {
            cfg.world_horizon_cascades = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(argv[++i])), 8u);
            cfg.world_cascades_explicit = true;
            continue;
        }
        if (arg.starts_with("--world-cascades=")) {
            cfg.world_horizon_cascades = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1))), 8u);
            cfg.world_cascades_explicit = true;
            continue;
        }
        if (arg == "--world-vram-budget-mb" && i + 1 < argc) {
            cfg.world_vram_budget_mb = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--world-vram-budget-mb=")) {
            cfg.world_vram_budget_mb = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--no-world-aerial") {
            cfg.world_aerial_perspective = false;
            continue;
        }
        if (arg == "--no-world-stochastic-lod") {
            cfg.world_stochastic_lod = false;
            continue;
        }
        if (arg == "--world-lod-error" && i + 1 < argc) {
            cfg.world_lod_error_px = std::clamp(std::stof(argv[++i]), 0.0f, 8.0f);
            continue;
        }
        if (arg.starts_with("--world-lod-error=")) {
            cfg.world_lod_error_px = std::clamp(std::stof(arg.substr(arg.find('=') + 1)), 0.0f, 8.0f);
            continue;
        }
        if (arg == "--world-cluster-debug" && i + 1 < argc) {
            cfg.world_cluster_debug_mode = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(argv[++i])), 2u);
            continue;
        }
        if (arg.starts_with("--world-cluster-debug=")) {
            cfg.world_cluster_debug_mode = std::min<uint32_t>(
                static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1))), 2u);
            continue;
        }
        if (arg == "--no-world-proxy-bvh") {
            cfg.world_proxy_bvh = false;
            continue;
        }
        if (arg == "--world-proxy-bvh") {
            cfg.world_proxy_bvh = true;
            continue;
        }
        if (arg == "--no-world-cell-bvh") {
            cfg.world_partitioned_cell_bvh = false;
            continue;
        }
        if (arg == "--world-cell-bvh") {
            cfg.world_partitioned_cell_bvh = true;
            continue;
        }
        if (arg == "--world-dynamic-swarm" && i + 1 < argc) {
            cfg.world_dynamic_swarm = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(argv[++i])), 4096u);
            continue;
        }
        if (arg.starts_with("--world-dynamic-swarm=")) {
            cfg.world_dynamic_swarm = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1))), 4096u);
            continue;
        }
        if (arg == "--world-deform-meshes" && i + 1 < argc) {
            cfg.world_deform_meshes = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(argv[++i])), 512u);
            continue;
        }
        if (arg.starts_with("--world-deform-meshes=")) {
            cfg.world_deform_meshes = std::min<uint32_t>(static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1))), 512u);
            continue;
        }
        if (arg == "--world-deform-rebuild-cadence" && i + 1 < argc) {
            cfg.world_deform_rebuild_cadence = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--world-deform-rebuild-cadence=")) {
            cfg.world_deform_rebuild_cadence = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--world-time" && i + 1 < argc) {
            std::string t = argv[++i];
            std::transform(t.begin(), t.end(), t.begin(), ::tolower);
            if (t == "day" || t == "dusk" || t == "night") {
                cfg.world_time = t;
                cfg.world_time_explicit = true;
            } else {
                throw std::runtime_error("Unknown --world-time '" + t + "' (expected day, dusk, or night)");
            }
            continue;
        }
        if (arg.starts_with("--world-time=")) {
            std::string t = arg.substr(arg.find('=') + 1);
            std::transform(t.begin(), t.end(), t.begin(), ::tolower);
            if (t == "day" || t == "dusk" || t == "night") {
                cfg.world_time = t;
                cfg.world_time_explicit = true;
            } else {
                throw std::runtime_error("Unknown --world-time '" + t + "' (expected day, dusk, or night)");
            }
            continue;
        }
        if (arg == "--world-lights" && i + 1 < argc) {
            cfg.world_lights_per_sector = std::clamp(static_cast<int32_t>(std::stoi(argv[++i])), 0, 128);
            continue;
        }
        if (arg.starts_with("--world-lights=")) {
            cfg.world_lights_per_sector = std::clamp(static_cast<int32_t>(std::stoi(arg.substr(arg.find('=') + 1))), 0, 128);
            continue;
        }
        if (arg == "--cook-world" && i + 1 < argc) {
            cfg.cook_world_dir = argv[++i];
            continue;
        }
        if (arg.starts_with("--cook-world=")) {
            cfg.cook_world_dir = arg.substr(arg.find('=') + 1);
            continue;
        }
        if (arg == "--bvh-blas-policy" && i + 1 < argc) {
            cfg.bvh_blas_policy = argv[++i];
            continue;
        }
        if (arg.starts_with("--bvh-blas-policy=")) {
            cfg.bvh_blas_policy = arg.substr(arg.find('=') + 1);
            continue;
        }
        if (arg == "--bvh-tlas-policy" && i + 1 < argc) {
            cfg.bvh_tlas_policy = argv[++i];
            continue;
        }
        if (arg.starts_with("--bvh-tlas-policy=")) {
            cfg.bvh_tlas_policy = arg.substr(arg.find('=') + 1);
            continue;
        }
        if (arg == "--bvh-tlas-fast-build-threshold" && i + 1 < argc) {
            cfg.bvh_tlas_fast_build_threshold = static_cast<uint32_t>(std::stoul(argv[++i]));
            continue;
        }
        if (arg.starts_with("--bvh-tlas-fast-build-threshold=")) {
            cfg.bvh_tlas_fast_build_threshold = static_cast<uint32_t>(std::stoul(arg.substr(arg.find('=') + 1)));
            continue;
        }
        if (arg == "--bvh-force-tlas-rebuild") {
            cfg.bvh_force_tlas_rebuild = true;
            continue;
        }
        if (arg == "--transparent-shadows") {
            cfg.transparent_shadows = true;
            continue;
        }
        if (arg == "--seed" && i + 1 < argc) {
            cfg.rng_seed = static_cast<uint32_t>(std::stoul(argv[++i])) & 0xFFFu;
            continue;
        }
        if (arg == "--no-hdr") {
            cfg.enable_hdr = false;
            continue;
        }
        if (arg == "--hdr-peak" && i + 1 < argc) {
            cfg.hdr_peak_nits = std::stof(argv[++i]);
            cfg.custom_hdr_peak = true;
            continue;
        }
        if (arg.starts_with("--hdr-peak=")) {
            cfg.hdr_peak_nits = std::stof(arg.substr(arg.find('=') + 1));
            cfg.custom_hdr_peak = true;
            continue;
        }
        if ((arg == "--hdr-white" || arg == "--hdr-paper-white") && i + 1 < argc) {
            cfg.hdr_paper_white_nits = std::stof(argv[++i]);
            continue;
        }
        if (arg.starts_with("--hdr-white=") || arg.starts_with("--hdr-paper-white=")) {
            cfg.hdr_paper_white_nits = std::stof(arg.substr(arg.find('=') + 1));
            continue;
        }
        if (arg == "--no-validation") {
            cfg.validation_layers = false;
            continue;
        }
        if (arg == "--debug") {
            Logger::setLogLevel(LogLevel::Debug);
            continue;
        }
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            std::exit(0);
            continue;
        }

        if (arg == "--open-world" ||
            arg == "--usd-world" || arg.starts_with("--usd-world=") ||
            arg == "--cooked-world" || arg.starts_with("--cooked-world=") ||
            arg == "--world-stress" || arg.starts_with("--world-stress=") ||
            arg == "--bvh-stress-world" || arg.starts_with("--bvh-stress-world=")) {
            throw std::runtime_error("Removed flag '" + arg + "': use --scene open-world | bvh-stress-churn | bvh-stress-sah | <cooked_dir> | <sector_world.usd>");
        }

        if (arg == "--svgf" || arg == "--esvgf" ||
            arg == "--relax" || arg == "--asvgf" || arg == "--gateway" || arg == "--gateway-sr" ||
            arg == "--fsr1" || arg == "--fsr2" || arg == "--fsr5" || arg == "--taa" ||
            arg == "--restir-di" || arg == "--restir-gi" ||
            arg == "--upways-version" || arg.starts_with("--upways-version=") ||
            arg == "--tail-megakernel" || arg == "--enable-tail-megakernel" || arg == "--hybrid-tail" ||
            arg == "--no-tail-megakernel" || arg == "--disable-tail-megakernel" ||
            arg == "--tail-bounce" || arg == "--tail-megakernel-bounce" ||
            arg.starts_with("--tail-bounce=") || arg.starts_with("--tail-megakernel-bounce=")) {
            throw std::runtime_error("Unsupported or removed CLI flag '" + arg + "'");
        }

        Logger::warn("Unknown command-line argument: {}", arg);
    }

    if (demo_preset) {
        if (!fullscreen_explicit && !cfg.custom_resolution) {
            cfg.fullscreen = true;
        }
        if (!gui_explicit) {
            cfg.enable_gui = false;
        }
        if (!mini_hud_explicit) {
            cfg.mini_hud = true;
        }
        if (!demo_camera_explicit) {
            cfg.demo_camera = true;
        }
        if (!demo_cycle_explicit) {
            cfg.demo_cycle_seconds = demo_preset_cycle;
        }
    }

    if (cfg.custom_resolution && !fullscreen_explicit) {
        cfg.fullscreen = false;
    }

    if (cfg.reference_mode) {
        // Ground-truth integrator (plan P0.1): every biased shortcut off.
        // NEE stays enabled, but UBO bit 25 makes the MIS code
        // (shaders/compute/mis_common.glsl) give NEE weight 0 on hittable
        // area lights, so they are integrated purely by BSDF sampling with
        // full-weight emission. Lights BSDF sampling cannot reach (spot,
        // directional, NEE-only quads) keep NEE at weight 1.
        cfg.enable_direct_light = true;
        cfg.indirect_clamp = 0.0f;
        cfg.enable_restir = false;
        cfg.streamline_secondary_shading = false;
        cfg.distance_clamping = false;
        cfg.enable_nrc = false;
        cfg.enable_caustics = false;
        cfg.enable_delta_unroll = false;
        cfg.denoiser_mode = DenoiserMode::None;
        cfg.accum_format = AccumFormat::RGBA32_SFLOAT;
        cfg.explicit_accum_format = true;
        Logger::info("Config: --reference ground-truth mode (BSDF-only for hittable lights, NEE only for unhittable lights, no clamps, no ReSTIR, FP32 accumulation)");
    } else if (!cfg.capture_training_data_dir.empty() && !cfg.explicit_accum_format) {
        cfg.accum_format = AccumFormat::RGBA32_SFLOAT;
    }

    if (cfg.render_width > 0 && cfg.render_height > 0) {
        if (cfg.render_width < cfg.width || cfg.render_height < cfg.height) {
            cfg.render_scale = static_cast<float>(cfg.render_width) / static_cast<float>(cfg.width);
            if (cfg.denoiser_mode == DenoiserMode::Upways && cfg.upscaler_mode == UpscalerMode::None) {
                cfg.upways_superres = true;
                cfg.upscaler_mode = UpscalerMode::Upways;
            }
        } else {
            cfg.render_scale = 1.0f;
            if (cfg.upscaler_mode == UpscalerMode::Upways) {
                cfg.upways_superres = true;
            }
        }
    }

    if (!cfg.capture_training_data_dir.empty()) {
        cfg.headless = true;
        if (cfg.capture_frames == 0) {
            cfg.capture_frames = 20;
        }
        cfg.frame_limit = cfg.capture_frames * (cfg.capture_reference_spp > 0 ? cfg.capture_reference_spp : 1);
    } else if (cfg.headless && cfg.frame_limit == 0) {
        // In headless mode, default to 1 frame unless explicitly told to run more
        cfg.frame_limit = 1;
    }

    // Multi-GPU accumulation format defaults to RGBA16_SFLOAT (FP16) for seamless precision across devices.
    // R11G11B10_UFLOAT can be explicitly selected via --accum-format r11g11b10 if maximum PCIe bandwidth efficiency is required.

    // When the user explicitly passes an external --hdri map (not a built-in sky keyword),
    // enable ground-projected HDRI dome + studio backdrop stripping by default unless overridden.
    const bool isBuiltinHdriKeyword = (cfg.hdri_path == "night" || cfg.hdri_path == "night-sky" ||
                                       cfg.hdri_path == "studio" || cfg.hdri_path == "dark");
    if (cfg.custom_hdri && !cfg.hdri_path.empty() && !isBuiltinHdriKeyword) {
        if (!cfg.hdri_ground_explicit) {
            cfg.hdri_ground_projection = true;
        }
        if (!cfg.hdri_keep_backdrop_explicit) {
            cfg.hdri_strip_backdrop = cfg.hdri_ground_projection;
        }
    }

    // Auto-detect co-located scene HDRI environment map for static file assets (skip streaming worlds / keywords)
    if (cfg.hdri_path.empty() && !cfg.scene_path.empty()) {
        std::filesystem::path sp(cfg.scene_path);
        std::error_code dirEc;
        const bool isCookedDir = std::filesystem::is_directory(sp, dirEc) &&
                                 std::filesystem::exists(sp / "world.pwmanifest", dirEc);
        const bool isBuiltinSceneKeyword =
            (cfg.scene_path == "cornell-box" || cfg.scene_path == "many-lights" ||
             cfg.scene_path == "cyber-city" || cfg.scene_path == "infinity-mirror" ||
             cfg.scene_path == "mineshaft" || cfg.scene_path == "open-world" ||
             cfg.scene_path == "bvh-stress-churn" || cfg.scene_path == "bvh-stress-sah");
        if (!isCookedDir && !isBuiltinSceneKeyword) {
            std::filesystem::path sceneDir = sp.has_parent_path() ? sp.parent_path() : std::filesystem::current_path();

            std::vector<std::filesystem::path> hdriCandidates = {
                sceneDir / "textures and hdri" / "golden_gate_hills_2k.exr",
                sceneDir / "textures" / "studio_small_08_4k.exr",
                sceneDir / "textures" / "studio_small_08_4k.hdr",
                sceneDir / ".." / "textures" / "studio_small_08_4k.exr",
                sceneDir / "textures and hdri" / "golden_gate_hills_2k.hdr",
            };
            for (const auto& cand : hdriCandidates) {
                std::error_code ec;
                if (std::filesystem::exists(cand, ec)) {
                    cfg.hdri_path = cand.string();
                    Logger::info("Config: Auto-detected scene HDRI environment map: '{}'", cfg.hdri_path);
                    break;
                }
            }
        }
    }

    return cfg;
}

} // namespace pathways
