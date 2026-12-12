#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <optional>
#include <glm/glm.hpp>

namespace pathways {

enum class MultiGpuMode {
    Off,
    CheckerboardTile,    // Checkerboard 2D Tiling (16x16, 32x32, 64x64) [Default when mGPU active]
    SampleParallel,      // Temporal Sample Parallelism
    Auto                 // Adaptive: SampleParallel if SPP > 1, else CheckerboardTile
};

enum class MgpuUpscaleMode {
    PostMerge,   // Final Frame Upscaling: Checkerboard 64x64 tiles merged on GPU0, then upscaled to 4K (Max FPS, 0 seams) [Default for Tile mode]
    SampleBlend  // Merge Upscaled Frames: Dual full passes independently upscaled to 4K, then averaged on GPU0 (Max Quality, 2x SPP denoising) [Default for Sample mode]
};

enum class AccumFormat {
    RGBA16_SFLOAT,   // 64-bit Half Float HDR (Industry standard for real-time graphics, 50% VRAM/PCIe footprint) [Default]
    RGBA32_SFLOAT,   // 128-bit Full Float HDR
    R11G11B10_UFLOAT // 32-bit Packed Float HDR (Maximum PCIe bandwidth efficiency, 50% transfer payload vs RGBA16)
};

enum class PipelineType {
    Wavefront  // Wavefront Path Tracing with Ray Queues & DGC
};

enum class WavefrontSortMode {
    None = 0,      // Monolithic shade kernel, no material partitioning
    Archetype = 1, // Multi-queue wave-ballot partitioning with DGC Execution Sets
    Dual = 2,      // 3D Spatial-Morton intra-wave sort + Archetype dual-binning
    Auto = 3       // Scene & hardware adaptive sorting mode (Default)
};

enum class SecondarySortMode {
    None = 0,           // Standard unsorted secondary rays (Default)
    DirectionalDGC = 1, // Option 1: On-Chip Directional Multi-Queue Binning via DGC & subgroup ballots
    DirectCoherent = 2, // Direct Coherent Ray Generation via Tangent Space Reuse (Xiang et al. 2023, K=4)
    DirectCoherentK8 = 3 // Direct Coherent Ray Generation via Tangent Space Reuse (Xiang et al. 2023, K=8)
};

enum class DenoiserMode {
    None = 0,               // Raw stochastic path traced output (unfiltered progressive)
    Upways = 1,             // Upways Neural Reconstruction & Super-Resolution (Wave32 WMMA)
    FfxRayRegeneration = 2, // AMD FidelityFX Ray Regeneration 1.2.1 (4-Signal)
    Reblur = 3              // Analytical NRD ReBLUR v2 Spatiotemporal Denoiser (3-Dispatch, All Vulkan GPUs)
};

enum class FsrVersion : uint32_t {
    Auto = 0, // Highest supported FidelityFX FSR version on the device/runtime
    Fsr3 = 3, // AMD FSR 3.1 (analytical temporal super-resolution)
    Fsr4 = 4  // AMD FSR 4 (ML cooperative-matrix super-resolution; stub unless native Vulkan provider loaded)
};

enum class NrcBackend : uint32_t {
    Auto = 0,             // Automatically use loaded native SDK provider or Wave32 WMMA NRC
    NativeWave32 = 1,     // Native Wave32 Cooperative Matrix MLP + Positional Encoding
    FfxRadianceCache = 2  // AMD FidelityFX Radiance Caching (stub until native Vulkan provider is available)
};

enum class UpscalerMode {
    None,    // Native resolution [Default]
    FSR,     // AMD FidelityFX Super Resolution (FSR 3.1 / FSR 4 stub)
    Upways,  // Upways Neural Super-Resolution via Wave32 WMMA
    // Legacy alias
    FSR3 = FSR
};

enum class UpwaysPrecision : uint8_t {
    Auto = 0, // Highest-speed supported tier: FP8 -> INT8 QAT -> FP16
    Fp8  = 1, // RDNA 4 FP8 E4M3fn WMMA
    Int8 = 2, // RDNA 3/3.5/4 INT8 QAT WMMA
    Fp16 = 3  // Legacy IEEE FP16 WMMA enum (unsupported in Upways v6.3; falls back to Auto FP8 -> INT8)
};

enum class UpwaysModel : uint8_t {
    Auto     = 0, // v6.4 WMMA when supported, otherwise Deck Lite INT8 DP4a
    V6       = 1, // Upways v6.4 ("GenSS-RT-v6.4", Wave32 WMMA)
    DeckLite = 2  // Upways-Deck Lite INT8 ("GenSS-Deck-v1", Pure Vulkan 1.3 DP4a)
};

// Post-mortem visualization overlays written directly over the output image
// (bypass accumulation & tonemap). ReSTIR views require --restir.
enum class DebugViewMode {
    None = 0,               // Normal rendering [Default]
    RestirM = 1,            // Direct reservoir temporal sample count M (heatmap)
    RestirW = 2,            // Direct finalized RIS weight w = wSum/(pr*M) (log scale)
    RestirLight = 3,        // Direct winner light index (golden-ratio hue)
    RestirIndirectM = 4,    // Indirect path reservoir temporal sample count M (heatmap)
    RestirIndirectW = 5,    // Indirect path finalized weight (log scale)
    RestirCoverage = 6,     // Path reservoir validity coverage
    // Aliases
    RestirDiM = RestirM,
    RestirDiW = RestirW,
    RestirDiLight = RestirLight,
    RestirGiM = RestirIndirectM,
    RestirGiW = RestirIndirectW
};

enum class CaptureCameraMode {
    Gaming,   // Full 6-DOF multi-phase trajectory (walk, sprint, jump, twitch flick, ADS zoom, tactical scan) [Default]
    Static,   // Camera position, orientation, and FOV completely stationary (v_cam = 0)
    Rotate,   // Position fixed; continuous pan/tilt/roll angular view shifting
    Translate,// Orientation fixed; continuous linear forward/lateral translation
    Orbit     // Spherical orbit around scene bounding center
};

struct Config {
    PipelineType pipeline_type = PipelineType::Wavefront; // Default: Wavefront Path Tracing
    WavefrontSortMode wavefront_sort_mode = WavefrontSortMode::Auto; // Default: Scene & hardware adaptive sorting
    bool use_morton = false; // 2D Morton Z-curve mapping for wavefront classification (default: false / linear raster)
    uint32_t macro_tile_size = 0; // Legacy macro-tile cache panning (deprecated in favor of coarse batches)
    uint32_t batch_count = 0;    // Coarse batch count (0 = auto-detect based on GPU profile, 1 = monolithic, 2, 4, 8, etc.)
    uint32_t batch_pixels = 0;   // Coarse batch ray budget in pixels (0 = auto-detect based on GPU profile)
    SecondarySortMode secondary_sort_mode = SecondarySortMode::DirectCoherentK8; // Direct Coherent Ray Generation via Tangent Space Reuse (Xiang et al. 2023, K=8) [Default: 100% coalesced SIMD reads]
    bool enable_macro_blas = false;        // Merge static instance clusters into spatial Macro-BLASes [Default: false on APU to preserve L2 cache locality, opt-in via --macro-blas]
    uint32_t macro_blas_max_tris = 250000; // Maximum geometry expansion budget for Macro-BLAS merging (250k tris ~ 32 MB VRAM)
    uint32_t macro_blas_max_prop_tris = 800; // Maximum prototype triangle count to be considered a prop candidate for merging
    uint32_t macro_blas_target_cluster = 64; // Target instances per spatial cluster cell
    bool streamline_secondary_shading = true; // Streamline secondary bounce shading (1-sample NEE, pure Lambertian BRDF) [Default: true]
    bool distance_clamping = true;            // Scene-scale invariant secondary ray distance clamping [Default: true]
    float max_secondary_distance = 0.0f;      // Override maximum secondary ray distance in world units (0 = automatic scene diameter * 1.25)
    float indirect_clamp = 35.0f;             // Maximum indirect / secondary bounce radiance luminance (0.0 = unlimited / unclamped, default: 35.0)
    uint32_t delta_unroll = 6;                // Max delta-chain unroll depth for smooth dielectrics [Default: 6, 0 = Pure Wavefront]
    uint32_t width = 3840;
    uint32_t height = 2160;
    bool custom_resolution = false; // Set to true when --width or --height is passed explicitly on CLI
    bool fullscreen = true;         // Default: true (fullscreen borderless windowed mode, disable with --windowed)
    bool exclusive_fullscreen = false; // Opt-in hardware exclusive scanout (VK_EXT_full_screen_exclusive); disallows DWM composition and may interrupt HDMI/DP audio
    uint32_t spp = 1;
    uint32_t max_bounces = 4;
    bool custom_bounces = false;    // Set to true when --max-bounces or --bounces is passed explicitly on CLI
    bool adopt_scene_bounces = false; // Adopt sceneDefaultMaxBounces from scene metadata via --scene-bounces (default: false)
    bool early_bounce_cutoff = true;  // Terminate ray tracing passes when remaining active rays fall below threshold [Default: true]
    float early_bounce_cutoff_threshold = 0.005f; // Fraction of initial ray pool for cutoff termination (0.005 = 0.5%) [Default: 0.005]
    uint32_t frame_limit = 0; // 0 = continuous (until window closed or interactive exit)
    uint32_t warmup_frames = 0; // Number of initial frames to discard from benchmark statistics
    float render_scale = 1.0f;
    uint32_t render_width = 0;   // Explicit internal ray tracing render width (0 = derived from render_scale * width)
    uint32_t render_height = 0;  // Explicit internal ray tracing render height (0 = derived from render_scale * height)
    float exposure = 1.0f;

    static float normalizeRenderScale(float s) {
        if (std::abs(s - 0.67f) < 0.004f) return 2.0f / 3.0f;
        if (std::abs(s - 0.59f) < 0.004f) return 1.0f / 1.7f;
        if (std::abs(s - 0.33f) < 0.004f) return 1.0f / 3.0f;
        return s;
    }

    uint32_t getRenderWidth() const {
        if (render_width > 0) return render_width;
        if (render_scale < 1.0f && (upscaler_mode != UpscalerMode::None || upways_superres)) {
            return std::max(1u, static_cast<uint32_t>(std::round(width * normalizeRenderScale(render_scale))));
        }
        return width;
    }
    uint32_t getRenderHeight() const {
        if (render_height > 0) return render_height;
        if (render_scale < 1.0f && (upscaler_mode != UpscalerMode::None || upways_superres)) {
            return std::max(1u, static_cast<uint32_t>(std::round(height * normalizeRenderScale(render_scale))));
        }
        return height;
    }

    bool isUpwaysSuperResActive() const {
        if (upscaler_mode == UpscalerMode::FSR) {
            return false;
        }
        const bool upwaysActive = (denoiser_mode == DenoiserMode::Upways ||
                                   upscaler_mode == UpscalerMode::Upways ||
                                   upways_superres);
        if (!upwaysActive) {
            return false;
        }
        return (getRenderWidth() < width || getRenderHeight() < height ||
                (upscaler_mode == UpscalerMode::Upways && upways_superres));
    }

    // Dynamic Quality Governor & Target Frame Rate Limiter
    uint32_t target_fps = 0;          // 0 = uncapped [Default]
    float target_frame_time_ms = 8.3f; // Target frame time budget in milliseconds [Default: 8.3 ms]
    bool adaptive_spp = false;        // Enable 3-axis dynamic sample rate governor [Default: false]
    uint32_t min_spp = 1;             // Minimum SPP floor [Default: 1]
    uint32_t max_spp = 16;            // Maximum SPP ceiling [Default: 16]
    uint32_t min_bounces = 2;         // Minimum bounce floor [Default: 2]
    uint32_t max_dynamic_bounces = 8; // Maximum bounce ceiling [Default: 8]

    bool headless = false;
    bool benchmark = false;
    bool validation_layers = true;
    bool aces_tonemap = true;
    bool enable_gui = true;              // Show Dear ImGui HUD & control panel overlay [Default: true, disable with --no-gui]
    // High Dynamic Range (HDR) Display
    bool enable_hdr = true;              // Auto-negotiate HDR display formats (scRGB Linear / HDR10 PQ) [Default: true]
    float hdr_peak_nits = 1000.0f;       // Display peak luminance in cd/m^2 (nits) [Default: 1000.0]
    float hdr_paper_white_nits = 200.0f; // Reference paper white luminance in cd/m^2 (nits) [Default: 200.0]
    bool custom_hdr_peak = false;        // Set to true when --hdr-peak is passed explicitly on CLI
    bool enable_refraction = true;
    bool enable_shadows = true;
    bool inline_primary_shadows = true;  // Hybrid direct shadow evaluation via hardware rayQueryEXT (Default: true)
    bool enable_direct_light = true;
    bool reference_mode = false;   // --reference: ground-truth integrator (UBO flag bit 25)
    bool transparent_shadows = false; // --transparent-shadows: dielectrics don't occlude NEE (biased fast mode, UBO bit 26)
    uint32_t rng_seed = 0;         // --seed: RNG frame-counter offset (seed << 20) for independent runs
    bool emissive_geometry_lights = true; // Register emissive instanced geometry as MIS area lights (disable via --no-emissive-geometry-lights)
    bool enable_light_tree = true;       // Hierarchical Light Tree importance sampling for many-light scenes [Default: true]
    bool enable_delta_unroll = true;     // Collapse dielectric transmission via inline rayQuery delta unrolling [Default: true]
    uint32_t max_delta_events = 6;       // Maximum internal delta events to unroll per dielectric vertex (default: 6)
    bool dgc_preprocess = true;          // DGC explicit preprocessing enabled by default (disable via --no-dgc-preprocess)
    bool dgc_batch_preprocess = true;    // Batched DGC preprocessing enabled by default (disable via --no-dgc-batch-preprocess)
    // Denoiser Defaults & Rationale:
    // IMPORTANT: Default is Pure Monte Carlo (DenoiserMode::None).
    // Keeping Pure Monte Carlo as default ensures unbiased, perfectly isotropic 1-SPP noise
    // with zero motion trails during interactive navigation, and seamless progressive convergence (up to 2048 spp)
    // when stationary. Real-time reconstruction is provided via Upways v6.3, ReBLUR v2, or FSR 3.1/4.1.
    DenoiserMode denoiser_mode = DenoiserMode::None;     // Default: Pure Monte Carlo
    bool upways_superres = false;         // Upways Continuous Super-Resolution (e.g. 1080p -> 4K)
    bool upways_heuristic_fallback = false; // Debug bypass: force analytical temporal/spatial heuristic instead of WMMA U-Net + KPN
    std::string upways_weights_path = ""; // Custom path to upways_weights.bin
    UpwaysModel upways_model = UpwaysModel::Auto; // Model architecture: Auto, V6 (WMMA), DeckLite (DP4a)
    UpwaysPrecision upways_precision = UpwaysPrecision::Auto; // WMMA precision tier: Auto (FP8->INT8), Fp8, Int8 (Fp16 falls back to Auto)
    uint32_t upways_band_halo = 24u;         // LR halo overlap rows per side in mGPU Upways Band-Parallel (8..64, multiple of 4; default: 24)
    bool upways_dynamic_band_balance = true; // Dynamic topFraction load balancing in mGPU Upways Band-Parallel [Default: true]
    UpscalerMode upscaler_mode = UpscalerMode::None; // Super-resolution upscaler [Default: None, opt-in via --upscaler]
    FsrVersion fsr_version = FsrVersion::Auto;       // Target FSR version when UpscalerMode::FSR is active [Default: Auto]
    bool upscaler_sharpening = false;                // Enable RCAS sharpening pass [default: false]
    float upscaler_sharpness = 0.0f;                 // RCAS contrast-adaptive sharpness [0.0 - 1.0] (default: 0.0)
    bool enable_indirect_light = true;
    bool progressive_accumulation = true; // Accumulate samples over static frames (uncheck to evaluate real-time noise)
    uint32_t max_accum_frames = 2048;     // Max accumulation frames before freezing stationary render (0 = Unlimited, default: 2048)

    // Neural Radiance Caching (NRC) with Wave32 WMMA 8-level hash grid + Bellman self-training & AMD FSR Radiance Cache 0.9.0 stub
    bool enable_nrc = false;              // Neural Radiance Cache indirect query termination [Default: disabled]
    NrcBackend nrc_backend = NrcBackend::Auto; // Target NRC backend (Auto, NativeWave32, FfxRadianceCache)
    uint32_t nrc_bounce = 2;              // Path bounce depth where NRC terminates tracing and queries cache (default: 2)
    float nrc_train_ratio = 0.04f;        // Ratio of paths (2%-5%, default 0.04 = 4%) continuing tracing for self-training

    // Caustics & Forward Photon Injection (Vulkan 1.4 hardware rayQueryEXT)
    bool enable_caustics = false;         // Enable real-time forward ray-traced caustics [Default: disabled, opt-in via --caustics]
    bool caustics_explicit = false;       // Set to true when --caustics / --no-caustics or UI toggle is explicitly set
    uint32_t caustic_photons = 1048576;   // Number of caustic photons traced per frame (default: 1048576 = 1024x1024)

    // ReSTIR PT Spatio-Temporal Reservoir Resampling
    bool enable_restir = false;           // ReSTIR PT: inline spatiotemporal path-space reservoir resampling [Default: false, opt-in via --restir]
    uint32_t restir_m_cap = 60;           // ReSTIR PT temporal reuse M-cap (spatial taps additionally capped at 8 in-shader; default: 60)
    DebugViewMode debug_view = DebugViewMode::None; // Reservoir debug overlay (requires --restir; see --debug-view)

    uint32_t gpu_index = 0;
    MultiGpuMode mgpu_mode = MultiGpuMode::Off; // Default: Primary GPU (Multi-GPU only when passed via CLI or selected in menu)
    MgpuUpscaleMode mgpu_upscale_mode = MgpuUpscaleMode::PostMerge; // Multi-GPU upscaling topology: PostMerge (Final Frame) or SampleBlend (Merged Frames)
    enum class MgpuTransferMode {
        Host,     // VK_EXT_external_memory_host (Zero-Copy Pinned Host Memory)
        P2P       // Linux DMA-BUF Direct PCIe P2P (Device-Local BAR, high performance default with host fallback)
    };
    MgpuTransferMode mgpu_transfer_mode = MgpuTransferMode::P2P; // Default: P2P Direct BAR (auto-fallback to Host if unsupported or small-BAR)
    bool mgpu_transfer_explicit = false; // Set to true if --mgpu-transfer is explicitly passed on CLI
    AccumFormat accum_format = AccumFormat::RGBA16_SFLOAT; // Default: RGBA16_SFLOAT (Preserve FP16 bandwidth and performance)
    bool explicit_accum_format = false; // Set to true if --accum-format is passed explicitly on CLI
    bool double_buffered_shared_mem = true; // Double-buffered inter-GPU host memory for pipelined DMA transfers
    bool visualize_mgpu_split = false; // Visualize real-time load distribution across Dual GPUs
    bool diagnostic_half_tiles = false; // Benchmark diagnostic: trace only even 64x64 checkerboard tiles on single GPU
    uint32_t tile_size = 64;
    float log_interval_sec = 0.0f; // 0.0 = disabled by default (no console spam); >0.0 logs every N seconds
    bool camera_motion = false;    // Simulate continuous camera motion (e.g. for testing interactive motion artifacts)
    std::string camera_path = "";  // Path to camera trajectory JSON file (waypoints, Catmull-Rom, Bézier)
    bool camera_path_loop = false; // Loop camera path indefinitely
    float camera_path_speed = 1.0f; // Speed multiplier for camera path playback
    float camera_path_freeze_time = -1.0f; // >= 0: hold the camera path at this time (static pose)
    bool animate_objects = true;   // Animate dynamic scene objects (e.g. rotating torus in mirror scene) [Default: true]
    float animation_speed = 1.0f;  // Global animation playback speed multiplier
    float gamepad_deadzone = 0.15f; // Analog stick deadzone threshold [0.01 - 0.50] (default: 0.15)
    float gamepad_sensitivity = 1.0f; // Analog look sensitivity multiplier [0.1 - 5.0] (default: 1.0)
    bool gamepad_invert_y = false;  // Invert vertical (pitch) look axis for gamepads (default: false)
    bool adaptive_speed = true;    // Distance-adaptive camera movement speed (smooth approach to focus) [Default: true]
    bool test_scene_switching = false; // Run headless dynamic scene switching verification test
    bool test_dynamic_options = false; // Run headless dynamic runtime GUI option toggling verification test
    float demo_cycle_seconds = 0.0f;   // >0: automatically cycle through all discovered scenes every N seconds
    bool demo_camera = false;          // Use per-scene authored or geometry-aware animated demo camera
    float demo_orbit_degrees = 0.0f;   // >0: override orbit arc angle (deg) for standalone subjects (also enables demo_camera)
    bool demo_motion_continuous = true;  // true = continuous slow motion (default); false = Hold->Glide->Hold for Pure MC convergence
    bool mini_hud = true;              // Show compact top-left FPS counter, model details, and frame time graph when GUI is hidden [Default: true, disable with --no-mini-hud]

    // Camera view overrides (useful for headless testing & reproducible framing)
    std::optional<glm::vec3> camera_pos;
    std::optional<glm::vec3> camera_target;
    std::optional<glm::vec3> camera_up;
    std::optional<float> camera_fov;

    std::string scene_path = "";
    std::string hdri_path = "";
    bool custom_hdri = false; // User explicitly provided --hdri on CLI (do not auto-override during scene changes)
    bool hdri_ground_projection = false;
    bool hdri_ground_explicit = false;
    bool hdri_strip_backdrop = false;
    bool hdri_keep_backdrop_explicit = false;
    float hdri_rotation_deg = 0.0f;
    float hdri_intensity = 1.0f;
    float hdri_dome_height = 0.0f;   // 0 = auto from focal bounds
    float hdri_dome_radius = 0.0f;   // 0 = auto from focal bounds
    float hdri_shadow_strength = 1.0f;
    std::string dump_frame_path = "";
    std::string dump_ui_path = "";
    std::string dump_hdr_path = "";
    std::string dump_stats_path = "";
    bool dump_8bit_png = false; // Save dumped PNG frames as 8-bit instead of default 10/16-bit (conforms to single-negation rule)

    // ML Neural Reconstruction Dataset Capture (Upways PTTD v3)
    std::string capture_training_data_dir = "";
    uint32_t capture_frames = 0;
    uint32_t capture_input_spp = 1;
    uint32_t capture_reference_spp = 256;
    bool capture_normals = true;
    uint32_t capture_channels = 24; // 16, 19, 20, 23, 24 (PTTD v3), 32 (v4), or 44 (PTTD v5)
    CaptureCameraMode capture_camera_mode = CaptureCameraMode::Gaming;
    uint32_t capture_input_width = 0;   // 0 = inherit config.width * render_scale
    uint32_t capture_input_height = 0;  // 0 = inherit config.height * render_scale
    uint32_t capture_ref_width = 0;     // 0 = inherit config.width
    uint32_t capture_ref_height = 0;    // 0 = inherit config.height
    uint32_t capture_halton_length = 32; // Halton jitter phase cycle length

    // Asset Ingestion & Point Instancing
    float instance_density = 1.0f; // Scale factor for point instancing (0.0 to 1.0, default: 1.0)
    float cull_distance = 0.0f;    // Max distance in meters from camera to cull instances (0 = disabled)

    // Streaming World Options (active when --scene selects open-world, bvh-stress-*, cooked dir, or USD payload stage)
    std::string cook_world_dir = "";     // Optional offline cook target directory (--cook-world <dir>)
    int32_t world_load_radius = 2;       // Sector load radius in sectors (2 -> 5x5 = 25 sectors around camera)
    float world_sector_size = 160.0f;    // Sector width/depth in meters (default: 160.0 m)
    uint32_t world_horizon_cascades = 6; // Cascaded horizon LOD rings beyond LOD 0 (default: 6 -> ~25+ km draw distance, 0 = disabled)
    uint32_t world_vram_budget_mb = 0;   // Optional soft streaming VRAM budget in MB (0 = unlimited)
    bool world_aerial_perspective = true; // Physical Rayleigh/Mie aerial perspective in open-world mode
    bool world_stochastic_lod = true;     // Hardware 6-bit stochastic RT LOD cross-fade in open-world mode
    float world_lod_error_px = 1.0f;      // Target screen-space geometric error threshold (px) for GPU DAG cut
    uint32_t world_cluster_debug_mode = 0u; // 0 = Off, 1 = DAG LOD Levels, 2 = Cluster IDs
    bool world_proxy_bvh = true;          // Dual-TLAS Detail/Proxy BVH split for bounce >= 1 & distant shadow rays
    bool world_partitioned_cell_bvh = true; // Grounded per-tile spatial cell forest BLASes for close/midground rings
    uint32_t world_dynamic_swarm = 0;     // Opt-in GPU-animated pure-geometry dynamic swarm instances per LOD 0 sector (0 = off)
    uint32_t world_deform_meshes = 0;     // Number of unique DynamicUpdatable BLASes deformed on GPU each frame (0..512)
    uint32_t world_deform_rebuild_cadence = 0; // Periodic full BLAS rebuild cadence in frames for deforming meshes (0 = pure refit)
    std::string world_time = "day";       // Open-world time-of-day preset: "day" | "dusk" | "night"
    int32_t world_lights_per_sector = -1; // Local lights per LOD 0 sector (-1 = auto: 0 for day, 8 for dusk/night)
    bool world_time_explicit = false;
    bool world_radius_explicit = false;
    bool world_sector_size_explicit = false;
    bool world_cascades_explicit = false;
    std::string bvh_blas_policy = "fast-trace"; // Static BLAS build policy: "fast-trace" (H-PLOC) | "fast-build" (LBVH)
    std::string bvh_tlas_policy = "auto";       // TLAS build policy: "auto" (scale-aware) | "fast-trace" (H-PLOC) | "fast-build" (LBVH)
    uint32_t bvh_tlas_fast_build_threshold = 65536; // Dynamic TLAS instance capacity threshold for auto -> fast-build (LBVH)
    bool bvh_force_tlas_rebuild = false;        // Force per-frame TLAS compaction + rebuild for steady-state stress profiling

    static Config parse(int argc, char* argv[]);
    static void printUsage(const char* progName);

    // Single source of truth for the DGC compute execution-set kill-switch policy.
    // Set via --dgc-execset / --no-dgc-execset (which export PATHWAYS_DGC_EXECSET);
    // default policy is disabled (multi-dispatch indirect), opt-in via --dgc-execset.
    // Also honors legacy kill-switches PATHWAYS_DISABLE_MATERIAL_DGC and
    // PATHWAYS_DISABLE_DGC_EXECSET.
    static bool dgcExecSetRequested();
};

} // namespace pathways
