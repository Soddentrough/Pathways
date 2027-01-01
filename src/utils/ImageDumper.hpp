#pragma once

#include <string>
#include <vector>
#include <array>
#include <cstdint>
#include <future>

namespace pathways {

struct FrameStats {
    // Platform & System Details
    std::string os_name = "Unknown";
    std::string kernel_version = "";
    std::string cpu_model = "";
    double ram_total_gb = 0.0;

    // Primary GPU Hardware Specs
    std::string gpu_name;
    std::string topology_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    std::string driver_version_str = "";
    std::string vulkan_api_str = "";
    std::string device_type_str = "Unknown";
    std::string arch_name = "Unknown";
    std::string short_arch = "GPU";
    std::string ray_accelerator_name = "Unknown";
    double total_vram_mb = 0.0;
    double vram_used_mb = 0.0;
    double vram_budget_mb = 0.0;

    // Secondary GPU & Multi-GPU Topology
    std::string secondary_gpu_name = "";
    std::string secondary_arch_name = "";
    std::string mgpu_interconnect_str = "N/A";
    std::string mgpu_mode_str = "off";
    std::string mgpu_transfer_mode_str = "N/A";
    bool is_mgpu_active = false;
    bool visualize_mgpu_split = false;

    // Live Hardware Telemetry
    std::string primary_pci_link = "PCIe N/A";
    std::string primary_pci_speed = "";
    uint32_t primary_pci_width = 0;
    std::string primary_pci_max_speed = "";
    uint32_t primary_pci_max_width = 0;
    bool primary_pci_degraded = false;
    std::string primary_pci_degraded_reason = "";
    uint32_t primary_gpu_clock_mhz = 0;
    uint32_t primary_gpu_temp_c = 0;

    std::string secondary_pci_link = "";
    std::string secondary_pci_speed = "";
    uint32_t secondary_pci_width = 0;
    std::string secondary_pci_max_speed = "";
    uint32_t secondary_pci_max_width = 0;
    bool secondary_pci_degraded = false;
    std::string secondary_pci_degraded_reason = "";
    uint32_t secondary_gpu_clock_mhz = 0;
    uint32_t secondary_gpu_temp_c = 0;

    // Vulkan & Hardware RT Support Levels
    // Defaults are deliberately "unknown/false/0": a field that was never wired to
    // a queried device property must never masquerade as a confirmed capability
    // (see codebase_sota_review.md remediation note on FrameStats defaults).
    bool has_hw_rt = false;
    bool has_rt_pipeline = false;
    bool has_ray_query = false;
    bool has_as = false;
    bool has_bda = false;
    bool has_dho = false;
    uint32_t rt_handle_size = 0;
    uint32_t rt_base_align = 0;
    uint32_t rt_handle_align = 0;
    uint32_t rt_max_recursion = 0;
    bool has_dgc = false;
    bool dgc_preprocess = false;
    uint32_t dgc_max_tokens = 0;
    uint32_t dgc_max_sequences = 0;
    uint32_t dgc_max_stride = 0;
    bool has_subgroup_control = false;
    uint32_t subgroup_size = 0;
    bool has_dynamic_rendering = false;
    bool has_timeline_semaphores = false;
    bool has_sync2 = false;
    bool has_cooperative_matrix = false;
    bool has_shader_int8 = false;
    bool has_shader_float8 = false;
    bool has_int8_coop_matrix = false;
    bool has_fp8_coop_matrix = false;
    bool has_fp16_coop_matrix = false;
    bool supports_upways_wmma = false;
    bool supports_upways = false;
    bool has_mutable_descriptor_type = false;
    bool supports_fsr3 = false;
    bool supports_fsr4 = false;
    bool supports_fsr_rr = false;
    bool supports_fsr_rc = false;

    // Engine Settings & Configuration
    std::string pipeline_type_str = "wavefront";
    uint32_t width = 0;
    uint32_t height = 0;
    std::string denoiser_mode_str = "None";
    bool enable_nrc = false;
    std::string upscaler_mode_str = "None";
    std::string upways_model_str = "none";
    std::string upways_version_str = "none";
    std::string upways_precision_str = "none";
    std::string upways_weights_file = "";
    std::vector<std::string> compare_model_labels;
    int current_compare_model_index = -1;
    bool ab_has_pinned_a = false;
    std::string ab_pinned_a_label = "";
    float render_scale = 1.0f;
    uint32_t spp = 0;
    uint32_t max_bounces = 0;
    uint32_t target_fps = 0;
    bool adaptive_spp = false;
    uint32_t dynamic_spp = 1;
    uint32_t dynamic_bounces = 4;
    uint32_t checkerboard_tile_size = 64;
    bool enable_direct_light = true;
    bool enable_indirect_light = true;
    bool enable_refraction = true;
    bool enable_shadows = true;
    bool aces_tonemap = true;
    bool enable_caustics = false;
    bool caustics_active = false;
    bool has_dielectrics = false;
    uint32_t caustic_photons = 0;
    // HDR Display Pipeline Telemetry
    std::string swapchain_format_str = "B8G8R8A8_UNORM";
    std::string swapchain_color_space_str = "SRGB_NONLINEAR";
    std::string hdr_mode_str = "SDR";
    bool is_hdr_display = false;
    float hdr_peak_nits = 1000.0f;
    float hdr_paper_white_nits = 200.0f;
    std::string scene_path = "";
    uint32_t num_triangles = 0;
    uint64_t num_instanced_triangles = 0;
    uint32_t num_instances = 0;
    uint32_t num_spheres = 0;
    uint32_t num_materials = 0;
    uint32_t num_lights = 0;
    uint32_t num_textures = 0;
    std::string hdri_path = "";
    float cam_pos[3] = {0, 0, 0};
    float cam_yaw = 0.0f;
    float cam_pitch = 0.0f;
    float cam_fov = 45.0f;

    // Scene Authoring Metadata & Fallback Tracking
    bool has_scene_metadata = false;
    std::string scene_source_format = "";
    uint32_t scene_default_spp = 0;
    uint32_t scene_default_max_bounces = 0;
    uint32_t scene_default_width = 0;
    uint32_t scene_default_height = 0;
    bool has_fallback_sun = false;
    std::vector<std::string> scene_warnings;

    // Dynamic Scene Loading Telemetry
    bool is_scene_loading = false;
    std::string loading_scene_name = "";
    float loading_elapsed_sec = 0.0f;

    // Real-Time Performance & Benchmark Metrics
    uint32_t total_frames = 0;
    uint32_t total_samples = 0;
    double current_frame_time_ms = 0.0;
    double current_fps = 0.0;
    double avg_frame_time_ms = 0.0;
    double min_frame_time_ms = 0.0;
    double max_frame_time_ms = 0.0;
    double std_dev_frame_time_ms = 0.0;
    double avg_fps = 0.0;
    double presentation_time_ms = 0.0;
    double presentation_fps = 0.0;
    double avg_presentation_fps = 0.0;
    double rays_per_second = 0.0;
    uint32_t validation_errors = 0;
    double target_frame_time_ms = 8.3;
    bool target_achieved = false; // true if avg_frame_time_ms < target_frame_time_ms
    bool accumulation_complete = false;
    uint32_t max_accum_frames = 2048;
    bool is_animating = false;
    std::string last_screenshot_path = "";
    float screenshot_notification_timer = 0.0f;
    std::string ab_toast_title = "";
    std::string ab_toast_detail = "";
    float ab_toast_timer = 0.0f;

    // GPU Timestamp Profiler Breakdown
    double primary_gpu_time_ms = 0.0;
    double secondary_gpu_time_ms = 0.0;
    double tonemap_time_ms = 0.0;
    double upways_time_ms = 0.0;
    double caustics_time_ms = 0.0;
    double nrc_train_ms = 0.0;
    double nrc_infer_ms = 0.0;
    double nrc_resolve_ms = 0.0;
    double nrc_total_ms = 0.0;
    double fsr_prep_ms = 0.0;
    double fsr_upscale_ms = 0.0;
    double fsr_total_ms = 0.0;
    // Per-dispatch denoiser GPU timings (ms):
    double denoise_pass_ms[5] = { 0.0, 0.0, 0.0, 0.0, 0.0 };
    std::array<std::string, 5> denoise_pass_names = {
        "pass0", "pass1", "pass2", "pass3", "pass4"
    };
    struct DenoiserProfilerStats {
        bool valid = false;
        std::string mode = "none"; // "upways", "ffx_ray_regeneration", or "none"
        double temporal_ms = 0.0;
        double neural_guide_ms = 0.0;
        double atrous_step2_ms = 0.0;
        double atrous_step6_ms = 0.0;
        double upscale_resolve_ms = 0.0;
        double history_copy_ms = 0.0;
        double total_pass_ms = 0.0;
        double outer_envelope_ms = 0.0;
    };
    DenoiserProfilerStats denoiser_profiler_stats;
    double pcie_transfer_time_ms = 0.0;

    // Multi-GPU Interconnect & Async Queue Telemetry
    size_t mgpu_sec_to_prim_bytes = 0;
    size_t mgpu_prim_to_sec_bytes = 0;
    double mgpu_sec_to_prim_gbps = 0.0;
    double mgpu_prim_to_sec_gbps = 0.0;
    bool mgpu_async_merge_active = false;
    double mgpu_async_merge_time_ms = 0.0;
    double mgpu_skew_ms = 0.0;
    float mgpu_imbalance_pct = 0.0f;
    int mgpu_bottleneck_gpu = -1;

    // Wavefront Sub-Pass & Bounce Breakdown
    struct BounceProfile {
        uint32_t bounce = 0;
        double shade_ms = 0.0;
        double shadow_ms = 0.0;
        double intersect_ms = 0.0;
        uint32_t active_rays = 0;
        uint32_t shadow_rays = 0;
        uint32_t next_rays = 0;
        uint32_t diff_rays = 0;
        uint32_t diel_rays = 0;
        uint32_t cond_rays = 0;
        uint32_t comp_rays = 0;
        uint32_t emis_rays = 0;
        uint32_t pass_rays = 0;
    };

    struct WavefrontProfilingStats {
        bool valid = false;
        double total_ms = 0.0;
        double classify_ms = 0.0;
        double resolve_ms = 0.0;
        double di_reuse_ms = 0.0;
        double di_reuse_shadow_ms = 0.0;
        double gi_reuse_ms = 0.0;
        double gi_reuse_shadow_ms = 0.0;
        std::vector<BounceProfile> bounces;
        double queue_memory_footprint_mb = 0.0;
        double estimated_vram_traffic_mb = 0.0;
        std::string sort_mode_str = "none";
        std::string secondary_sort_mode_str = "none";
    };
    WavefrontProfilingStats wavefront_stats;

    // Tallied unique configurations breakdown
    struct StageBounceSummary {
        uint32_t bounce = 0;
        double shade_ms = 0.0;
        double shadow_ms = 0.0;
        double intersect_ms = 0.0;
        double total_bounce_ms = 0.0;
        uint64_t active_rays = 0;
        uint64_t rays_left = 0;
        uint64_t shadow_rays = 0;
    };

    struct PipelineStagesSummary {
        bool is_wavefront = false;
        double ray_tracing_pass_ms = 0.0;
        double classify_ms = 0.0;
        double di_reuse_ms = 0.0;
        double gi_reuse_ms = 0.0;
        uint64_t primary_rays = 0;
        std::vector<StageBounceSummary> bounces;
        double denoiser_upscale_ms = 0.0;
        std::string denoiser_mode = "none";
        double denoise_pass_ms[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        double tonemap_ms = 0.0;
    };

    struct ConfigTallySummary {
        std::string label;
        uint32_t frame_count = 0;
        double avg_frame_time_ms = 0.0;
        double min_frame_time_ms = 0.0;
        double max_frame_time_ms = 0.0;
        double std_dev_frame_time_ms = 0.0;
        double avg_fps = 0.0;
        double primary_gpu_time_ms = 0.0;
        double secondary_gpu_time_ms = 0.0;
        double tonemap_time_ms = 0.0;
        double upways_time_ms = 0.0;
        double gigarays_per_second = 0.0;
        double target_frame_time_ms = 8.3;
        bool target_achieved = false;
        double blas_build_time_ms = 0.0;
        double blas_size_kb = 0.0;
        uint32_t blas_triangles = 0;
        uint64_t num_instanced_triangles = 0;
        double tlas_build_time_ms = 0.0;
        double tlas_size_kb = 0.0;
        uint32_t tlas_instances = 0;
        double sec_blas_build_time_ms = 0.0;
        double sec_blas_size_kb = 0.0;
        double sec_tlas_build_time_ms = 0.0;
        double sec_tlas_size_kb = 0.0;
        uint32_t tlas_gpu_updates = 0;
        PipelineStagesSummary pipeline_stages;
    };
    std::vector<ConfigTallySummary> configurations_breakdown;

    // Acceleration Structure Telemetry
    double blas_build_time_ms = 0.0;
    double blas_size_kb = 0.0;
    uint32_t blas_triangles = 0;
    double tlas_build_time_ms = 0.0;
    double tlas_size_kb = 0.0;
    uint32_t tlas_instances = 0;
    double sec_blas_build_time_ms = 0.0;
    double sec_blas_size_kb = 0.0;
    double sec_tlas_build_time_ms = 0.0;
    double sec_tlas_size_kb = 0.0;
    uint32_t tlas_gpu_updates = 0;

    struct TlasDomainTelemetry {
        std::string effective_policy = "fast-trace (H-PLOC)";
        uint32_t updates = 0;
        uint32_t active_instances = 0;
        uint32_t total_instances = 0;
        uint32_t capacity = 0;
        double tlas_size_kb = 0.0;
        double scratch_size_kb = 0.0;
        double prep_mean_ms = 0.0;
        double prep_p95_ms = 0.0;
        double prep_p99_ms = 0.0;
        double prep_max_ms = 0.0;
        double build_mean_ms = 0.0;
        double build_p95_ms = 0.0;
        double build_p99_ms = 0.0;
        double build_max_ms = 0.0;
        double cpu_compact_mean_ms = 0.0;
        double cpu_compact_p99_ms = 0.0;
        double cpu_compact_max_ms = 0.0;
    };

    struct BvhTelemetry {
        std::string blas_build_policy = "fast-trace (H-PLOC)";
        std::string tlas_build_policy = "fast-trace (H-PLOC)";
        double uncompacted_blas_kb = 0.0;
        double compacted_blas_kb = 0.0;
        double blas_compaction_ratio = 0.0;
        double blas_bytes_per_tri = 0.0;
        double peak_scratch_kb = 0.0;
        uint64_t async_blas_batches = 0;
        double async_blas_gpu_build_mean_ms = 0.0;
        double async_blas_gpu_build_p95_ms = 0.0;
        double async_blas_gpu_build_p99_ms = 0.0;
        double async_blas_gpu_build_max_ms = 0.0;
        double async_blas_gpu_compact_mean_ms = 0.0;
        double async_blas_gpu_compact_p95_ms = 0.0;
        double async_blas_gpu_compact_p99_ms = 0.0;
        double async_blas_gpu_compact_max_ms = 0.0;
        TlasDomainTelemetry detail_tlas;
        TlasDomainTelemetry proxy_tlas;
    };
    BvhTelemetry bvh_telemetry;

    // Open-World Streaming Telemetry
    struct OpenWorldStreamingTelemetry {
        bool active = false;
        std::string world_source = "";
        double cam_world_pos[3] = {0.0, 0.0, 0.0};
        double world_origin[3] = {0.0, 0.0, 0.0};
        int32_t cam_sector[2] = {0, 0};
        uint32_t active_sectors = 0;
        uint32_t generating_sectors = 0;
        uint32_t streaming_sectors = 0;
        uint32_t resident_sectors = 0;
        uint32_t high_res_sectors = 0;
        uint32_t active_horizon_tiles = 0;
        uint32_t resident_horizon_tiles = 0;
        uint32_t visible_horizon_tiles = 0;
        uint64_t horizon_swaps_total = 0;
        uint32_t active_cross_fades = 0;
        uint64_t cross_fades_completed = 0;
        double horizon_draw_dist_km = 0.0;
        uint32_t active_cluster_groups = 0;
        uint32_t fine_clusters_resident = 0;
        uint64_t cluster_promotions = 0;
        uint64_t cluster_demotions = 0;
        uint32_t active_dag_nodes = 0;
        uint32_t shared_prototype_blases = 0;
        uint32_t shared_grove_blases = 0;
        uint32_t detail_cell_blases = 0;
        uint32_t proxy_cell_blases = 0;
        uint32_t proxy_tlas_instances = 0;
        uint32_t forest_grove_instances = 0;
        uint64_t visible_trees = 0;
        uint64_t viewport_trees = 0;
        uint64_t sectors_loaded_total = 0;
        uint64_t sectors_unloaded_total = 0;
        uint64_t origin_rebases_total = 0;
        uint32_t meshes_queued = 0;
        uint32_t meshes_in_flight = 0;
        uint32_t meshes_resident = 0;
        uint32_t textures_queued = 0;
        uint32_t textures_in_flight = 0;
        uint32_t textures_resident = 0;
        uint64_t meshes_evicted_total = 0;
        uint64_t textures_evicted_total = 0;
        double tracked_vram_mb = 0.0;
        double soft_vram_budget_mb = 0.0;
    };
    OpenWorldStreamingTelemetry open_world;
};

class ImageDumper {
public:
    static bool savePNG(const std::string& filepath, uint32_t width, uint32_t height, const uint8_t* rgbaPixels);
    static bool savePNG16(const std::string& filepath, uint32_t width, uint32_t height, const uint16_t* rgba16Pixels);
    static std::future<bool> savePNGAsync(const std::string& filepath, uint32_t width, uint32_t height, std::vector<uint8_t> rgbaPixels);
    static std::future<bool> savePNG16Async(const std::string& filepath, uint32_t width, uint32_t height, std::vector<uint16_t> rgba16Pixels);
    static bool saveEXR(const std::string& filepath, uint32_t width, uint32_t height, const float* rgbaFloatPixels);
    static bool savePTTD(const std::string& filepath, uint32_t width, uint32_t height,
                         uint32_t channels, uint32_t dataType, uint32_t frameIndex, uint32_t spp,
                         const void* payloadData, size_t payloadBytes,
                         float fovDeg = 45.0f, float aspectRatio = 16.0f / 9.0f,
                         const float camPos[3] = nullptr,
                         const float jitterXY[2] = nullptr);
    static bool saveStatsJSON(const std::string& filepath, const FrameStats& stats);
    static std::string generateDefaultTelemetryPath();
};

} // namespace pathways
