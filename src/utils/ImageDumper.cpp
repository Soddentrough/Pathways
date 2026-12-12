#include "utils/ImageDumper.hpp"
#include "core/Logger.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#define TINYEXR_USE_MINIZ 0
#define TINYEXR_USE_THREAD 1
#define TINYEXR_MAX_THREADS 16
#include <zlib.h>
#define TINYEXR_IMPLEMENTATION
#include "tinyexr.h"

#include <fstream>
#include <filesystem>
#include <format>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>

namespace pathways {

bool ImageDumper::savePNG(const std::string& filepath, uint32_t width, uint32_t height, const uint8_t* rgbaPixels) {
    if (!rgbaPixels || width == 0 || height == 0) {
        Logger::error("Invalid image buffer passed to savePNG");
        return false;
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    int stride = static_cast<int>(width * 4);
    int res = stbi_write_png(filepath.c_str(), static_cast<int>(width), static_cast<int>(height), 4, rgbaPixels, stride);
    if (res != 0) {
        Logger::info("Successfully dumped LDR PNG frame to: {}", filepath);
        return true;
    } else {
        Logger::error("Failed to write PNG to: {}", filepath);
        return false;
    }
}

bool ImageDumper::savePNG16(const std::string& filepath, uint32_t width, uint32_t height, const uint16_t* rgba16Pixels) {
    if (!rgba16Pixels || width == 0 || height == 0) {
        Logger::error("Invalid image buffer passed to savePNG16");
        return false;
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    // Each row in PNG begins with a 1-byte filter type (0 = None), followed by width * 4 * 2 bytes of RGBA16 in Network Byte Order (Big-Endian).
    const size_t rowBytes = 1 + static_cast<size_t>(width) * 4 * 2;
    const size_t rawSize = rowBytes * height;
    std::vector<uint8_t> rawData(rawSize);

    for (uint32_t y = 0; y < height; ++y) {
        size_t rowOffset = static_cast<size_t>(y) * rowBytes;
        rawData[rowOffset] = 0; // Filter: None
        uint8_t* dst = &rawData[rowOffset + 1];
        const uint16_t* src = &rgba16Pixels[static_cast<size_t>(y) * width * 4];
        for (uint32_t x = 0; x < width * 4; ++x) {
            uint16_t val = src[x];
            *dst++ = static_cast<uint8_t>((val >> 8) & 0xFF); // Big-endian high byte
            *dst++ = static_cast<uint8_t>(val & 0xFF);        // Big-endian low byte
        }
    }

    // Compress raw scanlines with zlib
    uLongf destLen = compressBound(static_cast<uLong>(rawSize));
    std::vector<uint8_t> compressedData(destLen);
    if (compress(compressedData.data(), &destLen, rawData.data(), static_cast<uLong>(rawSize)) != Z_OK) {
        Logger::error("zlib compression failed for 16-bit PNG");
        return false;
    }

    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        Logger::error("Failed to open file for writing 16-bit PNG: {}", filepath);
        return false;
    }

    auto toBigEndian32 = [](uint32_t v) -> uint32_t {
        return ((v & 0x000000FFu) << 24) |
               ((v & 0x0000FF00u) << 8)  |
               ((v & 0x00FF0000u) >> 8)  |
               ((v & 0xFF000000u) >> 24);
    };

    // 1. PNG Signature
    const uint8_t pngSig[8] = { 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
    out.write(reinterpret_cast<const char*>(pngSig), 8);

    auto writeChunk = [&out, &toBigEndian32](const char type[4], const uint8_t* data, uint32_t length) {
        uint32_t lenBE = toBigEndian32(length);
        out.write(reinterpret_cast<const char*>(&lenBE), 4);
        out.write(type, 4);
        if (length > 0 && data) {
            out.write(reinterpret_cast<const char*>(data), length);
        }
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, reinterpret_cast<const Bytef*>(type), 4);
        if (length > 0 && data) {
            crc = crc32(crc, reinterpret_cast<const Bytef*>(data), length);
        }
        uint32_t crcBE = toBigEndian32(static_cast<uint32_t>(crc));
        out.write(reinterpret_cast<const char*>(&crcBE), 4);
    };

    // 2. IHDR chunk (13 bytes)
    uint8_t ihdr[13];
    uint32_t wBE = toBigEndian32(width);
    uint32_t hBE = toBigEndian32(height);
    std::memcpy(&ihdr[0], &wBE, 4);
    std::memcpy(&ihdr[4], &hBE, 4);
    ihdr[8] = 16; // Bit depth: 16
    ihdr[9] = 6;  // Color type: RGBA (Truecolor with alpha)
    ihdr[10] = 0; // Compression method: Deflate
    ihdr[11] = 0; // Filter method: Standard
    ihdr[12] = 0; // Interlace: None
    writeChunk("IHDR", ihdr, 13);

    // 3. IDAT chunk(s) (split into 64KB blocks for robust compatibility across PNG decoders)
    constexpr size_t MAX_IDAT_CHUNK = 65536;
    size_t remaining = destLen;
    size_t offset = 0;
    while (remaining > 0) {
        uint32_t chunkSize = static_cast<uint32_t>(std::min(remaining, MAX_IDAT_CHUNK));
        writeChunk("IDAT", compressedData.data() + offset, chunkSize);
        offset += chunkSize;
        remaining -= chunkSize;
    }

    // 4. IEND chunk
    writeChunk("IEND", nullptr, 0);

    out.close();
    Logger::info("Successfully dumped 10/16-bit PNG frame to: {}", filepath);
    return true;
}

std::future<bool> ImageDumper::savePNGAsync(const std::string& filepath, uint32_t width, uint32_t height, std::vector<uint8_t> rgbaPixels) {
    return std::async(std::launch::async, [filepath, width, height, pixels = std::move(rgbaPixels)]() {
        return ImageDumper::savePNG(filepath, width, height, pixels.data());
    });
}

std::future<bool> ImageDumper::savePNG16Async(const std::string& filepath, uint32_t width, uint32_t height, std::vector<uint16_t> rgba16Pixels) {
    return std::async(std::launch::async, [filepath, width, height, pixels = std::move(rgba16Pixels)]() {
        return ImageDumper::savePNG16(filepath, width, height, pixels.data());
    });
}

bool ImageDumper::saveEXR(const std::string& filepath, uint32_t width, uint32_t height, const float* rgbaFloatPixels) {
    if (!rgbaFloatPixels || width == 0 || height == 0) {
        Logger::error("Invalid float image buffer passed to saveEXR");
        return false;
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    // tinyexr SaveEXR:
    // data is float RGBA buffer. save_as_fp16 = 1 (16-bit half) or 0 (32-bit float).
    const char* err = nullptr;
    int res = SaveEXR(rgbaFloatPixels, static_cast<int>(width), static_cast<int>(height), 4, 0 /* 32-bit float */, filepath.c_str(), &err);
    if (res == TINYEXR_SUCCESS) {
        Logger::info("Successfully dumped HDR OpenEXR frame to: {}", filepath);
        return true;
    } else {
        Logger::error("Failed to write EXR to {}: {}", filepath, err ? err : "unknown error");
        if (err) FreeEXRErrorMessage(err);
        return false;
    }
}

std::string ImageDumper::generateDefaultTelemetryPath() {
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm tm_struct{};
#if defined(_WIN32)
    localtime_s(&tm_struct, &now_c);
#else
    localtime_r(&now_c, &tm_struct);
#endif
    char buf[64];
    std::strftime(buf, sizeof(buf), "pathways_telemetry_%Y%m%d_%H%M%S.json", &tm_struct);
    return std::string(buf);
}

bool ImageDumper::saveStatsJSON(const std::string& filepath, const FrameStats& stats) {
    std::filesystem::path p(filepath);
    if (p.has_parent_path() && !p.parent_path().empty()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }

    std::ofstream out(filepath);
    if (!out.is_open()) {
        Logger::error("Failed to open JSON output file: {}", filepath);
        return false;
    }

    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm tm_struct{};
#if defined(_WIN32)
    localtime_s(&tm_struct, &now_c);
#else
    localtime_r(&now_c, &tm_struct);
#endif
    char timeBuf[64];
    std::strftime(timeBuf, sizeof(timeBuf), "%Y-%m-%dT%H:%M:%S%z", &tm_struct);

    out << "{\n"
        << "  \"metadata\": {\n"
        << std::format("    \"timestamp_iso8601\": \"{}\",\n", timeBuf)
        << std::format("    \"timestamp_unix\": {},\n", static_cast<uint64_t>(now_c))
        << "    \"application\": \"Pathways Pure Vulkan 1.4 Path Tracer\",\n"
        << std::format("    \"engine_version\": \"{}\"\n", PATHWAYS_VERSION_STRING)
        << "  },\n"
        << "  \"platform\": {\n"
        << std::format("    \"os\": \"{}\",\n", stats.os_name)
        << std::format("    \"kernel\": \"{}\",\n", stats.kernel_version)
        << std::format("    \"cpu\": \"{}\",\n", stats.cpu_model)
        << std::format("    \"system_ram_gb\": {:.1f}\n", stats.ram_total_gb)
        << "  },\n"
        << "  \"primary_gpu\": {\n"
        << std::format("    \"device_name\": \"{}\",\n", stats.gpu_name)
        << std::format("    \"vendor_id\": \"0x{:04x}\",\n", stats.vendor_id)
        << std::format("    \"device_id\": \"0x{:04x}\",\n", stats.device_id)
        << std::format("    \"device_type\": \"{}\",\n", stats.device_type_str)
        << std::format("    \"driver_version\": \"{}\",\n", stats.driver_version_str)
        << std::format("    \"vulkan_api_version\": \"{}\",\n", stats.vulkan_api_str)
        << std::format("    \"architecture\": \"{}\",\n", stats.arch_name)
        << std::format("    \"short_architecture\": \"{}\",\n", stats.short_arch)
        << std::format("    \"ray_accelerator\": \"{}\",\n", stats.ray_accelerator_name)
        << "    \"pcie\": {\n"
        << std::format("      \"link_status\": \"{}\",\n", stats.primary_pci_link)
        << std::format("      \"active_speed\": \"{}\",\n", stats.primary_pci_speed)
        << std::format("      \"active_width\": {},\n", stats.primary_pci_width)
        << std::format("      \"max_speed\": \"{}\",\n", stats.primary_pci_max_speed)
        << std::format("      \"max_width\": {},\n", stats.primary_pci_max_width)
        << std::format("      \"is_degraded\": {},\n", stats.primary_pci_degraded ? "true" : "false")
        << std::format("      \"degradation_reason\": \"{}\"\n", stats.primary_pci_degraded_reason)
        << "    },\n"
        << "    \"telemetry\": {\n"
        << std::format("      \"clock_mhz\": {},\n", stats.primary_gpu_clock_mhz)
        << std::format("      \"temperature_c\": {}\n", stats.primary_gpu_temp_c)
        << "    },\n"
        << "    \"memory\": {\n"
        << std::format("      \"total_vram_mb\": {:.2f},\n", stats.total_vram_mb)
        << std::format("      \"allocated_vram_mb\": {:.2f},\n", stats.vram_used_mb)
        << std::format("      \"budget_vram_mb\": {:.2f}\n", stats.vram_budget_mb)
        << "    }\n"
        << "  },\n"
        << "  \"secondary_gpu\": {\n"
        << std::format("    \"active\": {},\n", stats.is_mgpu_active ? "true" : "false")
        << std::format("    \"device_name\": \"{}\",\n", stats.secondary_gpu_name)
        << std::format("    \"architecture\": \"{}\",\n", stats.secondary_arch_name)
        << std::format("    \"interconnect\": \"{}\",\n", stats.mgpu_interconnect_str)
        << std::format("    \"mgpu_mode\": \"{}\",\n", stats.mgpu_mode_str)
        << std::format("    \"visualize_load_split\": {},\n", stats.visualize_mgpu_split ? "true" : "false")
        << "    \"pcie\": {\n"
        << std::format("      \"link_status\": \"{}\",\n", stats.secondary_pci_link)
        << std::format("      \"active_speed\": \"{}\",\n", stats.secondary_pci_speed)
        << std::format("      \"active_width\": {},\n", stats.secondary_pci_width)
        << std::format("      \"max_speed\": \"{}\",\n", stats.secondary_pci_max_speed)
        << std::format("      \"max_width\": {},\n", stats.secondary_pci_max_width)
        << std::format("      \"is_degraded\": {},\n", stats.secondary_pci_degraded ? "true" : "false")
        << std::format("      \"degradation_reason\": \"{}\"\n", stats.secondary_pci_degraded_reason)
        << "    },\n"
        << "    \"telemetry\": {\n"
        << std::format("      \"clock_mhz\": {},\n", stats.secondary_gpu_clock_mhz)
        << std::format("      \"temperature_c\": {}\n", stats.secondary_gpu_temp_c)
        << "    }\n"
        << "  },\n"
        << "  \"support_levels\": {\n"
        << "    \"hardware_ray_tracing\": {\n"
        << "      \"mandatory\": true,\n"
        << std::format("      \"vk_khr_ray_query\": {},\n", stats.has_ray_query ? "true" : "false")
        << std::format("      \"vk_khr_acceleration_structure\": {},\n", stats.has_as ? "true" : "false")
        << std::format("      \"vk_khr_buffer_device_address\": {},\n", stats.has_bda ? "true" : "false")
        << std::format("      \"vk_khr_deferred_host_operations\": {},\n", stats.has_dho ? "true" : "false")
        << std::format("      \"vk_khr_ray_tracing_pipeline\": {},\n", stats.has_rt_pipeline ? "true" : "false")
        << "      \"limits\": {\n"
        << std::format("        \"shader_group_handle_size_bytes\": {},\n", stats.rt_handle_size)
        << std::format("        \"shader_group_base_alignment_bytes\": {},\n", stats.rt_base_align)
        << std::format("        \"shader_group_handle_alignment_bytes\": {},\n", stats.rt_handle_align)
        << std::format("        \"max_ray_recursion_depth\": {}\n", stats.rt_max_recursion)
        << "      }\n"
        << "    },\n"
        << "    \"device_generated_commands\": {\n"
        << std::format("      \"supported\": {},\n", stats.has_dgc ? "true" : "false")
        << std::format("      \"explicit_preprocess\": {},\n", stats.dgc_preprocess ? "true" : "false")
        << std::format("      \"max_indirect_commands_token_count\": {},\n", stats.dgc_max_tokens)
        << std::format("      \"max_indirect_sequence_count\": {},\n", stats.dgc_max_sequences)
        << std::format("      \"max_indirect_commands_total_stride\": {}\n", stats.dgc_max_stride)
        << "    },\n"
        << "    \"subgroups\": {\n"
        << std::format("      \"subgroup_size_control\": {},\n", stats.has_subgroup_control ? "true" : "false")
        << std::format("      \"native_subgroup_size\": {}\n", stats.subgroup_size)
        << "    },\n"
        << "    \"core_vulkan_1_4\": {\n"
        << std::format("      \"dynamic_rendering\": {},\n", stats.has_dynamic_rendering ? "true" : "false")
        << std::format("      \"timeline_semaphores\": {},\n", stats.has_timeline_semaphores ? "true" : "false")
        << std::format("      \"synchronization2\": {}\n", stats.has_sync2 ? "true" : "false")
        << "    },\n"
        << "    \"machine_learning_and_cooperative_matrix\": {\n"
        << std::format("      \"vk_khr_cooperative_matrix\": {},\n", stats.has_cooperative_matrix ? "true" : "false")
        << std::format("      \"shader_int8\": {},\n", stats.has_shader_int8 ? "true" : "false")
        << std::format("      \"vk_ext_shader_float8\": {},\n", stats.has_shader_float8 ? "true" : "false")
        << std::format("      \"wmma_int8_coop_matrix\": {},\n", stats.has_int8_coop_matrix ? "true" : "false")
        << std::format("      \"wmma_fp8_coop_matrix\": {},\n", stats.has_fp8_coop_matrix ? "true" : "false")
        << std::format("      \"wmma_fp16_coop_matrix\": {},\n", stats.has_fp16_coop_matrix ? "true" : "false")
        << std::format("      \"supports_upways_wmma\": {},\n", stats.supports_upways_wmma ? "true" : "false")
        << std::format("      \"supports_upways_deck\": {},\n", stats.supports_upways_deck ? "true" : "false")
        << std::format("      \"supports_upways\": {},\n", stats.supports_upways ? "true" : "false")
        << std::format("      \"vk_ext_mutable_descriptor_type\": {},\n", stats.has_mutable_descriptor_type ? "true" : "false")
        << std::format("      \"supports_fsr4_ml\": {}\n", stats.supports_fsr4 ? "true" : "false")
        << "    }\n"
        << "  },\n"
        << "  \"engine_settings\": {\n"
        << std::format("    \"pipeline_type\": \"{}\",\n", stats.pipeline_type_str)
        << std::format("    \"resolution\": [{}, {}],\n", stats.width, stats.height)
        << std::format("    \"denoiser_mode\": \"{}\",\n", stats.denoiser_mode_str)
        << std::format("    \"enable_nrc\": {},\n", stats.enable_nrc ? "true" : "false")
        << std::format("    \"upscaler_mode\": \"{}\",\n", stats.upscaler_mode_str)
        << std::format("    \"upways_model\": \"{}\",\n", stats.upways_model_str)
        << std::format("    \"upways_version\": \"{}\",\n", stats.upways_version_str)
        << std::format("    \"upways_precision\": \"{}\",\n", stats.upways_precision_str)
        << std::format("    \"render_scale\": {:.2f},\n", stats.render_scale)
        << std::format("    \"spp\": {},\n", stats.spp)
        << std::format("    \"max_bounces\": {},\n", stats.max_bounces)
        << std::format("    \"target_fps\": {},\n", stats.target_fps)
        << std::format("    \"adaptive_spp\": {},\n", stats.adaptive_spp ? "true" : "false")
        << std::format("    \"dynamic_spp\": {},\n", stats.dynamic_spp)
        << std::format("    \"dynamic_bounces\": {},\n", stats.dynamic_bounces)
        << std::format("    \"checkerboard_tile_size\": {},\n", stats.checkerboard_tile_size)
        << "    \"shading\": {\n"
        << std::format("      \"direct_lighting\": {},\n", stats.enable_direct_light ? "true" : "false")
        << std::format("      \"indirect_diffuse_gi\": {},\n", stats.enable_indirect_light ? "true" : "false")
        << std::format("      \"dielectric_refraction\": {},\n", stats.enable_refraction ? "true" : "false")
        << std::format("      \"soft_shadows\": {},\n", stats.enable_shadows ? "true" : "false")
        << std::format("      \"aces_tonemapping\": {}\n", stats.aces_tonemap ? "true" : "false")
        << "    },\n"
        << "    \"caustics\": {\n"
        << std::format("      \"enable_caustics\": {},\n", stats.enable_caustics ? "true" : "false")
        << std::format("      \"caustics_active\": {},\n", stats.caustics_active ? "true" : "false")
        << std::format("      \"has_dielectrics\": {},\n", stats.has_dielectrics ? "true" : "false")
        << std::format("      \"caustic_photons\": {}\n", stats.caustic_photons)
        << "    },\n"
        << "    \"display_and_color\": {\n"
        << std::format("      \"hdr_display_active\": {},\n", stats.is_hdr_display ? "true" : "false")
        << std::format("      \"hdr_mode\": \"{}\",\n", stats.hdr_mode_str)
        << std::format("      \"swapchain_format\": \"{}\",\n", stats.swapchain_format_str)
        << std::format("      \"swapchain_color_space\": \"{}\",\n", stats.swapchain_color_space_str)
        << std::format("      \"hdr_peak_nits\": {:.1f},\n", stats.hdr_peak_nits)
        << std::format("      \"hdr_paper_white_nits\": {:.1f}\n", stats.hdr_paper_white_nits)
        << "    },\n";

    std::string safeScenePath = stats.scene_path;
    std::replace(safeScenePath.begin(), safeScenePath.end(), '\\', '/');
    std::string safeHdriPath = stats.hdri_path;
    std::replace(safeHdriPath.begin(), safeHdriPath.end(), '\\', '/');

    out << "    \"scene\": {\n"
        << std::format("      \"path\": \"{}\",\n", safeScenePath)
        << std::format("      \"num_triangles\": {},\n", stats.num_triangles)
        << std::format("      \"num_instanced_triangles\": {},\n", stats.num_instanced_triangles)
        << std::format("      \"num_instances\": {},\n", stats.num_instances)
        << std::format("      \"num_spheres\": {},\n", stats.num_spheres)
        << std::format("      \"num_materials\": {},\n", stats.num_materials)
        << std::format("      \"num_lights\": {},\n", stats.num_lights)
        << std::format("      \"num_textures\": {},\n", stats.num_textures)
        << std::format("      \"hdri_path\": \"{}\",\n", safeHdriPath)
        << std::format("      \"has_scene_metadata\": {},\n", stats.has_scene_metadata ? "true" : "false")
        << std::format("      \"source_format\": \"{}\",\n", stats.scene_source_format)
        << std::format("      \"default_spp\": {},\n", stats.scene_default_spp)
        << std::format("      \"default_max_bounces\": {},\n", stats.scene_default_max_bounces)
        << std::format("      \"has_fallback_sun\": {}\n", stats.has_fallback_sun ? "true" : "false")
        << "    },\n"
        << "    \"camera\": {\n"
        << std::format("      \"position\": [{:.3f}, {:.3f}, {:.3f}],\n", stats.cam_pos[0], stats.cam_pos[1], stats.cam_pos[2])
        << std::format("      \"yaw\": {:.2f},\n", stats.cam_yaw)
        << std::format("      \"pitch\": {:.2f},\n", stats.cam_pitch)
        << std::format("      \"fov\": {:.1f}\n", stats.cam_fov)
        << "    }\n"
        << "  },\n"
        << "  \"performance\": {\n"
        << std::format("    \"current_frame_time_ms\": {:.3f},\n", stats.current_frame_time_ms)
        << std::format("    \"current_fps\": {:.1f},\n", stats.current_fps)
        << std::format("    \"presentation_time_ms\": {:.3f},\n", stats.presentation_time_ms)
        << std::format("    \"presentation_fps\": {:.1f},\n", stats.presentation_fps)
        << std::format("    \"avg_presentation_fps\": {:.1f},\n", stats.avg_presentation_fps)
        << std::format("    \"avg_frame_time_ms\": {:.3f},\n", stats.avg_frame_time_ms)
        << std::format("    \"min_frame_time_ms\": {:.3f},\n", stats.min_frame_time_ms)
        << std::format("    \"max_frame_time_ms\": {:.3f},\n", stats.max_frame_time_ms)
        << std::format("    \"std_dev_frame_time_ms\": {:.3f},\n", stats.std_dev_frame_time_ms)
        << std::format("    \"avg_fps\": {:.1f},\n", stats.avg_fps)
        << std::format("    \"target_frame_time_ms\": {:.2f},\n", stats.target_frame_time_ms)
        << std::format("    \"target_achieved\": {},\n", stats.target_achieved ? "true" : "false")
        << std::format("    \"target_achieved_sub_8ms\": {},\n", stats.target_achieved ? "true" : "false")
        << std::format("    \"rays_per_second\": {:.2e},\n", stats.rays_per_second)
        << std::format("    \"gigarays_per_second\": {:.3f},\n", stats.rays_per_second * 1e-9)
        << "    \"gpu_profiler_breakdown_ms\": {\n"
        << std::format("      \"primary_gpu_time_ms\": {:.3f},\n", stats.primary_gpu_time_ms)
        << std::format("      \"secondary_gpu_time_ms\": {:.3f},\n", stats.secondary_gpu_time_ms)
        << std::format("      \"denoiser_and_upscale_time_ms\": {:.3f},\n", stats.upways_time_ms)
        << std::format("      \"tonemap_and_merge_time_ms\": {:.3f},\n", stats.tonemap_time_ms)
        << std::format("      \"caustics_time_ms\": {:.3f},\n", stats.caustics_time_ms)
        << std::format("      \"nrc_train_ms\": {:.3f},\n", stats.nrc_train_ms)
        << std::format("      \"nrc_infer_ms\": {:.3f},\n", stats.nrc_infer_ms)
        << std::format("      \"nrc_resolve_ms\": {:.3f},\n", stats.nrc_resolve_ms)
        << std::format("      \"nrc_total_ms\": {:.3f},\n", stats.nrc_total_ms)
        << std::format("      \"fsr_prep_ms\": {:.3f},\n", stats.fsr_prep_ms)
        << std::format("      \"fsr_upscale_ms\": {:.3f},\n", stats.fsr_upscale_ms)
        << std::format("      \"fsr_total_ms\": {:.3f},\n", stats.fsr_total_ms)
        << std::format("      \"pcie_transfer_time_ms\": {:.3f}\n", stats.pcie_transfer_time_ms)
        << "    },\n";

    out << "    \"denoise_pass_ms\": ["
        << std::format("{:.3f}, {:.3f}, {:.3f}, {:.3f}, {:.3f}],\n",
                       stats.denoise_pass_ms[0], stats.denoise_pass_ms[1], stats.denoise_pass_ms[2],
                       stats.denoise_pass_ms[3], stats.denoise_pass_ms[4])
        << std::format("    \"denoise_pass_names\": [\"{}\", \"{}\", \"{}\", \"{}\", \"{}\"],\n",
                       stats.denoise_pass_names[0], stats.denoise_pass_names[1], stats.denoise_pass_names[2],
                       stats.denoise_pass_names[3], stats.denoise_pass_names[4]);

    if (stats.denoiser_profiler_stats.valid) {
        const auto& dp = stats.denoiser_profiler_stats;
        out << "    \"denoiser_profiler_breakdown_ms\": {\n"
            << std::format("      \"mode\": \"{}\",\n", dp.mode)
            << std::format("      \"temporal_ms\": {:.3f},\n", dp.temporal_ms)
            << std::format("      \"neural_guide_ms\": {:.3f},\n", dp.neural_guide_ms)
            << std::format("      \"atrous_step2_ms\": {:.3f},\n", dp.atrous_step2_ms)
            << std::format("      \"atrous_step6_ms\": {:.3f},\n", dp.atrous_step6_ms)
            << std::format("      \"upscale_resolve_ms\": {:.3f},\n", dp.upscale_resolve_ms)
            << std::format("      \"history_copy_ms\": {:.3f},\n", dp.history_copy_ms)
            << std::format("      \"total_pass_ms\": {:.3f},\n", dp.total_pass_ms)
            << std::format("      \"outer_envelope_ms\": {:.3f}\n", dp.outer_envelope_ms)
            << "    },\n";
    }

    if (stats.wavefront_stats.valid) {
        out << "    \"wavefront_profiler_breakdown\": {\n"
            << std::format("      \"total_wavefront_time_ms\": {:.3f},\n", stats.wavefront_stats.total_ms)
            << std::format("      \"classify_time_ms\": {:.3f},\n", stats.wavefront_stats.classify_ms)
            << std::format("      \"resolve_time_ms\": {:.3f},\n", stats.wavefront_stats.resolve_ms)
            << std::format("      \"di_reuse_ms\": {:.3f},\n", stats.wavefront_stats.di_reuse_ms)
            << std::format("      \"di_reuse_shadow_ms\": {:.3f},\n", stats.wavefront_stats.di_reuse_shadow_ms)
            << std::format("      \"gi_reuse_ms\": {:.3f},\n", stats.wavefront_stats.gi_reuse_ms)
            << std::format("      \"gi_reuse_shadow_ms\": {:.3f},\n", stats.wavefront_stats.gi_reuse_shadow_ms)
            << std::format("      \"material_sort_mode\": \"{}\",\n", stats.wavefront_stats.sort_mode_str)
            << std::format("      \"secondary_sort_mode\": \"{}\",\n", stats.wavefront_stats.secondary_sort_mode_str)
            << std::format("      \"queue_memory_footprint_mb\": {:.2f},\n", stats.wavefront_stats.queue_memory_footprint_mb)
            << std::format("      \"estimated_vram_traffic_mb\": {:.2f},\n", stats.wavefront_stats.estimated_vram_traffic_mb)
            << "      \"bounces\": [\n";
        for (size_t b = 0; b < stats.wavefront_stats.bounces.size(); ++b) {
            const auto& bp = stats.wavefront_stats.bounces[b];
            out << "        {\n"
                << std::format("          \"bounce\": {},\n", bp.bounce)
                << std::format("          \"shade_ms\": {:.3f},\n", bp.shade_ms)
                << std::format("          \"shadow_ms\": {:.3f},\n", bp.shadow_ms)
                << std::format("          \"intersect_ms\": {:.3f},\n", bp.intersect_ms)
                << std::format("          \"active_rays\": {},\n", bp.active_rays)
                << std::format("          \"shadow_rays\": {},\n", bp.shadow_rays)
                << std::format("          \"next_rays\": {},\n", bp.next_rays)
                << "          \"materials\": {\n"
                << std::format("            \"diffuse_rays\": {},\n", bp.diff_rays)
                << std::format("            \"dielectric_rays\": {},\n", bp.diel_rays)
                << std::format("            \"conductor_rays\": {},\n", bp.cond_rays)
                << std::format("            \"complex_rays\": {},\n", bp.comp_rays)
                << std::format("            \"emissive_rays\": {},\n", bp.emis_rays)
                << std::format("            \"passthrough_rays\": {}\n", bp.pass_rays)
                << "          }\n"
                << (b + 1 < stats.wavefront_stats.bounces.size() ? "        },\n" : "        }\n");
        }
        out << "      ]\n"
            << "    },\n";
    }

    out << "    \"acceleration_structures\": {\n"
        << std::format("      \"blas_build_time_ms\": {:.3f},\n", stats.blas_build_time_ms)
        << std::format("      \"blas_size_kb\": {:.2f},\n", stats.blas_size_kb)
        << std::format("      \"blas_triangles\": {},\n", stats.blas_triangles)
        << std::format("      \"num_instanced_triangles\": {},\n", stats.num_instanced_triangles)
        << std::format("      \"tlas_build_time_ms\": {:.3f},\n", stats.tlas_build_time_ms)
        << std::format("      \"tlas_size_kb\": {:.2f},\n", stats.tlas_size_kb)
        << std::format("      \"tlas_instances\": {},\n", stats.tlas_instances)
        << std::format("      \"secondary_blas_build_time_ms\": {:.3f},\n", stats.sec_blas_build_time_ms)
        << std::format("      \"secondary_blas_size_kb\": {:.2f},\n", stats.sec_blas_size_kb)
        << std::format("      \"secondary_tlas_build_time_ms\": {:.3f},\n", stats.sec_tlas_build_time_ms)
        << std::format("      \"secondary_tlas_size_kb\": {:.2f},\n", stats.sec_tlas_size_kb)
        << std::format("      \"tlas_gpu_updates\": {}\n", stats.tlas_gpu_updates)
        << "    },\n";

    {
        const auto& bt = stats.bvh_telemetry;
        auto writeTlasDomain = [&](const char* name, const FrameStats::TlasDomainTelemetry& t, bool comma) {
            out << std::format("      \"{}\": {{\n", name)
                << std::format("        \"effective_policy\": \"{}\",\n", t.effective_policy)
                << std::format("        \"updates\": {},\n", t.updates)
                << std::format("        \"active_instances\": {},\n", t.active_instances)
                << std::format("        \"total_instances\": {},\n", t.total_instances)
                << std::format("        \"capacity\": {},\n", t.capacity)
                << std::format("        \"tlas_size_kb\": {:.2f},\n", t.tlas_size_kb)
                << std::format("        \"scratch_size_kb\": {:.2f},\n", t.scratch_size_kb)
                << std::format("        \"prep_mean_ms\": {:.4f},\n", t.prep_mean_ms)
                << std::format("        \"prep_p95_ms\": {:.4f},\n", t.prep_p95_ms)
                << std::format("        \"prep_p99_ms\": {:.4f},\n", t.prep_p99_ms)
                << std::format("        \"prep_max_ms\": {:.4f},\n", t.prep_max_ms)
                << std::format("        \"build_mean_ms\": {:.4f},\n", t.build_mean_ms)
                << std::format("        \"build_p95_ms\": {:.4f},\n", t.build_p95_ms)
                << std::format("        \"build_p99_ms\": {:.4f},\n", t.build_p99_ms)
                << std::format("        \"build_max_ms\": {:.4f},\n", t.build_max_ms)
                << std::format("        \"cpu_compact_mean_ms\": {:.4f},\n", t.cpu_compact_mean_ms)
                << std::format("        \"cpu_compact_p99_ms\": {:.4f},\n", t.cpu_compact_p99_ms)
                << std::format("        \"cpu_compact_max_ms\": {:.4f}\n", t.cpu_compact_max_ms)
                << (comma ? "      },\n" : "      }\n");
        };
        out << "    \"bvh_telemetry\": {\n"
            << std::format("      \"blas_build_policy\": \"{}\",\n", bt.blas_build_policy)
            << std::format("      \"tlas_build_policy\": \"{}\",\n", bt.tlas_build_policy)
            << std::format("      \"uncompacted_blas_kb\": {:.2f},\n", bt.uncompacted_blas_kb)
            << std::format("      \"compacted_blas_kb\": {:.2f},\n", bt.compacted_blas_kb)
            << std::format("      \"blas_compaction_ratio\": {:.4f},\n", bt.blas_compaction_ratio)
            << std::format("      \"blas_bytes_per_tri\": {:.2f},\n", bt.blas_bytes_per_tri)
            << std::format("      \"peak_scratch_kb\": {:.2f},\n", bt.peak_scratch_kb)
            << std::format("      \"async_blas_batches\": {},\n", bt.async_blas_batches)
            << std::format("      \"async_blas_gpu_build_mean_ms\": {:.4f},\n", bt.async_blas_gpu_build_mean_ms)
            << std::format("      \"async_blas_gpu_build_p95_ms\": {:.4f},\n", bt.async_blas_gpu_build_p95_ms)
            << std::format("      \"async_blas_gpu_build_p99_ms\": {:.4f},\n", bt.async_blas_gpu_build_p99_ms)
            << std::format("      \"async_blas_gpu_build_max_ms\": {:.4f},\n", bt.async_blas_gpu_build_max_ms)
            << std::format("      \"async_blas_gpu_compact_mean_ms\": {:.4f},\n", bt.async_blas_gpu_compact_mean_ms)
            << std::format("      \"async_blas_gpu_compact_p95_ms\": {:.4f},\n", bt.async_blas_gpu_compact_p95_ms)
            << std::format("      \"async_blas_gpu_compact_p99_ms\": {:.4f},\n", bt.async_blas_gpu_compact_p99_ms)
            << std::format("      \"async_blas_gpu_compact_max_ms\": {:.4f},\n", bt.async_blas_gpu_compact_max_ms);
        writeTlasDomain("detail_tlas", bt.detail_tlas, true);
        writeTlasDomain("proxy_tlas", bt.proxy_tlas, false);
        out << "    },\n";
    }

    if (stats.open_world.active) {
        const auto& ow = stats.open_world;
        out << "    \"open_world\": {\n"
            << std::format("      \"world_source\": \"{}\",\n", ow.world_source)
            << std::format("      \"active_sectors\": {},\n", ow.active_sectors)
            << std::format("      \"resident_sectors\": {},\n", ow.resident_sectors)
            << std::format("      \"active_horizon_tiles\": {},\n", ow.active_horizon_tiles)
            << std::format("      \"visible_horizon_tiles\": {},\n", ow.visible_horizon_tiles)
            << std::format("      \"horizon_draw_dist_km\": {:.2f},\n", ow.horizon_draw_dist_km)
            << std::format("      \"active_cluster_groups\": {},\n", ow.active_cluster_groups)
            << std::format("      \"active_dag_nodes\": {},\n", ow.active_dag_nodes)
            << std::format("      \"shared_prototype_blases\": {},\n", ow.shared_prototype_blases)
            << std::format("      \"shared_grove_blases\": {},\n", ow.shared_grove_blases)
            << std::format("      \"detail_cell_blases\": {},\n", ow.detail_cell_blases)
            << std::format("      \"proxy_cell_blases\": {},\n", ow.proxy_cell_blases)
            << std::format("      \"proxy_tlas_instances\": {},\n", ow.proxy_tlas_instances)
            << std::format("      \"forest_grove_instances\": {},\n", ow.forest_grove_instances)
            << std::format("      \"visible_trees\": {},\n", ow.visible_trees)
            << std::format("      \"viewport_trees\": {},\n", ow.viewport_trees)
            << std::format("      \"meshes_resident\": {},\n", ow.meshes_resident)
            << std::format("      \"tracked_vram_mb\": {:.2f}\n", ow.tracked_vram_mb)
            << "    },\n";
    }

    out << std::format("    \"total_frames\": {},\n", stats.total_frames)
        << std::format("    \"total_accumulated_samples\": {},\n", stats.total_samples)
        << std::format("    \"max_accum_frames\": {},\n", stats.max_accum_frames)
        << std::format("    \"accumulation_complete\": {},\n", stats.accumulation_complete ? "true" : "false")
        << std::format("    \"validation_errors\": {},\n", stats.validation_errors)
        << "    \"configurations_breakdown\": [\n";

    for (size_t i = 0; i < stats.configurations_breakdown.size(); ++i) {
        const auto& c = stats.configurations_breakdown[i];
        out << "      {\n"
             << std::format("        \"label\": \"{}\",\n", c.label)
             << std::format("        \"frame_count\": {},\n", c.frame_count)
             << std::format("        \"avg_frame_time_ms\": {:.3f},\n", c.avg_frame_time_ms)
             << std::format("        \"min_frame_time_ms\": {:.3f},\n", c.min_frame_time_ms)
             << std::format("        \"max_frame_time_ms\": {:.3f},\n", c.max_frame_time_ms)
             << std::format("        \"std_dev_frame_time_ms\": {:.3f},\n", c.std_dev_frame_time_ms)
             << std::format("        \"avg_fps\": {:.1f},\n", c.avg_fps)
             << std::format("        \"primary_gpu_time_ms\": {:.3f},\n", c.primary_gpu_time_ms)
             << std::format("        \"secondary_gpu_time_ms\": {:.3f},\n", c.secondary_gpu_time_ms)
             << std::format("        \"denoiser_and_upscale_time_ms\": {:.3f},\n", c.upways_time_ms)
             << std::format("        \"tonemap_time_ms\": {:.3f},\n", c.tonemap_time_ms)
             << std::format("        \"gigarays_per_second\": {:.3f},\n", c.gigarays_per_second)
             << std::format("        \"target_frame_time_ms\": {:.2f},\n", c.target_frame_time_ms)
             << std::format("        \"target_achieved\": {},\n", c.target_achieved ? "true" : "false")
             << std::format("        \"target_achieved_sub_8ms\": {},\n", c.target_achieved ? "true" : "false")
             << "        \"acceleration_structures\": {\n"
             << std::format("          \"blas_build_time_ms\": {:.3f},\n", c.blas_build_time_ms)
             << std::format("          \"blas_size_kb\": {:.2f},\n", c.blas_size_kb)
             << std::format("          \"blas_triangles\": {},\n", c.blas_triangles)
             << std::format("          \"tlas_build_time_ms\": {:.3f},\n", c.tlas_build_time_ms)
             << std::format("          \"tlas_size_kb\": {:.2f},\n", c.tlas_size_kb)
             << std::format("          \"tlas_instances\": {},\n", c.tlas_instances)
             << std::format("          \"secondary_blas_build_time_ms\": {:.3f},\n", c.sec_blas_build_time_ms)
             << std::format("          \"secondary_blas_size_kb\": {:.2f},\n", c.sec_blas_size_kb)
             << std::format("          \"secondary_tlas_build_time_ms\": {:.3f},\n", c.sec_tlas_build_time_ms)
             << std::format("          \"secondary_tlas_size_kb\": {:.2f},\n", c.sec_tlas_size_kb)
             << std::format("          \"tlas_gpu_updates\": {}\n", c.tlas_gpu_updates)
             << "        },\n"
             << "        \"pipeline_stages_ms\": {\n";
        if (c.pipeline_stages.is_wavefront) {
            out << std::format("          \"classify_ms\": {:.3f},\n", c.pipeline_stages.classify_ms)
                << std::format("          \"di_reuse_ms\": {:.3f},\n", c.pipeline_stages.di_reuse_ms)
                << std::format("          \"gi_reuse_ms\": {:.3f},\n", c.pipeline_stages.gi_reuse_ms);
            if (c.pipeline_stages.primary_rays > 0) {
                out << std::format("          \"primary_rays\": {},\n", c.pipeline_stages.primary_rays);
            }
            out << "          \"bounces\": [\n";
            for (size_t b = 0; b < c.pipeline_stages.bounces.size(); ++b) {
                const auto& bp = c.pipeline_stages.bounces[b];
                out << "            {\n"
                    << std::format("              \"bounce\": {},\n", bp.bounce)
                    << std::format("              \"shade_ms\": {:.3f},\n", bp.shade_ms)
                    << std::format("              \"shadow_ms\": {:.3f},\n", bp.shadow_ms)
                    << std::format("              \"intersect_ms\": {:.3f},\n", bp.intersect_ms)
                    << std::format("              \"total_bounce_ms\": {:.3f},\n", bp.total_bounce_ms)
                    << std::format("              \"active_rays\": {},\n", bp.active_rays)
                    << std::format("              \"rays_left\": {},\n", bp.rays_left)
                    << std::format("              \"shadow_rays\": {}\n", bp.shadow_rays)
                    << (b + 1 < c.pipeline_stages.bounces.size() ? "            },\n" : "            }\n");
            }
            out << "          ],\n";
        } else {
            out << std::format("          \"ray_tracing_pass_ms\": {:.3f},\n", c.pipeline_stages.ray_tracing_pass_ms);
        }
        if (c.pipeline_stages.denoiser_upscale_ms > 0.0005) {
            out << std::format("          \"denoiser_upscale_ms\": {:.3f},\n", c.pipeline_stages.denoiser_upscale_ms)
                << std::format("          \"denoiser_mode\": \"{}\",\n", c.pipeline_stages.denoiser_mode);
            if (c.pipeline_stages.denoiser_mode == "upways") {
                out << std::format("          \"upways_v6_prep_ms\": {:.3f},\n", c.pipeline_stages.denoise_pass_ms[0])
                    << std::format("          \"upways_v6_illum_enc_flow_ms\": {:.3f},\n", c.pipeline_stages.denoise_pass_ms[1])
                    << std::format("          \"upways_v6_dec_head_l0_ms\": {:.3f},\n", c.pipeline_stages.denoise_pass_ms[2])
                    << std::format("          \"upways_v6_hr_resolve_ms\": {:.3f},\n", c.pipeline_stages.denoise_pass_ms[3]);
            }
        }
        out << std::format("          \"tonemap_ms\": {:.3f}\n", c.pipeline_stages.tonemap_ms);
        out << "        }\n"
             << (i + 1 < stats.configurations_breakdown.size() ? "      },\n" : "      }\n");
    }

    out << "    ]\n"
        << "  }\n"
        << "}\n";

    Logger::info("Saved verification statistics JSON to: {}", filepath);
    return true;
}

#pragma pack(push, 1)
struct PTTDHeader {
    char magic[4] = {'P', 'T', 'T', 'D'};
    uint32_t version = 1;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint32_t data_type = 0; // 0 = Float16, 1 = Float32
    uint32_t frame_index = 0;
    uint32_t spp = 1;
    uint64_t payload_byte_size = 0;
    float fov_deg = 45.0f;
    float aspect_ratio = 16.0f / 9.0f;
    float cam_pos[3] = {0.0f, 0.0f, 0.0f};
    char padding[4] = {0};
};
#pragma pack(pop)
static_assert(sizeof(PTTDHeader) == 64, "PTTDHeader must be exactly 64 bytes");

bool ImageDumper::savePTTD(const std::string& filepath, uint32_t width, uint32_t height,
                           uint32_t channels, uint32_t dataType, uint32_t frameIndex, uint32_t spp,
                           const void* payloadData, size_t payloadBytes,
                           float fovDeg, float aspectRatio,
                           const float camPos[3],
                           const float jitterXY[2]) {
    if (!payloadData || width == 0 || height == 0 || channels == 0 || payloadBytes == 0) {
        Logger::error("Invalid tensor payload passed to savePTTD");
        return false;
    }

    std::filesystem::path p(filepath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    auto floatToHalfLe = [](float value) -> uint16_t {
        if (!std::isfinite(value)) {
            return 0u;
        }
        uint32_t bits = 0u;
        std::memcpy(&bits, &value, sizeof(float));
        uint32_t sign = (bits >> 16u) & 0x8000u;
        int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xFFu) - 127 + 15;
        uint32_t mant = bits & 0x007FFFFFu;
        if (exp <= 0) {
            if (exp < -10) {
                return static_cast<uint16_t>(sign);
            }
            mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
            return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13u));
        }
        if (exp >= 31) {
            return static_cast<uint16_t>(sign | 0x7BFFu);
        }
        uint32_t roundedMant = mant + 0x00001000u;
        if (roundedMant & 0x00800000u) {
            roundedMant = 0u;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (roundedMant >> 13u));
    };

    PTTDHeader header;
    header.version = (channels >= 44u)
        ? 5u
        : ((channels == 32u || channels == 12u || channels == 8u)
            ? 4u
            : ((channels >= 23u || jitterXY != nullptr) ? 3u : ((channels == 20u) ? 2u : 1u)));
    header.width = width;
    header.height = height;
    header.channels = channels;
    header.data_type = dataType;
    header.frame_index = frameIndex;
    header.spp = spp;
    header.payload_byte_size = payloadBytes;
    header.fov_deg = fovDeg;
    header.aspect_ratio = aspectRatio;
    if (camPos) {
        header.cam_pos[0] = camPos[0];
        header.cam_pos[1] = camPos[1];
        header.cam_pos[2] = camPos[2];
    }
    if (jitterXY) {
        const uint16_t hx = floatToHalfLe(jitterXY[0]);
        const uint16_t hy = floatToHalfLe(jitterXY[1]);
        header.padding[0] = static_cast<char>(hx & 0xFFu);
        header.padding[1] = static_cast<char>((hx >> 8u) & 0xFFu);
        header.padding[2] = static_cast<char>(hy & 0xFFu);
        header.padding[3] = static_cast<char>((hy >> 8u) & 0xFFu);
    }

    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) {
        Logger::error("Failed to open binary file for writing: {}", filepath);
        return false;
    }

    out.write(reinterpret_cast<const char*>(&header), sizeof(PTTDHeader));
    out.write(reinterpret_cast<const char*>(payloadData), payloadBytes);
    out.close();

    Logger::info("Dumped PTTD v{} tensor ({}x{}x{}, ch={}, {} SPP, {:.2f} MB) to: {}",
                 header.version, width, height, channels, (dataType == 0 ? "FP16" : "FP32"), spp,
                 payloadBytes / (1024.0 * 1024.0), filepath);
    return true;
}

} // namespace pathways
