#include "core/TelemetryReporter.hpp"
#include "core/Engine.hpp"
#include "core/Logger.hpp"
#include "core/HwMonitor.hpp"
#include "utils/ImageDumper.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/Swapchain.hpp"
#include "scene/Camera.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "rt/DenoiserPipeline.hpp"
#include "rt/ReblurDenoiserPipeline.hpp"
#include "rt/SuperResolutionManager.hpp"
#include "rt/UpwaysPipeline.hpp"
#include "rt/Fsr3Upscaler.hpp"
#include "rt/FfxSdkRuntime.hpp"
#include "rt/NRCManager.hpp"
#include "mgpu/MultiGpuManager.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/packing.hpp>
#include <glm/detail/type_half.hpp>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <format>
#ifdef __linux__
#include <sys/utsname.h>
#endif

namespace pathways {

TelemetryReporter::TelemetryReporter(Engine* engine)
    : m_engine(engine) {
}

void TelemetryReporter::dumpOutputFiles() {
    if (!m_engine || !m_engine->m_context) return;
    VkDevice device = m_engine->m_context->getDevice();
    VmaAllocator allocator = m_engine->m_context->getAllocator();
    VkQueue queue = m_engine->m_context->getGraphicsQueue();

    vkDeviceWaitIdle(device);

    if (m_engine->m_denoiser && m_engine->m_denoiser->isInitialized()) {
        m_engine->m_denoiser->collectQueryResults();
    }
    if (m_engine->m_reblurDenoiser && m_engine->m_reblurDenoiser->isInitialized()) {
        m_engine->m_reblurDenoiser->collectQueryResults();
    }
    if (m_engine->m_nrcManager && m_engine->m_nrcManager->isInitialized()) {
        m_engine->m_nrcManager->collectQueryResultsForSlot(0, false);
        m_engine->m_nrcManager->collectQueryResultsForSlot(1, false);
    }
    if (m_engine->m_superResolution && m_engine->m_superResolution->getFsrUpscaler()) {
        auto* fsr = m_engine->m_superResolution->getFsrUpscaler();
        fsr->collectQueryResultsForSlot(0, false);
        fsr->collectQueryResultsForSlot(1, false);
    }

    // Drain remaining in-flight queries after vkDeviceWaitIdle
    uint32_t drainCount = std::min(m_engine->m_totalFramesRendered, Engine::MAX_FRAMES_IN_FLIGHT);
    for (uint32_t d = 0; d < drainCount; ++d) {
        uint32_t slot = (m_engine->m_totalFramesRendered - drainCount + d) % Engine::MAX_FRAMES_IN_FLIGHT;
        uint32_t qBase = slot * Engine::QUERIES_PER_FRAME;
        uint64_t timestamps[Engine::QUERIES_PER_FRAME] = {0};
        vkGetQueryPoolResults(device, m_engine->m_queryPool, qBase, Engine::QUERIES_PER_FRAME, sizeof(timestamps), timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        const uint32_t drainedFrameIdx = m_engine->m_totalFramesRendered - drainCount + d;
        const bool recordBvhSample = (drainedFrameIdx >= m_engine->m_config.warmup_frames);
        if (m_engine->m_tlasUpdatePipeline) {
            m_engine->m_tlasUpdatePipeline->collectTimestampsForSlot(slot, recordBvhSample);
        }
        if (m_engine->m_openWorldProxyTlasUpdate) {
            m_engine->m_openWorldProxyTlasUpdate->collectTimestampsForSlot(slot, recordBvhSample);
        }
        if (m_engine->m_spatialLightGrid) {
            m_engine->m_spatialLightGrid->collectTimestampsForSlot(slot, recordBvhSample);
        }
        if (m_engine->m_deformBlasPipeline) {
            m_engine->m_deformBlasPipeline->collectTimestampsForSlot(slot, recordBvhSample);
        }

        double gpuRtMs = 0.0;
        if (timestamps[1] > timestamps[0]) {
            gpuRtMs = (timestamps[1] - timestamps[0]) * m_engine->m_timestampPeriod * 1e-6;
        }
        double gpuTonemapMs = 0.0;
        if (timestamps[3] > timestamps[2]) {
            gpuTonemapMs = (timestamps[3] - timestamps[2]) * m_engine->m_timestampPeriod * 1e-6;
        }
        double gpuUpwaysMs = 0.0;
        if (timestamps[5] > timestamps[4]) {
            gpuUpwaysMs = (timestamps[5] - timestamps[4]) * m_engine->m_timestampPeriod * 1e-6;
        }
        double gpuCausticsMs = 0.0;
        if (m_engine->m_slotWroteCausticsQuery[slot] && timestamps[7] > timestamps[6]) {
            gpuCausticsMs = (timestamps[7] - timestamps[6]) * m_engine->m_timestampPeriod * 1e-6;
        }
        m_engine->m_slotWroteCausticsQuery[slot] = false;
        if (gpuRtMs > 10000.0) gpuRtMs = 0.0;
        if (gpuTonemapMs > 10000.0) gpuTonemapMs = 0.0;
        if (gpuUpwaysMs > 10000.0) gpuUpwaysMs = 0.0;
        if (gpuCausticsMs > 10000.0) gpuCausticsMs = 0.0;

        double secGpuMs = 0.0;
        double secTransferMs = 0.0;
        if (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive()) {
            secGpuMs = m_engine->m_mgpu->getSecondaryGpuTimeMs();
            secTransferMs = m_engine->m_mgpu->getSecondaryTransferTimeMs();
        }
        double totalGpuMs = 0.0;
        if (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive()) {
            if (m_engine->m_slotWasUpwaysBandParallel[slot]) {
                totalGpuMs = m_engine->m_config.double_buffered_shared_mem
                    ? std::max(gpuRtMs + gpuUpwaysMs + gpuTonemapMs, secGpuMs + secTransferMs)
                    : (std::max(gpuRtMs, secGpuMs + secTransferMs) + gpuTonemapMs + gpuUpwaysMs);
            } else {
                totalGpuMs = std::max(gpuRtMs, secGpuMs) + gpuTonemapMs + gpuUpwaysMs;
            }
        } else {
            totalGpuMs = gpuRtMs + gpuTonemapMs + gpuUpwaysMs;
        }

        uint32_t lastCompletedSlot = (m_engine->m_totalFramesRendered - 1) % Engine::MAX_FRAMES_IN_FLIGHT;
        bool lastSlotSkipped = m_engine->m_slotSkippedRayTracing[lastCompletedSlot];

        if (m_engine->m_wavefrontPipeline && m_engine->m_totalFramesRendered > 0) {
            m_engine->m_lastWavefrontProfile = m_engine->m_wavefrontPipeline->getProfilingData(lastCompletedSlot, m_engine->m_timestampPeriod, m_engine->m_config.max_bounces);
        }

        if (!lastSlotSkipped && totalGpuMs > 0.01) {
            m_engine->m_lastGpuRtMs = gpuRtMs;
            m_engine->m_lastSecGpuMs = secGpuMs;
            m_engine->m_lastTonemapMs = gpuTonemapMs;
            m_engine->m_lastUpwaysMs = gpuUpwaysMs;
            m_engine->m_lastCausticsMs = gpuCausticsMs;
            m_engine->m_lastFrameTimeMs = totalGpuMs;
            m_engine->m_frameTimesMs.push_back(m_engine->m_lastFrameTimeMs);

            WavefrontStageSample wfSample;
            if (m_engine->m_lastWavefrontProfile.valid) {
                wfSample.classifyMs = m_engine->m_lastWavefrontProfile.classifyMs;
                wfSample.diReuseMs = m_engine->m_lastWavefrontProfile.diReuseMs;
                wfSample.giReuseMs = m_engine->m_lastWavefrontProfile.giReuseMs;
                uint32_t traceW = (m_engine->m_config.render_scale < 1.0f && m_engine->m_config.upscaler_mode != UpscalerMode::None) ?
                    static_cast<uint32_t>(m_engine->m_config.width * m_engine->m_config.render_scale) : m_engine->m_config.width;
                uint32_t traceH = (m_engine->m_config.render_scale < 1.0f && m_engine->m_config.upscaler_mode != UpscalerMode::None) ?
                    static_cast<uint32_t>(m_engine->m_config.height * m_engine->m_config.render_scale) : m_engine->m_config.height;
                wfSample.primaryRays = static_cast<uint64_t>(traceW) * traceH * m_engine->m_config.spp;
                for (const auto& bp : m_engine->m_lastWavefrontProfile.bounces) {
                    wfSample.bounces.push_back({bp.shadeMs, bp.shadowMs, bp.intersectMs, bp.gapBeforeShadeMs, bp.gapBeforeShadowMs, bp.gapBeforeIntersectMs, bp.activeCount, bp.nextCount, bp.shadowCount});
                }
            }
            recordFrameTally(totalGpuMs, gpuRtMs, secGpuMs, gpuTonemapMs, wfSample.bounces.empty() ? nullptr : &wfSample);
        }
    }

    // 1. Dump LDR PNG
    if (!m_engine->m_config.dump_frame_path.empty() && m_engine->m_outputImage) {
        m_engine->saveScreenshot(m_engine->m_config.dump_frame_path);
        if (m_engine->m_pendingScreenshotFuture.valid()) {
            m_engine->m_pendingScreenshotFuture.wait();
        }
    }

    // 2. Dump HDR OpenEXR
    Image* hdrSourceImage = m_engine->m_accumImage;
    if (m_engine->m_config.upscaler_mode == UpscalerMode::FSR &&
        m_engine->m_superResolution &&
        m_engine->m_superResolution->getFsrUpscaler() &&
        m_engine->m_superResolution->getFsrUpscaler()->getOutputImage()) {
        hdrSourceImage = m_engine->m_superResolution->getFsrUpscaler()->getOutputImage();
    } else if ((m_engine->m_config.denoiser_mode == DenoiserMode::Upways ||
                m_engine->m_config.upscaler_mode == UpscalerMode::Upways) &&
               m_engine->m_superResolution &&
               m_engine->m_superResolution->getUpwaysPipeline() &&
               m_engine->m_superResolution->getUpwaysPipeline()->getOutputImage()) {
        hdrSourceImage = m_engine->m_superResolution->getUpwaysPipeline()->getOutputImage();
    } else if (m_engine->m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration &&
               m_engine->m_denoiser && m_engine->m_denoiser->getDenoisedImage()) {
        hdrSourceImage = m_engine->m_denoiser->getDenoisedImage();
    } else if (m_engine->m_config.denoiser_mode == DenoiserMode::Reblur &&
               m_engine->m_reblurDenoiser && m_engine->m_reblurDenoiser->getDenoisedImage()) {
        hdrSourceImage = m_engine->m_reblurDenoiser->getDenoisedImage();
    }
    if (!m_engine->m_config.dump_hdr_path.empty() && hdrSourceImage) {
        VkBuffer hdrBandStitchBuf = VK_NULL_HANDLE;
        uint32_t hdrBandStitchY = 0u;
        uint32_t hdrBandStitchRows = 0u;
        if (m_engine->m_lastFrameWasUpwaysBandParallel &&
            m_engine->m_superResolution &&
            m_engine->m_superResolution->getUpwaysPipeline() &&
            hdrSourceImage == m_engine->m_superResolution->getUpwaysPipeline()->getOutputImage() &&
            m_engine->m_mgpu) {
            hdrBandStitchBuf = m_engine->m_mgpu->getPrimarySharedBuffer(m_engine->m_lastUpwaysBandSlot);
            if (hdrBandStitchBuf == VK_NULL_HANDLE && m_engine->m_secTransferBuffer) {
                hdrBandStitchBuf = m_engine->m_secTransferBuffer->getBuffer();
            }
            hdrBandStitchY = m_engine->m_lastUpwaysBandSplit.splitHrY;
            hdrBandStitchRows = (hdrSourceImage->getHeight() > hdrBandStitchY)
                ? (hdrSourceImage->getHeight() - hdrBandStitchY)
                : 0u;
        }

        VkFormat accumFormat = hdrSourceImage->getFormat();
        const bool isFp16 = (accumFormat == VK_FORMAT_R16G16B16A16_SFLOAT);
        const bool isRg11 = (accumFormat == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
        uint32_t dumpW = hdrSourceImage->getWidth();
        uint32_t dumpH = hdrSourceImage->getHeight();
        VkDeviceSize bytesPerPixel = isRg11 ? sizeof(uint32_t) : (isFp16 ? (4 * sizeof(uint16_t)) : (4 * sizeof(float)));
        VkDeviceSize bufferSize = static_cast<VkDeviceSize>(dumpW) * dumpH * bytesPerPixel;
        Buffer staging(allocator, bufferSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VMA_MEMORY_USAGE_AUTO_PREFER_HOST, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);

        vkResetCommandBuffer(m_engine->m_commandBuffers[0], 0);
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkBeginCommandBuffer(m_engine->m_commandBuffers[0], &beginInfo);

        if (hdrBandStitchBuf != VK_NULL_HANDLE && hdrBandStitchRows > 0u) {
            const VkDeviceSize stitchBytes = std::max<VkDeviceSize>(
                m_engine->m_lastUpwaysBandBytes,
                m_engine->m_mgpu->getSharedBufferSize()
            );
            m_engine->m_superResolution->dispatchUpwaysBandStitch(
                m_engine->m_commandBuffers[0], 0u, hdrBandStitchBuf, stitchBytes,
                dumpW, hdrBandStitchY, hdrBandStitchRows
            );
        }

        hdrSourceImage->transitionLayout(
            m_engine->m_commandBuffers[0], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT
        );

        VkBufferImageCopy copyRegion{};
        copyRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copyRegion.imageSubresource.layerCount = 1;
        copyRegion.imageExtent = { dumpW, dumpH, 1 };

        vkCmdCopyImageToBuffer(m_engine->m_commandBuffers[0], hdrSourceImage->getImage(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging.getBuffer(), 1, &copyRegion);

        hdrSourceImage->transitionLayout(
            m_engine->m_commandBuffers[0], VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );

        vkEndCommandBuffer(m_engine->m_commandBuffers[0]);

        VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        cmdSubmitInfo.commandBuffer = m_engine->m_commandBuffers[0];

        VkSubmitInfo2 submitInfo{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        submitInfo.commandBufferInfoCount = 1;
        submitInfo.pCommandBufferInfos = &cmdSubmitInfo;
        vkQueueSubmit2(queue, 1, &submitInfo, VK_NULL_HANDLE);
        vkQueueWaitIdle(queue);

        staging.invalidate();
        if (isRg11) {
            const uint32_t* packedPixels = static_cast<const uint32_t*>(staging.map());
            const size_t numPx = static_cast<size_t>(dumpW) * dumpH;
            std::vector<float> floatPixels(numPx * 4);
            for (size_t p = 0; p < numPx; ++p) {
                glm::vec3 rgb = glm::unpackF2x11_1x10(packedPixels[p]);
                floatPixels[p * 4 + 0] = rgb.r;
                floatPixels[p * 4 + 1] = rgb.g;
                floatPixels[p * 4 + 2] = rgb.b;
                floatPixels[p * 4 + 3] = 1.0f;
            }
            ImageDumper::saveEXR(m_engine->m_config.dump_hdr_path, dumpW, dumpH, floatPixels.data());
            staging.unmap();
        } else if (isFp16) {
            const uint16_t* halfPixels = static_cast<const uint16_t*>(staging.map());
            std::vector<float> floatPixels(static_cast<size_t>(dumpW) * dumpH * 4);
            for (size_t p = 0; p < floatPixels.size(); ++p) {
                floatPixels[p] = glm::detail::toFloat32(halfPixels[p]);
            }
            ImageDumper::saveEXR(m_engine->m_config.dump_hdr_path, dumpW, dumpH, floatPixels.data());
            staging.unmap();
        } else {
            const float* floatPixels = static_cast<const float*>(staging.map());
            ImageDumper::saveEXR(m_engine->m_config.dump_hdr_path, dumpW, dumpH, floatPixels);
            staging.unmap();
        }
    }

    // 3. Dump UI Viewport Backbuffer
    if (!m_engine->m_config.dump_ui_path.empty() && m_engine->m_uiDumpBuffer && m_engine->m_swapchain) {
        uint32_t w = m_engine->m_swapchain->getExtent().width;
        uint32_t h = m_engine->m_swapchain->getExtent().height;
        VkFormat fmt = m_engine->m_swapchain->getFormat();
        std::vector<uint8_t> rgba(static_cast<size_t>(w) * h * 4);

        m_engine->m_uiDumpBuffer->invalidate();
        auto shoulderTonemap = [](float x) -> float {
            x = std::max(x, 0.0f);
            constexpr float kKnee = 0.80f;
            if (x <= kKnee) return x;
            float t = x - kKnee;
            return kKnee + (1.0f - kKnee) * (t / (t + (1.0f - kKnee)));
        };
        auto linearToSrgb = [](float u) -> float {
            u = std::clamp(u, 0.0f, 1.0f);
            return (u <= 0.0031308f) ? (12.92f * u) : (1.055f * std::pow(u, 1.0f / 2.4f) - 0.055f);
        };
        const float paperWhiteNits = m_engine->getEffectiveHdrPaperWhiteNits();

        if (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 || fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
            const uint32_t* raw32 = static_cast<const uint32_t*>(m_engine->m_uiDumpBuffer->map());
            bool isRgb = (fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
            const bool isHdr10 = (m_engine->m_swapchain->getHdrMode() == HdrDisplayMode::HDR10);
            const float invPaperWhite = 1.0f / paperWhiteNits;
            constexpr float m1 = 0.1593017578125f;
            constexpr float m2 = 78.84375f;
            constexpr float c1 = 0.8359375f;
            constexpr float c2 = 18.8515625f;
            constexpr float c3 = 18.6875f;

            auto st2084ToLinearNits = [&](float v) -> float {
                float v_pow = std::pow(std::clamp(v, 0.0f, 1.0f), 1.0f / m2);
                float num = std::max(v_pow - c1, 0.0f);
                float den = std::max(c2 - c3 * v_pow, 1e-6f);
                return std::pow(num / den, 1.0f / m1) * 10000.0f;
            };

            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                uint32_t val = raw32[i];
                float c0 = static_cast<float>((val >> 20) & 0x3FF) / 1023.0f;
                float c1_val = static_cast<float>((val >> 10) & 0x3FF) / 1023.0f;
                float c2_val = static_cast<float>(val & 0x3FF) / 1023.0f;

                float r_norm = isRgb ? c0 : c2_val;
                float g_norm = c1_val;
                float b_norm = isRgb ? c2_val : c0;

                if (isHdr10) {
                    glm::vec3 lin2020(st2084ToLinearNits(r_norm), st2084ToLinearNits(g_norm), st2084ToLinearNits(b_norm));
                    glm::vec3 lin709(
                         1.6604910f * lin2020.r - 0.5876411f * lin2020.g - 0.0728499f * lin2020.b,
                        -0.1245505f * lin2020.r + 1.1328999f * lin2020.g - 0.0083494f * lin2020.b,
                        -0.0181508f * lin2020.r - 0.1005789f * lin2020.g + 1.1187297f * lin2020.b
                    );
                    lin709 = glm::max(lin709 * invPaperWhite, glm::vec3(0.0f));
                    rgba[i * 4 + 0] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.r)) * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba[i * 4 + 1] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.g)) * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba[i * 4 + 2] = static_cast<uint8_t>(std::clamp(linearToSrgb(shoulderTonemap(lin709.b)) * 255.0f + 0.5f, 0.0f, 255.0f));
                } else {
                    rgba[i * 4 + 0] = static_cast<uint8_t>(std::clamp(r_norm * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba[i * 4 + 1] = static_cast<uint8_t>(std::clamp(g_norm * 255.0f + 0.5f, 0.0f, 255.0f));
                    rgba[i * 4 + 2] = static_cast<uint8_t>(std::clamp(b_norm * 255.0f + 0.5f, 0.0f, 255.0f));
                }
                rgba[i * 4 + 3] = 255;
            }
            m_engine->m_uiDumpBuffer->unmap();
        } else if (fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            const uint16_t* raw16 = static_cast<const uint16_t*>(m_engine->m_uiDumpBuffer->map());
            float invPaperWhite = 80.0f / paperWhiteNits;
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                for (int c = 0; c < 3; ++c) {
                    float val = glm::detail::toFloat32(raw16[i * 4 + c]);
                    float srgb = linearToSrgb(shoulderTonemap(val * invPaperWhite));
                    rgba[i * 4 + c] = static_cast<uint8_t>(std::clamp(srgb * 255.0f + 0.5f, 0.0f, 255.0f));
                }
                rgba[i * 4 + 3] = 255;
            }
            m_engine->m_uiDumpBuffer->unmap();
        } else {
            const uint8_t* raw = static_cast<const uint8_t*>(m_engine->m_uiDumpBuffer->map());
            bool isBgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
            for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
                if (isBgra) {
                    rgba[i * 4 + 0] = raw[i * 4 + 2];
                    rgba[i * 4 + 1] = raw[i * 4 + 1];
                    rgba[i * 4 + 2] = raw[i * 4 + 0];
                    rgba[i * 4 + 3] = raw[i * 4 + 3];
                } else {
                    rgba[i * 4 + 0] = raw[i * 4 + 0];
                    rgba[i * 4 + 1] = raw[i * 4 + 1];
                    rgba[i * 4 + 2] = raw[i * 4 + 2];
                    rgba[i * 4 + 3] = raw[i * 4 + 3];
                }
            }
            m_engine->m_uiDumpBuffer->unmap();
        }
        ImageDumper::savePNG(m_engine->m_config.dump_ui_path, w, h, rgba.data());
    }

    // 4. Dump Stats JSON
    if (!m_engine->m_config.dump_stats_path.empty()) {
        FrameStats stats = getStats();
        ImageDumper::saveStatsJSON(m_engine->m_config.dump_stats_path, stats);
    }

    if (m_engine->m_camera) {
        m_engine->m_camera->advanceFrame();
    }
}

FrameStats TelemetryReporter::getStats() const {
    FrameStats stats;
    if (!m_engine || !m_engine->m_context) return stats;

    stats.gpu_name = m_engine->m_context->getDeviceName();
    if (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive()) {
        stats.topology_name = stats.gpu_name + " + " + m_engine->m_mgpu->getSecondaryDeviceName();
    } else {
        stats.topology_name = stats.gpu_name;
    }
    stats.width = m_engine->m_config.width;
    stats.height = m_engine->m_config.height;
    stats.spp = m_engine->m_config.spp;
    stats.total_frames = m_engine->m_totalFramesRendered;
    stats.total_samples = m_engine->m_accumulatedSamples;
    stats.max_accum_frames = m_engine->m_config.max_accum_frames;
    stats.accumulation_complete = m_engine->m_accumulationComplete;
    stats.is_animating = m_engine->m_config.animate_objects && (m_engine->m_config.animation_speed > 0.0001f) && !m_engine->m_sceneData.animatedInstances.empty();
    stats.validation_errors = m_engine->m_context->getValidationErrors();
    stats.enable_caustics = m_engine->m_config.enable_caustics;
    stats.has_dielectrics = m_engine->m_sceneData.hasDielectrics;
    stats.caustics_active = m_engine->m_config.enable_caustics && m_engine->m_sceneData.hasDielectrics && (m_engine->m_numLights > 0);
    stats.caustic_photons = m_engine->m_config.caustic_photons;
    stats.last_screenshot_path = m_engine->m_lastScreenshotPath;
    stats.screenshot_notification_timer = m_engine->m_screenshotNotificationTimer;
    stats.ab_toast_title = m_engine->m_abToastTitle;
    stats.ab_toast_detail = m_engine->m_abToastDetail;
    stats.ab_toast_timer = m_engine->m_abToastTimer;
    stats.compare_model_labels.reserve(m_engine->m_compareCatalog.size());
    for (const auto& entry : m_engine->m_compareCatalog) {
        stats.compare_model_labels.push_back(entry.label);
    }
    stats.current_compare_model_index = m_engine->findCurrentCompareCatalogIndex();
    stats.ab_has_pinned_a = m_engine->m_hasPinnedAbState;
    if (m_engine->m_hasPinnedAbState) {
        stats.ab_pinned_a_label = m_engine->formatAbStateLabel(m_engine->m_pinnedAbState);
    }

    stats.is_scene_loading = m_engine->isSceneLoading() || m_engine->m_pendingSceneChange;
    stats.loading_scene_name = m_engine->getLoadingSceneName();
    if (stats.is_scene_loading) {
        stats.loading_elapsed_sec = m_engine->getSceneLoadingElapsedSec();
    }

    stats.current_frame_time_ms = m_engine->m_lastFrameTimeMs;
    stats.current_fps = m_engine->m_lastFrameTimeMs > 0.0001 ? (1000.0 / m_engine->m_lastFrameTimeMs) : 0.0;

    stats.presentation_time_ms = m_engine->m_lastPresentationTimeMs;
    stats.presentation_fps = m_engine->m_lastPresentationTimeMs > 0.0001 ? (1000.0 / m_engine->m_lastPresentationTimeMs) : stats.current_fps;

    if (!m_engine->m_presentationTimesMs.empty()) {
        double pSum = std::accumulate(m_engine->m_presentationTimesMs.begin(), m_engine->m_presentationTimesMs.end(), 0.0);
        double avgPresTime = pSum / m_engine->m_presentationTimesMs.size();
        stats.avg_presentation_fps = avgPresTime > 0.0001 ? (1000.0 / avgPresTime) : stats.presentation_fps;
    } else {
        stats.avg_presentation_fps = stats.presentation_fps;
    }

    stats.target_fps = m_engine->m_config.target_fps;
    stats.adaptive_spp = m_engine->m_config.adaptive_spp;
    if (m_engine->m_governor && m_engine->m_config.adaptive_spp && m_engine->m_governor->getState().active) {
        stats.dynamic_spp = m_engine->m_governor->getState().currentSpp;
        stats.dynamic_bounces = m_engine->m_governor->getState().currentBounces;
    } else {
        stats.dynamic_spp = m_engine->m_config.spp;
        stats.dynamic_bounces = (m_engine->m_dynamicWavefrontBounces > 0) ? m_engine->m_dynamicWavefrontBounces : m_engine->m_config.max_bounces;
    }

    if (!m_engine->m_frameTimesMs.empty()) {
        double sum = std::accumulate(m_engine->m_frameTimesMs.begin(), m_engine->m_frameTimesMs.end(), 0.0);
        stats.avg_frame_time_ms = sum / m_engine->m_frameTimesMs.size();
        stats.min_frame_time_ms = *std::min_element(m_engine->m_frameTimesMs.begin(), m_engine->m_frameTimesMs.end());
        stats.max_frame_time_ms = *std::max_element(m_engine->m_frameTimesMs.begin(), m_engine->m_frameTimesMs.end());
        if (m_engine->m_frameTimesMs.size() > 1) {
            double sumSqDiff = 0.0;
            for (double t : m_engine->m_frameTimesMs) {
                double diff = t - stats.avg_frame_time_ms;
                sumSqDiff += diff * diff;
            }
            stats.std_dev_frame_time_ms = std::sqrt(sumSqDiff / (m_engine->m_frameTimesMs.size() - 1));
        } else {
            stats.std_dev_frame_time_ms = 0.0;
        }
        stats.avg_fps = stats.avg_frame_time_ms > 0.0 ? 1000.0 / stats.avg_frame_time_ms : 0.0;
        stats.target_frame_time_ms = m_engine->m_config.target_frame_time_ms;
        stats.target_achieved = (stats.avg_frame_time_ms < m_engine->m_config.target_frame_time_ms);

        double frameTimeForThroughput = stats.current_frame_time_ms > 0.001 ? stats.current_frame_time_ms : stats.avg_frame_time_ms;
        uint32_t traceW = (m_engine->m_config.render_scale < 1.0f && m_engine->m_config.upscaler_mode != UpscalerMode::None) ?
            static_cast<uint32_t>(m_engine->m_config.width * m_engine->m_config.render_scale) : m_engine->m_config.width;
        uint32_t traceH = (m_engine->m_config.render_scale < 1.0f && m_engine->m_config.upscaler_mode != UpscalerMode::None) ?
            static_cast<uint32_t>(m_engine->m_config.height * m_engine->m_config.render_scale) : m_engine->m_config.height;
        double raysPerFrame = static_cast<double>(traceW) * traceH * stats.dynamic_spp * stats.dynamic_bounces;
        stats.rays_per_second = (frameTimeForThroughput > 0.0) ? (raysPerFrame / (frameTimeForThroughput / 1000.0)) : 0.0;
    }

    switch (m_engine->m_config.mgpu_mode) {
        case MultiGpuMode::CheckerboardTile: stats.mgpu_mode_str = "checkerboard_tile"; break;
        case MultiGpuMode::SampleParallel: stats.mgpu_mode_str = "sample_parallel"; break;
        case MultiGpuMode::Auto: stats.mgpu_mode_str = (m_engine->m_config.spp > 1) ? "auto (sample_parallel)" : "auto (checkerboard_tile)"; break;
        default: stats.mgpu_mode_str = "single_gpu"; break;
    }

    if (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive()) {
        stats.mgpu_transfer_mode_str = m_engine->m_mgpu->getTransferModeString();
    }

    stats.pipeline_type_str = "wavefront";

    {
        stats.wavefront_stats.sort_mode_str = "archetype";
        stats.wavefront_stats.secondary_sort_mode_str = "log-clipmap-13b";
        if (m_engine->m_lastWavefrontProfile.valid) {
            stats.wavefront_stats.valid = true;
            stats.wavefront_stats.total_ms = m_engine->m_lastWavefrontProfile.totalMs;
            stats.wavefront_stats.classify_ms = m_engine->m_lastWavefrontProfile.classifyMs;
            stats.wavefront_stats.resolve_ms = m_engine->m_lastWavefrontProfile.resolveMs;
            stats.wavefront_stats.di_reuse_ms = m_engine->m_lastWavefrontProfile.diReuseMs;
            stats.wavefront_stats.di_reuse_shadow_ms = m_engine->m_lastWavefrontProfile.diReuseShadowMs;
            stats.wavefront_stats.gi_reuse_ms = m_engine->m_lastWavefrontProfile.giReuseMs;
            stats.wavefront_stats.gi_reuse_shadow_ms = m_engine->m_lastWavefrontProfile.giReuseShadowMs;
            stats.wavefront_stats.queue_memory_footprint_mb = m_engine->m_lastWavefrontProfile.queueMemoryFootprintMb;
            stats.wavefront_stats.estimated_vram_traffic_mb = m_engine->m_lastWavefrontProfile.estimatedVramTrafficMb;
            for (const auto& bp : m_engine->m_lastWavefrontProfile.bounces) {
                FrameStats::BounceProfile bProf{};
                bProf.bounce = bp.bounce;
                bProf.shade_ms = bp.shadeMs;
                bProf.shadow_ms = bp.shadowMs;
                bProf.intersect_ms = std::max(0.0, bp.intersectMs);
                bProf.active_rays = bp.activeCount;
                bProf.shadow_rays = bp.shadowCount;
                bProf.next_rays = bp.nextCount;
                bProf.diff_rays = bp.diffCount;
                bProf.diel_rays = bp.dielCount;
                bProf.cond_rays = bp.condCount;
                bProf.comp_rays = bp.compCount;
                bProf.emis_rays = bp.emisCount;
                bProf.pass_rays = bp.passCount;
                stats.wavefront_stats.bounces.push_back(bProf);
            }
        }
    }

    stats.primary_gpu_time_ms = m_engine->m_lastGpuRtMs;
    stats.secondary_gpu_time_ms = m_engine->m_lastSecGpuMs;
    stats.tonemap_time_ms = m_engine->m_lastTonemapMs;
    stats.upways_time_ms = m_engine->m_lastUpwaysMs;
    stats.caustics_time_ms = m_engine->m_lastCausticsMs;
    if (m_engine->m_nrcManager && m_engine->m_nrcManager->isInitialized()) {
        const auto& nt = m_engine->m_nrcManager->getLastPassTimings();
        if (nt.valid) {
            stats.nrc_train_ms = nt.trainMs;
            stats.nrc_infer_ms = nt.inferMs;
            stats.nrc_resolve_ms = nt.resolveMs;
            stats.nrc_total_ms = nt.totalMs;
        }
    }
    if (m_engine->m_superResolution && m_engine->m_superResolution->getFsrUpscaler()) {
        const auto& ft = m_engine->m_superResolution->getFsrUpscaler()->getLastPassTimings();
        if (ft.valid) {
            stats.fsr_prep_ms = ft.prepMs;
            stats.fsr_upscale_ms = ft.upscaleMs;
            stats.fsr_total_ms = ft.totalMs;
        }
    }

    const bool isUpwaysActive =
        (m_engine->m_config.denoiser_mode == DenoiserMode::Upways ||
         m_engine->m_config.upscaler_mode == UpscalerMode::Upways);

    if (isUpwaysActive && m_engine->m_superResolution && m_engine->m_superResolution->getUpwaysPipeline()) {
        auto* upw = m_engine->m_superResolution->getUpwaysPipeline();
        const auto& pt = upw->getLastPassTimings();
        stats.denoiser_mode_str = "Upways";
        stats.denoise_pass_names = {
            "upwaysV6Prep", "upwaysV6IllumEncFlow", "upwaysV6DecHeadL0", "upwaysV6HrResolve", "unused"
        };
        stats.denoise_pass_ms[0] = pt.prepMs;
        stats.denoise_pass_ms[1] = pt.denoiserMs;
        stats.denoise_pass_ms[2] = pt.upscalerMs;
        stats.denoise_pass_ms[3] = pt.resolveMs;
        stats.denoise_pass_ms[4] = 0.0;

        stats.denoiser_profiler_stats.valid = pt.valid || (stats.upways_time_ms > 0.0001);
        stats.denoiser_profiler_stats.mode = "upways";
        stats.denoiser_profiler_stats.temporal_ms = pt.prepMs;
        stats.denoiser_profiler_stats.neural_guide_ms = pt.denoiserMs;
        stats.denoiser_profiler_stats.atrous_step2_ms = 0.0;
        stats.denoiser_profiler_stats.atrous_step6_ms = 0.0;
        stats.denoiser_profiler_stats.upscale_resolve_ms = pt.upscalerMs;
        stats.denoiser_profiler_stats.history_copy_ms = pt.resolveMs;
        stats.denoiser_profiler_stats.total_pass_ms = pt.totalMs;
        stats.denoiser_profiler_stats.outer_envelope_ms = stats.upways_time_ms;
    } else if (m_engine->m_config.denoiser_mode == DenoiserMode::FfxRayRegeneration &&
               m_engine->m_denoiser && m_engine->m_denoiser->isUsingSdkProvider() &&
               m_engine->m_denoiser->isInitialized()) {
        const auto& passMs = m_engine->m_denoiser->getPassTimingsMs();
        stats.denoiser_mode_str = "FSR Ray Regeneration";
        stats.denoise_pass_names = {
            "ffxRrPrep", "ffxRrDispatch", "ffxRrCompose", "unused0", "unused1"
        };
        double sumPass = 0.0;
        for (int p = 0; p < 5; ++p) {
            stats.denoise_pass_ms[p] = passMs[p];
            sumPass += passMs[p];
        }
        stats.denoiser_profiler_stats.valid = (sumPass > 0.0001) || (stats.upways_time_ms > 0.0001);
        stats.denoiser_profiler_stats.mode = "ffx_ray_regeneration";
        stats.denoiser_profiler_stats.temporal_ms = passMs[0];
        stats.denoiser_profiler_stats.total_pass_ms = sumPass;
        stats.denoiser_profiler_stats.outer_envelope_ms = stats.upways_time_ms;
    } else if (m_engine->m_config.denoiser_mode == DenoiserMode::Reblur &&
               m_engine->m_reblurDenoiser && m_engine->m_reblurDenoiser->isInitialized()) {
        const auto& passMs = m_engine->m_reblurDenoiser->getPassTimingsMs();
        stats.denoiser_mode_str = "ReBLUR";
        stats.denoise_pass_names = {
            "reblurPreblur", "reblurTemporal", "reblurHistoryFix", "reblurAtrous", "reblurStabilize"
        };
        double sumPass = 0.0;
        for (int p = 0; p < 5; ++p) {
            stats.denoise_pass_ms[p] = passMs[p];
            sumPass += passMs[p];
        }
        const double totalMs = (passMs[5] > 0.0001) ? passMs[5] : sumPass;
        stats.denoiser_profiler_stats.valid = (totalMs > 0.0001) || (stats.upways_time_ms > 0.0001);
        stats.denoiser_profiler_stats.mode = "reblur";
        stats.denoiser_profiler_stats.neural_guide_ms = passMs[0];
        stats.denoiser_profiler_stats.temporal_ms = passMs[1];
        stats.denoiser_profiler_stats.atrous_step2_ms = passMs[2];
        stats.denoiser_profiler_stats.atrous_step6_ms = passMs[3];
        stats.denoiser_profiler_stats.upscale_resolve_ms = passMs[4];
        stats.denoiser_profiler_stats.history_copy_ms = 0.0;
        stats.denoiser_profiler_stats.total_pass_ms = totalMs;
        stats.denoiser_profiler_stats.outer_envelope_ms = stats.upways_time_ms;
    } else {
        stats.denoiser_mode_str = "None";
    }
    stats.num_triangles = m_engine->m_numTriangles;
    stats.num_instanced_triangles = m_engine->m_numInstancedTriangles;
    stats.num_instances = m_engine->m_numInstances;
    stats.num_spheres = 0;
    stats.num_materials = m_engine->m_numMaterials;
    stats.num_lights = m_engine->m_numLights;
    stats.num_textures = m_engine->m_dynamicScene
        ? static_cast<uint32_t>(m_engine->m_dynamicScene->aliveTextureCount())
        : 0u;
    stats.width = m_engine->m_config.width;
    stats.height = m_engine->m_config.height;
    stats.spp = m_engine->m_config.spp;
    stats.max_bounces = m_engine->m_config.max_bounces;
    stats.render_scale = m_engine->m_config.render_scale;
    stats.total_frames = m_engine->m_totalFramesRendered;
    stats.validation_errors = m_engine->m_context->getValidationErrors();

    // 1. Session & Host Platform Metadata
    stats.os_name = HwMonitor::getOsName();
#ifdef __linux__
    struct utsname uts{};
    if (uname(&uts) == 0) {
        stats.kernel_version = std::string(uts.sysname) + " " + uts.release;
    }
#endif
    stats.cpu_model = HwMonitor::getCpuModel();
    stats.ram_total_gb = static_cast<double>(HwMonitor::getTotalRamMb()) / 1024.0;

    // 2. Physical & Driver Device Information
    stats.gpu_name = m_engine->m_context->getDeviceName();
    stats.vendor_id = m_engine->m_context->getVendorID();
    stats.device_id = m_engine->m_context->getDeviceID();
    stats.arch_name = m_engine->m_context->getArchitectureName();
    stats.short_arch = m_engine->m_context->getShortArchName();
    stats.ray_accelerator_name = m_engine->m_context->getRayAcceleratorName();
    uint32_t drvVer = m_engine->m_context->getDriverVersion();
    stats.driver_version_str = std::format("{}.{}.{}", (drvVer >> 22) & 0x3FF, (drvVer >> 12) & 0x3FF, drvVer & 0xFFF);
    uint32_t apiVer = m_engine->m_context->getApiVersion();
    stats.vulkan_api_str = std::format("{}.{}.{}", VK_API_VERSION_MAJOR(apiVer), VK_API_VERSION_MINOR(apiVer), VK_API_VERSION_PATCH(apiVer));
    stats.device_type_str = (m_engine->m_context->getDeviceType() == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? "Discrete GPU" : "Integrated GPU";
    stats.total_vram_mb = static_cast<double>(m_engine->m_context->getTotalVramBytes()) / (1024.0 * 1024.0);
    uint64_t allocatedVramBytes = m_engine->m_context->getAllocatedVramBytes();
    if (m_engine->m_config.upscaler_mode == UpscalerMode::FSR &&
        m_engine->m_superResolution &&
        m_engine->m_superResolution->getFsrUpscaler() &&
        m_engine->m_superResolution->getFsrUpscaler()->isUsingSdkProvider()) {
        allocatedVramBytes += m_engine->m_superResolution->getFsrUpscaler()->getVramUsageBytes();
    }
    stats.vram_used_mb = static_cast<double>(allocatedVramBytes) / (1024.0 * 1024.0);
    stats.vram_budget_mb = stats.total_vram_mb;

    // Primary GPU PCIe and Sensors
    const auto& primPci = m_engine->m_context->getPciLinkInfo();
    stats.primary_pci_link = primPci.formattedLink;
    stats.primary_pci_speed = primPci.currentSpeed;
    stats.primary_pci_width = primPci.currentWidth;
    stats.primary_pci_max_speed = primPci.maxSpeed;
    stats.primary_pci_max_width = primPci.maxWidth;
    stats.primary_pci_degraded = primPci.isDegraded;
    stats.primary_pci_degraded_reason = primPci.degradationReason;
    stats.primary_gpu_clock_mhz = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu0ClockMhz() : 0;
    stats.primary_gpu_temp_c = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu0TempC() : 0;

    // 3. Secondary GPU Hardware & Driver
    if (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive()) {
        stats.is_mgpu_active = true;
        stats.secondary_gpu_name = m_engine->m_mgpu->getSecondaryDeviceName();
        if (m_engine->m_mgpu->getSecondaryContext()) {
            const auto& secPci = m_engine->m_mgpu->getSecondaryContext()->getPciLinkInfo();
            stats.secondary_arch_name = m_engine->m_mgpu->getSecondaryContext()->getArchitectureName();
            stats.secondary_pci_link = secPci.formattedLink;
            if (!secPci.formattedLink.empty() && secPci.formattedLink != "PCIe N/A") {
                stats.mgpu_interconnect_str = secPci.formattedLink;
            }
            stats.secondary_pci_speed = secPci.currentSpeed;
            stats.secondary_pci_width = secPci.currentWidth;
            stats.secondary_pci_max_speed = secPci.maxSpeed;
            stats.secondary_pci_max_width = secPci.maxWidth;
            stats.secondary_pci_degraded = secPci.isDegraded;
            stats.secondary_pci_degraded_reason = secPci.degradationReason;
            stats.secondary_gpu_clock_mhz = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu1ClockMhz() : 0;
            stats.secondary_gpu_temp_c = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu1TempC() : 0;
        }

        // Multi-GPU Interconnect, Skew, and Async Telemetry
        stats.pcie_transfer_time_ms = m_engine->m_mgpu->getSecondaryTransferTimeMs();
        stats.mgpu_sec_to_prim_bytes = m_engine->m_mgpuCoordinator ? m_engine->m_mgpuCoordinator->getLastSecToPrimBytes() : 0;
        if (stats.pcie_transfer_time_ms > 0.0001 && stats.mgpu_sec_to_prim_bytes > 0) {
            stats.mgpu_sec_to_prim_gbps = (static_cast<double>(stats.mgpu_sec_to_prim_bytes) / (1024.0 * 1024.0 * 1024.0)) / (stats.pcie_transfer_time_ms * 0.001);
        }
        stats.mgpu_prim_to_sec_bytes = sizeof(CameraUniform) + 64; // Camera UBO + Push Constants
        uint32_t width = stats.secondary_pci_width > 0 ? stats.secondary_pci_width : 16;
        double laneGbps = 1.969; // PCIe 4.0 ~1.969 GB/s per lane
        if (stats.secondary_pci_speed.find("Gen 5") != std::string::npos || stats.secondary_pci_speed.find("5.0") != std::string::npos) {
            laneGbps = 3.938;
        } else if (stats.secondary_pci_speed.find("Gen 3") != std::string::npos || stats.secondary_pci_speed.find("3.0") != std::string::npos) {
            laneGbps = 0.985;
        }
        stats.mgpu_prim_to_sec_gbps = width * laneGbps;

        if (m_engine->m_mgpuCoordinator && m_engine->m_mgpuCoordinator->hasDedicatedAsyncCompute()) {
            stats.mgpu_async_merge_active = true;
            stats.mgpu_async_merge_time_ms = m_engine->m_mgpuCoordinator->getLastAsyncMergeTimeMs();
        } else {
            stats.mgpu_async_merge_active = false;
            stats.mgpu_async_merge_time_ms = 0.0;
        }

        stats.mgpu_skew_ms = std::abs(stats.primary_gpu_time_ms - stats.secondary_gpu_time_ms);
        double maxRt = std::max(stats.primary_gpu_time_ms, stats.secondary_gpu_time_ms);
        stats.mgpu_imbalance_pct = (maxRt > 0.001) ? static_cast<float>((stats.mgpu_skew_ms / maxRt) * 100.0) : 0.0f;
        stats.mgpu_bottleneck_gpu = (stats.mgpu_skew_ms < 0.02) ? -1 : ((stats.primary_gpu_time_ms > stats.secondary_gpu_time_ms) ? 0 : 1);
    } else if (m_engine->m_mgpu && m_engine->m_mgpu->isSecondaryInitialized()) {
        stats.is_mgpu_active = false;
        stats.secondary_gpu_name = m_engine->m_mgpu->getSecondaryDeviceName();
        if (m_engine->m_mgpu->getSecondaryContext()) {
            const auto& secPci = m_engine->m_mgpu->getSecondaryContext()->getPciLinkInfo();
            stats.secondary_arch_name = m_engine->m_mgpu->getSecondaryContext()->getArchitectureName();
            stats.secondary_pci_link = secPci.formattedLink;
            stats.secondary_pci_speed = secPci.currentSpeed;
            stats.secondary_pci_width = secPci.currentWidth;
            stats.secondary_pci_max_speed = secPci.maxSpeed;
            stats.secondary_pci_max_width = secPci.maxWidth;
            stats.secondary_pci_degraded = secPci.isDegraded;
            stats.secondary_pci_degraded_reason = secPci.degradationReason;
        }
        stats.secondary_gpu_clock_mhz = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu1ClockMhz() : 0;
        stats.secondary_gpu_temp_c = m_engine->m_hwMonitor ? m_engine->m_hwMonitor->getGpu1TempC() : 0;
        stats.pcie_transfer_time_ms = 0.0;
        stats.mgpu_sec_to_prim_bytes = 0;
        stats.mgpu_prim_to_sec_bytes = 0;
        stats.mgpu_sec_to_prim_gbps = 0.0;
        stats.mgpu_prim_to_sec_gbps = 0.0;
        stats.mgpu_async_merge_active = false;
        stats.mgpu_async_merge_time_ms = 0.0;
        stats.mgpu_skew_ms = 0.0;
        stats.mgpu_imbalance_pct = 0.0f;
        stats.mgpu_bottleneck_gpu = -1;
    } else {
        stats.is_mgpu_active = false;
        stats.secondary_gpu_name = "";
        stats.secondary_arch_name = "";
        stats.secondary_pci_link = "";
        stats.secondary_pci_speed = "";
        stats.secondary_pci_width = 0;
        stats.secondary_pci_max_speed = "";
        stats.secondary_pci_max_width = 0;
        stats.secondary_pci_degraded = false;
        stats.secondary_pci_degraded_reason = "";
        stats.secondary_gpu_clock_mhz = 0;
        stats.secondary_gpu_temp_c = 0;
        stats.pcie_transfer_time_ms = 0.0;
        stats.mgpu_sec_to_prim_bytes = 0;
        stats.mgpu_prim_to_sec_bytes = 0;
        stats.mgpu_sec_to_prim_gbps = 0.0;
        stats.mgpu_prim_to_sec_gbps = 0.0;
        stats.mgpu_async_merge_active = false;
        stats.mgpu_async_merge_time_ms = 0.0;
        stats.mgpu_skew_ms = 0.0;
        stats.mgpu_imbalance_pct = 0.0f;
        stats.mgpu_bottleneck_gpu = -1;
    }

    // 4. Hardware Support Levels (all values derived from queried device state;
    //    no capability may be reported as a hardcoded literal)
    const bool openWorldAsReady = m_engine->isOpenWorldActive() && (m_engine->m_dynamicScene->getTlasHandle() != VK_NULL_HANDLE);
    stats.has_hw_rt = m_engine->isOpenWorldActive() ? true : (m_engine->m_tlas != nullptr);
    stats.has_ray_query = m_engine->m_context->hasRayQueryFeature();
    stats.has_as = (m_engine->m_tlas != nullptr) || openWorldAsReady;
    stats.has_bda = m_engine->m_context->hasBufferDeviceAddress();
    stats.has_dho = m_engine->m_context->hasDeferredHostOps();
    stats.has_rt_pipeline = false;
    stats.has_dgc = m_engine->m_context->hasDGC();
    stats.dgc_preprocess = m_engine->isDgcPreprocessEnabled();
    stats.has_subgroup_control = m_engine->m_context->hasSubgroupSizeControl();
    stats.subgroup_size = m_engine->m_context->getSubgroupSize();
    stats.has_dynamic_rendering = m_engine->m_context->hasDynamicRendering();
    stats.has_timeline_semaphores = m_engine->m_context->hasTimelineSemaphores();
    stats.has_sync2 = m_engine->m_context->hasSync2();
    stats.has_cooperative_matrix = m_engine->m_context->hasCooperativeMatrix();
    stats.has_shader_int8 = m_engine->m_context->hasShaderInt8();
    stats.has_shader_float8 = m_engine->m_context->hasShaderFloat8();
    stats.has_int8_coop_matrix = m_engine->m_context->hasInt8CooperativeMatrix();
    stats.has_fp8_coop_matrix = m_engine->m_context->hasFp8CooperativeMatrix();
    stats.has_fp16_coop_matrix = m_engine->m_context->hasFp16CooperativeMatrix();
    stats.supports_upways_wmma = m_engine->m_context->supportsUpwaysWmma();
    stats.supports_upways = stats.supports_upways_wmma;
    stats.has_mutable_descriptor_type = m_engine->m_context->hasMutableDescriptorType();
    if (stats.supports_upways &&
        (m_engine->m_config.denoiser_mode == DenoiserMode::Upways ||
         m_engine->m_config.upscaler_mode == UpscalerMode::Upways)) {
        const UpwaysPipeline* upw = m_engine->getUpwaysPipeline();
        const UpwaysModel activeModel = (upw && upw->isInitialized())
            ? upw->getModel()
            : UpwaysPipeline::selectModel(
                  m_engine->m_context->getPhysicalDevice(),
                  m_engine->m_config.upways_model,
                  m_engine->m_context->getInstance());
        stats.upways_model_str = upwaysModelName(activeModel);
        stats.upways_version_str = (activeModel == UpwaysModel::S4cLiteV2b)
            ? "s4c-lite-v2b-v5"
            : ((activeModel == UpwaysModel::Stage3Ssm)
                   ? "stage3-ssm-v4"
                   : ((activeModel == UpwaysModel::V8)
                          ? "v8-exp12a"
                          : ((activeModel == UpwaysModel::Student) ? "student-v2" : "passthrough")));
        if (upw && upw->isInitialized()) {
            stats.upways_precision_str = upwaysPrecisionName(upw->getPrecision());
            const std::string& wp = upw->getWeightsPath();
            if (!wp.empty()) {
                stats.upways_weights_file = std::filesystem::path(wp).filename().string();
            }
        } else {
            stats.upways_precision_str = upwaysPrecisionName(UpwaysPipeline::selectPrecision(
                m_engine->m_context->getPhysicalDevice(),
                m_engine->m_config.upways_precision,
                m_engine->m_context->getInstance()));
            const std::string wp = UpwaysPipeline::resolveWeightsPathForModel(activeModel, m_engine->m_config.upways_weights_path);
            if (!wp.empty()) {
                stats.upways_weights_file = std::filesystem::path(wp).filename().string();
            }
        }
    } else {
        stats.upways_model_str = "none";
        stats.upways_version_str = "none";
        stats.upways_precision_str = "none";
        stats.upways_weights_file = "";
    }
    {
        static VkDevice s_cachedDevice = VK_NULL_HANDLE;
        static bool s_cachedFsr3 = false;
        static bool s_cachedFsr4 = false;
        VkDevice dev = m_engine->m_context->getDevice();
        VkPhysicalDevice physDev = m_engine->m_context->getPhysicalDevice();
        if (dev != s_cachedDevice) {
            s_cachedDevice = dev;
            s_cachedFsr3 = FfxSdkRuntime::instance().isUpscalerVersionSupported(physDev, dev, 3u);
            s_cachedFsr4 = FfxSdkRuntime::instance().isUpscalerVersionSupported(physDev, dev, 4u);
        }
        stats.supports_fsr3 = s_cachedFsr3;
        stats.supports_fsr4 = s_cachedFsr4;
    }
    if (m_engine->m_superResolution && m_engine->m_superResolution->getFsrUpscaler()) {
        stats.supports_fsr3 = m_engine->m_superResolution->getFsrUpscaler()->isFsr3Supported();
        stats.supports_fsr4 = m_engine->m_superResolution->getFsrUpscaler()->isFsr4Supported();
    }
    stats.supports_fsr_rr = (m_engine->m_denoiser && m_engine->m_denoiser->isUsingSdkProvider()) ||
                            FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::Denoiser);
    stats.supports_fsr_rc = (m_engine->m_nrcManager && m_engine->m_nrcManager->isUsingSdkProvider()) ||
                            FfxSdkRuntime::instance().hasNativeProvider(FfxEffectModule::RadianceCache);

    const auto& dgcProps = m_engine->m_context->getDgcProperties();
    stats.dgc_max_tokens = dgcProps.maxIndirectCommandsTokenCount;
    stats.dgc_max_sequences = dgcProps.maxIndirectSequenceCount;
    stats.dgc_max_stride = dgcProps.maxIndirectCommandsIndirectStride;

    // 5. Engine Settings & State
    stats.visualize_mgpu_split = m_engine->m_config.visualize_mgpu_split;
    switch (m_engine->m_config.denoiser_mode) {
        case DenoiserMode::Upways: stats.denoiser_mode_str = stats.supports_upways ? "Upways" : "None"; break;
        case DenoiserMode::FfxRayRegeneration:
            stats.denoiser_mode_str = stats.supports_fsr_rr ? "FFX Ray Regeneration" : "None";
            break;
        case DenoiserMode::Reblur:
            stats.denoiser_mode_str = "ReBLUR";
            break;
        case DenoiserMode::None: default: stats.denoiser_mode_str = "None"; break;
    }
    stats.enable_nrc = m_engine->m_config.enable_nrc;
    switch (m_engine->m_config.upscaler_mode) {
        case UpscalerMode::FSR: {
            FsrVersion activeFsrVer = m_engine->m_config.fsr_version;
            if (m_engine->m_superResolution && m_engine->m_superResolution->getFsrUpscaler() &&
                m_engine->m_superResolution->getFsrUpscaler()->isUsingSdkProvider()) {
                activeFsrVer = m_engine->m_superResolution->getFsrUpscaler()->getActiveVersion();
            }
            if (activeFsrVer == FsrVersion::Fsr4 && stats.supports_fsr4) {
                stats.upscaler_mode_str = "FSR 4.1 ML";
            } else if (activeFsrVer == FsrVersion::Fsr3 && stats.supports_fsr3) {
                stats.upscaler_mode_str = "FSR 3.1";
            } else if (activeFsrVer == FsrVersion::Auto) {
                stats.upscaler_mode_str = stats.supports_fsr4 ? "FSR 4.1 ML" : (stats.supports_fsr3 ? "FSR 3.1" : "None");
            } else {
                stats.upscaler_mode_str = "None";
            }
            break;
        }
        case UpscalerMode::Upways: stats.upscaler_mode_str = stats.supports_upways ? "Upways" : "None"; break;
        case UpscalerMode::None: default: stats.upscaler_mode_str = "None"; break;
    }
    stats.render_scale = m_engine->m_config.render_scale;
    stats.max_bounces = m_engine->m_config.max_bounces;
    stats.checkerboard_tile_size = m_engine->m_config.tile_size;
    stats.enable_direct_light = m_engine->m_config.enable_direct_light;
    stats.enable_indirect_light = m_engine->m_config.enable_indirect_light;
    stats.enable_refraction = m_engine->m_config.enable_refraction;
    stats.enable_shadows = m_engine->m_config.enable_shadows;
    stats.aces_tonemap = m_engine->m_config.aces_tonemap;
    if (m_engine->m_swapchain && !m_engine->m_config.headless) {
        stats.swapchain_format_str = m_engine->m_swapchain->getFormatName();
        stats.swapchain_color_space_str = m_engine->m_swapchain->getColorSpaceName();
        stats.is_hdr_display = m_engine->m_swapchain->isHdr();
        stats.hdr_mode_str = (m_engine->m_swapchain->getHdrMode() == HdrDisplayMode::scRGB) ? "scRGB Linear (16-bit Float)" :
                             ((m_engine->m_swapchain->getHdrMode() == HdrDisplayMode::HDR10) ? "HDR10 PQ (10-bit Rec.2020)" : "SDR sRGB (8-bit)");
    } else {
        stats.swapchain_format_str = "R8G8B8A8_UNORM (Headless Offscreen)";
        stats.swapchain_color_space_str = "SRGB_NONLINEAR";
        stats.is_hdr_display = false;
        stats.hdr_mode_str = "Headless SDR";
    }
    stats.hdr_peak_nits = m_engine->m_config.hdr_peak_nits;
    stats.hdr_paper_white_nits = m_engine->m_config.hdr_paper_white_nits;
    stats.scene_path = m_engine->isOpenWorldActive()
        ? m_engine->getActiveSceneName()
        : (m_engine->m_config.scene_path.empty() ? "Cornell Box + Specular/Refraction Spheres" : m_engine->m_config.scene_path);
    stats.hdri_path = m_engine->m_config.hdri_path;

    // Scene Authoring Metadata & Fallback Tracking
    stats.has_scene_metadata = m_engine->m_sceneData.hasSceneMetadata;
    stats.scene_source_format = m_engine->m_sceneData.sceneSourceFormat;
    stats.scene_default_spp = m_engine->m_sceneData.sceneDefaultSpp;
    stats.scene_default_max_bounces = m_engine->m_sceneData.sceneDefaultMaxBounces;
    stats.scene_default_width = m_engine->m_sceneData.sceneDefaultWidth;
    stats.scene_default_height = m_engine->m_sceneData.sceneDefaultHeight;
    stats.has_fallback_sun = m_engine->m_sceneData.hasFallbackSun;
    stats.scene_warnings = m_engine->m_sceneData.sceneWarnings;

    // 6. Active Camera Framing
    if (m_engine->m_camera) {
        glm::vec3 pos = m_engine->m_camera->getPosition();
        stats.cam_pos[0] = pos.x;
        stats.cam_pos[1] = pos.y;
        stats.cam_pos[2] = pos.z;
        stats.cam_yaw = m_engine->m_camera->getYaw();
        stats.cam_pitch = m_engine->m_camera->getPitch();
        stats.cam_fov = m_engine->m_camera->getFov();
    }

    if (m_engine->isOpenWorldActive()) {
        const auto& wsStats = m_engine->m_worldStreamer->stats();
        const auto& dsStats = m_engine->m_dynamicScene->getStreamingStats();
        const glm::vec3 relPos = m_engine->m_camera ? m_engine->m_camera->getPosition() : glm::vec3(0.0f);
        const glm::dvec3 worldPos = m_engine->m_openWorldOrigin + glm::dvec3(relPos);

        stats.open_world.active = true;
        stats.open_world.world_source = m_engine->getActiveSceneName();
        stats.open_world.cam_world_pos[0] = worldPos.x;
        stats.open_world.cam_world_pos[1] = worldPos.y;
        stats.open_world.cam_world_pos[2] = worldPos.z;
        stats.open_world.world_origin[0] = m_engine->m_openWorldOrigin.x;
        stats.open_world.world_origin[1] = m_engine->m_openWorldOrigin.y;
        stats.open_world.world_origin[2] = m_engine->m_openWorldOrigin.z;
        stats.open_world.cam_sector[0] = wsStats.currentCameraSector.x;
        stats.open_world.cam_sector[1] = wsStats.currentCameraSector.z;
        stats.open_world.active_sectors = wsStats.activeSectors;
        stats.open_world.generating_sectors = wsStats.generatingSectors;
        stats.open_world.streaming_sectors = wsStats.streamingSectors;
        stats.open_world.resident_sectors = wsStats.residentSectors;
        stats.open_world.high_res_sectors = wsStats.highResUpgradedSectors;
        stats.open_world.active_horizon_tiles = wsStats.activeHorizonTiles;
        stats.open_world.resident_horizon_tiles = wsStats.residentHorizonTiles;
        stats.open_world.visible_horizon_tiles = wsStats.visibleHorizonTiles;
        stats.open_world.horizon_swaps_total = wsStats.horizonSwapsTotal;
        stats.open_world.active_cross_fades = wsStats.activeCrossFades;
        stats.open_world.cross_fades_completed = wsStats.crossFadesCompletedTotal;
        stats.open_world.horizon_draw_dist_km = wsStats.horizonDrawDistanceMeters * 0.001;
        stats.open_world.active_cluster_groups = wsStats.activeClusterGroups;
        stats.open_world.fine_clusters_resident = wsStats.fineClustersResident;
        stats.open_world.cluster_promotions = wsStats.clusterPromotionsTotal;
        stats.open_world.cluster_demotions = wsStats.clusterDemotionsTotal;
        stats.open_world.active_dag_nodes = wsStats.activeDagNodes;
        stats.open_world.shared_prototype_blases = wsStats.sharedPrototypeBlasCount;
        stats.open_world.shared_grove_blases = wsStats.sharedGroveBlasCount;
        stats.open_world.detail_cell_blases = wsStats.detailCellBlasCount;
        stats.open_world.proxy_cell_blases = wsStats.proxyCellBlasCount;
        stats.open_world.proxy_tlas_instances = m_engine->m_dynamicScene->getProxyTlasInstanceCount();
        stats.open_world.forest_grove_instances = wsStats.forestGroveInstances;
        stats.open_world.visible_trees = wsStats.visibleTrees;
        stats.open_world.viewport_trees = m_engine->m_camera
            ? m_engine->m_worldStreamer->countTreesInFrustum(
                  worldPos,
                  m_engine->m_camera->getFront(),
                  m_engine->m_camera->getRight(),
                  m_engine->m_camera->getUp(),
                  m_engine->m_camera->getFov(),
                  m_engine->m_camera->getAspect())
            : wsStats.visibleTrees;
        stats.open_world.sectors_loaded_total = wsStats.sectorsLoadedTotal;
        stats.open_world.sectors_unloaded_total = wsStats.sectorsUnloadedTotal;
        stats.open_world.origin_rebases_total = wsStats.originRebasesTotal;
        stats.open_world.meshes_queued = dsStats.meshesQueued;
        stats.open_world.meshes_in_flight = dsStats.meshesInFlight;
        stats.open_world.meshes_resident = dsStats.meshesResident;
        stats.open_world.textures_queued = dsStats.texturesQueued;
        stats.open_world.textures_in_flight = dsStats.texturesInFlight;
        stats.open_world.textures_resident = dsStats.texturesResident;
        stats.open_world.meshes_evicted_total = dsStats.meshesEvictedTotal;
        stats.open_world.textures_evicted_total = dsStats.texturesEvictedTotal;
        stats.open_world.tracked_vram_mb = static_cast<double>(dsStats.trackedTotalVramBytes) / (1024.0 * 1024.0);
        stats.open_world.soft_vram_budget_mb = static_cast<double>(m_engine->m_dynamicScene->getStreamingBudget().softVramBudgetBytes) / (1024.0 * 1024.0);
    }

    for (const auto& tally : m_configTallies) {
        if (tally.frameCount <= 2 && m_configTallies.size() > 1) {
            bool hasSubstantial = false;
            for (const auto& other : m_configTallies) {
                if (other.frameCount >= 5) {
                    hasSubstantial = true;
                    break;
                }
            }
            if (hasSubstantial) {
                continue;
            }
        }
        FrameStats::ConfigTallySummary s;
        s.label = tally.label;
        s.frame_count = tally.frameCount;
        s.avg_frame_time_ms = tally.getAvgFrameTimeMs();
        s.min_frame_time_ms = tally.frameCount == 0 ? 0.0 : tally.minFrameTimeMs;
        s.max_frame_time_ms = tally.maxFrameTimeMs;
        s.std_dev_frame_time_ms = tally.getStdDevFrameTimeMs();
        s.avg_fps = tally.getAvgFps();
        s.primary_gpu_time_ms = tally.getAvgPrimaryRtMs();
        s.secondary_gpu_time_ms = tally.getAvgSecondaryRtMs();
        s.upways_time_ms = tally.getAvgDenoiserUpscaleMs();
        s.tonemap_time_ms = tally.getAvgTonemapMs();
        s.gigarays_per_second = tally.getRayThroughput() * 1e-9;
        s.target_frame_time_ms = m_engine->m_config.target_frame_time_ms;
        s.target_achieved = tally.isTargetAchieved(m_engine->m_config.target_frame_time_ms);

        const bool tallyIsUpways = (tally.key.denoiser == DenoiserMode::Upways || tally.key.upscaler == UpscalerMode::Upways);
        const bool tallyIsFfxRr = !tallyIsUpways && (tally.key.denoiser == DenoiserMode::FfxRayRegeneration);
        const bool tallyIsReblur = !tallyIsUpways && (tally.key.denoiser == DenoiserMode::Reblur);

        s.pipeline_stages.denoiser_upscale_ms = tally.getAvgDenoiserUpscaleMs();
        s.pipeline_stages.denoiser_mode = tallyIsUpways ? "upways" : (tallyIsFfxRr ? "ffx_ray_regeneration" : (tallyIsReblur ? "reblur" : "none"));
        for (size_t p = 0; p < 6; ++p) {
            s.pipeline_stages.denoise_pass_ms[p] = tally.getAvgDenoisePassMs(p);
        }

        if (tally.frameCount > 0) {
            stats.primary_gpu_time_ms = tally.getAvgPrimaryRtMs();
            stats.secondary_gpu_time_ms = tally.getAvgSecondaryRtMs();
            stats.tonemap_time_ms = tally.getAvgTonemapMs();
            stats.upways_time_ms = tally.getAvgDenoiserUpscaleMs();
        }

        // If this tally has post-warmup denoiser samples, also populate top-level denoiser_profiler_stats with the steady-state average
        if (tally.denoisePassSampleCount > 0) {
            if (tallyIsUpways && stats.denoiser_profiler_stats.mode == "upways") {
                stats.denoise_pass_ms[0] = tally.getAvgDenoisePassMs(0);
                stats.denoise_pass_ms[1] = tally.getAvgDenoisePassMs(1);
                stats.denoise_pass_ms[2] = tally.getAvgDenoisePassMs(2);
                stats.denoise_pass_ms[3] = tally.getAvgDenoisePassMs(3);
                stats.denoise_pass_ms[4] = 0.0;
                stats.denoiser_profiler_stats.temporal_ms = stats.denoise_pass_ms[0];
                stats.denoiser_profiler_stats.neural_guide_ms = stats.denoise_pass_ms[1];
                stats.denoiser_profiler_stats.upscale_resolve_ms = stats.denoise_pass_ms[2];
                stats.denoiser_profiler_stats.history_copy_ms = stats.denoise_pass_ms[3];
                stats.denoiser_profiler_stats.total_pass_ms =
                    stats.denoise_pass_ms[0] + stats.denoise_pass_ms[1] + stats.denoise_pass_ms[2] + stats.denoise_pass_ms[3];
                stats.denoiser_profiler_stats.outer_envelope_ms = tally.getAvgDenoiserUpscaleMs();
                stats.upways_time_ms = tally.getAvgDenoiserUpscaleMs();
            } else if (tallyIsFfxRr && stats.denoiser_profiler_stats.mode == "ffx_ray_regeneration") {
                double sumPass = 0.0;
                for (int p = 0; p < 5; ++p) {
                    stats.denoise_pass_ms[p] = tally.getAvgDenoisePassMs(static_cast<size_t>(p));
                    sumPass += stats.denoise_pass_ms[p];
                }
                stats.denoiser_profiler_stats.temporal_ms = stats.denoise_pass_ms[0];
                stats.denoiser_profiler_stats.total_pass_ms = sumPass;
                stats.denoiser_profiler_stats.outer_envelope_ms = tally.getAvgDenoiserUpscaleMs();
                stats.upways_time_ms = tally.getAvgDenoiserUpscaleMs();
            } else if (tallyIsReblur && stats.denoiser_profiler_stats.mode == "reblur") {
                double sumPass = 0.0;
                for (int p = 0; p < 5; ++p) {
                    stats.denoise_pass_ms[p] = tally.getAvgDenoisePassMs(static_cast<size_t>(p));
                    sumPass += stats.denoise_pass_ms[p];
                }
                const double totalMs = (tally.getAvgDenoisePassMs(5) > 0.0001) ? tally.getAvgDenoisePassMs(5) : sumPass;
                stats.denoiser_profiler_stats.neural_guide_ms = stats.denoise_pass_ms[0];
                stats.denoiser_profiler_stats.temporal_ms = stats.denoise_pass_ms[1];
                stats.denoiser_profiler_stats.atrous_step2_ms = stats.denoise_pass_ms[2];
                stats.denoiser_profiler_stats.atrous_step6_ms = stats.denoise_pass_ms[3];
                stats.denoiser_profiler_stats.upscale_resolve_ms = stats.denoise_pass_ms[4];
                stats.denoiser_profiler_stats.total_pass_ms = totalMs;
                stats.denoiser_profiler_stats.outer_envelope_ms = tally.getAvgDenoiserUpscaleMs();
                stats.upways_time_ms = tally.getAvgDenoiserUpscaleMs();
            }
        }

        if (tally.hasWavefrontStages && tally.wavefrontSampleCount > 0) {
            s.pipeline_stages.is_wavefront = true;
            s.pipeline_stages.classify_ms = tally.getAvgClassifyMs();
            s.pipeline_stages.di_reuse_ms = tally.getAvgDiReuseMs();
            s.pipeline_stages.gi_reuse_ms = tally.getAvgGiReuseMs();
            s.pipeline_stages.primary_rays = tally.getAvgPrimaryRays();
            s.pipeline_stages.tonemap_ms = tally.getAvgTonemapMs();
            auto bounces = tally.getAvgBounces();
            for (const auto& b : bounces) {
                FrameStats::StageBounceSummary sb;
                sb.bounce = b.bounce;
                sb.shade_ms = b.shadeMs;
                sb.shadow_ms = b.shadowMs;
                sb.intersect_ms = std::max(0.0, b.intersectMs);
                sb.total_bounce_ms = b.totalMs;
                sb.active_rays = b.activeCount;
                sb.rays_left = b.nextCount;
                sb.shadow_rays = b.shadowCount;
                s.pipeline_stages.bounces.push_back(sb);
            }
        } else {
            s.pipeline_stages.is_wavefront = false;
            s.pipeline_stages.ray_tracing_pass_ms = tally.getAvgPrimaryRtMs();
            s.pipeline_stages.tonemap_ms = tally.getAvgTonemapMs();
        }

        s.blas_build_time_ms = tally.blasBuildTimeMs;
        s.blas_size_kb = tally.blasSizeKb;
        s.blas_triangles = tally.blasTriangles;
        s.tlas_build_time_ms = tally.tlasBuildTimeMs;
        s.tlas_size_kb = tally.tlasSizeKb;
        s.tlas_instances = tally.tlasInstances;
        s.sec_blas_build_time_ms = tally.secBlasBuildTimeMs;
        s.sec_blas_size_kb = tally.secBlasSizeKb;
        s.sec_tlas_build_time_ms = tally.secTlasBuildTimeMs;
        s.sec_tlas_size_kb = tally.secTlasSizeKb;
        s.tlas_gpu_updates = tally.tlasGpuUpdateCount;

        stats.configurations_breakdown.push_back(std::move(s));
    }

    auto copyTlasMetrics = [](const TlasTimingMetrics& src) {
        FrameStats::TlasDomainTelemetry dst{};
        dst.effective_policy = asBuildPreferenceName(src.effectivePolicy);
        dst.updates = src.updates;
        dst.active_instances = src.activeInstances;
        dst.total_instances = src.totalInstances;
        dst.capacity = src.capacity;
        dst.tlas_size_kb = src.tlasSizeKb;
        dst.scratch_size_kb = src.scratchSizeKb;
        dst.prep_mean_ms = src.prepMeanMs;
        dst.prep_p95_ms = src.prepP95Ms;
        dst.prep_p99_ms = src.prepP99Ms;
        dst.prep_max_ms = src.prepMaxMs;
        dst.build_mean_ms = src.buildMeanMs;
        dst.build_p95_ms = src.buildP95Ms;
        dst.build_p99_ms = src.buildP99Ms;
        dst.build_max_ms = src.buildMaxMs;
        dst.cpu_compact_mean_ms = src.cpuCompactMeanMs;
        dst.cpu_compact_p99_ms = src.cpuCompactP99Ms;
        dst.cpu_compact_max_ms = src.cpuCompactMaxMs;
        return dst;
    };

    if (m_engine->isOpenWorldActive()) {
        auto* asyncAs = m_engine->m_asyncAsManager
            ? m_engine->m_asyncAsManager.get()
            : m_engine->m_sceneAsManager.get();
        auto* detailAs = m_engine->m_sceneAsManager.get();
        const auto asyncMetrics = asyncAs ? asyncAs->getAsyncBlasMetrics() : BvhAsyncBlasMetrics{};
        const auto detailMetrics = (detailAs && detailAs != asyncAs)
            ? detailAs->getAsyncBlasMetrics()
            : BvhAsyncBlasMetrics{};

        const double uncompactedKb = asyncMetrics.uncompactedBlasKb + detailMetrics.uncompactedBlasKb;
        const double compactedKb = asyncMetrics.compactedBlasKb + detailMetrics.compactedBlasKb;
        const uint32_t trisBuilt = asyncMetrics.trianglesBuilt + detailMetrics.trianglesBuilt;

        stats.blas_size_kb = compactedKb;
        stats.blas_triangles = trisBuilt;
        if (m_engine->m_dynamicScene) {
            if (const auto* tlas = m_engine->m_dynamicScene->getTlas()) {
                stats.tlas_size_kb = static_cast<double>(tlas->getSize()) / 1024.0;
            }
            stats.tlas_instances = static_cast<uint32_t>(m_engine->m_dynamicScene->aliveInstanceCount());
        }

        auto& bt = stats.bvh_telemetry;
        if (asyncAs) {
            bt.blas_build_policy = asBuildPreferenceName(asyncAs->getBlasBuildPreference());
            bt.tlas_build_policy = asBuildPreferenceName(
                detailAs ? detailAs->getTlasBuildPreference() : asyncAs->getTlasBuildPreference());
        }
        bt.uncompacted_blas_kb = uncompactedKb;
        bt.compacted_blas_kb = compactedKb;
        bt.blas_compaction_ratio = (uncompactedKb > 0.0) ? (compactedKb / uncompactedKb) : 0.0;
        bt.blas_bytes_per_tri = (trisBuilt > 0u) ? ((compactedKb * 1024.0) / static_cast<double>(trisBuilt)) : 0.0;
        bt.peak_scratch_kb = std::max(asyncMetrics.peakScratchKb, detailMetrics.peakScratchKb);
        bt.async_blas_batches = asyncMetrics.batchesCompleted;
        bt.async_blas_gpu_build_mean_ms = asyncMetrics.gpuBuildMeanMs;
        bt.async_blas_gpu_build_p95_ms = asyncMetrics.gpuBuildP95Ms;
        bt.async_blas_gpu_build_p99_ms = asyncMetrics.gpuBuildP99Ms;
        bt.async_blas_gpu_build_max_ms = asyncMetrics.gpuBuildMaxMs;
        bt.async_blas_gpu_compact_mean_ms = asyncMetrics.gpuCompactMeanMs;
        bt.async_blas_gpu_compact_p95_ms = asyncMetrics.gpuCompactP95Ms;
        bt.async_blas_gpu_compact_p99_ms = asyncMetrics.gpuCompactP99Ms;
        bt.async_blas_gpu_compact_max_ms = asyncMetrics.gpuCompactMaxMs;

        if (m_engine->m_tlasUpdatePipeline) {
            bt.detail_tlas = copyTlasMetrics(m_engine->m_tlasUpdatePipeline->getTimingMetrics(
                m_engine->m_dynamicScene ? m_engine->m_dynamicScene->getTlas() : nullptr));
        }
        if (m_engine->m_openWorldProxyTlasUpdate) {
            bt.proxy_tlas = copyTlasMetrics(m_engine->m_openWorldProxyTlasUpdate->getTimingMetrics(
                m_engine->m_dynamicScene ? m_engine->m_dynamicScene->getProxyTlas() : nullptr));
        }
    } else if (m_engine->m_asManager) {
        stats.blas_build_time_ms = m_engine->m_asManager->getLastBlasBuildTimeMs();
        stats.blas_size_kb = m_engine->m_asManager->getBlasSizeKb();
        stats.blas_triangles = m_engine->m_asManager->getBlasTriangles();
        stats.tlas_build_time_ms = m_engine->m_asManager->getLastTlasBuildTimeMs();
        stats.tlas_size_kb = m_engine->m_asManager->getTlasSizeKb();
        stats.tlas_instances = m_engine->m_asManager->getTlasInstances();

        const auto syncMetrics = m_engine->m_asManager->getAsyncBlasMetrics();
        auto& bt = stats.bvh_telemetry;
        bt.blas_build_policy = asBuildPreferenceName(m_engine->m_asManager->getBlasBuildPreference());
        bt.tlas_build_policy = asBuildPreferenceName(m_engine->m_asManager->getTlasBuildPreference());
        bt.uncompacted_blas_kb = syncMetrics.uncompactedBlasKb;
        bt.compacted_blas_kb = syncMetrics.compactedBlasKb;
        bt.blas_compaction_ratio = (syncMetrics.uncompactedBlasKb > 0.0)
            ? (syncMetrics.compactedBlasKb / syncMetrics.uncompactedBlasKb)
            : 0.0;
        bt.blas_bytes_per_tri = (syncMetrics.trianglesBuilt > 0u)
            ? ((syncMetrics.compactedBlasKb * 1024.0) / static_cast<double>(syncMetrics.trianglesBuilt))
            : 0.0;
        bt.peak_scratch_kb = syncMetrics.peakScratchKb;
        bt.async_blas_gpu_build_mean_ms = syncMetrics.gpuBuildMeanMs;
        bt.async_blas_gpu_build_p95_ms = syncMetrics.gpuBuildP95Ms;
        bt.async_blas_gpu_build_p99_ms = syncMetrics.gpuBuildP99Ms;
        bt.async_blas_gpu_build_max_ms = syncMetrics.gpuBuildMaxMs;
        bt.async_blas_gpu_compact_mean_ms = syncMetrics.gpuCompactMeanMs;
        bt.async_blas_gpu_compact_p95_ms = syncMetrics.gpuCompactP95Ms;
        bt.async_blas_gpu_compact_p99_ms = syncMetrics.gpuCompactP99Ms;
        bt.async_blas_gpu_compact_max_ms = syncMetrics.gpuCompactMaxMs;

        if (m_engine->m_tlasUpdatePipeline) {
            bt.detail_tlas = copyTlasMetrics(m_engine->m_tlasUpdatePipeline->getTimingMetrics(m_engine->m_tlas));
        } else {
            bt.detail_tlas.effective_policy = asBuildPreferenceName(
                (m_engine->m_asManager->getTlasBuildPreference() == AsBuildPreference::FastBuild)
                    ? AsBuildPreference::FastBuild
                    : AsBuildPreference::FastTrace);
            bt.detail_tlas.tlas_size_kb = stats.tlas_size_kb;
            bt.detail_tlas.total_instances = stats.tlas_instances;
            bt.detail_tlas.active_instances = stats.tlas_instances;
            bt.detail_tlas.build_mean_ms = stats.tlas_build_time_ms;
            bt.detail_tlas.build_max_ms = stats.tlas_build_time_ms;
        }
    }
    if (m_engine->m_mgpu && m_engine->m_mgpu->getSecondaryAsManager()) {
        auto* secAs = m_engine->m_mgpu->getSecondaryAsManager();
        stats.sec_blas_build_time_ms = secAs->getLastBlasBuildTimeMs();
        stats.sec_blas_size_kb = secAs->getBlasSizeKb();
        stats.sec_tlas_build_time_ms = secAs->getLastTlasBuildTimeMs();
        stats.sec_tlas_size_kb = secAs->getTlasSizeKb();
    }
    stats.tlas_gpu_updates = m_engine->m_tlasUpdatePipeline ? m_engine->m_tlasUpdatePipeline->getGpuUpdateCount() : 0;

    return stats;
}

void TelemetryReporter::recordFrameTally(double frameTimeMs, double primRtMs, double secRtMs, double tonemapMs,
                                         const WavefrontStageSample* wfSample) {
    if (!m_engine) return;
    ConfigKey key;
    key.scene_name = m_engine->getActiveSceneName();
    key.mgpu_mode = (m_engine->m_mgpu && m_engine->m_mgpu->isMultiGpuActive() && m_engine->m_config.mgpu_mode != MultiGpuMode::Off) ? m_engine->m_config.mgpu_mode : MultiGpuMode::Off;
    key.denoiser = m_engine->m_config.denoiser_mode;
    key.enable_nrc = m_engine->m_config.enable_nrc;
    key.width = m_engine->m_config.width;
    key.height = m_engine->m_config.height;
    key.spp = (m_engine->m_governor && m_engine->m_config.adaptive_spp && m_engine->m_governor->getState().active) ? m_engine->m_governor->getState().currentSpp : m_engine->m_config.spp;
    key.max_bounces = (m_engine->m_governor && m_engine->m_config.adaptive_spp && m_engine->m_governor->getState().active) ? m_engine->m_governor->getState().currentBounces : m_engine->m_config.max_bounces;
    key.accum_format = m_engine->m_config.accum_format;
    key.tile_size = m_engine->m_config.tile_size;
    key.upscaler = m_engine->m_config.upscaler_mode;
    key.fsr_version = m_engine->m_config.fsr_version;
    if (key.upscaler == UpscalerMode::FSR) {
        if (m_engine->m_superResolution && m_engine->m_superResolution->getFsrUpscaler()) {
            key.fsr_version = m_engine->m_superResolution->getFsrUpscaler()->getActiveVersion();
        } else if (key.fsr_version == FsrVersion::Auto) {
            const bool fsr4Avail = m_engine->m_context && m_engine->m_context->supportsFsr4() &&
                                   FfxSdkRuntime::instance().isUpscalerVersionSupported(
                                       m_engine->m_context->getPhysicalDevice(),
                                       m_engine->m_context->getDevice(), 4u);
            key.fsr_version = fsr4Avail ? FsrVersion::Fsr4 : FsrVersion::Fsr3;
        }
    }
    key.mgpu_upscale_mode = m_engine->m_config.mgpu_upscale_mode;
    key.render_scale = m_engine->m_config.render_scale;

    double denoiserUpscaleMs = m_engine->m_lastUpwaysMs;
    double denoisePasses[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    uint32_t numDenoisePasses = 0;

    const bool isUpways = (key.denoiser == DenoiserMode::Upways || key.upscaler == UpscalerMode::Upways);
    if (isUpways) {
        const UpwaysPipeline* upwPtr = (m_engine->m_superResolution) ? m_engine->m_superResolution->getUpwaysPipeline() : nullptr;
        const UpwaysModel activeM = (upwPtr && upwPtr->isInitialized())
            ? upwPtr->getModel()
            : (m_engine->m_context
                   ? UpwaysPipeline::selectModel(m_engine->m_context->getPhysicalDevice(), m_engine->m_config.upways_model, m_engine->m_context->getInstance())
                   : m_engine->m_config.upways_model);
        const std::string baseName = upwaysModelName(activeM);
        const std::string wp = (upwPtr && upwPtr->isInitialized())
            ? upwPtr->getWeightsPath()
            : UpwaysPipeline::resolveWeightsPathForModel(activeM, m_engine->m_config.upways_weights_path);
        const std::string stem = wp.empty() ? "" : std::filesystem::path(wp).stem().string();
        if (!stem.empty() && stem != ("upways_" + baseName) && stem != baseName &&
            !(activeM == UpwaysModel::Stage3Ssm && stem == "upways_s3_ssm")) {
            key.upways_model_label = baseName + "/" + stem;
        } else {
            key.upways_model_label = baseName;
        }
    }

    if (isUpways && m_engine->m_superResolution && m_engine->m_superResolution->getUpwaysPipeline()) {
        auto* upw = m_engine->m_superResolution->getUpwaysPipeline();
        const auto& pt = upw->getLastPassTimings();
        if (pt.valid) {
            denoisePasses[0] = pt.prepMs;
            denoisePasses[1] = pt.denoiserMs;
            denoisePasses[2] = pt.upscalerMs;
            denoisePasses[3] = pt.resolveMs;
            numDenoisePasses = 4;
            if (denoiserUpscaleMs <= 0.0001) {
                denoiserUpscaleMs = pt.totalMs;
            }
        }
    } else if (key.denoiser == DenoiserMode::FfxRayRegeneration &&
               m_engine->m_denoiser && m_engine->m_denoiser->isInitialized()) {
        const auto& pm = m_engine->m_denoiser->getPassTimingsMs();
        for (int p = 0; p < 5; ++p) {
            denoisePasses[p] = pm[p];
        }
        numDenoisePasses = 3;
    } else if (key.denoiser == DenoiserMode::Reblur &&
               m_engine->m_reblurDenoiser && m_engine->m_reblurDenoiser->isInitialized()) {
        const auto& pm = m_engine->m_reblurDenoiser->getPassTimingsMs();
        for (int p = 0; p < 6; ++p) {
            denoisePasses[p] = pm[p];
        }
        numDenoisePasses = 6;
        if (denoiserUpscaleMs <= 0.0001 && pm[5] > 0.0001) {
            denoiserUpscaleMs = pm[5];
        }
    }

    auto updateAsMetrics = [this](ConfigStatsTally& t) {
        if (m_engine->m_asManager) {
            t.blasBuildTimeMs = m_engine->m_asManager->getLastBlasBuildTimeMs();
            t.blasSizeKb = m_engine->m_asManager->getBlasSizeKb();
            t.uncompactedBlasSizeKb = m_engine->m_asManager->getUncompactedBlasSizeKb();
            t.blasCompacted = m_engine->m_asManager->isBlasCompacted();
            t.blasTriangles = m_engine->m_asManager->getBlasTriangles();
            t.tlasBuildTimeMs = m_engine->m_asManager->getLastTlasBuildTimeMs();
            t.tlasSizeKb = m_engine->m_asManager->getTlasSizeKb();
            t.tlasInstances = m_engine->m_asManager->getTlasInstances();
        }
        if (m_engine->m_mgpu && m_engine->m_mgpu->getSecondaryAsManager()) {
            auto* secAs = m_engine->m_mgpu->getSecondaryAsManager();
            t.secBlasBuildTimeMs = secAs->getLastBlasBuildTimeMs();
            t.secBlasSizeKb = secAs->getBlasSizeKb();
            t.secTlasBuildTimeMs = secAs->getLastTlasBuildTimeMs();
            t.secTlasSizeKb = secAs->getTlasSizeKb();
        }
        t.tlasGpuUpdateCount = m_engine->m_tlasUpdatePipeline ? m_engine->m_tlasUpdatePipeline->getGpuUpdateCount() : 0;
    };

    for (auto& tally : m_configTallies) {
        if (tally.key == key) {
            tally.addSample(frameTimeMs, primRtMs, secRtMs, tonemapMs, wfSample, denoiserUpscaleMs, denoisePasses, numDenoisePasses);
            updateAsMetrics(tally);
            return;
        }
    }
    ConfigStatsTally newTally(key);
    newTally.addSample(frameTimeMs, primRtMs, secRtMs, tonemapMs, wfSample, denoiserUpscaleMs, denoisePasses, numDenoisePasses);
    updateAsMetrics(newTally);
    m_configTallies.push_back(std::move(newTally));
}

void TelemetryReporter::printExecutionSummary() const {
    if (!m_engine) return;
    Logger::info("========================================================================================");
    if (m_configTallies.empty()) {
        Logger::info("  Execution Summary: No frames rendered.");
        Logger::info("========================================================================================");
        return;
    }

    // Prune transient startup tallies (e.g. <= 2 frames sampled before window settled)
    // when a primary configuration exists
    std::vector<const ConfigStatsTally*> activeTallies;
    for (const auto& tally : m_configTallies) {
        if (tally.frameCount <= 2 && m_configTallies.size() > 1) {
            bool hasSubstantial = false;
            for (const auto& other : m_configTallies) {
                if (other.frameCount >= 5) {
                    hasSubstantial = true;
                    break;
                }
            }
            if (hasSubstantial) {
                continue; // Skip startup transient tally
            }
        }
        activeTallies.push_back(&tally);
    }

    if (activeTallies.empty()) {
        for (const auto& tally : m_configTallies) {
            activeTallies.push_back(&tally);
        }
    }

    Logger::info("  Pathways Path Tracing Engine - Execution Summary ({} Configuration{})",
                 activeTallies.size(), activeTallies.size() == 1 ? "" : "s");
    Logger::info("========================================================================================");

    for (size_t i = 0; i < activeTallies.size(); ++i) {
        const auto& tally = *activeTallies[i];
        Logger::info("  [Config {}/{}] {}", i + 1, activeTallies.size(), tally.label);
        Logger::info("    Frames Sampled:      {}", tally.frameCount);
        double minTime = tally.frameCount == 0 ? 0.0 : tally.minFrameTimeMs;
        Logger::info("    Frame Time:          avg: {:.3f} ms ({:.1f} FPS) ± {:.3f} ms (σ) | min: {:.3f} ms | max: {:.3f} ms",
                     tally.getAvgFrameTimeMs(), tally.getAvgFps(), tally.getStdDevFrameTimeMs(),
                     minTime, tally.maxFrameTimeMs);
        Logger::info("    Acceleration Structures:");
        if (tally.blasCompacted) {
            double ratio = (1.0 - (tally.blasSizeKb / tally.uncompactedBlasSizeKb)) * 100.0;
            Logger::info("      - BLAS Build:        {:.3f} ms ({:.2f} KB compacted from {:.2f} KB, -{:.1f}%, {} Triangles)",
                         tally.blasBuildTimeMs, tally.blasSizeKb, tally.uncompactedBlasSizeKb, ratio, tally.blasTriangles);
        } else {
            Logger::info("      - BLAS Build:        {:.3f} ms ({:.2f} KB, {} Triangles)",
                         tally.blasBuildTimeMs, tally.blasSizeKb, tally.blasTriangles);
        }
        Logger::info("      - TLAS Build:        {:.3f} ms ({:.2f} KB, {} Instance{})",
                         tally.tlasBuildTimeMs, tally.tlasSizeKb, tally.tlasInstances, tally.tlasInstances == 1 ? "" : "s");
        if (tally.key.mgpu_mode != MultiGpuMode::Off && tally.secBlasBuildTimeMs > 0.0) {
            Logger::info("      - Secondary BLAS:    {:.3f} ms ({:.2f} KB)",
                         tally.secBlasBuildTimeMs, tally.secBlasSizeKb);
            Logger::info("      - Secondary TLAS:    {:.3f} ms ({:.2f} KB)",
                         tally.secTlasBuildTimeMs, tally.secTlasSizeKb);
        }
        Logger::info("      - GPU TLAS Updates:  {} update{}",
                     tally.tlasGpuUpdateCount, tally.tlasGpuUpdateCount == 1 ? "" : "s");

        const double avgDenoiseSrMs = tally.getAvgDenoiserUpscaleMs();
        if (tally.key.mgpu_mode != MultiGpuMode::Off) {
            double secXferMs = m_engine->m_mgpu ? m_engine->m_mgpu->getSecondaryTransferTimeMs() : 0.0;
            if (avgDenoiseSrMs > 0.0005) {
                Logger::info("    GPU Breakdown:       GPU 0 RT: {:.3f} ms | GPU 1 RT: {:.3f} ms (Xfer: {:.3f} ms) | Denoiser/SR: {:.3f} ms | Tonemap: {:.3f} ms",
                             tally.getAvgPrimaryRtMs(), tally.getAvgSecondaryRtMs(), secXferMs, avgDenoiseSrMs, tally.getAvgTonemapMs());
            } else {
                Logger::info("    GPU Breakdown:       GPU 0 RT: {:.3f} ms | GPU 1 RT: {:.3f} ms (Xfer: {:.3f} ms) | Tonemap: {:.3f} ms",
                             tally.getAvgPrimaryRtMs(), tally.getAvgSecondaryRtMs(), secXferMs, tally.getAvgTonemapMs());
            }
            // Find single GPU baseline for speedup calculation
            double baselineMs = 0.0;
            for (const auto* other : activeTallies) {
                if (other->key.scene_name == tally.key.scene_name &&
                    other->key.mgpu_mode == MultiGpuMode::Off &&
                    other->key.width == tally.key.width &&
                    other->key.height == tally.key.height &&
                    other->key.spp == tally.key.spp &&
                    other->key.max_bounces == tally.key.max_bounces &&
                    other->key.accum_format == tally.key.accum_format &&
                    other->key.denoiser == tally.key.denoiser &&
                    other->key.upscaler == tally.key.upscaler &&
                    other->key.fsr_version == tally.key.fsr_version &&
                    std::abs(other->key.render_scale - tally.key.render_scale) < 0.001f &&
                    other->key.enable_nrc == tally.key.enable_nrc) {
                    baselineMs = other->getAvgFrameTimeMs();
                    break;
                }
            }
            if (baselineMs > 0.001) {
                double speedup = baselineMs / tally.getAvgFrameTimeMs();
                double efficiency = (speedup / 2.0) * 100.0;
                Logger::info("    Multi-GPU Scaling:   {:.2f}x speedup vs Single GPU ({:.1f}% efficiency)", speedup, efficiency);
            }
        } else {
            if (avgDenoiseSrMs > 0.0005) {
                Logger::info("    GPU Breakdown:       GPU 0 RT: {:.3f} ms | Denoiser/SR: {:.3f} ms | Tonemap: {:.3f} ms (Single GPU)",
                             tally.getAvgPrimaryRtMs(), avgDenoiseSrMs, tally.getAvgTonemapMs());
            } else {
                Logger::info("    GPU Breakdown:       GPU 0 RT: {:.3f} ms | Tonemap: {:.3f} ms (Single GPU)",
                             tally.getAvgPrimaryRtMs(), tally.getAvgTonemapMs());
            }
        }

        if (tally.hasWavefrontStages && tally.wavefrontSampleCount > 0) {
            bool inlineShadowsActive = m_engine->m_config.inline_primary_shadows;
            Logger::info("    Pipeline Stages{}:", inlineShadowsActive ? " (Inline Hardware Shadows Active)" : "");
            Logger::info("      - Classify (Primary RayGen): {:.3f} ms | {:L} rays left (100.0%)",
                         tally.getAvgClassifyMs(), tally.getAvgPrimaryRays());
            auto avgBounces = tally.getAvgBounces();
            for (const auto& b : avgBounces) {
                double bounceTotalMs = b.shadeMs + b.shadowMs + std::max(0.0, b.intersectMs) + b.gapBeforeShadeMs + b.gapBeforeShadowMs + b.gapBeforeIntersectMs;
                double rayPercent = tally.getAvgPrimaryRays() > 0 ? (static_cast<double>(b.nextCount) / tally.getAvgPrimaryRays()) * 100.0 : 0.0;
                if (b.intersectMs >= 0.0) {
                    Logger::info("      - Bounce {}: Gap1: {:.3f}ms | Shade: {:.3f} ms | Gap2: {:.3f}ms | Shadow: {:.3f} ms | Gap3: {:.3f}ms | Intersect: {:.3f} ms (Total: {:.3f} ms) | {:12L} rays left ({:5.1f}%)",
                                 b.bounce, b.gapBeforeShadeMs, b.shadeMs, b.gapBeforeShadowMs, b.shadowMs, b.gapBeforeIntersectMs, b.intersectMs,
                                 bounceTotalMs, b.nextCount, rayPercent);
                } else {
                    Logger::info("      - Bounce {}: Gap1: {:.3f}ms | Shade: {:.3f} ms | Gap2: {:.3f}ms | Shadow: {:.3f} ms | Gap3: {:.3f}ms | Intersect:   None   (Total: {:.3f} ms) | {:12L} rays left ({:5.1f}%)",
                                 b.bounce, b.gapBeforeShadeMs, b.shadeMs, b.gapBeforeShadowMs, b.shadowMs, b.gapBeforeIntersectMs,
                                 bounceTotalMs, b.nextCount, rayPercent);
                }
            }
        }

        const bool tallyIsUpways = (tally.key.denoiser == DenoiserMode::Upways || tally.key.upscaler == UpscalerMode::Upways);
        const bool tallyIsFfxRr = !tallyIsUpways && (tally.key.denoiser == DenoiserMode::FfxRayRegeneration);
        const bool tallyIsReblur = !tallyIsUpways && (tally.key.denoiser == DenoiserMode::Reblur);

        if (tallyIsUpways && (avgDenoiseSrMs > 0.0005 || tally.denoisePassSampleCount > 0)) {
            const double p1 = tally.getAvgDenoisePassMs(0);
            const double p2 = tally.getAvgDenoisePassMs(1);
            const double p3 = tally.getAvgDenoisePassMs(2);
            const double hc = tally.getAvgDenoisePassMs(3);
            const double passSum = p1 + p2 + p3 + hc;
            Logger::info("      - Upways Neural Reconstructor: {:.3f} ms (Sub-Pass Sum: {:.3f} ms)",
                         avgDenoiseSrMs, passSum);
            Logger::info("          * Prep  (L0 Bilateral Temporal EMA & L1/L2 Pack): {:.3f} ms", p1);
            Logger::info("          * S1/2/3 (Illum Pyramid + Encoders + Sana-Flow):  {:.3f} ms", p2);
            Logger::info("          * Dec+L0 (D_rad Decoder + L0 Edge-Stopped Resolve): {:.3f} ms", p3);
            Logger::info("          * S4 HR  (Continuous Subpixel Super-Resolver):      {:.3f} ms", hc);
        } else if (tallyIsFfxRr && (avgDenoiseSrMs > 0.0005 || tally.denoisePassSampleCount > 0)) {
            const double p1 = tally.getAvgDenoisePassMs(0);
            const double p2 = tally.getAvgDenoisePassMs(1);
            const double p3 = tally.getAvgDenoisePassMs(2);
            const double passSum = p1 + p2 + p3;
            const bool coupledWithFsr = (tally.key.upscaler == UpscalerMode::FSR && passSum > 0.0005);
            const double rrTotalMs = coupledWithFsr ? passSum : avgDenoiseSrMs;
            Logger::info("      - AMD FFX Ray Regeneration (1.2.1) Denoiser:     {:.3f} ms", rrTotalMs);
            Logger::info("          * Pass 1 (4-Signal + Guide Prep):            {:.3f} ms", p1);
            Logger::info("          * Pass 2 (FFX Denoiser 1.2.1):                 {:.3f} ms", p2);
            Logger::info("          * Pass 3 (Signal Compose -> Accum):            {:.3f} ms", p3);
            if (coupledWithFsr) {
                const double fsrMs = std::max(0.0, avgDenoiseSrMs - passSum);
                Logger::info("      - AMD {} Super-Resolution Upscaler:       {:.3f} ms",
                             tally.key.fsr_version == FsrVersion::Fsr4 ? "FSR 4.1 ML" : "FSR 3.1   ", fsrMs);
            }
        } else if (tallyIsReblur && (avgDenoiseSrMs > 0.0005 || tally.denoisePassSampleCount > 0)) {
            const double p0 = tally.getAvgDenoisePassMs(0);
            const double p1 = tally.getAvgDenoisePassMs(1);
            const double p2 = tally.getAvgDenoisePassMs(2);
            const double p3 = tally.getAvgDenoisePassMs(3);
            const double p4 = tally.getAvgDenoisePassMs(4);
            const double passSum = p0 + p1 + p2 + p3 + p4;
            const bool coupledWithFsr = (tally.key.upscaler == UpscalerMode::FSR && passSum > 0.0005);
            const double reblurTotalMs = coupledWithFsr ? passSum : avgDenoiseSrMs;
            Logger::info("      - Analytical ReBLUR v2 3-Dispatch Denoiser:  {:.3f} ms (Sub-Pass Sum: {:.3f} ms)",
                         reblurTotalMs, passSum);
            Logger::info("          * Pass 1 (Temporal + Curvature Spec VMV):  {:.3f} ms", p1);
            Logger::info("          * Pass 2 (Disocclusion History Fix):       {:.3f} ms", p2);
            Logger::info("          * Pass 3 (A-Trous + Edge-Stopped Resolve): {:.3f} ms", p3);
            if (p0 > 0.0005 || p4 > 0.0005) {
                Logger::info("          * Legacy Slots (Pass 0 / Pass 4):        {:.3f} / {:.3f} ms", p0, p4);
            }
            if (coupledWithFsr) {
                const double fsrMs = std::max(0.0, avgDenoiseSrMs - passSum);
                Logger::info("      - AMD {} Super-Resolution Upscaler:       {:.3f} ms",
                             tally.key.fsr_version == FsrVersion::Fsr4 ? "FSR 4.1 ML" : "FSR 3.1   ", fsrMs);
            }
        } else if (tally.key.upscaler == UpscalerMode::FSR && avgDenoiseSrMs > 0.0005) {
            Logger::info("      - AMD {} Super-Resolution Upscaler:       {:.3f} ms",
                         tally.key.fsr_version == FsrVersion::Fsr4 ? "FSR 4.1 ML" : "FSR 3.1   ", avgDenoiseSrMs);
        }

        if ((tally.hasWavefrontStages && tally.wavefrontSampleCount > 0) || avgDenoiseSrMs > 0.0005) {
            Logger::info("      - Tonemap / Resolve:         {:.3f} ms", tally.getAvgTonemapMs());
        }

        Logger::info("    Ray Throughput:      {:.2f} GigaRays/sec", tally.getRayThroughput() * 1e-9);
        if (tally.isTargetAchieved(m_engine->m_config.target_frame_time_ms)) {
            Logger::info("    Sub-{:.1f}ms Budget:    \033[32mACHIEVED\033[0m", m_engine->m_config.target_frame_time_ms);
        } else {
            Logger::info("    Sub-{:.1f}ms Budget:    \033[33mEXCEEDED\033[0m (+{:.2f} ms)",
                         m_engine->m_config.target_frame_time_ms, tally.getAvgFrameTimeMs() - m_engine->m_config.target_frame_time_ms);
        }
    }

    Logger::info("----------------------------------------------------------------------------------------");
    if (m_engine->m_spatialLightGrid) {
        const auto slg = m_engine->m_spatialLightGrid->getTimingMetrics();
        if (slg.updates > 0) {
            Logger::info("  Spatial Light Grid:  mean={:.4f} ms | p95={:.4f} ms | max={:.4f} ms | lights={} (global={}) | entries={} | maxCell={}/{} | overflows={}",
                         slg.buildMeanMs, slg.buildP95Ms, slg.buildMaxMs,
                         slg.activeLights, slg.globalLights, slg.totalBinnedEntries,
                         slg.maxCellOccupancy, SLG_MAX_LIGHTS_PER_CELL, slg.overflowCount);
        }
    }
    if (m_engine->m_deformBlasPipeline) {
        const auto df = m_engine->m_deformBlasPipeline->getTimingMetrics();
        if (df.updates > 0) {
            Logger::info("  Deforming BLAS Refit: mean={:.4f} ms (deform={:.4f} ms + refit={:.4f} ms) | p95={:.4f} ms | max={:.4f} ms | meshes={} | tris={} | refits={} | rebuilds={} | scratch={:.1f} KB",
                         df.totalMeanMs, df.deformMeanMs, df.blasRefitMeanMs,
                         df.totalP95Ms, df.totalMaxMs,
                         df.meshCount, df.totalTriangles, df.refitCount, df.rebuildCount, df.scratchKb);
        }
    }
    if (m_engine->isOpenWorldActive() && m_engine->m_dynamicScene) {
        const auto& dsStats = m_engine->m_dynamicScene->getStreamingStats();
        Logger::info("  Streaming VRAM:      tracked={:.2f} MB (mesh={:.2f} MB, tex={:.2f} MB) | demotedTex={} | evictedMesh={} | evictedTex={}",
                     static_cast<double>(dsStats.trackedTotalVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(dsStats.trackedMeshVramBytes) / (1024.0 * 1024.0),
                     static_cast<double>(dsStats.trackedTextureVramBytes) / (1024.0 * 1024.0),
                     dsStats.texturesDemotedTotal,
                     dsStats.meshesEvictedTotal,
                     dsStats.texturesEvictedTotal);
    }
    if (m_engine->m_asyncAsManager || m_engine->m_sceneAsManager) {
        AccelerationStructureManager* slabMgr = m_engine->m_asyncAsManager ? m_engine->m_asyncAsManager.get() : m_engine->m_sceneAsManager.get();
        if (slabMgr) {
            const BlasSlabPoolStats sp = slabMgr->getBlasSlabPoolStats();
            if (sp.totalSubAllocs > 0ull) {
                Logger::info("  BLAS Slab Pool:      slabs={} | allocated={:.2f}/{:.2f} MB (peak={:.2f} MB) | leases={} | subAllocs={} | frees={} | frag={:.1f}%",
                             sp.slabCount,
                             static_cast<double>(sp.allocatedBytes) / (1024.0 * 1024.0),
                             static_cast<double>(sp.totalSlabBytes) / (1024.0 * 1024.0),
                             static_cast<double>(sp.peakAllocatedBytes) / (1024.0 * 1024.0),
                             sp.activeLeases, sp.totalSubAllocs, sp.totalFrees, sp.fragmentationPct);
            }
        }
    }
    if (m_engine->m_tlasUpdatePipeline && m_engine->m_tlasUpdatePipeline->getIndirectTlasBuildCount() > 0ull) {
        Logger::info("  Indirect TLAS Builds: {} (VK_KHR_acceleration_structure indirect range)",
                     m_engine->m_tlasUpdatePipeline->getIndirectTlasBuildCount());
    }
    if (m_engine->m_cookedWorldSource) {
        const CookedStreamingStats cs = m_engine->m_cookedWorldSource->getStats();
        const double avgReadMs = (cs.chunksLoadedFromDisk > 0ull)
            ? (cs.totalReadTimeMs / static_cast<double>(cs.chunksLoadedFromDisk))
            : 0.0;
        Logger::info("  Cooked Streaming:    diskChunks={} (fallback={}, checksumErr={}) | read={:.2f} MB (uncomp={:.2f} MB) | avgRead={:.3f} ms",
                     cs.chunksLoadedFromDisk, cs.chunksFallbackGenerated, cs.checksumFailures,
                     static_cast<double>(cs.diskCompressedBytesRead) / (1024.0 * 1024.0),
                     static_cast<double>(cs.diskUncompressedBytesRead) / (1024.0 * 1024.0),
                     avgReadMs);
    }
    Logger::info("  Total Frames Rendered: {} | Validation Errors: {}", m_engine->m_totalFramesRendered, m_engine->m_context->getValidationErrors());
    Logger::info("========================================================================================");
}

} // namespace pathways
