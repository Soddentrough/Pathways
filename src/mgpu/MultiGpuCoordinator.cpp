#include "mgpu/MultiGpuCoordinator.hpp"
#include "core/Logger.hpp"
#include "core/QualityGovernor.hpp"
#include "rt/CausticsPipeline.hpp"

#include <algorithm>
#include <cmath>

namespace pathways {

MultiGpuCoordinator::~MultiGpuCoordinator() {
    if (m_device != VK_NULL_HANDLE) {
        destroy(m_device);
    }
}

void MultiGpuCoordinator::init(VkDevice device, uint32_t asyncComputeQueueFamily, bool hasDedicatedAsyncCompute, float timestampPeriod) {
    m_device = device;
    m_hasDedicatedAsyncCompute = hasDedicatedAsyncCompute;
    m_timestampPeriod = timestampPeriod;
    if (hasDedicatedAsyncCompute) {
        VkCommandPoolCreateInfo asyncPoolInfo{};
        asyncPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        asyncPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        asyncPoolInfo.queueFamilyIndex = asyncComputeQueueFamily;
        vkCreateCommandPool(device, &asyncPoolInfo, nullptr, &m_asyncComputeCommandPool);

        VkCommandBufferAllocateInfo asyncAllocInfo{};
        asyncAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        asyncAllocInfo.commandPool = m_asyncComputeCommandPool;
        asyncAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        asyncAllocInfo.commandBufferCount = MAX_FRAMES_IN_FLIGHT;
        vkAllocateCommandBuffers(device, &asyncAllocInfo, m_mergeCommandBuffers.data());

        VkQueryPoolCreateInfo queryInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = MAX_FRAMES_IN_FLIGHT * 2;
        vkCreateQueryPool(device, &queryInfo, nullptr, &m_queryPool);
    }

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        vkCreateSemaphore(device, &semInfo, nullptr, &m_mergeCompleteSemaphores[i]);
    }
}

void MultiGpuCoordinator::destroy(VkDevice device) {
    m_hasDedicatedAsyncCompute = false;
    for (uint32_t i = 0; i < MAX_FRAMES_IN_FLIGHT; ++i) {
        if (m_mergeCompleteSemaphores[i] != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, m_mergeCompleteSemaphores[i], nullptr);
            m_mergeCompleteSemaphores[i] = VK_NULL_HANDLE;
        }
    }
    if (m_queryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device, m_queryPool, nullptr);
        m_queryPool = VK_NULL_HANDLE;
    }
    m_slotHasExecuted.fill(false);
    if (m_asyncComputeCommandPool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device, m_asyncComputeCommandPool, nullptr);
        m_asyncComputeCommandPool = VK_NULL_HANDLE;
    }
    m_mergeCommandBuffers.fill(VK_NULL_HANDLE);
}

MultiGpuFramePlan MultiGpuCoordinator::planAndLaunchSecondary(
    const MultiGpuPlanParams& params,
    uint32_t& inOutAccumulatedSamples,
    bool& inOutAccumReset
) {
    MultiGpuFramePlan plan{};
    plan.formatMode = (params.config.accum_format == AccumFormat::RGBA16_SFLOAT) ? 0u :
                      (params.config.accum_format == AccumFormat::RGBA32_SFLOAT) ? 1u : 2u;
    uint32_t bytesPerPixel = (plan.formatMode == 0u) ? 8 : (plan.formatMode == 2u) ? 4 : 16;
    plan.frameBytes = 0;
    plan.dstHost = nullptr;

    plan.activeMode = params.config.mgpu_mode;
    if (plan.activeMode == MultiGpuMode::Auto) {
        plan.activeMode = (params.activeSpp > 1) ? MultiGpuMode::SampleParallel : MultiGpuMode::CheckerboardTile;
    }
    if (plan.activeMode != m_lastActiveMgpuMode) {
        inOutAccumReset = true;
        inOutAccumulatedSamples = 0;
        m_lastActiveMgpuMode = plan.activeMode;
    }

    plan.tileOffsetX_sec = 2u;
    plan.tileOffsetY_sec = 0u;
    plan.tileOffsetX_prim = 1u;
    plan.tileOffsetY_prim = 0u;
    plan.mgpuBaseW = params.renderW;
    plan.mgpuBaseH = params.renderH;
    plan.dispatchWidth = plan.mgpuBaseW;
    plan.dispatchHeight = (plan.mgpuBaseH + 1) / 2;
    plan.isSampleBlendFsr3 = (params.config.upscaler_mode == UpscalerMode::FSR &&
                              params.config.mgpu_upscale_mode == MgpuUpscaleMode::SampleBlend &&
                              params.config.denoiser_mode != DenoiserMode::FfxRayRegeneration &&
                              params.config.denoiser_mode != DenoiserMode::Reblur);
    plan.totalCompositeSpp = 0u;
    plan.secAccumHistory = 0u;
    plan.mergeMode = 0u; // 0 = InterleavedScanline, 1 = CheckerboardTile, 2 = SampleParallel
    plan.primSpp = params.activeSpp;
    plan.secSpp = 0u;

    plan.uboSec = params.ubo;

    plan.secDispatchWidth = plan.dispatchWidth;
    plan.primDispatchWidth = plan.dispatchWidth;

    const bool isUpwaysActive = (params.config.denoiser_mode == DenoiserMode::Upways ||
                                 params.config.upscaler_mode == UpscalerMode::Upways ||
                                 params.config.upways_superres);
    const bool isReblurActive = (params.config.denoiser_mode == DenoiserMode::Reblur);
    const bool isSplitSignalDenoiserActive =
        (params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration);
    const bool isTrainingCapture = !params.config.capture_training_data_dir.empty();
    const bool useCompactMlLive = (isUpwaysActive || isReblurActive) && !isTrainingCapture && !isSplitSignalDenoiserActive;

    plan.isUpwaysBandParallel = (plan.activeMode == MultiGpuMode::CheckerboardTile) &&
                                isUpwaysActive &&
                                useCompactMlLive &&
                                !plan.isSampleBlendFsr3 &&
                                (params.config.upscaler_mode != UpscalerMode::FSR) &&
                                (params.renderH > 128u);

    plan.isReblurBandParallel = (plan.activeMode == MultiGpuMode::CheckerboardTile) &&
                                isReblurActive &&
                                !isUpwaysActive &&
                                useCompactMlLive &&
                                !plan.isSampleBlendFsr3 &&
                                (params.config.upscaler_mode != UpscalerMode::FSR) &&
                                !params.config.enable_caustics &&
                                (params.renderH > 128u);

    plan.isBandParallel = plan.isUpwaysBandParallel || plan.isReblurBandParallel;

    if (plan.isBandParallel) {
        const uint32_t haloLr = plan.isReblurBandParallel
            ? REBLUR_DEFAULT_BAND_HALO_LR
            : ((params.config.upways_band_halo > 0u)
                ? std::clamp((params.config.upways_band_halo + 2u) & ~3u, 8u, 64u)
                : UPWAYS_DEFAULT_BAND_HALO_LR);
        const float topFrac = params.config.upways_dynamic_band_balance
            ? m_upwaysBandBalance.topFraction
            : UPWAYS_DEFAULT_BAND_TOP_FRACTION;
        const uint32_t bandHrH = plan.isReblurBandParallel ? params.renderH : params.config.height;
        plan.upwaysBand = computeUpwaysBandSplit(params.renderH, bandHrH, haloLr, topFrac);
        plan.mergeMode = 1u;
        plan.tileOffsetX_prim = 3u;
        plan.tileOffsetY_prim = 0u;
        plan.tileOffsetX_sec = 3u;
        plan.tileOffsetY_sec = plan.upwaysBand.botLrY0;
        plan.dispatchWidth = params.renderW;
        plan.dispatchHeight = plan.upwaysBand.topLrH;
        plan.primDispatchWidth = params.renderW;
        plan.secDispatchWidth = params.renderW;
        plan.secAccumHistory = 0u;
    } else if (plan.activeMode == MultiGpuMode::CheckerboardTile) {
        plan.mergeMode = 1u;
        plan.tileOffsetX_sec = 2u;
        plan.tileOffsetY_sec = params.config.tile_size;
        plan.tileOffsetX_prim = 1u;
        plan.tileOffsetY_prim = params.config.tile_size;
        uint32_t tileSize = (params.config.tile_size == 0u) ? 64u : params.config.tile_size;
        uint32_t numTilesX = (plan.mgpuBaseW + tileSize - 1u) / tileSize;
        uint32_t maxTilesPerGpuX = (numTilesX + 1u) / 2u;
        plan.secDispatchWidth = maxTilesPerGpuX * tileSize;
        plan.primDispatchWidth = plan.secDispatchWidth;
        plan.dispatchWidth = plan.primDispatchWidth;
        plan.dispatchHeight = plan.mgpuBaseH;
        plan.secAccumHistory = 0u;
    } else if (plan.activeMode == MultiGpuMode::SampleParallel) {
        plan.mergeMode = 2u;
        plan.tileOffsetX_sec = 0u;
        plan.tileOffsetY_sec = 0u;
        plan.tileOffsetX_prim = 0u;
        plan.tileOffsetY_prim = 0u;
        plan.secDispatchWidth = plan.mgpuBaseW;
        plan.primDispatchWidth = plan.mgpuBaseW;
        plan.dispatchWidth = plan.mgpuBaseW;
        plan.dispatchHeight = plan.mgpuBaseH;
        plan.secAccumHistory = plan.isSampleBlendFsr3
            ? ((params.config.progressive_accumulation && !inOutAccumReset) ? 1u : 0u)
            : 0u;

        uint32_t currentTotalSpp = params.activeSpp;
        if (plan.isSampleBlendFsr3) {
            plan.primSpp = std::max(1u, currentTotalSpp / 2u);
            plan.secSpp = std::max(1u, currentTotalSpp / 2u);
        } else {
            plan.primSpp = std::max(1u, (currentTotalSpp + 1) / 2);
            plan.secSpp = std::max(1u, currentTotalSpp / 2);
        }
        if (params.governor && params.config.adaptive_spp && params.governor->getState().active) {
            plan.primSpp = params.governor->getState().primSpp;
            plan.secSpp = params.governor->getState().secSpp;
        }
        CameraUniform uboModified = params.ubo;
        uboModified.spp = plan.primSpp;
        plan.uboSec.spp = plan.secSpp;
        plan.uboSec.frameIndex = params.frameIndex + 1000000u;

        bool hasDenoiser = (params.config.denoiser_mode != DenoiserMode::None ||
                            params.config.upscaler_mode == UpscalerMode::Upways);
        bool fsrUpscaling = (params.config.upscaler_mode == UpscalerMode::FSR) &&
                            (params.config.getRenderWidth() < params.config.width ||
                             params.config.getRenderHeight() < params.config.height);
        bool isStationaryAccum = params.config.progressive_accumulation && !hasDenoiser && !fsrUpscaling && !params.cameraMovedLastFrame && (inOutAccumulatedSamples >= 1);
        bool upwaysSuperRes = params.config.isUpwaysSuperResActive();
        bool analyticalJitterActive = (params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration);
        bool enableJitter = !isStationaryAccum &&
                            ((params.config.upscaler_mode == UpscalerMode::FSR) || upwaysSuperRes || analyticalJitterActive);
        uint32_t jitterSeqLen = (params.config.upscaler_mode == UpscalerMode::FSR)
            ? getFsrJitterPhaseCount(plan.mgpuBaseW, params.config.width)
            : (analyticalJitterActive ? 16u : 32u);
        if (enableJitter && params.camera) {
            uint32_t phaseOffset = plan.isSampleBlendFsr3 ? (jitterSeqLen / 2u) : 0u;
            plan.uboSec = params.camera->getUniformData(params.frameIndex, plan.secSpp, params.activeBounces, params.flags,
                                                       true, plan.mgpuBaseW, plan.mgpuBaseH, phaseOffset, false, jitterSeqLen);
            plan.uboSec.frameIndex = params.frameIndex + 1000000u;
        }

        plan.totalCompositeSpp = (plan.activeMode == MultiGpuMode::SampleParallel && !plan.isSampleBlendFsr3) ? (plan.primSpp + plan.secSpp) : 0u;
        plan.uboPrim = uboModified;
        if (plan.activeMode == MultiGpuMode::SampleParallel && plan.totalCompositeSpp > 0u) {
            plan.uboPrim.spp = plan.totalCompositeSpp;
        } else {
            plan.uboPrim.spp = plan.primSpp;
        }
        if (params.cameraUbo) {
            params.cameraUbo->copyFrom(&plan.uboPrim, sizeof(CameraUniform));
        }
    }

    if (params.mgpu) {
        params.mgpu->setConfig(params.config);
    }

    if (plan.isSampleBlendFsr3) {
        plan.frameBytes = static_cast<size_t>(params.config.width) * params.config.height * 8;
    } else if (plan.isBandParallel) {
        const uint32_t outW = plan.isReblurBandParallel ? params.renderW : params.config.width;
        const uint32_t outH = plan.isReblurBandParallel ? params.renderH : params.config.height;
        plan.frameBytes = static_cast<size_t>(outW) * (outH - plan.upwaysBand.splitHrY) * 4ull;
    } else if (plan.activeMode == MultiGpuMode::SampleParallel && useCompactMlLive) {
        plan.frameBytes = static_cast<size_t>(params.renderW) * params.renderH * 8ull;
    } else if (plan.tileOffsetX_sec == 2u && useCompactMlLive) {
        auto align64k = [](size_t sz) -> size_t { return (sz + 65535u) & ~static_cast<size_t>(65535u); };
        const size_t cbPixels = static_cast<size_t>(plan.secDispatchWidth) * plan.dispatchHeight;
        size_t total = align64k(cbPixels * 8u)   // mlIrradiance
                     + align64k(cbPixels * 16u)  // mlPrimaryGuide
                     + align64k(cbPixels * 4u)   // mlSurfaceMv
                     + align64k(cbPixels * 1u)   // mlDiffHitDist
                     + align64k(cbPixels * 8u)   // mlSpecVmv
                     + align64k(cbPixels * 4u);  // mlSkipCompact
        const bool compactNeedNd = (params.config.upscaler_mode == UpscalerMode::FSR) ||
                                   params.config.enable_restir ||
                                   params.config.enable_caustics;
        if (compactNeedNd) {
            total += 2u * align64k(cbPixels * 8u); // motionVector + normalDepth
        }
        plan.frameBytes = total;
    } else {
        auto align64k = [](size_t sz) -> size_t { return (sz + 65535u) & ~static_cast<size_t>(65535u); };
        size_t radRaw = static_cast<size_t>(plan.secDispatchWidth) * plan.dispatchHeight * bytesPerPixel;
        size_t planeAligned = align64k(static_cast<size_t>(plan.secDispatchWidth) * plan.dispatchHeight * 8u);
        bool needMlGbuffers = (params.config.upscaler_mode == UpscalerMode::Upways ||
                               params.config.denoiser_mode == DenoiserMode::Upways ||
                               params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                               params.config.denoiser_mode == DenoiserMode::Reblur ||
                               !params.config.capture_training_data_dir.empty());
        bool needNormals = (needMlGbuffers ||
                            params.config.enable_restir ||
                            params.config.enable_caustics);
        bool needMvDepth = needNormals || (params.config.upscaler_mode == UpscalerMode::FSR);
        bool copyMvImage = needNormals || (needMvDepth && params.config.accum_format == AccumFormat::R11G11B10_UFLOAT);
        if (plan.tileOffsetX_sec == 2u) {
            if (needMlGbuffers) {
                plan.frameBytes = align64k(radRaw) + 8u * planeAligned;
            } else if (copyMvImage) {
                plan.frameBytes = align64k(radRaw) + (needNormals ? 2u : 1u) * planeAligned;
            } else {
                plan.frameBytes = radRaw;
            }
        } else if (plan.mergeMode == 2u && needMlGbuffers) {
            plan.frameBytes = align64k(radRaw) + 3u * planeAligned;
        } else {
            plan.frameBytes = radRaw;
        }
    }
    m_lastSecToPrimBytes = plan.frameBytes;

    if (params.mgpu && !params.mgpu->isZeroCopyActive() && !params.mgpu->isP2PDirectBarActive()) {
        plan.dstHost = params.secTransferBuffer ? params.secTransferBuffer->map() : nullptr;
    }

    plan.slot = params.config.double_buffered_shared_mem ? (params.currentFrame % 2) : 0;

    // Launch secondary GPU concurrently for current frame
    if (!params.skipRayTracing && params.mgpu) {
        glm::vec2 jitterSec(0.0f);
        const bool upwaysSuperRes = (params.config.upscaler_mode == UpscalerMode::Upways) &&
                                    (plan.mgpuBaseW < params.config.width || plan.mgpuBaseH < params.config.height || params.config.upways_superres);
        const bool hasDenoiserSec = (params.config.denoiser_mode != DenoiserMode::None ||
                                     params.config.upscaler_mode == UpscalerMode::Upways);
        const bool fsrUpscalingSec = (params.config.upscaler_mode == UpscalerMode::FSR) &&
                                     (params.config.getRenderWidth() < params.config.width ||
                                      params.config.getRenderHeight() < params.config.height);
        const bool isStationaryAccumSec = params.config.progressive_accumulation && !hasDenoiserSec && !fsrUpscalingSec &&
                                          !params.cameraMovedLastFrame && (inOutAccumulatedSamples >= 1);
        const bool analyticalJitterActive = (params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration);
        const bool enableJitter = !isStationaryAccumSec &&
                                  ((params.config.upscaler_mode == UpscalerMode::FSR) || upwaysSuperRes || analyticalJitterActive);
        const uint32_t jitterSeqLen = (params.config.upscaler_mode == UpscalerMode::FSR)
            ? getFsrJitterPhaseCount(plan.mgpuBaseW, params.config.width)
            : (analyticalJitterActive ? 16u : 32u);
        if (plan.isBandParallel) {
            jitterSec = glm::vec2(params.ubo.jitterOffset.x, params.ubo.jitterOffset.y);
        } else if (enableJitter) {
            uint32_t phaseOffset = (plan.activeMode == MultiGpuMode::SampleParallel && plan.isSampleBlendFsr3)
                ? (jitterSeqLen / 2u)
                : 0u;
            jitterSec = getHaltonJitter(params.frameIndex + phaseOffset, jitterSeqLen);
        }
        bool isSecMotion = params.cameraMovedThisFrame || params.cameraMovedLastFrame;
        params.mgpu->launchSecondaryWork(plan.uboSec, plan.slot, plan.tileOffsetX_sec, plan.tileOffsetY_sec, plan.mgpuBaseW, plan.mgpuBaseH,
                                         params.numTriangles, params.numMaterials, params.numLights,
                                         params.hasEnvMap, params.envIntensity, plan.secAccumHistory, params.activeFractionalSpp, plan.dstHost, plan.frameBytes,
                                         plan.totalCompositeSpp, params.numOpaqueTriangles,
                                         plan.isSampleBlendFsr3, params.renderW, params.renderH, params.config.width, params.config.height,
                                         jitterSec, (params.hardReset || params.temporalResetRequested), isSecMotion, params.frameIndex,
                                         params.config.upscaler_sharpening, params.config.upscaler_sharpening ? params.config.upscaler_sharpness : 0.0f,
                                         (params.config.progressive_accumulation && inOutAccumulatedSamples > 0) ? inOutAccumulatedSamples : 1u,
                                         static_cast<uint32_t>(params.effectiveWavefrontSortMode),
                                         plan.isUpwaysBandParallel, plan.upwaysBand,
                                         (params.hardReset || params.temporalResetRequested), 1.0f,
                                         plan.isReblurBandParallel, params.reblurCameraMatrices, params.upwaysCameraMotion);
    }

    return plan;
}

void MultiGpuCoordinator::resetUpwaysBandBalance(float initialTopFraction) {
    m_upwaysBandBalance = UpwaysBandBalanceState{};
    m_upwaysBandBalance.topFraction = std::clamp(initialTopFraction, 0.30f, 0.70f);
    m_upwaysBandBalance.cooldownFrames = 2u;
}

bool MultiGpuCoordinator::updateUpwaysBandBalance(
    double primTotalMs,
    double secTotalMs,
    uint32_t fullLrH,
    uint32_t fullHrH,
    uint32_t haloLr,
    bool enabled
) {
    if (!enabled ||
        !std::isfinite(primTotalMs) || !std::isfinite(secTotalMs) ||
        primTotalMs <= 0.05 || secTotalMs <= 0.05 ||
        primTotalMs > 500.0 || secTotalMs > 500.0) {
        return false;
    }

    const uint32_t effHalo = (haloLr > 0u) ? std::clamp((haloLr + 2u) & ~3u, 8u, 64u) : 0u;
    if (fullLrH <= std::max(effHalo * 4u, 32u)) {
        return false;
    }

    if (m_upwaysBandBalance.lastFullLrH != fullLrH || m_upwaysBandBalance.lastHaloLr != effHalo) {
        m_upwaysBandBalance.emaPrimMs = 0.0;
        m_upwaysBandBalance.emaSecMs = 0.0;
        m_upwaysBandBalance.samplesInWindow = 0u;
        m_upwaysBandBalance.consecutiveImbalanceFrames = 0u;
        m_upwaysBandBalance.cooldownFrames = 2u;
        m_upwaysBandBalance.lastFullLrH = fullLrH;
        m_upwaysBandBalance.lastHaloLr = effHalo;
        return false;
    }

    if (m_upwaysBandBalance.cooldownFrames > 0u) {
        --m_upwaysBandBalance.cooldownFrames;
        return false;
    }

    if (m_upwaysBandBalance.samplesInWindow == 0u) {
        m_upwaysBandBalance.emaPrimMs = primTotalMs;
        m_upwaysBandBalance.emaSecMs = secTotalMs;
    } else {
        const double alpha = (m_upwaysBandBalance.samplesInWindow < 4u) ? 0.5 : 0.25;
        m_upwaysBandBalance.emaPrimMs = alpha * primTotalMs + (1.0 - alpha) * m_upwaysBandBalance.emaPrimMs;
        m_upwaysBandBalance.emaSecMs = alpha * secTotalMs + (1.0 - alpha) * m_upwaysBandBalance.emaSecMs;
    }
    ++m_upwaysBandBalance.samplesInWindow;

    if (m_upwaysBandBalance.samplesInWindow < 2u) {
        return false;
    }

    const double diffMs = std::abs(m_upwaysBandBalance.emaSecMs - m_upwaysBandBalance.emaPrimMs);
    const double relImb = diffMs / std::max(m_upwaysBandBalance.emaPrimMs + m_upwaysBandBalance.emaSecMs, 0.1);
    if (relImb <= 0.05 || diffMs <= 0.20) {
        m_upwaysBandBalance.consecutiveImbalanceFrames = 0u;
        return false;
    }

    const double emaDiffMs = m_upwaysBandBalance.emaSecMs - m_upwaysBandBalance.emaPrimMs;
    const double instDiffMs = secTotalMs - primTotalMs;
    const double instRelImb = std::abs(instDiffMs) / std::max(primTotalMs + secTotalMs, 0.1);
    if ((instDiffMs * emaDiffMs) <= 0.0 || instRelImb <= 0.05 || std::abs(instDiffMs) <= 0.20) {
        m_upwaysBandBalance.consecutiveImbalanceFrames = 0u;
        return false;
    }

    ++m_upwaysBandBalance.consecutiveImbalanceFrames;
    if (m_upwaysBandBalance.consecutiveImbalanceFrames < 2u) {
        return false;
    }

    const double f = std::clamp(static_cast<double>(m_upwaysBandBalance.topFraction), 0.30, 0.70);
    const double denom = (1.0 - f) * m_upwaysBandBalance.emaPrimMs + f * m_upwaysBandBalance.emaSecMs;
    const double fStar = (denom > 1e-6) ? ((f * m_upwaysBandBalance.emaSecMs) / denom) : f;
    const double delta = std::clamp(0.65 * (fStar - f), -0.15, 0.15);
    const float fCand = static_cast<float>(std::clamp(f + delta, 0.30, 0.70));

    const uint32_t effHrH = std::max(1u, fullHrH);
    const UpwaysBandSplit curSplit = computeUpwaysBandSplit(fullLrH, effHrH, effHalo, m_upwaysBandBalance.topFraction);
    const UpwaysBandSplit newSplit = computeUpwaysBandSplit(fullLrH, effHrH, effHalo, fCand);
    if (newSplit.splitLrY == curSplit.splitLrY ||
        std::abs(static_cast<int>(newSplit.splitLrY) - static_cast<int>(curSplit.splitLrY)) < 16) {
        m_upwaysBandBalance.consecutiveImbalanceFrames = 0u;
        return false;
    }

    m_upwaysBandBalance.topFraction = std::clamp(
        static_cast<float>(newSplit.splitLrY) / static_cast<float>(fullLrH),
        0.30f, 0.70f
    );
    const double loggedPrimMs = m_upwaysBandBalance.emaPrimMs;
    const double loggedSecMs = m_upwaysBandBalance.emaSecMs;
    m_upwaysBandBalance.emaPrimMs = 0.0;
    m_upwaysBandBalance.emaSecMs = 0.0;
    m_upwaysBandBalance.samplesInWindow = 0u;
    m_upwaysBandBalance.consecutiveImbalanceFrames = 0u;
    m_upwaysBandBalance.cooldownFrames = 6u;
    ++m_upwaysBandBalance.adjustmentCount;

    Logger::info(
        "Multi-GPU Band-Parallel dynamic rebalance: splitLrY {} -> {} ({:.1f}% top / {:.1f}% bottom, EMA GPU0={:.2f}ms vs GPU1={:.2f}ms)",
        curSplit.splitLrY, newSplit.splitLrY,
        static_cast<double>(m_upwaysBandBalance.topFraction) * 100.0,
        (1.0 - static_cast<double>(m_upwaysBandBalance.topFraction)) * 100.0,
        loggedPrimMs, loggedSecMs
    );
    return true;
}

void MultiGpuCoordinator::recordPrimaryRayTracing(
    VkCommandBuffer cmd,
    VkQueue queue,
    VkDevice device,
    const MultiGpuFramePlan& plan,
    const MultiGpuPlanParams& params,
    uint32_t qBase,
    VkQueryPool queryPool,
    VkSemaphore rtCompleteSemaphore,
    RayTracingOrchestrator* rtOrchestrator,
    Image* frameImage,
    Image* accumImage,
    Image* mlDiffuseImage,
    Image* mlSpecularImage,
    Image* normalDepthImage,
    Image* prevNormalDepthImage,
    CausticsPipeline* causticsPipeline,
    const SceneData& sceneData,
    const std::function<void(VkCommandBuffer)>& onPreRecord,
    Image* mlSkipImage,
    Image* mlSpecAlbedoImage,
    Image* mlDirectDiffuseImage,
    Image* mlIndirectDiffuseImage,
    Image* mlDirectSpecularImage,
    Image* mlIndirectSpecularImage,
    Image* mlIrradianceImage,
    Image* mlPrimaryGuideImage,
    Image* mlSurfaceMvImage,
    Image* mlDiffHitDistImage,
    Image* mlSpecVmvImage,
    Image* mlSkipCompactImage,
    const std::function<void(VkCommandBuffer)>& onPostRecord
) {
    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo rtBeginInfo{};
    rtBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    vkBeginCommandBuffer(cmd, &rtBeginInfo);

    if (queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, queryPool, qBase, 8u); // Matches Engine::QUERIES_PER_FRAME
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool, qBase + 0);
    }

    if (onPreRecord) {
        onPreRecord(cmd);
    }

    if (!params.skipRayTracing && rtOrchestrator) {
        uint32_t primDispatchSpp = (plan.activeMode == MultiGpuMode::SampleParallel) ? plan.primSpp : params.activeSpp;
        RayTracingDispatchParams rtParams{};
        rtParams.frameSlot = params.currentFrame;
        rtParams.dispatchWidth = plan.dispatchWidth;
        rtParams.dispatchHeight = plan.dispatchHeight;
        rtParams.fullWidth = plan.mgpuBaseW;
        rtParams.fullHeight = plan.mgpuBaseH;
        rtParams.tileOffsetX = plan.tileOffsetX_prim;
        rtParams.tileOffsetY = plan.tileOffsetY_prim;
        rtParams.spp = primDispatchSpp;
        rtParams.bounces = params.activeBounces;
        rtParams.fractionalSpp = params.activeFractionalSpp;
        rtParams.totalCompositeSpp = plan.totalCompositeSpp;
        rtParams.cameraFlags = params.flags;
        rtParams.accumReset = params.accumReset;
        rtParams.isMultiGpu = true;
        rtParams.mgpuMode = plan.activeMode;
        rtParams.skipRayTracing = false;
        rtParams.frameIndex = params.frameIndex;
        rtParams.cameraMovedLastFrame = params.cameraMovedThisFrame || params.cameraMovedLastFrame;
        rtParams.diagnosticHalfTiles = false;
        rtParams.isRestirActive = params.config.enable_restir;
        rtParams.envNeeEnabled = params.envNeeEnabled;

        rtOrchestrator->recordRayTracing(
            cmd, rtParams,
            frameImage,
            accumImage,
            mlDiffuseImage,
            mlSpecularImage,
            normalDepthImage,
            prevNormalDepthImage,
            nullptr,
            causticsPipeline,
            params.governor,
            params.camera,
            sceneData,
            params.numTriangles, params.numMaterials, params.numLights, params.numOpaqueTriangles,
            params.hasEnvMap, params.envIntensity,
            params.config,
            mlSkipImage,
            mlSpecAlbedoImage,
            mlDirectDiffuseImage,
            mlIndirectDiffuseImage,
            mlDirectSpecularImage,
            mlIndirectSpecularImage,
            mlIrradianceImage,
            mlPrimaryGuideImage,
            mlSurfaceMvImage,
            mlDiffHitDistImage,
            mlSpecVmvImage,
            mlSkipCompactImage
        );
    }

    if (onPostRecord) {
        onPostRecord(cmd);
    }

    if (queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queryPool, qBase + 1);
    }
    vkEndCommandBuffer(cmd);

    VkCommandBufferSubmitInfo cmdSubmitInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdSubmitInfo.commandBuffer = cmd;

    VkSemaphoreSubmitInfo signalInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    signalInfo.semaphore = rtCompleteSemaphore;
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

    VkSubmitInfo2 rtSubmit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    rtSubmit.commandBufferInfoCount = 1;
    rtSubmit.pCommandBufferInfos = &cmdSubmitInfo;
    rtSubmit.signalSemaphoreInfoCount = 1;
    rtSubmit.pSignalSemaphoreInfos = &signalInfo;
    if (!params.skipRayTracing && params.mgpu && params.mgpu->isP2PDirectBarActive()) {
        // Ensure the secondary GPU (DMA-BUF importer) submits before the primary GPU (DMA-BUF exporter).
        // In Linux amdgpu, imported DMA-BUF BOs use implicit AMDGPU_SYNC_NE_OWNER synchronization while
        // exported native BOs use AMDGPU_SYNC_EXPLICIT; submitting the importer first avoids a false
        // dma_resv dependency on the primary GPU's ray tracing submission.
        params.mgpu->waitWorkerIdle();
    }
    vkQueueSubmit2(queue, 1, &rtSubmit, VK_NULL_HANDLE);
}

void MultiGpuCoordinator::recordMergePass(
    VkCommandBuffer activeCmd,
    const MultiGpuFramePlan& plan,
    const MultiGpuPlanParams& params,
    PostProcessPipeline* postProcess,
    Image* frameImage,
    Image* mlDiffuseImage,
    Image* normalDepthImage,
    Image* prevNormalDepthImage
) {
    (void)frameImage;
    (void)mlDiffuseImage;
    if (plan.isBandParallel) {
        return;
    }

    // Barrier: Ensure primary RT writes and secondary DMA host writes are visible before merge compute reads/writes
    VkMemoryBarrier2 rtToMergeBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    rtToMergeBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    rtToMergeBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    rtToMergeBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    rtToMergeBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;

    VkDependencyInfo rtToMergeDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    rtToMergeDep.memoryBarrierCount = 1;
    rtToMergeDep.pMemoryBarriers = &rtToMergeBarrier;
    vkCmdPipelineBarrier2(activeCmd, &rtToMergeDep);

    // Merge Pass (Skipped for SampleBlend + FSR3 since both GPUs upscale to 4K independently before resolve)
    if (!params.skipRayTracing && !plan.isSampleBlendFsr3 && postProcess) {
        const bool isUpwaysActive = (params.config.upscaler_mode == UpscalerMode::Upways ||
                                     params.config.denoiser_mode == DenoiserMode::Upways ||
                                     params.config.upways_superres);
        const bool isReblurActive = (params.config.denoiser_mode == DenoiserMode::Reblur);
        const bool isSplitSignalDenoiserActive =
            (params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration);
        const bool isTrainingCapture = !params.config.capture_training_data_dir.empty();
        const bool useCompactMlLive = (isUpwaysActive || isReblurActive) && !isTrainingCapture && !isSplitSignalDenoiserActive;
        const bool needMlGbuffers =
            (isUpwaysActive || isReblurActive || isSplitSignalDenoiserActive || isTrainingCapture);
        bool needNormals = (needMlGbuffers ||
                            params.config.enable_restir ||
                            params.config.enable_caustics);
        bool needMvDepth = needNormals || (params.config.upscaler_mode == UpscalerMode::FSR);
        uint32_t mergeGbuffersMode = needNormals ? 1u : (needMvDepth ? ((plan.formatMode != 2u) ? 3u : 2u) : 0u);
        if (plan.activeMode == MultiGpuMode::SampleParallel && useCompactMlLive) {
            mergeGbuffersMode = 32u;
        } else if (plan.activeMode == MultiGpuMode::CheckerboardTile && useCompactMlLive) {
            const bool compactNeedNd = (params.config.upscaler_mode == UpscalerMode::FSR) ||
                                       params.config.enable_restir ||
                                       params.config.enable_caustics;
            mergeGbuffersMode = 32u | (compactNeedNd ? 1u : 0u);
        } else if (needMlGbuffers) {
            mergeGbuffersMode |= 16u;
        }
        glm::mat4 viewToWorldScaled = params.ubo.viewInverse;
        viewToWorldScaled[0] *= params.ubo.projInverse[0][0];
        viewToWorldScaled[1] *= params.ubo.projInverse[1][1];
        viewToWorldScaled[2] *= -1.0f;
        glm::mat4 reprojMat = params.ubo.prevViewProj * viewToWorldScaled;
        PostProcessPipeline::MergePushConstants mergePC{
            plan.mgpuBaseW, plan.mgpuBaseH, plan.secSpp, params.config.tile_size, plan.formatMode, plan.mergeMode, plan.primSpp,
            plan.secDispatchWidth, mergeGbuffersMode,
            params.cameraMovedThisFrame ? 1u : 0u,
            params.ubo.jitterOffset.z, params.ubo.jitterOffset.w,
            reprojMat
        };

        uint32_t mergeGroupsX = (plan.mergeMode == 1u && plan.secDispatchWidth > 0u)
            ? ((plan.secDispatchWidth + 15) / 16)
            : ((plan.mgpuBaseW + 15) / 16);
        uint32_t mergeGroupsY = (plan.mergeMode == 0u) ? (((plan.mgpuBaseH + 1) / 2 + 15) / 16) : ((plan.mgpuBaseH + 15) / 16);
        postProcess->recordMerge(activeCmd, plan.slot, mergePC, mergeGroupsX, mergeGroupsY);
    }

    VkMemoryBarrier2 mergeBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    mergeBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mergeBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mergeBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mergeBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                                 VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;

    VkDependencyInfo mergeDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    mergeDep.memoryBarrierCount = 1;
    mergeDep.pMemoryBarriers = &mergeBarrier;
    vkCmdPipelineBarrier2(activeCmd, &mergeDep);

    // In CheckerboardTile mode, copy the merged full-screen normalDepthImage to prevNormalDepthImage
    // so ReSTIR PT and Caustics temporal validation see fresh odd-tile normals & depths next frame.
    if (!params.skipRayTracing && plan.activeMode == MultiGpuMode::CheckerboardTile &&
        (params.config.enable_restir || params.config.enable_caustics) &&
        normalDepthImage && prevNormalDepthImage) {
        VkImageSubresourceRange ndRange{ VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        VkImageMemoryBarrier2 preCopyBarriers[2]{};
        preCopyBarriers[0] = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        preCopyBarriers[0].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        preCopyBarriers[0].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        preCopyBarriers[0].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        preCopyBarriers[0].dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        preCopyBarriers[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        preCopyBarriers[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        preCopyBarriers[0].image = normalDepthImage->getImage();
        preCopyBarriers[0].subresourceRange = ndRange;

        preCopyBarriers[1] = { VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        preCopyBarriers[1].srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        preCopyBarriers[1].srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        preCopyBarriers[1].dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        preCopyBarriers[1].dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        preCopyBarriers[1].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        preCopyBarriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        preCopyBarriers[1].image = prevNormalDepthImage->getImage();
        preCopyBarriers[1].subresourceRange = ndRange;

        VkDependencyInfo preCopyDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        preCopyDep.imageMemoryBarrierCount = 2;
        preCopyDep.pImageMemoryBarriers = preCopyBarriers;
        vkCmdPipelineBarrier2(activeCmd, &preCopyDep);

        VkImageCopy ndCopy{};
        ndCopy.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        ndCopy.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        ndCopy.extent = {
            std::min({ plan.mgpuBaseW, normalDepthImage->getWidth(), prevNormalDepthImage->getWidth() }),
            std::min({ plan.mgpuBaseH, normalDepthImage->getHeight(), prevNormalDepthImage->getHeight() }),
            1
        };
        vkCmdCopyImage(activeCmd, normalDepthImage->getImage(), VK_IMAGE_LAYOUT_GENERAL,
                       prevNormalDepthImage->getImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &ndCopy);

        VkImageMemoryBarrier2 postCopyBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        postCopyBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        postCopyBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        postCopyBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        postCopyBarrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
        postCopyBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        postCopyBarrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        postCopyBarrier.image = prevNormalDepthImage->getImage();
        postCopyBarrier.subresourceRange = ndRange;

        VkDependencyInfo postCopyDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        postCopyDep.imageMemoryBarrierCount = 1;
        postCopyDep.pImageMemoryBarriers = &postCopyBarrier;
        vkCmdPipelineBarrier2(activeCmd, &postCopyDep);
    }

    const bool needDecoupledPost = (params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
                                    params.config.denoiser_mode == DenoiserMode::Reblur ||
                                    params.config.denoiser_mode == DenoiserMode::Upways ||
                                    params.config.upscaler_mode == UpscalerMode::Upways ||
                                    params.config.upscaler_mode == UpscalerMode::FSR);
    const bool isDenoisedWithoutRunningAvg =
        (params.config.denoiser_mode == DenoiserMode::Upways || params.config.upscaler_mode == UpscalerMode::Upways) ||
        ((params.config.denoiser_mode == DenoiserMode::FfxRayRegeneration ||
          params.config.denoiser_mode == DenoiserMode::Reblur) &&
         params.config.capture_training_data_dir.empty());
    const bool useFusedMgpuTonemap = !m_hasDedicatedAsyncCompute && !needDecoupledPost && !params.skipRayTracing && !plan.isSampleBlendFsr3 &&
                                     !params.config.visualize_mgpu_split && (plan.slot == params.currentFrame) &&
                                     postProcess && postProcess->hasFusedPipeline();

    // Running Average Accumulation Pass for Multi-GPU (FP16 Merged Frame -> Persistent History)
    if (!params.skipRayTracing && !useFusedMgpuTonemap && !isDenoisedWithoutRunningAvg &&
        postProcess && postProcess->hasRunningAvgPipeline()) {
        PostProcessPipeline::RunningAvgPushConstants avgPC{};
        avgPC.width = plan.mgpuBaseW;
        avgPC.height = plan.mgpuBaseH;
        uint32_t rawSamples = (params.config.progressive_accumulation && !params.accumReset) ? params.accumulatedSamples : 1u;
        avgPC.sampleCount = (rawSamples & 0x3FFFFFFFu) | (static_cast<uint32_t>(params.config.accum_format) << 30u);
        avgPC.invSpp = 1.0f;

        postProcess->recordRunningAvg(activeCmd, params.currentFrame, avgPC);
    }
}

void MultiGpuCoordinator::syncSecondaryTransfer(MultiGpuManager* mgpu, const MultiGpuFramePlan& plan, bool skipRayTracing) {
    if (mgpu && !skipRayTracing) {
        mgpu->syncAndTransfer(plan.slot, plan.dstHost, plan.frameBytes);
    }
}

bool MultiGpuCoordinator::executeAsyncMerge(
    VkQueue asyncComputeQueue,
    const MultiGpuFramePlan& plan,
    const MultiGpuPlanParams& params,
    PostProcessPipeline* postProcess,
    Image* frameImage,
    Image* mlDiffuseImage,
    VkSemaphore rtCompleteSemaphore,
    Image* normalDepthImage,
    Image* prevNormalDepthImage
) {
    if (!m_hasDedicatedAsyncCompute || params.skipRayTracing || plan.isSampleBlendFsr3 || plan.isBandParallel || !postProcess) {
        return false;
    }

    uint32_t slot = params.currentFrame % MAX_FRAMES_IN_FLIGHT;
    VkCommandBuffer cmd = m_mergeCommandBuffers[slot];
    if (cmd == VK_NULL_HANDLE) return false;

    // Read timestamp query results from previous execution of this slot
    if (m_slotHasExecuted[slot] && m_queryPool != VK_NULL_HANDLE) {
        uint64_t ts[2] = {0, 0};
        if (vkGetQueryPoolResults(m_device, m_queryPool, slot * 2, 2, sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            if (ts[1] > ts[0]) {
                m_lastAsyncMergeTimeMs = (ts[1] - ts[0]) * m_timestampPeriod * 1e-6;
            }
        }
    }

    vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &beginInfo);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, slot * 2, 2);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queryPool, slot * 2 + 0);
    }

    recordMergePass(cmd, plan, params, postProcess, frameImage, mlDiffuseImage, normalDepthImage, prevNormalDepthImage);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_queryPool, slot * 2 + 1);
    }

    vkEndCommandBuffer(cmd);
    m_slotHasExecuted[slot] = true;

    std::vector<VkSemaphoreSubmitInfo> waitInfos;
    VkSemaphoreSubmitInfo waitRt{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    waitRt.semaphore = rtCompleteSemaphore;
    waitRt.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    waitInfos.push_back(waitRt);

    if (params.mgpu && params.mgpu->isCrossGpuSyncActive()) {
        // Primary RT is already submitted and running on GPU 0; ensure the secondary worker thread
        // has submitted its timeline semaphore signal before submitting the async merge wait.
        params.mgpu->waitWorkerIdle();
        VkSemaphore secSem = params.mgpu->getPrimaryImportedTimelineSemaphore();
        if (secSem != VK_NULL_HANDLE) {
            VkSemaphoreSubmitInfo waitSec{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
            waitSec.semaphore = secSem;
            waitSec.value = params.mgpu->getCurrentTimelineValue();
            waitSec.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            waitInfos.push_back(waitSec);
        }
    }

    VkSemaphoreSubmitInfo signalInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    signalInfo.semaphore = m_mergeCompleteSemaphores[slot];
    signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

    VkCommandBufferSubmitInfo cmdInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
    cmdInfo.commandBuffer = cmd;

    VkSubmitInfo2 submit{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    submit.waitSemaphoreInfoCount = static_cast<uint32_t>(waitInfos.size());
    submit.pWaitSemaphoreInfos = waitInfos.data();
    submit.signalSemaphoreInfoCount = 1;
    submit.pSignalSemaphoreInfos = &signalInfo;

    vkQueueSubmit2(asyncComputeQueue, 1, &submit, VK_NULL_HANDLE);
    return true;
}

void MultiGpuCoordinator::populatePostWaitSemaphores(
    std::vector<VkSemaphoreSubmitInfo>& waitSemaphoreInfos,
    MultiGpuManager* mgpu,
    uint32_t currentFrame,
    VkSemaphore rtCompleteSemaphore,
    bool skipRayTracing,
    bool asyncMergeExecuted
) {
    if (asyncMergeExecuted) {
        uint32_t slot = currentFrame % MAX_FRAMES_IN_FLIGHT;
        VkSemaphoreSubmitInfo waitMerge{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
        waitMerge.semaphore = m_mergeCompleteSemaphores[slot];
        waitMerge.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        waitSemaphoreInfos.push_back(waitMerge);
        return;
    }

    VkSemaphoreSubmitInfo waitRt{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
    waitRt.semaphore = rtCompleteSemaphore;
    waitRt.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    waitSemaphoreInfos.push_back(waitRt);

    if (mgpu && mgpu->isCrossGpuSyncActive() && !skipRayTracing) {
        mgpu->waitWorkerIdle();
        VkSemaphore secSem = mgpu->getPrimaryImportedTimelineSemaphore();
        if (secSem != VK_NULL_HANDLE) {
            VkSemaphoreSubmitInfo waitSec{ VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO };
            waitSec.semaphore = secSem;
            waitSec.value = mgpu->getCurrentTimelineValue();
            waitSec.stageMask = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            waitSemaphoreInfos.push_back(waitSec);
        }
    }
}

} // namespace pathways
