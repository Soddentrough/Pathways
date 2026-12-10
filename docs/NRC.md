# Neural Radiance Caching (NRC) Architecture

## Overview

Pathways includes an optional online **Neural Radiance Cache (`--nrc`)** managed by [`NRCManager`](../src/rt/NRCManager.hpp) to terminate indirect diffuse ray paths early (`--nrc-bounce`, default `2`) and query an on-device **Multi-Resolution Spatial Hash Grid + Wave32 Cooperative Matrix MLP** trained continuously per frame via shadowed Bellman self-training (Müller et al., 2021).

---

## Active Compute Pipeline (`NrcBackend::NativeWave32`)

When `--nrc` is enabled on hardware supporting `VK_KHR_cooperative_matrix` (`16×16×16` FP16 Wave32 subgroup matrices, e.g., AMD RDNA 3/4), [`NRCManager`](../src/rt/NRCManager.cpp) executes a multi-resolution hash-encoded MLP across Vulkan 1.4 compute passes:

1. **Self-Training Suffix Tracing (`shaders/compute/nrc_record_helper.glsl`):**
   - A configurable fraction of rays (`--nrc-train-ratio`, default `0.04` = 4%, clamped per wave to `min(nrcTrainRatio, 0.008)` in `wavefront_shade_diffuse.comp`) trace a continuation ray `x1 -> x2` (with alpha-mask support) and record a `128`-byte `NRCTrainingRecord` (`m_trainQueue`, `m_maxTrainRecords = max(16384, pixels / 16)`).
   - Evaluates MIS-weighted emitter hits and **shadowed** Next Event Estimation (`ENABLE_INLINE_SHADOWS == 1` when `ENABLE_NRC == 1`) at `x2`, plus optional tail-vertex metadata (`hasTail > 0.5` when tail roughness $\ge 0.25$) for self-training bootstrap.
2. **Encoding & Cooperative-Matrix Inference (`shaders/compute/nrc_encode_infer.comp`):**
   - Dispatched GPU-autonomously via `vkCmdDispatchIndirect(cmd, m_counters->getBuffer(), 8)` (64 queries per workgroup = 4 Wave32 subgroups).
   - Encodes normalized world-space hit position using an **8-level multi-resolution spatial hash grid** (`NRC_ACTIVE_HASH_LEVELS = 8`, scales `16.0` to `1031.33`, `262,144` entries × `f16vec2` per table) with **4-corner 3D Freudenthal tetrahedral simplex interpolation** (`nrcSimplexCorners` in [`nrc_common.glsl`](../shaders/compute/nrc_common.glsl)), concatenated with shading normal, view direction, roughness, and diffuse albedo into a 64-channel FP16 input vector.
   - Evaluates a **3-layer Wave32 `coopMatMulAdd` MLP** (`64 -> 64 -> 64 -> 16`, **`9,360` FP16 weights**, LeakyReLU `0.01`, 3 RGB output channels) against double-buffered inference snapshots (`m_inferWeights` / `m_inferHashGrid`).
   - In 1-SPP mode (`singleQueryPerPixel == true`), `nrc_encode_infer.comp` splats radiance directly into the active output images (`resolveFlags & 0x80000000u`), bypassing `m_atomicAccumBuffer` and `nrc_resolve.comp`.
3. **Online Bellman Self-Training (`shaders/compute/nrc_train.comp`):**
   - Dispatched as a single workgroup (`1, 1, 1`, 4–8 steps × 32 samples) **concurrently with no barrier** alongside inference, because inference reads frozen snapshots (`m_inferWeights` / `m_inferHashGrid`) while training updates FP32 master weights, Adam moments, and hash-grid parameters (`m_masterWeights`, `m_adamMoments`, `m_hashGrid`).
   - For records with `hasTail > 0.5`, executes a stop-gradient forward pass at the tail vertex and supervises on the Bellman target `L_target = L_local + tailWeight * s_tailPred` using relative L2 loss; hash-grid gradients accumulate through a lock-free 256-slot per-level LDS hash accumulator.
4. **Multi-SPP Accumulation Resolve (`shaders/compute/nrc_resolve.comp`):**
   - Used when `singleQueryPerPixel == false` (multi-SPP) to resolve `m_atomicAccumBuffer` into `uAccumImage` and ML G-buffers.

---

## Backend Availability & Honest Provider Status

| Backend Enum | CLI Flag | Current Status |
| :--- | :--- | :--- |
| `NrcBackend::NativeWave32` | `--nrc-backend native` | **Active** on GPUs exposing `VK_KHR_cooperative_matrix` (allocated lazily when `--nrc` is enabled). |
| `NrcBackend::FfxRadianceCache` | `--nrc-backend ffx` | **Stub Slot Only** — AMD FidelityFX SDK 2.4.0 ships Radiance Caching `0.9.0` exclusively for DirectX 12 on Windows (`amd_fidelityfx_radiancecache_dx12.dll`); no Vulkan provider binary or source exists upstream yet. Pathways retains the dynamic `dlopen`/`LoadLibrary` module slot (`amd_fidelityfx_radiancecache_vk`) and reports stub unavailability honestly until a native Vulkan provider ships. |
| `NrcBackend::Auto` | `--nrc` (default) | Uses a native Vulkan SDK provider if dynamically loaded; otherwise selects `NativeWave32`. |

---

## Current Limitations

- **Multi-GPU Checkerboard Mode:** Secondary GPUs do not synchronize NRC weight and hash-grid updates across PCIe per frame; in `--mgpu tile` mode, NRC is disabled so even/odd tiles remain consistent, and the UI/telemetry explicitly reflects this inactive state.
