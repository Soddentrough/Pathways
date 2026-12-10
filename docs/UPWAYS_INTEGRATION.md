# Pathways: Upways v6.3 GenSS-RT Neural Reconstructor Integration

This document summarizes the architecture, runtime precision selection, shader passes, compact ML G-buffer contract, and multi-GPU Band-Parallel execution for **Upways v6.3 (`GenSS-RT-v6.3`)** ([`UpwaysPipeline`](../src/rt/UpwaysPipeline.cpp) / [`UpwaysV6Engine`](../src/rt/UpwaysV6Engine.cpp)), activated via `--denoiser upways` (`--upways`), `--upscaler upways`, or `--scaler upways <preset>`.

---

## 1. Runtime Architecture & Precision Selection

- **Active Runtime (`UpwaysV6Engine`)**:
  - Upways 4.0 and 5.0 have been retired; [`UpwaysPipeline`](../src/rt/UpwaysPipeline.cpp) exclusively wraps [`UpwaysV6Engine`](../src/rt/UpwaysV6Engine.hpp) (`738,340` active parameters, `862,992` B weight blob).
  - Passing `--upways-version` is rejected with a configuration error ([`Config.cpp`](../src/core/Config.cpp)).
- **Precision selection (`--upways-precision auto|fp8|int8|fp16`, default `auto`)**:
  - Handled by [`UpwaysPipeline::selectPrecision`](../src/rt/UpwaysPipeline.cpp#L163-L223).
  - Queries hardware Wave32 16×16×16 `VK_KHR_cooperative_matrix` WMMA support:
    - **`auto` (Default)**: Prefers **`FP8 E4M3fn`** (`VK_EXT_shader_float8` + `shaderFloat8CooperativeMatrix`) on RDNA 4, falling back to **`INT8 QAT`** on RDNA 3 / 3.5 or drivers without FP8 WMMA. Throws if neither is supported.
    - **`fp8` / `int8`**: Explicitly selects `FP8 E4M3fn` or `INT8 QAT` (falls back via `auto` with a warning if unsupported on the device).
    - **`fp16`**: Not compiled in Upways v6.3 shaders; logs a warning and falls back to `auto` (`FP8 -> INT8`).
- **Weights & Layout ([`upways_v6_weights.hpp`](../src/rt/upways_v6_weights.hpp))**:
  - Disk blobs: [`data/models/upways_v6_weights_fp8.bin`](../data/models/upways_v6_weights_fp8.bin) and [`data/models/upways_v6_weights_int8.bin`](../data/models/upways_v6_weights_int8.bin), each **`862,992` B** (`644,608` B Q8 + `61,840` B FP32 + `156,544` B FP16 AdaLN), uploaded across 9 device SSBOs plus the CPU `AdaLnTable`. Custom blobs can be supplied via `--upways-weights <path>`.

---

## 2. Shader Passes & 18 Compute Pipelines

Upways v6.3 executes a Wave32 Cooperative Matrix WMMA + 2-block Sana linear-attention flow spatiotemporal backbone across **8 compute shaders** (compiled into FP8 `-DUPWAYS_PRECISION_MODE=0` and INT8 `-DUPWAYS_PRECISION_MODE=1` SPIR-V variants, totaling **18 compute pipelines** in [`UpwaysV6Engine::createPipelines`](../src/rt/UpwaysV6Engine.cpp)):

1. **`upways_v6_prep.comp`** (2 pipelines: `l2Downshift = 0` or `1`, active when `lrW > 2880 || lrH > 1620`): L0 bilateral temporal EMA, G-buffer unpacking into `m_geomL0` (`VK_FORMAT_R32_UINT`), and L1/L2 pyramid packing.
2. **`upways_v6_s1_illum.comp`** (3 stages): Multi-scale illumination pyramid construction.
3. **`upways_v6_s2_encoders.comp`** (2 stages): Multi-scale feature encoders.
4. **`upways_v6_s3_sana_flow.comp`** (6 stages): 2-block Sana linear-attention flow over dynamic L4 tokens (`s3Downshift`).
5. **`upways_v6_s2_drad_dec.comp`** (2 stages): Decoupled radiance decoder.
6. **`upways_v6_s2_drad_head.comp`** (1 stage): Decoder head projection.
7. **`upways_v6_l0_resolve.comp`** (1 stage): L0 edge-stopped resolve and remodulation (supports fused `RGB9E5` Band-Parallel packing).
8. **`upways_v6_s4_hr_resolve.comp`** (1 stage, dispatched when `enableSuperRes` is active): 5-tap bicubic continuous HR warp + Oklab color clamp (supports fused `RGB9E5` Band-Parallel packing).

Shared ABI: `128`-byte [`UpwaysV6PushConstants`](../src/rt/UpwaysV6Engine.hpp) with camera rotation/translation/jitter fields (`prevToCurrViewQuat`, `currToPrevTransView`, `camMotionParams`) for motion-compensated temporal reprojection.

---

## 3. Compact Live ML G-Buffer (`41 B/px`)

When `ML_CAPTURE_COMPACT_LIVE_BIT` is enabled for live Upways (or ReBLUR v2) reconstruction, primary and secondary wavefront kernels (plus `nrc_encode_infer.comp`) emit a 6-image compact G-buffer (`41 B/px` total at render resolution, Set 0 bindings `47–52`):
1. `uMlIrradiance` (`RG32UI`, 8 B/px): packed `RGB9E5` indirect diffuse + indirect specular irradiance ([`rgb9e5.glsl`](../shaders/compute/rgb9e5.glsl))
2. `uMlPrimaryGuide` (`RGBA32UI`, 16 B/px): packed primary albedo/spec-albedo, roughness, normal, depth, reactive mask
3. `uMlSurfaceMv` (`R32UI`, 4 B/px): packed 2D surface motion vectors
4. `uMlDiffHitDist` (`R8_UNORM`, 1 B/px): first-bounce diffuse hit distance
5. `uMlSpecVmv` (`RG32UI`, 8 B/px): first-bounce specular virtual motion vectors & hit distance
6. `uMlSkipCompact` (`R32UI`, 4 B/px): packed direct-miss / emissive / photon-mapped caustic skip buffer

---

## 4. Multi-GPU Upways Band-Parallel Execution

When both `--mgpu` and Upways (`--denoiser upways` or `--upscaler upways`) are active, [`MultiGpuCoordinator`](../src/mgpu/MultiGpuCoordinator.cpp) and [`MultiGpuManager`](../src/mgpu/MultiGpuManager.cpp) partition the frame into top (GPU 0) and bottom (GPU 1) horizontal bands with shared-border halo overlap instead of 2D checkerboard tiling, preserving full-neighborhood spatiotemporal filtering without cross-GPU tile seams:

- **`--upways-band-halo <8..64>`** (default `24`, rounded to a multiple of `4`): render-resolution LR halo rows computed past the split boundary on each GPU so convolution and temporal gather filters match single-GPU boundaries across the horizontal split.
- **`--upways-band-balance` / `--no-upways-band-balance`** (default enabled): dynamically adjusts `topFraction` via [`computeUpwaysBandSplit`](../src/rt/UpwaysPipeline.hpp#L98) and [`MultiGpuCoordinator::updateUpwaysBandBalance`](../src/mgpu/MultiGpuCoordinator.cpp) to balance frame times between GPU 0 and GPU 1.
- **Fused Pack & Stitch**: GPU 1 packs only its kept HR rows into `RGB9E5` directly inside `upways_v6_l0_resolve.comp` / `upways_v6_s4_hr_resolve.comp` when `UPWAYS_V6_FLAG_FUSED_BAND_PACK` is set (or via [`upways_band_pack.comp`](../shaders/compute/upways_band_pack.comp)), transfers them over zero-copy pinned host memory (Linux default) or P2P DMA-BUF (`--mgpu-transfer p2p`), and GPU 0 stitches them into the final output inside `tonemap_aces.comp` (or [`upways_band_stitch.comp`](../shaders/compute/upways_band_stitch.comp)).

---

## 5. Verification Suite

```bash
ctest --test-dir build/linux-release -R "UpwaysPipeline|MgpuFramePacing" --output-on-failure
```

Verifies:
- `128`-byte push constant ABI (`UpwaysV6PushConstants`), `computeUpwaysV6Dims` pyramid alignment (`l2Downshift` at `>2880×1620`), `RGB9E5` roundtrips, and [`computeUpwaysBandSplit`](../src/rt/UpwaysPipeline.hpp#L98) invariants.
- Weight blob size parity (`862,992` B) for [`data/models/upways_v6_weights_fp8.bin`](../data/models/upways_v6_weights_fp8.bin) and [`data/models/upways_v6_weights_int8.bin`](../data/models/upways_v6_weights_int8.bin).
- All 16 Upways v6.3 SPIR-V shader modules (FP8 + INT8) plus Band-Parallel and tonemap shaders, `selectPrecision` behavior, live RDNA 4 GPU execution (`0` Vulkan validation errors), and mGPU Band-Parallel frame pacing/stitching.
