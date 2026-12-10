# Pathways Engine Architecture Specification
## Vulkan 1.4 Real-Time Path Tracing with Autonomous Device-Generated Commands, Wavefront Microkernels, and Multi-GPU Scaling

- **Engine Baseline**: Vulkan Core 1.4 (1.4.341+)
- **Primary Hardware Targets**: AMD RDNA 4 (`gfx1201` / Radeon AI PRO R9700) and RDNA 3 architectures
- **Design Philosophy**: GPU-autonomous wavefront indirect dispatch (`vkCmdDispatchIndirect`, plus opt-in `VK_EXT_device_generated_commands` execution sets), decoupled Wave32 microkernels, zero-copy multi-GPU scaling, virtualized open-world geometry streaming, and standard cross-vendor Vulkan 1.4 without proprietary vendor extensions.

---

## 1. Architectural Philosophy & Engine Foundations

Real-time path tracing at 4K (3840×2160) within an interactive 8.33 ms (120 FPS) or 16.66 ms (60 FPS) frame budget requires structured pipeline design and register management. Traditional real-time renderers deploy **monolithic megakernels** that package ray generation, BVH traversal, material evaluation, light sampling, and secondary ray recursion into a single execution unit.

While conceptually straightforward, monolithic ray tracing pipelines encounter several hardware bottlenecks on modern wide SIMD architectures:
1. **Intra-Wave Branch & Path-Length Divergence**: SIMD execution units serialize across divergent execution paths when adjacent lanes evaluate differing materials or terminate at differing path lengths.
2. **Vector General-Purpose Register (VGPR) Bloat**: Monolithic shaders must preserve registers and samplers for all supported BSDFs simultaneously, demanding 120–145+ VGPRs per thread and capping hardware wave occupancy.
3. **Cache Locality Thrashing**: Adjacent threads access disparate textures, material buffers, and BVH nodes, degrading L0/L1 vector cache hit rates.

Pathways replaces the monolithic megakernel with a **GPU-driven Wavefront Architecture** built on Vulkan 1.4 inline hardware ray queries (`VK_KHR_ray_query`) and `vkCmdDispatchIndirect` (plus opt-in `VK_EXT_device_generated_commands`).

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   PATHWAYS WAVEFRONT PIPELINE STAGES                                  │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  [ Primary Ray Generation & Classification ] ──► wavefront_classify.comp (+ _alpha variant)
             │                                    (Hardware BVH Ray Query + Archetype Binning)
             ▼
  [ GPU-Autonomous Indirect Dispatch ] ──► vkCmdDispatchIndirect (Default) / DGC ExecSet (--dgc-execset)
             ├──────────────────────┬──────────────────────┬──────────────────────┐
             ▼                      ▼                      ▼                      ▼
     [ shade_diffuse ]      [ shade_complex ]     [ shade_dielectric ]    [ shade_emissive ]
     (Standard/Conductor)   (Clearcoat/Sheen)     (Transmission/Disp.)    (Pure Emitters)
     <=86 VGPRs, 100% Occ   <=95 VGPRs, 100% Occ  <=93 VGPRs, 100% Occ   ~78 VGPRs, 100% Occ
             │                      │                      │                      │
             └──────────────────────┴──────────────────────┴──────────────────────┘
                                    │
                                    ▼
                 [ Shadow Occlusion & Secondary Intersect ] ──► Inline B0 Shadows + 12-bit Adaptive Coherence Sort
                                    │
                                    ▼ (loop for bounce < maxBounces, or --early-bounce-cutoff)
                 [ Progressive Accumulation / Denoiser / SR ] ──► Online Mean / ReBLUR v2 / Upways v6.3 / FSR
```

---

## 2. Wavefront Decomposition & GPU-Autonomous Dispatch

Pathways decomposes light transport into decoupled, specialized compute microkernels across 6 compiled pipeline permutations (Primary Pure MC, Secondary Pure MC with `-DIS_SECONDARY_BOUNCE=1`, ReSTIR Primary/Bounce-1 Secondary, and NRC Primary/Secondary), plus lazily-loaded `_alpha` variants (`ENABLE_ALPHA_MASK=1` / `SIMPLE_OPAQUE_SHADOW=0`) bound only when scene alpha-mask or transparent shadow flags require candidate loops:

### 2.1 The Wavefront Stages
1. **Primary Ray Generation & Classification (`shaders/compute/wavefront_classify.comp`)**:
   - Traces primary rays via inline hardware `rayQueryEXT` against `topLevelAS` (Set 0 Binding 6).
   - Evaluates surface material archetype directly via the 4-byte scalar `materialArchetypes` buffer (binding 34) and emits primary G-buffers (`uMotionVectorImage`, `uNormalDepthImage`, `uMl*` compact guides).
   - Computes sorting keys (archetype or 16-bit `(archetype << 12) | morton12` when `--wavefront-sort dual` or ReSTIR is active) and atomically stages rays into Structure-of-Arrays (SoA) ray queues via 64-bit Buffer Device Addresses (BDA).
   - Writes GPU-autonomous dispatch counts directly into `IndirectCommand` (16-byte `VkDispatchIndirectCommand` per archetype) and `DGCStream`.
2. **Material Microkernel Dispatch (`vkCmdDispatchIndirect` Default / `--dgc-execset` Opt-In)**:
   - The production path binds each active material pipeline and issues `vkCmdDispatchIndirect` against GPU-classified counters (with hardware 0-workgroup skipping and zero preprocess overhead). Opt-in DGC Execution Sets (`VkIndirectExecutionSetEXT` via `vkCmdExecuteGeneratedCommandsEXT`, `--dgc-execset`) are retained for evaluation.
   - Four active material archetypes (with `CONDUCTOR` and `ALPHAMASK` aliased to `STANDARD`):
     - `wavefront_shade_diffuse.comp`: Lambertian diffuse + GGX specular + metallic conductors (`<= 86` VGPRs, **100% Wave32 occupancy** on RDNA 3/4, `0 B` scratch spills).
     - `wavefront_shade_complex.comp`: Clearcoat, sheen, anisotropy, transmission, and thin-film iridescence (`<= 95` VGPRs / `89` VGPRs secondary, **100% occupancy**).
     - `wavefront_shade_dielectric.comp`: Snell refraction, Total Internal Reflection, nested dielectrics, procedural water waves, Beer-Lambert absorption, chromatic dispersion, and inline `delta_unroll` (`<= 93` VGPRs / `84–86` VGPRs secondary, **100% occupancy**).
     - `wavefront_shade_emissive.comp`: Pure emitters (`~78` VGPRs, **100% occupancy**).
   - An unsorted monolithic fallback (`wavefront_shade.comp`) is used when `--wavefront-sort none` is set.
   - Secondary diffuse shading (`#if !IS_SECONDARY_BOUNCE`) strips normal map texture sampling and TBN perturbation, preserving vector registers and memory bandwidth for indirect GI.
3. **GPU-Driven Early-Bounce Cutoff & Next-Bounce Zeroing (`WF_RETIRE_SHADE_WORKGROUP`)**:
   - The last retiring shade workgroup tracks active continuation rays (`nextActiveCount`) via `atomicAdd(queueCounters.retiredWorkgroups, 1u)` on-GPU with zero CPU readback. When early-bounce cutoff drops active rays below threshold (or hits `maxBounces - 1`), it clears downstream indirect slots and active sequence counters so trailing bounces are hardware-skipped in zero microseconds. *(Hybrid Tail-Megakernel crossover was retired in Dec 2026; see [docs/reports/wavefront_tail_vs_dgc_review_2026_12_10.md](reports/wavefront_tail_vs_dgc_review_2026_12_10.md).)*
4. **Shadow Occlusion (`shaders/compute/wavefront_shadow.comp` & `wavefront_shadow_inline.glsl`)**:
   - Primary bounce-0 shadows run inline inside shading kernels (with optional Dual-TLAS near/far split); secondary bounce shadows execute in the decoupled `wavefront_shadow.comp` pass (`~54` VGPRs, **100% occupancy**) using compacted 32-byte `PackedShadowRay` records.
5. **Ray Traversal & Intersection (`shaders/compute/wavefront_intersect.comp`)**:
   - Evaluates fixed-function hardware BVH traversal (`~56` VGPRs, **100% occupancy**) using inline `rayQueryEXT` against `topLevelAS` (or `proxyTopLevelAS` in open-world proxy mode) and writes compact **16-byte `RayHit`** records.
   - Retrieves triangle shading attributes from the 64-byte cache-line-packed `TriangleShadeGPU` buffer (binding 2; 2 triangles per 128-byte vector cache line) and conditionally evaluates tangent frames exclusively for `COMPLEX` and `DIELECTRIC` hits.
6. **12-Bit Adaptive Coherence Sort (`shaders/compute/wavefront_coherence_sort.comp`)**:
   - Single-pass 4-stage (`prep`, `hist`, `prefix`, `scatter`) 12-bit (`4,096`-bin) counting/histogram sort combining 6-bit quantized 3D spatial Morton position and 6-bit 2D octahedral direction, governed adaptively at runtime (`WavefrontPipeline::updateAdaptiveCoherence`) for Shadow dispatches.
7. **Accumulation Resolve (`shaders/compute/accum_running_avg.comp` & `accum_tonemap_fused.comp`)**:
   - Progressive HDR accumulation using an online running-mean update (`x̄_N = mix(x̄_{N-1}, x_N, 1/N)` — an online mean, not Welford's variance algorithm), preventing highlight blowout and floating-point drift.

### 2.2 Coarse-Batch Wavefront Partitioning & 2D Macro-Tile Decomposition
Staging all ray queues simultaneously across a native 4K UHD viewport ($3840 \times 2160 = 8.29\text{M pixels}$) can exceed tight VRAM/UMA budgets. Pathways partitions the viewport dynamically via `RayTracingOrchestrator::getTargetBatchPixels()`:
1. **Hardware-Tiered Batch Pixel Budget**:
   - **Integrated GPU / APU (UMA)**: **`207,360` pixels** per batch.
   - **Discrete GPUs** (summed `DEVICE_LOCAL` heap): **`1,500,000` pixels** ($\le 8\text{ GiB}$ VRAM), **`2,000,000` pixels** ($< 15\text{ GiB}$ VRAM), and **`8,294,400` pixels** ($\ge 15\text{ GiB}$ VRAM, running full 4K in a single batch without partitioning overhead).
2. **2D Aspect-Ratio Grid Decomposition**: Rather than 1D horizontal strips (which sever vertical spatial neighbors and degrade textured cache locality), partitioned viewports split into a 2D tile grid ($2 \times 1, 2 \times 2, 4 \times 2, 3 \times 3$) matching screen aspect ratio:
   $$\text{TileWidth} = \left\lceil \frac{W}{G_x} \right\rceil, \quad \text{TileHeight} = \left\lceil \frac{H}{G_y} \right\rceil$$
3. **Adaptive Secondary Ray CU Occupancy Capping**: When `max_bounces >= 2`, auto-batches are capped at **$\le 4$** on discrete GPUs and **$\le 8$** on iGPUs/APUs so late bounces retain sufficient ray volume to saturate Compute Units. (Note: because discrete GPUs cap auto-batches at 4, resolutions above 8K scale batch size linearly unless overridden via `--macro-tiles <count>` / `--batches <count>`.)

For empirical SPM cache analysis of macro-tiling on UMA, see [docs/reports/wavefront_batching_head_to_head.md](reports/wavefront_batching_head_to_head.md).

---

## 3. Spatial, Morton & Directional Ray Coherence

To preserve cache locality across secondary ray bounces:

### 3.1 3D Spatial-Morton + Material Dual-Binning
Sorting rays purely by material restores ALU wave efficiency but disperses spatial locality across scene geometry. Pathways uses a dual-binning key:
$$\text{Key}_{16} = \big(\text{ArchetypeID} \ll 12\big) \;\vert\; \text{Morton3D}(x, y, z)_{12}$$
This clusters rays by material archetype while preserving spatial L0/L1 cache locality for texture and geometry fetches.

### 3.2 Producer-Side Directional Octant Queuing
Secondary rays scattered by rough surfaces are partitioned at emission time across 8 directional octant bins using Wave32 ballot leader-election loops:
```glsl
// Subgroup ballot leader election for octant binning
uint octant = (rayDir.x >= 0.0 ? 1 : 0) |
              (rayDir.y >= 0.0 ? 2 : 0) |
              (rayDir.z >= 0.0 ? 4 : 0);
uvec4 ballot = subgroupBallot(true);
```
Rays traversing downstream BVHs share coherent ray frustums, boosting BVH node hit rates and eliminating post-hoc sort passes.

### 3.3 Secondary Ray Radiance Clamping
To eliminate high-energy Monte Carlo fireflies caused by specular-diffuse-specular paths, secondary rays enforce scene-invariant radiance clamping:
$$\mathbf{L}_{\text{clamped}} = \min\left(\mathbf{L}_{\text{secondary}}, \frac{L_{\text{max}}}{\max(1.0, \|\mathbf{p} - \mathbf{x}\|)}\right)$$
Configurable via `--indirect-clamp` (default `35.0`), suppressing caustic fireflies with zero energy loss on primary surfaces.

---

## 4. Real-Time Multi-GPU Scaling Architecture

Pathways provides unlinked multi-GPU scaling across dual discrete GPUs (e.g. 2x AMD Radeon AI PRO R9700 32GB) over standard PCIe slots without requiring proprietary hardware bridges.

```
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│                              ZERO-COPY HOST MEMORY MULTI-GPU TOPOLOGY                                  │
└────────────────────────────────────────────────────────────────────────────────────────────────────────┘

  [ Secondary GPU (GPU 1) ]
       │
       ▼  Renders Alternate 64x64 Checkerboard Tiles
  [ Device VRAM ]
       │
       ▼  CP DMA High-Speed Posted Writes (~25 GB/s PCIe Bus Line Rate)
  [ Pinned Host RAM ] ──► VK_EXT_external_memory_host
       │
       ▼  GPU-Autonomous DMA / Pinned Host Buffering
  [ Primary GPU (GPU 0) ]
       │
       ▼  Direct Import & Tile Composite (<0.12 ms)
  [ Final 4K Swapchain Presentation ]
```

### 4.1 Push-DMA P2P via Linux DMA-BUF (`--mgpu-transfer p2p`) & Zero-Copy Host (`--mgpu-transfer host`)
- **Push-DMA P2P (`p2p`)**: The **primary** GPU (Device 0) allocates the merge buffer in its own device-local VRAM and exports it via `VK_EXT_external_memory_dma_buf` + `VK_KHR_external_memory_fd`; the **secondary** GPU (Device 1) imports the handle and pushes completed $64\times 64$ checkerboard tiles or Band-Parallel rows via posted CP DMA writes at PCIe 4.0/5.0 bus line rate (~25 GB/s, latency <0.5 ms). The primary then merges from **local** VRAM at full memory bandwidth — no shader-driven non-posted PCIe reads on the frame-critical path.
- **Zero-Copy Host Memory (`host`, Default on Linux)**: Secondary GPU streams completed tiles into 2 MiB hugepage-aligned (`MADV_HUGEPAGE`) pinned host memory (`VK_EXT_external_memory_host`) via posted CP DMA writes; the primary imports the host pointer and composites tiles in ~0.12 ms. When `--mgpu-transfer` is omitted on Linux, [`MultiGpuManager`](../src/mgpu/MultiGpuManager.cpp) defaults to `host` to avoid `amdgpu`/`radv` DMA-BUF implicit `dma_resv` serialization; on Windows or small-BAR systems it uses `p2p` when available and auto-falls back to `host`.

### 4.2 Fine-Grained 2D Checkerboard Tiling & Decoupled Async Merge
Screen space is subdivided into $64\times 64$ alternating tiles (2,040 tiles at 4K) merged on a dedicated async compute queue (`MultiGpuCoordinator::executeAsyncMerge`), scaling framerates by **$1.72\times$ to $1.93\times$** over single-GPU performance on primary/checkerboard-friendly workloads.

### 4.3 Horizontal Band-Parallel Multi-GPU (Upways v6.3 & ReBLUR v2)
When `--mgpu` runs with **Upways v6.3** or **ReBLUR v2**, the coordinator switches from checkerboard tiling to **Horizontal Band-Parallel** execution across GPU 0 (top band) and GPU 1 (bottom band) with a shared-border halo overlap (default `24` LR rows for Upways, `16` rows for ReBLUR v2) and dynamic EMA `topFraction` load balancing:
- Both GPUs execute Wavefront RT and full spatiotemporal denoising concurrently over their respective bands without cross-GPU tile seams.
- GPU 1 performs a **fused `RGB9E5` pack** (`4 B/px`) directly inside the final resolve shader (`upways_v6_l0_resolve.comp` / `upways_v6_s4_hr_resolve.comp` / `reblur_atrous_resolve.comp`), transferring ~16.6 MB/frame at 4K over pinned host memory or P2P DMA-BUF (10× less PCIe traffic than raw 41 B/px compact G-buffers).
- GPU 0 performs a **fused tonemap stitch** directly inside `tonemap_aces.comp`, eliminating standalone pack and stitch dispatches.

---

## 5. Denoising, Super-Resolution & FidelityFX SDK Integration

Pathways exposes a lazily-allocated reconstruction lineup (`0 MB` idle VRAM when inactive):

1. **Pure Monte Carlo (`--denoiser none --upscaler none`, Default)**:
   - Unbiased progressive accumulation (`accum_running_avg.comp` / `accum_tonemap_fused.comp`) in `RGBA16F`, `RGBA32F`, or `R11G11B10_UFLOAT` (with exact bitwise stochastic rounding).
2. **AMD FidelityFX Super Resolution 3.1.6 & 4.1.2 ML (`--upscaler fsr3|fsr4` / `--scaler fsr <preset>`, `src/rt/Fsr3Upscaler.cpp`)**:
   - **FSR 3.1.6**: Runs natively on both Windows Vulkan (`amd_fidelityfx_upscaler_vk.dll`) and Linux Vulkan (`libamd_fidelityfx_upscaler_vk.so`, compiled from AMD FidelityFX SDK v2.4.0 via `scripts/build_ffx_upscaler_vk_linux.py`).
   - **FSR 4.1.2 ML**: Runs natively on **Windows Vulkan** via AMD's signed `amd_fidelityfx_upscaler_vk.dll` (INT8 WMMA on RDNA 3; FP8 WMMA on RDNA 4). On **Linux Vulkan**, AMD FidelityFX SDK v2.4.0 does not yet ship an open-source or prebuilt FSR 4 `.so`, so `FfxSdkRuntime` retains an honest `dlopen` stub slot (`Auto` falls back to FSR 3.1.6; explicit `--fsr4` disables upscaling cleanly).
3. **ReBLUR v2 Real-Time Spatio-Temporal Denoiser (`--denoiser reblur`, `src/rt/ReblurDenoiserPipeline.cpp`)**:
   - 3-dispatch compact `41 B/px` zero-smear denoiser (`reblur_temporal.comp` $\to$ `reblur_history_fix.comp` $\to$ `reblur_atrous_resolve.comp`) operating over demodulated diffuse and specular streams with dedicated `uMlSkipCompact` bypass (keeping emissives and photon-mapped caustics razor-sharp) and native Horizontal Band-Parallel mGPU scaling.
4. **Upways v6.3 GenSS-RT Neural Reconstructor & Upscaler (`--denoiser upways` / `--upscaler upways` / `--scaler upways <preset>`, `src/rt/UpwaysPipeline.cpp` / `src/rt/UpwaysV6Engine.cpp`)**:
   - Wave32 `VK_KHR_cooperative_matrix` WMMA + 2-block Sana linear-attention flow neural denoiser and super-resolver (`738,340` params, `862,992 B` weights) across 8 compute shaders (18 pipelines) supporting `FP8 E4M3fn` (primary RDNA 4) and `INT8 QAT` (RDNA 3/3.5 fallback), 5-tap bicubic HR warp + Oklab clamp, and Horizontal Band-Parallel mGPU. See [`docs/UPWAYS_INTEGRATION.md`](UPWAYS_INTEGRATION.md).
5. **Native Vulkan FFX Denoiser / NRC Stubs (`src/rt/FfxSdkRuntime.cpp` / `src/rt/DenoiserPipeline.cpp` / `src/rt/NRCManager.cpp`)**:
   - Clean `dlopen`/`LoadLibrary` stub slots are retained for **AMD FSR Ray Regeneration 1.2.1** and **FSR Radiance Caching 0.9.0**, which ship in FidelityFX SDK v2.4.0 exclusively as closed-source Windows DirectX 12 DLLs (`*_dx12.dll`). When `--nrc` is enabled, `NrcBackend::Auto` uses Pathways' native Wave32 WMMA 8-level spatial hash grid + Bellman self-training 3-layer MLP (`docs/NRC.md`).

## 6. Reservoir Spatiotemporal Importance Sampling (ReSTIR PT)

Pathways implements a unified **`128 B/pixel`** ReSTIR PT path-space reservoir resampling pipeline (see `docs/RESTIR_PT_DESIGN.md`), using **`2 × 24 B`** `DiReservoirGPU` + **`2 × 32 B`** `GiReservoirGPU` + **`16 B`** `X1ContextGPU`.
Direct and bounce-1 indirect candidate generation run **inline in the wavefront shade passes** (`shaders/compute/restir_common.glsl`, `restir_di_inline.glsl`, used by `wavefront_shade_diffuse/complex.comp`), paired with standalone reuse passes `restir_di_reuse.comp` (when `--no-inline-shadows` is set, 2 spatial taps) and `restir_gi_reuse.comp` (at bounce 1, 1 temporal + 1 spatial tap); `src/rt/ReSTIRManager.cpp` is a lean owner of the per-pixel reservoir grids (lazy allocation, zero-fill on (re)alloc). Enabled via `--restir`.

- **Direct Lighting Resampling**: `24 B` `DiReservoirGPU` (light index + M, RIS weight sum, packed target/cosine, age/valid/transmission-lobe flags, oct-encoded x1 & light normals, full 16-bit per-channel area-light UV via `packUnorm2x16`, primary distance). Surfaces with `roughness < 0.20` (and `metallic > 0.5 && roughness < 0.25` in DI spatial reuse) are gated out to preserve sharp specular highlights.
- **Temporal & Spatial Reservoir Reuse**: The previous frame's grid is sampled at the MV-reprojected pixel plus `1–2` randomly rotated spatial taps (inline/standalone DI) or `1` spatial tap (GI), reconnected with exact solid-angle measure ratios, M-truncated by `--restir-m-cap`, and gated by normal/depth disocclusion checks.
- **Finalization**: Full GGX + diffuse BRDF evaluation of the winning light with a decoupled shadow check.
- **Indirect Path-Space Resampling**: Partitioned across the full sphere $S^2 = \Omega_{\text{GI}} \sqcup (S^2 \setminus \Omega_{\text{GI}})$ (`roughness >= 0.20 && metallic < 0.50`) using `16 B` `X1ContextGPU` and `32 B` planar-SoA `GiReservoirGPU` (world-space `posX/Y/Z`, shadowed $\hat{L}_2$, weight sum, $\hat{p}$, $d_{\text{src}}$, oct `n2`, age/M). Reconnected winners enqueue a stream-compacted `32 B` `PackedShadowRay` into `ShadowRayQueue` (binding 12) for decoupled visibility replay in `wavefront_shadow.comp`.
- **Debug views** (`--debug-view`, also a GUI combo): overwrites the output image with live reservoir state via `shaders/compute/restir_debug_view.comp`.

---

## 7. OpenUSD Ingestion, Open-World Virtualized Streaming & Lighting Systems

### 7.1 OpenUSD Stage Ingestion & Static-Subset Macro-BLAS Clustering
- **High-Density Point Instancing (`UsdGeomPointInstancer`, `UsdLoader.cpp`)**: Evaluates scenes with tens of thousands of instances and tens of millions of expanded triangles (e.g. `PointInstancedMedCity.usd` with 40,001 instances and ~49M triangles) using deduplicated prototype BLASes.
- **Static-Subset Macro-BLAS Clustering (`--macro-blas`)**: `SceneGeometryPipeline::clusterInstancesToMacroBlas` merges static instance subsets via Morton-ordered agglomerative SAH clustering with a 3D guard grid that preserves dynamic/animated instances cleanly.

### 7.2 Open-World Virtualized Geometry, Dual-TLAS & Cooked Streaming
- **Cluster-DAGs & Dual-Tree Spatial BVH (`src/streaming/`)**: Bottom-up Garland–Heckbert QEM Cluster DAGs (`ClusterDagBuilder`), 64-tri meshlet clustering (`MeshletClusterBuilder`), `WorldStreamer` floating-origin double-precision XZ rebasing (`512 m`), nested `LOD 1..8` quadtree horizon cascades, `LOD 0` `3×3` sub-cell forest BLASes (`320 m` shadow margin), `LOD 1` baked child forest HLODs (`380 m`), and Dual-TLAS Detail (`binding 6`) vs. apothem-inscribed Proxy (`binding 56`) split ([`PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md`](PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md)).
- **Cooked Binary Streaming & Zero-Hole VRAM Budget**: `CookedBinarySectorSource` (`--cook-world` / `--cooked-world`) streams `world.pwmanifest` + zlib `.pwchunk` payloads with 64-bit FNV-1a checksums; `DynamicSceneRegistry::enforceVramBudget()` runs non-destructive texture mip-demotion before sibling-group zero-hole LRU eviction.
- **GPU BLAS Slab Pool & Track 6 Indirect TLAS Compaction**: `GpuBlasSlabPool` sub-allocates compacted BLASes out of 32 MB coalescing VMA slabs; `GpuTlasUpdatePipeline` (`update_tlas_instances.comp`) compacts active TLAS instances on-GPU and dispatches `vkCmdBuildAccelerationStructuresIndirectKHR` when supported.
- **Batched GPU Deforming BLAS (`GpuDeformBlasPipeline`)**: Compute vertex/normal deformation + single batched `vkCmdBuildAccelerationStructuresKHR` across up to 512 dynamic BLASes (`--world-deform-meshes`).
- **OpenUSD Payload & BVH Stress Sources**: `UsdPayloadSectorSource` (`--usd-world`) and `BvhStressSectorSource` (`--world-stress`, `--bvh-*`).

### 7.3 4-Ary Light Tree, Spatial Light Grid & Video Billboards
- **4-Ary BFS Light Tree (`src/scene/LightTree.hpp`)**: 32-byte nodes with $K \le 8$ Vose alias leaves, coplanar quad coalescing, and exact `O(log4 N)` MIS PDFs (`--no-light-tree` disables).
- **Camera-Centered Spatial Light Grid (`SpatialLightGridPipeline`, Set 0 Binding 57)**: `32×16×32` (`16,384` cells, `24 m` cell size) GPU-built light grid (`build_light_grid.comp`) for $O(1)$ open-world local light sampling alongside `--world-time day|dusk|night`.
- **Animated Video Billboards (`src/video/`)**: Optional FFmpeg CPU decode (`VideoDecoder`) staged via double-buffered async Vulkan transfer-queue uploads synchronized with a timeline semaphore (`VideoBillboardManager`) and mirrored across mGPU devices.

---

## 8. Hardware Data Structures & Cache-Line Alignment

On modern GPU architectures such as AMD RDNA 4 (`gfx1201`), vector cache lines ($L0$ and $L1$) are strictly **128 bytes**. When memory transactions access unaligned data or structures that straddle 128-byte boundaries, the memory subsystem issues two memory requests instead of one—incurring a 100% bandwidth penalty ("split cache-line penalty"). Pathways structures all geometry and material buffers to ensure optimal cache-line alignment and minimal memory bandwidth.

### 8.1 64-Byte Geometry Shading Buffer (`TriangleShadeGPU`)

In traditional rasterization and path tracing engines, triangle vertex positions, normals, texture coordinates, and tangents are interleaved into a single fat vertex structure (e.g. 160+ bytes per triangle). In a wavefront path tracer, however:
1. **Hardware BVH Traversal** requires only vertex positions during acceleration structure building (`VkAccelerationStructureGeometryTrianglesDataKHR`). Traversal itself runs in fixed-function ray tracing hardware.
2. **Shading Kernels** need surface normals, texture coordinates, tangents, and material IDs to evaluate BSDFs and sample textures; they do *not* require vertex positions because world-space hit points are computed from ray origins, direction, and ray query hit distances $t$ ($\mathbf{p} = \mathbf{o} + t \cdot \mathbf{d}$).

Pathways segregates positions from shading geometry into two decoupled buffers:
- **`m_positionBuffer`**: A contiguous array of 16-byte `glm::vec4(x, y, z, 1.0f)` positions used strictly for hardware BLAS builds (`VK_KHR_ray_tracing_position_fetch` reconstructs exact hit positions inside hardware BVH leaves without binding `m_positionBuffer` to shading descriptor sets).
- **`m_triangleShadeBuffer` (`TriangleShadeGPU`)**: An aligned **64-byte** structure containing exclusively the attributes required during shading — **2 triangles per 128-byte RDNA 4 vector cache line**, so consecutive triangle fetches never straddle a cache-line boundary. Normals and tangents are octahedrally encoded (4 bytes each instead of 16) while UVs are stored in full 32-bit `float` precision (`24 B`) to eliminate half-float texture swim on tiled architectural meshes:

| Field | GLSL / C++ Type | Byte Size | Description |
| :--- | :--- | :---: | :--- |
| `octNormal0/1/2` | `uint32_t` × 3 | 12 | Per-vertex normals, octahedral 32-bit encoding (`unpackOct32`) |
| `octTan0/1/2` | `uint32_t` × 3 | 12 | Per-vertex tangents, octahedral 32-bit encoding |
| `tanSigns` | `uint32_t` | 4 | Tangent handedness signs (bit-packed) |
| `materialId` | `uint32_t` | 4 | Scene material index |
| `uv0x..uv2y` | `float` × 6 | 24 | Full FP32 per-vertex texture coordinates (`(uv0x, uv0y)`, `(uv1x, uv1y)`, `(uv2x, uv2y)`) |
| `padding0` + `reserved0` | `uint32_t` × 2 | 8 | Emissive triangle-to-light mapping ID (`padding0`) & signed object-space mean curvature `kappaObj` (`reserved0`). *(Half-float ray-cone LOD `C_Delta` is stored in the upper 16 bits of `tanSigns`.)* |
| **Total** | | **64 Bytes** | **2 triangles per 128B Vector Cache Line (0 Split Cache-Line Penalty)** |

```cpp
struct alignas(16) TriangleShadeGPU {
    uint32_t octNormal0 = 0;  // oct-encoded normal, vertex 0
    uint32_t octNormal1 = 0;
    uint32_t octNormal2 = 0;
    uint32_t octTan0 = 0;     // oct-encoded tangent, vertex 0
    uint32_t octTan1 = 0;
    uint32_t octTan2 = 0;
    uint32_t tanSigns = 0;    // [15:0] tangent handedness signs; [31:16] half-float ray-cone LOD C_Delta
    uint32_t materialId = 0;
    float uv0x = 0.0f, uv0y = 0.0f;
    float uv1x = 0.0f, uv1y = 0.0f;
    float uv2x = 0.0f, uv2y = 0.0f;
    uint32_t padding0 = 0;    // emissive triangle-to-light mapping ID
    uint32_t reserved0 = 0;   // floatBitsToUint(kappaObj) signed object-space mean curvature
};
static_assert(sizeof(TriangleShadeGPU) == 64, "TriangleShadeGPU must be exactly 64 bytes (2 triangles per 128B cache line)");
```

### 8.2 Compact 64-Byte Shading Material Buffer (`ShadeMaterialGPU`, Binding 35)

Full physical material descriptions (`MaterialGPU`, 208 bytes) contain extended parameters for clearcoat, transmission, dispersion, sheen, and thin-film iridescence. In high-frequency shading (diffuse, primary ray dispatch, and shadow queries), the vast majority of hits require only core albedo, emissive, metallic-roughness, IOR, and texture handles.

Pathways introduces a compact 64-byte material representation (`ShadeMaterialGPU`) bound at descriptor binding 35:
- **Cache Packing**: Exactly **two** `ShadeMaterialGPU` entries fit into a single 128-byte vector cache line.
- **Bandwidth Reduction**: Accessing material state incurs 64 bytes instead of 208 bytes—a **69.2% reduction in material read bandwidth**.

| Field | Type | Size | Packed Contents |
| :--- | :--- | :---: | :--- |
| `albedo` | `vec4` | 16 | Base color factor (linear RGBA) |
| `emissive_spec` | `vec4` | 16 | `xyz`: Emissive factor (linear RGB), `w`: Specular factor |
| `pbrParams` | `vec4` | 16 | `x`: Roughness, `y`: Metallic, `z`: IOR, `w`: Diffuse transmission factor |
| `tex_flags` | `uvec4` | 16 | `x`: 12-bit `albedoTex` \| `alphaMode` \| `isThin` \| `isTransmissive` \| 12-bit `normalTex` \| `alphaCutoff[3:0]`<br>`y`: 12-bit `mrTex` \| `alphaCutoff[7:4]` \| 12-bit `emissiveTex`<br>`z`: 12-bit `diffTransTex` \| 12-bit `specularTex` \| `rhoMaxU8` (`[31:24]`)<br>`w`: `typeFlags[15:0]` \| `packHalf16(normalScale)[31:16]` |
| **Total** | | **64 Bytes** | **Packs 2 materials per 128B cache line (`alignas(16)`)** |

### 8.3 4-Byte Scalar Material Archetype Buffer (`materialArchetypes`, Binding 34)

During ray classification (`wavefront_classify.comp`) and ray intersection (`wavefront_intersect.comp`), the engine must identify each surface hit's BSDF archetype to route the ray to the correct queue or decide whether to evaluate tangents:
$$\text{Archetype} \in \{\text{Diffuse}, \text{Dielectric}, \text{Conductor}, \text{Complex}, \text{Emissive}, \text{Passthrough}\}$$
Instead of reading 64-byte or 208-byte material records, Pathways binds a dedicated array of 32-bit scalars (`uint materialArchetypes[]`) at binding 34:
- Direct index lookup: `uint archetype = materialArchetypes[matId];`
- **Zero Structure Cache Bloat**: Keeps classification and intersection inner loops lean, saving 60–204 bytes of memory fetch per ray hit and preserving VGPR registers.

### 8.4 Secondary Bounce Tangent & Normal Map Bypass

Secondary indirect bounces in diffuse environments carry low-frequency global illumination. Evaluating high-frequency normal maps and loading tangent frames on secondary diffuse bounces introduces significant ALU and memory overhead for imperceptible visual difference.

Pathways deploys a two-tier tangent bypass:
1. **Intersection Bypass (`wavefront_intersect.comp`)**:
   Tangent vectors (`tan0_v0`, `tan1_v1`, `tan2_v2`, `tanSigns`) and object-to-world tangent matrix multiplications are executed **only** if the hit archetype is `COMPLEX` or `DIELECTRIC`:
   ```glsl
   if (archetype == MATERIAL_ARCHETYPE_COMPLEX || 
       archetype == MATERIAL_ARCHETYPE_DIELECTRIC) {
       tanDir = getTriangleTangent(tri, closestBary);
       tanDir = normalize(mat3(hitO2w) * tanDir);
       tanSign = getTriangleTangentSign(tri);
   }
   ```
   Standard/diffuse and emissive hits bypass tangent loads and $3\times 3$ matrix transforms.
2. **Shading Bypass (`wavefront_shade_diffuse.comp`)**:
   Compile-time specialization (`#if !IS_SECONDARY_BOUNCE`) strips normal map texture reads, unpack half operations, and TBN orthonormalization from secondary bounce shaders, keeping secondary diffuse shading within **$\le 86$ VGPRs (`100%` Wave32 occupancy)** on RDNA 3/4.

### 8.5 Descriptor Set Binding Table

The primary wavefront compute pipelines bind scene and queue resources through **Descriptor Set 0** (bindings `0..57`, with legacy bindings `3` and `8` retired) and bindless textures through **Descriptor Set 1** (`UPDATE_AFTER_BIND`):

| Set / Binding | Resource Type | Name | Stride / Size | Purpose |
| :---: | :--- | :--- | :---: | :--- |
| **0 / 0** | `storageImage` | `uAccumImage` | RGBA32F / RGBA16F | Progressive accumulation & render target |
| **0 / 1** | `uniformBuffer` | `CameraUBO` | 320 B | Camera projection, view matrices, unjittered VP, jitter offset, resolution |
| **0 / 2** | `storageBuffer` | `TrianglesBuffer` | **64 B** | Cache-line-packed shading geometry (`TriangleShadeGPU`, 2 triangles per 128 B vector cache line) |
| **0 / 4** | `storageBuffer` | `MaterialsBuffer` | 208 B | Full glTF 2.0 extended PBR materials (`MaterialGPU`) |
| **0 / 5** | `storageBuffer` | `LightsBuffer` | 128 B | Analytical & emissive scene lights (1 cache line per light) |
| **0 / 6** | `accelerationStructure` | `topLevelAS` | — | Hardware Detail Top-Level Acceleration Structure (TLAS) |
| **0 / 7** | `combinedImageSampler` | `environmentMap` | — | HDR/EXR equirectangular environment texture |
| **0 / 9–10** | `storageBuffer[2]` | `InRayStateQueue` / `OutRayStateQueue` | 16 B | Ping-pong ray state queues (throughput, seed, pixel index, flags) |
| **0 / 11** | `storageBuffer` | `QueueCounters` | 256 B | Atomic workgroup, retirement, and ray queue counters |
| **0 / 12** | `storageBuffer` | `ShadowRayQueue` | **32 B**/ray | Stream-compacted `PackedShadowRay` queue (NEE + ReSTIR GI replay visibility) |
| **0 / 13–14** | `storageBuffer` | `IndirectCommand` / `DGCStream` | 128 KiB / 64 KiB | GPU-generated indirect dispatch arguments & DGC token streams |
| **0 / 15–16** | `storageBuffer[2]` | `InRayGeomQueue` / `OutRayGeomQueue` | 16 B | Ping-pong ray geometry queues |
| **0 / 17** | `storageBuffer` | `RayHitQueue` | **16 B** | Compacted ray intersection hit records (`RayHit`) |
| **0 / 18–19** | `storageBuffer` | `MaterialIndexQueue` / `SecondaryIndexQueue` | Variable | Sorted material index queue (`4×4 B/ray`) & lazy 8-bin directional queue (`8×4 B/ray`) |
| **0 / 20–22** | `storageBuffer` | `NRCQuery` / `NRCTrain` / `NRCCounters` | 80 B / 128 B / 256 B | Neural radiance caching query, self-training, and counter buffers |
| **0 / 23–24** | `storageImage` | `uMotionVectorImage` / `uNormalDepthImage` | RGBA16F | 2.5D temporal motion vectors and G-Buffer normal/depth |
| **0 / 25** | `storageBuffer` | `LightTreeBuffer` | 32 B | Hierarchical 4-ary BFS Light Tree nodes & Vose alias leaves |
| **0 / 26–29** | `storageImage` | `uMlAlbedoRoughness` / `SpecMotion` / `Diffuse` / `Specular` | RGBA16F | Denoising feature maps & separated diffuse/specular buffers |
| **0 / 30** | `storageBuffer` | `InstancesBuffer` | **160 B** | Scene mesh instance transforms (`transform`, `invTransform` storing $M_{t-1}$), triangle BDA, `meshId` (`InstanceGPU`) |
| **0 / 31** | `storageImage` | `uCausticImage` | RGBA16F | Forward photon-traced caustic splat target |
| **0 / 32** | `storageBuffer` | `ReSTIRReservoirsBuffer` | **24 B**/px | ReSTIR PT direct reservoirs (`DiReservoirGPU`), current frame slot (write) |
| **0 / 33** | `storageImage` | `uPrevNormalDepthImage` | RGBA16F | Previous frame G-Buffer normal/depth for temporal reprojection |
| **0 / 34** | `storageBuffer` | `MaterialArchetypesBuffer` | **4 B** | Compact scalar BSDF archetype lookup buffer |
| **0 / 35** | `storageBuffer` | `ShadeMaterialsBuffer` | **64 B** | Compact cache-line aligned shading material buffer (`ShadeMaterialGPU`) |
| **0 / 36** | `storageBuffer` | `HistoryReservoirsBuffer` | **24 B**/px | ReSTIR PT direct reservoirs (`DiReservoirGPU`), previous frame slot |
| **0 / 37** | `storageBuffer` | `X1ContextsBuffer` | **16 B**/px | ReSTIR PT: BRDF context at primary hit (`X1ContextGPU`) |
| **0 / 38–39** | `storageBuffer` | `GiCurrentReservoirs` / `GiHistoryReservoirs` | **32 B**/px | ReSTIR PT indirect reservoirs (`GiReservoirGPU` planar SoA) |
| **0 / 40–41** | `storageImage` | `uMlSkipImage` / `uMlSpecAlbedoImage` | RGBA16F | Legacy/4-signal skip mask & specular albedo guide |
| **0 / 42–45** | `storageImage` | `uDirectDiffuse` / `IndirectDiffuse` / `DirectSpecular` / `IndirectSpecular` | RGBA16F | 4-signal split radiance outputs (for training capture / diagnostics) |
| **0 / 46** | `storageBuffer` | `EnvImportanceBuffer` | Variable | Environment map importance sampling CDF / alias table |
| **0 / 47–52** | `storageImage` | `uMlIrradiance` .. `uMlSkipCompact` | `41 B/px` total | Compact live ML G-buffer (`rg32ui`, `rgba32ui`, `r32ui`, `r8`, `rg32ui`, `r32ui`) for Upways v6.3 & ReBLUR v2 |
| **0 / 53–55** | `storageBuffer` | `CoherenceSortMeta` / `Keys` / `SortedIndices` | Variable | 12-bit adaptive coherence sort metadata, keys, and sorted ray indices |
| **0 / 56** | `accelerationStructure` | `proxyTopLevelAS` | — | Open-world Proxy Top-Level Acceleration Structure (Dual-TLAS split) |
| **0 / 57** | `storageBuffer` | `SpatialLightGridBuffer` | 2.00 MiB | Camera-centered `32×16×32` Spatial Light Grid (`16,384 × 128 B` cells + 128 B header) |
| **1 / 0** | `combinedImageSampler[]` | `sceneTextures[]` | `MAX_SCENE_TEXTURES = 4095` | `UPDATE_AFTER_BIND` variable-count bindless glTF/USD & video billboard textures |
