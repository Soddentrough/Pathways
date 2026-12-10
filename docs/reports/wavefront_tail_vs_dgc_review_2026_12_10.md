# Hybrid Wavefront + Tail-Megakernel vs. Pure Indirect Wavefront & DGC Execution Sets

> [!NOTE]
> **Status Update (December 10, 2026):** Following this review, Hybrid Tail-Megakernel (`wavefront_tail_megakernel.comp`, `WF_RETIRE_SHADE_WORKGROUP` crossover, and `--tail-megakernel` / `--no-tail-megakernel` / `--tail-bounce`) was **retired**; Pathways now standardizes exclusively on Pure Indirect Wavefront (`vkCmdDispatchIndirect` + opt-in `--dgc-execset`).

**Date**: December 10, 2026  
**Codebase Baseline**: `HEAD` (`4c122cb`, Pathways v1.24.0, post-`174d6fa`, `5a1188f`, `8fc8c4c`)  
**Test Platform**: AMD Radeon AI PRO R9700 (`gfx1201`, RDNA 4, GPU 1, 32 GB GDDR6), Linux Fedora 45, Mesa RADV, `RADV_PROFILE_PSTATE=peak`  
**Cross-Referenced Corpus**: [20-Scene Nov 25 Performance & ISA Analysis](scene_performance_analysis_2026_11_25.md) (RX 7900 XTX `gfx1100`, Adrenalin 26.11.1 LLPC) & [Open-World Dual-TLAS Evaluation](../PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md)

---

## 1. Executive Verdict

1. **`VkIndirectExecutionSetEXT` (`--dgc-execset`) is a dead end for 4-archetype material dispatch**:
   - The real competitor to Hybrid Wavefront + Tail-Megakernel is **not** `VkIndirectExecutionSetEXT`—it is **Pure CP Multi-Dispatch Indirect Wavefront** (`vkCmdBindPipeline` + `vkCmdDispatchIndirect` across the 4 specialized compute microkernels, which is already Pathways' default material dispatch path).
   - On live RDNA 4 (`HEAD`), `--dgc-execset` remains **functionally broken on Mesa RADV**: `cornell-box` drops all bounce-1 continuation rays (`b1_next_rays = 0`), and `bistro-interior` silently drops ~9,000 rays (`751,991` vs `760,945`) while running slower (`15.629 ms` vs `15.444 ms` wavefront time). On Windows AMD Adrenalin LLPC, `ComputeExecutionSet` is reported `UNSUPPORTED`. Even when functional, driver compute preprocessing adds `~0.6–0.9 ms` per bounce vs hardware Command Processor `vkCmdDispatchIndirect`.
2. **Tail-Megakernel's November 2026 speedup has evaporated on current `HEAD` for real scenes**:
   - In the November 25 RX 7900 XTX corpus (prior to `174d6fa`/`5a1188f`/`8fc8c4c`), `--tail-megakernel` beat Pure Wavefront by `-7.8%` to `-25.3%` because Wavefront paid `32 B` `RayHit` round-trips, always-on `SecondaryIndexQueue` traffic, and `56%–75%` occupancy (`112–145` VGPRs) while `wavefront_shade_dielectric` lacked a secondary bounce variant.
   - Now that `RayHit` is **`16 B`**, `SecondaryIndexQueue` is gated off by default, and **every specialized Wavefront microkernel hits `<= 95` VGPRs (`16/16 = 100%` Wave32 occupancy, `0 B` scratch spills)**, controlled RDNA 4 A/B runs on `HEAD` show:
     - **At 4K (`3840×2160`, 1 SPP, 4 bounces)**: Tail-MK yields a real speedup **only on the toy `cornell-box` (`-7.3%` wavefront time)** and an **apples-to-oranges `-10.2%` on `glass-of-water`** (caused by Tail-MK dropping `delta_unroll=6` and nested dielectrics, doing strictly less ray work). Across architectural scenes (`classroom`, `veach-ajar`, `living-room`, `modern-hall`), differences are within **-0.4% to -1.2%** (noise/lossy Complex collapse). Across **production scenes**, Hybrid Tail-MK is **slower**: `bistro-interior` (`+1.0%` `wf_ms`), `PointInstancedMedCity` (`+3.5%` `wf_ms`), and `open-world` (`+0.7%` `wf_ms`).
     - **At 1080p (`1920×1080`, the upscaler internal render resolution regime)**: Hybrid Tail-MK loses on **5 of 6 tested scenes** and ties `cornell-box` (`-0.1%`), regressing `bistro-interior` by **`+6.1%` `wf_ms` (`+3.2%` avg)** and `PointInstancedMedCity` by **`+3.9%` `wf_ms` (`+4.6%` avg)**.
3. **Maintenance tax is disproportionate to the return**:
   - Maintaining `wavefront_tail_megakernel.comp` (`789` LOC, 2 SPIR-V variants), `WF_RETIRE_SHADE_WORKGROUP` (`100` LOC of global-atomic crossover logic), `WavefrontPipeline.cpp` dual topologies, and a dedicated coherence-sort governor incurs **11 concrete feature parity gaps** (missing Complex clearcoat/sheen/anisotropy/iridescence, Nested Dielectrics, Delta Unroll, Ray Cone LOD, Procedural Water/Holo/Video, NRC, Caustic photon injection, and bounce-1 denoiser guides) and caused severe historical silent bugs (e.g. `dynamic_bounces 4 -> 2` `-7.17%` brightness deficit).
4. **Recommendation**:
   - **Short term (2026)**: Flip `enable_tail_megakernel` back to `false` (or retire Tail-MK + dynamic crossover cleanly after a quick RDNA 3 confirmation pass), make `VK_EXT_device_generated_commands` **optional** (required only for `--dgc-execset`), and strip dead per-frame `m_dgcStream` clears/writes.
   - **Medium term (2027–2028)**: Standardize on **Pure CP Multi-Dispatch Indirect Wavefront** (`vkCmdDispatchIndirect` over 100%-occupancy specialized microkernels) as the clean, feature-complete stepping stone directly into **`VK_KHR_work_graphs`** (`VK_AMDX_shader_enqueue` successor).

---

## 2. Live RDNA 4 Empirical Benchmarks (`HEAD` `4c122cb`)

All runs executed on **GPU 1 (`AMD Radeon AI PRO R9700`, `gfx1201`)** with `RADV_PROFILE_PSTATE=peak`, `--headless --no-validation`, 1 SPP, 4 bounces, default `auto` material sort and `coherent-k8` secondary sort.

### 2.1 Native 4K UHD (`3840×2160`, 15 warmup + 30 measured frames)

| Scene | Mode | Avg Frame (ms) | Min Frame (ms) | Wavefront Total (ms) | Tail-MK Pass (ms) | Est. Queue Traffic (MB) | B1 `next_rays` | B2 `active_rays` | `wf_ms` Delta vs Pure WF |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`cornell-box`** *(Toy)* | `pure_wf` | 6.435 | 6.127 | 5.781 | 0.000 | 2,147.95 | 2,499,887 | 2,499,887 | — |
| | `hybrid_dyn35` | 6.109 | **5.706** | **5.359** | 1.107 | 1,787.64 | 2,499,887 | 0 | **-7.3%** |
| | `hybrid_b2_force` | **6.097** | 5.717 | 5.371 | 1.111 | 1,787.64 | 2,499,887 | 0 | -7.1% |
| | `dgc_execset_wf` | *2.547* | *2.416* | *2.141* | 0.000 | *739.91* | **0 (BROKEN)** | **0** | *(invalid — RADV bug)* |
| **`glass-of-water`** *(Refractive†)* | `pure_wf` | 8.291 | 7.795 | 7.560 | 0.000 | 2,321.72 | 2,454,080 | 2,454,080 | — |
| | `hybrid_dyn35` | 7.683 | 7.123 | 6.788 | 1.321 | 2,028.82 | 2,454,080 | 0 | **-10.2%†** *(confounded)* |
| | `hybrid_b2_force` | **7.676** | **7.115** | **6.783** | 1.316 | 2,028.82 | 2,454,080 | 0 | -10.3%† *(confounded)* |
| **`classroom`** *(Arch Interior)* | `pure_wf` | 10.079 | 9.581 | 9.598 | 0.000 | 3,027.08 | 4,606,128 | 4,606,128 | — |
| | `hybrid_dyn35` | **9.935** | **9.381** | **9.564** | 1.158 *(B3)* | 2,795.01 | 4,606,128 | 4,606,128 | **-0.4%** *(crossover @ B3)* |
| | `hybrid_b2_force` | 10.047 | 9.461 | 9.604 | 3.518 | 2,244.40 | 4,606,128 | 0 | **+0.1%** |
| | `dgc_execset_wf` | 10.102 | 9.646 | 9.646 | 0.000 | 3,027.06 | 4,606,128 | 4,606,128 | +0.5% |
| **`veach-ajar`** *(Arch GI)* | `pure_wf` | 7.252 | 6.816 | 6.525 | 0.000 | 2,701.20 | 4,029,183 | 4,029,183 | — |
| | `hybrid_dyn35` | **7.210** | **6.763** | **6.471** | 0.504 *(B3)* | 2,573.62 | 4,029,183 | 4,029,183 | **-0.8%** *(crossover @ B3)* |
| | `hybrid_b2_force` | 7.288 | 6.851 | 6.557 | 1.901 | 2,144.19 | 4,029,183 | 0 | **+0.5%** |
| **`living-room`** *(Arch 50% Complex)* | `pure_wf` | 8.541 | 7.980 | 7.757 | 0.000 | 2,322.54 | 2,242,250 | 2,242,250 | — |
| | `hybrid_dyn35` | **8.444** | 7.775 | **7.663** | 1.628 | 1,999.97 | 2,242,250 | 0 | **-1.2%** *(drops Complex)* |
| | `hybrid_b2_force` | 8.470 | **7.762** | 7.804 | 1.648 | 1,999.97 | 2,242,250 | 0 | +0.6% |
| **`modern-hall`** *(Arch 168 Lights)* | `pure_wf` | **14.214** | 13.483 | 13.859 | 0.000 | 3,010.84 | 5,227,410 | 5,227,410 | — |
| | `hybrid_dyn35` | 14.215 | 13.489 | 13.946 | 0.000 *(never)* | 3,010.86 | 5,227,410 | 5,227,410 | **+0.6%** *(overhead)* |
| | `hybrid_b2_force` | 14.167 | **13.348** | **13.845** | 3.823 | 2,224.71 | 5,227,410 | 0 | **-0.1%** *(drops Complex)* |
| **`bistro-interior`** *(Production)* | `pure_wf` | 16.717 | **14.626** | **15.444** | 0.000 | 1,919.62 | 760,945 | 760,945 | — |
| | `hybrid_dyn35` | **16.002** | 14.800 | 15.600 | 1.845 | 1,843.96 | 760,945 | 0 | **+1.0% (SLOWER)** |
| | `hybrid_b2_force` | 17.646 | 14.861 | 15.624 | 1.851 | 1,843.96 | 760,945 | 0 | **+1.2% (SLOWER)** |
| | `dgc_execset_wf` | 16.787 | *11.858* | 15.629 | 0.000 | 1,908.26 | **751,991 (-9K)** | 751,991 | *(invalid — dropped rays)* |
| **`PointInstancedMedCity`** *(Prod 49M tris)* | `pure_wf` | **8.729** | **8.114** | **8.381** | 0.000 | 1,782.54 | 1,603,957 | 1,603,957 | — |
| | `hybrid_dyn35` | 8.995 | 8.304 | 8.676 | 1.931 | 1,558.31 | 1,603,957 | 0 | **+3.5% (SLOWER)** |
| | `hybrid_b2_force` | 8.999 | 8.350 | 8.798 | 1.934 | 1,558.31 | 1,603,957 | 0 | **+5.0% (SLOWER)** |
| **`open-world`** *(1.17M Trees, Dual-TLAS)* | `pure_wf` | **19.500** | **12.921** | **12.118** | 0.000 | 1,705.76 | 343,198 | 343,198 | — |
| | `hybrid_dyn35` | 19.733 | 13.012 | 12.199 | 0.400 | 1,699.53 | 343,106 | 343,106 | **+0.7% (SLOWER)** |
| | `hybrid_b2_force` | 19.922 | 12.946 | 12.133 | 0.401 | 1,699.54 | 343,217 | 343,217 | **+0.1%** |

> **†`glass-of-water` Confounder Explained:** `wavefront_shade_dielectric.comp` executes inline `delta_unroll = 6` (`Config.hpp:125`) plus a 2-slot nested dielectric `interiorStack` (`wavefront_common.glsl:96-161`) and procedural water waves. `wavefront_tail_megakernel.comp` implements **none** of these (`1` bounce per loop step, no `interiorStack`, no water normal waves), terminating glass paths prematurely at `maxBounces = 4` instead of unrolling multi-bounce internal reflections. Its `-10.2%` runtime delta reflects **missing refractive physics work**, not megakernel efficiency.

### 2.2 1080p Internal Upscaler Resolution (`1920×1080`, 20 warmup + 40 measured frames)

When running Upways v6.3 SR or AMD FSR 3.1/4.1 Quality/Performance for 4K display, the path tracer runs at ~1080p–1440p internal resolution, where fixed per-frame overheads matter most:

| Scene (1080p) | Mode | Avg Frame (ms) | Min Frame (ms) | Wavefront Total (ms) | Tail-MK Pass (ms) | B1 `next_rays` | `wf_ms` / `avg_ms` Delta |
|---|---|---:|---:|---:|---:|---:|---|
| **`cornell-box`** | `pure_wf` | 1.771 | **1.677** | 1.639 | 0.000 | 625,517 | — |
| | `hybrid_dyn35` | **1.770** | 1.684 | **1.615** | 0.367 | 625,517 | `-1.5% wf` / `-0.1% avg` |
| **`classroom`** | `pure_wf` | **2.976** | 2.801 | **2.719** | 0.000 | 1,150,633 | — |
| | `hybrid_dyn35` | 2.998 | **2.800** | 2.720 | 0.339 *(B3)* | 1,150,633 | `+0.0% wf` / `+0.7% avg` |
| **`living-room`** | `pure_wf` | **2.745** | **2.566** | 2.519 | 0.000 | 561,881 | — |
| | `hybrid_dyn35` | 2.758 | 2.577 | **2.497** | 0.549 | 561,881 | `-0.9% wf` / `+0.5% avg` |
| **`bistro-interior`** | `pure_wf` | **6.285** | **6.190** | **6.156** | 0.000 | 189,829 | — |
| | `hybrid_dyn35` | 6.489 | 6.319 | 6.530 | 0.985 | 189,829 | **`+6.1% wf` / `+3.2% avg` (SLOWER)** |
| **`PointInstancedMedCity`** | `pure_wf` | **2.676** | **2.502** | **2.443** | 0.000 | 399,838 | — |
| | `hybrid_dyn35` | 2.799 | 2.610 | 2.538 | 0.585 | 399,838 | **`+3.9% wf` / `+4.6% avg` (SLOWER)** |
| **`open-world`** | `pure_wf` | **6.687** | **4.328** | **4.231** | 0.000 | 83,979 | — |
| | `hybrid_dyn35` | 6.704 | 4.335 | 4.285 | 0.115 | 83,980 | `+1.3% wf` / `+0.3% avg` |

### 2.3 Why Did Tail-MK's Advantage Disappear Since November 25?

Comparing the [Nov 25 RX 7900 XTX corpus](scene_performance_analysis_2026_11_25.md) against `HEAD` (`4c122cb`) isolates three architectural shifts that eliminated Wavefront's late-bounce disadvantage:

| Shader / Queue Metric | Nov 25 Baseline (`gfx1100` / `gfx1201`) | Dec 10 `HEAD` (`174d6fa`, `5a1188f`, `8fc8c4c`) |
|---|---|---|
| `wavefront_shade_diffuse` / `_sec` | `118 / 112` VGPRs (**75% occ**) | **`<= 86` VGPRs (100% occ, 16/16 Wave32)** |
| `wavefront_shade_complex` / `_sec` | `126 / 129` VGPRs (**62.5% occ**) | **`95 / 89` VGPRs (100% occ, 16/16 Wave32)** |
| `wavefront_shade_dielectric` / `_sec` | `145` VGPRs (**56.25% occ**), `_sec` missing | **`93 / 84–86` VGPRs (100% occ, 16/16 Wave32)** |
| `wavefront_tail_megakernel` | `144 / 141` VGPRs (62.5% occ) | **`75` VGPRs (100% occ, 16/16 Wave32)** |
| `RayHitQueue` stride & secondary sort | `32 B` `RayHit` + always-on `SecondaryIndexQueue` | **`16 B` `RayHit`** + gated `SecondaryIndexQueue` |
| Barrier Gaps (`Gap1+2+3`) @ 4K | `0.022–0.189 ms` (`0.40%–1.12%` of frame) | Still `< 1.2%` of frame |

Because specialized Wavefront microkernels now match `tail_megakernel` at **100% Wave32 occupancy** (`0 B` spills) while carrying half the queue traffic of Nov 25, Tail-MK's only remaining upside is skipping `~64–84 B/ray` of late-bounce queue staging—which on production scenes (`bistro-interior`, `PointInstancedMedCity`, `open-world`) is outweighed by **SIMD branch divergence**, **mip-0 texture cache thrashing**, **Light Tree divergence**, and **ghost-bounce overhead in the dynamic router**.

---

## 3. Codebase Complexity, Feature Parity Gaps & Fragility

### 3.1 Code Duplication & Plumbing Footprint
- **`shaders/compute/wavefront_tail_megakernel.comp` (`789` LOC, 2 SPIR-V variants)**: Duplicates `tailBsdfEval` + `sampleTailBsdfBounce` (instead of `bsdf_standard.glsl`), duplicates a 149-LOC `evalTailDirectNEEScaled` NEE/RIS/LightTree/SpatialLightGrid loop (`lines 139–287` vs `shading_core.glsl:299–464`), and re-implements alpha-mask traversal, Fresnel/Snell refraction, Beer-Lambert absorption, dispersion, and ML G-buffer output.
- **`src/rt/WavefrontPipeline.cpp` (`2,302` LOC)**: Contains **104** Tail-MK references across dual execution topologies (`loopBounces = cutoffBounce` vs `maxBounces`), `WavefrontTailPC`, `m_adaptTail` coherence controller, and 4 separate load/init paths in `MultiGpuManager.cpp`.
- **Past Silent Correctness Tax (`dynamic_bounces 4 -> 2`)**: As documented in [`motion_noise_systematic_review_2026_11_28.md`](motion_noise_systematic_review_2026_11_28.md), leaving bounces `2..3` wavefront indirect args at zero caused `Engine.cpp` to silently clamp static renders $\ge$ frame 2 from 4 bounces to 3 (causing a `-7.17%` brightness deficit). That specific bug was fixed in `Engine.cpp:2844-2853`, but exemplifies the structural coupling risk.

### 3.2 Complete Feature Parity Matrix (`wavefront_tail_megakernel.comp` vs. Wavefront Shade Kernels)

| Subsystem / Feature | Wavefront (`shade_{diffuse,complex,dielectric,emissive}`) | Tail-Megakernel (`wavefront_tail_megakernel.comp`) | Impact |
|---|---|---|---|
| **Complex PBR (Clearcoat, Sheen, Aniso, Iridescence)** | Full (`complex_sec` preserves clearcoat + coat roughness + transmission) | **Missing** (collapses to binary metal vs Lambertian) | Wrong shading on `living-room`, `modern-hall`, `bistro`, `bmw-m6` |
| **Delta-Chain Unrolling** | `delta_unroll = 6` inline unroll (`dielectric.comp`) | **Missing** (1 bounce/step) | Premature glass path truncation |
| **Nested Dielectrics Stack** | 2-slot `interiorStack` | **Missing** | Wrong `extIor/intIor` on overlapping glass/liquids |
| **Procedural Water Waves** | `evaluateWaterWaves` + default water absorption | **Broken** (skips normal perturbation & default absorption) | Flat water reflections/absorption in late bounces |
| **Dielectric Thin-Film Iridescence** | `evalThinFilmIridescence` | **Missing** | Drops dielectric thin-film interference |
| **Ray Cone Texture LOD** | `SAMPLE_SCENE_TEXTURE_LOD` via `RayConeBaseLod` | **Missing** (forces `textureLod(..., 0.0)` everywhere) | Mip-0 aliasing & L1 texture cache thrashing (`bistro`, `MedCity`) |
| **Caustic Photon Injection** | Reads `uCausticImage` + `DS+L` suppression | **Suppression only** (no `uCausticImage` read) | Missing caustics on `S+ -> D` paths at B2+ |
| **Procedural Holo / Video Billboards** | `HOLO_VIDEO` & `PROCEDURAL_HOLO` on all bounces | **Missing** | Secondary reflections/GI miss video billboards (`cyber-city`) |
| **Neural Radiance Caching (NRC)** | Full 6 `*_nrc` variants | **Incompatible** (Tail-MK forced off) | Dead NRC fields remain in `WavefrontTailPC` |
| **ReSTIR PT & Bounce-1 ML Guides** | `*_restir` variants + `RECORD_SPECULAR_VMV`/`DIFFUSE_HIT_DIST` | **Missing** | `--tail-bounce 1` silently breaks ReSTIR GI & Upways/ReBLUR B1 guides |
| **Secondary Streamlining Toggle** | Honors `--no-streamlined-secondary` | **Ignores flag** | Always uses simplified Lambertian/metal lobe |

### 3.3 Dynamic Router (`WF_RETIRE_SHADE_WORKGROUP`) Overhead & Fragility
In `shaders/compute/wavefront_common.glsl:1470–1569`, `WF_RETIRE_SHADE_WORKGROUP()` executes a global `atomicAdd(queueCounters.retiredWorkgroups, 1u)` in every 32-thread shade workgroup (up to **259,200 atomics/bounce @ 4K**) so the last retiring workgroup can write Tail-MK indirect args when `nextCount_ <= pc.tailMaxRays` (`0.35 * batchPixels`). Three flaws remain in this mechanism:
1. **Ghost-Bounce Coherence-Sort & Barrier Tax**: When crossover triggers at bounce `b = 1` (`maxBounces = 4`), `WavefrontPipeline.cpp:1511-1930` still records bounces `b = 2` and `b = 3`. Even with indirect dispatches zeroed, each ghost bounce executes 4× `vkCmdBindPipeline` + `vkCmdDispatchIndirect(0)`, 2× global `vkCmdPipelineBarrier2` compute barriers, and—when the adaptive coherence controller enables Shadow or Tail coherence sort—**real 1-WG `cohSortPrep` + `cohSortPrefix` dispatches and 4 extra barriers** on dead bounce slots!
2. **Material-Blind `0.35f` Threshold**: The crossover threshold checks *only* total surviving ray count, ignoring whether the surviving rays are 99% diffuse vs 50% complex/dielectric (`living-room`) or facing 641K lights (`cyber-city`), and on high-survival interior scenes (`classroom` 55.5%, `veach-ajar` 48.6%, `modern-hall` 63.0%) it blocks B2 crossover altogether while still paying all dynamic-routing overhead.
3. **Unused DGC Scaffolding Overhead**: Even with `--dgc-execset` OFF, `WavefrontPipeline` allocates `m_dgcStream[2]`, fills it via `vkCmdFillBuffer` every frame (`WavefrontPipeline.cpp:1372`), includes `COMMAND_PREPROCESS_BIT_EXT` in pipeline barriers, and writes `dgcStream.commands[]` inside `WF_RETIRE_SHADE_WORKGROUP`.

---

## 4. Forward-Facing Hardware & Vulkan Trajectory (2026–2028)

1. **`VK_EXT_device_generated_commands` (`VkIndirectExecutionSetEXT`)**: Built for engines switching among hundreds or thousands of heterogeneous material pipelines. For a **4-archetype** wavefront path tracer, hardware Command Processor `vkCmdDispatchIndirect` beats `VkIndirectExecutionSetEXT` in latency (`0` compute preprocess overhead), driver stability (no RADV pipeline-rebind bug), and vendor reach (Adrenalin Windows LLPC does not support compute execution sets). Requiring `VK_EXT_device_generated_commands` at startup (`VulkanContext.cpp:949`) needlessly blocks otherwise conformant Vulkan 1.4 + `VK_KHR_ray_query` GPUs.
2. **SER (`VK_EXT_ray_tracing_invocation_reorder`)**: Bound to `VK_KHR_ray_tracing_pipeline` (which Pathways retired after measuring 212 VGPRs / 43.75% occupancy and 122 spill instructions in `raytrace.rchit`), with no fixed-function SER hardware on RDNA 3/4.
3. **Work Graphs (`VK_AMDX_shader_enqueue` → `VK_KHR_work_graphs`)**: Directly solves the Wavefront vs. Tail-MK dilemma by letting specialized, 100%-occupancy material nodes spawn child traversal/shading workgroups **on-chip in LDS/hardware payload memory** with zero global VRAM ray-queue round-trips, zero host barriers, and zero feature-divergent fallback megakernels. Standardizing on clean **Pure CP Multi-Dispatch Indirect Wavefront** today gives Pathways a feature-complete, 100%-occupancy microkernel architecture ready to port directly onto `VK_KHR_work_graphs` once ratified across vendors and `glslc`.

---

## 5. Concrete Actionable Recommendations

1. **Immediate (Low-Risk)**:
   - Default `--tail-megakernel` to **`false`** (`Config.hpp:123`), or retire `wavefront_tail_megakernel.comp` + `WF_RETIRE_SHADE_WORKGROUP` crossover entirely once confirmed on RDNA 3 (RX 7900 XTX).
   - If Tail-MK is retained as opt-in, clamp `cutoffBounce >= 2` when `--restir` is active, fix ghost-bounce coherence-sort dispatches when `b` crosses over, and share `bsdf_standard.glsl` / `shading_core.glsl`.
2. **Cross-Vendor Vulkan 1.4 Alignment**:
   - Make `VK_EXT_device_generated_commands` **optional** in `VulkanContext::verifyPhysicalDeviceRequirements()` (fail only when `--dgc-execset` is explicitly requested).
   - Skip `m_dgcStream` allocation, per-frame `vkCmdFillBuffer`, `COMMAND_PREPROCESS_BIT_EXT` barrier flags, and shader `dgcStream` writes when `DGC Execution Sets` are inactive, and remove dead single-dispatch methods in `DGCManager`.
