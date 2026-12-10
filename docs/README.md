# Pathways Documentation Hub

Welcome to the official technical documentation directory for the **Pathways** real-time Vulkan 1.4 path tracing engine.

---

## Documentation Index

```
docs/
├── README.md                                  # Documentation Hub & Navigation Portal (this file)
├── ARCHITECTURE.md                            # Core Engine Architecture & Technical Specification
├── UPWAYS_INTEGRATION.md                      # Upways v6.3 GenSS-RT Integration & Band-Parallel Spec
├── NRC.md                                     # Neural Radiance Caching (8-Level Hash Grid + WMMA MLP)
├── MGPU.md                                    # Multi-GPU Scaling Architecture & Transfer Topologies
├── RESTIR_PT_DESIGN.md                        # ReSTIR PT Path-Space Reservoir Resampling Spec
├── PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md    # Open-World Dual-TLAS Proxy & Partitioned Cell BVH Spec
├── BUILD_LINUX.md                             # Linux Build, Toolchain & Execution Guide
├── BUILD_WINDOWS.md                           # Windows 11 Build, MSYS2 & Packaging Guide
├── PROFILING.md                               # Performance Profiling & Hardware Telemetry Guide
├── VULKAN_API_AUDIT.md                        # Complete Vulkan 1.4 API Call Audit & Platform Coverage
├── nrc_architectural_evaluation.md            # Historical NRC Forensic Audit (Sept 27 2026, superseded by NRC.md)
├── design/
│   └── adaptive_svgf_denoiser_proposal.md     # Historical E-SVGF Proposal (Oct 2026, superseded by ReBLUR v2)
├── reports/                                   # Empirical Benchmarking & Deep Technical Audits
│   ├── wavefront_tail_vs_dgc_review_2026_12_10.md # Hybrid Tail-MK vs Pure Indirect Wavefront vs DGC ExecSet Review (Dec 10 2026)
│   ├── motion_noise_systematic_review_2026_11_28.md # Motion-Noise Systematic Review & Autopsy (Nov 28 2026)
│   ├── scene_performance_analysis_2026_11_25.md     # 20-Scene 4K/1080p GPU Performance & ISA Analysis (Nov 25 2026)
│   ├── codebase_review_2026_10_14.md          # Full Project Review (Oct 14 2026)
│   ├── restir_pt_review_2026_10_11.md         # ReSTIR PT Implementation & Math Review (Oct 11 2026)
│   ├── restir_review_2026_10_10.md            # ReSTIR DI/GI Deep Review & Unbiasedness Audit (Oct 10 2026)
│   ├── codebase_review_2026_10_07.md          # Full Project Review (Oct 7 2026, superseded)
│   ├── codebase_review_2026_10_05.md          # Full Project Review (Oct 5 2026, superseded)
│   ├── codebase_sota_review.md                # SOTA Architectural & Performance Review (Sept 27 2026, superseded)
│   ├── wavefront_batching_head_to_head.md     # 2D Macro-Tile Partitioning & Queue Scaling Report
│   ├── strix_halo_gfx1151_profiling_report.md # AMD Strix Halo / RDNA 3.5 Hardware Profiling
│   ├── uma_optimization_isolation_study.md    # UMA Memory Bandwidth & Payload Isolation Study
│   ├── material_shader_review.md              # Comprehensive Material Shader & BSDF Mathematical Review
│   └── camera_aspect_fov_fix.md               # Hor+ Camera Aspect Ratio & Projection Matrix Derivation
├── images/                                    # Real-time 4K reference renders & architectural diagrams
└── [idea_* / scratch_*]                       # Internal research scratchpads & feature proposals (gitignored)
```

---

## 1. Architecture & Engineering Specifications

- **[ARCHITECTURE.md](ARCHITECTURE.md)**:
  Comprehensive technical specification detailing Pathways' Wave32 wavefront path tracing architecture (`vkCmdDispatchIndirect` + opt-in `VK_EXT_device_generated_commands`), 64-byte cache-line-packed geometry (`TriangleShadeGPU`) and material (`ShadeMaterialGPU`) buffers, 12-bit adaptive coherence sort, zero-copy & P2P multi-GPU scaling, Open-World virtualized streaming, `128 B/px` ReSTIR PT, ReBLUR v2 3-dispatch denoising, Upways v6.3 GenSS-RT, and OpenUSD stage ingestion.
- **[UPWAYS_INTEGRATION.md](UPWAYS_INTEGRATION.md)**:
  Specification for **Upways v6.3 (`GenSS-RT-v6.3`)** (`738,340` params, `862,992` B FP8/INT8 weights, 8 compute shaders / 18 pipelines, Sana linear-attention flow, 5-tap bicubic HR warp, `41 B/px` ML G-buffer, and mGPU Band-Parallel execution).
- **[NRC.md](NRC.md)**:
  Specification for Pathways' experimental online **Neural Radiance Cache** (`NativeWave32`: 8-level multi-resolution spatial hash grid + shadowed Bellman self-training 3-layer Wave32 WMMA MLP, plus `FfxRadianceCache` stub slot).
- **[MGPU.md](MGPU.md)**:
  Multi-GPU scaling architecture across unlinked PCIe GPUs (Zero-Copy Host default on Linux, Push-DMA P2P via Linux DMA-BUF, decoupled async merge, Band-Parallel Upways v6.3 / ReBLUR v2, and roadmap status).
- **[RESTIR_PT_DESIGN.md](RESTIR_PT_DESIGN.md)**:
  Unified `128 B/px` ReSTIR PT design, inline DI + standalone DI/GI reuse passes, reconnection Jacobians, and long-term Approach A/B architecture.
- **[PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md](PARTITIONED_DUAL_BVH_AND_PROXY_SPLIT.md)**:
  Open-world Dual-TLAS Detail vs. Proxy split (`binding 56`), `LOD 0` sub-cell forest BLASes, `LOD 1` baked child HLODs, Track 5 cooked binary streaming, `GpuBlasSlabPool`, and Track 6 indirect TLAS compaction.

---

## 2. Platform Build, Toolchain & Profiling Guides

- **[PROFILING.md](PROFILING.md)**:
  Authoritative hardware telemetry and performance profiling guide for AMD RDNA architectures (Dual Radeon AI PRO R9700 / `gfx1201`). Details the four-tier profiling strategy, bottleneck identification using `/opt/rocm/core-10.1/bin/amd-smi` (engine activity, memory controller saturation, ReBAR/GTT spilling, DPM clocks, power/thermals, PCIe bus health), driver diagnostics (`RADV_PERFTEST`, `RADV_DEBUG`), Radeon Developer Tool Suite integration (RGP, RRA, RGA), and the diagnostic decision matrix.
- **[BUILD_LINUX.md](BUILD_LINUX.md)**:
  Detailed build and runtime instructions for Linux workstations (Fedora, Ubuntu/Debian, Arch Linux). Covers C++23 compilers (GCC 14+, Clang 20+), Ninja, CMake Presets (`linux-release`, `linux-debug`, `linux-test`), Mesa RADV / AMD ROCm 10 driver configuration, multi-GPU streaming, and automated test execution.
- **[BUILD_WINDOWS.md](BUILD_WINDOWS.md)**:
  Complete Windows 11 setup guide using MSYS2 UCRT64 (Clang 20 + LLD or GCC 15), Vulkan SDK 1.4+, PowerShell orchestrator (`build.ps1`), batch launchers, and CPack installer generation.

---

## 3. API Compliance & Platform Analysis

- **[VULKAN_API_AUDIT.md](VULKAN_API_AUDIT.md)**:
  Rigorous audit of every Vulkan API call invoked across the Pathways engine and third-party libraries. Includes multi-platform coverage analysis across 2,300+ devices from the Vulkan Hardware Database, comparing Desktop PC, Android/Mobile, and Global hardware adoption. Can be updated live via `python3 scripts/audit_vulkan_api.py`.

---

## 4. Empirical Benchmarking & Technical Reports

The [`reports/`](reports/) directory contains formal research reports, architectural audits, and hardware profiling studies:

- **[reports/wavefront_tail_vs_dgc_review_2026_12_10.md](reports/wavefront_tail_vs_dgc_review_2026_12_10.md)**:
  Architectural & live RDNA 4 empirical review (December 10, 2026) comparing Pure Indirect Wavefront, the retired Hybrid Tail-Megakernel, and `VkIndirectExecutionSetEXT` DGC across 9 scenes at 4K and 1080p, plus feature-parity and maintenance-tax analysis.
- **[reports/motion_noise_systematic_review_2026_11_28.md](reports/motion_noise_systematic_review_2026_11_28.md)**:
  Forensic audit of continuous camera motion noise, denoising gaps, and signal conditioning (November 28, 2026).
- **[reports/scene_performance_analysis_2026_11_25.md](reports/scene_performance_analysis_2026_11_25.md)**:
  20-scene 4K/1080p empirical GPU ablation corpus and offline RDNA 3/4 ISA disassembly audit (November 25, 2026).
- **[reports/codebase_review_2026_10_14.md](reports/codebase_review_2026_10_14.md)**:
  Full project review (October 14, 2026; historical snapshot covering ReSTIR PT, dispersion, mGPU parity, and NRC).
- **[reports/restir_pt_review_2026_10_11.md](reports/restir_pt_review_2026_10_11.md)**:
  ReSTIR PT mathematical & implementation review (October 11, 2026).
- **[reports/restir_review_2026_10_10.md](reports/restir_review_2026_10_10.md)**:
  Deep mathematical and implementation review of the ReSTIR DI and GI reservoir pipelines (October 10, 2026), documenting unbiasedness invariants, pairwise MIS, and reconnection Jacobians.
- **[reports/codebase_review_2026_10_07.md](reports/codebase_review_2026_10_07.md)**:
  Full project review (October 7, 2026, superseded by Oct 14 review). Verifies the Oct 5 remediations survived the Oct 6 merge, documents the DGC execution-set default inversion (fixed), a FidelityFX-SDK Vulkan feasibility study for FSR 3.1 (integration descoped by the owner — the `fsr3` pass remains a custom filter, finding A3), the performance-matrix gate failure on non-RDNA4 hosts, and the prioritized roadmap.
- **[reports/codebase_review_2026_10_05.md](reports/codebase_review_2026_10_05.md)**:
  Full project review (October 5, 2026). Re-verifies every finding from the September 27 SOTA review against current code, documents documentation/code drift, and provides the current prioritized action plan (quick wins through long-term SOTA roadmap).
- **[reports/codebase_sota_review.md](reports/codebase_sota_review.md)**:
  State-of-the-art architectural, performance, and implementation review (September 27, 2026). Superseded by the October 5 review for status tracking; retained for the original hardware-matrix analysis and remediation specs.
- **[reports/wavefront_batching_head_to_head.md](reports/wavefront_batching_head_to_head.md)**:
  Empirical benchmark and bare-metal SPM hardware counter analysis (L0/L1/L2 hit rates, memory stalls, VRAM bandwidth) comparing Monolithic, 1D Horizontal Strips, and 2D Macro-Tile Partitioning on AMD Strix Halo (Radeon 8060S). Documents the 74.3% VRAM queue reduction (699 MB vs 2,721 MB at 4K) and adaptive secondary ray CU occupancy capping.
- **[reports/strix_halo_gfx1151_profiling_report.md](reports/strix_halo_gfx1151_profiling_report.md)**:
  Deep-dive hardware profiling report on the AMD RDNA 3.5 / gfx1151 architecture (RYZEN AI MAX+ 395 w/ Radeon 8060S). Evaluates Wave32 execution, hardware ray queries, and unified memory bandwidth constraints.
- **[reports/uma_optimization_isolation_study.md](reports/uma_optimization_isolation_study.md)**:
  Isolation study of UMA memory bandwidth optimizations, analyzing 48-byte ray payload compaction, 64-byte shading materials, and direct coherent ray queuing.
- **[reports/material_shader_review.md](reports/material_shader_review.md)**:
  Comprehensive mathematical and microarchitectural audit of Pathways BSDF formulations (microfacet normal distributions, Smith correlated masking-shadowing, dielectric transmission, Airy thin-film iridescence, and RDNA 4 VGPR occupancy optimization).
- **[reports/camera_aspect_fov_fix.md](reports/camera_aspect_fov_fix.md)**:
  Mathematical derivation and verification of Hor+ camera aspect ratio synchronization, portrait adaptive FOV, and reference projection matrices.

---

## 5. Visual Reference Showcase

The [`images/`](images/) directory contains uncompressed native 4K reference renders demonstrating hardware throughput, physical light transport, and scene fidelity:
- **[images/cornell_box.png](images/cornell_box.png)**: Classic Cornell Box diffuse inter-reflection and dielectric glass transmission.
- **[images/breakfast_table.png](images/breakfast_table.png)**: 270K-triangle architectural interior with Venetian blind shadow penumbras.
- **[images/dragon.png](images/dragon.png)**: High-curvature Stanford Dragon with volumetric Beer-Lambert absorption and chromatic dispersion.
- **[images/point_instance_city.png](images/point_instance_city.png)**: Large-scale OpenUSD 40,000-instance urban environment (~49M triangles).

---

## 6. Developer Notes, Ideas & Scratchpads Taxonomy

To maintain a clean repository history, internal development notes and forward-looking research proposals are organized under prefixed naming conventions:
- **`docs/idea_*`**: Exploratory research proposals, theoretical math derivations, and prospective feature designs (e.g. `idea_dgc_material_sorting.md`, `idea_upscaling_architecture.md`, `idea_nrc.md`, `idea_restir.md`).
- **`docs/scratch_*`**: Transient developer scratchpads, internal milestone checklists, and historical telemetry logs (e.g. `scratch_profiling.md`, `scratch_todo.md`, `scratch_project_review_2026.md`).

These files are retained locally for developer reference and debugging but are excluded from git tracking via `.gitignore`.
