# Pathways

Pathways (v1.24.0) is a real-time path tracing engine built on **Vulkan 1.4**. The architecture features **Wavefront Path Tracing** with GPU-autonomous indirect dispatch (`vkCmdDispatchIndirect` plus opt-in `VK_EXT_device_generated_commands`), **Open-World Virtualized Geometry & Cooked Binary Streaming**, **Multi-GPU scaling**, **Upways v6.3 GenSS-RT & ReBLUR v2 denoising**, and **OpenUSD Stage Ingestion**.

> **Design Philosophy**: Focusing on decoupled Wave32 wavefront microkernels, compacted & binned work queues, GPU-autonomous scheduling, and standard Vulkan 1.4 core, KHR, and EXT specifications without vendor-proprietary extensions.

- **API Baseline**: Vulkan 1.4 (1.4.341+)
- **Primary Hardware Targets**: AMD RDNA4 (`gfx1201`) and RDNA3 architectures (and compatible Vulkan 1.4 hardware; currently requires `VK_EXT_device_generated_commands` at startup)
- **Platforms**: Linux (Fedora 40+, Ubuntu 24.04+, Arch) & Windows 11 (MSVC x64 / Clang 20)

---

## Real-Time Scene Showcase

Pathways delivers high-throughput real-time path tracing across diverse geometric complexities, BSDF archetypes, and instancing loads. The following scene examples demonstrate real-world rendering quality and hardware throughput on **AMD RDNA 4 (`gfx1201`)** architecture at native **4K UHD (3840×2160)**, 1 SPP, 4 Bounces with FP16 HDR accumulation.

> **Benchmark provenance**: All figures below are measured on the RDNA 4 (`gfx1201`) testbed under Mesa RADV ACO with `RADV_PROFILE_PSTATE=peak`, but were captured across separate sessions (Sept–Oct 2026) as the engine evolved (64-byte triangle migration, exec-set dispatch, etc.), so the same scene may differ slightly between tables (e.g. Cornell Box 4K appears as both 7.36 ms and 8.01 ms). They are directional, not a single controlled run. A one-session re-cut of every table is tracked in [`docs/reports/codebase_review_2026_10_07.md`](docs/reports/codebase_review_2026_10_07.md).

### 1. Classic Cornell Box
![Classic Cornell Box](docs/images/cornell_box.png)

*A standard physical light transport test scene, evaluating diffuse inter-reflection (color bleeding across opposing walls), soft shadow penumbras, Fresnel specular reflections, and refractive light transport through the glass sphere.*

| Scene Metric / Telemetry | Measurement & Specification |
| :--- | :--- |
| **Geometry & Instances** | 2,048 Triangles • 1 Instance |
| **Acceleration Structures** | BLAS: 89.1 KB • TLAS: 0.50 KB |
| **BSDF Material Models** | Lambertian Diffuse (walls & box), Conductor GGX (chrome sphere), Dielectric Glass (refractive sphere) |
| **RDNA 4 Single-GPU (4K Native)** | **7.36 ms (135.9 FPS)** • **4.47 GigaRays/s** |
| **RDNA 4 Dual-GPU (4K Checkerboard)** | **3.87 ms (258.1 FPS)** • **8.56 GigaRays/s** (**1.90x Scaling**) |
| **1080p Single-GPU Baseline** | **3.71 ms (269.4 FPS)** (1 SPP) • Interactive 128 SPP convergence in < 0.5s |

---

### 2. Breakfast Table
![Breakfast Table](docs/images/breakfast_table.png)

*Complex architectural interior illuminated by direct sunlight streaming through micro-slatted Venetian window blinds, challenging light transport with high-frequency shadow penumbras across porcelain, ceramics, wood, and metal tableware with multi-bounce global illumination.*

| Scene Metric / Telemetry | Measurement & Specification |
| :--- | :--- |
| **Geometry & Instances** | 269,538 Triangles (270K) • 1 Instance |
| **Acceleration Structures** | BLAS: 12.13 MB • TLAS: 0.50 KB |
| **BSDF Material Models** | glTF 2.0 PBR Metallic-Roughness, KHR_materials_clearcoat, KHR_materials_specular, directional sunlight shadow penumbras |
| **RDNA 4 Single-GPU (4K Native)** | **17.12 ms (58.4 FPS)** • **1.94 GigaRays/s** |
| **RDNA 4 Dual-GPU (4K Checkerboard)** | **8.85 ms (113.0 FPS)** • **1.93x Scaling** |
| **1080p Single-GPU Baseline** | **4.15 ms (241.0 FPS)** (1 SPP) • 128 SPP progressive accumulation preview |

---

### 3. Dragon (Dielectric Attenuation & Dispersion)
![Stanford Dragon Dielectric Attenuation](docs/images/dragon.png)

*High-curvature Stanford Dragon evaluating physically-based dielectric transmission with Snell's law refraction ($n = 1.75$), volumetric Beer-Lambert absorption ($\beta_{\text{abs}}$ with 0.155 m attenuation distance), and chromatic spectral dispersion across high-frequency surface detail against a checkered cloth backdrop.*

| Scene Metric / Telemetry | Measurement & Specification |
| :--- | :--- |
| **Geometry & Instances** | 134,995 Triangles (135K) • 1 Instance |
| **Acceleration Structures** | BLAS: 6.22 MB • TLAS: 0.50 KB |
| **BSDF Material Models** | Pure Dielectric Fresnel ($n = 1.75$), Volumetric Absorption ($\beta_{\text{abs}}$), Snell's Law Refraction, Chromatic Dispersion ($2.04$) |
| **RDNA 4 Single-GPU (4K Native)** | **5.72 ms (174.8 FPS)** • **5.04 GigaRays/s** |
| **RDNA 4 Dual-GPU (4K Checkerboard)** | **3.83 ms (261.1 FPS)** • **8.66 GigaRays/s** (**1.72x Scaling**) |
| **Wavefront Specialization** | Specialized dielectric microkernel runs at **93 VGPRs** (`84–86` secondary) with **100% Wave32 hardware occupancy** |

---

### 4. Point Instance City (OpenUSD Stage)
![Point Instanced City](docs/images/point_instance_city.png)

*Large-scale urban environment loaded via OpenUSD `UsdGeomPointInstancer`, stress-testing hardware Top-Level Acceleration Structure (TLAS) traversal across 40,001 instanced buildings and structures (~49 million expanded triangles) over undulating terrain with prototype BLAS deduplication.*

| Scene Metric / Telemetry | Measurement & Specification |
| :--- | :--- |
| **Geometry & Instances** | 27,456 Prototype Triangles • **40,001 Hardware Instances** • **~49.2M Total Triangles** (49,177,624 expanded) |
| **Acceleration Structures** | BLAS: 1.18 MB (Deduplicated Prototype) • **TLAS: 13.01 MB** |
| **BSDF Material Models** | Modular multi-colored building facades, painted architectural trim, clay tile roofing, terrain ground plane |
| **RDNA 4 Single-GPU (4K Native)** | **9.19 ms (108.8 FPS)** • **3.61 GigaRays/s** |
| **RDNA 4 Dual-GPU (4K Checkerboard)** | **4.82 ms (207.5 FPS)** • **1.91x Scaling** |
| **Hardware TLAS Build** | **1.97 ms** real-time dynamic TLAS generation for 40,001 instances |

---

### 5. Veach Ajar (Lighting Variance & Narrow Portal)

*Canonical physical light transport research scene. Evaluates extreme variance caused by indirect illumination and caustics spilling through a narrow door portal from a brightly lit room into a dark hallway across 382K triangles and 13 materials.*

| Scene Metric / Telemetry | Measurement & Specification |
| :--- | :--- |
| **Geometry & Instances** | 382,690 Triangles (383K) • 1 Instance • 2 Emissive Mesh Lights |
| **Acceleration Structures** | BLAS: 46.30 MB (compacted from 59.3 MB, -21.9%) • TLAS: 0.44 KB |
| **BSDF Material Models** | glTF 2.0 PBR Metallic-Roughness, dielectric transmission, dielectric caustic bounds, narrow portal aperture |
| **RDNA 4 Single-GPU (4K Native)** | **26.35 ms (38.0 FPS)** • **1.26 GigaRays/s** (Pure MC Baseline) |

---

## Key Capabilities & Architecture

> For complete mathematical formulations, pipeline stages, buffer layouts, and microkernel specifications, see [ARCHITECTURE.md](docs/ARCHITECTURE.md).

### 1. Wavefront Path Tracing & GPU-Autonomous Dispatch
- **Wavefront Architecture**: Decomposes ray tracing into decoupled compute stages (Ray Classification, Ray Intersection, Material Shading, Shadow Queries, Accumulation Resolve), reducing execution divergence across heterogeneous materials.
- **Material Sorting & 100%-Occupancy Microkernels**: Dynamically partitions rays across 4 material archetypes (`standard`/diffuse+conductor, `complex`, `dielectric`, `emissive`) and dispatches specialized Wave32 microkernels (`<= 95` VGPRs, `100%` occupancy, `0 B` scratch spills) entirely on-GPU. Two GPU-autonomous dispatch paths ship: a **multi-dispatch indirect** path (`vkCmdDispatchIndirect` consuming GPU-classified argument streams with hardware 0-workgroup skipping), which is the default production path, and **DGC Execution Sets** (`VkIndirectExecutionSetEXT` via `vkCmdExecuteGeneratedCommandsEXT`), available opt-in via `--dgc-execset` (or `PATHWAYS_DGC_EXECSET=1`).
- **64-Byte Cache-Line-Packed Shading Geometry (`TriangleShadeGPU`)**: Shading triangle attributes are organized into exactly 64-byte records (oct-encoded normal/tangent, packed UVs, `tanSigns` with half-float ray-cone LOD `C_Delta`, `materialId`, emissive light mapping ID, and signed curvature `kappaObj`), packing **2 triangles per 128-byte vector cache line** ($L0/L1$). Vertex positions are segregated into a dedicated 16-byte aligned position buffer used for hardware BLAS builds (`VK_KHR_ray_tracing_position_fetch`).
- **64-Byte Compact Shading Material Buffer (`ShadeMaterialGPU`) & Scalar Archetype Buffer**: High-frequency shading microkernels sample a 64-byte compact material buffer (binding 35, packing 2 materials per 128-byte cache line) reducing memory bandwidth by 69.2% vs. full 208-byte `MaterialGPU`. Classification and shadow passes query a 4-byte scalar `materialArchetypes` buffer (binding 34) without touching full material records.
- **Secondary Bounce Tangent & Normal Bypass**: Ray intersection (`wavefront_intersect.comp`) and secondary diffuse shading (`#if !IS_SECONDARY_BOUNCE`) bypass tangent attribute loads, TBN frame reconstruction, and normal map sampling for secondary bounces.
- **Material & 3D Spatial-Morton Sorting + 12-Bit Coherence Sort**: `--wavefront-sort auto` selects pure `archetype` sorting (or 16-bit `archetype + 3D Morton` `dual` binning when `--restir` is active). For secondary bounces, an adaptive 4-stage 12-bit counting/histogram coherence sort (`wavefront_coherence_sort.comp`) orders Shadow ray queues by quantized 3D position + octahedral direction.
- **Secondary Coherency**: Uses Xiang et al. (2023) tangent-space direct-coherent sampling (`--sec-sort coherent-k8`, default), minimizing secondary ray cache thrashing across all bounces.
- **Secondary Ray Clamping & Streamlining**: Scene-scale invariant distance clamping and radiance luminance clamping (`--indirect-clamp`, default `35.0`) eliminate specular/caustic fireflies.
- **2D Aspect-Ratio Macro-Tile Partitioning**: Partitions the viewport into a 2D tile grid ($2 \times 1, 2 \times 2, 4 \times 2, 3 \times 3$) sized to hardware VRAM budgets (`207,360` px on iGPU/APU; `1.5M / 2.0M / 8.29M` px on discrete GPUs tiered at $\le 8\text{ GiB}$ / $< 15\text{ GiB}$ / $\ge 15\text{ GiB}$), capping auto-batches at $\le 4$ (discrete) / $\le 8$ (APU) for multi-bounce CU occupancy.
- **Inline Hardware Ray Queries**: All ray traversal and occlusion tests execute directly inside compute shaders via `VK_KHR_ray_query`.

### 2. Real-Time Multi-GPU Scaling
- **Zero-Copy Host Memory Streaming (`VK_EXT_external_memory_host`, Default on Linux)**: Secondary GPU streams tiled render buffers or Band-Parallel `RGB9E5` rows into 2 MiB hugepage-aligned (`MADV_HUGEPAGE`) pinned host memory via posted CP DMA writes; primary GPU merges via a decoupled async compute queue in ~0.12 ms without non-posted PCIe BAR stalls.
- **Push-DMA P2P (`--mgpu-transfer p2p`)**: The primary GPU allocates the merge buffer in its own VRAM and exports it via DMA-BUF (`VK_EXT_external_memory_dma_buf`); the secondary GPU imports it and pushes completed tiles/bands in via posted CP DMA writes at PCIe bus line rate (<0.5 ms), so the primary merges from local VRAM at full memory bandwidth. Auto-falls back to `host` when DMA-BUF is unavailable or BAR $\le 256\text{ MB}$.
- **Fine-Grained 2D Checkerboard Tiling & Horizontal Band-Parallel**: Distributes screen space across $64\times 64$ alternating tiles (`tile` mode) or sample division (`sample` mode). When **Upways v6.3** or **ReBLUR v2** is active with `--mgpu`, switches automatically to **Horizontal Band-Parallel** with shared halo overlap (`--upways-band-halo`), dynamic EMA `topFraction` load balancing, and fused `RGB9E5` pack/stitch.

### 3. Open-World Virtualized Geometry, Lighting & Scene Formats
- **Open-World Virtualized Streaming (`--open-world`, `--usd-world`, `--cook-world`)**: Streams continuous procedural worlds or OpenUSD `/World/Sector_<x>_<z>` payloads (`UsdPayloadSectorSource`) and compressed `world.pwmanifest` + `.pwchunk` cooked archives (`CookedBinarySectorSource`). Features double-precision floating-origin rebasing, Garland–Heckbert QEM Cluster-DAGs, nested `LOD 1..8` quadtree horizon cascades, Dual-TLAS Detail (`binding 6`) vs. apothem-inscribed Proxy (`binding 56`) BVH split, `GpuBlasSlabPool` sub-allocation, Track 6 indirect TLAS compaction (`vkCmdBuildAccelerationStructuresIndirectKHR`), batched GPU deforming BLAS (`--world-deform-meshes`), and non-destructive texture mip-demotion + zero-hole LRU VRAM budget enforcement.
- **OpenUSD & glTF 2.0 Ingestion**: Full support for OpenUSD stages (`.usd`, `.usdc`, `.usda`) with `UsdGeomPointInstancer` prototype BLAS deduplication, optional static-subset Macro-BLAS clustering (`--macro-blas`), and glTF 2.0 PBR models (`KHR_materials_transmission`, `KHR_materials_clearcoat`, `KHR_materials_ior`, `KHR_materials_volume`, `KHR_materials_diffuse_transmission`, `KHR_materials_iridescence`, `KHR_materials_sheen`, alpha MASK/BLEND).
- **Animated Video Billboards**: Optional FFmpeg-decoded video textures (`VideoDecoder`) staged over async transfer-queue timeline semaphores (`VideoBillboardManager`) and mirrored across dual GPUs.
- **4-Ary Light Tree, Spatial Light Grid & Caustics**: 4-ary BFS Light Tree with $K \le 8$ Vose alias leaves (`--no-light-tree` disables), camera-centered `32×16×32` Spatial Light Grid (`SpatialLightGridPipeline`, binding 57) for $O(1)$ open-world local lighting, and forward ray-traced caustics (`--caustics`).
- **Reconstruction, Denoising & Super-Resolution**:
  - **ReBLUR v2 (`--denoiser reblur`)**: 3-dispatch compact analytical spatiotemporal denoiser (`41 B/px` ML G-buffer).
  - **Upways v6.3 GenSS-RT (`--denoiser upways` / `--upscaler upways`)**: `738,340`-param Wave32 Cooperative Matrix WMMA + Sana linear-attention flow reconstructor (`FP8 E4M3fn` / `INT8 QAT`, 5-tap bicubic HR warp).
  - **AMD FidelityFX SDK 2.4.0 (`--upscaler fsr3|fsr4`)**: Native FSR 3.1.6 on Windows & Linux Vulkan; native FSR 4.1.2 ML on Windows Vulkan (stub slot on Linux Vulkan).
  - **ReSTIR PT (`--restir`) & NRC (`--nrc`)**: Unified `128 B/px` spatiotemporal path-space reservoir resampling and experimental 8-level spatial hash grid + Bellman self-training 3-layer Wave32 WMMA Neural Radiance Cache.
- **Online Running-Mean Accumulation & HDR Display Output**: Progressive accumulation (`RGBA16F`, `RGBA32F` via `--accum-format fp32`, or `R11G11B10_UFLOAT` via `--accum-format rg11`), `VK_EXT_hdr_metadata` scRGB/HDR10 PQ output, and ACES filmic tonemapping.

### 4. Dynamic Quality Regulation & Telemetry
- **Dynamic Quality Governor**: Closed-loop frame-time budget regulation targeting user-defined FPS (e.g., 60, 90, 120 FPS via `--target-fps` or `--target-frame-time`), dynamically scaling SPP and bounce depth to guarantee smooth interactive framerates.
- **Dear ImGui HUD & Controls**: Interactive in-engine UI overlay featuring collapsible controls, live GPU frame time histograms, camera controls, and real-time pipeline toggles.
- **Telemetry & Benchmarking**: Headless automated benchmark suite (`--headless`) exporting comprehensive JSON telemetry breakdowns (MAE, RMSE, PSNR, bounce-by-bounce ray counts, acceleration structure memory footprints, and queue statistics).

---

## Interactive Controls

Load any OpenUSD stage (`.usd`, `.usdc`, `.usda`), glTF 2.0 model (`.glb`, `.gltf`), or procedural scene and explore in real time with high-fidelity physical global illumination, reflections, refractions, and contact shadows.

| Control | Action |
| :--- | :--- |
| **TAB** / **Start (Options)** / **Left Click (viewport)** | Enter/toggle between UI Control Panel and FPS Camera Navigation |
| **Mouse Move** / **Right Stick** | Look / rotate freelook camera (in FPS mode) |
| **W / A / S / D** / **Left Stick** | Fly forward / left / backward / right |
| **E / Q** or **Space / C** / **Cross (A) / RB (R1) / LB (L1) / Paddles** | Fly up (`E`/`Space`/`Cross`/`RB`/`Right Paddles`) / fly down (`Q`/`C`/`LB`/`Left Paddles`) |
| **Shift** (hold) / **Right Trigger (RT / R2)** | Sprint speed multiplier (3.0x) |
| **Alt** (hold) / **Left Trigger (LT / L2)** | Precision crawl speed multiplier (0.25x) |
| **Ctrl** (hold) / **L3 (toggle) / Square ◻ (hold)** + Look | Orbit camera around targeted surface point |
| **Mouse Wheel** / **D-Pad Up / Down** | Adjust fly camera movement speed |
| **F** / **Right Stick Click (R3)** | Focus and center camera on target object |
| **Triangle △ / Y** | Level camera pitch to horizon |
| **Circle ◯ / B** (Camera Mode) | Exit FPS camera navigation back to UI mode |
| **D-Pad Left / Right** or **N / P** | Load previous / next scene |
| **D-Pad / Left Stick** (UI Mode) | Navigate Dear ImGui menu controls and sliders |
| **Cross ✕ / A** (UI Mode) | Activate UI widget / Enter 3D scene navigation if clicked on viewport |
| **F1** / **G** / **Touchpad** / **Back (Select)** | Toggle GUI overlay visibility (Dear ImGui HUD & Control Panel) |
| **F12** / **PrintScreen** | Capture PNG screenshot |
| **F11** | Toggle Fullscreen |
| **ESC** | Return to UI mode from FPS camera navigation (or exit if in UI) |
| **Alt+F4 / ESC** | Exit Pathways |

---

## Requirements

- **Vulkan**: Version 1.4 or newer (Vulkan SDK >= 1.4.341)
- **Windowing & Input**: SDL3 (v3.1+)
- **Compression**: zlib / zlib-ng
- **Math**: GLM (header-only, bundled in `third_party/glm`)
- **AMD FidelityFX SDK** (`v2.4.0+`, Mandatory): Auto-cloned via `git` during CMake configure (`Python3` required on Linux to compile `libamd_fidelityfx_upscaler_vk.so`)
- **OpenUSD** (Optional): Pixar OpenUSD (`pxr`) library for `.usd`/`.usdc`/`.usda` stage ingestion and OpenUSD sector streaming
- **FFmpeg** (Optional): `libavformat`, `libavcodec`, `libswscale`, `libavutil` for animated video billboard textures
- **GPU**: AMD Radeon RDNA4 / RDNA3 (or any Vulkan 1.4 compliant GPU supporting ray query and DGC extensions)

### Hardware & Extension Support Note

Pathways is designed for modern desktop workstations and gaming PCs with hardware-accelerated ray tracing and autonomous GPU execution. Coverage statistics from the Vulkan Hardware Database ([vulkan.gpuinfo.org](https://vulkan.gpuinfo.org/)) illustrate adoption levels across desktop platforms (Windows and Linux PCs) compared to the mobile-skewed global database:

| Extension / Feature | Spec Date | Desktop Coverage (Win + Linux) | Mobile Coverage (Android) | Global Coverage (All Devices) | Role & Status in Pathways |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`VK_EXT_device_generated_commands`** | Dec 14, 2023 | **~49.3%** | **~0.1%** | **~16.8%** | **Opt-In DGC Execution Sets**: Used by `--dgc-execset` (default production path uses core `vkCmdDispatchIndirect`; currently required at startup). |
| **`VK_KHR_acceleration_structure`** | Nov 20, 2020 | **~52.9%** | **~26.6%** | **~34.1%** | **BVH Management**: Required for building and querying hardware Top-Level (TLAS) and Bottom-Level (BLAS) ray tracing acceleration structures. |
| **`VK_KHR_ray_query`** | Nov 20, 2020 | **~53%** | **~27%** | **~35%** | **Hardware Ray Query**: Powers all wavefront primary, secondary, shadow, and caustic ray traversal (`rayQueryEXT`). |
| **`VK_EXT_external_memory_host`** | Jan 17, 2018 | **~84.9%** | **~6.5%** | **~36.1%** | **Multi-GPU Zero-Copy**: Enables secondary GPU to stream rendered HDR tiles/bands directly into pinned host RAM at PCIe line rate, eliminating peer PCIe BAR read stalls. |
| **Vulkan 1.4 Core** | Jan 15, 2025 | **~61.6%** | **~7.9%** | **~29.2%** | **Engine Baseline**: Core driver version requirement. |

> [!NOTE]
> **Desktop vs. Global Metrics**: For a live-refreshed breakdown and call-site citations across the entire engine, see [VULKAN_API_AUDIT.md](docs/VULKAN_API_AUDIT.md) or run `python3 scripts/audit_vulkan_api.py --compare-platforms`.

---

## Building and Running

### Linux (Fedora / Ubuntu / Arch)

#### 1. Install Build Dependencies
**Fedora**:
```bash
sudo dnf install git gcc-c++ cmake ninja-build vulkan-loader-devel vulkan-headers glslc SDL3-devel zlib-ng-compat-devel
```

**Ubuntu / Debian (24.04+)**:
```bash
sudo apt-get install git g++ cmake ninja-build libvulkan-dev vulkan-tools libsdl3-dev zlib1g-dev
```

#### 2. Configure & Build
```bash
# Configure with the Linux Release CMake preset (Ninja, -O3 -march=native)
cmake --preset linux-release

# Compile (capped to your core count, e.g. -j16)
ninja -C build/linux-release -j16
```

#### 3. Run Unit Tests
```bash
ctest --preset linux-test
```

#### 4. Launch Pathways
```bash
# Launch interactive Cornell Box (default: fullscreen, 4K/native, dual-binning wavefront)
./build/linux-release/bin/pathways

# Launch OpenUSD scene with Multi-GPU load balancing enabled
./build/linux-release/bin/pathways --scene scenes/PointInstancedMedCity/PointInstancedMedCity.usd --mgpu

# Launch glTF scene with real-time forward caustics
./build/linux-release/bin/pathways --scene scenes/cornell-caustic/cornell_caustic_extended.glb --caustics

# Launch in windowed mode with target frame pacing at 1440p
./build/linux-release/bin/pathways --scene scenes/coffee-maker/coffee_maker.usda --windowed --res 1440p --target-fps 120
```

For complete Linux toolchain configuration, CMake presets, and multi-GPU setup, see [BUILD_LINUX.md](docs/BUILD_LINUX.md).

---

### Windows 11

Pathways provides full Windows 11 support using MSVC 2022/2026 or Clang 20 + LLD (MSYS2 UCRT64) with Ninja and Vulkan SDK 1.4+.

```powershell
# Launch interactive GUI (auto-builds if needed)
.\run.ps1
# Or from cmd: run.bat

# Build in Release mode
.\build.ps1

# Run unit tests
.\build.ps1 -Test

# Run full automated headless test suite
.\scripts\run_headless_tests.ps1
```

For complete Windows toolchain configuration and presets, see [BUILD_WINDOWS.md](docs/BUILD_WINDOWS.md).

---

## CLI Reference

| Flag | Argument | Description | Default |
| :--- | :--- | :--- | :--- |
| `--scene` | `<path>` | Path to glTF 2.0 (`.glb`/`.gltf`) or OpenUSD (`.usd`/`.usdc`/`.usda`) stage | Procedural Cornell Box |
| `--pipeline` | `wavefront` | Path tracing architecture (`wavefront` only; `rtp` retired) | `wavefront` |
| `--res`, `-r` | `720p` \| `1080` \| `1440` \| `4k` \| `5k` \| `8k` \| `dualup` \| `square` \| `WxH` | Viewport resolution preset or custom dimensions | Display native (3840×2160 headless) |
| `--width`, `--height` | `<int>` | Explicit viewport dimensions in pixels | Native display |
| `--fullscreen` | *(flag)* | Launch in fullscreen mode | Fullscreen (default) |
| `--windowed` | *(flag)* | Launch in windowed mode (`--no-fullscreen`) | Fullscreen |
| `--no-gui` | *(flag)* | Disable Dear ImGui HUD and control panel overlay | Overlay enabled |
| `--spp` | `<int>` | Samples per pixel accumulated per frame | `1` |
| `--max-bounces` | `<int>` | Maximum path depth / ray bounces (or `--bounces`) | `4` |
| `--no-accumulation` | *(flag)* | Disable progressive static accumulation (evaluate real-time noise; `--realtime`) | Accumulation on |
| `--indirect-clamp` | `<float>` | Secondary bounce radiance luminance clamp to eliminate fireflies (0 = disabled) | `35.0` |
| `--wavefront-sort` | `auto` \| `dual` \| `archetype` \| `none` | Material sorting mode: `auto` (`archetype`, or `dual` with `--restir`), 3D Spatial-Morton `dual`, `archetype`, or `none` | `auto` |
| `--sec-sort` | `coherent-k8` \| `direct` \| `directional` \| `none` | Secondary ray coherency mode: Xiang et al. 2023 K=8 (`coherent-k8`, default), K=4 (`direct`/`coherent`), 8-bin directional octant (`directional`), or unsorted (`none`) | `coherent-k8` |
| `--macro-tiles`, `--batches` | `<int>` | 2D macro-tile batch count for wavefront queue partitioning (0 = auto based on budget) | `0` (Auto) |
| `--dgc-execset` | *(flag)* | Force-enable DGC Execution Sets (`VkIndirectExecutionSetEXT`) for material microkernels. Multi-dispatch indirect is the default; opt-in via `--dgc-execset` | Disabled (multi-dispatch default) |

| `--caustics` | *(flag)* | Enable real-time forward ray-traced caustics via hardware `rayQueryEXT` | Disabled |
| `--no-light-tree` | *(flag)* | Disable Hierarchical 4-ary BFS Light Tree importance sampling (fallback to flat Vose alias table) | Light Tree enabled |
| `--nrc` | *(flag)* | Enable Neural Radiance Caching with Wave32 WMMA 8-level spatial hash grid + shadowed Bellman self-training 3-layer MLP (`docs/NRC.md`) | Disabled |
| `--nrc-bounce` | `<int>` | Path bounce depth at which NRC terminates tracing | `2` |
| `--nrc-train-ratio` | `<float>` | Fraction of paths continuing for NRC self-training | `0.04` |
| `--caustic-photons` | `<int>` | Photon count for the forward caustics pass | `1048576` |
| `--restir` | *(flag)* | Enable ReSTIR PT: unified `128 B/px` spatiotemporal path-space reservoir resampling | Disabled |
| `--restir-m-cap` | `<int>` | ReSTIR PT temporal reuse M-cap (spatial taps additionally capped at 8 in-shader) | `60` |
| `--debug-view` | `<name>` | Overwrite the frame with per-pixel reservoir state (bypasses accumulation & tonemap; requires `--restir`): `restir-m` / `restir-w` / `restir-light` / `restir-indirect-m` / `restir-indirect-w` / `restir-coverage` / `none` | `none` |
| `--denoiser` | `none` \| `reblur` \| `upways` \| `rayregen` | Real-time spatiotemporal denoiser: Pure MC (`none`), ReBLUR v2 3-dispatch (`reblur`), Upways v6.3 GenSS-RT (`upways`), or FFX Ray Regeneration stub slot (`rayregen`) | `none` |
| `--upscaler` | `none` \| `fsr` \| `fsr3` \| `fsr4` \| `upways` | Super-resolution mode (or `--scaler <fsr3\|fsr4\|upways> <native\|quality\|balanced\|performance\|ultraperf>`) | `none` |
| `--render-scale` | `<float>` | Internal render resolution scale factor in `[0.25, 1.0]` when upscaling is active | `1.0` (`0.67` FSR / `0.50` Upways) |
| `--upways-heuristic` | *(flag)* | Debug toggle: bypass Upways trained neural weights with analytical fallback | Disabled |
| `--upways-precision` | `auto` \| `fp8` \| `int8` \| `fp16` | Upways v6.3 WMMA compute precision tier (`auto` prefers FP8 → INT8; `fp16` falls back to `auto`) | `auto` |
| `--upways-band-halo` | `<int>` | LR halo overlap rows per side in mGPU Upways Band-Parallel (`8..64`, rounded to a multiple of `4`) | `24` |
| `--upways-band-balance` / `--no-upways-band-balance` | *(flag)* | Enable or disable dynamic top/bottom band load balancing for mGPU Upways Band-Parallel | Enabled |
| `--mgpu` | *(flag)* | Enable Multi-GPU load balancing | Disabled |
| `--mgpu-mode` | `tile` \| `sample` \| `auto` | Multi-GPU strategy: Checkerboard 2D tile (`tile`), sample parallelism (`sample`), or adaptive (`auto`) | `tile` |
| `--mgpu-transfer` | `host` \| `p2p` | Inter-GPU transfer mechanism: zero-copy pinned host memory (`host`, default on Linux) or push-DMA P2P into primary VRAM (`p2p`, auto-fallback to `host` on small BAR / no DMA-BUF). `staging`/`cpu` throw an error. | `host` (Linux) / `p2p` (other) |
| `--tile-size` | `16` \| `32` \| `64` \| `128` | Checkerboard tile dimensions in pixels | `64` |
| `--no-double-buffer` | *(flag)* | Disable double-buffering for inter-GPU shared host memory | Double-buffered |
| `--visualize-split` | *(flag)* | Show colored overlay indicating GPU workload assignment | Off |
| `--target-fps` | `<int>` | Target frame rate limit (0 = uncapped) | `0` |
| `--target-frame-time` | `<float>` | Target frame time budget in ms (e.g. 8.3 ms for 120 FPS) | `8.3` |
| `--adaptive-spp` | *(flag)* | Enable dynamic 3-axis quality governor to track target FPS | Disabled |
| `--min-spp` / `--max-spp` | `<int>` | SPP floor / ceiling for the quality governor and accumulation | `1` / `16` |
| `--accum-format` | `fp16` \| `fp32` \| `rg11` | Progressive accumulation buffer format (`fp16` default; `fp32`/`rgba32` for high-SPP precision; `rg11` for `R11G11B10_UFLOAT`) | `fp16` |
| `--macro-blas` | *(flag)* | Merge static instance subsets into spatial Macro-BLASes | Disabled |
| `--delta-unroll` | `<int>` | Delta-chain unroll depth for smooth dielectrics (`0` or `--no-delta-unroll` disables) | `6` |
| `--open-world` | *(flag)* | Launch interactive procedural open-world virtualized sector streaming | Disabled |
| `--usd-world` / `--cook-world` / `--cooked-world` | `<path>` | OpenUSD `/World/Sector_*` streaming stage / cook world archive / stream cooked `.pwmanifest`+`.pwchunk` directory | None |
| `--world-vram-budget-mb` / `--world-time` / `--world-lights` | `<int>` / `day\|dusk\|night` / `<int>` | Open-world VRAM budget (triggers mip-demotion + zero-hole LRU eviction), procedural time-of-day sky, and lights per sector | `0` / `day` / `-1` (auto) |
| `--world-proxy-bvh` / `--world-cell-bvh` | *(flag)* | Enable Dual-TLAS proxy BVH and partitioned sub-cell forest BLASes (disable with `--no-world-*`) | Enabled |
| `--world-deform-meshes` / `--world-dynamic-swarm` / `--world-stress` | `<int>` / `<int>` / `<mode>` | Batched GPU deforming BLAS meshes, animated swarm count, and BVH stress generator | `0` / `0` / None |
| `--bvh-blas-policy` / `--bvh-tlas-policy` | `fast-trace\|fast-build` / `auto\|fast-trace\|fast-build` | BLAS/TLAS build optimization preference (auto switches TLAS at `--bvh-tlas-fast-build-threshold`, default `65536`) | `fast-trace` / `auto` |
| `--camera-path` | `<path.json>` | Cinematic camera trajectory (waypoints, Catmull-Rom, Bézier) | None |
| `--no-hdr` | *(flag)* | Disable HDR display auto-negotiation (force SDR sRGB) | HDR on |
| `--headless` | *(flag)* | Run offscreen without opening a window | Disabled |
| `--frames` | `<int>` | Total frame execution limit (0 = run continuously in GUI; 1 in headless) | `0` (GUI) / `1` (Headless) |
| `--warmup-frames` | `<int>` | Number of initial frames to discard from benchmark stats | `0` |
| `--benchmark` | *(flag)* | Enable per-frame latency logging and verification | Disabled |
| `--dump-frame` | `<path.png>` | Save tonemapped frame to PNG on exit | None |
| `--dump-8bit` | *(flag)* | Force 8-bit PNG dump instead of default 10/16-bit | 10/16-bit |
| `--dump-hdr` | `<path.exr>` | Save linear radiance buffer to OpenEXR on exit | None |
| `--dump-stats` | `<path.json>` | Export per-frame telemetry breakdown to JSON | None |
| `--no-validation` | *(flag)* | Disable Vulkan validation layers | Validation on |

---

## Multi-GPU Scaling & Architecture Benchmarks

Pathways is profiled and benchmarked on modern AMD RDNA 4 architecture (`gfx1201`) with multi-GPU scaling over high-throughput Zero-Copy Host Memory (`VK_EXT_external_memory_host`) and DMA-BUF P2P (`VK_EXT_external_memory_dma_buf`). Below are representative performance metrics and scaling benchmarks.

### Multi-GPU Scaling & Resolution Benchmarks

| Scene / Workload | Resolution & Settings | Single-GPU (ms / FPS) | Dual-GPU (ms / FPS) | Multi-GPU Mode | Speedup / Scaling | Throughput Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Procedural Cornell Box** | **4K Native** (3840x2160), 1 SPP, 4 Bounces | 7.35 ms (136.0 FPS) | **3.87 ms** (258.1 FPS) | Checkerboard ($64\times 64$) | **1.90x** | 8.56 GigaRays/s |
| **Damaged Helmet (`.glb`)** | **1080p** (1920x1080), 16 SPP, 4 Bounces | 7.79 ms (128.5 FPS) | **3.41 ms** (293.0 FPS) | Sample Parallelism | **2.28x** (>2.0x attributed to per-GPU working-set partitioning improving cache hit rate; re-verification pending) | 1.88x ($3.86 \times 10^{10}$ rays/s) |
| **Pontiac GTO Extended** (1,063,260 Triangles) | **4K Native** (3840x2160), 1 SPP, 4 Bounces | 11.56 ms (86.5 FPS) | **5.82 ms** (171.8 FPS) | Checkerboard ($64\times 64$) | **1.99x** (99.3% Efficiency) | 5.70 GigaRays/s |
| **Pontiac GTO Extended** (1,063,260 Triangles) | **4K Native** (3840x2160), 1 SPP, 4 Bounces | 11.56 ms (86.5 FPS) | **6.97 ms** (143.4 FPS) | Sample Parallelism | **1.66x** (83.0% Efficiency) | 4.76 GigaRays/s |
| **Zero-Copy Host Compositing** | 4K HDR Tile Merge (63.3 MB) | — | **0.12 ms** (8.3 kHz) | Host DMA (`VK_EXT_external_memory_host`) | **Avoids non-posted PCIe BAR stalls** | 258 FPS throughput |

> **Discrete PCIe vs. Coherent Fabric Note**: On dual discrete GPUs connected across standard PCIe slots, reading directly across peer PCIe BAR via compute shaders issues uncached, non-posted PCIe reads which incur high per-transaction latency (stalling GPU compute queues for up to 28 ms per frame under heavy traffic). Pathways avoids this in **both** transfer modes: the default `p2p` mode has the primary GPU allocate the merge buffer in its own VRAM and the secondary GPU **push** tiles into it via posted DMA writes (the primary then merges from local VRAM at full bandwidth), while `host` mode has the secondary DMA-write to pinned host memory (~25 GB/s, <0.5 ms) and the primary composite in 0.12 ms without bus stalls. Neither mode performs shader-driven non-posted PCIe reads on the frame-critical path.

---

### 4K Historical Architecture Comparison (Retired Megakernel RTP vs. Wavefront DGC)

> [!NOTE]
> **Historical Reference (Sept–Oct 2026)**: The table below captures an earlier comparison against the now-retired `VK_KHR_ray_tracing_pipeline` (RTP) megakernel before `16 B` `RayHit` compaction and the Dec 2026 `<= 95` VGPR / `100%` occupancy optimizations. For current RDNA 4 (`HEAD`) comparisons between Pure Indirect Wavefront, the retired Hybrid Tail-MK, and DGC Execution Sets, see [docs/reports/wavefront_tail_vs_dgc_review_2026_12_10.md](docs/reports/wavefront_tail_vs_dgc_review_2026_12_10.md).

Measured at native **3840×2160 (4K UHD)**, 1 SPP, 4 Bounces, FP16 HDR Accumulation on AMD RDNA 4 (`gfx1201`) under Mesa RADV ACO:

| Scene | Scene Characteristics | Megakernel RTP (ms / FPS) | Wavefront DGC (ms / FPS) | DGC Speedup vs. RTP | Frame Latency Delta | Visual Parity (PSNR / MAE) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Cornell Caustic** | Specular focusing & dielectric caustics | 7.47 ms (133.9 FPS) | **3.74 ms (267.1 FPS)** | **2.00x** (100% Faster) | **-3.73 ms** | **29.80 dB** [PASS] |
| **Dragon Attenuation** | High geometry, volumetric Beer-Lambert absorption | 8.07 ms (123.9 FPS) | **4.16 ms (240.6 FPS)** | **1.94x** (94% Faster) | **-3.91 ms** | **33.76 dB** / 0.0083 [PASS] |
| **Dragon Dispersion** | Dense mesh, chromatic dispersion, Fresnel transmission | 7.47 ms (133.9 FPS) | **3.97 ms (251.6 FPS)** | **1.88x** (88% Faster) | **-3.50 ms** | **34.10 dB** [PASS] |
| **Cyber City** | 13.58M instanced triangles, 5,521 TLAS instances | 20.65 ms (48.4 FPS) | **12.34 ms (81.0 FPS)** | **1.67x** (67% Faster) | **-8.31 ms** | **31.20 dB** [PASS] |
| **Bistro Interior** | Production scale (>1.3M triangles, 74 materials) | 30.19 ms (33.1 FPS) | **23.67 ms (42.3 FPS)** | **1.28x** (28% Faster) | **-6.52 ms** | **30.50 dB** [PASS] |
| **Classroom** | Dense architectural occlusion, multi-bounce GI | 12.53 ms (79.8 FPS) | **9.97 ms (100.3 FPS)** | **1.26x** (26% Faster) | **-2.56 ms** | **24.50 dB** [PASS] |
| **Living Room Extended** | Complex architectural interior, divergent materials | 10.05 ms (99.6 FPS) | **8.96 ms (111.5 FPS)** | **1.12x** (12% Faster) | **-1.09 ms** | **29.25 dB** [PASS] |
| **Coffee Maker Extended** | Multi-material stress (OpenUSD, glossy conductors) | 6.98 ms (143.2 FPS) | **8.43 ms (118.6 FPS)** | 0.83x (Fixed Barrier Floor) | +1.45 ms | **23.29 dB** [PASS] |
| **Cornell Box** | Low triangle count, baseline diffuse inter-reflection | **7.09 ms (141.1 FPS)** | **8.01 ms (124.8 FPS)** | 0.89x (Fixed Barrier Floor) | +0.92 ms | **24.25 dB** [PASS] |

> **Takeaway & Microarchitectural Analysis**:
> 1. **Zero Scratch Spilling & 100% Peak Occupancy**: The monolithic RTP baseline (`VK_KHR_ray_tracing_pipeline`) requires high register allocation (**120–144 VGPRs**, 108 SGPRs), limiting wave occupancy to 10–12 subgroups/SIMD (25–37% occupancy ceiling) and allocating a **19.5 KB scratch memory frame per wave** for Continuation Passing Style (CPS) recursion. In contrast, Wavefront DGC decomposes shading into decoupled Wave32 microkernels consuming **< 40 VGPRs**, achieving **up to 100% peak hardware occupancy (32 subgroups/SIMD)** with **0 bytes of scratch memory spilling** across all 31 compute microkernels.
> 2. **Stream Compaction & Material Coherence**: In complex scenes with heavy transmission, caustics, and architectural occlusion (e.g. *Cornell Caustic*, *Dragon*, *Classroom*, *Cyber City*), ray lifetimes and material evaluation diverge across paths. The monolithic RTP megakernel serializes execution across heterogeneous materials, causing inactive SIMD lanes to idle. Wavefront DGC compacts queues via hardware Wave32 subgroup ballot leader election, measuring **up to 2.00x higher ray throughput** by executing only homogeneous microkernels on active paths.
> 3. **Inline Hardware Ray Queries for Secondary Shadows**: Pathways eliminates secondary shadow queue VRAM round-trips by evaluating secondary visibility directly on-chip via inline hardware ray queries (`traceShadowRayInline`) inside registers with 0 bytes scratch spill, reserving DGC queue batching strictly for primary dispatches.
> 4. **Technique D Dual Sorting (Morton 3D + Material Archetype)**: Secondary rays are sorted across both BSDF archetype and 3D Morton spatial codes via GPU-driven DGC execution, preserving L0/L1 texture and BVH cache locality across bounces.
> 5. **Fixed Pipeline Barrier Floor**: Wavefront DGC requires decoupled dispatch stages (Classify, Intersect, Shade) separated by Vulkan execution barriers and indirect DGC parameter writes, introducing an irreducible fixed overhead of ~0.45 ms. In trivial diffuse scenes without material divergence (e.g., baseline Cornell Box), this barrier floor allows the RTP megakernel to execute ~0.9 ms faster; on workloads with divergent materials and high-curvature geometry, Wavefront DGC achieves lower overall frame time.

---

## Driver Tuning & Mesa RADV Environment Variables

Pathways runs natively on the open-source **Mesa RADV** Vulkan driver. For performance testing, benchmarking, and developer profiling, Mesa exposes several environment variables that can optimize shader generation, wave scheduling, and memory allocation.

### `RADV_PERFTEST` Options

Set via `export RADV_PERFTEST=opt1,opt2` or prefixing your launch command:

```bash
RADV_PERFTEST=cswave32,nogttspill ./build/linux-release/bin/pathways --res 4k
```

| Flag | Category | Description | Recommendation for Pathways |
| :--- | :--- | :--- | :--- |
| **`cswave32`** | Wave Scheduling | Forces Wave32 execution mode for all compute shaders on RDNA (GFX10+). | **Recommended**: Pathways defaults to Wave32 for ray sorting and compaction to reduce register pressure and SIMD divergence. |
| **`rtwave64`** | Ray Tracing | Forces Wave64 execution mode for ray tracing shaders instead of Wave32. | **Experimental / Benchmarking**: Test when evaluating ray tracing SIMD divergence vs. VGPR occupancy trade-offs. |
| **`nogttspill`** | Memory Allocation | Strictly prioritizes on-card VRAM allocations and disables GTT (system RAM) spilling. | **Recommended for Benchmarks**: Prevents memory thrashing across PCIe bus during high-resolution ray queue staging. |
| **`transfer_queue`** | Queues & DMA | Enables dedicated SDMA transfer queues for asynchronous DMA operations. | **Recommended for Multi-GPU**: Offloads cross-device image copies and DMA-BUF / host memory transfers from primary compute queues. |
| **`dmashaders`** | Memory Placement | Uploads compiled shaders to invisible/device VRAM using DMA. | Useful for systems where Resizable BAR (ReBAR) is constrained or disabled. |
| **`dccmsaa`** | Compression | Enables Delta Color Compression (DCC) for multi-sample images. | Useful if running MSAA passes or resolve blits. |
| **`localbos`** | Command Submission | Uses local buffer object lists per queue submission, minimizing driver mutex contention. | Beneficial during high-frequency DGC execution dispatches. |
| **`rtcps`** | Ray Tracing | Enables Ray Tracing Coarse Pixel Shading on supported hardware. | Experimental. |
| **`nosam`** | Memory Testing | Disables Smart Access Memory (Resizable BAR) emulation/support. | Diagnostic flag: Use to measure Resizable BAR performance uplift. |

---

### GPU Clock Profiles for Benchmarking (`RADV_PROFILE_PSTATE`)

Modern AMD GPU drivers utilize dynamic power management (DPM), which downclocks GPU cores during brief compute dispatches or light scenes. To eliminate clock flutter and ensure strictly deterministic frame timing:

```bash
# Force maximum performance clocks for repeatable benchmarking
RADV_PROFILE_PSTATE=peak ./build/linux-release/bin/pathways --headless --benchmark --frames 200

# Or standard profile
RADV_PROFILE_PSTATE=standard ./build/linux-release/bin/pathways --headless --benchmark
```

### Useful Debug Flags (`RADV_DEBUG`)

```bash
# Print detailed compiler statistics (VGPRs, SGPRs, LDS usage, and code size per microkernel)
RADV_DEBUG=shaderstats ./build/linux-release/bin/pathways --pipeline wavefront

# Force synchronous shader compilation (prevents background hitching)
RADV_DEBUG=syncshaders ./build/linux-release/bin/pathways
```

---

## Profiling & Developer Tools

- **AMD Developer Tools**: Fully compatible with the Radeon Developer Tool Suite, Radeon GPU Profiler (RGP), Radeon Raytracing Analyzer (RRA), and Radeon GPU Detective (RGD).
- **Automated Profiling Suite**:
  ```bash
  python3 scripts/benchmark_megakernel_vs_wavefront.py
  python3 scripts/deep_profile_scenes.py
  ```
- **Vulkan API & Platform Support Auditor**:
  ```bash
  # View multi-platform comparison (Desktop vs Mobile vs Global)
  python3 scripts/audit_vulkan_api.py -w raytracing --compare-platforms
  # Filter out mobile devices to view desktop PC metrics
  python3 scripts/audit_vulkan_api.py -w dgc --exclude-mobile
  # Generate interactive HTML dashboard
  python3 scripts/audit_vulkan_api.py --format html -o output/vulkan_api_dashboard.html
  ```

---

## Software Environment Baseline

- **Vulkan Core**: Version 1.4+ (SDK >= 1.4.341)
- **Shader Compiler**: `glslc` (Vulkan 1.4 target: `--target-env=vulkan1.4`)
- **Driver**: Mesa RADV 26.1+ or modern Vulkan 1.4-compliant driver
- **Windowing & Input**: SDL3 (v3.1+)
- **C/C++ Compilers**: GCC 14+ / Clang 20+ / MSVC 2022+ (C++23 standard)

---

## Thanks

Additional thanks to **MrMPFR**.

---

## Documentation Suite

Pathways maintains an extensive documentation directory in [`docs/`](docs/):
- **[Documentation Hub](docs/README.md)**: Central landing page and directory catalog.
- **[Engine Architecture Specification](docs/ARCHITECTURE.md)**: In-depth technical specification for DGC wavefront path tracing and multi-GPU scaling.
- **[Linux Build Guide](docs/BUILD_LINUX.md)**: Compilation, toolchain presets, driver configuration, and test execution for Fedora, Ubuntu, and Arch.
- **[Windows 11 Build Guide](docs/BUILD_WINDOWS.md)**: MSYS2 UCRT64 toolchain, PowerShell automation, and CPack packaging.
- **[Vulkan API Call Audit](docs/VULKAN_API_AUDIT.md)**: Specification tracking and multi-platform Vulkan Hardware Database comparison.
- **[Material Shader Review](docs/reports/material_shader_review.md)**: In-depth physical BSDF and microarchitectural audit.
- **[Wavefront Batching & Queue Scaling Report](docs/reports/wavefront_batching_head_to_head.md)**: Empirical SPM counter analysis of 2D macro-tiling, 74.3% VRAM queue reduction, and cache locality.

---

## References

- [Vulkan Device Generated Commands Specification](https://docs.vulkan.org/spec/latest/chapters/device_generated_commands/generatedcommands.html)
- [vkdoc Device Generated Commands Guide](https://vkdoc.net/chapters/device-generated-commands)
- [Vulkan Ray Tracing Overview](https://docs.vulkan.org/tutorial/latest/courses/18_Ray_tracing/00_Overview.html)
- [Supergoodcode: Device Generated Commands](https://www.supergoodcode.com/device-generated-commands/)
- [GPUOpen: Radeon GPU Profiler (RGP)](https://gpuopen.com/rgp/)
- [AMD RDNA4 Instruction Set Architecture (ISA)](https://docs.amd.com/v/u/en-US/rdna4-instruction-set-architecture)
- [AMD RDNA Performance Guide](https://gpuopen.com/learn/rdna-performance-guide/)
- [Improving Ray Tracing Performance with RRA](https://gpuopen.com/learn/improving-rt-perf-with-rra/)
- https://www.lalber.org/2025/06/percentile-based-adaptive-svgf/
- https://www.mysimulator.uk/content/articles/realtime-denoising.html
- https://www.sciencedirect.com/science/article/pii/S1524070325000487
