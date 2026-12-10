# Lock-Free Dual-Tree Partitioned Spatial BVH & Hardware Detail/Proxy Dual-TLAS Split

**Target Architectures**: Core Vulkan 1.4 on **AMD RDNA 3** (Windows / Linux) + seamless forward mapping to **AMD RDNA 4** (`VK_AMDX_multi_level_acceleration_structure` & `VK_AMDX_dense_geometry_format` on Mesa RADV).

---

## 1. Motivation & Baseline Bottleneck Analysis

Empirical 4K (`3840x2160`, 1 SPP, 4 Bounces, Pure MC) profiling on **AMD Radeon RX 7900 XTX** revealed that open-world ray-tracing throughput was constrained by BVH structure, not shader arithmetic:

| Scene | Steady Frame Time | FPS | Ray Throughput | Pure Shading (`B1 Shade`) |
|---|---:|---:|---:|---:|
| **Cornell Box** (`2` instances, `74%` hit) | `6.37 ms` | `157.1` | `5.21 GRays/s` | `1.20 ms` (`0.26 ms/Mray`) |
| **Open World (`cascades=6`, pre-milestone)** | `19.07 ms` (`21.2 ms` avg) | `52.4` (`47.1` avg) | `1.74 GRays/s` | `2.23 ms` (`0.29 ms/Mray`) |

Although shading per ray matches the Cornell Box baseline (`0.29` vs `0.26 ms/Mray`), **74% of the open-world frame (`~14.1 ms`)** was spent traversing `~33.7M` primary shadow, indirect GI, and tail-bounce rays through a flat `16,178`-slot TLAS filled with `~4,402` sheared multi-tree grove AABBs and `9,828` overlapping Cluster-DAG nodes. Even with `mask == 0` BLAS pointer zeroing and GPU frustum-cone culling, hardware traversal suffered **3.3x–5.4x slowdown per ray** due to overlapping world-space AABBs and full-detail multi-bounce canopy depth complexity.

---

## 2. Milestone 2: Lock-Free Dual-Tree Partitioned Spatial Cell BVH

Inspired by **Jolt Physics' lock-free dual-tree spatial partitioning**, the world hierarchy splits into two complementary trees managed asynchronously without stalling the render loop:

### Tree 1 — Partitioned Static Spatial Cell Tree
- **Disjoint Quadtree Cells**: `LOD 0` sectors (`160 m x 160 m`) and `LOD 1..6` cascaded horizon tiles form a strict partition of horizontal space (`25.6 km` extent).
- **Grounded Sub-Cell Forest BLASes (`LOD 0`, `0–0.48 km`) & Per-Child Baked HLODs (`LOD 1`, `0.32–0.96 km`)**: Rather than instancing sheared multi-tree patch BLASes whose world-space AABBs swell into neighboring cells on steep slopes — or merging an entire tile into one monolithic BVH:
  - Background workers partition each `LOD 0` (`160 m`) tile into `3×3` spatial sub-cells (`53.3 m`, `<= 24` trees/sub-cell), baking trees upright along `+Y` (`zero shear`) at exact `sampleHeight(worldSeed, wx, wz)` positions into **1 compact `PREFER_FAST_TRACE` Detail Cell Forest BLAS** per non-empty sub-cell with GPU frustum-cone culling (`clusterLodMeta.enabled = 2u`, `320 m` full-360° shadow margin) and exact `MergedTreeSubclusterBounds` for frustum telemetry.
  - Each `LOD 1` (`320 m`) tile generates per-child baked forest HLODs (`appendBakedLod1ForestHlodForChildSector`, keeping every 2nd deterministic `LOD 0` tree with 3-sided cones, `selfError = 380 m` shadow margin) for zero-pop HLOD continuity across `LOD 0 <-> LOD 1` transitions.
- **Lock-Free Front / Back Swap**: Worker threads generate meshes and textures off-thread; Vulkan Transfer + Async Compute queues upload and compact BLASes in the background while the active Front tree renders unblocked. Only once every mesh (`Detail` & `Proxy`) in a `SectorEntry` reaches `ResidencyState::Resident` does `WorldStreamer` promote it atomically from `SectorStage::Streaming` to `SectorStage::Resident` and update TLAS visibility masks.

### Tree 2 — Dynamic & Virtual-Cut Tree
- **GPU-Evaluated Continuous Cluster-DAGs (`enabled == 1u`)**: Hero architectural towers, monuments, and `LOD 0` terrain retain per-cluster screen-space error DAG cuts in `update_tlas_instances.comp`.
- **L2-Cached Shared Forest Groves (`LOD 2..6`, `0.64–25.6 km`)**: Mid-to-far horizon rings (`LOD 2..6`) reuse 12 compact shared BLAS prototypes culled conservatively on-GPU (`enabled == 2u`, `550 m` full 360° radius + diagonal FOV `+12°` wide cone), keeping VRAM low (`227.65 MB`) while scaling past `1.16M` viewport trees (`7.41M` visible trees).

### RDNA 4 / Mesa RADV Alignment (`VK_AMDX_*`)
- `BvhDomain` and per-cell spatial boundaries map directly onto **`VK_AMDX_multi_level_acceleration_structure`** (cell/sector MDLAS nodes wrapping high-detail tree/asset BLASes) and **`VK_AMDX_dense_geometry_format`** (128-byte compressed DGF Cluster-DAG BLASes). Both optimizations run cleanly on standard Vulkan 1.4 (RDNA 3) today and layer onto RDNA 4 (`BVH8` + hardware OBBs + AMDX) automatically.

---

## 3. Milestone 1: Hardware Detail vs. Proxy Dual-TLAS Split

Pathways maintains two hardware top-level acceleration structures driven by `DynamicSceneRegistry` and double-buffered `GpuTlasUpdatePipeline` instances:
- **`topLevelAS` (Set 0, Binding 6 — Detail BVH)**: Full `terrainDag`, full Cluster-DAG towers/monuments, grounded `LOD 0..1` sub-cell forest BLASes, `LOD 1..6` horizon terrain/HLODs, and `LOD 2..6` shared groves (`BvhDomain::DetailOnly | Both`).
- **`proxyTopLevelAS` (Set 0, Binding 56 — Proxy BVH)**: Ultra-compact, non-overlapping static cell proxies (`BvhDomain::ProxyOnly | Both`, `1,410` instances vs `10,000+` detail instances):
  - **Shared-BLAS Exact-Surface Terrain Rule (`0` extra BLASes, `0.000 m` valley chord error)**: Replacing high-resolution non-convex terrain with a coarse `8x8` or `16x16` proxy grid causes coarse proxy triangles to cut `0.5–60+ m` *above* fine valley floors, trapping diffuse GI and shadow rays underground. Instead:
    - `LOD 0` marks `terrainDag` as `BvhDomain::Both`, so `proxyTopLevelAS` shares the bit-exact active terrain cut via identical `lodCut` parameters in `DynamicSceneRegistry::recordTlasUpdate(...)` at zero extra BLAS cost.
    - `LOD 1..6` horizon tiles share `meshIndex = 0u` (the tile's exact `48x48` terrain BLAS) across both `DetailOnly` (raw albedo) and `ProxyOnly` (canopy-darkened biome albedo tinted by `sampleForestDensity`, omitting the `3,875` `LOD 2..6` forest grove instances cleanly from `proxyTopLevelAS`).
  - **Apothem-Inscribed Convex Structure Proxies (`LOD 0..2`)**: `1` merged `ProxyOnly` structure BLAS per sector/tile containing strictly inscribed boxes inside QEM-decimated towers and monument spheres.

### Separating-Hyperplane Convex Inset Proxy Theorem
Replacing multi-tier detail meshes with naive full-size proxy hulls at the *exact* same world coordinates causes **secondary & shadow ray self-intersection**: a primary ray lands at `p = x + epsilon * N` on the detail outer shell, inside the full-size proxy volume, immediately occluding `shadow` and `GI` rays!

To guarantee **zero false self-occlusion**, every proxy primitive is strictly inscribed inside all LOD/QEM detail hulls:
- **Towers & Monuments (`LOD 0..2`)**:
  - Tower shafts: `[-1.55, 1.55] x [0.0, 14.5] m` (3D diagonal half-extent `2.19 m < 2.4 m` minimum fluted shaft inradius across all QEM DAG levels).
  - Monument spheres: `[-2.0, 2.0]^3 m` centered at the sphere center (3D corner radius `3.46 m < 3.8 m` coarsest QEM root inradius).
- **Conifer Helper Invariant**: Because near-field `LOD 0` direct shadows (`< 96 m`) trace `[EPSILON, 64 m]` on `topLevelAS`, `generateSector` emits `emitProxyCones = false` by default (`ProxyOnly` holds exact terrain + apothem-inscribed structures), avoiding extra proxy BVH leaves in secondary/tail bounces. If tree proxies are ever enabled per sub-cell, apothem-inscribed `0.42 * R` / `0.20..0.76 * H` 3-sided cones stay strictly inside the 4-gon apothem above the trunk.
- **Unified Shader Bindings**: Because every `ProxyOnly` instance is created via `DynamicSceneRegistry::createInstanceWorld(...)`, it receives a standard slot in `instances[]` (Binding 30), `shadeMaterials[]` (Binding 35), and `sceneTextures[]` (Set 1, Binding 0). Both TLASes fetch triangles and materials identically without separate shader tables.

### Hybrid Wavefront Ray Routing (`UBO_FLAG_PROXY_BVH = 1u << 19u`)
1. **Primary Rays (`wavefront_classify.comp`)**: Always trace **`topLevelAS`** for full geometric silhouettes, normals, and depth.
2. **Bounce 0 Inline Shadows (`wavefront_shadow_inline.glsl`) — Opaque Fast-Path Split**:
   - Separates the opaque hardware `rayQueryProceedEXT` fast-path from a single `!simpleOpaque` alpha/transmission candidate-loop fallback (avoiding `4x` duplicate bindless texture loops and lowering shade VGPR pressure).
   - Near primary hits (`dist(origin, camera) < 96 m`): two-segment opaque test — `[EPSILON, min(maxDist, 64 m)]` against **`topLevelAS`** for crisp foreground contact shadows; if unoccluded and `maxDist > 64 m`, `[62 m, maxDist]` against **`proxyTopLevelAS`** for distant mountain ridges (`2 m` overlap prevents seam leaks).
   - Far primary hits (`>= 96 m`): single opaque query against **`proxyTopLevelAS`**.
3. **Bounce 1+ Secondary Intersect (`wavefront_intersect.comp` / `shading_core.glsl`)**: Trace **`proxyTopLevelAS`** (`traceClosestSceneHitMasked`).
4. **Bounce 1+ Shadow (`wavefront_shadow.comp`)**: Trace **`proxyTopLevelAS`**.
5. **Bounce 2+ Late Wavefront Bounces (`wavefront_intersect.comp` / `wavefront_shadow.comp`)**: Continue tracing **`proxyTopLevelAS`** across all subsequent bounces (previously handled optionally by the now-retired `wavefront_tail_megakernel.comp`).

---

## 4. Controls & Telemetry

- **CLI Ablation Flags**:
  - `--no-world-proxy-bvh` / `--world-proxy-bvh` (default ON in open-world mode)
  - `--no-world-cell-bvh` / `--world-cell-bvh` (default ON in open-world mode)
- **Telemetry JSON & `WorldStreamerStats`**:
  - `detail_cell_blases`, `proxy_cell_blases`, `proxy_tlas_instances`
  - Existing `viewport_trees`, `visible_trees`, `forest_grove_instances`, `shared_grove_blases`, `shared_prototype_blases`.

---

## 5. In-Depth Performance Profiling & Fidelity Verification (RX 7900 XTX, Native 4K)

Measured on **AMD Radeon RX 7900 XTX** (Vulkan 1.4.359, `--headless --open-world --warmup-frames 25 --frames 60`, `4` bounces, FP16 accum, `Validation Errors: 0` on every run).

### 5.1 Native 4K (`3840x2160`, 1 SPP, 4 Bounces) 4-Way Ablation

| Configuration | Avg Time | Min Time | FPS | GRays/s | Proxy Inst | Detail / Proxy Cells | Viewport Trees | Tracked VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Initial 1M+ Tree Baseline** *(pre-work)* | `40.703 ms` | `9.192 ms` | `24.6` | `0.82` | `0` | `0 / 0` | `1,119,230` | — |
| **A: Baseline Off** (`--no-world-cell-bvh --no-world-proxy-bvh`) | `19.224 ms` | `18.556 ms` | `52.0` | `1.759` | `0` | `0 / 0` | `1,170,174` | `187.29 MB` |
| **B: M2 Only** (`--no-world-proxy-bvh`) | `18.374 ms` | `17.634 ms` | `54.4` | `1.846` | `0` | `534 / 0` | `1,166,330` | `224.76 MB` |
| **C: M1 Only** (`--no-world-cell-bvh`) | `14.506 ms` | `13.971 ms` | `68.9` | `2.323` | `1,410` | `0 / 222` | `1,170,174` | `190.18 MB` |
| **D: M1 + M2 Default** *(both enabled)* | **`14.062 ms`** | **`13.513 ms`** | **`71.1`** | **`2.399`** | `1,410` | `534 / 222` | `1,166,330` | `227.65 MB` |

- **2.89x** end-to-end 4K speedup vs. the `40.703 ms` (`24.6 FPS`) initial 1M-tree open-world baseline, and **-5.162 ms (-26.9% frame time / +36.7% FPS)** vs. **Config A** (`19.224 ms` -> `14.062 ms`).
- **Config D** beats both **Config B** (`-4.312 ms`) and **Config C** (`-0.444 ms`) while keeping tracked streaming VRAM compact (`227.65 MB`, `0` validation errors).

### 5.2 Per-Stage Wavefront GPU Breakdown at Native 4K (`3840x2160`, 1 SPP)

| Configuration | Classify | B0 Shade | B0 Intersect | B1 Shade | B1 Shadow | Tail-MK (b2..4) | Tonemap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Off** | `2.778 ms` | `4.981 ms` | `3.209 ms` | `2.281 ms` | `1.069 ms` | `3.899 ms` | `0.233 ms` |
| **B: M2 Cell BVH Only** | `2.548 ms` | `4.942 ms` | `3.104 ms` | `2.285 ms` | `0.952 ms` | `3.600 ms` | `0.232 ms` |
| **C: M1 Proxy BVH Only** | `2.812 ms` | `4.354 ms` | `2.112 ms` | `2.296 ms` | `0.661 ms` | `1.547 ms` | `0.217 ms` |
| **D: M1 + M2 Default** | **`2.561 ms`** | **`4.327 ms`** | **`2.091 ms`** | **`2.260 ms`** | **`0.591 ms`** | **`1.490 ms`** | **`0.216 ms`** |

- **`B0 Intersect`** dropped `-34.8%` (`3.209 -> 2.091 ms`), **`B1 Shadow`** dropped `-44.7%` (`1.069 -> 0.591 ms`), and **`Tail-MK`** dropped `-61.8%` (**`2.62x` faster**: `3.899 -> 1.490 ms`).

### 5.3 Multi-Resolution & Upscaled Performance Scaling (Config D, 1 SPP, 4 Bounces)

| Mode / Resolution | Internal Render | Avg Time | Min Time | FPS | GPU RT + SR + Tonemap |
|---|---:|---:|---:|---:|---|
| **720p Native Pure MC** | `1280x720` | `1.788 ms` | `1.616 ms` | **`559.3 FPS`** | RT `1.769 ms` + Tonemap `0.019 ms` |
| **1080p Native Pure MC** | `1920x1080` | `3.619 ms` | `3.333 ms` | **`276.3 FPS`** | RT `3.581 ms` + Tonemap `0.039 ms` |
| **1440p Native Pure MC** | `2560x1440` | `6.285 ms` | `5.817 ms` | **`159.1 FPS`** | RT `6.213 ms` + Tonemap `0.073 ms` |
| **4K Native Pure MC** | `3840x2160` | `14.062 ms` | `13.513 ms` | **`71.1 FPS`** | RT `13.846 ms` + Tonemap `0.216 ms` |
| **4K FSR 3.1.6 Performance** | `1920x1080 -> 3840x2160` | `4.422 ms` | `4.132 ms` | **`226.1 FPS`** | RT `3.662 ms` + FSR `0.641 ms` + Tonemap `0.120 ms` |
| **4K FSR 4.1.2 ML Performance** | `1920x1080 -> 3840x2160` | `8.688 ms` | `8.236 ms` | **`115.1 FPS`** | RT `3.708 ms` + FSR4 `4.859 ms` + Tonemap `0.120 ms` |
| **4K FSR 4.1.2 ML Balanced** | `2259x1271 -> 3840x2160` | `10.066 ms` | `9.563 ms` | **`99.3 FPS`** | RT `5.005 ms` + FSR4 `4.941 ms` + Tonemap `0.120 ms` |
| **4K FSR 4.1.2 ML Quality** | `2560x1440 -> 3840x2160` | `11.457 ms` | `11.138 ms` | **`87.3 FPS`** | RT `6.318 ms` + FSR4 `5.018 ms` + Tonemap `0.121 ms` |

- FSR 4.1.2 ML executes on RDNA 3 via INT8 Cooperative Matrix WMMA (`4.86–5.02 ms` fixed 4K ML pass, `462–536 MB` FSR VRAM, `Validation Errors: 0`) and is expected to drop significantly on RDNA 4 with native FP8 WMMA.

### 5.4 Automated Verification, 4K `--spp 4` Parity & CTest Gates

- **`scripts/eval_virtual_geometry.py` (`5/5` Suites PASS, `Validation Errors: 0`)**:
  - Suite 1 (L0 Fidelity & Pop-In): **PASS** (`min_PSNR = 30.213 dB`, `mean_MAE = 1.8953`, `max_|dMAE| = 0.3368`)
  - Suite 2 (Crack / Seam Detector): **PASS** (`max_crack_rate = 0.000085`, `max_cross_lod_holes = 8`)
  - Suite 3 (LOD Palette & Screen-Space Cut): **PASS** (`bands@1px = 4`, monotonic `mean_levels = [0.9228, 1.1501, 1.1803]`)
  - Suite 4 (Shared Instancing & Perf): **PASS** (`shared_BLAS = 54`, `r2 = 1.380 ms` / `724.5 FPS`, `VRAM = 127.83 MB`; `r3 = 1.759 ms` / `568.5 FPS`)
  - Suite 5 (1M+ Trees & Alpine Panorama `1280x720`): **PASS** (`viewport_trees = 1,166,330`, `visible_trees = 7,416,006`, `avg = 1.733 ms` / `576.9 FPS`, `VRAM = 227.65 MB`)
- **4K `--spp 4` (`33.18M` primary rays/frame, warmup 25, 16 frames, seed 1)**:
  - Proxy ON: `58.255 ms` avg (`17.2 FPS`, min `53.990 ms`, `2.45 GRays/s`) vs. Proxy OFF (`--no-world-proxy-bvh`): `75.689 ms` avg (`13.2 FPS`, `+29.9%` speedup).
  - Visual inspection (`ablation_4k_spp4_proxy_on.png` vs `proxy_off.png`) confirms zero dark valley self-occlusion, zero `64 m` / `96 m` shadow seams, and matching foreground lighting (`PSNR = 19.301 dB`, `MAE = 14.4645 / 255`, `mean_proxy_on = 142.625` vs `mean_proxy_off = 128.832` due to unoccluded sky clearance on distant ridges beyond `1 km` where Proxy TLAS uses canopy-tinted terrain).
- **CTest (`ClusterDagVirtualized`, Tests 1–4)**: **PASS** (`Validation Errors: 0`), verifying Dual-TLAS `BvhDomain` isolation (`proxyTlasInstances < detailTlasInstances`), partitioned sub-cell BLAS generation, horizon cascades, and zero leaked instances on shutdown.

---

## 6. Subsequent Open-World Milestones (Tracks 5 & 6 and Dynamic Worlds)

Building on the Dual-TLAS + Partitioned Cell BVH foundation above, the following open-world systems are also implemented in the current engine:
- **Track 5 Cooked Binary World Streaming & Zero-Hole VRAM Budget**: [`CookedBinarySectorSource`](../src/streaming/CookedBinarySectorSource.hpp) (`--cook-world <dir>` / `--cooked-world <dir>`) cooks/streams `world.pwmanifest` metadata + zlib-compressed `.pwchunk` payloads with 64-bit FNV-1a verification; [`DynamicSceneRegistry::enforceVramBudget()`](../src/scene/DynamicSceneRegistry.cpp) performs non-destructive texture mip-demotion (`demoteTextureToLowRes()`) before [`WorldStreamer`](../src/streaming/WorldStreamer.cpp) sibling-group zero-hole LRU eviction (90% / 92% / 85% watermarks, `kMaxEvictGroupsPerFrame = 6`).
- **GPU BLAS Slab Pool (`GpuBlasSlabPool`)**: Coalescing 32 MB VMA slab sub-allocator (`256 B` alignment) for compacted BLASes ([`GpuBlasSlabPool.hpp`](../src/rt/GpuBlasSlabPool.hpp)).
- **Track 6 Indirect TLAS Compaction**: [`GpuTlasUpdatePipeline`](../src/rt/GpuTlasUpdatePipeline.cpp) (`update_tlas_instances.comp` mode `3u`) compacts active TLAS instances via Wave32 subgroup ballots and dispatches `vkCmdBuildAccelerationStructuresIndirectKHR` when `accelerationStructureIndirectBuild` is supported.
- **Batched GPU Deforming BLAS (`GpuDeformBlasPipeline`)**: Compute vertex deformation + octahedral normal recomputation + single batched `recordUpdateBLASBatch` across up to 512 dynamic BLASes (`--world-deform-meshes`, `--world-deform-rebuild-cadence`).
- **Spatial Light Grid (`SpatialLightGridPipeline`) & Time-of-Day**: Camera-centered `32×16×32` (`16,384` cells, Set 0 Binding 57) $O(1)$ open-world light grid paired with `--world-time day|dusk|night` (2K dusk / 4K night procedural HDRIs), `--world-lights`, and `--world-dynamic-swarm`.
- **OpenUSD Payload Streaming & BVH Stress Sources**: [`UsdPayloadSectorSource`](../src/streaming/UsdPayloadSectorSource.hpp) (`--usd-world <path.usda>`) and [`BvhStressSectorSource`](../src/streaming/BvhStressSectorSource.hpp) (`--world-stress`, `--bvh-*`).
