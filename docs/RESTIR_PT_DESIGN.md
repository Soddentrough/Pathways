# ReSTIR PT Design — Path-Space Reservoir Resampling & Decoupled Architecture

**Status:**
- **Phase 1 (Completed 2026-10-10):** Inline ReSTIR PT Direct stage, shared `restir_common.glsl`, temporal + spatial-tap reuse for analytical lights (`docs/reports/restir_review_2026_10_10.md`).
- **Phase 2a (Completed 2026-10-11):** Path-space secondary-vertex ReSTIR PT Indirect stage at bounce 1, `X1Context` buffer (`24 B/pixel`), continuous random 2D spatial rotation, target ratio and weight clamping (`commit d5e4fab`).
- **Phase 2b (Completed 2026-11-11):** Unified **`128 B/pixel`** ReSTIR PT architecture (`2 × 24 B` Direct `DiReservoirGPU` reservoirs with 16-bit area-light UVs + `2 × 32 B` Indirect `GiReservoirGPU` reservoirs storing world-space `posX/Y/Z` + split 16-bit octahedral `n2` + `16 B` `X1ContextGPU`, unified under `ubo.flags` bit 9). Indirect path resampling (`restir_gi_reuse.glsl` / `restir_gi_reuse.comp`) runs across active primary/secondary queues over the partitioned full-sphere domain ($S^2 = \Omega_{\text{GI}} \sqcup (S^2 \setminus \Omega_{\text{GI}})$) with signed front-face reconnection Jacobians, exact `StdBsdf` evaluation (zero squared-albedo bug), and decoupled neighbor visibility replay via the stream-compacted `PackedShadowRay` queue (`32 B`). Bounce-0 DI reuse runs either inline (`restir_di_inline.glsl` when `inline_primary_shadows` is enabled, 1–2 spatial taps) or via standalone `restir_di_reuse.comp` (2 spatial taps), relying on the single post-selection `LATE_WRS_MIS` visibility check; unused Phase 3 scaffolding (`ShadeRequest`/`ShadeResult`/`ReservoirPT`/`PathSample`) was removed. *(Note: `HitGPU` is declared in `ReSTIRTypes.hpp`, while `GiReservoirGPU` still stores fp32 world-space positions until Phase 2b.2 lands.)*
- **Phase 3 (Long-Term Architectural Target):** Fully Inverted / Deferred Gather Path-Database Architecture (pure geometry/visibility resampling with end-of-frame deferred material closure evaluation).

---

## 1. Executive Architectural Summary

ReSTIR PT (*Path-Space Reservoir Spatio-Temporal Importance Resampling*) resamples light transport paths across space and time. However, how the resampling pipeline is structured determines whether the engine achieves real-time frame rates or collapses under GPU hardware penalties.

Two major decoupled architectures exist for production-grade ReSTIR PT in Vulkan 1.4:

1. **Approach A: Request / Result Wavefront Ping-Pong (Lin et al. 2022, GRIS) — PRIMARY PRODUCTION ARCHITECTURE**
   - **Premise:** Geometry kernels trace rays and evaluate shift mappings; when reaching a reconnected vertex, they emit a lightweight `ShadeRequest`. Specialized material kernels evaluate BSDF $(f, \text{pdf})$ binned by material class, and a resolve pass computes exact Jacobians and pairwise MIS weights.
   - **Key Advantage & Statistical Correctness:** Resampling operates on the **exact** target function $\hat{p}$ and true multi-lobe BSDFs at every step. This prevents the **irreducible bias and M-dilution** that geometric proxies cause on rough conductors, coated dielectrics, and anisotropic lobes. Wavefront lane compaction (`subgroupBallot` + prefix sum) preserves 100% SIMD occupancy across waves.

2. **Approach B: Fully Inverted / Deferred Gather Path-Database (Bitterli et al., Benty et al. 2023) — CANDIDATE CULLING PROXY ONLY**
   - **Premise:** Treat the renderer as a path-sampling database with a deferred material evaluator. Reservoirs store geometric path topology and PRNG seeds, shifting via geometric target proxies $\hat{p}_{\text{geom}}$.
   - **Statistical Limitation:** ReSTIR PT is an MIS estimator in path space. Replacing the true BSDF with a conservative geometric proxy uncouples the sampling distribution from the true integrand, causing effective overlap between proposal $q$ and target $f$ to collapse. This severely dilutes $M$ for non-diffuse surfaces.
   - **Hybrid Recommendation:** The geometric proxy is retained **strictly for spatial neighbor candidate culling** (early rejection of candidates below a coupling threshold before emitting shade requests), but **never for final reservoir combination or MIS weighting**.

Below is the complete specification of both paradigms, followed by the production adoption path.

---

## 2. The Core Problem: Why Shading and Geometry Must Never Mix

In a naive or prototype ReSTIR implementation (including Pathways Phase 2a), visibility testing and path shifting are performed inline inside the material shading shader (`wavefront_shade_diffuse.comp`) via `traceShadowRayInline()` (`rayQueryEXT`).

On modern SIMD/SIMT architectures (such as AMD RDNA 4 Wave32 and NVIDIA Ada/Blackwell), this creates three severe, compounding hardware penalties:

### 2.1 SIMD Traversal Lockstep Penalty
- In a 32-lane wave, threads that retain their own candidate skip the inline ray query, while threads selecting a neighbor candidate execute it. The inactive lanes sit idle.
- For active lanes, every thread traces toward a different 3D secondary vertex in arbitrary directions. Lane 0 may hit an occluder on step 1, while Lane 1 traverses 40 BVH nodes deep into a mesh. **The entire 32-lane wave is stalled until the single slowest lane finishes traversal.**

### 2.2 VGPR Pressure and Occupancy Collapse
- Shading kernels require significant Vector General-Purpose Registers (VGPRs) for BSDF evaluation, VNDF sampling, textures, PRNG state, and reservoir arithmetic.
- Incorporating `rayQueryEXT` forces the shader compiler to allocate traversal state registers, ray descriptor registers, and stack scratch space inside the same shader.
- On RDNA 4 (`gfx1201`), exceeding register limits drastically cuts occupancy (waves per Compute Unit), crippling the GPU's ability to hide memory latency during texture and reservoir fetches.

### 2.3 L0 / L1 Vector Cache Thrashing
- Dedicated ray traversal kernels fetch only BVH nodes and triangle descriptors into cache lines.
- Mixing traversal into shading forces the cache hierarchy to juggle BVH bounding boxes and triangle data alongside material properties, normal maps, and albedo textures, causing severe cache line evictions.

**Rule:** *Tracing and shifting are geometry problems; shading is a material problem. The two never live in the same kernel.*

---

## 3. Long-Term Architecture: Fully Inverted / Deferred Gather (Approach B)

The Fully Inverted architecture is the highest-performance, most complete long-term paradigm for ReSTIR PT. It treats the path tracer as a **geometric path database**:

```
[1. Primary VisBuffer / G-Buffer]
       ↓
[2. Seed Path Generation] ───────────────► Emits raw geometric PathSkeletons (no BSDF/colors)
       ↓
[3. Initial Reservoir Construction (R0)]
       ↓
[4. Temporal Path Resampling] ───────────► Reconnection / Shift logic (pure geometry)
       ↓
[5. Spatial Path Resampling] ────────────► Reconnection / Shift logic (pure geometry)
       ↓
[6. Batch Visibility Verification] ──────► 100% SIMD-utilized rayQuery / traversal pass
       ↓
[7. MIS & Reservoir Combination] ────────► Pure ALU resolve (Jacobian |J| + geometric proxy)
       ↓
[8. Path Reconstruction] ────────────────► Extract winning path keys per pixel
       ↓
[9. Deferred Material Evaluation] ───────► Evaluate BSDF closures, textures, emission
       ↓
[10. Final Accumulation & Denoiser]
```

### 3.1 Separation of Concerns Matrix

| System Layer | Question Answered | Knows Materials? | Uses Ray Tracing? | Target Memory / ALU Cost |
|---|---|---|---|---|
| **Layer 1: Path Topology & Sampling** | Which geometric subpaths exist and how were they sampled? | No (Geometry + Seeds only) | Yes (Skeleton tracing) | 32B vertex, 160B sample |
| **Layer 2: Shift & Visibility Validation** | Can a shifted path connect validly without occlusion? | No (Topology + Sidedness only) | Yes (Visibility-only rays) | 16B Hit, pure rayQuery |
| **Layer 3: Material / BSDF Shading** | What spectral radiance $f / p$ does the transport produce? | **Yes** (Closures, textures, BRDFs) | **No** (Pure compute gather) | Evaluated ONCE per winning path |

### 3.2 Data Structures for Approach B (C++ std430 & GLSL Scalar Layout)

All structures are defined in [`src/rt/ReSTIRTypes.hpp`](file:///home/naoki/Development/Pathways/src/rt/ReSTIRTypes.hpp) and [`shaders/compute/restir_common.glsl`](file:///home/naoki/Development/Pathways/shaders/compute/restir_common.glsl).

#### 1. Hit Record (The 16-byte Atomic Currency)
```glsl
struct Hit {            // 16 bytes strictly
    uint instanceId;    // TLAS instance custom index
    uint primitiveId;   // Triangle index in BLAS geometry (or sphere index)
    uint baryPacked;    // 2 x unorm16 (u, v barycentrics)
    uint flags;         // [0]: isTriangle, [1]: frontFace, [6:2]: lobe/mat flags
};
```
*Design Invariant:* World positions and normals are **never** stored in reservoirs or path skeletons. They are reconstructed on demand via `reconstructHitPositionAndNormal()` from binding 40 BLAS vertices. This guarantees that temporal shifts remain bit-for-bit exact under rigid or skinned mesh animation without geometric drift.

#### 2. Path Vertex (32 Bytes, std430 Aligned)
```glsl
struct PathVertex {
    Hit   hit;        // 16 bytes: canonical geometry hit atom
    uint  woOct;      // 4 bytes: octahedral outgoing direction towards predecessor
    uint  matId;      // 4 bytes: integer material ID for deferred gather routing
    uint  vertexType; // 4 bytes: 0: CAMERA, 1: SURFACE_DIFFUSE, 2: SURFACE_GLOSSY, 3: SURFACE_DELTA, 4: LIGHT
    uint  flags;      // 4 bytes: [7:0] subpath index, [15:8] lobe flags, [31:16] reserved
};
```
- Fits exactly 4 vertices per 128B RDNA 4 vector cache line.
- Contains zero material closure data; textures and BRDF params are untouched during traversal.

#### 3. Path Sample Skeleton (160 Bytes, 16-Byte Aligned)
```glsl
const uint PATH_SAMPLE_MAX_VERTICES = 4u;

struct PathSample {
    uint       vertexCount;      // 4 bytes: effective length of subpath (2 to 4)
    uint       rngSeedPrefix;    // 4 bytes: stateless replay seed for vertices before reconnection
    uint       rngSeedSuffix;    // 4 bytes: stateless replay seed for vertices after reconnection
    uint       strategyId;       // 4 bytes: sampling provenance (unidirectional, NEE, BSDF)
    uint       flags;            // 4 bytes: [0]: isComplete, [1]: hasLightVertex, [31:2]: reserved
    uint       rcIndex;          // 4 bytes: reconnection vertex index k (default 2)
    uint       reserved[2];      // 8 bytes: alignment / reserved
    PathVertex vertices[PATH_SAMPLE_MAX_VERTICES]; // 4 * 32 = 128 bytes
};
```
- Total size: $32\text{B metadata} + 128\text{B vertices} = 160$ bytes ($10 \times 16$ bytes).
- At 1080p, the full pool requires only 330 MB VRAM (~1% of single 32GB Radeon AI PRO R9700 VRAM).
- Prefix and suffix are replayed statelessly via PCG hashes on `(rngSeed, bounce, dimension)` with zero storage overhead.

#### 4. ReSTIR PT Reservoir (32 Bytes, Cache-Line Aligned)
```glsl
struct ReservoirPT {
    float weightSum;    // 4 bytes: sum of candidate sample weights (w_sum)
    float W;            // 4 bytes: unbiased contribution weight: W = w_sum / (M * targetProxy)
    float M;            // 4 bytes: confidence counter (candidate count)
    float targetProxy;  // 4 bytes: geometric target proxy p̂(X)
    uint  pathIndex;    // 4 bytes: index into PathSample pool
    uint  age;          // 4 bytes: temporal age in frames
    uint  flags;        // 4 bytes: [0]: valid, [1]: isSpecular, [31:2]: reserved
    uint  pad;          // 4 bytes: 32-byte cache-line alignment
};
```
- Stride: exactly 32 bytes ($4 \times 32\text{B} = 128$ bytes; exactly four reservoirs fit per RDNA 4 vector cache line).
- Double-buffered footprint: $2 \times 66\text{ MB} = 132\text{ MB}$ at 1080p.

---

### 3.3 Decoupled Target Function: Conservative Geometric Proxies

Because full BSDFs and textures are not evaluated during spatial/temporal resampling, the target function $\hat{p}(X)$ is computed via **conservative geometric transport coupling**:

$$\hat{p}(X) = L_{\text{emit-bound}}(v_k) \cdot G(v_{k-1}, v_k) \cdot \prod_{i=1}^{k-1} \left[ \rho_{\text{max}}(\text{mat}_i) \cdot G(v_{i-1}, v_i) \right]$$

#### Symmetric Geometric Transport Coupling Factor $G(a, b)$
For two differential surface elements with positions $p_a, p_b$ and surface normals $n_a, n_b$:
$$d = p_b - p_a, \quad r = \|d\|, \quad \omega = \frac{d}{r}$$
$$G(a, b) = \frac{\max(n_a \cdot \omega, 0) \cdot \max(n_b \cdot (-\omega), 0)}{\max(r^2, 10^{-4})}$$

- **Strict Reciprocity / Symmetry:** $G(a, b) = G(b, a)$ holds identically, preserving path integral balance.
- **Sidedness & Visibility Gating:** Back-facing surfaces ($n \cdot \omega \le 0$) evaluate strictly to $G = 0$, immediately cutting unphysical paths with zero ALU divergence.
- **Optical Infinity Handling:** For environment maps or distant emitters ($r \ge 5000$), $G$ transitions continuously to directional cosine projection $\max(n_a \cdot \omega, 0)$.

#### Conservative Reflectance Upper Bound $\rho_{\text{max}}$
Precomputed at scene load and packed into 8-bit unorm in bits `[31:24]` of `ShadeMaterialGPU::tex_flags.z`:
$$\rho_{\text{max}} = \text{clamp}\Big(\max\big(\max(R, G, B), \text{diffuseTransmission}\big), 0.01, 1.0\Big)$$

- **Strict Admissibility:** Because $\rho_{\text{max}} \ge \rho_{\text{true}}$ everywhere across the hemisphere, $\hat{p}(X) > 0$ whenever true radiance transport is non-zero.
- **M-Dilution Immunity:** If any segment is occluded, backfacing, or dark, $\hat{p}(X)$ evaluates strictly to $0.0$, preventing reservoir confidence $M$ from diluting valid paths.
- **Smooth Boundary Stability:** Removing high-frequency albedo textures from the resampling loop eliminates artificial target ratios ($p_{\text{src}} / p_{\text{dst}}$) that cause fireflies across checkerboard or tiled textures.

---

### 3.4 Multi-Pass Execution Choreography (Approach B)

```mermaid
flowchart TD
    subgraph Pass1 ["1. Primary Hit Generation"]
        P1["Visibility Buffer Raster / Classify RayGen"] -->|"InstanceId, PrimId, Bary"| V1["Primary Hit v1 (Hit Atom)"]
    end

    subgraph Pass2 ["2. Seed Path Tracing (Wavefront)"]
        V1 -->|"Ray Query Traversal (Bounces 2..4)"| P2["Geometric Path Skeleton Tracing"]
        P2 -->|"Writes PathSample pool + seeds"| Skeletons["PathSample GPU Buffer (160B/pixel)"]
        P2 -->|"Computes Initial Proxy p̂(X0)"| R0["Initial Reservoirs R0 (32B/pixel)"]
    end

    subgraph Pass3 ["3. Temporal Resampling"]
        R0 & Skeletons -->|"Reprojection + Reconnect / Replay"| P3["Temporal Shift-Trace Kernel"]
        P3 -->|"Pure ALU Proxy + Exact |J|"| RTemp["Temporal Reservoir R_temp"]
    end

    subgraph Pass4 ["4. Spatial Resampling (1-2 Passes)"]
        RTemp -->|"Neighborhood Reconnection + Footprint Gate"| P4["Spatial Shift-Trace Kernel"]
        P4 -->|"Pairwise MIS + Pure ALU Proxy"| RSpatial["Spatial Reservoir R_spatial"]
    end

    subgraph Pass5 ["5. Batch Reconnection Visibility"]
        RSpatial -->|"Stream-Compacted Winning Rays"| P5["Pure Traversal Kernel (gl_RayFlagsTerminateOnFirstHitEXT)"]
        P5 -->|"100% SIMD Occupancy"| VisMask["Visibility Mask"]
    end

    subgraph Pass6 ["6. Single-Pass Deferred Material Gather"]
        VisMask & RSpatial & Skeletons -->|"Winning Path Index per pixel"| P6["Deferred Material Shading Kernel"]
        P6 -->|"Evaluates full textures, normal maps, BSDF closures"| GatherRad["Unbiased Radiance L = W · f_true"]
    end

    subgraph Pass7 ["7. Reconstruction & Denoiser"]
        GatherRad --> P7["Upways Neural Reconstruction / Denoiser"]
    end
```

### 3.5 Advantages over Approach A and Classic Wavefront PT

| Metric | Classic Wavefront PT | Approach A (Request/Result) | Approach B (Fully Inverted Database) |
|---|---|---|---|
| **BSDF Evaluations per Candidate** | 1 per bounce (4-6x per pixel) | 1 per shift candidate (2-4x per pixel) | **Strictly 1 per PIXEL (winning path only)** |
| **Texture Bandwidth in Resampling** | Full textures loaded every bounce | Full textures loaded during shift | **ZERO texture reads during resampling** |
| **Shift Kernel Complexity** | Monolithic megakernel | Ray trace + DGC queue emit | **Pure ray query + ALU dot products** |
| **Multi-GPU Scaling** | Geometry + texture sync | Geometry + transient queue sync | **Only 32B Reservoir + 160B Sample sync** |

## 4. Intermediate Architecture: Request / Result Wavefront (Approach A)

While Approach B represents the ultimate theoretical ceiling, **Approach A (Lin et al. 2022 / GRIS)** provides an immediate, pragmatic transition because it matches Pathways' existing **material-sorted DGC pipelines**:

```
[Wavefront Bounce Loops] ──► Writes Initial PathSample (rcVertex, seeds, throughput)
                                    │
                                    ▼
[Shift-Trace Kernel] ──────► Traces Reconnection Visibility (x_{k-1} ↔ rcVertex)
                             Emits ShadeRequests to transient queue:
                             struct ShadeRequest { Hit hit; uint wi, wo; uint slot; uint matId; }
                                    │
                                    ▼
[DGC Material Pipelines] ──► Consumes ShadeRequests binned by materialId
                             Evaluates true BSDF f and pdf (zero ray queries!)
                             Emits ShadeResult: { f16vec3 f; float16_t pdfFwd, pdfRev; }
                                    │
                                    ▼
[ReSTIR PT Resolve] ───────► Evaluates exact Jacobian |J| & pairwise MIS
                             Updates reservoirs: w_i = m_i · p̂ · W · |J|
```

### Key Advantage for Pathways
Pathways already possesses:
- `m_materialIndexQueue` and material sorting logic.
- Separate `shadeDiffuse`, `shadeComplex`, `shadeDielectric`, and `shadeEmissive` pipelines.
- DGC (`vkCmdExecuteGeneratedCommandsEXT`) execution sets for indirect material execution.

Instead of writing a completely new material system, Approach A reuses Pathways' existing material pipelines to evaluate `ShadeRequest` records, achieving zero ray divergence with exact BSDF targets.

---

## 5. Vulkan 1.4 Native Capabilities & Implementation Rules

Both architectures rely on standard, cross-vendor Vulkan 1.4 features:

1. **`VK_KHR_ray_query`**: Primary traversal engine inside compute shaders.
2. **`VK_KHR_ray_tracing_position_fetch`**: Reconstructs world-space triangle positions directly from `(instanceId, primitiveId, bary)` without touching vertex buffers.
3. **Buffer Device Address (BDA) & `buffer_reference`**: Accesses SoA reservoir buffers and request queues without descriptor set churn.
4. **`float_controls2` & Strict Determinism**:
   - Compiling all shift, trace, and resolve shaders with `SignedZeroInfNanPreserve` and uniform FMA contraction rules to ensure that geometric Jacobians and reconnection tests match bit-for-bit.
5. **Synchronization 2 (`VK_KHR_synchronization2`)**: Global compute-to-compute buffer memory barriers (`COMPUTE_SHADER → COMPUTE_SHADER`) gating each pass.

---

## 6. Phased Implementation Roadmap for Pathways

### Phase 2b.1 (Partial): Reconnection Visibility Decoupling
- **Goal:** Decouple replay visibility from the shading kernel.
- **Implementation:**
  - Winner replay visibility (`!giShadeWinnerSelf`) is decoupled via the `PackedShadowRay` queue, evaluated asynchronously in the shadow kernel.
  - Candidate generation at bounce 1 retains synchronous `traceShadowRayInline` so that the local reservoir can store unoccluded/shadowed $\hat{L}_2$ immediately. Full elimination of inline rayQuery for candidate generation requires deferred gather (Phase 3).
  - **Outcome:** Reconnection replay divergence is eliminated from shading kernels.

### Phase 2b.2: 16-Byte `Hit` Atom & Position Fetch
- Replace the 32-byte world-position representation in `GiReservoir` with the 16-byte `Hit` struct.
- Reconstruct $x_2$ on demand via `VK_KHR_ray_tracing_position_fetch` or BDA.
- **Outcome:** Eliminates geometric drift on animated geometry; cuts reservoir bandwidth in half.

### Phase 2b.3: Multi-Bounce Shift-Trace & Material Request Queues (Approach A)
- Implement `ShadeRequest` and `ShadeResult` transient buffers in `ReSTIRManager`.
- Dispatch Shift-Trace $\to$ DGC Material Pipelines $\to$ ReSTIR Resolve.
- Implement exact geometric Jacobian $|J|$:
  $$\|J\| = \frac{\cos\theta_{\text{rc}}'}{\cos\theta_{\text{rc}}} \cdot \frac{\|x_{k-1} - x_{\text{rc}}\|^2}{\|x_{k-1}' - x_{\text{rc}}\|^2}$$
- **Outcome:** Full multi-bounce ReSTIR PT with exact BSDF targets and pairwise MIS.

### Phase 3: Production Wavefront Request/Result Scaling (Approach A Core)
- Implement compacted, binned material queues consuming `ShadeRequest` records via DGC pipelines.
- Evaluate exact multi-lobe BSDFs and pairwise MIS weights without inline rayQuery branching in material kernels.
- Retain geometric coupling proxies strictly for candidate spatial pre-filtering.

---

## 7. Expert Rendering Principles & Production Invariants

Based on rigorous statistical and SIMD architectural review, the following four implementation invariants are enforced across the engine:

### 7.1 Occlusion Confidence Preservation (Non-Destructive Shadow Testing)
- **Problem:** Destroying reservoirs (`r = invalidDiReservoir()`) when a direct illumination shadow ray is occluded discards accumulated confidence $M$ and weight sum $w_{\text{sum}}$, resetting the estimator to cold-start variance.
- **Invariant:** When `traceShadowRayInline` detects an occluder, current-frame radiance contribution is zeroed (`secDirectL = f16vec3(0.0)`), but the candidate's reservoir state ($M$, $w_{\text{sum}}$, light index) is fully retained for subsequent temporal reuse.

### 7.2 Kinematic Geometry & TLAS Instance Transform in Hit Reconstruction
- **Problem:** Dynamic TLAS instances or point-instanced geometry evaluated in object coordinates drift and corrupt temporal reconnection vectors $\mathbf{x}_{i}\mathbf{x}_{k}$ and shift Jacobians.
- **Invariant:** Path vertices in 16-byte `Hit` atoms are reconstructed at time slice $t$ using the current frame's TLAS instance matrix:
  $$\mathbf{x}_{\text{world}} = M_t \mathbf{x}_{\text{local}}, \quad \mathbf{n}_{\text{world}} = \text{normalize}\left((M_t^{-1})^T \mathbf{n}_{\text{local}}\right)$$
  `InstanceGPU` includes both `mat4 transform` and `mat4 invTransform` (actually storing previous-frame $M_{t-1}$ for motion vectors; **`160 bytes`**, std430 aligned with `triangleBufferAddress` and `meshId`). Screen-space reprojection is used strictly to locate the temporal neighbor pixel, while world-space reconstruction validates and shifts the subpath.

### 7.3 Specular Mirror Partitioning (Roughness Gating $\tau = 0.20$)
- **Problem:** Delta and near-delta specular surfaces (roughness $< 0.20$) represent measure-zero or near-singular manifolds in path space. Perturbing reflection rays during spatial/temporal shift mapping yields vanishingly small overlap, zero/infinite MIS weights, and severe firefly artifacts.
- **Invariant:** Surfaces with `roughness < 0.20` are partitioned out of ReSTIR DI/GI resampling (additionally, DI spatial reuse excludes `metallic > 0.5 && roughness < 0.25`, and GI reuse requires `metallic < 0.50`). They run un-resampled 1-SPP path tracing without reservoir sharing and write invalid reservoirs / `X1Context` entries to prevent neighbor corruption.

### 7.4 Approach A Primacy over Approach B Geometric Proxies
- **Problem:** While Approach B (deferred gather) eliminates mid-frame material ping-pong, evaluating ReSTIR PT solely against a conservative geometric proxy uncouples the sampling distribution from the true integrand, creating irreducible bias and severe $M$-dilution on multi-lobe materials.
- **Invariant:** Approach A (Request/Result Wavefront Ping-Pong with binned material queues) is the primary production architecture for multi-bounce ReSTIR PT. Geometric proxies are permitted strictly for coarse neighbor candidate culling prior to queue emission.
