# Building and Running Pathways on Windows 11

Pathways includes a modern, high-performance build system designed for Windows 11 targeting AMD RDNA3/RDNA4 architectures (and compatible Vulkan 1.4 hardware) with asynchronous processing, Device-Generated Commands (DGC), and hardware ray tracing.

---

## 1. Prerequisites

1. **Vulkan SDK** (>= 1.4.341):
   - Download and install the [Vulkan SDK for Windows](https://vulkan.lunarg.com/sdk/home).
   - Ensure the SDK installer sets `VULKAN_SDK` (e.g. `C:\VulkanSDK\1.4.357.0`).
   - `glslc.exe` is provided in `$env:VULKAN_SDK\Bin`.

2. **MSYS2 UCRT64 Toolchain** (Native Universal C Runtime):
   - Pathways uses C++23 compilers (Clang 20 / GCC 15) linking against Microsoft Universal C Runtime (`ucrtbase.dll`).
   - Ensure the following packages are installed via pacman (`C:\msys64\usr\bin\pacman.exe`):
     ```bash
     pacman -S --noconfirm mingw-w64-ucrt-x86_64-clang \
                           mingw-w64-ucrt-x86_64-lld \
                           mingw-w64-ucrt-x86_64-gcc \
                           mingw-w64-ucrt-x86_64-ninja \
                           mingw-w64-ucrt-x86_64-sdl3 \
                           mingw-w64-ucrt-x86_64-zlib \
                           mingw-w64-ucrt-x86_64-python-pillow
     ```

3. **CMake** (>= 3.28, matching [`CMakeLists.txt`](../CMakeLists.txt)):
   - Available via [cmake.org](https://cmake.org/download/) or MSYS2.

4. **Mandatory & Optional SDKs**:
   - **AMD FidelityFX SDK 2.4.0+** (Mandatory): Auto-cloned via `git` into `build/_deps/FidelityFX-SDK` by CMake if not found locally. Provides `amd_fidelityfx_upscaler_vk.dll` (native Windows Vulkan **FSR 3.1.6** & **FSR 4.1.2 ML**).
   - **OpenUSD (`pxr`)** & **FFmpeg** (Optional): Automatically detected if present in `third_party/` or system paths.

---

## 2. Quickstart: One-Command Build & Run

A PowerShell orchestrator (`build.ps1`) and batch wrapper (`build.bat`) are provided for single-command workflows:

### Quick Launch (Interactive GUI)
Double click [`run.bat`](../run.bat) or run from any terminal:
```powershell
.\run.ps1
```
*or from Command Prompt:*
```cmd
run
```

### Build in Release Mode (Clang 20 + LLD + Ninja)
```powershell
.\build.ps1
```
*or from Command Prompt:*
```cmd
build
```

### Build & Run Unit Tests
```powershell
.\build.ps1 -Test
```

### Build & Run Headless Verification Frame
```powershell
.\build.ps1 -Run -EngineArgs "--headless --frames 1 --width 1920 --height 1080 --dump-frame output/test.png"
```

### Build with GCC 15
```powershell
.\build.ps1 -Toolchain gcc -Config Release
```

### Clean Rebuild
```powershell
.\build.ps1 -Clean
```

### Interactive Controls
- **`ESC`**: Exit application / release camera lock.
- **`F11`**: Toggle Fullscreen.
- **`TAB`**: Toggle between UI Control Panel (free mouse) and FPS Navigation (mouse look).
- **`W / A / S / D` + `Q / E`**: Move through scene.
- **`Mouse Wheel`**: Adjust fly speed.

---

## 3. CMake Presets (CLI & IDEs)

Pathways includes modern CMake Presets (`CMakePresets.json`) compatible with VS Code, Visual Studio, CLion, and the command line:

### Available Configure Presets
- `windows-clang-release`: LLVM/Clang 20 + LLD, `-O3 -march=native`, Ninja.
- `windows-clang-debug`: LLVM/Clang 20 + LLD, `-O0 -g`, Ninja.
- `windows-gcc-release`: GCC 15, `-O3 -march=native`, Ninja.
- `windows-gcc-debug`: GCC 15, `-O0 -g`, Ninja.

### Manual CMake Commands
```powershell
# Configure
cmake --preset windows-clang-release

# Build
cmake --build --preset windows-release

# Test
ctest --preset windows-test
```

---

## 4. Automatic Dependency & Shader Deployment

Upon build completion, CMake's post-build pipeline automatically stages:
- **`SDL3.dll`**, **`zlib1.dll`**, **`libwinpthread-1.dll`**, and transitive MSYS2 UCRT64 runtime DLLs (via `cmake/DeployRuntimeDlls.cmake`)
- **AMD FidelityFX SDK Vulkan DLLs** (`amd_fidelityfx_upscaler_vk.dll` / `amd_fidelityfx_loader_dx12.dll` as applicable)
- **OpenUSD runtime DLLs & schemas** (`libusd_ms.dll`, `tbb12.dll`, `usd/` when `PATHWAYS_ENABLE_USD` is active)
- **Upways v6.3 GenSS-RT weight blobs** (`bin/data/models/upways_v6_weights_{fp8,int8}.bin`)
- **Compiled SPIR-V compute shaders** (`*.spv` into `bin/shaders/`)

The generated executable `build/<preset>/bin/pathways.exe` is completely self-sufficient and can be launched directly from Explorer or any terminal without manual DLL path modifications.

---

## 5. Automated Test Suite

To run the full CTest unit & GPU suite on Windows:
```powershell
.\build.ps1 -Test
# or directly:
ctest --preset windows-test
```

To run the headless smoke & regression script (`scripts/run_headless_tests.ps1`):
```powershell
.\scripts\run_headless_tests.ps1
# Supports -MotionGate / -QuickMotionGate / -MotionGateGpu <idx>
```

> [!NOTE]
> `scripts/run_headless_tests.ps1` is a Windows smoke/benchmark harness and does **not** yet match the full 25+ suite scope of `scripts/run_headless_tests.sh`. It currently executes:
> 1. Compilation check (`pathways.exe`, `test_camera_controls.exe`)
> 2. Camera & FPS navigation unit test (`test_camera_controls.exe`)
> 3. 1080p 16 SPP Cornell Box path tracing quality check
> 4. 4K native Cornell Box real-time benchmark
> 5. `DamagedHelmet.glb` glTF ingestion check
> 6. Many-Lights (64 lights) Light Tree vs. `--no-light-tree` check
> 7. Veach Ajar convergence check (if present)
> 8. P0 Motion Quality Gate (`scripts/motion_quality_gate.py`)
> 9. Frame integrity and radiance verification via PIL analysis

---

## 6. Packaging & Windows Installer (.exe)

Pathways includes native CPack support for generating Windows `.exe` installers via NSIS as well as portable `.zip` archives:

```powershell
# From build/windows-clang-release (or build directory):
cpack -G NSIS -C Release

# Generate Portable ZIP Archive:
cpack -G ZIP -C Release
```

The installer packages:
- `pathways.exe` with embedded application icon (`data/pathways.ico`) and version metadata
- Target runtime DLLs (`SDL3.dll`, `zlib1.dll`, `libwinpthread-1.dll`, FidelityFX & OpenUSD DLLs when enabled)
- Upways v6.3 weight blobs (`data/models/upways_v6_weights_{fp8,int8}.bin`)
- Compiled Vulkan 1.4 SPIR-V shaders (`bin/shaders/`)
- Curated Tier 1 PBR research assets (`scenes/`)
- Desktop and Start Menu shortcuts with uninstaller

