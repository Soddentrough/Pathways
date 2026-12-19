#ifndef WIND_GRID_SHARED_GLSL
#define WIND_GRID_SHARED_GLSL

#define WIND_GRID_DIM 256u
#define WIND_GRID_TOTAL_CELLS (WIND_GRID_DIM * WIND_GRID_DIM)
#define WIND_DEFAULT_CELL_SIZE 2.0f
#define WIND_MAX_EMITTERS 16u

#ifdef __cplusplus
#include <glm/glm.hpp>
#include <cstdint>
namespace pathways {
using wind_uint = uint32_t;
using wind_vec4 = glm::vec4;
using wind_uvec4 = glm::uvec4;
#else
#define wind_uint uint
#define wind_vec4 vec4
#define wind_uvec4 uvec4
#endif

// 80-byte std140/std430 compatible wind grid header
struct WindGridHeader {
    wind_vec4 originCellSize;   // xy = current snapped min XZ (m), zw = previous snapped min XZ (m)
    wind_vec4 cellAndAmbient;   // x = cellSize (m), y = ambientVx, z = ambientVz, w = gustAmplitude
    wind_vec4 simParams;        // x = simTimeSec, y = dtSec, z = damping, w = maxSpeed
    wind_vec4 gustParams;       // x = gustFrequency, y = gustWavelength, z = peakDecayRate, w = reserved
    wind_uvec4 gridMeta;        // x = gridDim, y = emitterCount, z = stepIndex, w = resetFlag
};

// 32-byte wind emitter record (point blast / directional wake / fan)
struct WindEmitterGPU {
    wind_vec4 posRadius;        // xyz = world position (m), w = radius (m)
    wind_vec4 dirStrength;      // x = dirX, y = radialStrength (m/s), z = dirZ, w = phaseOrFreq
};

// 592-byte UBO payload (80B header + 16 * 32B emitters)
struct WindParamsUBO {
    WindGridHeader header;
    WindEmitterGPU emitters[WIND_MAX_EMITTERS];
};

// 16-byte per-cell wind state
struct WindCellGPU {
    wind_vec4 state;            // xy = XZ velocity (m/s), z = filtered peak speed |v| (m/s), w = turbulence
};

#ifdef __cplusplus
static_assert(sizeof(WindGridHeader) == 80, "WindGridHeader must be 80 bytes");
static_assert(sizeof(WindEmitterGPU) == 32, "WindEmitterGPU must be 32 bytes");
static_assert(sizeof(WindParamsUBO) == 592, "WindParamsUBO must be 592 bytes");
static_assert(sizeof(WindCellGPU) == 16, "WindCellGPU must be 16 bytes");
} // namespace pathways
#endif

#endif // WIND_GRID_SHARED_GLSL
