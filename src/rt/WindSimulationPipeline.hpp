#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "vulkan/Buffer.hpp"
#include "../../shaders/compute/wind_grid_shared.glsl"

#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

struct WindStepParams {
    glm::vec3 cameraPos{0.0f};
    float simTimeSec = 0.0f;
    float dtSec = 1.0f / 60.0f;
    glm::vec2 ambientWindXZ{3.5f, 1.0f};
    float gustAmplitude = 1.5f;
    float gustFrequency = 0.35f;
    float gustWavelength = 48.0f;
    float cellSize = WIND_DEFAULT_CELL_SIZE;
    float damping = 1.2f;
    float maxSpeed = 30.0f;
    float peakDecayRate = 0.6f;
    bool forceReset = false;
    std::vector<WindEmitterGPU> emitters;
};

struct WindTimingMetrics {
    uint32_t updates = 0u;
    double meanMs = 0.0;
    double maxMs = 0.0;
};

/// Opt-in, zero-idle-cost 2D GPU wind-velocity solver.
/// Allocates 0 bytes of GPU memory until the first recordStep() call.
class WindSimulationPipeline {
public:
    static constexpr VkDeviceSize GRID_BUFFER_BYTES =
        static_cast<VkDeviceSize>(WIND_GRID_TOTAL_CELLS) * sizeof(WindCellGPU);

    WindSimulationPipeline(VkDevice device,
                           VmaAllocator allocator,
                           bool hasSubgroupSizeControl,
                           VkPipelineCache pipelineCache = VK_NULL_HANDLE);
    ~WindSimulationPipeline();

    WindSimulationPipeline(const WindSimulationPipeline&) = delete;
    WindSimulationPipeline& operator=(const WindSimulationPipeline&) = delete;

    void createPipeline(const std::vector<char>& compCode);

    void recordStep(VkCommandBuffer cmd, uint32_t frameSlot, const WindStepParams& params);

    [[nodiscard]] Buffer* getCurrentGridBuffer() const noexcept {
        return m_gridBuffers[m_currentGridIdx].get();
    }
    [[nodiscard]] Buffer* getCurrentParamsUbo(uint32_t frameSlot = 0u) const noexcept {
        return m_paramsUbos[frameSlot % 2u].get();
    }
    [[nodiscard]] VkDeviceSize getAllocatedVramBytes() const noexcept;
    [[nodiscard]] const WindGridHeader& getLastHeader() const noexcept { return m_lastHeader; }
    [[nodiscard]] VkPipeline getPipeline() const noexcept { return m_pipeline; }

    void setTimestampPeriod(float nsPerTick) noexcept { m_timestampPeriodNs = nsPerTick; }
    void collectTimestampsForSlot(uint32_t frameSlot, bool recordSample = true);
    void resetTimingStats();
    [[nodiscard]] WindTimingMetrics getTimingMetrics() const;

private:
    void ensureAllocated();
    void destroyResources();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    bool m_hasSubgroupSizeControl = false;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    // [frameSlot][writePingPongIdx]
    std::array<std::array<VkDescriptorSet, 2>, 2> m_descSets{};
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;

    std::array<std::unique_ptr<Buffer>, 2> m_gridBuffers{};
    std::array<std::unique_ptr<Buffer>, 2> m_paramsUbos{};
    bool m_allocated = false;
    uint32_t m_currentGridIdx = 0u;
    uint32_t m_stepIndex = 0u;
    glm::vec2 m_prevOriginXZ{0.0f};
    WindGridHeader m_lastHeader{};

    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriodNs = 1.0f;
    std::array<bool, 2> m_slotHasTimestamps{ false, false };
    std::vector<double> m_samplesMs{};
};

} // namespace pathways
