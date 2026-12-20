#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "vulkan/Buffer.hpp"
#include "../../shaders/compute/spatial_light_grid_shared.glsl"

#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

struct SpatialLightGridMetrics {
    uint32_t updates = 0;
    uint32_t activeLights = 0;
    uint32_t globalLights = 0;
    uint32_t totalBinnedEntries = 0;
    uint32_t maxCellOccupancy = 0;
    uint32_t overflowCount = 0;
    double buildMeanMs = 0.0;
    double buildP95Ms = 0.0;
    double buildMaxMs = 0.0;
};

/// Builds a camera-centered 3D Spatial Light Grid on the GPU in < 0.05 ms
/// for O(1) NEE light sampling in large open-world scenes (zero ReSTIR/LightTree).
class SpatialLightGridPipeline {
public:
    static constexpr VkDeviceSize GRID_BUFFER_BYTES =
        sizeof(SpatialLightGridHeader) +
        static_cast<VkDeviceSize>(SLG_TOTAL_CELLS) * sizeof(SpatialLightGridCell);
    static constexpr VkDeviceSize CASCADE_BUFFER_BYTES =
        static_cast<VkDeviceSize>(SLG_CASCADE_TOTAL_CELLS) * sizeof(SpatialLightGridCell);
    static constexpr VkDeviceSize VIS_FEEDBACK_BUFFER_BYTES =
        static_cast<VkDeviceSize>(SLG_CASCADE_TOTAL_CELLS) *
        static_cast<VkDeviceSize>(SLG_MAX_LIGHTS_PER_CELL) *
        sizeof(SpatialLightVisFeedbackEntry);

    SpatialLightGridPipeline(VkDevice device, VmaAllocator allocator,
                             bool hasSubgroupSizeControl,
                             VkPipelineCache pipelineCache = VK_NULL_HANDLE);
    ~SpatialLightGridPipeline();

    SpatialLightGridPipeline(const SpatialLightGridPipeline&) = delete;
    SpatialLightGridPipeline& operator=(const SpatialLightGridPipeline&) = delete;

    void createPipeline(const std::vector<char>& compCode);

    void recordBuild(VkCommandBuffer cmd,
                     uint32_t frameSlot,
                     Buffer* lightsBuffer,
                     uint32_t numLights,
                     const glm::vec3& cameraPos,
                     float cellSize = SLG_DEFAULT_CELL_SIZE,
                     bool enableCascades = true,
                     float cascadeBaseCellSize = SLG_CASCADE_BASE_CELL_SIZE);

    void setTimestampPeriod(float nsPerTick) noexcept { m_timestampPeriodNs = nsPerTick; }
    void collectTimestampsForSlot(uint32_t frameSlot, bool recordSample = true);
    void resetTimingStats();
    [[nodiscard]] SpatialLightGridMetrics getTimingMetrics() const;

    [[nodiscard]] Buffer* getGridBuffer(uint32_t frameSlot) const noexcept {
        return m_gridBuffers[frameSlot % 2u].get();
    }
    [[nodiscard]] Buffer* getCascadeBuffer(uint32_t frameSlot) const noexcept {
        return m_cascadeBuffers[frameSlot % 2u].get();
    }
    [[nodiscard]] Buffer* getVisibilityFeedbackBuffer(uint32_t frameSlot) const noexcept {
        return m_visFeedbackBuffers[frameSlot % 2u].get();
    }
    [[nodiscard]] VkPipeline getPipeline() const noexcept { return m_pipeline; }

private:
    void destroyResources();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    bool m_hasSubgroupSizeControl = false;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> m_descSets{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_pipeline = VK_NULL_HANDLE;

    std::array<std::unique_ptr<Buffer>, 2> m_gridBuffers{};
    std::array<std::unique_ptr<Buffer>, 2> m_cascadeBuffers{};
    std::array<std::unique_ptr<Buffer>, 2> m_visFeedbackBuffers{};
    std::array<std::unique_ptr<Buffer>, 2> m_headerReadback{};
    std::array<bool, 2> m_visFeedbackNeedsClear{ true, true };
    std::array<VkBuffer, 2> m_boundLightsBuf{ VK_NULL_HANDLE, VK_NULL_HANDLE };
    std::array<VkDeviceSize, 2> m_boundLightsSize{ 0ull, 0ull };

    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriodNs = 1.0f;
    std::array<bool, 2> m_slotHasTimestamps{ false, false };
    std::array<bool, 2> m_slotHasHeaderReadback{ false, false };

    uint32_t m_updateCount = 0u;
    SpatialLightGridHeader m_lastHeader{};
    std::vector<double> m_buildSamplesMs{};
};

} // namespace pathways
