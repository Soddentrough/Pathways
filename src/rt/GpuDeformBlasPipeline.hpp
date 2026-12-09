#pragma once

#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"
#include "vulkan/Buffer.hpp"
#include "vulkan/TransferManager.hpp"
#include "rt/AccelerationStructure.hpp"
#include "scene/DynamicSceneRegistry.hpp"
#include "../../shaders/compute/deform_mesh_shared.glsl"

#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

struct DeformBlasTimingMetrics {
    uint32_t updates = 0u;
    uint32_t meshCount = 0u;
    uint32_t totalVertices = 0u;
    uint32_t totalTriangles = 0u;
    uint32_t refitCount = 0u;
    uint32_t rebuildCount = 0u;
    double scratchKb = 0.0;
    double deformMeanMs = 0.0;
    double deformP95Ms = 0.0;
    double deformMaxMs = 0.0;
    double blasRefitMeanMs = 0.0;
    double blasRefitP95Ms = 0.0;
    double blasRefitMaxMs = 0.0;
    double totalMeanMs = 0.0;
    double totalP95Ms = 0.0;
    double totalMaxMs = 0.0;
};

struct DeformMeshRegistration {
    MeshHandle mesh{};
    std::vector<glm::vec4> restPositions;
    uint32_t deformMode = 0u;
    float phaseOffset = 0.0f;
    float amplitude = 0.5f;
    float frequency = 2.0f;
};

/// Batched GPU compute mesh deformation (positions + octahedral normals) paired with a single
/// batched vkCmdBuildAccelerationStructuresKHR (ALLOW_UPDATE refit or periodic rebuild) across
/// many independent DynamicUpdatable BLASes in one shared 256B-aligned scratch allocation.
class GpuDeformBlasPipeline {
public:
    GpuDeformBlasPipeline(VkDevice device,
                          VmaAllocator allocator,
                          VkPipelineCache pipelineCache = VK_NULL_HANDLE);
    ~GpuDeformBlasPipeline();

    GpuDeformBlasPipeline(const GpuDeformBlasPipeline&) = delete;
    GpuDeformBlasPipeline& operator=(const GpuDeformBlasPipeline&) = delete;

    void createPipelines(const std::vector<char>& vertexSpv, const std::vector<char>& normalSpv);

    bool registerMesh(DynamicSceneRegistry& registry,
                      MeshHandle mesh,
                      const std::vector<glm::vec4>& restPositions,
                      uint32_t deformMode,
                      float phaseOffset,
                      float amplitude,
                      float frequency);
    bool registerMesh(DynamicSceneRegistry& registry, const DeformMeshRegistration& reg);

    void finalizeBatch(TransferManager* transfer, AccelerationStructureManager* asManager);

    void recordDeformAndRefit(VkCommandBuffer cmd,
                              uint32_t frameSlot,
                              AccelerationStructureManager* asManager,
                              float simTimeSec,
                              bool forceFullRebuild = false);

    void setTimestampPeriod(float nsPerTick) noexcept { m_timestampPeriodNs = nsPerTick; }
    void setRebuildCadence(uint32_t cadence) noexcept { m_rebuildCadence = cadence; }
    void collectTimestampsForSlot(uint32_t frameSlot, bool recordSample = true);
    void resetTimingStats();
    [[nodiscard]] DeformBlasTimingMetrics getTimingMetrics() const;

    [[nodiscard]] uint32_t getMeshCount() const noexcept { return static_cast<uint32_t>(m_jobs.size()); }
    [[nodiscard]] uint32_t getTotalVertices() const noexcept { return m_totalVertices; }
    [[nodiscard]] uint32_t getTotalTriangles() const noexcept { return m_totalTriangles; }
    [[nodiscard]] bool isFinalized() const noexcept { return m_finalized; }

    void clear();

private:
    void destroyPipelines();
    VkPipeline createComputePipeline(const std::vector<char>& code);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    VkDescriptorSetLayout m_descLayout = VK_NULL_HANDLE;
    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSet m_descSet = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_vertexPipeline = VK_NULL_HANDLE;
    VkPipeline m_normalPipeline = VK_NULL_HANDLE;

    std::vector<glm::vec4> m_stagedRestPositions;
    std::vector<DeformMeshJobGPU> m_jobs;
    std::vector<AccelerationStructureManager::BlasBatchUpdateEntry> m_batchEntries;
    uint32_t m_totalVertices = 0u;
    uint32_t m_totalTriangles = 0u;
    bool m_finalized = false;

    std::unique_ptr<Buffer> m_restPositionsBuffer;
    std::unique_ptr<Buffer> m_jobsBuffer;
    std::unique_ptr<Buffer> m_sharedScratchBuffer;

    VkQueryPool m_queryPool = VK_NULL_HANDLE;
    float m_timestampPeriodNs = 1.0f;
    std::array<bool, 2> m_slotHasTimestamps{ false, false };

    uint32_t m_rebuildCadence = 0u;
    uint32_t m_dispatchCount = 0u;
    uint32_t m_refitCount = 0u;
    uint32_t m_rebuildCount = 0u;
    uint32_t m_updateCount = 0u;
    std::vector<double> m_deformSamplesMs;
    std::vector<double> m_refitSamplesMs;
    std::vector<double> m_totalSamplesMs;
};

} // namespace pathways
