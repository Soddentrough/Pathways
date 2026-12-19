#pragma once

#include "scene/DynamicSceneRegistry.hpp"
#include "scene/SceneHandles.hpp"
#include "streaming/TetCageAsset.hpp"
#include "rt/WindSimulationPipeline.hpp"
#include "vulkan/Buffer.hpp"

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

struct TetCageInstanceParams {
    float stiffness = 0.08f;        // crown bend compliance (m / (m/s))
    float swayDampLowPx = 0.35f;    // below this projected sway (px) -> exact identity
    float swayDampHighPx = 1.50f;   // above this projected sway (px) -> full wind response
    float minDetRatio = 0.20f;      // singular volume guard threshold (detCur / restDet)
};

struct TetCageDispatchParams {
    glm::vec3 cameraPos{0.0f};
    float projScale = 600.0f;       // 0.5 * viewportHeight / tan(fovY / 2)
    uint32_t frameIndex = 0u;
    float dt = 1.0f / 60.0f;
    float windScale = 1.0f;
    float maxLeanAngleRad = 0.45f;
    uint32_t tlasSlotOffset = 0u;
    bool emitInstanceGpu = true;
};

// -----------------------------------------------------------------------------
// TetCageRuntimePipeline (WP-1E)
// -----------------------------------------------------------------------------
// Zero-idle-cost 2-pass GPU wind deformation & TLAS instance emission runtime
// for Hierarchical AMD Tetrahedral Cages:
//   Pass 1 (tet_cage_deform.comp):
//     Samples the active 2D wind grid, applies height-squared crown bending +
//     screen-space sway damping + singular determinant guard, and outputs 3x4
//     world-space affine transforms per tet.
//   Pass 2 (tet_cage_emit_instances.comp):
//     Uses Wave32 subgroup compaction to emit VkAccelerationStructureInstanceKHR
//     entries and optionally patch InstanceGPU transforms (with M_{t-1} -> M_t).
// -----------------------------------------------------------------------------
class TetCageRuntimePipeline {
public:
    TetCageRuntimePipeline(
        VkDevice device,
        VmaAllocator allocator,
        DynamicSceneRegistry* registry = nullptr,
        bool hasSubgroupSizeControl = true,
        VkPipelineCache pipelineCache = VK_NULL_HANDLE);
    ~TetCageRuntimePipeline();

    TetCageRuntimePipeline(const TetCageRuntimePipeline&) = delete;
    TetCageRuntimePipeline& operator=(const TetCageRuntimePipeline&) = delete;

    void createPipelines(
        const std::vector<char>& deformSpv,
        const std::vector<char>& emitSpv);

    // Registers a cooked TetCageAsset, creating static compacted BLASes per non-empty tet
    // when a DynamicSceneRegistry is attached. Returns assetId.
    uint32_t registerAsset(const TetCageAsset& asset, MaterialHandle material = {});

    // Spawns an instance of a registered TetCageAsset. Returns instanceId.
    uint32_t spawnInstance(
        uint32_t assetId,
        const glm::mat4& worldTransform,
        const TetCageInstanceParams& params = {});

    // Allocates and uploads GPU buffers for all spawned cage instances & tets.
    // No-op if no instances have been spawned (zero idle VRAM).
    void finalizeBatch();

    // Dispatches Pass 1 (deform) + Pass 2 (emit TLAS instances & InstanceGPU).
    void recordDeformAndEmit(
        VkCommandBuffer cmd,
        const WindSimulationPipeline& wind,
        const TetCageDispatchParams& params,
        Buffer* instanceGpuBuffer = nullptr,
        uint32_t windFrameSlot = 0u);

    // Builds (or rebuilds) an internal TLAS over the emitted VkAccelerationStructureInstanceKHR
    // buffer for standalone verification or isolated tracing.
    void recordBuildDynamicTlas(VkCommandBuffer cmd);

    void destroyResources();

    [[nodiscard]] bool isAllocated() const noexcept { return m_allocated; }
    [[nodiscard]] VkDeviceSize getAllocatedGpuBytes() const noexcept;
    [[nodiscard]] uint32_t getAssetCount() const noexcept { return static_cast<uint32_t>(m_assets.size()); }
    [[nodiscard]] uint32_t getInstanceCount() const noexcept { return m_instanceCount; }
    [[nodiscard]] uint32_t getTetCount() const noexcept { return m_tetCount; }
    [[nodiscard]] VkAccelerationStructureKHR getTlas() const noexcept { return m_tlas; }
    [[nodiscard]] Buffer* getTetsBuffer() const noexcept { return m_tetsBuffer.get(); }
    [[nodiscard]] Buffer* getTlasInstancesBuffer() const noexcept { return m_tlasInstancesBuffer.get(); }
    [[nodiscard]] Buffer* getCountersBuffer() const noexcept { return m_countersBuffer.get(); }

private:
    struct RegisteredTetMeta {
        glm::vec3 v0Rest{0.0f};
        glm::mat3 invRestBasis{1.0f};
        float restDet = 0.0f;
        glm::vec3 centroid{0.0f};
        MeshHandle meshHandle{};
        VkDeviceAddress blasAddress = 0;
    };

    struct RegisteredAsset {
        uint32_t gridDimX = 1u;
        uint32_t gridDimZ = 1u;
        float radius = 1.0f;
        MaterialHandle material{};
        std::vector<RegisteredTetMeta> tets;
    };

    VkShaderModule createShaderModule(const std::vector<char>& code) const;
    VkPipeline createComputePipeline(VkShaderModule mod, VkPipelineLayout layout) const;
    void loadAsProcAddrs();

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    DynamicSceneRegistry* m_registry = nullptr;
    bool m_hasSubgroupSizeControl = true;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;

    VkDescriptorPool m_descPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_deformDescLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout m_emitDescLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_deformPipelineLayout = VK_NULL_HANDLE;
    VkPipelineLayout m_emitPipelineLayout = VK_NULL_HANDLE;
    VkPipeline m_deformPipeline = VK_NULL_HANDLE;
    VkPipeline m_emitPipeline = VK_NULL_HANDLE;
    VkDescriptorSet m_deformDescSet = VK_NULL_HANDLE;
    VkDescriptorSet m_emitDescSet = VK_NULL_HANDLE;

    std::vector<RegisteredAsset> m_assets;
    std::vector<uint8_t> m_cpuInstances; // raw TetCageInstanceGPU bytes
    std::vector<uint8_t> m_cpuTets;      // raw TetCageTetGPU bytes
    uint32_t m_instanceCount = 0u;
    uint32_t m_tetCount = 0u;
    bool m_dirtyUpload = false;
    bool m_allocated = false;

    std::unique_ptr<Buffer> m_instancesBuffer;
    std::unique_ptr<Buffer> m_tetsBuffer;
    std::unique_ptr<Buffer> m_tlasInstancesBuffer;
    std::unique_ptr<Buffer> m_countersBuffer;
    std::unique_ptr<Buffer> m_dummyInstanceGpuBuffer;

    // Optional standalone TLAS resources
    VkAccelerationStructureKHR m_tlas = VK_NULL_HANDLE;
    std::unique_ptr<Buffer> m_tlasBuffer;
    std::unique_ptr<Buffer> m_tlasScratchBuffer;
    uint32_t m_tlasCapacity = 0u;

    PFN_vkGetAccelerationStructureBuildSizesKHR pfn_vkGetAccelerationStructureBuildSizesKHR = nullptr;
    PFN_vkCreateAccelerationStructureKHR pfn_vkCreateAccelerationStructureKHR = nullptr;
    PFN_vkDestroyAccelerationStructureKHR pfn_vkDestroyAccelerationStructureKHR = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR pfn_vkCmdBuildAccelerationStructuresKHR = nullptr;
};

} // namespace pathways
