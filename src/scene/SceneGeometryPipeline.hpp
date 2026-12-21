#pragma once

#include "scene/ProceduralScene.hpp"
#include "scene/Material.hpp"
#include "core/Config.hpp"
#include "vulkan/Buffer.hpp"
#include <vulkan/vulkan.h>
#include "vk_mem_alloc.h"

#include <vector>
#include <cstdint>
#include <memory>

namespace pathways {

class TransferManager;

class SceneGeometryPipeline {
public:
    SceneGeometryPipeline(VkDevice device, VkQueue queue, VmaAllocator allocator, VkCommandPool commandPool,
                          TransferManager* transferManager = nullptr);
    ~SceneGeometryPipeline() = default;

    SceneGeometryPipeline(const SceneGeometryPipeline&) = delete;
    SceneGeometryPipeline& operator=(const SceneGeometryPipeline&) = delete;

    /// Clusters static prototype instances in scene into spatial Macro-BLASes to reduce TLAS instance count,
    /// keeping dynamic/animated instances unmerged with remapped indices.
    static void clusterInstancesToMacroBlas(SceneData& scene, const Config& config);

    /// Partitions scene triangles into opaque and non-opaque ranges for two-level ray traversal / any-hit bypassing.
    /// When splitAlphaClusters is true (--alpha-far-stochastic), legacy alpha geometry is partitioned into localized
    /// 3D spatial BLAS clusters for GPU distance-based stochastic FORCE_OPAQUE promotion.
    static void partitionSceneGeometry(SceneData& sceneData, uint32_t& outNumOpaqueTriangles, bool splitAlphaClusters = false);

    /// Checks if any material in the scene possesses non-opaque properties (transmission, dielectrics, alpha mask / alpha shadow).
    static void updateSceneTransparency(const std::vector<MaterialGPU>& materials, bool& outHasNonOpaque, bool& outHasAlphaMask);
    static void updateSceneTransparency(const std::vector<MaterialGPU>& materials, bool& outHasNonOpaque, bool& outHasAlphaMask, bool& outHasAlphaShadow);

    /// Uploads arbitrary host data into a device-local Vulkan buffer in bounded 64 MB chunks using a staging buffer.
    void uploadToDeviceBuffer(Buffer& dstBuffer, const void* srcData, VkDeviceSize dataSize);

    /// Generates sequential 32-bit triangle indices (0,1,2, 3,4,5...) in 1M triangle chunks and uploads to device buffer.
    void uploadIndexBuffer(Buffer& dstBuffer, uint32_t triangleCount);

private:
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    TransferManager* m_transferManager = nullptr;
};

} // namespace pathways
