#pragma once

#include "scene/SceneHandles.hpp"
#include "scene/ProceduralScene.hpp"
#include "scene/Material.hpp"
#include "streaming/ClusterLodTypes.hpp"
#include "scene/Light.hpp"
#include "scene/LightTree.hpp"
#include "rt/AccelerationStructure.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Texture.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/DeletionQueue.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace pathways {

class WavefrontPipeline;
class CausticsPipeline;
class GpuTlasUpdatePipeline;

struct DynamicSceneServices {
    VkDevice device = VK_NULL_HANDLE;
    VmaAllocator allocator = VK_NULL_HANDLE;
    TransferManager* transfer = nullptr;
    TransferManager* asyncTransfer = nullptr;
    SamplerCache* samplers = nullptr;
    AccelerationStructureManager* asManager = nullptr;
    AccelerationStructureManager* asyncAsManager = nullptr;
    DeletionQueue* deletionQueue = nullptr;
    uint32_t graphicsQueueFamily = 0u;
    std::vector<uint32_t> bufferSharingQueueFamilies{};

    [[nodiscard]] TransferManager* effectiveAsyncTransfer() const noexcept {
        return asyncTransfer ? asyncTransfer : transfer;
    }
    [[nodiscard]] AccelerationStructureManager* effectiveAsyncAsManager() const noexcept {
        return asyncAsManager ? asyncAsManager : asManager;
    }
};

enum class ResidencyState : uint8_t {
    Unloaded = 0,
    Queued = 1,
    StagingDma = 2,
    BuildingBlas = 3,
    Resident = 4,
    Evicting = 5
};

struct OwnedMipSlice {
    std::vector<uint8_t> bytes;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mipLevel = 0;
};

struct StreamingBudgetConfig {
    VkDeviceSize maxUploadBytesPerFrame = 16ull * 1024ull * 1024ull;
    uint32_t maxBlasTrianglesPerFrame = 250'000u;
    uint32_t maxBlasBuildsPerFrame = 32u;
    uint32_t maxTextureUploadsPerFrame = 16u;
    VkDeviceSize softVramBudgetBytes = 0ull; // 0 = disabled
    VkDeviceSize hardVramBudgetBytes = 0ull; // 0 = falls back to softVramBudgetBytes
};

struct StreamingStats {
    uint32_t meshesQueued = 0;
    uint32_t meshesInFlight = 0;
    uint32_t meshesResident = 0;
    uint32_t texturesQueued = 0;
    uint32_t texturesInFlight = 0;
    uint32_t texturesResident = 0;
    uint32_t pendingImageAcquires = 0;
    uint64_t meshesPromotedTotal = 0;
    uint64_t meshesEvictedTotal = 0;
    uint64_t texturesPromotedTotal = 0;
    uint64_t texturesDemotedTotal = 0;
    uint64_t texturesEvictedTotal = 0;
    VkDeviceSize trackedMeshVramBytes = 0;
    VkDeviceSize trackedTextureVramBytes = 0;
    VkDeviceSize trackedTotalVramBytes = 0;
    VkDeviceSize lastFrameUploadBytes = 0;
    uint32_t lastFrameBlasTriangles = 0;
};

enum class GeometryClusterFormat : uint8_t {
    UncompressedTriangles = 0,
    DgfBlock128 = 1
};

enum class BvhDomain : uint8_t {
    DetailOnly = 0,
    ProxyOnly = 1,
    Both = 2
};

enum class ActivityClass : uint8_t {
    QuasiStatic = 0,
    ActiveDynamic = 1
};

/// Logical multi-level scene group (World -> Group -> Leaf; future MDLAS node).
/// Intentionally carries NO visibilityMask or geometryFlags: per
/// VK_AMDX_multi_level_acceleration_structure, masks/flags apply strictly to leaf instances.
struct HierarchyGroupDesc {
    HierarchyGroupHandle parentGroup{};
    glm::dmat4 worldTransform{1.0};
    glm::vec3 localBoundsCenter{0.0f};
    float localBoundsRadius = 0.0f;
    ActivityClass activityClass = ActivityClass::QuasiStatic;
    uint32_t customGroupIndex = 0u;
};

struct MeshDesc {
    std::vector<glm::vec4> positions;
    std::vector<uint32_t> indices;
    std::vector<TriangleGPU> triangles;
    BLASBuildPolicy blasPolicy = BLASBuildPolicy::StaticCompacted;
    GeometryClusterFormat clusterFormat = GeometryClusterFormat::UncompressedTriangles;
    bool isOpaque = true;
    bool deferBlasBuild = false;
};

struct InstanceDesc {
    MeshHandle mesh{};
    MaterialHandle material{};
    glm::mat4 transform{1.0f};
    uint32_t visibilityMask = 0xFFu;
    uint32_t flags = 0u;
    uint32_t materialOffsetOverride = 0u;
    uint32_t hitGroupId = 0u;
    VkGeometryInstanceFlagsKHR geometryFlags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    ClusterLodCutMetadata clusterLodMeta{};
    BvhDomain domain = BvhDomain::Both;
    ActivityClass activityClass = ActivityClass::QuasiStatic;
    HierarchyGroupHandle hierarchyGroup{};
};

struct DynamicMeshRecord {
    std::unique_ptr<Buffer> vertexBuffer;
    std::unique_ptr<Buffer> indexBuffer;
    std::unique_ptr<Buffer> shadeTriangleBuffer;
    std::unique_ptr<Buffer> updateScratchBuffer;
    std::shared_ptr<AccelerationStructure> blas;
    uint32_t vertexCount = 0;
    uint32_t indexCount = 0;
    uint32_t firstTriangle = 0;
    uint32_t triangleCount = 0;
    uint32_t numOpaqueTriangles = 0;
    BLASBuildPolicy blasPolicy = BLASBuildPolicy::StaticCompacted;
    bool isOpaque = true;
    VkDeviceAddress cachedBlasAddress = 0;
    VkDeviceAddress cachedShadeTriAddress = 0;

    ResidencyState residency = ResidencyState::Resident;
    uint64_t transferTicket = 0;
    uint64_t blasBuildTimeline = 0;
    uint64_t lastUsedFrame = 0;
    uint32_t priority = 0;
    uint32_t instanceRefCount = 0;
    bool evictable = true;
    bool pinned = false;
    VkDeviceSize vramBytes = 0;

    std::vector<glm::vec4> pendingPositions;
    std::vector<uint32_t> pendingIndices;
    std::vector<TriangleShadeGPU> pendingShadeTris;
};

struct DynamicTextureRecord {
    std::unique_ptr<Texture> texture;
    std::unique_ptr<Texture> pendingTexture;
    std::unique_ptr<Texture> lowResFallback;
    VkDescriptorImageInfo descriptorInfo{};

    ResidencyState residency = ResidencyState::Resident;
    uint64_t transferTicket = 0;
    uint64_t lastUsedFrame = 0;
    uint32_t priority = 0;
    uint32_t materialRefCount = 0;
    bool evictable = true;
    bool pinned = false;
    bool isUpgrade = false;
    bool isHighResResident = false;
    VkDeviceSize vramBytes = 0;

    uint32_t pendingWidth = 0;
    uint32_t pendingHeight = 0;
    VkFormat pendingFormat = VK_FORMAT_UNDEFINED;
    bool pendingIsHdr = false;
    bool pendingGenerateMips = false;
    std::vector<uint8_t> pendingPixels;
    std::vector<OwnedMipSlice> pendingMips;
};

struct DynamicMaterialRecord {
    MaterialGPU cpuMaterial{};
    ShadeMaterialGPU shadeMaterial{};
    uint32_t archetype = MATERIAL_ARCHETYPE_STANDARD;
    std::array<TextureHandle, 14> boundTextures{};
    uint32_t boundTextureCount = 0;
};

struct DynamicLightRecord {
    LightGPU light{};
    glm::dvec3 worldPosition{0.0};
    bool hasWorldPosition = false;
    uint32_t packedGpuIndex = 0;
};

struct DynamicInstanceRecord {
    InstanceHandle selfHandle{};
    MeshHandle mesh{};
    MaterialHandle material{};
    uint32_t tlasSlot = UINT32_MAX;
    uint32_t proxyTlasSlot = UINT32_MAX;
    uint32_t dynamicTlasSlot = UINT32_MAX;
    uint32_t meshInstanceListIndex = UINT32_MAX;
    glm::dmat4 worldTransform{1.0};
    glm::mat4 transform{1.0f};
    glm::mat4 prevTransform{1.0f};
    bool pendingPrevAdvance = false;
    uint32_t visibilityMask = 0xFFu;
    uint32_t desiredVisibilityMask = 0xFFu;
    uint32_t flags = 0u;
    uint32_t materialOffsetOverride = 0u;
    uint32_t hitGroupId = 0u;
    VkGeometryInstanceFlagsKHR geometryFlags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    ClusterLodCutMetadata clusterLodMeta{};
    BvhDomain domain = BvhDomain::Both;
    ActivityClass activityClass = ActivityClass::QuasiStatic;
    HierarchyGroupHandle hierarchyGroup{};
    uint32_t groupMemberListIndex = UINT32_MAX;
    glm::dmat4 groupLocalTransform{1.0};
};

struct DynamicHierarchyGroupRecord {
    HierarchyGroupHandle selfHandle{};
    HierarchyGroupHandle parentGroup{};
    glm::dmat4 worldTransform{1.0};
    glm::vec3 localBoundsCenter{0.0f};
    float localBoundsRadius = 0.0f;
    ActivityClass activityClass = ActivityClass::QuasiStatic;
    uint32_t customGroupIndex = 0u;
    uint32_t depth = 0u; // 0 = top group (MDLAS L1), 1 = nested group (MDLAS L2)
    std::vector<InstanceHandle> memberInstances;
};

struct StaticSceneIngestInput {
    const SceneData* sceneData = nullptr;
    const std::vector<glm::vec4>* positions = nullptr;
    const std::vector<TriangleShadeGPU>* shadeTriangles = nullptr;
    const std::vector<uint32_t>* materialArchetypes = nullptr;
    const std::vector<ShadeMaterialGPU>* shadeMaterials = nullptr;
    uint32_t numTriangles = 0;
    uint32_t numOpaqueTriangles = 0;
    bool allowTlasUpdate = false;
    AsBuildPreference blasPref = AsBuildPreference::FastTrace;
    AsBuildPreference tlasPref = AsBuildPreference::FastTrace;
};

/// Dynamic streaming scene registry with generational handles, per-mesh BDA triangle buffers,
/// bindless texture slot updates, and timeline-deferred GPU resource reclamation.
class DynamicSceneRegistry {
public:
    explicit DynamicSceneRegistry(const DynamicSceneServices& services);
    ~DynamicSceneRegistry();

    DynamicSceneRegistry(const DynamicSceneRegistry&) = delete;
    DynamicSceneRegistry& operator=(const DynamicSceneRegistry&) = delete;

    void attachWavefrontPipeline(WavefrontPipeline* pipeline) noexcept { m_wavefront = pipeline; }
    void attachCausticsPipeline(CausticsPipeline* pipeline) noexcept { m_caustics = pipeline; }
    void attachTlasUpdatePipeline(GpuTlasUpdatePipeline* tlasPipe) noexcept;
    void attachProxyTlasUpdatePipeline(GpuTlasUpdatePipeline* proxyTlasPipe) noexcept;
    void attachDynamicTlasUpdatePipeline(GpuTlasUpdatePipeline* dynamicTlasPipe) noexcept;

    // -------------------------------------------------------------------------
    // Bulk Static Scene Ingestion & Dynamic Light Table Uploads
    // -------------------------------------------------------------------------
    void ingestStaticScene(const StaticSceneIngestInput& input);
    void updateDynamicLights(SceneData& sceneData, bool immediateHostCopy = false);
    void recordDynamicLightUpload(VkCommandBuffer cmd, uint32_t frameSlot);

    // -------------------------------------------------------------------------
    // Mesh Lifecycle (per-mesh BDA triangle buffers + static/dynamic BLAS)
    // -------------------------------------------------------------------------
    MeshHandle createMesh(const MeshDesc& desc);
    MeshHandle requestMeshAsync(MeshDesc&& desc, uint32_t priority = 0u, bool evictable = true);
    [[nodiscard]] ResidencyState getMeshResidency(MeshHandle mesh) const noexcept;
    void touchMesh(MeshHandle mesh, uint64_t frame) noexcept;
    void pinMesh(MeshHandle mesh, bool pinned) noexcept;
    bool refitDynamicMesh(VkCommandBuffer cmd,
                          MeshHandle mesh,
                          const std::vector<glm::vec4>& newPositions,
                          uint64_t retireTimeline,
                          const std::vector<TriangleGPU>* optionalNewTris = nullptr);
    bool destroyMesh(MeshHandle mesh, uint64_t retireTimeline);

    // -------------------------------------------------------------------------
    // Texture Lifecycle (bindless UPDATE_AFTER_BIND slots)
    // -------------------------------------------------------------------------
    TextureHandle createTexture(uint32_t width, uint32_t height, VkFormat format,
                                const void* pixels, size_t dataSize,
                                bool isHdr = false, bool generateMips = false);
    TextureHandle createCompressedTexture(uint32_t width, uint32_t height, VkFormat format,
                                          const std::vector<MipUploadSlice>& mips);
    TextureHandle requestTextureAsync(uint32_t width, uint32_t height, VkFormat format,
                                      const void* pixels, size_t dataSize,
                                      bool isHdr = false, bool generateMips = false,
                                      uint32_t priority = 0u, bool evictable = true);
    TextureHandle requestCompressedTextureAsync(uint32_t width, uint32_t height, VkFormat format,
                                                const std::vector<MipUploadSlice>& mips,
                                                uint32_t priority = 0u, bool evictable = true);
    bool upgradeTextureAsync(TextureHandle tex, uint32_t width, uint32_t height, VkFormat format,
                             const void* pixels, size_t dataSize,
                             bool isHdr = false, bool generateMips = false,
                             uint32_t priority = 100u);
    bool upgradeCompressedTextureAsync(TextureHandle tex, uint32_t width, uint32_t height, VkFormat format,
                                       const std::vector<MipUploadSlice>& mips,
                                       uint32_t priority = 100u);
    [[nodiscard]] ResidencyState getTextureResidency(TextureHandle tex) const noexcept;
    [[nodiscard]] bool isTextureUsable(TextureHandle tex) const noexcept;
    void touchTexture(TextureHandle tex, uint64_t frame) noexcept;
    void pinTexture(TextureHandle tex, bool pinned) noexcept;
    bool demoteTextureToLowRes(TextureHandle handle, uint64_t retireTimeline);
    bool destroyTexture(TextureHandle tex, uint64_t retireTimeline);
    [[nodiscard]] uint32_t getTextureShaderId(TextureHandle tex) const noexcept;
    [[nodiscard]] const std::vector<VkDescriptorImageInfo>& getBindlessDescriptorInfos() const noexcept {
        return m_bindlessTexInfos;
    }
    [[nodiscard]] const std::vector<uint8_t>& getBindlessTexMaxMips() const noexcept {
        return m_bindlessTexMaxMips;
    }

    // -------------------------------------------------------------------------
    // Material Lifecycle
    // -------------------------------------------------------------------------
    MaterialHandle createMaterial(const MaterialGPU& mat);
    bool updateMaterial(MaterialHandle matHandle, const MaterialGPU& mat);
    bool destroyMaterial(MaterialHandle matHandle, uint64_t retireTimeline = 0);

    // -------------------------------------------------------------------------
    // Light Lifecycle (alias table + light tree, or O(1) spatial light grid)
    // -------------------------------------------------------------------------
    void setSpatialLightGridMode(bool enabled);
    [[nodiscard]] bool isSpatialLightGridMode() const noexcept { return m_spatialLightGridMode; }
    LightHandle createLight(const LightGPU& light);
    LightHandle createLightWorld(const LightGPU& light, const glm::dvec3& worldPosition);
    bool updateLight(LightHandle lightHandle, const LightGPU& light);
    bool destroyLight(LightHandle lightHandle, uint64_t retireTimeline = 0);

    // -------------------------------------------------------------------------
    // Instance Lifecycle & Floating-Origin World Rebasing
    // -------------------------------------------------------------------------
    InstanceHandle createInstance(const InstanceDesc& desc);
    InstanceHandle createInstanceWorld(const InstanceDesc& desc, const glm::dmat4& worldTransform);
    bool updateInstanceTransform(InstanceHandle inst, const glm::mat4& transform);
    bool updateInstanceWorldTransform(InstanceHandle inst, const glm::dmat4& worldTransform);
    bool updateInstanceMesh(InstanceHandle inst, MeshHandle newMesh);
    bool updateInstanceMaterial(InstanceHandle inst, MaterialHandle material);
    bool setInstanceVisibilityMask(InstanceHandle inst, uint32_t visibilityMask);
    bool setInstanceClusterLodMeta(InstanceHandle inst, const ClusterLodCutMetadata& meta);
    bool setInstanceFlags(InstanceHandle inst, uint32_t flags);
    bool destroyInstance(InstanceHandle inst, uint64_t retireTimeline = 0);

    // Logical Multi-Level Hierarchy Groups (MDLAS-ready seam; leaf-only masks/flags)
    HierarchyGroupHandle createHierarchyGroup(const HierarchyGroupDesc& desc);
    bool updateHierarchyGroupWorldTransform(HierarchyGroupHandle group, const glm::dmat4& worldTransform);
    bool setHierarchyGroupActivityClass(HierarchyGroupHandle group, ActivityClass activity);
    bool destroyHierarchyGroup(HierarchyGroupHandle group, bool destroyMemberInstances = false,
                               uint64_t retireTimeline = 0);
    [[nodiscard]] bool isAlive(HierarchyGroupHandle h) const noexcept { return m_hierarchyGroups.isAlive(h); }
    [[nodiscard]] size_t aliveHierarchyGroupCount() const noexcept { return m_hierarchyGroups.aliveCount(); }
    [[nodiscard]] const std::vector<InstanceHandle>* getHierarchyGroupMembers(HierarchyGroupHandle h) const noexcept;
    [[nodiscard]] uint32_t getHierarchyGroupDepth(HierarchyGroupHandle h) const noexcept;

    bool setInstanceActivityClass(InstanceHandle inst, ActivityClass activity);
    [[nodiscard]] ActivityClass getInstanceActivityClass(InstanceHandle inst) const noexcept;
    [[nodiscard]] HierarchyGroupHandle getInstanceHierarchyGroup(InstanceHandle inst) const noexcept;
    [[nodiscard]] uint32_t getActiveDynamicInstanceCount() const noexcept { return m_activeDynamicInstanceCount; }
    [[nodiscard]] bool hasProxyOnlyInstances() const noexcept { return m_proxyOnlyInstanceCount > 0u; }
    [[nodiscard]] float getDirectionalShadowStretch() const noexcept;
    [[nodiscard]] bool validateLeafOnlyMaskInvariant(std::string* outReason = nullptr) const;

    void setWorldOrigin(const glm::dvec3& origin);
    void advanceFramePrevTransforms();
    [[nodiscard]] glm::dvec3 getWorldOrigin() const noexcept { return m_worldOrigin; }

    // -------------------------------------------------------------------------
    // Async Budgeted Streaming, VRAM Eviction & Queue Barriers
    // -------------------------------------------------------------------------
    void setStreamingBudget(const StreamingBudgetConfig& budget) noexcept { m_budget = budget; }
    [[nodiscard]] const StreamingBudgetConfig& getStreamingBudget() const noexcept { return m_budget; }
    [[nodiscard]] const StreamingStats& getStreamingStats() const noexcept { return m_streamingStats; }
    void recordExternalEviction(uint64_t meshesEvicted, uint64_t texturesEvicted) noexcept {
        m_streamingStats.meshesEvictedTotal += meshesEvicted;
        m_streamingStats.texturesEvictedTotal += texturesEvicted;
    }
    [[nodiscard]] VkDeviceSize getTrackedStreamingVramBytes() const noexcept {
        return m_trackedMeshVramBytes + m_trackedTextureVramBytes;
    }

    void tickStreaming(uint64_t completedTimeline, uint64_t currentTimeline);
    void recordStreamingBarriers(VkCommandBuffer graphicsCmd, uint64_t currentTimeline);

    // -------------------------------------------------------------------------
    // Frame Sync & GPU Upload / AS Dispatch
    // -------------------------------------------------------------------------
    void pollAsyncUpdates(uint64_t currentTimeline);
    /// Uploads dirty GPU tables. Returns true if any backing VkBuffer pointer/size changed (descriptor rebind needed).
    bool flushUploads(uint64_t currentTimeline);
    void recordTlasUpdate(VkCommandBuffer cmd, uint32_t frameSlot, uint64_t currentTimeline,
                          const GpuLodCutParams* lodCut = nullptr);

    // -------------------------------------------------------------------------
    // Handle Queries & GPU Buffer Accessors
    // -------------------------------------------------------------------------
    [[nodiscard]] bool isAlive(MeshHandle h) const noexcept { return m_meshes.isAlive(h); }
    [[nodiscard]] bool isAlive(TextureHandle h) const noexcept { return m_textures.isAlive(h); }
    [[nodiscard]] bool isAlive(MaterialHandle h) const noexcept { return m_materials.isAlive(h); }
    [[nodiscard]] bool isAlive(LightHandle h) const noexcept { return m_lights.isAlive(h); }
    [[nodiscard]] bool isAlive(InstanceHandle h) const noexcept { return m_instances.isAlive(h); }

    [[nodiscard]] size_t aliveMeshCount() const noexcept { return m_meshes.aliveCount(); }
    [[nodiscard]] size_t aliveTextureCount() const noexcept { return m_textures.aliveCount(); }
    [[nodiscard]] size_t aliveMaterialCount() const noexcept { return m_materials.aliveCount(); }
    [[nodiscard]] size_t aliveLightCount() const noexcept { return m_lights.aliveCount(); }
    [[nodiscard]] size_t aliveInstanceCount() const noexcept { return m_instances.aliveCount(); }

    [[nodiscard]] VkDeviceAddress getMeshShadeTriangleAddress(MeshHandle h) const noexcept;
    [[nodiscard]] VkDeviceAddress getMeshBlasAddress(MeshHandle h) const noexcept;
    [[nodiscard]] VkDeviceAddress getMeshVertexBufferAddress(MeshHandle h) const noexcept;
    [[nodiscard]] VkDeviceAddress getMeshIndexBufferAddress(MeshHandle h) const noexcept;
    [[nodiscard]] AccelerationStructure* getMeshBlas(MeshHandle h) const noexcept;
    [[nodiscard]] uint32_t getMeshVertexCount(MeshHandle h) const noexcept;
    [[nodiscard]] uint32_t getMeshTriangleCount(MeshHandle h) const noexcept;
    [[nodiscard]] bool isMeshOpaque(MeshHandle h) const noexcept;
    [[nodiscard]] uint32_t getInstanceTlasSlot(InstanceHandle h) const noexcept;
    [[nodiscard]] uint32_t getInstanceProxyTlasSlot(InstanceHandle h) const noexcept;
    [[nodiscard]] uint32_t getProxyTlasInstanceCount() const noexcept;
    [[nodiscard]] uint32_t getInstanceDynamicTlasSlot(InstanceHandle h) const noexcept;
    [[nodiscard]] uint32_t getDynamicTlasInstanceCount() const noexcept;

    [[nodiscard]] Buffer* getDummyTriangleBuffer() const noexcept { return m_dummySsbo.get(); }
    [[nodiscard]] Buffer* getTriangleBuffer() const noexcept {
        return m_staticShadeTriangleBuffer ? m_staticShadeTriangleBuffer.get() : m_dummySsbo.get();
    }
    [[nodiscard]] Buffer* getMaterialBuffer() const noexcept { return m_materialBuffer ? m_materialBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] Buffer* getShadeMaterialBuffer() const noexcept { return m_shadeMaterialBuffer ? m_shadeMaterialBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] Buffer* getMaterialArchetypeBuffer() const noexcept { return m_materialArchetypeBuffer ? m_materialArchetypeBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] Buffer* getLightBuffer() const noexcept { return m_lightBuffer ? m_lightBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] Buffer* getLightTreeBuffer() const noexcept { return m_lightTreeBuffer ? m_lightTreeBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] bool hasDynamicLightUpdate() const noexcept { return m_dynamicLightsDirty; }
    [[nodiscard]] const std::vector<LightGPU>& getCpuDynamicLights() const noexcept { return m_cpuDynamicLights; }
    [[nodiscard]] const std::vector<LightTreeNodeGPU>& getCpuDynamicLightTree() const noexcept { return m_cpuDynamicLightTree; }
    [[nodiscard]] const std::vector<LightGPU>& getPackedLights() const noexcept { return m_packedLights; }
    [[nodiscard]] uint64_t getLightTreeRebuildCount() const noexcept { return m_lightTreeRebuildCount; }
    [[nodiscard]] Buffer* getInstanceBuffer() const noexcept { return m_instanceBuffer ? m_instanceBuffer.get() : m_dummySsbo.get(); }
    [[nodiscard]] const std::vector<InstanceGPU>& getGpuInstances() const noexcept { return m_gpuInstances; }
    [[nodiscard]] AccelerationStructure* getTlas() const noexcept { return m_tlas.get(); }
    [[nodiscard]] VkAccelerationStructureKHR getTlasHandle() const noexcept { return m_tlas ? m_tlas->getHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] AccelerationStructure* getProxyTlas() const noexcept { return m_proxyTlas.get(); }
    [[nodiscard]] VkAccelerationStructureKHR getProxyTlasHandle() const noexcept { return m_proxyTlas ? m_proxyTlas->getHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] AccelerationStructure* getDynamicTlas() const noexcept { return m_dynamicTlas.get(); }
    [[nodiscard]] VkAccelerationStructureKHR getDynamicTlasHandle() const noexcept { return m_dynamicTlas ? m_dynamicTlas->getHandle() : VK_NULL_HANDLE; }
    [[nodiscard]] const Texture* getDummyWhiteTexture() const noexcept { return m_dummyWhiteTexture.get(); }

    [[nodiscard]] uint32_t getMaterialSlotCount() const noexcept { return m_materials.slotCapacity(); }
    [[nodiscard]] uint32_t getActiveLightCount() const noexcept { return static_cast<uint32_t>(m_packedLights.size()); }
    [[nodiscard]] bool hasLightTree() const noexcept { return !m_packedLightTree.empty(); }
    [[nodiscard]] uint32_t getInstanceSlotCount() const noexcept { return m_instances.slotCapacity(); }
    [[nodiscard]] uint32_t getTotalTriangleCount() const noexcept { return m_totalTriangleCount; }
    [[nodiscard]] uint32_t getTotalOpaqueTriangleCount() const noexcept { return m_totalOpaqueTriangleCount; }
    [[nodiscard]] bool hasAlphaFarStochasticClusters() const noexcept { return m_hasAlphaFarStochasticClusters; }

private:
    struct PendingImageAcquire {
        TextureHandle handle{};
        uint32_t srcQueueFamily = VK_QUEUE_FAMILY_IGNORED;
    };

    bool ensureStorageBufferCapacity(std::unique_ptr<Buffer>& buf, VkDeviceSize requiredBytes,
                                     uint64_t retireTimeline, bool& outReallocated);
    void deferBufferRetirement(std::unique_ptr<Buffer> buf, uint64_t retireTimeline);
    void deferTextureRetirement(std::unique_ptr<Texture> tex, uint64_t retireTimeline);
    void pushTextureSlotToPipelines(uint32_t slotIndex, const VkDescriptorImageInfo& info, uint8_t maxMip = 0u);
    void refreshInstanceGpuSlot(uint32_t instIndex);
    void rebuildPackedLights();
    glm::mat4 computeRelativeTransform(const glm::dmat4& worldTransform) const noexcept;
    void propagateBlasAddressUpdates();
    void finalizeTexturePromotion(TextureHandle handle, DynamicTextureRecord& rec, uint64_t currentTimeline);
    void enforceVramBudget(uint64_t currentTimeline);
    void updateStreamingStats();
    void setMeshVramBytes(DynamicMeshRecord& rec, VkDeviceSize newBytes) noexcept;
    void setTextureVramBytes(DynamicTextureRecord& rec, VkDeviceSize newBytes) noexcept;
    void attachInstanceToMesh(MeshHandle mesh, InstanceHandle inst);
    void detachInstanceFromMesh(MeshHandle mesh, InstanceHandle inst, uint32_t hintListIdx = UINT32_MAX) noexcept;
    void attachInstanceToGroup(HierarchyGroupHandle group, InstanceHandle inst);
    void detachInstanceFromGroup(HierarchyGroupHandle group, InstanceHandle inst, uint32_t hintListIdx = UINT32_MAX) noexcept;
    bool applyInstanceWorldTransform(InstanceHandle inst, DynamicInstanceRecord& rec,
                                     const glm::dmat4& worldTransform, bool refreshGroupLocal);
    void attachMaterialTextures(DynamicMaterialRecord& rec);
    void detachMaterialTextures(DynamicMaterialRecord& rec) noexcept;
    void markInstanceGpuSlotDirty(uint32_t instIndex) noexcept;
    void markLightGpuSlotDirty(uint32_t lightIndex) noexcept;
    void insertPackedLightRecord(LightHandle handle, DynamicLightRecord& rec);
    void uploadBufferChunked(Buffer& dst, const void* data, VkDeviceSize size,
                             VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

    DynamicSceneServices m_services{};
    WavefrontPipeline* m_wavefront = nullptr;
    CausticsPipeline* m_caustics = nullptr;
    GpuTlasUpdatePipeline* m_tlasUpdate = nullptr;
    GpuTlasUpdatePipeline* m_proxyTlasUpdate = nullptr;
    GpuTlasUpdatePipeline* m_dynamicTlasUpdate = nullptr;

    std::unique_ptr<Buffer> m_dummySsbo;
    std::unique_ptr<Texture> m_dummyWhiteTexture;

    SlotTable<MeshHandle, DynamicMeshRecord> m_meshes;
    SlotTable<TextureHandle, DynamicTextureRecord> m_textures;
    SlotTable<MaterialHandle, DynamicMaterialRecord> m_materials;
    SlotTable<LightHandle, DynamicLightRecord> m_lights;
    SlotTable<InstanceHandle, DynamicInstanceRecord> m_instances;
    SlotTable<HierarchyGroupHandle, DynamicHierarchyGroupRecord> m_hierarchyGroups;
    uint32_t m_activeDynamicInstanceCount = 0u;
    uint32_t m_proxyOnlyInstanceCount = 0u;

    // Bindless texture descriptor array mirror (0-based, matching sceneTextures[texId - 1])
    std::vector<VkDescriptorImageInfo> m_bindlessTexInfos;
    std::vector<uint8_t> m_bindlessTexMaxMips;

    // Host mirrors matching slot indices / packed light buffers
    std::vector<MaterialGPU> m_gpuMaterials;
    std::vector<ShadeMaterialGPU> m_gpuShadeMaterials;
    std::vector<uint32_t> m_gpuMaterialArchetypes;
    std::vector<LightGPU> m_packedLights;
    std::vector<LightHandle> m_packedLightOwners;
    std::vector<LightTreeNodeGPU> m_packedLightTree;
    std::vector<InstanceGPU> m_gpuInstances;
    std::vector<uint32_t> m_freeFallbackTlasSlots;
    std::vector<ASInstanceInput> m_fallbackTlasInputs;

    std::unique_ptr<Buffer> m_staticShadeTriangleBuffer;
    std::unique_ptr<Buffer> m_materialBuffer;
    std::unique_ptr<Buffer> m_shadeMaterialBuffer;
    std::unique_ptr<Buffer> m_materialArchetypeBuffer;
    std::unique_ptr<Buffer> m_lightBuffer;
    std::unique_ptr<Buffer> m_lightTreeBuffer;
    std::unique_ptr<Buffer> m_instanceBuffer;
    std::unique_ptr<AccelerationStructure> m_tlas;
    std::unique_ptr<AccelerationStructure> m_proxyTlas;
    std::unique_ptr<AccelerationStructure> m_dynamicTlas;

    std::array<std::unique_ptr<Buffer>, 2> m_dynamicLightStaging;
    std::array<std::unique_ptr<Buffer>, 2> m_dynamicLightTreeStaging;
    std::vector<LightGPU> m_cpuDynamicLights;
    std::vector<LightTreeNodeGPU> m_cpuDynamicLightTree;
    bool m_dynamicLightsDirty = false;

    bool m_materialsDirty = false;
    bool m_lightsDirty = false;
    bool m_allLightsDirty = false;
    bool m_spatialLightGridMode = false;
    bool m_instancesDirty = false;
    bool m_allInstancesDirty = false;
    bool m_fallbackTlasDirty = false;
    uint32_t m_dirtyLightMin = UINT32_MAX;
    uint32_t m_dirtyLightMax = 0u;
    uint64_t m_lightTreeRebuildCount = 0u;
    uint32_t m_dirtyInstanceMin = UINT32_MAX;
    uint32_t m_dirtyInstanceMax = 0u;
    std::vector<std::vector<InstanceHandle>> m_meshInstances;
    uint32_t m_totalTriangleCount = 0;
    uint32_t m_totalOpaqueTriangleCount = 0;
    bool m_hasAlphaFarStochasticClusters = false;

    glm::dvec3 m_worldOrigin{0.0, 0.0, 0.0};
    StreamingBudgetConfig m_budget{};
    StreamingStats m_streamingStats{};
    uint64_t m_lastTickFrame = 0u;
    VkDeviceSize m_trackedMeshVramBytes = 0ull;
    VkDeviceSize m_trackedTextureVramBytes = 0ull;

    std::vector<MeshHandle> m_queuedMeshes;
    std::vector<MeshHandle> m_inFlightMeshes;
    std::vector<TextureHandle> m_queuedTextures;
    std::vector<TextureHandle> m_inFlightTextures;
    std::vector<PendingImageAcquire> m_pendingImageAcquires;
    std::vector<uint32_t> m_movedInstanceSlots;
};

} // namespace pathways
