#pragma once

#include "vulkan/VulkanContext.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "scene/DynamicSceneRegistry.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace pathways {

struct RendererCreateInfo {
    ExternalVulkanHandles external{};
    uint32_t width = 1280u;
    uint32_t height = 720u;
    std::string shaderDir;
    bool enableValidation = false;
    bool enableMaterialSort = true;
    uint32_t gpuIndex = 0u;
};

struct RenderCameraParams {
    glm::mat4 viewMatrix{1.0f};
    glm::mat4 projMatrix{1.0f};
    glm::mat4 prevViewProj{1.0f};
    glm::vec3 position{0.0f, 0.0f, 3.0f};
    float fovDegrees = 45.0f;
    float nearPlane = 0.1f;
    float farPlane = 1000.0f;
    glm::vec2 jitterPx{0.0f, 0.0f};
};

struct RenderFrameParams {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkImage targetImage = VK_NULL_HANDLE;
    VkImageView targetImageView = VK_NULL_HANDLE;
    uint32_t frameSlot = 0u;
    uint64_t frameIndex = 0u;
    uint64_t completedTimeline = 0u;
    uint32_t spp = 1u;
    uint32_t maxBounces = 4u;
    bool accumulate = false;
    bool clearTargetBeforeRender = true;
    bool enableDirectLighting = true;
    bool enableIndirectLighting = true;
    bool enableSpecular = true;
    bool enableRefraction = true;
    bool enableShadows = true;
    float exposure = 1.0f;
    bool enableGpuLodCut = false;
    float lodErrorThresholdPx = 1.0f;
    uint32_t clusterDebugMode = 0u; // 0 = Off, 1 = DAG LOD Levels, 2 = Cluster IDs
    bool enableProxyBvh = true;
    uint32_t displayHeight = 0u;
    uint32_t adaptiveMaxExtraRays = 0u;
    VkImageView adaptiveRayBudgetView = VK_NULL_HANDLE;
    RenderCameraParams camera{};
};

/// Embeddable, window/UI-free core path-tracing renderer API suitable for host engine integration
/// (O3DE, Godot, custom Vulkan engines) as well as standalone execution.
class PathwaysRenderer {
public:
    explicit PathwaysRenderer(const RendererCreateInfo& info);
    ~PathwaysRenderer();

    PathwaysRenderer(const PathwaysRenderer&) = delete;
    PathwaysRenderer& operator=(const PathwaysRenderer&) = delete;

    void resize(uint32_t newWidth, uint32_t newHeight, uint64_t retireTimeline = 0u);
    void beginFrame(uint64_t completedTimeline, uint64_t currentTimeline);
    void recordRender(const RenderFrameParams& params);
    void shutdown();

    void setWorldOrigin(const glm::dvec3& origin) {
        if (m_scene) m_scene->setWorldOrigin(origin);
    }
    [[nodiscard]] glm::dvec3 worldOrigin() const noexcept {
        return m_scene ? m_scene->getWorldOrigin() : glm::dvec3(0.0);
    }

    [[nodiscard]] DynamicSceneRegistry& scene() noexcept { return *m_scene; }
    [[nodiscard]] const DynamicSceneRegistry& scene() const noexcept { return *m_scene; }
    [[nodiscard]] VulkanContext& context() noexcept { return *m_context; }
    [[nodiscard]] const VulkanContext& context() const noexcept { return *m_context; }
    [[nodiscard]] DeletionQueue& deletionQueue() noexcept { return *m_deletionQueue; }
    [[nodiscard]] AccelerationStructureManager& asManager() noexcept { return *m_asManager; }
    [[nodiscard]] WavefrontPipeline* wavefrontPipeline() const noexcept { return m_wavefront.get(); }
    [[nodiscard]] GpuTlasUpdatePipeline* tlasUpdatePipeline() const noexcept { return m_tlasUpdate.get(); }
    [[nodiscard]] GpuTlasUpdatePipeline* proxyTlasUpdatePipeline() const noexcept { return m_proxyTlasUpdate.get(); }
    [[nodiscard]] GpuTlasUpdatePipeline* dynamicTlasUpdatePipeline() const noexcept { return m_dynamicTlasUpdate.get(); }
    [[nodiscard]] Image* internalOutputImage() const noexcept { return m_internalOutputImage.get(); }

    [[nodiscard]] uint32_t width() const noexcept { return m_width; }
    [[nodiscard]] uint32_t height() const noexcept { return m_height; }
    [[nodiscard]] bool isInitialized() const noexcept { return m_initialized && !m_shutdown; }

private:
    std::vector<char> loadShaderBinary(const std::string& filename) const;
    void createInternalOutputImage(uint32_t width, uint32_t height);

    std::string m_shaderDir;
    uint32_t m_width = 0u;
    uint32_t m_height = 0u;
    bool m_enableMaterialSort = true;
    bool m_initialized = false;
    bool m_shutdown = false;

    std::unique_ptr<VulkanContext> m_context;
    std::unique_ptr<DeletionQueue> m_deletionQueue;
    std::unique_ptr<SamplerCache> m_samplers;
    std::unique_ptr<TransferManager> m_transfer;
    std::unique_ptr<TransferManager> m_asyncTransfer;
    std::unique_ptr<AccelerationStructureManager> m_asManager;
    std::unique_ptr<AccelerationStructureManager> m_asyncAsManager;
    std::unique_ptr<GpuTlasUpdatePipeline> m_tlasUpdate;
    std::unique_ptr<GpuTlasUpdatePipeline> m_proxyTlasUpdate;
    std::unique_ptr<GpuTlasUpdatePipeline> m_dynamicTlasUpdate;
    std::unique_ptr<DynamicSceneRegistry> m_scene;
    std::unique_ptr<WavefrontPipeline> m_wavefront;
    std::array<std::unique_ptr<Buffer>, 2> m_cameraUbos;
    std::unique_ptr<Image> m_internalOutputImage;
};

} // namespace pathways
