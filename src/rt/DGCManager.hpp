#pragma once

#include <vulkan/vulkan.h>
#include "vulkan/Buffer.hpp"
#include <memory>
#include <vector>
#include <array>

namespace pathways {

struct DGCCommand {
    uint32_t pipelineIndex; // Token 0: VK_INDIRECT_COMMANDS_TOKEN_TYPE_EXECUTION_SET_EXT
    uint32_t groupCountX;   // Token 1: VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT
    uint32_t groupCountY;
    uint32_t groupCountZ;
};

struct DGCDispatchCommand {
    uint32_t groupCountX;   // Dispatch token
    uint32_t groupCountY;
    uint32_t groupCountZ;
    uint32_t pad;           // 16-byte stride matching std430 struct DispatchCommand / BounceDispatch
};


class DGCManager {
public:
    enum DGCPassType : uint32_t {
        PassMaterial  = 0,
        PassShadow    = 1,
        PassIntersect = 2,
        PassCount     = 3
    };

    DGCManager(VkDevice device, VmaAllocator allocator, VkPipelineLayout pipelineLayout,
               bool supportsExecutionSet = false, bool enableExplicitPreprocess = true);
    ~DGCManager();

    bool isSupported() const { return m_supported; }
    bool isExplicitPreprocessEnabled() const { return m_explicitPreprocess; }
    VkIndirectCommandsLayoutEXT getLayout() const { return m_indirectLayout; }
    VkIndirectExecutionSetEXT getExecutionSet() const { return m_executionSet; }

    // Initialize execution set with the compute microkernel pipelines
    // [0] classify, [1] intersect, [2] shade, [3] shadow, [4] resolve
    void initExecutionSet(const std::vector<VkPipeline>& pipelines);

    static constexpr uint32_t NUM_SLICES = 128;
    static inline uint32_t getSliceIndex(uint32_t frameSlot, uint32_t bounce, uint32_t passIndex = 0) {
        // Double-buffered frameSlot (0..1) partitioned per bounce and pass
        return ((frameSlot * 4 + (bounce % 4)) * PassCount + (passIndex % PassCount)) % NUM_SLICES;
    }
    static inline uint32_t getFrameSliceIndex(uint32_t frameSlot, uint32_t dispatchOrdinal) {
        constexpr uint32_t kHalf = NUM_SLICES / 2u;
        return (frameSlot % 2u) * kHalf + (dispatchOrdinal % kHalf);
    }

    // Dynamic multi-slice ring buffer controls
    uint32_t getSliceCount() const { return NUM_SLICES; }
    VkDeviceSize getSliceSize() const { return m_sliceSize; }
    Buffer* getPreprocessBuffer() const { return m_preprocessBuffer.get(); }

    // Asynchronous preprocessing of indirect commands
    void recordPreprocess(VkCommandBuffer cmd, VkPipeline pipeline, Buffer* argumentBuffer,
                          VkDeviceSize argumentOffset = 0, uint32_t sliceIndex = 0,
                          uint32_t maxSequenceCount = 1, VkDeviceAddress sequenceCountAddress = 0);

    // Synchronization barrier between preprocessing and execution (sliceIndex == UINT32_MAX synchronizes entire buffer)
    void recordPreprocessBarrier(VkCommandBuffer cmd, uint32_t sliceIndex = UINT32_MAX, uint32_t sliceCount = 1);

    // Execute generated commands (with execution set + dispatch token)
    void recordExecute(VkCommandBuffer cmd, VkPipeline pipeline, Buffer* argumentBuffer,
                       VkDeviceSize argumentOffset = 0, uint32_t sliceIndex = 0,
                       uint32_t maxSequenceCount = 1, bool isPreprocessed = true,
                       VkDeviceAddress sequenceCountAddress = 0);

    // Material execution set support (Techniques A, B, C)
    bool isMaterialDGCSupported() const { return m_materialDGCSupported; }
    VkIndirectExecutionSetEXT getMaterialExecutionSet() const { return m_materialExecutionSets[0]; }
    VkIndirectExecutionSetEXT getMaterialExecutionSetSecondary() const { return m_materialExecutionSets[1]; }
    VkIndirectExecutionSetEXT getMaterialExecutionSetByIndex(uint32_t idx) const {
        return (idx < m_materialExecutionSets.size()) ? m_materialExecutionSets[idx] : VK_NULL_HANDLE;
    }
    void initMaterialExecutionSet(const std::vector<VkPipeline>& materialPipelines);
    void initMaterialExecutionSets(const std::vector<VkPipeline>& primaryPipelines,
                                   const std::vector<VkPipeline>& secondaryPipelines);
    void initMaterialExecutionSets(const std::vector<std::vector<VkPipeline>>& pipelineSets);
    void recordMaterialPreprocess(VkCommandBuffer cmd, const std::vector<VkPipeline>& pipelines,
                                  Buffer* argumentBuffer, VkDeviceSize argumentOffset = 0,
                                  uint32_t sliceIndex = 0, uint32_t sequenceCount = 6,
                                  VkDeviceAddress sequenceCountAddress = 0,
                                  uint32_t execSetIndex = 0);
    void recordMaterialExecute(VkCommandBuffer cmd, const std::vector<VkPipeline>& pipelines,
                               Buffer* argumentBuffer, VkDeviceSize argumentOffset = 0,
                               uint32_t sliceIndex = 0, uint32_t sequenceCount = 6,
                               bool isPreprocessed = true, VkDeviceAddress sequenceCountAddress = 0,
                               uint32_t execSetIndex = 0);

private:
    void loadFunctionPointers();
    void ensurePreprocessBuffer(VkPipeline pipeline, uint32_t maxSequenceCount);
    void ensureMaterialPreprocessBuffer(uint32_t maxSequenceCount = 6);

    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineLayout m_pipelineLayout = VK_NULL_HANDLE;

    VkIndirectCommandsLayoutEXT m_indirectLayout = VK_NULL_HANDLE;
    VkIndirectExecutionSetEXT m_executionSet = VK_NULL_HANDLE;
    VkIndirectCommandsLayoutEXT m_materialIndirectLayout = VK_NULL_HANDLE;
    std::array<VkIndirectExecutionSetEXT, 12> m_materialExecutionSets = {
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE,
        VK_NULL_HANDLE, VK_NULL_HANDLE
    };
    std::unique_ptr<Buffer> m_preprocessBuffer;
    VkDeviceSize m_sliceSize = 4096;
    std::unique_ptr<Buffer> m_materialPreprocessBuffer;
    VkDeviceSize m_materialSliceSize = 0;
    bool m_supported = false;
    bool m_materialDGCSupported = false;
    bool m_explicitPreprocess = true;

    PFN_vkCreateIndirectCommandsLayoutEXT pfn_vkCreateIndirectCommandsLayoutEXT = nullptr;
    PFN_vkDestroyIndirectCommandsLayoutEXT pfn_vkDestroyIndirectCommandsLayoutEXT = nullptr;
    PFN_vkCreateIndirectExecutionSetEXT pfn_vkCreateIndirectExecutionSetEXT = nullptr;
    PFN_vkDestroyIndirectExecutionSetEXT pfn_vkDestroyIndirectExecutionSetEXT = nullptr;
    PFN_vkUpdateIndirectExecutionSetPipelineEXT pfn_vkUpdateIndirectExecutionSetPipelineEXT = nullptr;
    PFN_vkGetGeneratedCommandsMemoryRequirementsEXT pfn_vkGetGeneratedCommandsMemoryRequirementsEXT = nullptr;
    PFN_vkCmdPreprocessGeneratedCommandsEXT pfn_vkCmdPreprocessGeneratedCommandsEXT = nullptr;
    PFN_vkCmdExecuteGeneratedCommandsEXT pfn_vkCmdExecuteGeneratedCommandsEXT = nullptr;
};

} // namespace pathways
