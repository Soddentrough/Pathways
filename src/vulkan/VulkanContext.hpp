#pragma once

#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
    #define NOMINMAX
    #endif
    #include <windows.h>
    #include <vulkan/vulkan.h>
    #include <vulkan/vulkan_win32.h>
#else
    #include <vulkan/vulkan.h>
#endif
#include "vk_mem_alloc.h"
#include "core/Config.hpp"
#include <vector>
#include <string>
#include <memory>
#include <atomic>

namespace pathways {

struct QueueFamilyIndices {
    uint32_t graphicsComputeFamily = UINT32_MAX;
    uint32_t transferFamily = UINT32_MAX;
    uint32_t asyncComputeFamily = UINT32_MAX;

    bool isComplete() const {
        return graphicsComputeFamily != UINT32_MAX;
    }
};

// Display metadata lives in kArchInfoTable (VulkanContext.cpp): keep one row per
// enumerator, in this order, when adding or reordering architectures.
enum class GpuArchitecture {
    Generic,
    AmdRDNA1,
    AmdRDNA2,
    AmdRDNA3,
    AmdRDNA3_5,
    AmdRDNA4,
    NvidiaTuring,
    NvidiaAmpere,
    NvidiaAda,
    NvidiaBlackwell,
    IntelArc
};

struct PciLinkInfo {
    bool valid = false;
    uint32_t domain = 0;
    uint32_t bus = 0;
    uint32_t device = 0;
    uint32_t function = 0;
    std::string bdfString = "";
    std::string currentSpeed = "";
    uint32_t currentWidth = 0;
    std::string maxSpeed = "";
    uint32_t maxWidth = 0;
    std::string generationName = "";
    std::string maxGenerationName = "";
    std::string formattedLink = "PCIe N/A";
    std::string hwmonPath = "";
    bool isDegraded = false;
    std::string degradationReason = "";
};

struct ExternalVulkanHandles {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphicsQueue = VK_NULL_HANDLE;
    uint32_t graphicsQueueFamily = UINT32_MAX;
    VkQueue transferQueue = VK_NULL_HANDLE;
    uint32_t transferQueueFamily = UINT32_MAX;
    VkQueue asyncComputeQueue = VK_NULL_HANDLE;
    uint32_t asyncComputeQueueFamily = UINT32_MAX;
    VmaAllocator allocator = VK_NULL_HANDLE;
    VkPipelineCache pipelineCache = VK_NULL_HANDLE;
    bool hasSubgroupSizeControl = true;
    bool hasDgc = false;
    bool hasDgcExecutionSet = false;
    bool hasMemoryBudget = false;
    bool hasDescriptorHeap = false;
};

class VulkanContext {
public:
    VulkanContext(const Config& config, VkSurfaceKHR surface = VK_NULL_HANDLE, const std::string& contextRole = "Primary GPU");
    VulkanContext(const ExternalVulkanHandles& external, const std::string& contextRole = "Host Embedded GPU");
    ~VulkanContext();

    [[nodiscard]] bool ownsDevice() const noexcept { return m_ownsDevice; }
    [[nodiscard]] bool ownsInstance() const noexcept { return m_ownsInstance; }

    const std::string& getContextRole() const { return m_contextRole; }

    VkInstance getInstance() const { return m_instance; }
    VkPhysicalDevice getPhysicalDevice() const { return m_physicalDevice; }
    VkDevice getDevice() const { return m_device; }
    VmaAllocator getAllocator() const { return m_allocator; }
    VkQueue getGraphicsQueue() const { return m_graphicsQueue; }
    VkQueue getTransferQueue() const { return m_transferQueue; }
    VkQueue getAsyncComputeQueue() const { return m_asyncComputeQueue != VK_NULL_HANDLE ? m_asyncComputeQueue : m_graphicsQueue; }
    uint32_t getGraphicsQueueFamily() const { return m_queueIndices.graphicsComputeFamily; }
    uint32_t getTransferQueueFamily() const { return m_queueIndices.transferFamily; }
    uint32_t getAsyncComputeQueueFamily() const { return m_queueIndices.asyncComputeFamily; }
    bool hasDedicatedAsyncCompute() const {
        return m_asyncComputeQueue != VK_NULL_HANDLE &&
               m_queueIndices.asyncComputeFamily != m_queueIndices.graphicsComputeFamily;
    }

    const VkPhysicalDeviceProperties& getDeviceProperties() const { return m_deviceProperties; }
    const VkPhysicalDeviceDriverProperties& getDriverProperties() const { return m_driverProperties; }
    const std::string& getDeviceName() const { return m_deviceName; }
    uint32_t getVendorID() const { return m_deviceProperties.vendorID; }
    uint32_t getDeviceID() const { return m_deviceProperties.deviceID; }
    uint32_t getDriverVersion() const { return m_deviceProperties.driverVersion; }
    VkDriverId getDriverID() const { return m_driverProperties.driverID; }
    const char* getDriverName() const { return m_driverProperties.driverName; }
    const char* getDriverInfo() const { return m_driverProperties.driverInfo; }
    uint32_t getApiVersion() const { return m_deviceProperties.apiVersion; }
    VkPhysicalDeviceType getDeviceType() const { return m_deviceProperties.deviceType; }
    uint64_t getTotalVramBytes() const;
    uint64_t getAllocatedVramBytes() const;
    uint64_t getVramBudgetBytes() const;
    GpuArchitecture getArchitecture() const { return m_architecture; }
    std::string getArchitectureName() const;
    std::string getShortArchName() const;
    std::string getRayAcceleratorName() const;
    static constexpr uint32_t PATHWAYS_MIN_VULKAN_API_VERSION = VK_MAKE_API_VERSION(0, 1, 4, 341);

    bool hasDGC() const { return m_hasDGC; }
    bool hasRayTracing() const { return m_hasRayTracing; }
    bool hasSubgroupSizeControl() const { return m_hasSubgroupSizeControl; }
    bool hasExternalMemoryHost() const { return m_hasExternalMemoryHost; }
    bool hasExternalMemoryFd() const { return m_hasExternalMemoryFd; }
    bool hasExternalMemoryDmaBuf() const { return m_hasExternalMemoryDmaBuf; }
    bool hasExternalSemaphoreFd() const { return m_hasExternalSemaphoreFd; }
    bool isValidationEnabled() const { return m_validationLayersEnabled; }
    bool hasDgcExecutionSet() const { return m_hasDgcExecutionSet; }
    bool supportsDgcPreprocess() const { return m_hasDGC; }
    bool supportsDgcExecutionSet() const { return m_hasDgcExecutionSet; }
    // Capability queries derived exclusively from vkGetPhysicalDeviceProperties2
    // results and the device extension list - never from architecture guesses.
    bool hasRayQueryFeature() const { return m_hasRayQuery; }
    bool hasDeferredHostOps() const { return m_hasDeferredOps; }
    bool hasBufferDeviceAddress() const { return m_vk12Features.bufferDeviceAddress == VK_TRUE; }
    bool hasTimelineSemaphores() const { return m_vk12Features.timelineSemaphore == VK_TRUE; }
    bool hasDynamicRendering() const { return m_vk13Features.dynamicRendering == VK_TRUE; }
    bool hasSync2() const { return m_vk13Features.synchronization2 == VK_TRUE; }
    uint32_t getSubgroupSize() const { return m_subgroupSize; }
    const VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT& getDgcProperties() const { return m_dgcProperties; }
    bool hasCooperativeMatrix() const { return m_hasCooperativeMatrix; }
    bool hasShaderInt8() const { return m_vk12Features.shaderInt8 == VK_TRUE; }
    bool hasStorageBuffer8BitAccess() const { return m_vk12Features.storageBuffer8BitAccess == VK_TRUE; }
    bool hasShaderFloat8() const { return m_hasShaderFloat8; }
    bool hasFp8CooperativeMatrix() const { return m_hasFp8CoopMatrix; }
    bool hasInt8CooperativeMatrix() const { return m_hasInt8CoopMatrix; }
    bool hasFp16CooperativeMatrix() const { return m_hasFp16CoopMatrix; }
    bool hasMutableDescriptorType() const { return m_hasMutableDescriptorType; }
    bool supportsUpwaysWmma() const {
        const bool hasFp8 = m_hasShaderFloat8 && m_hasShaderFloat8CoopMatrix && m_hasFp8CoopMatrix;
        const bool hasInt8 = (m_vk12Features.shaderInt8 == VK_TRUE) &&
                             (m_vk12Features.storageBuffer8BitAccess == VK_TRUE) &&
                             (m_vk12Features.shaderFloat16 == VK_TRUE) &&
                             m_hasInt8CoopMatrix;
        return m_hasCooperativeMatrix && m_hasSubgroupSizeControl && (hasFp8 || hasInt8);
    }
    bool supportsUpwaysDeckDp4a() const {
        return (m_vk13Features.shaderIntegerDotProduct == VK_TRUE) &&
               m_hasSubgroupSizeControl &&
               (m_vk12Features.shaderInt8 == VK_TRUE) &&
               (m_vk12Features.storageBuffer8BitAccess == VK_TRUE) &&
               (m_vk12Features.shaderFloat16 == VK_TRUE) &&
               (m_vk11Features.storageBuffer16BitAccess == VK_TRUE);
    }
    bool supportsUpways() const {
        return supportsUpwaysWmma() || supportsUpwaysDeckDp4a();
    }
    bool supportsNrcWmma() const {
        return m_hasCooperativeMatrix && m_hasSubgroupSizeControl && m_hasFp16CoopMatrix;
    }
    bool supportsFsr4() const {
        const bool hasFp8Ml = m_hasShaderFloat8 && m_hasShaderFloat8CoopMatrix && m_hasFp8CoopMatrix;
        const bool hasInt8Ml = (m_vk12Features.shaderInt8 == VK_TRUE) &&
                               (m_vk12Features.shaderFloat16 == VK_TRUE) &&
                               (m_vk12Features.storageBuffer8BitAccess == VK_TRUE) &&
                               m_hasInt8CoopMatrix;
        return m_hasCooperativeMatrix && m_hasMutableDescriptorType && (hasFp8Ml || hasInt8Ml);
    }
    bool hasHdrMetadata() const { return m_hasHdrMetadata; }
    bool hasFullScreenExclusive() const { return m_hasFullScreenExclusive; }
    bool hasMemoryBudget() const { return m_hasMemoryBudget; }
    PFN_vkSetHdrMetadataEXT getSetHdrMetadataEXT() const { return pfnVkSetHdrMetadataEXT; }
#ifdef _WIN32
    PFN_vkAcquireFullScreenExclusiveModeEXT getAcquireFullScreenExclusiveModeEXT() const { return pfnVkAcquireFullScreenExclusiveModeEXT; }
    PFN_vkReleaseFullScreenExclusiveModeEXT getReleaseFullScreenExclusiveModeEXT() const { return pfnVkReleaseFullScreenExclusiveModeEXT; }
#endif
    PFN_vkGetSemaphoreFdKHR pfnGetSemaphoreFdKHR = nullptr;
    PFN_vkImportSemaphoreFdKHR pfnImportSemaphoreFdKHR = nullptr;
    PFN_vkGetMemoryFdKHR pfnGetMemoryFdKHR = nullptr;
    PFN_vkGetMemoryFdPropertiesKHR pfnGetMemoryFdPropertiesKHR = nullptr;
    uint32_t getValidationErrors() const { return s_validationErrors; }
    const PciLinkInfo& getPciLinkInfo() const { return m_pciLinkInfo; }
    const std::string& getPciLinkString() const { return m_pciLinkInfo.formattedLink; }
    bool isPciLinkDegraded() const { return m_pciLinkInfo.isDegraded; }
    bool hasPositionFetch() const { return m_hasPositionFetch; }
    bool hasDescriptorHeap() const { return m_hasDescriptorHeap; }
    bool hasUpdateAfterBind() const {
        return m_vk12Features.descriptorBindingSampledImageUpdateAfterBind == VK_TRUE &&
               m_vk12Features.descriptorBindingStorageImageUpdateAfterBind == VK_TRUE &&
               m_vk12Features.descriptorBindingStorageBufferUpdateAfterBind == VK_TRUE;
    }
    bool hasHostImageCopy() const { return m_vk14Features.hostImageCopy == VK_TRUE; }
    bool hasDenseGeometryFormat() const { return m_hasDenseGeometryFormat; }
    bool hasAsIndirectBuild() const { return m_hasAsIndirectBuild; }
    bool hasUnifiedImageLayouts() const { return m_hasUnifiedImageLayouts; }
    bool hasPipelineExecutableProperties() const { return m_hasPipelineExecutableProperties; }
    bool hasShaderMaximalReconvergence() const { return m_hasShaderMaximalReconvergence; }
    bool hasShaderSubgroupUniformControlFlow() const { return m_hasShaderSubgroupUniformControlFlow; }
#ifdef VK_EXT_descriptor_heap
    const VkPhysicalDeviceDescriptorHeapPropertiesEXT& getDescriptorHeapProperties() const {
        return m_descriptorHeapProperties;
    }
    PFN_vkGetPhysicalDeviceDescriptorSizeEXT pfnGetPhysicalDeviceDescriptorSizeEXT = nullptr;
    PFN_vkWriteResourceDescriptorsEXT pfnWriteResourceDescriptorsEXT = nullptr;
    PFN_vkWriteSamplerDescriptorsEXT pfnWriteSamplerDescriptorsEXT = nullptr;
    PFN_vkCmdBindResourceHeapEXT pfnCmdBindResourceHeapEXT = nullptr;
    PFN_vkCmdBindSamplerHeapEXT pfnCmdBindSamplerHeapEXT = nullptr;
    PFN_vkCmdPushDataEXT pfnCmdPushDataEXT = nullptr;
#endif
#ifdef _WIN32
    bool hasExternalMemoryWin32() const { return m_hasExternalMemoryWin32; }
    bool hasExternalSemaphoreWin32() const { return m_hasExternalSemaphoreWin32; }
    PFN_vkGetSemaphoreWin32HandleKHR pfnGetSemaphoreWin32HandleKHR = nullptr;
    PFN_vkImportSemaphoreWin32HandleKHR pfnImportSemaphoreWin32HandleKHR = nullptr;
    PFN_vkGetMemoryWin32HandleKHR pfnGetMemoryWin32HandleKHR = nullptr;
    PFN_vkGetMemoryWin32HandlePropertiesKHR pfnGetMemoryWin32HandlePropertiesKHR = nullptr;
#endif
    void refreshPciLinkInfo();

    // Physical devices enumeration (for multi-GPU)
    static std::vector<VkPhysicalDevice> enumeratePhysicalDevices(VkInstance instance);

    VkPipelineCache getPipelineCache() const { return m_pipelineCache; }
    void savePipelineCache() const;

private:
    void createInstance(const Config& config);
    void setupDebugMessenger();
    void selectPhysicalDevice(const Config& config, VkSurfaceKHR surface);
    void verifyPhysicalDeviceRequirements();
    void createLogicalDevice(const Config& config);
    void initVMA();
    void initPipelineCache();
    void destroyPipelineCache();

    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkPipelineCache m_pipelineCache = VK_NULL_HANDLE;
    std::string m_pipelineCachePath;
    mutable size_t m_lastSavedPipelineCacheBytes = 0;

    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    VkQueue m_transferQueue = VK_NULL_HANDLE;
    VkQueue m_asyncComputeQueue = VK_NULL_HANDLE;
    QueueFamilyIndices m_queueIndices;

    VkPhysicalDeviceProperties m_deviceProperties{};
    VkPhysicalDeviceDriverProperties m_driverProperties{};
    std::string m_deviceName;
    GpuArchitecture m_architecture = GpuArchitecture::Generic;
    bool m_hasDGC = false;
    bool m_hasRayTracing = false;
    bool m_hasSubgroupSizeControl = false;
    bool m_hasExternalMemoryHost = false;
    bool m_hasExternalMemoryFd = false;
    bool m_hasExternalMemoryDmaBuf = false;
    bool m_hasExternalSemaphoreFd = false;
    bool m_hasDgcExecutionSet = false;
    bool m_hasRayQuery = false;
    bool m_hasDeferredOps = false;
    VkPhysicalDeviceFeatures m_coreFeatures{};
    VkPhysicalDeviceVulkan11Features m_vk11Features{};
    VkPhysicalDeviceVulkan12Features m_vk12Features{};
    VkPhysicalDeviceVulkan13Features m_vk13Features{};
    VkPhysicalDeviceVulkan14Features m_vk14Features{};
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT m_dgcProperties{};
    uint32_t m_subgroupSize = 0;
    bool m_hasCooperativeMatrix = false;
    bool m_hasShaderFloat8 = false;
    bool m_hasShaderFloat8CoopMatrix = false;
    bool m_hasFp8CoopMatrix = false;
    bool m_hasInt8CoopMatrix = false;
    bool m_hasFp16CoopMatrix = false;
    bool m_hasMutableDescriptorType = false;
    bool m_hasHdrMetadata = false;
    bool m_hasFullScreenExclusive = false;
    bool m_hasMemoryBudget = false;
    PFN_vkSetHdrMetadataEXT pfnVkSetHdrMetadataEXT = nullptr;
#ifdef _WIN32
    PFN_vkAcquireFullScreenExclusiveModeEXT pfnVkAcquireFullScreenExclusiveModeEXT = nullptr;
    PFN_vkReleaseFullScreenExclusiveModeEXT pfnVkReleaseFullScreenExclusiveModeEXT = nullptr;
#endif
    bool m_hasPositionFetch = false;
    bool m_hasDescriptorHeap = false;
    bool m_hasDenseGeometryFormat = false;
    bool m_hasAsIndirectBuild = false;
#ifdef VK_EXT_descriptor_heap
    VkPhysicalDeviceDescriptorHeapPropertiesEXT m_descriptorHeapProperties{};
#endif
    bool m_hasUnifiedImageLayouts = false;
    bool m_hasComputeShaderDerivatives = false;
    bool m_hasComputeDerivativeQuads = false;
    bool m_hasComputeDerivativeLinear = false;
    bool m_hasPipelineExecutableProperties = false;
    bool m_hasShaderMaximalReconvergence = false;
    bool m_hasShaderSubgroupUniformControlFlow = false;
#ifdef _WIN32
    bool m_hasExternalMemoryWin32 = false;
    bool m_hasExternalSemaphoreWin32 = false;
#endif
    PciLinkInfo m_pciLinkInfo;
    std::string m_contextRole = "Primary GPU";
    bool m_validationLayersEnabled = false;
    bool m_ownsInstance = true;
    bool m_ownsDevice = true;
    bool m_ownsAllocator = true;
    bool m_ownsPipelineCache = true;

    static std::atomic<uint32_t> s_validationErrors;
    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
        VkDebugUtilsMessageTypeFlagsEXT messageType,
        const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
        void* pUserData);
};

} // namespace pathways
