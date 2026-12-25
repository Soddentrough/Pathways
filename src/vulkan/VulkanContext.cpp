#include "vulkan/VulkanContext.hpp"
#include "vulkan/GpuDebugLabel.hpp"
#include "core/Logger.hpp"

#define VMA_IMPLEMENTATION
#include "vk_mem_alloc.h"

#include <vector>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <filesystem>
#include <format>
#include <array>
#include <chrono>
#include <cstdlib>

namespace pathways {

std::atomic<uint32_t> VulkanContext::s_validationErrors{0};

static const std::vector<const char*> g_validationLayers = {
    "VK_LAYER_KHRONOS_validation"
};

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanContext::debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT messageType,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* pUserData) {

    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char* msg = (pCallbackData && pCallbackData->pMessage) ? pCallbackData->pMessage : "";
        // AMD FidelityFX SDK 2.4.0 signed binary (amd_fidelityfx_upscaler_vk.dll) compiles HLSL
        // RWTexture2D<float3> UAVs (rw_reprojected_color, rw_history_color, rw_mlsr_output_color)
        // via DXC (-spirv -fspv-use-unknown-image-format) into 3-component OpImageWrite instructions
        // bound to VK_FORMAT_R16G16B16A16_SFLOAT (since Vulkan has no 3-component R16G16B16_SFLOAT UAV format).
        const bool isFfxSdkDxcFloat3Uav =
            (std::strstr(msg, "VUID-vkCmdDispatch-OpImageWrite-08795") != nullptr &&
             (std::strstr(msg, "\"rw_reprojected_color\"") != nullptr ||
              std::strstr(msg, "\"rw_history_color\"") != nullptr ||
              std::strstr(msg, "\"rw_mlsr_output_color\"") != nullptr));
        if (isFfxSdkDxcFloat3Uav) {
            Logger::warn("[Vulkan Validation (Vendor FFX SDK)] {}", msg);
        } else {
            Logger::error("[Vulkan Validation] {}", msg);
            s_validationErrors++;
        }
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        const char* msg = (pCallbackData && pCallbackData->pMessage) ? pCallbackData->pMessage : "";
        Logger::warn("[Vulkan Validation] {}", msg);
    } else if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT) {
        Logger::debug("[Vulkan Validation Info] {}", pCallbackData ? pCallbackData->pMessage : "");
    }
    return VK_FALSE;
}

VulkanContext::VulkanContext(const Config& config, VkSurfaceKHR surface, const std::string& contextRole)
    : m_contextRole(contextRole)
{
    Logger::info("Initializing Vulkan 1.4 Context [{}]...", m_contextRole);
    createInstance(config);
    if (m_validationLayersEnabled) {
        setupDebugMessenger();
    }
    selectPhysicalDevice(config, surface);
    verifyPhysicalDeviceRequirements();
    createLogicalDevice(config);
    initVMA();
    initPipelineCache();
    Logger::info("Vulkan 1.4 Context [{}] successfully initialized on: {}", m_contextRole, m_deviceName);
}

VulkanContext::VulkanContext(const ExternalVulkanHandles& external, const std::string& contextRole)
    : m_instance(external.instance),
      m_physicalDevice(external.physicalDevice),
      m_device(external.device),
      m_allocator(external.allocator),
      m_pipelineCache(external.pipelineCache),
      m_graphicsQueue(external.graphicsQueue),
      m_transferQueue(external.transferQueue != VK_NULL_HANDLE ? external.transferQueue : external.graphicsQueue),
      m_asyncComputeQueue(external.asyncComputeQueue != VK_NULL_HANDLE ? external.asyncComputeQueue : external.graphicsQueue),
      m_contextRole(contextRole),
      m_ownsInstance(false),
      m_ownsDevice(false),
      m_ownsAllocator(external.allocator == VK_NULL_HANDLE),
      m_ownsPipelineCache(external.pipelineCache == VK_NULL_HANDLE)
{
    if (m_instance == VK_NULL_HANDLE || m_physicalDevice == VK_NULL_HANDLE || m_device == VK_NULL_HANDLE ||
        m_graphicsQueue == VK_NULL_HANDLE || external.graphicsQueueFamily == UINT32_MAX) {
        throw std::invalid_argument("VulkanContext(ExternalVulkanHandles): instance, physicalDevice, device, graphicsQueue, and graphicsQueueFamily are required");
    }

    m_queueIndices.graphicsComputeFamily = external.graphicsQueueFamily;
    m_queueIndices.transferFamily = (external.transferQueue != VK_NULL_HANDLE && external.transferQueueFamily != UINT32_MAX)
        ? external.transferQueueFamily
        : external.graphicsQueueFamily;
    m_queueIndices.asyncComputeFamily = (external.asyncComputeQueue != VK_NULL_HANDLE && external.asyncComputeQueueFamily != UINT32_MAX)
        ? external.asyncComputeQueueFamily
        : external.graphicsQueueFamily;

    m_hasSubgroupSizeControl = external.hasSubgroupSizeControl;
    m_hasDGC = external.hasDgc;
    m_hasDgcExecutionSet = external.hasDgcExecutionSet;
    m_hasMemoryBudget = external.hasMemoryBudget;
    m_hasDescriptorHeap = external.hasDescriptorHeap;
    m_hasRayQuery = true;
    m_hasRayTracing = true;
    m_hasDeferredOps = true;

    m_vk12Features.bufferDeviceAddress = VK_TRUE;
    m_vk12Features.timelineSemaphore = VK_TRUE;
    m_vk12Features.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    m_vk12Features.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    m_vk12Features.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    m_vk13Features.synchronization2 = VK_TRUE;
    m_vk13Features.dynamicRendering = VK_TRUE;

    VkPhysicalDeviceSubgroupSizeControlProperties subgroupProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgcProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT };
    m_driverProperties = {};
    m_driverProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    subgroupProps.pNext = &dgcProps;
    dgcProps.pNext = &m_driverProperties;

    VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);

    m_deviceProperties = props2.properties;
    m_deviceName = m_deviceProperties.deviceName;
    m_subgroupSize = (subgroupProps.minSubgroupSize <= 32 && subgroupProps.maxSubgroupSize >= 32)
        ? 32u
        : subgroupProps.maxSubgroupSize;
    m_dgcProperties = dgcProps;

    if (m_ownsAllocator) {
        initVMA();
    }
    if (m_ownsPipelineCache) {
        initPipelineCache();
    }

    Logger::info("Vulkan 1.4 External Context [{}] attached to: {}", m_contextRole, m_deviceName);
}

VulkanContext::~VulkanContext() {
    Logger::info("Destroying Vulkan Context [{}]...", m_contextRole);
    if (m_ownsPipelineCache) {
        destroyPipelineCache();
    } else {
        m_pipelineCache = VK_NULL_HANDLE;
    }
    if (m_ownsAllocator && m_allocator) {
        vmaDestroyAllocator(m_allocator);
    }
    m_allocator = VK_NULL_HANDLE;
    if (m_ownsDevice && m_device) {
        vkDestroyDevice(m_device, nullptr);
    }
    m_device = VK_NULL_HANDLE;
    if (m_ownsInstance && m_debugMessenger) {
        auto func = (PFN_vkDestroyDebugUtilsMessengerEXT)vkGetInstanceProcAddr(m_instance, "vkDestroyDebugUtilsMessengerEXT");
        if (func) {
            func(m_instance, m_debugMessenger, nullptr);
        }
        m_debugMessenger = VK_NULL_HANDLE;
    }
    if (m_ownsInstance && m_instance) {
        vkDestroyInstance(m_instance, nullptr);
    }
    m_instance = VK_NULL_HANDLE;
}

std::vector<VkPhysicalDevice> VulkanContext::enumeratePhysicalDevices(VkInstance instance) {
    uint32_t deviceCount = 0;
    vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr);
    std::vector<VkPhysicalDevice> devices(deviceCount);
    vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data());
    return devices;
}

void VulkanContext::createInstance(const Config& config) {
    uint32_t instanceVersion = 0;
    if (vkEnumerateInstanceVersion(&instanceVersion) != VK_SUCCESS ||
        instanceVersion < PATHWAYS_MIN_VULKAN_API_VERSION) {
        throw std::runtime_error(std::format(
            "Vulkan 1.4.341+ loader is required. Found instance version: {}.{}.{} (Minimum required: 1.4.341).",
            VK_API_VERSION_MAJOR(instanceVersion),
            VK_API_VERSION_MINOR(instanceVersion),
            VK_API_VERSION_PATCH(instanceVersion)));
    }

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Pathways";
    appInfo.applicationVersion = VK_MAKE_VERSION(PATHWAYS_VERSION_MAJOR, PATHWAYS_VERSION_MINOR, PATHWAYS_VERSION_PATCH);
    appInfo.pEngineName = "PathwaysEngine";
    appInfo.engineVersion = VK_MAKE_VERSION(PATHWAYS_VERSION_MAJOR, PATHWAYS_VERSION_MINOR, PATHWAYS_VERSION_PATCH);
    appInfo.apiVersion = VK_API_VERSION_1_4;

    m_validationLayersEnabled = false;
    std::vector<const char*> enabledLayers;
    if (config.validation_layers) {
        uint32_t layerCount = 0;
        vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
        std::vector<VkLayerProperties> availableLayers(layerCount);
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());

        for (const char* layerName : g_validationLayers) {
            bool found = false;
            for (const auto& layerProperties : availableLayers) {
                if (std::strcmp(layerName, layerProperties.layerName) == 0) {
                    found = true;
                    break;
                }
            }
            if (found) {
                enabledLayers.push_back(layerName);
            } else {
                Logger::warn("Validation layer '{}' requested, but not available on this system. Validation will be disabled.", layerName);
            }
        }
        if (!enabledLayers.empty()) {
            m_validationLayersEnabled = true;
        }
    }

    std::vector<const char*> instanceExtensions;
    if (!config.headless) {
        instanceExtensions.push_back("VK_KHR_surface");
        instanceExtensions.push_back("VK_KHR_get_surface_capabilities2");
#ifdef _WIN32
        instanceExtensions.push_back("VK_KHR_win32_surface");
#else
        instanceExtensions.push_back("VK_KHR_wayland_surface");
        instanceExtensions.push_back("VK_KHR_xcb_surface");
        instanceExtensions.push_back("VK_KHR_xlib_surface");
#endif
        instanceExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    }
    instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);

    // Query supported instance extensions to filter out unsupported ones
    uint32_t supportedExtCount = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &supportedExtCount, nullptr);
    std::vector<VkExtensionProperties> supportedExtensions(supportedExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &supportedExtCount, supportedExtensions.data());

    std::vector<const char*> enabledExtensions;
    for (const char* ext : instanceExtensions) {
        bool found = false;
        for (const auto& sup : supportedExtensions) {
            if (std::strcmp(ext, sup.extensionName) == 0) {
                found = true;
                break;
            }
        }
        if (found) {
            enabledExtensions.push_back(ext);
        } else {
            Logger::debug("Instance extension not present: {}", ext);
        }
    }

    VkInstanceCreateInfo createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    createInfo.pApplicationInfo = &appInfo;
    createInfo.enabledExtensionCount = static_cast<uint32_t>(enabledExtensions.size());
    createInfo.ppEnabledExtensionNames = enabledExtensions.data();
    createInfo.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    createInfo.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();

    VkResult res = vkCreateInstance(&createInfo, nullptr, &m_instance);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create Vulkan Instance! Result: " + std::to_string(res));
    }
    GpuDebugLabelDispatch::init(m_instance);
}

void VulkanContext::setupDebugMessenger() {
    VkDebugUtilsMessengerCreateInfoEXT createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    createInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                 VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    createInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                             VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    createInfo.pfnUserCallback = debugCallback;

    auto func = (PFN_vkCreateDebugUtilsMessengerEXT)vkGetInstanceProcAddr(m_instance, "vkCreateDebugUtilsMessengerEXT");
    if (func) {
        func(m_instance, &createInfo, nullptr, &m_debugMessenger);
    }
}

namespace {
// PCI deviceID is the authoritative, stable identifier for the exact hardware
// variant — commercial names are localized and change between driver releases, so
// they are only a best-effort fallback for device IDs not yet listed below.
//
// AMD (0x1002) RDNA device-ID table, verified against the PCI ID database
// (/usr/share/hwdata/pci.ids, vendor 1002 "Advanced Micro Devices, Inc. [AMD/ATI]").
GpuArchitecture detectAmdArchitecture(uint32_t deviceID, const std::string& nameLower) {
    switch (deviceID) {
        // RDNA4 (gfx120x)
        case 0x7550: // Navi 48 [RX 9070 / 9070 XT / 9070 GRE]
        case 0x7551: // Navi 48 [Radeon AI PRO R9700]
        case 0x7552: // Navi 48
        case 0x7590: // Navi 44 [RX 9050 / 9060 XT]
            return GpuArchitecture::AmdRDNA4;
        // RDNA3.5 (gfx115x)
        case 0x1586: // Strix Halo [Radeon 8050S / 8060S]
        case 0x150e: // Strix [Radeon 880M / 890M]
            return GpuArchitecture::AmdRDNA3_5;
        // RDNA3 (gfx110x)
        case 0x744c: // Navi 31 [RX 7900 XT / XTX / GRE / 7900M]
        case 0x747e: // Navi 32 [RX 7700 XT / 7800 XT]
        case 0x7480: // Navi 33 [RX 7600 / 7600 XT / 7600S / 7700S / PRO W7600]
        case 0x73f0: // Navi 33 [RX 7600M XT]
        case 0x7483: // Navi 33 [RX 7600M / 7600M XT]
        case 0x164f: // Phoenix (Ryzen 7000 APU, gfx1102)
        case 0x15bf: // Phoenix1
        case 0x15c8: // Phoenix2
            return GpuArchitecture::AmdRDNA3;
        // RDNA2 (gfx103x)
        case 0x73a5: // Navi 21 [RX 6950 XT]
        case 0x73af: // Navi 21 [RX 6900 XT]
        case 0x73bf: // Navi 21 [RX 6800 / 6800 XT / 6900 XT]
        case 0x73df: // Navi 22 [RX 6700 / 6700 XT / 6750 XT / 6800M / 6850M XT]
        case 0x73ef: // Navi 23 [RX 6650 XT / 6700S / 6800S]
        case 0x73ff: // Navi 23 [RX 6600 / 6600 XT / 6600M]
        case 0x1681: // Rembrandt [Radeon 680M]
        case 0x164d: // Rembrandt
        case 0x164c: // Lucienne
        case 0x163f: // Van Gogh / Aerith / Sephiroth [Steam Deck]
            return GpuArchitecture::AmdRDNA2;
        // RDNA1 (gfx101x)
        case 0x7310: // Navi 10 [Radeon Pro W5700X]
        case 0x7312: // Navi 10 [Radeon Pro W5700]
        case 0x7319: // Navi 10 [Radeon Pro 5700 XT]
        case 0x731b: // Navi 10 [Radeon Pro 5700]
        case 0x731f: // Navi 10 [RX 5600 OEM / 5600 XT / 5700 / 5700 XT]
        case 0x7340: // Navi 14 [RX 5500 / 5500M / Pro 5300 / 5300M / 5500M]
        case 0x7341: // Navi 14 [Radeon Pro W5500]
        case 0x7347: // Navi 14 [Radeon Pro W5500M]
        case 0x734f: // Navi 14 [Radeon Pro W5300M]
            return GpuArchitecture::AmdRDNA1;
        default:
            break; // unlisted ID -> name-based best-effort below
    }

    // Best-effort fallback for device IDs not in the table above (forward-compat).
    if (nameLower.find("rdna4") != std::string::npos || nameLower.find("gfx12") != std::string::npos ||
        nameLower.find("9070") != std::string::npos || nameLower.find("9080") != std::string::npos ||
        nameLower.find("9060") != std::string::npos || nameLower.find("rx 9") != std::string::npos ||
        nameLower.find("rx9") != std::string::npos) {
        return GpuArchitecture::AmdRDNA4;
    }
    if (nameLower.find("rdna3.5") != std::string::npos || nameLower.find("gfx115") != std::string::npos ||
        nameLower.find("strix_halo") != std::string::npos || nameLower.find("8060s") != std::string::npos ||
        nameLower.find("8050s") != std::string::npos || nameLower.find("890m") != std::string::npos ||
        nameLower.find("880m") != std::string::npos) {
        return GpuArchitecture::AmdRDNA3_5;
    }
    if (nameLower.find("rdna3") != std::string::npos || nameLower.find("gfx11") != std::string::npos ||
        nameLower.find("7900") != std::string::npos || nameLower.find("7800") != std::string::npos ||
        nameLower.find("7700") != std::string::npos || nameLower.find("7600") != std::string::npos ||
        nameLower.find("rx 7") != std::string::npos || nameLower.find("rx7") != std::string::npos) {
        return GpuArchitecture::AmdRDNA3;
    }
    if (nameLower.find("rdna2") != std::string::npos || nameLower.find("gfx103") != std::string::npos ||
        nameLower.find("vangogh") != std::string::npos || nameLower.find("0405") != std::string::npos ||
        nameLower.find("6950") != std::string::npos || nameLower.find("6900") != std::string::npos ||
        nameLower.find("6800") != std::string::npos || nameLower.find("6700") != std::string::npos ||
        nameLower.find("6600") != std::string::npos || nameLower.find("6500") != std::string::npos ||
        nameLower.find("rx 6") != std::string::npos || nameLower.find("rx6") != std::string::npos) {
        return GpuArchitecture::AmdRDNA2;
    }
    if (nameLower.find("rdna1") != std::string::npos || nameLower.find("gfx101") != std::string::npos ||
        nameLower.find("5700") != std::string::npos || nameLower.find("5600") != std::string::npos ||
        nameLower.find("5500") != std::string::npos || nameLower.find("rx 57") != std::string::npos ||
        nameLower.find("rx 56") != std::string::npos) {
        return GpuArchitecture::AmdRDNA1;
    }
    return GpuArchitecture::Generic;
}
} // namespace

void VulkanContext::selectPhysicalDevice(const Config& config, VkSurfaceKHR surface) {
    auto devices = enumeratePhysicalDevices(m_instance);
    if (devices.empty()) {
        throw std::runtime_error("No Vulkan physical devices found!");
    }

    Logger::info("[{}] Enumerated {} physical Vulkan device(s):", m_contextRole, devices.size());
    for (size_t i = 0; i < devices.size(); ++i) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);
        Logger::info("  [{}] {} (Driver: {}.{}.{})",
                     i, props.deviceName,
                     VK_VERSION_MAJOR(props.apiVersion),
                     VK_VERSION_MINOR(props.apiVersion),
                     VK_VERSION_PATCH(props.apiVersion));
    }

    // Pick GPU by index or prefer discrete RDNA4
    uint32_t selectedIdx = config.gpu_index;
    if (selectedIdx >= devices.size()) {
        Logger::warn("Selected GPU index {} out of range, defaulting to 0", selectedIdx);
        selectedIdx = 0;
    }

    m_physicalDevice = devices[selectedIdx];
    vkGetPhysicalDeviceProperties(m_physicalDevice, &m_deviceProperties);
    m_deviceName = m_deviceProperties.deviceName;

    if (m_deviceProperties.apiVersion < PATHWAYS_MIN_VULKAN_API_VERSION) {
        throw std::runtime_error(std::format(
            "Selected GPU '{}' does not meet the minimum Vulkan 1.4.341+ baseline requirement. Device reports {}.{}.{} (Minimum required: 1.4.341).",
            m_deviceName,
            VK_API_VERSION_MAJOR(m_deviceProperties.apiVersion),
            VK_API_VERSION_MINOR(m_deviceProperties.apiVersion),
            VK_API_VERSION_PATCH(m_deviceProperties.apiVersion)));
    }

    std::string nameLower = m_deviceName;
    std::transform(nameLower.begin(), nameLower.end(), nameLower.begin(), ::tolower);

    if (m_deviceProperties.vendorID == 0x1002 || nameLower.find("amd") != std::string::npos || nameLower.find("radeon") != std::string::npos) {
        // Identify the exact RDNA variant by PCI deviceID (authoritative); the
        // helper falls back to name matching only for unlisted device IDs.
        m_architecture = detectAmdArchitecture(m_deviceProperties.deviceID, nameLower);
    } else if (m_deviceProperties.vendorID == 0x10DE || nameLower.find("nvidia") != std::string::npos || nameLower.find("geforce") != std::string::npos) {
        if (nameLower.find("blackwell") != std::string::npos || nameLower.find("5090") != std::string::npos ||
            nameLower.find("5080") != std::string::npos || nameLower.find("5070") != std::string::npos ||
            nameLower.find("5060") != std::string::npos || nameLower.find("rtx 50") != std::string::npos ||
            nameLower.find("rtx50") != std::string::npos) {
            m_architecture = GpuArchitecture::NvidiaBlackwell;
        } else if (nameLower.find("ada") != std::string::npos || nameLower.find("4090") != std::string::npos ||
                   nameLower.find("4080") != std::string::npos || nameLower.find("4070") != std::string::npos ||
                   nameLower.find("4060") != std::string::npos || nameLower.find("4050") != std::string::npos ||
                   nameLower.find("rtx 40") != std::string::npos || nameLower.find("rtx40") != std::string::npos) {
            m_architecture = GpuArchitecture::NvidiaAda;
        } else if (nameLower.find("ampere") != std::string::npos || nameLower.find("3090") != std::string::npos ||
                   nameLower.find("3080") != std::string::npos || nameLower.find("3070") != std::string::npos ||
                   nameLower.find("3060") != std::string::npos || nameLower.find("3050") != std::string::npos ||
                   nameLower.find("rtx 30") != std::string::npos || nameLower.find("rtx30") != std::string::npos) {
            m_architecture = GpuArchitecture::NvidiaAmpere;
        } else if (nameLower.find("turing") != std::string::npos || nameLower.find("2080") != std::string::npos ||
                   nameLower.find("2070") != std::string::npos || nameLower.find("2060") != std::string::npos ||
                   nameLower.find("rtx 20") != std::string::npos || nameLower.find("rtx20") != std::string::npos ||
                   nameLower.find("titan rtx") != std::string::npos) {
            m_architecture = GpuArchitecture::NvidiaTuring;
        } else {
            m_architecture = GpuArchitecture::Generic;
        }
    } else if (m_deviceProperties.vendorID == 0x8086 || nameLower.find("intel") != std::string::npos || nameLower.find("arc") != std::string::npos) {
        m_architecture = GpuArchitecture::IntelArc;
    } else {
        m_architecture = GpuArchitecture::Generic;
    }

    Logger::info("Identified target hardware: {} ({})", m_deviceName, getArchitectureName());

    // Query Queue Families
    uint32_t queueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &queueFamilyCount, nullptr);
    std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(m_physicalDevice, &queueFamilyCount, queueFamilies.data());

    for (uint32_t i = 0; i < queueFamilyCount; ++i) {
        const auto flags = queueFamilies[i].queueFlags;
        if ((flags & VK_QUEUE_GRAPHICS_BIT) && (flags & VK_QUEUE_COMPUTE_BIT)) {
            m_queueIndices.graphicsComputeFamily = i;
        }
        if ((flags & VK_QUEUE_COMPUTE_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT)) {
            m_queueIndices.asyncComputeFamily = i;
        }
        if ((flags & VK_QUEUE_TRANSFER_BIT) && !(flags & VK_QUEUE_GRAPHICS_BIT) && !(flags & VK_QUEUE_COMPUTE_BIT)) {
            m_queueIndices.transferFamily = i;
        }
    }

    if (m_queueIndices.transferFamily == UINT32_MAX) {
        // Fallback to any queue with transfer and no graphics
        for (uint32_t i = 0; i < queueFamilyCount; ++i) {
            if ((queueFamilies[i].queueFlags & VK_QUEUE_TRANSFER_BIT) &&
                !(queueFamilies[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                m_queueIndices.transferFamily = i;
                break;
            }
        }
    }
    if (m_queueIndices.transferFamily == UINT32_MAX) {
        m_queueIndices.transferFamily = m_queueIndices.graphicsComputeFamily;
    }
    if (m_queueIndices.asyncComputeFamily == UINT32_MAX) {
        m_queueIndices.asyncComputeFamily = m_queueIndices.graphicsComputeFamily;
    }

    Logger::info("Queue Families -> Graphics/Compute: {}, Transfer: {}, Async Compute: {}",
                 m_queueIndices.graphicsComputeFamily,
                 m_queueIndices.transferFamily,
                 m_queueIndices.asyncComputeFamily);

    // Verify surface presentation support if a surface was supplied (CRIT-07)
    if (surface != VK_NULL_HANDLE) {
        VkBool32 presentSupport = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(m_physicalDevice, m_queueIndices.graphicsComputeFamily, surface, &presentSupport);
        if (!presentSupport) {
            bool found = false;
            for (uint32_t i = 0; i < queueFamilyCount; ++i) {
                vkGetPhysicalDeviceSurfaceSupportKHR(m_physicalDevice, i, surface, &presentSupport);
                if (presentSupport) {
                    Logger::info("Queue family {} supports surface presentation", i);
                    found = true;
                    break;
                }
            }
            if (!found) {
                Logger::error("Selected physical device does not support presentation to the provided surface!");
                throw std::runtime_error("No surface presentation support found on selected physical device");
            }
        } else {
            Logger::info("Verified presentation support on graphics/compute queue family {}", m_queueIndices.graphicsComputeFamily);
        }
    }

    // Query Device Extensions
    uint32_t extCount = 0;
    vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availableExtensions(extCount);
    vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &extCount, availableExtensions.data());

    bool hasPciBusInfo = false;
    bool hasAccStruct = false;
    bool hasRayQuery = false;
    bool hasDeferredOps = false;

    for (const auto& ext : availableExtensions) {
        if (std::strcmp(ext.extensionName, VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME) == 0) {
            m_hasDGC = true;
        }
        if (std::strcmp(ext.extensionName, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) == 0) {
            hasAccStruct = true;
        }
        if (std::strcmp(ext.extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0) {
            hasRayQuery = true;
        }
        if (std::strcmp(ext.extensionName, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) == 0) {
            hasDeferredOps = true;
        }
        if (std::strcmp(ext.extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0) {
            hasPciBusInfo = true;
        }
        if (std::strcmp(ext.extensionName, "VK_EXT_external_memory_host") == 0) {
            m_hasExternalMemoryHost = true;
        }
        if (std::strcmp(ext.extensionName, "VK_KHR_external_memory_fd") == 0) {
            m_hasExternalMemoryFd = true;
        }
        if (std::strcmp(ext.extensionName, "VK_EXT_external_memory_dma_buf") == 0) {
            m_hasExternalMemoryDmaBuf = true;
        }
        if (std::strcmp(ext.extensionName, "VK_KHR_external_semaphore_fd") == 0) {
            m_hasExternalSemaphoreFd = true;
        }
        if (std::strcmp(ext.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
            m_hasCooperativeMatrix = true;
        }
#ifdef VK_EXT_mutable_descriptor_type
        if (std::strcmp(ext.extensionName, VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME) == 0) {
            m_hasMutableDescriptorType = true;
        }
#endif
#ifdef VK_EXT_shader_float8
        if (std::strcmp(ext.extensionName, VK_EXT_SHADER_FLOAT8_EXTENSION_NAME) == 0) {
            m_hasShaderFloat8 = true;
        }
#endif
        if (std::strcmp(ext.extensionName, VK_EXT_HDR_METADATA_EXTENSION_NAME) == 0) {
            m_hasHdrMetadata = true;
        }
        if (std::strcmp(ext.extensionName, VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME) == 0) {
            m_hasPositionFetch = true;
        }
#ifdef VK_EXT_descriptor_heap
        if (std::strcmp(ext.extensionName, VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME) == 0) {
            m_hasDescriptorHeap = true;
        }
#endif
#ifdef VK_AMDX_dense_geometry_format
        if (std::strcmp(ext.extensionName, VK_AMDX_DENSE_GEOMETRY_FORMAT_EXTENSION_NAME) == 0) {
            m_hasDenseGeometryFormat = true;
        }
#endif
#ifdef VK_KHR_unified_image_layouts
        if (std::strcmp(ext.extensionName, VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME) == 0) {
            m_hasUnifiedImageLayouts = true;
        }
#endif
#ifdef VK_KHR_compute_shader_derivatives
        if (std::strcmp(ext.extensionName, VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME) == 0) {
            m_hasComputeShaderDerivatives = true;
        }
#endif
        if (std::strcmp(ext.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) {
            m_hasMemoryBudget = true;
        }
#ifdef VK_KHR_pipeline_executable_properties
        if (std::strcmp(ext.extensionName, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) == 0) {
            m_hasPipelineExecutableProperties = true;
        }
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
        if (std::strcmp(ext.extensionName, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME) == 0) {
            m_hasShaderMaximalReconvergence = true;
        }
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
        if (std::strcmp(ext.extensionName, VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME) == 0) {
            m_hasShaderSubgroupUniformControlFlow = true;
        }
#endif
#ifdef _WIN32
        if (std::strcmp(ext.extensionName, "VK_KHR_external_memory_win32") == 0) {
            m_hasExternalMemoryWin32 = true;
        }
        if (std::strcmp(ext.extensionName, "VK_KHR_external_semaphore_win32") == 0) {
            m_hasExternalSemaphoreWin32 = true;
        }
        if (std::strcmp(ext.extensionName, VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME) == 0) {
            m_hasFullScreenExclusive = true;
        }
#endif
    }
    m_hasRayTracing = hasAccStruct && hasRayQuery && hasDeferredOps;
    m_hasRayQuery = hasRayQuery;
    m_hasDeferredOps = hasDeferredOps;

    // Check Subgroup Size Control (Wave32 support) and DGC Properties
    VkPhysicalDeviceSubgroupSizeControlProperties subgroupProps{};
    subgroupProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgcProps{};
    dgcProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT;
    subgroupProps.pNext = &dgcProps;

    m_driverProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
    m_driverProperties.pNext = nullptr;
    dgcProps.pNext = &m_driverProperties;

    VkPhysicalDevicePCIBusInfoPropertiesEXT pciBusProps{};
    pciBusProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;

    void** propNext = &m_driverProperties.pNext;
    if (hasPciBusInfo) {
        *propNext = &pciBusProps;
        propNext = &pciBusProps.pNext;
    }
#ifdef VK_EXT_descriptor_heap
    m_descriptorHeapProperties = {};
    m_descriptorHeapProperties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_PROPERTIES_EXT;
    if (m_hasDescriptorHeap) {
        *propNext = &m_descriptorHeapProperties;
        propNext = &m_descriptorHeapProperties.pNext;
    }
#endif

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);

    // Core-feature structs: authoritative source for BDA / timeline semaphores /
    // dynamic rendering / sync2 capability reporting (no hardcoded assumptions).
    VkPhysicalDeviceVulkan11Features vk11Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    VkPhysicalDeviceVulkan12Features vk12Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan13Features vk13Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan14Features vk14Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES };
    vk11Features.pNext = &vk12Features;
    vk12Features.pNext = &vk13Features;
    vk13Features.pNext = &vk14Features;
    void** featQueryNext = &vk14Features.pNext;

    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR posFetchQuery{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR };
    if (m_hasPositionFetch) {
        *featQueryNext = &posFetchQuery;
        featQueryNext = &posFetchQuery.pNext;
    }
#ifdef VK_KHR_compute_shader_derivatives
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR compDerivQuery{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR };
    if (m_hasComputeShaderDerivatives) {
        *featQueryNext = &compDerivQuery;
        featQueryNext = &compDerivQuery.pNext;
    }
#endif
#ifdef VK_KHR_unified_image_layouts
    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unifiedLayoutsFeatures{};
    unifiedLayoutsFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR;
    if (m_hasUnifiedImageLayouts) {
        *featQueryNext = &unifiedLayoutsFeatures;
        featQueryNext = &unifiedLayoutsFeatures.pNext;
    }
#endif
#ifdef VK_EXT_shader_float8
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8Features{};
    float8Features.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT;
    if (m_hasShaderFloat8) {
        *featQueryNext = &float8Features;
        featQueryNext = &float8Features.pNext;
    }
#endif
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeaturesQuery{};
    coopMatFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (m_hasCooperativeMatrix) {
        *featQueryNext = &coopMatFeaturesQuery;
        featQueryNext = &coopMatFeaturesQuery.pNext;
    }
#ifdef VK_EXT_mutable_descriptor_type
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutableDescFeaturesQuery{};
    mutableDescFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT;
    if (m_hasMutableDescriptorType) {
        *featQueryNext = &mutableDescFeaturesQuery;
        featQueryNext = &mutableDescFeaturesQuery.pNext;
    }
#endif
#ifdef VK_KHR_pipeline_executable_properties
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeExecFeaturesQuery{};
    pipeExecFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR;
    if (m_hasPipelineExecutableProperties) {
        *featQueryNext = &pipeExecFeaturesQuery;
        featQueryNext = &pipeExecFeaturesQuery.pNext;
    }
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxReconvFeaturesQuery{};
    maxReconvFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    if (m_hasShaderMaximalReconvergence) {
        *featQueryNext = &maxReconvFeaturesQuery;
        featQueryNext = &maxReconvFeaturesQuery.pNext;
    }
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR uniformCfFeaturesQuery{};
    uniformCfFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
    if (m_hasShaderSubgroupUniformControlFlow) {
        *featQueryNext = &uniformCfFeaturesQuery;
        featQueryNext = &uniformCfFeaturesQuery.pNext;
    }
#endif
#ifdef VK_EXT_descriptor_heap
    VkPhysicalDeviceDescriptorHeapFeaturesEXT descHeapQuery{};
    descHeapQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT;
    if (m_hasDescriptorHeap) {
        *featQueryNext = &descHeapQuery;
        featQueryNext = &descHeapQuery.pNext;
    }
#endif
    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeaturesQuery{};
    asFeaturesQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    if (m_hasRayTracing) {
        *featQueryNext = &asFeaturesQuery;
        featQueryNext = &asFeaturesQuery.pNext;
    }

    VkPhysicalDeviceFeatures2 feat2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feat2.pNext = &vk11Features;
    vkGetPhysicalDeviceFeatures2(m_physicalDevice, &feat2);

    if (m_hasRayTracing) {
        m_hasAsIndirectBuild = (asFeaturesQuery.accelerationStructureIndirectBuild == VK_TRUE);
    }

    if (m_hasPositionFetch && !posFetchQuery.rayTracingPositionFetch) {
        m_hasPositionFetch = false;
    }
#ifdef VK_KHR_compute_shader_derivatives
    if (m_hasComputeShaderDerivatives) {
        m_hasComputeDerivativeQuads = (compDerivQuery.computeDerivativeGroupQuads == VK_TRUE);
        m_hasComputeDerivativeLinear = (compDerivQuery.computeDerivativeGroupLinear == VK_TRUE);
        if (!m_hasComputeDerivativeQuads && !m_hasComputeDerivativeLinear) {
            m_hasComputeShaderDerivatives = false;
        }
    }
#endif
    if (m_hasCooperativeMatrix && !coopMatFeaturesQuery.cooperativeMatrix) {
        m_hasCooperativeMatrix = false;
    }

#ifdef VK_KHR_unified_image_layouts
    if (m_hasUnifiedImageLayouts && !unifiedLayoutsFeatures.unifiedImageLayouts) {
        m_hasUnifiedImageLayouts = false;
    }
#endif
#ifdef VK_EXT_shader_float8
    if (m_hasShaderFloat8) {
        m_hasShaderFloat8 = (float8Features.shaderFloat8 == VK_TRUE);
        m_hasShaderFloat8CoopMatrix = (float8Features.shaderFloat8CooperativeMatrix == VK_TRUE);
    }
#endif
#ifdef VK_EXT_mutable_descriptor_type
    if (m_hasMutableDescriptorType && !mutableDescFeaturesQuery.mutableDescriptorType) {
        m_hasMutableDescriptorType = false;
    }
#endif
#ifdef VK_KHR_pipeline_executable_properties
    if (m_hasPipelineExecutableProperties && !pipeExecFeaturesQuery.pipelineExecutableInfo) {
        m_hasPipelineExecutableProperties = false;
    }
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (m_hasShaderMaximalReconvergence && !maxReconvFeaturesQuery.shaderMaximalReconvergence) {
        m_hasShaderMaximalReconvergence = false;
    }
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
    if (m_hasShaderSubgroupUniformControlFlow && !uniformCfFeaturesQuery.shaderSubgroupUniformControlFlow) {
        m_hasShaderSubgroupUniformControlFlow = false;
    }
#endif
#ifdef VK_EXT_descriptor_heap
    if (m_hasDescriptorHeap && !descHeapQuery.descriptorHeap) {
        m_hasDescriptorHeap = false;
    }
#endif

    m_coreFeatures = feat2.features;
    m_vk11Features = vk11Features;
    m_vk12Features = vk12Features;
    m_vk13Features = vk13Features;
    m_vk14Features = vk14Features;
    m_dgcProperties = dgcProps;

    if (m_hasCooperativeMatrix) {
        auto pfnGetCoopMatProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            vkGetInstanceProcAddr(m_instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        if (pfnGetCoopMatProps) {
            uint32_t propCount = 0;
            if (pfnGetCoopMatProps(m_physicalDevice, &propCount, nullptr) == VK_SUCCESS && propCount > 0) {
                std::vector<VkCooperativeMatrixPropertiesKHR> coopProps(propCount);
                for (auto& cp : coopProps) {
                    cp = {};
                    cp.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                }
                if (pfnGetCoopMatProps(m_physicalDevice, &propCount, coopProps.data()) == VK_SUCCESS) {
                    for (const auto& cp : coopProps) {
                        if (cp.scope != VK_SCOPE_SUBGROUP_KHR ||
                            cp.MSize != 16u || cp.NSize != 16u || cp.KSize != 16u) {
                            continue;
                        }
                        if (cp.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp.BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                            cp.ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
                            m_hasInt8CoopMatrix = true;
                        }
                        if (cp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            cp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            m_hasFp16CoopMatrix = true;
                        }
#ifdef VK_EXT_shader_float8
                        if (cp.AType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                            cp.BType == VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT &&
                            cp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
                            m_hasFp8CoopMatrix = true;
                        }
#endif
                    }
                }
            }
        }
    }

    Logger::info("Vulkan Driver: {} | Driver ID: {} ({}) | Conformance: {}.{}.{}.{}",
                 m_driverProperties.driverName,
                 static_cast<uint32_t>(m_driverProperties.driverID),
                 m_driverProperties.driverInfo,
                 m_driverProperties.conformanceVersion.major,
                 m_driverProperties.conformanceVersion.minor,
                 m_driverProperties.conformanceVersion.subminor,
                 m_driverProperties.conformanceVersion.patch);

    if (hasPciBusInfo) {
        m_pciLinkInfo.domain = pciBusProps.pciDomain;
        m_pciLinkInfo.bus = pciBusProps.pciBus;
        m_pciLinkInfo.device = pciBusProps.pciDevice;
        m_pciLinkInfo.function = pciBusProps.pciFunction;
        m_pciLinkInfo.bdfString = std::format("{:04x}:{:02x}:{:02x}.{:x}",
                                              m_pciLinkInfo.domain,
                                              m_pciLinkInfo.bus,
                                              m_pciLinkInfo.device,
                                              m_pciLinkInfo.function);
        m_pciLinkInfo.valid = true;
        refreshPciLinkInfo();
        Logger::info("PCI Bus Info: {} | Link: {}", m_pciLinkInfo.bdfString, m_pciLinkInfo.formattedLink);
    }

    if (subgroupProps.minSubgroupSize <= 32 && subgroupProps.maxSubgroupSize >= 32 &&
        (subgroupProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
        m_hasSubgroupSizeControl = true;
    }
    m_subgroupSize = (subgroupProps.minSubgroupSize <= 32 && subgroupProps.maxSubgroupSize >= 32)
                         ? 32
                         : subgroupProps.maxSubgroupSize;

    Logger::info("Device Capabilities -> DGC: {}, Hardware RT (Ray Query): {}, SubgroupSizeControl (Wave32 Compute): {}",
                 m_hasDGC ? "SUPPORTED" : "NOT FOUND",
                 m_hasRayTracing ? "SUPPORTED" : "NOT FOUND",
                 m_hasSubgroupSizeControl ? "SUPPORTED" : "NATIVE (e.g. Wave64)");
    Logger::info("ML / Cooperative Matrix Capabilities -> CoopMatrix: {}, Int8: {}, Float8: {}, WMMA FP16: {}, WMMA Int8: {}, WMMA FP8: {}, MutableDescriptorType: {}",
                 m_hasCooperativeMatrix ? "SUPPORTED" : "NOT FOUND",
                 m_vk12Features.shaderInt8 ? "SUPPORTED" : "NOT FOUND",
                 m_hasShaderFloat8 ? "SUPPORTED" : "NOT FOUND",
                 m_hasFp16CoopMatrix ? "SUPPORTED" : "NOT FOUND",
                 m_hasInt8CoopMatrix ? "SUPPORTED" : "NOT FOUND",
                 m_hasFp8CoopMatrix ? "SUPPORTED" : "NOT FOUND",
                 m_hasMutableDescriptorType ? "SUPPORTED" : "NOT FOUND");
    Logger::info("Resource Layer Capabilities -> DescriptorHeap: {}, UpdateAfterBind: {}, HostImageCopy: {}, DGF: {}, IndirectAS: {}",
                 m_hasDescriptorHeap ? "SUPPORTED" : "NOT FOUND",
                 hasUpdateAfterBind() ? "SUPPORTED" : "NOT FOUND",
                 hasHostImageCopy() ? "SUPPORTED" : "NOT FOUND",
                 m_hasDenseGeometryFormat ? "SUPPORTED" : "NOT FOUND",
                 m_hasAsIndirectBuild ? "SUPPORTED" : "NOT FOUND");
    if (m_hasDGC) {
        if ((dgcProps.supportedIndirectCommandsShaderStagesPipelineBinding & VK_SHADER_STAGE_COMPUTE_BIT) ||
            (dgcProps.supportedIndirectCommandsShaderStagesShaderBinding & VK_SHADER_STAGE_COMPUTE_BIT)) {
            m_hasDgcExecutionSet = true;
        }
        Logger::info("DGC Hardware Limits -> MaxTokens: {}, MaxSequences: {}, MaxStride: {} B, Stages: 0x{:x}, ComputeExecutionSet: {}",
                     dgcProps.maxIndirectCommandsTokenCount,
                     dgcProps.maxIndirectSequenceCount,
                     dgcProps.maxIndirectCommandsIndirectStride,
                     dgcProps.supportedIndirectCommandsShaderStages,
                     m_hasDgcExecutionSet ? "SUPPORTED" : "UNSUPPORTED");
    }
}

void VulkanContext::verifyPhysicalDeviceRequirements() {
    // 1. Mandatory Extension Verification
    std::vector<std::string> missingRequirements;
    if (!m_hasRayTracing) {
        missingRequirements.push_back("Hardware Ray Tracing (VK_KHR_acceleration_structure, VK_KHR_ray_query, VK_KHR_deferred_host_operations)");
    }

    // 2. Hardware Features Pre-Validation via vkGetPhysicalDeviceFeatures2
    VkPhysicalDeviceVulkan14Features feat14{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES };
    VkPhysicalDeviceVulkan13Features feat13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features feat12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    VkPhysicalDeviceVulkan11Features feat11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR featAS{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
    VkPhysicalDeviceRayQueryFeaturesKHR featRQ{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR featPosFetch{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR };
    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT featDGC{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT };

    feat14.pNext = &feat13;
    feat13.pNext = &feat12;
    feat12.pNext = &feat11;
    feat11.pNext = &featAS;
    featAS.pNext = &featRQ;
    featRQ.pNext = &featPosFetch;
    if (m_hasDGC) {
        featPosFetch.pNext = &featDGC;
    }

    VkPhysicalDeviceFeatures2 feat2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feat2.pNext = &feat14;

    vkGetPhysicalDeviceFeatures2(m_physicalDevice, &feat2);

    auto requireFeat = [&](VkBool32 supported, const char* name) {
        if (!supported) missingRequirements.push_back(name);
    };

    // Vulkan 1.4 Core Features
    requireFeat(feat14.shaderSubgroupRotate, "Vulkan 1.4: shaderSubgroupRotate");
    requireFeat(feat14.shaderSubgroupRotateClustered, "Vulkan 1.4: shaderSubgroupRotateClustered");
    requireFeat(feat14.shaderFloatControls2, "Vulkan 1.4: shaderFloatControls2");
    requireFeat(feat14.shaderExpectAssume, "Vulkan 1.4: shaderExpectAssume");
    requireFeat(feat14.dynamicRenderingLocalRead, "Vulkan 1.4: dynamicRenderingLocalRead");
    requireFeat(feat14.maintenance5, "Vulkan 1.4: maintenance5");
    requireFeat(feat14.maintenance6, "Vulkan 1.4: maintenance6");

    // Vulkan 1.3 Core Features
    requireFeat(feat13.dynamicRendering, "Vulkan 1.3: dynamicRendering");
    requireFeat(feat13.synchronization2, "Vulkan 1.3: synchronization2");

    // Vulkan 1.2 Core Features
    requireFeat(feat12.bufferDeviceAddress, "Vulkan 1.2: bufferDeviceAddress");
    requireFeat(feat12.descriptorIndexing, "Vulkan 1.2: descriptorIndexing");
    requireFeat(feat12.runtimeDescriptorArray, "Vulkan 1.2: runtimeDescriptorArray");
    requireFeat(feat12.descriptorBindingPartiallyBound, "Vulkan 1.2: descriptorBindingPartiallyBound");
    requireFeat(feat12.descriptorBindingVariableDescriptorCount, "Vulkan 1.2: descriptorBindingVariableDescriptorCount");
    requireFeat(feat12.shaderSampledImageArrayNonUniformIndexing, "Vulkan 1.2: shaderSampledImageArrayNonUniformIndexing");
    requireFeat(feat12.scalarBlockLayout, "Vulkan 1.2: scalarBlockLayout");
    requireFeat(feat12.timelineSemaphore, "Vulkan 1.2: timelineSemaphore");
    requireFeat(feat12.vulkanMemoryModel, "Vulkan 1.2: vulkanMemoryModel");
    requireFeat(feat12.vulkanMemoryModelDeviceScope, "Vulkan 1.2: vulkanMemoryModelDeviceScope");
    requireFeat(feat12.shaderFloat16, "Vulkan 1.2: shaderFloat16");
    requireFeat(feat12.shaderInt8, "Vulkan 1.2: shaderInt8");
    requireFeat(feat12.storageBuffer8BitAccess, "Vulkan 1.2: storageBuffer8BitAccess");
    requireFeat(feat12.uniformAndStorageBuffer8BitAccess, "Vulkan 1.2: uniformAndStorageBuffer8BitAccess");

    // Vulkan 1.1 Core Features
    requireFeat(feat11.storageBuffer16BitAccess, "Vulkan 1.1: storageBuffer16BitAccess");
    requireFeat(feat11.uniformAndStorageBuffer16BitAccess, "Vulkan 1.1: uniformAndStorageBuffer16BitAccess");
    requireFeat(feat11.variablePointersStorageBuffer, "Vulkan 1.1: variablePointersStorageBuffer");
    requireFeat(feat11.variablePointers, "Vulkan 1.1: variablePointers");

    // Vulkan 1.0 Core Features
    requireFeat(feat2.features.samplerAnisotropy, "Vulkan 1.0: samplerAnisotropy");
    requireFeat(feat2.features.shaderInt64, "Vulkan 1.0: shaderInt64");
    requireFeat(feat2.features.shaderStorageImageWriteWithoutFormat, "Vulkan 1.0: shaderStorageImageWriteWithoutFormat");
    requireFeat(feat2.features.shaderStorageImageReadWithoutFormat, "Vulkan 1.0: shaderStorageImageReadWithoutFormat");
    // Required for VK_FORMAT_R8G8_UNORM dual-channel storage images
    requireFeat(feat2.features.shaderStorageImageExtendedFormats, "Vulkan 1.0: shaderStorageImageExtendedFormats");

    // Hardware Ray Tracing Features
    requireFeat(featAS.accelerationStructure, "Ray Tracing: accelerationStructure");
    requireFeat(featRQ.rayQuery, "Ray Tracing: rayQuery");

    // DGC Features (optional unless --dgc-execset is explicitly requested)
    if (m_hasDGC && (!featDGC.deviceGeneratedCommands || !featDGC.dynamicGeneratedPipelineLayout)) {
        m_hasDGC = false;
        m_hasDgcExecutionSet = false;
    }
    if (!m_hasDGC) {
        if (Config::dgcExecSetRequested()) {
            missingRequirements.push_back("Device Generated Commands (VK_EXT_device_generated_commands) required by --dgc-execset");
            Logger::error("================================================================================");
            Logger::error("  [FATAL] Hardware Device Generated Commands (DGC) is unsupported on '{}'", m_deviceName);
            Logger::error("  --dgc-execset requires VK_EXT_device_generated_commands and dynamicGeneratedPipelineLayout.");
            Logger::error("  Re-run without --dgc-execset to use Pure Indirect Wavefront (vkCmdDispatchIndirect).");
            Logger::error("================================================================================");
        } else {
            Logger::info("[{}] VK_EXT_device_generated_commands unavailable on '{}'; using Pure Indirect Wavefront (vkCmdDispatchIndirect).",
                         m_contextRole, m_deviceName);
        }
    }

    if (!missingRequirements.empty()) {
        std::string err = std::format("GPU '{}' lacks required Vulkan 1.4 baseline capability/feature(s):\n", m_deviceName);
        for (const auto& item : missingRequirements) {
            err += "  - " + item + "\n";
        }
        throw std::runtime_error(err);
    }
    Logger::info("[{}] Verified all Vulkan 1.4 (1.4.341+) baseline hardware features and extensions on '{}'.", m_contextRole, m_deviceName);
}

void VulkanContext::refreshPciLinkInfo() {
#ifdef __linux__
    if (!m_pciLinkInfo.valid || m_pciLinkInfo.bdfString.empty()) {
        // Fallback: enumerate /sys/class/drm to find device matching vendor/device ID
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator("/sys/class/drm", ec)) {
            std::string fname = entry.path().filename().string();
            if (fname.rfind("card", 0) == 0 && fname.find('-') == std::string::npos) {
                std::string devPath = entry.path().string() + "/device";
                std::ifstream vFile(devPath + "/vendor");
                std::ifstream dFile(devPath + "/device");
                std::string vStr, dStr;
                if (vFile >> vStr && dFile >> dStr) {
                    try {
                        uint32_t venId = std::stoul(vStr, nullptr, 16);
                        uint32_t devId = std::stoul(dStr, nullptr, 16);
                        if (venId == m_deviceProperties.vendorID && devId == m_deviceProperties.deviceID) {
                            std::ifstream ueventFile(devPath + "/uevent");
                            std::string uline;
                            while (std::getline(ueventFile, uline)) {
                                if (uline.rfind("PCI_SLOT_NAME=", 0) == 0) {
                                    m_pciLinkInfo.bdfString = uline.substr(14);
                                    m_pciLinkInfo.valid = true;
                                    break;
                                }
                            }
                            if (m_pciLinkInfo.valid) break;
                        }
                    } catch (...) {}
                }
            }
        }
    }

    if (!m_pciLinkInfo.valid || m_pciLinkInfo.bdfString.empty()) {
        m_pciLinkInfo.formattedLink = "PCIe N/A";
        return;
    }

    std::string pciDir = "/sys/bus/pci/devices/" + m_pciLinkInfo.bdfString;
    std::error_code ec;
    if (!std::filesystem::exists(pciDir, ec)) {
        m_pciLinkInfo.formattedLink = "PCIe (Sysfs N/A)";
        return;
    }

    auto readFileTrim = [](const std::string& path) -> std::string {
        std::ifstream file(path);
        if (!file.is_open()) return "";
        std::string line;
        if (std::getline(file, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
                line.pop_back();
            }
            if (line.size() > 5 && line.substr(line.size() - 5) == " PCIe") {
                line.resize(line.size() - 5);
            }
            return line;
        }
        return "";
    };

    // 1. Check pp_dpm_pcie for active PHY link state on AMD GPUs
    std::string dpmPath = pciDir + "/pp_dpm_pcie";
    bool gotDpm = false;
    std::ifstream dpmFile(dpmPath);
    if (dpmFile.is_open()) {
        std::string line;
        while (std::getline(dpmFile, line)) {
            if (line.find('*') != std::string::npos) {
                // e.g. "1: 16.0GT/s, x16 616Mhz *" or "1: 16.0GT/s, x8 616Mhz *"
                size_t gtPos = line.find("GT/s");
                if (gtPos != std::string::npos) {
                    size_t start = gtPos;
                    while (start > 0 && (std::isdigit(line[start - 1]) || line[start - 1] == '.' || line[start - 1] == ' ')) {
                        start--;
                    }
                    while (start < gtPos && line[start] == ' ') start++;
                    std::string spd = line.substr(start, gtPos + 4 - start);
                    if (spd.find("GT/s") != std::string::npos && spd.find(" GT/s") == std::string::npos) {
                        size_t pos = spd.find("GT/s");
                        spd = spd.substr(0, pos) + " GT/s";
                    }
                    m_pciLinkInfo.currentSpeed = spd;
                }

                size_t xPos = line.find(", x");
                if (xPos != std::string::npos) {
                    size_t wStart = xPos + 3;
                    size_t wEnd = wStart;
                    while (wEnd < line.size() && std::isdigit(line[wEnd])) {
                        wEnd++;
                    }
                    if (wEnd > wStart) {
                        try {
                            m_pciLinkInfo.currentWidth = std::stoul(line.substr(wStart, wEnd - wStart));
                            gotDpm = true;
                        } catch (...) {}
                    }
                }
                break;
            }
        }
    }

    // 2. Fallback to current_link_speed and current_link_width if pp_dpm_pcie was not present
    if (!gotDpm) {
        m_pciLinkInfo.currentSpeed = readFileTrim(pciDir + "/current_link_speed");
        std::string curWidthStr = readFileTrim(pciDir + "/current_link_width");
        try {
            if (!curWidthStr.empty()) m_pciLinkInfo.currentWidth = std::stoul(curWidthStr);
        } catch (...) {}
    }

    // 3. Read max capabilities
    m_pciLinkInfo.maxSpeed = readFileTrim(pciDir + "/max_link_speed");
    std::string maxWidthStr = readFileTrim(pciDir + "/max_link_width");
    try {
        if (!maxWidthStr.empty()) m_pciLinkInfo.maxWidth = std::stoul(maxWidthStr);
    } catch (...) {}

    auto getGenName = [](const std::string& speed) -> std::string {
        if (speed.find("32.0 GT/s") != std::string::npos || speed.find("32.0GT/s") != std::string::npos) return "PCIe 5.0";
        if (speed.find("16.0 GT/s") != std::string::npos || speed.find("16.0GT/s") != std::string::npos) return "PCIe 4.0";
        if (speed.find("8.0 GT/s") != std::string::npos || speed.find("8.0GT/s") != std::string::npos) return "PCIe 3.0";
        if (speed.find("5.0 GT/s") != std::string::npos || speed.find("5.0GT/s") != std::string::npos) return "PCIe 2.0";
        if (speed.find("2.5 GT/s") != std::string::npos || speed.find("2.5GT/s") != std::string::npos) return "PCIe 1.0";
        return "PCIe";
    };

    m_pciLinkInfo.generationName = getGenName(m_pciLinkInfo.currentSpeed);
    m_pciLinkInfo.maxGenerationName = getGenName(m_pciLinkInfo.maxSpeed);

    // 4. Identify link configuration (bifurcated slot width vs device maximum capability)
    std::string reason;
    if (m_pciLinkInfo.maxWidth > 0 && m_pciLinkInfo.currentWidth > 0 && m_pciLinkInfo.currentWidth < m_pciLinkInfo.maxWidth) {
        reason = std::format("Slot allocated x{} lanes via platform bifurcation/storage (Device supports up to x{})", m_pciLinkInfo.currentWidth, m_pciLinkInfo.maxWidth);
    }
    if (!m_pciLinkInfo.maxGenerationName.empty() && !m_pciLinkInfo.generationName.empty() &&
        m_pciLinkInfo.generationName != "PCIe" && m_pciLinkInfo.maxGenerationName != "PCIe" &&
        m_pciLinkInfo.generationName != m_pciLinkInfo.maxGenerationName) {
        std::string speedMsg = std::format("Platform link negotiated at {} (Device supports {})",
                                           m_pciLinkInfo.generationName, m_pciLinkInfo.maxGenerationName);
        if (reason.empty()) {
            reason = speedMsg;
        } else {
            reason += "; " + speedMsg;
        }
    }
    m_pciLinkInfo.isDegraded = !reason.empty();
    m_pciLinkInfo.degradationReason = reason;

    if (m_pciLinkInfo.currentWidth > 0 && !m_pciLinkInfo.currentSpeed.empty()) {
        if (m_pciLinkInfo.maxWidth > 0 && !m_pciLinkInfo.maxGenerationName.empty()) {
            m_pciLinkInfo.formattedLink = std::format("{} x{} (Max: {} x{})",
                m_pciLinkInfo.generationName,
                m_pciLinkInfo.currentWidth,
                m_pciLinkInfo.maxGenerationName,
                m_pciLinkInfo.maxWidth);
        } else {
            m_pciLinkInfo.formattedLink = std::format("{} x{}",
                m_pciLinkInfo.generationName,
                m_pciLinkInfo.currentWidth);
        }
    } else {
        m_pciLinkInfo.formattedLink = "PCIe Unknown";
    }

    // Locate hwmon directory under pciDir/hwmon
    std::string hwmonBase = pciDir + "/hwmon";
    if (std::filesystem::exists(hwmonBase, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(hwmonBase, ec)) {
            if (entry.is_directory() && entry.path().filename().string().rfind("hwmon", 0) == 0) {
                m_pciLinkInfo.hwmonPath = entry.path().string();
                break;
            }
        }
    }
#else
    m_pciLinkInfo.formattedLink = "PCIe (Non-Linux)";
#endif
}

void VulkanContext::createLogicalDevice(const Config& config) {
    std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
    float queuePriority = 1.0f;

    std::vector<uint32_t> uniqueFamilies;
    auto addUnique = [&](uint32_t fam) {
        if (fam != UINT32_MAX && std::find(uniqueFamilies.begin(), uniqueFamilies.end(), fam) == uniqueFamilies.end()) {
            uniqueFamilies.push_back(fam);
        }
    };
    addUnique(m_queueIndices.graphicsComputeFamily);
    addUnique(m_queueIndices.transferFamily);
    addUnique(m_queueIndices.asyncComputeFamily);

    for (uint32_t family : uniqueFamilies) {
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &queuePriority;
        queueCreateInfos.push_back(qci);
    }


    // Device extensions
    std::vector<const char*> deviceExtensions;
    if (!config.headless) {
        deviceExtensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        if (m_hasHdrMetadata) {
            deviceExtensions.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME);
        }
#ifdef _WIN32
        if (m_hasFullScreenExclusive) {
            deviceExtensions.push_back(VK_EXT_FULL_SCREEN_EXCLUSIVE_EXTENSION_NAME);
        }
#endif
    }
    if (m_hasRayTracing) {
        deviceExtensions.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        deviceExtensions.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    }
    if (m_hasDGC) {
        deviceExtensions.push_back(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME);
    }
    if (m_hasExternalMemoryHost) {
        deviceExtensions.push_back("VK_EXT_external_memory_host");
    }
    if (m_hasExternalMemoryFd) {
        deviceExtensions.push_back("VK_KHR_external_memory_fd");
    }
    if (m_hasExternalMemoryDmaBuf) {
        deviceExtensions.push_back("VK_EXT_external_memory_dma_buf");
    }
    if (m_hasExternalSemaphoreFd) {
        deviceExtensions.push_back("VK_KHR_external_semaphore_fd");
    }
    if (m_hasCooperativeMatrix) {
        deviceExtensions.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    }
#ifdef VK_EXT_mutable_descriptor_type
    if (m_hasMutableDescriptorType) {
        deviceExtensions.push_back(VK_EXT_MUTABLE_DESCRIPTOR_TYPE_EXTENSION_NAME);
    }
#endif
#ifdef VK_EXT_shader_float8
    if (m_hasShaderFloat8) {
        deviceExtensions.push_back(VK_EXT_SHADER_FLOAT8_EXTENSION_NAME);
    }
#endif
    if (m_hasPositionFetch) {
        deviceExtensions.push_back(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    }
#ifdef VK_KHR_unified_image_layouts
    if (m_hasUnifiedImageLayouts) {
        deviceExtensions.push_back(VK_KHR_UNIFIED_IMAGE_LAYOUTS_EXTENSION_NAME);
    }
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (m_hasComputeShaderDerivatives) {
        deviceExtensions.push_back(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME);
    }
#endif
    if (m_hasMemoryBudget) {
        deviceExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
#ifdef VK_KHR_pipeline_executable_properties
    if (m_hasPipelineExecutableProperties) {
        deviceExtensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    }
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (m_hasShaderMaximalReconvergence) {
        deviceExtensions.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    }
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
    if (m_hasShaderSubgroupUniformControlFlow) {
        deviceExtensions.push_back(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
    }
#endif
#ifdef VK_EXT_descriptor_heap
    if (m_hasDescriptorHeap) {
        deviceExtensions.push_back(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME);
    }
#endif
#ifdef VK_AMDX_dense_geometry_format
    if (m_hasDenseGeometryFormat) {
        deviceExtensions.push_back(VK_AMDX_DENSE_GEOMETRY_FORMAT_EXTENSION_NAME);
    }
#endif
#ifdef _WIN32
    if (m_hasExternalMemoryWin32) {
        deviceExtensions.push_back("VK_KHR_external_memory_win32");
    }
    if (m_hasExternalSemaphoreWin32) {
        deviceExtensions.push_back("VK_KHR_external_semaphore_win32");
    }
#endif

    // Vulkan 1.4 / 1.3 / 1.2 Features chaining
    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR featuresPositionFetch{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR };
#ifdef VK_KHR_unified_image_layouts
    VkPhysicalDeviceUnifiedImageLayoutsFeaturesKHR unifiedLayoutFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_UNIFIED_IMAGE_LAYOUTS_FEATURES_KHR };
#endif
#ifdef VK_KHR_compute_shader_derivatives
    VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR computeDerivativesFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR };
#endif
#ifdef VK_EXT_shader_float8
    VkPhysicalDeviceShaderFloat8FeaturesEXT float8Features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT };
#endif
#ifdef VK_EXT_mutable_descriptor_type
    VkPhysicalDeviceMutableDescriptorTypeFeaturesEXT mutableDescFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT };
#endif
#ifdef VK_KHR_pipeline_executable_properties
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pipeExecFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR };
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR maxReconvFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR };
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR uniformCfFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR };
#endif
#ifdef VK_EXT_descriptor_heap
    VkPhysicalDeviceDescriptorHeapFeaturesEXT descHeapFeatures{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_HEAP_FEATURES_EXT };
#endif

    VkPhysicalDeviceVulkan14Features features14{};
    features14.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
    features14.shaderSubgroupRotate = VK_TRUE;
    features14.shaderSubgroupRotateClustered = VK_TRUE;
    features14.shaderFloatControls2 = VK_TRUE;
    features14.shaderExpectAssume = VK_TRUE;
    features14.dynamicRenderingLocalRead = VK_TRUE;
    features14.maintenance5 = VK_TRUE;
    features14.maintenance6 = VK_TRUE;
    features14.pushDescriptor = m_vk14Features.pushDescriptor;
    features14.hostImageCopy = m_vk14Features.hostImageCopy;

    VkPhysicalDeviceVulkan13Features features13{};
    features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    features13.dynamicRendering = VK_TRUE;
    features13.synchronization2 = VK_TRUE;
    features13.maintenance4 = m_vk13Features.maintenance4;
    features13.shaderIntegerDotProduct = m_vk13Features.shaderIntegerDotProduct;
    features13.shaderDemoteToHelperInvocation = m_vk13Features.shaderDemoteToHelperInvocation;
    features13.shaderZeroInitializeWorkgroupMemory = m_vk13Features.shaderZeroInitializeWorkgroupMemory;
    if (m_hasSubgroupSizeControl) {
        features13.subgroupSizeControl = VK_TRUE;
        features13.computeFullSubgroups = VK_TRUE;
    }
    features13.pNext = &features14;

    VkPhysicalDeviceVulkan12Features features12{};
    features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    features12.bufferDeviceAddress = VK_TRUE;
    features12.descriptorIndexing = VK_TRUE;
    features12.runtimeDescriptorArray = VK_TRUE;
    features12.descriptorBindingPartiallyBound = VK_TRUE;
    features12.descriptorBindingVariableDescriptorCount = VK_TRUE;
    features12.descriptorBindingSampledImageUpdateAfterBind = m_vk12Features.descriptorBindingSampledImageUpdateAfterBind;
    features12.descriptorBindingStorageImageUpdateAfterBind = m_vk12Features.descriptorBindingStorageImageUpdateAfterBind;
    features12.descriptorBindingStorageBufferUpdateAfterBind = m_vk12Features.descriptorBindingStorageBufferUpdateAfterBind;
    features12.descriptorBindingUniformBufferUpdateAfterBind = m_vk12Features.descriptorBindingUniformBufferUpdateAfterBind;
    features12.descriptorBindingUpdateUnusedWhilePending = m_vk12Features.descriptorBindingUpdateUnusedWhilePending;
    features12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    features12.shaderStorageBufferArrayNonUniformIndexing = m_vk12Features.shaderStorageBufferArrayNonUniformIndexing;
    features12.shaderStorageImageArrayNonUniformIndexing = m_vk12Features.shaderStorageImageArrayNonUniformIndexing;
    features12.shaderUniformBufferArrayNonUniformIndexing = m_vk12Features.shaderUniformBufferArrayNonUniformIndexing;
    features12.shaderSubgroupExtendedTypes = m_vk12Features.shaderSubgroupExtendedTypes;
    features12.subgroupBroadcastDynamicId = m_vk12Features.subgroupBroadcastDynamicId;
    features12.scalarBlockLayout = VK_TRUE;
    features12.timelineSemaphore = VK_TRUE;
    features12.vulkanMemoryModel = VK_TRUE;
    features12.vulkanMemoryModelDeviceScope = VK_TRUE;
    features12.shaderFloat16 = VK_TRUE;
    features12.shaderInt8 = VK_TRUE;
    features12.storageBuffer8BitAccess = VK_TRUE;
    features12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    features12.storagePushConstant8 = m_vk12Features.storagePushConstant8;
    features12.pNext = &features13;

    VkPhysicalDeviceVulkan11Features features11{};
    features11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    features11.storageBuffer16BitAccess = VK_TRUE;
    features11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    features11.storagePushConstant16 = m_vk11Features.storagePushConstant16;
    features11.variablePointersStorageBuffer = VK_TRUE;
    features11.variablePointers = VK_TRUE;
    features11.pNext = &features12;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeatures{};
    asFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    asFeatures.accelerationStructure = VK_TRUE;
    asFeatures.accelerationStructureIndirectBuild = m_hasAsIndirectBuild ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeatures{};
    rayQueryFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    rayQueryFeatures.rayQuery = VK_TRUE;

    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgcFeatures{};
    dgcFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT;
    dgcFeatures.deviceGeneratedCommands = VK_TRUE;
    dgcFeatures.dynamicGeneratedPipelineLayout = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coopMatFeatures{};
    coopMatFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coopMatFeatures.cooperativeMatrix = VK_TRUE;

    void** pNextChain = &features14.pNext;
    auto appendFeature = [&](auto& featureStruct) {
        featureStruct.pNext = nullptr;
        *pNextChain = &featureStruct;
        pNextChain = &featureStruct.pNext;
    };

    if (m_hasDGC) {
        appendFeature(dgcFeatures);
    }
    if (m_hasRayTracing) {
        appendFeature(rayQueryFeatures);
        appendFeature(asFeatures);
    }
    if (m_hasPositionFetch) {
        featuresPositionFetch.rayTracingPositionFetch = VK_TRUE;
        appendFeature(featuresPositionFetch);
    }
    if (m_hasCooperativeMatrix) {
        appendFeature(coopMatFeatures);
    }
#ifdef VK_EXT_shader_float8
    if (m_hasShaderFloat8) {
        float8Features.shaderFloat8 = VK_TRUE;
        float8Features.shaderFloat8CooperativeMatrix = m_hasShaderFloat8CoopMatrix ? VK_TRUE : VK_FALSE;
        appendFeature(float8Features);
    }
#endif
#ifdef VK_EXT_mutable_descriptor_type
    if (m_hasMutableDescriptorType) {
        mutableDescFeatures.mutableDescriptorType = VK_TRUE;
        appendFeature(mutableDescFeatures);
    }
#endif
#ifdef VK_KHR_unified_image_layouts
    if (m_hasUnifiedImageLayouts) {
        unifiedLayoutFeatures.unifiedImageLayouts = VK_TRUE;
        appendFeature(unifiedLayoutFeatures);
    }
#endif
#ifdef VK_KHR_compute_shader_derivatives
    if (m_hasComputeShaderDerivatives) {
        computeDerivativesFeatures.computeDerivativeGroupQuads = m_hasComputeDerivativeQuads ? VK_TRUE : VK_FALSE;
        computeDerivativesFeatures.computeDerivativeGroupLinear = m_hasComputeDerivativeLinear ? VK_TRUE : VK_FALSE;
        appendFeature(computeDerivativesFeatures);
    }
#endif
#ifdef VK_KHR_pipeline_executable_properties
    if (m_hasPipelineExecutableProperties) {
        pipeExecFeatures.pipelineExecutableInfo = VK_TRUE;
        appendFeature(pipeExecFeatures);
    }
#endif
#ifdef VK_KHR_shader_maximal_reconvergence
    if (m_hasShaderMaximalReconvergence) {
        maxReconvFeatures.shaderMaximalReconvergence = VK_TRUE;
        appendFeature(maxReconvFeatures);
    }
#endif
#ifdef VK_KHR_shader_subgroup_uniform_control_flow
    if (m_hasShaderSubgroupUniformControlFlow) {
        uniformCfFeatures.shaderSubgroupUniformControlFlow = VK_TRUE;
        appendFeature(uniformCfFeatures);
    }
#endif
#ifdef VK_EXT_descriptor_heap
    if (m_hasDescriptorHeap) {
        descHeapFeatures.descriptorHeap = VK_TRUE;
        descHeapFeatures.descriptorHeapCaptureReplay = VK_FALSE;
        appendFeature(descHeapFeatures);
    }
#endif

    VkPhysicalDeviceFeatures2 deviceFeatures2{};
    deviceFeatures2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    deviceFeatures2.features.samplerAnisotropy = VK_TRUE;
    deviceFeatures2.features.shaderInt64 = VK_TRUE;
    deviceFeatures2.features.shaderInt16 = m_coreFeatures.shaderInt16;
    deviceFeatures2.features.shaderImageGatherExtended = m_coreFeatures.shaderImageGatherExtended;
    deviceFeatures2.features.shaderStorageImageWriteWithoutFormat = VK_TRUE;
    deviceFeatures2.features.shaderStorageImageReadWithoutFormat = VK_TRUE;
    // ReBLUR v2 denoiser writes compact guide targets (e.g. VK_FORMAT_R8_UNORM / packed formats)
    deviceFeatures2.features.shaderStorageImageExtendedFormats = VK_TRUE;
    deviceFeatures2.pNext = &features11;

    VkDeviceCreateInfo deviceCreateInfo{};
    deviceCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceCreateInfo.queueCreateInfoCount = static_cast<uint32_t>(queueCreateInfos.size());
    deviceCreateInfo.pQueueCreateInfos = queueCreateInfos.data();
    deviceCreateInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size());
    deviceCreateInfo.ppEnabledExtensionNames = deviceExtensions.data();
    deviceCreateInfo.pNext = &deviceFeatures2;

    VkResult res = vkCreateDevice(m_physicalDevice, &deviceCreateInfo, nullptr, &m_device);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to create Vulkan logical device! Result: " + std::to_string(res));
    }

    vkGetDeviceQueue(m_device, m_queueIndices.graphicsComputeFamily, 0, &m_graphicsQueue);
    vkGetDeviceQueue(m_device, m_queueIndices.transferFamily, 0, &m_transferQueue);
    if (m_queueIndices.asyncComputeFamily != UINT32_MAX) {
        vkGetDeviceQueue(m_device, m_queueIndices.asyncComputeFamily, 0, &m_asyncComputeQueue);
    } else {
        m_asyncComputeQueue = m_graphicsQueue;
    }

    if (m_hasExternalSemaphoreFd) {
        pfnGetSemaphoreFdKHR = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(m_device, "vkGetSemaphoreFdKHR");
        pfnImportSemaphoreFdKHR = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(m_device, "vkImportSemaphoreFdKHR");
    }
    if (m_hasExternalMemoryFd) {
        pfnGetMemoryFdKHR = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(m_device, "vkGetMemoryFdKHR");
        pfnGetMemoryFdPropertiesKHR = (PFN_vkGetMemoryFdPropertiesKHR)vkGetDeviceProcAddr(m_device, "vkGetMemoryFdPropertiesKHR");
    }
    if (!config.headless && m_hasHdrMetadata) {
        pfnVkSetHdrMetadataEXT = (PFN_vkSetHdrMetadataEXT)vkGetDeviceProcAddr(m_device, "vkSetHdrMetadataEXT");
    }
#ifdef _WIN32
    if (!config.headless && m_hasFullScreenExclusive) {
        pfnVkAcquireFullScreenExclusiveModeEXT = (PFN_vkAcquireFullScreenExclusiveModeEXT)vkGetDeviceProcAddr(m_device, "vkAcquireFullScreenExclusiveModeEXT");
        pfnVkReleaseFullScreenExclusiveModeEXT = (PFN_vkReleaseFullScreenExclusiveModeEXT)vkGetDeviceProcAddr(m_device, "vkReleaseFullScreenExclusiveModeEXT");
    }
    if (m_hasExternalSemaphoreWin32) {
        pfnGetSemaphoreWin32HandleKHR = (PFN_vkGetSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(m_device, "vkGetSemaphoreWin32HandleKHR");
        pfnImportSemaphoreWin32HandleKHR = (PFN_vkImportSemaphoreWin32HandleKHR)vkGetDeviceProcAddr(m_device, "vkImportSemaphoreWin32HandleKHR");
    }
    if (m_hasExternalMemoryWin32) {
        pfnGetMemoryWin32HandleKHR = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(m_device, "vkGetMemoryWin32HandleKHR");
        pfnGetMemoryWin32HandlePropertiesKHR = (PFN_vkGetMemoryWin32HandlePropertiesKHR)vkGetDeviceProcAddr(m_device, "vkGetMemoryWin32HandlePropertiesKHR");
    }
#endif
#ifdef VK_EXT_descriptor_heap
    if (m_hasDescriptorHeap) {
        pfnGetPhysicalDeviceDescriptorSizeEXT = (PFN_vkGetPhysicalDeviceDescriptorSizeEXT)vkGetInstanceProcAddr(m_instance, "vkGetPhysicalDeviceDescriptorSizeEXT");
        pfnWriteResourceDescriptorsEXT = (PFN_vkWriteResourceDescriptorsEXT)vkGetDeviceProcAddr(m_device, "vkWriteResourceDescriptorsEXT");
        pfnWriteSamplerDescriptorsEXT = (PFN_vkWriteSamplerDescriptorsEXT)vkGetDeviceProcAddr(m_device, "vkWriteSamplerDescriptorsEXT");
        pfnCmdBindResourceHeapEXT = (PFN_vkCmdBindResourceHeapEXT)vkGetDeviceProcAddr(m_device, "vkCmdBindResourceHeapEXT");
        pfnCmdBindSamplerHeapEXT = (PFN_vkCmdBindSamplerHeapEXT)vkGetDeviceProcAddr(m_device, "vkCmdBindSamplerHeapEXT");
        pfnCmdPushDataEXT = (PFN_vkCmdPushDataEXT)vkGetDeviceProcAddr(m_device, "vkCmdPushDataEXT");
    }
#endif
}

void VulkanContext::initVMA() {
    VmaVulkanFunctions vulkanFunctions{};
    vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo allocatorCreateInfo{};
    allocatorCreateInfo.vulkanApiVersion = VK_API_VERSION_1_4;
    allocatorCreateInfo.physicalDevice = m_physicalDevice;
    allocatorCreateInfo.device = m_device;
    allocatorCreateInfo.instance = m_instance;
    allocatorCreateInfo.pVulkanFunctions = &vulkanFunctions;
    allocatorCreateInfo.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    if (m_hasMemoryBudget) {
        allocatorCreateInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
    }

    VkResult res = vmaCreateAllocator(&allocatorCreateInfo, &m_allocator);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("Failed to initialize Vulkan Memory Allocator (VMA)!");
    }
    Logger::info("VMA Allocator initialized successfully (VK_EXT_memory_budget: {}).",
                 m_hasMemoryBudget ? "enabled" : "disabled");
}

void VulkanContext::initPipelineCache() {
    if (m_device == VK_NULL_HANDLE) {
        return;
    }

    std::filesystem::path cacheDir;
    if (const char* envDir = std::getenv("PATHWAYS_PIPELINE_CACHE_DIR"); envDir && envDir[0] != '\0') {
        cacheDir = envDir;
    } else {
#ifdef _WIN32
        if (const char* localAppData = std::getenv("LOCALAPPDATA"); localAppData && localAppData[0] != '\0') {
            cacheDir = std::filesystem::path(localAppData) / "pathways";
        }
#else
        if (const char* xdgCache = std::getenv("XDG_CACHE_HOME"); xdgCache && xdgCache[0] != '\0') {
            cacheDir = std::filesystem::path(xdgCache) / "pathways";
        } else if (const char* home = std::getenv("HOME"); home && home[0] != '\0') {
            cacheDir = std::filesystem::path(home) / ".cache" / "pathways";
        }
#endif
    }

    std::vector<uint8_t> initialData;
    if (!cacheDir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cacheDir, ec);
        if (!ec) {
            std::filesystem::path cachePath = cacheDir / std::format(
                "vk_pipeline_cache_{:04x}_{:04x}_{:08x}.bin",
                m_deviceProperties.vendorID,
                m_deviceProperties.deviceID,
                m_deviceProperties.driverVersion
            );
            m_pipelineCachePath = cachePath.string();
            std::ifstream f(cachePath, std::ios::binary | std::ios::ate);
            if (f.is_open()) {
                const std::streamsize sz = f.tellg();
                if (sz > 0) {
                    initialData.resize(static_cast<size_t>(sz));
                    f.seekg(0, std::ios::beg);
                    if (!f.read(reinterpret_cast<char*>(initialData.data()), sz)) {
                        initialData.clear();
                    }
                }
            }
        }
    }

    m_lastSavedPipelineCacheBytes = initialData.size();

    VkPipelineCacheCreateInfo cacheInfo{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
    cacheInfo.initialDataSize = initialData.size();
    cacheInfo.pInitialData = initialData.empty() ? nullptr : initialData.data();

    if (vkCreatePipelineCache(m_device, &cacheInfo, nullptr, &m_pipelineCache) != VK_SUCCESS) {
        m_pipelineCache = VK_NULL_HANDLE;
        Logger::warn("[{}] Failed to create VkPipelineCache; proceeding with uncached pipeline creation.", m_contextRole);
        return;
    }

    if (!initialData.empty()) {
        Logger::info("[{}] Loaded Vulkan pipeline cache ({:.1f} KB) from '{}'.",
                     m_contextRole, static_cast<double>(initialData.size()) / 1024.0, m_pipelineCachePath);
    } else if (!m_pipelineCachePath.empty()) {
        Logger::info("[{}] Initialized empty Vulkan pipeline cache (target: '{}').", m_contextRole, m_pipelineCachePath);
    }
}

void VulkanContext::savePipelineCache() const {
    if (m_device == VK_NULL_HANDLE || m_pipelineCache == VK_NULL_HANDLE || m_pipelineCachePath.empty()) {
        return;
    }

    size_t cacheBytes = 0;
    if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, nullptr) != VK_SUCCESS || cacheBytes == 0) {
        return;
    }
    if (cacheBytes == m_lastSavedPipelineCacheBytes) {
        return;
    }

    std::vector<uint8_t> outData(cacheBytes);
    if (vkGetPipelineCacheData(m_device, m_pipelineCache, &cacheBytes, outData.data()) != VK_SUCCESS || cacheBytes == 0) {
        return;
    }

    std::filesystem::path targetPath(m_pipelineCachePath);
    std::filesystem::path tmpPath = targetPath.parent_path() / std::format(
        "{}.tmp.{}.{}",
        targetPath.filename().string(),
        reinterpret_cast<uintptr_t>(this),
        static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count())
    );

    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        return;
    }
    out.write(reinterpret_cast<const char*>(outData.data()), static_cast<std::streamsize>(cacheBytes));
    out.close();
    if (!out) {
        std::error_code ec;
        std::filesystem::remove(tmpPath, ec);
        return;
    }

    std::error_code ec;
    std::filesystem::rename(tmpPath, targetPath, ec);
    if (ec) {
        std::filesystem::remove(tmpPath, ec);
        return;
    }

    m_lastSavedPipelineCacheBytes = cacheBytes;
    Logger::info("[{}] Saved Vulkan pipeline cache ({:.1f} KB) to '{}'.",
                 m_contextRole, static_cast<double>(cacheBytes) / 1024.0, m_pipelineCachePath);
}

void VulkanContext::destroyPipelineCache() {
    if (m_device != VK_NULL_HANDLE && m_pipelineCache != VK_NULL_HANDLE) {
        savePipelineCache();
        vkDestroyPipelineCache(m_device, m_pipelineCache, nullptr);
        m_pipelineCache = VK_NULL_HANDLE;
    }
}

namespace {
// Display metadata for detected architectures, indexed by GpuArchitecture.
// One row per enumerator, in enum order (see VulkanContext.hpp). Identification
// only: capability reporting must come from queried Vulkan features/extensions
// (see getRayAcceleratorName() and the has*() accessors), never from this table.
struct ArchInfo {
    const char* name;      // Full display name (telemetry JSON "arch_name")
    const char* shortName; // Compact name (window title)
};
constexpr std::array<ArchInfo, 11> kArchInfoTable{{
    /* Generic          */ {"Vulkan 1.4 Native GPU", "Vulkan"   },
    /* AmdRDNA1        */ {"AMD RDNA1 (Navi 1x)",   "RDNA1"    },
    /* AmdRDNA2        */ {"AMD RDNA2 (Navi 2x)",   "RDNA2"    },
    /* AmdRDNA3        */ {"AMD RDNA3 (Navi 3x)",   "RDNA3"    },
    /* AmdRDNA3_5      */ {"AMD RDNA3.5 (GFX115x)", "RDNA3.5"  },
    /* AmdRDNA4        */ {"AMD RDNA4 (GFX1201)",   "RDNA4"    },
    /* NvidiaTuring    */ {"NVIDIA Turing",         "Turing"   },
    /* NvidiaAmpere    */ {"NVIDIA Ampere",         "Ampere"   },
    /* NvidiaAda       */ {"NVIDIA Ada Lovelace",   "Ada"      },
    /* NvidiaBlackwell */ {"NVIDIA Blackwell",      "Blackwell"},
    /* IntelArc        */ {"Intel Arc Xe-HPG",      "Intel Arc"},
}};

const ArchInfo& archInfo(GpuArchitecture arch) {
    const size_t idx = static_cast<size_t>(arch);
    return kArchInfoTable[idx < kArchInfoTable.size() ? idx : 0];
}
} // namespace

std::string VulkanContext::getArchitectureName() const { return archInfo(m_architecture).name; }

std::string VulkanContext::getShortArchName() const { return archInfo(m_architecture).shortName; }

std::string VulkanContext::getRayAcceleratorName() const {
    // Derived from actually-queried extensions, not from the architecture table:
    // report exactly the ray-tracing surface this device/driver exposes.
    std::vector<const char*> features;
    if (m_hasRayQuery) features.push_back("VK_KHR_ray_query");
    if (m_hasRayTracing) features.push_back("VK_KHR_acceleration_structure");
    if (m_hasPositionFetch) features.push_back("VK_KHR_ray_tracing_position_fetch");
    if (features.empty()) return "No Hardware Ray Tracing";
    std::string result = "Hardware Ray Tracing (";
    for (size_t i = 0; i < features.size(); ++i) {
        if (i) result += ", ";
        result += features[i];
    }
    return result + ")";
}

uint64_t VulkanContext::getTotalVramBytes() const {
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProperties);
    uint64_t totalDeviceLocal = 0;
    for (uint32_t i = 0; i < memProperties.memoryHeapCount; ++i) {
        if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            totalDeviceLocal += memProperties.memoryHeaps[i].size;
        }
    }
    return totalDeviceLocal;
}

uint64_t VulkanContext::getAllocatedVramBytes() const {
    if (!m_allocator) return 0;
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProperties);
    std::vector<VmaBudget> budgets(memProperties.memoryHeapCount);
    vmaGetHeapBudgets(m_allocator, budgets.data());
    uint64_t allocated = 0;
    for (uint32_t i = 0; i < memProperties.memoryHeapCount; ++i) {
        if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            allocated += budgets[i].usage;
        }
    }
    return allocated;
}

uint64_t VulkanContext::getVramBudgetBytes() const {
    if (!m_allocator) return getTotalVramBytes();
    VkPhysicalDeviceMemoryProperties memProperties;
    vkGetPhysicalDeviceMemoryProperties(m_physicalDevice, &memProperties);
    std::vector<VmaBudget> budgets(memProperties.memoryHeapCount);
    vmaGetHeapBudgets(m_allocator, budgets.data());
    uint64_t budget = 0;
    for (uint32_t i = 0; i < memProperties.memoryHeapCount; ++i) {
        if (memProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            budget += budgets[i].budget;
        }
    }
    return (budget > 0) ? budget : getTotalVramBytes();
}

} // namespace pathways
