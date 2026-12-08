// Zero SDL3 / Zero ImGui host-engine embedding verification test.
#include "core/PathwaysRenderer.hpp"
#include "core/Logger.hpp"
#include "scene/Camera.hpp"
#include "scene/Light.hpp"
#include "scene/Material.hpp"
#include "scene/ProceduralScene.hpp"

#include <vulkan/vulkan.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <memory>
#include <vector>

using namespace pathways;

namespace {

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

std::atomic<uint32_t> g_hostValidationErrors{0u};

VKAPI_ATTR VkBool32 VKAPI_CALL hostDebugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT messageSeverity,
    VkDebugUtilsMessageTypeFlagsEXT /*messageType*/,
    const VkDebugUtilsMessengerCallbackDataEXT* pCallbackData,
    void* /*pUserData*/)
{
    if (messageSeverity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        const char* msg = (pCallbackData && pCallbackData->pMessage) ? pCallbackData->pMessage : "";
        std::cerr << "[HOST Vulkan Validation ERROR] " << msg << std::endl;
        g_hostValidationErrors.fetch_add(1u, std::memory_order_relaxed);
    }
    return VK_FALSE;
}

struct HostTargetImage {
    VkDevice device = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    uint32_t width = 0u;
    uint32_t height = 0u;

    void destroy() {
        if (device != VK_NULL_HANDLE) {
            if (view != VK_NULL_HANDLE) vkDestroyImageView(device, view, nullptr);
            if (image != VK_NULL_HANDLE) vkDestroyImage(device, image, nullptr);
            if (memory != VK_NULL_HANDLE) vkFreeMemory(device, memory, nullptr);
        }
        view = VK_NULL_HANDLE;
        image = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
    }
};

uint32_t findMemoryType(VkPhysicalDevice phys, uint32_t typeFilter, VkMemoryPropertyFlags props) {
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(phys, &memProps);
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
        if ((typeFilter & (1u << i)) != 0u &&
            (memProps.memoryTypes[i].propertyFlags & props) == props) {
            return i;
        }
    }
    return UINT32_MAX;
}

HostTargetImage createHostTargetImage(VkPhysicalDevice phys, VkDevice device, uint32_t w, uint32_t h) {
    HostTargetImage out{};
    out.device = device;
    out.width = w;
    out.height = h;

    VkImageCreateInfo imgInfo{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
    imgInfo.imageType = VK_IMAGE_TYPE_2D;
    imgInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    imgInfo.extent = { w, h, 1u };
    imgInfo.mipLevels = 1u;
    imgInfo.arrayLayers = 1u;
    imgInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imgInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imgInfo.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    imgInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imgInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    check_true(vkCreateImage(device, &imgInfo, nullptr, &out.image) == VK_SUCCESS, "Host VkImage created");

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device, out.image, &req);
    const uint32_t memIdx = findMemoryType(phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    check_true(memIdx != UINT32_MAX, "Device-local memory type found for host image");

    VkMemoryAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    allocInfo.allocationSize = req.size;
    allocInfo.memoryTypeIndex = memIdx;
    check_true(vkAllocateMemory(device, &allocInfo, nullptr, &out.memory) == VK_SUCCESS, "Host image memory allocated");
    check_true(vkBindImageMemory(device, out.image, out.memory, 0) == VK_SUCCESS, "Host image memory bound");

    VkImageViewCreateInfo viewInfo{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
    viewInfo.image = out.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R16G16B16A16_SFLOAT;
    viewInfo.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };
    check_true(vkCreateImageView(device, &viewInfo, nullptr, &out.view) == VK_SUCCESS, "Host VkImageView created");
    return out;
}

MeshDesc makeQuad(float minX, float maxX, float minY, float maxY, float z, uint32_t localMatId = 0u) {
    MeshDesc desc{};
    desc.positions = {
        { minX, minY, z, 1.0f },
        { maxX, minY, z, 1.0f },
        { maxX, maxY, z, 1.0f },
        { minX, maxY, z, 1.0f }
    };
    desc.indices = { 0u, 1u, 2u, 0u, 2u, 3u };
    desc.triangles.resize(2);
    const std::array<glm::vec2, 4> uvs = {
        glm::vec2(0.0f, 0.0f), glm::vec2(1.0f, 0.0f),
        glm::vec2(1.0f, 1.0f), glm::vec2(0.0f, 1.0f)
    };
    for (uint32_t t = 0; t < 2; ++t) {
        const uint32_t i0 = desc.indices[t * 3u + 0u];
        const uint32_t i1 = desc.indices[t * 3u + 1u];
        const uint32_t i2 = desc.indices[t * 3u + 2u];
        TriangleGPU g{};
        g.v0.position = glm::vec4(glm::vec3(desc.positions[i0]), uvs[i0].x);
        g.v1.position = glm::vec4(glm::vec3(desc.positions[i1]), uvs[i1].x);
        g.v2.position = glm::vec4(glm::vec3(desc.positions[i2]), uvs[i2].x);
        g.v0.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i0].y);
        g.v1.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i1].y);
        g.v2.normal = glm::vec4(0.0f, 0.0f, 1.0f, uvs[i2].y);
        g.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        g.materialId = localMatId;
        desc.triangles[t] = g;
    }
    desc.isOpaque = true;
    return desc;
}

MaterialGPU makeDiffuse(const glm::vec3& rgb) {
    MaterialGPU m{};
    m.albedo = glm::vec4(rgb, 1.0f);
    m.roughness = 0.85f;
    m.metallic = 0.0f;
    m.type = MATERIAL_DIFFUSE;
    m.alphaMode = ALPHA_MODE_OPAQUE;
    return m;
}

} // namespace

int main() {
    Logger::setLogLevel(LogLevel::Warn);

    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Host-Engine Embed API Smoke Test (No SDL3)    " << std::endl;
    std::cout << "==========================================================" << std::endl;

    uint32_t instanceVersion = 0u;
    if (vkEnumerateInstanceVersion(&instanceVersion) != VK_SUCCESS || instanceVersion < VK_API_VERSION_1_4) {
        std::cout << "  -> [SKIP] Vulkan 1.4 loader unavailable." << std::endl;
        return 0;
    }

    // 1. Host creates VkInstance + validation messenger
    uint32_t layerCount = 0u;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availLayers.data());
    std::vector<const char*> layers;
    for (const auto& lp : availLayers) {
        if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
            layers.push_back("VK_LAYER_KHRONOS_validation");
            break;
        }
    }

    uint32_t instExtCount = 0u;
    vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, nullptr);
    std::vector<VkExtensionProperties> availInstExts(instExtCount);
    vkEnumerateInstanceExtensionProperties(nullptr, &instExtCount, availInstExts.data());
    std::vector<const char*> instExts;
    auto hasInstExt = [&](const char* name) {
        for (const auto& e : availInstExts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };
    const bool hasDebugUtils = !layers.empty() && hasInstExt(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (hasDebugUtils) {
        instExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
    appInfo.pApplicationName = "HostEngineEmbedHarness";
    appInfo.apiVersion = VK_API_VERSION_1_4;

    VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    instInfo.pApplicationInfo = &appInfo;
    instInfo.enabledLayerCount = static_cast<uint32_t>(layers.size());
    instInfo.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    instInfo.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
    instInfo.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();

    VkInstance hostInstance = VK_NULL_HANDLE;
    check_true(vkCreateInstance(&instInfo, nullptr, &hostInstance) == VK_SUCCESS, "Host VkInstance created");

    VkDebugUtilsMessengerEXT hostMessenger = VK_NULL_HANDLE;
    if (hasDebugUtils) {
        auto pfnCreateMsg = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(hostInstance, "vkCreateDebugUtilsMessengerEXT"));
        if (pfnCreateMsg) {
            VkDebugUtilsMessengerCreateInfoEXT msgInfo{ VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT };
            msgInfo.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
            msgInfo.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
            msgInfo.pfnUserCallback = hostDebugCallback;
            check_true(pfnCreateMsg(hostInstance, &msgInfo, nullptr, &hostMessenger) == VK_SUCCESS,
                       "Host debug messenger created");
        }
    }

    // 2. Host selects hardware GPU + queue family
    uint32_t gpuCount = 0u;
    vkEnumeratePhysicalDevices(hostInstance, &gpuCount, nullptr);
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(hostInstance, &gpuCount, gpus.data());

    VkPhysicalDevice hostPhys = VK_NULL_HANDLE;
    uint32_t hostQueueFamily = UINT32_MAX;
    for (VkPhysicalDevice pd : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || props.apiVersion < VK_API_VERSION_1_4) {
            continue;
        }
        uint32_t qfCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());
        for (uint32_t qi = 0; qi < qfCount; ++qi) {
            if ((qfs[qi].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
                hostPhys = pd;
                hostQueueFamily = qi;
                break;
            }
        }
        if (hostPhys != VK_NULL_HANDLE) break;
    }

    if (hostPhys == VK_NULL_HANDLE) {
        std::cout << "  -> [SKIP] No hardware Vulkan 1.4 GPU detected." << std::endl;
        if (hostMessenger != VK_NULL_HANDLE) {
            auto pfnDestroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(hostInstance, "vkDestroyDebugUtilsMessengerEXT"));
            if (pfnDestroy) pfnDestroy(hostInstance, hostMessenger, nullptr);
        }
        vkDestroyInstance(hostInstance, nullptr);
        return 0;
    }

    // 3. Query extensions and create host VkDevice
    uint32_t devExtCount = 0u;
    vkEnumerateDeviceExtensionProperties(hostPhys, nullptr, &devExtCount, nullptr);
    std::vector<VkExtensionProperties> availDevExts(devExtCount);
    vkEnumerateDeviceExtensionProperties(hostPhys, nullptr, &devExtCount, availDevExts.data());
    auto hasDevExt = [&](const char* name) {
        for (const auto& e : availDevExts) {
            if (std::strcmp(e.extensionName, name) == 0) return true;
        }
        return false;
    };

    const bool hasDgc = hasDevExt(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME);
    const bool hasMemBudget = hasDevExt(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    const bool hasPosFetch = hasDevExt(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);

    std::vector<const char*> devExts = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };
    if (hasPosFetch) devExts.push_back(VK_KHR_RAY_TRACING_POSITION_FETCH_EXTENSION_NAME);
    if (hasDgc) devExts.push_back(VK_EXT_DEVICE_GENERATED_COMMANDS_EXTENSION_NAME);
    if (hasMemBudget) devExts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    VkPhysicalDeviceSubgroupSizeControlProperties subgroupProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
    VkPhysicalDeviceDeviceGeneratedCommandsPropertiesEXT dgcProps{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_PROPERTIES_EXT };
    subgroupProps.pNext = &dgcProps;
    VkPhysicalDeviceProperties2 props2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    props2.pNext = &subgroupProps;
    vkGetPhysicalDeviceProperties2(hostPhys, &props2);

    const bool hasSubgroupSizeControl =
        (subgroupProps.minSubgroupSize <= 32u && subgroupProps.maxSubgroupSize >= 32u &&
         (subgroupProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u);
    const bool hasDgcExecSet = hasDgc &&
        (((dgcProps.supportedIndirectCommandsShaderStagesPipelineBinding & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) ||
         ((dgcProps.supportedIndirectCommandsShaderStagesShaderBinding & VK_SHADER_STAGE_COMPUTE_BIT) != 0u));

    VkPhysicalDeviceFeatures2 feats2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    feats2.features.shaderInt64 = VK_TRUE;
    feats2.features.samplerAnisotropy = VK_TRUE;
    feats2.features.fragmentStoresAndAtomics = VK_TRUE;

    VkPhysicalDeviceVulkan11Features vk11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    vk11.storageBuffer16BitAccess = VK_TRUE;

    VkPhysicalDeviceVulkan12Features vk12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    vk12.bufferDeviceAddress = VK_TRUE;
    vk12.timelineSemaphore = VK_TRUE;
    vk12.scalarBlockLayout = VK_TRUE;
    vk12.shaderFloat16 = VK_TRUE;
    vk12.shaderInt8 = VK_TRUE;
    vk12.storageBuffer8BitAccess = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    vk12.descriptorBindingSampledImageUpdateAfterBind = VK_TRUE;
    vk12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    vk12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    vk12.descriptorBindingPartiallyBound = VK_TRUE;
    vk12.descriptorBindingUpdateUnusedWhilePending = VK_TRUE;
    vk12.descriptorBindingVariableDescriptorCount = VK_TRUE;
    vk12.runtimeDescriptorArray = VK_TRUE;
    vk12.subgroupBroadcastDynamicId = VK_TRUE;

    VkPhysicalDeviceVulkan13Features vk13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    vk13.synchronization2 = VK_TRUE;
    vk13.dynamicRendering = VK_TRUE;
    vk13.maintenance4 = VK_TRUE;
    vk13.subgroupSizeControl = hasSubgroupSizeControl ? VK_TRUE : VK_FALSE;
    vk13.computeFullSubgroups = hasSubgroupSizeControl ? VK_TRUE : VK_FALSE;

    VkPhysicalDeviceVulkan14Features vk14{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES };
    vk14.maintenance5 = VK_TRUE;
    vk14.shaderExpectAssume = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR };
    asFeat.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceRayQueryFeaturesKHR rqFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR };
    rqFeat.rayQuery = VK_TRUE;

    VkPhysicalDeviceRayTracingPositionFetchFeaturesKHR pfFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR };
    pfFeat.rayTracingPositionFetch = VK_TRUE;

    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT dgcFeat{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT };
    dgcFeat.deviceGeneratedCommands = VK_TRUE;

    feats2.pNext = &vk11;
    vk11.pNext = &vk12;
    vk12.pNext = &vk13;
    vk13.pNext = &vk14;
    vk14.pNext = &asFeat;
    asFeat.pNext = &rqFeat;
    void** tail = &rqFeat.pNext;
    if (hasPosFetch) {
        *tail = &pfFeat;
        tail = &pfFeat.pNext;
    }
    if (hasDgc) {
        *tail = &dgcFeat;
        tail = &dgcFeat.pNext;
    }

    const float queuePrio = 1.0f;
    VkDeviceQueueCreateInfo qInfo{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qInfo.queueFamilyIndex = hostQueueFamily;
    qInfo.queueCount = 1u;
    qInfo.pQueuePriorities = &queuePrio;

    VkDeviceCreateInfo devInfo{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    devInfo.pNext = &feats2;
    devInfo.queueCreateInfoCount = 1u;
    devInfo.pQueueCreateInfos = &qInfo;
    devInfo.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
    devInfo.ppEnabledExtensionNames = devExts.data();

    VkDevice hostDevice = VK_NULL_HANDLE;
    check_true(vkCreateDevice(hostPhys, &devInfo, nullptr, &hostDevice) == VK_SUCCESS, "Host VkDevice created");

    VkQueue hostQueue = VK_NULL_HANDLE;
    vkGetDeviceQueue(hostDevice, hostQueueFamily, 0u, &hostQueue);

    VkCommandPool hostCmdPool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpInfo.queueFamilyIndex = hostQueueFamily;
    check_true(vkCreateCommandPool(hostDevice, &cpInfo, nullptr, &hostCmdPool) == VK_SUCCESS, "Host command pool created");

    VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbAlloc.commandPool = hostCmdPool;
    cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAlloc.commandBufferCount = 1u;
    VkCommandBuffer hostCmd = VK_NULL_HANDLE;
    check_true(vkAllocateCommandBuffers(hostDevice, &cbAlloc, &hostCmd) == VK_SUCCESS, "Host command buffer allocated");

    // 4. Construct PathwaysRenderer using ONLY external host handles
    {
        RendererCreateInfo rInfo{};
        rInfo.external.instance = hostInstance;
        rInfo.external.physicalDevice = hostPhys;
        rInfo.external.device = hostDevice;
        rInfo.external.graphicsQueue = hostQueue;
        rInfo.external.graphicsQueueFamily = hostQueueFamily;
        rInfo.external.hasSubgroupSizeControl = hasSubgroupSizeControl;
        rInfo.external.hasDgc = hasDgc;
        rInfo.external.hasDgcExecutionSet = hasDgcExecSet;
        rInfo.external.hasMemoryBudget = hasMemBudget;
        rInfo.width = 64u;
        rInfo.height = 64u;

        auto renderer = std::make_unique<PathwaysRenderer>(rInfo);
        check_true(renderer->isInitialized(), "PathwaysRenderer initialized on external Vulkan handles");
        check_true(!renderer->context().ownsInstance() && !renderer->context().ownsDevice(),
                   "Embedded VulkanContext must NOT claim ownership of host instance or device");

        auto& scene = renderer->scene();
        MaterialHandle redMat = scene.createMaterial(makeDiffuse({ 0.95f, 0.02f, 0.02f }));
        MaterialHandle greenMat = scene.createMaterial(makeDiffuse({ 0.02f, 0.95f, 0.02f }));
        MaterialHandle blueMat = scene.createMaterial(makeDiffuse({ 0.02f, 0.02f, 0.95f }));
        MaterialHandle yellowMat = scene.createMaterial(makeDiffuse({ 0.95f, 0.95f, 0.02f }));

        MeshHandle leftMesh = scene.createMesh(makeQuad(-1.15f, -0.45f, -0.60f, 0.60f, 0.0f));
        MeshHandle centerMesh = scene.createMesh(makeQuad(-0.35f, 0.35f, -0.60f, 0.60f, 0.0f));
        MeshHandle rightMesh = scene.createMesh(makeQuad(0.45f, 1.15f, -0.60f, 0.60f, 0.0f));

        InstanceHandle leftInst = scene.createInstance({ .mesh = leftMesh, .material = redMat });
        InstanceHandle centerInst = scene.createInstance({ .mesh = centerMesh, .material = greenMat });
        InstanceHandle rightInst = scene.createInstance({ .mesh = rightMesh, .material = blueMat });
        (void)leftInst;
        (void)rightInst;

        LightGPU dirLight{};
        dirLight.position = glm::vec4(0.0f, 0.0f, 10.0f, static_cast<float>(LIGHT_DIRECTIONAL));
        dirLight.emission = glm::vec4(2.5f, 2.5f, 2.5f, 1.0f);
        dirLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
        scene.createLight(dirLight);

        HostTargetImage target = createHostTargetImage(hostPhys, hostDevice, 64u, 64u);

        auto readBackHostPixels = [&](uint32_t w, uint32_t h) -> std::vector<glm::vec4> {
            const VkDeviceSize bytes = VkDeviceSize(w) * h * 4ull * sizeof(uint16_t);
            Buffer readback(
                renderer->context().getAllocator(), bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(hostCmd, 0u);
            vkBeginCommandBuffer(hostCmd, &bi);

            VkImageMemoryBarrier2 imgBarrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
            imgBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            imgBarrier.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            imgBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            imgBarrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            imgBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            imgBarrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            imgBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imgBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            imgBarrier.image = target.image;
            imgBarrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.imageMemoryBarrierCount = 1u;
            dep.pImageMemoryBarriers = &imgBarrier;
            vkCmdPipelineBarrier2(hostCmd, &dep);

            VkBufferImageCopy copy{};
            copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            copy.imageSubresource.layerCount = 1u;
            copy.imageExtent = { w, h, 1u };
            vkCmdCopyImageToBuffer(hostCmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback.getBuffer(), 1u, &copy);
            vkEndCommandBuffer(hostCmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = hostCmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(hostQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Readback submit ok");
            vkQueueWaitIdle(hostQueue);

            readback.invalidate(0u, bytes);
            const auto* packed = static_cast<const uint64_t*>(readback.map());
            std::vector<glm::vec4> pixels(size_t(w) * h);
            for (size_t i = 0; i < pixels.size(); ++i) {
                const uint32_t lo = static_cast<uint32_t>(packed[i] & 0xFFFFFFFFull);
                const uint32_t hi = static_cast<uint32_t>(packed[i] >> 32u);
                const glm::vec2 rg = glm::unpackHalf2x16(lo);
                const glm::vec2 ba = glm::unpackHalf2x16(hi);
                pixels[i] = glm::vec4(rg.x, rg.y, ba.x, ba.y);
            }
            return pixels;
        };

        struct Chunk {
            MeshHandle mesh{};
            InstanceHandle inst{};
        };
        std::deque<Chunk> streamedChunks;

        Camera cam(glm::vec3(0.0f, 0.0f, 3.0f), glm::vec3(0.0f, 0.0f, 0.0f), 45.0f, 1.0f);

        for (uint64_t frame = 0; frame < 60; ++frame) {
            if (frame == 30u) {
                vkQueueWaitIdle(hostQueue);
                target.destroy();
                target = createHostTargetImage(hostPhys, hostDevice, 128u, 96u);
                renderer->resize(128u, 96u, frame);
                cam.setAspect(128.0f / 96.0f);
                check_true(scene.updateInstanceMaterial(centerInst, yellowMat),
                           "Center instance material hot-swap succeeded before resized render");
            }

            if (streamedChunks.size() >= 4u) {
                Chunk old = streamedChunks.front();
                streamedChunks.pop_front();
                scene.destroyInstance(old.inst, frame + 2u);
                scene.destroyMesh(old.mesh, frame + 2u);
            }
            MeshHandle cMesh = scene.createMesh(makeQuad(-0.15f, 0.15f, 0.70f, 0.90f, -2.0f));
            InstanceHandle cInst = scene.createInstance({
                .mesh = cMesh,
                .material = blueMat,
                .transform = glm::translate(glm::mat4(1.0f), glm::vec3(static_cast<float>(frame % 5u) - 2.0f, 0.0f, 0.0f))
            });
            streamedChunks.push_back({ cMesh, cInst });

            renderer->beginFrame((frame >= 2u) ? (frame - 2u) : 0u, frame + 1u);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(hostCmd, 0u);
            vkBeginCommandBuffer(hostCmd, &bi);

            RenderFrameParams fp{};
            fp.cmd = hostCmd;
            fp.targetImage = target.image;
            fp.targetImageView = target.view;
            fp.frameSlot = static_cast<uint32_t>(frame & 1u);
            fp.frameIndex = frame;
            fp.completedTimeline = (frame >= 2u) ? (frame - 2u) : 0u;
            fp.spp = 1u;
            fp.maxBounces = 1u;
            fp.accumulate = false;
            fp.clearTargetBeforeRender = true;
            fp.camera.viewMatrix = cam.getViewMatrix();
            fp.camera.projMatrix = cam.getProjectionMatrix();
            fp.camera.prevViewProj = fp.camera.projMatrix * fp.camera.viewMatrix;
            fp.camera.position = cam.getPosition();
            fp.camera.fovDegrees = cam.getFov();

            renderer->recordRender(fp);
            vkEndCommandBuffer(hostCmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = hostCmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1u;
            si.pCommandBufferInfos = &csi;
            check_true(vkQueueSubmit2(hostQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Frame submit succeeded");
            vkQueueWaitIdle(hostQueue);

            if (frame == 29u) {
                auto px64 = readBackHostPixels(64u, 64u);
                const glm::vec4 pL = px64[size_t(32) * 64u + 11u];
                const glm::vec4 pC = px64[size_t(32) * 64u + 32u];
                const glm::vec4 pR = px64[size_t(32) * 64u + 52u];
                std::cout << "  -> Frame 29 (64x64) host VkImage pixels: L=(" << pL.r << "," << pL.g << "," << pL.b
                          << ") C=(" << pC.r << "," << pC.g << "," << pC.b
                          << ") R=(" << pR.r << "," << pR.g << "," << pR.b << ")" << std::endl;
                check_true(pL.r > 0.25f && pL.r > pL.g * 4.0f, "64x64 left pixel must be red");
                check_true(pC.g > 0.25f && pC.g > pC.r * 4.0f, "64x64 center pixel must be green");
                check_true(pR.b > 0.25f && pR.b > pR.r * 4.0f, "64x64 right pixel must be blue");
            } else if (frame == 59u) {
                auto px128 = readBackHostPixels(128u, 96u);
                const glm::vec4 pL = px128[size_t(48) * 128u + 31u];
                const glm::vec4 pC = px128[size_t(48) * 128u + 64u];
                const glm::vec4 pR = px128[size_t(48) * 128u + 96u];
                std::cout << "  -> Frame 59 (128x96) host VkImage pixels: L=(" << pL.r << "," << pL.g << "," << pL.b
                          << ") C=(" << pC.r << "," << pC.g << "," << pC.b
                          << ") R=(" << pR.r << "," << pR.g << "," << pR.b << ")" << std::endl;
                check_true(pL.r > 0.25f && pL.r > pL.g * 4.0f, "128x96 left pixel must remain red");
                check_true(pC.r > 0.25f && pC.g > 0.25f && pC.b < pC.r * 0.25f,
                           "128x96 center pixel must reflect yellow material hot-swap");
                check_true(pR.b > 0.25f && pR.b > pR.r * 4.0f, "128x96 right pixel must remain blue");
            }
        }

        vkQueueWaitIdle(hostQueue);
        target.destroy();
        renderer->shutdown();
        renderer.reset();
        std::cout << "  -> PathwaysRenderer shut down cleanly without disturbing host VkDevice." << std::endl;
    }

    // 5. Prove host VkDevice / VkQueue remain alive and usable after PathwaysRenderer teardown
    {
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(hostCmd, 0u);
        check_true(vkBeginCommandBuffer(hostCmd, &bi) == VK_SUCCESS, "Post-shutdown host cmd begin ok");
        check_true(vkEndCommandBuffer(hostCmd) == VK_SUCCESS, "Post-shutdown host cmd end ok");

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = hostCmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        check_true(vkQueueSubmit2(hostQueue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS,
                   "Post-shutdown host queue submit ok");
        vkQueueWaitIdle(hostQueue);
    }

    vkDestroyCommandPool(hostDevice, hostCmdPool, nullptr);
    vkDestroyDevice(hostDevice, nullptr);
    if (hostMessenger != VK_NULL_HANDLE) {
        auto pfnDestroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(hostInstance, "vkDestroyDebugUtilsMessengerEXT"));
        if (pfnDestroy) pfnDestroy(hostInstance, hostMessenger, nullptr);
    }
    vkDestroyInstance(hostInstance, nullptr);

    check_true(g_hostValidationErrors.load() == 0u, "Host validation errors must be 0");
    std::cout << "\n[SUCCESS] Host-Engine Embed API smoke test passed (60 frames, resize, 0 validation errors)!" << std::endl;
    return 0;
}
