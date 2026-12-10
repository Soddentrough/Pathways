# Pathways Vulkan API Call Analysis & Specification Report

*Generated on 2026-12-10 02:18:45 UTC | Workload Filter: **all** | Platform: **All Devices (Global)** (2376 devices recorded) | Auditor: `scripts/audit_vulkan_api.py`*

## 1. Executive Summary & Repository Metrics

| Metric | Pathways Engine (`src/`, `tests/`) | Third-Party (`imgui`, `vma`) | Entire Repository Total |
|---|:---:|:---:|:---:|
| **Total API Invocations** | **2015** | **320** | **2335** |
| **Unique Functions Called** | **121** | **92** | **143** |
| **Target Platform / Device Scope** | colspan=2 | **All Devices (Global)** (2376 devices recorded) |

## 2. Vulkan API Call Tally & Multi-Platform Specification Breakdown

| # | Vulkan API Call | Pathways Calls | Third-Party | Total | Specification & Date Added | Desktop Support | Mobile Support | Global Support | Architectural Domain |
|---|---|:---:|:---:|:---:|---|:---:|:---:|:---:|---|
| 1 | `vkCmdPipelineBarrier2` | **123** | 0 | 123 | Vulkan 1.3 Core (VK_KHR_synchronization2)<br>*(Added: 2020-08-31 (Ext) / 2022-01-25 (Core 1.3))* | 🟢 **92.5%** | 🟡 **68.4%** | 🟡 **77.4%** | Synchronization & Barriers |
| 2 | `vkDeviceWaitIdle` | **96** | 8 | 104 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 3 | `vkBeginCommandBuffer` | **96** | 7 | 103 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 4 | `vkEndCommandBuffer` | **95** | 7 | 102 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 5 | `vkQueueWaitIdle` | **82** | 1 | 83 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 6 | `vkResetCommandBuffer` | **68** | 0 | 68 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 7 | `vkQueueSubmit2` | **66** | 0 | 66 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 8 | `vkDestroyPipeline` | **60** | 4 | 64 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 9 | `vkCmdWriteTimestamp2` | **55** | 0 | 55 | Vulkan 1.3 Core (VK_KHR_synchronization2)<br>*(Added: 2020-08-31 (Ext) / 2022-01-25 (Core 1.3))* | 🟢 **92.5%** | 🟡 **68.4%** | 🟡 **77.4%** | Queries & Telemetry |
| 10 | `vkCmdBindPipeline` | **48** | 1 | 49 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 11 | `vkAllocateCommandBuffers` | **47** | 3 | 50 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 12 | `vkGetDeviceProcAddr` | **43** | 3 | 46 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 13 | `vkCmdClearColorImage` | **43** | 0 | 43 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 14 | `vkCmdPushConstants` | **41** | 1 | 42 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Compute Dispatch & Shaders |
| 15 | `vkEnumeratePhysicalDevices` | **38** | 2 | 40 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 16 | `vkDestroyShaderModule` | **38** | 2 | 40 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 17 | `vkDestroyCommandPool` | **34** | 3 | 37 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 18 | `vkCreateCommandPool` | **34** | 3 | 37 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 19 | `vkCmdDispatch` | **34** | 0 | 34 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Compute Dispatch & Shaders |
| 20 | `vkAllocateDescriptorSets` | **33** | 2 | 35 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 21 | `vkCmdBindDescriptorSets` | **32** | 5 | 37 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 22 | `vkCmdCopyImageToBuffer` | **31** | 0 | 31 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 23 | `vkUpdateDescriptorSets` | **30** | 2 | 32 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 24 | `vkGetPhysicalDeviceProperties` | **30** | 2 | 32 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 25 | `vkDestroyInstance` | **27** | 5 | 32 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 26 | `vkDestroyDescriptorSetLayout` | **27** | 2 | 29 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 27 | `vkCmdCopyBuffer` | **27** | 2 | 29 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 28 | `vkCreateDescriptorSetLayout` | **26** | 1 | 27 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 29 | `vkDestroyPipelineLayout` | **24** | 1 | 25 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 30 | `vkCreatePipelineLayout` | **23** | 1 | 24 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 31 | `vkQueueSubmit` | **21** | 7 | 28 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 32 | `vkCreateSemaphore` | **20** | 2 | 22 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 33 | `vkDestroyDescriptorPool` | **19** | 6 | 25 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 34 | `vkCreateDescriptorPool` | **19** | 6 | 25 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 35 | `vkCreateInstance` | **19** | 5 | 24 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 36 | `vkDestroyQueryPool` | **19** | 0 | 19 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Queries & Telemetry |
| 37 | `vkCreateComputePipelines` | **19** | 0 | 19 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Compute Dispatch & Shaders |
| 38 | `vkCmdFillBuffer` | **18** | 0 | 18 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 39 | `vkGetQueryPoolResults` | **17** | 0 | 17 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Queries & Telemetry |
| 40 | `vkEnumerateDeviceExtensionProperties` | **16** | 11 | 27 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 41 | `vkDestroySemaphore` | **16** | 2 | 18 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 42 | `vkFreeCommandBuffers` | **15** | 3 | 18 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 43 | `vkCreateShaderModule` | **14** | 2 | 16 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 44 | `vkCmdResetQueryPool` | **14** | 0 | 14 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Queries & Telemetry |
| 45 | `vkGetPhysicalDeviceMemoryProperties` | **13** | 1 | 14 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 46 | `vkCreateQueryPool` | **13** | 0 | 13 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Queries & Telemetry |
| 47 | `vkCmdDispatchIndirect` | **12** | 0 | 12 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Compute Dispatch & Shaders |
| 48 | `vkDestroyDevice` | **11** | 5 | 16 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 49 | `vkFreeMemory` | **10** | 6 | 16 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 50 | `vkCreateDevice` | **10** | 5 | 15 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 51 | `vkAllocateMemory` | **10** | 4 | 14 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 52 | `vkGetPhysicalDeviceQueueFamilyProperties` | **10** | 2 | 12 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 53 | `vkGetInstanceProcAddr` | **9** | 11 | 20 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 54 | `vkDestroyBuffer` | **9** | 9 | 18 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 55 | `vkBindBufferMemory` | **9** | 4 | 13 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 56 | `vkCreateBuffer` | **9** | 3 | 12 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 57 | `vkCmdCopyImage` | **9** | 2 | 11 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 58 | `vkCmdCopyBufferToImage` | **9** | 1 | 10 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 59 | `vkGetDeviceQueue` | **8** | 6 | 14 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 60 | `vkDestroyFence` | **8** | 2 | 10 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 61 | `vkGetPhysicalDeviceFeatures2` | **8** | 0 | 8 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 62 | `vkCmdUpdateBuffer` | **7** | 0 | 7 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 63 | `vkCreateSampler` | **6** | 2 | 8 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 64 | `vkGetPhysicalDeviceProperties2` | **6** | 0 | 6 | Vulkan 1.1 Core (VK_KHR_get_physical_device_properties2)<br>*(Added: 2017-03-13 (Ext) / 2018-03-07 (Core 1.1))* | 🟢 **90.5%** | 🟢 **97.0%** | 🟢 **95.0%** | Core Device & Instance |
| 65 | `vkGetAccelerationStructureDeviceAddressKHR` | **6** | 0 | 6 | VK_KHR_acceleration_structure<br>*(Added: 2020-11-20)* | 🟡 **52.9%** | 🔴 **26.6%** | 🔴 **34.1%** | Hardware Ray Tracing |
| 66 | `vkCreateAccelerationStructureKHR` | **6** | 0 | 6 | VK_KHR_acceleration_structure<br>*(Added: 2020-11-20)* | 🟡 **52.9%** | 🔴 **26.6%** | 🔴 **34.1%** | Hardware Ray Tracing |
| 67 | `vkCmdBuildAccelerationStructuresKHR` | **6** | 0 | 6 | VK_KHR_acceleration_structure<br>*(Added: 2020-11-20)* | 🟡 **52.9%** | 🔴 **26.6%** | 🔴 **34.1%** | Hardware Ray Tracing |
| 68 | `vkWaitForFences` | **5** | 7 | 12 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 69 | `vkWaitSemaphores` | **5** | 0 | 5 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 70 | `vkEnumerateInstanceExtensionProperties` | **4** | 10 | 14 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 71 | `vkDestroySampler` | **4** | 2 | 6 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 72 | `vkCreateFence` | **4** | 2 | 6 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 73 | `vkGetPipelineCacheData` | **4** | 0 | 4 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 74 | `vkGetMemoryHostPointerPropertiesEXT` | **4** | 0 | 4 | VK_EXT_external_memory_host<br>*(Added: 2018-01-17)* | 🟢 **84.9%** | 🔴 **6.5%** | 🔴 **36.1%** | Multi-GPU & External Interop |
| 75 | `vkEnumerateInstanceLayerProperties` | **4** | 0 | 4 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 76 | `vkDestroyImageView` | **3** | 2 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 77 | `vkCreateImageView` | **3** | 2 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 78 | `vkImportSemaphoreFdKHR` | **3** | 0 | 3 | VK_KHR_external_semaphore_fd<br>*(Added: 2017-04-24)* | 🟡 **42.7%** | 🟢 **99.7%** | 🟡 **79.8%** | Multi-GPU & External Interop |
| 79 | `vkGetSemaphoreFdKHR` | **3** | 0 | 3 | VK_KHR_external_semaphore_fd<br>*(Added: 2017-04-24)* | 🟡 **42.7%** | 🟢 **99.7%** | 🟡 **79.8%** | Multi-GPU & External Interop |
| 80 | `vkGetSemaphoreCounterValue` | **3** | 0 | 3 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 81 | `vkGetBufferMemoryRequirements2` | **3** | 0 | 3 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 82 | `vkGetAccelerationStructureBuildSizesKHR` | **3** | 0 | 3 | VK_KHR_acceleration_structure<br>*(Added: 2020-11-20)* | 🟡 **52.9%** | 🔴 **26.6%** | 🔴 **34.1%** | Hardware Ray Tracing |
| 83 | `vkDestroyIndirectExecutionSetEXT` | **3** | 0 | 3 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 84 | `vkDestroyAccelerationStructureKHR` | **3** | 0 | 3 | VK_KHR_acceleration_structure<br>*(Added: 2020-11-20)* | 🟡 **52.9%** | 🔴 **26.6%** | 🔴 **34.1%** | Hardware Ray Tracing |
| 85 | `vkCmdBlitImage` | **3** | 0 | 3 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Transfer & Copies |
| 86 | `vkResetFences` | **2** | 6 | 8 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 87 | `vkGetPhysicalDeviceSurfaceSupportKHR` | **2** | 5 | 7 | VK_KHR_surface<br>*(Added: 2016-02-16)* | 🟢 **91.7%** | 🟢 **97.9%** | 🟢 **96.0%** | Window System & Presentation |
| 88 | `vkGetSwapchainImagesKHR` | **2** | 2 | 4 | VK_KHR_swapchain<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **99.9%** | 🟢 **99.9%** | Window System & Presentation |
| 89 | `vkGetPhysicalDeviceSurfacePresentModesKHR` | **2** | 2 | 4 | VK_KHR_surface<br>*(Added: 2016-02-16)* | 🟢 **91.7%** | 🟢 **97.9%** | 🟢 **96.0%** | Window System & Presentation |
| 90 | `vkFreeDescriptorSets` | **2** | 1 | 3 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Descriptors & Resource Binding |
| 91 | `vkGetPhysicalDeviceSurfaceFormats2KHR` | **2** | 0 | 2 | VK_KHR_get_surface_capabilities2<br>*(Added: Unknown)* | 🟢 **89.9%** | 🟢 **96.2%** | 🟢 **94.3%** | Window System & Presentation |
| 92 | `vkGetGeneratedCommandsMemoryRequirementsEXT` | **2** | 0 | 2 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 93 | `vkEnumerateInstanceVersion` | **2** | 0 | 2 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 94 | `vkDestroyPipelineCache` | **2** | 0 | 2 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 95 | `vkDestroyIndirectCommandsLayoutEXT` | **2** | 0 | 2 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 96 | `vkCreatePipelineCache` | **2** | 0 | 2 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 97 | `vkCreateIndirectCommandsLayoutEXT` | **2** | 0 | 2 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 98 | `vkCmdPreprocessGeneratedCommandsEXT` | **2** | 0 | 2 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 99 | `vkCmdExecuteGeneratedCommandsEXT` | **2** | 0 | 2 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 100 | `vkGetBufferMemoryRequirements` | **1** | 8 | 9 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 101 | `vkMapMemory` | **1** | 7 | 8 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 102 | `vkDestroyImage` | **1** | 6 | 7 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 103 | `vkQueuePresentKHR` | **1** | 5 | 6 | VK_KHR_swapchain<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **99.9%** | 🟢 **99.9%** | Window System & Presentation |
| 104 | `vkDestroySurfaceKHR` | **1** | 5 | 6 | VK_KHR_surface<br>*(Added: 2016-02-16)* | 🟢 **91.7%** | 🟢 **97.9%** | 🟢 **96.0%** | Window System & Presentation |
| 105 | `vkCreateImage` | **1** | 5 | 6 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 106 | `vkAcquireNextImageKHR` | **1** | 5 | 6 | VK_KHR_swapchain<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **99.9%** | 🟢 **99.9%** | Window System & Presentation |
| 107 | `vkUnmapMemory` | **1** | 4 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 108 | `vkGetImageMemoryRequirements` | **1** | 4 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 109 | `vkDestroySwapchainKHR` | **1** | 2 | 3 | VK_KHR_swapchain<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **99.9%** | 🟢 **99.9%** | Window System & Presentation |
| 110 | `vkBindImageMemory` | **1** | 2 | 3 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 111 | `vkCreateSwapchainKHR` | **1** | 1 | 2 | VK_KHR_swapchain<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **99.9%** | 🟢 **99.9%** | Window System & Presentation |
| 112 | `vkUpdateIndirectExecutionSetPipelineEXT` | **1** | 0 | 1 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 113 | `vkGetPhysicalDeviceSurfaceCapabilities2KHR` | **1** | 0 | 1 | VK_KHR_get_surface_capabilities2<br>*(Added: Unknown)* | 🟢 **89.9%** | 🟢 **96.2%** | 🟢 **94.3%** | Window System & Presentation |
| 114 | `vkGetMemoryFdPropertiesKHR` | **1** | 0 | 1 | VK_KHR_external_memory_fd<br>*(Added: 2017-04-24)* | 🟡 **44.2%** | 🟢 **93.1%** | 🟡 **76.0%** | Multi-GPU & External Interop |
| 115 | `vkGetMemoryFdKHR` | **1** | 0 | 1 | VK_KHR_external_memory_fd<br>*(Added: 2017-04-24)* | 🟡 **44.2%** | 🟢 **93.1%** | 🟡 **76.0%** | Multi-GPU & External Interop |
| 116 | `vkGetBufferDeviceAddress` | **1** | 0 | 1 | Vulkan 1.2 Core (VK_KHR_buffer_device_address)<br>*(Added: 2019-06-24 (Ext) / 2020-01-15 (Core 1.2))* | 🟢 **92.1%** | 🟢 **91.4%** | 🟢 **91.0%** | Memory Management |
| 117 | `vkDestroyDebugUtilsMessengerEXT` | **1** | 0 | 1 | VK_EXT_debug_utils<br>*(Added: 2017-10-05 (Rev 1) / 2018-05-18)* | 🟢 **89.7%** | 🔴 **36.5%** | 🟡 **57.7%** | Core Device & Instance |
| 118 | `vkCreateIndirectExecutionSetEXT` | **1** | 0 | 1 | VK_EXT_device_generated_commands<br>*(Added: 2023-12-14)* | 🟡 **49.3%** | 🔴 **0.1%** | 🔴 **16.8%** | Device Generated Commands |
| 119 | `vkCreateDebugUtilsMessengerEXT` | **1** | 0 | 1 | VK_EXT_debug_utils<br>*(Added: 2017-10-05 (Rev 1) / 2018-05-18)* | 🟢 **89.7%** | 🔴 **36.5%** | 🟡 **57.7%** | Core Device & Instance |
| 120 | `vkCmdEndRendering` | **1** | 0 | 1 | Vulkan 1.3 Core (VK_KHR_dynamic_rendering)<br>*(Added: 2021-10-19 (Ext) / 2022-01-25 (Core 1.3))* | 🟢 **88.1%** | 🟡 **55.6%** | 🟡 **67.9%** | Raster & Dynamic Rendering |
| 121 | `vkCmdBeginRendering` | **1** | 0 | 1 | Vulkan 1.3 Core (VK_KHR_dynamic_rendering)<br>*(Added: 2021-10-19 (Ext) / 2022-01-25 (Core 1.3))* | 🟢 **88.1%** | 🟡 **55.6%** | 🟡 **67.9%** | Raster & Dynamic Rendering |
| 122 | `vkResetCommandPool` | 0 | 7 | 7 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Core Device & Instance |
| 123 | `vkCmdPipelineBarrier` | 0 | 6 | 6 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Synchronization & Barriers |
| 124 | `vkFlushMappedMemoryRanges` | 0 | 5 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 125 | `vkCmdEndRenderPass` | 0 | 5 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 126 | `vkCmdBeginRenderPass` | 0 | 5 | 5 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 127 | `vkInvalidateMappedMemoryRanges` | 0 | 3 | 3 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Memory Management |
| 128 | `vkGetPhysicalDeviceSurfaceFormatsKHR` | 0 | 2 | 2 | VK_KHR_surface<br>*(Added: 2016-02-16)* | 🟢 **91.7%** | 🟢 **97.9%** | 🟢 **96.0%** | Window System & Presentation |
| 129 | `vkDestroyRenderPass` | 0 | 2 | 2 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 130 | `vkCmdSetScissor` | 0 | 2 | 2 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 131 | `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` | 0 | 1 | 1 | VK_KHR_surface<br>*(Added: 2016-02-16)* | 🟢 **91.7%** | 🟢 **97.9%** | 🟢 **96.0%** | Window System & Presentation |
| 132 | `vkGetPhysicalDeviceMemoryProperties2KHR` | 0 | 1 | 1 | VK_KHR_get_physical_device_properties2 / Core 1.1<br>*(Added: 2017-03-13 (Ext) / 2018-03-07 (Core 1.1))* | 🟢 **90.5%** | 🟢 **97.0%** | 🟢 **95.0%** | Memory Management |
| 133 | `vkGetBufferMemoryRequirements2KHR` | 0 | 1 | 1 | VK_KHR_get_memory_requirements2 / Core 1.1<br>*(Added: 2017-09-05 (Ext) / 2018-03-07 (Core 1.1))* | 🟢 **98.9%** | 🟢 **99.7%** | 🟢 **99.4%** | Memory Management |
| 134 | `vkDestroyFramebuffer` | 0 | 1 | 1 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 135 | `vkCreateWin32SurfaceKHR` | 0 | 1 | 1 | VK_KHR_win32_surface<br>*(Added: 2016-02-16)* | 🟡 **53.5%** | 🔴 **0.6%** | 🔴 **19.8%** | Window System & Presentation |
| 136 | `vkCreateScreenSurfaceQNX` | 0 | 1 | 1 | VK_QNX_screen_surface<br>*(Added: 2021-01-13)* | 🔴 **0.0%** | 🔴 **0.0%** | 🔴 **0.0%** | Window System & Presentation |
| 137 | `vkCreateRenderPass` | 0 | 1 | 1 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 138 | `vkCreateGraphicsPipelines` | 0 | 1 | 1 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 139 | `vkCreateFramebuffer` | 0 | 1 | 1 | Vulkan Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 140 | `vkCmdSetViewport` | 0 | 1 | 1 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 141 | `vkCmdDrawIndexed` | 0 | 1 | 1 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 142 | `vkCmdBindVertexBuffers` | 0 | 1 | 1 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
| 143 | `vkCmdBindIndexBuffer` | 0 | 1 | 1 | Vulkan 1.0 Core<br>*(Added: 2016-02-16)* | 🟢 **100.0%** | 🟢 **100.0%** | 🟢 **100.0%** | Raster & Dynamic Rendering |
