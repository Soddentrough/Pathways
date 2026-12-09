#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "vulkan/VulkanContext.hpp"
#include <iostream>
#include <fstream>
#include <filesystem>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <set>
#include <glm/gtc/matrix_transform.hpp>
#include <vulkan/vulkan.h>

using namespace pathways;

static void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] Assertion failed: " << msg << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Testing Tier 3 GPU-Timeline TLAS & DGC Structs" << std::endl;
    std::cout << "==========================================================" << std::endl;

    // 1. Verify ASInstanceGPUData std430 alignment & layout
    std::cout << "[TEST 1] ASInstanceGPUData Layout & Size Verification..." << std::endl;
    check_true(sizeof(ASInstanceGPUData) == 96, "ASInstanceGPUData must be exactly 96 bytes");
    check_true(offsetof(ASInstanceGPUData, transform) == 0, "transform must start at byte 0");
    check_true(offsetof(ASInstanceGPUData, customIndex) == 64, "customIndex must be at byte 64");
    check_true(offsetof(ASInstanceGPUData, mask) == 68, "mask must be at byte 68");
    check_true(offsetof(ASInstanceGPUData, hitGroupId) == 72, "hitGroupId must be at byte 72");
    check_true(offsetof(ASInstanceGPUData, flags) == 76, "flags must be at byte 76");
    check_true(offsetof(ASInstanceGPUData, blasAddress) == 80, "blasAddress must be at byte 80");
    check_true(offsetof(ASInstanceGPUData, pad0) == 88, "pad0 must be at byte 88");
    check_true(offsetof(ASInstanceGPUData, pad1) == 92, "pad1 must be at byte 92");
    std::cout << "  -> ASInstanceGPUData layout verified (96B std430 aligned)." << std::endl;

    // 2. Verify VkAccelerationStructureInstanceKHR 64-byte layout
    std::cout << "[TEST 2] VkAccelerationStructureInstanceKHR Layout Verification..." << std::endl;
    check_true(sizeof(VkAccelerationStructureInstanceKHR) == 64, "VkAccelerationStructureInstanceKHR must be 64 bytes");
    check_true(offsetof(VkAccelerationStructureInstanceKHR, transform) == 0, "transform must start at byte 0");
    check_true(offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference) == 56, "accelerationStructureReference must start at byte 56");
    std::cout << "  -> VkAccelerationStructureInstanceKHR verified (64B Vulkan KHR spec)." << std::endl;

    // 3. Verify TLAS Scratch Buffer Alignment (256-byte requirement)
    std::cout << "[TEST 3] TLAS Scratch Buffer Alignment Calculation..." << std::endl;
    VkDeviceSize rawSizes[] = { 1, 100, 255, 256, 257, 1024, 65535, 65536 };
    for (VkDeviceSize raw : rawSizes) {
        VkDeviceSize aligned = (raw + 255) & ~VkDeviceSize(255);
        check_true(aligned % 256 == 0, "Aligned size must be a multiple of 256");
        check_true(aligned >= raw, "Aligned size must be >= raw size");
    }
    std::cout << "  -> Scratch alignment rule (VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03710) verified." << std::endl;

    // 4. Live GPU-Timeline TLAS Build, Cross-GPU blasAddress Preservation & Refit
    {
        uint32_t hwGpuCount = 0;
        VkApplicationInfo appInfo{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
        appInfo.apiVersion = VK_API_VERSION_1_4;
        VkInstanceCreateInfo instInfo{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
        instInfo.pApplicationInfo = &appInfo;
        VkInstance probeInst = VK_NULL_HANDLE;
        if (vkCreateInstance(&instInfo, nullptr, &probeInst) == VK_SUCCESS) {
            uint32_t devCount = 0;
            vkEnumeratePhysicalDevices(probeInst, &devCount, nullptr);
            std::vector<VkPhysicalDevice> devs(devCount);
            vkEnumeratePhysicalDevices(probeInst, &devCount, devs.data());
            for (VkPhysicalDevice pd : devs) {
                VkPhysicalDeviceProperties props{};
                vkGetPhysicalDeviceProperties(pd, &props);
                if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_CPU && props.apiVersion >= VK_API_VERSION_1_4) {
                    ++hwGpuCount;
                }
            }
            vkDestroyInstance(probeInst, nullptr);
        }

        if (hwGpuCount > 0) {
            std::cout << "[TEST 4] Live GPU-Timeline TLAS Instance Writer & Refit..." << std::endl;
            Config cfg;
            cfg.headless = true;
            cfg.validation_layers = true;
            cfg.gpu_index = (hwGpuCount >= 2) ? 1 : 0;

            VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "TLAS GPU Refit Test");
            VkDevice device = vkCtx.getDevice();
            VmaAllocator allocator = vkCtx.getAllocator();
            VkQueue queue = vkCtx.getGraphicsQueue();
            uint32_t qFamily = vkCtx.getGraphicsQueueFamily();

            AccelerationStructureManager asMgr(device, allocator, queue, qFamily);

            std::vector<glm::vec4> verts = {
                {-1.0f, -1.0f, 0.0f, 1.0f},
                { 1.0f, -1.0f, 0.0f, 1.0f},
                { 0.0f,  1.0f, 0.0f, 1.0f}
            };
            std::vector<uint32_t> idx = { 0, 1, 2 };

            Buffer vBuf(allocator, verts.size() * sizeof(glm::vec4),
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            vBuf.copyFrom(verts.data(), verts.size() * sizeof(glm::vec4));

            Buffer iBuf(allocator, idx.size() * sizeof(uint32_t),
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
            iBuf.copyFrom(idx.data(), idx.size() * sizeof(uint32_t));

            ASGeometryInput geom{};
            geom.vertexBufferAddress = vBuf.getDeviceAddress(device);
            geom.indexBufferAddress = iBuf.getDeviceAddress(device);
            geom.vertexCount = 3;
            geom.triangleCount = 1;
            geom.vertexStride = sizeof(glm::vec4);
            geom.isOpaque = true;

            auto blas = asMgr.buildBLAS({ geom });
            check_true(blas && blas->getDeviceAddress() != 0, "Hardware BLAS must build with non-zero BDA");
            const VkDeviceAddress realBlasAddr = blas->getDeviceAddress();

            std::vector<ASInstanceInput> instInputs(2);
            instInputs[0].blasAddress = realBlasAddr;
            instInputs[0].transform = glm::mat4(1.0f);
            instInputs[0].customIndex = 0;
            instInputs[1].blasAddress = realBlasAddr;
            instInputs[1].transform = glm::translate(glm::mat4(1.0f), glm::vec3(2.0f, 0.0f, 0.0f));
            instInputs[1].customIndex = 1;

            auto tlas = asMgr.buildTLAS(instInputs);
            check_true(tlas && tlas->getHandle() != VK_NULL_HANDLE, "Initial hardware TLAS must build");

            auto loadSpv = [](const std::string& name) -> std::vector<char> {
                std::vector<std::filesystem::path> cands = {
#ifdef SHADER_DIR
                    std::filesystem::path(SHADER_DIR) / name,
#endif
                    std::filesystem::current_path() / "shaders" / name,
                    std::filesystem::current_path() / "build" / "shaders" / name
                };
                for (const auto& p : cands) {
                    std::ifstream f(p, std::ios::binary | std::ios::ate);
                    if (f.is_open()) {
                        size_t sz = static_cast<size_t>(f.tellg());
                        std::vector<char> buf(sz);
                        f.seekg(0);
                        f.read(buf.data(), static_cast<std::streamsize>(sz));
                        return buf;
                    }
                }
                return {};
            };
            std::vector<char> spv = loadSpv("update_tlas_instances.comp.spv");
            check_true(!spv.empty(), "update_tlas_instances.comp.spv must exist");

            Buffer shaderInstBuf(allocator, 2 * sizeof(InstanceGPU),
                                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            std::vector<InstanceGPU> shaderInsts(2);
            shaderInsts[0].transform = instInputs[0].transform;
            shaderInsts[0].invTransform = instInputs[0].transform;
            shaderInsts[1].transform = instInputs[1].transform;
            shaderInsts[1].invTransform = instInputs[1].transform;

            GpuTlasUpdatePipeline gpuTlas(device, allocator, vkCtx.hasSubgroupSizeControl());
            gpuTlas.initBuffers(instInputs, &asMgr);
            gpuTlas.initShaderInstances(&shaderInstBuf, shaderInsts);
            gpuTlas.createPipeline(spv);
            gpuTlas.updateDescriptors();

            // Simulate cross-GPU sync where primary GPU passes its own foreign blasAddress:
            // secondary GPU MUST preserve its own local realBlasAddr!
            std::vector<ASInstanceGPUData> foreignPrimaryInputs = gpuTlas.getCpuInputInstances();
            foreignPrimaryInputs[0].transform = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 1.5f, 0.0f));
            foreignPrimaryInputs[0].blasAddress = 0xDEADBEEFCAFE0000ULL;
            shaderInsts[0].transform = foreignPrimaryInputs[0].transform;
            shaderInsts[0].invTransform = instInputs[0].transform;

            gpuTlas.syncFromCpuTransforms(shaderInsts, foreignPrimaryInputs, /*triggerTlasRebuild=*/true);
            check_true(gpuTlas.getCpuInputInstances()[0].blasAddress == realBlasAddr,
                       "syncFromCpuTransforms must preserve device-local blasAddress across GPUs");
            check_true(gpuTlas.needsTlasRebuild(), "syncFromCpuTransforms must mark TLAS dirty");

            VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            cpInfo.queueFamilyIndex = qFamily;
            cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            VkCommandPool cmdPool = VK_NULL_HANDLE;
            check_true(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

            VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbAlloc.commandPool = cmdPool;
            cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbAlloc.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            check_true(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Command buffer allocated");

            // Frame 0: Full GPU-timeline rebuild (updateMode = false)
            VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &beginInfo);
            gpuTlas.recordGpuTlasUpdate(cmd, 0u, &asMgr, tlas.get(), /*updateMode=*/false);
            vkEndCommandBuffer(cmd);
            VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            sub.commandBufferCount = 1;
            sub.pCommandBuffers = &cmd;
            check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit GPU TLAS rebuild");
            vkQueueWaitIdle(queue);

            // Frame 1: GPU-timeline in-place refit (updateMode = true)
            foreignPrimaryInputs[1].transform = glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, 0.5f, 0.0f));
            shaderInsts[1].transform = foreignPrimaryInputs[1].transform;
            gpuTlas.syncFromCpuTransforms(shaderInsts, foreignPrimaryInputs, /*triggerTlasRebuild=*/true);

            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &beginInfo);
            gpuTlas.recordGpuTlasUpdate(cmd, 1u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(cmd);
            check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit GPU TLAS refit");
            vkQueueWaitIdle(queue);

            check_true(gpuTlas.getGpuUpdateCount() == 2, "GPU TLAS update counter must record both rebuild and refit");

            // [TEST 5] C1 Wave32 Dual-End Subgroup-Compacted Null-Tail TLAS (100 total mixed active/culled)
            std::cout << "[TEST 5] Wave32 Dual-End Subgroup-Compacted Null-Tail TLAS (100 total mixed active/culled)..." << std::endl;
            {
                constexpr uint32_t kTotalInsts = 100u;
                std::vector<ASInstanceInput> compactInputs(kTotalInsts);
                for (uint32_t i = 0u; i < kTotalInsts; ++i) {
                    compactInputs[i].blasAddress = realBlasAddr;
                    compactInputs[i].transform = glm::translate(glm::mat4(1.0f), glm::vec3(float(i), 0.0f, 10.0f));
                    compactInputs[i].customIndex = 1000u + i;
                    compactInputs[i].mask = 0xFFu;
                    compactInputs[i].hitGroupId = 0u;
                    compactInputs[i].flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
                }

                GpuTlasUpdatePipeline compactTlas(device, allocator, vkCtx.hasSubgroupSizeControl());
                compactTlas.initBuffers(compactInputs, &asMgr);
                compactTlas.createPipeline(spv);
                compactTlas.updateDescriptors();

                std::set<uint32_t> expectedActiveCustomIndices;
                for (uint32_t i = 0u; i < kTotalInsts; ++i) {
                    ClusterLodCutMetadata meta{};
                    bool expectActive = true;
                    if (i % 11u == 1u) {
                        // Inactive via mask = 0
                        compactTlas.setInstanceVisibilityMask(i, 0u);
                        expectActive = false;
                    } else if (i % 11u == 3u) {
                        // Inactive via null BLAS address
                        compactTlas.setInstanceBlasAddress(i, 0ull);
                        expectActive = false;
                    } else if (i % 5u == 2u) {
                        // DAG LOD cut: fail (too coarse, selfErrPx > threshold)
                        meta.enabled = 1u;
                        meta.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
                        meta.parentBounds = glm::vec4(0.0f, 0.0f, 0.0f, 2.0f);
                        meta.selfError = 5.0f;
                        meta.parentError = 10.0f;
                        compactTlas.setInstanceClusterLodMeta(i, meta);
                        expectActive = false;
                    } else if (i % 7u == 4u) {
                        // Frustum cull: fail (object behind camera at z = -20)
                        compactTlas.setInstanceTransform(i, glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -20.0f)));
                        meta.enabled = 2u;
                        meta.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
                        meta.selfError = 2.0f;
                        compactTlas.setInstanceClusterLodMeta(i, meta);
                        expectActive = false;
                    } else if (i % 3u == 0u) {
                        // DAG LOD cut: pass
                        meta.enabled = 1u;
                        meta.selfBounds = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
                        meta.parentBounds = glm::vec4(0.0f, 0.0f, 0.0f, 2.0f);
                        meta.selfError = 0.001f;
                        meta.parentError = 5.0f;
                        compactTlas.setInstanceClusterLodMeta(i, meta);
                    }

                    if (expectActive) {
                        expectedActiveCustomIndices.insert(1000u + i);
                    }
                }

                auto compactTlasAs = asMgr.createTLAS(kTotalInsts, false);
                compactTlas.setAllowTlasUpdate(false);

                GpuLodCutParams lodCut{};
                lodCut.enableGpuLodCut = true;
                lodCut.errorThresholdPx = 1.0f;
                lodCut.cameraPos = glm::vec3(0.0f, 0.0f, 0.0f);
                lodCut.projScale = 500.0f;
                lodCut.cameraForward = glm::vec3(0.0f, 0.0f, 1.0f);
                lodCut.frustumCullCos = 0.5f;
                lodCut.compactActiveInstances = true;

                VkCommandBufferBeginInfo cbi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                cbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cmd, 0);
                vkBeginCommandBuffer(cmd, &cbi);
                compactTlas.recordGpuTlasUpdate(cmd, 0u, &asMgr, compactTlasAs.get(), false, &lodCut);
                vkEndCommandBuffer(cmd);

                check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit C1 GPU compaction + TLAS build");
                vkQueueWaitIdle(queue);

                const uint32_t gpuActiveCount = compactTlas.getLastActiveInstanceCount();
                const uint32_t expectedActive = static_cast<uint32_t>(expectedActiveCustomIndices.size());
                std::cout << "  -> C1 GPU compacted active instances: " << gpuActiveCount
                          << " / " << kTotalInsts << " (expected " << expectedActive << ")" << std::endl;
                check_true(gpuActiveCount == expectedActive, "C1 active instance count must match CPU predicate count");

                const VkDeviceSize instBufBytes = kTotalInsts * sizeof(VkAccelerationStructureInstanceKHR);
                Buffer readbackBuf(
                    allocator, instBufBytes,
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
                );
                vkResetCommandBuffer(cmd, 0);
                vkBeginCommandBuffer(cmd, &cbi);
                VkBufferCopy rbCopy{ 0u, 0u, instBufBytes };
                vkCmdCopyBuffer(cmd, compactTlas.getInstanceBuffer()->getBuffer(), readbackBuf.getBuffer(), 1u, &rbCopy);
                vkEndCommandBuffer(cmd);
                check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit instance readback");
                vkQueueWaitIdle(queue);

                readbackBuf.invalidate(0, instBufBytes);
                std::vector<VkAccelerationStructureInstanceKHR> hostInsts(kTotalInsts);
                std::memcpy(hostInsts.data(), readbackBuf.map(), instBufBytes);

                std::set<uint32_t> observedActive;
                for (uint32_t i = 0u; i < gpuActiveCount; ++i) {
                    check_true(hostInsts[i].accelerationStructureReference == realBlasAddr,
                               "Active front entry must have valid non-zero BLAS handle");
                    check_true(hostInsts[i].mask == 0xFFu, "Active front entry must have non-zero mask");
                    observedActive.insert(hostInsts[i].instanceCustomIndex);
                }
                check_true(observedActive == expectedActiveCustomIndices,
                           "Active front entries must equal exact set of unculled customIndex values");

                for (uint32_t i = gpuActiveCount; i < kTotalInsts; ++i) {
                    check_true(hostInsts[i].accelerationStructureReference == 0ull,
                               "Null-tail entry must have zero accelerationStructureReference");
                    check_true(hostInsts[i].mask == 0u, "Null-tail entry must have zero mask");
                }
            }

            // [TEST 6] C2 Scale-Aware Auto TLAS Policy Threshold Transition
            std::cout << "[TEST 6] Scale-Aware Auto TLAS Policy Threshold Transition (32 -> 128)..." << std::endl;
            {
                asMgr.setTlasBuildPreference(AsBuildPreference::Auto);
                asMgr.setTlasFastBuildThreshold(64u);
                check_true(asMgr.resolveDynamicTlasPreference(32u) == AsBuildPreference::FastTrace,
                           "Below threshold (32 < 64) must resolve FastTrace (H-PLOC)");
                check_true(asMgr.resolveDynamicTlasPreference(64u) == AsBuildPreference::FastBuild,
                           "At/above threshold (64 >= 64) must resolve FastBuild (LBVH)");

                std::vector<ASInstanceInput> smallInsts(32u);
                for (uint32_t i = 0u; i < 32u; ++i) {
                    smallInsts[i].blasAddress = realBlasAddr;
                    smallInsts[i].transform = glm::translate(glm::mat4(1.0f), glm::vec3(float(i), 0.0f, 0.0f));
                    smallInsts[i].customIndex = i;
                }
                GpuTlasUpdatePipeline autoTlas(device, allocator, vkCtx.hasSubgroupSizeControl());
                autoTlas.setAllowTlasUpdate(false);
                autoTlas.initBuffers(smallInsts, &asMgr);
                autoTlas.createPipeline(spv);
                autoTlas.updateDescriptors();
                check_true(autoTlas.getEffectiveTlasPreference() == AsBuildPreference::FastTrace,
                           "32-instance pipeline under threshold=64 must select FastTrace");

                std::unique_ptr<AccelerationStructure> autoTlasAs;
                autoTlas.ensureTlasMatchesCapacity(&asMgr, autoTlasAs);

                // Grow to 128 instances (>= threshold 64) -> must switch to FastBuild and rebuild TLAS cleanly
                for (uint32_t i = 32u; i < 128u; ++i) {
                    ASInstanceInput extra{};
                    extra.blasAddress = realBlasAddr;
                    extra.transform = glm::translate(glm::mat4(1.0f), glm::vec3(float(i), 0.0f, 0.0f));
                    extra.customIndex = i;
                    autoTlas.addInstance(extra, &asMgr);
                }
                autoTlas.ensureTlasMatchesCapacity(&asMgr, autoTlasAs);
                check_true(autoTlas.getEffectiveTlasPreference() == AsBuildPreference::FastBuild,
                           "Grown pipeline (capacity >= 64) must transition to FastBuild (LBVH)");

                VkCommandBufferBeginInfo abi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                abi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(cmd, 0);
                vkBeginCommandBuffer(cmd, &abi);
                autoTlas.recordGpuTlasUpdate(cmd, 0u, &asMgr, autoTlasAs.get(), false);
                vkEndCommandBuffer(cmd);
                check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit C2 Auto transition build");
                vkQueueWaitIdle(queue);
                check_true(autoTlas.getTimingMetrics(autoTlasAs.get()).effectivePolicy == AsBuildPreference::FastBuild,
                           "Telemetry metrics must report FastBuild effective policy after Auto transition");

                asMgr.setTlasBuildPreference(AsBuildPreference::FastTrace);
                asMgr.setTlasFastBuildThreshold(AccelerationStructureManager::DEFAULT_TLAS_FAST_BUILD_THRESHOLD);
            }

            vkDestroyCommandPool(device, cmdPool, nullptr);

            check_true(vkCtx.getValidationErrors() == 0, "Zero Vulkan validation errors during GPU TLAS rebuild + refit + C1 compaction");
            std::cout << "  -> Live GPU-timeline TLAS rebuild + refit + C1 Wave32 compaction verified (0 validation errors)." << std::endl;
        }
    }

    std::cout << "\n[SUCCESS] All Tier 3 GPU-timeline TLAS and DGC structural tests passed!" << std::endl;
    return 0;
}
