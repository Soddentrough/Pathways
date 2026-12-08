#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/Texture.hpp"
#include "vulkan/DeletionQueue.hpp"
#include "vulkan/SamplerCache.hpp"
#include "vulkan/TransferManager.hpp"
#include "vulkan/DescriptorHeap.hpp"
#include "rt/AccelerationStructure.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "scene/Material.hpp"
#include "core/Config.hpp"

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>

using namespace pathways;

static void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] Assertion failed: " << msg << std::endl;
        std::exit(1);
    }
}

int main() {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Vulkan 1.4+ Resource Layer Unit Tests         " << std::endl;
    std::cout << "==========================================================" << std::endl;

    // -------------------------------------------------------------------------
    // TEST 1: DeletionQueue Timeline-Keyed Deferred Reclamation
    // -------------------------------------------------------------------------
    std::cout << "[TEST 1] DeletionQueue timeline reclamation..." << std::endl;
    {
        bool d1 = false, d2 = false, d3 = false;
        DeletionQueue dq;
        {
            auto owned = std::make_unique<int>(42);
            dq.defer(1, [&]() { d1 = true; });
            dq.defer(1, std::move(owned));
            dq.defer(2, [&]() { d2 = true; });
            dq.defer(3, [&]() { d3 = true; });
        }
        check_true(dq.pendingCount() == 4, "DeletionQueue should hold 4 pending entries");
        check_true(dq.flush(0) == 0 && !d1 && !d2 && !d3, "flush(0) must not retire ticket >= 1");
        check_true(dq.flush(1) == 2 && d1 && !d2 && !d3, "flush(1) must retire only ticket 1 entries");
        check_true(dq.pendingCount() == 2, "2 entries should remain after flush(1)");
        check_true(dq.flush(2) == 1 && d2 && !d3, "flush(2) must retire ticket 2 entry");
        dq.flushAll();
        check_true(d3 && dq.pendingCount() == 0, "flushAll() must retire all remaining entries");
        std::cout << "  -> DeletionQueue verified." << std::endl;
    }

    // Check for hardware Vulkan 1.4 GPU before creating live context
    uint32_t hwGpuCount = 0;
    {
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
    }
    if (hwGpuCount == 0) {
        std::cout << "  -> [SKIP] No hardware Vulkan 1.4 GPU detected (CPU-only runner)." << std::endl;
        return 0;
    }

    Config config;
    config.headless = true;
    config.validation_layers = true;
    config.gpu_index = 0;

    VulkanContext context(config, VK_NULL_HANDLE, "Resource Layer Test");
    VkDevice device = context.getDevice();
    VmaAllocator allocator = context.getAllocator();
    VkQueue queue = context.getGraphicsQueue();
    uint32_t queueFamily = context.getGraphicsQueueFamily();

    {
        // ---------------------------------------------------------------------
        // TEST 2: SamplerCache Deduplication
        // ---------------------------------------------------------------------
        std::cout << "[TEST 2] SamplerCache deduplication..." << std::endl;
        SamplerCache samplerCache(device);
        auto e0 = samplerCache.getOrCreate(SamplerCache::makeSceneDefault(8, false));
        auto e1 = samplerCache.getOrCreate(SamplerCache::makeSceneDefault(8, false));
        auto e2 = samplerCache.getOrCreate(SamplerCache::makeSceneDefault(1, true));
        check_true(e0.sampler != VK_NULL_HANDLE, "Sampler 0 must be valid");
        check_true(e0.sampler == e1.sampler && e0.index == e1.index, "Identical SamplerDesc must deduplicate");
        check_true(e2.sampler != e0.sampler && e2.index == 1u, "Distinct SamplerDesc must allocate new slot");
        check_true(samplerCache.getCount() == 2u, "SamplerCache must hold exactly 2 unique samplers");
        std::cout << "  -> SamplerCache deduplication verified." << std::endl;

        // ---------------------------------------------------------------------
        // TEST 3: TransferManager Batched Buffer + Mipmapped RGBA8 + BC7 Mips + Overflow
        // ---------------------------------------------------------------------
        std::cout << "[TEST 3] TransferManager batched uploads & BC7 compressed texture..." << std::endl;
        TransferManager transfer(device, allocator, queue, queueFamily, 1024ull * 1024ull);

        constexpr size_t kBufBytes = 512ull * 1024ull;
        std::vector<uint32_t> srcPattern(kBufBytes / sizeof(uint32_t));
        for (size_t i = 0; i < srcPattern.size(); ++i) {
            srcPattern[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
        }

        Buffer devBuf(
            allocator, kBufBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );

        std::vector<uint8_t> rgbaPixels(128u * 128u * 4u, 0x7Fu);
        // 64x64 BC7 3-mip chain: 4096 B + 1024 B + 256 B (16 bytes per 4x4 block)
        std::vector<uint8_t> bc7Mip0(16u * 16u * 16u, 0x3Cu);
        std::vector<uint8_t> bc7Mip1(8u * 8u * 16u, 0x5Au);
        std::vector<uint8_t> bc7Mip2(4u * 4u * 16u, 0x99u);
        std::vector<MipUploadSlice> bc7Mips = {
            { bc7Mip0.data(), bc7Mip0.size(), 64, 64, 0 },
            { bc7Mip1.data(), bc7Mip1.size(), 32, 32, 1 },
            { bc7Mip2.data(), bc7Mip2.size(), 16, 16, 2 }
        };

        transfer.beginBatch();
        transfer.uploadBuffer(devBuf, srcPattern.data(), kBufBytes);
        auto texRgba = Texture::createBatched(
            device, allocator, transfer, samplerCache,
            128, 128, VK_FORMAT_R8G8B8A8_UNORM, rgbaPixels.data(), rgbaPixels.size(), false, true
        );
        auto texBc7 = Texture::createCompressedBatched(
            device, allocator, transfer, samplerCache,
            64, 64, VK_FORMAT_BC7_UNORM_BLOCK, bc7Mips
        );
        const uint64_t batchTicket = transfer.submitBatch();
        transfer.wait(batchTicket);

        check_true(texRgba && texRgba->getImage() != VK_NULL_HANDLE, "Batched RGBA8 texture must be valid");
        check_true(texRgba->getImageObj()->getMipLevels() == 8u, "128x128 mipmapped texture must have 8 mips");
        check_true(!texRgba->ownsSampler(), "Batched texture must borrow sampler from SamplerCache");
        check_true(texBc7 && texBc7->getImage() != VK_NULL_HANDLE, "Batched BC7 texture must be valid");
        check_true(texBc7->getImageObj()->getMipLevels() == 3u, "BC7 texture must have 3 mips");

        // Verify device buffer contents via readback
        auto verifyBufferReadback = [&](Buffer& srcDevBuf, const std::vector<uint32_t>& expected) {
            const VkDeviceSize bytes = expected.size() * sizeof(uint32_t);
            Buffer readback(
                allocator, bytes,
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
            VkCommandPool cmdPool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            poolInfo.queueFamilyIndex = queueFamily;
            vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool);

            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = cmdPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            vkAllocateCommandBuffers(device, &allocInfo, &cmd);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            VkBufferCopy copy{ 0, 0, bytes };
            vkCmdCopyBuffer(cmd, srcDevBuf.getBuffer(), readback.getBuffer(), 1, &copy);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &csi;
            vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);

            readback.invalidate(0, bytes);
            const uint32_t* got = static_cast<const uint32_t*>(readback.map());
            check_true(std::memcmp(got, expected.data(), bytes) == 0, "GPU buffer readback must match uploaded pattern");
            vkDestroyCommandPool(device, cmdPool, nullptr);
        };
        verifyBufferReadback(devBuf, srcPattern);

        // Overflow staging (> 1 MB ring) test
        constexpr size_t kBigBytes = 2ull * 1024ull * 1024ull;
        std::vector<uint32_t> bigPattern(kBigBytes / sizeof(uint32_t));
        for (size_t i = 0; i < bigPattern.size(); ++i) {
            bigPattern[i] = static_cast<uint32_t>(i ^ 0xDEADBEEFu);
        }
        Buffer bigDevBuf(
            allocator, kBigBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
        );
        transfer.beginBatch();
        transfer.uploadBuffer(bigDevBuf, bigPattern.data(), kBigBytes);
        check_true(transfer.getPendingOverflowCount() >= 1, "Overflow upload must stage via deferred deletion queue");
        const uint64_t bigTicket = transfer.submitBatch();
        transfer.wait(bigTicket);
        check_true(transfer.getPendingOverflowCount() == 0, "wait() must reclaim completed overflow staging buffers");
        verifyBufferReadback(bigDevBuf, bigPattern);
        std::cout << "  -> TransferManager batched & overflow uploads verified." << std::endl;

        // ---------------------------------------------------------------------
        // TEST 4: DescriptorHeap (VK_EXT_descriptor_heap)
        // ---------------------------------------------------------------------
        if (context.hasDescriptorHeap()) {
            std::cout << "[TEST 4] DescriptorHeap (VK_EXT_descriptor_heap)..." << std::endl;
            DescriptorHeap heap(context, 1024, 64);
            check_true(heap.isValid(), "DescriptorHeap must initialize cleanly when supported");

            const uint32_t bufSlot = heap.allocateResourceSlot();
            const uint32_t imgSlot = heap.allocateResourceSlot();
            const uint32_t sampSlot = heap.allocateSamplerSlot();
            check_true(bufSlot == 0u && imgSlot == 1u && sampSlot == 0u, "Sequential slot allocation mismatch");

            heap.writeBuffer(bufSlot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, devBuf.getDeviceAddress(device), kBufBytes);
            heap.writeSampledImage(imgSlot, texBc7->getImageObj()->getImageViewCreateInfo());
            heap.writeSampler(sampSlot, SamplerCache::makeSceneDefault(3, false).toCreateInfo());

            // Bind heaps inside a real command buffer and submit
            VkCommandPool cmdPool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
            poolInfo.queueFamilyIndex = queueFamily;
            vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool);

            VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            allocInfo.commandPool = cmdPool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            allocInfo.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            vkAllocateCommandBuffers(device, &allocInfo, &cmd);

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(cmd, &bi);
            heap.bind(cmd);
            vkEndCommandBuffer(cmd);

            VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
            csi.commandBuffer = cmd;
            VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
            si.commandBufferInfoCount = 1;
            si.pCommandBufferInfos = &csi;
            vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE);
            vkQueueWaitIdle(queue);
            vkDestroyCommandPool(device, cmdPool, nullptr);

            heap.freeResourceSlot(imgSlot);
            const uint32_t reused = heap.allocateResourceSlot();
            check_true(reused == imgSlot, "Freed resource slot must be reused on next allocation");
            check_true(heap.getActiveResourceCount() == 2u && heap.getActiveSamplerCount() == 1u,
                       "Active slot count tracking mismatch");
            std::cout << "  -> DescriptorHeap verified." << std::endl;
        } else {
            std::cout << "[TEST 4] DescriptorHeap [SKIP] VK_EXT_descriptor_heap not exposed on this GPU." << std::endl;
        }

        // ---------------------------------------------------------------------
        // TEST 5: Bindless Set 1 & 4095 Texture Limit (No Dummy Padding)
        // ---------------------------------------------------------------------
        std::cout << "[TEST 5] Bindless Set 1 (4095 limit, partial sparse slots, UPDATE_AFTER_BIND)..." << std::endl;
        {
            static_assert(MAX_SCENE_TEXTURES_LIMIT == 4095u, "Expected 12-bit 4095 texture cap");

            MaterialGPU mat{};
            mat.albedoTex = 1500u;
            mat.normalTex = 2500u;
            mat.mrTex = 4095u;
            mat.emissiveTex = 600u;
            mat.diffuseTransmissionTex = 1024u;
            mat.specularTex = 3333u;
            const ShadeMaterialGPU sm = createShadeMaterial(mat);
            check_true((sm.tex_flags.x & 0x0FFFu) == 1500u, "albedoTex ID > 512 must encode intact");
            check_true(((sm.tex_flags.x >> 16u) & 0x0FFFu) == 2500u, "normalTex ID > 512 must encode intact");
            check_true((sm.tex_flags.y & 0x0FFFu) == 4095u, "mrTex max ID 4095 must encode intact");
            check_true(((sm.tex_flags.y >> 16u) & 0x0FFFu) == 600u, "emissiveTex ID > 512 must encode intact");
            check_true((sm.tex_flags.z & 0x0FFFu) == 1024u, "diffuseTransmissionTex ID > 512 must encode intact");
            check_true(((sm.tex_flags.z >> 12u) & 0x0FFFu) == 3333u, "specularTex ID > 512 must encode intact");

            VkDescriptorSetLayoutBinding bindlessBinding{};
            bindlessBinding.binding = 0;
            bindlessBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            bindlessBinding.descriptorCount = MAX_SCENE_TEXTURES_LIMIT;
            bindlessBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

            const VkDescriptorBindingFlags bindlessFlags =
                VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT |
                VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT |
                VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT |
                VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;

            VkDescriptorSetLayoutBindingFlagsCreateInfo flagsInfo{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO
            };
            flagsInfo.bindingCount = 1;
            flagsInfo.pBindingFlags = &bindlessFlags;

            VkDescriptorSetLayoutCreateInfo set1LayoutInfo{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO
            };
            set1LayoutInfo.pNext = &flagsInfo;
            set1LayoutInfo.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
            set1LayoutInfo.bindingCount = 1;
            set1LayoutInfo.pBindings = &bindlessBinding;

            VkDescriptorSetLayout set1Layout = VK_NULL_HANDLE;
            check_true(vkCreateDescriptorSetLayout(device, &set1LayoutInfo, nullptr, &set1Layout) == VK_SUCCESS,
                       "Set 1 bindless descriptor layout created");

            VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, MAX_SCENE_TEXTURES_LIMIT };
            VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
            poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
            poolInfo.maxSets = 1;
            poolInfo.poolSizeCount = 1;
            poolInfo.pPoolSizes = &poolSize;

            VkDescriptorPool set1Pool = VK_NULL_HANDLE;
            check_true(vkCreateDescriptorPool(device, &poolInfo, nullptr, &set1Pool) == VK_SUCCESS,
                       "Set 1 bindless descriptor pool created");

            const uint32_t varCount = MAX_SCENE_TEXTURES_LIMIT;
            VkDescriptorSetVariableDescriptorCountAllocateInfo varInfo{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO
            };
            varInfo.descriptorSetCount = 1;
            varInfo.pDescriptorCounts = &varCount;

            VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
            allocInfo.pNext = &varInfo;
            allocInfo.descriptorPool = set1Pool;
            allocInfo.descriptorSetCount = 1;
            allocInfo.pSetLayouts = &set1Layout;

            VkDescriptorSet set1 = VK_NULL_HANDLE;
            check_true(vkAllocateDescriptorSets(device, &allocInfo, &set1) == VK_SUCCESS,
                       "Set 1 bindless descriptor set allocated with 4095 variable slots");

            const VkDescriptorImageInfo info0 = texRgba->getDescriptorInfo();
            const VkDescriptorImageInfo info1500 = texBc7->getDescriptorInfo();
            std::array<VkWriteDescriptorSet, 2> sparseWrites{};
            sparseWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            sparseWrites[0].dstSet = set1;
            sparseWrites[0].dstBinding = 0;
            sparseWrites[0].dstArrayElement = 0;
            sparseWrites[0].descriptorCount = 1;
            sparseWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            sparseWrites[0].pImageInfo = &info0;

            sparseWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            sparseWrites[1].dstSet = set1;
            sparseWrites[1].dstBinding = 0;
            sparseWrites[1].dstArrayElement = 1500;
            sparseWrites[1].descriptorCount = 1;
            sparseWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            sparseWrites[1].pImageInfo = &info1500;

            vkUpdateDescriptorSets(device, static_cast<uint32_t>(sparseWrites.size()), sparseWrites.data(), 0, nullptr);

            // Single-slot UPDATE_AFTER_BIND update beyond index 2000
            VkWriteDescriptorSet updateSlot2500{};
            updateSlot2500.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            updateSlot2500.dstSet = set1;
            updateSlot2500.dstBinding = 0;
            updateSlot2500.dstArrayElement = 2500;
            updateSlot2500.descriptorCount = 1;
            updateSlot2500.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            updateSlot2500.pImageInfo = &info0;
            vkUpdateDescriptorSets(device, 1, &updateSlot2500, 0, nullptr);

            vkDestroyDescriptorPool(device, set1Pool, nullptr);
            vkDestroyDescriptorSetLayout(device, set1Layout, nullptr);
            std::cout << "  -> Bindless Set 1 (4095 capacity, sparse slot writes, UPDATE_AFTER_BIND) verified." << std::endl;
        }

        // ---------------------------------------------------------------------
        // TEST 6 & 7: Async BLAS Compaction, Dynamic BLAS Refit & Growable GPU TLAS
        // ---------------------------------------------------------------------
        std::cout << "[TEST 6] Async BLAS build/compaction & dynamic BLAS refit..." << std::endl;
        {
            AccelerationStructureManager asMgr(device, allocator, queue, queueFamily);
            DeletionQueue rtDq;

            auto makeStripMesh = [&](uint32_t triCount, float zOffset,
                                     std::unique_ptr<Buffer>& outV,
                                     std::unique_ptr<Buffer>& outI,
                                     std::vector<glm::vec4>& outVerts) -> ASGeometryInput {
                outVerts.clear();
                std::vector<uint32_t> indices;
                for (uint32_t t = 0; t < triCount; ++t) {
                    const float x = static_cast<float>(t) * 0.5f;
                    const uint32_t base = static_cast<uint32_t>(outVerts.size());
                    outVerts.push_back({ x, 0.0f, zOffset, 1.0f });
                    outVerts.push_back({ x + 0.4f, 0.0f, zOffset, 1.0f });
                    outVerts.push_back({ x + 0.2f, 0.5f, zOffset, 1.0f });
                    indices.push_back(base);
                    indices.push_back(base + 1);
                    indices.push_back(base + 2);
                }
                const VkBufferUsageFlags rtGeomFlags =
                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                outV = std::make_unique<Buffer>(
                    allocator, outVerts.size() * sizeof(glm::vec4), rtGeomFlags,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                outV->copyFrom(outVerts.data(), outVerts.size() * sizeof(glm::vec4));

                outI = std::make_unique<Buffer>(
                    allocator, indices.size() * sizeof(uint32_t), rtGeomFlags,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                outI->copyFrom(indices.data(), indices.size() * sizeof(uint32_t));

                ASGeometryInput geom{};
                geom.vertexBufferAddress = outV->getDeviceAddress(device);
                geom.indexBufferAddress = outI->getDeviceAddress(device);
                geom.vertexCount = static_cast<uint32_t>(outVerts.size());
                geom.triangleCount = triCount;
                geom.vertexStride = sizeof(glm::vec4);
                geom.indexType = VK_INDEX_TYPE_UINT32;
                geom.isOpaque = true;
                return geom;
            };

            std::unique_ptr<Buffer> vBufA, iBufA, vBufB, iBufB;
            std::vector<glm::vec4> vertsA, vertsB;
            const ASGeometryInput geomA = makeStripMesh(32u, 0.0f, vBufA, iBufA, vertsA);
            const ASGeometryInput geomB = makeStripMesh(16u, 1.0f, vBufB, iBufB, vertsB);

            auto asyncBlases = asMgr.beginAsyncBlasBuild({ { geomA }, { geomB } });
            check_true(asyncBlases.size() == 2u, "beginAsyncBlasBuild must return 2 BLAS objects immediately");
            check_true(asyncBlases[0] && asyncBlases[0]->getHandle() != VK_NULL_HANDLE && asyncBlases[0]->getDeviceAddress() != 0,
                       "Initial async BLAS 0 must be immediately usable");
            check_true(asyncBlases[1] && asyncBlases[1]->getHandle() != VK_NULL_HANDLE && asyncBlases[1]->getDeviceAddress() != 0,
                       "Initial async BLAS 1 must be immediately usable");
            check_true(asMgr.getPendingAsyncBlasBatchCount() == 1u,
                       "Async BLAS batch must remain tracked until polled to completion");

            uint64_t pollFrame = 1;
            uint32_t pollIters = 0;
            while (asMgr.getPendingAsyncBlasBatchCount() > 0 && pollIters < 5000) {
                asMgr.pollAsyncBlasBuilds(&rtDq, pollFrame++);
                ++pollIters;
                if (asMgr.getPendingAsyncBlasBatchCount() > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            check_true(asMgr.getPendingAsyncBlasBatchCount() == 0u,
                       "pollAsyncBlasBuilds loop must complete async build & deferred compaction");
            check_true(asyncBlases[0]->getHandle() != VK_NULL_HANDLE && asyncBlases[0]->getDeviceAddress() != 0,
                       "Async BLAS 0 must remain valid after compaction");
            check_true(asyncBlases[1]->getHandle() != VK_NULL_HANDLE && asyncBlases[1]->getDeviceAddress() != 0,
                       "Async BLAS 1 must remain valid after compaction");
            rtDq.flush(pollFrame + 10);

            // Dynamic updatable BLAS + in-place refit
            const auto dynSizes = asMgr.getBLASBuildSizes({ geomA }, BLASBuildPolicy::DynamicUpdatable);
            auto dynBlas = asMgr.buildDynamicBLAS({ geomA });
            check_true(dynBlas && dynBlas->getHandle() != VK_NULL_HANDLE && dynBlas->getDeviceAddress() != 0,
                       "buildDynamicBLAS must return a valid BLAS handle");

            const VkDeviceSize dynScratchBytes = std::max<VkDeviceSize>(256, dynSizes.updateScratchSize) + 256;
            Buffer dynScratch(
                allocator, dynScratchBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 256
            );

            for (auto& v : vertsA) {
                v.y += 0.1f;
            }
            vBufA->copyFrom(vertsA.data(), vertsA.size() * sizeof(glm::vec4));

            VkCommandPool rtCmdPool = VK_NULL_HANDLE;
            VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            cpInfo.queueFamilyIndex = queueFamily;
            cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            check_true(vkCreateCommandPool(device, &cpInfo, nullptr, &rtCmdPool) == VK_SUCCESS, "RT test command pool created");

            VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbAlloc.commandPool = rtCmdPool;
            cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbAlloc.commandBufferCount = 1;
            VkCommandBuffer rtCmd = VK_NULL_HANDLE;
            check_true(vkAllocateCommandBuffers(device, &cbAlloc, &rtCmd) == VK_SUCCESS, "RT test command buffer allocated");

            auto submitAndWaitCmd = [&](VkCommandBuffer c) {
                VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
                csi.commandBuffer = c;
                VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
                si.commandBufferInfoCount = 1;
                si.pCommandBufferInfos = &csi;
                check_true(vkQueueSubmit2(queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS, "RT test submit succeeded");
                vkQueueWaitIdle(queue);
            };

            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkBeginCommandBuffer(rtCmd, &bi);
            asMgr.recordUpdateBLAS(rtCmd, { geomA }, dynBlas.get(), &dynScratch, true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            std::cout << "  -> Async BLAS build/compaction & dynamic BLAS refit verified." << std::endl;

            // -----------------------------------------------------------------
            // TEST 7: Growable GpuTlasUpdatePipeline, Dirty Spans, Slot Lifecycle, Cadence
            // -----------------------------------------------------------------
            std::cout << "[TEST 7] Growable GpuTlasUpdatePipeline, dirty-range coalescing, slot lifecycle & rebuild cadence..." << std::endl;
            auto loadSpv = [](const std::string& name) -> std::vector<char> {
                std::vector<std::filesystem::path> cands = {
#ifdef SHADER_DIR
                    std::filesystem::path(SHADER_DIR) / name,
#endif
                    std::filesystem::current_path() / "shaders" / name,
                    std::filesystem::current_path() / "build" / "shaders" / name,
                    std::filesystem::current_path() / "build" / "windows-clang-release" / "shaders" / name
                };
                for (const auto& p : cands) {
                    std::ifstream f(p, std::ios::binary | std::ios::ate);
                    if (f.is_open()) {
                        const size_t sz = static_cast<size_t>(f.tellg());
                        std::vector<char> buf(sz);
                        f.seekg(0);
                        f.read(buf.data(), static_cast<std::streamsize>(sz));
                        return buf;
                    }
                }
                return {};
            };
            const std::vector<char> spv = loadSpv("update_tlas_instances.comp.spv");
            check_true(!spv.empty(), "update_tlas_instances.comp.spv must be loadable");

            const VkDeviceAddress blasAddr = asyncBlases[0]->getDeviceAddress();
            constexpr uint32_t kInitialInstCount = 16u;
            std::vector<ASInstanceInput> instInputs(kInitialInstCount);
            std::vector<InstanceGPU> shaderInsts(kInitialInstCount);
            for (uint32_t i = 0; i < kInitialInstCount; ++i) {
                instInputs[i].blasAddress = blasAddr;
                instInputs[i].transform = glm::translate(glm::mat4(1.0f), glm::vec3(static_cast<float>(i), 0.0f, 0.0f));
                instInputs[i].customIndex = i;
                shaderInsts[i].transform = instInputs[i].transform;
                shaderInsts[i].invTransform = instInputs[i].transform;
            }

            Buffer shaderInstBuf(
                allocator, 32ull * sizeof(InstanceGPU),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
            );

            GpuTlasUpdatePipeline gpuTlas(device, allocator, context.hasSubgroupSizeControl());
            gpuTlas.initBuffers(instInputs, &asMgr);
            gpuTlas.initShaderInstances(&shaderInstBuf, shaderInsts);
            gpuTlas.createPipeline(spv);
            gpuTlas.updateDescriptors();

            auto tlas = asMgr.createTLAS(kInitialInstCount);
            check_true(tlas && tlas->getHandle() != VK_NULL_HANDLE, "Initial 16-instance TLAS created");

            // Frame 0: Full initial upload -> 1 coalesced span of 16 instances
            gpuTlas.markDirty();
            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 0u, &asMgr, tlas.get(), /*updateMode=*/false);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(gpuTlas.getLastUploadedInputRanges() == 1u,
                       "Frame 0 must upload all 16 instances as 1 contiguous span");
            const VkDeviceSize expectedFrame0Bytes =
                kInitialInstCount * (sizeof(ASInstanceGPUData) + sizeof(ClusterLodCutMetadata));
            check_true(gpuTlas.getLastUploadedBytes() == expectedFrame0Bytes,
                       "Frame 0 uploaded byte count must match 16 instances + initial LOD metadata");

            // Frame 1: Dirty only non-adjacent slots 2 and 10 -> 2 coalesced ranges of 1 instance each
            gpuTlas.setInstanceVisibilityMask(2u, 0xFEu);
            gpuTlas.setInstanceVisibilityMask(10u, 0x7Fu);
            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 1u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(gpuTlas.getLastUploadedInputRanges() == 2u,
                       "Non-adjacent dirty slots 2 and 10 must coalesce into exactly 2 copy ranges");
            check_true(gpuTlas.getLastUploadedBytes() == 2ull * sizeof(ASInstanceGPUData),
                       "Coalesced dirty upload must transfer only 2 ASInstanceGPUData entries");

            // Grow from 16 -> 17 instances
            ASInstanceInput extraInst{};
            extraInst.blasAddress = blasAddr;
            extraInst.transform = glm::translate(glm::mat4(1.0f), glm::vec3(20.0f, 0.0f, 0.0f));
            extraInst.customIndex = 16u;
            const uint32_t addedSlot = gpuTlas.addInstance(extraInst, &asMgr, &rtDq, 2u);
            check_true(addedSlot == 16u, "addInstance past initial size must return slot 16");
            check_true(gpuTlas.getInstanceCount() == 17u && gpuTlas.getInstanceCapacity() > 16u,
                       "GpuTlasUpdatePipeline capacity must grow dynamically");
            check_true(gpuTlas.requiresFullTlasRebuild(), "Growing TLAS capacity must schedule full rebuild");

            const bool tlasGrew = gpuTlas.ensureTlasMatchesCapacity(&asMgr, tlas, &rtDq, 2u);
            check_true(tlasGrew && tlas && tlas->getHandle() != VK_NULL_HANDLE,
                       "ensureTlasMatchesCapacity must grow TLAS handle to match expanded capacity");

            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 0u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(!gpuTlas.requiresFullTlasRebuild(),
                       "recordGpuTlasUpdate after growth must perform full rebuild and clear rebuild flag");

            // Slot removal + reuse
            gpuTlas.removeInstance(5u);
            check_true(gpuTlas.getCpuInputInstances()[5u].mask == 0u,
                       "removeInstance must zero visibility mask");
            check_true(gpuTlas.getActiveFreeSlotCount() == 1u,
                       "removeInstance must push freed slot index");
            const uint32_t reusedSlot = gpuTlas.addInstance(extraInst, &asMgr, &rtDq, 3u);
            check_true(reusedSlot == 5u && gpuTlas.getActiveFreeSlotCount() == 0u,
                       "addInstance must reuse freed slot index 5");

            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 1u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);

            // Periodic full rebuild cadence = 2 refits
            gpuTlas.setFullRebuildCadence(2u);
            check_true(gpuTlas.getRefitsSinceFullRebuild() == 0u,
                       "Post-rebuild refit counter must start at 0");

            gpuTlas.setInstanceVisibilityMask(0u, 0xF0u);
            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 0u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(gpuTlas.getRefitsSinceFullRebuild() == 1u && !gpuTlas.requiresFullTlasRebuild(),
                       "First refit under cadence 2 must stay in refit mode");

            gpuTlas.setInstanceVisibilityMask(1u, 0xE0u);
            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 1u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(gpuTlas.getRefitsSinceFullRebuild() == 2u && gpuTlas.requiresFullTlasRebuild(),
                       "Second refit under cadence 2 must arm periodic full rebuild");

            gpuTlas.setInstanceVisibilityMask(3u, 0xD0u);
            vkResetCommandBuffer(rtCmd, 0);
            vkBeginCommandBuffer(rtCmd, &bi);
            gpuTlas.recordGpuTlasUpdate(rtCmd, 0u, &asMgr, tlas.get(), /*updateMode=*/true);
            vkEndCommandBuffer(rtCmd);
            submitAndWaitCmd(rtCmd);
            check_true(gpuTlas.getRefitsSinceFullRebuild() == 0u && !gpuTlas.requiresFullTlasRebuild(),
                       "Third update must automatically trigger full TLAS rebuild and reset counter");

            vkQueueWaitIdle(queue);
            vkDestroyCommandPool(device, rtCmdPool, nullptr);
            tlas.reset();
            dynBlas.reset();
            asyncBlases.clear();
            rtDq.flushAll();
            std::cout << "  -> Growable GpuTlasUpdatePipeline, dirty coalescing, slot reuse & rebuild cadence verified." << std::endl;
        }
    }

    vkDeviceWaitIdle(device);
    check_true(context.getValidationErrors() == 0, "Zero Vulkan validation errors across resource layer tests");
    std::cout << "\n[SUCCESS] All Resource Layer tests passed with 0 validation errors!" << std::endl;
    return 0;
}
