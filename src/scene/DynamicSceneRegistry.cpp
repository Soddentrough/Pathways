#include "scene/DynamicSceneRegistry.hpp"
#include "rt/WavefrontPipeline.hpp"
#include "rt/CausticsPipeline.hpp"
#include "rt/GpuTlasUpdatePipeline.hpp"
#include "core/Logger.hpp"

#include <glm/gtc/matrix_inverse.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace pathways {

namespace {

VkDeviceSize alignUpBytes(VkDeviceSize v, VkDeviceSize align) {
    return (v + align - 1) & ~(align - 1);
}

VkDeviceSize queryAllocationSizeBytes(VmaAllocator allocator, VmaAllocation alloc) {
    if (!allocator || !alloc) {
        return 0ull;
    }
    VmaAllocationInfo info{};
    vmaGetAllocationInfo(allocator, alloc, &info);
    return info.size;
}

VkDeviceSize computeMeshVramBytes(VmaAllocator allocator, const DynamicMeshRecord& rec) {
    auto bufBytes = [allocator](const Buffer* b) -> VkDeviceSize {
        if (!b) return 0ull;
        const VkDeviceSize a = queryAllocationSizeBytes(allocator, b->getAllocation());
        return (a > 0ull) ? a : b->getSize();
    };
    VkDeviceSize total = 0ull;
    total += bufBytes(rec.vertexBuffer.get());
    total += bufBytes(rec.indexBuffer.get());
    total += bufBytes(rec.shadeTriangleBuffer.get());
    total += bufBytes(rec.updateScratchBuffer.get());
    if (rec.blas) {
        total += rec.blas->getSize();
    }
    return total;
}

VkDeviceSize computeTextureVramBytes(VmaAllocator allocator, const DynamicTextureRecord& rec) {
    auto texBytes = [allocator](const Texture* t) -> VkDeviceSize {
        if (!t || !t->getImageObj()) return 0ull;
        return queryAllocationSizeBytes(allocator, t->getImageObj()->getAllocation());
    };
    return texBytes(rec.texture.get()) +
           texBytes(rec.pendingTexture.get()) +
           texBytes(rec.lowResFallback.get());
}

bool prepareNormalizedMeshData(
    std::vector<glm::vec4> positions,
    std::vector<uint32_t> indices,
    std::vector<TriangleGPU> tris,
    BLASBuildPolicy blasPolicy,
    bool isOpaque,
    DynamicMeshRecord& outRec,
    std::vector<glm::vec4>& outPositions,
    std::vector<uint32_t>& outIndices,
    std::vector<TriangleShadeGPU>& outShadeTris)
{
    if (positions.empty() && !tris.empty()) {
        positions.reserve(tris.size() * 3u);
        indices.reserve(tris.size() * 3u);
        for (size_t t = 0; t < tris.size(); ++t) {
            uint32_t base = static_cast<uint32_t>(positions.size());
            positions.push_back(glm::vec4(glm::vec3(tris[t].v0.position), 1.0f));
            positions.push_back(glm::vec4(glm::vec3(tris[t].v1.position), 1.0f));
            positions.push_back(glm::vec4(glm::vec3(tris[t].v2.position), 1.0f));
            indices.push_back(base + 0u);
            indices.push_back(base + 1u);
            indices.push_back(base + 2u);
        }
    }

    if (positions.empty()) {
        return false;
    }

    if (indices.empty()) {
        const uint32_t triCount = static_cast<uint32_t>(positions.size() / 3u);
        indices.resize(triCount * 3u);
        for (uint32_t i = 0; i < triCount * 3u; ++i) {
            indices[i] = i;
        }
    }

    const uint32_t triCount = static_cast<uint32_t>(indices.size() / 3u);
    if (triCount == 0u) {
        return false;
    }

    if (tris.empty()) {
        tris.resize(triCount);
        for (uint32_t t = 0; t < triCount; ++t) {
            const glm::vec3 p0 = glm::vec3(positions[indices[t * 3u + 0u]]);
            const glm::vec3 p1 = glm::vec3(positions[indices[t * 3u + 1u]]);
            const glm::vec3 p2 = glm::vec3(positions[indices[t * 3u + 2u]]);
            glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
            float len = glm::length(cr);
            glm::vec3 n = (len > 1e-6f) ? (cr / len) : glm::vec3(0.0f, 1.0f, 0.0f);

            TriangleGPU g{};
            g.v0.position = glm::vec4(p0, 0.0f);
            g.v1.position = glm::vec4(p1, 1.0f);
            g.v2.position = glm::vec4(p2, 0.0f);
            g.v0.normal = glm::vec4(n, 0.0f);
            g.v1.normal = glm::vec4(n, 0.0f);
            g.v2.normal = glm::vec4(n, 1.0f);
            g.v0.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.v1.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.v2.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            g.materialId = 0u;
            tris[t] = g;
        }
    }

    outShadeTris.resize(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        outShadeTris[i] = createTriangleShadeGPU(tris[i]);
    }

    outRec.vertexCount = static_cast<uint32_t>(positions.size());
    outRec.indexCount = static_cast<uint32_t>(indices.size());
    outRec.triangleCount = triCount;
    outRec.numOpaqueTriangles = isOpaque ? triCount : 0u;
    outRec.blasPolicy = blasPolicy;
    outRec.isOpaque = isOpaque;
    outPositions = std::move(positions);
    outIndices = std::move(indices);
    return true;
}

void recordPipelineBarrier2(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess)
{
    VkMemoryBarrier2 barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;

    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace

DynamicSceneRegistry::DynamicSceneRegistry(const DynamicSceneServices& services)
    : m_services(services)
{
    if (!m_services.device || !m_services.allocator || !m_services.transfer || !m_services.samplers || !m_services.asManager) {
        throw std::invalid_argument("DynamicSceneRegistry requires valid device, allocator, transfer, samplers, and asManager");
    }

    constexpr VkDeviceSize kDummySize = 64ull;
    m_dummySsbo = std::make_unique<Buffer>(
        m_services.allocator,
        kDummySize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );

    const std::array<uint8_t, 64> zeros{};
    const std::array<uint8_t, 4> whitePixel = { 255u, 255u, 255u, 255u };

    m_services.transfer->beginBatch();
    m_services.transfer->uploadBuffer(*m_dummySsbo, zeros.data(), kDummySize);
    m_dummyWhiteTexture = Texture::createBatched(
        m_services.device,
        m_services.allocator,
        *m_services.transfer,
        *m_services.samplers,
        1u, 1u, VK_FORMAT_R8G8B8A8_UNORM,
        whitePixel.data(), whitePixel.size(),
        false, false
    );
    const uint64_t ticket = m_services.transfer->submitBatch();
    m_services.transfer->wait(ticket);
}

DynamicSceneRegistry::~DynamicSceneRegistry() {
    if (m_services.transfer) {
        m_services.transfer->waitIdle();
    }
    m_dynamicTlas.reset();
    m_proxyTlas.reset();
    m_tlas.reset();
    m_instanceBuffer.reset();
    m_lightTreeBuffer.reset();
    m_lightBuffer.reset();
    m_materialArchetypeBuffer.reset();
    m_shadeMaterialBuffer.reset();
    m_materialBuffer.reset();
    m_staticShadeTriangleBuffer.reset();
    for (auto& buf : m_dynamicLightStaging) buf.reset();
    for (auto& buf : m_dynamicLightTreeStaging) buf.reset();

    auto releaseAllTableSlots = [](auto& table) {
        for (auto& slot : table.slots()) {
            if (slot.occupied) {
                slot.entry = {};
                slot.occupied = false;
            }
        }
    };
    releaseAllTableSlots(m_instances);
    releaseAllTableSlots(m_lights);
    releaseAllTableSlots(m_materials);
    releaseAllTableSlots(m_textures);
    releaseAllTableSlots(m_meshes);
    m_meshInstances.clear();
    m_activeDynamicInstanceCount = 0u;
    m_proxyOnlyInstanceCount = 0u;

    m_dummyWhiteTexture.reset();
    m_dummySsbo.reset();
}

void DynamicSceneRegistry::attachTlasUpdatePipeline(GpuTlasUpdatePipeline* tlasPipe) noexcept {
    m_tlasUpdate = tlasPipe;
    if (m_tlasUpdate && m_instanceBuffer) {
        m_tlasUpdate->setShaderInstanceBuffer(m_instanceBuffer.get());
    }
}

void DynamicSceneRegistry::attachProxyTlasUpdatePipeline(GpuTlasUpdatePipeline* proxyTlasPipe) noexcept {
    m_proxyTlasUpdate = proxyTlasPipe;
}

void DynamicSceneRegistry::attachDynamicTlasUpdatePipeline(GpuTlasUpdatePipeline* dynamicTlasPipe) noexcept {
    m_dynamicTlasUpdate = dynamicTlasPipe;
    if (m_dynamicTlasUpdate && m_instanceBuffer) {
        m_dynamicTlasUpdate->setShaderInstanceBuffer(m_instanceBuffer.get());
    }
}

void DynamicSceneRegistry::uploadBufferChunked(
    Buffer& dst,
    const void* data,
    VkDeviceSize size,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess)
{
    if (!data || size == 0 || !m_services.transfer || size > dst.getSize()) {
        return;
    }
    const VkDeviceSize maxBatchBytes = std::max<VkDeviceSize>(
        m_services.transfer->getRingSize() / 2ull, 16ull * 1024ull * 1024ull);
    const uint8_t* srcBytes = static_cast<const uint8_t*>(data);
    VkDeviceSize offset = 0;
    uint64_t prevTicket = 0;
    uint64_t lastTicket = 0;

    while (offset < size) {
        const VkDeviceSize chunkSize = std::min(size - offset, maxBatchBytes);
        m_services.transfer->beginBatch();
        m_services.transfer->uploadBuffer(dst, srcBytes + offset, chunkSize, offset, dstStage, dstAccess);
        const uint64_t curTicket = m_services.transfer->submitBatch();
        lastTicket = curTicket;
        if (prevTicket != 0) {
            m_services.transfer->wait(prevTicket);
        }
        prevTicket = curTicket;
        offset += chunkSize;
    }
    if (lastTicket != 0) {
        m_services.transfer->wait(lastTicket);
    }
}

void DynamicSceneRegistry::ingestStaticScene(const StaticSceneIngestInput& input) {
    if (!input.sceneData) {
        throw std::invalid_argument("DynamicSceneRegistry::ingestStaticScene requires non-null sceneData");
    }
    const SceneData& sceneData = *input.sceneData;
    const uint32_t numTriangles = input.numTriangles;
    const uint32_t numOpaqueTriangles = input.numOpaqueTriangles;

    // 1. Upload vertex positions (transient for BLAS build) & compact shading triangles (persistent BDA)
    const glm::vec4 dummyVerts[3] = {
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
        glm::vec4(0.0f, 0.0f, 0.0f, 1.0f)
    };
    const bool hasPositions = (input.positions != nullptr && !input.positions->empty());
    const VkDeviceSize posSize = hasPositions
        ? (sizeof(glm::vec4) * input.positions->size())
        : sizeof(dummyVerts);
    auto positionBuffer = std::make_unique<Buffer>(
        m_services.allocator, posSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(
        *positionBuffer,
        hasPositions ? static_cast<const void*>(input.positions->data()) : static_cast<const void*>(dummyVerts),
        posSize,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
    );

    const bool hasShadeTris = (input.shadeTriangles != nullptr && !input.shadeTriangles->empty());
    const VkDeviceSize triSize = std::max<VkDeviceSize>(
        hasShadeTris ? (sizeof(TriangleShadeGPU) * input.shadeTriangles->size()) : 0ull,
        sizeof(TriangleShadeGPU)
    );
    m_staticShadeTriangleBuffer = std::make_unique<Buffer>(
        m_services.allocator, triSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    if (hasShadeTris) {
        uploadBufferChunked(
            *m_staticShadeTriangleBuffer,
            input.shadeTriangles->data(),
            sizeof(TriangleShadeGPU) * input.shadeTriangles->size(),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    } else {
        const TriangleShadeGPU dummyTri{};
        uploadBufferChunked(
            *m_staticShadeTriangleBuffer,
            &dummyTri, sizeof(dummyTri),
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT
        );
    }
    const VkDeviceAddress staticTriAddr = m_staticShadeTriangleBuffer->getDeviceAddress(m_services.device);
    const VkDeviceAddress vertexBaseAddr = positionBuffer->getDeviceAddress(m_services.device);

    // 2. Upload scene material textures in exact sequential 0..T-1 slot order
    if (m_services.transfer && m_services.samplers && !sceneData.textures.empty()) {
        const VkDeviceSize maxBatchBytes = std::max<VkDeviceSize>(
            m_services.transfer->getRingSize() / 2ull, 16ull * 1024ull * 1024ull);
        VkDeviceSize batchBytes = 0;
        bool batchOpen = false;
        uint64_t prevTicket = 0;
        uint64_t lastTicket = 0;

        auto flushAndWaitPrev = [&]() {
            if (!batchOpen) return;
            const uint64_t curTicket = m_services.transfer->submitBatch();
            lastTicket = curTicket;
            if (prevTicket != 0) {
                m_services.transfer->wait(prevTicket);
            }
            prevTicket = curTicket;
            batchOpen = false;
            batchBytes = 0;
        };

        m_bindlessTexInfos.reserve(sceneData.textures.size());
        static constexpr uint8_t kFallbackWhite[4] = { 255, 255, 255, 255 };
        for (const auto& texData : sceneData.textures) {
            VkDeviceSize texBytes = sizeof(kFallbackWhite);
            if (texData.isHdr && !texData.hdrPixels.empty() && texData.width > 0 && texData.height > 0) {
                texBytes = static_cast<VkDeviceSize>(texData.hdrPixels.size()) * sizeof(uint16_t);
            } else if (!texData.pixels.empty() && texData.width > 0 && texData.height > 0) {
                texBytes = static_cast<VkDeviceSize>(texData.pixels.size());
            }

            if (batchOpen && batchBytes > 0 && (batchBytes + texBytes > maxBatchBytes)) {
                flushAndWaitPrev();
            }
            if (!batchOpen) {
                m_services.transfer->beginBatch();
                batchOpen = true;
            }

            std::unique_ptr<Texture> tex;
            if (texData.isHdr && !texData.hdrPixels.empty() && texData.width > 0 && texData.height > 0) {
                const bool genMips = (texData.width >= 64 && texData.height >= 64);
                tex = Texture::createBatched(
                    m_services.device, m_services.allocator, *m_services.transfer, *m_services.samplers,
                    texData.width, texData.height,
                    VK_FORMAT_R16G16B16A16_SFLOAT, texData.hdrPixels.data(),
                    texData.hdrPixels.size() * sizeof(uint16_t), true, genMips
                );
            } else if (!texData.pixels.empty() && texData.width > 0 && texData.height > 0) {
                const VkFormat fmt = texData.isSrgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                const bool genMips = (texData.width >= 64 && texData.height >= 64);
                tex = Texture::createBatched(
                    m_services.device, m_services.allocator, *m_services.transfer, *m_services.samplers,
                    texData.width, texData.height,
                    fmt, texData.pixels.data(),
                    texData.pixels.size(), false, genMips
                );
            } else {
                tex = Texture::createBatched(
                    m_services.device, m_services.allocator, *m_services.transfer, *m_services.samplers,
                    1, 1, VK_FORMAT_R8G8B8A8_UNORM, kFallbackWhite, sizeof(kFallbackWhite), false, false
                );
            }

            DynamicTextureRecord trec{};
            trec.descriptorInfo = tex->getDescriptorInfo();
            trec.texture = std::move(tex);
            trec.residency = ResidencyState::Resident;
            trec.evictable = false;
            trec.pinned = true;
            trec.lastUsedFrame = m_lastTickFrame;
            setTextureVramBytes(trec, computeTextureVramBytes(m_services.allocator, trec));
            const TextureHandle th = m_textures.emplace(std::move(trec));
            const auto* storedTex = m_textures.get(th);
            const uint32_t mipLevels = (storedTex && storedTex->texture && storedTex->texture->getImageObj())
                ? storedTex->texture->getImageObj()->getMipLevels() : 1u;
            const uint8_t maxMip = (mipLevels > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(mipLevels - 1u, 255u)) : 0u;
            if (m_bindlessTexInfos.size() <= th.index) {
                m_bindlessTexInfos.resize(static_cast<size_t>(th.index) + 1u, m_dummyWhiteTexture->getDescriptorInfo());
                m_bindlessTexMaxMips.resize(static_cast<size_t>(th.index) + 1u, 0u);
            }
            m_bindlessTexInfos[th.index] = storedTex->descriptorInfo;
            m_bindlessTexMaxMips[th.index] = maxMip;

            batchBytes += texBytes;
            if (texBytes > maxBatchBytes) {
                flushAndWaitPrev();
            }
        }
        flushAndWaitPrev();
        if (lastTicket != 0) {
            m_services.transfer->wait(lastTicket);
        }
    }
    Logger::info("Scene textures loaded: {} texture(s).", m_bindlessTexInfos.size());

    // 3. Populate Material tables in exact 0..M-1 slot order
    const bool reuseShadeMats = (input.shadeMaterials != nullptr && input.shadeMaterials->size() == sceneData.materials.size());
    const bool reuseArchs = (input.materialArchetypes != nullptr && input.materialArchetypes->size() == sceneData.materials.size());
    m_gpuMaterials.resize(sceneData.materials.size());
    m_gpuShadeMaterials.resize(sceneData.materials.size());
    m_gpuMaterialArchetypes.resize(sceneData.materials.size());
    for (size_t i = 0; i < sceneData.materials.size(); ++i) {
        DynamicMaterialRecord mrec{};
        mrec.cpuMaterial = sceneData.materials[i];
        mrec.shadeMaterial = reuseShadeMats ? (*input.shadeMaterials)[i] : createShadeMaterial(mrec.cpuMaterial);
        mrec.archetype = reuseArchs ? (*input.materialArchetypes)[i] : computeMaterialArchetype(mrec.cpuMaterial);
        attachMaterialTextures(mrec);
        const MaterialHandle mh = m_materials.emplace(std::move(mrec));
        m_gpuMaterials[mh.index] = sceneData.materials[i];
        m_gpuShadeMaterials[mh.index] = m_materials.get(mh)->shadeMaterial;
        m_gpuMaterialArchetypes[mh.index] = m_materials.get(mh)->archetype;
    }

    const VkDeviceSize matSize = std::max<VkDeviceSize>(sizeof(MaterialGPU) * m_gpuMaterials.size(), sizeof(MaterialGPU));
    m_materialBuffer = std::make_unique<Buffer>(
        m_services.allocator, matSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_materialBuffer, m_gpuMaterials.data(),
                        sizeof(MaterialGPU) * m_gpuMaterials.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    const VkDeviceSize archSize = std::max<VkDeviceSize>(sizeof(uint32_t) * m_gpuMaterialArchetypes.size(), sizeof(uint32_t));
    m_materialArchetypeBuffer = std::make_unique<Buffer>(
        m_services.allocator, archSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_materialArchetypeBuffer, m_gpuMaterialArchetypes.data(),
                        sizeof(uint32_t) * m_gpuMaterialArchetypes.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    const VkDeviceSize shadeMatSize = std::max<VkDeviceSize>(sizeof(ShadeMaterialGPU) * m_gpuShadeMaterials.size(), sizeof(ShadeMaterialGPU));
    m_shadeMaterialBuffer = std::make_unique<Buffer>(
        m_services.allocator, shadeMatSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_shadeMaterialBuffer, m_gpuShadeMaterials.data(),
                        sizeof(ShadeMaterialGPU) * m_gpuShadeMaterials.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    // 4. Populate Light & Light Tree tables
    m_spatialLightGridMode = false;
    m_packedLights = sceneData.lights;
    m_packedLightOwners.clear();
    m_packedLightOwners.reserve(m_packedLights.size());
    for (uint32_t i = 0; i < static_cast<uint32_t>(m_packedLights.size()); ++i) {
        DynamicLightRecord lrec{};
        lrec.light = m_packedLights[i];
        lrec.packedGpuIndex = i;
        m_packedLightOwners.push_back(m_lights.emplace(std::move(lrec)));
    }
    m_packedLightTree = sceneData.lightTreeNodes;
    if (!m_packedLights.empty() && m_packedLightTree.empty()) {
        buildLightAliasTable(m_packedLights);
        buildLightTree(m_packedLights, m_packedLightTree);
        computeLightTreePaths(m_packedLightTree, m_packedLights);
    }

    const VkDeviceSize lightSize = std::max<VkDeviceSize>(sizeof(LightGPU) * m_packedLights.size(), sizeof(LightGPU));
    m_lightBuffer = std::make_unique<Buffer>(
        m_services.allocator, lightSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_lightBuffer, m_packedLights.data(),
                        sizeof(LightGPU) * m_packedLights.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    const VkDeviceSize lightTreeSize = std::max<VkDeviceSize>(
        sizeof(LightTreeNodeGPU) * m_packedLightTree.size(),
        sizeof(LightTreeNodeGPU) * std::max<size_t>(1u, 2u * m_packedLights.size())
    );
    m_lightTreeBuffer = std::make_unique<Buffer>(
        m_services.allocator, lightTreeSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_lightTreeBuffer, m_packedLightTree.data(),
                        sizeof(LightTreeNodeGPU) * m_packedLightTree.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    // 5. Build BLASes (Multi-BLAS or Monolithic 1-3 buckets) & TLAS
    m_services.asManager->setBlasBuildPreference(input.blasPref);
    m_services.asManager->setTlasBuildPreference(input.tlasPref);
    m_services.asManager->resetStats();

    constexpr VkDeviceSize kTriVertexBytes = 3 * sizeof(glm::vec4);
    auto subrangeHasAlphaCutout = [&sceneData](uint32_t firstTri, uint32_t count, uint32_t matOffset) -> bool {
        const uint32_t endTri = std::min<uint32_t>(firstTri + count, static_cast<uint32_t>(sceneData.triangles.size()));
        for (uint32_t t = firstTri; t < endTri; ++t) {
            const uint32_t matId = sceneData.triangles[t].materialId + matOffset;
            if (matId < sceneData.materials.size() &&
                sceneData.materials[matId].alphaMode != ALPHA_MODE_OPAQUE) {
                return true;
            }
        }
        return false;
    };

    struct MonoBucket {
        uint32_t firstTri = 0;
        uint32_t triCount = 0;
        uint32_t numOpaqueField = 0;
        bool isGeomOpaque = true;
        uint8_t mask = 0x01;
        bool hasStochasticAlphaMeta = false;
        ClusterLodCutMetadata lodMeta{};
    };
    m_hasAlphaFarStochasticClusters = false;
    const bool isMultiBlas = (!sceneData.blasRanges.empty() && !sceneData.instanceData.empty());
    std::vector<MonoBucket> monoBuckets;
    if (!isMultiBlas) {
        const uint32_t numNonOpaque = (numTriangles > numOpaqueTriangles) ? (numTriangles - numOpaqueTriangles) : 0u;
        uint32_t numSolidNonOpaque = 0u;
        if (numNonOpaque > 0u) {
            if (sceneData.numSolidNonOpaqueTriangles > 0u) {
                numSolidNonOpaque = std::min(sceneData.numSolidNonOpaqueTriangles, numNonOpaque);
            } else if (!sceneData.triangles.empty()) {
                const uint32_t endTri = std::min<uint32_t>(numTriangles, static_cast<uint32_t>(sceneData.triangles.size()));
                for (uint32_t t = numOpaqueTriangles; t < endTri; ++t) {
                    const uint32_t matId = sceneData.triangles[t].materialId;
                    if (matId < sceneData.materials.size() &&
                        sceneData.materials[matId].alphaMode != ALPHA_MODE_OPAQUE) {
                        break;
                    }
                    ++numSolidNonOpaque;
                }
            }
        }
        const uint32_t numAlphaNonOpaque = numNonOpaque - numSolidNonOpaque;
        if (numTriangles > 0u && numOpaqueTriangles > 0u) {
            monoBuckets.push_back({ 0u, numOpaqueTriangles, numOpaqueTriangles, true, 0x01, false, {} });
        }
        if (numSolidNonOpaque > 0u) {
            monoBuckets.push_back({ numOpaqueTriangles, numSolidNonOpaque, 0u, true, 0x02, false, {} });
        }
        if (numAlphaNonOpaque > 0u) {
            if (!sceneData.alphaClusterRanges.empty()) {
                monoBuckets.reserve(monoBuckets.size() + sceneData.alphaClusterRanges.size());
                for (const auto& cr : sceneData.alphaClusterRanges) {
                    if (cr.triangleCount == 0u || cr.firstTriangle >= numTriangles) continue;
                    const uint32_t clampedCnt = std::min(cr.triangleCount, numTriangles - cr.firstTriangle);
                    MonoBucket mb{};
                    mb.firstTri = cr.firstTriangle;
                    mb.triCount = clampedCnt;
                    mb.numOpaqueField = 0u;
                    mb.isGeomOpaque = false;
                    mb.mask = 0x02;
                    // Support optional far-field stochastic 6-bit FORCE_OPAQUE promotion for both ALPHA_MODE_MASK
                    // and mis-authored legacy glTF ALPHA_MODE_BLEND foliage cutout clusters.
                    mb.hasStochasticAlphaMeta = true;
                    mb.lodMeta.selfBounds = glm::vec4(cr.boundsCenter, cr.boundsRadius);
                    mb.lodMeta.selfError = cr.meanTriRadius;
                    mb.lodMeta.parentError = cr.meanCoverage;
                    mb.lodMeta.enabled = 4u;
                    mb.lodMeta.level = static_cast<uint32_t>(monoBuckets.size());
                    m_hasAlphaFarStochasticClusters = true;
                    monoBuckets.push_back(mb);
                }
            } else {
                monoBuckets.push_back({ numOpaqueTriangles + numSolidNonOpaque, numAlphaNonOpaque, 0u, false, 0x02, false, {} });
            }
        }
        if (monoBuckets.empty()) {
            monoBuckets.push_back({ 0u, 0u, 0u, true, 0x02, false, {} });
        }
    }

    std::vector<MeshHandle> meshHandles;
    std::vector<bool> blasHasAlphaCutout;
    if (isMultiBlas) {
        blasHasAlphaCutout.assign(sceneData.blasRanges.size(), false);
        for (size_t b = 0; b < sceneData.blasRanges.size(); ++b) {
            const auto& range = sceneData.blasRanges[b];
            const uint32_t numNonOpaque = (range.triangleCount > range.numOpaqueTriangles) ? (range.triangleCount - range.numOpaqueTriangles) : 0u;
            if (numNonOpaque > 0u && subrangeHasAlphaCutout(range.firstTriangle + range.numOpaqueTriangles, numNonOpaque, 0u)) {
                blasHasAlphaCutout[b] = true;
            }
        }
        for (size_t i = 0; i < sceneData.instances.size(); ++i) {
            const uint32_t bIdx = sceneData.instances[i].blasIndex;
            const uint32_t matOffset = (i < sceneData.instanceData.size()) ? sceneData.instanceData[i].materialOffset : 0u;
            if (matOffset != 0u && bIdx < sceneData.blasRanges.size() && !blasHasAlphaCutout[bIdx]) {
                const auto& range = sceneData.blasRanges[bIdx];
                const uint32_t numNonOpaque = (range.triangleCount > range.numOpaqueTriangles) ? (range.triangleCount - range.numOpaqueTriangles) : 0u;
                if (numNonOpaque > 0u && subrangeHasAlphaCutout(range.firstTriangle + range.numOpaqueTriangles, numNonOpaque, matOffset)) {
                    blasHasAlphaCutout[bIdx] = true;
                }
            }
        }

        std::vector<std::vector<ASGeometryInput>> allBlasGeoms;
        allBlasGeoms.reserve(sceneData.blasRanges.size());
        for (size_t b = 0; b < sceneData.blasRanges.size(); ++b) {
            const auto& range = sceneData.blasRanges[b];
            std::vector<ASGeometryInput> geoms;
            if (range.numOpaqueTriangles > 0u) {
                ASGeometryInput geomOpaque{};
                geomOpaque.vertexBufferAddress = vertexBaseAddr + static_cast<VkDeviceSize>(range.firstTriangle) * kTriVertexBytes;
                geomOpaque.indexBufferAddress = 0;
                geomOpaque.vertexCount = 3u * range.numOpaqueTriangles - 1u;
                geomOpaque.triangleCount = range.numOpaqueTriangles;
                geomOpaque.vertexStride = sizeof(glm::vec4);
                geomOpaque.indexType = VK_INDEX_TYPE_NONE_KHR;
                geomOpaque.isOpaque = true;
                geoms.push_back(geomOpaque);
            }
            const uint32_t numNonOpaque = (range.triangleCount > range.numOpaqueTriangles) ? (range.triangleCount - range.numOpaqueTriangles) : 0u;
            if (numNonOpaque > 0u) {
                ASGeometryInput geomNonOpaque{};
                geomNonOpaque.vertexBufferAddress = vertexBaseAddr + static_cast<VkDeviceSize>(range.firstTriangle + range.numOpaqueTriangles) * kTriVertexBytes;
                geomNonOpaque.indexBufferAddress = 0;
                geomNonOpaque.vertexCount = 3u * numNonOpaque - 1u;
                geomNonOpaque.triangleCount = numNonOpaque;
                geomNonOpaque.vertexStride = sizeof(glm::vec4);
                geomNonOpaque.indexType = VK_INDEX_TYPE_NONE_KHR;
                geomNonOpaque.isOpaque = !blasHasAlphaCutout[b];
                geoms.push_back(geomNonOpaque);
            }
            if (geoms.empty()) {
                ASGeometryInput dummyGeom{};
                dummyGeom.vertexBufferAddress = vertexBaseAddr;
                dummyGeom.indexBufferAddress = 0;
                dummyGeom.vertexCount = 2;
                dummyGeom.triangleCount = 1;
                dummyGeom.vertexStride = sizeof(glm::vec4);
                dummyGeom.indexType = VK_INDEX_TYPE_NONE_KHR;
                dummyGeom.isOpaque = true;
                geoms.push_back(dummyGeom);
            }
            allBlasGeoms.push_back(std::move(geoms));
        }

        auto builtBlases = m_services.asManager->buildBLASBatch(allBlasGeoms);
        meshHandles.reserve(builtBlases.size());
        for (size_t b = 0; b < builtBlases.size(); ++b) {
            const auto& range = sceneData.blasRanges[b];
            DynamicMeshRecord rec{};
            rec.firstTriangle = range.firstTriangle;
            rec.triangleCount = range.triangleCount;
            rec.numOpaqueTriangles = range.numOpaqueTriangles;
            rec.isOpaque = (range.triangleCount == range.numOpaqueTriangles);
            rec.blas = std::shared_ptr<AccelerationStructure>(std::move(builtBlases[b]));
            rec.cachedBlasAddress = rec.blas ? rec.blas->getDeviceAddress() : 0ull;
            rec.cachedShadeTriAddress = staticTriAddr;
            rec.residency = ResidencyState::Resident;
            rec.evictable = false;
            rec.pinned = true;
            setMeshVramBytes(rec, computeMeshVramBytes(m_services.allocator, rec));
            meshHandles.push_back(m_meshes.emplace(std::move(rec)));
        }
    } else {
        std::vector<std::vector<ASGeometryInput>> allMonoGeoms;
        allMonoGeoms.reserve(monoBuckets.size());
        for (const auto& b : monoBuckets) {
            std::vector<ASGeometryInput> geoms;
            ASGeometryInput geom{};
            if (b.triCount > 0u) {
                geom.vertexBufferAddress = vertexBaseAddr + static_cast<VkDeviceSize>(b.firstTri) * kTriVertexBytes;
                geom.indexBufferAddress = 0;
                geom.vertexCount = 3u * b.triCount - 1u;
                geom.triangleCount = b.triCount;
                geom.vertexStride = sizeof(glm::vec4);
                geom.indexType = VK_INDEX_TYPE_NONE_KHR;
                geom.isOpaque = b.isGeomOpaque;
            } else {
                geom.vertexBufferAddress = vertexBaseAddr;
                geom.indexBufferAddress = 0;
                geom.vertexCount = 2;
                geom.triangleCount = 1;
                geom.vertexStride = sizeof(glm::vec4);
                geom.indexType = VK_INDEX_TYPE_NONE_KHR;
                geom.isOpaque = true;
            }
            geoms.push_back(geom);
            allMonoGeoms.push_back(std::move(geoms));
        }
        std::vector<std::unique_ptr<AccelerationStructure>> builtBlases;
        if (allMonoGeoms.size() == 1u) {
            builtBlases.push_back(m_services.asManager->buildBLAS(allMonoGeoms[0]));
        } else {
            builtBlases = m_services.asManager->buildBLASBatch(allMonoGeoms);
        }
        meshHandles.reserve(builtBlases.size());
        for (size_t idx = 0; idx < builtBlases.size(); ++idx) {
            const auto& b = monoBuckets[idx];
            DynamicMeshRecord rec{};
            rec.firstTriangle = b.firstTri;
            rec.triangleCount = b.triCount;
            rec.numOpaqueTriangles = b.numOpaqueField;
            rec.isOpaque = b.isGeomOpaque;
            rec.blas = std::shared_ptr<AccelerationStructure>(std::move(builtBlases[idx]));
            rec.cachedBlasAddress = rec.blas ? rec.blas->getDeviceAddress() : 0ull;
            rec.cachedShadeTriAddress = staticTriAddr;
            rec.residency = ResidencyState::Resident;
            rec.evictable = false;
            rec.pinned = true;
            setMeshVramBytes(rec, computeMeshVramBytes(m_services.allocator, rec));
            meshHandles.push_back(m_meshes.emplace(std::move(rec)));
        }
    }

    // Transient vertex position buffer is no longer needed once static compacted BLASes are built
    positionBuffer.reset();

    // 6. Populate Instances & Build TLAS
    std::vector<ASInstanceInput> asInstances;
    if (isMultiBlas) {
        m_gpuInstances = sceneData.instanceData;
        for (size_t i = 0; i < m_gpuInstances.size(); ++i) {
            if (i < sceneData.instances.size()) {
                m_gpuInstances[i].transform = sceneData.instances[i].transform;
                m_gpuInstances[i].invTransform = sceneData.instances[i].transform;
            }
            if (m_gpuInstances[i].triangleBufferAddress == 0) {
                m_gpuInstances[i].triangleBufferAddress = staticTriAddr;
            }
        }
        asInstances.reserve(sceneData.instances.size());
        for (size_t i = 0; i < sceneData.instances.size(); ++i) {
            const auto& inst = sceneData.instances[i];
            const uint32_t bIdx = std::min(inst.blasIndex, static_cast<uint32_t>(meshHandles.size() - 1u));
            const DynamicMeshRecord* mRec = m_meshes.get(meshHandles[bIdx]);
            ASInstanceInput asInst{};
            asInst.blasAddress = mRec ? mRec->cachedBlasAddress : 0ull;
            asInst.transform = inst.transform;
            asInst.customIndex = inst.customIndex;
            const auto& range = sceneData.blasRanges[bIdx];
            if (range.triangleCount == range.numOpaqueTriangles) {
                asInst.mask = 0x01;
            } else if (range.numOpaqueTriangles == 0u || (bIdx < blasHasAlphaCutout.size() && blasHasAlphaCutout[bIdx])) {
                // Keep bit 0 (RAY_MASK_OPAQUE) strictly clear on any BLAS containing alpha cutouts
                // so hardware gl_RayFlagsOpaqueEXT opaque-first shadow queries never force cutouts solid.
                asInst.mask = 0x02;
            } else {
                asInst.mask = 0x03;
            }
            asInst.hitGroupId = 0;
            asInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            asInstances.push_back(asInst);

            DynamicInstanceRecord irec{};
            irec.mesh = meshHandles[bIdx];
            irec.tlasSlot = static_cast<uint32_t>(i);
            irec.worldTransform = glm::dmat4(inst.transform);
            irec.transform = inst.transform;
            irec.prevTransform = inst.transform;
            irec.desiredVisibilityMask = asInst.mask;
            irec.visibilityMask = asInst.mask;
            irec.flags = (i < m_gpuInstances.size()) ? m_gpuInstances[i].flags : 0u;
            irec.materialOffsetOverride = (i < m_gpuInstances.size()) ? m_gpuInstances[i].materialOffset : 0u;
            const InstanceHandle ih = m_instances.emplace(std::move(irec));
            m_instances.get(ih)->selfHandle = ih;
            attachInstanceToMesh(meshHandles[bIdx], ih);
            if (DynamicMeshRecord* mutM = m_meshes.get(meshHandles[bIdx])) {
                mutM->instanceRefCount++;
            }
        }
    } else {
        m_gpuInstances.clear();
        m_gpuInstances.reserve(monoBuckets.size());
        asInstances.reserve(monoBuckets.size());
        for (size_t idx = 0; idx < monoBuckets.size(); ++idx) {
            const auto& b = monoBuckets[idx];
            InstanceGPU gpuInst{};
            gpuInst.firstTriangle = b.firstTri;
            gpuInst.numOpaqueTriangles = b.numOpaqueField;
            gpuInst.materialOffset = 0u;
            gpuInst.flags = 0u;
            gpuInst.transform = glm::mat4(1.0f);
            gpuInst.invTransform = glm::mat4(1.0f);
            gpuInst.triangleBufferAddress = staticTriAddr;
            m_gpuInstances.push_back(gpuInst);

            const DynamicMeshRecord* mRec = m_meshes.get(meshHandles[idx]);
            ASInstanceInput asInst{};
            asInst.blasAddress = mRec ? mRec->cachedBlasAddress : 0ull;
            asInst.transform = glm::mat4(1.0f);
            asInst.customIndex = static_cast<uint32_t>(idx);
            asInst.mask = b.mask;
            asInst.hitGroupId = 0;
            asInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            asInstances.push_back(asInst);

            DynamicInstanceRecord irec{};
            irec.mesh = meshHandles[idx];
            irec.tlasSlot = static_cast<uint32_t>(idx);
            irec.desiredVisibilityMask = asInst.mask;
            irec.visibilityMask = asInst.mask;
            const InstanceHandle ih = m_instances.emplace(std::move(irec));
            m_instances.get(ih)->selfHandle = ih;
            attachInstanceToMesh(meshHandles[idx], ih);
            if (DynamicMeshRecord* mutM = m_meshes.get(meshHandles[idx])) {
                mutM->instanceRefCount++;
            }
        }
    }

    const VkDeviceSize instanceBufferSize = std::max<VkDeviceSize>(sizeof(InstanceGPU) * m_gpuInstances.size(), sizeof(InstanceGPU));
    m_instanceBuffer = std::make_unique<Buffer>(
        m_services.allocator, instanceBufferSize,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0
    );
    uploadBufferChunked(*m_instanceBuffer, m_gpuInstances.data(),
                        sizeof(InstanceGPU) * m_gpuInstances.size(),
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);

    m_tlas = m_services.asManager->buildTLAS(asInstances, input.allowTlasUpdate);
    if (!m_tlas) {
        throw std::runtime_error("Hardware Ray Tracing static scene TLAS build failed.");
    }

    if (m_tlasUpdate) {
        m_tlasUpdate->setAllowTlasUpdate(input.allowTlasUpdate);
        m_tlasUpdate->initBuffers(asInstances, m_services.asManager);
        m_tlasUpdate->initShaderInstances(m_instanceBuffer.get(), m_gpuInstances);
        if (!isMultiBlas && m_hasAlphaFarStochasticClusters) {
            for (size_t idx = 0; idx < monoBuckets.size(); ++idx) {
                if (monoBuckets[idx].hasStochasticAlphaMeta) {
                    m_tlasUpdate->setInstanceClusterLodMeta(static_cast<uint32_t>(idx), monoBuckets[idx].lodMeta);
                }
            }
            // Keep dirty flags clear at baseline unless stochastic LOD cut is actively evaluated
            m_tlasUpdate->clearDirty();
        }
    }

    m_totalTriangleCount = numTriangles;
    m_totalOpaqueTriangleCount = numOpaqueTriangles;
    m_materialsDirty = false;
    m_lightsDirty = false;
    m_instancesDirty = false;
    m_dynamicLightsDirty = false;
    updateStreamingStats();

    Logger::info("Hardware Ray Tracing Acceleration Structures initialized via DynamicSceneRegistry ({} BLASes, {} TLAS Instances).",
                 meshHandles.size(), asInstances.size());
}

void DynamicSceneRegistry::updateDynamicLights(SceneData& sceneData, bool immediateHostCopy) {
    if (sceneData.lights.empty() || !m_lightBuffer) {
        return;
    }
    buildLightAliasTable(sceneData.lights);
    buildLightTree(sceneData.lights, sceneData.lightTreeNodes);
    computeLightTreePaths(sceneData.lightTreeNodes, sceneData.lights);
    m_packedLights = sceneData.lights;
    m_packedLightTree = sceneData.lightTreeNodes;

    if (immediateHostCopy) {
        const VkDeviceSize lightBytes = sizeof(LightGPU) * sceneData.lights.size();
        if (lightBytes <= m_lightBuffer->getSize()) {
            uploadBufferChunked(*m_lightBuffer, sceneData.lights.data(), lightBytes,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        }
        if (m_lightTreeBuffer && !sceneData.lightTreeNodes.empty()) {
            const VkDeviceSize treeBytes = sizeof(LightTreeNodeGPU) * sceneData.lightTreeNodes.size();
            if (treeBytes <= m_lightTreeBuffer->getSize()) {
                uploadBufferChunked(*m_lightTreeBuffer, sceneData.lightTreeNodes.data(), treeBytes,
                                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
        }
        m_dynamicLightsDirty = false;
    } else {
        m_cpuDynamicLights = sceneData.lights;
        m_cpuDynamicLightTree = sceneData.lightTreeNodes;
        m_dynamicLightsDirty = true;
    }
}

void DynamicSceneRegistry::recordDynamicLightUpload(VkCommandBuffer cmd, uint32_t frameSlot) {
    if (!m_dynamicLightsDirty || !m_lightBuffer || m_cpuDynamicLights.empty()) {
        return;
    }
    const uint32_t slot = frameSlot % 2u;

    const VkDeviceSize lightBytes = std::min<VkDeviceSize>(
        sizeof(LightGPU) * m_cpuDynamicLights.size(), m_lightBuffer->getSize());
    if (lightBytes > 0) {
        if (!m_dynamicLightStaging[slot] || m_dynamicLightStaging[slot]->getSize() < lightBytes) {
            m_dynamicLightStaging[slot] = std::make_unique<Buffer>(
                m_services.allocator, std::max(lightBytes, m_lightBuffer->getSize()),
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
            );
        }
        m_dynamicLightStaging[slot]->copyFrom(m_cpuDynamicLights.data(), lightBytes);
        VkBufferCopy copyRegion{ 0, 0, lightBytes };
        vkCmdCopyBuffer(cmd, m_dynamicLightStaging[slot]->getBuffer(), m_lightBuffer->getBuffer(), 1, &copyRegion);
    }

    if (m_lightTreeBuffer && !m_cpuDynamicLightTree.empty()) {
        const VkDeviceSize treeBytes = std::min<VkDeviceSize>(
            sizeof(LightTreeNodeGPU) * m_cpuDynamicLightTree.size(), m_lightTreeBuffer->getSize());
        if (treeBytes > 0) {
            if (!m_dynamicLightTreeStaging[slot] || m_dynamicLightTreeStaging[slot]->getSize() < treeBytes) {
                m_dynamicLightTreeStaging[slot] = std::make_unique<Buffer>(
                    m_services.allocator, std::max(treeBytes, m_lightTreeBuffer->getSize()),
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                    VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
                );
            }
            m_dynamicLightTreeStaging[slot]->copyFrom(m_cpuDynamicLightTree.data(), treeBytes);
            VkBufferCopy copyRegion{ 0, 0, treeBytes };
            vkCmdCopyBuffer(cmd, m_dynamicLightTreeStaging[slot]->getBuffer(), m_lightTreeBuffer->getBuffer(), 1, &copyRegion);
        }
    }

    recordPipelineBarrier2(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_SHADER_STORAGE_READ_BIT
    );

    m_dynamicLightsDirty = false;
}

MeshHandle DynamicSceneRegistry::createMesh(const MeshDesc& desc) {
    DynamicMeshRecord rec{};
    std::vector<glm::vec4> positions;
    std::vector<uint32_t> indices;
    std::vector<TriangleShadeGPU> shadeTris;
    if (!prepareNormalizedMeshData(
            desc.positions, desc.indices, desc.triangles,
            desc.blasPolicy, desc.isOpaque,
            rec, positions, indices, shadeTris)) {
        return MeshHandle{};
    }

    rec.residency = ResidencyState::Resident;
    rec.evictable = false;
    rec.lastUsedFrame = m_lastTickFrame;

    const VkDeviceSize vBytes = positions.size() * sizeof(glm::vec4);
    const VkDeviceSize iBytes = indices.size() * sizeof(uint32_t);
    const VkDeviceSize tBytes = shadeTris.size() * sizeof(TriangleShadeGPU);

    const std::vector<uint32_t> emptyQueues{};
    const std::vector<uint32_t>& sharedQueues =
        (m_services.bufferSharingQueueFamilies.size() > 1) ? m_services.bufferSharingQueueFamilies : emptyQueues;

    const VkBufferUsageFlags dynamicStorageBit =
        (desc.blasPolicy == BLASBuildPolicy::DynamicUpdatable) ? VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) : VkBufferUsageFlags(0u);
    rec.vertexBuffer = std::make_unique<Buffer>(
        m_services.allocator, vBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        dynamicStorageBit,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
    );
    rec.indexBuffer = std::make_unique<Buffer>(
        m_services.allocator, iBytes,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        dynamicStorageBit,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
    );
    rec.shadeTriangleBuffer = std::make_unique<Buffer>(
        m_services.allocator, tBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
    );

    m_services.transfer->beginBatch();
    m_services.transfer->uploadBuffer(*rec.vertexBuffer, positions.data(), vBytes);
    m_services.transfer->uploadBuffer(*rec.indexBuffer, indices.data(), iBytes);
    m_services.transfer->uploadBuffer(*rec.shadeTriangleBuffer, shadeTris.data(), tBytes);
    const uint64_t ticket = m_services.transfer->submitBatch();
    m_services.transfer->wait(ticket);

    ASGeometryInput geom{};
    geom.vertexBufferAddress = rec.vertexBuffer->getDeviceAddress(m_services.device);
    geom.indexBufferAddress = rec.indexBuffer->getDeviceAddress(m_services.device);
    geom.vertexCount = rec.vertexCount;
    geom.triangleCount = rec.triangleCount;
    geom.vertexStride = sizeof(glm::vec4);
    geom.indexType = VK_INDEX_TYPE_UINT32;
    geom.isOpaque = rec.isOpaque;

    if (desc.blasPolicy == BLASBuildPolicy::DynamicUpdatable) {
        rec.blas = m_services.asManager->buildDynamicBLAS({ geom });
        const auto buildSizes = m_services.asManager->getBLASBuildSizes({ geom }, BLASBuildPolicy::DynamicUpdatable);
        const VkDeviceSize scratchSize = alignUpBytes(
            std::max<VkDeviceSize>(256ull, std::max(buildSizes.buildScratchSize, buildSizes.updateScratchSize)), 256ull);
        rec.updateScratchBuffer = std::make_unique<Buffer>(
            m_services.allocator, scratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0, 256
        );
    } else if (desc.deferBlasBuild) {
        auto blases = m_services.asManager->beginAsyncBlasBuild({ { geom } });
        if (!blases.empty()) {
            rec.blas = std::move(blases[0]);
        }
    } else {
        rec.blas = m_services.asManager->buildBLAS({ geom });
        if (desc.blasPolicy == BLASBuildPolicy::StaticCompacted) {
            rec.vertexBuffer.reset();
            rec.indexBuffer.reset();
        }
    }

    rec.cachedBlasAddress = rec.blas ? rec.blas->getDeviceAddress() : 0;
    rec.cachedShadeTriAddress = rec.shadeTriangleBuffer->getDeviceAddress(m_services.device);
    setMeshVramBytes(rec, computeMeshVramBytes(m_services.allocator, rec));

    m_totalTriangleCount += rec.triangleCount;
    m_totalOpaqueTriangleCount += rec.numOpaqueTriangles;

    MeshHandle h = m_meshes.emplace(std::move(rec));
    updateStreamingStats();
    return h;
}

MeshHandle DynamicSceneRegistry::requestMeshAsync(MeshDesc&& desc, uint32_t priority, bool evictable) {
    DynamicMeshRecord rec{};
    if (!prepareNormalizedMeshData(
            std::move(desc.positions), std::move(desc.indices), std::move(desc.triangles),
            desc.blasPolicy, desc.isOpaque,
            rec, rec.pendingPositions, rec.pendingIndices, rec.pendingShadeTris)) {
        return MeshHandle{};
    }

    rec.residency = ResidencyState::Queued;
    rec.priority = priority;
    rec.evictable = evictable;
    rec.lastUsedFrame = m_lastTickFrame;

    m_totalTriangleCount += rec.triangleCount;
    m_totalOpaqueTriangleCount += rec.numOpaqueTriangles;

    MeshHandle handle = m_meshes.emplace(std::move(rec));
    m_queuedMeshes.push_back(handle);
    updateStreamingStats();
    return handle;
}

ResidencyState DynamicSceneRegistry::getMeshResidency(MeshHandle mesh) const noexcept {
    const auto* rec = m_meshes.get(mesh);
    return rec ? rec->residency : ResidencyState::Unloaded;
}

void DynamicSceneRegistry::touchMesh(MeshHandle mesh, uint64_t frame) noexcept {
    if (auto* rec = m_meshes.get(mesh)) {
        rec->lastUsedFrame = std::max(rec->lastUsedFrame, frame);
    }
}

void DynamicSceneRegistry::pinMesh(MeshHandle mesh, bool pinned) noexcept {
    if (auto* rec = m_meshes.get(mesh)) {
        rec->pinned = pinned;
    }
}

bool DynamicSceneRegistry::refitDynamicMesh(
    VkCommandBuffer cmd,
    MeshHandle mesh,
    const std::vector<glm::vec4>& newPositions,
    uint64_t retireTimeline,
    const std::vector<TriangleGPU>* optionalNewTris)
{
    DynamicMeshRecord* rec = m_meshes.get(mesh);
    if (!rec || rec->blasPolicy != BLASBuildPolicy::DynamicUpdatable || !rec->blas || !rec->vertexBuffer) {
        return false;
    }
    if (newPositions.size() != rec->vertexCount || cmd == VK_NULL_HANDLE) {
        return false;
    }
    if (optionalNewTris && optionalNewTris->size() != rec->triangleCount) {
        return false;
    }

    const VkDeviceSize vBytes = newPositions.size() * sizeof(glm::vec4);
    auto posStaging = std::make_unique<Buffer>(
        m_services.allocator, vBytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    std::memcpy(posStaging->map(), newPositions.data(), vBytes);
    posStaging->flush(0, vBytes);

    VkBufferCopy posCopy{ 0, 0, vBytes };
    vkCmdCopyBuffer(cmd, posStaging->getBuffer(), rec->vertexBuffer->getBuffer(), 1, &posCopy);
    deferBufferRetirement(std::move(posStaging), retireTimeline);

    if (optionalNewTris && rec->shadeTriangleBuffer) {
        std::vector<TriangleShadeGPU> shadeTris(optionalNewTris->size());
        for (size_t i = 0; i < optionalNewTris->size(); ++i) {
            shadeTris[i] = createTriangleShadeGPU((*optionalNewTris)[i]);
        }
        const VkDeviceSize tBytes = shadeTris.size() * sizeof(TriangleShadeGPU);
        auto triStaging = std::make_unique<Buffer>(
            m_services.allocator, tBytes,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
        );
        std::memcpy(triStaging->map(), shadeTris.data(), tBytes);
        triStaging->flush(0, tBytes);

        VkBufferCopy triCopy{ 0, 0, tBytes };
        vkCmdCopyBuffer(cmd, triStaging->getBuffer(), rec->shadeTriangleBuffer->getBuffer(), 1, &triCopy);
        deferBufferRetirement(std::move(triStaging), retireTimeline);
    }

    recordPipelineBarrier2(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT,
        VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT
    );

    ASGeometryInput geom{};
    geom.vertexBufferAddress = rec->vertexBuffer->getDeviceAddress(m_services.device);
    geom.indexBufferAddress = rec->indexBuffer->getDeviceAddress(m_services.device);
    geom.vertexCount = rec->vertexCount;
    geom.triangleCount = rec->triangleCount;
    geom.vertexStride = sizeof(glm::vec4);
    geom.indexType = VK_INDEX_TYPE_UINT32;
    geom.isOpaque = rec->isOpaque;

    m_services.asManager->recordUpdateBLAS(cmd, { geom }, rec->blas.get(), rec->updateScratchBuffer.get(), true);

    recordPipelineBarrier2(
        cmd,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR
    );

    return true;
}

bool DynamicSceneRegistry::destroyMesh(MeshHandle mesh, uint64_t retireTimeline) {
    DynamicMeshRecord old{};
    if (!m_meshes.release(mesh, &old)) {
        return false;
    }
    if (mesh.index < m_meshInstances.size()) {
        m_meshInstances[mesh.index].clear();
    }

    setMeshVramBytes(old, 0ull);
    m_totalTriangleCount = (m_totalTriangleCount >= old.triangleCount) ? (m_totalTriangleCount - old.triangleCount) : 0u;
    m_totalOpaqueTriangleCount = (m_totalOpaqueTriangleCount >= old.numOpaqueTriangles)
        ? (m_totalOpaqueTriangleCount - old.numOpaqueTriangles)
        : 0u;

    deferBufferRetirement(std::move(old.vertexBuffer), retireTimeline);
    deferBufferRetirement(std::move(old.indexBuffer), retireTimeline);
    deferBufferRetirement(std::move(old.shadeTriangleBuffer), retireTimeline);
    deferBufferRetirement(std::move(old.updateScratchBuffer), retireTimeline);

    if (old.blas) {
        if (m_services.deletionQueue) {
            auto heldBlas = std::move(old.blas);
            m_services.deletionQueue->defer(retireTimeline, [held = std::move(heldBlas)]() mutable {
                held.reset();
            });
        } else {
            old.blas.reset();
        }
    }
    updateStreamingStats();
    return true;
}

TextureHandle DynamicSceneRegistry::createTexture(
    uint32_t width, uint32_t height, VkFormat format,
    const void* pixels, size_t dataSize,
    bool isHdr, bool generateMips)
{
    if (m_textures.aliveCount() >= MAX_SCENE_TEXTURES_LIMIT) {
        return TextureHandle{};
    }

    m_services.transfer->beginBatch();
    auto tex = Texture::createBatched(
        m_services.device,
        m_services.allocator,
        *m_services.transfer,
        *m_services.samplers,
        width, height, format, pixels, dataSize, isHdr, generateMips
    );
    const uint64_t ticket = m_services.transfer->submitBatch();
    m_services.transfer->wait(ticket);

    DynamicTextureRecord rec{};
    rec.descriptorInfo = tex->getDescriptorInfo();
    rec.texture = std::move(tex);
    rec.residency = ResidencyState::Resident;
    rec.evictable = false;
    rec.lastUsedFrame = m_lastTickFrame;
    setTextureVramBytes(rec, computeTextureVramBytes(m_services.allocator, rec));

    const uint32_t mipLevels = (rec.texture && rec.texture->getImageObj()) ? rec.texture->getImageObj()->getMipLevels() : 1u;
    const uint8_t maxMip = (mipLevels > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(mipLevels - 1u, 255u)) : 0u;
    const VkDescriptorImageInfo descInfo = rec.descriptorInfo;
    TextureHandle handle = m_textures.emplace(std::move(rec));
    if (handle.index >= MAX_SCENE_TEXTURES_LIMIT) {
        if (auto* stored = m_textures.get(handle)) {
            setTextureVramBytes(*stored, 0ull);
        }
        m_textures.release(handle);
        return TextureHandle{};
    }
    if (handle.index >= m_bindlessTexInfos.size()) {
        m_bindlessTexInfos.resize(handle.index + 1u, m_dummyWhiteTexture->getDescriptorInfo());
        m_bindlessTexMaxMips.resize(handle.index + 1u, 0u);
    }
    m_bindlessTexInfos[handle.index] = descInfo;
    m_bindlessTexMaxMips[handle.index] = maxMip;
    pushTextureSlotToPipelines(handle.index, descInfo, maxMip);
    updateStreamingStats();
    return handle;
}

TextureHandle DynamicSceneRegistry::createCompressedTexture(
    uint32_t width, uint32_t height, VkFormat format,
    const std::vector<MipUploadSlice>& mips)
{
    if (m_textures.aliveCount() >= MAX_SCENE_TEXTURES_LIMIT) {
        return TextureHandle{};
    }

    m_services.transfer->beginBatch();
    auto tex = Texture::createCompressedBatched(
        m_services.device,
        m_services.allocator,
        *m_services.transfer,
        *m_services.samplers,
        width, height, format, mips
    );
    const uint64_t ticket = m_services.transfer->submitBatch();
    m_services.transfer->wait(ticket);

    DynamicTextureRecord rec{};
    rec.descriptorInfo = tex->getDescriptorInfo();
    rec.texture = std::move(tex);
    rec.residency = ResidencyState::Resident;
    rec.evictable = false;
    rec.lastUsedFrame = m_lastTickFrame;
    setTextureVramBytes(rec, computeTextureVramBytes(m_services.allocator, rec));

    const uint32_t mipLevels = (rec.texture && rec.texture->getImageObj()) ? rec.texture->getImageObj()->getMipLevels() : 1u;
    const uint8_t maxMip = (mipLevels > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(mipLevels - 1u, 255u)) : 0u;
    const VkDescriptorImageInfo descInfo = rec.descriptorInfo;
    TextureHandle handle = m_textures.emplace(std::move(rec));
    if (handle.index >= MAX_SCENE_TEXTURES_LIMIT) {
        if (auto* stored = m_textures.get(handle)) {
            setTextureVramBytes(*stored, 0ull);
        }
        m_textures.release(handle);
        return TextureHandle{};
    }
    if (handle.index >= m_bindlessTexInfos.size()) {
        m_bindlessTexInfos.resize(handle.index + 1u, m_dummyWhiteTexture->getDescriptorInfo());
        m_bindlessTexMaxMips.resize(handle.index + 1u, 0u);
    }
    m_bindlessTexInfos[handle.index] = descInfo;
    m_bindlessTexMaxMips[handle.index] = maxMip;
    pushTextureSlotToPipelines(handle.index, descInfo, maxMip);
    updateStreamingStats();
    return handle;
}

TextureHandle DynamicSceneRegistry::requestTextureAsync(
    uint32_t width, uint32_t height, VkFormat format,
    const void* pixels, size_t dataSize,
    bool isHdr, bool generateMips,
    uint32_t priority, bool evictable)
{
    if (m_textures.aliveCount() >= MAX_SCENE_TEXTURES_LIMIT || !pixels || width == 0u || height == 0u || dataSize == 0u) {
        return TextureHandle{};
    }

    DynamicTextureRecord rec{};
    rec.descriptorInfo = m_dummyWhiteTexture->getDescriptorInfo();
    rec.residency = ResidencyState::Queued;
    rec.priority = priority;
    rec.evictable = evictable;
    rec.lastUsedFrame = m_lastTickFrame;
    rec.pendingWidth = width;
    rec.pendingHeight = height;
    rec.pendingFormat = format;
    rec.pendingIsHdr = isHdr;
    rec.pendingGenerateMips = generateMips;
    rec.pendingPixels.resize(dataSize);
    std::memcpy(rec.pendingPixels.data(), pixels, dataSize);

    TextureHandle handle = m_textures.emplace(std::move(rec));
    if (handle.index >= MAX_SCENE_TEXTURES_LIMIT) {
        m_textures.release(handle);
        return TextureHandle{};
    }

    const VkDescriptorImageInfo dummyInfo = m_dummyWhiteTexture->getDescriptorInfo();
    if (handle.index >= m_bindlessTexInfos.size()) {
        m_bindlessTexInfos.resize(handle.index + 1u, dummyInfo);
        m_bindlessTexMaxMips.resize(handle.index + 1u, 0u);
    }
    m_bindlessTexInfos[handle.index] = dummyInfo;
    m_bindlessTexMaxMips[handle.index] = 0u;
    pushTextureSlotToPipelines(handle.index, dummyInfo, 0u);

    m_queuedTextures.push_back(handle);
    updateStreamingStats();
    return handle;
}

TextureHandle DynamicSceneRegistry::requestCompressedTextureAsync(
    uint32_t width, uint32_t height, VkFormat format,
    const std::vector<MipUploadSlice>& mips,
    uint32_t priority, bool evictable)
{
    if (m_textures.aliveCount() >= MAX_SCENE_TEXTURES_LIMIT || width == 0u || height == 0u || mips.empty()) {
        return TextureHandle{};
    }

    DynamicTextureRecord rec{};
    rec.descriptorInfo = m_dummyWhiteTexture->getDescriptorInfo();
    rec.residency = ResidencyState::Queued;
    rec.priority = priority;
    rec.evictable = evictable;
    rec.lastUsedFrame = m_lastTickFrame;
    rec.pendingWidth = width;
    rec.pendingHeight = height;
    rec.pendingFormat = format;
    rec.pendingMips.reserve(mips.size());
    for (const auto& s : mips) {
        if (!s.data || s.size == 0u) continue;
        OwnedMipSlice own{};
        own.width = s.width;
        own.height = s.height;
        own.mipLevel = s.mipLevel;
        own.bytes.resize(static_cast<size_t>(s.size));
        std::memcpy(own.bytes.data(), s.data, static_cast<size_t>(s.size));
        rec.pendingMips.push_back(std::move(own));
    }
    if (rec.pendingMips.empty()) {
        return TextureHandle{};
    }

    TextureHandle handle = m_textures.emplace(std::move(rec));
    if (handle.index >= MAX_SCENE_TEXTURES_LIMIT) {
        m_textures.release(handle);
        return TextureHandle{};
    }

    const VkDescriptorImageInfo dummyInfo = m_dummyWhiteTexture->getDescriptorInfo();
    if (handle.index >= m_bindlessTexInfos.size()) {
        m_bindlessTexInfos.resize(handle.index + 1u, dummyInfo);
        m_bindlessTexMaxMips.resize(handle.index + 1u, 0u);
    }
    m_bindlessTexInfos[handle.index] = dummyInfo;
    m_bindlessTexMaxMips[handle.index] = 0u;
    pushTextureSlotToPipelines(handle.index, dummyInfo, 0u);

    m_queuedTextures.push_back(handle);
    updateStreamingStats();
    return handle;
}

bool DynamicSceneRegistry::upgradeTextureAsync(
    TextureHandle tex, uint32_t width, uint32_t height, VkFormat format,
    const void* pixels, size_t dataSize,
    bool isHdr, bool generateMips,
    uint32_t priority)
{
    DynamicTextureRecord* rec = m_textures.get(tex);
    if (!rec || !pixels || width == 0u || height == 0u || dataSize == 0u) {
        return false;
    }

    if (rec->pendingTexture) {
        deferTextureRetirement(std::move(rec->pendingTexture), m_lastTickFrame);
        setTextureVramBytes(*rec, computeTextureVramBytes(m_services.allocator, *rec));
    }

    rec->pendingMips.clear();
    rec->pendingWidth = width;
    rec->pendingHeight = height;
    rec->pendingFormat = format;
    rec->pendingIsHdr = isHdr;
    rec->pendingGenerateMips = generateMips;
    rec->pendingPixels.resize(dataSize);
    std::memcpy(rec->pendingPixels.data(), pixels, dataSize);
    rec->isUpgrade = true;
    rec->priority = priority;
    rec->lastUsedFrame = m_lastTickFrame;

    const bool wasQueued = (rec->residency == ResidencyState::Queued);
    rec->residency = ResidencyState::Queued;
    if (!wasQueued) {
        m_queuedTextures.push_back(tex);
    }
    updateStreamingStats();
    return true;
}

bool DynamicSceneRegistry::upgradeCompressedTextureAsync(
    TextureHandle tex, uint32_t width, uint32_t height, VkFormat format,
    const std::vector<MipUploadSlice>& mips,
    uint32_t priority)
{
    DynamicTextureRecord* rec = m_textures.get(tex);
    if (!rec || width == 0u || height == 0u || mips.empty()) {
        return false;
    }

    std::vector<OwnedMipSlice> owned;
    owned.reserve(mips.size());
    for (const auto& s : mips) {
        if (!s.data || s.size == 0u) continue;
        OwnedMipSlice own{};
        own.width = s.width;
        own.height = s.height;
        own.mipLevel = s.mipLevel;
        own.bytes.resize(static_cast<size_t>(s.size));
        std::memcpy(own.bytes.data(), s.data, static_cast<size_t>(s.size));
        owned.push_back(std::move(own));
    }
    if (owned.empty()) {
        return false;
    }

    if (rec->pendingTexture) {
        deferTextureRetirement(std::move(rec->pendingTexture), m_lastTickFrame);
        setTextureVramBytes(*rec, computeTextureVramBytes(m_services.allocator, *rec));
    }

    rec->pendingPixels.clear();
    rec->pendingWidth = width;
    rec->pendingHeight = height;
    rec->pendingFormat = format;
    rec->pendingIsHdr = false;
    rec->pendingGenerateMips = false;
    rec->pendingMips = std::move(owned);
    rec->isUpgrade = true;
    rec->priority = priority;
    rec->lastUsedFrame = m_lastTickFrame;

    const bool wasQueued = (rec->residency == ResidencyState::Queued);
    rec->residency = ResidencyState::Queued;
    if (!wasQueued) {
        m_queuedTextures.push_back(tex);
    }
    updateStreamingStats();
    return true;
}

ResidencyState DynamicSceneRegistry::getTextureResidency(TextureHandle tex) const noexcept {
    const auto* rec = m_textures.get(tex);
    return rec ? rec->residency : ResidencyState::Unloaded;
}

bool DynamicSceneRegistry::isTextureUsable(TextureHandle tex) const noexcept {
    const auto* rec = m_textures.get(tex);
    return rec != nullptr && (rec->residency == ResidencyState::Resident || rec->texture != nullptr);
}

void DynamicSceneRegistry::touchTexture(TextureHandle tex, uint64_t frame) noexcept {
    if (auto* rec = m_textures.get(tex)) {
        rec->lastUsedFrame = std::max(rec->lastUsedFrame, frame);
    }
}

void DynamicSceneRegistry::pinTexture(TextureHandle tex, bool pinned) noexcept {
    if (auto* rec = m_textures.get(tex)) {
        rec->pinned = pinned;
    }
}

bool DynamicSceneRegistry::destroyTexture(TextureHandle tex, uint64_t retireTimeline) {
    DynamicTextureRecord old{};
    if (!m_textures.release(tex, &old)) {
        return false;
    }

    setTextureVramBytes(old, 0ull);
    const VkDescriptorImageInfo fallbackInfo = m_dummyWhiteTexture->getDescriptorInfo();
    if (tex.index < m_bindlessTexInfos.size()) {
        m_bindlessTexInfos[tex.index] = fallbackInfo;
        m_bindlessTexMaxMips[tex.index] = 0u;
    }
    pushTextureSlotToPipelines(tex.index, fallbackInfo, 0u);

    deferTextureRetirement(std::move(old.pendingTexture), retireTimeline);
    deferTextureRetirement(std::move(old.texture), retireTimeline);
    deferTextureRetirement(std::move(old.lowResFallback), retireTimeline);
    old.isHighResResident = false;
    updateStreamingStats();
    return true;
}

bool DynamicSceneRegistry::demoteTextureToLowRes(TextureHandle handle, uint64_t retireTimeline) {
    DynamicTextureRecord* rec = m_textures.get(handle);
    if (!rec ||
        rec->residency != ResidencyState::Resident ||
        !rec->isHighResResident ||
        !rec->lowResFallback) {
        return false;
    }

    if (rec->texture) {
        deferTextureRetirement(std::move(rec->texture), retireTimeline);
    }
    rec->texture = std::move(rec->lowResFallback);
    rec->isHighResResident = false;
    rec->descriptorInfo = rec->texture->getDescriptorInfo();
    setTextureVramBytes(*rec, computeTextureVramBytes(m_services.allocator, *rec));

    const uint32_t demoteMips = (rec->texture && rec->texture->getImageObj()) ? rec->texture->getImageObj()->getMipLevels() : 1u;
    const uint8_t demoteMaxMip = (demoteMips > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(demoteMips - 1u, 255u)) : 0u;
    if (handle.index < m_bindlessTexInfos.size()) {
        m_bindlessTexInfos[handle.index] = rec->descriptorInfo;
        m_bindlessTexMaxMips[handle.index] = demoteMaxMip;
    }
    pushTextureSlotToPipelines(handle.index, rec->descriptorInfo, demoteMaxMip);
    m_streamingStats.texturesDemotedTotal++;
    return true;
}

uint32_t DynamicSceneRegistry::getTextureShaderId(TextureHandle tex) const noexcept {
    if (!m_textures.isAlive(tex) || tex.index >= MAX_SCENE_TEXTURES_LIMIT) {
        return 0u;
    }
    return tex.index + 1u;
}

void DynamicSceneRegistry::attachMaterialTextures(DynamicMaterialRecord& rec) {
    rec.boundTextureCount = 0u;
    rec.boundTextures.fill(TextureHandle{});
    const uint32_t shaderIds[14] = {
        rec.cpuMaterial.albedoTex,
        rec.cpuMaterial.normalTex,
        rec.cpuMaterial.mrTex,
        rec.cpuMaterial.emissiveTex,
        rec.cpuMaterial.occlusionTex,
        rec.cpuMaterial.transmissionTex,
        rec.cpuMaterial.thicknessTex,
        rec.cpuMaterial.clearcoatTex,
        rec.cpuMaterial.clearcoatRoughnessTex,
        rec.cpuMaterial.clearcoatNormalTex,
        rec.cpuMaterial.specularTex,
        rec.cpuMaterial.anisotropyTex,
        rec.cpuMaterial.sheenTex,
        rec.cpuMaterial.diffuseTransmissionTex
    };
    auto& slots = m_textures.slots();
    for (uint32_t shaderId : shaderIds) {
        if (shaderId == 0u) {
            continue;
        }
        const uint32_t slotIdx = shaderId - 1u;
        if (slotIdx < slots.size() && slots[slotIdx].occupied) {
            slots[slotIdx].entry.materialRefCount++;
            if (rec.boundTextureCount < rec.boundTextures.size()) {
                rec.boundTextures[rec.boundTextureCount++] = TextureHandle{ slotIdx, slots[slotIdx].generation };
            }
        }
    }
}

void DynamicSceneRegistry::detachMaterialTextures(DynamicMaterialRecord& rec) noexcept {
    for (uint32_t i = 0u; i < rec.boundTextureCount; ++i) {
        if (auto* trec = m_textures.get(rec.boundTextures[i])) {
            if (trec->materialRefCount > 0u) {
                trec->materialRefCount--;
            }
        }
        rec.boundTextures[i] = TextureHandle{};
    }
    rec.boundTextureCount = 0u;
}

MaterialHandle DynamicSceneRegistry::createMaterial(const MaterialGPU& mat) {
    DynamicMaterialRecord rec{};
    rec.cpuMaterial = mat;
    rec.shadeMaterial = createShadeMaterial(mat);
    rec.archetype = computeMaterialArchetype(mat);
    attachMaterialTextures(rec);

    MaterialHandle handle = m_materials.emplace(std::move(rec));
    const size_t needed = m_materials.slotCapacity();
    if (m_gpuMaterials.size() < needed) {
        m_gpuMaterials.resize(needed);
        m_gpuShadeMaterials.resize(needed);
        m_gpuMaterialArchetypes.resize(needed);
    }
    const auto* stored = m_materials.get(handle);
    m_gpuMaterials[handle.index] = stored->cpuMaterial;
    m_gpuShadeMaterials[handle.index] = stored->shadeMaterial;
    m_gpuMaterialArchetypes[handle.index] = stored->archetype;
    m_materialsDirty = true;
    return handle;
}

bool DynamicSceneRegistry::updateMaterial(MaterialHandle matHandle, const MaterialGPU& mat) {
    DynamicMaterialRecord* rec = m_materials.get(matHandle);
    if (!rec) {
        return false;
    }
    detachMaterialTextures(*rec);
    rec->cpuMaterial = mat;
    rec->shadeMaterial = createShadeMaterial(mat);
    rec->archetype = computeMaterialArchetype(mat);
    attachMaterialTextures(*rec);

    m_gpuMaterials[matHandle.index] = rec->cpuMaterial;
    m_gpuShadeMaterials[matHandle.index] = rec->shadeMaterial;
    m_gpuMaterialArchetypes[matHandle.index] = rec->archetype;
    m_materialsDirty = true;
    return true;
}

bool DynamicSceneRegistry::destroyMaterial(MaterialHandle matHandle, uint64_t /*retireTimeline*/) {
    DynamicMaterialRecord old{};
    if (!m_materials.release(matHandle, &old)) {
        return false;
    }
    detachMaterialTextures(old);
    if (matHandle.index < m_gpuMaterials.size()) {
        m_gpuMaterials[matHandle.index] = MaterialGPU{};
        m_gpuShadeMaterials[matHandle.index] = createShadeMaterial(m_gpuMaterials[matHandle.index]);
        m_gpuMaterialArchetypes[matHandle.index] = MATERIAL_ARCHETYPE_STANDARD;
        m_materialsDirty = true;
    }
    return true;
}

void DynamicSceneRegistry::setSpatialLightGridMode(bool enabled) {
    if (m_spatialLightGridMode == enabled) {
        return;
    }
    m_spatialLightGridMode = enabled;
    m_packedLights.clear();
    m_packedLightOwners.clear();
    m_packedLightTree.clear();
    if (enabled) {
        m_lights.forEachAlive([&](LightHandle h, DynamicLightRecord& rec) {
            insertPackedLightRecord(h, rec);
        });
        m_allLightsDirty = !m_packedLights.empty();
        m_lightsDirty = !m_packedLights.empty();
    } else {
        m_lightsDirty = (m_lights.aliveCount() > 0u);
    }
}

void DynamicSceneRegistry::markLightGpuSlotDirty(uint32_t lightIndex) noexcept {
    m_dirtyLightMin = std::min(m_dirtyLightMin, lightIndex);
    m_dirtyLightMax = std::max(m_dirtyLightMax, lightIndex);
}

void DynamicSceneRegistry::insertPackedLightRecord(LightHandle handle, DynamicLightRecord& rec) {
    rec.light.sampling = glm::vec4(1.0f, 0.0f, 1.0f, calculateLightFlux(rec.light));
    const uint32_t slotIdx = static_cast<uint32_t>(m_packedLights.size());
    rec.packedGpuIndex = slotIdx;
    m_packedLights.push_back(rec.light);
    m_packedLightOwners.push_back(handle);
    markLightGpuSlotDirty(slotIdx);
}

LightHandle DynamicSceneRegistry::createLight(const LightGPU& light) {
    DynamicLightRecord rec{};
    rec.light = light;
    LightHandle handle = m_lights.emplace(std::move(rec));
    if (m_spatialLightGridMode) {
        if (DynamicLightRecord* stored = m_lights.get(handle)) {
            insertPackedLightRecord(handle, *stored);
        }
    }
    m_lightsDirty = true;
    return handle;
}

LightHandle DynamicSceneRegistry::createLightWorld(const LightGPU& light, const glm::dvec3& worldPosition) {
    DynamicLightRecord rec{};
    rec.light = light;
    const uint32_t lightType = static_cast<uint32_t>(light.position.w);
    if (lightType != LIGHT_DIRECTIONAL) {
        rec.worldPosition = worldPosition;
        rec.hasWorldPosition = true;
        rec.light.position = glm::vec4(glm::vec3(worldPosition - m_worldOrigin), light.position.w);
    }
    LightHandle handle = m_lights.emplace(std::move(rec));
    if (m_spatialLightGridMode) {
        if (DynamicLightRecord* stored = m_lights.get(handle)) {
            insertPackedLightRecord(handle, *stored);
        }
    }
    m_lightsDirty = true;
    return handle;
}

bool DynamicSceneRegistry::updateLight(LightHandle lightHandle, const LightGPU& light) {
    DynamicLightRecord* rec = m_lights.get(lightHandle);
    if (!rec) {
        return false;
    }
    rec->light = light;
    if (m_spatialLightGridMode && rec->packedGpuIndex < m_packedLights.size()) {
        rec->light.sampling = glm::vec4(1.0f, 0.0f, 1.0f, calculateLightFlux(rec->light));
        m_packedLights[rec->packedGpuIndex] = rec->light;
        markLightGpuSlotDirty(rec->packedGpuIndex);
    }
    m_lightsDirty = true;
    return true;
}

bool DynamicSceneRegistry::destroyLight(LightHandle lightHandle, uint64_t /*retireTimeline*/) {
    DynamicLightRecord old{};
    if (!m_lights.release(lightHandle, &old)) {
        return false;
    }
    if (m_spatialLightGridMode && old.packedGpuIndex < m_packedLights.size()) {
        const uint32_t rmIdx = old.packedGpuIndex;
        const size_t backIdx = m_packedLights.size() - 1u;
        if (rmIdx != backIdx) {
            const LightHandle movedHandle = m_packedLightOwners[backIdx];
            m_packedLights[rmIdx] = m_packedLights[backIdx];
            m_packedLightOwners[rmIdx] = movedHandle;
            if (DynamicLightRecord* movedRec = m_lights.get(movedHandle)) {
                movedRec->packedGpuIndex = rmIdx;
            }
            markLightGpuSlotDirty(rmIdx);
        }
        m_packedLights.pop_back();
        m_packedLightOwners.pop_back();
    }
    m_lightsDirty = true;
    return true;
}

InstanceHandle DynamicSceneRegistry::createInstance(const InstanceDesc& desc) {
    return createInstanceWorld(desc, glm::dmat4(desc.transform));
}

InstanceHandle DynamicSceneRegistry::createInstanceWorld(const InstanceDesc& desc, const glm::dmat4& worldTransform) {
    DynamicMeshRecord* meshRec = m_meshes.get(desc.mesh);
    if (!meshRec) {
        return InstanceHandle{};
    }

    const bool meshReady = (meshRec->residency == ResidencyState::Resident) &&
                           meshRec->blas && meshRec->shadeTriangleBuffer;
    const glm::mat4 relTransform = computeRelativeTransform(worldTransform);

    uint32_t tlasSlot = UINT32_MAX;
    uint32_t proxyTlasSlot = UINT32_MAX;
    uint32_t dynamicTlasSlot = UINT32_MAX;
    DynamicInstanceRecord rec{};
    rec.mesh = desc.mesh;
    rec.material = desc.material;
    rec.worldTransform = worldTransform;
    rec.transform = relTransform;
    rec.prevTransform = relTransform;
    rec.desiredVisibilityMask = desc.visibilityMask;
    rec.visibilityMask = meshReady ? desc.visibilityMask : 0u;
    rec.flags = desc.flags;
    rec.materialOffsetOverride = desc.materialOffsetOverride;
    rec.hitGroupId = desc.hitGroupId;
    rec.geometryFlags = desc.geometryFlags;
    rec.clusterLodMeta = desc.clusterLodMeta;
    rec.domain = desc.domain;
    rec.activityClass = desc.activityClass;
    if (desc.hierarchyGroup.isValid()) {
        if (const DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(desc.hierarchyGroup)) {
            rec.hierarchyGroup = desc.hierarchyGroup;
            rec.groupLocalTransform = glm::inverse(groupRec->worldTransform) * worldTransform;
        }
    }

    meshRec->instanceRefCount++;

    InstanceHandle handle = m_instances.emplace(std::move(rec));
    auto* stored = m_instances.get(handle);
    stored->selfHandle = handle;
    attachInstanceToMesh(desc.mesh, handle);
    if (stored->hierarchyGroup.isValid()) {
        attachInstanceToGroup(stored->hierarchyGroup, handle);
    }
    if (stored->activityClass == ActivityClass::ActiveDynamic) {
        m_activeDynamicInstanceCount++;
    }
    if (stored->domain == BvhDomain::ProxyOnly) {
        m_proxyOnlyInstanceCount++;
    }

    ASInstanceInput asIn{};
    asIn.blasAddress = meshReady ? meshRec->cachedBlasAddress : 0ull;
    asIn.transform = relTransform;
    asIn.customIndex = handle.index;
    asIn.mask = stored->visibilityMask;
    asIn.hitGroupId = desc.hitGroupId;
    asIn.flags = desc.geometryFlags;

    const bool inDetail = (desc.domain == BvhDomain::DetailOnly || desc.domain == BvhDomain::Both);
    const bool inProxy = (desc.domain == BvhDomain::ProxyOnly || desc.domain == BvhDomain::Both);

    if (inDetail) {
        if (stored->activityClass == ActivityClass::ActiveDynamic && m_dynamicTlasUpdate) {
            dynamicTlasSlot = m_dynamicTlasUpdate->addInstance(asIn, m_services.asManager, m_services.deletionQueue, m_lastTickFrame + 1ull);
            m_dynamicTlasUpdate->setInstanceClusterLodMeta(dynamicTlasSlot, stored->clusterLodMeta);
        } else if (m_tlasUpdate) {
            tlasSlot = m_tlasUpdate->addInstance(asIn, m_services.asManager, m_services.deletionQueue, m_lastTickFrame + 1ull);
            m_tlasUpdate->setInstanceClusterLodMeta(tlasSlot, stored->clusterLodMeta);
        } else {
            if (!m_freeFallbackTlasSlots.empty()) {
                tlasSlot = m_freeFallbackTlasSlots.back();
                m_freeFallbackTlasSlots.pop_back();
                m_fallbackTlasInputs[tlasSlot] = asIn;
            } else {
                tlasSlot = static_cast<uint32_t>(m_fallbackTlasInputs.size());
                m_fallbackTlasInputs.push_back(asIn);
            }
            m_fallbackTlasDirty = true;
        }
    }
    if (inProxy && m_proxyTlasUpdate) {
        proxyTlasSlot = m_proxyTlasUpdate->addInstance(asIn, m_services.asManager, m_services.deletionQueue, m_lastTickFrame + 1ull);
        m_proxyTlasUpdate->setInstanceClusterLodMeta(proxyTlasSlot, stored->clusterLodMeta);
    }
    stored->tlasSlot = tlasSlot;
    stored->proxyTlasSlot = proxyTlasSlot;
    stored->dynamicTlasSlot = dynamicTlasSlot;

    if (m_gpuInstances.size() < m_instances.slotCapacity()) {
        m_gpuInstances.resize(m_instances.slotCapacity());
    }
    refreshInstanceGpuSlot(handle.index);
    return handle;
}

bool DynamicSceneRegistry::updateInstanceTransform(InstanceHandle inst, const glm::mat4& transform) {
    return updateInstanceWorldTransform(inst, glm::dmat4(transform));
}

bool DynamicSceneRegistry::applyInstanceWorldTransform(InstanceHandle inst,
                                                       DynamicInstanceRecord& rec,
                                                       const glm::dmat4& worldTransform,
                                                       bool refreshGroupLocal) {
    rec.worldTransform = worldTransform;
    if (refreshGroupLocal && rec.hierarchyGroup.isValid()) {
        if (const DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(rec.hierarchyGroup)) {
            rec.groupLocalTransform = glm::inverse(groupRec->worldTransform) * worldTransform;
        }
    }
    rec.transform = computeRelativeTransform(worldTransform);
    if (!rec.pendingPrevAdvance) {
        rec.pendingPrevAdvance = true;
        m_movedInstanceSlots.push_back(inst.index);
    }
    refreshInstanceGpuSlot(inst.index);

    if (rec.tlasSlot != UINT32_MAX) {
        if (m_tlasUpdate) {
            m_tlasUpdate->setInstanceTransform(rec.tlasSlot, rec.transform);
        } else if (rec.tlasSlot < m_fallbackTlasInputs.size()) {
            m_fallbackTlasInputs[rec.tlasSlot].transform = rec.transform;
            m_fallbackTlasDirty = true;
        }
    }
    if (rec.proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
        m_proxyTlasUpdate->setInstanceTransform(rec.proxyTlasSlot, rec.transform);
    }
    if (rec.dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
        m_dynamicTlasUpdate->setInstanceTransform(rec.dynamicTlasSlot, rec.transform);
    }
    return true;
}

bool DynamicSceneRegistry::updateInstanceWorldTransform(InstanceHandle inst, const glm::dmat4& worldTransform) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    return applyInstanceWorldTransform(inst, *rec, worldTransform, true);
}

bool DynamicSceneRegistry::updateInstanceMesh(InstanceHandle inst, MeshHandle newMesh) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    if (rec->mesh == newMesh) {
        return true;
    }

    DynamicMeshRecord* newMeshRec = m_meshes.get(newMesh);
    if (!newMeshRec || newMeshRec->residency != ResidencyState::Resident ||
        !newMeshRec->blas || !newMeshRec->shadeTriangleBuffer || newMeshRec->cachedBlasAddress == 0) {
        return false;
    }

    if (DynamicMeshRecord* oldMeshRec = m_meshes.get(rec->mesh)) {
        if (oldMeshRec->instanceRefCount > 0u) {
            oldMeshRec->instanceRefCount--;
        }
    }
    detachInstanceFromMesh(rec->mesh, inst, rec->meshInstanceListIndex);
    rec->meshInstanceListIndex = UINT32_MAX;
    newMeshRec->instanceRefCount++;

    rec->mesh = newMesh;
    attachInstanceToMesh(newMesh, inst);
    rec->visibilityMask = rec->desiredVisibilityMask;
    refreshInstanceGpuSlot(inst.index);

    if (rec->tlasSlot != UINT32_MAX) {
        if (m_tlasUpdate) {
            m_tlasUpdate->setInstanceBlasAddress(rec->tlasSlot, newMeshRec->cachedBlasAddress);
            m_tlasUpdate->setInstanceVisibilityMask(rec->tlasSlot, rec->visibilityMask);
        } else if (rec->tlasSlot < m_fallbackTlasInputs.size()) {
            m_fallbackTlasInputs[rec->tlasSlot].blasAddress = newMeshRec->cachedBlasAddress;
            m_fallbackTlasInputs[rec->tlasSlot].mask = rec->visibilityMask;
            m_fallbackTlasDirty = true;
        }
    }
    if (rec->proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
        m_proxyTlasUpdate->setInstanceBlasAddress(rec->proxyTlasSlot, newMeshRec->cachedBlasAddress);
        m_proxyTlasUpdate->setInstanceVisibilityMask(rec->proxyTlasSlot, rec->visibilityMask);
    }
    if (rec->dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
        m_dynamicTlasUpdate->setInstanceBlasAddress(rec->dynamicTlasSlot, newMeshRec->cachedBlasAddress);
        m_dynamicTlasUpdate->setInstanceVisibilityMask(rec->dynamicTlasSlot, rec->visibilityMask);
    }
    return true;
}

bool DynamicSceneRegistry::updateInstanceMaterial(InstanceHandle inst, MaterialHandle material) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    rec->material = material;
    refreshInstanceGpuSlot(inst.index);
    return true;
}

bool DynamicSceneRegistry::setInstanceVisibilityMask(InstanceHandle inst, uint32_t visibilityMask) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    rec->desiredVisibilityMask = visibilityMask;
    const DynamicMeshRecord* meshRec = m_meshes.get(rec->mesh);
    const bool meshReady = meshRec && (meshRec->residency == ResidencyState::Resident) && meshRec->cachedBlasAddress != 0;
    const uint32_t effectiveMask = meshReady ? visibilityMask : 0u;
    rec->visibilityMask = effectiveMask;

    constexpr uint32_t kInstFlagLodFading = 1u;
    const uint32_t newFlags = (effectiveMask != 0u && effectiveMask != 0xFFu)
        ? (rec->flags | kInstFlagLodFading)
        : (rec->flags & ~kInstFlagLodFading);
    if (newFlags != rec->flags) {
        rec->flags = newFlags;
        refreshInstanceGpuSlot(inst.index);
    }

    if (rec->tlasSlot != UINT32_MAX) {
        if (m_tlasUpdate) {
            m_tlasUpdate->setInstanceVisibilityMask(rec->tlasSlot, effectiveMask);
        } else if (rec->tlasSlot < m_fallbackTlasInputs.size()) {
            m_fallbackTlasInputs[rec->tlasSlot].mask = effectiveMask;
            m_fallbackTlasDirty = true;
        }
    }
    if (rec->proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
        m_proxyTlasUpdate->setInstanceVisibilityMask(rec->proxyTlasSlot, effectiveMask);
    }
    if (rec->dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
        m_dynamicTlasUpdate->setInstanceVisibilityMask(rec->dynamicTlasSlot, effectiveMask);
    }
    return true;
}

bool DynamicSceneRegistry::setInstanceClusterLodMeta(InstanceHandle inst, const ClusterLodCutMetadata& meta) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    rec->clusterLodMeta = meta;
    if (m_tlasUpdate && rec->tlasSlot != UINT32_MAX) {
        m_tlasUpdate->setInstanceClusterLodMeta(rec->tlasSlot, meta);
    }
    if (m_proxyTlasUpdate && rec->proxyTlasSlot != UINT32_MAX) {
        m_proxyTlasUpdate->setInstanceClusterLodMeta(rec->proxyTlasSlot, meta);
    }
    if (m_dynamicTlasUpdate && rec->dynamicTlasSlot != UINT32_MAX) {
        m_dynamicTlasUpdate->setInstanceClusterLodMeta(rec->dynamicTlasSlot, meta);
    }
    return true;
}

bool DynamicSceneRegistry::setInstanceFlags(InstanceHandle inst, uint32_t flags) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    if (rec->flags != flags) {
        rec->flags = flags;
        refreshInstanceGpuSlot(inst.index);
    }
    return true;
}

bool DynamicSceneRegistry::destroyInstance(InstanceHandle inst, uint64_t /*retireTimeline*/) {
    DynamicInstanceRecord old{};
    if (!m_instances.release(inst, &old)) {
        return false;
    }

    if (DynamicMeshRecord* meshRec = m_meshes.get(old.mesh)) {
        if (meshRec->instanceRefCount > 0u) {
            meshRec->instanceRefCount--;
        }
    }
    detachInstanceFromMesh(old.mesh, inst, old.meshInstanceListIndex);
    if (old.hierarchyGroup.isValid()) {
        detachInstanceFromGroup(old.hierarchyGroup, inst, old.groupMemberListIndex);
    }
    if (old.activityClass == ActivityClass::ActiveDynamic && m_activeDynamicInstanceCount > 0u) {
        m_activeDynamicInstanceCount--;
    }
    if (old.domain == BvhDomain::ProxyOnly && m_proxyOnlyInstanceCount > 0u) {
        m_proxyOnlyInstanceCount--;
    }

    if (old.tlasSlot != UINT32_MAX) {
        if (m_tlasUpdate) {
            m_tlasUpdate->removeInstance(old.tlasSlot);
        } else if (old.tlasSlot < m_fallbackTlasInputs.size()) {
            m_fallbackTlasInputs[old.tlasSlot].mask = 0u;
            m_freeFallbackTlasSlots.push_back(old.tlasSlot);
            m_fallbackTlasDirty = true;
        }
    }
    if (old.proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
        m_proxyTlasUpdate->removeInstance(old.proxyTlasSlot);
    }
    if (old.dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
        m_dynamicTlasUpdate->removeInstance(old.dynamicTlasSlot);
    }

    if (inst.index < m_gpuInstances.size()) {
        m_gpuInstances[inst.index] = InstanceGPU{};
        markInstanceGpuSlotDirty(inst.index);
        m_instancesDirty = true;
    }
    return true;
}

float DynamicSceneRegistry::getDirectionalShadowStretch() const noexcept {
    float maxStretch = 0.0f;
    m_lights.forEachAlive([&](LightHandle /*lh*/, const DynamicLightRecord& rec) {
        const uint32_t type = static_cast<uint32_t>(rec.light.position.w);
        if (type == LIGHT_DIRECTIONAL) {
            const glm::vec3 d = glm::vec3(rec.light.normal);
            const float len = glm::length(d);
            if (len > 1e-5f) {
                const float sinElev = std::clamp(std::abs(d.y / len), 0.35f, 1.0f);
                maxStretch = std::max(maxStretch, 1.0f / sinElev);
            }
        }
    });
    return (maxStretch > 0.0f) ? maxStretch : 2.0f;
}

void DynamicSceneRegistry::setWorldOrigin(const glm::dvec3& origin) {
    if (origin == m_worldOrigin) {
        return;
    }
    const glm::vec3 originDelta = glm::vec3(origin - m_worldOrigin);
    m_worldOrigin = origin;
    bool touchedInstances = false;
    m_instances.forEachAlive([&](InstanceHandle h, DynamicInstanceRecord& rec) {
        rec.transform = computeRelativeTransform(rec.worldTransform);
        rec.prevTransform[3] -= glm::vec4(originDelta, 0.0f);
        if (h.index < m_gpuInstances.size()) {
            InstanceGPU& gpu = m_gpuInstances[h.index];
            gpu.transform = rec.transform;
            gpu.invTransform = rec.prevTransform;
            touchedInstances = true;
        }
        if (rec.tlasSlot != UINT32_MAX) {
            if (m_tlasUpdate) {
                m_tlasUpdate->setInstanceTransform(rec.tlasSlot, rec.transform);
            } else if (rec.tlasSlot < m_fallbackTlasInputs.size()) {
                m_fallbackTlasInputs[rec.tlasSlot].transform = rec.transform;
                m_fallbackTlasDirty = true;
            }
        }
        if (rec.proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
            m_proxyTlasUpdate->setInstanceTransform(rec.proxyTlasSlot, rec.transform);
        }
        if (rec.dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
            m_dynamicTlasUpdate->setInstanceTransform(rec.dynamicTlasSlot, rec.transform);
        }
    });
    if (touchedInstances) {
        m_allInstancesDirty = true;
        m_instancesDirty = true;
    }
    m_lights.forEachAlive([&](LightHandle /*lh*/, DynamicLightRecord& rec) {
        if (rec.hasWorldPosition) {
            rec.light.position = glm::vec4(glm::vec3(rec.worldPosition - m_worldOrigin), rec.light.position.w);
            if (m_spatialLightGridMode && rec.packedGpuIndex < m_packedLights.size()) {
                m_packedLights[rec.packedGpuIndex].position = rec.light.position;
                m_allLightsDirty = true;
            }
            m_lightsDirty = true;
        }
    });
}

void DynamicSceneRegistry::advanceFramePrevTransforms() {
    if (m_movedInstanceSlots.empty()) {
        return;
    }
    const auto& slots = m_instances.slots();
    for (uint32_t idx : m_movedInstanceSlots) {
        if (idx >= slots.size() || !slots[idx].occupied) {
            continue;
        }
        DynamicInstanceRecord& rec = const_cast<DynamicInstanceRecord&>(slots[idx].entry);
        rec.pendingPrevAdvance = false;
        if (rec.prevTransform != rec.transform) {
            rec.prevTransform = rec.transform;
            refreshInstanceGpuSlot(idx);
        }
    }
    m_movedInstanceSlots.clear();
}

void DynamicSceneRegistry::pollAsyncUpdates(uint64_t currentTimeline) {
    if (m_services.asManager) {
        m_services.asManager->pollAsyncBlasBuilds(m_services.deletionQueue, currentTimeline);
    }
    AccelerationStructureManager* asyncAs = m_services.effectiveAsyncAsManager();
    if (asyncAs && asyncAs != m_services.asManager) {
        asyncAs->pollAsyncBlasBuilds(m_services.deletionQueue, currentTimeline);
    }
    propagateBlasAddressUpdates();
}

void DynamicSceneRegistry::tickStreaming(uint64_t /*completedTimeline*/, uint64_t currentTimeline) {
    m_lastTickFrame = currentTimeline;

    TransferManager* asyncTransfer = m_services.effectiveAsyncTransfer();
    AccelerationStructureManager* asyncAs = m_services.effectiveAsyncAsManager();

    // 1. Reclaim staging ring capacity
    asyncTransfer->reclaimCompleted();
    if (m_services.transfer && m_services.transfer != asyncTransfer) {
        m_services.transfer->reclaimCompleted();
    }

    // 2. Poll async BLAS builds & compactions on both AS managers
    pollAsyncUpdates(currentTimeline);

    // 3. Promote BuildingBlas meshes whose AS build timeline completed
    std::vector<uint32_t> newlyPromotedMeshIndices;
    {
        size_t writeIdx = 0;
        for (size_t i = 0; i < m_inFlightMeshes.size(); ++i) {
            MeshHandle mh = m_inFlightMeshes[i];
            DynamicMeshRecord* rec = m_meshes.get(mh);
            if (!rec || rec->residency != ResidencyState::BuildingBlas) {
                continue;
            }
            if (asyncAs->isTimelineComplete(rec->blasBuildTimeline)) {
                rec->residency = ResidencyState::Resident;
                rec->lastUsedFrame = currentTimeline;
                rec->cachedBlasAddress = rec->blas ? rec->blas->getDeviceAddress() : 0;
                if (rec->blasPolicy == BLASBuildPolicy::StaticCompacted) {
                    deferBufferRetirement(std::move(rec->vertexBuffer), currentTimeline);
                    deferBufferRetirement(std::move(rec->indexBuffer), currentTimeline);
                }
                setMeshVramBytes(*rec, computeMeshVramBytes(m_services.allocator, *rec));
                newlyPromotedMeshIndices.push_back(mh.index);
                m_streamingStats.meshesPromotedTotal++;
            } else {
                m_inFlightMeshes[writeIdx++] = mh;
            }
        }
        m_inFlightMeshes.resize(writeIdx);
    }

    if (!newlyPromotedMeshIndices.empty()) {
        for (uint32_t meshIdx : newlyPromotedMeshIndices) {
            if (meshIdx >= m_meshInstances.size()) {
                continue;
            }
            for (InstanceHandle ih : m_meshInstances[meshIdx]) {
                DynamicInstanceRecord* instRecPtr = m_instances.get(ih);
                if (!instRecPtr || instRecPtr->mesh.index != meshIdx) {
                    continue;
                }
                DynamicInstanceRecord& instRec = *instRecPtr;
                const DynamicMeshRecord* mRec = m_meshes.get(instRec.mesh);
                if (!mRec || mRec->residency != ResidencyState::Resident || mRec->cachedBlasAddress == 0) {
                    continue;
                }
                instRec.visibilityMask = instRec.desiredVisibilityMask;
                refreshInstanceGpuSlot(ih.index);
                if (instRec.tlasSlot != UINT32_MAX) {
                    if (m_tlasUpdate) {
                        m_tlasUpdate->setInstanceBlasAddress(instRec.tlasSlot, mRec->cachedBlasAddress);
                        m_tlasUpdate->setInstanceVisibilityMask(instRec.tlasSlot, instRec.visibilityMask);
                    } else if (instRec.tlasSlot < m_fallbackTlasInputs.size()) {
                        m_fallbackTlasInputs[instRec.tlasSlot].blasAddress = mRec->cachedBlasAddress;
                        m_fallbackTlasInputs[instRec.tlasSlot].mask = instRec.visibilityMask;
                        m_fallbackTlasDirty = true;
                    }
                }
                if (instRec.proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
                    m_proxyTlasUpdate->setInstanceBlasAddress(instRec.proxyTlasSlot, mRec->cachedBlasAddress);
                    m_proxyTlasUpdate->setInstanceVisibilityMask(instRec.proxyTlasSlot, instRec.visibilityMask);
                }
                if (instRec.dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
                    m_dynamicTlasUpdate->setInstanceBlasAddress(instRec.dynamicTlasSlot, mRec->cachedBlasAddress);
                    m_dynamicTlasUpdate->setInstanceVisibilityMask(instRec.dynamicTlasSlot, instRec.visibilityMask);
                }
            }
        }
    }

    // 4. Advance StagingDma textures whose DMA transfer ticket completed
    {
        const uint32_t transferQfi = asyncTransfer->getQueueFamily();
        const bool needsAcquire = asyncTransfer->isTransferOnlyQueue() && (transferQfi != m_services.graphicsQueueFamily);

        size_t writeIdx = 0;
        for (size_t i = 0; i < m_inFlightTextures.size(); ++i) {
            TextureHandle th = m_inFlightTextures[i];
            DynamicTextureRecord* rec = m_textures.get(th);
            if (!rec || rec->residency != ResidencyState::StagingDma) {
                continue;
            }
            if (asyncTransfer->isComplete(rec->transferTicket)) {
                if (needsAcquire) {
                    m_pendingImageAcquires.push_back({ th, transferQfi });
                } else {
                    finalizeTexturePromotion(th, *rec, currentTimeline);
                }
            } else {
                m_inFlightTextures[writeIdx++] = th;
            }
        }
        m_inFlightTextures.resize(writeIdx);
    }

    // 5. Select queued meshes & textures within per-frame streaming budgets
    {
        size_t wMesh = 0;
        for (size_t i = 0; i < m_queuedMeshes.size(); ++i) {
            const auto* rec = m_meshes.get(m_queuedMeshes[i]);
            if (rec && rec->residency == ResidencyState::Queued) {
                m_queuedMeshes[wMesh++] = m_queuedMeshes[i];
            }
        }
        m_queuedMeshes.resize(wMesh);

        std::stable_sort(m_queuedMeshes.begin(), m_queuedMeshes.end(), [&](MeshHandle a, MeshHandle b) {
            const auto* ra = m_meshes.get(a);
            const auto* rb = m_meshes.get(b);
            return (ra ? ra->priority : 0u) > (rb ? rb->priority : 0u);
        });

        size_t wTex = 0;
        for (size_t i = 0; i < m_queuedTextures.size(); ++i) {
            const auto* rec = m_textures.get(m_queuedTextures[i]);
            if (rec && rec->residency == ResidencyState::Queued) {
                m_queuedTextures[wTex++] = m_queuedTextures[i];
            }
        }
        m_queuedTextures.resize(wTex);

        std::stable_sort(m_queuedTextures.begin(), m_queuedTextures.end(), [&](TextureHandle a, TextureHandle b) {
            const auto* ra = m_textures.get(a);
            const auto* rb = m_textures.get(b);
            return (ra ? ra->priority : 0u) > (rb ? rb->priority : 0u);
        });
    }

    VkDeviceSize frameUploadBytes = 0ull;
    uint32_t frameBlasTris = 0u;
    uint32_t frameBlasBuilds = 0u;
    uint32_t frameTexUploads = 0u;
    const VkDeviceSize vramHardCap = (m_budget.hardVramBudgetBytes > 0ull)
        ? m_budget.hardVramBudgetBytes
        : m_budget.softVramBudgetBytes;
    VkDeviceSize projectedVram = getTrackedStreamingVramBytes();

    const bool blasQueueFull = asyncAs && (asyncAs->getPendingAsyncBlasBatchCount() >= 3u);
    std::vector<MeshHandle> selectedMeshes;
    if (!blasQueueFull) {
        std::vector<MeshHandle> remainingMeshes;
        for (MeshHandle mh : m_queuedMeshes) {
            const DynamicMeshRecord* rec = m_meshes.get(mh);
            if (!rec) continue;
            const VkDeviceSize itemBytes =
                rec->pendingPositions.size() * sizeof(glm::vec4) +
                rec->pendingIndices.size() * sizeof(uint32_t) +
                rec->pendingShadeTris.size() * sizeof(TriangleShadeGPU);
            const uint32_t itemTris = rec->triangleCount;

            const bool essentialMesh = (rec->priority >= 600u);
            const bool vramOk = essentialMesh || (vramHardCap == 0ull) || (projectedVram + itemBytes <= vramHardCap);
            const bool forceFirst = essentialMesh && selectedMeshes.empty() && (frameTexUploads == 0u);
            const bool bytesOk = (m_budget.maxUploadBytesPerFrame == 0ull) ||
                                 (frameUploadBytes + itemBytes <= m_budget.maxUploadBytesPerFrame);
            const bool trisOk = (m_budget.maxBlasTrianglesPerFrame == 0u) ||
                                (frameBlasTris + itemTris <= m_budget.maxBlasTrianglesPerFrame);
            const bool buildsOk = (m_budget.maxBlasBuildsPerFrame == 0u) ||
                                  (frameBlasBuilds + 1u <= m_budget.maxBlasBuildsPerFrame);

            if (forceFirst || (vramOk && bytesOk && trisOk && buildsOk)) {
                selectedMeshes.push_back(mh);
                frameUploadBytes += itemBytes;
                projectedVram += itemBytes;
                frameBlasTris += itemTris;
                frameBlasBuilds++;
            } else {
                remainingMeshes.push_back(mh);
            }
        }
        m_queuedMeshes = std::move(remainingMeshes);
    }

    std::vector<TextureHandle> selectedTextures;
    std::vector<TextureHandle> remainingTextures;
    for (TextureHandle th : m_queuedTextures) {
        const DynamicTextureRecord* rec = m_textures.get(th);
        if (!rec) continue;
        VkDeviceSize itemBytes = static_cast<VkDeviceSize>(rec->pendingPixels.size());
        for (const auto& s : rec->pendingMips) {
            itemBytes += static_cast<VkDeviceSize>(s.bytes.size());
        }

        const bool upgradeTex = rec->isUpgrade;
        const bool vramOk = !upgradeTex || (vramHardCap == 0ull) || (projectedVram + itemBytes <= vramHardCap);
        const bool forceFirst = !upgradeTex && selectedMeshes.empty() && selectedTextures.empty();
        const bool bytesOk = (m_budget.maxUploadBytesPerFrame == 0ull) ||
                             (frameUploadBytes + itemBytes <= m_budget.maxUploadBytesPerFrame);
        const bool countOk = (m_budget.maxTextureUploadsPerFrame == 0u) ||
                             (frameTexUploads + 1u <= m_budget.maxTextureUploadsPerFrame);

        if (forceFirst || (vramOk && bytesOk && countOk)) {
            selectedTextures.push_back(th);
            frameUploadBytes += itemBytes;
            projectedVram += itemBytes;
            frameTexUploads++;
        } else {
            remainingTextures.push_back(th);
        }
    }
    m_queuedTextures = std::move(remainingTextures);

    m_streamingStats.lastFrameUploadBytes = frameUploadBytes;
    m_streamingStats.lastFrameBlasTriangles = frameBlasTris;

    if (!selectedMeshes.empty() || !selectedTextures.empty()) {
        const std::vector<uint32_t> emptyQueues{};
        const std::vector<uint32_t>& sharedQueues =
            (m_services.bufferSharingQueueFamilies.size() > 1) ? m_services.bufferSharingQueueFamilies : emptyQueues;
        const bool transferOnly = asyncTransfer->isTransferOnlyQueue();
        const uint32_t dstTexQfi = transferOnly ? m_services.graphicsQueueFamily : VK_QUEUE_FAMILY_IGNORED;
        const bool canBlitMips = asyncTransfer->supportsGraphicsBlit() && !transferOnly;

        asyncTransfer->beginBatch();

        std::vector<std::vector<ASGeometryInput>> blasGeomsBatch;
        blasGeomsBatch.reserve(selectedMeshes.size());

        for (MeshHandle mh : selectedMeshes) {
            DynamicMeshRecord* rec = m_meshes.get(mh);
            if (!rec) continue;

            const VkDeviceSize vBytes = rec->pendingPositions.size() * sizeof(glm::vec4);
            const VkDeviceSize iBytes = rec->pendingIndices.size() * sizeof(uint32_t);
            const VkDeviceSize tBytes = rec->pendingShadeTris.size() * sizeof(TriangleShadeGPU);

            const VkBufferUsageFlags dynamicStorageBit =
                (rec->blasPolicy == BLASBuildPolicy::DynamicUpdatable) ? VkBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) : VkBufferUsageFlags(0u);
            rec->vertexBuffer = std::make_unique<Buffer>(
                m_services.allocator, vBytes,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                dynamicStorageBit,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
            );
            rec->indexBuffer = std::make_unique<Buffer>(
                m_services.allocator, iBytes,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                dynamicStorageBit,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
            );
            rec->shadeTriangleBuffer = std::make_unique<Buffer>(
                m_services.allocator, tBytes,
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, 0, 0, sharedQueues
            );

            asyncTransfer->uploadBuffer(
                *rec->vertexBuffer, rec->pendingPositions.data(), vBytes, 0,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT
            );
            asyncTransfer->uploadBuffer(
                *rec->indexBuffer, rec->pendingIndices.data(), iBytes, 0,
                VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT
            );
            asyncTransfer->uploadBuffer(
                *rec->shadeTriangleBuffer, rec->pendingShadeTris.data(), tBytes, 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_READ_BIT
            );

            rec->cachedShadeTriAddress = rec->shadeTriangleBuffer->getDeviceAddress(m_services.device);

            ASGeometryInput geom{};
            geom.vertexBufferAddress = rec->vertexBuffer->getDeviceAddress(m_services.device);
            geom.indexBufferAddress = rec->indexBuffer->getDeviceAddress(m_services.device);
            geom.vertexCount = rec->vertexCount;
            geom.triangleCount = rec->triangleCount;
            geom.vertexStride = sizeof(glm::vec4);
            geom.indexType = VK_INDEX_TYPE_UINT32;
            geom.isOpaque = rec->isOpaque;
            blasGeomsBatch.push_back({ geom });

            std::vector<glm::vec4>().swap(rec->pendingPositions);
            std::vector<uint32_t>().swap(rec->pendingIndices);
            std::vector<TriangleShadeGPU>().swap(rec->pendingShadeTris);
        }

        for (TextureHandle th : selectedTextures) {
            DynamicTextureRecord* rec = m_textures.get(th);
            if (!rec) continue;

            if (!rec->pendingMips.empty()) {
                const uint32_t mipLevels = static_cast<uint32_t>(rec->pendingMips.size());
                auto img = std::make_unique<Image>(
                    m_services.device, m_services.allocator,
                    rec->pendingWidth, rec->pendingHeight, rec->pendingFormat,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_IMAGE_ASPECT_COLOR_BIT, emptyQueues, mipLevels
                );
                std::vector<MipUploadSlice> slices;
                slices.reserve(rec->pendingMips.size());
                for (const auto& own : rec->pendingMips) {
                    slices.push_back({ own.bytes.data(), own.bytes.size(), own.width, own.height, own.mipLevel });
                }
                asyncTransfer->uploadImage2DMips(
                    *img, slices,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    dstTexQfi
                );
                const SamplerCache::Entry samp = m_services.samplers->getOrCreate(
                    SamplerCache::makeSceneDefault(mipLevels, false));
                rec->pendingTexture = std::make_unique<Texture>(
                    m_services.device, m_services.allocator, std::move(img), samp.sampler, false);
                std::vector<OwnedMipSlice>().swap(rec->pendingMips);
            } else if (!rec->pendingPixels.empty()) {
                const bool compressed = isBlockCompressedFormat(rec->pendingFormat);
                const bool wantGenMips = rec->pendingGenerateMips && !compressed && canBlitMips;
                const uint32_t mipLevels = (wantGenMips && (rec->pendingWidth > 1u || rec->pendingHeight > 1u))
                    ? (static_cast<uint32_t>(std::floor(std::log2(std::max(rec->pendingWidth, rec->pendingHeight)))) + 1u)
                    : 1u;
                VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
                if (wantGenMips && mipLevels > 1u) {
                    usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                }
                auto img = std::make_unique<Image>(
                    m_services.device, m_services.allocator,
                    rec->pendingWidth, rec->pendingHeight, rec->pendingFormat,
                    usage, VK_IMAGE_ASPECT_COLOR_BIT, emptyQueues, mipLevels
                );
                asyncTransfer->uploadImage2D(
                    *img, rec->pendingPixels.data(), rec->pendingPixels.size(), wantGenMips,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                    dstTexQfi
                );
                const SamplerCache::Entry samp = m_services.samplers->getOrCreate(
                    SamplerCache::makeSceneDefault(mipLevels, rec->pendingIsHdr));
                rec->pendingTexture = std::make_unique<Texture>(
                    m_services.device, m_services.allocator, std::move(img), samp.sampler, false);
                std::vector<uint8_t>().swap(rec->pendingPixels);
            }

            setTextureVramBytes(*rec, computeTextureVramBytes(m_services.allocator, *rec));
        }

        const uint64_t transferTicket = asyncTransfer->submitBatch();

        if (!blasGeomsBatch.empty()) {
            uint64_t blasTimeline = 0u;
            auto blases = asyncAs->beginAsyncBlasBuild(
                blasGeomsBatch,
                asyncTransfer->getTimelineSemaphore(),
                transferTicket,
                &blasTimeline
            );
            for (size_t k = 0; k < selectedMeshes.size(); ++k) {
                DynamicMeshRecord* rec = m_meshes.get(selectedMeshes[k]);
                if (!rec) continue;
                if (k < blases.size()) {
                    rec->blas = std::move(blases[k]);
                }
                rec->transferTicket = transferTicket;
                rec->blasBuildTimeline = blasTimeline;
                rec->residency = ResidencyState::BuildingBlas;
                setMeshVramBytes(*rec, computeMeshVramBytes(m_services.allocator, *rec));
                m_inFlightMeshes.push_back(selectedMeshes[k]);
            }
        }

        for (TextureHandle th : selectedTextures) {
            DynamicTextureRecord* rec = m_textures.get(th);
            if (!rec) continue;
            rec->transferTicket = transferTicket;
            rec->residency = ResidencyState::StagingDma;
            m_inFlightTextures.push_back(th);
        }
    }

    // 6. Enforce VRAM budget with LRU eviction
    enforceVramBudget(currentTimeline);
    updateStreamingStats();
}

void DynamicSceneRegistry::recordStreamingBarriers(VkCommandBuffer graphicsCmd, uint64_t currentTimeline) {
    if (m_pendingImageAcquires.empty() || graphicsCmd == VK_NULL_HANDLE) {
        return;
    }

    std::vector<VkImageMemoryBarrier2> barriers;
    std::vector<TextureHandle> acquiredHandles;
    barriers.reserve(m_pendingImageAcquires.size());
    acquiredHandles.reserve(m_pendingImageAcquires.size());

    for (const PendingImageAcquire& req : m_pendingImageAcquires) {
        DynamicTextureRecord* rec = m_textures.get(req.handle);
        if (!rec || !rec->pendingTexture || !rec->pendingTexture->getImageObj()) {
            continue;
        }
        Image* img = rec->pendingTexture->getImageObj();
        VkImageMemoryBarrier2 b{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2 };
        b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b.srcAccessMask = VK_ACCESS_2_NONE;
        b.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        b.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = req.srcQueueFamily;
        b.dstQueueFamilyIndex = m_services.graphicsQueueFamily;
        b.image = img->getImage();
        b.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        b.subresourceRange.baseMipLevel = 0u;
        b.subresourceRange.levelCount = img->getMipLevels();
        b.subresourceRange.baseArrayLayer = 0u;
        b.subresourceRange.layerCount = 1u;

        barriers.push_back(b);
        acquiredHandles.push_back(req.handle);
    }

    if (!barriers.empty()) {
        VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
        dep.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
        dep.pImageMemoryBarriers = barriers.data();
        vkCmdPipelineBarrier2(graphicsCmd, &dep);

        for (TextureHandle th : acquiredHandles) {
            if (DynamicTextureRecord* rec = m_textures.get(th)) {
                if (rec->pendingTexture && rec->pendingTexture->getImageObj()) {
                    rec->pendingTexture->getImageObj()->setLayout(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
                }
                finalizeTexturePromotion(th, *rec, currentTimeline);
            }
        }
    }

    m_pendingImageAcquires.clear();
    updateStreamingStats();
}

bool DynamicSceneRegistry::flushUploads(uint64_t currentTimeline) {
    bool descriptorsDirty = false;

    if (m_lightsDirty && !m_spatialLightGridMode) {
        rebuildPackedLights();
    }

    bool needMatUpload = false;
    bool needLightUpload = false;
    bool needInstUpload = false;

    const VkDeviceSize matBytes = std::max<VkDeviceSize>(sizeof(MaterialGPU), m_gpuMaterials.size() * sizeof(MaterialGPU));
    const VkDeviceSize smBytes = std::max<VkDeviceSize>(sizeof(ShadeMaterialGPU), m_gpuShadeMaterials.size() * sizeof(ShadeMaterialGPU));
    const VkDeviceSize archBytes = std::max<VkDeviceSize>(sizeof(uint32_t) * 16ull, m_gpuMaterialArchetypes.size() * sizeof(uint32_t));
    if (m_materialsDirty && !m_gpuMaterials.empty()) {
        bool realloc = false;
        ensureStorageBufferCapacity(m_materialBuffer, matBytes, currentTimeline, realloc);
        descriptorsDirty |= realloc;
        ensureStorageBufferCapacity(m_shadeMaterialBuffer, smBytes, currentTimeline, realloc);
        descriptorsDirty |= realloc;
        ensureStorageBufferCapacity(m_materialArchetypeBuffer, archBytes, currentTimeline, realloc);
        descriptorsDirty |= realloc;
        needMatUpload = true;
    }

    if (m_lightsDirty && !m_packedLights.empty()) {
        const VkDeviceSize lBytes = m_packedLights.size() * sizeof(LightGPU);
        bool realloc = false;
        ensureStorageBufferCapacity(m_lightBuffer, lBytes, currentTimeline, realloc);
        if (realloc && m_spatialLightGridMode) {
            m_allLightsDirty = true;
        }
        descriptorsDirty |= realloc;
        if (!m_spatialLightGridMode) {
            const VkDeviceSize ltBytes = std::max<VkDeviceSize>(sizeof(LightTreeNodeGPU), m_packedLightTree.size() * sizeof(LightTreeNodeGPU));
            ensureStorageBufferCapacity(m_lightTreeBuffer, ltBytes, currentTimeline, realloc);
            descriptorsDirty |= realloc;
        }
        needLightUpload = true;
    }

    if (m_instancesDirty && !m_gpuInstances.empty()) {
        const VkDeviceSize instBytes = m_gpuInstances.size() * sizeof(InstanceGPU);
        bool realloc = false;
        ensureStorageBufferCapacity(m_instanceBuffer, instBytes, currentTimeline, realloc);
        if (realloc) {
            m_allInstancesDirty = true;
            if (m_tlasUpdate) {
                m_tlasUpdate->setShaderInstanceBuffer(m_instanceBuffer.get());
            }
        }
        if (m_tlasUpdate && m_tlasUpdate->getGpuAnimatedActiveCount() > 0u) {
            m_tlasUpdate->markDirty();
        }
        descriptorsDirty |= realloc;
        needInstUpload = true;
    }

    if (needMatUpload || needLightUpload || needInstUpload) {
        m_services.transfer->beginBatch();
        m_services.transfer->recordPreTransferBarrier();
        if (needMatUpload) {
            m_services.transfer->uploadBuffer(
                *m_materialBuffer, m_gpuMaterials.data(),
                m_gpuMaterials.size() * sizeof(MaterialGPU), 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            m_services.transfer->uploadBuffer(
                *m_shadeMaterialBuffer, m_gpuShadeMaterials.data(),
                m_gpuShadeMaterials.size() * sizeof(ShadeMaterialGPU), 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            m_services.transfer->uploadBuffer(
                *m_materialArchetypeBuffer, m_gpuMaterialArchetypes.data(),
                m_gpuMaterialArchetypes.size() * sizeof(uint32_t), 0,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            m_materialsDirty = false;
        }
        if (needLightUpload) {
            if (!m_spatialLightGridMode || m_allLightsDirty || m_dirtyLightMin > m_dirtyLightMax) {
                if (!m_spatialLightGridMode || m_allLightsDirty) {
                    m_services.transfer->uploadBuffer(
                        *m_lightBuffer, m_packedLights.data(),
                        m_packedLights.size() * sizeof(LightGPU), 0,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
                }
            } else if (m_dirtyLightMin < m_packedLights.size()) {
                const uint32_t spanEnd = std::min<uint32_t>(m_dirtyLightMax, static_cast<uint32_t>(m_packedLights.size()) - 1u);
                const VkDeviceSize lightOffset = static_cast<VkDeviceSize>(m_dirtyLightMin) * sizeof(LightGPU);
                const VkDeviceSize spanBytes = static_cast<VkDeviceSize>(spanEnd - m_dirtyLightMin + 1u) * sizeof(LightGPU);
                m_services.transfer->uploadBuffer(
                    *m_lightBuffer, m_packedLights.data() + m_dirtyLightMin,
                    spanBytes, lightOffset,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
            if (!m_spatialLightGridMode && !m_packedLightTree.empty()) {
                m_services.transfer->uploadBuffer(
                    *m_lightTreeBuffer, m_packedLightTree.data(),
                    m_packedLightTree.size() * sizeof(LightTreeNodeGPU), 0,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
            m_dirtyLightMin = UINT32_MAX;
            m_dirtyLightMax = 0u;
            m_allLightsDirty = false;
            m_lightsDirty = false;
        }
        if (needInstUpload) {
            if (m_allInstancesDirty || m_dirtyInstanceMin > m_dirtyInstanceMax ||
                m_dirtyInstanceMax >= m_gpuInstances.size()) {
                m_services.transfer->uploadBuffer(
                    *m_instanceBuffer, m_gpuInstances.data(),
                    m_gpuInstances.size() * sizeof(InstanceGPU), 0,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            } else {
                const VkDeviceSize instOffset = static_cast<VkDeviceSize>(m_dirtyInstanceMin) * sizeof(InstanceGPU);
                const VkDeviceSize spanBytes =
                    static_cast<VkDeviceSize>(m_dirtyInstanceMax - m_dirtyInstanceMin + 1u) * sizeof(InstanceGPU);
                m_services.transfer->uploadBuffer(
                    *m_instanceBuffer, m_gpuInstances.data() + m_dirtyInstanceMin,
                    spanBytes, instOffset,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
            }
            m_dirtyInstanceMin = UINT32_MAX;
            m_dirtyInstanceMax = 0u;
            m_allInstancesDirty = false;
            m_instancesDirty = false;
        }
        const uint64_t ticket = m_services.transfer->submitBatch();
        if (m_services.transfer->isTransferOnlyQueue() ||
            m_services.transfer->getQueueFamily() != m_services.graphicsQueueFamily) {
            m_services.transfer->wait(ticket);
        }
    } else {
        m_materialsDirty = false;
        m_lightsDirty = false;
        m_dirtyLightMin = UINT32_MAX;
        m_dirtyLightMax = 0u;
        m_allLightsDirty = false;
        m_instancesDirty = false;
        m_dirtyInstanceMin = UINT32_MAX;
        m_dirtyInstanceMax = 0u;
        m_allInstancesDirty = false;
    }

    return descriptorsDirty;
}

void DynamicSceneRegistry::recordTlasUpdate(
    VkCommandBuffer cmd,
    uint32_t frameSlot,
    uint64_t currentTimeline,
    const GpuLodCutParams* lodCut)
{
    if (m_tlasUpdate) {
        if (m_tlasUpdate->getInstanceCount() > 0u) {
            m_tlasUpdate->ensureTlasMatchesCapacity(m_services.asManager, m_tlas, m_services.deletionQueue, currentTimeline);
            if (m_tlas && (m_tlasUpdate->needsGpuUpdate() || (lodCut && lodCut->enableGpuLodCut))) {
                const bool updateMode = !m_tlasUpdate->requiresFullTlasRebuild();
                m_tlasUpdate->recordGpuTlasUpdate(cmd, frameSlot, m_services.asManager, m_tlas.get(), updateMode, lodCut);
            }
        }
        if (m_proxyTlasUpdate && m_proxyTlasUpdate->getInstanceCount() > 0u) {
            m_proxyTlasUpdate->ensureTlasMatchesCapacity(m_services.asManager, m_proxyTlas, m_services.deletionQueue, currentTimeline);
            if (m_proxyTlas && (m_proxyTlasUpdate->needsGpuUpdate() || (lodCut && lodCut->enableGpuLodCut))) {
                GpuLodCutParams proxyCut{};
                const GpuLodCutParams* proxyCutPtr = nullptr;
                if (lodCut) {
                    proxyCut = *lodCut;
                    // Proxy TLAS serves bounce >= 1 GI and sun shadow rays in all directions:
                    // never frustum-cull behind camera and never rebuild on pure camera rotation.
                    proxyCut.frustumCullCos = -2.0f;
                    proxyCut.rotationDeadbandCos = -2.0f;
                    proxyCutPtr = &proxyCut;
                }
                const bool proxyUpdateMode = !m_proxyTlasUpdate->requiresFullTlasRebuild();
                m_proxyTlasUpdate->recordGpuTlasUpdate(cmd, frameSlot, m_services.asManager, m_proxyTlas.get(), proxyUpdateMode, proxyCutPtr);
            }
        }
        if (m_dynamicTlasUpdate && m_dynamicTlasUpdate->getInstanceCount() > 0u) {
            m_dynamicTlasUpdate->ensureTlasMatchesCapacity(m_services.asManager, m_dynamicTlas, m_services.deletionQueue, currentTimeline);
            if (m_dynamicTlas && (m_dynamicTlasUpdate->needsGpuUpdate() || (lodCut && lodCut->enableGpuLodCut))) {
                const bool dynUpdateMode = !m_dynamicTlasUpdate->requiresFullTlasRebuild();
                m_dynamicTlasUpdate->recordGpuTlasUpdate(cmd, frameSlot, m_services.asManager, m_dynamicTlas.get(), dynUpdateMode, lodCut);
            }
        }
        return;
    }

    if (!m_fallbackTlasDirty) {
        return;
    }

    std::vector<ASInstanceInput> activeInputs;
    activeInputs.reserve(m_instances.aliveCount());
    m_instances.forEachAlive([&](InstanceHandle /*h*/, const DynamicInstanceRecord& rec) {
        if (rec.tlasSlot < m_fallbackTlasInputs.size() && m_fallbackTlasInputs[rec.tlasSlot].mask != 0u) {
            activeInputs.push_back(m_fallbackTlasInputs[rec.tlasSlot]);
        }
    });

    if (activeInputs.empty()) {
        if (m_tlas) {
            if (m_services.deletionQueue) {
                m_services.deletionQueue->defer(currentTimeline, std::move(m_tlas));
            } else {
                m_tlas.reset();
            }
        }
        m_fallbackTlasDirty = false;
        return;
    }

    auto newTlas = m_services.asManager->buildTLAS(activeInputs);
    if (m_tlas) {
        if (m_services.deletionQueue) {
            m_services.deletionQueue->defer(currentTimeline, std::move(m_tlas));
        } else {
            m_tlas.reset();
        }
    }
    m_tlas = std::move(newTlas);
    m_fallbackTlasDirty = false;
}

VkDeviceAddress DynamicSceneRegistry::getMeshShadeTriangleAddress(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->cachedShadeTriAddress : 0;
}

VkDeviceAddress DynamicSceneRegistry::getMeshBlasAddress(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->cachedBlasAddress : 0;
}

VkDeviceAddress DynamicSceneRegistry::getMeshVertexBufferAddress(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return (rec && rec->vertexBuffer) ? rec->vertexBuffer->getDeviceAddress(m_services.device) : 0;
}

VkDeviceAddress DynamicSceneRegistry::getMeshIndexBufferAddress(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return (rec && rec->indexBuffer) ? rec->indexBuffer->getDeviceAddress(m_services.device) : 0;
}

AccelerationStructure* DynamicSceneRegistry::getMeshBlas(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->blas.get() : nullptr;
}

uint32_t DynamicSceneRegistry::getMeshVertexCount(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->vertexCount : 0u;
}

uint32_t DynamicSceneRegistry::getMeshTriangleCount(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->triangleCount : 0u;
}

bool DynamicSceneRegistry::isMeshOpaque(MeshHandle h) const noexcept {
    const auto* rec = m_meshes.get(h);
    return rec ? rec->isOpaque : true;
}

uint32_t DynamicSceneRegistry::getInstanceTlasSlot(InstanceHandle h) const noexcept {
    const auto* rec = m_instances.get(h);
    return rec ? rec->tlasSlot : UINT32_MAX;
}

uint32_t DynamicSceneRegistry::getInstanceProxyTlasSlot(InstanceHandle h) const noexcept {
    const auto* rec = m_instances.get(h);
    return rec ? rec->proxyTlasSlot : UINT32_MAX;
}

uint32_t DynamicSceneRegistry::getProxyTlasInstanceCount() const noexcept {
    return m_proxyTlasUpdate ? m_proxyTlasUpdate->getInstanceCount() : 0u;
}

uint32_t DynamicSceneRegistry::getInstanceDynamicTlasSlot(InstanceHandle h) const noexcept {
    const auto* rec = m_instances.get(h);
    return rec ? rec->dynamicTlasSlot : UINT32_MAX;
}

uint32_t DynamicSceneRegistry::getDynamicTlasInstanceCount() const noexcept {
    return m_dynamicTlasUpdate ? m_dynamicTlasUpdate->getInstanceCount() : 0u;
}

bool DynamicSceneRegistry::ensureStorageBufferCapacity(
    std::unique_ptr<Buffer>& buf,
    VkDeviceSize requiredBytes,
    uint64_t retireTimeline,
    bool& outReallocated)
{
    const VkDeviceSize alignedReq = std::max<VkDeviceSize>(256ull, requiredBytes);
    if (buf && buf->getSize() >= alignedReq) {
        return false;
    }

    const VkDeviceSize newBytes = buf ? std::max<VkDeviceSize>(alignedReq, buf->getSize() * 2u) : alignedReq;
    deferBufferRetirement(std::move(buf), retireTimeline);
    buf = std::make_unique<Buffer>(
        m_services.allocator, newBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
    );
    outReallocated = true;
    return true;
}

void DynamicSceneRegistry::deferBufferRetirement(std::unique_ptr<Buffer> buf, uint64_t retireTimeline) {
    if (!buf) {
        return;
    }
    if (m_services.deletionQueue) {
        m_services.deletionQueue->defer(retireTimeline, std::move(buf));
    } else {
        buf.reset();
    }
}

void DynamicSceneRegistry::deferTextureRetirement(std::unique_ptr<Texture> tex, uint64_t retireTimeline) {
    if (!tex) {
        return;
    }
    if (m_services.deletionQueue) {
        m_services.deletionQueue->defer(retireTimeline, std::move(tex));
    } else {
        tex.reset();
    }
}

glm::mat4 DynamicSceneRegistry::computeRelativeTransform(const glm::dmat4& worldTransform) const noexcept {
    glm::dmat4 rel = worldTransform;
    rel[3][0] -= m_worldOrigin.x;
    rel[3][1] -= m_worldOrigin.y;
    rel[3][2] -= m_worldOrigin.z;
    return glm::mat4(rel);
}

void DynamicSceneRegistry::propagateBlasAddressUpdates() {
    std::vector<uint32_t> changedMeshes;
    m_meshes.forEachAlive([&](MeshHandle handle, DynamicMeshRecord& rec) {
        if (rec.blas) {
            const VkDeviceAddress addr = rec.blas->getDeviceAddress();
            if (addr != 0 && addr != rec.cachedBlasAddress) {
                rec.cachedBlasAddress = addr;
                if (rec.residency == ResidencyState::Resident) {
                    setMeshVramBytes(rec, computeMeshVramBytes(m_services.allocator, rec));
                    changedMeshes.push_back(handle.index);
                }
            }
        }
    });

    if (changedMeshes.empty()) {
        return;
    }

    for (uint32_t meshIdx : changedMeshes) {
        if (meshIdx >= m_meshInstances.size()) {
            continue;
        }
        for (InstanceHandle ih : m_meshInstances[meshIdx]) {
            DynamicInstanceRecord* instRecPtr = m_instances.get(ih);
            if (!instRecPtr || instRecPtr->mesh.index != meshIdx) {
                continue;
            }
            DynamicInstanceRecord& instRec = *instRecPtr;
            const DynamicMeshRecord* mRec = m_meshes.get(instRec.mesh);
            if (!mRec || mRec->cachedBlasAddress == 0 || mRec->residency != ResidencyState::Resident) {
                continue;
            }
            if (instRec.tlasSlot != UINT32_MAX) {
                if (m_tlasUpdate) {
                    m_tlasUpdate->setInstanceBlasAddress(instRec.tlasSlot, mRec->cachedBlasAddress);
                } else if (instRec.tlasSlot < m_fallbackTlasInputs.size()) {
                    m_fallbackTlasInputs[instRec.tlasSlot].blasAddress = mRec->cachedBlasAddress;
                    m_fallbackTlasDirty = true;
                }
            }
            if (instRec.proxyTlasSlot != UINT32_MAX && m_proxyTlasUpdate) {
                m_proxyTlasUpdate->setInstanceBlasAddress(instRec.proxyTlasSlot, mRec->cachedBlasAddress);
            }
            if (instRec.dynamicTlasSlot != UINT32_MAX && m_dynamicTlasUpdate) {
                m_dynamicTlasUpdate->setInstanceBlasAddress(instRec.dynamicTlasSlot, mRec->cachedBlasAddress);
            }
        }
    }
}

void DynamicSceneRegistry::finalizeTexturePromotion(TextureHandle handle, DynamicTextureRecord& rec, uint64_t currentTimeline) {
    const bool wasUpgrade = rec.isUpgrade;
    if (rec.pendingTexture) {
        if (rec.texture) {
            if (wasUpgrade && !rec.lowResFallback) {
                rec.lowResFallback = std::move(rec.texture);
            } else {
                deferTextureRetirement(std::move(rec.texture), currentTimeline);
            }
        }
        rec.texture = std::move(rec.pendingTexture);
    }
    if (!rec.texture) {
        return;
    }

    rec.descriptorInfo = rec.texture->getDescriptorInfo();
    rec.residency = ResidencyState::Resident;
    rec.isUpgrade = false;
    rec.isHighResResident = wasUpgrade;
    rec.lastUsedFrame = std::max(rec.lastUsedFrame, currentTimeline);
    setTextureVramBytes(rec, computeTextureVramBytes(m_services.allocator, rec));

    const uint32_t promoMips = (rec.texture && rec.texture->getImageObj()) ? rec.texture->getImageObj()->getMipLevels() : 1u;
    const uint8_t promoMaxMip = (promoMips > 0u) ? static_cast<uint8_t>(std::min<uint32_t>(promoMips - 1u, 255u)) : 0u;
    if (handle.index < m_bindlessTexInfos.size()) {
        m_bindlessTexInfos[handle.index] = rec.descriptorInfo;
        m_bindlessTexMaxMips[handle.index] = promoMaxMip;
    }
    pushTextureSlotToPipelines(handle.index, rec.descriptorInfo, promoMaxMip);
    m_streamingStats.texturesPromotedTotal++;
}

void DynamicSceneRegistry::enforceVramBudget(uint64_t currentTimeline) {
    const VkDeviceSize softCap = m_budget.softVramBudgetBytes;
    const VkDeviceSize hardCap = (m_budget.hardVramBudgetBytes > 0ull) ? m_budget.hardVramBudgetBytes : softCap;
    if (softCap == 0ull || getTrackedStreamingVramBytes() <= hardCap) {
        return;
    }

    // Pass 1: Non-destructive texture mip-demotion (drop hi-res mips back to low-res tail)
    struct DemoteCandidate {
        TextureHandle tex{};
        uint64_t lastUsedFrame = 0u;
        uint32_t priority = 0u;
    };
    std::vector<DemoteCandidate> demoteCandidates;
    m_textures.forEachAlive([&](TextureHandle h, const DynamicTextureRecord& rec) {
        if (rec.residency == ResidencyState::Resident &&
            rec.isHighResResident &&
            rec.lowResFallback &&
            rec.evictable &&
            !rec.pinned) {
            demoteCandidates.push_back({ h, rec.lastUsedFrame, rec.priority });
        }
    });

    std::sort(demoteCandidates.begin(), demoteCandidates.end(), [](const DemoteCandidate& a, const DemoteCandidate& b) {
        if (a.lastUsedFrame != b.lastUsedFrame) {
            return a.lastUsedFrame < b.lastUsedFrame;
        }
        return a.priority < b.priority;
    });

    for (const auto& dc : demoteCandidates) {
        if (getTrackedStreamingVramBytes() <= softCap) {
            break;
        }
        (void)demoteTextureToLowRes(dc.tex, currentTimeline);
    }

    if (getTrackedStreamingVramBytes() <= softCap) {
        return;
    }

    // Pass 2: LRU eviction of unreferenced meshes and remaining evictable textures
    struct EvictCandidate {
        bool isMesh = false;
        MeshHandle mesh{};
        TextureHandle tex{};
        uint64_t lastUsedFrame = 0u;
        uint32_t priority = 0u;
    };
    std::vector<EvictCandidate> candidates;

    m_meshes.forEachAlive([&](MeshHandle h, const DynamicMeshRecord& rec) {
        if (rec.residency == ResidencyState::Resident &&
            rec.evictable && !rec.pinned && rec.instanceRefCount == 0u && rec.vramBytes > 0ull) {
            candidates.push_back({ true, h, TextureHandle{}, rec.lastUsedFrame, rec.priority });
        }
    });
    m_textures.forEachAlive([&](TextureHandle h, const DynamicTextureRecord& rec) {
        if (rec.residency == ResidencyState::Resident &&
            rec.evictable && !rec.pinned && rec.materialRefCount == 0u && rec.vramBytes > 0ull) {
            candidates.push_back({ false, MeshHandle{}, h, rec.lastUsedFrame, rec.priority });
        }
    });

    std::sort(candidates.begin(), candidates.end(), [](const EvictCandidate& a, const EvictCandidate& b) {
        if (a.lastUsedFrame != b.lastUsedFrame) {
            return a.lastUsedFrame < b.lastUsedFrame;
        }
        return a.priority < b.priority;
    });

    for (const auto& c : candidates) {
        if (getTrackedStreamingVramBytes() <= softCap) {
            break;
        }
        if (c.isMesh) {
            if (destroyMesh(c.mesh, currentTimeline)) {
                m_streamingStats.meshesEvictedTotal++;
            }
        } else {
            if (destroyTexture(c.tex, currentTimeline)) {
                m_streamingStats.texturesEvictedTotal++;
            }
        }
    }
}

void DynamicSceneRegistry::updateStreamingStats() {
    m_streamingStats.meshesQueued = 0u;
    m_streamingStats.meshesInFlight = 0u;
    m_streamingStats.meshesResident = 0u;
    m_meshes.forEachAlive([&](MeshHandle /*h*/, const DynamicMeshRecord& rec) {
        if (rec.residency == ResidencyState::Queued) {
            m_streamingStats.meshesQueued++;
        } else if (rec.residency == ResidencyState::StagingDma || rec.residency == ResidencyState::BuildingBlas) {
            m_streamingStats.meshesInFlight++;
        } else if (rec.residency == ResidencyState::Resident) {
            m_streamingStats.meshesResident++;
        }
    });

    m_streamingStats.texturesQueued = 0u;
    m_streamingStats.texturesInFlight = 0u;
    m_streamingStats.texturesResident = 0u;
    m_textures.forEachAlive([&](TextureHandle /*h*/, const DynamicTextureRecord& rec) {
        if (rec.residency == ResidencyState::Queued) {
            m_streamingStats.texturesQueued++;
        } else if (rec.residency == ResidencyState::StagingDma) {
            m_streamingStats.texturesInFlight++;
        } else if (rec.residency == ResidencyState::Resident) {
            m_streamingStats.texturesResident++;
        }
    });

    m_streamingStats.pendingImageAcquires = static_cast<uint32_t>(m_pendingImageAcquires.size());
    m_streamingStats.trackedMeshVramBytes = m_trackedMeshVramBytes;
    m_streamingStats.trackedTextureVramBytes = m_trackedTextureVramBytes;
    m_streamingStats.trackedTotalVramBytes = m_trackedMeshVramBytes + m_trackedTextureVramBytes;
}

void DynamicSceneRegistry::setMeshVramBytes(DynamicMeshRecord& rec, VkDeviceSize newBytes) noexcept {
    if (m_trackedMeshVramBytes >= rec.vramBytes) {
        m_trackedMeshVramBytes -= rec.vramBytes;
    } else {
        m_trackedMeshVramBytes = 0ull;
    }
    rec.vramBytes = newBytes;
    m_trackedMeshVramBytes += newBytes;
}

void DynamicSceneRegistry::setTextureVramBytes(DynamicTextureRecord& rec, VkDeviceSize newBytes) noexcept {
    if (m_trackedTextureVramBytes >= rec.vramBytes) {
        m_trackedTextureVramBytes -= rec.vramBytes;
    } else {
        m_trackedTextureVramBytes = 0ull;
    }
    rec.vramBytes = newBytes;
    m_trackedTextureVramBytes += newBytes;
}

void DynamicSceneRegistry::pushTextureSlotToPipelines(uint32_t slotIndex, const VkDescriptorImageInfo& info, uint8_t maxMip) {
    if (m_wavefront) {
        m_wavefront->updateSceneTextureSlot(slotIndex, info, -1, maxMip);
    }
    if (m_caustics) {
        m_caustics->updateSceneTextureSlot(slotIndex, info);
    }
}

void DynamicSceneRegistry::attachInstanceToMesh(MeshHandle mesh, InstanceHandle inst) {
    if (!mesh.isValid() || !inst.isValid()) {
        return;
    }
    if (mesh.index >= m_meshInstances.size()) {
        m_meshInstances.resize(static_cast<size_t>(mesh.index) + 1u);
    }
    auto& list = m_meshInstances[mesh.index];
    const uint32_t pos = static_cast<uint32_t>(list.size());
    list.push_back(inst);
    if (DynamicInstanceRecord* rec = m_instances.get(inst)) {
        rec->meshInstanceListIndex = pos;
    }
}

void DynamicSceneRegistry::detachInstanceFromMesh(MeshHandle mesh, InstanceHandle inst, uint32_t hintListIdx) noexcept {
    if (!mesh.isValid() || mesh.index >= m_meshInstances.size()) {
        return;
    }
    auto& list = m_meshInstances[mesh.index];
    size_t pos = list.size();
    if (hintListIdx < list.size() && list[hintListIdx] == inst) {
        pos = hintListIdx;
    } else {
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i] == inst) {
                pos = i;
                break;
            }
        }
    }
    if (pos < list.size()) {
        const size_t backIdx = list.size() - 1u;
        if (pos != backIdx) {
            const InstanceHandle swapped = list[backIdx];
            list[pos] = swapped;
            if (DynamicInstanceRecord* movedRec = m_instances.get(swapped)) {
                movedRec->meshInstanceListIndex = static_cast<uint32_t>(pos);
            }
        }
        list.pop_back();
    }
}

void DynamicSceneRegistry::markInstanceGpuSlotDirty(uint32_t instIndex) noexcept {
    m_dirtyInstanceMin = std::min(m_dirtyInstanceMin, instIndex);
    m_dirtyInstanceMax = std::max(m_dirtyInstanceMax, instIndex);
}

void DynamicSceneRegistry::refreshInstanceGpuSlot(uint32_t instIndex) {
    if (instIndex >= m_gpuInstances.size()) {
        return;
    }
    const auto& slot = m_instances.slots()[instIndex];
    if (!slot.occupied) {
        return;
    }
    const DynamicInstanceRecord& rec = slot.entry;
    const DynamicMeshRecord* meshRec = m_meshes.get(rec.mesh);
    if (!meshRec) {
        return;
    }

    InstanceGPU gpu{};
    gpu.firstTriangle = meshRec->firstTriangle;
    gpu.numOpaqueTriangles = meshRec->numOpaqueTriangles;
    gpu.materialOffset = m_materials.isAlive(rec.material) ? rec.material.index : rec.materialOffsetOverride;
    gpu.flags = rec.flags;
    gpu.transform = rec.transform;
    gpu.invTransform = rec.prevTransform;
    gpu.triangleBufferAddress = meshRec->cachedShadeTriAddress;
    gpu.meshId = rec.mesh.index;
    gpu.pad0 = 0u;

    m_gpuInstances[instIndex] = gpu;
    markInstanceGpuSlotDirty(instIndex);
    m_instancesDirty = true;
}

void DynamicSceneRegistry::rebuildPackedLights() {
    m_packedLights.clear();
    m_packedLightOwners.clear();
    m_packedLightTree.clear();
    m_lightTreeRebuildCount++;

    m_lights.forEachAlive([&](LightHandle h, DynamicLightRecord& rec) {
        rec.packedGpuIndex = static_cast<uint32_t>(m_packedLights.size());
        m_packedLights.push_back(rec.light);
        m_packedLightOwners.push_back(h);
    });

    if (!m_packedLights.empty()) {
        buildLightAliasTable(m_packedLights);
        buildLightTree(m_packedLights, m_packedLightTree);
        computeLightTreePaths(m_packedLightTree, m_packedLights);
    }
}

void DynamicSceneRegistry::attachInstanceToGroup(HierarchyGroupHandle group, InstanceHandle inst) {
    DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(group);
    DynamicInstanceRecord* instRec = m_instances.get(inst);
    if (!groupRec || !instRec) {
        return;
    }
    const uint32_t pos = static_cast<uint32_t>(groupRec->memberInstances.size());
    groupRec->memberInstances.push_back(inst);
    instRec->groupMemberListIndex = pos;
}

void DynamicSceneRegistry::detachInstanceFromGroup(HierarchyGroupHandle group,
                                                   InstanceHandle inst,
                                                   uint32_t hintListIdx) noexcept {
    DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(group);
    if (!groupRec) {
        return;
    }
    auto& list = groupRec->memberInstances;
    size_t pos = list.size();
    if (hintListIdx < list.size() && list[hintListIdx] == inst) {
        pos = hintListIdx;
    } else {
        for (size_t i = 0; i < list.size(); ++i) {
            if (list[i] == inst) {
                pos = i;
                break;
            }
        }
    }
    if (pos < list.size()) {
        const size_t backIdx = list.size() - 1u;
        if (pos != backIdx) {
            const InstanceHandle swapped = list[backIdx];
            list[pos] = swapped;
            if (DynamicInstanceRecord* movedRec = m_instances.get(swapped)) {
                movedRec->groupMemberListIndex = static_cast<uint32_t>(pos);
            }
        }
        list.pop_back();
    }
}

HierarchyGroupHandle DynamicSceneRegistry::createHierarchyGroup(const HierarchyGroupDesc& desc) {
    uint32_t depth = 0u;
    if (desc.parentGroup.isValid()) {
        const DynamicHierarchyGroupRecord* parentRec = m_hierarchyGroups.get(desc.parentGroup);
        if (!parentRec || parentRec->depth >= 1u) {
            return HierarchyGroupHandle{};
        }
        depth = parentRec->depth + 1u;
    }

    DynamicHierarchyGroupRecord rec{};
    rec.parentGroup = desc.parentGroup;
    rec.worldTransform = desc.worldTransform;
    rec.localBoundsCenter = desc.localBoundsCenter;
    rec.localBoundsRadius = desc.localBoundsRadius;
    rec.activityClass = desc.activityClass;
    rec.customGroupIndex = desc.customGroupIndex;
    rec.depth = depth;

    HierarchyGroupHandle handle = m_hierarchyGroups.emplace(std::move(rec));
    if (DynamicHierarchyGroupRecord* stored = m_hierarchyGroups.get(handle)) {
        stored->selfHandle = handle;
    }
    return handle;
}

bool DynamicSceneRegistry::updateHierarchyGroupWorldTransform(HierarchyGroupHandle group,
                                                              const glm::dmat4& worldTransform) {
    DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(group);
    if (!groupRec) {
        return false;
    }
    groupRec->worldTransform = worldTransform;
    for (const InstanceHandle member : groupRec->memberInstances) {
        if (DynamicInstanceRecord* instRec = m_instances.get(member)) {
            const glm::dmat4 newWorld = worldTransform * instRec->groupLocalTransform;
            applyInstanceWorldTransform(member, *instRec, newWorld, false);
        }
    }
    return true;
}

bool DynamicSceneRegistry::setHierarchyGroupActivityClass(HierarchyGroupHandle group, ActivityClass activity) {
    DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(group);
    if (!groupRec) {
        return false;
    }
    groupRec->activityClass = activity;
    for (const InstanceHandle member : groupRec->memberInstances) {
        setInstanceActivityClass(member, activity);
    }
    return true;
}

bool DynamicSceneRegistry::destroyHierarchyGroup(HierarchyGroupHandle group,
                                                 bool destroyMemberInstances,
                                                 uint64_t retireTimeline) {
    DynamicHierarchyGroupRecord* groupRec = m_hierarchyGroups.get(group);
    if (!groupRec) {
        return false;
    }

    const std::vector<InstanceHandle> membersCopy = groupRec->memberInstances;

    m_hierarchyGroups.forEachAlive([&](HierarchyGroupHandle /*childH*/, DynamicHierarchyGroupRecord& childRec) {
        if (childRec.parentGroup == group) {
            childRec.parentGroup = HierarchyGroupHandle{};
            childRec.depth = 0u;
        }
    });

    if (destroyMemberInstances) {
        for (const InstanceHandle member : membersCopy) {
            destroyInstance(member, retireTimeline);
        }
    } else {
        for (const InstanceHandle member : membersCopy) {
            if (DynamicInstanceRecord* instRec = m_instances.get(member)) {
                instRec->hierarchyGroup = HierarchyGroupHandle{};
                instRec->groupMemberListIndex = UINT32_MAX;
                instRec->groupLocalTransform = glm::dmat4(1.0);
            }
        }
    }

    return m_hierarchyGroups.release(group);
}

const std::vector<InstanceHandle>* DynamicSceneRegistry::getHierarchyGroupMembers(HierarchyGroupHandle h) const noexcept {
    const DynamicHierarchyGroupRecord* rec = m_hierarchyGroups.get(h);
    return rec ? &rec->memberInstances : nullptr;
}

uint32_t DynamicSceneRegistry::getHierarchyGroupDepth(HierarchyGroupHandle h) const noexcept {
    const DynamicHierarchyGroupRecord* rec = m_hierarchyGroups.get(h);
    return rec ? rec->depth : 0u;
}

bool DynamicSceneRegistry::setInstanceActivityClass(InstanceHandle inst, ActivityClass activity) {
    DynamicInstanceRecord* rec = m_instances.get(inst);
    if (!rec) {
        return false;
    }
    if (rec->activityClass == activity) {
        return true;
    }
    if (activity == ActivityClass::ActiveDynamic) {
        m_activeDynamicInstanceCount++;
    } else if (m_activeDynamicInstanceCount > 0u) {
        m_activeDynamicInstanceCount--;
    }
    rec->activityClass = activity;

    const bool inDetail = (rec->domain == BvhDomain::DetailOnly || rec->domain == BvhDomain::Both);
    if (inDetail && m_dynamicTlasUpdate) {
        const DynamicMeshRecord* meshRec = m_meshes.get(rec->mesh);
        const bool meshReady = meshRec && (meshRec->residency == ResidencyState::Resident) &&
                               meshRec->blas && meshRec->shadeTriangleBuffer;
        ASInstanceInput asIn{};
        asIn.blasAddress = meshReady ? meshRec->cachedBlasAddress : 0ull;
        asIn.transform = rec->transform;
        asIn.customIndex = inst.index;
        asIn.mask = rec->visibilityMask;
        asIn.hitGroupId = rec->hitGroupId;
        asIn.flags = rec->geometryFlags;

        if (activity == ActivityClass::ActiveDynamic) {
            if (rec->tlasSlot != UINT32_MAX) {
                if (m_tlasUpdate) {
                    m_tlasUpdate->removeInstance(rec->tlasSlot);
                } else if (rec->tlasSlot < m_fallbackTlasInputs.size()) {
                    m_fallbackTlasInputs[rec->tlasSlot].mask = 0u;
                    m_freeFallbackTlasSlots.push_back(rec->tlasSlot);
                    m_fallbackTlasDirty = true;
                }
                rec->tlasSlot = UINT32_MAX;
            }
            if (rec->dynamicTlasSlot == UINT32_MAX) {
                rec->dynamicTlasSlot = m_dynamicTlasUpdate->addInstance(
                    asIn, m_services.asManager, m_services.deletionQueue, m_lastTickFrame + 1ull);
                m_dynamicTlasUpdate->setInstanceClusterLodMeta(rec->dynamicTlasSlot, rec->clusterLodMeta);
            }
        } else {
            if (rec->dynamicTlasSlot != UINT32_MAX) {
                m_dynamicTlasUpdate->removeInstance(rec->dynamicTlasSlot);
                rec->dynamicTlasSlot = UINT32_MAX;
            }
            if (rec->tlasSlot == UINT32_MAX) {
                if (m_tlasUpdate) {
                    rec->tlasSlot = m_tlasUpdate->addInstance(
                        asIn, m_services.asManager, m_services.deletionQueue, m_lastTickFrame + 1ull);
                    m_tlasUpdate->setInstanceClusterLodMeta(rec->tlasSlot, rec->clusterLodMeta);
                } else {
                    if (!m_freeFallbackTlasSlots.empty()) {
                        rec->tlasSlot = m_freeFallbackTlasSlots.back();
                        m_freeFallbackTlasSlots.pop_back();
                        m_fallbackTlasInputs[rec->tlasSlot] = asIn;
                    } else {
                        rec->tlasSlot = static_cast<uint32_t>(m_fallbackTlasInputs.size());
                        m_fallbackTlasInputs.push_back(asIn);
                    }
                    m_fallbackTlasDirty = true;
                }
            }
        }
    }
    return true;
}

ActivityClass DynamicSceneRegistry::getInstanceActivityClass(InstanceHandle inst) const noexcept {
    const DynamicInstanceRecord* rec = m_instances.get(inst);
    return rec ? rec->activityClass : ActivityClass::QuasiStatic;
}

HierarchyGroupHandle DynamicSceneRegistry::getInstanceHierarchyGroup(InstanceHandle inst) const noexcept {
    const DynamicInstanceRecord* rec = m_instances.get(inst);
    return rec ? rec->hierarchyGroup : HierarchyGroupHandle{};
}

bool DynamicSceneRegistry::validateLeafOnlyMaskInvariant(std::string* outReason) const {
    bool ok = true;
    auto fail = [&](const std::string& msg) {
        if (outReason && ok) {
            *outReason = msg;
        }
        ok = false;
    };

    m_hierarchyGroups.forEachAlive([&](HierarchyGroupHandle h, const DynamicHierarchyGroupRecord& g) {
        if (!ok) return;
        if (g.selfHandle != h) {
            fail("HierarchyGroup selfHandle mismatch");
            return;
        }
        if (g.depth > 1u) {
            fail("HierarchyGroup depth exceeds 2-level MDLAS limit (depth=" + std::to_string(g.depth) + ")");
            return;
        }
        if (g.parentGroup.isValid()) {
            const DynamicHierarchyGroupRecord* p = m_hierarchyGroups.get(g.parentGroup);
            if (!p) {
                fail("HierarchyGroup references dead parentGroup");
                return;
            }
            if (p->depth + 1u != g.depth) {
                fail("HierarchyGroup depth does not match parent->depth + 1");
                return;
            }
        }
        for (size_t i = 0; i < g.memberInstances.size(); ++i) {
            const DynamicInstanceRecord* m = m_instances.get(g.memberInstances[i]);
            if (!m) {
                fail("HierarchyGroup memberInstances contains dead instance");
                return;
            }
            if (m->hierarchyGroup != h || m->groupMemberListIndex != static_cast<uint32_t>(i)) {
                fail("HierarchyGroup member backlink mismatch");
                return;
            }
        }
    });
    if (!ok) {
        return false;
    }

    uint32_t dynamicCount = 0u;
    m_instances.forEachAlive([&](InstanceHandle /*h*/, const DynamicInstanceRecord& inst) {
        if (!ok) return;
        if (inst.desiredVisibilityMask > 0xFFu || inst.visibilityMask > 0xFFu) {
            fail("Leaf instance visibilityMask exceeds 8-bit hardware range");
            return;
        }
        if (inst.hierarchyGroup.isValid() && !m_hierarchyGroups.isAlive(inst.hierarchyGroup)) {
            fail("Leaf instance references dead HierarchyGroup");
            return;
        }
        if (inst.activityClass == ActivityClass::ActiveDynamic) {
            dynamicCount++;
        }
    });
    if (!ok) {
        return false;
    }
    if (dynamicCount != m_activeDynamicInstanceCount) {
        fail("m_activeDynamicInstanceCount mismatch");
        return false;
    }
    return true;
}

} // namespace pathways
