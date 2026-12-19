#include "rt/TetCageRuntimePipeline.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

// Include the shared GLSL/C++ ABI structs
#include "../../shaders/compute/tet_cage_shared.glsl"

namespace pathways {

namespace {

constexpr uint32_t kInstanceGpuStrideBytes = 160u; // sizeof(InstanceGPU)

} // namespace

TetCageRuntimePipeline::TetCageRuntimePipeline(
    VkDevice device,
    VmaAllocator allocator,
    DynamicSceneRegistry* registry,
    bool hasSubgroupSizeControl,
    VkPipelineCache pipelineCache)
    : m_device(device),
      m_allocator(allocator),
      m_registry(registry),
      m_hasSubgroupSizeControl(hasSubgroupSizeControl),
      m_pipelineCache(pipelineCache) {
    loadAsProcAddrs();
}

TetCageRuntimePipeline::~TetCageRuntimePipeline() {
    destroyResources();
}

void TetCageRuntimePipeline::loadAsProcAddrs() {
    pfn_vkGetAccelerationStructureBuildSizesKHR =
        reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            vkGetDeviceProcAddr(m_device, "vkGetAccelerationStructureBuildSizesKHR"));
    pfn_vkCreateAccelerationStructureKHR =
        reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
            vkGetDeviceProcAddr(m_device, "vkCreateAccelerationStructureKHR"));
    pfn_vkDestroyAccelerationStructureKHR =
        reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
            vkGetDeviceProcAddr(m_device, "vkDestroyAccelerationStructureKHR"));
    pfn_vkCmdBuildAccelerationStructuresKHR =
        reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
            vkGetDeviceProcAddr(m_device, "vkCmdBuildAccelerationStructuresKHR"));
}

void TetCageRuntimePipeline::destroyResources() {
    if (m_tlas != VK_NULL_HANDLE && pfn_vkDestroyAccelerationStructureKHR) {
        pfn_vkDestroyAccelerationStructureKHR(m_device, m_tlas, nullptr);
        m_tlas = VK_NULL_HANDLE;
    }
    m_tlasBuffer.reset();
    m_tlasScratchBuffer.reset();
    m_tlasCapacity = 0u;

    m_instancesBuffer.reset();
    m_tetsBuffer.reset();
    m_tlasInstancesBuffer.reset();
    m_countersBuffer.reset();
    m_dummyInstanceGpuBuffer.reset();

    if (m_deformPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_device, m_deformPipeline, nullptr);
        m_deformPipeline = VK_NULL_HANDLE;
    }
    if (m_emitPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(m_device, m_emitPipeline, nullptr);
        m_emitPipeline = VK_NULL_HANDLE;
    }
    if (m_deformPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_device, m_deformPipelineLayout, nullptr);
        m_deformPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_emitPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_device, m_emitPipelineLayout, nullptr);
        m_emitPipelineLayout = VK_NULL_HANDLE;
    }
    if (m_deformDescLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_device, m_deformDescLayout, nullptr);
        m_deformDescLayout = VK_NULL_HANDLE;
    }
    if (m_emitDescLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(m_device, m_emitDescLayout, nullptr);
        m_emitDescLayout = VK_NULL_HANDLE;
    }
    if (m_descPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
        m_descPool = VK_NULL_HANDLE;
    }
    m_deformDescSet = VK_NULL_HANDLE;
    m_emitDescSet = VK_NULL_HANDLE;
    m_allocated = false;
}

VkShaderModule TetCageRuntimePipeline::createShaderModule(const std::vector<char>& code) const {
    if (code.empty()) {
        throw std::runtime_error("TetCageRuntimePipeline: empty SPIR-V shader code");
    }
    VkShaderModuleCreateInfo info{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &info, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create shader module");
    }
    return mod;
}

VkPipeline TetCageRuntimePipeline::createComputePipeline(VkShaderModule mod, VkPipelineLayout layout) const {
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subSizeInfo{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO
    };
    subSizeInfo.requiredSubgroupSize = 32u;

    VkPipelineShaderStageCreateInfo stageInfo{ VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = mod;
    stageInfo.pName = "main";
    if (m_hasSubgroupSizeControl) {
        stageInfo.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
        stageInfo.pNext = &subSizeInfo;
    }

    VkComputePipelineCreateInfo pipeInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = layout;
    VkPipeline pipeline = VK_NULL_HANDLE;
    if (vkCreateComputePipelines(m_device, m_pipelineCache, 1u, &pipeInfo, nullptr, &pipeline) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create compute pipeline");
    }
    return pipeline;
}

void TetCageRuntimePipeline::createPipelines(
    const std::vector<char>& deformSpv,
    const std::vector<char>& emitSpv)
{
    // Pass 1 descriptor layout: instances(0), tets(1), windCells(2), windParamsUBO(3)
    const std::array<VkDescriptorSetLayoutBinding, 4> deformBindings = {{
        { 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    }};
    VkDescriptorSetLayoutCreateInfo dslDeform{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslDeform.bindingCount = static_cast<uint32_t>(deformBindings.size());
    dslDeform.pBindings = deformBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslDeform, nullptr, &m_deformDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create deform descriptor set layout");
    }

    // Pass 2 descriptor layout: tets(0), outTlasInstances(1), outInstanceGpu(2), counters(3)
    const std::array<VkDescriptorSetLayoutBinding, 4> emitBindings = {{
        { 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 2u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
        { 3u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr },
    }};
    VkDescriptorSetLayoutCreateInfo dslEmit{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslEmit.bindingCount = static_cast<uint32_t>(emitBindings.size());
    dslEmit.pBindings = emitBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslEmit, nullptr, &m_emitDescLayout) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create emit descriptor set layout");
    }

    const std::array<VkDescriptorPoolSize, 2> poolSizes = {{
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 8u },
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2u },
    }};
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 2u;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create descriptor pool");
    }

    const std::array<VkDescriptorSetLayout, 2> layouts = { m_deformDescLayout, m_emitDescLayout };
    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 2u;
    allocInfo.pSetLayouts = layouts.data();
    std::array<VkDescriptorSet, 2> sets{};
    if (vkAllocateDescriptorSets(m_device, &allocInfo, sets.data()) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to allocate descriptor sets");
    }
    m_deformDescSet = sets[0];
    m_emitDescSet = sets[1];

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0u;
    pcRange.size = sizeof(TetCageDeformPushConstants);

    VkPipelineLayoutCreateInfo plDeform{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plDeform.setLayoutCount = 1u;
    plDeform.pSetLayouts = &m_deformDescLayout;
    plDeform.pushConstantRangeCount = 1u;
    plDeform.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plDeform, nullptr, &m_deformPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create deform pipeline layout");
    }

    VkPipelineLayoutCreateInfo plEmit{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plEmit.setLayoutCount = 1u;
    plEmit.pSetLayouts = &m_emitDescLayout;
    plEmit.pushConstantRangeCount = 1u;
    plEmit.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plEmit, nullptr, &m_emitPipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("TetCageRuntimePipeline: failed to create emit pipeline layout");
    }

    VkShaderModule deformMod = createShaderModule(deformSpv);
    VkShaderModule emitMod = createShaderModule(emitSpv);
    try {
        m_deformPipeline = createComputePipeline(deformMod, m_deformPipelineLayout);
        m_emitPipeline = createComputePipeline(emitMod, m_emitPipelineLayout);
    } catch (...) {
        vkDestroyShaderModule(m_device, deformMod, nullptr);
        vkDestroyShaderModule(m_device, emitMod, nullptr);
        throw;
    }
    vkDestroyShaderModule(m_device, deformMod, nullptr);
    vkDestroyShaderModule(m_device, emitMod, nullptr);
}

uint32_t TetCageRuntimePipeline::registerAsset(const TetCageAsset& asset, MaterialHandle material) {
    RegisteredAsset reg{};
    reg.gridDimX = asset.gridDimX;
    reg.gridDimZ = asset.gridDimZ;
    reg.radius = std::max(0.25f, 0.5f * glm::length(asset.boundsMax - asset.boundsMin));
    reg.material = material;
    reg.tets.reserve(asset.tets.size());

    for (const auto& tet : asset.tets) {
        if (tet.indices.empty() || tet.positions.empty()) {
            continue;
        }
        RegisteredTetMeta meta{};
        meta.v0Rest = tet.restVertices[0];
        meta.invRestBasis = tet.invRestBasis;
        meta.restDet = tet.restDet;
        meta.centroid = tet.centroid;

        if (m_registry) {
            MeshDesc desc{};
            desc.positions = tet.positions;
            desc.indices = tet.indices;
            desc.blasPolicy = BLASBuildPolicy::StaticCompacted;
            desc.isOpaque = true;

            const size_t triCount = tet.indices.size() / 3;
            desc.triangles.resize(triCount);
            auto makeVertex = [&](uint32_t idx) -> Vertex {
                Vertex v{};
                v.position = glm::vec4(glm::vec3(tet.positions[idx]), tet.uvs[idx].x);
                v.normal = glm::vec4(tet.normals[idx], tet.uvs[idx].y);
                v.tangent = tet.tangents[idx];
                return v;
            };
            for (size_t i = 0; i < triCount; ++i) {
                TriangleGPU& t = desc.triangles[i];
                t.v0 = makeVertex(tet.indices[i * 3 + 0]);
                t.v1 = makeVertex(tet.indices[i * 3 + 1]);
                t.v2 = makeVertex(tet.indices[i * 3 + 2]);
                t.materialId = (i < tet.materialIndices.size()) ? tet.materialIndices[i] : 0u;
            }
            meta.meshHandle = m_registry->createMesh(desc);
            meta.blasAddress = m_registry->getMeshBlasAddress(meta.meshHandle);
        }
        reg.tets.push_back(meta);
    }

    const uint32_t assetId = static_cast<uint32_t>(m_assets.size());
    m_assets.push_back(std::move(reg));
    return assetId;
}

uint32_t TetCageRuntimePipeline::spawnInstance(
    uint32_t assetId,
    const glm::mat4& worldTransform,
    const TetCageInstanceParams& params)
{
    if (assetId >= m_assets.size()) {
        throw std::out_of_range("TetCageRuntimePipeline::spawnInstance: invalid assetId");
    }
    const RegisteredAsset& asset = m_assets[assetId];
    const uint32_t instanceId = m_instanceCount++;
    const uint32_t firstTet = m_tetCount;
    const uint32_t numTets = static_cast<uint32_t>(asset.tets.size());

    TetCageInstanceGPU gpuInst{};
    gpuInst.worldTransform = worldTransform;
    gpuInst.worldPosAndScale = glm::vec4(glm::vec3(worldTransform[3]), asset.radius);
    gpuInst.firstTetIndex = firstTet;
    gpuInst.tetCount = numTets;
    gpuInst.gridDimX = asset.gridDimX;
    gpuInst.gridDimZ = asset.gridDimZ;
    gpuInst.stiffness = params.stiffness;
    gpuInst.swayDampLowPx = params.swayDampLowPx;
    gpuInst.swayDampHighPx = params.swayDampHighPx;
    gpuInst.minDetRatio = params.minDetRatio;

    const size_t oldInstSize = m_cpuInstances.size();
    m_cpuInstances.resize(oldInstSize + sizeof(TetCageInstanceGPU));
    std::memcpy(m_cpuInstances.data() + oldInstSize, &gpuInst, sizeof(TetCageInstanceGPU));

    for (const auto& tm : asset.tets) {
        uint32_t customIndex = m_tetCount;
        if (m_registry && tm.meshHandle.isValid()) {
            InstanceDesc idesc{};
            idesc.mesh = tm.meshHandle;
            idesc.material = asset.material;
            idesc.transform = worldTransform;
            idesc.activityClass = ActivityClass::ActiveDynamic;
            const InstanceHandle ih = m_registry->createInstance(idesc);
            customIndex = ih.index;
        }

        TetCageTetGPU gpuTet{};
        // Pack rows of invRestBasis + v0Rest in .w
        // Note: glm::mat3 is column-major, so M[col][row].
        gpuTet.invRestRow0 = glm::vec4(tm.invRestBasis[0][0], tm.invRestBasis[1][0], tm.invRestBasis[2][0], tm.v0Rest.x);
        gpuTet.invRestRow1 = glm::vec4(tm.invRestBasis[0][1], tm.invRestBasis[1][1], tm.invRestBasis[2][1], tm.v0Rest.y);
        gpuTet.invRestRow2 = glm::vec4(tm.invRestBasis[0][2], tm.invRestBasis[1][2], tm.invRestBasis[2][2], tm.v0Rest.z);

        // Initial curRow0..2 = worldTransform * [I | v0Rest]
        const glm::vec3 worldV0 = glm::vec3(worldTransform * glm::vec4(tm.v0Rest, 1.0f));
        gpuTet.curRow0 = glm::vec4(worldTransform[0][0], worldTransform[1][0], worldTransform[2][0], worldV0.x);
        gpuTet.curRow1 = glm::vec4(worldTransform[0][1], worldTransform[1][1], worldTransform[2][1], worldV0.y);
        gpuTet.curRow2 = glm::vec4(worldTransform[0][2], worldTransform[1][2], worldTransform[2][2], worldV0.z);

        gpuTet.centroidAndRestDet = glm::vec4(tm.centroid, tm.restDet);
        gpuTet.instanceIndex = instanceId;
        gpuTet.blasAddressLo = static_cast<uint32_t>(tm.blasAddress & 0xFFFFFFFFull);
        gpuTet.blasAddressHi = static_cast<uint32_t>((tm.blasAddress >> 32ull) & 0xFFFFFFFFull);
        gpuTet.instanceCustomIndex = customIndex & 0x00FFFFFFu;

        const size_t oldTetSize = m_cpuTets.size();
        m_cpuTets.resize(oldTetSize + sizeof(TetCageTetGPU));
        std::memcpy(m_cpuTets.data() + oldTetSize, &gpuTet, sizeof(TetCageTetGPU));
        ++m_tetCount;
    }

    m_dirtyUpload = true;
    return instanceId;
}

void TetCageRuntimePipeline::finalizeBatch() {
    if (m_tetCount == 0u || m_instanceCount == 0u) {
        return; // Zero-idle-cost guarantee
    }

    const VkBufferUsageFlags ssboHostFlags =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    const VmaAllocationCreateFlags hostSeqFlags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    if (!m_instancesBuffer || m_instancesBuffer->getSize() < m_cpuInstances.size()) {
        m_instancesBuffer = std::make_unique<Buffer>(
            m_allocator,
            m_cpuInstances.size(),
            ssboHostFlags,
            VMA_MEMORY_USAGE_AUTO,
            hostSeqFlags);
    }
    m_instancesBuffer->copyFrom(m_cpuInstances.data(), m_cpuInstances.size());

    if (!m_tetsBuffer || m_tetsBuffer->getSize() < m_cpuTets.size()) {
        m_tetsBuffer = std::make_unique<Buffer>(
            m_allocator,
            m_cpuTets.size(),
            ssboHostFlags | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    }
    m_tetsBuffer->copyFrom(m_cpuTets.data(), m_cpuTets.size());

    const VkDeviceSize tlasInstBytes = static_cast<VkDeviceSize>(m_tetCount) * sizeof(VkAccelerationStructureInstanceKHR);
    if (!m_tlasInstancesBuffer || m_tlasInstancesBuffer->getSize() < tlasInstBytes) {
        m_tlasInstancesBuffer = std::make_unique<Buffer>(
            m_allocator,
            tlasInstBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    }

    if (!m_countersBuffer) {
        m_countersBuffer = std::make_unique<Buffer>(
            m_allocator,
            16u,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO,
            VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    }

    if (!m_dummyInstanceGpuBuffer) {
        m_dummyInstanceGpuBuffer = std::make_unique<Buffer>(
            m_allocator,
            kInstanceGpuStrideBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO,
            hostSeqFlags);
        std::array<uint8_t, kInstanceGpuStrideBytes> zeros{};
        m_dummyInstanceGpuBuffer->copyFrom(zeros.data(), zeros.size());
    }

    m_dirtyUpload = false;
    m_allocated = true;
}

void TetCageRuntimePipeline::recordDeformAndEmit(
    VkCommandBuffer cmd,
    const WindSimulationPipeline& wind,
    const TetCageDispatchParams& params,
    Buffer* instanceGpuBuffer,
    uint32_t windFrameSlot)
{
    if (m_tetCount == 0u || m_instanceCount == 0u) {
        return; // Zero-idle-cost fast path
    }
    if (!m_allocated || m_dirtyUpload) {
        finalizeBatch();
    }
    if (m_deformPipeline == VK_NULL_HANDLE || m_emitPipeline == VK_NULL_HANDLE) {
        throw std::runtime_error("TetCageRuntimePipeline: pipelines not created before dispatch");
    }

    Buffer* windGrid = wind.getCurrentGridBuffer();
    Buffer* windParams = wind.getCurrentParamsUbo(windFrameSlot);
    if (!windGrid || !windParams) {
        throw std::runtime_error("TetCageRuntimePipeline: wind simulation buffers are null");
    }

    Buffer* instGpuTarget = instanceGpuBuffer;
    bool emitInstGpu = params.emitInstanceGpu;
    if (!instGpuTarget && m_registry) {
        instGpuTarget = m_registry->getInstanceBuffer();
    }
    if (!instGpuTarget) {
        instGpuTarget = m_dummyInstanceGpuBuffer.get();
        emitInstGpu = false;
    }

    // Update Pass 1 descriptors
    const VkDescriptorBufferInfo dInstInfo{ m_instancesBuffer->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo dTetInfo{ m_tetsBuffer->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo dWindGridInfo{ windGrid->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo dWindUboInfo{ windParams->getBuffer(), 0u, VK_WHOLE_SIZE };

    const std::array<VkWriteDescriptorSet, 4> deformWrites = {{
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_deformDescSet, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dInstInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_deformDescSet, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dTetInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_deformDescSet, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dWindGridInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_deformDescSet, 3u, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dWindUboInfo, nullptr },
    }};

    // Update Pass 2 descriptors
    const VkDescriptorBufferInfo eTetInfo{ m_tetsBuffer->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo eTlasInfo{ m_tlasInstancesBuffer->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo eInstGpuInfo{ instGpuTarget->getBuffer(), 0u, VK_WHOLE_SIZE };
    const VkDescriptorBufferInfo eCounterInfo{ m_countersBuffer->getBuffer(), 0u, VK_WHOLE_SIZE };

    const std::array<VkWriteDescriptorSet, 4> emitWrites = {{
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_emitDescSet, 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &eTetInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_emitDescSet, 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &eTlasInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_emitDescSet, 2u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &eInstGpuInfo, nullptr },
        { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_emitDescSet, 3u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &eCounterInfo, nullptr },
    }};

    std::array<VkWriteDescriptorSet, 8> allWrites{};
    std::copy(deformWrites.begin(), deformWrites.end(), allWrites.begin());
    std::copy(emitWrites.begin(), emitWrites.end(), allWrites.begin() + 4);
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(allWrites.size()), allWrites.data(), 0u, nullptr);

    // Clear emit counter
    vkCmdFillBuffer(cmd, m_countersBuffer->getBuffer(), 0u, 16u, 0u);
    VkMemoryBarrier2 fillBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    fillBarrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    fillBarrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    fillBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    fillBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo fillDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    fillDep.memoryBarrierCount = 1u;
    fillDep.pMemoryBarriers = &fillBarrier;
    vkCmdPipelineBarrier2(cmd, &fillDep);

    TetCageDeformPushConstants pc{};
    pc.cameraPosAndFovScale = glm::vec4(params.cameraPos, params.projScale);
    pc.tetCount = m_tetCount;
    pc.instanceCount = m_instanceCount;
    pc.frameIndex = params.frameIndex;
    pc.dt = params.dt;
    pc.windScale = params.windScale;
    pc.maxLeanAngleRad = params.maxLeanAngleRad;
    pc.tlasSlotOffset = params.tlasSlotOffset;
    pc.emitInstanceGpuFlag = emitInstGpu ? 1u : 0u;

    const uint32_t groups = (m_tetCount + 63u) / 64u;

    // Pass 1: Deform
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_deformPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_deformPipelineLayout, 0u, 1u, &m_deformDescSet, 0u, nullptr);
    vkCmdPushConstants(cmd, m_deformPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, groups, 1u, 1u);

    VkMemoryBarrier2 midBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    midBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    midBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    midBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    midBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT;
    VkDependencyInfo midDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    midDep.memoryBarrierCount = 1u;
    midDep.pMemoryBarriers = &midBarrier;
    vkCmdPipelineBarrier2(cmd, &midDep);

    // Pass 2: Emit TLAS instances & patch InstanceGPU
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_emitPipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_emitPipelineLayout, 0u, 1u, &m_emitDescSet, 0u, nullptr);
    vkCmdPushConstants(cmd, m_emitPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);
    vkCmdDispatch(cmd, groups, 1u, 1u);

    VkMemoryBarrier2 endBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    endBarrier.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    endBarrier.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    endBarrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
    endBarrier.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo endDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    endDep.memoryBarrierCount = 1u;
    endDep.pMemoryBarriers = &endBarrier;
    vkCmdPipelineBarrier2(cmd, &endDep);
}

void TetCageRuntimePipeline::recordBuildDynamicTlas(VkCommandBuffer cmd) {
    if (m_tetCount == 0u || !m_tlasInstancesBuffer) {
        return;
    }
    if (!pfn_vkGetAccelerationStructureBuildSizesKHR ||
        !pfn_vkCreateAccelerationStructureKHR ||
        !pfn_vkCmdBuildAccelerationStructuresKHR) {
        throw std::runtime_error("TetCageRuntimePipeline: missing KHR acceleration structure proc addrs");
    }

    VkAccelerationStructureGeometryInstancesDataKHR instData{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR
    };
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = m_tlasInstancesBuffer->getDeviceAddress(m_device);

    VkAccelerationStructureGeometryKHR geom{ VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR
    };
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1u;
    buildInfo.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR
    };
    pfn_vkGetAccelerationStructureBuildSizesKHR(
        m_device,
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &buildInfo,
        &m_tetCount,
        &sizeInfo);

    if (m_tlas == VK_NULL_HANDLE || m_tlasCapacity < m_tetCount ||
        !m_tlasBuffer || m_tlasBuffer->getSize() < sizeInfo.accelerationStructureSize) {
        if (m_tlas != VK_NULL_HANDLE && pfn_vkDestroyAccelerationStructureKHR) {
            pfn_vkDestroyAccelerationStructureKHR(m_device, m_tlas, nullptr);
            m_tlas = VK_NULL_HANDLE;
        }
        m_tlasBuffer = std::make_unique<Buffer>(
            m_allocator,
            sizeInfo.accelerationStructureSize,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        VkAccelerationStructureCreateInfoKHR createInfo{
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR
        };
        createInfo.buffer = m_tlasBuffer->getBuffer();
        createInfo.size = sizeInfo.accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        if (pfn_vkCreateAccelerationStructureKHR(m_device, &createInfo, nullptr, &m_tlas) != VK_SUCCESS) {
            throw std::runtime_error("TetCageRuntimePipeline: failed to create TLAS");
        }
        m_tlasCapacity = m_tetCount;
    }

    if (!m_tlasScratchBuffer || m_tlasScratchBuffer->getSize() < sizeInfo.buildScratchSize) {
        m_tlasScratchBuffer = std::make_unique<Buffer>(
            m_allocator,
            sizeInfo.buildScratchSize,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
            0,
            256u);
    }

    buildInfo.dstAccelerationStructure = m_tlas;
    buildInfo.scratchData.deviceAddress = m_tlasScratchBuffer->getDeviceAddress(m_device);

    VkAccelerationStructureBuildRangeInfoKHR rangeInfo{};
    rangeInfo.primitiveCount = m_tetCount;
    rangeInfo.primitiveOffset = 0u;
    rangeInfo.firstVertex = 0u;
    rangeInfo.transformOffset = 0u;
    const VkAccelerationStructureBuildRangeInfoKHR* pRangeInfo = &rangeInfo;

    pfn_vkCmdBuildAccelerationStructuresKHR(cmd, 1u, &buildInfo, &pRangeInfo);

    VkMemoryBarrier2 asBarrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    asBarrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    asBarrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    asBarrier.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    asBarrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkDependencyInfo asDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    asDep.memoryBarrierCount = 1u;
    asDep.pMemoryBarriers = &asBarrier;
    vkCmdPipelineBarrier2(cmd, &asDep);
}

VkDeviceSize TetCageRuntimePipeline::getAllocatedGpuBytes() const noexcept {
    VkDeviceSize total = 0;
    if (m_instancesBuffer) total += m_instancesBuffer->getSize();
    if (m_tetsBuffer) total += m_tetsBuffer->getSize();
    if (m_tlasInstancesBuffer) total += m_tlasInstancesBuffer->getSize();
    if (m_countersBuffer) total += m_countersBuffer->getSize();
    if (m_dummyInstanceGpuBuffer) total += m_dummyInstanceGpuBuffer->getSize();
    if (m_tlasBuffer) total += m_tlasBuffer->getSize();
    if (m_tlasScratchBuffer) total += m_tlasScratchBuffer->getSize();
    return total;
}

} // namespace pathways
