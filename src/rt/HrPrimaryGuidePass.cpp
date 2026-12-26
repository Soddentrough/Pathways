#include "rt/HrPrimaryGuidePass.hpp"
#include "vulkan/Image.hpp"
#include "../../shaders/compute/wavefront_shared.glsl"

#include <array>
#include <stdexcept>

namespace pathways {

HrPrimaryGuidePass::HrPrimaryGuidePass(
    VkDevice device,
    VmaAllocator allocator,
    VkDescriptorSetLayout sceneSetLayout,
    VkDescriptorSetLayout bindlessSetLayout,
    const std::vector<char>& spvCode,
    const std::vector<char>& spvAlphaCode
)
    : m_device(device), m_allocator(allocator)
{
    std::array<VkDescriptorSetLayoutBinding, 3> outBindings{};
    for (uint32_t i = 0u; i < 3u; ++i) {
        outBindings[i].binding = i;
        outBindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        outBindings[i].descriptorCount = 1u;
        outBindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    dslInfo.bindingCount = static_cast<uint32_t>(outBindings.size());
    dslInfo.pBindings = outBindings.data();
    if (vkCreateDescriptorSetLayout(m_device, &dslInfo, nullptr, &m_outSetLayout) != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to create output descriptor set layout");
    }

    VkDescriptorPoolSize poolSize{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 3u };
    VkDescriptorPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
    poolInfo.maxSets = 1u;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(m_device, &poolInfo, nullptr, &m_descPool) != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to create descriptor pool");
    }

    VkDescriptorSetAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO };
    allocInfo.descriptorPool = m_descPool;
    allocInfo.descriptorSetCount = 1u;
    allocInfo.pSetLayouts = &m_outSetLayout;
    if (vkAllocateDescriptorSets(m_device, &allocInfo, &m_outSet) != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to allocate output descriptor set");
    }

    std::array<VkDescriptorSetLayout, 3> setLayouts = { sceneSetLayout, bindlessSetLayout, m_outSetLayout };
    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0u;
    pcRange.size = sizeof(WavefrontClassifyPC);

    VkPipelineLayoutCreateInfo plInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    plInfo.setLayoutCount = static_cast<uint32_t>(setLayouts.size());
    plInfo.pSetLayouts = setLayouts.data();
    plInfo.pushConstantRangeCount = 1u;
    plInfo.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(m_device, &plInfo, nullptr, &m_pipelineLayout) != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to create pipeline layout");
    }

    m_pipeline = createPipeline(spvCode);
    if (!spvAlphaCode.empty()) {
        m_pipelineAlpha = createPipeline(spvAlphaCode);
    }

    VkQueryPoolCreateInfo qpInfo{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = 2u;
    if (vkCreateQueryPool(m_device, &qpInfo, nullptr, &m_queryPool) != VK_SUCCESS) {
        m_queryPool = VK_NULL_HANDLE;
    }
}

HrPrimaryGuidePass::~HrPrimaryGuidePass() {
    m_primaryGuide.reset();
    m_surfaceMv.reset();
    m_skip.reset();
    if (m_queryPool != VK_NULL_HANDLE) vkDestroyQueryPool(m_device, m_queryPool, nullptr);
    if (m_pipelineAlpha != VK_NULL_HANDLE) vkDestroyPipeline(m_device, m_pipelineAlpha, nullptr);
    if (m_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(m_device, m_pipeline, nullptr);
    if (m_pipelineLayout != VK_NULL_HANDLE) vkDestroyPipelineLayout(m_device, m_pipelineLayout, nullptr);
    if (m_descPool != VK_NULL_HANDLE) vkDestroyDescriptorPool(m_device, m_descPool, nullptr);
    if (m_outSetLayout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(m_device, m_outSetLayout, nullptr);
}

VkPipeline HrPrimaryGuidePass::createPipeline(const std::vector<char>& code) {
    VkShaderModuleCreateInfo smInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smInfo.codeSize = code.size();
    smInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(m_device, &smInfo, nullptr, &mod) != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to create shader module");
    }
    VkComputePipelineCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpInfo.layout = m_pipelineLayout;
    cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpInfo.stage.module = mod;
    cpInfo.stage.pName = "main";
    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res = vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1u, &cpInfo, nullptr, &pipe);
    vkDestroyShaderModule(m_device, mod, nullptr);
    if (res != VK_SUCCESS) {
        throw std::runtime_error("HrPrimaryGuidePass: failed to create compute pipeline");
    }
    return pipe;
}

void HrPrimaryGuidePass::ensureSize(uint32_t width, uint32_t height) {
    if (m_width == width && m_height == height && m_primaryGuide && m_surfaceMv && m_skip) {
        return;
    }
    m_width = width;
    m_height = height;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    m_primaryGuide = std::make_unique<Image>(m_device, m_allocator, width, height, VK_FORMAT_R32G32B32A32_UINT, usage);
    m_surfaceMv    = std::make_unique<Image>(m_device, m_allocator, width, height, VK_FORMAT_R32_UINT, usage);
    m_skip         = std::make_unique<Image>(m_device, m_allocator, width, height, VK_FORMAT_R32_UINT, usage);
    updateDescriptors();
}

void HrPrimaryGuidePass::updateDescriptors() {
    std::array<VkDescriptorImageInfo, 3> imgInfos = {{
        { VK_NULL_HANDLE, m_primaryGuide->getImageView(), VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, m_surfaceMv->getImageView(),    VK_IMAGE_LAYOUT_GENERAL },
        { VK_NULL_HANDLE, m_skip->getImageView(),         VK_IMAGE_LAYOUT_GENERAL },
    }};
    std::array<VkWriteDescriptorSet, 3> writes{};
    for (uint32_t i = 0u; i < 3u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = m_outSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &imgInfos[i];
    }
    vkUpdateDescriptorSets(m_device, static_cast<uint32_t>(writes.size()), writes.data(), 0u, nullptr);
}

void HrPrimaryGuidePass::record(
    VkCommandBuffer cmd,
    VkDescriptorSet sceneSet,
    VkDescriptorSet bindlessSet,
    uint32_t width,
    uint32_t height,
    uint32_t numMaterials,
    uint32_t hasEnvMap,
    float envMapIntensity,
    uint32_t deltaUnroll,
    bool hasAlphaMask
) {
    ensureSize(width, height);
    for (Image* img : { m_primaryGuide.get(), m_surfaceMv.get(), m_skip.get() }) {
        img->transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    }

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, m_queryPool, 0u, 2u);
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, m_queryPool, 0u);
    }

    VkPipeline pipe = (hasAlphaMask && m_pipelineAlpha != VK_NULL_HANDLE) ? m_pipelineAlpha : m_pipeline;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    std::array<VkDescriptorSet, 3> sets = { sceneSet, bindlessSet, m_outSet };
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0u,
                            static_cast<uint32_t>(sets.size()), sets.data(), 0u, nullptr);

    WavefrontClassifyPC pc{};
    pc.numMaterials = numMaterials;
    pc.width = width;
    pc.height = height;
    pc.fullWidth = width;
    pc.fullHeight = height;
    pc.hasEnvMap = hasEnvMap;
    pc.envMapIntensity = envMapIntensity;
    pc.pad0 = deltaUnroll;
    pc.displayHeight = height;
    vkCmdPushConstants(cmd, m_pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(pc), &pc);

    const uint32_t gx = (width + 7u) / 8u;
    const uint32_t gy = (height + 3u) / 4u;
    vkCmdDispatch(cmd, gx, gy, 1u);

    if (m_queryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, m_queryPool, 1u);
    }
}

double HrPrimaryGuidePass::readLastDispatchMs(double timestampPeriodNs) const {
    if (m_queryPool == VK_NULL_HANDLE) return 0.0;
    uint64_t ts[2] = { 0u, 0u };
    if (vkGetQueryPoolResults(m_device, m_queryPool, 0u, 2u, sizeof(ts), ts, sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
        return 0.0;
    }
    return (ts[1] > ts[0]) ? (static_cast<double>(ts[1] - ts[0]) * timestampPeriodNs * 1e-6) : 0.0;
}

} // namespace pathways
