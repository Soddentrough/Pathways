#include "rt/UpwaysPipeline.hpp"
#include "rt/PostProcessPipeline.hpp"
#include "core/PathwaysRenderer.hpp"
#include "core/Config.hpp"
#include "scene/Light.hpp"
#include "scene/Material.hpp"
#include "vulkan/Buffer.hpp"
#include "vulkan/Image.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/packing.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace pathways;

namespace {

int g_failures = 0;

void check_true(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        ++g_failures;
    }
}

std::filesystem::path findSpv(const std::string& name) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = {
#ifdef SHADER_DIR
        fs::path(SHADER_DIR) / name,
#endif
        fs::current_path() / "shaders" / name,
        fs::current_path() / "build" / "shaders" / name,
        fs::current_path() / "build" / "linux-release" / "shaders" / name,
        fs::current_path() / "build" / "windows-clang-release" / "shaders" / name,
    };
    for (const auto& p : candidates) {
        if (fs::exists(p)) {
            return p;
        }
    }
    return {};
}

std::vector<char> loadSpv(const std::string& name) {
    auto p = findSpv(name);
    if (p.empty()) {
        return {};
    }
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f.is_open()) {
        return {};
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    std::vector<char> buf(sz);
    f.seekg(0);
    f.read(buf.data(), static_cast<std::streamsize>(sz));
    return buf;
}

bool validateSpirv(const std::vector<char>& bytes) {
    if (bytes.size() < 20) {
        return false;
    }
    uint32_t header[5]{};
    std::memcpy(header, bytes.data(), sizeof(header));
    return header[0] == 0x07230203u && header[3] > 5u;
}

uint32_t packRGB9E5Cpu(const glm::vec3& rgb) {
    auto sanitizeClamp = [](float x) -> float {
        if (!std::isfinite(x) || x <= 0.0f) return 0.0f;
        return std::min(x, 65408.0f);
    };
    const glm::vec3 v(sanitizeClamp(rgb.r), sanitizeClamp(rgb.g), sanitizeClamp(rgb.b));
    const float maxc = std::max(v.r, std::max(v.g, v.b));
    if (maxc <= 0.0f) return 0u;

    int exp_shared = std::max(-16, static_cast<int>(std::floor(std::log2(std::max(maxc, 1e-30f))))) + 16;
    float invDenom = std::exp2(static_cast<float>(24 - exp_shared));
    const int maxm = static_cast<int>(std::floor(maxc * invDenom + 0.5f));
    if (maxm >= 512) {
        exp_shared += 1;
        invDenom = std::exp2(static_cast<float>(24 - exp_shared));
    }
    const uint32_t rm = std::min(static_cast<uint32_t>(std::floor(v.r * invDenom + 0.5f)), 511u);
    const uint32_t gm = std::min(static_cast<uint32_t>(std::floor(v.g * invDenom + 0.5f)), 511u);
    const uint32_t bm = std::min(static_cast<uint32_t>(std::floor(v.b * invDenom + 0.5f)), 511u);
    if ((rm | gm | bm) == 0u) return 0u;
    const uint32_t e = static_cast<uint32_t>(std::clamp(exp_shared, 0, 31));
    return rm | (gm << 9u) | (bm << 18u) | (e << 27u);
}

glm::vec3 unpackRGB9E5Cpu(uint32_t p) {
    const int e = static_cast<int>((p >> 27u) & 31u) - 24;
    const float scale = std::exp2(static_cast<float>(e));
    return glm::vec3(
        static_cast<float>(p & 511u),
        static_cast<float>((p >> 9u) & 511u),
        static_cast<float>((p >> 18u) & 511u)
    ) * scale;
}

uint32_t packOct32Cpu(const glm::vec3& v) {
    const float l2 = glm::dot(v, v);
    const glm::vec3 n = (l2 > 1e-12f) ? (v / std::sqrt(l2)) : glm::vec3(0.0f, 0.0f, 1.0f);
    const float invL1 = 1.0f / std::max(std::abs(n.x) + std::abs(n.y) + std::abs(n.z), 1e-6f);
    glm::vec2 p(n.x * invL1, n.y * invL1);
    if (n.z < 0.0f) {
        p = glm::vec2(
            (1.0f - std::abs(p.y)) * (p.x >= 0.0f ? 1.0f : -1.0f),
            (1.0f - std::abs(p.x)) * (p.y >= 0.0f ? 1.0f : -1.0f)
        );
    }
    return glm::packSnorm2x16(p);
}

struct GpuGbufferSet {
    uint32_t width = 0;
    uint32_t height = 0;
    std::unique_ptr<Image> irr;
    std::unique_ptr<Image> primGuide;
    std::unique_ptr<Image> surfaceMv;
    std::unique_ptr<Image> diffHitDist;
    std::unique_ptr<Image> specVmv;
    std::unique_ptr<Image> skipCompact;
};

GpuGbufferSet createPopulatedGbufferSet(
    VkDevice device,
    VmaAllocator allocator,
    VkCommandBuffer cmd,
    uint32_t width,
    uint32_t height,
    std::vector<std::unique_ptr<Buffer>>& stagingKeepAlive,
    bool spatialPattern = false,
    uint32_t rowOffset = 0u,
    uint32_t fullH = 0u
) {
    GpuGbufferSet gbuf;
    gbuf.width = width;
    gbuf.height = height;
    const uint32_t refH = (fullH > 0u) ? fullH : height;

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    gbuf.irr = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R32G32B32A32_UINT, usage);
    gbuf.primGuide = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R32G32B32A32_UINT, usage);
    gbuf.surfaceMv = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R32_UINT, usage);
    gbuf.diffHitDist = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R8_UNORM, usage);
    gbuf.specVmv = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R32G32_UINT, usage);
    gbuf.skipCompact = std::make_unique<Image>(device, allocator, width, height, VK_FORMAT_R32_UINT, usage);

    const size_t numPixels = static_cast<size_t>(width) * height;
    std::vector<uint32_t> irrData(numPixels * 4u, 0u);
    std::vector<uint32_t> primData(numPixels * 4u, 0u);
    std::vector<uint32_t> surfMvData(numPixels, 0u);
    std::vector<uint8_t> diffHitData(numPixels, 0u);
    std::vector<uint32_t> specVmvData(numPixels * 2u, 0u);
    std::vector<uint32_t> skipData(numPixels, 0u);

    for (uint32_t y = 0; y < height; ++y) {
        const uint32_t fy = rowOffset + y;
        const float v = static_cast<float>(fy) / static_cast<float>(std::max(refH, 1u));
        for (uint32_t x = 0; x < width; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(std::max(width, 1u));
            glm::vec3 aDiff(0.8f, 0.8f, 0.8f);
            glm::vec3 aSpec(0.06f, 0.06f, 0.06f);
            glm::vec3 diffIrr(1.0f, 1.0f, 1.0f);
            glm::vec3 specIrr(0.25f, 0.25f, 0.25f);
            glm::vec3 skip(0.05f, 0.05f, 0.05f);
            glm::vec3 nrm(0.0f, 0.0f, 1.0f);
            float linDepth = 3.0f;
            float diffHitDist = 0.5f;
            float react = 0.0f;
            float rough = 0.4f;
            float matClass = 0.5f;
            glm::vec2 surfMv(0.0f, 0.0f);
            glm::vec2 specMv(0.0f, 0.0f);
            float specHitDist = 0.5f;

            if (spatialPattern) {
                const float wave = 0.5f + 0.5f * std::sin(u * 12.0f + v * 16.0f);
                const float checker = (((x >> 3) + (fy >> 3)) & 1u) ? 0.85f : 0.45f;
                aDiff = glm::vec3(0.35f + 0.45f * u, 0.25f + 0.55f * v, 0.30f + 0.40f * wave) * checker;
                aSpec = glm::vec3(0.05f + 0.04f * v, 0.06f, 0.07f + 0.03f * u);
                diffIrr = glm::vec3(0.9f + 0.6f * wave, 0.8f + 0.4f * v, 0.7f + 0.5f * u);
                specIrr = glm::vec3(0.20f + 0.30f * v, 0.22f, 0.18f + 0.25f * u);
                skip = glm::vec3(0.02f + 0.03f * v);
                nrm = glm::normalize(glm::vec3(0.15f * std::sin(u * 6.0f), 0.15f * std::cos(v * 6.0f), 1.0f));
                linDepth = 2.0f + 0.2f * v;
                rough = 0.2f + 0.6f * u;
            }

            const glm::vec3 modDiff = diffIrr * aDiff;
            const glm::vec3 modSpec = specIrr * aSpec;

            const size_t idx = static_cast<size_t>(y) * width + x;
            irrData[idx * 4u + 0u] = packRGB9E5Cpu(modDiff);
            irrData[idx * 4u + 1u] = 0u;
            irrData[idx * 4u + 2u] = packRGB9E5Cpu(modSpec);
            irrData[idx * 4u + 3u] = 0u;

            const uint32_t depthHalf = glm::packHalf2x16(glm::vec2(linDepth, 0.0f)) & 0xFFFFu;
            const uint32_t dist8 = static_cast<uint32_t>(std::clamp(std::round(diffHitDist * 255.0f), 0.0f, 255.0f));
            const uint32_t react8 = static_cast<uint32_t>(std::clamp(std::round(react * 255.0f), 0.0f, 255.0f));
            primData[idx * 4u + 0u] = packOct32Cpu(nrm);
            primData[idx * 4u + 1u] = depthHalf | (react8 << 24u);
            diffHitData[idx] = static_cast<uint8_t>(dist8);
            primData[idx * 4u + 2u] = glm::packUnorm4x8(glm::vec4(aDiff, rough));
            primData[idx * 4u + 3u] = glm::packUnorm4x8(glm::vec4(aSpec, matClass));

            surfMvData[idx] = glm::packHalf2x16(surfMv);
            specVmvData[idx * 2u + 0u] = glm::packHalf2x16(specMv);
            specVmvData[idx * 2u + 1u] = glm::packHalf2x16(glm::vec2(0.0f, specHitDist));
            skipData[idx] = packRGB9E5Cpu(skip);
        }
    }

    auto uploadImgData = [&](Image& img, const void* data, VkDeviceSize bytes) {
        auto stg = std::make_unique<Buffer>(
            allocator, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
        );
        stg->copyFrom(data, bytes);

        img.transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        VkBufferImageCopy region{};
        region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        region.imageExtent = { width, height, 1 };
        vkCmdCopyBufferToImage(cmd, stg->getBuffer(), img.getImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &region);
        stagingKeepAlive.push_back(std::move(stg));
    };

    uploadImgData(*gbuf.irr, irrData.data(), static_cast<VkDeviceSize>(irrData.size() * sizeof(uint32_t)));
    uploadImgData(*gbuf.primGuide, primData.data(), static_cast<VkDeviceSize>(primData.size() * sizeof(uint32_t)));
    uploadImgData(*gbuf.surfaceMv, surfMvData.data(), static_cast<VkDeviceSize>(surfMvData.size() * sizeof(uint32_t)));
    uploadImgData(*gbuf.diffHitDist, diffHitData.data(), static_cast<VkDeviceSize>(diffHitData.size()));
    uploadImgData(*gbuf.specVmv, specVmvData.data(), static_cast<VkDeviceSize>(specVmvData.size() * sizeof(uint32_t)));
    uploadImgData(*gbuf.skipCompact, skipData.data(), static_cast<VkDeviceSize>(skipData.size() * sizeof(uint32_t)));
    return gbuf;
}

GpuGbufferSet createSkyDielectricEdgeGbufferSet(
    VkDevice device,
    VmaAllocator allocator,
    VkQueue queue,
    VkCommandBuffer cmd,
    const glm::vec3& skyRgb
) {
    constexpr uint32_t W_E = 64u;
    constexpr uint32_t H_E = 64u;
    constexpr VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    GpuGbufferSet gEdge;
    gEdge.width = W_E;
    gEdge.height = H_E;
    gEdge.irr = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R32G32B32A32_UINT, usage);
    gEdge.primGuide = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R32G32B32A32_UINT, usage);
    gEdge.surfaceMv = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R32_UINT, usage);
    gEdge.diffHitDist = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R8_UNORM, usage);
    gEdge.specVmv = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R32G32_UINT, usage);
    gEdge.skipCompact = std::make_unique<Image>(device, allocator, W_E, H_E, VK_FORMAT_R32_UINT, usage);

    const size_t nEdge = static_cast<size_t>(W_E) * H_E;
    std::vector<uint32_t> irrE(nEdge * 4u, 0u);
    std::vector<uint32_t> primE(nEdge * 4u, 0u);
    std::vector<uint32_t> surfMvE(nEdge, 0u);
    std::vector<uint8_t> diffHdE(nEdge, 128u);
    std::vector<uint32_t> specVmvE(nEdge * 2u, 0u);
    std::vector<uint32_t> skipE(nEdge, 0u);

    const glm::vec3 dielDiffAlb(0.5f);
    const glm::vec3 dielSpecAlb(0.1f);
    const glm::vec3 dielSkip(0.1f);

    for (uint32_t y = 0; y < H_E; ++y) {
        const bool isSkyRow = (y < 32u);
        for (uint32_t x = 0; x < W_E; ++x) {
            const size_t idx = static_cast<size_t>(y) * W_E + x;
            primE[idx * 4u + 0u] = packOct32Cpu(glm::vec3(0.0f, 0.0f, 1.0f));
            if (isSkyRow) {
                primE[idx * 4u + 1u] = glm::packHalf2x16(glm::vec2(10000.0f, 0.0f)) & 0xFFFFu;
                primE[idx * 4u + 2u] = glm::packUnorm4x8(glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
                primE[idx * 4u + 3u] = 0u;
                skipE[idx] = packRGB9E5Cpu(skyRgb);
            } else {
                const uint32_t dHalf = glm::packHalf2x16(glm::vec2(2.5f, 0.0f)) & 0xFFFFu;
                primE[idx * 4u + 1u] = dHalf | (1u << 16u); // primaryTransmissive bit 16
                primE[idx * 4u + 2u] = glm::packUnorm4x8(glm::vec4(dielDiffAlb, 0.05f));
                primE[idx * 4u + 3u] = glm::packUnorm4x8(glm::vec4(dielSpecAlb, 2.0f / 3.0f));
                irrE[idx * 4u + 0u] = packRGB9E5Cpu(dielDiffAlb * 1.0f);
                irrE[idx * 4u + 1u] = 0u;
                irrE[idx * 4u + 2u] = packRGB9E5Cpu(dielSpecAlb * 0.2f);
                irrE[idx * 4u + 3u] = 0u;
                surfMvE[idx] = glm::packHalf2x16(glm::vec2(0.01f, -0.02f));
                specVmvE[idx * 2u + 0u] = glm::packHalf2x16(glm::vec2(0.0f));
                specVmvE[idx * 2u + 1u] = 0u;
                skipE[idx] = packRGB9E5Cpu(dielSkip);
            }
        }
    }

    std::vector<std::unique_ptr<Buffer>> stgKeep;
    auto stageImg = [&](Image& img, const void* ptr, VkDeviceSize bytes) {
        auto s = std::make_unique<Buffer>(
            allocator, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
        );
        s->copyFrom(ptr, bytes);
        img.transitionLayout(
            cmd, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_NONE, 0,
            VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
        );
        VkBufferImageCopy r{};
        r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
        r.imageExtent = { W_E, H_E, 1 };
        vkCmdCopyBufferToImage(cmd, s->getBuffer(), img.getImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        stgKeep.push_back(std::move(s));
    };

    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkResetCommandBuffer(cmd, 0);
    vkBeginCommandBuffer(cmd, &bi);
    stageImg(*gEdge.irr, irrE.data(), nEdge * 4u * sizeof(uint32_t));
    stageImg(*gEdge.primGuide, primE.data(), nEdge * 4u * sizeof(uint32_t));
    stageImg(*gEdge.surfaceMv, surfMvE.data(), nEdge * sizeof(uint32_t));
    stageImg(*gEdge.diffHitDist, diffHdE.data(), nEdge);
    stageImg(*gEdge.specVmv, specVmvE.data(), nEdge * 2u * sizeof(uint32_t));
    stageImg(*gEdge.skipCompact, skipE.data(), nEdge * sizeof(uint32_t));

    VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
    vkEndCommandBuffer(cmd);

    VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    sub.commandBufferCount = 1;
    sub.pCommandBuffers = &cmd;
    check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Upload sky/dielectric G-buffer set");
    vkQueueWaitIdle(queue);
    return gEdge;
}

uint32_t countHardwareVulkan14Gpus() {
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
    return hwGpuCount;
}

MeshDesc makeFullViewportQuad(float z = 0.0f) {
    MeshDesc desc{};
    desc.positions = {
        { -4.0f, -4.0f, z, 1.0f },
        {  4.0f, -4.0f, z, 1.0f },
        {  4.0f,  4.0f, z, 1.0f },
        { -4.0f,  4.0f, z, 1.0f }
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
        g.materialId = 0u;
        desc.triangles[t] = g;
    }
    desc.isOpaque = true;
    return desc;
}

glm::vec3 acesSrgbCpu(const glm::vec3& x) {
    auto tonemap = [](float v) -> float {
        v = std::max(v, 0.0f);
        const float m = std::clamp((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
        return (m <= 0.0031308f) ? (12.92f * m) : (1.055f * std::pow(m, 1.0f / 2.4f) - 0.055f);
    };
    return glm::vec3(tonemap(x.r), tonemap(x.g), tonemap(x.b));
}

double computeAcesPsnrDb(const std::vector<float>& predRgb, const std::vector<float>& refRgb, size_t numPixels) {
    double mse = 0.0;
    for (size_t i = 0; i < numPixels; ++i) {
        const glm::vec3 p = acesSrgbCpu(glm::vec3(predRgb[i * 3u + 0u], predRgb[i * 3u + 1u], predRgb[i * 3u + 2u]));
        const glm::vec3 r = acesSrgbCpu(glm::vec3(refRgb[i * 3u + 0u], refRgb[i * 3u + 1u], refRgb[i * 3u + 2u]));
        const glm::vec3 d = p - r;
        mse += static_cast<double>(d.x * d.x + d.y * d.y + d.z * d.z);
    }
    mse /= static_cast<double>(std::max<size_t>(numPixels * 3u, 1u));
    return -10.0 * std::log10(std::max(mse, 1e-12));
}

int runV8ParityFixture(const std::string& fixturePath) {
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Upways V8 Exp12a Real-Fixture PyTorch<->Pathways Parity " << std::endl;
    std::cout << "  Fixture: " << fixturePath << std::endl;
    std::cout << "==========================================================" << std::endl;

    std::ifstream ifs(fixturePath, std::ios::binary);
    if (!ifs.is_open()) {
        std::cerr << "[FAIL] Cannot open UV8E fixture: " << fixturePath << std::endl;
        return 1;
    }

    char magic[4]{};
    uint32_t hdr[7]{};
    ifs.read(magic, 4);
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || std::memcmp(magic, "UV8E", 4) != 0 || hdr[0] != 1u) {
        std::cerr << "[FAIL] Invalid UV8E v1 header in " << fixturePath << std::endl;
        return 1;
    }
    const uint32_t lrW = hdr[1], lrH = hdr[2], hrW = hdr[3], hrH = hdr[4], frames = hdr[5];
    std::cout << "  Dims: LR=" << lrW << "x" << lrH << " -> HR=" << hrW << "x" << hrH
              << " | frames=" << frames << std::endl;

    const uint32_t hwGpuCount = countHardwareVulkan14Gpus();
    if (hwGpuCount == 0u) {
        std::cerr << "[FAIL] No Vulkan 1.4 hardware GPU available for V8 parity test" << std::endl;
        return 1;
    }
    const uint32_t targetGpu = (hwGpuCount >= 2u) ? 1u : 0u;

    Config cfg;
    cfg.headless = true;
    cfg.validation_layers = true;
    cfg.gpu_index = targetGpu;

    VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "Upways V8 Parity Test");
    VkDevice device = vkCtx.getDevice();
    VmaAllocator allocator = vkCtx.getAllocator();
    VkQueue queue = vkCtx.getGraphicsQueue();

    const auto passSpv = loadSpv("upways_passthrough.comp.spv");
    const auto stShaders = UpwaysPipeline::loadStudentShaders(loadSpv);
    const std::string v8Weights = UpwaysPipeline::resolveV8WeightsPath("");
    if (passSpv.empty() || !stShaders.validV8() || v8Weights.empty()) {
        std::cerr << "[FAIL] Missing V8 shaders or UWSW v3 weights (weights=" << v8Weights << ")" << std::endl;
        return 1;
    }
    std::cout << "  GPU " << targetGpu << " | Weights: " << v8Weights << std::endl;

    VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpInfo.queueFamilyIndex = vkCtx.getGraphicsQueueFamily();
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    check_true(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Create parity cmdPool");
    VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
    cbAlloc.commandPool = cmdPool;
    cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbAlloc.commandBufferCount = 1u;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    check_true(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Alloc parity cmd");

    const VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const size_t lrN = static_cast<size_t>(lrW) * lrH;
    const size_t hrN = static_cast<size_t>(hrW) * hrH;

    {
        UpwaysPipeline v8Pipe(
            device, vkCtx.getPhysicalDevice(), allocator,
            lrW, lrH, hrW, hrH,
            passSpv, v8Weights, true,
            VK_FORMAT_R16G16B16A16_SFLOAT, UpwaysComputePrecision::Fp16, hrH,
            stShaders, UpwaysModel::V8
        );
        check_true(v8Pipe.isInitialized() && v8Pipe.getModel() == UpwaysModel::V8, "UpwaysPipeline(V8) initialized");

        Image irr(device, allocator, lrW, lrH, VK_FORMAT_R32G32B32A32_UINT, usage);
        Image prim(device, allocator, lrW, lrH, VK_FORMAT_R32G32B32A32_UINT, usage);
        Image surfMv(device, allocator, lrW, lrH, VK_FORMAT_R32_UINT, usage);
        Image diffHd(device, allocator, lrW, lrH, VK_FORMAT_R8_UNORM, usage);
        Image specVmv(device, allocator, lrW, lrH, VK_FORMAT_R32G32_UINT, usage);
        Image skip(device, allocator, lrW, lrH, VK_FORMAT_R32_UINT, usage);
        Image hrPg(device, allocator, hrW, hrH, VK_FORMAT_R32G32B32A32_UINT, usage);
        Image hrMv(device, allocator, hrW, hrH, VK_FORMAT_R32_UINT, usage);
        Image hrSkip(device, allocator, hrW, hrH, VK_FORMAT_R32_UINT, usage);

        v8Pipe.updateDescriptors(
            irr.getImageView(), prim.getImageView(), surfMv.getImageView(),
            diffHd.getImageView(), specVmv.getImageView(), skip.getImageView()
        );
        v8Pipe.updateHrGuideDescriptors(hrPg.getImageView(), hrMv.getImageView(), hrSkip.getImageView());

        Buffer lrRb(allocator, lrN * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
        Buffer hrRb(allocator, hrN * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);

        auto readBytes = [&](size_t bytes) {
            std::vector<uint8_t> buf(bytes);
            ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
            check_true(static_cast<bool>(ifs), "Read UV8E payload chunk");
            return buf;
        };

        std::vector<uint8_t> lrRaw(lrN * 12u), hrRaw(hrN * 12u);
        std::vector<float> lrRef(lrN * 3u), hrRef(hrN * 3u);
        std::vector<float> lrPred(lrN * 3u), hrPred(hrN * 3u);

        for (uint32_t f = 0u; f < frames; ++f) {
            float meta[16]{};
            ifs.read(reinterpret_cast<char*>(meta), sizeof(meta));
            check_true(static_cast<bool>(ifs), "Read UV8E frame meta");

            const auto bIrr = readBytes(lrN * 16u);
            const auto bPrim = readBytes(lrN * 16u);
            const auto bSurfMv = readBytes(lrN * 4u);
            const auto bDiffHd = readBytes(lrN * 1u);
            const auto bSpecVmv = readBytes(lrN * 8u);
            const auto bSkip = readBytes(lrN * 4u);
            const auto bHrPg = readBytes(hrN * 16u);
            const auto bHrMv = readBytes(hrN * 4u);
            const auto bHrSkip = readBytes(hrN * 4u);
            ifs.read(reinterpret_cast<char*>(lrRaw.data()), static_cast<std::streamsize>(lrRaw.size()));
            ifs.read(reinterpret_cast<char*>(hrRaw.data()), static_cast<std::streamsize>(hrRaw.size()));
            check_true(static_cast<bool>(ifs), "Read UV8E frame reference tensors");
            std::memcpy(lrRef.data(), lrRaw.data(), lrRaw.size());
            std::memcpy(hrRef.data(), hrRaw.data(), hrRaw.size());

            std::vector<std::unique_ptr<Buffer>> stgKeep;
            VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &bi);

            auto upImg = [&](Image& img, const std::vector<uint8_t>& data, uint32_t w, uint32_t h) {
                auto stg = std::make_unique<Buffer>(
                    allocator, data.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                    VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
                );
                stg->copyFrom(data.data(), data.size());
                img.transitionLayout(
                    cmd, VK_IMAGE_LAYOUT_GENERAL,
                    (f == 0u) ? VK_PIPELINE_STAGE_2_NONE : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                    (f == 0u) ? 0 : VK_ACCESS_2_SHADER_READ_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT
                );
                VkBufferImageCopy r{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { w, h, 1u } };
                vkCmdCopyBufferToImage(cmd, stg->getBuffer(), img.getImage(), VK_IMAGE_LAYOUT_GENERAL, 1u, &r);
                stgKeep.push_back(std::move(stg));
            };

            upImg(irr, bIrr, lrW, lrH);
            upImg(prim, bPrim, lrW, lrH);
            upImg(surfMv, bSurfMv, lrW, lrH);
            upImg(diffHd, bDiffHd, lrW, lrH);
            upImg(specVmv, bSpecVmv, lrW, lrH);
            upImg(skip, bSkip, lrW, lrH);
            upImg(hrPg, bHrPg, hrW, hrH);
            upImg(hrMv, bHrMv, hrW, hrH);
            upImg(hrSkip, bHrSkip, hrW, hrH);

            VkMemoryBarrier2 upBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            upBar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            upBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            upBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            upBar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo upDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            upDep.memoryBarrierCount = 1u;
            upDep.pMemoryBarriers = &upBar;
            vkCmdPipelineBarrier2(cmd, &upDep);

            const glm::vec2 jit(meta[0], meta[1]);
            const glm::vec2 prevJit(meta[2], meta[3]);
            UpwaysCameraMotion cam{};
            if (meta[13] > 0.5f) {
                cam.prevToCurrViewQuat = glm::vec4(meta[4], meta[5], meta[6], meta[7]);
                cam.currToPrevTransView = glm::vec4(meta[8], meta[9], meta[10], meta[11]);
                cam.camMotionParams = glm::vec4(meta[12], 1.0f, prevJit.x, prevJit.y);
            }
            v8Pipe.recordFrame(cmd, f, f == 0u, jit, false, false, 1.0f, {}, cam);

            VkMemoryBarrier2 rbBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            rbBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            rbBar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            rbBar.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            rbBar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo rbDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            rbDep.memoryBarrierCount = 1u;
            rbDep.pMemoryBarriers = &rbBar;
            vkCmdPipelineBarrier2(cmd, &rbDep);

            VkBufferImageCopy rLr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { lrW, lrH, 1u } };
            VkBufferImageCopy rHr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { hrW, hrH, 1u } };
            vkCmdCopyImageToBuffer(cmd, v8Pipe.getCleanRadLrImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, lrRb.getBuffer(), 1u, &rLr);
            vkCmdCopyImageToBuffer(cmd, v8Pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, hrRb.getBuffer(), 1u, &rHr);
            vkEndCommandBuffer(cmd);

            VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            sub.commandBufferCount = 1u;
            sub.pCommandBuffers = &cmd;
            check_true(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit V8 parity frame");
            vkQueueWaitIdle(queue);

            lrRb.invalidate();
            hrRb.invalidate();
            const uint16_t* lrH16 = static_cast<const uint16_t*>(lrRb.map());
            const uint16_t* hrH16 = static_cast<const uint16_t*>(hrRb.map());
            bool finiteOk = (lrH16 != nullptr && hrH16 != nullptr);
            if (lrH16) {
                for (size_t i = 0; i < lrN; ++i) {
                    const float r = glm::unpackHalf1x16(lrH16[i * 4u + 0u]);
                    const float g = glm::unpackHalf1x16(lrH16[i * 4u + 1u]);
                    const float b = glm::unpackHalf1x16(lrH16[i * 4u + 2u]);
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) finiteOk = false;
                    lrPred[i * 3u + 0u] = r;
                    lrPred[i * 3u + 1u] = g;
                    lrPred[i * 3u + 2u] = b;
                }
                lrRb.unmap();
            }
            if (hrH16) {
                for (size_t i = 0; i < hrN; ++i) {
                    const float r = glm::unpackHalf1x16(hrH16[i * 4u + 0u]);
                    const float g = glm::unpackHalf1x16(hrH16[i * 4u + 1u]);
                    const float b = glm::unpackHalf1x16(hrH16[i * 4u + 2u]);
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) finiteOk = false;
                    hrPred[i * 3u + 0u] = r;
                    hrPred[i * 3u + 1u] = g;
                    hrPred[i * 3u + 2u] = b;
                }
                hrRb.unmap();
            }
            const double lrPsnr = computeAcesPsnrDb(lrPred, lrRef, lrN);
            const double hrPsnr = computeAcesPsnrDb(hrPred, hrRef, hrN);
            std::cout << "  Frame " << f << ": LR ACES PSNR=" << lrPsnr << " dB | HR ACES PSNR=" << hrPsnr
                      << " dB | finite=" << (finiteOk ? "yes" : "NO") << std::endl;
            check_true(finiteOk, "V8 parity frame outputs are finite");
            check_true(lrPsnr >= 45.0, "V8 parity LR ACES PSNR >= 45.0 dB");
            check_true(hrPsnr >= 45.0, "V8 parity HR ACES PSNR >= 45.0 dB");
        }
    }

    vkDeviceWaitIdle(device);
    vkDestroyCommandPool(device, cmdPool, nullptr);
    check_true(vkCtx.getValidationErrors() == 0u, "Zero Vulkan validation errors in V8 parity fixture test");
    if (g_failures == 0) {
        std::cout << "V8 PARITY FIXTURE PASSED!" << std::endl;
        return 0;
    }
    std::cerr << "V8 PARITY FIXTURE FAILED (" << g_failures << " failure(s))" << std::endl;
    return 1;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--v8-parity-fixture") {
            return runV8ParityFixture(argv[i + 1]);
        }
    }
    std::cout << "==========================================================" << std::endl;
    std::cout << "  Pathways: Upways Vulkan 1.4+ Co-Design Unit & GPU Test  " << std::endl;
    std::cout << "==========================================================" << std::endl;

    // 1. Push Constant Layout & Flags (64 B Passthrough ABI)
    std::cout << "[TEST 1] UpwaysPassthroughPushConstants ABI (64 B) & Flags..." << std::endl;
    check_true(sizeof(UpwaysPassthroughPushConstants) == 64, "UpwaysPassthroughPushConstants must be 64 bytes");
    check_true(offsetof(UpwaysPassthroughPushConstants, lrWidth) == 0, "lrWidth offset == 0");
    check_true(offsetof(UpwaysPassthroughPushConstants, lrHeight) == 4, "lrHeight offset == 4");
    check_true(offsetof(UpwaysPassthroughPushConstants, hrWidth) == 8, "hrWidth offset == 8");
    check_true(offsetof(UpwaysPassthroughPushConstants, hrHeight) == 12, "hrHeight offset == 12");
    check_true(offsetof(UpwaysPassthroughPushConstants, jitterX) == 16, "jitterX offset == 16");
    check_true(offsetof(UpwaysPassthroughPushConstants, jitterY) == 20, "jitterY offset == 20");
    check_true(offsetof(UpwaysPassthroughPushConstants, frameIndex) == 24, "frameIndex offset == 24");
    check_true(offsetof(UpwaysPassthroughPushConstants, flags) == 28, "flags offset == 28");
    check_true(UPWAYS_FLAG_RESET_HISTORY == 1u, "UPWAYS_FLAG_RESET_HISTORY == 1");
    check_true(UPWAYS_FLAG_ENABLE_SUPERRES == 2u, "UPWAYS_FLAG_ENABLE_SUPERRES == 2");
    check_true(UPWAYS_FLAG_FUSED_BAND_PACK == 8u, "UPWAYS_FLAG_FUSED_BAND_PACK == 8");
    check_true(UPWAYS_FLAG_WRITE_ADAPTIVE_BUDGET == 32u, "UPWAYS_FLAG_WRITE_ADAPTIVE_BUDGET == 32");
    check_true(UPWAYS_DEFAULT_BAND_HALO_LR == 24u, "UPWAYS_DEFAULT_BAND_HALO_LR == 24");

    // 2. RGB9E5 Roundtrip & BandSplit Invariants
    std::cout << "[TEST 2] RGB9E5 Roundtrip & BandSplit..." << std::endl;
    {
        check_true(packRGB9E5Cpu(glm::vec3(0.0f)) == 0u, "packRGB9E5 zero -> 0");
        check_true(packRGB9E5Cpu(glm::vec3(-1.0f, std::numeric_limits<float>::quiet_NaN(), -0.5f)) == 0u,
                   "packRGB9E5 sanitizes NaN/negative to 0");
        for (const glm::vec3 c : {
            glm::vec3(0.001f, 0.002f, 0.003f),
            glm::vec3(0.8f, 0.5f, 0.25f),
            glm::vec3(12.3f, 45.6f, 0.4f),
            glm::vec3(65408.0f, 32704.0f, 16352.0f)
        }) {
            const glm::vec3 rt = unpackRGB9E5Cpu(packRGB9E5Cpu(c));
            const float tol = 0.003f * std::max({ c.r, c.g, c.b, 1e-4f });
            check_true(glm::length(rt - c) <= tol * 2.0f, "packRGB9E5 roundtrip within 9-bit mantissa precision");
        }

        const UpwaysBandSplit s4kQ = computeUpwaysBandSplit(1080u, 2160u, 32u);
        check_true(s4kQ.topLrH == s4kQ.splitLrY + 32u && s4kQ.botLrY0 == s4kQ.splitLrY - 32u,
                   "4K Quality band split maintains 32-row LR halo");
        check_true(s4kQ.botHrY0 + s4kQ.botHrH == 2160u && s4kQ.topHrH >= s4kQ.splitHrY && s4kQ.botHrY0 <= s4kQ.splitHrY,
                   "4K Quality HR bands cover splitHrY with overlap");
    }

    // 3. Config CLI Parsing (Vulkan 1.4+ Wave32 WMMA + PTTD v7 + Adaptive Ray Budget)
    std::cout << "[TEST 3] Config CLI Parsing (Vulkan 1.4+ Wave32 WMMA + PTTD v7 + Adaptive Budget)..." << std::endl;
    {
        Config defCfg;
        check_true(defCfg.capture_channels == 24u, "Default Config::capture_channels == 24 preserved");
        check_true(defCfg.capture_halton_length == 32u, "Default Halton(2,3) sequence length == 32");
        check_true(defCfg.adaptive_ray_budget_max == 0u, "Default adaptive_ray_budget_max == 0");

        const char* argv1[] = {
            "pathways", "--denoiser", "upways", "--capture-channels", "48",
            "--upways-precision", "auto", "--adaptive-ray-budget", "4"
        };
        Config c1 = Config::parse(9, const_cast<char**>(argv1));
        check_true(c1.denoiser_mode == DenoiserMode::Upways, "--denoiser upways selects Upways");
        check_true(c1.capture_channels == 48u, "--capture-channels 48 (PTTD v7) accepted");
        check_true(c1.adaptive_ray_budget_max == 4u, "--adaptive-ray-budget 4 parsed");

        const char* argv2[] = { "pathways", "--scaler", "upways", "--upways-precision", "fp8", "--upways-band-halo=18" };
        Config c2 = Config::parse(6, const_cast<char**>(argv2));
        check_true(c2.isUpwaysSuperResActive(), "--scaler upways sets isUpwaysSuperResActive true");
        check_true(c2.upways_precision == UpwaysPrecision::Fp8, "--upways-precision fp8 selects Fp8");
        check_true(c2.upways_band_halo == 20u, "--upways-band-halo=18 aligns to 20");

        bool deckRejected = false;
        try {
            const char* avDeck[] = { "pathways", "--upways-model", "deck-lite" };
            (void)Config::parse(3, const_cast<char**>(avDeck));
        } catch (const std::exception&) {
            deckRejected = true;
        }
        check_true(deckRejected, "--upways-model deck-lite is rejected (Vulkan 1.4+ only)");

        bool v6Rejected = false;
        try {
            const char* avV6[] = { "pathways", "--upways-model", "v6" };
            (void)Config::parse(3, const_cast<char**>(avV6));
        } catch (const std::exception&) {
            v6Rejected = true;
        }
        check_true(v6Rejected, "--upways-model v6 is rejected after SanaFlow purge");

        const char* argvCl[] = {
            "pathways", "--capture-ml-data", "cap_out", "--adaptive-ray-budget=4",
            "--adaptive-demand-dir", "demand_in", "--adaptive-demand-lockstep",
            "--capture-skip-reference"
        };
        Config cCl = Config::parse(8, const_cast<char**>(argvCl));
        check_true(cCl.capture_training_data_dir == "cap_out", "--capture-ml-data alias parsed");
        check_true(cCl.adaptive_ray_budget_max == 4u, "--adaptive-ray-budget=4 parsed");
        check_true(cCl.adaptive_demand_dir == "demand_in", "--adaptive-demand-dir parsed");
        check_true(cCl.adaptive_demand_wait_ms == 60000u, "--adaptive-demand-lockstep sets 60000 ms timeout");
        check_true(cCl.capture_skip_reference, "--capture-skip-reference parsed");

        const char* argvV8[] = { "pathways", "--upways-model", "v8" };
        Config cV8 = Config::parse(3, const_cast<char**>(argvV8));
        check_true(cV8.upways_model == UpwaysModel::V8, "--upways-model v8 selects UpwaysModel::V8");

        const char* argvV8Exp[] = { "pathways", "--upways-model", "v8-exp12a" };
        Config cV8Exp = Config::parse(3, const_cast<char**>(argvV8Exp));
        check_true(cV8Exp.upways_model == UpwaysModel::V8, "--upways-model v8-exp12a selects UpwaysModel::V8");

        // CPU check: unjittered primary ray algebra matching hr_primary_guide.comp
        {
            const glm::mat4 proj = glm::perspective(glm::radians(50.0f), 16.0f / 9.0f, 0.1f, 100.0f);
            const glm::mat4 projInv = glm::inverse(proj);
            const glm::vec2 ndcJitter(0.0025f, -0.0040f);
            const glm::vec2 unjitNdc(0.35f, -0.22f);
            const glm::vec2 dJittered = unjitNdc + ndcJitter;
            const glm::vec4 refTarget = projInv * glm::vec4(unjitNdc, 1.0f, 1.0f);
            const glm::vec3 refDir = glm::normalize(glm::vec3(refTarget) / refTarget.w);
            const glm::vec4 recTarget = projInv * glm::vec4(dJittered.x - ndcJitter.x, dJittered.y - ndcJitter.y, 1.0f, 1.0f);
            const glm::vec3 recDir = glm::normalize(glm::vec3(recTarget) / recTarget.w);
            const float maxErr = std::max({ std::abs(refDir.x - recDir.x), std::abs(refDir.y - recDir.y), std::abs(refDir.z - recDir.z) });
            check_true(maxErr < 1e-6f, "Unjittered ray algebra projInverse * vec4(d - ndcJitter, 1, 1) exact (<1e-6)");
        }

        // Test UpwaysPipeline::parseAdaptiveDemandFile across Raw R8, FP16, FP32, and PTTD 1-ch FP16
        const auto scratchDir = std::filesystem::current_path() / "build_test_demand_scratch";
        std::filesystem::create_directories(scratchDir);
        constexpr uint32_t DW = 4u, DH = 2u;
        const std::vector<uint8_t> refR8 = { 0u, 64u, 128u, 255u, 255u, 0u, 191u, 128u };
        {
            const auto pR8 = (scratchDir / "frame_00001_demand.bin").string();
            std::ofstream out(pR8, std::ios::binary);
            out.write(reinterpret_cast<const char*>(refR8.data()), static_cast<std::streamsize>(refR8.size()));
            out.close();
            std::vector<uint8_t> loaded;
            check_true(UpwaysPipeline::parseAdaptiveDemandFile(pR8, DW, DH, loaded) && loaded == refR8,
                       "parseAdaptiveDemandFile parses raw R8_UNORM uint8 demand map");
        }
        {
            const auto pFp16 = (scratchDir / "demand_fp16.bin").string();
            std::vector<uint16_t> fp16(DW * DH);
            for (size_t i = 0; i < fp16.size(); ++i) {
                fp16[i] = glm::packHalf1x16(static_cast<float>(refR8[i]) / 255.0f);
            }
            std::ofstream out(pFp16, std::ios::binary);
            out.write(reinterpret_cast<const char*>(fp16.data()), static_cast<std::streamsize>(fp16.size() * sizeof(uint16_t)));
            out.close();
            std::vector<uint8_t> loaded;
            check_true(UpwaysPipeline::parseAdaptiveDemandFile(pFp16, DW, DH, loaded) && loaded == refR8,
                       "parseAdaptiveDemandFile parses raw float16 demand map");
        }
        {
            const auto pFp32 = (scratchDir / "demand_fp32.bin").string();
            std::vector<float> fp32(DW * DH);
            for (size_t i = 0; i < fp32.size(); ++i) {
                fp32[i] = static_cast<float>(refR8[i]) / 255.0f;
            }
            std::ofstream out(pFp32, std::ios::binary);
            out.write(reinterpret_cast<const char*>(fp32.data()), static_cast<std::streamsize>(fp32.size() * sizeof(float)));
            out.close();
            std::vector<uint8_t> loaded;
            check_true(UpwaysPipeline::parseAdaptiveDemandFile(pFp32, DW, DH, loaded) && loaded == refR8,
                       "parseAdaptiveDemandFile parses raw float32 demand map");
        }
        {
            const auto pPttd = (scratchDir / "demand_pttd.bin").string();
            uint8_t hdr[64]{};
            std::memcpy(hdr + 0u, "PTTD", 4u);
            const uint32_t ver = 7u, w = DW, h = DH, ch = 1u, dt = 0u;
            std::memcpy(hdr + 4u, &ver, 4u);
            std::memcpy(hdr + 8u, &w, 4u);
            std::memcpy(hdr + 12u, &h, 4u);
            std::memcpy(hdr + 16u, &ch, 4u);
            std::memcpy(hdr + 20u, &dt, 4u);
            std::vector<uint16_t> fp16(DW * DH);
            for (size_t i = 0; i < fp16.size(); ++i) {
                fp16[i] = glm::packHalf1x16(static_cast<float>(refR8[i]) / 255.0f);
            }
            std::ofstream out(pPttd, std::ios::binary);
            out.write(reinterpret_cast<const char*>(hdr), 64);
            out.write(reinterpret_cast<const char*>(fp16.data()), static_cast<std::streamsize>(fp16.size() * sizeof(uint16_t)));
            out.close();
            std::vector<uint8_t> loaded;
            check_true(UpwaysPipeline::parseAdaptiveDemandFile(pPttd, DW, DH, loaded) && loaded == refR8,
                       "parseAdaptiveDemandFile parses PTTD 1-ch FP16 demand map");
        }
        std::filesystem::remove_all(scratchDir);
    }

    // 4. SPIR-V Shader Validation
    std::cout << "[TEST 4] SPIR-V Header Verification (Passthrough & Band-Parallel Shaders)..." << std::endl;
    {
        const char* upwaysShaders[] = {
            "upways_passthrough.comp.spv",
            "upways_band_pack.comp.spv",
            "upways_band_stitch.comp.spv",
            "upways_student_pre.comp.spv",
            "upways_student_dw_l0.comp.spv",
            "upways_student_dw_l1.comp.spv",
            "upways_student_pw1.comp.spv",
            "upways_student_l1_fused.comp.spv",
            "upways_student_l0_fused.comp.spv",
            "upways_student_atrous1.comp.spv",
            "upways_student_lr_update.comp.spv",
            "upways_student_lr_okmoments.comp.spv",
            "upways_student_hr_resolve.comp.spv",
            "tonemap_aces.comp.spv",
        };
        for (const char* sname : upwaysShaders) {
            const auto spv = loadSpv(sname);
            if (!validateSpirv(spv)) {
                std::cerr << "[FAIL] Invalid/missing SPIR-V: " << sname << std::endl;
                ++g_failures;
            }
        }
    }

    // 5. Live Headless GPU 1 Execution (UpwaysPipeline + Closed-Loop WavefrontPipeline Adaptive Ray Budget)
    const uint32_t hwGpuCount = countHardwareVulkan14Gpus();
    if (hwGpuCount > 0u) {
        const uint32_t targetGpu = (hwGpuCount >= 2u) ? 1u : 0u;
        std::cout << "[TEST 5] Live GPU " << targetGpu << " UpwaysPipeline Passthrough, DRS, Band-Parallel & Adaptive Ray Budget..." << std::endl;

        {
            Config cfg;
            cfg.headless = true;
            cfg.validation_layers = true;
            cfg.gpu_index = targetGpu;

            VulkanContext vkCtx(cfg, VK_NULL_HANDLE, "Upways Vulkan 1.4+ GPU Test");
            VkDevice device = vkCtx.getDevice();
            VmaAllocator allocator = vkCtx.getAllocator();
            VkQueue queue = vkCtx.getGraphicsQueue();

            check_true(vkCtx.supportsUpwaysWmma() && vkCtx.supportsUpways(),
                       "VulkanContext::supportsUpways() strictly reflects Wave32 VK_KHR_cooperative_matrix support");

            const UpwaysComputePrecision prec = UpwaysPipeline::selectPrecision(
                vkCtx.getPhysicalDevice(), UpwaysPrecision::Auto, vkCtx.getInstance()
            );
            const auto passSpv = loadSpv("upways_passthrough.comp.spv");
            check_true(!passSpv.empty(), "upways_passthrough.comp.spv loaded");

            VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            cpInfo.queueFamilyIndex = vkCtx.getGraphicsQueueFamily();
            VkCommandPool cmdPool = VK_NULL_HANDLE;
            check_true(vkCreateCommandPool(device, &cpInfo, nullptr, &cmdPool) == VK_SUCCESS, "Create cmdPool");

            VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbAlloc.commandPool = cmdPool;
            cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbAlloc.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            check_true(vkAllocateCommandBuffers(device, &cbAlloc, &cmd) == VK_SUCCESS, "Allocate cmd");

            const VkDeviceSize maxReadBytes = 512ULL * 512ULL * 4ULL * sizeof(uint16_t);
            Buffer readbackBuf(
                allocator, maxReadBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
            );
            Buffer bandReadbackBuf(
                allocator, maxReadBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
            );

            VkCommandBufferBeginInfo beginInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

            std::vector<std::unique_ptr<Buffer>> stagingKeepAlive;
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &beginInfo);

            const UpwaysBandSplit bandSplit = computeUpwaysBandSplit(256u, 512u, 24u);
            GpuGbufferSet g64Tex = createPopulatedGbufferSet(device, allocator, cmd, 64u, 64u, stagingKeepAlive, true);
            GpuGbufferSet g48Tex = createPopulatedGbufferSet(device, allocator, cmd, 48u, 48u, stagingKeepAlive, true);
            GpuGbufferSet g256Full = createPopulatedGbufferSet(device, allocator, cmd, 256u, 256u, stagingKeepAlive, true, 0u, 256u);
            GpuGbufferSet g256Top  = createPopulatedGbufferSet(device, allocator, cmd, 256u, bandSplit.topLrH, stagingKeepAlive, true, 0u, 256u);
            GpuGbufferSet g256Bot  = createPopulatedGbufferSet(device, allocator, cmd, 256u, bandSplit.botLrH, stagingKeepAlive, true, bandSplit.botLrY0, 256u);

            VkMemoryBarrier2 initBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
            initBar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            initBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            initBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            initBar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &initBar;
            vkCmdPipelineBarrier2(cmd, &dep);
            vkEndCommandBuffer(cmd);

            VkSubmitInfo upSub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
            upSub.commandBufferCount = 1;
            upSub.pCommandBuffers = &cmd;
            check_true(vkQueueSubmit(queue, 1, &upSub, VK_NULL_HANDLE) == VK_SUCCESS, "Upload G-buffers");
            vkQueueWaitIdle(queue);
            stagingKeepAlive.clear();

            const glm::vec3 skyRgb(0.2f, 0.4f, 0.8f);
            GpuGbufferSet gEdge = createSkyDielectricEdgeGbufferSet(device, allocator, queue, cmd, skyRgb);

            auto bindGbuf = [](UpwaysPipeline& pipe, const GpuGbufferSet& g) {
                pipe.updateDescriptors(
                    g.irr->getImageView(),
                    g.primGuide->getImageView(),
                    g.surfaceMv->getImageView(),
                    g.diffHitDist->getImageView(),
                    g.specVmv->getImageView(),
                    g.skipCompact->getImageView()
                );
            };

            auto submitFrame = [&](UpwaysPipeline& pipe, uint32_t frameIdx, bool resetHist,
                                   glm::vec2 jit, bool readbackOut,
                                   const UpwaysBandParams& band = {}, Buffer* dstBuf = nullptr) {
                vkResetCommandBuffer(cmd, 0);
                vkBeginCommandBuffer(cmd, &beginInfo);
                pipe.recordFrame(cmd, frameIdx, resetHist, jit, false, false, 1.0f, band);
                if (readbackOut) {
                    Buffer& outRb = dstBuf ? *dstBuf : readbackBuf;
                    VkMemoryBarrier2 outBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    outBar.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    outBar.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                    outBar.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    outBar.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    VkDependencyInfo rbDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    rbDep.memoryBarrierCount = 1;
                    rbDep.pMemoryBarriers = &outBar;
                    vkCmdPipelineBarrier2(cmd, &rbDep);

                    VkBufferImageCopy region{};
                    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                    region.imageExtent = { pipe.getOutputWidth(), pipe.getOutputFullHeight(), 1 };
                    vkCmdCopyImageToBuffer(
                        cmd, pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL,
                        outRb.getBuffer(), 1, &region
                    );
                }
                vkEndCommandBuffer(cmd);
                VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &cmd;
                check_true(vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit Upways frame");
                vkQueueWaitIdle(queue);
            };

            // 5a. 2x SR, DRS, Sky/Dielectric & R8_UNORM Adaptive Ray Budget Ownership
            {
                UpwaysPipeline pipe(
                    device, vkCtx.getPhysicalDevice(), allocator,
                    64u, 64u, 128u, 128u,
                    passSpv, "", true, VK_FORMAT_R16G16B16A16_SFLOAT, prec
                );
                check_true(pipe.isInitialized(), "UpwaysPipeline initialized");
                check_true(pipe.getAdaptiveRayBudgetImage() != nullptr &&
                           pipe.getAdaptiveRayBudgetImage()->getFormat() == VK_FORMAT_R8_UNORM &&
                           pipe.getAdaptiveRayBudgetView() != VK_NULL_HANDLE,
                           "UpwaysPipeline owns VK_FORMAT_R8_UNORM adaptive_ray_budget image & view");

                bindGbuf(pipe, g64Tex);
                submitFrame(pipe, 0u, true,  {  0.0f,  0.0f }, false);
                submitFrame(pipe, 1u, false, {  0.25f, -0.25f }, false);
                submitFrame(pipe, 2u, false, { -0.25f,  0.25f }, true);
                check_true(pipe.getLastPassTimings().valid, "UpwaysPipeline VkQueryPool timings valid");

                // Verify default adaptive_ray_budget is 0 everywhere when write is disabled
                Buffer r8Rb(allocator, 64ULL * 64ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                auto readAdaptiveBudget = [&]() -> std::vector<uint8_t> {
                    vkResetCommandBuffer(cmd, 0);
                    vkBeginCommandBuffer(cmd, &beginInfo);
                    VkBufferImageCopy r{};
                    r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                    r.imageExtent = { pipe.getInputWidth(), pipe.getInputHeight(), 1 };
                    vkCmdCopyImageToBuffer(cmd, pipe.getAdaptiveRayBudgetImage()->getImage(),
                                           VK_IMAGE_LAYOUT_GENERAL, r8Rb.getBuffer(), 1, &r);
                    vkEndCommandBuffer(cmd);
                    VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    sub.commandBufferCount = 1;
                    sub.pCommandBuffers = &cmd;
                    vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE);
                    vkQueueWaitIdle(queue);
                    r8Rb.invalidate();
                    const uint8_t* p = static_cast<const uint8_t*>(r8Rb.map());
                    std::vector<uint8_t> v(static_cast<size_t>(pipe.getInputWidth()) * pipe.getInputHeight(), 255u);
                    if (p) {
                        std::memcpy(v.data(), p, v.size());
                        r8Rb.unmap();
                    }
                    return v;
                };

                const auto zeroBudget = readAdaptiveBudget();
                const bool allZeroDefault = std::all_of(zeroBudget.begin(), zeroBudget.end(), [](uint8_t b) { return b == 0u; });
                check_true(allZeroDefault, "Default R8_UNORM adaptive_ray_budget is zero-cleared (0 extra rays)");

                // VerifyLR-only DRS preserves HR display image
                Image* preOut = pipe.getOutputImage();
                pipe.resize(48u, 48u, 128u, 128u, true);
                check_true(pipe.getOutputImage() == preOut && !pipe.isHistoryValid(),
                           "DRS preserves HR output image & resets history");
                bindGbuf(pipe, g48Tex);
                submitFrame(pipe, 3u, false, { 0.0f, 0.0f }, true);

                // Sky & Transmissive Dielectric Edge + Adaptive Demand Write
                pipe.resize(64u, 64u, 64u, 64u, false);
                pipe.setWriteAdaptiveRayBudget(true);
                bindGbuf(pipe, gEdge);
                submitFrame(pipe, 4u, true, { 0.0f, 0.0f }, true);

                readbackBuf.invalidate();
                const uint16_t* edgeH = static_cast<const uint16_t*>(readbackBuf.map());
                check_true(edgeH != nullptr, "Map sky/dielectric readback");
                if (edgeH) {
                    bool skyExact = true;
                    bool dielExact = true;
                    for (uint32_t y = 0; y < 64u; ++y) {
                        for (uint32_t x = 0; x < 64u; ++x) {
                            const size_t idx = (static_cast<size_t>(y) * 64u + x) * 4u;
                            const float r = glm::unpackHalf1x16(edgeH[idx + 0]);
                            const float g = glm::unpackHalf1x16(edgeH[idx + 1]);
                            const float b = glm::unpackHalf1x16(edgeH[idx + 2]);
                            if (y < 32u) {
                                if (std::abs(r - skyRgb.r) > 0.01f || std::abs(g - skyRgb.g) > 0.01f || std::abs(b - skyRgb.b) > 0.01f) {
                                    skyExact = false;
                                }
                            } else {
                                // 0.5*1.0 + 0.1*0.2 + 0.1 = 0.62
                                if (std::abs(r - 0.62f) > 0.02f || std::abs(g - 0.62f) > 0.02f || std::abs(b - 0.62f) > 0.02f) {
                                    dielExact = false;
                                }
                            }
                        }
                    }
                    readbackBuf.unmap();
                    check_true(skyExact && dielExact, "Passthrough sky bypass & dielectric radiance reconstruction exact");
                }

                const auto edgeBudget = readAdaptiveBudget();
                bool skyZeroDemand = true;
                bool dielHighDemand = true;
                for (uint32_t y = 0; y < 64u; ++y) {
                    for (uint32_t x = 0; x < 64u; ++x) {
                        const uint8_t d = edgeBudget[static_cast<size_t>(y) * 64u + x];
                        if (y < 32u) {
                            if (d != 0u) skyZeroDemand = false;
                        } else {
                            if (d < 150u) dielHighDemand = false;
                        }
                    }
                }
                check_true(skyZeroDemand && dielHighDemand,
                           "Adaptive ray budget assigns 0 demand to sky and high demand to transmissive glossy dielectric");
            }

            // 5b. Fused mGPU Band-Parallel Seam Parity (2x SR)
            {
                const VkDeviceSize packedBytes = 512ULL * (512ULL - bandSplit.splitHrY) * 4ULL;
                Buffer packedBuf(allocator, packedBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                 VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                Buffer packedHost(allocator, packedBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);

                UpwaysPipeline fullP(device, vkCtx.getPhysicalDevice(), allocator, 256u, 256u, 512u, 512u, passSpv, "", true, VK_FORMAT_R16G16B16A16_SFLOAT, prec, 512u);
                UpwaysPipeline topP(device, vkCtx.getPhysicalDevice(), allocator, 256u, bandSplit.topLrH, 512u, bandSplit.topHrH, passSpv, "", true, VK_FORMAT_R16G16B16A16_SFLOAT, prec, 512u);
                UpwaysPipeline botP(device, vkCtx.getPhysicalDevice(), allocator, 256u, bandSplit.botLrH, 512u, bandSplit.botHrH, passSpv, "", true, VK_FORMAT_R16G16B16A16_SFLOAT, prec, bandSplit.botHrH);
                bindGbuf(fullP, g256Full);
                bindGbuf(topP, g256Top);
                bindGbuf(botP, g256Bot);
                botP.setBandPackTargets(packedBuf.getBuffer(), packedBytes);

                const UpwaysBandParams topBandSr{ 0u, 0u, 256u, 512u, 0u, bandSplit.splitHrY, false, 0u };
                const UpwaysBandParams botBandSr{
                    bandSplit.botLrY0, bandSplit.botHrY0, 256u, 512u,
                    bandSplit.splitHrY - bandSplit.botHrY0, bandSplit.botHrH, true, 0u
                };
                submitFrame(fullP, 0u, true, { 0.0f, 0.0f }, true, {}, &readbackBuf);
                submitFrame(topP,  0u, true, { 0.0f, 0.0f }, true, topBandSr, &bandReadbackBuf);
                submitFrame(botP,  0u, true, { 0.0f, 0.0f }, false, botBandSr);

                vkResetCommandBuffer(cmd, 0);
                vkBeginCommandBuffer(cmd, &beginInfo);
                VkBufferCopy bc{ 0u, 0u, packedBytes };
                vkCmdCopyBuffer(cmd, packedBuf.getBuffer(), packedHost.getBuffer(), 1, &bc);
                vkEndCommandBuffer(cmd);
                VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &cmd;
                vkQueueSubmit(queue, 1, &sub, VK_NULL_HANDLE);
                vkQueueWaitIdle(queue);

                readbackBuf.invalidate();
                bandReadbackBuf.invalidate();
                packedHost.invalidate();
                const uint16_t* fullH = static_cast<const uint16_t*>(readbackBuf.map());
                const uint16_t* topH  = static_cast<const uint16_t*>(bandReadbackBuf.map());
                const uint32_t* botPacked = static_cast<const uint32_t*>(packedHost.map());
                if (fullH && topH && botPacked) {
                    float maxDiff = 0.0f;
                    for (uint32_t y = 0; y < 512u; ++y) {
                        for (uint32_t x = 0; x < 512u; ++x) {
                            const size_t off = (static_cast<size_t>(y) * 512u + x) * 4u;
                            const glm::vec3 fRgb(
                                glm::unpackHalf1x16(fullH[off + 0]),
                                glm::unpackHalf1x16(fullH[off + 1]),
                                glm::unpackHalf1x16(fullH[off + 2])
                            );
                            glm::vec3 bRgb;
                            if (y < bandSplit.splitHrY) {
                                bRgb = glm::vec3(
                                    glm::unpackHalf1x16(topH[off + 0]),
                                    glm::unpackHalf1x16(topH[off + 1]),
                                    glm::unpackHalf1x16(topH[off + 2])
                                );
                            } else {
                                bRgb = unpackRGB9E5Cpu(botPacked[static_cast<size_t>(y - bandSplit.splitHrY) * 512u + x]);
                            }
                            maxDiff = std::max(maxDiff, glm::length(fRgb - bRgb));
                        }
                    }
                    check_true(maxDiff < 0.005f, "mGPU Band-Parallel 2x SR stitched output matches full-screen within RGB9E5 precision");
                }
                if (fullH) readbackBuf.unmap();
                if (topH) bandReadbackBuf.unmap();
                if (botPacked) packedHost.unmap();
            }

            // 5c. Live 10-pass UpwaysStudent Wave32 FP16 WMMA + DRS Resize + Adaptive Ray Budget
            {
                const auto stShaders = UpwaysPipeline::loadStudentShaders(loadSpv);
                const std::string weightsPath = UpwaysPipeline::resolveStudentWeightsPath("");
                check_true(stShaders.valid(), "All 10 UpwaysStudent SPIR-V binaries loaded");
                check_true(!weightsPath.empty(), "Standalone UWSW student weights located");
                if (stShaders.valid() && !weightsPath.empty()) {
                    UpwaysPipeline stPipe(
                        device, vkCtx.getPhysicalDevice(), allocator,
                        64u, 64u, 128u, 128u,
                        passSpv, weightsPath, true,
                        VK_FORMAT_R16G16B16A16_SFLOAT, prec, 128u,
                        stShaders, UpwaysModel::Student
                    );
                    check_true(stPipe.isInitialized(), "UpwaysStudent pipeline initialized");
                    check_true(stPipe.getModel() == UpwaysModel::Student, "UpwaysPipeline reports UpwaysModel::Student");
                    check_true(stPipe.getPrecision() == UpwaysComputePrecision::Fp16, "UpwaysStudent uses Wave32 FP16 precision");

                    bindGbuf(stPipe, g64Tex);
                    stPipe.setWriteAdaptiveRayBudget(true);

                    Buffer stHrRb(allocator, 128ULL * 128ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    Buffer stLrRb(allocator, 64ULL * 64ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    Buffer stBudRb(allocator, 64ULL * 64ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);

                    const glm::mat4 v0(1.0f);
                    glm::mat4 v1(1.0f);
                    v1[3] = glm::vec4(0.05f, 0.0f, 0.0f, 1.0f);
                    const UpwaysCameraMotion cam0 = makeUpwaysCameraMotion(v0, v0, 0.5f, 1.0f, { 0.0f, 0.0f });
                    const UpwaysCameraMotion cam1 = makeUpwaysCameraMotion(v1, v0, 0.5f, 1.0f, { 0.25f, -0.25f });

                    for (uint32_t f = 0u; f < 3u; ++f) {
                        vkResetCommandBuffer(cmd, 0);
                        vkBeginCommandBuffer(cmd, &beginInfo);
                        const glm::vec2 jit = (f == 0u) ? glm::vec2(0.0f) : ((f == 1u) ? glm::vec2(0.25f, -0.25f) : glm::vec2(-0.25f, 0.25f));
                        stPipe.recordFrame(cmd, f, f == 0u, jit, false, false, 1.0f, {}, (f == 0u) ? cam0 : cam1);
                        if (f == 2u) {
                            VkBufferImageCopy rHr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 128u, 128u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, stPipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, stHrRb.getBuffer(), 1u, &rHr);
                            VkBufferImageCopy rLr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 64u, 64u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, stPipe.getCleanRadLrImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, stLrRb.getBuffer(), 1u, &rLr);
                            vkCmdCopyImageToBuffer(cmd, stPipe.getAdaptiveRayBudgetImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, stBudRb.getBuffer(), 1u, &rLr);
                        }
                        vkEndCommandBuffer(cmd);
                        VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                        sub.commandBufferCount = 1u;
                        sub.pCommandBuffers = &cmd;
                        check_true(vkQueueSubmit(queue, 1u, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit UpwaysStudent frame");
                        vkQueueWaitIdle(queue);
                    }
                    check_true(stPipe.getLastPassTimings().valid, "UpwaysStudent VkQueryPool timings valid");

                    stHrRb.invalidate();
                    stLrRb.invalidate();
                    stBudRb.invalidate();
                    const uint16_t* hrP = static_cast<const uint16_t*>(stHrRb.map());
                    const uint16_t* lrP = static_cast<const uint16_t*>(stLrRb.map());
                    const uint8_t*  bdP = static_cast<const uint8_t*>(stBudRb.map());
                    bool hrOk = (hrP != nullptr), lrOk = (lrP != nullptr), budOk = (bdP != nullptr);
                    double hrSum = 0.0;
                    if (hrP) {
                        for (size_t i = 0; i < 128ULL * 128ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(hrP[i]);
                            if (!std::isfinite(v) || v < 0.0f) hrOk = false;
                            if ((i & 3ULL) < 3ULL) hrSum += v;
                        }
                        stHrRb.unmap();
                    }
                    if (lrP) {
                        for (size_t i = 0; i < 64ULL * 64ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(lrP[i]);
                            if (!std::isfinite(v) || v < 0.0f) lrOk = false;
                        }
                        stLrRb.unmap();
                    }
                    uint32_t nonZeroBud = 0u;
                    if (bdP) {
                        for (size_t i = 0; i < 64ULL * 64ULL; ++i) {
                            if (bdP[i] > 0u) ++nonZeroBud;
                        }
                        stBudRb.unmap();
                    }
                    check_true(hrOk && hrSum > 100.0, "UpwaysStudent HR output is finite and non-zero");
                    check_true(lrOk, "UpwaysStudent LR clean radiance is finite and non-negative");
                    check_true(budOk && nonZeroBud > 0u, "UpwaysStudent writes non-zero R8_UNORM adaptive ray demand");

                    // Test DRS resize to non-16-aligned L1 strides (80x48 -> 160x96, then 96x54 -> 192x108)
                    vkResetCommandBuffer(cmd, 0);
                    vkBeginCommandBuffer(cmd, &beginInfo);
                    GpuGbufferSet g80 = createPopulatedGbufferSet(device, allocator, cmd, 80u, 48u, stagingKeepAlive, true);
                    GpuGbufferSet g96 = createPopulatedGbufferSet(device, allocator, cmd, 96u, 54u, stagingKeepAlive, true);
                    VkMemoryBarrier2 rsBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    rsBar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    rsBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    rsBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rsBar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                    VkDependencyInfo rsDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    rsDep.memoryBarrierCount = 1u;
                    rsDep.pMemoryBarriers = &rsBar;
                    vkCmdPipelineBarrier2(cmd, &rsDep);
                    vkEndCommandBuffer(cmd);
                    VkSubmitInfo rsSub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    rsSub.commandBufferCount = 1u;
                    rsSub.pCommandBuffers = &cmd;
                    check_true(vkQueueSubmit(queue, 1u, &rsSub, VK_NULL_HANDLE) == VK_SUCCESS, "Upload DRS G-buffers");
                    vkQueueWaitIdle(queue);
                    stagingKeepAlive.clear();

                    stPipe.resize(80u, 48u, 160u, 96u, true, 96u);
                    bindGbuf(stPipe, g80);
                    submitFrame(stPipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(stPipe, 1u, false, { 0.25f, 0.0f }, false);

                    stPipe.resize(96u, 54u, 192u, 108u, true, 108u);
                    bindGbuf(stPipe, g96);
                    submitFrame(stPipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(stPipe, 1u, false, { -0.25f, 0.25f }, false);
                }
            }

            // 5d. Live UpwaysV8 (Exp 12a, UWSW v3) Wave32 FP16 WMMA + HrPrimaryGuide + DRS Resize + Adaptive Ray Budget
            std::cout << "[TEST 5d] Live GPU " << targetGpu << " UpwaysV8 (Exp 12a) + HrPrimaryGuide + DRS + Adaptive Budget..." << std::endl;
            {
                const auto v8Shaders = UpwaysPipeline::loadStudentShaders(loadSpv);
                const std::string v8WeightsPath = UpwaysPipeline::resolveV8WeightsPath("");
                check_true(v8Shaders.validV8(), "All UpwaysV8 SPIR-V binaries loaded");
                check_true(!v8WeightsPath.empty(), "Standalone UWSW v3 V8 weights located");
                if (v8Shaders.validV8() && !v8WeightsPath.empty()) {
                    const VkImageUsageFlags hrUsage =
                        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                    auto makeHrGuideSet = [&](uint32_t w, uint32_t h) {
                        struct HrSet {
                            std::unique_ptr<Image> pg, mv, skip;
                        } hs;
                        hs.pg = std::make_unique<Image>(device, allocator, w, h, VK_FORMAT_R32G32B32A32_UINT, hrUsage);
                        hs.mv = std::make_unique<Image>(device, allocator, w, h, VK_FORMAT_R32_UINT, hrUsage);
                        hs.skip = std::make_unique<Image>(device, allocator, w, h, VK_FORMAT_R32_UINT, hrUsage);
                        const size_t n = static_cast<size_t>(w) * h;
                        std::vector<uint32_t> pgData(n * 4u, 0u), mvData(n, 0u), skData(n, 0u);
                        const uint32_t z16 = glm::packHalf2x16(glm::vec2(2.1f, 0.0f)) & 0xFFFFu;
                        for (size_t i = 0; i < n; ++i) {
                            pgData[i * 4u + 0u] = packOct32Cpu(glm::vec3(0.0f, 0.0f, 1.0f));
                            pgData[i * 4u + 1u] = z16;
                            pgData[i * 4u + 2u] = glm::packUnorm4x8(glm::vec4(0.6f, 0.5f, 0.4f, 0.35f));
                        }
                        std::vector<std::unique_ptr<Buffer>> stgKeep;
                        vkResetCommandBuffer(cmd, 0);
                        vkBeginCommandBuffer(cmd, &beginInfo);
                        auto up = [&](Image& img, const void* ptr, VkDeviceSize bytes) {
                            auto s = std::make_unique<Buffer>(allocator, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                              VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                            s->copyFrom(ptr, bytes);
                            img.transitionLayout(cmd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_NONE, 0,
                                                 VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                            VkBufferImageCopy r{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { w, h, 1u } };
                            vkCmdCopyBufferToImage(cmd, s->getBuffer(), img.getImage(), VK_IMAGE_LAYOUT_GENERAL, 1u, &r);
                            stgKeep.push_back(std::move(s));
                        };
                        up(*hs.pg, pgData.data(), n * 16u);
                        up(*hs.mv, mvData.data(), n * 4u);
                        up(*hs.skip, skData.data(), n * 4u);
                        VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                        VkDependencyInfo d{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                        d.memoryBarrierCount = 1u; d.pMemoryBarriers = &mb;
                        vkCmdPipelineBarrier2(cmd, &d);
                        vkEndCommandBuffer(cmd);
                        VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                        s.commandBufferCount = 1u; s.pCommandBuffers = &cmd;
                        check_true(vkQueueSubmit(queue, 1u, &s, VK_NULL_HANDLE) == VK_SUCCESS, "Upload V8 HR guides");
                        vkQueueWaitIdle(queue);
                        return hs;
                    };

                    auto hr128 = makeHrGuideSet(128u, 128u);
                    auto hr160 = makeHrGuideSet(160u, 96u);
                    auto hr192 = makeHrGuideSet(192u, 108u);

                    UpwaysPipeline v8Pipe(
                        device, vkCtx.getPhysicalDevice(), allocator,
                        64u, 64u, 128u, 128u,
                        passSpv, v8WeightsPath, true,
                        VK_FORMAT_R16G16B16A16_SFLOAT, prec, 128u,
                        v8Shaders, UpwaysModel::V8
                    );
                    check_true(v8Pipe.isInitialized(), "UpwaysV8 pipeline initialized");
                    check_true(v8Pipe.getModel() == UpwaysModel::V8, "UpwaysPipeline reports UpwaysModel::V8");
                    check_true(v8Pipe.getPrecision() == UpwaysComputePrecision::Fp16, "UpwaysV8 uses Wave32 FP16 precision");

                    bindGbuf(v8Pipe, g64Tex);
                    v8Pipe.updateHrGuideDescriptors(hr128.pg->getImageView(), hr128.mv->getImageView(), hr128.skip->getImageView());
                    v8Pipe.setWriteAdaptiveRayBudget(true);

                    Buffer v8HrRb(allocator, 128ULL * 128ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    Buffer v8BudRb(allocator, 64ULL * 64ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    for (uint32_t f = 0u; f < 3u; ++f) {
                        vkResetCommandBuffer(cmd, 0);
                        vkBeginCommandBuffer(cmd, &beginInfo);
                        const glm::vec2 jit = (f == 0u) ? glm::vec2(0.0f) : ((f == 1u) ? glm::vec2(0.25f, -0.25f) : glm::vec2(-0.25f, 0.25f));
                        v8Pipe.recordFrame(cmd, f, f == 0u, jit, false, false, 1.0f);
                        if (f == 2u) {
                            VkMemoryBarrier2 rb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                            rb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                            rb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
                            rb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                            rb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                            VkDependencyInfo rd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                            rd.memoryBarrierCount = 1u; rd.pMemoryBarriers = &rb;
                            vkCmdPipelineBarrier2(cmd, &rd);
                            VkBufferImageCopy rHr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 128u, 128u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, v8Pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, v8HrRb.getBuffer(), 1u, &rHr);
                            VkBufferImageCopy rBd{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 64u, 64u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, v8Pipe.getAdaptiveRayBudgetImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, v8BudRb.getBuffer(), 1u, &rBd);
                        }
                        vkEndCommandBuffer(cmd);
                        VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                        s.commandBufferCount = 1u; s.pCommandBuffers = &cmd;
                        check_true(vkQueueSubmit(queue, 1u, &s, VK_NULL_HANDLE) == VK_SUCCESS, "Submit UpwaysV8 frame");
                        vkQueueWaitIdle(queue);
                    }
                    check_true(v8Pipe.getLastPassTimings().valid, "UpwaysV8 VkQueryPool timings valid");
                    v8HrRb.invalidate();
                    v8BudRb.invalidate();
                    const uint16_t* hrP = static_cast<const uint16_t*>(v8HrRb.map());
                    const uint8_t* bdP = static_cast<const uint8_t*>(v8BudRb.map());
                    bool hrOk = (hrP != nullptr);
                    double hrSum = 0.0;
                    if (hrP) {
                        for (size_t i = 0; i < 128ULL * 128ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(hrP[i]);
                            if (!std::isfinite(v) || v < 0.0f) hrOk = false;
                            if ((i & 3ULL) < 3ULL) hrSum += v;
                        }
                        v8HrRb.unmap();
                    }
                    uint32_t nonZeroBud = 0u;
                    if (bdP) {
                        for (size_t i = 0; i < 64ULL * 64ULL; ++i) {
                            if (bdP[i] > 0u) ++nonZeroBud;
                        }
                        v8BudRb.unmap();
                    }
                    check_true(hrOk && hrSum > 100.0, "UpwaysV8 HR output is finite and non-zero");
                    check_true(nonZeroBud > 0u, "UpwaysV8 writes non-zero R8_UNORM adaptive ray demand");

                    // DRS resize: 80x48 -> 160x96, then 96x54 -> 192x108
                    vkResetCommandBuffer(cmd, 0);
                    vkBeginCommandBuffer(cmd, &beginInfo);
                    GpuGbufferSet g80 = createPopulatedGbufferSet(device, allocator, cmd, 80u, 48u, stagingKeepAlive, true);
                    GpuGbufferSet g96 = createPopulatedGbufferSet(device, allocator, cmd, 96u, 54u, stagingKeepAlive, true);
                    VkMemoryBarrier2 rsBar{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    rsBar.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    rsBar.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    rsBar.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    rsBar.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                    VkDependencyInfo rsDep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    rsDep.memoryBarrierCount = 1u; rsDep.pMemoryBarriers = &rsBar;
                    vkCmdPipelineBarrier2(cmd, &rsDep);
                    vkEndCommandBuffer(cmd);
                    VkSubmitInfo rsSub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    rsSub.commandBufferCount = 1u; rsSub.pCommandBuffers = &cmd;
                    check_true(vkQueueSubmit(queue, 1u, &rsSub, VK_NULL_HANDLE) == VK_SUCCESS, "Upload V8 DRS G-buffers");
                    vkQueueWaitIdle(queue);
                    stagingKeepAlive.clear();

                    v8Pipe.resize(80u, 48u, 160u, 96u, true, 96u);
                    bindGbuf(v8Pipe, g80);
                    v8Pipe.updateHrGuideDescriptors(hr160.pg->getImageView(), hr160.mv->getImageView(), hr160.skip->getImageView());
                    submitFrame(v8Pipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(v8Pipe, 1u, false, { 0.25f, 0.0f }, false);

                    v8Pipe.resize(96u, 54u, 192u, 108u, true, 108u);
                    bindGbuf(v8Pipe, g96);
                    v8Pipe.updateHrGuideDescriptors(hr192.pg->getImageView(), hr192.mv->getImageView(), hr192.skip->getImageView());
                    submitFrame(v8Pipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(v8Pipe, 1u, false, { -0.25f, 0.25f }, false);
                }
            }

            // 5e. Live Upways Stage 3 Spatial SSM (Auto default, UWSW v4) 1x + 2x + DRS Resize + Validation
            std::cout << "[TEST 5e] Live GPU " << targetGpu << " Upways Stage3Ssm (Auto default) 1x/2x + DRS..." << std::endl;
            {
                const auto s3Shaders = UpwaysPipeline::loadStudentShaders(loadSpv);
                const std::string s3WeightsPath = UpwaysPipeline::resolveS3WeightsPath("");
                check_true(s3Shaders.validS3(), "All Upways Stage3Ssm SPIR-V binaries loaded");
                check_true(!s3WeightsPath.empty(), "Standalone UWSW v4 Stage3Ssm weights located");
                const UpwaysModel autoModel = UpwaysPipeline::selectModel(
                    vkCtx.getPhysicalDevice(), UpwaysModel::Auto, vkCtx.getInstance()
                );
                check_true(autoModel == UpwaysModel::Stage3Ssm, "UpwaysModel::Auto resolves to Stage3Ssm");
                if (s3Shaders.validS3() && !s3WeightsPath.empty()) {
                    UpwaysPipeline s3Pipe(
                        device, vkCtx.getPhysicalDevice(), allocator,
                        64u, 64u, 128u, 128u,
                        passSpv, "", true,
                        VK_FORMAT_R16G16B16A16_SFLOAT, UpwaysComputePrecision::Fp16, 128u,
                        s3Shaders, UpwaysModel::Auto
                    );
                    check_true(s3Pipe.isInitialized() && s3Pipe.getModel() == UpwaysModel::Stage3Ssm,
                               "UpwaysPipeline(Auto) initializes Stage3Ssm");
                    bindGbuf(s3Pipe, g64Tex);
                    Buffer s3HrRb(allocator, 128ULL * 128ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    for (uint32_t f = 0u; f < 3u; ++f) {
                        vkResetCommandBuffer(cmd, 0);
                        vkBeginCommandBuffer(cmd, &beginInfo);
                        s3Pipe.recordFrame(cmd, f, f == 0u, { (f == 1u) ? 0.25f : -0.25f, (f == 2u) ? 0.25f : -0.25f }, false, false, 1.0f);
                        if (f == 2u) {
                            VkMemoryBarrier2 rb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                            rb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                            rb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                            rb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                            rb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                            VkDependencyInfo rd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                            rd.memoryBarrierCount = 1u; rd.pMemoryBarriers = &rb;
                            vkCmdPipelineBarrier2(cmd, &rd);
                            VkBufferImageCopy rHr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 128u, 128u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, s3Pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, s3HrRb.getBuffer(), 1u, &rHr);
                        }
                        vkEndCommandBuffer(cmd);
                        VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                        s.commandBufferCount = 1u; s.pCommandBuffers = &cmd;
                        check_true(vkQueueSubmit(queue, 1u, &s, VK_NULL_HANDLE) == VK_SUCCESS, "Submit Stage3Ssm 2x frame");
                        vkQueueWaitIdle(queue);
                    }
                    check_true(s3Pipe.getLastPassTimings().valid, "Stage3Ssm VkQueryPool timings valid");
                    s3HrRb.invalidate();
                    const uint16_t* hrP = static_cast<const uint16_t*>(s3HrRb.map());
                    bool hrOk = (hrP != nullptr);
                    double hrSum = 0.0;
                    if (hrP) {
                        for (size_t i = 0; i < 128ULL * 128ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(hrP[i]);
                            if (!std::isfinite(v) || v < 0.0f) hrOk = false;
                            if ((i & 3ULL) < 3ULL) hrSum += v;
                        }
                        s3HrRb.unmap();
                    }
                    check_true(hrOk && hrSum > 100.0, "Stage3Ssm 2x HR output is finite and non-zero");

                    // Native 1.0x resize check (skips HR pass cleanly)
                    s3Pipe.resize(64u, 64u, 64u, 64u, false, 64u);
                    bindGbuf(s3Pipe, g64Tex);
                    submitFrame(s3Pipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(s3Pipe, 1u, false, { 0.25f, -0.25f }, false);
                }
            }

            // 5f. Live Upways S4c-Lite RegMLP v2b (opt-in, UWSW v5) 2x + 1x + DRS Resize + Validation
            std::cout << "[TEST 5f] Live GPU " << targetGpu << " Upways S4cLiteV2b (opt-in, UWSW v5) 2x/1x + DRS..." << std::endl;
            {
                const auto s4Shaders = UpwaysPipeline::loadStudentShaders(loadSpv);
                const std::string s4WeightsPath = UpwaysPipeline::resolveS4WeightsPath("");
                check_true(s4Shaders.validS4(), "All 19 Upways S4cLiteV2b SPIR-V binaries loaded");
                check_true(!s4WeightsPath.empty(), "Standalone UWSW v5 S4cLiteV2b weights located");
                const auto discoveredModels = UpwaysPipeline::discoverAvailableModels("");
                bool foundDiscS4 = false;
                bool foundDiscS3 = false;
                for (const auto& dm : discoveredModels) {
                    if (dm.model == UpwaysModel::S4cLiteV2b && dm.uwswVersion == 5u) foundDiscS4 = true;
                    if (dm.model == UpwaysModel::Stage3Ssm && dm.uwswVersion == 4u) foundDiscS3 = true;
                }
                check_true(foundDiscS4 && foundDiscS3, "discoverAvailableModels finds both S4cLiteV2b (v5) and Stage3Ssm (v4)");
                const UpwaysModel s4Model = UpwaysPipeline::selectModel(
                    vkCtx.getPhysicalDevice(), UpwaysModel::S4cLiteV2b, vkCtx.getInstance()
                );
                check_true(s4Model == UpwaysModel::S4cLiteV2b, "Explicit S4cLiteV2b resolves to S4cLiteV2b");
                if (s4Shaders.validS4() && !s4WeightsPath.empty()) {
                    UpwaysPipeline s4Pipe(
                        device, vkCtx.getPhysicalDevice(), allocator,
                        64u, 64u, 128u, 128u,
                        passSpv, "", true,
                        VK_FORMAT_R16G16B16A16_SFLOAT, UpwaysComputePrecision::Fp16, 128u,
                        s4Shaders, UpwaysModel::S4cLiteV2b
                    );
                    check_true(s4Pipe.isInitialized() && s4Pipe.getModel() == UpwaysModel::S4cLiteV2b,
                               "UpwaysPipeline(S4cLiteV2b) initializes S4cLiteV2b");
                    check_true(s4Pipe.getPrecision() == UpwaysComputePrecision::Fp16,
                               "S4cLiteV2b uses Wave32 FP16 precision");
                    bindGbuf(s4Pipe, g64Tex);
                    Buffer s4HrRb(allocator, 128ULL * 128ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                  VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    for (uint32_t f = 0u; f < 3u; ++f) {
                        vkResetCommandBuffer(cmd, 0);
                        vkBeginCommandBuffer(cmd, &beginInfo);
                        s4Pipe.recordFrame(cmd, f, f == 0u, { (f == 1u) ? 0.25f : -0.25f, (f == 2u) ? 0.25f : -0.25f }, false, false, 1.0f);
                        if (f == 2u) {
                            VkMemoryBarrier2 rb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                            rb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                            rb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                            rb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                            rb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                            VkDependencyInfo rd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                            rd.memoryBarrierCount = 1u; rd.pMemoryBarriers = &rb;
                            vkCmdPipelineBarrier2(cmd, &rd);
                            VkBufferImageCopy rHr{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 128u, 128u, 1u } };
                            vkCmdCopyImageToBuffer(cmd, s4Pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, s4HrRb.getBuffer(), 1u, &rHr);
                        }
                        vkEndCommandBuffer(cmd);
                        VkSubmitInfo s{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                        s.commandBufferCount = 1u; s.pCommandBuffers = &cmd;
                        check_true(vkQueueSubmit(queue, 1u, &s, VK_NULL_HANDLE) == VK_SUCCESS, "Submit S4cLiteV2b 2x frame");
                        vkQueueWaitIdle(queue);
                    }
                    check_true(s4Pipe.getLastPassTimings().valid, "S4cLiteV2b VkQueryPool timings valid");
                    s4HrRb.invalidate();
                    const uint16_t* hrP = static_cast<const uint16_t*>(s4HrRb.map());
                    bool hrOk = (hrP != nullptr);
                    double hrSum = 0.0;
                    if (hrP) {
                        for (size_t i = 0; i < 128ULL * 128ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(hrP[i]);
                            if (!std::isfinite(v) || v < 0.0f) hrOk = false;
                            if ((i & 3ULL) < 3ULL) hrSum += v;
                        }
                        s4HrRb.unmap();
                    }
                    check_true(hrOk && hrSum > 100.0, "S4cLiteV2b 2x HR output is finite and non-zero");

                    // Native 1.0x resize check (RegMLP v2b always runs at 1.0x too)
                    s4Pipe.resize(64u, 64u, 64u, 64u, false, 64u);
                    bindGbuf(s4Pipe, g64Tex);
                    submitFrame(s4Pipe, 0u, true, { 0.0f, 0.0f }, false);
                    submitFrame(s4Pipe, 1u, false, { 0.25f, -0.25f }, false);
                    Buffer s4NatRb(allocator, 64ULL * 64ULL * 8ULL, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                    vkResetCommandBuffer(cmd, 0);
                    vkBeginCommandBuffer(cmd, &beginInfo);
                    s4Pipe.recordFrame(cmd, 2u, false, { -0.25f, 0.25f }, false, false, 1.0f);
                    VkMemoryBarrier2 nrb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                    nrb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    nrb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    nrb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                    nrb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                    VkDependencyInfo nrd{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                    nrd.memoryBarrierCount = 1u; nrd.pMemoryBarriers = &nrb;
                    vkCmdPipelineBarrier2(cmd, &nrd);
                    VkBufferImageCopy rNat{ 0u, 0u, 0u, { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u }, { 0, 0, 0 }, { 64u, 64u, 1u } };
                    vkCmdCopyImageToBuffer(cmd, s4Pipe.getOutputImage()->getImage(), VK_IMAGE_LAYOUT_GENERAL, s4NatRb.getBuffer(), 1u, &rNat);
                    vkEndCommandBuffer(cmd);
                    VkSubmitInfo ns{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    ns.commandBufferCount = 1u; ns.pCommandBuffers = &cmd;
                    check_true(vkQueueSubmit(queue, 1u, &ns, VK_NULL_HANDLE) == VK_SUCCESS, "Submit S4cLiteV2b 1x frame");
                    vkQueueWaitIdle(queue);
                    s4NatRb.invalidate();
                    const uint16_t* natP = static_cast<const uint16_t*>(s4NatRb.map());
                    bool natOk = (natP != nullptr);
                    double natSum = 0.0;
                    if (natP) {
                        for (size_t i = 0; i < 64ULL * 64ULL * 4ULL; ++i) {
                            const float v = glm::unpackHalf1x16(natP[i]);
                            if (!std::isfinite(v) || v < 0.0f) natOk = false;
                            if ((i & 3ULL) < 3ULL) natSum += v;
                        }
                        s4NatRb.unmap();
                    }
                    check_true(natOk && natSum > 25.0, "S4cLiteV2b 1x output is finite and non-zero");
                }
            }

            vkDeviceWaitIdle(device);
            vkDestroyCommandPool(device, cmdPool, nullptr);
            check_true(vkCtx.getValidationErrors() == 0u, "Zero Vulkan validation errors in UpwaysPipeline tests");
        }

        // 6. Closed-Loop R8_UNORM adaptive_ray_budget -> WavefrontPipeline Hardware Ray-Count Verification
        std::cout << "[TEST 6] Closed-Loop R8_UNORM Adaptive Ray Budget -> WavefrontPipeline Extra Rays..." << std::endl;
        {
            constexpr uint32_t W_RT = 64u;
            constexpr uint32_t H_RT = 64u;
            RendererCreateInfo rInfo{};
            rInfo.width = W_RT;
            rInfo.height = H_RT;
            rInfo.enableValidation = true;
            rInfo.gpuIndex = targetGpu;
            PathwaysRenderer renderer(rInfo);
            check_true(renderer.isInitialized(), "Headless PathwaysRenderer initialized on GPU");

            auto& scene = renderer.scene();
            MaterialGPU diffMat{};
            diffMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
            diffMat.roughness = 0.8f;
            diffMat.type = MATERIAL_DIFFUSE;
            diffMat.alphaMode = ALPHA_MODE_OPAQUE;
            MaterialHandle matH = scene.createMaterial(diffMat);
            MeshHandle quadH = scene.createMesh(makeFullViewportQuad(0.0f));
            (void)scene.createInstance({ .mesh = quadH, .material = matH });

            LightGPU dirLight{};
            dirLight.position = glm::vec4(0.0f, 0.0f, 10.0f, static_cast<float>(LIGHT_DIRECTIONAL));
            dirLight.emission = glm::vec4(2.0f, 2.0f, 2.0f, 1.0f);
            dirLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
            scene.createLight(dirLight);

            VkDevice dev = renderer.context().getDevice();
            VmaAllocator alloc = renderer.context().getAllocator();
            VkQueue q = renderer.context().getGraphicsQueue();

            VkCommandPoolCreateInfo cpInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
            cpInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            cpInfo.queueFamilyIndex = renderer.context().getGraphicsQueueFamily();
            VkCommandPool pool = VK_NULL_HANDLE;
            check_true(vkCreateCommandPool(dev, &cpInfo, nullptr, &pool) == VK_SUCCESS, "Create RT test cmdPool");
            VkCommandBufferAllocateInfo cbAlloc{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
            cbAlloc.commandPool = pool;
            cbAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            cbAlloc.commandBufferCount = 1u;
            VkCommandBuffer rtCmd = VK_NULL_HANDLE;
            check_true(vkAllocateCommandBuffers(dev, &cbAlloc, &rtCmd) == VK_SUCCESS, "Alloc RT test cmd");

            {
                // Allocate R8_UNORM demand map: first cleared (0.0 everywhere), then 1.0 on exactly 25% of pixels (1024 px)
                Image demandImg(dev, alloc, W_RT, H_RT, VK_FORMAT_R8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
            std::vector<uint8_t> demandZero(W_RT * H_RT, 0u);
            std::vector<uint8_t> demandQuarter(W_RT * H_RT, 0u);
            for (uint32_t y = 0; y < H_RT / 2u; ++y) {
                for (uint32_t x = 0; x < W_RT / 2u; ++x) {
                    demandQuarter[static_cast<size_t>(y) * W_RT + x] = 255u; // demand = 1.0 -> K=4 extra rays
                }
            }

            auto uploadDemand = [&](const std::vector<uint8_t>& bytes) {
                Buffer stg(alloc, bytes.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT);
                stg.copyFrom(bytes.data(), bytes.size());
                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(rtCmd, 0);
                vkBeginCommandBuffer(rtCmd, &bi);
                demandImg.transitionLayout(rtCmd, VK_IMAGE_LAYOUT_GENERAL,
                                           VK_PIPELINE_STAGE_2_NONE, 0,
                                           VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy r{};
                r.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                r.imageExtent = { W_RT, H_RT, 1 };
                vkCmdCopyBufferToImage(rtCmd, stg.getBuffer(), demandImg.getImage(), VK_IMAGE_LAYOUT_GENERAL, 1, &r);
                VkMemoryBarrier2 mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER_2 };
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{ VK_STRUCTURE_TYPE_DEPENDENCY_INFO };
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(rtCmd, &dep);
                vkEndCommandBuffer(rtCmd);
                VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &rtCmd;
                vkQueueSubmit(q, 1, &sub, VK_NULL_HANDLE);
                vkQueueWaitIdle(q);
            };

            RenderCameraParams cam{};
            cam.position = glm::vec3(0.0f, 0.0f, 2.0f);
            cam.viewMatrix = glm::lookAt(cam.position, glm::vec3(0.0f, 0.0f, 0.0f), glm::vec3(0.0f, 1.0f, 0.0f));
            cam.projMatrix = glm::perspective(glm::radians(45.0f), 1.0f, 0.1f, 100.0f);
            cam.projMatrix[1][1] *= -1.0f;
            cam.prevViewProj = cam.projMatrix * cam.viewMatrix;

            auto renderAndReadMean = [&](uint64_t frameIdx, uint32_t maxExtra, VkImageView budgetView, uint64_t& outRays) -> float {
                renderer.beginFrame(frameIdx, frameIdx + 1u);
                VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                vkResetCommandBuffer(rtCmd, 0);
                vkBeginCommandBuffer(rtCmd, &bi);

                RenderFrameParams fp{};
                fp.cmd = rtCmd;
                fp.frameSlot = 0u;
                fp.frameIndex = frameIdx;
                fp.spp = 1u;
                fp.maxBounces = 2u;
                fp.displayHeight = H_RT * 2u; // Also exercise HR displayHeight MIP bias path
                fp.adaptiveMaxExtraRays = maxExtra;
                fp.adaptiveRayBudgetView = budgetView;
                fp.camera = cam;
                renderer.recordRender(fp);

                Buffer outRb(alloc, VkDeviceSize(W_RT) * H_RT * 4ULL * sizeof(uint16_t),
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
                VkBufferImageCopy reg{};
                reg.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
                reg.imageExtent = { W_RT, H_RT, 1 };
                vkCmdCopyImageToBuffer(rtCmd, renderer.internalOutputImage()->getImage(),
                                       VK_IMAGE_LAYOUT_GENERAL, outRb.getBuffer(), 1, &reg);
                vkEndCommandBuffer(rtCmd);

                VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                sub.commandBufferCount = 1;
                sub.pCommandBuffers = &rtCmd;
                check_true(vkQueueSubmit(q, 1, &sub, VK_NULL_HANDLE) == VK_SUCCESS, "Submit Wavefront adaptive ray test");
                vkQueueWaitIdle(q);

                outRays = renderer.wavefrontPipeline()->getLastTotalBounce0ActiveRays(0u);
                outRb.invalidate();
                const uint16_t* h = static_cast<const uint16_t*>(outRb.map());
                double sumR = 0.0;
                if (h) {
                    for (size_t i = 0; i < size_t(W_RT) * H_RT; ++i) {
                        sumR += glm::unpackHalf1x16(h[i * 4u + 0u]);
                    }
                    outRb.unmap();
                }
                return static_cast<float>(sumR / static_cast<double>(W_RT * H_RT));
            };

            uint64_t raysInactive = 0ULL;
            uint64_t raysZeroMap = 0ULL;
            uint64_t raysQuarterMap = 0ULL;

            const float meanInactive = renderAndReadMean(1u, 0u, VK_NULL_HANDLE, raysInactive);
            uploadDemand(demandZero);
            const float meanZeroMap = renderAndReadMean(2u, 4u, demandImg.getImageView(), raysZeroMap);
            uploadDemand(demandQuarter);
            const float meanQuarterMap = renderAndReadMean(3u, 4u, demandImg.getImageView(), raysQuarterMap);

            const uint64_t basePixels = static_cast<uint64_t>(W_RT) * H_RT; // 4096
            const uint64_t expectedQuarterExtra = basePixels + 4ULL * (basePixels / 4ULL); // 4096 + 4096 = 8192
            std::cout << "  -> Bounce-0 active rays: inactive=" << raysInactive
                      << ", zeroDemand(K=4)=" << raysZeroMap
                      << ", 25%HighDemand(K=4)=" << raysQuarterMap
                      << " (expected " << expectedQuarterExtra << ")"
                      << " | meanR=(" << meanInactive << ", " << meanZeroMap << ", " << meanQuarterMap << ")"
                      << std::endl;

            check_true(raysInactive == basePixels, "Inactive adaptive budget traces exact 1x base rays (4096)");
            check_true(raysZeroMap == basePixels, "Zero-cleared R8_UNORM budget with K=4 spawns 0 extra rays (4096)");
            check_true(raysQuarterMap == expectedQuarterExtra,
                       "25% full-demand R8_UNORM budget with K=4 spawns exact +4096 extra wavefront rays (8192 total)");
                check_true(meanInactive > 0.1f && std::abs(meanQuarterMap - meanInactive) < 0.01f,
                           "Adaptive extra rays preserve 100% unbiased radiance normalization");

                // Closed-loop UpwaysPipeline::recordUploadAdaptiveRayBudgetBytes + parseAdaptiveDemandFile check (frame t -> t+1)
                const auto passthroughSpv = loadSpv("upways_passthrough.comp.spv");
                UpwaysPipeline clUpw(dev, renderer.context().getPhysicalDevice(), alloc,
                                     W_RT, H_RT, W_RT, H_RT, passthroughSpv);
                const auto clScratch = std::filesystem::current_path() / "build_test_cl_demand";
                std::filesystem::create_directories(clScratch);
                const std::string demandFile1 = (clScratch / "frame_00001_demand.bin").string();
                std::vector<uint8_t> halfFullDemand(W_RT * H_RT, 0u);
                for (size_t i = 0; i < (W_RT * H_RT) / 2u; ++i) {
                    halfFullDemand[i] = 255u; // 50% of pixels at 1.0 demand -> +2048 * 4 = +8192 extra rays -> 12288 total
                }
                {
                    std::ofstream out(demandFile1, std::ios::binary);
                    out.write(reinterpret_cast<const char*>(halfFullDemand.data()),
                              static_cast<std::streamsize>(halfFullDemand.size()));
                }

                // Frame t=0: clear UpwaysPipeline budget -> 4096 rays
                {
                    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkResetCommandBuffer(rtCmd, 0);
                    vkBeginCommandBuffer(rtCmd, &bi);
                    clUpw.recordClearAdaptiveRayBudget(rtCmd);
                    vkEndCommandBuffer(rtCmd);
                    VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    sub.commandBufferCount = 1;
                    sub.pCommandBuffers = &rtCmd;
                    vkQueueSubmit(q, 1, &sub, VK_NULL_HANDLE);
                    vkQueueWaitIdle(q);
                }
                uint64_t raysClT0 = 0ULL;
                const float meanClT0 = renderAndReadMean(10u, 4u, clUpw.getAdaptiveRayBudgetView(), raysClT0);

                // Frame t=1: load frame_00001_demand.bin -> upload via UpwaysPipeline -> 12288 rays, unbiased radiance
                std::vector<uint8_t> parsedCl;
                check_true(UpwaysPipeline::parseAdaptiveDemandFile(demandFile1, W_RT, H_RT, parsedCl),
                           "Closed-loop frame_00001_demand.bin parsed cleanly");
                {
                    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkResetCommandBuffer(rtCmd, 0);
                    vkBeginCommandBuffer(rtCmd, &bi);
                    clUpw.recordUploadAdaptiveRayBudgetBytes(rtCmd, 1u, parsedCl.data(), parsedCl.size());
                    vkEndCommandBuffer(rtCmd);
                    VkSubmitInfo sub{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
                    sub.commandBufferCount = 1;
                    sub.pCommandBuffers = &rtCmd;
                    vkQueueSubmit(q, 1, &sub, VK_NULL_HANDLE);
                    vkQueueWaitIdle(q);
                }
                uint64_t raysClT1 = 0ULL;
                const float meanClT1 = renderAndReadMean(11u, 4u, clUpw.getAdaptiveRayBudgetView(), raysClT1);
                std::filesystem::remove_all(clScratch);

                const uint64_t expectedHalfExtra = basePixels + 4ULL * (basePixels / 2ULL); // 4096 + 8192 = 12288
                std::cout << "  -> Closed-loop t->t+1 UpwaysPipeline demand: t0_rays=" << raysClT0
                          << ", t1_rays=" << raysClT1 << " (expected " << expectedHalfExtra << ")"
                          << " | meanR=(" << meanClT0 << ", " << meanClT1 << ")" << std::endl;
                check_true(raysClT0 == basePixels, "Closed-loop frame t=0 zero-cleared UpwaysPipeline traces 4096 rays");
                check_true(raysClT1 == expectedHalfExtra,
                           "Closed-loop frame t=1 frame_00001_demand.bin traces exact 12288 rays");
                check_true(std::abs(meanClT1 - meanClT0) < 0.01f,
                           "Closed-loop frame t->t+1 preserves 100% unbiased radiance");

                renderer.wavefrontPipeline()->setAdaptiveRayBudgetView(VK_NULL_HANDLE);
            }

            vkDestroyCommandPool(dev, pool, nullptr);
            const auto& ctxRef = renderer.context();
            renderer.shutdown();
            check_true(ctxRef.getValidationErrors() == 0u,
                       "Zero Vulkan validation errors in Wavefront adaptive ray budget test (including device teardown)");
        }
    } else {
        std::cout << "[SKIP] No Vulkan 1.4 hardware GPU detected." << std::endl;
    }

    if (g_failures == 0) {
        std::cout << "\nALL UPWAYS VULKAN 1.4+ CO-DESIGN TESTS PASSED!" << std::endl;
        return 0;
    }
    std::cerr << "\nFAILED with " << g_failures << " test failure(s)!" << std::endl;
    return 1;
}
