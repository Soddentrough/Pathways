#include "rt/WindSimulationPipeline.hpp"
#include "core/Config.hpp"
#include "vulkan/VulkanContext.hpp"
#include "vulkan/Buffer.hpp"

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

using namespace pathways;

namespace {

void checkTrue(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        std::exit(1);
    }
}

std::vector<char> loadSpv(const std::string& name) {
    const std::vector<std::filesystem::path> cands = {
#ifdef SHADER_DIR
        std::filesystem::path(SHADER_DIR) / name,
#endif
        std::filesystem::current_path() / "build" / "linux-release" / "shaders" / name,
        std::filesystem::current_path() / "build" / "linux-release" / "bin" / "shaders" / name,
        std::filesystem::current_path() / "shaders" / name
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
}

} // namespace

int main() {
    std::cout << "=== WP-1D Opt-In GPU 2D Wind-Velocity Solver Test ===" << std::endl;

    Config cfg{};
    cfg.headless = true;
    cfg.validation_layers = true;
    VulkanContext context(cfg, VK_NULL_HANDLE, "Wind Simulation Test");
    VkDevice device = context.getDevice();
    VmaAllocator allocator = context.getAllocator();
    VkQueue queue = context.getGraphicsQueue();
    const uint32_t queueFamily = context.getGraphicsQueueFamily();

    const std::vector<char> windSpv = loadSpv("wind_update.comp.spv");
    checkTrue(!windSpv.empty(), "wind_update.comp.spv must be loadable");

    WindSimulationPipeline wind(device, allocator, context.hasSubgroupSizeControl(), context.getPipelineCache());
    wind.setTimestampPeriod(context.getDeviceProperties().limits.timestampPeriod);
    wind.createPipeline(windSpv);

    // Test 1: Zero idle VRAM prior to first recordStep()
    checkTrue(wind.getAllocatedVramBytes() == 0ull, "Idle WindSimulationPipeline must allocate 0 bytes VRAM");
    std::cout << "[TEST 1] Zero-idle-cost VRAM verified (0 bytes before first step)." << std::endl;

    // Test 2: 120-step GPU advection + blast emitter + camera origin shift
    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo poolInfo{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = queueFamily;
        checkTrue(vkCreateCommandPool(device, &poolInfo, nullptr, &cmdPool) == VK_SUCCESS, "Command pool created");

        VkCommandBufferAllocateInfo allocInfo{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
        allocInfo.commandPool = cmdPool;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = 1u;
        checkTrue(vkAllocateCommandBuffers(device, &allocInfo, &cmd) == VK_SUCCESS, "Command buffer allocated");
    }

    WindEmitterGPU blast{};
    blast.posRadius = glm::vec4(60.0f, 0.0f, -40.0f, 25.0f);
    blast.dirStrength = glm::vec4(2.0f, 18.0f, 0.5f, 0.0f);

    WindStepParams stepParams{};
    stepParams.ambientWindXZ = glm::vec2(4.0f, 1.5f);
    stepParams.gustAmplitude = 1.5f;
    stepParams.gustFrequency = 0.35f;
    stepParams.dtSec = 1.0f / 60.0f;
    stepParams.maxSpeed = 30.0f;
    stepParams.emitters = { blast };

    for (uint32_t step = 0u; step < 120u; ++step) {
        if (step >= 60u) {
            stepParams.cameraPos = glm::vec3(60.0f, 0.0f, -40.0f);
        }
        stepParams.simTimeSec = static_cast<float>(step) * stepParams.dtSec;

        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);
        wind.recordStep(cmd, step & 1u, stepParams);
        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = cmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        checkTrue(vkQueueSubmit2(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Wind step submit ok");
        vkQueueWaitIdle(queue);
        wind.collectTimestampsForSlot(step & 1u, true);
    }

    const VkDeviceSize vramBytes = wind.getAllocatedVramBytes();
    checkTrue(vramBytes > 0ull && vramBytes < 4ull * 1024ull * 1024ull,
              "Active wind solver VRAM must be > 0 and < 4 MiB");

    Buffer* gridBuf = wind.getCurrentGridBuffer();
    checkTrue(gridBuf != nullptr && gridBuf->getSize() == WindSimulationPipeline::GRID_BUFFER_BYTES,
              "Current wind grid buffer valid");

    Buffer readback(
        allocator, WindSimulationPipeline::GRID_BUFFER_BYTES,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT
    );
    {
        VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(cmd, 0u);
        vkBeginCommandBuffer(cmd, &bi);
        VkBufferCopy region{ 0ull, 0ull, WindSimulationPipeline::GRID_BUFFER_BYTES };
        vkCmdCopyBuffer(cmd, gridBuf->getBuffer(), readback.getBuffer(), 1u, &region);
        vkEndCommandBuffer(cmd);

        VkCommandBufferSubmitInfo csi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO };
        csi.commandBuffer = cmd;
        VkSubmitInfo2 si{ VK_STRUCTURE_TYPE_SUBMIT_INFO_2 };
        si.commandBufferInfoCount = 1u;
        si.pCommandBufferInfos = &csi;
        checkTrue(vkQueueSubmit2(queue, 1u, &si, VK_NULL_HANDLE) == VK_SUCCESS, "Wind readback ok");
        vkQueueWaitIdle(queue);
    }

    readback.invalidate(0ull, WindSimulationPipeline::GRID_BUFFER_BYTES);
    const WindCellGPU* cells = static_cast<const WindCellGPU*>(readback.map());

    glm::dvec2 sumVel(0.0);
    float maxObservedSpeed = 0.0f;
    for (uint32_t i = 0u; i < WIND_GRID_TOTAL_CELLS; ++i) {
        const glm::vec4 s = cells[i].state;
        checkTrue(std::isfinite(s.x) && std::isfinite(s.y) && std::isfinite(s.z) && std::isfinite(s.w),
                  "All wind cells must be finite");
        const float spd = std::hypot(s.x, s.y);
        checkTrue(spd <= stepParams.maxSpeed + 1e-3f, "Wind speed must respect maxSpeed clamp");
        checkTrue(s.z >= spd - 1e-3f, "Filtered peak speed must be >= instantaneous speed");
        sumVel += glm::dvec2(s.x, s.y);
        maxObservedSpeed = std::max(maxObservedSpeed, spd);
    }

    const glm::vec2 meanVel = glm::vec2(sumVel / static_cast<double>(WIND_GRID_TOTAL_CELLS));
    const WindTimingMetrics metrics = wind.getTimingMetrics();
    std::cout << "[TEST 2] 120-step GPU wind verified: VRAM=" << (vramBytes / 1024ull) << " KB"
              << ", meanVel=(" << meanVel.x << ", " << meanVel.y << ")"
              << ", maxSpeed=" << maxObservedSpeed << " m/s"
              << ", gpuMean=" << metrics.meanMs << " ms" << std::endl;

    checkTrue(glm::dot(meanVel, stepParams.ambientWindXZ) > 0.0f,
              "Mean wind velocity must align with ambient wind");
    checkTrue(maxObservedSpeed > 8.0f,
              "Local blast emitter must elevate peak wind speed > 8.0 m/s");

    vkDestroyCommandPool(device, cmdPool, nullptr);
    const uint32_t valErrors = context.getValidationErrors();
    checkTrue(valErrors == 0u, "Vulkan validation errors must be 0");

    std::cout << "[SUCCESS] WindSimulation passed (0 validation errors)!" << std::endl;
    return 0;
}
