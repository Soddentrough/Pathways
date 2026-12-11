#pragma once

#include <vulkan/vulkan.h>
#include <atomic>

namespace pathways {

struct GpuDebugLabelDispatch {
    static inline std::atomic<PFN_vkCmdBeginDebugUtilsLabelEXT> s_beginLabel{ nullptr };
    static inline std::atomic<PFN_vkCmdEndDebugUtilsLabelEXT> s_endLabel{ nullptr };

    static void init(VkInstance instance) noexcept {
        if (instance == VK_NULL_HANDLE) return;
        auto beginFn = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(instance, "vkCmdBeginDebugUtilsLabelEXT"));
        auto endFn = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
            vkGetInstanceProcAddr(instance, "vkCmdEndDebugUtilsLabelEXT"));
        if (beginFn && endFn) {
            s_beginLabel.store(beginFn, std::memory_order_release);
            s_endLabel.store(endFn, std::memory_order_release);
        }
    }
};

class ScopedGpuDebugLabel {
public:
    ScopedGpuDebugLabel(VkCommandBuffer cmd, const char* name,
                        float r = 0.25f, float g = 0.65f, float b = 0.95f) noexcept
        : m_cmd(cmd) {
        if (m_cmd == VK_NULL_HANDLE || !name) return;
        auto beginFn = GpuDebugLabelDispatch::s_beginLabel.load(std::memory_order_acquire);
        auto endFn = GpuDebugLabelDispatch::s_endLabel.load(std::memory_order_acquire);
        if (beginFn && endFn) {
            VkDebugUtilsLabelEXT label{ VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT };
            label.pLabelName = name;
            label.color[0] = r;
            label.color[1] = g;
            label.color[2] = b;
            label.color[3] = 1.0f;
            beginFn(m_cmd, &label);
            m_endFn = endFn;
            m_active = true;
        }
    }

    ~ScopedGpuDebugLabel() noexcept {
        if (m_active && m_endFn) {
            m_endFn(m_cmd);
        }
    }

    ScopedGpuDebugLabel(const ScopedGpuDebugLabel&) = delete;
    ScopedGpuDebugLabel& operator=(const ScopedGpuDebugLabel&) = delete;

private:
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    PFN_vkCmdEndDebugUtilsLabelEXT m_endFn = nullptr;
    bool m_active = false;
};

} // namespace pathways
