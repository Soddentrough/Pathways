#pragma once

#include "vulkan/Buffer.hpp"

#include <vulkan/vulkan.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace pathways {

struct BlasSlabPoolStats {
    uint32_t slabCount = 0u;
    VkDeviceSize totalSlabBytes = 0ull;
    VkDeviceSize allocatedBytes = 0ull;
    VkDeviceSize peakAllocatedBytes = 0ull;
    uint32_t activeLeases = 0u;
    uint64_t totalSubAllocs = 0ull;
    uint64_t totalFrees = 0ull;
    double fragmentationPct = 0.0;
};

struct BlasSlabPoolImpl;

/// RAII sub-allocation lease inside a persistent VMA BLAS slab.
/// Destroying the last shared owner returns `[offset, size]` to the slab's
/// coalescing free list (safe even if the pool has already been torn down).
struct BlasSlabLease {
    std::weak_ptr<BlasSlabPoolImpl> pool;
    std::shared_ptr<Buffer> slabBuffer;
    uint32_t slabIndex = 0u;
    VkDeviceSize offset = 0ull;
    VkDeviceSize size = 0ull;

    ~BlasSlabLease();
};

/// Thread-safe first-fit coalescing VMA slab sub-allocator for compacted BLAS storage.
class GpuBlasSlabPool {
public:
    GpuBlasSlabPool(VmaAllocator allocator,
                    VkDeviceSize defaultSlabBytes = 32ull * 1024ull * 1024ull,
                    std::vector<uint32_t> sharedQueueFamilies = {});
    ~GpuBlasSlabPool() = default;

    GpuBlasSlabPool(const GpuBlasSlabPool&) = delete;
    GpuBlasSlabPool& operator=(const GpuBlasSlabPool&) = delete;

    [[nodiscard]] std::shared_ptr<BlasSlabLease> allocate(VkDeviceSize size, VkDeviceSize alignment = 256ull);
    [[nodiscard]] BlasSlabPoolStats getStats() const;

private:
    std::shared_ptr<BlasSlabPoolImpl> m_impl;
};

} // namespace pathways
