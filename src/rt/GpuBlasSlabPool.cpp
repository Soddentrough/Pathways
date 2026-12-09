#include "rt/GpuBlasSlabPool.hpp"

#include <algorithm>
#include <mutex>

namespace pathways {

struct BlasSlabPoolImpl {
    struct FreeRange {
        VkDeviceSize offset = 0ull;
        VkDeviceSize size = 0ull;
    };

    struct Slab {
        std::shared_ptr<Buffer> buffer;
        VkDeviceSize totalSize = 0ull;
        VkDeviceSize freeBytes = 0ull;
        std::vector<FreeRange> freeRanges;
    };

    VmaAllocator allocator = VK_NULL_HANDLE;
    VkDeviceSize defaultSlabBytes = 32ull * 1024ull * 1024ull;
    std::vector<uint32_t> sharedQueueFamilies;

    mutable std::mutex mutex;
    std::vector<Slab> slabs;
    VkDeviceSize totalSlabBytes = 0ull;
    VkDeviceSize allocatedBytes = 0ull;
    VkDeviceSize peakAllocatedBytes = 0ull;
    uint32_t activeLeases = 0u;
    uint64_t totalSubAllocs = 0ull;
    uint64_t totalFrees = 0ull;

    static VkDeviceSize alignUp(VkDeviceSize v, VkDeviceSize align) noexcept {
        if (align <= 1ull) return v;
        return (v + (align - 1ull)) & ~(align - 1ull);
    }

    void releaseRange(uint32_t slabIndex, VkDeviceSize offset, VkDeviceSize size) {
        if (size == 0ull) return;
        std::lock_guard<std::mutex> lock(mutex);
        if (slabIndex >= slabs.size()) return;

        Slab& slab = slabs[slabIndex];
        slab.freeBytes += size;
        allocatedBytes = (allocatedBytes >= size) ? (allocatedBytes - size) : 0ull;
        if (activeLeases > 0u) {
            activeLeases--;
        }
        totalFrees++;

        auto& ranges = slab.freeRanges;
        auto it = std::lower_bound(ranges.begin(), ranges.end(), offset,
            [](const FreeRange& r, VkDeviceSize off) { return r.offset < off; });
        it = ranges.insert(it, FreeRange{ offset, size });

        // Coalesce with next range
        auto next = it + 1;
        if (next != ranges.end() && (it->offset + it->size) == next->offset) {
            it->size += next->size;
            ranges.erase(next);
        }

        // Coalesce with previous range
        if (it != ranges.begin()) {
            auto prev = it - 1;
            if ((prev->offset + prev->size) == it->offset) {
                prev->size += it->size;
                ranges.erase(it);
            }
        }
    }
};

BlasSlabLease::~BlasSlabLease() {
    if (size == 0ull) return;
    if (auto locked = pool.lock()) {
        locked->releaseRange(slabIndex, offset, size);
    }
}

GpuBlasSlabPool::GpuBlasSlabPool(
    VmaAllocator allocator,
    VkDeviceSize defaultSlabBytes,
    std::vector<uint32_t> sharedQueueFamilies)
{
    m_impl = std::make_shared<BlasSlabPoolImpl>();
    m_impl->allocator = allocator;
    m_impl->defaultSlabBytes = std::max<VkDeviceSize>(4ull * 1024ull * 1024ull, BlasSlabPoolImpl::alignUp(defaultSlabBytes, 256ull));
    m_impl->sharedQueueFamilies = std::move(sharedQueueFamilies);
}

std::shared_ptr<BlasSlabLease> GpuBlasSlabPool::allocate(VkDeviceSize size, VkDeviceSize alignment) {
    if (!m_impl || !m_impl->allocator || size == 0ull) {
        return nullptr;
    }

    const VkDeviceSize effAlign = std::max<VkDeviceSize>(256ull, alignment);
    const VkDeviceSize effSize = BlasSlabPoolImpl::alignUp(size, effAlign);

    std::lock_guard<std::mutex> lock(m_impl->mutex);

    for (uint32_t sIdx = 0u; sIdx < static_cast<uint32_t>(m_impl->slabs.size()); ++sIdx) {
        BlasSlabPoolImpl::Slab& slab = m_impl->slabs[sIdx];
        if (slab.freeBytes < effSize) continue;

        auto& ranges = slab.freeRanges;
        for (size_t rIdx = 0u; rIdx < ranges.size(); ++rIdx) {
            const VkDeviceSize rangeStart = ranges[rIdx].offset;
            const VkDeviceSize rangeEnd = rangeStart + ranges[rIdx].size;
            const VkDeviceSize alignedStart = BlasSlabPoolImpl::alignUp(rangeStart, effAlign);
            if (alignedStart + effSize > rangeEnd) continue;

            const VkDeviceSize prefixGap = alignedStart - rangeStart;
            const VkDeviceSize suffixRem = rangeEnd - (alignedStart + effSize);

            if (prefixGap > 0ull && suffixRem > 0ull) {
                ranges[rIdx].size = prefixGap;
                ranges.insert(ranges.begin() + static_cast<ptrdiff_t>(rIdx + 1u),
                              BlasSlabPoolImpl::FreeRange{ alignedStart + effSize, suffixRem });
            } else if (prefixGap > 0ull) {
                ranges[rIdx].size = prefixGap;
            } else if (suffixRem > 0ull) {
                ranges[rIdx].offset = alignedStart + effSize;
                ranges[rIdx].size = suffixRem;
            } else {
                ranges.erase(ranges.begin() + static_cast<ptrdiff_t>(rIdx));
            }

            slab.freeBytes -= effSize;
            m_impl->allocatedBytes += effSize;
            m_impl->peakAllocatedBytes = std::max(m_impl->peakAllocatedBytes, m_impl->allocatedBytes);
            m_impl->activeLeases++;
            m_impl->totalSubAllocs++;

            auto lease = std::make_shared<BlasSlabLease>();
            lease->pool = m_impl;
            lease->slabBuffer = slab.buffer;
            lease->slabIndex = sIdx;
            lease->offset = alignedStart;
            lease->size = effSize;
            return lease;
        }
    }

    // No existing slab fit -> allocate a new slab
    const VkDeviceSize slabCapacity = std::max(m_impl->defaultSlabBytes, effSize);
    const std::vector<uint32_t> emptyQueues{};
    const std::vector<uint32_t>& poolQueues =
        (m_impl->sharedQueueFamilies.size() > 1u) ? m_impl->sharedQueueFamilies : emptyQueues;

    auto slabBuffer = std::make_shared<Buffer>(
        m_impl->allocator,
        slabCapacity,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
        0,
        effAlign,
        0,
        poolQueues);

    BlasSlabPoolImpl::Slab newSlab{};
    newSlab.buffer = slabBuffer;
    newSlab.totalSize = slabCapacity;
    newSlab.freeBytes = slabCapacity - effSize;
    if (slabCapacity > effSize) {
        newSlab.freeRanges.push_back(BlasSlabPoolImpl::FreeRange{ effSize, slabCapacity - effSize });
    }

    const uint32_t newSlabIndex = static_cast<uint32_t>(m_impl->slabs.size());
    m_impl->slabs.push_back(std::move(newSlab));
    m_impl->totalSlabBytes += slabCapacity;
    m_impl->allocatedBytes += effSize;
    m_impl->peakAllocatedBytes = std::max(m_impl->peakAllocatedBytes, m_impl->allocatedBytes);
    m_impl->activeLeases++;
    m_impl->totalSubAllocs++;

    auto lease = std::make_shared<BlasSlabLease>();
    lease->pool = m_impl;
    lease->slabBuffer = std::move(slabBuffer);
    lease->slabIndex = newSlabIndex;
    lease->offset = 0ull;
    lease->size = effSize;
    return lease;
}

BlasSlabPoolStats GpuBlasSlabPool::getStats() const {
    BlasSlabPoolStats stats{};
    if (!m_impl) return stats;

    std::lock_guard<std::mutex> lock(m_impl->mutex);
    stats.slabCount = static_cast<uint32_t>(m_impl->slabs.size());
    stats.totalSlabBytes = m_impl->totalSlabBytes;
    stats.allocatedBytes = m_impl->allocatedBytes;
    stats.peakAllocatedBytes = m_impl->peakAllocatedBytes;
    stats.activeLeases = m_impl->activeLeases;
    stats.totalSubAllocs = m_impl->totalSubAllocs;
    stats.totalFrees = m_impl->totalFrees;

    VkDeviceSize largestFree = 0ull;
    VkDeviceSize totalFree = 0ull;
    for (const auto& s : m_impl->slabs) {
        totalFree += s.freeBytes;
        for (const auto& r : s.freeRanges) {
            largestFree = std::max(largestFree, r.size);
        }
    }
    if (totalFree > 0ull) {
        stats.fragmentationPct = (1.0 - (static_cast<double>(largestFree) / static_cast<double>(totalFree))) * 100.0;
    }
    return stats;
}

} // namespace pathways
