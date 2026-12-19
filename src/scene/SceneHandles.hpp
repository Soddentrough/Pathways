#pragma once

#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace pathways {

/// Strongly-typed generational handle for live dynamic scene resources.
/// Generation 0 is strictly reserved as the null/invalid sentinel.
template <typename Tag>
struct SceneHandle {
    uint32_t index = std::numeric_limits<uint32_t>::max();
    uint32_t generation = 0;

    [[nodiscard]] constexpr bool isValid() const noexcept {
        return index != std::numeric_limits<uint32_t>::max() && generation != 0u;
    }

    constexpr bool operator==(const SceneHandle&) const noexcept = default;
};

struct MeshTag {};
struct TextureTag {};
struct MaterialTag {};
struct LightTag {};
struct InstanceTag {};
struct HierarchyGroupTag {};

using MeshHandle           = SceneHandle<MeshTag>;
using TextureHandle        = SceneHandle<TextureTag>;
using MaterialHandle       = SceneHandle<MaterialTag>;
using LightHandle          = SceneHandle<LightTag>;
using InstanceHandle       = SceneHandle<InstanceTag>;
using HierarchyGroupHandle = SceneHandle<HierarchyGroupTag>;

/// Fixed-index slot allocator with O(1) free-list reuse and generation validation.
template <typename Handle, typename T>
class SlotTable {
public:
    struct Slot {
        T entry{};
        uint32_t generation = 1u;
        bool occupied = false;
    };

    Handle emplace(T&& item) {
        uint32_t idx = 0;
        if (!m_freeList.empty()) {
            idx = m_freeList.back();
            m_freeList.pop_back();
            auto& slot = m_slots[idx];
            slot.entry = std::move(item);
            slot.occupied = true;
            ++m_aliveCount;
            return Handle{ idx, slot.generation };
        }
        idx = static_cast<uint32_t>(m_slots.size());
        Slot s{};
        s.entry = std::move(item);
        s.generation = 1u;
        s.occupied = true;
        m_slots.push_back(std::move(s));
        ++m_aliveCount;
        return Handle{ idx, 1u };
    }

    [[nodiscard]] bool isAlive(Handle h) const noexcept {
        return h.isValid() &&
               h.index < m_slots.size() &&
               m_slots[h.index].occupied &&
               m_slots[h.index].generation == h.generation;
    }

    [[nodiscard]] T* get(Handle h) noexcept {
        if (!isAlive(h)) return nullptr;
        return &m_slots[h.index].entry;
    }

    [[nodiscard]] const T* get(Handle h) const noexcept {
        if (!isAlive(h)) return nullptr;
        return &m_slots[h.index].entry;
    }

    bool release(Handle h, T* outOld = nullptr) {
        if (!isAlive(h)) return false;
        auto& slot = m_slots[h.index];
        if (outOld) {
            *outOld = std::move(slot.entry);
        }
        slot.entry = T{};
        slot.occupied = false;
        if (++slot.generation == 0u) {
            slot.generation = 1u; // Never wrap back to invalid sentinel generation 0
        }
        m_freeList.push_back(h.index);
        --m_aliveCount;
        return true;
    }

    [[nodiscard]] size_t aliveCount() const noexcept { return m_aliveCount; }
    [[nodiscard]] uint32_t slotCapacity() const noexcept { return static_cast<uint32_t>(m_slots.size()); }
    [[nodiscard]] const std::vector<Slot>& slots() const noexcept { return m_slots; }
    [[nodiscard]] std::vector<Slot>& slots() noexcept { return m_slots; }

    template <typename Fn>
    void forEachAlive(Fn&& fn) {
        for (uint32_t i = 0; i < static_cast<uint32_t>(m_slots.size()); ++i) {
            if (m_slots[i].occupied) {
                fn(Handle{ i, m_slots[i].generation }, m_slots[i].entry);
            }
        }
    }

    template <typename Fn>
    void forEachAlive(Fn&& fn) const {
        for (uint32_t i = 0; i < static_cast<uint32_t>(m_slots.size()); ++i) {
            if (m_slots[i].occupied) {
                fn(Handle{ i, m_slots[i].generation }, m_slots[i].entry);
            }
        }
    }

private:
    std::vector<Slot> m_slots;
    std::vector<uint32_t> m_freeList;
    size_t m_aliveCount = 0;
};

} // namespace pathways
