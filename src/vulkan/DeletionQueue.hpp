#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace pathways {

/// Timeline-keyed deferred resource reclamation queue (thread-safe).
class DeletionQueue {
public:
    DeletionQueue() = default;
    ~DeletionQueue() { flushAll(); }

    DeletionQueue(const DeletionQueue&) = delete;
    DeletionQueue& operator=(const DeletionQueue&) = delete;

    /// Schedules an arbitrary cleanup callback to run once the GPU timeline reaches `retireTimelineValue`.
    void defer(uint64_t retireTimelineValue, std::function<void()> fn) {
        if (!fn) return;
        std::lock_guard<std::mutex> lock(m_mutex);
        m_entries.push_back({ retireTimelineValue, std::move(fn) });
    }

    /// Transfers ownership of a heap-allocated resource until `retireTimelineValue` completes.
    template <typename T>
    void defer(uint64_t retireTimelineValue, std::unique_ptr<T> obj) {
        if (!obj) return;
        std::shared_ptr<T> held(std::move(obj));
        defer(retireTimelineValue, [held = std::move(held)]() mutable {
            held.reset();
        });
    }

    /// Executes and removes all entries whose retire value is <= `completedTimelineValue`.
    size_t flush(uint64_t completedTimelineValue) {
        std::vector<std::function<void()>> ready;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            size_t writeIdx = 0;
            for (size_t i = 0; i < m_entries.size(); ++i) {
                if (m_entries[i].retireValue <= completedTimelineValue) {
                    ready.push_back(std::move(m_entries[i].destroyFn));
                } else {
                    if (writeIdx != i) {
                        m_entries[writeIdx] = std::move(m_entries[i]);
                    }
                    ++writeIdx;
                }
            }
            m_entries.resize(writeIdx);
        }

        for (auto& fn : ready) {
            if (fn) fn();
        }
        return ready.size();
    }

    /// Unconditionally flushes every pending entry (intended for post-waitIdle shutdown).
    void flushAll() {
        std::vector<Entry> all;
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            all.swap(m_entries);
        }
        for (auto& entry : all) {
            if (entry.destroyFn) {
                entry.destroyFn();
            }
        }
    }

    [[nodiscard]] size_t pendingCount() const {
        std::lock_guard<std::mutex> lock(m_mutex);
        return m_entries.size();
    }

private:
    struct Entry {
        uint64_t retireValue = 0;
        std::function<void()> destroyFn;
    };

    mutable std::mutex m_mutex;
    std::vector<Entry> m_entries;
};

} // namespace pathways
