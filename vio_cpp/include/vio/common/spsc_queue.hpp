#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <new>
#include <type_traits>
#include <utility>

#include "vio/common/types.hpp"

namespace vio {

/**
 * @brief Wait-free Single-Producer Single-Consumer (SPSC) bounded ring buffer.
 *
 * Designed for low-latency sensor/frontend-to-backend handoff without mutex contention
 * or dynamic heap allocation in the steady-state hot path.
 *
 * Capacity must be a power of two so index masking replaces integer modulo.
 */
template <typename T, std::size_t Capacity>
class SpscQueue {
  static_assert((Capacity & (Capacity - 1)) == 0 && Capacity >= 2,
                "SpscQueue Capacity must be a power of two >= 2");

 public:
  SpscQueue() = default;
  SpscQueue(const SpscQueue&) = delete;
  SpscQueue& operator=(const SpscQueue&) = delete;

  [[nodiscard]] bool tryPush(const T& item) noexcept(std::is_nothrow_copy_assignable_v<T>) {
    const std::size_t write_idx = head_.load(std::memory_order_relaxed);
    const std::size_t next_idx = (write_idx + 1) & kMask;
    if (next_idx == cached_tail_) {
      cached_tail_ = tail_.load(std::memory_order_acquire);
      if (next_idx == cached_tail_) {
        return false;  // Queue full
      }
    }
    buffer_[write_idx] = item;
    head_.store(next_idx, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool tryPush(T&& item) noexcept(std::is_nothrow_move_assignable_v<T>) {
    const std::size_t write_idx = head_.load(std::memory_order_relaxed);
    const std::size_t next_idx = (write_idx + 1) & kMask;
    if (next_idx == cached_tail_) {
      cached_tail_ = tail_.load(std::memory_order_acquire);
      if (next_idx == cached_tail_) {
        return false;
      }
    }
    buffer_[write_idx] = std::move(item);
    head_.store(next_idx, std::memory_order_release);
    return true;
  }

  [[nodiscard]] bool tryPop(T& out) noexcept(std::is_nothrow_move_assignable_v<T>) {
    const std::size_t read_idx = tail_.load(std::memory_order_relaxed);
    if (read_idx == cached_head_) {
      cached_head_ = head_.load(std::memory_order_acquire);
      if (read_idx == cached_head_) {
        return false;  // Queue empty
      }
    }
    out = std::move(buffer_[read_idx]);
    tail_.store((read_idx + 1) & kMask, std::memory_order_release);
    return true;
  }

  [[nodiscard]] std::size_t sizeApprox() const noexcept {
    const std::size_t h = head_.load(std::memory_order_acquire);
    const std::size_t t = tail_.load(std::memory_order_acquire);
    return (h - t) & kMask;
  }

  [[nodiscard]] bool emptyApprox() const noexcept {
    return head_.load(std::memory_order_acquire) == tail_.load(std::memory_order_acquire);
  }

  static constexpr std::size_t capacity() noexcept { return Capacity - 1; }

 private:
  static constexpr std::size_t kMask = Capacity - 1;

  // Separate producer and consumer cache lines to prevent false sharing.
  alignas(kCacheLineSize) std::atomic<std::size_t> head_{0};
  std::size_t cached_tail_{0};

  alignas(kCacheLineSize) std::atomic<std::size_t> tail_{0};
  std::size_t cached_head_{0};

  alignas(kCacheLineSize) std::array<T, Capacity> buffer_{};
};

}  // namespace vio
