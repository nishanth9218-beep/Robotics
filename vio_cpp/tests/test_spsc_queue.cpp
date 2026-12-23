#include <cstdint>
#include <iostream>
#include <thread>
#include <vector>

#include "test_common.hpp"
#include "vio/common/spsc_queue.hpp"

int main() {
  vio::SpscQueue<std::uint64_t, 1024> q;
  VIO_CHECK(q.capacity() == 1023);
  VIO_CHECK(q.emptyApprox());

  // Basic fill & drain
  for (std::uint64_t i = 0; i < 1023; ++i) {
    VIO_CHECK(q.tryPush(i));
  }
  VIO_CHECK(!q.tryPush(9999ULL));  // Full

  for (std::uint64_t i = 0; i < 1023; ++i) {
    std::uint64_t v = 0;
    VIO_CHECK(q.tryPop(v));
    VIO_CHECK(v == i);
  }
  std::uint64_t dummy = 0;
  VIO_CHECK(!q.tryPop(dummy));  // Empty

  // Concurrent 1M-message SPSC FIFO stress test
  vio::SpscQueue<std::uint64_t, 65536> perf_q;
  constexpr std::uint64_t kCount = 1'000'000;
  std::thread producer([&] {
    for (std::uint64_t i = 1; i <= kCount; ++i) {
      while (!perf_q.tryPush(i)) {
      }
    }
  });

  std::uint64_t expected = 1;
  std::thread consumer([&] {
    while (expected <= kCount) {
      std::uint64_t val = 0;
      if (perf_q.tryPop(val)) {
        VIO_CHECK(val == expected);
        ++expected;
      }
    }
  });

  producer.join();
  consumer.join();
  VIO_CHECK(expected == kCount + 1);
  VIO_CHECK(perf_q.emptyApprox());

  std::cout << "[PASS] test_spsc_queue (1,000,000 FIFO transfers verified)\n";
  return 0;
}
