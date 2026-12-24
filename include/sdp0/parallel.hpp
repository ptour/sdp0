#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace sdp0 {

// Exception-safe static chunked parallel loop: catches worker exceptions and rethrows the first
// one after joining all spawned threads (never calls std::terminate on worker OOM/error).
template <class Fn>
void parallel_for_chunks(size_t count, int num_threads, Fn&& fn) {
  if (count == 0) return;
  const int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(count)));
  if (nt == 1) {
    fn(0, 0, count);
    return;
  }

  std::mutex err_mu;
  std::exception_ptr first_err;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(nt));

  try {
    for (int t = 0; t < nt; ++t) {
      const size_t begin = (count * static_cast<size_t>(t)) / static_cast<size_t>(nt);
      const size_t end = (count * static_cast<size_t>(t + 1)) / static_cast<size_t>(nt);
      threads.emplace_back([&, t, begin, end] {
        try {
          fn(t, begin, end);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
  } catch (...) {
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    throw;
  }

  for (auto& th : threads) th.join();
  if (first_err) std::rethrow_exception(first_err);
}

// Exception-safe dynamic work-stealing parallel loop.
template <class Fn>
void parallel_for_dynamic(size_t count, int num_threads, Fn&& fn) {
  if (count == 0) return;
  const int nt = std::max(1, std::min<int>(num_threads, static_cast<int>(count)));
  if (nt == 1) {
    for (size_t idx = 0; idx < count; ++idx) fn(0, idx);
    return;
  }

  std::atomic<size_t> next_idx{0};
  std::atomic<bool> stop{false};
  std::mutex err_mu;
  std::exception_ptr first_err;
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(nt));

  try {
    for (int t = 0; t < nt; ++t) {
      threads.emplace_back([&, t] {
        try {
          while (!stop.load(std::memory_order_relaxed)) {
            const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= count) break;
            fn(t, idx);
          }
        } catch (...) {
          stop.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lk(err_mu);
          if (!first_err) first_err = std::current_exception();
        }
      });
    }
  } catch (...) {
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : threads) {
      if (th.joinable()) th.join();
    }
    throw;
  }

  for (auto& th : threads) th.join();
  if (first_err) std::rethrow_exception(first_err);
}

}  // namespace sdp0
