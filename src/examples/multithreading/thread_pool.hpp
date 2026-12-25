#pragma once

// std
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vge {

// Threads that wait for work, because starting a thread takes longer than
// recording some hundred draws.
class ThreadPool {
public:
  explicit ThreadPool(uint32_t threadCount) {
    for (uint32_t i = 0; i < threadCount; i++)
      threads.emplace_back([this, i] { work(i); });
  }
  ~ThreadPool() {
    {
      std::lock_guard lock(mutex);
      quit = true;
    }
    wake.notify_all();
    for (std::thread& thread : threads) thread.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  uint32_t size() const { return static_cast<uint32_t>(threads.size()); }

  // Calls job(i) once on every thread i and returns when all are done.
  void runOnAll(const std::function<void(uint32_t)>& job) {
    std::unique_lock lock(mutex);
    current = &job;
    remaining = size();
    error = nullptr;
    generation++;
    wake.notify_all();
    done.wait(lock, [this] { return remaining == 0; });
    current = nullptr;
    if (error) std::rethrow_exception(error);
  }

private:
  void work(uint32_t index) {
    uint64_t seen = 0;
    std::unique_lock lock(mutex);
    while (true) {
      // The predicate also covers wake-ups without a reason, and a
      // notification from before this thread started to wait.
      wake.wait(lock, [&] { return quit || generation != seen; });
      if (quit) return;
      seen = generation;
      const auto* job = current;
      lock.unlock();  // the work itself runs at the same time
      std::exception_ptr failure;
      try {
        (*job)(index);
      } catch (...) {
        failure = std::current_exception();
      }
      lock.lock();
      if (failure) error = failure;
      if (--remaining == 0) done.notify_one();
    }
  }

  std::mutex mutex;  // guards everything below, up to threads
  std::condition_variable wake;
  std::condition_variable done;
  const std::function<void(uint32_t)>* current = nullptr;
  uint64_t generation = 0;
  uint32_t remaining = 0;
  bool quit = false;
  std::exception_ptr error;

  std::vector<std::thread> threads;
};

}  // namespace vge
