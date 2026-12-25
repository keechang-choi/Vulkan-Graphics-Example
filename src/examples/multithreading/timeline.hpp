#pragma once

// std
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <vector>

namespace vge {

using Clock = std::chrono::steady_clock;

inline float milliseconds(Clock::duration duration) {
  return std::chrono::duration<float, std::milli>(duration).count();
}

// What each thread did when. Any thread may add to it.
class Timeline {
public:
  // Row of a thread. Workers follow after the last one.
  enum Row : uint32_t { kMain, kSimulation, kRender, kWorkers };
  enum class Work : uint32_t { kGui, kSimulate, kWait, kRecord, kSubmit };

  struct Span {
    uint32_t row;
    Work work;
    Clock::time_point start;
    Clock::time_point end;
  };

  // Measures from its creation to the end of the block.
  class Scope {
  public:
    Scope(Timeline& timeline, uint32_t row, Work work)
        : timeline(timeline), row(row), work(work), start(Clock::now()) {}
    ~Scope() { timeline.add({row, work, start, Clock::now()}); }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    Timeline& timeline;
    uint32_t row;
    Work work;
    Clock::time_point start;
  };

  void add(const Span& span) {
    std::lock_guard lock(mutex);
    spans.push_back(span);
    while (span.end - spans.front().end > std::chrono::milliseconds(500))
      spans.pop_front();
  }

  std::vector<Span> since(Clock::time_point time) {
    std::lock_guard lock(mutex);
    std::vector<Span> result;
    for (const Span& span : spans)
      if (span.end > time) result.push_back(span);
    return result;
  }

private:
  std::mutex mutex;
  std::deque<Span> spans;
};

}  // namespace vge
