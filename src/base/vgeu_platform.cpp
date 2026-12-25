// Kept apart from the Vulkan code, windows.h defines clashing macros.
#include "vgeu_platform.hpp"

#ifdef _WIN32
#include <windows.h>
#ifdef _MSC_VER
#include <crtdbg.h>
#include <stdlib.h>
#endif
#endif

// std
#include <thread>

namespace vgeu {
void disableErrorDialogs() {
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
#ifdef _MSC_VER
  _set_error_mode(_OUT_TO_STDERR);
  _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
  for (int type = 0; type < _CRT_ERRCNT; type++) {
    _CrtSetReportMode(type, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(type, _CRTDBG_FILE_STDERR);
  }
#endif
#endif
}

void sleepUntil(std::chrono::steady_clock::time_point time) {
#if defined(_WIN32) && defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
  // One timer per thread, closed by Windows at the end of the program.
  thread_local HANDLE timer = CreateWaitableTimerExW(
      nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
      TIMER_ALL_ACCESS);
  if (timer) {
    const auto wait = std::chrono::duration_cast<std::chrono::nanoseconds>(
        time - std::chrono::steady_clock::now());
    if (wait.count() <= 0) return;
    LARGE_INTEGER due;
    due.QuadPart = -(wait.count() / 100);  // relative, in units of 100 ns
    if (SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) {
      WaitForSingleObject(timer, INFINITE);
      return;
    }
  }
#endif
  std::this_thread::sleep_until(time);
}
}  // namespace vgeu
