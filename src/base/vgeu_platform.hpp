#pragma once

// std
#include <chrono>

namespace vgeu {
// Report failed assertions and crashes on stderr and through the exit code
// instead of a dialog that waits for the user. Only needed on Windows.
void disableErrorDialogs();

// std::this_thread::sleep_until() can be 15 ms late on Windows, about as long
// as a frame. This one is late by less than a millisecond.
void sleepUntil(std::chrono::steady_clock::time_point time);
}  // namespace vgeu
