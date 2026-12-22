#pragma once

namespace vgeu {
// Report failed assertions and crashes on stderr and through the exit code
// instead of a dialog that waits for the user. Only needed on Windows.
void disableErrorDialogs();
}  // namespace vgeu
