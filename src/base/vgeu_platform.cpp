// Kept apart from the Vulkan code, windows.h defines clashing macros.
#include "vgeu_platform.hpp"

#ifdef _WIN32
#include <windows.h>
#ifdef _MSC_VER
#include <crtdbg.h>
#include <stdlib.h>
#endif
#endif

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
}  // namespace vgeu
