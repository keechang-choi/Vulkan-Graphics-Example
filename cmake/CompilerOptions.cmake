# Options shared by the project's own targets (base, examples).
add_library(vge_options INTERFACE)

if(WIN32)
  target_compile_definitions(vge_options INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# MSVC is also true for clang-cl.
if(MSVC)
  target_compile_options(vge_options INTERFACE /utf-8 /bigobj /permissive- /Zc:__cplusplus)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
    target_compile_options(vge_options INTERFACE /MP)
  endif()
endif()

if(EMSCRIPTEN)
  # The examples report errors with exceptions, Vulkan-Hpp as well.
  target_compile_options(vge_options INTERFACE -fwasm-exceptions)
  target_link_options(vge_options INTERFACE -fwasm-exceptions)
endif()

if(MINGW)
  # Vulkan-Hpp exceeds the default COFF section limit in debug builds.
  target_compile_options(vge_options INTERFACE -Wa,-mbig-obj)
  # Do not depend on whichever libstdc++ DLL comes first in PATH.
  target_link_options(vge_options INTERFACE -static)
endif()
