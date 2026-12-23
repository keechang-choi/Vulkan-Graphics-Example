# Finds the Emscripten SDK of the web build and loads its toolchain file.
# Where it is: $VGE_EMSDK, or cmake/WebTools.local.cmake (written by
# scripts/setup_web.ps1), or the activated SDK ($EMSDK).
include("${CMAKE_CURRENT_LIST_DIR}/WebTools.local.cmake" OPTIONAL)
if(DEFINED ENV{VGE_EMSDK})
  set(VGE_EMSDK "$ENV{VGE_EMSDK}")
elseif(NOT VGE_EMSDK)
  set(VGE_EMSDK "$ENV{EMSDK}")
endif()
file(TO_CMAKE_PATH "${VGE_EMSDK}" VGE_EMSDK)

set(VGE_EMSCRIPTEN "${VGE_EMSDK}/upstream/emscripten")
if(NOT EXISTS "${VGE_EMSCRIPTEN}/emscripten-version.txt")
  message(FATAL_ERROR "Emscripten not found. Run scripts/setup_web.ps1, or set VGE_EMSDK to the emsdk directory.")
endif()
# WebGPU comes with the emdawnwebgpu port, exceptions and GLFW with later ones.
file(READ "${VGE_EMSCRIPTEN}/emscripten-version.txt" VERSION)
string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" VERSION "${VERSION}")
if(VERSION VERSION_LESS 4.0.10)
  message(FATAL_ERROR "Emscripten ${VERSION} in ${VGE_EMSDK} is too old, 4.0.10 or newer is needed. Run scripts/setup_web.ps1.")
endif()

# The SDK's own settings, also when another SDK is activated in this shell.
set(ENV{EM_CONFIG} "${VGE_EMSDK}/.emscripten")
set(ENV{EMSDK} "${VGE_EMSDK}")
file(GLOB PYTHON "${VGE_EMSDK}/python/*/python.exe")
if(PYTHON)
  list(GET PYTHON 0 PYTHON)
  set(ENV{EMSDK_PYTHON} "${PYTHON}")
endif()
include("${VGE_EMSCRIPTEN}/cmake/Modules/Platform/Emscripten.cmake")
