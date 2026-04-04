if(WIN32)
  message(STATUS "OS: windows")
else()
  message(STATUS "OS: not windows")
endif()

cmake_minimum_required(VERSION 3.11.0)

set(NAME VulkanGraphicsExample)

option(LLVM "Use LLVM/Clang compiler" OFF)
if(WIN32)
  if("$ENV{VK_SDK_PATH}" STREQUAL "")
    set(VK_SDK_PATH C:/VulkanSDK/1.3.216.0)
  else()
    set(VK_SDK_PATH "$ENV{VK_SDK_PATH}")
    file(TO_CMAKE_PATH ${VK_SDK_PATH} VK_SDK_PATH)
  endif()

  message("VK_SDK_PATH = ${VK_SDK_PATH}")

  message(STATUS "using ${CMAKE_GENERATOR}")
  message(STATUS "build type: ${CMAKE_BUILD_TYPE}")

  if(WIN32)
    # set(LLVM "True")
    if(LLVM)
      # Visual Studio / LLVM generator automatically sets up include/lib paths.
      set(USE_LLVM "True")
      # Optionally allow the user to specify the root of their VS install
      # via LLVM_PATH for informational purposes (not required by CMake).
      
      set(LLVM_PATH "C:/Program Files/LLVM")
      file(TO_CMAKE_PATH ${LLVM_PATH} LLVM_PATH)
      message(STATUS "LLVM_PATH = ${LLVM_PATH}")
      set(CMAKE_C_COMPILER ${LLVM_PATH}/bin/clang.exe)
      set(CMAKE_CXX_COMPILER ${LLVM_PATH}/bin/clang++.exe)
      message(STATUS "LLVM compiler detected: ${CMAKE_CXX_COMPILER_ID} (${CMAKE_CXX_COMPILER})")

    elseif(DEFINED ENV{MINGW_PATH})
      # user-specified MinGW installation
      set(MINGW_PATH "$ENV{MINGW_PATH}")
      file(TO_CMAKE_PATH ${MINGW_PATH} MINGW_PATH)
      message(STATUS "Using MinGW from ${MINGW_PATH}")
      set(USE_MINGW "True")
      set(CMAKE_C_COMPILER ${MINGW_PATH}/bin/gcc.exe)
      set(CMAKE_CXX_COMPILER ${MINGW_PATH}/bin/g++.exe)
      # mingw runtime issue
      # set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -D__USE_MINGW_ANSI_STDIO=1")
    else()
      # default MinGW path if nothing else is specified
      set(MINGW_PATH "C:/Program Files/mingw-w64/x86_64-12.2.0-release-posix-seh-rt_v10-rev1/mingw64")
      message(STATUS "Default MINGW_PATH = ${MINGW_PATH}")
      set(USE_MINGW "True")
      set(CMAKE_C_COMPILER ${MINGW_PATH}/bin/gcc.exe)
      set(CMAKE_CXX_COMPILER ${MINGW_PATH}/bin/g++.exe)
    endif()
  endif()
endif()
# add compiler versioin c++17
set(CMAKE_CXX_STANDARD 17)
project(${NAME})

if(DEFINED VK_SDK_PATH)
  set(Vulkan_INCLUDE_DIRS "${VK_SDK_PATH}/Include")
  set(Vulkan_LIBRARIES "${VK_SDK_PATH}/Lib")
  set(Vulkan_FOUND "True")
else()
  find_package(Vulkan REQUIRED)
  message(STATUS "Found Vulkan: $ENV{VULKAN_SDK}")
endif()

if(NOT Vulkan_FOUND)
  message(FATAL_ERROR "Could not find Vulkan library!")
else()
  message(STATUS "Using vulkan lib at: ${Vulkan_LIBRARIES}")
endif()

include_directories(
  ${Vulkan_INCLUDE_DIRS}
  external
  external/glm
  external/glfw/include
  external/Vulkan-Hpp
  external/VulkanMemoryAllocator/include
  external/imgui
  external/CLI11
  external/tinygltf
  src/base
)

if(USE_MINGW)
  include_directories(${MINGW_PATH}/include)
  link_directories(${MINGW_PATH}/lib)
else(USE_LLVM)
  include_directories(${LLVM_PATH}/include)
  link_directories(${LLVM_PATH}/lib)
endif()

add_subdirectory(${PROJECT_SOURCE_DIR}/external/glfw)
add_subdirectory(src/base)
add_subdirectory(src/examples)

# ############# Build SHADERS #######################

# Find all vertex and fragment sources within shaders directory
# taken from VBlancos vulkan tutorial
# https://github.com/vblanco20-1/vulkan-guide/blob/all-chapters/CMakeLists.txt
find_program(GLSL_VALIDATOR glslangValidator HINTS
  ${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE}
  /usr/bin
  /usr/local/bin
  ${VK_SDK_PATH}/Bin
  ${VK_SDK_PATH}/Bin32
  $ENV{VULKAN_SDK}/Bin/
  $ENV{VULKAN_SDK}/Bin32/
)

# get all .vert and .frag files in shaders directory
file(GLOB_RECURSE GLSL_SOURCE_FILES
  "${PROJECT_SOURCE_DIR}/shaders/*.frag"
  "${PROJECT_SOURCE_DIR}/shaders/*.vert"
  "${PROJECT_SOURCE_DIR}/shaders/*.comp"
  "${PROJECT_SOURCE_DIR}/shaders/*.geom"
)

# Shared headers pulled in with #include: any change rebuilds every shader.
file(GLOB_RECURSE GLSL_INCLUDE_FILES "${PROJECT_SOURCE_DIR}/shaders/*.glsl")

foreach(GLSL ${GLSL_SOURCE_FILES})
  get_filename_component(FILE_NAME ${GLSL} NAME)
  get_filename_component(FILE_PATH ${GLSL} PATH)
  get_filename_component(LAST_DIR_NAME ${FILE_PATH} NAME)
  set(SPIRV "${PROJECT_SOURCE_DIR}/shaders/${LAST_DIR_NAME}/${FILE_NAME}.spv")
  add_custom_command(
    OUTPUT ${SPIRV}
    COMMAND ${GLSL_VALIDATOR} -V ${GLSL} -o ${SPIRV}
    DEPENDS ${GLSL} ${GLSL_INCLUDE_FILES})
  list(APPEND SPIRV_BINARY_FILES ${SPIRV})
endforeach(GLSL)

add_custom_target(
  Shaders
  DEPENDS ${SPIRV_BINARY_FILES}
)