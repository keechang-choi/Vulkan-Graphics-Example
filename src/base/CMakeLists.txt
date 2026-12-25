file(GLOB BASE_SRC CONFIGURE_DEPENDS *.cpp *.hpp)
if(EMSCRIPTEN)  # WebGPU has no ray tracing.
  list(FILTER BASE_SRC EXCLUDE REGEX "vge_acceleration_structure")
endif()

add_library(base STATIC ${BASE_SRC})
target_include_directories(base PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(base PUBLIC vge_options vge_vulkan vge_headers glfw imgui)
if(EMSCRIPTEN)
  target_link_libraries(base PUBLIC vk_webgpu)
endif()
# Most of the compile time is spent on this header.
target_precompile_headers(base PRIVATE <Vulkan-Hpp/vulkan/vulkan_raii.hpp>)

# Absolute paths, so the examples can be started from any working directory.
# The browser has a file system inside of the program instead, see cmake/Web.cmake.
if(EMSCRIPTEN)
  set(VGE_SHADERS_DIR /shaders)
  set(VGE_ASSETS_DIR /assets)
else()
  set(VGE_SHADERS_DIR "${VGE_SHADER_BINARY_DIR}")
  set(VGE_ASSETS_DIR "${PROJECT_SOURCE_DIR}/assets")
endif()
set_property(SOURCE vge_base.cpp APPEND PROPERTY COMPILE_DEFINITIONS
  "VGE_SHADERS_DIR=\"${VGE_SHADERS_DIR}\""
  "VGE_ASSETS_DIR=\"${VGE_ASSETS_DIR}\"")
