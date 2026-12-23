set(VGE_EXTERNAL_DIR "${PROJECT_SOURCE_DIR}/external")

foreach(FILE
    glfw/CMakeLists.txt
    glm/glm/glm.hpp
    imgui/imgui.h
    Vulkan-Hpp/vulkan/vulkan.hpp
    VulkanMemoryAllocator/include/vk_mem_alloc.h)
  if(NOT EXISTS "${VGE_EXTERNAL_DIR}/${FILE}")
    message(FATAL_ERROR "Missing external/${FILE}. Run: git submodule update --init")
  endif()
endforeach()

# ---- Vulkan -----------------------------------------------------------------
# The SDK (or distro packages) provides the loader library and glslangValidator.
# The web build has no loader: src/webgpu implements the functions.
if(NOT EMSCRIPTEN)
  find_package(Vulkan REQUIRED)
endif()

# Vulkan-Hpp only compiles against the exact Vulkan header version it was
# generated from. Prefer the headers pinned by its own submodule, so that any
# installed SDK version works, and fall back to the SDK headers.
set(VGE_VULKAN_HEADERS "${VGE_EXTERNAL_DIR}/Vulkan-Hpp/Vulkan-Headers/include")
if(NOT EXISTS "${VGE_VULKAN_HEADERS}/vulkan/vulkan.h")
  set(VGE_VULKAN_HEADERS "${Vulkan_INCLUDE_DIRS}")
endif()

file(STRINGS "${VGE_EXTERNAL_DIR}/Vulkan-Hpp/vulkan/vulkan.hpp" LINE
  REGEX "VK_HEADER_VERSION == [0-9]+" LIMIT_COUNT 1)
string(REGEX REPLACE ".*VK_HEADER_VERSION == ([0-9]+).*" "\\1" HPP_VERSION "${LINE}")
file(STRINGS "${VGE_VULKAN_HEADERS}/vulkan/vulkan_core.h" LINE
  REGEX "^#define VK_HEADER_VERSION [0-9]+" LIMIT_COUNT 1)
string(REGEX REPLACE ".*VK_HEADER_VERSION ([0-9]+).*" "\\1" HEADER_VERSION "${LINE}")
if(NOT HPP_VERSION STREQUAL HEADER_VERSION)
  message(FATAL_ERROR
    "external/Vulkan-Hpp needs Vulkan header version ${HPP_VERSION}, but "
    "${VGE_VULKAN_HEADERS} has ${HEADER_VERSION}. Fetch the matching headers:\n"
    "  git -C external/Vulkan-Hpp submodule update --init Vulkan-Headers")
endif()
message(STATUS "Vulkan headers: ${VGE_VULKAN_HEADERS} (${HEADER_VERSION})")
message(STATUS "Vulkan loader: ${Vulkan_LIBRARIES}")

# Vulkan::Vulkan is not used because it would add the SDK headers as well.
add_library(vge_vulkan INTERFACE)
target_include_directories(vge_vulkan SYSTEM INTERFACE
  "${VGE_VULKAN_HEADERS}"
  "${VGE_EXTERNAL_DIR}/Vulkan-Hpp")
if(EMSCRIPTEN)
  target_compile_definitions(vge_vulkan INTERFACE VULKAN_HPP_ENABLE_DYNAMIC_LOADER_TOOL=0)
else()
  target_link_libraries(vge_vulkan INTERFACE ${Vulkan_LIBRARIES})
endif()

# ---- GLFW -------------------------------------------------------------------
if(EMSCRIPTEN)
  # The GLFW port of Emscripten: canvas, mouse and keyboard.
  add_library(glfw INTERFACE)
  target_compile_options(glfw INTERFACE --use-port=contrib.glfw3)
  target_link_options(glfw INTERFACE --use-port=contrib.glfw3)
else()
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  add_subdirectory("${VGE_EXTERNAL_DIR}/glfw" EXCLUDE_FROM_ALL)
endif()

# ---- Dear ImGui -------------------------------------------------------------
file(GLOB IMGUI_SRC CONFIGURE_DEPENDS "${VGE_EXTERNAL_DIR}/imgui/*.cpp")
add_library(imgui STATIC
  ${IMGUI_SRC}
  "${VGE_EXTERNAL_DIR}/imgui/backends/imgui_impl_glfw.cpp"
  "${VGE_EXTERNAL_DIR}/imgui/backends/imgui_impl_vulkan.cpp")
target_include_directories(imgui SYSTEM PUBLIC "${VGE_EXTERNAL_DIR}/imgui")
target_link_libraries(imgui PUBLIC glfw vge_vulkan)
if(EMSCRIPTEN)
  # Holds a VkDescriptorSet, which has 64 bits even where pointers have 32.
  target_compile_definitions(imgui PUBLIC "ImTextureID=unsigned long long")
  # New in the Clang of Emscripten, not ours to fix.
  target_compile_options(imgui PRIVATE -Wno-nontrivial-memcall)
endif()

# ---- Header-only libraries --------------------------------------------------
add_library(vge_headers INTERFACE)
target_include_directories(vge_headers SYSTEM INTERFACE
  "${VGE_EXTERNAL_DIR}"
  "${VGE_EXTERNAL_DIR}/glm"
  "${VGE_EXTERNAL_DIR}/VulkanMemoryAllocator/include"
  "${VGE_EXTERNAL_DIR}/CLI11"
  "${VGE_EXTERNAL_DIR}/tinygltf")
