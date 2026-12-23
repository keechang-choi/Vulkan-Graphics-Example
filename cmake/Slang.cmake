# Some examples have their shaders in Slang too, to compare: run them with
# --shaders slang. Without slangc only the GLSL versions are built.
#
# A function <name>_<stage> in shaders/<dir>/*.slang becomes
# <build>/shaders/slang/<dir>/<name>.<stage>.spv. All files of a directory
# together must have every shader that the example loads.
include("${CMAKE_CURRENT_LIST_DIR}/WebTools.local.cmake" OPTIONAL)
find_program(VGE_SLANGC slangc
  HINTS "${VGE_SLANG_DIR}" "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
  NO_CMAKE_FIND_ROOT_PATH)
set(SLANG_SPIRV "")
if(NOT VGE_SLANGC)
  message(STATUS "slangc not found, no Slang shaders")
  return()
endif()

file(GLOB_RECURSE SLANG_FILES CONFIGURE_DEPENDS
  RELATIVE "${VGE_SHADER_SOURCE_DIR}" "${VGE_SHADER_SOURCE_DIR}/*.slang")
file(GLOB SLANG_COMMON CONFIGURE_DEPENDS "${VGE_SHADER_SOURCE_DIR}/common/*.slang")
foreach(SLANG IN LISTS SLANG_FILES)
  get_filename_component(DIR "${SLANG}" DIRECTORY)
  if(DIR STREQUAL "common")
    continue()
  endif()
  set(SOURCE "${VGE_SHADER_SOURCE_DIR}/${SLANG}")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SOURCE}")
  file(READ "${SOURCE}" CODE)
  string(REGEX MATCHALL "\n[A-Za-z0-9_]+ [A-Za-z0-9_]+_(vert|geom|frag|comp)\\(" LINES "${CODE}")
  # One can be there twice, for each target.
  list(TRANSFORM LINES REPLACE "\n[A-Za-z0-9_]+ " " ")
  list(REMOVE_DUPLICATES LINES)
  foreach(LINE IN LISTS LINES)
    string(REGEX MATCH " (([A-Za-z0-9_]+)_(vert|geom|frag|comp))\\(" _ "${LINE}")
    set(ENTRY "${CMAKE_MATCH_1}")
    set(STAGE "${CMAKE_MATCH_3}")
    set(OUTPUT "${DIR}/${CMAKE_MATCH_2}.${STAGE}")
    set(OPTIONS "")
    if(OUTPUT MATCHES "no_atomic_add")
      if(EMSCRIPTEN)
        continue()
      endif()
      set(OPTIONS -DNO_FLOAT_ATOMICS)
    endif()
    if(EMSCRIPTEN)
      set(WGSL "${PROJECT_BINARY_DIR}/wgsl/slang/${OUTPUT}.wgsl")
      if(STAGE STREQUAL "geom")
        # vk_webgpu.cpp only needs to know that there is one.
        file(CONFIGURE OUTPUT "${WGSL}" CONTENT "// The vertex shader does this.\n")
        list(APPEND SLANG_EMBED_${DIR} "${WGSL}@/shaders/slang/${OUTPUT}.spv")
        continue()
      endif()
      list(APPEND SLANG_WGSL_${DIR} "${WGSL}")
      list(APPEND SLANG_EMBED_${DIR} "${WGSL}@/shaders/slang/${OUTPUT}.spv")
      add_custom_command(OUTPUT "${WGSL}"
        COMMAND "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/slang_to_wgsl.py"
          "${VGE_TINT}" "${VGE_SLANGC}" "${SOURCE}" ${ENTRY} "${WGSL}"
        DEPENDS "${SOURCE}" ${SLANG_COMMON}
          "${PROJECT_SOURCE_DIR}/scripts/slang_to_wgsl.py"
          "${PROJECT_SOURCE_DIR}/scripts/glsl_to_wgsl.py"
        COMMENT "Translating Slang shader ${OUTPUT}" VERBATIM)
    else()
      # Through GLSL, as the SPIR-V slangc writes itself needs more device
      # features and newer validation layers.
      set(SPIRV "${VGE_SHADER_BINARY_DIR}/slang/${OUTPUT}.spv")
      file(MAKE_DIRECTORY "${VGE_SHADER_BINARY_DIR}/slang/${DIR}")
      list(APPEND SLANG_SPIRV "${SPIRV}")
      add_custom_command(OUTPUT "${SPIRV}"
        COMMAND "${VGE_SLANGC}" "${SOURCE}" -entry ${ENTRY} -target spirv
          -matrix-layout-column-major -emit-spirv-via-glsl ${OPTIONS} -o "${SPIRV}"
        DEPENDS "${SOURCE}" ${SLANG_COMMON}
        COMMENT "Compiling Slang shader ${OUTPUT}" VERBATIM)
    endif()
  endforeach()
endforeach()
if(NOT EMSCRIPTEN)
  add_custom_target(SlangShaders ALL DEPENDS ${SLANG_SPIRV})
  add_dependencies(Shaders SlangShaders)
endif()
