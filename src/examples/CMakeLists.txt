# Here, because its rules only work for targets of the same directory.
include(Slang)

# Every subdirectory <name>/ containing <name>.cpp is built as executable <name>.
file(GLOB CHILDREN CONFIGURE_DEPENDS
  RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/*")

# WebGPU has neither command buffers of other threads, nor rays, nor atomic
# floats.
set(VGE_DESKTOP_ONLY multithreading path_tracer neural_image inverse_rendering
    radiance_fields)
# Their shaders need the automatic differentiation of Slang.
set(VGE_NEEDS_SLANG neural_image radiance_fields inverse_rendering)

foreach(EXAMPLE IN LISTS CHILDREN)
  if(EMSCRIPTEN AND EXAMPLE IN_LIST VGE_DESKTOP_ONLY)
    continue()
  endif()
  if(NOT VGE_SLANGC AND EXAMPLE IN_LIST VGE_NEEDS_SLANG)
    message(STATUS "Example: ${EXAMPLE} skipped, it needs slangc")
    continue()
  endif()
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${EXAMPLE}/${EXAMPLE}.cpp")
    continue()
  endif()
  message(STATUS "Example: ${EXAMPLE}")

  file(GLOB EXAMPLE_SRC CONFIGURE_DEPENDS "${EXAMPLE}/*.cpp" "${EXAMPLE}/*.hpp")
  add_executable(${EXAMPLE} ${EXAMPLE_SRC})
  target_link_libraries(${EXAMPLE} PRIVATE base)
  target_precompile_headers(${EXAMPLE} REUSE_FROM base)
  if(NOT EMSCRIPTEN)
    add_dependencies(${EXAMPLE} Shaders)
  endif()
  set_target_properties(${EXAMPLE} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin/$<CONFIG>"
    VS_DEBUGGER_WORKING_DIRECTORY "${PROJECT_BINARY_DIR}")
  if(EMSCRIPTEN)
    vge_web_example(${EXAMPLE})
  endif()
endforeach()
