# Compiles shaders/<dir>/<file> to <build>/shaders/<dir>/<file>.spv
find_program(GLSLANG_VALIDATOR
  NAMES glslangValidator glslang
  HINTS "${Vulkan_GLSLANG_VALIDATOR_EXECUTABLE}" "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin"
  REQUIRED)

set(VGE_SHADER_SOURCE_DIR "${PROJECT_SOURCE_DIR}/shaders")
set(VGE_SHADER_BINARY_DIR "${PROJECT_BINARY_DIR}/shaders")

file(GLOB_RECURSE GLSL_FILES CONFIGURE_DEPENDS
  RELATIVE "${VGE_SHADER_SOURCE_DIR}"
  "${VGE_SHADER_SOURCE_DIR}/*.vert"
  "${VGE_SHADER_SOURCE_DIR}/*.frag"
  "${VGE_SHADER_SOURCE_DIR}/*.geom"
  "${VGE_SHADER_SOURCE_DIR}/*.comp"
  "${VGE_SHADER_SOURCE_DIR}/*.rgen"
  "${VGE_SHADER_SOURCE_DIR}/*.rchit"
  "${VGE_SHADER_SOURCE_DIR}/*.rmiss")

# Shared code pulled in with #include: a change recompiles every shader.
file(GLOB_RECURSE GLSL_INCLUDES CONFIGURE_DEPENDS "${VGE_SHADER_SOURCE_DIR}/*.glsl")

set(SPIRV_FILES "")
foreach(GLSL IN LISTS GLSL_FILES)
  set(SPIRV "${VGE_SHADER_BINARY_DIR}/${GLSL}.spv")
  get_filename_component(SPIRV_DIR "${SPIRV}" DIRECTORY)
  file(MAKE_DIRECTORY "${SPIRV_DIR}")
  set(TARGET_ENV "")
  if(GLSL MATCHES "\\.(rgen|rchit|rmiss)$|_rt\\.")
    set(TARGET_ENV --target-env vulkan1.2)  # ray tracing needs SPIR-V 1.4
  endif()
  add_custom_command(
    OUTPUT "${SPIRV}"
    COMMAND "${GLSLANG_VALIDATOR}" ${TARGET_ENV} -V "${VGE_SHADER_SOURCE_DIR}/${GLSL}" -o "${SPIRV}"
    DEPENDS "${VGE_SHADER_SOURCE_DIR}/${GLSL}" ${GLSL_INCLUDES}
    COMMENT "Compiling shader ${GLSL}"
    VERBATIM)
  list(APPEND SPIRV_FILES "${SPIRV}")
endforeach()

# The web build translates the sources itself (Web.cmake).
if(NOT EMSCRIPTEN)
  add_custom_target(Shaders ALL DEPENDS ${SPIRV_FILES})
endif()
