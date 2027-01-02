# What only the web build does: GLSL to WGSL, and packing an example into
#   build/web/bin/<config>/<example>.js + .wasm + .data (models and textures)
# to be started with web/vge.js.

# The compiler reads these at build time too, where another activated SDK may
# have left its own values (EmscriptenToolchain.cmake has set the right ones).
set(EM_ENV "\"${CMAKE_COMMAND}\" -E env EMSDK=\"$ENV{EMSDK}\" EM_CONFIG=\"$ENV{EM_CONFIG}\"")
if(DEFINED ENV{EMSDK_PYTHON})
  string(APPEND EM_ENV " EMSDK_PYTHON=\"$ENV{EMSDK_PYTHON}\"")
endif()
set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${EM_ENV}")
set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK "${EM_ENV}")

include("${CMAKE_CURRENT_LIST_DIR}/WebTools.local.cmake" OPTIONAL)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# The files in assets/ that each example loads.
set(FOX models/fox-normal)
set(APPLE models/apple)
set(SHIP models/dutch_ship_medium_1k)
set(HELMET models/DamagedHelmet/glTF)
set(GOLD models/sphere/pirate-gold)
set(HDR textures/hdr/tree_lined_driveway_4k.hdr)
set(VGE_ASSETS_pipelines models/apple-vertex-color.gltf)
set(VGE_ASSETS_animation ${FOX} models/bone5.gltf)
set(VGE_ASSETS_particle ${FOX} ${APPLE} ${SHIP}
  models/bone.gltf models/bone4.gltf models/bone5.gltf)
set(VGE_ASSETS_pbd ${FOX} ${APPLE} ${SHIP} models/circleExtraInnerPoints2.gltf)
set(VGE_ASSETS_cloth ${FOX} ${APPLE} models/koreanFlag)
set(VGE_ASSETS_deferred models/metal_plate ${HELMET})
set(VGE_ASSETS_pbr models/metal_plate ${HELMET} ${GOLD} ${HDR}
  models/sphere/smooth_sphere.gltf models/sphere/smooth_sphere.bin)
set(VGE_ASSETS_soap_bubble ${HELMET} ${GOLD} ${SHIP} ${APPLE} ${HDR}
  models/fox
  models/sphere/smooth_sphere.gltf models/sphere/smooth_sphere.bin)
set(VGE_ASSETS_portals ${FOX})
set(VGE_ASSETS_oit ${FOX})
set(VGE_ASSETS_antialiasing ${FOX})
set(VGE_ASSETS_gaussian_splatting ${FOX} ${APPLE} ${HELMET})
set(VGE_ASSETS_fur ${FOX} ${APPLE} ${SHIP} ${HELMET} ${HDR}
  models/sphere/smooth_sphere.gltf models/sphere/smooth_sphere.bin)

# Smaller textures than on the desktop, see scripts/web_assets.py
set(VGE_WEB_ASSETS_DIR "${PROJECT_BINARY_DIR}/assets")
if(NOT VGE_PYTHON)
  set(VGE_PYTHON "${Python3_EXECUTABLE}")
endif()
execute_process(COMMAND "${VGE_PYTHON}" -c "import PIL, numpy"
  RESULT_VARIABLE NO_PILLOW OUTPUT_QUIET ERROR_QUIET)
if(NO_PILLOW)
  message(FATAL_ERROR "${VGE_PYTHON} lacks pillow or numpy. Run scripts/setup_web.ps1, or set VGE_PYTHON.")
endif()

# Directories in shaders/ apart from the example's own.
set(VGE_SHADERS_pbr common)
set(VGE_SHADERS_soap_bubble common)
set(VGE_SHADERS_fur common)
set(VGE_SHADERS_oit common)
set(VGE_SHADERS_antialiasing common)
set(VGE_SHADERS_gaussian_splatting common)
set(VGE_SHADERS_sky common)

find_program(VGE_TINT tint HINTS "$ENV{VGE_TINT_DIR}" "${VGE_TINT_DIR}"
  NO_CMAKE_FIND_ROOT_PATH)
if(NOT VGE_TINT)
  message(FATAL_ERROR "tint, the WGSL compiler of Dawn, was not found. Run scripts/setup_web.ps1, or set VGE_TINT_DIR.")
endif()

set(VGE_WGSL_DIR "${PROJECT_BINARY_DIR}/wgsl")
set(TRANSLATE "${Python3_EXECUTABLE}" "${PROJECT_SOURCE_DIR}/scripts/glsl_to_wgsl.py")

# Translates shaders/<dir>/* and returns "file@path in the program" entries. The
# examples open them under their usual names, ending in .spv.
function(vge_web_shaders DIR OUT_FILES OUT_EMBED)
  set(FILES "")
  set(EMBED "")
  foreach(GLSL IN LISTS GLSL_FILES)
    # cloth.comp works without float atomics on the web.
    # WebGPU has no rays (_rt).
    if(NOT GLSL MATCHES "^${DIR}/" OR GLSL MATCHES "no_atomic_add|_rt\\.")
      continue()
    endif()
    set(WGSL "${VGE_WGSL_DIR}/${GLSL}.wgsl")
    if(GLSL MATCHES "\\.geom$")
      # vk_webgpu.cpp only needs to know that there is one.
      file(CONFIGURE OUTPUT "${WGSL}" CONTENT "// The vertex shader does this.\n")
      list(APPEND EMBED "${WGSL}@/shaders/${GLSL}.spv")
      continue()
    endif()
    add_custom_command(
      OUTPUT "${WGSL}"
      COMMAND ${TRANSLATE} "${VGE_TINT}" "${GLSLANG_VALIDATOR}"
        "${VGE_SHADER_SOURCE_DIR}/${GLSL}" "${WGSL}"
      DEPENDS "${VGE_SHADER_SOURCE_DIR}/${GLSL}" ${GLSL_INCLUDES}
        "${PROJECT_SOURCE_DIR}/scripts/glsl_to_wgsl.py"
      COMMENT "Translating shader ${GLSL}"
      VERBATIM)
    list(APPEND FILES "${WGSL}")
    list(APPEND EMBED "${WGSL}@/shaders/${GLSL}.spv")
  endforeach()
  set(${OUT_FILES} "${FILES}" PARENT_SCOPE)
  set(${OUT_EMBED} "${EMBED}" PARENT_SCOPE)
endfunction()

# The Vulkan backend of ImGui contains its shaders as SPIR-V.
set(IMGUI_WGSL "${VGE_WGSL_DIR}/imgui/imgui.vert.wgsl" "${VGE_WGSL_DIR}/imgui/imgui.frag.wgsl")
set(IMGUI_BACKEND "${VGE_EXTERNAL_DIR}/imgui/backends/imgui_impl_vulkan.cpp")
add_custom_command(
  OUTPUT ${IMGUI_WGSL}
  COMMAND ${TRANSLATE} "${VGE_TINT}" --imgui "${IMGUI_BACKEND}" "${VGE_WGSL_DIR}/imgui"
  DEPENDS "${IMGUI_BACKEND}" "${PROJECT_SOURCE_DIR}/scripts/glsl_to_wgsl.py"
  COMMENT "Translating the shaders of ImGui"
  VERBATIM)
add_custom_target(imgui_wgsl DEPENDS ${IMGUI_WGSL})

# Shared by several examples
vge_web_shaders(common COMMON_WGSL COMMON_EMBED)
add_custom_target(common_wgsl DEPENDS ${COMMON_WGSL})

set(VGE_WEB_PAGE "${PROJECT_SOURCE_DIR}/web/vge.js"
  "${PROJECT_SOURCE_DIR}/web/controls.js" "${PROJECT_SOURCE_DIR}/web/index.html")

set_property(GLOBAL APPEND PROPERTY JOB_POOLS web_assets=1)

function(vge_web_example EXAMPLE)
  vge_web_shaders(${EXAMPLE} FILES EMBED)
  add_custom_target(${EXAMPLE}_wgsl DEPENDS ${FILES})
  add_dependencies(${EXAMPLE} ${EXAMPLE}_wgsl imgui_wgsl)
  if(SLANG_WGSL_${EXAMPLE})
    add_custom_target(${EXAMPLE}_slang DEPENDS ${SLANG_WGSL_${EXAMPLE}})
    add_dependencies(${EXAMPLE} ${EXAMPLE}_slang)
    list(APPEND EMBED ${SLANG_EMBED_${EXAMPLE}})
  endif()
  if("common" IN_LIST VGE_SHADERS_${EXAMPLE})
    add_dependencies(${EXAMPLE} common_wgsl)
    list(APPEND EMBED ${COMMON_EMBED})
  endif()
  list(APPEND EMBED
    "${VGE_WGSL_DIR}/imgui/imgui.vert.wgsl@/shaders/imgui/imgui.vert.wgsl"
    "${VGE_WGSL_DIR}/imgui/imgui.frag.wgsl@/shaders/imgui/imgui.frag.wgsl")
  # Small examples have everything in the .wasm, the others also load a .data
  # file (Emscripten cannot mix the two).
  set(PACK --embed-file)
  set(SOURCES "")
  foreach(ASSET IN LISTS VGE_ASSETS_${EXAMPLE})
    set(PACK --preload-file)
    list(APPEND EMBED "${VGE_WEB_ASSETS_DIR}/${ASSET}@/assets/${ASSET}")
    file(GLOB_RECURSE ASSET_FILES CONFIGURE_DEPENDS
      "${PROJECT_SOURCE_DIR}/assets/${ASSET}"
      "${PROJECT_SOURCE_DIR}/assets/${ASSET}/*")
    list(APPEND SOURCES ${ASSET_FILES})
  endforeach()
  set(ASSETS_DONE "")
  if(SOURCES)
    set(ASSETS_DONE "${VGE_WEB_ASSETS_DIR}/${EXAMPLE}.done")
    # One after the other, the examples share files.
    add_custom_command(OUTPUT "${ASSETS_DONE}"
      COMMAND "${VGE_PYTHON}" "${PROJECT_SOURCE_DIR}/scripts/web_assets.py"
        "${PROJECT_SOURCE_DIR}/assets" "${VGE_WEB_ASSETS_DIR}"
        ${VGE_ASSETS_${EXAMPLE}}
      COMMAND "${CMAKE_COMMAND}" -E touch "${ASSETS_DONE}"
      DEPENDS ${SOURCES} "${PROJECT_SOURCE_DIR}/scripts/web_assets.py"
      JOB_POOL web_assets
      COMMENT "Shrinking the assets of ${EXAMPLE}"
      VERBATIM)
    add_custom_target(${EXAMPLE}_assets DEPENDS "${ASSETS_DONE}")
    add_dependencies(${EXAMPLE} ${EXAMPLE}_assets)
  endif()
  foreach(ENTRY IN LISTS EMBED)
    target_link_options(${EXAMPLE} PRIVATE "SHELL:${PACK} \"${ENTRY}\"")
  endforeach()
  set_property(TARGET ${EXAMPLE} PROPERTY LINK_DEPENDS
    ${FILES} ${IMGUI_WGSL} ${VGE_WEB_PAGE} ${ASSETS_DONE}
    ${SLANG_WGSL_${EXAMPLE}})
  target_link_options(${EXAMPLE} PRIVATE
    -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web
    # web/vge.js calls main() with the arguments of the page
    -sINVOKE_RUN=0 -sEXPORTED_RUNTIME_METHODS=callMain
    -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=1MB
    "$<$<CONFIG:Debug>:-sASSERTIONS>")
  set_target_properties(${EXAMPLE} PROPERTIES SUFFIX .js)
  add_custom_command(TARGET ${EXAMPLE} POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
      ${VGE_WEB_PAGE}
      "$<TARGET_FILE_DIR:${EXAMPLE}>")
endfunction()
