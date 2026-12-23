# The Vulkan functions for the browser, see the comment in vk_webgpu.cpp.
add_library(vk_webgpu STATIC vk_webgpu.cpp)
target_link_libraries(vk_webgpu PUBLIC vge_options vge_vulkan glfw)
target_compile_options(vk_webgpu PRIVATE --use-port=emdawnwebgpu)
target_link_options(vk_webgpu PUBLIC --use-port=emdawnwebgpu)
