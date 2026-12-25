#version 450
// Step 7: the depth of the opaque things for all samples of a pixel
layout(set = 0, binding = 0) uniform sampler2D opaqueDepth;
layout(location = 0) out vec4 outColor;

void main() {
  outColor = vec4(0.0);
  gl_FragDepth = texelFetch(opaqueDepth, ivec2(gl_FragCoord.xy), 0).r;
}
