#version 450
#extension GL_GOOGLE_include_directive : require
#include "world.glsl"

layout(push_constant) uniform Draw { uint view; } draw;
layout(location = 0) in vec2 inNdc;
layout(location = 0) out vec4 outColor;

void main() {
  View view = views[draw.view];
  vec3 d = normalize(mat3(view.inverseView) * vec3(inNdc * frame.lens.xy, 1.0));
  float alpha = view.pane.w > 0.0 ? paneReflection(abs(dot(d, view.pane.xyz))) : 1.0;
  outColor = vec4(skyColor(placeOf(view.inverseView[3].xyz), d) * view.tint.rgb, alpha);
}
