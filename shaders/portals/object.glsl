#include "world.glsl"
#include "light.glsl"
#include "clip.glsl"

layout(push_constant) uniform Draw { uint view; } draw;
layout(location = 0) in vec3 inWorld;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) flat in uint inObject;
layout(location = 0) out vec4 outColor;

void main() {
  clip();
  Object object = objects[inObject];
  View view = views[draw.view];
  vec3 n = normalize(inNormal);
  vec3 color = surfaceColor(object, inWorld, inUv);
  vec3 light = sunLight(inWorld, n) + ambientLight(placeOf(inWorld), n);
  // A pane reflects a part of the light. Blending adds it to what is behind.
  float alpha = 1.0;
  if (view.pane.w > 0.0)
    alpha = paneReflection(abs(dot(normalize(inWorld - view.inverseView[3].xyz), view.pane.xyz)));
  outColor = vec4(color * (light + object.color.w) * view.tint.rgb, alpha);
}
