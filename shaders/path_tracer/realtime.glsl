// Pictures of the real time renderer. Each frame has only one path per pixel.
// The rest comes from the frames before and from the neighbors, and these
// pictures say which of them belong together.

layout(set = 1, binding = 0, rgba16f) uniform image2D noisyLight;  // without the color of the surface
layout(set = 1, binding = 1, rgba16f) uniform image2D surfaceColor;
layout(set = 1, binding = 2, rgba16f) uniform image2D directLightImage;  // lamps, sky, clear reflections
// x: normal, y: distance, z: object + 1, w: how far light may be blurred
layout(set = 1, binding = 3, rgba32ui) uniform uimage2D guide;
layout(set = 1, binding = 4, rgba32ui) uniform readonly uimage2D guideBefore;
layout(set = 1, binding = 5, rgba16f) uniform image2D history;  // w: variance
layout(set = 1, binding = 6, rgba16f) uniform readonly image2D historyBefore;
// Brightness, its square, number of frames
layout(set = 1, binding = 7, rgba16f) uniform image2D moments;
layout(set = 1, binding = 8, rgba16f) uniform readonly image2D momentsBefore;
layout(set = 1, binding = 9, rgba16f) uniform image2D workA;
layout(set = 1, binding = 10, rgba16f) uniform image2D workB;
layout(set = 1, binding = 11, rgba16f) uniform image2D smoothPicture;
layout(set = 1, binding = 12, rgba16f) uniform readonly image2D smoothPictureBefore;
layout(set = 1, binding = 13, rgba32f) uniform image2D shown;

const uint kThroughGlass = 0x80000000u;  // in the number of the object

struct Guide { vec3 normal; float distance; uint object; float blur; };

vec2 signNotZero(vec2 v) { return vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0); }

uvec4 packGuide(Guide g) {
  // A direction as a point on an octahedron that is unfolded to a square
  vec2 p = g.normal.xy / (abs(g.normal.x) + abs(g.normal.y) + abs(g.normal.z));
  if (g.normal.z < 0.0) p = (1.0 - abs(p.yx)) * signNotZero(p);
  return uvec4(packSnorm2x16(p), floatBitsToUint(g.distance), g.object, floatBitsToUint(g.blur));
}

Guide unpackGuide(uvec4 v) {
  vec2 p = unpackSnorm2x16(v.x);
  vec3 n = vec3(p, 1.0 - abs(p.x) - abs(p.y));
  if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * signNotZero(n.xy);
  return Guide(normalize(n), uintBitsToFloat(v.y), v.z, uintBitsToFloat(v.w));
}

// Where was that point in the frame before? In texels, so whole numbers are
// the middles of pixels. For something in a mirror this is the point behind
// the mirror where it seems to be. expected: its distance back then
vec2 findBefore(ivec2 pixel, ivec2 size, float distance, out float expected) {
  vec2 ndc = (vec2(pixel) + 0.5 + frame.jitter.xy) / vec2(size) * 2.0 - 1.0;
  vec3 direction = normalize(mat3(frame.inverseView) * vec3(ndc * frame.lens.xy, 1.0));
  vec3 p = frame.inverseView[3].xyz + direction * distance;
  expected = length(p - frame.previousCamera.xyz);
  vec4 clip = frame.previousViewProjection * vec4(p, 1.0);
  if (clip.w <= 0.0) return vec2(-10.0);
  // Without the jitter of this frame: a camera that stands still finds the
  // same pixel again and not something between pixels.
  return (clip.xy / clip.w * 0.5 + 0.5) * vec2(size) - 0.5 - frame.jitter.xy;
}
