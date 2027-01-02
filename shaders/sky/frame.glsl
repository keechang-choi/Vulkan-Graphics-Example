// Matches FrameUbo in sky.hpp. Directions: x north, y up, z west. Lengths: km.
layout(set = 0, binding = 0) uniform Frame {
  mat4 view;          // from the camera to the world
  mat4 previousView;
  vec4 lens;          // half the size of the picture (see kBend), 1: whole sky
  vec4 previousLens;  // w: pixels of the weather map
  vec4 size;          // of all clouds, of the picture of the clouds in one frame
  vec4 sun;           // direction, w: real elevation without refraction
  vec4 moon;          // direction, w: brightness compared to the sun
  vec4 light;         // direction to what lights the clouds, w: brightness
  vec4 air;           // amount of air, of haze, of ozone, strength of refraction
  vec4 low;           // base, highest top, cover of heaps, cover of the sheet
  vec4 lowShape;      // height of heaps, thickness of the sheet, towers, rain
  vec4 mid;           // base, thickness, cover, 0: sheet to 1: heaps
  vec4 high;          // base, thickness, fibers, veil
  vec4 highShape;     // ripples, flat crystals, regular crystals, exposure
  vec4 lowMoved;      // way against the wind so far, zw: in this frame
  vec4 midMoved;
  vec4 highMoved;
  vec4 shear;         // axis of fibers and waves, wind shear, time of the clouds (s)
  vec4 lateLow;       // the weather some time ago: heaps, sheet, towers, rain
  vec4 lateHigh;      // middle, its heaps, fibers, height of heaps
  vec4 mainLayer;     // how much low, middle and high clouds stand out
  vec4 steps;         // most steps, frame number, pixels per pixel, 1: no history
  vec4 gusts[6];      // wind of the mouse: middle, way. In units of the height
                      //   over the viewer, so that it fits to all layers
  vec4 gustCount;     // x: how many
  vec4 waves;         // streets, waves of the middle clouds, of the sheet
  vec4 rare;          // virga, lenses, nets, fog in the valleys
  vec4 hole;          // in the middle clouds: place in moving air, radius, amount
  vec4 plane;         // place of an airplane, its direction
  vec4 trail;         // height, 0: none to 1, length, seconds
  vec4 flash;         // lightning: direction, elevation, brightness, its shape
  vec4 pick;          // direction to tell the name of, number of the question
  vec4 since;         // how far low (xy) and middle clouds (zw) have moved since
                      //   the weather map was drawn
  vec4 rough;         // high clouds (xy), z: 0 all steps to 2 few steps
  vec4 window;        // its size: the clouds can be smaller. zw: lowest and highest
                      //   place in the grid of light
  vec4 tops;          // of low, middle, high clouds and of all. A layer that is
                      //   not there ends at its base, and no step is lost in it
} frame;

const float PI = 3.14159265358979;
const float kEye = 0.3;  // height of the viewer: a hill

// How much higher than the lowest ones clouds of the same layer can be, km
const float kLowSpread = 1.9;
const float kMidSpread = 3.0;
const float kHighSpread = 4.4;

float luminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }
float saturate(float x) { return clamp(x, 0.0, 1.0); }

// A flat picture (1.0) of a wide view draws out everything at its corners, and
// clouds there look like a photo of something fast. This is a part of the way to
// a picture that keeps all shapes (0.5): tan(kBend * angle) / kBend from the middle.
const float kBend = 0.9;

// Direction of a place in the window, 0 to 1. w: 0 outside of the round picture
vec4 directionOf(vec2 uv, mat4 view, vec4 lens) {
  vec2 p = uv * 2.0 - 1.0;
  if (lens.z > 0.5) {  // all of the sky in a circle, north on top
    p *= lens.xy;
    float r = length(p);
    float angle = min(r, 1.0) * 0.5 * PI;
    vec2 d = r > 1e-5 ? p / r : vec2(0.0);
    // Seen from below: west is on the right when north is on top.
    vec3 dome = vec3(-d.y * sin(angle), cos(angle), d.x * sin(angle));
    return vec4(dome, r < 1.0 ? 1.0 : 0.0);
  }
  p *= lens.xy;
  float r = length(p), angle = atan(kBend * r) / kBend;
  vec2 side = r > 1e-6 ? p / r * sin(angle) : vec2(0.0);
  return vec4(normalize(mat3(view) * vec3(side, cos(angle))), 1.0);
}

// The other way round. z: 0 if it is behind the viewer
vec3 placeOf(vec3 d, mat4 view, vec4 lens) {
  if (lens.z > 0.5) {
    float r = acos(clamp(d.y, -1.0, 1.0)) / (0.5 * PI);
    vec2 flat2 = length(d.xz) > 1e-6 ? normalize(vec2(d.z, -d.x)) : vec2(0.0);
    return vec3(flat2 * r / lens.xy * 0.5 + 0.5, 1.0);
  }
  vec3 c = transpose(mat3(view)) * d;
  float angle = acos(clamp(c.z, -1.0, 1.0)), l = length(c.xy);
  if (angle > 1.9) return vec3(0.0);
  vec2 p = l > 1e-7 ? c.xy / l * tan(kBend * angle) / kBend : vec2(0.0);
  return vec3(p / lens.xy * 0.5 + 0.5, 1.0);
}

// How far the wind of the mouse has pushed the air at a height, in km.
// strength: 0 to 1
vec2 pushed(vec2 p, float h, out float strength) {
  vec2 way = vec2(0.0);
  strength = 0.0;
  float up = max(h - kEye, 0.1);
  vec2 q = p / up;
  for (int i = 0; i < int(frame.gustCount.x); i++) {
    vec4 g = frame.gusts[i];
    // About the same size on the screen, everywhere in the sky
    float size = 0.3 * pow(1.0 + dot(g.xy, g.xy), 0.75);
    vec2 o = (q - g.xy - g.zw) / size;
    float near = exp(-dot(o, o));
    way += g.zw * near;
    strength += near * length(g.zw) / size;
  }
  strength = min(strength, 1.0);
  return way * up;
}

float hash12(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
vec3 hash32(vec2 p) {
  vec3 q = fract(vec3(p.xyx) * vec3(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yxz + 33.33);
  return fract((q.xxy + q.yzz) * q.zyx);
}
vec3 hash33(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.xxy + p.yxx) * p.zyx);
}
