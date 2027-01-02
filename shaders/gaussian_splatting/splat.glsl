struct Gaussian {
  vec4 position;  // w: opacity
  vec4 scale;     // standard deviations along the own axes
  vec4 rotation;  // quaternion x, y, z, w
};
// What is left of it on the screen. All in normalized device coordinates.
struct Splat {
  vec4 center;  // xy, depth, 1: visible
  vec4 axes;    // two standard deviations of the ellipse as vectors
  vec4 color;   // w: opacity
};
layout(set = 0, binding = 0) uniform Frame {
  mat4 view;
  mat4 projection;
  vec4 eye;
  vec4 size;      // pixels, 1 / pixels
  uint count;
  int degree;     // of the spherical harmonics
  float scale;    // of all Gaussians
  float blur;     // variance in pixels that is added
  int keepLight;  // the added blur does not make them brighter
  int points;     // all are small dots
  uint keyShift;  // depth with fewer bits
  uint seed;
} frame;

const uint CORNER_COUNT = 6u;
// As far as a Gaussian is drawn, in standard deviations: exp(-r^2 / 2) = 1/55
const float EXTENT = 2.83;
