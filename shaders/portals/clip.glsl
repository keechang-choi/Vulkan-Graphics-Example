// Cuts triangles where one of two distances gets negative. The GPU does this
// with gl_ClipDistance. Browsers need not have it, so there the fragment shader
// throws the pixels away.
#ifdef VERTEX
#ifdef VGE_WEB
layout(location = 4) out vec2 outClip;
void clipAt(float a, float b) { outClip = vec2(a, b); }
#else
out gl_PerVertex {
  vec4 gl_Position;
  float gl_ClipDistance[2];
};
void clipAt(float a, float b) {
  gl_ClipDistance[0] = a;
  gl_ClipDistance[1] = b;
}
#endif
#else
#ifdef VGE_WEB
layout(location = 4) in vec2 inClip;
void clip() { if (min(inClip.x, inClip.y) < 0.0) discard; }
#else
void clip() {}
#endif
#endif
