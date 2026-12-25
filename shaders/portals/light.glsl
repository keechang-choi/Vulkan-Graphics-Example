// Light at a point. The pictures of both methods, rasterization and ray
// tracing, use this file. So what differs between them is only how they look
// through mirrors and portals.

#ifdef RAY_QUERY
layout(set = 0, binding = 9) uniform accelerationStructureEXT scene;

// Moves to the triangle that a ray query has found. Objects that are halfway
// through a portal are cut off at its plane.
void walk(rayQueryEXT query, vec3 o, vec3 d) {
  while (rayQueryProceedEXT(query)) {
    if (rayQueryGetIntersectionTypeEXT(query, false) !=
        gl_RayQueryCandidateIntersectionTriangleEXT) continue;
    vec3 p = o + d * rayQueryGetIntersectionTEXT(query, false);
    uint i = rayQueryGetIntersectionInstanceCustomIndexEXT(query, false);
    if (dot(objects[i].clip, vec4(p, 1.0)) >= 0.0) rayQueryConfirmIntersectionEXT(query);
  }
}

bool objectBetween(vec3 o, vec3 d, float distance) {
  rayQueryEXT query;
  rayQueryInitializeEXT(query, scene, gl_RayFlagsTerminateOnFirstHitEXT, 0xff, o, 0.0, d, distance);
  walk(query, o, d);
  return rayQueryGetIntersectionTypeEXT(query, true) != gl_RayQueryCommittedIntersectionNoneEXT;
}

// Distance to a surface along a ray, or -1. They are rectangles, so this needs
// no triangles.
float hitSurface(Surface s, vec3 o, vec3 d) {
  float facing = dot(d, s.normal.xyz);
  if (abs(facing) < 1e-6 || (s.color.w == 0.0 && facing > 0.0)) return -1.0;
  float t = dot(s.center.xyz - o, s.normal.xyz) / facing;
  if (t < 1e-3) return -1.0;  // it starts here
  vec3 p = o + d * t - s.center.xyz;
  bool inside = abs(dot(p, s.right.xyz)) < s.right.w && abs(dot(p, s.up.xyz)) < s.up.w;
  return inside ? t : -1.0;
}

// How much light gets from o to a place in this direction, 0 to 1
float clearWay(vec3 o, vec3 d, float distance) {
  if (objectBetween(o, d, distance)) return 0.0;
  float light = 1.0;
  for (uint i = 0; i < frame.counts.x; i++) {
    float t = hitSurface(frame.surfaces[i], o, d);
    if (t < 0.0 || t > distance) continue;
    uint kind = uint(frame.surfaces[i].center.w);
    // What comes out of a portal comes from another place.
    if (kind == kMirror || kind == kPortal) return 0.0;
    light *= kind == kWindow ? 1.0 - paneReflection(abs(dot(d, frame.surfaces[i].normal.xyz))) : 0.6;
  }
  return light;
}
#endif

vec3 sunLight(vec3 p, vec3 n) {
  int place = placeOf(p);
  vec3 L = sunDirection(place);
  float cosine = max(dot(n, L), 0.0);
#ifdef RAY_QUERY
  if (frame.flags.x == 0) return sunColor(place) * cosine;
  vec3 o = p + n * 3e-3;
  vec3 light = vec3(0.0);
  if (cosine > 0.0) light = sunColor(place) * cosine * clearWay(o, L, 1e3);
  if (frame.flags.y == 1) {
    // The sun in a mirror, or on the other side of a portal: turn its direction
    // back to this side, and look whether that ray meets the surface.
    for (uint i = 0; i < frame.counts.x; i++) {
      Surface s = frame.surfaces[i];
      uint kind = uint(s.center.w);
      if (kind != kMirror && kind != kPortal) continue;
      int other = placeOf(frame.surfaces[uint(s.normal.w)].center.xyz);
      vec3 far = sunDirection(other);
      vec3 near = mat3(s.inverseTransform) * far;
      float cosineNear = dot(n, near);
      if (cosineNear <= 0.0) continue;
      float t = hitSurface(s, o, near);
      if (t < 0.0 || clearWay(o, near, t - 1e-3) == 0.0) continue;
      vec3 q = (s.transform * vec4(o + near * t, 1.0)).xyz;
      light += sunColor(other) * cosineNear * clearWay(q, far, 1e3) *
               (kind == kMirror ? 0.92 : 1.0);
    }
  }
  return light;
#else
  return sunColor(place) * cosine;
#endif
}
