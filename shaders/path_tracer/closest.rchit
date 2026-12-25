#version 460
#extension GL_EXT_ray_tracing : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_GOOGLE_include_directive : require
#include "scene.glsl"

// Runs once per ray, at the nearest triangle. It only describes the surface.
// What to do with it is up to the ray generation shader.

layout(set = 0, binding = 3) uniform sampler2D textures[16];
layout(std430, set = 0, binding = 4) readonly buffer Vertices { Vertex vertices[]; };
layout(std430, set = 0, binding = 5) readonly buffer Indices { uint indices[]; };
layout(std430, set = 0, binding = 6) readonly buffer Objects { Object objects[]; };
layout(std430, set = 0, binding = 7) readonly buffer Materials { Material materials[]; };

layout(location = 0) rayPayloadInEXT Hit hit;
hitAttributeEXT vec2 attribs;

vec3 fromSrgb(vec3 c) { return pow(c, vec3(2.2)); }

void main() {
  // The hardware only knows which triangle of which object was hit and where
  // on it. Everything else has to be looked up.
  Object object = objects[gl_InstanceCustomIndexEXT];
  uint first = object.firstIndex + 3 * gl_PrimitiveID;
  Vertex a = vertices[object.firstVertex + indices[first]];
  Vertex b = vertices[object.firstVertex + indices[first + 1]];
  Vertex c = vertices[object.firstVertex + indices[first + 2]];
  vec3 weights = vec3(1.0 - attribs.x - attribs.y, attribs);

  vec3 p = weights.x * a.positionU.xyz + weights.y * b.positionU.xyz + weights.z * c.positionU.xyz;
  vec3 n = weights.x * a.normalV.xyz + weights.y * b.normalV.xyz + weights.z * c.normalV.xyz;
  vec2 uvA = vec2(a.positionU.w, a.normalV.w);
  vec2 uvB = vec2(b.positionU.w, b.normalV.w);
  vec2 uvC = vec2(c.positionU.w, c.normalV.w);
  vec2 uv = weights.x * uvA + weights.y * uvB + weights.z * uvC;

  // From the space of the model to the world. Normals need the transposed
  // inverse, this is what the multiplication from the other side does.
  vec3 edge1 = gl_ObjectToWorldEXT * vec4(b.positionU.xyz - a.positionU.xyz, 0.0);
  vec3 edge2 = gl_ObjectToWorldEXT * vec4(c.positionU.xyz - a.positionU.xyz, 0.0);
  vec3 geometric = normalize(cross(edge1, edge2));
  vec3 normal = normalize((n * gl_WorldToObjectEXT).xyz);
  // The winding is not reliable after mirroring, the vertex normals are.
  if (dot(geometric, normal) < 0.0) geometric = -geometric;

  Material material = materials[object.material];
  hit.baseColor = material.baseColor.rgb;
  hit.metallic = material.metallic;
  hit.roughness = material.roughness;
  hit.emission = material.emission.rgb;
  hit.refraction = material.baseColor.w > 0.5 ? material.emission.w : 0.0;

  // NOTE: textureLod, because there are no neighboring pixels to choose a mip
  // level from.
  ivec4 t = material.textures;
  if (t.x >= 0) hit.baseColor *= fromSrgb(textureLod(textures[nonuniformEXT(t.x)], uv, 0.0).rgb);
  if (t.y >= 0) {
    vec4 mr = textureLod(textures[nonuniformEXT(t.y)], uv, 0.0);
    hit.metallic *= mr.b;
    hit.roughness *= mr.g;
  }
  if (t.w >= 0) hit.emission *= fromSrgb(textureLod(textures[nonuniformEXT(t.w)], uv, 0.0).rgb);
  if (t.z >= 0) {
    // Directions in which u and v grow, from the edges of the triangle
    vec2 d1 = uvB - uvA, d2 = uvC - uvA;
    float determinant = d1.x * d2.y - d2.x * d1.y;
    if (abs(determinant) > 1e-12) {
      vec3 tangent = (edge1 * d2.y - edge2 * d1.y) / determinant;
      vec3 bitangent = (edge2 * d1.x - edge1 * d2.x) / determinant;
      tangent = normalize(tangent - normal * dot(tangent, normal));
      bitangent = normalize(bitangent - normal * dot(bitangent, normal));
      vec3 m = textureLod(textures[nonuniformEXT(t.z)], uv, 0.0).xyz * 2.0 - 1.0;
      // glTF: green points up in the picture, v points down.
      normal = normalize(tangent * m.x - bitangent * m.y + normal * m.z);
    }
  }

  hit.t = gl_HitTEXT;
  hit.position = gl_ObjectToWorldEXT * vec4(p, 1.0);
  hit.frontFace = dot(geometric, gl_WorldRayDirectionEXT) < 0.0;
  hit.geometricNormal = hit.frontFace ? geometric : -geometric;
  hit.normal = hit.frontFace ? normal : -normal;
  hit.object = gl_InstanceCustomIndexEXT;
  hit.light = hit.frontFace ? object.light : -1;
  if (object.light >= 0 && !hit.frontFace) hit.emission = vec3(0.0);
  hit.barycentrics = weights;
}
