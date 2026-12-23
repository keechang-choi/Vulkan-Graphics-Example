// The steps of the cloth simulation, one compute pipeline for each COMPUTE_TYPE.
// Same as cloth.comp, but the atomic addition is in AtomicFloat.
#include "../common/vge.slang"

struct VertexIn {
  float4 pos;
  float4 normal;
  float4 color;
  float4 joints;
  float4 weights;
  float4 tangent;
  float2 uv;
};
struct VertexOut {
  float4 pos;
  float4 normal;
  float4 color;
  float4 tangent;
  float2 uv;
};

// As big as a float4
struct AtomicFloat3 {
  AtomicFloat values[4];

  [mutating] float4 load() {
    return float4(values[0].load(), values[1].load(), values[2].load(), 0.0);
  }
  [mutating] void clear() {
    for (int i = 0; i < 4; i++) values[i].store(0.0);
  }
  [mutating] void add(float3 v) {
    for (int i = 0; i < 3; i++) values[i].add(v[i]);
  }
};

struct ParticleCalculate {
  float4 prevPos;
  float4 pos;  // w: inverse mass
  float4 vel;
  AtomicFloat3 corr;
  AtomicFloat3 normal;
};
// The same layout, for read-only access
struct ParticleCalculatePrev {
  float4 prevPos;
  float4 pos;
  float4 vel;
  float4 corr;
  float4 normal;
};
struct ParticleRender {
  float4 pos;
  float4 normal;
  float2 uv;
};
struct DistConstraint {
  uint2 constIds;
  float restLength;
};

struct ComputeUbo {
  float4 clickData;
  float4 rayStart;
  float4 rayDir;
  float4 gravity;
  int2 dragParticleIdx;
  float dt;
  float stiffness;
  float alpha;
  float jacobiScale;
  float thickness;
  float radius;
  float friction;
  uint numSubsteps;
  uint atomicAdd;
  float dragDepth;
};
struct ModelUbo {
  float4x4 modelMatrix;
  float4 modelColor;
};
struct PushConstants {
  uint2 constraintInfo;
  int clothModelIdx;
  uint substep;
};

[[vk::constant_id(1)]] const int COMPUTE_TYPE = 0;
[[vk::constant_id(2)]] const int LOCAL_SIZE_X = 1;
[[vk::constant_id(3)]] const int LOCAL_SIZE_Y = 1;
[[vk::constant_id(4)]] const int LOCAL_SIZE_Z = 1;

PUSH_CONSTANT ConstantBuffer<PushConstants> pushConstants;
BIND(0, 0) ConstantBuffer<ComputeUbo> computeUbo;
BIND(0, 1) StructuredBuffer<VertexIn> verticesIn;
BIND(1, 1) StructuredBuffer<uint> indicesIn;
BIND(0, 2) ConstantBuffer<ModelUbo> modelUbo;
BIND(1, 3) StructuredBuffer<VertexOut> verticesOut;
BIND(0, 4) RWStructuredBuffer<ParticleCalculate> calculateParticles;
BIND(1, 4) RWStructuredBuffer<ParticleRender> renderParticles;
BIND(2, 4) StructuredBuffer<ParticleCalculatePrev> prevCalculateParticles;
BIND(0, 5) RWStructuredBuffer<DistConstraint> distConstraints;
BIND(0, 6) RWStructuredBuffer<float> raycastingTriangleDistances;

void initializeParticles(uint xIdx){
  if (xIdx >= countOf(indicesIn)) {
    return;
  }
  renderParticles[xIdx].uv = verticesIn[indicesIn[xIdx]].uv;
  if (xIdx >= countOf(calculateParticles)){
    return;
  }
  float4x4 initialTransform = modelUbo.modelMatrix;
  float invMass = calculateParticles[xIdx].pos.w;
  calculateParticles[xIdx].pos = mul(initialTransform, float4(verticesIn[xIdx].pos.xyz, 1.0));
  calculateParticles[xIdx].pos.w = invMass;
  calculateParticles[xIdx].vel = float4(0.0);
  calculateParticles[xIdx].normal.clear();
}

void initializeConstraints(uint xIdx){
  if (xIdx >= countOf(distConstraints)) {
    return;
  }
  uint id0 = distConstraints[xIdx].constIds.x;
  uint id1 = distConstraints[xIdx].constIds.y;
  distConstraints[xIdx].restLength = distance(
    calculateParticles[id0].pos.xyz,
    calculateParticles[id1].pos.xyz);
}

void integrate(uint xIdx){
  if (xIdx >= countOf(calculateParticles)) {
    return;
  }
  // hard-coded fixed point
  if (xIdx == 0 || xIdx == 150 * 99){
    return;
  }

  float sdt = computeUbo.dt / float(computeUbo.numSubsteps);
  // The first substep continues from the last frame, the others from the one before.
  float4 pos = calculateParticles[xIdx].pos;
  float4 vel = calculateParticles[xIdx].vel;
  if(pushConstants.substep == 0){
    pos = prevCalculateParticles[xIdx].pos;
    vel = prevCalculateParticles[xIdx].vel;
  }
  vel += computeUbo.gravity * sdt;
  calculateParticles[xIdx].prevPos = pos;
  calculateParticles[xIdx].vel = vel;
  calculateParticles[xIdx].pos = pos + vel * sdt;
  calculateParticles[xIdx].corr.clear();
  // zero normal before add
  calculateParticles[xIdx].normal.clear();

  if(computeUbo.clickData.w == 1.0){
    if(computeUbo.dragParticleIdx.x != -1){
      if(computeUbo.dragParticleIdx.x == pushConstants.clothModelIdx){
        if(xIdx == indicesIn[computeUbo.dragParticleIdx.y]){
          calculateParticles[xIdx].pos.xyz = computeUbo.rayStart.xyz +
            computeUbo.dragDepth * computeUbo.rayDir.xyz;
          calculateParticles[xIdx].pos.w = 0.0;
        }
      }
    }
  }else{
    // NOTE: 1.0 replaced to the original inv mass. but it needs additional buffer.
    if(computeUbo.dragParticleIdx.x == pushConstants.clothModelIdx){
      if(xIdx == indicesIn[computeUbo.dragParticleIdx.y]){
        calculateParticles[xIdx].pos.w = 1.0;
      }
    }
  }
}

float3 applyFriction(float3 pos, float3 prevPos){
  return lerp(pos, prevPos, computeUbo.friction);
}

// The point of the triangle that is closest to p. False if that is farther than
// maxDistance, which the distance to the plane mostly tells already.
bool closestPoint(float3 p, float3 a, float3 b, float3 c, float maxDistance, out float3 closest){
  closest = a;
  float3 ab = b - a;
  float3 ac = c - a;
  float3 ap = p - a;
  float3 n = cross(ab, ac);
  float area2 = dot(n, n);
  float height = dot(ap, n);
  if(height * height > maxDistance * maxDistance * area2){
    return false;
  }
  // barycentric coordinates of p in the plane, times area2
  float v = dot(cross(ap, ac), n);
  float w = dot(cross(ab, ap), n);
  if(area2 > 0.0 && v >= 0.0 && w >= 0.0 && v + w <= area2){
    closest = a + (ab * v + ac * w) / area2;
  }else{
    // beside the triangle, so it is on one of the edges
    float3 bc = c - b;
    float3 onAb = a + ab * clamp(dot(ap, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    float3 onAc = a + ac * clamp(dot(ap, ac) / max(dot(ac, ac), 1e-12), 0.0, 1.0);
    float3 onBc = b + bc * clamp(dot(p - b, bc) / max(dot(bc, bc), 1e-12), 0.0, 1.0);
    closest = onAb;
    if(distance(p, onAc) < distance(p, closest)) closest = onAc;
    if(distance(p, onBc) < distance(p, closest)) closest = onBc;
  }
  return distance(p, closest) < maxDistance;
}

// Runs after the distance constraints: what is solved last holds exactly, and
// cloth going through something is more visible than cloth that is a bit too long.
void solveCollision(uint xIdx){
  if (xIdx >= countOf(calculateParticles)) {
    return;
  }
  float3 pos = calculateParticles[xIdx].pos.xyz;
  const float3 prevPos = calculateParticles[xIdx].prevPos.xyz;

  // Stay this far from every triangle of the model. Spheres at its vertices left
  // gaps in the long triangles, the ears came through. The distance should be
  // about twice the spacing of the cloth, or something pointed fits in between.
  const float minDistance = computeUbo.radius + computeUbo.thickness;
  // Asking for the length in each iteration takes twice as long.
  const uint numVertices = countOf(verticesOut);
  // the model has no shared vertices, three in a row are a triangle
  for(uint i=0;i+2<numVertices;i+=3){
    float3 closest;
    if(closestPoint(pos, verticesOut[i].pos.xyz, verticesOut[i+1].pos.xyz, verticesOut[i+2].pos.xyz, minDistance, closest)){
      pos = closest + normalize(applyFriction(pos, prevPos) - closest) * minDistance;
    }
  }

  // floor
  if(pos.y > -computeUbo.thickness){
    pos = applyFriction(pos, prevPos);
    pos.y = -computeUbo.thickness;
  }
  calculateParticles[xIdx].pos.xyz = pos;
}

void calculateDistanceCorrection(float4 pos0, float4 pos1, float l0, out float3 corr0, out float3 corr1){
  // w as invMass
  corr0 = float3(0.0);
  corr1 = float3(0.0);
  float w0 = pos0.w;
  float w1 = pos1.w;
  float w = w0 + w1;
  if(w == 0.0){
    return;
  }
  float3 p0 = pos0.xyz;
  float3 p1 = pos1.xyz;
  float3 d = p1 - p0;
  float l = length(d);
  if(l == 0.0){
    return;
  }
  float3 n = normalize(d);
  float3 dP = n * (l - l0) / w;
  corr0 = computeUbo.stiffness * w0 * dP;
  corr1 = computeUbo.stiffness * -w1 * dP;
}

void solveDistanceConstraintsGauss(uint xIdx){
  uint firstConstraintIdx = pushConstants.constraintInfo.x;
  uint constraintSize = pushConstants.constraintInfo.y;
  if(xIdx >= constraintSize){
    return;
  }
  uint constraintIdx = firstConstraintIdx + xIdx;

  uint id0 = distConstraints[constraintIdx].constIds.x;
  uint id1 = distConstraints[constraintIdx].constIds.y;
  float l0 = distConstraints[constraintIdx].restLength;
  // TODO: implement different cloth constraints
  float3 corr0;
  float3 corr1;
  calculateDistanceCorrection(
    calculateParticles[id0].pos,
    calculateParticles[id1].pos,
    l0,
    corr0,
    corr1);
  // NOTE: do not need to be atomic
  calculateParticles[id0].pos += float4(corr0, 0.0);
  calculateParticles[id1].pos += float4(corr1, 0.0);
}

void solveDistanceConstraintsJacobi(uint xIdx){

  uint firstConstraintIdx = pushConstants.constraintInfo.x;
  uint constraintSize = pushConstants.constraintInfo.y;
  if(xIdx >= constraintSize){
    return;
  }
  uint constraintIdx = firstConstraintIdx + xIdx;

  uint id0 = distConstraints[constraintIdx].constIds.x;
  uint id1 = distConstraints[constraintIdx].constIds.y;
  float l0 = distConstraints[constraintIdx].restLength;
  // TODO: implement different cloth constraints
  float3 corr0;
  float3 corr1;
  calculateDistanceCorrection(
    calculateParticles[id0].pos,
    calculateParticles[id1].pos,
    l0,
    corr0,
    corr1);
  calculateParticles[id0].corr.add(corr0);
  calculateParticles[id1].corr.add(corr1);
}

void addCorrections(uint xIdx){
  if(xIdx >= countOf(calculateParticles)){
    return;
  }
  calculateParticles[xIdx].pos += calculateParticles[xIdx].corr.load() * computeUbo.jacobiScale;
}

void updateVel(uint xIdx){
  if(xIdx >= countOf(calculateParticles)){
    return;
  }
  float sdt = computeUbo.dt / float(computeUbo.numSubsteps);
  if(sdt == 0.0){
    // first compute
    calculateParticles[xIdx].vel = float4(0.0);
    return;
  }
  calculateParticles[xIdx].vel = (calculateParticles[xIdx].pos - calculateParticles[xIdx].prevPos) / sdt;
}

void updateMesh(uint xIdx){

  if (xIdx >= countOf(indicesIn)) {
    return;
  }
  renderParticles[xIdx].pos = calculateParticles[indicesIn[xIdx]].pos;

  if (xIdx >= countOf(indicesIn)/3) {
    return;
  }

  float3 p0 = calculateParticles[indicesIn[3*xIdx+0]].pos.xyz;
  float3 p1 = calculateParticles[indicesIn[3*xIdx+1]].pos.xyz;
  float3 p2 = calculateParticles[indicesIn[3*xIdx+2]].pos.xyz;
  float4 normal = normalize(float4(cross(p1-p0, p2-p0), 0.0));
  // separate normal for same pos in case of atomic 0
  // NOTE: will be normalized in vertex shader
   if(computeUbo.atomicAdd == 0){
    renderParticles[3*xIdx+0].normal = normal;
    renderParticles[3*xIdx+1].normal = normal;
    renderParticles[3*xIdx+2].normal = normal;
  } else{
    for(uint i=0;i<3;i++){
      calculateParticles[indicesIn[3*xIdx+i]].normal.add(normal.xyz);
    }
  }
}

void updateNormals(uint xIdx){
  if (xIdx >= countOf(indicesIn)/3) {
    return;
  }
  // NOTE: will be normalized in vertex shader
  if(computeUbo.atomicAdd != 0){
    for(uint i=0;i<3;i++){
      renderParticles[3*xIdx+i].normal = normalize(calculateParticles[indicesIn[3*xIdx+i]].normal.load());
    }
  }
}

void raycastingTriangleDistance(uint xIdx){
  if (xIdx >= countOf(indicesIn)/3) {
    return;
  }
  float noHit = -1.0;
  raycastingTriangleDistances[xIdx] = noHit;

  float3 p = computeUbo.rayStart.xyz;
  float3 p0 = renderParticles[3*xIdx+0].pos.xyz;
  float3 p1 = renderParticles[3*xIdx+1].pos.xyz;
  float3 p2 = renderParticles[3*xIdx+2].pos.xyz;
  float3 lambda = float3(1.0/3.0);
  float3 v0 = (p1 - p0);
  float3 v1 = (p2 - p0);
  // NOTE: pp0 dot v0 equals (p'-p0) dot v0
  float3 pp0 = (p - p0);
  float3 dir = computeUbo.rayDir.xyz;
  float3 pvec = cross(dir,v1);
  // det(mat3(v0, dir, v1))
  float sqrtDet = dot(v0, pvec);
  // collapsed triangle, use uniform weight
  if(sqrtDet == 0.0){
    return;
  }

  float invSqrtDet = 1.0 / sqrtDet;
  float2 lambda12 = invSqrtDet * float2(dot(pvec, pp0), dot(cross(v0, dir), pp0));
  lambda.yz = lambda12;
  lambda.x = 1.0 - lambda.y - lambda.z;

  if(lambda.x < 0.0 ||
    lambda.y < 0.0 ||
    lambda.z < 0.0
  ){
    return;
  }

  float3 pProj = p0 * lambda.x + p1 * lambda.y + p2 * lambda.z;
  raycastingTriangleDistances[xIdx] = dot(dir, pProj - p);
}

void step(uint3 id) {
  switch (COMPUTE_TYPE) {
    case 0: initializeParticles(id.x); break;
    case 1: initializeConstraints(id.x); break;
    case 2: integrate(id.x); break;
    case 3: solveCollision(id.x); break;
    case 4: solveDistanceConstraintsGauss(id.x); break;
    case 5: solveDistanceConstraintsJacobi(id.x); break;
    case 6: addCorrections(id.x); break;
    case 7: updateVel(id.x); break;
    case 8: updateMesh(id.x); break;
    case 9: updateNormals(id.x); break;
    case 10: raycastingTriangleDistance(id.x); break;
  }
}

[shader("compute")]
GROUP_SIZE(LOCAL_SIZE_X, LOCAL_SIZE_Y, LOCAL_SIZE_Z)
void cloth_comp(uint3 id : SV_DispatchThreadID) { step(id); }

// For GPUs without atomic addition of floats, built with NO_FLOAT_ATOMICS.
[shader("compute")]
GROUP_SIZE(LOCAL_SIZE_X, LOCAL_SIZE_Y, LOCAL_SIZE_Z)
void cloth_no_atomic_add_comp(uint3 id : SV_DispatchThreadID) { step(id); }
