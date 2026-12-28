#pragma once

#include "vge_base.hpp"

// libs
#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

// std
#include <algorithm>
#include <memory>
#include <vector>

namespace vge {

struct CanvasVertex {
  float position[3];
  float uv[2];
};

// GlobalUbo: camera matrices + canvas info
// Layout (std140-compatible):
//   projection  mat4  -- 0
//   view        mat4  -- 64
//   inverseView mat4  -- 128
//   canvasInfo  vec4  -- 192
//                        208 total
struct GlobalUbo {
  glm::mat4 projection{1.f};   // -- 0 --
  glm::mat4 view{1.f};         // -- 64 --
  glm::mat4 inverseView{1.f};  // -- 128 --
  glm::vec4 canvasInfo{
      0.f};  // -- 192 -- xy=half-extent, z=world size, w=density-debug flag
  glm::vec4 renderParams{1.f, 0.f, 0.f,
                         0.f};  // -- 208 -- x=particle size scale, y=target
                                // height (px), z=max point size (px)
  glm::vec4 mixParams{2.f, 0.f, 0.f,
                      0.f};  // -- 224 -- x=mix mode, y=K/S floor,
                             // z=hiding power (1/world unit), w=mix strength
  // -- 240 --
};
static_assert(sizeof(GlobalUbo) == 240, "GlobalUbo std140 size");

// SsfUbo: std140, screen-space-fluid composite parameters.
//   invProjection mat4 -- 0
//   lightDir      vec4 -- 64  -- xyz view-space light dir, w=diffuse wrap
//   (p.37) params0       vec4 -- 80  -- x=specPower y=specStrength
//   z=thicknessScale
//                                w=mode (0=paint,1=water; slice 4)
//   params1       vec4 -- 96  -- x=ambient y=thicknessBlur(world)
//   texel         vec4 -- 112 -- xy = 1/width,1/height of the fluid targets
//   params2       vec4 -- 128 -- opacity per world unit of thickness of
//                                x=opaque, y=transparent paint, z=opaqueness,
//                                w=gloss of the wet paint
//                                128+16 = 144
struct SsfUbo {
  glm::mat4 invProjection{1.f};
  glm::vec4 lightDir{0.f, -1.f, -0.3f, 0.f};
  glm::vec4 params0{32.f, 0.6f, 4.f, 0.f};
  glm::vec4 params1{0.25f, 0.1f, 0.f, 0.f};
  glm::vec4 texel{0.f};
  glm::vec4 params2{0.f};
};
static_assert(sizeof(SsfUbo) == 144, "SsfUbo std140 size");

// Particle: std430, 96 bytes (mirrored in
// shaders/paint_splatter/pbf_common.glsl)
//   pos      vec4  -- 0  -- xyz position, w=1
//   vel      vec4  -- 16 -- xyz velocity, w=wetness/alpha
//   predict  vec4  -- 32 -- xyz predicted x*, w=lambda
//   color    vec4  -- 48 -- rgba paint color (a=concentration)
//                     64
struct Particle {
  glm::vec4 pos;      // -- 0 --
  glm::vec4 vel;      // -- 16 --
  glm::vec4 predict;  // -- 32 --
  glm::vec4 color;    // -- 48 --
  // Render ellipsoid (surface.comp): symmetric matrix xx,xy,xz,yy | yz,zz
  glm::vec4 shapeA;  // -- 64 --
  glm::vec2 shapeB;  // -- 80 --
  float spent;       // -- 88 -- wetness lost this frame
  uint32_t id;       // -- 92 -- unique, in emission order
  // -- 96 --
};
static_assert(sizeof(Particle) == 96, "Particle std430 size");

// ComputeUbo: std140, 208 bytes. Shared by every PBF compute pass (mirrored in
// shaders/paint_splatter/pbf_common.glsl).
struct ComputeUbo {
  float dt;                // -- 0  -- substep dt
  uint32_t particleCount;  // -- 4  --
  float gravity;           // -- 8  -- +Y (down on screen)
  float h;                 // -- 12 -- smoothing radius == grid cell size
  glm::vec4 canvasMin;     // -- 16 -- xyz domain min, w unused
  glm::vec4 canvasMax;     // -- 32 -- xyz domain max (floor at y=cmax.y=0)
  glm::ivec4 gridDim;      // -- 48 -- xyz grid dims, w = numCells
  float rho0;              // -- 64 -- rest density
  float epsCFM;            // -- 68 -- constraint relaxation (Eq. 11)
  float scorrK;            // -- 72 -- artificial pressure strength (Eq. 13)
  float scorrDq;           // -- 76 -- scorr reference distance (= ratio*h)
  float scorrN;            // -- 80 -- scorr exponent
  float xsphC;             // -- 84 -- XSPH viscosity coefficient (Eq. 17)
  float kPoly6;            // -- 88 -- 315/(64 pi h^9)
  float kSpiky;            // -- 92 -- 45/(pi h^6) (gradient magnitude)
  float scorrDenom;        // -- 96 -- 1/W_poly6(scorrDq) precomputed
  float velDamp;           // -- 100 -- global velocity drag rate (per second)
  float velClampFactor;    // -- 104 -- CFL cap: maxSpeed = factor * h / dt
  float solverRelax;       // -- 108 -- Jacobi under-relaxation factor (0..1)
  uint32_t frame;          // -- 116 -- simulated frames since restart
  float dryRate;           // -- 116 -- wetness lost/sec while depositing (M6)
  float depositStrength;   // -- 120 -- stamp alpha = concentration*this (M6)
  float depositHeight;     // -- 124 -- deposit when pos.y >= -this (near floor)
  float depositRadius;     // -- 128 -- canvas stamp radius in WORLD units (M6)
  float drySettle;      // -- 132 -- 0..1: how much drying freezes motion (M6)
  float cohesionFloor;  // -- 136 -- bounded signed constraint: C = max(rho/rho0
                        // -1, -cohesionFloor). 0 = compression-only (no
                        // cohesion); ~0.3-0.5 = cohesive droplet (M8)
  float dpClampFactor;  // -- 140 -- per-iteration |dp| cap = factor*h; <=0
                        // disables. Low/off lets the incompressible rebound
                        // (crown) grow; default 0.2 = old behavior (M8)
  float densityScale;   // -- 144 -- fixed-point scale for atomic accumulators
  float coverageK;      // -- 148 -- KM opacity buildup: coverage=1-exp(-k*wSum)
  int mixMode;       // -- 152 -- 0=additive(RGB avg), 1=subtractive(density),
                     //           2=Kubelka-Munk (pigment)
  float maxDensity;  // -- 156 -- subtractive-mode resolve clamp on density
  float ksFloor;     // -- 160 -- KM: per-channel reflectance floor (pigment
                     // imperfection). Higher = pigments absorb less fully, so
                     // pure complementary mixes stay coloured instead of black.
  float paintSetRate;  // -- 164 -- wet->dry settle rate (per second). 0 = paint
                       // never dries (everything keeps mixing = legacy). >0 =
                       // wet paint settles onto a dry layer that new strokes
                       // COVER (coverage-proportional) instead of mixing.
  float confineToCanvas;    // -- 168 -- 0/1: clamp x/z inside the canvas walls
  float confineWallHeight;  // -- 172 -- tub wall height above the floor (world
                            // units); particles piling above the rim spill over
  float surfaceTension;     // -- 176 -- Akinci cohesion strength (finalize)
  float floorFriction;      // -- 180 -- tangential drag near the floor (/s)
  float colorDiffusion;     // -- 184 -- pigment mixing rate in the liquid (/s)
  float frameDt;            // -- 188 -- simulated time of the whole frame
  float mixStrength;        // -- 192 -- see mixing.glsl
  int accScale;             // -- 196 -- canvas texels per accumulator texel
  float outlineAt;  // -- 200 -- concentration the dry outline is made for
  float relief;     // -- 204 -- height of dry paint per unit of pigment
  float rim;        // -- 208 -- extra pigment at the edge of dry paint
  float pad[3];
  // -- 224 --
};
static_assert(sizeof(ComputeUbo) == 224, "ComputeUbo std140 size");

// EmitPush: push constant for the emit pass (M5). One dispatch per droplet
// burst; the host computes baseIndex (append-only live count) so no GPU atomic
// counter is needed until compaction lands in M6.
struct EmitPush {
  glm::vec4 originRadius;  // -- 0  -- xyz spoid origin (y<0); w = ball radius
                           // (mode 0) or ball radius=holeRadius (mode 1)
  glm::vec4 velConc;  // -- 16 -- xyz initial velocity (+Y), w concentration
  glm::vec4 color;    // -- 32 -- rgb paint color, a unused
  uint32_t mode;      // -- 48 -- 1 = ball or stream, 2 = wet film
  uint32_t count;     // -- 52 -- particles in this burst
  uint32_t seed;      // -- 56 -- rng seed (varies per burst)
  uint32_t stream;    // -- 60 -- 1 = emitted over one substep, 0 = burst
  glm::vec3 segPrev;  // -- 64 -- ball sweep START (xyz); == origin for a static
                      // burst, = previous hole pos for a moving stream (M8)
  uint32_t firstId;   // -- 76 -- id of particle 0 of this burst
  // -- 80 --
};
static_assert(sizeof(EmitPush) == 80, "EmitPush push-constant size");

// BlurPush: push constant for the screen-space-fluid bilateral blur passes
// (slice 2, Task 2.3). One dispatch per direction (X then Y); dir selects the
// 1D sample axis, depthSigma tunes the bilateral range falloff. The blur is
// WORLD-SPACE CONSTANT (Green GDC2010 p.20): the per-pixel screen radius is
// worldBlurScale / |eyeZ| (clamped to maxRadius), so the surface smooths by the
// same world amount regardless of distance instead of a fixed pixel radius.
struct BlurPush {
  glm::ivec2 dir;        // (1,0) = horizontal pass, (0,1) = vertical pass
  int maxRadius;         // screen-space clamp on taps each side
  float depthSigma;      // bilateral range falloff
  float worldBlurScale;  // = worldRadius * focalPx; radius_px = scale / |eyeZ|
};

// Spoid (M5): host-side eyedropper POD. Selected via ImGui, moved via keyboard;
// Space releases one droplet burst of `amount` particles from each selected
// spoid. World convention: spoids live above the floor at y<0.
struct Spoid {
  glm::vec3 pos{0.f, -1.25f, 0.f};  // M8: start height halved (was -2.5)
  float holeRadius = 0.06f;
  glm::vec3 color{0.2f, 0.4f, 0.9f};
  float emissionVelocity = 3.f;  // initial downward (+Y) speed
  int amount = 300;              // particles per drop (burst mode)
  float concentration = 1.f;     // -> stamp alpha (M6) + opacity
  bool selected = true;
  // Stream-mode runtime state (M8, not UI params): prevPos = this hole's
  // position last frame (the sweep start for a continuous stream); emitAccum =
  // fractional particle carry so a non-integer per-frame rate still emits
  // evenly.
  glm::vec3 prevPos{0.f, -1.25f, 0.f};
  float emitAccum = 0.f;
  // --- Phase 2: pendulum attachment (used only by PendulumSpoidController) ---
  int nodeIndex = -1;    // attach node in the chain; -1 = tip (last node)
  float offsetR = 0.1f;  // offset distance in the plane perpendicular to the
                         // link direction at the attach node (0 = on node)
  float offsetAngle0 = 0.f;  // start angle in that perpendicular plane (rad);
                             // set per-spoid by arrangeSpoidsCircle so multiple
                             // spoids sit evenly around the ring
  float offsetOmega = 4.f;   // constant spin rate of the offset (rad/s)
  float offsetPhase = 0.f;   // runtime: angle0 + omega*t, carried across frames
  // runtime: a unit vector in the plane perpendicular to the string, parallel-
  // transported across frames so the rotary-offset basis stays CONTINUOUS as
  // the string swings (a per-frame world-axis pick stutters during a conical
  // swing).
  glm::vec3 offsetAxis{1.f, 0.f, 0.f};
  float paintMass = 1.f;  // paint reservoir; decreases on emit, 0 => stop
};

// Per-frame keyboard intent, already mapped to world axes (GLFW reading lives
// in the example so the controller stays input-source agnostic).
struct InputState {
  glm::vec3 move{0.f};  // world-space move direction (x,y,z), unnormalized
  bool emit = false;  // edge-triggered: true only on the frame Space goes down
};

// SpoidController abstraction (design §4): Phase 1 = keyboard, Phase 2 will add
// a pendulum-driven controller without touching the solver/emitter.
struct SpoidController {
  virtual ~SpoidController() = default;
  // Move the selected spoids and append emit triggers (spoid indices) for this
  // frame.
  virtual void update(float dt, std::vector<Spoid>& spoids,
                      const InputState& in, std::vector<int>& emitDrops) = 0;
};

// KeyboardSpoidController: moves every selected spoid together; Space releases
// one droplet burst from each selected spoid.
class KeyboardSpoidController : public SpoidController {
public:
  float moveSpeed = 1.5f;  // world units / second
  void update(float dt, std::vector<Spoid>& spoids, const InputState& in,
              std::vector<int>& emitDrops) override {
    for (auto& s : spoids) {
      if (s.selected) s.pos += in.move * (moveSpeed * dt);
    }
    if (in.emit) {
      for (int i = 0; i < static_cast<int>(spoids.size()); i++) {
        if (spoids[i].selected) emitDrops.push_back(i);
      }
    }
  }
};

// --- Phase 2: PBD pendulum -------------------------------------------------
// One point mass in a pendulum chain. node[0] is the fixed pivot (invMass 0).
struct PendulumNode {
  glm::vec3 pos{0.f};
  glm::vec3 prevPos{0.f};  // PBD: position at the start of the substep
  glm::vec3 vel{0.f};
  float invMass = 1.f;  // 1/m; pivot = 0 (immovable)
};

// One suspended pendulum assembly (n-link chain). The example owns a vector of
// these; v1 uses a single chain. CONVENTION: bobMass[i] <= 0 => infinite mass
// => invMass 0 => node i+1 is PINNED (immovable).
struct PendulumChain {
  glm::vec3 pivot{0.f, -2.8f, 0.f};  // fixed suspension point (near ceiling)
  std::vector<PendulumNode> nodes;   // [0]=pivot, [1..numLinks]=bobs
  std::vector<float> linkLength;  // rest |node_i - node_{i-1}|, i=1..numLinks
  // config (UI-editable):
  int numLinks = 1;            // n: 1 = simple (default), 2 = double pendulum
  float totalLength = 2.0f;    // sum of links (split uniformly into n)
  std::vector<float> bobMass;  // per bob; built on reset, default uniform 1.0
  float airDamping = 0.f;      // global velocity damping /s (air resistance)
  float jointDamping = 0.f;    // damping of along-link relative velocity
  int substeps = 8;            // XPBD small-steps
  int iters = 4;               // distance-constraint Gauss-Seidel iters/substep
  // initial state (chain starts as a straight line displaced from +Y vertical):
  float initTheta = 1.3f;  // rad from the +Y (down) axis
  float initPhi = 0.5f;    // rad azimuth in X-Z
  // initial tip velocity, split into the two tangent directions of the bob's
  // sphere at the start pose (both perpendicular to the string, world u/s):
  //  - radial  = meridional e_theta (swings in the vertical plane,
  //  toward/through
  //              the bottom centre) -> a normal back-and-forth swing.
  //  - tangential = azimuthal e_phi (circles around the +Y axis) -> a conical /
  //                 precessing swing that pairs with the rotary offset.
  float initSpeedRadial = 0.f;
  float initSpeedTangential = 2.0f;

  // --- Blackburn (Lissajous) pendulum ---------------------------------------
  // Two fixed anchors A,B + a triangulated junction J (node[1]) + a single bob
  // (node[2]). The junction is rigidly triangulated in the A-B plane (so the
  // bob swings about J with the SHORT length lowerLen there) but free to swing
  // about the A-B line perpendicular to it (LONG length vDepth+lowerLen) -> two
  // different frequencies in perpendicular axes => Lissajous. Pure PBD: the two
  // upper distance constraints (A->J, B->J) produce the anisotropy. Frequency
  // ratio ~ sqrt((vDepth+lowerLen)/lowerLen).
  bool blackburn = false;
  float anchorSep = 1.0f;  // 2s: horizontal gap between anchors A,B (along X)
  float vDepth = 0.5f;     // h: junction depth below the anchor line
  float lowerLen = 1.5f;   // L: junction -> bob
  glm::vec3 pivotB{0.f};   // anchor B (computed on reset; A = `pivot`-derived)
  float upperLenB = 0.f;   // rest |J - B| (computed on reset)
};

// Drives spoids along an n-link PBD pendulum. The example owns the chains and a
// gravity value; this controller holds references to them. update() steps the
// PBD chains, advances each spoid's offset phase, and writes spoid.pos = the
// emission point (attach node + rotating perpendicular offset).
class PendulumSpoidController : public SpoidController {
public:
  PendulumSpoidController(std::vector<PendulumChain>& chains,
                          const float& gravity, const float& ceilingHeight)
      : chains(chains), gravity(gravity), ceilingHeight(ceilingHeight) {}
  std::vector<PendulumChain>& chains;
  const float& gravity;
  // = the example's kDomainHeight (scaled). Lower bound for the bob y-clamp so
  // the safety clamp tracks the world scale instead of a hard-coded floor.
  const float& ceilingHeight;
  void update(float dt, std::vector<Spoid>& spoids, const InputState& in,
              std::vector<int>& emitDrops) override;

private:
  void stepChain(PendulumChain& c, float dt);  // PBD (filled in a later task)
  // non-const Spoid&: parallel-transports s.offsetAxis to keep the basis
  // smooth.
  glm::vec3 emissionPoint(const PendulumChain& c, Spoid& s) const;
};

// Intentionally empty for M1; simulation/spoid knobs are added in later
// milestones.
struct Options {};

class VgeExample : public VgeBase {
public:
  VgeExample();
  ~VgeExample();

  void initVulkan() override;
  void getEnabledFeatures() override;
  void prepare() override;
  void render() override;
  void viewChanged() override;
  void windowResized() override;
  void setupCommandLineParser(CLI::App& app) override;
  void onUpdateUIOverlay() override;
  void buildCommandBuffers() override;

  void setOptions(const std::optional<Options>& o) {
    if (o) opts = *o;
  }

  Options opts{};

private:
  void createVertexBuffer();
  void createIndexBuffer();
  void createUniformBuffers();
  void createDescriptorSetLayout();
  void createDescriptorPool();
  void createDescriptorSets();
  void createPipelines();
  void updateGlobalUbo();
  void draw();

  // ---- particle SSBO helpers ----
  void createParticleBuffers();

  // Ready-made scenes: pendulum + nozzle + drying settings that belong
  // together.
  enum class Preset : int {
    Default = 0,
    Ribbon,
    Rosette,
    Lissajous,
    FilledBox,
    Overflow,
    Crown
  };
  static constexpr const char* kPresetNames[] = {
      "default",    "ribbon",   "rosette", "lissajous",
      "filled-box", "overflow", "crown"};
  void applyPreset(Preset preset);
  // What the paint is made of, on top of any scene. Values are starting points,
  // found by eye.
  struct PaintKind {
    const char* name;
    float transparency;
    float concentration;
    float viscosity;  // < 0: as the scene has it
    float drying;     // times the speed of the scene
    float gloss;      // while wet
    // Part of the poured thickness that is left when it is dry. Water and
    // thinner evaporate; the oil itself hardens and keeps its volume.
    float relief;
    float rim;  // darker edge of the dry paint
  };
  static constexpr PaintKind kPaintKinds[] = {
      {"plain", 0.f, 1.f, -1.f, 1.f, 1.f, 0.f, 0.f},
      {"watercolor", 0.35f, 0.35f, 0.03f, 1.5f, 1.f, 0.f, 1.f},
      {"gouache", 0.f, 1.f, 0.2f, 1.5f, 0.35f, 0.f, 0.f},
      {"acrylic", 0.15f, 1.f, 0.25f, 1.5f, 0.8f, 0.3f, 0.f},
      {"oil", 0.05f, 1.f, 0.5f, 0.15f, 1.1f, 0.5f, 0.f},
      {"ink", 0.25f, 1.f, 0.01f, 2.f, 0.8f, 0.f, 0.3f},
  };
  void applyPaintKind();
  int paintKind = 0;
  float sceneViscosity = 0.05f, sceneDryRate = 0.7f;  // before the kind
  int presetUi = 0;
  // Applied at the start of the next frame. Also at startup without --preset:
  // applyPreset is where the values of the command line take effect.
  int pendingPreset = 0;
  void restartSimulation();  // waitIdle + reseed + reset sync bootstrap
  void createParticlePipeline();
  void createFluidDepthPipeline();

  // ---- screen-space fluid composite (Task 1.6) ----
  // Builds the composite descriptor set layout (fluidLinearDepth,
  // fluidColor, SsfUbo), the nearest-filter sampler, per-frame SsfUbo
  // buffers + descriptor sets, and the fullscreen composite pipeline
  // (drawn into the MAIN render pass; recorded starting Task 1.7).
  void createFluidComposite();
  void updateSsfUbo();

  // ---- screen-space fluid bilateral blur (Task 2.1: layout + sets only;
  // the pipeline + dispatch land in Task 2.3) ----
  // Builds fluidBlurSetLayout (2 storage-image bindings + BlurPush range) and
  // allocates/writes the per-frame X (linearDepth->tmp) and Y (tmp->smooth)
  // descriptor sets from the existing pool. Requires fluidFB.linearDepth and
  // fluidDepthSmooth/Tmp (prepareFluidFramebuffer) to already exist.
  void createFluidBlur();
  // (Re)write every descriptor that references a swapchain-sized fluid target.
  // Called once after the sets are allocated and again after a window resize.
  void writeFluidDescriptors();
  // Records a GENERAL->GENERAL image barrier for a storage image just written
  // by a compute shader, making it visible to subsequent compute (and, for
  // the final blur output, fragment) shader reads. Used between the
  // separable blur's X/Y dispatches and after Y (slice 2, Task 2.3).
  void imageBarrierGeneral(vk::raii::CommandBuffer& cb, vk::Image img);

  // ---- compute helpers ----
  void prepareCompute();
  void createGridBuffers();
  void createComputeDescriptorSetLayout();
  void createComputeDescriptorSets();
  void createComputePipeline();  // builds all PBF compute pipelines
  void updateComputeUbo();
  void buildComputeCommandBuffers();
  // Records one full PBF substep (predict -> grid -> solve iters -> finalize).
  void recordPbfSubstep(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                        bool timed);

  // ---- emit (M5) ----
  void createEmitPipeline();
  // Append one droplet burst: reserves a contiguous slot range from the single
  // global live count (ping-pong chain) and enqueues one EmitPush. Drained once
  // per frame into the current buffer; the predict pass carries it forward.
  // `segPrev` is the ball-sweep start (M8): pass it != origin to sweep the
  // spawn ball along [segPrev -> origin] for a continuous moving stream; pass
  // it == origin (or omit) for a static burst at `origin`.
  void enqueueFilm();
  void enqueueDrop(const glm::vec3& origin, float holeRadius,
                   const glm::vec3& color, const glm::vec3& velocity,
                   float concentration, int amount, const glm::vec3& segPrev,
                   bool stream = false);
  void recordEmit(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                  int substep);
  void emitStream(float emitDt);
  float tubFill() const;
  float tubCornerRadius() const { return 0.04f * 2.f * kDomainHalf; }
  // GPU timestamps, in recording order (compute queue, then graphics queue).
  enum GpuStamp : uint32_t {
    kStampSimBegin = 0,
    kStampSubstep,
    kStampGrid,
    kStampSolve,
    kStampFinalize,
    kStampSimEnd,
    kStampSurface,
    kStampDrawBegin,
    kStampDeposit,
    kStampCanvas,
    kStampSplats,
    kStampBlur,
    kStampDrawEnd,
    kGpuStamps
  };
  void stampGpu(const vk::raii::CommandBuffer& cmd, GpuStamp stamp);
  void readGpuTimers();
  vk::raii::QueryPool gpuTimers = nullptr;
  std::vector<uint8_t> gpuStampsValid;  // per slot: both queues were stamped
  std::vector<int> gpuTimedSubsteps;    // per slot
  struct {
    float grid = 0.f, solve = 0.f, finalize = 0.f;  // one substep
    float sim = 0.f, surface = 0.f;
    float deposit = 0.f, canvas = 0.f, splats = 0.f, blur = 0.f,
          composite = 0.f;
    int substeps = 0;
  } gpuMs;
  bool stopWhenFull = true;  // with confineToCanvas: pour only up to the rim
  // Single FIFO of pending bursts (one evolving chain; drained + cleared once
  // per frame in buildComputeCommandBuffers, written into the current buffer).
  // Queued emits with the substep of this frame they belong to.
  std::vector<std::pair<int, EmitPush>> pendingEmits;
  int emitSubstep = 0;
  uint32_t simFrame = 0;
  float simTime = 0.f;           // simulated seconds since restart
  float pauseAt = 0.f;           // --pause-at
  bool hideUi = false;           // --hide-ui
  bool cycleBurstColor = false;  // every auto-burst takes the next colour
  int burstIndex = 0;
  std::optional<float> viscosityOverride, tensionOverride, frictionOverride,
      dryRateOverride, filmDepthOverride, dropSpeedOverride,
      transparencyOverride;
  std::vector<float> concentrationOverride;  // per spoid, the last one repeats
  float filmDepth = 0.f;  // wet film on the canvas after a restart (world)
  glm::vec3 filmColor{0.93f, 0.72f, 0.16f};
  uint32_t emitSeedCounter = 1u;  // varies the rng seed per burst

  // ---- spoids (M5 Task 10) ----
  void createMarkerBuffers();
  // Read GLFW keys, run the spoid controller, and convert emit triggers into
  // droplet bursts. Called once per frame from render().
  void updateSpoids();
  // Lay the spoids out evenly on a circle in the X-Z plane (n-way split).
  // Called whenever a spoid is added/removed so they stay arranged; heights (y)
  // are preserved so the user can still raise/lower them.
  void arrangeSpoidsCircle();

  // ---- debug readback (M3): print particle y min/max ~once per second ----
  // The particle SSBO participates in the compute<->graphics queue-ownership
  // ping-pong, so an out-of-band copy would break the release/acquire pairing.
  // Instead the copy is recorded INSIDE the graphics command buffer (where the
  // buffer is already owned by graphics) and read one frame later.
  void recordParticleReadbackCopy();  // inside buildCommandBuffers
  void consumeParticleReadback();     // after waitForFences in draw()
  float readbackTimer = 0.f;
  bool readbackRequest = false;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> readbackBuffers;
  std::vector<uint8_t> readbackPending;  // per-frame: copy recorded, await read

  // geometry
  std::unique_ptr<vgeu::VgeuBuffer> vertexBuffer;
  std::unique_ptr<vgeu::VgeuBuffer> indexBuffer;

  // per-frame uniform buffers (GlobalUbo)
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
  GlobalUbo globalUbo{};

  // descriptors (canvas / GlobalUbo)
  std::vector<vk::raii::DescriptorSet> descriptorSets;
  vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
  vk::raii::PipelineLayout pipelineLayout = nullptr;

  // pipeline (canvas quad)
  vk::raii::Pipeline pipeline = nullptr;

  // ---- canvas accumulation texture (M6) ----
  // Single RGBA8 image (the permanent painting): written by the deposit compute
  // pass (M6-B) and sampled by canvas.frag. Kept in GENERAL layout so both the
  // compute imageStore and the fragment sample are valid without per-use layout
  // transitions.
  void createCanvasImage();
  // Reset the painting to blank: clear the RGBA8 canvas white and zero the 4
  // K/S accumulator images. waitIdle + oneTimeSubmit (rare action). Used by
  // restart and by a color-mixing-mode change (accumulators are mode-specific).
  void clearCanvas();
  // M7 Task 14: read the canvas image back to the host and write a PNG to
  // build/paint_<timestamp>.png. device.waitIdle (simplest correct) -> copy the
  // GENERAL-layout RGBA8 image to a host-visible buffer -> stbi_write_png.
  void saveCanvasPng();
  void finishCanvasPng();
  std::unique_ptr<vgeu::VgeuBuffer> pngCopy;  // while saving
  vk::raii::Fence pngFence = nullptr;
  bool saveRequested = false;  // set by the ImGui button, handled in render()
  std::string saveStatus;      // last save result, shown in the ImGui panel
  std::unique_ptr<vgeu::VgeuImage> canvasImage;
  vk::raii::Sampler canvasSampler = nullptr;
  // Subtractive (Kubelka-Munk) mixing accumulators. [0..2] = per-RGB-channel
  // K/S * weight sums; [3] = weight (coverage) sum. R32_UINT so deposit can
  // imageAtomicAdd fixed-point; resolve.comp normalizes (K/S = sum/wSum),
  // KM-inverts to reflectance, and blends onto white by coverage. Single shared
  // images (like canvasImage), GENERAL layout, persistent (cleared on restart).
  std::array<std::unique_ptr<vgeu::VgeuImage>, 4> densityImages;
  // Dry layer (RGBA8, persistent): settled paint that new wet strokes COVER
  // (coverage-proportional) instead of mix with. resolve.comp bakes a per-frame
  // fraction of the wet colour here (paintSetRate) and decays the accumulators
  // accordingly; the displayed canvas = remaining wet over this. Cleared white.
  std::unique_ptr<vgeu::VgeuImage> dryCanvasImage;
  // State of each canvas tile (kTileSize in pbf_common.glsl), so that
  // resolve.comp only works where the picture changes.
  static constexpr uint32_t kTileSize = 16;
  std::unique_ptr<vgeu::VgeuBuffer> tileBuffer;
  // Wide stamps are summed at 1/2, 1/4 .. of the canvas resolution. Set when
  // the canvas is cleared, as the sums cannot be converted.
  int accScale = 1;
  // Values the whole picture depends on, as of the last resolve.
  std::array<float, 5> resolvedWith{};
  // Canvas accumulation-texture resolution. Allocated once at startup -> a
  // start-time-only setting (no live slider); set via --canvas-res.
  uint32_t kCanvasTexRes = 2048;
  // deposit params (M6-B); live in ComputeUbo pads.
  float dryRate = 0.7f;  // wetness lost per second while depositing
  // Small per-frame stamp alpha so overlapping colours ACCUMULATE smoothly
  // (mix) instead of flickering: compaction reorders particles each frame, so a
  // high-alpha order-dependent alpha-over makes a two-colour texel oscillate
  // (A-over-B vs B-over-A). A small alpha makes the order variance negligible
  // and also keeps concentration/blending visible (no instant saturation).
  float depositStrength = 0.25f;  // paint a particle leaves over its life
  float depositHeight = 0.08f;    // deposit when pos.y >= -this (world height
                                  // above the floor y=0)
  float depositRadius = 0.05f;    // canvas stamp radius in WORLD units (M6)
  // Kubelka-Munk mixing knobs. densityScale = fixed-point scale for the atomic
  // K/S + weight accumulators. coverageK = opacity buildup rate: a texel's
  // coverage = 1-exp(-coverageK*wSum), so thin paint shows the white paper and
  // repeated coverage reaches the paint's masstone (never black).
  float densityScale = 1.0e5f;
  float coverageK = 4.0f;
  // 0 = opaque paint, 1 = barely tints. One knob for the liquid and the canvas:
  // scales how much both hide, and lets the liquid filter what is behind it
  // like coloured glass instead of covering it.
  float transparency = 0.f;
  float relief = 0.f, rim = 0.f;  // of the dry paint, see PaintKind
  // What a unit of depositStrength, summed over a layer of paint one world unit
  // thick, adds to a canvas texel.
  float pigmentSumPerDepth() const;
  float wetGloss = 1.f;  // reflections of the wet paint, 1 = like water
  float hidingScale() const { return std::exp(-3.5f * transparency); }
  glm::vec4 liquidOpacity() const;  // SsfUbo::params2
  float outlineConcentration() const;
  // Color-mixing mode: 0 = additive (RGB weighted average, light-mixing-like),
  // 1 = subtractive (optical-density glazing; darkens, can go black), 2 =
  // Kubelka-Munk pigment mixing (default; realistic, never black). Changing it
  // clears the canvas (accumulators hold mode-specific units).
  int mixMode = 2;
  float maxDensity = 8.0f;  // subtractive-mode (mode 1) resolve density clamp
  float ksFloor = 0.12f;    // KM (mode 2) per-channel reflectance floor: raises
                            // pure complementary mixes off black (vividness)
  // KM: 1 = full pigment model, complementary colours mix to a dark grey-brown;
  // lower = brighter, more colourful mixtures. The canvas sums hold units of
  // the applied value, so a new one from the slider clears the canvas.
  float mixStrength = 0.5f;
  float mixStrengthUi = 0.5f;
  // Wet->dry settle rate (per second), common to all mix modes. 0 = paint never
  // dries (legacy: everything mixes forever). >0 = paint settles onto a dry
  // layer that new strokes cover instead of mix (older paint stops mixing).
  float paintSetRate = 0.f;
  // Drying makes a near-floor particle freeze in place (paint setting): its
  // velocity is scaled toward 0 as wetness (pos.w) -> 0. 0 = no freeze, 1 =
  // fully tie motion to wetness.
  float drySettle = 1.0f;
  // Particle point-sprite size scale (GlobalUbo.renderParams.x). <1 shrinks the
  // rendered live-particle discs.
  float pointScale = 0.5f;
  float maxPointSize = 64.f;  // device limit, queried in getEnabledFeatures

  // Simulation pause/step (debug aid): when paused, the per-frame PBF compute
  // work + emission + canvas deposit are skipped so particles freeze in place
  // for inspection. `simStepOnce` advances exactly one frame then re-pauses.
  // `simAdvance` is the resolved per-frame decision (set in render()).
  bool simPaused = false;
  bool simStepOnce = false;
  bool simAdvance = true;
  bool prevPaused = false;
  // Confine particles inside the canvas footprint (clamp x/z to the domain
  // walls in pbf_delta) instead of letting them fly off the edge and be culled.
  // Acts like a tub of finite wall height: liquid piling above the rim spills
  // over the edge and is culled when it lands off-canvas.
  bool confineToCanvas = false;
  float confineWallHeight =
      0.5f;  // tub rim height in ABSOLUTE world units above
             // the floor; fluid piling past it spills over.
             // Clamped under the grid ceiling in UBO update
  // Graphics-only snapshot of the particle buffer for flicker-free paused
  // rendering (captured on the pause-entry / step frame; rendered while
  // frozen).
  std::unique_ptr<vgeu::VgeuBuffer> frozenParticleBuffer;
  uint32_t frozenCount = 0;
  void recordFrozenCapture();

  // ---- screen-space fluid rendering: offscreen depth-pass targets ----
  // Screen-space fluid offscreen targets, replicated per in-flight frame.
  struct FluidFrameBuf {
    uint32_t width = 0, height = 0;
    // attachment 0 = linear eye depth (R32F), 1 = color (RGBA8),
    // 2 = scene depth used only for the nearest-particle test (D32).
    std::vector<std::unique_ptr<vgeu::VgeuImage>> linearDepth, color, depth;
    std::vector<vk::raii::Framebuffer> frameBuffers;
    vk::raii::RenderPass renderPass = nullptr;
  } fluidFB;

  std::unique_ptr<vgeu::VgeuImage> createAttachment(vk::Format format,
                                                    vk::ImageUsageFlags usage,
                                                    uint32_t w, uint32_t h);
  void prepareFluidFramebuffer();

  // ---- screen-space fluid rendering: thickness pass (slice 3, Task 3.1) ----
  // Separate single-attachment offscreen target (RGBA16F, no depth)
  // accumulating view-ray thickness via additive blending (depth test/write
  // OFF). Consumed by the composite's Beer-Lambert paint shading in Task 3.2.
  struct FluidThicknessFB {
    std::vector<std::unique_ptr<vgeu::VgeuImage>>
        thickness;  // RGBA16F, per frame
    std::vector<vk::raii::Framebuffer> frameBuffers;
    vk::raii::RenderPass renderPass = nullptr;
  } fluidThicknessFB;
  void prepareFluidThicknessFramebuffer();
  void createFluidThicknessPipeline();

  // ---- screen-space fluid composite (Task 1.6) ----
  // Fullscreen pass sampling fluidFB.linearDepth/color, drawn into the MAIN
  // render pass (the draw call itself is recorded in Task 1.7).
  vk::raii::DescriptorSetLayout ssfDescriptorSetLayout = nullptr;
  std::vector<vk::raii::DescriptorSet> ssfDescriptorSets;        // per frame
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> ssfUboBuffers;  // per frame
  vk::raii::Sampler fluidSampler = nullptr;
  vk::raii::Pipeline fluidCompositePipeline = nullptr;
  vk::raii::PipelineLayout fluidCompositePipelineLayout = nullptr;

  // ---- screen-space fluid bilateral blur targets + descriptors (slice 2,
  // Task 2.1) ----
  // Per-frame R32F storage images, sized to fluidFB and created in GENERAL
  // layout: depthSmooth is the final blurred result (sampled by the
  // composite in a later task), depthTmp is the compute-internal ping-pong
  // target between the X and Y passes.
  std::vector<std::unique_ptr<vgeu::VgeuImage>> fluidDepthSmooth, fluidDepthTmp;
  // Two eStorageImage bindings (0 = input, 1 = output) + a BlurPush range,
  // compute stage. Two sets are allocated per frame: X reads
  // fluidFB.linearDepth and writes fluidDepthTmp; Y reads fluidDepthTmp and
  // writes fluidDepthSmooth.
  vk::raii::DescriptorSetLayout fluidBlurSetLayout = nullptr;
  vk::raii::PipelineLayout fluidBlurPipelineLayout = nullptr;
  std::vector<vk::raii::DescriptorSet> fluidBlurSetsX;  // per frame
  std::vector<vk::raii::DescriptorSet> fluidBlurSetsY;  // per frame
  // Further iterations feed the result back: X2 reads smooth, writes tmp.
  std::vector<vk::raii::DescriptorSet> fluidBlurSetsX2;  // per frame
  int fluidBlurIterations = 2;
  // Compute pipeline (Task 2.3): separable bilateral blur (fluid_blur.comp),
  // built from fluidBlurPipelineLayout; dispatched X then Y on the graphics
  // queue, between the offscreen depth pass and the main render pass.
  vk::raii::Pipeline fluidBlurPipeline = nullptr;

  // Composite tuning knobs (slice 1 only uses params1.z = zFar via SsfUbo;
  // the rest feed later slices). Defaults mirror the SsfUbo field defaults.
  float fluidSpecPower = 120.f;
  float fluidSpecStrength = 0.35f;
  float fluidThicknessScale = 4.f;
  float fluidAmbient = 0.25f;
  float fluidBlurDepthSigma = 0.03f;
  // World-space-constant blur (Green p.20): the smoothing kernel covers a fixed
  // WORLD radius; its screen radius = fluidBlurWorldRadius * focalPx / |eyeZ|,
  // clamped to fluidBlurMaxRadius taps. So near and far droplets smooth equally
  // in world terms instead of by a fixed pixel count.
  float fluidBlurWorldRadius = 0.06f;  // world units
  int fluidBlurMaxRadius = 64;         // screen-space tap clamp
  // Wrapped diffuse (Green p.37): soften the terminator. 0 = plain Lambert.
  float fluidDiffuseWrap = 0.3f;
  // Paint this deep below the surface shows through at 1/e (world units).
  static constexpr float kPaintHidingDepth = 0.05f;
  // Thickness blur radius in world units (Green p.45): smooths the absorption
  // shading so per-particle thickness discs don't seam. 0 disables.
  float fluidThicknessBlur = 0.08f;
  glm::vec3 fluidLightDir{0.3f, -1.0f, -0.4f};  // world-space light direction
  bool fluidWaterMode = false;
  bool fluidDebugNormals = false;  // visualize reconstructed normal as RGB

  // ---- particle SSBO ----
  static constexpr uint32_t kMaxParticles = 1u << 18;  // 262144
  // M6-C-2: the exact live count now lives on the GPU (liveCountBuffers). The
  // host counters below are conservative UPPER BOUNDS used only to size
  // dispatches / the point-draw; correctness comes from the in-shader liveCount
  // guards. numParticles = this frame's dispatch & draw upper bound;
  // prevParticleCount = upper bound on the prev buffer's live count (predict's
  // compaction dispatch size). Both are >= the true counts by construction.
  uint32_t numParticles = 0;
  uint32_t prevParticleCount = 0;

  // ---- live count / compaction (M6-C-2) ----
  // liveCountBuffers[i]: a uint[1] storage buffer holding the # of packed live
  // particles for slot i. Reset to 0 at the top of each frame's compute
  // (binding 9); pbf_predict (compaction) + emit atomicAdd into it; every other
  // PBF pass guards on it. The PREV slot's buffer is bound at binding 10
  // (read-only) so pbf_predict reads the exact valid range of the prev
  // (ping-pong) buffer without a host readback -- mirrors the particle 0/7
  // ping-pong. liveCount never crosses queues (compute reads/writes only).
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> liveCountBuffers;
  // Host-visible per-slot copies (one tiny uint, filled once per frame) for
  // ImGui display + to shrink the dispatch upper bound. NOT used for
  // correctness (the GPU guards handle that), only to keep dispatch tight.
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> liveCountReadbackBuffers;
  std::vector<uint8_t> liveReadbackValid;  // per slot: a copy has been made
  uint64_t cumEmitted = 0;        // all-time emitted particle count (monotonic)
  uint32_t emittedThisFrame = 0;  // reset each frame; feeds the dispatch bound
  uint32_t liveCountDisplay = 0;  // last read-back live count (ImGui/debug)
  // Readback-derived upper bound on the live count (kMax until the first
  // readback). live_now <= R + emittedSince, so this is a valid bound that also
  // shrinks as particles dry out -> keeps numParticles from pegging at kMax.
  uint32_t liveUpperFromReadback = kMaxParticles;
  void createLiveCountBuffers();
  void consumeLiveCountReadback();
  // per-frame device-local SSBOs (written by compute, read as vertex buffer).
  // Stepped as a ping-pong chain (read prev, write cur) like particle.cpp, so
  // the two in-flight buffers form ONE evolving sim (no per-buffer divergence).
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> particleBuffers;

  // particle debug renderer (point list)
  vk::raii::Pipeline particlePipeline = nullptr;
  // spoid markers: larger, bordered discs so they stand out from the fluid
  vk::raii::Pipeline markerPipeline = nullptr;
  bool showParticles = true;
  // offscreen fluid depth pass: imposter spheres -> linearDepth + color
  vk::raii::Pipeline fluidDepthPipeline = nullptr;
  // offscreen fluid thickness pass: imposter spheres, additive, depth off
  // (slice 3, Task 3.1)
  vk::raii::Pipeline fluidThicknessPipeline = nullptr;
  // Set 1 of the thickness pass: the depth of the front surface. Not in set 0,
  // which is also bound while that depth is being drawn.
  vk::raii::DescriptorSetLayout frontDepthSetLayout = nullptr;
  vk::raii::PipelineLayout fluidThicknessPipelineLayout = nullptr;
  std::vector<vk::raii::DescriptorSet> frontDepthSets;

  enum class RenderMode : int {
    Sprite = 0,       // legacy flat point sprites (debug)
    FluidDepthDebug,  // grayscale of the screen-space fluid depth (slice 1)
    Fluid,            // lit screen-space fluid surface (slice 2+)
  };
  RenderMode renderMode = RenderMode::Fluid;

  // Per-frame-index flag: the very first compute dispatch on each particle
  // buffer must NOT acquire queue ownership (no graphics release precedes it),
  // else validation reports an unmatched ownership-acquire barrier at startup.
  std::vector<uint8_t> computeFirstUse;

  // ---- sim params (M3) ----
  float gravity = 6.0f;  // world units/s^2, +Y (down on screen)
  // Both modes advance in CONSTANT-size substeps; they differ in how many a
  // frame runs.
  //   RealTime: as many as wall time needs, so paint falls at the same speed at
  //     any frame rate. How the run is cut into frames depends on the machine.
  //   Fixed: the same number every frame (substeps * timeScale). Nothing reads
  //     the clock, so a run repeats exactly on the same GPU; a slow machine
  //     only takes longer.
  enum class TimestepMode : int { RealTime = 0, Fixed };
  TimestepMode timestepMode = TimestepMode::RealTime;
  float timeScale = 1.f;    // real-time multiplier (paint long patterns faster)
  float simTimeDebt = 0.f;  // wall time not simulated yet
  int frameSubsteps = 1;    // substeps to run this frame
  float substepDt() const {
    return kFixedDt / static_cast<float>(std::max(1, substeps));
  }
  void resolveFrameSteps();
  bool restartRequested = false;
  // Set by the color-mixing "mix mode"/"clear canvas" UI, handled in render()
  // (so the waitIdle in clearCanvas() never lands mid-frame-record).
  bool clearCanvasRequested = false;
  static constexpr float kFixedDt = 1.0f / 120.0f;
  // Domain extents. Phase 2: NON-const, recomputed = base * worldScale in
  // computeScaledDims() so the whole scene scales relative to the fixed-size
  // particles. Base values are the literals in computeScaledDims().
  float kDomainHeight = 3.0f;  // floor y=0 .. cmin.y=-height
  // M5: droplets need the full canvas footprint, so the simulation domain
  // (collision walls + neighbor grid) spans the whole canvas in x,z.
  float kDomainHalf = 2.0f;  // == kCanvasWorld * 0.5 (scaled by worldScale)

  // ---- emit / spoids (M5) ----
  std::vector<Spoid> spoids;
  std::unique_ptr<SpoidController> spoidController;
  // --- Phase 2: pendulum -----------------------------------------------------
  enum class SpoidControlMode { Keyboard, Pendulum };
  SpoidControlMode spoidControlMode = SpoidControlMode::Pendulum;
  std::optional<SpoidControlMode> controlOverride;  // --control
  std::vector<PendulumChain> pendulumChains;  // owned here; controller mutates
  static constexpr uint32_t kMaxSpoids = 16;
  static constexpr uint32_t kMaxChainNodes = 32;  // pivot + up to 31 bobs
  // Line vertex buffer: 2 per link / spoid arm, then the tub outline (two loops
  // and 8 uprights).
  static constexpr uint32_t kChainLineVerts = (kMaxChainNodes + kMaxSpoids) * 2;
  static constexpr uint32_t kTubLoopSegments = 32;
  static constexpr uint32_t kTubLineVerts = (kTubLoopSegments * 2 + 8) * 2;
  bool showChain = true;          // draw link lines + joint sprites
  float chainLineWidth = 2.f;     // link + spoid-arm line thickness (px)
  bool wideLinesEnabled = false;  // device supports lineWidth > 1 (set on init)
  // Per-frame host-visible buffers for chain visualization (Particle stride, so
  // they reuse the marker/line pipelines' vertex input). jointMarkerBuffers:
  // one point per node. lineBuffers: two points per link (eLineList).
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> jointMarkerBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> lineBuffers;
  vk::raii::Pipeline linePipeline = nullptr;  // eLineList, chain_line shaders
  void setSpoidControlMode(SpoidControlMode mode);
  void resetPendulum();  // (re)build pendulumChains[0] from config + init
  void createChainBuffers();
  void createLinePipeline();
  // --- Phase 2: top-view camera animation ---
  struct CameraAnim {
    bool active = false;  // an eye/target/up tween is in progress
    bool locked = false;  // holding the top view after the forward tween
    bool toTop = true;    // direction: true = going to top, false = returning
    float t = 0.f, duration = 1.0f;
    // Pose = eye + orientation quaternion. The orientation is SLERP-ed (uniform
    // angular rate) while the eye eases, so the camera rotates smoothly
    // together with the move instead of swinging hard at the end (which
    // separate eye/target/up lerps caused).
    glm::vec3 fromEye{0.f}, toEye{0.f};
    glm::quat fromQuat{1.f, 0.f, 0.f, 0.f}, toQuat{1.f, 0.f, 0.f, 0.f};
  } cameraAnim;
  void startTopViewAnim();
  void updateCameraAnim();
  // current camera eye + orientation quaternion (from the live inverse-view).
  void currentCameraEyeQuat(glm::vec3& eye, glm::quat& quat) const;
  // orientation quaternion for a look-at pose (matches setViewTarget's basis).
  glm::quat lookQuat(const glm::vec3& eye, const glm::vec3& target,
                     const glm::vec3& up) const;
  // Per-frame host-visible marker buffers (Particle stride) so the spoids can
  // be drawn as points with the existing particle pipeline. Not part of the
  // compute<->graphics ping-pong (host-written each frame).
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> markerBuffers;
  bool showSpoids = true;
  bool spaceWasDown = false;  // edge-detect the emit key
  int selectedSpoidUi = 0;    // which spoid the ImGui param sliders edit
  bool editAllSpoids = true;  // edit mode: apply param edits to ALL spoids
  // arrangeSpoidsCircle radius, as a fraction of kDomainHalf (UI-tunable). 0.3
  // reproduces the original hardcoded compact ring near the centre; >1 spreads
  // the spoids past the canvas edge.
  float spoidArrangeRadiusFrac = 0.3f;
  // Task 9: hardcoded auto-drop (a single fixed emitter) to verify the emit
  // pass before the spoid UI exists; off by default now that spoids drive it.
  bool autoEmit = true;  // default-on: spoids auto-drop so the scene is alive
  float autoEmitInterval = 0.6f;  // seconds between auto drops
  float autoEmitTimer = 0.f;
  // Continuous STREAM mode (M8): instead of discrete bursts on a timer, emit
  // streamRate particles/sec every frame from each selected spoid's hole, swept
  // along the hole's motion this frame (so a fast-moving stroke stays connected
  // instead of breaking into dots). No physical tank -- the soft-constraint
  // fluid + gravity form the falling ribbon. Takes over from autoEmit when on.
  bool streamMode = true;     // default ON (pairs with the pendulum default)
  float streamRate = 1200.f;  // particles per second per streaming spoid
  // Phase 2: paint reservoir drain per emitted particle (UI-tunable). 0 = the
  // reservoir never depletes (paint never runs out).
  float massDrainRate = 0.f;
  // Phase 2: physically-motivated outflow. Real flow through a hole follows
  // Torricelli v_exit ~ sqrt(g_eff), and for a swinging bob g_eff = |g - a_bob|
  // with a_bob dominated by the centripetal term v^2/L (up toward the pivot).
  // So outflow peaks at the fast bottom of the swing and dips at the turning
  // points. When on, streamRate is scaled by 1 + flowGain*(sqrt(g_eff/g) - 1).
  // Paint leaves a moving nozzle with the nozzle's own velocity. Without it the
  // stream is sheared apart at the hole and strokes break into dots.
  bool inheritNozzleVelocity = true;
  bool flowFromDynamics = true;  // default ON (physical outflow)
  float flowGain = 1.f;          // 0 = constant; >1 exaggerates the variation
  // Particle pool exhaustion warning (set when a drop is rejected/clamped).
  bool poolFull = false;

  // ---- graphics sync semaphores (signalled by graphics, waited by compute)
  // ----
  struct {
    uint32_t queueFamilyIndex = 0;
    std::vector<vk::raii::Semaphore> semaphores;
  } graphics;

  // ---- compute ----
  struct {
    uint32_t queueFamilyIndex = 0;
    vk::raii::Queue queue = nullptr;
    vk::raii::CommandPool cmdPool = nullptr;
    vk::raii::CommandBuffers cmdBuffers = nullptr;
    std::vector<vk::raii::Semaphore> semaphores;

    // per-frame uniform buffers (ComputeUbo)
    std::vector<std::unique_ptr<vgeu::VgeuBuffer>> uniformBuffers;
    ComputeUbo ubo{};

    vk::raii::DescriptorSetLayout descriptorSetLayout = nullptr;
    std::vector<vk::raii::DescriptorSet> descriptorSets;
    vk::raii::PipelineLayout pipelineLayout = nullptr;
    // PBF pipeline stages (all share descriptorSetLayout/pipelineLayout)
    vk::raii::Pipeline pipeline = nullptr;  // predict (compaction, once/frame)
    vk::raii::Pipeline integrate =
        nullptr;  // M8: per-substep force integration
    vk::raii::Pipeline gridCount = nullptr;
    // blocked prefix sum: block sums, scan of the sums, per-cell offsets
    std::vector<vk::raii::Pipeline> gridScan;
    vk::raii::Pipeline gridScatter = nullptr;
    vk::raii::Pipeline gridOrder = nullptr;
    vk::raii::Pipeline lambda = nullptr;
    vk::raii::Pipeline delta = nullptr;
    vk::raii::Pipeline apply = nullptr;
    vk::raii::Pipeline surface = nullptr;   // render ellipsoids, once per frame
    vk::raii::Pipeline velocity = nullptr;  // v = (x* - x)/dt into deltaP
    vk::raii::Pipeline finalize = nullptr;
    // Emit (M5): separate pipeline layout = compute set layout + push constant.
    vk::raii::PipelineLayout emitPipelineLayout = nullptr;
    vk::raii::Pipeline emit = nullptr;
    // Deposit (M6): stamps near-floor particle colour into the canvas image.
    // Uses the shared compute pipelineLayout (binding 8 = canvas storage
    // image). DISPATCHED ON THE GRAPHICS QUEUE (in buildCommandBuffers) so the
    // canvas image stays graphics-owned -- no cross-queue ownership transfer
    // needed.
    vk::raii::Pipeline deposit = nullptr;
    // Resolve (color-mixing): density accumulators -> RGBA8 canvas. Shares the
    // compute pipelineLayout (binding 8 canvas + 11-13 density). Dispatched on
    // the GRAPHICS queue right after deposit (see buildCommandBuffers).
    vk::raii::Pipeline resolve = nullptr;
    vk::raii::Pipeline decay = nullptr;  // resolve.comp, PASS 1
  } compute;

  // ---- neighbor grid (per-frame; rebuilt every substep) ----
  // cellCount[numCells], cellStart[numCells+1] (exclusive prefix sum),
  // sortedIds[kMaxParticles], deltaP[kMaxParticles] (PBF position correction).
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> cellCountBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> cellStartBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> sortedIdBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> sortedXBuffers;
  std::vector<std::unique_ptr<vgeu::VgeuBuffer>> deltaPBuffers;
  glm::ivec3 gridDim{0};
  uint32_t numCells = 0;
  static constexpr uint32_t kScanBlock = 1024;  // see pbf_common.glsl

  // ---- PBF tunables (M4) ----
  // h = smoothing radius == grid CELL size. numCells ~= (domain/h)^3, so do NOT
  // shrink h (h=0.01 -> 400^3 = 48M cells -> GB buffers + serial scan stall).
  // Kernel radius h = kSupportRatio * spacing, i.e. ~55 neighbours. A larger
  // ratio costs neighbours (cubed) without showing finer detail.
  static constexpr float kSupportRatio = 2.4f;
  float kSmoothingRadius = 0.048f;  // set by computeScaledDims
  // Rest particle spacing == the spacing droplets emit at, so a fresh droplet
  // sits at rest density (rho ~= rho0 ~= 8078) and the incompressibility +
  // bounded cohesion constraints are actually active (M8). 0.5h is the
  // PBF-standard rest spacing (~33 neighbours within h). (Independent of h;
  // sets rho0 + the emit lattice, not the grid.) NOTE: the old 0.005 (=0.05h)
  // made rho0 ~8e6 >> a droplet's actual density -> both density pressure and
  // scorr evaluated to ~0 -> no cohesion, no crown (see the M8 design spec).
  // Not runtime-tunable (feeds rho0 + the grid at startup) -> a start-time-only
  // setting; set via --spacing.
  float kParticleSpacing = 0.02f;
  // Paint in one particle relative to spacing 0.03, the size at which amounts
  // and rates ("particles per second", ...) are expressed.
  float particleVolume() const {
    const float d = kParticleSpacing / 0.03f;
    return d * d * d;
  }
  int burstCount(const Spoid& s) const {
    return static_cast<int>(
        std::lround(static_cast<float>(s.amount) / particleVolume()));
  }
  float rho0 = 0.f;  // computed from the rest lattice in prepare()
  // SOFT constraint (M8, reference-grounded): the CPU reference uses
  // epsilon_cfm=1e5, which dominates a typical Sum|grad C|^2 (~660 at our
  // scale) by ~175x -> tiny lambda -> gentle, stable corrections. The old
  // epsCFM=100 was STIFF (<< 660) -> big lambda -> Delta p / sub_dt blew up on
  // emit ("first explosion" / "too fast"). Lower it toward ~1e3 for a stiffer,
  // crisper crown.
  float epsCFM = 200.f;  // CFM relaxation (reference: 1e5)
  // Bounded signed density constraint (M8): under-dense particles get a bounded
  // attractive pull (cohesion) toward rest density; the floor caps it so a
  // sub-monolayer cannot run away. cohesionFloor=1.0 == the reference's
  // UNBOUNDED signed constraint (C never drops below -1 physically), now safe
  // because the soft epsCFM already keeps the pull gentle. 0 = compression-only
  // (no cohesion).
  // 0 by default: any pull to rest density beads the thin streams into dots.
  float cohesionFloor = 0.f;
  // Per-iteration Δp clamp (pbf_delta), as a multiple of h. <=0 disables it.
  // Default 0.2 preserves the old clamp; lower it toward 0 for a stronger crown
  // once substeps keep the sim stable (M8).
  float dpClampFactor = 0.2f;
  // Artificial pressure / surface tension (Eq.13). Reference-grounded (M8):
  // corr_k = m*1e-4 ~= 3e-6 (unit mass), corr_h = 0.30h, n = 4. With the soft
  // epsCFM, lambda is ~1e-5, so the old scorrK=0.1 would dominate it ~10^4x;
  // 3e-6 keeps scorr a minor surface term as in the reference (which itself
  // flags scorr as weak/heuristic). Raise it for more visible surface tension.
  float scorrK = 3.0e-6f;     // artificial pressure strength (reference ~3e-6)
  float scorrDqRatio = 0.3f;  // scorrDq = ratio * h (reference corr_h = 0.30)
  float scorrN = 4.f;
  float xsphC = 0.05f;  // XSPH viscosity (raised for more coherent motion)
  // Gentle per-substep drag (M8): the reference uses v*=0.999/substep. High
  // values (the old 8.0) dissipate the impact energy that launches a crown and
  // cap terminal velocity (~0.75) -- settling of DEPOSITED paint is drying's
  // job (drySettle), not bulk drag's.
  float velDamp = 0.36f;  // per-second drag; 1 - velDamp*sub_dt ~= 0.999 at
                          // sub_dt=1/360 (reference v *= 0.999 per substep)
  // CFL speed cap maxSpeed = factor * h / dt; <=0 disables it. The principled
  // approach is XPBD "small steps" (many substeps, few iters): with small dt
  // the velocity recovery v=(x*-x)/dt is already physical, so no clamp is
  // needed. Kept only as a coarse safety net for large dt.
  float velClampFactor =
      0.0f;  // off: compression-only constraint keeps it calm
  // Akinci-style cohesion acceleration: pulls threads and droplets into round,
  // connected shapes. 0 disables.
  float surfaceTension = 0.2f;
  // Tangential drag for paint touching the canvas (per second).
  float floorFriction = 100.f;
  // How fast touching paints blend inside the liquid (per second).
  float colorDiffusion = 1.5f;
  // Jacobi under-relaxation: apply only this fraction of the SPH position
  // correction per iteration. Damps the parallel-solver overshoot that makes
  // close/piled particles oscillate ("flicker") and softens close-range
  // popping.
  float solverRelax = 0.3f;
  int substeps = 3;             // substeps per 1/120 s -> substep dt = 1/360 s
  int solverIters = 2;          // Jacobi iterations per substep
  bool colorByDensity = false;  // debug: tint particles by rho/rho0

  float kCanvasWorld = 4.0f;  // canvas side length (scaled by worldScale)

  // --- Phase 2: world scale --------------------------------------------------
  // Multiplies the canvas + sim domain + grid + pendulum geometry, NOT the
  // particle spacing / smoothing radius h / rho0 -- so the M8 fluid tuning is
  // preserved and particles simply look smaller on a bigger canvas. Applied on
  // Restart. Grid buffers are pre-sized for kMaxWorldScale so no live buffer
  // realloc / descriptor rewrite is needed (only gridDim/numCells change).
  static constexpr float kMaxWorldScale = 4.0f;
  float worldScale = 1.5f;         // UI knob; takes effect on Restart
  float appliedWorldScale = 1.5f;  // scale currently baked into the geometry
  static constexpr uint32_t kMaxRefinedCells = 400000;
  static constexpr uint32_t kMaxCells = 400000;  // grid buffer capacity
  // Recompute kCanvasWorld/kDomainHalf/kDomainHeight (= base * worldScale) and
  // gridDim/numCells/kMaxCells. Pure CPU; does not touch GPU resources.
  void computeScaledDims();
};

}  // namespace vge
