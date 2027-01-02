#pragma once

#include "photos.hpp"
#include "vgeu_build.hpp"
#include "vgeu_utils.hpp"

// std
#include <memory>
#include <string>
#include <vector>

namespace vge {

// What the methods need to create their buffers and shaders
struct FieldContext {
  const vk::raii::Device& device;
  VmaAllocator allocator;
  const vk::raii::Queue& queue;
  const vk::raii::CommandPool& commandPool;
  const vk::raii::PipelineCache& cache;
  std::string shaders;      // directory of radiance_fields
  std::string glslShaders;  // of all that are written in GLSL
  const Photos& photos;
  vgeu::VgeuBuffer& photoBuffer;
  uint32_t framesInFlight;
};

struct FieldSettings {
  int method = 1;  // 0: network, 1: hash grid, 2: Gaussians
  int steps = 20000;
  float rate = 0.f;         // 0: chosen by the method
  bool coarse = true;       // small photos first
  float fogCost = 0.003f;   // of steps 1 and 2: makes thin fog disappear
  bool emptyBlack = false;  // black pixels of the photos show nothing
  float structure = 0.f;    // of step 3: part of the loss that is SSIM
  int rays = 1024;          // for each step of steps 1 and 2
  int gaussians = 60000;    // of step 3
  int seed = 1;
};

// A scene that is learned from photos and can be seen from everywhere. The
// record functions end with a barrier for shaders.
class Field {
public:
  // Where the picture is that is drawn
  struct Picture {
    int width, height;
    int first, count;  // rays of this frame
    int stride;        // see viewPixel() in fields.slang
    bool keep;         // adds to what is there
    int seed;
  };
  // Squares of errors on photos that were not used for the training
  struct Test {
    int values = 0;  // to add up
    int pixels = 0;  // for which they stand
    int photo = -1;  // -1: of several
  };

  Field(const FieldContext& context, const FieldSettings& settings)
      : context(context), settings(settings) {}
  virtual ~Field() = default;

  virtual void setImage(vgeu::VgeuBuffer& image) = 0;
  virtual void setCamera(uint32_t frame, const PhotoCamera& camera) = 0;
  // The fence of this frame has signaled and nothing is recorded yet.
  virtual void beginFrame(uint32_t /*frame*/) {}

  virtual void recordStep(const vk::raii::CommandBuffer& cmd,
                          uint32_t frame) = 0;
  virtual void recordPicture(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                             const Picture& picture) = 0;
  // The picture is there at once: no rays, always all pixels.
  virtual bool immediate() const { return false; }

  // Some of the test pixels, for the curve
  virtual Test recordQuickTest(const vk::raii::CommandBuffer& cmd,
                               uint32_t frame) = 0;
  // All of them, in parts
  virtual int testParts() const = 0;
  virtual Test recordTest(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                          int part) = 0;
  // When the frame is done
  double sumOfErrors(uint32_t frame, const Test& test) const;

  int step() const { return step_; }
  int count() const { return count_; }  // of numbers
  bool finished() const { return step_ >= settings.steps; }
  // Of the photos: a quarter of the size, then half, then all
  int level() const;
  float progress() const;

  // Everything that is needed to go on with the training
  void save(const std::string& path);
  void load(const std::string& path);
  // Compares the derivatives with those from small changes.
  virtual bool checkGradients() = 0;

protected:
  using Buffer = std::unique_ptr<vgeu::VgeuBuffer>;
  struct Part {
    vgeu::VgeuBuffer* buffer;
    size_t count;  // of floats
  };
  // What a file of the training contains
  virtual std::vector<Part> state() const = 0;

  Buffer createBuffer(const std::vector<float>& data) const;
  void createErrors(int count);
  std::vector<float> readBack(const vgeu::VgeuBuffer& buffer,
                              size_t count) const;
  void write(const vgeu::VgeuBuffer& buffer,
             const std::vector<float>& values) const;
  template <typename Function>
  void submit(const Function& record) const {
    vgeu::oneTimeSubmit(context.device, context.commandPool, context.queue,
                        record);
  }

  const FieldContext context;
  FieldSettings settings;
  int count_ = 0;
  int step_ = 0;
  std::vector<Buffer> errors;  // by frame
};

}  // namespace vge
