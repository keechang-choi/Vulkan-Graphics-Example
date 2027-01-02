#pragma once

#include "field.hpp"
#include "vgeu_random.hpp"
#include "vgeu_sort.hpp"

// std
#include <memory>
#include <string>
#include <vector>

namespace vge {

// A scene of 3D Gaussians and a rasterizer with derivatives. See
// gaussians.slang.
class SplatField : public Field {
public:
  SplatField(const FieldContext& context, const FieldSettings& settings);

  void setImage(vgeu::VgeuBuffer& image) override;
  void setCamera(uint32_t frame, const PhotoCamera& camera) override;
  void beginFrame(uint32_t frame) override;
  void recordStep(const vk::raii::CommandBuffer& cmd, uint32_t frame) override;
  void recordPicture(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                     const Picture& picture) override;
  bool immediate() const override { return true; }
  Test recordQuickTest(const vk::raii::CommandBuffer& cmd,
                       uint32_t frame) override;
  int testParts() const override { return context.photos.testCount; }
  Test recordTest(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                  int part) override;
  bool checkGradients() override;

  void savePly(const std::string& path) const;

private:
  // Matches Pass in gaussians.slang.
  struct Constants {
    int count, step, width, height, camera;
    int photoSize, level, photoCount;
    int pairs, depthBits, degree, firstError;
    float positionRate, rate, noise, opacityCost, scaleCost;
    int absolute, seed, changed;
    float epsilon, reach2, enough;
    int fixedOrder;  // for the check
    int emptyBlack;
    float structure;
  };

  std::vector<float> initialNumbers() const;
  std::vector<Part> state() const override;
  Constants constants(int width, int height, int camera) const;
  void dispatch(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                const vk::raii::Pipeline& pipeline, const Constants& values,
                int groupsX, int groupsY = 1) const;
  // Fills the lists of all tiles.
  void recordLists(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                   const Constants& values) const;
  void recordTiles(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                   const vk::raii::Pipeline& pipeline,
                   const Constants& values) const;
  // What the part of the loss needs that compares windows
  void recordWindows(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                     const Constants& values) const;
  void recordUsed(const vk::raii::CommandBuffer& cmd, uint32_t frame) const;
  // Moves the invisible Gaussians to where the others are.
  void relocate();

  int gaussians;
  int tilesOfPhoto;
  int pairs;  // are sorted
  vgeu::Random random;
  std::vector<int> pairsOfFrame;
  int relocatedAt = 0;
  int uncertain = 0;  // frames until it is known how many pairs there are
  int lastLevel = -1;
  Buffer parameters, gradients, moments, splats, tiles, used, canvas;
  Buffer order;                             // by depth, for the check
  std::vector<Buffer> cameras, usedCopies;  // by frame
  std::unique_ptr<vgeu::GpuSort> sort;
  std::unique_ptr<vgeu::DescriptorTable> table;
  vk::raii::PipelineLayout layout = nullptr;
  struct {
    vk::raii::Pipeline clear = nullptr, project = nullptr, ranges = nullptr,
                       draw = nullptr, measure = nullptr, backward = nullptr,
                       adam = nullptr, derive = nullptr, canvas = nullptr,
                       windows = nullptr;
  } pipelines;
};

}  // namespace vge
