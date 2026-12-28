#pragma once

#include "field.hpp"

// std
#include <memory>
#include <vector>

namespace vge {

// A scene that fills space: a function from position and direction to color and
// density, kept in a network or in a hash grid. See fields.slang.
class VolumeField : public Field {
public:
  VolumeField(const FieldContext& context, const FieldSettings& settings);

  void setImage(vgeu::VgeuBuffer& image) override;
  void setCamera(uint32_t frame, const PhotoCamera& camera) override;
  void recordStep(const vk::raii::CommandBuffer& cmd, uint32_t frame) override;
  void recordPicture(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                     const Picture& picture) override;
  Test recordQuickTest(const vk::raii::CommandBuffer& cmd,
                       uint32_t frame) override;
  int testParts() const override;
  Test recordTest(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                  int part) override;
  bool checkGradients() override;

private:
  // Matches Pass in fields.slang.
  struct Constants {
    int count, step, rays;
    float rate;
    int photoSize, level, trainCount, testCount;
    int first, width, height, stride, keep, seed;
    float epsilon;
    int wholeTest;
    float fogCost;
  };

  bool isGrid() const { return settings.method == 1; }
  std::vector<float> initialNumbers() const;
  std::vector<Part> state() const override;
  Constants constants() const;
  void dispatch(const vk::raii::CommandBuffer& cmd, uint32_t frame,
                const vk::raii::Pipeline& pipeline, const Constants& values,
                int groups) const;
  Test measure(const vk::raii::CommandBuffer& cmd, uint32_t frame, int first,
               int count, bool whole) const;

  Buffer parameters, gradients, moments, occupancy, checked;
  std::vector<Buffer> cameras;  // by frame
  std::unique_ptr<vgeu::DescriptorTable> table;
  vk::raii::PipelineLayout layout = nullptr;
  struct {
    vk::raii::Pipeline train = nullptr, adam = nullptr, occupy = nullptr,
                       draw = nullptr, measure = nullptr, check = nullptr;
  } pipelines;
};

}  // namespace vge
