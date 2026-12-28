#pragma once

// libs
#include <vulkan/vulkan.h>

#include <vector>
//
// #define VMA_VULKAN_VERSION 1003000
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 1
#include <vk_mem_alloc.h>

#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>

namespace vgeu {

// custom VMA allcator for RAII paradigm(for destruction order)
class VgeuAllocator {
public:
  VgeuAllocator(VkDevice device, VkPhysicalDevice physicalDevice,
                VkInstance instance, uint32_t apiVersion,
                VmaAllocatorCreateFlags flags = 0);
  ~VgeuAllocator();

  VgeuAllocator(const VgeuAllocator&) = delete;
  VgeuAllocator& operator=(const VgeuAllocator&) = delete;

  VmaAllocator getAllocator() const { return allocator; };
  VmaAllocator operator*() const { return allocator; };

private:
  // NOTE: allocator should be free after all members destruction,
  // not first(in Base destructor)
  // Also, should be initialized with nullptr or check not null when destruct.
  VmaAllocator allocator = nullptr;
};

class VgeuBuffer {
public:
  // sharingQueueFamilies: families that use the buffer without ownership
  // transfers. Repeated ones are ignored.
  VgeuBuffer(VmaAllocator allocator, vk::DeviceSize instanceSize,
             uint32_t instanceCount, vk::BufferUsageFlags usageFlags,
             VmaMemoryUsage memUsage, VmaAllocationCreateFlags allocCreateFlags,
             const std::vector<uint32_t>& sharingQueueFamilies = {});
  ~VgeuBuffer();

  VgeuBuffer(const VgeuBuffer&) = delete;
  VgeuBuffer& operator=(const VgeuBuffer&) = delete;

  vk::DescriptorBufferInfo descriptorInfo(vk::DeviceSize size = VK_WHOLE_SIZE,
                                          vk::DeviceSize offset = 0);

  vk::Buffer getBuffer() const { return buffer; }
  // Before reading data written by the GPU: the memory may not be coherent.
  void invalidate() const;
  void* getMappedData() const { return allocInfo.pMappedData; }
  vk::DeviceSize getBufferSize() const { return bufferSize; }
  uint32_t getInstanceCount() const { return instanceCount; }

private:
  VmaAllocator allocator = VK_NULL_HANDLE;
  vk::DeviceSize instanceSize;
  uint32_t instanceCount;
  vk::DeviceSize bufferSize;
  vk::Buffer buffer = nullptr;
  VmaAllocation alloc = VK_NULL_HANDLE;
  VmaAllocationInfo allocInfo{};
};
class VgeuImage {
public:
  // TODO: look into reasons for separate image view
  // device, aspectMask, mipLevels for image view
  VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
            vk::Format format, const vk::Extent2D& extent,
            vk::ImageTiling tiling, vk::ImageUsageFlags usage,
            vk::ImageLayout initialLayout, VmaMemoryUsage memUsage,
            VmaAllocationCreateFlags allocCreateFlags,
            vk::ImageAspectFlags aspectMask, uint32_t mipLevels,
            vk::SampleCountFlagBits samples = vk::SampleCountFlagBits::e1);
  // Cubemap variant: arrayLayers=6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
  // viewType=eCube
  VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
            vk::Format format, const vk::Extent2D& extent,
            vk::ImageTiling tiling, vk::ImageUsageFlags usage,
            vk::ImageLayout initialLayout, VmaMemoryUsage memUsage,
            VmaAllocationCreateFlags allocCreateFlags,
            vk::ImageAspectFlags aspectMask, uint32_t mipLevels,
            bool isCubemap);
  // Volume (3D), on the GPU, for shaders
  VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
            vk::Format format, const vk::Extent3D& extent,
            vk::ImageUsageFlags usage);
  ~VgeuImage();

  VgeuImage(const VgeuImage&) = delete;
  VgeuImage& operator=(const VgeuImage&) = delete;

  vk::Image getImage() const { return image; }
  const vk::raii::ImageView& getImageView() const { return imageView; }
  vk::Format getFormat() const { return format; }
  vk::DescriptorImageInfo descriptorImageInfo(vk::Sampler sampler,
                                              vk::ImageLayout imageLayout);

private:
  VmaAllocator allocator = VK_NULL_HANDLE;
  vk::Format format;
  vk::Image image = nullptr;
  vk::raii::ImageView imageView = nullptr;
  VmaAllocation alloc = VK_NULL_HANDLE;
  VmaAllocationInfo allocInfo{};
};

}  // namespace vgeu