// from vma docs
#define VMA_IMPLEMENTATION
#include "vgeu_buffer.hpp"

// libs
#include <vulkan/vulkan.h>

#include <Vulkan-Hpp/vulkan/vulkan.hpp>
#include <Vulkan-Hpp/vulkan/vulkan_raii.hpp>
#include <cassert>

// std
#include <iostream>
#include <set>

namespace vgeu {

VgeuAllocator::VgeuAllocator(VkDevice device, VkPhysicalDevice physicalDevice,
                             VkInstance instance, uint32_t apiVersion,
                             VmaAllocatorCreateFlags flags) {
  // create VMA global allocator
  VmaAllocatorCreateInfo allocatorCI{};
  allocatorCI.flags = flags;
  allocatorCI.physicalDevice = physicalDevice;
  allocatorCI.device = device;
  allocatorCI.instance = instance;
  allocatorCI.vulkanApiVersion = apiVersion;
  // TOOD: check vma flags
  // for higher version Vulkan API
  VmaVulkanFunctions vulkanFunctions = {};
  vulkanFunctions.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
  vulkanFunctions.vkGetDeviceProcAddr = vkGetDeviceProcAddr;
  allocatorCI.pVulkanFunctions = &vulkanFunctions;

  VkResult result = vmaCreateAllocator(&allocatorCI, &allocator);
  assert(result == VK_SUCCESS && "VMA allocator create Error");
}

VgeuAllocator::~VgeuAllocator() {
  if (allocator != VK_NULL_HANDLE) {
    vmaDestroyAllocator(allocator);
    allocator = VK_NULL_HANDLE;
  }
}

VgeuBuffer::VgeuBuffer(VmaAllocator allocator, vk::DeviceSize instanceSize,
                       uint32_t instanceCount, vk::BufferUsageFlags usageFlags,
                       VmaMemoryUsage memUsage,
                       VmaAllocationCreateFlags allocCreateFlags,
                       const std::vector<uint32_t>& sharingQueueFamilies)
    : allocator(allocator),
      instanceSize(instanceSize),
      instanceCount(instanceCount),
      bufferSize(instanceCount * instanceSize) {
  VkBufferCreateInfo vkBufferCI{};
  vkBufferCI.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  vkBufferCI.size = bufferSize;
  vkBufferCI.usage = static_cast<VkBufferUsageFlags>(usageFlags);
  vkBufferCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  const std::set<uint32_t> uniqueFamilies(sharingQueueFamilies.begin(),
                                          sharingQueueFamilies.end());
  const std::vector<uint32_t> families(uniqueFamilies.begin(),
                                       uniqueFamilies.end());
  if (families.size() > 1) {
    vkBufferCI.sharingMode = VK_SHARING_MODE_CONCURRENT;
    vkBufferCI.queueFamilyIndexCount = static_cast<uint32_t>(families.size());
    vkBufferCI.pQueueFamilyIndices = families.data();
  }

  VmaAllocationCreateInfo allocCI{};
  allocCI.usage = memUsage;
  allocCI.flags = allocCreateFlags;

  VkBuffer vkBuffer = VK_NULL_HANDLE;
  VkResult result = vmaCreateBuffer(allocator, &vkBufferCI, &allocCI, &vkBuffer,
                                    &alloc, &allocInfo);
  assert(result == VK_SUCCESS && "VMA ERROR: failed to create buffer.");
  buffer = vk::Buffer(vkBuffer);
}
VgeuBuffer::~VgeuBuffer() {
  vmaDestroyBuffer(allocator, static_cast<VkBuffer>(buffer), alloc);
}
void VgeuBuffer::invalidate() const {
  vmaInvalidateAllocation(allocator, alloc, 0, VK_WHOLE_SIZE);
}

vk::DescriptorBufferInfo VgeuBuffer::descriptorInfo(vk::DeviceSize size,
                                                    vk::DeviceSize offset) {
  return vk::DescriptorBufferInfo(buffer, offset, size);
}

VgeuImage::VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
                     vk::Format format, const vk::Extent2D& extent,
                     vk::ImageTiling tiling, vk::ImageUsageFlags usage,
                     vk::ImageLayout initialLayout, VmaMemoryUsage memUsage,
                     VmaAllocationCreateFlags allocCreateFlags,
                     vk::ImageAspectFlags aspectMask, uint32_t mipLevels,
                     vk::SampleCountFlagBits samples)
    : allocator(allocator), format(format) {
  VkImageCreateInfo vkImageCI{};
  vkImageCI.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  vkImageCI.flags = 0;
  vkImageCI.imageType = VK_IMAGE_TYPE_2D;
  vkImageCI.format = static_cast<VkFormat>(format);
  vkImageCI.extent.width = extent.width;
  vkImageCI.extent.height = extent.height;
  vkImageCI.extent.depth = 1;
  vkImageCI.mipLevels = mipLevels;
  vkImageCI.arrayLayers = 1;
  vkImageCI.samples = static_cast<VkSampleCountFlagBits>(samples);
  vkImageCI.tiling = static_cast<VkImageTiling>(tiling);
  vkImageCI.usage = static_cast<VkImageUsageFlags>(usage);
  vkImageCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vkImageCI.initialLayout = static_cast<VkImageLayout>(initialLayout);

  VmaAllocationCreateInfo allocCI{};
  allocCI.usage = memUsage;
  allocCI.flags = allocCreateFlags;

  VkImage vkImage = VK_NULL_HANDLE;
  VkResult result = vmaCreateImage(allocator, &vkImageCI, &allocCI, &vkImage,
                                   &alloc, &allocInfo);
  assert(result == VK_SUCCESS && "VMA ERROR: failed to create image.");
  image = vk::Image(vkImage);

  // NOTE: imageViewCI subresourceRange levelCount should be equal or less than
  // the imageCI
  // https://registry.khronos.org/vulkan/specs/1.3-extensions/man/html/VkImageViewCreateInfo.html#VUID-VkImageViewCreateInfo-subresourceRange-01718
  imageView = vk::raii::ImageView(
      device,
      vk::ImageViewCreateInfo(
          vk::ImageViewCreateFlags(), image, vk::ImageViewType::e2D, format, {},
          vk::ImageSubresourceRange{aspectMask, 0, mipLevels, 0, 1}));
  assert(static_cast<VkImageView>(*imageView) != VK_NULL_HANDLE);
}

VgeuImage::VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
                     vk::Format format, const vk::Extent2D& extent,
                     vk::ImageTiling tiling, vk::ImageUsageFlags usage,
                     vk::ImageLayout initialLayout, VmaMemoryUsage memUsage,
                     VmaAllocationCreateFlags allocCreateFlags,
                     vk::ImageAspectFlags aspectMask, uint32_t mipLevels,
                     bool isCubemap)
    : allocator(allocator), format(format) {
  const uint32_t layers = isCubemap ? 6u : 1u;

  VkImageCreateInfo vkImageCI{};
  vkImageCI.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  vkImageCI.flags = isCubemap ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
  vkImageCI.imageType = VK_IMAGE_TYPE_2D;
  vkImageCI.format = static_cast<VkFormat>(format);
  vkImageCI.extent.width = extent.width;
  vkImageCI.extent.height = extent.height;
  vkImageCI.extent.depth = 1;
  vkImageCI.mipLevels = mipLevels;
  vkImageCI.arrayLayers = layers;
  vkImageCI.samples = VK_SAMPLE_COUNT_1_BIT;
  vkImageCI.tiling = static_cast<VkImageTiling>(tiling);
  vkImageCI.usage = static_cast<VkImageUsageFlags>(usage);
  vkImageCI.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  vkImageCI.initialLayout = static_cast<VkImageLayout>(initialLayout);

  VmaAllocationCreateInfo allocCI{};
  allocCI.usage = memUsage;
  allocCI.flags = allocCreateFlags;

  VkImage vkImage = VK_NULL_HANDLE;
  VkResult result = vmaCreateImage(allocator, &vkImageCI, &allocCI, &vkImage,
                                   &alloc, &allocInfo);
  assert(result == VK_SUCCESS && "VMA ERROR: failed to create cubemap image.");
  image = vk::Image(vkImage);

  auto viewType = isCubemap ? vk::ImageViewType::eCube : vk::ImageViewType::e2D;
  imageView = vk::raii::ImageView(
      device,
      vk::ImageViewCreateInfo(
          vk::ImageViewCreateFlags(), image, viewType, format, {},
          vk::ImageSubresourceRange{aspectMask, 0, mipLevels, 0, layers}));
  assert(static_cast<VkImageView>(*imageView) != VK_NULL_HANDLE);
}

VgeuImage::VgeuImage(const vk::raii::Device& device, VmaAllocator allocator,
                     vk::Format format, const vk::Extent3D& extent,
                     vk::ImageUsageFlags usage)
    : allocator(allocator), format(format) {
  const vk::ImageCreateInfo imageCI({}, vk::ImageType::e3D, format, extent, 1,
                                    1, vk::SampleCountFlagBits::e1,
                                    vk::ImageTiling::eOptimal, usage);
  const VkImageCreateInfo& vkImageCI = imageCI;
  VmaAllocationCreateInfo allocCI{};
  allocCI.usage = VMA_MEMORY_USAGE_AUTO;
  VkImage vkImage = VK_NULL_HANDLE;
  const VkResult result = vmaCreateImage(allocator, &vkImageCI, &allocCI,
                                         &vkImage, &alloc, &allocInfo);
  assert(result == VK_SUCCESS && "VMA ERROR: failed to create volume.");
  image = vk::Image(vkImage);
  imageView = vk::raii::ImageView(
      device,
      vk::ImageViewCreateInfo({}, image, vk::ImageViewType::e3D, format, {},
                              {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1}));
}

VgeuImage::~VgeuImage() {
  // std::cout << "Call: VgeuImage Destructor" << std::endl;
  vmaDestroyImage(allocator, static_cast<VkImage>(image), alloc);
}
vk::DescriptorImageInfo VgeuImage::descriptorImageInfo(
    vk::Sampler sampler, vk::ImageLayout imageLayout) {
  assert(static_cast<VkImageView>(*imageView) != VK_NULL_HANDLE);
  vk::DescriptorImageInfo descriptorImageInfo(sampler, *imageView, imageLayout);
  return descriptorImageInfo;
}
}  // namespace vgeu