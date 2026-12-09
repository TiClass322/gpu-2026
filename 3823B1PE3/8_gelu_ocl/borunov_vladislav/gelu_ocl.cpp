#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#include <CL/cl.h>

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int kStreams = 4;
constexpr size_t kChunk = size_t(1) << 22;
constexpr size_t kChunk4 = kChunk >> 2;
constexpr size_t kSmallThreshold = size_t(1) << 20;

const char kKernelSource[] = R"CLC(
__kernel void gelu_vec4(__global float4* data, ulong off4, ulong count4) {
    const ulong i = (ulong)get_global_id(0);
    if (i >= count4) return;
    const ulong idx = off4 + i;
    const float4 x = data[idx];
    const float4 u = x * (-1.5957691216f - 0.0713548163f * x * x);
    data[idx] = native_divide(x, 1.0f + native_exp(u));
}

__kernel void gelu_tail(__global float* data, ulong start, ulong n) {
    const ulong i = start + (ulong)get_global_id(0);
    if (i >= n) return;
    const float x = data[i];
    const float u = x * (-1.5957691216f - 0.0713548163f * x * x);
    data[i] = native_divide(x, 1.0f + native_exp(u));
}
)CLC";

struct OclState {
  int platform_index = -1;
  cl_context context = nullptr;
  cl_command_queue queues[kStreams] = {};
  cl_program program = nullptr;
  cl_kernel kernels_vec4[kStreams] = {};
  cl_kernel kernel_tail = nullptr;
  cl_mem d_data = nullptr;
  cl_mem pin_in = nullptr;
  cl_mem pin_out = nullptr;
  float *h_in = nullptr;
  float *h_out = nullptr;
  size_t cap = 0;
  std::vector<cl_event> events;

  ~OclState() { ReleaseAll(); }

  void ReleaseBuffers() {
    if (queues[0]) {
      if (pin_in && h_in) {
        clEnqueueUnmapMemObject(queues[0], pin_in, h_in, 0, nullptr, nullptr);
      }
      if (pin_out && h_out) {
        clEnqueueUnmapMemObject(queues[0], pin_out, h_out, 0, nullptr, nullptr);
      }
      clFinish(queues[0]);
    }
    h_in = nullptr;
    h_out = nullptr;
    if (pin_in) {
      clReleaseMemObject(pin_in);
      pin_in = nullptr;
    }
    if (pin_out) {
      clReleaseMemObject(pin_out);
      pin_out = nullptr;
    }
    if (d_data) {
      clReleaseMemObject(d_data);
      d_data = nullptr;
    }
    cap = 0;
  }

  void ReleaseAll() {
    ReleaseBuffers();
    for (int s = 0; s < kStreams; ++s) {
      if (kernels_vec4[s]) {
        clReleaseKernel(kernels_vec4[s]);
        kernels_vec4[s] = nullptr;
      }
    }
    if (kernel_tail) {
      clReleaseKernel(kernel_tail);
      kernel_tail = nullptr;
    }
    if (program) {
      clReleaseProgram(program);
      program = nullptr;
    }
    for (int s = 0; s < kStreams; ++s) {
      if (queues[s]) {
        clReleaseCommandQueue(queues[s]);
        queues[s] = nullptr;
      }
    }
    if (context) {
      clReleaseContext(context);
      context = nullptr;
    }
    platform_index = -1;
  }

  bool Init(int platform) {
    if (context && platform_index == platform) {
      return true;
    }
    ReleaseAll();

    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS ||
        platform < 0 || static_cast<cl_uint>(platform) >= num_platforms) {
      return false;
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    if (clGetPlatformIDs(num_platforms, platforms.data(), nullptr) !=
        CL_SUCCESS) {
      return false;
    }

    cl_device_id device = nullptr;
    if (clGetDeviceIDs(platforms[platform], CL_DEVICE_TYPE_GPU, 1, &device,
                       nullptr) != CL_SUCCESS ||
        !device) {
      return false;
    }

    cl_int err = CL_SUCCESS;
    cl_context_properties props[] = {
        CL_CONTEXT_PLATFORM,
        reinterpret_cast<cl_context_properties>(platforms[platform]), 0};
    context = clCreateContext(props, 1, &device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !context) {
      ReleaseAll();
      return false;
    }

    for (int s = 0; s < kStreams; ++s) {
      queues[s] = clCreateCommandQueue(context, device, 0, &err);
      if (err != CL_SUCCESS || !queues[s]) {
        ReleaseAll();
        return false;
      }
    }

    const char *src = kKernelSource;
    const size_t src_len = sizeof(kKernelSource) - 1;
    program = clCreateProgramWithSource(context, 1, &src, &src_len, &err);
    if (err != CL_SUCCESS || !program) {
      ReleaseAll();
      return false;
    }

    err =
        clBuildProgram(program, 1, &device,
                       "-cl-std=CL1.2 -cl-fast-relaxed-math", nullptr, nullptr);
    if (err != CL_SUCCESS) {
      ReleaseAll();
      return false;
    }

    for (int s = 0; s < kStreams; ++s) {
      kernels_vec4[s] = clCreateKernel(program, "gelu_vec4", &err);
      if (err != CL_SUCCESS || !kernels_vec4[s]) {
        ReleaseAll();
        return false;
      }
    }
    kernel_tail = clCreateKernel(program, "gelu_tail", &err);
    if (err != CL_SUCCESS || !kernel_tail) {
      ReleaseAll();
      return false;
    }

    platform_index = platform;
    return true;
  }

  bool Reserve(size_t n) {
    if (n <= cap && d_data) {
      return true;
    }
    ReleaseBuffers();
    const size_t bytes = n * sizeof(float);
    cl_int err = CL_SUCCESS;
    d_data = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
    if (err != CL_SUCCESS || !d_data) {
      ReleaseBuffers();
      return false;
    }
    if (n > kSmallThreshold) {
      pin_in =
          clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                         bytes, nullptr, &err);
      if (err == CL_SUCCESS && pin_in) {
        h_in = static_cast<float *>(
            clEnqueueMapBuffer(queues[0], pin_in, CL_TRUE, CL_MAP_WRITE, 0,
                               bytes, 0, nullptr, nullptr, &err));
        if (err != CL_SUCCESS)
          h_in = nullptr;
      }
      pin_out =
          clCreateBuffer(context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                         bytes, nullptr, &err);
      if (err == CL_SUCCESS && pin_out) {
        h_out = static_cast<float *>(
            clEnqueueMapBuffer(queues[0], pin_out, CL_TRUE, CL_MAP_READ, 0,
                               bytes, 0, nullptr, nullptr, &err));
        if (err != CL_SUCCESS)
          h_out = nullptr;
      }
      const size_t chunks = ((n >> 2) + kChunk4 - 1) / kChunk4;
      if (events.size() < chunks) {
        events.resize(chunks, nullptr);
      }
    }
    cap = n;
    return true;
  }
};

} // namespace

std::vector<float> GeluOCL(const std::vector<float> &input, int platform) {
  const size_t n = input.size();
  if (n == 0) {
    return {};
  }

  static OclState s;
  if (!s.Init(platform) || !s.Reserve(n)) {
    return {};
  }

  const size_t bytes = n * sizeof(float);
  const size_t n4_total = n >> 2;
  const size_t rem = n & 3;
  const cl_ulong n_ul = static_cast<cl_ulong>(n);

  if (n <= kSmallThreshold || !s.h_in || !s.h_out) {
    clEnqueueWriteBuffer(s.queues[0], s.d_data, CL_FALSE, 0, bytes,
                         input.data(), 0, nullptr, nullptr);
    if (n4_total > 0) {
      cl_ulong off4 = 0;
      cl_ulong cnt4 = static_cast<cl_ulong>(n4_total);
      clSetKernelArg(s.kernels_vec4[0], 0, sizeof(cl_mem), &s.d_data);
      clSetKernelArg(s.kernels_vec4[0], 1, sizeof(cl_ulong), &off4);
      clSetKernelArg(s.kernels_vec4[0], 2, sizeof(cl_ulong), &cnt4);
      const size_t local = 256;
      const size_t global = (n4_total + local - 1) / local * local;
      clEnqueueNDRangeKernel(s.queues[0], s.kernels_vec4[0], 1, nullptr,
                             &global, &local, 0, nullptr, nullptr);
    }
    if (rem > 0) {
      cl_ulong tail_start = static_cast<cl_ulong>(n4_total << 2);
      clSetKernelArg(s.kernel_tail, 0, sizeof(cl_mem), &s.d_data);
      clSetKernelArg(s.kernel_tail, 1, sizeof(cl_ulong), &tail_start);
      clSetKernelArg(s.kernel_tail, 2, sizeof(cl_ulong), &n_ul);
      const size_t global = rem;
      clEnqueueNDRangeKernel(s.queues[0], s.kernel_tail, 1, nullptr, &global,
                             nullptr, 0, nullptr, nullptr);
    }
    clFlush(s.queues[0]);
    std::vector<float> output(n);
    clEnqueueReadBuffer(s.queues[0], s.d_data, CL_TRUE, 0, bytes, output.data(),
                        0, nullptr, nullptr);
    return output;
  }

  std::vector<float> output;
  std::thread alloc_thread([&output, n] { output.resize(n); });

  const size_t chunks = (n4_total + kChunk4 - 1) / kChunk4;
  if (s.events.size() < chunks) {
    s.events.resize(chunks, nullptr);
  }

  for (size_t c = 0; c < chunks; ++c) {
    const size_t off4 = c * kChunk4;
    const size_t off = off4 << 2;
    const size_t len4 = std::min(kChunk4, n4_total - off4);
    const size_t chunk_bytes = (len4 << 2) * sizeof(float);
    const int slot = static_cast<int>(c % kStreams);
    cl_command_queue q = s.queues[slot];
    cl_kernel k = s.kernels_vec4[slot];

    std::memcpy(s.h_in + off, input.data() + off, chunk_bytes);
    clEnqueueWriteBuffer(q, s.d_data, CL_FALSE, off * sizeof(float),
                         chunk_bytes, s.h_in + off, 0, nullptr, nullptr);

    const cl_ulong arg_off4 = static_cast<cl_ulong>(off4);
    const cl_ulong arg_cnt4 = static_cast<cl_ulong>(len4);
    clSetKernelArg(k, 0, sizeof(cl_mem), &s.d_data);
    clSetKernelArg(k, 1, sizeof(cl_ulong), &arg_off4);
    clSetKernelArg(k, 2, sizeof(cl_ulong), &arg_cnt4);
    const size_t local = 256;
    const size_t global = (len4 + local - 1) / local * local;
    clEnqueueNDRangeKernel(q, k, 1, nullptr, &global, &local, 0, nullptr,
                           nullptr);

    clEnqueueReadBuffer(q, s.d_data, CL_FALSE, off * sizeof(float), chunk_bytes,
                        s.h_out + off, 0, nullptr, &s.events[c]);
    clFlush(q);
  }

  cl_event tail_event = nullptr;
  const size_t tail_start = n4_total << 2;
  const size_t tail_bytes = rem * sizeof(float);
  if (rem > 0) {
    std::memcpy(s.h_in + tail_start, input.data() + tail_start, tail_bytes);
    clEnqueueWriteBuffer(s.queues[0], s.d_data, CL_FALSE,
                         tail_start * sizeof(float), tail_bytes,
                         s.h_in + tail_start, 0, nullptr, nullptr);
    const cl_ulong arg_start = static_cast<cl_ulong>(tail_start);
    clSetKernelArg(s.kernel_tail, 0, sizeof(cl_mem), &s.d_data);
    clSetKernelArg(s.kernel_tail, 1, sizeof(cl_ulong), &arg_start);
    clSetKernelArg(s.kernel_tail, 2, sizeof(cl_ulong), &n_ul);
    const size_t global = rem;
    clEnqueueNDRangeKernel(s.queues[0], s.kernel_tail, 1, nullptr, &global,
                           nullptr, 0, nullptr, nullptr);
    clEnqueueReadBuffer(s.queues[0], s.d_data, CL_FALSE,
                        tail_start * sizeof(float), tail_bytes,
                        s.h_out + tail_start, 0, nullptr, &tail_event);
    clFlush(s.queues[0]);
  }

  alloc_thread.join();

  for (size_t c = 0; c < chunks; ++c) {
    const size_t off4 = c * kChunk4;
    const size_t off = off4 << 2;
    const size_t len4 = std::min(kChunk4, n4_total - off4);
    const size_t chunk_bytes = (len4 << 2) * sizeof(float);
    clWaitForEvents(1, &s.events[c]);
    clReleaseEvent(s.events[c]);
    s.events[c] = nullptr;
    std::memcpy(output.data() + off, s.h_out + off, chunk_bytes);
  }

  if (rem > 0) {
    clWaitForEvents(1, &tail_event);
    clReleaseEvent(tail_event);
    std::memcpy(output.data() + tail_start, s.h_out + tail_start, tail_bytes);
  }

  return output;
}
