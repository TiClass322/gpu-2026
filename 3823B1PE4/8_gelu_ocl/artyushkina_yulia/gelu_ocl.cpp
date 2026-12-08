#include "gelu_ocl.h"

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#include <cstddef>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* kGeluSrc = R"CLC(
__kernel void gelu_kernel(__global float* buf, ulong total) {
    const size_t base = get_global_id(0) << 2;
    if (base + 3 < total) {
        const float4 v = vload4(0, buf + base);
        const float4 arg = v * (-1.5957691216057308f - 0.0713548162726009f * v * v);
        vstore4(v / (1.0f + exp(arg)), 0, buf + base);
    } else {
        for (size_t idx = base; idx < total; ++idx) {
            const float v = buf[idx];
            const float arg = v * (-1.5957691216057308f - 0.0713548162726009f * v * v);
            buf[idx] = v / (1.0f + exp(arg));
        }
    }
}
)CLC";

inline void ok_cl(cl_int status, const char* where) {
    if (status != CL_SUCCESS) {
        throw std::runtime_error(std::string(where) + ": OpenCL error " + std::to_string(status));
    }
}

class OclGeluState {
public:
    explicit OclGeluState(int platformIndex) : platform_(platformIndex) {
        try {
            cl_uint platformCount = 0;
            ok_cl(clGetPlatformIDs(0, nullptr, &platformCount), "clGetPlatformIDs(count)");
            if (platformIndex < 0 || static_cast<cl_uint>(platformIndex) >= platformCount) {
                throw std::invalid_argument("OclGeluState: invalid platform index");
            }

            std::vector<cl_platform_id> platforms(platformCount);
            ok_cl(clGetPlatformIDs(platformCount, platforms.data(), nullptr),
                  "clGetPlatformIDs(list)");

            cl_int err = CL_SUCCESS;
            ok_cl(clGetDeviceIDs(platforms[platformIndex], CL_DEVICE_TYPE_GPU, 1, &device_, nullptr),
                  "clGetDeviceIDs");

            ctx_ = clCreateContext(nullptr, 1, &device_, nullptr, nullptr, &err);
            ok_cl(err, "clCreateContext");

            queue_ = clCreateCommandQueue(ctx_, device_, 0, &err);
            ok_cl(err, "clCreateCommandQueue");

            program_ = clCreateProgramWithSource(ctx_, 1, &kGeluSrc, nullptr, &err);
            ok_cl(err, "clCreateProgramWithSource");

            err = clBuildProgram(program_, 1, &device_, nullptr, nullptr, nullptr);
            if (err != CL_SUCCESS) {
                std::size_t logSize = 0;
                clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &logSize);
                std::string log(logSize, '\0');
                clGetProgramBuildInfo(program_, device_, CL_PROGRAM_BUILD_LOG, logSize, log.data(), nullptr);
                throw std::runtime_error("OpenCL build failed: " + log);
            }

            kernel_ = clCreateKernel(program_, "gelu_kernel", &err);
            ok_cl(err, "clCreateKernel");
        } catch (...) {
            release();
            throw;
        }
    }

    ~OclGeluState() { release(); }

    OclGeluState(const OclGeluState&) = delete;
    OclGeluState& operator=(const OclGeluState&) = delete;

    int platform() const { return platform_; }
    cl_kernel kernel() const { return kernel_; }
    cl_command_queue queue() const { return queue_; }
    cl_mem buffer() const { return buffer_; }

    void ensureBuffer(std::size_t bytes) {
        if (bytes <= bufBytes_) {
            return;
        }
        cl_int err = CL_SUCCESS;
        cl_mem fresh = clCreateBuffer(ctx_, CL_MEM_READ_WRITE, bytes, nullptr, &err);
        ok_cl(err, "clCreateBuffer");
        if (buffer_ != nullptr) {
            clReleaseMemObject(buffer_);
        }
        buffer_ = fresh;
        bufBytes_ = bytes;
    }

private:
    void release() {
        if (buffer_ != nullptr) { clReleaseMemObject(buffer_); buffer_ = nullptr; }
        if (kernel_ != nullptr) { clReleaseKernel(kernel_); kernel_ = nullptr; }
        if (program_ != nullptr) { clReleaseProgram(program_); program_ = nullptr; }
        if (queue_ != nullptr) { clReleaseCommandQueue(queue_); queue_ = nullptr; }
        if (ctx_ != nullptr) { clReleaseContext(ctx_); ctx_ = nullptr; }
    }

    int platform_ = 0;
    cl_device_id device_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_program program_ = nullptr;
    cl_kernel kernel_ = nullptr;
    cl_mem buffer_ = nullptr;
    std::size_t bufBytes_ = 0;
};

}  // namespace

std::vector<float> GeluOCL(const std::vector<float>& input, int platform) {
    if (input.empty()) {
        return {};
    }

    static thread_local std::unique_ptr<OclGeluState> state;
    if (!state || state->platform() != platform) {
        state = std::make_unique<OclGeluState>(platform);
    }

    const std::size_t n = input.size();
    const std::size_t bytes = n * sizeof(float);
    state->ensureBuffer(bytes);

    const cl_ulong total = static_cast<cl_ulong>(n);
    ok_cl(clSetKernelArg(state->kernel(), 0, sizeof(cl_mem), &state->buffer()),
          "clSetKernelArg(buf)");
    ok_cl(clSetKernelArg(state->kernel(), 1, sizeof(total), &total),
          "clSetKernelArg(total)");

    const std::size_t local = 256;
    const std::size_t groups = ((n + 3) / 4 + local - 1) / local;
    const std::size_t global = groups * local;

    auto outFuture = std::async(std::launch::async, [n] { return std::vector<float>(n); });

    ok_cl(clEnqueueWriteBuffer(state->queue(), state->buffer(), CL_FALSE, 0, bytes,
                               input.data(), 0, nullptr, nullptr),
          "clEnqueueWriteBuffer");

    try {
        ok_cl(clEnqueueNDRangeKernel(state->queue(), state->kernel(), 1, nullptr,
                                     &global, &local, 0, nullptr, nullptr),
              "clEnqueueNDRangeKernel");
        ok_cl(clFlush(state->queue()), "clFlush");

        std::vector<float> result = outFuture.get();
        ok_cl(clEnqueueReadBuffer(state->queue(), state->buffer(), CL_TRUE, 0, bytes,
                                  result.data(), 0, nullptr, nullptr),
              "clEnqueueReadBuffer");
        return result;
    } catch (...) {
        clFinish(state->queue());
        throw;
    }
}