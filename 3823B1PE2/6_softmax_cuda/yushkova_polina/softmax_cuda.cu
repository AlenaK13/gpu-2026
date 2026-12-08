#include "softmax_cuda.h"

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kBlockSize = 256;
constexpr int kWarpSize = 32;
constexpr int kWarpCount = kBlockSize / kWarpSize;

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        CheckCuda(cudaMalloc(reinterpret_cast<void**>(&data_), bytes),
                  "cudaMalloc");
    }

    ~DeviceBuffer() {
        if (data_ != nullptr) {
            cudaFree(data_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    float* Get() const {
        return data_;
    }

private:
    float* data_ = nullptr;
};

__device__ __forceinline__ float WarpReduceMax(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return value;
}

__device__ __forceinline__ float WarpReduceSum(float value) {
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ float BlockReduceMax(float value, float* warpValues) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    value = WarpReduceMax(value);
    if (lane == 0) {
        warpValues[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarpCount ? warpValues[lane] : -CUDART_INF_F;
        value = WarpReduceMax(value);
        if (lane == 0) {
            warpValues[0] = value;
        }
    }
    __syncthreads();
    const float result = warpValues[0];
    __syncthreads();
    return result;
}

__device__ float BlockReduceSum(float value, float* warpValues) {
    const int lane = threadIdx.x % kWarpSize;
    const int warp = threadIdx.x / kWarpSize;
    value = WarpReduceSum(value);
    if (lane == 0) {
        warpValues[warp] = value;
    }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarpCount ? warpValues[lane] : 0.0f;
        value = WarpReduceSum(value);
        if (lane == 0) {
            warpValues[0] = value;
        }
    }
    __syncthreads();
    const float result = warpValues[0];
    __syncthreads();
    return result;
}

__global__ void SoftmaxRowsKernel(float* data, std::size_t rowSize) {
    __shared__ float warpValues[kWarpCount];

    const std::size_t rowOffset =
        static_cast<std::size_t>(blockIdx.x) * rowSize;
    const std::size_t thread = threadIdx.x;
    float localMax = -CUDART_INF_F;

    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        localMax = fmaxf(localMax, data[rowOffset + column]);
    }
    const float rowMax = BlockReduceMax(localMax, warpValues);

    float localSum = 0.0f;
    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        const float exponent = expf(data[rowOffset + column] - rowMax);
        data[rowOffset + column] = exponent;
        localSum += exponent;
    }
    const float rowSum = BlockReduceSum(localSum, warpValues);
    const float inverseSum = 1.0f / rowSum;

    for (std::size_t column = thread; column < rowSize;
         column += blockDim.x) {
        data[rowOffset + column] *= inverseSum;
    }
}

} // namespace

std::vector<float> SoftmaxCUDA(const std::vector<float>& input, int row_count) {
    if (row_count <= 0) {
        throw std::invalid_argument("Row count must be positive");
    }
    if (input.empty()) {
        return {};
    }
    if (input.size() % static_cast<std::size_t>(row_count) != 0) {
        throw std::invalid_argument(
            "Input size must be divisible by the row count");
    }

    const std::size_t rowSize =
        input.size() / static_cast<std::size_t>(row_count);
    std::vector<float> output(input.size());
    const std::size_t bytes = input.size() * sizeof(float);
    DeviceBuffer deviceData(bytes);

    CheckCuda(cudaMemcpy(deviceData.Get(), input.data(), bytes,
                         cudaMemcpyHostToDevice),
              "cudaMemcpy host to device");

    SoftmaxRowsKernel<<<row_count, kBlockSize>>>(deviceData.Get(), rowSize);
    CheckCuda(cudaGetLastError(), "SoftmaxRowsKernel launch");
    CheckCuda(cudaMemcpy(output.data(), deviceData.Get(), bytes,
                         cudaMemcpyDeviceToHost),
              "cudaMemcpy device to host");

    return output;
}
