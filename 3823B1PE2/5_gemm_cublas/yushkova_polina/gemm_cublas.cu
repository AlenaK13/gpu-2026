#include "gemm_cublas.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void CheckCuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(error));
    }
}

void CheckCublas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(operation) +
                                 " failed with cuBLAS status " +
                                 std::to_string(static_cast<int>(status)));
    }
}

class CublasWorkspace {
public:
    CublasWorkspace() {
        CheckCuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                  "cudaStreamCreateWithFlags");
        try {
            CheckCublas(cublasCreate(&handle_), "cublasCreate");
            CheckCublas(cublasSetStream(handle_, stream_), "cublasSetStream");
        } catch (...) {
            if (handle_ != nullptr) {
                cublasDestroy(handle_);
            }
            cudaStreamDestroy(stream_);
            throw;
        }
    }

    ~CublasWorkspace() {
        if (stream_ != nullptr) {
            cudaStreamSynchronize(stream_);
        }
        if (handle_ != nullptr) {
            cublasDestroy(handle_);
        }
        if (deviceA_ != nullptr) {
            cudaFree(deviceA_);
        }
        if (deviceB_ != nullptr) {
            cudaFree(deviceB_);
        }
        if (deviceC_ != nullptr) {
            cudaFree(deviceC_);
        }
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
    }

    CublasWorkspace(const CublasWorkspace&) = delete;
    CublasWorkspace& operator=(const CublasWorkspace&) = delete;

    void EnsureCapacity(std::size_t elementCount) {
        if (elementCount <= capacity_) {
            return;
        }

        const std::size_t bytes = elementCount * sizeof(float);
        float* newA = nullptr;
        float* newB = nullptr;
        float* newC = nullptr;
        try {
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&newA), bytes),
                      "cudaMalloc A");
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&newB), bytes),
                      "cudaMalloc B");
            CheckCuda(cudaMalloc(reinterpret_cast<void**>(&newC), bytes),
                      "cudaMalloc C");
            CheckCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
        } catch (...) {
            if (newA != nullptr) cudaFree(newA);
            if (newB != nullptr) cudaFree(newB);
            if (newC != nullptr) cudaFree(newC);
            throw;
        }

        if (deviceA_ != nullptr) cudaFree(deviceA_);
        if (deviceB_ != nullptr) cudaFree(deviceB_);
        if (deviceC_ != nullptr) cudaFree(deviceC_);
        deviceA_ = newA;
        deviceB_ = newB;
        deviceC_ = newC;
        capacity_ = elementCount;
    }

    std::mutex& Mutex() {
        return mutex_;
    }

    cudaStream_t Stream() const {
        return stream_;
    }

    cublasHandle_t Handle() const {
        return handle_;
    }

    float* A() const {
        return deviceA_;
    }

    float* B() const {
        return deviceB_;
    }

    float* C() const {
        return deviceC_;
    }

private:
    cublasHandle_t handle_ = nullptr;
    cudaStream_t stream_ = nullptr;
    float* deviceA_ = nullptr;
    float* deviceB_ = nullptr;
    float* deviceC_ = nullptr;
    std::size_t capacity_ = 0;
    std::mutex mutex_;
};

CublasWorkspace& GetWorkspace() {
    static CublasWorkspace workspace;
    return workspace;
}

} // namespace

std::vector<float> GemmCUBLAS(const std::vector<float>& a,
                              const std::vector<float>& b,
                              int n) {
    if (n < 0) {
        throw std::invalid_argument("Matrix size must not be negative");
    }

    const std::size_t elementCount = static_cast<std::size_t>(n) * n;
    if (a.size() != elementCount || b.size() != elementCount) {
        throw std::invalid_argument("Input matrices must have size n * n");
    }
    if (n == 0) {
        return {};
    }

    std::vector<float> c(elementCount);
    CublasWorkspace& workspace = GetWorkspace();
    std::lock_guard<std::mutex> lock(workspace.Mutex());
    workspace.EnsureCapacity(elementCount);

    const std::size_t bytes = elementCount * sizeof(float);
    const cudaStream_t stream = workspace.Stream();
    try {
        CheckCuda(cudaMemcpyAsync(workspace.A(), a.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync A");
        CheckCuda(cudaMemcpyAsync(workspace.B(), b.data(), bytes,
                                  cudaMemcpyHostToDevice, stream),
                  "cudaMemcpyAsync B");

        const float alpha = 1.0f;
        const float beta = 0.0f;
        CheckCublas(cublasSgemm(
                        workspace.Handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                        n, n, n, &alpha,
                        workspace.B(), n, workspace.A(), n,
                        &beta, workspace.C(), n),
                    "cublasSgemm");

        CheckCuda(cudaMemcpyAsync(c.data(), workspace.C(), bytes,
                                  cudaMemcpyDeviceToHost, stream),
                  "cudaMemcpyAsync C");
        CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }

    return c;
}
