import numpy as np

import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


CUDA_KERNEL_SOURCE = r"""
#define WARP_SIZE 32

__device__ __forceinline__ float warpReduceSum(float value) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return value;
}

__device__ __forceinline__ float blockReduceSum(float value) {
    __shared__ float shared[WARP_SIZE];

    int lane = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;

    value = warpReduceSum(value);

    if (lane == 0) {
        shared[warp_id] = value;
    }

    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (blockDim.x + WARP_SIZE - 1) / WARP_SIZE;

        value = (lane < num_warps) ? shared[lane] : 0.0f;
        value = warpReduceSum(value);

        if (lane == 0) {
            shared[0] = value;
        }
    }

    __syncthreads();

    return shared[0];
}

__device__ __forceinline__ float reduceSum(float value) {
    return blockReduceSum(value);
}

__global__ void layernormSharedMemKernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    extern __shared__ float sdata[];

    const float* row_input = input + (size_t)row * row_size;
    float* row_output = output + (size_t)row * row_size;

    for (int i = tid; i < row_size; i += blockDim.x) {
        sdata[i] = row_input[i];
    }

    __syncthreads();

    float local_sum = 0.0f;

    for (int i = tid; i < row_size; i += blockDim.x) {
        local_sum += sdata[i];
    }

    float sum = reduceSum(local_sum);
    float mean = sum / row_size;

    float local_var = 0.0f;

    for (int i = tid; i < row_size; i += blockDim.x) {
        float diff = sdata[i] - mean;
        local_var += diff * diff;
    }

    float variance_sum = reduceSum(local_var);
    float variance = variance_sum / row_size;

    float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < row_size; i += blockDim.x) {
        float normalized = (sdata[i] - mean) * inv_std;
        row_output[i] = normalized * gamma[i] + beta[i];
    }
}

__global__ void layernormLargeRowKernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    int n4 = row_size / 4;

    const float4* input4 = reinterpret_cast<const float4*>(
        input + (size_t)row * row_size
    );

    const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
    const float4* beta4 = reinterpret_cast<const float4*>(beta);

    float4* output4 = reinterpret_cast<float4*>(
        output + (size_t)row * row_size
    );

    float local_sum = 0.0f;

    for (int i = tid; i < n4; i += blockDim.x) {
        float4 value = input4[i];

        local_sum += value.x + value.y + value.z + value.w;
    }

    float sum = reduceSum(local_sum);
    float mean = sum / row_size;

    float local_var = 0.0f;

    for (int i = tid; i < n4; i += blockDim.x) {
        float4 value = input4[i];

        float dx = value.x - mean;
        float dy = value.y - mean;
        float dz = value.z - mean;
        float dw = value.w - mean;

        local_var += dx * dx + dy * dy + dz * dz + dw * dw;
    }

    float variance_sum = reduceSum(local_var);
    float variance = variance_sum / row_size;

    float inv_std = rsqrtf(variance + eps);

    for (int i = tid; i < n4; i += blockDim.x) {
        float4 value = input4[i];
        float4 g = gamma4[i];
        float4 b = beta4[i];

        float4 result;

        result.x = (value.x - mean) * inv_std * g.x + b.x;
        result.y = (value.y - mean) * inv_std * g.y + b.y;
        result.z = (value.z - mean) * inv_std * g.z + b.z;
        result.w = (value.w - mean) * inv_std * g.w + b.w;

        output4[i] = result;
    }
}
"""

def _get_kernels():
    global _module
    global _shared_kernel
    global _large_kernel

    if "_module" not in globals():
        _module = SourceModule(
            CUDA_KERNEL_SOURCE,
            options=["-O3"],
            no_extern_c=True
        )

        _shared_kernel = _module.get_function(
            "layernormSharedMemKernel"
        )

        _large_kernel = _module.get_function(
            "layernormLargeRowKernel"
        )

    return _shared_kernel, _large_kernel


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Выполняет Layer Normalization по строкам матрицы.

    Параметры:
        input: входные данные в формате float32.
        gamma: масштабирование для каждого признака.
        beta: смещение для каждого признака.
        row_size: количество элементов в одной строке.
        eps: малое значение для численной стабильности.

    Возвращает:
        Одномерный numpy-массив с результатом нормализации.
    """

    if not isinstance(row_size, (int, np.integer)):
        raise TypeError("row_size должен быть целым числом")

    if row_size <= 0:
        raise ValueError("row_size должен быть положительным")

    if row_size & (row_size - 1):
        raise ValueError("row_size должен быть степенью двойки")

    if not np.isfinite(eps) or eps < 0:
        raise ValueError("eps должен быть конечным неотрицательным числом")

    x = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    g = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    b = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)

    if x.size % row_size != 0:
        raise ValueError(
            "Количество элементов input должно делиться на row_size"
        )

    if g.size != row_size:
        raise ValueError("Длина gamma должна совпадать с row_size")

    if b.size != row_size:
        raise ValueError("Длина beta должна совпадать с row_size")

    if x.size == 0:
        return np.empty(0, dtype=np.float32)

    row_count = x.size // row_size

    shared_kernel, large_kernel = _get_kernels()

    d_x = cuda.mem_alloc(x.nbytes)
    d_g = cuda.mem_alloc(g.nbytes)
    d_b = cuda.mem_alloc(b.nbytes)
    d_out = cuda.mem_alloc(x.nbytes)

    try:
        cuda.memcpy_htod(d_x, x)
        cuda.memcpy_htod(d_g, g)
        cuda.memcpy_htod(d_b, b)

        if row_size <= 4096:
            threads = min(512, max(32, row_size))
            shared_bytes = row_size * np.dtype(np.float32).itemsize

            shared_kernel(
                d_x,
                d_g,
                d_b,
                d_out,
                np.int32(row_size),
                np.float32(eps),
                block=(threads, 1, 1),
                grid=(row_count, 1, 1),
                shared=shared_bytes
            )

        else:
            threads = 256

            large_kernel(
                d_x,
                d_g,
                d_b,
                d_out,
                np.int32(row_size),
                np.float32(eps),
                block=(threads, 1, 1),
                grid=(row_count, 1, 1)
            )

        output = np.empty_like(x)
        cuda.memcpy_dtoh(output, d_out)

    finally:
        d_x.free()
        d_g.free()
        d_b.free()
        d_out.free()

    return output
