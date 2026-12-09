import numpy as np
import pycuda.autoinit
import pycuda.driver as cuda
from pycuda.compiler import SourceModule


_BLOCK_SIZE = 256

_KERNEL_SOURCE = r"""
extern "C" __global__ void layernorm_kernel(
    const float* __restrict__ input,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ output,
    int row_size,
    float eps)
{
    __shared__ float partial[256];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_input = input + (size_t)row * row_size;
    float* row_output = output + (size_t)row * row_size;

    float local_sum = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        local_sum += row_input[i];
    }

    partial[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }
    const float mean = partial[0] / row_size;

    float local_variance = 0.0f;
    for (int i = tid; i < row_size; i += blockDim.x) {
        const float delta = row_input[i] - mean;
        local_variance += delta * delta;
    }

    partial[tid] = local_variance;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        __syncthreads();
    }

    const float inverse_std =
        rsqrtf(partial[0] / row_size + eps);
    for (int i = tid; i < row_size; i += blockDim.x) {
        row_output[i] =
            (row_input[i] - mean) * inverse_std * gamma[i] + beta[i];
    }
}
"""

_kernel = None
_buffers = {
    "input": None,
    "output": None,
    "gamma": None,
    "beta": None,
    "element_capacity": 0,
    "parameter_capacity": 0,
}


def _get_kernel():
    global _kernel
    if _kernel is None:
        module = SourceModule(_KERNEL_SOURCE, no_extern_c=True, options=["-O3"])
        _kernel = module.get_function("layernorm_kernel")
    return _kernel


def _ensure_buffers(element_count, row_size):
    if element_count > _buffers["element_capacity"]:
        new_input = cuda.mem_alloc(element_count * np.dtype(np.float32).itemsize)
        try:
            new_output = cuda.mem_alloc(
                element_count * np.dtype(np.float32).itemsize
            )
        except Exception:
            new_input.free()
            raise

        old_input = _buffers["input"]
        old_output = _buffers["output"]
        _buffers["input"] = new_input
        _buffers["output"] = new_output
        _buffers["element_capacity"] = element_count
        if old_input is not None:
            old_input.free()
        if old_output is not None:
            old_output.free()

    if row_size > _buffers["parameter_capacity"]:
        parameter_bytes = row_size * np.dtype(np.float32).itemsize
        new_gamma = cuda.mem_alloc(parameter_bytes)
        try:
            new_beta = cuda.mem_alloc(parameter_bytes)
        except Exception:
            new_gamma.free()
            raise

        old_gamma = _buffers["gamma"]
        old_beta = _buffers["beta"]
        _buffers["gamma"] = new_gamma
        _buffers["beta"] = new_beta
        _buffers["parameter_capacity"] = row_size
        if old_gamma is not None:
            old_gamma.free()
        if old_beta is not None:
            old_beta.free()


def layernorm_pycuda(input, gamma, beta, row_size, eps=1e-5):
    """
    Apply Layer Normalization independently to every row of a flattened matrix.

    Parameters
    ----------
    input : list or numpy.ndarray
        Flattened row-major matrix.
    gamma : list or numpy.ndarray
        Scale vector with one value per feature.
    beta : list or numpy.ndarray
        Shift vector with one value per feature.
    row_size : int
        Number of features in each row.
    eps : float, optional
        Positive stability constant added to the population variance.

    Returns
    -------
    numpy.ndarray
        Flattened float32 array containing the normalized rows.
    """
    try:
        row_size = int(row_size)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("row_size must be a positive integer") from error
    if row_size <= 0:
        raise ValueError("row_size must be a positive integer")

    eps = float(eps)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError("eps must be finite and positive")

    input_array = np.ascontiguousarray(input, dtype=np.float32).reshape(-1)
    gamma_array = np.ascontiguousarray(gamma, dtype=np.float32).reshape(-1)
    beta_array = np.ascontiguousarray(beta, dtype=np.float32).reshape(-1)

    if input_array.size % row_size != 0:
        raise ValueError("input size must be divisible by row_size")
    if gamma_array.size != row_size or beta_array.size != row_size:
        raise ValueError("gamma and beta must have length row_size")
    if input_array.size == 0:
        return np.empty(0, dtype=np.float32)

    row_count = input_array.size // row_size
    if row_size > np.iinfo(np.int32).max or row_count > np.iinfo(np.uint32).max:
        raise ValueError("input dimensions exceed the supported CUDA index range")

    _ensure_buffers(input_array.size, row_size)
    cuda.memcpy_htod(_buffers["input"], input_array)
    cuda.memcpy_htod(_buffers["gamma"], gamma_array)
    cuda.memcpy_htod(_buffers["beta"], beta_array)

    _get_kernel()(
        _buffers["input"],
        _buffers["gamma"],
        _buffers["beta"],
        _buffers["output"],
        np.int32(row_size),
        np.float32(eps),
        block=(_BLOCK_SIZE, 1, 1),
        grid=(row_count, 1, 1),
    )

    output = np.empty_like(input_array)
    cuda.memcpy_dtoh(output, _buffers["output"])
    return output
