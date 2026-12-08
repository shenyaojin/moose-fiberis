//* This file is part of the MOOSE framework and is licensed under LGPL 2.1.
#include "Refinement.h"

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
#include <cmath>

namespace MarinerCuDSS
{
namespace
{
constexpr unsigned threads = 128;

template <typename Index>
__global__ void
residualKernel(std::size_t n,
               const Index * offsets,
               const Index * columns,
               const double * values,
               const double * rhs,
               const double * x,
               double * r,
               double * norms)
{
  __shared__ double block_max[3][threads];
  const unsigned lane = threadIdx.x;
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + lane;
  double eta = 0., abs_r = 0., abs_b = 0.;
  if (i < n)
  {
    const double b = rhs[i];
    abs_b = fabs(b);
    double residual = b, scale = abs_b;
    for (Index j = offsets[i]; j < offsets[i + 1]; ++j)
    {
      const double v = values[j], u = x[columns[j]];
      residual = fma(-v, u, residual);
      scale = fma(fabs(v), fabs(u), scale);
    }
    r[i] = residual;
    abs_r = fabs(residual);
    if (!isfinite(residual) || !isfinite(scale))
      eta = CUDART_INF;
    else if (scale > 0.)
      eta = abs_r / scale;
  }
  block_max[0][lane] = eta;
  block_max[1][lane] = abs_r;
  block_max[2][lane] = abs_b;
  __syncthreads();
  for (unsigned stride = threads / 2; stride; stride /= 2)
  {
    if (lane < stride)
      for (unsigned k = 0; k < 3; ++k)
        block_max[k][lane] = fmax(block_max[k][lane], block_max[k][lane + stride]);
    __syncthreads();
  }
  if (!lane)
    for (unsigned k = 0; k < 3; ++k)
      // Nonnegative IEEE double encodings sort in the same order as unsigned integers.
      atomicMax(reinterpret_cast<unsigned long long *>(norms + k),
                static_cast<unsigned long long>(__double_as_longlong(block_max[k][0])));
}

__global__ void
addKernel(std::size_t n, double * x, const double * correction)
{
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] += correction[i];
}
}

cudaError_t
residual(std::size_t n,
         std::size_t index_bytes,
         const void * offsets,
         const void * columns,
         const double * values,
         const double * rhs,
         const double * x,
         double * r,
         double * norms)
{
  auto error = cudaMemset(norms, 0, 3 * sizeof(double));
  if (error != cudaSuccess)
    return error;
  const auto blocks = static_cast<unsigned>((n + threads - 1) / threads);
  if (index_bytes == sizeof(std::int32_t))
    residualKernel<<<blocks, threads>>>(n,
                                        static_cast<const std::int32_t *>(offsets),
                                        static_cast<const std::int32_t *>(columns),
                                        values,
                                        rhs,
                                        x,
                                        r,
                                        norms);
  else if (index_bytes == sizeof(std::int64_t))
    residualKernel<<<blocks, threads>>>(n,
                                        static_cast<const std::int64_t *>(offsets),
                                        static_cast<const std::int64_t *>(columns),
                                        values,
                                        rhs,
                                        x,
                                        r,
                                        norms);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

cudaError_t
addCorrection(std::size_t n, double * x, const double * correction)
{
  addKernel<<<static_cast<unsigned>((n + threads - 1) / threads), threads>>>(n, x, correction);
  return cudaGetLastError();
}
}
