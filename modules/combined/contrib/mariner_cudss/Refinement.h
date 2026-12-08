//* This file is part of the MOOSE framework and is licensed under LGPL 2.1.
#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>

namespace MarinerCuDSS
{
// The device returns max componentwise backward error, max |residual|, and max |rhs|.
cudaError_t residual(std::size_t rows,
                     std::size_t index_bytes,
                     const void * offsets,
                     const void * columns,
                     const double * values,
                     const double * rhs,
                     const double * x,
                     double * correction_rhs,
                     double * norms);
cudaError_t addCorrection(std::size_t n, double * x, const double * correction);
}
