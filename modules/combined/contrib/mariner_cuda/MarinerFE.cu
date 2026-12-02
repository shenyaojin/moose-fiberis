//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "MarinerFE.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace MarinerFE
{
namespace
{
void
check(cudaError_t code, const char * operation)
{
  if (code != cudaSuccess)
    throw std::runtime_error(std::string("Mariner CUDA ") + operation + ": " +
                             cudaGetErrorString(code));
}

template <typename T>
class Buffer
{
public:
  ~Buffer()
  {
    if (data)
      cudaFree(data);
  }
  void reserve(std::size_t size)
  {
    if (size > capacity)
    {
      T * fresh = nullptr;
      check(cudaMalloc(&fresh, size * sizeof(T)), "allocate device buffer");
      if (data)
        cudaFree(data);
      data = fresh;
      capacity = size;
    }
  }
  T * data = nullptr;

private:
  std::size_t capacity = 0;
};

__global__ void
marinerResidual(const Element * input, Residual * out, std::size_t count, double dt, double biot)
{
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto elem = idx / (fields * nodes);
  if (elem < count)
    residualRow(input[elem], out[elem], (idx / nodes) % fields, idx % nodes, dt, biot);
}

__global__ void
marinerJacobian(const Element * input, Tangent * out, std::size_t count, double dt, double biot)
{
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto elem = idx / (fields * fields * nodes * nodes);
  if (elem < count)
    tangentEntry(input[elem],
                 out[elem],
                 (idx / (nodes * nodes * fields)) % fields,
                 (idx / (nodes * nodes)) % fields,
                 (idx / nodes) % nodes,
                 idx % nodes,
                 dt,
                 biot);
}

__global__ void
marinerLayerGradient(const GradientElement * input, double * out, std::size_t count)
{
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count)
    atomicAdd(out + input[idx].layer, gradient(input[idx]));
}

constexpr unsigned threads = 128;
unsigned
blocks(std::size_t n)
{
  return (n + threads - 1) / threads;
}
}

struct Device::Impl
{
  Buffer<Element> elements;
  Buffer<Tangent> tangent;
  Buffer<Residual> residual;
  Buffer<GradientElement> g_elements;
  Buffer<double> g;
  int device = 0;
  cudaEvent_t begin = nullptr, end = nullptr;
  FILE * profile = nullptr;
  explicit Impl(int chosen_device)
  {
    check(cudaSetDevice(chosen_device), "select PETSc CUDA device");
    check(cudaGetDevice(&device), "get CUDA device");
    const char * dir = std::getenv("MARINER_CUDA_PROFILE_DIR");
    if (!dir)
      dir = std::getenv("MARINER_OBSERVE");
    const char * rank = std::getenv("PMI_RANK");
    if (dir)
    {
      std::string file = std::string(dir) + "/mariner-kernels-rank" + (rank ? rank : "0") + ".tsv";
      profile = std::fopen(file.c_str(), "w");
      if (!profile)
        throw std::runtime_error("Cannot open Mariner CUDA profile " + file);
      std::fprintf(profile, "device\tkernel\telements\tdevice_ms\n");
      check(cudaEventCreate(&begin), "create initial timing event");
      check(cudaEventCreate(&end), "create final timing event");
    }
  }
  ~Impl()
  {
    if (begin)
      cudaEventDestroy(begin);
    if (end)
      cudaEventDestroy(end);
    if (profile)
      std::fclose(profile);
  }
  void start()
  {
    if (profile)
      check(cudaEventRecord(begin), "start kernel timing");
  }
  void finish(const char * name, std::size_t count)
  {
    check(cudaGetLastError(), name);
    if (profile)
    {
      check(cudaEventRecord(end), "stop kernel timing");
      check(cudaEventSynchronize(end), "synchronize timing event");
      float ms = 0;
      check(cudaEventElapsedTime(&ms, begin, end), "elapsed device time");
      std::fprintf(profile, "%d\t%s\t%zu\t%.9g\n", device, name, count, ms);
      std::fflush(profile);
    }
  }
};

Device::Device(int device_id) : _impl(new Impl(device_id)) {}
Device::~Device() { delete _impl; }

void
Device::assemble(const Element * elements,
                 std::size_t n,
                 Residual * residual,
                 Tangent * tangent,
                 double dt,
                 double biot)
{
  if (!n)
    return;
  auto & b = *_impl;
  b.elements.reserve(n);
  check(cudaMemcpy(b.elements.data, elements, n * sizeof(Element), cudaMemcpyHostToDevice),
        "upload FE state");
  if (residual)
  {
    b.residual.reserve(n);
    b.start();
    marinerResidual<<<blocks(n * fields * nodes), threads>>>(
        b.elements.data, b.residual.data, n, dt, biot);
    b.finish("marinerResidual", n);
    check(cudaMemcpy(residual, b.residual.data, n * sizeof(Residual), cudaMemcpyDeviceToHost),
          "read element residuals");
  }
  if (tangent)
  {
    b.tangent.reserve(n);
    b.start();
    marinerJacobian<<<blocks(n * fields * fields * nodes * nodes), threads>>>(
        b.elements.data, b.tangent.data, n, dt, biot);
    b.finish("marinerJacobian", n);
    check(cudaMemcpy(tangent, b.tangent.data, n * sizeof(Tangent), cudaMemcpyDeviceToHost),
          "read element Jacobians");
  }
}

void
Device::gradients(const GradientElement * elements,
                  std::size_t n,
                  double * sums,
                  std::size_t layers)
{
  auto & b = *_impl;
  b.g.reserve(layers);
  check(cudaMemset(b.g.data, 0, layers * sizeof(double)), "zero layer sums");
  if (n)
  {
    b.g_elements.reserve(n);
    check(cudaMemcpy(
              b.g_elements.data, elements, n * sizeof(GradientElement), cudaMemcpyHostToDevice),
          "upload gradient state");
    b.start();
    marinerLayerGradient<<<blocks(n), threads>>>(b.g_elements.data, b.g.data, n);
    b.finish("marinerLayerGradient", n);
  }
  check(cudaMemcpy(sums, b.g.data, layers * sizeof(double), cudaMemcpyDeviceToHost),
        "read layer reductions");
}
}
