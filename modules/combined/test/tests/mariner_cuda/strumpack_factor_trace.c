/* Observe completed STRUMPACK batched LU launches inside the two physical KSP solves. */
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <limits.h>
#include <petscksp.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static _Atomic int phase;
static int mpi_rank;

static void *
next_symbol(const char * name)
{
  void * symbol = dlsym(RTLD_NEXT, name);
  if (!symbol)
  {
    fprintf(stderr, "Cannot observe %s: %s\n", name, dlerror());
    abort();
  }
  return symbol;
}

static PetscErrorCode
observe_solve(
    const char * symbol, const char * prefix, int direction, KSP ksp, Vec rhs, Vec solution)
{
  PetscErrorCode (*solve)(KSP, Vec, Vec) = next_symbol(symbol);
  const char * actual = NULL;
  PetscCall(KSPGetOptionsPrefix(ksp, &actual));
  if (!actual || strcmp(actual, prefix) != 0)
    return solve(ksp, rhs, solution);

  PetscCallMPI(MPI_Comm_rank(PetscObjectComm((PetscObject)ksp), &mpi_rank));
  int previous = atomic_exchange(&phase, direction);
  PetscErrorCode result = solve(ksp, rhs, solution);
  atomic_store(&phase, previous);
  return result;
}

PetscErrorCode
KSPSolve(KSP ksp, Vec rhs, Vec solution)
{
  return observe_solve("KSPSolve", "nl0_", 1, ksp, rhs, solution);
}

PetscErrorCode
KSPSolveTranspose(KSP ksp, Vec rhs, Vec solution)
{
  return observe_solve("KSPSolveTranspose", "adjoint_", 2, ksp, rhs, solution);
}

cudaError_t CUDARTAPI
cudaLaunchKernel(
    const void * function, dim3 grid, dim3 block, void ** args, size_t shared, cudaStream_t stream)
{
  cudaError_t (*launch)(const void *, dim3, dim3, void **, size_t, cudaStream_t) =
      next_symbol("cudaLaunchKernel");
  cudaError_t status = launch(function, grid, block, args, shared, stream);
  int direction = atomic_load(&phase);
  Dl_info library;
  if (status != cudaSuccess || !direction || !dladdr(function, &library) || !library.dli_fname ||
      !strstr(library.dli_fname, "libstrumpack.so"))
    return status;

  const char * kernel = NULL;
  if (cudaFuncGetName(&kernel, function) != cudaSuccess || !kernel ||
      !strstr(kernel, "LU_block_kernel_batched"))
    return status;

  int device;
  char busid[32], path[PATH_MAX];
  const char * directory = getenv("MARINER_STRUMPACK_TRACE");
  if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetPCIBusId(busid, sizeof(busid), device) != cudaSuccess || !directory)
    abort();
  int length = snprintf(path, sizeof(path), "%s/rank-%d.tsv", directory, mpi_rank);
  if (length < 0 || (size_t)length >= sizeof(path))
    abort();
  FILE * output = fopen(path, "a");
  if (!output)
    abort();
  fprintf(output,
          "%s\t%d\t%s\t%s\t%s\n",
          direction == 1 ? "nl0" : "adjoint",
          mpi_rank,
          busid,
          library.dli_fname,
          kernel);
  if (fclose(output) != 0)
    abort();
  return status;
}
