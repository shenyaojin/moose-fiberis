/* Trace the CUDA stream handles belonging to a dynamically linked SuperLU_DIST. */
#define _GNU_SOURCE
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static pthread_mutex_t output_lock = PTHREAD_MUTEX_INITIALIZER;

static void
record(const char * operation, cudaStream_t stream, cudaError_t result, void * caller)
{
  Dl_info library;
  const char * directory = getenv("MARINER_STREAM_TRACE");
  if (!directory || !dladdr(caller, &library) || !library.dli_fname)
    return;

  char path[PATH_MAX];
  int length = snprintf(path, sizeof(path), "%s/streams-%ld.tsv", directory, (long)getpid());
  if (length < 0 || length >= sizeof(path))
    abort();

  pthread_mutex_lock(&output_lock);
  FILE * output = fopen(path, "a");
  if (!output)
    abort();
  fprintf(output, "%s\t%p\t%d\t%s\n", operation, (void *)stream, result, library.dli_fname);
  if (fclose(output) != 0)
    abort();
  pthread_mutex_unlock(&output_lock);
}

cudaError_t CUDARTAPI
cudaStreamCreate(cudaStream_t * stream)
{
  cudaError_t (*create)(cudaStream_t *) = dlsym(RTLD_NEXT, "cudaStreamCreate");
  if (!create)
    abort();
  cudaError_t result = create(stream);
  record("create", result == cudaSuccess ? *stream : NULL, result, __builtin_return_address(0));
  return result;
}

cudaError_t CUDARTAPI
cudaStreamDestroy(cudaStream_t stream)
{
  cudaError_t (*destroy)(cudaStream_t) = dlsym(RTLD_NEXT, "cudaStreamDestroy");
  if (!destroy)
    abort();
  cudaError_t result = destroy(stream);
  record("destroy", stream, result, __builtin_return_address(0));
  return result;
}
