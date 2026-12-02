//* This file is part of the MOOSE framework and is licensed under LGPL 2.1.
//* See LICENSE for details.

#include <petscksp.h>
#include <cuda_runtime_api.h>
#include <cudss.h>
#include <algorithm>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
static_assert(std::is_same_v<PetscScalar, double>, "Mariner requires real double precision");

void
check(cudaError_t rc, const char * operation)
{
  if (rc != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(rc));
}

void
check(cudssStatus_t rc, const char * operation)
{
  if (rc != CUDSS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": cuDSS status " + std::to_string(rc));
}

class PrimaryDevice
{
public:
  PrimaryDevice()
  {
    check(cudaGetDevice(&_previous), "current CUDA device");
    check(cudaSetDevice(0), "select local cuDSS matrix device");
  }
  ~PrimaryDevice() { cudaSetDevice(_previous); }

private:
  int _previous = 0;
};

template <typename T>
struct DeviceArray
{
  T * ptr = nullptr;
  void allocate(std::size_t n) { check(cudaMalloc(&ptr, n * sizeof(T)), "allocate cuDSS input"); }
  ~DeviceArray()
  {
    if (ptr)
      cudaFree(ptr);
  }
};

class Factor
{
public:
  std::vector<PetscInt> offsets, indices;
  std::vector<int> devices;
  DeviceArray<PetscInt> rows, columns;
  DeviceArray<double> values, rhs, solution;
  cudssHandle_t handle = nullptr;
  cudssConfig_t config = nullptr;
  cudssData_t data = nullptr;
  cudssMatrix_t a = nullptr, x = nullptr, b = nullptr;

  void initialize(PetscInt n, const PetscInt * row, const PetscInt * col)
  {
    const PetscInt nnz = row[n];
    offsets.assign(row, row + n + 1);
    indices.assign(col, col + nnz);
    int count;
    check(cudaGetDeviceCount(&count), "count visible CUDA devices");
    if (!count)
      throw std::runtime_error("cuDSS requires at least one visible CUDA device");
    devices.resize(count);
    std::iota(devices.begin(), devices.end(), 0);
    if (count == 1)
      check(cudssCreate(&handle), "create cuDSS");
    else
      check(cudssCreateMg(&handle, count, devices.data()), "create multi-GPU cuDSS");
    check(cudssConfigCreate(&config), "create cuDSS configuration");
    if (count > 1)
    {
      check(cudssConfigSet(config, CUDSS_CONFIG_DEVICE_COUNT, &count, sizeof(count)),
            "select device count");
      check(
          cudssConfigSet(config, CUDSS_CONFIG_DEVICE_INDICES, devices.data(), count * sizeof(int)),
          "select devices");
    }
    check(cudssDataCreate(handle, &data), "create cuDSS solver data");
    rows.allocate(n + 1);
    columns.allocate(nnz);
    values.allocate(nnz);
    rhs.allocate(n);
    solution.allocate(n);
    check(cudaMemcpy(rows.ptr, row, (n + 1) * sizeof(PetscInt), cudaMemcpyHostToDevice),
          "copy CSR rows");
    check(cudaMemcpy(columns.ptr, col, nnz * sizeof(PetscInt), cudaMemcpyHostToDevice),
          "copy CSR columns");
#if CUDSS_VERSION >= 800
    const auto index_type = sizeof(PetscInt) == 8 ? CUDSS_R_64I : CUDSS_R_32I;
    constexpr auto value_type = CUDSS_R_64F;
    check(cudssMatrixCreateCsr(&a,
                               n,
                               n,
                               nnz,
                               rows.ptr,
                               nullptr,
                               columns.ptr,
                               values.ptr,
                               index_type,
                               index_type,
                               value_type,
                               CUDSS_MTYPE_GENERAL,
                               CUDSS_MVIEW_FULL,
                               CUDSS_BASE_ZERO),
          "create general CSR matrix");
#else
    const auto index_type = sizeof(PetscInt) == 8 ? CUDA_R_64I : CUDA_R_32I;
    constexpr auto value_type = CUDA_R_64F;
    check(cudssMatrixCreateCsr(&a,
                               n,
                               n,
                               nnz,
                               rows.ptr,
                               nullptr,
                               columns.ptr,
                               values.ptr,
                               index_type,
                               value_type,
                               CUDSS_MTYPE_GENERAL,
                               CUDSS_MVIEW_FULL,
                               CUDSS_BASE_ZERO),
          "create general CSR matrix");
#endif
    check(cudssMatrixCreateDn(&b, n, 1, n, rhs.ptr, value_type, CUDSS_LAYOUT_COL_MAJOR),
          "create right-hand side");
    check(cudssMatrixCreateDn(&x, n, 1, n, solution.ptr, value_type, CUDSS_LAYOUT_COL_MAJOR),
          "create solution");
  }

  bool matches(PetscInt n, const PetscInt * row, const PetscInt * col) const
  {
    return std::size_t(n + 1) == offsets.size() && std::size_t(row[n]) == indices.size() &&
           std::equal(offsets.begin(), offsets.end(), row) &&
           std::equal(indices.begin(), indices.end(), col);
  }

  void phase(cudssPhase_t phase, const char * description)
  {
    check(cudssExecute(handle, phase, config, data, a, x, b), description);
    // INFO returns numerical errors which need not set the API error status.
    int info = 0;
    std::size_t written = 0;
    check(cudssDataGet(handle, data, CUDSS_DATA_INFO, &info, sizeof(info), &written),
          "inspect cuDSS INFO");
    if (written != sizeof(info) || info != 0)
      throw std::runtime_error(std::string(description) + ": cuDSS INFO " + std::to_string(info));
  }

  ~Factor()
  {
    if (b)
      cudssMatrixDestroy(b);
    if (x)
      cudssMatrixDestroy(x);
    if (a)
      cudssMatrixDestroy(a);
    if (data)
      cudssDataDestroy(handle, data);
    if (config)
      cudssConfigDestroy(config);
    if (handle)
      cudssDestroy(handle);
  }
};

struct CSR
{
  Mat a = nullptr;
  PetscInt n = 0;
  const PetscInt *row = nullptr, *col = nullptr;
  const PetscScalar * vals = nullptr;
  PetscBool rows_active = PETSC_FALSE;
  ~CSR()
  {
    if (vals)
      (void)MatSeqAIJRestoreArrayRead(a, &vals);
    if (rows_active)
      (void)MatRestoreRowIJ(a, 0, PETSC_FALSE, PETSC_FALSE, &n, &row, &col, &rows_active);
    (void)MatDestroy(&a);
  }
};

struct Context
{
  std::unique_ptr<Factor> factor;
  PetscInt analyses = 0, factorizations = 0, solves = 0;

  void update(const CSR & matrix)
  {
    PrimaryDevice active;
    const bool new_pattern = !factor || !factor->matches(matrix.n, matrix.row, matrix.col);
    if (new_pattern)
    {
      // Release memory before growing to a different matrix pattern.
      factor = std::make_unique<Factor>();
      factor->initialize(matrix.n, matrix.row, matrix.col);
    }
    check(cudaMemcpy(factor->values.ptr,
                     matrix.vals,
                     factor->indices.size() * sizeof(double),
                     cudaMemcpyHostToDevice),
          "copy numeric values");
    if (new_pattern)
    {
      factor->phase(CUDSS_PHASE_ANALYSIS, "symbolic analysis");
      ++analyses;
    }
    factor->phase(CUDSS_PHASE_FACTORIZATION, "numeric LU factorization");
    ++factorizations;
  }
};

PetscErrorCode
setup(PC pc)
{
  Context * context;
  Mat original;
  CSR matrix;
  PetscInt ncol;
  PetscFunctionBeginUser;
  PetscCall(PCShellGetContext(pc, &context));
  PetscCall(PCGetOperators(pc, nullptr, &original));
  PetscCall(MatConvert(original, MATSEQAIJ, MAT_INITIAL_MATRIX, &matrix.a));
  PetscCall(MatGetSize(matrix.a, &matrix.n, &ncol));
  PetscCheck(matrix.n > 0 && matrix.n == ncol,
             PETSC_COMM_SELF,
             PETSC_ERR_ARG_SIZ,
             "cuDSS requires a nonempty square matrix");
  PetscCall(MatGetRowIJ(matrix.a,
                        0,
                        PETSC_FALSE,
                        PETSC_FALSE,
                        &matrix.n,
                        &matrix.row,
                        &matrix.col,
                        &matrix.rows_active));
  PetscCheck(matrix.rows_active, PETSC_COMM_SELF, PETSC_ERR_SUP, "cuDSS requires CSR storage");
  PetscCall(MatSeqAIJGetArrayRead(matrix.a, &matrix.vals));
  PetscCallCXX((
      [&]()
      {
        try
        {
          context->update(matrix);
        }
        catch (...)
        {
          context->factor.reset();
          throw;
        }
      })());
  PetscFunctionReturn(PETSC_SUCCESS);
}

struct VectorAccess
{
  Vec b, x;
  const PetscScalar * in = nullptr;
  PetscScalar * out = nullptr;
  ~VectorAccess()
  {
    if (out)
      (void)VecRestoreArrayWriteAndMemType(x, &out);
    if (in)
      (void)VecRestoreArrayReadAndMemType(b, &in);
  }
};

PetscErrorCode
solve(PC pc, Vec b, Vec x)
{
  Context * context;
  VectorAccess v{b, x};
  PetscMemType in_type, out_type;
  PetscFunctionBeginUser;
  PetscCall(PCShellGetContext(pc, &context));
  PetscCheck(context->factor && context->factorizations,
             PETSC_COMM_SELF,
             PETSC_ERR_ARG_WRONGSTATE,
             "cuDSS factors are missing");
  PetscCall(VecGetArrayReadAndMemType(b, &v.in, &in_type));
  PetscCall(VecGetArrayWriteAndMemType(x, &v.out, &out_type));
  PetscCallCXX((
      [&]()
      {
        PrimaryDevice active;
        auto & f = *context->factor;
        const std::size_t bytes = (f.offsets.size() - 1) * sizeof(double);
        check(cudaMemcpy(f.rhs.ptr, v.in, bytes, cudaMemcpyDefault), "copy right-hand side");
        f.phase(CUDSS_PHASE_SOLVE, "forward and backward triangular solves");
        check(cudaMemcpy(v.out, f.solution.ptr, bytes, cudaMemcpyDefault), "copy solution");
        ++context->solves;
      })());
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode
view(PC pc, PetscViewer viewer)
{
  Context * context;
  PetscBool ascii;
  PetscFunctionBeginUser;
  PetscCall(PCShellGetContext(pc, &context));
  PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &ascii));
  if (ascii)
    PetscCall(PetscViewerASCIIPrintf(viewer,
                                     "cuDSS general double LU: %zu device(s), %" PetscInt_FMT
                                     " analyses, %" PetscInt_FMT " numeric factors, %" PetscInt_FMT
                                     " solves\n",
                                     context->factor ? context->factor->devices.size() : 0,
                                     context->analyses,
                                     context->factorizations,
                                     context->solves));
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode
destroy(PC pc)
{
  Context * context;
  PetscFunctionBeginUser;
  PetscCall(PCShellGetContext(pc, &context));
  delete context;
  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode
create(PC pc)
{
  PetscMPIInt size;
  Context * context = nullptr;
  PetscFunctionBeginUser;
  PetscCallMPI(MPI_Comm_size(PetscObjectComm((PetscObject)pc), &size));
  PetscCheck(size == 1,
             PetscObjectComm((PetscObject)pc),
             PETSC_ERR_SUP,
             "cuDSS expects an assembled matrix on one MPI rank. Use PCTELESCOPE to gather a "
             "distributed matrix.");
  PetscCall(PCSetType(pc, PCSHELL));
  PetscCallCXX(context = new Context);
  PetscCall(PCShellSetContext(pc, context));
  PetscCall(PCShellSetDestroy(pc, destroy));
  PetscCall(PCShellSetName(pc, "Mariner cuDSS multi-GPU direct LU"));
  PetscCall(PCShellSetSetUp(pc, setup));
  PetscCall(PCShellSetApply(pc, solve));
  PetscCall(PCShellSetView(pc, view));
  PetscFunctionReturn(PETSC_SUCCESS);
}
}

PETSC_EXTERN PetscErrorCode
PetscDLLibraryRegister_marinercudss(void)
{
  PetscFunctionBeginUser;
  PetscCall(PCRegister("marinercudss", create));
  PetscFunctionReturn(PETSC_SUCCESS);
}
