# Mariner poromechanics on CUDA

The combined application can integrate the Mariner plane-strain residual, its Jacobian, and the adjoint derivative of each layer's horizontal permeability on an NVIDIA GPU. This implementation targets the two-dimensional, fully saturated, constant-porosity, small-strain problem in the `perm5layer_100_v2strain` inversion. The tests also exercise a two-layer case.

## Build

Activate the MOOSE environment with CUDA-enabled PETSc and the libMesh installation built against that PETSc. Set `LIBMESH_DIR`, `PETSC_DIR` and `WASP_DIR` for that environment. The following example targets Blackwell compute capability 12.0.

```bash
make -C modules/combined -j4 METHOD=opt MARINER_CUDA=1 \
  MARINER_NVCC="$(command -v nvcc)" MARINER_CUDA_ARCH=120
modules/combined/combined-opt --show-capabilities
```

The resulting program advertises `mariner_cuda`. Keep the application and its built shared libraries together in their build tree. Use separate checkouts for CPU and CUDA build configurations.

## Run the research input

For full-domain direct LU use `--linear-solver superlu-dist` with either element backend. This option sets GMRES and SuperLU_DIST on both physical systems and asks PETSc to form the explicit transpose before factoring the adjoint. It preserves the input's linear and nonlinear tolerances. The application reports `mariner_superlu_dist` when its loaded PETSc provides that package.

The gpu4 direct configuration uses PETSc 3.24.5 and the CUDA build of SuperLU_DIST 9.2.1. Its build adds `--download-superlu_dist` to PETSc's CUDA configuration and builds libMesh against the resulting installation. With two visible GPUs and 20 local MPI ranks, `SUPERLU_BIND_MPI_GPU=1` and `SUPERLU_MPI_PROCESS_PER_GPU=1` select alternating devices. `SUPERLU_ACC_OFFLOAD=1` enables GPU updates in the numeric factorization. In the MPI build without NVSHMEM, `SUPERLU_ACC_SOLVE=0` keeps direct triangular solves on the CPU. Device traces identify the updates that actually ran on a GPU.

The pinned SuperLU_DIST 9.2.1 GPU factorization needs the included stream-lifetime patch. Each numeric factorization creates a set of CUDA streams. Returning those streams when the factors are built prevents device memory from accumulating across the full forward and adjoint time sequence. Prepare the PETSc source archive in a fresh directory.

```bash
patch_file="$MOOSE_DIR/modules/combined/contrib/mariner_cuda/superlu_dist-9.2.1-streams.patch"
git clone https://github.com/xiaoyeli/superlu_dist.git superlu_dist
git -C superlu_dist switch --detach 39236c165c6887da09b05c0f540478378ad34d38
git -C superlu_dist apply --index "$patch_file"
tree=$(git -C superlu_dist write-tree)
git -C superlu_dist archive --format=tar.gz --prefix=superlu_dist-9.2.1/ "$tree" > superlu_dist-9.2.1.tar.gz
```

Pass `--download-superlu_dist=/absolute/path/to/superlu_dist-9.2.1.tar.gz` to the CUDA PETSc configuration. Build libMesh against that PETSc before compiling the combined application.

In a fresh copy of the benchmark, save the original physical input and convert it to the name referenced by the master. Run this from the benchmark directory using the Python environment for the built MOOSE checkout.

```bash
mv forward_and_adjoint.i forward_and_adjoint.original.i
python "$MOOSE_DIR/modules/combined/scripts/mariner_gpu_input.py" \
  forward_and_adjoint.original.i forward_and_adjoint.i --backend cuda --linear-solver asm-ilu0
```

The converter retains the mesh, material parameters, boundary conditions, time series and output settings. It replaces the six physical kernels with element assembly for the pressure and two displacement equations. It also replaces the per-layer inner products while retaining the reporter names used by the inversion driver. It accepts the original Mariner material and kernel settings. An existing output file is protected from replacement.

MOOSE supplies the quadrature data, material properties, current fields and old state. CUDA integrates Darcy flux, lumped storage, small-strain elasticity and effective-pressure coupling. MOOSE scatters the resulting element blocks into the original vector and matrix tags. The transient adjoint uses these same Jacobians and the separate time matrix. MOOSE retains the homogeneous adjoint boundary treatment, dipole sources and reverse time integration. The GPU evaluates the horizontal pressure/adjoint-gradient product with mobility and the optimization function's parameter derivative, then sums elements by layer. MPI combines layer sums across ranks.

The converter configures both the forward and adjoint systems when given `--linear-solver`. The `asm-ilu0` setting uses GMRES, overlapping ASM, and natural-order ILU(0). With CUDA, PETSc 3.24.5 computes these numeric factors and applies the triangular solves on the device. The `asm-lu` setting computes full local LU factors on the host and applies their triangular solves through cuSPARSE. Both CUDA settings use CUDA AIJ matrices. For the two-GPU inversion driver, request CUDA vectors via `PETSC_OPTIONS="-use_gpu_aware_mpi 0 -vec_type cuda -tao_gatol 1e50"`. The master optimization input uses `solve = false`, `kernel_coverage_check = false` and `skip_nl_system_check = true` in its empty `[Problem]` block. These settings leave the physical forward and adjoint solves active.

The default `--linear-solver input` retains the solver in the supplied deck. Use `--backend host` with this default to check the element implementation with the original LU/MUMPS settings. A host run with `--linear-solver asm-ilu0` or `asm-lu` uses the corresponding PETSc host factor implementation.

Set `MARINER_CUDA_PROFILE_DIR` to a fresh directory to record kernel name, local element count, CUDA device ordinal and elapsed CUDA-event milliseconds per MPI rank. With MPICH, ranks are identified by `PMI_RANK`. Each physical event record measures the kernel itself. End-to-end timings include material evaluation, transfers, assembly, solving and output.

## Tests

From the MOOSE checkout, invoke the combined TestHarness.

```bash
modules/combined/run_tests --re=mariner_cuda
```

The element tests compare all spatial and storage Jacobian entries and the log-permeability derivative with centered differences. Device tests compare GPU element results with host arithmetic. The application tests run the original equations and the converted input in new directories and compare complete forward and reverse histories and both layer gradients. To retain a diagnostic run, invoke `modules/combined/test/tests/mariner_cuda/check_app.py` with `python`, `--backend host` or `--backend cuda`, and `--work /path/to/new-directory`.

On Linux with a CUDA-enabled SuperLU_DIST and its matching toolkit, run the stream-lifetime regression on the deployed application. It checks the forward and adjoint solvers, compares the two-layer physics to the original, and pairs each stream allocation with its release in the active solver library.

```bash
python modules/combined/test/tests/mariner_cuda/check_stream_lifetime.py --work /path/to/new-stream-test
```
