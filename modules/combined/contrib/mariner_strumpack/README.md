# Distributed CUDA LU for Mariner

PETSc can use its distributed STRUMPACK LU adapter for both the forward system and the explicit adjoint transpose. The gpu4 benchmark used PETSc 3.24.5 and STRUMPACK 8.0.0 at commit `9a45f304f21e1d9c44c6fa50ac2f044ab15cf342`. Its numeric factorization performed batched LU operations on both GPUs. Confirm the backend and triangular-solve placement for each installation with PETSc and device traces.

Build STRUMPACK with the MPI wrappers used by PETSc, shared libraries, `STRUMPACK_USE_CUDA=ON`, and the compute capability of the installed GPU. On gpu4 the target architecture was `120`. The CUDA configuration used double-precision BLAS and LAPACK, ScaLAPACK, METIS and ParMETIS.

A PETSc installation already configured with a CUDA-enabled STRUMPACK can use `--linear-solver strumpack` directly. For an existing PETSc installation without this adapter, build the loadable adapter against that installation and its matching source checkout. Run these commands after activating the MPI, PETSc and CUDA environment.

```bash
export PETSC_SOURCE=/path/to/matching/petsc/source
export STRUMPACK_DIR=/path/to/cuda-strumpack
export LD_LIBRARY_PATH="$STRUMPACK_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
modules/combined/contrib/mariner_strumpack/build.sh "$PWD/build-strumpack-adapter"
plugin="$PWD/build-strumpack-adapter/libmarinerstrumpack.so"
export PETSC_OPTIONS="-use_gpu_aware_mpi 0 -vec_type cuda -dll_prepend $plugin"
python modules/combined/scripts/mariner_gpu_input.py forward_and_adjoint.i forward_and_adjoint.cuda.i \
  --backend cuda --linear-solver strumpack
```

Use the installation's `lib64` directory in the loader path when applicable. The build saves the libraries selected by the loader beside the module. [STRUMPACK source](https://github.com/pghysels/STRUMPACK/tree/9a45f304f21e1d9c44c6fa50ac2f044ab15cf342)

On Linux with two CUDA devices, run the native two-layer regression from the repository root. It compares the pressure, strain, adjoint, objective and both permeability gradients against the original MUMPS case. The test records the physical PCI address and completed STRUMPACK batched LU kernels with GPU factorization enabled for both systems, the forward system alone, the adjoint system alone and neither system. For PETSc 3.24.5 the build applies each system's options prefix before STRUMPACK reads its settings. Set `MARINER_STRUMPACK_LIBRARY` to the CUDA-enabled vendor library if the environment contains multiple STRUMPACK installations.

```bash
export MARINER_STRUMPACK_PLUGIN="$plugin"
(cd modules/combined && ./run_tests --re cuda_multigpu_strumpack)
```
