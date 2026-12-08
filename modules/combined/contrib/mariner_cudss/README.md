# Whole-domain Mariner direct solves on CUDA

The optional PETSc plugin uses NVIDIA cuDSS for general, real double precision LU and for the forward and back substitutions. Mariner runs its finite elements and layer gradient on the devices assigned by PETSc. Twenty MPI ranks can participate in assembling one system while a one-rank PETSc Telescope communicator supplies the full matrix to two GPUs in one node. Device numbering follows CUDA_VISIBLE_DEVICES.

The gpu4 configuration uses PETSc 3.24.5, MPICH 4.3.2, CUDA 12.9 and NVIDIA cuDSS 0.8.0.10. Install cuDSS separately into a private prefix. CUDSS_ROOT should contain its include and lib directories. Build the plugin with the same MPI and PETSc environment as combined-opt.

```sh
modules/combined/contrib/mariner_cudss/build.sh "$PWD/build-cudss"
export MARINER_CUDSS_PLUGIN="$PWD/build-cudss/libmarinercudss.so"
python modules/combined/scripts/mariner_gpu_input.py forward_and_adjoint.i forward_and_adjoint.cuda.i \
  --backend cuda --linear-solver cudss-mg --factor-ranks 20
export PETSC_OPTIONS="-use_gpu_aware_mpi 0 -vec_type standard -dll_prepend $MARINER_CUDSS_PLUGIN"
```

Set the rank count to the actual physical subapplication communicator size. The converted input selects a host AIJ matrix with standard vectors for Telescope's MPI gather and scatter. The inner direct solver uses both visible GPUs for factorization and triangular solves. The adjoint solves an explicit transpose. Supplying a global CUDA vector override changes the MPI transfer path. The two-rank native regression requires exactly two visible GPUs and uses the matching mpiexec and combined-opt.

The build uses `nvcc` for the double-precision residual kernel. Set `MARINER_NVCC` to the CUDA compiler path if necessary. For compilation on a node without visible GPUs, set `MARINER_CUDA_ARCH` to the deployment compute capability, for example `120`.

Two optional input converter flags target repeated work during a transient inversion.

- `--reuse-adjoint-assembly` assembles the time and system matrices in one element traversal at each reconstructed forward state. This path requires time kernels that explicitly support reconstruction from the current solution and time step. Integrator-managed time derivatives on variable time steps keep their independent TIME assembly. Adjoint end-of-step callbacks must leave the supported time Jacobian inputs unchanged.
- `--reuse-cudss-factors` enables flexible GMRES on both physical systems. The inner solver reuses numeric factors for identical matrices. For new coefficients with the same sparsity, it tests the solution against the current matrix on the GPU and attempts at most two defect corrections. Acceptance requires both a componentwise backward error at most 128 times double precision epsilon and an infinity-norm residual at most `1e-11 * norm(rhs, inf)`. A failed test triggers numeric factorization of the current matrix. New sparsity always triggers symbolic analysis and factorization.

Set `MARINER_OBSERVE` to a writable directory to collect `cudss-reuse.tsv`. Each line gives the PETSc prefix followed by the counts of symbolic analyses, numeric factorizations, PC applications, identical matrix setups, changed-coefficient setups, accepted right-hand sides using previous factors, correction solves, and fallback factorizations. The `check_cudss.py --reuse` regression checks forward and adjoint histories and separately exercises both the accepted-reuse and fallback paths with manufactured solutions.
