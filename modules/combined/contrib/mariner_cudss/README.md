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
