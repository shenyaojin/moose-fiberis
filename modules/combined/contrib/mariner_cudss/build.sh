#!/usr/bin/env bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
: "${CUDSS_ROOT:?set CUDSS_ROOT to the NVIDIA cuDSS root with include and lib}"
: "${CUDA_HOME:?set CUDA_HOME to the CUDA target root}"
: "${PETSC_DIR:?activate the PETSc deployment first}"
out=${1:?supply the directory for the PETSc plugin}
mkdir -p "$out"
nvcc=${MARINER_NVCC:-nvcc}
arch=${MARINER_CUDA_ARCH:-native}
if [[ $arch =~ ^[0-9]+$ ]]; then
  arch=sm_$arch
fi
"$nvcc" -O2 -std=c++17 -arch="$arch" -Xcompiler=-fPIC -c "$src/Refinement.cu" -o "$out/Refinement.o"
mpicxx -std=c++17 -fPIC -shared -O2 -Wall -I"$PETSC_DIR/include" -I"$CUDSS_ROOT/include" -I"$CUDA_HOME/include" \
 "$src/MarinerCuDSS.C" "$out/Refinement.o" -o "$out/libmarinercudss.so" -Wl,-z,defs \
 -L"$PETSC_DIR/lib" -Wl,-rpath,"$PETSC_DIR/lib" -lpetsc \
 -L"$CUDSS_ROOT/lib" -Wl,-rpath,"$CUDSS_ROOT/lib" -l:libcudss.so.0 \
 -L"$CUDA_HOME/lib" -Wl,-rpath,"$CUDA_HOME/lib" -lcudart
