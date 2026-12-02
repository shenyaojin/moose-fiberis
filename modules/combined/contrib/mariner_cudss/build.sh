#!/usr/bin/env bash
set -eu
src=$(cd "$(dirname "$0")" && pwd)
: "${CUDSS_ROOT:?set CUDSS_ROOT to the NVIDIA cuDSS root with include and lib}"
: "${CUDA_HOME:?set CUDA_HOME to the CUDA target root}"
: "${PETSC_DIR:?activate the PETSc deployment first}"
out=${1:?supply the directory for the PETSc plugin}
mkdir -p "$out"
mpicxx -std=c++17 -fPIC -shared -O2 -Wall -I"$PETSC_DIR/include" -I"$CUDSS_ROOT/include" -I"$CUDA_HOME/include" \
 "$src/MarinerCuDSS.C" -o "$out/libmarinercudss.so" -Wl,-z,defs \
 -L"$PETSC_DIR/lib" -Wl,-rpath,"$PETSC_DIR/lib" -lpetsc \
 -L"$CUDSS_ROOT/lib" -Wl,-rpath,"$CUDSS_ROOT/lib" -l:libcudss.so.0 \
 -L"$CUDA_HOME/lib" -Wl,-rpath,"$CUDA_HOME/lib" -lcudart
