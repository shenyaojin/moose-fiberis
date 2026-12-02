#!/usr/bin/env bash
# Build the optional CUDA STRUMPACK adapter for the active PETSc installation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh output-directory}
: "${PETSC_DIR:?set PETSC_DIR to the active PETSc install}"
: "${PETSC_SOURCE:?set PETSC_SOURCE to the matching PETSc source checkout}"
: "${STRUMPACK_DIR:?set STRUMPACK_DIR to the CUDA-enabled installation}"
cc=${MPICC:-mpicc}
src=$PETSC_SOURCE/src/mat/impls/aij/mpi/strumpack/strumpack.c
strumlib=$STRUMPACK_DIR/lib
if [[ ! -f "$strumlib/libstrumpack.so" ]]; then strumlib=$STRUMPACK_DIR/lib64; fi
test -s "$strumlib/libstrumpack.so"
grep -Eq '^#define STRUMPACK_USE_CUDA([[:space:]]|$)' "$STRUMPACK_DIR/include/StrumpackConfig.h"
cmp <(grep -E '^#define PETSC_VERSION_(MAJOR|MINOR|SUBMINOR)[[:space:]]+' "$PETSC_SOURCE/include/petscversion.h") \
    <(grep -E '^#define PETSC_VERSION_(MAJOR|MINOR|SUBMINOR)[[:space:]]+' "$PETSC_DIR/include/petscversion.h")
mkdir -p "$out"
out=$(cd "$out" && pwd)
# PETSc 3.24.5 assigns the options prefix after this backend has already read its
# factor controls. Pass it at creation so nl0 and adjoint can choose independently.
version=$(awk '$2 == "PETSC_VERSION_MAJOR" {major=$3}
               $2 == "PETSC_VERSION_MINOR" {minor=$3}
               $2 == "PETSC_VERSION_SUBMINOR" {patch=$3}
               END {print major "." minor "." patch}' "$PETSC_DIR/include/petscversion.h")
if [[ $version == 3.24.5 ]] && ! grep -Fq 'MatSetOptionsPrefix(B, A->factorprefix)' "$src"; then
  patched="$out/strumpack-factor-prefix.c"
  patch --silent --fuzz=0 --output="$patched" "$src" "$here/petsc-3.24.5-factor-prefix.patch"
  src=$patched
fi
# The PETSc adapter uses the private MatGetInfo_External symbol. Compile its
# implementation from the same source checkout that supplied the adapter.
{
 echo '#include <petsc/private/matimpl.h>'
 awk '/^PetscErrorCode MatGetInfo_External\(/ {copy=1} copy {print} copy && /^}/ {exit}' \
   "$PETSC_SOURCE/src/mat/interface/matrix.c"
} > "$out/external-factor-info.c"
grep -q '^PetscErrorCode MatGetInfo_External' "$out/external-factor-info.c"
"$cc" -O2 -fPIC -DPETSC_HAVE_STRUMPACK=1 -I"$PETSC_DIR/include" -I"$PETSC_SOURCE/include" \
  -I"$STRUMPACK_DIR/include" -c "$src" -o "$out/strumpack.o"
"$cc" -O2 -fPIC -I"$PETSC_DIR/include" -c "$out/external-factor-info.c" -o "$out/external-factor-info.o"
"$cc" -O2 -fPIC -I"$PETSC_DIR/include" -c "$here/register.c" -o "$out/register.o"
"$cc" -shared -Wl,-z,defs -Wl,-soname,libmarinerstrumpack.so \
  "-Wl,-rpath,$strumlib" "-Wl,-rpath,$PETSC_DIR/lib" \
  "$out/register.o" "$out/strumpack.o" "$out/external-factor-info.o" \
  -L"$strumlib" -lstrumpack -L"$PETSC_DIR/lib" -lpetsc -o "$out/libmarinerstrumpack.so"
ldd "$out/libmarinerstrumpack.so" > "$out/resolved-libraries.txt"
actual=$(awk '$1 ~ /^libstrumpack\.so/ && $2 == "=>" {print $3; exit}' "$out/resolved-libraries.txt")
if [[ -z $actual || ! "$actual" -ef "$strumlib/libstrumpack.so" ]]; then
 echo "The loader selected $actual. Put $strumlib first in LD_LIBRARY_PATH." >&2
 exit 1
fi
