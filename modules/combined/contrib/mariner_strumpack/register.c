/* Register the PETSc 3.24 STRUMPACK adapter with the active matrix package. */
#include <petscmat.h>

PETSC_INTERN PetscErrorCode MatSolverTypeRegister_STRUMPACK(void);

PETSC_EXTERN PetscErrorCode PetscDLLibraryRegister_marinerstrumpack(void)
{
  PetscFunctionBegin;
  PetscCall(MatInitializePackage());
  PetscCall(MatSolverTypeRegister_STRUMPACK());
  PetscFunctionReturn(PETSC_SUCCESS);
}
