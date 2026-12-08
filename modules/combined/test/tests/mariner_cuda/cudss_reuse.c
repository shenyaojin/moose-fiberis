//* This file is part of the MOOSE framework and is licensed under LGPL 2.1.
#include <petscksp.h>

/* Update the same PC through an identical matrix, small and large coefficient
   changes, and a new sparsity pattern. Each RHS has an independent exact solution. */
static PetscErrorCode
run(void)
{
  const PetscInt n = 256;
  Mat a;
  Vec exact, rhs, computed, error;
  PC pc;
  PetscFunctionBeginUser;
  PetscCall(MatCreateSeqAIJ(PETSC_COMM_SELF, n, n, 4, NULL, &a));
  PetscCall(MatSetOption(a, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_FALSE));
  PetscCall(MatCreateVecs(a, &exact, &rhs));
  PetscCall(VecDuplicate(exact, &computed));
  PetscCall(VecDuplicate(rhs, &error));
  PetscCall(PCCreate(PETSC_COMM_SELF, &pc));
  PetscCall(PCSetOptionsPrefix(pc, "probe_"));
  PetscCall(PCSetType(pc, "marinercudss"));

  for (PetscInt step = 0; step < 5; ++step)
  {
    const PetscScalar diagonal = step <= 1 ? 4.0 : (step == 2 ? 4.000004 : 16.0);
    for (PetscInt i = 0; i < n; ++i)
    {
      PetscCall(MatSetValue(a, i, i, diagonal, INSERT_VALUES));
      if (step == 0 && i > 0)
        PetscCall(MatSetValue(a, i, i - 1, -1.0, INSERT_VALUES));
      if (step == 0 && i + 1 < n)
        PetscCall(MatSetValue(a, i, i + 1, -1.0, INSERT_VALUES));
      PetscCall(VecSetValue(exact, i, 1.0 + ((i + step) % 11) / 16.0, INSERT_VALUES));
    }
    if (step == 4)
      PetscCall(MatSetValue(a, 0, 2, 0.125, INSERT_VALUES));
    PetscCall(MatAssemblyBegin(a, MAT_FINAL_ASSEMBLY));
    PetscCall(MatAssemblyEnd(a, MAT_FINAL_ASSEMBLY));
    PetscCall(VecAssemblyBegin(exact));
    PetscCall(VecAssemblyEnd(exact));
    PetscCall(MatMult(a, exact, rhs));
    PetscCall(PCSetOperators(pc, a, a));
    PetscCall(PCSetUp(pc));
    PetscCall(PCApply(pc, rhs, computed));

    PetscReal residual, rhs_norm, solution_error, exact_norm;
    PetscCall(MatMult(a, computed, error));
    PetscCall(VecAXPY(error, -1.0, rhs));
    PetscCall(VecNorm(error, NORM_INFINITY, &residual));
    PetscCall(VecNorm(rhs, NORM_INFINITY, &rhs_norm));
    PetscCall(VecAXPY(computed, -1.0, exact));
    PetscCall(VecNorm(computed, NORM_INFINITY, &solution_error));
    PetscCall(VecNorm(exact, NORM_INFINITY, &exact_norm));
    PetscCheck(residual <= 1e-12 * rhs_norm && solution_error <= 1e-12 * exact_norm,
               PETSC_COMM_SELF,
               PETSC_ERR_PLIB,
               "Incorrect cuDSS solution at step %" PetscInt_FMT,
               step);
    PetscCall(PetscPrintf(PETSC_COMM_SELF,
                          "step %" PetscInt_FMT " residual %.4e solution %.4e\n",
                          step,
                          (double)(residual / rhs_norm),
                          (double)(solution_error / exact_norm)));
  }
  PetscCall(PCDestroy(&pc));
  PetscCall(VecDestroy(&error));
  PetscCall(VecDestroy(&computed));
  PetscCall(VecDestroy(&rhs));
  PetscCall(VecDestroy(&exact));
  PetscCall(MatDestroy(&a));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int
main(int argc, char ** argv)
{
  PetscCall(PetscInitialize(&argc, &argv, NULL, NULL));
  PetscCall(run());
  PetscCall(PetscFinalize());
  return 0;
}
