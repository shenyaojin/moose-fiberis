#pragma once

#include "FEProblem.h"

/** FEProblem with an explicitly asserted, time-independent tangent matrix.
 * Intended for fixed-mesh, homogeneous small-strain elastic prescribed-DD
 * histories. Loads may depend on time; material coefficients and mesh may not.
 * This caches only the matrix. Every residual and every solution is computed
 * by MOOSE/libMesh/PETSc; no displacement field is supplied externally.
 */
class ConstantJacobianProblem : public FEProblem
{
public:
  static InputParameters validParams();
  ConstantJacobianProblem(const InputParameters & parameters);
};
