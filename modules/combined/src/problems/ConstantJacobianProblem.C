#include "ConstantJacobianProblem.h"

registerMooseObject("CombinedApp", ConstantJacobianProblem);

InputParameters
ConstantJacobianProblem::validParams()
{
  InputParameters params = FEProblem::validParams();
  params.addClassDescription(
      "Cache an asserted constant Jacobian for fixed-mesh linear problems. "
      "Use only when time-dependent loads do not change the tangent stiffness. "
      "Each requested load still requires an independently converged solve.");
  return params;
}

ConstantJacobianProblem::ConstantJacobianProblem(const InputParameters & parameters)
  : FEProblem(parameters)
{
  setConstJacobian(true);
}
