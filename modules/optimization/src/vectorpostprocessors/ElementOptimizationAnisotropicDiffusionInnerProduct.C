//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "ElementOptimizationAnisotropicDiffusionInnerProduct.h"

registerMooseObject("OptimizationApp", ElementOptimizationAnisotropicDiffusionInnerProduct);

InputParameters
ElementOptimizationAnisotropicDiffusionInnerProduct::validParams()
{
  InputParameters params = ElementOptimizationFunctionInnerProduct::validParams();
  params.addClassDescription(
      "Compute the optimization gradient for a single component of an anisotropic "
      "diffusion coefficient. Only the specified spatial component of the forward "
      "and adjoint gradients is used in the inner product, rather than the full "
      "dot product. This is required when only one diagonal entry of the "
      "permeability tensor (e.g., k_xx) is being optimized.");

  params.addRequiredCoupledVar("forward_variable", "Variable from the forward solution");
  params.addRequiredParam<unsigned int>(
      "component",
      "Spatial component for the gradient inner product (0=x, 1=y, 2=z)");
  return params;
}

ElementOptimizationAnisotropicDiffusionInnerProduct::
    ElementOptimizationAnisotropicDiffusionInnerProduct(const InputParameters & parameters)
  : ElementOptimizationFunctionInnerProduct(parameters),
    _grad_adjoint(coupledGradient("variable")),
    _grad_forward(coupledGradient("forward_variable")),
    _component(getParam<unsigned int>("component"))
{
  if (_component > 2)
    paramError("component", "Component must be 0 (x), 1 (y), or 2 (z).");
}

Real
ElementOptimizationAnisotropicDiffusionInnerProduct::computeQpInnerProduct()
{
  return -_grad_adjoint[_qp](_component) * _grad_forward[_qp](_component);
}
