//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "ElementOptimizationFunctionInnerProduct.h"

/**
 * Computes the gradient inner product for a single component of the
 * diffusion coefficient tensor. Unlike the isotropic version which uses
 * the full dot product grad(u) . grad(v), this class computes only
 * d(u)/d(x_i) * d(v)/d(x_i) for a user-specified component i.
 *
 * This is needed for anisotropic permeability inversion where only
 * one diagonal component (e.g., k_xx) is parameterized while the
 * others are fixed.
 */
class ElementOptimizationAnisotropicDiffusionInnerProduct
  : public ElementOptimizationFunctionInnerProduct
{
public:
  static InputParameters validParams();

  ElementOptimizationAnisotropicDiffusionInnerProduct(const InputParameters & parameters);

protected:
  virtual Real computeQpInnerProduct() override;

  /// Gradient of the adjoint variable at quadrature points
  const VariableGradient & _grad_adjoint;
  /// Gradient of the forward variable at quadrature points
  const VariableGradient & _grad_forward;
  /// Spatial component index (0=x, 1=y, 2=z)
  const unsigned int _component;
};
