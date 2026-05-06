//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "ElementOptimizationAnisotropicDiffusionInnerProduct.h"

/**
 * Same as ElementOptimizationAnisotropicDiffusionInnerProduct, but multiplies
 * the per-quadrature-point inner product by the PorousFlow mobility
 * (rho_phase / mu_phase) so the resulting parameter sensitivity matches the
 * coefficient that actually appears in PorousFlowFullySaturatedDarcyBase
 * (residual coefficient = mobility * permeability).
 *
 * Without this factor the gradient is correct in direction but off in
 * magnitude by ~rho/mu (~1e6 for water at near-surface conditions), which
 * breaks finite-difference verification and degrades line-search behavior.
 */
class PorousFlowOptimizationAnisotropicDiffusionInnerProduct
  : public ElementOptimizationAnisotropicDiffusionInnerProduct
{
public:
  static InputParameters validParams();

  PorousFlowOptimizationAnisotropicDiffusionInnerProduct(const InputParameters & parameters);

protected:
  virtual Real computeQpInnerProduct() override;

  /// Fluid phase index (single-phase fully-saturated => 0)
  const unsigned int _ph;
  /// Fluid density at quadrature points, indexed by phase
  const MaterialProperty<std::vector<Real>> & _density;
  /// Fluid viscosity at quadrature points, indexed by phase
  const MaterialProperty<std::vector<Real>> & _viscosity;
};
