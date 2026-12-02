//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "PorousFlowOptimizationAnisotropicDiffusionInnerProduct.h"

registerMooseObject("PorousFlowApp", PorousFlowOptimizationAnisotropicDiffusionInnerProduct);

InputParameters
PorousFlowOptimizationAnisotropicDiffusionInnerProduct::validParams()
{
  InputParameters params = ElementOptimizationAnisotropicDiffusionInnerProduct::validParams();
  params.addClassDescription(
      "Optimization gradient inner product for an anisotropic diffusion coefficient, "
      "scaled by the PorousFlow mobility (rho/mu). Use this with "
      "PorousFlowFullySaturatedDarcyBase so the adjoint gradient matches the "
      "coefficient (mobility * permeability) actually used in the residual.");
  params.addParam<unsigned int>("fluid_phase", 0, "Fluid phase index for density/viscosity lookup.");
  return params;
}

PorousFlowOptimizationAnisotropicDiffusionInnerProduct::
    PorousFlowOptimizationAnisotropicDiffusionInnerProduct(const InputParameters & parameters)
  : ElementOptimizationAnisotropicDiffusionInnerProduct(parameters),
    _ph(getParam<unsigned int>("fluid_phase")),
    _density(getMaterialProperty<std::vector<Real>>("PorousFlow_fluid_phase_density_qp")),
    _viscosity(getMaterialProperty<std::vector<Real>>("PorousFlow_viscosity_qp"))
{
}

Real
PorousFlowOptimizationAnisotropicDiffusionInnerProduct::computeQpInnerProduct()
{
  const Real mobility = _density[_qp][_ph] / _viscosity[_qp][_ph];
  return mobility * ElementOptimizationAnisotropicDiffusionInnerProduct::computeQpInnerProduct();
}
