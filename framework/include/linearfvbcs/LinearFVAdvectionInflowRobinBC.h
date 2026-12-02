//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "LinearFVAdvectionDiffusionBC.h"

/** Robin data on a normal inflow for the steady, constant-velocity transport equation. */
class LinearFVAdvectionInflowRobinBC : public LinearFVAdvectionDiffusionBC
{
public:
  static InputParameters validParams();
  LinearFVAdvectionInflowRobinBC(const InputParameters & parameters);

  void initialSetup() override;
  Real computeBoundaryValue() const override;
  Real computeBoundaryNormalGradient() const override;
  Real computeBoundaryValueMatrixContribution() const override { return 0.0; }
  Real computeBoundaryValueRHSContribution() const override { return computeBoundaryValue(); }
  Real computeBoundaryGradientMatrixContribution() const override;
  Real computeBoundaryGradientRHSContribution() const override;

protected:
  /// Evaluate a datum at the face, or from the transported variable's side if requested.
  Real inflowData(const Moose::Functor<Real> & functor, const std::string & parameter) const;

  const RealVectorValue & _velocity;
  const Moose::Functor<Real> & _source_density;
  const Moose::Functor<Real> & _alpha;
  const Moose::Functor<Real> & _beta;
  const Moose::Functor<Real> & _gamma;
  const MultiMooseEnum & _interior_trace;
};
