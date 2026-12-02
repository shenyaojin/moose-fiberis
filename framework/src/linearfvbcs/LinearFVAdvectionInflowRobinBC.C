//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "LinearFVAdvectionInflowRobinBC.h"
#include "LinearFVAdvectionDiffusionFunctorRobinBC.h"
#include "FEProblemBase.h"

#include <cmath>
#include <limits>

registerMooseObject("MooseApp", LinearFVAdvectionInflowRobinBC);

InputParameters
LinearFVAdvectionInflowRobinBC::validParams()
{
  auto params = LinearFVAdvectionDiffusionBC::validParams();
  LinearFVAdvectionDiffusionFunctorRobinBC::addRobinCoefficients(params);
  params.addClassDescription("Imposes Robin data at a normal inflow for steady pure advection "
                             "using the transport equation to evaluate the normal derivative.");
  params.addRequiredParam<RealVectorValue>("velocity",
                                           "Constant velocity of the advection kernel.");
  params.addRequiredParam<MooseFunctorName>(
      "source_density", "Source in the steady transport equation, evaluated at the inflow face.");
  params.addParam<MultiMooseEnum>(
      "interior_trace",
      MultiMooseEnum("alpha beta gamma source_density"),
      "Data to evaluate from the transported variable's side at an interface. Select a datum "
      "when it is defined on both sides and has a jump across the interface.");
  return params;
}

LinearFVAdvectionInflowRobinBC::LinearFVAdvectionInflowRobinBC(const InputParameters & parameters)
  : LinearFVAdvectionDiffusionBC(parameters),
    _velocity(getParam<RealVectorValue>("velocity")),
    _source_density(getFunctor<Real>("source_density")),
    _alpha(getFunctor<Real>("alpha")),
    _beta(getFunctor<Real>("beta")),
    _gamma(getFunctor<Real>("gamma")),
    _interior_trace(getParam<MultiMooseEnum>("interior_trace"))
{
}

void
LinearFVAdvectionInflowRobinBC::initialSetup()
{
  if (_fv_problem.isTransient())
    mooseError("This inflow boundary condition requires steady pure advection.");
}

Real
LinearFVAdvectionInflowRobinBC::inflowData(const Moose::Functor<Real> & functor,
                                           const std::string & parameter) const
{
  if (_interior_trace.contains(parameter))
  {
    const bool elem_side = _current_face_type == FaceInfo::VarFaceNeighbors::ELEM;
    if (!functor.hasFaceSide(*_current_face_info, elem_side))
      paramError("interior_trace", "The ", parameter, " functor is undefined on the inflow side.");
    return functor(singleSidedFaceArg(_current_face_info), determineState());
  }
  return functor(functorFaceArg(functor, _current_face_info), determineState());
}

Real
LinearFVAdvectionInflowRobinBC::computeBoundaryNormalGradient() const
{
  mooseAssert(_current_face_type == FaceInfo::VarFaceNeighbors::ELEM ||
                  _current_face_type == FaceInfo::VarFaceNeighbors::NEIGHBOR,
              "The variable must be defined on one side of the inflow face.");
  const auto sign = _current_face_type == FaceInfo::VarFaceNeighbors::ELEM ? 1.0 : -1.0;
  const auto normal = sign * _current_face_info->normal();
  const Real normal_velocity = _velocity * normal;
  if (normal_velocity >= 0.0)
    paramError("velocity", "The velocity must point into the domain on every inflow face.");
  if ((_velocity - normal_velocity * normal).norm() >
      std::sqrt(std::numeric_limits<Real>::epsilon()) * _velocity.norm())
    paramError("velocity", "The velocity must be normal to every inflow face.");

  return inflowData(_source_density, "source_density") / normal_velocity;
}

Real
LinearFVAdvectionInflowRobinBC::computeBoundaryValue() const
{
  const Real beta = inflowData(_beta, "beta");
  if (beta == 0.0)
    paramError("beta", "The value coefficient must be nonzero on every inflow face.");
  const Real alpha = inflowData(_alpha, "alpha");
  const Real gamma = inflowData(_gamma, "gamma");
  return (gamma - alpha * computeBoundaryNormalGradient()) / beta;
}

Real
LinearFVAdvectionInflowRobinBC::computeBoundaryGradientMatrixContribution() const
{
  mooseError("This inflow boundary condition requires steady pure advection and cannot supply a "
             "diffusion flux.");
}

Real
LinearFVAdvectionInflowRobinBC::computeBoundaryGradientRHSContribution() const
{
  mooseError("This inflow boundary condition requires steady pure advection and cannot supply a "
             "diffusion flux.");
}
