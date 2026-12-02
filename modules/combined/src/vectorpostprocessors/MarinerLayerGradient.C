//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "MarinerLayerGradient.h"
#include "MarinerElementAssembly.h"
#include "FEProblemBase.h"
#include "MooseMesh.h"
#include "OptimizationAppTypes.h"

registerMooseObject("CombinedApp", MarinerLayerGradient);

InputParameters
MarinerLayerGradient::validParams()
{
  auto p = GeneralVectorPostprocessor::validParams();
  p.addClassDescription("Publish one component of the time-integrated Mariner layer gradient.");
  p.addRequiredParam<UserObjectName>("assembly", "Mariner element batch.");
  p.addRequiredParam<SubdomainName>("layer", "Parameter block to publish.");
  p.set<ExecFlagEnum>("execute_on") = {OptimizationAppTypes::EXEC_ADJOINT_TIMESTEP_END};
  return p;
}

MarinerLayerGradient::MarinerLayerGradient(const InputParameters & p)
  : GeneralVectorPostprocessor(p),
    _batch(getUserObject<MarinerElementAssembly>("assembly")),
    _layer(getParam<SubdomainName>("layer")),
    _value(declareVector("inner_product"))
{
}

void
MarinerLayerGradient::execute()
{
  _value.assign(1, _batch.layerGradient(_fe_problem.mesh().getSubdomainID(_layer)));
}
