//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "MarinerElementKernel.h"
#include "MarinerElementAssembly.h"
#include "Assembly.h"
#include "MooseVariableFE.h"
#include "libmesh/elem.h"

registerMooseObject("CombinedApp", MarinerElementKernel);

InputParameters
MarinerElementKernel::validParams()
{
  auto p = Kernel::validParams();
  p.addClassDescription("Scatter Mariner's integrated element blocks into the active MOOSE tags.");
  p.addRequiredParam<UserObjectName>("assembly", "Mariner element batch.");
  p.addParam<bool>("storage", false, "Scatter the lumped pressure time contribution.");
  // The storage tangent uses reconstructed fields and dt directly, independent of u_dot.
  p.addPrivateParam<bool>("_reconstructed_time_jacobian", true);
  p.addCoupledVar("coupled_fields", "Other primary fields participating in this element equation.");
  return p;
}

MarinerElementKernel::MarinerElementKernel(const InputParameters & p)
  : Kernel(p),
    _batch(getUserObject<MarinerElementAssembly>("assembly")),
    _storage(getParam<bool>("storage"))
{
  if (_batch.field(_var.number()) >= MarinerFE::fields ||
      (_storage && _batch.field(_var.number()) != 0))
    paramError("variable", "Expected a Mariner field (pressure only for storage).");
  for (unsigned n = 0; n < coupledComponents("coupled_fields"); ++n)
    coupledValue("coupled_fields", n);
  if (_has_save_in || _has_diag_save_in)
    paramError("save_in", "Mariner batched kernels do not implement auxiliary save-in.");
}

Real
MarinerElementKernel::computeQpResidual()
{
  mooseError("Mariner element contributions must be assembled as complete blocks.");
}

void
MarinerElementKernel::computeResidual()
{
  if (!hasVectorTags())
    return;
  prepareVectorTag(_assembly, _var.number());
  const auto & r = _batch.residual(_current_elem->id());
  const unsigned row = _batch.field(_var.number());
  for (unsigned i = 0; i < MarinerFE::nodes; ++i)
    _local_re(i) += _storage ? r.storage[i] : r.spatial[row][i];
  accumulateTaggedLocalResidual();
}

void
MarinerElementKernel::computeJacobian()
{
  computeOffDiagJacobian(_var.number());
}

void
MarinerElementKernel::computeOffDiagJacobian(unsigned int jvar)
{
  const auto row = _batch.field(_var.number());
  const auto col = _batch.field(jvar);
  if (col >= MarinerFE::fields || (_storage && col != 0))
    return;
  prepareMatrixTag(_assembly, _var.number(), jvar);
  const auto & k = _batch.tangent(_current_elem->id());
  if (_storage)
    for (unsigned i = 0; i < MarinerFE::nodes; ++i)
      _local_ke(i, i) += k.storage[i];
  else
    for (unsigned i = 0; i < MarinerFE::nodes; ++i)
      for (unsigned j = 0; j < MarinerFE::nodes; ++j)
        _local_ke(i, j) += k.spatial[row][col][i][j];
  accumulateTaggedLocalMatrix();
}
