//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "MarinerElementAssembly.h"

#include "FEProblemBase.h"
#include "MooseMesh.h"
#include "MooseUtils.h"
#include "NonlinearSystemBase.h"
#include "OptimizationAppTypes.h"
#include "OptimizationFunction.h"
#include "PorousFlowDictator.h"
#include "libmesh/elem.h"
#include "libmesh/quadrature.h"
#ifdef MOOSE_MARINER_CUDA
#include <petscdevice.h>
#endif

registerMooseObject("CombinedApp", MarinerElementAssembly);

InputParameters
MarinerElementAssembly::validParams()
{
  auto p = ElementUserObject::validParams();
  p.addClassDescription(
      "Batch integration for the Mariner Cartesian QUAD4, single-phase, "
      "constant-porosity, small-strain poromechanics system and its layer gradient.");
  p.addRequiredCoupledVar("pressure", "Forward pore pressure.");
  p.addRequiredCoupledVar("displacement_x", "Forward x displacement.");
  p.addRequiredCoupledVar("displacement_y", "Forward y displacement.");
  p.addRequiredCoupledVar("adjoint_pressure", "Adjoint pore pressure.");
  p.addRequiredParam<UserObjectName>("dictator", "Single-pressure PorousFlow dictator.");
  p.addRequiredParam<std::vector<SubdomainName>>("layers",
                                                 "Ordered permeability parameter blocks.");
  p.addRequiredParam<std::vector<FunctionName>>("permeability_functions",
                                                "One scalar parameter function per layer.");
  p.addRequiredRangeCheckedParam<Real>("biot_coefficient",
                                       "biot_coefficient>=0 & biot_coefficient<=1",
                                       "Biot coefficient of the effective stress kernels.");
  p.addParam<MooseEnum>(
      "backend", MooseEnum("cuda host", "cuda"), "CUDA or the host arithmetic reference.");
  p.set<ExecFlagEnum>("execute_on") = {
      EXEC_LINEAR, EXEC_NONLINEAR, OptimizationAppTypes::EXEC_ADJOINT_TIMESTEP_END};
  return p;
}

MarinerElementAssembly::MarinerElementAssembly(const InputParameters & p)
  : ElementUserObject(p),
    _cuda(getParam<MooseEnum>("backend") == "cuda"),
    _biot(getParam<Real>("biot_coefficient")),
    _pressure_fe(dynamic_cast<const MooseVariableFE<Real> &>(*getFieldVar("pressure", 0))),
    _p(coupledDofValues("pressure")),
    _ux(coupledDofValues("displacement_x")),
    _uy(coupledDofValues("displacement_y")),
    _adj(coupledDofValues("adjoint_pressure")),
    _porosity(getMaterialProperty<Real>("PorousFlow_porosity_nodal")),
    _old_porosity(getMaterialPropertyOld<Real>("PorousFlow_porosity_nodal")),
    _rho_node(getMaterialProperty<std::vector<Real>>("PorousFlow_fluid_phase_density_nodal")),
    _rho_old(getMaterialPropertyOld<std::vector<Real>>("PorousFlow_fluid_phase_density_nodal")),
    _drho_node(getMaterialProperty<std::vector<std::vector<Real>>>(
        "dPorousFlow_fluid_phase_density_nodal_dvar")),
    _rho(getMaterialProperty<std::vector<Real>>("PorousFlow_fluid_phase_density_qp")),
    _viscosity(getMaterialProperty<std::vector<Real>>("PorousFlow_viscosity_qp")),
    _drho(getMaterialProperty<std::vector<std::vector<Real>>>(
        "dPorousFlow_fluid_phase_density_qp_dvar")),
    _dviscosity(
        getMaterialProperty<std::vector<std::vector<Real>>>("dPorousFlow_viscosity_qp_dvar")),
    _perm(getMaterialProperty<RealTensorValue>("PorousFlow_permeability_qp")),
    _elastic(getMaterialProperty<RankFourTensor>("elasticity_tensor")),
    _old_strain(getMaterialPropertyOld<RankTwoTensor>("total_strain")),
    _effective_pressure(getMaterialProperty<Real>("PorousFlow_effective_fluid_pressure_qp")),
    _deffective_pressure(
        getMaterialProperty<std::vector<Real>>("dPorousFlow_effective_fluid_pressure_qp_dvar")),
    _variables{{coupled("pressure"), coupled("displacement_x"), coupled("displacement_y")}}
{
  _pressure_fe.phi();
  _pressure_fe.gradPhi();
#ifndef MOOSE_MARINER_CUDA
  if (_cuda)
    paramError("backend", "Build the combined application with MARINER_CUDA=1 to use CUDA.");
#endif
}

MarinerElementAssembly::~MarinerElementAssembly() = default;

void
MarinerElementAssembly::initialSetup()
{
  const auto & dictator = getUserObject<PorousFlowDictator>("dictator");
  if (dictator.numPhases() != 1 || dictator.numComponents() != 1 || dictator.numVariables() != 1 ||
      !dictator.isPorousFlowVariable(_pressure_fe.number()))
    paramError("dictator",
               "Expected a single fully saturated phase with pore pressure as the only PorousFlow "
               "variable.");
  _forward_system = _pressure_fe.sys().number();
  for (const auto & name : {"pressure", "displacement_x", "displacement_y", "adjoint_pressure"})
  {
    const auto & var = *getFieldVar(name, 0);
    if (var.feType().family != libMesh::LAGRANGE || var.feType().order != libMesh::FIRST)
      paramError(name, "Mariner requires scalar first-order Lagrange variables.");
  }
  const auto & blocks = getParam<std::vector<SubdomainName>>("layers");
  const auto & functions = getParam<std::vector<FunctionName>>("permeability_functions");
  if (blocks.empty() || blocks.size() != functions.size())
    paramError("layers", "Supply one permeability function for every layer.");
  for (unsigned i = 0; i < blocks.size(); ++i)
  {
    if (!_layers.emplace(_mesh.getSubdomainID(blocks[i]), i).second)
      paramError("layers", "Duplicate layer ", blocks[i]);
    const auto * fn =
        dynamic_cast<const OptimizationFunction *>(&_fe_problem.getFunction(functions[i], _tid));
    if (!fn)
      paramError("permeability_functions", "Expected an OptimizationFunction for ", functions[i]);
    _functions.push_back(fn);
  }
  _gradient.resize(blocks.size());
}

void
MarinerElementAssembly::initialize()
{
  const bool reverse =
      _fe_problem.getCurrentExecuteOnFlag() == OptimizationAppTypes::EXEC_ADJOINT_TIMESTEP_END;
  _phase = reverse
               ? Phase::Gradient
               : (_fe_problem.currentNonlinearSystem().number() == _forward_system ? Phase::Forward
                                                                                   : Phase::Skip);
  _want_jacobian = _fe_problem.currentlyComputingJacobian();
  _want_residual = _fe_problem.currentlyComputingResidual() || !_want_jacobian;
  _elements.clear();
  _gradient_elements.clear();
  _ids.clear();
}

void
MarinerElementAssembly::execute()
{
  if (_phase == Phase::Skip)
    return;
  if (_current_elem->type() != libMesh::QUAD4 || _qrule->n_points() != MarinerFE::points ||
      _coord_sys != Moose::COORD_XYZ)
    mooseError(
        "Mariner integration requires Cartesian QUAD4 elements with four quadrature points.");
  const auto & shape = _pressure_fe.phi();
  const auto & grad = _pressure_fe.gradPhi();
  if (_phase == Phase::Gradient)
  {
    auto & e = _gradient_elements.emplace_back();
    const auto pos = _layers.find(_current_elem->subdomain_id());
    if (pos == _layers.end())
      mooseError("Missing Mariner permeability layer for element ", _current_elem->id());
    e.layer = pos->second;
    for (unsigned i = 0; i < MarinerFE::nodes; ++i)
    {
      e.pressure[i] = _p[i];
      e.adjoint[i] = _adj[i];
    }
    for (unsigned q = 0; q < MarinerFE::points; ++q)
    {
      auto & v = e.q[q];
      const auto d = _functions[e.layer]->parameterGradient(_t, _q_point[q]);
      if (d.size() != 1)
        mooseError("Each Mariner permeability function must depend on one parameter.");
      v.derivative = d[0];
      v.weight_mobility = _JxW[q] * _coord[q] * _rho[q][0] / _viscosity[q][0];
      for (unsigned i = 0; i < MarinerFE::nodes; ++i)
        v.dx[i] = grad[i][q](0);
    }
    return;
  }

  _ids.push_back(_current_elem->id());
  auto & e = _elements.emplace_back();
  for (unsigned i = 0; i < MarinerFE::nodes; ++i)
  {
    e.solution[0][i] = _p[i];
    e.solution[1][i] = _ux[i];
    e.solution[2][i] = _uy[i];
    e.porosity[i] = _porosity[i];
    e.old_porosity[i] = _old_porosity[i];
    e.density[i] = _rho_node[i][0];
    e.old_density[i] = _rho_old[i][0];
    e.d_density[i] = _drho_node[i][0][0];
  }
  for (unsigned q = 0; q < MarinerFE::points; ++q)
  {
    auto & v = e.q[q];
    v.weight = _JxW[q] * _coord[q];
    for (unsigned i = 0; i < MarinerFE::nodes; ++i)
    {
      v.shape[i] = shape[i][q];
      v.dx[i] = grad[i][q](0);
      v.dy[i] = grad[i][q](1);
    }
    const auto & k = _perm[q];
    v.kxx = k(0, 0);
    v.kxy = k(0, 1);
    v.kyx = k(1, 0);
    v.kyy = k(1, 1);
    v.lambda = _elastic[q](0, 0, 1, 1);
    v.shear = _elastic[q](0, 1, 0, 1);
    v.effective_pressure = _effective_pressure[q];
    v.d_effective_pressure = _deffective_pressure[q][0];
    v.old_volume_strain = _old_strain[q].trace();
    v.density = _rho[q][0];
    v.viscosity = _viscosity[q][0];
    v.d_density = _drho[q][0][0];
    v.d_viscosity = _dviscosity[q][0][0];
  }
}

void
MarinerElementAssembly::threadJoin(const UserObject & other)
{
  const auto & o = static_cast<const MarinerElementAssembly &>(other);
  _ids.insert(_ids.end(), o._ids.begin(), o._ids.end());
  _elements.insert(_elements.end(), o._elements.begin(), o._elements.end());
  _gradient_elements.insert(
      _gradient_elements.end(), o._gradient_elements.begin(), o._gradient_elements.end());
}

#ifdef MOOSE_MARINER_CUDA
MarinerFE::Device &
MarinerElementAssembly::device()
{
  if (!_device)
  {
    PetscDeviceContext ctx;
    PetscDevice dev;
    PetscInt id;
    if (PetscDeviceContextGetCurrentContext(&ctx) || PetscDeviceContextGetDevice(ctx, &dev) ||
        PetscDeviceGetDeviceId(dev, &id))
      mooseError("Cannot determine the CUDA device chosen by PETSc.");
    _device = std::make_unique<MarinerFE::Device>(id);
  }
  return *_device;
}
#endif

void
MarinerElementAssembly::finalize()
{
  if (_phase == Phase::Skip)
    return;
  if (_phase == Phase::Gradient)
  {
    std::vector<Real> layer(_layers.size(), 0.);
#ifdef MOOSE_MARINER_CUDA
    if (_cuda)
      device().gradients(
          _gradient_elements.data(), _gradient_elements.size(), layer.data(), layer.size());
    else
#endif
      for (const auto & e : _gradient_elements)
        layer[e.layer] += MarinerFE::gradient(e);
    _communicator.sum(layer);
    auto time = _t;
    for (const auto & [t, unused] : _time_gradients)
      if (MooseUtils::relativeFuzzyEqual(t, _t))
      {
        time = t;
        break;
      }
    _time_gradients[time] = std::move(layer);
    std::fill(_gradient.begin(), _gradient.end(), 0.);
    for (const auto & entry : _time_gradients)
      for (std::size_t l = 0; l < _gradient.size(); ++l)
        _gradient[l] += entry.second[l];
    return;
  }
  _index.clear();
  for (std::size_t e = 0; e < _ids.size(); ++e)
    _index.emplace(_ids[e], e);
  _residual.resize(_want_residual ? _elements.size() : 0);
  _tangent.resize(_want_jacobian ? _elements.size() : 0);
#ifdef MOOSE_MARINER_CUDA
  if (_cuda)
  {
    device().assemble(_elements.data(),
                      _elements.size(),
                      _residual.empty() ? nullptr : _residual.data(),
                      _tangent.empty() ? nullptr : _tangent.data(),
                      _dt,
                      _biot);
    return;
  }
#endif
  for (std::size_t a = 0; a < _elements.size(); ++a)
    for (unsigned row = 0; row < MarinerFE::fields; ++row)
      for (unsigned i = 0; i < MarinerFE::nodes; ++i)
      {
        if (_want_residual)
          MarinerFE::residualRow(_elements[a], _residual[a], row, i, _dt, _biot);
        if (_want_jacobian)
          for (unsigned col = 0; col < MarinerFE::fields; ++col)
            for (unsigned j = 0; j < MarinerFE::nodes; ++j)
              MarinerFE::tangentEntry(_elements[a], _tangent[a], row, col, i, j, _dt, _biot);
      }
}

const MarinerFE::Residual &
MarinerElementAssembly::residual(dof_id_type id) const
{
  return _residual.at(_index.at(id));
}
const MarinerFE::Tangent &
MarinerElementAssembly::tangent(dof_id_type id) const
{
  return _tangent.at(_index.at(id));
}
Real
MarinerElementAssembly::layerGradient(SubdomainID id) const
{
  return _gradient.at(_layers.at(id));
}
unsigned
MarinerElementAssembly::field(unsigned int var) const
{
  const auto it = std::find(_variables.begin(), _variables.end(), var);
  return static_cast<unsigned>(it - _variables.begin());
}
