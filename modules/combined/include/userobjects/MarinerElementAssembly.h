//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "ElementUserObject.h"
#include "MarinerFE.h"
#include "MooseVariableFE.h"
#include "RankFourTensor.h"
#include "RankTwoTensor.h"

#include <array>
#include <map>
#include <memory>
#include <unordered_map>

class OptimizationFunction;

class MarinerElementAssembly : public ElementUserObject
{
public:
  static InputParameters validParams();
  explicit MarinerElementAssembly(const InputParameters &);
  ~MarinerElementAssembly() override;

  void initialSetup() override;
  void initialize() override;
  void execute() override;
  void threadJoin(const UserObject &) override;
  void finalize() override;

  const MarinerFE::Residual & residual(dof_id_type id) const;
  const MarinerFE::Tangent & tangent(dof_id_type id) const;
  Real layerGradient(SubdomainID id) const;
  unsigned field(unsigned var) const;

protected:
  enum class Phase
  {
    Skip,
    Forward,
    Gradient
  };
  Phase _phase = Phase::Skip;
  bool _want_residual = false, _want_jacobian = false;
  const bool _cuda;
  const Real _biot;
  const MooseVariableFE<Real> & _pressure_fe;
  const VariableValue & _p;
  const VariableValue & _ux;
  const VariableValue & _uy;
  const VariableValue & _adj;
  const MaterialProperty<Real> & _porosity;
  const MaterialProperty<Real> & _old_porosity;
  const MaterialProperty<std::vector<Real>> & _rho_node;
  const MaterialProperty<std::vector<Real>> & _rho_old;
  const MaterialProperty<std::vector<std::vector<Real>>> & _drho_node;
  const MaterialProperty<std::vector<Real>> & _rho;
  const MaterialProperty<std::vector<Real>> & _viscosity;
  const MaterialProperty<std::vector<std::vector<Real>>> & _drho;
  const MaterialProperty<std::vector<std::vector<Real>>> & _dviscosity;
  const MaterialProperty<RealTensorValue> & _perm;
  const MaterialProperty<RankFourTensor> & _elastic;
  const MaterialProperty<RankTwoTensor> & _old_strain;
  const MaterialProperty<Real> & _effective_pressure;
  const MaterialProperty<std::vector<Real>> & _deffective_pressure;
  std::array<unsigned, 3> _variables;
  unsigned _forward_system = 0;
  std::map<SubdomainID, unsigned> _layers;
  std::vector<const OptimizationFunction *> _functions;
  std::vector<dof_id_type> _ids;
  std::vector<MarinerFE::Element> _elements;
  std::vector<MarinerFE::GradientElement> _gradient_elements;
  std::unordered_map<dof_id_type, std::size_t> _index;
  std::vector<MarinerFE::Residual> _residual;
  std::vector<MarinerFE::Tangent> _tangent;
  std::map<Real, std::vector<Real>> _time_gradients;
  std::vector<Real> _gradient;
#ifdef MOOSE_MARINER_CUDA
  std::unique_ptr<MarinerFE::Device> _device;
  MarinerFE::Device & device();
#endif
};
