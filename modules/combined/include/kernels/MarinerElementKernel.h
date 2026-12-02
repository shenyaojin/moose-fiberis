//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "Kernel.h"
class MarinerElementAssembly;

class MarinerElementKernel : public Kernel
{
public:
  static InputParameters validParams();
  explicit MarinerElementKernel(const InputParameters &);
  void computeResidual() override;
  void computeJacobian() override;
  void computeOffDiagJacobian(unsigned int jvar) override;

protected:
  Real computeQpResidual() override;
  const MarinerElementAssembly & _batch;
  bool _storage;
};
