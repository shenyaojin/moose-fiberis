//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#pragma once

#include "GeneralVectorPostprocessor.h"
class MarinerElementAssembly;

class MarinerLayerGradient : public GeneralVectorPostprocessor
{
public:
  static InputParameters validParams();
  explicit MarinerLayerGradient(const InputParameters &);
  void initialize() override {}
  void execute() override;

private:
  const MarinerElementAssembly & _batch;
  const SubdomainName _layer;
  VectorPostprocessorValue & _value;
};
