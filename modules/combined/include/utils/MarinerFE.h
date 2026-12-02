//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

// Mariner Q1 plane-strain, single-phase elements. The host supplies MOOSE's basis,
// material properties and old state. Device functions integrate the element blocks.
#pragma once

#include <cstddef>

#ifdef __CUDACC__
#define MARINER_HD __host__ __device__
#else
#define MARINER_HD
#endif

namespace MarinerFE
{
constexpr unsigned nodes = 4;
constexpr unsigned points = 4;
constexpr unsigned fields = 3; // pressure, displacement x, displacement y

struct PointData
{
  double weight, shape[nodes], dx[nodes], dy[nodes];
  double kxx, kxy, kyx, kyy;
  double density, viscosity, d_density, d_viscosity;
  double lambda, shear, effective_pressure, d_effective_pressure, old_volume_strain;
};

struct Element
{
  PointData q[points];
  double solution[fields][nodes];
  double porosity[nodes], old_porosity[nodes], density[nodes], old_density[nodes], d_density[nodes];
};

struct Residual
{
  double spatial[fields][nodes];
  double storage[nodes];
};

struct Tangent
{
  double spatial[fields][fields][nodes][nodes];
  double storage[nodes];
};

struct GradientPoint
{
  double weight_mobility, derivative, dx[nodes];
};

struct GradientElement
{
  unsigned layer;
  double pressure[nodes], adjoint[nodes];
  GradientPoint q[points];
};

MARINER_HD inline double
dot4(const double * a, const double * b)
{
  double sum = 0;
  for (unsigned i = 0; i < nodes; ++i)
    sum += a[i] * b[i];
  return sum;
}

MARINER_HD inline void
residualRow(const Element & e, Residual & r, unsigned row, unsigned i, double dt, double biot)
{
  double spatial = 0, storage = 0;
  for (const auto & q : e.q)
  {
    if (row == 0)
    {
      const double px = dot4(e.solution[0], q.dx), py = dot4(e.solution[0], q.dy);
      const double flux_x = q.kxx * px + q.kxy * py;
      const double flux_y = q.kyx * px + q.kyy * py;
      spatial += q.weight * q.density / q.viscosity * (q.dx[i] * flux_x + q.dy[i] * flux_y);
      storage += q.weight * q.shape[i] * (1.0 + q.old_volume_strain) *
                 (e.porosity[i] * e.density[i] - e.old_porosity[i] * e.old_density[i]) / dt;
    }
    else
    {
      const double exx = dot4(e.solution[1], q.dx), eyy = dot4(e.solution[2], q.dy);
      const double shear = q.shear * (dot4(e.solution[1], q.dy) + dot4(e.solution[2], q.dx));
      const double common = q.lambda * (exx + eyy) - biot * q.effective_pressure;
      spatial += q.weight * (row == 1 ? (common + 2 * q.shear * exx) * q.dx[i] + shear * q.dy[i]
                                      : shear * q.dx[i] + (common + 2 * q.shear * eyy) * q.dy[i]);
    }
  }
  r.spatial[row][i] = spatial;
  if (row == 0)
    r.storage[i] = storage;
}

MARINER_HD inline void
tangentEntry(const Element & e,
             Tangent & k,
             unsigned row,
             unsigned col,
             unsigned i,
             unsigned j,
             double dt,
             double biot)
{
  double value = 0, mass = 0;
  for (const auto & q : e.q)
  {
    const double test[2] = {q.dx[i], q.dy[i]};
    const double trial[2] = {q.dx[j], q.dy[j]};
    if (row == 0 && col == 0)
    {
      const double px = dot4(e.solution[0], q.dx), py = dot4(e.solution[0], q.dy);
      const double dm = (q.d_density - q.density * q.d_viscosity / q.viscosity) / q.viscosity;
      const double mob = q.density / q.viscosity;
      const double dfx =
          mob * (q.kxx * trial[0] + q.kxy * trial[1]) + dm * q.shape[j] * (q.kxx * px + q.kxy * py);
      const double dfy =
          mob * (q.kyx * trial[0] + q.kyy * trial[1]) + dm * q.shape[j] * (q.kyx * px + q.kyy * py);
      value += q.weight * (test[0] * dfx + test[1] * dfy);
      if (i == j)
        mass += q.weight * q.shape[i] * (1.0 + q.old_volume_strain) * e.porosity[i] *
                e.d_density[i] / dt;
    }
    else if (row > 0 && col == 0)
      value -= q.weight * biot * q.d_effective_pressure * q.shape[j] * test[row - 1];
    else if (row > 0 && col > 0)
    {
      const unsigned a = row - 1, b = col - 1;
      const double elastic = q.lambda * test[a] * trial[b] + q.shear * test[b] * trial[a] +
                             (a == b ? q.shear * (test[0] * trial[0] + test[1] * trial[1]) : 0);
      value += q.weight * elastic;
    }
  }
  k.spatial[row][col][i][j] = value;
  if (row == 0 && col == 0 && i == j)
    k.storage[i] = mass;
}

MARINER_HD inline double
gradient(const GradientElement & e)
{
  double sum = 0;
  for (const auto & q : e.q)
    sum -= q.weight_mobility * dot4(e.pressure, q.dx) * dot4(e.adjoint, q.dx) * q.derivative;
  return sum;
}

class Device
{
public:
  explicit Device(int device_id);
  ~Device();
  Device(const Device &) = delete;
  Device & operator=(const Device &) = delete;
  void assemble(const Element *, std::size_t, Residual *, Tangent *, double dt, double biot);
  void gradients(const GradientElement *, std::size_t, double *, std::size_t);

private:
  struct Impl;
  Impl * _impl;
};
}
#undef MARINER_HD
