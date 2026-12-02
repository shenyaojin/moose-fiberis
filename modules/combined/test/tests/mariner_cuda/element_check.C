// Validate every pressure/displacement tangent entry and the chain rule for log10(Kxx).
#include "MarinerFE.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
using namespace MarinerFE;
constexpr double dt = 0.7, biot = 0.78, bulk = 4.5, kbase = 0.82, alpha = -0.43;
using State = std::array<std::array<double, 4>, 3>;

Element
element(const State & state, double log_k)
{
  Element e{};
  for (unsigned n = 0; n < nodes; ++n)
  {
    for (unsigned row = 0; row < fields; ++row)
      e.solution[row][n] = state[row][n];
    e.porosity[n] = e.old_porosity[n] = 0.12 + 0.015 * n;
    e.density[n] = 1.7 * std::exp(state[0][n] / bulk);
    e.d_density[n] = e.density[n] / bulk;
    e.old_density[n] = 1.5 + 0.1 * n;
  }
  const int sx[nodes] = {-1, 1, 1, -1}, sy[nodes] = {-1, -1, 1, 1};
  const double gauss = 1 / std::sqrt(3.);
  for (unsigned q = 0; q < points; ++q)
  {
    auto & g = e.q[q];
    double xi = gauss * sx[q], eta = gauss * sy[q];
    g.weight = 0.25;
    for (unsigned i = 0; i < nodes; ++i)
    {
      g.shape[i] = (1 + sx[i] * xi) * (1 + sy[i] * eta) / 4;
      g.dx[i] = sx[i] * (1 + sy[i] * eta) / 2;
      g.dy[i] = sy[i] * (1 + sx[i] * xi) / 2;
    }
    g.kxx = kbase * std::pow(10., log_k);
    g.kxy = 0.03;
    g.kyx = 0.03;
    g.kyy = 0.62;
    const double p = dot4(e.solution[0], g.shape);
    g.density = 1.7 * std::exp(p / bulk);
    g.d_density = g.density / bulk;
    g.viscosity = 1.2 + 0.08 * p;
    g.d_viscosity = 0.08;
    g.lambda = 2.3;
    g.shear = 1.4;
    g.effective_pressure = p;
    g.d_effective_pressure = 1.;
    g.old_volume_strain = 0.02 * (q + 1);
  }
  return e;
}

Residual
residual(const Element & e)
{
  Residual r{};
  for (unsigned i = 0; i < nodes; ++i)
    for (unsigned row = 0; row < fields; ++row)
      residualRow(e, r, row, i, dt, biot);
  return r;
}

Tangent
tangent(const Element & e)
{
  Tangent k{};
  for (unsigned i = 0; i < nodes; ++i)
    for (unsigned j = 0; j < nodes; ++j)
      for (unsigned row = 0; row < fields; ++row)
        for (unsigned col = 0; col < fields; ++col)
          tangentEntry(e, k, row, col, i, j, dt, biot);
  return k;
}

void
near(double x, double ref, double tol)
{
  if (!std::isfinite(x) || std::abs(x - ref) > tol * (1 + std::abs(ref)))
  {
    std::cerr << x << " differs from " << ref << " (tolerance " << tol << ")\n";
    throw std::runtime_error("Mariner element verification failed");
  }
}
}

int
main()
{
  constexpr State state{
      {{{0.1, 0.8, -0.4, 0.5}}, {{0.012, 0.035, 0.023, -0.004}}, {{-0.024, 0.013, 0.052, 0.031}}}};
  constexpr double adj[nodes] = {0.4, -0.2, 0.8, 0.6}, step = 1e-6;
  const Element e = element(state, alpha);
  const auto k = tangent(e);
  for (unsigned col = 0; col < fields; ++col)
    for (unsigned j = 0; j < nodes; ++j)
    {
      auto a = state, b = state;
      a[col][j] += step;
      b[col][j] -= step;
      auto plus = residual(element(a, alpha)), minus = residual(element(b, alpha));
      for (unsigned row = 0; row < fields; ++row)
        for (unsigned i = 0; i < nodes; ++i)
        {
          near(k.spatial[row][col][i][j],
               (plus.spatial[row][i] - minus.spatial[row][i]) / (2 * step),
               2e-8);
          if (row == 0)
            near(col == 0 && i == j ? k.storage[i] : 0.,
                 (plus.storage[i] - minus.storage[i]) / (2 * step),
                 2e-8);
        }
    }
  GradientElement g{};
  for (unsigned i = 0; i < nodes; ++i)
  {
    g.pressure[i] = state[0][i];
    g.adjoint[i] = adj[i];
  }
  for (unsigned q = 0; q < points; ++q)
  {
    auto & p = g.q[q];
    p.weight_mobility = e.q[q].weight * e.q[q].density / e.q[q].viscosity;
    p.derivative = std::log(10.) * e.q[q].kxx;
    std::copy_n(e.q[q].dx, nodes, p.dx);
  }
  auto plus = residual(element(state, alpha + step)),
       minus = residual(element(state, alpha - step));
  near(gradient(g), -(dot4(adj, plus.spatial[0]) - dot4(adj, minus.spatial[0])) / (2 * step), 2e-8);
#ifdef MARINER_CHECK_DEVICE
  Device dev(0);
  const std::vector<Element> input(7, e);
  std::vector<Tangent> ks(input.size());
  std::vector<Residual> rs(input.size());
  dev.assemble(input.data(), input.size(), rs.data(), ks.data(), dt, biot);
  auto local = residual(e);
  for (unsigned n = 0; n < input.size(); ++n)
    for (unsigned i = 0; i < nodes; ++i)
    {
      near(rs[n].storage[i], local.storage[i], 1e-12);
      near(ks[n].storage[i], k.storage[i], 1e-12);
      for (unsigned row = 0; row < fields; ++row)
      {
        near(rs[n].spatial[row][i], local.spatial[row][i], 1e-12);
        for (unsigned col = 0; col < fields; ++col)
          for (unsigned j = 0; j < nodes; ++j)
            near(ks[n].spatial[row][col][i][j], k.spatial[row][col][i][j], 1e-12);
      }
    }
  std::vector<GradientElement> gs(7, g);
  for (unsigned n = 0; n < gs.size(); ++n)
    gs[n].layer = n % 3;
  double layers[4] = {};
  dev.gradients(gs.data(), gs.size(), layers, 4);
  for (unsigned l = 0; l < 4; ++l)
    near(layers[l], (l == 0 ? 3 : l < 3 ? 2 : 0) * gradient(g), 1e-12);
#endif
  return 0;
}
