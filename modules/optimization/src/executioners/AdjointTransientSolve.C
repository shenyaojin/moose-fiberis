//* This file is part of the MOOSE framework
//* https://mooseframework.inl.gov
//*
//* All rights reserved, see COPYRIGHT for full restrictions
//* https://github.com/idaholab/moose/blob/master/COPYRIGHT
//*
//* Licensed under LGPL 2.1, please see LICENSE for details
//* https://www.gnu.org/licenses/lgpl-2.1.html

#include "AdjointTransientSolve.h"

#include "FEProblemBase.h"
#include "NonlinearSystemBase.h"
#include "MooseUtils.h"
#include "ConstraintWarehouse.h"
#include "DGKernelBase.h"
#include "DiracKernelBase.h"
#include "HDGKernel.h"
#include "IntegratedBCBase.h"
#include "InterfaceKernelBase.h"
#include "KernelBase.h"
#include "NodalBCBase.h"
#include "NodalKernelBase.h"
#include "ScalarKernelBase.h"

#include "libmesh/sparse_matrix.h"
#include "libmesh/numeric_vector.h"

#include <algorithm>

using namespace libMesh;

namespace
{
bool
canAssembleTimeTogether(FEProblemBase & problem, NonlinearSystemBase & sys, TagID tag)
{
  // An adjoint RHS evaluation refreshes integrator-managed u_dot and its derivative.
  // Only explicitly supported elements can supply the later TIME matrix before that refresh.
  const auto active = [tag](const auto & warehouse) -> const auto &
  { return warehouse.getMatrixTagObjectWarehouse(tag, 0).getActiveObjects(); };
  const auto & elements = active(sys.getKernelWarehouse());
  if (elements.empty() || !std::all_of(elements.begin(),
                                       elements.end(),
                                       [](const auto & k)
                                       {
                                         const auto * supported = k->template queryParam<bool>(
                                             "_reconstructed_time_jacobian");
                                         return supported && *supported &&
                                                !k->template getParam<bool>("use_displaced_mesh");
                                       }))
    return false;

  // These standard nodal BCs contribute a unit diagonal. Other time-tagged contributors
  // keep their original assembly point unless their behavior is explicitly supported.
  for (const auto & bc : active(sys.getNodalBCWarehouse()))
    if (bc->type() != "DirichletBC" && bc->type() != "FunctionDirichletBC")
      return false;
#ifdef MOOSE_KOKKOS_ENABLED
  if (!active(sys.getKokkosKernelWarehouse()).empty() ||
      !active(sys.getKokkosNodalKernelWarehouse()).empty() ||
      !active(sys.getKokkosNodalBCWarehouse()).empty() ||
      !active(sys.getKokkosIntegratedBCWarehouse()).empty())
    return false;
#endif
  return !problem.haveFV() && !problem.hasMortarCoupling() &&
         !sys.getConstraintWarehouse().hasActiveObjects() &&
         active(sys.getDGKernelWarehouse()).empty() &&
         active(sys.getDiracKernelWarehouse()).empty() &&
         active(sys.getHDGKernelWarehouse()).empty() &&
         active(sys.getIntegratedBCWarehouse()).empty() &&
         active(sys.getInterfaceKernelWarehouse()).empty() &&
         active(sys.getNodalKernelWarehouse()).empty() &&
         active(sys.getScalarKernelWarehouse()).empty();
}
}

InputParameters
AdjointTransientSolve::validParams()
{
  InputParameters params = AdjointSolve::validParams();
  params.addParam<bool>("assemble_adjoint_time_with_system",
                        false,
                        "Allow supported time kernels to assemble TIME and SYSTEM together at each "
                        "reconstructed forward state. "
                        "Use when adjoint end-of-step objects leave all inputs to the forward time "
                        "Jacobian unchanged.");
  return params;
}

AdjointTransientSolve::AdjointTransientSolve(Executioner & ex)
  : AdjointSolve(ex),
    Restartable(this, "Executioners"),
    _joint_time_matrix(getParam<bool>("assemble_adjoint_time_with_system")
                           ? &_nl_adjoint.system().add_matrix("transient_adjoint_time_jacobian")
                           : nullptr),
    _old_time_residual(_nl_adjoint.getResidualTimeVector()),
    _forward_solutions(declareRecoverableData<std::vector<std::string>>("forward_solutions"))
{
}

bool
AdjointTransientSolve::solve()
{
  bool converged = AdjointSolve::solve();

  // Gather the contribution of this timestep to add to the next solve's source
  if (converged)
    evaluateTimeResidual(_nl_adjoint.solution(), _old_time_residual);

  return converged;
}

void
AdjointTransientSolve::insertForwardSolution(int tstep)
{
  // Time step should not be negative
  if (tstep < 0)
    mooseError("Negative time step occurred.");
  auto t_step = cast_int<std::size_t>(tstep); // Avoid compiler warnings
  // Should not be inserting a time greater the last one inserted
  if (t_step > _forward_solutions.size())
    mooseError("Trying to insert a solution at a time-step greater than one past the  previously "
               "inserted time step. Previous time step = ",
               (int)_forward_solutions.size() - 1,
               ", inserted time step = ",
               t_step,
               ".");

  // Add vector name to member variable if this time has not occurred
  if (t_step == _forward_solutions.size())
    _forward_solutions.push_back(getForwardSolutionName(tstep));

  // Get/add vector from/to adjoint system
  auto & solution = _nl_adjoint.addVector(_forward_solutions[t_step], false, PARALLEL);

  // Set the vector to the inserted solution
  solution = _nl_forward.solution();
}

void
AdjointTransientSolve::setForwardSolution(int tstep)
{
  // Make sure the time step was saved
  if (tstep < 0 || tstep >= cast_int<int>(_forward_solutions.size()))
    mooseError("Could not find forward solution at time step ", tstep, ".");
  auto t_step = cast_int<std::size_t>(tstep); // Avoid compiler warnings

  // Copy the solutions to states that exist in the system
  unsigned int state = 0;
  while (_nl_forward.hasSolutionState(state))
  {
    const auto & name = t_step > state ? _forward_solutions[t_step - state] : _forward_solutions[0];
    _nl_forward.solutionState(state) = _nl_adjoint.getVector(name);
    state++;
  }

  _nl_forward.update();
}

void
AdjointTransientSolve::assembleAdjointSystem(SparseMatrix<Number> & matrix,
                                             const NumericVector<Number> & solution,
                                             NumericVector<Number> & rhs)
{
  const auto time_tag = _problem.getMatrixTagID("TIME");
  // A pre-existing tag association belongs to its caller. Keep the original two-pass path there.
  _joint_time_assembled = _joint_time_matrix && !_nl_forward.hasMatrix(time_tag) &&
                          canAssembleTimeTogether(_problem, _nl_forward, time_tag);
  if (_joint_time_assembled)
  {
    TIME_SECTION("assembleJointAdjointTimeAndSystem", 1);
    _nl_forward.associateMatrixToTag(*_joint_time_matrix, time_tag);
    try
    {
      AdjointSolve::assembleAdjointSystem(matrix, solution, rhs);
    }
    catch (...)
    {
      _nl_forward.disassociateMatrixFromTag(*_joint_time_matrix, time_tag);
      throw;
    }
    _nl_forward.disassociateMatrixFromTag(*_joint_time_matrix, time_tag);
  }
  else
    AdjointSolve::assembleAdjointSystem(matrix, solution, rhs);
  // Add the contribution from old solutions
  rhs += _old_time_residual;
}

void
AdjointTransientSolve::evaluateTimeResidual(const NumericVector<Number> & solution,
                                            NumericVector<Number> & residual)
{
  _problem.setCurrentNonlinearSystem(_forward_sys_num);
  auto & time_matrix =
      _joint_time_assembled
          ? *_joint_time_matrix
          : static_cast<ImplicitSystem &>(_nl_adjoint.system()).get_system_matrix();
  if (!_joint_time_assembled)
    _problem.computeJacobianTag(
        *_nl_forward.currentSolution(), time_matrix, _problem.getMatrixTagID("TIME"));

  // Perform multiplication of the adjoint solution on the transpose of the time Jacobian
  residual.zero();
  residual.add_vector_transpose(solution, time_matrix);
}
