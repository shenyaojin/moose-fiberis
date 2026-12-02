!include advection-2d-robin-common.inc

[Mesh/gmg]
  elem_type = TRI3
[]

[FVInterpolationMethods/average]
  type = FVAdvectedVenkatakrishnanDeferredCorrection
[]

[LinearFVBCs/rob_l]
  type = LinearFVAdvectionInflowRobinBC
  velocity = '${c} 0 0'
  source_density = source_fn
[]

[Convergence/deferred_correction]
  type = IterationCountConvergence
  max_iterations = 25
  converge_at_max_iterations = true
[]

[Executioner]
  multi_system_fixed_point = true
  multi_system_fixed_point_convergence = deferred_correction
  multi_system_fixed_point_relaxation_factor = 0.5
[]
