!include advection-2d-robin-common.inc

[FVInterpolationMethods/average]
  type = FVGeometricAverage
[]

[LinearFVBCs/rob_l]
  type = LinearFVAdvectionDiffusionFunctorRobinBC
[]

[Convergence]
  [linear]
    type = IterationCountConvergence
    max_iterations = 4
    converge_at_max_iterations = true
  []
[]

[Executioner]
  linear_convergence = linear
[]
