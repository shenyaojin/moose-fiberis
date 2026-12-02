# u = 1 + 2x on [0, 1]. At the right inflow, du/dn = 2 and u = 3.
inlet = right
outlet = left
speed = -3
gamma_in = 16
source_in = ${fparse 2*speed}

[Mesh/base]
  type = GeneratedMeshGenerator
  dim = 1
  nx = 4
[]

[Problem]
  linear_sys_names = u_sys
[]

[Variables/u]
  type = MooseLinearVariableFVReal
  solver_sys = u_sys
[]

[FVInterpolationMethods/upwind]
  type = FVAdvectedUpwind
[]

[LinearFVKernels/advection]
  type = LinearFVAdvection
  variable = u
  velocity = '${speed} 0 0'
  advected_interp_method_name = upwind
[]

[LinearFVKernels/forcing]
  type = LinearFVSource
  variable = u
  source_density = ${source_in}
[]

[LinearFVBCs/inflow]
  type = LinearFVAdvectionInflowRobinBC
  variable = u
  boundary = ${inlet}
  velocity = '${speed} 0 0'
  source_density = ${source_in}
  alpha = 5
  beta = 2
  gamma = ${gamma_in}
[]

[LinearFVBCs/outflow]
  type = LinearFVAdvectionDiffusionOutflowBC
  variable = u
  boundary = ${outlet}
  use_two_term_expansion = false
[]

[Postprocessors/inlet_value]
  type = SideIntegralFunctorPostprocessor
  boundary = ${inlet}
  functor = u
  execute_on = FINAL
[]

[Postprocessors/inlet_flux]
  type = BoundaryLinearFVFluxIntegral
  boundary = ${inlet}
  linearfvkernels = advection
  execute_on = FINAL
[]

[Postprocessors/outlet_flux]
  type = BoundaryLinearFVFluxIntegral
  boundary = ${outlet}
  linearfvkernels = advection
  execute_on = FINAL
[]

[Executioner]
  type = Steady
  system_names = u_sys
  l_tol = 1e-12
  petsc_options_iname = '-pc_type'
  petsc_options_value = 'lu'
[]

[Outputs/table]
  type = CSV
  execute_on = FINAL
[]
