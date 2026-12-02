!include inflow-robin-flux.i

# The active block uses its own source trace at x=0.5. The smooth gamma
# is evaluated at the geometric face on either side of the interface.
active_block = 0

[Mesh/blocks]
  type = SubdomainBoundingBoxGenerator
  input = base
  bottom_left = '0.5 -1 -1'
  top_right = '1.1 1 1'
  block_id = 1
[]

[Mesh/inlet_interface]
  type = SideSetsBetweenSubdomainsGenerator
  input = blocks
  primary_block = ${active_block}
  paired_block = ${fparse 1-active_block}
  new_boundary = cut
[]

[Variables/u]
  block = ${active_block}
[]

[LinearFVKernels/advection]
  block = ${active_block}
[]

[LinearFVKernels/forcing]
  block = ${active_block}
[]

[Functions/face_gamma]
  type = ParsedFunction
  expression = '${fparse -10*speed/abs(speed)} + 2*(1+2*x)'
[]

[Materials/left_source]
  type = GenericFunctorMaterial
  block = 0
  prop_names = volume_source
  prop_values = -6
[]

[Materials/right_source]
  type = GenericFunctorMaterial
  block = 1
  prop_names = volume_source
  prop_values = 6
[]

[LinearFVBCs/inflow]
  interior_trace = source_density
[]
