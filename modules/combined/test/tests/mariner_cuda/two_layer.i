# Two permeability layers with a transient pressure load and a strain-dipole adjoint.

[Mesh]
  [base_mesh]
    type = GeneratedMeshGenerator
    dim = 2
    nx = 8
    ny = 4
    xmin = 0
    xmax = 4
    ymin = -1
    ymax = 1
  []
  [layer_1_bbox]
    type = SubdomainBoundingBoxGenerator
    input = 'base_mesh'
    block_id = 1
    bottom_left = '0 -1 0'
    top_right = '4 0 0'
  []
  [layer_2_bbox]
    type = SubdomainBoundingBoxGenerator
    input = 'layer_1_bbox'
    block_id = 2
    bottom_left = '0 0 0'
    top_right = '4 1 0'
  []
  [final_block_rename_1]
    type = RenameBlockGenerator
    input = layer_2_bbox
    old_block = '1 2'
    new_block = 'layer_1 layer_2'
  []
[]

[Variables]
  [pp]
    initial_condition = 0.0
  []
  [disp_x]
    initial_condition = 0.0
  []
  [disp_y]
    initial_condition = 0.0
  []
  [pp_adjoint]
    solver_sys = 'adjoint'
    initial_condition = 0
  []
  [disp_x_adjoint]
    solver_sys = 'adjoint'
    initial_condition = 0
  []
  [disp_y_adjoint]
    solver_sys = 'adjoint'
    initial_condition = 0
  []
[]

[UserObjects]
  [dictator]
    type = PorousFlowDictator
    porous_flow_vars = 'pp'
    number_fluid_phases = 1
    number_fluid_components = 1
  []
[]

[GlobalParams]
  PorousFlowDictator = 'dictator'
  displacements = 'disp_x disp_y'
[]

[Kernels]
  [dt]
    type = PorousFlowMassTimeDerivative
    variable = 'pp'
    fluid_component = 0
  []
  [flux]
    type = PorousFlowFullySaturatedDarcyBase
    variable = 'pp'
    gravity = '0 0 0'
  []
  [grad_stress_x]
    type = StressDivergenceTensors
    variable = 'disp_x'
    component = 0
  []
  [grad_stress_y]
    type = StressDivergenceTensors
    variable = 'disp_y'
    component = 1
  []
  [eff_stress_x]
    type = PorousFlowEffectiveStressCoupling
    variable = 'disp_x'
    component = 0
    biot_coefficient = 0.8
  []
  [eff_stress_y]
    type = PorousFlowEffectiveStressCoupling
    variable = 'disp_y'
    component = 1
    biot_coefficient = 0.8
  []
[]

[Functions]
  [func_kyy]
    type = ParsedFunction
    expression = '1e-18'
  []
  [func_zero]
    type = ParsedFunction
    expression = '1e-18'
  []
  [perm_layer_1]
    type = ParsedOptimizationFunction
    expression = '10^alpha'
    param_symbol_names = 'alpha'
    param_vector_name = 'params/perm_1'
  []
  [perm_layer_2]
    type = ParsedOptimizationFunction
    expression = '10^alpha'
    param_symbol_names = 'alpha'
    param_vector_name = 'params/perm_2'
  []
  [injection_pressure_func]
    type = PiecewiseLinear
    x = '0 2000 5000 8800'
    y = '0 120000 70000 30000'
  []
[]

[AuxVariables]
  [perm_yy_var]
    order = 'CONSTANT'
    family = 'MONOMIAL'
  []
  [perm_zz_var]
    order = 'CONSTANT'
    family = 'MONOMIAL'
  []
  [perm_xx_layer_1]
    order = 'CONSTANT'
    family = 'MONOMIAL'
  []
  [perm_xx_layer_2]
    order = 'CONSTANT'
    family = 'MONOMIAL'
  []
  [strain_yy]
    order = 'CONSTANT'
    family = 'MONOMIAL'
  []
[]

[AuxKernels]
  [perm_yy_aux]
    type = FunctionAux
    variable = 'perm_yy_var'
    function = 'func_kyy'
    execute_on = 'INITIAL TIMESTEP_BEGIN TIMESTEP_END'
  []
  [perm_zz_aux]
    type = FunctionAux
    variable = 'perm_zz_var'
    function = 'func_zero'
    execute_on = 'INITIAL TIMESTEP_BEGIN TIMESTEP_END'
  []
  [perm_xx_layer_1_aux]
    type = FunctionAux
    variable = 'perm_xx_layer_1'
    function = 'perm_layer_1'
    block = 'layer_1'
    execute_on = 'INITIAL TIMESTEP_BEGIN TIMESTEP_END'
  []
  [perm_xx_layer_2_aux]
    type = FunctionAux
    variable = 'perm_xx_layer_2'
    function = 'perm_layer_2'
    block = 'layer_2'
    execute_on = 'INITIAL TIMESTEP_BEGIN TIMESTEP_END'
  []
  [strain_yy]
    type = RankTwoAux
    rank_two_tensor = 'total_strain'
    variable = 'strain_yy'
    index_i = 1
    index_j = 1
  []
[]

[VectorPostprocessors]
  [grad_perm_layer_1]
    type = PorousFlowOptimizationAnisotropicDiffusionInnerProduct
    variable = 'pp_adjoint'
    forward_variable = 'pp'
    function = 'perm_layer_1'
    component = 0
    block = 'layer_1'
    execute_on = 'ADJOINT_TIMESTEP_END'
  []
  [grad_perm_layer_2]
    type = PorousFlowOptimizationAnisotropicDiffusionInnerProduct
    variable = 'pp_adjoint'
    forward_variable = 'pp'
    function = 'perm_layer_2'
    component = 0
    block = 'layer_2'
    execute_on = 'ADJOINT_TIMESTEP_END'
  []
[]

[FluidProperties]
  [water]
    type = SimpleFluidProperties
    bulk_modulus = 2200000000.0
    viscosity = 0.001
    density0 = 1000.0
    thermal_expansion = 0.0002
    cp = 4194.0
    cv = 4186.0
    porepressure_coefficient = 1.0
  []
[]

[Materials]
  [porosity_layer_1]
    type = PorousFlowPorosityConst
    porosity = 0.01
    block = 'layer_1'
  []
  [permeability_layer_1]
    type = PorousFlowPermeabilityConstFromVar
    perm_xx = 'perm_xx_layer_1'
    perm_yy = 'perm_yy_var'
    perm_zz = 'perm_zz_var'
    block = 'layer_1'
  []
  [elasticity_tensor_layer_1]
    type = ComputeIsotropicElasticityTensor
    youngs_modulus = 35000000000.0
    poissons_ratio = 0.25
    block = 'layer_1'
  []
  [porosity_layer_2]
    type = PorousFlowPorosityConst
    porosity = 0.01
    block = 'layer_2'
  []
  [permeability_layer_2]
    type = PorousFlowPermeabilityConstFromVar
    perm_xx = 'perm_xx_layer_2'
    perm_yy = 'perm_yy_var'
    perm_zz = 'perm_zz_var'
    block = 'layer_2'
  []
  [elasticity_tensor_layer_2]
    type = ComputeIsotropicElasticityTensor
    youngs_modulus = 35000000000.0
    poissons_ratio = 0.25
    block = 'layer_2'
  []
  [temperature]
    type = PorousFlowTemperature
  []
  [biot_modulus]
    type = PorousFlowConstantBiotModulus
    biot_coefficient = 0.8
    solid_bulk_compliance = 1e-11
    fluid_bulk_modulus = 2200000000.0
    block = 'layer_1 layer_2'
  []
  [massfrac]
    type = PorousFlowMassFraction
  []
  [simple_fluid]
    type = PorousFlowSingleComponentFluid
    fp = 'water'
    phase = 0
  []
  [PS]
    type = PorousFlow1PhaseFullySaturated
    porepressure = 'pp'
  []
  [relp]
    type = PorousFlowRelativePermeabilityConst
    phase = 0
  []
  [eff_fluid_pressure_qp]
    type = PorousFlowEffectiveFluidPressure
  []
  [strain]
    type = ComputeSmallStrain
    displacements = 'disp_x disp_y'
    block = 'layer_1 layer_2'
  []
  [stress]
    type = ComputeLinearElasticStress
    block = 'layer_1 layer_2'
  []
  [vol_strain]
    type = PorousFlowVolumetricStrain
  []
[]

[BCs]
  [injection_well_pressure_bc]
    type = FunctionDirichletBC
    variable = 'pp'
    boundary = left
    function = 'injection_pressure_func'
  []
  [confine_x]
    type = DirichletBC
    variable = 'disp_x'
    boundary = left
    value = 0
  []
  [confine_y]
    type = DirichletBC
    variable = 'disp_y'
    boundary = bottom
    value = 0
  []
  [right_pressure]
    type = DirichletBC
    variable = pp
    boundary = right
    value = 0
  []
[]

[Problem]
  nl_sys_names = 'nl0 adjoint'
  kernel_coverage_check = false
[]

[Reporters]
  [data]
    type = OptimizationData
    objective_name = 'objective_value'
    variable = 'strain_yy'
    measurement_points = '1.5 -0.25 0 2.5 0.25 0 1.5 -0.25 0 2.5 0.25 0 1.5 -0.25 0 2.5 0.25 0'
    measurement_times = '2000 2000 5000 5000 8800 8800'
    measurement_values = '1e-6 -2e-6 2e-6 -1e-6 -1e-6 3e-6'
  []
  [y_up]
    type = ParsedVectorReporter
    name = values
    vector_reporter_names = 'data/measurement_ycoord'
    vector_reporter_symbols = 'y'
    expression = 'y + 0.25'
    outputs = 'none'
  []
  [y_down]
    type = ParsedVectorReporter
    name = values
    vector_reporter_names = 'data/measurement_ycoord'
    vector_reporter_symbols = 'y'
    expression = 'y - 0.25'
    outputs = 'none'
  []
  [misfit_up]
    type = ParsedVectorReporter
    name = values
    vector_reporter_names = 'data/misfit_values'
    vector_reporter_symbols = 'm'
    expression = 'm / 0.5'
    outputs = 'none'
  []
  [misfit_down]
    type = ParsedVectorReporter
    name = values
    vector_reporter_names = 'data/misfit_values'
    vector_reporter_symbols = 'm'
    expression = '-m / 0.5'
    outputs = 'none'
  []
  [params]
    type = ConstantReporter
    real_vector_names = 'perm_1 perm_2'
    real_vector_values = '-16; -16.45'
    outputs = 'none'
  []
[]

[DiracKernels]
  [misfit_upper]
    type = ReporterTimePointSource
    variable = 'disp_y_adjoint'
    value_name = 'misfit_up/values'
    x_coord_name = 'data/measurement_xcoord'
    y_coord_name = 'y_up/values'
    z_coord_name = 'data/measurement_zcoord'
    time_name = 'data/measurement_time'
  []
  [misfit_lower]
    type = ReporterTimePointSource
    variable = 'disp_y_adjoint'
    value_name = 'misfit_down/values'
    x_coord_name = 'data/measurement_xcoord'
    y_coord_name = 'y_down/values'
    z_coord_name = 'data/measurement_zcoord'
    time_name = 'data/measurement_time'
  []
[]

[Executioner]
  type = 'TransientAndAdjoint'
  forward_system = 'nl0'
  adjoint_system = 'adjoint'
  end_time = 8800
  verbose = false
  l_tol = 1e-12
  l_max_its = 2000
  nl_max_its = 200
  nl_abs_tol = 1e-10
  nl_rel_tol = 1e-10
  [TimeStepper]
    type = TimeSequenceStepper
    time_sequence = '0 2000 5000 8800'
  []
[]

[Postprocessors]
  [pressure_norm]
    type = ElementL2Norm
    variable = pp
    execute_on = TIMESTEP_END
  []
  [strain_norm]
    type = ElementL2Norm
    variable = strain_yy
    execute_on = TIMESTEP_END
  []
  [adjoint_norm]
    type = ElementL2Norm
    variable = pp_adjoint
    execute_on = ADJOINT_TIMESTEP_END
  []
[]

[Outputs]
  console = true
  [csv]
    type = CSV
    execute_on = 'TIMESTEP_END ADJOINT_TIMESTEP_END'
    precision = 16
  []
[]

[Preconditioning]
  [nl0]
    type = SMP
    full = true
    nl_sys = 'nl0'
    petsc_options_iname = '-pc_type'
    petsc_options_value = 'lu'
  []
  [adjoint]
    type = SMP
    full = true
    nl_sys = 'adjoint'
    petsc_options_iname = '-pc_type'
    petsc_options_value = 'lu'
  []
[]
