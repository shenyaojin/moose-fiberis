#!/usr/bin/env python3
"""Convert the supported Mariner forward/adjoint input, preserving its mesh, data and outputs."""

from pathlib import Path
import argparse
import sys

MOOSE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(MOOSE / "python"))
import pyhit


def child(node, name):
    matches = [n for n in node.children if n.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one [{name}] under {node.fullpath}")
    return matches[0]


def words(items):
    return "'" + " ".join(items) + "'"


def check_parameters(node, allowed):
    extra = {key for key, _ in node.params()} - set(allowed) - {"type"}
    if extra:
        raise ValueError(
            f"Unsupported settings on {node.fullpath}: {', '.join(sorted(extra))}"
        )


def configure_solver(deck, backend, choice, factor_ranks=None, reuse_cudss_factors=False):
    """Configure both physical systems without changing their Krylov or nonlinear tolerances."""
    gpu = backend == "cuda"
    options = {
        "-mat_type": "aijcusparse" if gpu else "aij",
        "-ksp_type": "gmres",
    }
    if choice in ("cudss-mg", "telescope-mumps"):
        if not factor_ranks or factor_ranks < 1:
            raise ValueError("A telescope solver requires the physical MPI communicator size")
        if (choice == "cudss-mg") != gpu:
            raise ValueError("Choose cudss-mg for CUDA or telescope-mumps for the CPU control")
        # PCTelescope in this PETSc build gathers through host vectors. Its inner
        # cuDSS PC distributes the complete numeric LU and triangular solves across GPUs.
        options.update({
            "-mat_type": "aij",
            "-pc_type": "telescope",
            "-pc_telescope_reduction_factor": str(factor_ranks),
            "-pc_telescope_ignore_dm": "true",
            "-telescope_ksp_type": "preonly",
            "-telescope_pc_type": "marinercudss" if gpu else "lu",
        })
        if not gpu:
            options["-telescope_pc_factor_mat_solver_type"] = "mumps"
        if reuse_cudss_factors:
            # A checked solve can refactor on a particular RHS, so its preconditioner is flexible.
            options["-ksp_type"] = "fgmres"
            options["-telescope_mariner_cudss_reuse"] = "true"
    elif choice in ("superlu-dist", "strumpack"):
        options.update({"-pc_type": "lu", "-pc_factor_mat_solver_type": choice.replace("-", "_")})
        if gpu and choice == "strumpack":
            options["-mat_strumpack_gpu"] = "true"
    else:
        options.update(
            {
                "-pc_type": "asm",
                "-pc_asm_overlap": "2",
                "-pc_asm_type": "basic",
                "-pc_asm_sub_mat_type": "seqaijcusparse" if gpu else "seqaij",
                "-sub_ksp_type": "preonly",
                "-sub_pc_type": "ilu" if choice == "asm-ilu0" else "lu",
                "-sub_pc_factor_mat_solver_type": "cusparse" if gpu else "petsc",
            }
        )
    if choice == "asm-ilu0":
        options.update(
            {
                "-sub_pc_factor_levels": "0",
                "-sub_pc_factor_mat_ordering_type": "natural",
            }
        )

    executioner = child(deck, "Executioner")
    preconditioning = child(deck, "Preconditioning")
    for system in (executioner["forward_system"], executioner["adjoint_system"]):
        system_options = options.copy()
        if choice in ("superlu-dist", "strumpack", "cudss-mg", "telescope-mumps") and system == executioner["adjoint_system"]:
            # Factor the explicit transposed operator in the adjoint physical solve.
            system_options["-ksp_use_explicittranspose"] = "true"
        block = child(preconditioning, system)
        if block["type"] != "SMP" or block["nl_sys"] != system:
            raise ValueError(f"Expected an SMP preconditioner on the {system} system")
        keys = block.get("petsc_options_iname", "").split()
        values = block.get("petsc_options_value", "").split()
        if len(keys) != len(values):
            raise ValueError(f"Unmatched PETSc option names and values on {system}")
        superseded = {
            "-pc_factor_mat_solver_package",
            "-pc_factor_mat_solver_type",
            "-sub_pc_factor_mat_solver_package",
        } | system_options.keys()
        keep = [(key, val) for key, val in zip(keys, values) if key not in superseded]
        pairs = keep + list(system_options.items())
        block["petsc_options_iname"] = words([key for key, _ in pairs])
        block["petsc_options_value"] = words([val for _, val in pairs])


def convert(source, output, backend, linear_solver="input", factor_ranks=None,
            reuse_adjoint_assembly=False, reuse_cudss_factors=False):
    if reuse_cudss_factors and linear_solver != "cudss-mg":
        raise ValueError("Checked factor reuse requires the cuDSS solver")
    deck = pyhit.load(str(source))
    if reuse_adjoint_assembly:
        ex = child(deck, "Executioner")
        if ex["type"] != "TransientAndAdjoint":
            raise ValueError("Joint time assembly requires TransientAndAdjoint")
        ex["assemble_adjoint_time_with_system"] = "true"
    kernels = child(deck, "Kernels")
    physics = {
        "dt": "PorousFlowMassTimeDerivative",
        "flux": "PorousFlowFullySaturatedDarcyBase",
        "grad_stress_x": "StressDivergenceTensors",
        "grad_stress_y": "StressDivergenceTensors",
        "eff_stress_x": "PorousFlowEffectiveStressCoupling",
        "eff_stress_y": "PorousFlowEffectiveStressCoupling",
    }
    original = {name: child(kernels, name) for name in physics}
    if any(original[n]["type"] != t for n, t in physics.items()):
        raise ValueError(
            "Mariner physical kernel types differ from the supported input"
        )
    check_parameters(original["dt"], {"variable", "fluid_component"})
    check_parameters(original["flux"], {"variable", "gravity"})
    for axis in ("x", "y"):
        check_parameters(original["grad_stress_" + axis], {"variable", "component"})
        check_parameters(
            original["eff_stress_" + axis],
            {"variable", "component", "biot_coefficient"},
        )
    materials = child(deck, "Materials").children
    supported = {
        "PorousFlowPorosityConst": {"block", "porosity"},
        "ComputeIsotropicElasticityTensor": {
            "block",
            "youngs_modulus",
            "poissons_ratio",
        },
        "ComputeSmallStrain": {"block", "displacements"},
        "ComputeLinearElasticStress": {"block"},
        "PorousFlow1PhaseFullySaturated": {"porepressure", "block"},
        "PorousFlowPermeabilityConstFromVar": {
            "block",
            "perm_xx",
            "perm_yy",
            "perm_zz",
        },
    }
    for mat_type, parameters in supported.items():
        matches = [node for node in materials if node["type"] == mat_type]
        if not matches:
            raise ValueError(f"The Mariner equations require {mat_type}")
        for node in matches:
            check_parameters(node, parameters)
    if [float(x) for x in original["flux"]["gravity"].split()] != [0, 0, 0]:
        raise ValueError("The Mariner specialization requires zero gravity.")
    pressure = original["dt"]["variable"]
    if (
        original["flux"]["variable"] != pressure
        or int(original["dt"]["fluid_component"]) != 0
    ):
        raise ValueError("Unsupported pressure equation")
    disp = [original["grad_stress_" + a]["variable"] for a in ("x", "y")]
    for i, a in enumerate(("x", "y")):
        for prefix in ("grad_stress_", "eff_stress_"):
            o = original[prefix + a]
            if o["variable"] != disp[i] or int(o["component"]) != i:
                raise ValueError("Inconsistent momentum equation")
    biot = float(original["eff_stress_x"]["biot_coefficient"])
    if biot != float(original["eff_stress_y"]["biot_coefficient"]):
        raise ValueError("One Biot coefficient is required")
    for o in original.values():
        o["enable"] = "false"
    # Keep the original type declarations for PorousFlow's automatic material dependency actions.
    for name, var, is_mass in [
        ("storage", pressure, True),
        ("darcy", pressure, False),
        ("momentum_x", disp[0], False),
        ("momentum_y", disp[1], False),
    ]:
        entry = kernels.append(
            "mariner_" + name,
            type="MarinerElementKernel",
            variable=var,
            assembly="mariner_elements",
        )
        others = [v for v in [pressure, *disp] if v != var]
        entry["coupled_fields"] = words(others)
        if is_mass:
            entry["storage"] = "true"
            entry["vector_tags"] = "time"
            entry["matrix_tags"] = "'system time'"
    layers, functions, adjoints = [], [], set()
    for vpp in child(deck, "VectorPostprocessors").children:
        if vpp["type"] != "PorousFlowOptimizationAnisotropicDiffusionInnerProduct":
            continue
        if int(vpp["component"]) != 0 or vpp["forward_variable"] != pressure:
            raise ValueError("Expected the Kxx derivative of forward pressure")
        if int(vpp.get("fluid_phase", 0)) != 0:
            raise ValueError(
                "Expected the first fluid phase in the Mariner sensitivity"
            )
        if "fluid_phase" in vpp:
            vpp.removeParam("fluid_phase")
        layers.append(str(vpp["block"]))
        functions.append(str(vpp["function"]))
        adjoints.add(str(vpp["variable"]))
        for key in ("component", "variable", "forward_variable", "function", "block"):
            vpp.removeParam(key)
        vpp["type"] = "MarinerLayerGradient"
        vpp["assembly"] = "mariner_elements"
        vpp["layer"] = layers[-1]
    if not layers or len(layers) != len(set(layers)) or len(adjoints) != 1:
        raise ValueError(
            "Expected one Kxx gradient for each parameter block and a single adjoint pressure."
        )
    child(deck, "UserObjects").append(
        "mariner_elements",
        type="MarinerElementAssembly",
        pressure=pressure,
        displacement_x=disp[0],
        displacement_y=disp[1],
        adjoint_pressure=adjoints.pop(),
        dictator=child(deck, "GlobalParams")["PorousFlowDictator"],
        biot_coefficient=biot,
        layers=words(layers),
        permeability_functions=words(functions),
        backend=backend,
    )
    if linear_solver != "input":
        configure_solver(deck, backend, linear_solver, factor_ranks, reuse_cudss_factors)
    text = deck.render()
    with output.open("x") as f:
        f.write(text + ("" if text.endswith("\n") else "\n"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--backend", choices=("cuda", "host"), default="cuda")
    p.add_argument(
        "--linear-solver",
        choices=("input", "asm-lu", "asm-ilu0", "superlu-dist", "strumpack", "cudss-mg", "telescope-mumps"),
        default="input",
        help="Keep the input solver, select overlapping ASM, or use distributed direct LU.",
    )
    p.add_argument("--factor-ranks", type=int, help="Physical MPI communicator size for a telescope solver.")
    p.add_argument("--reuse-adjoint-assembly", action="store_true",
                   help="Assemble the reverse-step system and time matrices in one FE pass.")
    p.add_argument("--reuse-cudss-factors", action="store_true",
                   help="Try the preceding GPU LU and check the solution against the current matrix.")
    args = p.parse_args()
    if args.factor_ranks is not None and args.linear_solver not in ("cudss-mg", "telescope-mumps"):
        p.error("--factor-ranks applies to a telescope solver")
    convert(args.source, args.output, args.backend, args.linear_solver, args.factor_ranks,
            args.reuse_adjoint_assembly, args.reuse_cudss_factors)
