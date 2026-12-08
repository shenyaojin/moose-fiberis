#!/usr/bin/env python3
"""Compare complete two-layer pressure, strain, adjoint and permeability histories."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
APP = HERE.parents[2]
VARIABLES = ("pressure_norm", "strain_norm", "adjoint_norm", "data/objective_value")


def cuda_environment():
    # The pinned MPICH exchanges host buffers. PETSc reads this during initialization.
    options = os.environ.get("PETSC_OPTIONS", "")
    if "-use_gpu_aware_mpi" not in shlex.split(options):
        options = (options + " -use_gpu_aware_mpi 0").strip()
    return dict(os.environ, PETSC_OPTIONS=options)


def simulate(exe, deck, directory, options=(), env=None, launcher=()):
    directory.mkdir()
    with (directory / "moose.log").open("x") as log:
        cmd = [
            *launcher,
            str(exe),
            "-i",
            str(deck),
            f"Outputs/file_base={directory}/fields",
            *options,
        ]
        p = subprocess.run(cmd, cwd=directory, stdout=log, stderr=subprocess.STDOUT, env=env)
    log_text = (directory / "moose.log").read_text()
    if p.returncode or any(
        word in log_text
        for word in ("*** ERROR ***", "failed to converge", "DIVERGED_")
    ):
        raise RuntimeError(f"{directory}:\n{log_text[-3800:]}")
    with (directory / "fields.csv").open() as stream:
        scalar = list(csv.DictReader(stream))
    times = [float(r["time"]) for r in scalar]
    if times[:3] != [2000.0, 5000.0, 8800.0] or len(scalar) < 5:
        raise ValueError(f"Missing forward or reverse time sequence: {times}")
    result = {v: [float(r[v]) for r in scalar] for v in VARIABLES}
    for layer in (1, 2):
        values = []
        for step in (1, 2, 3):
            path = directory / f"fields_grad_perm_layer_{layer}_{step:04d}.csv"
            with path.open() as stream:
                (row,) = csv.DictReader(stream)
            values.append(float(row["inner_product"]))
        result[f"layer_{layer}"] = values
    if any(
        not all(map(math.isfinite, values)) or not math.hypot(*values)
        for values in result.values()
    ):
        raise ValueError(f"Missing finite, nonzero signals in {directory}")
    return times, result


def check(args, work):
    original = HERE / "two_layer.i"
    converted = work / "converted.i"
    subprocess.run(
        [
            sys.executable,
            str(APP / "scripts/mariner_gpu_input.py"),
            str(original),
            str(converted),
            "--backend",
            args.backend,
            *(["--reuse-adjoint-assembly"] if args.reuse_adjoint_assembly else []),
        ],
        check=True,
    )
    env = cuda_environment() if args.backend == "cuda" else None
    run = work / args.backend
    options = []
    if args.reuse_adjoint_assembly:
        options = [
            "Reporters/joint_timing/type=PerfGraphReporter",
            "Reporters/joint_timing/execute_on=ADJOINT_TIMESTEP_END",
            "Reporters/joint_timing/outputs=joint_profile",
            "Outputs/joint_profile/type=JSON",
            "Outputs/joint_profile/execute_on=ADJOINT_TIMESTEP_END",
            "Outputs/joint_profile/show=joint_timing/graph",
            f"Outputs/joint_profile/file_base={run / 'joint'}",
        ]
    reference = simulate(args.app, original, work / "original", env=env)
    trial = simulate(args.app, converted, run, options, env)
    compare_histories(reference, trial)
    if args.reuse_adjoint_assembly:
        profile = json.loads((run / "joint.json").read_text())
        counts = [joint_calls(step["joint_timing"]["graph"]) for step in profile["time_steps"]]
        if counts != [1, 2, 3]:
            raise RuntimeError(f"Expected joint assembly at all three reverse steps, observed {counts}")


def joint_calls(node):
    calls = 0
    for key, child in node.items():
        if isinstance(child, dict):
            if key.endswith("::assembleJointAdjointTimeAndSystem"):
                calls += child["num_calls"]
            else:
                calls += joint_calls(child)
    return calls


def compare_histories(reference_result, trial_result):
    t, reference = reference_result
    tt, trial = trial_result
    if t != tt:
        raise ValueError(f"Time coordinates differ: {t}, {tt}")
    for name, expected in reference.items():
        measured = trial[name]
        rel = math.dist(measured, expected) / math.hypot(*expected)
        print(f"{name}: relative L2 {rel:.12g}")
        if rel > 2e-7:
            raise ValueError(
                f"{name} differs from the original Mariner kernels by {rel:.6g}"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("host", "cuda"), default="host")
    p.add_argument("--reuse-adjoint-assembly", action="store_true")
    p.add_argument(
        "--app",
        type=Path,
        default=APP / ("combined-" + os.environ.get("METHOD", "opt")),
    )
    p.add_argument(
        "--work", type=Path, help="New directory for retained inputs, outputs and logs."
    )
    a = p.parse_args()
    a.app = a.app.resolve(strict=True)
    if a.work:
        path = a.work.resolve()
        path.mkdir()
        check(a, path)
    else:
        with tempfile.TemporaryDirectory(prefix="mariner-two-layer-") as directory:
            check(a, Path(directory))
