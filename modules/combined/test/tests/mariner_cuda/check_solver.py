#!/usr/bin/env python3
"""Verify the selected PETSc factor package in both transient systems."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from check_app import APP, HERE, compare_histories, cuda_environment, simulate


def check(work, exe, backend, solver):
    deck = work / "two-layer.i"
    subprocess.run(
        [
            sys.executable,
            str(APP / "scripts/mariner_gpu_input.py"),
            str(HERE / "two_layer.i"),
            str(deck),
            "--backend",
            backend,
            "--linear-solver",
            solver,
        ],
        check=True,
    )
    options = ["-nl0_ksp_view", "-adjoint_ksp_view"]
    matrix, package = "seqaij", "petsc"
    if backend == "cuda":
        matrix, package = "seqaijcusparse", "cusparse"
        options.extend(["-vec_type", "cuda"])
    output = work / "simulation"
    solver_env = cuda_environment() if backend == "cuda" else None
    if backend == "host" and solver == "superlu-dist":
        # A CUDA-enabled SuperLU_DIST can offload even when PETSc uses a host AIJ matrix.
        solver_env = dict(os.environ, SUPERLU_ACC_OFFLOAD="0", SUPERLU_ACC_SOLVE="0")
        # The SuperLU_DIST grid tests the variable's presence, even when its value is "0".
        solver_env.pop("SUPERLU_BIND_MPI_GPU", None)
    result = simulate(exe, deck, output, options, env=solver_env)
    if solver == "superlu-dist":
        reference = simulate(exe, HERE / "two_layer.i", work / "original", env=solver_env)
        compare_histories(reference, result)
    log = (output / "moose.log").read_text()
    views = re.findall(
        r"^KSP Object: \((nl0|adjoint)_\)(.*?)(?=^KSP Object:|\Z)", log, re.M | re.S
    )
    for system in ("nl0", "adjoint"):
        members = [view for name, view in views if name == system]
        expected = [r"type: gmres\b", rf"type: {matrix}\b"]
        if solver == "superlu-dist":
            expected += [r"type: lu\b", r"package used to perform factorization: superlu_dist\b"]
        else:
            expected += [
                r"type: asm\b",
                r"type: ilu\b",
                "0 levels of fill",
                "matrix ordering: natural",
                rf"package used to perform factorization: {package}\b",
            ]
        if not members or any(
            not all(re.search(item, view) for item in expected) for view in members
        ):
            raise ValueError(f"Unexpected {system} solver, see {output / 'moose.log'}")
        print(f"{system}: verified {len(members)} {solver} solves with {matrix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("host", "cuda"), required=True)
    parser.add_argument("--solver", choices=("asm-ilu0", "superlu-dist"), default="asm-ilu0")
    parser.add_argument(
        "--app",
        type=Path,
        default=APP / ("combined-" + os.environ.get("METHOD", "opt")),
    )
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.work:
        args.work.mkdir()
        check(args.work.resolve(), args.app.resolve(strict=True), args.backend, args.solver)
    else:
        with tempfile.TemporaryDirectory(prefix="mariner-solver-") as tmp:
            check(Path(tmp), args.app.resolve(strict=True), args.backend, args.solver)
