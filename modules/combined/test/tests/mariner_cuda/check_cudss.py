#!/usr/bin/env python3
"""Run the physical TWO-layer input through two MPI ranks and two visible GPUs."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from check_app import APP, HERE, compare_histories, cuda_environment, simulate
from check_cudss_refinement import check as check_refinement


def check(app, mpiexec, plugin, work, reuse):
    original = HERE / "two_layer.i"
    deck = work / "cudss.i"
    subprocess.run([sys.executable, str(APP / "scripts/mariner_gpu_input.py"),
                    str(original), str(deck), "--backend", "cuda", "--linear-solver", "cudss-mg",
                    "--factor-ranks", "2", *(["--reuse-adjoint-assembly", "--reuse-cudss-factors"]
                                             if reuse else [])], check=True)
    launcher = [str(mpiexec), "-n", "2"]
    env = cuda_environment()
    if reuse:
        env["MARINER_OBSERVE"] = str(work)
    reference = simulate(app, original, work / "reference", ["-vec_type", "standard"], env, launcher)
    run = work / "cudss"
    options = ["-vec_type", "standard", "-dll_prepend", str(plugin), "-nl0_ksp_view",
               "-adjoint_ksp_view", "-log_view", ":" + str(run / "petsc.log")]
    computed = simulate(app, deck, run, options, env, launcher)
    compare_histories(reference, computed)
    text = (run / "moose.log").read_text()
    if "PETSC ERROR" in text or not (run / "petsc.log").stat().st_size:
        raise RuntimeError("PETSc reported a runtime or instrumentation error")
    sections = re.findall(r"^KSP Object: \((nl0|adjoint)_\)(.*?)(?=^KSP Object:|\Z)",
                          text, re.M | re.S)
    counts = {}
    for system in ("nl0", "adjoint"):
        views = [v for name, v in sections if name == system]
        if len(views) != 3:
            raise RuntimeError(f"Expected three logged KSP solves for {system}, got {len(views)}")
        for view in views:
            if not all(re.search(p, view) for p in (r"type: telescope\b", r"parent_size = 2 , subcomm_size = 1",
                    r"type: mpiaij\b", r"cuDSS general double LU: 2 device\(s\), [1-9]\d* analyses, [1-9]\d* numeric factors, [1-9]\d* solves")):
                raise RuntimeError(f"Missing two-device cuDSS solver for {system}")
        counts[system] = len(views)
    print(json.dumps(counts))
    if reuse:
        check_refinement(work / "refinement", plugin)
        audit = (work / "cudss-reuse.tsv").read_text().splitlines()
        for system in ("nl0", "adjoint"):
            records = [line.split("\t") for line in audit if line.startswith(system + "_telescope_\t")]
            if not records or not sum(int(row[3]) for row in records):
                raise RuntimeError(f"No cuDSS solves recorded for {system}")
            if not all(re.search(r"^\s*type: fgmres\s*$", v, re.M)
                       for name, v in sections if name == system):
                raise RuntimeError(f"Expected the flexible outer KSP for {system}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--app", type=Path, default=os.getenv("BENCH_MOOSE", APP / ("combined-" + os.getenv("METHOD","opt"))))
    p.add_argument("--mpiexec", type=Path, default=os.getenv("BENCH_MPIEXEC", shutil.which("mpiexec")))
    p.add_argument("--plugin", type=Path, default=os.getenv("MARINER_CUDSS_PLUGIN"))
    p.add_argument("--work", type=Path)
    p.add_argument("--reuse", action="store_true")
    args=p.parse_args()
    if not args.plugin or not args.mpiexec:
        p.error("Provide the cuDSS PETSc plugin and the matching mpiexec")
    paths=[p.resolve(strict=True) for p in (args.app,args.mpiexec,args.plugin)]
    if args.work:
        work=args.work.resolve()
        work.mkdir()
        check(*paths, work, args.reuse)
    else:
        with tempfile.TemporaryDirectory(prefix="mariner-cudss-") as temp:
            check(*paths, Path(temp), args.reuse)
