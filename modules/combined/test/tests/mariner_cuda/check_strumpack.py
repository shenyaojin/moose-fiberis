#!/usr/bin/env python3
"""Compare the STRUMPACK transient to MUMPS and observe LU on two physical GPUs."""

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from check_app import APP, HERE, compare_histories, cuda_environment, simulate


def check_factors(directory, vendor, enabled=("nl0", "adjoint")):
    """Count completed batched kernels by physical device and solver direction."""
    counts = Counter()
    rank_devices = {}
    for rank in range(2):
        path = directory / f"rank-{rank}.tsv"
        if not enabled and not path.exists():
            continue
        with path.open() as stream:
            for phase, actual_rank, pci_bus_id, library, kernel in csv.reader(
                stream, delimiter="\t"
            ):
                if (
                    phase not in ("nl0", "adjoint")
                    or int(actual_rank) != rank
                    or not re.fullmatch(
                        r"[\da-f]+:[\da-f]{2}:[\da-f]{2}\.[\da-f]", pci_bus_id, re.I
                    )
                    or not Path(library).name.startswith("libstrumpack.so")
                    or "LU_block_kernel_batched" not in kernel
                ):
                    raise ValueError(
                        f"Invalid device factorization record for rank {rank}"
                    )
                if rank_devices.setdefault(rank, pci_bus_id) != pci_bus_id:
                    raise ValueError(
                        f"Rank {rank} changed physical device during the transient"
                    )
                if vendor is not None and not vendor.samefile(library):
                    raise ValueError(f"Rank {rank} used {library}, expected {vendor}")
                counts[phase, pci_bus_id] += 1
    devices = set(rank_devices.values())
    expected = {(phase, dev) for phase in enabled for dev in devices}
    if (enabled and len(devices) != 2) or set(counts) != expected:
        raise ValueError(f"Expected device LU for {enabled}, observed {dict(counts)}")
    return {
        phase: {dev: counts[phase, dev] for dev in sorted(devices)}
        for phase in ("nl0", "adjoint")
    }


def factor_policy_options(deck):
    """Read the original per-system options and prepare their GPU-off overrides."""
    sys.path.insert(0, str(APP.parents[1] / "python"))
    import pyhit

    root = pyhit.load(str(deck))
    preconditioner = next(
        node for node in root.children if node.name == "Preconditioning"
    )
    result = {}
    for node in preconditioner.children:
        keys = node["petsc_options_iname"].split()
        vals = node["petsc_options_value"].split()
        slot = keys.index("-mat_strumpack_gpu")
        if len(keys) != len(vals) or vals[slot] != "true":
            raise ValueError(f"Invalid STRUMPACK device options in {node.fullpath}")
        vals[slot] = "false"
        result[node.name] = (
            f"Preconditioning/{node.name}/petsc_options_value='" + " ".join(vals) + "'"
        )
    return result


def check_views(trial):
    """Check the actual MPI matrix and factor package for all six solves."""
    text = (trial / "moose.log").read_text()
    if "PETSC ERROR" in text or not (trial / "petsc.log").stat().st_size:
        raise ValueError("Missing clean PETSc execution and event logs")
    views = re.findall(
        r"^KSP Object: \((nl0|adjoint)_\)(.*?)(?=^KSP Object:|\Z)", text, re.M | re.S
    )
    for system in ("nl0", "adjoint"):
        members = [view for name, view in views if name == system]
        expected = (
            r"^ 2 MPI processes",
            r"type: gmres\b",
            r"type: lu\b",
            r"package used to perform factorization: strumpack\b",
            r"type: mpiaijcusparse\b",
        )
        if len(members) != 3 or any(
            not all(re.search(p, view) for p in expected) for view in members
        ):
            raise ValueError(
                f"{system} did not use distributed CUDA matrices and STRUMPACK LU "
                "in all three solves"
            )


def check(app, mpiexec, plugin, work):
    """Run both two-rank transients and check fields, gradients and actual LU."""
    original = HERE / "two_layer.i"
    deck = work / "strumpack.i"
    subprocess.run(
        [
            sys.executable,
            str(APP / "scripts/mariner_gpu_input.py"),
            str(original),
            str(deck),
            "--backend",
            "cuda",
            "--linear-solver",
            "strumpack",
        ],
        check=True,
    )

    cuda = Path(os.environ["CUDA_HOME"])
    tracer = work / "strumpack_factor_trace.so"
    petsc = subprocess.check_output(
        ["pkg-config", "--cflags", "--libs", "PETSc"], text=True
    )
    subprocess.run(
        [
            *shlex.split(os.getenv("MPICC", "mpicc")),
            "-std=c11",
            "-O2",
            "-fPIC",
            "-shared",
            "-I" + str(cuda / "include"),
            str(HERE / "strumpack_factor_trace.c"),
            *shlex.split(petsc),
            "-L" + str(cuda / "lib64"),
            "-L" + str(cuda / "lib"),
            "-lcudart",
            "-ldl",
            "-o",
            str(tracer),
        ],
        check=True,
    )

    mpi = [str(mpiexec), "-n", "2"]
    env = cuda_environment()
    reference = simulate(
        app, original, work / "reference", ["-vec_type", "standard"], env, mpi
    )
    vendor = None
    if os.getenv("MARINER_STRUMPACK_LIBRARY"):
        vendor = Path(os.environ["MARINER_STRUMPACK_LIBRARY"]).resolve(strict=True)
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(vendor.parent), env.get("LD_LIBRARY_PATH")))
        )
    # Preload into the two application ranks, leaving the MPI launcher unchanged.
    preload = os.pathsep.join(filter(None, (str(tracer), env.get("LD_PRELOAD"))))
    launcher = [*mpi, "env", "LD_PRELOAD=" + preload]
    options = [
        "-vec_type",
        "cuda",
        "-dll_prepend",
        str(plugin),
        "-nl0_ksp_view",
        "-adjoint_ksp_view",
    ]
    disabled_options = factor_policy_options(deck)
    for label, enabled in (
        ("strumpack", ("nl0", "adjoint")),
        ("forward-only", ("nl0",)),
        ("adjoint-only", ("adjoint",)),
        ("cpu-factor", ()),
    ):
        trial = work / label
        trace = work / ("kernel-trace" if label == "strumpack" else label + "-trace")
        trace.mkdir()
        settings = [
            option
            for system, option in disabled_options.items()
            if system not in enabled
        ]
        env["MARINER_STRUMPACK_TRACE"] = str(trace)
        computed = simulate(
            app,
            deck,
            trial,
            [*options, "-log_view", ":" + str(trial / "petsc.log"), *settings],
            env,
            launcher,
        )
        compare_histories(reference, computed)
        check_views(trial)
        print(
            json.dumps(
                {
                    "factor_policy": label,
                    "completed_batched_lu_by_system_and_pci_device": check_factors(
                        trace, vendor, enabled
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--app",
        type=Path,
        default=os.getenv(
            "BENCH_MOOSE", APP / ("combined-" + os.getenv("METHOD", "opt"))
        ),
    )
    p.add_argument(
        "--mpiexec",
        type=Path,
        default=os.getenv("BENCH_MPIEXEC", shutil.which("mpiexec")),
    )
    p.add_argument("--plugin", type=Path, default=os.getenv("MARINER_STRUMPACK_PLUGIN"))
    p.add_argument(
        "--work",
        type=Path,
        help="New directory in which to retain fields and GPU launch records.",
    )
    args = p.parse_args()
    if not args.mpiexec or not args.plugin:
        p.error("Provide the CUDA STRUMPACK PETSc adapter and its matching mpiexec")
    paths = [
        path.resolve(strict=True) for path in (args.app, args.mpiexec, args.plugin)
    ]
    if args.work:
        args.work.mkdir()
        check(*paths, args.work.resolve())
    else:
        with tempfile.TemporaryDirectory(prefix="mariner-strumpack-") as directory:
            check(*paths, Path(directory))
