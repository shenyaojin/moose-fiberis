#!/usr/bin/env python3
"""Check stream ownership in a CUDA-enabled SuperLU_DIST during forward and transpose solves."""

import argparse
import csv
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from check_app import APP, HERE


def verify_traces(directory):
    total = 0
    for trace in sorted(directory.glob("streams-*.tsv")):
        live = set()
        count = 0
        with trace.open() as stream:
            for operation, handle, status, caller in csv.reader(stream, delimiter="\t"):
                factor = Path(caller).name.startswith("libsuperlu_dist.so")
                if operation == "create" and factor:
                    if status != "0" or handle in live:
                        raise ValueError(f"{trace}: failed or duplicate CUDA stream allocation {handle}")
                    live.add(handle)
                    count += 1
                elif operation == "destroy" and (factor or handle in live):
                    if status != "0" or handle not in live:
                        raise ValueError(f"{trace}: invalid CUDA stream release {handle}")
                    live.remove(handle)
        if live:
            raise ValueError(f"{trace}: {len(live)} of {count} SuperLU_DIST streams still allocated")
        if count:
            print(f"{trace.name}: released all {count} SuperLU_DIST streams")
        total += count
    if not total:
        raise ValueError("SuperLU_DIST did not create any observable CUDA streams")


def run(work, app):
    kit = Path(os.environ["CUDA_HOME"])
    library = work / "stream_lifetime.so"
    subprocess.run(
        [*shlex.split(os.environ.get("CC", "cc")), "-std=c11", "-O2", "-shared", "-fPIC",
         "-I" + str(kit / "include"), str(HERE / "stream_lifetime.c"), "-ldl", "-pthread",
         "-o", str(library)], check=True
    )
    preload = os.pathsep.join(filter(None, [str(library), os.environ.get("LD_PRELOAD")]))
    env = dict(os.environ, MARINER_STREAM_TRACE=str(work), LD_PRELOAD=preload,
               SUPERLU_ACC_OFFLOAD="1", SUPERLU_ACC_SOLVE="0")
    subprocess.run(
        [sys.executable, str(HERE / "check_solver.py"), "--backend", "cuda", "--solver",
         "superlu-dist", "--app", str(app), "--work", str(work / "transient")],
        env=env, check=True
    )
    verify_traces(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=APP / ("combined-" + os.environ.get("METHOD", "opt")))
    parser.add_argument("--work", type=Path, help="Create a new directory to keep the trace and fields.")
    args = parser.parse_args()
    app = args.app.resolve(strict=True)
    if args.work:
        args.work.mkdir()
        run(args.work.resolve(), app)
    else:
        with tempfile.TemporaryDirectory(prefix="mariner-superlu-streams-") as directory:
            run(Path(directory), app)
