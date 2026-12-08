#!/usr/bin/env python3
"""Check cuDSS reuse and forced refactorization against manufactured solutions."""
import argparse
import os
from pathlib import Path
import subprocess


def check(work, plugin):
    work.mkdir()
    prefix = Path(os.environ["PETSC_DIR"])
    exe = work / "cudss-reuse-test"
    subprocess.run([os.environ.get("MPICC", "mpicc"), str(Path(__file__).with_name("cudss_reuse.c")),
                    "-o", str(exe), "-I" + str(prefix / "include"), "-L" + str(prefix / "lib"),
                    "-Wl,-rpath," + str(prefix / "lib"), "-Wl,--allow-shlib-undefined", "-lpetsc"], check=True)
    env = dict(os.environ, MARINER_OBSERVE=str(work))
    with (work / "probe.log").open("x") as log:
        subprocess.run([str(exe), "-dll_prepend", str(plugin), "-probe_mariner_cudss_reuse", "true"],
                       cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    (record,) = (work / "cudss-reuse.tsv").read_text().splitlines()
    prefix, analyses, factors, solves, identical, changed, accepted, corrections, fallbacks = record.split("\t")
    observed = tuple(map(int, (analyses, factors, solves, identical, changed, accepted, fallbacks)))
    if prefix != "probe_" or observed != (2, 3, 5, 1, 2, 1, 1) or int(corrections) < 1:
        raise RuntimeError(f"Unexpected cuDSS operation counts: {record}")
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    args = parser.parse_args()
    check(args.work.resolve(), args.plugin.resolve(strict=True))
