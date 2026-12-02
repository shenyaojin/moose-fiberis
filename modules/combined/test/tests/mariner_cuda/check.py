#!/usr/bin/env python3
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
app = here.parents[2]
args = shlex.split(os.environ.get("CXX", "c++"))
args.extend(
    ["-std=c++17", "-I" + str(app / "include/utils"), str(here / "element_check.C")]
)
if "--cuda" in sys.argv:
    lib = app / "contrib/mariner_cuda"
    args.extend(
        [
            "-DMARINER_CHECK_DEVICE",
            "-L" + str(lib),
            "-Wl,-rpath," + str(lib),
            "-lmarinerfe-" + os.environ.get("METHOD", "opt"),
        ]
    )
with tempfile.TemporaryDirectory(prefix="mariner-element-") as tmp:
    exe = Path(tmp) / "check"
    subprocess.run([*args, "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
