#!/usr/bin/env python3
# This file is part of the MOOSE framework
# https://mooseframework.inl.gov
#
# All rights reserved, see COPYRIGHT for full restrictions
# https://github.com/idaholab/moose/blob/master/COPYRIGHT
#
# Licensed under LGPL 2.1, please see LICENSE for details
# https://www.gnu.org/licenses/lgpl-2.1.html

import os
from pathlib import Path
import subprocess
import tempfile
import unittest
import mooseutils


class Test(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        repo = Path(temp.name)
        cls.locations = [repo / "solver", repo / "postprocess"]
        for path in cls.locations:
            path.mkdir()
        (cls.locations[0] / "solver.C").write_text("int solve() { return 0; }\n")
        (cls.locations[1] / "analysis.py").write_text("print('done')\n")
        env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        for args in (
            ["init", "-q"],
            ["add", "."],
            [
                "-c",
                "user.name=Test Contributor",
                "-c",
                "user.email=test@example.org",
                "commit",
                "-qm",
                "Track files in two languages",
            ],
        ):
            subprocess.run(["git", *args], cwd=repo, env=env, check=True)

    def testLocationFolders(self):
        out = mooseutils.check_output(
            ["./authors.py", *self.locations, "-j", "1"],
            cwd=os.path.join(mooseutils.git_root_dir(), "scripts"),
        )
        self.assertIn("Test Contributor", out)
        self.assertIn("C++", out)
        self.assertIn("Python", out)
        self.assertIn("Input", out)
        self.assertIn("Markdown", out)
        self.assertIn("Make", out)
        self.assertIn("YAML", out)
        self.assertIn("Total", out)
        self.assertIn("TOTAL", out)

    def testLanguage(self):
        out = mooseutils.check_output(
            ["./authors.py", *self.locations, "-j", "1", "-l", "Python"],
            cwd=os.path.join(mooseutils.git_root_dir(), "scripts"),
        )
        self.assertIn("Test Contributor", out)
        self.assertNotIn("C++", out)
        self.assertIn("Python", out)
        self.assertNotIn("Input", out)
        self.assertNotIn("Markdown", out)
        self.assertNotIn("Make", out)
        self.assertNotIn("YAML", out)
        self.assertIn("Total", out)
        self.assertIn("TOTAL", out)


if __name__ == "__main__":
    unittest.main(verbosity=2, buffer=True)
