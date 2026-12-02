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
import unittest
import mock
import tempfile
import subprocess
import mooseutils

# from mooseutils.gitutils import git_submodule_info


class Test(unittest.TestCase):
    def testIsGitRepo(self):
        loc = os.path.dirname(__file__)
        self.assertTrue(mooseutils.git_is_repo(loc))

        loc = tempfile.mkdtemp()
        self.assertFalse(mooseutils.git_is_repo(loc))
        os.rmdir(loc)

    @unittest.skipIf(not mooseutils.git_is_repo(), "Not a Git repository")
    def testGitCommit(self):
        c = mooseutils.git_commit()
        self.assertEqual(len(c), 40)

    @unittest.skipIf(not mooseutils.git_is_repo(), "Not a Git repository")
    def testGitLsFiles(self):
        files = mooseutils.git_ls_files()
        self.assertIn(os.path.abspath(__file__), files)

    @unittest.skipIf(not mooseutils.git_is_repo(), "Not a Git repository")
    def testGitRootDir(self):
        root = mooseutils.git_root_dir()
        self.assertEqual(
            root,
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")),
        )

    @unittest.skipIf(not mooseutils.git_is_repo(), "Not a Git repository")
    def testGitSubmoduleInfo(self):
        root = mooseutils.git_root_dir()
        status = mooseutils.git_submodule_info(root)
        self.assertIn("large_media", status)
        self.assertIn("libmesh", status)
        self.assertIn("petsc", status)
        self.assertEqual(len(status["large_media"]), 3)
        self.assertEqual(len(status["libmesh"]), 3)
        self.assertEqual(len(status["petsc"]), 3)

    @mock.patch("subprocess.call")
    @mock.patch("mooseutils.gitutils.git_submodule_info")
    @unittest.skipIf(not mooseutils.git_is_repo(), "Not a Git repository")
    def testGitInitSubmodule(self, status_func, call_func):
        status_func.return_value = {"test": "-"}

        root = mooseutils.git_root_dir()
        # Test default (without progress output)
        mooseutils.git_init_submodule("test", root)

        status_func.assert_called_with(root)
        call_func.assert_called_with(
            ["git", "submodule", "update", "--init", "test"], cwd=root
        )

        # Test with progress output
        mooseutils.git_init_submodule("test", root, True)

        status_func.assert_called_with(root)
        call_func.assert_called_with(
            ["git", "submodule", "update", "--init", "--progress", "test"], cwd=root
        )

    def testGitVersion(self):
        ver = mooseutils.git_version()
        self.assertEqual(len(ver), 3)
        self.assertIsInstance(ver[0], int)
        self.assertIsInstance(ver[1], int)
        self.assertIsInstance(ver[2], int)

    @mock.patch("re.search")
    def testGitVersion2(self, re_func):
        re_func.return_value = None
        with self.assertRaises(SystemError):
            ver = mooseutils.git_version()

    def testGitLocalPath(self):
        filename = os.path.abspath(__file__)
        local = mooseutils.git_localpath(filename)
        self.assertEqual(local, "python/mooseutils/tests/test_gitutils.py")

    @mock.patch("subprocess.run")
    def testGitRepo(self, mock_out):
        mock_out.return_value.stdout = (
            "origin git@github.com:aeslaughter/moose.git (fetch)\n"
            "origin git@github.com:aeslaughter/moose.git (push)\n"
            "upstream git@github.com:idaholab/moose.git (fetch)"
            "upstream git@github.com:idaholab/moose.git (push)"
        )

        url = mooseutils.git_repo(os.path.dirname(__file__))
        self.assertEqual(url, "https://github.com/idaholab/moose")

        url = mooseutils.git_repo(os.path.dirname(__file__), remotes=["origin"])
        self.assertEqual(url, "https://github.com/aeslaughter/moose")

        with self.assertRaises(OSError) as e:
            mooseutils.git_repo("wrong")
        self.assertEqual(
            str(e.exception), "The supplied location must be a directory: wrong"
        )

        with self.assertRaises(OSError) as e:
            mooseutils.git_repo(os.path.dirname(__file__), remotes=["wrong"])
        self.assertEqual(
            str(e.exception), "Unable to locate a remote with the name(s): wrong"
        )

    def testGitIsConfig(self):
        with mock.patch(
            "mooseutils.check_output", return_value="moosetest"
        ) as mock_check_output:
            self.assertTrue(
                mooseutils.git_is_config("user.name", "moosetest", "/working/dir")
            )
        mock_check_output.assert_called_with(
            ["git", "config", "--get", "user.name"], cwd="/working/dir"
        )

    def testGitIsBranch(self):
        with mock.patch(
            "mooseutils.check_output", side_effect=["true", "main"]
        ) as mock_check_output:
            self.assertTrue(mooseutils.git_is_branch("main", "/working/dir"))
        mock_check_output.assert_called_with(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd="/working/dir"
        )

        with mock.patch(
            "mooseutils.check_output", side_effect=["false"]
        ) as mock_check_output:
            self.assertFalse(mooseutils.git_is_branch("main", "/working/dir"))
        mock_check_output.assert_called_once()


class TestLocalGitHistory(unittest.TestCase):
    """Use a real merge with two known contributors in a repository outside the checkout."""

    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.repo = Path(temp.name)
        cls.notes = cls.repo / "notes.txt"

        def git(*args, contributor="River One"):
            env = dict(
                os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"
            )
            return subprocess.check_output(
                [
                    "git",
                    "-c",
                    f"user.name={contributor}",
                    "-c",
                    "user.email=test@example.org",
                    *args,
                ],
                cwd=cls.repo,
                env=env,
                text=True,
            ).strip()

        git("init", "-q", "-b", "main")
        cls.notes.write_text("first line\n\nmiddle line\nlast line\n")
        git("add", "notes.txt")
        git("commit", "-qm", "Initial line history")
        cls.initial = git("rev-parse", "HEAD")

        git("checkout", "-qb", "feature")
        cls.notes.write_text("first line\n\nmiddle line\nfeature line\n")
        git("commit", "-qam", "Edit the last line", contributor="Lane Two")
        cls.feature = git("rev-parse", "HEAD")

        git("checkout", "-q", "main")
        cls.notes.write_text("main line\n\nmiddle line\nlast line\n")
        git("commit", "-qam", "Edit the first line")
        cls.main_parent = git("rev-parse", "HEAD")
        git("merge", "-q", "--no-ff", "-m", "Join the two edits", "feature")

    def testGitCommitMessage(self):
        self.assertEqual(
            mooseutils.git_commit_message(self.initial, self.repo),
            "Initial line history",
        )

    def testGitMergeCommits(self):
        self.assertEqual(
            mooseutils.git_merge_commits(self.repo), [self.main_parent, self.feature]
        )

    def testGitAuthors(self):
        self.assertCountEqual(
            mooseutils.git_authors(self.notes), ["River One", "Lane Two"]
        )
        with self.assertRaises(OSError):
            mooseutils.git_authors(self.repo / "missing")

    def testCommitters(self):
        self.assertEqual(
            mooseutils.git_committers(self.notes), {"River One": 3, "Lane Two": 1}
        )
        self.assertEqual(
            mooseutils.git_committers(self.notes, "--merges"), {"River One": 1}
        )
        self.assertEqual(
            mooseutils.git_committers(self.notes, ["--merges"]), {"River One": 1}
        )
        with self.assertRaises(OSError):
            mooseutils.git_committers(self.repo / "missing")

    def testGitLines(self):
        self.assertEqual(
            mooseutils.git_lines(self.notes), {"River One": 2, "Lane Two": 1}
        )
        self.assertEqual(
            mooseutils.git_lines(self.notes, blank=True),
            {"River One": 3, "Lane Two": 1},
        )


if __name__ == "__main__":
    unittest.main(verbosity=2, buffer=True)
