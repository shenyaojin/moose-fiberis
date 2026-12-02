#!/usr/bin/env python3
# This file is part of the MOOSE framework, licensed under LGPL 2.1.
"""Exercise CIVET HTTP downloads and result parsing against a local, controlled job archive."""
import collections
import functools
import http.server
import io
from pathlib import Path
import shutil
import tarfile
import tempfile
import threading
import unittest
import urllib.error

from mooseutils import civet_results as civet


class Handler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        with self.server.count_lock:
            self.server.requests[self.path] += 1
        super().do_GET()


class TestCivetArchive(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.cache = root / "cache"
        site = root / "site"
        pages = site / "sha_events" / "test" / "moose"
        pages.mkdir(parents=True)
        (pages / "test-commit").write_text('<div id="job_23"></div><div id="job_17"></div>')
        self.archives = site / "job_results"
        self.archives.mkdir()
        self.archive = self.archives / "17"
        with tarfile.open(self.archive, "w:gz") as tar:
            self.add_recipe(
                tar,
                "local_recipe",
                "$ ./run_tests -p 2\n"
                "[0.25s] OK local:kernels/diffusion.test [recover,threaded]\n"
                "FAIL local:kernels/rejected.test FAILED (EXIT CODE 1)\n"
                "--------------------\n"
                "OK local:kernels/after_summary.test\n",
            )
            self.add_recipe(tar, "setup", "Compiling the application.\n")
            self.add_recipe(tar, "interrupted", "$ ./run_tests -p 2\nOK partial.test\n")

        server = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), functools.partial(Handler, directory=site)
        )
        server.requests = collections.Counter()
        server.count_lock = threading.Lock()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.server = server
        self.site = f"http://127.0.0.1:{server.server_port}"

    @staticmethod
    def add_recipe(archive, recipe, text):
        data = text.encode()
        entry = tarfile.TarInfo(f"results_17_local/{recipe}")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))

    def jobs(self):
        return civet._get_remote_civet_jobs(
            ["test-commit"], self.site, "test/moose", cache=str(self.cache)
        )

    def test_download_cache_and_missing_job(self):
        complete, missing = self.jobs()
        self.assertEqual([complete.number, missing.number], [17, 23])
        self.assertEqual(complete.status, civet.JobFileStatus.DOWNLOAD)
        self.assertEqual(Path(complete.filename).read_bytes(), self.archive.read_bytes())
        self.assertEqual(missing.status, civet.JobFileStatus.FAIL)
        self.assertFalse(Path(missing.filename).exists())
        self.archive.unlink()
        cached, missing_again = self.jobs()
        self.assertEqual(cached.status, civet.JobFileStatus.CACHE)
        self.assertEqual(missing_again.status, civet.JobFileStatus.FAIL)
        self.assertEqual(self.server.requests["/job_results/17"], 1)
        self.assertEqual(self.server.requests["/job_results/23"], 2)

    def test_public_result_fields_and_filter(self):
        options = dict(local=None, hashes=["test-commit"], site=(self.site, "test/moose"),
                       cache=str(self.cache))
        database = civet.get_civet_results(**options)
        self.assertEqual(set(database), {"kernels/diffusion.test", "kernels/rejected.test"})
        self.assertEqual(
            database["kernels/diffusion.test"][17],
            [civet.Test("local_recipe", "OK", ["recover", "threaded"], "", 0.25, self.site)],
        )
        self.assertEqual(database["kernels/rejected.test"][17],
                         [civet.Test("local_recipe", "FAIL", None, "FAILED (EXIT CODE 1)", None, self.site)])
        filtered = civet.get_civet_results(possible={"OK"}, **options)
        self.assertEqual(set(filtered), {"kernels/diffusion.test"})

    def test_local_archive_and_missing_event(self):
        local = self.archives.parent / "local-files"
        local.mkdir()
        shutil.copyfile(self.archive, local / "results_17_local.tar.gz")
        parsed = civet.get_civet_results(local=local, site=(self.site, "test/moose"))
        self.assertEqual(parsed["kernels/diffusion.test"][17][0].recipe, "local_recipe")
        with self.assertRaises(urllib.error.HTTPError) as error:
            civet._get_remote_civet_jobs(
                ["missing-event"], self.site, "test/moose", cache=str(self.cache)
            )
        self.addCleanup(error.exception.close)
        self.assertEqual(error.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
