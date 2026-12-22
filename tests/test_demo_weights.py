"""Offline tests of the public checkpoint downloader, using synthetic bytes only."""
import hashlib
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import demo_weights as weights


class Checkpoints(unittest.TestCase):
    data = b"demonstration"

    def _enter(self, cm):
        value = cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        return value

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "weights test.pt"
        self._enter(patch.dict(weights.SIZES, {self.dest.name: len(self.data)}))
        expected = hashlib.sha256(self.data).hexdigest()
        self._enter(patch.dict(weights.EXPECTED_SHA256, {self.dest.name: expected}))
        self._enter(patch.object(weights, "CHUNK", 5))
        self._enter(patch.object(weights.time, "sleep"))
        self.run_curl = self._enter(patch.object(weights.subprocess, "run"))
        self.run_curl.side_effect = self.reply

    def reply(self, args, **kwargs):
        dest = Path(args[args.index("--output") + 1])
        if "--range" in args:
            first, last = map(int, args[args.index("--range") + 1].split("-"))
            dest.write_bytes(self.data[first:last + 1])
            return CompletedProcess(args, 0, b"206")
        dest.write_bytes(self.data)
        return CompletedProcess(args, 0, b"200")

    def test_ranges_and_warm_cache(self):
        weights.checkpoint(self.dest)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertEqual(self.run_curl.call_count, 3)
        self.run_curl.reset_mock()
        weights.checkpoint(self.dest)
        weights.checkpoint(self.dest, offline=True)
        self.run_curl.assert_not_called()

    def test_offline_rejects_missing_and_corrupt_files(self):
        with self.assertRaisesRegex(RuntimeError, "online"):
            weights.checkpoint(self.dest, offline=True)
        self.dest.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(RuntimeError, "online"):
            weights.checkpoint(self.dest, offline=True)
        self.run_curl.assert_not_called()

    def test_resumes_partial_range(self):
        def drop(args, **kwargs):
            if "0-4" in args:
                Path(args[args.index("--output") + 1]).write_bytes(self.data[:2])
                return CompletedProcess(args, 28, b"206")
            return self.reply(args)
        self.run_curl.side_effect = drop
        weights.checkpoint(self.dest)
        self.assertEqual(self.dest.read_bytes(), self.data)
        self.assertTrue(any("2-4" in call.args[0] for call in self.run_curl.call_args_list))

    def test_full_file_fallback(self):
        def whole(args, **kwargs):
            if "--range" in args:
                return CompletedProcess(args, 63, b"200")
            return self.reply(args)
        self.run_curl.side_effect = whole
        weights.checkpoint(self.dest)
        self.assertEqual(self.dest.read_bytes(), self.data)

    def test_bad_digest_never_replaces_existing_file(self):
        self.dest.write_bytes(b"original")
        self.data = b"x" * len(self.data)
        with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
            weights.checkpoint(self.dest)
        self.assertEqual(self.dest.read_bytes(), b"original")
        self.assertFalse(list(self.dest.parent.rglob("*.chunk")))
