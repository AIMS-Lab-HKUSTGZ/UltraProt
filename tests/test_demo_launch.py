"""Exercise platform routing without requiring multiple GPUs on the test host."""

import os
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import demo_launch as demo


class DemoLaunchTests(unittest.TestCase):
    @patch.object(demo.sys, "platform", "darwin")
    def test_apple_and_cpu_share_one_environment(self):
        for device in ("auto", "mps", "cpu"):
            self.assertEqual(demo.gpu_build(device), "mac")
        with self.assertRaisesRegex(ValueError, "macOS"):
            demo.gpu_build("cuda:0")

    @patch.object(demo.sys, "platform", "linux")
    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"})
    @patch.object(demo.shutil, "which", return_value="/usr/bin/nvidia-smi")
    @patch.object(demo.subprocess, "run")
    def test_driver_routing(self, query, which):
        for version, expected in (("11.8", "cpu"), ("12.6", "cu126"), ("12.8", "cu128"),
                                  ("13.0", "cu128"), ("N/A", "cpu")):
            with self.subTest(version=version):
                query.return_value = subprocess.CompletedProcess([], 0, "CUDA Version:  " + version)
                self.assertEqual(demo.gpu_build("auto"), expected)
        query.side_effect = subprocess.TimeoutExpired("nvidia-smi", 10)
        self.assertEqual(demo.gpu_build("auto"), "cpu")

    @patch.object(demo.sys, "platform", "win32")
    @patch.object(demo.shutil, "which", return_value=None)
    def test_windows_cpu_without_nvidia(self, which):
        self.assertEqual(demo.gpu_build("auto"), "cpu")
        with self.assertRaisesRegex(ValueError, "macOS"):
            demo.gpu_build("mps")

    @patch.object(demo.sys, "platform", "linux")
    @patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"})
    @patch.object(demo.shutil, "which")
    def test_hidden_cuda_and_explicit_cpu_skip_driver_probe(self, which):
        for arg in ("auto", "cpu"):
            self.assertEqual(demo.gpu_build(arg), "cpu")
        which.assert_not_called()

    @patch.object(demo, "run")
    def test_no_network_or_install_for_unprepared_offline_run(self, command):
        with tempfile.TemporaryDirectory() as temp, patch.object(demo, "STATE", Path(temp)):
            with self.assertRaisesRegex(ValueError, "online"):
                demo.setup("cpu", offline=True)
            command.assert_not_called()
