"""Device selection and reporting for the lightweight demo."""

import unittest
from unittest.mock import patch

import torch

from scripts.run_demo import default_device, device_label


class DemoDeviceTests(unittest.TestCase):
    def test_auto_selection(self):
        for cuda, mps, expected in [(True, True, "cuda:0"), (True, False, "cuda:0"),
                                    (False, True, "mps"), (False, False, "cpu")]:
            with self.subTest(cuda=cuda, mps=mps), \
                    patch.object(torch.cuda, "is_available", return_value=cuda), \
                    patch.object(torch.backends.mps, "is_available", return_value=mps):
                self.assertEqual(default_device(), expected)

    def test_summary_device_labels(self):
        self.assertEqual(device_label(torch.device("mps")), "Apple GPU (MPS)")
        self.assertEqual(device_label(torch.device("cpu")), "CPU")
        with patch.object(torch.cuda, "get_device_name", return_value="test GPU") as get_name:
            self.assertEqual(device_label(torch.device("cuda:1")), "test GPU")
            get_name.assert_called_once_with(torch.device("cuda:1"))


if __name__ == "__main__":
    unittest.main()
