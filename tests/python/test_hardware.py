"""Exercise OS inventory without a GPU runtime, PCI driver or tensor library."""

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from forest_p import _hardware as hw


class HardwareTests(unittest.TestCase):
    def test_linux_inventory_without_lspci_or_loaded_gpu_driver(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cpuinfo = root / "cpuinfo"
            cpuinfo.write_text("processor : 0\nmodel name : Test CPU\n")
            pci = root / "pci"
            pci.mkdir()
            display = pci / "0000:02:00.0"
            display.mkdir()
            for key, value in dict(vendor="0x10de", device="0x1234", **{"class": "0x030200"}).items():
                (display / key).write_text(value)
            audio = pci / "0000:02:00.1"
            audio.mkdir()
            (audio / "class").write_text("0x040300")
            with patch.object(hw.platform, "system", return_value="Linux"), patch.object(hw, "_CPUINFO", cpuinfo), \
                 patch.object(hw, "_PCI_DEVICES", pci), patch.object(hw.shutil, "which", return_value=None):
                result = hw.detect_hardware()
            self.assertEqual(result["cpu"]["name"], "Test CPU")
            self.assertEqual(result["gpus"], [dict(name="NVIDIA PCI device 0x1234", vendor="NVIDIA",
                                                  vendor_id="0x10de", device_id="0x1234", pci_address=display.name)])
            self.assertIsNone(result["gpu_probe_error"])
            self.assertEqual(json.loads(json.dumps(result)), result)

    def test_local_pci_database_adds_model_and_vendor(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            adapter = directory / "0000:00:03.0"
            adapter.mkdir()
            (adapter / "class").write_text("0x030000")
            data = "Slot:\t0000:00:03.0\nClass:\tVGA controller\nVendor:\tTest vendor\nDevice:\tTest GPU"
            with patch.object(hw, "_PCI_DEVICES", directory), patch.object(hw.shutil, "which", return_value="lspci"), \
                 patch.object(hw, "_output", return_value=data):
                gpus, error = hw._linux_gpus()
            self.assertIsNone(error)
            self.assertEqual((gpus[0]["name"], gpus[0]["vendor"]), ("Test GPU", "Test vendor"))

    def test_windows_keeps_each_adapter(self):
        rows = [dict(Name="Integrated", AdapterCompatibility="Intel"), dict(Name="Discrete", PNPDeviceID="GPU-1")]
        with patch.object(hw.platform, "system", return_value="Windows"), patch.object(hw, "_windows_cpu", return_value="CPU"), \
             patch.object(hw, "_output", return_value=json.dumps(rows)) as query:
            result = hw.detect_hardware()
        self.assertIn("Get-CimInstance Win32_VideoController", query.call_args.args[0][-1])
        self.assertEqual([g["name"] for g in result["gpus"]], ["Integrated", "Discrete"])
        self.assertEqual(result["gpus"][1]["pnp_device_id"], "GPU-1")
        self.assertIsNone(result["gpu_probe_error"])

    def test_mac_chip_and_display_are_independent(self):
        inventory = dict(SPHardwareDataType=[dict(chip_type="Apple M5")], SPDisplaysDataType=[])
        with patch.object(hw.platform, "system", return_value="Darwin"), patch.object(hw.platform, "machine", return_value="arm64"), \
             patch.object(hw, "_output", side_effect=lambda _: json.dumps(inventory)):
            result = hw.detect_hardware()
            self.assertEqual(result["cpu"], dict(name="Apple M5", available=True, architecture="arm64"))
            self.assertEqual(result["gpus"], [])
            self.assertIsNone(result["gpu_probe_error"])
            inventory["SPDisplaysDataType"].append({"_name": "Apple M5", "spdisplays_vendor": "sppci_vendor_Apple"})
            self.assertEqual(hw.detect_hardware()["gpus"], [dict(name="Apple M5", vendor="Apple")])

    def test_failed_queries_return_diagnostics(self):
        for side_effect in (subprocess.TimeoutExpired("system_profiler", 8), OSError("missing"), lambda _: "invalid"):
            with self.subTest(side_effect=side_effect), patch.object(hw.platform, "system", return_value="Darwin"), \
                 patch.object(hw, "_output", side_effect=side_effect):
                result = hw.detect_hardware()
            self.assertTrue(result["cpu"]["available"])
            self.assertEqual(result["gpus"], [])
            self.assertTrue(result["gpu_probe_error"])
