import json
import sys
import tempfile
import unittest
from pathlib import Path

AGENTS = Path(__file__).resolve().parents[1]
PROFILE = AGENTS / "power_profiles" / "mixed-eight-card.json"
sys.path.insert(0, str(AGENTS))
import hw_power  # noqa: E402

GTX_OC = {"index": 1, "name": "NVIDIA GeForce GTX 1060 6GB", "limit_w": 156.0, "default_w": 156.0,
          "min_w": 78.0, "max_w": 182.0}
GTX = {**GTX_OC, "index": 4, "limit_w": 120.0, "default_w": 120.0, "min_w": 60.0, "max_w": 140.0}
TI = {"index": 0, "name": "NVIDIA GeForce RTX 3090 Ti", "limit_w": 450.0, "default_w": 450.0,
      "min_w": 100.0, "max_w": 480.0}


class PowerTests(unittest.TestCase):
    def test_no_installed_policy_keeps_factory_caps(self):
        rules = hw_power.load_rules(Path("/nonexistent/power.json"), Path("/nonexistent/override.json"))
        self.assertEqual([hw_power.planned(c, rules) for c in (TI, GTX_OC, GTX)], [450.0, 156.0, 120.0])

    def test_1060s_by_default_limit_and_unknown_cards_keep_their_default(self):
        rules = hw_power.load_rules(PROFILE, Path("/nonexistent/override.json"))
        # standing caps (2026-10-21): the 3090 Ti at 350 W, every 1060 at 100 W, overclocked or not
        self.assertEqual([hw_power.planned(c, rules) for c in (TI, GTX_OC, GTX)], [350.0, 100.0, 100.0])

    def test_index_override_wins_and_values_are_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "power.json"
            path.write_text(json.dumps({"by_index": {"0": 400, "4": 20}}))
            rules = hw_power.load_rules(PROFILE, path)
        self.assertEqual(hw_power.planned(TI, rules), 400.0)
        self.assertEqual(hw_power.planned(GTX, rules), 60.0)       # below the card minimum: clamped
        self.assertEqual(hw_power.planned(GTX_OC, rules), 100.0)   # by_model still applies


    def test_temporary_override_until_boot_sits_on_top(self):
        with tempfile.TemporaryDirectory() as tmp:
            override = Path(tmp) / "power_override.json"
            override.write_text(json.dumps({"by_model": {"GTX 1060": {"156": 156, "120": 120}}}))
            rules = hw_power.load_rules(PROFILE, override)
        self.assertEqual([hw_power.planned(c, rules) for c in (TI, GTX_OC, GTX)], [350.0, 156.0, 120.0])


    def test_amd_vega_identity_and_pci_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gpu = root / "0000:0b:00.0"
            (gpu / "drm").mkdir(parents=True)
            (gpu / "drm" / "renderD134").touch()
            hwmon = gpu / "hwmon" / "hwmon0"
            hwmon.mkdir(parents=True)
            for name, value in {
                "vendor": "0x1002", "device": "0x687f", "subsystem_vendor": "0x1002",
                "subsystem_device": "0x0b36",
            }.items():
                (gpu / name).write_text(value)
            for name, value in {
                "power1_cap": "220000000", "power1_cap_default": "220000000",
                "power1_cap_min": "0", "power1_cap_max": "220000000",
            }.items():
                (hwmon / name).write_text(value)
            cards = hw_power.amd_cards(root)
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["pci_bus"], "0000:0b:00.0")
            self.assertEqual(cards[0]["device_key"], "1002:687f:1002:0b36")
            rules = hw_power.load_rules(PROFILE, Path("/nonexistent/override.json"))
            self.assertEqual(hw_power.planned_amd(cards[0], rules), 180.0)
            rules["by_amd_pci"]["0000:0b:00.0"] = 999
            self.assertEqual(hw_power.planned_amd(cards[0], rules), 220.0)

if __name__ == "__main__":
    unittest.main()
