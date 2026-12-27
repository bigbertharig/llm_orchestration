"""Rig-owned fit: library status, validated Strata layout, and live card choice."""

from __future__ import annotations

import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fit
import model_fit
import observations
import rig
import schedule_preview


def test_runtime_specific_calibration():
    assert fit._compatible({}, "current")
    assert fit._compatible({"runtime_image": "current"}, "current")
    for row in ({"placement": "strata"}, {"engine": "magnitude"},
                {"runtime_image": "different"}, {"runtime_backend": "vulkan"}):
        assert not fit._compatible(row, "current")


class Library:
    def __init__(self, status="active", strata=None):
        self.entry = {
            "gguf": "model.gguf", "status": status, "profiles": {
                "default": {"runtime": {"ctx_size": 8192, "batch_size": 64},
                            "context_bounds": {"min": 4096, "max": 16384}}},
            "model_size_bytes": 3 * 1024**3,
        }
        if strata:
            self.entry["strata"] = strata

    def load_snapshot(self):
        return {"source_sha256": "revision", "registry": {
            "models": {"m": self.entry}, "runtime_image": "llama-test"}}

    def resolve(self, model, profile, registry):
        entry = registry["models"][model]
        return {"model": model, "profile": profile, "status": entry["status"],
                "gguf_path": "/fake/model.gguf", **entry["profiles"][profile]}


CARDS = [{"index": 0, "total_mb": 24576, "used_mb": 0},
         {"index": 1, "total_mb": 6144, "used_mb": 0}]


class ModelFitTests(unittest.TestCase):
    def test_rig_backend_timestamps_are_explicit_utc(self):
        self.assertTrue(rig.now_iso().endswith("+00:00"))

    def test_schedule_preview_exposes_revisioned_orchestration_alternatives(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        history = [{"kind": "load", "model": "m", "source": "model.gguf",
                    "gpus": [1], "seconds": 12.0}]
        with patch.object(fit, "shape_for", return_value=shape):
            result = schedule_preview.build_preview(
                {"workloads": [{"id": "model_m", "model": "m", "use": "benchmark"}]},
                library=Library(), cards=CARDS, free=CARDS[1:], unavailable={0: "leased"},
                host_available=8192, loads_admitted=True, guard_level="normal",
                boot_id="boot-a", plan_version=7, mode="bench",
                observed_at="2026-11-21T00:00:00+00:00", load_history=history)
        self.assertEqual(result["schema"], "rig-scheduling-preview/1")
        self.assertEqual(result["constraints"]["hardware_authority"], "orchestration")
        self.assertTrue(result["admission_required_at_execution"])
        self.assertTrue(result["revision"].startswith("sha256:"))
        alternatives = result["workloads"][0]["alternatives"]
        solo = next(row for row in alternatives if row["gpus"] == [1])
        self.assertTrue(solo["currently_available"])
        self.assertEqual((solo["estimated_load_seconds"], solo["load_estimate_basis"]),
                         (12.0, "measured_layout"))
        self.assertFalse(next(row for row in alternatives if row["gpus"] == [0])["currently_available"])

    def test_schedule_preview_revision_changes_with_hardware_state(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        common = dict(library=Library(), cards=CARDS, host_available=8192,
                      loads_admitted=True, guard_level="normal",
                      boot_id="boot-a", plan_version=7, mode="bench",
                      observed_at="2026-11-21T00:00:00+00:00", load_history=[])
        request = {"workloads": [{"id": "m", "model": "m"}]}
        with patch.object(fit, "shape_for", return_value=shape):
            first = schedule_preview.build_preview(request, free=CARDS, unavailable={}, **common)
            second = schedule_preview.build_preview(request, free=CARDS[1:], unavailable={0: "leased"}, **common)
        self.assertNotEqual(first["revision"], second["revision"])

    def test_imported_strata_recipes_keep_tested_gpu_layout(self):
        library = rig.orchestration_model_library
        for model in ("qwen3.6:35b-a3b-xl", "qwen3.8-flash-next:q2_0"):
            result = model_fit.preview({"model": model, "use": "benchmark", "engine": "strata",
                                        "ctx": 8192}, library=library, cards=CARDS, free=CARDS,
                                       unavailable={}, host_available=18000)
            self.assertEqual(result["gpus"], [0])
            self.assertEqual(result["strata"]["validated_gpu_ids"], [0])

    def test_fit_observation_records_rig_local_receipt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(observations, "PATH", str(Path(tmp) / "loads.jsonl")):
                code = rig.cmd_fit_observation(SimpleNamespace(row=json.dumps({
                    "kind": "load", "source": "model.gguf", "model": "m", "n_ctx": 8192})))
                self.assertEqual(code, 0)
                self.assertEqual(list(observations.rows())[0]["n_ctx"], 8192)

    def test_candidate_is_available_for_benchmark_only(self):
        lib = Library(status="candidate", strata={"only": True, "validated_gpu_ids": [0],
                                                    "max_context": 8192, "min_host_available_mb": 1024})
        with self.assertRaisesRegex(model_fit.ModelFitError, "not approved"):
            model_fit.preview({"model": "m", "use": "chat"}, library=lib,
                              cards=CARDS, free=CARDS, unavailable={}, host_available=8192)
        result = model_fit.preview({"model": "m", "use": "benchmark"}, library=lib,
                                   cards=CARDS, free=CARDS, unavailable={}, host_available=8192)
        self.assertEqual(result["gpus"], [0])
        self.assertEqual(result["source_sha256"], "revision")

    def test_strata_rejects_unvalidated_or_busy_card(self):
        lib = Library(strata={"only": True, "validated_gpu_ids": [0],
                              "max_context": 8192, "min_host_available_mb": 1024})
        with self.assertRaisesRegex(model_fit.ModelFitError, "validated Strata placement"):
            model_fit.preview({"model": "m", "gpu_ids": [1]}, library=lib,
                              cards=CARDS, free=CARDS, unavailable={}, host_available=8192)
        with self.assertRaisesRegex(model_fit.ModelFitError, "no capacity"):
            model_fit.preview({"model": "m"}, library=lib, cards=CARDS,
                              free=CARDS[1:], unavailable={0: "leased"}, host_available=8192)

    def test_parallel_fit_charges_each_window_and_recurrent_state_once(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [1024], [2 * 1024**2], 0, 0)
        def preview(n):
            return model_fit.preview({"model": "m", "use": "chat", "parallel": n},
                                     library=Library(), cards=CARDS, free=CARDS,
                                     unavailable={}, host_available=8192)
        with patch.object(fit, "shape_for", return_value=shape):
            one, four = preview(1), preview(4)
            self.assertEqual(four["per_slot_ctx"], 2048)
            self.assertEqual(four["cards"][0]["weights_mb"], one["cards"][0]["weights_mb"])
            self.assertEqual(four["cards"][0]["kv_mb"], 12)
            self.assertEqual(one["cards"][0]["kv_mb"], 3)
            self.assertEqual(shape.fixed_state, [2 * 1024**2])
            for n in (True, 0, 8193):
                with self.assertRaises(model_fit.ModelFitError):
                    preview(n)

    def test_ordinary_fit_uses_live_free_cards(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        with patch.object(fit, "shape_for", return_value=shape):
            result = model_fit.preview({"model": "m", "use": "chat"}, library=Library(),
                                       cards=CARDS, free=CARDS[1:], unavailable={0: "leased"},
                                       host_available=8192)
        self.assertTrue(result["fits"])
        self.assertEqual(result["gpus"], [1])

    def test_auto_fit_uses_amd_when_it_is_the_available_card(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        amd = {"index": 3816, "total_mb": 8176, "used_mb": 0, "vendor": "amd"}
        with patch.object(fit, "shape_for", return_value=shape):
            result = model_fit.preview({"model": "m", "use": "chat"}, library=Library(),
                                       cards=[*CARDS, amd], free=[amd],
                                       unavailable={0: "leased", 1: "leased"},
                                       host_available=8192)
        self.assertEqual(result["gpus"], [3816])
        self.assertEqual(result["runtime_backend"], "vulkan")

    def test_explicit_mixed_fit_reports_backend_for_managed_load(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        amd = {"index": 3816, "total_mb": 8176, "used_mb": 0, "vendor": "amd"}
        with patch.object(fit, "shape_for", return_value=shape):
            result = model_fit.preview({"model": "m", "use": "benchmark",
                                        "gpu_ids": [0, 3816]}, library=Library(),
                                       cards=[*CARDS, amd], free=[*CARDS, amd],
                                       unavailable={}, host_available=8192)
        self.assertEqual(result["gpus"], [0, 3816])
        self.assertEqual(result["runtime_backend"], "cuda_vulkan")

    def test_backend_follows_declared_capability_instead_of_vendor_branch(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        card = {"device_id": 77, "capacity_mb": 8192, "used_mb": 0,
                "vendor": "future-vendor", "runtime_backends": ["vulkan"]}
        with patch.object(fit, "shape_for", return_value=shape):
            result = model_fit.preview({"model": "m", "use": "benchmark", "gpu_ids": [77]},
                                       library=Library(), cards=[card], free=[card],
                                       unavailable={}, host_available=8192)
        self.assertEqual(result["gpus"], [77])
        self.assertEqual(result["runtime_backend"], "vulkan")

    def test_excluded_card_is_not_chosen_for_alternative_fit(self):
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0],
                          [None], [0], 0, 0)
        with patch.object(fit, "shape_for", return_value=shape):
            result = model_fit.preview({"model": "m", "exclude_gpu_ids": [1]},
                                       library=Library(), cards=CARDS, free=CARDS,
                                       unavailable={}, host_available=8192)
        self.assertEqual(result["gpus"], [0])


if __name__ == "__main__":
    unittest.main()
