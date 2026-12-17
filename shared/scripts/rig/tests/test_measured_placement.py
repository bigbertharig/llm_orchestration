"""Exercise the public fit path with live admission inputs and offline evidence."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accelerator_policy
import fit
import model_fit
import schedule_preview


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.cards = [dict(index=i, total_mb=mb, used_mb=0, uuid=f"gpu-{i}", bus=f"0{i}:00.0")
                      for i, mb in enumerate((24576, 8192, 6144))]
        self.profile = dict(model="m", status="active", gguf_path="/models/m.gguf", profile="default",
                            runtime=dict(ctx_size=8192, batch_size=64, parallel=1))
        digest = hashlib.sha256(json.dumps(
            self.profile, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        shared = dict(schema="placement-evidence/1", status="validated", model="m", profile="default",
                      profile_sha256=digest, gguf="m.gguf", runtime_image="image", backend="cuda",
                      inventory_generation=accelerator_policy.inventory_generation(self.cards),
                      ctx=8192, ubatch=64, parallel=1, tensor_split=None, workload="interactive",
                      comparison_id="matched", samples=3, parity=True, quality=True, cleanup=True,
                      evidence="results/runtime_experiments/test/README.md",
                      source_receipt_sha256="a" * 64,
                      source_receipt="results/runtime_experiments/test/receipt.json")
        self.rows = [dict(shared, device_uids=[f"nvidia:gpu-{i}"], median_ms=t,
                          best_ms=t-1, worst_ms=t+1) for i, t in enumerate((100, 20))]
        self.registry = dict(runtime_image="image", models={"m": dict(
            status="active", profiles={"default": self.profile})}, placement_evidence=self.rows)
        self.library = SimpleNamespace(
            load_snapshot=lambda: dict(registry=self.registry, source_sha256="current"),
            resolve=lambda *args: self.profile)
        shape = fit.Shape("m", "llama", 16384, 8, [1024**3], [1024.0], [None], [0], 0, 0)
        mock = patch.object(fit, "shape_for", return_value=shape)
        mock.start()
        self.addCleanup(mock.stop)

    def preview(self, free=None, **options):
        return model_fit.preview({**dict(model="m", use="chat"), **options},
                                 library=self.library, cards=self.cards,
                                 free=self.cards if free is None else free,
                                 unavailable={}, host_available=20480)

    def test_published_evidence_ranks_only_verified_free_layouts(self):
        chosen = self.preview()
        self.assertEqual(chosen["gpus"], [1])
        self.assertEqual(chosen["estimated_response_seconds"], 0.02)
        self.assertEqual(chosen["placement_decision"]["basis"], "measured_interactive")
        self.assertEqual(chosen["placement_decision"]["control_gpus"], [0])
        self.assertEqual(self.preview(free=self.cards[:1])["gpus"], [0])
        self.assertEqual(self.preview(exclude_gpu_ids=[1])["gpus"], [0])
        self.assertEqual(self.preview(free=[self.cards[0], dict(self.cards[1], used_mb=8110)])["gpus"], [0])

    def test_hashed_pins_use_stable_identity_instead_of_card_index(self):
        for row in self.rows:
            row["device_uids"] = ["sha256:" + hashlib.sha256(row["device_uids"][0].encode()).hexdigest()]
        self.assertEqual(self.preview()["gpus"], [1])
        self.cards[1]["uuid"] = "replacement"
        self.assertEqual(self.preview()["gpus"], [0])

    def test_explicit_policy_and_runtime_override(self):
        self.assertEqual(self.preview(gpu_ids=[2])["gpus"], [2])
        self.assertEqual(self.preview(placement_policy="smallest_fit")["gpus"], [2])
        self.assertEqual(self.preview(use="benchmark")["gpus"], [2])
        self.assertEqual(self.preview(runtime_override=True)["gpus"], [0])
        self.assertEqual(self.preview(batch_size=128)["gpus"], [0])
        self.assertEqual(self.preview(cards=1)["gpus"], [2])
        self.assertEqual(self.preview(context_mode="max")["ctx"], 16384)
        self.assertEqual(self.preview(context_mode="max")["gpus"], [0])

    def test_metadata_and_quality_must_match(self):
        original = self.rows[1]
        for key, value in dict(quality=False, cleanup=False, parity=False, samples=2,
                               gguf="other", runtime_image="other", inventory_generation="stale",
                               parallel=True, ubatch=128, ctx=4096, comparison_id="other",
                               backend="vulkan", source_receipt_sha256="x", status="research",
                               device_uids=["legacy:0"], tensor_split="1", workload="other",
                               profile_sha256="wrong", best_ms=-1, median_ms=float("nan"),
                               worst_ms=float("inf")).items():
            with self.subTest(key=key):
                self.rows[1] = dict(original, **{key: value})
                self.assertEqual(self.preview()["gpus"], [0])

    def test_no_overlapping_or_duplicate_trials(self):
        self.rows[1]["worst_ms"] = 99
        self.assertEqual(self.preview()["placement_decision"]["reason"], "overlapping_measurements")
        self.rows.append(self.rows[1].copy())
        self.assertEqual(self.preview()["placement_decision"]["reason"], "duplicate_measurement")

    def test_schedule_preserves_preferred_decision_through_pinned_probes(self):
        preview = schedule_preview.build_preview(
            {"workloads": [{"id": "chat", "model": "m", "use": "chat"}]},
            library=self.library, cards=self.cards, free=self.cards, unavailable={},
            host_available=20480, loads_admitted=True, guard_level="normal",
            boot_id="test", plan_version=1, mode="idle", observed_at="now", load_history=[])
        preferred = preview["workloads"][0]["alternatives"][0]
        self.assertEqual(preferred["gpus"], [1])
        self.assertTrue(preferred["orchestration_preferred"])
        self.assertEqual(preferred["placement_decision"]["basis"], "measured_interactive")
        self.assertEqual(preferred["estimated_response_seconds"], 0.02)
        self.assertEqual(preferred["estimated_load_seconds"], 60.0)

    def test_profile_drift(self):
        self.profile["extra_args"] = ["--some-new-setting"]
        self.assertEqual(self.preview()["gpus"], [0])
