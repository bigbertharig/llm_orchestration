#!/usr/bin/env python3
"""Regression tests for llama runtime shell wrapper GPU argument handling."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "llama_runtime" / "run_runtime.sh"


class LlamaRuntimeScriptTests(unittest.TestCase):
    def _dry_run(self, gpus: str, *extra: str) -> str:
        with tempfile.TemporaryDirectory() as tmpdir:
            model = Path(tmpdir) / "model.gguf"
            model.write_text("stub", encoding="utf-8")
            proc = subprocess.run(
                [
                    "bash",
                    str(SCRIPT),
                    "--name",
                    "test-runtime",
                    "--model",
                    str(model),
                    "--port",
                    "11436",
                    "--gpus",
                    gpus,
                    "--dry-run",
                    *extra,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return proc.stdout.strip()

    def test_cuda_order_matches_split_even_when_card_sizes_differ(self):
        out = self._dry_run("device=3,1,2", "--tensor-split", "4,7,3")
        self.assertIn(r"CUDA_VISIBLE_DEVICES=GPU-at-index-3\,GPU-at-index-1\,GPU-at-index-2", out)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", self._dry_run("device=2"))
        self.assertNotIn("CUDA_VISIBLE_DEVICES", self._dry_run("none", "--image", "test"))

    def test_dry_run_quotes_multi_gpu_device_request_for_docker(self):
        out = self._dry_run("device=1,3")
        self.assertIn('--gpus \\"device=1\\,3\\"', out)

    def test_dry_run_keeps_single_gpu_device_request_unquoted(self):
        out = self._dry_run("device=2")
        self.assertIn("--gpus device=2", out)

    def test_dry_run_uses_the_model_library_image(self):
        library = SCRIPT.parents[2] / "model_library" / "model_library.json"
        if not library.is_file():
            self.skipTest("orchestration model library has not been synced")
        expected = __import__("json").loads(library.read_text(encoding="utf-8"))["registry"]["runtime_image"]
        out = self._dry_run("device=2")
        self.assertIn(expected, out)

    def test_amd_only_dry_run_exposes_only_selected_render_node(self):
        out = self._dry_run("none", "--render-node", "/dev/dri/renderD135",
                            "--runtime-devices", "Vulkan0", "--managed-gpu-ids", "5864",
                            "--image", "vulkan-test")
        self.assertNotIn("--gpus", out)
        self.assertIn("--device /dev/dri/renderD135:/dev/dri/renderD135", out)
        self.assertIn("--entrypoint /app/llama-server", out)
        self.assertIn("--device Vulkan0", out)
        self.assertIn("org.llm-orchestration.gpu-ids=5864", out)

    def test_mixed_dry_run_exposes_cuda_and_vulkan(self):
        out = self._dry_run("device=0", "--render-node", "/dev/dri/renderD135",
                            "--runtime-devices", "CUDA0,Vulkan0",
                            "--managed-gpu-ids", "0,5864", "--image", "mixed-test")
        self.assertIn("--gpus device=0", out)
        self.assertIn("NVIDIA_DRIVER_CAPABILITIES=compute", out)
        self.assertIn(r"--device CUDA0\,Vulkan0", out)

    def test_host_prompt_cache_is_off_by_default(self):
        self.assertIn("--cache-ram 0", self._dry_run("device=2"))

    def test_caller_sets_the_host_prompt_cache(self):
        out = self._dry_run("device=2", "--cache-ram", "2048")
        self.assertIn("--cache-ram 2048", out)
        self.assertNotIn("--cache-ram 0", out)

    def test_cache_in_extra_args_wins_over_the_floor(self):
        out = self._dry_run("device=2", "--extra-arg", "--cache-ram", "--extra-arg", "512")
        self.assertEqual(out.count("--cache-ram"), 1)
        self.assertIn("--cache-ram 512", out)


if __name__ == "__main__":
    unittest.main()
