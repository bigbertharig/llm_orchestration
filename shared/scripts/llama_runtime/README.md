# llama-server Runtime Image

Standalone rigs read the default runtime image from the checked-in
`shared/model_library/model_library.json` field `registry.runtime_image`.
Use the [standalone setup](../../../docs/NEW_GPU_RIG.md) and inspect this
value before building. The reference fleet uses a managed catalog release
process described below. Its publishing tools are optional on the rig.

## Files

- `Dockerfile`: native `llama-server` image. Pins the llama.cpp tag and commit, CUDA `12.9.2`,
  and GPU architectures `61;86`. CUDA 12 is intentional: CUDA 13 removed support for the
  Pascal `sm_61` GTX 1060s. Change CUDA or the architectures only when the GPUs change.
- `build_image.sh <tag>`: build `llama-runtime:<tag>-candidate` for a llama.cpp release tag
- `smoke_runtime.py <image>`: load every model the roles and remote profiles use plus six-card Nemotron
  and split Mellum, one at a time; check chat + completions, Mellum decode, and per-card PCIe replays; results in `/mnt/shared/logs/runtime_upgrades/`
- `upgrade_runtime.sh`: the upgrade procedure below
- `run_runtime.sh`: start one runtime container (defaults to the registry image)
- `stop_runtime.sh`, `probe_runtime.sh`, `smoke_test.sh`: single-runtime helpers
- `entrypoint.sh`: stable binary entrypoint

## Upgrading llama.cpp

Verify local ownership and wait for an idle rig before building a separate
candidate. Review the smoke workload against the cards and models available.

```bash
cd ~/llm_orchestration/shared/scripts/llama_runtime
./upgrade_runtime.sh latest                  # highest numeric upstream b-tag
./upgrade_runtime.sh build bNNNNN             # llama-runtime:bNNNNN-candidate
./upgrade_runtime.sh smoke bNNNNN --model <new-model-id>
./upgrade_runtime.sh smoke bNNNNN --baseline /mnt/shared/logs/runtime_upgrades/<stable-receipt>.json
./upgrade_runtime.sh promote bNNNNN           # tag validated image locally; retain old image
```

The full smoke covers the active role and interactive models, six-card Nemotron and split
Mellum. A candidate Mellum run requires a stable-image baseline and fails below 70% of
its decode speed. Keep each JSON smoke receipt. The candidate model also needs a managed
`rigctl load-model` after promotion to validate the actual fit, offload and context.

This image is CUDA-only. AMD-only loads use the pinned Vulkan image; NVIDIA+AMD loads
use the separately packaged `llama-mixed-runtime` image. The Manager leaves the CUDA
registry image unset for those placements. The CUDA smoke certifies NVIDIA loads only.
A new model or upgrade intended for mixed placement needs a separately built mixed
image plus managed AMD-only and NVIDIA+AMD load, answer, placement, lease-release,
and power-guard receipts. See `docs/MANAGED_AMD_LIFECYCLE_20261202.md`; its mixed-image
build/distribution path is still experimental. After a CUDA promotion and
catalog sync, run a short managed route check on the unchanged AMD and mixed
images to catch control-plane routing mistakes:

```bash
python3 ~/llm-gateway/tools/rigctl.py load-model qwen2.5-coder:7b --gpus 3816 --ctx 8192 --use benchmark --json
# Verify the AMD Vulkan backend, observed placement, /v1/chat/completions answer, and guard.
python3 ~/llm-gateway/tools/rigctl.py unload <profile-from-load>
python3 ~/llm-gateway/tools/rigctl.py load-model qwen2.5-coder:14b --gpus 0,3816 --ctx 8192 --use benchmark --json
# Verify CUDA+Vulkan placement, answer, and guard.
python3 ~/llm-gateway/tools/rigctl.py unload <profile-from-load>
python3 ~/llm-gateway/tools/rigctl.py leases  # empty leases and claims
```

Keep the load receipts and image identity with the upgrade receipt. A mixed
image upgrade must certify its own candidate image before changing the
mixed-runtime pin.

## Optional managed catalog publication

For the reference fleet only, on the Pi, pin `shared/scripts/llama_runtime/Dockerfile` to the candidate tag and
revision, update `benchmarking/model_registry.json` `runtime_image`, then validate and
import the new library:

```bash
cd ~/benchmarking
python3 scripts/active/model_library.py export
python3 scripts/active/model_library.py check
python3 scripts/active/export_model_library.py sync
cd ~/llm_orchestration
BENCHMARKING_ROOT=~/benchmarking python3 shared/scripts/sync_model_library.py sync
BENCHMARKING_ROOT=~/benchmarking python3 shared/scripts/sync_model_library.py check
BENCHMARKING_ROOT=~/benchmarking python3 tools/generate_profiles.py
BENCHMARKING_ROOT=~/benchmarking python3 tools/generate_profiles.py --check
```

Deploy the four files in `shared/model_library/` to the rig's matching local checkout
(`model_library.json`, `model_tuning_profiles.json`, `models.catalog.json`,
`model_access.json`). The controller rereads the generated catalog when it changes.
Do not remove the old image until managed loads and smoke pass; rollback is restoring
the previous `runtime_image`, resyncing the library, and loading the retained image.

Smoke covers the models in use plus promotion-critical six-card Nemotron and split Mellum.
For Mellum, record a baseline with the current stable image and pass it to the candidate
smoke as `--baseline /mnt/shared/logs/runtime_upgrades/<stable-receipt>.json`. The
candidate requires this baseline and fails if Mellum decode is below 70% of it. This guards
against the upstream Mellum CUDA regression reported in
https://github.com/ggml-org/llama.cpp/issues/30704. The b11669 baseline on
2026-10-25 passed both: Nemotron six cards 201.8 s load, Mellum two 1060s
98.6 s load and 49.62 decode tok/s. Receipt:
`/mnt/shared/logs/runtime_upgrades/b11669_20261025_192107.json`. When a new build changes a model's behaviour, fix that model's settings in the registry
(example: b11669 needed `--reasoning off` instead of `--reasoning-budget 0` for Gemma 4).

## b12977 promotion receipt (2026-12-04)

Qwen4-35B-A3B Q4 failed on b11669 with an unknown `qwen4`
pre-tokenizer. The versioned b12977 CUDA candidate built successfully and
its Qwen4 smoke passed. The full existing-model smoke receipt is
`/mnt/shared/logs/runtime_upgrades/b12977-candidate_20261204_020800.json`:
15/16 passed. Qwen3.8 27B's thinking-enabled default exhausted the old
64-token litmus budget and returned empty `content`; the smoke runner now
allows 512 tokens for a profile with `--reasoning on`. Its targeted rerun
passed 1/1 at
`/mnt/shared/logs/runtime_upgrades/b12977-candidate_20261204_021022.json`,
giving passing evidence for all 16 models. Six-card Nemotron and split
Mellum passed; Mellum decoded at 52.47 tok/s, 1.057 times the b11669
baseline. The old b11669 image remains available for rollback.

After Pi registry/catalog synchronization, Qwen4 loaded through the manager
on GPU0 with 41/41 layers offloaded. The independent AMD-only and
NVIDIA+AMD managed route checks also passed; see
`docs/MANAGED_AMD_LIFECYCLE_20261202.md`. The shared-KV chat probe is a
separate advanced experiment: its current custom server and
`build_kv_chat_server.sh` are pinned to b11669, so rebuild and validate
that server against Qwen4-capable llama.cpp before using its chat formula.
