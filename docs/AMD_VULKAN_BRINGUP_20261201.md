# AMD Vulkan bringup on the mixed GPU rig (2026-12-01)

This is an experimental hardware/runtime acceptance result. It does not make AMD cards available to the managed Orchestration controller or Gateway offers.

Update (2026-12-02): [mixed AMD/NVIDIA card behavior](MIXED_GPU_CARD_BEHAVIOR_20261202.md) now demonstrates one native Vulkan llama process using both vendors, plus independent chats on isolated cards. The implementation steps below describe the original 2026-12-01 bringup state; explicit managed AMD and cross-vendor lifecycle loads now pass; see [the managed lifecycle receipt](MANAGED_AMD_LIFECYCLE_20261202.md). Automatic Manager fit remains pending.

## Host and runtime

- The host runs Ubuntu 25.10. Two RX Vega 64 cards (PCI `0b:00.0` and `13:00.0`) bind to the kernel `amdgpu` driver and expose `/dev/dri/renderD133` and `/dev/dri/renderD134`. Each reports 8,573,157,376 bytes of VRAM through sysfs.
- Mesa RADV 25.2.8 was already installed. `vulkan-tools` was added; `vulkaninfo --summary` sees both Vegas alongside the four NVIDIA cards. `nvidia-smi -L` still sees all four NVIDIA cards. No driver replacement or reboot was needed.
- The trial used the official `ghcr.io/ggml-org/llama.cpp:server-vulkan` image at digest `sha256:7c03885f657cc7a4bdf0202f57fde8d5419ab3f1ce409a3a2d631cd689778660` (llama.cpp build 12888, commit `713fee7fb`). Only selected AMD render nodes were passed to the containers; the server listened on loopback.
- The managed rig was idle before and after testing. These direct containers were an Orchestration bringup probe because the current hardware inventory and lease API enumerate NVIDIA devices only. They were stopped after the checks. They are not an admitted production load path.

## Results

| Case | Model and placement | Observed result |
|---|---|---|
| One Vega | Qwen3 1.7B Q4 on `renderD133`, Vulkan0, context 4096 | Ready; 29/29 layers on Vulkan0, 1050 MiB model buffer. Chat answered `4` to 2+2. |
| Two Vegas | Qwen2.5 Coder 14B Q4 on `renderD133` and `renderD134`, Vulkan0/Vulkan1, equal tensor split, context 4096 | Ready; 49/49 layers on GPU, model buffers 3917 and 4231 MiB, KV buffers 400 and 368 MiB. Chat answered `156` to 12x13. |

The 14B GGUF is 8,988,111,072 bytes, larger than either card's VRAM. Its first load took about 158 seconds, including reading from the shared archive and runtime initialization. That time is not a comparable throughput benchmark. Both cases passed the existing Benchmarking `benchmark-endpoint/1` exact-match runner, one case each. The configs, datasets, result JSON, and runtime logs are in `../../benchmarking/results/runtime_experiments/amd_vulkan_bringup_20261201/` in the sibling repository.

## Implementation boundary

Keep one Orchestration control plane. Driver coexistence and both Vulkan loads establish that a repository fork is unnecessary for this host. The current code still needs an AMD accelerator adapter and a Vulkan runtime adapter before managed loads:

1. Inventory and telemetry must use stable vendor-qualified device IDs and PCI identity. NVIDIA indices and Vulkan indices are different namespaces. Discover AMD render nodes and capabilities; reject unavailable telemetry instead of applying NVIDIA defaults.
2. Admission, claims, leases, and receipts must name those stable devices and recheck availability under one rig-owned lock. Keep the existing NVIDIA path behavior during extraction. Do not expose AMD cards as CUDA `gpu_ids`.
3. Runtime launch must pass selected `/dev/dri/renderD*` nodes, use the Vulkan image and explicit llama.cpp `--device` ordering, disable host prompt cache by default, and verify actual layer/VRAM placement and readiness. The current `docker --gpus`, CUDA naming, load-log parser, power service, and guard are NVIDIA-specific.
4. A mixed-vendor request needs explicit capability/refusal semantics. Do not promise cross-vendor tensor splits from this same-vendor test. Apple unified memory needs a separate resource model through the same contract.
5. After deterministic adapter and lifecycle tests, repeat both live loads through Orchestration's managed API, test recovery and simultaneous NVIDIA/AMD work, then import measured profiles as optional Benchmarking evidence. Model load success alone does not create a Gateway offer.

Benchmarking should submit a model/endpoint experiment and record the returned hardware/runtime identity, without owning driver selection, card numbering, admission, or launch flags. Its `run_endpoint_suite.py` already provides that neutral path. Older CUDA and `nvidia-smi` scripts, including `runtime_char.py` and `rig_limit_test.py`, remain NVIDIA-specific experiment tooling and need a provider-neutral telemetry/placement input or migration to Orchestration's hardware surface before they can serve cross-vendor runs.
