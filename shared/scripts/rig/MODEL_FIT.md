# Rig model fit contract

`rig model-fit --request JSON` is the read-only hardware preview used by Gateway. The request names a Benchmarking model ID, `use` (`chat`, `worker`, or `benchmark`), and optional profile, context, card count, pinned GPU IDs, engine, and placement policy. The rig reads its imported Benchmarking library, the GGUF header, prior load observations, live GPU state, claims, leases, and available host RAM. It returns `fit` and the library `source_sha256`; a later lease acquisition rechecks admission under the rig lock.

Gateway selects a model for work and checks its own imported library before making the call. It compares the returned source hash with its local projection and refuses a mismatched revision. Gateway may reserve capacity for queued work and ask the rig for another fit with `exclude_gpu_ids`. `assume_idle=true` gives an empty-rig capacity preview for waiting policy; it never authorizes a load. The rig chooses the actual card layout and returns a specific refusal when it cannot fit.

Fit and launch use accelerator capabilities rather than branching on NVIDIA/AMD IDs. Legacy
`gpu_ids` remain the external name for compatibility. After selection, the rig derives the required
runtime (`cuda`, `vulkan`, or `cuda_vulkan`) and one ordered runtime-device map. That order is also
the tensor-split order; CUDA exposure and Vulkan render nodes are generated from the same map. A
runtime/backend mismatch is refused before a container starts.

Benchmarking owns the model status and tested load details. `active` models may serve routine Chat and worker requests. `candidate` models can be fit and loaded for explicit benchmarking but are excluded from routine use. A Strata offer also needs `strata.validated_gpu_ids` in the library; the rig only offers those tested cards. Other rigs must validate their own layout before updating that field. The imported library snapshot remains usable if Benchmarking is temporarily unavailable.

`rig fit-observation --row JSON` stores `load` and `load_failed` receipts in rig-local state for the next fit. Gateway also retains its own receipt copy for Benchmarking. The rig's calibration file is not a model-library source and is not committed. A fit preview changes no lease, claim, service, or GPU state.

For Qwen4's hybrid attention, count both the ordinary attention K/V cache and its
indexer key cache on each attention layer. The Qwen4-35B-A3B Q4_K_M GGUF has ten
attention layers; at 1,048,576 tokens llama.cpp b12977 allocated 10,880 MiB of
ordinary K/V plus 2,720 MiB of indexer keys, or 13,600 MiB total. The previous
header estimate omitted the indexer keys. Split loads also reserve a compute
buffer on each active GPU: the successful six-card 1M load reserved about 2,920
MiB on five cards and 61 MiB on one card whose layers had no attention KV.
Layer placement and compute buffers therefore matter alongside total free VRAM.
The durable load and depth receipts are under
`/mnt/shared/plans/shoulders/benchmarking/results/runtime_experiments/qwen4_split_1m_20261204/`.
The 1M layout remains an experimental Phase 9C recipe until useful depth and
performance are validated and Benchmarking publishes its admission record.
The validated 188416-token solo-3090 Phase 8 receipt showed 24017 MiB peak on a
short probe and 24045 MiB at 90% depth. Its 28 MiB growth is recorded as a
`depth_memory` observation for this GGUF and 24564 MiB card layout, giving the
existing 128 MiB minimum safety margin in place of the uncalibrated 512 MiB
fallback. With the corrected indexer KV count, live Manager fit still accepts
that previously tested baseline at 188416 tokens. This calibration does not
apply to a split-card layout.

# Scheduling previews

`rig schedule-preview --request JSON` is the read-only multi-workload companion to `model-fit`.
It accepts unique workload IDs plus model fit intents and returns `rig-scheduling-preview/1` with:

- a revision derived from the boot, plan version, imported model library, hardware inventory, live
  availability, rig mode, and host-memory availability;
- Orchestration-generated placement alternatives and current-availability flags;
- the rig constraint that model loads are serialized; and
- measured layout/model load-time estimates when receipts exist, otherwise a labeled fallback.

This response is advice for Gateway's campaign simulator. It creates no lease or claim and does not
make a future placement authoritative. Every live load is rechecked through normal admission and may
be accepted, revised, delayed, or rejected if the rig has changed.
