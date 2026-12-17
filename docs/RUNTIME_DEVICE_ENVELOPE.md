# Runtime device envelope

See [shared chat memory, admission and recovery](CHAT_MEMORY.md) for current qualification gates and the December 13 findings.

## The false unified memory pool

One request can draw on many compatible devices. Each memory domain keeps its own budget and measured access costs. Hardware registration, a resident model binding and a temporary chat binding have separate lifetimes. The same policy handles one resident model or several.

Use the current device inventory and placement checks to reject unsupported backends, stale mappings, conflicting claims and insufficient headroom. Account once for resident model buffers, including dense weights, experts, lookup tables and shared scratch space. Account separately for attention KV, indexer keys, recurrent state, workspace and transient copies. Keep host RAM and storage budgets independent. Two spare cards cannot satisfy a single-device allocation by adding their free bytes.

Of the feasible layouts, prefer measured results for the same hardware, engine, quantization, occupied depth, concurrency and task. Compare foreground latency and complete job time, including transfers, loading and queuing. A split can reserve the fastest card for another model at substantial cost to a single request. Fit estimates alone cannot rank speed. If evidence is incomplete, keep the decision experimental.

[December 6–12 placement evidence](https://github.com/bigbertharig/benchmarking/blob/master/reports/PLACEMENT_AND_CHAT_CONTROL_2026-12-06_12.md) includes the single-model and simultaneous-model comparisons. The native slot adapter in rig_control.native_slots subdivides an exclusive benchmark lease using live slot capacities. Its clear operation releases a logical chat for reuse. Physical capacity remains allocated until the server unloads. The independent context prototype below uses a different lifecycle. Keep its separate-device placement validation.

## Server boundaries

A standard running model server has a fixed hardware envelope. At startup the runtime discovers its devices,
initializes CUDA/Vulkan/Metal backends, places model tensors, creates communication paths, and reserves
or plans compute and KV memory. The following are fixed until that server stops:

- the devices and runtime backends visible to the server;
- model-weight and tensor placement; and
- the devices eligible to hold attached chat contexts.

Logical chats are dynamic within that envelope. They may be created, reset, detached, and released
without reloading shared weights. Standard llama.cpp creates its slots within the model server's
initialized topology; an idle accelerator outside that topology cannot be added to a new slot later.
Likewise, a device holding weights, backend state, compute buffers, or KV cannot be dropped live.

The established custom shared-KV runtime proves that weights and chat KV do not inherently need to share a card.
It can attach contexts to a declared worker-card pool. That pool still has to be initialized by the
service, and each model architecture/backend combination requires runtime support. Resizing either a
standard or shared-KV envelope requires a controlled restart, followed by restoring conversation state
or replaying its history.

## Scheduling contract

Orchestration treats a server envelope as immutable:

```text
server envelope (fixed until restart)
  model tensor placement
  runtime backend/device map
  eligible chat-worker pool
    active chats and reservations (dynamic)
```

When demand changes, the planner chooses among an existing eligible slot, another ready server, a new
server, queuing, or a controlled resize/restart. A job may request context capacity, but Gateway does
not name cards; Orchestration selects and records the envelope.

## Live receipt, 2026-12-09

After a full rig reboot, Qwen3.8 27B reloaded on the RTX 3090 Ti and Qwen4 35B-A3B reloaded across the
GTX 1070 plus four GTX 1060s, both at 65,536 context. Concurrent 512-token requests returned HTTP 200.
Both idle Vega 64 cards remained at exactly 14,721,024 bytes VRAM use and 0% utilization throughout,
confirming that ordinary slots did not migrate outside either server's envelope.

As a control, a separate managed Qwen2.5-Coder 7B server loaded on Vega rig ID 3816 as `Vulkan0`,
offloaded all 29 layers, returned `VEGA_OK`, and unloaded with its lease released. The Vega path was
healthy; the observed boundary belongs to server topology rather than AMD availability.

## Independent binding prototype, 2026-12-10

A b12977 llama.cpp prototype now weakens the standard envelope boundary without reloading model
weights. One loaded `llama_model` retains its tensor placement while each new `llama_context` may name
one different, already registered GGML backend device for its attention KV, indexer KV, recurrent
state, and attention execution. Destroying that context releases its state while another context on
the shared model continues.

Short attach, advance, detach, and parent-survival checks passed for Qwen3.8, Qwen4, Nemotron, and a
small Qwen3 model with CUDA worker cards and a Vega Vulkan worker. A mixed GTX 1070/two-Vega weight
placement also attached a chat to a weight-free GTX 1060. The detailed receipt is
`benchmarking/results/runtime_experiments/independent_chat_bindings_20261210/README.md`.

This proves that a patched long-running process can add a chat on a registered card that holds no
model weights; it does not yet make the production server dynamic. Remaining certification includes
server/API integration, repeated and concurrent attach/detach, occupied-depth correctness and speed,
checkpoint restore, admission accounting, failure injection, restart recovery, and cleanup telemetry.
The current prototype binds one device per chat context; multi-device chat-state placement is not
implemented. A physically new or backend-unregistered accelerator still requires process restart.

## December 13 qualification update

See [offline placement and reservation checks](../shared/scripts/rig/experiments/chat_pool/README.md). Benchmarking records the fixture, timings and source evidence in results/runtime_experiments/chat_pool_20261213. Verified native checkpoints advanced and resumed at up to 32K on two small models. A separate two-slot HTTP test verified cancellation and slot reuse. No integrated server checkpoint API was certified. Keep the existing runtime lifecycle and admission defaults.

Before qualifying another host, record its node identity, CPU affinity, NUMA layout, memory limits, available RAM, driver and engine versions, GPU UUIDs, physical and logical device boundaries, device memory and thermal telemetry. Recheck any partitioning and runtime mapping before a load. The proposed server specifications are unconfirmed. A shared CPU address space can span NUMA nodes. Treat host RAM, accelerator memory and remote workers as distinct budgets. Pin the build and profile to the observed inventory generation.

Qualify CPU-only behavior first, then local acceleration and warm versus cold checkpoint recovery. Have Benchmarking measure equal-work runs. The controller owns the final fit and claim. During restarts require proof of detach or reconciliation before releasing a reservation. Gateway receives logical availability and session outcomes. Harness receives a provider and execution limits.
