# Runtime device envelope

A running model server has a fixed hardware envelope. At startup the runtime discovers its devices,
initializes CUDA/Vulkan/Metal backends, places model tensors, creates communication paths, and reserves
or plans compute and KV memory. The following are fixed until that server stops:

- the devices and runtime backends visible to the server;
- model-weight and tensor placement; and
- the devices eligible to hold attached chat contexts.

Logical chats are dynamic within that envelope. They may be created, reset, detached, and released
without reloading shared weights. Standard llama.cpp creates its slots within the model server's
initialized topology; an idle accelerator outside that topology cannot be added to a new slot later.
Likewise, a device holding weights, backend state, compute buffers, or KV cannot be dropped live.

The custom shared-KV runtime proves that weights and chat KV do not inherently need to share a card.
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

## Deferred experiment

No resize or cross-backend chat work is active at this stopping point. The next bounded experiment is
to make the shared-KV worker pool consume normalized accelerator capabilities, initialize a mixed
CUDA/Vulkan pool at server start, and attach one Qwen3.8 chat context to a Vega. Qwen4 follows only
after that path has placement, correctness, context-depth, detach, and restart-recovery receipts.
