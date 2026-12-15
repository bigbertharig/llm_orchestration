# Rig quickstart

Run `./rig` from the checkout after [setting up a new GPU rig](../../docs/NEW_GPU_RIG.md).
Use `rig` for an installed CLI. Orchestration works independently. Gateway adds the dashboard.

## Try a local model

```bash
./rig models list
./rig models pull minicpm5:2b
./rig models run minicpm5:2b --gpus 0
```

Choose a free GPU on a provisioned standalone host. See the
[starter guide](../../docs/NEW_GPU_RIG.md#try-a-starter-model) for setup and cleanup.

## Inspect the rig

On the GPU host:

```bash
rig scan
rig observe
rig status
rig plan show
```

`rig scan` writes a timestamped hardware inventory. `rig observe` shows current GPUs, leases, claims, loaded services, guard, and active controller. An example inventory in the repository is not a requirement for another card mix.

## Preview capacity

```bash
rig lease preview --spec '{"gpus_needed":[{"min_vram_mb":8192}]}'
```

Preview is read-only and reports selected cards/port or a typed refusal. Capacity can change before an actual lease; admission checks again under the rig lock.

## Request a model in the active managed deployment

Use the [Orchestration control service](../../docs/CONTROL_PLANE.md) for managed
requests, placement and admission. A connected Gateway displays the controller’s
published routes. Use [standalone operations](../../docs/STANDALONE.md) to
register your own GGUF without a dashboard.

## Read-only direct-client operations

`rig inspect power --gpus 0,2` verifies observed power caps against the runtime plan.
`rig inspect model-path --path /models/example.gguf` resolves a file on the runtime host.
Both return versioned JSON and fail explicitly without model loads or repairs. They work
without Gateway or a Benchmarking snapshot; see [the inspection contract](../../docs/CLI_INSPECTION.md).
