# Rig hardware layer

[First model setup](../../../docs/NEW_GPU_RIG.md#try-a-starter-model) covers `rig models list`, `pull` and `run`.

How fast the rig runs models on which cards (card vs bus, splits, PCIe links, context capacity) and the tools that measure it: benchmarking `RIG_PERFORMANCE.md`.

Rig-side code for the GPU rig. It carries out commands from a controller (Orchestration's local
manager on the Pi, `docs/MANAGER.md` there) and enforces the physical rules itself, close to the
hardware. It keeps working when the controller or the network is gone.

| File | Owns |
|---|---|
| `rig.py` (`/usr/local/bin/rig`) | command layer: modes, manager-spec remote loads, `observe`, `lease`, `claim` (add with `--ttl`/`--owner`, `renew`, `remove`), `kill --gpus` (operator override: stop runtimes, release leases, drop claims on cards), `start`, `stop`, `why` (why a runtime is down: exit, OOM, guard action, earlyoom) |
| `hw_jobs.py` | detached jobs: a load runs as its own systemd unit (`rig-load-<id>`), never on an ssh session |
| `hw_state.py` | the GPU lease and claim record (rig-local `shared/brain/hw/gpus/`), A claim may cover busy cards (a split reserving its cards while it waits). Every claim has a TTL (default 10 minutes, maximum 1 hour) and belongs to the current rig boot. Long-running owners renew claims; expired or previous-boot claims are dropped and logged in `gpus/claims_expired.log` (Orchestration CONTROL_PLANE.md, "Reservations") |
| `hw_guard.py` | always-on power, thermal and memory guard (`rig-guard.service`) and load admission |
| `hw_loadlog.py` | what a load actually got, from llama-server's startup log: llama.cpp's fit projection per card, layers offloaded, context, buffers per card |
| `accelerator_inventory.py` | physical AMD discovery and stable PCI-derived legacy IDs |
| `accelerator_policy.py` | vendor-neutral accelerator records and the ordered mapping from rig IDs to container CUDA/Vulkan devices |
| `hw_power.py` | Generic NVIDIA and AMD power-cap application from the installed rig-local `brain/hw/power.json` profile; NVIDIA managed loads re-check their selected caps |
| `hw_plan.py` | the active controller and the plan queue (rig-local `brain/hw/plan.json`); `rig-plan.service` works through it |
| `systemd/` | units: `rig-boot`, `rig-guard`, `rig-plan`, `rig-power`, `rig-performance-tune`, the stack modes; `earlyoom.default` (tracked `/etc/default/earlyoom`) |
| `rig-performance-tune.sh` | boot tuning (`/usr/local/sbin`): CPU governor performance, swappiness 10, GPU persistence mode |
| `check_rig.sh`, `prepare_rig.sh` | PASS/FAIL readiness checks and idempotent host setup (`--apply`) |

`../llama_runtime/run_runtime.sh` is the shared launcher for rig services, campaigns, benchmark lanes, and runtime smoke tests. It holds the rig rules for a load:

1. one model load at a time, rig-wide (flock), and never on a port that is already serving;
2. refresh inventory after taking the load lock and refuse the start if the scan fails;
3. the guard must read ok (`hw_guard.py admit`), checked with the lock held;
4. host prompt cache off unless the caller asks (`--cache-ram`, floor 0);
5. every load is logged with its lease, or `no-lease`, in `brain/hw/lease_audit.log` (audit only).

NVIDIA-only, AMD-only, and mixed loads share one accelerator mapping path. Inventory v2 keeps three
different concepts explicit: `device_uid` is hardware identity, `location` is the card's current PCI
and render-node location, and `addresses` contains the legacy rig integer plus any launch-local
`CUDA0` / `Vulkan0` address. NVIDIA identity comes from its GPU UUID; AMD identity comes from the DRM
`unique_id` when the driver exposes it. An AMD PCI-derived fallback is marked `identity_stable: false`.
The existing `index`, `total_mb`, and `gpu_ids` wire contract remains available for compatibility,
but those integers are addresses, not durable names. The mapping preserves model-fit/tensor-split
order and derives runtime addresses, NVIDIA exposure IDs, and AMD render-node order together. An
explicit hardware selection from Benchmarking still bypasses automatic ranking, but not capability,
fit, admission, power, or safety checks.

## Controller and plan

`rig observe` is the single report a controller reads: what the rig is doing now (GPUs, containers,
profiles, leases, guard) and next (`plan`: the active controller and the queue). One controller is
active at a time (`rig controller claim --id ID`); it heartbeats, and the rig refuses plan, lease
and claim writes from any other controller. Another controller takes over when the heartbeat is
older than 120 s (crashed) or by handoff (`--force`). `rig-plan.service` works through the queued
items one at a time, in order (`load`, `unload`), then waits; loaded models stay loaded unless an
item unloads them, and it keeps going with no controller connected. `rig plan show` lists the queue.

### Read-only lease preview

`rig lease preview --spec '{"gpus_needed":[{"min_vram_mb":8192}]}'` runs the
same live card matching and port checks as lease acquisition. It returns the
proposed GPU IDs and ports, or a specific `kind` and refusal reason. It does not
create a lease or require controller ownership. This is a display/preflight
answer only: capacity may change before `rig lease acquire`, which checks again
and records the lease under the admission lock. An explicit `gpu_ids` spec is
also accepted for operator-pinned loads.

## Monitoring

`rig-guard.service` samples every 2 s: CPU package temperature, per-GPU temperature, instant power
and utilization, available RAM and swap. The worst reading over 10 s sets `ok` / `warn` / `critical`
(limits in `hw_guard.py` DEFAULT_LIMITS, overrides in rig-local `brain/hw/guard.json`).
The NVIDIA guard's GPU power warning threshold follows the sum of NVIDIA
`nvidia-smi` limits; critical is 10% above. It does not yet include AMD
driver power, which the Pi witness records separately. Fixed values in
`guard.json` replace the NVIDIA threshold.

Power limits: both NVIDIA `nvidia-smi -pl` and AMD `power1_cap` reset at reboot.
`rig-power.service` applies the installed rig-local `brain/hw/power.json` at boot.
See [power_profiles/README.md](power_profiles/README.md) for the editable template,
this rig's versioned policy, installation, and validation. The current profile
sets GTX 1060s to 100 W, the RTX 3090 Ti to 350 W, and RX Vega 64s to 180 W.
Other cards keep their factory caps. `hw_power.py show` lists current and
planned limits. `run_runtime.sh` checks NVIDIA caps for every managed load,
re-applies once if a selected card is off plan, and refuses the load if it
still is. Managed AMD loads re-check their selected cards against the same installed power policy.

| Level | Loads | Running work |
|---|---|---|
| ok | admitted | untouched |
| warn | wait (up to `LLAMA_GUARD_WAIT_S`, 600 s) | untouched |
| critical | refused | memory critical: the llama runtime holding the most host RAM is stopped (once per 60 s). Power/thermal critical: untouched (open decision) |

State: `brain/hw/guard_state.json`; level changes and actions: `brain/hw/guard_events.log` (with a
process snapshot on critical). `rig status`, `rig observe`, and the controller's status show it.
earlyoom stays as the backstop, RAM-only (`systemd/earlyoom.default`).

Rules from the 2026-10-17 hang (run notes `logs/benchmarks/worker_lanes_20261017_203028/RUN_NOTES.md`
sections 10-11):
- never add swap to relieve memory pressure: it frees no RAM (zram fills first and lives in RAM) and
  it disarmed earlyoom, turning one runtime kill into a whole-rig hang;
- prevent the fill instead: host prompt cache off by default, the controller sets it per use, and a
  rig-wide RAM budget (open);
- if RAM must be freed, free it early; a stalled box cannot be reached over ssh.

Open: what power/thermal critical should do; `fail_closed` when the guard is down; VRAM and RAM fit
before placement; one stop path for every rig job; local results fallback when the drive is gone;
serialized EvalPlus scoring (run notes section 3); one fan control for every card.

Fan control (tested 2026-10-25, driver 580): NVML sets fans headless, as root, with no X server or Coolbits,
through `libnvidia-ml.so.1`: `nvmlDeviceGetNumFans`, `nvmlDeviceGetMinMaxFanSpeed`, `nvmlDeviceGetFanSpeed_v2` /
`nvmlDeviceGetTargetFanSpeed` per fan, `nvmlDeviceSetFanSpeed_v2(fan, pct)`, and `nvmlDeviceSetDefaultFanSpeed_v2`
back to the card's curve (also `nvmlDeviceGetFanControlPolicy_v2` / `SetFanControlPolicy`). A GTX 1060 took 100%
and back to auto; the setting does not survive a reboot. The way to unify control across cards (nvidia-settings
needs X), next to `hw_power.py`. A card that falls off the bus runs its fan at 100% by itself.

How it was done (2026-10-25): on the rig, as root, with the driver library through Python ctypes (no script
is kept; this is all of it). The card is a GPU index as `nvidia-smi` numbers them now; check `rig status` first.

```bash
sudo python3 - 3 100 <<'EOF'      # GPU index, then a percent or "auto"
import ctypes, sys
nv = ctypes.CDLL("libnvidia-ml.so.1"); nv.nvmlInit_v2()
h = ctypes.c_void_p(); nv.nvmlDeviceGetHandleByIndex_v2(int(sys.argv[1]), ctypes.byref(h))
n = ctypes.c_uint(); nv.nvmlDeviceGetNumFans(h, ctypes.byref(n))
for f in range(n.value):
    if sys.argv[2] == "auto": nv.nvmlDeviceSetDefaultFanSpeed_v2(h, f)
    else: nv.nvmlDeviceSetFanSpeed_v2(h, f, int(sys.argv[2]))
nv.nvmlShutdown()
EOF
nvidia-smi --query-gpu=index,fan.speed --format=csv   # read back: it reaches the target in a few seconds
```

Return codes are not checked here (0 is success); read back with nvidia-smi. Put a card back on `auto` when
done. On 2026-10-25 the white ASUS Dual 1060 fell off the bus 28 s after its first 100% (idle, in a C17/C18
slot); a repeat at 100% for two minutes did not, and it later dropped under load in a direct slot, so the fan
was not shown to be the cause.

## Model loads from the manager (2026-10-18)

`rig start remote <id> --spec JSON --gpus G --port P --lease L` loads any registry model the rig manager
planned (Orchestration `docs/CONTROL_PLANE.md`, "Model loads"): the spec carries the model, GGUF, context,
tensor split and extra args; the manager queues it as a plan `load` item with `spec` in its args. After
the runtime serves, the rig reads its log (`hw_loadlog.py`): a load that is not fully on the GPUs is
refused and unloaded; a ready one records `fit` (layers, context, MiB per card, llama.cpp's projection)
and the context llama.cpp allocated in its profile, which `rig observe` reports. `run_runtime.sh` also
accepts `--ctx-size auto` (leave the context to llama.cpp's `--fit`), used for experiments only.

## Local model hotset

The gateway catalog and manager plan name GGUFs under
`/mnt/shared/models`. On the rig, `rig.py` calls
`model_paths.resolve_hotset_gguf` before launching a container. It checks
`rig_site_config.json` `model_search_roots` in order and uses a file
with the same relative path from the first local root where it exists.
The archive path is the canonical source. A manager plan showing
`/mnt/shared/models/...` therefore does not prove the runtime read NFS;
inspect the container's `--model` argument or mount for the actual source.

The rig order is NVMe `/data/model-hotset`, then the canonical NFS archive
`/mnt/shared/models`. Stage new
GGUFs as a hidden temporary file in the matching directory, compare them
with the archive copy, and rename into place only after verification.
A missing local copy is resolved from the archive. The NVMe is a
working set for the selected models, not a second full archive; review
which models belong there as selections and capacity change.

## After a reboot (2026-10-18)

The rig boots neutral and holds its plan (`hw_plan.py` `boot`, from `rig boot` and from the plan
executor's start, whichever runs first in the new boot): the item that was running is marked
`interrupted`, and nothing queued runs until the active controller has reviewed the report and
resumed it (`rig plan resume --controller ID`). The controller keeps a copy of the report; if the
rig's plan is behind it (lost file), the controller writes it back (`rig plan restore`). Details:
Orchestration `docs/CONTROL_PLANE.md` rule 1c.

## The cards are whatever the scan finds

Run `rig scan` manually after a hardware change or on a new installation when no runtime is being
started. Every managed llama startup and restart also refreshes it automatically. It refreshes the one rig-owned
inventory at `brain/hw/hardware_inventory.json` and prints the same schema. Running it more often is
safe and read-only with respect to leases and model loads; `rig observe`, admission, and boot already
perform a live scan. Each inventory has a `generation` hash and each card records stable identity,
current location, current addresses, capabilities, VRAM, link state, scan time, and errors.
Benchmarking and controller deployments can import this artifact for a hardware description. They
must use `rig observe` for live availability and admission; a saved inventory never grants capacity.

The rig works with the cards `nvidia-smi` lists now, on any layout. A GPU fault blocks loads (nvidia-smi
failing or reporting a card it cannot reach, which is a card off the bus: power-cycle), and so does seeing no
card at all. A different layout does not block. `rig boot` records the cards it sees (stable UID, current address, PCI bus, link gen and
width, root port, and any bridges in between, which mark a card behind an on-board PCIe switch) in
rig-local `brain/hw/gpu_layout.json`, along with what changed from the previous boot's layout (cards gone, new,
or moved to another index or bus). `rig status`, `rig observe` (`gpu_scan`) and the start of a load report those
changes as notes, plus any card behind a switch or trained below the best link gen of the others (on this
board, slots C17/C18: benchmarking `RIG_PERFORMANCE.md`). Leases, claims and placements are checked against the cards present now. `kill` also takes a
card that is no longer visible while a runtime, lease or claim still holds it. Policy normally selects
groups by capability (for example, the smallest suitable chat workers), so it does not need friendly
per-card names. Exact-card operator requests still use the legacy integer boundary; after moving cards,
check the v2 scan or generation before pinning one.

## Hardware changes and shared chats

`rig status --json` scans the live PCI/NVIDIA inventory and records GPU UUID, name, VRAM and link state. Power limits are matched by model/default board limit; a new card with no rule keeps its default. The 35B shared-chat worker controller now scans free cards with at least 6,000 MiB VRAM and prefers the smaller suitable card, so the GTX 1070 can be used when appropriate. The `gpu1060-chat-q4` mode name is retained for compatibility; its candidate list is discovered at request time. Named expert-placement recipes still prescribe specific card groups and must be reviewed after a topology change.

### Empty boot recovery

`rig boot` stops managed llama runtimes and the shared Qwen chat service before recording idle GPU
state. Its systemd unit waits for Docker. Gateway cancels queued pre-boot model load/unload requests
before resuming the plan; durable jobs keep their explicit recovery path. Deterministic checks cover
both runtime cleanup and Gateway's stale-request cancellation.
