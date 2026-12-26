# Portability and accelerator backends

Orchestration is the authority for physical resources regardless of accelerator vendor. Gateway may
request a capability, profile, context, or scheduling outcome, but Orchestration discovers the actual
machine, admits or refuses the request, starts the runtime, and reports observed state. Benchmarking
supplies optional measured evidence; Harness uses a configured inference provider. Harness supports direct OpenAI-compatible provider execution as well as Gateway-ready
routes. Gateway remains optional for standalone Harness use.

## Current backend

The production-default recipes remain NVIDIA/CUDA-focused. Capability-driven fit and managed lifecycle
now support NVIDIA CUDA, AMD Vulkan, and mixed CUDA/Vulkan loads on the test rig. AMD-only automatic
fallback has also passed live admission and placement checks. `rig.py`, fit and observation logic, power/thermal controls,
load-log parsing, `llama_runtime`, container preparation, health checks, and several experiments use
`nvidia-smi`, CUDA device naming, CUDA memory overheads, or NVIDIA container behavior. GPU count is discovered, so each
NVIDIA layout is calibrated without hard-coding a particular installation's card indices. A native ROCm adapter and
Apple Silicon/Metal integration remain planned.

## Architecture

Keep one repository and split the code into a backend-neutral control plane plus versioned accelerator
and runtime adapters:

```text
Authorized controller or local client request
    -> Gateway node registry and placement
       -> one Orchestration node authority per machine
       inventory / capabilities / admission / reservations / lifecycle / receipts
           -> accelerator backend: nvidia | amd | apple
           -> runtime adapter: llama.cpp | strata | another reviewed runtime
```

The control plane owns locks, leases, claims, request IDs, controller fencing, recovery, state
transitions, and normalized receipts. An accelerator backend owns vendor discovery, device identity,
memory/topology observations, telemetry, power controls, and the vendor-specific part of fit. A runtime
adapter owns command construction, readiness, stop/reconcile behavior, and parsing of runtime-specific
observations. Neither adapter may grant itself resources or publish a Gateway model offer.

A backend capability response should be explicit rather than forcing every vendor into CUDA concepts.
At minimum it needs a schema/backend version, stable device IDs, vendor and API, memory domains, usable
capacity, topology/peer capabilities, telemetry availability, supported runtimes, placement
constraints, and feature flags. Discrete VRAM, ROCm-visible devices, and Apple unified memory are
different resource models; an absent capability is reported as unsupported, not guessed or filled with
a CUDA default.

Each Orchestration service publishes an `orchestration-node/1` descriptor and returns
`orchestration-runtime-route/1` receipts containing only its node ID and local port. Gateway owns the
trusted node-to-network-origin mapping. A model runtime belongs to one node; CUDA/Vulkan splitting is
local to a machine whose runtime supports both backends. Network nodes run independent llama servers.

Device records deliberately separate three namespaces:

- `device_uid` identifies the physical accelerator across boots and slot moves (NVIDIA GPU UUID or
  AMD DRM `unique_id`; a PCI fallback is explicitly marked unstable).
- `location` says where that accelerator is now, including PCI BDF and render node.
- `addresses` says how to reach it in a particular layer: the legacy rig integer and, on launch
  receipts, the container-local CUDA/Vulkan/Metal ordinal.

No friendly-name registry is required for scheduling. Policies select capability groups such as
smallest suitable chat workers or strongest model-weight devices. Inventory `generation` hashes the
identity-to-location/capability snapshot so controllers and receipts can identify the exact layout
they observed without treating an ordinal as identity.

Site configuration selects installed backends, runtime adapters and executable local profiles.
Benchmarking evidence is an optional input, kept separate from explicit local configuration.
A standalone user can register and load an unbenchmarked model through the active
`rig-lifecycle/1` local-profile workflow.
Model recipes declare required
capabilities and retain the Benchmarking evidence environment. The control plane asks an adapter for a
preview and then rechecks admission under its own lock before allocation. Receipts record adapter name
and version, inventory identity, recipe/evidence identity, requested resources, observed placement, and
the reason for any refusal.

## Implementation order

1. Freeze normalized inventory, capability, admission, lifecycle, and receipt fixtures around the
   current NVIDIA behavior.
2. Extract an NVIDIA backend with no behavior change and run the existing rig tests against both the
   adapter and end-to-end command surface.
3. Remove vendor assumptions from Gateway requests and Benchmarking's portable recipe fields. Preserve
   NVIDIA-specific evidence as typed backend data rather than deleting it.
4. Add fake AMD and Apple backends first. They must demonstrate unsupported capabilities, unified versus
   discrete memory, admission refusal, lifecycle recovery, and deterministic receipts without vendor
   hardware.
5. Add real AMD/ROCm and Apple Silicon/Metal implementations only with host-specific integration tests,
   fresh measurements, and clearly labelled experimental recipes.

Create separate vendor repositories only if an adapter later needs independent licensing, release
cadence, dependency isolation, or maintainership. The versioned backend contract must allow that package
boundary, but three forks of the control plane would duplicate admission and recovery logic and invite
different answers to the same hardware question.

The [benchmark execution contract](BENCHMARKING_EXECUTION_CONTRACT.md) defines the
read-only telemetry response now consumed by Benchmarking's runtime characterization.
It does not grant a resource claim or launch AMD models.

## Porting another installation

Supply site-private hosts, service identities, model paths, mounts, credentials, and safety limits.
Run inventory and synthetic hardware surveys, then remeasure every offered model/runtime recipe. Do not
copy another installation's accelerator margins, power rules, topology choices, or successful placements
as facts about a new machine. The cross-repository ownership and artifact contract is maintained in Benchmarking's
[model-library contract](https://github.com/bigbertharig/benchmarking/blob/master/MODEL_LIBRARY_CONTRACT.md).

## Standalone status (2026-11-25)

The `rig-lifecycle/1` API registers a local profile, claims a controller, checks
admission, loads the runtime and observes or stops it without Gateway or a
Benchmarking registry. The independent `rig-control` service also serves local
requests. The November 25 Pi/GPU handoff passed live NVIDIA loading and recovery.
See [standalone operations](STANDALONE.md) and the [control-plane guide](CONTROL_PLANE.md).

Experimental AMD Vulkan bringup passed on 2026-12-01. Explicit managed AMD and CUDA/Vulkan lifecycle
loads passed on 2026-12-02, followed by automatic AMD fallback and mixed-runtime fit checks. See
[the live bringup receipt](AMD_VULKAN_BRINGUP_20261201.md) and
[managed lifecycle checks](MANAGED_AMD_LIFECYCLE_20261202.md).

## Capability-ranked hardware policy

The control-plane policy now normalizes legacy GPU rows and vendor-neutral accelerator rows into a
single inventory: stable rig device ID, capacity and use, vendor, supported runtime backends, runtime
ordinal, optional measured strength, and optional measured runtime overhead. CUDA, Vulkan, mixed
CUDA/Vulkan, and Metal are runtime capabilities rather than placement identities.

Placement separates two purposes. Model weights consume available devices strongest-first, dominated
by usable memory with measured performance only breaking comparable ties. Agent contexts consume the
smallest capable devices first. A job may reserve a number of agent slots before model fitting; those
devices are removed from the weight candidate pool rather than being silently borrowed. On the current
rig, a four-slot, 6000 MiB reservation selects the four 1060s and leaves the 3090, 1070, and both Vegas
as weight candidates without naming any of their physical IDs in policy.

The site-owned defaults are `ORCHESTRATION_RESERVED_AGENT_SLOTS` and
`ORCHESTRATION_AGENT_MIN_CAPACITY_MB`. Gateway ordinarily omits both hardware preferences and device
IDs; Orchestration applies its local policy. Benchmarking and explicit operator experiments may still
name exact rig device IDs, which bypasses preference ranking but never bypasses availability, fit,
leases, safety guards, or post-load placement verification.

Model onboarding remains artifact-specific but placement-neutral. The exact GGUF supplies tensor
bytes, layer boundaries, trained context, KV slope and windows, fixed state, and runtime feature
requirements. These facts decide whether a candidate hardware set fits; they do not select a vendor or
card. The runtime adapter and post-load projection remain the final authority for a CUDA, Vulkan, or
mixed launch.

The set of devices visible to a running model server is fixed at server startup even though chats are
dynamic within it. See the [runtime device envelope](RUNTIME_DEVICE_ENVELOPE.md) for the control-plane
contract and the December 9 CUDA/Vulkan receipt.
