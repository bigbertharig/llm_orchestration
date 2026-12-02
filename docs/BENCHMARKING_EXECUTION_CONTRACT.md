# Benchmark execution boundary (2026-12-01)

Benchmarking defines prompts, fixtures, measurements, scoring, and result records.
Orchestration owns accelerator discovery, identity, telemetry, admission, model
placement, runtime launch, and lifecycle. A benchmark receives a ready endpoint
and an admitted device selection; it does not infer a CUDA device from a host index.

## Read-only telemetry contract

The Orchestration command `scripts/accelerator_telemetry.py` emits one
`accelerator-telemetry/1` JSON snapshot. Use `--selection all` to discover
stable IDs, then a comma-separated list such as
`amd:0000:0b:00.0,amd:0000:13:00.0` or
`nvidia:GPU-...` to sample only the selected devices. Numeric NVIDIA indexes
remain a compatibility alias for the current model lane.

Each device reports `id`, `vendor`, `api`, PCI identity where available,
power, temperature, utilization, clock, used memory, and total memory. Unavailable
measurements are JSON `null`; they are not zero. On the two Vega cards,
Orchestration reads `power1_input` (label `PPT`) because `power1_average` is absent.
The reported watts are instantaneous driver-reported SoC power, not wall-plug
power; each sample names its `power_source`. AMD render-node paths are
Orchestration details. An unknown selected device fails the command.

This command is read-only. It does not reserve a card or prove that a model
is placed there. Explicit AMD and mixed-vendor loads now pass through the rig-local
managed lifecycle, with leases and verified placement; see
[the live managed receipt](MANAGED_AMD_LIFECYCLE_20261202.md). The calibrated
automatic Manager fit now admits AMD and mixed candidates; the default policy still chooses among available fits.

## Runtime characterization

Benchmarking's `scripts/integration/runtime_char.py` sends the sustained
decode workload to an already-ready local endpoint and obtains accelerator
samples from this command. It records vendor-qualified IDs and a nullable
energy estimate. Set `ORCHESTRATION_TELEMETRY_COMMAND` to an explicit command
when the repositories are not installed as siblings. The default command is
the sibling Orchestration script.

The older `rig_limit_test.py` survey, CUDA link probe, model-loading lane, and
NVIDIA-index role selectors still contain hardware execution. Keep their
historical results; migrate their device selection and probe execution through
Orchestration before describing those surveys as portable. Apple will need its
own Orchestration discovery and Metal telemetry implementation and a unified
memory capability model. The workload and scoring code can then reuse this
contract.


### Managed model requests

Benchmarking's scripts/integration/managed_model.py calls the authenticated
Orchestration control service. A normal fit/load request names only the model,
use, and settings. A controlled card experiment adds optional
--gpu-ids 3816,5864 or a card count. Those IDs are Orchestration inventory
identities, never driver or runtime selections. The response records the
chosen cards and backend; Benchmarking then sends its workloads to the
returned ready endpoint. Unload the returned profile after the run.

The client reads a configured command from
BENCHMARK_ORCHESTRATION_CONTROL_COMMAND (a JSON argv array, default
["rig-control"]). Orchestration authentication is supplied to that command
through its normal environment; Benchmarking stores no token.
