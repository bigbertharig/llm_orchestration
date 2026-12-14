# Bring up one new GPU rig

The only product checkout needed here is llm_orchestration. The local
lifecycle API and hardware executor live in this tree. Gateway, Harness and
Benchmarking are optional clients. No existing rig's controller state, model
scores, SSH keys or power plan belong on a new machine.

## Get the source

On the Linux GPU host use Git and Python 3.11+. Set PI to an authorized
SSH alias for the controller account holding the reviewed checkout.
Verify the host identity. The remote path below is relative to its home.

    git clone --single-branch --branch main "${PI:?set PI}:llm_orchestration" llm_orchestration
    cd llm_orchestration
    python3 -B scripts/rig_preflight.py

For an existing clean tracking branch use git pull --ff-only. Confirm the
reported commit against the intended source. A clone contains committed code,
not the installed runtime, images, model weights, service configuration or
a reservation.

## Check this machine

Install the operating system's supported GPU driver and runtime for the actual
cards. NVIDIA readings use nvidia-smi. AMD visibility requires readable DRM
and hwmon data and does not imply backend support. For the direct hardware
CLI, install the repository's Python requirements in an isolated environment.

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    umask 077
    run=$(mktemp -d "${RESULTS_ROOT:?choose private existing directory}/rig-check.XXXXXXXX")
    .venv/bin/python -B scripts/rig_preflight.py --inventory --runtime --output "$run/inventory.json"

Use fresh paths for retries. The receipt includes the revision and device
readings. Keep it private. Verify the expected device count, physical mapping,
usable memory, temperatures and caps. A PCI address can change across boots.
The capability query checks that the lifecycle command runs. No service is
started, model loaded, image pulled, power setting applied or lease granted.
If running the optional control service, install the package and follow
[control service setup](CONTROL_PLANE.md) separately.

## Before admitting work

1. Review the [hardware executor](../shared/scripts/rig/README.md) and
   [runtime build](../shared/scripts/llama_runtime/README.md). Configure
   storage, model paths, runtime image, controller identity and guard for
   this machine. Check free disk space and vendor container access.
   The reference prepare_rig.sh and check_rig.sh assume a particular
   Linux account, driver branch, service layout and mount configuration.
   Review those scripts before applying anything. Set RIG_BENCHMARK_ROOT
   only to opt into checking additional benchmark container images.
2. On a provisioned idle rig, follow the executor's scan procedure. Check
   rig observe, guard freshness, device mapping and current ownership.
   Resolve missing sensors, existing claims or conflicting service owners
   before loading anything. A preflight receipt never authorizes a load.
3. Follow [standalone operations](STANDALONE.md) to register a local GGUF
   profile, acquire controller ownership, start with one suitable device,
   renew ownership and observe readiness. Test a local request. Stop the
   profile, release ownership and verify cleanup before testing splits.
4. Use the optional Benchmarking repository for controlled comparisons
   and calibration only. A new host needs its own measurements. Never
   inherit another host's placement thresholds or copy experimental
   ordinals into production settings.
