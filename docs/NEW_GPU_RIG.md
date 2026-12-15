# Bring up one new GPU rig

The only product checkout needed here is llm_orchestration. The local
lifecycle API and hardware executor live in this tree. Gateway, Harness and
Benchmarking are optional clients. No existing rig's controller state, model
scores, SSH keys or power plan belong on a new machine.

## Get the source

On the Linux GPU host use Git and Python 3.11+. Start from a reviewed
release or clone the published repository directly. An existing Pi, SSH
alias and network share are optional.

    git clone https://github.com/bigbertharig/llm_orchestration.git
    cd llm_orchestration
    python3 -B scripts/rig_preflight.py
    python3 -B scripts/rig_preflight.py --summary

The first check verifies the checkout only. The second discovers this host's
supported devices and reports vendor, total bytes and currently available
bytes without names, serials or bus IDs. Compare the count with the hardware
you expect. A driver or sensor failure can hide a device. No cards or
invalid memory readings fail discovery. Nothing is reserved.

To configure local copies of archive models, choose a readable directory.
The following command creates the ignored site file only when absent.

    python3 -B scripts/rig_preflight.py --init-site /absolute/path/to/your/models

The default is `shared/rig_site_config.json` in this checkout, mode 0600.
Alternatively export an absolute `RIG_SITE_CONFIG` in a private directory
and use it consistently for the service and CLI. This file records only
`model_search_roots`. Existing files are never replaced. The resolver looks
up archive-relative names below those roots. For a standalone local GGUF,
use its actual absolute path at registration. No external model share,
download or automatic network discovery is required.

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
    mkdir -p .rig-local
    run=$(mktemp -d .rig-local/rig-check.XXXXXXXX)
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

## Show this machine in Gateway Fleet

Start the controller on the same network as Gateway. It advertises its
Fleet status using DNS-SD every ten seconds under `ORCHESTRATION_NODE_ID`.
Compatible Gateways show the rig under Fleet. For routed networks where
multicast cannot travel, set `ORCHESTRATION_FLEET_GATEWAY` to an HTTPS
Gateway origin or an HTTP loopback tunnel. If that Gateway requires a
bearer key, set `ORCHESTRATION_FLEET_TOKEN_FILE` to a private key file.

For a monitoring-only install, run `rig-fleet-report --node ID`.
This uses NVIDIA's `nvidia-smi` where available. It reports hardware visibility
without starting the GPU control service or admitting workloads.

## Keep the site local

Use the preflight above for first boot. The optional legacy prepare_rig.sh
assumes a dedicated Linux host, a standard home directory and the checkout
at ~/llm_orchestration. Review its dry run with RIG_DRIVER_BRANCH set before
considering --apply. It changes host update policy and services. Manage NFS,
time synchronization and sudo privileges separately. Service examples use
riguser as a placeholder. The legacy installer renders the current user and group.
Set SHARED_ROOT on the controller for a nonstandard shared mount. For a custom
checkout set the same absolute RIG_HW_DIR for all runtime and guard processes.
Keep measured power limits local and check every card before enabling a profile.

## Mixed CUDA, Vulkan and optional host layers

Run inventory on the destination host. Select physical cards by the current
inventory and preserve their order in the tensor split. Explicit local profiles
can use runtime_backend cuda_vulkan with an image built for the host. Set
the image in the profile. Check that the CUDA library contains code for
every selected generation and that both backends work inside that image.
For example, the tested Pascal and Ampere combination needed CUDA targets
61 and 86. A build for 86 alone failed on a GTX 1060. Do not reuse those
targets blindly for another host. Keep the working image and test a new tag.

The launcher pins multiple CUDA cards by hardware UUID. For multiple Vulkan
cards it predicts local ordinals in PCI address order, preserving requested
tensor order across vendors. This prediction is driver dependent. On mixed
and Vulkan launches the readiness check compares runtime PCI evidence to
the planned physical cards and requires measured model buffers on each.
Missing, reordered or unrecognized identities fail closed. A log format
change or a different driver order may therefore require another mapping.

Use allow_partial_offload true and a positive n_gpu_layers for intentional
CPU placement. The managed runtime checks the observed layer count, total
context, selected GPU allocations and host reserve. It keeps the existing
no-swap limit for these loads. A host mapping alone does not establish
how many layers run on the CPU. Compare reported offload counts, memory
pressure and end-to-end time. Warm up and test two independent requests
before offering the profile for concurrent use. Stop it and verify lease
release. Automatic selection for an untested topology remains experimental.
