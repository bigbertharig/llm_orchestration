# Bring up one new GPU rig

Use the [rig smoke and acceptance checklist](RIG_ACCEPTANCE.md) to choose a
fresh or existing host setup, initialize Docker for managed operation, and
verify the first model before testing larger placements.

The only product checkout needed here is llm_orchestration. The local
lifecycle API and hardware executor live in this tree. Gateway, Harness and
Benchmarking are optional clients. No existing rig's controller state, model
scores, SSH keys or power plan belong on a new machine.

## Replace a runtime host

1. Stop new admissions to the old host and let active work finish. Record
   the reviewed source revision, runtime build, model digests and endpoints.
2. Install on the replacement and run the preflight below. Compare device
   count and memory with the expected hardware. Recheck mounts, drivers,
   visibility inside containers and any power controls. Device ordinals can
   change even when the same cards move between slots.
3. Validate a small load, inference and release with the
   [acceptance checklist](RIG_ACCEPTANCE.md). Verify memory returns and
   no lease remains before increasing concurrency.
4. Switch clients and tunnels to the new controller. Verify a real request
   from each required client. Keep the old controller drained until the new
   route works. For rollback, drain the replacement before restoring traffic.

## Get the source

Use Python 3.11 or newer on the Linux GPU host. Clone the repository as
shown below, or transfer a verified release bundle from a trusted build
machine and run both preflight commands from the extracted directory.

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
3. Try a starter below or follow [standalone operations](STANDALONE.md) to register a local GGUF
   profile, acquire controller ownership, start with one suitable device,
   renew ownership and observe readiness. Test a local request. Stop the
   profile, release ownership and verify cleanup before testing splits.
4. Use the optional Benchmarking repository for controlled comparisons
   and calibration only. A new host needs its own measurements. Never
   inherit another host's placement thresholds or copy experimental
   ordinals into production settings.

## Try a starter model

Run commands from the Orchestration checkout. The `./rig` launcher uses its
`.venv`. If your system already has the same checkout installed as `rig`, you
can use that command instead. Gateway and Benchmarking are optional.

```bash
./rig models list
./rig models pull minicpm5:2b
```

| Starter ID | Approximate download | What to try |
|---|---:|---|
| `minicpm5:2b` | 1.56 GB | Verify the first GPU can answer a prompt |
| `ministral-3:8b` | 5.20 GB | Follow a short instruction |
| `phi-4:14b` | 9.05 GB | Compare a larger dense model |
| `qwen4:35b-a3b` | 36.01 GB | Try a mixture of experts |
| `nemotron-3.5-bolt:74b-a9b` | 39.03 GB | Test a larger placement across GPUs |

Download sizes describe disk space. GPU memory also depends on context,
runtime buffers and placement. The list shows file presence. Pull checks
the file and resumes an interrupted transfer when the publisher supports it.
It refuses to replace a mismatched existing GGUF. Use the first directory in
`model_search_roots` or the default `~/.local/share/llm-orchestration/models`.
Pass the same `--directory /path/to/models` to list, pull and run to override it.

On an idle NVIDIA rig with an installed runtime image, check the hardware
and controller before starting. Replace GPU 0 with an available index.

```bash
./rig scan
./rig status
./rig controller show
./rig models run minicpm5:2b --gpus 0
./rig models run minicpm5:2b --gpus 0 --prompt "Explain what VRAM does in one sentence."
./rig lease list
```

The default question asks for 2 + 2 and checks for exactly `4`. Each run
verifies the file, registers a local test profile with one 2,048-token slot,
claims temporary controller ownership, requests admission, sends one local
prompt and unloads. The file and registration stay available for reuse.
Use `--image your-local-tag` for a compatible image you have built. To test a
split, pass a comma-separated list such as `--gpus 0,1` after checking capacity.
A successful test does not promote a candidate or publish a chat route.

If a controller already owns the rig, use that controller for managed loads.
If a run is interrupted, inspect `./rig observe`, `./rig controller show` and
`./rig lease list` before retrying. For ongoing chat, configure the
[control service and published routes](CONTROL_PLANE.md) and connect Gateway.

The [five starter entries](../shared/model_library/starters.json) pin publisher
revisions and refer to the [shipped library](../shared/model_library/model_library.json)
by model ID. MiniCPM5 includes a pinned SHA-256. The other four obtain SHA-256
from the pinned publisher file metadata on first pull and retain a local receipt.
Check publisher filenames, revisions, sizes and checksums when changing the list.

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
