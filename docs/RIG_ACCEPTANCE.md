# New rig smoke and acceptance

## Choose a setup path

| Fresh Linux | Existing Linux installation |
| --- | --- |
| Install a supported driver for the physical cards. Provision the container runtime, model storage, guard and control service using site-specific configuration. | Inventory the driver, GPU workloads, services and storage first. Use an isolated interpreter and a compatible runtime. Schedule changes around existing workloads and retain the prior configuration. |

Start with [new rig preflight](NEW_GPU_RIG.md). Compare what PCIe enumerates with the devices the driver can open and the devices the selected backend can initialize. Record VRAM per device, PCI addresses and stable GPU identities, current utilization, temperature, PCIe links, host RAM and available disk. A device can appear in PCIe inventory while its driver or CUDA initialization fails.

## Initialize the managed container runtime

The Orchestration control CLI and Gateway run as Python services. Docker packages the managed inference runtime. The managed observer needs Docker CLI access to the daemon, even before the first model is loaded. Native inference can be checked separately.

1. Match the runtime image's toolkit and target architectures to the host driver and actual GPU models. See the [runtime image guide](../shared/scripts/llama_runtime/README.md) and [NVIDIA compatibility matrix](https://docs.nvidia.com/datacenter/tesla/drivers/latest/cuda-toolkit-driver-and-architecture-matrix.html).
2. Provision Docker Engine and its CLI on the GPU host. For NVIDIA containers, follow NVIDIA's [Container Toolkit setup](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) for the chosen rootful or rootless daemon. On an existing host, inspect active workloads and daemon settings before a restart. Treat rootful Docker socket access as administrative access.
3. Verify `docker info` and `docker ps` with the same account and Docker context or socket that the rig CLI will use. Run the vendor [GPU container check](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/sample-workload.html), then verify backend enumeration inside the selected runtime image.
4. Run `rig observe` with the same environment and confirm the GPU and container report. Track daemon access, GPU access inside a container, backend initialization, and successful inference as separate results.

## Choose a model and run a quick smoke

Reuse a compatible local model or download one if the rig is empty. A quantized instruction model around 0.3B to 1B parameters makes a small starting point. For a larger single-card baseline, an existing 1B to 5B model or the intended workload model is useful. Check file size, quantization, runtime support and usable VRAM separately. Budget context and runtime buffers alongside weights.

Record the model source, revision, hashes, quantization, runtime build, backend, initial context, concurrency and intended placement. Start with one slot and a conservative context. Use the model's supported chat template. Choose a placement based on current inventory. Use [Orchestration starters](NEW_GPU_RIG.md#try-a-starter-model) to pull and verify MiniCPM5 2B for a first inference test.

For the managed path, follow [standalone registration and lifecycle](STANDALONE.md). Prove a small known-answer request. Verify that weights are on the intended GPU and that observed offload matches the profile. Stop the runtime and confirm its allocation, port and lease are released. A native endpoint smoke establishes its own inference result. Gateway managed chat integration has a separate [control-plane configuration](CONTROL_PLANE.md).

## Deeper acceptance

1. Repeat the small test on each GPU in isolation. Record any new driver errors and verify cleanup after every run.
2. Measure one model on a single card before testing a split. Reuse the same model bytes, quantization, prompts, runtime and context for a useful comparison. Record actual placement, load time, time to first token, throughput, VRAM and temperature.
3. If the intended workload needs combined VRAM, test a model that exceeds one card's usable VRAM and fits across the planned placement with room for context. Verify weights on each participating GPU.
4. Repeat load and unload, then run a representative sustained workload. Record duration, concurrency, sampled thermals, failures and cleanup. Define stop conditions using the site's guard and operating limits before the test.

The [Benchmarking runtime runner](https://github.com/bigbertharig/benchmarking/tree/master/docker/bench-runtime) can exercise either a native or managed inference endpoint. The [quick smoke](examples/rig-quick-smoke.json) and [acceptance](examples/rig-acceptance.json) configurations are optional inputs to its `--config` option. Confirm every check passed in its summary and retain independent GPU-placement proof. Benchmarking can refine a profile after the first verified inference.
