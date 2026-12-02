# Mixed GPU card behavior on Bryan's rig (2026-12-02)

These are direct llama.cpp experiments on the GPU host. They establish runtime capability and card behavior, not managed Orchestration admission. The host-native Vulkan build uses llama.cpp commit `7d58ebd90fb169f49ef5c55c953ef8c8e1413096` on Ubuntu 25.10. AMD RX Vega 64 cards at PCI `0b:00.0` and `13:00.0` were capped at 180 W by the versioned rig power profile. GPU indices below are llama Vulkan indices for this boot, not stable identities.

The [compact result summary](evidence/mixed_gpu_20261202/mixed_gpu_summary_20261202.json) contains exact commands, per-card memory placement, endpoint timings, and sensor summaries. The [compressed raw evidence](evidence/mixed_gpu_20261202/mixed_gpu_evidence_20261202.tar.gz) contains each server log, request result, quarter-second card samples, and experiment scripts. Raw files also remain on the GPU host under `~/.local/state/llm_orchestration/mixed_vulkan_native/`.

## Runtime finding

The drivers coexist on the host. The pinned Ubuntu 26.04 Vulkan container enumerated AMD but failed to initialize the NVIDIA Vulkan ICD despite NVIDIA device and driver-library exposure. Its error was `Could not get 'vkCreateInstance' via 'vk_icdGetInstanceProcAddr' for ICD libGLX_nvidia.so.0`. The existing NVIDIA runtime image exposes only CUDA. A native Vulkan build enumerated all six NVIDIA and two AMD cards and successfully used both vendors in one llama process. This is a container image/runtime problem, not a driver requirement to isolate vendors. A combined CUDA+Vulkan image build was started and preserved at roughly 76% compilation; CUDA+Vulkan inference remains untested.

## Controlled card comparison

All rows use Qwen2.5 Coder 7B Q4, llama.cpp Vulkan layer mode, 180 W Vega caps, one request with 256 generated tokens, and either 2K allocated context / 97 prompt tokens or 8K allocated context / 2,281 prompt tokens. Pair rows used equal tensor split. These are single runs; the long-context prompt and thermals differ from the short run. Placement logs confirm all 29 layers on the selected GPU(s).

| Placement | Short decode tok/s | Long decode tok/s | Long prompt tok/s |
|---|---:|---:|---:|
| Vega `0b:00.0` alone | 41.7 | 40.9 | 504 |
| Vega `13:00.0` alone | 51.4 | 49.5 | 526 |
| Two Vegas, one split model | 22.0 | 21.4 | 646 |
| GTX 1070 + Vega `13:00.0`, one split model | 28.2 | 27.4 | 170 |
| RTX 3090 Ti + Vega `13:00.0`, one split model | 50.2 | 38.2 | 128 |

The two Vegas are not interchangeable in measured decode speed: `13:00.0` was about 23% faster than `0b:00.0` on the long run. It reached 80 ?C junction during the long solo run; `0b:00.0` reached 69 ?C. Both reported about 170 W average during long solo inference and peaked near the 180 W cap. These data alone do not identify the cause of the speed gap. The `0b:00.0` card's PCIe Gen 2 x1 riser is a known configuration.

Splitting the small 7B model across two cards reduced decode speed, including with AMD+AMD; the overhead is not unique to crossing vendors. The RTX 3090 Ti + Vega pair lost more speed at the longer prompt than the other pairs. The first-request short-context prefill timings on NVIDIA Vulkan were inconsistent, so do not use them as sustained prefill comparisons. A same-build GTX 1070 solo short run reached 37.8 decode tok/s; historical NVIDIA CUDA records use different runtime and contexts and are not controlled baselines.

## Capacity and context

| Model and cards | Layers on GPU | Short decode tok/s | 8K context decode tok/s | 8K prompt tok/s |
|---|---:|---:|---:|---:|
| Qwen2.5 Coder 14B, GTX 1070 + Vega | 49/49 | 17.9 (160 tokens) | ? | ? |
| Qwen2.5 Coder 14B, RTX 3090 Ti + Vega | 49/49 | 27.4 (160 tokens) | ? | ? |
| Qwen3.5 35B A3B, RTX 3090 Ti + two Vegas | 41/41 | 20.4 | 22.1 | 142 |
| Qwen3.5 35B A3B, GTX 1070 + two Vegas | 41/41 | 22.6 | 22.5 | 235 |
| Nemotron 3.5 Bolt 74B A9B, RTX 3090 Ti + GTX 1070 + two Vegas | 89/89 | 14.3 | 11.1 | 102 |

The 35B GGUF is 20.5 GiB; the 74B GGUF is 36.4 GiB. The Nemotron split used `--tensor-split 4,1,1,1` in device order RTX 3090 Ti, Vega `0b`, GTX 1070, Vega `13`. Its model buffers were 20,327 / 4,427 / 5,267 / 6,648 MiB, respectively. At 2K context, the most constrained Vega still had about 1,335 MiB free after model, context, and compute allocation. Both 2K and 8K context loads answered requests with all layers on GPUs. Cold Nemotron load took 713 seconds; the second load took 512 seconds. These load times include repeated storage reads and should not be interpreted as GPU throughput.

The 35B three-card placements peaked at 61 ?C AMD junction and near the 180 W AMD cap during the longer run. Nemotron's sparse work kept measured AMD average power low during decode; its short run peaked at 42 ?C AMD junction. No GPU reset or card disappearance was observed during these runs.

## Independent chats

Two separate 7B servers pinned to the individual Vegas answered concurrently at 41.7 and 51.4 decode tok/s, matching their solo rates. A Vega `13` server alongside an RTX 3090 Ti server answered concurrently at 51.2 and 108.2 tok/s. Each server log names only its selected GPU, all 29 layers were on that GPU, and all four deterministic responses had the same SHA-256. Separate chats therefore coexist without the per-token split overhead seen when one model spans cards. These are direct servers; managed lease and admission behavior is still untested.

## Orchestration implications

Keep one Orchestration repository and one rig policy surface. Select devices by stable PCI/vendor identity and translate to backend-specific runtime names at launch; Vulkan indices here are ephemeral. Admit only combinations whose container or native runtime passes device enumeration, placement, context-fit, and endpoint checks. An AMD+NVIDIA layer split works in the native Vulkan backend, while CUDA+Vulkan in one process remains an experiment. Benchmarking can keep portable prompt and scoring workloads; device selection, launch, power caps, sensor collection, and failure diagnosis belong to Orchestration.
