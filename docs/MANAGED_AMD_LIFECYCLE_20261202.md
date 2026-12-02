# Managed AMD and mixed-vendor lifecycle on Bryan's rig (2026-12-02)

The rig-local `rig-lifecycle/1` API now admits explicit AMD card selections, acquires its normal leases, starts a selected Vulkan or CUDA+Vulkan llama container through the model-load lock, verifies observed layer placement, and stops/releases it. The Pi's authenticated `rig-control request rig.status` reports both AMD cards and guard telemetry. These are live experimental paths; the Pi Manager's automatic model selection and admission have not been calibrated for AMD.

[Raw lifecycle receipts and container logs](evidence/managed_amd_20261202/managed_amd_lifecycle_receipts.tar.gz) contain request/response JSON, layer and buffer logs for the two-card loads, overlap refusal, concurrent chats, final idle/empty-lease state, guard snapshot, and image identity. The GPU host also retains the receipts under `~/.local/state/llm_orchestration/managed_amd_20261202/`. Previous direct runtime characterization remains in [mixed GPU card behavior](MIXED_GPU_CARD_BEHAVIOR_20261202.md).

## Device and runtime mapping

The existing integer rig lease IDs remain NVIDIA indices. AMD IDs occupy a separate range derived from PCI BDF; on this installation Vega `0000:0b:00.0` is rig ID `3816` and Vega `0000:13:00.0` is `5864`. Their render nodes were `renderD134` and `renderD135` for this boot. Inventory and receipts include PCI identity; the render node is resolved at launch. Moving a card to a different PCI address changes its rig ID, so persisted local profiles should be reviewed after a hardware move.

An explicit local profile selects `runtime_backend: vulkan` for AMD-only or `runtime_backend: cuda_vulkan` for a mixed selection. The managed launcher exposes only selected render nodes and NVIDIA device requests, sets the llama device order, and labels containers with rig lease IDs. The AMD-only image is the pinned upstream Vulkan image. The mixed image `llama-mixed-runtime:20261202` is a local package of the tested CUDA+Vulkan binary; its packaging Dockerfile is versioned, but the image itself is not yet a published portable artifact. NVIDIA-only loads retain their existing CUDA launch path.

Automatic `model_fit` and fit-based lease requests still consider only calibrated NVIDIA cards. The AMD tests use explicit card IDs, context, model, and tensor split. AMD power limits are checked against the installed rig profile before launch. The always-on guard now includes AMD edge and junction temperatures, power draw, utilization, and the two 180 W caps in its samples and total power line.

## Live lifecycle checks

| Managed operation | Result |
|---|---|
| One Vega `13:00.0`, Qwen2.5 Coder 7B Q4, 2K context | Lease `[5864]`; ready; answered `156`; stop released lease and removed container. |
| Both Vegas, Qwen2.5 Coder 14B Q4, 2K context | Lease `[3816,5864]`; 49/49 layers; model buffers 3,917/4,231 MiB; answered `156`; stopped cleanly. |
| RTX 3090 Ti CUDA + Vega `13:00.0` Vulkan, same 14B | Lease `[0,5864]`; 49/49 layers; model buffers 3,917/4,231 MiB; answered `156`; stopped cleanly. |
| Two independent managed 7B chats, one per Vega | Both ready and answered `156` concurrently. An overlapping lease preview for the first Vega returned `conflict`; both stops released leases. |
| Final state | Rig idle; no profiles, leases, claims, or test containers. Pi control status sees eight devices, including both AMD IDs, and guard level `ok`. |

The managed placement receipt maps `CUDA0` and `Vulkan0` or `Vulkan0` and `Vulkan1` back to the leased rig IDs. The mixed-load API receipt was captured before the parser accepted padding in its CUDA projection row; `mixed_cuda_vulkan/placement_reparsed.json` derives both projection rows from the unchanged container log. The launcher removes a container if readiness fails or the served model identity differs. These requests used short arithmetic checks to exercise lifecycle and placement, not to characterize throughput; the direct card speed/context runs are documented separately.

## Remaining work

The Pi Manager cannot yet choose AMD automatically or publish AMD-backed offers from model-fit evidence. The local mixed image needs a repeatable build and distribution path before use on another rig. The current site still uses integer lease IDs, with PCI-qualified identity carried in inventory; a versioned vendor-qualified ID contract would remove the need for the AMD numeric range. Cross-boot recovery and managed 35B/74B loads were not exercised in this pass. The guard reports AMD edge temperature for its shared threshold and records junction temperature separately; thresholds should be calibrated from longer AMD stress runs.

Verification on the Pi: 129 rig hardware tests and 151 control-plane tests passed. The existing runtime-lock fixture was updated to install the explicit 100 W test power profile required by the earlier portable power-policy change.
