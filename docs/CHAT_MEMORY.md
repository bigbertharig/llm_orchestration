# Shared chat memory and recovery

**Owner** `llm_orchestration`. Historical evidence paths below are relative to `~/benchmarking/results/local/20261213/` on the Pi. For new runs use a new dated folder under `~/benchmarking/results/local/` after verifying the external drive is mounted.

## Project 1 ? Current decision

Prioritize active, independent worker requests on warm weights. Keep
checkpoint support available and pause further parking comparisons until
local sessions demonstrate a need to resume after eviction. Cloud main chats
do not estimate local KV demand. The older restore studies below remain useful
for regressions and placement research.

On one warm 27B process with eight 8K slots, four bursts per client count
took a median 2.217 seconds serially and 1.126 seconds in parallel. Both
passed six of eight checks. These requests repeated the same prompts.
[Benchmark record](https://github.com/bigbertharig/benchmarking/tree/master/results/runtime_experiments/worker_routing_20261213)

Next measure distinct prompts, peak memory, fairness and cancellation at
1/2/4/8 arrivals. Verify that slots return after failure. Keep placement
defaults unchanged pending independent evidence. A worker budget describes
a request, while runtime reservations depend on the admitted profile.
For a [new rig](NEW_GPU_RIG.md), inventory first and preserve device identity.
Commit private revision reports incompatible bench and remote modes as busy before
launch. Separate GPUs on the same rig do not remove that mode constraint.

Orchestration owns model servers, device bindings, claims and capacity. Benchmarking owns the comparisons. Gateway only needs an instance-scoped offer, context limit, route and session identity. Coordinate GPU time with research (`benchmarking/docs/INFERENCE_RESEARCH.md`).

## Multi-GPU worker launch check, December 13

The first four-slot Qwen4 35B A3B request failed after the server reported
ready. Docker made the right five cards visible, but CUDA enumerated the
8 GiB card before a 6 GiB card. The 7,11,8,8,7 split put the 5,453 MiB
buffer on a 6 GiB card. Its projected free memory fell to 21 MiB and
cuBLAS could not create a handle when work arrived.

For a multi-card numeric device list, the runtime wrapper resolves UUIDs
on the host in the planned order and sets CUDA_VISIBLE_DEVICES inside
the container. The same split then left at least 1,603 MiB projected
free on every card. The original failure case passed on replay. Dry runs
use index placeholders. Keep actual UUIDs local.

A positive --parallel or -np override now becomes the slot count in the
launch spec and the load estimate. The per-slot context is the total
divided by that count. Verify the live slot count and context before
admitting work. This estimate does not account for every runtime allocation.
Include first-token checks in readiness trials, especially on mixed cards.

The eight-task benchmark compares one and four slots per model. Keep
routing and placement defaults unchanged until longer independent tasks
and a second rig reproduce the result.

## Why test RAM first

In the December 13 solo runs the same Qwen3.8 27B UD Q4_K_M model kept its main weights on the RTX 3090 Ti. The secondary chat used either host RAM or CUDA3, a GTX 1060. The model also had a 682 MiB CPU-mapped buffer in both. Each secondary context reserved 4,096 tokens. The 2,048-token runs show 256 MiB KV and 149.62 MiB recurrent state on the requested device. The weights did not migrate.

| Prefilled tokens | Host tokens/s | Spare tokens/s | Host attach + prefill | Spare attach + prefill |
|---:|---:|---:|---:|---:|
| 64 | 13.41 | 1.19 | 0.85 s | 7.38 s |
| 256 | 12.93 | 1.19 | 2.73 s | 29.20 s |
| 1,024 | 12.12 | 1.19 | 10.57 s | 116.22 s |
| 2,048 | 10.92 | 1.19 | 21.90 s | 232.83 s |

Host raw receipt (`project/results/chat-pool/night/gpu/q27-ram-d2048/result.json`) and spare raw receipt (`project/results/chat-pool/night/gpu/q27-faon-d2048/result.json`). The four runs per placement used 16 output tokens at 64 and 32 at the other depths. All four token sequences at each depth (two main references and two secondary chats) matched exactly. At depth 2,048 the main references ran at about 46 tokens/s. Secondary decode was 9.17 times faster on host than spare. These are single short greedy trials with padded counting prompts.

The host probe (`project/results/chat-pool/night/gpu/hostkv.cpp`) disabled offload_kqv, while the explicit-device probe (`project/results/chat-pool/night/gpu/variants.cpp`) selected the spare. That also changes how attention work is executed. Compare whole execution paths. The PCIe inventory (`project/results/chat-pool/night/pi/topology.txt`) shows x1 secondary NVIDIA links, but neither PCIe nor raw memory bandwidth alone has been established as the cause.

The smaller pair reversed the ranking. At 2,048 tokens, Qwen3 1.7B and Llama 3.2 3B ran at 1.46 tokens/s each on host (`project/results/chat-pool/night/gpu/hostram-d2048/result.json`) versus 44.01 and 36.03 on shared CUDA3 (`project/results/chat-pool/night/gpu/park-d2048/result.json`) before the save step. Select by model, depth and concurrency. See the December 13 paired follow-up below for Qwen27 and Qwen4.

## Evidence and open gates

| Gate | Evidence | Remaining work |
|---|---|---|
| A. Two resident models | December 10 had nine single-model lifecycles. December 13 (`project/results/chat-pool/gpu-20261213/README.md`) kept two processes resident with shared visible spares. | Measure backend overhead for each server and integrated HTTP startup. |
| B. Reuse | A released X and B reused X. On the small CUDA pair, each first process/spare use retained 70 MiB. Each warmed 4K chat added 452 MiB on X and 8 MiB on its parent. | Separate committed chat bytes, runtime overhead and driver retention. These costs are fixture-specific. |
| C/D. Concurrent | Separate and shared spares passed. The managed fixture (`project/results/chat-pool/gpu-20261213/managed/result.json`) closed 12 reservations and refused six excess requests. After synthetic races (`project/results/chat-pool/admission/README.md`), 12 live-memory races (`campaigns/20261213-pool/README.md`) each admitted one winner and then the waiting client. | Exercise real HTTP arrivals, lost replies and retries across process restarts. |
| E. Depth | cuda4-d4096 and mixed14-d4096 passed. Qwen27/Qwen4 shared 1060 decode fell to 0.97/1.11 tokens/s. | Real recall, repeated churn, mixed request lengths, long contexts and multiple users. |
| F. Recovery | Child loss (`project/results/chat-pool/gpu-20261213/recovery/result.json`), stale release rejection, CUDA-to-CUDA and CUDA-to-Vega (`project/results/chat-pool/night/gpu/park-vk/result.json`) restoration passed in probes. | Lose reply after actual attach, inject allocation failure, restart controller, cancel during prefill. State export carries the next token separately. Verify later tokens against uninterrupted execution. |
| G. Product | Prototype under an exclusive rig claim. | Integrate a per-server registry and atomic allocator, conformance tests, Gateway offers and rollback before promotion. |

## Test order

1. **Matched control.** Pin the runner (`project/results/chat-pool/night/gpu/matrix2.py`), hostkv binary, same GGUF, batch, flash setting and GPU UUID. Alternate primary, host and spare order, repeat at least three times per depth with cold and warm requests. Record attach and prefill separately where possible, first token, decode, full turn, PCIe traffic, CPU time, peak RAM and VRAM. Compare tokens and intervening primary-chat progress. Use fresh prose, code and retrieval prompts alongside the deterministic control.
2. **Paired capacity.** Reuse the paired controls (`campaigns/20261213-paired/README.md`) and time-sliced baseline (`campaigns/20261213-busy/README.md`). Vary prompt lengths and demand independently. Measure per-card peaks, first-token waits and tail latency.
3. **Park and resume.** Default GPU restoration passed. Use unique markers and verify isolation after advancing and re-saving state. Test eviction, cancellation and restart with longer histories.
4. **Failure and integration.** Keep destructive actions and benchmarks exclusive. Bind each request to owner, instance, model, context and stable hardware IDs. Serialize checks across parent scratch, shared devices and host memory. Count pending bytes once. Credit materialized bytes only with attribution. On timeout retain the reservation, query by original ID and verify actual placement before commit or proven absence before release. Fence stale actions after restart. Require no duplicate completion, unexplained warm growth, wrong placement or unrelated chat loss.

Inspect gpu_leases.py, kv_chat_control.py, chat_runtime.py, shared_chat_contract.py, accelerator_policy.py and llama_kv_chat_server.cpp against the active revision. Check per-instance locks, unique containers, context admission before attach, thread-local selectors and formatting for each model. Research (`benchmarking/docs/INFERENCE_RESEARCH.md`) owns the larger placement matrix and long KV performance series. Original design (`project/sources/02_DYNAMIC_CHAT_MEMORY_POOL.md`) and Basalt review (`project/sources/10_BASALT_ARCHITECTURE_LESSONS.md`).

## December 13 paired results

At 256 tokens the paired tests (`campaigns/20261213-paired/README.md`) finished both secondary turns in about 36 seconds on CPU, 45 seconds mixed, and 66 seconds sharing a GTX 1060. The Bolt run (`campaigns/20261213-bolt/terminal.json`) completed the planned service restoration after handoff.

Reactivation tests (`campaigns/20261213-resume/README.md`) passed at 64 and 256 tokens on prose and code. All 48 individual restores matched the next 32 greedy IDs. Both chats together took 0.21 to 0.23 seconds to restore to default GPU placement across case medians, adding 614 MiB aggregate device memory. Both original services returned ready. Prefer active GPU execution with RAM parking when headroom permits. The next experiment measured active primary latency. Multi-user admission and restart durability remain open.

## December 13 active chat latency

Time-sliced serving (`campaigns/20261213-busy/README.md`) passed four cases from 64 to 2,048 input tokens. Replaying the same saved continuations on GPU took 2.11 to 2.28 seconds across both models, compared with 8.85 to 10.60 seconds for CPU. All 48 secondary blocks and eight primary streams matched controls. Qwen4 primary latency roughly tripled even under GPU sharing. Keep idle state in RAM and prefer GPU resume. Test queueing, scheduling ratios and last-slot races before deployment.

## December 13 admission, scheduling and switching

The full report (`REPORT-20261213.md`) covers the one-slot budget, three scheduling ratios and two shuffled passes over 64 short snapshots. Twelve two-process races gave one winner each and every retry succeeded. At one slot, queueing beat CPU fallback for completion of two short turns. At two slots, giving the foreground two tokens per secondary token shortened its completion by 22 to 24 percent at little change in total time. Both banks occupied 6.83 GiB. All 128 resumed blocks matched their controls. Some controls coincided, so require unique markers and advancing turns in the next fixture. No production scheduling policy has changed.

## Hardware portability

Five-layout screen (`campaigns/20261213-portability/README.md`) passed on CUDA and mixed Vulkan placements. Six parked sessions per model, identical short workloads and three scheduling repeats per policy. Test another host and independent, longer requests before promotion.

## Follow-up on December 13

HTTP and depth results (`campaigns/20261213-depth/README.md`) and live rig discovery (`campaigns/20261213-discovery/README.md`). The two-slot server passed concurrent streaming, disconnect and history replay. The small models passed through 32K. Connect the authenticated Gateway and native checkpoint path next.

## Measured tier choice on December 13

Benchmarking results/runtime_experiments/gpu_replay_20261213 contains
the matched trials, verification and offline replay adapter. With Qwen3
1.7B and Llama 3.2 3B weights on a 3090 Ti, both 1060 and 1070 context
placements were exercised. Host RAM restored sooner. The spare card won
restore plus 16 tokens in all six first-window groups at 4K, 16K and 32K.
This does not supersede the earlier 27B measurements.

The offline tier_replay.py comparator passed the 31-test chat-pool suite.
It withheld all re-park preferences because each matched state had only
one advanced save. Measure both before recommending a switching policy.
Keep live selection unchanged. A deployment needs an authenticated session,
measured host and device headroom, controller admission, failure rollback
and replay after restart. Validate on another inventory before reuse.

## December 17 production behavior

Treat the rig as a false unified memory pool. Share one resident model
across independent chats where the runtime supports it. Account for
weights, runtime buffers, KV and context reservations on their physical
devices. A free GPU count cannot establish the number of available chats.
Host memory and other GPUs have different transfer and execution costs.

### How a measurement reaches a chat

1. In Benchmarking, record a managed comparison, review its output and
   cleanup checks, then pin the receipt in placement_evidence.json.
   Run scripts/active/export_model_library.py check after export.
2. In Orchestration, review shared/scripts/sync_model_library.py what-new,
   sync the approved library and run its check command on controller and
   rig. Check that both generated catalogs are current.
3. Automatic interactive fit first calculates a feasible control. The
   selector in shared/scripts/rig/measured_placement.py rechecks the
   ordered devices, split and fit against free resources. It matches
   hardware generation, stable identities, profile fingerprint, model
   filename, runtime image, context, parallelism and microbatch.
   Preserve explicit selections and runtime overrides.
4. Inspect placement_decision in the estimate or schedule preview.
   measured_interactive identifies the control and comparison. fit_policy
   records why a comparison was withheld. Require a matched control,
   equal trial counts, quality, parity, cleanup and disjoint timing ranges.
   To withdraw a result, remove the approval and regenerate and sync the
   library. Never edit generated catalogs to force a winner.

The first qualified case is Qwen2.5-Coder 7B Q4_K_M, interactive, 16K,
one slot and microbatch 64. Five short warm requests per layout support
a 3090 Ti preference over the 1070 for this configuration. The reported
latency describes the probe. Request complexity is not matched at runtime.
There is no inference here about sustained coding throughput, a different
model, split weights, KV relocation or CPU table placement.

### How a worker gets capacity

Gateway defers cold shared allocation until demand is known. Include
history, tool overhead and output allowance when sizing the request.
The control service records attach intent before calling the rig. On a
retry it can reconcile a lost reply using the same chat ID. It validates
the returned reservation and capacity before committing a new binding.
An existing undersized chat keeps its state. Handle capacity failure by
compacting or requesting another worker. Check instance and reservation
identity on lifecycle operations. Never reset a sibling to make room.

The live Qwen3.6 test replaced a 16K worker with a 32K worker while a 64K
sibling retained its 21 occupied tokens. Qwen4 passed four simultaneous
fixed slots with 8K filler and two reuse checks. Keep dynamic Qwen4
attachment experimental pending cross-device parity. Active host contexts
were 3.90–4.00 times slower on the two tested depths. Keep parked-state
restore decisions separate from active decode.

See Benchmarking results/runtime_experiments/interactive_placement_20261217
and context_tiers_20261217 for raw measurements and acceptance checks.

## Production review and recovery, December 17

The reviewed placement rows and three admission profiles now have
independent SHA-256 pins in shared/scripts/rig/reviewed_evidence.py.
Benchmarking checks the raw receipt. Orchestration checks the projected
values at import and again at point of use. These pins detect changes
to reviewed data. They assume a trusted code checkout and do not
authenticate the machine, model bytes or the container behind a tag.

- For a new approval, review the source receipt, matched conditions,
  outputs and teardown in Benchmarking. Compare the projected rows in
  the export with the receipt. Review the canonical digest from
  reviewed_evidence.digest in a separate Orchestration change. Never
  regenerate the approval automatically at boot. Both hosts need the
  same reviewed code and snapshot. An empty placement list is allowed.
- An unapproved import fails. Boot may retain a verified local snapshot.
  At fit time an altered ranking falls back to the ordinary fit policy.
  A missing or changed shared allocation profile admits zero new workers
  for the affected layout. Existing allocations can still be released.
- The NVIDIA fit budget uses the smaller of driver free and total minus
  used memory. Simulating an idle device retains driver reservations.
  GPU allocation estimates round context buffers up to 256 tokens and
  keep the requested logical size. Explicitly changing the size cannot
  select a measurement for the previous smaller context.
- Require llama-server /props to confirm slot count and context before
  advertising a ready managed server. Limit a chat to the smaller of the
  reported slot capacity and the total divided by parallelism. Four slots
  sharing 65,536 tokens can each offer at most 16,384. An unverified
  count or size blocks admission. Distinguish allocated capacity from
  depth at which recall has actually been tested.
- Bind each dynamic worker to its service instance, chat ID and reservation
  ID. Keep the intent across timeouts. If release cannot confirm a matching
  receipt or authoritative absence, retain ownership for reconciliation.
  A reused ID never authorizes resetting a replacement worker. An older
  worker binding without a stored reservation requires a fresh service
  instance after draining its users.

The December 6–17 review in Benchmarking MODEL_LIBRARY_CONTRACT.md
explains which comparisons qualify. No new performance measurements
were used to set these limits.
