# External repositories

The [four-repo map](README.md#the-four-repos) covers our own projects. This
page tracks outside runtime code used on the rig and research sources that
inform placement experiments. Original integration review on 2026-11-15. See [current heads](#upstream-watch).

| Upstream | License of upstream code | Role here | Current integration / source location |
|---|---|---|---|
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | [MIT](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) | `llama-server` runtime used by rig loads and workers | Build and image procedure: [llama runtime README](shared/scripts/llama_runtime/README.md). Check the image digest and source commit recorded by a campaign before replacing a runtime. |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | [MIT](https://github.com/Niko1221/Strata/blob/main/LICENSE) | Optional `backend: strata` in the rig's managed remote load path | Rig release bundle `/data/bench-staging/strata-v0.2.10` (Control/engine 0.1.56); Pi source checkout `~/Strata` at `baf16363` on 2026-11-15. The new source checkout does not alter rig loads. See [managed runtime](README.md#managed-strata-runtime). |
| [Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) | [Apache-2.0](https://github.com/Helldez/BigMoeOnEdge/blob/main/LICENSE) | Research source for expert placement; not the production runtime | Local research checkout at `930b2c9` on 2026-11-15. Experimental ownership and evidence are in [benchmarking](https://github.com/bigbertharig/benchmarking/blob/master/EXPERT_TENSOR_SHARDING_RESEARCH.md). |

These are code licenses for the named upstream repositories. Model weights, quantized packs, and any separately downloaded components carry their own terms; record those terms with the exact model artifact before redistributing or publishing a recipe.

## Checking for updates

The source links above are the upstream projects. A local checkout or release
pin is a snapshot, not an automatic update. For a checkout, run
`git -C PATH status --short --branch`, then `git -C PATH fetch origin` and
`git -C PATH log --oneline HEAD..origin/BRANCH` (replace PATH and BRANCH from
the table or the checkout's `git branch -r`). Review release notes and changes
before changing a deployed binary, model recipe, or benchmark baseline. Record
the new source revision and the validation receipt here when adopting it.

## Placement design references

The Pi llama.cpp review branch has a local chat-binding patch at
3376eb34e022 on 1579b0254. The
[prototype evidence](https://github.com/bigbertharig/benchmarking/tree/master/results/runtime_experiments/independent_chat_bindings_20261210)
and [runtime build guide](shared/scripts/llama_runtime/README.md) serve
different purposes. Check both before changing the runtime. Recheck
inventory, context fit, cancellation and restoration on each backend.
Basalt, localhostai and GPUStack inform design comparisons. They do not
supply admission policy. Keep [Benchmarking's source notes](https://github.com/bigbertharig/benchmarking/blob/master/EXTERNAL_REPOS.md)
with the evidence for each proposed policy.

## Upstream watch

Credit belongs to each linked project and its contributors. The table includes
design references as well as direct integrations. A head is an observation
of the default branch, independent of the revision reviewed, built or deployed.
Keep source notices and the license at the exact revision for copied work.
Track model and dataset terms separately. For design-only references, review
the relevant change before proposing local work. Never merge unrelated histories.

From a sibling Benchmarking checkout run
`python3 scripts/integration/upstream_watch.py` to compare all four repos,
or pass one checkout path. Use `--offline` for citation coverage and
`--refresh` to record new observations. Review the diff and record any
adoption with a pin, local changes and regression evidence before committing.
An unresolved lookup keeps the previous observation. Check moves or access
before changing its source. The UTC date is the last successful observation.

| Project and credit | Use or research topic | Observed default branch and revision | UTC date |
|---|---|---|---|
| [crgregersen/m10dis](https://github.com/crgregersen/m10dis) | Within-expert sharding, Pi review 71c69e3a2296 | [main cb5e8b777b32](https://github.com/crgregersen/m10dis/commit/cb5e8b777b3230d0880b8f81fe3f4c99d74040bb) | 2026-12-14 |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | Inference runtime, Pi source 3376eb34e022 | [master 8d406b03ce1e](https://github.com/ggml-org/llama.cpp/commit/8d406b03ce1e887e2ddee934e00960143bfc9d69) | 2026-12-14 |
| [gpustack/gpustack](https://github.com/gpustack/gpustack) | Scheduling and serving comparison | [main 26906d3ac4d1](https://github.com/gpustack/gpustack/commit/26906d3ac4d19e4ec2272f04c68c325c1bac81de) | 2026-12-14 |
| [Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge) | Expert placement study 930b2c9 | [main 9d245d5407ed](https://github.com/Helldez/BigMoeOnEdge/commit/9d245d5407ed73d8616636af795c7f61689d807a) | 2026-12-14 |
| [jesdga95/basalt](https://github.com/jesdga95/basalt) | Pooling, reclaim and split modes | [main 9388e424eac8](https://github.com/jesdga95/basalt/commit/9388e424eac8dafc26b68bddc8a46679127e90d1) | 2026-12-14 |
| [Minhaj401/localhostai](https://github.com/Minhaj401/localhostai) | Placement, pairing and mobile lifecycle | [main a3a6800ced73](https://github.com/Minhaj401/localhostai/commit/a3a6800ced73c02db0e95ce77497127985558faa) | 2026-12-14 |
| [Niko1221/Strata](https://github.com/Niko1221/Strata) | Runtime comparison, Pi source baf16363b440 | [main 68d642db54d4](https://github.com/Niko1221/Strata/commit/68d642db54d4e41054f74ff09d9d173dbcaa446d) | 2026-12-14 |
