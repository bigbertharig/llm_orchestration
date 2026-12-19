# Planning a group of local agents

Benchmarking keeps the evidence and publishes the model library. Its trial
runner can request explicit managed loads. Normal agent planning reads only
the Orchestration catalog and current rig observations. Gateway has its own
descriptive projection. Neither consumer needs a running benchmark process.

## Import

1. In Benchmarking, run `python3 scripts/active/export_model_library.py check`
   after publishing. Inspect the scenario records in model_library_export.json.
2. In each Orchestration checkout, use
   `python3 shared/scripts/sync_model_library.py what-new`, then `sync` and
   `check` with the same script. The controller stores the supported subset
   in model_catalog.json under agent_scenarios. The rig receives its own
   model library and the matching source digest. A mismatch stops planning.
3. In Gateway, run `python3 tools/sync_model_library.py sync` and
   `python3 tools/sync_model_library.py check`. Query the local descriptive
   inventory with `python3 tools/sync_model_library.py query --task code_analysis`.
   This view cannot authorize or reserve hardware.

## Read-only control request

Use the existing authenticated rig-control environment.

```sh
rig-control request agents.plan --arguments '{"task":"code_analysis","agents":6,"context_tokens":16384}'
```

Each agent needs the requested logical context. Include input_tokens when a
minimum demonstrated prompt depth matters. To constrain the search, specify
model, profile or comparison_group. Scores are comparable only within one
group. Today the code_analysis score is the share of 24 focused questions
answered correctly with the required source coverage on one repository.

The planner ranks models by task score, then finds the smallest qualifying
single-GPU fixed-slot configuration per model. It preserves the tested slot
count even when a smaller group asks for those slots. It checks fresh guard
and device information and asks the rig to fit the full context with the
requested parallelism. Weights are shared. Each slot has independent
recurrent state and attention windows. A score by itself confers no capacity.
A recall result by itself confers no code-analysis score.

## Deployment checks on December 17

| Request on the idle rig | Result |
|---|---|
| Four agents, 16,384 tokens each | Qwen4 tools_thinking, four slots, 17/24 |
| Six agents, 16,384 tokens each | Inkling 2 Mini default, eight slots, 13/24 |
| Six agents with 14,000 verified input tokens | No qualifying live fit |
| Six agents restricted to Qwen4 | No qualifying live fit |

The Inkling eight-slot evidence covers 12,604 input tokens per slot.
Qwen4's four-slot evidence covers 8,249. Its older eight-slot result
lacks a confirmed model artifact and profile. Qwen3.8 scored 19/24 but
lacks a qualifying slot record in this projection.

These checks exercised the planner. They did not start a new benchmark or
dispatch agents. The recommendation is a cold-load proposal for one model.
It carries separate evidence IDs and requires normal managed admission,
live slot verification and ownership checks at execution. Shared dynamic
attachments, reuse of occupied services, mixed model groups and multi-GPU
layouts are outside this planner. Existing reviewed placement and admission
policies retain their independent checks.

## 64K Harness repository reviews

Use task `repository_review` for the frozen Harness comparison
`harness_26930d3_64k_24`. The comparison has its own retrieval budget and
repair policy. It remains separate from the earlier `code_analysis` ranking.
A zero score stays visible as measured evidence and excludes the model from
task selection. A positive score still needs an independently verified slot
shape with at least 65,536 tokens per reviewer and a successful live fit.
A single-chat depth receipt alone cannot authorize a fixed-slot group.
