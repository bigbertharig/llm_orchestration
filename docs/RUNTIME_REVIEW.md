# Reviewing runtime evidence

On a machine with only Orchestration installed, run

```sh
python3 tools/review_runtime.py candidate.json
```

Benchmarking creates the candidate using its TEST_RUNNER_GUIDE.md. Transfer just
this file. No shared drive, Gateway, database, or private experiment directory is
required. Exit zero means the structure and model name passed inspection. The
decision remains review_required even for an already registered Strata model.
The tool never writes a profile, schedules a GPU or runs a command from the bundle.

The runtime-evidence/1 contract in tools/review_runtime.py accepts only the run ID,
canonical model, engine, phase, SHA-256 identities of receipt, model, build, settings
and hardware, and points [target prompt tokens, concurrent slots, passing samples].
9B covers the specified concurrent chats. 9C requires two samples at each depth.
Magnitude and custom trials require a producer adapter. The bundle digest identifies
the exact file reviewed. Hashes identify artifacts and do not authenticate a sender.

Before promotion

1. Match the run and digests against a trusted producer record. For multi-file builds
   include all components and compile options in pinned manifests. Request a repeat
   for missing identities, changed hardware or an unverified workload.
2. Check performance, memory headroom, correctness and cancellation on the target rig.
   Keep each measured point separate. Never combine the deepest and widest runs
   into a new admitted workload.
3. Review the engine adapter, model pack, GPU placement, context, parallelism and
   cleanup in Orchestration. Magnitude and custom candidates have no automatic
   launcher. Existing Strata remains single-slot on GPU 0. A result cannot widen it.
4. Publish approved model knowledge through the existing model library export.
   Run shared/scripts/sync_model_library.py what-new, then sync and check. Review
   placement and shared admission approvals separately in shared/scripts/rig/reviewed_evidence.py.
   Ordinary runtime access requires approved status. Explicit benchmark use remains
   available for controlled retesting.

The rig operator can set RIG_STRATA_ROOT to an absolute installation directory
containing control/bin/strata, components and home-rig. Set it consistently for
all rig processes while idle. The default remains /data/bench-staging/strata-v0.2.10.
The setting selects an installation. It does not validate its build.

Controller load facts in src/rig_control/manager/core.py include the requested
engine, accelerator backend and CUDA image reference. Keep both fit.py readers
in sync. Ordinary CUDA calibration excludes known mismatches. Legacy untagged
rows remain eligible. A mutable image tag cannot establish binary identity.

## One terminal event for foreground jobs

For a finite noninteractive operation, give the supervisor this command as its
direct child from the repo root, replacing PROGRAM and its arguments.

```sh
python3 scripts/run_watched.py PROGRAM ARGUMENTS
```

The command must wait for the actual operation and exit nonzero on failure.
Do not wrap a detached submission, a daemon, or an existing completion producer.
The wrapper preserves stdout and stderr for the supervisor's log and keeps
receipts separate. It writes task-completion/1 only when the supervising parent
provides TASK_COMPLETION_FILE and TASK_COMPLETION_PARENT_PID. No dashboard
imports or callbacks are required. The supervisor owns delivery and retry.
