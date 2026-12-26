# Offline chat placement and reservation checks

Scope is an isolated Orchestration experiment. There is no service hook, second
live allocator or hardware launch path. The source study is a site-private
reference revision. The existing accelerator inventory, telemetry, controller
and lease store remain authoritative.

- placement_screen.py accepts canonical card rows with measured used_mb, explicit health_ok and stable identity. The caller supplies verified device-class names, backend capabilities and per-role peak MiB. Use the current inventory generation and a fresh whole-rig controller snapshot. A missing or stale guard, changed generation, lease or claim prevents a clear screen. A fit still requires an atomic claim and fresh runtime mapping. Never identify a moved GPU by ordinal or PCI address alone.
- admission.py models a single host's accounting transaction using a disposable SQLite database. Reserve each parent and spare before attach. Credit memory already visible in telemetry only with evidence for the same live request. Hold uncertain outcomes until reconciliation. Never open a production database with this prototype.
- Run the repository virtual environment's python -m pytest -q shared/scripts/rig/experiments/chat_pool from the checkout root. The checks include a two-process race and simulated device and controller changes.

No scheduler setting is promoted here. The prior worker used synthetic one-slot policies and time-sliced decoding. Keep independent per-host budgets for CPU memory and device VRAM. The next rig needs fresh device mapping, headroom and server-level failure testing.

## Comparing measured chat tiers

tier_replay.recommend compares observed restore and generation cost for
one matched workload. With repark=True each tier must also have a measured
save and detach for that exact window. Never fill missing values with a
different run or extrapolate from token rate. The caller must supply a
trusted grouping key and distinct matched sample IDs. Include the rig
inventory generation, topology, model and engine revisions, context depth,
concurrency, token budget and relevant runtime flags in that grouping.

Two or more distinct, unanimous observations give a descriptive preference.
Mismatched profiles, duplicate IDs, missing data, uncertain cleanup, wrong
answers, changed token IDs, ties or contradictory comparisons yield no
preference. This is an offline ranking exercise. Two observations are
insufficient for a service rollout. Even a preference never authorizes use
of RAM or a GPU. The controller must first verify available memory, fresh
device mapping, health, leases and ownership.
