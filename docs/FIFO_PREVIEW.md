## Equal-priority workload preview

The optional FIFO pilot uses the existing authenticated Gateway manager facade
and Orchestration control service. It is disabled by default. Set
`ORCHESTRATION_FIFO_PREVIEW=1` on a test controller to enable the preview.
Only Orchestration assigns ticket numbers. Gateway names and job names are
labels, not authenticated identities, and confer no privileges.

- POST `/v1/manager/workload-preview/submit` with a unique X-Request-ID and
  `{"gateway":"laptop","job":"freefall","model":"qwen3.8:27b","ctx":16384,"use":"chat"}`.
  Use chat, worker or benchmark to describe the actual workload. Replay a lost
  response with the same ID and payload. Keep the returned cancellation key private.
- GET `/v1/manager/workload-preview` to view the ordered queue and head decision.
  Only the head is evaluated. Earlier tickets block later ones regardless of size.
  A fresh rig report, controller ownership, safety admission, mode compatibility
  and a live placement preview are required for a proposed offer.
- POST `/v1/manager/workload-preview/withdraw` using the ticket and cancel_key
  from submission and a new request ID. This removes only that preview.
  Tickets expire after one hour. The preview is bounded at 64 pending intents.

The SQLite insert order defines first come across clients. Existing campaign
optimization operates within the head request. No other job can win by being
shorter. A ticket is neither a claim nor a lease. This pilot never dispatches,
preempts, stops or renews hardware work. Normal production paths are unchanged.
Any later execution must confirm the head again and use the existing guarded
admission and claim/lease paths. Never use a preview as permission to load.

Run `python -m pytest tests/control/test_fifo.py tests/control/test_campaign_preview.py`.
For a read-only rehearsal, put both repositories' src directories on PYTHONPATH,
then run `python tests/control/replay_gateway_fifo.py https://HOST/mobile/api/rig`.
Only the status GET is live. Two local Gateway clients talk to a temporary
Orchestration API. The replay tests holds during benchmark mode and intentionally
has no physical placement backend. Use the fixture tests for available capacity.

The December 29 replay found an active Flash Next benchmark lease. A 16K chat
request was blocked by bench mode. A later 4K request waited behind it, then
inherited the same mode hold after withdrawal. Six idle cards did not override
the mode rule. This verifies queue behavior, not concurrent model performance.
