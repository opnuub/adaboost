# Follow-up production certification

This document is the handoff for work that must happen after the deterministic
dummy-data demo. Demo success is necessary engineering evidence, not production
certification.

## Inputs that must be frozen

- The real segmented training corpus, with a content-addressed inventory and
  documented licensing/privacy review.
- A frozen validation set and a separately controlled held-out set.
- The pinned baseline model, evaluator implementation, quality metrics, and
  minimum acceptable gates.
- A suitable run volume whose measured free space and I/O characteristics
  satisfy the estimator with operational reserve.
- The production Python/JAX/XLA environment, machine class, worker topology,
  thread policy, and deployment artifact digest.

## Decisions and campaigns

1. Establish runtime, I/O, RSS, disk-growth, checkpoint-overhead, and recovery
   budgets for 100,000 rounds. Approve or reject that operating point from
   measured representative runs; projections alone are insufficient.
2. Run the real corpus while preserving the exact configuration, source,
   environment, event, checkpoint, and report identities.
3. Evaluate the frozen validation data during development. Unseal the held-out
   data only for the approved final candidate and record all comparisons.
4. Reproduce the selected run on independent suitable infrastructure and
   compare logical event frames, final shard hashes, weights, and model bytes.
5. Exercise interruption at representative checkpoint boundaries and prove the
   approved recovery-time and lost-work objectives.
6. Rehearse deployment and rollback with the pinned baseline model, including
   ownership, monitoring, stop conditions, and restoration verification.
7. Archive the evidence bundle and obtain explicit owners’ approval for model
   quality, capacity, reliability, privacy, and release.

No production claim should be made until every item above has an owner,
threshold, observed result, and signed decision.
