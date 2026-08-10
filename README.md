# Scalable BudouX training pipeline

This directory contains one independently implemented, external-memory BudouX
training pipeline.  The adjacent `../budoux` checkout is never imported or
invoked by production code; it is a pinned, read-only expected-result oracle
used only by tests.

The complete public command surface is:

```text
pipeline.py train --config <config.json>
pipeline.py resume --run-dir <run>
pipeline.py verify --run-dir <run>
pipeline.py benchmark --config <config.json>
```

Run every Python command in the existing `ada` environment and prevent bytecode
from escaping the task-owned cache:

```sh
PYTHONDONTWRITEBYTECODE=1 conda run -n ada python pipeline.py train --config example.json
```

Do not install or change packages for this project.

## Version 1 configuration

Version 1 has no defaults. Every field below is required, and unknown fields,
duplicate JSON keys, non-finite values, invalid widths, and unsafe path
relationships are rejected.

```json
{
  "schema_version": 1,
  "source": {
    "path": "source.txt",
    "kind": "segmented_text",
    "encoding": "utf-8",
    "label_scale": 1
  },
  "output": {
    "run_dir": "runs/example",
    "model_scale": 1000
  },
  "preparation": {
    "conflict_threshold": 1.0,
    "feature_threshold": 10,
    "encoded_chunk_bytes": 4194304,
    "max_record_bytes": 1048576
  },
  "training": {
    "rounds": 10000,
    "checkpoint_every_rounds": 100
  },
  "resources": {
    "workers": 1,
    "shard_target_bytes": 67108864,
    "feature_block_size": 4096,
    "active_data_buffer_bytes": 16777216,
    "queue_capacity_items": 2,
    "queue_message_bytes": 1048576,
    "queue_capacity_bytes": 8388608,
    "rss_cap_bytes": 4294967296,
    "retained_artifact_cap_bytes": 2147483648,
    "minimum_free_disk_bytes": 8589934592
  }
}
```

Relative source and run paths resolve from the configuration file. The resolved
run must be a nonsymlinked descendant of this project's `runs/` directory.
`train` and `benchmark` refuse to adopt or overwrite an existing target.

Raw input is strict UTF-8 text. U+2581 (`▁`) marks a phrase boundary. Universal
newline conversion is applied, while a UTF-8 BOM, NUL, and other valid code
points remain literal. Public input containing a tab is rejected because the
compatible record format is unescaped TSV.

## Run durability

A training run contains:

```text
RUN.json
manifests/
prepared/
events/
checkpoints/
reports/
scratch/
weights.txt
model.json
```

The persistent sibling `<run>.lock` is the only durable coordination artifact
outside the run. New targets are assembled in a separate stage and atomically
published. `RUN.json` records the staged scratch directory's device/inode
identity; worker registries repeat it, and recovery refuses a missing or
replacement scratch before trusting any endpoint record. Logical training
events form a byte-framed SHA-256 chain.
Checkpoints are immutable; `CURRENT` advances only after the event prefix and
all weight shards are durable. The newest two full checkpoints and compact
content-addressed ancestry anchors are retained. Version-2 anchors authenticate
the checkpoint, artifact, event, and frame schemas together with the
configuration, preparation, implementation, runtime fingerprint, round/event
prefix, worker topology, dtype, epsilon, and thread policy. Legacy version-1
anchors remain readable only when their compact manifest authenticates the
missing fields.

`resume` selects the newest fully valid checkpoint, truncates all later event
bytes, reconstructs disk-backed feature scores from raw float32 event bytes, and
deterministically recomputes subsequent rounds. It refuses changed code,
configuration, source, runtime, numerical policy, topology, or ancestry.

All public source, run, stage, checkpoint, report, and cleanup operations walk
from an open trusted directory and reject symlink components. Long-lived source,
invocation, scratch, and publication-stage descriptors bind later reads and
renames to the objects that were validated. Cleanup is exact-name,
descriptor-relative, and marker- or inode-validated; it never discovers targets
with a broad glob. A same-UID hostile process can theoretically race the tiny
interval between a final name/inode check and a name-based POSIX rename, because
macOS/POSIX has no general rename-by-open-descriptor primitive. Every observable
swap is rejected, and no symlink is followed. Test-owned cleanup moves targets
to unpredictable same-parent quarantines with the host's atomic no-replace
rename; quarantine collisions and restoration racers are preserved rather than
overwritten. Before mutating a directory tree, it recursively preflights every
descendant without following symlinks and refuses special objects. Ownership
inventories and the primary `OWNERSHIP.json` marker are removed only after all
disposable entries, so a mid-cleanup failure restores a still-authenticated
root.

## Memory, storage, and measurements

The implementation never materializes the complete source, encoded corpus,
posting table, weight vector, or feature-score vector in a production run.
Prepared rows, postings, indexes, scores, and checkpoints are disk-backed.
`active_data_buffer_bytes` is partitioned explicitly among:

- bounded serialized shard descriptors,
- the disk-backed score-table cache,
- bounded metric reservoirs, and
- transient worker, queue, reducer, checkpoint, and auditor buffers.

The shard reservation is logical serialized metadata; interpreter, array
runtime, and compiled-code overhead is governed separately by aggregate RSS.
Every coordinator and worker reports `resource.getrusage` RSS at 0.5-second
intervals and immediately before normal exit. RSS report schema 2 requires at
least two samples per registered identity, a final sample, no observed gap over
one second, exactly one coordinator, exactly the configured workers, and no
unregistered child. The accepted value is the maximum sum of processes alive at
the same sample time; sequential or respawned children are not cumulatively
summed. A killed or incomplete cohort is crash evidence, never RSS acceptance.

Per-round reducer I/O counters are deterministic application-level bytes, not
filesystem device-write accounting. They include every reducer input scan,
posting-index and posting-body byte read, random weight/class read, temporary
feature block write and reread, staged-weight read/write, and normalized-weight
read/write. Preparation counters include both source passes, published
artifacts, and mirrored manifests. Reports label predictions and measured
observations separately. Event, audit, checkpoint, and final-model traffic is
reported separately where applicable; filesystem metadata traffic, `fsync`,
storage-engine page amplification, and kernel caching are outside these logical
counters.

The feasibility harness tries the required sharded-demo sizes from largest to
smallest, refuses any configuration that violates the hard gates, and compares
one worker with the selected two-worker candidate. The final manual report is
the authority only when its current-schema validator accepts it against the
current source. Such a report records whether the full 200,000-boundary,
100-round two-worker run confirmed that topology under the conservative
aggregate-RSS gate, along with checkpoint overhead, recovery lost work,
interrupted/resumed equivalence, 1x/4x/8x scaling, and
10,000-/100,000-round projections. It retains the complete production
implementation inventory; requires every benchmark, overhead, and interruption
child `RUN.json` to carry that same source-tree digest; retains compact
checkpoint-preflight, active-buffer, and sampled session-disk evidence; and
reopens every retained model to verify its reported size and SHA-256 before
publication. A source change therefore invalidates old feasibility evidence
instead of silently reusing it.

The retained
`runs/.manual-feasibility-session-b837b013d97660c7f4453f66/` report is
intentionally preserved historical evidence. It predates the current source
binding, outer test-control accounting, and retained-evidence schema, and the
current validator rejects it. It must not be cited as current completion
evidence; a fresh socket-capable manual run must publish a new uniquely named
session.

## Tests

Fast tests and source fixtures live under `tests/`. Generated corpora, run
products, caches, and scratch data are placed only in explicitly owned
directories below `runs/` or `tests/.scratch/`; they never enter the fixture
directory.

```sh
PYTHONDONTWRITEBYTECODE=1 \
conda run -n ada python tests/run_tests.py -q
```

`tests/run_tests.py` creates a fresh mode-`0700`, marker-owned test-control
directory below `runs/`, routes the pytest cache/base temporary directory and
all controllable Python, JAX, compiler, and system temporary caches beneath it,
forwards every remaining argument to pytest, and removes only that
inode-authenticated directory through a private quarantine after pytest exits.
`tests/conftest.py` refuses a direct pytest invocation that bypasses this
containment. During the manual feasibility test, every hard storage gate counts
both the manual session tree and this still-live outer test-control tree. Public
demo configurations subtract the latter from their retained-artifact cap, so
their per-checkpoint session preflight still enforces the aggregate 2 GiB bound.
Every demo preflight additionally reserves 512 MiB of bounded future growth for
owned Python, JAX/XLA, compiler, cache, and temporary directories; generated
source bytes are also counted as future growth in both the ownership and
leave-free calculations.

The oracle tests verify the adjacent checkout commit and its complete
path/size/SHA-256 inventory before and after use. The README smoke source has
SHA-256
`47a9de04dd8921f36a8b1f1d12655411804e3f225436db8f347dd4084740f2f5`.
At pinned commit `48443bb90f2d5f33b87a0fc312a965419699be51`, the four
actual oracle scripts produce:

```text
encoded.txt  7dc53af0ee65d7883a17223dbfbe20589eaeeee5b8f6418362fd0a51a5278999
cleaned.txt  7dc53af0ee65d7883a17223dbfbe20589eaeeee5b8f6418362fd0a51a5278999
weights.txt  e31411fe4fd5346faeb36b14677546551ab3aaecc2ec40bae9b6f645e1620878
model.json   3c14d656f626b2550910a9b3a49427f7d6851c4eda231a983a993d4538ec1ada
```

Disk-heavy and long-round cases are marked `manual` and run sequentially. The
terms “fast suite” and “manual suite” describe local test tiers; they do not
claim that CI or a pull request exists.

```sh
PYTHONDONTWRITEBYTECODE=1 \
conda run -n ada python tests/run_tests.py -q --run-manual
```

The `--run-manual` invocation runs the fast tests plus every opt-in manual test.
Across that complete invocation it exercises the 10,000-round exact shadow,
complete crash matrix, canonical sharded demo with interrupted/resumed
equivalence, grouped/expanded audits, sequential scale benchmarks, and the
external-memory probe. The retained feasibility report is narrower: it records
the sharded demo, interruption/resume, checkpoint-overhead sequence, and scale
benchmarks. Other pytest cases use separately marker-owned disposable
workspaces and are evidenced by the overall pytest result, not by that compact
feasibility report.

## Scope of the demo

Passing this demo does **not** certify huge-corpus runtime or capacity, a natural
real-language numerical trajectory, held-out model quality, a 100,000-round
production decision, or a seven-day service objective. Real full-corpus
training, production-scale duplicate runs, held-out quality gating, and rollback
rehearsal are intentionally out of scope. The inputs and decisions required for
that later campaign are listed in
[`PRODUCTION_CERTIFICATION.md`](PRODUCTION_CERTIFICATION.md).
