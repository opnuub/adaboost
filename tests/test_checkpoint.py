from __future__ import annotations

import errno
import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any, Callable

import pytest

import budoux_pipeline.checkpoint as checkpoint_module
from budoux_pipeline.checkpoint import (
    CheckpointState,
    CheckpointIntegrityError,
    NULL_HASH,
    canonical_json_bytes,
    commit_checkpoint,
    read_checkpoint,
    read_current_checkpoint,
    retain_checkpoint_history,
    select_recovery_checkpoint,
    validate_weight_file,
)


def _weight(path: Path, values: list[float]) -> dict[str, object]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"".join(struct.pack("<f", value) for value in values))
    return validate_weight_file(path, len(values))


def _rewrite_rehashed_manifest(
    manifest_path: Path,
    mutate: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_bytes())
    mutate(manifest)
    manifest.pop("checkpoint_content_hash", None)
    manifest["checkpoint_content_hash"] = hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    return manifest


def _genesis(
    workspace: Path,
    name: str,
    *,
    values: list[float] | None = None,
) -> tuple[Path, CheckpointState]:
    run = workspace / name
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, values or [0.25, 0.75])
    state = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={"schema_version": 1, "fingerprint_hash": "4" * 64},
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(source, identity)],
        diagnostics={},
    )
    return run, state


def _checkpoint_chain(
    workspace: Path,
    name: str,
    generations: int,
) -> tuple[Path, list[CheckpointState]]:
    run = workspace / name
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    parent = NULL_HASH
    states: list[CheckpointState] = []
    for generation in range(generations):
        state = commit_checkpoint(
            run,
            generation=generation,
            parent_checkpoint_hash=parent,
            expected_current_hash=parent,
            last_completed_round=generation,
            next_round=generation + 1,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=generation,
            final_frame_hash=(
                NULL_HASH if generation == 0 else f"{generation:064x}"
            ),
            weights=[(source, identity)],
            diagnostics={},
        )
        states.append(state)
        parent = state.manifest_hash
    return run, states


def test_checkpoint_chain_and_retention(demo_workspace: Path) -> None:
    run = demo_workspace / "run"
    (run / "checkpoints").mkdir(parents=True)
    parent = NULL_HASH
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    for generation in range(4):
        state = commit_checkpoint(
            run,
            generation=generation,
            parent_checkpoint_hash=parent,
            expected_current_hash=parent,
            last_completed_round=generation,
            next_round=generation + 1,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=generation,
            final_frame_hash=(
                NULL_HASH if generation == 0 else f"{generation:064x}"
            ),
            weights=[(source, identity)],
            diagnostics={},
        )
        parent = state.manifest_hash
    recovered = select_recovery_checkpoint(run)
    assert recovered.generation == 3
    full = [
        path
        for path in (run / "checkpoints").glob("checkpoint-*")
        if (path / "weights").is_dir()
    ]
    assert sorted(path.name for path in full) == [
        "checkpoint-00000000000000000002",
        "checkpoint-00000000000000000003",
    ]
    anchors = list((run / "checkpoints" / "anchors").glob("anchor-*.json"))
    assert len(anchors) == 2


def test_strict_current_reader_rejects_stale_pointer(
    demo_workspace: Path,
) -> None:
    run = demo_workspace / "strict-current"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    parent = NULL_HASH
    states = []
    for generation in range(2):
        state = commit_checkpoint(
            run,
            generation=generation,
            parent_checkpoint_hash=parent,
            expected_current_hash=parent,
            last_completed_round=generation,
            next_round=generation + 1,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=generation,
            final_frame_hash=(
                NULL_HASH if generation == 0 else f"{generation:064x}"
            ),
            weights=[(source, identity)],
            diagnostics={},
        )
        states.append(state)
        parent = state.manifest_hash

    (run / "checkpoints" / "CURRENT").write_text(
        states[0].directory.name + "\n",
        encoding="ascii",
    )
    with pytest.raises(
        CheckpointIntegrityError,
        match="CURRENT does not name the newest",
    ):
        read_current_checkpoint(run)


def test_checkpoint_rejects_rehashed_shard_path_escape(
    demo_workspace: Path,
) -> None:
    run = demo_workspace / "shard-escape"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    state = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={
            "schema_version": 1,
            "fingerprint_hash": "4" * 64,
        },
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(source, identity)],
        diagnostics={},
    )
    manifest_path = state.directory / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["weight_shards"][0]["path"] = "../outside.f32"
    manifest.pop("checkpoint_content_hash")
    manifest["checkpoint_content_hash"] = hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    manifest_path.write_bytes(canonical_json_bytes(manifest))

    with pytest.raises(
        CheckpointIntegrityError,
        match="noncanonical or escapes",
    ):
        read_checkpoint(state.directory)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda manifest: manifest.__setitem__("unexpected", True),
            "manifest fields",
        ),
        (
            lambda manifest: manifest.pop("diagnostics"),
            "manifest fields",
        ),
        (
            lambda manifest: manifest.__setitem__("schema_version", True),
            "unsupported checkpoint schema",
        ),
        (
            lambda manifest: manifest.__setitem__("generation", False),
            "checkpoint generation is invalid",
        ),
        (
            lambda manifest: manifest.__setitem__("next_round", 2),
            "next round does not follow",
        ),
        (
            lambda manifest: manifest.__setitem__(
                "parent_checkpoint_hash", "a" * 64
            ),
            "generation/parent relationship",
        ),
        (
            lambda manifest: manifest.__setitem__("event_prefix_offset", 1),
            "round-zero checkpoint",
        ),
        (
            lambda manifest: manifest["runtime_fingerprint"].pop(
                "schema_version"
            ),
            "runtime fingerprint schema",
        ),
        (
            lambda manifest: manifest["reduction_topology"].pop(
                "schema_version"
            ),
            "reduction topology schema",
        ),
    ],
    ids=[
        "unknown-field",
        "missing-field",
        "boolean-schema",
        "boolean-generation",
        "round-gap",
        "genesis-parent",
        "genesis-event-prefix",
        "runtime-schema",
        "topology-schema",
    ],
)
def test_rehashed_manifest_cannot_bypass_exact_schema_and_round_validation(
    demo_workspace: Path,
    mutation: Callable[[dict[str, Any]], None],
    message: str,
) -> None:
    _, state = _genesis(demo_workspace, f"strict-{message[:8]}")
    _rewrite_rehashed_manifest(state.directory / "MANIFEST.json", mutation)

    with pytest.raises(CheckpointIntegrityError, match=message):
        read_checkpoint(state.directory)


def test_checkpoint_manifest_rejects_duplicate_json_keys(
    demo_workspace: Path,
) -> None:
    _, state = _genesis(demo_workspace, "duplicate-json-key")
    manifest_path = state.directory / "MANIFEST.json"
    raw = manifest_path.read_bytes()
    manifest_path.write_bytes(
        raw.replace(
            b'{"artifact_schema_version":1,',
            b'{"artifact_schema_version":1,"artifact_schema_version":1,',
            1,
        )
    )

    with pytest.raises(CheckpointIntegrityError, match="duplicate JSON key"):
        read_checkpoint(state.directory)


@pytest.mark.parametrize(
    ("field", "forged"),
    [
        ("sha256", "a" * 64),
        ("zero_count", 1),
        ("subnormal_count", 1),
        ("minimum", 0.5),
        ("maximum", 0.5),
        ("byte_order", "big"),
        ("dtype", "float64"),
        ("unrecognized", 1),
    ],
)
def test_rehashed_manifest_cannot_forge_any_weight_shard_identity_diagnostic(
    demo_workspace: Path,
    field: str,
    forged: Any,
) -> None:
    _, state = _genesis(demo_workspace, f"forged-shard-{field}")

    def mutate(manifest: dict[str, Any]) -> None:
        manifest["weight_shards"][0][field] = forged

    _rewrite_rehashed_manifest(state.directory / "MANIFEST.json", mutate)

    with pytest.raises(CheckpointIntegrityError, match="checkpoint shard"):
        read_checkpoint(state.directory)


@pytest.mark.parametrize(
    "identity_field",
    ["runtime_fingerprint", "reduction_topology"],
)
def test_rehashed_chain_rejects_changed_runtime_or_topology_identity(
    demo_workspace: Path,
    identity_field: str,
) -> None:
    run = demo_workspace / f"changed-{identity_field}"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    genesis = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={"schema_version": 1, "fingerprint_hash": "4" * 64},
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(source, identity)],
        diagnostics={},
    )
    child = commit_checkpoint(
        run,
        generation=1,
        parent_checkpoint_hash=genesis.manifest_hash,
        expected_current_hash=genesis.manifest_hash,
        last_completed_round=1,
        next_round=2,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={"schema_version": 1, "fingerprint_hash": "4" * 64},
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=1,
        final_frame_hash="5" * 64,
        weights=[(source, identity)],
        diagnostics={},
    )

    def change_parent_identity(manifest: dict[str, Any]) -> None:
        manifest[identity_field]["forged"] = True

    rewritten_parent = _rewrite_rehashed_manifest(
        genesis.directory / "MANIFEST.json",
        change_parent_identity,
    )
    _rewrite_rehashed_manifest(
        child.directory / "MANIFEST.json",
        lambda manifest: manifest.__setitem__(
            "parent_checkpoint_hash",
            rewritten_parent["checkpoint_content_hash"],
        ),
    )

    with pytest.raises(
        CheckpointIntegrityError,
        match="checkpoint ancestry identity changed",
    ):
        read_current_checkpoint(run)


def test_current_validation_recomputes_retained_parent_shard_diagnostics(
    demo_workspace: Path,
) -> None:
    run = demo_workspace / "corrupt-retained-parent"
    (run / "checkpoints").mkdir(parents=True)
    genesis_source = run / "scratch" / "genesis.f32"
    child_source = run / "scratch" / "child.f32"
    genesis_identity = _weight(genesis_source, [0.25, 0.75])
    child_identity = _weight(child_source, [0.5, 0.5])
    common = {
        "configuration_hash": "1" * 64,
        "implementation_digest": "2" * 64,
        "preparation_identities": {"manifest": "3" * 64},
        "runtime_fingerprint": {
            "schema_version": 1,
            "fingerprint_hash": "4" * 64,
        },
        "reduction_topology": {"schema_version": 1, "version": 1},
        "diagnostics": {},
    }
    genesis = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(genesis_source, genesis_identity)],
        **common,
    )
    child = commit_checkpoint(
        run,
        generation=1,
        parent_checkpoint_hash=genesis.manifest_hash,
        expected_current_hash=genesis.manifest_hash,
        last_completed_round=1,
        next_round=2,
        event_prefix_offset=1,
        final_frame_hash="5" * 64,
        weights=[(child_source, child_identity)],
        **common,
    )
    assert read_current_checkpoint(run).manifest_hash == child.manifest_hash
    (genesis.directory / "weights" / "shard-00000000.f32").write_bytes(
        struct.pack("<ff", 0.0, 1.0)
    )

    with pytest.raises(
        CheckpointIntegrityError,
        match="checkpoint ancestry gap",
    ):
        read_current_checkpoint(run)


def test_retention_refuses_symlinked_shard_without_touching_target(
    demo_workspace: Path,
) -> None:
    run = demo_workspace / "retention-symlink"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    state = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={
            "schema_version": 1,
            "fingerprint_hash": "4" * 64,
        },
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(source, identity)],
        diagnostics={},
    )
    external = demo_workspace / "must-survive.f32"
    external.write_bytes(b"sentinel")
    shard = state.directory / "weights" / "shard-00000000.f32"
    shard.unlink()
    shard.symlink_to(external)

    with pytest.raises(CheckpointIntegrityError, match="shard entry is unsafe"):
        retain_checkpoint_history(run)
    assert external.read_bytes() == b"sentinel"


def test_checkpoint_validation_rejects_swapped_weights_directory(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, state = _genesis(demo_workspace, "weights-directory-swap")
    checkpoint = state.directory
    weights = checkpoint / "weights"
    displaced = checkpoint / "weights-displaced"
    replacement = checkpoint / "weights-replacement"
    replacement.mkdir(mode=0o700)
    original_shard = weights / "shard-00000000.f32"
    (replacement / original_shard.name).write_bytes(original_shard.read_bytes())
    (replacement / "counterfeit-evidence").write_bytes(b"preserve")

    real_validate = checkpoint_module._validate_weight_fd
    swapped = False

    def swap_after_shard_open(*args: Any, **kwargs: Any) -> dict[str, Any]:
        nonlocal swapped
        if not swapped:
            swapped = True
            weights.rename(displaced)
            replacement.rename(weights)
        return real_validate(*args, **kwargs)

    monkeypatch.setattr(
        checkpoint_module,
        "_validate_weight_fd",
        swap_after_shard_open,
    )

    with pytest.raises(
        CheckpointIntegrityError,
        match="namespace changed|weights directory",
    ):
        read_checkpoint(checkpoint)

    assert (weights / "counterfeit-evidence").read_bytes() == b"preserve"
    assert (displaced / original_shard.name).is_file()


def test_retention_rejects_weights_replacement_before_rmdir(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, state = _genesis(demo_workspace, "retention-weights-swap")
    checkpoint = state.directory
    weights = checkpoint / "weights"
    displaced = checkpoint / "weights-displaced"
    replacement = checkpoint / "weights-replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "counterfeit-evidence").write_bytes(b"preserve")

    real_unlink = checkpoint_module.os.unlink
    swapped = False

    def swap_after_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal swapped
        real_unlink(path, dir_fd=dir_fd)
        if not swapped and path == "shard-00000000.f32":
            swapped = True
            weights.rename(displaced)
            replacement.rename(weights)

    monkeypatch.setattr(checkpoint_module.os, "unlink", swap_after_unlink)

    with pytest.raises(
        CheckpointIntegrityError,
        match="weights changed during retention",
    ):
        checkpoint_module._remove_checkpoint_weights(
            state,
            allow_manifest_subset=False,
        )

    assert (weights / "counterfeit-evidence").read_bytes() == b"preserve"
    assert displaced.is_dir()


def test_checkpoint_stage_swap_before_publication_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = demo_workspace / "checkpoint-stage-swap"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    real_write = checkpoint_module._write_new_file
    captured: dict[str, Path] = {}

    def swap_after_manifest(
        path: Path,
        data: bytes,
        mode: int = 0o600,
    ) -> None:
        real_write(path, data, mode)
        if path.name != "MANIFEST.json":
            return
        stage = path.parent
        displaced = stage.with_name(stage.name + "-displaced")
        replacement = stage.with_name(stage.name + "-replacement")
        replacement.mkdir(mode=0o700)
        (replacement / "counterfeit-evidence").write_bytes(b"preserve")
        stage.rename(displaced)
        replacement.rename(stage)
        captured.update(stage=stage, displaced=displaced)

    monkeypatch.setattr(
        checkpoint_module,
        "_write_new_file",
        swap_after_manifest,
    )

    with pytest.raises(
        (CheckpointIntegrityError, checkpoint_module.ArtifactIntegrityError),
        match="checkpoint stage.*changed|changed while it was open",
    ):
        commit_checkpoint(
            run,
            generation=0,
            parent_checkpoint_hash=NULL_HASH,
            expected_current_hash=NULL_HASH,
            last_completed_round=0,
            next_round=1,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=0,
            final_frame_hash=NULL_HASH,
            weights=[(source, identity)],
            diagnostics={},
        )

    assert not (checkpoints / "checkpoint-00000000000000000000").exists()
    assert not (checkpoints / "CURRENT").exists()
    assert (captured["stage"] / "counterfeit-evidence").read_bytes() == b"preserve"
    assert (captured["displaced"] / "MANIFEST.json").is_file()


def test_commit_rejects_checkpoint_root_swap_after_readback_and_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, genesis = _genesis(demo_workspace, "commit-root-swap")
    checkpoints = run / "checkpoints"
    displaced = run / "checkpoints-displaced"
    replacement = run / "checkpoints-replacement"
    replacement.mkdir(mode=0o700)
    sentinel = replacement / "counterfeit-evidence"
    sentinel.write_bytes(b"preserve")
    source = run / "scratch" / "weights.f32"
    identity = validate_weight_file(source, 2)
    real_read = checkpoint_module._read_checkpoint_at
    swapped = False

    def swap_after_published_readback(
        checkpoints_fd: int,
        name: str,
        **kwargs: Any,
    ) -> CheckpointState:
        nonlocal swapped
        state = real_read(checkpoints_fd, name, **kwargs)
        if not swapped and name == "checkpoint-00000000000000000001":
            swapped = True
            checkpoints.rename(displaced)
            replacement.rename(checkpoints)
        return state

    monkeypatch.setattr(
        checkpoint_module,
        "_read_checkpoint_at",
        swap_after_published_readback,
    )

    with pytest.raises(CheckpointIntegrityError, match="root changed"):
        commit_checkpoint(
            run,
            generation=1,
            parent_checkpoint_hash=genesis.manifest_hash,
            expected_current_hash=genesis.manifest_hash,
            last_completed_round=1,
            next_round=2,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=1,
            final_frame_hash="5" * 64,
            weights=[(source, identity)],
            diagnostics={},
        )

    assert (checkpoints / sentinel.name).read_bytes() == b"preserve"
    assert not (checkpoints / "CURRENT").exists()
    assert (
        displaced / "checkpoint-00000000000000000001"
    ).is_dir()


def test_commit_rejects_run_ancestor_swap_before_current_and_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run, genesis = _genesis(demo_workspace, "commit-ancestor-swap")
    displaced = demo_workspace / "commit-ancestor-displaced"
    replacement = demo_workspace / "commit-ancestor-replacement"
    replacement.mkdir(mode=0o700)
    (replacement / "counterfeit-evidence").write_bytes(b"preserve")
    source = run / "scratch" / "weights.f32"
    identity = validate_weight_file(source, 2)
    real_replace = checkpoint_module._atomic_replace_file_at
    swapped = False

    def swap_before_current(
        parent_fd: int,
        name: str,
        data: bytes,
        *,
        display: Path,
    ) -> None:
        nonlocal swapped
        if not swapped and name == "CURRENT":
            swapped = True
            run.rename(displaced)
            replacement.rename(run)
        real_replace(
            parent_fd,
            name,
            data,
            display=display,
        )

    monkeypatch.setattr(
        checkpoint_module,
        "_atomic_replace_file_at",
        swap_before_current,
    )

    with pytest.raises(CheckpointIntegrityError, match="root changed"):
        commit_checkpoint(
            run,
            generation=1,
            parent_checkpoint_hash=genesis.manifest_hash,
            expected_current_hash=genesis.manifest_hash,
            last_completed_round=1,
            next_round=2,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=1,
            final_frame_hash="5" * 64,
            weights=[(source, identity)],
            diagnostics={},
        )

    assert (run / "counterfeit-evidence").read_bytes() == b"preserve"
    assert not (run / "checkpoints").exists()
    assert (
        displaced / "checkpoints" / "CURRENT"
    ).read_bytes() == b"checkpoint-00000000000000000001\n"


def test_retention_stays_on_pinned_root_and_preserves_counterfeit(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = demo_workspace / "retention-root-swap"
    checkpoints = run / "checkpoints"
    checkpoints.mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [0.25, 0.75])
    parent = NULL_HASH
    states: list[CheckpointState] = []
    with monkeypatch.context() as build_patch:
        build_patch.setattr(
            checkpoint_module,
            "retain_checkpoint_history",
            lambda *args, **kwargs: None,
        )
        for generation in range(3):
            state = commit_checkpoint(
                run,
                generation=generation,
                parent_checkpoint_hash=parent,
                expected_current_hash=parent,
                last_completed_round=generation,
                next_round=generation + 1,
                configuration_hash="1" * 64,
                implementation_digest="2" * 64,
                preparation_identities={"manifest": "3" * 64},
                runtime_fingerprint={
                    "schema_version": 1,
                    "fingerprint_hash": "4" * 64,
                },
                reduction_topology={"schema_version": 1, "version": 1},
                event_prefix_offset=generation,
                final_frame_hash=(
                    NULL_HASH if generation == 0 else f"{generation:064x}"
                ),
                weights=[(source, identity)],
                diagnostics={},
            )
            states.append(state)
            parent = state.manifest_hash

    displaced = run / "checkpoints-displaced"
    replacement = run / "checkpoints-replacement"
    replacement.mkdir(mode=0o700)
    sentinel = replacement / "counterfeit-evidence"
    sentinel.write_bytes(b"preserve")
    real_publish = checkpoint_module._publish_anchor_at
    swapped = False

    def swap_after_anchor(
        anchors_fd: int,
        anchors_dir: Path,
        state: CheckpointState,
    ) -> Path:
        nonlocal swapped
        destination = real_publish(anchors_fd, anchors_dir, state)
        if not swapped and state.generation == states[0].generation:
            swapped = True
            checkpoints.rename(displaced)
            replacement.rename(checkpoints)
        return destination

    monkeypatch.setattr(
        checkpoint_module,
        "_publish_anchor_at",
        swap_after_anchor,
    )

    with pytest.raises(
        CheckpointIntegrityError,
        match="retention root changed",
    ):
        retain_checkpoint_history(run)

    assert (checkpoints / sentinel.name).read_bytes() == b"preserve"
    assert not (checkpoints / "anchors").exists()
    assert not (
        displaced
        / "checkpoint-00000000000000000000"
        / "weights"
    ).exists()


def test_cross_device_checkpoint_copy_uses_supplied_buffer_bound(
    demo_workspace: Path,
    monkeypatch,
) -> None:
    run = demo_workspace / "copy-fallback"
    (run / "checkpoints").mkdir(parents=True)
    source = run / "scratch" / "weights.f32"
    identity = _weight(source, [float(index) for index in range(32)])
    source_identity = (source.stat().st_dev, source.stat().st_ino)
    observed_reads: list[int] = []
    original_read = os.read

    def refuse_link(*args, **kwargs):
        raise OSError(errno.EXDEV, "injected cross-device link")

    def observe_read(descriptor: int, size: int) -> bytes:
        info = os.fstat(descriptor)
        if (info.st_dev, info.st_ino) == source_identity:
            observed_reads.append(size)
        return original_read(descriptor, size)

    monkeypatch.setattr(checkpoint_module.os, "link", refuse_link)
    monkeypatch.setattr(checkpoint_module.os, "read", observe_read)
    state = commit_checkpoint(
        run,
        generation=0,
        parent_checkpoint_hash=NULL_HASH,
        expected_current_hash=NULL_HASH,
        last_completed_round=0,
        next_round=1,
        configuration_hash="1" * 64,
        implementation_digest="2" * 64,
        preparation_identities={"manifest": "3" * 64},
        runtime_fingerprint={
            "schema_version": 1,
            "fingerprint_hash": "4" * 64,
        },
        reduction_topology={"schema_version": 1, "version": 1},
        event_prefix_offset=0,
        final_frame_hash=NULL_HASH,
        weights=[(source, identity)],
        diagnostics={},
        weight_buffer_bytes=17,
    )

    assert observed_reads
    assert set(observed_reads) == {17}
    copied = state.directory / "weights" / "shard-00000000.f32"
    assert copied.read_bytes() == source.read_bytes()


def test_retention_finishes_an_anchored_partial_shard_removal(
    demo_workspace: Path,
) -> None:
    run = demo_workspace / "partial-retention"
    (run / "checkpoints").mkdir(parents=True)
    sources = [
        run / "scratch" / "weights-0.f32",
        run / "scratch" / "weights-1.f32",
    ]
    identities = [
        _weight(sources[0], [0.25, 0.75]),
        _weight(sources[1], [0.5, 0.5]),
    ]
    parent = NULL_HASH
    states = []
    for generation in range(3):
        state = commit_checkpoint(
            run,
            generation=generation,
            parent_checkpoint_hash=parent,
            expected_current_hash=parent,
            last_completed_round=generation,
            next_round=generation + 1,
            configuration_hash="1" * 64,
            implementation_digest="2" * 64,
            preparation_identities={"manifest": "3" * 64},
            runtime_fingerprint={
                "schema_version": 1,
                "fingerprint_hash": "4" * 64,
            },
            reduction_topology={"schema_version": 1, "version": 1},
            event_prefix_offset=generation,
            final_frame_hash=(
                NULL_HASH if generation == 0 else f"{generation:064x}"
            ),
            weights=list(zip(sources, identities, strict=True)),
            diagnostics={},
        )
        states.append(state)
        parent = state.manifest_hash

    interrupted = states[1]
    checkpoint_module._publish_anchor(
        run / "checkpoints" / "anchors",
        interrupted,
    )
    (
        interrupted.directory
        / "weights"
        / "shard-00000000.f32"
    ).unlink()

    retain_checkpoint_history(run)

    assert not (interrupted.directory / "weights").exists()
    assert (interrupted.directory / "MANIFEST.json").is_file()
    recovered = select_recovery_checkpoint(run)
    assert recovered.generation == 2


def test_new_anchor_records_every_schema_runtime_and_topology_identity(
    demo_workspace: Path,
) -> None:
    run, states = _checkpoint_chain(
        demo_workspace,
        "complete-anchor-identity",
        3,
    )
    anchors = list((run / "checkpoints" / "anchors").glob("anchor-*.json"))
    assert len(anchors) == 1
    anchor = json.loads(anchors[0].read_bytes())
    genesis = states[0].manifest

    assert anchor == {
        "schema_version": 2,
        "checkpoint_schema_version": genesis["schema_version"],
        "artifact_schema_version": genesis["artifact_schema_version"],
        "event_schema_version": genesis["event_schema_version"],
        "frame_chain_schema_version": genesis[
            "frame_chain_schema_version"
        ],
        "generation": 0,
        "checkpoint_content_hash": states[0].manifest_hash,
        "parent_checkpoint_hash": NULL_HASH,
        "configuration_hash": genesis["configuration_hash"],
        "implementation_digest": genesis["implementation_digest"],
        "preparation_identities": genesis["preparation_identities"],
        "runtime_fingerprint": genesis["runtime_fingerprint"],
        "reduction_topology": genesis["reduction_topology"],
        "last_completed_round": 0,
        "next_round": 1,
        "event_prefix_offset": 0,
        "event_prefix_hash": NULL_HASH,
    }


def test_legacy_anchor_remains_valid_when_authenticated_by_compact_manifest(
    demo_workspace: Path,
) -> None:
    run, states = _checkpoint_chain(
        demo_workspace,
        "legacy-anchor-compatibility",
        3,
    )
    anchor_path = next(
        (run / "checkpoints" / "anchors").glob("anchor-*.json")
    )
    anchor_path.write_bytes(
        canonical_json_bytes(
            checkpoint_module._legacy_anchor_projection(states[0])
        )
    )

    recovered = select_recovery_checkpoint(run)

    assert recovered.generation == 2


def test_duplicate_or_forked_anchor_generation_is_rejected(
    demo_workspace: Path,
) -> None:
    run, _ = _checkpoint_chain(
        demo_workspace,
        "forked-anchor",
        3,
    )
    anchors_dir = run / "checkpoints" / "anchors"
    original_path = next(anchors_dir.glob("anchor-*.json"))
    fork = json.loads(original_path.read_bytes())
    fork["checkpoint_content_hash"] = "a" * 64
    fork_path = anchors_dir / (
        f"anchor-{fork['generation']:020d}-"
        f"{fork['checkpoint_content_hash']}.json"
    )
    fork_path.write_bytes(canonical_json_bytes(fork))

    with pytest.raises(
        CheckpointIntegrityError,
        match="duplicate or forked ancestry anchor|forked ancestry anchor",
    ):
        select_recovery_checkpoint(run)


def test_canonical_anchor_identity_mutation_is_rejected(
    demo_workspace: Path,
) -> None:
    run, _ = _checkpoint_chain(
        demo_workspace,
        "mutated-anchor-identity",
        3,
    )
    anchor_path = next(
        (run / "checkpoints" / "anchors").glob("anchor-*.json")
    )
    anchor = json.loads(anchor_path.read_bytes())
    anchor["runtime_fingerprint"]["forged"] = True
    anchor_path.write_bytes(canonical_json_bytes(anchor))

    with pytest.raises(
        CheckpointIntegrityError,
        match="anchor/checkpoint identity mismatch",
    ):
        select_recovery_checkpoint(run)
