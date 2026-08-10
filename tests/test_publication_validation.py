from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from budoux_pipeline import app
import budoux_pipeline.verify as verify_module
from budoux_pipeline.config import ResolvedConfig, load_config
from budoux_pipeline.errors import (
    ArtifactIntegrityError,
    ConfigurationError,
    ExitCode,
)
from budoux_pipeline.runfiles import (
    WORKING_REGISTRY_NAME,
    WORKING_TRANSACTION_NAME,
    load_run_manifest,
    run_scratch_identity,
)
from budoux_pipeline.verify import VerificationError
from budoux_pipeline.workers import (
    REGISTRY_SCHEMA,
    WORKER_REGISTRY_NAME,
    WORKER_STARTING_MARKER_NAME,
)


PACKAGE_INVENTORY_HASH = "a" * 64


def _config(
    workspace: Path,
    source: bytes,
    *,
    run_name: str,
    max_record_bytes: int = 512,
    feature_threshold: int = 0,
) -> ResolvedConfig:
    source_path = workspace / f"{run_name}-source.txt"
    source_path.write_bytes(source)
    document = {
        "schema_version": 1,
        "source": {
            "path": source_path.name,
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": run_name, "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": feature_threshold,
            "encoded_chunk_bytes": max(512, max_record_bytes),
            "max_record_bytes": max_record_bytes,
        },
        "training": {"rounds": 1, "checkpoint_every_rounds": 1},
        "resources": {
            "workers": 1,
            "shard_target_bytes": 512,
            "feature_block_size": 16,
            "active_data_buffer_bytes": max(2048, max_record_bytes),
            "queue_capacity_items": 2,
            "queue_message_bytes": 128,
            "queue_capacity_bytes": 256,
            "rss_cap_bytes": 512 * 1024 * 1024,
            "retained_artifact_cap_bytes": 1024 * 1024 * 1024,
            "minimum_free_disk_bytes": 1,
        },
    }
    config_path = workspace / f"{run_name}-config.json"
    config_path.write_text(
        json.dumps(document, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return load_config(
        config_path,
        host_rss_cap_bytes=1024 * 1024 * 1024,
        logical_cpu_count=1,
    )


def _stub_nonpreparation_work(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        app,
        "_baseline",
        lambda bootstrap: ({"runtime": "test"}, "package-hash"),
    )
    monkeypatch.setattr(
        app,
        "implementation_inventory",
        lambda project_root: {"source_tree_digest": "implementation-digest"},
    )
    monkeypatch.setattr(
        app,
        "_preflight",
        lambda config, *, source_size, existing_retained_bytes=0,
        estimated_boundaries=None: {
            "accepted": True
        },
    )


def _assert_validation_leaves_unpublished(
    config: ResolvedConfig,
    original_source: bytes,
) -> None:
    with pytest.raises(ConfigurationError) as captured:
        app._train_new(
            config,
            config.run_dir,
            SimpleNamespace(scratch_dir=config.run_dir.parent),
        )
    assert captured.value.exit_code == ExitCode.VALIDATION
    assert not config.run_dir.exists()
    assert config.source_path.read_bytes() == original_source
    stage_prefix = f".stage-{config.run_dir.name}-"
    assert not any(
        child.name.startswith(stage_prefix)
        for child in config.run_dir.parent.iterdir()
    )


def _minimal_run_with_scratch(
    workspace: Path,
    name: str,
) -> tuple[Path, Path]:
    run_dir = workspace / name
    scratch = run_dir / "scratch"
    scratch.mkdir(mode=0o700, parents=True)
    scratch_info = os.stat(scratch, follow_symlinks=False)
    manifest = {
        "schema_version": 1,
        "kind": "training_run",
        "package_inventory_before_hash": PACKAGE_INVENTORY_HASH,
        "run_layout_identities": {
            "schema_version": 1,
            "scratch": {
                "device": int(scratch_info.st_dev),
                "inode": int(scratch_info.st_ino),
            },
        },
    }
    (run_dir / "RUN.json").write_text(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return run_dir, scratch


def test_verify_rejects_package_inventory_mismatch_before_scratch_open(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, _ = _minimal_run_with_scratch(
        demo_workspace,
        "verify-package-inventory-mismatch",
    )
    monkeypatch.setattr(
        verify_module,
        "open_run_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "verify must reject package drift before opening run scratch"
        ),
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="package inventory changed since train",
    ):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash="b" * 64,
            project_root=demo_workspace,
        )


def test_verify_accepts_matching_package_inventory_before_artifact_walk(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, _ = _minimal_run_with_scratch(
        demo_workspace,
        "verify-package-inventory-match",
    )
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: {"verified": True},
    )

    report = verify_module.verify_run(
        SimpleNamespace(),
        run_dir,
        scratch_dir=demo_workspace,
        observed_runtime_fingerprint={},
        observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
        project_root=demo_workspace,
    )

    assert report == {"verified": True}


def test_resume_rejects_package_inventory_mismatch_before_recovery(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fingerprint = {"runtime": "test"}
    manifest = {
        "package_inventory_before_hash": PACKAGE_INVENTORY_HASH,
        "implementation_inventory": {"source_tree_digest": "implementation"},
        "runtime_fingerprint": fingerprint,
    }
    monkeypatch.setattr(
        app,
        "_baseline",
        lambda _bootstrap: (fingerprint, "b" * 64),
    )
    monkeypatch.setattr(app, "load_run_manifest", lambda _run_dir: manifest)
    monkeypatch.setattr(
        app,
        "recover_registered_workers",
        lambda *_args, **_kwargs: pytest.fail(
            "resume must reject package drift before worker recovery"
        ),
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="package inventory changed since train",
    ):
        app._resume(
            SimpleNamespace(),
            demo_workspace / "resume-package-inventory-mismatch",
            SimpleNamespace(),
        )


def test_resume_accepts_matching_package_inventory_and_reaches_training(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = _config(
        demo_workspace,
        "あ▁い\n".encode("utf-8"),
        run_name="resume-package-inventory-match",
    )
    config.run_dir.mkdir(mode=0o700)
    fingerprint = {"runtime": "test"}
    implementation = {"source_tree_digest": "implementation"}
    manifest = {
        "package_inventory_before_hash": PACKAGE_INVENTORY_HASH,
        "implementation_inventory": implementation,
        "runtime_fingerprint": fingerprint,
        "source_identity": {"sha256": "source"},
    }
    recovery_calls: list[Path] = []
    training_calls: list[Path] = []
    monkeypatch.setattr(
        app,
        "_baseline",
        lambda _bootstrap: (fingerprint, PACKAGE_INVENTORY_HASH),
    )
    monkeypatch.setattr(app, "load_run_manifest", lambda _run_dir: manifest)
    monkeypatch.setattr(
        app,
        "implementation_inventory",
        lambda _project_root: implementation,
    )
    monkeypatch.setattr(app, "run_scratch_identity", lambda _manifest: (1, 2))
    monkeypatch.setattr(
        app,
        "recover_registered_workers",
        lambda registry, **_kwargs: recovery_calls.append(Path(registry)),
    )
    monkeypatch.setattr(
        app,
        "scan_source_for_preflight",
        lambda *_args, **_kwargs: (SimpleNamespace(size=12), 3),
    )
    monkeypatch.setattr(app, "owned_tree_size", lambda _run_dir: 0)
    monkeypatch.setattr(app, "_preflight", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(
        app,
        "_prepare",
        lambda *_args, **_kwargs: {"prepared": True},
    )
    monkeypatch.setattr(
        app,
        "run_training",
        lambda _config, run_dir, *_args, **_kwargs: training_calls.append(
            Path(run_dir)
        ),
    )

    app._resume(
        config,
        config.run_dir,
        SimpleNamespace(scratch_dir=demo_workspace),
    )

    assert recovery_calls == [
        config.run_dir / "scratch" / "worker-registry.json"
    ]
    assert training_calls == [config.run_dir]


def test_verify_refuses_displaced_run_scratch_before_artifact_walk(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-displaced-scratch",
    )
    displaced = run_dir / "scratch-displaced"
    scratch.rename(displaced)
    scratch.mkdir(mode=0o700)
    sentinel = scratch / "sentinel"
    sentinel.write_bytes(b"counterfeit")
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "artifact verification must not run through counterfeit scratch"
        ),
    )

    with pytest.raises(ArtifactIntegrityError, match="durable RUN.json identity"):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert sentinel.read_bytes() == b"counterfeit"


def test_verify_reports_missing_published_scratch_as_integrity_failure(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-missing-scratch",
    )
    scratch.rmdir()
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "artifact verification must not run without published scratch"
        ),
    )

    with pytest.raises(
        ArtifactIntegrityError,
        match="cannot safely open the RUN-bound scratch",
    ):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )


def test_verify_rechecks_held_scratch_binding_before_success(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-midflight-scratch-swap",
    )
    displaced = run_dir / "scratch-displaced"

    def displace_during_verification(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, bool]:
        scratch.rename(displaced)
        scratch.mkdir(mode=0o700)
        return {"verified": True}

    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        displace_during_verification,
    )

    with pytest.raises(ArtifactIntegrityError, match="changed beneath"):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )


def test_verify_refuses_durable_manual_cleanup_registry(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-manual-cleanup-refusal",
    )
    scratch_identity = run_scratch_identity(load_run_manifest(run_dir))
    registry = scratch / WORKER_REGISTRY_NAME
    registry.write_text(
        json.dumps(
            {
                "schema_version": REGISTRY_SCHEMA,
                "state": "manual_cleanup_required",
                "refusal_reason": "incomplete_endpoint_authority",
                "generation_nonce": "a" * 32,
                "coordinator_pid": os.getpid(),
                "scratch_device": scratch_identity[0],
                "scratch_inode": scratch_identity[1],
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    os.chmod(registry, 0o600)
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "artifact verification must not run with recovery refusal state"
        ),
    )

    with pytest.raises(VerificationError, match="recovery refusal"):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert registry.is_file()


def test_verify_refuses_and_preserves_worker_starting_marker(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-worker-starting-marker",
    )
    marker = scratch / WORKER_STARTING_MARKER_NAME
    marker_bytes = b'{"state":"starting"}'
    marker.write_bytes(marker_bytes)
    os.chmod(marker, 0o600)
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "artifact verification must not run while startup is unresolved"
        ),
    )

    with pytest.raises(VerificationError, match="starting marker"):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert marker.read_bytes() == marker_bytes


def test_verify_rechecks_worker_authority_state_before_success(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-midflight-worker-start",
    )
    marker = scratch / WORKER_STARTING_MARKER_NAME
    marker_bytes = b'{"state":"starting-midflight"}'

    def start_worker_during_verification(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, bool]:
        marker.write_bytes(marker_bytes)
        os.chmod(marker, 0o600)
        return {"verified": True}

    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        start_worker_during_verification,
    )

    with pytest.raises(VerificationError, match="starting marker"):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert marker.read_bytes() == marker_bytes


@pytest.mark.parametrize(
    ("name", "message"),
    (
        (WORKING_REGISTRY_NAME, "working registry"),
        (WORKING_TRANSACTION_NAME, "working transaction"),
    ),
)
def test_verify_refuses_and_preserves_working_authority_at_entry(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    message: str,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        f"verify-{name}-entry",
    )
    authority = scratch / name
    authority_bytes = b'{"durable":"preserve"}'
    authority.write_bytes(authority_bytes)
    os.chmod(authority, 0o600)
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: pytest.fail(
            "artifact verification must not run with working authority state"
        ),
    )

    with pytest.raises(VerificationError, match=message):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert authority.read_bytes() == authority_bytes


@pytest.mark.parametrize(
    ("name", "message"),
    (
        (WORKING_REGISTRY_NAME, "working registry"),
        (WORKING_TRANSACTION_NAME, "working transaction"),
    ),
)
def test_verify_rechecks_working_authority_before_success(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    message: str,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        f"verify-{name}-midflight",
    )
    authority = scratch / name
    authority_bytes = b'{"durable":"appeared-midflight"}'

    def publish_authority_during_verification(
        *_args: object,
        **_kwargs: object,
    ) -> dict[str, bool]:
        authority.write_bytes(authority_bytes)
        os.chmod(authority, 0o600)
        return {"verified": True}

    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        publish_authority_during_verification,
    )

    with pytest.raises(VerificationError, match=message):
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert authority.read_bytes() == authority_bytes


def test_verify_preserves_primary_when_bound_scratch_close_fails(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_dir, scratch = _minimal_run_with_scratch(
        demo_workspace,
        "verify-scratch-close-primary",
    )
    scratch_fd = os.open(
        scratch,
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0),
    )
    real_close = os.close

    monkeypatch.setattr(
        verify_module,
        "open_run_scratch",
        lambda *_args, **_kwargs: scratch_fd,
    )
    monkeypatch.setattr(
        verify_module,
        "_verify_run_with_bound_scratch",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            VerificationError("injected verification primary")
        ),
    )

    def close_then_fail(descriptor: int) -> None:
        real_close(descriptor)
        if descriptor == scratch_fd:
            raise OSError("injected scratch close failure")

    monkeypatch.setattr(verify_module.os, "close", close_then_fail)

    with pytest.raises(
        VerificationError,
        match="verification primary",
    ) as captured:
        verify_module.verify_run(
            SimpleNamespace(),
            run_dir,
            scratch_dir=demo_workspace,
            observed_runtime_fingerprint={},
            observed_package_inventory_hash=PACKAGE_INVENTORY_HASH,
            project_root=demo_workspace,
        )

    assert any(
        "scratch descriptor close also failed" in note
        for note in getattr(captured.value, "__notes__", ())
    )


def test_empty_source_is_rejected_before_run_publication(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nonpreparation_work(monkeypatch)
    config = _config(
        demo_workspace,
        b"",
        run_name="empty-source-run",
    )
    _assert_validation_leaves_unpublished(config, b"")


def test_oversized_emitted_record_is_rejected_before_run_publication(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nonpreparation_work(monkeypatch)
    source = b"AB"
    config = _config(
        demo_workspace,
        source,
        run_name="oversized-record-run",
        max_record_bytes=16,
    )
    _assert_validation_leaves_unpublished(config, source)


def test_all_discarded_conflicts_are_rejected_before_run_publication(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nonpreparation_work(monkeypatch)
    monkeypatch.setattr(
        "budoux_pipeline.prepare.resolve_conflicts",
        lambda *args, **kwargs: SimpleNamespace(retained_records=0),
    )
    source = "A▁B".encode("utf-8")
    config = _config(
        demo_workspace,
        source,
        run_name="all-discarded-run",
    )
    _assert_validation_leaves_unpublished(config, source)


def test_empty_retained_catalogue_is_rejected_before_run_publication(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nonpreparation_work(monkeypatch)
    source = "A▁B".encode("utf-8")
    config = _config(
        demo_workspace,
        source,
        run_name="empty-catalogue-run",
        feature_threshold=1_000_000,
    )
    _assert_validation_leaves_unpublished(config, source)


def test_successful_staged_preparation_rebases_contract_to_published_run(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stub_nonpreparation_work(monkeypatch)
    source = "A▁B".encode("utf-8")
    config = _config(
        demo_workspace,
        source,
        run_name="successful-stage-run",
    )
    observed: dict[str, object] = {}

    def capture_training(
        supplied_config,
        run_dir,
        prepared,
        fingerprint,
        implementation_digest,
        *,
        resume,
        checkpoint_preflight,
    ) -> None:
        del supplied_config, fingerprint, implementation_digest
        observed["resume"] = resume
        observed["prepared"] = prepared
        observed["checkpoint_preflight"] = checkpoint_preflight
        assert run_dir == config.run_dir
        for key in ("catalogue_path", "groups_path"):
            path = Path(prepared[key])
            assert path.is_file()
            assert path.is_relative_to(run_dir)
        for shard in prepared["shards"]:
            for key in (
                "rows_path",
                "postings_path",
                "posting_index_path",
            ):
                path = Path(shard[key])
                assert path.is_file()
                assert path.is_relative_to(run_dir)

    monkeypatch.setattr(app, "run_training", capture_training)
    app._train_new(
        config,
        config.run_dir,
        SimpleNamespace(scratch_dir=demo_workspace),
    )

    assert config.run_dir.is_dir()
    assert observed["resume"] is False
    assert callable(observed["checkpoint_preflight"])
    assert (config.run_dir / "RUN.json").is_file()
    scratch_info = os.stat(
        config.run_dir / "scratch",
        follow_symlinks=False,
    )
    assert run_scratch_identity(load_run_manifest(config.run_dir)) == (
        int(scratch_info.st_dev),
        int(scratch_info.st_ino),
    )
    assert (
        config.run_dir / "reports" / "publication-ownership.json"
    ).is_file()


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [(0, 123), (200, 200)],
)
def test_preflight_uses_session_owned_size_and_demo_hard_gates(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    supplied: int,
    expected: int,
) -> None:
    tmp_path = demo_workspace
    config = SimpleNamespace(run_dir=tmp_path / "run")
    captured: dict[str, object] = {}
    monkeypatch.setattr(app, "owned_tree_size", lambda path: 123)

    def fake_disk_preflight(*args, **kwargs):
        captured.update(kwargs)
        return {"accepted": True}

    monkeypatch.setattr(app, "disk_preflight", fake_disk_preflight)
    assert app._preflight(
        config,
        source_size=10,
        existing_retained_bytes=supplied,
    ) == {"accepted": True}
    assert captured["target_parent"] == tmp_path
    assert captured["existing_retained_bytes"] == expected
    assert captured["estimated_boundaries"] is None
    assert captured["demo_session"] is True


def test_preflight_forwards_exact_streamed_boundary_count(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = SimpleNamespace(run_dir=demo_workspace / "run")
    captured: dict[str, object] = {}
    monkeypatch.setattr(app, "owned_tree_size", lambda path: 0)

    def fake_disk_preflight(*args, **kwargs):
        captured.update(kwargs)
        return {"accepted": True}

    monkeypatch.setattr(app, "disk_preflight", fake_disk_preflight)
    app._preflight(
        config,
        source_size=772_101,
        estimated_boundaries=200_000,
    )
    assert captured["estimated_boundaries"] == 200_000


@pytest.mark.parametrize(
    ("demo_scoped", "expected_retained"),
    [(True, 123), (False, 10)],
)
def test_preflight_counts_source_against_the_measured_ownership_scope(
    demo_workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    demo_scoped: bool,
    expected_retained: int,
) -> None:
    run_dir = demo_workspace / "child" / "run"
    source_path = demo_workspace / "source.txt"
    ownership_scope = demo_workspace if demo_scoped else run_dir
    config = SimpleNamespace(
        run_dir=run_dir,
        source_path=source_path,
    )
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        app,
        "_demo_session_scope",
        lambda _config: demo_workspace if demo_scoped else None,
    )

    def fake_owned_tree_size(path: Path) -> int:
        assert path == ownership_scope
        return 123

    def fake_disk_preflight(*args, **kwargs):
        captured.update(kwargs)
        return {"accepted": True}

    monkeypatch.setattr(app, "owned_tree_size", fake_owned_tree_size)
    monkeypatch.setattr(app, "disk_preflight", fake_disk_preflight)

    assert app._preflight(config, source_size=10) == {"accepted": True}
    assert captured["existing_retained_bytes"] == expected_retained
