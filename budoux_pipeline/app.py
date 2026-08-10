"""Application dispatch loaded only after the standard-library bootstrap."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from .benchmark import run_benchmark
from .checkpoint import CheckpointIntegrityError
from .config import (
    PROJECT_ROOT,
    RUNS_ROOT,
    ResolvedConfig,
    strict_json_loads,
)
from .encoding import (
    SourceValidationError,
    scan_encoded_source_for_preflight,
    scan_source_for_preflight,
)
from .errors import (
    ArtifactIntegrityError,
    ConfigurationError,
    PipelineRuntimeError,
    ResourcePreflightError,
)
from .external import ExternalPreparationError
from .integrity import implementation_inventory
from .prepare import PreparationError, prepare_run
from .records import RecordError, WidthOverflowError
from .resources import (
    ResourceRefusal,
    checkpoint_disk_preflight,
    disk_preflight,
    owned_tree_size,
)
from .runfiles import (
    load_run_manifest,
    publish_benchmark_root,
    publish_training_run,
    run_scratch_identity,
    verify_package_inventory_continuity,
)
from .runtime import (
    BootstrapContext,
    package_inventory_hash,
)
from .storage import StorageError
from .trainer import TrainingError, TrainingIntegrityError, run_training
from .verify import VerificationError, verify_run
from .workers import recover_registered_workers


def _baseline(bootstrap: BootstrapContext) -> tuple[dict[str, Any], str]:
    fingerprint = bootstrap.runtime_fingerprint_before
    inventory = bootstrap.package_inventory_before
    if fingerprint is None or inventory is None:
        raise PipelineRuntimeError("launcher baseline was not captured")
    return fingerprint, package_inventory_hash(inventory)


_DEMO_SESSION_KINDS = frozenset({
    "demo_session",
    "manual_feasibility_session",
    "test_demo_workspace",
})


def _demo_session_scope(config: ResolvedConfig) -> Path | None:
    current = config.run_dir.parent
    try:
        if (
            os.path.commonpath((str(current), str(RUNS_ROOT)))
            != str(RUNS_ROOT)
        ):
            return None
    except ValueError:
        return None
    while True:
        marker = current / "OWNERSHIP.json"
        try:
            info = os.lstat(marker)
            if (
                not stat.S_ISLNK(info.st_mode)
                and stat.S_ISREG(info.st_mode)
                and info.st_uid == os.getuid()
            ):
                descriptor = os.open(
                    marker,
                    os.O_RDONLY
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0),
                )
                try:
                    opened = os.fstat(descriptor)
                    if (
                        not stat.S_ISREG(opened.st_mode)
                        or opened.st_dev != info.st_dev
                        or opened.st_ino != info.st_ino
                        or opened.st_size > 64 * 1024
                    ):
                        raise ConfigurationError(
                            "demo ownership marker changed while opened"
                        )
                    raw = os.read(descriptor, 64 * 1024 + 1)
                finally:
                    os.close(descriptor)
                if len(raw) > 64 * 1024:
                    raise ConfigurationError(
                        "demo ownership marker is too large"
                    )
                value = strict_json_loads(raw.decode("utf-8"))
                if (
                    isinstance(value, dict)
                    and value.get("schema_version") == 1
                    and value.get("kind") in _DEMO_SESSION_KINDS
                    and value.get("uid") == os.getuid()
                    and value.get("resolved_target")
                    == str(current.resolve())
                ):
                    return current
        except (OSError, UnicodeDecodeError, ConfigurationError):
            pass
        if current == RUNS_ROOT:
            return None
        current = current.parent


def _preflight(
    config: ResolvedConfig,
    *,
    source_size: int,
    existing_retained_bytes: int = 0,
    estimated_boundaries: int | None = None,
) -> dict[str, Any]:
    try:
        demo_scope = _demo_session_scope(config)
        ownership_scope = (
            demo_scope if demo_scope is not None else config.run_dir
        )
        session_retained_bytes = (
            owned_tree_size(ownership_scope)
            if ownership_scope.exists()
            else 0
        )
        supplied_source_path = getattr(config, "source_path", None)
        source_is_in_session_tree = supplied_source_path is None
        if supplied_source_path is not None:
            source_path = Path(supplied_source_path)
            try:
                source_is_in_session_tree = (
                    Path(
                        os.path.commonpath(
                            (source_path, ownership_scope)
                        )
                    )
                    == ownership_scope
                )
            except ValueError:
                source_is_in_session_tree = False
        if not source_is_in_session_tree:
            session_retained_bytes += source_size
        return disk_preflight(
            config,
            target_parent=config.run_dir.parent,
            source_bytes=source_size,
            existing_retained_bytes=max(
                existing_retained_bytes,
                session_retained_bytes,
            ),
            estimated_boundaries=estimated_boundaries,
            demo_session=demo_scope is not None,
        )
    except ResourceRefusal as exc:
        raise ResourcePreflightError(str(exc)) from exc


def _checkpoint_preflight(
    config: ResolvedConfig,
    *,
    staged_checkpoint_bytes: int,
) -> dict[str, Any]:
    try:
        demo_scope = _demo_session_scope(config)
        ownership_scope = (
            demo_scope if demo_scope is not None else config.run_dir
        )
        return checkpoint_disk_preflight(
            config,
            target_parent=config.run_dir.parent,
            ownership_scope=ownership_scope,
            staged_checkpoint_bytes=staged_checkpoint_bytes,
            demo_session=demo_scope is not None,
        )
    except ResourceRefusal as exc:
        raise ResourcePreflightError(str(exc)) from exc


def _scan_source_for_preflight(
    config: ResolvedConfig,
    *,
    scratch_dir: Path,
    expected_identity: Any | None = None,
) -> tuple[Any, int]:
    source = config["source"]
    resources = config["resources"]
    if source["kind"] == "encoded_tsv":
        return scan_encoded_source_for_preflight(
            config.source_path,
            label_scale=int(source["label_scale"]),
            feature_contract=str(source["feature_contract"]),
            max_record_bytes=int(
                config["preparation"]["max_record_bytes"]
            ),
            expected_identity=expected_identity,
        )
    return scan_source_for_preflight(
        config.source_path,
        reject_tabs=True,
        expected_identity=expected_identity,
        raw_chunk_bytes=min(
            int(resources["active_data_buffer_bytes"]),
            64 * 1024,
        ),
        pending_memory_bytes=min(
            int(resources["active_data_buffer_bytes"]),
            64 * 1024,
        ),
        scratch_dir=scratch_dir,
    )


def _prepare(
    config: ResolvedConfig,
    run_dir: Path,
    *,
    source_identity: Any,
    fingerprint: dict[str, Any],
    implementation_digest: str,
    resume: bool,
    contract_run_dir: Path | None = None,
) -> dict[str, Any]:
    try:
        return prepare_run(
            config,
            run_dir,
            source_identity,
            fingerprint,
            implementation_digest,
            contract_run_dir=contract_run_dir,
        )
    except (SourceValidationError, RecordError) as exc:
        if resume:
            raise ArtifactIntegrityError(
                "source or preparation input changed", detail=str(exc)
            ) from exc
        raise ConfigurationError("source preparation was rejected", detail=str(exc)) from exc
    except PreparationError as exc:
        text = str(exc)
        input_failure = any(
            marker in text
            for marker in (
                "zero encoded rows",
                "retained zero rows",
                "feature catalogue",
                "source",
            )
        )
        if not resume and input_failure:
            raise ConfigurationError("source preparation was rejected", detail=text) from exc
        raise ArtifactIntegrityError("preparation stage verification failed", detail=text) from exc
    except WidthOverflowError as exc:
        raise PipelineRuntimeError("preparation integer width overflow", detail=str(exc)) from exc
    except ExternalPreparationError as exc:
        text = str(exc)
        if not resume and any(
            marker in text
            for marker in (
                "retained feature catalogue is empty",
                "zero total initial mass",
                "zero rows",
            )
        ):
            raise ConfigurationError(
                "source preparation was rejected",
                detail=text,
            ) from exc
        if resume:
            raise ArtifactIntegrityError(
                "prepared artifact is corrupt",
                detail=text,
            ) from exc
        raise PipelineRuntimeError("preparation failed", detail=text) from exc
    except StorageError as exc:
        if resume:
            raise ArtifactIntegrityError("prepared artifact is corrupt", detail=str(exc)) from exc
        raise PipelineRuntimeError("preparation failed", detail=str(exc)) from exc


def _train_new(
    config: ResolvedConfig,
    run_dir: Path,
    bootstrap: BootstrapContext,
) -> None:
    fingerprint, package_hash = _baseline(bootstrap)
    try:
        source, boundary_count = _scan_source_for_preflight(
            config,
            scratch_dir=bootstrap.scratch_dir,
        )
    except SourceValidationError as exc:
        raise ConfigurationError("source validation failed", detail=str(exc)) from exc
    implementation = implementation_inventory(PROJECT_ROOT)
    preflight = _preflight(
        config,
        source_size=source.size,
        estimated_boundaries=boundary_count,
    )
    _, prepared = publish_training_run(
        config,
        source_identity=source.to_dict(),
        implementation_inventory=implementation,
        runtime_fingerprint=fingerprint,
        package_inventory_before_hash=package_hash,
        resource_preflight=preflight,
        prepare_stage=lambda stage, target: _prepare(
            config,
            stage,
            source_identity=source,
            fingerprint=fingerprint,
            implementation_digest=implementation[
                "source_tree_digest"
            ],
            resume=False,
            contract_run_dir=target,
        ),
    )
    try:
        run_training(
            config,
            run_dir,
            prepared,
            fingerprint,
            implementation["source_tree_digest"],
            resume=False,
            checkpoint_preflight=lambda staged_bytes: _checkpoint_preflight(
                config,
                staged_checkpoint_bytes=staged_bytes,
            ),
        )
    except TrainingError as exc:
        raise PipelineRuntimeError("training failed", detail=str(exc)) from exc


def _resume(
    config: ResolvedConfig,
    run_dir: Path,
    bootstrap: BootstrapContext,
) -> None:
    fingerprint, package_hash = _baseline(bootstrap)
    manifest = load_run_manifest(run_dir)
    verify_package_inventory_continuity(manifest, package_hash)
    implementation = implementation_inventory(PROJECT_ROOT)
    if manifest.get("implementation_inventory") != implementation:
        raise ArtifactIntegrityError("production implementation changed since train")
    if manifest.get("runtime_fingerprint") != fingerprint:
        raise ArtifactIntegrityError("runtime fingerprint changed since train")
    try:
        recover_registered_workers(
            run_dir / "scratch" / "worker-registry.json",
            expected_scratch_identity=run_scratch_identity(manifest),
        )
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        raise PipelineRuntimeError(
            "authenticated worker recovery was refused",
            detail=str(exc),
        ) from exc
    try:
        source, boundary_count = _scan_source_for_preflight(
            config,
            scratch_dir=bootstrap.scratch_dir,
            expected_identity=manifest["source_identity"],
        )
    except (KeyError, SourceValidationError) as exc:
        raise ArtifactIntegrityError("source identity changed since train", detail=str(exc)) from exc
    retained = owned_tree_size(run_dir)
    _preflight(
        config,
        source_size=source.size,
        existing_retained_bytes=retained,
        estimated_boundaries=boundary_count,
    )
    prepared = _prepare(
        config,
        run_dir,
        source_identity=source,
        fingerprint=fingerprint,
        implementation_digest=implementation["source_tree_digest"],
        resume=True,
    )
    try:
        run_training(
            config,
            run_dir,
            prepared,
            fingerprint,
            implementation["source_tree_digest"],
            resume=True,
            checkpoint_preflight=lambda staged_bytes: _checkpoint_preflight(
                config,
                staged_checkpoint_bytes=staged_bytes,
            ),
        )
    except TrainingIntegrityError as exc:
        raise ArtifactIntegrityError(
            "resume checkpoint recovery failed",
            detail=str(exc),
        ) from exc
    except TrainingError as exc:
        raise PipelineRuntimeError("resume failed", detail=str(exc)) from exc


def _verify(
    config: ResolvedConfig,
    run_dir: Path,
    bootstrap: BootstrapContext,
) -> None:
    fingerprint, package_hash = _baseline(bootstrap)
    try:
        report = verify_run(
            config,
            run_dir,
            scratch_dir=bootstrap.scratch_dir,
            observed_runtime_fingerprint=fingerprint,
            observed_package_inventory_hash=package_hash,
            project_root=PROJECT_ROOT,
        )
    except (
        VerificationError,
        CheckpointIntegrityError,
        OSError,
        ValueError,
        KeyError,
    ) as exc:
        raise ArtifactIntegrityError("run verification failed", detail=str(exc)) from exc
    print(
        "verified run "
        f"{run_dir} at round {report['checkpoint']['round']} "
        f"(model {report['model']['model_sha256']})"
    )


def _benchmark(
    config: ResolvedConfig,
    run_dir: Path,
    bootstrap: BootstrapContext,
) -> None:
    fingerprint, package_hash = _baseline(bootstrap)
    try:
        source, boundary_count = _scan_source_for_preflight(
            config,
            scratch_dir=bootstrap.scratch_dir,
        )
    except SourceValidationError as exc:
        raise ConfigurationError("benchmark source validation failed", detail=str(exc)) from exc
    implementation = implementation_inventory(PROJECT_ROOT)
    preflight = _preflight(
        config,
        source_size=source.size,
        estimated_boundaries=boundary_count,
    )
    publish_benchmark_root(
        config,
        source_identity=source.to_dict(),
        implementation_inventory=implementation,
        runtime_fingerprint=fingerprint,
        package_inventory_before_hash=package_hash,
        resource_preflight=preflight,
    )
    report = run_benchmark(
        config,
        project_root=PROJECT_ROOT,
        benchmark_root=run_dir,
        rss_tracker=(
            bootstrap.rss_tracker
            if bootstrap.rss_tracker is not None
            else _missing_rss_tracker()
        ),
    )
    print(
        "benchmark complete; fastest safe topology: "
        f"{report['comparison']['fastest_safe_topology']}"
    )


def _missing_rss_tracker() -> Any:
    raise PipelineRuntimeError("launcher RSS tracker is unavailable")


def run(
    *,
    command: str,
    config: ResolvedConfig,
    run_dir: Path,
    bootstrap: BootstrapContext,
) -> int:
    if command == "train":
        _train_new(config, run_dir, bootstrap)
    elif command == "resume":
        _resume(config, run_dir, bootstrap)
    elif command == "verify":
        _verify(config, run_dir, bootstrap)
    elif command == "benchmark":
        _benchmark(config, run_dir, bootstrap)
    else:  # unreachable through the public parser
        raise PipelineRuntimeError(f"unsupported internal command: {command}")
    return 0
