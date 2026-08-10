"""Initial staged publication and immutable top-level run identities."""

from __future__ import annotations

import contextlib
import json
import os
import stat
import threading
from pathlib import Path
from typing import Any, Callable, Mapping

from .config import ResolvedConfig
from .errors import ArtifactIntegrityError, ConfigurationError
from .fsutil import (
    atomic_publish_directory,
    atomic_write_json_at,
    canonical_json_bytes,
    create_directory_at,
    create_owned_directory,
    open_anchored_directory,
    open_regular_file,
    open_validated_owned_directory,
    remove_owned_directory,
    require_target_state,
    verify_anchored_directory,
    verify_named_object,
)


RUN_SCHEMA = 1
BENCHMARK_SCHEMA = 1
RUN_DIRECTORIES = (
    "manifests",
    "prepared",
    "events",
    "checkpoints",
    "reports",
    "scratch",
)
RUN_LAYOUT_IDENTITY_SCHEMA = 1
WORKING_REGISTRY_NAME = "working-registry.json"
WORKING_TRANSACTION_NAME = "working-transaction.json"
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_CWD_LOCK = threading.RLock()


@contextlib.contextmanager
def _pinned_working_directory(directory_fd: int):
    """Temporarily make relative builder paths resolve from a pinned inode."""

    with _CWD_LOCK:
        previous_fd = os.open(
            ".",
            os.O_RDONLY | _O_DIRECTORY | _O_CLOEXEC,
        )
        try:
            os.fchdir(directory_fd)
            yield
        finally:
            os.fchdir(previous_fd)
            os.close(previous_fd)


def _move_publication_marker(target_fd: int, reports_fd: int) -> None:
    """Move the stage marker entirely through descriptors of the published inode."""

    try:
        marker_stat = os.stat(
            "OWNERSHIP.json",
            dir_fd=target_fd,
            follow_symlinks=False,
        )
    except OSError as exc:
        raise ArtifactIntegrityError(
            "published stage ownership marker is missing",
            detail=str(exc),
        ) from exc
    if stat.S_ISLNK(marker_stat.st_mode) or not stat.S_ISREG(marker_stat.st_mode):
        raise ArtifactIntegrityError(
            "published stage ownership marker is unsafe"
        )
    marker_fd = os.open(
        "OWNERSHIP.json",
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | _O_CLOEXEC,
        dir_fd=target_fd,
    )
    try:
        verify_named_object(
            target_fd,
            "OWNERSHIP.json",
            marker_fd,
            description="publication ownership marker",
        )
        if not stat.S_ISDIR(os.fstat(reports_fd).st_mode):
            raise ArtifactIntegrityError(
                "published stage marker topology is unsafe"
            )
        verify_named_object(
            target_fd,
            "reports",
            reports_fd,
            description="publication reports directory",
        )
        os.replace(
            "OWNERSHIP.json",
            "publication-ownership.json",
            src_dir_fd=target_fd,
            dst_dir_fd=reports_fd,
        )
        verify_named_object(
            reports_fd,
            "publication-ownership.json",
            marker_fd,
            description="published ownership marker",
        )
        os.fsync(marker_fd)
        os.fsync(reports_fd)
        os.fsync(target_fd)
    finally:
        os.close(marker_fd)


def _create_stage_layout(
    stage_fd: int,
    names: tuple[str, ...],
) -> dict[str, int]:
    opened: dict[str, int] = {}
    try:
        for name in names:
            opened[name] = create_directory_at(
                stage_fd,
                name,
                mode=0o700,
            )
        return opened
    except BaseException:
        for descriptor in opened.values():
            os.close(descriptor)
        raise


def _verify_stage_layout(
    stage_fd: int,
    layout_fds: Mapping[str, int],
) -> None:
    for name, descriptor in layout_fds.items():
        verify_named_object(
            stage_fd,
            name,
            descriptor,
            description=f"publication {name} directory",
        )


def publish_training_run(
    config: ResolvedConfig,
    *,
    source_identity: Mapping[str, Any],
    implementation_inventory: Mapping[str, Any],
    runtime_fingerprint: Mapping[str, Any],
    package_inventory_before_hash: str,
    resource_preflight: Mapping[str, Any],
    prepare_stage: Callable[[Path, Path], Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Prepare and publish a new run through one same-parent stage.

    ``prepare_stage`` receives the unpublished stage path and the final target
    path.  It must complete all input-dependent preparation validation before
    returning.  This keeps configuration/input failures from ever creating
    the requested run directory, while training failures after publication
    retain the complete restartable preparation.
    """

    target = config.run_dir
    require_target_state(target, exists=False)
    stage, ownership = create_owned_directory(
        target,
        purpose="stage",
        command="train",
    )
    stage_fd = open_validated_owned_directory(
        stage,
        purpose="stage",
        command="train",
        target=target,
        nonce=ownership.nonce,
    )
    published = False
    prepared: dict[str, Any] | None = None
    layout_fds: dict[str, int] = {}
    try:
        layout_fds = _create_stage_layout(stage_fd, RUN_DIRECTORIES)
        scratch_info = os.fstat(layout_fds["scratch"])
        run_manifest = {
            "schema_version": RUN_SCHEMA,
            "kind": "training_run",
            "canonical_configuration_hash": config.config_hash,
            "resolved_effective_config": config.as_dict(),
            "source_identity": dict(source_identity),
            "implementation_inventory": dict(implementation_inventory),
            "runtime_fingerprint": dict(runtime_fingerprint),
            "package_inventory_before_hash": package_inventory_before_hash,
            "resource_preflight": dict(resource_preflight),
            "artifact_schemas": {
                "preparation": 1,
                "shards": 1,
                "events": 1,
                "checkpoints": 1,
                "reports": 1,
            },
            "run_layout_identities": {
                "schema_version": RUN_LAYOUT_IDENTITY_SCHEMA,
                "scratch": {
                    "device": int(scratch_info.st_dev),
                    "inode": int(scratch_info.st_ino),
                },
            },
        }
        atomic_write_json_at(stage_fd, "RUN.json", run_manifest)
        with _pinned_working_directory(stage_fd):
            prepared = dict(prepare_stage(Path("."), target))
        _verify_stage_layout(stage_fd, layout_fds)
        atomic_publish_directory(
            stage,
            target,
            expected_stage_fd=stage_fd,
        )
        published = True
        _move_publication_marker(stage_fd, layout_fds["reports"])
        verify_anchored_directory(
            target,
            stage_fd,
            description="published training run",
        )
        return run_manifest, prepared
    except BaseException:
        if not published:
            try:
                remove_owned_directory(
                    stage,
                    purpose="stage",
                    command="train",
                    target=target,
                    nonce=ownership.nonce,
                )
            except BaseException:
                pass
        raise
    finally:
        for descriptor in layout_fds.values():
            os.close(descriptor)
        os.close(stage_fd)


def publish_benchmark_root(
    config: ResolvedConfig,
    *,
    source_identity: Mapping[str, Any],
    implementation_inventory: Mapping[str, Any],
    runtime_fingerprint: Mapping[str, Any],
    package_inventory_before_hash: str,
    resource_preflight: Mapping[str, Any],
) -> dict[str, Any]:
    """Publish the benchmark report container before either child starts."""

    target = config.run_dir
    require_target_state(target, exists=False)
    stage, ownership = create_owned_directory(
        target,
        purpose="stage",
        command="benchmark",
    )
    stage_fd = open_validated_owned_directory(
        stage,
        purpose="stage",
        command="benchmark",
        target=target,
        nonce=ownership.nonce,
    )
    published = False
    layout_fds: dict[str, int] = {}
    try:
        layout_fds = _create_stage_layout(
            stage_fd,
            ("reports", "scratch"),
        )
        manifest = {
            "schema_version": BENCHMARK_SCHEMA,
            "kind": "benchmark_root",
            "canonical_parent_configuration_hash": config.config_hash,
            "resolved_effective_parent_configuration": config.as_dict(),
            "source_identity": dict(source_identity),
            "implementation_inventory": dict(implementation_inventory),
            "runtime_fingerprint": dict(runtime_fingerprint),
            "package_inventory_before_hash": package_inventory_before_hash,
            "resource_preflight": dict(resource_preflight),
        }
        atomic_write_json_at(stage_fd, "BENCHMARK.json", manifest)
        _verify_stage_layout(stage_fd, layout_fds)
        atomic_publish_directory(
            stage,
            target,
            expected_stage_fd=stage_fd,
        )
        published = True
        _move_publication_marker(stage_fd, layout_fds["reports"])
        verify_anchored_directory(
            target,
            stage_fd,
            description="published benchmark root",
        )
        return manifest
    except BaseException:
        if not published:
            try:
                remove_owned_directory(
                    stage,
                    purpose="stage",
                    command="benchmark",
                    target=target,
                    nonce=ownership.nonce,
                )
            except BaseException:
                pass
        raise
    finally:
        for descriptor in layout_fds.values():
            os.close(descriptor)
        os.close(stage_fd)


def load_canonical_manifest(path: Path) -> dict[str, Any]:
    try:
        fd = open_regular_file(path)
        try:
            before = os.fstat(fd)
            pieces: list[bytes] = []
            while True:
                block = os.read(fd, 1024 * 1024)
                if not block:
                    break
                pieces.append(block)
            raw = b"".join(pieces)
            after = os.fstat(fd)
        finally:
            os.close(fd)
    except (OSError, ArtifactIntegrityError, ConfigurationError) as exc:
        raise ArtifactIntegrityError(
            "cannot safely read manifest",
            detail=f"{path}: {exc}",
        ) from exc
    if (
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
        != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
        or len(raw) != before.st_size
    ):
        raise ArtifactIntegrityError(
            "manifest changed while it was read",
            detail=str(path),
        )
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError(f"invalid manifest JSON: {path.name}") from exc
    if not isinstance(value, dict) or canonical_json_bytes(value) != raw:
        raise ArtifactIntegrityError(f"manifest is not canonical JSON: {path.name}")
    return value


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    manifest = load_canonical_manifest(Path(run_dir) / "RUN.json")
    if manifest.get("schema_version") != RUN_SCHEMA or manifest.get("kind") != "training_run":
        raise ArtifactIntegrityError("unsupported RUN.json schema or kind")
    run_scratch_identity(manifest)
    return manifest


def verify_package_inventory_continuity(
    manifest: Mapping[str, Any],
    observed_hash: str,
) -> None:
    """Require the current package-owned file inventory to match the run origin."""

    expected_hash = manifest.get("package_inventory_before_hash")
    if (
        not isinstance(expected_hash, str)
        or len(expected_hash) != 64
        or any(character not in "0123456789abcdef" for character in expected_hash)
    ):
        raise ArtifactIntegrityError(
            "RUN.json has an invalid train-time package inventory hash"
        )
    if observed_hash != expected_hash:
        raise ArtifactIntegrityError(
            "environment package inventory changed since train",
            detail=f"train={expected_hash} current={observed_hash}",
        )


def run_scratch_identity(manifest: Mapping[str, Any]) -> tuple[int, int]:
    """Return the immutable scratch-directory identity recorded before publish."""

    try:
        layout = manifest["run_layout_identities"]
        scratch = layout["scratch"]
    except (KeyError, TypeError) as exc:
        raise ArtifactIntegrityError(
            "RUN.json lacks its durable scratch identity"
        ) from exc
    if (
        not isinstance(layout, Mapping)
        or set(layout) != {"schema_version", "scratch"}
        or layout.get("schema_version") != RUN_LAYOUT_IDENTITY_SCHEMA
        or not isinstance(scratch, Mapping)
        or set(scratch) != {"device", "inode"}
        or type(scratch.get("device")) is not int
        or scratch["device"] < 0
        or type(scratch.get("inode")) is not int
        or scratch["inode"] <= 0
    ):
        raise ArtifactIntegrityError(
            "RUN.json has an invalid durable scratch identity"
        )
    return int(scratch["device"]), int(scratch["inode"])


def verify_run_scratch_binding(
    run_dir: Path,
    manifest: Mapping[str, Any],
    scratch_fd: int,
) -> None:
    """Require one open scratch descriptor to remain the RUN-bound directory."""

    scratch_path = Path(run_dir) / "scratch"
    expected_identity = run_scratch_identity(manifest)
    try:
        info = os.fstat(scratch_fd)
    except OSError as exc:
        raise ArtifactIntegrityError(
            "cannot inspect the RUN-bound scratch directory",
            detail=str(exc),
        ) from exc
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ArtifactIntegrityError(
            "RUN-bound scratch directory has unsafe identity or permissions"
        )
    if (int(info.st_dev), int(info.st_ino)) != expected_identity:
        raise ArtifactIntegrityError(
            "run scratch does not match its durable RUN.json identity"
        )
    verify_anchored_directory(
        scratch_path,
        scratch_fd,
        description="RUN-bound scratch directory",
    )


def open_run_scratch(
    run_dir: Path,
    manifest: Mapping[str, Any],
) -> int:
    """Open and validate the immutable scratch identity recorded by RUN.json."""

    scratch_path = Path(run_dir) / "scratch"
    try:
        scratch_fd = open_anchored_directory(scratch_path)
    except (ConfigurationError, OSError) as exc:
        raise ArtifactIntegrityError(
            "cannot safely open the RUN-bound scratch directory",
            detail=f"{scratch_path}: {exc}",
        ) from exc
    try:
        verify_run_scratch_binding(run_dir, manifest, scratch_fd)
        result = scratch_fd
        scratch_fd = -1
        return result
    finally:
        if scratch_fd >= 0:
            os.close(scratch_fd)
