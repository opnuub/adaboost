"""Opt-in, test-only feasibility harness for generated demo profiles.

The public product has no corpus-profile command.  This module owns generation,
public command invocation, compact evidence retention, and exact cleanup for the
manual pytest tier.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from budoux_pipeline.fsutil import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_json_at,
    canonical_json_bytes,
    open_anchored_directory,
    verify_anchored_directory,
    verify_named_object,
)
from budoux_pipeline.integrity import implementation_inventory
from budoux_pipeline.metrics import (
    compare_alternating_checkpoint_overhead,
    unmeasured_checkpoint_overhead_report,
)
from budoux_pipeline.resources import (
    DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES,
    DEMO_MINIMUM_FREE_BYTES,
    DEMO_SESSION_CAP_BYTES,
    ResourceRefusal,
    disk_preflight,
    owned_tree_size,
)
from generator import (
    GENERATOR_SOURCE_SHA256,
    GeneratorConfig,
    generate_source,
    scale_configs,
    sharded_demo_candidates,
)
from owned_cleanup import (
    OwnedIdentity,
    capture_identity_at,
    logical_tree_size_fd,
    open_relative_directory,
    quarantine_remove_at,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = PROJECT_ROOT / "runs"
PIPELINE = PROJECT_ROOT / "pipeline.py"
SOURCE_BYTES_PER_BOUNDARY_UPPER_BOUND = 8
SHARDED_DEMO_ROUNDS = 100
SHARDED_DEMO_CHECKPOINT_SPACING = 10
SCALE_ROUNDS = 8
SCALE_CHECKPOINT_SPACING = 4
COMMAND_TIMEOUT_SECONDS = 6 * 60 * 60
TERMINATION_POLL_SECONDS = 0.25
TERMINATION_GRACE_SECONDS = 60
THREAD_ENVIRONMENT = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "TF_NUM_INTEROP_THREADS",
    "TF_NUM_INTRAOP_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
DEMONSTRATED_SAFE_CONFIGURED_WORKERS = 2
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_SESSION_MARKER_MAX_BYTES = 64 * 1024
_RETAINED_MODEL_MAX_BYTES = 16 * 1024 * 1024
_COMPACT_REPORT_MAX_BYTES = 16 * 1024 * 1024
_TEST_CONTROL_ENVIRONMENT = "BUDOUX_TEST_CONTROL_DIR"
_TEST_CONTROL_PREFIX = ".test-control-"


class FeasibilityBlocked(RuntimeError):
    """A hard demo gate refused every permitted profile size."""


def configured_worker_selection(
    logical_cpus: int,
) -> tuple[int, dict[str, Any]]:
    """Select the two-worker candidate this session must demonstrate safe."""

    if logical_cpus < DEMONSTRATED_SAFE_CONFIGURED_WORKERS:
        raise FeasibilityBlocked(
            "worker-topology comparison requires at least two logical CPUs"
        )
    workers = DEMONSTRATED_SAFE_CONFIGURED_WORKERS
    return workers, {
        "schema_version": 1,
        "selection_rule": (
            "canonical_two_worker_candidate_requiring_current_session_evidence"
        ),
        "selected_workers": workers,
        "available_logical_cpus": logical_cpus,
        "evidence": {
            "candidate_workers": workers,
            "canonical_two_worker_acceptance_pending": True,
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _tail(path: Path, limit: int = 64 * 1024) -> str:
    with path.open("rb", buffering=0) as stream:
        size = os.fstat(stream.fileno()).st_size
        stream.seek(max(0, size - limit))
        return stream.read(limit).decode("utf-8", errors="replace")


def _compact_generation(report: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "configuration": report["configuration"],
        "configuration_hash": report["configuration_hash"],
        "generated_boundaries": report["generated_boundaries"],
        "size_bytes": report["size_bytes"],
        "sha256": report["sha256"],
    }


def _checkpoint_generation(name: str) -> int | None:
    prefix = "checkpoint-"
    suffix = name.removeprefix(prefix)
    if (
        not name.startswith(prefix)
        or len(suffix) != 20
        or not suffix.isascii()
        or not suffix.isdigit()
    ):
        return None
    return int(suffix)


@dataclass(frozen=True, slots=True)
class CanonicalRunSnapshot:
    logical_frames: bytes
    checkpoint_name: str
    checkpoint_generation: int
    checkpoint_manifest_sha256: str
    checkpoint_last_completed_round: int
    weight_sha256: tuple[str, ...]
    model_json: bytes

    def compact(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "logical_frames": {
                "size_bytes": len(self.logical_frames),
                "sha256": hashlib.sha256(
                    self.logical_frames
                ).hexdigest(),
            },
            "final_checkpoint": {
                "name": self.checkpoint_name,
                "generation": self.checkpoint_generation,
                "manifest_sha256": self.checkpoint_manifest_sha256,
                "last_completed_round": (
                    self.checkpoint_last_completed_round
                ),
                "weight_sha256": list(self.weight_sha256),
            },
            "model_json": {
                "size_bytes": len(self.model_json),
                "sha256": hashlib.sha256(
                    self.model_json
                ).hexdigest(),
            },
        }


def capture_canonical_run_snapshot(
    run_dir: Path,
) -> CanonicalRunSnapshot:
    """Capture the three canonical identities compared after public resume."""

    run = Path(run_dir)
    current_raw = (run / "checkpoints" / "CURRENT").read_bytes()
    try:
        current = current_raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise AssertionError("checkpoint CURRENT is not ASCII") from exc
    if not current.endswith("\n") or current.count("\n") != 1:
        raise AssertionError("checkpoint CURRENT framing is invalid")
    checkpoint_name = current[:-1]
    generation = _checkpoint_generation(checkpoint_name)
    if generation is None:
        raise AssertionError("checkpoint CURRENT name is invalid")
    manifest_path = (
        run
        / "checkpoints"
        / checkpoint_name
        / "MANIFEST.json"
    )
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    shards = manifest.get("weight_shards")
    if not isinstance(shards, list) or not shards:
        raise AssertionError("final checkpoint has no weight shards")
    weight_hashes: list[str] = []
    for index, shard in enumerate(shards):
        if not isinstance(shard, dict):
            raise AssertionError("checkpoint weight descriptor is invalid")
        digest = shard.get("sha256")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise AssertionError(
                f"checkpoint weight SHA is invalid at index {index}"
            )
        weight_hashes.append(digest)
    last_completed_round = manifest.get("last_completed_round")
    if (
        isinstance(last_completed_round, bool)
        or not isinstance(last_completed_round, int)
        or last_completed_round < 0
    ):
        raise AssertionError(
            "checkpoint completed-round value is invalid"
        )
    return CanonicalRunSnapshot(
        logical_frames=(
            run / "events" / "logical.frames"
        ).read_bytes(),
        checkpoint_name=checkpoint_name,
        checkpoint_generation=generation,
        checkpoint_manifest_sha256=hashlib.sha256(
            manifest_raw
        ).hexdigest(),
        checkpoint_last_completed_round=last_completed_round,
        weight_sha256=tuple(weight_hashes),
        model_json=(run / "model.json").read_bytes(),
    )


def canonical_resume_evidence(
    *,
    baseline: CanonicalRunSnapshot,
    resumed: CanonicalRunSnapshot,
    termination: Mapping[str, Any],
    resume_command: Mapping[str, Any],
    verify_command: Mapping[str, Any],
    workers: int,
    rounds: int,
    checkpoint_spacing: int,
) -> dict[str, Any]:
    """Require byte-identical canonical outputs after a real interruption."""

    if rounds <= 0 or checkpoint_spacing <= 0:
        raise AssertionError("canonical resume workload is invalid")
    expected_final_generation = math.ceil(
        rounds / checkpoint_spacing
    )
    requested_generation = termination.get(
        "checkpoint_generation_at_termination_request"
    )
    durable_generation = termination.get(
        "durable_checkpoint_generation_after_termination"
    )
    termination_returncode = termination.get("returncode")
    terminated_mid_run = (
        type(requested_generation) is int
        and 0 < requested_generation < expected_final_generation
        and type(durable_generation) is int
        and 0 < durable_generation < expected_final_generation
        and durable_generation >= requested_generation
        and type(termination_returncode) is int
        and termination_returncode != 0
        and termination.get("termination_requested") is True
        and termination.get("public_subcommand") == "train"
        and termination.get(
            "expected_final_checkpoint_generation"
        )
        == expected_final_generation
    )
    equality = {
        "logical_frames_bytes_equal": (
            resumed.logical_frames == baseline.logical_frames
        ),
        "final_checkpoint_weight_sha256_equal": (
            resumed.weight_sha256 == baseline.weight_sha256
        ),
        "model_json_bytes_equal": (
            resumed.model_json == baseline.model_json
        ),
    }
    accepted = (
        workers == DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        and terminated_mid_run
        and type(resume_command.get("returncode")) is int
        and resume_command.get("returncode") == 0
        and resume_command.get("public_subcommand") == "resume"
        and type(verify_command.get("returncode")) is int
        and verify_command.get("returncode") == 0
        and verify_command.get("public_subcommand") == "verify"
        and all(equality.values())
        and bool(baseline.weight_sha256)
        and baseline.checkpoint_last_completed_round == rounds
        and resumed.checkpoint_last_completed_round == rounds
        and baseline.checkpoint_generation == expected_final_generation
        and resumed.checkpoint_generation == expected_final_generation
    )
    result = {
        "schema_version": 1,
        "profile": "selected-sharded-demo",
        "workers": workers,
        "rounds": rounds,
        "checkpoint_spacing": checkpoint_spacing,
        "expected_final_checkpoint_generation": (
            expected_final_generation
        ),
        "baseline_source": (
            "sharded-demo benchmark configured-workers child"
        ),
        "termination": dict(termination),
        "resume_public_command": dict(resume_command),
        "verify_public_command": dict(verify_command),
        "baseline": baseline.compact(),
        "resumed": resumed.compact(),
        "equality": equality,
        "terminated_mid_run": terminated_mid_run,
        "accepted": accepted,
    }
    if not accepted:
        raise AssertionError(
            "interrupted/resumed canonical artifacts did not match baseline"
        )
    return result


def checkpoint_overhead_from_actual_runs(
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Return a measured result only for four or more verified public runs."""

    if len(runs) < 4 or len(runs) % 2:
        report = unmeasured_checkpoint_overhead_report()
        report["reason"] = (
            f"only {len(runs)} completed alternating public training runs "
            "were available; at least four are required"
        )
        report["completed_actual_run_count"] = len(runs)
        return report
    for run in runs:
        if (
            run.get("actual_public_training_run") is not True
            or run.get("verification_exit_code") != 0
        ):
            report = unmeasured_checkpoint_overhead_report()
            report["reason"] = (
                "at least one supplied observation was not a verified actual "
                "public training run"
            )
            report["completed_actual_run_count"] = len(runs)
            return report
    return compare_alternating_checkpoint_overhead(runs)


def _retained_model_descriptors(
    report: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Collect every compact model identity retained by a completed report."""

    try:
        descriptors: list[Mapping[str, Any]] = list(
            report["sharded_demo"]["benchmark"][
                "retained_models"
            ].values()
        )
        for profile in report["scale"]["profiles"]:
            descriptors.extend(
                profile["benchmark"]["retained_models"].values()
            )
        descriptors.extend(report["checkpoint_overhead"]["retained_models"])
    except (AttributeError, KeyError, TypeError) as exc:
        raise AssertionError(
            "completed report lacks retained model descriptors"
        ) from exc
    if not all(isinstance(item, Mapping) for item in descriptors):
        raise AssertionError("retained model descriptor is not a mapping")
    return descriptors


def _validate_retained_model_identity(
    descriptor: Mapping[str, Any],
    *,
    expected_path: str,
    description: str,
) -> None:
    digest = descriptor.get("sha256")
    size = descriptor.get("size_bytes")
    if (
        descriptor.get("relative_path") != expected_path
        or type(size) is not int
        or not 0 < size <= _RETAINED_MODEL_MAX_BYTES
        or not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise AssertionError(f"{description} retained model identity is invalid")


class ManualFeasibilitySession:
    """One marker-owned manual session with an exact cleanup inventory."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        root_info = os.lstat(self.root)
        if (
            not stat.S_ISDIR(root_info.st_mode)
            or stat.S_ISLNK(root_info.st_mode)
            or root_info.st_uid != os.getuid()
        ):
            raise AssertionError("manual session root has unsafe metadata")
        self._root_identity = OwnedIdentity.from_stat(root_info)
        self.inventory_path = self.root / "OWNED-PATHS.json"
        self.report_path = self.root / "reports" / "feasibility-report.json"
        self._entries: dict[str, dict[str, Any]] = {}
        self._identities: dict[str, OwnedIdentity] = {}
        self.implementation_inventory = implementation_inventory(PROJECT_ROOT)
        raw_test_control = os.environ.get(_TEST_CONTROL_ENVIRONMENT)
        if not raw_test_control:
            raise AssertionError(
                "manual feasibility requires the owned pytest test-control root"
            )
        self.test_control_root = Path(os.path.abspath(raw_test_control))
        test_control_info = os.lstat(self.test_control_root)
        if (
            self.test_control_root.parent != RUNS_ROOT
            or not self.test_control_root.name.startswith(
                _TEST_CONTROL_PREFIX
            )
            or stat.S_ISLNK(test_control_info.st_mode)
            or not stat.S_ISDIR(test_control_info.st_mode)
            or test_control_info.st_uid != os.getuid()
            or stat.S_IMODE(test_control_info.st_mode) != 0o700
        ):
            raise AssertionError("pytest test-control root has unsafe metadata")
        self._test_control_identity = OwnedIdentity.from_stat(
            test_control_info
        )
        self.gates: list[dict[str, Any]] = []
        self.command_index = 0

    @classmethod
    def create(cls) -> "ManualFeasibilitySession":
        nonce = secrets.token_hex(12)
        root = RUNS_ROOT / f".manual-feasibility-session-{nonce}"
        root.mkdir(mode=0o700, parents=False, exist_ok=False)
        session = cls(root)
        marker = {
            "schema_version": 1,
            "kind": "manual_feasibility_session",
            "nonce": nonce,
            "uid": os.getuid(),
            "resolved_target": str(root.resolve()),
        }
        atomic_write_json(root / "OWNERSHIP.json", marker)
        os.chmod(root / "OWNERSHIP.json", 0o600)
        for relative in ("reports", "reports/models", "scratch"):
            path = root / relative
            path.mkdir(mode=0o700)
        session.register(root / "OWNERSHIP.json", "ownership-marker", False)
        session.register(session.inventory_path, "ownership-inventory", False)
        session.register(session.report_path, "compact-report", False)
        session.register(root / "reports" / "models", "final-models", False)
        session.register(root / "scratch", "session-scratch", True)
        return session

    def _relative(self, path: Path) -> str:
        resolved_root = Path(os.path.abspath(self.root))
        resolved = Path(os.path.abspath(path))
        try:
            relative = resolved.relative_to(resolved_root)
        except ValueError as exc:
            raise AssertionError(f"path escapes feasibility session: {path}") from exc
        if not relative.parts:
            raise AssertionError("the session root is not a cleanup target")
        return relative.as_posix()

    def _write_inventory(self) -> None:
        atomic_write_json(
            self.inventory_path,
            self._inventory_payload(),
        )

    def _write_inventory_at(self, root_fd: int) -> None:
        atomic_write_json_at(
            root_fd,
            self.inventory_path.name,
            self._inventory_payload(),
        )

    def _inventory_payload(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "session_root": str(Path(os.path.abspath(self.root))),
            "entries": [
                self._entries[key] for key in sorted(self._entries)
            ],
        }

    @staticmethod
    def _read_bound_regular(
        parent_fd: int,
        name: str,
        *,
        description: str,
        maximum_bytes: int,
    ) -> bytes:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        if (
            stat.S_ISLNK(before.st_mode)
            or not stat.S_ISREG(before.st_mode)
            or before.st_uid != os.getuid()
            or before.st_nlink != 1
            or stat.S_IMODE(before.st_mode) != 0o600
            or before.st_size > maximum_bytes
        ):
            raise AssertionError(f"{description} has unsafe metadata")
        descriptor = os.open(
            name,
            os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        try:
            opened = os.fstat(descriptor)
            if (
                opened.st_dev != before.st_dev
                or opened.st_ino != before.st_ino
                or opened.st_size != before.st_size
            ):
                raise AssertionError(
                    f"{description} changed while it was opened"
                )
            pieces: list[bytes] = []
            remaining = maximum_bytes + 1
            while remaining:
                block = os.read(descriptor, min(64 * 1024, remaining))
                if not block:
                    break
                pieces.append(block)
                remaining -= len(block)
            raw = b"".join(pieces)
            if len(raw) > maximum_bytes or len(raw) != before.st_size:
                raise AssertionError(f"{description} has an invalid size")
            verify_named_object(
                parent_fd,
                name,
                descriptor,
                description=description,
            )
            return raw
        finally:
            os.close(descriptor)

    def _validate_session_marker_and_inventory(self, root_fd: int) -> None:
        prefix = ".manual-feasibility-session-"
        nonce = self.root.name.removeprefix(prefix)
        if (
            not self.root.name.startswith(prefix)
            or len(nonce) != 24
            or any(character not in "0123456789abcdef" for character in nonce)
        ):
            raise AssertionError("manual session root name is invalid")
        marker_raw = self._read_bound_regular(
            root_fd,
            "OWNERSHIP.json",
            description="manual session ownership marker",
            maximum_bytes=_SESSION_MARKER_MAX_BYTES,
        )
        try:
            marker = json.loads(marker_raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AssertionError(
                "manual session ownership marker is invalid JSON"
            ) from exc
        expected_marker = {
            "schema_version": 1,
            "kind": "manual_feasibility_session",
            "nonce": nonce,
            "uid": os.getuid(),
            "resolved_target": str(Path(os.path.abspath(self.root))),
        }
        if (
            marker != expected_marker
            or canonical_json_bytes(marker) != marker_raw
        ):
            raise AssertionError("manual session ownership marker changed")

        inventory_raw = self._read_bound_regular(
            root_fd,
            self.inventory_path.name,
            description="manual session ownership inventory",
            maximum_bytes=_SESSION_MARKER_MAX_BYTES,
        )
        try:
            inventory = json.loads(inventory_raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AssertionError(
                "manual session ownership inventory is invalid JSON"
            ) from exc
        expected_inventory = self._inventory_payload()
        if (
            inventory != expected_inventory
            or canonical_json_bytes(inventory) != inventory_raw
        ):
            raise AssertionError("manual session ownership inventory changed")

    def _open_validated_root(self) -> int:
        root_fd = open_anchored_directory(self.root, root=RUNS_ROOT)
        try:
            root_info = os.fstat(root_fd)
            if (
                not self._root_identity.matches(root_info)
                or not stat.S_ISDIR(root_info.st_mode)
                or stat.S_IMODE(root_info.st_mode) != 0o700
            ):
                raise AssertionError("manual session root has unsafe metadata")
            verify_anchored_directory(
                self.root,
                root_fd,
                root=RUNS_ROOT,
                description="manual session root",
            )
            self._validate_session_marker_and_inventory(root_fd)
            return root_fd
        except BaseException:
            os.close(root_fd)
            raise

    def _open_validated_test_control(self) -> int:
        root_fd = open_anchored_directory(
            self.test_control_root,
            root=RUNS_ROOT,
        )
        try:
            observed = os.fstat(root_fd)
            nonce = self.test_control_root.name.removeprefix(
                _TEST_CONTROL_PREFIX
            )
            if (
                not self._test_control_identity.matches(observed)
                or len(nonce) != 24
                or any(
                    character not in "0123456789abcdef"
                    for character in nonce
                )
            ):
                raise AssertionError(
                    "pytest test-control root identity changed"
                )
            marker_raw = self._read_bound_regular(
                root_fd,
                "OWNERSHIP.json",
                description="pytest test-control ownership marker",
                maximum_bytes=_SESSION_MARKER_MAX_BYTES,
            )
            expected_marker = {
                "schema_version": 1,
                "kind": "pytest_test_control",
                "nonce": nonce,
                "uid": os.getuid(),
                "resolved_target": str(self.test_control_root),
            }
            if (
                json.loads(marker_raw) != expected_marker
                or canonical_json_bytes(expected_marker) != marker_raw
            ):
                raise AssertionError(
                    "pytest test-control ownership marker changed"
                )
            return root_fd
        except BaseException:
            os.close(root_fd)
            raise

    def _owned_byte_observation(self) -> dict[str, int]:
        manual_session_bytes = owned_tree_size(self.root)
        test_control_fd = self._open_validated_test_control()
        try:
            test_control_bytes = logical_tree_size_fd(
                test_control_fd,
                description="pytest test-control",
            )
        finally:
            os.close(test_control_fd)
        return {
            "manual_session_bytes": manual_session_bytes,
            "pytest_test_control_bytes": test_control_bytes,
            "total_bytes": manual_session_bytes + test_control_bytes,
        }

    def product_demo_retained_cap_bytes(self) -> int:
        """Reserve the live outer pytest tree in every public demo config."""

        test_control_fd = self._open_validated_test_control()
        try:
            test_control_bytes = logical_tree_size_fd(
                test_control_fd,
                description="pytest test-control",
            )
        finally:
            os.close(test_control_fd)
        remaining = DEMO_SESSION_CAP_BYTES - test_control_bytes
        if remaining <= 0:
            raise FeasibilityBlocked(
                "pytest test-control ownership leaves no 2 GiB demo capacity"
            )
        return remaining

    def _open_relative_parent(
        self,
        root_fd: int,
        relative: str,
    ) -> tuple[int, str]:
        parts = relative.split("/")
        return (
            open_relative_directory(
                root_fd,
                parts[:-1],
                expected_identities=self._identities,
                description=f"manual cleanup parent for {relative}",
            ),
            parts[-1],
        )

    def bind(self, path: Path) -> OwnedIdentity:
        """Bind an inventory entry to the exact object created for it."""

        relative = self._relative(path)
        entry = self._entries.get(relative)
        if entry is None or entry["state"] != "live":
            raise AssertionError(f"cannot bind an inactive owned path: {path}")
        root_fd = self._open_validated_root()
        parent_fd: int | None = None
        try:
            parent_fd, name = self._open_relative_parent(root_fd, relative)
            identity = capture_identity_at(
                parent_fd,
                name,
                description=f"manual owned path {relative}",
            )
            previous = self._identities.get(relative)
            if previous is not None and previous != identity:
                raise AssertionError(f"owned path was replaced after binding: {path}")
            self._identities[relative] = identity
            return identity
        finally:
            if parent_fd is not None:
                os.close(parent_fd)
            os.close(root_fd)

    def bind_if_present(self, path: Path) -> OwnedIdentity | None:
        """Bind an authorized command output that may not have been created."""

        try:
            return self.bind(path)
        except FileNotFoundError:
            return None

    def finalize_command_outputs(
        self,
        paths: Sequence[Path],
        *,
        completed: bool,
        primary_error: BaseException | None,
    ) -> None:
        """Bind outputs, deleting them only after complete command evidence."""

        failures: list[tuple[str, BaseException]] = []
        for path in paths:
            try:
                self.bind_if_present(path)
            except BaseException as exc:
                failures.append((f"bind {self._relative(path)}", exc))
        if completed and not failures:
            for path in paths:
                try:
                    self.cleanup(path)
                except BaseException as exc:
                    failures.append((f"cleanup {self._relative(path)}", exc))
        if not failures:
            return
        if primary_error is not None:
            for label, error in failures:
                primary_error.add_note(
                    f"{label} also failed: "
                    f"{type(error).__name__}: {error}"
                )
            return
        label, error = failures[0]
        error.add_note(f"manual command finalization step: {label}")
        for later_label, later_error in failures[1:]:
            error.add_note(
                f"{later_label} also failed: "
                f"{type(later_error).__name__}: {later_error}"
            )
        raise error

    def validate_implementation_unchanged(self) -> dict[str, Any]:
        observed = implementation_inventory(PROJECT_ROOT)
        if observed != self.implementation_inventory:
            raise AssertionError(
                "production implementation changed during manual feasibility"
            )
        return observed

    def validate_run_implementation(self, run_dir: Path) -> str:
        """Require one public training child to bind to this session's source."""

        manifest = json.loads((run_dir / "RUN.json").read_bytes())
        observed = manifest.get("implementation_inventory")
        if observed != self.implementation_inventory:
            raise AssertionError(
                f"{run_dir.name} implementation inventory differs from session"
            )
        digest = observed.get("source_tree_digest")
        if not isinstance(digest, str):
            raise AssertionError(
                f"{run_dir.name} implementation source digest is missing"
            )
        return digest

    def cleanup_empty_session_scratch(self) -> None:
        """Remove the exact empty disposable scratch root before completion."""

        relative = "scratch"
        entry = self._entries.get(relative)
        if entry != {
            "relative_path": relative,
            "kind": "session-scratch",
            "disposable": True,
            "state": "live",
        }:
            raise AssertionError(
                "session scratch is not the live inventory-listed disposable"
            )

        def require_empty(descriptor: int) -> None:
            with os.scandir(descriptor) as entries:
                if next(entries, None) is not None:
                    raise AssertionError(
                        "completed manual session scratch is not empty"
                    )

        self._cleanup_relative(relative, validate_opened=require_empty)

    def register(
        self,
        path: Path,
        kind: str,
        disposable: bool,
        *,
        expected_absent: bool = False,
    ) -> None:
        relative = self._relative(path)
        if expected_absent:
            try:
                os.lstat(path)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError(
                    f"refusing to register a pre-existing owned path: {path}"
                )
        previous = self._entries.get(relative)
        entry = {
            "relative_path": relative,
            "kind": kind,
            "disposable": disposable,
            "state": "live",
        }
        if previous is not None and previous != entry:
            raise AssertionError(f"owned path was registered inconsistently: {path}")
        self._entries[relative] = entry
        self._write_inventory()
        try:
            os.lstat(path)
        except FileNotFoundError:
            return
        self.bind(path)

    def _cleanup_relative(
        self,
        relative: str,
        *,
        validate_opened: Any | None = None,
    ) -> None:
        entry = self._entries.get(relative)
        if (
            entry is None
            or entry["disposable"] is not True
            or entry["state"] != "live"
        ):
            raise AssertionError(
                f"cleanup target is not a live inventory entry: {relative}"
            )
        root_fd = self._open_validated_root()
        parent_fd: int | None = None
        try:
            parent_fd, name = self._open_relative_parent(root_fd, relative)
            try:
                os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except FileNotFoundError:
                entry["state"] = "absent"
                self._write_inventory_at(root_fd)
                return
            expected = self._identities.get(relative)
            if expected is None:
                raise AssertionError(
                    f"refusing cleanup without a bound ownership identity: {relative}"
                )
            quarantine_remove_at(
                parent_fd,
                name,
                expected,
                description=f"manual disposable path {relative}",
                validate_opened=validate_opened,
            )
            entry["state"] = "removed"
            self._write_inventory_at(root_fd)
            verify_anchored_directory(
                self.root,
                root_fd,
                root=RUNS_ROOT,
                description="manual session root",
            )
        finally:
            if parent_fd is not None:
                os.close(parent_fd)
            os.close(root_fd)

    def cleanup(self, path: Path) -> None:
        self._cleanup_relative(self._relative(path))

    def _record_gate(
        self,
        *,
        label: str,
        config: Mapping[str, Any],
        source_bytes: int,
        boundaries: int,
        future_owned_bytes: int = 0,
    ) -> dict[str, Any]:
        observation = self._owned_byte_observation()
        existing = observation["total_bytes"]
        preflight_config = {
            **config,
            "resources": {
                **config["resources"],
                "retained_artifact_cap_bytes": DEMO_SESSION_CAP_BYTES,
            },
        }
        try:
            preflight = disk_preflight(
                preflight_config,
                target_parent=self.root,
                source_bytes=source_bytes,
                existing_retained_bytes=existing,
                estimated_boundaries=boundaries,
                demo_session=True,
                future_owned_bytes=future_owned_bytes,
            )
        except ResourceRefusal as exc:
            usage = shutil.disk_usage(self.root)
            compact = {
                "label": label,
                "accepted": False,
                "reason": str(exc),
                "observed_owned_bytes": observation["total_bytes"],
                "observed_owned_byte_breakdown": observation,
                "future_owned_bytes": future_owned_bytes,
                "future_cache_temp_growth_allowance_bytes": (
                    DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
                ),
                "free_bytes": usage.free,
            }
            self.gates.append(compact)
            raise
        estimate = preflight["estimate"]
        filesystem = preflight["filesystem"]
        compact = {
            "label": label,
            "accepted": True,
            "observed_owned_bytes": observation["total_bytes"],
            "observed_owned_byte_breakdown": observation,
            "future_owned_bytes": future_owned_bytes,
            "future_cache_temp_growth_allowance_bytes": preflight[
                "future_cache_temp_growth_allowance_bytes"
            ],
            "free_bytes": filesystem["free_bytes"],
            "production_twenty_percent_reserve_met": filesystem[
                "production_twenty_percent_reserve_met"
            ],
            "predicted_growth_bytes": estimate["predicted_growth_bytes"],
            "predicted_peak_owned_bytes": estimate[
                "predicted_peak_owned_bytes"
            ],
        }
        self.gates.append(compact)
        return compact

    def observe_hard_gates(self, label: str) -> None:
        observation = self._owned_byte_observation()
        owned = observation["total_bytes"]
        usage = shutil.disk_usage(self.root)
        compact = {
            "label": label,
            "accepted": (
                owned <= DEMO_SESSION_CAP_BYTES
                and usage.free >= DEMO_MINIMUM_FREE_BYTES
            ),
            "observed_owned_bytes": owned,
            "observed_owned_byte_breakdown": observation,
            "free_bytes": usage.free,
            "production_twenty_percent_reserve_met": (
                usage.free >= usage.total * 0.20
            ),
        }
        self.gates.append(compact)
        if owned > DEMO_SESSION_CAP_BYTES:
            raise ResourceRefusal("observed live demo ownership exceeds 2 GiB")
        if usage.free < DEMO_MINIMUM_FREE_BYTES:
            raise ResourceRefusal("observed free space is below 8 GiB")

    def gate_before_generation(
        self,
        label: str,
        config: Mapping[str, Any],
        generated: GeneratorConfig,
    ) -> dict[str, Any]:
        upper = (
            generated.boundaries * SOURCE_BYTES_PER_BOUNDARY_UPPER_BOUND
        )
        return self._record_gate(
            label=label,
            config=config,
            source_bytes=max(1, upper),
            boundaries=generated.boundaries,
            future_owned_bytes=upper,
        )

    def gate_before_training(
        self,
        label: str,
        config: Mapping[str, Any],
        source: Path,
        boundaries: int,
    ) -> dict[str, Any]:
        return self._record_gate(
            label=label,
            config=config,
            source_bytes=source.stat().st_size,
            boundaries=boundaries,
        )

    def _environment(self, label: str) -> tuple[Path, dict[str, str]]:
        self.command_index += 1
        root = self.root / "scratch" / (
            f"command-{self.command_index:03d}-{label}"
        )
        self.register(
            root,
            "command-environment",
            True,
            expected_absent=True,
        )
        root.mkdir(mode=0o700)
        for name in ("tmp", "cache", "pycache", "jax-cache"):
            (root / name).mkdir(mode=0o700)
        self.bind(root)
        environment = dict(os.environ)
        environment.update(
            {
                "JAX_COMPILATION_CACHE_DIR": str(root / "jax-cache"),
                "JAX_ENABLE_X64": "0",
                "JAX_PLATFORM_NAME": "cpu",
                "JAX_PLATFORMS": "cpu",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONHASHSEED": "0",
                "PYTHONPYCACHEPREFIX": str(root / "pycache"),
                "TEMP": str(root / "tmp"),
                "TMP": str(root / "tmp"),
                "TMPDIR": str(root / "tmp"),
                "XDG_CACHE_HOME": str(root / "cache"),
                "XLA_FLAGS": (
                    "--xla_cpu_multi_thread_eigen=false "
                    "intra_op_parallelism_threads=1"
                ),
            }
        )
        for key in THREAD_ENVIRONMENT:
            environment[key] = "1"
        return root, environment

    def public_command(self, label: str, *arguments: str) -> dict[str, Any]:
        environment_root, environment = self._environment(label)
        stdout_path = environment_root / "stdout.txt"
        stderr_path = environment_root / "stderr.txt"
        started = time.monotonic()
        try:
            with (
                stdout_path.open("xb", buffering=0) as stdout,
                stderr_path.open("xb", buffering=0) as stderr,
            ):
                process = subprocess.Popen(
                    [sys.executable, str(PIPELINE), *arguments],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                )
                try:
                    returncode = process.wait(timeout=COMMAND_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=30)
                    raise AssertionError(
                        f"public command timed out after "
                        f"{COMMAND_TIMEOUT_SECONDS} seconds: {label}"
                    )
                stdout.flush()
                stderr.flush()
                os.fsync(stdout.fileno())
                os.fsync(stderr.fileno())
            elapsed = time.monotonic() - started
            if returncode != 0:
                raise AssertionError(
                    f"{label} exited {returncode}\n"
                    f"stdout tail:\n{_tail(stdout_path)}\n"
                    f"stderr tail:\n{_tail(stderr_path)}"
                )
            return {
                "returncode": returncode,
                "public_subcommand": arguments[0],
                "wall_seconds": elapsed,
                "stdout_sha256": _sha256(stdout_path),
                "stderr_sha256": _sha256(stderr_path),
            }
        finally:
            self.cleanup(environment_root)

    def terminate_public_train_after_checkpoint(
        self,
        label: str,
        *,
        run_dir: Path,
        expected_final_generation: int,
        arguments: Sequence[str],
    ) -> tuple[dict[str, Any], Path]:
        """Terminate a public train after its first non-genesis checkpoint."""

        if expected_final_generation <= 1:
            raise AssertionError(
                "interruption evidence requires multiple checkpoints"
            )
        environment_root, environment = self._environment(label)
        stdout_path = environment_root / "stdout.txt"
        stderr_path = environment_root / "stderr.txt"
        started = time.monotonic()
        process: subprocess.Popen[bytes] | None = None
        termination_requested = False
        requested_name: str | None = None
        requested_generation: int | None = None
        retain_environment = False
        try:
            with (
                stdout_path.open("xb", buffering=0) as stdout,
                stderr_path.open("xb", buffering=0) as stderr,
            ):
                process = subprocess.Popen(
                    [
                        sys.executable,
                        str(PIPELINE),
                        *arguments,
                    ],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout,
                    stderr=stderr,
                )
                deadline = time.monotonic() + COMMAND_TIMEOUT_SECONDS
                current_path = run_dir / "checkpoints" / "CURRENT"
                while time.monotonic() < deadline:
                    returncode = process.poll()
                    if returncode is not None:
                        raise AssertionError(
                            f"{label} exited {returncode} before a "
                            "mid-run checkpoint could be terminated\n"
                            f"stdout tail:\n{_tail(stdout_path)}\n"
                            f"stderr tail:\n{_tail(stderr_path)}"
                        )
                    try:
                        raw = current_path.read_bytes()
                    except FileNotFoundError:
                        raw = b""
                    try:
                        text = raw.decode("ascii")
                    except UnicodeDecodeError:
                        text = ""
                    if text.endswith("\n") and text.count("\n") == 1:
                        candidate = text[:-1]
                        generation = _checkpoint_generation(candidate)
                        if (
                            generation is not None
                            and 0 < generation < expected_final_generation
                        ):
                            requested_name = candidate
                            requested_generation = generation
                            process.terminate()
                            termination_requested = True
                            break
                    time.sleep(TERMINATION_POLL_SECONDS)
                if not termination_requested:
                    process.terminate()
                    raise AssertionError(
                        f"{label} did not reach an interruptible checkpoint "
                        f"within {COMMAND_TIMEOUT_SECONDS} seconds"
                    )
                try:
                    returncode = process.wait(
                        timeout=TERMINATION_GRACE_SECONDS
                    )
                    termination_method = "terminate"
                except subprocess.TimeoutExpired:
                    process.kill()
                    returncode = process.wait(
                        timeout=TERMINATION_GRACE_SECONDS
                    )
                    termination_method = "terminate-then-kill"
                stdout.flush()
                stderr.flush()
                os.fsync(stdout.fileno())
                os.fsync(stderr.fileno())
            elapsed = time.monotonic() - started
            if returncode == 0:
                raise AssertionError(
                    f"{label} completed instead of being interrupted"
                )
            durable_raw = (
                run_dir / "checkpoints" / "CURRENT"
            ).read_bytes()
            try:
                durable_text = durable_raw.decode("ascii")
            except UnicodeDecodeError as exc:
                raise AssertionError(
                    "interrupted CURRENT is not ASCII"
                ) from exc
            if (
                not durable_text.endswith("\n")
                or durable_text.count("\n") != 1
            ):
                raise AssertionError(
                    "interrupted CURRENT framing is invalid"
                )
            durable_name = durable_text[:-1]
            durable_generation = _checkpoint_generation(durable_name)
            if (
                durable_generation is None
                or requested_generation is None
                or durable_generation < requested_generation
                or durable_generation >= expected_final_generation
            ):
                raise AssertionError(
                    "termination did not leave a mid-run checkpoint"
                )
            result = {
                "schema_version": 1,
                "public_subcommand": arguments[0],
                "termination_requested": True,
                "termination_method": termination_method,
                "returncode": returncode,
                "wall_seconds": elapsed,
                "checkpoint_name_at_termination_request": requested_name,
                "checkpoint_generation_at_termination_request": (
                    requested_generation
                ),
                "durable_checkpoint_name_after_termination": durable_name,
                "durable_checkpoint_generation_after_termination": (
                    durable_generation
                ),
                "expected_final_checkpoint_generation": (
                    expected_final_generation
                ),
            }
            # Worker descendants can briefly retain the command log file
            # descriptors after the coordinator dies.  Keep this
            # inventory-listed environment until public resume has completed
            # authenticated survivor recovery, then hash and remove it.
            retain_environment = True
            return result, environment_root
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=TERMINATION_GRACE_SECONDS)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=TERMINATION_GRACE_SECONDS)
            if not retain_environment:
                self.cleanup(environment_root)

    def retain_model(self, label: str, model_path: Path) -> dict[str, Any]:
        destination = self.root / "reports" / "models" / f"{label}.json"
        self.register(
            destination,
            "final-demo-model",
            False,
            expected_absent=True,
        )
        payload = model_path.read_bytes()
        atomic_write_bytes(destination, payload)
        return {
            "relative_path": self._relative(destination),
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }

    def validate_retained_bundle(
        self,
        report: Mapping[str, Any],
        *,
        expected_report_bytes: bytes | None = None,
    ) -> None:
        """Reopen every retained model and require its reported byte identity."""

        descriptors = _retained_model_descriptors(report)
        by_path: dict[str, Mapping[str, Any]] = {}
        for descriptor in descriptors:
            relative = descriptor.get("relative_path")
            if not isinstance(relative, str):
                raise AssertionError(
                    "retained model relative path is missing"
                )
            parts = relative.split("/")
            if (
                len(parts) != 3
                or parts[:2] != ["reports", "models"]
                or any(
                    not part
                    or part in {".", ".."}
                    or "/" in part
                    or "\x00" in part
                    for part in parts
                )
                or relative in by_path
            ):
                raise AssertionError(
                    "retained model relative path is unsafe or duplicated"
                )
            by_path[relative] = descriptor
        live_model_paths = {
            relative
            for relative, entry in self._entries.items()
            if entry.get("kind") == "final-demo-model"
            and entry.get("disposable") is False
            and entry.get("state") == "live"
        }
        if set(by_path) != live_model_paths:
            raise AssertionError(
                "retained report and ownership inventory model sets differ"
            )

        root_fd = self._open_validated_root()
        try:
            for relative, descriptor in sorted(by_path.items()):
                parent_fd, name = self._open_relative_parent(
                    root_fd,
                    relative,
                )
                try:
                    payload = self._read_bound_regular(
                        parent_fd,
                        name,
                        description=f"retained model {relative}",
                        maximum_bytes=_RETAINED_MODEL_MAX_BYTES,
                    )
                finally:
                    os.close(parent_fd)
                if (
                    len(payload) != descriptor.get("size_bytes")
                    or hashlib.sha256(payload).hexdigest()
                    != descriptor.get("sha256")
                ):
                    raise AssertionError(
                        f"retained model byte identity changed: {relative}"
                    )
            if expected_report_bytes is not None:
                report_parent_fd, report_name = self._open_relative_parent(
                    root_fd,
                    self._relative(self.report_path),
                )
                try:
                    observed_report = self._read_bound_regular(
                        report_parent_fd,
                        report_name,
                        description="retained compact feasibility report",
                        maximum_bytes=_COMPACT_REPORT_MAX_BYTES,
                    )
                finally:
                    os.close(report_parent_fd)
                if observed_report != expected_report_bytes:
                    raise AssertionError(
                        "retained compact feasibility report bytes changed"
                    )
        finally:
            os.close(root_fd)

    def publish_report(self, report: Mapping[str, Any]) -> None:
        if report.get("status") == "completed":
            self.validate_implementation_unchanged()
            self.validate_retained_bundle(report)
        inventory_hash = hashlib.sha256(
            self.inventory_path.read_bytes()
        ).hexdigest()
        completed = dict(report)
        completed["ownership_inventory"] = {
            "relative_path": self._relative(self.inventory_path),
            "sha256": inventory_hash,
        }
        payload = canonical_json_bytes(completed)
        atomic_write_json(self.report_path, completed)
        if report.get("status") == "completed":
            self.validate_implementation_unchanged()
            self.validate_retained_bundle(
                completed,
                expected_report_bytes=payload,
            )


def _configuration(
    *,
    source: Path,
    run_dir: Path,
    workers: int,
    rounds: int,
    checkpoint_every_rounds: int,
    retained_artifact_cap_bytes: int,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "source": {
            "path": str(source),
            "kind": "segmented_text",
            "encoding": "utf-8",
            "label_scale": 1,
        },
        "output": {"run_dir": str(run_dir), "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 0,
            "encoded_chunk_bytes": 4 * 1024 * 1024,
            "max_record_bytes": 1024 * 1024,
        },
        "training": {
            "rounds": rounds,
            "checkpoint_every_rounds": checkpoint_every_rounds,
        },
        "resources": {
            "workers": workers,
            "shard_target_bytes": 8 * 1024 * 1024,
            "feature_block_size": 4096,
            "active_data_buffer_bytes": 16 * 1024 * 1024,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024 * 1024,
            "queue_capacity_bytes": 8 * 1024 * 1024,
            "rss_cap_bytes": 2 * 1024**3,
            "retained_artifact_cap_bytes": retained_artifact_cap_bytes,
            "minimum_free_disk_bytes": DEMO_MINIMUM_FREE_BYTES,
        },
    }


def _write_config(session: ManualFeasibilitySession, path: Path, value: Any) -> None:
    session.register(
        path,
        "public-configuration",
        True,
        expected_absent=True,
    )
    atomic_write_bytes(path, canonical_json_bytes(value))
    session.bind(path)


def _projection_summary(measurements: Mapping[str, Any]) -> dict[str, Any]:
    projections = measurements.get("projections")
    if not isinstance(projections, Mapping):
        raise AssertionError("training report has no runtime/I/O projections")
    if set(projections) != {"10000", "100000"}:
        raise AssertionError("training report lacks 10k/100k projections")
    return {
        "10000": projections["10000"],
        "100000": projections["100000"],
    }


def _benchmark_summary(
    session: ManualFeasibilitySession,
    label: str,
    report_path: Path,
) -> dict[str, Any]:
    report = json.loads(report_path.read_bytes())
    root_manifest = json.loads(
        (report_path.parent / "BENCHMARK.json").read_bytes()
    )
    root_implementation = root_manifest.get("implementation_inventory")
    if root_implementation != session.implementation_inventory:
        raise AssertionError(
            f"{label} benchmark implementation inventory differs from session"
        )
    implementation_digest = root_implementation["source_tree_digest"]
    summaries: dict[str, Any] = {}
    models: dict[str, Any] = {}
    for child in ("one-worker", "configured-workers"):
        child_digest = session.validate_run_implementation(
            report_path.parent / child
        )
        if child_digest != implementation_digest:
            raise AssertionError(
                f"{label} {child} implementation digest differs from root"
            )
        measurements = report["children"][child]["training_report"][
            "measurements"
        ]
        summaries[child] = {
            "workers": report["children"][child]["workers"],
            "implementation_source_tree_digest": child_digest,
            "wall_seconds": report["children"][child]["wall_seconds"],
            "rss": report["children"][child]["training_report"]["rss"],
            "active_data_buffers": report["children"][child][
                "training_report"
            ]["active_data_buffers"],
            "checkpoint_resource_preflight": report["children"][child][
                "training_report"
            ]["checkpoint_resource_preflight"],
            "conservative_benchmark_root_plus_training_cohort_rss_bytes": (
                report["children"][child][
                    "conservative_benchmark_root_plus_training_cohort_rss_bytes"
                ]
            ),
            "registered_process_cohort_rss_bytes": report["children"][
                child
            ]["registered_process_cohort_rss_bytes"],
            "maximum_conservative_aggregate_process_rss_bytes": report[
                "children"
            ][child][
                "maximum_conservative_aggregate_process_rss_bytes"
            ],
            "preparation": measurements["preparation"],
            "training": measurements["training"],
            "checkpoint": measurements["checkpoint"],
            "projections": _projection_summary(measurements),
            "disk_usage": report["children"][child]["disk_usage"],
            "resource_estimator_prediction_vs_observation": report[
                "children"
            ][child]["resource_estimator_prediction_vs_observation"],
        }
        models[child] = session.retain_model(
            f"{label}-{child}",
            report_path.parent / child / "model.json",
        )
    return {
        "schema_version": 1,
        "full_report_sha256": _sha256(report_path),
        "implementation_source_tree_digest": implementation_digest,
        "comparison": report["comparison"],
        "production_readiness_targets": report[
            "production_readiness_targets"
        ],
        "session_disk_usage": report["feasibility_measurements"][
            "session_disk_usage"
        ],
        "root_resource_estimator_prediction_vs_observation": report[
            "feasibility_measurements"
        ]["root_resource_estimator_prediction_vs_observation"],
        "children": summaries,
        "retained_models": models,
    }


def _run_benchmark(
    session: ManualFeasibilitySession,
    *,
    label: str,
    generated: GeneratorConfig,
    source: Path,
    workers: int,
    rounds: int,
    checkpoint_every_rounds: int,
    capture_configured_baseline: bool = False,
) -> tuple[dict[str, Any], CanonicalRunSnapshot | None]:
    root = session.root / f"{label}-benchmark"
    lock = session.root / f"{root.name}.lock"
    config_path = session.root / f"{label}-benchmark-config.json"
    for path, kind in (
        (root, "benchmark-root"),
        (lock, "benchmark-lock"),
    ):
        session.register(path, kind, True, expected_absent=True)
    config = _configuration(
        source=source,
        run_dir=root,
        workers=workers,
        rounds=rounds,
        checkpoint_every_rounds=checkpoint_every_rounds,
        retained_artifact_cap_bytes=(
            session.product_demo_retained_cap_bytes()
        ),
    )
    _write_config(session, config_path, config)
    completed = False
    try:
        session.gate_before_training(
            f"{label}:before-benchmark",
            config,
            source,
            generated.boundaries,
        )
        command = session.public_command(
            f"{label}-benchmark",
            "benchmark",
            "--config",
            str(config_path),
        )
        session.bind(root)
        session.bind(lock)
        summary = _benchmark_summary(
            session,
            label,
            root / "benchmark-report.json",
        )
        summary["public_command"] = command
        baseline = (
            capture_canonical_run_snapshot(
                root / "configured-workers"
            )
            if capture_configured_baseline
            else None
        )
        completed = True
        return summary, baseline
    finally:
        session.finalize_command_outputs(
            (root, lock, config_path),
            completed=completed,
            primary_error=sys.exception(),
        )
        if completed:
            session.observe_hard_gates(
                f"{label}:after-benchmark-cleanup"
            )


def _overhead_workload_identity(
    generated: GeneratorConfig,
    generation: Mapping[str, Any],
    *,
    workers: int,
) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            {
                "schema_version": 1,
                "profile": "sharded-demo",
                "generator_configuration_hash": generated.configuration_hash,
                "source_sha256": generation["sha256"],
                "boundaries": generated.boundaries,
                "rounds": SHARDED_DEMO_ROUNDS,
                "workers": workers,
                "checkpoint_policy_varied_field": (
                    "training.checkpoint_every_rounds"
                ),
            }
        )
    ).hexdigest()


def _run_overhead_sequence(
    session: ManualFeasibilitySession,
    *,
    generated: GeneratorConfig,
    generation: Mapping[str, Any],
    source: Path,
    workers: int,
) -> dict[str, Any]:
    identity = _overhead_workload_identity(
        generated, generation, workers=workers
    )
    actual: list[dict[str, Any]] = []
    retained_models: list[dict[str, Any]] = []
    policies = (
        ("configured-spacing", SHARDED_DEMO_CHECKPOINT_SPACING),
        ("final-only", SHARDED_DEMO_ROUNDS),
        ("configured-spacing", SHARDED_DEMO_CHECKPOINT_SPACING),
        ("final-only", SHARDED_DEMO_ROUNDS),
    )
    for index, (policy, interval) in enumerate(policies):
        label = f"checkpoint-overhead-{index + 1:02d}-{policy}"
        run_dir = session.root / label
        lock = session.root / f"{label}.lock"
        config_path = session.root / f"{label}.json"
        session.register(
            run_dir,
            "checkpoint-overhead-run",
            True,
            expected_absent=True,
        )
        session.register(
            lock,
            "checkpoint-overhead-lock",
            True,
            expected_absent=True,
        )
        config = _configuration(
            source=source,
            run_dir=run_dir,
            workers=workers,
            rounds=SHARDED_DEMO_ROUNDS,
            checkpoint_every_rounds=interval,
            retained_artifact_cap_bytes=(
                session.product_demo_retained_cap_bytes()
            ),
        )
        _write_config(session, config_path, config)
        completed = False
        try:
            session.gate_before_training(
                f"{label}:before-training",
                config,
                source,
                generated.boundaries,
            )
            command = session.public_command(
                label, "train", "--config", str(config_path)
            )
            session.bind(run_dir)
            session.bind(lock)
            verification = session.public_command(
                f"{label}-verify",
                "verify",
                "--run-dir",
                str(run_dir),
            )
            run_implementation_digest = (
                session.validate_run_implementation(run_dir)
            )
            measurements = json.loads(
                (
                    run_dir / "reports" / "training-report.json"
                ).read_bytes()
            )["measurements"]
            actual.append(
                {
                    "actual_public_training_run": True,
                    "verification_exit_code": verification["returncode"],
                    "workload_identity": identity,
                    "checkpoint_policy": policy,
                    "wall_seconds": command["wall_seconds"],
                    "checkpoint_interval_rounds": interval,
                    "checkpoint_measurements": measurements["checkpoint"],
                    "projections": _projection_summary(measurements),
                    "implementation_source_tree_digest": (
                        run_implementation_digest
                    ),
                }
            )
            retained_models.append(
                {
                    "sequence_index": index,
                    "checkpoint_policy": policy,
                    **session.retain_model(
                        label,
                        run_dir / "model.json",
                    ),
                }
            )
            completed = True
        finally:
            session.finalize_command_outputs(
                (run_dir, lock, config_path),
                completed=completed,
                primary_error=sys.exception(),
            )
            if completed:
                session.observe_hard_gates(
                    f"{label}:after-cleanup"
                )
    result = checkpoint_overhead_from_actual_runs(actual)
    for retained_run, observed_run in zip(
        result["runs"],
        actual,
        strict=True,
    ):
        retained_run["implementation_source_tree_digest"] = observed_run[
            "implementation_source_tree_digest"
        ]
    result["retained_models"] = retained_models
    return result


def _run_interrupted_resume_evidence(
    session: ManualFeasibilitySession,
    *,
    generated: GeneratorConfig,
    source: Path,
    workers: int,
    baseline: CanonicalRunSnapshot,
) -> dict[str, Any]:
    """Terminate and resume the selected two-worker sharded-demo workload."""

    if workers != DEMONSTRATED_SAFE_CONFIGURED_WORKERS:
        raise AssertionError(
            "canonical resume evidence must use the selected topology"
        )
    label = "sharded-demo-interrupted-resume"
    run_dir = session.root / label
    lock = session.root / f"{label}.lock"
    config_path = session.root / f"{label}.json"
    session.register(
        run_dir,
        "interrupted-resume-run",
        True,
        expected_absent=True,
    )
    session.register(
        lock,
        "interrupted-resume-lock",
        True,
        expected_absent=True,
    )
    config = _configuration(
        source=source,
        run_dir=run_dir,
        workers=workers,
        rounds=SHARDED_DEMO_ROUNDS,
        checkpoint_every_rounds=SHARDED_DEMO_CHECKPOINT_SPACING,
        retained_artifact_cap_bytes=(
            session.product_demo_retained_cap_bytes()
        ),
    )
    _write_config(session, config_path, config)
    expected_final_generation = math.ceil(
        SHARDED_DEMO_ROUNDS
        / SHARDED_DEMO_CHECKPOINT_SPACING
    )
    termination_environment: Path | None = None
    completed = False
    try:
        session.gate_before_training(
            f"{label}:before-interrupted-train",
            config,
            source,
            generated.boundaries,
        )
        (
            termination,
            termination_environment,
        ) = session.terminate_public_train_after_checkpoint(
            f"{label}-train",
            run_dir=run_dir,
            expected_final_generation=expected_final_generation,
            arguments=("train", "--config", str(config_path)),
        )
        session.bind(run_dir)
        session.bind(lock)
        interrupted_implementation_digest = (
            session.validate_run_implementation(run_dir)
        )
        session.observe_hard_gates(
            f"{label}:after-termination"
        )
        session.gate_before_training(
            f"{label}:before-resume",
            config,
            source,
            generated.boundaries,
        )
        resume_command = session.public_command(
            f"{label}-resume",
            "resume",
            "--run-dir",
            str(run_dir),
        )
        if termination_environment is None:
            raise AssertionError(
                "terminated command environment was not retained"
            )
        termination["stdout_sha256"] = _sha256(
            termination_environment / "stdout.txt"
        )
        termination["stderr_sha256"] = _sha256(
            termination_environment / "stderr.txt"
        )
        session.cleanup(termination_environment)
        termination_environment = None
        session.observe_hard_gates(
            f"{label}:after-resume"
        )
        session.observe_hard_gates(
            f"{label}:before-verify"
        )
        verify_command = session.public_command(
            f"{label}-verify",
            "verify",
            "--run-dir",
            str(run_dir),
        )
        session.observe_hard_gates(
            f"{label}:after-verify"
        )
        resumed = capture_canonical_run_snapshot(run_dir)
        evidence = canonical_resume_evidence(
            baseline=baseline,
            resumed=resumed,
            termination=termination,
            resume_command=resume_command,
            verify_command=verify_command,
            workers=workers,
            rounds=SHARDED_DEMO_ROUNDS,
            checkpoint_spacing=SHARDED_DEMO_CHECKPOINT_SPACING,
        )
        resumed_implementation_digest = (
            session.validate_run_implementation(run_dir)
        )
        if resumed_implementation_digest != interrupted_implementation_digest:
            raise AssertionError(
                "interrupted/resumed implementation digest changed"
            )
        evidence["implementation_source_tree_digest"] = (
            resumed_implementation_digest
        )
        completed = True
        return evidence
    finally:
        finalization_paths = [
            run_dir,
            lock,
            config_path,
        ]
        if termination_environment is not None:
            finalization_paths.insert(0, termination_environment)
        session.finalize_command_outputs(
            finalization_paths,
            completed=completed,
            primary_error=sys.exception(),
        )
        if completed:
            session.observe_hard_gates(
                f"{label}:after-cleanup"
            )


def _select_sharded_demo(
    session: ManualFeasibilitySession,
    workers: int,
) -> tuple[GeneratorConfig, list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    for generated in sharded_demo_candidates():
        prospective_source = session.root / "sharded-demo-source.txt"
        prospective_run = session.root / "sharded-demo-benchmark"
        config = _configuration(
            source=prospective_source,
            run_dir=prospective_run,
            workers=workers,
            rounds=SHARDED_DEMO_ROUNDS,
            checkpoint_every_rounds=SHARDED_DEMO_CHECKPOINT_SPACING,
            retained_artifact_cap_bytes=(
                session.product_demo_retained_cap_bytes()
            ),
        )
        try:
            gate = session.gate_before_generation(
                f"sharded-demo-{generated.boundaries}:before-generation",
                config,
                generated,
            )
        except ResourceRefusal as exc:
            attempts.append(
                {
                    "boundaries": generated.boundaries,
                    "accepted": False,
                    "reason": str(exc),
                }
            )
            continue
        attempts.append(
            {
                "boundaries": generated.boundaries,
                "accepted": True,
                "predicted_peak_owned_bytes": gate[
                    "predicted_peak_owned_bytes"
                ],
            }
        )
        return generated, attempts
    raise FeasibilityBlocked(
        "all sharded-demo candidates (200k, 100k, 50k, 25k) "
        "were refused by hard preflight"
    )


def _select_scale(
    session: ManualFeasibilitySession,
    workers: int,
) -> tuple[tuple[GeneratorConfig, ...], list[dict[str, Any]]]:
    attempts: list[dict[str, Any]] = []
    base = 25_000
    while base >= 3_125:
        generated_set = scale_configs(base)
        refusal: str | None = None
        for generated in generated_set:
            config = _configuration(
                source=session.root / f"{generated.profile}-source.txt",
                run_dir=session.root / f"{generated.profile}-benchmark",
                workers=workers,
                rounds=SCALE_ROUNDS,
                checkpoint_every_rounds=SCALE_CHECKPOINT_SPACING,
                retained_artifact_cap_bytes=(
                    session.product_demo_retained_cap_bytes()
                ),
            )
            try:
                session.gate_before_generation(
                    f"{generated.profile}:selection-preflight",
                    config,
                    generated,
                )
            except ResourceRefusal as exc:
                refusal = str(exc)
                break
        attempts.append(
            {
                "base_boundaries": base,
                "ratio": [1, 4, 8],
                "accepted": refusal is None,
                "reason": refusal,
            }
        )
        if refusal is None:
            return generated_set, attempts
        base //= 2
    raise FeasibilityBlocked(
        "scale benchmark blocked: preserving 1:4:8 would require a "
        "base below 3,125"
    )


def run_manual_feasibility(session: ManualFeasibilitySession) -> dict[str, Any]:
    """Run sharded-demo then scale profiles, retaining compact evidence only."""

    logical_cpus = os.cpu_count() or 1
    configured_workers, topology_selection = (
        configured_worker_selection(logical_cpus)
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "report_kind": "manual_generated_profile_feasibility",
        "status": "running",
        "generator_source_sha256": GENERATOR_SOURCE_SHA256,
        "implementation_inventory": session.implementation_inventory,
        "implementation_binding": {
            "schema_version": 1,
            "source_tree_digest": session.implementation_inventory[
                "source_tree_digest"
            ],
            "every_public_run_manifest_required_to_match": True,
            "rechecked_unchanged_before_completion": True,
        },
        "protocol": {
            "sharded_demo_candidate_boundaries": [
                item.boundaries for item in sharded_demo_candidates()
            ],
            "scale_target_ratio": [1, 4, 8],
            "scale_initial_base_boundaries": 25_000,
            "scale_minimum_base_boundaries": 3_125,
            "scale_generation_and_cleanup_sequential": True,
            "session_owned_cap_bytes": DEMO_SESSION_CAP_BYTES,
            "minimum_free_bytes": DEMO_MINIMUM_FREE_BYTES,
            "future_cache_temp_growth_allowance_bytes": (
                DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
            ),
            "pytest_test_control_accounting": {
                "schema_version": 1,
                "included_in_every_hard_gate": True,
                "root_kind": "pytest_test_control",
                "root_name": session.test_control_root.name,
                "manual_command_caches_remain_inside_manual_session": True,
                "public_checkpoint_cap_reserves_test_control_bytes": True,
            },
            "production_twenty_percent_free_reserve_is_report_only": True,
            "checkpoint_gate_scope": (
                "the harness rechecks before each public training invocation; "
                "per-checkpoint rechecks are the public trainer's responsibility"
            ),
            "checkpoint_overhead_requires_actual_verified_runs": True,
            "canonical_interrupted_resume_required": True,
            "configured_worker_selection": topology_selection,
        },
        "checkpoint_overhead": unmeasured_checkpoint_overhead_report(),
    }
    try:
        generated, sharded_attempts = _select_sharded_demo(
            session, configured_workers
        )
        source = session.root / "sharded-demo-source.txt"
        session.register(
            source,
            "generated-source",
            True,
            expected_absent=True,
        )
        generation = generate_source(source, generated)
        session.bind(source)
        session.observe_hard_gates("sharded-demo:after-generation")
        sharded_completed = False
        try:
            benchmark, baseline_snapshot = _run_benchmark(
                session,
                label="sharded-demo",
                generated=generated,
                source=source,
                workers=configured_workers,
                rounds=SHARDED_DEMO_ROUNDS,
                checkpoint_every_rounds=SHARDED_DEMO_CHECKPOINT_SPACING,
                capture_configured_baseline=True,
            )
            if baseline_snapshot is None:
                raise AssertionError(
                    "sharded benchmark did not capture its clean baseline"
                )
            configured_observation = benchmark["children"][
                "configured-workers"
            ]
            canonical_aggregate_rss = int(
                configured_observation[
                    "maximum_conservative_aggregate_process_rss_bytes"
                ]
            )
            selection_evidence = report["protocol"][
                "configured_worker_selection"
            ]["evidence"]
            selection_evidence.update(
                {
                    "profile": f"sharded-demo-{generated.boundaries}",
                    "generated_boundaries": generated.boundaries,
                    "completed_audited_rounds": SHARDED_DEMO_ROUNDS,
                    "observed_training_cohort_rss_bytes": int(
                        configured_observation["rss"][
                            "maximum_cohort_sum_bytes"
                        ]
                    ),
                    "observed_maximum_conservative_aggregate_process_rss_bytes": (
                        canonical_aggregate_rss
                    ),
                    "selection_observed_maximum_rss_bytes": (
                        canonical_aggregate_rss
                    ),
                    "effective_rss_cap_bytes": int(
                        configured_observation["rss"]["cap_bytes"]
                    ),
                    "under_cap": (
                        canonical_aggregate_rss
                        <= int(
                            configured_observation["rss"]["cap_bytes"]
                        )
                    ),
                    "canonical_two_worker_acceptance_pending": False,
                }
            )
            interrupted_resume = _run_interrupted_resume_evidence(
                session,
                generated=generated,
                source=source,
                workers=configured_workers,
                baseline=baseline_snapshot,
            )
            fastest = benchmark["comparison"]["fastest_safe_topology"]
            overhead_workers = (
                1 if fastest == "one-worker" else configured_workers
            )
            overhead = _run_overhead_sequence(
                session,
                generated=generated,
                generation=generation,
                source=source,
                workers=overhead_workers,
            )
            report["checkpoint_overhead"] = overhead
            report["sharded_demo"] = {
                "selection_attempts": sharded_attempts,
                "generation": _compact_generation(generation),
                "rounds": SHARDED_DEMO_ROUNDS,
                "configured_checkpoint_spacing": (
                    SHARDED_DEMO_CHECKPOINT_SPACING
                ),
                "benchmark": benchmark,
                "canonical_interrupted_resume": interrupted_resume,
                "overhead_topology": {
                    "fastest_safe_topology": fastest,
                    "workers": overhead_workers,
                },
            }
            sharded_completed = True
        finally:
            if sharded_completed:
                session.cleanup(source)
                session.observe_hard_gates(
                    "sharded-demo:after-source-cleanup"
                )

        generated_scales, scale_attempts = _select_scale(
            session, configured_workers
        )
        scale_reports: list[dict[str, Any]] = []
        for generated_scale in generated_scales:
            scale_source = (
                session.root / f"{generated_scale.profile}-source.txt"
            )
            scale_config = _configuration(
                source=scale_source,
                run_dir=(
                    session.root / f"{generated_scale.profile}-benchmark"
                ),
                workers=configured_workers,
                rounds=SCALE_ROUNDS,
                checkpoint_every_rounds=SCALE_CHECKPOINT_SPACING,
                retained_artifact_cap_bytes=(
                    session.product_demo_retained_cap_bytes()
                ),
            )
            session.gate_before_generation(
                f"{generated_scale.profile}:before-generation",
                scale_config,
                generated_scale,
            )
            session.register(
                scale_source,
                "generated-scale-source",
                True,
                expected_absent=True,
            )
            scale_generation = generate_source(
                scale_source, generated_scale
            )
            session.bind(scale_source)
            session.observe_hard_gates(
                f"{generated_scale.profile}:after-generation"
            )
            scale_completed = False
            try:
                scale_benchmark, _ = _run_benchmark(
                    session,
                    label=generated_scale.profile,
                    generated=generated_scale,
                    source=scale_source,
                    workers=configured_workers,
                    rounds=SCALE_ROUNDS,
                    checkpoint_every_rounds=SCALE_CHECKPOINT_SPACING,
                )
                scale_reports.append(
                    {
                        "profile": generated_scale.profile,
                        "factor": generated_scale.boundaries
                        // generated_scales[0].boundaries,
                        "generation": _compact_generation(
                            scale_generation
                        ),
                        "benchmark": scale_benchmark,
                    }
                )
                scale_completed = True
            finally:
                if scale_completed:
                    session.cleanup(scale_source)
                    session.observe_hard_gates(
                        f"{generated_scale.profile}:after-source-cleanup"
                    )
        report["scale"] = {
            "selection_attempts": scale_attempts,
            "selected_base_boundaries": generated_scales[0].boundaries,
            "ratios": [
                item.boundaries // generated_scales[0].boundaries
                for item in generated_scales
            ],
            "profiles": scale_reports,
        }
        session.validate_implementation_unchanged()
        report["status"] = "completed"
    except FeasibilityBlocked as exc:
        report["status"] = "blocked"
        report["blocked_reason"] = str(exc)
    except BaseException as exc:
        report["status"] = "failed"
        report["failure"] = {
            "type": type(exc).__name__,
            "message": str(exc),
        }
        report["hard_gate_observations"] = session.gates
        session.publish_report(report)
        raise

    report["hard_gate_observations"] = session.gates
    session.observe_hard_gates("session:before-final-report")
    report["hard_gate_observations"] = session.gates
    if report["status"] == "completed":
        try:
            session.validate_implementation_unchanged()
            validate_completed_report(report)
            session.cleanup_empty_session_scratch()
            session.validate_implementation_unchanged()
        except BaseException as exc:
            report["status"] = "failed"
            report["failure"] = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            session.publish_report(report)
            raise
    session.publish_report(report)
    return report


def _nonnegative_report_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise AssertionError(f"{label} is not a nonnegative integer")
    return value


def _validate_disk_usage_observation(
    label: str,
    disk: Mapping[str, Any],
) -> None:
    try:
        baseline = disk["baseline"]
        final = disk["final"]
    except (KeyError, TypeError) as exc:
        raise AssertionError(f"{label} disk observation is incomplete") from exc
    for point_label, point in (("baseline", baseline), ("final", final)):
        if not isinstance(point, Mapping):
            raise AssertionError(
                f"{label} {point_label} disk observation is invalid"
            )
        retained = _nonnegative_report_int(
            point.get("retained_bytes"),
            f"{label} {point_label} retained disk",
        )
        temporary = _nonnegative_report_int(
            point.get("temporary_bytes"),
            f"{label} {point_label} temporary disk",
        )
        total = _nonnegative_report_int(
            point.get("total_bytes"),
            f"{label} {point_label} total disk",
        )
        if total != retained + temporary:
            raise AssertionError(
                f"{label} {point_label} disk accounting is inconsistent"
            )
    peak = _nonnegative_report_int(
        disk.get("peak_total_bytes"),
        f"{label} peak disk",
    )
    peak_retained = _nonnegative_report_int(
        disk.get("peak_retained_bytes"),
        f"{label} peak retained disk",
    )
    peak_temporary = _nonnegative_report_int(
        disk.get("peak_temporary_bytes"),
        f"{label} peak temporary disk",
    )
    samples = _nonnegative_report_int(
        disk.get("sample_count"),
        f"{label} disk sample count",
    )
    interval = disk.get("sampling_interval_seconds")
    if (
        disk.get("schema_version") != 1
        or samples == 0
        or isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or not math.isfinite(interval)
        or not 0 < interval <= 1.0
        or peak < max(baseline["total_bytes"], final["total_bytes"])
        or peak_retained < max(
            baseline["retained_bytes"],
            final["retained_bytes"],
        )
        or peak_temporary < max(
            baseline["temporary_bytes"],
            final["temporary_bytes"],
        )
        or peak > DEMO_SESSION_CAP_BYTES
        or disk.get("temporary_peak_is_sampled_not_exhaustive") is not True
    ):
        raise AssertionError(
            f"{label} disk evidence violates the hard cap or sampling contract"
        )


def _validate_active_data_buffers(
    label: str,
    active: Mapping[str, Any],
) -> None:
    limit = _nonnegative_report_int(
        active.get("active_data_limit_bytes"),
        f"{label} active-data limit",
    )
    peak = _nonnegative_report_int(
        active.get("peak_active_data_bytes"),
        f"{label} active-data peak",
    )
    reservations = active.get("reservations")
    worker = active.get("worker_transport")
    if (
        active.get("schema_version") != 2
        or limit == 0
        or peak > limit
        or not isinstance(reservations, Mapping)
        or not isinstance(worker, Mapping)
        or any(
            active.get(field) != 0
            for field in (
                "active_data_bytes",
                "queued_items",
                "queued_bytes",
                "spill_bytes",
                "worker_buffer_bytes",
                "active_tasks",
            )
        )
        or any(
            worker.get(field) != 0
            for field in (
                "active_data_bytes",
                "queued_items",
                "queued_bytes",
                "spill_bytes",
                "worker_buffer_bytes",
                "active_tasks",
            )
        )
    ):
        raise AssertionError(f"{label} active-data accounting is incomplete")
    reservation_fields = (
        "metric_reservoir_capacity_bytes",
        "score_table_cache_bytes",
        "shard_metadata_capacity_bytes",
        "transient_operation_limit_bytes",
    )
    reserved = sum(
        _nonnegative_report_int(
            reservations.get(field),
            f"{label} {field}",
        )
        for field in reservation_fields
    )
    transient = reservations["transient_operation_limit_bytes"]
    if (
        reserved != limit
        or reservations.get("active_data_limit_bytes") != limit
        or worker.get("active_data_limit_bytes") != transient
        or type(worker.get("peak_active_data_bytes")) is not int
        or not 0 <= worker["peak_active_data_bytes"] <= transient
    ):
        raise AssertionError(
            f"{label} active-data reservations do not close"
        )


def _validate_checkpoint_resource_preflight(
    label: str,
    checkpoint: Mapping[str, Any],
) -> None:
    checks = _nonnegative_report_int(
        checkpoint.get("check_count"),
        f"{label} checkpoint preflight count",
    )
    minimum_free = _nonnegative_report_int(
        checkpoint.get("minimum_observed_free_bytes"),
        f"{label} checkpoint minimum free disk",
    )
    maximum_peak = _nonnegative_report_int(
        checkpoint.get("maximum_predicted_peak_owned_bytes"),
        f"{label} checkpoint predicted peak",
    )
    if (
        checkpoint.get("schema_version") != 1
        or checkpoint.get("enabled") is not True
        or checkpoint.get("demo_session") is not True
        or checks == 0
        or minimum_free < DEMO_MINIMUM_FREE_BYTES
        or maximum_peak > DEMO_SESSION_CAP_BYTES
    ):
        raise AssertionError(
            f"{label} checkpoint resource-preflight evidence is incomplete"
        )


def _validate_benchmark_acceptance(
    label: str,
    benchmark: Mapping[str, Any],
    *,
    expected_implementation_digest: str,
) -> Mapping[str, Any]:
    children = benchmark["children"]
    if (
        set(children) != {"one-worker", "configured-workers"}
        or benchmark["implementation_source_tree_digest"]
        != expected_implementation_digest
        or children["one-worker"]["workers"] != 1
        or children["configured-workers"]["workers"]
        != DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        or benchmark["comparison"]["topologies_are_distinct"] is not True
    ):
        raise AssertionError(
            f"{label} is not one worker versus configured workers"
        )
    fastest = benchmark["comparison"]["fastest_safe_topology"]
    if fastest not in children:
        raise AssertionError(f"{label} has no safe selected topology")
    session_disk = benchmark.get("session_disk_usage")
    if not isinstance(session_disk, Mapping):
        raise AssertionError(f"{label} lacks session-wide disk evidence")
    _validate_disk_usage_observation(
        f"{label} session",
        session_disk,
    )
    root_estimator = benchmark.get(
        "root_resource_estimator_prediction_vs_observation"
    )
    root_observation = (
        root_estimator.get("observation")
        if isinstance(root_estimator, Mapping)
        else None
    )
    if (
        not isinstance(root_estimator, Mapping)
        or root_estimator.get("status") != "observed"
        or not isinstance(root_observation, Mapping)
        or root_observation.get("peak_owned_bytes")
        != session_disk["peak_total_bytes"]
    ):
        raise AssertionError(
            f"{label} lacks its root estimator observation"
        )
    retained_models = benchmark.get("retained_models")
    if (
        not isinstance(retained_models, Mapping)
        or set(retained_models) != set(children)
    ):
        raise AssertionError(
            f"{label} lacks retained model identities"
        )
    for child_name, child in children.items():
        if (
            child.get("implementation_source_tree_digest")
            != expected_implementation_digest
        ):
            raise AssertionError(
                f"{label} {child_name} implementation digest differs"
            )
        rss = child["rss"]
        cap = _nonnegative_report_int(
            rss["cap_bytes"],
            f"{label} {child_name} RSS cap",
        )
        training_maximum = _nonnegative_report_int(
            rss["maximum_cohort_sum_bytes"],
            f"{label} {child_name} RSS maximum",
        )
        training_aggregate = _nonnegative_report_int(
            child[
                "conservative_benchmark_root_plus_training_cohort_rss_bytes"
            ],
            f"{label} {child_name} training aggregate RSS",
        )
        registered_aggregate = _nonnegative_report_int(
            child["registered_process_cohort_rss_bytes"],
            f"{label} {child_name} registered-process RSS",
        )
        maximum_aggregate = _nonnegative_report_int(
            child[
                "maximum_conservative_aggregate_process_rss_bytes"
            ],
            f"{label} {child_name} maximum aggregate RSS",
        )
        if (
            cap == 0
            or rss["complete"] is not True
            or rss["cadence_observed"] is not True
            or rss["cap_observed"] is not True
            or rss["violations"] != []
            or training_maximum > cap
            or training_aggregate < training_maximum
            or maximum_aggregate
            != max(training_aggregate, registered_aggregate)
            or maximum_aggregate > cap
        ):
            raise AssertionError(
                f"{label} {child_name} lacks complete under-cap RSS evidence"
            )
        active = child.get("active_data_buffers")
        if not isinstance(active, Mapping):
            raise AssertionError(
                f"{label} {child_name} lacks active-data evidence"
            )
        _validate_active_data_buffers(
            f"{label} {child_name}",
            active,
        )
        checkpoint_preflight = child.get(
            "checkpoint_resource_preflight"
        )
        if not isinstance(checkpoint_preflight, Mapping):
            raise AssertionError(
                f"{label} {child_name} lacks checkpoint preflight evidence"
            )
        _validate_checkpoint_resource_preflight(
            f"{label} {child_name}",
            checkpoint_preflight,
        )
        disk = child["disk_usage"]
        peak = _nonnegative_report_int(
            disk["peak_total_bytes"],
            f"{label} {child_name} disk peak",
        )
        baseline = _nonnegative_report_int(
            disk["baseline"]["total_bytes"],
            f"{label} {child_name} baseline disk",
        )
        retained = _nonnegative_report_int(
            disk["final"]["retained_bytes"],
            f"{label} {child_name} retained disk",
        )
        temporary = _nonnegative_report_int(
            disk["final"]["temporary_bytes"],
            f"{label} {child_name} temporary disk",
        )
        final_total = _nonnegative_report_int(
            disk["final"]["total_bytes"],
            f"{label} {child_name} final disk",
        )
        if (
            final_total != retained + temporary
            or peak < max(baseline, final_total)
            or peak > DEMO_SESSION_CAP_BYTES
        ):
            raise AssertionError(
                f"{label} {child_name} disk evidence violates the hard cap"
            )
        _validate_disk_usage_observation(
            f"{label} {child_name}",
            disk,
        )
        estimator = child[
            "resource_estimator_prediction_vs_observation"
        ]
        if estimator["status"] != "observed":
            raise AssertionError(
                f"{label} {child_name} lacks estimator observation"
            )
        if set(child["projections"]) != {"10000", "100000"}:
            raise AssertionError(
                f"{label} {child_name} lacks required projections"
            )
        model = retained_models[child_name]
        if not isinstance(model, Mapping):
            raise AssertionError(
                f"{label} {child_name} retained model is invalid"
            )
        _validate_retained_model_identity(
            model,
            expected_path=(
                f"reports/models/{label}-{child_name}.json"
            ),
            description=f"{label} {child_name}",
        )
    return children["configured-workers"]


def _validate_selection_attempts(
    label: str,
    attempts: Any,
    *,
    selected_key: str,
    selected_value: int,
) -> int:
    if not isinstance(attempts, list) or not attempts:
        raise AssertionError(f"{label} has no selection evidence")
    accepted = [
        index
        for index, attempt in enumerate(attempts)
        if attempt.get("accepted") is True
    ]
    if accepted != [len(attempts) - 1]:
        raise AssertionError(
            f"{label} did not stop at its first accepted candidate"
        )
    if attempts[-1].get(selected_key) != selected_value:
        raise AssertionError(
            f"{label} accepted candidate differs from selected workload"
        )
    for attempt in attempts[:-1]:
        if (
            attempt.get("accepted") is not False
            or not isinstance(attempt.get("reason"), str)
            or not attempt["reason"]
        ):
            raise AssertionError(
                f"{label} rejected candidate lacks a hard-gate reason"
            )
    return len(attempts) - 1


def _validate_interrupted_resume(
    sharded: Mapping[str, Any],
) -> None:
    evidence = sharded["canonical_interrupted_resume"]
    rounds = sharded["rounds"]
    spacing = sharded["configured_checkpoint_spacing"]
    expected_generation = math.ceil(rounds / spacing)
    termination = evidence["termination"]
    requested = termination[
        "checkpoint_generation_at_termination_request"
    ]
    durable = termination[
        "durable_checkpoint_generation_after_termination"
    ]
    returncode = termination["returncode"]
    if (
        evidence["accepted"] is not True
        or evidence["terminated_mid_run"] is not True
        or evidence["workers"] != DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        or evidence["rounds"] != rounds
        or evidence["checkpoint_spacing"] != spacing
        or evidence["expected_final_checkpoint_generation"]
        != expected_generation
        or evidence["baseline_source"]
        != "sharded-demo benchmark configured-workers child"
        or termination["termination_requested"] is not True
        or termination["public_subcommand"] != "train"
        or type(requested) is not int
        or not 0 < requested < expected_generation
        or type(durable) is not int
        or not 0 < durable < expected_generation
        or durable < requested
        or type(returncode) is not int
        or returncode == 0
        or termination["expected_final_checkpoint_generation"]
        != expected_generation
    ):
        raise AssertionError(
            "canonical workload lacks a deliberate mid-run termination"
        )
    for command_name in ("resume", "verify"):
        command = evidence[f"{command_name}_public_command"]
        if (
            type(command.get("returncode")) is not int
            or command["returncode"] != 0
            or command.get("public_subcommand") != command_name
        ):
            raise AssertionError(
                f"canonical public {command_name} did not succeed"
            )
    equality = evidence["equality"]
    if (
        set(equality)
        != {
            "logical_frames_bytes_equal",
            "final_checkpoint_weight_sha256_equal",
            "model_json_bytes_equal",
        }
        or not all(value is True for value in equality.values())
    ):
        raise AssertionError(
            "canonical resumed artifacts are not byte-identical"
        )
    baseline = evidence["baseline"]
    resumed = evidence["resumed"]
    for identity in ("logical_frames", "model_json"):
        if baseline[identity] != resumed[identity]:
            raise AssertionError(
                f"canonical resumed {identity} identity differs"
            )
    baseline_checkpoint = baseline["final_checkpoint"]
    resumed_checkpoint = resumed["final_checkpoint"]
    baseline_weights = baseline_checkpoint["weight_sha256"]
    resumed_weights = resumed_checkpoint["weight_sha256"]
    if (
        not isinstance(baseline_weights, list)
        or not baseline_weights
        or baseline_weights != resumed_weights
        or baseline_checkpoint["generation"] != expected_generation
        or resumed_checkpoint["generation"] != expected_generation
        or baseline_checkpoint["last_completed_round"] != rounds
        or resumed_checkpoint["last_completed_round"] != rounds
    ):
        raise AssertionError(
            "canonical resumed final checkpoint identity differs"
        )
    retained_model = sharded["benchmark"]["retained_models"][
        "configured-workers"
    ]
    if (
        baseline["model_json"]["sha256"] != retained_model["sha256"]
        or baseline["model_json"]["size_bytes"]
        != retained_model["size_bytes"]
    ):
        raise AssertionError(
            "canonical baseline is not the clean benchmark child"
        )


def _validate_hard_gates(
    report: Mapping[str, Any],
    *,
    rejected_selection_attempts: int,
) -> None:
    protocol = report["protocol"]
    test_control_accounting = protocol.get("pytest_test_control_accounting")
    if (
        protocol["session_owned_cap_bytes"] != DEMO_SESSION_CAP_BYTES
        or protocol["minimum_free_bytes"] != DEMO_MINIMUM_FREE_BYTES
        or protocol.get("future_cache_temp_growth_allowance_bytes")
        != DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES
        or not isinstance(test_control_accounting, Mapping)
        or test_control_accounting.get("schema_version") != 1
        or test_control_accounting.get(
            "included_in_every_hard_gate"
        )
        is not True
        or test_control_accounting.get("root_kind")
        != "pytest_test_control"
        or not isinstance(
            test_control_accounting.get("root_name"),
            str,
        )
        or not test_control_accounting["root_name"].startswith(
            _TEST_CONTROL_PREFIX
        )
        or test_control_accounting.get(
            "manual_command_caches_remain_inside_manual_session"
        )
        is not True
        or test_control_accounting.get(
            "public_checkpoint_cap_reserves_test_control_bytes"
        )
        is not True
    ):
        raise AssertionError("manual hard disk thresholds changed")
    observations = report["hard_gate_observations"]
    if not isinstance(observations, list) or not observations:
        raise AssertionError("manual report has no hard-gate observations")
    rejected = 0
    for gate in observations:
        label = gate.get("label")
        accepted = gate.get("accepted")
        if not isinstance(label, str) or type(accepted) is not bool:
            raise AssertionError("hard-gate observation is malformed")
        owned = _nonnegative_report_int(
            gate.get("observed_owned_bytes"),
            f"{label} observed ownership",
        )
        breakdown = gate.get("observed_owned_byte_breakdown")
        if not isinstance(breakdown, Mapping):
            raise AssertionError(
                f"{label} lacks its complete owned-byte breakdown"
            )
        manual_session_bytes = _nonnegative_report_int(
            breakdown.get("manual_session_bytes"),
            f"{label} manual-session ownership",
        )
        test_control_bytes = _nonnegative_report_int(
            breakdown.get("pytest_test_control_bytes"),
            f"{label} pytest-control ownership",
        )
        total_bytes = _nonnegative_report_int(
            breakdown.get("total_bytes"),
            f"{label} total ownership",
        )
        if (
            set(breakdown)
            != {
                "manual_session_bytes",
                "pytest_test_control_bytes",
                "total_bytes",
            }
            or total_bytes != manual_session_bytes + test_control_bytes
            or owned != total_bytes
        ):
            raise AssertionError(
                f"{label} owned-byte accounting is inconsistent"
            )
        free = _nonnegative_report_int(
            gate.get("free_bytes"),
            f"{label} free disk",
        )
        if (
            owned > DEMO_SESSION_CAP_BYTES
            or free < DEMO_MINIMUM_FREE_BYTES
        ):
            raise AssertionError(
                f"{label} observed a hard disk-gate violation"
            )
        predicted_peak = gate.get("predicted_peak_owned_bytes")
        is_preflight = label.endswith(
            (
                ":before-generation",
                ":selection-preflight",
                ":before-benchmark",
                ":before-training",
                ":before-interrupted-train",
                ":before-resume",
            )
        )
        if accepted and is_preflight and predicted_peak is None:
            raise AssertionError(
                f"{label} lacks its accepted disk prediction"
            )
        if is_preflight:
            future_owned = _nonnegative_report_int(
                gate.get("future_owned_bytes"),
                f"{label} future ownership",
            )
            allowance = _nonnegative_report_int(
                gate.get(
                    "future_cache_temp_growth_allowance_bytes"
                ),
                f"{label} future cache/temp allowance",
            )
            if allowance != DEMO_FUTURE_CACHE_TEMP_GROWTH_BYTES:
                raise AssertionError(
                    f"{label} future cache/temp allowance changed"
                )
            predicted_growth = gate.get("predicted_growth_bytes")
            if accepted and (
                _nonnegative_report_int(
                    predicted_growth,
                    f"{label} predicted growth",
                )
                < future_owned + allowance
            ):
                raise AssertionError(
                    f"{label} predicted growth omits future owned bytes"
                )
        if accepted and predicted_peak is not None:
            if (
                _nonnegative_report_int(
                    predicted_peak,
                    f"{label} predicted ownership",
                )
                > DEMO_SESSION_CAP_BYTES
            ):
                raise AssertionError(
                    f"{label} accepted an over-cap prediction"
                )
        if not accepted:
            rejected += 1
            reason = gate.get("reason")
            is_selection = (
                label.endswith(":selection-preflight")
                or (
                    label.startswith("sharded-demo-")
                    and label.endswith(":before-generation")
                )
            )
            if (
                not is_selection
                or not isinstance(reason, str)
                or not reason
            ):
                raise AssertionError(
                    f"{label} is a nonselection hard-gate failure"
                )
    if rejected != rejected_selection_attempts:
        raise AssertionError(
            "selection attempts and rejected hard gates disagree"
        )
    final_gate = observations[-1]
    if (
        final_gate.get("label") != "session:before-final-report"
        or final_gate.get("accepted") is not True
    ):
        raise AssertionError("final hard disk gate did not pass")


def validate_completed_report(report: Mapping[str, Any]) -> None:
    """Require complete recovery, RSS, disk, and selection evidence."""

    if report["status"] != "completed":
        raise AssertionError("manual feasibility report did not complete")
    expected_implementation = implementation_inventory(PROJECT_ROOT)
    if report.get("implementation_inventory") != expected_implementation:
        raise AssertionError(
            "manual report implementation inventory differs from current source"
        )
    implementation_digest = expected_implementation["source_tree_digest"]
    if report.get("implementation_binding") != {
        "schema_version": 1,
        "source_tree_digest": implementation_digest,
        "every_public_run_manifest_required_to_match": True,
        "rechecked_unchanged_before_completion": True,
    }:
        raise AssertionError("manual report implementation binding is invalid")
    protocol = report["protocol"]
    if protocol["canonical_interrupted_resume_required"] is not True:
        raise AssertionError("canonical interrupted/resume evidence is optional")
    topology = protocol["configured_worker_selection"]
    evidence = topology["evidence"]
    if (
        topology["selection_rule"]
        != (
            "canonical_two_worker_candidate_requiring_"
            "current_session_evidence"
        )
        or topology["selected_workers"]
        != DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        or type(topology["available_logical_cpus"]) is not int
        or topology["available_logical_cpus"]
        < DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        or evidence["candidate_workers"]
        != DEMONSTRATED_SAFE_CONFIGURED_WORKERS
        or evidence["under_cap"] is not True
        or evidence["canonical_two_worker_acceptance_pending"] is not False
        or evidence["completed_audited_rounds"] != SHARDED_DEMO_ROUNDS
    ):
        raise AssertionError(
            "configured worker topology lacks final safe-selection evidence"
        )
    selection_maximum = _nonnegative_report_int(
        evidence["selection_observed_maximum_rss_bytes"],
        "selection RSS maximum",
    )
    selection_cap = _nonnegative_report_int(
        evidence["effective_rss_cap_bytes"],
        "selection RSS cap",
    )
    if selection_cap == 0 or selection_maximum > selection_cap:
        raise AssertionError("selected topology exceeded its RSS cap")

    sharded = report["sharded_demo"]
    selected_boundaries = sharded["generation"]["generated_boundaries"]
    rejected_selections = _validate_selection_attempts(
        "sharded-demo",
        sharded["selection_attempts"],
        selected_key="boundaries",
        selected_value=selected_boundaries,
    )
    if (
        sharded["rounds"] != SHARDED_DEMO_ROUNDS
        or sharded["configured_checkpoint_spacing"]
        != SHARDED_DEMO_CHECKPOINT_SPACING
        or evidence["generated_boundaries"] != selected_boundaries
    ):
        raise AssertionError("selected sharded-demo workload changed")
    configured_child = _validate_benchmark_acceptance(
        "sharded-demo",
        sharded["benchmark"],
        expected_implementation_digest=implementation_digest,
    )
    if (
        evidence["observed_training_cohort_rss_bytes"]
        != configured_child["rss"]["maximum_cohort_sum_bytes"]
        or evidence[
            "observed_maximum_conservative_aggregate_process_rss_bytes"
        ]
        != configured_child[
            "maximum_conservative_aggregate_process_rss_bytes"
        ]
        or evidence["effective_rss_cap_bytes"]
        != configured_child["rss"]["cap_bytes"]
        or evidence["selection_observed_maximum_rss_bytes"]
        != max(
            evidence["observed_training_cohort_rss_bytes"],
            evidence[
                "observed_maximum_conservative_aggregate_process_rss_bytes"
            ],
        )
    ):
        raise AssertionError(
            "selected topology evidence differs from canonical benchmark"
        )
    _validate_interrupted_resume(sharded)
    if (
        sharded["canonical_interrupted_resume"].get(
            "implementation_source_tree_digest"
        )
        != implementation_digest
    ):
        raise AssertionError(
            "canonical interrupted/resume implementation digest differs"
        )

    scale = report["scale"]
    if scale["ratios"] != [1, 4, 8]:
        raise AssertionError("scale profiles did not preserve 1:4:8")
    base = scale["selected_base_boundaries"]
    if type(base) is not int or base < 3_125:
        raise AssertionError("scale base fell below 3,125")
    rejected_selections += _validate_selection_attempts(
        "scale",
        scale["selection_attempts"],
        selected_key="base_boundaries",
        selected_value=base,
    )
    profiles = scale["profiles"]
    if (
        not isinstance(profiles, list)
        or len(profiles) != 3
        or [profile["factor"] for profile in profiles] != [1, 4, 8]
    ):
        raise AssertionError("scale profile evidence is incomplete")
    for profile in profiles:
        factor = profile["factor"]
        if profile["generation"]["generated_boundaries"] != base * factor:
            raise AssertionError("scale generation differs from selection")
        _validate_benchmark_acceptance(
            f"scale-{factor}x",
            profile["benchmark"],
            expected_implementation_digest=implementation_digest,
        )

    overhead = report["checkpoint_overhead"]
    if overhead["status"] not in {"pass", "fail"}:
        raise AssertionError("checkpoint overhead was not actually measured")
    if len(overhead["runs"]) < 4 or len(overhead["runs"]) % 2:
        raise AssertionError("checkpoint overhead lacks repeated runs")
    measured = overhead["measured_overhead_fraction"]
    if (
        isinstance(measured, bool)
        or not isinstance(measured, (int, float))
        or not math.isfinite(measured)
    ):
        raise AssertionError("checkpoint overhead result is nonfinite")
    overhead_models = overhead.get("retained_models")
    if (
        not isinstance(overhead_models, list)
        or len(overhead_models) != len(overhead["runs"])
    ):
        raise AssertionError(
            "checkpoint overhead lacks retained model identities"
        )
    observed_paths: set[str] = set()
    for index, (run, model) in enumerate(
        zip(overhead["runs"], overhead_models, strict=True)
    ):
        policy = run.get("checkpoint_policy")
        expected_path = (
            "reports/models/"
            f"checkpoint-overhead-{index + 1:02d}-{policy}.json"
        )
        if (
            run.get("sequence_index") != index
            or run.get("implementation_source_tree_digest")
            != implementation_digest
            or not isinstance(model, Mapping)
            or set(model)
            != {
                "sequence_index",
                "checkpoint_policy",
                "relative_path",
                "size_bytes",
                "sha256",
            }
            or model.get("sequence_index") != index
            or model.get("checkpoint_policy") != policy
            or model.get("relative_path") != expected_path
            or type(model.get("size_bytes")) is not int
            or not 0 < model["size_bytes"] <= _RETAINED_MODEL_MAX_BYTES
            or not isinstance(model.get("sha256"), str)
            or len(model["sha256"]) != 64
            or any(
                character not in "0123456789abcdef"
                for character in model["sha256"]
            )
            or expected_path in observed_paths
        ):
            raise AssertionError(
                "checkpoint overhead retained model identity is invalid"
            )
        observed_paths.add(expected_path)
    _validate_hard_gates(
        report,
        rejected_selection_attempts=rejected_selections,
    )
