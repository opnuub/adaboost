"""Spawned worker management with authenticated recovery endpoints."""

from __future__ import annotations

import hashlib
import hmac
import json
import multiprocessing
import os
import queue
import re
import secrets
import select
import socket
import stat
import struct
import threading
import time
import traceback
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from typing import Any, Callable, Iterable

from .fsutil import (
    open_anchored_directory,
    open_or_create_anchored_directory,
    rename_noreplace,
    rename_noreplace_at,
    verify_anchored_directory,
    verify_named_object,
    write_all,
)
from .runtime import close_imported_runtimes
from .telemetry import ProcessSampler


REGISTRY_SCHEMA = 5
RECOVERY_TIMEOUT_SECONDS = 10.0
NORMAL_SHUTDOWN_TIMEOUT_SECONDS = 60.0
_CWD_SOCKET_LOCK = threading.Lock()
_QUEUE_SCHEMA = 1
_QUEUE_FRAME_TERMINATOR = b"\n"
_BUDGET_LOCK_TIMEOUT_SECONDS = 1.0
_BUDGET_CAPACITY_POLL_SECONDS = 0.01
_WORKER_FEEDER_JOIN_TIMEOUT_SECONDS = 2.0
_SPILL_TOKEN = re.compile(r"^[0-9a-f]{32}$")
_GENERATION_NONCE = re.compile(r"^[0-9a-f]{16,128}$")
_SECRET_HEX = re.compile(r"^[0-9a-f]{64}$")
_SOCKET_NAME = re.compile(r"^w(0|[1-9][0-9]*)\.sock$")
WORKER_REGISTRY_NAME = "worker-registry.json"
_REGISTRY_NAME = WORKER_REGISTRY_NAME
WORKER_STARTING_MARKER_NAME = "worker-starting.json"
_STARTING_MARKER_NAME = WORKER_STARTING_MARKER_NAME
_STARTING_MARKER_SCHEMA = 1
_STARTING_STATE = "starting"
_REGISTRY_RECOVERABLE = "recoverable"
_REGISTRY_MANUAL_REFUSAL = "manual_cleanup_required"
_REGISTRY_INCOMPLETE_AUTHORITY = "incomplete_endpoint_authority"
_MAX_REGISTRY_BYTES = 64 * 1024
_EXIT_TOMBSTONE_SCHEMA = 1
_MAX_EXIT_TOMBSTONE_BYTES = 4096
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class QueueCapacityUnavailable(RuntimeError):
    """A nonblocking queue publication could not reserve its hard budget."""


_CleanupFailures = list[tuple[str, BaseException]]


def _attempt_cleanup(
    failures: _CleanupFailures,
    label: str,
    action: Callable[[], Any],
) -> None:
    """Run one cleanup action without preventing later cleanup actions."""

    try:
        action()
    except BaseException as exc:
        failures.append((label, exc))


def _raise_cleanup_failures(
    primary_error: BaseException | None,
    failures: _CleanupFailures,
) -> None:
    """Surface cleanup failures without replacing an active primary error."""

    if not failures:
        return
    if primary_error is not None:
        for label, error in failures:
            primary_error.add_note(
                f"{label} also failed: {type(error).__name__}: {error}"
            )
        return
    first_label, first_error = failures[0]
    first_error.add_note(f"cleanup step: {first_label}")
    for label, error in failures[1:]:
        first_error.add_note(
            f"{label} also failed: {type(error).__name__}: {error}"
        )
    raise first_error


def _compact_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def _queue_transport_bytes(frame: bytes) -> int:
    """Return the bytes put on the multiprocessing connection.

    ``multiprocessing.Queue`` pickles even an already encoded byte string, and
    ``Connection.send_bytes`` adds a four-byte length header for ordinary
    messages (or a conservative twelve-byte header for giant messages).
    Counting only the JSON payload would therefore understate real queue
    occupancy.
    """

    pickled_size = len(ForkingPickler.dumps(frame))
    return pickled_size + (12 if pickled_size > 0x7FFF_FFFF else 4)


class _SharedQueueBudget:
    """One aggregate queue and spill budget shared by every process."""

    def __init__(
        self,
        context: multiprocessing.context.BaseContext,
        *,
        workers: int,
        queue_capacity_items: int,
        queue_capacity_bytes: int,
        active_data_buffer_bytes: int,
    ) -> None:
        if active_data_buffer_bytes < queue_capacity_bytes:
            raise ValueError(
                "active_data_buffer_bytes must cover queue_capacity_bytes"
            )
        self.workers = workers
        self.queue_capacity_items = queue_capacity_items
        self.queue_capacity_bytes = queue_capacity_bytes
        self.active_data_buffer_bytes = active_data_buffer_bytes
        # Referenced spill bytes are scratch/active-data allocations.  The
        # queue byte limit is a conservative upper bound already known to be
        # no larger than active_data_buffer_bytes.
        self.spill_capacity_bytes = queue_capacity_bytes
        # A multiprocessing.Condition can be orphaned permanently if a worker
        # is killed while holding its lock, and its waiter counters are not
        # crash-robust either.  Use a plain cross-process lock only for tiny
        # counter transactions, always with a hard acquisition bound.  Capacity
        # waiters poll outside the lock and remain cancellable.
        self.lock = context.Lock()
        self.queued_items = context.RawValue("Q", 0)
        self.queued_bytes = context.RawValue("Q", 0)
        self.spill_bytes = context.RawValue("Q", 0)
        self.worker_buffer_bytes = context.RawValue("Q", 0)
        self.peak_active_data_bytes = context.RawValue("Q", 0)
        self.active_tasks = context.RawValue("Q", 0)

    def _active_total(self) -> int:
        return (
            int(self.queued_bytes.value)
            + int(self.spill_bytes.value)
            + int(self.worker_buffer_bytes.value)
        )

    def _record_peak(self) -> None:
        total = self._active_total()
        if total > int(self.peak_active_data_bytes.value):
            self.peak_active_data_bytes.value = total

    def _acquire(self, *, deadline: float | None = None) -> None:
        timeout_seconds = _BUDGET_LOCK_TIMEOUT_SECONDS
        if deadline is not None:
            timeout_seconds = min(
                timeout_seconds,
                max(0.0, deadline - time.monotonic()),
            )
        if not self.lock.acquire(timeout=timeout_seconds):
            raise RuntimeError(
                "shared queue budget lock is unavailable; a process may have "
                "exited during an accounting transaction"
            )

    def _reserve(
        self,
        *,
        counter: Any,
        amount: int,
        limit: int,
        cancelled: Callable[[], bool],
        wait: bool,
    ) -> bool:
        if amount <= 0:
            raise ValueError("budget reservation must be positive")
        if amount > limit:
            raise ValueError(
                f"serialized message allocation {amount} exceeds capacity {limit}"
            )
        while True:
            if cancelled():
                return False
            self._acquire()
            try:
                capacity_available = (
                    int(counter.value) + amount <= limit
                    and self._active_total() + amount
                    <= self.active_data_buffer_bytes
                )
                if capacity_available:
                    counter.value = int(counter.value) + amount
                    self._record_peak()
                    return True
            finally:
                self.lock.release()
            if not wait:
                return False
            time.sleep(_BUDGET_CAPACITY_POLL_SECONDS)

    def reserve_spill(
        self,
        amount: int,
        cancelled: Callable[[], bool],
        *,
        wait: bool = True,
    ) -> bool:
        return self._reserve(
            counter=self.spill_bytes,
            amount=amount,
            limit=self.spill_capacity_bytes,
            cancelled=cancelled,
            wait=wait,
        )

    def release_spill(
        self,
        amount: int,
        *,
        deadline: float | None = None,
    ) -> None:
        self._acquire(deadline=deadline)
        try:
            current = int(self.spill_bytes.value)
            if amount <= 0 or amount > current:
                raise RuntimeError("spill byte accounting underflow")
            self.spill_bytes.value = current - amount
        finally:
            self.lock.release()

    def reserve_queue(
        self,
        amount: int,
        cancelled: Callable[[], bool],
        *,
        wait: bool = True,
    ) -> bool:
        if amount <= 0:
            raise ValueError("queue reservation must be positive")
        if amount > self.queue_capacity_bytes:
            raise ValueError(
                "serialized queue frame exceeds queue_capacity_bytes: "
                f"{amount} > {self.queue_capacity_bytes}"
            )
        while True:
            if cancelled():
                return False
            self._acquire()
            try:
                capacity_available = (
                    int(self.queued_items.value)
                    < self.queue_capacity_items
                    and int(self.queued_bytes.value) + amount
                    <= self.queue_capacity_bytes
                    and self._active_total() + amount
                    <= self.active_data_buffer_bytes
                )
                if capacity_available:
                    self.queued_items.value = (
                        int(self.queued_items.value) + 1
                    )
                    self.queued_bytes.value = (
                        int(self.queued_bytes.value) + amount
                    )
                    self._record_peak()
                    return True
            finally:
                self.lock.release()
            if not wait:
                return False
            time.sleep(_BUDGET_CAPACITY_POLL_SECONDS)

    def release_queue(
        self,
        amount: int,
        *,
        deadline: float | None = None,
    ) -> None:
        self._acquire(deadline=deadline)
        try:
            items = int(self.queued_items.value)
            queued_bytes = int(self.queued_bytes.value)
            if items <= 0 or amount <= 0 or amount > queued_bytes:
                raise RuntimeError("queue occupancy accounting underflow")
            self.queued_items.value = items - 1
            self.queued_bytes.value = queued_bytes - amount
        finally:
            self.lock.release()

    def reserve_worker_buffer(
        self,
        amount: int,
        cancelled: Callable[[], bool],
    ) -> bool:
        return self._reserve(
            counter=self.worker_buffer_bytes,
            amount=amount,
            limit=self.active_data_buffer_bytes,
            cancelled=cancelled,
            wait=True,
        )

    def release_worker_buffer(
        self,
        amount: int,
        *,
        deadline: float | None = None,
    ) -> None:
        self._acquire(deadline=deadline)
        try:
            current = int(self.worker_buffer_bytes.value)
            if amount <= 0 or amount > current:
                raise RuntimeError("worker-buffer accounting underflow")
            self.worker_buffer_bytes.value = current - amount
        finally:
            self.lock.release()

    def begin_task(self, *, deadline: float | None = None) -> None:
        self._acquire(deadline=deadline)
        try:
            active = int(self.active_tasks.value)
            if active >= self.workers:
                raise RuntimeError("active worker task bound was exceeded")
            self.active_tasks.value = active + 1
        finally:
            self.lock.release()

    def end_task(self, *, deadline: float | None = None) -> None:
        self._acquire(deadline=deadline)
        try:
            active = int(self.active_tasks.value)
            if active <= 0:
                raise RuntimeError("active task accounting underflow")
            self.active_tasks.value = active - 1
        finally:
            self.lock.release()

    def snapshot(
        self,
        *,
        deadline: float | None = None,
    ) -> dict[str, int]:
        self._acquire(deadline=deadline)
        try:
            return {
                "queued_items": int(self.queued_items.value),
                "queued_bytes": int(self.queued_bytes.value),
                "spill_bytes": int(self.spill_bytes.value),
                "worker_buffer_bytes": int(self.worker_buffer_bytes.value),
                "active_data_bytes": self._active_total(),
                "peak_active_data_bytes": int(
                    self.peak_active_data_bytes.value
                ),
                "active_data_limit_bytes": self.active_data_buffer_bytes,
                "active_tasks": int(self.active_tasks.value),
            }
        finally:
            self.lock.release()


def _object_identity(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _validated_expected_scratch_identity(
    value: object,
) -> tuple[int, int]:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or type(value[0]) is not int
        or value[0] < 0
        or type(value[1]) is not int
        or value[1] <= 0
    ):
        raise ValueError(
            "expected_scratch_identity must be a (device, inode) integer tuple"
        )
    return int(value[0]), int(value[1])


def _same_object(left: os.stat_result, right: os.stat_result) -> bool:
    return _object_identity(left) == _object_identity(right)


def _validate_scratch_fd(
    directory_fd: int,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> os.stat_result:
    info = os.fstat(directory_fd)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise RuntimeError(
            "worker scratch root has unsafe identity or permissions"
        )
    if (
        expected_identity is not None
        and _object_identity(info) != expected_identity
    ):
        raise RuntimeError("worker scratch root identity changed")
    return info


def _verify_scratch_directory(
    run_scratch: Path,
    directory_fd: int,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> None:
    _validate_scratch_fd(
        directory_fd,
        expected_identity=expected_identity,
    )
    verify_anchored_directory(
        run_scratch,
        directory_fd,
        description="worker scratch root",
    )


def _open_scratch_directory(
    run_scratch: Path,
    *,
    expected_identity: tuple[int, int] | None = None,
) -> int:
    directory_fd = open_anchored_directory(run_scratch)
    try:
        _verify_scratch_directory(
            run_scratch,
            directory_fd,
            expected_identity=expected_identity,
        )
        result = directory_fd
        directory_fd = -1
        return result
    finally:
        if directory_fd >= 0:
            os.close(directory_fd)


def _unlink_opened_object_at(
    directory_fd: int,
    name: str,
    opened_fd: int,
    *,
    description: str,
    missing_ok: bool = False,
) -> bool:
    return _quarantine_and_unlink_at(
        directory_fd,
        name,
        expected=os.fstat(opened_fd),
        description=description,
        missing_ok=missing_ok,
    )


def _restore_quarantined_entry(
    directory_fd: int,
    quarantine_name: str,
    original_name: str,
    *,
    description: str,
) -> None:
    try:
        rename_noreplace_at(
            directory_fd,
            quarantine_name,
            original_name,
        )
    except BaseException as exc:
        raise RuntimeError(
            f"{description} changed before deletion; the moved entry was "
            f"preserved as {quarantine_name}"
        ) from exc
    os.fsync(directory_fd)


def _quarantine_and_unlink_at(
    directory_fd: int,
    name: str,
    *,
    expected: os.stat_result,
    description: str,
    missing_ok: bool,
    require_socket: bool = False,
) -> bool:
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\x00" in name
    ):
        raise RuntimeError(f"{description} deletion name is unsafe")
    quarantine_name: str | None = None
    for _ in range(16):
        candidate = f".worker-delete-{secrets.token_hex(32)}"
        try:
            rename_noreplace_at(directory_fd, name, candidate)
        except FileNotFoundError:
            if missing_ok:
                return False
            raise
        except FileExistsError:
            continue
        quarantine_name = candidate
        break
    if quarantine_name is None:
        raise RuntimeError(
            f"cannot reserve a private quarantine for {description}"
        )
    try:
        moved = os.stat(
            quarantine_name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except BaseException as exc:
        raise RuntimeError(
            f"cannot inspect quarantined {description}; the entry was preserved "
            f"as {quarantine_name}"
        ) from exc
    moved_is_safe_socket = (
        stat.S_ISSOCK(moved.st_mode)
        and moved.st_uid == os.getuid()
        and moved.st_nlink == 1
        and stat.S_IMODE(moved.st_mode) == 0o600
    )
    if (
        stat.S_ISLNK(moved.st_mode)
        or not _same_object(moved, expected)
        or (require_socket and not moved_is_safe_socket)
    ):
        _restore_quarantined_entry(
            directory_fd,
            quarantine_name,
            name,
            description=description,
        )
        raise RuntimeError(f"{description} changed before deletion")
    try:
        os.unlink(quarantine_name, dir_fd=directory_fd)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"quarantined {description} disappeared before deletion"
        ) from exc
    os.fsync(directory_fd)
    try:
        os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        pass
    else:
        raise RuntimeError(
            f"{description} replacement appeared during deletion"
        )
    return True


def _write_spill(
    *,
    logical_frame: bytes,
    direction: str,
    run_scratch: Path,
    generation_nonce: str,
    budget: _SharedQueueBudget,
    cancelled: Callable[[], bool],
    wait_for_capacity: bool,
    scratch_identity: tuple[int, int] | None = None,
) -> dict[str, Any]:
    if direction not in {"task", "result"}:
        raise ValueError("invalid queue spill direction")
    size = len(logical_frame)
    reserved = False
    name: str | None = None
    directory_fd: int | None = None
    spill_fd: int | None = None
    descriptor: dict[str, Any] | None = None
    primary_error: BaseException | None = None
    try:
        if not budget.reserve_spill(size, cancelled, wait=wait_for_capacity):
            if cancelled():
                raise RuntimeError("queue spill publication was cancelled")
            raise QueueCapacityUnavailable("queue spill capacity is unavailable")
        reserved = True
        token = secrets.token_hex(16)
        name = f"queue-{generation_nonce}-{direction}-{token}.msg"
        directory_fd = _open_scratch_directory(
            run_scratch,
            expected_identity=scratch_identity,
        )
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC
        )
        spill_fd = os.open(name, flags, 0o600, dir_fd=directory_fd)
        os.fchmod(spill_fd, 0o600)
        write_all(spill_fd, logical_frame)
        os.fsync(spill_fd)
        info = os.fstat(spill_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size != size
        ):
            raise RuntimeError("queue spill has unsafe published identity")
        verify_named_object(
            directory_fd,
            name,
            spill_fd,
            description="queue spill",
        )
        _verify_scratch_directory(
            run_scratch,
            directory_fd,
            expected_identity=scratch_identity,
        )
        os.fsync(directory_fd)
        descriptor = {
            "device": int(info.st_dev),
            "direction": direction,
            "generation_nonce": generation_nonce,
            "inode": int(info.st_ino),
            "name": name,
            "owner_uid": os.getuid(),
            "sha256": hashlib.sha256(logical_frame).hexdigest(),
            "size_bytes": size,
        }
        return descriptor
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_failures: _CleanupFailures = []
        if (
            descriptor is None
            and name is not None
            and directory_fd is not None
            and spill_fd is not None
        ):
            _attempt_cleanup(
                cleanup_failures,
                "queue spill rollback",
                lambda: _unlink_opened_object_at(
                    directory_fd,
                    name,
                    spill_fd,
                    description="queue spill",
                    missing_ok=True,
                ),
            )
        if reserved and descriptor is None:
            _attempt_cleanup(
                cleanup_failures,
                "queue spill budget release",
                lambda: budget.release_spill(size),
            )
        if spill_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "queue spill descriptor close",
                lambda: os.close(spill_fd),
            )
        if directory_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "queue spill directory close",
                lambda: os.close(directory_fd),
            )
        _raise_cleanup_failures(primary_error, cleanup_failures)


def _open_owned_spill_at(
    directory_fd: int,
    name: str,
    *,
    size: int | None = None,
    expected_identity: tuple[int, int] | None = None,
) -> int:
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) != 0o600
        or (size is not None and before.st_size != size)
        or (
            expected_identity is not None
            and _object_identity(before) != expected_identity
        )
    ):
        raise RuntimeError("queue spill file has unsafe identity")
    spill_fd = os.open(
        name,
        os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
        dir_fd=directory_fd,
    )
    try:
        opened = os.fstat(spill_fd)
        if (
            not _same_object(before, opened)
            or (size is not None and opened.st_size != size)
        ):
            raise RuntimeError("queue spill identity changed while opening")
        verify_named_object(
            directory_fd,
            name,
            spill_fd,
            description="queue spill",
        )
        result = spill_fd
        spill_fd = -1
        return result
    finally:
        if spill_fd >= 0:
            os.close(spill_fd)


def _remove_owned_spill(
    descriptor: dict[str, Any],
    *,
    run_scratch: Path,
    scratch_identity: tuple[int, int] | None,
) -> None:
    required = {
        "device",
        "direction",
        "generation_nonce",
        "inode",
        "name",
        "owner_uid",
        "sha256",
        "size_bytes",
    }
    if not isinstance(descriptor, dict) or set(descriptor) != required:
        raise RuntimeError("invalid queue spill descriptor fields")
    direction = descriptor["direction"]
    generation_nonce = descriptor["generation_nonce"]
    name = descriptor["name"]
    prefix = f"queue-{generation_nonce}-{direction}-"
    if (
        direction not in {"task", "result"}
        or not isinstance(generation_nonce, str)
        or not _GENERATION_NONCE.fullmatch(generation_nonce)
        or not isinstance(name, str)
        or not name.startswith(prefix)
        or not name.endswith(".msg")
        or not _SPILL_TOKEN.fullmatch(name[len(prefix) : -4])
        or Path(name).name != name
        or type(descriptor["owner_uid"]) is not int
        or descriptor["owner_uid"] != os.getuid()
        or type(descriptor["device"]) is not int
        or descriptor["device"] < 0
        or type(descriptor["inode"]) is not int
        or descriptor["inode"] <= 0
        or type(descriptor["size_bytes"]) is not int
        or descriptor["size_bytes"] <= 0
    ):
        raise RuntimeError("invalid queue spill cleanup descriptor")
    directory_fd = _open_scratch_directory(
        run_scratch,
        expected_identity=scratch_identity,
    )
    spill_fd: int | None = None
    try:
        try:
            spill_fd = _open_owned_spill_at(
                directory_fd,
                name,
                size=int(descriptor["size_bytes"]),
                expected_identity=(
                    int(descriptor["device"]),
                    int(descriptor["inode"]),
                ),
            )
        except FileNotFoundError:
            return
        _unlink_opened_object_at(
            directory_fd,
            name,
            spill_fd,
            description="queue spill",
        )
        _verify_scratch_directory(
            run_scratch,
            directory_fd,
            expected_identity=scratch_identity,
        )
    finally:
        if spill_fd is not None:
            os.close(spill_fd)
        os.close(directory_fd)


def _validate_spill_descriptor(
    descriptor: Any,
    *,
    direction: str,
    run_scratch: Path,
    generation_nonce: str,
    budget: _SharedQueueBudget,
    scratch_identity: tuple[int, int] | None = None,
    budget_deadline: float | None = None,
) -> bytes:
    required = {
        "device",
        "direction",
        "generation_nonce",
        "inode",
        "name",
        "owner_uid",
        "sha256",
        "size_bytes",
    }
    if not isinstance(descriptor, dict) or set(descriptor) != required:
        raise RuntimeError("invalid queue spill descriptor fields")
    if descriptor["direction"] != direction:
        raise RuntimeError("queue spill direction mismatch")
    if descriptor["generation_nonce"] != generation_nonce:
        raise RuntimeError("queue spill generation ownership mismatch")
    if (
        type(descriptor["device"]) is not int
        or descriptor["device"] < 0
        or type(descriptor["inode"]) is not int
        or descriptor["inode"] <= 0
    ):
        raise RuntimeError("queue spill filesystem identity is invalid")
    if (
        type(descriptor["owner_uid"]) is not int
        or descriptor["owner_uid"] != os.getuid()
    ):
        raise RuntimeError("queue spill OS ownership mismatch")
    size = descriptor["size_bytes"]
    if (
        type(size) is not int
        or size <= 0
        or size > budget.spill_capacity_bytes
    ):
        raise RuntimeError("queue spill size is outside its bounded allocation")
    digest = descriptor["sha256"]
    if (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(character not in "0123456789abcdef" for character in digest)
    ):
        raise RuntimeError("invalid queue spill content hash")
    name = descriptor["name"]
    prefix = f"queue-{generation_nonce}-{direction}-"
    if (
        not isinstance(name, str)
        or not name.startswith(prefix)
        or not name.endswith(".msg")
        or not _SPILL_TOKEN.fullmatch(name[len(prefix) : -4])
        or Path(name).name != name
    ):
        raise RuntimeError("queue spill path is outside its owned namespace")

    directory_fd: int | None = None
    spill_fd: int | None = None
    reserved_size = size
    primary_error: BaseException | None = None
    try:
        directory_fd = _open_scratch_directory(
            run_scratch,
            expected_identity=scratch_identity,
        )
        spill_fd = _open_owned_spill_at(
            directory_fd,
            name,
            size=size,
            expected_identity=(
                int(descriptor["device"]),
                int(descriptor["inode"]),
            ),
        )
        content = bytearray()
        remaining = size
        checksum = hashlib.sha256()
        while remaining:
            block = os.read(spill_fd, min(65536, remaining))
            if not block:
                raise RuntimeError("queue spill is truncated")
            content.extend(block)
            checksum.update(block)
            remaining -= len(block)
        if os.read(spill_fd, 1):
            raise RuntimeError("queue spill exceeds its declared size")
        if checksum.hexdigest() != digest:
            raise RuntimeError("queue spill content hash mismatch")
        verify_named_object(
            directory_fd,
            name,
            spill_fd,
            description="queue spill",
        )
        _verify_scratch_directory(
            run_scratch,
            directory_fd,
            expected_identity=scratch_identity,
        )
        return bytes(content)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_failures: _CleanupFailures = []
        if directory_fd is not None and spill_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "consumed queue spill removal",
                lambda: _unlink_opened_object_at(
                    directory_fd,
                    name,
                    spill_fd,
                    description="queue spill",
                    missing_ok=True,
                ),
            )
        _attempt_cleanup(
            cleanup_failures,
            "consumed queue spill budget release",
            lambda: budget.release_spill(
                reserved_size,
                deadline=budget_deadline,
            ),
        )
        if spill_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "consumed queue spill descriptor close",
                lambda: os.close(spill_fd),
            )
        if directory_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "consumed queue spill directory close",
                lambda: os.close(directory_fd),
            )
        _raise_cleanup_failures(primary_error, cleanup_failures)


def _frame_message(
    message: dict[str, Any],
    *,
    direction: str,
    run_scratch: Path,
    generation_nonce: str,
    queue_message_bytes: int,
    budget: _SharedQueueBudget,
    cancelled: Callable[[], bool],
    wait_for_capacity: bool,
    scratch_identity: tuple[int, int] | None = None,
) -> tuple[bytes, dict[str, Any] | None]:
    logical_frame = _compact_json(message) + _QUEUE_FRAME_TERMINATOR
    inline = (
        _compact_json(
            {
                "kind": "inline",
                "payload": message,
                "queue_schema_version": _QUEUE_SCHEMA,
            }
        )
        + _QUEUE_FRAME_TERMINATOR
    )
    if _queue_transport_bytes(inline) <= queue_message_bytes:
        return inline, None
    descriptor = _write_spill(
        logical_frame=logical_frame,
        direction=direction,
        run_scratch=run_scratch,
        generation_nonce=generation_nonce,
        budget=budget,
        cancelled=cancelled,
        wait_for_capacity=wait_for_capacity,
        scratch_identity=scratch_identity,
    )
    try:
        spilled = (
            _compact_json(
                {
                    "descriptor": descriptor,
                    "kind": "spill",
                    "queue_schema_version": _QUEUE_SCHEMA,
                }
            )
            + _QUEUE_FRAME_TERMINATOR
        )
        if _queue_transport_bytes(spilled) > queue_message_bytes:
            raise ValueError(
                "queue_message_bytes is too small for a bounded spill descriptor"
            )
        return spilled, descriptor
    except BaseException:
        try:
            _remove_owned_spill(
                descriptor,
                run_scratch=run_scratch,
                scratch_identity=scratch_identity,
            )
        finally:
            budget.release_spill(int(descriptor["size_bytes"]))
        raise


def _enqueue_message(
    destination: Any,
    message: dict[str, Any],
    *,
    direction: str,
    run_scratch: Path,
    generation_nonce: str,
    queue_message_bytes: int,
    budget: _SharedQueueBudget,
    cancelled: Callable[[], bool],
    wait_for_capacity: bool = True,
    scratch_identity: tuple[int, int] | None = None,
) -> None:
    frame, spill = _frame_message(
        message,
        direction=direction,
        run_scratch=run_scratch,
        generation_nonce=generation_nonce,
        queue_message_bytes=queue_message_bytes,
        budget=budget,
        cancelled=cancelled,
        wait_for_capacity=wait_for_capacity,
        scratch_identity=scratch_identity,
    )
    frame_size = _queue_transport_bytes(frame)
    if frame_size > queue_message_bytes:
        raise RuntimeError("internal per-message queue accounting failure")
    reserved = False
    enqueued = False
    try:
        if not budget.reserve_queue(
            frame_size, cancelled, wait=wait_for_capacity
        ):
            if cancelled():
                raise RuntimeError("queue publication was cancelled")
            raise QueueCapacityUnavailable(
                "queue publication capacity is unavailable"
            )
        reserved = True
        while not cancelled():
            try:
                destination.put(frame, timeout=0.25)
                enqueued = True
                return
            except queue.Full:
                continue
        raise RuntimeError("queue publication was cancelled")
    finally:
        if not enqueued:
            if reserved:
                budget.release_queue(frame_size)
            if spill is not None:
                try:
                    _remove_owned_spill(
                        spill,
                        run_scratch=run_scratch,
                        scratch_identity=scratch_identity,
                    )
                finally:
                    budget.release_spill(int(spill["size_bytes"]))


def _dequeue_message(
    source: Any,
    *,
    direction: str,
    run_scratch: Path,
    generation_nonce: str,
    queue_message_bytes: int,
    budget: _SharedQueueBudget,
    timeout: float,
    scratch_identity: tuple[int, int] | None = None,
    transport_deadline: float | None = None,
) -> dict[str, Any]:
    if transport_deadline is None:
        frame = source.get(timeout=timeout)
    else:
        frame = _get_queue_item_before_deadline(
            source,
            deadline=transport_deadline,
            queue_message_bytes=queue_message_bytes,
        )
    if not isinstance(frame, bytes):
        raise RuntimeError("queue frame is not serialized bytes")
    frame_size = _queue_transport_bytes(frame)
    budget.release_queue(frame_size, deadline=transport_deadline)
    if frame_size > queue_message_bytes:
        raise RuntimeError("queue frame exceeds queue_message_bytes")
    if not frame.endswith(_QUEUE_FRAME_TERMINATOR):
        raise RuntimeError("queue frame lacks its terminal delimiter")
    try:
        envelope = json.loads(frame[:-1])
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("queue frame is not canonical UTF-8 JSON") from exc
    if (
        not isinstance(envelope, dict)
        or envelope.get("queue_schema_version") != _QUEUE_SCHEMA
    ):
        raise RuntimeError("unsupported queue frame schema")
    if envelope.get("kind") == "inline":
        if set(envelope) != {"kind", "payload", "queue_schema_version"}:
            raise RuntimeError("invalid inline queue envelope")
        message = envelope["payload"]
    elif envelope.get("kind") == "spill":
        if set(envelope) != {"descriptor", "kind", "queue_schema_version"}:
            raise RuntimeError("invalid spilled queue envelope")
        logical = _validate_spill_descriptor(
            envelope["descriptor"],
            direction=direction,
            run_scratch=run_scratch,
            generation_nonce=generation_nonce,
            budget=budget,
            scratch_identity=scratch_identity,
            budget_deadline=transport_deadline,
        )
        if not logical.endswith(_QUEUE_FRAME_TERMINATOR):
            raise RuntimeError("spilled queue message lacks its terminal delimiter")
        try:
            message = json.loads(logical[:-1])
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("spilled queue message is not UTF-8 JSON") from exc
    else:
        raise RuntimeError("invalid queue envelope kind")
    if not isinstance(message, dict):
        raise RuntimeError("queue message payload is not an object")
    return message


def _read_queue_bytes_before_deadline(
    descriptor: int,
    size: int,
    *,
    deadline: float,
) -> bytes:
    """Read an exact pipe fragment without blocking past a monotonic deadline."""

    if size < 0:
        raise ValueError("queue pipe read size must be nonnegative")
    fragments: list[bytes] = []
    remaining = size
    while remaining:
        wait_seconds = max(0.0, deadline - time.monotonic())
        try:
            readable, _, _ = select.select(
                [descriptor],
                [],
                [],
                wait_seconds,
            )
        except InterruptedError:
            continue
        if not readable:
            raise TimeoutError(
                "queue transport stalled in a partial frame before shutdown "
                "deadline"
            )
        try:
            fragment = os.read(descriptor, remaining)
        except InterruptedError:
            continue
        if not fragment:
            if remaining == size:
                raise EOFError("queue transport closed before its frame header")
            raise OSError("queue transport closed during a partial frame")
        fragments.append(fragment)
        remaining -= len(fragment)
    return b"".join(fragments)


def _get_queue_item_before_deadline(
    source: Any,
    *,
    deadline: float,
    queue_message_bytes: int,
) -> Any:
    """Receive one Queue item with a hard bound even after a partial header.

    ``multiprocessing.Queue.get(timeout=...)`` only applies its timeout before
    ``recv_bytes`` starts.  A writer that disappears after a length header can
    therefore leave that call blocked forever.  During terminal shutdown we
    hold the Queue's shared reader lock and consume the documented Connection
    framing with readiness checks before every pipe read.  A partial frame is
    terminal corruption, so reaching the shared shutdown deadline fails
    closed instead of returning the damaged stream to normal consumers.
    """

    reader = getattr(source, "_reader", None)
    reader_lock = getattr(source, "_rlock", None)
    capacity = getattr(source, "_sem", None)
    if reader is None or reader_lock is None or capacity is None:
        raise RuntimeError(
            "queue transport lacks bounded shutdown receive authority"
        )
    if not reader_lock.acquire(False):
        raise queue.Empty
    payload: bytes
    try:
        if not reader.poll(0.0):
            raise queue.Empty
        descriptor = int(reader.fileno())
        header = _read_queue_bytes_before_deadline(
            descriptor,
            4,
            deadline=deadline,
        )
        (payload_size,) = struct.unpack("!i", header)
        connection_header_bytes = 4
        if payload_size == -1:
            extended = _read_queue_bytes_before_deadline(
                descriptor,
                8,
                deadline=deadline,
            )
            (payload_size,) = struct.unpack("!Q", extended)
            connection_header_bytes = 12
        elif payload_size < 0:
            raise RuntimeError("queue transport has an invalid frame length")
        if (
            payload_size <= 0
            or payload_size + connection_header_bytes > queue_message_bytes
        ):
            raise RuntimeError(
                "queue transport frame length exceeds queue_message_bytes"
            )
        payload = _read_queue_bytes_before_deadline(
            descriptor,
            payload_size,
            deadline=deadline,
        )
    finally:
        reader_lock.release()
    # Mirror multiprocessing.Queue.get(): a complete connection frame frees
    # its maxsize slot before deserialization.
    capacity.release()
    return ForkingPickler.loads(payload)


def _discard_shutdown_queue_frames(
    *,
    task_queue: Any,
    result_queue: Any,
    run_scratch: Path,
    generation_nonce: str,
    queue_message_bytes: int,
    budget: _SharedQueueBudget,
    scratch_identity: tuple[int, int] | None,
    deadline: float,
) -> int:
    """Consume abandoned queue frames through their ownership-aware path."""

    discarded = 0
    for direction, source in (
        ("task", task_queue),
        ("result", result_queue),
    ):
        while True:
            try:
                _dequeue_message(
                    source,
                    direction=direction,
                    run_scratch=run_scratch,
                    generation_nonce=generation_nonce,
                    queue_message_bytes=queue_message_bytes,
                    budget=budget,
                    timeout=0.0,
                    scratch_identity=scratch_identity,
                    transport_deadline=deadline,
                )
            except queue.Empty:
                break
            discarded += 1
    return discarded


def _shutdown_queue_budget_is_clear(snapshot: dict[str, int]) -> bool:
    """Return whether every queue-owned allocation has been released."""

    return all(
        snapshot[field] == 0
        for field in ("queued_items", "queued_bytes", "spill_bytes")
    )


def _cleanup_generation_spills(
    run_scratch: Path,
    generation_nonce: str,
    *,
    scratch_identity: tuple[int, int] | None = None,
) -> None:
    if not _GENERATION_NONCE.fullmatch(generation_nonce):
        raise RuntimeError("invalid spill generation ownership")
    try:
        directory_fd = _open_scratch_directory(
            run_scratch,
            expected_identity=scratch_identity,
        )
    except FileNotFoundError:
        return
    prefix = f"queue-{generation_nonce}-"
    try:
        unrecorded: list[str] = []
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                name = entry.name
                suffix = name[len(prefix) :] if name.startswith(prefix) else ""
                if (
                    not name.startswith(prefix)
                    or not name.endswith(".msg")
                    or Path(name).name != name
                    or (
                        not suffix.startswith("task-")
                        and not suffix.startswith("result-")
                    )
                    or not _SPILL_TOKEN.fullmatch(
                        suffix.split("-", 1)[1][:-4]
                    )
                ):
                    continue
                # A generation-shaped filename and plausible metadata are not
                # deletion authority.  Every live spill is removed through its
                # descriptor-bound device/inode identity.  Anything left for
                # this broad sweep is therefore preserved and refused.
                unrecorded.append(name)
        _verify_scratch_directory(
            run_scratch,
            directory_fd,
            expected_identity=scratch_identity,
        )
        if unrecorded:
            names = ", ".join(sorted(unrecorded))
            raise RuntimeError(
                "generation spill cleanup found entries without recorded "
                f"device/inode ownership; preserved: {names}"
            )
    finally:
        os.close(directory_fd)


def _write_private_json(
    path: Path,
    value: Any,
    *,
    scratch_identity: tuple[int, int] | None = None,
) -> tuple[int, int]:
    data = _compact_json(value)
    if len(data) > _MAX_REGISTRY_BYTES:
        raise RuntimeError("worker registry exceeds its bounded size")
    target = Path(os.path.abspath(path))
    if target.name not in {_REGISTRY_NAME, _STARTING_MARKER_NAME}:
        raise RuntimeError("worker authority publication name is unsafe")
    description = (
        "worker registry"
        if target.name == _REGISTRY_NAME
        else "worker starting marker"
    )
    directory_fd = _open_scratch_directory(
        target.parent,
        expected_identity=scratch_identity,
    )
    temporary_name: str | None = None
    registry_fd: int | None = None
    complete = False
    primary_error: BaseException | None = None
    try:
        token = secrets.token_hex(16)
        temporary_name = f".{target.name}.tmp-{token}"
        try:
            os.stat(
                target.name,
                dir_fd=directory_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            pass
        else:
            raise RuntimeError(f"{description} already exists")
        registry_fd = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC,
            0o600,
            dir_fd=directory_fd,
        )
        os.fchmod(registry_fd, 0o600)
        write_all(registry_fd, data)
        os.fsync(registry_fd)
        info = os.fstat(registry_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size != len(data)
        ):
            raise RuntimeError(f"{description} temporary has unsafe identity")
        verify_named_object(
            directory_fd,
            temporary_name,
            registry_fd,
            description=f"{description} temporary",
        )
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        rename_noreplace(
            target.parent / temporary_name,
            target,
            expected_source_fd=registry_fd,
        )
        verify_named_object(
            directory_fd,
            target.name,
            registry_fd,
            description=description,
        )
        final_info = verify_named_object(
            directory_fd,
            target.name,
            registry_fd,
            description=description,
        )
        if final_info.st_nlink != 1:
            raise RuntimeError(f"{description} has an unsafe link count")
        os.fsync(directory_fd)
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        complete = True
        return _object_identity(final_info)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_failures: _CleanupFailures = []
        if registry_fd is not None and temporary_name is not None:
            for candidate in (
                temporary_name,
                target.name if not complete else "",
            ):
                if not candidate:
                    continue
                try:
                    _unlink_opened_object_at(
                        directory_fd,
                        candidate,
                        registry_fd,
                        description=f"{description} publication",
                        missing_ok=True,
                    )
                except RuntimeError:
                    # A counterfeit entry is never removed during rollback.
                    pass
                except BaseException as exc:
                    cleanup_failures.append(
                        (f"{description} rollback", exc)
                    )
            _attempt_cleanup(
                cleanup_failures,
                f"{description} descriptor close",
                lambda: os.close(registry_fd),
            )
        _attempt_cleanup(
            cleanup_failures,
            f"{description} directory close",
            lambda: os.close(directory_fd),
        )
        _raise_cleanup_failures(primary_error, cleanup_failures)


def _open_private_authority_at(
    directory_fd: int,
    *,
    name: str,
    description: str,
    expected_identity: tuple[int, int] | None = None,
    missing_ok: bool = False,
) -> int | None:
    try:
        before = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) != 0o600
        or before.st_size > _MAX_REGISTRY_BYTES
    ):
        raise RuntimeError(f"{description} has unsafe type or permissions")
    if (
        expected_identity is not None
        and _object_identity(before) != expected_identity
    ):
        raise RuntimeError(f"{description} identity changed")
    authority_fd = os.open(
        name,
        os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
        dir_fd=directory_fd,
    )
    try:
        opened = os.fstat(authority_fd)
        if not _same_object(before, opened):
            raise RuntimeError(f"{description} changed while opening")
        verify_named_object(
            directory_fd,
            name,
            authority_fd,
            description=description,
        )
        result = authority_fd
        authority_fd = -1
        return result
    finally:
        if authority_fd >= 0:
            os.close(authority_fd)


def _open_private_registry_at(
    directory_fd: int,
    *,
    expected_identity: tuple[int, int] | None = None,
    missing_ok: bool = False,
) -> int | None:
    return _open_private_authority_at(
        directory_fd,
        name=_REGISTRY_NAME,
        description="worker registry",
        expected_identity=expected_identity,
        missing_ok=missing_ok,
    )


def _open_private_starting_marker_at(
    directory_fd: int,
    *,
    expected_identity: tuple[int, int] | None = None,
    missing_ok: bool = False,
) -> int | None:
    return _open_private_authority_at(
        directory_fd,
        name=_STARTING_MARKER_NAME,
        description="worker starting marker",
        expected_identity=expected_identity,
        missing_ok=missing_ok,
    )


def _remove_private_registry(
    registry_path: Path,
    *,
    scratch_identity: tuple[int, int] | None,
    registry_identity: tuple[int, int] | None,
    missing_ok: bool,
) -> bool:
    target = Path(os.path.abspath(registry_path))
    if target.name != _REGISTRY_NAME:
        raise RuntimeError("worker registry cleanup name is unsafe")
    directory_fd = _open_scratch_directory(
        target.parent,
        expected_identity=scratch_identity,
    )
    registry_fd: int | None = None
    try:
        registry_fd = _open_private_registry_at(
            directory_fd,
            expected_identity=registry_identity,
            missing_ok=missing_ok,
        )
        if registry_fd is None:
            return False
        _unlink_opened_object_at(
            directory_fd,
            target.name,
            registry_fd,
            description="worker registry",
            missing_ok=missing_ok,
        )
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        return True
    finally:
        if registry_fd is not None:
            os.close(registry_fd)
        os.close(directory_fd)


def _remove_private_starting_marker(
    marker_path: Path,
    *,
    scratch_identity: tuple[int, int] | None,
    marker_identity: tuple[int, int] | None,
    missing_ok: bool,
) -> bool:
    target = Path(os.path.abspath(marker_path))
    if target.name != _STARTING_MARKER_NAME:
        raise RuntimeError("worker starting-marker cleanup name is unsafe")
    directory_fd = _open_scratch_directory(
        target.parent,
        expected_identity=scratch_identity,
    )
    marker_fd: int | None = None
    try:
        marker_fd = _open_private_starting_marker_at(
            directory_fd,
            expected_identity=marker_identity,
            missing_ok=missing_ok,
        )
        if marker_fd is None:
            return False
        _unlink_opened_object_at(
            directory_fd,
            target.name,
            marker_fd,
            description="worker starting marker",
            missing_ok=missing_ok,
        )
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        return True
    finally:
        if marker_fd is not None:
            os.close(marker_fd)
        os.close(directory_fd)


def _exit_tombstone_name(generation_nonce: str, worker_id: int) -> str:
    if not _GENERATION_NONCE.fullmatch(generation_nonce):
        raise RuntimeError("invalid exit-tombstone generation")
    if type(worker_id) is not int or worker_id < 0:
        raise RuntimeError("invalid exit-tombstone worker ID")
    return f"exit-{generation_nonce}-w{worker_id}.json"


def _exit_tombstone_unsigned(
    *,
    generation_nonce: str,
    worker_id: int,
    endpoint_identity: tuple[int, int],
) -> dict[str, Any]:
    return {
        "schema_version": _EXIT_TOMBSTONE_SCHEMA,
        "generation_nonce": generation_nonce,
        "worker_id": worker_id,
        "socket_device": endpoint_identity[0],
        "socket_inode": endpoint_identity[1],
    }


def _exit_token_commitment(exit_token_hex: str) -> str:
    if not isinstance(exit_token_hex, str) or not _SECRET_HEX.fullmatch(
        exit_token_hex
    ):
        raise RuntimeError("invalid worker exit token")
    return hashlib.sha256(bytes.fromhex(exit_token_hex)).hexdigest()


def _publish_exit_tombstone_at(
    directory_fd: int,
    *,
    generation_nonce: str,
    worker_id: int,
    endpoint_identity: os.stat_result,
    exit_token: bytes,
) -> tuple[str, tuple[int, int]]:
    if len(exit_token) != 32:
        raise RuntimeError("invalid worker exit token")
    name = _exit_tombstone_name(generation_nonce, worker_id)
    unsigned = _exit_tombstone_unsigned(
        generation_nonce=generation_nonce,
        worker_id=worker_id,
        endpoint_identity=_object_identity(endpoint_identity),
    )
    value = {
        **unsigned,
        "exit_token_hex": exit_token.hex(),
        "hmac_sha256": hmac.new(
            exit_token,
            _compact_json(unsigned),
            hashlib.sha256,
        ).hexdigest(),
    }
    data = _compact_json(value)
    if len(data) > _MAX_EXIT_TOMBSTONE_BYTES:
        raise RuntimeError("worker exit tombstone exceeds its bounded size")

    temporary_name: str | None = None
    tombstone_fd: int | None = None
    complete = False
    primary_error: BaseException | None = None
    try:
        token = secrets.token_hex(16)
        temporary_name = f".{name}.tmp-{token}"
        try:
            os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise RuntimeError("worker exit tombstone already exists")
        tombstone_fd = os.open(
            temporary_name,
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | _O_NOFOLLOW
            | _O_CLOEXEC,
            0o600,
            dir_fd=directory_fd,
        )
        os.fchmod(tombstone_fd, 0o600)
        write_all(tombstone_fd, data)
        os.fsync(tombstone_fd)
        info = os.fstat(tombstone_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_size != len(data)
        ):
            raise RuntimeError("worker exit tombstone has unsafe identity")
        verify_named_object(
            directory_fd,
            temporary_name,
            tombstone_fd,
            description="worker exit tombstone temporary",
        )
        rename_noreplace_at(directory_fd, temporary_name, name)
        final_info = verify_named_object(
            directory_fd,
            name,
            tombstone_fd,
            description="worker exit tombstone",
        )
        if final_info.st_nlink != 1:
            raise RuntimeError("worker exit tombstone has unsafe link count")
        os.fsync(directory_fd)
        complete = True
        return name, _object_identity(final_info)
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_failures: _CleanupFailures = []
        if tombstone_fd is not None and temporary_name is not None and not complete:
            for candidate in (temporary_name, name):
                try:
                    _unlink_opened_object_at(
                        directory_fd,
                        candidate,
                        tombstone_fd,
                        description="worker exit tombstone publication",
                        missing_ok=True,
                    )
                except RuntimeError:
                    # A replacement is never removed during rollback.
                    pass
                except BaseException as cleanup_exc:
                    cleanup_failures.append(
                        ("worker exit tombstone rollback", cleanup_exc)
                    )
        if tombstone_fd is not None:
            _attempt_cleanup(
                cleanup_failures,
                "worker exit tombstone descriptor close",
                lambda: os.close(tombstone_fd),
            )
        _raise_cleanup_failures(primary_error, cleanup_failures)


def _validate_exit_tombstone_at(
    directory_fd: int,
    *,
    generation_nonce: str,
    worker_id: int,
    endpoint_identity: tuple[int, int],
    exit_token_sha256: str,
) -> tuple[str, int]:
    name = _exit_tombstone_name(generation_nonce, worker_id)
    before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_uid != os.getuid()
        or before.st_nlink != 1
        or stat.S_IMODE(before.st_mode) != 0o600
        or before.st_size <= 0
        or before.st_size > _MAX_EXIT_TOMBSTONE_BYTES
    ):
        raise RuntimeError("worker exit tombstone has unsafe identity")
    tombstone_fd = os.open(
        name,
        os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC,
        dir_fd=directory_fd,
    )
    try:
        opened = os.fstat(tombstone_fd)
        if not _same_object(before, opened):
            raise RuntimeError("worker exit tombstone changed while opening")
        content = bytearray()
        while len(content) < opened.st_size:
            block = os.read(
                tombstone_fd,
                min(4096, opened.st_size - len(content)),
            )
            if not block:
                raise RuntimeError("worker exit tombstone is truncated")
            content.extend(block)
        if os.read(tombstone_fd, 1):
            raise RuntimeError("worker exit tombstone grew during read")
        try:
            value = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                "worker exit tombstone is not valid UTF-8 JSON"
            ) from exc
        if (
            not isinstance(value, dict)
            or _compact_json(value) != bytes(content)
            or set(value)
            != {
                "generation_nonce",
                "exit_token_hex",
                "hmac_sha256",
                "schema_version",
                "socket_device",
                "socket_inode",
                "worker_id",
            }
        ):
            raise RuntimeError("worker exit tombstone has invalid fields")
        unsigned = _exit_tombstone_unsigned(
            generation_nonce=generation_nonce,
            worker_id=worker_id,
            endpoint_identity=endpoint_identity,
        )
        if any(value.get(key) != expected for key, expected in unsigned.items()):
            raise RuntimeError(
                "worker exit tombstone does not match its registry identity"
            )
        digest = value.get("hmac_sha256")
        exit_token_hex = value.get("exit_token_hex")
        if (
            not isinstance(exit_token_hex, str)
            or not _SECRET_HEX.fullmatch(exit_token_hex)
            or not isinstance(exit_token_sha256, str)
            or not _SECRET_HEX.fullmatch(exit_token_sha256)
            or not hmac.compare_digest(
                _exit_token_commitment(exit_token_hex),
                exit_token_sha256,
            )
            or not isinstance(digest, str)
            or not _SECRET_HEX.fullmatch(digest)
            or not hmac.compare_digest(
                digest,
                hmac.new(
                    bytes.fromhex(exit_token_hex),
                    _compact_json(unsigned),
                    hashlib.sha256,
                ).hexdigest(),
            )
        ):
            raise RuntimeError("worker exit tombstone authentication failed")
        verify_named_object(
            directory_fd,
            name,
            tombstone_fd,
            description="worker exit tombstone",
        )
        result = tombstone_fd
        tombstone_fd = -1
        return name, result
    finally:
        if tombstone_fd >= 0:
            os.close(tombstone_fd)


def _wait_for_exit_tombstone_at(
    directory_fd: int,
    *,
    generation_nonce: str,
    worker_id: int,
    endpoint_identity: tuple[int, int],
    exit_token_sha256: str,
    deadline: float,
    timeout_message: str,
) -> tuple[str, int]:
    while True:
        try:
            return _validate_exit_tombstone_at(
                directory_fd,
                generation_nonce=generation_nonce,
                worker_id=worker_id,
                endpoint_identity=endpoint_identity,
                exit_token_sha256=exit_token_sha256,
            )
        except FileNotFoundError as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError(timeout_message) from exc
            time.sleep(0.05)


def _remove_validated_exit_tombstone_at(
    directory_fd: int,
    proof: tuple[str, int],
    *,
    missing_ok: bool,
) -> None:
    name, tombstone_fd = proof
    try:
        _unlink_opened_object_at(
            directory_fd,
            name,
            tombstone_fd,
            description="worker exit tombstone",
            missing_ok=missing_ok,
        )
    finally:
        os.close(tombstone_fd)


_WORKER_BUFFER_BYTES_PER_VALUE = {
    "base": 4,
    # One pending batched matrix plus one currently collected feature.
    "feature_block": 8,
    # Current weight, two Boolean masks, and staged output.
    "stage_update": 10,
    # Staged input plus normalized output.
    "normalize": 8,
}


def _worker_buffer_allocation(operation: Any, payload: Any) -> int:
    bytes_per_value = _WORKER_BUFFER_BYTES_PER_VALUE.get(operation)
    if bytes_per_value is None:
        return 0
    if not isinstance(payload, dict):
        raise ValueError("worker task payload must be an object")
    chunk_values = payload.get("buffer_chunk_values")
    if (
        type(chunk_values) is not int
        or not 1 <= chunk_values <= 4096
    ):
        raise ValueError("worker task has an invalid buffer chunk bound")
    allocation = chunk_values * bytes_per_value
    if operation == "feature_block":
        shard_buffer_bytes = payload.get("shard_buffer_bytes", 0)
        if (
            isinstance(shard_buffer_bytes, bool)
            or not isinstance(shard_buffer_bytes, int)
            or shard_buffer_bytes < 0
        ):
            raise ValueError(
                "worker feature task has an invalid shard buffer bound"
            )
        allocation += shard_buffer_bytes
    return allocation


def _validate_socket_name(name: str) -> int:
    match = _SOCKET_NAME.fullmatch(name)
    if match is None or Path(name).name != name:
        raise RuntimeError("worker control endpoint name is unsafe")
    return int(match.group(1))


def _inspect_socket_at(
    directory_fd: int,
    name: str,
    *,
    missing_ok: bool = False,
) -> os.stat_result | None:
    _validate_socket_name(name)
    try:
        info = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        if missing_ok:
            return None
        raise
    if (
        not stat.S_ISSOCK(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise RuntimeError("worker control endpoint has unsafe identity")
    return info


def _unlink_expected_socket_at(
    directory_fd: int,
    name: str,
    expected: os.stat_result,
    *,
    missing_ok: bool,
) -> bool:
    _validate_socket_name(name)
    return _quarantine_and_unlink_at(
        directory_fd,
        name,
        expected=expected,
        description="worker control endpoint identity",
        missing_ok=missing_ok,
        require_socket=True,
    )


def _control_server(
    socket_name: str,
    scratch_path: str,
    scratch_identity: tuple[int, int],
    scratch_fd: int,
    generation_nonce: str,
    secret: bytes,
    exit_token: bytes,
    stop: threading.Event,
    terminate: threading.Event,
    ready: threading.Event,
    startup_errors: queue.Queue[str],
    endpoint_publication: queue.Queue[tuple[int, int]],
) -> None:
    server: socket.socket | None = None
    endpoint_identity: os.stat_result | None = None
    worker_id: int | None = None
    try:
        worker_id = _validate_socket_name(socket_name)
        if _inspect_socket_at(
            scratch_fd,
            socket_name,
            missing_ok=True,
        ) is not None:
            raise RuntimeError("worker control endpoint already exists")
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_name)
        endpoint_identity = _inspect_socket_at(scratch_fd, socket_name)
        _verify_scratch_directory(
            Path(scratch_path),
            scratch_fd,
            expected_identity=scratch_identity,
        )
        server.listen(2)
        server.settimeout(0.5)
        current = _inspect_socket_at(scratch_fd, socket_name)
        assert current is not None
        if not _same_object(current, endpoint_identity):
            raise RuntimeError(
                "worker control endpoint changed during publication"
            )
        _verify_scratch_directory(
            Path(scratch_path),
            scratch_fd,
            expected_identity=scratch_identity,
        )
        endpoint_publication.put_nowait(_object_identity(current))
        ready.set()
        while not terminate.is_set():
            try:
                conn, _ = server.accept()
            except TimeoutError:
                continue
            with conn:
                conn.settimeout(2.0)
                request = b""
                while not request.endswith(b"\n") and len(request) <= 4096:
                    block = conn.recv(4096)
                    if not block:
                        break
                    request += block
                try:
                    obj = json.loads(request)
                    challenge = bytes.fromhex(obj["challenge"])
                    if len(challenge) != 32:
                        raise ValueError("challenge must be 256 bits")
                    digest = hmac.new(secret, challenge, hashlib.sha256).hexdigest()
                    conn.sendall(_compact_json({"hmac_sha256": digest}) + b"\n")
                    followup = b""
                    while not followup.endswith(b"\n") and len(followup) <= 4096:
                        block = conn.recv(4096)
                        if not block:
                            break
                        followup += block
                    if followup:
                        command = json.loads(followup)
                        if command == {"command": "shutdown"}:
                            stop.set()
                            conn.sendall(b'{"accepted":true}\n')
                except (ValueError, KeyError, json.JSONDecodeError):
                    conn.sendall(b'{"error":"invalid request"}\n')
    except BaseException as exc:
        stop.set()
        try:
            startup_errors.put_nowait(f"{type(exc).__name__}: {exc}")
        except queue.Full:
            pass
    finally:
        cleanup_failures: _CleanupFailures = []
        if server is not None:
            _attempt_cleanup(
                cleanup_failures,
                "worker control socket close",
                server.close,
            )
        if endpoint_identity is not None:
            endpoint_removed = False
            try:
                endpoint_removed = _unlink_expected_socket_at(
                    scratch_fd,
                    socket_name,
                    endpoint_identity,
                    missing_ok=False,
                )
            except BaseException as cleanup_exc:
                cleanup_failures.append(
                    ("worker control endpoint cleanup", cleanup_exc)
                )
            if endpoint_removed and worker_id is not None:
                _attempt_cleanup(
                    cleanup_failures,
                    "worker exit tombstone publication",
                    lambda: _publish_exit_tombstone_at(
                        scratch_fd,
                        generation_nonce=generation_nonce,
                        worker_id=worker_id,
                        endpoint_identity=endpoint_identity,
                        exit_token=exit_token,
                    ),
                )
        _attempt_cleanup(
            cleanup_failures,
            "worker control readiness signal",
            ready.set,
        )
        if cleanup_failures:
            _attempt_cleanup(
                cleanup_failures,
                "worker task-stop signal after control cleanup failure",
                stop.set,
            )
            detail = "; ".join(
                f"{label}: {type(error).__name__}: {error}"
                for label, error in cleanup_failures
            )
            try:
                startup_errors.put_nowait(detail)
            except queue.Full:
                pass


def _join_queue_feeder_bounded(
    transport: Any,
    *,
    timeout_seconds: float,
) -> None:
    """Flush one local Queue feeder without trusting its shared writer lock."""

    if (
        type(timeout_seconds) not in {int, float}
        or timeout_seconds < 0
    ):
        raise ValueError("queue feeder join timeout must be nonnegative")
    missing = object()
    feeder = getattr(transport, "_thread", missing)
    join_finalizer = getattr(transport, "_jointhread", missing)
    if feeder is missing or join_finalizer is missing:
        raise RuntimeError(
            "worker queue lacks inspectable feeder-join authority"
        )
    if feeder is None:
        if join_finalizer is not None:
            raise RuntimeError(
                "worker queue feeder finalizer lacks its feeder thread"
            )
        # This process never published to the Queue, so no local feeder exists.
        transport.join_thread()
        return
    feeder.join(timeout=float(timeout_seconds))
    if feeder.is_alive():
        timeout_error = RuntimeError(
            "worker queue feeder did not flush within "
            f"{float(timeout_seconds):g} seconds"
        )
        try:
            transport.cancel_join_thread()
        except BaseException as cancel_exc:
            timeout_error.add_note(
                "queue feeder join cancellation also failed: "
                f"{type(cancel_exc).__name__}: {cancel_exc}"
            )
        raise timeout_error
    # The only join performed by the Queue finalizer is now known to return
    # immediately.  Invoke it on the worker's main thread so multiprocessing's
    # finalizer/resource-tracker bookkeeping is not re-entered concurrently.
    transport.join_thread()


def _shutdown_worker_locals(
    *,
    stop: Any,
    terminate: Any,
    sampler: Any | None,
    server: Any | None,
    server_started: bool,
    control_errors: queue.Queue[str] | None,
    parent_pipe: Any,
    scratch_fd: int | None,
    task_queue: Any | None = None,
    result_queue: Any | None = None,
    telemetry_queue: Any | None = None,
    runtime_closer: Callable[[], Any] | None = None,
) -> _CleanupFailures:
    """Attempt every local worker cleanup in a safe dependency order."""

    failures: _CleanupFailures = []
    _attempt_cleanup(failures, "worker task-stop signal", stop.set)

    # Close task/result publication immediately once the task loop is
    # quiescent.  Feeder joins and JAX teardown can be slow, so the
    # authenticated endpoint is removed before those inert finalizers; this
    # preserves the fixed ten-second crash-recovery handshake.
    for description, transport in (
        ("worker task queue", task_queue),
        ("worker result queue", result_queue),
    ):
        if transport is None:
            continue
        _attempt_cleanup(
            failures,
            f"{description} close",
            transport.close,
        )

    _attempt_cleanup(failures, "worker control-stop signal", terminate.set)

    control_server_terminated = server is None
    if server is not None:
        should_join = server_started
        try:
            should_join = bool(server.is_alive()) or should_join
        except BaseException as exc:
            failures.append(("worker control server liveness check", exc))
        if should_join:
            _attempt_cleanup(
                failures,
                "worker control server join",
                lambda: server.join(timeout=2.0),
            )
        try:
            control_server_terminated = not bool(server.is_alive())
        except BaseException as exc:
            failures.append(
                ("worker control server final liveness check", exc)
            )
            control_server_terminated = False
        if not control_server_terminated:
            failures.append(
                (
                    "worker control server termination",
                    RuntimeError(
                        "worker control server did not terminate before "
                        "scratch descriptor close"
                    ),
                )
            )
    if control_errors is not None:
        while True:
            try:
                detail = control_errors.get_nowait()
            except queue.Empty:
                break
            failures.append(
                (
                    "worker control server cleanup",
                    RuntimeError(str(detail)),
                )
            )

    _attempt_cleanup(
        failures,
        "worker parent-control pipe close",
        parent_pipe.close,
    )
    # The control thread receives this same descriptor.  If termination cannot
    # be confirmed, process exit is the only safe descriptor teardown.
    if scratch_fd is not None and control_server_terminated:
        _attempt_cleanup(
            failures,
            "worker scratch descriptor close",
            lambda: os.close(scratch_fd),
        )
    # Complete the potentially slow inert finalizers while the sampler remains
    # live.  The coordinator drains their telemetry while polling process
    # joins, preventing feeder backpressure.
    for description, transport in (
        ("worker task queue", task_queue),
        ("worker result queue", result_queue),
    ):
        if transport is None:
            continue
        _attempt_cleanup(
            failures,
            f"{description} feeder join",
            lambda transport=transport: _join_queue_feeder_bounded(
                transport,
                timeout_seconds=_WORKER_FEEDER_JOIN_TIMEOUT_SECONDS,
            ),
        )
    if runtime_closer is not None:
        _attempt_cleanup(
            failures,
            "worker numerical runtime close",
            runtime_closer,
        )
    # Emit the final worker-owned resource sample only after every other
    # normal-exit cleanup step, as required by the process RSS protocol.
    if sampler is not None:
        _attempt_cleanup(failures, "worker RSS sampler close", sampler.close)
    # The final RSS message itself uses this feeder.  Flush it after sampling;
    # no slow runtime or result-queue cleanup remains beyond this point.
    if telemetry_queue is not None:
        _attempt_cleanup(
            failures,
            "worker telemetry queue close",
            telemetry_queue.close,
        )
        _attempt_cleanup(
            failures,
            "worker telemetry queue feeder join",
            lambda: _join_queue_feeder_bounded(
                telemetry_queue,
                timeout_seconds=_WORKER_FEEDER_JOIN_TIMEOUT_SECONDS,
            ),
        )
    return failures


def _worker_main(
    worker_id: int,
    generation_nonce: str,
    task_queue: Any,
    result_queue: Any,
    telemetry_queue: Any,
    parent_pipe: Any,
    socket_path: str,
    scratch_identity: tuple[int, int],
    spill_root_path: str,
    spill_root_identity: tuple[int, int],
    secret_hex: str,
    exit_token_hex: str,
    queue_message_bytes: int,
    budget: _SharedQueueBudget,
) -> None:
    identity = f"{generation_nonce}:worker:{worker_id}"
    stop = threading.Event()
    terminate = threading.Event()
    ready = threading.Event()
    startup_errors: queue.Queue[str] = queue.Queue(maxsize=4)
    endpoint_publication: queue.Queue[tuple[int, int]] = queue.Queue(maxsize=1)
    absolute_socket_path = Path(os.path.abspath(socket_path))
    scratch_path = absolute_socket_path.parent
    absolute_spill_root = Path(os.path.abspath(spill_root_path))
    scratch_fd: int | None = None
    saved_cwd_fd: int | None = None
    saved_umask: int | None = None
    server: threading.Thread | None = None
    sampler: ProcessSampler | None = None
    server_started = False
    try:
        scratch_fd = _open_scratch_directory(
            scratch_path,
            expected_identity=scratch_identity,
        )
        spill_root_fd = _open_scratch_directory(
            absolute_spill_root,
            expected_identity=spill_root_identity,
        )
        try:
            _verify_scratch_directory(
                absolute_spill_root,
                spill_root_fd,
                expected_identity=spill_root_identity,
            )
        finally:
            os.close(spill_root_fd)
        saved_cwd_fd = os.open(
            ".",
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
        )
        # sockaddr_un has a much smaller path limit than APFS.  Bind by
        # basename from the required run-scratch directory; the filesystem
        # endpoint still lives at the absolute registry path.
        saved_umask = os.umask(0o177)
        os.fchdir(scratch_fd)
        _verify_scratch_directory(
            scratch_path,
            scratch_fd,
            expected_identity=scratch_identity,
        )
        server = threading.Thread(
            target=_control_server,
            args=(
                absolute_socket_path.name,
                str(scratch_path),
                scratch_identity,
                scratch_fd,
                generation_nonce,
                bytes.fromhex(secret_hex),
                bytes.fromhex(exit_token_hex),
                stop,
                terminate,
                ready,
                startup_errors,
                endpoint_publication,
            ),
            name=f"worker-control-{worker_id}",
            daemon=True,
        )
        sampler = ProcessSampler("worker", identity, telemetry_queue.put)
        sampler.start()
        server.start()
        server_started = True

        if not ready.wait(timeout=5.0):
            raise RuntimeError("worker control socket startup timed out")
        try:
            startup_error = startup_errors.get_nowait()
        except queue.Empty:
            startup_error = None
        if startup_error is not None:
            raise RuntimeError(
                f"worker control socket failed: {startup_error}"
            )
        try:
            published_endpoint_identity = endpoint_publication.get_nowait()
        except queue.Empty:
            published_endpoint_identity = None
        endpoint = _inspect_socket_at(
            scratch_fd,
            absolute_socket_path.name,
            missing_ok=True,
        )
        if endpoint is None:
            raise RuntimeError(
                "worker control socket failed: endpoint was not published"
            )
        if (
            published_endpoint_identity is None
            or _object_identity(endpoint) != published_endpoint_identity
        ):
            raise RuntimeError(
                "worker control endpoint changed before readiness"
            )
        _verify_scratch_directory(
            scratch_path,
            scratch_fd,
            expected_identity=scratch_identity,
        )
        # chdir is process-wide.  The public launcher deliberately supplies
        # relative cache/temp paths rooted at its pinned invocation scratch,
        # so leave the run scratch as soon as the control thread has bound its
        # short socket name.  The live socket and every later inspection or
        # removal are descriptor-bound and no longer depend on cwd.
        restore_fd = saved_cwd_fd
        saved_cwd_fd = None
        try:
            os.fchdir(restore_fd)
        finally:
            os.close(restore_fd)
        restore_umask = saved_umask
        saved_umask = None
        os.umask(restore_umask)
        try:
            parent_pipe.send(
                {
                    "socket_device": published_endpoint_identity[0],
                    "socket_inode": published_endpoint_identity[1],
                    "status": "ready",
                }
            )
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise RuntimeError(
                "worker parent-control pipe closed during startup"
            ) from exc
    except BaseException as exc:
        if saved_cwd_fd is not None:
            restore_fd = saved_cwd_fd
            saved_cwd_fd = None
            try:
                os.fchdir(restore_fd)
            except BaseException as restore_exc:
                exc.add_note(
                    "worker cache cwd restoration also failed: "
                    f"{type(restore_exc).__name__}: {restore_exc}"
                )
            finally:
                try:
                    os.close(restore_fd)
                except BaseException as close_exc:
                    exc.add_note(
                        "worker saved cwd descriptor close also failed: "
                        f"{type(close_exc).__name__}: {close_exc}"
                    )
        if saved_umask is not None:
            restore_umask = saved_umask
            saved_umask = None
            os.umask(restore_umask)
        try:
            parent_pipe.send(
                {
                    "error": str(exc),
                    "status": "error",
                }
            )
        except BaseException as report_exc:
            exc.add_note(
                "worker startup error reporting also failed: "
                f"{type(report_exc).__name__}: {report_exc}"
            )
        cleanup_failures = _shutdown_worker_locals(
            stop=stop,
            terminate=terminate,
            sampler=sampler,
            server=server,
            server_started=server_started,
            control_errors=startup_errors,
            parent_pipe=parent_pipe,
            scratch_fd=scratch_fd,
            task_queue=task_queue,
            result_queue=result_queue,
            telemetry_queue=telemetry_queue,
            runtime_closer=close_imported_runtimes,
        )
        _raise_cleanup_failures(exc, cleanup_failures)
        raise

    assert scratch_fd is not None
    assert server is not None
    assert sampler is not None

    def parent_requested_stop() -> bool:
        if stop.is_set():
            return True
        if parent_pipe.poll():
            try:
                parent_pipe.recv()
            except EOFError:
                pass
            stop.set()
            return True
        return False

    primary_error: BaseException | None = None
    try:
        while not stop.is_set():
            if parent_requested_stop():
                break
            try:
                task = _dequeue_message(
                    task_queue,
                    direction="task",
                    run_scratch=absolute_spill_root,
                    generation_nonce=generation_nonce,
                    queue_message_bytes=queue_message_bytes,
                    budget=budget,
                    timeout=0.25,
                    scratch_identity=spill_root_identity,
                )
            except queue.Empty:
                continue
            task_id = task.get("task_id", -1)
            budget.begin_task()
            try:
                reserved_buffer = 0
                buffer_reserved = False
                try:
                    operation = task["operation"]
                    payload = task["payload"]
                    reserved_buffer = _worker_buffer_allocation(
                        operation, payload
                    )
                    if reserved_buffer and not budget.reserve_worker_buffer(
                        reserved_buffer,
                        parent_requested_stop,
                    ):
                        raise RuntimeError(
                            "worker corpus-buffer reservation was cancelled"
                        )
                    buffer_reserved = reserved_buffer > 0
                    from .trainer_worker import handle_task

                    value = handle_task(operation, payload)
                    result = {
                        "schema_version": 1,
                        "task_id": task_id,
                        "worker_id": worker_id,
                        "ok": True,
                        "value": value,
                    }
                except BaseException as exc:
                    # Worker errors must be reported, not lost.
                    result = {
                        "schema_version": 1,
                        "task_id": task_id,
                        "worker_id": worker_id,
                        "ok": False,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "traceback": traceback.format_exc(limit=20),
                    }
                finally:
                    if buffer_reserved:
                        budget.release_worker_buffer(reserved_buffer)
                _enqueue_message(
                    result_queue,
                    result,
                    direction="result",
                    run_scratch=absolute_spill_root,
                    generation_nonce=generation_nonce,
                    queue_message_bytes=queue_message_bytes,
                    budget=budget,
                    cancelled=parent_requested_stop,
                    scratch_identity=spill_root_identity,
                )
            finally:
                budget.end_task()
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_failures = _shutdown_worker_locals(
            stop=stop,
            terminate=terminate,
            sampler=sampler,
            server=server,
            server_started=server_started,
            control_errors=startup_errors,
            parent_pipe=parent_pipe,
            scratch_fd=scratch_fd,
            task_queue=task_queue,
            result_queue=result_queue,
            telemetry_queue=telemetry_queue,
            runtime_closer=close_imported_runtimes,
        )
        _raise_cleanup_failures(primary_error, cleanup_failures)


@dataclass
class WorkerRecord:
    worker_id: int
    process: multiprocessing.Process
    parent_pipe: Any
    socket_path: Path
    secret_hex: str
    exit_token_hex: str
    endpoint_identity: os.stat_result | None = None


def _prove_joined_worker_exit_at(
    directory_fd: int,
    record: WorkerRecord,
    *,
    generation_nonce: str,
    scratch_path: Path,
    scratch_identity: tuple[int, int],
) -> tuple[str, int]:
    """Remove a joined worker's exact endpoint and bind its exit proof."""

    endpoint_identity = record.endpoint_identity
    if endpoint_identity is None:
        raise RuntimeError(
            f"worker {record.worker_id} has no readiness-inspected endpoint"
        )
    if record.process.exitcode is None:
        raise RuntimeError(
            f"worker {record.worker_id} exit has not been joined"
        )
    _verify_scratch_directory(
        scratch_path,
        directory_fd,
        expected_identity=scratch_identity,
    )
    current = _inspect_socket_at(
        directory_fd,
        record.socket_path.name,
        missing_ok=True,
    )
    if current is not None:
        if not _same_object(current, endpoint_identity):
            raise RuntimeError(
                f"worker {record.worker_id} endpoint changed after joined exit"
            )
        _unlink_expected_socket_at(
            directory_fd,
            record.socket_path.name,
            endpoint_identity,
            missing_ok=False,
        )
    try:
        proof = _validate_exit_tombstone_at(
            directory_fd,
            generation_nonce=generation_nonce,
            worker_id=record.worker_id,
            endpoint_identity=_object_identity(endpoint_identity),
            exit_token_sha256=_exit_token_commitment(
                record.exit_token_hex
            ),
        )
    except FileNotFoundError:
        _publish_exit_tombstone_at(
            directory_fd,
            generation_nonce=generation_nonce,
            worker_id=record.worker_id,
            endpoint_identity=endpoint_identity,
            exit_token=bytes.fromhex(record.exit_token_hex),
        )
        proof = _validate_exit_tombstone_at(
            directory_fd,
            generation_nonce=generation_nonce,
            worker_id=record.worker_id,
            endpoint_identity=_object_identity(endpoint_identity),
            exit_token_sha256=_exit_token_commitment(
                record.exit_token_hex
            ),
        )
    _verify_scratch_directory(
        scratch_path,
        directory_fd,
        expected_identity=scratch_identity,
    )
    return proof


def _registry_worker_entry(record: WorkerRecord) -> dict[str, Any]:
    endpoint = record.endpoint_identity
    pid = record.process.pid
    if endpoint is None:
        raise RuntimeError(
            f"worker {record.worker_id} has no readiness-inspected endpoint "
            "identity"
        )
    if type(pid) is not int or pid <= 0:
        raise RuntimeError(f"worker {record.worker_id} has no valid process PID")
    return {
        "worker_id": record.worker_id,
        "pid": pid,
        "socket_path": str(record.socket_path),
        "socket_device": int(endpoint.st_dev),
        "socket_inode": int(endpoint.st_ino),
        "secret_hex": record.secret_hex,
        "exit_token_sha256": _exit_token_commitment(record.exit_token_hex),
    }


class WorkerPool:
    """A bounded persistent worker cohort.

    Task descriptors and results are compact JSON-sized mappings.  Large data
    always travels through validated files named by those descriptors.
    """

    def __init__(
        self,
        *,
        workers: int,
        run_scratch: Path,
        queue_capacity_items: int,
        queue_capacity_bytes: int,
        queue_message_bytes: int,
        active_data_buffer_bytes: int,
        telemetry_queue: Any,
        generation_nonce: str,
        expected_scratch_identity: tuple[int, int] | None = None,
        spill_root: Path | None = None,
        expected_spill_root_identity: tuple[int, int] | None = None,
    ) -> None:
        for name, value in (
            ("workers", workers),
            ("queue_capacity_items", queue_capacity_items),
            ("queue_capacity_bytes", queue_capacity_bytes),
            ("queue_message_bytes", queue_message_bytes),
            ("active_data_buffer_bytes", active_data_buffer_bytes),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if queue_capacity_items > 2 * workers:
            raise ValueError("queue_capacity_items must not exceed 2 * workers")
        if queue_message_bytes > queue_capacity_bytes:
            raise ValueError(
                "queue_message_bytes must not exceed queue_capacity_bytes"
            )
        if queue_capacity_bytes > active_data_buffer_bytes:
            raise ValueError(
                "queue_capacity_bytes must not exceed active_data_buffer_bytes"
            )
        if (
            not isinstance(generation_nonce, str)
            or not _GENERATION_NONCE.fullmatch(generation_nonce)
        ):
            raise ValueError("generation_nonce must be 16-128 lowercase hex digits")
        self.workers = workers
        self.run_scratch = Path(os.path.abspath(run_scratch))
        self.spill_root = (
            self.run_scratch
            if spill_root is None
            else Path(os.path.abspath(spill_root))
        )
        self.queue_capacity_items = queue_capacity_items
        self.queue_capacity_bytes = queue_capacity_bytes
        self.queue_message_bytes = queue_message_bytes
        self.active_data_buffer_bytes = active_data_buffer_bytes
        self.telemetry_queue = telemetry_queue
        self.generation_nonce = generation_nonce
        self._expected_scratch_identity = (
            None
            if expected_scratch_identity is None
            else _validated_expected_scratch_identity(
                expected_scratch_identity
            )
        )
        if expected_spill_root_identity is None:
            self._expected_spill_root_identity = (
                self._expected_scratch_identity
                if self.spill_root == self.run_scratch
                else None
            )
        else:
            self._expected_spill_root_identity = (
                _validated_expected_scratch_identity(
                    expected_spill_root_identity
                )
            )
        self.context = multiprocessing.get_context("spawn")
        self.budget = _SharedQueueBudget(
            self.context,
            workers=workers,
            queue_capacity_items=queue_capacity_items,
            queue_capacity_bytes=queue_capacity_bytes,
            active_data_buffer_bytes=active_data_buffer_bytes,
        )
        self.task_queue = self.context.Queue(maxsize=queue_capacity_items)
        self.result_queue = self.context.Queue(maxsize=queue_capacity_items)
        self.records: list[WorkerRecord] = []
        self.registry_path = self.run_scratch / _REGISTRY_NAME
        self.starting_marker_path = (
            self.run_scratch / _STARTING_MARKER_NAME
        )
        self._scratch_fd: int | None = None
        self._scratch_identity: tuple[int, int] | None = None
        self._spill_root_identity: tuple[int, int] | None = None
        self._registry_identity: tuple[int, int] | None = None
        self._starting_marker_identity: tuple[int, int] | None = None
        self._task_counter = 0
        self._outstanding: set[int] = set()
        self._started = False
        self._closed = False

    def _cohort_unavailable(self) -> bool:
        return self._closed or (
            bool(self.records)
            and any(record.process.exitcode is not None for record in self.records)
        )

    def _await_startup(self, record: WorkerRecord) -> None:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if record.parent_pipe.poll(0.05):
                try:
                    status = record.parent_pipe.recv()
                except EOFError as exc:
                    raise RuntimeError(
                        f"worker {record.worker_id} closed its startup channel"
                    ) from exc
                if (
                    isinstance(status, dict)
                    and set(status)
                    == {"socket_device", "socket_inode", "status"}
                    and status.get("status") == "ready"
                    and type(status.get("socket_device")) is int
                    and int(status["socket_device"]) >= 0
                    and type(status.get("socket_inode")) is int
                    and int(status["socket_inode"]) > 0
                ):
                    if self._scratch_identity is None:
                        raise RuntimeError("worker scratch identity is unavailable")
                    scratch_fd = _open_scratch_directory(
                        self.run_scratch,
                        expected_identity=self._scratch_identity,
                    )
                    try:
                        if _validate_socket_name(record.socket_path.name) != (
                            record.worker_id
                        ):
                            raise RuntimeError(
                                "worker control endpoint name does not match "
                                "its worker"
                            )
                        endpoint = _inspect_socket_at(
                            scratch_fd,
                            record.socket_path.name,
                        )
                        assert endpoint is not None
                        if _object_identity(endpoint) != (
                            int(status["socket_device"]),
                            int(status["socket_inode"]),
                        ):
                            raise RuntimeError(
                                "worker control endpoint changed before "
                                "coordinator readiness"
                            )
                        _verify_scratch_directory(
                            self.run_scratch,
                            scratch_fd,
                            expected_identity=self._scratch_identity,
                        )
                        record.endpoint_identity = endpoint
                    finally:
                        os.close(scratch_fd)
                    return
                if (
                    isinstance(status, dict)
                    and status.get("status") == "error"
                ):
                    raise RuntimeError(str(status.get("error", "startup failed")))
                raise RuntimeError(
                    f"worker {record.worker_id} sent an invalid startup status"
                )
            if record.process.exitcode is not None:
                raise RuntimeError(
                    f"worker {record.worker_id} exited during startup with "
                    f"status {record.process.exitcode}"
                )
        raise RuntimeError(
            f"worker {record.worker_id} did not report readiness within 5 seconds"
        )

    def _request_shutdown_and_wait(
        self,
        timeout_seconds: float = NORMAL_SHUTDOWN_TIMEOUT_SECONDS,
        progress_callback: Callable[[], Any] | None = None,
    ) -> list[int]:
        if (
            type(timeout_seconds) not in {int, float}
            or timeout_seconds < 0
        ):
            raise ValueError("worker shutdown timeout must be nonnegative")
        for record in self.records:
            try:
                record.parent_pipe.send("shutdown")
            except (BrokenPipeError, EOFError, OSError):
                pass
            try:
                record.parent_pipe.close()
            except OSError:
                pass
        deadline = time.monotonic() + float(timeout_seconds)
        progress_failures: _CleanupFailures = []
        queue_drain_enabled = True
        telemetry_drain_enabled = True
        queue_accounting_readable = True

        def make_progress() -> None:
            nonlocal queue_drain_enabled, telemetry_drain_enabled
            # Task and result frames are no longer consumable by their normal
            # owners once shutdown begins.  Consume both through the validated
            # dequeue path so queue reservations and exact spill ownership are
            # released while parent/child feeder threads are still flushing.
            if queue_drain_enabled:
                try:
                    _discard_shutdown_queue_frames(
                        task_queue=self.task_queue,
                        result_queue=self.result_queue,
                        run_scratch=self.spill_root,
                        generation_nonce=self.generation_nonce,
                        queue_message_bytes=self.queue_message_bytes,
                        budget=self.budget,
                        scratch_identity=self._spill_root_identity,
                        deadline=deadline,
                    )
                except BaseException as exc:
                    queue_drain_enabled = False
                    progress_failures.append(
                        ("worker shutdown queue drain", exc)
                    )
            if progress_callback is not None and telemetry_drain_enabled:
                try:
                    progress_callback()
                except BaseException as exc:
                    telemetry_drain_enabled = False
                    progress_failures.append(
                        ("worker shutdown telemetry drain", exc)
                    )
            elif progress_callback is None and telemetry_drain_enabled:
                # Startup rollback and low-level pool tests have no CohortRSS
                # owner.  Discarding their non-acceptance telemetry still
                # prevents a feeder deadlock.
                telemetry_transport = getattr(
                    self,
                    "telemetry_queue",
                    None,
                )
                if telemetry_transport is not None:
                    while True:
                        try:
                            telemetry_transport.get_nowait()
                        except queue.Empty:
                            break
                        except BaseException as exc:
                            telemetry_drain_enabled = False
                            progress_failures.append(
                                (
                                    "worker shutdown telemetry discard",
                                    exc,
                                )
                            )
                            break

        while True:
            make_progress()
            live = [
                record
                for record in self.records
                if record.process.is_alive()
            ]
            try:
                queue_snapshot = self.budget.snapshot(deadline=deadline)
            except BaseException as exc:
                queue_accounting_readable = False
                progress_failures.append(
                    ("worker shutdown queue accounting read", exc)
                )
                break
            if not live and _shutdown_queue_budget_is_clear(queue_snapshot):
                break
            now = time.monotonic()
            if now >= deadline:
                break
            remaining = max(0.0, deadline - now)
            if live:
                per_process_slice = min(
                    0.05 / len(live),
                    remaining / len(live),
                )
                for record in live:
                    record.process.join(timeout=per_process_slice)
            else:
                # A Queue.put() reserves accounting before its feeder exposes
                # the frame to get().  Keep polling that short handoff instead
                # of mistaking one empty read for complete queue ownership.
                time.sleep(min(0.01, remaining))
        make_progress()
        survivors = [
            record.worker_id
            for record in self.records
            if record.process.is_alive()
        ]
        if queue_accounting_readable:
            try:
                queue_snapshot = self.budget.snapshot(deadline=deadline)
            except BaseException as exc:
                progress_failures.append(
                    ("worker shutdown final queue accounting read", exc)
                )
            else:
                if not _shutdown_queue_budget_is_clear(queue_snapshot):
                    progress_failures.append(
                        (
                            "worker shutdown queue accounting",
                            RuntimeError(
                                "worker shutdown did not release queue ownership "
                                f"within {float(timeout_seconds):g} seconds: "
                                f"queued_items={queue_snapshot['queued_items']}, "
                                f"queued_bytes={queue_snapshot['queued_bytes']}, "
                                f"spill_bytes={queue_snapshot['spill_bytes']}"
                            ),
                        )
                    )
        if progress_failures:
            if survivors:
                progress_failures[0][1].add_note(
                    "workers still live after shutdown progress failure: "
                    + ",".join(str(worker_id) for worker_id in survivors)
                )
            _raise_cleanup_failures(None, progress_failures)
        return survivors

    def _close_transport(self) -> None:
        failures: _CleanupFailures = []
        try:
            queue_snapshot = self.budget.snapshot(
                deadline=time.monotonic() + 0.01
            )
        except BaseException as exc:
            queue_snapshot = None
            feeder_join_is_safe = False
            failures.append(
                ("worker queue accounting close check", exc)
            )
        else:
            feeder_join_is_safe = _shutdown_queue_budget_is_clear(
                queue_snapshot
            )
        if queue_snapshot is not None and not feeder_join_is_safe:
            failures.append(
                (
                    "worker queue feeder join safety",
                    RuntimeError(
                        "refusing unbounded worker queue feeder joins while "
                        "queue ownership remains: "
                        f"queued_items={queue_snapshot['queued_items']}, "
                        f"queued_bytes={queue_snapshot['queued_bytes']}, "
                        f"spill_bytes={queue_snapshot['spill_bytes']}"
                    ),
                )
            )
        for transport in (self.task_queue, self.result_queue):
            if not feeder_join_is_safe:
                _attempt_cleanup(
                    failures,
                    "worker queue feeder join cancellation",
                    transport.cancel_join_thread,
                )
            _attempt_cleanup(
                failures,
                "worker queue close",
                transport.close,
            )
            if feeder_join_is_safe:
                _attempt_cleanup(
                    failures,
                    "worker queue feeder join",
                    transport.join_thread,
                )
        _raise_cleanup_failures(None, failures)

    def _close_scratch(self) -> None:
        if self._scratch_fd is not None:
            scratch_fd = self._scratch_fd
            self._scratch_fd = None
            os.close(scratch_fd)

    def start(self) -> "WorkerPool":
        if self._started or self._closed:
            raise RuntimeError("worker pool cannot be started more than once")
        registry_workers: list[dict[str, Any]] = []
        registry_created = False
        starting_marker_created = False
        spawn_attempt_unproven = False
        scratch_ready = False
        try:
            if self._expected_scratch_identity is None:
                self._scratch_fd = open_or_create_anchored_directory(
                    self.run_scratch,
                    mode=0o700,
                )
                os.fchmod(self._scratch_fd, 0o700)
            else:
                self._scratch_fd = open_anchored_directory(self.run_scratch)
            self._scratch_identity = _object_identity(
                _validate_scratch_fd(
                    self._scratch_fd,
                    expected_identity=self._expected_scratch_identity,
                )
            )
            _verify_scratch_directory(
                self.run_scratch,
                self._scratch_fd,
                expected_identity=self._scratch_identity,
            )
            if self.spill_root == self.run_scratch:
                self._spill_root_identity = self._scratch_identity
            else:
                spill_root_fd = _open_scratch_directory(
                    self.spill_root,
                    expected_identity=self._expected_spill_root_identity,
                )
                try:
                    self._spill_root_identity = _object_identity(
                        _validate_scratch_fd(
                            spill_root_fd,
                            expected_identity=(
                                self._expected_spill_root_identity
                            ),
                        )
                    )
                    _verify_scratch_directory(
                        self.spill_root,
                        spill_root_fd,
                        expected_identity=self._spill_root_identity,
                    )
                finally:
                    os.close(spill_root_fd)
            if self._spill_root_identity is None:
                raise RuntimeError("worker spill-root identity is unavailable")
            scratch_ready = True
            for worker_id in range(self.workers):
                socket_name = f"w{worker_id}.sock"
                try:
                    os.stat(
                        socket_name,
                        dir_fd=self._scratch_fd,
                        follow_symlinks=False,
                    )
                except FileNotFoundError:
                    continue
                raise RuntimeError(
                    "worker control socket failed: preexisting endpoint "
                    f"{socket_name}"
                )
            preexisting_registry_fd = _open_private_registry_at(
                self._scratch_fd,
                missing_ok=True,
            )
            if preexisting_registry_fd is not None:
                os.close(preexisting_registry_fd)
                raise RuntimeError(
                    "worker registry already exists; authenticated recovery "
                    "is required before startup"
                )
            self._starting_marker_identity = _write_private_json(
                self.starting_marker_path,
                {
                    "schema_version": _STARTING_MARKER_SCHEMA,
                    "state": _STARTING_STATE,
                    "generation_nonce": self.generation_nonce,
                    "coordinator_pid": os.getpid(),
                    "scratch_device": self._scratch_identity[0],
                    "scratch_inode": self._scratch_identity[1],
                },
                scratch_identity=self._scratch_identity,
            )
            starting_marker_created = True
            for worker_id in range(self.workers):
                secret_hex = secrets.token_hex(32)
                exit_token_hex = secrets.token_hex(32)
                # Darwin's sockaddr_un path is limited to roughly one hundred
                # bytes.  The socket still lives under run scratch, while the
                # full generation nonce remains in the authenticated registry.
                socket_path = self.run_scratch / f"w{worker_id}.sock"
                child_control, parent_control = self.context.Pipe(duplex=True)
                process = self.context.Process(
                    target=_worker_main,
                    args=(
                        worker_id,
                        self.generation_nonce,
                        self.task_queue,
                        self.result_queue,
                        self.telemetry_queue,
                        child_control,
                        str(socket_path),
                        self._scratch_identity,
                        str(self.spill_root),
                        self._spill_root_identity,
                        secret_hex,
                        exit_token_hex,
                        self.queue_message_bytes,
                        self.budget,
                    ),
                    name=f"budoux-worker-{worker_id}",
                )
                record = WorkerRecord(
                    worker_id,
                    process,
                    parent_control,
                    socket_path,
                    secret_hex,
                    exit_token_hex,
                )
                try:
                    spawn_attempt_unproven = True
                    process.start()
                except BaseException as start_exc:
                    non_start_proven = False
                    try:
                        non_start_proven = (
                            process.pid is None and not process.is_alive()
                        )
                        spawn_attempt_unproven = not non_start_proven
                    except BaseException as proof_exc:
                        start_exc.add_note(
                            "proving the failed worker spawn did not start also "
                            f"failed: {type(proof_exc).__name__}: {proof_exc}"
                        )
                    if not non_start_proven:
                        # A spawn API may fail after creating a child.  Retain
                        # the complete process/pipe authority before any
                        # fallible cleanup so outer rollback can still attempt
                        # authenticated parent-control shutdown.
                        self.records.append(record)
                    cleanup_failures: _CleanupFailures = []
                    if non_start_proven:
                        _attempt_cleanup(
                            cleanup_failures,
                            "unstarted worker parent-control pipe close",
                            parent_control.close,
                        )
                    _attempt_cleanup(
                        cleanup_failures,
                        (
                            "unstarted worker child-control pipe close"
                            if non_start_proven
                            else "ambiguous worker child-control pipe close"
                        ),
                        child_control.close,
                    )
                    _raise_cleanup_failures(start_exc, cleanup_failures)
                    raise
                self.records.append(record)
                spawn_attempt_unproven = False
                # Once process.start() succeeds, append its complete authority
                # before any other fallible operation so rollback cannot lose
                # track of a live child.
                child_control.close()
                self._await_startup(record)
                registry_workers.append(_registry_worker_entry(record))
            self._registry_identity = _write_private_json(
                self.registry_path,
                {
                    "schema_version": REGISTRY_SCHEMA,
                    "state": _REGISTRY_RECOVERABLE,
                    "generation_nonce": self.generation_nonce,
                    "coordinator_pid": os.getpid(),
                    "scratch_device": self._scratch_identity[0],
                    "scratch_inode": self._scratch_identity[1],
                    "workers": registry_workers,
                },
                scratch_identity=self._scratch_identity,
            )
            registry_created = True
            _remove_private_starting_marker(
                self.starting_marker_path,
                scratch_identity=self._scratch_identity,
                marker_identity=self._starting_marker_identity,
                missing_ok=False,
            )
            starting_marker_created = False
            self._started = True
            return self
        except BaseException as exc:
            shutdown_failure: BaseException | None = None
            authority_failure: BaseException | None = None
            refusal_marker_created = False
            survivors: list[int] = []
            try:
                survivors = self._request_shutdown_and_wait(
                    RECOVERY_TIMEOUT_SECONDS
                )
            except BaseException as shutdown_exc:
                shutdown_failure = shutdown_exc
            abnormal = [
                (record.worker_id, record.process.exitcode)
                for record in self.records
                if record.process.exitcode not in (None, 0)
            ]
            endpoint_failures: _CleanupFailures = []
            exit_proofs: list[tuple[str, int]] = []
            if (
                not survivors
                and shutdown_failure is None
                and scratch_ready
                and self._scratch_fd is not None
            ):
                for record in self.records:
                    if record.endpoint_identity is not None:
                        try:
                            current_endpoint = _inspect_socket_at(
                                self._scratch_fd,
                                record.socket_path.name,
                                missing_ok=True,
                            )
                            if current_endpoint is None:
                                exit_proofs.append(
                                    _validate_exit_tombstone_at(
                                        self._scratch_fd,
                                        generation_nonce=self.generation_nonce,
                                        worker_id=record.worker_id,
                                        endpoint_identity=_object_identity(
                                            record.endpoint_identity
                                        ),
                                        exit_token_sha256=(
                                            _exit_token_commitment(
                                                record.exit_token_hex
                                            )
                                        ),
                                    )
                                )
                            else:
                                _unlink_expected_socket_at(
                                    self._scratch_fd,
                                    record.socket_path.name,
                                    record.endpoint_identity,
                                    missing_ok=False,
                                )
                        except BaseException as endpoint_exc:
                            endpoint_failures.append(
                                (
                                    "startup rollback endpoint proof for worker "
                                    f"{record.worker_id}",
                                    endpoint_exc,
                                )
                            )
                        continue
                    try:
                        unrecorded_endpoint = _inspect_socket_at(
                            self._scratch_fd,
                            record.socket_path.name,
                            missing_ok=True,
                        )
                    except BaseException as endpoint_exc:
                        endpoint_failures.append(
                            (
                                "startup rollback endpoint inspection for "
                                f"worker {record.worker_id}",
                                endpoint_exc,
                            )
                        )
                    else:
                        endpoint_failures.append(
                            (
                                "startup rollback endpoint authority for "
                                f"worker {record.worker_id}",
                                RuntimeError(
                                    "worker endpoint creation cannot be ruled "
                                    "out without a readiness-inspected identity"
                                    + (
                                        "; a canonical endpoint remains"
                                        if unrecorded_endpoint is not None
                                        else ""
                                    )
                                ),
                            )
                        )
            rollback_uncertain = bool(
                spawn_attempt_unproven
                or survivors
                or shutdown_failure is not None
                or endpoint_failures
            )
            authority_is_complete = all(
                record.endpoint_identity is not None for record in self.records
            )
            authority_workers = (
                [
                    _registry_worker_entry(record)
                    for record in self.records
                ]
                if authority_is_complete
                else []
            )
            if (
                rollback_uncertain
                and scratch_ready
                and not registry_created
                and self.records
            ):
                assert self._scratch_identity is not None
                try:
                    if authority_is_complete:
                        authority_value = {
                            "schema_version": REGISTRY_SCHEMA,
                            "state": _REGISTRY_RECOVERABLE,
                            "generation_nonce": self.generation_nonce,
                            "coordinator_pid": os.getpid(),
                            "scratch_device": self._scratch_identity[0],
                            "scratch_inode": self._scratch_identity[1],
                            "workers": authority_workers,
                        }
                    else:
                        authority_value = {
                            "schema_version": REGISTRY_SCHEMA,
                            "state": _REGISTRY_MANUAL_REFUSAL,
                            "refusal_reason": (
                                _REGISTRY_INCOMPLETE_AUTHORITY
                            ),
                            "generation_nonce": self.generation_nonce,
                            "coordinator_pid": os.getpid(),
                            "scratch_device": self._scratch_identity[0],
                            "scratch_inode": self._scratch_identity[1],
                        }
                    self._registry_identity = _write_private_json(
                        self.registry_path,
                        authority_value,
                        scratch_identity=self._scratch_identity,
                    )
                    registry_created = True
                    refusal_marker_created = not authority_is_complete
                except BaseException as authority_exc:
                    authority_failure = authority_exc
            if refusal_marker_created:
                authority_status = (
                    "durable incomplete-authority refusal marker retained"
                )
            elif registry_created:
                authority_status = "worker registry retained for recovery"
            elif starting_marker_created:
                authority_status = (
                    "durable worker-startup refusal marker retained"
                )
            elif authority_failure is not None:
                authority_status = (
                    "durable worker authority could not be persisted; "
                    "in-memory worker authority retained on the pool"
                )
            else:
                authority_status = (
                    "in-memory worker authority retained on the pool"
                )
            cleanup_failure: BaseException | None = None
            if (
                not rollback_uncertain
                and scratch_ready
            ):
                try:
                    _cleanup_generation_spills(
                        self.spill_root,
                        self.generation_nonce,
                        scratch_identity=self._spill_root_identity,
                    )
                    if starting_marker_created and registry_created:
                        _remove_private_starting_marker(
                            self.starting_marker_path,
                            scratch_identity=self._scratch_identity,
                            marker_identity=self._starting_marker_identity,
                            missing_ok=False,
                        )
                        starting_marker_created = False
                    if registry_created:
                        _remove_private_registry(
                            self.registry_path,
                            scratch_identity=self._scratch_identity,
                            registry_identity=self._registry_identity,
                            missing_ok=False,
                        )
                        registry_created = False
                    proofs_to_remove = exit_proofs
                    exit_proofs = []
                    for proof in proofs_to_remove:
                        try:
                            _remove_validated_exit_tombstone_at(
                                self._scratch_fd,
                                proof,
                                missing_ok=True,
                            )
                        except BaseException:
                            # With no registry authority remaining, these
                            # generation-bound proofs are harmless residue.
                            pass
                    if starting_marker_created:
                        _remove_private_starting_marker(
                            self.starting_marker_path,
                            scratch_identity=self._scratch_identity,
                            marker_identity=self._starting_marker_identity,
                            missing_ok=False,
                        )
                        starting_marker_created = False
                except BaseException as filesystem_exc:
                    cleanup_failure = filesystem_exc
            for _, proof_fd in exit_proofs:
                try:
                    os.close(proof_fd)
                except BaseException as proof_close_exc:
                    if cleanup_failure is None:
                        cleanup_failure = proof_close_exc
            exit_proofs.clear()
            local_failure: BaseException | None = None
            try:
                self._close_transport()
            except BaseException as transport_exc:
                local_failure = transport_exc
            finally:
                if not (
                    rollback_uncertain
                    and (not registry_created or refusal_marker_created)
                ):
                    self.records.clear()
                self._outstanding.clear()
                self._closed = True
                try:
                    self._close_scratch()
                except BaseException as scratch_exc:
                    if local_failure is None:
                        local_failure = scratch_exc
            if survivors:
                joined = ", ".join(str(value) for value in survivors)
                failure = RuntimeError(
                    "worker-pool startup failed and authenticated parent-control "
                    f"shutdown did not stop workers {joined} within "
                    f"{RECOVERY_TIMEOUT_SECONDS:g} seconds; manual cleanup is "
                    f"required; {authority_status}"
                )
                if authority_failure is not None:
                    failure.add_note(
                        "emergency worker authority publication also failed: "
                        f"{type(authority_failure).__name__}: "
                        f"{authority_failure}"
                    )
                raise failure from exc
            if shutdown_failure is not None:
                failure = RuntimeError(
                    "worker-pool startup cleanup could not prove that the "
                    "worker cohort stopped; manual cleanup is required; "
                    + authority_status
                )
                failure.add_note(
                    "authenticated shutdown also failed: "
                    f"{type(shutdown_failure).__name__}: {shutdown_failure}"
                )
                if authority_failure is not None:
                    failure.add_note(
                        "emergency worker authority publication also failed: "
                        f"{type(authority_failure).__name__}: "
                        f"{authority_failure}"
                    )
                raise failure from exc
            if endpoint_failures:
                detail = ", ".join(
                    f"worker {worker_id} status {exitcode}"
                    for worker_id, exitcode in abnormal
                )
                failure = RuntimeError(
                    "worker-pool startup rollback could not prove exact control "
                    "endpoint cleanup; manual cleanup is required"
                    + (f" after abnormal exits ({detail})" if detail else "")
                    + f"; {authority_status}"
                )
                if authority_failure is not None:
                    failure.add_note(
                        "emergency worker authority publication also failed: "
                        f"{type(authority_failure).__name__}: "
                        f"{authority_failure}"
                    )
                for label, endpoint_failure in endpoint_failures:
                    failure.add_note(
                        f"{label} also failed: "
                        f"{type(endpoint_failure).__name__}: "
                        f"{endpoint_failure}"
                    )
                raise failure from exc
            if cleanup_failure is not None:
                raise cleanup_failure from exc
            if local_failure is not None:
                raise local_failure from exc
            raise

    def submit(self, operation: str, payload: dict[str, Any]) -> int:
        if not self._started or self._closed:
            raise RuntimeError("worker pool is not running")
        if not isinstance(operation, str) or not operation:
            raise ValueError("worker operation must be a nonempty string")
        if not isinstance(payload, dict):
            raise ValueError("worker payload must be an object")
        if len(self._outstanding) >= self.workers + self.queue_capacity_items:
            raise ValueError(
                "outstanding tasks exceed the active-worker and queued-item "
                "bounds; collect results before submitting more"
            )
        task_id = self._task_counter
        task = {
            "schema_version": 1,
            "task_id": task_id,
            "operation": operation,
            "payload": payload,
        }
        _enqueue_message(
            self.task_queue,
            task,
            direction="task",
            run_scratch=self.spill_root,
            generation_nonce=self.generation_nonce,
            queue_message_bytes=self.queue_message_bytes,
            budget=self.budget,
            cancelled=self._cohort_unavailable,
            wait_for_capacity=False,
            scratch_identity=self._spill_root_identity,
        )
        self._task_counter += 1
        self._outstanding.add(task_id)
        return task_id

    def collect(self, expected_task_ids: Iterable[int]) -> dict[int, dict[str, Any]]:
        requested = list(expected_task_ids)
        pending = set(requested)
        if len(pending) != len(requested):
            raise ValueError("duplicate expected task IDs")
        if not pending.issubset(self._outstanding):
            raise ValueError("cannot collect unknown or already collected task IDs")
        results: dict[int, dict[str, Any]] = {}
        while pending:
            completed = self.collect_one(pending, timeout=5.0)
            if completed is None:
                continue
            task_id, result = completed
            pending.remove(task_id)
            results[task_id] = result
        return results

    def collect_one(
        self,
        expected_task_ids: Iterable[int],
        *,
        timeout: float,
    ) -> tuple[int, dict[str, Any]] | None:
        """Collect one expected result, or return ``None`` after ``timeout``.

        A coordinator uses this bounded poll while task publication is under
        byte pressure.  Consuming an already-published result is essential:
        task and result spills intentionally share one hard capacity, so
        blocking only on task publication could otherwise wait for bytes that
        only the coordinator can release.
        """

        requested = list(expected_task_ids)
        pending = set(requested)
        if len(pending) != len(requested):
            raise ValueError("duplicate expected task IDs")
        if not pending:
            raise ValueError("at least one expected task ID is required")
        if not pending.issubset(self._outstanding):
            raise ValueError("cannot collect unknown or already collected task IDs")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout < 0.0
        ):
            raise ValueError("result collection timeout must be nonnegative")
        try:
            result = _dequeue_message(
                self.result_queue,
                direction="result",
                run_scratch=self.spill_root,
                generation_nonce=self.generation_nonce,
                queue_message_bytes=self.queue_message_bytes,
                budget=self.budget,
                timeout=float(timeout),
                scratch_identity=self._spill_root_identity,
            )
        except queue.Empty:
            failed = [
                record
                for record in self.records
                if record.process.exitcode is not None
            ]
            if failed:
                detail = ", ".join(
                    f"worker {record.worker_id} exit={record.process.exitcode}"
                    for record in failed
                )
                raise RuntimeError(
                    f"worker exited before publishing results: {detail}"
                )
            return None
        if result.get("schema_version") != 1:
            raise RuntimeError("worker result has an unsupported schema")
        if type(result.get("task_id")) is not int:
            raise RuntimeError("worker result has an invalid task ID")
        task_id = int(result["task_id"])
        if task_id not in pending:
            raise RuntimeError(f"unexpected or duplicate worker result {task_id}")
        self._outstanding.remove(task_id)
        return task_id, result

    def close(
        self,
        *,
        progress_callback: Callable[[], Any] | None = None,
    ) -> None:
        if self._closed:
            return
        primary_error: BaseException | None = None
        survivors: list[int] = []
        try:
            survivors = self._request_shutdown_and_wait(
                NORMAL_SHUTDOWN_TIMEOUT_SECONDS,
                progress_callback,
            )
        except BaseException as exc:
            primary_error = exc
        abnormal: list[tuple[int, int | None]] = []
        if primary_error is None and survivors:
            joined = ", ".join(str(value) for value in survivors)
            # Never signal a process based only on its PID.  A live worker here
            # is an integrity refusal for the caller to report.
            primary_error = RuntimeError(
                f"authenticated workers {joined} did not exit within "
                f"{NORMAL_SHUTDOWN_TIMEOUT_SECONDS:g} seconds"
            )
        elif primary_error is None:
            abnormal = [
                (record.worker_id, record.process.exitcode)
                for record in self.records
                if record.process.exitcode not in (None, 0)
            ]
            if abnormal:
                detail = ", ".join(
                    f"worker {worker_id} status {exitcode}"
                    for worker_id, exitcode in abnormal
                )
                primary_error = RuntimeError(
                    f"worker cohort exited abnormally: {detail}; worker "
                    "registry retained for authenticated recovery"
                )

        cleanup_failures: _CleanupFailures = []
        exit_proofs: list[tuple[str, int]] = []
        # An abnormal or incompletely stopped cohort may have failed while
        # removing its authenticated endpoint.  Retain the registry (and spill
        # ownership metadata) so recovery never loses the authority needed to
        # inspect and remove an exact stale endpoint.
        if primary_error is None and self._started:
            if self._scratch_fd is None:
                cleanup_failures.append(
                    (
                        "worker exit-proof validation",
                        RuntimeError("worker scratch descriptor is unavailable"),
                    )
                )
            else:
                for record in self.records:
                    if record.endpoint_identity is None:
                        cleanup_failures.append(
                            (
                                f"worker {record.worker_id} exit-proof validation",
                                RuntimeError(
                                    "readiness-inspected endpoint identity is "
                                    "unavailable"
                                ),
                            )
                        )
                        continue
                    try:
                        exit_proofs.append(
                            _validate_exit_tombstone_at(
                                self._scratch_fd,
                                generation_nonce=self.generation_nonce,
                                worker_id=record.worker_id,
                                endpoint_identity=_object_identity(
                                    record.endpoint_identity
                                ),
                                exit_token_sha256=_exit_token_commitment(
                                    record.exit_token_hex
                                ),
                            )
                        )
                    except BaseException as proof_exc:
                        cleanup_failures.append(
                            (
                                f"worker {record.worker_id} exit-proof validation",
                                proof_exc,
                            )
                        )
            if not cleanup_failures:
                _attempt_cleanup(
                    cleanup_failures,
                    "worker generation spill cleanup",
                    lambda: _cleanup_generation_spills(
                        self.spill_root,
                        self.generation_nonce,
                        scratch_identity=self._spill_root_identity,
                    ),
                )
            if not cleanup_failures:
                _attempt_cleanup(
                    cleanup_failures,
                    "worker registry cleanup",
                    lambda: _remove_private_registry(
                        self.registry_path,
                        scratch_identity=self._scratch_identity,
                        registry_identity=self._registry_identity,
                        missing_ok=False,
                    ),
                )
                if not cleanup_failures:
                    proofs_to_remove = exit_proofs
                    exit_proofs = []
                    assert self._scratch_fd is not None
                    for proof in proofs_to_remove:
                        try:
                            _remove_validated_exit_tombstone_at(
                                self._scratch_fd,
                                proof,
                                missing_ok=True,
                            )
                        except BaseException:
                            # The registry is already exactly absent.  A
                            # generation-bound proof is now harmless residue.
                            pass
        elif abnormal and not survivors and self._started:
            if self._scratch_fd is None or self._scratch_identity is None:
                cleanup_failures.append(
                    (
                        "joined worker exit-proof publication",
                        RuntimeError("worker scratch authority is unavailable"),
                    )
                )
            else:
                for record in self.records:
                    try:
                        exit_proofs.append(
                            _prove_joined_worker_exit_at(
                                self._scratch_fd,
                                record,
                                generation_nonce=self.generation_nonce,
                                scratch_path=self.run_scratch,
                                scratch_identity=self._scratch_identity,
                            )
                        )
                    except BaseException as proof_exc:
                        cleanup_failures.append(
                            (
                                "joined worker exit-proof publication for "
                                f"worker {record.worker_id}",
                                proof_exc,
                            )
                        )
        for _, proof_fd in exit_proofs:
            _attempt_cleanup(
                cleanup_failures,
                "worker exit-proof descriptor close",
                lambda proof_fd=proof_fd: os.close(proof_fd),
            )
        _attempt_cleanup(
            cleanup_failures,
            "worker queue transport close",
            self._close_transport,
        )
        self.records.clear()
        self._outstanding.clear()
        self._closed = True
        _attempt_cleanup(
            cleanup_failures,
            "worker scratch descriptor close",
            self._close_scratch,
        )
        _raise_cleanup_failures(primary_error, cleanup_failures)
        if primary_error is not None:
            raise primary_error

    def occupancy(self) -> dict[str, int]:
        """Return noncanonical operational queue telemetry."""

        return self.budget.snapshot()

    def __enter__(self) -> "WorkerPool":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


def _read_line(sock: socket.socket, limit: int = 4096) -> bytes:
    data = b""
    while not data.endswith(b"\n") and len(data) <= limit:
        block = sock.recv(4096)
        if not block:
            break
        data += block
    return data


def _connect_relative(
    client: socket.socket,
    socket_path: Path,
    *,
    directory_fd: int | None = None,
    expected_scratch_identity: tuple[int, int] | None = None,
    expected_endpoint: os.stat_result | None = None,
) -> None:
    """Connect by basename from an anchored fd without a long AF_UNIX path."""

    target = Path(os.path.abspath(socket_path))
    _validate_socket_name(target.name)
    owned_directory_fd = directory_fd is None
    parent_fd = (
        _open_scratch_directory(
            target.parent,
            expected_identity=expected_scratch_identity,
        )
        if directory_fd is None
        else directory_fd
    )
    assert parent_fd is not None
    try:
        _verify_scratch_directory(
            target.parent,
            parent_fd,
            expected_identity=expected_scratch_identity,
        )
        before = _inspect_socket_at(parent_fd, target.name)
        assert before is not None
        if (
            expected_endpoint is not None
            and not _same_object(before, expected_endpoint)
        ):
            raise RuntimeError("worker control endpoint identity changed")
        connect_error: BaseException | None = None
        with _CWD_SOCKET_LOCK:
            saved = os.open(
                ".",
                os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            )
            try:
                os.fchdir(parent_fd)
                try:
                    client.connect(target.name)
                except BaseException as exc:
                    connect_error = exc
            finally:
                os.fchdir(saved)
                os.close(saved)
        after = _inspect_socket_at(
            parent_fd,
            target.name,
            missing_ok=connect_error is not None,
        )
        if after is not None and not _same_object(before, after):
            raise RuntimeError(
                "worker control endpoint changed during connection"
            )
        _verify_scratch_directory(
            target.parent,
            parent_fd,
            expected_identity=expected_scratch_identity,
        )
        if connect_error is not None:
            raise connect_error
    finally:
        if owned_directory_fd:
            os.close(parent_fd)


def _read_registry(
    registry_fd: int,
    directory_fd: int,
    registry_path: Path,
    *,
    scratch_identity: tuple[int, int],
) -> dict[str, Any]:
    size = os.fstat(registry_fd).st_size
    if size > _MAX_REGISTRY_BYTES:
        raise RuntimeError("worker registry exceeds its bounded size")
    content = bytearray()
    while len(content) < size:
        block = os.read(registry_fd, min(8192, size - len(content)))
        if not block:
            raise RuntimeError("worker registry is truncated")
        content.extend(block)
    if os.read(registry_fd, 1):
        raise RuntimeError("worker registry grew during read")
    verify_named_object(
        directory_fd,
        _REGISTRY_NAME,
        registry_fd,
        description="worker registry",
    )
    _verify_scratch_directory(
        registry_path.parent,
        directory_fd,
        expected_identity=scratch_identity,
    )
    try:
        registry = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("worker registry is not valid UTF-8 JSON") from exc
    if not isinstance(registry, dict) or _compact_json(registry) != bytes(content):
        raise RuntimeError("worker registry is not canonical JSON")
    return registry


def _validate_starting_marker(
    marker_fd: int,
    directory_fd: int,
    marker_path: Path,
    *,
    expected_scratch_identity: tuple[int, int],
) -> dict[str, Any]:
    size = os.fstat(marker_fd).st_size
    if size <= 0 or size > _MAX_REGISTRY_BYTES:
        raise RuntimeError("worker starting marker has an invalid size")
    content = bytearray()
    while len(content) < size:
        block = os.read(marker_fd, min(8192, size - len(content)))
        if not block:
            raise RuntimeError("worker starting marker is truncated")
        content.extend(block)
    if os.read(marker_fd, 1):
        raise RuntimeError("worker starting marker grew during read")
    verify_named_object(
        directory_fd,
        _STARTING_MARKER_NAME,
        marker_fd,
        description="worker starting marker",
    )
    _verify_scratch_directory(
        marker_path.parent,
        directory_fd,
        expected_identity=expected_scratch_identity,
    )
    try:
        marker = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "worker starting marker is not valid UTF-8 JSON"
        ) from exc
    if (
        not isinstance(marker, dict)
        or _compact_json(marker) != bytes(content)
        or set(marker)
        != {
            "coordinator_pid",
            "generation_nonce",
            "schema_version",
            "scratch_device",
            "scratch_inode",
            "state",
        }
        or marker.get("schema_version") != _STARTING_MARKER_SCHEMA
        or marker.get("state") != _STARTING_STATE
        or not isinstance(marker.get("generation_nonce"), str)
        or not _GENERATION_NONCE.fullmatch(marker["generation_nonce"])
        or type(marker.get("coordinator_pid")) is not int
        or marker["coordinator_pid"] <= 0
        or type(marker.get("scratch_device")) is not int
        or marker["scratch_device"] < 0
        or type(marker.get("scratch_inode")) is not int
        or marker["scratch_inode"] <= 0
        or (
            int(marker["scratch_device"]),
            int(marker["scratch_inode"]),
        )
        != expected_scratch_identity
    ):
        raise RuntimeError(
            "worker starting marker is invalid or does not match scratch"
        )
    return marker


def _validate_registry(
    registry: dict[str, Any],
    registry_path: Path,
    *,
    expected_scratch_identity: tuple[int, int],
) -> list[dict[str, Any]]:
    common_fields = {
        "coordinator_pid",
        "generation_nonce",
        "scratch_device",
        "scratch_inode",
        "schema_version",
        "state",
    }
    state = registry.get("state")
    if state == _REGISTRY_RECOVERABLE:
        expected_fields = common_fields | {"workers"}
    elif state == _REGISTRY_MANUAL_REFUSAL:
        expected_fields = common_fields | {"refusal_reason"}
    else:
        expected_fields = common_fields
    if set(registry) != expected_fields:
        raise RuntimeError("worker registry has invalid fields")
    if registry["schema_version"] != REGISTRY_SCHEMA:
        raise RuntimeError("unsupported worker registry schema")
    if (
        not isinstance(registry["generation_nonce"], str)
        or not _GENERATION_NONCE.fullmatch(registry["generation_nonce"])
    ):
        raise RuntimeError("worker registry has an invalid generation")
    coordinator_pid = registry["coordinator_pid"]
    if type(coordinator_pid) is not int or coordinator_pid <= 0:
        raise RuntimeError("worker registry has an invalid coordinator PID")
    if (
        type(registry["scratch_device"]) is not int
        or registry["scratch_device"] < 0
        or type(registry["scratch_inode"]) is not int
        or registry["scratch_inode"] <= 0
        or (
            int(registry["scratch_device"]),
            int(registry["scratch_inode"]),
        )
        != expected_scratch_identity
    ):
        raise RuntimeError(
            "worker registry does not match the durable scratch identity"
        )
    if state == _REGISTRY_MANUAL_REFUSAL:
        if registry["refusal_reason"] != _REGISTRY_INCOMPLETE_AUTHORITY:
            raise RuntimeError(
                "worker registry has an invalid manual-cleanup refusal"
            )
        raise RuntimeError(
            "worker registry records incomplete endpoint authority; "
            "manual cleanup is required"
        )
    if state != _REGISTRY_RECOVERABLE:
        raise RuntimeError("worker registry has an invalid recovery state")
    workers = registry["workers"]
    if not isinstance(workers, list) or len(workers) > 4096:
        raise RuntimeError("worker registry has an invalid worker cohort")
    observed_ids: set[int] = set()
    parent = Path(os.path.abspath(registry_path.parent))
    for entry in workers:
        if not isinstance(entry, dict) or set(entry) != {
            "exit_token_sha256",
            "pid",
            "secret_hex",
            "socket_device",
            "socket_inode",
            "socket_path",
            "worker_id",
        }:
            raise RuntimeError("worker registry has invalid worker fields")
        worker_id = entry["worker_id"]
        pid = entry["pid"]
        secret_hex = entry["secret_hex"]
        exit_token_sha256 = entry["exit_token_sha256"]
        socket_device = entry["socket_device"]
        socket_inode = entry["socket_inode"]
        if (
            type(worker_id) is not int
            or worker_id < 0
            or worker_id in observed_ids
            or type(pid) is not int
            or pid <= 0
            or not isinstance(secret_hex, str)
            or not _SECRET_HEX.fullmatch(secret_hex)
            or not isinstance(exit_token_sha256, str)
            or not _SECRET_HEX.fullmatch(exit_token_sha256)
            or type(socket_device) is not int
            or socket_device < 0
            or type(socket_inode) is not int
            or socket_inode <= 0
        ):
            raise RuntimeError("worker registry has an invalid worker entry")
        observed_ids.add(worker_id)
        expected_path = parent / f"w{worker_id}.sock"
        if (
            not isinstance(entry["socket_path"], str)
            or "\x00" in entry["socket_path"]
            or entry["socket_path"] != str(expected_path)
        ):
            raise RuntimeError("worker registry contains an unsafe socket path")
    if observed_ids != set(range(len(workers))):
        raise RuntimeError("worker registry worker IDs are not contiguous")
    return workers


def _open_recovery_scratch(
    path: Path,
    *,
    expected_identity: tuple[int, int],
) -> int | None:
    target = Path(os.path.abspath(path))
    if target.name in {"", ".", ".."}:
        raise RuntimeError("worker scratch recovery path is unsafe")
    parent_fd = open_anchored_directory(target.parent)
    child_fd: int | None = None
    try:
        try:
            before = os.stat(
                target.name,
                dir_fd=parent_fd,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return None
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
            raise RuntimeError("worker scratch recovery path is unsafe")
        if _object_identity(before) != expected_identity:
            raise RuntimeError(
                "worker scratch recovery path does not match its durable identity"
            )
        child_fd = os.open(
            target.name,
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
            dir_fd=parent_fd,
        )
        opened = os.fstat(child_fd)
        if not _same_object(before, opened):
            raise RuntimeError("worker scratch changed while opening")
        if _object_identity(opened) != expected_identity:
            raise RuntimeError(
                "worker scratch recovery path does not match its durable identity"
            )
        verify_named_object(
            parent_fd,
            target.name,
            child_fd,
            description="worker scratch directory",
        )
        verify_anchored_directory(
            target,
            child_fd,
            description="worker scratch directory",
        )
        result = child_fd
        child_fd = None
        return result
    finally:
        if child_fd is not None:
            os.close(child_fd)
        os.close(parent_fd)


def recover_registered_workers(
    registry_path: Path,
    *,
    expected_scratch_identity: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Authenticate and stop survivors rooted in a durable scratch identity."""

    target = Path(os.path.abspath(registry_path))
    if target.name != _REGISTRY_NAME:
        raise RuntimeError("worker registry recovery name is unsafe")
    if expected_scratch_identity is None:
        if target.parent.name != "scratch":
            raise RuntimeError(
                "standalone worker recovery requires an explicit durable "
                "scratch identity"
            )
        from .runfiles import load_run_manifest, run_scratch_identity

        expected_scratch_identity = run_scratch_identity(
            load_run_manifest(target.parent.parent)
        )
    scratch_identity = _validated_expected_scratch_identity(
        expected_scratch_identity
    )
    directory_fd = _open_recovery_scratch(
        target.parent,
        expected_identity=scratch_identity,
    )
    if directory_fd is None:
        raise RuntimeError(
            "durably identified worker scratch is missing; survivor recovery "
            "cannot be proven complete"
        )
    registry_fd: int | None = None
    starting_marker_fd: int | None = None
    exit_proofs: list[tuple[str, int]] = []
    try:
        _validate_scratch_fd(
            directory_fd,
            expected_identity=scratch_identity,
        )
        starting_marker_fd = _open_private_starting_marker_at(
            directory_fd,
            missing_ok=True,
        )
        starting_marker: dict[str, Any] | None = None
        if starting_marker_fd is not None:
            starting_marker = _validate_starting_marker(
                starting_marker_fd,
                directory_fd,
                target.parent / _STARTING_MARKER_NAME,
                expected_scratch_identity=scratch_identity,
            )
        registry_fd = _open_private_registry_at(
            directory_fd,
            missing_ok=True,
        )
        if registry_fd is None:
            if starting_marker is not None:
                raise RuntimeError(
                    "worker startup marker is retained without complete "
                    "endpoint authority; manual cleanup is required"
                )
            verify_anchored_directory(
                target.parent,
                directory_fd,
                description="empty worker scratch root",
            )
            return {"schema_version": 1, "registered": 0, "stopped": 0}
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        registry = _read_registry(
            registry_fd,
            directory_fd,
            target,
            scratch_identity=scratch_identity,
        )
        workers = _validate_registry(
            registry,
            target,
            expected_scratch_identity=scratch_identity,
        )
        generation_nonce = str(registry["generation_nonce"])
        if starting_marker is not None:
            if starting_marker["generation_nonce"] != generation_nonce:
                raise RuntimeError(
                    "worker startup marker and registry generations differ; "
                    "manual cleanup is required"
                )
            assert starting_marker_fd is not None
            _unlink_opened_object_at(
                directory_fd,
                _STARTING_MARKER_NAME,
                starting_marker_fd,
                description="worker starting marker",
                missing_ok=False,
            )
            os.close(starting_marker_fd)
            starting_marker_fd = None
            _verify_scratch_directory(
                target.parent,
                directory_fd,
                expected_identity=scratch_identity,
            )
        stopped = 0
        for entry in workers:
            worker_id = int(entry["worker_id"])
            socket_name = f"w{worker_id}.sock"
            registered_endpoint_identity = (
                int(entry["socket_device"]),
                int(entry["socket_inode"]),
            )
            endpoint = _inspect_socket_at(
                directory_fd,
                socket_name,
                missing_ok=True,
            )
            if endpoint is None:
                proof = _wait_for_exit_tombstone_at(
                    directory_fd,
                    generation_nonce=generation_nonce,
                    worker_id=worker_id,
                    endpoint_identity=registered_endpoint_identity,
                    exit_token_sha256=str(entry["exit_token_sha256"]),
                    deadline=time.monotonic() + RECOVERY_TIMEOUT_SECONDS,
                    timeout_message=(
                        f"worker {worker_id} endpoint is missing without an "
                        "authenticated exit tombstone"
                    ),
                )
                exit_proofs.append(proof)
                continue
            if _object_identity(endpoint) != registered_endpoint_identity:
                raise RuntimeError(
                    "worker control endpoint does not match its registered "
                    "identity"
                )
            challenge = secrets.token_bytes(32)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                    client.settimeout(2.0)
                    _connect_relative(
                        client,
                        Path(entry["socket_path"]),
                        directory_fd=directory_fd,
                        expected_scratch_identity=scratch_identity,
                        expected_endpoint=endpoint,
                    )
                    client.sendall(
                        _compact_json({"challenge": challenge.hex()}) + b"\n"
                    )
                    response = json.loads(_read_line(client))
                    expected = hmac.new(
                        bytes.fromhex(entry["secret_hex"]),
                        challenge,
                        hashlib.sha256,
                    ).hexdigest()
                    if not hmac.compare_digest(
                        str(response.get("hmac_sha256", "")),
                        expected,
                    ):
                        raise RuntimeError("worker authentication failed")
                    client.sendall(b'{"command":"shutdown"}\n')
                    accepted = json.loads(_read_line(client))
                    if accepted != {"accepted": True}:
                        raise RuntimeError(
                            "worker refused authenticated shutdown"
                        )
                deadline = time.monotonic() + RECOVERY_TIMEOUT_SECONDS
                while True:
                    current = _inspect_socket_at(
                        directory_fd,
                        socket_name,
                        missing_ok=True,
                    )
                    if current is None:
                        break
                    if not _same_object(current, endpoint):
                        raise RuntimeError(
                            "worker control endpoint changed during shutdown"
                        )
                    if time.monotonic() >= deadline:
                        raise RuntimeError(
                            "authenticated worker did not close its endpoint"
                        )
                    time.sleep(0.05)
                proof = _wait_for_exit_tombstone_at(
                    directory_fd,
                    generation_nonce=generation_nonce,
                    worker_id=worker_id,
                    endpoint_identity=registered_endpoint_identity,
                    exit_token_sha256=str(entry["exit_token_sha256"]),
                    deadline=deadline,
                    timeout_message=(
                        "authenticated worker did not publish its exit "
                        "tombstone"
                    ),
                )
                exit_proofs.append(proof)
                _verify_scratch_directory(
                    target.parent,
                    directory_fd,
                    expected_identity=scratch_identity,
                )
                stopped += 1
            except ConnectionRefusedError:
                proof = _wait_for_exit_tombstone_at(
                    directory_fd,
                    generation_nonce=generation_nonce,
                    worker_id=worker_id,
                    endpoint_identity=registered_endpoint_identity,
                    exit_token_sha256=str(entry["exit_token_sha256"]),
                    deadline=time.monotonic() + RECOVERY_TIMEOUT_SECONDS,
                    timeout_message=(
                        "worker control endpoint refused recovery but no "
                        "authenticated exit proof appeared; endpoint and "
                        "registry are preserved for manual cleanup"
                    ),
                )
                exit_proofs.append(proof)
        verify_named_object(
            directory_fd,
            _REGISTRY_NAME,
            registry_fd,
            description="worker registry",
        )
        _verify_scratch_directory(
            target.parent,
            directory_fd,
            expected_identity=scratch_identity,
        )
        _unlink_opened_object_at(
            directory_fd,
            _REGISTRY_NAME,
            registry_fd,
            description="worker registry",
        )
        proofs_to_remove = exit_proofs
        exit_proofs = []
        for proof in proofs_to_remove:
            try:
                _remove_validated_exit_tombstone_at(
                    directory_fd,
                    proof,
                    missing_ok=True,
                )
            except BaseException:
                # Once the exact registry is absent, a generation-bound proof
                # is non-authoritative residue and cleanup is best effort.
                pass
        return {
            "schema_version": 1,
            "registered": len(workers),
            "stopped": stopped,
        }
    finally:
        for _, proof_fd in exit_proofs:
            os.close(proof_fd)
        if registry_fd is not None:
            os.close(registry_fd)
        if starting_marker_fd is not None:
            os.close(starting_marker_fd)
        os.close(directory_fd)
