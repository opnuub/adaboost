from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from pathlib import Path

import pipeline as launcher


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PIPELINE = PROJECT_ROOT / "pipeline.py"


def _close_lock(lock_fd: int) -> None:
    fcntl.flock(lock_fd, fcntl.LOCK_UN)
    os.close(lock_fd)


def test_public_resume_rejects_an_already_held_writer_lock(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "concurrent-resume-run"
    run_dir.mkdir(mode=0o700)
    lock_fd, _ = launcher._acquire_lock(
        run_dir,
        shared=False,
        command="resume",
    )
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(PIPELINE),
                "resume",
                "--run-dir",
                str(run_dir),
            ],
            cwd=PROJECT_ROOT,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="strict",
            timeout=5,
            check=False,
        )
    finally:
        _close_lock(lock_fd)

    assert completed.returncode == 4
    assert completed.stdout == ""
    assert completed.stderr == (
        "error: sibling writer lock is already held; "
        "concurrent resume is rejected\n"
    )
    assert not tuple(
        demo_workspace.glob(f".invoke-{run_dir.name}-*")
    )


def test_verify_locks_remain_shared(
    demo_workspace: Path,
) -> None:
    run_dir = demo_workspace / "shared-verify-run"
    run_dir.mkdir(mode=0o700)
    first_fd, first_path = launcher._acquire_lock(
        run_dir,
        shared=True,
        command="verify",
    )
    second_fd: int | None = None
    try:
        second_fd, second_path = launcher._acquire_lock(
            run_dir,
            shared=True,
            command="verify",
        )
        assert second_path == first_path
        assert os.fstat(second_fd).st_ino == os.fstat(first_fd).st_ino
    finally:
        if second_fd is not None:
            _close_lock(second_fd)
        _close_lock(first_fd)
