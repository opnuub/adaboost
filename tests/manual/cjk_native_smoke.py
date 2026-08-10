#!/usr/bin/env python3
"""Opt-in two-round smoke test for both native CJK RadID workflows.

This is intentionally a manual test: it requires the local ``ada`` and
CUDA-enabled ``budoux`` environments plus the isolated BudouX demo worktree.
All generated data, caches, logs, and models live under a temporary directory
that is removed after the final JSON result is printed.

Run from the repository root with::

    /home/kali/miniconda3/envs/ada/bin/python tests/manual/cjk_native_smoke.py
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from budoux_pipeline.feature_contracts import (
    INVALID_CONTEXT,
    get_cjk_radid_features,
)
from budoux_pipeline.records import serialize_record


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PIPELINE = PROJECT_ROOT / "pipeline.py"
BUDOUX_ROOT = PROJECT_ROOT / "runs" / "budoux-cjk-radid-demo"
BUDOUX_PYTHON = Path("/home/kali/miniconda3/envs/budoux/bin/python")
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


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _environment(root: Path, label: str, *, gpu: bool) -> dict[str, str]:
    owned = root / "process-environment" / label
    paths = {
        "TEMP": owned / "tmp",
        "TMP": owned / "tmp",
        "TMPDIR": owned / "tmp",
        "XDG_CACHE_HOME": owned / "cache",
        "PYTHONPYCACHEPREFIX": owned / "pycache",
        "JAX_COMPILATION_CACHE_DIR": owned / "jax-cache",
        "CUDA_CACHE_PATH": owned / "cuda-cache",
    }
    for path in set(paths.values()):
        path.mkdir(parents=True, mode=0o700, exist_ok=True)
    environment = dict(os.environ)
    environment.update({key: str(value) for key, value in paths.items()})
    environment.update(
        {
            "JAX_ENABLE_X64": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
        }
    )
    if gpu:
        environment["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        environment.pop("JAX_PLATFORM_NAME", None)
        environment.pop("JAX_PLATFORMS", None)
    else:
        environment.update(
            {
                "JAX_PLATFORM_NAME": "cpu",
                "JAX_PLATFORMS": "cpu",
                "XLA_FLAGS": (
                    "--xla_cpu_multi_thread_eigen=false "
                    "intra_op_parallelism_threads=1"
                ),
            }
        )
        for key in THREAD_ENVIRONMENT:
            environment[key] = "1"
    return environment


def _run(
    arguments: Sequence[str],
    *,
    cwd: Path,
    environment: Mapping[str, str],
    timeout: float,
) -> tuple[subprocess.CompletedProcess[str], float]:
    started = time.perf_counter()
    completed = subprocess.run(
        list(arguments),
        cwd=cwd,
        env=dict(environment),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="strict",
        timeout=timeout,
        check=False,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        command = " ".join(arguments)
        raise RuntimeError(
            f"command failed ({completed.returncode}): {command}\n"
            f"stdout:\n{completed.stdout}\n"
            f"stderr:\n{completed.stderr}"
        )
    return completed, elapsed


def _write_shared_source(path: Path) -> dict[str, Any]:
    # Twelve copies of each distinct, consistently labelled row retain native
    # feature-threshold >10 semantics in both trainers.  The supplementary-
    # plane Han character also exercises Unicode code-point RadID handling.
    contexts = (
        (INVALID_CONTEXT, INVALID_CONTEXT, "噉", "就", "失", "業"),
        (INVALID_CONTEXT, "噉", "就", "失", "業", INVALID_CONTEXT),
        ("噉", "就", "失", "業", "人", "才"),
        ("就", "失", "業", "人", "才", "𠀀"),
    )
    labelled_rows = tuple(
        (
            1 if index % 2 == 0 else -1,
            get_cjk_radid_features(context),
        )
        for index, context in enumerate(contexts)
    )
    payload = b"".join(
        serialize_record(label, features)
        for _ in range(12)
        for label, features in labelled_rows
    )
    path.write_bytes(payload)
    return {
        "bytes": len(payload),
        "rows": len(labelled_rows) * 12,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _write_current_config(path: Path, source: Path, run_dir: Path) -> None:
    config = {
        "schema_version": 2,
        "source": {
            "path": str(source),
            "kind": "encoded_tsv",
            "encoding": "utf-8",
            "label_scale": 1,
            "feature_contract": "cjk_radid_u16_v1",
        },
        "output": {"run_dir": str(run_dir), "model_scale": 1000},
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": 10,
            "encoded_chunk_bytes": 4096,
            "max_record_bytes": 1024,
        },
        "training": {"rounds": 2, "checkpoint_every_rounds": 1},
        "resources": {
            "workers": 1,
            "shard_target_bytes": 4096,
            "feature_block_size": 32,
            "active_data_buffer_bytes": 1024 * 1024,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1024,
            "queue_capacity_bytes": 4096,
            "rss_cap_bytes": 2 * 1024**3,
            "retained_artifact_cap_bytes": 1024**3,
            "minimum_free_disk_bytes": 1,
        },
    }
    path.write_bytes(_canonical_json(config))


def _load_model(path: Path) -> dict[str, dict[str, int]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise RuntimeError(f"model is empty or invalid: {path}")
    result: dict[str, dict[str, int]] = {}
    for group, entries in value.items():
        if not isinstance(group, str) or not isinstance(entries, dict):
            raise RuntimeError(f"invalid model group in {path}")
        result[group] = {}
        for content, weight in entries.items():
            if (
                not isinstance(content, str)
                or isinstance(weight, bool)
                or not isinstance(weight, int)
            ):
                raise RuntimeError(f"invalid integer model weight in {path}")
            result[group][content] = weight
    if not any(result.values()):
        raise RuntimeError(f"model contains no retained feature weights: {path}")
    return result


def _evaluate_model(
    model: Mapping[str, Mapping[str, int]], source: Path
) -> dict[str, Any]:
    total_weight = sum(
        weight for entries in model.values() for weight in entries.values()
    )
    actual: list[bool] = []
    predicted: list[bool] = []
    for raw in source.read_text(encoding="utf-8").splitlines():
        columns = raw.split("\t")
        actual.append(int(columns[0]) > 0)
        active = 0
        for feature in columns[1:]:
            group, content = feature.split(":", 1)
            active += model.get(group, {}).get(content, 0)
        predicted.append(2 * active - total_weight > 0)
    vector = bytes(int(value) for value in predicted)
    correct = sum(left == right for left, right in zip(actual, predicted))
    if not predicted or not math.isfinite(correct / len(predicted)):
        raise RuntimeError("direct model evaluation did not produce a finite score")
    return {
        "accuracy": correct / len(predicted),
        "correct": correct,
        "prediction_sha256": hashlib.sha256(vector).hexdigest(),
        "rows": len(predicted),
        "total_weight": total_weight,
    }


def _gpu_preflight(
    root: Path, environment: Mapping[str, str]
) -> tuple[dict[str, Any], float]:
    script = (
        "import json,jax,jaxlib;"
        "d=jax.devices();"
        "print(json.dumps({'backend':jax.default_backend(),"
        "'jax_version':jax.__version__,'jaxlib_version':jaxlib.__version__,"
        "'devices':[{'id':x.id,'platform':x.platform,"
        "'device_kind':x.device_kind} for x in d]},sort_keys=True))"
    )
    completed, elapsed = _run(
        [str(BUDOUX_PYTHON), "-c", script],
        cwd=BUDOUX_ROOT,
        environment=environment,
        timeout=60.0,
    )
    result = json.loads(completed.stdout)
    platforms = {str(device["platform"]).lower() for device in result["devices"]}
    if not platforms.intersection({"cuda", "gpu", "rocm"}):
        raise RuntimeError(f"BudouX smoke requires a GPU, found {result}")
    return result, elapsed


def main() -> int:
    if not BUDOUX_PYTHON.is_file():
        raise RuntimeError(f"missing BudouX Python: {BUDOUX_PYTHON}")
    if not (BUDOUX_ROOT / "scripts" / "train.py").is_file():
        raise RuntimeError(f"missing isolated BudouX worktree: {BUDOUX_ROOT}")

    total_started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        prefix="cjk-native-smoke-", dir=PROJECT_ROOT / "runs"
    ) as temporary:
        root = Path(temporary)
        source = root / "shared-cjk-radid.tsv"
        source_identity = _write_shared_source(source)

        current_run = root / "current-run"
        current_config = root / "current-config.json"
        _write_current_config(current_config, source, current_run)
        current_train_env = _environment(root, "current-train", gpu=False)
        current_train, current_train_seconds = _run(
            [
                sys.executable,
                str(PIPELINE),
                "train",
                "--config",
                str(current_config),
            ],
            cwd=PROJECT_ROOT,
            environment=current_train_env,
            timeout=300.0,
        )
        current_verify_env = _environment(root, "current-verify", gpu=False)
        current_verify, current_verify_seconds = _run(
            [
                sys.executable,
                str(PIPELINE),
                "verify",
                "--run-dir",
                str(current_run),
            ],
            cwd=PROJECT_ROOT,
            environment=current_verify_env,
            timeout=300.0,
        )
        if "round 2" not in current_verify.stdout:
            raise RuntimeError(
                "current verifier did not attest completion at round 2:\n"
                + current_verify.stdout
            )

        budoux_output = root / "budoux-native"
        budoux_output.mkdir()
        budoux_environment = _environment(root, "budoux-gpu", gpu=True)
        gpu, gpu_preflight_seconds = _gpu_preflight(root, budoux_environment)
        telemetry = budoux_output / "telemetry.json"
        _, budoux_train_seconds = _run(
            [
                str(BUDOUX_PYTHON),
                str(BUDOUX_ROOT / "scripts" / "train.py"),
                str(source),
                "--iter",
                "2",
                "--feature-thres",
                "10",
                "--out-span",
                "1",
                "--output",
                str(budoux_output / "weights.txt"),
                "--log",
                str(budoux_output / "train.log"),
                "--telemetry-json",
                str(telemetry),
            ],
            cwd=BUDOUX_ROOT,
            environment=budoux_environment,
            timeout=300.0,
        )
        _, budoux_build_seconds = _run(
            [
                str(BUDOUX_PYTHON),
                str(BUDOUX_ROOT / "scripts" / "build_model.py"),
                str(budoux_output / "weights.txt"),
                "--scale",
                "1000",
                "--outfile",
                str(budoux_output / "model.json"),
            ],
            cwd=BUDOUX_ROOT,
            environment=budoux_environment,
            timeout=60.0,
        )

        telemetry_value = json.loads(telemetry.read_text(encoding="utf-8"))
        if telemetry_value.get("training", {}).get("iterations") != 2:
            raise RuntimeError("BudouX telemetry did not attest two iterations")
        weight_lines = [
            line
            for line in (budoux_output / "weights.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line
        ]
        if len(weight_lines) != 2:
            raise RuntimeError(
                f"BudouX emitted {len(weight_lines)} weight events, expected 2"
            )

        current_model_path = current_run / "model.json"
        budoux_model_path = budoux_output / "model.json"
        current_model = _load_model(current_model_path)
        budoux_model = _load_model(budoux_model_path)
        result = {
            "budoux": {
                "build_wall_seconds": budoux_build_seconds,
                "direct_evaluation": _evaluate_model(budoux_model, source),
                "model_bytes": budoux_model_path.stat().st_size,
                "model_sha256": hashlib.sha256(
                    budoux_model_path.read_bytes()
                ).hexdigest(),
                "telemetry": telemetry_value,
                "train_wall_seconds": budoux_train_seconds,
                "weight_events": len(weight_lines),
            },
            "current": {
                "direct_evaluation": _evaluate_model(current_model, source),
                "model_bytes": current_model_path.stat().st_size,
                "model_sha256": hashlib.sha256(
                    current_model_path.read_bytes()
                ).hexdigest(),
                "train_wall_seconds": current_train_seconds,
                "verify_wall_seconds": current_verify_seconds,
                "verified_rounds": 2,
            },
            "gpu": gpu,
            "gpu_preflight_wall_seconds": gpu_preflight_seconds,
            "schema": "cjk_native_two_round_smoke_v1",
            "shared_source": source_identity,
            "total_wall_seconds": time.perf_counter() - total_started,
        }
        print(_canonical_json(result).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
