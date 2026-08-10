"""Staged command-line runner for the five-source CJK/RadID comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Sequence
import urllib.request

from .cjk_demo import (
    APPROVED_DEMO_MANIFEST,
    DemoDataError,
    PrefixSelection,
    approved_demo_manifest,
    build_source_factories,
    build_verified_prefixes,
    manifest_sha256,
    publish_verified_icwb2_archive,
    verify_icwb2_archive,
)
from .cjk_conformance import run_cross_runtime_conformance
from .cjk_demo_workflow import (
    HoldoutSelection,
    TrainerSpec,
    TsvIdentity,
    assemble_official_holdout_views,
    build_demo_report,
    capture_repository_states,
    evaluate_integer_models,
    paired_clustered_bootstrap,
    retained_feature_catalogue_comparison,
    run_native_trainers,
    write_demo_report_bundle,
    write_holdout_manifest,
    write_shared_radid_tsv_prefixes,
)
from .fsutil import atomic_write_bytes, canonical_json_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = PROJECT_ROOT / "runs"
DEFAULT_RUN_ROOT = RUNS_ROOT / "cjk-radid-demo"
DEFAULT_HK_ROOT = Path("/home/kali/radaboost/Data/hkcancor")
DEFAULT_BUDOUX_ROOT = RUNS_ROOT / "budoux-cjk-radid-demo"
DEFAULT_ADA_PYTHON = Path("/home/kali/miniconda3/envs/ada/bin/python")
DEFAULT_BUDOUX_PYTHON = Path("/home/kali/miniconda3/envs/budoux/bin/python")
PROTECTED_BUDOUX_MAIN = Path("/home/kali/budoux")
PROTECTED_RADABOOST_MAIN = Path("/home/kali/radaboost")
TRAINING_ROUNDS = 10_000
FEATURE_THRESHOLD = 10
MODEL_SCALE = 1_000
LABEL_SCALE = 1
JAX_GPU_PROBE_SCRIPT = (
    "import json,jax,jaxlib;"
    "print(json.dumps({'jax':jax.__version__,'jaxlib':jaxlib.__version__,"
    "'devices':[{'platform':d.platform,'device_kind':getattr(d,'device_kind',str(d)),"
    "'repr':str(d)} for d in jax.devices()]}))"
)


def _safe_run_root(value: str | os.PathLike[str]) -> Path:
    root = Path(value).resolve()
    try:
        root.relative_to(RUNS_ROOT.resolve())
    except ValueError as error:
        raise DemoDataError(f"demo run root must be beneath {RUNS_ROOT}") from error
    if root == RUNS_ROOT.resolve():
        raise DemoDataError("demo run root cannot be the whole runs directory")
    if root.exists() and root.is_symlink():
        raise DemoDataError("demo run root cannot be a symlink")
    return root


def _safe_budoux_root(value: str | os.PathLike[str]) -> Path:
    root = Path(value).resolve()
    try:
        root.relative_to(RUNS_ROOT.resolve())
    except ValueError as error:
        raise DemoDataError("BudouX native root must be an isolated checkout under runs") from error
    if root == DEFAULT_RUN_ROOT.resolve():
        raise DemoDataError("BudouX code and demo artifacts require separate roots")
    for relative in ("scripts/train.py", "scripts/build_model.py"):
        if not (root / relative).is_file():
            raise DemoDataError(f"isolated BudouX checkout is missing {relative}")
    return root


def _repository_snapshot(current_root: Path, budoux_root: Path) -> dict[str, Any]:
    return capture_repository_states(
        {
            "current": current_root,
            "budoux_isolated": budoux_root,
            "budoux_main_protected": PROTECTED_BUDOUX_MAIN,
            "radaboost_main_protected": PROTECTED_RADABOOST_MAIN,
        }
    )


def _validate_budoux_gpu_probe(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DemoDataError("BudouX JAX preflight did not return a JSON object")
    jax_version = value.get("jax")
    jaxlib_version = value.get("jaxlib")
    devices = value.get("devices")
    if not isinstance(jax_version, str) or not isinstance(jaxlib_version, str):
        raise DemoDataError("BudouX JAX preflight omitted package versions")
    if not isinstance(devices, list):
        raise DemoDataError("BudouX JAX preflight omitted devices")
    normalized: list[dict[str, str]] = []
    selected: list[dict[str, str]] = []
    for raw_device in devices:
        if not isinstance(raw_device, dict):
            raise DemoDataError("BudouX JAX preflight returned an invalid device")
        device = {
            "platform": str(raw_device.get("platform", "")),
            "device_kind": str(raw_device.get("device_kind", "")),
            "repr": str(raw_device.get("repr", "")),
        }
        normalized.append(device)
        description = f"{device['device_kind']} {device['repr']}".lower()
        if (
            device["platform"].lower() in {"gpu", "cuda"}
            and "rtx 5060 ti" in description
        ):
            selected.append(device)
    if not selected:
        raise DemoDataError(
            "BudouX training requires JAX CUDA on an NVIDIA GeForce RTX 5060 Ti"
        )
    return {
        "jax": jax_version,
        "jaxlib": jaxlib_version,
        "required_platforms": ["cuda", "gpu"],
        "required_device": "NVIDIA GeForce RTX 5060 Ti",
        "jax_platforms_environment": "cuda",
        "devices": normalized,
        "selected_devices": selected,
    }


def _summarize_budoux_telemetry(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise DemoDataError("BudouX telemetry must be a JSON object")
    backend = value.get("backend")
    devices = value.get("devices")
    training = value.get("training")
    if not isinstance(backend, str) or backend.lower() not in {"cuda", "gpu"}:
        raise DemoDataError("BudouX telemetry did not confirm a GPU backend")
    if not isinstance(devices, list) or not devices:
        raise DemoDataError("BudouX telemetry did not report devices")
    if not isinstance(training, dict):
        raise DemoDataError("BudouX telemetry did not report training parameters")
    if training.get("iterations") != TRAINING_ROUNDS:
        raise DemoDataError("BudouX telemetry did not confirm exactly 10,000 rounds")
    if training.get("feature_threshold") != FEATURE_THRESHOLD:
        raise DemoDataError("BudouX telemetry feature threshold changed")
    peaks: list[int] = []
    has_target = False
    normalized_devices: list[dict[str, Any]] = []
    for raw_device in devices:
        if not isinstance(raw_device, dict):
            raise DemoDataError("BudouX telemetry contains an invalid device")
        normalized = dict(raw_device)
        normalized_devices.append(normalized)
        if "rtx 5060 ti" in str(raw_device.get("device_kind", "")).lower():
            has_target = True
        memory_stats = raw_device.get("memory_stats")
        if isinstance(memory_stats, dict):
            peak = memory_stats.get("peak_bytes_in_use")
            if isinstance(peak, int) and not isinstance(peak, bool) and peak >= 0:
                peaks.append(peak)
    if not has_target:
        raise DemoDataError("BudouX telemetry did not identify the RTX 5060 Ti")
    return {
        "schema": value.get("schema"),
        "backend": backend,
        "jax_version": value.get("jax_version"),
        "jaxlib_version": value.get("jaxlib_version"),
        "devices": normalized_devices,
        "peak_bytes_in_use": max(peaks) if peaks else None,
        "timings": value.get("timings"),
        "training": training,
    }


def preflight_budoux_gpu(
    run_root: Path,
    *,
    budoux_python: Path,
    budoux_root: Path,
) -> dict[str, Any]:
    """Require the pinned BudouX environment to expose the intended CUDA GPU."""

    root = _safe_run_root(run_root)
    isolated_budoux = _safe_budoux_root(budoux_root)
    spec = TrainerSpec(
        name="budoux_jax_gpu_preflight",
        argv=(str(budoux_python), "-c", JAX_GPU_PROBE_SCRIPT),
        cwd=str(isolated_budoux),
        environment={
            "PYTHONDONTWRITEBYTECODE": "1",
            "JAX_PLATFORMS": "cuda",
            "JAX_COMPILATION_CACHE_DIR": str(root / "cache" / "budoux"),
        },
        log_directory=str(root / "logs"),
    )
    result = run_native_trainers((spec,))
    if not result["success"]:
        atomic_write_bytes(
            root / "budoux-gpu-preflight.json",
            canonical_json_bytes(result),
            mode=0o600,
        )
        raise DemoDataError("BudouX JAX CUDA preflight failed")
    stdout_log = result["trainers"][0]["logs"]["stdout"]
    if not isinstance(stdout_log, dict) or not isinstance(stdout_log.get("path"), str):
        raise DemoDataError("BudouX JAX CUDA preflight stdout log is missing")
    try:
        lines = [
            line
            for line in Path(stdout_log["path"]).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        probe_value = json.loads(lines[-1])
    except (OSError, IndexError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DemoDataError("BudouX JAX CUDA preflight output is invalid") from error
    result["probe"] = _validate_budoux_gpu_probe(probe_value)
    atomic_write_bytes(
        root / "budoux-gpu-preflight.json",
        canonical_json_bytes(result),
        mode=0o600,
    )
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DemoDataError(f"cannot read JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise DemoDataError(f"JSON artifact must be an object: {path}")
    return value


def _archive_bytes(path: Path) -> bytes:
    try:
        raw = path.read_bytes()
    except OSError as error:
        raise DemoDataError(f"cannot read ICWB2 archive: {path}") from error
    return verify_icwb2_archive(raw)


def _load_data(
    archive_path: Path,
    hk_root: Path,
) -> tuple[bytes, dict[str, PrefixSelection], dict[str, HoldoutSelection]]:
    archive = _archive_bytes(archive_path)
    factories = build_source_factories(archive, hk_root)
    prefixes = build_verified_prefixes(factories)
    holdouts = assemble_official_holdout_views(archive, hk_root, prefixes)
    return archive, prefixes, holdouts


def _current_config(run_root: Path, shared_tsv: Path) -> dict[str, Any]:
    return {
        "schema_version": 2,
        "source": {
            "path": str(shared_tsv),
            "kind": "encoded_tsv",
            "encoding": "utf-8",
            "label_scale": LABEL_SCALE,
            "feature_contract": "cjk_radid_u16_v1",
        },
        "output": {
            "run_dir": str(run_root / "current-run"),
            "model_scale": MODEL_SCALE,
        },
        "preparation": {
            "conflict_threshold": 1.0,
            "feature_threshold": FEATURE_THRESHOLD,
            "encoded_chunk_bytes": 4_194_304,
            "max_record_bytes": 1_048_576,
        },
        "training": {
            "rounds": TRAINING_ROUNDS,
            "checkpoint_every_rounds": 1_000,
        },
        "resources": {
            "workers": 1,
            "shard_target_bytes": 67_108_864,
            "feature_block_size": 4_096,
            "active_data_buffer_bytes": 16_777_216,
            "queue_capacity_items": 2,
            "queue_message_bytes": 1_048_576,
            "queue_capacity_bytes": 8_388_608,
            "rss_cap_bytes": 4_294_967_296,
            "retained_artifact_cap_bytes": 2_147_483_648,
            "minimum_free_disk_bytes": 8_589_934_592,
        },
    }


def prepare_demo(
    run_root: Path,
    archive_path: Path,
    hk_root: Path,
    *,
    current_root: Path = PROJECT_ROOT,
    budoux_root: Path = DEFAULT_BUDOUX_ROOT,
) -> dict[str, Any]:
    """Verify sources, seal prefixes/holdouts, and publish the shared TSV."""

    root = _safe_run_root(run_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "manifests").mkdir(exist_ok=True)
    (root / "budoux-native").mkdir(exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    (root / "cache" / "ada").mkdir(parents=True, exist_ok=True)
    (root / "cache" / "budoux").mkdir(parents=True, exist_ok=True)
    archive, prefixes, holdouts = _load_data(archive_path, hk_root)
    shared_tsv = root / "shared-cjk-radid.tsv"
    identity = write_shared_radid_tsv_prefixes(
        prefixes,
        APPROVED_DEMO_MANIFEST["source_order"],
        shared_tsv,
        label_scale=LABEL_SCALE,
    )
    for view, selection in holdouts.items():
        write_holdout_manifest(selection, root / "manifests" / f"holdout-{view}.json")
    atomic_write_bytes(
        root / "manifests" / "approved-manifest.json",
        canonical_json_bytes(approved_demo_manifest()),
        mode=0o600,
    )
    atomic_write_bytes(
        root / "manifests" / "prefixes.json",
        canonical_json_bytes(
            {
                source_id: prefixes[source_id].to_dict()
                for source_id in APPROVED_DEMO_MANIFEST["source_order"]
            }
        ),
        mode=0o600,
    )
    config = _current_config(root, shared_tsv)
    config_path = root / "current-config.json"
    atomic_write_bytes(config_path, canonical_json_bytes(config), mode=0o600)
    isolated_budoux = _safe_budoux_root(budoux_root)
    repositories = _repository_snapshot(current_root.resolve(), isolated_budoux)
    report = {
        "schema_version": 1,
        "kind": "cjk_radid_demo_preparation",
        "manifest_sha256": manifest_sha256(APPROVED_DEMO_MANIFEST),
        "archive": {
            "path": str(archive_path),
            "size": len(archive),
            "sha256": hashlib.sha256(archive).hexdigest(),
        },
        "hkcancor_directory": str(hk_root),
        "prefixes": {
            source_id: prefixes[source_id].to_dict()
            for source_id in APPROVED_DEMO_MANIFEST["source_order"]
        },
        "holdouts": {name: value.to_dict() for name, value in holdouts.items()},
        "shared_tsv": identity.to_dict(),
        "current_config": {"path": str(config_path), "value": config},
        "repository_state": repositories,
    }
    atomic_write_bytes(
        root / "prepare-report.json", canonical_json_bytes(report), mode=0o600
    )
    return report


def native_trainer_specs(
    run_root: Path,
    *,
    ada_python: Path,
    budoux_python: Path,
    current_root: Path,
    budoux_root: Path,
) -> tuple[TrainerSpec, TrainerSpec, TrainerSpec, TrainerSpec]:
    """Construct train, verify, train, and build commands with no shell."""

    root = _safe_run_root(run_root)
    isolated_budoux = _safe_budoux_root(budoux_root)
    if current_root.resolve() != PROJECT_ROOT.resolve():
        raise DemoDataError("current native root must be this checkout")
    if not ada_python.is_file() or not budoux_python.is_file():
        raise DemoDataError("both pinned Python environment executables are required")
    shared_tsv = root / "shared-cjk-radid.tsv"
    config_path = root / "current-config.json"
    budoux_output = root / "budoux-native"
    ada_environment = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "JAX_COMPILATION_CACHE_DIR": str(root / "cache" / "ada"),
    }
    budoux_environment = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "JAX_PLATFORMS": "cuda",
        "JAX_COMPILATION_CACHE_DIR": str(root / "cache" / "budoux"),
    }
    current_run = root / "current-run"
    log_directory = str(root / "logs")
    weights = budoux_output / "weights.txt"
    model = budoux_output / "model.json"
    telemetry = budoux_output / "telemetry.json"
    return (
        TrainerSpec(
            name="current_native_train_10000",
            argv=(
                str(ada_python),
                str(current_root / "pipeline.py"),
                "train",
                "--config",
                str(config_path),
            ),
            cwd=str(current_root),
            environment=ada_environment,
            artifacts={
                "run_directory": str(current_run),
                "model": str(current_run / "model.json"),
                "catalogue": str(
                    current_run / "prepared" / "03-catalogue" / "catalogue.bin"
                ),
            },
            log_directory=log_directory,
        ),
        TrainerSpec(
            name="current_native_verify_10000",
            argv=(
                str(ada_python),
                str(current_root / "pipeline.py"),
                "verify",
                "--run-dir",
                str(current_run),
            ),
            cwd=str(current_root),
            environment=ada_environment,
            artifacts={
                "run_directory": str(current_run),
                "training_report": str(
                    current_run / "reports" / "training-report.json"
                ),
            },
            log_directory=log_directory,
        ),
        TrainerSpec(
            name="budoux_native_train_10000",
            argv=(
                str(budoux_python),
                str(isolated_budoux / "scripts" / "train.py"),
                str(shared_tsv),
                "--output",
                str(weights),
                "--log",
                str(budoux_output / "train.log"),
                "--feature-thres",
                str(FEATURE_THRESHOLD),
                "--iter",
                str(TRAINING_ROUNDS),
                "--out-span",
                "1000",
                "--telemetry-json",
                str(telemetry),
            ),
            cwd=str(isolated_budoux),
            environment=budoux_environment,
            artifacts={
                "native_directory": str(budoux_output),
                "weights": str(weights),
                "trainer_log": str(budoux_output / "train.log"),
                "telemetry": str(telemetry),
            },
            log_directory=log_directory,
        ),
        TrainerSpec(
            name="budoux_native_build_model_1000",
            argv=(
                str(budoux_python),
                str(isolated_budoux / "scripts" / "build_model.py"),
                str(weights),
                "--outfile",
                str(model),
                "--scale",
                str(MODEL_SCALE),
            ),
            cwd=str(isolated_budoux),
            environment=budoux_environment,
            artifacts={
                "native_directory": str(budoux_output),
                "model": str(model),
            },
            log_directory=log_directory,
        ),
    )


def train_demo(
    run_root: Path,
    *,
    ada_python: Path,
    budoux_python: Path,
    current_root: Path,
    budoux_root: Path,
) -> dict[str, Any]:
    root = _safe_run_root(run_root)
    isolated_budoux = _safe_budoux_root(budoux_root)
    prepare_report = _read_json(root / "prepare-report.json")
    if prepare_report.get("manifest_sha256") != manifest_sha256(
        APPROVED_DEMO_MANIFEST
    ):
        raise DemoDataError("preparation manifest is not the approved experiment")
    specs = native_trainer_specs(
        root,
        ada_python=ada_python,
        budoux_python=budoux_python,
        current_root=current_root,
        budoux_root=isolated_budoux,
    )
    if (root / "current-run").exists():
        raise DemoDataError(
            "current-run already exists; use pipeline.py resume explicitly for a partial run"
        )
    before = _repository_snapshot(current_root.resolve(), isolated_budoux)
    gpu_preflight = preflight_budoux_gpu(
        root,
        budoux_python=budoux_python,
        budoux_root=isolated_budoux,
    )
    result = run_native_trainers(specs)
    after = _repository_snapshot(current_root.resolve(), isolated_budoux)
    for repository_name, before_state in before["repositories"].items():
        if before_state != after["repositories"].get(repository_name):
            raise DemoDataError(
                f"repository changed during native comparison: {repository_name}"
            )
    result["jax_gpu_preflight"] = gpu_preflight
    result["repository_state_before"] = before
    result["repository_state_after"] = after
    if result["success"]:
        current_report = _read_json(
            root / "current-run" / "reports" / "training-report.json"
        )
        if current_report.get("completed_rounds") != TRAINING_ROUNDS:
            raise DemoDataError("current trainer did not complete exactly 10,000 rounds")
        result["current_training_report"] = current_report
        weights_path = root / "budoux-native" / "weights.txt"
        weight_lines = [
            line
            for line in weights_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if len(weight_lines) != TRAINING_ROUNDS:
            raise DemoDataError(
                f"BudouX native weight events changed: observed {len(weight_lines)}"
            )
        current_model = _load_integer_model(root / "current-run" / "model.json")
        budoux_model = _load_integer_model(root / "budoux-native" / "model.json")
        if not current_model or not budoux_model:
            raise DemoDataError("native integer model is empty")
        budoux_telemetry = _summarize_budoux_telemetry(
            _read_json(root / "budoux-native" / "telemetry.json")
        )
        result["validated_rounds"] = TRAINING_ROUNDS
        result["validated_budoux_weight_events"] = len(weight_lines)
        result["budoux_training_telemetry"] = budoux_telemetry
    atomic_write_bytes(
        root / "native-training.json", canonical_json_bytes(result), mode=0o600
    )
    return result


def _load_integer_model(path: Path) -> dict[str, dict[str, int]]:
    value = _read_json(path)
    model: dict[str, dict[str, int]] = {}
    for group, features in value.items():
        if not isinstance(group, str) or not isinstance(features, dict):
            raise DemoDataError(f"invalid integer model: {path}")
        model[group] = {}
        for content, weight in features.items():
            if (
                not isinstance(content, str)
                or isinstance(weight, bool)
                or not isinstance(weight, int)
            ):
                raise DemoDataError(f"invalid integer model: {path}")
            model[group][content] = weight
    return model


def _tsv_identity(value: dict[str, Any]) -> TsvIdentity:
    return TsvIdentity(
        path=str(value["path"]),
        feature_contract=str(value["feature_contract"]),
        label_scale=int(value["label_scale"]),
        rows=int(value["rows"]),
        positive_rows=int(value["positive_rows"]),
        negative_rows=int(value["negative_rows"]),
        feature_occurrences=int(value["feature_occurrences"]),
        size=int(value["size"]),
        sha256=str(value["sha256"]),
        context_scope=str(value["context_scope"]),
    )


def evaluate_demo(
    run_root: Path,
    archive_path: Path,
    hk_root: Path,
    *,
    current_root: Path,
    budoux_root: Path,
) -> dict[str, Any]:
    root = _safe_run_root(run_root)
    preparation = _read_json(root / "prepare-report.json")
    training = _read_json(root / "native-training.json")
    if not training.get("success"):
        raise DemoDataError("both native training workflows must succeed first")
    _, prefixes, holdouts = _load_data(archive_path, hk_root)
    models = {
        "current": _load_integer_model(root / "current-run" / "model.json"),
        "budoux": _load_integer_model(root / "budoux-native" / "model.json"),
    }
    evaluations = {
        view: evaluate_integer_models(selection.records, models)
        for view, selection in holdouts.items()
    }
    bootstraps = {
        view: paired_clustered_bootstrap(
            evaluation,
            "current",
            "budoux",
            replicates=10_000,
            seed=f"cjk-radid-{view}-v1",
            equivalence_margin=0.005,
        )
        for view, evaluation in evaluations.items()
    }
    isolated_budoux = _safe_budoux_root(budoux_root)
    conformance = run_cross_runtime_conformance(
        model_paths={
            "current": root / "current-run" / "model.json",
            "budoux": root / "budoux-native" / "model.json",
        },
        record_texts_by_view={
            view: tuple(record.text for record in holdouts[view].records)
            for view in evaluations
        },
        direct_boundary_hashes_by_view={
            view: {
                model_name: str(
                    evaluation.metrics[model_name]["boundary_vector_sha256"]
                )
                for model_name in models
            }
            for view, evaluation in evaluations.items()
        },
        budoux_worktree=isolated_budoux,
        budoux_python=DEFAULT_BUDOUX_PYTHON,
    )
    if not conformance["passed"]:
        raise DemoDataError("cross-runtime boundary hashes differ")
    repositories = _repository_snapshot(current_root.resolve(), isolated_budoux)
    if preparation.get("repository_state") != repositories:
        raise DemoDataError(
            "repository state changed between sealed preparation and evaluation"
        )
    report = build_demo_report(
        manifest=APPROVED_DEMO_MANIFEST,
        prefixes=prefixes,
        holdouts=holdouts,
        shared_tsv=_tsv_identity(preparation["shared_tsv"]),
        evaluations=evaluations,
        bootstraps=bootstraps,
        training=training,
        repositories=repositories,
        cross_runtime_conformance=conformance,
        retained_catalogues=retained_feature_catalogue_comparison(
            root / "current-run" / "prepared" / "03-catalogue" / "catalogue.bin",
            root / "shared-cjk-radid.tsv",
            feature_threshold=FEATURE_THRESHOLD,
        ),
    )
    write_demo_report_bundle(root, report)
    return report


def _fetch_url(url: str) -> object:
    return urllib.request.urlopen(url)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    acquire = subparsers.add_parser("acquire", help="download and verify ICWB2")
    acquire.add_argument(
        "--archive", type=Path, default=DEFAULT_RUN_ROOT / "inputs" / "icwb2-data.zip"
    )
    for name in ("prepare", "evaluate", "all"):
        command = subparsers.add_parser(name)
        command.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
        command.add_argument(
            "--archive", type=Path, default=DEFAULT_RUN_ROOT / "inputs" / "icwb2-data.zip"
        )
        command.add_argument("--hkcancor", type=Path, default=DEFAULT_HK_ROOT)
        command.add_argument("--current-root", type=Path, default=PROJECT_ROOT)
        command.add_argument("--budoux-root", type=Path, default=DEFAULT_BUDOUX_ROOT)
    train = subparsers.add_parser("train")
    train.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    train.add_argument("--current-root", type=Path, default=PROJECT_ROOT)
    train.add_argument("--budoux-root", type=Path, default=DEFAULT_BUDOUX_ROOT)
    for name in ("train", "all"):
        command = subparsers.choices[name]
        command.add_argument("--ada-python", type=Path, default=DEFAULT_ADA_PYTHON)
        command.add_argument(
            "--budoux-python", type=Path, default=DEFAULT_BUDOUX_PYTHON
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "acquire":
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        print(
            json.dumps(
                publish_verified_icwb2_archive(_fetch_url, args.archive),
                ensure_ascii=False,
            )
        )
        return 0
    if args.command in {"prepare", "all"}:
        prepare_demo(
            args.run_root,
            args.archive,
            args.hkcancor,
            current_root=args.current_root,
            budoux_root=args.budoux_root,
        )
    if args.command in {"train", "all"}:
        result = train_demo(
            args.run_root,
            ada_python=args.ada_python,
            budoux_python=args.budoux_python,
            current_root=args.current_root,
            budoux_root=args.budoux_root,
        )
        if not result["success"]:
            return 1
    if args.command in {"evaluate", "all"}:
        evaluate_demo(
            args.run_root,
            args.archive,
            args.hkcancor,
            current_root=args.current_root,
            budoux_root=args.budoux_root,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
