"""Isolated expected-result adapter for the pinned adjacent BudouX checkout.

Nothing in ``budoux_pipeline`` imports this module.  Candidate calculations are
performed separately using production modules; this adapter only writes
immutable expected-result files into a caller-owned test scratch directory.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import shutil
import subprocess
import stat
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORACLE_ROOT = PROJECT_ROOT.parent / "budoux"
PINNED_COMMIT = "48443bb90f2d5f33b87a0fc312a965419699be51"
EXPECTED_SMOKE = {
    "encoded.txt": "7dc53af0ee65d7883a17223dbfbe20589eaeeee5b8f6418362fd0a51a5278999",
    "cleaned.txt": "7dc53af0ee65d7883a17223dbfbe20589eaeeee5b8f6418362fd0a51a5278999",
    "weights.txt": "e31411fe4fd5346faeb36b14677546551ab3aaecc2ec40bae9b6f645e1620878",
    "model.json": "3c14d656f626b2550910a9b3a49427f7d6851c4eda231a983a993d4538ec1ada",
}

_TRACE_PROGRAM = r"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
import sys

oracle_root = Path(sys.argv[1]).resolve(strict=True)
cleaned_path = Path(sys.argv[2]).resolve(strict=True)
output_dir = Path(sys.argv[3]).resolve(strict=True)
rounds = int(sys.argv[4])
feature_threshold = int(sys.argv[5])

# This process is the isolation boundary: no oracle module is imported by the
# pytest/candidate process.
sys.path.insert(0, str(oracle_root / "scripts"))

import jax
import jax.numpy as jnp
import numpy as np
import train as oracle_train


def canonical_bytes(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


def write_array(name, value, dtype_name):
    array = np.asarray(jax.device_get(value))
    expected = np.dtype(dtype_name)
    if array.dtype != expected:
        raise AssertionError(
            f"{name} dtype is {array.dtype}, expected {expected}"
        )
    if array.ndim != 1:
        raise AssertionError(f"{name} is not one-dimensional")
    raw = array.tobytes(order="C")
    path = output_dir / name
    path.write_bytes(raw)
    return {
        "path": name,
        "dtype": array.dtype.str,
        "shape": [int(array.shape[0])],
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


dataset, features, validation = oracle_train.preprocess(
    str(cleaned_path), feature_threshold
)
if validation is not None:
    raise AssertionError("unexpected validation dataset")
if not features or dataset.Y.shape[0] < 1:
    raise AssertionError("oracle fixture unexpectedly became empty")

features_raw = canonical_bytes(features)
(output_dir / "features.json").write_bytes(features_raw)

arrays = {
    "feature_ids": write_array(
        "feature_ids.u32le", np.arange(len(features), dtype=np.uint32), "uint32"
    ),
    "X_rows": write_array("x_rows.u32le", dataset.X_rows, "uint32"),
    "X_cols": write_array("x_cols.u32le", dataset.X_cols, "uint32"),
    "Y": write_array("labels.i32le", dataset.Y, "int32"),
}

# Preserve the untouched fit() initialization expression rather than deriving
# expected values in the adapter.
weights = jnp.abs(dataset.Y) / jnp.sum(jnp.abs(dataset.Y))
scores = jnp.zeros(len(features))
arrays["initial_weights"] = write_array(
    "initial_weights.f32le", weights, "float32"
)
arrays["zero_feature_scores"] = write_array(
    "zero_feature_scores.f32le", scores, "float32"
)

selected_path = output_dir / "round_selected.u32le"
polarity_path = output_dir / "round_polarity.u8"
raw_score_path = output_dir / "round_raw_scores.f32le"
weight_trace_path = output_dir / "round_weights.f32le"
score_trace_path = output_dir / "round_feature_scores.f32le"
model_lines_path = output_dir / "model-lines.txt"

with (
    selected_path.open("xb", buffering=0) as selected_output,
    polarity_path.open("xb", buffering=0) as polarity_output,
    raw_score_path.open("xb", buffering=0) as raw_score_output,
    weight_trace_path.open("xb", buffering=0) as weight_output,
    score_trace_path.open("xb", buffering=0) as score_output,
    model_lines_path.open("xb", buffering=0) as line_output,
):
    for _ in range(rounds):
        weights, scores, selected, raw_score = oracle_train.update(
            weights,
            scores,
            dataset.X_rows,
            dataset.X_cols,
            dataset.Y > 0,
        )
        weights.block_until_ready()

        selected_id = int(selected)
        score_scalar = np.asarray(jax.device_get(raw_score))
        if score_scalar.dtype != np.dtype("float32") or score_scalar.ndim != 0:
            raise AssertionError("oracle update score is not a float32 scalar")
        score_bytes = score_scalar.tobytes(order="C")
        if len(score_bytes) != 4:
            raise AssertionError("oracle update score has the wrong width")
        score_bits = struct.unpack("<I", score_bytes)[0]

        weight_array = np.asarray(jax.device_get(weights))
        score_array = np.asarray(jax.device_get(scores))
        if weight_array.dtype != np.dtype("float32"):
            raise AssertionError("oracle round weights are not float32")
        if score_array.dtype != np.dtype("float32"):
            raise AssertionError("oracle cumulative scores are not float32")

        selected_output.write(struct.pack("<I", selected_id))
        # amount is nonnegative; its raw sign bit therefore records polarity,
        # including the otherwise ambiguous signed-zero case.
        polarity_output.write(bytes([(score_bits >> 31) == 0]))
        raw_score_output.write(score_bytes)
        weight_output.write(weight_array.tobytes(order="C"))
        score_output.write(score_array.tobytes(order="C"))
        line_output.write(
            ("%s\t%.6f\n" % (features[selected_id], float(raw_score))).encode(
                "utf-8"
            )
        )

metadata = {
    "schema_version": 1,
    "rounds": rounds,
    "feature_threshold": feature_threshold,
    "feature_count": len(features),
    "row_count": int(dataset.Y.shape[0]),
    "posting_count": int(dataset.X_rows.shape[0]),
    "features": {
        "path": "features.json",
        "size_bytes": len(features_raw),
        "sha256": hashlib.sha256(features_raw).hexdigest(),
    },
    "arrays": arrays,
    "round_trace": {
        "selected": "round_selected.u32le",
        "polarity": "round_polarity.u8",
        "raw_score": "round_raw_scores.f32le",
        "weights": "round_weights.f32le",
        "cumulative_scores": "round_feature_scores.f32le",
        "model_lines": "model-lines.txt",
        "selected_item_bytes": 4,
        "polarity_item_bytes": 1,
        "raw_score_item_bytes": 4,
        "weights_per_round_bytes": int(dataset.Y.shape[0]) * 4,
        "cumulative_scores_per_round_bytes": len(features) * 4,
    },
}
(output_dir / "trace-metadata.json").write_bytes(canonical_bytes(metadata))
"""


def _git(*arguments: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(ORACLE_ROOT), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    return result.stdout


def assert_oracle_pin_and_clean() -> None:
    if _git("rev-parse", "HEAD").strip() != PINNED_COMMIT:
        raise AssertionError("adjacent BudouX checkout is at the wrong commit")
    if _git("diff", "--cached", "--name-only"):
        raise AssertionError("adjacent BudouX checkout has staged changes")
    if _git("diff", "--name-only"):
        raise AssertionError("adjacent BudouX tracked tree has changes")


def oracle_inventory() -> dict[str, Any]:
    records: list[tuple[str, int, str]] = []
    for parent, directory_names, file_names in os.walk(ORACLE_ROOT, followlinks=False):
        base = Path(parent)
        retained_directories: list[str] = []
        for name in sorted(directory_names):
            if name == ".git":
                continue
            path = base / name
            if path.is_symlink():
                relative = path.relative_to(ORACLE_ROOT).as_posix()
                raise AssertionError(
                    f"oracle inventory refuses symlink: {relative}"
                )
            retained_directories.append(name)
        directory_names[:] = retained_directories
        for name in sorted(file_names):
            path = base / name
            relative = path.relative_to(ORACLE_ROOT).as_posix()
            if relative == ".git" or relative.startswith(".git/"):
                continue
            if path.is_symlink():
                raise AssertionError(f"oracle inventory refuses symlink: {relative}")
            if not stat.S_ISREG(os.lstat(path).st_mode):
                raise AssertionError(
                    f"oracle inventory refuses non-regular file: {relative}"
                )
            data_hash = hashlib.sha256()
            size = 0
            with path.open("rb") as source:
                while block := source.read(1024 * 1024):
                    data_hash.update(block)
                    size += len(block)
            records.append((relative, size, data_hash.hexdigest()))
    aggregate = hashlib.sha256()
    for relative, size, digest in records:
        aggregate.update(f"{relative}\t{size}\t{digest}\n".encode("utf-8"))
    return {
        "schema_version": 1,
        "files": records,
        "file_count": len(records),
        "aggregate_sha256": aggregate.hexdigest(),
    }


@contextmanager
def _guard_oracle_checkout() -> Iterator[dict[str, Any]]:
    """Verify the pinned checkout before and after, including failure paths."""

    assert_oracle_pin_and_clean()
    before = oracle_inventory()
    try:
        yield before
    finally:
        # A failed oracle invocation must not bypass the postcondition checks.
        postcondition_errors: list[BaseException] = []
        try:
            assert_oracle_pin_and_clean()
        except BaseException as error:
            postcondition_errors.append(error)
        try:
            after = oracle_inventory()
            if after != before:
                postcondition_errors.append(
                    AssertionError("oracle checkout content inventory changed")
                )
        except BaseException as error:
            postcondition_errors.append(error)
        if postcondition_errors:
            details = "; ".join(str(error) for error in postcondition_errors)
            raise AssertionError(
                f"oracle checkout postconditions failed: {details}"
            ) from postcondition_errors[0]


def _oracle_environment(scratch: Path) -> dict[str, str]:
    cache = scratch / "oracle-caches"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    variables = dict(os.environ)
    variables.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(cache / "pycache"),
            "PYTEST_ADDOPTS": f"-o cache_dir={cache / 'pytest'}",
            "JAX_COMPILATION_CACHE_DIR": str(cache / "jax"),
            "JAX_CACHE_DIR": str(cache / "jax"),
            "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
            "XDG_CACHE_HOME": str(cache / "xdg"),
            "CCACHE_DIR": str(cache / "ccache"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
            "MPLCONFIGDIR": str(cache / "matplotlib"),
            "TMPDIR": str(cache / "tmp"),
            "TEMP": str(cache / "tmp"),
            "TMP": str(cache / "tmp"),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    (cache / "tmp").mkdir(mode=0o700, exist_ok=True)
    return variables


def _checked_subprocess(command: list[str], scratch: Path) -> None:
    if Path(sys.prefix).name != "ada":
        raise AssertionError("oracle subprocesses require the ada environment")
    try:
        subprocess.run(
            command,
            cwd=scratch,
            env=_oracle_environment(scratch),
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except subprocess.CalledProcessError as error:
        stdout = (error.stdout or b"").decode("utf-8", errors="replace")
        stderr = (error.stderr or b"").decode("utf-8", errors="replace")
        raise AssertionError(
            "isolated oracle subprocess failed\n"
            f"stdout:\n{stdout}\nstderr:\n{stderr}"
        ) from error


def _run(script: str, arguments: Iterable[str], scratch: Path) -> None:
    _checked_subprocess(
        [sys.executable, str(ORACLE_ROOT / "scripts" / script), *arguments],
        scratch,
    )


def _run_trace(
    cleaned: Path,
    output_dir: Path,
    *,
    rounds: int,
    feature_threshold: int,
    scratch: Path,
) -> None:
    _checked_subprocess(
        [
            sys.executable,
            "-c",
            _TRACE_PROGRAM,
            str(ORACLE_ROOT),
            str(cleaned),
            str(output_dir),
            str(rounds),
            str(feature_threshold),
        ],
        scratch,
    )


def _file_report(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "size_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _make_expected_outputs_immutable(paths: Iterable[Path]) -> None:
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise AssertionError(f"expected oracle output is unsafe: {path}")
        path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def run_smoke(source: Path, scratch: Path) -> dict[str, Any]:
    """Run the exact pinned four-script smoke workflow in isolated scratch."""

    scratch = Path(scratch)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=False)
    source_copy = scratch / "source.txt"
    shutil.copyfile(source, source_copy)
    encoded = scratch / "encoded.txt"
    cleaned = scratch / "cleaned.txt"
    weights = scratch / "weights.txt"
    model = scratch / "model.json"
    log = scratch / "train.log"
    with _guard_oracle_checkout() as before:
        _run(
            "encode_data.py",
            [str(source_copy), "-o", str(encoded), "--processes", "1"],
            scratch,
        )
        _run(
            "find_conflicts.py",
            [str(encoded), "-o", str(cleaned), "-t", "1.0"],
            scratch,
        )
        _run(
            "train.py",
            [
                str(cleaned),
                "-o",
                str(weights),
                "--log",
                str(log),
                "--feature-thres",
                "0",
                "--iter",
                "32",
                "--out-span",
                "8",
            ],
            scratch,
        )
        _run(
            "build_model.py",
            [str(weights), "-o", str(model), "--scale", "1000"],
            scratch,
        )
        outputs: dict[str, Any] = {}
        for path in (encoded, cleaned, weights, model):
            artifact = _file_report(path)
            digest = artifact["sha256"]
            if digest != EXPECTED_SMOKE[path.name]:
                raise AssertionError(
                    f"pinned oracle baseline mismatch for {path.name}: {digest}"
                )
            outputs[path.name] = artifact
        encoded_rows = encoded.read_bytes().count(b"\n")
        if encoded_rows != 146:
            raise AssertionError(
                f"expected 146 encoded rows, observed {encoded_rows}"
            )
    report = {
        "schema_version": 1,
        "oracle_commit": PINNED_COMMIT,
        "oracle_inventory": before,
        "encoded_records": encoded_rows,
        "outputs": outputs,
    }
    report_path = scratch / "oracle-report.json"
    report_path.write_bytes(
        json.dumps(
            report,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    _make_expected_outputs_immutable(
        (source_copy, encoded, cleaned, weights, model, log, report_path)
    )
    return report


def run_exact_shadow(
    source: Path,
    scratch: Path,
    *,
    rounds: int = 500,
    feature_threshold: int = 0,
) -> dict[str, Any]:
    """Emit a complete immutable exact-oracle trace in isolated subprocesses."""

    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    if (
        isinstance(feature_threshold, bool)
        or not isinstance(feature_threshold, int)
        or feature_threshold < 0
    ):
        raise ValueError("feature_threshold must be a nonnegative integer")

    source = Path(source).resolve(strict=True)
    scratch = Path(scratch)
    scratch.mkdir(mode=0o700, parents=True, exist_ok=False)
    source_copy = scratch / "source.txt"
    shutil.copyfile(source, source_copy)
    encoded = scratch / "encoded.txt"
    cleaned = scratch / "cleaned.txt"
    model = scratch / "model.json"
    expected_dir = scratch / "expected"
    expected_dir.mkdir(mode=0o700)

    with _guard_oracle_checkout() as before:
        _run(
            "encode_data.py",
            [str(source_copy), "-o", str(encoded), "--processes", "1"],
            scratch,
        )
        _run(
            "find_conflicts.py",
            [str(encoded), "-o", str(cleaned), "-t", "1.0"],
            scratch,
        )
        _run_trace(
            cleaned,
            expected_dir,
            rounds=rounds,
            feature_threshold=feature_threshold,
            scratch=scratch,
        )
        model_lines = expected_dir / "model-lines.txt"
        _run(
            "build_model.py",
            [str(model_lines), "-o", str(model), "--scale", "1000"],
            scratch,
        )

    metadata_path = expected_dir / "trace-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != 1:
        raise AssertionError("unsupported exact-shadow trace metadata")
    if metadata.get("rounds") != rounds:
        raise AssertionError("oracle trace round count disagrees")
    trace_names = (
        "features.json",
        "feature_ids.u32le",
        "x_rows.u32le",
        "x_cols.u32le",
        "labels.i32le",
        "initial_weights.f32le",
        "zero_feature_scores.f32le",
        "round_selected.u32le",
        "round_polarity.u8",
        "round_raw_scores.f32le",
        "round_weights.f32le",
        "round_feature_scores.f32le",
        "model-lines.txt",
        "trace-metadata.json",
    )
    artifact_paths = (
        source_copy,
        encoded,
        cleaned,
        model,
        *(expected_dir / name for name in trace_names),
    )
    artifacts = {
        path.relative_to(scratch).as_posix(): _file_report(path)
        for path in artifact_paths
    }

    row_count = int(metadata["row_count"])
    feature_count = int(metadata["feature_count"])
    expected_sizes = {
        "expected/round_selected.u32le": rounds * 4,
        "expected/round_polarity.u8": rounds,
        "expected/round_raw_scores.f32le": rounds * 4,
        "expected/round_weights.f32le": rounds * row_count * 4,
        "expected/round_feature_scores.f32le": rounds * feature_count * 4,
    }
    for name, expected_size in expected_sizes.items():
        if artifacts[name]["size_bytes"] != expected_size:
            raise AssertionError(f"oracle trace has an invalid size: {name}")

    report = {
        "schema_version": 1,
        "oracle_commit": PINNED_COMMIT,
        "oracle_inventory": before,
        "rounds": rounds,
        "feature_threshold": feature_threshold,
        "metadata": metadata,
        "artifacts": artifacts,
    }
    report_path = scratch / "oracle-report.json"
    report_path.write_bytes(
        json.dumps(
            report,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    )
    _make_expected_outputs_immutable((*artifact_paths, report_path))
    return report
