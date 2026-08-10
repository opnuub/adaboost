"""Cross-runtime boundary-vector conformance for the CJK demo workflow.

This module does not implement another model scorer.  It invokes the isolated
BudouX Python, JavaScript, and Java Parser implementations, normalizes their
native chunk/boundary APIs to Unicode-code-point internal decisions, and
compares those hashes with the existing direct encoded evaluator.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .fsutil import canonical_json_bytes, open_regular_file


SCHEMA_VERSION = 1
BOUNDARY_VECTOR_ENCODING = "ascii_0_1_in_holdout_record_order"
RUNTIME_NAMES = ("python", "javascript", "java")
_MAX_MODEL_BYTES = 256 * 1024 * 1024


class ConformanceError(RuntimeError):
    """A runtime failed or returned an invalid boundary-vector result."""


_PYTHON_ADAPTER = r"""
import hashlib
import json
import sys

sys.path.insert(0, sys.argv[2])
from budoux.parser import Parser


def boundary_digest(parser, texts):
  digest = hashlib.sha256()
  decisions = 0
  for text in texts:
    chunks = parser.parse(text)
    if ''.join(chunks) != text:
      raise RuntimeError('Python parser chunks do not reconstruct the record')
    boundaries = set()
    offset = 0
    for chunk in chunks[:-1]:
      offset += len(chunk)
      boundaries.add(offset)
    for index in range(1, len(text)):
      digest.update(b'1' if index in boundaries else b'0')
      decisions += 1
  return {'decisions': decisions, 'sha256': digest.hexdigest()}


def main():
  with open(sys.argv[1], encoding='utf-8') as request_file:
    request = json.load(request_file)
  parsers = {
      name: Parser(model) for name, model in request['models'].items()
  }
  output = {'views': {}}
  for view, texts in request['views'].items():
    output['views'][view] = {
        name: boundary_digest(parser, texts)
        for name, parser in parsers.items()
    }
  print(json.dumps(
      output, ensure_ascii=False, separators=(',', ':'), sort_keys=True))


if __name__ == '__main__':
  main()
""".lstrip()


_JAVASCRIPT_ADAPTER = r"""
'use strict';

const crypto = require('crypto');
const fs = require('fs');
const path = require('path');

const request = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const {Parser} = require(path.resolve(process.argv[3]));

const parsers = Object.fromEntries(
  Object.entries(request.models).map(([name, model]) => [name, new Parser(model)])
);

const boundaryDigest = (parser, texts) => {
  const digest = crypto.createHash('sha256');
  let decisions = 0;
  for (const text of texts) {
    const boundaries = new Set(
      parser.parseBoundaries(text).map(
        offset => Array.from(text.slice(0, offset)).length
      )
    );
    const characters = Array.from(text);
    for (let index = 1; index < characters.length; index++) {
      digest.update(boundaries.has(index) ? '1' : '0');
      decisions++;
    }
  }
  return {decisions, sha256: digest.digest('hex')};
};

const output = {views: {}};
for (const [view, texts] of Object.entries(request.views)) {
  output.views[view] = Object.fromEntries(
    Object.entries(parsers).map(
      ([name, parser]) => [name, boundaryDigest(parser, texts)]
    )
  );
}
console.log(JSON.stringify(output));
""".lstrip()


_JAVA_ADAPTER = r"""
import com.google.budoux.Parser;
import com.google.gson.Gson;
import java.io.FileReader;
import java.io.Reader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeMap;

public final class CjkConformanceMain {
  private static final class Request {
    Map<String, Map<String, Map<String, Integer>>> models;
    Map<String, List<String>> views;
  }

  private static final class DigestResult {
    final int decisions;
    final String sha256;

    DigestResult(int decisions, String sha256) {
      this.decisions = decisions;
      this.sha256 = sha256;
    }
  }

  private static String hexadecimal(byte[] value) {
    char[] digits = "0123456789abcdef".toCharArray();
    char[] result = new char[value.length * 2];
    for (int index = 0; index < value.length; index++) {
      int current = value[index] & 0xff;
      result[index * 2] = digits[current >>> 4];
      result[index * 2 + 1] = digits[current & 0x0f];
    }
    return new String(result);
  }

  private static DigestResult boundaryDigest(Parser parser, List<String> texts)
      throws Exception {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    int decisions = 0;
    for (String text : texts) {
      List<String> chunks = parser.parse(text);
      StringBuilder reconstructed = new StringBuilder();
      Set<Integer> boundaries = new HashSet<>();
      int offset = 0;
      for (int index = 0; index < chunks.size(); index++) {
        String chunk = chunks.get(index);
        reconstructed.append(chunk);
        offset += chunk.codePointCount(0, chunk.length());
        if (index + 1 < chunks.size()) {
          boundaries.add(offset);
        }
      }
      if (!reconstructed.toString().equals(text)) {
        throw new IllegalStateException(
            "Java parser chunks do not reconstruct the record");
      }
      int characters = text.codePointCount(0, text.length());
      for (int index = 1; index < characters; index++) {
        digest.update((byte) (boundaries.contains(index) ? '1' : '0'));
        decisions++;
      }
    }
    return new DigestResult(decisions, hexadecimal(digest.digest()));
  }

  public static void main(String[] args) throws Exception {
    Gson gson = new Gson();
    Request request;
    try (Reader reader = new FileReader(args[0], StandardCharsets.UTF_8)) {
      request = gson.fromJson(reader, Request.class);
    }
    Map<String, Parser> parsers = new TreeMap<>();
    for (Map.Entry<String, Map<String, Map<String, Integer>>> model
        : request.models.entrySet()) {
      parsers.put(model.getKey(), new Parser(model.getValue()));
    }

    Map<String, Map<String, DigestResult>> views = new TreeMap<>();
    for (Map.Entry<String, List<String>> view : request.views.entrySet()) {
      Map<String, DigestResult> models = new TreeMap<>();
      for (Map.Entry<String, Parser> parser : parsers.entrySet()) {
        models.put(
            parser.getKey(), boundaryDigest(parser.getValue(), view.getValue()));
      }
      views.put(view.getKey(), models);
    }
    Map<String, Object> output = new TreeMap<>();
    output.put("views", views);
    System.out.println(gson.toJson(output));
  }
}
""".lstrip()


def _read_json_model(path: Path) -> dict[str, dict[str, int]]:
    descriptor = open_regular_file(path)
    try:
        observed = os.fstat(descriptor)
        if observed.st_size <= 0 or observed.st_size > _MAX_MODEL_BYTES:
            raise ConformanceError(f"model has an invalid size: {path}")
        with os.fdopen(descriptor, "r", encoding="utf-8") as model_file:
            descriptor = -1
            value = json.load(model_file)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ConformanceError(f"cannot load model: {path}") from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)
    if not isinstance(value, dict) or not value:
        raise ConformanceError(f"model must be a nonempty JSON object: {path}")
    normalized: dict[str, dict[str, int]] = {}
    for group, features in value.items():
        if not isinstance(group, str) or not group or not isinstance(features, dict):
            raise ConformanceError(f"model feature group is invalid: {path}")
        normalized_features: dict[str, int] = {}
        for feature, weight in features.items():
            if (
                not isinstance(feature, str)
                or not feature
                or isinstance(weight, bool)
                or not isinstance(weight, int)
            ):
                raise ConformanceError(f"model feature weight is invalid: {path}")
            normalized_features[feature] = weight
        normalized[group] = normalized_features
    return normalized


def _require_digest(value: object, description: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ConformanceError(f"{description} must be a lowercase SHA-256")
    return value


def _validated_inputs(
    model_paths: Mapping[str, Path],
    record_texts_by_view: Mapping[str, Sequence[str]],
    direct_boundary_hashes_by_view: Mapping[str, Mapping[str, str]],
) -> tuple[
    dict[str, dict[str, dict[str, int]]],
    dict[str, tuple[str, ...]],
    dict[str, dict[str, str]],
]:
    if not model_paths:
        raise ConformanceError("at least one model is required")
    models: dict[str, dict[str, dict[str, int]]] = {}
    for name, path in sorted(model_paths.items()):
        if not isinstance(name, str) or not name:
            raise ConformanceError("model names must be nonempty strings")
        models[name] = _read_json_model(Path(path))

    if not record_texts_by_view:
        raise ConformanceError("at least one holdout view is required")
    views: dict[str, tuple[str, ...]] = {}
    for view, texts in sorted(record_texts_by_view.items()):
        if not isinstance(view, str) or not view:
            raise ConformanceError("view names must be nonempty strings")
        normalized = tuple(texts)
        if not normalized or any(not isinstance(text, str) for text in normalized):
            raise ConformanceError(f"view {view!r} must contain text records")
        views[view] = normalized

    if set(direct_boundary_hashes_by_view) != set(views):
        raise ConformanceError("direct hashes must exactly match holdout views")
    direct: dict[str, dict[str, str]] = {}
    for view in views:
        hashes = direct_boundary_hashes_by_view[view]
        if set(hashes) != set(models):
            raise ConformanceError(
                f"direct hashes for {view!r} must exactly match models"
            )
        direct[view] = {
            name: _require_digest(
                hashes[name], f"direct hash for {view!r}/{name!r}"
            )
            for name in models
        }
    return models, views, direct


def _resolve_executable(
    supplied: str | Path | None,
    command: str,
    fallbacks: Sequence[Path] = (),
) -> Path:
    candidates: list[Path] = []
    if supplied is not None:
        candidates.append(Path(supplied))
    else:
        discovered = shutil.which(command)
        if discovered:
            candidates.append(Path(discovered))
        candidates.extend(fallbacks)
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate.resolve()
    raise ConformanceError(f"required executable is unavailable: {command}")


def _run_checked(argv: Sequence[str | Path], cwd: Path) -> str:
    command = tuple(str(value) for value in argv)
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ConformanceError(
            f"command failed ({completed.returncode}): {command!r}: "
            f"{detail[-4000:]}"
        )
    return completed.stdout


def _parse_runtime_output(
    runtime: str,
    stdout: str,
    views: Mapping[str, Sequence[str]],
    model_names: Sequence[str],
) -> dict[str, dict[str, dict[str, int | str]]]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ConformanceError(f"{runtime} runtime emitted no JSON")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ConformanceError(f"{runtime} runtime emitted invalid JSON") from exc
    raw_views = payload.get("views") if isinstance(payload, dict) else None
    if not isinstance(raw_views, dict) or set(raw_views) != set(views):
        raise ConformanceError(f"{runtime} runtime returned unexpected views")

    normalized: dict[str, dict[str, dict[str, int | str]]] = {}
    for view, texts in views.items():
        expected_decisions = sum(max(len(text) - 1, 0) for text in texts)
        raw_models = raw_views[view]
        if not isinstance(raw_models, dict) or set(raw_models) != set(model_names):
            raise ConformanceError(
                f"{runtime} runtime returned unexpected models for {view!r}"
            )
        normalized[view] = {}
        for model in model_names:
            result = raw_models[model]
            if not isinstance(result, dict):
                raise ConformanceError(
                    f"{runtime} result is invalid for {view!r}/{model!r}"
                )
            decisions = result.get("decisions")
            if (
                isinstance(decisions, bool)
                or not isinstance(decisions, int)
                or decisions != expected_decisions
            ):
                raise ConformanceError(
                    f"{runtime} decision count differs for {view!r}/{model!r}"
                )
            digest = _require_digest(
                result.get("sha256"),
                f"{runtime} hash for {view!r}/{model!r}",
            )
            normalized[view][model] = {
                "decisions": decisions,
                "sha256": digest,
            }
    return normalized


def compare_boundary_hashes(
    *,
    record_texts_by_view: Mapping[str, Sequence[str]],
    direct_boundary_hashes_by_view: Mapping[str, Mapping[str, str]],
    runtime_results: Mapping[
        str, Mapping[str, Mapping[str, Mapping[str, int | str]]]
    ],
) -> dict[str, Any]:
    """Build a JSON-ready direct/Python/JS/Java conformance report."""

    if set(runtime_results) != set(RUNTIME_NAMES):
        raise ConformanceError("runtime results must contain Python, JS, and Java")
    views = {name: tuple(texts) for name, texts in record_texts_by_view.items()}
    if set(direct_boundary_hashes_by_view) != set(views):
        raise ConformanceError("direct hashes must exactly match holdout views")
    model_names: set[str] | None = None
    for view, hashes in direct_boundary_hashes_by_view.items():
        if not hashes:
            raise ConformanceError(f"direct hashes are empty for {view!r}")
        names = set(hashes)
        if model_names is None:
            model_names = names
        elif names != model_names:
            raise ConformanceError("direct model names differ between views")
        for model, digest in hashes.items():
            _require_digest(digest, f"direct hash for {view!r}/{model!r}")
    assert model_names is not None

    report_views: dict[str, Any] = {}
    passed = True
    for view, texts in views.items():
        decisions = sum(max(len(text) - 1, 0) for text in texts)
        model_reports: dict[str, Any] = {}
        view_passed = True
        for model in sorted(model_names):
            hashes = {
                "direct_encoded_evaluator": direct_boundary_hashes_by_view[view][
                    model
                ]
            }
            decision_counts = {"direct_encoded_evaluator": decisions}
            for runtime in RUNTIME_NAMES:
                try:
                    result = runtime_results[runtime][view][model]
                except KeyError as exc:
                    raise ConformanceError(
                        f"missing {runtime} result for {view!r}/{model!r}"
                    ) from exc
                count = result.get("decisions")
                if (
                    isinstance(count, bool)
                    or not isinstance(count, int)
                    or count != decisions
                ):
                    raise ConformanceError(
                        f"{runtime} decision count differs for "
                        f"{view!r}/{model!r}"
                    )
                hashes[runtime] = _require_digest(
                    result.get("sha256"),
                    f"{runtime} hash for {view!r}/{model!r}",
                )
                decision_counts[runtime] = count
            model_passed = len(set(hashes.values())) == 1
            view_passed = view_passed and model_passed
            model_reports[model] = {
                "decision_counts": decision_counts,
                "hashes": hashes,
                "passed": model_passed,
            }
        passed = passed and view_passed
        report_views[view] = {
            "internal_decisions": decisions,
            "models": model_reports,
            "passed": view_passed,
            "record_count": len(texts),
        }
    return {
        "boundary_vector_encoding": BOUNDARY_VECTOR_ENCODING,
        "passed": passed,
        "schema_version": SCHEMA_VERSION,
        "views": report_views,
    }


def run_cross_runtime_conformance(
    *,
    model_paths: Mapping[str, Path],
    record_texts_by_view: Mapping[str, Sequence[str]],
    direct_boundary_hashes_by_view: Mapping[str, Mapping[str, str]],
    budoux_worktree: Path,
    budoux_python: Path,
    node_executable: str | Path | None = None,
    java_executable: str | Path | None = None,
    javac_executable: str | Path | None = None,
    maven_executable: str | Path | None = None,
) -> dict[str, Any]:
    """Run the three isolated parsers and compare them with direct hashes."""

    models, views, direct = _validated_inputs(
        model_paths, record_texts_by_view, direct_boundary_hashes_by_view
    )
    worktree = Path(budoux_worktree).resolve()
    python = _resolve_executable(budoux_python, "python")
    node = _resolve_executable(
        node_executable, "node", (Path("/mnt/d/node.exe"),)
    )
    java = _resolve_executable(java_executable, "java")
    discovered_javac = (
        Path(javac_executable)
        if javac_executable is not None
        else (Path(value) if (value := shutil.which("javac")) else None)
    )
    if discovered_javac is not None and (
        not discovered_javac.is_file()
        or not os.access(discovered_javac, os.X_OK)
    ):
        raise ConformanceError("supplied javac executable is unavailable")
    javac = discovered_javac.resolve() if discovered_javac else None
    maven = _resolve_executable(maven_executable, "mvn")

    javascript_dir = worktree / "javascript"
    java_dir = worktree / "java"
    for directory in (worktree, javascript_dir, java_dir):
        if not directory.is_dir():
            raise ConformanceError(
                f"isolated BudouX directory is unavailable: {directory}"
            )

    request = {"models": models, "views": views}
    with tempfile.TemporaryDirectory(
        prefix=".cjk-conformance-", dir=javascript_dir
    ) as temporary_name:
        temporary = Path(temporary_name)
        request_path = temporary / "request.json"
        python_adapter = temporary / "python_adapter.py"
        javascript_adapter = temporary / "javascript_adapter.cjs"
        java_adapter = temporary / "CjkConformanceMain.java"
        request_path.write_bytes(canonical_json_bytes(request) + b"\n")
        python_adapter.write_text(_PYTHON_ADAPTER, encoding="utf-8")
        javascript_adapter.write_text(_JAVASCRIPT_ADAPTER, encoding="utf-8")
        java_adapter.write_text(_JAVA_ADAPTER, encoding="utf-8")

        python_stdout = _run_checked(
            (python, python_adapter, request_path, worktree), worktree
        )

        _run_checked((node, "scripts/copy-data.js"), javascript_dir)
        _run_checked(
            (node, "node_modules/typescript/bin/tsc"), javascript_dir
        )
        parser_javascript = javascript_dir / "dist" / "parser.js"
        if not parser_javascript.is_file():
            raise ConformanceError("JavaScript parser build did not emit parser.js")
        javascript_stdout = _run_checked(
            (
                node,
                os.path.relpath(javascript_adapter, javascript_dir),
                os.path.relpath(request_path, javascript_dir),
                os.path.relpath(parser_javascript, javascript_dir),
            ),
            javascript_dir,
        )

        _run_checked((maven, "-q", "-DskipTests", "compile"), java_dir)
        gson = (
            Path.home()
            / ".m2/repository/com/google/code/gson/gson/2.13.2/"
            "gson-2.13.2.jar"
        )
        jsoup = (
            Path.home()
            / ".m2/repository/org/jsoup/jsoup/1.22.1/jsoup-1.22.1.jar"
        )
        java_classes = java_dir / "target" / "classes"
        for dependency in (gson, jsoup, java_classes):
            if not dependency.exists():
                raise ConformanceError(
                    f"Java runtime dependency is unavailable: {dependency}"
                )
        classpath = os.pathsep.join(
            str(path) for path in (java_classes, gson, jsoup)
        )
        compiler_command: tuple[str | Path, ...]
        compiler_arguments: tuple[str | Path, ...] = (
            "-encoding",
            "UTF-8",
            "-cp",
            classpath,
            "-d",
            temporary,
            java_adapter,
        )
        if javac is not None:
            compiler_command = (javac, *compiler_arguments)
        else:
            compiler_command = (
                java,
                "-m",
                "jdk.compiler/com.sun.tools.javac.Main",
                *compiler_arguments,
            )
        _run_checked(compiler_command, java_dir)
        runtime_classpath = os.pathsep.join((str(temporary), classpath))
        java_stdout = _run_checked(
            (
                java,
                "-cp",
                runtime_classpath,
                "CjkConformanceMain",
                request_path,
            ),
            java_dir,
        )

        model_names = tuple(models)
        runtime_results = {
            "python": _parse_runtime_output(
                "python", python_stdout, views, model_names
            ),
            "javascript": _parse_runtime_output(
                "javascript", javascript_stdout, views, model_names
            ),
            "java": _parse_runtime_output(
                "java", java_stdout, views, model_names
            ),
        }
    return compare_boundary_hashes(
        record_texts_by_view=views,
        direct_boundary_hashes_by_view=direct,
        runtime_results=runtime_results,
    )


__all__ = [
    "BOUNDARY_VECTOR_ENCODING",
    "ConformanceError",
    "RUNTIME_NAMES",
    "SCHEMA_VERSION",
    "compare_boundary_hashes",
    "run_cross_runtime_conformance",
]
