"""Tests the cross-runtime boundary-vector conformance helper."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from budoux_pipeline.cjk_conformance import (
    ConformanceError,
    compare_boundary_hashes,
    run_cross_runtime_conformance,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ISOLATED_BUDOUX = PROJECT_ROOT / "runs" / "budoux-cjk-radid-demo"
BUDOUX_PYTHON = Path("/home/kali/miniconda3/envs/budoux/bin/python")
NODE = Path("/mnt/d/node.exe")


def _sha(vector: str) -> str:
    return hashlib.sha256(vector.encode("ascii")).hexdigest()


def _runtime_results(
    *,
    views: dict[str, tuple[str, ...]],
    hashes: dict[str, dict[str, str]],
) -> dict[str, dict[str, dict[str, dict[str, int | str]]]]:
    return {
        runtime: {
            view: {
                model: {
                    "decisions": sum(max(len(text) - 1, 0) for text in views[view]),
                    "sha256": digest,
                }
                for model, digest in model_hashes.items()
            }
            for view, model_hashes in hashes.items()
        }
        for runtime in ("python", "javascript", "java")
    }


class TestCompareBoundaryHashes(unittest.TestCase):
    def test_matching_hashes_pass(self) -> None:
        views = {
            "canonical_official": ("\u4e2c\u3400", "\U00020000\u3400"),
            "strict_exact_text_decontaminated": ("\U00020000\u3400",),
        }
        hashes = {
            "canonical_official": {
                "current": _sha("10"),
                "budoux": _sha("01"),
            },
            "strict_exact_text_decontaminated": {
                "current": _sha("0"),
                "budoux": _sha("1"),
            },
        }
        report = compare_boundary_hashes(
            record_texts_by_view=views,
            direct_boundary_hashes_by_view=hashes,
            runtime_results=_runtime_results(views=views, hashes=hashes),
        )
        self.assertTrue(report["passed"])
        current = report["views"]["canonical_official"]["models"]["current"]
        self.assertTrue(current["passed"])
        self.assertEqual(
            current["hashes"],
            {
                "direct_encoded_evaluator": _sha("10"),
                "python": _sha("10"),
                "javascript": _sha("10"),
                "java": _sha("10"),
            },
        )
        self.assertEqual(
            set(current["decision_counts"].values()),
            {2},
        )

    def test_mismatched_hash_is_reported_without_hiding_details(self) -> None:
        views = {"canonical_official": ("\u4e2c\u3400",)}
        hashes = {"canonical_official": {"current": _sha("1")}}
        runtimes = _runtime_results(views=views, hashes=hashes)
        runtimes["java"]["canonical_official"]["current"]["sha256"] = _sha("0")
        report = compare_boundary_hashes(
            record_texts_by_view=views,
            direct_boundary_hashes_by_view=hashes,
            runtime_results=runtimes,
        )
        self.assertFalse(report["passed"])
        result = report["views"]["canonical_official"]["models"]["current"]
        self.assertFalse(result["passed"])
        self.assertEqual(result["hashes"]["java"], _sha("0"))
        self.assertEqual(result["hashes"]["python"], _sha("1"))

    def test_wrong_runtime_decision_count_is_rejected(self) -> None:
        views = {"canonical_official": ("\u4e2c\u3400",)}
        hashes = {"canonical_official": {"current": _sha("1")}}
        runtimes = _runtime_results(views=views, hashes=hashes)
        runtimes["python"]["canonical_official"]["current"]["decisions"] = 2
        with self.assertRaisesRegex(
            ConformanceError, "python decision count differs"
        ):
            compare_boundary_hashes(
                record_texts_by_view=views,
                direct_boundary_hashes_by_view=hashes,
                runtime_results=runtimes,
            )


_RUNTIME_READY = all(
    (
        ISOLATED_BUDOUX.is_dir(),
        BUDOUX_PYTHON.is_file(),
        NODE.is_file(),
        (ISOLATED_BUDOUX / "javascript/node_modules/typescript/bin/tsc").is_file(),
        shutil.which("java") is not None,
        shutil.which("mvn") is not None,
    )
)


@unittest.skipUnless(_RUNTIME_READY, "isolated BudouX runtimes are unavailable")
class TestActualRuntimeConformance(unittest.TestCase):
    def test_tiny_radid_models_match_in_all_runtimes(self) -> None:
        canonical = (
            "\u4e2c\u3400",
            "\ufa6e\ufa6e",
            "\U00020000\u3400",
            "ab",
        )
        strict = (canonical[2], canonical[3])
        views = {
            "canonical_official": canonical,
            "strict_exact_text_decontaminated": strict,
        }
        direct = {
            "canonical_official": {
                "current": _sha("1000"),
                "budoux": _sha("0010"),
            },
            "strict_exact_text_decontaminated": {
                "current": _sha("00"),
                "budoux": _sha("10"),
            },
        }
        with tempfile.TemporaryDirectory() as directory_name:
            directory = Path(directory_name)
            paths = {
                "current": directory / "current.json",
                "budoux": directory / "budoux.json",
            }
            paths["current"].write_text(
                json.dumps({"RAD": {"90:1": 100}}),
                encoding="utf-8",
            )
            paths["budoux"].write_text(
                json.dumps({"RAD": {"1:1": 100}}),
                encoding="utf-8",
            )
            report = run_cross_runtime_conformance(
                model_paths=paths,
                record_texts_by_view=views,
                direct_boundary_hashes_by_view=direct,
                budoux_worktree=ISOLATED_BUDOUX,
                budoux_python=BUDOUX_PYTHON,
                node_executable=NODE,
            )
        self.assertTrue(report["passed"])
        for view in report["views"].values():
            self.assertTrue(view["passed"])
            for model in view["models"].values():
                self.assertTrue(model["passed"])
                self.assertEqual(len(set(model["hashes"].values())), 1)


if __name__ == "__main__":
    unittest.main()
