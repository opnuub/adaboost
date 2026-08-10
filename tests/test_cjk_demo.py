from __future__ import annotations

import hashlib
import io
from pathlib import Path
import zipfile

import pytest

from budoux_pipeline import cjk_demo_cli as demo_cli
from budoux_pipeline import cjk_demo_workflow as workflow
from budoux_pipeline.cjk_demo import (
    APPROVED_DEMO_MANIFEST,
    DemoDataError,
    GoldRecord,
    PrefixSelection,
    acquire_icwb2_archive,
    approved_demo_manifest,
    canonical_token_stream,
    ends_at_strict_terminal,
    extract_verified_prefix,
    iter_delimited_records,
    iter_hkcancor_records,
    iter_scorer_normalized_records,
    validate_demo_manifest,
    verified_icwb2_members,
)
from budoux_pipeline.cjk_demo_workflow import (
    EvaluationResult,
    HoldoutSelection,
    SentenceOutcome,
    TrainerExecution,
    TrainerSpec,
    assemble_official_holdout_views,
    build_demo_report,
    capture_repository_states,
    evaluate_integer_models,
    feature_catalogue_overlap,
    paired_clustered_bootstrap,
    retained_feature_catalogue_comparison,
    run_native_trainers,
    write_demo_report_bundle,
    write_shared_radid_tsv_prefixes,
)
from budoux_pipeline.storage import write_catalogue


def _record(source: str, record_id: str, tokens: tuple[str, ...], raw: int) -> GoldRecord:
    return GoldRecord(source, record_id, tokens, raw, raw)


def _prefix(source: str, record: GoldRecord, *, full: int | None = None) -> PrefixSelection:
    canonical = canonical_token_stream((record,))
    return PrefixSelection(
        source_id=source,
        records=(record,),
        full_token_count=full or record.token_count,
        target_tokens=record.token_count,
        token_count=record.token_count,
        char_count=record.char_count,
        raw_record_cutoff=record.raw_end,
        canonical_size=len(canonical),
        canonical_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def test_approved_manifest_locks_prefixes_and_official_holdouts() -> None:
    validate_demo_manifest(APPROVED_DEMO_MANIFEST)
    copy = approved_demo_manifest()
    assert copy is not APPROVED_DEMO_MANIFEST
    assert copy["source_order"] == ["hk", "pku", "msr", "cityu", "as"]
    assert copy["sources"]["msr"]["total_tokens"] == 2_368_391
    assert copy["sources"]["cityu"]["total_tokens"] == 1_455_630
    assert copy["combined_prefix"] == {
        "selected_tokens": 210_965,
        "selected_chars": 332_691,
        "encoded_rows": 332_691,
        "positive_rows": 210_965,
        "negative_rows": 121_726,
    }
    assert {
        source: copy["sources"][source]["gold"]["strict_internal_decisions"]
        for source in copy["source_order"]
    } == {
        "hk": 180_467,
        "pku": 170_763,
        "msr": 180_321,
        "cityu": 66_197,
        "as": 182_628,
    }
    assert copy["holdout"]["strict_internal_decisions"] == 780_376
    assert {
        source: copy["sources"][source]["gold"]["canonical_internal_decisions"]
        for source in copy["source_order"]
    } == {
        "hk": 181_531,
        "pku": 170_789,
        "msr": 180_370,
        "cityu": 66_197,
        "as": 183_252,
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    (("sentence.", True), ("sentence.]'", True), ("sentence?", True), ("clause,", False), ("", False)),
)
def test_strict_terminal_rule(text: str, expected: bool) -> None:
    assert ends_at_strict_terminal(text) is expected


def test_scorer_normalization_is_utf8_sig_splitlines_and_unicode_split() -> None:
    raw = b"\xef\xbb\xbfA  B\n\nC\tD\n" + "E\u3000F\n".encode()
    records = tuple(iter_scorer_normalized_records(raw, source_id="x"))
    assert [record.tokens for record in records] == [
        ("A", "B"),
        ("C", "D"),
        ("E", "F"),
    ]
    assert [record.raw_start for record in records] == [1, 3, 4]


def _tiny_archive_manifest() -> tuple[dict[str, object], bytes, bytes]:
    member_name = "icwb2-data/training/toy_training.utf8"
    member = b"A B.\nC D.\n"
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as bundle:
        bundle.writestr(member_name, member)
    archive = stream.getvalue()
    canonical = "▁A▁B.▁".encode()
    manifest: dict[str, object] = {
        "schema_version": 1,
        "name": "fixture",
        "feature_contract": "cjk_radid_u16_v1",
        "source_order": ["toy"],
        "selection": {"numerator": 1, "denominator": 2},
        "holdout": {},
        "icwb2": {
            "url": "fixture://icwb2",
            "size": len(archive),
            "sha256": hashlib.sha256(archive).hexdigest(),
        },
        "sources": {
            "toy": {
                "kind": "icwb2_lines",
                "delimiter": " ",
                "member": member_name,
                "raw_size": len(member),
                "raw_sha256": hashlib.sha256(member).hexdigest(),
                "raw_lines": 2,
                "total_tokens": 4,
                "prefix": {
                    "target_tokens": 2,
                    "source_record_cutoff": 1,
                    "raw_record_cutoff": 1,
                    "selected_tokens": 2,
                    "selected_chars": 3,
                    "canonical_size": len(canonical),
                    "canonical_sha256": hashlib.sha256(canonical).hexdigest(),
                    "terminal": ".",
                },
            }
        },
        "combined_prefix": {},
    }
    return manifest, archive, member


def test_archive_acquisition_and_member_verification_are_hash_gated() -> None:
    manifest, archive, member = _tiny_archive_manifest()
    fetched_urls: list[str] = []

    def fetch(url: str) -> io.BytesIO:
        fetched_urls.append(url)
        return io.BytesIO(archive)

    assert acquire_icwb2_archive(fetch, manifest) == archive
    assert fetched_urls == ["fixture://icwb2"]
    assert verified_icwb2_members(archive, manifest) == {"toy": member}
    with pytest.raises(DemoDataError, match="SHA-256"):
        acquire_icwb2_archive(lambda _: archive[:-1] + b"x", manifest)


def test_native_delimiter_prefix_preserves_attached_nonblank_space() -> None:
    manifest, archive, _ = _tiny_archive_manifest()
    raw = verified_icwb2_members(archive, manifest)["toy"]
    records = tuple(iter_delimited_records(raw, source_id="toy", delimiter=" "))
    selected = extract_verified_prefix(
        records,
        source_id="toy",
        source_spec=manifest["sources"]["toy"],  # type: ignore[index]
    )
    assert selected.to_dict()["source_record_cutoff"] == 1
    spaced = tuple(iter_delimited_records(b"A   B.\n", source_id="x", delimiter="  "))
    assert spaced[0].tokens == ("A", " B.")


def test_hkcancor_xml_uses_locked_filters_and_first_file(tmp_path: Path) -> None:
    (tmp_path / "later").write_text(
        "<sent><sent_tag>later/n/x/\n./w/x/</sent_tag></sent>", encoding="utf-8"
    )
    (tmp_path / "first").write_text(
        """
<sent><sent_tag>
A:/x/x/
Cantonese/n/x/
ABC/n/x/
./w/x/
</sent_tag></sent>
<sent><sent_tag>B:/x/x/
okay/e/x/
./w/x/</sent_tag></sent>
""".strip(),
        encoding="utf-8",
    )
    records = tuple(iter_hkcancor_records(tmp_path, first_file="first"))
    assert [record.tokens for record in records] == [(".",), (".",), (".",)]


def test_official_holdout_uses_global_exact_text_and_preserves_as_clusters(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sources = ("hk", "pku", "msr", "cityu", "as")
    training = {
        source: _record(source, f"{source}:train", ("leak",), 1)
        for source in sources
    }
    prefixes = {source: _prefix(source, training[source]) for source in sources}
    manifest: dict[str, object] = {
        "source_order": list(sources),
        "holdout": {"strict_internal_decisions": 10},
        "sources": {
            "hk": {
                "first_file": "train",
                "gold": {
                    "exclude_file": "train",
                    "conversation_files": 1,
                    "canonical_internal_decisions": 2,
                    "strict_internal_decisions": 2,
                },
            },
            **{
                source: {
                    "gold": {
                        "canonical_internal_decisions": 5,
                        "strict_internal_decisions": 2,
                    }
                }
                for source in sources[1:]
            },
        },
    }
    monkeypatch.setattr(
        workflow,
        "verified_icwb2_members",
        lambda archive, supplied: {source: b"leak\n" for source in sources[1:]},
    )
    monkeypatch.setattr(
        workflow,
        "verified_icwb2_gold_members",
        lambda archive, supplied: {
            source: b"leak\nAB C\n" for source in sources[1:]
        },
    )
    hk_records = (
        _record("hk", "hk:train:sent:1", ("leak",), 1),
        _record("hk", "hk:held:sent:1", ("AB", "C"), 2),
    )
    monkeypatch.setattr(
        workflow, "iter_hkcancor_records", lambda *args, **kwargs: iter(hk_records)
    )
    (tmp_path / "train").write_text("fixture")
    (tmp_path / "held").write_text("fixture")
    views = assemble_official_holdout_views(
        b"fixture", tmp_path, prefixes, manifest=manifest
    )
    assert views["canonical_official"].to_dict()["total"]["internal_decisions"] == 22
    strict = views["strict_exact_text_decontaminated"]
    assert strict.to_dict()["total"]["internal_decisions"] == 10
    as_ids = [record.record_id for record in strict.records if record.source_id == "as"]
    assert all(":terminal-group:" in record_id for record_id in as_ids)


def _context_features(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    return tuple(
        f"U{index}:{value}"
        for index, value in enumerate(context)
        if value != "▔"
    )


def test_shared_prefix_tsv_resets_context_only_at_source_edges(tmp_path: Path) -> None:
    first = _record("a", "a:1", ("A", "."), 1)
    second = _record("b", "b:1", ("B", "."), 1)
    prefixes = {"a": _prefix("a", first), "b": _prefix("b", second)}
    target = tmp_path / "shared.tsv"
    identity = write_shared_radid_tsv_prefixes(
        prefixes, ("a", "b"), target, label_scale=7, feature_factory=_context_features
    )
    lines = target.read_text().splitlines()
    second_source_first = lines[first.char_count].split("	")[1:]
    assert identity.context_scope == "per_source_prefix"
    assert identity.rows == first.char_count + second.char_count
    assert not any(feature.startswith(("U0:", "U1:")) for feature in second_source_first)
    assert "U2:B" in second_source_first


def _cur_feature(
    context: tuple[str, str, str, str, str, str],
) -> tuple[str, ...]:
    return (f"CUR:{context[2]}",)


def test_integer_scoring_uses_baseline_and_reports_vectors_exact_records_and_pairs() -> None:
    records = (
        _record("a", "a:1", ("A", "BC"), 1),
        _record("b", "b:1", ("D", "EF"), 1),
    )
    good = {"CUR": {"A": 1, "B": -1, "D": 1, "E": -1}}
    bad = {"CUR": {"A": -1, "B": 1, "D": -1, "E": 1}}
    result = evaluate_integer_models(
        records, {"good": good, "bad": bad}, feature_factory=_cur_feature
    )
    assert result.metrics["good"]["micro"]["accuracy"] == 1.0
    assert result.metrics["bad"]["micro"]["accuracy"] == 0.0
    assert result.metrics["good"]["micro"]["exact_record_accuracy"] == 1.0
    assert result.metrics["good"]["boundary_vector_sha256"] == hashlib.sha256(
        b"1010"
    ).hexdigest()
    assert result.pairwise["good__vs__bad"]["micro"]["agreement_rate"] == 0.0

    biased = {"CUR": {"A": 3, "B": 1, "unused": 4}}
    baseline = evaluate_integer_models(
        (records[0],), {"biased": biased}, feature_factory=_cur_feature
    )
    assert baseline.metrics["biased"]["total_model_weight"] == 8
    assert baseline.metrics["biased"]["boundary_vector_sha256"] == hashlib.sha256(
        b"00"
    ).hexdigest()


def test_bootstrap_is_equal_source_macro_clustered_and_has_correct_equivalence() -> None:
    outcomes = (
        SentenceOutcome("a", "a:1", "a:1", 1, {"x": 1, "y": 0, "z": 1}),
        SentenceOutcome("b", "b:1", "b:1", 9, {"x": 0, "y": 0, "z": 0}),
        SentenceOutcome("hk", "hk:f:sent:1", "hk:f", 2, {"x": 2, "y": 0, "z": 2}),
        SentenceOutcome("hk", "hk:f:sent:2", "hk:f", 2, {"x": 2, "y": 0, "z": 2}),
    )
    evaluation = EvaluationResult(metrics={}, pairwise={}, outcomes=outcomes)
    macro = paired_clustered_bootstrap(
        evaluation, "x", "y", replicates=10_000, seed="fixture"
    )
    assert macro["source_point_deltas"]["a"] == 1.0
    assert macro["source_point_deltas"]["b"] == 0.0
    assert macro["point_delta"] == pytest.approx(2.0 / 3.0)
    assert macro["strata"]["hk"] == 1
    assert not macro["target_met"]
    assert macro["materially_different"]
    identical = paired_clustered_bootstrap(
        evaluation, "x", "z", replicates=10_000, seed="fixture"
    )
    assert identical["target_met"]
    assert identical["conclusion"] == "equivalent"
    with pytest.raises(DemoDataError, match="exactly 10000"):
        paired_clustered_bootstrap(evaluation, "x", "z", replicates=100)


def test_native_orchestration_has_no_timeout_argument_and_stops_on_failure(
    tmp_path: Path,
) -> None:
    calls: list[str] = []

    def fake_runner(spec: TrainerSpec) -> TrainerExecution:
        calls.append(spec.name)
        return TrainerExecution(
            returncode=0 if spec.name == "current" else 3,
            stdout=spec.name.encode(),
            stderr=b"problem" if spec.name == "budoux" else b"",
            telemetry={"peak_rss_bytes": 1234},
        )

    log_directory = str(tmp_path / "logs")
    specs = (
        TrainerSpec(
            "current", ("fake", "current"), str(tmp_path), log_directory=log_directory
        ),
        TrainerSpec(
            "budoux", ("fake", "budoux"), str(tmp_path), log_directory=log_directory
        ),
        TrainerSpec(
            "never", ("fake", "never"), str(tmp_path), log_directory=log_directory
        ),
    )
    result = run_native_trainers(specs, runner=fake_runner)
    assert not result["success"]
    assert calls == ["current", "budoux"]
    assert "timeout_seconds" not in result["trainers"][0]
    assert (tmp_path / "logs" / "current.stdout.log").read_bytes() == b"current"
    assert (tmp_path / "logs" / "budoux.stderr.log").read_bytes() == b"problem"
    assert result["trainers"][0]["logs"]["stdout"]["sha256"] == hashlib.sha256(
        b"current"
    ).hexdigest()
    assert "free_bytes_before" in result["trainers"][0]["disk"]


def test_feature_catalogue_overlap_reports_groups() -> None:
    result = feature_catalogue_overlap(
        {"UW3": {"A": 1, "B": 2}, "RAD": {"1:2": 3}},
        {"UW3": {"B": 9, "C": 1}, "RAD": {"1:2": 2}},
    )
    assert result["intersection"] == 2
    assert result["only_model_a"] == 1
    assert result["only_model_b"] == 1
    assert result["by_group"]["UW3"]["jaccard"] == pytest.approx(1 / 3)


def test_true_retained_catalogue_comparison_uses_native_order(tmp_path: Path) -> None:
    shared = tmp_path / "shared.tsv"
    shared.write_text(
        "1\tUW3:A\tRAD:1\n0\tUW3:B\n1\tUW3:A\n", encoding="utf-8"
    )
    catalogue = tmp_path / "catalogue.bin"
    write_catalogue(
        (("UW3:A", 2, 0), ("RAD:1", 1, 1), ("UW3:B", 1, 2)),
        catalogue,
        feature_count=3,
    )
    comparison = retained_feature_catalogue_comparison(
        catalogue, shared, feature_threshold=0
    )
    assert comparison["kind"] == "native_retained_training_catalogues"
    assert comparison["ordered_equal"]
    assert comparison["current"]["count"] == 3
    assert comparison["current"]["ordered_features_sha256"] == comparison["budoux"][
        "ordered_features_sha256"
    ]
    assert comparison["set_overlap"]["jaccard"] == 1.0


def test_gpu_probe_and_training_telemetry_require_target_device() -> None:
    probe = demo_cli._validate_budoux_gpu_probe(
        {
            "jax": "0.6.2",
            "jaxlib": "0.6.2",
            "devices": [
                {
                    "platform": "gpu",
                    "device_kind": "NVIDIA GeForce RTX 5060 Ti",
                    "repr": "cuda:0",
                }
            ],
        }
    )
    assert probe["selected_devices"][0]["repr"] == "cuda:0"
    telemetry = demo_cli._summarize_budoux_telemetry(
        {
            "schema": "budoux_training_telemetry_v1",
            "backend": "gpu",
            "jax_version": "0.6.2",
            "jaxlib_version": "0.6.2",
            "devices": [
                {
                    "platform": "gpu",
                    "device_kind": "NVIDIA GeForce RTX 5060 Ti",
                    "memory_stats": {"peak_bytes_in_use": 123_456},
                }
            ],
            "timings": {"training_wall_seconds": 1.0},
            "training": {
                "iterations": 10_000,
                "feature_threshold": 10,
                "out_span": 1_000,
            },
        }
    )
    assert telemetry["backend"] == "gpu"
    assert telemetry["peak_bytes_in_use"] == 123_456
    with pytest.raises(DemoDataError, match="RTX 5060 Ti"):
        demo_cli._validate_budoux_gpu_probe(
            {
                "jax": "0.6.2",
                "jaxlib": "0.6.2",
                "devices": [{"platform": "cpu", "device_kind": "CPU", "repr": "cpu:0"}],
            }
        )


def test_native_specs_use_isolated_repo_separate_pythons_and_exact_rounds(
    demo_workspace: Path,
) -> None:
    run_root = demo_workspace / "cjk-demo"
    run_root.mkdir()
    specs = demo_cli.native_trainer_specs(
        run_root,
        ada_python=demo_cli.DEFAULT_ADA_PYTHON,
        budoux_python=demo_cli.DEFAULT_BUDOUX_PYTHON,
        current_root=demo_cli.PROJECT_ROOT,
        budoux_root=demo_cli.DEFAULT_BUDOUX_ROOT,
    )
    assert len(specs) == 4
    assert specs[0].argv[0] == str(demo_cli.DEFAULT_ADA_PYTHON)
    assert specs[2].argv[0] == str(demo_cli.DEFAULT_BUDOUX_PYTHON)
    assert specs[2].argv[specs[2].argv.index("--iter") + 1] == "10000"
    assert specs[2].argv[specs[2].argv.index("--out-span") + 1] == "1000"
    assert specs[2].argv[specs[2].argv.index("--telemetry-json") + 1].endswith(
        "budoux-native/telemetry.json"
    )
    assert specs[2].environment["JAX_PLATFORMS"] == "cuda"
    assert all(spec.log_directory == str(run_root / "logs") for spec in specs)
    assert specs[3].argv[specs[3].argv.index("--scale") + 1] == "1000"
    assert str(demo_cli.DEFAULT_BUDOUX_ROOT).startswith(str(demo_cli.RUNS_ROOT))
    config = demo_cli._current_config(run_root, run_root / "shared.tsv")
    assert config["training"] == {
        "rounds": 10_000,
        "checkpoint_every_rounds": 1_000,
    }
    args = demo_cli._parser().parse_args(["train", "--run-root", str(run_root)])
    assert args.ada_python == demo_cli.DEFAULT_ADA_PYTHON
    assert args.budoux_python == demo_cli.DEFAULT_BUDOUX_PYTHON


def test_repository_snapshot_and_report_bundle_use_injected_runner(
    tmp_path: Path,
) -> None:
    commands: list[tuple[str, ...]] = []

    def fake_git(argv: tuple[str, ...]) -> tuple[int, bytes, bytes]:
        commands.append(argv)
        if "rev-parse" in argv:
            return 0, b"a" * 40 + b"\n", b""
        if "symbolic-ref" in argv:
            return 0, b"codex/test\n", b""
        if "status" in argv:
            return 0, b"?? fixture.txt\0", b""
        if "--cached" in argv:
            return 0, b"staged", b""
        return 0, b"unstaged", b""

    snapshot = capture_repository_states({"current": tmp_path}, runner=fake_git)
    state = snapshot["repositories"]["current"]
    assert state["head"] == "a" * 40
    assert state["dirty"]
    assert state["status_entries"] == ["?? fixture.txt"]
    assert len(commands) == 5

    report = {
        "schema_version": 1,
        "kind": "fixture",
        "manifest_sha256": "b" * 64,
        "prefixes": {},
        "holdouts": {},
        "native_training": {},
        "paired_bootstraps": {},
    }
    identities = write_demo_report_bundle(tmp_path, report)
    assert (tmp_path / "report.json").read_bytes().startswith(b"{")
    assert (tmp_path / "report.md").read_text().startswith("# CJK RadID")
    assert identities["json"]["sha256"] == hashlib.sha256(
        (tmp_path / "report.json").read_bytes()
    ).hexdigest()


def test_build_report_keeps_prefix_holdout_and_catalogue_identities() -> None:
    training = _record("toy", "toy:train", ("A", "."), 1)
    prefix = _prefix("toy", training)
    held = _record("toy", "toy:test", ("B", "."), 2)
    holdout = HoldoutSelection(
        view="canonical_official",
        records=(held,),
        source_order=("toy",),
        manifest_sha256="c" * 64,
    )
    manifest = {
        "schema_version": 1,
        "feature_contract": "cjk_radid_u16_v1",
        "source_order": ["toy"],
    }
    report = build_demo_report(
        manifest=manifest,
        prefixes={"toy": prefix},
        holdouts={"canonical_official": holdout},
        retained_catalogues={"intersection": 1},
    )
    assert report["prefixes"]["toy"]["canonical_sha256"] == prefix.canonical_sha256
    assert report["holdouts"]["canonical_official"]["total"]["internal_decisions"] == 1
    assert report["retained_feature_catalogues"]["intersection"] == 1
