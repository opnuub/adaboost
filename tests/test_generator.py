from __future__ import annotations

from pathlib import Path

from generator import (
    GeneratorConfig,
    external_memory_probe_config,
    generate_source,
)


def test_generation_is_deterministic_and_meets_exact_boundary_target(
    tmp_path: Path,
) -> None:
    config = GeneratorConfig("unit", 17, 257)
    first = generate_source(tmp_path / "first.txt", config)
    second = generate_source(tmp_path / "second.txt", config)

    assert first["generated_boundaries"] == 257
    assert second["generated_boundaries"] == 257
    assert first["sha256"] == second["sha256"]
    assert (tmp_path / "first.txt").read_bytes() == (
        tmp_path / "second.txt"
    ).read_bytes()


def test_external_memory_probe_streams_past_four_buffer_lengths(
    tmp_path: Path,
) -> None:
    buffer_bytes = 4096
    config = external_memory_probe_config(buffer_bytes)
    report = generate_source(tmp_path / "probe.txt", config)

    assert report["size_bytes"] >= 4 * buffer_bytes
    assert report["generated_boundaries"] >= config.boundaries
    assert report["size_bytes"] == (tmp_path / "probe.txt").stat().st_size
