"""Deterministic counter-based corpora for the fast and manual test tiers.

This module is deliberately test-only.  The installed/public pipeline consumes
the generated UTF-8 source but has no corpus-generation command or profile.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


GENERATOR_SCHEMA_VERSION = 1
GENERATOR_SOURCE_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SEEDS = {
    "exact-shadow": 48_443_001,
    "sharded-demo": 48_443_002,
    "scale": 48_443_003,
    "external-memory-probe": 48_443_004,
}


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")


@dataclass(frozen=True)
class GeneratorConfig:
    profile: str
    seed: int
    boundaries: int
    minimum_serialized_bytes: int = 0

    def canonical(self) -> dict[str, object]:
        return {
            "schema_version": GENERATOR_SCHEMA_VERSION,
            "profile": self.profile,
            "seed": self.seed,
            "boundaries": self.boundaries,
            "minimum_serialized_bytes": self.minimum_serialized_bytes,
            "generator_source_sha256": GENERATOR_SOURCE_SHA256,
        }

    @property
    def configuration_hash(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.canonical())).hexdigest()


class CounterSHA256:
    def __init__(self, seed: int, namespace: str) -> None:
        self._prefix = canonical_json_bytes(
            {
                "schema_version": GENERATOR_SCHEMA_VERSION,
                "seed": seed,
                "namespace": namespace,
            }
        )
        self._counter = 0
        self._pool = b""

    def _refill(self) -> None:
        self._pool += hashlib.sha256(
            self._prefix + self._counter.to_bytes(16, "big")
        ).digest()
        self._counter += 1

    def take(self, count: int) -> bytes:
        while len(self._pool) < count:
            self._refill()
        result, self._pool = self._pool[:count], self._pool[count:]
        return result

    def below(self, bound: int) -> int:
        if bound <= 0:
            raise ValueError("bound must be positive")
        width = max(1, (bound.bit_length() + 7) // 8)
        ceiling = 1 << (width * 8)
        cutoff = ceiling - (ceiling % bound)
        while True:
            value = int.from_bytes(self.take(width), "big")
            if value < cutoff:
                return value % bound


_ALPHABET = tuple(
    "今日は明日昨日天気気候図書館本友達駅前朝温茶読む待合良私雨風空海山川"
    "甲乙丙丁戊己庚辛壬癸一二三四五六七八九零"
)


def _sentences(config: GeneratorConfig) -> Iterator[str]:
    rng = CounterSHA256(config.seed, config.profile)
    emitted = 0
    template_index = 0
    # Alternating templates deliberately repeat local contexts both with and
    # without a boundary.  That creates conflicts while retaining both classes,
    # feature skew, common/rare features, and worker-size skew.
    while emitted < config.boundaries:
        length = 5 + rng.below(20)
        chars = [_ALPHABET[rng.below(len(_ALPHABET))] for _ in range(length)]
        if template_index % 7 == 0:
            chars = list("今日は良い天気です")
        elif template_index % 11 == 0:
            chars = list("昨日は良い天気です")
        pieces: list[str] = []
        for index, char in enumerate(chars):
            pieces.append(char)
            emitted += 1
            if emitted >= config.boundaries:
                break
            # Common breaks plus a deterministic rare path.  On alternating
            # copies of the fixed context, move one separator to create exact
            # conflict keys.
            should_break = (
                (index + template_index) % 4 == 2
                or rng.below(97) == 0
                or (template_index % 14 == 7 and index == 3)
            )
            if should_break:
                pieces.append("▁")
        template_index += 1
        yield "".join(pieces)


def generate_source(path: Path, config: GeneratorConfig) -> dict[str, object]:
    """Generate a source atomically and return its compact deterministic report."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temporary = path.parent / f".{path.name}.tmp-{os.getpid()}"
    digest = hashlib.sha256()
    size = 0
    boundaries = 0
    with temporary.open("xb", buffering=0) as output:
        while boundaries < config.boundaries or size < config.minimum_serialized_bytes:
            remaining_boundaries = max(0, config.boundaries - boundaries)
            remaining_bytes = max(0, config.minimum_serialized_bytes - size)
            # A byte-target-only external-memory probe must not rebuild the
            # generator for one character at a time.  Japanese source
            # characters consume at least three serialized bytes, so this
            # creates useful bounded batches without materializing a corpus.
            byte_target_boundaries = min(
                8192,
                max(1, (remaining_bytes + 2) // 3),
            )
            batch_boundaries = max(
                1,
                remaining_boundaries,
                byte_target_boundaries if remaining_bytes else 0,
            )
            for sentence in _sentences(
                GeneratorConfig(
                    profile=config.profile,
                    seed=config.seed + boundaries,
                    boundaries=batch_boundaries,
                )
            ):
                data = sentence.encode("utf-8") + b"\n"
                output.write(data)
                digest.update(data)
                size += len(data)
                boundaries += len(sentence.replace("▁", ""))
                if (
                    boundaries >= config.boundaries
                    and size >= config.minimum_serialized_bytes
                ):
                    break
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    directory_fd = os.open(path.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    return {
        "schema_version": GENERATOR_SCHEMA_VERSION,
        "configuration": config.canonical(),
        "configuration_hash": config.configuration_hash,
        "path": str(path.resolve()),
        "size_bytes": size,
        "generated_boundaries": boundaries,
        "sha256": digest.hexdigest(),
    }


def exact_shadow_config(prefix: bool = False) -> GeneratorConfig:
    return GeneratorConfig(
        "exact-shadow-prefix" if prefix else "exact-shadow",
        SEEDS["exact-shadow"],
        2_000 if prefix else 5_000,
    )


def sharded_demo_candidates() -> Iterator[GeneratorConfig]:
    for boundaries in (200_000, 100_000, 50_000, 25_000):
        yield GeneratorConfig("sharded-demo", SEEDS["sharded-demo"], boundaries)


def scale_configs(base: int = 25_000) -> tuple[GeneratorConfig, ...]:
    if base < 3_125:
        raise ValueError("scale benchmark base may not fall below 3,125")
    return tuple(
        GeneratorConfig(f"scale-{factor}x", SEEDS["scale"], base * factor)
        for factor in (1, 4, 8)
    )


def external_memory_probe_config(active_data_buffer_bytes: int) -> GeneratorConfig:
    return GeneratorConfig(
        "external-memory-probe",
        SEEDS["external-memory-probe"],
        1,
        minimum_serialized_bytes=4 * active_data_buffer_bytes,
    )
