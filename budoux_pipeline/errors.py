"""Typed failures and the public process exit-code contract."""

from __future__ import annotations

from enum import IntEnum


class ExitCode(IntEnum):
    """Stable public exit codes."""

    SUCCESS = 0
    VALIDATION = 2
    RESOURCE_PREFLIGHT = 3
    ARTIFACT_INTEGRITY = 4
    RUNTIME = 5


class PipelineError(Exception):
    """Base class for an expected, human-readable pipeline failure."""

    exit_code: ExitCode = ExitCode.RUNTIME

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail

    def __str__(self) -> str:
        if self.detail:
            return f"{self.message}: {self.detail}"
        return self.message


class ConfigurationError(PipelineError):
    """The public configuration or raw input is invalid."""

    exit_code = ExitCode.VALIDATION


class ResourcePreflightError(PipelineError):
    """The requested work cannot safely fit the available resources."""

    exit_code = ExitCode.RESOURCE_PREFLIGHT


class ArtifactIntegrityError(PipelineError):
    """A durable artifact, manifest, or identity check failed."""

    exit_code = ExitCode.ARTIFACT_INTEGRITY


class PipelineRuntimeError(PipelineError):
    """Execution or numerical validation failed."""

    exit_code = ExitCode.RUNTIME


# Short aliases are useful at low-level call sites while the long names remain
# the descriptive public API.
ConfigError = ConfigurationError
ResourceError = ResourcePreflightError
IntegrityError = ArtifactIntegrityError
RuntimeFailure = PipelineRuntimeError


__all__ = [
    "ArtifactIntegrityError",
    "ConfigError",
    "ConfigurationError",
    "ExitCode",
    "IntegrityError",
    "PipelineError",
    "PipelineRuntimeError",
    "ResourceError",
    "ResourcePreflightError",
    "RuntimeFailure",
]
