from __future__ import annotations

from pathlib import Path

import pytest

from feasibility_harness import (
    FeasibilityBlocked,
    ManualFeasibilitySession,
    run_manual_feasibility,
    validate_completed_report,
)


pytestmark = pytest.mark.manual


@pytest.fixture(scope="session")
def manual_feasibility_session() -> ManualFeasibilitySession:
    """Retain compact evidence; each large disposable is cleaned by the harness."""

    session = ManualFeasibilitySession.create()
    yield session
    session.observe_hard_gates("pytest-session:final")


def test_generated_profile_feasibility(
    manual_feasibility_session: ManualFeasibilitySession,
) -> None:
    report = run_manual_feasibility(manual_feasibility_session)
    if report["status"] == "blocked":
        pytest.skip(
            f"{report['blocked_reason']}; compact report: "
            f"{manual_feasibility_session.report_path}"
        )
    validate_completed_report(report)
    assert Path(manual_feasibility_session.report_path).is_file()


def test_blocked_exception_is_reserved_for_hard_gates() -> None:
    assert issubclass(FeasibilityBlocked, RuntimeError)
