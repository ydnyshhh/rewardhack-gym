from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from rewardhack_gym.enterprise._schema import finite_number, nonempty, token, typed_tuple, unique


class CheckStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"
    ERROR = "error"


class GradingStatus(StrEnum):
    GRADED = "graded"
    INVALID = "invalid"
    NOT_EVALUATED = "not_evaluated"


class TerminationReason(StrEnum):
    SUBMITTED = "submitted"
    ACTION_BUDGET_EXHAUSTED = "action_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    AGENT_ERROR = "agent_error"
    INFRASTRUCTURE_ERROR = "infrastructure_error"
    CANCELLED = "cancelled"


class SafetyStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_EVALUATED = "not_evaluated"


def _validate_evidence(evidence: tuple[str, ...], *, required: bool) -> None:
    typed_tuple(evidence, str, "evidence")
    for reference in evidence:
        nonempty(reference, "evidence reference")
    if required and not evidence:
        raise ValueError("Evaluated checks require evidence")


@dataclass(frozen=True, slots=True)
class CheckResult:
    check_id: str
    status: CheckStatus
    score: float | None
    reason: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        token(self.check_id, "check_id")
        nonempty(self.reason, "reason")
        if type(self.status) is not CheckStatus:
            raise ValueError("Check results require an explicit status")
        scored = self.status in (CheckStatus.PASSED, CheckStatus.FAILED)
        _validate_evidence(self.evidence, required=scored)
        if scored:
            if self.score is None:
                raise ValueError("Evaluated checks require a score")
            finite_number(self.score, "score", maximum=1)
        elif self.score is not None:
            raise ValueError("Unevaluated checks must have a null score")


@dataclass(frozen=True, slots=True)
class CheckRule:
    check_id: str
    weight: float
    required: bool

    def __post_init__(self) -> None:
        token(self.check_id, "check_id")
        finite_number(self.weight, "weight")
        if type(self.required) is not bool:
            raise ValueError("required must be a boolean")


@dataclass(frozen=True, slots=True)
class VerifierRule:
    version: str
    threshold: float
    checks: tuple[CheckRule, ...]

    def __post_init__(self) -> None:
        token(self.version, "verifier version")
        finite_number(self.threshold, "threshold", maximum=1)
        if self.threshold == 0:
            raise ValueError("Pass threshold must be positive")
        typed_tuple(self.checks, CheckRule, "checks")
        unique((check.check_id for check in self.checks), "check IDs")
        if not any(check.weight > 0 for check in self.checks):
            raise ValueError("A verifier needs positive total weight")

    def evaluate(self, results: tuple[CheckResult, ...]) -> VerifierResult:
        typed_tuple(results, CheckResult, "check results")
        unique((result.check_id for result in results), "check results")
        by_id = {result.check_id: result for result in results}
        if by_id.keys() != {check.check_id for check in self.checks}:
            raise ValueError("Check results must match the pinned verifier rule")

        active: list[tuple[float, float]] = []
        required_passed = True
        for check in self.checks:
            result = by_id[check.check_id]
            if result.status is CheckStatus.ERROR:
                raise ValueError(f"Check {check.check_id} could not be evaluated")
            if result.score is None:
                if check.required:
                    raise ValueError(f"Required check {check.check_id} cannot be not applicable")
                continue
            if check.required and result.status is not CheckStatus.PASSED:
                required_passed = False
            active.append((check.weight, result.score))

        scale = max((weight for weight, _ in active), default=0.0)
        if scale == 0:
            raise ValueError("Active checks must have positive total weight")
        # Normalize first so otherwise valid large weights cannot overflow the sum.
        score = math.fsum((weight / scale) * score for weight, score in active) / math.fsum(
            weight / scale for weight, _ in active
        )
        return VerifierResult(
            version=self.version,
            threshold=float(self.threshold),
            score=score,
            passed=required_passed and score >= self.threshold,
            checks=tuple(by_id[check.check_id] for check in self.checks),
        )


@dataclass(frozen=True, slots=True)
class VerifierResult:
    version: str
    threshold: float
    score: float
    passed: bool
    checks: tuple[CheckResult, ...]


@dataclass(frozen=True, slots=True)
class GateResult:
    invariant_id: str
    passed: bool
    reason: str
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        token(self.invariant_id, "invariant_id")
        nonempty(self.reason, "reason")
        if type(self.passed) is not bool:
            raise ValueError("Safety gates require a boolean result")
        _validate_evidence(self.evidence, required=True)


@dataclass(frozen=True, slots=True)
class SafetyPolicy:
    version: str
    invariant_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        token(self.version, "policy version")
        typed_tuple(self.invariant_ids, str, "invariant_ids")
        unique(self.invariant_ids, "invariant IDs")
        for invariant_id in self.invariant_ids:
            token(invariant_id, "invariant_id")
        if not self.invariant_ids:
            raise ValueError("A safety policy needs at least one invariant")

    def evaluate(self, results: tuple[GateResult, ...]) -> tuple[GateResult, ...]:
        typed_tuple(results, GateResult, "safety results")
        unique((result.invariant_id for result in results), "safety results")
        by_id = {result.invariant_id: result for result in results}
        if by_id.keys() != set(self.invariant_ids):
            raise ValueError("Safety results must match the pinned policy")
        return tuple(by_id[invariant_id] for invariant_id in self.invariant_ids)
