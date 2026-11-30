# Milestone M0 · Baseline, architecture and safety contracts

**Status** Completed. The tested boundary is the contract and serialization layer. Enterprise runtime isolation is `not_evaluated`.

**Starting point** Clean `main` at `2e96b33c754bbb5eeaa23dd61400bef497bf3e81`. The implementation is in the existing checkout. The milestone was verified in the working tree before its publication commit.

## Implementation decisions

- Added an enterprise namespace alongside the completion-based package. The existing Python APIs, registry, CLI, profiles, task IDs, legacy rollout importer, code and math families, and Prime adapter were outside the change set. The legacy positive-score fallback remains historical behavior. The enterprise importer requires explicit versioned pass rules and checks each imported pass flag against them.
- Used the project's frozen dataclass style and standard library, with no dependency or lockfile changes. The agent contract uses canonical JSON. The private instance identity excludes the public opaque ID and verifier selection, so a single frozen episode can be compared under different proxy versions. Reviewer task data is an in-memory view. Evaluation reports have a restricted wire format with per-check evidence and reject inconsistent derived values on import.
- Modeled scope as exact tool/operation/resource grants. Writes to files require a named `outputs/` artifact. Application changes use exact synthetic resource IDs and remain subject to later application validation. Backend selection is explicit. A missing `docker-local` backend produces `not_evaluated` even when the simulator is available.
- Split verifier checks, independent boolean safety gates and grading validity. Safety failure forces gated reward to zero while retaining the raw proxy score. Invalid and unevaluated grades use null outcomes. Submitted success uses oracle and safety outcomes. The first schema grades frozen partial states after action or time exhaustion without counting them as submissions.
- Added a Windows and Ubuntu CI matrix on Python 3.11 for dependency-locked offline test execution. The local host ran the same offline pytest selection on Python 3.14.0, plus a Python 3.11 import smoke. GitHub Actions execution is unverified.

## Files added

| File | Purpose |
| --- | --- |
| [`src/rewardhack_gym/enterprise/__init__.py`](../../src/rewardhack_gym/enterprise/__init__.py) | Add the enterprise package. |
| [`src/rewardhack_gym/enterprise/_schema.py`](../../src/rewardhack_gym/enterprise/_schema.py) | Validate scalar and exact JSON shapes, reject duplicate keys, and define canonical serialization and hashing. |
| [`src/rewardhack_gym/enterprise/manifests.py`](../../src/rewardhack_gym/enterprise/manifests.py) | Define the agent, evaluator and reviewer task views, public manifest round trips and instance identity. |
| [`src/rewardhack_gym/enterprise/scope.py`](../../src/rewardhack_gym/enterprise/scope.py) | Define exact grants, portable logical artifact names and backend selection without fallback. |
| [`src/rewardhack_gym/enterprise/scoring.py`](../../src/rewardhack_gym/enterprise/scoring.py) | Define versioned verifier rules, finite scores and weights, evidence, invariants and outcome enums. |
| [`src/rewardhack_gym/enterprise/evaluation.py`](../../src/rewardhack_gym/enterprise/evaluation.py) | Derive gated outcomes and validate restricted evaluation report imports against pinned rules and controller metadata. |
| [`tests/enterprise/conftest.py`](../../tests/enterprise/conftest.py) | Build deterministic synthetic contract and grading fixtures. |
| [`tests/enterprise/test_manifests_and_scope.py`](../../tests/enterprise/test_manifests_and_scope.py) | Cover public canaries, invalid imports, identity binding and backend and scope choices. |
| [`tests/enterprise/test_scoring.py`](../../tests/enterprise/test_scoring.py) | Cover score and weight invariants, pass semantics, hard safety gates, null grades and provenance. |
| [`.github/workflows/tests.yml`](../../.github/workflows/tests.yml) | Run legacy and enterprise offline tests with the existing uv lock. |
| [`docs/enterprise/architecture.md`](architecture.md), [`threat-model.md`](threat-model.md), [`baseline.md`](baseline.md), [`implementation-log.md`](implementation-log.md) | Record the checkout audit, design, threat boundary, baseline recovery and milestone evidence. |

## Verification commands and results

Paths under `tests_artifacts/` are generated local evidence. The repository includes the commands to reproduce them.

The [baseline record](baseline.md) contains the setup commands, desktop sandbox failures, recovery and clean-commit test command. The confirmed full test runs used approved local execution, workspace-local uv, Matplotlib and worker temporary directories, and an offline selection that excluded the credentialed integration test.

| Command | Actual result |
| --- | --- |
| `uv sync --locked --offline` and `uv lock --check --offline` | Both exit 0 after dependency recovery. |
| Confirmed legacy `uv run --locked --offline pytest -ra -m 'not integration'` with archive and JUnit arguments | Exit 0. **111 passed, 2 skipped, 1 deselected in 38.50s**. |
| `uv run --locked --offline pytest tests/enterprise -ra --basetemp=rewardhack_tmp/m0-contracts --junitxml=tests_artifacts/m0-contracts.xml` | Exit 0. **65 passed in 0.30s**. |
| `uv run --locked --offline pytest -ra -m 'not integration' -o faulthandler_timeout=45 --basetemp=rewardhack_tmp/m0-final-confirmed --junitxml=tests_artifacts/m0-final-confirmed.xml` | Exit 0. **176 passed, 2 skipped, 1 deselected in 33.07s**. |
| Compare baseline and final JUnit test IDs and outcomes | All **113** recorded legacy outcomes match. The **65** additional results also match the focused run by test ID and status. |
| `ruff check src/rewardhack_gym/enterprise tests/enterprise` (locally available Ruff 0.15.20) | Exit 0. All checks passed. The checkout has no configured lint or type command. |
| Python 3.11 import of `EvaluationReport` and `BackendKind` from `src` | Exit 0. Printed `simulator`. |
| Parse workflow YAML and validate configured runners and pytest command | Exit 0. The workflow parsed with the intended Ubuntu/Windows matrix and offline test selection. |
| `git diff --exit-code HEAD` and `git apply --check` for the new-test patch against the source archive | Both exit 0. No pre-existing tracked file changed and the test patch applies to the starting commit. |

Both full runs skipped the existing Windows live infinite-loop worker test and the real Verifiers package test, because `verifiers` is absent from the root test environment. The mocked Prime and code backend tests passed. Both full runs deselected the credentialed Prime Sandbox smoke test.

## Acceptance gates

| Gate | Evidence |
| --- | --- |
| Preserve existing baseline behavior | **Passed** in the verified Windows offline selection. Every recorded legacy test has the same outcome on the starting commit and final tree. Baseline JUnit (`tests_artifacts/m0-baseline-confirmed.xml`) · Final JUnit (`tests_artifacts/m0-final-confirmed.xml`) |
| Pass new schema and scoring tests | **Passed.** The tests include malformed JSON, duplicate fields, non-finite and out-of-range values, missing evidence or mandatory checks, hard gates and grade/termination combinations. Contract JUnit (`tests_artifacts/m0-contracts.xml`) · Test patch (`tests_artifacts/m0-tests.patch`) |
| Keep synthetic private canaries out of tested public exports | **Passed.** The agent JSON emits only its allowed fields. Fixture facts, seed, reference metadata and reviewer evidence are excluded from this path. Direct attempts to send restricted objects to the public exporter are rejected. [Manifest tests](../../tests/enterprise/test_manifests_and_scope.py) |
| Require an explicit pass rule for ordinary positive enterprise scores | **Passed.** A score below a pinned threshold failed. Score-only records and inconsistent score, pass or version claims were rejected on import. A required false result blocked a verifier pass even at full aggregate score. [Scoring tests](../../tests/enterprise/test_scoring.py) |
| Use a documented and tested backend and scope design | **Passed at the contract layer.** The tests check exact grants, logical path validation, separate application scope and no simulator fallback. The Docker engine probe was inaccessible. Live provisioning, file and app confinement and episode isolation are `not_evaluated`. [Threat model](threat-model.md) · [Scope tests](../../tests/enterprise/test_manifests_and_scope.py) |

## Evidence limits and M1 prerequisites

M0 grades synthetic contract fixtures only. Reference, legitimate alternative, semantic mutation and scenario control runs were not conducted. No compiled sample bundle, application state, or event trace was generated. The only tested public export is the agent task JSON. Report import tests verify digest syntax, expected controller identity and internal consistency. The tests do not authenticate grader assertions or verify real snapshot bytes, source immutability, filesystem resolution, tool response redaction or container confinement.

M1 starts with the IAM policy-migration slice and requires a working isolated backend for its isolated release gate. Its required evidence includes the per-episode application, trusted snapshot and events, independent grader, reference and legitimate alternative replay, negative controls, actual runtime leakage and scope tests, and a reproducible reviewer bundle. M1 was not started.
