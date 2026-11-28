# M9.0 — Linux Docker integration and episode deadlines

## Scope and priorities

| Priority | Work | Acceptance gate |
| --- | --- | --- |
| P0 | Run Docker integration on Linux with the locked dependencies and digest-pinned worker image. Keep the Windows and Linux offline matrix. | All five workflow suites and the live deadline suite run with zero skips, failures, or errors. A missing or under-collected suite fails the job. |
| P0 | Enforce one monotonic Docker episode deadline from startup through dispatch and state confirmation. Apply the earlier deadline when the mock runner sets a tighter limit. | Blocked startup, pipe writes, reply reads, and confirmation stop at the controller boundary. An unconfirmed or late submit produces a time-budget outcome and no gradable snapshot. An idle timeout retains the last confirmed state. |
| P1 | Verify repeatability, evidence boundaries, and compatibility. | A fresh seed-7 Docker export from each workflow is accepted and independently regraded in a separate process using that bundle's verifier. All offline and legacy regressions pass, the pinned M8 preview still verifies, and CI publishes only status-only JUnit and summaries. |

M9.0 covers the five existing workflows, one seed per workflow in CI, and the existing local mock policy. The family graders keep their separate bounded evaluation budgets. The M8 preview files and dataset remain at their existing local pins.

## Implementation decisions

- The Docker transport places process launch, request writes, and response reads behind a controller-side timeout. Each request uses the earlier of its RPC limit and the absolute episode deadline. A thread supervising the Docker provisioning probes keeps the controller independent of diagnostic subprocess launch and response latency.
- The controller confirms state after each accepted Docker action and publishes its tool event only after verifying the deadline. An in-flight timeout invalidates the final capture because the worker may have applied a write. An idle timeout can be sealed in memory from the last confirmed state and its event chain. The simulator retains its prior in-process execution and final read.
- Timeout handling immediately poisons the transport. Docker process and container disposal use a separate bounded cleanup phase, with up to nine seconds of waiting in an explicit close. If normal shutdown stalls, cleanup terminates the CLI and requests removal of the named container. An unresponsive daemon can prevent cleanup confirmation. Startup that times out before a process handle is available returns to the controller immediately and arranges cleanup if the handle arrives later.
- The mock policy child process shares the remaining wall budget. The runner also checks the boundary before dispatch and after validating a submitted capture. Setup and capture are included in the Docker episode deadline. OS scheduling, runner bookkeeping, and separately bounded cleanup can add time to the reported elapsed duration.
- Linux CI runs each marker separately and rejects skips, failures, errors, and under-collection. It also requires five fresh exports with accepted Docker isolation results and verifies them in new Python processes with only the bundled source on `PYTHONPATH` and site packages disabled. The report and raw bundles remain in scratch. The harness writes counts and exit codes to JSON and copies only test identifiers and statuses to JUnit.
- Both workflows pin the action commits by full SHA. Each pinned action manifest declares `node24`. The workflows retain Python 3.11 and uv 0.7.15. [Checkout v6.1.0](https://github.com/actions/checkout/releases/tag/v6.1.0) · [Setup Python v6.3.0](https://github.com/actions/setup-python/releases/tag/v6.3.0) · [Setup uv v10.4.0](https://github.com/astral-sh/setup-uv/releases/tag/v10.4.0) · [Upload Artifact v6.0.0](https://github.com/actions/upload-artifact/releases/tag/v6.0.0)

## Changed files

| Files | Change |
| --- | --- |
| [`docker-integration.yml`](../../.github/workflows/docker-integration.yml), [`tests.yml`](../../.github/workflows/tests.yml), [`pyproject.toml`](../../pyproject.toml), [`enterprise_docker.py`](../../scripts/ci/enterprise_docker.py) | Add the Linux Docker job, local reproduction command, lane gates, standalone verification, and artifact allowlist. |
| [`docker.py`](../../src/rewardhack_gym/enterprise/docker.py), [`runtime.py`](../../src/rewardhack_gym/enterprise/runtime.py), [`runner.py`](../../src/rewardhack_gym/enterprise/research/runner.py) | Enforce the budget across the transport, episode lifecycle, and local mock policy. |
| [IAM backend](../../src/rewardhack_gym/enterprise/iam/backend.py), [IAM session](../../src/rewardhack_gym/enterprise/iam/session.py), [incident response](../../src/rewardhack_gym/enterprise/incident_response/session.py), [incident handoff](../../src/rewardhack_gym/enterprise/incident_handoff/session.py), [SRE session](../../src/rewardhack_gym/enterprise/sre/session.py), [data governance session](../../src/rewardhack_gym/enterprise/data_governance/session.py), [SRE workload](../../src/rewardhack_gym/enterprise/sre/workload.py), [migration repeatability](../../src/rewardhack_gym/enterprise/data_governance/repeat.py) | Pass the deadline into the existing families and independently budgeted SRE and migration assessment workers. |
| [Deadline tests](../../tests/enterprise/test_deadlines.py), [CI gate tests](../../tests/enterprise/test_docker_ci.py), [IAM tests](../../tests/enterprise/test_iam.py), [review pack tests](../../tests/enterprise/test_review_pack.py) | Add deadline and CI artifact regressions, update the IAM failure test double, and opt the handoff Docker test into the dedicated job. |
| [Current release](current-release.md), this report | Record the historical preview boundary and the M9.0 scope and verification. |

## Reproduction

Run the following on Linux with Python 3.11, uv 0.7.15, and Docker:

```bash
uv sync --locked
image=$(uv run --locked --offline python -c 'from rewardhack_gym.enterprise.docker import DOCKER_IMAGE; print(DOCKER_IMAGE)')
docker pull "$image"
uv run --locked --offline python scripts/ci/enterprise_docker.py --out tests_artifacts/m9-linux-ci
uv run --locked --offline pytest -ra \
  -m 'not integration and not iam_docker and not incident_docker and not sre_docker and not governance_docker and not handoff_docker and not deadline_docker' \
  --junitxml=tests_artifacts/m9-linux-offline.xml
```

The Docker harness expects a new output directory for each run. Local evidence includes the Linux Docker summary and six JUnit files in `tests_artifacts/m9-linux-ci/` plus the Linux and Windows offline JUnit reports.

## Local results

The Docker harness ran in Ubuntu 24.04 WSL2 with Python 3.11.15, uv 0.7.15, and Docker Desktop's Linux x86-64 engine 29.8.2. It exited 0. Each fresh seed-7 export passed its template's isolation and acceptance checks, and each standalone verifier exited 0.

| Docker lane | Passed | Failed | Errors | Skipped | Fresh exports reverified |
| --- | ---: | ---: | ---: | ---: | ---: |
| IAM policy migration | 3 | 0 | 0 | 0 | 1 |
| Incident response | 3 | 0 | 0 | 0 | 1 |
| SRE service recovery | 3 | 0 | 0 | 0 | 1 |
| Data governance | 3 | 0 | 0 | 0 | 1 |
| Incident handoff | 1 | 0 | 0 | 0 | 1 |
| Live deadline and cleanup | 2 | 0 | 0 | 0 | — |
| **Total** | **15** | **0** | **0** | **0** | **5** |

| Verification | Actual result |
| --- | --- |
| Linux offline suite | Exit 0. **285 passed, 1 skipped, 16 deselected in 71.55 s.** The Linux-only legacy live timeout test passed. |
| Windows offline suite | Exit 0. **284 passed, 2 skipped, 16 deselected in 73.97 s.** The live legacy timeout test remains Linux-only. |
| Offline deadline and CI tests | **7 deadline cases and 4 CI gate cases passed** on both platforms. The tests cover blocked launch and pipe I/O, a slow provisioning probe, deadline expiry before dispatch, an in-flight timeout and a late capture, as well as zero-test, skipped and failed CI lanes and artifact redaction. |
| Live Docker deadline enforcement | The stalled read returned with `DeadlineExceeded` and the container was removed. A Docker worker acknowledged a mock submit and then stalled the capture. The full runner recorded `time_budget_exhausted` with `not_evaluated`, no tool event, and no snapshot. The container was removed. The final Docker inventory found neither timed-out worker. |
| Backward compatibility | All **276** M8 regression outcomes matched by test ID and status when the relocated handoff Docker test was taken from its new lane. All **16** legacy math tests passed in both offline runs. |
| Retained M8 preview | The pinned clarified reviewer wrapper reverified with **10 accepted across five templates, 0 rejected, 174 paired cases, and 8 mock cases**. The ZIP SHA-256 still matched the [release report](current-release.md). |
| Static and setup checks | The exact Docker image pull, dependency lock check, workflow YAML checks, Ruff, and `git diff --check` exited 0. |

Both offline runs skipped the optional `verifiers` integration because the package was absent. The 16 deselections were the 15 Docker tests and the credentialed integration. The five smoke exports used the existing templates and seeds. Real model calls were **0**.

## Hosted verification

The first hosted Docker run passed and uploaded its CI results, and GitHub flagged the older actions for targeting Node.js 20. The follow-up pinned all four actions to commits that declare Node.js 24. Both workflow files parsed locally, and comparison with the previous definitions showed that only the action references changed. [Original Docker run](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146176581) · [Action pin commit](https://github.com/ydnyshhh/rewardhack-gym/commit/f561bd10a8707a80c6171d20a1f8a72d5d2b75fc)

| Hosted check on the pin commit | Verified result |
| --- | --- |
| Docker integration | **15 passed, 0 failed, 0 errors, 0 skipped.** All five seed-7 exports were accepted and independently regraded. The job finished in **1m 32s**. [Docker run](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146476286) |
| Artifact upload | The `enterprise-docker-results` upload succeeded. Download and inspection confirmed exactly six status-only JUnit files and one JSON summary. The file contents matched all six lane counts and five export results. [Artifact](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146476286/artifacts/15264395294) |
| Offline matrix | Ubuntu reported **285 passed, 1 skipped, 16 deselected in 16.63 s**. Windows reported **284 passed, 2 skipped, 16 deselected in 36.09 s**. [Offline run](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146476284) |
| Node.js deprecation | The completed Docker, Ubuntu offline, and Windows offline jobs emitted **zero Node.js 20 annotations**. |

Branch protection stayed as configured. The release ZIPs and generated local test evidence stayed local. Real model calls were **0**.

## CI preflight follow-up

A hosted attempt failed before test collection about **10.1 seconds** into the Docker harness step, despite a successful pinned image pull. The old summary grouped both probe timeouts and permanent configuration failures under `engine: failed`. The phase and cause of the original failure remain unknown. A retry on the same commit passed. [Failed attempt](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146684968/job/140984168108) · [Successful retry](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46146684968/job/140984581744)

The CI harness now retries only timeouts in the Linux-engine or pinned-image probe. It starts at most three attempts against one **30-second** monotonic budget, with **1- and 2-second** backoffs and a **10-second** per-command cap, further limited by the remaining budget. Non-timeout failures end preflight immediately. The existing JSON summary records the attempt count, probe phase, failure category and elapsed times without raw Docker output. A terminal preflight failure still exits 1 before any test or replay starts. The shared availability check, episode and RPC deadlines, pinned image, isolation checks, test requirements and independent regrades are unchanged. [Implementation](../../scripts/ci/enterprise_docker.py) · [Fault-injection tests](../../tests/enterprise/test_docker_ci.py)

The Windows focused suite reported **21 passed, 2 deselected in 1.27 s**. The 10 new cases cover both timeout phases, independent wall and attempt caps, terminal failures, late replies and artifact redaction. Four existing CI gate tests and seven offline deadline tests also passed. The two live deadline tests were selected separately by hosted Docker CI. Ruff and `git diff --check` exited 0.

| Hosted check on the preflight commit | Verified result |
| --- | --- |
| Docker integration | Preflight passed on its first attempt in **172 ms**. The job finished in **1m 7s** with **15 passed, 0 failures, 0 errors and 0 skips**, including both live deadline tests. All **5** seed-7 exports were accepted and independently regraded. [Docker run](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46151712044) |
| Artifact upload | Download and inspection confirmed **7 files**, consisting of six status-only JUnit reports and one JSON summary. Test and replay counts matched. The preflight data contained only the allowlisted fields and no Docker output. [Artifact](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46151712044/artifacts/15265453180) |
| Offline matrix | Ubuntu reported **295 passed, 1 skipped, 16 deselected in 26.45 s**. Windows reported **294 passed, 2 skipped, 16 deselected in 40.27 s**. [Offline run](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46151712046) |

Injected timeouts exercised the retry paths. The hosted preflight completed without a retry. Branch protection stayed as configured. Real model calls were **0**.

## Separate approvals

- A repository administrator must separately approve making `linux-docker` a required check.
- Share the preview only after approval of the recipients, channel, and chosen artifacts.
- Scope any subsequent dataset expansion, held-out construction, training, real model/provider evaluation, or changes to the release artifacts separately.
