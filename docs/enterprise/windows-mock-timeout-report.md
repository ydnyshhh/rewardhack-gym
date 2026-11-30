# Windows mock timeout verification

## Failure and fix

The first hosted Windows offline attempt for `16b3cd7` reported `provider_timeout` in a wall-limited mock case that expected `time_budget_exhausted`. It finished with 327 passed, one failed, two skipped, and 16 deselected. A retry of the same commit passed with 328 passed, two skipped, and 16 deselected. A controlled early queue timeout reproduced the mismatch. In the original runner, the queue could report a timeout while a fresh monotonic clock sample still fell just before the wall deadline. [First attempt](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46164907638/job/141040165564) · [Retry job](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46164907638/job/141041133180)

The runner now records the earlier of the wall and per-call deadlines and which budget selected it. The wall budget wins exact ties. The mock queue and worker share the recorded monotonic deadline. The runner identifies mock-enforced timeouts separately from unrelated `TimeoutError`s. It rejects replies at or after the effective deadline and checks wall expiry again before dispatching a tool. The optional absolute deadline stays in process, outside the worker payload. The policy method signature, configured budget values, worker kill and cleanup limits, event schemas, and Docker workflow are unchanged. [Runner](../../src/rewardhack_gym/enterprise/research/runner.py)

Ten deterministic tests cover early timeout notifications and replies at the deadline under wall, call, and tied limits. They also exercise worker cleanup, an unrelated early timeout, and the runner's own late-reply guard. [Tests](../../tests/enterprise/test_research.py)

## Local verification

| Check | Result | Local JUnit file under `tests_artifacts/` |
| --- | --- | --- |
| Focused Windows mock and offline deadlines | Exit 0. **34 passed, 2 deselected in 2.92 s**. All 10 new cases passed. | `m92-mock-focused.xml` |
| Native Windows offline, Python 3.14.0 | Exit 0. **338 passed, 2 skipped, 16 deselected in 85.17 s**. | `m92-mock-windows.xml` |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | Exit 0. **339 passed, 1 skipped, 16 deselected in 72.06 s**. | `m92-mock-ubuntu.xml` |
| Live Linux Docker deadlines | Exit 0. **2 passed, 7 deselected in 8.14 s**. | `m92-mock-docker-deadlines.xml` |

Both offline suites used the marker selection in the hosted offline workflow. Both skipped the optional `verifiers` case because its package was absent. Windows also skipped the Linux-only live legacy timeout test. Native Windows used the existing 3.14.0 environment because the offline cache lacked required 3.11 wheels. Hosted Windows uses Python 3.11. [Offline workflow](../../.github/workflows/tests.yml)

The live Docker tests confirmed removal of a timed-out worker and verified that an acknowledged submission with a stalled capture produced no grade. The retained M8 mock bundle reverified all **8 of 8** expected outcomes. The retained M9.1 pilot reverified **32** cases, including **28** graded cases. The blind-control gate remains blocked at **0 of 8 evaluated**, and training qualification remains blocked. Real model calls were **0**. The JUnit files and generated artifacts stay local.
