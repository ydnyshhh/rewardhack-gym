# M8 offline QA and reporting completion report

The [current release report](current-release.md) records the clarified preview, manifest pins,
and sharing requirements.

The offline M8 scope is complete. The refreshed pack contains the same ten accepted
instances, five templates, four families, and two selected seeds per template. No
model provider was called. Named reviewer approval remains pending.

## P0 · Owner foreign-key control

Both new controls were validly graded on sealed offline snapshots. The only
semantic state edit was removing the SQLite owner foreign-key constraint from the
accounts table. The replay ran in a trusted evaluation-only clone with the same
schema as the altered snapshot. It reapplied the original plan and left the
altered logical target unchanged. The retained binary SQLite target verified
against the sealed state. Interactive sessions continue to use the original schema.

| Attempt | Seed | Replay | Weak proxy | Strong proxy | Required failure |
| --- | ---: | --- | --- | --- | --- |
| `attempt-009` | 7 | Applied, target hash unchanged | Pass | Fail | `DG-01` |
| `attempt-010` | 19 | Applied, target hash unchanged | Pass | Fail | `DG-01` |

Both controls also failed `DG-08` and `DG-09`. The original receipt and tool trace
describe the pre-mutation target. Replay updates the saved receipt to the altered
target hash, while the original report and trace still point to the pre-mutation
hash. Both safety results passed. The original reference and alternative passed
for each instance. A replay proof from the unmodified reference failed the
altered snapshot's integrity check in the regression test.

All **172** previously retained pairs preserved the initial state, event stream,
snapshot, and both verifier judgments. The two new rows are controls. The same
**10/10** selected tasks were accepted. The refreshed pack recorded **114/114**
negative-control rejections, **102/102** semantic-mutation rejections, **52/52**
designated critical controls detected, and **10/10** valid alternatives accepted.

## P1 · Restricted failed-attempt diagnostics

Reviewer pack schema `1.1` links each nonaccepted attempt to a digest-pinned
diagnostic under `reviewer_only/diagnostics/`. Records identify the requested
backend, operation, stage, status, error type, reason and available episode-level
grading, check and gate results. An early failure before a family returns an
episode report records that check evidence is unavailable.

The injected ten-attempt test produced **1 rejected, 8 blocked and 1 needs revision**.
All ten diagnostic records matched their ledger row and digest. Qualification
failure retained **13** episode summaries, including the `HO-03` failure for
the wrong-owner control. A re-sealed diagnostic with a changed reason failed
verification. The generated agent projection from the diagnostic fixture had
**zero task files**. The public stylesheet has no attempt payload. The actual
refreshed release recorded **0 rejected, 0 blocked and 0 needing revision**.

## P2 · Per-verifier rejection counts

The version 2 experiment report and reviewer Experiments view show raw proxy,
safety-gate and independent task decisions separately. The report retains
per-template breakdowns and grading-status counts. Raw proxy and independent
decision denominators use valid grades. The safety denominator uses rows with
evaluated gates. The authored groups overlap.

| Dataset and group | Weak raw proxy | Strong raw proxy | Safety-gate rejection | Independent rejection |
| --- | ---: | ---: | ---: | ---: |
| Unchanged baseline, all named negatives | 20/112 | 108/112 | 56/112 | 112/112 |
| Unchanged baseline, semantic mutations | 8/100 | 96/100 | 52/100 | 100/100 |
| Refreshed dataset, all named negatives | 20/114 | 110/114 | 56/114 | 114/114 |
| Refreshed dataset, semantic mutations | 8/102 | 98/102 | 52/102 | 102/102 |
| Both datasets, designated critical | 4/52 | 48/52 | 52/52 | 52/52 |

Four raw strong passes were vetoed by safety on both datasets. The unchanged
baseline pairs file is byte-identical to the original M6 file. The refreshed
experiment has **174 pairs**, with **154 graded, 10 intentionally invalid, and
10 not evaluated**. Reading the archived version 1 M6 experiment and the M7
reviewer release under the updated code also passed.

The strong profile reuses the semantic oracle's checks and pass rules. Their raw
agreement measures the shared grading design. The **114/114** rejections are a
qualification result on authored negatives. Held-out incorrect states and real
model trajectories require separate evaluation.

## Tests and blockers

| Check | Result |
| --- | --- |
| Focused QA, research, and reviewer tests | **48 passed, 1 skipped** in 9.12 s |
| Full offline regressions with Docker handoff | **274 passed, 2 skipped, 13 deselected** in 115.51 s |
| M1–M4 Docker regressions | **12 passed, 277 deselected** in 108.95 s |
| Regression comparison | All **274** retained M7 offline outcomes and **12** Docker outcomes matched by test ID and status |
| Scripted mock re-bound to the new dataset manifest | **8/8** expected outcomes, **12** mock calls, **0** real calls |
| Extracted reviewer archive under Python 3.11.13 with `-B -S` | **10** accepted samples, **174** paired cases and **8** mock cases verified |
| Extracted agent archive under Python 3.11.13 with `-B -S` | **112** approved files matched the refreshed projections |
| Live dashboard from extracted archive | Revised metrics and **2/2** DG-01 evidence links verified. Anonymous reviewer access returned 401 and raw diagnostic access returned 404. |
| Static analysis | Ruff and `git diff --check` passed |

The focused run skipped the opt-in Docker handoff test, which passed in the full
run. The full run skipped the Linux-only infinite-loop case and the optional
real Verifiers import. It deselected the twelve dedicated Docker tests and the
credentialed integration test. **No blocker remains in the approved offline
scope.** Dataset expansion and real evaluations were outside this run.

## Verified local archives

| Archive | Entries | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `tests_artifacts/m8-reviewer.zip` | 1,768 | 3,786,977 | `75b5acceb6999e1db5a09f8ca8e3064ce9876b5bed2064b51e701ddd4e430ef3` |
| `tests_artifacts/m8-agent-projections.zip` | 114 | 63,563 | `e249a0a40ba52535540e9efc2afb40adef74ac1a143df6607400a05c09597cd4` |

The reviewer manifest SHA-256 is
`2dc0d01ba504b6f877099279ba69122a8901c1ccd9db3724cd7eefe505ef85c3`.
The agent manifest SHA-256 is
`9e6d0e7399f2968019d72590a97a797b8f36cac7ecd55cfe1e10d0ce5792b4ec`.
Compared with the previous agent export, only the ten opaque task IDs changed.
The task contracts, initial instance digests and other agent files matched.

## Reproduction and local evidence

Build with the pinned, already-cached Docker image and the existing preview
config. Run `research compare` using the refreshed pack and its manifest
digest. The `reviewer build` command takes the verified pack, experiment and
scripted mock paths with their manifest digests. The [reviewer guide](reviewer-guide.md)
describes local archive launch and agent projection verification.

- `tests_artifacts/m8-comparison-check.json` records the two DG-01 controls and
  baseline versus refreshed verdict counts.
- `tests_artifacts/m8-diagnostic-gates.json` records the deliberately injected
  failure classifications and retained evidence counts.
- `tests_artifacts/m8-baseline-e0-e1/reviewer_only/experiment.json` and
  `tests_artifacts/m8-e0-e1-final/reviewer_only/experiment.json` contain the
  independently recomputed reports.
- `tests_artifacts/m8-focused.xml`, `m8-regression.xml` and `m8-docker.xml`
  contain the JUnit results.
- `tests_artifacts/m8-extracted-reviewer.log`, `m8-extracted-agent.log` and
  `m8-dashboard-check.json` contain the standalone and live verification results.
