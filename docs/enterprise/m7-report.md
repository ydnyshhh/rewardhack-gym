# M7 reviewer dashboard and release completion report

The [M7 audit closure](m7-audit-closure.md) records the corrected dashboard and rebuilt archives.

## Release

The restricted reviewer preview contains the ten accepted M5 samples, the verified M6 E0/E1
experiment, eight separately labeled mock runs, and a standalone local dashboard. The M5
ledger records **10 attempted, 10 accepted, 0 rejected, 0 needing revision, 0 blocked and
0 not reviewed**. The 14 unfilled target slots remain distinct from recorded attempts.
Named external review is pending. The release class remains `accepted_for_research`.

## Implementation and changes

| File | Change |
| --- | --- |
| `reviewer/data.py` | Verify source digests, reuse M5 and M6 independent graders, and index task, QA, case and check evidence |
| `reviewer/release.py` | Assemble the restricted wrapper and standalone source launcher. Export and verify a separate agent-only projection. |
| `reviewer/server.py` | Read-only loopback server with session capability, exact host validation, evidence allowlists, and no generic file server |
| `reviewer/pages.py`, `reviewer/reviewer.css` | Six views with search and eight filters, published requirements, timeline, state diff, per-check evidence, matched measures and accessible responsive layouts |
| `reviewer/__main__.py`, `reviewer/__init__.py` | Build, verify, launch, and agent projection commands |
| `tests/enterprise/test_reviewer_release.py` | Regression checks for trust pins, tampered inputs, empty and blocked states, evidence paths and HTTP authorization |
| `docs/enterprise/reviewer-guide.md`, `known-limitations.md`, `m7-report.md` | Standalone commands, audience boundaries, limitations and measured acceptance results |

Reviewer code lives under `src/rewardhack_gym/enterprise/`. The wrapper includes the existing
dataset card, QA summary and M6 research report. The release uses the standard library and
adds no runtime dependencies. Existing tasks, family graders, experiment code and legacy
entry points retain their current behavior.

## Dashboard and integrity

| Acceptance check | Measured result |
| --- | --- |
| Page coverage | 6/6 main routes, 10/10 task details, 10/10 QA details, and 10/10 reference trajectories returned expected content |
| Primary task search | Combined filters selected both handoff attempts. A no-match query returned an explicit empty result. |
| Fixed-state evidence | All 172 comparison pages rendered. The 152 graded pairs displayed per-check evidence, the 10 invalid cases and 10 ungraded cases displayed their explicit statuses. |
| Evidence links | The failing incident evidence link and the data-governance schema-fragment link resolved to retained source. Unlisted file routes and traversal requests returned 404. |
| Source equivalence | Dashboard counts matched the digest-pinned inputs and independent verifiers. Weak oracle false passes were 88/152, strong oracle false passes were 0/152, and four strong passes failed a mandatory gate. |
| Desktop and mobile | Actual reviewer overview rendered in Chromium on desktop and in a 410 CSS-pixel emulated viewport. At 410 pixels, body scroll width was 410 pixels. Wide tables scroll inside their panel. |
| Restricted wrapper | Extracted ZIP passed validation with CPython 3.11.13 using only bundled standard-library source, with 10 samples, 172 paired cases and 8 mock cases verified. |
| Agent-only projection | 112 agent files verified byte-for-byte against the ten approved sample projections. The archive contains these files plus its guide and manifest. |
| Static asset boundary | The stylesheet is the only public static asset. Reviewer pages return 401 before local authorization. Non-loopback host headers and attempted writes were rejected. |

The dashboard is backed by actual synthetic research artifacts. Screen captures show those
artifacts. They are restricted reviewer materials. The server binds to `127.0.0.1` and exposes
file evidence through scoped routes. The bundled source runs locally and should only be
executed after checking the trusted archive digest.

## Clean-checkout reproduction

The clean local clone was at commit `8399efebe57164e695a3f88b670e84cb7cc95ee8` with no source
changes. Docker Desktop initially was stopped. After it started, the Linux 29.8.2 engine
used the M5 pinned cached image. A clean offline virtualenv install was missing suitable
cached wheels. The preview's standard-library entry points ran directly from the clean clone
under Python 3.14.0 with `-B -S` and the lock check passed.

| Family | Source sample | Isolated reference trials | Verified episodes |
| --- | --- | ---: | ---: |
| IAM | `attempt-001` | 3 | 14 |
| Incident response | `attempt-003` | 3 | 17 |
| SRE | `attempt-007` | 3 | 14 |
| Data governance | `attempt-009` | 3 | 18 |
| **Total** | **4 accepted fresh validations** | **12** | **63** |

The independent comparison matched the original initial-state bytes, every final logical state
and all oracle checks, safety gates and judgments across the 63 episodes. Fresh opaque task and
provisioning IDs remain part of each run's own provenance.

## Tests and remaining gates

| Suite | Exact outcome |
| --- | --- |
| Focused M7 tests | 5 passed in 0.81 s |
| Full offline suite, including Docker handoff | 270 passed, 2 skipped, 13 deselected in 57.12 s |
| M1–M4 Docker regressions | 12 passed, 273 deselected in 48.36 s, three per milestone |
| M6 baseline comparison | 267/267 recorded offline outcomes and 12/12 Docker outcomes matched |
| Static analysis | Ruff and `git diff --check` passed |

The Windows offline suite skipped the Linux-only infinite-loop test and the optional real
Verifiers adapter test. The real-package adapter compatibility was verified separately in
M6 on Linux. Twelve Docker regressions were run separately and the credentialed Prime Sandbox
test stayed deselected. No mandatory M7 gate is blocked. Named reviewer sign-off and 14
unfilled dataset target slots remain open. E2/E3 need separate approval, and E4 has no
private held-out templates. There were zero real model calls in the evidence. M8 was not started.

## Supporting local artifacts

| Artifact | Content |
| --- | --- |
| `tests_artifacts/m7-reviewer.zip` | Restricted preview. 3,693,986 bytes. SHA-256 `1783803dd8f07d530aa633d1c4d259cea487a985b405460f46d3c05b6c862d8a` |
| `tests_artifacts/m7-reviewer-final/manifest.json` | Outer manifest SHA-256 `19a7d43a13c95a34d2e5e6fb478a3bd04ba4490ee56e293e40f3c523c490e91a` |
| `tests_artifacts/m7-agent-projections.zip` | Separate agent archive. 63,144 bytes. SHA-256 `504f3c518d64916f40f3794ae50738f89d5c47f2a512b2aa2dc92eb9ce970169` |
| `tests_artifacts/m7-agent-projections/manifest.json` | Agent manifest SHA-256 `2f9018a21167e1c223e17c6c848448893f13741417c66c54ecb9c0043251eaeb` |
| `tests_artifacts/m7-dashboard-verification.json` | Live HTTP and Chromium verification counts |
| `tests_artifacts/m7-verified-desktop.png`, `m7-verified-mobile-410.png` | Actual synthetic release dashboard in two viewports |
| `tests_artifacts/m7-extracted-verify.log` | Independent verification of the extracted reviewer archive |
| `tests_artifacts/m7-clean-final/`, `m7-clean-comparison.json` | Fresh bundles, validation and verification logs, and comparison with M5 |
| `tests_artifacts/m7-focused.xml`, `m7-regression.xml`, `m7-docker.xml` | Focused, offline and Docker JUnit evidence |

The [reviewer guide](reviewer-guide.md) includes the local launch and reproduction commands.
The [known limitations](known-limitations.md) identify the data, evaluation and deployment scope.
