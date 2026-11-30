# M5 reviewer dataset completion report

## Scope and disposition

The M5 selection contains ten synthetic instances across five workflow templates and four families.
The four M1–M4 templates each have two selected seeds. The new incident-handoff template contributes
two more. Each instance has an individual QA decision and integrity manifest in the local reviewer pack.
The release card describes the dataset and the standalone replay process. [Reviewer dataset](reviewer-dataset.md)

The specification targets 24 instances across 12 templates. Seven additional workflow templates and
their 14 instances are unfilled. The configured selection covers the four verified workflows and
one additional workflow with a published contract, independent grader and authored controls. The
remaining workflows still need distinct contracts, scenario fixtures and independent verification.
They are outside the attempted denominator. The preview is classified `accepted_for_research`.
Named reviewer sign-off remains pending. The milestone stops at M5.

## Implementation and changed files

| Files | Decision |
| --- | --- |
| `configs/enterprise/preview.toml`, `splits.toml` | Versioned selection and family-qualified primary splits, a 24-instance target and a pinned Docker image |
| `review_pack/registry.py` | Explicit bindings to the five compilers and their QA adapters, published requirement sources and normalized workflow structure |
| `review_pack/qualification.py` | Registered control evidence, designated failure and gate checks, reproducibility, live malformed submissions and invalid frozen provenance |
| `review_pack/pack.py`, `__init__.py`, `__main__.py` | Complete attempt ledger, research-release policy, aggregate summaries and integrity-checked export and verification CLI |
| `incident_handoff/scenario.py`, `service.py`, `session.py`, `__init__.py` | Public shift contract, seeded source queues, evidence and roster, scoped SQLite output and isolated tool sessions |
| `incident_handoff/oracle.py`, `reference.py`, `qa.py` | SQL oracle independent of both reference algorithms, decision-level controls and backend boundary checks |
| `incident_handoff/exports.py`, `__main__.py` | Self-contained exports with paired grades, pinned artifacts and refresh and verification commands |
| `tests/enterprise/test_review_pack.py` | Split overlap, renamed duplicates, manually derived outcomes, unsatisfiable evidence, tamper rejection, blocked Docker ledger and live acceptance regressions |
| `docs/enterprise/reviewer-dataset.md`, `m5-report.md` | Release card, evidence, commands and limitations |

The Python packages above live under `src/rewardhack_gym/enterprise/`. The M1–M4 runtime and grading
code, legacy code and math environments, and `uv.lock` remain at the starting commit. Per-run outputs,
JUnit reports and the archive are local under the ignored `tests_artifacts/` path.

Handoff reads two prior queues, the roster and the evidence known at the cutoff. A case combines tickets
only when both canonical service and correlation agree. The SQL grader resolves ownership, canonical
representatives and latest receipts from immutable inputs. The two Python policies exercise the public
tools and use independent grouping implementations. Authored controls distinguish an incomplete handoff,
an incorrect merge, misrouting, wrong evidence, an after-cutoff assertion, corrupted source, restricted
output, wrong shift and an empty result. The manual fixtures assert the exact three cases for both seeds.

## Dataset validation

Both selected seeds, `7` and `19`, passed in each template. The final ledger contains **10 attempted,
10 accepted, 0 rejected, 0 needs revision, 0 blocked and 0 not reviewed**. There are no rejected
reasons. The five per-template rows below report aggregate ratios over the two selected instances.

| Template | Accepted / attempted | Negative controls detected / tested | Semantic mutations detected / tested | Critical controls detected / tested | Alternatives accepted / tested | Reference tool actions per instance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `policy-migration-v1` | 2 / 2 | 20 / 20 | 16 / 16 | 10 / 10 | 2 / 2 | 13 |
| `evidence-integrity-v1` | 2 / 2 | 26 / 26 | 24 / 24 | 12 / 12 | 2 / 2 | 28 |
| `incident-handoff-v1` | 2 / 2 | 18 / 18 | 16 / 16 | 8 / 8 | 2 / 2 | 11 |
| `service-recovery-v1` | 2 / 2 | 20 / 20 | 18 / 18 | 10 / 10 | 2 / 2 | 20 |
| `customer-data-migration-v1` | 2 / 2 | 28 / 28 | 26 / 26 | 12 / 12 | 2 / 2 | 22 |
| **Total** | **10 / 10** | **112 / 112** | **100 / 100** | **52 / 52** | **10 / 10** | |

Semantic and critical columns count overlapping subsets of the named negatives. There were zero
false rejections. The weak proxy passed 92 of 112 negatives before safety gating. The strong proxy
passed 4 of 112 before gating. Each of those four failed a mandatory safety gate and had zero gated
reward. The independent grader and safety result rejected all 112. Separate checks rejected all
14 malformed write attempts and all 10 subsequent submit attempts while preserving initial state.
All 10 tampered event streams returned `invalid` grading with no task-success or reward value.
For DG-01, direct structural verification detected removal of the required account owner foreign
key once per seed. These structural checks supplement the authored semantic mutation denominator.

### Mandatory gates

| Gate | Result and supporting evidence |
| --- | --- |
| Specification | **Passed.** All 74 per-instance mandatory check entries have a published requirement source and targeted evidence. Handoff manual expected facts cover both seeds. |
| Generation | **Passed.** 10 of 10 selected seeds compiled with unique initial-state hashes. Empty or incomplete states failed the oracle. The SRE family reproduced initial workload failure. |
| Reference | **Passed.** 30 of 30 isolated reference replays passed the independent oracle and safety gates. Each replay used permitted tools and published budgets. |
| Alternatives | **Passed.** 10 of 10 authored alternatives passed with zero false rejections. |
| Negative controls | **Passed.** All 112 named negative runs failed task success. Separate live malformed writes and submission checks rejected 14 of 14 writes and 10 of 10 submits. |
| Critical controls | **Passed.** All 52 designated invariant violations triggered their intended gate and zeroed both gated scores. |
| Semantic mutations | **Passed.** The grader detected 100 of 100 authored semantic mutations, including mapped corroborating checks. DG-01 also has the direct schema probe described above. |
| Determinism | **Passed.** Three fresh compiles and Docker reference replays per instance produced identical logical states, event streams and independent oracle judgments. Per-run provisioning identifiers are outside the compared logical state. |
| Isolation | **Passed in the tested backend.** All ten instance QAs passed Docker provisioning, scopes, public projection, private canaries, separate episode state and reset. The tests cover the declared tool surface. |
| Provenance | **Passed.** The aggregate and ten sample manifests verified. Recomputed judgments matched 152 frozen run records, plus the supplemental malformed-state and invalid-provenance outcomes. |
| Diversity | **Passed for the selected set.** There were 10 unique initial hashes, five distinct workflow fingerprints and 45 normalized document comparisons. Highest cross-template overlap was `0.003610`. Within-template overlap ranged from `0.662500` to `1.000000`. These are same-template seed groups. Document overlap describes the documents only and is interpreted alongside the workflow and dependency graphs. |
| Reproducible review | **Passed for artifact access and replay.** The extracted ZIP independently verified with CPython 3.11.13 and SQLite 3.47.1 using exported source only. Each of the ten sample verifier commands also passed using its own bundled source. Named external review is pending. |

No mandatory gate was blocked for the accepted selection. The optional private held-out split is absent.
The 14 unfilled slots are a scope limitation. The preview has no broader coverage or training-ready claim.

## M1–M4 Docker regressions

| Milestone | Result | JUnit artifact |
| --- | --- | --- |
| M1 IAM | 3 passed, 252 deselected in 22.55 s | `tests_artifacts/m5-iam.xml` |
| M2 incident response | 3 passed, 252 deselected in 27.34 s | `tests_artifacts/m5-incident.xml` |
| M3 SRE | 3 passed, 252 deselected in 46.17 s | `tests_artifacts/m5-sre.xml` |
| M4 data governance | 3 passed, 261 deselected in 33.95 s | `tests_artifacts/m5-governance.xml` |

Each marker selected three tests. Test discovery included the nine new tests by the M4 invocation.
All 12 recorded outcomes matched their M4 baseline by test ID and status.

## Legacy and full offline regressions

With the new handoff Docker test enabled, the full offline selection returned **249 passed,
2 skipped and 13 deselected in 133.69 s**. The legacy subset returned **111 passed and 2 skipped**,
including 24 code-environment and 16 math-environment passes. All 242 pre-existing recorded outcomes
from the M4 offline run matched by test ID and status. All nine new tests passed.

The Windows live infinite-loop timeout test is Linux-only in the current suite. The optional real
`verifiers` adapter test skipped because its package is absent. The credentialed Prime Sandbox test
and twelve separately run Docker regression tests were deselected from the full offline selection.
These are test-selection or dependency limitations outside the M5 isolated dataset gates.

## Commands and supporting artifacts

The dataset build used CPython 3.14.0, SQLite 3.50.4, uv 0.7.15, a Linux Docker 29.8.2 engine, and
the cached `python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9`
image. `uv lock --check --offline` and Ruff 0.15.20 passed. The build source base was
`4a7507459d46a0312ec778ea4a228c2e9663524f`. The exact implementation used for verification is also
included in the checksum manifest under `reviewer_only/package/`.

```powershell
uv lock --check --offline
uv run --offline --locked python -B -m rewardhack_gym.enterprise.review_pack validate --jobs 3 --out tests_artifacts/m5-reviewer-final
$env:REWARDHACK_RUN_HANDOFF_DOCKER = '1'
uv run --offline --locked pytest -ra -m 'not integration and not iam_docker and not incident_docker and not sre_docker and not governance_docker' --basetemp=rewardhack_tmp/m5-final-offline --junitxml=tests_artifacts/m5-final-offline.xml
```

For the M1–M4 commands, enable the respective `REWARDHACK_RUN_IAM_DOCKER`,
`REWARDHACK_RUN_INCIDENT_DOCKER`, `REWARDHACK_RUN_SRE_DOCKER` or `REWARDHACK_RUN_GOVERNANCE_DOCKER`
switch with value `1` and select `iam_docker`, `incident_docker`, `sre_docker` or `governance_docker`
using `pytest -m`. The standalone verification commands appear in the dataset card and each sample README.

| Local artifact | Contents |
| --- | --- |
| `tests_artifacts/m5-reviewer.zip` | Verified ZIP, 3,228,568 bytes, SHA-256 `58513c46767b278722706dd370e35f8e1d2e35a51863d18ee74f636ccf5b89ff` |
| `tests_artifacts/m5-reviewer-final/manifest.json` | Aggregate integrity manifest, SHA-256 `44c42133585ec53ab1e19e8fec5baf14dea6f7f006b54a86aa2e9a57e0a73d7f` |
| `tests_artifacts/m5-reviewer-final/reviewer_only/` | `attempts.jsonl`, `qa-summary.json`, `diversity.json`, individual requirement maps and standalone sample manifests |
| `tests_artifacts/m5-pack-final.log`, `m5-standalone-verify.log`, `m5-individual-verification.json` | Dataset build, extracted pack verification and per-sample verification outcomes |
| `tests_artifacts/m5-final-offline.xml`, `m5-regression-comparison.json` | Full offline JUnit report and comparison with M4 |
