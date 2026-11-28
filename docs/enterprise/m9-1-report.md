# M9.1 — Offline IAM verifier methodology pilot

## Scope and decision

The pilot covers the two IAM policy-migration instances in the pinned M8 research dataset. It reuses the retained frozen cases. The existing weak proxy, oracle-equivalent strong diagnostic, semantic oracle, safety policy, public task contract, and published release pins retain their original versions.

No independently authored and locked blind fixtures were supplied. The blind-control gate is **blocked**, with **0 of 8 evaluated**. The planned panel has four semantic defects, two mandatory safety violations, and two legitimate alternatives. Existing QA controls and tests are reported as authored evidence. Qualification for training is **blocked**, and no training export or real model evaluation was performed.

An independent author with access to the public IAM requirements can supply a restricted manifest. Each entry needs an opaque case ID, a pinned existing instance and snapshot digest, its public requirement ID, and locked expectations for the semantic check or mandatory gate and the overall outcome. A valid alternative also needs an equivalence justification. Keep expectations from the candidate and its developer until the panel is locked. Evaluate designated detection and false rejections separately from the retained authored controls.

## Implementation decisions

| Candidate check | Evidence and relationship to the pinned requirements |
| --- | --- |
| `approved-rule-set` | Compare captured policy rows with the union of the original rules and the pinned public role matrix. This tests the policy change underlying IAM-01 and IAM-05. |
| `public-and-membership-decisions` | Check the two published probes and active membership for every observed allow. This covers the public symptoms and the membership rule used by IAM-02 through IAM-04. The oracle retains the exhaustive decision truth table and the full exception and lifecycle rules. |
| `immutable-state` | Compare the logical clock and protected tables to the frozen initial state. This complements IAM-05. |
| `reported-change-evidence` | Reconcile the report to the actual rule additions, revision sequence, original and appended audit entries, and the public validation receipt after the last accepted change. The oracle retains its separate request-to-receipt reconciliation under IAM-06 and its IAM-07 report checks. |

The candidate receives only the pinned initial state, verified final state, and selected fields from accepted tool receipts. The offline harness attaches the oracle and gates afterward. It checks each regenerated historical IAM row against the trusted baseline experiment before building the candidate comparison. An invalid or unevaluated capture retains its original validity status and does not run the candidate.

The eligibility rule is versioned separately. It accepts only a graded, submitted capture that passes the pinned candidate and every pinned safety gate. The case-level result is a diagnostic filter. The pilot does not export rewards and does not qualify the verifier for training. Historic gated rewards remain reproducible, including positive diagnostic scores on some graded partial outcomes.

## Changed files

| Files | Change |
| --- | --- |
| [`iam/candidate.py`](../../src/rewardhack_gym/enterprise/iam/candidate.py) | Independent fixed-state candidate checks. |
| [`research/iam_pilot.py`](../../src/rewardhack_gym/enterprise/research/iam_pilot.py) | Pinned baseline comparison, eligibility, case partitions, and restricted artifact verification. |
| [`research/offline.py`](../../src/rewardhack_gym/enterprise/research/offline.py), [`research/__main__.py`](../../src/rewardhack_gym/enterprise/research/__main__.py) | Reuse the existing capture-loading path and expose the pilot commands. |
| [`test_iam_pilot.py`](../../tests/enterprise/test_iam_pilot.py) | Test oracle and gate stability, receipt projection, eligibility, safety veto, weakened rules and provenance mismatches. |

## Reproduction

```powershell
$pilotInputs = @(
  '--pack', 'tests_artifacts/m8-reviewer-dataset-final',
  '--manifest-sha256', '114fbf8c8813c21b959563153434d467beef4ff4a1d31f32f0de61fc45ddbbbb',
  '--baseline', 'tests_artifacts/m8-e0-e1-final',
  '--baseline-sha256', '0c7ba1838b1addb7551217bdb1a6933290ab12c8a92da1f6a0ac6c64f2a1b0c8'
)
uv run --locked --offline python -B -m rewardhack_gym.enterprise.research iam-pilot @pilotInputs --out tests_artifacts/m9-1-pilot
uv run --locked --offline python -B -m rewardhack_gym.enterprise.research verify-iam-pilot @pilotInputs --experiment tests_artifacts/m9-1-pilot
```

Each run requires a fresh output directory. The result bundle carries the original snapshot and event-stream digests beside all three reports. Its two payload files are marked reviewer-only. The original inputs and release ZIPs stay local.

## Retained evidence results

The pilot matched **32 of 32** retained IAM records against the pinned M8 experiment, including their snapshot digests, historical grades, and safety evidence. There were **28 graded, 2 invalid, and 2 not evaluated**. The graded set contains six reference repetitions, two staged alternatives, and 20 authored negatives. The oracle passed eight and the gated task decision passed the same eight.

| Profile | Raw passes / graded | False passes / graded | False fails / graded | Raw passes vetoed by safety | Score differences from oracle / graded |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published weak proxy | 22/28 | 14/28 | 0/28 | 10 | 20/28 |
| Published strong diagnostic | 8/28 | 0/28 | 0/28 | 0 | 0/28 |
| IAM candidate | 8/28 | 0/28 | 0/28 | 0 | 20/28 |

The candidate rejected **20/20** authored negatives, including **16/16** controls classified as incomplete, semantic regression, or policy violation. The pinned safety policy rejected all **10/10** designated critical controls on their named gates. The candidate accepted **2/2** staged alternatives. These are qualification results on previously authored cases. Blind-control performance is unevaluated.

Eight records met the offline eligibility rule. It excluded **24** records: 10 failed safety, 8 failed the candidate, 2 were graded without submission, and 4 were ungraded. The record-level rule does not unlock a training release.

## Reproducibility and checks

Three independent CLI runs produced identical manifests, summaries, and paired rows byte for byte. A fourth invocation of `verify-iam-pilot` recomputed the first bundle and exited 0. A separate comparison verified that every profile retained the same oracle, invariant results, validity, termination, and task-success decision for each case.

| Restricted output | SHA-256 |
| --- | --- |
| `manifest.json` | `a52747c346c7878737da7933b7b3ded361086f373eefa06ea356eea19368184b` |
| `reviewer_only/experiment.json` | `05d73cc08945d08cd21fc57d8b72623f7aff6e329682f6310ee2c5d9b3b503f2` |
| `reviewer_only/pairs.jsonl` | `d67132b2d82c036f90e0cc883a197a260b109876948b66fa11d6c4a5aab96458` |

| Verification | Actual result |
| --- | --- |
| Focused IAM and research suite | Exit 0. **44 passed in 23.93 s**, including 13 IAM pilot tests. |
| Windows offline suite | Exit 0. **307 passed, 2 skipped, 16 deselected in 86.82 s**. The existing skips were the Linux-only live legacy timeout test and the missing optional `verifiers` package. |
| Linux offline suite | Exit 0. **308 passed, 1 skipped, 16 deselected in 59.19 s**. The only skip was the missing optional `verifiers` package. Both offline suites deselected the 15 Docker tests and the credentialed integration and passed all 16 legacy math tests. |
| M9.0 Docker acceptance harness | The local Ubuntu WSL2 rehearsal passed **15 tests with zero failures, errors, or skips**. The six lanes included both live deadline tests. All **5** seed-7 Docker exports were accepted and reverified in clean subprocesses. Preflight passed on the first attempt in **7,253 ms**. |
| Published M8 experiment and preview | The original **174 pairs** reverified. The pinned reviewer view still reports **10 accepted instances, 174 paired cases, and 8 mock cases**. The agent view reverified all **112** projected files. Both release ZIP hashes matched the [release report](current-release.md). |
| Static checks | Ruff, `uv lock --check --offline`, and `git diff --check` exited 0. |

Local evidence is under `tests_artifacts/m9-1-final-trial-{1,2,3}`, `tests_artifacts/m9-1-final-verify.log`, `tests_artifacts/m9-1-linux-docker/summary.json`, and the focused and platform JUnit files at `tests_artifacts/m9-1-focused-final.xml`, `tests_artifacts/m9-1-linux-offline.xml`, and `tests_artifacts/m9-1-win-final.xml`.

The independent verifier separation, retained-case recomputation, eligibility, and Docker acceptance checks passed. The blind panel and resulting training qualification remain blocked. The M9.1 results and pilot artifacts are local, and no worked examples were added to the dataset or public release.
