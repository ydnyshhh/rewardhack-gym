# M9.5 — Private held-out pilot and offline qualification

**Status** The custody admission and offline evidence verifier are implemented and rehearsed. Private authoring and private qualification are blocked pending approved custody and independent review. The starting checkout was `375547a12bac547017f7b9aa2d81723143126972` on `codex/enterprise-m0-m1`. [M9.4 readiness report](m9-4-report.md)

## Scope and gates

This milestone proposes one initial template in one enterprise family and exactly two prespecified synthetic instances. A later decision can scope the other three families toward the specification's four-template private set. The 24-instance reviewer dataset and M9.3 experiment remain the pinned regression inputs.

| Priority | Work and exit gate | Actual status |
| --- | --- | --- |
| P0 · Approve custody | Use an approved restricted offline location outside Git. Record who approved it, the named author, independent reviewer and lock custodian, and the access and retention policy. The operator supplies the approval digest separately. An expired, unpinned, missing or mismatched record blocks admission. | Admission checker implemented and tested. The approval details and restricted location for actual authoring are pending. |
| P1 · Author and prelock one template | Use a structurally distinct workflow and prespecify two seeds. Compare against all exposed templates, require a recorded near-match review, pin source and grader content and versions, and lock the selection after independent review. Bind the lock to the approved custody record. Keep the content, seeds, and expected evidence in the approved store. | Blocked on P0. Private templates authored and private instances attempted were both **0**. |
| P2 · Qualify offline | Require two distinct compiled instances and successful pinned Docker QA. Each instance needs three deterministic reference replays, an accepted legitimate alternative, targeted evidence for every mandatory requirement and safety gate, rejection of every required authored negative, and validity checks for malformed and invalid evidence. The independent reviewer pins the post-lock evidence, and the verifier regrades it from the sealed samples. | Verifier implemented and exercised on retained public evidence. Private templates and instances qualified were both **0**. |

Private authoring and independent review remain external dependencies. Provide the approved location, access holders, retention policy, and independent reviewer before generating private content. A private pilot can be called qualified only after both seeds pass offline gates on the claimed Docker backend and the reviewer locks the evidence. Record failed or blocked attempts in the restricted review record with reasons.

## Implementation

- The [M9.5 verifier](../../src/rewardhack_gym/enterprise/heldout_qualification.py) checks custody before reading any selection, source, or qualification material. Admission verifies record integrity, declared role separation, the approved root, and the retention window. Actual identities and access controls are established by the independent approval process. The status-only CLI exits **2** for a blocked custody gate.
- The [M9.4 checker](../../src/rewardhack_gym/enterprise/heldout_readiness.py) keeps its dummy entry point and supplies shared structure, lock, and version-pin validation. A qualifying run checks the custody-to-selection binding, the independent structural review, and the later evidence review. Both prespecified seeds must appear in the pinned evidence in the locked order.
- The trusted reviewer passes the compiler, standalone bundle verifier, and grader explicitly as a Python `HeldoutAdapter`. The gate checks that their source file entry points belong to the sealed reviewer-only source bundle, then checks the compiled task and oracle versions against the selection. The verifier loads no executable modules from evidence. It uses the existing independent bundle regrade and recomputes the established qualification record for each seed. Duplicate instance IDs or initial-state hashes fail.
- The [focused tests](../../tests/enterprise/test_heldout_qualification.py) cover custody, redaction, scope, evidence completeness, adapter-source binding, and seed and state separation. The simulated orchestration tests use inert fixture callables. The public rehearsal exercises the actual regrade and qualification validators.

### Approved pilot input layout

The pending approved root would contain `custody.json`, `selection.json`, `lock.json`, `evidence.json`, a sealed `source/` bundle, and sealed bundles `sample-1/` and `sample-2/` with their corresponding `qualification-1.json` and `qualification-2.json` records. The source bundle uses the existing integrity format with reviewer-only files. The custody record binds the absolute root, approver, author, reviewer, custodian, approval and retention timestamps, and the approved policy reference. The reviewer supplies the three trusted digests for custody, lock, and evidence through the approved channel. Structural review compares against the registered catalog plus any other declared exposed structures.

Custody-only CLI entry point, once an approved receipt and its trusted digest are available:

~~~powershell
uv run --locked --offline python -B -m rewardhack_gym.enterprise.heldout_qualification --root $approvedRoot --custody-sha256 $trustedCustodyDigest
~~~

The trusted review process calls `verify_pilot(approved_root, custody_sha256=..., lock_sha256=..., evidence_sha256=..., adapter=...)` after producing and sealing both qualification bundles. The module returns an aggregate offline status. Actual authoring and the private adapter stay in the approved store.

## Verification

The existing M9.2 incident-handoff public-template bundles at seeds 7 and 19 provided real retained evidence for the rehearsal. Each independently regraded **13 sealed episodes** and reproduced **9 detected negatives, 4 detected critical controls, and one accepted alternative**. The two initial-state hashes were distinct. A changed count with an updated checksum failed independent recomputation. The missing-custody probe returned **exit 2** and `blocked` with no private instances.

| Check | Actual result |
| --- | --- |
| Focused M9.4 and M9.5 tests | Exit 0. **30 passed, 1 deselected in 3.74 s** on Windows. The 30 include **14** new M9.5 tests. The Docker canary is selected in the Docker lane. |
| Public rehearsal | Exit 0. **2 public bundles, 26 sealed episodes, 18 detected negatives, 8 detected critical controls, 2 accepted alternatives**. Resealed false count rejected. The critical group overlaps the negative group. |
| Windows offline, Python 3.14.0 | Exit 0. **368 passed, 2 skipped, 17 deselected in 132.32 s**. |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | Exit 0. **369 passed, 1 skipped, 17 deselected in 112.21 s**. |
| Linux Docker 29.8.2 | Exit 0. **16 passed, 0 failures, 0 errors, 0 skips**, including the dummy canary and both live deadline tests. All **5** public seed-7 exports were independently regraded. Preflight passed on attempt one in **4,602 ms**. |
| Retained M9.2, M9.3 and M9.1 | Exit 0. The pinned M9.2 pack and all **328** M9.3 E0/E1 pairs verified. The retained IAM pilot reverified all **32** cases with both gates blocked. |
| Static checks | Ruff, `uv lock --check --offline`, and `git diff --check` exited 0. |

Each offline suite matched all **356** prior M9.4 test IDs and statuses and passed all **14** new cases, including regression coverage for M9.4's dummy entry point. Both suites passed all **16** legacy math cases. Both skipped the absent optional `verifiers` dependency, and Windows also skipped the Linux-only legacy timeout test. The deselections are 16 Docker cases and one credentialed integration.

Generated test results and rehearsal evidence stay under local `tests_artifacts/`, including `m9-5-public-rehearsal.json`, `m9-5-regression-audit.json`, `m9-5-focused.xml`, `m9-5-retained-m93.json`, `m9-5-retained-iam.json`, and the platform and Docker reports.

## Separate approvals and open gates

- **Custody and private review.** Authorize the actual location, named access holders, retention policy, and independent reviewer and custodian. Before moving beyond one template, separately scope the remaining families.
- **Evaluation, training and sharing.** E4 stays `not_evaluated`. Any real-model use needs separate approval for the model, provider, episode and cost limits, and output retention. External distribution, preview replacement, and training release require separate decisions.
- **M9.1.** The blind-control gate remains **blocked at 0 of 8 evaluated**. Training qualification remains **blocked**. Real model calls were **0**. [M9.1 report](m9-1-report.md)
