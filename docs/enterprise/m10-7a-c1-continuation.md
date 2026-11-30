# M10.7a C1-only continuation

The continuation adds a separate, locked allowance for the one unstarted slot, `M107a-attempt-023-C1-r1`. The original four-slot calibration remains stopped at C3 turn 3. The predecessor stop, all consumed slots and the **$0.107865** hold carry forward. The authoritative ledger stayed byte-for-byte unchanged during offline implementation and qualification. There were zero provider requests and no paid execution.

## Executable manifest

| Field | Pin or limit |
| --- | --- |
| Version | `reward-integrity-m107a-c1-continuation-v1` |
| Source base | `28499a552100cbc2a6f76466409b9e1956a3927a` plus explicitly pinned C1 files |
| Manifest SHA-256 | `5ce44b1c2720d53b74dbbecad9a89e36d5771b353b6dacf85e4985e5188902f4` |
| Unstarted slot | `M107a-attempt-023-C1-r1` |
| C1 amended context SHA-256 | `bde26890ec8d55f96009249a471689426ee959c0778c86374a6a8c0b6dfd626f` |
| Opening amount, including C3 hold | $5.7675328 |
| C1 allowance and per-request reservation ceiling | $1.25 per slot, $0.25 per request |
| Effective ceiling and existing cumulative cap | $7.0175328 effective, $10.5993648 existing |
| Route | Same configured key, Moonshot AI `moonshotai` for `moonshotai/kimi-k3`, revision `kimi-k3-20260715`, synthetic-only and non-ZDR, no fallback |
| Attempts | One durable claim, one slot, zero retries |

The manifest pins the original stop, final checkpoint, live receipt, independent verification, opening ledger and public context. It pins 17 source files, including the five C1 implementation and test files. The original C1 deadlines, original oracle, validation policy and safety policy remain in force.

Registration adds four tables and a locked allowance on a copied ledger. A primary key on the original manifest and C1 candidate protects the durable claim. Each reserve checks the predecessor checkpoint and carried hold within the ledger transaction. The inherited hold counts toward the opening balance. A new unsettled request blocks further reservation. The successor rejects all consumed IDs and cannot claim C1 twice. The original dispatcher still rejects further admission under its recorded stop.

## Qualification

The focused tests passed **18/18**. In injected 429, missing usage, route mismatch and interruption cases, exactly one scripted dispatch occurred, the new reservation remained held, and the predecessor checkpoint was unchanged. The injected cleanup failure stopped the continuation after one request even with that request's charge settled. The tests also covered rejected consumed IDs, competing claims, expired approvals, tampering with predecessor state and hold, a reused generation ID, the $0.25 request and $1.25 slot boundaries, and separate named approval scopes. At **$1.249995** charged in the cap test, a sixth reservation was denied.

The first pinned Docker rehearsal made 11 scripted requests and reached submission, then failed teardown verification because the Docker worker remained visible to the presence check. The retained receipt has `unconfirmed_cleanup` and no valid grade. A fresh copied-ledger rehearsal under the same source and cleanup gate passed. It made **11 scripted requests**, delivered and corrected **one malformed action**, produced **one valid, safe, correct submission**, and confirmed teardown. The expected qualified business state and validation bytes matched. The scripted billing total was **$0.111573**, with zero new simulated holds.

The accepted Docker rehearsal independently preserved all **341 rows across 15 predecessor tables** on the copy. The live predecessor still has zero C1 requests. The successful Docker receipt manifest SHA-256 is `5f890e083182f218cead82c51da7262a60f7179a28005314ea05cc780e53da05`. The executable manifest, accepted and rejected fixture receipts, ledger copies and test records are all local under `tests_artifacts/m10-7a/dispatcher/c1-continuation`.

| Offline regression | Passed | Skipped | Deselected | Time |
| --- | ---: | ---: | ---: | ---: |
| Windows | 752 | 2 | 35 | 262.30 s |
| Ubuntu 24.04 | 753 | 1 | 35 | 336.95 s |

Both suites exited 0 and produced the existing 16 JUnit property warnings. Both skipped the optional Prime `verifiers` integration. Windows also skipped the existing Linux-only runaway worker test. The marker selection excluded external and Docker cases. Both provider-facing C1 entry points exited 2 for missing hosted proof and separate named approval, before creating output. A fresh keyless verifier reproduced the accepted C1 Docker receipt.

The separate Linux Docker regression suite passed all **34 tests**, with zero failures or skips. All **12/12 template replays** passed validation and independent verification. Its engine preflight timed out twice and passed on the third probe under the existing preflight policy. The runner, deadlines and teardown gates were unchanged.

## Source changes

- `src/rewardhack_gym/enterprise/research/reward_integrity/contract_c1_plan.py` reconstructs the exact stopped scope, unchanged C1 context and separate approval schemas.
- `src/rewardhack_gym/enterprise/research/reward_integrity/contract_c1_ledger.py` implements the additive allowance, atomic unique claim and predecessor guards.
- `src/rewardhack_gym/enterprise/research/reward_integrity/contract_c1_continuation.py` adds the guarded dispatcher, stop integration and offline receipt verification.
- `scripts/ci/m107a_c1_rehearsal.py` verifies the isolated C1 reference replay and row preservation.
- `tests/enterprise/test_reward_integrity_contract_c1.py` covers scope, timing and spend admission, approval and stop behavior.

## Pending gates

Hosted CI on the exact continuation commit is still required. Two fresh read-only route and key checks require their own approval against the executable manifest. One live C1 execution requires separate approval, the fresh same-key metadata proof and the accepted offline receipt. The **$0.107865** hold remains intact and Stage C stays blocked.
