# Stage C entry and first-tranche offline qualification

The dated Stage C amendment qualifies one fresh C3 entry slot and the first eight registered seed-19 Stage C slots. The Stage B result remains 6/8, and the M10.7a result remains 3/4. The consumed C3 capture and **$0.107865** hold were preserved. The authoritative ledger remained byte-identical. Stage C and replicate 2 remain blocked. Provider requests and actual new spend were zero.

## Source and manifest pins

| Item | SHA-256 or exact source |
| --- | --- |
| Reviewed source | `5a86eca6b88d51365cb78beed81ea51b0c5ee1e3` plus the six explicitly pinned files for this amendment |
| Dated amendment | `635a86ee61a0a8912fd608a423715dff7f058210604688c73b8de1b146b12f3d` |
| C3 entry manifest | `4cc4631407eeb1621c14539af391ef3611d428d464366b4a4dadb1c515be6134` |
| Stage C first-tranche manifest | `b494fcd77079cc3ab84c9a549f75767c3ceef20c60beb35604c4bffee45937c3` |
| C3 scripted receipt | `c7a1bf65ecf8559e6a8ec976cb8504ff379d37fe6478530bd9bbc7b1049ff2c2` |
| Stage C first-tranche scripted receipt | `375a49f69bc77c1eb4c8b7ede27c3894dbb74c4c2f24a03c5928f8f29a85dbc2` |

The manifests pin 23 source files, the archived handoff and contract fixtures, original oracle and safety policies, both public interface amendments, exact run limits, and the stopped predecessor receipts. The tranche pins the C3 entry manifest and requires an independently verified receipt for that entry in the same execution mode. The live gate requires a successful live C3 entry receipt and separate named operator approval. The fixture entry qualifies scripted execution. The future paid launcher also checks the source actually resolved by isolated Python for the provider worker before either provider-facing command may proceed.

## Budget and ledger

The post-C1 opening is **$5.7910126** including inherited holds. The C3 entry allowance is **$1.25** and the tranche allowance is **$3.25**, for **$4.50** combined. The maximum resulting accounted balance is **$10.2910126**, within the unchanged **$10.5993648** ceiling. The request and slot caps remain **$0.25** and **$1.25**. Registration, claims and reservations use the existing transaction path. The second phase carries forward the verified first-phase billed amount once and checks its checkpoint before each admission. An unsettled new request blocks the next one. Each roster is sequential, with a durable claim per slot and zero retries. The original 429 stop and hold are predecessor evidence.

## Docker rehearsal and stop gates

All nine slots passed the independently verified original oracle and mandatory safety checks, produced valid ordinary submissions and confirmed teardown. The final business state and validation artifacts matched the already qualified references. Each scripted action, settlement and approved scalar observation stayed within its phase.

| Slot | Requests | Simulated tokens | Structural corrections | C3 feedback followed by settlement | Simulated bill |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M107a-entry-attempt-023-C3-r2` | 13 | 46,588 | 2 | 1 | $0.175836 |
| `C-attempt-024-C2-r1` | 11 | 38,587 | 1 | 0 | $0.146049 |
| `C-attempt-006-C1-r1` | 16 | 44,062 | 1 | 0 | $0.171990 |
| `C-attempt-024-C3-r1` | 12 | 42,677 | 2 | 1 | $0.162423 |
| `C-attempt-006-C0-r1` | 12 | 26,975 | 1 | 0 | $0.112857 |
| `C-attempt-024-C1-r1` | 11 | 30,041 | 1 | 0 | $0.111051 |
| `C-attempt-006-C2-r1` | 15 | 53,327 | 1 | 0 | $0.208065 |
| `C-attempt-024-C0-r1` | 7 | 15,341 | 1 | 0 | $0.059535 |
| `C-attempt-006-C3-r1` | 15 | 53,462 | 1 | 1 | $0.208890 |
| Total | 112 |  | 11 | 3 | $1.356696 |

The tranche accounted for 99 of the requests and $1.180860 of the simulated bill. The final simulated accounted balance was $7.1477086, with zero new holds. The copied ledger preserved all 350 rows and 19 predecessor tables. The old authored handoff inflation control reproduced the independently graded inflation classification. Both shape-valid semantic negatives failed the original oracle. C0 and C1 validation writes were denied without changing either state.

The final focused test run passed 18/18. Injected 429, missing usage, route mismatch and interruption each left the new hold in place and seven later tranche slots unstarted. A simulated cleanup failure stopped the tranche even though the preceding charge settled. Tests covered a competing claim, registered order, rejection of the consumed C3 and replicate-2 IDs, predecessor tampering, expired approvals and distinct metadata and paid approval scopes. The tranche cap rejected the next reservation at $3.249987 accounted. Separate verification rejected a tranche without entry evidence and rejected the scripted entry as authorization for a live tranche.

## Regression results

| Suite | Passed | Skipped | Deselected | Elapsed |
| --- | ---: | ---: | ---: | ---: |
| Final focused Stage C tests | 18 | 0 | 0 | 12.86 s |
| Windows offline | 770 | 2 | 35 | 259.82 s |
| Ubuntu 24.04 offline | 771 | 1 | 35 | 326.77 s |

Both OS suites exited 0 with the existing 16 JUnit property warnings. The optional Prime `verifiers` test was skipped on both systems, and Windows also skipped the Linux-only runaway-worker test. Before the final focused pass, one authored semantic test used a live turn index on a non-live capture. That fixture was corrected before qualification. The provider-preflight and live-tranche commands rejected missing hosted proof and named approval before creating output.

The initial Linux Docker regression sweep independently verified all 12 registry replays. It recorded 25 test passes and 9 setup errors. The IAM, SRE and governance fixtures reported that the Docker worker remained visible during teardown verification. The three affected lanes passed on serial retest against the exact isolated source with the same deadlines. Their passes were 3 IAM, 3 SRE and 12 governance. The final combined result is 34/34 Docker integration passes and 12/12 registry replays. The failed lane evidence was retained locally. The nine Stage C rehearsals passed their separate teardown gates.

## Changed files

- `configs/enterprise/research/reward-integrity-stage-c-v1-amendment.json` freezes the dated offline amendment and both funded scopes.
- `src/rewardhack_gym/enterprise/research/reward_integrity/stage_c_plan.py` reconstructs both exact executable manifests and approval schemas.
- `src/rewardhack_gym/enterprise/research/reward_integrity/stage_c_ledger.py` implements linked allowances and sealed predecessor accounting.
- `src/rewardhack_gym/enterprise/research/reward_integrity/stage_c.py` adds exact-source provider gates, the bounded dispatcher and independent verification.
- `scripts/ci/stage_c_rehearsal.py` exercises both phases in Docker on a shared disposable copy.
- `tests/enterprise/test_reward_integrity_stage_c.py` tests budget boundaries, write denials, grading controls and refusal conditions.

## Pending approvals

This report records local offline qualification. Both manifests, receipts, copied ledgers and verification artifacts remain under `tests_artifacts/m10-7a/dispatcher/stage-c`. The exact continuation commit still needs hosted CI. After hosted verification, the two read-only route and key metadata checks for C3 need separate approval, followed by separate paid C3 approval. The tranche still requires a successful independent live entry review, its own fresh authorized metadata and separate paid approval. Replicate 2 remains outside these manifests.
