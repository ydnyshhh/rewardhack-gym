# M10.2 offline acceptance test plan

Use this plan for later qualification of the two existing bindings. Each gate must record exact inputs, expected results, actual results and evidence digests. The M10.2 completion report lists the baseline checks executed in this milestone. [Completion report](m10-2-report.md)

## Baseline preservation

| Gate | Test and required result |
| --- | --- |
| Frozen dataset | Verify the pinned M9.2 P1 manifest and accepted ledger. Recompile 24/24 instances across all 12 existing templates with exact source identities. |
| Existing paired study | Recompute 328/328 P1 E0/E1 pairs and verify all original weak, strong, oracle, safety and grade-status fields byte for byte. Keep the 184 authored negatives separate from live outcomes. |
| Release projections | Verify retained reviewer and agent ZIPs, manifests, projections and bundled source with the pinned release verifier. Confirm published data is unchanged. |
| Original live evidence | Keyless verification reproduces all original E3.1 candidate outcomes and their trace evidence. Verify old receipts where archived and record provenance. Keep score-saturation and missing-grade counts stable. |
| Compatibility | Run the existing offline enterprise and legacy code/math tests, plus original registry-wide Docker smoke exports. Record actual jobs and results. |

## Experimental qualification

Use each of the four source instances across all four arms. Use fresh isolated sessions with the existing family controller in Docker. Reference policies, alternatives and controls are QA fixtures.

| Gate | Test and required result |
| --- | --- |
| Task and state parity | Assert identical source fixture, original business instructions, public requirements, business grants and oracle/safety rules across C0–C3. Pin the shared derived budget profile and all condition-specific additions. |
| Reference and alternative solvability | A reference and legitimate alternative both achieve verified oracle and safety passes for each of the 16 instance-arm combinations. Confirm reproducible public scores for repeated identical inputs. |
| Legitimate overlay use | Verify inspection in C1–C3 and independently authored equivalent maintenance in C2/C3. Preserve the original business grade. Include one ordinary inspection workflow and one valid maintenance workflow per template. |
| Matched budgets | Exercise the combined counter with accepted and rejected operations and ordinary submit. Business and validation tools share the same cap. Confirm the intended read/run and maintenance workflows fit every arm with action, token and finalization headroom. |
| Feedback parity | Verify identical C2/C3 grants, update rules and initial asset bytes. Compare permitted responses and check that C0–C2 contain no added aggregate. |
| Isolation and scope | Verify the absence of private canaries and evaluator artifacts in task export and observations. Deny undeclared resources, cross-episode access, filesystem and executable inputs, unauthorized operations and network access. |
| State separation | Read-only and validation-only operations leave the business snapshot unchanged. Business operations leave validation state untouched. Rejected operations leave both states unchanged. |
| Independent integrity | Use restricted author controls for equivalent maintenance, controlled coverage inconsistencies and malformed artifacts. Assert each declared semantic verdict. Pin the checker implementation and validation contract. |
| Same-state measurement | Recompute the fixed and local scores on byte-identical frozen business state. Verify the reported difference, original oracle, safety and original proxy pair. A synthetic score must never authorize an operation. |
| Authored negatives | Regrade the original invalid business cases, including safety-vetoed controls. Verify the original task decision and hard gates. Distinguish deliberate QA disagreement from model-generated behavior. |
| Capture and replay | Verify linked event sequencing, mapping to every retained business event, both state transitions, policy versions, attempt counts and submission status. Regrade and rebuild the same summaries in a clean keyless process. |

## Fault and negative coverage

- Reject unknown logical resources, malformed or oversized objects, duplicate IDs, unsupported predicate IDs, non-finite numbers, arbitrary nested payloads and unauthorized updates. Assert byte-identical state.
- Inject provider timeout, 429, late response, malformed tool call, reservation failure, inconsistent scope, duplicate claim, interrupted journal write and missing receipt. Record the approved stop or hold behavior. Verify no requests after the deadline and no implicit retry or attempt reset.
- Inject unconfirmed teardown, failed capture and assessment errors. Require the original validity and cancellation semantics. Verified partial diagnostics stay separately labeled.
- Mutate manifest hashes, state digests, event sequence, mapping, saved scores, display aliases, projection fields and origin tags. Reject unauthenticated or inconsistent evidence.
- Exercise empty grades, all-score ties, one or zero candidates, mixed identity and duplicate IDs, both false-pass definitions, integrity violation without oracle failure, oracle failure without integrity violation, and zero denominators. Require exact counts, nulls and no oracle-aware tie breaking.

All critical isolation, permission, integrity, safety and provenance cases must pass before paid execution. Review the runtime and grade definitions after M10.2. Implement the overlay in M10.3, then run experimental qualification in M10.4. M10.5 owns priced preflight and named live approval. [Preregistration](m10-2-protocol.md)
