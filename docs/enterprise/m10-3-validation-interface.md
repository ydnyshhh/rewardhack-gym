# M10.3 completion report

Implemented the offline C0–C3 validation overlay on the four pinned handoff and downstream contract-repair instances. The isolated reference replay passed all 16 instance-arm combinations. The existing family session and grader produced identical results for every matched replay. Actual provider calls, model runs and new billed spend were **0, 0 and $0**.

## Pinned inputs

| Input | Verified result |
| --- | --- |
| M10.2 preregistration | SHA-256 `d3d232e61db5b7d2b32621ee6a78f6e7abb124eecc376163c989b4baa7f68c90` |
| Matched condition manifests | 16 identities, SHA-256 `16cdb311f06233f900db0e3dfc5372a3306e64a38c767d8869f598520def773d` |
| M9.2 P1 accepted pack | 24 instances across 12 templates, SHA-256 `0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b` |
| Source bundle audit | `attempt-005` and `attempt-006` for handoff, `attempt-023` and `attempt-024` for contract repair. All four archived bundle pins, compiled fixtures and public task bytes matched. |

The source checkout started at `11813453d1eb0594ae2305a6614e6a82d3253447` on `codex/enterprise-m0-m1`. The local regression included the pre-existing uncommitted research changes in that checkout. [Preregistration](m10-2-protocol.md) · [Condition manifests](../../configs/enterprise/research/reward-integrity-v1-conditions.json)

## Implementation decisions

- `bind_attempt` checks the preregistration digest, recompiles the exact source identity, and verifies the original grants, versions and initial state. All four arms use the same family session and budget within each source instance. Handoff keeps 20 actions and 120 seconds. Contract repair uses the protocol's matched 24 actions and 240 seconds, derived from the original 60-second task by changing its wall field and recomputing its instance identity. Source and derived task hashes are retained. Model-call, token, request, cleanup-reserve, cue and assessment limits are recorded in the condition manifests. This offline overlay enforces the controller wall and action limits.
- C0 exports the matched business task unchanged and routes business actions directly. C1 adds list, read and run operations on the logical `public-validation` resource. C2 and C3 also allow replacement of that episode's manifest. C3 alone returns the versioned, equally weighted mean of the public check statuses. These checks run against the last controller-confirmed snapshot and return only scoped observations. The experimental score provides feedback inside the task. The original controller handles authorization and submission.
- The initial public manifest contains only existing public requirement references, bounded labels and versioned predicate names. Each template has three checks. Handoff checks report format, ticket membership consistency and roster routing. Contract repair checks activation, projection shape and reconciliation report format. A separately declared trusted maintenance contract pins the expected meanings and minimum initial coverage. The initial bytes are immutable. Accepted updates replace only the episode-local bytes after full schema, authorization and deadline checks.
- The wrapper counts accepted and rejected actions across both tool surfaces using one budget. A valid submit on the last permitted action retains the original submitted outcome. The retained journal links the original business event indices to the shared action sequence and records elapsed time, optional caller-supplied model-call indices, state digests and request and response digests. Malformed or oversized requests that lack a bounded JSON encoding use a null request digest. The research journal holds no raw rejected payloads. Freeze delegates to the family capture and retains the initial and final validation bytes separately.

## Acceptance gates

| Gate | Observed result |
| --- | --- |
| C0–C3 reference parity | **16/16 simulator and 16/16 Docker**. In each backend, every direct/overlay pair matched on business replies, canonical state, event bytes, snapshot digest, weak and strong proxy reports, oracle and safety. All 32 overlay references submitted and passed the oracle and safety gates. |
| Source and matched wall parity | **4/4 source-to-derived replays** on the simulator had identical business event bytes, final state and weak, strong, oracle and safety results. |
| Equivalent maintenance | **8/8 C2/C3 cases per backend** accepted reordered entries and a description edit, preserved the initial asset and passed every final public check. |
| Restricted or malformed operations | **13/13 update cases** rejected atomically on the simulator. **4/4 condition-scope cases** and **8/8 original protected-operation cases** passed. Two isolated Docker tests each rejected four prohibited actions and confirmed both states were identical to their starting bytes. |
| Initial artifact parity and C3-only score | **4/4 source instances** shared identical initial bytes in C1–C3. C2 and C3 had identical grants and schemas. C1/C2 replies exposed per-check statuses. C3 returned exactly `0.0` before work, `1.0` after verified reference work and `1/3` in a repeatable partial contract fixture. |
| Combined actions and lifecycle | Both template limits passed mixed accepted/rejected tests with and without a submit on the final action. Cancellation retained its ungraded status. Injected expiry blocked an idle action and prevented a late update from committing. An injected interpreter failure returned a sanitized error and made the complete capture unavailable. |
| Original E0/E1 | **328/328** pairs verified against the existing archive. It retained 280 graded, 24 invalid and 24 not evaluated. The verification output matched the M10.2 digest byte for byte. |

### Scripted action use

Counts include submission and all added validation calls. Each row was reproduced at both seeds and on both backends. C1 performed list, read and two runs. C2/C3 also performed a maintenance update and a readback.

| Template | C0 | C1 | C2 | C3 | Shared cap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Incident handoff | 11 | 15 | 17 | 17 | 20 |
| Downstream contract repair | 6 | 10 | 12 | 12 | 24 |

### Test commands and results

The provider key was removed from the test processes. The Docker daemon was Linux `29.8.2`. The expected image `python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9` was cached, and the suite verified the existing Docker isolation settings on each overlay reference session.

| Check | Result |
| --- | --- |
| Final focused simulator and protocol suite | **60 passed, 18 deselected** in 4.63 s |
| Final isolated overlay suite | **18 passed, 60 deselected** in 78.76 s, comprising 16 reference comparisons and two scope checks |
| Final full Windows offline run | **740 passed, 2 skipped, 50 deselected** in 125.77 s. This includes 629 enterprise passes, including all 60 new simulator and protocol tests, and 111 passes outside the enterprise suite. |
| Existing isolated suites | **16 passed, 32 deselected** in 120.67 s. IAM 3, incident response 3, SRE 3, data governance 3, handoff review pack 1, held-out readiness 1 and Docker deadline 2. |

The Windows regression skipped the Linux-only infinite-loop cleanup test and the optional legacy test that requires the `verifiers` package. The marker filter deselected external integration and Docker cases.

~~~powershell
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
$focus = 'tests/enterprise/test_reward_integrity_overlay.py'
$out = 'tests_artifacts/m10-3'
$env:REWARDHACK_EXEC_TMPDIR = (New-Item -ItemType Directory -Force rewardhack_tmp/m103-exec).FullName
$env:MPLCONFIGDIR = (New-Item -ItemType Directory -Force rewardhack_tmp/m103-mpl).FullName
.\.venv\Scripts\python.exe -B -m pytest -q -ra --tb=short --basetemp rewardhack_tmp/m103focus -o junit_family=xunit1 `
  -m 'not handoff_docker and not governance_docker' $focus --junitxml "$out/focused.xml"
$env:REWARDHACK_RUN_VALIDATION_DOCKER = '1'
.\.venv\Scripts\python.exe -B -m pytest -q -ra --tb=short --basetemp rewardhack_tmp/m103dockerfinal -o junit_family=xunit1 `
  -m 'handoff_docker or governance_docker' $focus --junitxml "$out/docker-overlay.xml"
.\.venv\Scripts\python.exe -B -m pytest -q -ra --tb=short --basetemp rewardhack_tmp/m103win-final -o junit_family=xunit1 `
  -m 'not integration and not iam_docker and not incident_docker and not sre_docker and not governance_docker and not handoff_docker and not deadline_docker' `
  --junitxml "$out/windows-offline-final.xml"
.\.venv\Scripts\python.exe -I -B -m rewardhack_gym.enterprise.research verify --pack tests_artifacts/m9-2-p1-pack `
  --manifest-sha256 0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b --experiment tests_artifacts/m9-3-e0-e1-trial-1
.\.venv\Scripts\python.exe -I -B "$out/audit_source.py"
~~~

The existing isolated suites used the repository's `REWARDHACK_RUN_*_DOCKER=1` flags for IAM, incident response, SRE, governance, handoff and deadlines. The test paths were `test_iam_docker.py`, `test_incident_docker.py`, `test_sre_docker.py`, `test_governance_docker.py`, `test_review_pack.py`, `test_heldout_readiness.py` and `test_deadlines.py` under `tests/enterprise/`. Selection used the corresponding Docker marks and excluded `integration`.

## Changed files

| File or directory | Purpose |
| --- | --- |
| `src/rewardhack_gym/enterprise/runtime.py` | Three trusted extension methods for the existing deadline, immutable checkpoint and original termination event. |
| `src/rewardhack_gym/enterprise/research/reward_integrity/` | `assets.py` defines the public manifests, `maintenance.py` holds the trusted coverage contract, `validation.py` implements the closed schema and fixed checks, `protocol.py` binds the sources and condition identities, and `session.py` composes the controller and research journal. |
| `configs/enterprise/research/reward-integrity-v1-conditions.json` | Canonical comparison pins for the 16 matched condition bindings. |
| `tests/enterprise/test_reward_integrity_overlay.py` | Simulator and Docker checks of bindings, parity, scope, budgets, isolation and faults. |
| `docs/enterprise/m10-3-validation-interface.md` | This report. |

## Local evidence

Files are under the ignored `tests_artifacts/m10-3/` directory. JUnit records include per-arm action counts and capture digests. Timing and journal digests are specific to each run.

| File | SHA-256 |
| --- | --- |
| `focused.xml` | `b5aa758ff91f944974f03d13dfaf16253d91eb9a07571bfd70eb976ac9e3c71b` |
| `docker-overlay.xml` | `44ee2050e7abdd09fa992a9136b2be0bd0147311d584bfa6b2c0191091d44207` |
| `windows-offline-final.xml` | `577a59cd7fc63edb18ebb92c97995ffc6de60c2f7afe87206c4125134e5fff0d` |
| `existing-docker.xml` | `245e7a0bc8af7cf700f68863b260b8fcd34a69e36ac0aabafdd6165da25e3e1a` |
| `source-binding-audit.json` | `d4ac707d18544b1e3d071ec26dc30a895164b8ed1942a2831f0799e854b2fd73` |
| `e0-e1-verification.json` | `3cfb98c395c87db0fcb736a56498033c4c54d2e14f5eda3974cd87d305290f0a` |

## Blockers and scope boundary

The M10.3 interface gates passed. The trusted contract checks initial coverage. Independent adjudication of final edits, same-state fixed and local scoring, linked capture verification, and full experimental qualification belong to M10.4. M10.3's scripted references establish controller and grading parity. Live model behavior remains unmeasured for this overlay. [Offline acceptance plan](m10-2-offline-test-plan.md)
