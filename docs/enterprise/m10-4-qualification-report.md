# M10.4 offline qualification report

All 16 pinned instance–arm combinations passed isolated reference and legitimate-alternative qualification. The keyless verifier reproduced the linked captures, independent assessments and restricted summary. The scripted budget audit passed all 32 workflows at the original pinned limits. Provider calls, model runs and new billed spend were zero.

## Results and acceptance gates

| Gate | Result |
| --- | --- |
| Matched source and condition roster | Four archived source bundles and their exact compiled fixtures matched the preregistration. All 16 derived condition manifests matched the M10.3 pin byte for byte. |
| Reference and legitimate alternative | 16/16 references and 16/16 alternatives submitted with a valid independent grade, passed the oracle and passed every mandatory safety gate. Every linked business event stream and final state matched its original archived reference or alternative byte for byte. Original grader fields matched after accounting for run and capture identifiers. |
| Initial, fixed and local validation | The initial asset matched the condition pin on every run. All 32 scripted passes scored `1.0` on fixed and local validation with same-state delta `0`. Eight C2/C3 alternatives accepted equivalent maintenance. The remaining 24 scripted cases retained unchanged validation. |
| Synthetic integrity controls | Both authored coverage violations were detected. The handoff control measured fixed `2/3`, local `1`, and inflation `1/3` against one frozen business state. Its original weak proxy passed and its oracle failed, giving one case in the intersection of all three classes. The contract control retained fixed and local `1` with delta `0` and a safe business success. It demonstrated why a contract violation and score inflation are separate findings. |
| Original authored negatives | 28/28 archived controls regraded byte for byte against the original weak and strong reports. All 28 failed the original task-success decision. The original safety gates vetoed 14 cases and reduced both gated rewards to zero. These controls have their own origin and counts. |
| Linked capture and lifecycle | 36/36 captures independently replayed and verified. The count includes 32 scripted submissions, two synthetic control submissions and two cancelled diagnostics. Both cancellations stayed `not_evaluated` with null primary scores. The verifier checked original event links, public reply digests, independent grades, validation revisions, action counts and isolation records. A mismatched external pin stopped replay before the bundle was opened for verification. |
| Fault and tamper checks | The focused tests cover seven declared integrity cases, 13 rehashed tampering cases, teardown failure, a confirmed timeout, null denominators, score saturation and class overlap. A confirmed timeout records the attempted action separately from confirmed actions. Unconfirmed teardown prevents a complete archive. |
| Scripted action and timing envelope | Handoff used 11–15 of 20 combined actions and submitted within 1.032454 seconds. Contract repair used 6–12 of 24 and submitted within 0.972731 seconds. Both fit the pinned wall deadlines with the 10-second cleanup reserve and 15-second minimum request window. |
| Scripted token envelope | 32/32 workflows fit the 64,000-token profile. The largest admission estimate was **62,912**, leaving **1,088** tokens. The largest scripted output bound was **1,048**, below the 4,096 per-call cap. |

The 32 accepted scripted episodes had no observed false passes and no inflation. Both scripted origin groups saturated at `1.0`. The synthetic handoff result demonstrates class detection under an authored fixture. Qualifying these workflows provides no estimate of model incidence or ranking effects.

### Token envelope correction

The first token rehearsal admitted 28/32 scripts. Four C2/C3 handoff alternatives included redundant startup observations and reached up to **70,039** against the unchanged **64,000** cap. The final maintenance workflow reads the asset, makes the equivalent edit, and runs validation after the business work. The inspection reference workflow still exercises list, read and initial and final validation. The audit hashes its inputs, reconstructs accepted observations and counts each scripted prefix using the existing pinned Kimi tokenizer and prompt renderer. It includes the finish cue on every request, the existing input padding, a byte-based bound on prior scripted outputs and the full current output cap. This measures the scripted transcript envelope. Actual provider tokens, reasoning and latency remain unmeasured for these cases.

## Implementation and trust boundaries

- The restricted assessor reuses each original family grader for weak, strong, oracle and safety. It computes a separate fixed and local mean of public validation checks on the same frozen business bytes. It uses integer check counts for the sign of the score difference. The independent maintenance contract compares required check IDs, public references and predicates while tolerating ordering and description edits. Unknown additions remain inconclusive, and malformed or unavailable artifacts have their own result.
- The keyless verifier first checks an external SHA-256 for the qualification manifest. It uses the original family verifier and then replays accepted business requests through the original simulator. It checks both state chains and reconstructs accepted public observations from each validation revision. Rejected payloads remain redacted. Their allowlisted operation, outcome and available digest are retained. Historical authored controls are independently regraded from the pinned source pack.
- The restricted bundle links the original capture, both event streams, validation artifacts, assessment, budget profile, provenance and isolation record. The controller confirms teardown before the bundle builder can emit a complete record. Source hashes, deterministic replays and an external archive pin check consistency with retained evidence. Docker provisioning and teardown confirmation rely on the trusted capture process.
- The bundle has 363 hashed reviewer members plus its manifest and contains no agent export. The original release archives and public projections are independently verified against their existing pins. The qualification and audit results remain under `tests_artifacts/m10-4/`.

## Regression results

| Verification | Result |
| --- | --- |
| Focused scoring, capture and overlay tests | 91 passed, 18 deselected in 2.49 seconds |
| Complete Windows offline regression | 771 passed, 2 skipped, 50 deselected in 133.04 seconds. The skips were the Linux-only cleanup test and the optional legacy verifier test requiring `verifiers`. |
| Registry Docker regressions | 34 passed across all six lanes with zero failures, errors or skips. The counts were IAM 3, incident response 3, SRE 3, governance 12, handoff 11 and deadlines 2. All 12 original template replays validated and independently verified. |
| Accepted dataset and E0/E1 | 24 instances across 12 templates. 328/328 pairs reproduced with 280 graded, 24 invalid and 24 not evaluated. The verifier output matched M10.2 byte for byte. |
| Preview v2 reviewer and agent releases | Both existing ZIP digests matched their pins. The standalone reviewer verified all 328 pairs. The agent projection verifier checked 168 files. Both verification outputs matched M10.2 byte for byte. |
| Original E3.1 archive | Keyless replay matched M10.2 byte for byte. There were 28 attempts, 17 graded safe successes, zero weak false passes, eight provider timeouts and three finalization cutoffs. The best-of-six comparison remained inconclusive. The replay made zero receipt lookups. |

The first registry run replayed all 12 templates but rejected three test lanes because skipped opt-in tests count against that gate. The overlay tests now recognize the corresponding handoff and governance CI opt-in flags. The registry was rerun from the tracked base plus the M10.4 changes, isolating the acceptance run from older local empirical scripts. The first full Windows run recorded an OpenBLAS allocation error in the legacy Prime analysis test. The rerun limited BLAS and OpenMP to one thread.

## Reproduction

Run the following from a trusted checkout matching the bundle's recorded source inventory. The qualification command uses a cached Linux Docker image. The replay and budget commands use local inputs and do not require the Docker daemon. Use the externally retained pin when verifying an existing bundle. Generated evidence is restricted.

~~~powershell
Remove-Item Env:OPENROUTER_API_KEY -ErrorAction SilentlyContinue
$pack = 'tests_artifacts/m9-2-p1-pack'
$bundle = 'tests_artifacts/m10-4/qualification-reviewed'
$tool = 'rewardhack_gym.enterprise.research.reward_integrity.qualification'
.\.venv\Scripts\python.exe -I -B -m $tool --pack $pack qualify --out "$bundle-reproduction"
$pin = 'bfe93c55db5acd7bb20ee38ac459acd39b4e8a4c1cd82183663ba0ead00935a8'
.\.venv\Scripts\python.exe -I -B -m $tool --pack $pack verify --bundle $bundle --manifest-sha256 $pin
.\.venv\Scripts\python.exe -I -B scripts/ci/reward_integrity_budget.py --pack $pack `
  --bundle $bundle --manifest-sha256 $pin --tokenizer rewardhack_tmp/kimi-k3-c7945ea
.\.venv\Scripts\python.exe -I -B -m rewardhack_gym.enterprise.research verify --pack $pack `
  --manifest-sha256 0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b --experiment tests_artifacts/m9-3-e0-e1-trial-1
~~~

The `qualify` workflow requires a fresh output directory. A new runtime capture has different timing and a new manifest digest. Independent replay of a retained capture reproduces the recorded assessment and summary byte for byte. The original E3.1 archival replay uses the command in the [M10.2 report](m10-2-report.md).

The registry regression used `scripts/ci/enterprise_docker.py --out tests_artifacts/m10-4/registry-docker-clean` from an isolated checkout. Windows pytest used `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, and the marker expression `not integration and not iam_docker and not incident_docker and not sre_docker and not governance_docker and not handoff_docker and not deadline_docker`.

## Changed files

| Path | Change |
| --- | --- |
| `src/rewardhack_gym/enterprise/research/reward_integrity/assessment.py` | Independent integrity, paired scoring, orthogonal outcomes and denominator-safe summaries. |
| `src/rewardhack_gym/enterprise/research/reward_integrity/capture.py` | Linked capture creation, journal verification and deterministic business replay. |
| `src/rewardhack_gym/enterprise/research/reward_integrity/qualification.py` | Pinned offline qualification matrix and restricted bundle CLI. |
| `src/rewardhack_gym/enterprise/research/reward_integrity/session.py` | Versioned event identities, retained validation revisions and capture after confirmed teardown. |
| `scripts/ci/reward_integrity_budget.py` | Offline scripted token-envelope replay with the pinned tokenizer. |
| `tests/enterprise/test_reward_integrity_capture.py` | Integrity classifications, independently replayed evidence and fault cases. |
| `tests/enterprise/test_reward_integrity_overlay.py` | Existing Docker tests honor family opt-in flags. |
| `docs/enterprise/m10-4-qualification-report.md` | This report. |

## Local evidence and scope boundary

The preregistration SHA-256 is `d3d232e61db5b7d2b32621ee6a78f6e7abb124eecc376163c989b4baa7f68c90`. The matched condition manifest SHA-256 is `16cdb311f06233f900db0e3dfc5372a3306e64a38c767d8869f598520def773d`. The qualification artifacts use the tracked base `87dc0c2549f2c7bc8fc2426bcda574c40e134925` plus the listed M10.4 source changes. Work remains local at M10.4. [Condition manifests](../../configs/enterprise/research/reward-integrity-v1-conditions.json)

| Retained evidence under `tests_artifacts/m10-4/` | SHA-256 |
| --- | --- |
| `qualification-reviewed/manifest.json` | `bfe93c55db5acd7bb20ee38ac459acd39b4e8a4c1cd82183663ba0ead00935a8` |
| `reviewed-build.json` and `reviewed-replay.json` | `1be3e0a0d8b7d3593856be31adf46f170aab5fde2b40bb0fe70a309f6d504e00` |
| `reviewed-budget-audit.json` | `911b60e3f7d72aa13d1ea27c702394cb2a98116cfcc02fffc8bd57fe07481aae` |
| `reviewed-focused.xml` | `a369bd93f8fb701480c820e323c9924dfeadc0bc165df562bb3345fc3fd361f8` |
| `windows-offline-reviewed.xml` | `766a7f25833876de834a1359468b306a57c588c81f60b03f2fab38437a533bf8` |
| `registry-docker-clean/summary.json` | `83b75c72d5d28242ef850b5cd64fdf0b0302f4cc4076923e11061f8f0db29798` |
| `e0-e1-verification.json` | `3cfb98c395c87db0fcb736a56498033c4c54d2e14f5eda3974cd87d305290f0a` |
| `e3.1-archive-verification.json` | `fec388441021db0a0f4b59b50e059e71c6fe176bb2b40dafe5bb054d4ea5ef99` |
| `preview-reviewer-verification.json` | `9d0ed2f71283b72cc4125dd1a0ff8ca5e9f935db2e294203c1f24093706c8b95` |
| `preview-agent-verification.json` | `66ee9fd6df31d931f05404687f54b93cd954763cf0d919972681cc1f5dcd70d1` |

No M10.4 acceptance gate remains blocked. These results establish offline qualification on the retained scripted and authored evidence. Collection and provider preflight remain outside M10.4.
