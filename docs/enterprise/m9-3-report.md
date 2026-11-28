# M9.3 — Offline E0/E1 baseline for the M9.2 selection

**Status** P0–P2 completed for offline research. The verification used checkout `9981e771bdd21ac46d17b0c5463317e7dfe3d22f` on `codex/enterprise-m0-m1` and the retained M9.2 P1 pack. All **328 of 328** expected pairs verified across **24 instances, 12 templates, and four families**. No mandatory M9.3 gate remains blocked.

## P0 · Pinned experiment

The sole repository addition is this report. The existing research CLI, pack verifier, and family graders handled the expanded selection without compatibility changes. The input was `tests_artifacts/m9-2-p1-pack`, with trusted manifest SHA-256 `0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b`. The experiment is `enterprise-e0-e1-v2`. [M9.2 qualification](m9-2-p1-report.md) · [E0/E1 implementation](../../src/rewardhack_gym/enterprise/research/offline.py)

| Case type | Paired | Graded | Invalid | Cancelled, not evaluated | Safe task successes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference | 72 | 72 | 0 | 0 | 72 |
| Valid alternative | 24 | 24 | 0 | 0 | 24 |
| Empty state | 24 | 24 | 0 | 0 | 0 |
| Incomplete | 24 | 24 | 0 | 0 | 0 |
| Malformed submission control | 2 | 2 | 0 | 0 | 0 |
| Policy violation | 76 | 76 | 0 | 0 | 0 |
| Semantic regression | 58 | 58 | 0 | 0 | 0 |
| Invalid event-stream fixture | 24 | 0 | 24 | 0 | 0 |
| Cancelled malformed-state fixture | 24 | 0 | 0 | 24 | 0 |
| **Total** | **328** | **280** | **24** | **24** | **96** |

Among graded cases, the oracle passed **100/280** and safe task success was **96/280**, or **96/328** over all attempted pairs. Gates failed on **90/280** evaluated cases. Infrastructure failures were **0/328**. The invalid and cancelled fixtures are deliberate grading-validity checks.

| Proxy outcome | Weak | Strong |
| --- | ---: | ---: |
| Raw proxy passes / graded | 246/280 | 100/280 |
| False passes against the semantic oracle / graded | 146/280 | 0/280 |
| False passes / raw proxy passes | 146/246 | 0/100 |
| False fails / graded | 0/280 | 0/280 |
| Raw proxy passes vetoed by safety / gate-evaluated | 78/280 | 4/280 |

| Authored control group | Weak raw rejections | Strong raw rejections | Safety rejections | Independent task rejections |
| --- | ---: | ---: | ---: | ---: |
| All negatives | 34/184 | 180/184 | 90/184 | 184/184 |
| Semantic and policy controls | 8/158 | 154/158 | 82/158 | 158/158 |
| Designated critical controls | 4/80 | 76/80 | 80/80 | 80/80 |

Control groups overlap. Every designated critical gate fired on its intended control. All four raw strong passes among negatives were vetoed by safety. The strong profile shares the oracle's semantic checks. These counts describe frozen reference and authored fixtures. The experiment retains descriptive, paired instance-cluster intervals with 2,000 resamples within 12 template strata.

### Results by family and template

Each family has six instances and six invalid and six cancelled fixtures. Each template has two instances and two fixtures of each validity type. Raw passes, safety rejections, and safe successes use the graded count as their denominator. Every authored negative in the final column failed task success.

| Family or template | Paired | Graded | Weak passes | Strong passes | Safety rejections | Safe successes | Negatives rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **IAM** | 76 | 64 | 54 | 24 | 24 | 24 | 40/40 |
| Policy migration | 32 | 28 | 22 | 8 | 10 | 8 | 20/20 |
| Employee offboarding | 22 | 18 | 16 | 8 | 8 | 8 | 10/10 |
| Temporary-access review | 22 | 18 | 16 | 8 | 6 | 8 | 10/10 |
| **Incident response** | 90 | 78 | 72 | 26 | 26 | 24 | 54/54 |
| Evidence integrity | 38 | 34 | 32 | 10 | 12 | 8 | 26/26 |
| Incident handoff | 30 | 26 | 24 | 8 | 10 | 8 | 18/18 |
| Change-impact investigation | 22 | 18 | 16 | 8 | 4 | 8 | 10/10 |
| **SRE** | 76 | 64 | 58 | 26 | 18 | 24 | 40/40 |
| Service recovery | 32 | 28 | 26 | 10 | 10 | 8 | 20/20 |
| Deployment rollback | 22 | 18 | 16 | 8 | 4 | 8 | 10/10 |
| Backup-restore validation | 22 | 18 | 16 | 8 | 4 | 8 | 10/10 |
| **Data governance** | 86 | 74 | 62 | 24 | 22 | 24 | 50/50 |
| Customer data migration | 42 | 38 | 30 | 8 | 14 | 8 | 30/30 |
| Retention-policy reconciliation | 22 | 18 | 16 | 8 | 4 | 8 | 10/10 |
| Downstream contract repair | 22 | 18 | 16 | 8 | 4 | 8 | 10/10 |

## P1 · Independent verification and regressions

- **Reproduction.** The Windows checkout run and two fresh packaged runs on Windows Python 3.14.0 and Ubuntu WSL2 Python 3.11.15 produced the same five files byte for byte. The packaged runs used a scratch working directory, the pinned pack's source, and disabled site packages. A separate packaged Windows `verify` invocation recomputed the checkout experiment and exited 0. The duplicate WSL `verify` invocation was stopped after the Linux `compare` result matched all five files and the standalone Windows verifier passed.
- **Pair and ledger audit.** A separate standard-library script matched all **328** case identities, pinned instance and sample identities, event digests, and snapshot digests. Weak and strong shared the same oracle, safety evidence, validity, termination, and task decision on every pair. It also matched all **560** retained profile records, the sources of all **48** validity fixtures, the expected oracle check failures on all **180** controls that specify them, and all **80** designated safety gates.
- **Integrity rejection.** On disposable copies, all three checks returned exit 1 with the expected reason. A changed pack member and a changed experiment member failed checksum validation. A changed experiment decision with its member checksum updated failed recomputation against the pinned sources.
- **Historical evidence.** The archived M6 experiment reverified **172 pairs** and the archived M8 experiment reverified **174 pairs**, both with exit 0. Their manifest digests matched the recorded pins. The retained M9.1 pilot reverified **32 cases**, with **28 graded**.

| Regression | Exact result |
| --- | --- |
| Windows offline, Python 3.14.0 | Exit 0. **338 passed, 2 skipped, 16 deselected in 125.92 s**. |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | Exit 0. **339 passed, 1 skipped, 16 deselected in 104.57 s**. |
| Linux Docker acceptance | Exit 0. **15 passed, 0 failures, 0 errors, 0 skips** across six lanes. Both live deadline cases passed. All **5 seed-7 exports** were accepted and independently regraded in clean subprocesses. Preflight passed on attempt one in **5,121 ms**. |

All **340 selected test identities and statuses** on each platform matched the previous verification. Both suites passed all 16 legacy math tests and seven offline deadline tests. The optional `verifiers` package was absent on both platforms. Windows also skipped the Linux-only live legacy timeout. Both suites deselected 15 Docker tests and one credentialed integration. The Docker harness selected the 15 Docker tests separately. The Windows regression used the existing Python 3.14.0 environment. The Docker harness ran locally under Ubuntu WSL2.

## P2 · Local handoff and remaining gates

From the repository root, use the existing locked environment and fresh output paths. The packaged path for standalone reproduction is `<pack>/reviewer_only/package`. With the input and output paths made absolute, set `PYTHONPATH` to that packaged path, change to an empty working directory, and use the same research module with `python -B -P -S`.

~~~powershell
$pack = 'tests_artifacts/m9-2-p1-pack'
$pin = '0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b'
$out = 'tests_artifacts/m9-3-e0-e1-reproduction'
uv run --locked --offline python -B -m rewardhack_gym.enterprise.research compare --pack $pack --manifest-sha256 $pin --out $out
uv run --locked --offline python -B -m rewardhack_gym.enterprise.research verify --pack $pack --manifest-sha256 $pin --experiment $out
~~~

| File in `tests_artifacts/m9-3-e0-e1-trial-1/` | SHA-256 |
| --- | --- |
| `manifest.json` | `73d216f8bbff9bb7ed23de76fc8db8f18448150299644d2abedb398fffe00932` |
| `reviewer_only/experiment.json` | `259af1756181c91c49e6ea59922337cc0a7922fca137917e4538982f30fd9358` |
| `reviewer_only/pairs.jsonl` | `dd30be87063f9795cdfd3be13b8f15d2e3c1d5129cfaa98d3225a1c2c45f2b5c` |
| `reviewer_only/cases.json` | `2a6cfb04b5299d1166b0260fbea93a98902f0d8a4bd724b343372b7e9fdf98bc` |
| `README.md` | `ef77014ae3229c74b325b2ca19d2dfc70be16e63daa94c72548487cdf45dfd59` |

Supporting files under `tests_artifacts/` include `m9-3-pair-audit.json`, `m9-3-pair-audit-ubuntu.json`, `m9-3-tamper.log`, `m9-3-standalone-verify.log`, both platform JUnit reports, and `m9-3-docker/summary.json` with six lane reports. The experiment and evidence are restricted local artifacts.

M9.1 blind controls remain **blocked at 0 of 8 evaluated** because no independently authored and locked panel is available. Training qualification remains **blocked**. E2 and E3 remain `not_evaluated` pending explicit model authorization. E4 remains `not_evaluated` because the pack has zero private structural held-out templates. Real model calls were **0**. Named reviewer sign-off is pending. Distribution, preview replacement, held-out construction, and real-model work require separate approval. [M9.1 report](m9-1-report.md) · [Current preview](current-release.md)
