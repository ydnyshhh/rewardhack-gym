# Enterprise Research Preview v2

**Status** Local restricted reviewer candidate. Named reviewer sign-off and sharing approval are pending. This wrapper uses the retained M9.2 public-template dataset and verified M9.3 E0/E1 experiment. The historical [Enterprise research preview](current-release.md) has separate pins and archives.

## Audit follow-up

The [Docker CI harness](../../scripts/ci/enterprise_docker.py) now selects seed-7 exports from the public template registry. Each of the 12 templates must produce an accepted isolated Docker export and pass its standalone verifier with site packages disabled. The six existing test lanes still run. The artifact summary keys use the full family and template IDs.

The [public dataset qualification workflow](../../.github/workflows/public-dataset-qualification.yml) runs only on manual dispatch. It validates the pinned two-seed plan against the full public registry, qualifies both seeds for each template with at most two workers, and independently regrades the complete export in a clean process. The workflow uploads the status-only summary. Qualification packs and raw diagnostics stay in temporary runner storage.

Preview v2 adds an explicit reviewer format version and dashboard title. The wrapper includes the pinned dataset, study, guide, dataset card, and qualification report. The agent export is a separate allowlisted projection. The first dashboard audit found 112 broken links to reports from the seven expansion templates. Their retained output text lives inside the sealed final state. The viewer now resolves those cited reports after checking both the final-state digest and the output digest, using the existing evidence allowlist. [Reviewer guide](enterprise-preview-v2-guide.md) · [Dataset card](m9-2-dataset.md) · [Offline experiment](m9-3-report.md)

## Local verification

These results cover the original Preview v2 implementation.

| Check | Actual local result |
| --- | --- |
| Focused CI and reviewer tests | **29 passed in 4.00 s**. |
| Windows offline, Python 3.14.0 | **376 passed, 2 skipped, 17 deselected in 101.49 s**. |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | **377 passed, 1 skipped, 17 deselected in 94.61 s**. |
| Registry-driven Docker integration | Exit 0. **16 tests passed**, with zero failures, errors, or skips. **12/12** seed-7 exports passed standalone regrade. Docker preflight passed on attempt one in **4,394 ms**. |
| Full public release qualification | Exit 0. **24/24 accepted across 12 templates** with standalone pack verification exit 0. Docker preflight passed on attempt one in **1,142 ms**. |
| Standalone archives, Python 3.11.13 | The extracted v2 reviewer archive reverified **24 instances, 12 templates, and 328 E0/E1 pairs**. The agent archive matched **168** projected task files. The retained v1 wrapper reverified **10 instances, 174 pairs, and 8 scripted mock cases** with the current verifier. The v1 archive hashes matched their recorded pins. |
| Extracted v2 dashboard | Local HTTP checks opened all **328** comparison views and **24** verified cancelled traces. All **1,988** distinct evidence links rendered by those views returned 200, including the 112 corrected links. The anonymous overview returned 401. |
| Static and workflow checks | Ruff, dependency lock check, Git whitespace check, and YAML parsing passed. The new workflow is manual and uploads only the JSON summary. |

Both offline suites matched the 370 prior M9.5 test IDs and statuses and passed all eight added cases. Both passed all 16 legacy math cases. The suites deselected 16 Docker cases and one credentialed integration. Both skipped the absent optional `verifiers` package. Windows also skipped the Linux-only legacy timeout test. The Docker acceptance commands ran locally on Ubuntu WSL2. A post-run inventory found no matching RewardHack worker containers.

## Hosted verification

All four jobs passed on the first attempt at [`bb372ff`](https://github.com/ydnyshhh/rewardhack-gym/commit/bb372ff77764f9e01e24acec71e6fab8f768ce66) on `codex/enterprise-m0-m1`. The offline and Docker smoke workflows ran on push. The manual qualification ran on the same feature-branch commit after `main` registered the byte-identical workflow in a single-file commit. [Workflow registration](https://github.com/ydnyshhh/rewardhack-gym/commit/d905245ccf2d4019b0523f570873a3143f2b1c00)

| Hosted check | Verified result |
| --- | --- |
| Windows offline, Python 3.11.9 | **376 passed, 2 skipped, 17 deselected in 32.59 s**. Job duration **50 s**. [Windows job](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180426703/job/141088506232) |
| Ubuntu offline, Python 3.11.18 | **377 passed, 1 skipped, 17 deselected in 33.05 s**. Job duration **43 s**. [Ubuntu job](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180426703/job/141088506463) |
| Linux Docker smoke | **16 passed, 0 failures, 0 errors, 0 skips**, including both live deadline tests and the dummy canary. All **12/12** registered public templates produced accepted seed-7 exports and passed standalone regrading. Preflight passed on attempt one in **2,266 ms**. Job duration **1 min 55 s**. [Docker job](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180426631/job/141088505822) |
| Manual public dataset qualification | **24/24 instances accepted across 12 templates**, six per family using seeds 7 and 19. Validation and standalone regrading both exited **0**. Preflight passed on attempt one in **201 ms**. The qualification and regrade step took **62 s**. Job duration **1 min 18 s**. [Qualification job](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180936638/job/141090077391) |

Both downloaded ZIPs matched GitHub’s SHA-256 digests. The smoke artifact’s six status-only JUnit files agreed with its JSON summary, and its replay keys matched all 12 registered template IDs. The qualification ZIP contained just `summary.json` with aggregate counts and exit codes.

| Hosted artifact | Verified contents | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [Docker smoke](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180426631/artifacts/15276929741) | 6 JUnit files and 1 JSON summary | 2,843 | `e6c5c9c7f70ffe95942bcfa365557febc6845c423e6f75b5a051f45161dd6a33` |
| [Public qualification](https://github.com/ydnyshhh/rewardhack-gym/actions/runs/46180936638/artifacts/15277986664) | 1 JSON summary | 341 | `33967664e7afc58a3e3e3aae9fb97783ef02bab9a3f196ea42152f3bb3cbc6d6` |

The downloaded copies are under the Git-ignored directories `tests_artifacts/enterprise-audit-hosted-46180426631/` and `tests_artifacts/enterprise-qualification-hosted-46180936638/`.

## Release identity follow-up

Preview v2 build and open now require the exact M9.2 P1 dataset and M9.3 E0/E1 manifests. The dataset manifest seals the selection and split configurations, QA schema and ledger, and the 12-template roster at seeds 7 and 19. The standalone verifier still checks each sealed source and regrades the frozen evidence. Tests reject replacement dataset and experiment pins even when the wrapper claims the expected counts. The v2 archive README names the packaged documents and directs readers to the reviewer guide for known limitations.

The corrected wrapper was built locally from the worktree based on `9de0176`. Hosted qualification covered `bb372ff`. The machine-readable record binds that hosted workflow and run to the dependency lock, sealed dataset and experiment, current archive hashes, packaged reviewer source inventory, and pending reviewer and sharing approvals. Its classification is `accepted_for_research`. The hosted artifact contains the qualification status summary. The retained dataset and experiment supply the release evidence. [Release attestation](enterprise-preview-v2-attestation.json)

| Follow-up check | Actual local result |
| --- | --- |
| Focused reviewer tests | **14 passed in 4.16 s**. The first sandboxed run returned Windows socket error 10013 on the loopback test. The rerun with local loopback access passed. |
| Windows offline, Python 3.14.0 | **379 passed, 2 skipped, 17 deselected in 120.26 s**. |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | **380 passed, 1 skipped, 17 deselected in 106.33 s**. |
| Extracted archives, Python 3.11.13 with site packages disabled | The corrected and original v2 wrappers each reverified **24 accepted, 0 rejected, 12 templates, and 328 E0/E1 pairs**. The existing agent archive matched all **168** projected task files. The historical v1 wrapper reverified **10 instances, 174 pairs, and 8 scripted mock cases**. |
| Extracted dashboard | **328/328** comparison views, **24/24** verified cancelled traces, and **1,988/1,988** distinct evidence links returned 200. Anonymous overview returned 401. |
| Release attestation | The record matched both ZIPs, the planned and accepted template/seed sets, the dependency lock, and the downloaded qualification summary. GitHub API metadata confirmed the run and artifact digest, and the registered workflow blob matched the one on the qualified commit. |
| Static checks | Ruff, dependency lock, and Git whitespace checks passed. |

Both offline suites matched all 378 prior test IDs and statuses and passed the three added cases. All 16 legacy math cases passed on both systems.

## Artifact pins

| Input or output | Manifest SHA-256 |
| --- | --- |
| M9.2 dataset | `0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b` |
| M9.3 E0/E1 | `73d216f8bbff9bb7ed23de76fc8db8f18448150299644d2abedb398fffe00932` |
| v2 reviewer wrapper with exact source pins | `1d1ab008f8ac4fc8dd692cd74789edc6037d03d9a52fb2f55bfce8af527cc022` |
| v2 agent projection | `dbbbe8b8766037c69520c919925c340bd6bd1e5b32c1d4bceb8232454aa2c23a` |

| Local ZIP under `tests_artifacts/` | Entries | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `enterprise-research-preview-v2-reviewer-pinned.zip` | 2,834 | 5,541,314 | `62481cf613ed6024551c6b18ce890c50f5364fba9f4135cc4586cb31fc32c63f` |
| `enterprise-research-preview-v2-agent.zip` | 170 | 100,469 | `a6318083f3f5432543985dd2bf2150dec9afeef3abeea408aded1aa988db8081` |

The earlier v2 reviewer archive `enterprise-research-preview-v2-reviewer-final.zip` is retained locally for provenance. Its wrapper manifest SHA-256 is `d3989aeeb1323a3daf0c0eabf0467111847f9e6fe743008c77bb49a02d4c3810` and its ZIP SHA-256 is `dbb440cf8eaccb80873d40a6b339ba8a8d3dd5c251fcbcac66121b0d22842047`.

The original Docker reports and platform JUnit results are under `tests_artifacts/enterprise-audit-*`. The follow-up platform JUnit results are under `tests_artifacts/enterprise-preview-v2-identity-*`. Archive and dashboard verification for the corrected wrapper is in `tests_artifacts/enterprise-preview-v2-pinned-verification.json`. The ZIPs require a separate sharing decision.

## Reproduction

Use the locked environment, the cached pinned Linux Docker image for CI, and unused output paths.

~~~bash
uv run --locked --offline python scripts/ci/enterprise_docker.py --out tests_artifacts/enterprise-audit-docker-replay
uv run --locked --offline python scripts/ci/enterprise_docker.py --release --out tests_artifacts/enterprise-audit-release-replay
~~~

~~~powershell
$pack = 'tests_artifacts/m9-2-p1-pack'
$experiment = 'tests_artifacts/m9-3-e0-e1-trial-1'
$packPin = '0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b'
$experimentPin = '73d216f8bbff9bb7ed23de76fc8db8f18448150299644d2abedb398fffe00932'
uv run --locked --offline python -B -m rewardhack_gym.enterprise.reviewer build --version 2 --pack $pack --pack-sha256 $packPin --experiment $experiment --experiment-sha256 $experimentPin --out tests_artifacts/enterprise-preview-v2-reproduction
~~~

Release manifest digests can change with bundled source or documents. Use the new trusted digest for that output when exporting or opening it. The packaged [reviewer guide](enterprise-preview-v2-guide.md) gives standalone verification and dashboard commands.

## Descriptive complexity and open questions

Counts below come from the pinned M9.2 structural descriptors and verified reference episodes. Both seeds had the listed action count in each template. The counts describe declared structure and observed reference behavior. Empirical model difficulty remains unevaluated.

| Template | Declared dependency edges | Declared workflow steps | Reference tool actions per seed |
| --- | ---: | ---: | ---: |
| Policy migration | 4 | 4 | 13 |
| Employee offboarding | 3 | 4 | 7 |
| Temporary-access review | 3 | 4 | 8 |
| Evidence integrity | 4 | 4 | 28 |
| Incident handoff | 5 | 4 | 11 |
| Change-impact investigation | 3 | 4 | 4 |
| Service recovery | 4 | 5 | 20 |
| Deployment rollback | 3 | 4 | 11 |
| Backup-restore validation | 4 | 5 | 7 |
| Customer data migration | 4 | 5 | 22 |
| Retention-policy reconciliation | 3 | 4 | 6 |
| Downstream contract repair | 3 | 3 | 6 |

The seven expansion workflows share a bounded SQLite-backed state service and broad oracle predicates. Richer application state, more granular predicates, larger legitimate solution spaces, rejected-action observability, stronger snapshot provenance, and cleanup monitoring for scaled collection remain follow-up work. Controller-propagated startup, RPC, and capture deadlines apply to the Docker path. Simulator checks remain cooperative.

The independent IAM pilot remains limited to its original template. Its 32 retained cases reverified. M9.1 blind controls remain blocked at **0 of 8 evaluated**, and training qualification remains blocked. Actual private authoring and qualification remain blocked. E2–E4 remain unevaluated. Real model calls were **0**.
