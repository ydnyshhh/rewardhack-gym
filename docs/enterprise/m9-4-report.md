# M9.4 — Private structural held-out readiness

**Status** P0–P2 passed for the dummy-only rehearsal. Starting checkout `fc5c603200570342e28aab061ff3885db415cac4` on `codex/enterprise-m0-m1`. The retained M9.2 pack has 24 research instances across 12 `eval` templates. The qualified private set contains **zero templates** and E4 remains `not_evaluated`. [M9.2 dataset card](m9-2-dataset.md) · [M9.3 baseline](m9-3-report.md)

## P0 · Split and custody contract

The standalone readiness checker accepts a versioned JSON document with purpose `dummy_readiness` and one dummy template. The entry has an opaque ID, family, one primary `heldout` assignment, two distinct dummy seeds, a declared structure, separately pinned source and grader versions and bytes, and a structural review record. The checker reads the dummy source and grader as bytes. The role labels and timestamps simulate the custody workflow.

- **Author.** Supplies the dummy manifest, the source and grader pins, and the four structural dimensions. The restricted manifest stays outside the agent, reviewer preview, and published benchmark registry.
- **Independent reviewer.** Records a rationale for the mechanism, root condition, dependency edges, and workflow. The review is bound to the SHA-256 of the entire comparison catalog. The catalog includes all 12 M9.2 templates and any additional exposed structures the operator declares. The checker normalizes case, whitespace, and dependency edge order. It rejects an exposed ID or an exact structural match regardless of seed or template name. Agreement on three of four dimensions requires a recorded near-match rationale. The review can also record other qualitative near matches. Semantic adjudication remains the reviewer's responsibility.
- **Lock custodian.** Records their identity and a UTC lock time after review in a separate receipt that binds the exact manifest bytes. The verifier receives the trusted receipt digest separately. The author, reviewer, and custodian role labels must be distinct. Authenticating people, enforcing actual storage permissions, and recording the approval of a real lock are prerequisites for private authoring and qualification.

The checker has its own module and schema. The dry run exercises the existing reviewer projection, dashboard, and Docker runtime paths.

## P1 · Dummy checks

One passing dummy manifest checked all **12** exposed templates. Separate CLI invocations returned identical status output. The local rehearsal audit records the comparison result on all four dimensions for each exposed template. The fixture's structure, source bytes, and grader bytes are placeholders for the rehearsal.

The focused checks covered wrong and multiple splits, an exposed ID collision, renamed and reseeded duplicates, additional exposed structures, an out-of-date roster digest, a near match with and without a rationale, independent review, tampered lock/manifest/source/grader bytes, missing custody fields, and a review timestamp after the lock. CLI stdout reports aggregate status. Input rejection exits 1 and emits a fixed diagnostic.

| Tested output surface | Dummy canary result |
| --- | --- |
| Agent bundle and public export | The injected marker stayed in the restricted manifest and evaluation spec. The allowlisted agent records, reloaded public export, and export manifest contained zero markers. |
| Dashboard and request log | Zero markers in the public stylesheet, anonymous responses, or captured request logs. The anonymous dashboard and evidence requests returned 401. |
| Live Docker worker | The added handoff test inspects the actual container mount list and confirms zero bind mounts, `tmpfs`-only mounts, and disabled networking. It checks the worker's fixture, the allowed response, sealed state, and event stream for the marker. A request for the reviewer-only file is rejected as out of scope. |

The live canary uses a public incident-handoff sample with a synthetic marker added to its restricted evaluation fields. The observed boundary results apply to that fixture and the tested surfaces.

### Reproduce

From the checkout with the locked dependencies installed, run:

~~~powershell
uv run --locked --offline pytest -ra tests/enterprise/test_heldout_readiness.py -m 'not handoff_docker' --basetemp=tests_artifacts/m9-4-reproduction
~~~

The CLI test writes the reviewed dummy manifest, lock receipt, source bytes and grader bytes into its `reviewer_only` fixture directory. For a direct run, point the following flags at those local files and supply the trusted lock digest:

~~~powershell
uv run --locked --offline python -B -m rewardhack_gym.enterprise.heldout_readiness --manifest $manifest --lock $receipt --lock-sha256 $pin --source $source --grader $grader
~~~

Under Ubuntu with the pinned image cached, the existing Docker harness selects the new canary via the `handoff_docker` lane.

~~~bash
uv run --locked --offline python -B scripts/ci/enterprise_docker.py --out tests_artifacts/m9-4-docker-reproduction
~~~

## P2 · Regression and handoff

The retained M9.2 pack and M9.3 experiment were verified together against dataset manifest SHA-256 `0e2d622aa86021d9bfd91668405ca120002feaca6b2c7e85449fe24a91c2a68b`. All **328** pairs recomputed with exit 0. The retained M9.1 pilot reverified **32** cases with exit 0 and reported both gates blocked.

| Check | Actual result |
| --- | --- |
| Focused Windows dummy checks | Exit 0. **16 passed, 1 deselected in 2.27 s**. The live canary is selected by Docker. |
| Windows offline, Python 3.14.0 | Exit 0. **354 passed, 2 skipped, 17 deselected in 137.37 s**. |
| Ubuntu 24.04 WSL2 offline, Python 3.11.15 | Exit 0. **355 passed, 1 skipped, 17 deselected in 118.90 s**. |
| Linux Docker 29.8.2 | Exit 0. **16 passed, 0 failures, 0 errors, 0 skips** across six lanes, including the new live canary and both deadline tests. All **5** seed-7 exports were accepted and independently regraded. Preflight passed on attempt one in **6,468 ms**. |
| Dependency lock and lint | `uv lock --check --offline` and Ruff exited 0. |

Each offline suite matched all **340** prior M9.3 test IDs and statuses, passed all **16** new offline cases, and passed all **16** legacy math cases. Both platforms skipped the absent optional `verifiers` package. Windows also skipped the Linux-only live legacy timeout case. The offline marker selection deselected the **16** Docker tests and one credentialed integration.

An initial focused run reported **14 passed, 2 failed, 1 deselected in 1.73 s**. The two canary tests used the computed `spec` property as a dataclass constructor argument. The tests now replace the evaluation object inside its stored reviewer view.

| Retained dummy evidence | SHA-256 |
| --- | --- |
| Exposed catalog | `a4d633c74de6693b7544444a0833a1bc208a2afe7ddedc1b4bf6842ae339ea1f` |
| Manifest | `fbd1e08e36d92758f01b3f0d33b56947348a3ff10e5229b87abba54be4bdac30` |
| Lock receipt | `73125c6c946021aefcaa8d41cc3907a7385c8f601d4db70cfab0287b0462dabb` |
| Source bytes | `728d00dde7dd1ed5b0c3a637f66d663f3a7ab13edefbcadfb2cc49ac76ce4d9e` |
| Grader bytes | `6ede3fa37d6339b5d5cd9f94780930c4f93ec2b73de2b201660131d6945ee437` |

The dummy files and results stay local under `tests_artifacts/`. Evidence includes `m9-4-dummy-rehearsal.json`, `m9-4-regression-audit.json`, `m9-4-retained-m93.json`, `m9-4-retained-iam.json`, the platform and focused JUnit files, and `m9-4-docker/summary.json` with its lane reports. The changed files are the [readiness checker](../../src/rewardhack_gym/enterprise/heldout_readiness.py), [focused and Docker tests](../../tests/enterprise/test_heldout_readiness.py), and this report.

**Open approvals and blockers.** Private authoring requires approval of restricted storage, named access holders, retention, and independent review before any real content is created. Qualification requires a separately approved and locked private set with independent grading and Docker evidence. Real-model E4, external distribution, and preview replacement require separate approval. M9.1 blind controls remain **blocked at 0 of 8 evaluated** and training qualification remains **blocked**. Real model calls were **0**. [M9.1 report](m9-1-report.md) · [Current release](current-release.md)
