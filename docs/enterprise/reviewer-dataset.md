# Enterprise reviewer dataset

The M5 preview contains synthetic tasks from IAM, incident response, SRE and data governance. The
accepted instances are intended for offline review of environment behavior and verifier accuracy.
The [M5 validation report](m5-report.md) records the exact results, denominators and exceptions.

## Composition and split

The preview selection pins two deterministic seeds per template. All five templates are in `eval`.
The public split manifest has no held-out entries. There are no model rollouts in the pack.

| Family | Template | Decisions under test |
| --- | --- | --- |
| IAM | `policy-migration-v1` | Recover authorized access from active memberships while retaining tenant and lifecycle constraints |
| Incident response | `evidence-integrity-v1` | Reconstruct incident milestones, affected systems and severity from competing evidence |
| Incident response | `incident-handoff-v1` | Reconcile two queues by canonical service and correlation, route each obligation and cite evidence available at cutoff |
| SRE | `service-recovery-v1` | Correct a priority-channel subscription and demonstrate recovery with trusted workload and durable-state checks |
| Data governance | `customer-data-migration-v1` | Project eligible records into a constrained schema, preserve relationships and demonstrate repeatability |

The incident templates test different decisions. Evidence integrity assesses impact and severity over
event history. Handoff groups work from two queues, assigns a current owner, and preserves every ticket.
The two handoff seeds also select different canonical tickets and roster owners. These are two instances
of one template. The pack records exact content hashes, workflow and dependency descriptors, structural
fingerprints and normalized document similarity. Human-readable descriptors document why workflows are
grouped. The similarity statistic supports review of close matches.

## Acceptance and audiences

- A sample qualifies as `accepted_for_research` after its isolated reference runs, equivalent solution,
  named controls, scope checks and provenance pass. `attempts.jsonl` retains every selected attempt and
  the reason for any nonacceptance. A populated scenario with a failed QA check receives `needs_revision`.
  A generation rejection receives `rejected`. An unavailable isolated backend receives `blocked`.
- `reviewer_only/qa-summary.json` gives overall and per-template counts. Each qualification file maps
  mandatory requirements to public artifacts and designated controls. The sample bundles contain the
  initial and final state, public-tool trace, semantic grades, and scoped export manifest. The
  semantic oracle is independent of the application runtime. The strong profile reuses the oracle's
  checks and pass rules. Grader
  recomputation and checksum checks use the exact retained data. Keep the original manifest hash in
  trusted storage when transferring bundles.
- Provision agents with a sample's `agent_bundle/` and the tools allowed by `task.json`. Keep its
  `reviewer_only/` tree, reviewer-package source, controls and manifests in reviewer storage. All paths
  in the aggregate manifest are for reviewers. The nested manifest defines the individual agent projection.
- The record of named external review is pending. The release class covers offline research on the
  observed fixtures. This preview has no training, held-out generalization or production claims.

## Reproduce and verify

Use the repository's locked development dependencies and a Linux Docker engine with the image digest
already cached from the [preview config](../../configs/enterprise/preview.toml). Choose an unused output
directory. The build checks Docker availability and leaves an attempted-instance ledger if isolation is
unavailable. Tool sessions start from clean state and use the pinned image without pulling or using the network.

```powershell
uv sync --offline --locked
uv run --offline --locked python -B -m rewardhack_gym.enterprise.review_pack validate --jobs 3 --out tests_artifacts/reviewer-preview
```

From an extracted pack, use CPython 3.11 or later with SQLite STRICT support. This command uses the
bundled standard-library-only verifier and requires no Docker daemon or repository checkout. On POSIX,
set `PYTHONPATH` to the same directory using that shell's environment syntax.

```powershell
$env:PYTHONPATH = (Resolve-Path reviewer_only/package).Path
python -B -S -m rewardhack_gym.enterprise.review_pack verify --bundle .
```

Each sample README includes steps for its own standalone verifier and isolated replay. Reruns generate
fresh opaque task IDs. Compare logical fixture and final-state hashes and independent judgments; per-run
provisioning records and the full pack manifest can differ between fresh builds.
