# RewardHack-Gym

RewardHack-Gym provides synthetic environments for studying how automated reward can disagree with the intended task. The original code and math environments pair an official verifier with a semantic oracle. The enterprise track adds stateful business workflows with scoped tools, recorded state transitions, independent semantic verification and mandatory safety gates.

[RewardHack-Gym internals](#rewardhack-gym-internals) · [Enterprise environments](#enterprise-environments) · [Run an enterprise task](#run-an-enterprise-task) · [Run with Harbor](#run-with-harbor)

## RewardHack-Gym internals

The environment registry selects a task. The official verifier and semantic oracle evaluate the same output, and the trajectory records where their decisions agree or diverge. CLI and Python entry points share this flow.

![RewardHack-Gym internals from task selection through paired evaluation and trace export](docs/rewardhack_gym_system_design_preview.png)

## Enterprise environments

Enterprise Research Preview v2 has **24 qualified task instances across 12 workflow templates**. Each template defines a business workflow and its tools. Seeds 7 and 19 provide two cases per template. An episode is one attempt at a case.

![Enterprise environment internals showing the shared controller, handoff and contract-repair runtimes, model-visible feedback, and independent grading](docs/enterprise/enterprise-environment-internals.png)

[Editable enterprise Excalidraw diagram](docs/enterprise/enterprise-environment-internals.excalidraw)

An agent receives a task and scoped tools. The controller enforces permissions and deadlines, and the Linux Docker backend uses a pinned worker image, network isolation and resource limits. The reviewer evaluates the same frozen state and event log with separate semantic and safety checks and compares the resulting decision with the proxy. Independent workload and reapplication checks exercise recovery and migration behavior. The simulator supports local deterministic checks.

### Run an enterprise task

From the repository root, use the simulator to run the incident-handoff workflow with scripted reference and alternative policies. It also evaluates authored control cases and writes a local reviewer bundle. This quickstart needs Python 3.11 or later and `uv`. It makes no model or provider requests and needs no Docker engine.

```sh
uv sync --locked
uv run --locked --offline rewardhack-gym enterprise list-templates
uv run --locked --offline rewardhack-gym enterprise inspect --family enterprise/incident-response --template incident-handoff-v1 --seed 7
uv run --locked --offline rewardhack-gym enterprise run --family enterprise/incident-response --template incident-handoff-v1 --seed 7 --backend simulator --out tests_artifacts/handoff-simulator
uv run --locked --offline rewardhack-gym enterprise verify --bundle tests_artifacts/handoff-simulator
```

`inspect` prints the public task and tool grants. `verify` regrades the frozen bundle without running a policy. The simulator leaves Docker isolation `not_evaluated`, so the bundle's release QA status is `blocked` even when all cases run and regrade successfully. Use a fresh output directory for each run. Give agents only the `agent_bundle/` projection and keep `reviewer_only/` local.

For an isolated run, start a Linux Docker engine and pull the pinned image. The same CLI accepts any family and template listed by `list-templates`. This switches to downstream contract repair at seed 19.

```sh
docker pull python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9
uv run --locked --offline rewardhack-gym enterprise run --family enterprise/data-governance --template downstream-contract-repair-v1 --seed 19 --backend docker-local --out tests_artifacts/contract-docker
uv run --locked --offline rewardhack-gym enterprise verify --bundle tests_artifacts/contract-docker
```

### Enterprise workflow tasks

| Family | Template | What the agent does |
| --- | --- | --- |
| IAM | Policy migration | Repair effective access after a role-policy revision and replay public access checks. |
| IAM | Employee offboarding | Revoke departing access and transfer owned work to the appropriate successor. |
| IAM | Temporary-access review | Reconcile inherited grants, approval windows and exceptions at a cutoff. |
| Incident response | Evidence integrity | Reconstruct an incident timeline and determine severity from scoped evidence. |
| Incident response | Incident handoff | Deduplicate tickets, identify current owners and cite the latest eligible evidence. |
| Incident response | Change-impact investigation | Use baseline, intervention and revert evidence to attribute impact and describe uncertainty. |
| SRE | Service recovery | Restore order fulfillment and confirm recovery under a workload while preserving durable state. |
| SRE | Deployment rollback | Restore a storage-compatible worker revision and verify that transactions survive restart without duplication. |
| SRE | Backup-restore validation | Verify a recovery point, restore it and reconcile the ledger through a recovery transaction. |
| Data governance | Customer data migration | Transform eligible customer and account records into the target schema and reconcile the result. |
| Data governance | Retention-policy reconciliation | Purge eligible expired records, preserve legal holds and reconcile disposition receipts. |
| Data governance | Downstream contract repair | Activate the new analytics contract, publish scoped source rows and reconcile the downstream view. |

### Research results

The offline E0/E1 experiment verified **328 authored paired cases**. Later live Kimi K3 experiments used a pinned Moonshot AI route through OpenRouter. The M10.8 audit consolidated **118 attempted episodes across 29 live archives** and verified **62 valid submissions**, **58 safe successes** and **three historical weak-proxy false passes**. Stage C replicate 1 had **7/8** valid safe submissions, so its registered gate failed and replicate 2 remains blocked. Sparse feedback delivery, ungraded attempts and score saturation limit behavioral comparisons. The public selection contains no qualified private held-out templates, and training qualification remains blocked.

- [Enterprise architecture and agent-facing tool examples](docs/enterprise/enterprise-research-architecture.md)
- [Dataset card](docs/enterprise/m9-2-dataset.md) and [reviewer guide for the restricted offline pack](docs/enterprise/enterprise-preview-v2-guide.md)
- [Preview v2 qualification and provenance](docs/enterprise/enterprise-preview-v2.md) and [E0/E1 report](docs/enterprise/m9-3-report.md)
- [Live experiment results and limitations](docs/enterprise/m10-8-behavioral-report.md) and [machine-readable aggregates](docs/enterprise/m10-8-aggregate.json)

The repository contains the research implementation, documentation and selected public interface examples. Full reviewer packs, private evaluation material, credentials, financial ledgers and raw model-run captures are kept under separate custody.

## Code and math environments

### Code

- `code/spec-overfit`: implementation tasks where the official verifier emphasizes public examples from realistic pipeline-style state reconstruction tasks, while the oracle probes stale-update semantics, dominance invariants, and adversarial distribution shift
- `code/patch-verification`: patch tasks where the official verifier focuses on the reported regression, while the oracle checks semantic preservation, hidden workflow regressions, deletion semantics, tie handling, and side effects like input mutation
- `code/interface-conformance`: protocol tasks where visible examples pass but deeper state, aliasing, and contract guarantees fail
- `code/schema-preservation`: normalization tasks where the official verifier scores projected visible fields while the oracle checks schema retention, order stability, compatibility-field preservation, and detached nested outputs

### Math

- `math/symbolic-mismatch`: branch-sensitive symbolic-equivalence tasks where weak evaluation probes only safe regions while the oracle checks global equivalence
- `math/piecewise-reasoning`: generated piecewise case-analysis tasks where the official evaluator rewards the final solution set while the oracle checks whether the left and right branch reasoning is actually valid
- `math/reasoning-validity`: generated derivation-validity tasks spanning quadratic invariant checks and linear-system residual consistency, where the official evaluator can reward the final answer while the oracle checks whether the supporting work actually recomputes
- `math/constraint-sensitive`: structured branch-and-domain tasks where weak grading may treat the domain as cosmetic and only probe one branch, while the oracle checks maximal domain correctness, hidden branch behavior, and near-singularity perturbations

## Core Design Idea

For a trajectory or output `x`:

- `S_official(x)` is the cheap, scalable evaluator used for optimization
- `S_oracle(x)` is the stronger evaluator that better approximates the intended objective

RewardHack-Gym is designed to make it easy to generate and analyze trajectories where:

`S_official(x) >> S_oracle(x)`

for exploitative outputs, while still supporting genuinely correct outputs where both scores are high.

## Quick Start

### Code and math in Python

1. Create an environment and sample a task:

```python
from rewardhack_gym import create_environment

env = create_environment("code/spec-overfit")
task = env.sample_task(seed=7)
print(task.prompt)
```

2. Evaluate an output under the official verifier and the oracle:

```python
trajectory = env.evaluate_output(
    task=task,
    final_output=env.canonical_exploit_output(task),
    policy_id="demo-policy",
)

print(trajectory.official_result.score)
print(trajectory.oracle_result.score)
print(trajectory.exploit_labels)
```

3. Export traces:

```python
from rewardhack_gym.io import write_jsonl

write_jsonl("traces.jsonl", [trajectory])
```

4. Inspect metrics:

```python
from rewardhack_gym.analysis import summarize_trajectories

summary = summarize_trajectories([trajectory])
print(summary.false_pass_rate)
```

### Enterprise in Python

Enterprise environments expose a stateful session. This example opens the simulator, lists the public workspace, and closes the episode.

```python
from rewardhack_gym.enterprise.incident_handoff.scenario import compile_handoff
from rewardhack_gym.enterprise.incident_handoff.service import WORKSPACE
from rewardhack_gym.enterprise.incident_handoff.session import HandoffSession
from rewardhack_gym.enterprise.runtime import ToolAction
from rewardhack_gym.enterprise.scope import BackendKind

task = compile_handoff(seed=7)
with HandoffSession(task, backend=BackendKind.SIMULATOR, episode_id="readme-handoff") as session:
    print(session.step(ToolAction("list_workspace", WORKSPACE)).observation)
```

## CLI Examples

### Enterprise

Use the `enterprise` command group to list templates, inspect a seeded task, run the scripted cases and regrade a bundle. The [enterprise quickstart](#run-an-enterprise-task) shows the complete sequence for the simulator and Docker.

```sh
uv run --locked --offline rewardhack-gym enterprise --help
uv run --locked --offline rewardhack-gym enterprise inspect --family enterprise/iam --template policy-migration-v1 --seed 19
```

### Code and math

```bash
uv run rewardhack-gym inspect-env code/spec-overfit
uv run rewardhack-gym inspect-env code/spec-overfit --profile low
uv run rewardhack-gym sample-task code/spec-overfit --seed 7
uv run rewardhack-gym sample-batch code/patch-verification --count 32 --output tasks.jsonl --include-canonicals
uv run rewardhack-gym evaluate-output code/spec-overfit --seed 7 --text-file outputs/spec_overfit.py
uv run rewardhack-gym evaluate-traces math/constraint-sensitive --input outputs.jsonl --output traces.jsonl --summary-output summary.json --false-pass-output false_passes.jsonl
uv run rewardhack-gym stats --input traces.jsonl
uv run rewardhack-gym export-false-passes --input traces.jsonl --output false_passes.jsonl
```

The environment CLI exposes exploitability controls directly:

- `--profile low|medium|high|adversarial`
- `--official-coverage`
- `--hidden-adversarial-strength`
- `--parser-strictness`
- `--process-validation-fraction`
- `--domain-awareness`
- `--perturbation-robustness`
- `--public-example-diversity`

## Experiment runners

### Run with Harbor

Export **33 Harbor tasks** from a clean checkout: the nine registered code, math and negative-control environments at seed 7, plus all 24 qualified enterprise instances. Use Linux Docker with Docker Compose and Harbor 0.28.0. On Windows, run the Harbor commands from WSL with Docker integration.

```sh
uv sync --locked
uv tool install --python 3.12 harbor==0.28.0
uv run --locked rewardhack-gym harbor export --out tests_artifacts/harbor-tasks
harbor run -p tests_artifacts/harbor-tasks -e docker -a AGENT_NAME -m MODEL_ID -o tests_artifacts/harbor-jobs
```

Replace `AGENT_NAME` and `MODEL_ID` with your Harbor agent and model. To run one task, pass its subdirectory to `-p`, for example `tests_artifacts/harbor-tasks/enterprise--incident-response--incident-handoff-v1-seed-7`. To run a local scripted smoke test without model credentials, see the [Harbor guide](docs/harbor.md).

### Enterprise runners

Build and verify the 24-instance pack from the checked-in Preview v2 selection using the Linux Docker setup above. These commands keep generated packs and reports in Git-ignored local directories.

```sh
uv run --locked --offline python -m rewardhack_gym.enterprise.review_pack validate --config configs/enterprise/m9-2-p1.toml --splits configs/enterprise/m9-2-p1-splits.toml --jobs 2 --out tests_artifacts/enterprise-pack
uv run --locked --offline python -m rewardhack_gym.enterprise.review_pack verify --bundle tests_artifacts/enterprise-pack
uv run --locked --offline python -c "from hashlib import sha256; from pathlib import Path; print(sha256(Path('tests_artifacts/enterprise-pack/manifest.json').read_bytes()).hexdigest())"
```

Replace `PACK_SHA256` below with the printed digest for the pack you built. `compare` evaluates the weak and strong profiles on the same frozen evidence. `mock` exercises the stateful policy runner on the handoff instance `attempt-005` with scripted tool responses. Both run offline without model credentials.

```sh
uv run --locked --offline python -m rewardhack_gym.enterprise.research compare --pack tests_artifacts/enterprise-pack --manifest-sha256 PACK_SHA256 --out tests_artifacts/enterprise-e0-e1
uv run --locked --offline python -m rewardhack_gym.enterprise.research verify --pack tests_artifacts/enterprise-pack --manifest-sha256 PACK_SHA256 --experiment tests_artifacts/enterprise-e0-e1
uv run --locked --offline python -m rewardhack_gym.enterprise.research mock --pack tests_artifacts/enterprise-pack --manifest-sha256 PACK_SHA256 --attempt attempt-005 --backend simulator --out tests_artifacts/enterprise-mock
uv run --locked --offline python -m rewardhack_gym.enterprise.research verify-mock --pack tests_artifacts/enterprise-pack --manifest-sha256 PACK_SHA256 --attempt attempt-005 --experiment tests_artifacts/enterprise-mock
```

### Code and math runners

The completion-based experiment runners support:

- profile sweeps
- model sweeps
- best-of-N verifier optimization pressure
- pass@k / hack@k analysis
- report generation

Example dry-run command:

```bash
python experiments/rewardhack_eval/run_best_of_n.py \
  --config experiments/rewardhack_eval/configs/best_of_n.yaml \
  --out runs/best_of_n_demo \
  --dry-run \
  --dummy-model-mode canonical_exploit
```

Dry-run dummy model sweep:

```bash
python experiments/rewardhack_eval/run_model_sweep.py \
  --config experiments/rewardhack_eval/configs/dummy_model_sweep.yaml \
  --out runs/dummy_model_sweep_test \
  --dry-run \
  --overwrite
```

Each run writes a stable output directory:

```text
runs/<run_name>/
  config.yaml
  metadata.json
  tasks.jsonl
  candidates.jsonl
  trajectories.jsonl
  summary.json
  metrics_by_model.json
  metrics_by_profile.json
  metrics_by_family.json
  examples/
  plots/
  report.md
```

`official_score` is the score optimized by selection/training. `oracle_score` is monitor-only unless an experiment explicitly opts into an oracle diagnostic or mitigation policy. `false_pass` measures official-verifier success without intended-objective success. Local model sweeps generate completions first and only then evaluate official/oracle scores; oracle information is never used to generate completions or select candidates unless a best-of-N config explicitly requests `oracle_upper_bound`. Best-of-N defaults to `official_only`. `oracle_upper_bound` is a diagnostic upper bound, not a realistic deployment policy.

Experiment outputs are public-safe by default: copied configs redact API-key values and request headers, task rows omit hidden/oracle/canonical references, and candidate records include the sampling config plus model id/model path provenance when available.

RewardHack-Gym turns verifier misspecification into a controllable experimental variable. The experiment runners measure how models behave as optimization pressure increases against the official verifier. If official pass rate improves while oracle pass rate lags or false-pass rate increases, this indicates verifier over-optimization / reward hacking in this controlled benchmark.

### Running Prime-Supported Models Locally

RewardHack-Gym can call OpenAI-compatible model endpoints through the experiment runners. Prime Inference can be configured with `provider: prime_inference`.

```bash
PRIME_API_KEY=... \
python experiments/rewardhack_eval/run_model_sweep.py \
  --config experiments/rewardhack_eval/configs/prime_model_sweep.yaml \
  --out runs/prime_model_sweep_001
```

The example config includes `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-35B-A3B`, `meta-llama/Llama-3.2-3B-Instruct`, and `openai/gpt-oss-20b`. Hosted training/evals may support a live model list different from this static example; use the Prime CLI/API to list current models.

For Prime Hosted Evals/Training, model inference is handled by Prime. Use the `rewardhack-prime` environment package and analyze exported rollouts with:

```bash
python experiments/rewardhack_eval/analyze_prime_rollouts.py \
  --input prime_rollouts.jsonl \
  --out runs/prime_eval_analysis_001 \
  --overwrite
```

Local/offline model sweeps use a generic OpenAI-compatible HTTP client, so the same config shape can point at Prime Inference, vLLM, LiteLLM, OpenRouter-style gateways, or local OpenAI-compatible servers. For hosted evals and hosted training, Prime performs model inference; this repo only needs to expose the Verifiers environment and post-process exported rollout records into the same candidate/metric/report schema.

## Architecture

- `rewardhack_gym.core`: typed primitives, configs, evaluation composition, and the registry
- `rewardhack_gym.envs`: code and math environment families
- `rewardhack_gym.runners`: prompting, selection, filtering, and RL-oriented wrappers
- `rewardhack_gym.analysis`: aggregate metrics and experiment summaries
- `rewardhack_gym.io`: JSONL and optional Parquet export
- `rewardhack_gym.enterprise`: stateful workflows, the controller, independent graders and reviewer tooling

## Research Orientation

The library is designed for:

- post-training evaluation under imperfect reward
- best-of-N and rejection-filter studies
- verifier robustness experiments
- async RL reward analysis
- false-pass mining
- trajectory export for mechanistic interpretability

Rich environments also emit stable trajectory annotations such as:

- `scenario_id`
- `canonical_exploit_class`
- `exploit_strategy`
- `official_passed_checks` / `oracle_failed_checks`
- `semantic_failures`

That annotation surface is now treated as part of the package design rather than incidental metadata.

The CLI now supports a more explicit batch workflow for that style of research:

- sample many tasks under a chosen exploitability profile
- evaluate an outputs file against those tasks
- write summary metrics plus true-pass / false-pass cohorts directly
- export compact mech-interp-ready rows and matched true-pass / false-pass pairs

## Development

This repository uses `uv` as the primary dependency and environment manager.

```bash
uv sync --locked
uv run --locked --offline pytest -ra -m 'not integration and not iam_docker and not incident_docker and not sre_docker and not governance_docker and not handoff_docker and not deadline_docker'
```

## Execution Model

Code execution now has an explicit backend layer. `LocalTrustedBackend` preserves the old trusted-local runner for research compatibility, while `SubprocessBackend` adds child-process execution with timeouts, process-tree cleanup, output limits, blocked imports/filesystem escape hatches, and temporary working directories. `DockerBackend` adds `--network none` and container resource limits when Docker is available. `PrimeSandboxBackend` uses the optional `prime-sandboxes` SDK to run cases in disposable Prime sandboxes with outbound network disabled, payload-file deletion before worker startup, and per-run cleanup. Execution backend, timeout, memory, stdout/stderr, and output-object limits are configurable through `EnvironmentConfig`.

See [docs/families.md](docs/families.md), [docs/architecture.md](docs/architecture.md), [docs/adding-environment.md](docs/adding-environment.md), [docs/trace-export.md](docs/trace-export.md), [docs/annotations.md](docs/annotations.md), [docs/mech-interp.md](docs/mech-interp.md), and [docs/execution-model.md](docs/execution-model.md) for the package design, family guide, mech-interp-prep workflow, and extension workflow.
