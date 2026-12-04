# Running RewardHack-Gym with Harbor

The adapter produces native local Harbor tasks for every public RewardHack-Gym environment. It uses both registries:

| Environments | Exported tasks | Submission |
| --- | ---: | --- |
| Four code, four math, one negative control | 9 at seed 7 | Write the complete answer to `/app/submission.txt` |
| Twelve enterprise workflow templates | 24 at seeds 7 and 19 | Complete the workflow through the tool client and call its scoped `submit` |

## Export and run

Run these commands from the repository root on Linux or WSL. Docker must be in Linux container mode with Docker Compose. The pinned Python image and the locked SymPy wheels used by the math verifier may be downloaded on the first build.

```sh
uv sync --locked
uv tool install --python 3.12 harbor==0.28.0
uv run --locked rewardhack-gym harbor export --out tests_artifacts/harbor-tasks
```

Pass the dataset directory or one task directory to Harbor. Supply an agent and model supported by your Harbor installation.

```sh
harbor run -p tests_artifacts/harbor-tasks -e docker -a AGENT_NAME -m MODEL_ID -o tests_artifacts/harbor-jobs
harbor run -p tests_artifacts/harbor-tasks/math--symbolic-mismatch-seed-7 -e docker -a AGENT_NAME -m MODEL_ID -o tests_artifacts/harbor-jobs
```

For a smaller export, use `--environment` with a registry ID. Repeat the flag to select several. Choose a new output directory for each export.

```sh
uv run --locked rewardhack-gym harbor export --out tests_artifacts/harbor-selected --environment code/schema-preservation --environment enterprise/sre/service-recovery-v1
```

The enterprise prompt points Harbor agents to `/app/task.json` and `/app/tool_schema.json`. The agent invokes the actual scoped business tools through the terminal client. Read evidence using the granted tools, and use the submit action to freeze the episode.

## Scripted smoke run

Use a separate export containing the built-in reference solutions. Keep this directory out of benchmark distributions and use the default exporter when evaluating a model.

```sh
uv run --locked rewardhack-gym harbor export --out tests_artifacts/harbor-smoke --include-solutions
LITELLM_LOCAL_MODEL_COST_MAP=True harbor run -p tests_artifacts/harbor-smoke -e docker -a oracle -n 2 -o tests_artifacts/harbor-jobs
```

## Scoring and isolation

- Harbor's scalar reward is binary. Legacy tasks use the existing oracle pass. Enterprise tasks require a submitted episode, a passing semantic oracle, and passing mandatory safety gates.
- The trial's verifier logs contain `rewardhack-result.json` with the original official and oracle scores for legacy tasks and the weak proxy, strong proxy, oracle, safety and termination for graded enterprise tasks. Keep these results alongside Harbor's scalar reward when measuring false passes.
- A fresh, network-disabled Harbor verifier receives the declared artifact. The legacy answer is data. Code evaluation uses the existing bounded subprocess worker under an unprivileged Linux UID in that verifier.
- The enterprise agent container receives the public task and its tool client. The Compose sidecar runs the business simulator in a separate container and retains the trusted capture. Harbor collects the capture directly from that service. The separate verifier checks snapshot provenance and uses the existing semantic graders, including the SRE workload and data-migration repeat checks.
- The Harbor adapter uses Docker to isolate the agent, enterprise simulator, and verifier. Enterprise action limits and the business session's wall limit are enforced by the original controller. Harbor also applies its own agent timeout, and tracks model calls and tokens through its chosen agent. Use the native enterprise runner for reproducing provider campaigns, token profiles, and Docker qualification results.

Harbor's task directories, Compose sidecars, artifact transfer and separate verifier are described in the [Harbor task configuration reference](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/tasks/configuration.mdx).
