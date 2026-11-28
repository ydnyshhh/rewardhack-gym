# Reviewer guide

This local release provides ten accepted synthetic tasks from IAM, incident response, SRE, and data
governance. It includes frozen QA evidence, E0/E1 verifier results, and a separate scripted mock
report. The dataset card describes selection and intended use. The research report explains
counts, definitions, and methods. Named external review is pending.

## Open the dashboard

Verify the ZIP digest from the maintainer's trusted handoff before running any bundled code. Extract
the verified ZIP and change to the extracted directory. Use CPython 3.11 or later with SQLite STRICT
support. Copy the outer manifest digest from the trusted handoff.
From that directory, run the following command, replacing `<trusted-manifest-sha256>`.

~~~powershell
python -B -S reviewer_only/source/open_review.py serve --bundle . --manifest-sha256 <trusted-manifest-sha256>
~~~

Open the access URL printed in the terminal. The server binds to `127.0.0.1` and verifies the
wrapper and nested evidence before it accepts requests. Keep the URL in the local reviewer session.
Stop the server with Ctrl+C. A port override is available with `--port`.

1. Review **Overview** for family counts, control coverage, and grading validity.
2. Open **Task explorer** and filter by family, template, split, difficulty, version, backend, release class, or QA status. Task pages show instructions, permitted operations, and evidence for published requirements.
3. Use **Trajectory inspector** to inspect the event sequence, tool budget, state changes, and capture hashes. Open event details for the recorded request and observation. Verified cancelled traces show rejected actions with grading withheld.
4. Use **Verifier comparison** to inspect the weak proxy, the oracle-equivalent strong profile, mandatory gates, and cited artifacts. The semantic oracle judges the application independently. The strong profile reuses its checks and pass rules. An absent required output links to its sealed capture manifest. Invalid and ungraded cases display their grading status without a score.
5. Use **QA inspector** to inspect the release decision, replay and isolation evidence, authored controls, and named-review status.
6. Use **Experiments** to inspect actual E0/E1 denominators and grouped uncertainty. The current report shows raw proxy rejections, safety-gate rejections, and independent decisions separately. The mock policy section records scripted calls and usage. E2–E4 status is shown separately.

The bundled M6 report documents the original baseline. The Experiments view reads the
current verified dataset and experiment. Failed pack attempts, when present, link from
the restricted attempt ledger to diagnostic records under `reviewer_only/diagnostics/`.

## Verify and reproduce

The same launcher accepts `verify` in place of `serve`. It checks all nested manifests and independently
regrades M5 captures and the verified experiment. The separate `export-public` command builds an
agent projection from the verified restricted bundle. `verify-public` checks that projection against
the original sample allowlists. Its `--public-sha256` flag pins its own manifest.

Each sample lives under `reviewer_only/sources/m5/reviewer_only/samples/<attempt>`. It contains a
standalone verifier, sample README, public task and retained runs. For example, start from the
extracted wrapper and verify the IAM bundle offline.

~~~powershell
$sample = (Resolve-Path 'reviewer_only/sources/m5/reviewer_only/samples/attempt-001').Path
$env:PYTHONPATH = Join-Path $sample 'reviewer_only/source'
python -B -S -m rewardhack_gym.enterprise.iam verify --bundle $sample
~~~

For fresh M8 benchmark replay, start from a clean source checkout at commit `a1b13d9a84ede32de0b5d6354e77d62d55bfa768`.
Use CPython 3.14 for the verified Windows command and a running Linux Docker engine with the already
cached image `python@sha256:2f17fc044b579bab302c2e8054d3a686e2cb9a83de48e70534b94cd8ebbe06a9`.
The enterprise validation entry points use the Python standard library.

~~~powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
uv lock --check --offline
foreach ($family in @('iam','incident_response','sre','data_governance')) {
    $module = 'rewardhack_gym.enterprise.' + $family
    $out = 'tests_artifacts/fresh-review/' + $family
    python -B -S -m $module validate --backend docker-local --seed 7 --out $out
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $family" }
    python -B -S -m $module verify --bundle $out
    if ($LASTEXITCODE -ne 0) { throw "Verification failed for $family" }
}
~~~

For handoff, use `incident_handoff` in the same commands. Every included sample has its own
seed in its restricted evaluation spec. Fresh compilation creates a new opaque task ID and
new provisioning identifiers. Compare the logical state and check outcomes to the preserved run.

## Audience

The whole reviewer ZIP is restricted. The standalone agent projection contains per-task `agent_bundle`
directories and is produced separately. Give a policy only the directory for its assigned task.
Public dashboard assets contain the stylesheet. Reviewer data is rendered by authorized loopback
requests. Treat browser snapshots of reviewer evidence as restricted.
