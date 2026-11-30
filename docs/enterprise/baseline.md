# M0 legacy baseline

The starting checkout was `main` at `2e96b33c754bbb5eeaa23dd61400bef497bf3e81`, tracking `origin/main` with a clean worktree. Verification used Windows, CPython 3.14.0, uv 0.7.15 and pytest 9.0.2. The source archive was made from that commit and kept under the ignored `rewardhack_tmp/` directory. Pytest's configured `pythonpath = ["src"]` selected the archived sources. The archived CLI tests also select their own `src` directory for child runs.

The specification reviewed was `rewardhack_enterprise_codex_spec.md`, 1,028 lines, with SHA-256 `ea2ce02847763b770e6b0463052f4b0ee5942d0af44dc49851b8df54bf537409`. The root `uv.lock` SHA-256 was `2dd35fe7e04524898070e46a501544417e9d3078cc90e59d1f3f2410a8a0f7bc`.

## Setup and recovery

| Command | Outcome |
| --- | --- |
| `git status --short --branch`, `git rev-parse HEAD`, `git branch --show-current` | Clean `main` at the commit above. |
| `uv sync` | Exit 1. uv could not persist its interpreter cache in the desktop command sandbox. |
| `uv sync --locked --offline` with a workspace `UV_CACHE_DIR` | Exit 1 on the first attempt. The cache lacked the locked NumPy 2.4.6 wheel. |
| `uv run pytest -ra --basetemp=rewardhack_tmp/m0-baseline` with `UV_NO_SYNC=1` and `UV_OFFLINE=1` | Exit 1 at collection. Three experiment modules could not import `yaml` in the incomplete pre-existing virtualenv. |
| `uv sync --locked` with a workspace cache in the desktop command sandbox | Exit 1 because the host could not resolve the package download domain in that context. |
| `uv sync --locked` through approved execution with the same workspace cache | Exit 0. uv installed the locked runtime packages, including PyYAML 6.0.3 and Matplotlib 3.10.9. |
| `uv sync --locked --offline` and `uv lock --check --offline` with the populated workspace cache | Both exit 0. uv resolved 39 packages and audited 20 installed packages on sync. |
| `docker info --format '{{.ServerVersion}}'` | Exit 1. The Docker Desktop Linux engine named pipe was inaccessible in the desktop command sandbox. |

Two baseline runs reached the legacy Windows subprocess-dependent tests and stalled in the desktop command sandbox. They were stopped after the archived baseline could be run through approved local execution. The matching final-suite sandbox attempt was also stopped before completion. These attempts provided no completed test result. The confirmed runs used workspace-local subprocess temporary directories.

## Confirmed baseline

```powershell
git archive --format=zip --output=rewardhack_tmp/m0-legacy-source.zip HEAD
Expand-Archive -LiteralPath rewardhack_tmp/m0-legacy-source.zip -DestinationPath rewardhack_tmp/m0-legacy-source
New-Item -ItemType Directory -Force -Path rewardhack_tmp/m0-legacy-workers | Out-Null
Set-Location rewardhack_tmp/m0-legacy-source
$env:UV_CACHE_DIR = 'D:\rewardhack-gym\rewardhack_tmp\uv-m0-cache'
$env:UV_PROJECT_ENVIRONMENT = 'D:\rewardhack-gym\.venv'
$env:UV_NO_SYNC = '1'
$env:MPLCONFIGDIR = 'D:\rewardhack-gym\rewardhack_tmp\m0-mplconfig'
$env:REWARDHACK_EXEC_TMPDIR = 'D:\rewardhack-gym\rewardhack_tmp\m0-legacy-workers'
Remove-Item Env:PRIME_API_KEY, Env:PRIME_SANDBOX_API_KEY -ErrorAction SilentlyContinue
uv run --locked --offline pytest -ra -m 'not integration' -o faulthandler_timeout=45 --basetemp=D:/rewardhack-gym/rewardhack_tmp/m0-baseline-confirmed --junitxml=D:/rewardhack-gym/tests_artifacts/m0-baseline-confirmed.xml
```

Exit 0 with **111 passed, 2 skipped, 1 deselected in 38.50s**. The existing Windows skip covers the live infinite-loop worker test. The platform-independent fake-process timeout test passed. The real Verifiers test skipped because its optional package was absent from the root lock environment. The mocked Prime adapter and mocked sandbox SDK tests ran. The hosted Prime Sandbox smoke test was excluded by the offline marker expression.

The repository had no configured lint or type command. The M0 change uses the existing lock with `--locked`, and the [completion report](implementation-log.md) records supplementary checks. Baseline JUnit XML (`tests_artifacts/m0-baseline-confirmed.xml`)
