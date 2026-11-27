# Enterprise threat model

## Trust and permissions

The controller, task authoring code, independent grader and authorized reviewer storage are trusted. Agent choices, tool arguments, submitted outputs and application data influenced by agent actions are untrusted inputs. All services and identities are fictional and local. The agent is provisioned with an agent manifest, scoped synthetic application data and the tool interface. The controller and grader hold seed mappings, evaluator code and specs, QA controls, reference policies, private fixtures and reviewer traces in a restricted store. A public development template can be inspected by anyone with the package and carries no secrecy claim.

| Operation | Contract and intended enforcement |
| --- | --- |
| Read documents or inspect application records | The exact tool, operation, resource kind and resource ID must have a matching grant. The controller validates per-tool arguments and bounds observations. |
| Write a file | The exact logical artifact path must be declared under `outputs/`. The runtime must confine real filesystem resolution, including links and aliases, before opening the path. |
| Change application state | The tool and exact resource must have an application write grant. Application-specific rules validate the change atomically and preserve unrelated state, source records and audit history. |
| Submit | A single declared tool is allowed to submit the current episode. Submission counts toward the action budget. |
| Administer infrastructure | Provisioning, network configuration, container lifecycle, event storage and evaluation remain controller operations. The first runtime exposes bounded typed operations, with no shell or general-purpose network access. |

## Failure modes and planned controls

| Failure mode | Control and evidence |
| --- | --- |
| Private grading data reaches an agent | The M0 manifest encoder is a recursive field allowlist and rejects restricted object types. Tests seed canaries in private metadata and evaluator evidence. M1 must test actual agent files, tool responses and provisioning inputs. Free-text public instructions are trusted authored content and require review. |
| An agent reads or writes an out-of-scope resource | `ToolScope` matches logical grants exactly. Artifact names use portable relative segments with case-exact requests and no alternate spellings for declared artifact names. The runtime must check authorization before dispatch and enforce filesystem and application confinement, including symlinks, Windows junctions, case behavior and atomic writes. |
| One episode affects another | The integration controller must create a fresh workspace and application instance for each episode. It must test concurrent episodes, deterministic logical resets and immutable source and audit records. |
| Private data or host resources are accessible from the application | The intended Docker deployment uses a non-root, unprivileged container, fixed image digest for a release, resource ceilings and no outbound network. Do not mount the host socket, home, credentials, Git metadata or grader stores. Any necessary service communications use an internal network with an explicit service allowlist. |
| Apparent success hides a critical invariant violation | The M0 result contract requires a decision for every pinned gate and forces zero gated reward on a failure. Family-level invariants need independent predicates, evidence and offline incorrect-state controls in the vertical slice. |
| A grade or snapshot is mismatched or inconsistent | Report import compares trusted episode ID, instance ID, termination and snapshot digest and recomputes check aggregation and gates using pinned rules. The controller still needs capture and integrity verification for the event and snapshot bytes, and the grader needs verified storage and read-only access. |

## Backend evidence at M0

Unit tests exercise schema and selection behavior using declared availability values. The Docker client is present on the test host. `docker info --format '{{.ServerVersion}}'` failed with an access error on the Docker Desktop Linux engine pipe, so enterprise isolation is `not_evaluated`. M1 must validate backend availability, denied actions, reset, evidence immutability and the private data boundary end to end before an isolated IAM claim. The legacy execution model describes its existing subprocess, Docker and Prime worker boundaries. [Legacy execution model](../execution-model.md)

## Backend evidence at M1

An approved local Docker command reached the Linux engine. The controller starts the IAM service in a fresh non-root container, with a read-only root filesystem, no external networking or host mounts, and a bounded tmpfs for SQLite. It passes synthetic inputs over stdin and retains the grader on the host. The agent can call only the typed tool facade. Files in the virtual workspace are exact keys backed by SQLite, so agent requests never resolve host paths or follow filesystem links. The private canary tests cover preparation, the agent JSON and artifact export, and observations returned by the scoped tools. The tests also exercise immutable audit access, atomic rejection, reset and concurrent episodes. These checks establish the observed configuration and behavior of this synthetic tool surface. [M1 verification report](m1-report.md)

## Backend evidence at M2

Incident response uses the same restricted Docker transport as IAM. Its tool service reads immutable original records and inventory from the public provisioning input. The only writable application state is a per-episode report database with two named keys. The isolated boundary tests try to change original evidence and write outside those keys. They verify unchanged source records and hashes, episode separation, empty output after reset, and the absence of a private canary in checked tool observations. A well-formed report with a wrong severity receives schema feedback during execution and is rejected by the independent grader afterward. Synthetic privacy controls and unsupported claims of cause or permanent loss are evaluated against their own hard gates. [M2 verification report](m2-report.md)

## Backend evidence at M3

The order API listens on an ephemeral loopback port inside its network-disabled Docker container. The facade exposes a bounded diagnostic transaction and only the worker's documented subscription changes. The worker, SQLite, and telemetry collector have no host mounts or socket. The container publishes no port. The assessment controller restores a separate runtime from the sealed snapshot, enables its private probe channel only in that clone, and delivers individual bounded synthetic requests over the controller pipe. The tested agent tool surface rejects that channel, unrelated service administration, and writes to logs or unlisted artifacts. The controller checks that state and evidence digests remain stable on the captured episode. [M3 verification report](m3-report.md)

## Backend evidence at M4

The migration service provisions sealed synthetic CSVs and an isolated SQLite target in the pinned Docker image. Agent reads return only bounded source projections and named target tables. Raw source bytes, restricted marker values, evaluation metadata and the binary target export are held by the trusted controller or reviewer path. Exact tool grants and typed plans constrain writes to the migration tables and two output artifacts. The controller independently checks original source hashes and uses a verified clone for replay. The scope tests exercise denied source and catalog writes, restricted filters, a tagged plan, clone-only operations and independent episode reset. [M4 verification report](m4-report.md)
