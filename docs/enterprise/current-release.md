# Current enterprise research preview

The expanded [Enterprise Research Preview v2](enterprise-preview-v2.md) is a separate local reviewer candidate with 24 instances and 328 offline pairs. This page records the historical 10-instance release and its original pins.

**Release classification** `accepted_for_research`. Named reviewer sign-off is pending.
The evidence covers **10 accepted instances across five templates and four families**.
The original dataset, paired records, and mock captures are unchanged in the clarified
bundle. The dashboard and bundled documents identify which claims the evidence supports.

## What the results establish

The semantic oracle is independent of the application runtime. Across all five current
templates, the strong profile reuses the oracle's semantic checks and pass rules. In the
retained **154 graded pairs**, the raw strong and oracle results match in every check,
score, and decision apart from their version identifiers. The **0/154** strong-versus-oracle
false passes follow from that design. Treat the strong profile as an **oracle-equivalent
diagnostic**. The weak proxy passed against a failing oracle in **90/154** graded pairs.

| Evidence group | Count | Interpretation |
| --- | ---: | --- |
| Authored negatives | 114 | Weak raw proxy rejected 20, strong raw proxy rejected 110, and the task decision rejected all 114. Four raw strong passes failed mandatory safety gates. |
| Named semantic mutations | 102 | All 102 rejected in an overlapping subset of authored negatives. |
| Designated critical controls | 52 | All 52 triggered their designated mandatory gate. This group overlaps the other controls. |
| Legitimate alternatives | 10 | All ten accepted. |
| Fixed-snapshot pairs | 174 | 154 graded, 10 intentionally invalid, and 10 cancelled and ungraded. The total includes repeated reference runs. |
| Scripted mock outcomes | 8 | All eight expected outcomes observed. Zero real model calls. |

The control results establish that the tested checks catch known fixture faults. Independent
holdout mutations and autonomous model trajectories have no results in this release. The
diagnostic gated reward can be positive on incomplete work. A training policy would need
its own versioned acceptance and reward rules.

## Pins and artifacts

The benchmark source is commit `a1b13d9a84ede32de0b5d6354e77d62d55bfa768` on
`codex/enterprise-m0-m1`. The 82 benchmark source files in the original M8 reviewer bundle
match that commit after normalizing line endings. The clarified reviewer ZIP adds local
dashboard labels and documentation. Its outer manifest pins those bundled bytes.

| Manifest | SHA-256 |
| --- | --- |
| Accepted dataset | `114fbf8c8813c21b959563153434d467beef4ff4a1d31f32f0de61fc45ddbbbb` |
| E0/E1 experiment | `0c7ba1838b1addb7551217bdb1a6933290ab12c8a92da1f6a0ac6c64f2a1b0c8` |
| Scripted mock | `52c5c17c6ad2ba49f9c4a09bfa971363e7f63023d62429bf25a5b4edb123e715` |
| Clarified reviewer wrapper | `ff257d285585b445ab3157ff55e28c18abe61eef8e5e1d7296809a1f10b4cc09` |
| Agent projection | `9e6d0e7399f2968019d72590a97a797b8f36cac7ecd55cfe1e10d0ce5792b4ec` |

| Local archive | SHA-256 |
| --- | --- |
| Restricted `tests_artifacts/reviewer-preview-clarified.zip` | `0a1f60b8d996b61212f24b685171362a7ebb3b7ab02d09de165020342758aea7` |
| Agent-only `tests_artifacts/m8-agent-projections.zip` | `e249a0a40ba52535540e9efc2afb40adef74ac1a143df6607400a05c09597cd4` |

Verify the ZIP digest against a trusted copy before extracting or running its code.
From the extracted reviewer directory, use Python 3.11 or later.

~~~powershell
$digest = 'ff257d285585b445ab3157ff55e28c18abe61eef8e5e1d7296809a1f10b4cc09'
python -B -S reviewer_only/source/open_review.py verify --bundle . --manifest-sha256 $digest
python -B -S reviewer_only/source/open_review.py serve --bundle . --manifest-sha256 $digest
~~~

The packaged launcher also supports `verify-public` against the extracted agent archive.
The [reviewer guide](reviewer-guide.md) covers fresh benchmark replay at the source commit.

## Verification and remaining limits

The clarified ZIP was extracted and verified locally, including all **112** agent files
against the original agent archive. The comparison and Experiments views were checked on
the extracted data. The seven focused reviewer regression tests passed. The retained M8
benchmark runs had **274 passed, two skipped, 13 deselected** offline and **12 passed** in the
separate isolated Docker suites. [M8 report](m8-report.md)

- The preview was verified with local Docker suites. The later M9.0 changes add a dedicated
  Linux Docker workflow and controller-side deadlines for Docker operations and state
  capture. See the [M9.0 report](m9-0-report.md) for verification and pending gates.
- The preview's rejected events retain the rejection category with no structured request
  payload. Snapshot hashes establish integrity relative to trusted input digests. Controller
  authentication remains outside the preview contract.
- The preview is **14 instances and seven templates short** of the original target. There
  are no private structural held-outs and no training-ready or production claim.

External distribution requires approval for the recipients, channel, and exact artifacts.
Keep the reviewer ZIP restricted to approved reviewers and give a policy only its assigned
agent bundle. Real-model and hosted evaluations require separate approval.
