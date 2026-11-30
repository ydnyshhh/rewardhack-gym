# M7 evidence audit closure

Both reviewer-facing findings from the pre-M8 audit are closed. The dashboard now shows
why a required artifact is absent and displays verified cancelled traces with grading
withheld. The original M5 and M6 files embedded in the release match the previous ZIP
byte-for-byte. No real model evaluations were run.

## Implementation

- For a cited required output that is absent, the evidence view displays the run's sealed
  capture manifest and highlights the purpose of its output map. The same route continues
  to render retained artifacts normally. An unrelated path or a manifest claim of a
  missing retained file receives an unavailable response.
- The reviewer uses the cancelled capture reconstructed and verified during M5
  qualification. It checks that the M6 case agrees on the instance, episode, snapshot
  and event-stream digests. The comparison and trajectory pages show the verified
  timeline, rejected requests, unchanged state, and unavailable grade. The deliberately
  invalid snapshots still have no viewable trace.
- Changes are limited to qualification and pack loading, the reviewer data and page
  handlers, reviewer documentation, and two targeted regression tests. The report-only
  M5 verification entry point retains its existing return format.

## Exact verification results

| Check | Result |
| --- | --- |
| Comparison pages from the rebuilt, extracted reviewer ZIP | 172/172 returned HTTP 200 |
| Unique per-check evidence targets | 1,390/1,390 returned HTTP 200. All 14 previously broken links showed the matching sealed capture. |
| Cancelled captures | 10/10 displayed. Verified all 24 rejected tool events and all 30 capture, event-stream and final-state links. Grades and rewards remained unavailable. |
| Tampered captures | 10/10 remained invalid. Their trajectory and evidence requests exposed no event stream. |
| Focused M5–M7 pytest selection | 31 passed, 1 skipped in 4.37 s. The handoff Docker test requires its explicit opt-in. |
| Full offline regression, handoff Docker enabled | 272 passed, 2 skipped, 13 deselected in 80.28 s. All 272 recorded prior M7 outcomes matched. |
| Extracted reviewer archive | Pinned verifier under Python 3.11.13 with `-B -S` verified 10 accepted samples, 172 paired cases and 8 mock cases. |
| Extracted agent archive | Pinned verifier matched 112 agent files. All archive members match the previous agent projection byte-for-byte. |
| Static checks | Ruff and `git diff --check` passed. |

The full suite skipped the Windows live infinite-loop test and the optional Verifiers import.
It deselected the twelve dedicated Docker regression tests and the credentialed Prime
Sandbox test. The current run exercised the opt-in handoff Docker test.

## Verified local archives

| Archive | Entries | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `tests_artifacts/m7-reviewer-audit-closed.zip` | 1,737 | 3,694,852 | `01794f5783c3a420e9cce10673a035bc2d20f3250835f5baf8b4c139031a3e23` |
| `tests_artifacts/m7-agent-projections-audit-closed.zip` | 114 | 63,556 | `b88bbff3afa65fb9e961d73147c61249622d14a5b509a35b45d0f2172f010cc4` |

The reviewer bundle manifest is
`8c2a3cbfb2b97c1c93a6f0a1d6de1652b777bf9b33349274bd00636f3240800f`.
The agent manifest remains
`2f9018a21167e1c223e17c6c848448893f13741417c66c54ecb9c0043251eaeb`.
The updated [reviewer guide](reviewer-guide.md) explains local launch and evidence lookup.

Local evidence includes `tests_artifacts/m7-audit-http-verification.json`, the focused
and full JUnit reports `m7-audit-fixes.xml` and `m7-audit-regression.xml`, and the verifier
logs `m7-audit-extracted-verify.log` and `m7-audit-agent-verify.log`. Both archives and the
generated results remain local. M8 was not started.
