# Seed-7 SRE cap migration verification

The approved **$1.3468206** cumulative cap applies only to `kimi-k3-extended-v2 --pilot-sre`, which selects `attempt-007`. Its new allowance is **$0.2000000**. The carried balance remains **$1.1468206**, including **$0.6490806** billed and **$0.4977400** held. The three-task scope keeps its $1.25 ceiling. Paid dispatch remains blocked before ledger or provider preflight, including when the CLI receives the exact approved pilot cap.

## Migration and attempt gate

- `--migrate-sre-pilot BACKUP_FILE` operates on an initialized local campaign ledger. It takes a SQLite write lock, validates the pinned receipt, old cap, billed-plus-held balance and held amount, and makes a consistent pre-migration SQLite backup. It writes the scope and cap change together. A balance change or an existing backup path prevents the initial migration. Repeating a completed migration preserves the current balance and attempt state.
- The scope pins the profile, experiment and canonical episode record, including seed, task identity, public context, provenance and limits. The episode digest is `989829c2be661a7f1441020bc4490a804eff009ebbdd668043a40ea5e1987a3a`.
- The first valid reservation consumes the attempt and stores its hold in one transaction. A failed first reservation consumes nothing. Independent run IDs compete for one attempt. The winner can reserve subsequent sequential turns only after the preceding charge has settled. Admission enforces the campaign cap, the $0.20 episode allowance and the 24-call bound. A checkpoint failure after commit leaves both attempt consumption and the charge hold in place.
- The scope retains 28 actions, 24 provider calls, 88,000 episode tokens, 1,536 output tokens per call, 210 seconds for the episode and 30 seconds per call. It retains the existing finalization policy and independent Docker workload assessment.

## Offline evidence

- The focused suite passed 116 tests with two Docker deadline tests deselected. The nine new cases cover migration backup and idempotence, balance drift and backup conflicts, transactional rollback, offline CLI behavior, competing journals, scope and reservation limits, and paid blocking under the approved cap.
- In a separate test, two OS processes raced on one migrated SQLite database. One reserved $0.02 and the other returned `pilot_attempt_consumed`. The reopened ledger showed exactly one outstanding reservation.
- The SRE Docker rehearsal migrated a separate copy of the historical balance. It submitted after 20 scripted actions and 53,913 simulated tokens. Its capture, event trace, final state, paired grade and independent workload proof matched the previous verified artifacts byte for byte. The simulated cost was $0.0722211, leaving $0.1277789 in the rehearsal ledger. Reopening and reapplying the migration preserved consumption. A second journal was rejected. Zero benchmark workers remained.

## Completed offline regression reruns

The interrupted Windows and Ubuntu runs left no complete reports. Both suites were rerun with provider credentials cleared and provider integration and opt-in Docker tests deselected. The JUnit files and pytest logs agreed on the results.

| Suite | Passed | Skipped | Deselected | Failures and errors | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows, Python 3.14.0 | 461 | 2 | 17 | 0 | 248.46 s |
| Ubuntu WSL, Python 3.11.15 | 462 | 1 | 17 | 0 | 256.07 s |

Each platform passed all 26 spend-ledger cases, including the nine new migration and one-attempt cases, and all 16 legacy math tests. Both platforms skipped the optional Prime verifier case because `verifiers` was unavailable. Windows also skipped the Linux-only infinite-loop timeout test, which passed on Ubuntu.

Read-only SQLite integrity checks passed for the actual migrated ledger and its $1.25 pre-migration backup. The actual ledger still shows $0.6490806 billed, $0.4977400 held, and $0.20 available. A second read after both suites confirmed zero requests and an unconsumed SRE attempt. Paid execution remains blocked.

The verified results and JUnit hashes are in `tests_artifacts/k3-sre-cap-offline-regression-verification.json`. Its inputs are the `k3-sre-cap-windows-final` and `k3-sre-cap-ubuntu-final` JUnit XML files and logs. Ledger verification is in `tests_artifacts/k3-sre-cap-local-ledger/offline-regression-ledger-verification.json`.

The actual pilot still requires separate authorization to provision the dedicated $0.20 OpenRouter key, confirm the non-ZDR data handling for synthetic agent-visible inputs, and authorize the single live execution. This work made zero model calls and incurred $0 in provider charges.
