# M9.5 private pilot custody approval draft

**Status** Draft for review. Private authoring and qualification remain blocked. The proposed pilot covers one structurally distinct template and two prespecified synthetic instances. M9.1 blind controls remain blocked at **0 of 8 evaluated**, and training qualification remains blocked. E4 remains `not_evaluated`. [M9.5 scope and gates](m9-5-report.md)

## Custody approval checklist

### Storage and access

- [ ] Identify the exact resolved absolute path of the restricted offline root. Place it outside Git and use a root reached without symbolic links or junctions. Keep the approved path, private artifacts, and approval evidence in the restricted store.
- [ ] Record the authorized users and service accounts, their storage permissions, and who administers them. Verify the actual permissions against the roster before placing any candidate material there. Keep the private source, seeds, expected results, reviewer evidence, and lock records out of public Git, hosted CI, preview bundles, and agent workspaces. Give each agent only its assigned task contract and allowed tools.
- [ ] Record the approved channel for transferring integrity digests and the handling of local scratch files, backups, restore copies, and logs. Apply the same access restrictions to every retained copy.

### Named roles

Use stable account IDs in the receipt. Keep the mapping from those IDs to named people in the restricted approval record. The author, reviewer, and custodian must be three distinct people with distinct IDs. The reviewer must be independent of the authoring work.

| Role | What the approval record must establish |
| --- | --- |
| Approver | Has authority over the proposed root, access roster, retention policy, and one-template pilot scope. Records the approval and its effective date. |
| Author | Has permission to create the two-instance candidate in the approved store after authorization. Prespecifies seeds and supplies the contract, source, grader, and control materials for review. |
| Independent reviewer | Records structural comparisons before the lock and independently checks sealed offline evidence afterward. Records failures or unresolved gates in the restricted review record. |
| Lock custodian | Confirms the approval and review, seals the exact selection bytes, and conveys trusted digests through the approved channel. Records any changes to the custody or lock record. |

### Retention and disposition

- [ ] Record an approval start time and exclusive expiration in UTC. The checker admits custody only when `approved_at <= now < retain_until`.
- [ ] Name the owner responsible for retention, access revocation, and disposition. Cover the receipt, source, seeds, evidence, logs, scratch files, and backups. Document the action at expiry and how extensions or early revocation are approved. Record these details in the restricted policy referenced by `access_policy`.
- [ ] Preserve the exact approved receipt bytes. Treat changes to the root, named roles, or retention window as a custody change requiring an updated approval record and trusted digest.

### Independent review and lock

- [ ] Before authoring, confirm the independent reviewer can access the approved store, understands the scope, and can exercise independent judgment and rerun the offline checks.
- [ ] Before locking the selection, record the comparison against all 12 M9.2 `eval` templates and any other exposed structures. Compare the objective or mechanism, root condition, dependency graph, and workflow. Reject exact duplicates, renamed clones, and reseeds. Document a decision for each near match and pin the comparison catalog.
- [ ] After structural review, lock the selection that binds the custody digest, two prespecified seeds, and source and grader digests and versions. Keep the lock receipt and its trusted digest under approved custody.
- [ ] After the lock, independently regrade both sealed samples and review the targeted semantic and safety controls, reference and alternate outcomes, and Docker isolation evidence. Bind the evidence record to the lock and retain the dated review. Qualification remains blocked until both instances pass the specified offline gates.

## `custody.json` template

This example contains placeholders. After separate approval, fill the receipt and save it as `custody.json` at the approved root. The checker expects exactly these fields. Use ASCII letters and digits, `.`, `_`, or `-` for role IDs, starting with a letter or digit. Use timestamps in `YYYY-MM-DDTHH:MM:SSZ` form. For a Windows root, escape backslashes as required by JSON. `access_policy` identifies the approved restricted policy and its version or record ID.

```json
{
  "schema_version": "1.0",
  "purpose": "private_heldout_pilot",
  "root": "<resolved-absolute-root>",
  "approver": "<approver-account-id>",
  "author": "<author-account-id>",
  "reviewer": "<independent-reviewer-account-id>",
  "custodian": "<lock-custodian-account-id>",
  "approved_at": "<approval-start-utc>",
  "retain_until": "<retention-expiry-utc>",
  "access_policy": "<approved-restricted-policy-id-and-version>"
}
```

Once approved, compute SHA-256 over the exact saved file bytes. Give the verifier operator the lowercase 64-character digest through the separately approved channel. Keep the digest outside the receipt. The machine check verifies the pin, receipt fields, root, role-label separation, and time window. The approval process verifies identities, authority, independence, and actual storage permissions. [Custody checker](../../src/rewardhack_gym/enterprise/heldout_qualification.py)
