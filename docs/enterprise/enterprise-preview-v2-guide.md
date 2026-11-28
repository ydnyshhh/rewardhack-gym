# Enterprise Research Preview v2 reviewer guide

This restricted local preview uses the pinned M9.2 selection of **24 accepted instances across 12 templates** and the pinned M9.3 offline experiment with **328 paired cases**. The historical preview has a separate archive and manifest.

## Verify and open

Keep the reviewer archive and the trusted outer digest together in approved local storage. Verify the archive hash before extracting or running its source. With Python 3.11 or later and the extracted directory as the working directory, run:

~~~text
python -B -S reviewer_only/source/open_review.py verify --bundle . --manifest-sha256 <trusted-reviewer-manifest-sha256>
python -B -S reviewer_only/source/open_review.py serve --bundle . --manifest-sha256 <trusted-reviewer-manifest-sha256>
~~~

Open the printed loopback URL. The dashboard recomputes the source qualification and the offline experiment before serving pages. Give a policy only the assigned directory from the separate agent projection.

## Read the evidence

- **Overview and Tasks** show the accepted ledger, family and template coverage, and verified task contracts.
- **Trajectories and QA** show the retained reference, alternative, authored controls, and cancelled cases. Use observed tool events for reference action counts. The action budget is the allowed maximum.
- **Experiments** records 280 graded, 24 intentionally invalid, and 24 cancelled pairs. Among 184 authored negatives, the weak proxy rejected 34, the strong diagnostic rejected 180, and the independent task decision rejected 184. Safety vetoed the four raw strong passes. These are fixed-snapshot results on deterministic authored fixtures.
- **Review documents** contains the dataset card, qualification report, and full E0/E1 report, with denominators, safety vetoes, and reproducibility details.

## Limits

The seven expansion templates share a bounded SQLite-backed logical state service with four broad oracle checks per template. The original environment implementations contain more specialized application behavior. Template structure and reference action counts describe the fixtures. Empirical model difficulty remains unevaluated.

The strong diagnostic shares oracle logic. The independent IAM candidate is limited to its single public template, and its blind panel remains blocked at zero of eight evaluated. Training qualification remains blocked. E2–E4 remain unevaluated, there are zero qualified private held-out templates, and real model calls were zero. Docker uses controller-propagated deadlines, while the simulator uses cooperative checks. Named reviewer approval and external sharing authorization remain pending.
