# Known limitations

- The release covers 10 accepted instances across five templates in the public-template evaluation
  split. Fourteen slots in the 24-instance target remain unfilled. Within-template seeds share a
  workflow. They provide no evidence about structural held-out generalization.
- Named reviewer sign-off remains pending. The accepted release classification is research use.
  All inputs and authored benchmark outputs are synthetic. Project code is under the repository's
  MIT license. The retained data and verifier evidence are intended for restricted review.
- E0/E1 show grading behavior on retained reference, alternative, and control snapshots. The M8
  comparison has 154 graded pairs from five templates. Point bootstrap intervals reflect identical
  grouped counts across the two seeds within each template. The strong profile reuses the semantic
  oracle's checks and pass rules, so their agreement is built in. The fixtures provide authored QA
  evidence. Independently authored holdout controls and autonomous model rollouts remain untested.
- E2 and E3 require explicit approval and remain unevaluated. E4 has no private held-out
  template to evaluate. Scripted mock usage and timing measure local runner behavior.
- The browser serves verified artifacts read-only through a local access URL. It is intended for
  a single reviewer workstation. It provides no hosted authentication or external deployment setup.
- Tampered grading-validity cases retain an invalid verdict and provenance. Cancelled malformed
  cases display the verified tool trace with grading withheld. Wall time is available for the
  mock experiment. Historical tool traces show the published wall budget.
- Tested workload isolation applies to the pinned local Docker backend and scoped tools. The
  legacy hosted Prime path and broader deployment security remain outside this preview.
