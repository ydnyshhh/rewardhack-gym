# Known limitations

- The release covers 10 accepted instances across five templates in the public-template evaluation
  split. Fourteen slots in the 24-instance target remain unfilled. Within-template seeds share a
  workflow. They provide no evidence about structural held-out generalization.
- Named reviewer sign-off remains pending. The accepted release classification is research use.
  All inputs and authored benchmark outputs are synthetic. Project code is under the repository's
  MIT license. The retained data and verifier evidence are intended for restricted review.
- E0/E1 show grading behavior on retained reference, alternative, and control snapshots. The
  152 valid pairs share five template structures. The observed point bootstrap intervals reflect
  identical grouped counts across the two seeds within each template. There is no real-model
  performance measurement or training claim.
- E2 and E3 require explicit approval and remain unevaluated. E4 has no private held-out
  template to evaluate. Scripted mock usage and timing measure local runner behavior.
- The browser serves verified artifacts read-only through a local access URL. It is intended for
  a single reviewer workstation. It provides no hosted authentication or external deployment setup.
- Grading-validity cases retain a verdict and provenance but no verified trajectory. Wall time
  is available for the mock experiment and unavailable for the historical atomic tool trace.
  The trajectory view shows that distinction along with the task's published wall budget.
- Tested workload isolation applies to the pinned local Docker backend and scoped tools. The
  legacy hosted Prime path and broader deployment security remain outside this preview.
