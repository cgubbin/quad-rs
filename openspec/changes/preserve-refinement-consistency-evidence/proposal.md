# Reject catastrophic refinement collapse

## Why

A refined rule can lose a nonzero response observed by its parent and subsequently report zero error. Extra consecutive convergence checks do not reliably recover that information. Return an explicit numerical failure rather than guessing the missing contribution.

## What changes

Let P be the selected norm of the parent estimate and C the sum of each child estimate norm and error. Reject P>0 with C≤50εP using UnresolvedRefinement { point }. The point is the affected parent midpoint, not a certified singularity. Use separate child norms so cancellation is not collapse. This narrow check cannot detect every unsampled feature or partial loss. The default window remains unchanged. The enum variant requires downstream exhaustive-match compatibility review before publication.

## Impact

Implementation and targeted numerical regressions in quad-rs. Versions and dependency constraints remain unchanged in this PR; publication is a separate coordinated gate.
