# Design

Let P be the selected norm of the parent estimate and C the sum of each child estimate norm and error. Reject P>0 with C≤50εP using UnresolvedRefinement { point }. The point is the affected parent midpoint, not a certified singularity. Use separate child norms so cancellation is not collapse. This narrow check cannot detect every unsampled feature or partial loss. The default window remains unchanged. The enum variant requires downstream exhaustive-match compatibility review before publication.

## Validation

Use analytic scalar and contour references, coordinate/amplitude scaling, zero and cancellation cases, vector metrics and physical sample reconstruction. Preserve negative controls for unsampled narrow features. Compare runtime, allocation and callback counts separately; passing tests do not establish arbitrary-integrand completeness.
