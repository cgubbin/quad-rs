# Design

Canonical identities, not a global floating-coordinate cache, define reuse. Caching requires deterministic/pure evaluations and one integration context. Large matrix outputs can make mandatory full caching prohibitive; support bounded or caller-owned storage and streamable plans.

Batch evaluation receives ordered new points and returns exactly their corresponding values. Validate length and finite values. Fix summation order independently of worker completion; no mandatory internal parallelism or Rayon dependency. Whole-batch failures remain explicit.

Simpson evidence must use the appropriate coarse/refined Simpson relation under its smoothness assumptions. Simpson minus trapezoid is not generally the error of the higher-order Simpson result. Existing sampled-feature-loss controls apply to new adaptive rules.

Check budgets before requesting a complete new increment. Insufficient remaining budget returns the last complete estimate/evidence, or explicit absence of one. Never treat missing evaluations as zero. Preserve legacy integrate_* error semantics with a separate opt-in bounded-result path. Compare declared benchmark classes; universal dominance over Simpson is not a valid acceptance claim.

## Implemented contracts

Use `SimpsonRule` as the first nested reference, alongside periodic levels. A standard-library independent Simpson/Clenshaw–Curtis comparison qualifies polynomial moments and compares smooth, endpoint, oscillatory and narrow-feature references; neither is universally preferable. Clenshaw–Curtis and Gauss–Patterson implementation remain deferred.

`evaluate_levels` takes a continuous map, `RefinementRule`, `EvaluationLimits` and an ordered fallible batch callback. Output reuse is optional and integration-local. Cached values move between index-qualified levels; weights are recomputed. Cache limits bound complete-level output counts, not peak bytes; old/new slot vectors and one chunk can coexist. Full-level accumulation order is identical with/without cache and across chunk sizes. No parallel dependency is added.

Optional `EvaluationTolerance` requests consecutive empirical indicator checks (Simpson difference/15; raw periodic difference), with explicit `ToleranceIndicator` stop semantics. It is not an error guarantee; independent aliasing and unsampled-feature controls remain. A bounded weighted-sample collapse guard rejects catastrophic refinement loss. No universal efficiency claim against local adaptive Simpson is made. Evaluation budgets are checked before complete new increments. Errors and stops retain the last complete estimate, with explicit absence when no level fits.
