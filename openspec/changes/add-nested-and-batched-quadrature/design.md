# Design

Canonical identities, not a global floating-coordinate cache, define reuse. Caching requires deterministic/pure evaluations and one integration context. Large matrix outputs can make mandatory full caching prohibitive; support bounded or caller-owned storage and streamable plans.

Batch evaluation receives ordered new points and returns exactly their corresponding values. Validate length and finite values. Fix summation order independently of worker completion; no mandatory internal parallelism or Rayon dependency. Whole-batch failures remain explicit.

Simpson evidence must use the appropriate coarse/refined Simpson relation under its smoothness assumptions. Simpson minus trapezoid is not generally the error of the higher-order Simpson result. Existing sampled-feature-loss controls apply to new adaptive rules.

Check budgets before requesting a complete new increment. Insufficient remaining budget returns the last complete estimate/evidence, or explicit absence of one. Never treat missing evaluations as zero. Preserve legacy integrate_* error semantics with a separate opt-in bounded-result path. Compare declared benchmark classes; universal dominance over Simpson is not a valid acceptance claim.
