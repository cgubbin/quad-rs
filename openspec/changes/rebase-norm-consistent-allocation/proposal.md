# Reduce allocation while preserving error metrics

## Why

Panel arithmetic and active-segment summation construct avoidable temporaries. Reusable scratch and optional owned operations can reduce allocation without changing the selected error metric or requiring existing custom outputs to implement new methods.

## What changes

Add provided accumulate, accumulate_scaled and difference_error methods. Defaults reproduce the existing owned operations. Optimise equal-shape complex-f64 arrays on real-f64 domains with owned broadcasting fallback. Reuse two integration-local scratch buffers with unwind cleanup. Preserve reduction order and the independent corrected reference. No global cache or stopping-policy change.

## Impact

Implementation and targeted numerical regressions in quad-rs. Versions and dependency constraints remain unchanged in this PR; publication is a separate coordinated gate.
