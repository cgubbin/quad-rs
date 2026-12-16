# Quadrature cost probe

This standalone executable measures complete integrations of analytic scalar, complex, fixed-size and ndarray outputs, with optional retained samples and one or 32 initial intervals. It checks analytic results and callback accounting and emits JSON lines. Labels ending in `-mean` select Mean; other labels use Max.

From the repository root:

```sh
cargo run --release --manifest-path validation/quadrature-cost/Cargo.toml -- run-max
cargo run --release --manifest-path validation/quadrature-cost/Cargo.toml -- run-mean
cargo run --release --features count --manifest-path validation/quadrature-cost/Cargo.toml -- count-max
```

Use the uninstrumented builds for timing. The `count` build measures allocation/reallocation calls and cumulative requested bytes, not peak memory. Counting and timing are separate because instrumentation changes runtime. Discard the first sample, repeat runs and alternate reference/candidate order on an otherwise idle host. Build different checkouts in separate target directories and preserve their lockfiles.

Results include error bits, callback/refinement counts and termination. Error-contract corrections can intentionally change those diagnostics; compare independent analytic accuracy before interpreting timing. The fixtures use a one-check convergence window to isolate integration work and do not measure the default ten-check cost. No microbenchmark proves a whole-application speedup or narrow-feature completeness.
