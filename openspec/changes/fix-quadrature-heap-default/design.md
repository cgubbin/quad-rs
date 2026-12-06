# Design

## Context

Published quad-rs 0.4.0, trellis-runner 0.4.1, Green CI run 47629842815 on Rust 1.87. Error is in SegmentHeap's Default derive. No numerical failure was reproduced; stable Rust and every Python radiation gate pass.

## Goals / Non-Goals

Fix the compiler blocker with no numerical algorithm or grouping change. No trellis API migration, release framework, mainline 0.5 refactor or scientific tolerance change.

## Decisions

Use an isolated 0.4 maintenance branch from the actual release commit. Replace only Default derive with an explicit implementation returning Self::new under F:Float and P:ContourPiece<Float=F>. A regression constructs empty heaps using types without spurious Default bounds and compares new/default insertion and result behaviour. Test Rust 1.87 and stable with all features and extracted registry archive before 0.4.1 publication. Keep original checkouts clean and preserve exact package/source evidence. Green pins published quad-rs 0.4.1 afterward; source patches remain forbidden in release artifacts.

## Acceptance

Compiler gate passes; existing all-feature numerical tests pass; default/new heaps preserve length/order/results; extracted crate resolves only registry dependencies; Green retained 56 Rust and radiation Python/reference gates pass on the published patch. No bounds or tolerances silently relaxed.

## Risks / Trade-offs

Default no longer imposes derive's unrelated P/O defaults; only actual supported Float/ContourPiece bounds remain. New registry version requires provenance and checksum verification. Existing mainline 0.5 still merits a separate forward port; do not mix it into the maintenance release.

## Migration Plan

Focused maintenance PR/CI, patch release, registry verification, then Green lock update and complete requalification.

The private IntegrationState aggregate also derives Default through its heap. Give it an explicit Default through its existing new constructor and supported Float/IntegrationOutput bounds; retaining the derive would propagate the same unconstrained bound error. No counters or algorithms change.

## Inherited maintenance CI blockers

The unmodified maintenance base already fails the current stable Clippy parity-style lint and its obsolete tarpaulin action cannot locate a current release binary. Preserve all checks: replace n%2==0 with the exactly equivalent n.is_multiple_of(2) now supported by the declared1.87 minimum, and use the maintained binary installer plus the same cargo tarpaulin --ignore-tests --out Xml command. No quadrature arithmetic or coverage test selection changes. Preserve baseline failed run47630512437 and failed patch run47630630760.
