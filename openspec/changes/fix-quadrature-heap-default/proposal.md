# Proposal

## Why

Green's retained minimum-compiler gate reproduced E0277 in published quad-rs 0.4.0: deriving Default for SegmentHeap does not establish the HeapEntry Ord/Float bounds required by BinaryHeap::default on Rust 1.87. Newer standard libraries accept the derive, hiding the compatibility defect.

## What Changes

- Implement Default explicitly through existing SegmentHeap::new with the existing Float/ContourPiece bounds.
- Preserve empty storage, insertion order, quadrature rules, tolerance and termination behaviour.
- Publish a tested 0.4.1 maintenance patch and consume it through registry dependencies; preserve main 0.5 development.
- Declare/test Rust 1.87 for this maintenance package, consistent with the existing trellis 0.4 dependency and the user's approved Green minimum.

## Capabilities

### New Capabilities

- `quadrature-msrv`: explicit empty-heap construction compatible with the supported compiler.

### Modified Capabilities

None.

## Impact

Isolated quad-rs 0.4 maintenance branch, focused PR/release and Green dependency/lock update. Main 0.5 remains untouched. A forward-port recommendation is recorded. User previously authorised necessary quad-rs fixes; this demonstrated blocker is in the approved publication critical path.
