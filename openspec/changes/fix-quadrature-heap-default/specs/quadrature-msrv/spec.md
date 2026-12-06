# Spec Delta

## ADDED Requirements

### Requirement: Compatible empty heap construction
SegmentHeap Default SHALL construct the same empty adaptive-segment storage as new, without requiring unrelated point/output types to implement Default, and SHALL compile on Rust 1.87. Numerical ordering and integration behaviour SHALL remain unchanged.

#### Scenario: Supported non-default contour or output
- **WHEN** an otherwise supported SegmentHeap is constructed through Default on the minimum compiler
- **THEN** it is empty with the same subsequent insertion/results behaviour as new.

### Requirement: Preserved registry qualification
The maintenance release SHALL pass existing numerical and extracted-archive tests and retain registry-only resolution. Green SHALL requalify against the published package rather than a source patch.

#### Scenario: Downstream Green publication
- **WHEN** Green updates to the compatibility patch
- **THEN** its minimum compiler and retained scientific gates pass with a registry-resolved dependency graph.
