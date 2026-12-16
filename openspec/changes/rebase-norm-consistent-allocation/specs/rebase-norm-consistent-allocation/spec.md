## ADDED Requirements

### Requirement: Preserve output arithmetic and reductions
Optional output operations SHALL preserve the documented owned arithmetic, selected Mean/Max reduction and shape semantics.

#### Scenario: Existing custom output
- GIVEN an implementation using the provided defaults
- WHEN integration uses accumulation or borrowed difference
- THEN it does not require new mandatory methods.

#### Scenario: Array layouts and broadcasting
- GIVEN supported empty, strided, transposed or broadcast arrays
- WHEN an optimised operation applies
- THEN values and reductions match the owned reference.

### Requirement: Keep scratch local and recoverable
Scratch buffers SHALL belong to one integration and clear after success, error and unwinding.

#### Scenario: Nested integration or failed panel
- GIVEN nested calls or a user callback failure
- WHEN execution continues in a supported recovery test
- THEN independent integrations do not share scratch values.
