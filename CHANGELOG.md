# 0.4.1 maintenance release

- Implement empty segment heap Default explicitly through new, preserving storage
  and ordering while compiling on Rust 1.87. No quadrature algorithm changes.
- Remove incidental contour/output Default bounds imposed by derive.
- Declare Rust 1.87, matching the supported compiler of the existing runner dependency.
- Mainline 0.5 remains independent; this patch preserves the 0.4 runner API.

# Changelog
