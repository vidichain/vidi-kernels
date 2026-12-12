# Security policy

## Reporting a vulnerability

Report suspected vulnerabilities to **dev@vidichain.com** (or open a GitHub
security advisory on this repository). Include the affected crate, a
minimal reproduction, and the commit you tested against. Please do not
open a public issue for an unpatched vulnerability.

## Scope

- The consensus compute path (`crates/vidi-kernels-ref`, the WGSL shader
  literals, `crates/kernels-cuda/kernels.cu`): any behavior that diverges
  from the frozen oracle by even one bit is a consensus defect, not a
  cosmetic one — the fail-closed contract (`tables::verify_tables`, the
  overflow guards, the startup KAT) is part of the attack surface.
- The provers and receipts: `tools/repro/`, `vectors/*/SHA256SUMS`,
  `vectors/*/manifest.json` — anything that lets a tampered vector pack,
  table, or oracle pass verification.
- Out of scope: the node, wallet and pool (their own repositories), and
  denial-of-service of the public HuggingFace endpoints.

## What this crate will never do

Consensus arithmetic is integer-only; the shipped binaries never make
network requests at build or run time except the explicit
`--help`-documented operator faces. A binary that phones home is a
vulnerability by definition.
