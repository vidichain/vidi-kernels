# pow2-pcg64 provenance

pow2-pcg64 kernel test vectors: `kat.txt` (110 cases, 9 layers each) +
`kat_gen_summary.json`. The KAT exercises the bit-exact Rust port of numpy's
PCG64 + SeedSequence (`crates/pow2-pcg64`); the first 100 case seeds anchor
the per-fixture `prompt_sha16` values of `vectors/u4-mining/fixtures.json`
(the pow2↔u4 anchor chain), and the gate bins (`kat`, `g2`) re-derive every
layer from the seeds alone.

## 2026-11-18 anchor regeneration

`fixtures.json` received a wording-only clean (see
`vectors/u4-mining/PROVENANCE.md`), so the recorded `fixtures_sha16` pin
changed `b20055ac23f4d291` → `9c7e9167f67df486`, and `kat.txt`'s own digest
changed accordingly (`kat_sha16` = `c35f0b7056e8e3c5` in the summary). Only
the two annotation lines changed; no KAT case data changed, and both gates
re-run green (pow2 KAT 110/110; G2 anchors + 35 KAT cases, fail=0).

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file
in this pack except `SHA256SUMS` itself (`PROVENANCE.md`, `kat.txt`,
`kat_gen_summary.json`). Verify with `sha256sum -c SHA256SUMS` from this
directory.
