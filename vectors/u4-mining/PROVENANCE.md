# u4-mining provenance

u4 mining fixtures (`prompts.bin` + `fixtures.json`): pre-registered mining
readout fixtures (106 units; per-unit `seed_hex` / `prompt_sha16` anchors used
by the G2 gate). No in-tree generator script; produced by the archived spike
verification tooling.

## 2026-11-18 wording clean

The `experiment` field of `fixtures.json` originally contained two non-English
terms stored as JSON `\uXXXX` escapes. They were replaced with their English
equivalents (`operations`, `mining-form`) — a byte-level change to that one
field only; no anchor field (`global`, per-unit `seed_hex`, `prompt_sha16`,
`nonce`, `draws`) was touched. Consequences, all verified the same day:

- `fixtures.json` digest: `b20055ac23f4d291` → `9c7e9167f67df486`
- the pow2↔u4 anchor chain was regenerated: `vectors/pow2-pcg64/kat.txt` and
  `kat_gen_summary.json` now pin the new digest
- both KAT gates re-run green after the clean: pow2 KAT 110/110, G2 fixtures
  anchors pow_seed 106/106 + prompt_sha16 105/105 + draws 4/4 (proving the
  wording change is semantically null for the whole chain)

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file
in this pack except `SHA256SUMS` itself (`PROVENANCE.md`, `fixtures.json`,
`prompts.bin`). Verify with `sha256sum -c SHA256SUMS` from this directory.
