# p14-i4 provenance

34zM1 spike pack: the 14B int4 face (§7-1 of
`.local/运营/34zM1-14B-int4评估-纸面开工-2026-12-01.md` — evaluation paper,
dispatcher GO ruled 2026-12-01). Sources: public HuggingFace
`qwen3-14b-base` safetensors + `vectors/p0-06b/ids.i64.bin` (the same
384-token unit the n388 variant extends). Build: `tools/repro/gen_pack_14b_i4.py`
(runs 2: run#1 aborted on a script bug before any tensor beyond embed;
run#2 complete — both recorded in the dispatch ledger).

Quantization face (`quant: i4v1`): proj/mlp/lm_head tensors row-granular
int4 (am/7, clip ±7 — the oracle am/127 ±127 discipline narrowed), embed
per-tensor int8 (the oracle residual-stream face, verbatim). Payload =
two's-complement low nibbles, low nibble first; row scales f64 in
manifest-index order (the embed scalar occupies the first slot).
Fingerprint: `pack.wq4` = the int8 byte-concat recipe over this face.

Integrity: `SHA256SUMS` covers every file in this pack including the
manifest; verify with `sha256sum -c SHA256SUMS`. The GPU-side
reconciliation target is `expected/` (34zM1 §7-2a, produced by
`tools/repro/gen_expected_14b_i4.py`).
