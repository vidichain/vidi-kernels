# p14-i4 provenance

14B int4 pack (quant `i4v1`): the int4-resident weight face of the 14B
evaluation. Sources: public HuggingFace `qwen3-14b-base` safetensors +
`vectors/p0-06b/ids.i64.bin` (the same 384-token unit the n388 variant
extends). Build: `tools/repro/gen_pack_14b_i4.py`; the reconciliation target
`expected/logits.i4.bin` is produced by `tools/repro/gen_expected_14b_i4.py`.

Quantization face (`quant: i4v1`): proj/mlp/lm_head tensors row-granular
int4 (am/7, clip ±7 — the oracle am/127 ±127 discipline narrowed), embed
per-tensor int8 (the oracle residual-stream face, verbatim). Payload =
two's-complement low nibbles, low nibble first; row scales f64 in
manifest-index order (the embed scalar occupies the first slot).
Fingerprint: `pack.wq4` = the int8 byte-concat recipe over this face.

Integrity: `SHA256SUMS` (sha256sum -c format) covers every file in this pack
except `SHA256SUMS` itself, including `PROVENANCE.md`, both manifests, the
weight/scale/gain/ids blobs, and `expected/logits.i4.bin`. Verify with
`sha256sum -c SHA256SUMS` from this directory.
