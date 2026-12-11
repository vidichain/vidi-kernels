# p0-8b-n388 provenance

8B-class vectors, **n=388 variant**: the miner's autoregressive run needs 388
rows (384 prompt + 4 continuation) and `Forward::load` sizes its buffer from
the manifest `n_tokens`, so this pack declares `n_tokens=388`. Regenerate with
`tools/repro/gen_vectors_8b_n388.py` (public HuggingFace weights +
`vectors/p0-06b/ids.i64.bin`; see `tools/repro/README.md`).

## Weight dedup (distribution note)

The `weights.float32.bin` in this pack is **byte-identical** to
`vectors/p0-8b/weights.float32.bin` — both manifests record the same weight
digest (`sha16 740f17e1d6f32b9b`). In distribution, **`p0-8b` is the canonical
copy of the weight blob**; this pack's manifest references that same digest.
A distribution channel therefore ships the weights once (under `p0-8b`) and
this pack's remaining anchored files (manifest, ids/expected hashes,
`SHA256SUMS`). A local checkout that runs the conformance/mining tests keeps
its own copy so the pack stays self-contained — the dedup is a distribution
statement, not a local deletion.

Verify this locally: the `weights.*.bin` line in this pack's `SHA256SUMS`
matches the corresponding line in `vectors/p0-8b/SHA256SUMS`.

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file
in this pack except `SHA256SUMS` itself — `PROVENANCE.md`, the manifest, the
ids file, the weights blob, and every file under `expected/`. Verify with
`sha256sum -c SHA256SUMS` from this directory.
