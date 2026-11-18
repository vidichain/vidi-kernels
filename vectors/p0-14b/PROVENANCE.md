# p0-14b provenance

14B-class vectors (untied). Regenerate with tools/repro/gen_vectors_14b.py from the manifest header (model, config, n_tokens). weights are the bulk of the pack and ride the artifact channel, not the git tree.

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file in this pack, including the manifest itself and all of `expected/`. Verify with `sha256sum -c SHA256SUMS` from this directory.
