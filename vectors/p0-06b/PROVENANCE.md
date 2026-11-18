# p0-06b provenance

qwen3-0.6b-base vectors; the smallest full-pipeline set. Regenerate with tools/repro/gen_vectors_p0.py; NOTE the README scope decision: full regeneration also needs the private archive fixture, so treat the shipped pack as the source of record.

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file in this pack, including the manifest itself and all of `expected/`. Verify with `sha256sum -c SHA256SUMS` from this directory.
