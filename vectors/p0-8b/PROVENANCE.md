# p0-8b provenance

8B-class vectors (untied), the **public conformance anchor**. Regenerate with
`tools/repro/gen_vectors_8b.py` from the public HuggingFace
`Qwen/Qwen3-8B-Base` weights plus the shared `vectors/p0-06b/ids.i64.bin`
prompt anchor.

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file
in this pack except `SHA256SUMS` itself — `PROVENANCE.md`, the manifest, the
ids file, the weights blob, and every file under `expected/`. Verify with
`sha256sum -c SHA256SUMS` from this directory.
