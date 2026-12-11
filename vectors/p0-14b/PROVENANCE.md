# p0-14b provenance

14B-class vectors (untied). Regenerate with `tools/repro/gen_vectors_14b.py`
from the public HuggingFace `Qwen/Qwen3-14B-Base` safetensors plus the shared
`vectors/p0-06b/ids.i64.bin` prompt anchor. The weights are the bulk of the
pack and ride the artifact channel, not the git tree.

Integrity: `SHA256SUMS` (sha256sum -c format, binary marker) covers every file
in this pack except `SHA256SUMS` itself — `PROVENANCE.md`, the manifest, the
ids file, the weights blob, and every file under `expected/`. Verify with
`sha256sum -c SHA256SUMS` from this directory.
