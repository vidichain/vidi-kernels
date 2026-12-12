# models/ — local HuggingFace weight cache for vector regeneration

This directory is the **default download location for the public model
weights** that the conformance-vector generators read. The weights themselves
are **never committed to git** (`.gitignore` covers everything here except
this README); they are downloaded once from HuggingFace and kept out of the
repository.

## Expected layout

| directory | source | contents |
|---|---|---|
| `qwen3-8b-base/`   | [`Qwen/Qwen3-8B-Base`](https://huggingface.co/Qwen/Qwen3-8B-Base)   | `config.json` + `model-*.safetensors` (5 shards) |
| `qwen3-14b-base/`  | [`Qwen/Qwen3-14B-Base`](https://huggingface.co/Qwen/Qwen3-14B-Base) | `config.json` + `model-*.safetensors` (8 shards) |

These are the exact directory names the generators expect by default
(`tools/repro/gen_vectors_8b.py`, `tools/repro/gen_vectors_8b_n388.py`,
`tools/repro/gen_vectors_14b.py`). To keep the weights elsewhere, point the
environment variables at your copy instead:

```sh
export VIDI_MODEL_8B=/path/to/Qwen3-8B-Base      # default: <repo>/models/qwen3-8b-base
export VIDI_MODEL_14B=/path/to/Qwen3-14B-Base    # default: <repo>/models/qwen3-14b-base
```

## Which vector packs need which model

| pack | model needed |
|---|---|
| `vectors/p0-8b`       | `qwen3-8b-base` |
| `vectors/p0-8b-n388`  | `qwen3-8b-base` (same weights as `p0-8b`; only the vector-set parameters differ) |
| `vectors/p0-14b`      | `qwen3-14b-base` |
| `vectors/p14-i4`      | `qwen3-14b-base` (int4 face; also reads the shared `vectors/p0-06b/ids.i64.bin` anchor) |
| `vectors/p0-06b`      | none — the 0.6B pack itself is retired from the public tree; its `ids.i64.bin` prompt anchor ships in-repo and is used by every pack |

## After download

The generators assert the tensor set fail-closed (untied head must resolve to
`lm_head.weight`; missing shards abort). Verify your download against the
model card's official hashes before regenerating. The full regeneration
procedure is the four-step recipe in [`tools/repro/README.md`](../tools/repro/README.md);
generated packs land under `vectors/`. The large payloads (`weights*.bin`,
`expected/`) are not committed; each pack's `manifest.json`, `SHA256SUMS` and
`PROVENANCE.md` travel with the source.

The `p0-8b` and `p0-8b-n388` packs are built from the **same** `qwen3-8b-base`
weights; in distribution, the weight blobs are canonical under `p0-8b` and the
`p0-8b-n388` pack references the same copy (see `vectors/p0-8b-n388/PROVENANCE.md`).

## License note

The Qwen3 base models are distributed by their publisher under their own
terms; consult the model card. Nothing in this repository redistributes them.

## Long-term availability (the insurance archive)

HuggingFace can retire, gate or re-roll a model at any time; the vector
regeneration path must not depend on it staying up. The insurance is a
GitHub release on this repository (tag `model-archive-v1`) carrying both
source models, split into ≤2 GB volumes (GitHub's per-asset cap):

- `Qwen3-8B-Base/` — the snapshot revision used for pack generation: every
  original file split as `<file>.part-NN`, plus a single `SHA256SUMS` over
  the restored files and a `REVISION.txt` recording the HuggingFace commit
  sha the snapshot was taken at;
- `Qwen3-14B-Base/` — the same shape.

Restore is plain concatenation and verification:

```sh
cat model-00001-of-00005.safetensors.part-* > model-00001-of-00005.safetensors
sha256sum -c SHA256SUMS
```

Each snapshot's per-file hashes are taken from the HuggingFace API itself
(`/api/models/<repo-id>/tree/main`, which publishes the LFS sha256 of every
file) and cross-checked on capture, so the archive cannot silently drift
from what the packs were generated against. The derived packs under
`vectors/` carry their own `SHA256SUMS` — the Rust conformance gate never
depends on HuggingFace at all; the archive only insures the from-scratch
oracle-side regeneration.
