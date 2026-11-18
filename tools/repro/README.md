# Reproducibility bundle (W1/W2 frozen chain export)

This directory ships the **verification method**, not just the verified code:
the Python oracle + vector generators + frozen constant tables that produced
the conformance vectors, plus a machine-readable export of every measured
number (`report.json`) and integrity fingerprints (`SHA256SUMS`). Anything in
this repo that claims "bit-exact against the oracle" is checkable from here.

Everything is plain Python (numpy; torch/safetensors only for the 8B/14B
generators that read HuggingFace weights). No internal paths, no private
fixtures required for the main path.

## What is anchored, in three layers

1. **Constant tables** (`kernels/fx_tables.py`): content fingerprint
   `c4ca085b62e6de28`, recomputed from `math.atan`-derived values by
   `norma_fx.verify_tables()` at import time — a mismatch refuses to start
   (fail-closed). Regenerate with `gen_tables.py` and byte-compare.
2. **Vector artifacts**: each generated pack carries a `manifest.json` whose
   `weights.*.bin` sha16, `ids` sha16, `expected/tape` (per-layer sha16 chain)
   and `expected/logits` sha16 pin the *outputs*. Consumers (the Rust
   conformance suite and the `recon_*` bins) verify against these.
3. **Published numbers**: `report.json` exports the W1/W2 measured results;
   `SHA256SUMS` pins every code file and `report.json`.

`manifest.oracle_sha16 = a413eb14ae7e6a51` is provenance metadata: it pins the
frozen original of this oracle in the internal engineering archive. The public
copy in this directory is the same semantics, exported; its own integrity is
covered by `SHA256SUMS`.

## Reproduce in four steps

Dependencies: Python 3.10+, `numpy`; for 8B/14B generation also `torch` +
`safetensors` and the HuggingFace model weights (public: `Qwen/Qwen3-8B-Base`,
`Qwen/Qwen3-14B-Base`). The 0.6B pack additionally needs the W1 raw-weights
fixture from the private archive (see below).

```bash
# 1. Tables: regenerate and byte-compare (fingerprint must be c4ca085b62e6de28)
python tools/repro/gen_tables.py --check

# 2. Mining-form reproduction (no model download needed, ~4s, CPU):
#    the 100-nonce loop below is bit-exact against the archived
#    2026-11-09 run (first10 digests match `report.json`
#    -> addendum_mining_sim_2026_11_09).
python - <<'EOF'
import sys, os
sys.path.insert(0, os.path.join("tools", "repro", "kernels"))
import mining
cfg, W = mining.load_mining_model()
digests = [mining.mine_once(W, n, b"\x11"*32, b"\x22"*20, 1000)[0] for n in range(100)]
print(digests[0])   # 70ea5aa3e24501707342942f065885d4f66b71957cb2359160dfe5881ab8d459
print(len(set(digests)), sum(mining.check_target(d, 8) for d in digests))  # 100 2
EOF

# 3. Conformance vectors (large; written under vectors/, not committed):
#    p0-06b needs the private fixture -> set VIDI_ARCHIVE_ROOT (see note below).
#    The 8B/14B/n388 packs need only public safetensors + the p0-06b ids file
#    (3 KB, shipped at `vectors/p0-06b/ids.i64.bin` in this repo).
export VIDI_VECTOR_ROOT=/path/for/vectors        # default: this repo's vectors/
export VIDI_MODEL_8B=/path/to/Qwen3-8B-Base      # default: <repo>/models/qwen3-8b-base
export VIDI_MODEL_14B=/path/to/Qwen3-14B-Base    # default: <repo>/models/qwen3-14b-base
export VIDI_P0_IDS=/path/to/p0-06b               # holds ids.i64.bin; default: $VIDI_VECTOR_ROOT/p0-06b
python -I tools/repro/gen_vectors_p0.py          # 0.6B tied pack (~3.5GB)  [needs VIDI_ARCHIVE_ROOT]
python -I tools/repro/gen_vectors_8b.py          # 8B untied pack (~42GB)
python -I tools/repro/gen_vectors_8b_n388.py     # 8B n=388 miner pack (~39GB)
python -I tools/repro/gen_vectors_14b.py         # 14B untied pack (~42GB)

# 4. Conformance: reconcile the generated vectors bit-by-bit against the Rust
#    implementations (CLI arg > VIDI_VECTOR_ROOT > <repo>/vectors):
cargo test -p vidi-kernels-ref --test conformance -- --ignored   # CPU reference vs vectors
cargo run -p kernels-wgsl --bin recon_s2w_8b                    # WGSL vs vectors (GPU)
```

### About the 0.6B fixture

`gen_vectors_p0.py` reads `_v11_data.npz` (the tied 0.6B raw weights prepared
during W1) and the 0.6B `config.json` from the private engineering archive;
set `VIDI_ARCHIVE_ROOT` to the archive root to run it. This is a scope
decision, not a capability gap: the 8B/14B generators — which anchor the
production mining shape — are fully reproducible from public HuggingFace
weights alone. The `ids.i64.bin` prompt ids (384 tokens, 3 KB) ship at
`vectors/p0-06b/ids.i64.bin` in this repo, so downstream packs do not require the fixture.
`oracle_w2kernel_v01.py main()` is the frozen-chain acceptance harness (vs the
private `verify_v24_14b_h6.py`, sha16 `212eae33126d1d53`); its archived
results are in `report.json` (`stage_bitwise`, `e2e`, `determinism`).

## Provenance note

These files are the public export of the frozen W1/W2 Python chain. The
translation to English and path parameterization (env vars instead of
machine-absolute paths) preserve computation semantics exactly: the exported
bundle reproduces the archived 2026-11-09 mining-form digests bit-for-bit
(100/100 unique, first10 match). Manifest literal fields (`vector_set`,
`date`, `model`, `oracle_sha16`) are byte-identical to the originals so
regenerated packs match the published manifests.
