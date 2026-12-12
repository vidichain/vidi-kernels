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
   `SHA256SUMS` covers every file in this bundle except `SHA256SUMS` itself
   (the oracle, generators, tables, `report.json`, and this README).

`manifest.oracle_sha16 = a413eb14ae7e6a51` is provenance metadata for the
frozen oracle semantics. The public copy in this directory is the same
semantics, exported; its own integrity is covered by `SHA256SUMS`.

## Reproduce in four steps

Dependencies: Python 3.10+, `numpy`; for 8B/14B generation also `torch` +
`safetensors` and the HuggingFace model weights (public: `Qwen/Qwen3-8B-Base`,
`Qwen/Qwen3-14B-Base`). The public conformance anchor is the 8B pack; the
0.6B pack is retired from the public tree (its shared prompt ids ship in-repo).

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
#    The 8B/14B/n388 packs need only public safetensors + the shared ids file
#    (3 KB, shipped at `vectors/p0-06b/ids.i64.bin` in this repo).
export VIDI_VECTOR_ROOT=/path/for/vectors        # default: this repo's vectors/
export VIDI_MODEL_8B=/path/to/Qwen3-8B-Base      # default: <repo>/models/qwen3-8b-base
export VIDI_MODEL_14B=/path/to/Qwen3-14B-Base    # default: <repo>/models/qwen3-14b-base
export VIDI_P0_IDS=/path/to/p0-06b               # holds ids.i64.bin; default: $VIDI_VECTOR_ROOT/p0-06b
python -I tools/repro/gen_vectors_8b.py          # 8B untied pack (~42GB total, ~33GB of it weights) — public conformance anchor
python -I tools/repro/gen_vectors_8b_n388.py     # 8B n=388 miner pack (~39GB)
python -I tools/repro/gen_vectors_14b.py         # 14B untied pack (~74GB)

# 4. Conformance: reconcile the generated vectors bit-by-bit against the Rust
#    implementations (CLI arg > VIDI_VECTOR_ROOT > <repo>/vectors). The suite
#    anchors the public 8B pack; absent material prints the missing file and
#    the regeneration command instead of panicking.
cargo test --release -p vidi-kernels-ref --test conformance   # CPU reference vs vectors
cargo run -p kernels-wgsl --bin recon_s2w_8b                  # GPU-side, optional
```

The four `recon_*` bins in `crates/kernels-wgsl` consume a reconciliation
vector-set tree (supplied via `VIDI_VECTOR_ROOT` or the first CLI argument).
Those per-call fixture suites are release artifacts, not committed here; the
public route to the weight material they reference is the generator recipe
above (`gen_vectors_8b.py`, `gen_vectors_14b.py`, `gen_pack_14b_i4.py` +
`gen_expected_14b_i4.py`). The `recon_gemm` REAL section additionally expects
the retired 0.6B pack, which is no longer part of the public tree.

### About the 0.6B pack

The 0.6B pack is retired from the public tree; its `ids.i64.bin` prompt ids
(384 tokens, 3 KB) ship at `vectors/p0-06b/ids.i64.bin` so downstream packs do
not need any private fixture. `oracle_w2kernel_v01.py main()` is the
frozen-chain acceptance harness; its archived results are in `report.json`
(`stage_bitwise`, `e2e`, `determinism`).

## Provenance note

These files are the public export of the frozen W1/W2 Python chain. The
translation to English and path parameterization (env vars instead of
machine-absolute paths) preserve computation semantics exactly: the exported
bundle reproduces the archived 2026-11-09 mining-form digests bit-for-bit
(100/100 unique, first10 match). Manifest literal fields (`vector_set`,
`date`, `model`, `oracle_sha16`) are byte-identical to the originals so
regenerated packs match the published manifests.
