# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""gen_pack_14b_i4.py -- 34zM1 §7-1: 14B int4 spike pack builder (2026-12-01)
=====================================================================
Sibling of gen_vectors_14b.py (oracle vector set) — this one builds the
MINING-SHAPE int4 pack the §2 paper specifies:

  quantization (mirrors the oracle WQ discipline at int4 width):
    - proj/mlp/lm_head tensors: ROW-granular int4 —
        am = max|w| per row; s = am/7; q = clip(round(w/s), -7, +7)
      (exactly the int8 am/127 clip ±127 discipline narrowed to ±7;
       the -8 nibble stays unused, same slack the int8 face leaves for -128)
    - embed (untied path): PER-TENSOR int8 exactly as the oracle builds it
      (the residual stream face keeps its accepted width; the mass is in
       proj/mlp anyway — recorded per-tensor in the manifest)
  storage:
    - int4 payload: two's-complement low nibbles, element-major within a
      row, row-major across the tensor, LOW NIBBLE FIRST per byte
      (byte = (e0 & 0xF) | ((e1 & 0xF) << 4); odd row length pads one
       zero nibble), tensors concatenated in sorted-name order, offsets
      recorded in the manifest
    - row scales: float64 little-endian, one per row, same order
    - embed: int8 bytes + one f64 scale (oracle face, verbatim)
  fingerprint:
    - `wq4` = the SAME byte-concat recipe the int8 face uses
      (sorted names: name utf8 + str(shape) + payload bytes + scale bytes),
      computed over the int4 payload and its scales — the Rust-side loader
      (34zM1 §7-2 window) mirrors this recipe one branch deep; the format
      tag lives in the manifest (`"quant": "i4v1"`), NOT in the hash.
  integrity:
    - SHA256SUMS (sha256sum -c format) over every file incl. the manifest
  self-check (fail-closed, in-script):
    - a random sample of rows round-trips: unpack(q)*s vs w — max abs err
      must be <= s/2 (the quantizer's own bound); abort otherwise
Usage: python -I tools/repro/gen_pack_14b_i4.py
(~40-70 min: 28 GB safetensors streaming read + quantize + ~8 GB write)
"""
import os, sys, json, hashlib, struct, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))          # .../vidi-kernels
VECTOR_ROOT = os.environ.get("VIDI_VECTOR_ROOT") or os.path.join(REPO, "vectors")
OUT = os.path.join(VECTOR_ROOT, "p14-i4")
MODEL = os.environ.get("VIDI_MODEL_14B") or os.path.join(REPO, "models", "qwen3-14b-base")
P0DIR = os.environ.get("VIDI_P0_IDS") or os.path.join(VECTOR_ROOT, "p0-06b")

I4_MIN, I4_MAX = -7, 7


def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16]


def quant_row_i4(arr):
    """Row-granular int4, the oracle am/127 discipline narrowed to ±7.
    Returns (packed nibbles uint8, scales f64, rows, cols)."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    rows, cols = a.shape
    am = np.abs(a).max(axis=1).astype(np.float64)
    s = am / 7.0
    s = np.where(s == 0.0, 1.0, s)                     # all-zero row guard
    q = np.clip(np.round(a / s[:, None]), I4_MIN, I4_MAX).astype(np.int8)
    # pack: low nibble first, pad one zero nibble on odd lengths
    if cols % 2:
        q = np.concatenate([q, np.zeros((rows, 1), dtype=np.int8)], axis=1)
    q = q.reshape(rows, -1, 2)
    # uint8 domain BEFORE the shift: int8 15<<4 wraps to -16 and corrupts the byte
    packed = ((q[:, :, 0].astype(np.uint8) & 0xF)
              | ((q[:, :, 1].astype(np.uint8) & 0xF) << 4)).astype(np.uint8)
    return np.ascontiguousarray(packed.reshape(-1)), np.ascontiguousarray(s), rows, cols


def selfcheck_roundtrip(arr, packed, s, rows, cols, name):
    """Fail-closed: sample rows must round-trip within the quantizer bound."""
    a = np.ascontiguousarray(arr, dtype=np.float32)
    idx = np.linspace(0, rows - 1, num=min(16, rows)).astype(int)
    n = (cols + 1) // 2
    for r in idx:
        row = packed[r * n:(r + 1) * n]
        lo = (row & 0xF).astype(np.int8)
        hi = ((row >> 4) & 0xF).astype(np.int8)
        lo = np.where(lo >= 8, lo - 16, lo)
        hi = np.where(hi >= 8, hi - 16, hi)
        inter = np.empty(n * 2, dtype=np.int8)
        inter[0::2] = lo
        inter[1::2] = hi
        q = inter[:cols]
        deq = q.astype(np.float64) * s[r]
        err = np.abs(deq - a[r].astype(np.float64)).max()
        assert err <= s[r] / 2 + 1e-9, f"{name} row {r}: round-trip err {err} > s/2 ({s[r]}/2)"


def main():
    import torch
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
    shards = sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors")))
    assert shards, "safetensors shards missing"
    tied = bool(cfg.get("tie_word_embeddings", False))
    assert not tied, "this packer pins the untied 14B face (lm_head.weight)"

    ids = np.frombuffer(open(os.path.join(P0DIR, "ids.i64.bin"), "rb").read(), dtype="<i8")
    assert len(ids) == 384, f"expected the 384-token unit, got {len(ids)}"

    os.makedirs(OUT, exist_ok=True)
    pack_bytes = hashlib.sha256()
    index = {}
    gains = {}
    off = 0
    embed_done = False

    payload_f = open(os.path.join(OUT, "weights.i4.bin"), "wb")
    scales_f = open(os.path.join(OUT, "scales.f64.bin"), "wb")

    for si, p in enumerate(shards):
        sd = load_file(p)
        for k in sorted(sd.keys()):
            v = sd[k]
            if v.dtype == torch.bfloat16:
                v = v.float()
            a = v.contiguous().numpy()
            del sd[k]
            if a.ndim != 2:
                gains[k] = np.round(a.astype(np.float64) * 4096).astype(np.int64)
                continue
            sani = k.replace("/", "__")
            if k == "model.embed_tokens.weight":
                # per-tensor int8 — the oracle residual-stream face, verbatim
                am = float(np.abs(a).max())
                w8 = np.clip(np.round(a / am * 127), -127, 127).astype(np.int8)
                s = np.float64(am / 127.0)
                b = np.ascontiguousarray(w8).tobytes()
                index[k] = {"fmt": "i8t", "offset": off, "count": int(a.size),
                            "shape": list(a.shape), "scale": float(s)}
                payload_f.write(b); pack_bytes.update(b)
                sb = struct.pack("<d", s)
                scales_f.write(sb)
                # wq4 recipe: manifest-index (file) order, name+shape+payload+scales
                off += len(b)
                embed_done = True
                print(f"  [{si}] {k}: i8t {a.shape} ({len(b)/1e6:.1f} MB)", flush=True)
            elif ("proj" in k or "mlp" in k or k == "lm_head.weight"):
                packed, s, rows, cols = quant_row_i4(a)
                selfcheck_roundtrip(a, packed, s, rows, cols, k)
                index[k] = {"fmt": "i4r", "offset": off, "rows": int(rows),
                            "cols": int(cols), "shape": list(a.shape)}
                payload_f.write(packed); pack_bytes.update(packed)
                sb = np.ascontiguousarray(s, dtype="<f8").tobytes()
                scales_f.write(sb)
                off += len(packed)
                print(f"  [{si}] {k}: i4r {a.shape} ({len(packed)/1e6:.1f} MB packed)", flush=True)
                del packed, s
            else:
                # norm/gain 1-D faces ride the gains file at the end (as i64)
                gains[k] = np.round(a.astype(np.float64) * 4096).astype(np.int64)
                continue
            del a
        del sd
        print(f"  shard {si+1}/{len(shards)} done", flush=True)
    assert embed_done, "embed face missing (untied 14B expected)"
    payload_f.close(); scales_f.close()
    payload_sha = sha16(open(os.path.join(OUT, "weights.i4.bin"), "rb").read())
    print(f"payload: {off/1e9:.2f} GB sha16={payload_sha}", flush=True)

    # wq4: the Rust loader's recipe verbatim — tensors in ALPHABETICAL index
    # order (name + "(rows, cols)" + payload + this tensor's scale rows), then
    # sorted gains (name + "(count,)" + i64 bytes). The serde_json map on the
    # consumer side iterates alphabetically; the digest convention follows the
    # loader, NOT the payload write order (which the manifest "order" array
    # pins separately for the scale spans).
    wq4 = hashlib.sha256()
    scales_all = np.fromfile(os.path.join(OUT, "scales.f64.bin"), dtype="<f8")
    payload_f = open(os.path.join(OUT, "weights.i4.bin"), "rb")
    spans = {}
    cum = 0
    for k2, e2 in index.items():
        spans[k2] = cum
        cum += e2["rows"] if e2["fmt"] == "i4r" else 1
    for k, e in sorted(index.items()):
        wq4.update(k.encode())
        wq4.update(str(tuple(e["shape"])).encode())
        payload_f.seek(e["offset"])
        if e["fmt"] == "i4r":
            n = (e["cols"] + 1) // 2
            wq4.update(payload_f.read(n * e["rows"]))
            wq4.update(scales_all[spans[k]:spans[k] + e["rows"]].astype("<f8").tobytes())
        else:
            wq4.update(payload_f.read(e["count"]))
            wq4.update(struct.pack("<d", e["scale"]))
    payload_f.close()
    for g in sorted(gains):
        gb = np.ascontiguousarray(gains[g], dtype="<i8").tobytes()
        wq4.update(g.encode())
        wq4.update(f"({len(gains[g])},)".encode())
        wq4.update(gb)
    with open(os.path.join(OUT, "gains.i64.bin"), "wb") as f:
        for k in sorted(gains):
            f.write(np.ascontiguousarray(gains[k], dtype="<i8").tobytes())
    # rope constants + gains write-order: pinned explicitly (the cross-language
    # ordering lesson — consumers must never re-derive an order from container
    # defaults). The gains manifest order MUST equal the file's sorted write
    # order above — the shard-major scramble (34zM1 §7-3: per-shard sorted
    # insertion vs the globally sorted file silently reassigned every layer's
    # gains from layer 2 on) is the reason this pin exists.
    # freqs/sqrt_hd are pure config constants for this model; the
    # p0-14b oracle manifest carries the oracle-computed values.
    p014 = json.load(open(os.path.join(VECTOR_ROOT, "p0-14b", "manifest.json"), encoding="utf-8"))

    man = {
        "vector_set": "p14-i4",
        "date": "2026-12-01",
        "model": "qwen3-14b-base",
        "quant": "i4v1",
        "tied": tied,
        "n_tokens": 384,
        # the payload/scales WRITE order, explicit: Rust serde_json maps sort
        # object keys alphabetically, so index iteration cannot recover this
        # order on the consumer side (34zM1 §7-2b live-fire lesson)
        "order": list(index.keys()),
        "note": "n_tokens=384: the spike reconciliation unit (p0-06b ids). The miner's 388-row autoregressive face (384+4 sampled continuations) is a §7-2b window concern, not a pack field.",
        # compact config face — the SAME keys the oracle vector sets carry
        # (the CUDA/WGSL loaders jusize() these; the raw HF cfg is not usable)
        "config": {
            "h": cfg["hidden_size"], "l": cfg["num_hidden_layers"],
            "nh": cfg["num_attention_heads"], "kvh": cfg["num_key_value_heads"],
            "hd": cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            "rep": cfg["num_attention_heads"] // cfg["num_key_value_heads"],
            "vocab": cfg["vocab_size"], "inter": cfg["intermediate_size"],
        },
        "ids": {"file": os.path.join(P0DIR, "ids.i64.bin"), "sha16": sha16(ids.astype("<i8").tobytes())},
        "weights": {"dtype": "i4+scale-f64", "bin": "weights.i4.bin", "sha16": payload_sha, "index": index},
        "gains": {"bin": "gains.i64.bin", "count": len(gains), "order": sorted(gains.keys()), "counts": {k: int(np.asarray(gains[k]).size) for k in gains}},
        "freqs_q": p014["freqs_q"],
        "sqrt_hd_bits": p014["sqrt_hd_bits"],
        "pack": {"lm_key": "lm_head.weight", "wq4": wq4.hexdigest()[:16]},
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "ids.i64.bin"), "wb") as f:
        f.write(ids.astype("<i8").tobytes())

    with open(os.path.join(OUT, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        for fn in sorted(os.listdir(OUT)):
            if fn == "SHA256SUMS":
                continue
            fp = os.path.join(OUT, fn)
            if not os.path.isfile(fp):
                continue  # side-dirs (expected/) are not pack payloads
            h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            f.write(f"{h}  {fn}\n")
    print(f"pack -> {OUT}  wq4={man['pack']['wq4']}  GEN DONE", flush=True)


if __name__ == "__main__":
    main()
