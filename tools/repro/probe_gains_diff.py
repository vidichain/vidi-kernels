# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""probe_gains_diff.py -- 34zM1 §7-3 forensics: the L2 bisect diverged at the
very first boundary (s1_h_fx) with identical x and identical fx.rmsnorm_fx —
so the two gains faces differ. Compare the pack's baked gains.i64.bin face
against the oracle's ora.gain (bf16->int quantization face) tensor by tensor;
report the first mismatching tensor, per-layer equality map, dtypes, max|dx|.
"""
import os, sys, json, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kernels"))
from oracle_w2kernel_v01 import Oracle
from walk_l2_i4 import load_i4_face

PACK = os.path.join(REPO, "vectors", "p14-i4")
# env-only (34zW24 E5 ruling): no host path is baked into the public repo
MODEL = os.environ.get("VIDI_MODEL_14B") or ""
if not MODEL:
    sys.exit("probe_gains_diff: set VIDI_MODEL_14B to the qwen3-14b-base model dir")


def sha16(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def main():
    man, WQ, gains = load_i4_face()
    print(f"pack gains: {len(gains)} tensors", flush=True)

    cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
    import torch, glob
    shards = sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors")))
    raw = {}
    for p in shards:
        from safetensors.torch import load_file
        sd = load_file(p)
        for k, v in sd.items():
            raw[k] = (v.float() if v.dtype == torch.bfloat16 else v).contiguous().numpy()
        del sd
    print("safetensors loaded", flush=True)
    ora = Oracle(raw, cfg)
    del raw
    print("oracle constructed", flush=True)

    ok_keys = sorted(k for k in gains if k in ora.gain)
    print(f"comparable keys: {len(ok_keys)}; pack-only={sorted(set(gains)-set(ora.gain))[:4]} "
          f"oracle-only={sorted(set(ora.gain)-set(gains))[:4]}", flush=True)
    bad = []
    for k in ok_keys:
        a = gains[k]
        b = np.asarray(ora.gain[k])
        same = a.shape == b.shape and np.array_equal(a.astype(np.int64), b.astype(np.int64))
        if not same:
            bad.append(k)
    print(f"\nmismatching gain tensors: {len(bad)} / {len(ok_keys)}", flush=True)
    for k in bad[:10]:
        a = gains[k]; b = np.asarray(ora.gain[k])
        d = (a.astype(np.float64) - b.astype(np.float64))
        print(f"  {k}: pack sha16={sha16(a)} dtype={a.dtype} shape={a.shape} | "
              f"oracle sha16={sha16(b)} dtype={b.dtype} shape={b.shape} | "
              f"max|d|={np.abs(d).max() if a.shape==b.shape else 'SHAPE'} ndiff={int((d!=0).sum()) if a.shape==b.shape else '-'}",
              flush=True)
    # per-layer input_layernorm equality map (where does agreement end?)
    L = cfg["num_hidden_layers"]
    marks = []
    for li in range(L):
        k = f"model.layers.{li}.input_layernorm.weight"
        if k in ok_keys:
            a = gains[k]; b = np.asarray(ora.gain[k])
            marks.append("." if (a.shape == np.asarray(b).shape and np.array_equal(a.astype(np.int64), b.astype(np.int64))) else "X")
    print(f"per-layer input_layernorm map (L0..L{L-1}): {''.join(marks)}", flush=True)
    if bad:
        print(f"FIRST MISMATCH: {bad[0]}", flush=True)


if __name__ == "__main__":
    main()
