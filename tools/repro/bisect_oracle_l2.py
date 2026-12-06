# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""bisect_oracle_l2.py -- 34zM1 §7-3 forensics: run the ORACLE's exact L2 body
(gen_expected_14b_i4.py lines 97-132, verbatim) from the CUDA L1 dump — the
same start the walk used (hash 1e666ff1e274f3f9) — and hash every stage
boundary with the walk's normalization (astype('<i8') sha256[:16]), then
diff against the walk's saved _l2stages_np/stages.json. The first divergent
boundary is the diverging op.

Inputs : _tapewin/L1.i64, vectors/p14-i4, the 14b safetensors
Outputs: _bisect_l2.txt — per-boundary oracle-vs-walk hash table + verdict.
"""
import os, sys, json, hashlib, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kernels"))
import norma_fx as fx
from oracle_w2kernel_v01 import Oracle, q16, xgemm64, GAIN, ACT_Q, I32MIN, I32MAX

VECTOR_ROOT = os.environ.get("VIDI_VECTOR_ROOT") or os.path.join(REPO, "vectors")
PACK = os.path.join(VECTOR_ROOT, "p14-i4")
# env-only (34zW24 E5 ruling): the env fallback used to name a host path
MODEL = os.environ.get("VIDI_MODEL_14B") or ""
if not MODEL:
    sys.exit("bisect_oracle_l2: set VIDI_MODEL_14B to the qwen3-14b-base model dir")
DUMP = os.path.join(REPO, "_tapewin")
STAGES = os.path.join(REPO, "_l2stages_np")


def unpack_i4_rows(payload, offset, rows, cols):
    n = (cols + 1) // 2
    payload.seek(offset)
    packed = np.frombuffer(payload.read(rows * n), dtype=np.uint8).reshape(rows, n)
    lo = (packed & 0xF).astype(np.int8)
    hi = ((packed >> 4) & 0xF).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    inter = np.empty((rows, n * 2), dtype=np.int8)
    inter[:, 0::2] = lo
    inter[:, 1::2] = hi
    return np.ascontiguousarray(inter[:, :cols])


def main():
    walk_st = json.load(open(os.path.join(STAGES, "stages.json"), encoding="utf-8"))

    man = json.load(open(os.path.join(PACK, "manifest.json"), encoding="utf-8"))
    assert man["quant"] == "i4v1", "unexpected pack format"
    idx = man["weights"]["index"]
    keys = list(idx.keys())

    cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
    shards = sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors")))
    raw = {}
    import torch
    for p in shards:
        from safetensors.torch import load_file
        sd = load_file(p)
        for k, v in sd.items():
            raw[k] = (v.float() if v.dtype == torch.bfloat16 else v).contiguous().numpy()
        del sd
    print("safetensors loaded", flush=True)

    ora = Oracle(raw, cfg)
    del raw
    print("oracle constructed; overwriting WQ with the int4 face ...", flush=True)

    payload = open(os.path.join(PACK, "weights.i4.bin"), "rb")
    scales = np.fromfile(os.path.join(PACK, "scales.f64.bin"), dtype="<f8")
    sc_cursor = 0
    for k in keys:
        e = idx[k]
        if e["fmt"] == "i8t":
            payload.seek(e["offset"])
            w8 = np.frombuffer(payload.read(e["count"]), dtype=np.int8).reshape(e["shape"])
            ora.WQ[k] = w8, np.float64(e["scale"])
            sc_cursor += 1
        else:
            rows, cols = e["rows"], e["cols"]
            w8 = unpack_i4_rows(payload, e["offset"], rows, cols)
            s = scales[sc_cursor:sc_cursor + rows]
            assert len(s) == rows
            sc_cursor += rows
            ora.WQ[k] = w8, s
    payload.close()
    assert sc_cursor == len(scales), f"scale cursor {sc_cursor} != file rows {len(scales)}"
    print("WQ = int4 face (%d tensors)" % len(ora.WQ), flush=True)

    t = 384
    pos = np.arange(t, dtype=np.int64)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    x = np.fromfile(os.path.join(DUMP, "L1.i64"), dtype="<i8")
    assert x.size == t * ora.H, (x.size, t * ora.H)
    x = x.reshape(t, ora.H)
    print(f"x start sha16={hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()[:16]}", flush=True)

    R = {}

    def dump(name, arr):
        arr = np.ascontiguousarray(arr)
        h = hashlib.sha256(arr.astype("<i8").tobytes()).hexdigest()[:16]
        R[name] = h
        mark = "==" if walk_st.get(name) == h else "!!"
        print(f"  [{mark}] {name}: oracle {h}  walk {walk_st.get(name)}", flush=True)
        return h

    p = "model.layers.2."
    # ---- verbatim gen_expected_14b_i4 L97-132 (li = 2) ----
    h_fx = fx.rmsnorm_fx(x, ora.gain[p + "input_layernorm.weight"], ACT_Q)
    dump("s1_h_fx", h_fx.astype(np.int64))
    q_raw = ora.gemm(h_fx, p + "self_attn.q_proj.weight").reshape(t, ora.NH, ora.HD)
    dump("s2_q_raw", q_raw)
    k_raw = ora.gemm(h_fx, p + "self_attn.k_proj.weight").reshape(t, ora.KVH, ora.HD)
    dump("s3_k_raw", k_raw)
    v_fx = ora.gemm(h_fx, p + "self_attn.v_proj.weight")
    dump("s4_v_raw", v_fx)
    qn = np.broadcast_to(ora.gain[p + "self_attn.q_norm.weight"], q_raw.shape)
    q_fx = ora.rope(fx.rmsnorm_fx(q_raw, qn, ACT_Q), pos)
    dump("s5_q_fx", q_fx.reshape(t, -1))
    kn = np.broadcast_to(ora.gain[p + "self_attn.k_norm.weight"], k_raw.shape)
    k_sm = fx.rmsnorm_fx(k_raw, kn, ACT_Q)
    k_fx = np.repeat(ora.rope(k_sm, pos), ora.REP, axis=1)
    dump("s6_k_fx", k_fx.reshape(t, -1))
    q16m, qs = q16(q_fx)
    k16m, ks = q16(k_fx)
    sc = np.empty((t, ora.NH, t), dtype=np.float64)
    for hh in range(ora.NH):
        acc = q16m[:, hh, :].astype(np.int64) @ k16m[:, hh, :].astype(np.int64).T
        sc[:, hh, :] = ((acc.astype(np.float64) * qs) * ks) / (2 ** (2 * ACT_Q)) / ora.SQRT_HD
    sc = np.where(mask[:, None, :], np.float64(-1e30), sc)
    sc32 = np.clip(np.round(sc * GAIN), I32MIN, I32MAX).astype(np.int32)
    dump("s7_sc32", sc32.reshape(t, -1))
    probs = fx.softmax_fx(sc32.astype(np.int64), ACT_Q)
    v_rep = np.repeat(v_fx.reshape(t, ora.KVH, ora.HD), ora.REP, axis=1)
    v16, vs = q16(v_rep)
    v16_i = np.round(v16).astype(np.int64)
    attn_T = np.empty((t, ora.NH, ora.HD), dtype=np.int64)
    for hh in range(ora.NH):
        attn_T[:, hh, :] = probs[:, hh, :] @ v16_i[:, hh, :]
    dump("s8_attn", attn_T.reshape(t, -1))
    o_w8, o_s = ora.WQ[p + "self_attn.o_proj.weight"]
    S_o = xgemm64(attn_T.reshape(t, ora.QDIM).astype(np.float64), o_w8.astype(np.float64).T)
    a_fx = np.clip(np.round((S_o.astype(np.float64) * vs) * o_s[None, :] / GAIN), I32MIN, I32MAX).astype(np.int64)
    dump("s9_a_fx", a_fx)
    x = x + a_fx
    dump("s10_x_mid", x)
    h2 = fx.rmsnorm_fx(x, ora.gain[p + "post_attention_layernorm.weight"], ACT_Q)
    dump("s11_h2", h2.astype(np.int64))
    g_raw = ora.gemm(h2, p + "mlp.gate_proj.weight")
    u_raw = ora.gemm(h2, p + "mlp.up_proj.weight")
    act = np.clip(fx.rne_shift(fx.silu_fx(g_raw.astype(np.int64), ACT_Q) * u_raw.astype(np.int64), ACT_Q), I32MIN, I32MAX)
    dump("s12_act", act)
    d_w8, d_s = ora.WQ[p + "mlp.down_proj.weight"]
    S_d = xgemm64(act.astype(np.float64), d_w8.astype(np.float64).T)
    d_fx = np.clip(np.round(S_d.astype(np.float64) * d_s[None, :]), I32MIN, I32MAX).astype(np.int64)
    x = x + d_fx
    dump("s13_x_out", x)

    bad = [k for k in R if walk_st.get(k) != R[k]]
    print(f"\nVERDICT: {len(bad)} divergent boundaries: {bad if bad else 'NONE — oracle face == walk face'}", flush=True)
    if bad:
        first = min(bad, key=lambda k: int(k.split('_')[0][1:]))
        print(f"FIRST DIVERGENCE: {first}", flush=True)


if __name__ == "__main__":
    main()
