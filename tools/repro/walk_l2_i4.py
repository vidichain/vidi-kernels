# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""walk_l2_i4.py -- 34zM1 §7-2b forensics: walk oracle layer 2 from the CUDA
dump's L1 output, saving every intermediate stage array + hash so the CUDA
P2_TRACE stage hashes can be compared one op at a time.

Inputs : _tapewin/L1.i64 (the CUDA forward's post-L1 x, i64 LE, T×H)
         vectors/p14-i4 (the int4 face)
         p0-14b manifest (freqs_q / sqrt_hd_bits / expected — rope constants)
Outputs: _l2stages_np/*.npy per stage + printed sha256[:16] per stage.
"""
import os, sys, json, hashlib, glob, struct
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "kernels"))
import norma_fx as fx
from oracle_w2kernel_v01 import Oracle, q16, GAIN, ACT_Q, I32MIN, I32MAX

REPOK = os.path.dirname(REPO)
# env-only (34zW24 E5 ruling): no host path is baked into the public repo
MODEL = os.environ.get("VIDI_MODEL_14B") or ""
if not MODEL:
    sys.exit("walk_l2_i4: set VIDI_MODEL_14B to the qwen3-14b-base model dir")
PACK = os.path.join(REPO, "vectors", "p14-i4")
DUMP = os.path.join(REPO, "_tapewin")
STAGES = os.path.join(REPO, "_l2stages_np")
os.makedirs(STAGES, exist_ok=True)


def load_i4_face():
    man = json.load(open(os.path.join(PACK, "manifest.json"), encoding="utf-8"))
    idx = man["weights"]["index"]
    spans = {}
    cum = 0
    for k in man["order"]:
        e = idx[k]
        spans[k] = cum
        cum += e["rows"] if e["fmt"] == "i4r" else 1
    scales = np.fromfile(os.path.join(PACK, "scales.f64.bin"), dtype="<f8")
    pf = open(os.path.join(PACK, "weights.i4.bin"), "rb")
    WQ = {}
    for k, e in sorted(idx.items()):
        rows, cols = e["shape"]
        pf.seek(e["offset"])
        if e["fmt"] == "i4r":
            n = (cols + 1) // 2
            packed = np.frombuffer(pf.read(n * rows), dtype=np.uint8).reshape(rows, n)
            lo = (packed & 0xF).astype(np.int8)
            hi = ((packed >> 4) & 0xF).astype(np.int8)
            lo = np.where(lo >= 8, lo - 16, lo)
            hi = np.where(hi >= 8, hi - 16, hi)
            inter = np.empty((rows, n * 2), dtype=np.int8)
            inter[:, 0::2] = lo
            inter[:, 1::2] = hi
            w8 = np.ascontiguousarray(inter[:, :cols])
            WQ[k] = w8, scales[spans[k]:spans[k] + rows].copy()
        else:
            count = e["count"]
            pf.seek(e["offset"])
            w8 = np.frombuffer(pf.read(count), dtype=np.int8).reshape(e["shape"])
            WQ[k] = w8, np.float64(e["scale"])
    pf.close()
    gains_blob = open(os.path.join(PACK, "gains.i64.bin"), "rb").read()
    counts = man["gains"]["counts"]
    gains = {}
    cursor = 0
    for g in man["gains"]["order"]:
        c = counts[g]
        gains[g] = np.frombuffer(gains_blob[cursor:cursor + c * 8], dtype="<i8").copy()
        cursor += c * 8
    return man, WQ, gains


def main():
    man, WQ, gains = load_i4_face()
    cfg = man["config"]
    H, L, NH, KVH = cfg["h"], cfg["l"], cfg["nh"], cfg["kvh"]
    HD, REP, VOCAB = cfg["hd"], cfg["rep"], cfg["vocab"]
    SQRT_HD = struct.unpack("<d", bytes.fromhex(man["sqrt_hd_bits"]))[0]
    freqs_q = np.array(man["freqs_q"], dtype=np.int64)

    t = 384
    pos = np.arange(t, dtype=np.int64)
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    x = np.fromfile(os.path.join(DUMP, "L1.i64"), dtype="<i8")
    assert x.size == t * H, (x.size, t * H)
    x = x.reshape(t, H)
    print(f"x from CUDA L1: sha16={hashlib.sha256(x.astype('<i8').tobytes()).hexdigest()[:16]}", flush=True)

    li = 2
    p = f"model.layers.{li}."
    ST = {}

    def save(name, arr):
        arr = np.ascontiguousarray(arr)
        np.save(os.path.join(STAGES, name + ".npy"), arr)
        h = hashlib.sha256(arr.astype("<i8").tobytes()).hexdigest()[:16]
        ST[name] = h
        print(f"  {name}: {h} (n={arr.size})", flush=True)

    h_fx = fx.rmsnorm_fx(x, gains[p + "input_layernorm.weight"], ACT_Q)
    save("s1_h_fx", h_fx.astype(np.int64))

    def gemm(src_i, name):
        w8, s = WQ[name]
        a, step = q16(src_i)
        S = np.einsum("tk,rk->tr", a.astype(np.float64), w8.astype(np.float64), optimize=False)
        fxv = (S.astype(np.float64) * step) * (s if np.ndim(s) == 0 else s[None, :])
        return np.clip(np.round(fxv), I32MIN, I32MAX).astype(np.int64), fxv

    q_raw, q_fxv = gemm(h_fx, p + "self_attn.q_proj.weight")
    save("s2_q_raw", q_raw)
    k_raw, _ = gemm(h_fx, p + "self_attn.k_proj.weight")
    save("s3_k_raw", k_raw)
    v_raw, _ = gemm(h_fx, p + "self_attn.v_proj.weight")
    save("s4_v_raw", v_raw)
    q_raw3 = q_raw.reshape(t, NH, HD)
    qn = np.broadcast_to(gains[p + "self_attn.q_norm.weight"], q_raw3.shape)
    # rope via the oracle's own helper (needs the instance-less form): replicate
    # the math with the same fx primitives
    def rope(t3):
        tt = np.transpose(t3, (1, 0, 2)).astype(np.int64)
        ang = pos[:, None] * freqs_q[None, :]
        s_, c = fx.cordic_sincos(ang)
        s_ = s_[None, :, :]; c = c[None, :, :]
        half = HD // 2
        a, b = tt[..., :half], tt[..., half:]
        o = np.empty_like(tt)
        o[..., :half] = fx.rne_shift(a * c - b * s_, 30)
        o[..., half:] = fx.rne_shift(b * c + a * s_, 30)
        return np.clip(o, I32MIN, I32MAX).astype(np.int64).transpose(1, 0, 2)
    q_fx = rope(fx.rmsnorm_fx(q_raw3, qn, ACT_Q))
    save("s5_q_fx", q_fx.reshape(t, -1))
    k_raw3 = k_raw.reshape(t, KVH, HD)
    kn = np.broadcast_to(gains[p + "self_attn.k_norm.weight"], k_raw3.shape)
    k_fx = rope(fx.rmsnorm_fx(k_raw3, kn, ACT_Q))
    save("s6_k_fx", k_fx.reshape(t, -1))
    # scores
    q16m, qs = q16(q_fx)
    k16m, ks = q16(np.repeat(k_fx.reshape(t, KVH, HD), REP, axis=1))
    sc = np.empty((t, NH, t), dtype=np.float64)
    for hh in range(NH):
        acc = q16m[:, hh, :].astype(np.int64) @ k16m[:, hh, :].astype(np.int64).T
        sc[:, hh, :] = ((acc.astype(np.float64) * qs) * ks) / (2 ** (2 * ACT_Q)) / SQRT_HD
    sc = np.where(mask[:, None, :], np.float64(-1e30), sc)
    sc32 = np.clip(np.round(sc * GAIN), I32MIN, I32MAX).astype(np.int64)
    save("s7_sc32", sc32.reshape(t, -1))
    nclip = int((sc * GAIN > I32MAX).sum() + (sc * GAIN < I32MIN).sum())
    print(f"  sc32 clip events: {nclip}", flush=True)
    probs = fx.softmax_fx(sc32.astype(np.int64), ACT_Q)
    v_rep = np.repeat(v_raw.reshape(t, KVH, HD), REP, axis=1)
    v_rep_i = np.repeat(v_raw.reshape(t, KVH, HD), REP, axis=1)
    v16, vs = q16(v_rep_i)
    v16_i = np.round(v16).astype(np.int64)
    attn_T = np.empty((t, NH, HD), dtype=np.int64)
    for hh in range(NH):
        attn_T[:, hh, :] = probs[:, hh, :] @ v16_i[:, hh, :]
    save("s8_attn", attn_T.reshape(t, -1))
    o_w8, o_s = WQ[p + "self_attn.o_proj.weight"]
    # oracle semantics verbatim (gen_vectors_14b): RAW attention (i64, the
    # quantized-v units) @ o_w — NO re-quantization — then the V step converts
    # the units back. The spurious q16 here was the §7-2b bug.
    S_o = np.einsum("tk,rk->tr", attn_T.reshape(t, -1).astype(np.float64), o_w8.astype(np.float64), optimize=False)
    a_fx = np.clip(np.round((S_o.astype(np.float64) * vs) * o_s[None, :] / GAIN), I32MIN, I32MAX).astype(np.int64)
    save("s9_a_fx", a_fx)
    x_mid = x + a_fx
    save("s10_x_mid", x_mid)
    h2 = fx.rmsnorm_fx(x_mid, gains[p + "post_attention_layernorm.weight"], ACT_Q)
    save("s11_h2", h2.astype(np.int64))
    g_raw, _ = gemm(h2, p + "mlp.gate_proj.weight")
    u_raw, _ = gemm(h2, p + "mlp.up_proj.weight")
    act = np.clip(fx.rne_shift(fx.silu_fx(g_raw.astype(np.int64), ACT_Q) * u_raw.astype(np.int64), ACT_Q), I32MIN, I32MAX)
    save("s12_act", act)
    d_w8, d_s = WQ[p + "mlp.down_proj.weight"]
    # oracle semantics verbatim (gen_expected_14b_i4 L130-131): RAW act (i64,
    # the silu·up fx face) @ down_w — NO q16 re-quantization — × the row scale.
    # The spurious q16 here was the second §7-2b walk bug (o_proj was the
    # first); int16 quantization noise is exactly the ±1..4 scattered LSB
    # diff face the first walk showed against CUDA.
    S_d = np.einsum("tk,rk->tr", act.astype(np.float64), d_w8.astype(np.float64), optimize=False)
    d_fx = np.clip(np.round(S_d.astype(np.float64) * d_s[None, :]), I32MIN, I32MAX).astype(np.int64)
    x_out = x_mid + d_fx
    save("s13_x_out", x_out)

    cuda_l2 = np.fromfile(os.path.join(DUMP, "L2.i64"), dtype="<i8").reshape(t, H)
    same = np.array_equal(x_out, cuda_l2)
    diffn = int((x_out != cuda_l2).sum())
    print(f"x_out == CUDA L2: {same} (diff elems {diffn} / {x_out.size})", flush=True)
    if not same:
        d = np.abs(x_out.astype(np.float64) - cuda_l2.astype(np.float64))
        idxs = np.argwhere(x_out != cuda_l2)[:8]
        for ij in idxs:
            print(f"  first diffs at {tuple(ij)}: oracle {x_out[tuple(ij)]} vs cuda {cuda_l2[tuple(ij)]}")
    json.dump(ST, open(os.path.join(STAGES, "stages.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
