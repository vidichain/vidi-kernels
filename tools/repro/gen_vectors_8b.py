# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""gen_vectors_8b.py -- 8B conformance vector generator (2026-11-15; an exact
clone of gen_vectors_14b.py, differing only in model/output/date)
=====================================================================
Sources: the oracle (a413eb14ae7e6a51, frozen) + qwen3-8b-base safetensors
(5 shards, bf16->f32 lossless widening -- bf16 is a subset of f32, bit-exact;
three-vote fingerprint in H6-8B section 9.1).
Same structure as gen_vectors_p0.py; differences: (1) weight source =
safetensors instead of npz; (2) untied (lm_head.weight, oracle fail-closed
resolution); (3) ids reused from p0-06b (same 384-token unit, comparable
across scales); (4) weights.bin written streaming (27.5GB, no in-memory join).
Significance: first end-to-end live exercise of the untied-head resolution and
the embed per-tensor scalar-quantization path (p0-06b is tied); also produces
the 8B substrate for the Rust-side measurements.
Self-check: the instrumented forward tape/logits must be bit-identical to
ora.forward, else it aborts.
Usage: python -I tools/repro/gen_vectors_8b.py
(~15-25 min: WQ quantization + double forward + writes ~42GB)
"""
import os, sys, json, hashlib, struct, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))          # .../vidi-kernels
sys.path.insert(0, HERE)                               # oracle_w2kernel_v01
sys.path.insert(0, os.path.join(HERE, "kernels"))      # norma_fx
import norma_fx as fx
from oracle_w2kernel_v01 import Oracle, q16, xgemm64, Q, ACT_Q, GAIN, I32MIN, I32MAX

VECTOR_ROOT = os.environ.get("VIDI_VECTOR_ROOT") or os.path.join(REPO, "vectors")
OUT = os.path.join(VECTOR_ROOT, "p0-8b")
MODEL = os.environ.get("VIDI_MODEL_8B") or os.path.join(REPO, "models", "qwen3-8b-base")
P0DIR = os.environ.get("VIDI_P0_IDS") or os.path.join(VECTOR_ROOT, "p0-06b")


def sha16(b):
    return hashlib.sha256(b).hexdigest()[:16]


def load_safetensors_f32(paths):
    import torch
    from safetensors.torch import load_file
    raw = {}
    for p in paths:
        sd = load_file(p)
        for k, v in sd.items():
            if v.dtype == torch.bfloat16:
                v = v.float()  # bf16 -> f32 lossless widening
            raw[k] = v.contiguous().numpy()
        del sd
        print(f"  loaded {os.path.basename(p)} (cumulative {len(raw)} tensors)", flush=True)
    return raw


def main():
    cfg = json.load(open(os.path.join(MODEL, "config.json"), encoding="utf-8"))
    shards = sorted(glob.glob(os.path.join(MODEL, "model-*.safetensors")))
    assert shards, "safetensors shards missing"
    print(f"loading {len(shards)} shards ...", flush=True)
    raw = load_safetensors_f32(shards)
    assert "lm_head.weight" in raw or "model.lm_head.weight" in raw, "untied head missing"
    assert "model.embed_tokens.weight" in raw, "embed missing"

    # ids reused from p0-06b (same 384-token unit)
    ids = np.frombuffer(open(os.path.join(P0DIR, "ids.i64.bin"), "rb").read(), dtype="<i8")
    # note: Oracle.__init__ pops every entry of raw (quantizes while consuming) --
    # any direct read of raw must happen before that
    inter = int(raw["model.layers.0.mlp.gate_proj.weight"].shape[0])
    dt = "float32"

    # ---- weights.bin streaming (must precede Oracle; sequential per-tensor
    #      writes + rolling sha)
    os.makedirs(OUT, exist_ok=True)
    order = sorted(raw.keys())
    index = {}
    h_stream = hashlib.sha256()
    off = 0
    with open(os.path.join(OUT, f"weights.{dt}.bin"), "wb") as f:
        for n in order:
            a = np.ascontiguousarray(raw[n], dtype=np.float32)
            b = a.tobytes()
            index[n] = {"offset": off, "count": int(a.size), "shape": list(a.shape)}
            f.write(b)
            h_stream.update(b)
            off += len(b)
            del a, b
    wbytes_sha = h_stream.hexdigest()[:16]
    print(f"weights.bin written: {off/1e9:.2f} GB sha16={wbytes_sha}", flush=True)

    ora = Oracle(raw, cfg)
    t = len(ids)
    pos = np.arange(t, dtype=np.int64)
    dt = "float32"
    print(f"config: h={ora.H} L={ora.L} NH={ora.NH} KVH={ora.KVH} HD={ora.HD} "
          f"REP={ora.REP} vocab={ora.VOCAB} inter={inter} lm_key={ora.lm_key} "
          f"tied={bool(cfg.get('tie_word_embeddings', False))}", flush=True)

    # ---- instrumented forward (same formulas as oracle.forward, collecting
    #      per-layer x_i); cross-checked against the real oracle at the end
    emb_w8, emb_s = ora.WQ["model.embed_tokens.weight"]
    if np.ndim(emb_s) == 0:
        x = np.round(emb_w8[ids].astype(np.float64) * emb_s * GAIN).astype(np.int64)
    else:
        x = np.round(emb_w8[ids].astype(np.float64) * emb_s[ids][:, None] * GAIN).astype(np.int64)
    x_layers = []
    mask = np.triu(np.ones((t, t), dtype=bool), 1)
    for li in range(ora.L):
        p = f"model.layers.{li}."
        h_fx = fx.rmsnorm_fx(x, ora.gain[p + "input_layernorm.weight"], ACT_Q)
        q_raw = ora.gemm(h_fx, p + "self_attn.q_proj.weight").reshape(t, ora.NH, ora.HD)
        k_raw = ora.gemm(h_fx, p + "self_attn.k_proj.weight").reshape(t, ora.KVH, ora.HD)
        v_fx = ora.gemm(h_fx, p + "self_attn.v_proj.weight")
        qn = np.broadcast_to(ora.gain[p + "self_attn.q_norm.weight"], q_raw.shape)
        q_fx = ora.rope(fx.rmsnorm_fx(q_raw, qn, ACT_Q), pos)
        kn = np.broadcast_to(ora.gain[p + "self_attn.k_norm.weight"], k_raw.shape)
        k_sm = fx.rmsnorm_fx(k_raw, kn, ACT_Q)
        k_fx = np.repeat(ora.rope(k_sm, pos), ora.REP, axis=1)
        v_rep = np.repeat(v_fx.reshape(t, ora.KVH, ora.HD), ora.REP, axis=1)
        q16m, qs = q16(q_fx)
        k16m, ks = q16(k_fx)
        sc = np.empty((t, ora.NH, t), dtype=np.float64)
        for hh in range(ora.NH):
            acc = q16m[:, hh, :].astype(np.int64) @ k16m[:, hh, :].astype(np.int64).T
            sc[:, hh, :] = ((acc.astype(np.float64) * qs) * ks) / (2 ** (2 * ACT_Q)) / ora.SQRT_HD
        sc = np.where(mask[:, None, :], np.float64(-1e30), sc)
        sc32 = np.clip(np.round(sc * GAIN), I32MIN, I32MAX).astype(np.int32)
        probs = fx.softmax_fx(sc32.astype(np.int64), ACT_Q)
        v16, vs = q16(v_rep)
        v16_i = np.round(v16).astype(np.int64)
        attn_T = np.empty((t, ora.NH, ora.HD), dtype=np.int64)
        for hh in range(ora.NH):
            attn_T[:, hh, :] = probs[:, hh, :] @ v16_i[:, hh, :]
        o_w8, o_s = ora.WQ[p + "self_attn.o_proj.weight"]
        S_o = xgemm64(attn_T.reshape(t, ora.QDIM).astype(np.float64), o_w8.astype(np.float64).T)
        a_fx = np.clip(np.round((S_o.astype(np.float64) * vs) * o_s[None, :] / GAIN), I32MIN, I32MAX).astype(np.int64)
        x = x + a_fx
        h2 = fx.rmsnorm_fx(x, ora.gain[p + "post_attention_layernorm.weight"], ACT_Q)
        g_raw = ora.gemm(h2, p + "mlp.gate_proj.weight")
        u_raw = ora.gemm(h2, p + "mlp.up_proj.weight")
        act = np.clip(fx.rne_shift(fx.silu_fx(g_raw.astype(np.int64), ACT_Q) * u_raw.astype(np.int64), ACT_Q), I32MIN, I32MAX)
        d_w8, d_s = ora.WQ[p + "mlp.down_proj.weight"]
        S_d = xgemm64(act.astype(np.float64), d_w8.astype(np.float64).T)
        d_fx = np.clip(np.round(S_d.astype(np.float64) * d_s[None, :]), I32MIN, I32MAX).astype(np.int64)
        x = x + d_fx
        x_layers.append(x.copy())
        if li % 10 == 0:
            print(f"  L{li}/{ora.L}", flush=True)
    h_fx = fx.rmsnorm_fx(x, ora.gain["model.norm.weight"], ACT_Q)
    lm_w8, lm_s = ora.WQ[ora.lm_key]
    S_lm = xgemm64(h_fx.astype(np.float64), lm_w8.astype(np.float64).T)
    logits_int = np.round(S_lm.astype(np.float64) * lm_s[None, :] / GAIN).astype(np.int64)
    tape_mine = [hashlib.sha256(xl.astype("<i8").tobytes()).hexdigest()[:16] for xl in x_layers]

    print("cross-check vs oracle.forward ...", flush=True)
    tape_ref, lgr_ref, lgi_ref = ora.forward(ids)
    assert tape_ref == tape_mine, "instrumented forward tape != oracle tape (transcription drift!)"
    assert np.array_equal(lgi_ref, logits_int), "instrumented forward logits != oracle"
    print("  cross-check bitwise OK", flush=True)

    # ---- write out (weights.bin streamed; no in-memory join)
    os.makedirs(os.path.join(OUT, "expected", "pack"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "expected", "gains"), exist_ok=True)

    for n, (w8, s) in ora.WQ.items():
        sani = n.replace("/", "__")
        with open(os.path.join(OUT, "expected", "pack", f"{sani}.w8.bin"), "wb") as f:
            f.write(np.ascontiguousarray(w8, dtype=np.int8).tobytes())
        with open(os.path.join(OUT, "expected", "pack", f"{sani}.s.bin"), "wb") as f:
            f.write(np.ascontiguousarray(s, dtype="<f8").tobytes())
    for n, g in ora.gain.items():
        sani = n.replace("/", "__")
        with open(os.path.join(OUT, "expected", "gains", f"{sani}.bin"), "wb") as f:
            f.write(np.ascontiguousarray(g, dtype="<i8").tobytes())
    with open(os.path.join(OUT, "expected", "logits.bin"), "wb") as f:
        f.write(logits_int.astype("<i8").tobytes())

    ids_bytes = ids.astype("<i8").tobytes()

    wq = hashlib.sha256()
    for n in sorted(ora.WQ):
        w8, s = ora.WQ[n]
        wq.update(n.encode())
        wq.update(str(w8.shape).encode())
        wq.update(np.ascontiguousarray(w8, dtype=np.int8).tobytes())
        wq.update(np.ascontiguousarray(s, dtype="<f8").tobytes())
    for n in sorted(ora.gain):
        g = ora.gain[n]
        wq.update(n.encode())
        wq.update(str(g.shape).encode())
        wq.update(np.ascontiguousarray(g, dtype="<i8").tobytes())

    man = {
        "vector_set": "p0-8b",
        "date": "2026-11-15",
        "model": "qwen3-8b-base",
        "oracle_sha16": "a413eb14ae7e6a51",
        "tied": bool(cfg.get("tie_word_embeddings", False)),
        "config": {"h": ora.H, "l": ora.L, "nh": ora.NH, "kvh": ora.KVH, "hd": ora.HD,
                   "rep": ora.REP, "vocab": ora.VOCAB, "inter": inter},
        "n_tokens": int(t),
        "freqs_q": [int(v) for v in ora.freqs_q],
        "sqrt_hd_bits": struct.pack("<d", ora.SQRT_HD).hex(),
        "weights": {"dtype": dt, "bin": f"weights.{dt}.bin", "sha16": wbytes_sha, "index": index},
        "ids": {"file": "ids.i64.bin", "sha16": sha16(ids_bytes)},
        "pack": {"lm_key": ora.lm_key, "wq": wq.hexdigest()[:16]},
        "expected": {
            "tape": tape_ref,
            "logits": {"file": "expected/logits.bin", "sha16": sha16(logits_int.astype("<i8").tobytes())},
            "logits_top1_first16": [int(v) for v in logits_int[:-1].argmax(-1)[:16]],
        },
    }
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1, ensure_ascii=False)
    with open(os.path.join(OUT, "ids.i64.bin"), "wb") as f:
        f.write(ids_bytes)

    total = off + logits_int.nbytes + sum(
        os.path.getsize(os.path.join(OUT, "expected", sub, fn))
        for sub, fns in (("pack", os.listdir(os.path.join(OUT, "expected", "pack"))),
                         ("gains", os.listdir(os.path.join(OUT, "expected", "gains"))))
        for fn in fns)
    print(f"vectors -> {OUT}", flush=True)
    print(f"tape[0..2]={tape_ref[:3]} logits_top1[:4]={man['expected']['logits_top1_first16'][:4]} wq={man['pack']['wq']}", flush=True)
    print(f"total ~{total/1e9:.2f} GB  GEN DONE", flush=True)


if __name__ == "__main__":
    main()
