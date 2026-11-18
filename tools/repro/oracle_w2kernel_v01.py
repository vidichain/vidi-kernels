# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""W2 kernel semantic oracle v0.1 (2026-11-11)
=====================================================================
The executable semantics of the "W2 Kernel Semantic Specification v0.1" --
a numpy reference implementation of the language-independent semantics.
Acceptance against the frozen reference engine verify_v24_14b_h6.py
(sha256[:16] `212eae33126d1d53`, private engineering archive):
  [U] stage-by-stage bit equality: q16 / gemm / weight pack / rmsnorm / rope /
      softmax / silu (random inputs incl. the |t|>2^24 boundary regime)
  [E] end-to-end 0.6B: 4 exact-integer reconstruction points, +/-1 LSB
      tolerance; logits/top1/ppl aligned
  [D] self-determinism: two runs, logits+tape bit-identical
Discipline: read-only against the frozen chain; never modify it. This script
is the test-vector generator for group C of the W2 test matrix.
Semantic cornerstones (traps relative to the "obvious" implementation, all
pinned verbatim to the reference engine):
  (1) q16 dynamic-step division uses fp32 weak-scalar promotion:
      a = clip(round_f32(f32(t)/f32(step)), +/-32767)
      (PyTorch integer tensor x Python float scalar -> default dtype float32;
      proven by _dbg_probe_q16)
  (2) gemm rescale f64 order: round((S*step_a)*s_w), S = the exact integer sum
      (three-way bit equality proven by _dbg_probe_gemm)
  (3) embed: round((w8*s)*GAIN); scores: ((acc*qs)*ks)/2^24/sqrt(HD) --
      sqrt is IEEE correctly-rounded
  (4) attention weighted sum: v is first int16 dynamic-step quantized
      (v16, vs scalar); T = sum probs_fx*v16 (exact in int64)
  (5) o/down/lm: round((sum*w8)*(vs*)s[/GAIN|/GAIN]) -- exact integer
      reconstruction, a single /GAIN
      (o: round((S_o*vs)*o_s/GAIN) -- probe4 proved V24's attn_real@o_wd*GAIN
      consumes GAIN only once; V24 has 4 f64 real-valued matmuls whose BLAS
      ordering noise -> reconciliation tolerance +/-1 LSB; the bit-exact
      reading is this oracle's formula)
  (6) every nonlinearity = a frozen norma_fx operator (fx_tables fingerprint
      check)
"""
import os, sys, json, time, hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "kernels"))
import norma_fx as fx
import fx_tables as T

Q = fx.Q                 # 30 (fixed-point fractional bits of the transcendental constants)
ACT_Q = fx.ACT_Q         # 12 (activation fixed point)
GAIN = 1 << ACT_Q        # 4096
I32MIN, I32MAX = fx.I32_MIN, fx.I32_MAX
TABLE_FP = fx.verify_tables()          # fail-closed: fx_tables fingerprint


# ---------------------------------------------------------------- quantization (semantic traps 1+2)

def q16(t_i):
    """Activation dynamic-step quantization, verbatim reference semantics:
    a = clip(round_f32(f32(t)/f32(step)), +/-32767).
    t_i: integer array. Returns (integer-valued f64 array, step as Python float)."""
    amax = int(np.abs(t_i).max())
    step = max(amax / 32767.0, 1e-12)
    q = t_i.astype(np.float32) / np.float32(step)      # fp32 weak-scalar promotion semantics
    a = np.clip(np.round(q), -32767.0, 32767.0)        # f32 half-to-even
    return a.astype(np.float64), step                  # integer values in an f64 carrier (exact widening)


def xgemm64(a_f64, w8_T_f64, chunk=1024):
    """Exact integer matmul: a (M,K) integer-valued f64 x w8.T (K,N) f64 -> int64 (M,N).
    Chunked f64 partial sums are bit-exact under 2^53 -> round -> int64 accumulate
    (same structure as the h2 xgemm)."""
    M, K = a_f64.shape
    N = w8_T_f64.shape[1]
    acc = np.zeros((M, N), dtype=np.int64)
    for c0 in range(0, K, chunk):
        c1 = min(c0 + chunk, K)
        part = a_f64[:, c0:c1] @ w8_T_f64[c0:c1, :]
        acc += np.round(part).astype(np.int64)
    return acc


def gemm_out(S, step, s):
    """gemm rescale, f64 order: round((S*step)*s) -> clamp32 (int32 fx). s: scalar or [N]."""
    fxv = (S.astype(np.float64) * step) * (s if np.ndim(s) == 0 else s[None, :])
    return np.clip(np.round(fxv), I32MIN, I32MAX).astype(np.int32)


# ---------------------------------------------------------------- engine

class Oracle:
    def __init__(self, W_raw, cfg):
        self.H = cfg["hidden_size"]; self.L = cfg["num_hidden_layers"]
        self.NH = cfg["num_attention_heads"]; self.KVH = cfg["num_key_value_heads"]
        self.HD = cfg["head_dim"]; self.QDIM = self.NH * self.HD
        self.KVDIM = self.KVH * self.HD; self.REP = self.NH // self.KVH
        self.THETA = float(cfg["rope_theta"]); self.VOCAB = cfg["vocab_size"]
        self.SQRT_HD = self.HD ** 0.5
        # freqs: f64 computed at build time, canonical form = baked into the pack;
        # at verification time recomputed per the reference engine's exact formula
        # (np/torch bit-equality asserted in main)
        ex = np.arange(0, self.HD, 2, dtype=np.float64) / self.HD
        self.freqs_q = np.round((1.0 / (self.THETA ** ex)) * (1 << Q)).astype(np.int64)
        # lm_key fail-closed (amendment section 6)
        tied = bool(cfg.get("tie_word_embeddings", False))
        if tied:
            self.lm_key = "model.embed_tokens.weight"
        elif "model.lm_head.weight" in W_raw:
            self.lm_key = "model.lm_head.weight"
        elif "lm_head.weight" in W_raw:
            self.lm_key = "lm_head.weight"
        else:
            raise RuntimeError("fail-closed: untied model is missing the lm_head weight key, refusing to start")
        # weight pack: row-granular int8 (proj/mlp/lm_head), per-tensor int8
        # (embed untied), gain i64
        self.WQ = {}; self.gain = {}
        for name in list(W_raw.keys()):
            arr = W_raw.pop(name)
            if arr.ndim != 2:
                self.gain[name] = np.round(arr.astype(np.float64) * GAIN).astype(np.int64)
                continue
            if "proj" in name or "mlp" in name or name == self.lm_key:
                am = np.abs(arr).max(axis=1); s = am / 127.0
                w8 = np.clip(np.round(arr / s[:, None]), -127, 127).astype(np.int8)
            else:                                   # embed per-tensor (untied path)
                am = float(np.abs(arr).max())
                w8 = np.clip(np.round(arr / am * 127), -127, 127).astype(np.int8)
                s = np.float64(am / 127.0)
            self.WQ[name] = w8, s

    def gemm(self, src_i, name):
        w8, s = self.WQ[name]
        a, step = q16(src_i)
        S = xgemm64(a, w8.astype(np.float64).T)
        return gemm_out(S, step, s)

    def rope(self, t3, pos_q):
        """t3: (T, NH, HD) int32 -> int32; semantics = V24.rope
        (transpose -> cordic -> rotate_half)."""
        t = np.transpose(t3, (1, 0, 2)).astype(np.int64)             # [NH,T,HD]
        ang = pos_q[:, None] * self.freqs_q[None, :]                 # [T,HD//2] Q30
        s_, c = fx.cordic_sincos(ang)
        s_ = s_[None, :, :]; c = c[None, :, :]
        half = self.HD // 2
        a, b = t[..., :half], t[..., half:]
        out = np.empty_like(t)
        out[..., :half] = fx.rne_shift(a * c - b * s_, Q)
        out[..., half:] = fx.rne_shift(b * c + a * s_, Q)
        return np.clip(out, I32MIN, I32MAX).astype(np.int32).transpose(1, 0, 2)

    def forward(self, ids):
        Tn = len(ids)
        pos_q = np.arange(Tn, dtype=np.int64)
        emb_w8, emb_s = self.WQ["model.embed_tokens.weight"]
        if np.ndim(emb_s) == 0:                                      # per-tensor embed (untied)
            x_i = np.round(emb_w8[ids].astype(np.float64) * emb_s * GAIN).astype(np.int64)
        else:                                                        # tied doubles as head -> per-row
            x_i = np.round(emb_w8[ids].astype(np.float64) * emb_s[ids][:, None] * GAIN).astype(np.int64)
        mask = np.triu(np.ones((Tn, Tn), dtype=bool), 1)
        tape = []
        for li in range(self.L):
            p = f"model.layers.{li}."
            h_fx = fx.rmsnorm_fx(x_i, self.gain[p + "input_layernorm.weight"], ACT_Q)
            q_raw = self.gemm(h_fx, p + "self_attn.q_proj.weight").reshape(Tn, self.NH, self.HD)
            k_raw = self.gemm(h_fx, p + "self_attn.k_proj.weight").reshape(Tn, self.KVH, self.HD)
            v_fx = self.gemm(h_fx, p + "self_attn.v_proj.weight")
            qn = np.broadcast_to(self.gain[p + "self_attn.q_norm.weight"], q_raw.shape)
            q_fx = self.rope(fx.rmsnorm_fx(q_raw, qn, ACT_Q), pos_q)
            kn = np.broadcast_to(self.gain[p + "self_attn.k_norm.weight"], k_raw.shape)
            k_sm = fx.rmsnorm_fx(k_raw, kn, ACT_Q)
            k_fx = np.repeat(self.rope(k_sm, pos_q), self.REP, axis=1)      # GQA
            v_rep = np.repeat(v_fx.reshape(Tn, self.KVH, self.HD), self.REP, axis=1)

            q16m, qs = q16(q_fx); k16m, ks = q16(k_fx)
            sc = np.empty((Tn, self.NH, Tn), dtype=np.float64)
            for hh in range(self.NH):
                acc = q16m[:, hh, :].astype(np.int64) @ k16m[:, hh, :].astype(np.int64).T
                sc[:, hh, :] = ((acc.astype(np.float64) * qs) * ks) / (2 ** (2 * ACT_Q)) / self.SQRT_HD
            sc = np.where(mask[:, None, :], np.float64(-1e30), sc)
            sc32 = np.clip(np.round(sc * GAIN), I32MIN, I32MAX).astype(np.int32)
            probs = fx.softmax_fx(sc32.astype(np.int64), ACT_Q)             # int64 fx probabilities

            v16, vs = q16(v_rep)                                            # trap 4: v int16-quantized, vs scalar
            v16_i = np.round(v16).astype(np.int64)
            attn_T = np.empty((Tn, self.NH, self.HD), dtype=np.int64)
            for hh in range(self.NH):                                       # sum probs*v16 exact in int64
                attn_T[:, hh, :] = probs[:, hh, :] @ v16_i[:, hh, :]
            o_w8, o_s = self.WQ[p + "self_attn.o_proj.weight"]
            S_o = xgemm64(attn_T.reshape(Tn, self.QDIM).astype(np.float64), o_w8.astype(np.float64).T)
            a_fx = np.clip(np.round((S_o.astype(np.float64) * vs) * o_s[None, :] / GAIN),
                           I32MIN, I32MAX).astype(np.int64)
            x_i = x_i + a_fx

            h2 = fx.rmsnorm_fx(x_i, self.gain[p + "post_attention_layernorm.weight"], ACT_Q)
            g_raw = self.gemm(h2, p + "mlp.gate_proj.weight")
            u_raw = self.gemm(h2, p + "mlp.up_proj.weight")
            act = np.clip(fx.rne_shift(fx.silu_fx(g_raw.astype(np.int64), ACT_Q) * u_raw.astype(np.int64), ACT_Q),
                          I32MIN, I32MAX)
            d_w8, d_s = self.WQ[p + "mlp.down_proj.weight"]
            S_d = xgemm64(act.astype(np.float64), d_w8.astype(np.float64).T)
            # V24: round((act/GAIN)@(w8*d_s).T*GAIN) -- the two GAINs cancel, no division
            # (proven by probe3)
            d_fx = np.clip(np.round(S_d.astype(np.float64) * d_s[None, :]),
                           I32MIN, I32MAX).astype(np.int64)
            x_i = x_i + d_fx
            tape.append(hashlib.sha256(x_i.astype("<i8").tobytes()).hexdigest()[:16])

        h_fx = fx.rmsnorm_fx(x_i, self.gain["model.norm.weight"], ACT_Q)
        lm_w8, lm_s = self.WQ[self.lm_key]
        S_lm = xgemm64(h_fx.astype(np.float64), lm_w8.astype(np.float64).T)
        logits_real = S_lm.astype(np.float64) * lm_s[None, :] / GAIN   # for reconciliation (V24 is real-valued too)
        logits_int = np.round(logits_real).astype(np.int64)            # canonical semantics: int64 (mining-consumable, hashable)
        return tape, logits_real, logits_int


def ppl_top1(logits, ids):
    l = logits[:-1].astype(np.float64); tg = ids[1:]
    mx = l.max(-1, keepdims=True)
    lse = np.log(np.exp(l - mx).sum(-1)) + mx[:, 0]
    nll = float((lse - l[np.arange(len(tg)), tg]).sum())
    return nll, l.argmax(-1)


def main():
    # Acceptance harness against the frozen reference engine
    # (verify_v24_14b_h6.py, sha16 212eae33126d1d53) and its W1 test fixture
    # (_v11_data.npz). Both live in the private engineering archive, NOT in
    # this public tree; their measured acceptance results are exported in
    # report.json. Set VIDI_ARCHIVE_ROOT to the archive root to rerun.
    archive = os.environ.get("VIDI_ARCHIVE_ROOT")
    if not archive:
        print("main() is the frozen-chain acceptance harness and needs the private")
        print("engineering archive. Set VIDI_ARCHIVE_ROOT to rerun it; the archived")
        print("acceptance results (stage bitwise, e2e, determinism) are in report.json.")
        return
    import verify_v24_14b_h6 as V24
    import torch
    R = {"date": "2026-11-11", "table_fp": TABLE_FP, "oracle": "oracle_w2kernel_v01.py"}

    data = np.load(os.path.join(archive, "_v11_data.npz"))
    ids = data["ids"]
    cfg = json.load(open(os.path.join(archive, "models", "qwen3-0.6b-base", "config.json"), encoding="utf-8"))

    def fresh_W():
        return {k[3:]: v for k, v in data.items() if k.startswith("W::")}

    # freqs: assert np and torch are bit-equal for the same formula
    # (portability evidence before baking the pack)
    HD = cfg["head_dim"]; THETA = float(cfg["rope_theta"])
    inv_t = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.float64) / HD))
    fq_t = torch.round(inv_t * (1 << Q)).to(torch.int64).numpy()
    ex = np.arange(0, HD, 2, dtype=np.float64) / HD
    fq_n = np.round((1.0 / (THETA ** ex)) * (1 << Q)).astype(np.int64)
    freqs_same = bool((fq_t == fq_n).all())
    print(f"[F] freqs np==torch bit-equal: {freqs_same}", flush=True)
    R["freqs_np_torch_equal"] = freqs_same

    # ---- [U] stage-by-stage bit equality (vs the V24 method, random inputs
    #      incl. the |t|>2^24 boundary regime)
    eng = V24.Engine(fresh_W(), cfg, wgran="row")
    ora = Oracle(fresh_W(), cfg)
    rng = np.random.default_rng(20261111)
    u = {}
    t_in = rng.integers(-2 ** 30, 2 ** 30, size=(6, 1024)).astype(np.int32)
    a_eng, st_eng = eng.q16(torch.tensor(t_in))
    a_ora, st_ora = q16(t_in)
    u["q16"] = bool((a_eng.numpy() == a_ora).all()) and st_eng == st_ora
    name = "model.layers.0.mlp.gate_proj.weight"
    u["pack_w8_s"] = bool((ora.WQ[name][0].astype(np.int64) == eng.WQ[name][0].numpy().astype(np.int64)).all()
                          and (ora.WQ[name][1] == eng.WQ[name][1].numpy()).all())
    a_t, st_t = q16(t_in)
    g_ora = gemm_out(xgemm64(a_t, ora.WQ[name][0].astype(np.float64).T), st_t, ora.WQ[name][1])
    u["gemm"] = bool((eng.gemm(torch.tensor(t_in), name).numpy() == g_ora).all())
    xi = torch.randint(-10 ** 6, 10 ** 6, (4, 1024), dtype=torch.int32)
    gq = eng.gain["model.layers.0.input_layernorm.weight"]
    u["rmsnorm"] = bool((V24.t_rmsnorm(xi, gq, ACT_Q).numpy() ==
                         fx.rmsnorm_fx(xi.numpy(), gq.numpy(), ACT_Q)).all())
    pos = torch.arange(8, dtype=torch.int64)
    tq = torch.randint(-2 ** 20, 2 ** 20, (8, cfg["num_attention_heads"], HD), dtype=torch.int32)
    u["rope"] = bool((ora.rope(tq.numpy(), pos.numpy()) == eng.rope(tq, pos).numpy()).all())
    lg = torch.randint(-2 ** 30, 2 ** 30, (4, 256), dtype=torch.int32)
    u["softmax"] = bool((V24.t_softmax(lg.to(torch.int64), ACT_Q).numpy() ==
                         fx.softmax_fx(lg.numpy().astype(np.int64), ACT_Q)).all())
    lg2 = torch.randint(-2 ** 25, 2 ** 25, (4,), dtype=torch.int32)
    u["silu"] = bool((V24.t_silu(lg2.to(torch.int64), ACT_Q).numpy() ==
                      fx.silu_fx(lg2.numpy().astype(np.int64), ACT_Q)).all())
    print(f"[U] stage bitwise: {json.dumps(u)}", flush=True)
    R["stage_bitwise"] = u
    del eng

    # ---- [E] end-to-end 0.6B
    eng = V24.Engine(fresh_W(), cfg, wgran="row")
    t0 = time.time()
    with torch.no_grad():
        lg24 = eng.forward(ids).numpy()
    t24 = time.time() - t0
    del eng
    t0 = time.time()
    tape_o, lgr_o, lgi_o = ora.forward(ids)
    t_ora = time.time() - t0
    ntok = len(ids) - 1
    nll24, top24 = ppl_top1(lg24, ids)
    nll_r, top_r = ppl_top1(lgr_o, ids)          # real-valued logits reconciliation (semantic equivalence)
    nll_i, top_i = ppl_top1(lgi_o, ids)          # int64 logits (quality of the canonical semantics itself)
    agree_r = float((top24 == top_r).mean())
    d = np.abs(lg24[:-1] - lgr_o[:-1])
    e2e_ok = bool(agree_r >= 0.999 and float(d.max()) <= 1e-6)
    print(f"[E] V24 {t24:.0f}s / oracle {t_ora:.0f}s  ppl24={np.exp(nll24/ntok):.4f} "
          f"ppl_real={np.exp(nll_r/ntok):.4f} ppl_int64={np.exp(nll_i/ntok):.4f}", flush=True)
    print(f"[E] real reconciliation: top1_agree={agree_r:.4f} max|d|={float(d.max()):.3g} "
          f"(tolerance 1e-6, BLAS noise at 4 reconstruction points) -> {'PASS' if e2e_ok else 'FAIL'}", flush=True)
    print(f"[E] int64 semantics note: top1_int64={float((top24 == top_i).mean()):.4f} "
          f"max|delta_real|={float(np.abs(lgr_o[:-1] - lgi_o[:-1]).max()):.2f} (inherent lm rounding +/-0.5)", flush=True)
    R["e2e"] = {"sec_v24": round(t24, 1), "sec_oracle": round(t_ora, 1),
                "ppl_v24": float(np.exp(nll24 / ntok)), "ppl_oracle_real": float(np.exp(nll_r / ntok)),
                "ppl_oracle_int64": float(np.exp(nll_i / ntok)),
                "top1_agree_real": round(agree_r, 4),
                "top1_int64_vs_v24real": round(float((top24 == top_i).mean()), 4),
                "max_abs_diff_real": float(d.max()), "pass": e2e_ok}

    # ---- [D] self-determinism: two runs, bit-identical
    tape2, lgr2, lgi2 = ora.forward(ids)
    det = bool(tape2 == tape_o and (lgi2 == lgi_o).all() and (lgr2 == lgr_o).all())
    print(f"[D] two runs bit-identical: {det}", flush=True)
    R["determinism"] = det

    R["tape_oracle_06b"] = tape_o
    R["logits_int64_sha16"] = hashlib.sha256(lgi_o.astype("<i8").tobytes()).hexdigest()[:16]
    R["overall"] = "PASS" if (all(u.values()) and freqs_same and e2e_ok and det) else "FAIL"
    out = os.path.join(archive, "w2_kernel", "oracle_v01_result.json")
    json.dump(R, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"ORACLE OVERALL: {R['overall']}  -> {out}", flush=True)


if __name__ == "__main__":
    main()
