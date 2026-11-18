# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""
NORMA mini transformer -- pure-integer forward, used to adjudicate
H1/H3/H4/H5/H10.

It is not Qwen3-14B, but its **operator set and data path are identical to
Qwen3's**:
  RMSNorm -> Q/K/V GEMM -> RoPE -> scaled dot-product attention -> O GEMM -> residual
  RMSNorm -> gate/up GEMM -> SiLU*up -> down GEMM -> residual
  final RMSNorm -> lm_head GEMM

The only differences are scale (the config can be resized freely) and the
weight source (random int8). Verdicts made with it transfer as-is: if this
model is bit-exact across kernels / batches / chunks, divergence can only
come from CUDA operator implementation differences -- and that question is
adjudicated separately by the S2 GPU experiments.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import norma_fx as fx

# Activation quantization step: 1/16 -> activation range +/-7.94, covering the
# typical scale of RMSNorm outputs.
ACT_STEP = 1 / 16.0

_MS_CACHE: dict[float, tuple[int, int]] = {}


def ms(step: float) -> tuple[int, int]:
    if step not in _MS_CACHE:
        _MS_CACHE[step] = fx.scale_to_ms(step)
    return _MS_CACHE[step]


@dataclass
class Config:
    vocab: int = 1024
    hidden: int = 256
    inter: int = 768
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    head_dim: int = 64
    max_seq: int = 128
    rope_base: float = 1e6

    @property
    def q_dim(self) -> int:
        return self.n_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


class QMat:
    """int8 weights + fixed-point dequantization parameters. Calling it yields
    ACT_Q-bit fixed-point activations."""
    __slots__ = ("w", "mul", "shift")

    def __init__(self, w: np.ndarray, scale: float):
        # scale is a real scale; fixed-point value = real * 2^ACT_Q, so
        # mul/2^shift = scale * 2^q
        self.w = np.ascontiguousarray(w, dtype=np.int8)
        self.mul, self.shift = fx.scale_to_ms(scale * (1 << fx.ACT_Q))

    def __call__(self, x_i8: np.ndarray) -> np.ndarray:
        return fx.dequant_to_fx(fx.gemm_i8(x_i8, self.w),
                                self.mul, self.shift, fx.ACT_Q)


@dataclass
class Weights:
    emb: np.ndarray                 # int8 [vocab, hidden]
    emb_mul: int
    emb_shift: int
    layers: list = field(default_factory=list)
    norm_f: np.ndarray | None = None
    head: QMat | None = None


def _rand_i8(rng, *shape):
    return rng.integers(-127, 128, size=shape, dtype=np.int16).astype(np.int8)


def _qmat_normal(rng, k: int, n: int) -> QMat:
    """Standard init: w_real ~ N(0, 1/sqrt(k)), spread across the int8 grid at 4
    sigma.

    This keeps the real scale of acc ~= sqrt(k)*std_x*std_w = O(1), so outputs
    land in the quantization grid's working range instead of saturating the way
    "uniform +/-127 init" does (saturation lets clamps absorb every perturbation
    and the tests degenerate).
    """
    sigma = 1.0 / np.sqrt(k)
    w = rng.normal(0.0, sigma, size=(k, n))
    step = 4.0 * sigma / 127.0
    wi8 = np.clip(np.round(w / step), -127, 127).astype(np.int8)
    return QMat(wi8, ACT_STEP * step)


def _rand_gain(rng, n, q=fx.ACT_Q):
    g = rng.normal(1.0, 0.1, n)
    return np.round(g * (1 << q)).astype(np.int32)


def init_weights(cfg: Config, seed: int = 1234) -> Weights:
    rng = np.random.default_rng(seed)
    H = cfg.hidden

    em, es = fx.scale_to_ms(ACT_STEP * (1 << fx.ACT_Q))   # int8 embed -> ACT_Q fixed point

    W = Weights(emb=_rand_i8(rng, cfg.vocab, H), emb_mul=em, emb_shift=es,
                norm_f=_rand_gain(rng, H),
                head=_qmat_normal(rng, H, cfg.vocab))

    for _ in range(cfg.n_layers):
        W.layers.append({
            "g1": _rand_gain(rng, H),
            "wq": _qmat_normal(rng, H, cfg.q_dim),
            "wk": _qmat_normal(rng, H, cfg.kv_dim),
            "wv": _qmat_normal(rng, H, cfg.kv_dim),
            "wo": _qmat_normal(rng, cfg.q_dim, H),
            "g2": _rand_gain(rng, H),
            "wgate": _qmat_normal(rng, H, cfg.inter),
            "wup": _qmat_normal(rng, H, cfg.inter),
            "wdown": _qmat_normal(rng, cfg.inter, H),
        })
    return W


# ------------------------------------------------------------------ RoPE

def rope_freqs(cfg: Config) -> np.ndarray:
    i = np.arange(0, cfg.head_dim, 2, dtype=np.float64)
    inv = 1.0 / (cfg.rope_base ** (i / cfg.head_dim))
    return np.round(inv * (1 << fx.Q)).astype(np.int64)


def apply_rope(x_fx: np.ndarray, pos: np.ndarray, freqs: np.ndarray,
               q: int = fx.ACT_Q) -> np.ndarray:
    """x_fx: [seq, heads, head_dim] -> same shape. Pure integer."""
    ang = (pos[:, None] * freqs[None, :]) >> fx.Q
    sin, cos = fx.cordic_sincos(ang)                   # [S, D/2]
    x = x_fx.astype(np.int64)
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = cos[:, None, :], sin[:, None, :]
    out = np.empty_like(x)
    out[..., 0::2] = fx.rne_shift(a * c - b * s, fx.Q)
    out[..., 1::2] = fx.rne_shift(a * s + b * c, fx.Q)
    return fx.clamp_i32(out)


# ------------------------------------------------------------------ forward

def _quant(x_fx, step: float) -> np.ndarray:
    mul, shift = ms(1.0 / step)
    return fx.requant_i32_to_i8(x_fx, mul, shift, fx.ACT_Q)


def forward(cfg: Config, W: Weights, token_ids: np.ndarray,
            want_layer_digests: bool = True, attn_block: int | None = None):
    """token_ids: [batch, seq] -> (logits_fx [B,S,vocab], layer_digests)

    attn_block: when not None, run chunked softmax with that block width, for
    the H4 chunk-invariance test.
    """
    token_ids = np.asarray(token_ids, dtype=np.int64)
    B, S = token_ids.shape
    if S > cfg.max_seq:
        raise ValueError(f"seq {S} > max_seq {cfg.max_seq}")
    H, D, NH, KVH = cfg.hidden, cfg.head_dim, cfg.n_heads, cfg.n_kv_heads
    q = fx.ACT_Q

    x = np.empty((B, S, H), dtype=np.int32)
    rows = W.emb[token_ids]                                   # [B,S,H] int8
    x[:] = fx.clamp_i32(fx.rne_shift(rows.astype(np.int64) * np.int64(W.emb_mul),
                                     W.emb_shift))

    freqs = rope_freqs(cfg)
    pos = np.arange(S, dtype=np.int64)
    rep = NH // KVH
    digests: list[str] = []

    inv_d = ms(1.0 / np.sqrt(D))
    s_sq = ms(ACT_STEP * ACT_STEP * (1 << q))

    for li, L in enumerate(W.layers):
        h8 = _quant(fx.rmsnorm_fx(x, L["g1"], q), ACT_STEP).reshape(B * S, H)
        qf = L["wq"](h8).reshape(B, S, NH, D)
        kf = L["wk"](h8).reshape(B, S, KVH, D)
        vf = L["wv"](h8).reshape(B, S, KVH, D)

        # RoPE: transpose to [S, B*heads, D] for position indexing
        def rope(t3, nh):
            t = np.transpose(t3, (1, 0, 2, 3)).reshape(S, B * nh, D)
            t = apply_rope(t, pos, freqs, q)
            return np.transpose(t.reshape(S, B, nh, D), (1, 0, 2, 3))

        q3 = rope(qf, NH)
        k3 = rope(kf, KVH)
        q8 = _quant(q3, ACT_STEP)
        k8 = np.repeat(_quant(k3, ACT_STEP), rep, axis=2)
        v8 = np.repeat(_quant(vf, ACT_STEP), rep, axis=2)

        attn = np.empty((B, S, NH, D), dtype=np.int32)
        for b in range(B):
            for hh in range(NH):
                sc = fx.gemm_i8(q8[b, :, hh, :], k8[b, :, hh, :].T)     # [S,S]
                scf = fx.dequant_to_fx(sc, *s_sq, q)
                scf = fx.clamp_i32(fx.rne_shift(scf.astype(np.int64) * np.int64(inv_d[0]),
                                                inv_d[1]))
                if attn_block is None:
                    p = fx.softmax_fx(scf, q)
                else:      # streaming softmax: bit-identical to the whole-row version
                    p = fx.softmax_fx(scf, q, block=attn_block)
                acc = p.astype(np.int64) @ v8[b, :, hh, :].astype(np.int64)
                attn[b, :, hh, :] = fx.clamp_i32(
                    fx.rne_shift(acc * np.int64(ms(ACT_STEP)[0]), ms(ACT_STEP)[1]))

        a8 = _quant(attn.reshape(B, S, NH * D), ACT_STEP).reshape(B * S, NH * D)
        x = fx.clamp_i32(x.astype(np.int64) + L["wo"](a8).reshape(B, S, H).astype(np.int64))

        h8 = _quant(fx.rmsnorm_fx(x, L["g2"], q), ACT_STEP).reshape(B * S, H)
        gf = L["wgate"](h8).reshape(B, S, -1)
        uf = L["wup"](h8).reshape(B, S, -1)
        act = fx.clamp_i32(fx.rne_shift(
            fx.silu_fx(gf, q).astype(np.int64) * uf.astype(np.int64), q))
        a8 = _quant(act, ACT_STEP).reshape(B * S, -1)
        x = fx.clamp_i32(x.astype(np.int64) + L["wdown"](a8).reshape(B, S, H).astype(np.int64))

        if want_layer_digests:
            # digest per sample -- so B>1 results can be reconciled per-sample vs B=1
            digests.append([fx.digest(x[b:b + 1], tag=f"layer{li}".encode())
                            for b in range(B)])

    h8 = _quant(fx.rmsnorm_fx(x, W.norm_f, q), ACT_STEP).reshape(B * S, H)
    logits = W.head(h8).reshape(B, S, -1)
    if want_layer_digests:
        digests.append([fx.digest(logits[b:b + 1], tag=b"logits") for b in range(B)])
    if B == 1:
        digests = [d[0] for d in digests]
    return logits, digests


def generate(cfg: Config, W: Weights, prompt_ids, n_new: int, draws: np.ndarray,
             temperature: float | None = None, top_k: int | None = None,
             top_p: float | None = None) -> np.ndarray:
    """Autoregressive generation. `draws` must be pre-supplied (one u64 per new
    token)."""
    ids = np.asarray(prompt_ids, dtype=np.int64).reshape(1, -1).copy()
    t_ms = None if temperature is None else fx.scale_to_ms(1.0 / temperature)
    tp_q = None if top_p is None else int(round(top_p * (1 << fx.ACT_Q)))
    out = []
    for i in range(n_new):
        logits, _ = forward(cfg, W, ids, want_layer_digests=False)
        tok = fx.sampler_from_logits(logits[0, -1], draws[i],
                                     temperature_ms=t_ms, top_k=top_k, top_p_q=tp_q)
        out.append(tok)
        ids = np.concatenate([ids, np.array([[tok]])], axis=1)
    return np.array(out, dtype=np.int64)
