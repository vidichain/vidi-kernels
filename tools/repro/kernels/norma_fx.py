# Copyright 2026 The VIDI Project Authors
# SPDX-License-Identifier: Apache-2.0
"""
NORMA fixed-point int8 reference kernel (spike v0)
==================================================

Goal: the smallest runnable implementation of "same int8 weights + same
draws -> the same bits on any machine", used to adjudicate W1's
H2/H3/H4/H5/H10.

Three claims this file verifies
------------------------------
1. **int8 x int8 -> int32 accumulation is exact integer arithmetic** -- no
   rounding, hence **order-independent**. Corollary: GEMM is bit-exact by
   nature; cross-GPU needs no fixed reduction order -- provided K does not
   overflow int32. Safety bound: int32max / (127*127) = 133,126, i.e.
   K <= 133126 is always safe. (14B max K = 5120, 26x margin.)

2. **Nonlinear operators must be integerized + fixed-order**. Floating
   RMSNorm / softmax / SiLU / RoPE differ by 1 ulp across libm variants and
   reduction orders -> cross-GPU divergence is guaranteed. This
   implementation replaces all of them with integer approximations whose
   constants come from fx_tables.py (baked at build time, sha256-pinned).

3. **Sampling consumes only u64 draws, never a system RNG**, so it is
   replayable.

Architecture conclusion (what the spike set out to prove):
  consensus path = int8 GEMM (no fixed order needed) + fixed-point
  nonlinearities (must be hand-built) + draws-based sampling (replayable).

Note: this spike uses sha256 as digest; at spike time the plan was to swap in
Poseidon2-Goldilocks for production. Superseded: the 2026-11-29 C1 ruling
deferred Poseidon2 indefinitely, so production remains sha256 (revisit only
when a ZK consumer appears). The two are equivalent for the
"bit-identical or not" question; swapping the hash does not affect the
H1-H5/H10 verdicts.
"""
from __future__ import annotations

import hashlib
import struct

import numpy as np

import fx_tables as T

# ---------------------------------------------------------------- constants

Q = T.Q                       # fixed-point fractional bits of the constant tables (30)
ACT_Q = 12                    # activation fixed-point fractional bits
MAX_SAFE_K = (2 ** 31 - 1) // (127 * 127)     # 133126
I32_MAX = 2 ** 31 - 1
I32_MIN = -2 ** 31

__all__ = [
    "Q", "ACT_Q", "MAX_SAFE_K", "verify_tables", "digest",
    "rne_shift", "rne_div", "isqrt_i64", "clamp_i32",
    "gemm_i8", "gemm_i8_tiled",
    "fx_exp2_neg", "cordic_sincos", "sigmoid_fx", "silu_fx", "softmax_fx",
    "rmsnorm_fx", "requant_i32_to_i8", "dequant_to_fx", "scale_to_ms",
    "chacha20_block", "draws_u64", "sampler_from_logits",
]


# ---------------------------------------------------------------- table self-check

def verify_tables() -> str:
    """Recompute the constant-table fingerprint. Refuse to start on mismatch
    (fail-closed). Returns the fingerprint."""
    import math
    atan = [int(round(math.atan(2.0 ** -k) * (1 << Q))) for k in range(len(T.CORDIC_ATAN))]
    gain = 1.0
    for k in range(len(T.CORDIC_ATAN)):
        gain /= math.sqrt(1.0 + 2.0 ** (-2 * k))
    gain_i = int(round(gain * (1 << Q)))
    payload = "|".join(str(x) for x in atan) + \
        f"|{T.LOG2E}|{T.LN2}|{T.PI}|{T.TWO_PI}|{gain_i}|{T.INV_SQRT2}|Q={Q}"
    fp = hashlib.sha256(payload.encode()).hexdigest()[:16]
    if fp != T.TABLES_SHA256:
        raise RuntimeError(
            f"fx_tables fingerprint mismatch: expected {T.TABLES_SHA256}, got {fp} -- refusing to start")
    return fp


# ---------------------------------------------------------------- digest

def digest(*arrays, tag: bytes = b"") -> str:
    """Canonical sha256 over several arrays. dtype + shape + little-endian bytes."""
    h = hashlib.sha256()
    h.update(b"norma/fx/v1|")
    h.update(tag)
    h.update(b"|")
    for a in arrays:
        a = np.ascontiguousarray(a)
        if a.dtype.byteorder == ">":
            a = a.astype(a.dtype.newbyteorder("<"))
        h.update(str(a.dtype).encode())
        h.update(b"|")
        h.update(str(a.shape).encode())
        h.update(b"|")
        h.update(a.tobytes())
        h.update(b";")
    return h.hexdigest()


# ---------------------------------------------------------------- integer primitives

def rne_shift(x, shift: int):
    """x * 2^-shift, round-half-to-even. Pure integer, identical on all platforms."""
    x = np.asarray(x, dtype=np.int64)
    if shift == 0:
        return x.copy()
    if shift < 0:
        return x << (-shift)
    q = x >> shift
    r = x - (q << shift)
    half = np.int64(1) << np.int64(shift - 1)
    up = (r > half) | ((r == half) & ((q & 1) == 1))
    return q + up.astype(np.int64)


def rne_div(a, b):
    """a / b, round-half-to-even. b > 0. Pure integer."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    q = a // b
    r = a - q * b
    twice = r * 2
    up = (twice > b) | ((twice == b) & ((q & 1) == 1))
    return q + up.astype(np.int64)


def _isqrt_scalar(n: int) -> int:
    """Integer square root (floor), standard bit-by-bit algorithm. Pure integer."""
    n = int(n)
    if n <= 0:
        return 0
    x = 0
    bit = 1 << 62
    while bit > n:
        bit >>= 2
    rem = n
    while bit:
        t = x + bit
        if rem >= t:
            rem -= t
            x = (x >> 1) + bit
        else:
            x >>= 1
        bit >>= 2
    return x


def isqrt_i64(n):
    """Vectorized integer square root (floor). Pure integer, no floats."""
    n = np.asarray(n, dtype=np.int64)
    res = np.zeros_like(n)
    bit = np.int64(1) << np.int64(30)      # 2^30; (2^31)^2 = 2^62 does not overflow
    while int(bit) > 0:
        t = res + bit
        ok = (t * t) <= n
        res = np.where(ok, t, res)
        bit = bit >> 1
    return res


def clamp_i32(x):
    return np.clip(np.asarray(x, dtype=np.int64), I32_MIN, I32_MAX).astype(np.int32)


# ---------------------------------------------------------------- int8 GEMM

def gemm_i8(a, b, chunk: int | None = None, reverse: bool = False) -> np.ndarray:
    """int8 [M,K] x int8 [K,N] -> int32 [M,N]. Exact and order-independent.

    chunk/reverse exist purely **to prove** the claim: split K into chunks,
    accumulate in any order, and the result is identical.
    """
    a = np.ascontiguousarray(a, dtype=np.int8)
    b = np.ascontiguousarray(b, dtype=np.int8)
    M, K = a.shape
    K2, N = b.shape
    if K != K2:
        raise ValueError(f"shape mismatch {a.shape} x {b.shape}")
    if K > MAX_SAFE_K:
        raise OverflowError(f"K={K} exceeds the int32 safety bound {MAX_SAFE_K}")

    ai = a.astype(np.int64)
    bi = b.astype(np.int64)
    acc = np.zeros((M, N), dtype=np.int64)

    if chunk is None:
        acc += ai @ bi
    else:
        starts = list(range(0, K, chunk))
        if reverse:
            starts = starts[::-1]
        for s in starts:
            e = min(s + chunk, K)
            acc += ai[:, s:e] @ bi[s:e, :]

    if np.abs(acc).max(initial=0) > I32_MAX:
        raise OverflowError("int32 accumulation overflow")
    return acc.astype(np.int32)


def gemm_i8_tiled(a, b, tm: int = 64, tn: int = 64, kk: int = 64) -> np.ndarray:
    """The "optimized" variant: M/N/K three-way tiling + cache-friendly
    traversal. Semantics must be exactly identical to gemm_i8."""
    a = np.ascontiguousarray(a, dtype=np.int8)
    b = np.ascontiguousarray(b, dtype=np.int8)
    M, K = a.shape
    _, N = b.shape
    if K > MAX_SAFE_K:
        raise OverflowError(f"K={K} exceeds the int32 safety bound")

    ai = a.astype(np.int64)
    bi = b.astype(np.int64)
    out = np.zeros((M, N), dtype=np.int64)
    for i0 in range(0, M, tm):
        i1 = min(i0 + tm, M)
        for j0 in range(0, N, tn):
            j1 = min(j0 + tn, N)
            acc = np.zeros((i1 - i0, j1 - j0), dtype=np.int64)
            for k0 in range(0, K, kk):
                k1 = min(k0 + kk, K)
                acc += ai[i0:i1, k0:k1] @ bi[k0:k1, j0:j1]
            out[i0:i1, j0:j1] = acc
    if np.abs(out).max(initial=0) > I32_MAX:
        raise OverflowError("int32 accumulation overflow")
    return out.astype(np.int32)


# ---------------------------------------------------------------- transcendental (integer)

_SQRT_CHAIN: dict[tuple[int, int], list[int]] = {}


def _sqrt_chain(q_in: int, q_out: int) -> list[int]:
    """Fixed-point values of 2^(-2^-k), obtained by iterating integer sqrt."""
    key = (q_in, q_out)
    if key not in _SQRT_CHAIN:
        # chain[k] = 2^(-2^-(k+1)): start from 1/2 and take repeated square roots
        v = 1 << (q_out - 1)                   # 0.5
        chain = []
        for _ in range(q_in):
            v = _isqrt_scalar(v << q_out)      # sqrt(v/2^q)*2^q
            chain.append(int(v))
        _SQRT_CHAIN[key] = chain
    return _SQRT_CHAIN[key]


def fx_exp2_neg(x_q, q_in: int, q_out: int):
    """2^(-x) where x = x_q / 2^q_in >= 0. Returns an integer in q_out-bit fixed point."""
    x_q = np.asarray(x_q, dtype=np.int64)
    n = np.clip(x_q >> q_in, 0, 62)
    frac = x_q - (n << q_in)
    out = (np.int64(1) << np.int64(q_out)) >> n
    chain = _sqrt_chain(q_in, q_out)
    for k in range(q_in):
        bit = ((frac >> np.int64(q_in - 1 - k)) & 1).astype(bool)
        out = np.where(bit, rne_shift(out * chain[k], q_out), out)
    return np.maximum(out, 0)


def cordic_sincos(theta_q, q: int = Q):
    """Pure-integer CORDIC. Returns (sin, cos), both q-bit fixed point. Requires q == Q."""
    if q != Q:
        raise ValueError("CORDIC currently only supports q == Q")
    th = np.asarray(theta_q, dtype=np.int64) % np.int64(T.TWO_PI)
    th = np.where(th > T.PI, th - T.TWO_PI, th)
    flip = np.abs(th) > (T.PI // 2)
    th = np.where(flip, T.PI * np.sign(th) - th, th)

    x = np.full_like(th, T.CORDIC_GAIN)
    y = np.zeros_like(th)
    z = th.copy()
    for k in range(len(T.CORDIC_ATAN)):
        d = np.where(z >= 0, 1, -1).astype(np.int64)
        xn = x - d * (y >> k)
        yn = y + d * (x >> k)
        z = z - d * T.CORDIC_ATAN[k]
        x, y = xn, yn
    cos = np.where(flip, -x, x)
    return y, cos


def sigmoid_fx(x, q: int = ACT_Q):
    """q-bit fixed-point integer approximation of sigmoid(x).

    sigmoid(-a) = 1 - sigmoid(a), so it suffices to evaluate once on
    a = |x| >= 0, avoiding e^{-x} overflow.
    """
    x = np.asarray(x, dtype=np.int64)
    neg = x < 0
    a = np.abs(x)
    t = np.clip(rne_shift(a * T.LOG2E, q), 0, 62 << Q)   # a*log2e, Q fractional bits
    e = fx_exp2_neg(t, Q, Q)                             # e^{-a}, Q fractional bits
    s_pos = rne_div(np.int64(1) << (q + Q), (np.int64(1) << Q) + e)
    return np.where(neg, (np.int64(1) << q) - s_pos, s_pos)


def silu_fx(x, q: int = ACT_Q):
    """SiLU(x) = x * sigmoid(x), integer."""
    x = np.asarray(x, dtype=np.int64)
    s = sigmoid_fx(x, q)
    return rne_shift(x * s, q)


def softmax_fx(logits, q: int = ACT_Q, block: int | None = None):
    """Integer softmax along the last dim; returns q-bit fixed-point
    probabilities (sum ~= 2^q).

    block: compute exp **streaming** over column blocks -- every element sees
    exactly the same operations as the whole-row version (same max, same exp,
    exact integer sum), hence **bit-identical** to it. This is precisely the
    property the consensus path needs: prefill may chunk arbitrarily without
    changing the result.
    """
    logits = np.asarray(logits, dtype=np.int64)
    m = logits.max(axis=-1, keepdims=True)
    d = logits - m                                   # <= 0
    t = rne_shift(d * T.LOG2E, q)                    # Q fractional bits
    x = np.clip(-t, 0, 62 << Q)
    n = logits.shape[-1]
    if block is None or block >= n:
        e = fx_exp2_neg(x, Q, Q)                     # Q fractional bits
    else:
        e = np.empty_like(x)
        for i in range(0, n, block):
            e[:, i:i + block] = fx_exp2_neg(x[:, i:i + block], Q, Q)
    s = e.sum(axis=-1, keepdims=True)
    s = np.maximum(s, 1)
    return rne_div(e << np.int64(q), s)


# ---------------------------------------------------------------- fixed-point operators

def rmsnorm_fx(x, gain, q: int = ACT_Q, eps_q: int = 1):
    """RMSNorm, integer. x: [..., n] int32 (q-bit), gain: [n] int32 (q-bit)."""
    x64 = np.asarray(x, dtype=np.int64)
    ss = np.add.reduce(x64 * x64, axis=-1, keepdims=True)
    n = x64.shape[-1]
    mean = rne_div(ss, np.int64(n))
    rms = isqrt_i64(np.maximum(mean, eps_q))
    rms = np.maximum(rms, 1)
    t = rne_div(x64 << np.int64(q), rms)             # q-bit
    y = rne_shift(t * np.asarray(gain, dtype=np.int64), q)
    return clamp_i32(y)


def dequant_to_fx(acc, mul: int, shift: int, q: int = ACT_Q):
    """int32 accumulator -> q-bit fixed-point activation. mul/2^shift is the
    merged real scale."""
    return clamp_i32(rne_shift(np.asarray(acc, dtype=np.int64) * np.int64(mul), shift))


def requant_i32_to_i8(x, mul: int, shift: int, q: int = ACT_Q):
    """q-bit fixed point -> int8, symmetric quantization, saturating to [-127,127]."""
    y = rne_shift(np.asarray(x, dtype=np.int64) * np.int64(mul), shift + q)
    return np.clip(y, -127, 127).astype(np.int8)


def scale_to_ms(s: float, frac_bits: int = 20) -> tuple[int, int]:
    """Real scale -> (mul, shift) such that s ~= mul / 2^shift. Used only when
    packing models."""
    if s <= 0:
        raise ValueError("scale must be > 0")
    shift = frac_bits
    mul = int(round(s * (1 << shift)))
    while mul >= (1 << 31):
        shift -= 1
        mul = int(round(s * (1 << shift)))
    while mul == 0:
        shift += 1
        mul = int(round(s * (1 << shift)))
    return mul, shift


# ---------------------------------------------------------------- ChaCha20 / draws

def _rotl32(x, n):
    return ((x << n) & 0xFFFFFFFF) | (x >> (32 - n))


def chacha20_block(key: bytes, nonce: bytes, counter: int) -> bytes:
    """The standard ChaCha20 block function (20 rounds). Deterministic and
    identical on all platforms."""
    if len(key) != 32:
        raise ValueError("key must be 32 bytes")
    if len(nonce) != 12:
        raise ValueError("nonce must be 12 bytes")
    c = (0x61707865, 0x3320646e, 0x79622d32, 0x6b206574)
    st = list(c) + list(struct.unpack("<8I", key)) + [counter] + list(struct.unpack("<3I", nonce))
    x = st[:]

    def qr(a, b, cc, d):
        x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl32(x[d] ^ x[a], 16)
        x[cc] = (x[cc] + x[d]) & 0xFFFFFFFF; x[b] = _rotl32(x[b] ^ x[cc], 12)
        x[a] = (x[a] + x[b]) & 0xFFFFFFFF; x[d] = _rotl32(x[d] ^ x[a], 8)
        x[cc] = (x[cc] + x[d]) & 0xFFFFFFFF; x[b] = _rotl32(x[b] ^ x[cc], 7)

    for _ in range(10):
        qr(0, 4, 8, 12); qr(1, 5, 9, 13); qr(2, 6, 10, 14); qr(3, 7, 11, 15)
        qr(0, 5, 10, 15); qr(1, 6, 11, 12); qr(2, 7, 8, 13); qr(3, 4, 9, 14)

    out = [(x[i] + st[i]) & 0xFFFFFFFF for i in range(16)]
    return struct.pack("<16I", *out)


def draws_u64(seed: bytes, n: int, domain: bytes = b"norma/draws/v1") -> np.ndarray:
    """Derive n u64 draws from a seed. Domain-separated + ChaCha20; independent
    of any platform RNG."""
    k = hashlib.sha256(domain + b"|key|" + seed).digest()
    nz = hashlib.sha256(domain + b"|nonce|" + seed).digest()[:12]
    buf = bytearray()
    ctr = 0
    while len(buf) < n * 8:
        buf += chacha20_block(k, nz, ctr)
        ctr += 1
    return np.frombuffer(bytes(buf[:n * 8]), dtype="<u8").copy()


# ---------------------------------------------------------------- sampling

def sampler_from_logits(logits, draws, q: int = ACT_Q,
                        temperature_ms: tuple[int, int] | None = None,
                        top_k: int | None = None,
                        top_p_q: int | None = None) -> int:
    """Sample one token from q-bit fixed-point logits, consuming only draws
    (in order).

    temperature_ms = (mul, shift) encodes 1/T; None means greedy (T=0).
    top_p_q is a q-bit fixed-point threshold (2^q = 1.0).
    Same logits + same draws -> same token, platform-independent.
    """
    v = np.asarray(logits, dtype=np.int64).copy()
    n = v.shape[0]

    if temperature_ms is None:
        return int(np.argmax(v))            # ties -> lowest index, deterministic

    mul, shift = temperature_ms
    v = rne_shift(v * np.int64(mul), shift)

    idx = np.arange(n)
    if top_k is not None and 0 < top_k < n:
        order = np.lexsort((idx, -v))       # value-descending, ties by ascending index
        keep = order[:top_k]
        v = v[keep]
        idx = keep

    p = softmax_fx(v, q).astype(np.int64)

    if top_p_q is not None:
        order = np.lexsort((np.arange(p.shape[0]), -p))
        cs = np.cumsum(p[order])
        cut = int(np.searchsorted(cs, top_p_q, side="left")) + 1
        sel = order[:cut]
        p = p[sel]
        idx = idx[sel]

    tot = int(p.sum())
    if tot <= 0:
        return int(idx[0])
    u = int(draws) % (1 << q)               # u64 -> [0, 2^q)
    cs = np.cumsum(p)
    pick = int(np.searchsorted(cs, u, side="right"))
    if pick >= p.shape[0]:
        pick = p.shape[0] - 1
    return int(idx[pick])
