//! Integer fixed-point primitives — verbatim port of the frozen norma_fx (all-integer, identical on every platform)
//! =========================================================================
//! Reference: internal engineering archive spike/kernels/norma_fx.py (frozen) + V24.t_* (torch port, bit-equivalent to it,
//! proven by oracle [U]). Every overflow point uses wrapping ops to mirror numpy int64 silent-wraparound semantics.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use crate::tables::*;

#[inline]
pub fn rne_shift(x: i64, shift: u32) -> i64 {
    if shift == 0 {
        return x;
    }
    let q = x >> shift; // i64 arithmetic shift = numpy int64 >> semantics
    let r = x - (q << shift);
    let half = 1i64 << (shift - 1);
    let up = (r > half) | ((r == half) & ((q & 1) == 1));
    q + up as i64
}

#[inline]
pub fn rne_div(a: i64, b: i64) -> i64 {
    let q = a.div_euclid(b); // equals numpy // (floor) for b>0; every call site in this repo has b>0
    let r = a - q * b;
    let twice = r * 2;
    let up = (twice > b) | ((twice == b) & ((q & 1) == 1));
    q + up as i64
}

/// Integer square root (floor) — bitwise greedy (bit starts at 2^30, >>1 each step), verbatim identical to
/// norma_fx.isqrt_i64 / V24.t_isqrt. n ≤ 0 → 0.
pub fn isqrt_i64(n: i64) -> i64 {
    let mut res = 0i64;
    let mut bit = 1i64 << 30;
    while bit > 0 {
        let t = res + bit;
        if t * t <= n {
            res = t;
        }
        bit >>= 1;
    }
    res
}

thread_local! {
    static SQRT_CHAIN: std::cell::RefCell<std::collections::HashMap<(u32, u32), Vec<i64>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// 2^(-2^-(k+1)) fixed-point sequence (norma_fx._sqrt_chain): start at v = 2^(q_out-1) and take integer square roots repeatedly.
pub fn sqrt_chain(q_in: u32, q_out: u32) -> Vec<i64> {
    SQRT_CHAIN.with(|c| {
        if let Some(v) = c.borrow().get(&(q_in, q_out)) {
            return v.clone();
        }
        let mut v: i64 = 1 << (q_out - 1);
        let mut chain = Vec::with_capacity(q_in as usize);
        for _ in 0..q_in {
            v = isqrt_i64(v << q_out); // v ≤ 2^29 → v << q_out ≤ 2^59, no overflow
            chain.push(v);
        }
        c.borrow_mut().insert((q_in, q_out), chain.clone());
        chain
    })
}

/// 2^(-x) fixed point: integer part via the 2^n shift + fractional bits corrected bit-by-bit with the sqrt chain. x_q ≥ 0 (clamped at call sites).
pub fn fx_exp2_neg(x_q: i64, q_in: u32, q_out: u32) -> i64 {
    let n = (x_q >> q_in).clamp(0, 62);
    let frac = x_q - (n << q_in);
    let mut out: i64 = (1i64 << q_out) >> n;
    let chain = sqrt_chain(q_in, q_out);
    for k in 0..q_in {
        if ((frac >> (q_in - 1 - k)) & 1) == 1 {
            out = rne_shift(out.wrapping_mul(chain[k as usize]), q_out); // ≤ 2^60, never hit in practice
        }
    }
    out.max(0)
}

/// Pure-integer CORDIC sincos (Q30), returns (sin, cos).
pub fn cordic_sincos(theta_q: i64) -> (i64, i64) {
    let mut th = theta_q.rem_euclid(TWO_PI); // for theta ≥ 0 this equals numpy %
    if th > PI {
        th -= TWO_PI;
    }
    let flip = th.abs() > (PI / 2); // PI / 2 is exact integer division (floor) ✓ same as numpy
    if flip {
        th = PI * th.signum() - th;
    }
    let mut x = CORDIC_GAIN;
    let mut y = 0i64;
    let mut z = th;
    for (k, &at) in CORDIC_ATAN.iter().enumerate() {
        let d: i64 = if z >= 0 { 1 } else { -1 };
        let xn = x - d * (y >> (k as u32));
        let yn = y + d * (x >> (k as u32));
        z -= d * at;
        x = xn;
        y = yn;
    }
    let cos = if flip { -x } else { x };
    (y, cos)
}

/// q-bit fixed point of sigmoid: negative half folded via σ(−a)=1−σ(a).
pub fn sigmoid_fx(x: i64, q: u32) -> i64 {
    let neg = x < 0;
    let a = x.abs();
    let t = rne_shift(a.wrapping_mul(LOG2E), q).clamp(0, 62 << Q); // |a·LOG2E| ≤ 3.3e18, never hit in practice
    let e = fx_exp2_neg(t, Q as u32, Q as u32);
    let s_pos = rne_div(1i64 << (q + Q as u32), (1i64 << Q) + e);
    if neg {
        (1i64 << q) - s_pos
    } else {
        s_pos
    }
}

/// SiLU = x·σ(x), q-bit fixed point.
pub fn silu_fx(x: i64, q: u32) -> i64 {
    rne_shift(x.wrapping_mul(sigmoid_fx(x, q)), q) // ≤ 2^43, never hit in practice
}

/// Integer softmax along the last dimension, returns q-bit fixed point (sum ≈ 2^q).
/// Consensus property: streaming chunking is bit-invariant (max/exp/integer sum are all element-wise identical).
pub fn softmax_fx(logits: &[i64], q: u32) -> Vec<i64> {
    let m = *logits.iter().max().expect("softmax: empty");
    let mut e = Vec::with_capacity(logits.len());
    let mut s: i64 = 0;
    for &v in logits {
        let d = v - m;
        let t = rne_shift(d.wrapping_mul(LOG2E), q); // |d·LOG2E| ≤ 6.7e18 < 2^63
        let x = (-t).clamp(0, 62 << Q);
        let ev = fx_exp2_neg(x, Q as u32, Q as u32);
        s = s.wrapping_add(ev); // wrap never hit in practice
        e.push(ev);
    }
    let s = s.max(1);
    e.iter().map(|&ev| rne_div(ev << q, s)).collect()
}

/// Integer RMSNorm: ss=Σx² → mean=rne_div(ss,n) → rms=max(isqrt(max(mean,1)),1)
/// → rne_div(x<<q, rms) → rne_shift(·gain, q) → clamp32.
/// HF eps=1e-6 maps to eps_q=1 in the integer domain (spec §6); ss uses wrapping ops to mirror numpy wraparound semantics.
pub fn rmsnorm_fx(x: &[i64], gain: &[i64], q: u32) -> Vec<i32> {
    assert_eq!(x.len(), gain.len(), "rmsnorm: x/gain len mismatch");
    let mut ss: i64 = 0;
    for &v in x {
        ss = ss.wrapping_add(v.wrapping_mul(v));
    }
    let n = x.len() as i64;
    let mean = rne_div(ss, n);
    let rms = isqrt_i64(mean.max(1)).max(1);
    x.iter()
        .zip(gain.iter())
        .map(|(&xi, &g)| {
            let t = rne_div(xi << q, rms);
            let y = rne_shift(t.wrapping_mul(g), q);
            y.clamp(crate::I32_MIN, crate::I32_MAX) as i32
        })
        .collect()
}
