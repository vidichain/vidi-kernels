//! 整数定点基元 — 冻结 norma_fx 的逐字移植 (全整数, 全平台一致)
//! =========================================================================
//! 参考: 内部工程档 spike/kernels/norma_fx.py (冻结) + V24.t_* (torch 移植, 与之位等,
//! oracle [U] 已实证)。溢出点全部用 wrapping 镜像 numpy int64 静默回绕语义。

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
    let q = x >> shift; // i64 算术移位 = numpy int64 >> 语义
    let r = x - (q << shift);
    let half = 1i64 << (shift - 1);
    let up = (r > half) | ((r == half) & ((q & 1) == 1));
    q + up as i64
}

#[inline]
pub fn rne_div(a: i64, b: i64) -> i64 {
    let q = a.div_euclid(b); // b>0 时 = numpy // (floor); 本仓所有调用点 b>0
    let r = a - q * b;
    let twice = r * 2;
    let up = (twice > b) | ((twice == b) & ((q & 1) == 1));
    q + up as i64
}

/// 整数平方根 (向下取整) — 逐位贪心 (bit 自 2^30 每次 >>1), 与 norma_fx.isqrt_i64 /
/// V24.t_isqrt 逐字同。n ≤ 0 → 0。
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

/// 2^(-2^-(k+1)) 定点序列 (norma_fx._sqrt_chain): v = 2^(q_out-1) 起反复整数开方。
pub fn sqrt_chain(q_in: u32, q_out: u32) -> Vec<i64> {
    SQRT_CHAIN.with(|c| {
        if let Some(v) = c.borrow().get(&(q_in, q_out)) {
            return v.clone();
        }
        let mut v: i64 = 1 << (q_out - 1);
        let mut chain = Vec::with_capacity(q_in as usize);
        for _ in 0..q_in {
            v = isqrt_i64(v << q_out); // v ≤ 2^29 → v << q_out ≤ 2^59 不溢出
            chain.push(v);
        }
        c.borrow_mut().insert((q_in, q_out), chain.clone());
        chain
    })
}

/// 2^(-x) 定点: 整数部分 2^n 移位 + 小数位 sqrt-chain 逐位修正。x_q ≥ 0 (调用点已钳)。
pub fn fx_exp2_neg(x_q: i64, q_in: u32, q_out: u32) -> i64 {
    let n = (x_q >> q_in).clamp(0, 62);
    let frac = x_q - (n << q_in);
    let mut out: i64 = (1i64 << q_out) >> n;
    let chain = sqrt_chain(q_in, q_out);
    for k in 0..q_in {
        if ((frac >> (q_in - 1 - k)) & 1) == 1 {
            out = rne_shift(out.wrapping_mul(chain[k as usize]), q_out); // ≤ 2^60, 实践不触发
        }
    }
    out.max(0)
}

/// 纯整数 CORDIC sincos (Q30), 返回 (sin, cos)。
pub fn cordic_sincos(theta_q: i64) -> (i64, i64) {
    let mut th = theta_q.rem_euclid(TWO_PI); // theta ≥ 0 时 == numpy %
    if th > PI {
        th -= TWO_PI;
    }
    let flip = th.abs() > (PI / 2); // PI 整除 2 = floor ✓ numpy 同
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

/// sigmoid 的 q 位定点: 负半轴折叠 σ(−a)=1−σ(a)。
pub fn sigmoid_fx(x: i64, q: u32) -> i64 {
    let neg = x < 0;
    let a = x.abs();
    let t = rne_shift(a.wrapping_mul(LOG2E), q).clamp(0, 62 << Q); // |a·LOG2E| ≤ 3.3e18 实践不触发
    let e = fx_exp2_neg(t, Q as u32, Q as u32);
    let s_pos = rne_div(1i64 << (q + Q as u32), (1i64 << Q) + e);
    if neg {
        (1i64 << q) - s_pos
    } else {
        s_pos
    }
}

/// SiLU = x·σ(x), q 位定点。
pub fn silu_fx(x: i64, q: u32) -> i64 {
    rne_shift(x.wrapping_mul(sigmoid_fx(x, q)), q) // ≤ 2^43 实践不触发
}

/// 沿最后一维的整数 softmax, 返回 q 位定点 (和 ≈ 2^q)。
/// 共识性质: 流式分块逐位不变 (max/exp/整数求和均逐元素一致)。
pub fn softmax_fx(logits: &[i64], q: u32) -> Vec<i64> {
    let m = *logits.iter().max().expect("softmax: empty");
    let mut e = Vec::with_capacity(logits.len());
    let mut s: i64 = 0;
    for &v in logits {
        let d = v - m;
        let t = rne_shift(d.wrapping_mul(LOG2E), q); // |d·LOG2E| ≤ 6.7e18 < 2^63
        let x = (-t).clamp(0, 62 << Q);
        let ev = fx_exp2_neg(x, Q as u32, Q as u32);
        s = s.wrapping_add(ev); // 实践不触发 wrap
        e.push(ev);
    }
    let s = s.max(1);
    e.iter().map(|&ev| rne_div(ev << q, s)).collect()
}

/// RMSNorm 整数版: ss=Σx² → mean=rne_div(ss,n) → rms=max(isqrt(max(mean,1)),1)
/// → rne_div(x<<q, rms) → rne_shift(·gain, q) → clamp32。
/// HF eps=1e-6 在整数域映射为 eps_q=1 (规范 §6); ss 用 wrapping 镜像 numpy 回绕语义。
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
