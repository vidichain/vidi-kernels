//! 量化语义 (规范 §3/§4.2)
//! =========================================================================
//! 陷阱①: q16 的除法实走 fp32 (PyTorch 整数张量×Python 浮点标量 → 默认 dtype f32;
//!        _dbg_probe_q16 实证)。陷阱②: GAIN 抵消表 (各站点公式见规范 §4.2 表)。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
/// round-half-to-even (f64): 2^52 魔数加法技巧; |x| ≥ 2^52 时 f64 已是整数值, 原样返回。
/// np.round / torch.round 均为 half-to-even, 本函数与之逐位一致。
/// 注意: 魔数技巧只在正数侧有效 (负数时和落入 ULP=0.5 区, 只舍到半格) —— 必须取绝对值
/// 运算再还符号。
#[inline]
pub fn round_half_even_f64(x: f64) -> f64 {
    const MAGIC: f64 = 4503599627370496.0; // 2^52
    let m = x.abs();
    if m >= MAGIC {
        return x;
    }
    let r = (m + MAGIC) - MAGIC;
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// round-half-to-even (f32): 2^23 魔数 (|x| < 2^22 安全区; q16 的 |q| ≤ 32767 ≪ 2^22)。
/// 同 f64: 绝对值侧运算再还符号。
#[inline]
pub fn round_half_even_f32(x: f32) -> f32 {
    const MAGIC: f32 = 8388608.0; // 2^23
    let m = x.abs();
    if m >= MAGIC {
        return x;
    }
    let r = (m + MAGIC) - MAGIC;
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// q16 激活动态步长量化, 参考语义逐字 (规范 §3):
///   amax = max|t| (整数精确); step = max(amax/32767.0, 1e-12) (f64);
///   a = clip(round_half_even_f32(f32(t) / f32(step)), ±32767)  ← fp32 陷阱①
/// 返回 (整数值 f64 载体, step)。
pub fn q16(t: &[i64]) -> (Vec<f64>, f64) {
    let amax = t.iter().map(|v| v.abs()).max().unwrap_or(0);
    let step = f64::max(amax as f64 / 32767.0, 1e-12);
    let step32 = step as f32; // f64→f32: IEEE 最近偶舍入 (numpy np.float32(step) 同)
    let mut a = Vec::with_capacity(t.len());
    for &v in t {
        let q32 = (v as f32) / step32; // i64→f32 舍入 + f32 正确舍入除法
        let a32 = round_half_even_f32(q32);
        let a32 = a32.max(-32767.0).min(32767.0); // f32 域 clamp (numpy/torch 同)
        a.push(a32 as f64); // 整数值 ±32767, 展宽精确
    }
    (a, step)
}

/// gemm 重定标 (规范 §4.2 q/k/v/gate/up 行): round((S·step)·s) → clamp32。
/// `acc` 为 [T, rows] 展平; `s_row` 为行粒度 [rows] —— 按 `idx % rows` 广播到每行
/// (numpy `s[None, :]` 广播语义)。
pub fn gemm_out(acc: &[i64], step: f64, s_row: &[f64], rows: usize) -> Vec<i32> {
    acc.iter()
        .enumerate()
        .map(|(idx, &sv)| {
            let fxv = round_half_even_f64((sv as f64) * step * s_row[idx % rows]);
            fxv.clamp(crate::I32_MIN as f64, crate::I32_MAX as f64) as i32
        })
        .collect()
}
