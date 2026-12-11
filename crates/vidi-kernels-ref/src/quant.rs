//! Quantization semantics (spec §3/§4.2)
//! =========================================================================
//! Trap #1: q16 division actually runs in fp32 (PyTorch integer tensor × Python float scalar → default dtype f32;
//!        proven by _dbg_probe_q16). Trap #2: GAIN-cancellation table (per-site formulas in the spec §4.2 table).

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
/// round-half-to-even (f64): the 2^52 magic-addition trick; for |x| ≥ 2^52 f64 is already integral, returned as-is.
/// np.round / torch.round are both half-to-even; this function is bit-identical to them.
/// Note: the magic trick only works on the positive side (with negatives the sum lands in the ULP=0.5 region and rounds only to half a step) —
/// the absolute value must be taken, operated on, then the sign restored.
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

/// round-half-to-even (f32): 2^23 magic (safe zone |x| < 2^22; q16 has |q| ≤ 32767 ≪ 2^22).
/// Same as f64: operate on the absolute-value side, then restore the sign.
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

/// q16 activation dynamic-scale quantization, verbatim reference semantics (spec §3):
///   amax = max|t| (integer-exact); step = max(amax/32767.0, 1e-12) (f64);
///   a = clip(round_half_even_f32(f32(t) / f32(step)), ±32767)  ← fp32 trap #1
/// Returns (integer values carried in f64, step).
pub fn q16(t: &[i64]) -> (Vec<f64>, f64) {
    let amax = t.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let step = f64::max(amax as f64 / 32767.0, 1e-12);
    let step32 = step as f32; // f64→f32: IEEE round-to-nearest-even (same as numpy np.float32(step))
    let mut a = Vec::with_capacity(t.len());
    for &v in t {
        let q32 = (v as f32) / step32; // i64→f32 rounding + correctly-rounded f32 division
        let a32 = round_half_even_f32(q32);
        let a32 = a32.clamp(-32767.0, 32767.0); // f32-domain clamp (same as numpy/torch; input is integer-derived, never NaN)
        a.push(a32 as f64); // integral value ±32767, widening is exact
    }
    (a, step)
}

/// gemm rescaling (spec §4.2 q/k/v/gate/up rows): round((S·step)·s) → clamp32.
/// `acc` is [T, rows] flattened; `s_row` is row-granular [rows] — broadcast onto each row via `idx % rows`
/// (numpy `s[None, :]` broadcast semantics).
pub fn gemm_out(acc: &[i64], step: f64, s_row: &[f64], rows: usize) -> Vec<i32> {
    acc.iter()
        .enumerate()
        .map(|(idx, &sv)| {
            let fxv = round_half_even_f64((sv as f64) * step * s_row[idx % rows]);
            fxv.clamp(crate::I32_MIN as f64, crate::I32_MAX as f64) as i32
        })
        .collect()
}
