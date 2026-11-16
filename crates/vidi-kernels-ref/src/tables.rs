//! fx_tables 常量 + 运行时指纹校验 (fail-closed)
//! =========================================================================
//! 唯一来源: 内部工程档 spike/kernels/fx_tables.py (表载荷指纹 c4ca085b62e6de28)。
//! 任何人可重跑 spike/tools/gen_tables.py 并比对指纹; 不一致 = 有人改了表 = 拒绝启动。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};

pub const Q: i64 = 30;

pub const CORDIC_ATAN: [i64; 32] = [
    843_314_857, 497_837_829, 263_043_837, 133_525_159,
    67_021_687, 33_543_516, 16_775_851, 8_388_437,
    4_194_283, 2_097_149, 1_048_576, 524_288,
    262_144, 131_072, 65_536, 32_768,
    16_384, 8_192, 4_096, 2_048,
    1_024, 512, 256, 128,
    64, 32, 16, 8,
    4, 2, 1, 0,
];

pub const LOG2E: i64 = 1_549_082_005;
pub const LN2: i64 = 744_261_118;
pub const PI: i64 = 3_373_259_426;
pub const TWO_PI: i64 = 6_746_518_852;
pub const CORDIC_GAIN: i64 = 652_032_874;
pub const INV_SQRT2: i64 = 759_250_125;

pub const TABLES_SHA256: &str = "c4ca085b62e6de28";

/// 复现 python verify_tables(): 重算 CORDIC_GAIN 与载荷指纹。
/// 不符即 Err —— 调用方必须 fail-closed 拒绝启动。
pub fn verify_tables() -> Result<(), String> {
    // gain = prod 1/sqrt(1+2^-2k) —— f64 IEEE 乘/除/sqrt, 全平台位一致
    let mut gain = 1.0f64;
    for k in 0..CORDIC_ATAN.len() {
        gain /= (1.0 + 2.0f64.powi(-2 * (k as i32))).sqrt();
    }
    let gain_i = crate::quant::round_half_even_f64(gain * (1u64 << Q) as f64) as i64;
    if gain_i != CORDIC_GAIN {
        return Err(format!("CORDIC_GAIN 不符: 期望 {CORDIC_GAIN}, 实得 {gain_i}"));
    }
    let payload = CORDIC_ATAN
        .iter()
        .map(|v| v.to_string())
        .collect::<Vec<_>>()
        .join("|")
        + &format!("|{LOG2E}|{LN2}|{PI}|{TWO_PI}|{gain_i}|{INV_SQRT2}|Q={Q}");
    let mut h = Sha256::new();
    h.update(payload.as_bytes());
    let hex = format!("{:x}", h.finalize());
    if &hex[..16] != TABLES_SHA256 {
        return Err(format!(
            "fx_tables 指纹不符: 期望 {TABLES_SHA256}, 实得 {} —— 拒绝启动",
            &hex[..16]
        ));
    }
    Ok(())
}
