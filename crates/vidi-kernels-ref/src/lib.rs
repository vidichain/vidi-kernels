//! vidi-kernels-ref — W2 kernel 语义规范的 Rust CPU 参考实现 (P0)
//! =========================================================================
//! 语义唯一来源: 《W2 kernel 语义规范 v0.1.1》（规范文档随内部运营档）
//! 对照物: oracle（内部工程档 w2_kernel/oracle_w2kernel_v01.py） (a413eb14ae7e6a51)
//! 通过线: 与 oracle 生成的向量集逐位一致 (tests/conformance.rs)。
//!
//! 模块:
//!   tables — fx_tables 常量 + 运行时指纹校验 (fail-closed)
//!   fx     — 整数定点基元 (norma_fx 逐字移植, 全整数全平台一致)
//!   quant  — q16 动态步长量化 (fp32 陷阱①) + f64 重定标 + round-half-to-even
//!   pack   — 权重包构建期量化 (规范 §2) + 指纹
//!   engine — 前向引擎 (规范 §4/§5/§7; oracle forward 1:1)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
pub const ACT_Q: u32 = 12;
pub const GAIN: i64 = 1 << ACT_Q;
pub const I32_MIN: i64 = i32::MIN as i64;
pub const I32_MAX: i64 = i32::MAX as i64;

pub mod engine;
pub mod fx;
pub mod pack;
pub mod quant;
pub mod tables;
