//! vidi-kernels-ref — Rust CPU reference implementation (P0) of the W2 kernel semantic spec
//! =========================================================================
//! Sole semantic source: "W2 Kernel Semantic Spec v0.1.1" (the spec document itself is not published;
//! the semantics are pinned in-repo by the shipped oracle, the tables fingerprint and the vector manifests)
//! Cross-check target: the frozen Python oracle — the frozen-original digest a413eb14ae7e6a51 is
//! provenance of the pre-export text; the shipped tools/repro/oracle_w2kernel_v01.py is pinned
//! byte-for-byte by tools/repro/SHA256SUMS (bb6c104138d03a55…)
//! Pass line: bit-identical against the oracle-generated vector set (tests/conformance.rs).
//!
//! Modules:
//!   tables — fx_tables constants + runtime fingerprint check (fail-closed)
//!   fx     — integer fixed-point primitives (verbatim port of norma_fx, all-integer, identical on every platform)
//!   quant  — q16 dynamic-scale quantization (fp32 trap #1) + f64 rescaling + round-half-to-even
//!   pack   — build-time weight-pack quantization (spec §2) + fingerprints
//!   engine — forward engine (spec §4/§5/§7; 1:1 with oracle forward)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
pub const ACT_Q: u32 = 12;
pub const GAIN: i64 = 1 << ACT_Q;
pub const I32_MIN: i64 = i32::MIN as i64;
pub const I32_MAX: i64 = i32::MAX as i64;

pub mod digest;
pub mod engine;
pub mod fx;
pub mod pack;
pub mod quant;
pub mod tables;
