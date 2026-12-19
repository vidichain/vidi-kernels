// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! `kat` — the CUD-4 startup self-test as a standalone binary.
//!
//! Loads the cubin for this device's compute capability, runs one fixed int8
//! GEMM unit and compares it bit-exactly against the host reference. Exits
//! non-zero on any mismatch, unsupported CC, broken table or bad driver, so a
//! miner can refuse to start instead of mining wrong numbers.
//!
//! Run: cargo run --release -p kernels-cuda --bin kat

fn main() {
    // K-1: fingerprint the non-linear table constants before any
    // dispatch — a mismatch refuses to run instead of accepting a KAT whose
    // host reference would be built on altered tables.
    if let Err(e) = vidi_kernels_ref::tables::verify_tables() {
        eprintln!("CUD-4 KAT: FAIL — fx_tables: {e}");
        std::process::exit(1);
    }
    match kernels_cuda::kat_gemm() {
        Ok(digest) => {
            println!("CUD-4 KAT: PASS (gemm digest {digest})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT: FAIL — {e}");
            std::process::exit(1);
        }
    }
    match kernels_cuda::kat_gemm_tiled() {
        Ok(digest) => {
            println!("CUD-4 KAT tiled: PASS (gemm digest {digest})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT tiled: FAIL — {e}");
            std::process::exit(1);
        }
    }
    // K-2: q16 with INT32_MIN — the u32 sign-magnitude amax path,
    // compared bit-exactly against the production CPU oracle.
    match kernels_cuda::kat_q16_intmin() {
        Ok(detail) => {
            println!("CUD-4 KAT q16 INT32_MIN: PASS ({detail})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT q16 INT32_MIN: FAIL — {e}");
            std::process::exit(1);
        }
    }
    match kernels_cuda::kat_gemm_mma() {
        Ok(digest) => {
            println!("CUD-4 KAT mma: PASS (gemm_i8_mma digest {digest})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT mma: FAIL — {e}");
            std::process::exit(1);
        }
    }
    match kernels_cuda::kat_non_gemm() {
        Ok(digest) => {
            println!("CUD-4 KAT non-gemm: PASS (non-gemm digest {digest})");
        }
        Err(e) => {
            eprintln!("CUD-4 KAT non-gemm: FAIL — {e}");
            std::process::exit(1);
        }
    }
}
