// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! `kat_i4` — 34zM1 §7-2b/§7-3 driver: loads the p14-i4 pack into the CUDA
//! Forward (the int4-resident face, k_gemm_i4), which runs the startup
//! reconciliation against the oracle int4-face expectations (expected-i4
//! tape/logits, bit for bit) and prints the VRAM budget reports that are
//! the §7-3 residency evidence. Exits non-zero on any mismatch.
//!
//! Run: VIDI_I4_PACK=../../vectors/p14-i4 cargo run --release -p kernels-cuda --bin kat_i4

fn main() {
    let dir = std::path::PathBuf::from(
        std::env::var("VIDI_I4_PACK").unwrap_or_else(|_| "../../vectors/p14-i4".into()),
    );
    match kernels_cuda::Forward::load(&dir, 384) {
        Ok(_fwd) => {
            println!("I4 FORWARD LOAD OK — startup reconciliation passed (int4 face)");
        }
        Err(e) => {
            eprintln!("I4 LOAD FAIL: {e}");
            std::process::exit(1);
        }
    }
}
