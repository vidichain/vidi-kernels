// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! `overflow_probe` — the CUD-3 overflow injection test as a standalone
//! binary (34z-46).
//!
//! Injects raw int32 activations beyond the production quantization ceiling
//! into the SAME production GEMM kernels (launched by name through the same
//! embedded-cubin machinery as the miner run path) and asserts the C5
//! block-bound guard fires (err flag = 1) instead of wrapping around — plus
//! the legal-at-ceiling negative control (err stays 0, the documented ~0.78%
//! margin). The host-side consumer is the production forward tail
//! (`logits_with_tape`), where `err != 0` aborts the pass loudly: the flag is
//! the rejection, nothing wraps into a result.
//!
//! GPU window only — NOT in the mandatory gate (44 kernels-cuda ruling:
//! gate machines carry no CUDA toolkit and must not need one).
//!
//! Run: cargo run --release -p kernels-cuda --bin overflow_probe

fn main() {
    match kernels_cuda::overflow_probe() {
        Ok(lines) => {
            print!("{lines}");
            println!("OVERFLOW_PROBE: PASS (C5 guard fires on injected overflow, silent on the legal ceiling)");
        }
        Err(e) => {
            eprintln!("OVERFLOW_PROBE: FAIL — {e}");
            std::process::exit(1);
        }
    }
}
