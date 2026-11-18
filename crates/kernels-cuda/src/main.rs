// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! kernels-cuda — full 0.6B prefill prototype runner (the C6 P2 pass line).
//! The implementation lives in the crate library; this binary only starts it.
//!
//! Run: cargo run --release -p kernels-cuda          (P2_TRACE=1 prints per-stage hashes)
//! Bench: P3_BENCH=1 times after the correctness gate PASSes

fn main() {
    kernels_cuda::run_prototype();
}
