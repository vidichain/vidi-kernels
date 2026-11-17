// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
//! B1b-2 verification binary: the mining input path (`Forward::set_ids`)
//! must be a bit-exact round-trip. Loads the pack through the canonical
//! path, re-feeds the same ids through set_ids, reconciles the logits
//! byte-for-byte against the pack's expected logits; exit non-zero on any
//! divergence (fail-closed — never a silent pass).
use std::path::PathBuf;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-06b"));
    println!("check_set_ids: {}", dir.display());
    match kernels_cuda::check_set_ids(&dir) {
        Ok(()) => println!("set_ids round-trip: PASS (bit-exact)"),
        Err(e) => {
            eprintln!("set_ids round-trip: FAIL: {e}");
            std::process::exit(1);
        }
    }
}
