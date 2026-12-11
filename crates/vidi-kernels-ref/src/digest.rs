// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! 34z-70 (Q1b): THE ONE logits-digest implementation.
//!
//! `logits_digest` is the digest the chain commits for a model's logits. It has
//! historically been built inline in the miner (the CUDA path over a `Vec<i64>`,
//! the WGSL path over the raw readback bytes). Those two constructions are
//! byte-identical; this module is the single home both must call, so there is
//! ONE formula — no second derivation anywhere.
//!
//! The fx domain prefix `vidi/test/v0/fx/v1` is FROZEN (a consensus-adjacent
//! digest identity): port it byte-verbatim. Do not change it.

use sha2::{Digest, Sha256};

/// The frozen fx domain prefix (byte-verbatim; consensus-adjacent identity).
pub const FX_DOMAIN: &[u8] = b"vidi/test/v0/fx/v1|";

/// Byte-core over the canonical logits byte sequence (int64 LE), logits shaped
/// `(1, n, vocab)`:
///   `sha256( FX_DOMAIN ‖ "logits|int64|" ‖ "(1, {n}, {vocab})|" ‖ lg_le_bytes ‖ ";" )`
///
/// The WGSL/miner readback path hashes the raw GPU buffer directly — the SAME
/// byte sequence — so it calls this with the readback bytes verbatim.
pub fn logits_digest_from_bytes(lg_le_bytes: &[u8], n: usize, vocab: usize) -> String {
    assert_eq!(
        lg_le_bytes.len(),
        n.saturating_mul(vocab).saturating_mul(8),
        "logits bytes length != n*vocab*8 (fail-closed)"
    );
    let mut h = Sha256::new();
    h.update(FX_DOMAIN);
    h.update(b"logits|int64|");
    h.update(format!("(1, {n}, {vocab})|").as_bytes());
    h.update(lg_le_bytes);
    h.update(b";");
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// `Vec<i64>` wrapper (the CUDA/miner path holds the logits as i64): serialize
/// each value as int64 LE, then the SAME byte-core. Byte-identical to hashing
/// the raw readback buffer.
pub fn logits_digest(lg: &[i64], n: usize, vocab: usize) -> String {
    assert_eq!(
        lg.len(),
        n.saturating_mul(vocab),
        "logits length != n*vocab (fail-closed)"
    );
    let mut b = Vec::with_capacity(lg.len() * 8);
    for v in lg {
        b.extend_from_slice(&v.to_le_bytes());
    }
    logits_digest_from_bytes(&b, n, vocab)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn i64_wrapper_equals_byte_core() {
        let lg: Vec<i64> = vec![1, -2, 3, i64::MAX, i64::MIN, 0];
        let n = 2;
        let vocab = 3;
        let bytes: Vec<u8> = lg.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(
            logits_digest(&lg, n, vocab),
            logits_digest_from_bytes(&bytes, n, vocab)
        );
    }

    #[test]
    fn digest_is_domain_and_shape_bound() {
        let lg: Vec<i64> = vec![7; 6];
        let a = logits_digest(&lg, 2, 3);
        // A different shape (same bytes) is a different digest (shape is in the
        // preimage).
        let b = logits_digest(&lg, 3, 2);
        assert_ne!(a, b);
        // The digest is 64 lowercase hex.
        assert_eq!(a.len(), 64);
        assert!(a.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')));
        // The frozen domain is in the preimage (pinning hashes this prefix).
        assert_eq!(FX_DOMAIN, b"vidi/test/v0/fx/v1|");
    }
}
