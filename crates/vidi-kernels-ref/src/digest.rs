// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! (Q1b): THE ONE logits-digest implementation.
//!
//! `logits_digest` is the digest the chain commits for a model's logits. It has
//! historically been built inline in the miner (the CUDA path over a `Vec<i64>`,
//! the WGSL path over the raw readback bytes). Those two constructions are
//! byte-identical; this module is the single home both must call, so there is
//! ONE formula — no second derivation anywhere.
//!
//! The fx domain prefix `vidi/mainnet/v0/fx/v1|` is FROZEN (a consensus-adjacent
//! digest identity): port it byte-verbatim. Do not change it.

use sha2::{Digest, Sha256};

/// The frozen fx domain prefix (byte-verbatim; consensus-adjacent identity).
pub const FX_DOMAIN: &[u8] = b"vidi/mainnet/v0/fx/v1|";

fn start_logits_hasher(n: usize, vocab: usize) -> Sha256 {
    let mut h = Sha256::new();
    h.update(FX_DOMAIN);
    h.update(b"logits|int64|");
    h.update(format!("(1, {n}, {vocab})|").as_bytes());
    h
}

fn finish_logits_hasher(mut h: Sha256) -> String {
    h.update(b";");
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Byte-core over the canonical logits byte sequence (int64 LE), logits shaped
/// `(1, n, vocab)`:
///   `sha256( FX_DOMAIN ‖ "logits|int64|" ‖ "(1, {n}, {vocab})|" ‖ lg_le_bytes ‖ ";" )`
///
/// The WGSL/miner and pinned CUDA readback paths hash the raw GPU buffer
/// directly — the SAME byte sequence — so they call this with the readback
/// bytes verbatim.
pub fn logits_digest_from_bytes(lg_le_bytes: &[u8], n: usize, vocab: usize) -> String {
    assert_eq!(
        lg_le_bytes.len(),
        n.saturating_mul(vocab).saturating_mul(8),
        "logits bytes length != n*vocab*8 (fail-closed)"
    );
    let mut h = start_logits_hasher(n, vocab);
    h.update(lg_le_bytes);
    finish_logits_hasher(h)
}

/// Stream-widen raw little-endian `i32` logits bytes (from `VRAM_LOGITS_I32=1`
/// mode) directly into the canonical `int64` LE SHA-256 preimage in 64 KiB
/// stack chunks — zero multi-hundred-MiB temporary heap allocation, and
/// byte-identical to widening to `Vec<i64>` and calling [`logits_digest`].
pub fn logits_digest_from_i32_le_bytes(raw_i32_le: &[u8], n: usize, vocab: usize) -> String {
    assert_eq!(
        raw_i32_le.len(),
        n.saturating_mul(vocab).saturating_mul(4),
        "logits i32 bytes length != n*vocab*4 (fail-closed)"
    );
    let mut h = start_logits_hasher(n, vocab);
    const CHUNK_ELEMS: usize = 8192; // 8192 * 8 = 64 KiB stack buffer
    let mut buf = [0u8; CHUNK_ELEMS * 8];
    for chunk in raw_i32_le.chunks(CHUNK_ELEMS * 4) {
        let (words, rem) = chunk.as_chunks::<4>();
        debug_assert!(rem.is_empty());
        for (i, w) in words.iter().enumerate() {
            let v = i64::from(i32::from_le_bytes(*w));
            buf[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        h.update(&buf[..words.len() * 8]);
    }
    finish_logits_hasher(h)
}

/// `Vec<i64>` wrapper: serialize each value as int64 LE in 64 KiB stack chunks
/// straight into the SAME SHA-256 preimage (zero temporary heap allocation).
/// Byte-identical to [`logits_digest_from_bytes`].
pub fn logits_digest(lg: &[i64], n: usize, vocab: usize) -> String {
    assert_eq!(
        lg.len(),
        n.saturating_mul(vocab),
        "logits length != n*vocab (fail-closed)"
    );
    let mut h = start_logits_hasher(n, vocab);
    const CHUNK_ELEMS: usize = 8192; // 8192 * 8 = 64 KiB stack buffer
    let mut buf = [0u8; CHUNK_ELEMS * 8];
    for chunk in lg.chunks(CHUNK_ELEMS) {
        for (i, &v) in chunk.iter().enumerate() {
            buf[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        h.update(&buf[..chunk.len() * 8]);
    }
    finish_logits_hasher(h)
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
    fn i32_le_bytes_equals_i64_and_byte_core() {
        let vals32: Vec<i32> = vec![i32::MIN, -32768, -1, 0, 1, 32767, i32::MAX, -42];
        let vals64: Vec<i64> = vals32.iter().map(|&v| i64::from(v)).collect();
        let bytes64: Vec<u8> = vals64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes32: Vec<u8> = vals32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let d_i64 = logits_digest(&vals64, 2, 4);
        let d_b64 = logits_digest_from_bytes(&bytes64, 2, 4);
        let d_b32 = logits_digest_from_i32_le_bytes(&bytes32, 2, 4);
        assert_eq!(d_i64, d_b64);
        assert_eq!(d_i64, d_b32);
    }

    #[test]
    fn streaming_chunks_match_across_chunk_boundaries() {
        // 3 * 7001 = 21_003 elements (> 2.5 stack chunks, non-multiple of 8192).
        let n = 3;
        let vocab = 7001;
        let mut st: u64 = 0x517C_C1B7_2722_0A95;
        let mut vals32 = Vec::with_capacity(n * vocab);
        for _ in 0..(n * vocab) {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            vals32.push((st >> 32) as i32);
        }
        let vals64: Vec<i64> = vals32.iter().map(|&v| i64::from(v)).collect();
        let bytes64: Vec<u8> = vals64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes32: Vec<u8> = vals32.iter().flat_map(|v| v.to_le_bytes()).collect();

        let d_i64 = logits_digest(&vals64, n, vocab);
        let d_b64 = logits_digest_from_bytes(&bytes64, n, vocab);
        let d_b32 = logits_digest_from_i32_le_bytes(&bytes32, n, vocab);
        assert_eq!(d_i64, d_b64);
        assert_eq!(d_i64, d_b32);

        // Empty shape sanity check.
        assert_eq!(logits_digest(&[], 0, 0), logits_digest_from_bytes(&[], 0, 0));
        assert_eq!(
            logits_digest(&[], 0, 0),
            logits_digest_from_i32_le_bytes(&[], 0, 0)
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
        assert_eq!(FX_DOMAIN, b"vidi/mainnet/v0/fx/v1|");
    }
}
