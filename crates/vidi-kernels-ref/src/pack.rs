//! Weight pack: build-time quantization (spec §2, formulas verbatim from V24/oracle) + fail-closed head resolution + fingerprints
//! =========================================================================
//! Zero recomputation at runtime: s/gain/freqs/sqrt_hd are all baked into the pack;
//! pow-class operations with no IEEE correctly-rounded guarantee never enter the runtime.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use crate::quant::{round_half_even_f32, round_half_even_f64};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScaleKind {
    Row,
    Scalar,
}

#[derive(Debug)]
pub struct TensorQ {
    pub rows: usize, // number of output rows (weight (rows, cols))
    pub cols: usize, // input dimension K
    pub kind: ScaleKind,
    pub w8: Vec<i8>, // rows×cols
    pub s: Vec<f64>, // Row: one per row; Scalar: exactly 1
}

#[derive(Debug)]
pub struct Pack {
    pub tensors: BTreeMap<String, TensorQ>,
    pub gains: BTreeMap<String, Vec<i64>>,
    pub freqs_q: Vec<i64>, // HD/2 entries, Q30 fixed point (baked at build time)
    pub sqrt_hd_bits: u64, // baked f64 bit pattern (reference computes it with python pow, carried bit-for-bit)
    pub lm_key: String,
    pub tied: bool,
}

pub struct RawTensor {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>, // f32/f64 raw values widened exactly (bf16→f32→f64 widening is lossless)
}

impl Pack {
    /// Build-time quantization, formulas verbatim identical to V24/oracle (spec §2).
    /// `src_f32`: true when the source weights are f32 — under numpy NEP 50 weak-scalar semantics the reference chain's
    /// quantization arithmetic follows the source dtype: f32 source → amax/division/round all in f32 (proven on the V24 0.6B npz chain);
    /// f64 source (14B safetensors with explicit astype(f64)) → all f64. **s is always packed as an f64-widened bit pattern**
    /// (the engine side only uses the widened values; same for the h2 wq digest). The production spec recommends f64 sources; the f32 path is a
    /// verbatim reproduction of the 0.6B npz historical chain.
    pub fn build(
        raw: &[RawTensor],
        gains_raw: &[(String, Vec<f64>)],
        tied: bool,
        freqs_q: &[i64],
        sqrt_hd_bits: u64,
        src_f32: bool,
    ) -> Result<Pack, String> {
        // fail-closed head resolution (amendment §6): untied must hit an lm_head key, silent fallback forbidden
        let lm_key = if tied {
            // The Rust engine requires a row-quantized lm head; a tied pack's
            // head is the per-tensor embed, which Engine::new would reject
            // with an assert. Fail here, typed, instead of panicking later.
            return Err(
                "tied embed/lm head: the Rust engine needs an untied pack \
                 (the tied path exists in the oracle only)"
                    .to_string(),
            );
        } else if raw.iter().any(|r| r.name == "model.lm_head.weight") {
            "model.lm_head.weight".to_string()
        } else if raw.iter().any(|r| r.name == "lm_head.weight") {
            "lm_head.weight".to_string()
        } else {
            return Err(
                "fail-closed: untied model is missing the lm_head weight key, refusing to start"
                    .to_string(),
            );
        };

        let mut tensors = BTreeMap::new();
        for r in raw {
            if r.rows * r.cols != r.data.len() {
                return Err(format!(
                    "{}: shape {}×{} vs data {}",
                    r.name,
                    r.rows,
                    r.cols,
                    r.data.len()
                ));
            }
            // KR-7 (fail-closed): non-finite weights can never quantize; a NaN
            // would silently yield amax 0 and a zero tensor.
            if let Some(pos) = r.data.iter().position(|v| !v.is_finite()) {
                return Err(format!(
                    "{}: non-finite weight value at index {}",
                    r.name, pos
                ));
            }
            // row-granular branch: every *proj / *mlp / lm_head; other 2-D tensors (untied embed) = per-tensor
            let is_row = r.name.contains("proj") || r.name.contains("mlp") || r.name == lm_key;
            let (w8, s, kind) = if is_row {
                let mut w8 = vec![0i8; r.data.len()];
                let mut s = vec![0f64; r.rows];
                for (row, srow) in s.iter_mut().enumerate() {
                    let off = row * r.cols;
                    let mut am = 0f64;
                    for v in &r.data[off..off + r.cols] {
                        let a = v.abs();
                        if a > am {
                            am = a;
                        }
                    }
                    if am == 0.0 {
                        return Err(format!(
                            "{}: row {} has zero scale (all-zero row)",
                            r.name, row
                        ));
                    }
                    if src_f32 {
                        // f32 source (NEP 50): s = f32(am)/127f32; w8 = rne32(v32/s32)
                        let am32 = am as f32;
                        let sc32 = am32 / 127.0f32;
                        if !sc32.is_normal() {
                            return Err(format!(
                                "{}: row {} scale is not normal (am={am32:e}); refusing silent destruction",
                                r.name, row
                            ));
                        }
                        *srow = sc32 as f64;
                        for (j, v) in r.data[off..off + r.cols].iter().enumerate() {
                            let q =
                                round_half_even_f32((*v as f32) / sc32).clamp(-127.0, 127.0) as i64;
                            w8[off + j] = q as i8;
                        }
                    } else {
                        // f64 source (14B chain): s = am/127.0 (f64); w8 = rne64(v/s)
                        let sc = am / 127.0;
                        if !sc.is_normal() {
                            return Err(format!(
                                "{}: row {} scale is not normal; refusing silent destruction",
                                r.name, row
                            ));
                        }
                        *srow = sc;
                        for (j, v) in r.data[off..off + r.cols].iter().enumerate() {
                            let q = round_half_even_f64(v / sc).clamp(-127.0, 127.0) as i64;
                            w8[off + j] = q as i8;
                        }
                    }
                }
                (w8, s, ScaleKind::Row)
            } else {
                // per-tensor branch: note the formula differs — divide by am first, then multiply by 127 (rounding order differs from row-granular, kept verbatim).
                // semantic difference in s: am is promoted to f64 via float() on the numpy side → s = f64 division (identical on both chains)
                let mut am = 0f64;
                for v in &r.data {
                    let a = v.abs();
                    if a > am {
                        am = a;
                    }
                }
                let mut w8 = vec![0i8; r.data.len()];
                if am == 0.0 {
                    return Err(format!("{}: per-tensor zero scale (all-zero tensor)", r.name));
                }
                if src_f32 {
                    let am32 = am as f32;
                    let sc32 = am32 / 127.0f32;
                    if !sc32.is_normal() {
                        return Err(format!(
                            "{}: per-tensor f32 scale is not normal; refusing silent destruction",
                            r.name
                        ));
                    }
                    for (j, v) in r.data.iter().enumerate() {
                        let q = round_half_even_f32((*v as f32) / am32 * 127.0f32)
                            .clamp(-127.0, 127.0) as i64;
                        w8[j] = q as i8;
                    }
                } else {
                    let sc = am / 127.0;
                    if !sc.is_normal() {
                        return Err(format!(
                            "{}: per-tensor f64 scale is not normal; refusing silent destruction",
                            r.name
                        ));
                    }
                    for (j, v) in r.data.iter().enumerate() {
                        let q = round_half_even_f64(v / am * 127.0).clamp(-127.0, 127.0) as i64;
                        w8[j] = q as i8;
                    }
                }
                (w8, vec![am / 127.0], ScaleKind::Scalar)
            };
            tensors.insert(
                r.name.clone(),
                TensorQ {
                    rows: r.rows,
                    cols: r.cols,
                    kind,
                    w8,
                    s,
                },
            );
        }

        let mut gains = BTreeMap::new();
        for (name, data) in gains_raw {
            for (i, &v) in data.iter().enumerate() {
                if !v.is_finite() || !(v * crate::GAIN as f64).is_finite() {
                    return Err(format!(
                        "{}: non-finite gain at index {} (fail-closed)",
                        name, i
                    ));
                }
            }
            let g: Vec<i64> = data
                .iter()
                .map(|&v| round_half_even_f64(v * crate::GAIN as f64) as i64)
                .collect();
            gains.insert(name.clone(), g);
        }

        Ok(Pack {
            tensors,
            gains,
            freqs_q: freqs_q.to_vec(),
            sqrt_hd_bits,
            lm_key,
            tied,
        })
    }

    /// Full-width wq fingerprint (64 hex) over the shared recipe below.
    ///
    /// the public pack report uses this full-width value — the
    /// historical 16-hex (64-bit) truncation has a birthday bound of 2^32,
    /// too weak for a public claim. [`Self::wq_digest`] stays as the
    /// truncated historical form (bit-identical to it).
    pub fn wq_digest_full(&self) -> String {
        let mut h = Sha256::new();
        for (name, t) in &self.tensors {
            wq_update_tensor(&mut h, name, t.rows, t.cols, &t.w8, &t.s);
        }
        for (name, g) in &self.gains {
            let gains_le: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
            wq_update_gains(&mut h, name, g.len(), &gains_le);
        }
        wq_finish_hex(h)
    }

    /// wq fingerprint (same recipe as h2_runner.wq_digest): sorted name + "(r, c)" + w8 bytes + s LE + gains.
    /// Historical 16-hex truncation of [`Self::wq_digest_full`].
    pub fn wq_digest(&self) -> String {
        self.wq_digest_full()[..16].to_string()
    }
}

// ---- the wq-digest recipe: ONE implementation shared by the in-memory pack
// (typed) and the miner (raw pack-file bytes). The two entry points hash the
// same byte sequence by construction; the tests pin that equality and the
// recipe itself against an independently assembled byte string.

fn wq_update_tensor_prefix(h: &mut Sha256, name: &str, rows: usize, cols: usize) {
    h.update(name.as_bytes());
    h.update(format!("({rows}, {cols})").as_bytes());
}

/// Typed contribution: one tensor's name, "(rows, cols)", w8 bytes, s LE bytes.
/// Feed tensors in BTreeMap (name) order — the order is part of the digest.
pub fn wq_update_tensor(h: &mut Sha256, name: &str, rows: usize, cols: usize, w8: &[i8], s: &[f64]) {
    wq_update_tensor_prefix(h, name, rows, cols);
    for &v in w8 {
        h.update([v as u8]);
    }
    for sv in s {
        h.update(sv.to_le_bytes());
    }
}

/// Byte-face contribution (miner path): identical bytes to [`wq_update_tensor`].
pub fn wq_update_tensor_bytes(
    h: &mut Sha256,
    name: &str,
    rows: usize,
    cols: usize,
    w8: &[u8],
    s_le: &[u8],
) {
    wq_update_tensor_prefix(h, name, rows, cols);
    h.update(w8);
    h.update(s_le);
}

/// One gains vector's contribution: name, "(len,)", then the i64 LE bytes.
pub fn wq_update_gains(h: &mut Sha256, name: &str, count: usize, gains_le: &[u8]) {
    h.update(name.as_bytes());
    h.update(format!("({count},)").as_bytes());
    h.update(gains_le);
}

/// Lowercase-hex (64 chars) of the finished hasher.
pub fn wq_finish_hex(h: Sha256) -> String {
    format!("{:x}", h.finalize())
}

#[cfg(test)]
mod wq_tests {
    use super::*;

    fn tiny_pack() -> Pack {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "a.weight".to_string(),
            TensorQ {
                rows: 2,
                cols: 3,
                kind: ScaleKind::Row,
                w8: vec![-1, 0, 127, -128, 5, 6],
                s: vec![0.5, 0.25],
            },
        );
        tensors.insert(
            "b.weight".to_string(),
            TensorQ {
                rows: 1,
                cols: 2,
                kind: ScaleKind::Scalar,
                w8: vec![7, -7],
                s: vec![1.5],
            },
        );
        let mut gains = BTreeMap::new();
        gains.insert("g.norm".to_string(), vec![1i64, -2, 33]);
        Pack {
            tensors,
            gains,
            freqs_q: vec![],
            sqrt_hd_bits: 0,
            lm_key: "a.weight".to_string(),
            tied: true,
        }
    }

    /// Independent assembly of the expected byte string, then sha256 — pins
    /// the recipe itself (not just self-consistency): any drift in the
    /// recipe (field order, width, sign handling) breaks this.
    #[test]
    fn wq_recipe_matches_an_independently_assembled_byte_string() {
        let p = tiny_pack();
        let mut m: Vec<u8> = Vec::new();
        m.extend_from_slice(b"a.weight");
        m.extend_from_slice(b"(2, 3)");
        m.extend_from_slice(&[0xFF, 0x00, 0x7F, 0x80, 0x05, 0x06]); // i8 as u8
        m.extend_from_slice(&0.5f64.to_le_bytes());
        m.extend_from_slice(&0.25f64.to_le_bytes());
        m.extend_from_slice(b"b.weight");
        m.extend_from_slice(b"(1, 2)");
        m.extend_from_slice(&[0x07, 0xF9]); // 7, -7
        m.extend_from_slice(&1.5f64.to_le_bytes());
        m.extend_from_slice(b"g.norm");
        m.extend_from_slice(b"(3,)");
        m.extend_from_slice(&1i64.to_le_bytes());
        m.extend_from_slice(&(-2i64).to_le_bytes());
        m.extend_from_slice(&33i64.to_le_bytes());
        let want = format!("{:x}", Sha256::digest(&m));
        assert_eq!(p.wq_digest_full(), want, "recipe drifted");
    }

    /// The 16-hex historical form is exactly the truncation of the full one.
    #[test]
    fn wq_digest_is_the_truncation_of_the_full_hex() {
        let p = tiny_pack();
        let full = p.wq_digest_full();
        assert_eq!(full.len(), 64);
        assert!(full
            .chars()
            .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(p.wq_digest(), full[..16]);
    }

    /// Typed and byte-face updaters hash the same bytes (the miner streams
    /// raw pack-file bytes; the in-memory pack feeds typed values).
    #[test]
    fn typed_and_byte_updaters_agree() {
        let p = tiny_pack();
        let mut ht = Sha256::new();
        for (n, t) in &p.tensors {
            wq_update_tensor(&mut ht, n, t.rows, t.cols, &t.w8, &t.s);
        }
        for (n, g) in &p.gains {
            let ge: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
            wq_update_gains(&mut ht, n, g.len(), &ge);
        }
        let mut hb = Sha256::new();
        for (n, t) in &p.tensors {
            let w8: Vec<u8> = t.w8.iter().map(|&v| v as u8).collect();
            let s: Vec<u8> = t.s.iter().flat_map(|v| v.to_le_bytes()).collect();
            wq_update_tensor_bytes(&mut hb, n, t.rows, t.cols, &w8, &s);
        }
        for (n, g) in &p.gains {
            let ge: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
            wq_update_gains(&mut hb, n, g.len(), &ge);
        }
        let typed = wq_finish_hex(ht);
        assert_eq!(typed, wq_finish_hex(hb));
        assert_eq!(typed, p.wq_digest_full());
    }

    /// Ordering matters: swapping two tensors' contributions changes the digest.
    #[test]
    fn tensor_order_is_part_of_the_digest() {
        let mut ht1 = Sha256::new();
        wq_update_tensor(&mut ht1, "a", 1, 1, &[1], &[1.0]);
        wq_update_tensor(&mut ht1, "b", 1, 1, &[2], &[2.0]);
        let mut ht2 = Sha256::new();
        wq_update_tensor(&mut ht2, "b", 1, 1, &[2], &[2.0]);
        wq_update_tensor(&mut ht2, "a", 1, 1, &[1], &[1.0]);
        assert_ne!(wq_finish_hex(ht1), wq_finish_hex(ht2));
    }

    /// nail ①: the pack fingerprint has TWO layers and they are NOT
    /// interchangeable. `wq_digest_*` is the TENSOR-level face (decoded
    /// tensor name+shape+bytes in the recipe's canonical order); the models
    /// distribution' manifest digest is the FILE-set face — sha256 over the
    /// SHA256SUMS text (vidi-models `cmd_anchor` formula, reproduced below
    /// as this test's file-set reference). One pack directory feeds both:
    /// the values differ, and they respond to DIFFERENT mutations — a
    /// SUMS-line order or path change moves only the file-set face (wq
    /// never reads the SUMS; it keys on tensor names in its own canonical
    /// order), while a tensor byte flip moves both. Same source, different
    /// layers: neither value may stand in for the other.
    #[test]
    fn pack_face_layers_are_distinct_and_not_interchangeable() {
        // the pack directory: two tensor files (w8 + s) and one gains file
        let w8_a: Vec<u8> = vec![1, 254, 3, 4];
        let s_a: Vec<u8> = 0.5f64.to_le_bytes().to_vec();
        let w8_b: Vec<u8> = vec![249, 8];
        let s_b: Vec<u8> = 1.25f64.to_le_bytes().to_vec();
        let gains: Vec<u8> = [5i64, -6].iter().flat_map(|v| v.to_le_bytes()).collect();

        // tensor-level face: the miner path (byte-face updaters, canonical
        // name order — exactly what the verify response's pack claim carries)
        let wq = {
            let mut h = Sha256::new();
            wq_update_tensor_bytes(&mut h, "a.weight", 4, 1, &w8_a, &s_a);
            wq_update_tensor_bytes(&mut h, "b.weight", 2, 1, &w8_b, &s_b);
            wq_update_gains(&mut h, "g.norm", 2, &gains);
            wq_finish_hex(h)
        };

        // file-set face: SHA256SUMS text over the same file bytes, then
        // sha256 of that text (the vidi-models anchor formula)
        let fhex = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        let sums = |lines: &str| format!("{:x}", Sha256::digest(lines.as_bytes()));
        let standard = format!(
            "{}  expected/pack/a__weight.w8.bin\n{}  expected/pack/a__weight.s.bin\n{}  expected/pack/b__weight.w8.bin\n{}  expected/pack/b__weight.s.bin\n{}  expected/gains/g__norm.bin\n",
            fhex(&w8_a),
            fhex(&s_a),
            fhex(&w8_b),
            fhex(&s_b),
            fhex(&gains)
        );
        let manifest = sums(&standard);

        // (1) not interchangeable: the same directory's two faces differ
        assert_ne!(wq, manifest, "the two layers must not collide on the same pack");

        // (2) the file-set face sees the SUMS TEXT: a line-order change moves
        // it — and cannot move the tensor face (wq never reads the SUMS)
        let mut reordered = standard.clone();
        let mut lines: Vec<&str> = reordered.lines().collect();
        lines.reverse();
        reordered = lines.join("\n") + "\n";
        assert_ne!(sums(&reordered), manifest, "file-set face sees the SUMS text");

        // (3) the file-set face sees PATHS: a naming change moves it
        let renamed = standard.replace("expected/pack/", "expected/pack2/");
        assert_ne!(sums(&renamed), manifest, "file-set face sees the paths");

        // (4) the tensor face sees TENSOR BYTES: flipping one w8 byte moves
        // the tensor face — and the file-set face with it (the SUMS line
        // hash covers the same bytes)
        let mut w8_a_flipped = w8_a.clone();
        w8_a_flipped[0] ^= 0x01;
        let mut h = Sha256::new();
        wq_update_tensor_bytes(&mut h, "a.weight", 4, 1, &w8_a_flipped, &s_a);
        wq_update_tensor_bytes(&mut h, "b.weight", 2, 1, &w8_b, &s_b);
        wq_update_gains(&mut h, "g.norm", 2, &gains);
        let wq_flipped = wq_finish_hex(h);
        assert_ne!(wq_flipped, wq, "tensor face sees the tensor bytes");
        let flipped_manifest_line = format!(
            "{}  expected/pack/a__weight.w8.bin\n{}  expected/pack/a__weight.s.bin\n{}  expected/pack/b__weight.w8.bin\n{}  expected/pack/b__weight.s.bin\n{}  expected/gains/g__norm.bin\n",
            fhex(&w8_a_flipped),
            fhex(&s_a),
            fhex(&w8_b),
            fhex(&s_b),
            fhex(&gains)
        );
        assert_ne!(sums(&flipped_manifest_line), manifest);
    }
}

#[cfg(test)]
mod kr7_tests {
    use super::*;

    fn raw(name: &str, data: Vec<f64>) -> RawTensor {
        RawTensor {
            name: name.to_string(),
            rows: 1,
            cols: data.len(),
            data,
        }
    }

    #[test]
    fn non_finite_weight_rejects() {
        let r = vec![raw("model.embed_tokens.weight", vec![f64::NAN, 1.0])];
        let err = Pack::build(&r, &[], true, &[0], 0, false).expect_err("NaN must reject");
        assert!(err.contains("non-finite"), "unexpected error: {err}");
    }

    #[test]
    fn zero_row_scale_rejects() {
        let r = vec![raw("model.embed_tokens.weight", vec![1.0, 1.0]),
                      raw("x.proj.weight", vec![0.0, 0.0])];
        let err = Pack::build(&r, &[], true, &[0], 0, false).expect_err("zero row must reject");
        assert!(err.contains("zero scale"), "unexpected error: {err}");
    }

    #[test]
    fn non_finite_gain_rejects() {
        let r = vec![raw("model.embed_tokens.weight", vec![1.0, 1.0])];
        let gains = vec![("model.norm.weight".to_string(), vec![f64::INFINITY])];
        let err = Pack::build(&r, &gains, true, &[0], 0, false).expect_err("inf gain must reject");
        assert!(err.contains("non-finite gain"), "unexpected error: {err}");
    }
}
