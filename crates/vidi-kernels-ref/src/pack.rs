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

pub struct TensorQ {
    pub rows: usize, // number of output rows (weight (rows, cols))
    pub cols: usize, // input dimension K
    pub kind: ScaleKind,
    pub w8: Vec<i8>, // rows×cols
    pub s: Vec<f64>, // Row: one per row; Scalar: exactly 1
}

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
            "model.embed_tokens.weight".to_string()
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
            // row-granular branch: every *proj / *mlp / lm_head; other 2-D tensors (untied embed) = per-tensor
            let is_row = r.name.contains("proj") || r.name.contains("mlp") || r.name == lm_key;
            let (w8, s, kind) = if is_row {
                let mut w8 = vec![0i8; r.data.len()];
                let mut s = vec![0f64; r.rows];
                for row in 0..r.rows {
                    let off = row * r.cols;
                    let mut am = 0f64;
                    for v in &r.data[off..off + r.cols] {
                        let a = v.abs();
                        if a > am {
                            am = a;
                        }
                    }
                    if src_f32 {
                        // f32 source (NEP 50): s = f32(am)/127f32; w8 = rne32(v32/s32)
                        let am32 = am as f32;
                        let sc32 = am32 / 127.0f32;
                        s[row] = sc32 as f64;
                        for (j, v) in r.data[off..off + r.cols].iter().enumerate() {
                            let q =
                                round_half_even_f32((*v as f32) / sc32).clamp(-127.0, 127.0) as i64;
                            w8[off + j] = q as i8;
                        }
                    } else {
                        // f64 source (14B chain): s = am/127.0 (f64); w8 = rne64(v/s)
                        let sc = am / 127.0;
                        s[row] = sc;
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
                if src_f32 {
                    let am32 = am as f32;
                    for (j, v) in r.data.iter().enumerate() {
                        let q = round_half_even_f32((*v as f32) / am32 * 127.0f32)
                            .clamp(-127.0, 127.0) as i64;
                        w8[j] = q as i8;
                    }
                } else {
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

    /// wq fingerprint (same recipe as h2_runner.wq_digest): sorted name + "(r, c)" + w8 bytes + s LE + gains.
    pub fn wq_digest(&self) -> String {
        let mut h = Sha256::new();
        for (name, t) in &self.tensors {
            h.update(name.as_bytes());
            h.update(format!("({}, {})", t.rows, t.cols).as_bytes());
            for &v in &t.w8 {
                h.update(&[(v as u8)]);
            }
            for sv in &t.s {
                h.update(&sv.to_le_bytes());
            }
        }
        for (name, g) in &self.gains {
            h.update(name.as_bytes());
            h.update(format!("({},)", g.len()).as_bytes());
            for gv in g {
                h.update(&gv.to_le_bytes());
            }
        }
        format!("{:x}", h.finalize())[..16].to_string()
    }
}
