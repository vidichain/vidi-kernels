//! Forward engine — 1:1 port of the frozen oracle's forward (spec §4/§5/§7; digest pins: tools/repro/)
//! =========================================================================
//! Bit-exactness notes: rescaling f64 sequences verbatim left-to-right; the GEMM core does exact full-K i64 accumulation
//! (the R convention, exactly equal in value to the oracle's chunked f64); per-site formulas in the quant.rs/pack.rs comments and spec §4.2.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use crate::fx;
use crate::pack::{Pack, ScaleKind};
use crate::quant::{gemm_out, q16, round_half_even_f64};
use crate::tables::Q as FXQ;
use crate::{ACT_Q, GAIN, I32_MAX, I32_MIN};
use sha2::{Digest, Sha256};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub h: usize,
    pub l: usize,
    pub nh: usize,
    pub kvh: usize,
    pub hd: usize,
    pub rep: usize,
    pub vocab: usize,
    pub inter: usize,
}

impl Dims {
    pub fn qdim(&self) -> usize {
        self.nh * self.hd
    }
    pub fn kvdim(&self) -> usize {
        self.kvh * self.hd
    }
}

fn widen32(v: &[i32]) -> Vec<i64> {
    v.iter().map(|&x| x as i64).collect()
}

// KR-6 (owner ruling, 2026-12-14): every consensus accumulation face in the
// engine is checked and rejects with a typed Err on overflow. The fx.rs
// primitives keep wrapping internally — after these guards their inputs are
// bounded, so the internal wrap is unreachable on the consensus path.
// Documented exception: rmsnorm's sum-of-squares (fx.rs) keeps the oracle's
// silent wrap on the residual stream — it mirrors the oracle bit-for-bit and
// is bounded by the observed weight magnitudes, but it is not a checked face.
fn overflow(site: &str) -> String {
    format!("consensus arithmetic overflow at {site}")
}

fn ck_add(acc: i64, b: i64, site: &str) -> Result<i64, String> {
    acc.checked_add(b).ok_or_else(|| overflow(site))
}

fn ck_mul(a: i64, b: i64, site: &str) -> Result<i64, String> {
    a.checked_mul(b).ok_or_else(|| overflow(site))
}

/// np.repeat_interleave(heads, rep): repeated head h ← original head h/rep
fn repeat_heads(src: &[i32], t: usize, heads: usize, hd: usize, rep: usize) -> Vec<i32> {
    let mut out = vec![0i32; t * heads * rep * hd];
    for i in 0..t {
        for hh in 0..heads * rep {
            let sh = hh / rep;
            for j in 0..hd {
                out[(i * heads * rep + hh) * hd + j] = src[(i * heads + sh) * hd + j];
            }
        }
    }
    out
}

pub struct Engine<'p> {
    pack: &'p Pack,
    dims: Dims,
    wt: HashMap<&'p str, Vec<i8>>, // w8 transposed (k_in, rows) — memory-layout optimization only, bit-neutral
    sqrt_hd: f64, // baked bit pattern (spec §5: zero tolerance for sqrt/pow platform differences)
}

impl<'p> Engine<'p> {
    pub fn new(pack: &'p Pack, dims: Dims) -> Engine<'p> {
        // KR-15: table fingerprint verification at the constructor, not at a
        // caller's discretion (fail-closed before any consensus arithmetic).
        crate::tables::verify_tables()
            .unwrap_or_else(|e| panic!("tables verification failed: {e}"));
        // KR-5/KR-15: constructor-time table/dim verification (fail-closed).
        assert!(
            dims.h > 0
                && dims.l > 0
                && dims.nh > 0
                && dims.kvh > 0
                && dims.hd > 0
                && dims.rep > 0
                && dims.vocab > 0
                && dims.inter > 0,
            "Dims contains a zero component: {dims:?}"
        );
        assert_eq!(dims.hd % 2, 0, "hd must be even (rope half): {}", dims.hd);
        // Architecture invariant, NOT head_dim==hidden/nh: Qwen3-0.6B has
        // h=1024, nh=16, hd=128 (attention width 2048). The real invariants are
        // the GQA group relation and the table shapes below.
        assert_eq!(
            dims.kvh * dims.rep,
            dims.nh,
            "GQA group relation kvh*rep != nh ({}*{} != {})",
            dims.kvh,
            dims.rep,
            dims.nh
        );
        assert_eq!(
            pack.freqs_q.len(),
            dims.hd / 2,
            "freqs_q len {} != hd/2 {}",
            pack.freqs_q.len(),
            dims.hd / 2
        );
        let lm = pack
            .tensors
            .get(pack.lm_key.as_str())
            .unwrap_or_else(|| panic!("missing lm tensor {}", pack.lm_key));
        assert_eq!(lm.rows, dims.vocab, "lm rows != vocab");
        assert_eq!(lm.kind, ScaleKind::Row, "lm tensor must be row-quantized");
        assert_eq!(lm.s.len(), dims.vocab, "lm scale rows != vocab");
        let emb = pack
            .tensors
            .get("model.embed_tokens.weight")
            .expect("missing embed tensor");
        assert!(
            emb.rows >= dims.vocab,
            "embed rows {} < vocab {}",
            emb.rows,
            dims.vocab
        );
        match emb.kind {
            ScaleKind::Row => assert_eq!(emb.s.len(), emb.rows, "embed scale rows"),
            ScaleKind::Scalar => assert_eq!(emb.s.len(), 1, "embed scalar scale"),
        }
        assert_eq!(
            pack.gains.get("model.norm.weight").map(|g| g.len()),
            Some(dims.h),
            "final-norm gain length"
        );
        let mut wt = HashMap::new();
        for (name, t) in &pack.tensors {
            let mut tv = vec![0i8; t.cols * t.rows];
            for j in 0..t.rows {
                for k in 0..t.cols {
                    tv[k * t.rows + j] = t.w8[j * t.cols + k];
                }
            }
            wt.insert(name.as_str(), tv);
        }
        Engine {
            pack,
            dims,
            wt,
            sqrt_hd: f64::from_bits(pack.sqrt_hd_bits),
        }
    }

    /// Exact integer matmul core: src [T,k_in] × w8^T [k_in,rows] → [T,rows], exact full-K i64.
    /// Skipping zeros = additive identity for integer adds, bit-neutral. Per-site product/partial-sum bounds in the spec §4.2 table (<2^63).
    fn gemm_acc(&self, src: &[i64], t_rows: usize, k_in: usize, name: &str) -> Result<Vec<i64>, String> {
        let tq = self
            .pack
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if tq.cols != k_in {
            return Err(format!("{name}: K mismatch"));
        }
        if tq.kind != ScaleKind::Row {
            return Err(format!("{name}: expect row-quantized"));
        }
        if src.len() != t_rows * k_in {
            return Err(format!("{name}: src size"));
        }
        let w = self.wt.get(name).expect("transpose missing");
        let rows = tq.rows;
        let mut acc = vec![0i64; t_rows * rows];
        for i in 0..t_rows {
            let srow = &src[i * k_in..(i + 1) * k_in];
            let arow = &mut acc[i * rows..(i + 1) * rows];
            for (kk, &av) in srow.iter().enumerate() {
                if av == 0 {
                    continue;
                }
                let wrow = &w[kk * rows..(kk + 1) * rows];
                for (j, &wj) in wrow.iter().enumerate() {
                    let prod = ck_mul(av, wj as i64, name)?;
                    arow[j] = ck_add(arow[j], prod, name)?;
                }
            }
        }
        Ok(acc)
    }

    /// q/k/v/gate/up site (spec §4.2): q16(trap #1) → acc → round((S·step)·s) → clamp32
    fn gemm(&self, src_fx32: &[i32], t_rows: usize, k_in: usize, name: &str) -> Result<Vec<i32>, String> {
        let src = widen32(src_fx32);
        let (a, step) = q16(&src);
        let ai: Vec<i64> = a.iter().map(|&v| v as i64).collect();
        let acc = self.gemm_acc(&ai, t_rows, k_in, name)?;
        let tq = self.pack.tensors.get(name).ok_or_else(|| format!("missing tensor {name}"))?;
        Ok(gemm_out(&acc, step, &tq.s, tq.rows))
    }

    /// (t, heads, hd) i32 → per-head RMSNorm(gain[heads,hd]) → RoPE(Q30, rotate_half)
    /// → GQA repeat to heads×rep heads when repeat=true (V24 order: norm first, then rope)
    fn norm_rope_repeat(
        &self,
        src: &[i32],
        t: usize,
        heads: usize,
        g: &[i64],
        repeat: bool,
        pos: &[i64],
    ) -> Result<Vec<i32>, String> {
        let d = self.dims;
        let hd = d.hd;
        let half = hd / 2;
        let n_heads_out = if repeat { heads * d.rep } else { heads };
        assert!(
            g.len() == hd || g.len() == heads * hd,
            "gain len {} is neither hd {} nor heads*hd {}",
            g.len(),
            hd,
            heads * hd
        );
        assert!(
            src.len() >= t * heads * hd,
            "norm input short: {} < {}",
            src.len(),
            t * heads * hd
        );
        assert!(pos.len() >= t, "pos short: {} < {}", pos.len(), t);
        let mut out = vec![0i32; t * n_heads_out * hd];
        // keep the indexed loop: pos.len() < t must panic loudly (fail-closed
        // bound), and an enumerate rewrite would silently iterate short
        #[allow(clippy::needless_range_loop)]
        for i in 0..t {
            for hh in 0..heads {
                let base = (i * heads + hh) * hd;
                // V24 semantics = expand_as broadcast: gain len==hd is a single shared head (reference npz chain);
                // len==heads·hd is per-head. Both are compatible with expand semantics.
                let gslice: &[i64] = if g.len() == hd {
                    g
                } else {
                    &g[hh * hd..(hh + 1) * hd]
                };
                let xr: Vec<i64> = src[base..base + hd].iter().map(|&v| v as i64).collect();
                let y = fx::rmsnorm_fx(&xr, gslice, ACT_Q);
                for j in 0..half {
                    let ang = ck_mul(pos[i], self.pack.freqs_q[j], "rope_angle")?;
                    let (s_, c) = fx::cordic_sincos(ang);
                    let a = y[j] as i64;
                    let b = y[half + j] as i64;
                    let ac = ck_mul(a, c, "rope_o0")?;
                    let bs = ck_mul(b, s_, "rope_o0")?;
                    let o0v = ac.checked_sub(bs).ok_or_else(|| overflow("rope_o0"))?;
                    let o0 = fx::rne_shift(o0v, FXQ as u32).clamp(I32_MIN, I32_MAX) as i32;
                    let bc = ck_mul(b, c, "rope_o1")?;
                    let as_ = ck_mul(a, s_, "rope_o1")?;
                    let o1v = ck_add(bc, as_, "rope_o1")?;
                    let o1 = fx::rne_shift(o1v, FXQ as u32).clamp(I32_MIN, I32_MAX) as i32;
                    out[base + j] = o0;
                    out[base + half + j] = o1;
                }
            }
        }
        if repeat {
            Ok(repeat_heads(&out, t, heads, hd, d.rep))
        } else {
            Ok(out)
        }
    }

    /// Forward: returns (per-layer tape — chain of sha256(x_i int64 LE)[:16], int64 logits).
    /// Spec §8: mining consumes int64 logits (hashable); real-valued logits are for reconciliation only and never leave this interface.
    pub fn forward(&self, ids: &[i64]) -> Result<(Vec<String>, Vec<i64>), String> {
        let d = self.dims;
        let t = ids.len();
        if t == 0 {
            // An empty prompt would skip every layer and return a
            // valid-looking (tape, logits) pair — a degenerate no-work claim
            // passing fail-open. Every other malformed input is a typed Err;
            // this is that same gate.
            return Err("forward: empty id sequence".to_string());
        }
        if self.pack.tensors[self.pack.lm_key.as_str()].rows != d.vocab {
            return Err("lm rows != vocab".to_string());
        }
        let x = self.embed(ids, t)?;
        self.run_layers_head(x, t, 0)
    }

    /// embed table lookup: round((w8·s)·GAIN) → i64 (spec §4.2, operation order verbatim)
    fn embed(&self, ids: &[i64], t: usize) -> Result<Vec<i64>, String> {
        let d = self.dims;
        let gain_f = GAIN as f64;
        let emb = self
            .pack
            .tensors
            .get("model.embed_tokens.weight")
            .ok_or_else(|| "missing embed".to_string())?;
        let mut x = vec![0i64; t * d.h];
        for (i, &id) in ids.iter().enumerate() {
            if id < 0 || id as usize >= emb.rows {
                return Err(format!(
                    "token id {id} out of embed range (rows {})",
                    emb.rows
                ));
            }
            let off = id as usize * d.h;
            for j in 0..d.h {
                let v = match emb.kind {
                    ScaleKind::Scalar => (emb.w8[off + j] as f64) * emb.s[0],
                    ScaleKind::Row => (emb.w8[off + j] as f64) * emb.s[id as usize],
                } * gain_f;
                x[i * d.h + j] = round_half_even_f64(v) as i64;
            }
        }
        Ok(x)
    }

    /// Layer loop from..L + final norm + lm_head. Shared by forward / replay_tail, zero semantic divergence.
    fn run_layers_head(
        &self,
        mut x: Vec<i64>,
        t: usize,
        from: usize,
    ) -> Result<(Vec<String>, Vec<i64>), String> {
        let d = self.dims;
        if t == 0 {
            // An empty prompt would skip every layer and return a
            // valid-looking (tape, logits) pair — the same fail-open face
            // forward() rejects; the whole forward family shares this gate.
            return Err("empty id sequence".to_string());
        }
        if x.len() != t * d.h {
            return Err("x size".to_string());
        }
        if self.pack.tensors[self.pack.lm_key.as_str()].rows != d.vocab {
            return Err("lm rows != vocab".to_string());
        }
        let pos: Vec<i64> = (0..t as i64).collect();
        let mut tape = Vec::with_capacity(d.l);
        let mut g_buf = vec![0i32; t * d.h];
        for li in from..d.l {
            tape.push(self.layer(li, &pos, &mut x, &mut g_buf)?);
        }
        let logits = self.head(&x, t)?;
        Ok((tape, logits))
    }

    /// Layer-boundary snapshot replay (route 1 spot-check bench entry): x_init = the layer-boundary
    /// snapshot after layer from-1 (forward_snapshots' xs[from-1]); replays layers from..L + head; from = L
    /// runs head only (exact lm_head recomputation cost). Same layer implementation verbatim as forward, zero semantic divergence.
    pub fn replay_tail(&self, x_init: &[i64], from: usize) -> Result<(Vec<String>, Vec<i64>), String> {
        if !(1..=self.dims.l).contains(&from) {
            return Err(format!("from {from} not in [1, L={}]", self.dims.l));
        }
        if !x_init.len().is_multiple_of(self.dims.h) {
            return Err("x_init size not a multiple of h".to_string());
        }
        if x_init.is_empty() {
            return Err("replay_tail: empty x_init".to_string());
        }
        self.run_layers_head(x_init.to_vec(), x_init.len() / self.dims.h, from)
    }

    /// Forward snapshot variant: additionally returns layer-boundary snapshots xs[j] = x after layer j (i64).
    #[allow(clippy::type_complexity)] // the (tape, logits, per-layer snapshots) triple IS the public face
    pub fn forward_snapshots(
        &self,
        ids: &[i64],
    ) -> Result<(Vec<String>, Vec<i64>, Vec<Vec<i64>>), String> {
        let d = self.dims;
        let t = ids.len();
        if t == 0 {
            return Err("forward_snapshots: empty id sequence".to_string());
        }
        if self.pack.tensors[self.pack.lm_key.as_str()].rows != d.vocab {
            return Err("lm rows != vocab".to_string());
        }
        let mut x = self.embed(ids, t)?;
        let pos: Vec<i64> = (0..t as i64).collect();
        let mut tape = Vec::with_capacity(d.l);
        let mut xs = Vec::with_capacity(d.l);
        let mut g_buf = vec![0i32; t * d.h];
        for li in 0..d.l {
            tape.push(self.layer(li, &pos, &mut x, &mut g_buf)?);
            xs.push(x.clone());
        }
        let logits = self.head(&x, t)?;
        Ok((tape, logits, xs))
    }

    /// Single-layer forward (layer li), returns that layer's tape hash. Shared by the forward family;
    /// semantics verbatim identical to the original monolithic loop body (P0_TRACE anchors included).
    // &mut Vec stays: the forward family clones the buffer mid-flight (x_attn/x_mlp),
    // and the signature is the oracle face — leave the shape, allow the nag.
    #[allow(clippy::ptr_arg)]
    fn layer(
        &self,
        li: usize,
        pos: &[i64],
        x: &mut Vec<i64>,
        g_buf: &mut Vec<i32>,
    ) -> Result<String, String> {
        let d = self.dims;
        let t = x.len() / d.h;
        let p = format!("model.layers.{li}.");
        let two24 = (1u64 << (2 * ACT_Q)) as f64; // GAIN² = 2^24
        let gain_f = GAIN as f64;
        let trace = std::env::var("P0_TRACE").is_ok();
        let dig64 = |v: &[i64]| {
            let mut h = Sha256::new();
            for x in v {
                h.update(x.to_le_bytes());
            }
            format!("{:x}", h.finalize())[..16].to_string()
        };
        let dig32 = |v: &[i32]| {
            let mut h = Sha256::new();
            for x in v {
                h.update(x.to_le_bytes());
            }
            format!("{:x}", h.finalize())[..16].to_string()
        };
        if trace && li == 0 {
            eprintln!("L0 x_in {}", dig64(&*x));
        }

        // input_layernorm
        for i in 0..t {
            let out = fx::rmsnorm_fx(
                &x[i * d.h..(i + 1) * d.h],
                self.pack
                    .gains
                    .get(&(p.clone() + "input_layernorm.weight"))
                    .ok_or_else(|| format!("{p}input_layernorm gain missing"))?,
                ACT_Q,
            );
            g_buf[i * d.h..(i + 1) * d.h].copy_from_slice(&out);
        }

        // q/k/v proj
        let q_raw = self.gemm(g_buf, t, d.h, &(p.clone() + "self_attn.q_proj.weight"))?;
        let k_raw = self.gemm(g_buf, t, d.h, &(p.clone() + "self_attn.k_proj.weight"))?;
        let v_fx = self.gemm(g_buf, t, d.h, &(p.clone() + "self_attn.v_proj.weight"))?;
        if trace && li == 0 {
            eprintln!("L0 h_fx {}", dig32(g_buf));
            eprintln!("L0 q_raw {}", dig32(&q_raw));
            eprintln!("L0 k_raw {}", dig32(&k_raw));
            eprintln!("L0 v_fx {}", dig32(&v_fx));
        }

        // QK-Norm + RoPE + GQA repeat (V24 order: norm → rope → repeat)
        let q_fx = self.norm_rope_repeat(
            &q_raw,
            t,
            d.nh,
            self.pack
                .gains
                .get(&(p.clone() + "self_attn.q_norm.weight"))
                .ok_or_else(|| format!("{p}q_norm gain missing"))?,
            false,
            pos,
        )?;
        let k_fx_rep = self.norm_rope_repeat(
            &k_raw,
            t,
            d.kvh,
            self.pack
                .gains
                .get(&(p.clone() + "self_attn.k_norm.weight"))
                .ok_or_else(|| format!("{p}k_norm gain missing"))?,
            true,
            pos,
        )?;
        let v_rep = repeat_heads(&v_fx, t, d.kvh, d.hd, d.rep);
        if trace && li == 0 {
            eprintln!("L0 q_fx {}", dig32(&q_fx));
            eprintln!("L0 k_fx_rep {}", dig32(&k_fx_rep));
            eprintln!("L0 v_rep {}", dig32(&v_rep));
        }

        // scores: q16 → per-head exact int64 acc → ((acc·qs)·ks)/2^24/sqrt_hd
        // → mask (strict upper triangle −1e30) → round(·GAIN) clamp32 (spec §5)
        let (q16m, qs) = q16(&widen32(&q_fx));
        let (k16m, ks) = q16(&widen32(&k_fx_rep));
        let q16i: Vec<i64> = q16m.iter().map(|&v| v as i64).collect();
        let k16i: Vec<i64> = k16m.iter().map(|&v| v as i64).collect();
        if trace && li == 0 {
            eprintln!("L0 q16m {}", dig64(&q16i));
            eprintln!("L0 k16m {}", dig64(&k16i));
            eprintln!("L0 qs {qs:.17e} ks {ks:.17e}");
        }
        let mut sc32 = vec![0i32; t * d.nh * t];
        for qi in 0..t {
            for hh in 0..d.nh {
                let qbase = (qi * d.nh + hh) * d.hd;
                for ki in 0..t {
                    let kbase = (ki * d.nh + hh) * d.hd;
                    let mut acc = 0i64;
                    for dd in 0..d.hd {
                        let prod = ck_mul(q16i[qbase + dd], k16i[kbase + dd], "attn_score")?;
                        acc = ck_add(acc, prod, "attn_score")?;
                    }
                    let mut sc = ((acc as f64) * qs) * ks / two24 / self.sqrt_hd;
                    if ki > qi {
                        sc = -1e30;
                    }
                    sc32[(qi * d.nh + hh) * t + ki] = round_half_even_f64(sc * gain_f)
                        .clamp(I32_MIN as f64, I32_MAX as f64)
                        as i32;
                }
            }
        }

        // probs = softmax_fx(sc32, ACT_Q) int64; weighted sum T = Σ probs·v16 (v quantized to int16 first,
        // vs scalar — spec §5 item 7)
        let (v16, vs) = q16(&widen32(&v_rep));
        let v16i: Vec<i64> = v16.iter().map(|&v| v as i64).collect();
        let mut attn_t = vec![0i64; t * d.qdim()];
        let mut row64 = vec![0i64; t];
        let mut probs_h00: Vec<i64> = Vec::new();
        for qi in 0..t {
            for hh in 0..d.nh {
                let row_start = (qi * d.nh + hh) * t;
                let row = &sc32[row_start..row_start + t];
                for (dst, srcv) in row64.iter_mut().zip(row.iter()) {
                    *dst = *srcv as i64;
                }
                let probs = fx::softmax_fx(&row64, ACT_Q);
                if trace && li == 0 && qi == 0 && hh == 0 {
                    probs_h00 = probs.clone();
                }
                for dd in 0..d.hd {
                    let mut acc = 0i64;
                    for ki in 0..t {
                        let pv = probs[ki];
                        if pv != 0 {
                            let prod = ck_mul(pv, v16i[(ki * d.nh + hh) * d.hd + dd], "attn_v")?;
                            acc = ck_add(acc, prod, "attn_v")?;
                        }
                    }
                    attn_t[(qi * d.nh + hh) * d.hd + dd] = acc;
                }
            }
        }
        if trace && li == 0 {
            eprintln!("L0 sc32 {}", dig32(&sc32));
            eprintln!(
                "L0 sc_samp {:?} {:?}",
                (0..4)
                    .map(|ki| {
                        let mut acc = 0i64;
                        for dd in 0..d.hd {
                            acc += q16i[dd] * k16i[(ki * d.nh) * d.hd + dd];
                        }
                        ((acc as f64) * qs) * ks / two24 / self.sqrt_hd
                    })
                    .collect::<Vec<_>>(),
                (0..4)
                    .map(|ki| {
                        let mut acc = 0i64;
                        for dd in 0..d.hd {
                            acc += q16i[(5 * d.nh + 3) * d.hd + dd]
                                * k16i[(ki * d.nh + 3) * d.hd + dd];
                        }
                        ((acc as f64) * qs) * ks / two24 / self.sqrt_hd
                    })
                    .collect::<Vec<_>>()
            );
            eprintln!(
                "L0 sc32_samp {:?} {:?}",
                (0..4).map(|ki| sc32[ki]).collect::<Vec<_>>(),
                (0..4)
                    .map(|ki| sc32[(5 * d.nh + 3) * t + ki])
                    .collect::<Vec<_>>()
            );
            eprintln!("L0 v16i {}", dig64(&v16i));
            eprintln!("L0 probs_q0h0 {}", dig64(&probs_h00));
            eprintln!("L0 attn_t {}", dig64(&attn_t));
            eprintln!("L0 vs {vs:.17e}");
        }

        // o_proj: round((S_o·vs)·o_s/GAIN) — trap #2, a single /GAIN; residual add (i64)
        let o_acc = self.gemm_acc(
            &attn_t,
            t,
            d.qdim(),
            &(p.clone() + "self_attn.o_proj.weight"),
        )?;
        let o_s = &self
            .pack
            .tensors
            .get(&(p.clone() + "self_attn.o_proj.weight"))
            .ok_or_else(|| format!("{p}o_proj tensor missing"))?
            .s;
        let mut x_attn = x.clone();
        for i in 0..t {
            for r in 0..d.h {
                let fxv = round_half_even_f64(((o_acc[i * d.h + r] as f64) * vs) * o_s[r] / gain_f);
                x_attn[i * d.h + r] = ck_add(
                    x[i * d.h + r],
                    fxv.clamp(I32_MIN as f64, I32_MAX as f64) as i64,
                    "residual_attn",
                )?;
            }
        }
        *x = x_attn;
        if trace && li == 0 {
            eprintln!("L0 o_acc {}", dig64(&o_acc));
            eprintln!("L0 x_attn {}", dig64(x));
        }

        // post_attention_layernorm + gate/up + silu·up + down (trap #2, no division) + residual add
        for i in 0..t {
            let out = fx::rmsnorm_fx(
                &x[i * d.h..(i + 1) * d.h],
                self.pack
                    .gains
                    .get(&(p.clone() + "post_attention_layernorm.weight"))
                    .ok_or_else(|| format!("{p}post_attention_layernorm gain missing"))?,
                ACT_Q,
            );
            g_buf[i * d.h..(i + 1) * d.h].copy_from_slice(&out);
        }
        let g_raw = self.gemm(g_buf, t, d.h, &(p.clone() + "mlp.gate_proj.weight"))?;
        let u_raw = self.gemm(g_buf, t, d.h, &(p.clone() + "mlp.up_proj.weight"))?;
        let mut act = vec![0i64; t * d.inter];
        for idx in 0..act.len() {
            let prod = ck_mul(
                fx::silu_fx(g_raw[idx] as i64, ACT_Q),
                u_raw[idx] as i64,
                "silu_up",
            )?;
            let v = fx::rne_shift(prod, ACT_Q);
            act[idx] = v.clamp(I32_MIN, I32_MAX);
        }
        let d_acc = self.gemm_acc(&act, t, d.inter, &(p.clone() + "mlp.down_proj.weight"))?;
        let d_s = &self
            .pack
            .tensors
            .get(&(p.clone() + "mlp.down_proj.weight"))
            .ok_or_else(|| format!("{p}down_proj tensor missing"))?
            .s;
        let mut x_mlp = x.clone();
        for i in 0..t {
            for r in 0..d.h {
                let fxv = round_half_even_f64((d_acc[i * d.h + r] as f64) * d_s[r]);
                x_mlp[i * d.h + r] = ck_add(
                    x[i * d.h + r],
                    fxv.clamp(I32_MIN as f64, I32_MAX as f64) as i64,
                    "residual_mlp",
                )?;
            }
        }
        *x = x_mlp;
        if trace && li == 0 {
            eprintln!("L0 g_raw {}", dig32(&g_raw));
            eprintln!("L0 u_raw {}", dig32(&u_raw));
            eprintln!("L0 act {}", dig64(&act));
            eprintln!("L0 d_acc {}", dig64(&d_acc));
            eprintln!("L0 x_mlp {}", dig64(x));
        }

        // tape: sha256(x_i int64 LE)[:16]
        let mut hasher = Sha256::new();
        for v in x.iter() {
            hasher.update(v.to_le_bytes());
        }
        let hex = format!("{:x}", hasher.finalize());
        Ok(hex[..16].to_string())
    }

    /// final norm + lm_head: round(S_lm·lm_s/GAIN) → int64 (spec §4.2/§8)
    fn head(&self, x: &[i64], t: usize) -> Result<Vec<i64>, String> {
        let d = self.dims;
        let gain_f = GAIN as f64;
        let mut g_buf = vec![0i32; t * d.h];
        for i in 0..t {
            let out = fx::rmsnorm_fx(
                &x[i * d.h..(i + 1) * d.h],
                self.pack
                    .gains
                    .get("model.norm.weight")
                    .ok_or_else(|| "final-norm gain missing".to_string())?,
                ACT_Q,
            );
            g_buf[i * d.h..(i + 1) * d.h].copy_from_slice(&out);
        }
        let h_fx = widen32(&g_buf);
        let lm_acc = self.gemm_acc(&h_fx, t, d.h, self.pack.lm_key.as_str())?;
        let lm = self
            .pack
            .tensors
            .get(self.pack.lm_key.as_str())
            .ok_or_else(|| format!("lm tensor {} missing", self.pack.lm_key))?;
        let mut logits = vec![0i64; t * d.vocab];
        for i in 0..t {
            for r in 0..d.vocab {
                let fxv = round_half_even_f64((lm_acc[i * d.vocab + r] as f64) * lm.s[r] / gain_f);
                logits[i * d.vocab + r] = fxv as i64;
            }
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod kr6_tests {
    use super::*;
    use crate::pack::{Pack, ScaleKind, TensorQ};
    use std::collections::BTreeMap;

    fn tiny_pack() -> Pack {
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            TensorQ {
                rows: 1,
                cols: 2,
                kind: ScaleKind::Scalar,
                w8: vec![0, 0],
                s: vec![1.0],
            },
        );
        tensors.insert(
            "lm".to_string(),
            TensorQ {
                rows: 1,
                cols: 2,
                kind: ScaleKind::Row,
                w8: vec![0, 0],
                s: vec![1.0],
            },
        );
        tensors.insert(
            "t".to_string(),
            TensorQ {
                rows: 1,
                cols: 2,
                kind: ScaleKind::Row,
                w8: vec![1, 1],
                s: vec![1.0],
            },
        );
        let mut gains = BTreeMap::new();
        gains.insert("model.norm.weight".to_string(), vec![1i64, 1]);
        Pack {
            tensors,
            gains,
            freqs_q: vec![0],
            sqrt_hd_bits: 0,
            lm_key: "lm".to_string(),
            tied: false,
        }
    }

    fn tiny_dims() -> Dims {
        Dims {
            h: 2,
            l: 1,
            nh: 1,
            kvh: 1,
            hd: 2,
            rep: 1,
            vocab: 1,
            inter: 1,
        }
    }

    #[test]
    fn accumulation_overflow_is_typed_err() {
        let pack = tiny_pack();
        let eng = Engine::new(&pack, tiny_dims());
        let err = eng
            .gemm_acc(&[i64::MAX, 1], 1, 2, "t")
            .expect_err("overflow must be rejected");
        assert!(err.contains("overflow"), "unexpected error: {err}");
    }

    #[test]
    fn replay_tail_bad_from_is_typed_err() {
        let pack = tiny_pack();
        let eng = Engine::new(&pack, tiny_dims());
        let err = eng.replay_tail(&[0, 0], 0).expect_err("from=0 rejected");
        assert!(err.contains("from"), "unexpected error: {err}");
    }

    #[test]
    fn token_id_out_of_table_is_typed_err() {
        let pack = tiny_pack();
        let eng = Engine::new(&pack, tiny_dims());
        let err = eng.forward(&[1]).expect_err("id 1 out of rows 1");
        assert!(err.contains("out of embed range"), "unexpected error: {err}");
    }
}
