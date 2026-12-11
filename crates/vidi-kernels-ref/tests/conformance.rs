//! Public conformance anchor: bit-exact comparison against the 8B vector pack
//! (vectors/p0-8b), regenerated from public HuggingFace weights.
//! =========================================================================
//! Pass line: weight pack byte-identical per tensor + tape per-layer sha256 chain identical + int64 logits byte-identical.
//! Run: cargo test --release -p vidi-kernels-ref  (skipped in debug — the pure-i64 mega-loops are too slow)
//! The generated pack is not committed. When the material is absent this test
//! prints which file is missing and the public regeneration command, then
//! skips instead of panicking.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use vidi_kernels_ref as vk;

const VECTOR_DIR: &str = "../../vectors/p0-8b";

fn sha16(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())[..16].to_string()
}

/// Read one vector-pack file. A missing pack is an operational state (the
/// generated payloads are not committed), so the error carries an actionable
/// public-regeneration hint instead of panicking.
fn read(p: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(p).map_err(|e| {
        format!(
            "missing or unreadable vector material: {}\n  ({e})\n  \
             These packs are generated artifacts, not committed files.\n  \
             Regenerate the public 8B pack (~42 GB) from HuggingFace weights:\n    \
             python -I tools/repro/gen_vectors_8b.py\n  \
             model: Qwen/Qwen3-8B-Base in models/qwen3-8b-base (or $VIDI_MODEL_8B)\n  \
             full recipe: tools/repro/README.md",
            p.display()
        )
    })
}

fn load_f64(bin: &[u8], count: usize) -> Vec<f64> {
    match bin.len() / 8 {
        n if n == count => bin
            .as_chunks::<8>().0.iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect(),
        _ => bin
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes(*c) as f64)
            .collect(),
    }
}

/// Loads the vector set's raw inputs (manifest/raw2d/gains/freqs/sqrt_bits).
type RawInputs = (Value, Vec<vk::pack::RawTensor>, Vec<(String, Vec<f64>)>, Vec<i64>, u64);

fn load_raw_inputs(dir: &Path) -> Result<RawInputs, String> {
    let man: Value =
        serde_json::from_str(&String::from_utf8(read(&dir.join("manifest.json"))?).unwrap())
            .expect("manifest.json");
    // ---- raw weights (bin + index)
    let dtype = man["weights"]["dtype"].as_str().unwrap();
    let wbytes = read(&dir.join(format!("weights.{}.bin", dtype)))?;
    assert_eq!(
        sha16(&wbytes),
        man["weights"]["sha16"].as_str().unwrap(),
        "weights sha"
    );
    let csize = if dtype == "float64" { 8 } else { 4 };
    let index = man["weights"]["index"].as_object().unwrap();
    let mut raw2d: Vec<vk::pack::RawTensor> = Vec::new();
    let mut gains_raw: Vec<(String, Vec<f64>)> = Vec::new();
    for (name, ent) in index {
        let off = ent["offset"].as_u64().unwrap() as usize;
        let count = ent["count"].as_u64().unwrap() as usize;
        let shape: Vec<usize> = ent["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as usize)
            .collect();
        let data: Vec<f64> = load_f64(&wbytes[off..off + count * csize], count);
        if shape.len() == 2 {
            raw2d.push(vk::pack::RawTensor {
                name: name.clone(),
                rows: shape[0],
                cols: shape[1],
                data,
            });
        } else {
            gains_raw.push((name.clone(), data));
        }
    }
    // ---- freqs / sqrt_hd bit patterns (baked, zero pow at runtime)
    let freqs: Vec<i64> = man["freqs_q"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    // sqrt_hd: the manifest stores the f64's little-endian bytes as a hex string — decode the bytes first, then assemble the u64 as LE
    let hexs = man["sqrt_hd_bits"].as_str().unwrap();
    let hd_bytes: Vec<u8> = (0..hexs.len() / 2)
        .map(|i| u8::from_str_radix(&hexs[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let sqrt_hd_bits = u64::from_le_bytes(hd_bytes.try_into().unwrap());
    Ok((man, raw2d, gains_raw, freqs, sqrt_hd_bits))
}

/// A2 (W2 test matrix): untied head-resolution regression, synthetic input —
/// declared untied (tied=false) but no lm_head key anywhere in raw → Pack::build
/// must reject fail-closed (Err); a silent fallback to embed is never allowed.
/// Synthetic so the regression runs with no vector pack on disk.
#[test]
fn a2_untied_missing_lm_key_rejects() {
    if cfg!(debug_assertions) {
        eprintln!("a2: skip in debug profile (use: cargo test --release)");
        return;
    }
    let raw = vec![vk::pack::RawTensor {
        name: "model.embed_tokens.weight".to_string(),
        rows: 2,
        cols: 4,
        data: vec![0.5, -0.25, 0.125, -0.0625, 0.75, -0.5, 0.25, -0.125],
    }];
    let err = match vk::pack::Pack::build(&raw, &[], false, &[], 0, true) {
        Ok(_) => panic!(
            "fail-closed: untied declared + lm_head key missing must reject the build \
             (silent fallback = a repeat of the V24 incident)"
        ),
        Err(e) => e,
    };
    assert!(
        err.contains("lm_head"),
        "rejection must name the missing lm_head head resolution, got: {err}"
    );
}

#[test]
fn conformance_public_8b() {
    if cfg!(debug_assertions) {
        eprintln!("conformance: skip in debug profile (use: cargo test --release)");
        return;
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(VECTOR_DIR);
    // Wholly absent material (no pack directory at all) is an operational
    // state: skip with the regeneration hint. PARTIAL presence — the
    // directory exists but any file is missing or truncated, the exact state
    // an interrupted regeneration or half-copied tree produces — must fail
    // loudly here: a SKIP on a partial pack is a false green on the gate
    // that pins the bit-exact red lines.
    if !dir.exists() {
        if let Err(e) = run_conformance_at(&dir) {
            eprintln!("conformance: SKIP — vector material unavailable\n{e}");
            return;
        }
        panic!("pack directory absent but conformance run unexpectedly succeeded");
    }
    if let Err(e) = run_conformance_at(&dir) {
        panic!("conformance FAILED (partial or unreadable pack is never a skip): {e}");
    }
}

/// The absent-pack path must be a readable error, never a panic and never a
/// silent pass. This runs with no generated material on disk.
#[test]
fn missing_material_is_a_readable_hint() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../vectors/__absent_conformance_pack__");
    let err = run_conformance_at(&dir).expect_err("missing material must return Err");
    assert!(
        err.contains("gen_vectors_8b.py"),
        "hint must name the public regeneration command, got: {err}"
    );
}

fn run_conformance_at(dir: &Path) -> Result<(), String> {
    vk::tables::verify_tables().expect("fx_tables fingerprint check fail-closed");
    let (man, raw2d, gains_raw, freqs, sqrt_hd_bits) = load_raw_inputs(dir)?;

    // ---- ids
    let ids_bytes = read(&dir.join("ids.i64.bin"))?;
    assert_eq!(
        sha16(&ids_bytes),
        man["ids"]["sha16"].as_str().unwrap(),
        "ids sha"
    );
    let ids: Vec<i64> = ids_bytes
        .as_chunks::<8>().0.iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();

    let dtype = man["weights"]["dtype"].as_str().unwrap();
    let tied = man["tied"].as_bool().unwrap();
    let src_f32 = dtype == "float32";
    let pack = vk::pack::Pack::build(&raw2d, &gains_raw, tied, &freqs, sqrt_hd_bits, src_f32)
        .expect("pack build");
    assert_eq!(
        pack.lm_key,
        man["pack"]["lm_key"].as_str().unwrap(),
        "lm_key resolution"
    );

    // ---- weight pack byte comparison per tensor (before the wq assertion — content evidence first)
    let mut tensor_checks = 0usize;
    let mut tensor_bad = 0usize;
    for (name, t) in &pack.tensors {
        let sani = name.replace('/', "__");
        let exp_w8 = read(&dir.join(format!("expected/pack/{sani}.w8.bin")))?;
        let got_w8: Vec<u8> = t.w8.iter().map(|&v| v as u8).collect();
        assert_eq!(got_w8.len(), exp_w8.len(), "{name}: w8 size");
        let bad = got_w8
            .iter()
            .zip(exp_w8.iter())
            .filter(|(a, b)| a != b)
            .count();
        if bad > 0 {
            eprintln!("{name}: w8 byte mismatch {bad}/{}", got_w8.len());
            tensor_bad += 1;
            if tensor_bad == 1 {
                // element-level diagnostics: differing s rows + first differing w8 position + raw weight values
                let exp_s = read(&dir.join(format!("expected/pack/{sani}.s.bin")))?;
                let got_s: Vec<u8> = t.s.iter().flat_map(|v| v.to_le_bytes()).collect();
                let s_bad = got_s
                    .iter()
                    .zip(exp_s.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                eprintln!("  [diag] s differing bytes = {s_bad}/{}", got_s.len());
                let mut s_row_diff = None;
                for (r, chunk) in exp_s.chunks(8).enumerate() {
                    let e = f64::from_le_bytes(chunk.try_into().unwrap());
                    let gv = t.s[r];
                    if e.to_bits() != gv.to_bits() {
                        s_row_diff = Some((r, gv, e));
                        break;
                    }
                }
                if let Some((r, gv, e)) = s_row_diff {
                    eprintln!("  [diag] first differing s row = {r}: got {gv:.17e} exp {e:.17e}");
                } else {
                    eprintln!("  [diag] s identical — differences are purely w8 rounding");
                    let tq = pack.tensors.get(name).unwrap();
                    let rawt = raw2d.iter().find(|x| x.name == *name).unwrap();
                    let cols = tq.cols;
                    let mut shown = 0;
                    for (pos, (a, b)) in got_w8.iter().zip(exp_w8.iter()).enumerate() {
                        if a != b {
                            let (rr, cc) = (pos / cols, pos % cols);
                            let v = rawt.data[pos];
                            let sc32 = t.s[rr] as f32;
                            let q32 = (v as f32) / sc32;
                            eprintln!(
                                "  [diag#{shown}] (r{rr},c{cc}) v={v:.9e} s={:.9e} q32={q32:.9e} got={} exp={}",
                                t.s[rr],
                                *a as i8,
                                *b as i8
                            );
                            shown += 1;
                            if shown >= 5 {
                                break;
                            }
                        }
                    }
                }
            }
            continue;
        }
        let exp_s = read(&dir.join(format!("expected/pack/{sani}.s.bin")))?;
        let got_s: Vec<u8> = t.s.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(got_s, exp_s, "{name}: s byte mismatch");
        tensor_checks += 1;
    }
    assert_eq!(
        tensor_bad,
        0,
        "{tensor_bad} tensors with w8 mismatches (out of {})",
        pack.tensors.len()
    );
    for (name, g) in &pack.gains {
        let sani = name.replace('/', "__");
        let exp_g = read(&dir.join(format!("expected/gains/{sani}.bin")))?;
        let got_g: Vec<u8> = g.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(got_g, exp_g, "{name}: gain byte mismatch");
    }
    assert_eq!(
        pack.freqs_q,
        man["freqs_q"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<_>>(),
        "freqs"
    );
    assert_eq!(
        pack.wq_digest(),
        man["pack"]["wq"].as_str().unwrap(),
        "wq fingerprint"
    );

    // ---- forward
    let cfg = &man["config"];
    let dims = vk::engine::Dims {
        h: cfg["h"].as_u64().unwrap() as usize,
        l: cfg["l"].as_u64().unwrap() as usize,
        nh: cfg["nh"].as_u64().unwrap() as usize,
        kvh: cfg["kvh"].as_u64().unwrap() as usize,
        hd: cfg["hd"].as_u64().unwrap() as usize,
        rep: cfg["rep"].as_u64().unwrap() as usize,
        vocab: cfg["vocab"].as_u64().unwrap() as usize,
        inter: cfg["inter"].as_u64().unwrap() as usize,
    };
    let eng = vk::engine::Engine::new(&pack, dims);
    let t0 = std::time::Instant::now();
    let (tape, logits) = eng.forward(&ids).expect("engine forward");
    let dt = t0.elapsed().as_secs_f64();

    // tape: per-layer sha256 chain
    let exp_tape: Vec<String> = man["expected"]["tape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    let mut mismatch_layer = None;
    for (i, (a, b)) in tape.iter().zip(exp_tape.iter()).enumerate() {
        if a != b {
            mismatch_layer = Some(i);
            eprintln!("first diverging tape layer = {i}: got {a} vs exp {b}");
            break;
        }
    }
    assert!(
        mismatch_layer.is_none(),
        "per-layer sha256 tape chain mismatch (first diverging layer = {:?})",
        mismatch_layer
    );

    // logits: byte level
    let exp_logits = read(&dir.join("expected/logits.bin"))?;
    let got_logits: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(got_logits.len(), exp_logits.len(), "logits size");
    let bad = got_logits
        .iter()
        .zip(exp_logits.iter())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(bad, 0, "logits byte mismatch: {bad} bytes");

    println!(
        "P0 conformance PASS: pack_tensors={tensor_checks} gains={} tape={}/{} layers bit-identical  \
         logits={} elements byte-identical  engine {dt:.0}s",
        pack.gains.len(),
        tape.len(),
        exp_tape.len(),
        logits.len()
    );
    Ok(())
}
