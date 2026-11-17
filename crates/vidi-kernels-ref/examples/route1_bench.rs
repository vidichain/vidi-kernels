//! route1_bench — CPU measurements for the route-1 verification spot-check (Analysis/Route-1 Research - Verification Spot-Check on CPU §5-3)
//! =========================================================================
//! What is measured: the tail-replay cost curve replay_tail(k) — replay from the layer-boundary snapshot after layer L-k to the output head.
//! Correctness gate: every point's tail tape and int64 logits must match the full forward bit-exactly; any mismatch panics.
//! Run: cargo run --release -p vidi-kernels-ref --example route1_bench
//! (refuses to run in debug — the pure-i64 mega-loops are too slow and the numbers are invalid)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;
use vidi_kernels_ref as vk;

fn read(p: &PathBuf) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {:?}: {e}", p))
}

fn load_f64(bin: &[u8], count: usize) -> Vec<f64> {
    match bin.len() / 8 {
        n if n == count => bin
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        _ => bin
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
    }
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("route1_bench: must run with --release (debug numbers are invalid)");
        std::process::exit(2);
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-06b");
    let man: Value =
        serde_json::from_str(&String::from_utf8(read(&dir.join("manifest.json"))).unwrap())
            .expect("manifest.json");
    vk::tables::verify_tables().expect("fx_tables fingerprint check fail-closed");

    // ---- ids (same source as conformance)
    let ids: Vec<i64> = read(&dir.join("ids.i64.bin"))
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    // ---- pack build (same loader semantics as conformance)
    let dtype = man["weights"]["dtype"].as_str().unwrap();
    let wbytes = read(&dir.join(format!("weights.{}.bin", dtype)));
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
        let data = load_f64(&wbytes[off..off + count * csize], count);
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
    let freqs: Vec<i64> = man["freqs_q"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let hexs = man["sqrt_hd_bits"].as_str().unwrap();
    let hd_bytes: Vec<u8> = (0..hexs.len() / 2)
        .map(|i| u8::from_str_radix(&hexs[2 * i..2 * i + 2], 16).unwrap())
        .collect();
    let sqrt_hd_bits = u64::from_le_bytes(hd_bytes.try_into().unwrap());
    let tied = man["tied"].as_bool().unwrap();
    let pack = vk::pack::Pack::build(
        &raw2d,
        &gains_raw,
        tied,
        &freqs,
        sqrt_hd_bits,
        dtype == "float32",
    )
    .expect("pack build");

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
    let n = man["n_tokens"].as_u64().unwrap() as usize;
    let engine = vk::engine::Engine::new(&pack, dims);

    // ---- full forward + layer-boundary snapshots (correctness baseline)
    let t0 = Instant::now();
    let (tape, logits, xs) = engine.forward_snapshots(&ids);
    let full = t0.elapsed().as_secs_f64();
    let exp_tape0 = man["expected"]["tape"][0].as_str().unwrap();
    assert_eq!(
        &tape[0], exp_tape0,
        "tape[0] does not match the vectors — bench refuses to report numbers"
    );
    println!(
        "full forward (embed+28L+head): {full:.2} s  ({:.0} tok/s)",
        n as f64 / full
    );

    // ---- tail replay curve: k=0 runs head only (from=L); k>=1 replays L-k..L from xs[L-k-1]
    println!("k_replay  from  seconds  %_of_full  tok/s  (tail tape+logits bit-exact cross-check)");
    for &k in &[0usize, 1, 2, 4, 7, 14, 21] {
        let from = dims.l - k;
        let x_init: &[i64] = if k == 0 {
            &xs[dims.l - 1]
        } else {
            &xs[from - 1]
        };
        let t1 = Instant::now();
        let (t_tail, lg_tail) = engine.replay_tail(x_init, from);
        let dt = t1.elapsed().as_secs_f64();
        assert_eq!(&t_tail, &tape[from..], "tail tape diverged at k={k}");
        assert_eq!(lg_tail, logits, "tail logits diverged at k={k}");
        println!(
            "{k:>8}  {from:>4}  {dt:>7.2}  {:>8.1}  {:>5.0}",
            100.0 * dt / full,
            n as f64 / dt
        );
    }
    println!("P3 bench note: k=0 = head-only (final norm + lm_head recomputed exactly).");
}
