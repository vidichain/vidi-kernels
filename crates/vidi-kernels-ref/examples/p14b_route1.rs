//! p14b_route1 — 14B 端到端对账 + 路线 1 尾段重放实测 (《分析/路线1研究》§7-3)
//! =========================================================================
//! 向量集: vectors/p0-14b (gen_vectors_14b.py 生成; untied, lm_head.weight fail-closed;
//! bf16→f32 无损展宽; Rust 侧 Pack::build 独立重量化 = 与 0.6B 相同的双推导对账模式)。
//! 通过线: pack wq 指纹一致 + tape 40/40 逐位 + int64 logits 字节级 —— 全过才进 bench。
//! bench: 尾段重放曲线 replay_tail(k), 每点尾部 tape+logits 与全前向逐位对拍。
//! 运行: cargo run --release -p vidi-kernels-ref --example p14b_route1
//! (release 必须; RAM 需求 ~57GB: raw f32 + pack + 转置 + logits + 快照)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;
use vidi_kernels_ref as vk;

fn sha16(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())[..16].to_string()
}

fn read(p: &PathBuf) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {:?}: {e}", p))
}

fn main() {
    if cfg!(debug_assertions) {
        eprintln!("p14b_route1: 必须用 --release (debug 数字不可用)");
        std::process::exit(2);
    }
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-14b");
    let man: Value =
        serde_json::from_str(&String::from_utf8(read(&dir.join("manifest.json"))).unwrap())
            .expect("manifest.json");
    vk::tables::verify_tables().expect("fx_tables 指纹校验 fail-closed");
    assert!(!man["tied"].as_bool().unwrap(), "p0-14b 应为 untied (本例的验收点)");

    let t0_load = Instant::now();

    // ---- ids
    let ids_bytes = read(&dir.join("ids.i64.bin"));
    assert_eq!(sha16(&ids_bytes), man["ids"]["sha16"].as_str().unwrap(), "ids sha");
    let ids: Vec<i64> = ids_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    // ---- 权重完整性: 流式 sha (59GB 不驻留内存)
    let wpath = dir.join("weights.float32.bin");
    {
        use std::io::Read;
        let mut f = std::fs::File::open(&wpath).expect("open weights");
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 1 << 24];
        loop {
            let n = f.read(&mut buf).expect("read weights");
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        let got = format!("{:x}", h.finalize());
        assert_eq!(&got[..16], man["weights"]["sha16"].as_str().unwrap(), "weights sha (流式)");
    }

    // ---- 逐张量 seek 读 (整文件不驻留; f32→f64 无损展宽) —— Rust 侧独立重量化 (双推导模式)
    let index = man["weights"]["index"].as_object().unwrap();
    let mut raw2d: Vec<vk::pack::RawTensor> = Vec::new();
    let mut gains_raw: Vec<(String, Vec<f64>)> = Vec::new();
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open(&wpath).expect("open weights");
        for (name, ent) in index.iter() {
            let off = ent["offset"].as_u64().unwrap() as u64;
            let count = ent["count"].as_u64().unwrap() as usize;
            let shape: Vec<usize> = ent["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as usize)
                .collect();
            let mut raw = vec![0u8; count * 4];
            f.seek(SeekFrom::Start(off)).expect("seek");
            f.read_exact(&mut raw).expect("read tensor");
            let data: Vec<f64> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
                .collect();
            drop(raw);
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
    let pack = vk::pack::Pack::build(&raw2d, &gains_raw, false, &freqs, sqrt_hd_bits, true)
        .expect("pack build");
    drop(raw2d);
    drop(gains_raw);
    println!(
        "pack build: {:.1} s, lm_key={} (manifest {}), tensors={}",
        t0_load.elapsed().as_secs_f64(),
        pack.lm_key,
        man["pack"]["lm_key"].as_str().unwrap(),
        pack.tensors.len()
    );
    assert_eq!(pack.lm_key, man["pack"]["lm_key"].as_str().unwrap(), "lm_key 解析");
    assert_eq!(
        pack.wq_digest(),
        man["pack"]["wq"].as_str().unwrap(),
        "wq 指纹 vs oracle 侧 (全张量 w8+s 重量化逐位)"
    );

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

    // ---- 全前向 + 快照 (正确性门)
    let t0 = Instant::now();
    let (tape, logits, xs) = engine.forward_snapshots(&ids);
    let full = t0.elapsed().as_secs_f64();
    let exp_tape: Vec<String> = man["expected"]["tape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();
    assert_eq!(tape.len(), exp_tape.len(), "tape 层数");
    let mism = tape.iter().zip(exp_tape.iter()).filter(|(a, b)| a != b).count();
    assert_eq!(mism, 0, "tape 逐位 {}/{} 分叉", tape.len() - mism, tape.len());
    let exp_logits = read(&dir.join("expected/logits.bin"));
    assert_eq!(logits.len() * 8, exp_logits.len(), "logits 尺寸");
    let lg_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(lg_bytes, exp_logits, "int64 logits 字节级");
    println!(
        "conformance PASS: tape {}/{} 逐位 + logits 字节级 | full forward {:.1} s ({:.0} tok/s)",
        tape.len(),
        tape.len(),
        full,
        n as f64 / full
    );

    // ---- 尾段重放曲线
    println!("k_replay  from  seconds  %_of_full  tok/s  (tail tape+logits 逐位对拍)");
    for &k in &[0usize, 1, 2, 4, 7, 14, 21, 28] {
        let from = dims.l - k;
        let x_init: &[i64] = if k == 0 { &xs[dims.l - 1] } else { &xs[from - 1] };
        let t1 = Instant::now();
        let (t_tail, lg_tail) = engine.replay_tail(x_init, from);
        let dt = t1.elapsed().as_secs_f64();
        assert_eq!(&t_tail, &tape[from..], "尾段 tape 分叉 k={k}");
        let tl: Vec<u8> = lg_tail.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(tl, exp_logits, "尾段 logits 分叉 k={k}");
        println!(
            "{k:>8}  {from:>4}  {dt:>7.2}  {:>8.1}  {:>5.0}",
            100.0 * dt / full,
            n as f64 / dt
        );
    }
    println!("P3 bench 注: k=0 = head-only (final norm + lm_head 精确重算)。");
}
