//! S2W 向量集对账侧 (scores2 + wsum) —— main.rs 一字不动 (2026-11-13 e2 派单)
//! =========================================================================
//! 对账对象 = 生产 kernel 字节: 运行时从 src/main.rs 提取 COMMON/SHADERS 字面量
//! (锚点 `const COMMON: &str = r#"` / `const SHADERS: &str = r#"`, 终止 `"#;`),
//! sha256 指纹断言 = `79aa8d7c4f25ea79` 才放行 —— main.rs 被改动 (如 GPU 小件) 后
//! 此处 fail-closed, 须有意识更新指纹并重跑对账。
//!
//! 向量集: 内部工程档 attn_vectors_s2w/ (vidi-dc 生成侧 PASS, manifest 含契约公式
//! 与逐文件 sha16; 本侧只读, 逐文件指纹校验后使用)。
//! 口径: REAL 28 层 / PROXY14 4 层 (NH=40/KVH=8/REP=5, kh=h/5 映射, not_14b_measured)
//! / BOUND t=70/64/1 因果前缀 (非整 tile 边界)。
//! 对账 = scores2 输出 sc32 与 wsum 输出 attn i64 与期望文件**字节级全等**。
//!
//! 运行: cargo run --release --bin recon_s2w
//! 产出: verify_s2w_recon_result.json (输出目录 = VIDI_VECTOR_ROOT 或向量集所在目录)
//!
//! 向量集定位: 环境变量 VIDI_VECTOR_ROOT 或命令行第一个参数；缺省 = 本仓 vectors/。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const PINNED_SHADER_FP: &str = "c5fbae77e4af415b";
const PINNED_MAINRS_FP: &str = "066f5f0e492c72c4";

/// 解析向量集根目录：命令行参数 > VIDI_VECTOR_ROOT > 本仓 vectors/。
fn vector_root(crate_dir: &Path) -> PathBuf {
    if let Some(a) = std::env::args().nth(1) {
        return PathBuf::from(a);
    }
    if let Ok(v) = std::env::var("VIDI_VECTOR_ROOT") {
        return PathBuf::from(v);
    }
    crate_dir.join("..").join("..").join("vectors")
}

fn sha16(b: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b);
    h.finalize()[..8].iter().map(|x| format!("{x:02x}")).collect()
}

fn read(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// 从 main.rs 源文本提取 r#"..."# 字面量 (锚点固定)
fn extract_literal(src: &str, anchor: &str) -> String {
    let i = src.find(anchor).unwrap_or_else(|| panic!("anchor not found: {anchor}")) + anchor.len();
    let j = src[i..].find("\"#;").expect("terminator not found") + i;
    src[i..j].to_string()
}

/// f64 上传字节: bits 字符串优先 (逐字节精确); bits 与 JSON 十进制若差 ulp 不硬断言
/// (manifest 生成侧 meta 两路序列化在个别层不自洽, 如 L10 ks), 由调用方降级重试并记录
fn f64_upload(val: &serde_json::Value, bits: Option<&serde_json::Value>) -> (Vec<u8>, bool) {
    match bits {
        Some(serde_json::Value::String(hx)) => {
            let mut a = [0u8; 8];
            for i in 0..8 {
                a[i] = u8::from_str_radix(&hx[i * 2..i * 2 + 2], 16).unwrap();
            }
            let f = f64::from_bits(u64::from_le_bytes(a));
            if f == val.as_f64().unwrap() {
                (f.to_le_bytes().to_vec(), true)
            } else {
                // bits ≠ json: 返回 json 十进制路径 (round-trip 精确), anomaly 由调用方记
                (val.as_f64().unwrap().to_le_bytes().to_vec(), false)
            }
        }
        _ => (val.as_f64().unwrap().to_le_bytes().to_vec(), true),
    }
}

fn bits_bytes(hp: &serde_json::Value, suite: &str) -> Vec<u8> {
    // bound suite 无 scst_f64_bits 键 → json f64 回退 (√HD/4096.0 均为 round-trip 精确双精度)
    let arr = match hp[suite]["scst_f64_bits"].as_array() {
        Some(a) => a.clone(),
        None => {
            return hp[suite]["scst_f64"]
                .as_array().unwrap()
                .iter()
                .flat_map(|v| v.as_f64().unwrap().to_le_bytes().to_vec())
                .collect();
        }
    };
    let mut out = Vec::new();
    for bv in &arr {
        let hx = bv.as_str().unwrap();
        for i in 0..8 {
            out.push(u8::from_str_radix(&hx[i * 2..i * 2 + 2], 16).unwrap());
        }
    }
    out
}

fn main() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mainrs = crate_dir.join("src").join("main.rs");
    let tdir = vector_root(&crate_dir);
    let vset = tdir.join("attn_vectors_s2w");

    // ---- 0. 生产 kernel 字节锚定 ----
    let src_bytes = read(&mainrs);
    let mainrs_fp = sha16(&src_bytes);
    let src = String::from_utf8(src_bytes.clone()).expect("utf8");
    let common = extract_literal(&src, "const COMMON: &str = r#\"");
    let shaders = extract_literal(&src, "const SHADERS: &str = r#\"");
    let shader_fp = sha16(format!("{common}{shaders}").as_bytes());
    println!("main.rs fp = {mainrs_fp} (pinned {PINNED_MAINRS_FP})");
    println!("shader  fp = {shader_fp} (pinned {PINNED_SHADER_FP})");
    assert_eq!(mainrs_fp, PINNED_MAINRS_FP, "main.rs 漂移: 对账基线失效, 须更新指纹重跑");
    assert_eq!(shader_fp, PINNED_SHADER_FP, "SHADER 源漂移: kernel 字节与对账基线不符");
    let man_fp = sha16(&read(&vset.join("manifest.json")));
    let hp_fp = sha16(&read(&vset.join("host_params.json")));
    println!("manifest fp = {man_fp} | host_params fp = {hp_fp}");

    let man: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("manifest.json"))).expect("manifest json");
    let hp: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("host_params.json"))).expect("host_params json");

    // ---- 1. 设备 (fail-closed 特性检查, 同 main.rs 口径) ----
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no adapter");
    let feats = adapter.features();
    assert!(
        feats.contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64),
        "fail-closed: 缺 SHADER_F64/SHADER_INT64"
    );
    let al = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("recon-s2w"),
            required_features: wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64,
            required_limits: wgpu::Limits {
                max_buffer_size: al.max_buffer_size,
                max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
                max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
                ..Default::default()
            },
        },
        None,
    ))
    .expect("request_device");

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("recon-s2w"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(format!("{common}{shaders}"))),
    });
    let mk_pipe = |entry: &'static str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: entry,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        })
    };
    let pipe_scores2 = mk_pipe("scores2");
    let pipe_wsum = mk_pipe("wsum");

    fn storage_buf(device: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        if !bytes.is_empty() {
            b.slice(..).get_mapped_range_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        b.unmap();
        b
    }
    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| {
            t.send(res).unwrap();
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        r.recv().unwrap().expect("map");
        let out = s.get_mapped_range().to_vec();
        drop(s.get_mapped_range());
        rb.unmap();
        out
    }

    // ---- 2. suites: (host_params 键, 目录, meta 键, 层列表) ----
    let suites: Vec<(&str, &str, &str, Vec<String>)> = vec![
        ("real", "real", "real", (0..28).map(|l| format!("L{l:02}")).collect()),
        ("proxy14", "proxy14", "proxy14",
         ["L00", "L09", "L19", "L27"].iter().map(|s| s.to_string()).collect()),
        ("bound_t70", "bound", "bound", vec!["t070".into()]),
        ("bound_t64", "bound", "bound", vec!["t064".into()]),
        ("bound_t1", "bound", "bound", vec!["t001".into()]),
    ];

    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut anomalies: Vec<serde_json::Value> = Vec::new();
    let mut all_ok = true;
    let t_all = std::time::Instant::now();

    for (hpkey, dir, metakey, layers) in &suites {
        let prm_s2: Vec<u32> = hp[*hpkey]["scores2_prm_u32"]
            .as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let prm_ws: Vec<u32> = hp[*hpkey]["wsum_prm_u32"]
            .as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let scst_b = bits_bytes(&hp, hpkey);
        for layer in layers {
            let sub = format!("{dir}/{layer}");
            let subd = vset.join(&sub); // 对账目录
            let t_m = &man["meta"][metakey][layer.as_str()];
            let t = t_m["T"].as_u64().unwrap() as usize;
            let nh = t_m["NH"].as_u64().unwrap() as usize;
            let hd = t_m["HD"].as_u64().unwrap() as usize;
            let ntot = t * nh * t;
            // 逐文件指纹校验 (fail-closed)
            for f in ["qa.i32.bin", "ka.i32.bin", "va.i32.bin", "probs.i64.bin",
                      "sc32.i32.bin", "attn.i64.bin"] {
                let full = format!("{sub}/{f}");
                let fp = man["files"][*dir][full.as_str()]["sha16"].as_str().expect("sha16");
                let got = sha16(&read(&subd.join(f)));
                assert_eq!(got, fp, "向量指纹不符: {sub}/{f}");
            }
            let qa = read(&subd.join("qa.i32.bin"));
            let ka = read(&subd.join("ka.i32.bin"));
            let va = read(&subd.join("va.i32.bin"));
            let probs = read(&subd.join("probs.i64.bin"));
            let sc_exp = read(&subd.join("sc32.i32.bin"));
            let attn_exp = read(&subd.join("attn.i64.bin"));

            // ---- scores2 (缓冲序同 main.rs: qa,ka,qs,ks,sc,prm,scst) ----
            let bits_on = *metakey != "proxy14";
            let (qs_bytes, qm_ok) = f64_upload(&t_m["qs"], bits_on.then(|| t_m["qs_bits"].as_str()).map(serde_json::Value::from).as_ref());
            let (ks_bytes, km_ok) = f64_upload(&t_m["ks"], bits_on.then(|| t_m["ks_bits"].as_str()).map(serde_json::Value::from).as_ref());
            let run_scores2 = |qs_le: &[u8], ks_le: &[u8]| -> (Vec<u8>, f64) {
                let qs_b = storage_buf(&device, qs_le);
                let ks_b = storage_buf(&device, ks_le);
                let qa_b = storage_buf(&device, &qa);
                let ka_b = storage_buf(&device, &ka);
                let sc_b = storage_buf(&device, &vec![0u8; ntot * 4]);
                let prm_b = storage_buf(&device, &prm_s2.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
                let scst_b = storage_buf(&device, &scst_b);
                let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    layout: &pipe_scores2.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: qa_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: ka_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: qs_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: ks_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: sc_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: prm_b.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: scst_b.as_entire_binding() },
                    ],
                    label: None,
                });
                let t0 = std::time::Instant::now();
                {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: None, timestamp_writes: None,
                        });
                        pass.set_pipeline(&pipe_scores2);
                        pass.set_bind_group(0, &bg, &[]);
                        pass.dispatch_workgroups(prm_s2[3], 1, 1);
                    }
                    queue.submit(Some(enc.finish()));
                }
                let t_s2_ms = t0.elapsed().as_secs_f64() * 1000.0;
                (readback(&device, &queue, &sc_b, sc_exp.len() as u64), t_s2_ms)
            };
            let (sc_got0, t_s2) = run_scores2(&qs_bytes, &ks_bytes);
            let mut s2_ok = sc_got0 == sc_exp;
            let mut s2_source = "bits";
            let mut sc_got = sc_got0;
            if !s2_ok && (!qm_ok || !km_ok) {
                // bits 路不匹配且 manifest meta 存在 ulp anomaly → json 十进制重试
                let (qs_j, ks_j) = (
                    t_m["qs"].as_f64().unwrap().to_le_bytes().to_vec(),
                    t_m["ks"].as_f64().unwrap().to_le_bytes().to_vec(),
                );
                let (g2, _) = run_scores2(&qs_j, &ks_j);
                s2_ok = g2 == sc_exp;
                sc_got = g2;
                s2_source = if s2_ok { "json" } else { "neither" };
            }

            // ---- wsum (缓冲序同 main.rs: probs,va,attn,prm) ----
            let probs_b = storage_buf(&device, &probs);
            let va_b = storage_buf(&device, &va);
            let attn_b = storage_buf(&device, &vec![0u8; t * nh * hd * 8]);
            let prm_b2 = storage_buf(&device, &prm_ws.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_wsum.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: probs_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: va_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: attn_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: prm_b2.as_entire_binding() },
                ],
                label: None,
            });
            let wg_ws = (t * nh * hd).div_ceil(256);
            let t1 = std::time::Instant::now();
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: None, timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipe_wsum);
                    pass.set_bind_group(0, &bg2, &[]);
                    pass.dispatch_workgroups(wg_ws as u32, 1, 1);
                }
                queue.submit(Some(enc.finish()));
            }
            let attn_got = readback(&device, &queue, &attn_b, attn_exp.len() as u64);
            let ws_ok = attn_got == attn_exp;
            let t_ws = t1.elapsed().as_secs_f64() * 1000.0;

            all_ok &= s2_ok && ws_ok;
            if !qm_ok || !km_ok {
                println!("{sub}: [anomaly] manifest bits vs json ulp 差 (qs_ok={qm_ok} ks_ok={km_ok}, scores2 来源={s2_source})");
                anomalies.push(serde_json::json!({
                    "layer": sub, "qs_bits_match": qm_ok, "ks_bits_match": km_ok,
                    "scores2_source": s2_source,
                }));
            }
            println!(
                "{sub}: scores2={} [{s2_source}] sc32 {}|{} ({t_s2:.0}ms)  wsum={} attn {}|{} ({t_ws:.0}ms)",
                if s2_ok { "OK " } else { "FAIL" },
                sha16(&sc_got), sha16(&sc_exp),
                if ws_ok { "OK " } else { "FAIL" },
                sha16(&attn_got), sha16(&attn_exp),
            );
            rows.push(serde_json::json!({
                "suite": hpkey, "layer": layer,
                "scores2_match": s2_ok, "wsum_match": ws_ok, "scores2_scalar_source": s2_source,
                "sc32_got": sha16(&sc_got), "sc32_exp": sha16(&sc_exp),
                "attn_got": sha16(&attn_got), "attn_exp": sha16(&attn_exp),
            }));
        }
    }

    println!(
        "T0-{} ({} suites, {} rows, {:.1}s)",
        if all_ok { "ALL-PASS" } else { "FAIL" },
        suites.len(), rows.len(), t_all.elapsed().as_secs_f64()
    );
    let res = serde_json::json!({
        "role": "S2W 向量集对账侧 (scores2+wsum, main.rs 一字不动)",
        "vector_set": "attn_vectors_s2w",
        "pinned": {"main_rs_fp": PINNED_MAINRS_FP, "shader_fp": PINNED_SHADER_FP},
        "observed": {"main_rs_fp": mainrs_fp, "shader_fp": shader_fp,
                     "manifest_fp": man_fp, "host_params_fp": hp_fp},
        "suites": rows,
        "manifest_meta_anomalies": anomalies,
        "all_bitwise_match": all_ok,
        "elapsed_s": t_all.elapsed().as_secs_f64(),
    });
    let outp = tdir.join("verify_s2w_recon_result.json");
    std::fs::write(&outp, serde_json::to_string_pretty(&res).unwrap()).expect("write result");
    println!("result -> {}", outp.display());
    if !all_ok {
        std::process::exit(1);
    }
}
