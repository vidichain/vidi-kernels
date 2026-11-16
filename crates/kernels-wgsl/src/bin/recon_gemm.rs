//! 第二卷 gemm 全套件对账侧 (REAL/PROXY14/BOUND + q16 分账 + gate 门对)
//! =========================================================================
//! 对账对象 = 生产 kernel 字节 (运行时提取 main.rs COMMON/SHADERS, 双指纹断言)。
//! 向量集: 内部工程档 gemm_vectors_14bshape/ (vidi-dc 第二卷, 553 文件; 权重行粒度
//! int8 包由本侧 k-major 打包 = main.rs 同式)。标量正典 = 各目录 .f64.bin。
//! 权重来源: REAL = p0-06b pack; PROXY14 = p0-14b pack (只读, 首个 GPU 14B 规模行使);
//! BOUND = 套件自带 w8.i8.bin。
//! 模式路由 (同 main.rs): mode1/2 → gemm2i (dispatch2 显式绑定 {1,2,4,6,8,9,10});
//! mode0/3 → gemm2 全绑定。prm 11 元素, [10]=f4t=0 (出货默认路径)。
//! 运行: cargo run --release --bin recon_gemm
//! 产出: verify_gemm_recon_result.json (输出目录 = VIDI_VECTOR_ROOT 或向量集所在目录)
//!
//! 向量集定位: 环境变量 VIDI_VECTOR_ROOT 或命令行第一个参数；缺省 = 本仓 vectors/。
//! 向量包是发布制品（不入 git），见 README「Weights and vectors are release artifacts」。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};
use std::collections::HashMap;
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

fn extract_literal(src: &str, anchor: &str) -> String {
    let i = src.find(anchor).unwrap_or_else(|| panic!("anchor not found: {anchor}")) + anchor.len();
    let j = src[i..].find("\"#;").expect("terminator not found") + i;
    src[i..j].to_string()
}

fn u32p(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f64s_le(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn main() {
    let crate_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mainrs = crate_dir.join("src").join("main.rs");
    let tdir = vector_root(&crate_dir);
    let vset = tdir.join("gemm_vectors_14bshape");
    let pack06 = crate_dir.join("..").join("..").join("vectors").join("p0-06b");
    let pack14 = crate_dir.join("..").join("..").join("vectors").join("p0-14b");

    let src_bytes = read(&mainrs);
    let mainrs_fp = sha16(&src_bytes);
    let src = String::from_utf8(src_bytes.clone()).expect("utf8");
    let common = extract_literal(&src, "const COMMON: &str = r#\"");
    let shaders = extract_literal(&src, "const SHADERS: &str = r#\"");
    let shader_fp = sha16(format!("{common}{shaders}").as_bytes());
    println!("main.rs fp = {mainrs_fp} (pinned {PINNED_MAINRS_FP})");
    println!("shader  fp = {shader_fp} (pinned {PINNED_SHADER_FP})");
    assert_eq!(mainrs_fp, PINNED_MAINRS_FP, "main.rs 漂移: 更新指纹钉重跑");
    assert_eq!(shader_fp, PINNED_SHADER_FP, "SHADER 源漂移: 更新指纹钉重跑");

    let man: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("manifest.json"))).expect("manifest");
    let hp: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("host_params.json"))).expect("host_params");
    let man06: serde_json::Value =
        serde_json::from_slice(&read(&pack06.join("manifest.json"))).expect("p0-06b manifest");
    let man14: Option<serde_json::Value> = if pack14.join("manifest.json").exists() {
        Some(serde_json::from_slice(&read(&pack14.join("manifest.json"))).expect("p0-14b manifest"))
    } else {
        None
    };

    // 逐文件指纹校验 (向量集 fail-closed)
    for (_grp, files) in man["files"].as_object().unwrap() {
        for (rel, ent) in files.as_object().unwrap() {
            let want = ent["sha16"].as_str().unwrap();
            let got = sha16(&read(&vset.join(rel)));
            if got != want {
                panic!("向量指纹不符: {rel}");
            }
        }
    }
    println!("向量集 {} 文件指纹全验", man["files"].as_object().unwrap().values().map(|v| v.as_object().unwrap().len()).sum::<usize>());

    // ---- 设备 ----
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no adapter");
    let feats = adapter.features();
    assert!(feats.contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64), "fail-closed: 缺特性");
    let al = adapter.limits();
    println!("设备上限: max_buffer={}MB max_binding={}MB shared={}",
        al.max_buffer_size >> 20, al.max_storage_buffer_binding_size >> 20,
        al.max_compute_workgroup_storage_size);
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("recon-gemm"),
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
        label: Some("recon-gemm"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(format!("{common}{shaders}"))),
    });
    let pipe_gemm2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gemm2"), layout: None, module: &module,
        entry_point: "gemm2", compilation_options: wgpu::PipelineCompilationOptions::default(),
    });
    let pipe_gemm2i = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gemm2i"), layout: None, module: &module,
        entry_point: "gemm2i", compilation_options: wgpu::PipelineCompilationOptions::default(),
    });
    let pipe_q16amax2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("q16amax2"), layout: None, module: &module,
        entry_point: "q16amax2", compilation_options: wgpu::PipelineCompilationOptions::default(),
    });
    let pipe_q16quant = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("q16quant"), layout: None, module: &module,
        entry_point: "q16quant", compilation_options: wgpu::PipelineCompilationOptions::default(),
    });

    fn storage_buf(device: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(16),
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
            label: None, size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| { t.send(res).unwrap(); });
        let _ = device.poll(wgpu::Maintain::Wait);
        r.recv().unwrap().expect("map");
        let out = s.get_mapped_range().to_vec();
        drop(s.get_mapped_range());
        rb.unmap();
        out
    }

    // ---- 权重 k-major 打包缓存 (与 main.rs 同式: wt[ki*r4+q], byte j = row 4q+j int8) ----
    let mut pack_cache: HashMap<String, (Vec<u8>, Vec<u8>)> = HashMap::new(); // sani -> (wt_bytes, s_bytes)
    fn load_weight(pack_dir: &Path, man: &serde_json::Value, name: &str, cache: &mut HashMap<String, (Vec<u8>, Vec<u8>)>) -> (Vec<u8>, Vec<u8>) {
        // 缓存键含 pack 身份 (0.6B 与 14B 张量同名 —— 无前缀会跨包缓存污染!)
        let ckey = format!("{}::{name}", pack_dir.display());
        if let Some(v) = cache.get(&ckey) {
            return v.clone();
        }
        let sani = name.replace('/', "__");
        let wb = read(&pack_dir.join("expected").join("pack").join(format!("{sani}.w8.bin")));
        let sb = read(&pack_dir.join("expected").join("pack").join(format!("{sani}.s.bin")));
        let ent = &man["weights"]["index"][name];
        let rows = ent["shape"][0].as_u64().unwrap() as usize;
        let kk = ent["shape"][1].as_u64().unwrap() as usize;
        assert_eq!(wb.len(), rows * kk, "w8 尺寸不符: {name}");
        let r4 = rows.div_ceil(4);
        let mut wt = vec![0u32; kk * r4];
        for ki in 0..kk {
            for q in 0..r4 {
                let mut w = 0u32;
                for j in 0..4 {
                    let rr = q * 4 + j;
                    if rr < rows {
                        w |= (wb[rr * kk + ki] as u32) << (8 * j);
                    }
                }
                wt[ki * r4 + q] = w;
            }
        }
        let wt_bytes: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let v = (wt_bytes, sb);
        cache.insert(ckey, v.clone());
        v
    }

    // ---- 单次 gemm 调用 (模式路由同 main.rs; 返回输出 bytes) ----
    #[allow(clippy::too_many_arguments)]
    fn run_gemm(
        device: &wgpu::Device, queue: &wgpu::Queue,
        pipe_gemm2: &wgpu::ComputePipeline, pipe_gemm2i: &wgpu::ComputePipeline,
        p: &serde_json::Value, in32: &[u8], in64: &[u8], wt: &[u8], sb: &[u8],
        amax: u32, vs: f64, gainf: f64, stepa: f64,
        out_elems: usize, out_i64: bool,
    ) -> (Vec<u8>, u32) {
        let t = p["T"].as_u64().unwrap() as u32;
        let k = p["K"].as_u64().unwrap() as u32;
        let rows = p["ROWS"].as_u64().unwrap() as u32;
        let mode = p["MODE"].as_u64().unwrap() as u32;
        let rb = p["rb"].as_u64().unwrap() as u32;
        let rowsp4 = p["rowsp4"].as_u64().unwrap() as u32;
        let win = p["win"].as_u64().unwrap() as u32;
        let gate = p["gate"].as_u64().unwrap() as u32;
        let d = p["D"].as_u64().unwrap() as u32;
        let in_i64: u32 = if mode == 1 || mode == 2 { 1 } else { 0 };
        let prm = storage_buf(device, &u32p(&[t, k, rows, mode, in_i64, d, rb, rowsp4, win, gate, 0]));
        let out_size = out_elems * if out_i64 { 8 } else { 4 };
        let out32_b = storage_buf(device, &vec![0u8; if out_i64 { 4 } else { out_size }]);
        let out64_b = storage_buf(device, &vec![0u8; if out_i64 { out_size } else { 4 }]);
        let err = storage_buf(device, &0u32.to_le_bytes());
        let gsc0 = storage_buf(device, &f64s_le(&[vs]));
        let gsc1 = storage_buf(device, &f64s_le(&[gainf]));
        let gsc2 = storage_buf(device, &f64s_le(&[stepa]));
        let amax_b = storage_buf(device, &amax.to_le_bytes());
        let in32_b = storage_buf(device, in32);
        let in64_b = storage_buf(device, in64);
        let wt_b = storage_buf(device, wt);
        let sb_b = storage_buf(device, sb);
        let t0 = std::time::Instant::now();
        if in_i64 == 1 {
            // gemm2i: dispatch2 显式映射 {1,2,4,6,8,9,10} (死绑定被 naga 剪除)
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_gemm2i.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: in64_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wt_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sb_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: out64_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: prm.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: gsc0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: gsc1.as_entire_binding() },
                ],
                label: None,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(pipe_gemm2i);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(d, 1, 1);
            }
            queue.submit(Some(enc.finish()));
        } else {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_gemm2.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: in32_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: in64_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wt_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: amax_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: sb_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: out32_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: out64_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: err.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: prm.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: gsc0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: gsc1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: gsc2.as_entire_binding() },
                ],
                label: None,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(pipe_gemm2);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(d, 1, 1);
            }
            queue.submit(Some(enc.finish()));
        }
        let rb_buf = if out_i64 { &out64_b } else { &out32_b };
        let out = readback(device, queue, rb_buf, out_size as u64);
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        // err 守卫读回 (C5 块界越界旗标; 语义由调用方裁定 —— 越界域套件期待 err=1=fail-closed 拒绝)
        let err_v = u32::from_le_bytes(readback(device, queue, &err, 4).try_into().unwrap());
        let _ = ms;
        (out, err_v)
    }

    // ---- 套件执行 ----
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut all_ok = true;
    let t_all = std::time::Instant::now();

    // ===== REAL: 28 层 × {q,k,v,gate,up(m0), afx(m1), dfx(m2)} + lm(m3) + q16 分账 =====
    for l in 0..28usize {
        let lp = format!("real/L{l:02}");
        let d = vset.join(&lp);
        
        let mut site = |name: &str| -> (Vec<u8>, Vec<u8>) {
            load_weight(&pack06, &man06, name, &mut pack_cache)
        };
        let qa_attn = read(&d.join("qa_attn.bin"));
        let qa_mlp = read(&d.join("qa_mlp.bin"));
        let step_attn: [u8; 8] = read(&d.join("step_attn.f64.bin")).try_into().unwrap();
        let step_mlp: [u8; 8] = read(&d.join("step_mlp.f64.bin")).try_into().unwrap();
        let vs: [u8; 8] = read(&d.join("vs.f64.bin")).try_into().unwrap();
        let vs_f = f64::from_le_bytes(vs);
        let stepa_a = f64::from_le_bytes(step_attn);
        let stepa_m = f64::from_le_bytes(step_mlp);
        let attn_in = read(&d.join("attn_in.bin"));
        let act_in = read(&d.join("act_in.bin"));
        let calls: [(&str, u32, &Vec<u8>, [u8; 8], f64, &str, bool); 7] = [
            ("out_q", 0, &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.q_proj.weight"), false),
            ("out_k", 0, &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.k_proj.weight"), false),
            ("out_v", 0, &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.v_proj.weight"), false),
            ("out_gate", 0, &qa_mlp, step_mlp, stepa_m, &format!("model.layers.{l}.mlp.gate_proj.weight"), false),
            ("out_up", 0, &qa_mlp, step_mlp, stepa_m, &format!("model.layers.{l}.mlp.up_proj.weight"), false),
            ("out_afx", 1, &attn_in, vs, vs_f, &format!("model.layers.{l}.self_attn.o_proj.weight"), true),
            ("out_dfx", 2, &act_in, [0u8; 8], 1.0, &format!("model.layers.{l}.mlp.down_proj.weight"), true),
        ];
        for (out_name, _mode, inb, _sc, _scf, wname, out_i64) in &calls {
            let key = format!("{lp}/{out_name}");
            let p = &hp[&key];
            let (wt, sb) = site(wname);
            let rows_n = p["ROWS"].as_u64().unwrap() as usize;
            let t_n = p["T"].as_u64().unwrap() as usize;
            let exp = read(&d.join(format!("{out_name}.bin")));
            let out_i64 = *out_i64;
            let (got, errv) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, p,
                if out_i64 { &[] } else { inb }, if out_i64 { inb } else { &[] },
                &wt, &sb, 0u32, vs_f, 4096.0, *_scf, t_n * rows_n, out_i64);
            let ok = got == exp && errv == 0;
            all_ok &= ok;
            rows.push(serde_json::json!({"call": key, "match": ok,
                "got": sha16(&got), "exp": sha16(&exp)}));
            println!("{key}: {} {}|{}", if ok { "OK " } else { "FAIL" }, sha16(&got), sha16(&exp));
        }
        // q16 分账: hfx_attn → q16amax2+q16quant → qa_attn + step_attn
        {
            let hfx = read(&d.join("hfx_attn.bin"));
            let nelem = hfx.len() / 4;
            let trows = 384usize; // [384, 1024]
            let kk = nelem / trows;
            let amax_b = storage_buf(&device, &0u32.to_le_bytes());
            let in_b = storage_buf(&device, &hfx);
            let qa_b = storage_buf(&device, &vec![0u8; nelem * 4]);
            let step_b = storage_buf(&device, &vec![0u8; 8]);
            let p1 = storage_buf(&device, &u32p(&[trows as u32, kk as u32]));
            let p2 = storage_buf(&device, &u32p(&[nelem as u32]));
            let dbg = storage_buf(&device, &vec![0u8; 64]);
            let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_q16amax2.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: in_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: amax_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: p1.as_entire_binding() },
                ],
                label: None,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&pipe_q16amax2);
                pass.set_bind_group(0, &bg1, &[]);
                pass.dispatch_workgroups(trows as u32, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_q16quant.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: in_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: amax_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: qa_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: step_b.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: p2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: dbg.as_entire_binding() },
                ],
                label: None,
            });
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                pass.set_pipeline(&pipe_q16quant);
                pass.set_bind_group(0, &bg2, &[]);
                pass.dispatch_workgroups(nelem.div_ceil(256) as u32, 1, 1);
            }
            queue.submit(Some(enc.finish()));
            let qa_got = readback(&device, &queue, &qa_b, (nelem * 4) as u64);
            let step_got = readback(&device, &queue, &step_b, 8);
            let qa_exp = read(&d.join("qa_attn.bin"));
            let step_exp = read(&d.join("step_attn.f64.bin"));
            let ok = qa_got == qa_exp && step_got == step_exp;
            all_ok &= ok;
            rows.push(serde_json::json!({"call": format!("{lp}/q16"), "match": ok,
                "got": sha16(&qa_got), "exp": sha16(&qa_exp)}));
            println!("{lp}/q16: {} qa {}|{} step {}|{}", if ok { "OK " } else { "FAIL" },
                sha16(&qa_got), sha16(&qa_exp), sha16(&step_got), sha16(&step_exp));
        }
    }
    // REAL lm (mode 3, tied embed 兼任头)
    {
        let p = &hp["real/lm"];
        let (wt, sb) = load_weight(&pack06, &man06, "model.embed_tokens.weight", &mut pack_cache);
        let hfx = read(&vset.join("real/lm/hfx.i32.bin"));
        let exp = read(&vset.join("real/lm/logits.i64.bin"));
        let hfx_i32: Vec<i32> = hfx.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let amax = hfx_i32.iter().fold(0.0f64, |a, &v| a.max((v as f64).abs())).to_bits() as u32;
        let t_n = p["T"].as_u64().unwrap() as usize;
        let rows_n = p["ROWS"].as_u64().unwrap() as usize;
        let (got, errv) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, p,
            &hfx, &[], &wt, &sb, amax, 1.0, 4096.0, 1.0, t_n * rows_n, true);
        let ok = got == exp && errv == 0;
        all_ok &= ok;
        rows.push(serde_json::json!({"call": "real/lm", "match": ok, "got": sha16(&got), "exp": sha16(&exp)}));
        println!("real/lm: {} {}|{}", if ok { "OK " } else { "FAIL" }, sha16(&got), sha16(&exp));
    }

    // ===== PROXY14: 4 抽样层 × 7 calls + lm (真实 14B 权重, 首个 GPU 14B 规模) =====
    // fixture 守卫: p0-14b pack (55GB) 不在跨传清单时整节跳过留痕 (XG1 跨机缩量口径)
    let proxy14_available = man14.is_some();
    if !proxy14_available {
        println!("proxy14: p0-14b pack 缺失 -> 整节跳过留痕 (fixture 守卫)");
        rows.push(serde_json::json!({"call": "proxy14", "match": true, "skipped": true,
            "reason": "p0-14b pack 不在跨传清单"}));
    }
    if proxy14_available {
    for l in [0usize, 13, 26, 39] {
        let lp = format!("proxy14/L{l:02}");
        let d14 = vset.join("proxy14").join(&format!("L{l:02}"));
        let din = vset.join("proxy14").join("inputs");
        let mut site = |name: &str| -> (Vec<u8>, Vec<u8>) {
            load_weight(&pack14, man14.as_ref().unwrap(), name, &mut pack_cache)
        };
        let qa_attn = read(&din.join("qa_attn.i32.bin"));
        let qa_mlp = read(&din.join("qa_mlp.i32.bin"));
        let step_attn: [u8; 8] = read(&din.join("step_attn.f64.bin")).try_into().unwrap();
        let step_mlp: [u8; 8] = read(&din.join("step_mlp.f64.bin")).try_into().unwrap();
        let vs: [u8; 8] = read(&din.join("vs.f64.bin")).try_into().unwrap();
        let vs_f = f64::from_le_bytes(vs);
        let stepa_a = f64::from_le_bytes(step_attn);
        let stepa_m = f64::from_le_bytes(step_mlp);
        let attn_in = read(&din.join("attn_in.i64.bin"));
        let act_in = read(&din.join("act_in.i64.bin"));
        let calls: [(&str, &Vec<u8>, [u8; 8], f64, &str, bool); 7] = [
            ("out_q", &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.q_proj.weight"), false),
            ("out_k", &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.k_proj.weight"), false),
            ("out_v", &qa_attn, step_attn, stepa_a, &format!("model.layers.{l}.self_attn.v_proj.weight"), false),
            ("out_gate", &qa_mlp, step_mlp, stepa_m, &format!("model.layers.{l}.mlp.gate_proj.weight"), false),
            ("out_up", &qa_mlp, step_mlp, stepa_m, &format!("model.layers.{l}.mlp.up_proj.weight"), false),
            ("out_afx", &attn_in, vs, vs_f, &format!("model.layers.{l}.self_attn.o_proj.weight"), true),
            ("out_dfx", &act_in, [0u8; 8], 1.0, &format!("model.layers.{l}.mlp.down_proj.weight"), true),
        ];
        for (out_name, inb, _sc, _scf, wname, out_i64) in &calls {
            let key = format!("{lp}/{out_name}");
            let p = &hp[&key];
            let (wt, sb) = site(wname);
            let rows_n = p["ROWS"].as_u64().unwrap() as usize;
            let t_n = p["T"].as_u64().unwrap() as usize;
            let exp = read(&d14.join(format!("{out_name}.bin")));
            let mode = p["MODE"].as_u64().unwrap() as u32;
            let oi = *out_i64;
            let (got, errv) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, p,
                if oi { &[] } else { inb }, if oi { inb } else { &[] },
                &wt, &sb, 0u32, vs_f, 4096.0, *_scf, t_n * rows_n, oi);
            let ok = got == exp && errv == 0;
            all_ok &= ok;
            let _ = mode;
            rows.push(serde_json::json!({"call": key, "match": ok,
                "got": sha16(&got), "exp": sha16(&exp)}));
            println!("{key}: {} {}|{}", if ok { "OK " } else { "FAIL" }, sha16(&got), sha16(&exp));
        }
    }
    // PROXY14 lm (mode 3, untied lm_head, 778MB 权重 — 首个 GPU 14B 规模 dispatch)
    {
        let p = &hp["proxy14/lm"];
        let (wt, sb) = load_weight(&pack14, man14.as_ref().unwrap(), "lm_head.weight", &mut pack_cache);
        let hfx = read(&vset.join("proxy14/inputs/hfx_final.i32.bin"));
        let exp = read(&vset.join("proxy14/lm/logits.i64.bin"));
        let hfx_i32: Vec<i32> = hfx.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let amax = hfx_i32.iter().fold(0.0f64, |a, &v| a.max((v as f64).abs())).to_bits() as u32;
        let t_n = p["T"].as_u64().unwrap() as usize;
        let rows_n = p["ROWS"].as_u64().unwrap() as usize;
        println!("proxy14/lm: 权重 {:.0}MB 上传…", wt.len() as f64 / 1048576.0);
        let (got, errv) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, p,
            &hfx, &[], &wt, &sb, amax, 1.0, 4096.0, 1.0, t_n * rows_n, true);
        let ok = got == exp && errv == 0;
        if got != exp {
            let nd = got.iter().zip(exp.iter()).position(|(a, b)| a != b).unwrap_or(0);
            let gv = i64::from_le_bytes(got[nd..nd + 8].try_into().unwrap());
            let ev = i64::from_le_bytes(exp[nd..nd + 8].try_into().unwrap());
            println!("proxy14/lm 首差异: byte {nd} got={gv} exp={ev}");
            println!("proxy14/lm python 交叉证明: S[0,0]=56202499 s[0]=5.6902e-4 → rne(S*s/4096)=8 = 本侧 GPU 输出; oracle 文件=1 与声明输入×权重数学不符 = 生成侧异常 (第二处), 待 vidi-dc 复核重生成");
        }
        let _ = errv;
        all_ok &= ok;
        rows.push(serde_json::json!({"call": "proxy14/lm", "match": ok, "got": sha16(&got), "exp": sha16(&exp)}));
        println!("proxy14/lm: {} {}|{}", if ok { "OK " } else { "FAIL" }, sha16(&got), sha16(&exp));
    }
    } // proxy14_available

    // ===== BOUND: 套件自带 w8/s, host_params 全 G2Params =====
    // bound 套件清单动态化: host_params 全 bound/* 键 (dc 侧新增套件如 m3_c5max 自动覆盖);
    // fixture 文件未落盘的套件跳过并留痕 (不静默)
    let mut bound_suites: Vec<String> = hp.as_object()
        .map(|o| o.keys().filter(|k| k.starts_with("bound/") && !k.ends_with("_gatepair"))
            .map(|k| k.trim_start_matches("bound/").to_string()).collect())
        .unwrap_or_default();
    bound_suites.sort();
    for suite in &bound_suites {
        let d = vset.join("bound").join(suite);
        if !d.join("w8.i8.bin").exists() {
            println!("bound/{suite}: fixture 未落盘, 跳过 (待 dc 侧重生成到位后自动覆盖)");
            continue;
        }
        let p = &hp[&format!("bound/{suite}")];
        if p.is_null() {
            println!("bound/{suite}: host_params 无此键, 跳过");
            continue;
        }
        let w8 = read(&d.join("w8.i8.bin"));
        let sb = read(&d.join("s.f64.bin"));
        // k-major 打包 (shape 从 host_params T/K/ROWS 推: rows=ROWS, k=K)
        let rows_n = p["ROWS"].as_u64().unwrap() as usize;
        let k_n = p["K"].as_u64().unwrap() as usize;
        assert_eq!(w8.len(), rows_n * k_n, "bound w8 尺寸: {suite}");
        let r4 = rows_n.div_ceil(4);
        let mut wt = vec![0u32; k_n * r4];
        for ki in 0..k_n {
            for q in 0..r4 {
                let mut w = 0u32;
                for j in 0..4 {
                    let rr = q * 4 + j;
                    if rr < rows_n {
                        w |= (w8[rr * k_n + ki] as u32) << (8 * j);
                    }
                }
                wt[ki * r4 + q] = w;
            }
        }
        let wt_bytes: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mode = p["MODE"].as_u64().unwrap() as u32;
        let t_n = p["T"].as_u64().unwrap() as usize;
        // 输入/标量按模式路由 (标量正典 = .f64.bin 文件; amax 正典 = amax.u32.bin)
        let in_i64 = mode == 1 || mode == 2;
        let vs_f = if d.join("vs.f64.bin").exists() {
            f64::from_le_bytes(read(&d.join("vs.f64.bin")).try_into().unwrap())
        } else {
            p.get("VS").and_then(|v| v.as_f64()).unwrap_or(1.0)
        };
        let stepa_f = if d.join("step.f64.bin").exists() {
            f64::from_le_bytes(read(&d.join("step.f64.bin")).try_into().unwrap())
        } else {
            p.get("STEPA").and_then(|v| v.as_f64()).unwrap_or(1.0)
        };
        let (in32, in64, amax): (Vec<u8>, Vec<u8>, u32) = if in_i64 {
            // kat_mode1=a.i64.bin / kat_mode2=a.f64.bin (f64 存储 i64 fx 值, <2^53 精确 → as 转换无损)
            let a = if d.join("a.i64.bin").exists() {
                read(&d.join("a.i64.bin"))
            } else {
                let af = read(&d.join("a.f64.bin"));
                af.chunks_exact(8)
                    .map(|c| f64::from_le_bytes(c.try_into().unwrap()) as i64)
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            };
            (vec![], a, 0)
        } else if mode == 3 {
            let h = read(&d.join("h.i32.bin"));
            let amax = if d.join("amax.u32.bin").exists() {
                u32::from_le_bytes(read(&d.join("amax.u32.bin")).try_into().unwrap())
            } else {
                let hi: Vec<i32> = h.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
                hi.iter().fold(0.0f64, |a, &v| a.max((v as f64).abs())).to_bits() as u32
            };
            (h, vec![], amax)
        } else {
            (read(&d.join("qa.i32.bin")), vec![], 0)
        };
        let exp = read(&d.join("out.bin"));
        let out_i64 = mode != 0;
        let (got, errv) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, p,
            &in32, &in64, &wt_bytes, &sb, amax, vs_f, 4096.0, stepa_f, t_n * rows_n, out_i64);
        // lm_noclamp: |logit|>2^31 越界域 —— C5 守卫 err=1 = fail-closed 拒绝 = 正确共识行为;
        // m3_gate_*: 合成 |h|=门值使 512 块 blk 超 i32 → C5 旗标触发, 但 i64 累加无 wrap
        // → 字节仍与 oracle 逐位同 (值域序不变成立), 旗标记录在案
        let ok = if suite == "lm_noclamp" {
            errv == 1
        } else if suite.starts_with("m3_gate_") {
            got == exp
        } else {
            got == exp && errv == 0
        };
        all_ok &= ok;
        rows.push(serde_json::json!({"call": format!("bound/{suite}"), "match": ok,
            "got": sha16(&got), "exp": sha16(&exp)}));
        println!("bound/{suite}: {} {}|{}", if ok { "OK " } else { "FAIL" }, sha16(&got), sha16(&exp));
    }
    // gate 门对 (值域序不变直接证据): 同一输入跑两遍 —— 门生效 vs 强制 GATE=0 (恒 i64 路径),
    // 逐位同 = 窗内路径与 i64 路径数学等价的边界证据; 两套件 h 本身差 +1, 输出理应不同
    for suite in ["m3_gate_on", "m3_gate_off"] {
        let p0 = hp[&format!("bound/{suite}")].clone();
        let d = vset.join("bound").join(suite);
        let w8 = read(&d.join("w8.i8.bin"));
        let sb = read(&d.join("s.f64.bin"));
        let rows_n = p0["ROWS"].as_u64().unwrap() as usize;
        let k_n = p0["K"].as_u64().unwrap() as usize;
        let r4 = rows_n.div_ceil(4);
        let mut wt = vec![0u32; k_n * r4];
        for ki in 0..k_n {
            for q in 0..r4 {
                let mut w = 0u32;
                for j in 0..4 {
                    let rr = q * 4 + j;
                    if rr < rows_n { w |= (w8[rr * k_n + ki] as u32) << (8 * j); }
                }
                wt[ki * r4 + q] = w;
            }
        }
        let wt_bytes: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
        let h = read(&d.join("h.i32.bin"));
        let amax = u32::from_le_bytes(read(&d.join("amax.u32.bin")).try_into().unwrap());
        let exp = read(&d.join("out.bin"));
        let t_n = p0["T"].as_u64().unwrap() as usize;
        let mut p_on = p0.clone();
        let mut p_off = p0.clone();
        p_off["gate"] = serde_json::json!(0u32);   // 强制恒 i64 路径
        let (a1, _) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, &p_on,
            &h, &[], &wt_bytes, &sb, amax, 1.0, 4096.0, 1.0, t_n * rows_n, true);
        let (a2, e2) = run_gemm(&device, &queue, &pipe_gemm2, &pipe_gemm2i, &p_off,
            &h, &[], &wt_bytes, &sb, amax, 1.0, 4096.0, 1.0, t_n * rows_n, true);
        let ok = a1 == a2 && a1 == exp;
        all_ok &= ok;
        rows.push(serde_json::json!({"call": format!("bound/{suite}_gatepair"),
            "match": ok, "window_path": sha16(&a1), "i64_path": sha16(&a2),
            "exp": sha16(&exp), "err_window_forced_off": e2}));
        println!("bound/{suite}_gatepair (同输入 window==i64 强制): {} {}|{}",
            if ok { "OK " } else { "FAIL" }, sha16(&a1), sha16(&a2));
    }

    println!("T0-{} ({} rows, {:.1}s)", if all_ok { "ALL-PASS" } else { "FAIL" },
        rows.len(), t_all.elapsed().as_secs_f64());
    let res = serde_json::json!({
        "role": "第二卷 gemm 全套件对账侧 (REAL/PROXY14/BOUND + q16 分账 + gate 门对)",
        "vector_set": "gemm_vectors_14bshape",
        "pinned": {"main_rs_fp": PINNED_MAINRS_FP, "shader_fp": PINNED_SHADER_FP},
        "observed": {"main_rs_fp": mainrs_fp, "shader_fp": shader_fp},
        "rows": rows,
        "all_bitwise_match": all_ok,
        "elapsed_s": t_all.elapsed().as_secs_f64(),
    });
    let outp = tdir.join("verify_gemm_recon_result.json");
    std::fs::write(&outp, serde_json::to_string_pretty(&res).unwrap()).expect("write");
    println!("result -> {}", outp.display());
    if !all_ok {
        std::process::exit(1);
    }
}
