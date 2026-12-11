//! gemm full-suite reconciliation side, 8B volume (PROXY8 + q16 accounting + KAT) — isomorphic to recon_gemm.rs (2026-11-15)
//! =========================================================================
//! D12 amendment §6 #4. Object under reconciliation = production kernel bytes (COMMON/SHADERS extracted
//! from main.rs at runtime, dual-fingerprint assertions = `00fa130e307ffdef` / `34a664a257aecaac`, the same
//! pin as the 14B recon — direct evidence the **kernel stack is untouched**; any kernel change fails closed on both sides).
//! Vector set: internal engineering archive gemm_vectors_8bshape/ (vidi-dc 8B volume PROXY8, 2026-11-15).
//! Weight source: in-volume proxy8/pack/ (generator-side oracle WQ same-source row-wise quantization,
//! per-file sha16 chain of custody; k-major packed on this side, main.rs scheme; 29 tensors incl. lm_head 151,936 rows).
//! Suites: proxy8 4 sampled layers {0,12,24,35} × 7 calls (covering q/k/v ROWS=4096|1024 /
//! o K=4096 / gate/up ROWS=12288 / down K=12288 full-shape matrices; **REP=4 GQA geometry enters the
//! gemm side for the first time**) + q16 accounting (hfx_attn→q16amax2+q16quant, [384,4096]) + proxy8/lm
//! (mode 3, untied, 151,936 rows) + bound/kat_* hand-computed KATs (discovered dynamically from host_params).
//! Run: cargo run --release --bin recon_gemm_8b
//! Output: verify_gemm_recon_8b_result.json (output dir = VIDI_VECTOR_ROOT or the vector-set directory)
//!
//! Vector-set location: env var VIDI_VECTOR_ROOT or the first CLI argument; default = this repo's vectors/.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const PINNED_SHADER_FP: &str = "5d0c044d491e295a";
const PINNED_MAINRS_FP: &str = "daaa86810765edd7"; // main.rs baseline re-pinned after the C5 overflow-flag readback + embed bounds pass

/// Resolve the vector-set root: CLI argument > VIDI_VECTOR_ROOT > this repo's vectors/.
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
    h.finalize()[..8]
        .iter()
        .map(|x| format!("{x:02x}"))
        .collect()
}

fn read(p: &Path) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: read {}: {e}", p.display()); std::process::exit(1); })
}

fn extract_literal(src: &str, anchor: &str) -> String {
    let i = src
        .find(anchor)
        .unwrap_or_else(|| { eprintln!("recon_gemm_8b: anchor not found: {anchor}"); std::process::exit(1); })
        + anchor.len();
    let j = src[i..].find("\"#;").unwrap_or_else(|| { eprintln!("recon_gemm_8b: terminator not found"); std::process::exit(1); }) + i;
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
    let vset = tdir.join("gemm_vectors_8bshape");
    let pack8 = vset.join("proxy8").join("pack");

    // ---- 0. Production kernel byte anchoring (same pin as the 14B recon) ----
    let src_bytes = read(&mainrs);
    let mainrs_fp = sha16(&src_bytes);
    let src = String::from_utf8(src_bytes.clone()).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: utf8: {e}"); std::process::exit(1); });
    let common = extract_literal(&src, "const COMMON: &str = r#\"");
    let shaders = extract_literal(&src, "const SHADERS: &str = r#\"");
    let shader_fp = sha16(format!("{common}{shaders}").as_bytes());
    println!("main.rs fp = {mainrs_fp} (pinned {PINNED_MAINRS_FP})");
    println!("shader  fp = {shader_fp} (pinned {PINNED_SHADER_FP})");
    assert_eq!(
        mainrs_fp, PINNED_MAINRS_FP,
        "main.rs drifted: update the fingerprint pin and re-run"
    );
    assert_eq!(
        shader_fp, PINNED_SHADER_FP,
        "SHADER source drifted: update the fingerprint pin and re-run"
    );

    let man: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("manifest.json"))).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: manifest: {e}"); std::process::exit(1); });
    let hp: serde_json::Value =
        serde_json::from_slice(&read(&vset.join("host_params.json"))).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: host_params: {e}"); std::process::exit(1); });

    // Per-file fingerprint checks (fail-closed vector set)
    for (_grp, files) in man["files"].as_object().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: files: missing or wrong type"); std::process::exit(1); }) {
        for (rel, ent) in files.as_object().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: files: missing or wrong type"); std::process::exit(1); }) {
            let want = ent["sha16"].as_str().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: sha16: missing or wrong type"); std::process::exit(1); });
            let got = sha16(&read(&vset.join(rel)));
            if got != want {
                { eprintln!("recon_gemm_8b: vector fingerprint mismatch: {rel}"); std::process::exit(1); };
            }
        }
    }
    println!(
        "vector set: all {} file fingerprints verified",
        man["files"]
            .as_object()
            .unwrap_or_else(|| {
                    eprintln!("recon_gemm_8b: json: files: missing or wrong type"); std::process::exit(1);
                })
            .values()
            .map(|v| v.as_object().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: files: missing or wrong type"); std::process::exit(1); }).len())
            .sum::<usize>()
    );

    // ---- Device ----
    // 34zP16 (wgpu 30): headless InstanceDescriptor (Default removed at v28)
    // and the DX12 shader compiler pinned to Fxc - same shader codegen as
    // the 0.20 era; Auto would introduce a DXC/FXC fallback face (dispatch
    // ruling 2026-12-03: bit-exactness variable held fixed).
    let mut instance_desc = wgpu::InstanceDescriptor::new_without_display_handle();
    instance_desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
    let instance = wgpu::Instance::new(instance_desc); // 34zP16: wgpu 30 takes InstanceDescriptor by value
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false, // 34zP16: real adapter limits (0.20 behavior), no bucketing
    }))
    .unwrap_or_else(|e| {
            eprintln!("recon_gemm_8b: no adapter: {e}"); std::process::exit(1);
        });
    let feats = adapter.features();
    assert!(
        feats.contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64),
        "fail-closed: missing features"
    );
    let al = adapter.limits();
    println!(
        "device limits: max_buffer={}MB max_binding={}MB shared={}",
        al.max_buffer_size >> 20,
        al.max_storage_buffer_binding_size >> 20,
        al.max_compute_workgroup_storage_size
    );
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("recon-gemm-8b"),
            required_features: wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64,
            required_limits: wgpu::Limits {
                max_buffer_size: al.max_buffer_size,
                max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
                max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
                ..Default::default()
            },
        
            ..Default::default() // 34zP16: experimental_features/memory_hints/trace at wgpu 30 defaults
        }
    ))
    .unwrap_or_else(|e| {
            eprintln!("recon_gemm_8b: request_device: {e}"); std::process::exit(1);
        });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("recon-gemm-8b"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(format!("{common}{shaders}"))),
    });
    let pipe_gemm2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gemm2"),
        layout: None,
        module: &module,
        entry_point: Some("gemm2"), // 34zP16: Option<&str> at wgpu 23+
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None, // 34zP16: wgpu 22+ pipeline cache field
    });
    let pipe_gemm2i = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("gemm2i"),
        layout: None,
        module: &module,
        entry_point: Some("gemm2i"), // 34zP16: Option<&str> at wgpu 23+
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None, // 34zP16: wgpu 22+ pipeline cache field
    });
    let pipe_q16amax2 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("q16amax2"),
        layout: None,
        module: &module,
        entry_point: Some("q16amax2"), // 34zP16: Option<&str> at wgpu 23+
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None, // 34zP16: wgpu 22+ pipeline cache field
    });
    let pipe_q16quant = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("q16quant"),
        layout: None,
        module: &module,
        entry_point: Some("q16quant"), // 34zP16: Option<&str> at wgpu 23+
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None, // 34zP16: wgpu 22+ pipeline cache field
    });

    fn storage_buf(device: &wgpu::Device, bytes: &[u8]) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        if !bytes.is_empty() {
            b.slice(0..bytes.len() as u64).get_mapped_range_mut().expect("buffer map").copy_from_slice(bytes); // 34zP16: wgpu 29+ write views are WriteOnly - map the sub-range instead
        }
        b.unmap();
        b
    }
    fn readback(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        b: &wgpu::Buffer,
        size: u64,
    ) -> Vec<u8> {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| {
            t.send(res).unwrap();
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        r.recv().unwrap().unwrap_or_else(|e| { eprintln!("recon_gemm_8b: map: {e}"); std::process::exit(1); });
        let out = s.get_mapped_range().expect("buffer map").to_vec();
        drop(s.get_mapped_range().expect("buffer map"));
        rb.unmap();
        out
    }

    // ---- Weight k-major packing cache (same scheme as main.rs: wt[ki*r4+q], byte j = row 4q+j int8) ----
    let mut pack_cache: HashMap<String, (Vec<u8>, Vec<u8>)> = HashMap::new();
    fn load_weight8(
        pack_dir: &Path,
        man: &serde_json::Value,
        name: &str,
        cache: &mut HashMap<String, (Vec<u8>, Vec<u8>)>,
    ) -> (Vec<u8>, Vec<u8>) {
        if let Some(v) = cache.get(name) {
            return v.clone();
        }
        let sani = name.replace('/', "__");
        let wb = read(&pack_dir.join(format!("{sani}.w8.bin")));
        let sb = read(&pack_dir.join(format!("{sani}.s.bin")));
        let ent = &man["weights"]["index"][name];
        let rows = ent["shape"][0].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: shape: missing or wrong type"); std::process::exit(1); }) as usize;
        let kk = ent["shape"][1].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: shape: missing or wrong type"); std::process::exit(1); }) as usize;
        assert_eq!(wb.len(), rows * kk, "w8 size mismatch: {name}");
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
        cache.insert(name.to_string(), v.clone());
        v
    }

    // ---- Single gemm invocation (mode routing same as main.rs) ----
    #[allow(clippy::too_many_arguments)]
    fn run_gemm(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipe_gemm2: &wgpu::ComputePipeline,
        pipe_gemm2i: &wgpu::ComputePipeline,
        p: &serde_json::Value,
        in32: &[u8],
        in64: &[u8],
        wt: &[u8],
        sb: &[u8],
        amax: u32,
        vs: f64,
        gainf: f64,
        stepa: f64,
        out_elems: usize,
        out_i64: bool,
    ) -> (Vec<u8>, u32) {
        let t = p["T"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: T: missing or wrong type"); std::process::exit(1); }) as u32;
        let k = p["K"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: K: missing or wrong type"); std::process::exit(1); }) as u32;
        let rows = p["ROWS"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: ROWS: missing or wrong type"); std::process::exit(1); }) as u32;
        let mode = p["MODE"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: MODE: missing or wrong type"); std::process::exit(1); }) as u32;
        let rb = p["rb"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: rb: missing or wrong type"); std::process::exit(1); }) as u32;
        let rowsp4 = p["rowsp4"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: rowsp4: missing or wrong type"); std::process::exit(1); }) as u32;
        let win = p["win"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: win: missing or wrong type"); std::process::exit(1); }) as u32;
        let gate = p["gate"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: gate: missing or wrong type"); std::process::exit(1); }) as u32;
        let d = p["D"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: D: missing or wrong type"); std::process::exit(1); }) as u32;
        let in_i64: u32 = if mode == 1 || mode == 2 { 1 } else { 0 };
        let prm = storage_buf(
            device,
            &u32p(&[t, k, rows, mode, in_i64, d, rb, rowsp4, win, gate, 0]),
        );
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
        if in_i64 == 1 {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_gemm2i.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in64_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wt_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sb_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out64_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: prm.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: gsc0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: gsc1.as_entire_binding(),
                    },
                ],
                label: None,
            });
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe_gemm2i);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(d, 1, 1);
            }
            queue.submit(Some(enc.finish()));
        } else {
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                layout: &pipe_gemm2.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: in32_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: in64_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wt_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: amax_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: sb_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out32_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out64_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: err.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: prm.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: gsc0.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: gsc1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: gsc2.as_entire_binding(),
                    },
                ],
                label: None,
            });
            let mut enc =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: None,
                    timestamp_writes: None,
                });
                pass.set_pipeline(pipe_gemm2);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(d, 1, 1);
            }
            queue.submit(Some(enc.finish()));
        }
        let rb_buf = if out_i64 { &out64_b } else { &out32_b };
        let out = readback(device, queue, rb_buf, out_size as u64);
        let err_v = u32::from_le_bytes(readback(device, queue, &err, 4).try_into().unwrap());
        (out, err_v)
    }

    // ---- Suite execution ----
    let mut rows: Vec<serde_json::Value> = Vec::new();
    let mut all_ok = true;
    let t_all = std::time::Instant::now();

    // ===== PROXY8: 4 sampled layers {0,12,24,35} × 7 calls (real 8B weights, REP=4 shape surface) =====
    let din = vset.join("proxy8").join("inputs");
    let qa_attn = read(&din.join("qa_attn.i32.bin"));
    let qa_mlp = read(&din.join("qa_mlp.i32.bin"));
    let step_attn: [u8; 8] = read(&din.join("step_attn.f64.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); });
    let step_mlp: [u8; 8] = read(&din.join("step_mlp.f64.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); });
    let vs: [u8; 8] = read(&din.join("vs.f64.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); });
    let vs_f = f64::from_le_bytes(vs);
    let stepa_a = f64::from_le_bytes(step_attn);
    let stepa_m = f64::from_le_bytes(step_mlp);
    let attn_in = read(&din.join("attn_in.i64.bin"));
    let act_in = read(&din.join("act_in.i64.bin"));
    for l in [0usize, 12, 24, 35] {
        let lp = format!("proxy8/L{l:02}");
        let d8 = vset.join("proxy8").join(format!("L{l:02}"));
        #[allow(clippy::type_complexity)]
        let calls: [(&str, &Vec<u8>, [u8; 8], f64, &str, bool); 7] = [
            (
                "out_q",
                &qa_attn,
                step_attn,
                stepa_a,
                &format!("model.layers.{l}.self_attn.q_proj.weight"),
                false,
            ),
            (
                "out_k",
                &qa_attn,
                step_attn,
                stepa_a,
                &format!("model.layers.{l}.self_attn.k_proj.weight"),
                false,
            ),
            (
                "out_v",
                &qa_attn,
                step_attn,
                stepa_a,
                &format!("model.layers.{l}.self_attn.v_proj.weight"),
                false,
            ),
            (
                "out_gate",
                &qa_mlp,
                step_mlp,
                stepa_m,
                &format!("model.layers.{l}.mlp.gate_proj.weight"),
                false,
            ),
            (
                "out_up",
                &qa_mlp,
                step_mlp,
                stepa_m,
                &format!("model.layers.{l}.mlp.up_proj.weight"),
                false,
            ),
            (
                "out_afx",
                &attn_in,
                vs,
                vs_f,
                &format!("model.layers.{l}.self_attn.o_proj.weight"),
                true,
            ),
            (
                "out_dfx",
                &act_in,
                [0u8; 8],
                1.0,
                &format!("model.layers.{l}.mlp.down_proj.weight"),
                true,
            ),
        ];
        for (out_name, inb, _sc, _scf, wname, out_i64) in &calls {
            let key = format!("{lp}/{out_name}");
            let p = &hp[&key];
            let (wt, sb) = load_weight8(&pack8, &man, wname, &mut pack_cache);
            let rows_n = p["ROWS"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: ROWS: missing or wrong type"); std::process::exit(1); }) as usize;
            let t_n = p["T"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: T: missing or wrong type"); std::process::exit(1); }) as usize;
            let exp = read(&d8.join(format!("{out_name}.bin")));
            let oi = *out_i64;
            let (got, errv) = run_gemm(
                &device,
                &queue,
                &pipe_gemm2,
                &pipe_gemm2i,
                p,
                if oi { &[] } else { inb },
                if oi { inb } else { &[] },
                &wt,
                &sb,
                0u32,
                vs_f,
                4096.0,
                *_scf,
                t_n * rows_n,
                oi,
            );
            let ok = got == exp && errv == 0;
            all_ok &= ok;
            rows.push(serde_json::json!({"call": key, "match": ok,
                "got": sha16(&got), "exp": sha16(&exp)}));
            println!(
                "{key}: {} {}|{}",
                if ok { "OK " } else { "FAIL" },
                sha16(&got),
                sha16(&exp)
            );
        }
    }

    // q16 accounting: hfx_attn [384,4096] → q16amax2+q16quant → qa_attn + step_attn (shared tiled input, run once)
    {
        let hfx = read(&din.join("hfx_attn.i32.bin"));
        let nelem = hfx.len() / 4;
        let trows = 384usize;
        let kk = nelem / trows;
        let amax_b = storage_buf(&device, &0u32.to_le_bytes());
        let in_b = storage_buf(&device, &hfx);
        let qa_b = storage_buf(&device, &vec![0u8; nelem * 4]);
        let step_b = storage_buf(&device, &[0u8; 8][..]);
        let p1 = storage_buf(&device, &u32p(&[trows as u32, kk as u32]));
        let p2 = storage_buf(&device, &u32p(&[nelem as u32]));
        let dbg = storage_buf(&device, &[0u8; 64][..]);
        let bg1 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &pipe_q16amax2.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: amax_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: p1.as_entire_binding(),
                },
            ],
            label: None,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe_q16amax2);
            pass.set_bind_group(0, &bg1, &[]);
            pass.dispatch_workgroups(trows as u32, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let bg2 = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &pipe_q16quant.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: in_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: amax_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: qa_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: step_b.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: p2.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: dbg.as_entire_binding(),
                },
            ],
            label: None,
        });
        let mut enc =
            device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe_q16quant);
            pass.set_bind_group(0, &bg2, &[]);
            pass.dispatch_workgroups(nelem.div_ceil(256) as u32, 1, 1);
        }
        queue.submit(Some(enc.finish()));
        let qa_got = readback(&device, &queue, &qa_b, (nelem * 4) as u64);
        let step_got = readback(&device, &queue, &step_b, 8);
        let qa_exp = read(&din.join("qa_attn.i32.bin"));
        let step_exp = read(&din.join("step_attn.f64.bin"));
        let ok = qa_got == qa_exp && step_got == step_exp;
        all_ok &= ok;
        rows.push(serde_json::json!({"call": "proxy8/inputs/q16", "match": ok,
            "got": sha16(&qa_got), "exp": sha16(&qa_exp)}));
        println!(
            "proxy8/inputs/q16 [384,{kk}]: {} qa {}|{} step {}|{}",
            if ok { "OK " } else { "FAIL" },
            sha16(&qa_got),
            sha16(&qa_exp),
            sha16(&step_got),
            sha16(&step_exp)
        );
    }

    // PROXY8 lm (mode 3, untied lm_head 151,936 rows — first GPU dispatch at 8B scale)
    {
        let p = &hp["proxy8/lm"];
        let (wt, sb) = load_weight8(&pack8, &man, "lm_head.weight", &mut pack_cache);
        let hfx = read(&din.join("hfx_final.i32.bin"));
        let exp = read(&vset.join("proxy8/lm/logits.i64.bin"));
        let hfx_i32: Vec<i32> = hfx
            .as_chunks::<4>().0.iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        // KR-14: magnitude in the u32 domain (the K-2 rule): |INT32_MIN| is
        // 2^31, which an f64->u32 bit truncation cannot express.
        let amax = hfx_i32.iter().fold(0u32, |a, &v| a.max(v.unsigned_abs()));
        let t_n = p["T"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: T: missing or wrong type"); std::process::exit(1); }) as usize;
        let rows_n = p["ROWS"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: ROWS: missing or wrong type"); std::process::exit(1); }) as usize;
        println!(
            "proxy8/lm: uploading {:.0}MB of weights…",
            wt.len() as f64 / 1048576.0
        );
        let (got, errv) = run_gemm(
            &device,
            &queue,
            &pipe_gemm2,
            &pipe_gemm2i,
            p,
            &hfx,
            &[],
            &wt,
            &sb,
            amax,
            1.0,
            4096.0,
            1.0,
            t_n * rows_n,
            true,
        );
        let ok = got == exp && errv == 0;
        if got != exp {
            let nd = got
                .iter()
                .zip(exp.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            let g8 = &got[nd..(nd + 8).min(got.len())];
            let gv = i64::from_le_bytes(g8.try_into().unwrap_or_else(|_| {
                let mut b = [0u8; 8];
                b[..g8.len()].copy_from_slice(g8);
                b
            }));
            let e8 = &exp[nd..(nd + 8).min(exp.len())];
            let ev = i64::from_le_bytes(e8.try_into().unwrap_or_else(|_| {
                let mut b = [0u8; 8];
                b[..e8.len()].copy_from_slice(e8);
                b
            }));
            println!("proxy8/lm first difference: byte {nd} got={gv} exp={ev}");
        }
        let _ = errv;
        all_ok &= ok;
        rows.push(serde_json::json!({"call": "proxy8/lm", "match": ok, "got": sha16(&got), "exp": sha16(&exp)}));
        println!(
            "proxy8/lm: {} {}|{}",
            if ok { "OK " } else { "FAIL" },
            sha16(&got),
            sha16(&exp)
        );
    }

    // ===== KAT: bound/* discovered dynamically from host_params (kat_mode0/1/2; missing fixtures skipped with a trace) =====
    // (The 8B volume has no large synthetic out-of-range-domain suites — those reuse the 14B volume 2; this section only consumes the self-proving KATs shipped with the volume)
    let mut bound_suites: Vec<String> = hp
        .as_object()
        .map(|o| {
            o.keys()
                .filter(|k| k.starts_with("bound/") && !k.ends_with("_gatepair"))
                .map(|k| k.trim_start_matches("bound/").to_string())
                .collect()
        })
        .unwrap_or_default();
    bound_suites.sort();
    for suite in &bound_suites {
        let d = vset.join("bound").join(suite);
        if !d.join("w8.i8.bin").exists() {
            println!("bound/{suite}: fixture not on disk, skipped (auto-covered once the dc-side regeneration lands)");
            continue;
        }
        let p = &hp[&format!("bound/{suite}")];
        if p.is_null() {
            println!("bound/{suite}: key absent from host_params, skipped");
            continue;
        }
        let w8 = read(&d.join("w8.i8.bin"));
        let sb = read(&d.join("s.f64.bin"));
        let rows_n = p["ROWS"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: ROWS: missing or wrong type"); std::process::exit(1); }) as usize;
        let k_n = p["K"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: K: missing or wrong type"); std::process::exit(1); }) as usize;
        assert_eq!(w8.len(), rows_n * k_n, "bound w8 size: {suite}");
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
        let mode = p["MODE"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: MODE: missing or wrong type"); std::process::exit(1); }) as u32;
        let t_n = p["T"].as_u64().unwrap_or_else(|| { eprintln!("recon_gemm_8b: json: T: missing or wrong type"); std::process::exit(1); }) as usize;
        let in_i64 = mode == 1 || mode == 2;
        let vs_f = if d.join("vs.f64.bin").exists() {
            f64::from_le_bytes(read(&d.join("vs.f64.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); }))
        } else {
            p.get("VS").and_then(|v| v.as_f64()).unwrap_or(1.0)
        };
        let stepa_f = if d.join("step.f64.bin").exists() {
            f64::from_le_bytes(read(&d.join("step.f64.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); }))
        } else {
            p.get("STEPA").and_then(|v| v.as_f64()).unwrap_or(1.0)
        };
        let (in32, in64, amax): (Vec<u8>, Vec<u8>, u32) = if in_i64 {
            let a = if d.join("a.i64.bin").exists() {
                read(&d.join("a.i64.bin"))
            } else {
                let af = read(&d.join("a.f64.bin"));
                af.as_chunks::<8>().0.iter()
                    .map(|c| f64::from_le_bytes(*c) as i64)
                    .flat_map(|v| v.to_le_bytes())
                    .collect()
            };
            (vec![], a, 0)
        } else if mode == 3 {
            let h = read(&d.join("h.i32.bin"));
            let amax = if d.join("amax.u32.bin").exists() {
                u32::from_le_bytes(read(&d.join("amax.u32.bin")).try_into().unwrap_or_else(|_| { eprintln!("recon_gemm_8b: input size: byte length does not fit the fixed-size array"); std::process::exit(1); }))
            } else {
                let hi: Vec<i32> = h
                    .as_chunks::<4>().0.iter()
                    .map(|c| i32::from_le_bytes(*c))
                    .collect();
                hi.iter()
                    .fold(0.0f64, |a, &v| a.max((v as f64).abs()))
                    .to_bits() as u32
            };
            (h, vec![], amax)
        } else {
            (read(&d.join("qa.i32.bin")), vec![], 0)
        };
        let exp = read(&d.join("out.bin"));
        let out_i64 = mode != 0;
        let (got, errv) = run_gemm(
            &device,
            &queue,
            &pipe_gemm2,
            &pipe_gemm2i,
            p,
            &in32,
            &in64,
            &wt_bytes,
            &sb,
            amax,
            vs_f,
            4096.0,
            stepa_f,
            t_n * rows_n,
            out_i64,
        );
        let ok = got == exp && errv == 0;
        all_ok &= ok;
        rows.push(
            serde_json::json!({"call": format!("bound/{suite}"), "match": ok,
            "got": sha16(&got), "exp": sha16(&exp)}),
        );
        println!(
            "bound/{suite}: {} {}|{}",
            if ok { "OK " } else { "FAIL" },
            sha16(&got),
            sha16(&exp)
        );
    }

    println!(
        "T0-{} ({} rows, {:.1}s)",
        if all_ok { "ALL-PASS" } else { "FAIL" },
        rows.len(),
        t_all.elapsed().as_secs_f64()
    );
    let res = serde_json::json!({
        "role": "gemm full-suite reconciliation side, 8B volume (PROXY8 real 8B weights + q16 accounting + KAT, kernel untouched)",
        "vector_set": "gemm_vectors_8bshape",
        "pinned": {"main_rs_fp": PINNED_MAINRS_FP, "shader_fp": PINNED_SHADER_FP},
        "observed": {"main_rs_fp": mainrs_fp, "shader_fp": shader_fp},
        "rows": rows,
        "all_bitwise_match": all_ok,
        "elapsed_s": t_all.elapsed().as_secs_f64(),
    });
    let outp = tdir.join("verify_gemm_recon_8b_result.json");
    std::fs::write(&outp, serde_json::to_string_pretty(&res).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: output write: {e}"); std::process::exit(1); })).unwrap_or_else(|e| { eprintln!("recon_gemm_8b: write: {e}"); std::process::exit(1); });
    println!("result -> {}", outp.display());
    if !all_ok {
        std::process::exit(1);
    }
}
