//! kernels-cuda — W2 C6 P2: CUDA 原型 host (Rust, 驱动 API 加载 cubin)
//! =========================================================================
//! 语义锚: 《W2 kernel 语义规范 v0.1.2》§3-§8 + P0/oracle 位精确对账。
//! 通过线: 0.6B prefill 端到端 tape 28/28 逐位 + int64 logits 字节级一致
//!        (向量集 vectors/p0-06b, 由 gen_vectors_p0.py 生成)。
//! 运行: cargo run --release -p kernels-cuda   (P2_TRACE=1 打印逐阶段哈希)
//! 基准: P3_BENCH=1 正确性门 PASS 后计时 (P3_BENCH_REPS=N 调遍数, 默认 20)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::path::PathBuf;

// ---------------------------------------------------------------- 驱动 API

type CUresult = i32;

// 驱动 API FFI。Windows: raw-dylib 直接生成 nvcuda.dll 导入表, 不依赖 cuda.lib
// (CUDA 13.x 的 cuda.lib 只是 GetProcAddress 兼容垫片, 无 __imp_cu* 符号可链)。
// Linux: 链 toolkit stubs 的 libcuda.so (build.rs 提供 search 路径), 运行时由
// ldconfig 解析到真实驱动库 libcuda.so.1。
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
extern "system" {
    fn cuInit(flags: u32) -> CUresult;
    fn cuDeviceGet(dev: *mut i32, ord: i32) -> CUresult;
    fn cuDeviceGetName(name: *mut c_char, len: i32, dev: i32) -> CUresult;
    fn cuDevicePrimaryCtxRetain(ctx: *mut *mut c_void, dev: i32) -> CUresult;
    fn cuDeviceGetAttribute(pi: *mut i32, attrib: i32, dev: i32) -> CUresult;
    fn cuCtxSetCurrent(ctx: *mut c_void) -> CUresult;
    fn cuModuleLoadData(module: *mut *mut c_void, image: *const c_void) -> CUresult;
    fn cuModuleGetFunction(func: *mut *mut c_void, module: *mut c_void, name: *const c_char) -> CUresult;
    fn cuMemAlloc_v2(ptr: *mut u64, size: usize) -> CUresult;
    fn cuMemcpyHtoD_v2(dst: u64, src: *const c_void, n: usize) -> CUresult;
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: u64, n: usize) -> CUresult;
    fn cuMemsetD8_v2(dst: u64, v: u8, n: usize) -> CUresult;
    fn cuEventCreate(ev: *mut *mut c_void, flags: u32) -> CUresult;
    fn cuEventRecord(ev: *mut c_void, stream: *mut c_void) -> CUresult;
    fn cuEventElapsedTime(ms: *mut f32, start: *mut c_void, stop: *mut c_void) -> CUresult;
    fn cuEventDestroy(ev: *mut c_void) -> CUresult;
    fn cuLaunchKernel(
        f: *mut c_void,
        gx: u32, gy: u32, gz: u32,
        bx: u32, by: u32, bz: u32,
        shared: u32,
        stream: *mut c_void,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> CUresult;
    fn cuCtxSynchronize() -> CUresult;
    fn cuGetErrorName(code: CUresult, name: *mut *const c_char) -> CUresult;
}

fn ck(code: CUresult, what: &str) {
    if code != 0 {
        let mut nm: *const c_char = std::ptr::null();
        unsafe { cuGetErrorName(code, &mut nm) };
        let s = if nm.is_null() {
            "?".to_string()
        } else {
            unsafe { CStr::from_ptr(nm) }.to_string_lossy().into_owned()
        };
        panic!("CUDA error {code} ({s}) at {what}");
    }
}

// ---------------------------------------------------------------- 设备缓冲

struct Buf {
    ptr: u64,
    bytes: usize,
}

impl Buf {
    fn alloc(bytes: usize) -> Buf {
        let mut p: u64 = 0;
        ck(unsafe { cuMemAlloc_v2(&mut p, bytes.max(8)) }, "cuMemAlloc");
        Buf { ptr: p, bytes }
    }
    fn upload(&self, data: &[u8]) {
        assert!(data.len() <= self.bytes, "upload {} > buf {}", data.len(), self.bytes);
        if !data.is_empty() {
            ck(
                unsafe { cuMemcpyHtoD_v2(self.ptr, data.as_ptr() as *const c_void, data.len()) },
                "cuMemcpyHtoD",
            );
        }
    }
    fn zero(&self) {
        ck(unsafe { cuMemsetD8_v2(self.ptr, 0, self.bytes) }, "cuMemsetD8");
    }
    fn download(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.bytes];
        ck(
            unsafe { cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, self.ptr, self.bytes) },
            "cuMemcpyDtoH",
        );
        v
    }
    fn download_n(&self, n: usize) -> Vec<u8> {
        let mut v = vec![0u8; n];
        ck(
            unsafe { cuMemcpyDtoH_v2(v.as_mut_ptr() as *mut c_void, self.ptr, n) },
            "cuMemcpyDtoH",
        );
        v
    }
}

// ---------------------------------------------------------------- 参数编码

#[derive(Clone, Copy)]
enum A {
    P(u64),
    U32(u32),
    F64(f64),
    I64(i64),
}

impl A {
    fn bytes(self) -> [u8; 8] {
        match self {
            A::P(v) => v.to_le_bytes(),
            A::U32(v) => (v as u64).to_le_bytes(),
            A::F64(v) => v.to_bits().to_le_bytes(),
            A::I64(v) => (v as u64).to_le_bytes(),
        }
    }
}

struct Gpu {
    funcs: HashMap<&'static str, *mut c_void>,
    /// P3_PROFILE: (kernel 名, 起止事件) 对; bench 同步后 prof_report 汇总销毁
    prof: RefCell<Vec<(&'static str, *mut c_void, *mut c_void)>>,
    profiling: bool,
}

fn evt_create() -> *mut c_void {
    let mut ev: *mut c_void = std::ptr::null_mut();
    ck(unsafe { cuEventCreate(&mut ev, 0) }, "cuEventCreate");
    ev
}

impl Gpu {
    fn launch(&self, name: &'static str, threads: usize, block: u32, args: &[A]) {
        let f = *self.funcs.get(name).unwrap_or_else(|| panic!("missing kernel {name}"));
        let grid = ((threads as u32).div_ceil(block)).max(1);
        let mut vals: Vec<[u8; 8]> = args.iter().map(|a| a.bytes()).collect();
        let mut ptrs: Vec<*mut c_void> = vals.iter_mut().map(|v| v.as_mut_ptr() as *mut c_void).collect();
        let evs = if self.profiling {
            let e0 = evt_create();
            let e1 = evt_create();
            ck(unsafe { cuEventRecord(e0, std::ptr::null_mut()) }, "evRecord0");
            Some((e0, e1))
        } else {
            None
        };
        ck(
            unsafe {
                cuLaunchKernel(
                    f,
                    grid, 1, 1,
                    block, 1, 1,
                    0,
                    std::ptr::null_mut(),
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            name,
        );
        if let Some((_, e1)) = evs {
            ck(unsafe { cuEventRecord(e1, std::ptr::null_mut()) }, "evRecord1");
            self.prof.borrow_mut().push((name, evs.unwrap().0, e1));
        }
    }

    /// 必须在 cuCtxSynchronize 之后调用: 汇总各 kernel 累计毫秒(设备侧事件钟)并销毁事件。
    /// 事件钟不含 host launch/sync 间隙 —— 与 host 墙钟的差 = 同步气泡。
    fn prof_report(&self) -> Vec<(&'static str, f64, usize)> {
        let mut acc: HashMap<&'static str, (f64, usize)> = HashMap::new();
        let pairs: Vec<_> = self.prof.borrow_mut().drain(..).collect();
        for (name, e0, e1) in pairs {
            let mut ms = 0f32;
            ck(unsafe { cuEventElapsedTime(&mut ms, e0, e1) }, "evElapsed");
            ck(unsafe { cuEventDestroy(e0) }, "evDestroy");
            ck(unsafe { cuEventDestroy(e1) }, "evDestroy");
            let e = acc.entry(name).or_insert((0.0, 0));
            e.0 += ms as f64;
            e.1 += 1;
        }
        let mut v: Vec<_> = acc.into_iter().map(|(k, (t, c))| (k, t, c)).collect();
        v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        v
    }

    /// 丢弃计时窗外的缓冲事件 (正确性跑/warmup), 只销毁不汇总
    fn prof_discard(&self) {
        for (_, e0, e1) in self.prof.borrow_mut().drain(..) {
            ck(unsafe { cuEventDestroy(e0) }, "evDestroy");
            ck(unsafe { cuEventDestroy(e1) }, "evDestroy");
        }
    }
}

// ---------------------------------------------------------------- host 工具

fn sha16(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())[..16].to_string()
}

fn read(p: &PathBuf) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {:?}: {e}", p))
}

fn isqrt_host(n: i64) -> i64 {
    let mut res = 0i64;
    let mut bit = 1i64 << 30;
    while bit > 0 {
        let t = res + bit;
        if t * t <= n {
            res = t;
        }
        bit >>= 1;
    }
    res
}

fn sqrt_chain_host() -> Vec<i64> {
    let mut v = 1i64 << 29;
    let mut chain = Vec::new();
    for _ in 0..30 {
        v = isqrt_host(v << 30);
        chain.push(v);
    }
    chain
}

fn i64s(vals: &[i64]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-06b");
    let man: serde_json::Value =
        serde_json::from_str(&String::from_utf8(read(&dir.join("manifest.json"))).unwrap())
            .expect("manifest");
    let h_dim = man["config"]["h"].as_u64().unwrap() as usize;
    let layers = man["config"]["l"].as_u64().unwrap() as usize;
    let nh = man["config"]["nh"].as_u64().unwrap() as usize;
    let kvh = man["config"]["kvh"].as_u64().unwrap() as usize;
    let hd = man["config"]["hd"].as_u64().unwrap() as usize;
    let rep = man["config"]["rep"].as_u64().unwrap() as usize;
    let vocab = man["config"]["vocab"].as_u64().unwrap() as usize;
    let inter = man["config"]["inter"].as_u64().unwrap() as usize;
    let n = man["n_tokens"].as_u64().unwrap() as usize;
    let qdim = nh * hd;
    let kvdim = kvh * hd;
    let tied = man["tied"].as_bool().unwrap();

    // ---- 设备与模块
    ck(unsafe { cuInit(0) }, "cuInit");
    let mut dev: i32 = 0;
    ck(unsafe { cuDeviceGet(&mut dev, 0) }, "cuDeviceGet");
    let mut nm = [0 as c_char; 256];
    ck(unsafe { cuDeviceGetName(nm.as_mut_ptr(), 256, dev) }, "cuDeviceGetName");
    let dev_name = unsafe { CStr::from_ptr(nm.as_ptr()) }.to_string_lossy().into_owned();
    let mut ctx: *mut c_void = std::ptr::null_mut();
    ck(unsafe { cuDevicePrimaryCtxRetain(&mut ctx, dev) }, "cuDevicePrimaryCtxRetain");
    ck(unsafe { cuCtxSetCurrent(ctx) }, "cuCtxSetCurrent");
    println!("device: {dev_name}");

    let cubin_path = {
        let mut major: i32 = 0;
        let mut minor: i32 = 0;
        ck(unsafe { cuDeviceGetAttribute(&mut major, 75, dev) }, "CC major");
        ck(unsafe { cuDeviceGetAttribute(&mut minor, 76, dev) }, "CC minor");
        println!("compute capability: {major}.{minor}");
        match (major, minor) {
            (8, 9) => env!("P2_CUBIN_SM89"),
            (10, 0) | (12, 0) | (12, 1) => env!("P2_CUBIN_SM120"),
            _ => panic!("fail-closed: 无匹配 cubin (CC {major}.{minor}) —— sm_89 或 sm_120 之外需重编"),
        }
    };
    let cubin = std::fs::read(cubin_path).expect("cubin 读取失败");
    let mut module: *mut c_void = std::ptr::null_mut();
    ck(unsafe { cuModuleLoadData(&mut module, cubin.as_ptr() as *const c_void) }, "cuModuleLoadData");
    let mut funcs: HashMap<&'static str, *mut c_void> = HashMap::new();
    for name in [
        "norm", "q16amax", "q16quant", "gemm", "rope", "scores", "softmax", "wsum", "silumul",
        "embed", "addres",
    ] {
        // cubin 里的入口都带 k_ 前缀 (norm 等裸名与 CUDA 数学头的 C linkage 冲突)
        let c = std::ffi::CString::new(format!("k_{name}")).unwrap();
        let mut f: *mut c_void = std::ptr::null_mut();
        ck(unsafe { cuModuleGetFunction(&mut f, module, c.as_ptr()) }, name);
        funcs.insert(name, f);
    }
    let profiling = std::env::var("P3_PROFILE").is_ok();
    let gpu = Gpu {
        funcs,
        prof: RefCell::new(Vec::new()),
        profiling,
    };

    // ---- 侧载: 期望包全部张量 + gains + ids
    let index = man["weights"]["index"].as_object().unwrap();
    let mut gains_host: HashMap<String, Vec<u8>> = HashMap::new();
    for (name, ent) in index {
        if ent["shape"].as_array().unwrap().len() == 1 {
            let sani = name.replace('/', "__");
            gains_host.insert(name.clone(), read(&dir.join(format!("expected/gains/{sani}.bin"))));
        }
    }
    let ids_bytes = read(&dir.join("ids.i64.bin"));
    let ids: Vec<i64> = ids_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let ids_i32: Vec<u8> = ids.iter().flat_map(|v| (*v as i32).to_le_bytes()).collect();
    let exp_tape: Vec<String> = man["expected"]["tape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();

    // ---- 常量
    let freqs: Vec<i64> = man["freqs_q"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let chain = sqrt_chain_host();
    let atan: [i32; 32] = [
        843314857, 497837829, 263043837, 133525159, 67021687, 33543516, 16775851, 8388437,
        4194283, 2097149, 1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096,
        2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1, 0,
    ];
    let pi: i64 = 3373259426;
    let two_pi: i64 = 6746518852;
    let cgain: i64 = 652032874;
    let log2e: i64 = 1549082005;
    let sqrt_hd = f64::from_bits(u64::from_le_bytes(
        (0..8)
            .map(|i| {
                u8::from_str_radix(&man["sqrt_hd_bits"].as_str().unwrap()[i * 2..i * 2 + 2], 16)
                    .unwrap()
            })
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap(),
    ));
    let gain_f = 4096.0f64;

    // ---- 常量与包上传
    let freqs_b = Buf::alloc(freqs.len() * 8);
    freqs_b.upload(&i64s(&freqs));
    let chain_b = Buf::alloc(chain.len() * 8);
    chain_b.upload(&i64s(&chain));
    let atan_b = Buf::alloc(atan.len() * 4);
    atan_b.upload(&atan.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let pos_b = Buf::alloc(n * 4);
    pos_b.upload(&(0..n as i32).flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
    let idsb = Buf::alloc(n * 4);
    idsb.upload(&ids_i32);

    let mut tb_w8: HashMap<String, Buf> = HashMap::new();
    let mut tb_s: HashMap<String, Buf> = HashMap::new();
    let mut tcount = 0;
    for name in index.keys() {
        if name.ends_with("q_norm.weight")
            || name.ends_with("k_norm.weight")
            || name.ends_with("input_layernorm.weight")
            || name.ends_with("post_attention_layernorm.weight")
            || name == "model.norm.weight"
        {
            continue;
        }
        let sani = name.replace('/', "__");
        let wb = read(&dir.join(format!("expected/pack/{sani}.w8.bin")));
        let sb = read(&dir.join(format!("expected/pack/{sani}.s.bin")));
        let mut w32 = Vec::with_capacity(wb.len() * 4);
        for &b in &wb {
            w32.extend_from_slice(&(b as i8 as i32).to_le_bytes());
        }
        let bw = Buf::alloc(w32.len());
        bw.upload(&w32);
        let bs = Buf::alloc(sb.len());
        bs.upload(&sb);
        tb_w8.insert(name.clone(), bw);
        tb_s.insert(name.clone(), bs);
        tcount += 1;
    }
    let mut gain_bufs: HashMap<String, Buf> = HashMap::new();
    for (name, bytes) in &gains_host {
        let b = Buf::alloc(bytes.len());
        b.upload(bytes);
        gain_bufs.insert(name.clone(), b);
    }
    println!("tensors uploaded: {tcount}");

    // ---- 工作区
    let x_b = Buf::alloc(n * h_dim * 8);
    let x2_b = Buf::alloc(n * h_dim * 8);
    let h_b = Buf::alloc(n * h_dim * 4);
    let a_b = Buf::alloc(n * h_dim * 4);
    let step_b = Buf::alloc(8);
    let amax_b = Buf::alloc(4);
    let q_raw_b = Buf::alloc(n * qdim * 4);
    let k_raw_b = Buf::alloc(n * kvdim * 4);
    let v_b = Buf::alloc(n * kvdim * 4);
    let qn_b = Buf::alloc(n * qdim * 4);
    let kn_b = Buf::alloc(n * kvdim * 4);
    let q_fx_b = Buf::alloc(n * qdim * 4);
    let k_fx_b = Buf::alloc(n * qdim * 4);
    let qa_b = Buf::alloc(n * qdim * 4);
    let ka_b = Buf::alloc(n * qdim * 4);
    let qs_b = Buf::alloc(8);
    let ks_b = Buf::alloc(8);
    let va_b = Buf::alloc(n * kvdim * 4);
    let vs_b = Buf::alloc(8);
    let sc_b = Buf::alloc(n * nh * n * 4);
    let probs_b = Buf::alloc(n * nh * n * 8);
    let attn_b = Buf::alloc(n * qdim * 8);
    let o_out_b = Buf::alloc(n * h_dim * 8);
    let act_b = Buf::alloc(n * inter * 8);
    let g_rawb = Buf::alloc(n * inter * 4);
    let u_rawb = Buf::alloc(n * inter * 4);
    let d_outb = Buf::alloc(n * h_dim * 8);
    let err_b = Buf::alloc(4);
    let logits_b = Buf::alloc(n * vocab * 8);

    let trace = std::env::var("P2_TRACE").is_ok();
    // P3 基准: 正确性门 PASS 后才计时; P3_BENCH_REPS 可调 (默认 20)
    let bench = std::env::var("P3_BENCH").is_ok();
    let bench_reps: usize = std::env::var("P3_BENCH_REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);

    // q16 两相封装
    let q16 = |input: &Buf, nelem: usize, trows: usize, k: usize, out: &Buf, step: &Buf| {
        amax_b.zero();
        gpu.launch("q16amax", trows, 64, &[A::P(input.ptr), A::P(amax_b.ptr), A::U32(trows as u32), A::U32(k as u32)]);
        gpu.launch("q16quant", nelem, 256, &[A::P(input.ptr), A::P(amax_b.ptr), A::P(out.ptr), A::P(step.ptr), A::U32(nelem as u32)]);
    };
    // norm 封装
    let norm = |in32: &Buf, in64: &Buf, gain: &Buf, out: &Buf, t: usize, nn: usize, in_i64: u32, shared: u32| {
        gpu.launch(
            "norm",
            t,
            64,
            &[A::P(in32.ptr), A::P(in64.ptr), A::P(gain.ptr), A::P(out.ptr), A::U32(t as u32), A::U32(nn as u32), A::U32(in_i64), A::U32(shared)],
        );
    };
    let addres = |x: &Buf, d: &Buf, out: &Buf, cnt: usize| {
        gpu.launch("addres", cnt, 256, &[A::P(x.ptr), A::P(d.ptr), A::P(out.ptr), A::U32(cnt as u32)]);
    };
    // gemm 封装
    let gemm = |in32: &Buf, in64: &Buf, trows: usize, k: usize, rows: usize, mode: u32, in_i64: u32,
                wname: &str, out32: &Buf, out64: &Buf, vs: f64, stepa: f64| {
        let w = tb_w8.get(wname).unwrap();
        let s = tb_s.get(wname).unwrap();
        gpu.launch(
            "gemm",
            trows * rows,
            256,
            &[
                A::P(in32.ptr), A::P(in64.ptr), A::P(w.ptr), A::P(s.ptr),
                A::P(out32.ptr), A::P(out64.ptr), A::P(err_b.ptr),
                A::U32(trows as u32), A::U32(k as u32), A::U32(rows as u32), A::U32(mode),
                A::U32(in_i64), A::F64(vs), A::F64(gain_f), A::F64(stepa),
            ],
        );
    };

    let mut x_b = x_b;
    let mut x2_b = x2_b;
    let mut tape: Vec<String> = Vec::new();

    // 前向一遍: embed → 28 层 → final norm → lm_head。
    // tape_sink=Some 记录 tape + 打印/断言锚点 (正确性跑); None 纯算零下载 (bench 跑)。
    let mut pass = |mut tape_sink: Option<&mut Vec<String>>| {
        let rec = tape_sink.is_some();
        // ---- embed
        {
            let w = tb_w8.get("model.embed_tokens.weight").unwrap();
            let s = tb_s.get("model.embed_tokens.weight").unwrap();
            gpu.launch(
                "embed",
                n * h_dim,
                64,
                &[A::P(w.ptr), A::P(s.ptr), A::P(idsb.ptr), A::P(x_b.ptr), A::F64(gain_f), A::U32(h_dim as u32), A::U32(n as u32), A::U32(if tied { 0 } else { 1 })],
            );
        }
        if rec {
            let x_in_hash = sha16(&x_b.download());
            println!("L0 x_in {x_in_hash}");
            if trace {
                assert_eq!(x_in_hash, "127da75c5951a3ec", "x_in 与 oracle 不符");
            }
        }

        // ---- 28 层
        for li in 0..layers {
        let pfx = format!("model.layers.{li}.");
        let tag = if li == 0 { "L0" } else if li == 10 { "L10" } else { "L?" };

        // 1. input_layernorm
        norm(&x_b, &x_b, gain_bufs.get(&(pfx.clone() + "input_layernorm.weight")).unwrap(), &h_b, n, h_dim, 1, 1);
        if trace && (li == 0 || li == 10) {
            let hh = sha16(&h_b.download());
            println!("{tag} h_fx {hh}");
            if li == 0 {
                assert_eq!(hh, "2098dc4e225f0cc9", "h_fx");
            }
        }
        // 2. q16(h)
        q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
        let step_h = f64::from_le_bytes(step_b.download().try_into().unwrap());
        // 3. q/k/v gemm (mode 0: round((S·step)·s))
        for (wname, outb, rows) in [
            (pfx.clone() + "self_attn.q_proj.weight", &q_raw_b, qdim),
            (pfx.clone() + "self_attn.k_proj.weight", &k_raw_b, kvdim),
            (pfx.clone() + "self_attn.v_proj.weight", &v_b, kvdim),
        ] {
            gemm(&a_b, &a_b, n, h_dim, rows, 0, 0, &wname, outb, &x2_b, 0.0, step_h);
        }
        if trace && (li == 0 || li == 10) {
            for (nm, b, exp) in [
                ("q_raw", &q_raw_b, "58cc4674f323c519"),
                ("k_raw", &k_raw_b, "b702d8af6e57787e"),
                ("v_fx", &v_b, "fea8cde9ab3f2065"),
            ] {
                let hh = sha16(&b.download());
                println!("{tag} {nm} {hh}");
                if li == 0 {
                    assert_eq!(hh, exp, "{nm}");
                }
            }
        }
        // 4. QK-Norm
        norm(&q_raw_b, &q_raw_b, gain_bufs.get(&(pfx.clone() + "self_attn.q_norm.weight")).unwrap(), &qn_b, n * nh, hd, 0, 1);
        norm(&k_raw_b, &k_raw_b, gain_bufs.get(&(pfx.clone() + "self_attn.k_norm.weight")).unwrap(), &kn_b, n * kvh, hd, 0, 1);
        // 5. rope
        gpu.launch(
            "rope",
            n * nh * (hd / 2),
            256,
            &[A::P(qn_b.ptr), A::P(q_fx_b.ptr), A::P(freqs_b.ptr), A::P(pos_b.ptr), A::P(atan_b.ptr), A::I64(pi), A::I64(two_pi), A::I64(cgain), A::U32(n as u32), A::U32(nh as u32), A::U32(hd as u32), A::U32(1)],
        );
        gpu.launch(
            "rope",
            n * nh * (hd / 2),
            256,
            &[A::P(kn_b.ptr), A::P(k_fx_b.ptr), A::P(freqs_b.ptr), A::P(pos_b.ptr), A::P(atan_b.ptr), A::I64(pi), A::I64(two_pi), A::I64(cgain), A::U32(n as u32), A::U32(kvh as u32), A::U32(hd as u32), A::U32(rep as u32)],
        );
        if trace && (li == 0 || li == 10) {
            for (nm, b, exp) in [
                ("q_fx", &q_fx_b, "701a4c3f0de8e7f3"),
                ("k_fx_rep", &k_fx_b, "c4e828459aea5ee2"),
            ] {
                let hh = sha16(&b.download());
                println!("{tag} {nm} {hh}");
                if li == 0 {
                    assert_eq!(hh, exp, "{nm}");
                }
            }
        }
        // 6. q16(q/k/v)
        q16(&q_fx_b, n * qdim, n, qdim, &qa_b, &qs_b);
        q16(&k_fx_b, n * qdim, n, qdim, &ka_b, &ks_b);
        q16(&v_b, n * kvdim, n, kvdim, &va_b, &vs_b);
        if trace && (li == 0 || li == 10) {
            for (nm, b, exp) in [
                ("q16m", &qa_b, "e020563a5286fcd6"),
                ("k16m", &ka_b, "bca08d94eb4dc7d2"),
            ] {
                let hh = sha16(&b.download());
                println!("{tag} {nm} {hh}");
                if li == 0 {
                    assert_eq!(hh, exp, "{nm}");
                }
            }
        }
        // 7. scores
        gpu.launch(
            "scores",
            n * nh * n,
            256,
            &[A::P(qa_b.ptr), A::P(ka_b.ptr), A::P(qs_b.ptr), A::P(ks_b.ptr), A::P(sc_b.ptr), A::F64(sqrt_hd), A::F64(gain_f), A::U32(n as u32), A::U32(nh as u32), A::U32(hd as u32)],
        );
        // 8. softmax
        gpu.launch(
            "softmax",
            n * nh,
            64,
            &[A::P(sc_b.ptr), A::P(probs_b.ptr), A::P(chain_b.ptr), A::I64(log2e), A::U32(n as u32), A::U32(nh as u32)],
        );
        if trace && (li == 0 || li == 10) {
            let pr = sha16(&probs_b.download_n(n * 8));
            println!("{tag} probs_q0h0 {pr}");
            if li == 0 {
                assert_eq!(pr, "d14dd99905bc1986", "probs_q0h0");
            }
        }
        // 9. wsum
        gpu.launch(
            "wsum",
            n * qdim,
            256,
            &[A::P(probs_b.ptr), A::P(va_b.ptr), A::P(attn_b.ptr), A::U32(n as u32), A::U32(nh as u32), A::U32(kvh as u32), A::U32(hd as u32)],
        );
        if trace && (li == 0 || li == 10) {
            let hh = sha16(&attn_b.download());
            println!("{tag} attn_t {hh}");
            if li == 0 {
                assert_eq!(hh, "61bb80fd9f73b3b6", "attn_t");
            }
        }
        // 10. o_proj (mode 1) + 残差
        let vs_val = f64::from_le_bytes(vs_b.download().try_into().unwrap());
        gemm(&v_b, &attn_b, n, qdim, h_dim, 1, 1, &(pfx.clone() + "self_attn.o_proj.weight"), &x2_b, &o_out_b, vs_val, 0.0);
        addres(&x_b, &o_out_b, &x2_b, n * h_dim);
        std::mem::swap(&mut x_b, &mut x2_b);
        if trace && (li == 0 || li == 10) {
            let hh = sha16(&x_b.download());
            println!("{tag} x_attn {hh}");
            if li == 0 {
                assert_eq!(hh, "37ecaf603b2810f9", "x_attn");
            }
        }
        // 11. post_attention_layernorm → gate/up → silu·up → down → 残差
        norm(&x_b, &x_b, gain_bufs.get(&(pfx.clone() + "post_attention_layernorm.weight")).unwrap(), &h_b, n, h_dim, 1, 1);
        q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
        let stepa = f64::from_le_bytes(step_b.download().try_into().unwrap());
        gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.gate_proj.weight"), &g_rawb, &x2_b, 0.0, stepa);
        gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.up_proj.weight"), &u_rawb, &x2_b, 0.0, stepa);
        if trace && (li == 0 || li == 10) {
            for (nm, b, exp) in [
                ("g_raw", &g_rawb, "d72208467f185b25"),
                ("u_raw", &u_rawb, "a588892a141213d2"),
            ] {
                let hh = sha16(&b.download());
                println!("{tag} {nm} {hh}");
                if li == 0 {
                    assert_eq!(hh, exp, "{nm}");
                }
            }
        }
        gpu.launch(
            "silumul",
            n * inter,
            256,
            &[A::P(g_rawb.ptr), A::P(u_rawb.ptr), A::P(act_b.ptr), A::P(chain_b.ptr), A::I64(log2e), A::U32((n * inter) as u32)],
        );
        if trace && (li == 0 || li == 10) {
            let hh = sha16(&act_b.download());
            println!("{tag} act {hh}");
            if li == 0 {
                assert_eq!(hh, "b5094945b3575881", "act");
            }
        }
        gemm(&act_b, &act_b, n, inter, h_dim, 2, 1, &(pfx.clone() + "mlp.down_proj.weight"), &x2_b, &d_outb, 0.0, 0.0);
        addres(&x_b, &d_outb, &x2_b, n * h_dim);
        std::mem::swap(&mut x_b, &mut x2_b);
            if rec {
                let hh = sha16(&x_b.download());
                if let Some(t) = tape_sink.as_mut() {
                    t.push(hh.clone());
                }
                if trace && (li == 0 || li == 10) {
                    println!("{tag} x_mlp {hh}");
                    if li == 0 {
                        assert_eq!(hh, "e2e9dbfb52bce502", "x_mlp");
                    }
                }
            }
        }

        // ---- final norm + lm_head (mode 3)
        norm(&x_b, &x_b, gain_bufs.get("model.norm.weight").unwrap(), &h_b, n, h_dim, 1, 1);
        gemm(&h_b, &h_b, n, h_dim, vocab, 3, 0, "model.embed_tokens.weight", &logits_b, &logits_b, 0.0, 0.0);
    };

    let t0 = std::time::Instant::now();
    pass(Some(&mut tape));
    let secs = t0.elapsed().as_secs_f64();
    let lg = logits_b.download();
    let exp_logits = read(&dir.join("expected/logits.bin"));

    // 块界守卫与异步错误
    let err = u32::from_le_bytes(err_b.download().try_into().unwrap());
    ck(unsafe { cuCtxSynchronize() }, "cuCtxSynchronize");
    assert_eq!(err, 0, "fail-closed: gemm 块界守卫触发 (int32 分块越界)");

    println!("elapsed {secs:.2}s");
    let tape_ok = tape == exp_tape;
    println!(
        "tape {}/{} 层逐位: {}",
        tape.iter().zip(exp_tape.iter()).filter(|(a, b)| a == b).count(),
        exp_tape.len(),
        if tape_ok { "一致" } else { "分叉" }
    );
    if !tape_ok {
        for (i, (a, b)) in tape.iter().zip(exp_tape.iter()).enumerate() {
            if a != b {
                println!("  首个分歧层 {i}: got {a} vs exp {b}");
                break;
            }
        }
    }
    println!("logits 字节级: {}", if lg == exp_logits { "一致" } else { "分叉" });
    println!(
        "logits_top1[:4] = {}",
        {
            let mut v = Vec::new();
            for i in 0..4 {
                let row = &lg[i * vocab * 8..(i + 1) * vocab * 8];
                let mut best = (i64::MIN, 0usize);
                for (j, c) in row.chunks_exact(8).enumerate() {
                    let x = i64::from_le_bytes(c.try_into().unwrap());
                    if x > best.0 {
                        best = (x, j);
                    }
                }
                v.push(best.1);
            }
            format!(
                "{v:?} (exp {:?})",
                man["expected"]["logits_top1_first16"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .take(4)
                    .map(|x| x.as_i64().unwrap())
                    .collect::<Vec<_>>()
            )
        }
    );
    let ok = tape_ok && lg == exp_logits;
    println!("P2 0.6B 端到端 (CUDA/{dev_name}): {}", if ok { "PASS (位精确)" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }

    // ---- P3 基准 (仅在正确性门 PASS 后到达; 纯算零下载, warmup 一遍后计时)
    if bench {
        pass(None);
        ck(unsafe { cuCtxSynchronize() }, "bench warmup sync");
        gpu.prof_discard(); // 计时窗外的正确性跑/warmup 事件不进 profile
        let tb = std::time::Instant::now();
        for _ in 0..bench_reps {
            pass(None);
        }
        ck(unsafe { cuCtxSynchronize() }, "bench final sync");
        let dt = tb.elapsed().as_secs_f64();
        let err2 = u32::from_le_bytes(err_b.download().try_into().unwrap());
        assert_eq!(err2, 0, "fail-closed: bench 跑中块界守卫触发");
        println!(
            "P3 bench ({dev_name}): {bench_reps} passes x {n} tok prefill | {:.1} ms/pass | {:.0} tok/s",
            dt * 1000.0 / bench_reps as f64,
            (n as f64) * (bench_reps as f64) / dt
        );
        if profiling {
            let rows = gpu.prof_report();
            let ksum: f64 = rows.iter().map(|r| r.1).sum();
            let wall = dt * 1000.0;
            println!("P3 profile (device event clock, {bench_reps} passes):");
            for (k, t, c) in &rows {
                println!(
                    "  {k:<9} {t:>9.1} ms  {c:>6} calls  {:>5.1}%",
                    100.0 * t / ksum
                );
            }
            println!(
                "  kernel_sum {ksum:.1} ms | wall {wall:.1} ms | bubble {gap:.1} ms (host sync gaps: 每层 3 次标量 step/vs download)",
                gap = wall - ksum
            );
        }
    }
}
