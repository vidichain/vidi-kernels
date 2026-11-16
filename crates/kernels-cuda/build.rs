//! build.rs — nvcc 编译 kernels.cu → kernels.cubin (纯设备编译, 驱动 API 加载)
//! =========================================================================
//! 环境要求 (本机已实测):
//!   - nvcc ≥ 12.8 (sm_120 需; 本机 13.4)
//!   - vcvars64.bat (nvcc 即便 -cubin 也要求 cl.exe 在 PATH)
//!   - cuda.lib (驱动 API 导入库) → 链接 nvcuda.dll
//! 输出: OUT_DIR/kernels.cubin (sm_89 + sm_120 双 SASS)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

// nvcc spawn 按编译期门控拆分 (cfg!() 运行时布尔两个分支都要过类型检查,
// Linux 上 raw_arg 不存在 → E0599;2026-11-11 3090-lab 首个 Linux 构建抓到):
// Windows: cmd /C 包 vcvars64 注入 cl.exe; raw_arg 原样传参不做引号转义
// (args() 会把内层引号变 \" 导致 cmd 报 not recognized —— 之前的静默失败根源)。
#[cfg(windows)]
fn spawn_nvcc(nvcc: &Path, vcvars: &Path, gencode: &str, out: &Path, src: &Path) -> std::process::Output {
    let cmd = format!(
        r#"call "{}" && "{}" -cubin -O3 --fmad=false -std=c++17 -gencode {gencode} -o "{}" "{}""#,
        vcvars.display(),
        nvcc.display(),
        out.display(),
        src.display()
    );
    Command::new("cmd")
        .raw_arg("/C")
        .raw_arg(&cmd)
        .output()
        .expect("spawn cmd for nvcc")
}

#[cfg(not(windows))]
fn spawn_nvcc(nvcc: &Path, _vcvars: &Path, gencode: &str, out: &Path, src: &Path) -> std::process::Output {
    Command::new(nvcc)
        .args(["-cubin", "-O3", "--fmad=false", "-std=c++17", "-gencode", gencode, "-o"])
        .arg(out)
        .arg(src)
        .output()
        .expect("spawn nvcc")
}

fn find_vcvars() -> Option<PathBuf> {
    if let Ok(p) = env::var("VCVARS64_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    // vswhere 优先 (装在哪都能找到)
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    if vswhere.exists() {
        if let Ok(out) = Command::new(vswhere)
            .args(["-latest", "-products", "*", "-property", "installationPath"])
            .output()
        {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                cands.push(PathBuf::from(s).join("VC/Auxiliary/Build/vcvars64.bat"));
            }
        }
    }
    cands.push(PathBuf::from(
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ));
    for ed in ["BuildTools", "Community", "Professional", "Enterprise"] {
        cands.push(PathBuf::from(format!(
            r"C:\Program Files\Microsoft Visual Studio\2022\{ed}\VC\Auxiliary\Build\vcvars64.bat"
        )));
    }
    cands.into_iter().find(|p| p.exists())
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("NVCC") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if let Ok(p) = env::var("CUDA_PATH") {
        for exe in ["bin/nvcc.exe", "bin/nvcc"] {
            let pb = PathBuf::from(&p).join(exe);
            if pb.exists() {
                return Some(pb);
            }
        }
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        for v in ["v13.4", "v13.3", "v13.2", "v13.1", "v13.0", "v12.8"] {
            cands.push(PathBuf::from(format!(
                r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\{v}\bin\nvcc.exe"
            )));
        }
    } else {
        cands.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
        for v in ["13.4", "13.3", "13.2", "13.1", "13.0", "12.9", "12.8"] {
            cands.push(PathBuf::from(format!("/usr/local/cuda-{v}/bin/nvcc")));
        }
        cands.push(PathBuf::from("/usr/bin/nvcc"));
    }
    cands.into_iter().find(|p| p.exists())
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("kernels.cu");
    println!("cargo:rerun-if-changed=kernels.cu");
    println!("cargo:rerun-if-env-changed=VCVARS64_PATH");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let nvcc = find_nvcc().unwrap_or_else(|| {
        panic!(
            "fail-closed: 找不到 nvcc。设置 CUDA_PATH 或 NVCC, 或安装 CUDA toolkit >= 12.8 (sm_120 需要)"
        )
    });
    // Windows: nvcc 需要 cl.exe 在 PATH → vcvars64.bat 注入; Linux: nvcc 直接可用
    let vcvars = if cfg!(target_os = "windows") {
        find_vcvars().unwrap_or_else(|| {
            panic!("fail-closed: 找不到 vcvars64.bat (nvcc 需要 cl.exe)。设置 VCVARS64_PATH")
        })
    } else {
        PathBuf::new()
    };

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out89 = out_dir.join("kernels_sm89.cubin");
    let out120 = out_dir.join("kernels_sm120.cubin");

    // -cubin 不支持多 gencode → 按架构各出一份, 运行时按设备 CC 选择
    for (arch, out) in [("89", &out89), ("120", &out120)] {
        let gencode = format!("arch=compute_{arch},code=sm_{arch}");
        let res = spawn_nvcc(&nvcc, &vcvars, &gencode, &out, &src);
        if !res.status.success() {
            eprintln!("--- nvcc stdout ---\n{}", String::from_utf8_lossy(&res.stdout));
            eprintln!("--- nvcc stderr ---\n{}", String::from_utf8_lossy(&res.stderr));
            panic!("fail-closed: nvcc 编译 kernels.cu (sm_{arch}) 失败 (status {})", res.status);
        }
        assert!(out.exists(), "nvcc 输出缺失: {}", out.display());
    }

    // 链接: Windows FFI 走 raw-dylib 直连 nvcuda.dll, 零链接期依赖 (CUDA 13 的
    // cuda.lib 是 GetProcAddress 垫片); Linux 链 toolkit stubs 的 libcuda.so,
    // 运行时由 ldconfig 解析到真实驱动库 libcuda.so.1
    if cfg!(target_os = "linux") {
        let cuda_root = nvcc.parent().unwrap().parent().unwrap().to_path_buf();
        let stubs = cuda_root.join("lib64").join("stubs");
        if stubs.exists() {
            println!("cargo:rustc-link-search=native={}", stubs.display());
        }
        println!("cargo:rustc-link-lib=dylib=cuda");
    }
    println!("cargo:rustc-env=P2_CUBIN_SM89={}", out89.display());
    println!("cargo:rustc-env=P2_CUBIN_SM120={}", out120.display());
}
