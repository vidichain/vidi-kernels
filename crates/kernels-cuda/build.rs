//! build.rs — nvcc compiles kernels.cu → kernels.cubin (device-only compilation, loaded via the driver API)
//! =========================================================================
//! Environment requirements (verified on this machine):
//!   - nvcc ≥ 12.8 (needed for sm_120; this machine has 13.4)
//!   - vcvars64.bat (nvcc requires cl.exe on PATH even for -cubin)
//!   - cuda.lib (driver API import library) → links against nvcuda.dll
//!
//! Output: OUT_DIR/kernels.cubin (per-arch SASS: sm_86 + sm_89 + sm_120, selected at runtime by device CC)

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use std::env;
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

// nvcc spawning is split by compile-time gating (both branches of the cfg!() runtime bool must type-check;
// raw_arg does not exist on Linux → E0599; caught in the first Linux build, 2026-11-11):
// Windows: cmd /C wraps vcvars64 to inject cl.exe; raw_arg passes arguments verbatim without quote escaping
// (args() would turn the inner quotes into \" and make cmd report "not recognized" — the root cause of the earlier silent failure).
#[cfg(windows)]
fn spawn_nvcc(
    nvcc: &Path,
    vcvars: &Path,
    gencode: &str,
    out: &Path,
    src: &Path,
) -> std::process::Output {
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
        .unwrap_or_else(|e| {
            eprintln!("spawn cmd for nvcc: {e}");
            std::process::exit(1);
        })
}

#[cfg(not(windows))]
fn spawn_nvcc(
    nvcc: &Path,
    _vcvars: &Path,
    gencode: &str,
    out: &Path,
    src: &Path,
) -> std::process::Output {
    Command::new(nvcc)
        .args([
            "-cubin",
            "-O3",
            "--fmad=false",
            "-std=c++17",
            "-gencode",
            gencode,
            "-o",
        ])
        .arg(out)
        .arg(src)
        .output()
        .unwrap_or_else(|e| {
            eprintln!("spawn nvcc: {e}");
            std::process::exit(1);
        })
}

fn find_vcvars() -> Option<PathBuf> {
    if let Ok(p) = env::var("VCVARS64_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let mut cands: Vec<PathBuf> = Vec::new();
    // prefer vswhere (finds the installation wherever it lives)
    let vswhere =
        Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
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

/// KR-13 (6): parse a "major.minor[.patch]" version into its first two
/// components. Used to gate the toolkit at build time.
fn parse_mm(s: &str) -> Option<(u32, u32)> {
    let mut it = s.trim().split('.');
    let major = it.next()?.trim().parse::<u32>().ok()?;
    let minor = it.next()?.trim().parse::<u32>().ok()?;
    Some((major, minor))
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("NVCC") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    // Prefer the newest installed toolkit: nvcc minor versions are pinned by
    // the TOOLKIT_PIN gate below, and a stale hardcoded candidate list — or a
    // stale CUDA_PATH left behind by an older installer — would silently pick
    // an old compiler and fail the build at the pin instead. Explicit NVCC
    // wins, then the highest-version scan, then CUDA_PATH as a fallback.
    let mut cands: Vec<PathBuf> = Vec::new();
    if cfg!(target_os = "windows") {
        let root = PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        let mut vers: Vec<(u32, u32, PathBuf)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&root) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let rest = name.strip_prefix('v').unwrap_or(&name);
                let mut it = rest.split('.');
                let major = it.next().and_then(|s| s.parse::<u32>().ok());
                let minor = it.next().and_then(|s| s.parse::<u32>().ok());
                let nvcc = e.path().join(r"bin\nvcc.exe");
                if let (Some(a), Some(b)) = (major, minor) {
                    if nvcc.exists() {
                        vers.push((a, b, nvcc));
                    }
                }
            }
        }
        vers.sort_by(|x, y| y.0.cmp(&x.0).then(y.1.cmp(&x.1)));
        cands.extend(vers.into_iter().map(|(_, _, p)| p));
        cands.push(PathBuf::from(
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\bin\nvcc.exe",
        ));
    } else {
        cands.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
        let mut vers: Vec<(u32, u32, PathBuf)> = Vec::new();
        if let Ok(rd) = std::fs::read_dir("/usr/local") {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                let rest = name.strip_prefix("cuda-").unwrap_or("");
                let mut it = rest.split('.');
                let major = it.next().and_then(|s| s.parse::<u32>().ok());
                let minor = it.next().and_then(|s| s.parse::<u32>().ok());
                let nvcc = e.path().join("bin/nvcc");
                if let (Some(a), Some(b)) = (major, minor) {
                    if nvcc.exists() {
                        vers.push((a, b, nvcc));
                    }
                }
            }
        }
        vers.sort_by(|x, y| y.0.cmp(&x.0).then(y.1.cmp(&x.1)));
        cands.extend(vers.into_iter().map(|(_, _, p)| p));
        cands.push(PathBuf::from("/usr/bin/nvcc"));
    }
    if let Ok(p) = env::var("CUDA_PATH") {
        for exe in ["bin/nvcc.exe", "bin/nvcc"] {
            let pb = PathBuf::from(&p).join(exe);
            if pb.exists() {
                // fallback AFTER the version scan — an early return here let a
                // stale installer CUDA_PATH (13.4) outrank the pinned 13.5
                cands.push(pb);
                break;
            }
        }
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
        eprintln!(
            "fail-closed: nvcc not found. Set CUDA_PATH or NVCC, or install CUDA toolkit >= 12.8 (required for sm_120)"
        );
        std::process::exit(1);
    });
    // Windows: nvcc needs cl.exe on PATH → inject via vcvars64.bat; Linux: nvcc works directly
    let vcvars = if cfg!(target_os = "windows") {
        find_vcvars().unwrap_or_else(|| {
            eprintln!("fail-closed: vcvars64.bat not found (nvcc needs cl.exe). Set VCVARS64_PATH");
            std::process::exit(1);
        })
    } else {
        PathBuf::new()
    };

    // KR-13 (5): track the toolchain inputs, not just kernels.cu. A retoolkit /
    // vcvars move / NVCC override must rebuild the cubins and refresh the
    // provenance file, else the bytes on disk would describe a compiler that
    // no longer runs.
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed={}", nvcc.display());
    if cfg!(target_os = "windows") {
        println!("cargo:rerun-if-changed={}", vcvars.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let out86 = out_dir.join("kernels_sm86.cubin");
    let out89 = out_dir.join("kernels_sm89.cubin");
    let out120 = out_dir.join("kernels_sm120.cubin");

    // The ONE nvcc discovery lives in this file — capture the
    // toolchain banner next to the cubins so the release manifest can pin the
    // toolkit without a second discovery implementation (deploy_pkg only READS
    // this file). Defensive parse: an unexpected banner yields "unknown"
    // values, never a panic — provenance is metadata, the compile is the gate.
    let banner = Command::new(&nvcc)
        .arg("--version")
        .output()
        .ok()
        .map(|v| String::from_utf8_lossy(&v.stdout).trim().to_string())
        .unwrap_or_default();
    let pick = |needle: &str| {
        banner
            .lines()
            .find(|l| l.contains(needle))
            .map(|l| l.trim().to_string())
            .unwrap_or_default()
    };
    let rel = pick("release "); // banner line: "Cuda compilation tools, release 13.4, V13.4.59"
    let toolkit = rel
        .split("release ")
        .nth(1)
        .and_then(|r| r.split(',').next())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let vnum = rel
        .split(", ")
        .find(|s| s.starts_with('V'))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let build = pick("Build ")
        .strip_prefix("Build ")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());

    // KR-13 (6): compile-time fail-closed toolkit gate. The arch table below
    // emits sm_120, which requires CUDA >= 12.8; an older toolkit, or a banner
    // whose release and V-version disagree, must stop the build instead of
    // producing a cubin the target GPU cannot load. Provenance is still
    // written below (the metadata is the record, the gate is the compile).
    let required = (12u32, 8u32);
    let toolkit_v = parse_mm(&toolkit);
    let banner_v = parse_mm(vnum.trim_start_matches('V'));
    match (toolkit_v, banner_v) {
        (Some(t), Some(b)) => {
            if t != b {
                eprintln!(
                    "fail-closed: nvcc banner version mismatch: release {} vs {}",
                    toolkit, vnum
                );
                std::process::exit(1);
            }
            if t < required {
                eprintln!(
                    "fail-closed: CUDA toolkit {}.{} < required {}.{} (sm_120 needs >= 12.8)",
                    t.0, t.1, required.0, required.1
                );
                std::process::exit(1);
            }
            // Toolkit pin (2026-12-17): nvcc minor versions emit materially
            // different SASS from identical source and flags — 13.4-Windows vs
            // 13.5-Linux diverge on k_gemm_i8 (operator count doubles) and
            // k_softmax (signed-shift structure), and only the 13.5 build's
            // results match the CPU canonical (the 2026-12-17 envelope oracle
            // verdict). A cubin built by any other minor version produces
            // receipts that bit-exact recompute rejects. Bump BOTH pins
            // together (this gate and the release manifest) after re-verifying
            // the cross-compiler SASS alignment on the new version.
            const TOOLKIT_PIN: &str = "13.5";
            if toolkit != TOOLKIT_PIN {
                eprintln!(
                    "fail-closed: CUDA toolkit pin violated: found {toolkit}, expected {TOOLKIT_PIN}.x — nvcc minor versions emit different SASS from identical source and flags (2026-12-17 mainnet incident); build with the pinned toolkit or bump both pins together"
                );
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!(
                "fail-closed: cannot parse CUDA toolkit version from the nvcc banner (release='{}', nvcc='{}')",
                toolkit, vnum
            );
            std::process::exit(1);
        }
    }

    let arches = ["86", "89", "120"]
        .iter()
        .map(|a| format!("sm_{a}"))
        .collect::<Vec<_>>()
        .join(","); // the same table the compile loop below consumes
    std::fs::write(
        out_dir.join("kernels_cuda_provenance.txt"),
        format!("toolkit={toolkit}\nnvcc={vnum}\nbuild={build}\narches={arches}\nfmad=false\n"),
    )
    .unwrap_or_else(|e| {
        eprintln!("write kernels_cuda_provenance.txt: {e}");
        std::process::exit(1);
    });

    // -cubin does not support multiple gencodes → emit one per architecture, select at runtime by device CC
    // sm_86 is required by the 30-series GPU host (RTX 3060), the third testnet node.
    for (arch, out) in [("86", &out86), ("89", &out89), ("120", &out120)] {
        let gencode = format!("arch=compute_{arch},code=sm_{arch}");
        let res = spawn_nvcc(&nvcc, &vcvars, &gencode, out, &src);
        if !res.status.success() {
            eprintln!(
                "--- nvcc stdout ---\n{}",
                String::from_utf8_lossy(&res.stdout)
            );
            eprintln!(
                "--- nvcc stderr ---\n{}",
                String::from_utf8_lossy(&res.stderr)
            );
            eprintln!(
                "fail-closed: nvcc failed to compile kernels.cu (sm_{arch}) (status {})",
                res.status
            );
            std::process::exit(1);
        }
        assert!(out.exists(), "nvcc output missing: {}", out.display());
    }

    // Linking: Windows uses raw-dylib to nvcuda.dll (zero link-time CUDA
    // dependency). Linux links NOTHING at build time since the driver_api
    // dlopen face: the binary carries no libcuda.so.1 dependency and runs on
    // machines without an NVIDIA driver.
    // Embed the cubins at compile time: a byte-copied fleet exe must not carry
    // build-machine absolute paths (B1b-3: mine_8b_net.exe master→221 copy
    // panicked on the missing OUT_DIR path). The bridge file uses relative
    // include_bytes!, resolved inside OUT_DIR at compile time; the binary is
    // then self-contained.
    let bridge = "// @generated by build.rs - cubins embedded at compile time\n\
         // (B1b-3: byte-copied fleet exes cannot reference build-machine paths)\n\
         pub static CUBIN_SM86: &[u8] = include_bytes!(\"kernels_sm86.cubin\");\n\
         pub static CUBIN_SM89: &[u8] = include_bytes!(\"kernels_sm89.cubin\");\n\
         pub static CUBIN_SM120: &[u8] = include_bytes!(\"kernels_sm120.cubin\");\n".to_string();
    std::fs::write(out_dir.join("cubins.rs"), bridge).unwrap_or_else(|e| {
        eprintln!("write cubins bridge: {e}");
        std::process::exit(1);
    });
}
