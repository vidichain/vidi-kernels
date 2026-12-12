// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
//! b2c_tape — B1b-2c discriminator: run the CUDA Forward over the pack's OWN
//! ids and reconcile the per-layer x tape + final logits against the
//! manifest's oracle expected values. No wgsl involved, no miner involved:
//! if this fails, the CUDA forward is unfaithful to the oracle on its own
//! pack; if it passes, the wgsl-vs-cuda divergence lives in the input path.
//!
//! Run: cargo run --release -p kernels-cuda --bin b2c_tape -- <pack_dir>
use std::path::Path;

fn main() {
    let pack_arg = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: b2c_tape <pack_dir> [--prompt-seed <64hex>]");
        std::process::exit(1);
    });
    let pack = Path::new(&pack_arg);
    // Fail-closed exit face: every content divergence printed below must
    // turn the exit code non-zero. The bin is diagnostic, but its whole
    // output is a verdict — and scripted wrappers judge by exit code, so a
    // print-only divergence was a fail-open seam.
    let mut diverged = false;
    // optional: run over a seed-derived verify prompt instead of the pack ids
    // (the wgsl↔cuda reconciliation face — same prompt both arms, prompt_sha
    // proves identity)
    let prompt_seed_hex = std::env::args().nth(2).filter(|a| a == "--prompt-seed");
    let seed_arg = std::env::args().nth(3);
    // --trunc N: pack ids truncated to N (n-dependence probe — same input
    // prefix as the full pack run, deterministic kernels, only n differs)
    let trunc = std::env::args()
        .nth(2)
        .filter(|a| a == "--trunc")
        .and_then(|_| std::env::args().nth(3))
        .and_then(|v| v.parse::<usize>().ok());
    // --dump-l1 <path>: write the post-L0 hidden bytes (prompt-seed mode) for
    // the wgsl↔cuda element-level diff
    let dump_l1 = std::env::args()
        .nth(4)
        .filter(|a| a == "--dump-l1")
        .and_then(|_| std::env::args().nth(5));
    let man: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(pack.join("manifest.json")).unwrap_or_else(|e| {
            eprintln!("manifest: {e}");
            std::process::exit(1);
        }),
    )
    .unwrap_or_else(|e| {
        eprintln!("manifest json: {e}");
        std::process::exit(1);
    });
    let vocab = man["config"]["vocab"].as_u64().unwrap_or_else(|| {
        eprintln!("manifest config.vocab missing or not an unsigned integer");
        std::process::exit(1);
    }) as usize;
    let (ids, id_source) = match (prompt_seed_hex, seed_arg) {
        (Some(_), Some(hex)) if hex.len() == 64 => {
            let mut seed = [0u8; 32];
            for i in 0..32 {
                seed[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or_else(|e| {
                    eprintln!("prompt-seed hex: {e}");
                    std::process::exit(1);
                });
            }
            (
                pow2_pcg64::prompt_from_seed(&seed, vocab as u64, 384),
                format!("prompt_from_seed({hex})"),
            )
        }
        _ => {
            let ids_bytes = std::fs::read(pack.join("ids.i64.bin")).unwrap_or_else(|e| {
                eprintln!("ids file: {e}");
                std::process::exit(1);
            });
            #[allow(clippy::chunks_exact_to_as_chunks)] // keep-marked try_into defense below, 
            let mut v: Vec<i64> = ids_bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let src = if let Some(t) = trunc {
                v.truncate(t);
                format!("pack ids.i64.bin truncated to {t}")
            } else {
                "pack ids.i64.bin".to_string()
            };
            (v, src)
        }
    };
    println!(
        "pack {} n_tokens={} (manifest {}) vocab={vocab} ids={id_source}",
        pack.display(),
        ids.len(),
        man["n_tokens"]
    );

    let man_n = man["n_tokens"].as_u64().unwrap_or_else(|| {
        eprintln!("manifest n_tokens missing or not an unsigned integer");
        std::process::exit(1);
    }) as usize;
    let mut f = kernels_cuda::Forward::load(pack, man_n)
        .map_err(|e| {
            eprintln!("FATAL: Forward load: {e}");
            std::process::exit(3);
        })
        .unwrap();
    f.set_ids(&ids).unwrap_or_else(|e| {
        eprintln!("set_ids: {e}");
        std::process::exit(1);
    });
    let (lg, tape) = match f.logits_with_tape() {
        Ok(v) => v,
        Err(e) => {
            eprintln!("FATAL: logits_with_tape: {e}");
            std::process::exit(3);
        }
    };

    // ---- embed anchor (B1b-2c gate 5): rmsnorm+q16 are scale-invariant under
    // exact power-of-two row scaling, so the per-layer tape CANNOT see an
    // embed-scale bug. Pin the embed bits from the CPU oracle formula here:
    // x[t,j] = rne(w8[id_t, j] * s * GAIN), row-major i64 LE.
    let s_bytes = std::fs::read(pack.join("expected/pack/model.embed_tokens.weight.s.bin"))
        .unwrap_or_else(|e| {
            eprintln!("embed s: {e}");
            std::process::exit(1);
        });
    let s = f64::from_le_bytes(s_bytes[..8].try_into().unwrap());
    let h_dim = man["config"]["h"].as_u64().unwrap_or_else(|| {
        eprintln!("manifest config.h missing or not an unsigned integer");
        std::process::exit(1);
    }) as usize;
    let (cpu_hex, cpu_first) = {
        let w8 = std::fs::read(pack.join("expected/pack/model.embed_tokens.weight.w8.bin"))
            .unwrap_or_else(|e| {
                eprintln!("embed w8: {e}");
                std::process::exit(1);
            });
        const GAIN: f64 = 4096.0;
        let rne = |v: f64| -> i64 {
            let fl = v.floor();
            let d = v - fl;
            let fi = fl as i64;
            if d > 0.5 {
                fi + 1
            } else if d < 0.5 || fi % 2 == 0 {
                fi
            } else {
                fi + 1
            }
        };
        let mut first: Option<i64> = None;
        let mut hh = sha2::Sha256::new();
        use sha2::Digest;
        for (t, id) in ids.iter().enumerate() {
            let row = (*id as usize) * h_dim;
            for j in 0..h_dim {
                let v = rne(w8[row + j] as i8 as f64 * s * GAIN);
                if t == 0 && j == 0 {
                    first = Some(v);
                }
                hh.update(v.to_le_bytes());
            }
        }
        let d = hh.finalize();
        (
            d[..8]
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect::<String>(),
            first.unwrap(),
        )
    };
    let gpu_hex = f.x_in_hash16().unwrap_or_default();
    let gpu_first = f.x_in_first();
    println!("EMBED cpu_oracle={cpu_hex} first={cpu_first}");
    println!("EMBED gpu        ={gpu_hex} first={gpu_first}");
    if let Some(gb) = f.x_in_bytes() {
        // byte-level diff against the CPU oracle embed, element-wise (i64 LE)
        let mut diffs: u64 = 0;
        let mut first_diff_elem: Option<usize> = None;
        let n_elem = ids.len() * h_dim;
        let mut cpu_re = Vec::with_capacity(n_elem);
        {
            let w8 = std::fs::read(pack.join("expected/pack/model.embed_tokens.weight.w8.bin"))
                .unwrap_or_else(|e| {
                    eprintln!("embed w8: {e}");
                    std::process::exit(1);
                });
            const GAIN: f64 = 4096.0;
            let rne = |v: f64| -> i64 {
                let fl = v.floor();
                let d = v - fl;
                let fi = fl as i64;
                if d > 0.5 {
                    fi + 1
                } else if d < 0.5 || fi % 2 == 0 {
                    fi
                } else {
                    fi + 1
                }
            };
            for id in &ids {
                let row = (*id as usize) * h_dim;
                for j in 0..h_dim {
                    // w8 file bytes are SIGNED int8 — cast through i8 (a u8
                    // read turns 254 into +254 where the kernel sees -2)
                    cpu_re.push(rne(w8[row + j] as i8 as f64 * s * GAIN));
                }
            }
        }
        for e in 0..n_elem {
            let g = i64::from_le_bytes(gb[e * 8..e * 8 + 8].try_into().unwrap());
            if g != cpu_re[e] {
                diffs += 1;
                if first_diff_elem.is_none() {
                    first_diff_elem = Some(e);
                }
            }
        }
        println!(
            "EMBED diff elements: {diffs}/{n_elem} ({}%); first at elem {:?} cpu={:?} gpu={:?}",
            diffs as f64 * 100.0 / n_elem as f64,
            first_diff_elem,
            first_diff_elem.map(|e| cpu_re[e]),
            first_diff_elem.map(|e| i64::from_le_bytes(gb[e * 8..e * 8 + 8].try_into().unwrap())),
        );
        // diagnosis: first 8 elements side by side + where gpu[2]'s value sits
        // in the cpu array (row-shift detector) + the s table sanity
        for e in 0..8 {
            let g = i64::from_le_bytes(gb[e * 8..e * 8 + 8].try_into().unwrap());
            println!("  elem{e}: cpu={} gpu={}", cpu_re[e], g);
        }
        let g2 = i64::from_le_bytes(gb[2 * 8..3 * 8].try_into().unwrap());
        let pos = cpu_re.iter().position(|&v| v == g2);
        println!("  s={s} embed_w8_size={}", {
            std::fs::metadata(pack.join("expected/pack/model.embed_tokens.weight.w8.bin"))
                .map(|m| m.len())
                .unwrap_or(0)
        });
        println!("  gpu elem2 value {g2} first appears in cpu at elem {pos:?}");
    }
    if gpu_hex != cpu_hex && cpu_first != 0 {
        let r = gpu_first as f64 / cpu_first as f64;
        println!("EMBED MISMATCH: first-elem ratio gpu/cpu = {r:.6} (2^m scale test)");
        diverged = true;
    } else if gpu_hex == cpu_hex {
        println!("EMBED: bitwise SAME");
    }
    if let Some(path) = dump_l1 {
        if let Some(b) = f.tape0_bytes() {
            std::fs::write(&path, &b).unwrap_or_else(|e| {
                eprintln!("write tape0 dump: {e}");
                std::process::exit(1);
            });
            println!("L1 dump: {} bytes -> {path}", b.len());
        }
    }

    // The manifest-expected verdict below is only meaningful when the run
    // used the pack's own full ids; the --prompt-seed / --trunc modes exist
    // to probe OTHER inputs (the wgsl-cuda reconciliation face), where a
    // pack-expected comparison diverges by construction. Judge those modes
    // by the run completing + the printed prompt/dump faces, never by exit 1.
    let pack_compare = id_source == "pack ids.i64.bin";
    if !pack_compare {
        println!(
            "verdict: pack-expected comparison skipped (input-path probe mode: {id_source}) — judge via the prompt sha / dump diff"
        );
    }
    if pack_compare {
    let exp_tape: Vec<String> = man["expected"]["tape"]
        .as_array()
        .unwrap_or_else(|| {
            eprintln!("manifest expected.tape missing or not an array");
            std::process::exit(1);
        })
        .iter()
        .map(|v| {
            v.as_str()
                .unwrap_or_else(|| {
                    eprintln!("manifest expected.tape entry not a string");
                    std::process::exit(1);
                })
                .to_string()
        })
        .collect();
    println!(
        "tape entries: cuda={} oracle={}",
        tape.len(),
        exp_tape.len()
    );
    let mut first_bad: Option<usize> = None;
    for (i, h) in tape.iter().enumerate() {
        let same = exp_tape.get(i).map(|e| e == h).unwrap_or(false);
        println!(
            "L{} x_mlp cuda={h} oracle={} {}",
            i + 1,
            exp_tape.get(i).map(|s| s.as_str()).unwrap_or("<none>"),
            if same { "ORACLE-SAME" } else { "ORACLE-DIFF" }
        );
        if !same && first_bad.is_none() {
            first_bad = Some(i + 1);
        }
    }
    match first_bad {
        None => println!("TAPE: all layers ORACLE-SAME"),
        Some(l) => {
            println!("TAPE: first diverging layer = L{l}");
            diverged = true;
        }
    }

    let exp_logits = std::fs::read(pack.join("expected/logits.bin")).unwrap_or_else(|e| {
        eprintln!("expected logits: {e}");
        std::process::exit(1);
    });
    if lg.len() * 8 != exp_logits.len() {
        println!(
            "LOGITS: size mismatch cuda={}B oracle={}B",
            lg.len() * 8,
            exp_logits.len()
        );
        diverged = true;
    } else {
        let mut logit_diff_row: Option<usize> = None;
        let mut diff_count: u64 = 0;
        for (i, v) in lg.iter().enumerate() {
            if exp_logits[i * 8..i * 8 + 8] != v.to_le_bytes() {
                diff_count += 1;
                if logit_diff_row.is_none() {
                    logit_diff_row = Some(i / vocab);
                }
            }
        }
        match logit_diff_row {
            None => println!("LOGITS: bitwise ORACLE-SAME ({diff_count} diffs)"),
            Some(r) => {
                println!(
                    "LOGITS: DIFF first at row {r} ({}/{}) elements differ",
                    diff_count,
                    lg.len()
                );
                diverged = true;
            }
        }
    }
    }

    if diverged {
        eprintln!("b2c_tape: FAIL — content divergence detected (exit 1)");
        std::process::exit(1);
    }
}
