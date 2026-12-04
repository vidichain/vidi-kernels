//! pow2 KAT gate (charter G1): case-by-case reconciliation against vectors/pow2-pcg64/kat.txt (110 cases).
//!
//! Each case checks 9 layers: entropy words / mixed pool / generate_state 8×u32 / 4×u64 /
//! u64↔u32 LE pairing self-consistency / PCG64 initial state+inc / raw next_u64 stream ×6 /
//! first 8 tokens / full sha256 of the prompt (384×i64 LE). Any layer mismatch fails closed
//! with exit code 1.

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use pow2_pcg64::{entropy_to_words_u32, prompt_from_seed, seedseq_full_trace, Pcg64};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn kat_path() -> PathBuf {
    if let Ok(p) = std::env::var("POW2_KAT") {
        return PathBuf::from(p);
    }
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vectors/pow2-pcg64/kat.txt"
    ))
}

struct Case {
    seed: [u8; 32],
    ew: Vec<u32>,
    pool: [u32; 4],
    g8: Vec<u32>,
    g4: [u64; 4],
    pcg_state: u128,
    pcg_inc: u128,
    raw: Vec<u64>,
    tok: Vec<i64>,
    sha: String,
}

fn parse_case(lines: &[&str]) -> Case {
    let mut seed_hex = String::new();
    let mut ew_n: usize = 0;
    let mut ew: Vec<u32> = Vec::new();
    let mut pool = [0u32; 4];
    let mut g8 = Vec::new();
    let mut g4 = [0u64; 4];
    let mut pcg_state = 0u128;
    let mut pcg_inc = 0u128;
    let mut raw = Vec::new();
    let mut tok = Vec::new();
    let mut sha = String::new();
    for l in lines {
        let t: Vec<&str> = l.split_whitespace().collect();
        match t[0] {
            "SEED" => {
                seed_hex = t[1].to_string();
                assert_eq!(t[1].len(), 64);
            }
            "EW" => {
                ew_n = t[1].parse().unwrap_or_else(|e| {
                    eprintln!("KAT EW count parse: {e}");
                    std::process::exit(1);
                });
                ew = t[2..]
                    .iter()
                    .map(|x| {
                        u32::from_str_radix(x, 16).unwrap_or_else(|e| {
                            eprintln!("KAT hex word parse: {e}");
                            std::process::exit(1);
                        })
                    })
                    .collect();
            }
            "POOL" => {
                for i in 0..4 {
                    pool[i] = u32::from_str_radix(t[1 + i], 16).unwrap_or_else(|e| {
                        eprintln!("KAT POOL hex parse: {e}");
                        std::process::exit(1);
                    });
                }
            }
            "G8" => {
                g8 = t[1..]
                    .iter()
                    .map(|x| {
                        u32::from_str_radix(x, 16).unwrap_or_else(|e| {
                            eprintln!("KAT hex word parse: {e}");
                            std::process::exit(1);
                        })
                    })
                    .collect();
            }
            "G4" => {
                for i in 0..4 {
                    g4[i] = u64::from_str_radix(t[1 + i], 16).unwrap_or_else(|e| {
                        eprintln!("KAT G4 hex parse: {e}");
                        std::process::exit(1);
                    });
                }
            }
            "PCG" => {
                pcg_state = u128::from_str_radix(t[1], 16).unwrap_or_else(|e| {
                    eprintln!("KAT PCG state hex parse: {e}");
                    std::process::exit(1);
                });
                pcg_inc = u128::from_str_radix(t[2], 16).unwrap_or_else(|e| {
                    eprintln!("KAT PCG inc hex parse: {e}");
                    std::process::exit(1);
                });
            }
            "RAW" => {
                raw = t[1..]
                    .iter()
                    .map(|x| {
                        u64::from_str_radix(x, 16).unwrap_or_else(|e| {
                            eprintln!("KAT RAW hex parse: {e}");
                            std::process::exit(1);
                        })
                    })
                    .collect();
            }
            "TOK" => {
                tok = t[1..]
                    .iter()
                    .map(|x| {
                        x.parse::<i64>().unwrap_or_else(|e| {
                            eprintln!("KAT TOK parse: {e}");
                            std::process::exit(1);
                        })
                    })
                    .collect();
            }
            "SHA" => {
                assert_eq!(t[1].len(), 64);
                sha = t[1].to_string();
            }
            "" | &_ => {}
        }
    }
    let seed_bytes = hex_bytes(&seed_hex);
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&seed_bytes);
    assert_eq!(ew.len(), ew_n, "EW count mismatch");
    assert_eq!(raw.len(), 6);
    assert_eq!(tok.len(), 8);
    Case {
        seed,
        ew,
        pool,
        g8,
        g4,
        pcg_state,
        pcg_inc,
        raw,
        tok,
        sha,
    }
}

fn hex_bytes(h: &str) -> Vec<u8> {
    (0..h.len() / 2)
        .map(|i| {
            u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap_or_else(|e| {
                eprintln!("hex parse: {e}");
                std::process::exit(1);
            })
        })
        .collect()
}

fn check(label: &str, idx: usize, what: &str, fail: &mut usize) {
    if !label.is_empty() {
        eprintln!("FAIL case#{idx}({label}) at {what}");
        *fail += 1;
    }
}

fn main() {
    let path = kat_path();
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", path.display());
        std::process::exit(2);
    });
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.starts_with('#') || line.is_empty() {
            continue;
        }
        cur.push(line);
        if line.starts_with("SHA ") {
            blocks.push(std::mem::take(&mut cur));
        }
    }
    assert_eq!(blocks.len(), 110, "expect 110 cases, got {}", blocks.len());

    let mut fail: usize = 0;
    let mut n_raw_checked = 0usize;
    for (i, b) in blocks.iter().enumerate() {
        let c = parse_case(b);
        let seed_hex: String = c.seed.iter().map(|x| format!("{x:02x}")).collect();

        // 1) entropy words
        let entropy = u64::from_le_bytes(c.seed[0..8].try_into().unwrap());
        let ew_calc = entropy_to_words_u32(entropy);
        let ok = ew_calc == c.ew;
        check(
            if ok { "" } else { &seed_hex },
            i,
            "entropy_words",
            &mut fail,
        );

        // 2-4) pool / g8 / g4
        let (pool_calc, g8_calc, g4_calc) = seedseq_full_trace(entropy);
        let ok = pool_calc == c.pool;
        check(if ok { "" } else { &seed_hex }, i, "pool", &mut fail);
        let ok = g8_calc == c.g8;
        check(if ok { "" } else { &seed_hex }, i, "g8", &mut fail);
        let ok = g4_calc == c.g4;
        check(if ok { "" } else { &seed_hex }, i, "g4", &mut fail);

        // 5) u64↔u32 LE pairing self-consistency (generate_state uint64 = uint32×2 LE view)
        let pair_ok = (0..4)
            .all(|k| g4_calc[k] == (g8_calc[2 * k] as u64) | ((g8_calc[2 * k + 1] as u64) << 32));
        check(
            if pair_ok { "" } else { &seed_hex },
            i,
            "g4_le_pairing",
            &mut fail,
        );

        // 6) PCG64 initial state/inc
        let pcg = Pcg64::from_seedseq_words(g4_calc);
        let (st, inc) = pcg.state_words();
        let ok = st == c.pcg_state && inc == c.pcg_inc;
        check(if ok { "" } else { &seed_hex }, i, "pcg_state", &mut fail);

        // 7) raw next_u64 stream ×6 (separate instance, so layers 8/9 still see the initial state)
        let mut pcg2 = Pcg64::from_seedseq_words(g4_calc);
        let mut ok = true;
        for k in 0..6 {
            if pcg2.next_u64() != c.raw[k] {
                ok = false;
            }
        }
        n_raw_checked += 6;
        check(if ok { "" } else { &seed_hex }, i, "raw_stream", &mut fail);

        // 8-9) prompt tokens + full sha256
        let toks = prompt_from_seed(&c.seed, 151936, 384);
        let ok = toks[..8] == c.tok[..];
        check(if ok { "" } else { &seed_hex }, i, "tok_head", &mut fail);
        let mut h = Sha256::new();
        for t in &toks {
            h.update(t.to_le_bytes());
        }
        let sha_calc: String = h.finalize().iter().map(|x| format!("{x:02x}")).collect();
        let ok = sha_calc == c.sha;
        check(
            if ok { "" } else { &seed_hex },
            i,
            "prompt_sha256",
            &mut fail,
        );
        if i == 0 {
            // u0 anchor: case #0 must also match the prompt_sha16 recorded in fixtures.json
            // (the generator already anchors it; printed here for a visible re-check)
            println!(
                "anchor#0 seed={} prompt_sha16={}",
                &seed_hex[..16],
                &sha_calc[..16]
            );
        }
    }

    if fail == 0 {
        println!("pow2 KAT G1: 110/110 PASS (9-layer each, raw_stream {n_raw_checked} draws)");
        println!("kat = {}", path.display());
    } else {
        eprintln!("pow2 KAT G1: {fail} FAIL layer(s) — fail-closed");
        std::process::exit(1);
    }
}
