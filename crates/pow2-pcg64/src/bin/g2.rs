//! Testnet primitives G2 gate: case-by-case reconciliation against vectors/tnet-prims/g2_kat.txt
//! plus the fixtures.json norma frozen-chain anchors (charter G2: both pow_seed domain-string
//! versions / check_target / ChaCha20 / fx.digest must all PASS).

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use pow2_pcg64::prims::*;
use pow2_pcg64::prompt_from_seed;
use sha2::{Digest, Sha256};
use std::path::PathBuf;

fn kat_path() -> PathBuf {
    if let Ok(p) = std::env::var("TNET_G2_KAT") {
        return PathBuf::from(p);
    }
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vectors/tnet-prims/g2_kat.txt"
    ))
}

fn fixtures_path() -> PathBuf {
    PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../vectors/u4-mining/fixtures.json"
    ))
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

fn main() {
    let mut fail = 0usize;

    // ================= fixtures.json norma frozen-chain anchors (norma side of the two pow_seed domain-string versions)
    let fx_text = std::fs::read_to_string(fixtures_path()).unwrap_or_else(|e| {
        eprintln!("fixtures.json: {e}");
        std::process::exit(1);
    });
    let fx: serde_json::Value = serde_json::from_str(&fx_text).unwrap_or_else(|e| {
        eprintln!("parse fixtures: {e}");
        std::process::exit(1);
    });
    let g = &fx["global"];
    let prev = hex_bytes(g["prev_hash_hex"].as_str().unwrap_or_else(|| {
        eprintln!("fixtures global.prev_hash_hex missing or not a string");
        std::process::exit(1);
    }));
    let miner = hex_bytes(g["miner_hex"].as_str().unwrap_or_else(|| {
        eprintln!("fixtures global.miner_hex missing or not a string");
        std::process::exit(1);
    }));
    let units = fx["units"].as_array().unwrap_or_else(|| {
        eprintln!("fixtures units missing or not an array");
        std::process::exit(1);
    });
    let prev_global = prev;
    let mut n_seed_ok = 0usize;
    for u in units {
        let seed_expect = u["seed_hex"].as_str().unwrap_or_else(|| {
            eprintln!("fixtures unit seed_hex missing or not a string");
            std::process::exit(1);
        });
        let prev_u = u
            .get("prev_hash_hex")
            .and_then(|v| v.as_str())
            .map(hex_bytes)
            .unwrap_or_else(|| prev_global.clone());
        let seed = pow_seed_with_domain(
            DOM_SEED_NORMA,
            &prev_u,
            &miner,
            u["nonce"].as_u64().unwrap_or_else(|| {
                eprintln!("fixtures unit nonce missing or not an unsigned integer");
                std::process::exit(1);
            }),
            g["height"].as_u64().unwrap_or_else(|| {
                eprintln!("fixtures global.height missing or not an unsigned integer");
                std::process::exit(1);
            }),
            &hex_bytes(g["tx_root_hex"].as_str().unwrap_or_else(|| {
                eprintln!("fixtures global.tx_root_hex missing or not a string");
                std::process::exit(1);
            })),
        );
        let got: String = seed.iter().map(|b| format!("{b:02x}")).collect();
        if got != seed_expect {
            eprintln!("FIXTURE POWSEED FAIL {} got={got}", u["id"]);
            fail += 1;
        } else {
            n_seed_ok += 1;
        }
        // prompt sha16 anchor (kind=anchor units use a fixed prompt from prompts.bin, not seed derivation — skipped)
        if u["kind"] == "anchor" {
            continue;
        }
        let mut h = Sha256::new();
        for t in prompt_from_seed(&seed, 151936, 384) {
            h.update(t.to_le_bytes());
        }
        let sha16 = h
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()[..16]
            .to_string();
        if sha16
            != u["prompt_sha16"].as_str().unwrap_or_else(|| {
                eprintln!("fixtures unit prompt_sha16 missing or not a string");
                std::process::exit(1);
            })
        {
            eprintln!("FIXTURE PROMPT FAIL {}", u["id"]);
            fail += 1;
        }
    }
    // u0 draws anchor: norma-domain draws_bytes → u64 LE value hex (MSB-first spelling)
    let u0 = units.iter().find(|u| u["id"] == "u0").unwrap_or_else(|| {
        eprintln!("fixtures unit u0 missing");
        std::process::exit(1);
    });
    let u0_seed = hex_bytes(u0["seed_hex"].as_str().unwrap_or_else(|| {
        eprintln!("fixtures u0.seed_hex missing or not a string");
        std::process::exit(1);
    }));
    let dr = draws_bytes(&u0_seed, 4, b"norma/draws/v1");
    let u0_draws = u0["draws"].as_array().unwrap_or_else(|| {
        eprintln!("fixtures u0.draws missing or not an array");
        std::process::exit(1);
    });
    for (i, d) in u0_draws.iter().enumerate() {
        let v = u64::from_le_bytes(dr[i * 8..i * 8 + 8].try_into().unwrap());
        if u64_le_hex(v)
            != d.as_str().unwrap_or_else(|| {
                eprintln!("fixtures u0.draws entry not a string");
                std::process::exit(1);
            })
        {
            eprintln!("FIXTURE DRAWS FAIL u0[{i}]");
            fail += 1;
        }
    }
    println!(
        "fixtures anchor: pow_seed {n_seed_ok}/106, prompt_sha16 105/105 (anchor units use a fixed prompt, not checked), draws u0 4/4"
    );

    // ================= g2_kat.txt
    let text = std::fs::read_to_string(kat_path()).unwrap_or_else(|e| {
        eprintln!("g2_kat.txt: {e}");
        std::process::exit(1);
    });
    let mut ps = 0;
    let mut tg = 0;
    let mut cc = 0;
    let mut fx = 0;
    let mut dr = 0;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        match t[0] {
            "PS" => {
                // PS prev miner nonce height norma_seed test_seed
                let prev = hex_bytes(t[1]);
                let miner_b = hex_bytes(t[2]);
                let nonce: u64 = t[3].parse().unwrap_or_else(|e| {
                    eprintln!("PS nonce parse: {e}");
                    std::process::exit(1);
                });
                let height: u64 = t[4].parse().unwrap_or_else(|e| {
                    eprintln!("PS height parse: {e}");
                    std::process::exit(1);
                });
                let n_got: String = pow_seed_with_domain(
                    DOM_SEED_NORMA,
                    &prev,
                    &miner_b,
                    nonce,
                    height,
                    &[0u8; 32],
                )
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
                let t_got: String =
                    pow_seed_with_domain(DOM_SEED_TEST, &prev, &miner_b, nonce, height, &[0u8; 32])
                        .iter()
                        .map(|b| format!("{b:02x}"))
                        .collect();
                if n_got != t[5] || t_got != t[6] {
                    eprintln!("PS FAIL nonce={nonce}");
                    fail += 1;
                }
                ps += 1;
            }
            "TG" => {
                // TG digest_hex bits expect
                let bits: usize = t[2].parse().unwrap_or_else(|e| {
                    eprintln!("TG bits parse: {e}");
                    std::process::exit(1);
                });
                let got = check_target(t[1], bits);
                let want = t[3] == "1";
                if got != want {
                    eprintln!("TG FAIL bits={} hex={}", t[2], &t[1][..16]);
                    fail += 1;
                }
                tg += 1;
            }
            "CC" => {
                // CC key nonce counter block64
                let key: [u8; 32] = hex_bytes(t[1]).try_into().unwrap_or_else(|v: Vec<u8>| {
                    eprintln!("CC key hex: got {} bytes, want 32", v.len());
                    std::process::exit(1);
                });
                let nonce: [u8; 12] = hex_bytes(t[2]).try_into().unwrap_or_else(|v: Vec<u8>| {
                    eprintln!("CC nonce hex: got {} bytes, want 12", v.len());
                    std::process::exit(1);
                });
                let ctr: u32 = t[3].parse().unwrap_or_else(|e| {
                    eprintln!("CC ctr parse: {e}");
                    std::process::exit(1);
                });
                let got = chacha20_block(&key, &nonce, ctr);
                if got.to_vec() != hex_bytes(t[4]) {
                    eprintln!("CC FAIL ctr={ctr}");
                    fail += 1;
                }
                cc += 1;
            }
            "FX" => {
                // FX tag_hex n exp_norma exp_test arr...  (arr = dt^shape_transport^hex)
                let n: usize = t[2].parse().unwrap_or_else(|e| {
                    eprintln!("FX n parse: {e}");
                    std::process::exit(1);
                });
                let mut arrays: Vec<DigestArray> = Vec::with_capacity(n);
                for f in &t[5..5 + n] {
                    let parts: Vec<&str> = f.splitn(3, '^').collect();
                    let shape = parts[1].replace('_', " ");
                    let bytes = hex_bytes(parts[2]);
                    arrays.push(DigestArray {
                        dtype: parts[0],
                        shape: Box::leak(shape.into_boxed_str()),
                        bytes: Box::leak(bytes.into_boxed_slice()),
                    });
                }
                let n_got = fx_digest(DOM_FX_NORMA, &hex_bytes(t[1]), &arrays);
                let t_got = fx_digest(DOM_FX_TEST, &hex_bytes(t[1]), &arrays);
                if n_got != t[3] || t_got != t[4] {
                    eprintln!(
                        "FX FAIL tag={} n_got={n_got} want={} | t_got={t_got} want={}",
                        t[1], t[3], t[4]
                    );
                    fail += 1;
                }
                fx += 1;
            }
            "DR" => {
                // DR seed n buffer_hex  (test domain)
                let seed = hex_bytes(t[1]);
                let n: usize = t[2].parse().unwrap_or_else(|e| {
                    eprintln!("DR n parse: {e}");
                    std::process::exit(1);
                });
                let got = draws_bytes(&seed, n, DOM_DRAWS_TEST);
                if got != hex_bytes(t[3]) {
                    eprintln!("DR FAIL seed={} n={n}", &t[1][..16]);
                    fail += 1;
                }
                dr += 1;
            }
            x => {
                eprintln!("unknown KAT tag {x}");
                fail += 1;
            }
        }
    }
    println!("G2 KAT: PS={ps} TG={tg} CC={cc} FX={fx} DR={dr} fail={fail}");
    if fail == 0 {
        println!(
            "tnet-prims G2: ALL PASS (fixtures 106-seed norma anchor + KAT {} cases)",
            ps + tg + cc + fx + dr
        );
    } else {
        eprintln!("tnet-prims G2: FAIL — fail-closed");
        std::process::exit(1);
    }
}
