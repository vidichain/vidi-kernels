//! 测试网 v0 共享基元 — mine_8b.rs 移植段逐字复制（冻结件
//! `crates/kernels-wgsl/src/bin/mine_8b.rs`，2026-11-16 指纹在册），仅域串字节替换，
//! 每处替换注记。charter 测试网 §3 纪律：判定环代码逐字，域串替换逐处注记。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
use sha2::{Digest, Sha256};

/// 测试网 v0 域分隔串（charter §1；生产 `vidi/*` 归创世拍板，spike `norma/*` 冻结不碰）
pub const DOM_SEED_TEST: &[u8] = b"vidi/test/v0/pow/seed/v1";
pub const DOM_DRAWS_TEST: &[u8] = b"vidi/test/v0/draws/v1";
pub const DOM_FX_TEST: &[u8] = b"vidi/test/v0/fx/v1|";
/// G2 对账用：官方 spike 域（KAT 的 norma 孪生列）
pub const DOM_SEED_NORMA: &[u8] = b"norma/pow/seed/v1";
pub const DOM_FX_NORMA: &[u8] = b"norma/fx/v1|";

fn hex64(out: [u8; 32]) -> String {
    out.iter().map(|b| format!("{b:02x}")).collect()
}

/// 【域串替换注记】mine_8b.rs:1230 `pow_seed`，b"norma/pow/seed/v1" → `domain` 参数
/// （= mining.py::pow_seed 逐字结构：prev|miner|nonce u64LE|tx_root|height u64LE）。
pub fn pow_seed_with_domain(
    domain: &[u8],
    prev: &[u8],
    miner: &[u8],
    nonce: u64,
    height: u64,
    tx_root: &[u8],
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(prev);
    h.update(miner);
    h.update(nonce.to_le_bytes());
    h.update(tx_root);
    h.update(height.to_le_bytes());
    h.finalize().into()
}

/// 测试网 v0 形态包装（charter §1 pow_seed 域串）
pub fn pow_seed_test(prev: &[u8], miner: &[u8], nonce: u64, height: u64) -> [u8; 32] {
    pow_seed_with_domain(DOM_SEED_TEST, prev, miner, nonce, height, &[0u8; 32])
}

/// mine_8b.rs:1242 `chacha20_block`【逐字复制，零改动】（DRAW1 已对账；RFC 8439 结构）
pub fn chacha20_block(key: &[u8; 32], nonce: &[u8; 12], counter: u32) -> [u8; 64] {
    const C: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];
    let mut st = [0u32; 16];
    st[0..4].copy_from_slice(&C);
    for i in 0..8 {
        st[4 + i] =
            u32::from_le_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    st[12] = counter;
    for i in 0..3 {
        st[13 + i] = u32::from_le_bytes([
            nonce[4 * i],
            nonce[4 * i + 1],
            nonce[4 * i + 2],
            nonce[4 * i + 3],
        ]);
    }
    let mut x = st;
    macro_rules! qr {
        ($a:expr, $b:expr, $c:expr, $d:expr) => {
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(16);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(12);
            x[$a] = x[$a].wrapping_add(x[$b]);
            x[$d] = (x[$d] ^ x[$a]).rotate_left(8);
            x[$c] = x[$c].wrapping_add(x[$d]);
            x[$b] = (x[$b] ^ x[$c]).rotate_left(7);
        };
    }
    for _ in 0..10 {
        qr!(0, 4, 8, 12);
        qr!(1, 5, 9, 13);
        qr!(2, 6, 10, 14);
        qr!(3, 7, 11, 15);
        qr!(0, 5, 10, 15);
        qr!(1, 6, 11, 12);
        qr!(2, 7, 8, 13);
        qr!(3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[4 * i..4 * i + 4].copy_from_slice(&x[i].wrapping_add(st[i]).to_le_bytes());
    }
    out
}

/// mine_8b.rs:1283 `draws_bytes`【逐字复制，零改动】（domain 由调用方传入）。
pub fn draws_bytes(seed: &[u8], n: usize, domain: &[u8]) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(b"|key|");
    h.update(seed);
    let k: [u8; 32] = h.finalize().into();
    let mut h = Sha256::new();
    h.update(domain);
    h.update(b"|nonce|");
    h.update(seed);
    let nz_full = h.finalize();
    let mut nz = [0u8; 12];
    nz.copy_from_slice(&nz_full[..12]);
    let mut buf = Vec::with_capacity(n * 8);
    let mut ctr: u32 = 0;
    while buf.len() < n * 8 {
        buf.extend_from_slice(&chacha20_block(&k, &nz, ctr));
        ctr += 1;
    }
    buf.truncate(n * 8);
    buf
}

/// norma_fx.digest 序列化语义逐字（dtype|shape|LE bytes|';' 拼接）。
/// 【域串替换注记】前缀 b"norma/fx/v1|" → `domain` 参数（测试网 = DOM_FX_TEST）。
pub struct DigestArray<'a> {
    pub dtype: &'a str,
    pub shape: &'a str,
    pub bytes: &'a [u8],
}

pub fn fx_digest(domain: &[u8], tag: &[u8], arrays: &[DigestArray]) -> String {
    let mut h = Sha256::new();
    h.update(domain);
    h.update(tag);
    h.update(b"|");
    for a in arrays {
        h.update(a.dtype.as_bytes());
        h.update(b"|");
        h.update(a.shape.as_bytes());
        h.update(b"|");
        h.update(a.bytes);
        h.update(b";");
    }
    hex64(h.finalize().into())
}

/// mine_8b.rs:2362 / mining.py::check_target【逐字语义】：hex 前 bits/4 位全 '0'
/// （floor 语义——不比大小，只看前缀）。
pub fn check_target(digest_hex: &str, target_bits: usize) -> bool {
    let n = target_bits / 4;
    digest_hex.chars().take(n).all(|c| c == '0')
}

/// u64 LE 值 hex（16 字符，MSB 书写）——fixtures.json draws 表示法。
pub fn u64_le_hex(v: u64) -> String {
    format!("{v:016x}")
}
