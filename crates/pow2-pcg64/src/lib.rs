//! pow2 — numpy PCG64 + SeedSequence 位精确 Rust 移植（测试网 charter G1 门；POW2 提前行使）
//!
//! 语义逐字来源（算法权威 = numpy 2.4.6 源码 + 官方 numpy 跑出的 KAT）：
//! - `numpy/random/bit_generator.pyx`：SeedSequence（`_coerce_to_uint32_array` /
//!   `mix_entropy` / `hashmix` / `mix` / `generate_state`）；常量
//!   INIT_A=0x43b0d7e5 MULT_A=0x931e8875 INIT_B=0x8b51f9dd MULT_B=0x58f38ded
//!   MIX_MULT_L=0xca01f9dd MIX_MULT_R=0x4973f715 XSHIFT=16（`itemsize*8//2`）
//! - `numpy/random/src/pcg64/pcg64.h`：`pcg_setseq_128_srandom_r` /
//!   `pcg_setseq_128_step_r` / `pcg_output_xsl_rr_128_64` /
//!   PCG_DEFAULT_MULTIPLIER_128 = 2549297995355413924·2^64 + 4865540595714422341
//! - `numpy/random/src/pcg64/pcg64.c:148 pcg64_set_seed`：
//!   s = seed[0]<<64 | seed[1]；inc = seed[2]<<64 | seed[3]（generate_state(4,u64) 的词组）
//! - `numpy/random/src/distributions/distributions.c:1224 bounded_lemire_uint64`：
//!   rng_excl = rng + 1（rng = 高-低-1，含端跨度）；threshold = (UINT64_MAX − rng) % rng_excl
//! - `random_bounded_uint64_fill`：out[i] = off + lemire（本链路 off=0）
//!
//! KAT：`vectors/pow2-pcg64/kat.txt`（110 条；生成器 verify_pow2_gen_trace.py（内部工程档），
//! 100 条 u4 fixture seed 逐条锚定官方冻结链 fixtures.json 的 prompt_sha16）。
//! 上游形态（创世语义）：`prompt_from_seed(seed, vocab=151936, seq=384)` =
//! `np.random.default_rng(int.from_bytes(seed[:8],'little')).integers(0, vocab, size=384, dtype=np.int64)`。

// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 — see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
pub mod prims;

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

/// PCG_DEFAULT_MULTIPLIER_128（pcg64.orig.h:238，PCG_128BIT_CONSTANT）
const PCG_MULT_128: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// bit_generator.pyx hashmix：v^=hc; hc*=MULT_A; v*=hc; v^=v>>XSHIFT（hc 跨调用持续演化）
fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^= v >> XSHIFT;
    v
}

/// bit_generator.pyx mix：(MIX_MULT_L·x − MIX_MULT_R·y) u32 回绕，^= >>XSHIFT
fn mix(x: u32, y: u32) -> u32 {
    let mut r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^= r >> XSHIFT;
    r
}

/// `_coerce_to_uint32_array(int)`：LE u32 词组；0 → 空数组（numpy 1.18+ 边界语义）
pub fn entropy_to_words_u32(entropy: u64) -> Vec<u32> {
    if entropy == 0 {
        return Vec::new();
    }
    let nbytes = (64 - entropy.leading_zeros() + 7) / 8; // bit_length→字节
    let bytes = entropy.to_le_bytes();
    let mut out = vec![0u32; ((nbytes + 3) / 4) as usize];
    for i in 0..nbytes as usize {
        out[i / 4] |= (bytes[i] as u32) << (8 * (i % 4));
    }
    out
}

/// `mix_entropy(pool, entropy_array)`：短熵词按 0 补；随后全对 (i_src≠i_dst) 混合
pub fn seedseq_mix_pool(entropy: u64) -> [u32; 4] {
    let ent = entropy_to_words_u32(entropy);
    let mut pool = [0u32; 4];
    let mut hc = INIT_A;
    for i in 0..4 {
        let v = if i < ent.len() { ent[i] } else { 0 };
        pool[i] = hashmix(v, &mut hc);
    }
    for i_src in 0..4 {
        for i_dst in 0..4 {
            if i_src != i_dst {
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src], &mut hc));
            }
        }
    }
    pool
}

/// `generate_state(n, np.uint32)`：hash_const=INIT_B 起，cycle(pool) 从 pool[0] 循环，
/// 每词 d^=hc; hc*=MULT_B; d*=hc; d^=d>>XSHIFT
pub fn seedseq_generate_u32_words(pool: &[u32; 4], n: usize) -> Vec<u32> {
    let mut hc = INIT_B;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut d = pool[i % 4];
        d ^= hc;
        hc = hc.wrapping_mul(MULT_B);
        d = d.wrapping_mul(hc);
        d ^= d >> XSHIFT;
        out.push(d);
    }
    out
}

/// `generate_state(4, np.uint64)`：2k 个 u32 词按 LE view 配对（u64[i] = u32[2i] | u32[2i+1]<<32）
pub fn seedseq_generate_u64_words(pool: &[u32; 4]) -> [u64; 4] {
    let w = seedseq_generate_u32_words(pool, 8);
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = w[2 * i] as u64 | ((w[2 * i + 1] as u64) << 32);
    }
    out
}

/// PCG64（XSL-RR 128→64）。`from_seedseq_words` = numpy `_pcg64.pyx:132` +
/// `pcg64.c:148 pcg64_set_seed` + `pcg64.h pcg_setseq_128_srandom_r` 逐字。
/// 含 pcg64_next32 的 uint32 缓冲态（低半字先出、高半字缓存——numpy 原序）。
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_u32: bool,
    u32_cache: u32,
}

impl Pcg64 {
    pub fn from_seedseq_words(words: [u64; 4]) -> Self {
        let s = ((words[0] as u128) << 64) | words[1] as u128;
        let i = ((words[2] as u128) << 64) | words[3] as u128;
        let mut p = Pcg64 {
            state: 0,
            inc: 0,
            has_u32: false,
            u32_cache: 0,
        };
        p.inc = (i << 1) | 1;
        p.step();
        p.state = p.state.wrapping_add(s);
        p.step();
        p
    }

    /// pcg_setseq_128_step_r：state = state·MULT + inc
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT_128).wrapping_add(self.inc);
    }

    /// pcg_output_xsl_rr_128_64：rotr64(high ^ low, high >> 58)。
    /// 注意：pcg64_next64 直通（不查 uint32 缓冲），与 numpy random_raw 同序。
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        let low = self.state as u64;
        (high ^ low).rotate_right((high >> 58) as u32)
    }

    /// pcg64.h:386 pcg64_next32：缓冲先出；否则抽 next64 取低半字、缓存高半字
    pub fn next_u32(&mut self) -> u32 {
        if self.has_u32 {
            self.has_u32 = false;
            return self.u32_cache;
        }
        let next = self.next_u64();
        self.has_u32 = true;
        self.u32_cache = (next >> 32) as u32;
        next as u32
    }

    /// distributions.c:1224 `bounded_lemire_uint64`（rng = 含端跨度 = high−low−1）。
    /// 仅供 rng ≥ 2^32 的大跨度路径参考——v0 prompt 链路（vocab=151936）走 32 位路径。
    pub fn next_bounded(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1; // 调用方保证 rng < u64::MAX
        let mut m = (self.next_u64() as u128) * (rng_excl as u128);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = u64::MAX.wrapping_sub(rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u64() as u128) * (rng_excl as u128);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// distributions.c:1309 `buffered_bounded_lemire_uint32`：
    /// m = (u64)next32 · rng_excl；leftover = m 低 32 位；threshold = (UINT32_MAX − rng) % rng_excl；
    /// 返回 m >> 32。numpy `Generator.integers(low, high, dtype=int64)`（rng < 2^32）走此路径。
    pub fn next_bounded32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng + 1; // 调用方保证 rng < u32::MAX
        let mut m = (self.next_u32() as u64) * (rng_excl as u64);
        let mut leftover = m as u32;
        if leftover < rng_excl {
            let threshold = (u32::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = (self.next_u32() as u64) * (rng_excl as u64);
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }

    /// pcg64_get_state：{state, inc} 两 u128（对账 numpy `bg.state`）
    pub fn state_words(&self) -> (u128, u128) {
        (self.state, self.inc)
    }
}

/// pow2 上游形态：`np.random.default_rng(int.from_bytes(seed[:8],'little'))
/// .integers(0, vocab, size=seq, dtype=np.int64)` 的位精确等价。
/// vocab < 2^32 时 numpy `_rand_int64` 走 32 位缓冲 Lemire 路径（实测 4/4 token 对账钉死），
/// 本函数与其同路；返回 seq 个 token（均 < vocab，i64 无符号语义无损）。
pub fn prompt_from_seed(seed: &[u8; 32], vocab: u64, seq: usize) -> Vec<i64> {
    assert!(
        vocab < u32::MAX as u64,
        "prompt_from_seed v0 path requires vocab < 2^32 (32-bit buffered lemire)"
    );
    let entropy = u64::from_le_bytes(seed[0..8].try_into().unwrap());
    let pool = seedseq_mix_pool(entropy);
    let words = seedseq_generate_u64_words(&pool);
    let mut pcg = Pcg64::from_seedseq_words(words);
    let rng = (vocab - 1) as u32; // 含端跨度（numpy integers(0, vocab) 的 rng = high-low-1）
    let mut out = Vec::with_capacity(seq);
    for _ in 0..seq {
        out.push(pcg.next_bounded32(rng) as i64);
    }
    out
}

/// entropy → (mixed pool, generate_state 8×u32, generate_state 4×u64) 一步对账件
pub fn seedseq_full_trace(entropy: u64) -> ([u32; 4], Vec<u32>, [u64; 4]) {
    let pool = seedseq_mix_pool(entropy);
    let g8 = seedseq_generate_u32_words(&pool, 8);
    let g4 = seedseq_generate_u64_words(&pool);
    (pool, g8, g4)
}
