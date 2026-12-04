//! pow2 — bit-exact Rust port of numpy's PCG64 + SeedSequence (testnet charter G1 gate; POW2 exercised early)
//!
//! Verbatim semantic sources (algorithm authority = the numpy 2.4.6 sources + KATs produced by official numpy):
//! - `numpy/random/bit_generator.pyx`: SeedSequence (`_coerce_to_uint32_array` /
//!   `mix_entropy` / `hashmix` / `mix` / `generate_state`); constants
//!   INIT_A=0x43b0d7e5 MULT_A=0x931e8875 INIT_B=0x8b51f9dd MULT_B=0x58f38ded
//!   MIX_MULT_L=0xca01f9dd MIX_MULT_R=0x4973f715 XSHIFT=16 (`itemsize*8//2`)
//! - `numpy/random/src/pcg64/pcg64.h`: `pcg_setseq_128_srandom_r` /
//!   `pcg_setseq_128_step_r` / `pcg_output_xsl_rr_128_64` /
//!   PCG_DEFAULT_MULTIPLIER_128 = 2549297995355413924·2^64 + 4865540595714422341
//! - `numpy/random/src/pcg64/pcg64.c:148 pcg64_set_seed`:
//!   s = seed[0]<<64 | seed[1]; inc = seed[2]<<64 | seed[3] (word grouping of generate_state(4,u64))
//! - `numpy/random/src/distributions/distributions.c:1224 bounded_lemire_uint64`:
//!   rng_excl = rng + 1 (rng = high−low−1, the inclusive span); threshold = (UINT64_MAX − rng) % rng_excl
//! - `random_bounded_uint64_fill`: out[i] = off + lemire (on this path off=0)
//!
//! KAT: `vectors/pow2-pcg64/kat.txt` (110 cases; generator verify_pow2_gen_trace.py, internal
//! engineering archive; the 100 u4 fixture seeds each anchor the prompt_sha16 of the official
//! frozen chain's fixtures.json).
//! Upstream shape (genesis semantics): `prompt_from_seed(seed, vocab=151936, seq=384)` =
//! `np.random.default_rng(int.from_bytes(seed[:8],'little')).integers(0, vocab, size=384, dtype=np.int64)`.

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

/// PCG_DEFAULT_MULTIPLIER_128 (pcg64.orig.h:238, PCG_128BIT_CONSTANT)
const PCG_MULT_128: u128 = (2549297995355413924u128 << 64) | 4865540595714422341u128;

/// bit_generator.pyx hashmix: v^=hc; hc*=MULT_A; v*=hc; v^=v>>XSHIFT (hc keeps evolving across calls)
fn hashmix(value: u32, hc: &mut u32) -> u32 {
    let mut v = value ^ *hc;
    *hc = hc.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hc);
    v ^= v >> XSHIFT;
    v
}

/// bit_generator.pyx mix: (MIX_MULT_L·x − MIX_MULT_R·y) with u32 wrapping, then ^= >>XSHIFT
fn mix(x: u32, y: u32) -> u32 {
    let mut r = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    r ^= r >> XSHIFT;
    r
}

/// `_coerce_to_uint32_array(int)`: little-endian u32 words; 0 → empty array (numpy 1.18+ boundary semantics)
pub fn entropy_to_words_u32(entropy: u64) -> Vec<u32> {
    if entropy == 0 {
        return Vec::new();
    }
    let nbytes = (64 - entropy.leading_zeros()).div_ceil(8); // bit_length → bytes
    let bytes = entropy.to_le_bytes();
    let mut out = vec![0u32; nbytes.div_ceil(4) as usize];
    for i in 0..nbytes as usize {
        out[i / 4] |= (bytes[i] as u32) << (8 * (i % 4));
    }
    out
}

/// `mix_entropy(pool, entropy_array)`: short entropy words zero-padded; then all pairs (i_src≠i_dst) are mixed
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

/// `generate_state(n, np.uint32)`: hash_const starts at INIT_B, cycle(pool) loops from pool[0],
/// per word d^=hc; hc*=MULT_B; d*=hc; d^=d>>XSHIFT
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

/// `generate_state(4, np.uint64)`: the 2k u32 words pair up under an LE view (u64[i] = u32[2i] | u32[2i+1]<<32)
pub fn seedseq_generate_u64_words(pool: &[u32; 4]) -> [u64; 4] {
    let w = seedseq_generate_u32_words(pool, 8);
    let mut out = [0u64; 4];
    for i in 0..4 {
        out[i] = w[2 * i] as u64 | ((w[2 * i + 1] as u64) << 32);
    }
    out
}

/// PCG64 (XSL-RR 128→64). `from_seedseq_words` follows numpy `_pcg64.pyx:132` +
/// `pcg64.c:148 pcg64_set_seed` + `pcg64.h pcg_setseq_128_srandom_r` verbatim.
/// Includes pcg64_next32's uint32 buffered state (low half-word out first, high cached — numpy's order).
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

    /// pcg_setseq_128_step_r: state = state·MULT + inc
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT_128).wrapping_add(self.inc);
    }

    /// pcg_output_xsl_rr_128_64: rotr64(high ^ low, high >> 58).
    /// Note: pcg64_next64 bypasses the uint32 buffer, in the same order as numpy random_raw.
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let high = (self.state >> 64) as u64;
        let low = self.state as u64;
        (high ^ low).rotate_right((high >> 58) as u32)
    }

    /// pcg64.h:386 pcg64_next32: serve the buffer first; otherwise draw next64, emit the low half-word, cache the high half-word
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

    /// distributions.c:1224 `bounded_lemire_uint64` (rng = the inclusive span = high−low−1).
    /// Reference for the wide-span rng ≥ 2^32 path only — the v0 prompt path (vocab=151936) uses the 32-bit path.
    pub fn next_bounded(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1; // caller guarantees rng < u64::MAX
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

    /// distributions.c:1309 `buffered_bounded_lemire_uint32`:
    /// m = (u64)next32 · rng_excl; leftover = low 32 bits of m; threshold = (UINT32_MAX − rng) % rng_excl;
    /// returns m >> 32. numpy `Generator.integers(low, high, dtype=int64)` (rng < 2^32) takes this path.
    pub fn next_bounded32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng + 1; // caller guarantees rng < u32::MAX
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

    /// pcg64_get_state: {state, inc} as two u128 values (reconciles against numpy `bg.state`)
    pub fn state_words(&self) -> (u128, u128) {
        (self.state, self.inc)
    }
}

/// pow2 upstream shape: bit-exact equivalent of `np.random.default_rng(int.from_bytes(seed[:8],'little'))
/// .integers(0, vocab, size=seq, dtype=np.int64)`.
/// For vocab < 2^32, numpy `_rand_int64` takes the 32-bit buffered Lemire path (pinned by a
/// measured 4/4 token reconciliation); this function takes the same path and returns seq
/// tokens (all < vocab, lossless under i64 semantics).
pub fn prompt_from_seed(seed: &[u8; 32], vocab: u64, seq: usize) -> Vec<i64> {
    assert!(
        vocab < u32::MAX as u64,
        "prompt_from_seed v0 path requires vocab < 2^32 (32-bit buffered lemire)"
    );
    let entropy = u64::from_le_bytes(seed[0..8].try_into().unwrap());
    let pool = seedseq_mix_pool(entropy);
    let words = seedseq_generate_u64_words(&pool);
    let mut pcg = Pcg64::from_seedseq_words(words);
    let rng = (vocab - 1) as u32; // inclusive span (numpy integers(0, vocab) has rng = high-low-1)
    let mut out = Vec::with_capacity(seq);
    for _ in 0..seq {
        out.push(pcg.next_bounded32(rng) as i64);
    }
    out
}

/// entropy → (mixed pool, generate_state 8×u32, generate_state 4×u64) in one step, for reconciliation
pub fn seedseq_full_trace(entropy: u64) -> ([u32; 4], Vec<u32>, [u64; 4]) {
    let pool = seedseq_mix_pool(entropy);
    let g8 = seedseq_generate_u32_words(&pool, 8);
    let g4 = seedseq_generate_u64_words(&pool);
    (pool, g8, g4)
}
