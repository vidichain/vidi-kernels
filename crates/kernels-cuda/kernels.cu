// Copyright 2026 The VIDI Project Authors
// SPDX-License-Identifier: Apache-2.0
// Licensed under the Apache License, Version 2.0 -- see the LICENSE file
// shipped alongside this crate. You may not use this file except in
// compliance with the License.
// kernels.cu -- W2 C6 P2: CUDA prototype (CUDA C++, no host code)
// =========================================================================
// Semantic anchor: "W2 Kernel Semantics Spec v0.1.2" Sec.3-8; bitwise-exact
// reconciliation against P0/oracle.
// Key difference vs the WGSL side (P1): CUDA floating point follows IEEE 754
// (--fmad=false, --prec-div=true default, --ftz=false default) -- rint() is
// round-half-even, f32 division and f64->f32 conversion are correctly rounded.
// No bit-domain emulation needed (naga's six traps do not apply here).
// Each kernel does exactly the same work as its WGSL twin; indices truncate
// at the same places (u32 semantics).
// All kernels are launched from the Rust host via the driver API
// (cuLaunchKernel). NOTE: this file must stay pure ASCII -- nvcc reads it
// with the active codepage (936 here); UTF-8 multibyte chars whose trailing
// byte is 0x5C get misread as backslashes and swallow newlines.

typedef long long i64;

// KR-13: i64 domain bounds + a well-defined overflow-checked multiply. Every
// guard below rejects (err flag) instead of wrapping/UB -- the same fail-closed
// family as the GEMM block-bound face. err codes: 1 = GEMM block bound,
// 2 = mode-3 store range, 3 = norm i64 arithmetic, 4 = scores i64 dot,
// 5 = embed vocab guard.
#define VIDI_I64_MAX 9223372036854775807LL
#define VIDI_I64_MIN (-9223372036854775807LL - 1LL)

// ------------------------------------------------------------- primitives

__device__ __forceinline__ i64 fdiv_i64(i64 a, i64 b) {
    i64 q = a / b;            // C++ truncated division
    i64 r = a - q * b;
    if (r < 0) q -= 1;        // floor division (b > 0)
    return q;
}

__device__ __forceinline__ i64 rne_div_i64(i64 a, i64 b) {
    i64 q = fdiv_i64(a, b);
    i64 r = a - q * b;
    i64 twice = r * 2;
    bool up = (twice > b) || ((twice == b) && ((q & 1) == 1));
    return q + (up ? 1 : 0);
}

__device__ __forceinline__ i64 rne_shift_i64(i64 x, unsigned sh) {
    if (sh == 0) return x;
    i64 q = x >> sh;          // arithmetic shift (nvcc: signed >> is arithmetic)
    i64 r = x - (i64)((unsigned long long)q << sh);
    i64 half = 1LL << (sh - 1);
    bool up = (r > half) || ((r == half) && ((q & 1) == 1));
    return q + (up ? 1 : 0);
}

__device__ __forceinline__ i64 isqrt_i64(i64 n) {
    i64 res = 0;
    i64 bit = 1LL << 30;
    while (bit > 0) {
        i64 t = res + bit;
        if (t * t <= n) res = t;
        bit >>= 1;
    }
    return res;
}

__device__ __forceinline__ i64 abs_i64(i64 x) { return x < 0 ? -x : x; }

// Well-defined i64 multiply with overflow report (no signed-overflow UB):
// magnitudes are carried in u64, so |INT64_MIN| = 2^63 is representable.
__device__ __forceinline__ bool mul_ovf_i64(i64 a, i64 b, i64* out) {
    unsigned long long ua =
        a < 0 ? (unsigned long long)(-(a + 1)) + 1ull : (unsigned long long)a;
    unsigned long long ub =
        b < 0 ? (unsigned long long)(-(b + 1)) + 1ull : (unsigned long long)b;
    bool neg = (a < 0) != (b < 0);
    unsigned long long hi = __umul64hi(ua, ub);
    unsigned long long up = ua * ub;
    unsigned long long lim = neg ? 9223372036854775808ull : 9223372036854775807ull;
    if (hi != 0ull || up > lim) return true;        // product escapes i64
    *out = neg ? (i64)(0ull - up) : (i64)up;
    return false;
}

// 2^(-x) fixed point (Q30 out, x in Q30); chain of 30 values built on host
__device__ __forceinline__ i64 exp2_neg(i64 xq, const i64* chain) {
    i64 n = xq >> 30;
    if (n < 0) n = 0;
    if (n > 62) n = 62;
    i64 frac = xq - (n << 30);
    i64 out = (1LL << 30) >> (unsigned)n;
    for (unsigned kk = 0; kk < 30; ++kk) {
        if (((frac >> (29 - kk)) & 1LL) == 1LL) out = rne_shift_i64(out * chain[kk], 30);
    }
    return out < 0 ? 0 : out;
}

__device__ __forceinline__ i64 sigmoid_fx(i64 x, i64 LOG2E, const i64* chain) {
    bool neg = x < 0;
    i64 a = neg ? -x : x;
    i64 t = rne_shift_i64(a * LOG2E, 12);
    if (t < 0) t = 0;
    if (t > (62LL << 30)) t = (62LL << 30);
    i64 ee = exp2_neg(t, chain);
    i64 spos = rne_div_i64(1LL << 42, (1LL << 30) + ee);
    return neg ? (1LL << 12) - spos : spos;
}

__device__ __forceinline__ i64 silu_fx(i64 x, i64 LOG2E, const i64* chain) {
    return rne_shift_i64(x * sigmoid_fx(x, LOG2E, chain), 12);
}

// Q30 integer CORDIC; returns (sin, cos)
__device__ __forceinline__ void cordic(i64 theta, i64 PI, i64 TWO_PI, i64 CGAIN,
                                       const int* ATAN, i64* so, i64* co) {
    i64 th = theta - fdiv_i64(theta, TWO_PI) * TWO_PI;  // floor-mod (numpy % semantics)
    if (th > PI) th -= TWO_PI;
    bool flip = abs_i64(th) > (PI / 2);
    if (flip) th = (th >= 0 ? PI : -PI) - th;
    i64 x = CGAIN;
    i64 y = 0;
    i64 z = th;
    for (unsigned kk = 0; kk < 32; ++kk) {
        i64 d = (z >= 0) ? 1 : -1;
        i64 xn = x - d * (y >> kk);
        i64 yn = y + d * (x >> kk);
        z = z - d * (i64)ATAN[kk];
        x = xn;
        y = yn;
    }
    *so = y;
    *co = flip ? -x : x;
}

__device__ __forceinline__ int clamp_i32_i64(i64 v) {
    if (v < -2147483648LL) return -2147483648;
    if (v > 2147483647LL) return 2147483647;
    return (int)v;
}

__device__ __forceinline__ int round_clamp_i32(double v) {
    v = rint(v);
    if (v < -2147483648.0) v = -2147483648.0;
    if (v > 2147483647.0) v = 2147483647.0;
    return (int)v;
}

// --------------------------------------------------------------- kernels

// norm: per-row RMSNorm (input i64 residual or i32 mid-state; gain shared
// or per-head)
extern "C" __global__ void k_norm(const int* in32, const i64* in64, const i64* gain, int* out,
                                unsigned* err, unsigned T, unsigned N, unsigned IN_I64, unsigned SHARED) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T) return;
    const unsigned base = row * N;
    i64 ss = 0;
    for (unsigned j = 0; j < N; ++j) {
        i64 v = IN_I64 ? in64[base + j] : (i64)in32[base + j];
        // KR-13 (1): i64 sum-of-squares guard. |v| > isqrt(INT64_MAX) makes the
        // square overflow, and a would-overflow add trips the same flag: reject,
        // never wrap (same family as the GEMM err face).
        if (v > 3037000499LL || v < -3037000499LL) {
            atomicExch(&err[0], 3u);
        } else {
            i64 prod = v * v;
            if (ss > VIDI_I64_MAX - prod) {
                atomicExch(&err[0], 3u);
            } else {
                ss += prod;
            }
        }
    }
    i64 mean = rne_div_i64(ss, (i64)N);
    i64 rms = isqrt_i64(mean > 1 ? mean : 1);
    if (rms < 1) rms = 1;
    for (unsigned j = 0; j < N; ++j) {
        i64 v = IN_I64 ? in64[base + j] : (i64)in32[base + j];
        i64 y = 0;
        // KR-13 (1): v << 12 is only defined while the shifted value stays in
        // i64 (|v| <= 2^51); the t*g product is checked by mul_ovf_i64.
        if (v > 2251799813685247LL || v < -2251799813685248LL) {
            atomicExch(&err[0], 3u);
        } else {
            i64 t = rne_div_i64(v << 12, rms);
            i64 g = SHARED ? gain[j] : gain[base + j];
            i64 tg = 0;
            if (mul_ovf_i64(t, g, &tg)) {
                atomicExch(&err[0], 3u);
            } else {
                y = rne_shift_i64(tg, 12);
            }
        }
        out[base + j] = clamp_i32_i64(y);
    }
}

// q16 phase 1: whole-tensor amax (atomicMax on u32; u32 sign-magnitude, so
// |INT_MIN| = 2^31 is carried exactly -- K-2)
extern "C" __global__ void k_q16amax(const int* in, unsigned* amax, unsigned T, unsigned K) {
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < T; row += griddim) {
        const unsigned base = row * K;
        unsigned m = 0;
        for (unsigned j = 0; j < K; ++j) {
            int v = in[base + j];
            unsigned a = v < 0 ? 0u - (unsigned)v : (unsigned)v;
            if (a > m) m = a;
        }
        atomicMax(&amax[0], m);
    }
}

// q16 phase 2: f32 trap path (step is a single whole-tensor scalar, spec Sec.3)
extern "C" __global__ void k_q16quant(const int* in, const unsigned* amax, int* out, double* step_out,
                                    unsigned NE) {
    double step = (double)amax[0] / 32767.0;
    if (step < 1e-12) step = 1e-12;
    if (blockIdx.x == 0 && threadIdx.x == 0) step_out[0] = step;
    float step32 = (float)step;       // IEEE correctly rounded (same as np.float32)
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        float q32 = (float)in[idx] / step32;   // IEEE correctly rounded division
        float a32 = rintf(q32);                // round-half-even
        a32 = fminf(fmaxf(a32, -32767.0f), 32767.0f);
        out[idx] = (int)a32;
    }
}

// gemm: block-512 int32-bounded accumulation (i64 carrier) + 4 rescale modes
// + block-bound guard.
//   MODE 0: q/k/v/gate/up   round((S*step)*s) -> i32
//   MODE 1: o_proj          round((S*vs)*s/GAIN) -> i64 (trap 2: single /GAIN)
//   MODE 2: down_proj       round(S*s) -> i64 (trap 2: no division)
//   MODE 3: lm_head         round(S*s/GAIN) -> i64 (no clamp)
extern "C" __global__ void k_gemm(const int* a32, const i64* a64, const int* w8, const double* s,
                                int* out32, i64* out64, unsigned* err,
                                unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
                                unsigned IN_I64, double vs, double gainf, double stepa, unsigned out32mode) {
    unsigned NE = T * ROWS;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned t = idx / ROWS;
        unsigned r = idx % ROWS;
        i64 total = 0;
        unsigned k0 = 0;
        while (k0 < K) {
            i64 blk = 0;
            unsigned k1 = k0 + 512u < K ? k0 + 512u : K;
            for (unsigned k = k0; k < k1; ++k) {
                i64 av = IN_I64 ? a64[t * K + k] : (i64)a32[t * K + k];
                blk += av * (i64)w8[r * K + k];
            }
            if (IN_I64 == 0 && (blk > 2147483647LL || blk < -2147483648LL)) {
                atomicExch(&err[0], 1u);   // C5 block-bound guard: overflow = reject
            }
            total += blk;
            k0 = k1;
        }
        if (MODE == 0) {
            double v = ((double)total * stepa) * s[r];
            out32[idx] = round_clamp_i32(v);
        } else if (MODE == 1) {
            double v = (((double)total * vs) * s[r]) / gainf;
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (MODE == 2) {
            double v = (double)total * s[r];
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (out32mode) {
            long long iv = llrint(((double)total * s[r]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            // KR-13 (3): rint() then a direct double->i64 cast is UB once the
            // value leaves the i64 domain. Bound it exactly like the out32mode
            // arm's err=2 face: reject, never emit a wrapped store.
            double v = ((double)total * s[r]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}

// [a] G16: sign-extend one packed byte out of a 32-bit lane word. The scalar
// twin reads `w8[k]` directly; this just names the same byte.
__device__ __forceinline__ i64 sext8(unsigned u) { return (i64)(signed char)(u & 0xFFu); }

// Int8-resident twin of k_gemm: identical math and the identical 512-K block
// boundary, but the weights stay packed as signed bytes instead of being
// widened to int32 by the host (4x less VRAM, which is what makes models
// larger than ~1B fit on a mining GPU). Bit-exactness against k_gemm is
// asserted by the host KAT; k_gemm is kept unchanged as the cross-check arm.
//
// [a] G16 data-path only: when K is a multiple of 16 every row base is
// 16-byte aligned (w8 rows are r*K bytes; a32 rows are t*K*4) so the inner
// loop carries one 16-byte weight load and vector activation loads instead of
// one scalar load per MAC. The multiply-accumulate order over k is UNCHANGED
// (k ascending, same 512 block boundary, same i64 carrier and block guard),
// so every output's accumulation sequence is item-for-item identical to the
// scalar form -- this is the [a] acceptance line, not a reordering.
extern "C" __global__ void __launch_bounds__(256)
k_gemm_i8(const int* __restrict__ a32, const i64* __restrict__ a64,
          const signed char* __restrict__ w8, const double* __restrict__ s,
          int* __restrict__ out32, i64* __restrict__ out64, unsigned* __restrict__ err,
          unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
          unsigned IN_I64, double vs, double gainf, double stepa, unsigned out32mode) {
    unsigned NE = T * ROWS;
    unsigned griddim = gridDim.x * blockDim.x;
    bool vec16 = ((K & 15u) == 0u);
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned t = idx / ROWS;
        unsigned r = idx - t * ROWS;
        const signed char* wr = w8 + (size_t)r * (size_t)K;
        const int* ar32 = a32 + (size_t)t * (size_t)K;
        const i64* ar64 = a64 + (size_t)t * (size_t)K;
        i64 total = 0;
        unsigned k0 = 0;
        while (k0 < K) {
            i64 blk = 0;
            unsigned k1 = k0 + 512u < K ? k0 + 512u : K;
            unsigned k = k0;
            if (vec16) {
                if (IN_I64) {
                    for (; k + 16 <= k1; k += 16) {
                        uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
                        longlong2 a0 = *reinterpret_cast<const longlong2*>(ar64 + k);
                        longlong2 a1 = *reinterpret_cast<const longlong2*>(ar64 + k + 2);
                        longlong2 a2 = *reinterpret_cast<const longlong2*>(ar64 + k + 4);
                        longlong2 a3 = *reinterpret_cast<const longlong2*>(ar64 + k + 6);
                        longlong2 a4 = *reinterpret_cast<const longlong2*>(ar64 + k + 8);
                        longlong2 a5 = *reinterpret_cast<const longlong2*>(ar64 + k + 10);
                        longlong2 a6 = *reinterpret_cast<const longlong2*>(ar64 + k + 12);
                        longlong2 a7 = *reinterpret_cast<const longlong2*>(ar64 + k + 14);
                        blk += a0.x * sext8(wv.x);
                        blk += a0.y * sext8(wv.x >> 8);
                        blk += a1.x * sext8(wv.x >> 16);
                        blk += a1.y * sext8(wv.x >> 24);
                        blk += a2.x * sext8(wv.y);
                        blk += a2.y * sext8(wv.y >> 8);
                        blk += a3.x * sext8(wv.y >> 16);
                        blk += a3.y * sext8(wv.y >> 24);
                        blk += a4.x * sext8(wv.z);
                        blk += a4.y * sext8(wv.z >> 8);
                        blk += a5.x * sext8(wv.z >> 16);
                        blk += a5.y * sext8(wv.z >> 24);
                        blk += a6.x * sext8(wv.w);
                        blk += a6.y * sext8(wv.w >> 8);
                        blk += a7.x * sext8(wv.w >> 16);
                        blk += a7.y * sext8(wv.w >> 24);
                    }
                } else {
                    for (; k + 16 <= k1; k += 16) {
                        uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
                        int4 a0 = *reinterpret_cast<const int4*>(ar32 + k);
                        int4 a1 = *reinterpret_cast<const int4*>(ar32 + k + 4);
                        int4 a2 = *reinterpret_cast<const int4*>(ar32 + k + 8);
                        int4 a3 = *reinterpret_cast<const int4*>(ar32 + k + 12);
                        blk += (i64)a0.x * sext8(wv.x);
                        blk += (i64)a0.y * sext8(wv.x >> 8);
                        blk += (i64)a0.z * sext8(wv.x >> 16);
                        blk += (i64)a0.w * sext8(wv.x >> 24);
                        blk += (i64)a1.x * sext8(wv.y);
                        blk += (i64)a1.y * sext8(wv.y >> 8);
                        blk += (i64)a1.z * sext8(wv.y >> 16);
                        blk += (i64)a1.w * sext8(wv.y >> 24);
                        blk += (i64)a2.x * sext8(wv.z);
                        blk += (i64)a2.y * sext8(wv.z >> 8);
                        blk += (i64)a2.z * sext8(wv.z >> 16);
                        blk += (i64)a2.w * sext8(wv.z >> 24);
                        blk += (i64)a3.x * sext8(wv.w);
                        blk += (i64)a3.y * sext8(wv.w >> 8);
                        blk += (i64)a3.z * sext8(wv.w >> 16);
                        blk += (i64)a3.w * sext8(wv.w >> 24);
                    }
                }
            }
            for (; k < k1; ++k) {
                i64 av = IN_I64 ? ar64[k] : (i64)ar32[k];
                blk += av * (i64)wr[k];
            }
            if (IN_I64 == 0 && (blk > 2147483647LL || blk < -2147483648LL)) {
                atomicExch(&err[0], 1u);   // C5 block-bound guard: overflow = reject
            }
            total += blk;
            k0 = k1;
        }
        if (MODE == 0) {
            double v = ((double)total * stepa) * s[r];
            out32[idx] = round_clamp_i32(v);
        } else if (MODE == 1) {
            double v = (((double)total * vs) * s[r]) / gainf;
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (MODE == 2) {
            double v = (double)total * s[r];
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (out32mode) {
            long long iv = llrint(((double)total * s[r]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            // KR-13 (3): rint() then a direct double->i64 cast is UB once the
            // value leaves the i64 domain. Bound it exactly like the out32mode
            // arm's err=2 face: reject, never emit a wrapped store.
            double v = ((double)total * s[r]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}

// [a] G16 round 2: shared-memory tiled twin of k_gemm_i8. 16 tokens x 64 rows
// per block, 256 threads, each thread owns one token and four rows. Both the
// activation tile [16][KT] and the weight tile [64][KT] live in shared memory,
// so one staged byte serves 16 tokens / 64 rows instead of going back to L2.
// Every output still owns its own i64 carrier, sees k strictly ascending, and
// takes the same 512-wide block guard at the same boundary -- the per-output
// accumulation sequence is item-for-item identical to k_gemm_i8. The host
// picks this kernel only when T % 16 == 0 and ROWS % 64 == 0.
#define GEMM_T_TILE 16u
#define GEMM_R_TILE 64u
#define GEMM_KT 128u

extern "C" __global__ void __launch_bounds__(256)
k_gemm_i8_tiled(const int* __restrict__ a32, const i64* __restrict__ a64,
                const signed char* __restrict__ w8, const double* __restrict__ s,
                int* __restrict__ out32, i64* __restrict__ out64, unsigned* __restrict__ err,
                unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
                unsigned IN_I64, double vs, double gainf, double stepa, unsigned out32mode) {
    __shared__ i64 atile[GEMM_T_TILE][GEMM_KT];
    __shared__ signed char wtile[GEMM_R_TILE][GEMM_KT + 4];

    unsigned rtiles = (ROWS + GEMM_R_TILE - 1u) / GEMM_R_TILE;
    unsigned t_tile = (blockIdx.x / rtiles) * GEMM_T_TILE;
    unsigned r_tile = (blockIdx.x % rtiles) * GEMM_R_TILE;
    unsigned tl = threadIdx.x / 16u;
    unsigned rg = threadIdx.x % 16u;
    unsigned r0 = r_tile + rg * 4u;

    i64 total[4] = {0, 0, 0, 0};
    unsigned k0 = 0;
    while (k0 < K) {
        i64 blk[4] = {0, 0, 0, 0};
        unsigned k1 = k0 + 512u < K ? k0 + 512u : K;
        for (unsigned kt = k0; kt < k1; kt += GEMM_KT) {
            unsigned ke = kt + GEMM_KT < k1 ? kt + GEMM_KT : k1;
            unsigned kn = ke - kt;
            __syncthreads();
            for (unsigned i = threadIdx.x; i < GEMM_T_TILE * kn; i += blockDim.x) {
                unsigned j = i / kn, kk = i % kn;
                unsigned tt = t_tile + j;
                atile[j][kk] = (tt < T)
                    ? (IN_I64 ? a64[(size_t)tt * K + kt + kk]
                              : (i64)a32[(size_t)tt * K + kt + kk])
                    : 0LL;
            }
            for (unsigned i = threadIdx.x; i < GEMM_R_TILE * kn; i += blockDim.x) {
                unsigned j = i / kn, kk = i % kn;
                unsigned rr = r_tile + j;
                wtile[j][kk] = (rr < ROWS) ? w8[(size_t)rr * K + kt + kk] : (signed char)0;
            }
            __syncthreads();
            const i64* ar = atile[tl];
            unsigned kk = 0;
            for (; kk + 4 <= kn; kk += 4) {
                i64 a0 = ar[kk], a1 = ar[kk + 1], a2 = ar[kk + 2], a3 = ar[kk + 3];
                for (unsigned j = 0; j < 4; ++j) {
                    const signed char* wr = wtile[rg * 4u + j];
                    unsigned wv = *(const unsigned*)(wr + kk);
                    blk[j] += a0 * sext8(wv);
                    blk[j] += a1 * sext8(wv >> 8);
                    blk[j] += a2 * sext8(wv >> 16);
                    blk[j] += a3 * sext8(wv >> 24);
                }
            }
            for (; kk < kn; ++kk) {
                i64 a0 = ar[kk];
                for (unsigned j = 0; j < 4; ++j) {
                    blk[j] += a0 * (i64)wtile[rg * 4u + j][kk];
                }
            }
        }
        unsigned t_chk = t_tile + tl;
        for (unsigned j = 0; j < 4; ++j) {
            if (t_chk < T && (r0 + j) < ROWS && IN_I64 == 0 &&
                (blk[j] > 2147483647LL || blk[j] < -2147483648LL)) {
                atomicExch(&err[0], 1u);   // same C5 guard, evaluated per output
            }
            total[j] += blk[j];
        }
        k0 = k1;
    }
    unsigned t = t_tile + tl;
    if (t >= T) return;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned r = r0 + j;
        if (r >= ROWS) continue;
        size_t idx = (size_t)t * (size_t)ROWS + (size_t)r;
        if (MODE == 0) {
            out32[idx] = round_clamp_i32(((double)total[j] * stepa) * s[r]);
        } else if (MODE == 1) {
            out64[idx] = (i64)round_clamp_i32((((double)total[j] * vs) * s[r]) / gainf);
        } else if (MODE == 2) {
            out64[idx] = (i64)round_clamp_i32((double)total[j] * s[r]);
        } else if (out32mode) {
            long long iv = llrint(((double)total[j] * s[r]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            // KR-13 (3): same i64-domain bound on the tiled arm (err=2).
            double v = ((double)total[j] * s[r]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}

// rope: post-QK-norm input -> CORDIC rotation -> GQA output-head mapping
// (REP=1 means no duplication)
extern "C" __global__ void k_rope(const int* src, int* out, const i64* freqs, const int* pos,
                                const int* ATAN, i64 PI, i64 TWO_PI, i64 CGAIN,
                                unsigned T, unsigned HS, unsigned HD, unsigned REP) {
    unsigned half = HD / 2;
    unsigned OH = HS * REP;
    unsigned NE = T * OH * half;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned t = idx / (OH * half);
        unsigned oh = (idx / half) % OH;
        unsigned j = idx % half;
        unsigned sh = oh / REP;
        i64 ang = (i64)pos[t] * freqs[j];
        i64 s_, c;
        cordic(ang, PI, TWO_PI, CGAIN, ATAN, &s_, &c);
        unsigned sbase = (t * HS + sh) * HD;
        unsigned obase = (t * OH + oh) * HD;
        i64 a = (i64)src[sbase + j];
        i64 bb = (i64)src[sbase + half + j];
        i64 o0 = rne_shift_i64(a * c - bb * s_, 30);
        i64 o1 = rne_shift_i64(bb * c + a * s_, 30);
        out[obase + j] = clamp_i32_i64(o0);
        out[obase + half + j] = clamp_i32_i64(o1);
    }
}

// scores: per-head exact int64 dot -> f64 formula -> mask -> sc32
extern "C" __global__ void k_scores(const int* qa, const int* ka, const double* qs, const double* ks,
                                  int* sc, double sqrt_hd, double gainf,
                                  unsigned T, unsigned NH, unsigned HD, unsigned* err) {
    unsigned NE = T * NH * T;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned qi = idx / (NH * T);
        unsigned rem = idx % (NH * T);
        unsigned hh = rem / T;
        unsigned ki = rem % T;
        i64 acc = 0;
        bool ovf = false;
        unsigned qbase = (qi * NH + hh) * HD;
        unsigned kbase = (ki * NH + hh) * HD;
        for (unsigned d = 0; d < HD; ++d) {
            i64 a = (i64)qa[qbase + d];
            i64 bb = (i64)ka[kbase + d];
            // KR-13 (2): keep the i64 dot inside the domain. |operand| >
            // isqrt(INT64_MAX) would overflow the product; the add is checked
            // before it is applied. Reject on either, never wrap.
            if (a > 3037000499LL || a < -3037000499LL || bb > 3037000499LL
                || bb < -3037000499LL) {
                ovf = true;
                break;
            }
            i64 prod = a * bb;
            if ((prod > 0 && acc > VIDI_I64_MAX - prod)
                || (prod < 0 && acc < VIDI_I64_MIN - prod)) {
                ovf = true;
                break;
            }
            acc += prod;
        }
        if (ovf) {
            atomicExch(&err[0], 4u);
            acc = 0;
        }
        double v = ((((double)acc * qs[0]) * ks[0]) / 16777216.0) / sqrt_hd;
        if (ki > qi) v = -1e30;
        sc[idx] = round_clamp_i32(v * gainf);
    }
}

// softmax: per-row (qi,hh) integer softmax (Q12 output)
extern "C" __global__ void k_softmax(const int* in, i64* probs, const i64* chain, i64 LOG2E,
                                   unsigned T, unsigned NH) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= T * NH) return;
    const unsigned base = row * T;
    i64 m = -2147483648LL;
    for (unsigned j = 0; j < T; ++j) {
        i64 v = (i64)in[base + j];
        if (v > m) m = v;
    }
    i64 s = 0;
    for (unsigned j = 0; j < T; ++j) {
        i64 d = (i64)in[base + j] - m;
        i64 t = rne_shift_i64(d * LOG2E, 12);
        i64 x = -t;
        if (x < 0) x = 0;
        if (x > (62LL << 30)) x = (62LL << 30);
        i64 ev = exp2_neg(x, chain);
        s += ev;
        probs[base + j] = ev;
    }
    if (s < 1) s = 1;
    for (unsigned j = 0; j < T; ++j) probs[base + j] = rne_div_i64(probs[base + j] << 12, s);
}

// wsum: T = sum(probs * v16) (exact int64; GQA head mapping)
extern "C" __global__ void k_wsum(const i64* probs, const int* v16, i64* out,
                                unsigned T, unsigned NH, unsigned KVH, unsigned HD) {
    unsigned NE = T * NH * HD;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned qi = idx / (NH * HD);
        unsigned rem = idx % (NH * HD);
        unsigned hh = rem / HD;
        unsigned dd = rem % HD;
        unsigned kh = hh / (NH / KVH);
        i64 acc = 0;
        for (unsigned ki = 0; ki < T; ++ki) {
            i64 pv = probs[(qi * NH + hh) * T + ki];
            if (pv != 0) acc += pv * (i64)v16[(ki * KVH + kh) * HD + dd];
        }
        out[idx] = acc;
    }
}

// silu_mul: act = clamp(rne_shift(silu(g) * u, 12))
extern "C" __global__ void k_silumul(const int* g, const int* u, i64* act, const i64* chain,
                                   i64 LOG2E, unsigned N) {
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < N; idx += griddim) {
        i64 v = rne_shift_i64(silu_fx((i64)g[idx], LOG2E, chain) * (i64)u[idx], 12);
        act[idx] = (i64)clamp_i32_i64(v);
    }
}

// embed: round((w8*s)*GAIN) -> i64; SCALAR=1 uses s[0] (untied per-tensor),
// otherwise s[row]
extern "C" __global__ void k_embed(const int* w8, const double* s, const int* ids, i64* x,
                                 double gainf, unsigned H, unsigned N, unsigned SCALAR,
                                 unsigned VOCAB, unsigned* err) {
    unsigned NE = N * H;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned tok = idx / H;
        unsigned j = idx % H;
        unsigned row = (unsigned)ids[tok];
        // KR-3: token id must index the embed table; out-of-range rejects.
        if (row >= VOCAB) { atomicExch(&err[0], 5u); continue; }
        double sc = SCALAR ? s[0] : s[row];
        double v = ((double)w8[row * H + j] * sc) * gainf;
        x[idx] = (i64)rint(v);
    }
}

// addres: x[i] += d[i] (i64)
// Int8-resident twin of k_embed (see k_gemm_i8): the embedding table is the
// other multi-hundred-MiB resident tensor, so it stays packed as bytes too.
extern "C" __global__ void k_embed_i8(const signed char* w8, const double* s, const int* ids, i64* x,
                                 double gainf, unsigned H, unsigned N, unsigned SCALAR,
                                 unsigned VOCAB, unsigned* err) {
    unsigned NE = N * H;
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned tok = idx / H;
        unsigned j = idx % H;
        unsigned row = (unsigned)ids[tok];
        // KR-3: token id must index the embed table; out-of-range rejects.
        if (row >= VOCAB) { atomicExch(&err[0], 5u); continue; }
        double sc = SCALAR ? s[0] : s[row];
        double v = ((double)w8[row * H + j] * sc) * gainf;
        x[idx] = (i64)rint(v);
    }
}

extern "C" __global__ void k_addres(const i64* x, const i64* d, i64* out, unsigned N) {
    unsigned griddim = gridDim.x * blockDim.x;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < N; idx += griddim) {
        out[idx] = x[idx] + d[idx];
    }
}

// ---------------- Sec 7-3: int4-resident twins ----------------
// The int4 pack (p14-i4, quant i4v1) stores proj/mlp/lm_head weights as
// two's-complement low nibbles -- low nibble first, row-major, with a
// (K+1)/2-byte row stride and one f64 scale per row. The unpack (nibble ->
// sign-extended int8) happens in registers per element, so the resident
// weight set stays at the packed size (~1/2 of the int8 face -- the whole
// point of the 14B@int4 route). Everything else -- the k-ascending MAC order,
// the 512-K block boundary, the i64 carrier, the block-bound guard, the
// scale/rounding faces -- is the k_gemm discipline verbatim. Bit-exactness
// against k_gemm/k_gemm_i8 is asserted by the host KAT (single-tensor)
// and the full-forward reconciliation against the oracle int4 face.

extern "C" __global__ void k_gemm_i4(const int* a32, const i64* a64, const unsigned char* w4,
                                     const double* s, int* out32, i64* out64, unsigned* err,
                                     unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
                                     unsigned IN_I64, double vs, double gainf, double stepa,
                                     unsigned out32mode) {
    unsigned NE = T * ROWS;
    unsigned griddim = gridDim.x * blockDim.x;
    unsigned HS = (K + 1u) / 2u;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned t = idx / ROWS;
        unsigned r = idx % ROWS;
        const unsigned char* wrow = w4 + (size_t)r * HS;
        i64 total = 0;
        unsigned k0 = 0;
        while (k0 < K) {
            i64 blk = 0;
            unsigned k1 = k0 + 512u < K ? k0 + 512u : K;
            for (unsigned k = k0; k < k1; ++k) {
                unsigned byte = wrow[k >> 1];
                unsigned nib = (k & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                i64 w = (nib >= 8u) ? (i64)nib - 16 : (i64)nib;
                i64 av = IN_I64 ? a64[t * K + k] : (i64)a32[t * K + k];
                blk += av * w;
            }
            if (IN_I64 == 0 && (blk > 2147483647LL || blk < -2147483648LL)) {
                atomicExch(&err[0], 1u);   // C5 block-bound guard: overflow = reject
            }
            total += blk;
            k0 = k1;
        }
        if (MODE == 0) {
            double v = ((double)total * stepa) * s[r];
            out32[idx] = round_clamp_i32(v);
        } else if (MODE == 1) {
            double v = (((double)total * vs) * s[r]) / gainf;
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (MODE == 2) {
            double v = (double)total * s[r];
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (out32mode) {
            long long iv = llrint(((double)total * s[r]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            // KR-13 (3): rint() then a direct double->i64 cast is UB once the
            // value leaves the i64 domain. Bound it exactly like the out32mode
            // arm's err=2 face: reject, never emit a wrapped store.
            double v = ((double)total * s[r]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}


// ---------------- Bit-exact Tensor Core IMMA GEMM & parallel non-GEMM kernels ----------------

__device__ __forceinline__ unsigned pack_byte0(unsigned u0, unsigned u1, unsigned u2, unsigned u3) {
    unsigned p01 = __byte_perm(u0, u1, 0x0040u);
    unsigned p23 = __byte_perm(u2, u3, 0x0040u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ unsigned pack_byte1(unsigned u0, unsigned u1, unsigned u2, unsigned u3) {
    unsigned p01 = __byte_perm(u0, u1, 0x0051u);
    unsigned p23 = __byte_perm(u2, u3, 0x0051u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ unsigned pack_byte2(unsigned u0, unsigned u1, unsigned u2, unsigned u3) {
    unsigned p01 = __byte_perm(u0, u1, 0x0062u);
    unsigned p23 = __byte_perm(u2, u3, 0x0062u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ unsigned pack_byte3(unsigned u0, unsigned u1, unsigned u2, unsigned u3) {
    unsigned p01 = __byte_perm(u0, u1, 0x0073u);
    unsigned p23 = __byte_perm(u2, u3, 0x0073u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ void mma_m16n8k32_s8s8(
    int& d0, int& d1, int& d2, int& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_m16n8k32_u8s8(
    int& d0, int& d1, int& d2, int& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1,
    int c0, int c1, int c2, int c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Exact byte-sliced INT8 Tensor Core GEMM (m16n8k32):
//   - CTA tile: 32 tokens x 64 rows, 256 threads (2x4 warps, each warp 16x16)
//   - K-slice: 64 (8 slices per exact 512-K block boundary)
//   - Zero-pads t >= T, r >= ROWS, k >= k1 so ALL (T, K, ROWS) shapes work identically
//   - Device-pointer scalars (vs_ptr, stepa_ptr) eliminate per-layer host download stalls
//   - 2-limb exact path (s8*256 + u8) when tile activations fit int16 (q/k/v/gate/up)
//   - 4-limb exact path (s8*2^24 + u8*2^16 + u8*2^8 + u8) when tile fits int32 (o/down/lm_head)
//   - Seamless exact i64 fallback for adversarial IN_I64=1 inputs exceeding int32
extern "C" __global__ void __launch_bounds__(256, 2)
k_gemm_i8_mma(const int* __restrict__ a32, const i64* __restrict__ a64,
              const signed char* __restrict__ w8, const double* __restrict__ s,
              int* __restrict__ out32, i64* __restrict__ out64, unsigned* __restrict__ err,
              unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
              unsigned IN_I64, const double* __restrict__ vs_ptr, double gainf,
              const double* __restrict__ stepa_ptr, unsigned out32mode) {
    __shared__ unsigned w_smem[2][64][8];
    __shared__ unsigned a_smem[4][2][32][8];

    unsigned ttiles = (T + 31u) / 32u;
    unsigned t_tile = (blockIdx.x % ttiles) * 32u;
    unsigned r_tile = (blockIdx.x / ttiles) * 64u;

    unsigned tid = threadIdx.x;
    unsigned warp_id = tid >> 5;
    unsigned lane = tid & 31u;
    unsigned warp_m = warp_id >> 2;
    unsigned warp_n = warp_id & 3u;
    unsigned m_base = warp_m * 16u;
    unsigned n_base = warp_n * 16u;
    unsigned gid = lane >> 2;
    unsigned tid4 = lane & 3u;

    unsigned wr = tid >> 2;             // 0..63 weight row
    unsigned wc = tid & 3u;             // 0..3 (16-byte chunk in K-slice)
    unsigned w_ks = wc >> 1;            // 0..1
    unsigned w_base = (wc & 1u) << 2;   // 0 or 4
    unsigned wr_sw = wr & 7u;
    unsigned rr_load = r_tile + wr;

    unsigned ar = tid >> 3;             // 0..31 activation row
    unsigned ac = tid & 7u;             // 0..7 (8-element chunk in K-slice)
    unsigned a_ks = ac >> 2;            // 0..1
    unsigned a_w0 = (ac & 3u) << 1;     // 0, 2, 4, 6
    unsigned a_w1 = a_w0 + 1u;
    unsigned ar_sw = ar & 7u;
    unsigned tt_load = t_tile + ar;

    bool k_mod16 = ((K & 15u) == 0u);
    bool k_mod8 = ((K & 7u) == 0u);

    i64 total[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    unsigned k0 = 0;
    while (k0 < K) {
        i64 blk[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        unsigned k1 = (k0 + 512u < K) ? (k0 + 512u) : K;

        for (unsigned kt = k0; kt < k1; kt += 64u) {
            if (kt > 0u) __syncthreads();

            // 1. Load 64x64 int8 weight tile into XOR-swizzled w_smem
            unsigned w_kk0 = kt + wc * 16u;
            if (rr_load < ROWS && k_mod16 && (w_kk0 + 16u <= k1)) {
                uint4 v = *reinterpret_cast<const uint4*>(w8 + (size_t)rr_load * K + w_kk0);
                w_smem[w_ks][wr][(w_base + 0u) ^ wr_sw] = v.x;
                w_smem[w_ks][wr][(w_base + 1u) ^ wr_sw] = v.y;
                w_smem[w_ks][wr][(w_base + 2u) ^ wr_sw] = v.z;
                w_smem[w_ks][wr][(w_base + 3u) ^ wr_sw] = v.w;
            } else {
                unsigned wv[4] = {0u, 0u, 0u, 0u};
                if (rr_load < ROWS) {
                    const signed char* rowp = w8 + (size_t)rr_load * K;
                    for (unsigned j = 0; j < 4u; ++j) {
                        unsigned packed = 0u;
                        for (unsigned b = 0; b < 4u; ++b) {
                            unsigned kk = w_kk0 + j * 4u + b;
                            if (kk < k1) {
                                packed |= ((unsigned)(unsigned char)rowp[kk]) << (b * 8u);
                            }
                        }
                        wv[j] = packed;
                    }
                }
                w_smem[w_ks][wr][(w_base + 0u) ^ wr_sw] = wv[0];
                w_smem[w_ks][wr][(w_base + 1u) ^ wr_sw] = wv[1];
                w_smem[w_ks][wr][(w_base + 2u) ^ wr_sw] = wv[2];
                w_smem[w_ks][wr][(w_base + 3u) ^ wr_sw] = wv[3];
            }

            // 2. Load 32x64 activation tile into registers and determine limb width
            unsigned a_kk0 = kt + ac * 8u;
            unsigned u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            int local_i16 = 1;
            int local_i32 = 1;
            if (IN_I64 == 0u) {
                if (tt_load < T && k_mod8 && (a_kk0 + 8u <= k1)) {
                    int4 v0 = *reinterpret_cast<const int4*>(a32 + (size_t)tt_load * K + a_kk0);
                    int4 v1 = *reinterpret_cast<const int4*>(a32 + (size_t)tt_load * K + a_kk0 + 4u);
                    u[0] = (unsigned)v0.x; u[1] = (unsigned)v0.y;
                    u[2] = (unsigned)v0.z; u[3] = (unsigned)v0.w;
                    u[4] = (unsigned)v1.x; u[5] = (unsigned)v1.y;
                    u[6] = (unsigned)v1.z; u[7] = (unsigned)v1.w;
                } else if (tt_load < T) {
                    const int* arow = a32 + (size_t)tt_load * K;
                    #pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) {
                        unsigned kk = a_kk0 + i;
                        if (kk < k1) u[i] = (unsigned)arow[kk];
                    }
                }
                #pragma unroll
                for (unsigned i = 0; i < 8u; ++i) {
                    if ((u[i] + 32768u) > 65535u) local_i16 = 0;
                }
            } else {
                if (tt_load < T && k_mod8 && (a_kk0 + 8u <= k1)) {
                    const i64* arow = a64 + (size_t)tt_load * K + a_kk0;
                    longlong2 q0 = *reinterpret_cast<const longlong2*>(arow);
                    longlong2 q1 = *reinterpret_cast<const longlong2*>(arow + 2);
                    longlong2 q2 = *reinterpret_cast<const longlong2*>(arow + 4);
                    longlong2 q3 = *reinterpret_cast<const longlong2*>(arow + 6);
                    i64 vals[8] = {q0.x, q0.y, q1.x, q1.y, q2.x, q2.y, q3.x, q3.y};
                    #pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) {
                        unsigned long long uv = (unsigned long long)vals[i];
                        if ((uv + 32768ull) > 65535ull) local_i16 = 0;
                        if ((uv + 2147483648ull) > 4294967295ull) local_i32 = 0;
                        u[i] = (unsigned)uv;
                    }
                } else if (tt_load < T) {
                    const i64* arow = a64 + (size_t)tt_load * K;
                    #pragma unroll
                    for (unsigned i = 0; i < 8u; ++i) {
                        unsigned kk = a_kk0 + i;
                        if (kk < k1) {
                            unsigned long long uv = (unsigned long long)arow[kk];
                            if ((uv + 32768ull) > 65535ull) local_i16 = 0;
                            if ((uv + 2147483648ull) > 4294967295ull) local_i32 = 0;
                            u[i] = (unsigned)uv;
                        }
                    }
                }
            }

            // Barrier also publishes w_smem to all threads in the CTA.
            int ok_i16 = __syncthreads_and(local_i16);
            if (ok_i16) {
                // 2-limb exact path: a = (s8)b1 * 256 + (u8)b0
                a_smem[0][a_ks][ar][a_w0 ^ ar_sw] = pack_byte1(u[0], u[1], u[2], u[3]);
                a_smem[0][a_ks][ar][a_w1 ^ ar_sw] = pack_byte1(u[4], u[5], u[6], u[7]);
                a_smem[1][a_ks][ar][a_w0 ^ ar_sw] = pack_byte0(u[0], u[1], u[2], u[3]);
                a_smem[1][a_ks][ar][a_w1 ^ ar_sw] = pack_byte0(u[4], u[5], u[6], u[7]);
                __syncthreads();

                int s1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                int s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (unsigned ks = 0; ks < 2u; ++ks) {
                    unsigned b0_0 = w_smem[ks][n_base + gid][tid4 ^ gid];
                    unsigned b0_1 = w_smem[ks][n_base + gid][(tid4 + 4u) ^ gid];
                    unsigned b1_0 = w_smem[ks][n_base + 8u + gid][tid4 ^ gid];
                    unsigned b1_1 = w_smem[ks][n_base + 8u + gid][(tid4 + 4u) ^ gid];

                    unsigned ah0 = a_smem[0][ks][m_base + gid][tid4 ^ gid];
                    unsigned ah1 = a_smem[0][ks][m_base + 8u + gid][tid4 ^ gid];
                    unsigned ah2 = a_smem[0][ks][m_base + gid][(tid4 + 4u) ^ gid];
                    unsigned ah3 = a_smem[0][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                    mma_m16n8k32_s8s8(s1[0], s1[1], s1[2], s1[3], ah0, ah1, ah2, ah3, b0_0, b0_1, s1[0], s1[1], s1[2], s1[3]);
                    mma_m16n8k32_s8s8(s1[4], s1[5], s1[6], s1[7], ah0, ah1, ah2, ah3, b1_0, b1_1, s1[4], s1[5], s1[6], s1[7]);

                    unsigned al0 = a_smem[1][ks][m_base + gid][tid4 ^ gid];
                    unsigned al1 = a_smem[1][ks][m_base + 8u + gid][tid4 ^ gid];
                    unsigned al2 = a_smem[1][ks][m_base + gid][(tid4 + 4u) ^ gid];
                    unsigned al3 = a_smem[1][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                    mma_m16n8k32_u8s8(s0[0], s0[1], s0[2], s0[3], al0, al1, al2, al3, b0_0, b0_1, s0[0], s0[1], s0[2], s0[3]);
                    mma_m16n8k32_u8s8(s0[4], s0[5], s0[6], s0[7], al0, al1, al2, al3, b1_0, b1_1, s0[4], s0[5], s0[6], s0[7]);
                }
                #pragma unroll
                for (unsigned j = 0; j < 8u; ++j) {
                    blk[j] += (i64)s1[j] * 256LL + (i64)s0[j];
                }
            } else {
                int ok_i32 = (IN_I64 == 0u) ? 1 : __syncthreads_and(local_i32);
                if (ok_i32) {
                    // 4-limb exact path: a = (s8)b3*2^24 + (u8)b2*2^16 + (u8)b1*2^8 + (u8)b0
                    a_smem[0][a_ks][ar][a_w0 ^ ar_sw] = pack_byte3(u[0], u[1], u[2], u[3]);
                    a_smem[0][a_ks][ar][a_w1 ^ ar_sw] = pack_byte3(u[4], u[5], u[6], u[7]);
                    a_smem[1][a_ks][ar][a_w0 ^ ar_sw] = pack_byte2(u[0], u[1], u[2], u[3]);
                    a_smem[1][a_ks][ar][a_w1 ^ ar_sw] = pack_byte2(u[4], u[5], u[6], u[7]);
                    a_smem[2][a_ks][ar][a_w0 ^ ar_sw] = pack_byte1(u[0], u[1], u[2], u[3]);
                    a_smem[2][a_ks][ar][a_w1 ^ ar_sw] = pack_byte1(u[4], u[5], u[6], u[7]);
                    a_smem[3][a_ks][ar][a_w0 ^ ar_sw] = pack_byte0(u[0], u[1], u[2], u[3]);
                    a_smem[3][a_ks][ar][a_w1 ^ ar_sw] = pack_byte0(u[4], u[5], u[6], u[7]);
                    __syncthreads();

                    // Pass A: limbs b3 (s8) and b2 (u8)
                    {
                        int s3[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        int s2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll
                        for (unsigned ks = 0; ks < 2u; ++ks) {
                            unsigned b0_0 = w_smem[ks][n_base + gid][tid4 ^ gid];
                            unsigned b0_1 = w_smem[ks][n_base + gid][(tid4 + 4u) ^ gid];
                            unsigned b1_0 = w_smem[ks][n_base + 8u + gid][tid4 ^ gid];
                            unsigned b1_1 = w_smem[ks][n_base + 8u + gid][(tid4 + 4u) ^ gid];

                            unsigned a3_0 = a_smem[0][ks][m_base + gid][tid4 ^ gid];
                            unsigned a3_1 = a_smem[0][ks][m_base + 8u + gid][tid4 ^ gid];
                            unsigned a3_2 = a_smem[0][ks][m_base + gid][(tid4 + 4u) ^ gid];
                            unsigned a3_3 = a_smem[0][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                            mma_m16n8k32_s8s8(s3[0], s3[1], s3[2], s3[3], a3_0, a3_1, a3_2, a3_3, b0_0, b0_1, s3[0], s3[1], s3[2], s3[3]);
                            mma_m16n8k32_s8s8(s3[4], s3[5], s3[6], s3[7], a3_0, a3_1, a3_2, a3_3, b1_0, b1_1, s3[4], s3[5], s3[6], s3[7]);

                            unsigned a2_0 = a_smem[1][ks][m_base + gid][tid4 ^ gid];
                            unsigned a2_1 = a_smem[1][ks][m_base + 8u + gid][tid4 ^ gid];
                            unsigned a2_2 = a_smem[1][ks][m_base + gid][(tid4 + 4u) ^ gid];
                            unsigned a2_3 = a_smem[1][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                            mma_m16n8k32_u8s8(s2[0], s2[1], s2[2], s2[3], a2_0, a2_1, a2_2, a2_3, b0_0, b0_1, s2[0], s2[1], s2[2], s2[3]);
                            mma_m16n8k32_u8s8(s2[4], s2[5], s2[6], s2[7], a2_0, a2_1, a2_2, a2_3, b1_0, b1_1, s2[4], s2[5], s2[6], s2[7]);
                        }
                        #pragma unroll
                        for (unsigned j = 0; j < 8u; ++j) {
                            blk[j] += (i64)s3[j] * 16777216LL + (i64)s2[j] * 65536LL;
                        }
                    }
                    // Pass B: limbs b1 (u8) and b0 (u8)
                    {
                        int s1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        int s0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                        #pragma unroll
                        for (unsigned ks = 0; ks < 2u; ++ks) {
                            unsigned b0_0 = w_smem[ks][n_base + gid][tid4 ^ gid];
                            unsigned b0_1 = w_smem[ks][n_base + gid][(tid4 + 4u) ^ gid];
                            unsigned b1_0 = w_smem[ks][n_base + 8u + gid][tid4 ^ gid];
                            unsigned b1_1 = w_smem[ks][n_base + 8u + gid][(tid4 + 4u) ^ gid];

                            unsigned a1_0 = a_smem[2][ks][m_base + gid][tid4 ^ gid];
                            unsigned a1_1 = a_smem[2][ks][m_base + 8u + gid][tid4 ^ gid];
                            unsigned a1_2 = a_smem[2][ks][m_base + gid][(tid4 + 4u) ^ gid];
                            unsigned a1_3 = a_smem[2][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                            mma_m16n8k32_u8s8(s1[0], s1[1], s1[2], s1[3], a1_0, a1_1, a1_2, a1_3, b0_0, b0_1, s1[0], s1[1], s1[2], s1[3]);
                            mma_m16n8k32_u8s8(s1[4], s1[5], s1[6], s1[7], a1_0, a1_1, a1_2, a1_3, b1_0, b1_1, s1[4], s1[5], s1[6], s1[7]);

                            unsigned a0_0 = a_smem[3][ks][m_base + gid][tid4 ^ gid];
                            unsigned a0_1 = a_smem[3][ks][m_base + 8u + gid][tid4 ^ gid];
                            unsigned a0_2 = a_smem[3][ks][m_base + gid][(tid4 + 4u) ^ gid];
                            unsigned a0_3 = a_smem[3][ks][m_base + 8u + gid][(tid4 + 4u) ^ gid];
                            mma_m16n8k32_u8s8(s0[0], s0[1], s0[2], s0[3], a0_0, a0_1, a0_2, a0_3, b0_0, b0_1, s0[0], s0[1], s0[2], s0[3]);
                            mma_m16n8k32_u8s8(s0[4], s0[5], s0[6], s0[7], a0_0, a0_1, a0_2, a0_3, b1_0, b1_1, s0[4], s0[5], s0[6], s0[7]);
                        }
                        #pragma unroll
                        for (unsigned j = 0; j < 8u; ++j) {
                            blk[j] += (i64)s1[j] * 256LL + (i64)s0[j];
                        }
                    }
                } else {
                    // Exact i64 fallback for rare IN_I64=1 tiles exceeding int32 range
                    unsigned kn = k1 - kt;
                    if (kn > 64u) kn = 64u;
                    for (unsigned j = 0; j < 8u; ++j) {
                        unsigned tl = m_base + ((j & 2u) ? 8u : 0u) + gid;
                        unsigned rl = n_base + ((j & 4u) ? 8u : 0u) + tid4 * 2u + (j & 1u);
                        unsigned tt = t_tile + tl;
                        unsigned rr = r_tile + rl;
                        if (tt < T && rr < ROWS) {
                            const i64* arow = a64 + (size_t)tt * K + kt;
                            unsigned sw = rl & 7u;
                            i64 acc = 0;
                            for (unsigned kk = 0; kk < kn; ++kk) {
                                unsigned word = w_smem[kk >> 5][rl][((kk & 31u) >> 2) ^ sw];
                                i64 wv = sext8(word >> ((kk & 3u) * 8u));
                                acc += arow[kk] * wv;
                            }
                            blk[j] += acc;
                        }
                    }
                }
            }
        }

        // Exact 512-K block C5 guard (identical to k_gemm / k_gemm_i8)
        #pragma unroll
        for (unsigned j = 0; j < 8u; ++j) {
            unsigned tt = t_tile + m_base + ((j & 2u) ? 8u : 0u) + gid;
            unsigned rr = r_tile + n_base + ((j & 4u) ? 8u : 0u) + tid4 * 2u + (j & 1u);
            if (IN_I64 == 0u && tt < T && rr < ROWS &&
                (blk[j] > 2147483647LL || blk[j] < -2147483648LL)) {
                atomicExch(&err[0], 1u);
            }
            total[j] += blk[j];
        }
        k0 = k1;
    }

    double stepa = (MODE == 0u) ? stepa_ptr[0] : 0.0;
    double vs = (MODE == 1u) ? vs_ptr[0] : 0.0;
    #pragma unroll
    for (unsigned j = 0; j < 8u; ++j) {
        unsigned tt = t_tile + m_base + ((j & 2u) ? 8u : 0u) + gid;
        unsigned rr = r_tile + n_base + ((j & 4u) ? 8u : 0u) + tid4 * 2u + (j & 1u);
        if (tt >= T || rr >= ROWS) continue;
        size_t idx = (size_t)tt * (size_t)ROWS + (size_t)rr;
        if (MODE == 0u) {
            double v = ((double)total[j] * stepa) * s[rr];
            out32[idx] = round_clamp_i32(v);
        } else if (MODE == 1u) {
            double v = (((double)total[j] * vs) * s[rr]) / gainf;
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (MODE == 2u) {
            double v = (double)total[j] * s[rr];
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (out32mode) {
            long long iv = llrint(((double)total[j] * s[rr]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            double v = ((double)total[j] * s[rr]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}

// Device-pointer scalar twin of k_gemm_i4 (zero host download stalls for i4 packs).
extern "C" __global__ void k_gemm_i4_ptr(const int* a32, const i64* a64, const unsigned char* w4,
                                         const double* s, int* out32, i64* out64, unsigned* err,
                                         unsigned T, unsigned K, unsigned ROWS, unsigned MODE,
                                         unsigned IN_I64, const double* vs_ptr, double gainf,
                                         const double* stepa_ptr, unsigned out32mode) {
    double stepa = (MODE == 0u) ? stepa_ptr[0] : 0.0;
    double vs = (MODE == 1u) ? vs_ptr[0] : 0.0;
    unsigned NE = T * ROWS;
    unsigned griddim = gridDim.x * blockDim.x;
    unsigned HS = (K + 1u) / 2u;
    for (unsigned idx = blockIdx.x * blockDim.x + threadIdx.x; idx < NE; idx += griddim) {
        unsigned t = idx / ROWS;
        unsigned r = idx % ROWS;
        const unsigned char* wrow = w4 + (size_t)r * HS;
        i64 total = 0;
        unsigned k0 = 0;
        while (k0 < K) {
            i64 blk = 0;
            unsigned k1 = k0 + 512u < K ? k0 + 512u : K;
            for (unsigned k = k0; k < k1; ++k) {
                unsigned byte = wrow[k >> 1];
                unsigned nib = (k & 1u) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
                i64 w = (nib >= 8u) ? (i64)nib - 16 : (i64)nib;
                i64 av = IN_I64 ? a64[(size_t)t * K + k] : (i64)a32[(size_t)t * K + k];
                blk += av * w;
            }
            if (IN_I64 == 0u && (blk > 2147483647LL || blk < -2147483648LL)) {
                atomicExch(&err[0], 1u);
            }
            total += blk;
            k0 = k1;
        }
        if (MODE == 0u) {
            double v = ((double)total * stepa) * s[r];
            out32[idx] = round_clamp_i32(v);
        } else if (MODE == 1u) {
            double v = (((double)total * vs) * s[r]) / gainf;
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (MODE == 2u) {
            double v = (double)total * s[r];
            out64[idx] = (i64)round_clamp_i32(v);
        } else if (out32mode) {
            long long iv = llrint(((double)total * s[r]) / gainf);
            if (iv > 2147483647LL || iv < -2147483648LL) {
                atomicExch(&err[0], 2u);
            }
            ((int*)out64)[idx] = (int)iv;
        } else {
            double v = ((double)total * s[r]) / gainf;
            double rv = rint(v);
            if (rv >= 9223372036854775808.0 || rv < -9223372036854775808.0) {
                atomicExch(&err[0], 2u);
                out64[idx] = 0;
            } else {
                out64[idx] = (i64)rv;
            }
        }
    }
}

// Parallel per-row RMSNorm: 1 block (256 threads) per row, coalesced loads,
// warp+SMEM tree sum with exact KR-13 err=3 overflow checks.
extern "C" __global__ void __launch_bounds__(256)
k_norm2(const int* __restrict__ in32, const i64* __restrict__ in64,
        const i64* __restrict__ gain, int* __restrict__ out,
        unsigned* __restrict__ err, unsigned T, unsigned N,
        unsigned IN_I64, unsigned SHARED) {
    unsigned row = blockIdx.x;
    if (row >= T) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u;
    unsigned warp = tid >> 5;
    size_t base = (size_t)row * (size_t)N;

    i64 local_ss = 0;
    int local_ovf = 0;
    for (unsigned j = tid; j < N; j += 256u) {
        i64 v = IN_I64 ? in64[base + j] : (i64)in32[base + j];
        if (v > 3037000499LL || v < -3037000499LL) {
            local_ovf = 1;
        } else {
            i64 prod = v * v;
            if (local_ss > VIDI_I64_MAX - prod) {
                local_ovf = 1;
            } else {
                local_ss += prod;
            }
        }
    }

    // Warp reduction of non-negative i64 partial sums + overflow flag
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        i64 other = __shfl_down_sync(0xFFFFFFFFu, local_ss, off);
        int other_ovf = __shfl_down_sync(0xFFFFFFFFu, local_ovf, off);
        if (other_ovf) local_ovf = 1;
        if (local_ss > VIDI_I64_MAX - other) {
            local_ovf = 1;
        } else {
            local_ss += other;
        }
    }

    __shared__ i64 s_ss[8];
    __shared__ int s_ovf[8];
    __shared__ i64 s_rms;
    if (lane == 0u) {
        s_ss[warp] = local_ss;
        s_ovf[warp] = local_ovf;
    }
    __syncthreads();

    if (tid == 0u) {
        i64 ss = 0;
        int ovf = 0;
        #pragma unroll
        for (unsigned w = 0; w < 8u; ++w) {
            if (s_ovf[w]) ovf = 1;
            if (ss > VIDI_I64_MAX - s_ss[w]) {
                ovf = 1;
            } else {
                ss += s_ss[w];
            }
        }
        if (ovf) atomicExch(&err[0], 3u);
        i64 mean = rne_div_i64(ss, (i64)N);
        i64 rms = isqrt_i64(mean > 1 ? mean : 1);
        if (rms < 1) rms = 1;
        s_rms = rms;
    }
    __syncthreads();

    i64 rms = s_rms;
    for (unsigned j = tid; j < N; j += 256u) {
        i64 v = IN_I64 ? in64[base + j] : (i64)in32[base + j];
        i64 y = 0;
        if (v > 2251799813685247LL || v < -2251799813685248LL) {
            atomicExch(&err[0], 3u);
        } else {
            i64 t = rne_div_i64((i64)((unsigned long long)v << 12), rms);
            i64 g = SHARED ? gain[j] : gain[base + j];
            i64 tg = 0;
            if (mul_ovf_i64(t, g, &tg)) {
                atomicExch(&err[0], 3u);
            } else {
                y = rne_shift_i64(tg, 12);
            }
        }
        out[base + j] = clamp_i32_i64(y);
    }
}

// Parallel per-row q16 amax: 1 block (256 threads) per row, warp+SMEM max,
// single atomicMax per row. Preserves |INT32_MIN| = 2^31 via u32 sign-magnitude.
extern "C" __global__ void __launch_bounds__(256)
k_q16amax2(const int* __restrict__ in, unsigned* __restrict__ amax,
           unsigned T, unsigned K) {
    unsigned row = blockIdx.x;
    if (row >= T) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u;
    unsigned warp = tid >> 5;
    size_t base = (size_t)row * (size_t)K;

    unsigned m = 0u;
    for (unsigned j = tid; j < K; j += 256u) {
        int v = in[base + j];
        unsigned a = v < 0 ? (0u - (unsigned)v) : (unsigned)v;
        if (a > m) m = a;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned o = __shfl_down_sync(0xFFFFFFFFu, m, off);
        if (o > m) m = o;
    }
    __shared__ unsigned s_m[8];
    if (lane == 0u) s_m[warp] = m;
    __syncthreads();
    if (tid == 0u) {
        unsigned bm = s_m[0];
        #pragma unroll
        for (unsigned w = 1; w < 8u; ++w) {
            if (s_m[w] > bm) bm = s_m[w];
        }
        atomicMax(&amax[0], bm);
    }
}

// Tiled 16x16 attention scores: padded SMEM stride 129, skips strictly
// upper-triangular tiles, uses exact 2-product i32 windows when tile inputs
// satisfy |x| <= 32767 and falls back seamlessly to KR-13 guarded i64 dot.
extern "C" __global__ void __launch_bounds__(256)
k_scores2(const int* __restrict__ qa, const int* __restrict__ ka,
          const double* __restrict__ qs, const double* __restrict__ ks,
          int* __restrict__ sc, double sqrt_hd, double gainf,
          unsigned T, unsigned NH, unsigned HD, unsigned* __restrict__ err) {
    unsigned ntiles = (T + 15u) / 16u;
    unsigned tiles_per_head = ntiles * ntiles;
    unsigned hh = blockIdx.x / tiles_per_head;
    if (hh >= NH) return;
    unsigned rem = blockIdx.x - hh * tiles_per_head;
    unsigned qi0 = (rem / ntiles) * 16u;
    unsigned ki0 = (rem % ntiles) * 16u;

    unsigned tid = threadIdx.x;
    unsigned qi_l = tid >> 4;
    unsigned ki_l = tid & 15u;
    unsigned qi = qi0 + qi_l;
    unsigned ki = ki0 + ki_l;

    // Strictly upper-triangular tile: every element has ki > qi -> -2147483648
    if (ki0 > qi0 + 15u) {
        if (qi < T && ki < T) {
            sc[(size_t)(qi * NH + hh) * T + ki] = -2147483648;
        }
        return;
    }

    __shared__ int q_smem[16][129];
    __shared__ int k_smem[16][129];

    i64 acc = 0;
    bool ovf = false;
    bool active = (qi < T && ki < T && ki <= qi);

    for (unsigned d0 = 0; d0 < HD; d0 += 128u) {
        unsigned dn = (d0 + 128u < HD) ? 128u : (HD - d0);
        if (d0 > 0u) __syncthreads();

        int local_q16 = 1;
        unsigned r_load = tid >> 4;   // 0..15
        unsigned c_load = tid & 15u;  // 0..15
        unsigned q_row = qi0 + r_load;
        unsigned k_row = ki0 + r_load;
        const int* q_ptr = (q_row < T) ? (qa + (size_t)(q_row * NH + hh) * HD + d0) : 0;
        const int* k_ptr = (k_row < T) ? (ka + (size_t)(k_row * NH + hh) * HD + d0) : 0;

        for (unsigned d = c_load; d < dn; d += 16u) {
            int qv = q_ptr ? q_ptr[d] : 0;
            int kv = k_ptr ? k_ptr[d] : 0;
            q_smem[r_load][d] = qv;
            k_smem[r_load][d] = kv;
            if (((unsigned)qv + 32767u) > 65534u || ((unsigned)kv + 32767u) > 65534u) {
                local_q16 = 0;
            }
        }

        int ok_q16 = __syncthreads_and(local_q16);
        if (active && !ovf) {
            if (ok_q16) {
                // |qv| <= 32767 and |kv| <= 32767 -> |q0*k0 + q1*k1| <= 2*32767^2 < INT32_MAX
                unsigned d = 0;
                for (; d + 2u <= dn; d += 2u) {
                    int p2 = q_smem[qi_l][d] * k_smem[ki_l][d]
                           + q_smem[qi_l][d + 1u] * k_smem[ki_l][d + 1u];
                    acc += (i64)p2;
                }
                if (d < dn) {
                    acc += (i64)q_smem[qi_l][d] * (i64)k_smem[ki_l][d];
                }
            } else {
                for (unsigned d = 0; d < dn; ++d) {
                    i64 a = (i64)q_smem[qi_l][d];
                    i64 bb = (i64)k_smem[ki_l][d];
                    if (a > 3037000499LL || a < -3037000499LL || bb > 3037000499LL
                        || bb < -3037000499LL) {
                        ovf = true;
                        break;
                    }
                    i64 prod = a * bb;
                    if ((prod > 0 && acc > VIDI_I64_MAX - prod)
                        || (prod < 0 && acc < VIDI_I64_MIN - prod)) {
                        ovf = true;
                        break;
                    }
                    acc += prod;
                }
            }
        }
    }

    if (qi < T && ki < T) {
        size_t idx = (size_t)(qi * NH + hh) * T + ki;
        if (ki > qi) {
            sc[idx] = -2147483648;
        } else {
            if (ovf) {
                atomicExch(&err[0], 4u);
                acc = 0;
            }
            double v = ((((double)acc * qs[0]) * ks[0]) / 16777216.0) / sqrt_hd;
            sc[idx] = round_clamp_i32(v * gainf);
        }
    }
}

// Parallel per-row integer softmax: 1 block (256 threads) per (qi, hh) row,
// chain[30] cached in SMEM, warp+SMEM max and i64 sum reductions, exact zero
// fast-skip when x >= 31*2^30 (covers 100% of causal-masked j > qi entries
// plus dead-tail entries with mathematical proof of bit-exactness).
extern "C" __global__ void __launch_bounds__(256, 4)
k_softmax2(const int* __restrict__ in, i64* __restrict__ probs,
           const i64* __restrict__ chain, i64 LOG2E,
           unsigned T, unsigned NH) {
    unsigned row = blockIdx.x;
    if (row >= T * NH) return;
    unsigned tid = threadIdx.x;
    unsigned lane = tid & 31u;
    unsigned warp = tid >> 5;
    unsigned qi = row / NH;
    size_t base = (size_t)row * (size_t)T;

    __shared__ i64 s_chain[30];
    __shared__ i64 s_red[8];
    __shared__ i64 s_scalar;
    if (tid < 30u) s_chain[tid] = chain[tid];

    // Pass 1: row max
    i64 lm = -2147483648LL;
    for (unsigned j = tid; j < T; j += 256u) {
        i64 v = (i64)in[base + j];
        if (v > lm) lm = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        i64 o = __shfl_down_sync(0xFFFFFFFFu, lm, off);
        if (o > lm) lm = o;
    }
    if (lane == 0u) s_red[warp] = lm;
    __syncthreads();
    if (tid == 0u) {
        i64 bm = s_red[0];
        #pragma unroll
        for (unsigned w = 1; w < 8u; ++w) {
            if (s_red[w] > bm) bm = s_red[w];
        }
        s_scalar = bm;
    }
    __syncthreads();
    i64 m = s_scalar;

    // Pass 2 + Pass 3
    if (T <= 512u) {
        // Fast register-cached path: avoids intermediate global write/read of probs
        i64 ev0 = 0;
        i64 ev1 = 0;
        unsigned j0 = tid;
        unsigned j1 = tid + 256u;
        if (j0 < T) {
            i64 v = (i64)in[base + j0];
            if (!(j0 > qi && v == -2147483648LL && m > -2147395000LL && LOG2E == 1549082005LL)) {
                i64 t = rne_shift_i64((v - m) * LOG2E, 12);
                i64 x = -t;
                if (x < 0) x = 0;
                if (x < (31LL << 30)) {
                    ev0 = exp2_neg(x, s_chain);
                }
            }
        }
        if (j1 < T) {
            i64 v = (i64)in[base + j1];
            if (!(j1 > qi && v == -2147483648LL && m > -2147395000LL && LOG2E == 1549082005LL)) {
                i64 t = rne_shift_i64((v - m) * LOG2E, 12);
                i64 x = -t;
                if (x < 0) x = 0;
                if (x < (31LL << 30)) {
                    ev1 = exp2_neg(x, s_chain);
                }
            }
        }
        i64 ls = ev0 + ev1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
        }
        if (lane == 0u) s_red[warp] = ls;
        __syncthreads();
        if (tid == 0u) {
            i64 tot = 0;
            #pragma unroll
            for (unsigned w = 0; w < 8u; ++w) tot += s_red[w];
            if (tot < 1) tot = 1;
            s_scalar = tot;
        }
        __syncthreads();
        i64 s = s_scalar;
        if (j0 < T) {
            probs[base + j0] = (ev0 != 0) ? rne_div_i64(ev0 << 12, s) : 0LL;
        }
        if (j1 < T) {
            probs[base + j1] = (ev1 != 0) ? rne_div_i64(ev1 << 12, s) : 0LL;
        }
    } else {
        i64 ls = 0;
        for (unsigned j = tid; j < T; j += 256u) {
            i64 v = (i64)in[base + j];
            i64 ev = 0;
            if (!(j > qi && v == -2147483648LL && m > -2147395000LL && LOG2E == 1549082005LL)) {
                i64 t = rne_shift_i64((v - m) * LOG2E, 12);
                i64 x = -t;
                if (x < 0) x = 0;
                if (x < (31LL << 30)) {
                    ev = exp2_neg(x, s_chain);
                }
            }
            ls += ev;
            probs[base + j] = ev;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ls += __shfl_down_sync(0xFFFFFFFFu, ls, off);
        }
        if (lane == 0u) s_red[warp] = ls;
        __syncthreads();
        if (tid == 0u) {
            i64 tot = 0;
            #pragma unroll
            for (unsigned w = 0; w < 8u; ++w) tot += s_red[w];
            if (tot < 1) tot = 1;
            s_scalar = tot;
        }
        __syncthreads();
        i64 s = s_scalar;
        for (unsigned j = tid; j < T; j += 256u) {
            i64 ev = probs[base + j];
            probs[base + j] = (ev != 0) ? rne_div_i64(ev << 12, s) : 0LL;
        }
    }
}

// Causal SMEM-tiled wsum: loops ki ONLY over 0..=qi, shares v16 across up to 4
// GQA query heads per block, caches probs tiles in SMEM, and uses branchless
// 8-product i32 accumulation windows flushed to i64 when inputs are in range.
extern "C" __global__ void __launch_bounds__(128)
k_wsum2(const i64* __restrict__ probs, const int* __restrict__ v16,
        i64* __restrict__ out, unsigned T, unsigned NH, unsigned KVH, unsigned HD) {
    unsigned rep = NH / KVH;
    unsigned h_groups = (rep + 3u) / 4u;
    unsigned total_blocks = T * KVH * h_groups;
    if (blockIdx.x >= total_blocks) return;

    unsigned qi = blockIdx.x / (KVH * h_groups);
    unsigned rem = blockIdx.x - qi * (KVH * h_groups);
    unsigned kh = rem / h_groups;
    unsigned hg = rem - kh * h_groups;
    unsigned h_start = kh * rep + hg * 4u;
    unsigned nh_blk = rep - hg * 4u;
    if (nh_blk > 4u) nh_blk = 4u;

    unsigned tid = threadIdx.x;
    __shared__ i64 p_smem[4][64];

    for (unsigned d_base = 0; d_base < HD; d_base += 128u) {
        unsigned dd = d_base + tid;
        i64 acc[4] = {0, 0, 0, 0};

        for (unsigned ki0 = 0; ki0 <= qi; ki0 += 64u) {
            unsigned kn = (ki0 + 64u <= qi + 1u) ? 64u : (qi + 1u - ki0);
            int local_p_ok = 1;
            for (unsigned idx = tid; idx < nh_blk * kn; idx += 128u) {
                unsigned r = idx / kn;
                unsigned k = idx - r * kn;
                i64 pv = probs[(size_t)(qi * NH + h_start + r) * T + ki0 + k];
                p_smem[r][k] = pv;
                if ((unsigned long long)pv > 8192ull) local_p_ok = 0;
            }
            int ok_p = __syncthreads_and(local_p_ok);

            if (dd < HD) {
                unsigned k = 0;
                for (; k + 8u <= kn; k += 8u) {
                    size_t vb0 = (size_t)((ki0 + k) * KVH + kh) * HD + dd;
                    size_t vstr = (size_t)KVH * HD;
                    int v0 = v16[vb0 + 0u * vstr];
                    int v1 = v16[vb0 + 1u * vstr];
                    int v2 = v16[vb0 + 2u * vstr];
                    int v3 = v16[vb0 + 3u * vstr];
                    int v4 = v16[vb0 + 4u * vstr];
                    int v5 = v16[vb0 + 5u * vstr];
                    int v6 = v16[vb0 + 6u * vstr];
                    int v7 = v16[vb0 + 7u * vstr];

                    unsigned vbad = (((unsigned)v0 + 32767u) > 65534u)
                                  | (((unsigned)v1 + 32767u) > 65534u)
                                  | (((unsigned)v2 + 32767u) > 65534u)
                                  | (((unsigned)v3 + 32767u) > 65534u)
                                  | (((unsigned)v4 + 32767u) > 65534u)
                                  | (((unsigned)v5 + 32767u) > 65534u)
                                  | (((unsigned)v6 + 32767u) > 65534u)
                                  | (((unsigned)v7 + 32767u) > 65534u);
                    if (ok_p && !vbad) {
                        for (unsigned r = 0; r < nh_blk; ++r) {
                            int win = (int)p_smem[r][k + 0u] * v0
                                    + (int)p_smem[r][k + 1u] * v1
                                    + (int)p_smem[r][k + 2u] * v2
                                    + (int)p_smem[r][k + 3u] * v3
                                    + (int)p_smem[r][k + 4u] * v4
                                    + (int)p_smem[r][k + 5u] * v5
                                    + (int)p_smem[r][k + 6u] * v6
                                    + (int)p_smem[r][k + 7u] * v7;
                            acc[r] += (i64)win;
                        }
                    } else {
                        for (unsigned r = 0; r < nh_blk; ++r) {
                            acc[r] += p_smem[r][k + 0u] * (i64)v0
                                    + p_smem[r][k + 1u] * (i64)v1
                                    + p_smem[r][k + 2u] * (i64)v2
                                    + p_smem[r][k + 3u] * (i64)v3
                                    + p_smem[r][k + 4u] * (i64)v4
                                    + p_smem[r][k + 5u] * (i64)v5
                                    + p_smem[r][k + 6u] * (i64)v6
                                    + p_smem[r][k + 7u] * (i64)v7;
                        }
                    }
                }
                for (; k < kn; ++k) {
                    int vv = v16[(size_t)((ki0 + k) * KVH + kh) * HD + dd];
                    for (unsigned r = 0; r < nh_blk; ++r) {
                        acc[r] += p_smem[r][k] * (i64)vv;
                    }
                }
            }
            __syncthreads();
        }

        if (dd < HD) {
            for (unsigned r = 0; r < nh_blk; ++r) {
                out[(size_t)(qi * NH + h_start + r) * HD + dd] = acc[r];
            }
        }
    }
}
