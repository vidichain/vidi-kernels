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
    i64 r = x - (q << sh);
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
    unsigned long long lim = neg ? 9223372036854775808ull : 9223372036854775807ull;
    if (ua != 0ull && ub > lim / ua) return true;   // product escapes i64
    unsigned long long up = ua * ub;                // proven in range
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
    __shared__ signed char wtile[GEMM_R_TILE][GEMM_KT];

    unsigned rtiles = ROWS / GEMM_R_TILE;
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
                atile[j][kk] = IN_I64 ? a64[(size_t)tt * K + kt + kk]
                                      : (i64)a32[(size_t)tt * K + kt + kk];
            }
            for (unsigned i = threadIdx.x; i < GEMM_R_TILE * kn; i += blockDim.x) {
                unsigned j = i / kn, kk = i % kn;
                wtile[j][kk] = w8[(size_t)(r_tile + j) * K + kt + kk];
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
        for (unsigned j = 0; j < 4; ++j) {
            if (IN_I64 == 0 && (blk[j] > 2147483647LL || blk[j] < -2147483648LL)) {
                atomicExch(&err[0], 1u);   // same C5 guard, evaluated per output
            }
            total[j] += blk[j];
        }
        k0 = k1;
    }
    unsigned t = t_tile + tl;
    for (unsigned j = 0; j < 4; ++j) {
        unsigned r = r0 + j;
        unsigned idx = t * ROWS + r;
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
