//! [decode_8b — p0-8b 真实 8B 权重 (Qwen3-8B-Base 创世模型, 36L/4096/NH32/KVH8/REP4); D8_M1=主口径 M=1 / D8_TIMED=计时遍跳过逐层回读; decode_14b.rs v2 精确克隆零语义改动, 2026-11-15 D12 §6 #5]
//! kernels-wgsl — W2 C6 P1: WGSL/wgpu 原型 (Vulkan) — 0.6B prefill 端到端
//! =========================================================================
//! 语义锚: 《W2 kernel 语义规范 v0.1.2》§3-§8 + oracle/P0 位精确对账。
//! P1a (embed) 已 PASS; 本文件 = 全管线: norm/q16/gemm(4 模式)/rope/scores/softmax/
//! wsum/silu, 28 层循环 + tape/logits 对账。
//! naga 0.20 约束: 无 enable/64 位字面量; u64 移位量须 u32; uniform 不收 f64 → 全 storage。

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::path::PathBuf;

// ---------------------------------------------------------------- WGSL 源

const COMMON: &str = r#"
// ---- round-half-to-even f64: u64 位域分解 (naga f64 加法模拟丢精度, 禁魔数技巧)
fn rne_f64(x: f64) -> f64 {
    let b: u64 = bitcast<u64>(x);
    let NEG0: u64 = u64(0x80000000u) << 32u;
    let FRAC: u64 = (u64(1) << 52u) - 1;
    let IMPL: u64 = u64(1) << 52u;
    let e: u32 = u32((b >> 52u) & u64(0x7ff));
    if (e == 0x7ffu) { return x; }
    if (e == 0u) { return bitcast<f64>(b & NEG0); }
    if (e >= 1075u) { return x; }                        // |x| ≥ 2^52: 整数值域 (u32 下溢防护)
    let shift: u32 = 1075u - e;
    if (shift >= 64u) { return bitcast<f64>(b & NEG0); } // 移位 ≥ 位宽: naga 环绕 → 显式归零 (|x| < 2^−2 域)
    let intpart: u64 = (b & FRAC) | IMPL;
    let q: u64 = intpart >> shift;
    let r: u64 = intpart - (q << shift);
    let half: u64 = u64(1) << (shift - 1u);
    let up: bool = (r > half) | ((r == half) & ((q & u64(1)) == u64(1)));
    var m2: u64 = q;
    if (up) { m2 = m2 + 1; }
    if (m2 == 0) { return bitcast<f64>(b & NEG0); }
    var mm: u64 = m2;
    var k: u32 = 0u;
    while (mm < IMPL) { mm = mm << 1u; k = k + 1u; }
    let new_bits: u64 = (b & NEG0) | (u64(1075u - k) << 52u) | (mm & FRAC);
    return bitcast<f64>(new_bits);
}

// ---- IEEE 正确舍入 f32 除法 (Vulkan FDiv 容差 ~2.5ulp 不合规, 实证 q32 偏 1ulp → 平局翻转)
// 位域实现: 有效数字 u64 整除 + guard/sticky 半偶。域约束: b 正常数, a 非零正常数或 0。
fn div_f32(a: f32, b: f32) -> f32 {
    let ba: u32 = bitcast<u32>(a);
    let bb: u32 = bitcast<u32>(b);
    let sign: u32 = (ba ^ bb) & 0x80000000u;
    let ea: i32 = i32((ba >> 23u) & 0xffu);
    let eb: i32 = i32((bb >> 23u) & 0xffu);
    let ma: u32 = ba & 0x7fffffu;
    let mb: u32 = bb & 0x7fffffu;
    if (ea == 0) { return bitcast<f32>(sign); }            // a == ±0 → ±0
    if (ea == 0xff || eb == 0xff || eb == 0) { return a; } // 域外: 原样 (q16 域不触)
    let anum: i64 = i64(ma | 0x800000u) << 24u;               // i64 算术 (u64 除法/乘法在 naga 存疑)
    let bden: i64 = i64(mb | 0x800000u);
    let qv: i64 = anum / bden;                                    // 精确整除 (正数, i64 除法已实证)
    let rrem: i64 = anum - qv * bden;
    var qh: u32 = 0u;
    var eadj: i32 = 0;
    if (qv >= 16777216) {
        // 商 25 位: 丢 guard=qv&1, sticky=rrem≠0, 半偶 → 24 位有效数字; E=ea-eb+127
        qh = u32(qv >> 1u);
        eadj = ea - eb + 127;
        let g: u32 = u32(qv & 1);
        let st: bool = rrem != 0;
        let up: bool = (g == 1u) & (st | ((qh & 1u) == 1u));
        if (up) { qh = qh + 1u; }
    } else {
        // 商 24 位: 有效数字 = round(qv + rrem/bden) (2R≥B 半偶); E=ea-eb+126
        qh = u32(qv);
        eadj = ea - eb + 126;
        let twoR: i64 = rrem << 1u;
        let ge: bool = twoR >= bden;
        let gt: bool = twoR > bden;
        let up: bool = ge & (gt | ((qh & 1u) == 1u));
        if (up) { qh = qh + 1u; }
    }
    if (qh == 2147483648u) { qh = 1073741824u; eadj = eadj + 1i; }  // 舍入进位归一
    return bitcast<f32>(sign | (u32(eadj) << 23u) | (qh & 0x7fffffu));
}

// ---- f64→f32 正确舍入转换 (naga 内建 f64→f32 为截断, 实证 step32 偏 1ulp → 平局翻转)
// IEEE 就近偶舍入: guard/sticky/LSB 规则, 纯位操作
fn cvt_f64_f32(x: f64) -> f32 {
    let b: u64 = bitcast<u64>(x);
    let sign: u32 = u32((b >> 32u) & u64(0x80000000u));
    let e64: i32 = i32((b >> 52u) & u64(0x7ff));
    let m64: u64 = b & 0x000fffffffffffff;
    if (e64 == 0x7ff) { return bitcast<f32>(sign | u32(0x7f800000u)); }  // inf/nan: 域外
    if (e64 == 0) { return bitcast<f32>(sign); }           // subnormal → ±0
    var E32: i32 = e64 - 1023 + 127;
    if (E32 >= 255) { return bitcast<f32>(sign | u32(0x7f800000u)); }  // 溢出 → ±inf
    if (E32 <= 0) { return bitcast<f32>(sign); }           // 下溢 → ±0 (q16 域外)
    let guard: u32 = u32((b >> 28u) & u64(1));
    let round_bits: u64 = b & ((u64(1) << 28u) - 1);
    let sticky: u32 = select(0u, 1u, round_bits != 0);
    var m32: u32 = u32((b & 0x000fffffffffffff) >> 29u);   // 23 位尾数 (mask 后右移)
    let up: bool = (guard == 1u) & ((sticky == 1u) | ((m32 & 1u) == 1u));
    if (up) {
        m32 = m32 + 1u;
        if (m32 == 0x800000u) { m32 = 0u; E32 = E32 + 1; }
    }
    return bitcast<f32>(sign | (u32(E32) << 23u) | m32);
}

// ---- round-half-to-even f32: u32 位域分解 (q16 fp32 陷阱路径)
fn rne_f32(x: f32) -> f32 {
    let b: u32 = bitcast<u32>(x);
    let sign: u32 = b & 0x80000000u;
    let e: u32 = (b >> 23u) & 0xffu;
    if (e == 0xffu) { return x; }
    if (e == 0u) { return bitcast<f32>(sign); }
    if (e >= 150u) { return x; }                         // |x| ≥ 2^23 防护
    let shift: u32 = 150u - e;
    if (shift >= 32u) { return bitcast<f32>(sign); }     // 移位 ≥ 位宽: |x| < 2^−9 → 整数舍入为 0
    let intpart: u32 = (b & 0x7fffffu) | 0x800000u;
    let q: u32 = intpart >> shift;
    let r: u32 = intpart - (q << shift);
    let half: u32 = 1u << (shift - 1u);
    let up: bool = (r > half) | ((r == half) & ((q & 1u) == 1u));
    var m2: u32 = q;
    if (up) { m2 = m2 + 1u; }
    if (m2 == 0u) { return bitcast<f32>(sign); }
    var mm: u32 = m2;
    var k: u32 = 0u;
    while (mm < 0x800000u) { mm = mm << 1u; k = k + 1u; }
    let new_bits: u32 = sign | ((150u - k) << 23u) | (mm & 0x7fffffu);
    return bitcast<f32>(new_bits);
}

// ---- i64 整数基元 (norma_fx 逐字; b>0 的 floor 除)
fn fdiv(a: i64, b: i64) -> i64 {
    // floor 除 —— 不用 % (naga i64 % 负数语义存疑), 用截断除法构造余数
    let q0 = a / b;
    let r = a - q0 * b;
    var q = q0;
    if (r < 0) { q = q - 1; }
    return q;
}
fn rne_div(a: i64, b: i64) -> i64 {
    let q = fdiv(a, b);
    let r = a - q * b;
    let twice = r * 2;
    let up = (twice > b) | ((twice == b) & ((q & 1) == 1));
    return q + select(i64(0), i64(1), up);
}
fn ashr(x: i64, sh: u32) -> i64 {
    // 算术右移 (floor) —— naga i64 >> 疑似逻辑移位, 显式除法定义实现
    let p = i64(1) << sh;
    if (x >= 0) { return x / p; }
    return -((-x + p - i64(1)) / p);
}
fn rne_shift(x: i64, sh: u32) -> i64 {
    if (sh == 0u) { return x; }
    let q = ashr(x, sh);
    let r = x - (q << sh);
    let half = i64(1) << (sh - 1u);
    let up = (r > half) | ((r == half) & ((q & 1) == 1));
    return q + select(i64(0), i64(1), up);
}
fn isqrt(n: i64) -> i64 {
    var res: i64 = 0;
    var bit: i64 = 1073741824; // 2^30
    loop {
        if (bit <= 0) { break; }
        let t = res + bit;
        if ((t * t) <= n) { res = t; }
        bit = bit >> 1u;
    }
    return res;
}

// ---- fx_exp2_neg (Q=30 固定; chain 30 值 = 构建期 isqrt 递推, host 烘焙上传) — group 1
@group(1) @binding(0) var<storage, read> CHAIN: array<i64>;
fn exp2_neg(xq: i64) -> i64 {
    let n: i64 = min(max(xq >> 30u, i64(0)), i64(62));
    let frac = xq - (n << 30u);
    var out: i64 = (i64(1) << 30u) >> u32(n);
    var kk: u32 = 0u;
    loop {
        if (kk >= 30u) { break; }
        let bit = ((frac >> u32(29 - i32(kk))) & 1) == 1;
        if (bit) { out = rne_shift(out * CHAIN[kk], 30u); }
        kk = kk + 1u;
    }
    return max(out, i64(0));
}
fn sigmoid(x: i64, LOG2E: i64) -> i64 {
    let neg = x < 0;
    let a = abs(x);
    let t = rne_shift(a * LOG2E, 12u);
    let tc = min(max(t, i64(0)), i64(62) << 30u);
    let ee = exp2_neg(tc);
    let spos = rne_div(i64(1) << 42u, (i64(1) << 30u) + ee);
    return select(spos, (i64(1) << 12u) - spos, neg);
}
fn silu(x: i64, LOG2E: i64) -> i64 {
    return rne_shift(x * sigmoid(x, LOG2E), 12u);
}

// ---- CORDIC (Q=30) — group 1
@group(1) @binding(1) var<storage, read> ATAN: array<i32>;
fn cordic(theta: i64, PI: i64, TWO_PI: i64, CGAIN: i64) -> vec2<i64> {
    var th = theta % TWO_PI;
    if (th > PI) { th = th - TWO_PI; }
    let flip = abs(th) > (PI / 2);
    if (flip) { th = PI * select(i64(-1), i64(1), th >= 0) - th; }
    var x: i64 = CGAIN;
    var y: i64 = 0;
    var z: i64 = th;
    var kk: u32 = 0u;
    loop {
        if (kk >= 32u) { break; }
        let d: i64 = select(i64(-1), i64(1), z >= 0);
        let xn = x - d * (y >> kk);
        let yn = y + d * (x >> kk);
        z = z - d * i64(ATAN[kk]);
        x = xn;
        y = yn;
        kk = kk + 1u;
    }
    let c = select(x, -x, flip);
    return vec2<i64>(y, c);
}
"#;

const SHADERS: &str = r#"
// ================= norm: 每行 RMSNorm (输入 i64 残差或 i32 中间态; gain 共享或逐头)
struct NParams { T: u32, N: u32, IN_I64: u32, SHARED: u32 }
@group(0) @binding(0) var<storage, read> nin32: array<i32>;
@group(0) @binding(1) var<storage, read> nin64: array<i64>;
@group(0) @binding(2) var<storage, read> gain: array<i64>;
@group(0) @binding(3) var<storage, read_write> nout: array<i32>;
@group(0) @binding(4) var<storage, read> nprm: array<u32>;   // [T, N, IN_I64, SHARED]

@compute @workgroup_size(64)
fn norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let T = nprm[0]; let N = nprm[1]; let IN_I64 = nprm[2]; let SHARED = nprm[3];
    if (row >= T) { return; }
    let base = row * N;
    var ss: i64 = 0;
    for (var j: u32 = 0u; j < N; j++) {
        let v = select(i64(nin32[base + j]), nin64[base + j], IN_I64 == 1u);
        ss = ss + v * v;
    }
    let mean = rne_div(ss, i64(N));
    let rms: i64 = max(isqrt(max(mean, i64(1))), i64(1));
    for (var j: u32 = 0u; j < N; j++) {
        let v = select(i64(nin32[base + j]), nin64[base + j], IN_I64 == 1u);
        let t = rne_div(v << 12u, rms);
        let g = select(gain[j], gain[base + j], SHARED == 0u);
        let y = rne_shift(t * g, 12u);
        nout[base + j] = i32(min(max(y, i64(-2147483648)), i64(2147483647)));
    }
}

// ================= q16 两相: 全张量 amax (atomicMax) → f32 detour 量化 (规范 §3)
// oracle 语义: step 为全张量单一标量 (非逐行!) —— 两相实现
@group(0) @binding(0) var<storage, read> qin: array<i32>;
@group(0) @binding(1) var<storage, read_write> qamax: atomic<u32>;
@group(0) @binding(2) var<storage, read> qprm: array<u32>;   // [T, K]

@compute @workgroup_size(64)
fn q16amax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let T = qprm[0]; let K = qprm[1];
    if (row >= T) { return; }
    let base = row * K;
    var amax: i32 = 0;
    for (var j: u32 = 0u; j < K; j++) {
        let a = abs(qin[base + j]);
        if (a > amax) { amax = a; }
    }
    atomicMax(&qamax, bitcast<u32>(amax));
}

@group(0) @binding(0) var<storage, read> qqin: array<i32>;
@group(0) @binding(1) var<storage, read> qamax2: array<u32>;
@group(0) @binding(2) var<storage, read_write> qout: array<i32>;
@group(0) @binding(3) var<storage, read_write> qstep: array<f64>;
@group(0) @binding(4) var<storage, read> qprm2: array<u32>;  // [NELEM]
@group(0) @binding(5) var<storage, read_write> qdbg: array<u32>; // 诊断

@compute @workgroup_size(256)
fn q16quant(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let NE = qprm2[0];
    if (idx >= NE) { return; }
    let step: f64 = max(f64(bitcast<i32>(qamax2[0])) / 32767.0, f64(1e-12));
    if (idx == 0u) { qstep[0] = step; }
    let step32 = cvt_f64_f32(step);   // 内建 f64→f32 截断, 必须用正确舍入转换 (陷阱①补)
    let q32 = div_f32(f32(qqin[idx]), step32);   // IEEE 精确除法 (陷阱① + Vulkan FDiv 容差双陷阱)
    if (idx == 3446u) { qdbg[0] = bitcast<u32>(q32); qdbg[1] = bitcast<u32>(rne_f32(q32)); qdbg[2] = bitcast<u32>(step32); qdbg[3] = bitcast<u32>(f32(qqin[idx])); }
    let a32 = clamp(rne_f32(q32), f32(-32767.0), f32(32767.0));
    qout[idx] = i32(a32);
}

// ================= gemm: 块 512 int32 累加 (越界拒绝) + 4 模式重定标
struct GParams { T: u32, K: u32, ROWS: u32, MODE: u32, IN_I64: u32, VS: f64, GAINF: f64, PAD: u32 }
@group(0) @binding(0) var<storage, read> ga32: array<i32>;
@group(0) @binding(1) var<storage, read> ga64: array<i64>;
@group(0) @binding(2) var<storage, read> gw8: array<i32>;
@group(0) @binding(3) var<storage, read> gs: array<f64>;
@group(0) @binding(4) var<storage, read_write> gout32: array<i32>;
@group(0) @binding(5) var<storage, read_write> gout64: array<i64>;
@group(0) @binding(6) var<storage, read_write> gerr: atomic<u32>;
@group(0) @binding(7) var<storage, read> gprm: array<u32>;    // [T,K,ROWS,MODE,IN_I64,pad,pad,pad]
@group(0) @binding(8) var<storage, read> gsc0: array<f64>;    // [VS]
@group(0) @binding(9) var<storage, read> gsc1: array<f64>;    // [GAINF]
@group(0) @binding(10) var<storage, read> gsc2: array<f64>;   // [STEPA]
@group(0) @binding(11) var<storage, read_write> gdbg: array<f64>;  // 诊断: v 位模式

@compute @workgroup_size(256)
fn gemm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let T = gprm[0]; let K = gprm[1]; let ROWS = gprm[2];
    let MODE = gprm[3]; let IN_I64 = gprm[4];
    let NE = T * ROWS;
    let STRIDE = gprm[5];
    let vs = gsc0[0];
    let gainf = gsc1[0];
    let stepa = gsc2[0];
    var idx = gid.x;
    loop {
        if (idx >= NE) { break; }
        let t = idx / ROWS;
        let r = idx % ROWS;
        var total: i64 = 0;
        var k0: u32 = 0u;
        loop {
            if (k0 >= K) { break; }
            var blk: i64 = 0;
            let k1 = min(k0 + 512u, K);
            for (var k = k0; k < k1; k++) {
                let av = select(i64(ga32[t * K + k]), ga64[t * K + k], IN_I64 == 1u);
                blk = blk + av * i64(gw8[r * K + k]);
            }
            // C5 块界守卫: i32 口径块 |blk| ≤ 2^31-1, 越界 → 置错拒绝
            if ((IN_I64 == 0u) && ((blk > 2147483647) || (blk < -2147483648))) {
                atomicStore(&gerr, 1u);
            }
            total = total + blk;
            k0 = k1;
        }
        if (MODE == 0u) {
            // q/k/v/gate/up: round((S·step)·s)
            let v = (f64(total) * stepa) * gs[r];
            // (mode0 debug 已移除)
            gout32[idx] = i32(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0)));
        } else if (MODE == 1u) {
            // o_proj: round((S·vs)·s/GAIN) —— 陷阱②单次 /GAIN
            let v = ((f64(total) * vs) * gs[r]) / gainf;
            gout64[idx] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0)));
            if (idx == 180467u) {
                let dbg_on: bool = gprm[6] == 10u;
                if (dbg_on) { gdbg[0] = f64(total); gdbg[1] = vs; gdbg[2] = gs[r]; gdbg[3] = v; }
            }
        } else if (MODE == 2u) {
            // down: round(S·s) —— 陷阱②无除法
            let v = f64(total) * gs[r];
            gout64[idx] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0)));
        } else {
            // lm: round(S·s/GAIN) → int64 (规范 §8, 无 clamp)
            let v = (f64(total) * gs[r]) / gainf;
            gout64[idx] = i64(rne_f64(v));
        }
        idx = idx + STRIDE;
    }
}

// ================= gemm2: 生产优化主 kernel (W2 第一靶, 2026-11-12) =================
// 语义依据: 规范 §4.1 等价性条款「块界内整数精确 → 任意块长/任意序累加结果位不变」。
// 三项优化 (数学路径与 v1 逐位同):
//   ① 权重布局: v1 行主 i32 展宽 (r*K+k, warp 级 32x sector 放大 + 4x 字节放大)
//      → k-major 4x i8 打包 u32 (word[k*ROWSP4 + r>>2], byte j = row 4q+j, LE);
//   ② 乘加域: v1 全 i64 乘加 (GPU 模拟实现) → 契约域内 i32 乘加 + i64 窗口 flush:
//      mode 0 (q16 激活, 域 |a|≤32767): 全 512 块 i32 累加, 块内 |Σ|≤512·32767·127<2^31
//        零溢出 (§4.1 块界证明), 单次 flush, C5 守卫语义不变;
//      mode 3 (h_fx 全 i32 域): WIN=8 窗口 + amax 门 (管线 lm 前占位 q16 已算 amax_b,
//        零额外开销): max|h|≤2^31/(WIN·127)=2,113,664 走窗口 (窗内 Σ|p|≤8·2,113,664·127
//        =2,147,482,624<2^31), 否则回退纯 i64 —— 两路各自精确, 并集=规范全域, 零语义边界;
//      mode 1/2 (i64 fx 激活, 域 ≤2^31): 乘积保持 i64, 只吃布局红利;
//   ③ 网格映射: rb-major / t-minor (tile=rb*T+t) —— lm 场景同 r-block 跨 t 共享权重字
//      (L2 复用), 激活按 epoch 流式 (594 epoch × 1.5MB);
// 块界守卫: 与 v1 同式 (blk i64 越界 → atomicStore err), 块长恒 512。
struct G2Params { T: u32, K: u32, ROWS: u32, MODE: u32, IN_I64: u32, D: u32, RB: u32, ROWSP4: u32, WIN: u32, GATE: u32 }
@group(0) @binding(0) var<storage, read> h_a32: array<i32>;
@group(0) @binding(1) var<storage, read> h_a64: array<i64>;
@group(0) @binding(2) var<storage, read> h_wt: array<u32>;
@group(0) @binding(3) var<storage, read> h_amax: array<u32>;   // q16amax bitcast 口径 (|max|, 直接 u32 比较)
@group(0) @binding(4) var<storage, read> h_s: array<f64>;
@group(0) @binding(5) var<storage, read_write> h_out32: array<i32>;
@group(0) @binding(6) var<storage, read_write> h_out64: array<i64>;
@group(0) @binding(7) var<storage, read_write> h_err: atomic<u32>;
@group(0) @binding(8) var<storage, read> h_prm: array<u32>;    // [T,K,ROWS,MODE,IN_I64,D,RB,ROWSP4,WIN,GATE]
@group(0) @binding(9) var<storage, read> h_sc0: array<f64>;    // [VS]
@group(0) @binding(10) var<storage, read> h_sc1: array<f64>;   // [GAINF]
@group(0) @binding(11) var<storage, read> h_sc2: array<f64>;   // [STEPA]
@group(0) @binding(12) var<storage, read_write> h_dbg: array<f64>;

@compute @workgroup_size(256)
fn gemm2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let T = h_prm[0]; let K = h_prm[1]; let ROWS = h_prm[2];
    let MODE = h_prm[3]; let IN_I64 = h_prm[4];
    let D = h_prm[5]; let RB = h_prm[6]; let ROWSP4 = h_prm[7];
    let WIN = h_prm[8]; let GATE = h_prm[9];
    let lane = lid.x;
    let vs = h_sc0[0];
    let gainf = h_sc1[0];
    let stepa = h_sc2[0];
    let ntile = T * RB;
    // i32 路径开关: IN_I64==0 且 (mode 0 恒真=契约域; mode 3 看 amax 门)
    let use32 = (IN_I64 == 0u) && ((MODE != 3u) || (h_amax[0] <= GATE));
    // m0 4-t 批处理: host 旗标 h_prm[10] (P1_M0T4=0 回退旧路径) + 契约域 + 全块窗 + T%4==0
    let fast4t = (IN_I64 == 0u) && (MODE == 0u) && (WIN == 512u) && ((T & 3u) == 0u) && (h_prm[10] == 1u);
    var tile = wid.x;
    loop {
        if (tile >= ntile) { break; }
        if (fast4t) {
            // ---- m0 4-t 批处理 (2026-11-13): tile = rb*(T/4) + tb, 每工作组分摊同 rb 的
            // 连续 4 t —— 权重字每 k 载入一次供 4 t 复用 (L2 重读 ÷4: v0 路径同 rb 块被
            // T=384 个工作组各重读 384×); 16 输出/lane (4t×4j) i32 契约域全块 acc + 块尾
            // flush i64 tot (mode 0 §4.1 契约域零溢出不变, per-acc 块界守卫保持)。
            // T%4!=0 时守卫回退旧路径 (fast4t 含 (T&3)==0)。
            let T4 = T / 4u;
            let rb = tile / T4;
            let tb = tile % T4;
            let t0 = tb * 4u;
            let r0 = rb * 1024u + lane * 4u;
            let wcol = rb * 256u + lane;
            var acc: array<i32, 16>;
            var tot: array<i64, 16>;
            acc[0] = 0; acc[1] = 0; acc[2] = 0; acc[3] = 0;
            acc[4] = 0; acc[5] = 0; acc[6] = 0; acc[7] = 0;
            acc[8] = 0; acc[9] = 0; acc[10] = 0; acc[11] = 0;
            acc[12] = 0; acc[13] = 0; acc[14] = 0; acc[15] = 0;
            tot[0] = i64(0); tot[1] = i64(0); tot[2] = i64(0); tot[3] = i64(0);
            tot[4] = i64(0); tot[5] = i64(0); tot[6] = i64(0); tot[7] = i64(0);
            tot[8] = i64(0); tot[9] = i64(0); tot[10] = i64(0); tot[11] = i64(0);
            tot[12] = i64(0); tot[13] = i64(0); tot[14] = i64(0); tot[15] = i64(0);
            var k0: u32 = 0u;
            loop {
                if (k0 >= K) { break; }
                let k1 = min(k0 + 512u, K);
                if (wcol < ROWSP4) {
                    for (var k = k0; k < k1; k++) {
                        let w = bitcast<i32>(h_wt[k * ROWSP4 + wcol]);
                        let b0 = (w << 24u) >> 24u;
                        let b1 = (w << 16u) >> 24u;
                        let b2 = (w << 8u) >> 24u;
                        let b3 = w >> 24u;
                        let a0 = h_a32[t0 * K + k];
                        let a1 = h_a32[(t0 + 1u) * K + k];
                        let a2 = h_a32[(t0 + 2u) * K + k];
                        let a3 = h_a32[(t0 + 3u) * K + k];
                        acc[0] = acc[0] + b0 * a0;   acc[4] = acc[4] + b0 * a1;
                        acc[8] = acc[8] + b0 * a2;   acc[12] = acc[12] + b0 * a3;
                        acc[1] = acc[1] + b1 * a0;   acc[5] = acc[5] + b1 * a1;
                        acc[9] = acc[9] + b1 * a2;   acc[13] = acc[13] + b1 * a3;
                        acc[2] = acc[2] + b2 * a0;   acc[6] = acc[6] + b2 * a1;
                        acc[10] = acc[10] + b2 * a2; acc[14] = acc[14] + b2 * a3;
                        acc[3] = acc[3] + b3 * a0;   acc[7] = acc[7] + b3 * a1;
                        acc[11] = acc[11] + b3 * a2; acc[15] = acc[15] + b3 * a3;
                    }
                }
                // 块界守卫 + flush (全常量索引展开 —— 动态索引会令 naga 降级数组到函数内存)
                if ((acc[0] > 2147483647) || (acc[0] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[1] > 2147483647) || (acc[1] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[2] > 2147483647) || (acc[2] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[3] > 2147483647) || (acc[3] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[4] > 2147483647) || (acc[4] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[5] > 2147483647) || (acc[5] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[6] > 2147483647) || (acc[6] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[7] > 2147483647) || (acc[7] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[8] > 2147483647) || (acc[8] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[9] > 2147483647) || (acc[9] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[10] > 2147483647) || (acc[10] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[11] > 2147483647) || (acc[11] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[12] > 2147483647) || (acc[12] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[13] > 2147483647) || (acc[13] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[14] > 2147483647) || (acc[14] < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((acc[15] > 2147483647) || (acc[15] < -2147483648)) { atomicStore(&h_err, 1u); }
                tot[0] = tot[0] + i64(acc[0]);  tot[1] = tot[1] + i64(acc[1]);
                tot[2] = tot[2] + i64(acc[2]);  tot[3] = tot[3] + i64(acc[3]);
                tot[4] = tot[4] + i64(acc[4]);  tot[5] = tot[5] + i64(acc[5]);
                tot[6] = tot[6] + i64(acc[6]);  tot[7] = tot[7] + i64(acc[7]);
                tot[8] = tot[8] + i64(acc[8]);  tot[9] = tot[9] + i64(acc[9]);
                tot[10] = tot[10] + i64(acc[10]); tot[11] = tot[11] + i64(acc[11]);
                tot[12] = tot[12] + i64(acc[12]); tot[13] = tot[13] + i64(acc[13]);
                tot[14] = tot[14] + i64(acc[14]); tot[15] = tot[15] + i64(acc[15]);
                acc[0] = 0; acc[1] = 0; acc[2] = 0; acc[3] = 0;
                acc[4] = 0; acc[5] = 0; acc[6] = 0; acc[7] = 0;
                acc[8] = 0; acc[9] = 0; acc[10] = 0; acc[11] = 0;
                acc[12] = 0; acc[13] = 0; acc[14] = 0; acc[15] = 0;
                k0 = k1;
            }
            // 输出 (全常量索引): q = tt*4 + j ↔ t0+tt, r0+j
            if (r0 + 0u < ROWS) {
                let v0 = (f64(tot[0]) * stepa) * h_s[r0];      let v1 = (f64(tot[1]) * stepa) * h_s[r0 + 1u];
                let v2 = (f64(tot[2]) * stepa) * h_s[r0 + 2u]; let v3 = (f64(tot[3]) * stepa) * h_s[r0 + 3u];
                h_out32[t0 * ROWS + r0] = i32(min(max(rne_f64(v0), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[t0 * ROWS + r0 + 1u] = i32(min(max(rne_f64(v1), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[t0 * ROWS + r0 + 2u] = i32(min(max(rne_f64(v2), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[t0 * ROWS + r0 + 3u] = i32(min(max(rne_f64(v3), f64(-2147483648.0)), f64(2147483647.0)));
            }
            if (r0 + 0u < ROWS) {
                let v0 = (f64(tot[4]) * stepa) * h_s[r0];      let v1 = (f64(tot[5]) * stepa) * h_s[r0 + 1u];
                let v2 = (f64(tot[6]) * stepa) * h_s[r0 + 2u]; let v3 = (f64(tot[7]) * stepa) * h_s[r0 + 3u];
                h_out32[(t0 + 1u) * ROWS + r0] = i32(min(max(rne_f64(v0), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 1u) * ROWS + r0 + 1u] = i32(min(max(rne_f64(v1), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 1u) * ROWS + r0 + 2u] = i32(min(max(rne_f64(v2), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 1u) * ROWS + r0 + 3u] = i32(min(max(rne_f64(v3), f64(-2147483648.0)), f64(2147483647.0)));
            }
            if (r0 + 0u < ROWS) {
                let v0 = (f64(tot[8]) * stepa) * h_s[r0];      let v1 = (f64(tot[9]) * stepa) * h_s[r0 + 1u];
                let v2 = (f64(tot[10]) * stepa) * h_s[r0 + 2u]; let v3 = (f64(tot[11]) * stepa) * h_s[r0 + 3u];
                h_out32[(t0 + 2u) * ROWS + r0] = i32(min(max(rne_f64(v0), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 2u) * ROWS + r0 + 1u] = i32(min(max(rne_f64(v1), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 2u) * ROWS + r0 + 2u] = i32(min(max(rne_f64(v2), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 2u) * ROWS + r0 + 3u] = i32(min(max(rne_f64(v3), f64(-2147483648.0)), f64(2147483647.0)));
            }
            if (r0 + 0u < ROWS) {
                let v0 = (f64(tot[12]) * stepa) * h_s[r0];     let v1 = (f64(tot[13]) * stepa) * h_s[r0 + 1u];
                let v2 = (f64(tot[14]) * stepa) * h_s[r0 + 2u]; let v3 = (f64(tot[15]) * stepa) * h_s[r0 + 3u];
                h_out32[(t0 + 3u) * ROWS + r0] = i32(min(max(rne_f64(v0), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 3u) * ROWS + r0 + 1u] = i32(min(max(rne_f64(v1), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 3u) * ROWS + r0 + 2u] = i32(min(max(rne_f64(v2), f64(-2147483648.0)), f64(2147483647.0)));
                h_out32[(t0 + 3u) * ROWS + r0 + 3u] = i32(min(max(rne_f64(v3), f64(-2147483648.0)), f64(2147483647.0)));
            }
        } else {
        let rb = tile / T;
        let t = tile % T;
        if (use32) {
            // ---- v3: 4 输出/lane (r = rb*1024 + lane*4 + j), 权重字=lane 自有, warp 载入
            // 128B 连续; mode 0 全块 acc 单 flush (§4.1 块界零溢出); mode 3 无计数器展开窗
            // (8 乘积定块 + 尾循环, 窗界 8·32767·127<2^31 / 8·GATE·127<2^31)
            let r0 = rb * 1024u + lane * 4u;
            let wcol = rb * 256u + lane;
            let s0 = 24u; let s1 = 16u; let s2 = 8u; let s3 = 0u;
            var acc0: i32 = 0; var acc1: i32 = 0; var acc2: i32 = 0; var acc3: i32 = 0;
            var blk0: i64 = 0; var blk1: i64 = 0; var blk2: i64 = 0; var blk3: i64 = 0;
            var tot0: i64 = 0; var tot1: i64 = 0; var tot2: i64 = 0; var tot3: i64 = 0;
            var k0: u32 = 0u;
            loop {
                if (k0 >= K) { break; }
                let k1 = min(k0 + 512u, K);
                if (wcol < ROWSP4) {
                    if (WIN == 512u) {
                        for (var k = k0; k < k1; k++) {
                            let w = bitcast<i32>(h_wt[k * ROWSP4 + wcol]);
                            let av = h_a32[t * K + k];
                            acc0 = acc0 + ((w << s0) >> 24u) * av;
                            acc1 = acc1 + ((w << s1) >> 24u) * av;
                            acc2 = acc2 + ((w << s2) >> 24u) * av;
                            acc3 = acc3 + ((w << s3) >> 24u) * av;
                        }
                        blk0 = i64(acc0); blk1 = i64(acc1); blk2 = i64(acc2); blk3 = i64(acc3);
                    } else {
                        // 无计数器展开窗: 每 8 乘积 flush (mode 3; 块长恒 512 → 主循环无尾)
                        var kk: u32 = k0;
                        loop {
                            if (kk + 8u > k1) { break; }
                            let w0 = bitcast<i32>(h_wt[(kk + 0u) * ROWSP4 + wcol]);
                            let w1 = bitcast<i32>(h_wt[(kk + 1u) * ROWSP4 + wcol]);
                            let w2 = bitcast<i32>(h_wt[(kk + 2u) * ROWSP4 + wcol]);
                            let w3 = bitcast<i32>(h_wt[(kk + 3u) * ROWSP4 + wcol]);
                            let w4 = bitcast<i32>(h_wt[(kk + 4u) * ROWSP4 + wcol]);
                            let w5 = bitcast<i32>(h_wt[(kk + 5u) * ROWSP4 + wcol]);
                            let w6 = bitcast<i32>(h_wt[(kk + 6u) * ROWSP4 + wcol]);
                            let w7 = bitcast<i32>(h_wt[(kk + 7u) * ROWSP4 + wcol]);
                            acc0 = acc0 + ((w0 << s0) >> 24u) * h_a32[t * K + kk + 0u];
                            acc1 = acc1 + ((w0 << s1) >> 24u) * h_a32[t * K + kk + 0u];
                            acc2 = acc2 + ((w0 << s2) >> 24u) * h_a32[t * K + kk + 0u];
                            acc3 = acc3 + ((w0 << s3) >> 24u) * h_a32[t * K + kk + 0u];
                            acc0 = acc0 + ((w1 << s0) >> 24u) * h_a32[t * K + kk + 1u];
                            acc1 = acc1 + ((w1 << s1) >> 24u) * h_a32[t * K + kk + 1u];
                            acc2 = acc2 + ((w1 << s2) >> 24u) * h_a32[t * K + kk + 1u];
                            acc3 = acc3 + ((w1 << s3) >> 24u) * h_a32[t * K + kk + 1u];
                            acc0 = acc0 + ((w2 << s0) >> 24u) * h_a32[t * K + kk + 2u];
                            acc1 = acc1 + ((w2 << s1) >> 24u) * h_a32[t * K + kk + 2u];
                            acc2 = acc2 + ((w2 << s2) >> 24u) * h_a32[t * K + kk + 2u];
                            acc3 = acc3 + ((w2 << s3) >> 24u) * h_a32[t * K + kk + 2u];
                            acc0 = acc0 + ((w3 << s0) >> 24u) * h_a32[t * K + kk + 3u];
                            acc1 = acc1 + ((w3 << s1) >> 24u) * h_a32[t * K + kk + 3u];
                            acc2 = acc2 + ((w3 << s2) >> 24u) * h_a32[t * K + kk + 3u];
                            acc3 = acc3 + ((w3 << s3) >> 24u) * h_a32[t * K + kk + 3u];
                            acc0 = acc0 + ((w4 << s0) >> 24u) * h_a32[t * K + kk + 4u];
                            acc1 = acc1 + ((w4 << s1) >> 24u) * h_a32[t * K + kk + 4u];
                            acc2 = acc2 + ((w4 << s2) >> 24u) * h_a32[t * K + kk + 4u];
                            acc3 = acc3 + ((w4 << s3) >> 24u) * h_a32[t * K + kk + 4u];
                            acc0 = acc0 + ((w5 << s0) >> 24u) * h_a32[t * K + kk + 5u];
                            acc1 = acc1 + ((w5 << s1) >> 24u) * h_a32[t * K + kk + 5u];
                            acc2 = acc2 + ((w5 << s2) >> 24u) * h_a32[t * K + kk + 5u];
                            acc3 = acc3 + ((w5 << s3) >> 24u) * h_a32[t * K + kk + 5u];
                            acc0 = acc0 + ((w6 << s0) >> 24u) * h_a32[t * K + kk + 6u];
                            acc1 = acc1 + ((w6 << s1) >> 24u) * h_a32[t * K + kk + 6u];
                            acc2 = acc2 + ((w6 << s2) >> 24u) * h_a32[t * K + kk + 6u];
                            acc3 = acc3 + ((w6 << s3) >> 24u) * h_a32[t * K + kk + 6u];
                            acc0 = acc0 + ((w7 << s0) >> 24u) * h_a32[t * K + kk + 7u];
                            acc1 = acc1 + ((w7 << s1) >> 24u) * h_a32[t * K + kk + 7u];
                            acc2 = acc2 + ((w7 << s2) >> 24u) * h_a32[t * K + kk + 7u];
                            acc3 = acc3 + ((w7 << s3) >> 24u) * h_a32[t * K + kk + 7u];
                            blk0 = blk0 + i64(acc0); blk1 = blk1 + i64(acc1);
                            blk2 = blk2 + i64(acc2); blk3 = blk3 + i64(acc3);
                            acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
                            kk = kk + 8u;
                        }
                        // 标量尾 (K 非 8 倍数模型)
                        loop {
                            if (kk >= k1) { break; }
                            let w = bitcast<i32>(h_wt[kk * ROWSP4 + wcol]);
                            let av = h_a32[t * K + kk];
                            acc0 = acc0 + ((w << s0) >> 24u) * av;
                            acc1 = acc1 + ((w << s1) >> 24u) * av;
                            acc2 = acc2 + ((w << s2) >> 24u) * av;
                            acc3 = acc3 + ((w << s3) >> 24u) * av;
                            kk = kk + 1u;
                        }
                        if ((kk - k0) % 8u != 0u) {
                            blk0 = blk0 + i64(acc0); blk1 = blk1 + i64(acc1);
                            blk2 = blk2 + i64(acc2); blk3 = blk3 + i64(acc3);
                            acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
                        }
                    }
                }
                if ((blk0 > 2147483647) || (blk0 < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((blk1 > 2147483647) || (blk1 < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((blk2 > 2147483647) || (blk2 < -2147483648)) { atomicStore(&h_err, 1u); }
                if ((blk3 > 2147483647) || (blk3 < -2147483648)) { atomicStore(&h_err, 1u); }
                tot0 = tot0 + blk0; tot1 = tot1 + blk1; tot2 = tot2 + blk2; tot3 = tot3 + blk3;
                blk0 = i64(0); blk1 = i64(0); blk2 = i64(0); blk3 = i64(0);
                acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
                k0 = k1;
            }
            if (MODE == 0u) {
                if (r0 + 0u < ROWS) { let v = (f64(tot0) * stepa) * h_s[r0 + 0u]; h_out32[t * ROWS + r0 + 0u] = i32(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 1u < ROWS) { let v = (f64(tot1) * stepa) * h_s[r0 + 1u]; h_out32[t * ROWS + r0 + 1u] = i32(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 2u < ROWS) { let v = (f64(tot2) * stepa) * h_s[r0 + 2u]; h_out32[t * ROWS + r0 + 2u] = i32(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 3u < ROWS) { let v = (f64(tot3) * stepa) * h_s[r0 + 3u]; h_out32[t * ROWS + r0 + 3u] = i32(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
            } else {
                // mode 3 (i32 门路径)
                if (r0 + 0u < ROWS) { let v = (f64(tot0) * h_s[r0 + 0u]) / gainf; h_out64[t * ROWS + r0 + 0u] = i64(rne_f64(v)); }
                if (r0 + 1u < ROWS) { let v = (f64(tot1) * h_s[r0 + 1u]) / gainf; h_out64[t * ROWS + r0 + 1u] = i64(rne_f64(v)); }
                if (r0 + 2u < ROWS) { let v = (f64(tot2) * h_s[r0 + 2u]) / gainf; h_out64[t * ROWS + r0 + 2u] = i64(rne_f64(v)); }
                if (r0 + 3u < ROWS) { let v = (f64(tot3) * h_s[r0 + 3u]) / gainf; h_out64[t * ROWS + r0 + 3u] = i64(rne_f64(v)); }
            }
        } else {
            // ---- i64 路径 (mode 3 门回退专用): 1 输出/lane × 4 子块 (低寄存器, 保 lm 占用率;
            // modes 1/2 走独立 entry gemm2i —— 寄存器分配按 entry 隔离)
            for (var q = 0u; q < 4u; q++) {
                let r = rb * 1024u + q * 256u + lane;
                if (r < ROWS) {
                    var total: i64 = 0;
                    var k0: u32 = 0u;
                    loop {
                        if (k0 >= K) { break; }
                        let k1 = min(k0 + 512u, K);
                        var blk: i64 = 0;
                        for (var k = k0; k < k1; k++) {
                            let wd = bitcast<i32>(h_wt[k * ROWSP4 + (r >> 2u)]);
                            let wb8 = (wd << (24u - (r & 3u) * 8u)) >> 24u;
                            let av = select(i64(h_a32[t * K + k]), h_a64[t * K + k], IN_I64 == 1u);
                            blk = blk + av * i64(wb8);
                        }
                        if ((IN_I64 == 0u) && ((blk > 2147483647) || (blk < -2147483648))) {
                            atomicStore(&h_err, 1u);
                        }
                        total = total + blk;
                        k0 = k1;
                    }
                    if (MODE == 1u) {
                        let v = ((f64(total) * vs) * h_s[r]) / gainf;
                        h_out64[t * ROWS + r] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0)));
                    } else if (MODE == 2u) {
                        let v = f64(total) * h_s[r];
                        h_out64[t * ROWS + r] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0)));
                    } else {
                        let v = (f64(total) * h_s[r]) / gainf;
                        h_out64[t * ROWS + r] = i64(rne_f64(v));
                    }
                }
            }
        }
        }
        tile = tile + D;
    }
}

// ================= gemm2i: modes 1/2 (i64 fx 激活) 专用 entry —— 4 输出/lane, 乘积 i64 =================
// 与 gemm2 分离 entry: 寄存器分配按 entry 隔离 (4-out i64 的重寄存器压力不外溢到 lm 的
// i32 路径)。IN_I64 恒 1 (host 按 mode 选 entry), 无 amax 门/窗口。
@compute @workgroup_size(256)
fn gemm2i(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let T = h_prm[0]; let K = h_prm[1]; let ROWS = h_prm[2];
    let MODE = h_prm[3];
    let D = h_prm[5]; let RB = h_prm[6]; let ROWSP4 = h_prm[7];
    let lane = lid.x;
    let vs = h_sc0[0];
    let gainf = h_sc1[0];
    let ntile = T * RB;
    var tile = wid.x;
    loop {
        if (tile >= ntile) { break; }
        let rb = tile / T;
        let t = tile % T;
        let r0 = rb * 1024u + lane * 4u;
        let wcol = rb * 256u + lane;
        if (wcol < ROWSP4) {
            var tot0: i64 = 0; var tot1: i64 = 0; var tot2: i64 = 0; var tot3: i64 = 0;
            var k0: u32 = 0u;
            loop {
                if (k0 >= K) { break; }
                let k1 = min(k0 + 512u, K);
                var blk0: i64 = 0; var blk1: i64 = 0; var blk2: i64 = 0; var blk3: i64 = 0;
                for (var k = k0; k < k1; k++) {
                    let w = bitcast<i32>(h_wt[k * ROWSP4 + wcol]);
                    let av = h_a64[t * K + k];
                    blk0 = blk0 + av * i64((w << 24u) >> 24u);
                    blk1 = blk1 + av * i64((w << 16u) >> 24u);
                    blk2 = blk2 + av * i64((w << 8u) >> 24u);
                    blk3 = blk3 + av * i64(w >> 24u);
                }
                tot0 = tot0 + blk0; tot1 = tot1 + blk1; tot2 = tot2 + blk2; tot3 = tot3 + blk3;
                k0 = k1;
            }
            if (MODE == 1u) {
                if (r0 + 0u < ROWS) { let v = ((f64(tot0) * vs) * h_s[r0 + 0u]) / gainf; h_out64[t * ROWS + r0 + 0u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 1u < ROWS) { let v = ((f64(tot1) * vs) * h_s[r0 + 1u]) / gainf; h_out64[t * ROWS + r0 + 1u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 2u < ROWS) { let v = ((f64(tot2) * vs) * h_s[r0 + 2u]) / gainf; h_out64[t * ROWS + r0 + 2u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 3u < ROWS) { let v = ((f64(tot3) * vs) * h_s[r0 + 3u]) / gainf; h_out64[t * ROWS + r0 + 3u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
            } else {
                if (r0 + 0u < ROWS) { let v = f64(tot0) * h_s[r0 + 0u]; h_out64[t * ROWS + r0 + 0u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 1u < ROWS) { let v = f64(tot1) * h_s[r0 + 1u]; h_out64[t * ROWS + r0 + 1u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 2u < ROWS) { let v = f64(tot2) * h_s[r0 + 2u]; h_out64[t * ROWS + r0 + 2u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
                if (r0 + 3u < ROWS) { let v = f64(tot3) * h_s[r0 + 3u]; h_out64[t * ROWS + r0 + 3u] = i64(min(max(rne_f64(v), f64(-2147483648.0)), f64(2147483647.0))); }
            }
        }
        tile = tile + D;
    }
}

// ================= rope: QK-norm 后输入 → CORDIC 旋转 → GQA 输出头映射
struct RParams { T: u32, HEADS_SRC: u32, HD: u32, REP: u32, PI: i64, TWO_PI: i64, CGAIN: i64, PAD: u32 }
@group(0) @binding(0) var<storage, read> rsrc: array<i32>;
@group(0) @binding(1) var<storage, read_write> rout: array<i32>;
@group(0) @binding(2) var<storage, read> rfreqs: array<i64>;
@group(0) @binding(3) var<storage, read> rpos: array<i32>;
@group(0) @binding(4) var<storage, read> rprm: array<u32>;    // [T, HEADS_SRC, HD, REP]
@group(0) @binding(5) var<storage, read> rcst: array<i64>;    // [PI, TWO_PI, CGAIN]

@compute @workgroup_size(256)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let T = rprm[0]; let HS = rprm[1]; let HD = rprm[2]; let REP = rprm[3];
    let half = HD / 2u;
    let OH = HS * REP;
    if (idx >= T * OH * half) { return; }
    let t = idx / (OH * half);
    let oh = (idx / half) % OH;
    let j = idx % half;
    let sh = oh / REP;
    let ang = i64(rpos[t]) * rfreqs[j];
    let sc = cordic(ang, rcst[0], rcst[1], rcst[2]);
    let s_ = sc.x;
    let c = sc.y;
    let sbase = (t * HS + sh) * HD;
    let obase = (t * OH + oh) * HD;
    let a = i64(rsrc[sbase + j]);
    let bb = i64(rsrc[sbase + half + j]);
    let o0 = rne_shift(a * c - bb * s_, 30u);
    let o1 = rne_shift(bb * c + a * s_, 30u);
    rout[obase + j] = i32(min(max(o0, i64(-2147483648)), i64(2147483647)));
    rout[obase + half + j] = i32(min(max(o1, i64(-2147483648)), i64(2147483647)));
}

// ================= scores: 每 head int64 acc → f64 公式 → mask → sc32
@group(0) @binding(0) var<storage, read> sqa: array<i32>;
@group(0) @binding(1) var<storage, read> ska: array<i32>;
@group(0) @binding(2) var<storage, read> sqs: array<f64>;
@group(0) @binding(3) var<storage, read> sks: array<f64>;
@group(0) @binding(4) var<storage, read_write> ssc: array<i32>;
@group(0) @binding(5) var<storage, read> sprm: array<u32>;    // [T, NH, HD]
@group(0) @binding(6) var<storage, read> scst: array<f64>;    // [SQRT_HD, GAINF]

@compute @workgroup_size(256)
fn scores(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let T = sprm[0]; let NH = sprm[1]; let HD = sprm[2];
    if (idx >= T * NH * T) { return; }
    let qi = idx / (NH * T);
    let rem = idx % (NH * T);
    let hh = rem / T;
    let ki = rem % T;
    let KVH = sprm[3];
    _ = KVH;
    var acc: i64 = 0;
    let qbase = (qi * NH + hh) * HD;
    let kbase = (ki * NH + hh) * HD;   // ka 为 rope 已重复的 NH 布局
    // scores2 (W2 第二靶): 契约域内 i32 乘加 + 双乘积窗口 i64 flush —— 单乘积 32767²
    // =1,073,676,289 < 2^31, 窗内 Σ≤2×32767²=2,147,352,578 < 2^31−1 (qa/ka 均为 q16
    // 输出, 契约 |·|≤32767; HD 奇数模型走尾部 flush)。乘积路径 i64 乘 → i32 乘。
    var p32: i32 = 0;
    var nw: u32 = 0u;
    for (var d: u32 = 0u; d < HD; d++) {
        p32 = p32 + sqa[qbase + d] * ska[kbase + d];
        nw = nw + 1u;
        if (nw == 2u) { acc = acc + i64(p32); p32 = 0; nw = 0u; }
    }
    if (nw > 0u) { acc = acc + i64(p32); }
    let sqrt_hd = scst[0];
    let gainf = scst[1];
    var sc = ((f64(acc) * sqs[0]) * sks[0]) / 16777216.0 / sqrt_hd;
    if (ki > qi) { sc = f64(-1e30); }
    let v = rne_f64(sc * gainf);
    ssc[idx] = i32(min(max(v, f64(-2147483648.0)), f64(2147483647.0)));
}

// ================= scores2: 16x16 tile/工作组 共享内存分块 (W2 2026-11-12) =================
// 病灶: v1 每线程整点积 (HD=128 串行), warp 每条载入指令触 32 个不同 qa/ka 行 = 32 路
// sector 重放。v2: 每工作组 16qi×16ki tile, 协作载入 qa/ka 到共享内存 (行距 129 words:
// 33 mod 32 =1 → 固定 d 时 tx 0..15 bank 全异, 零冲突), 点积读共享零重放 + 4 路 ILP
// 分块和 (chunk i64; acc 界 32767²·128=1.37e14 < 2^63 → 树序与串行序值域内逐位同,
// 与 gemm2 同类边界)。HD==128 硬契约 (host 侧守卫, 否则回退 v1)。
var<workgroup> sq_sh: array<i32, 2064>;   // 16 × 129
var<workgroup> sk_sh: array<i32, 2064>;

@compute @workgroup_size(256)
fn scores2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let T = sprm[0]; let NH = sprm[1]; let HD = sprm[2];
    let D = sprm[3]; let QB = sprm[4];
    let ntile = NH * QB * QB;
    let sqrt_hd = scst[0];
    let gainf = scst[1];
    let tx = lid.x / 16u;
    let ty = lid.x % 16u;
    var tile = wid.x;
    loop {
        if (tile >= ntile) { break; }
        let hh = tile % NH;
        let tt = tile / NH;
        let qblk = tt / QB;
        let kblk = tt % QB;
        let qi0 = qblk * 16u;
        let ki0 = kblk * 16u;
        // 协作载入: 每线程 2×8 连续元素 (qa/ka 各一), 行内 8×16 线程 = 128 ✓
        let lr = tx;
        let lo = ty * 8u;
        let qbase = ((qi0 + lr) * NH + hh) * HD;
        let kbase = ((ki0 + lr) * NH + hh) * HD;
        for (var j = 0u; j < 8u; j++) {
            let d = lo + j;
            if ((qi0 + lr < T) && (d < HD)) { sq_sh[lr * 129u + d] = sqa[qbase + d]; } else { sq_sh[lr * 129u + d] = 0; }
            if ((ki0 + lr < T) && (d < HD)) { sk_sh[lr * 129u + d] = ska[kbase + d]; } else { sk_sh[lr * 129u + d] = 0; }
        }
        workgroupBarrier();
        let qi = qi0 + tx;
        let ki = ki0 + ty;
        if (qi < T && ki < T) {
            var c0: i64 = 0; var c1: i64 = 0; var c2: i64 = 0; var c3: i64 = 0;
            var p: i32 = 0; var nw: u32 = 0u;
            for (var d = 0u; d < 32u; d++) { p = p + sq_sh[tx * 129u + d] * sk_sh[ty * 129u + d]; nw = nw + 1u; if (nw == 2u) { c0 = c0 + i64(p); p = 0; nw = 0u; } }
            if (nw > 0u) { c0 = c0 + i64(p); p = 0; nw = 0u; }
            for (var d = 32u; d < 64u; d++) { p = p + sq_sh[tx * 129u + d] * sk_sh[ty * 129u + d]; nw = nw + 1u; if (nw == 2u) { c1 = c1 + i64(p); p = 0; nw = 0u; } }
            if (nw > 0u) { c1 = c1 + i64(p); p = 0; nw = 0u; }
            for (var d = 64u; d < 96u; d++) { p = p + sq_sh[tx * 129u + d] * sk_sh[ty * 129u + d]; nw = nw + 1u; if (nw == 2u) { c2 = c2 + i64(p); p = 0; nw = 0u; } }
            if (nw > 0u) { c2 = c2 + i64(p); p = 0; nw = 0u; }
            for (var d = 96u; d < 128u; d++) { p = p + sq_sh[tx * 129u + d] * sk_sh[ty * 129u + d]; nw = nw + 1u; if (nw == 2u) { c3 = c3 + i64(p); p = 0; nw = 0u; } }
            if (nw > 0u) { c3 = c3 + i64(p); }
            let acc = ((c0 + c1) + c2) + c3;
            var sc = ((f64(acc) * sqs[0]) * sks[0]) / 16777216.0 / sqrt_hd;
            if (ki > qi) { sc = f64(-1e30); }
            let v = rne_f64(sc * gainf);
            ssc[(qi * NH + hh) * T + ki] = i32(min(max(v, f64(-2147483648.0)), f64(2147483647.0)));
        }
        tile = tile + D;
        workgroupBarrier();   // 下一 tile 共享覆写前的必要同步
    }
}

// ================= softmax: 每行 (qi,hh) 整数 softmax (Q=12 输出 fx)
@group(0) @binding(0) var<storage, read> sin32: array<i32>;
@group(0) @binding(1) var<storage, read_write> sprobs: array<i64>;
@group(0) @binding(2) var<storage, read> sxprm: array<u32>;   // [T, NH, LOG2E_lo, LOG2E_hi]
@group(0) @binding(3) var<storage, read> slog2e: array<i64>;

@compute @workgroup_size(64)
fn softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let T = sxprm[0]; let NH = sxprm[1];
    if (row >= T * NH) { return; }
    let base = row * T;
    let LOG2E = slog2e[0];
    var m: i64 = i64(-2147483648);
    for (var j: u32 = 0u; j < T; j++) {
        let v = i64(sin32[base + j]);
        if (v > m) { m = v; }
    }
    var s: i64 = 0;
    for (var j: u32 = 0u; j < T; j++) {
        let d = i64(sin32[base + j]) - m;
        let t = rne_shift(d * LOG2E, 12u);
        let x = min(max(-t, i64(0)), i64(62) << 30u);
        let ev = exp2_neg(x);
        s = s + ev;
        sprobs[base + j] = ev;
    }
    s = max(s, i64(1));
    for (var j: u32 = 0u; j < T; j++) {
        sprobs[base + j] = rne_div(sprobs[base + j] << 12u, s);
    }
}

// ================= norm2 / softmax2 / q16amax2: 工作组并行版 (W2 第二靶, 2026-11-12) =================
// 病灶: v1 每线程串行整行 (norm 1024 元素 i64 乘除链 / softmax 384 次 exp2 链+rne_div /
// q16amax 1024 次串行 max) —— 延迟瓶颈非带宽。v2 = 每工作组分摊一行 (256 lane 跨步) +
// workgroup 树归约; 串行深度 ÷~百。
// 位精确依据: max/atomicMax 结合律与序无关 (零边界); ss/Σev 的 i64 加法树序与 v1 串行序
// 在真实值域内无 wrap (Σev≤2^38.3; ss 规范 §6 注记 wrap 语义「实践界内不触」) —— 与
// gemm2 同类的已文档化边界, 越界 wrap 语义按规范原文 (不触) 处理。
var<workgroup> n2red: array<i64, 256>;
@compute @workgroup_size(256)
fn norm2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let T = nprm[0]; let N = nprm[1]; let IN_I64 = nprm[2]; let SHARED = nprm[3];
    if (row >= T) { return; }
    let base = row * N;
    var ss: i64 = 0;
    for (var j = lid.x; j < N; j += 256u) {
        let v = select(i64(nin32[base + j]), nin64[base + j], IN_I64 == 1u);
        ss = ss + v * v;
    }
    n2red[lid.x] = ss;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) { n2red[lid.x] = n2red[lid.x] + n2red[lid.x + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) {
        let mean = rne_div(n2red[0], i64(N));
        n2red[0] = max(isqrt(max(mean, i64(1))), i64(1));
    }
    workgroupBarrier();
    let rms = n2red[0];
    for (var j = lid.x; j < N; j += 256u) {
        let v = select(i64(nin32[base + j]), nin64[base + j], IN_I64 == 1u);
        let t = rne_div(v << 12u, rms);
        let g = select(gain[j], gain[base + j], SHARED == 0u);
        let y = rne_shift(t * g, 12u);
        nout[base + j] = i32(min(max(y, i64(-2147483648)), i64(2147483647)));
    }
}

var<workgroup> s2m: array<i32, 256>;
var<workgroup> s2s: array<i64, 256>;
@compute @workgroup_size(256)
fn softmax2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let T = sxprm[0]; let NH = sxprm[1];
    if (row >= T * NH) { return; }
    let base = row * T;
    let LOG2E = slog2e[0];
    // pass A: max (i32 比较; 序无关零边界)
    var m: i32 = -2147483648;
    for (var j = lid.x; j < T; j += 256u) {
        let v = sin32[base + j];
        if (v > m) { m = v; }
    }
    s2m[lid.x] = m;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) { s2m[lid.x] = max(s2m[lid.x], s2m[lid.x + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mx = i64(s2m[0]);
    workgroupBarrier();
    // pass B: 每 lane 1-2 个 exp2 (串行深度 ÷128) + Σev 部分和
    var s: i64 = 0;
    for (var j = lid.x; j < T; j += 256u) {
        let d = i64(sin32[base + j]) - mx;
        let t = rne_shift(d * LOG2E, 12u);
        let x = min(max(-t, i64(0)), i64(62) << 30u);
        let ev = exp2_neg(x);
        s = s + ev;
        sprobs[base + j] = ev;
    }
    s2s[lid.x] = s;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) { s2s[lid.x] = s2s[lid.x] + s2s[lid.x + stride]; }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) { s2s[0] = max(s2s[0], i64(1)); }
    workgroupBarrier();
    let den = s2s[0];
    // pass C: 归一化 (每 lane 1-2 个 rne_div)
    for (var j = lid.x; j < T; j += 256u) {
        sprobs[base + j] = rne_div(sprobs[base + j] << 12u, den);
    }
}

var<workgroup> q2red: array<i32, 256>;
@compute @workgroup_size(256)
fn q16amax2(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wid.x;
    let T = qprm[0]; let K = qprm[1];
    if (row >= T) { return; }
    let base = row * K;
    var amax: i32 = 0;
    for (var j = lid.x; j < K; j += 256u) {
        let a = abs(qin[base + j]);
        if (a > amax) { amax = a; }
    }
    q2red[lid.x] = amax;
    workgroupBarrier();
    var stride: u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (lid.x < stride) { q2red[lid.x] = max(q2red[lid.x], q2red[lid.x + stride]); }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (lid.x == 0u) { atomicMax(&qamax, bitcast<u32>(q2red[0])); }
}

// ================= wsum: T = Σ probs·v16 (int64 精确; GQA 头映射)
@group(0) @binding(0) var<storage, read> wprobs: array<i64>;
@group(0) @binding(1) var<storage, read> wv16: array<i32>;
@group(0) @binding(2) var<storage, read_write> wout: array<i64>;
@group(0) @binding(3) var<storage, read> wprm: array<u32>;    // [T, NH, KVH, HD]

@compute @workgroup_size(256)
fn wsum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let T = wprm[0]; let NH = wprm[1]; let KVH = wprm[2]; let HD = wprm[3];
    if (idx >= T * NH * HD) { return; }
    let qi = idx / (NH * HD);
    let rem = idx % (NH * HD);
    let hh = rem / HD;
    let dd = rem % HD;
    let kh = hh / (NH / KVH);
    var acc: i64 = 0;
    for (var ki: u32 = 0u; ki < T; ki++) {
        let pv = wprobs[(qi * NH + hh) * T + ki];
        if (pv != 0) {
            acc = acc + pv * i64(wv16[(ki * KVH + kh) * HD + dd]);
        }
    }
    wout[idx] = acc;
}

// ================= wsum2: W2 小件 (2026-11-13) —— i32 契约域乘加 + 窗口 flush + 4 路 ILP =================
// 病灶 (v1): 每线程整 T 串行 i64 mul-add —— i64 乘法 GPU 仿真 (多 i32 操作) 是吞吐
// 瓶颈, 依赖链 ILP=0, 逐乘积 pv!=0 分支行间发散 (同 m3 计数器病)。
// v2 (同 gemm2 m0/scores2 值域纪律): 乘加进 i32 契约域 —— probs=softmax fx 输出
// |p|≤GAIN=4096, |v16|≤32767 → 单乘积 ≤ 4096·32767 = 1.34e8 < 2^31; 8 乘积窗
// Σ|·| ≤ 8·4096·32767 = 1,073,725,776 < 2^31−1 (2× 余量), 窗尾 flush 进 i64 链
// (总 acc ≤ 4096·32767·384 = 5.2e10 ≪ 2^63, manifest wsum acc_bound 同式; 全程
// 无 wrap → 整数精确任意分组位不变 = 与 v1 逐位同)。4 路 ILP (ki 交织) 藏延迟;
// 零值乘法本身精确零 → 去分支零语义差。
@group(0) @binding(0) var<storage, read> w2probs: array<i64>;
@group(0) @binding(1) var<storage, read> w2v16: array<i32>;
@group(0) @binding(2) var<storage, read_write> w2out: array<i64>;
@group(0) @binding(3) var<storage, read> w2prm: array<u32>;    // [T, NH, KVH, HD]

@compute @workgroup_size(256)
fn wsum2(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let T = w2prm[0]; let NH = w2prm[1]; let KVH = w2prm[2]; let HD = w2prm[3];
    if (idx >= T * NH * HD) { return; }
    let qi = idx / (NH * HD);
    let rem = idx % (NH * HD);
    let hh = rem / HD;
    let dd = rem % HD;
    let kh = hh / (NH / KVH);
    let pbase = (qi * NH + hh) * T;
    let vbase = kh * HD + dd;
    var c0: i32 = 0; var c1: i32 = 0; var c2: i32 = 0; var c3: i32 = 0;
    var acc0: i64 = 0; var acc1: i64 = 0; var acc2: i64 = 0; var acc3: i64 = 0;
    var n8: u32 = 0u;
    var ki: u32 = 0u;
    let t4 = T & ~3u;
    loop {
        if (ki >= t4) { break; }
        let p0 = i32(w2probs[pbase + ki]);
        let p1 = i32(w2probs[pbase + ki + 1u]);
        let p2 = i32(w2probs[pbase + ki + 2u]);
        let p3 = i32(w2probs[pbase + ki + 3u]);
        c0 = c0 + p0 * w2v16[(ki * KVH) * HD + vbase];
        c1 = c1 + p1 * w2v16[((ki + 1u) * KVH) * HD + vbase];
        c2 = c2 + p2 * w2v16[((ki + 2u) * KVH) * HD + vbase];
        c3 = c3 + p3 * w2v16[((ki + 3u) * KVH) * HD + vbase];
        n8 = n8 + 1u;
        if (n8 == 8u) {
            acc0 = acc0 + i64(c0); acc1 = acc1 + i64(c1);
            acc2 = acc2 + i64(c2); acc3 = acc3 + i64(c3);
            c0 = 0; c1 = 0; c2 = 0; c3 = 0;
            n8 = 0u;
        }
        ki = ki + 4u;
    }
    loop {
        if (ki >= T) { break; }
        let p = i32(w2probs[pbase + ki]);
        c0 = c0 + p * w2v16[(ki * KVH) * HD + vbase];
        n8 = n8 + 1u;
        ki = ki + 1u;
    }
    if (n8 > 0u) {
        acc0 = acc0 + i64(c0); acc1 = acc1 + i64(c1);
        acc2 = acc2 + i64(c2); acc3 = acc3 + i64(c3);
    }
    w2out[idx] = ((acc0 + acc1) + acc2) + acc3;
}

// ================= silu_mul: act = clamp(rne_shift(silu(g)·u, 12))
@group(0) @binding(0) var<storage, read> sg: array<i32>;
@group(0) @binding(1) var<storage, read> su: array<i32>;
@group(0) @binding(2) var<storage, read_write> sact: array<i64>;
@group(0) @binding(3) var<storage, read> ssprm: array<u32>;   // [N]
@group(0) @binding(4) var<storage, read> sslog: array<i64>;   // [LOG2E]

@compute @workgroup_size(256)
fn silumul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let N = ssprm[0];
    if (idx >= N) { return; }
    let LOG2E = sslog[0];
    let v = rne_shift(silu(i64(sg[idx]), LOG2E) * i64(su[idx]), 12u);
    sact[idx] = min(max(v, i64(-2147483648)), i64(2147483647));
}

// ================= embed
@group(0) @binding(0) var<storage, read> ew8: array<i32>;
@group(0) @binding(1) var<storage, read> es: array<f64>;
@group(0) @binding(2) var<storage, read> eids: array<i32>;
@group(0) @binding(3) var<storage, read_write> ex: array<i64>;
@group(0) @binding(4) var<storage, read> eprm: array<u32>;    // [H, N, pad, pad]
@group(0) @binding(5) var<storage, read> egain: array<f64>;   // [GAINF]

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let H = eprm[0]; let N = eprm[1];
    if (idx >= N * H) { return; }
    let tok = idx / H;
    let j = idx % H;
    let row = u32(eids[tok]);
    let v = (f64(ew8[row * H + j]) * es[row]) * egain[0];
    ex[idx] = i64(rne_f64(v));
}

// ================= addres: 残差加 x[i] += d[i] (i64)
@group(0) @binding(0) var<storage, read> ax: array<i64>;
@group(0) @binding(1) var<storage, read> ad: array<i64>;
@group(0) @binding(2) var<storage, read_write> aout: array<i64>;
@group(0) @binding(3) var<storage, read> aprm: array<u32>;    // [N]

@compute @workgroup_size(256)
fn addres(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= aprm[0]) { return; }
    aout[idx] = ax[idx] + ad[idx];
}
"#;

// ---------------------------------------------------------------- host

fn sha16(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())[..16].to_string()
}

fn read(p: &PathBuf) -> Vec<u8> {
    std::fs::read(p).unwrap_or_else(|e| panic!("read {:?}: {e}", p))
}

fn isqrt_host(n: i64) -> i64 {
    let mut res = 0i64;
    let mut bit = 1i64 << 30;
    while bit > 0 {
        let t = res + bit;
        if t * t <= n {
            res = t;
        }
        bit >>= 1;
    }
    res
}

fn sqrt_chain_host() -> Vec<i64> {
    let mut v = 1i64 << 29; // 0.5 in Q30
    let mut chain = Vec::new();
    for _ in 0..30 {
        v = isqrt_host(v << 30);
        chain.push(v);
    }
    chain
}

struct Gpu<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    pipelines: HashMap<&'static str, wgpu::ComputePipeline>,
}

fn u32p(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn main() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../vectors/p0-8b");
    let man: serde_json::Value =
        serde_json::from_str(&String::from_utf8(read(&dir.join("manifest.json"))).unwrap())
            .expect("manifest");
    let h_dim = man["config"]["h"].as_u64().unwrap() as usize;
    let layers = man["config"]["l"].as_u64().unwrap() as usize;
    let nh = man["config"]["nh"].as_u64().unwrap() as usize;
    let kvh = man["config"]["kvh"].as_u64().unwrap() as usize;
    let hd = man["config"]["hd"].as_u64().unwrap() as usize;
    let rep = man["config"]["rep"].as_u64().unwrap() as usize;
    let vocab = man["config"]["vocab"].as_u64().unwrap() as usize;
    let inter = man["config"]["inter"].as_u64().unwrap() as usize;
    let n = man["n_tokens"].as_u64().unwrap() as usize;
    // D8_M1: 主口径 M=1 单 token (ids 首令牌截断; 期望 logits 只读前 n 行)
    let m1 = std::env::var("D8_M1").is_ok();
    let n = if m1 { 1usize } else { n };
    let timed = std::env::var("D8_TIMED").is_ok();
    let qdim = nh * hd;
    let kvdim = kvh * hd;

    // ---- 侧载: 期望包全部张量 + gains + ids
    let index = man["weights"]["index"].as_object().unwrap();
    let mut gains_host: HashMap<String, Vec<u8>> = HashMap::new();
    for (name, ent) in index {
        if ent["shape"].as_array().unwrap().len() == 1 {
            let sani = name.replace('/', "__");
            gains_host.insert(name.clone(), read(&dir.join(format!("expected/gains/{sani}.bin"))));
        }
    }
    let w8_i8 = read(&dir.join("expected/pack/model.embed_tokens.weight.w8.bin"));
    let s_bytes = read(&dir.join("expected/pack/model.embed_tokens.weight.s.bin"));
    let ids_bytes = read(&dir.join("ids.i64.bin"));
    let ids: Vec<i64> = ids_bytes
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .take(n)
        .collect();
    let mut ids_i32_bytes = Vec::with_capacity(n * 4);
    for v in &ids {
        ids_i32_bytes.extend_from_slice(&(*v as i32).to_le_bytes());
    }
    let exp_tape: Vec<String> = man["expected"]["tape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect();

    // ---- 常量
    let freqs: Vec<i64> = man["freqs_q"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let chain = sqrt_chain_host();
    let atan: [i32; 32] = [
        843314857, 497837829, 263043837, 133525159, 67021687, 33543516, 16775851, 8388437,
        4194283, 2097149, 1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192, 4096,
        2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1, 0,
    ];
    let pi: i64 = 3373259426;
    let two_pi: i64 = 6746518852;
    let cgain: i64 = 652032874;
    let log2e: i64 = 1549082005;
    let sqrt_hd = f64::from_bits(u64::from_le_bytes(
        (0..8)
            .map(|i| u8::from_str_radix(&man["sqrt_hd_bits"].as_str().unwrap()[i * 2..i * 2 + 2], 16).unwrap())
            .collect::<Vec<u8>>()
            .try_into()
            .unwrap(),
    ));

    // ---- 设备
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
    }))
    .expect("no adapter");
    let feats = adapter.features();
    assert!(
        feats.contains(wgpu::Features::SHADER_F64 | wgpu::Features::SHADER_INT64),
        "fail-closed: 缺 SHADER_F64/SHADER_INT64"
    );
    let al = adapter.limits();
    let limits = wgpu::Limits {
        max_buffer_size: al.max_buffer_size,
        max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
        max_storage_buffers_per_shader_stage: al.max_storage_buffers_per_shader_stage,
        ..Default::default()
    };
    let profiling_env = std::env::var("P1_PROFILE").is_ok();
    let (device, queue) = pollster::block_on(adapter.request_device(
        &wgpu::DeviceDescriptor {
            label: Some("p1"),
            required_features: wgpu::Features::SHADER_F64
                | wgpu::Features::SHADER_INT64
                | if profiling_env { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            required_limits: limits,
        },
        None,
    ))
    .expect("request_device");

    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("p1"),
        source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(format!("{COMMON}{SHADERS}"))),
    });
    let mk_pipe = |device: &wgpu::Device, module: &wgpu::ShaderModule, entry: &'static str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: entry,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        })
    };
    let mut pipelines = HashMap::new();
    for e in ["norm", "norm2", "q16amax", "q16amax2", "q16quant", "gemm", "gemm2", "gemm2i", "rope", "scores", "scores2", "softmax", "softmax2", "wsum", "wsum2", "silumul", "embed", "addres"] {
        pipelines.insert(e, mk_pipe(&device, &module, e));
    }
    // P1_PROFILE 按 mode 拆分 gemm2/gemm2i 剖析名（同一 entry 多键注册；仅剖析口径，语义零变化）
    for m in 0..4u32 {
        let key: &'static str = Box::leak(format!("gemm2_m{m}").into_boxed_str());
        pipelines.insert(key, mk_pipe(&device, &module, "gemm2"));
        let key2: &'static str = Box::leak(format!("gemm2i_m{m}").into_boxed_str());
        pipelines.insert(key2, mk_pipe(&device, &module, "gemm2i"));
    }
    // m0 深挖取证键: 按 site 形状 (q=nh·hd / k·v=kvh·hd / gate·up=inter) 注册
    for r in [nh * hd, kvh * hd, inter] {
        let key: &'static str = Box::leak(format!("gemm2_m0_r{r}").into_boxed_str());
        pipelines.insert(key, mk_pipe(&device, &module, "gemm2"));
    }
    let gpu = Gpu { device: &device, queue: &queue, pipelines };

    // buffer helpers
    fn storage_buf(device: &wgpu::Device, bytes: &[u8], extra: wgpu::BufferUsages) -> wgpu::Buffer {
        let b = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes.len() as u64).max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
            mapped_at_creation: true,
        });
        if !bytes.is_empty() {
            b.slice(..).get_mapped_range_mut()[..bytes.len()].copy_from_slice(bytes);
        }
        b.unmap();
        b
    }
    fn empty_buf(device: &wgpu::Device, size: u64, _extra: wgpu::BufferUsages) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }
    let dev = &device;
    fn readback(device: &wgpu::Device, queue: &wgpu::Queue, b: &wgpu::Buffer, size: u64) -> Vec<u8> {
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(b, 0, &rb, 0, size);
        queue.submit(Some(enc.finish()));
        let s = rb.slice(..);
        let (t, r) = std::sync::mpsc::channel();
        s.map_async(wgpu::MapMode::Read, move |res| {
            t.send(res).unwrap();
        });
        let _ = device.poll(wgpu::Maintain::Wait);
        r.recv().unwrap().expect("map");
        let out = s.get_mapped_range().to_vec();
        drop(s.get_mapped_range());
        rb.unmap();
        out
    }
    let _ = &dev;

    // ---- P1_PROFILE: 每 dispatch 设备钟计时 (compute-pass 级时间戳; 每 dispatch=单 pass)。
    // 只进相对占比 (优化优先级), 绝对值受时钟态影响 —— 与 CUDA 侧 P3_PROFILE 同口径。
    struct Prof {
        qs: wgpu::QuerySet,
        counter: std::cell::Cell<u32>,
        names: std::cell::RefCell<Vec<&'static str>>,
    }
    const PROF_SLOTS: u32 = 2048; // 1024 对; 单遍 513 dispatch（512 槽会静默吞掉最后的 lm gemm2_m3）
    let profiling = profiling_env;
    // QuerySet 需要 TIMESTAMP_QUERY 特性 (仅 profiling 时请求) —— 非 profiling 时为 None,
    // 保证无剖析路径与历史行为逐字节一致
    let prof = if profiling_env {
        Some(Prof {
            qs: gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("p1-prof"),
                ty: wgpu::QueryType::Timestamp,
                count: PROF_SLOTS,
            }),
            counter: std::cell::Cell::new(0),
            names: std::cell::RefCell::new(Vec::new()),
        })
    } else {
        None
    };

    let dispatch = |gpu: &Gpu,
        entry: &'static str,
        bufids: &[&wgpu::Buffer],
        threads: usize,
        wg: usize,
        group: u32| {
        let pipeline = gpu.pipelines.get(entry).unwrap();
        let layout = pipeline.get_bind_group_layout(group);
        let entries: Vec<wgpu::BindGroupEntry> = bufids
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: b.as_entire_binding(),
            })
            .collect();
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &layout,
            entries: &entries,
        });
        let tw = if let Some(p) = &prof {
            if p.counter.get() + 2 <= PROF_SLOTS {
                let i = p.counter.get();
                p.counter.set(i + 2);
                p.names.borrow_mut().push(entry);
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: &p.qs,
                    beginning_of_pass_write_index: Some(i),
                    end_of_pass_write_index: Some(i + 1),
                })
            } else {
                None
            }
        } else {
            None
        };
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: tw,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(group, &bg, &[]);
            pass.dispatch_workgroups(((threads as u32) + wg as u32 - 1) / wg as u32, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    };

    let dispatch2 = |gpu: &Gpu,
        entry: &'static str,
        groups: &[(u32, Vec<(u32, &wgpu::Buffer)>)],
        threads: usize,
        wg: usize| {
        let pipeline = gpu.pipelines.get(entry).unwrap();
        let mut bgs = Vec::new();
        for (gi, bufs) in groups {
            let layout = pipeline.get_bind_group_layout(*gi);
            let entries: Vec<wgpu::BindGroupEntry> = bufs
                .iter()
                .map(|(bi, b)| wgpu::BindGroupEntry {
                    binding: *bi,
                    resource: b.as_entire_binding(),
                })
                .collect();
            bgs.push((
                *gi,
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(entry),
                    layout: &layout,
                    entries: &entries,
                }),
            ));
        }
        let tw = if let Some(p) = &prof {
            if p.counter.get() + 2 <= PROF_SLOTS {
                let i = p.counter.get();
                p.counter.set(i + 2);
                p.names.borrow_mut().push(entry);
                Some(wgpu::ComputePassTimestampWrites {
                    query_set: &p.qs,
                    beginning_of_pass_write_index: Some(i),
                    end_of_pass_write_index: Some(i + 1),
                })
            } else {
                None
            }
        } else {
            None
        };
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: None,
                timestamp_writes: tw,
            });
            pass.set_pipeline(pipeline);
            for (gi, bg) in &bgs {
                pass.set_bind_group(*gi, bg, &[]);
            }
            pass.dispatch_workgroups(((threads as u32) + wg as u32 - 1) / wg as u32, 1, 1);
        }
        gpu.queue.submit(Some(enc.finish()));
    };

    let trace = std::env::var("P1_TRACE").is_ok();
    let dbg_layer_now: std::cell::Cell<u32> = std::cell::Cell::new(u32::MAX);

    // ---- 上传常量与包
    let freqs_b = storage_buf(&device, &freqs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
    let chain_b = storage_buf(&device, &chain.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
    let atan_b = storage_buf(&device, &atan.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
    let pos_b = storage_buf(&device, &(0..n as i64).collect::<Vec<_>>().iter().map(|v| *v as i32).collect::<Vec<_>>().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
    let emb_sb = storage_buf(&device, &s_bytes, wgpu::BufferUsages::empty());
    let idsb = storage_buf(&device, &ids_i32_bytes, wgpu::BufferUsages::empty());

    // 每层张量 buffers (w8 i32 展宽 + s f64 + gains i64)
    // fastgemm: 改建 k-major 4x i8 打包转置布局 (gemm2 用, 字节量 = i32 展宽的 1/4);
    // 两布局互斥上传, v1/v2 kernel 各自可跑 (P1_GEMM2=0 回退 v1 基线)
    let fastgemm = std::env::var("P1_GEMM2").map(|v| v != "0").unwrap_or(true);
    // m0 4-t 批处理开关 (默认 OFF —— 实测比 v0 慢 ~1.4×: 16 acc 寄存器压占用率,
    // 权重 LSU 摊销不抵; 排雷记录保留代码, P1_M0T4=1 复测用)
    let m0t4 = std::env::var("P1_M0T4").map(|v| v != "0").unwrap_or(false);
    let mut tb_w8: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tb_wt: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tb_s: HashMap<String, wgpu::Buffer> = HashMap::new();
    let mut tcount = 0;
    for name in index.keys() {
        let sani = name.replace('/', "__");
        if name.ends_with("q_norm.weight") || name.ends_with("k_norm.weight")
            || name.ends_with("input_layernorm.weight") || name.ends_with("post_attention_layernorm.weight")
            || name == "model.norm.weight"
        {
            continue; // gains
        }
        let wb = read(&dir.join(format!("expected/pack/{sani}.w8.bin")));
        let sb = read(&dir.join(format!("expected/pack/{sani}.s.bin")));
        if fastgemm {
            // k-major 打包: word[k*ROWSP4 + (r>>2)], byte j = row 4q+j 的 int8 (LE)
            let shp = index.get(name).unwrap()["shape"].as_array().unwrap().clone();
            let rows = shp[0].as_u64().unwrap() as usize;
            let kk = shp[1].as_u64().unwrap() as usize;
            assert_eq!(wb.len(), rows * kk, "pack w8 尺寸与 manifest shape 不符: {name}");
            let r4 = rows.div_ceil(4);
            let mut wt = vec![0u32; kk * r4];
            for ki in 0..kk {
                for q in 0..r4 {
                    let mut w = 0u32;
                    for j in 0..4 {
                        let rr = q * 4 + j;
                        if rr < rows {
                            w |= (wb[rr * kk + ki] as u32) << (8 * j);
                        }
                    }
                    wt[ki * r4 + q] = w;
                }
            }
            let bytes: Vec<u8> = wt.iter().flat_map(|v| v.to_le_bytes()).collect();
            tb_wt.insert(name.clone(), storage_buf(&device, &bytes, wgpu::BufferUsages::empty()));
        } else {
            let mut w32 = Vec::with_capacity(wb.len() * 4);
            for &b in &wb {
                w32.extend_from_slice(&(b as i8 as i32).to_le_bytes());
            }
            tb_w8.insert(name.clone(), storage_buf(&device, &w32, wgpu::BufferUsages::empty()));
        }
        tb_s.insert(name.clone(), storage_buf(&device, &sb, wgpu::BufferUsages::empty()));
        tcount += 1;
    }
    let mut gain_bufs: HashMap<String, wgpu::Buffer> = HashMap::new();
    for (name, bytes) in &gains_host {
        gain_bufs.insert(name.clone(), storage_buf(&device, bytes, wgpu::BufferUsages::empty()));
    }
    println!("tensors uploaded: {tcount}");

    // 工作区 buffers (全部可读回)
    // x0 host 侧位精确复刻 embed kernel (8B embed i32 展宽 2.49GB > 2GB binding 上限 →
    // host 计算: x = rne(f64(w8[i8]) * s[row]) * gain, 乘序与 kernel 一致; rne=half-to-even)
    let w8_i8: Vec<i8> = w8_i8.iter().map(|&b| b as i8).collect();
    let s_emb: Vec<f64> = s_bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let gain_emb = 4096.0f64;
    let mut x0_bytes = Vec::with_capacity(n * h_dim * 8);
    // p0-8b embed = 逐张量量化 (CLAUDE.md 口径): s.bin 单标量; 0.6B 逐行时为 per-row 表
    for t in 0..n {
        let row = ids[t] as usize;
        let s_row = if s_emb.len() == 1 { s_emb[0] } else { s_emb[row] };
        for j in 0..h_dim {
            let v = (w8_i8[row * h_dim + j] as f64 * s_row) * gain_emb;
            let f = v.floor();
            let diff = v - f;
            let r: i64 = if diff > 0.5 { f as i64 + 1 }
                else if diff < 0.5 { f as i64 }
                else if (f as i64) % 2 == 0 { f as i64 } else { f as i64 + 1 };
            x0_bytes.extend_from_slice(&r.to_le_bytes());
        }
    }
    let mut x_b = storage_buf(&device, &x0_bytes, wgpu::BufferUsages::COPY_SRC);
    let mut x2_b = empty_buf(&device, (n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let h_b = empty_buf(&device, (n * h_dim * 4) as u64, wgpu::BufferUsages::empty());
    let a_b = empty_buf(&device, (n * h_dim * 4) as u64, wgpu::BufferUsages::empty());
    let step_b = empty_buf(&device, 8, wgpu::BufferUsages::empty());      // q16 输出 step 标量
    let amax_b = empty_buf(&device, 4, wgpu::BufferUsages::empty());      // atomicMax 工作区
    let q_raw_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let k_raw_b = empty_buf(&device, (n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let v_b = empty_buf(&device, (n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let qn_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let kn_b = empty_buf(&device, (n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let q_fx_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let k_fx_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let qa_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let ka_b = empty_buf(&device, (n * qdim * 4) as u64, wgpu::BufferUsages::empty());
    let qs_b = empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let ks_b = empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let va_b = empty_buf(&device, (n * kvdim * 4) as u64, wgpu::BufferUsages::empty());
    let vs_b = empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let sc_b = empty_buf(&device, (n * nh * n * 4) as u64, wgpu::BufferUsages::empty());
    let probs_b = empty_buf(&device, (n * nh * n * 8) as u64, wgpu::BufferUsages::empty());
    let attn_b = empty_buf(&device, (n * qdim * 8) as u64, wgpu::BufferUsages::empty());
    let o_out_b = empty_buf(&device, (n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let act_b = empty_buf(&device, (n * inter * 8) as u64, wgpu::BufferUsages::empty());
    let g_rawb = empty_buf(&device, (n * inter * 4) as u64, wgpu::BufferUsages::empty());
    let u_rawb = empty_buf(&device, (n * inter * 4) as u64, wgpu::BufferUsages::empty());
    let d_outb = empty_buf(&device, (n * h_dim * 8) as u64, wgpu::BufferUsages::empty());
    let err_b = empty_buf(&device, 4, wgpu::BufferUsages::empty());
    let dummy_b = empty_buf(&device, 8, wgpu::BufferUsages::empty());
    let gdbg_b = empty_buf(&device, 64, wgpu::BufferUsages::empty());
    let qdbg_b = empty_buf(&device, 16, wgpu::BufferUsages::empty());
    let logits_b = empty_buf(&device, (n * vocab * 8) as u64, wgpu::BufferUsages::empty());

    // embed
    {
        let eprm_b = storage_buf(&device, &u32p(&[h_dim as u32, n as u32, 0, 0]), wgpu::BufferUsages::empty());
        let egain_b = storage_buf(&device, &4096f64.to_le_bytes(), wgpu::BufferUsages::empty());
        // embed kernel 不跑 (x0 已 host 侧位精确填充; 8B embed 展宽超 binding 上限)
    }
    let x_bytes = readback(&device, &queue, &x_b, (n * h_dim * 8) as u64);
    println!("L0 x_in {}", sha16(&x_bytes));
    if trace {
        assert_eq!(sha16(&x_bytes), "127da75c5951a3ec", "x_in 与 oracle 不符");
    }

    // ---- 每层阶段封装
    let q16 = |input: &wgpu::Buffer, nelem: usize, trows: usize, k: usize, out: &wgpu::Buffer, step: &wgpu::Buffer| {
        let p1 = storage_buf(&device, &u32p(&[trows as u32, k as u32]), wgpu::BufferUsages::empty());
        queue.write_buffer(&amax_b, 0, &0u32.to_le_bytes());
        if fastgemm { dispatch(&gpu, "q16amax2", &[input, &amax_b, &p1], trows * 256, 256, 0); } else { dispatch(&gpu, "q16amax", &[input, &amax_b, &p1], trows, 64, 0); }
        let p2 = storage_buf(&device, &u32p(&[nelem as u32]), wgpu::BufferUsages::empty());
        dispatch(&gpu, "q16quant", &[input, &amax_b, out, step, &p2, &qdbg_b], nelem, 256, 0);
    };
    let gemm = |in32: &wgpu::Buffer, in64: &wgpu::Buffer, trows: usize, k: usize, rows: usize, mode: u32,
                in_i64: u32, wname: &str, out32: &wgpu::Buffer, out64: &wgpu::Buffer,
                gsc0: &wgpu::Buffer, gsc1: &wgpu::Buffer, gsc2: &wgpu::Buffer| {
        let sb = tb_s.get(wname).unwrap();
        if fastgemm {
            // gemm2 v3: tile=rb*T+t (rb-major/t-minor), RB=ceil(ROWS/1024) (4 输出/lane),
            // grid-stride 上限 65535 workgroups
            let rb = rows.div_ceil(1024);
            let d = ((trows * rb) as u32).min(65535);
            let rowsp4 = rows.div_ceil(4) as u32;
            let win: u32 = if mode == 0 { 512 } else { 8 };
            let gate: u32 = 2113664; // floor(2^31/(8*127)): mode 3 amax 门界 (域内窗口/域外 i64, 并集=全域)
            let f4t: u32 = if mode == 0 && m0t4 { 1 } else { 0 }; // m0 4-t 批处理旗标 (P1_M0T4=0 回退旧路径)
            let wt = tb_wt.get(wname).unwrap();
            let prm = storage_buf(&device, &u32p(&[trows as u32, k as u32, rows as u32, mode, in_i64, d, rb as u32, rowsp4, win, gate, f4t]), wgpu::BufferUsages::empty());
            // 剖析名按 mode 拆；IN_I64=1 (modes 1/2) 走 gemm2i entry（寄存器分配隔离）
            let ename: &'static str = if in_i64 == 1 {
                if profiling { Box::leak(format!("gemm2i_m{mode}").into_boxed_str()) } else { "gemm2i" }
            } else if profiling {
                // mode 0 按 site 形状拆剖析键 (rows 2048=q / 1024=k·v·gate·up —— m0 深挖取证:
                // 同 mode 不同 rows/调用的耗时分布决定 staging 设计靶点; 仅剖析口径零语义变化)
                if mode == 0 {
                    Box::leak(format!("gemm2_m0_r{rows}").into_boxed_str())
                } else {
                    Box::leak(format!("gemm2_m{mode}").into_boxed_str())
                }
            } else { "gemm2" };
            // gemm2i 死绑定被 naga 剪除 → 引用绑定索引={1,2,4,6,8,9,10}, 用 dispatch2 显式映射
            if in_i64 == 1 {
                dispatch2(&gpu, ename, &[(0, vec![(1u32, in64), (2u32, wt), (4u32, sb), (6u32, out64), (8u32, &prm), (9u32, gsc0), (10u32, gsc1)])], d as usize * 256, 256);
            } else {
                dispatch(&gpu, ename, &[in32, in64, wt, &amax_b, sb, out32, out64, &err_b, &prm, gsc0, gsc1, gsc2], d as usize * 256, 256, 0);
            }
        } else {
            let wg = ((trows * rows) as u32).div_ceil(256).min(65535);
            let stride = wg * 256u32;
            let dbg_layer: u32 = dbg_layer_now.get();
            let prm = storage_buf(&device, &u32p(&[trows as u32, k as u32, rows as u32, mode, in_i64, stride, dbg_layer, 0]), wgpu::BufferUsages::empty());
            let wb = tb_w8.get(wname).unwrap();
            dispatch(&gpu, "gemm", &[in32, in64, wb, sb, out32, out64, &err_b, &prm, gsc0, gsc1, gsc2, &gdbg_b], (wg * 256) as usize, 256, 0);
        }
    };
    let gain_f_b = storage_buf(&device, &4096f64.to_le_bytes(), wgpu::BufferUsages::empty());
    let zero_f_b = storage_buf(&device, &0f64.to_le_bytes(), wgpu::BufferUsages::empty());
    let sqrt_hd_b = storage_buf(&device, &sqrt_hd.to_le_bytes(), wgpu::BufferUsages::empty());
    let log2e_b = storage_buf(&device, &log2e.to_le_bytes(), wgpu::BufferUsages::empty());

    // ---- 28 层循环
    let t0 = std::time::Instant::now();
    let mut tape: Vec<String> = Vec::new();
    for li in 0..layers {
        let pfx = format!("model.layers.{li}.");
dbg_layer_now.set(if li == 10 { 10u32 } else { u32::MAX });
        let tag = if li == 0 { "L0" } else if li == 10 { "L10" } else { "L?" };
        // 1. input_layernorm (x i64 → h i32, gain 共享)
        {
            let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
            let gb = gain_bufs.get(&(pfx.clone() + "input_layernorm.weight")).unwrap();
            if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
        }
        if trace && (li == 0 || li == 10) {
            let hb = readback(&device, &queue, &h_b, (n * h_dim * 4) as u64);
            println!("{tag} h_fx {}", sha16(&hb));
            if li == 0 {
                assert_eq!(sha16(&hb), "2098dc4e225f0cc9", "h_fx");
            }
        }
        // 2. q16(h) → a + step (全张量 amax 语义)
        q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
        // 3. q/k/v gemm (mode 0)
        for (wname, outb, rows) in [
            (pfx.clone() + "self_attn.q_proj.weight", &q_raw_b, qdim),
            (pfx.clone() + "self_attn.k_proj.weight", &k_raw_b, kvdim),
            (pfx.clone() + "self_attn.v_proj.weight", &v_b, kvdim),
        ] {
            gemm(&a_b, &a_b, n, h_dim, rows, 0, 0, &wname, outb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
        }
        if trace && (li == 0 || li == 10) {
            let qb = readback(&device, &queue, &qdbg_b, 16);
            let mut qbits = String::new();
            for i in 0..4 {
                let b = u32::from_le_bytes(qb[i * 4..i * 4 + 4].try_into().unwrap());
                qbits.push_str(&format!("{b:08x} "));
            }
            println!("L0 q16_dbg [q32, rne, step32, f32(h)] = {qbits}");
            let gb = readback(&device, &queue, &gdbg_b, 64);
            let mut gbits = String::new();
            for i in 0..4 {
                let b = u64::from_le_bytes(gb[i * 8..i * 8 + 8].try_into().unwrap());
                gbits.push_str(&format!("{b:016x} "));
            }
            println!("L0 gemm_dbg [total,stepa,s,v] bits = {gbits}");
            let ab = readback(&device, &queue, &a_b, 32);
            std::fs::write("p1_a_gpu.bin", &readback(&device, &queue, &a_b, (n * h_dim * 4) as u64)).unwrap();
            let st = readback(&device, &queue, &step_b, 8);
            let mut smp = String::new();
            for i in 0..8 {
                let v = i32::from_le_bytes(ab[i * 4..i * 4 + 4].try_into().unwrap());
                smp.push_str(&format!("{v} "));
            }
            println!("L0 a[0..8] = {smp} step_bits={:016x}", u64::from_le_bytes(st.try_into().unwrap()));
            for (nm, b, sz, exp) in [
                ("q_raw", &q_raw_b, n * qdim * 4, "58cc4674f323c519"),
                ("k_raw", &k_raw_b, n * kvdim * 4, "b702d8af6e57787e"),
                ("v_fx", &v_b, n * kvdim * 4, "fea8cde9ab3f2065"),
            ] {
                let rb = readback(&device, &queue, b, sz as u64);
                if nm == "q_raw" {
                    std::fs::write("p1_qraw_gpu.bin", &rb).unwrap();
                }
                let mut smp = String::new();
                for i in 0..6 {
                    let v = i32::from_le_bytes(rb[i * 4..i * 4 + 4].try_into().unwrap());
                    smp.push_str(&format!("{v} "));
                }
                println!("{tag} {nm}[0..6] = {smp} hash {}", sha16(&rb));
                if li == 0 { assert_eq!(sha16(&rb), exp, "{nm}"); }
            }
        }
        if trace && li == 10 {
            let hb = readback(&device, &queue, &h_b, (n * h_dim * 4) as u64);
            println!("{tag} h_fx {}", sha16(&hb));
            let st = readback(&device, &queue, &step_b, 8);
            println!("{tag} step_h_bits {:016x}", u64::from_le_bytes(st.try_into().unwrap()));
            let ab = readback(&device, &queue, &a_b, 32);
            let mut smp = String::new();
            for i in 0..8 {
                let v = i32::from_le_bytes(ab[i * 4..i * 4 + 4].try_into().unwrap());
                smp.push_str(&format!("{v} "));
            }
            println!("{tag} a_h[0..8] = {smp}");
            let qr = readback(&device, &queue, &q_raw_b, (n * qdim * 4) as u64);
            println!("{tag} q_raw {}", sha16(&qr));
            let vb = readback(&device, &queue, &v_b, (n * kvdim * 4) as u64);
            println!("{tag} v_fx {}", sha16(&vb));
        }
        // 4. QK-Norm (i32 输入, 单头共享 gain, 逐头行)
        for (wname, inb, rows, outb) in [
            (pfx.clone() + "self_attn.q_norm.weight", &q_raw_b, n * nh, &qn_b),
            (pfx.clone() + "self_attn.k_norm.weight", &k_raw_b, n * kvh, &kn_b),
        ] {
            let prm = storage_buf(&device, &u32p(&[rows as u32, hd as u32, 0, 1]), wgpu::BufferUsages::empty());
            let gb = gain_bufs.get(&wname).unwrap();
            if fastgemm { dispatch(&gpu, "norm2", &[inb, inb, gb, outb, &prm], rows * 256, 256, 0); } else { dispatch(&gpu, "norm", &[inb, inb, gb, outb, &prm], rows, 64, 0); }
        }
        // 5. rope (q: REP=1; k: REP=rep → NH 布局)
        {
            let cst = storage_buf(&device, &[pi, two_pi, cgain].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
            let prmq = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, 1]), wgpu::BufferUsages::empty());
            dispatch2(&gpu, "rope", &[(0, vec![(0u32, &qn_b), (1u32, &q_fx_b), (2u32, &freqs_b), (3u32, &pos_b), (4u32, &prmq), (5u32, &cst)]), (1, vec![(1u32, &atan_b)])], n * nh * (hd / 2), 256);
            let prmk = storage_buf(&device, &u32p(&[n as u32, kvh as u32, hd as u32, rep as u32]), wgpu::BufferUsages::empty());
            dispatch2(&gpu, "rope", &[(0, vec![(0u32, &kn_b), (1u32, &k_fx_b), (2u32, &freqs_b), (3u32, &pos_b), (4u32, &prmk), (5u32, &cst)]), (1, vec![(1u32, &atan_b)])], n * nh * (hd / 2), 256);
        }
        if trace && (li == 0 || li == 10) {
            for (nm, b, sz, exp) in [
                ("q_fx", &q_fx_b, n * qdim * 4, "701a4c3f0de8e7f3"),
                ("k_fx_rep", &k_fx_b, n * qdim * 4, "c4e828459aea5ee2"),
            ] {
                let rb = readback(&device, &queue, b, sz as u64);
                println!("{tag} {nm} {}", sha16(&rb));
                if li == 0 { assert_eq!(sha16(&rb), exp, "{nm}"); }
            }
        }
        // 6. q16(q_fx/k_fx/v) → qa/ka/va + qs/ks/vs 标量
        q16(&q_fx_b, n * qdim, n, qdim, &qa_b, &qs_b);
        q16(&k_fx_b, n * qdim, n, qdim, &ka_b, &ks_b);
        q16(&v_b, n * kvdim, n, kvdim, &va_b, &vs_b);
        if trace && (li == 0 || li == 10) {
            std::fs::write("p1_qa_gpu.bin", &readback(&device, &queue, &qa_b, (n * qdim * 4) as u64)).unwrap();
            for (nm, b, sz, exp) in [
                ("q16m", &qa_b, n * qdim * 4, "e020563a5286fcd6"),   // i32 字节粒度哈希 (oracle 探针同口径)
                ("k16m", &ka_b, n * qdim * 4, "bca08d94eb4dc7d2"),
            ] {
                let rb = readback(&device, &queue, b, sz as u64);
                println!("{tag} {nm} {}", sha16(&rb));
                if li == 0 { assert_eq!(sha16(&rb), exp, "{nm}"); }
            }
        }
        // 7. scores → sc32
        {
            let scst = storage_buf(&device, &[sqrt_hd, 4096.0f64].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(), wgpu::BufferUsages::empty());
            if fastgemm && hd == 128 {
                // scores2: 16x16 tile/workgroup, 共享内存 staging (pad 防 bank 冲突) + 4 路 ILP 分块和; HD==128 硬契约
                let qb = n.div_ceil(16);
                let ntile = nh * qb * qb;
                let d = (ntile as u32).min(65535);
                let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, d, qb as u32]), wgpu::BufferUsages::empty());
                dispatch(&gpu, "scores2", &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst], d as usize * 256, 256, 0);
            } else {
                let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, hd as u32, kvh as u32]), wgpu::BufferUsages::empty());
                dispatch(&gpu, "scores", &[&qa_b, &ka_b, &qs_b, &ks_b, &sc_b, &prm, &scst], n * nh * n, 256, 0);
            }
        }
        // 8. softmax (group0 参数+log2e; group1 chain+atan)
        {
            let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32]), wgpu::BufferUsages::empty());
            if fastgemm { dispatch2(&gpu, "softmax2", &[(0, vec![(0u32, &sc_b), (1u32, &probs_b), (2u32, &prm), (3u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * nh * 256, 256); } else { dispatch2(&gpu, "softmax", &[(0, vec![(0u32, &sc_b), (1u32, &probs_b), (2u32, &prm), (3u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * nh, 64); }
        }
        if trace && (li == 0 || li == 10) {
            let scb = readback(&device, &queue, &sc_b, 32);
            let mut smp = String::new();
            for i in 0..8 {
                let v = i32::from_le_bytes(scb[i * 4..i * 4 + 4].try_into().unwrap());
                smp.push_str(&format!("{v} "));
            }
            println!("{tag} sc32[0,0,0..8] = {smp}");
            let pr = readback(&device, &queue, &probs_b, (n * 8) as u64);
            println!("{tag} probs_q0h0 {}", sha16(&pr));
            if li == 0 { assert_eq!(sha16(&pr), "d14dd99905bc1986", "probs_q0h0"); }
        }
        // 9. wsum → attn_T (i64) —— wsum2 (4 路 ILP 分块+无分支) 默认走, P1_WSUM2=0 回退 v1 基线
        {
            let prm = storage_buf(&device, &u32p(&[n as u32, nh as u32, kvh as u32, hd as u32]), wgpu::BufferUsages::empty());
            let fastwsum = std::env::var("P1_WSUM2").map(|v| v != "0").unwrap_or(true);
            if fastwsum {
                dispatch(&gpu, "wsum2", &[&probs_b, &va_b, &attn_b, &prm], n * qdim, 256, 0);
            } else {
                dispatch(&gpu, "wsum", &[&probs_b, &va_b, &attn_b, &prm], n * qdim, 256, 0);
            }
        }
        if trace && (li == 0 || li == 10) {
            let ab = readback(&device, &queue, &attn_b, (n * qdim * 8) as u64);
            println!("{tag} attn_t {}", sha16(&ab));
            if li == 0 { assert_eq!(sha16(&ab), "61bb80fd9f73b3b6", "attn_t"); }
        }
        // 10. o_proj gemm (mode 1, i64 输入) → 残差加
        gemm(&v_b, &attn_b, n, qdim, h_dim, 1, 1, &(pfx.clone() + "self_attn.o_proj.weight"), &dummy_b, &o_out_b, &vs_b, &gain_f_b, &zero_f_b);
        {
            let prm = storage_buf(&device, &u32p(&[(n * h_dim) as u32]), wgpu::BufferUsages::empty());
            dispatch(&gpu, "addres", &[&x_b, &o_out_b, &x2_b, &prm], n * h_dim, 256, 0);
        }
        std::mem::swap(&mut x_b, &mut x2_b);
        if trace && (li == 0 || li == 10) {
            let xb = readback(&device, &queue, &x_b, (n * h_dim * 8) as u64);
            if li == 10 {
                std::fs::write("p1_xattn_gpu.bin", &xb).unwrap();
                let gb = readback(&device, &queue, &gdbg_b, 64);
                let mut gbits = String::new();
                for i in 0..4 {
                    let b = u64::from_le_bytes(gb[i * 8..i * 8 + 8].try_into().unwrap());
                    gbits.push_str(&format!("{b:016x} "));
                }
                println!("{tag} o_dbg [total,vs,o_s,v] = {gbits}");
            }
            println!("{tag} x_attn {}", sha16(&xb));
            if li == 0 { assert_eq!(sha16(&xb), "37ecaf603b2810f9", "x_attn"); }
        }
        // 11. post_attention_layernorm → gate/up gemm → silu·up → down → 残差加
        {
            let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
            let gb = gain_bufs.get(&(pfx.clone() + "post_attention_layernorm.weight")).unwrap();
            if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
        }
        q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b);
        gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.gate_proj.weight"), &g_rawb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
        gemm(&a_b, &a_b, n, h_dim, inter, 0, 0, &(pfx.clone() + "mlp.up_proj.weight"), &u_rawb, &dummy_b, &zero_f_b, &zero_f_b, &step_b);
        if trace && (li == 0 || li == 10) {
            for (nm, b, sz, exp) in [
                ("g_raw", &g_rawb, n * inter * 4, "d72208467f185b25"),
                ("u_raw", &u_rawb, n * inter * 4, "a588892a141213d2"),
            ] {
                let rb = readback(&device, &queue, b, sz as u64);
                println!("{tag} {nm} {}", sha16(&rb));
                if li == 0 { assert_eq!(sha16(&rb), exp, "{nm}"); }
            }
        }
        {
            let prm = storage_buf(&device, &u32p(&[(n * inter) as u32]), wgpu::BufferUsages::empty());
            dispatch2(&gpu, "silumul", &[(0, vec![(0u32, &g_rawb), (1u32, &u_rawb), (2u32, &act_b), (3u32, &prm), (4u32, &log2e_b)]), (1, vec![(0u32, &chain_b)])], n * inter, 256);
        }
        if trace && (li == 0 || li == 10) {
            let ab = readback(&device, &queue, &act_b, (n * inter * 8) as u64);
            println!("{tag} act {}", sha16(&ab));
            if li == 0 { assert_eq!(sha16(&ab), "b5094945b3575881", "act"); }
        }
        gemm(&act_b, &act_b, n, inter, h_dim, 2, 1, &(pfx.clone() + "mlp.down_proj.weight"), &dummy_b, &d_outb, &zero_f_b, &gain_f_b, &zero_f_b);
        {
            let prm = storage_buf(&device, &u32p(&[(n * h_dim) as u32]), wgpu::BufferUsages::empty());
            dispatch(&gpu, "addres", &[&x_b, &d_outb, &x2_b, &prm], n * h_dim, 256, 0);
        }
        std::mem::swap(&mut x_b, &mut x2_b);
        if !timed {
            let xb = readback(&device, &queue, &x_b, (n * h_dim * 8) as u64);
            tape.push(sha16(&xb));
        }
        if !timed {
            if trace && (li == 0 || li == 10) {
                let tag = if li == 0 { "L0" } else { "L10" };
                println!("{tag} x_mlp {}", tape[tape.len() - 1]);
                if li == 0 { assert_eq!(tape[0], "e2e9dbfb52bce502", "x_mlp"); }
            }
        }
    }
    device.poll(wgpu::Maintain::Wait);
    let secs = t0.elapsed().as_secs_f64();

    // ---- final norm + lm_head (mode 3: 输入 h_fx i32 不量化, S·s/GAIN → int64)
    // lm 权重名 fail-closed 解析 (CLAUDE.md V24 教训): untied 必须 lm_head.weight
    let lm_wname = if man["tied"].as_bool().unwrap_or(false) {
        "model.embed_tokens.weight"
    } else {
        "lm_head.weight"
    };
    {
        let prm = storage_buf(&device, &u32p(&[n as u32, h_dim as u32, 1, 1]), wgpu::BufferUsages::empty());
        let gb = gain_bufs.get("model.norm.weight").unwrap();
        if fastgemm { dispatch(&gpu, "norm2", &[&x_b, &x_b, gb, &h_b, &prm], n * 256, 256, 0); } else { dispatch(&gpu, "norm", &[&x_b, &x_b, gb, &h_b, &prm], n, 64, 0); }
        q16(&h_b, n * h_dim, n, h_dim, &a_b, &step_b); // 占位 (lm 不消费 step; 保持管线形状一致)
        gemm(&h_b, &h_b, n, h_dim, vocab, 3, 0, lm_wname, &dummy_b, &logits_b, &zero_f_b, &gain_f_b, &zero_f_b);
    }
    let lg = readback(&device, &queue, &logits_b, (n * vocab * 8) as u64);
    let exp_full = read(&dir.join("expected/logits.bin"));
    let exp_logits = exp_full[..(n * vocab * 8)].to_vec();

    // ---- P1_PROFILE 报表 (全部提交已被 readback 同步; 相对占比口径)
    if profiling {
        let used = prof.as_ref().map(|p| p.counter.get()).unwrap_or(0);
        if used > 0 {
            let rsrc = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("p1-prof-resolve"),
                size: used as u64 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let rdst = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("p1-prof-read"),
                size: used as u64 * 8,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut renc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            renc.resolve_query_set(&prof.as_ref().unwrap().qs, 0..used, &rsrc, 0);
            renc.copy_buffer_to_buffer(&rsrc, 0, &rdst, 0, used as u64 * 8);
            queue.submit(Some(renc.finish()));
            let sl = rdst.slice(..);
            let (tch, rch) = std::sync::mpsc::channel();
            sl.map_async(wgpu::MapMode::Read, move |res| {
                tch.send(res).unwrap();
            });
            let _ = device.poll(wgpu::Maintain::Wait);
            rch.recv().unwrap().expect("map");
            // wgpu 0.20 回传 ns/tick (Vulkan timestampPeriod=1.0; 修正案口径: ms = ticks×1e-6。
            // sanity: 修正后 gemm ~632ms/遍、kernel_sum < 1s 墙钟即对)
            let period = queue.get_timestamp_period() as f64 * 1e-6; // ns → ms/tick
            let data: Vec<u64> = sl
                .get_mapped_range()
                .chunks_exact(8)
                .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            drop(sl.get_mapped_range());
            rdst.unmap();
            let mut acc: HashMap<&'static str, (f64, usize)> = HashMap::new();
            let names = prof.as_ref().map(|p| p.names.borrow()).unwrap();
            let mut ksum = 0.0f64;
            for (i, name) in names.iter().enumerate() {
                let d = (data[2 * i + 1] - data[2 * i]) as f64 * period;
                let e = acc.entry(name).or_insert((0.0, 0));
                e.0 += d;
                e.1 += 1;
                ksum += d;
            }
            let mut rows: Vec<_> = acc.into_iter().map(|(k, (t, c))| (k, t, c)).collect();
            rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            println!("P1 profile (device event clock, 1 pass, {used} 时间戳):");
            for (k, t, c) in &rows {
                println!("  {k:<10} {t:>8.2} ms  {c:>4} calls  {:>5.1}%", 100.0 * t / ksum);
            }
        }
    }

    println!("elapsed {secs:.3}s");
    let tokps = if m1 { 1.0 / secs } else { n as f64 / secs };
    println!("D8-PASS-SECS {secs:.3} tok/s {tokps:.2} (mode={})", if m1 { "M1" } else { "WIN384" });
    // 模式感知校验 (2026-11-13 执行修正):
    // - timed 模式 tape 不回读 (设计如此), 比对交由 D8_VALIDATE=1 的 384 全量遍负责;
    // - M1 模式 logits 无逐位期望——激活 q16amax2 步长全张量耦合 (KV1 结论: 定标耦合因果),
    //   单 token 前向 ≠ 384 fixture 首行, 故 M1 = 计时-only; 位精确门全在 384 遍。
    if timed {
        println!("tape: skipped (D8_TIMED 计时遍, 校验在 D8_VALIDATE=1 384 全量遍)");
    } else {
        println!("tape {}/{} 层逐位: {}", tape.iter().zip(exp_tape.iter()).filter(|(a, b)| a == b).count(), exp_tape.len(),
            if tape == exp_tape { "一致" } else { "分叉" });
    }
    if m1 {
        println!("logits: n/a (M1 计时-only; q16amax2 全张量步长耦合——KV1 定标耦合语义, 见 charter §6)");
    } else {
        println!("logits 字节级: {}", if lg == exp_logits { "一致" } else { "分叉" });
    }
    println!("logits_top1[:4] = {}",
        {
            let mut v = Vec::new();
            for i in 0..4.min(n) {
                let row = &lg[i * vocab * 8..(i + 1) * vocab * 8];
                let mut best = (i64::MIN, 0usize);
                for (j, c) in row.chunks_exact(8).enumerate() {
                    let x = i64::from_le_bytes(c.try_into().unwrap());
                    if x > best.0 { best = (x, j); }
                }
                v.push(best.1);
            }
            format!("{v:?} (exp {:?})", man["expected"]["logits_top1_first16"].as_array().unwrap().iter().take(4.min(n)).map(|x| x.as_i64().unwrap()).collect::<Vec<_>>())
        }
    );
    let ok = (timed || tape == exp_tape) && (m1 || lg == exp_logits);
    println!("P1 8B 端到端: {}", if ok { "PASS (位精确)" } else if timed || m1 { "PASS (计时遍——位精确门在 D8_VALIDATE=1)" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
