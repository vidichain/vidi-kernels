# vidi-kernels（共识层 kernel 仓 · 本目录骨架 W2 起步）

> 语义唯一来源：W2 kernel 语义规范（v0.1.2，指纹 `17668da947c2aed5`；语义规范、向量
> 生成器与 Python 冻结链随内部工程档分发，不入公开仓）。
> Python 冻结链（V24 引擎 / norma_fx / fx_tables / oracle）是验证器与向量源，本仓实现与它们位精确对账。
> 2026-11-16：tnet-core / tnet-node（节点/共识/钱包）已拆至兄弟仓 `../vidi-node/`，
> 生成矿工 `mine_8b_net` 移至兄弟仓 `../vidi-mine/`（子项目目录名统一 vidi- 前缀；
> 其生成器 `tools/gen_mine_8b_net.py` 引用本仓冻结判定环 `mine_8b.rs`；
> 本仓保留 mine_8b / decode / recon 全部 bins 与 kernels 库）。

## 布局

| 路径 | 内容 |
|---|---|
| `crates/vidi-kernels-ref/` | **P0：CPU 参考实现（Rust）**——oracle（`a413eb14ae7e6a51`）语义 1:1 移植；`tests/conformance.rs` 对向量集逐位对账（**PASS 2026-11-11**） |
| `crates/kernels-wgsl/` | **P1：WGSL/wgpu 原型（Vulkan）→ 定稿主栈（规范 v0.2）**——**端到端 PASS：tape 28/28 逐位 + logits 字节级一致，1s（CPU 参考 76.5s）**；`P1_TRACE=1` 阶段追踪；`P1_PROFILE=1` 逐 kernel 设备钟剖析；**gemm2 生产优化默认启用（2026-11-12，A/B 7.7×，位精确 PASS；`P1_GEMM2=0` 回退 v1 对照基线）** |
| `crates/wgpu-probe/` | P1 前置探测：4090 适配器能力（Vulkan: SHADER_F64+INT64 ✓；Dx12/OpenGL 无 int64 排除） |
| `vectors/p0-06b/` | P0 一致性向量（**生成物，不入 git**；来源=内部工程档 `gen_vectors_p0.py`，oracle + `_v11_data.npz`） |
| `vectors/p0-14b/` | **14B 一致性向量（untied 路径，2026-11-12）**——gen_vectors_14b.py 生成（safetensors bf16→f32 无损展宽）；**oracle↔Rust tape 40/40 + logits 字节级 PASS**（`p14b_route1` 例程；~74.3GB 不入 git） |
| `crates/kernels-cuda/` | **P2：CUDA 原型**——**端到端 PASS 2026-11-11：tape 28/28 逐位 + logits 字节级一致，1.07s（4090, sm_89 cubin）**；`P2_TRACE=1` 阶段追踪；环境要求见 `crates/kernels-cuda/build.rs` 头注（nvcc ≥12.8 + vcvars，FFI raw-dylib 直连 nvcuda.dll） |

## C6 硬数据（WGSL/wgpu 0.20 · Vulkan/4090 实测 2026-11-11）

1. **naga 0.20 f64 乘法位精确、f64 加法丢精度**——`v=(w8·s)·GAIN` 与 CPU 位模式逐位同；
   魔数取整 `(m+2^52)-2^52` 在 GPU 上坏（-52.88→-52）。**结论：f64 语义在 WGSL 内
   不得依赖加法**。
2. **解法=round-half-even 的 u64 位域分解**（IEEE 双精度位操作，纯整数，零 f64 加法
   依赖，跨后端可移植）——P1 端到端实证。
3. **naga 内建 f64→f32 转换是截断**（须位域正确舍入 `cvt_f64_f32`）；**Vulkan FDiv
   容差 ~2.5ulp**（f32 除法须 `div_f32` 位域实现：i64 整除有效数字 + guard/sticky
   半偶 + 双分支指数）。
4. **naga 整数坑**：i64 `%` 负数语义错（用截断除法构造余数）；u64 除法/乘法不可信
   （正数域用 i64）；移位量 ≥ 位宽会环绕（rne 须宽度守卫）。
5. naga 0.20 语法坑：无 `enable` 指令；无 64 位字面量（u64 常量由 `u64(0x80000000u)<<32`
   组装）；u64 移位量必须 u32；uniform 地址空间不收 f64（用 storage）；builtin
   min/max 不做 abstract 转换。
6. 后端矩阵：Vulkan=INT64+F64+TIMESTAMP ✓；Dx12=无 INT64/F64；OpenGL=storage buffer 上限 16。

## C6 对照：CUDA 侧（nvcc 13.4 · 4090 实测 2026-11-11）

1. `--fmad=false` + 默认 `--prec-div=true --ftz=false` 下 CUDA 浮点遵循 IEEE 754：
   `rint()` 即 round-half-even、f32 除法与 f64→f32 转换正确舍入——**上节六条 naga
   坑全部无需位域模拟**，WGSL 侧 rne/div/cvt 位域四件套在 CUDA 侧为零，设备代码
   直用原生算术即位精确（这是双路线对比的核心成本差）。
2. 工程坑四条（详见 spec-hash 登记册 P2 节）：①`cmd /C` 须 `raw_arg`（`args()` 的
   引号转义静默失败）；②CUDA 13.x `cuda.lib` 无 `__imp_cu*`（垫片库）→ FFI 用
   `kind="raw-dylib"` 直连 nvcuda.dll；③`-cubin` 不允许多 `-gencode` → 每架构一份
   cubin、host 按 CC fail-closed 选择；④nvcc 按 codepage 936 读 .cu，UTF-8 注释
   尾字节 0x5C 吞换行 → **`.cu` 必须纯 ASCII**。
3. 本机 build.rs 为 Windows 分支（vcvars/raw_arg）；Linux host 构建路径随 P3 交付。

## 运行一致性对账

```powershell
cd vidi-kernels
cargo test --release -p vidi-kernels-ref
```

通过线：权重包逐张量字节一致 + 逐层 x_i tape（sha256[:16] 链）逐位一致 + int64 logits 字节一致。
向量缺失时从内部工程档取 `gen_vectors_p0.py` 运行（约 4 分钟，写 ~3.5GB；工程档不入公开仓）。

**P0 状态（2026-11-11 深夜）：PASS** —— 197 张量 + gains 字节一致 / 28 层 tape 逐位 /
logits 字节一致（76.5s release）。语义规范版本 v0.1.2（`17668da947c2aed5`）。
调试期排障工具：`P0_TRACE=1` 环境变量打印层 0 各阶段 sha256[:16]（对照
内部工程档 `_dbg_p0_stages.py` oracle 侧同标签输出）。

**P2 状态（2026-11-11 深夜）：PASS** —— `cargo run --release -p kernels-cuda`
（Windows host：nvcc ≥12.8 + vcvars64；4090 走 sm_89 cubin）。tape 28/28 逐位 /
logits 字节一致（1.07s）；`P2_TRACE=1` 打印 L0/L10 各阶段哈希（与 P1 锚点同表）。

**P3 状态（2026-11-11 深夜）：PASS（双卡收口）** —— 4090(Ada/sm_89) 持续 153 tok/s
（150W 功率墙）vs 5070(Blackwell/sm_120) 持续 150 tok/s（无墙），Δ1.7%；两侧端到端
+ 锚点全同（3090-lab 无 sudo nvcc 12.9 拼装）。build.rs 已跨平台（`#[cfg]` 拆分
spawn_nvcc；Linux 直接 spawn nvcc + stubs 链接）。C6 四步全部收口，**kernel 栈绑定已定稿
= WGSL 纯 Rust wgpu**（规范 v0.2 `05e3e27b…`；本 crate 冻结为对照验证器，三方交叉锚）。
**P3_PROFILE 剖析（对照器验收工具）**：`P3_BENCH=1 P3_PROFILE=1` —— gemm **94.2%**
设备时间、bubble 仅 0.7%（launch-bound 否证，纯计算瓶颈）；复测 2007 ms/pass
（跑内 ±0.1%），跨跑功率态方差 153–200 tok/s 带。**WGSL 生产优化 = 只优化 GEMM**。
路线 1 实测件：`cargo run --release -p vidi-kernels-ref --example route1_bench`
（尾段重放曲线：head-only 19.5% / k=7 40.5%，逐点逐位对拍；engine `replay_tail`/
`forward_snapshots` 入口，conformance 回归把关）。

**gemm2 生产优化（2026-11-12，W2 第一靶）：PASS 位精确 + A/B 7.7×** —— 默认启用；
`P1_GEMM2=0` 回退 v1 对照基线（v1 语义路径一字未动）。设计：①权重 k-major 4×i8 打包
（32× sector 放大 + 4× 字节放大清零，上传 ÷4）；②契约域内 i32 乘加 + i64 窗口 flush
（mode 0 全 512 块 i32 零溢出=规范 §4.1 块界证明；mode 3 WIN=8 + amax 门，域内窗口/
域外 i64，并集=§4.2 全域零语义边界；mode 1/2 i64 激活保持 i64 乘积）；③rb-major/
t-minor 网格映射（lm 权重字 L2 跨 t 复用）。同会话 A/B（设备钟）：gemm 561.85→73.19 ms
（7.7×）、全管线 kernel_sum 637→160 ms（4.0×）。

**第二靶（2026-11-12）：norm2/softmax2/q16amax2 + scores i32 窗口，全线位精确 PASS** ——
norm 40.35→1.60 ms（25×）/ softmax 36.18→2.84 ms（12.7×）/ q16amax 8.65→0.50 ms（17×）；
scores 窗口仅 −7%（乘法非瓶颈，q/k 散布读为主 → 下一靶 tiled rewrite）。

**gemm2 v3 深挖（2026-11-12）：4 输出/lane + 无计数器展开窗，位精确 PASS** —— m0
2.17×、lm 3.10×（WIN=8 逐乘积计数器实锤为 lm 元凶）；i64 路径（m1/m2）保持乘积 i64。

**全量口径（剖析槽位修正后）：v1 1947 ms → 82 ms = 23.7×**（gemm 合计 1826→63ms =
29×）。⚠ 修正：旧 `PROF_SLOTS=1024` 恰=512 dispatch，尾部（含 lm）被静默丢弃——此前
「637→95ms」等为前缀截断和，比率仍有效，绝对值以全量口径为准。**优化段收官件**：
`scores2`（16×16 tile 共享内存分块 + 4 路 ILP，27.4→4.48ms）+ `gemm2i`（modes 1/2
专用 entry：i64 4-out 曾拉高 gemm2 整 kernel 寄存器压力致 lm 回退 +40%，实测抓到后
拆 entry 隔离 → lm 14.44ms；HD==128 硬契约回退 v1）。登记册 v4 节（main.rs
`7b1744ffadb18e70`）。剩余：wsum 5.3ms、m0 25.3ms（k 维 staging）。

## 语义陷阱速查（实现者必读，详见规范 §3/§4.2）

1. q16 动态步长除法实走 **fp32**（`round_f32(f32(t)/f32(step))`）——不是 f64；
2. GAIN 抵消表：down_proj **无除法** / o_proj 单次 `/GAIN` / lm 一次 `/GAIN`；
3. `round` 一律 half-to-even（f64/f32 各有魔数实现，见 `quant.rs`）；
4. freqs / sqrt_hd 构建期烘焙入向量 manifest，运行时零 pow 依赖；
5. 结构性溢出（块界）= 拒绝；值域饱和 = clamp（计数上报）。

## License

Apache-2.0 — see [`LICENSE`](LICENSE).

**If you use this code**, Apache-2.0 lets you use, modify and redistribute it
— including in closed-source and commercial products — without publishing your
own changes. In return, keep the attribution visible: ship the
[`LICENSE`](LICENSE) alongside the code, keep the copyright/SPDX notices in the
source files, keep the `NOTICE` contents, and mark files you changed. You do
not have to credit VIDI in your product UI or marketing; the obligation
attaches to the distributed code. You may not use the VIDI name or logo as if
your product were official.
