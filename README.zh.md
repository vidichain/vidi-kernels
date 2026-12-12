<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <strong>中文</strong></p>
> 本译本与 `README.md`（英文正典）同步，基线日期 2026-12-12。

# vidi-kernels — VIDI 链的挖矿数学内核

`vidi-kernels` 只回答一个问题，而且对所有人给出同一个答案：**一个单位的 VIDI 挖矿
实际计算了什么？** 生态中的其他一切——矿工、节点的验证器、独立审计者——都从本仓库
承载的定义派生。

## 1. 用大白话讲这个想法

VIDI 是一条公平发射的币，其工作量证明是**真实的 AI 推理**：一个挖矿单元在 GPU 上
运行一次真实的 int8 语言模型前向传播，而一次命中，就是一次 digest 落在网络难度目标
之下的前向传播。

这个设计只有在其计算**位精确**时才保持*公平*：同样的输入必须在每个矿工的 GPU 上、
验证者的 CPU 上、审计者的重实现上产生相同的位——精确到最后一位。普通的浮点 GPU
数学无法承诺这一点（两块 GPU 可能对同一个和给出不同的舍入）。所以这里的共识路径是
**纯整数**：权重是 int8，激活是带逐张量动态步长的 int16，累加以 int32 分块运行并
冲刷到 int64，attention 分数是 int64，超越函数来自整数查找表——这些表在**构建期
烧死**，每次启动用 sha256 指纹校验——不匹配就拒绝启动，而不是猜。

本仓库是这条语义真值的唯一来源，自包含：指纹门线（`tables::verify_tables`，
`fx_tables` sha16 `c4ca085b62e6de28`）、冻结的 Python oracle（`tools/repro/`；冻结原本的 digest
`a413eb14ae7e6a51` 是导出前文本的出处凭证，随附的导出文件由 `tools/repro/SHA256SUMS` 逐字节钉死）、钉死整数原语的 KAT 向量，以及 `tools/repro/report.json`
里的对账回执。

## 2. 一个挖矿单元是怎么算出来的

```
区块种子 ──► pow2-pcg64（PCG64 + SeedSequence，整数移植）
                   │
                   ▼
        提示词 tokens（由种子确定性派生）
                   │
                   ▼
   int8 前向传播穿过模型层                          ◄── 三种实现
   (embed → [norm → GEMM → rope → attention →        之一：
    softmax → GEMM → residual] × N 层 →              CPU 参考 /
    final norm → lm head)                            WGSL 参考 /
                   │                                 CUDA 后端
                   ▼
        int64 logits ──► 采样 + digest
                   │
                   ▼
        digest ≤ 难度目标 ？── 命中 : 未命中
```

每一条箭头都是带文档化舍入的整数算术。验证者取同一个种子，走同样的箭头，必须重现
每一个中间位——逐层 tape（一条 sha256 链）与最终 logits 逐字节比对。

## 3. 四种实现，一个答案

同一个前向传播存在四份，而且它们被**刻意保持完全一致**：

| 实现 | 角色 | 为什么存在 |
|---|---|---|
| `tools/repro/`（Python oracle） | 冻结的地面真值 | 原始 spec 链，冻结为裁判；也用公开权重重生成全部测试向量 |
| `crates/vidi-kernels-ref/`（Rust CPU） | 可移植参考 | 完全不用 GPU 就能验证数学（`cargo test`） |
| `crates/kernels-wgsl/`（WGSL/wgpu，Vulkan） | GPU 参考实现 | 在众多厂商的硬件上运行真实计算；GPU 主张的裁判 |
| `crates/kernels-cuda/`（NVIDIA） | 性能挖矿后端 | 矿工在 NVIDIA 硬件上实际运行的东西，张量核快速路径 |

「三方位对账」是常设纪律：oracle ↔ WGSL ↔ CUDA 必须在同样输入上位对位一致，回执在
`tools/repro/report.json`。漂移的后端是 bug，不是优化。WGSL 仍是参考实现与回退；
CUDA 获准为 NVIDIA 硬件上的性能后端（2026-11-17）。

## 4. 矿工从哪里来

生产矿工**不是针对本仓库手写的**：一个生成器（`vidi-mine` 仓库里的
`tools/gen_mine_8b_net.py`）从本仓库冻结的挖矿判定环加一段网络段尾部，机械组装出
`mine_8b_net`。本仓库保留内核库以及完整的 `mine_8b` / `decode` / `recon` 二进制
集合；节点、共识与钱包工具住在各自的 workspace。

## 5. 仓库布局

| 路径 | 内容 |
|---|---|
| `crates/pow2-pcg64/` | 位精确的 numpy PCG64 + SeedSequence Rust 移植（创世提示词种子派生路径）；纯整数，KAT 验证（`POW2_KAT`，110 例） |
| `crates/vidi-kernels-ref/` | **P0：CPU 参考实现（Rust）** — 对冻结 oracle 语义的 1:1 移植（digest 钉在 `tools/repro/`）；`tests/conformance.rs` 对公开 8B 重生成路径逐位对账，并且在生成的包缺失时打印确切的缺失文件与公开重生成命令，而不是 panic（tied 参考包上 **PASS 2026-11-11**） |
| `crates/kernels-wgsl/` | **P1：WGSL/wgpu 原型（Vulkan）→ 已定型的生产栈** — **端到端 PASS：tape 28/28 位精确 + logits 逐字节一致，1s（CPU 参考 76.5s）**；`P1_TRACE=1` 阶段追踪；`P1_PROFILE=1` 逐 kernel 设备时钟性能剖析；**gemm2 生产优化默认启用（2026-11-12，A/B 7.7×，位精确 PASS；`P1_GEMM2=0` 回退到 v1 对比基线）** |
| `crates/wgpu-probe/` | P1 前置探测：RTX 4090 适配器能力（Vulkan：SHADER_F64+INT64 ✓；Dx12/OpenGL 排除——无 int64） |
| `crates/kernels-cuda/` | **CUDA 性能后端（NVIDIA GPU；2026-11-17 解冻）** — WGSL 仍是参考实现与回退；CUDA 是 NVIDIA 硬件上的性能挖矿后端，只走整数/张量核路径，512 元素分块，溢出 fail-closed，与 oracle/WGSL 三方位对账，toolkit 版本按发布钉死。起源记录：端到端 PASS 2026-11-11 — tape 28/28 位精确 + logits 逐字节一致，1.07s（4090，sm_89 cubin）；`P2_TRACE=1` 阶段追踪；环境要求见 `crates/kernels-cuda/build.rs` 头注释（nvcc ≥12.8 + vcvars，FFI raw-dylib 直连 nvcuda.dll） |
| `vectors/p0-06b/ids.i64.bin` | 每个包共用的提示词 id 锚（384 tokens，3 KB）；0.6B 包本体已从公开树退役，因此公开一致性锚是 `vectors/p0-8b/` |
| `vectors/p0-8b/` | **公开一致性锚（8B untied）** — 用 `tools/repro/gen_vectors_8b.py` 从公开 `Qwen/Qwen3-8B-Base` 权重重生成（权重 ~33 GB，包合计 ~42 GB，不入库）；`cargo test --release -p vidi-kernels-ref` 对其逐位对账 |
| `vectors/p0-8b-n388/` | 8B 级向量，`n=388` 矿工形态变体（权重与 `p0-8b` 相同；仅向量集参数不同） — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B 一致性向量（untied 路径，2026-11-12）** — 由 `gen_vectors_14b.py` 生成（safetensors bf16→f32 无损拓宽）；**oracle↔Rust tape 40/40 + logits 逐字节 PASS**（`p14b_route1` 示例；~74.3GB，不入库） |
| `tools/repro/` | **可复现包（冻结 Python 链的公开导出）** — oracle + 4 个向量生成器 + 常量表 + `report.json`（实测 W1/W2 证据工件）+ `SHA256SUMS`；从公开 HF 权重重生成向量并做位精确对账 |

## 6. 快速上手

**验证数学（不需要 GPU）** — 重生成公开 8B 包，然后跑一致性门线：

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

通过判据：逐张量逐字节一致的权重包 + 逐层 x_i tape（sha256[:16] 链）位精确 +
int64 logits 逐字节一致。资源提示：材料落盘之后，对账会加载整个 ~33 GB f32 blob，并且构建它的 f64 拓宽副本——内存峰值约在 ~100 GB，请在有这么多空闲内存的机器上运行。如果材料缺失，测试会确切打印缺哪个文件以及公开重生成命令，
而不是 panic；如果包目录存在但不完整，它会大声失败（残缺的包绝不许通过）。完整
环境变量与分步说明，包括一个免模型的挖矿形态复现，在 `tools/repro/README.md`。

**检查 GPU 后端（离线，无网络）** — CUDA crate 自带几个小的 fail-closed 检查
二进制：

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` 本身在每次加载时运行一个启动 KAT（tape 锚 + logits digest），无论
环境选择哪种模式——损坏的包或表无法静默通过。

**挖矿** — 矿工在 `vidi-mine` 仓库里从本仓库的冻结判定环组装；矿池配置见该仓库。
在 NVIDIA 硬件上 CUDA 后端就是挖矿路径；层流式模式（`VRAM_LAYER_STREAM=1`，可选
`VRAM_LOGITS_I32=1` 与 `VRAM_LAYER_HOST=pread`）把挖矿工作集压到几 GiB 显存
（实测：生产包上 stream+pread 每进程 2,576 MiB），每单元时间的代价温和；默认常驻
模式需要 ~10.4 GiB。

**靠追踪学习** — `P0_TRACE=1`（CPU）、`P1_TRACE=1` / `P2_TRACE=1`（WGSL/CUDA
阶段追踪）打印逐阶段 sha256[:16]，可以跨实现比对；`P1_PROFILE=1` / `P3_PROFILE=1`
报告逐 kernel 设备时间。

## 7. 关键不变量（动手前必读）

1. **纯整数共识计算。** fp/f64 只出现在文档化的量化与重缩放边界上，由 oracle 镜像、
   由锚钉死——绝不出现在层内算术里。
2. **烧死的表 + 指纹 fail-closed。** 非线性算子读整数表；`verify_tables` 在每个
   入口面重新推导表指纹，不匹配即拒绝启动。
3. **结构性溢出 = 拒绝；数值域饱和 = clamp**（计数并上报）。溢出绝不静默降级。
4. **位精确否则即坏。** 任何后端与 oracle 差一位就是坏的，无论它多快。

## 8. 实测结果

**P0 状态（2026-11-11 深夜）：PASS** — 197 张量 + gains 逐字节一致 / 28 层 tape
位精确 / logits 逐字节一致（release 76.5s）。CPU 参考是 `tools/repro/` 冻结
oracle 的 1:1 移植（出货的导出文件由 `tools/repro/SHA256SUMS` 钉住；`a413eb14ae7e6a51` 是冻结的导出前原件的出处摘要）。调试辅助：`P0_TRACE=1` 打印第 0 层
的逐阶段 sha256[:16]（可与同一 oracle 的 oracle 侧阶段追踪对比）。

**P2 状态（2026-11-11 深夜）：PASS** — `cargo run --release -p kernels-cuda`
（Windows 主机：nvcc ≥12.8 + vcvars64；4090 跑 sm_89 cubin）。tape 28/28 位精确 /
logits 逐字节一致（1.07s）；`P2_TRACE=1` 打印 L0/L10 阶段哈希（与 P1 锚同一张表）。

**P3 状态（2026-11-11 深夜）：PASS（两块 GPU 上收口）** — 4090（Ada/sm_89）持续
153 tok/s（150W 功耗墙）对 5070（Blackwell/sm_120）持续 150 tok/s（无墙），Δ1.7%；
端到端 + 锚在两侧一致（Linux GPU 主机：nvcc 12.9 免 sudo 组装）。build.rs 现已
跨平台（`#[cfg]` 拆分 spawn_nvcc；Linux 直接 spawn nvcc 并链接 stubs）。C6 四步
全部收口，且**内核栈绑定是终局：WGSL、纯 Rust wgpu**（本 crate 冻结为三方位交叉锚
的交叉核对验证器；2026-11-17 被取代——CUDA 现为 WGSL 旁边获准的 NVIDIA 性能后端，
WGSL 仍是参考实现与回退）。**P3_PROFILE 性能剖析（交叉核对器的验收工具）**：
`P3_BENCH=1 P3_PROFILE=1` 显示 gemm 占据设备时间的主体并带一个小的发射气泡
（发射瓶颈已排除；纯计算瓶颈）；跨运行的电源状态方差覆盖一个很宽的 tok/s 区间。
**WGSL 生产优化 = 只优化 GEMM。** Route-1 实测工件：
`cargo run --release -p vidi-kernels-ref --example route1_bench`（尾部重放曲线逐点
对比位精确；引擎入口 `replay_tail`/`forward_snapshots`，由一致性回归门线把守）。

**gemm2 生产优化（2026-11-12，首个 W2 目标）：PASS 位精确 + A/B 7.7×** — 默认
启用；`P1_GEMM2=0` 回退到 v1 对比基线（v1 语义路径未动）。设计：① 权重按 k-major
打包为 4×i8（32× 扇区放大 + 4× 字节放大归零；上传 ÷4）；② i32 乘累加留在契约域内，
i64 窗口冲刷（mode 0：全部 512 块保持 i32、零溢出 = spec §4.1 块边界证明；mode 3：
WIN=8 + amax 门，域内开窗 / i64 出域，并集 = §4.2 全域零语义边界；modes 1/2：i64
激活保持 i64 乘积）；③ rb-major / t-minor 网格映射（lm 权重词跨 t 获得 L2 复用）。
同会话 A/B（设备时钟）：gemm 7.7×，全管线 kernel_sum 4.0×。

**第二个目标（2026-11-12）：norm2/softmax2/q16amax2 + scores i32 窗口，全部位精确
PASS** — norm 25× / softmax 14× / q16amax 19×；scores 窗口只赚了 −7%（乘法不是
瓶颈；分散的 q/k 读取占主导 → 下一个目标：分块重写）。按 `report.json`，剖析槽位
打满轮次的逐轮绝对耗时作废；比值仍然有效。

**gemm2 v3 深挖（2026-11-12）：每 lane 4 输出 + 免计数器展开窗口，位精确 PASS** —
m0 2.17×，lm 3.10×（WIN=8 逐乘积计数器确认为 lm 的罪魁）；i64 路径（m1/m2）把乘积
保持在 i64。

**全域数字（剖析槽位修复后）：v1 1947 ms → 82 ms = 23.7×**（gemm 合计
1826→63ms = 29×）。⚠ 更正：旧 `PROF_SLOTS=1024` 恰好等于 512 次发射并静默丢弃了
尾部（含 lm）——更早的数字是被前缀截断的和；比值仍然成立，绝对值以全域数字为准。
**优化阶段收尾件**：`scores2`（共享内存里的 16×16 tile + 4 路 ILP，27.4→4.48ms）+
`gemm2i`（modes 1/2 的专用入口：i64 4-out 变体曾推高 gemm2 的整 kernel 寄存器压力
并把 lm 拖入 +40% 回归；测量中抓到，拆分入口隔离之 → lm 14.44ms；HD==128 硬契约
回退 v1）。Shader 钉扎是机械的：`tests/shader_pins.rs` 按文件钉住 COMMON/SHADERS 字面量（`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`），每个 recon 二进制钉住宿主文件的完整 sha16（`PINNED_MAINRS_FP`）——
改了 shader 或宿主而未在同一次提交里重新钉扎，启动即失败。剩余热点：wsum 与 m0（k 维
暂存）。

### C6 硬数据（WGSL/wgpu 0.20 · Vulkan/4090，实测于 2026-11-11）

> 栈说明（2026-12-03）：主机栈此后随 wgpu-30 主机 API 迁移转到 wgpu/naga
> **30.0.2**；下方数字是 0.20 时代的实测值，已发布 shader 仍遵循同一 bit-field
> 层，并在 wgpu 30 上重新验证位精确。

1. **naga 0.20 时代：f64 乘法位精确，f64 加法丢精度** — `v=(w8·s)·GAIN` 与 CPU
   位模式逐位一致；魔数舍入 `(m+2^52)-2^52` 在 GPU 上出错（-52.88→-52）。
   **结论：WGSL 内部的 f64 语义不得依赖加法**。
2. **修复 = u64 bit-field 分解 + round-half-even**（IEEE-double 位操作，纯整数，
   零 f64 加法依赖，跨后端可移植）——已在 P1 端到端证实。
3. **naga 内置的 f64→f32 转换是截断**（正确舍入的 `cvt_f64_f32` 必须用 bit-field
   实现）；**Vulkan FDiv 容差约 2.5ulp**（f32 除法需要 `div_f32` bit-field 实现：
   有效数的 i64 整数除法 + guard/sticky round-half-even + 双分支指数）。
4. **naga 整数陷阱**：i64 `%` 对负操作数处理错误（余数要用截断除法构造）；u64
   除法/乘法不可信（非负域里用 i64）；移位位数 ≥ 位宽会回绕（rne 需要位宽守卫）。
5. naga 0.20 时代语法陷阱（记录于 naga 0.20；已发布 shader 仍遵循）：无 `enable`
   指令；无 64 位字面量（u64 常量组装为 `u64(0x80000000u)<<32`）；u64 移位位数
   必须是 u32；uniform 地址空间拒绝 f64（用 storage）；内置 min/max 不做抽象字面量
   转换。
6. 后端矩阵：Vulkan=INT64+F64+TIMESTAMP ✓；Dx12=无 INT64/F64；OpenGL=storage
   buffer 上限 16。

### C6 交叉核对：CUDA 一侧（nvcc 13.4 · 4090，实测于 2026-11-11）

1. 在 `--fmad=false` 加默认项 `--prec-div=true --ftz=false` 下，CUDA 浮点遵循
   IEEE 754：`rint()` 是 round-half-even，f32 除法与 f64→f32 转换正确舍入——
   **上述六条 naga 陷阱没有一条需要 bit-field 仿真**；WGSL 一侧的 rne/div/cvt
   bit-field 四件套在 CUDA 一侧归零，设备代码可以直接用原生算术并保持位精确
   （两条路线之间的核心成本差距）。
2. 四个工程陷阱（细节见 spec-hash 注册表 P2 节）：① `cmd /C` 需要 `raw_arg`
   （`args()` 里的引号转义会静默失败）；② CUDA 13.x `cuda.lib` 不带 `__imp_cu*`
   （shim 库）→ FFI 用 `kind="raw-dylib"` 直连 nvcuda.dll；③ `-cubin` 禁止多个
   `-gencode` 旗标 → 每个架构一个 cubin，主机按算力 fail-closed 选择；④ nvcc 以
   代码页 936 读 .cu 文件，末字节为 0x5C 的 UTF-8 注释会吞掉换行 → **`.cu` 源码
   必须是纯 ASCII**。
3. 本地 build.rs 是 Windows 分支（vcvars/raw_arg）；Linux 主机构建路径随 P3 发布。

## 9. 语义陷阱速查（实现者必读；细节见 spec §3/§4.2）

1. q16 动态步长除法实际运行在 **fp32**（`round_f32(f32(t)/f32(step))`）——不是
   f64；
2. GAIN 消去表：down_proj **不除** / o_proj 一次 `/GAIN` / lm 一次 `/GAIN`；
3. `round` 永远是 half-to-even（f64/f32 各有独立的魔数实现，见 `quant.rs`）；
4. freqs / sqrt_hd 在构建期烧进向量 manifest；运行时零 pow 依赖；
5. 结构性溢出（块边界）= 拒绝；数值域饱和 = clamp（计数并上报）。

## 许可证

Apache-2.0 — 见 [`LICENSE`](LICENSE)。

**如果你使用这段代码**，Apache-2.0 允许你使用、修改并再分发它——包括闭源与商业
产品——而不必发布你自己的改动。作为回报，请保持署名可见：随代码附带
[`LICENSE`](LICENSE)，保留源文件中的版权/SPDX 声明，保留 `NOTICE` 内容，并标注你
改过的文件。你不必在产品 UI 或营销中致谢 VIDI；该义务附着于被分发的代码本身。你
不得把 VIDI 名称或标志当作你的产品是官方产品来使用。
