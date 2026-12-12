<p><strong>English</strong> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>

# vidi-kernels — the mining-math kernels of the VIDI chain

`vidi-kernels` answers exactly one question, and answers it for everyone the
same way: **what does one unit of VIDI mining actually compute?** Everything
else in the ecosystem — the miner, the node's verifier, the independent
auditor — derives from the definition that lives in this repository.

## 1. Core concept

VIDI is a fair-launch coin whose proof-of-work is **real AI inference**: a
mining unit runs an actual int8 language-model forward pass on a GPU, and a
hit is a forward pass whose digest lands under the network difficulty target.

That design only stays *fair* if the computation is **bit-exact**: the same
inputs must produce the same bits on every miner's GPU, on the verifier's
CPU, and on an auditor's re-implementation — down to the last bit. Ordinary
floating-point GPU math cannot promise that (two GPUs may round the same sum
differently). So the consensus path here is **integer-only**: weights are
int8, activations are int16 with a per-tensor dynamic scale, accumulation
runs in int32 blocks flushed to int64, attention scores are int64, and the
transcendental functions come from integer lookup tables that are **burned at
build time** and verified by a sha256 fingerprint at every startup — a
mismatch refuses to start rather than guessing.

This repository is the single source of that semantic truth, self-contained:
the fingerprint gate (`tables::verify_tables`, `fx_tables` sha16
`c4ca085b62e6de28`), the frozen Python oracle (`tools/repro/`; the
frozen-original digest `a413eb14ae7e6a51` is provenance of the pre-export
text, and the shipped export files are pinned byte-for-byte by
`tools/repro/SHA256SUMS`), the KAT vectors that pin the integer primitives,
and the reconciliation receipts in `tools/repro/report.json`.

## 2. How one mining unit is computed

```
block seed ──► pow2-pcg64 (PCG64 + SeedSequence, integer port)
                   │
                   ▼
        prompt tokens (deterministic from the seed)
                   │
                   ▼
   int8 forward pass through the model layers      ◄── one of three
   (embed → [norm → GEMM → rope → attention →        implementations:
    softmax → GEMM → residual] × N layers →          CPU reference /
    final norm → lm head)                            WGSL reference /
                   │                                 CUDA backend
                   ▼
        int64 logits ──► sample + digest
                   │
                   ▼
        digest ≤ difficulty target ? ── hit : no-hit
```

Every arrow is integer arithmetic with documented rounding. A verifier takes
the same seed, walks the same arrows, and must reproduce every intermediate
bit — the per-layer tape (a sha256 chain) and the final logits are compared
byte-for-byte.

## 3. Four implementations, one answer

The same forward pass exists four times, and they are kept **identical on
purpose**:

| implementation | role | why it exists |
|---|---|---|
| `tools/repro/` (Python oracle) | frozen ground truth | the original spec chain, frozen as the referee; also regenerates all test vectors from public weights |
| `crates/vidi-kernels-ref/` (Rust CPU) | portable reference | verifies the math with no GPU at all (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | GPU reference implementation | runs the real compute on many vendors; the referee for GPU claims |
| `crates/kernels-cuda/` (NVIDIA) | performance mining backend | what miners actually run on NVIDIA hardware, tensor-core fast paths |

"Three-way reconciliation" is the standing discipline: oracle ↔ WGSL ↔ CUDA
must agree bit-for-bit on the same inputs, and the receipts live in
`tools/repro/report.json`. A backend that drifts is a bug, not an
optimization. WGSL remains the reference implementation and the fallback;
CUDA is sanctioned as the performance backend on NVIDIA hardware
(2026-11-17).

## 4. Where the miner comes from

The production miner is **not hand-written against this repo**: a generator
(`tools/gen_mine_8b_net.py` in the `vidi-mine` repository) mechanically
assembles `mine_8b_net` from this repo's frozen mining judge loop plus a
network-segment tail. This repository keeps the kernel libraries and the
full set of `mine_8b` / `decode` / `recon` binaries; node, consensus and
wallet tooling live in their own workspace.

## 5. Repository layout

| path | contents |
|---|---|
| `crates/pow2-pcg64/` | bit-exact Rust port of numpy PCG64 + SeedSequence (the genesis prompt-seed derivation path); integer-only, KAT-verified (`POW2_KAT`, 110 cases) |
| `crates/vidi-kernels-ref/` | **P0: CPU reference implementation (Rust)** — a 1:1 port of the frozen oracle's semantics (digest pins: `tools/repro/`); `tests/conformance.rs` reconciles the public 8B regeneration path bit-by-bit and, when the generated pack is absent, prints the exact missing file plus the public regeneration command instead of panicking (**PASS 2026-11-11** on the tied reference pack) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu prototype (Vulkan) → finalized production stack** — **end-to-end PASS: tape 28/28 bit-exact + logits byte-identical, 1s (CPU reference 76.5s)**; `P1_TRACE=1` stage tracing; `P1_PROFILE=1` per-kernel device-clock profiling; **gemm2 production optimization enabled by default (2026-11-12, A/B 7.7×, bit-exact PASS; `P1_GEMM2=0` falls back to the v1 comparison baseline)** |
| `crates/wgpu-probe/` | P1 prerequisite probe: RTX 4090 adapter capabilities (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL excluded — no int64) |
| `crates/kernels-cuda/` | **CUDA performance backend (NVIDIA GPUs; 2026-11-17 unfreeze)** — WGSL stays the reference implementation and fallback; CUDA is the performance mining backend on NVIDIA hardware, integer/tensor-core paths only, 512-element chunking, overflow fail-closed, three-way reconciliation against the oracle/WGSL, toolkit version pinned per release. Origin record: end-to-end PASS 2026-11-11 — tape 28/28 bit-exact + logits byte-identical, 1.07s (4090, sm_89 cubin); `P2_TRACE=1` stage tracing; environment requirements in the `crates/kernels-cuda/build.rs` header comment (nvcc ≥12.8 + vcvars, FFI raw-dylib straight to nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | shared prompt-id anchor (384 tokens, 3 KB) used by every pack; the 0.6B pack itself is retired from the public tree, so the public conformance anchor is `vectors/p0-8b/` |
| `vectors/p0-8b/` | **public conformance anchor (8B untied)** — regenerate with `tools/repro/gen_vectors_8b.py` from public `Qwen/Qwen3-8B-Base` weights (~33 GB of weights, ~42 GB pack total, not committed); `cargo test --release -p vidi-kernels-ref` reconciles it bit-by-bit |
| `vectors/p0-8b-n388/` | 8B-class vectors, `n=388` miner-shape variant (same weights as `p0-8b`; only the vector-set parameters differ) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B conformance vectors (untied path, 2026-11-12)** — generated by `gen_vectors_14b.py` (safetensors bf16→f32 lossless widening); **oracle↔Rust tape 40/40 + logits byte-level PASS** (`p14b_route1` example; ~74.3GB, not committed) |
| `vectors/p14-i4/` | int4-pack vectors for the 14B@int4 route — manifest + `SHA256SUMS` + PROVENANCE |
| `vectors/pow2-pcg64/` | the PCG64 KAT pack (110 cases, `kat.txt` + summary + PROVENANCE) |
| `vectors/tnet-prims/`, `vectors/u4-mining/` | chain-primitive and mining-fixture KAT packs — `tnet-core` (the node) consumes these via `include_str!`, so the node source tree does not build without them |
| `models/` | where public HF weights go for regeneration (`VIDI_MODEL_8B`, see `tools/repro/README.md`); the weights themselves are never committed |
| `tools/repro/` | **Reproducibility bundle (public export of the frozen Python chain)** — oracle + 4 vector generators + constant tables + `report.json` (the measured W1/W2 evidence artifact) + `SHA256SUMS`; regenerate vectors from public HF weights and reconcile bit-exact |

## 6. Quick start

**Verify the math (no GPU needed)** — regenerate the public 8B pack, then run
the conformance gate:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Pass criteria: per-tensor byte-identical weight pack + per-layer x_i tape
(sha256[:16] chain) bit-exact + int64 logits byte-identical. Heads-up on
resources: once the material is on disk, the reconciliation loads the whole
~33 GB f32 blob AND builds its f64 widened copy — memory peaks around
~100 GB, so run it on a machine with that much free RAM. If material is
absent the test prints exactly which file is missing and the public
regeneration command instead of panicking; if the pack directory exists but
is incomplete it fails loudly (a partial pack must never pass). Full
env-var and step-by-step instructions, including a model-free mining-form
reproduction, are in `tools/repro/README.md`.

**Check a GPU backend (offline, no network)** — the CUDA crate ships small
fail-closed check binaries:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` itself runs a startup KAT (tape anchors + logits digest) on
every load, in whatever mode the environment selects — a corrupted pack or
table cannot pass silently.

**Mine** — the miner is assembled in the `vidi-mine` repository from this
repo's frozen judge loop; see that repository for pool setup. On NVIDIA
hardware the CUDA backend is the mining path; the layer-streaming mode
(`VRAM_LAYER_STREAM=1`, with optional `VRAM_LOGITS_I32=1` and
`VRAM_LAYER_HOST=pread`) brings the mining working set to a few GiB of VRAM (measured floor ≈2.6 GiB
per process, stream+pread, on the production pack) at a
modest per-unit time cost, while the default resident mode needs ~10.4 GiB.

**Learn by tracing** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(WGSL/CUDA stage tracing) print per-stage sha256[:16] values you can compare
across implementations; `P1_PROFILE=1` / `P3_PROFILE=1` report per-kernel
device time.

## 7. Key invariants (read before touching anything)

1. **Integer-only consensus compute.** fp/f64 appears only at documented
   quantization and rescale boundaries, mirrored by the oracle and pinned by
   anchors — never inside layer arithmetic.
2. **Burnt tables + fingerprint fail-closed.** The nonlinear operators read
   integer tables; `verify_tables` re-derives the table fingerprint at every
   entry face and refuses to start on mismatch.
3. **Structural overflow = reject; value-range saturation = clamp** (counted
   and reported). Overflow never silently degrades.
4. **Bit-exactness is non-negotiable.** A backend that diverges from the
   oracle by one bit is broken, whatever its speed.

## 8. Measured results

**P0 status (late night 2026-11-11): PASS** — 197 tensors + gains
byte-identical / 28-layer tape bit-exact / logits byte-identical (76.5s
release). The CPU reference is a 1:1 port of the frozen oracle at
`tools/repro/` (the shipped export file is pinned by `tools/repro/SHA256SUMS`;
`a413eb14ae7e6a51` is the provenance digest of the frozen pre-export
original). Debugging aid: `P0_TRACE=1`
prints per-stage sha256[:16] for layer 0 (compare with the oracle-side stage
trace from the same oracle).

**P2 status (late night 2026-11-11): PASS** — `cargo run --release -p
kernels-cuda` (Windows host: nvcc ≥12.8 + vcvars64; the 4090 runs an sm_89
cubin). tape 28/28 bit-exact / logits byte-identical (1.07s); `P2_TRACE=1`
prints L0/L10 stage hashes (same table as the P1 anchors).

**P3 status (late night 2026-11-11): PASS (closed out on both GPUs)** — 4090
(Ada/sm_89) sustained 153 tok/s (150W power wall) vs 5070 (Blackwell/sm_120)
sustained 150 tok/s (no wall), Δ1.7%; end-to-end + anchors identical on both
sides (the Linux GPU host: nvcc 12.9 assembled without sudo). build.rs is now
cross-platform (`#[cfg]`-split spawn_nvcc; Linux spawns nvcc directly and
links the stubs). All four C6 steps are closed, and **the kernel stack
binding is final: WGSL, pure Rust wgpu** (this crate is frozen as the
cross-check verifier of the three-way cross-anchor; superseded 2026-11-17 —
CUDA is now the sanctioned NVIDIA performance backend beside WGSL, which
remains the reference implementation and fallback). **P3_PROFILE profiling
(the cross-checker's acceptance tool)**: `P3_BENCH=1 P3_PROFILE=1` shows gemm
dominating device time with a small launch bubble (launch-bound ruled out; a
pure compute bottleneck); cross-run power-state variance spans a wide tok/s
band. **The WGSL production optimization = optimize GEMM only.** Route-1
measured artifact: `cargo run --release -p vidi-kernels-ref --example
route1_bench` (tail-replay curve compared point-by-point bit-exactly; engine
entry points `replay_tail`/`forward_snapshots`, gated by the conformance
regression).

**gemm2 production optimization (2026-11-12, first W2 target): PASS
bit-exact + A/B 7.7×** — enabled by default; `P1_GEMM2=0` falls back to the
v1 comparison baseline (the v1 semantic path is untouched). Design: ①
weights packed k-major as 4×i8 (32× sector amplification + the 4× byte
amplification zeroed out; uploads ÷4); ② i32 multiply-accumulate inside the
contract domain with i64 window flush (mode 0: all 512 blocks stay i32 with
zero overflow = spec §4.1 block-boundary proof; mode 3: WIN=8 + amax gate,
windowed in-domain / i64 out-of-domain, the union = §4.2 full-domain
zero-semantic-boundary; modes 1/2: i64 activations keep i64 products); ③
rb-major / t-minor grid mapping (lm weight words get L2 reuse across t).
Same-session A/B (device clock): gemm 7.7×, full-pipeline kernel_sum 4.0×.

**Second target (2026-11-12): norm2/softmax2/q16amax2 + scores i32 window,
all bit-exact PASS** — norm 25× / softmax 14× / q16amax 19×; the scores
window gained only −7% (multiplication is not the bottleneck; scattered q/k
reads dominate → next target: a tiled rewrite). Per-round absolute timings
from the profiling-slot-saturated rounds are void per `report.json`; the
ratios remain valid.

**gemm2 v3 deep-dive (2026-11-12): 4 outputs/lane + counter-free unrolled
window, bit-exact PASS** — m0 2.17×, lm 3.10× (the WIN=8 per-product counter
confirmed as the lm culprit); the i64 paths (m1/m2) keep their products in
i64.

**Full-scope figure (after the profiling-slot fix): v1 1947 ms → 82 ms =
23.7×** (gemm total 1826→63ms = 29×). ⚠ Correction: the old `PROF_SLOTS=1024`
happened to equal 512 dispatches and silently dropped the tail (including
lm) — earlier figures were prefix-truncated sums; the ratios still hold,
absolute values follow the full-scope figure. **Optimization-stage closing
pieces**: `scores2` (16×16 tiles in shared memory + 4-way ILP, 27.4→4.48ms) +
`gemm2i` (dedicated entry for modes 1/2: the i64 4-out variant had raised
gemm2's whole-kernel register pressure and pushed lm into a +40% regression;
caught in measurement, the entries were split to isolate it → lm 14.44ms;
HD==128 hard contract falls back to v1). Shader pinning is mechanical:
`tests/shader_pins.rs` pins the COMMON/SHADERS literals per file
(`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), and every
recon binary pins the host file's full sha16 (`PINNED_MAINRS_FP`) — a
shader or host edit without a same-commit re-pin fails at startup. Remaining
hot spots: wsum and m0 (k-dim staging).

### C6 hard data (WGSL/wgpu 0.20 · Vulkan/4090, measured 2026-11-11)

> Stack note (2026-12-03): the host stack has since migrated to wgpu/naga
> **30.0.2** after the wgpu-30 host-API migration; the figures below are the
> 0.20-era measurements and the shipped shaders still follow the same
> bit-field layer, re-validated bit-exact on wgpu 30.

1. **naga 0.20-era: f64 multiplication is bit-exact, f64 addition loses
   precision** — `v=(w8·s)·GAIN` matches the CPU bit patterns bit-for-bit;
   the magic-number rounding `(m+2^52)-2^52` breaks on the GPU
   (-52.88→-52). **Conclusion: f64 semantics inside WGSL must not rely on
   addition**.
2. The **fix = u64 bit-field decomposition with round-half-even**
   (IEEE-double bit manipulation, pure integer, zero dependence on f64
   addition, portable across backends) — proven end-to-end in P1.
3. **naga's built-in f64→f32 conversion truncates** (the correctly rounded
   `cvt_f64_f32` must be a bit-field implementation); **Vulkan FDiv
   tolerance ~2.5ulp** (f32 division needs the `div_f32` bit-field
   implementation: i64 integer division of the significands + guard/sticky
   round-half-even + two-branch exponent).
4. **naga integer pitfalls**: i64 `%` mis-handles negative operands (build
   the remainder from truncating division); u64 division/multiplication is
   untrustworthy (use i64 in the non-negative domain); shift counts ≥ the
   bit width wrap around (rne needs a width guard).
5. naga 0.20-era syntax pitfalls (recorded under naga 0.20; the shipped
   shaders still follow them): no `enable` directive; no 64-bit literals
   (u64 constants are assembled as `u64(0x80000000u)<<32`); u64 shift counts
   must be u32; the uniform address space rejects f64 (use storage); builtin
   min/max does no abstract-literal conversion.
6. Backend matrix: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=no INT64/F64;
   OpenGL=storage buffer capped at 16.

### C6 cross-check: the CUDA side (nvcc 13.4 · 4090, measured 2026-11-11)

1. With `--fmad=false` plus the defaults `--prec-div=true --ftz=false`, CUDA
   floating point follows IEEE 754: `rint()` is round-half-even, and f32
   division and f64→f32 conversion round correctly — **none of the six naga
   pitfalls above needs bit-field emulation**; the WGSL-side
   rne/div/cvt bit-field quartet drops to zero on the CUDA side, and device
   code can use native arithmetic directly and stay bit-exact (the core cost
   gap between the two routes).
2. Four engineering pitfalls (details in the spec-hash registry, P2
   section): ① `cmd /C` needs `raw_arg` (the quote escaping in `args()`
   fails silently); ② CUDA 13.x `cuda.lib` carries no `__imp_cu*` (shim
   library) → FFI uses `kind="raw-dylib"` straight to nvcuda.dll; ③ `-cubin`
   forbids multiple `-gencode` flags → one cubin per architecture, the host
   selects by compute capability fail-closed; ④ nvcc reads .cu files as
   codepage 936, and a UTF-8 comment whose last byte is 0x5C swallows the
   newline → **`.cu` sources must be pure ASCII**.
3. The local build.rs is the Windows branch (vcvars/raw_arg); the Linux host
   build path shipped with P3.

## 9. Semantic-trap quick reference (must-read for implementers; details in spec §3/§4.2)

1. The q16 dynamic-step division actually runs in **fp32**
   (`round_f32(f32(t)/f32(step))`) — not f64;
2. GAIN cancellation table: down_proj **no division** / o_proj a single
   `/GAIN` / lm a single `/GAIN`;
3. `round` is always half-to-even (separate magic-number implementations for
   f64/f32, see `quant.rs`);
4. freqs / sqrt_hd are baked into the vector manifest at build time; zero
   pow dependency at runtime;
5. Structural overflow (block boundary) = reject; value-range saturation =
   clamp (counted and reported).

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
