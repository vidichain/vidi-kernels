<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <strong>한국어</strong> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> 이 번역은 `README.md`(영어 정본)와 동기화되어 있으며, 기준일은 2026-12-12입니다.

# vidi-kernels — VIDI 체인의 채굴 수학 커널

`vidi-kernels`는 단 하나의 질문에 답하며, 모두에게 똑같은 방식으로 답합니다:
**VIDI 채굴 1단위는 실제로 무엇을 계산하는가?** 에코시스템의 나머지 전부 — 마이너,
노드의 검증자, 독립 감사자 — 는 이 저장소에 살아있는 정의에서 파생됩니다.

## 1. 쉬운 말로 풀어 쓴 아이디어

VIDI는 공정 발행 코인이며 그 작업 증명은 **실제 AI 추론**입니다: 채굴 1단위가 GPU에서
실제 int8 언어 모델 포워드 패스를 실행하고, 히트란 digest가 네트워크 난이도 타깃 아래에
도착하는 포워드 패스입니다.

이 설계가 *공정*하게 유지되려면 계산이 **비트 정확**이어야 합니다: 같은 입력은 모든
마이너의 GPU에서도, 검증자의 CPU에서도, 감사자의 재구현에서도 마지막 비트까지 같은
비트를 만들어야 합니다. 평범한 부동소수점 GPU 연산은 이를 약속할 수 없습니다(두 GPU가
같은 합을 다르게 반올림할 수 있음). 그래서 여기서의 컨센서스 경로는 **정수 전용**입니다:
가중치는 int8, 활성화는 텐서별 동적 스케일을 갖는 int16, 누산은 int32 블록으로 실행되어
int64로 플러시되고, attention 점수는 int64이며, 초월 함수는 정수 룩업 테이블에서
옵니다 — 이 테이블들은 **빌드 시점에 구워지고**, 매 시작 때 sha256 핑거프린트로
검증됩니다 — 불일치면 추측하는 대신 시작을 거부합니다.

이 저장소는 그 의미론적 진실의 단일 원천이며 자기완결적입니다: 핑거프린트 게이트
(`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), 동결된 Python
오라클(`tools/repro/`. 동결 원본의 digest `a413eb14ae7e6a51`는 익스포트 이전 텍스트의 출처 증거이며, 출하되는 익스포트 파일들은 `tools/repro/SHA256SUMS`에 의해 바이트 단위로 고정됩니다), 정수 프리미티브를 고정하는 KAT
벡터, 그리고 `tools/repro/report.json`의 대조 영수증.

## 2. 채굴 1단위는 어떻게 계산되는가

```
블록 시드 ──► pow2-pcg64(PCG64 + SeedSequence, 정수 이식)
                   │
                   ▼
        프롬프트 토큰(시드로부터 결정론적으로 도출)
                   │
                   ▼
   int8 포워드 패스가 모델 레이어를 통과          ◄── 셋 중 하나의
   (embed → [norm → GEMM → rope → attention →       구현:
    softmax → GEMM → residual] × N 레이어 →         CPU 레퍼런스 /
    final norm → lm head)                           WGSL 레퍼런스 /
                   │                                CUDA 백엔드
                   ▼
        int64 logits ──► 샘플링 + digest
                   │
                   ▼
        digest ≤ 난이도 타깃 ?── 히트 : 노히트
```

모든 화살표는 문서화된 반올림을 갖는 정수 연산입니다. 검증자는 같은 시드를 받아 같은
화살표를 따라가며 모든 중간 비트를 재현해야 합니다 — 레이어별 테이프(sha256 체인)와
최종 로짓이 바이트 단위로 비교됩니다.

## 3. 네 가지 구현, 하나의 답

같은 포워드 패스가 네 번 존재하며, **의도적으로 동일**하게 유지됩니다:

| 구현 | 역할 | 존재하는 이유 |
|---|---|---|
| `tools/repro/`(Python 오라클) | 동결된 그라운드 트루스 | 원래 spec 체인, 심판으로 동결. 공개 가중치에서 모든 테스트 벡터도 재생성 |
| `crates/vidi-kernels-ref/`(Rust CPU) | 이식 가능한 레퍼런스 | GPU를 전혀 쓰지 않고 수학을 검증(`cargo test`) |
| `crates/kernels-wgsl/`(WGSL/wgpu, Vulkan) | GPU 레퍼런스 구현 | 여러 벤더의 하드웨어에서 실제 연산을 실행. GPU 주장의 심판 |
| `crates/kernels-cuda/`(NVIDIA) | 성능 채굴 백엔드 | 마이너가 NVIDIA 하드웨어에서 실제로 실행하는 것, 텐서코어 고속 경로 |

"3방향 대조"는 상시 규율입니다: oracle ↔ WGSL ↔ CUDA는 같은 입력에서 비트 단위로
일치해야 하고, 영수증은 `tools/repro/report.json`에 있습니다. 어긋난 백엔드는 버그이지
최적화가 아닙니다. WGSL은 레퍼런스 구현이자 폴백으로 남고, CUDA가 NVIDIA 하드웨어의
성능 백엔드로 공인되었습니다(2026-11-17).

## 4. 마이너는 어디서 오는가

프로덕션 마이너는 **이 저장소를 향해 손으로 쓰이지 않았습니다**: 제너레이터
(`vidi-mine` 저장소의 `tools/gen_mine_8b_net.py`)가 이 저장소의 동결된 채굴 판정
루프에 네트워크 구간 꼬리를 더해 `mine_8b_net`을 기계적으로 조립합니다. 이 저장소는
커널 라이브러리와 `mine_8b` / `decode` / `recon` 바이너리 전체를 보관하고, 노드·
컨센서스·지갑 도구는 각자의 워크스페이스에 있습니다.

## 5. 저장소 구성

| 경로 | 내용 |
|---|---|
| `crates/pow2-pcg64/` | numpy PCG64 + SeedSequence의 비트 정확 Rust 이식(제네시스 프롬프트 시드 도출 경로). 정수 전용, KAT 검증(`POW2_KAT`, 110케이스) |
| `crates/vidi-kernels-ref/` | **P0: CPU 레퍼런스 구현(Rust)** — 동결된 오라클의 의미론에 대한 1:1 이식(digest 핀: `tools/repro/`). `tests/conformance.rs`가 공개 8B 재생성 경로를 비트 단위로 대조하며, 생성 팩이 없을 때는 패닉 대신 누락된 파일의 정확한 이름과 공개 재생성 명령을 출력합니다(tied 레퍼런스 팩에서 **PASS 2026-11-11**) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu 프로토타입(Vulkan) → 확정된 프로덕션 스택** — **엔드투엔드 PASS: 테이프 28/28 비트 정확 + 로짓 바이트 단위 동일, 1s(CPU 레퍼런스 76.5s)**. `P1_TRACE=1` 스테이지 추적. `P1_PROFILE=1` 커널별 디바이스 클록 프로파일링. **gemm2 프로덕션 최적화 기본 활성화(2026-11-12, A/B 7.7×, 비트 정확 PASS. `P1_GEMM2=0`이면 v1 비교 베이스라인으로 폴백)** |
| `crates/wgpu-probe/` | P1 사전 프로브: RTX 4090 어댑터 역량(Vulkan: SHADER_F64+INT64 ✓. Dx12/OpenGL 제외 — int64 없음) |
| `crates/kernels-cuda/` | **CUDA 성능 백엔드(NVIDIA GPU. 2026-11-17 동결 해제)** — WGSL은 레퍼런스 구현이자 폴백으로 남습니다. CUDA는 NVIDIA 하드웨어의 성능 채굴 백엔드로, 정수/텐서코어 경로만, 512 요소 청킹, 오버플로는 fail-closed, 오라클/WGSL과의 3방향 대조, toolkit 버전은 릴리스별 고정. 기원 기록: 엔드투엔드 PASS 2026-11-11 — 테이프 28/28 비트 정확 + 로짓 바이트 단위 동일, 1.07s(4090, sm_89 cubin). `P2_TRACE=1` 스테이지 추적. 환경 요건은 `crates/kernels-cuda/build.rs` 머리 주석(nvcc ≥12.8 + vcvars, FFI raw-dylib로 nvcuda.dll 직결) |
| `vectors/p0-06b/ids.i64.bin` | 모든 팩이 공유하는 프롬프트 ID 앵커(384 토큰, 3 KB). 0.6B 팩 자체는 공개 트리에서 은퇴했으므로 공개 컨포먼스 앵커는 `vectors/p0-8b/`입니다 |
| `vectors/p0-8b/` | **공개 컨포먼스 앵커(8B untied)** — `tools/repro/gen_vectors_8b.py`로 공개 `Qwen/Qwen3-8B-Base` 가중치에서 재생성(~33 GB의 가중치, 팩 총계 ~42 GB, 미커밋). `cargo test --release -p vidi-kernels-ref`가 비트 단위로 대조합니다 |
| `vectors/p0-8b-n388/` | 8B급 벡터, `n=388` 마이너 형태 변형(가중치는 `p0-8b`와 동일. 벡터 집합 매개변수만 다름) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B 컨포먼스 벡터(untied 경로, 2026-11-12)** — `gen_vectors_14b.py`가 생성(safetensors bf16→f32 무손실 확폭). **오라클↔Rust 테이프 40/40 + 로짓 바이트 수준 PASS**(`p14b_route1` 예제. ~74.3GB, 미커밋) |
| `tools/repro/` | **재현성 번들(동결 Python 체인의 공개 익스포트)** — 오라클 + 벡터 제너레이터 4개 + 상수 테이블 + `report.json`(실측 W1/W2 증거 아티팩트) + `SHA256SUMS`. 공개 HF 가중치에서 벡터를 재생성하고 비트 단위로 대조합니다 |

## 6. 퀵스타트

**수학 검증(GPU 불필요)** — 공개 8B 팩을 재생성한 뒤 컨포먼스 게이트를 실행합니다:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

통과 기준: 텐서별 바이트 단위 동일 가중치 팩 + 레이어별 x_i 테이프(sha256[:16]
체인) 비트 정확 + int64 로짓 바이트 단위 동일. 리소스 주의: 자재가 디스크에 올라온 뒤 대조는 ~33 GB 전체 f32 blob을 적재하고 그 f64 확폭 사본까지 구축합니다 — 메모리는 ~100 GB 부근에서 피크에 달하므로 그만큼의 여유 RAM을 갖춘 머신에서 실행하십시오. 자재가 없으면 테스트는 패닉 대신 어떤
파일이 누락되었는지와 공개 재생성 명령을 정확히 출력합니다. 팩 디렉터리가 존재해도
불완전하면 큰 소리로 실패합니다(부분 팩은 결코 통과해서는 안 됩니다). 전체 환경
변수와 단계별 안내(모델 없는 채굴 형태 재현 포함)는 `tools/repro/README.md`에
있습니다.

**GPU 백엔드 확인(오프라인, 네트워크 없음)** — CUDA 크레이트에는 작은 fail-closed
검사 바이너리가 함께 실려 있습니다:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` 자체가 환경이 고른 모드와 무관하게 매 로드 때 기동 KAT(테이프 앵커 +
로짓 digest)를 실행합니다 — 손상된 팩이나 테이블은 조용히 통과할 수 없습니다.

**채굴** — 마이너는 `vidi-mine` 저장소에서 이 저장소의 동결된 판정 루프로 조립됩니다.
풀 설정은 그 저장소를 참조. NVIDIA 하드웨어에서 CUDA 백엔드가 채굴 경로입니다.
레이어 스트리밍 모드(`VRAM_LAYER_STREAM=1`, 선택적 `VRAM_LOGITS_I32=1`과
`VRAM_LAYER_HOST=pread`)는 채굴 작업 집합을 몇 GiB의 VRAM으로 낮춥니다(실측:
프로덕션 팩에서 stream+pread, 프로세스당 2,576 MiB). 단위 시간당 비용은 온건합니다.
기본 상주 모드는 ~10.4 GiB가 필요합니다.

**추적으로 배우기** — `P0_TRACE=1`(CPU), `P1_TRACE=1` / `P2_TRACE=1`(WGSL/CUDA
스테이지 추적)은 구현 간 비교 가능한 스테이지별 sha256[:16]을 출력합니다.
`P1_PROFILE=1` / `P3_PROFILE=1`은 커널별 디바이스 시간을 보고합니다.

## 7. 핵심 불변 조건(무엇이든 만지기 전에 읽을 것)

1. **정수 전용 컨센서스 계산.** fp/f64는 문서화된 양자화·재스케일 경계에만 나타나며,
   오라클이 미러링하고 앵커가 고정합니다 — 레이어 연산 안에는 결코 나타나지 않습니다.
2. **구워진 테이블 + 핑거프린트 fail-closed.** 비선형 연산자는 정수 테이블을 읽습니다.
   `verify_tables`는 모든 진입 면에서 테이블 핑거프린트를 재유도하고, 불일치 시 시작을
   거부합니다.
3. **구조적 오버플로 = 거부. 값 범위 포화 = 클램프**(계수하여 보고). 오버플로가 조용히
   저하되는 일은 없습니다.
4. **비트 정확 아니면 죽음.** 오라클과 한 비트라도 어긋나는 백엔드는 아무리 빨라도 깨진
   것입니다.

## 8. 실측 결과

**P0 상태(2026-11-11 심야): PASS** — 197 텐서 + gains 바이트 단위 동일 / 28레이어
테이프 비트 정확 / 로짓 바이트 단위 동일(release 76.5s). CPU 레퍼런스는 `tools/repro/`
동결된 오라클의 1:1 이식(출하되는 익스포트 파일은 `tools/repro/SHA256SUMS`에 의해 고정되며, `a413eb14ae7e6a51`는 익스포트 전에 동결된 원본의 출처 digest임). 디버깅 보조: `P0_TRACE=1`은 레이어
0의 스테이지별 sha256[:16]을 출력합니다(동일 오라클의 오라클 측 스테이지 추적과
비교 가능).

**P2 상태(2026-11-11 심야): PASS** — `cargo run --release -p kernels-cuda`(Windows
호스트: nvcc ≥12.8 + vcvars64. 4090은 sm_89 cubin 실행). 테이프 28/28 비트 정확 /
로짓 바이트 단위 동일(1.07s). `P2_TRACE=1`은 L0/L10 스테이지 해시를 출력합니다(P1
앵커와 같은 표).

**P3 상태(2026-11-11 심야): PASS(두 GPU에서 마무리)** — 4090(Ada/sm_89) 지속
153 tok/s(150W 전력 벽) 대 5070(Blackwell/sm_120) 지속 150 tok/s(벽 없음), Δ1.7%.
엔드투엔드 + 앵커는 양측 동일(Linux GPU 호스트: nvcc 12.9가 sudo 없이 조립).
build.rs는 이제 크로스 플랫폼입니다(`#[cfg]`로 spawn_nvcc 분할. Linux는 nvcc를 직접
spawn하고 stubs를 링크). C6 네 단계는 모두 마무리되었고, **커널 스택 결합은 최종:
WGSL, 순수 Rust wgpu**(이 크레이트는 3방향 교차 앵커의 교차 검증자로 동결.
2026-11-17 대체 — CUDA가 WGSL 곁의 공인 NVIDIA 성능 백엔드가 되었고 WGSL은
레퍼런스 구현이자 폴백으로 남음). **P3_PROFILE 프로파일링(교차 검증자의 인수 도구)**:
`P3_BENCH=1 P3_PROFILE=1`은 gemm이 디바이스 시간을 지배하며 작은 런치 버블이 있음을
보여줍니다(런치 병목은 배제. 순수 연산 병목). 실행 간 전원 상태 분산은 넓은 tok/s
대역에 걸쳐 있습니다. **WGSL 프로덕션 최적화 = GEMM만 최적화.** Route-1 실측
아티팩트: `cargo run --release -p vidi-kernels-ref --example route1_bench`(테일
리플레이 곡선을 포인트별로 비트 정확 비교. 엔진 진입점
`replay_tail`/`forward_snapshots`, 컨포먼스 회귀 게이트가 지킴).

**gemm2 프로덕션 최적화(2026-11-12, 첫 W2 타깃): PASS 비트 정확 + A/B 7.7×** — 기본
활성화. `P1_GEMM2=0`이면 v1 비교 베이스라인으로 폴백(v1 의미론 경로는 무변경).
설계: ① 가중치를 k-major로 4×i8 패킹(32배 섹터 증폭 + 4배 바이트 증폭 제로화.
업로드 ÷4). ② i32 곱셈-누산을 계약 도메인 안에 두고 i64 윈도우 플러시(mode 0: 전체
512 블록을 i32로 유지, 오버플로 제로 = spec §4.1 블록 경계 증명. mode 3: WIN=8 +
amax 게이트, 도메인 내 윈도우 / 도메인 밖 i64, 그 합집합 = §4.2 전 도메인 제로
의미론 경계. modes 1/2: i64 활성화는 곱을 i64로 유지). ③ rb-major / t-minor 그리드
매핑(lm 가중치 워드가 t에 걸쳐 L2 재사용을 얻음). 동일 세션 A/B(디바이스 클록):
gemm 7.7×, 전체 파이프라인 kernel_sum 4.0×.

**두 번째 타깃(2026-11-12): norm2/softmax2/q16amax2 + scores i32 윈도우, 전부 비트
정확 PASS** — norm 25× / softmax 14× / q16amax 19×. scores 윈도우의 이득은 −7%에
그침(곱셈은 병목이 아님. 산재하는 q/k 읽기가 지배 → 다음 타깃: 타일링 재작성).
프로파일링 슬롯이 포화된 라운드의 라운드별 절대 시간은 `report.json` 기준 무효.
비율은 여전히 유효.

**gemm2 v3 심층(2026-11-12): 레인당 4출력 + 카운터 없는 전개 윈도우, 비트 정확
PASS** — m0 2.17×, lm 3.10×(WIN=8 곱별 카운터가 lm의 원흉으로 확인). i64
경로(m1/m2)는 곱을 i64로 유지합니다.

**전 범위 수치(프로파일링 슬롯 수정 후): v1 1947 ms → 82 ms = 23.7×**(gemm 합계
1826→63ms = 29×). ⚠ 정정: 옛 `PROF_SLOTS=1024`는 우연히 512 디스패치와 같아
테일(lm 포함)을 조용히 버렸습니다 — 이전 수치는 접두사 절단 합계였습니다. 비율은
여전히 성립하고, 절대값은 전 범위 수치를 따릅니다. **최적화 단계의 마무리 조각**:
`scores2`(공유 메모리의 16×16 타일 + 4방향 ILP, 27.4→4.48ms) + `gemm2i`(modes 1/2
전용 진입점: i64 4-out 변형이 gemm2의 커널 전체 레지스터 압력을 높여 lm을 +40% 회귀로
밀어넣었음. 측정에서 포착, 진입점을 분리해 고립 → lm 14.44ms. HD==128 하드 계약은
v1로 폴백). 셰이더 핀 고정은 기계적입니다: `tests/shader_pins.rs`가 COMMON/SHADERS 리터럴을 파일별로 고정하고
(`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), 모든 recon 바이너리는 호스트 파일의 전체 sha16을 고정합니다(`PINNED_MAINRS_FP`). 같은 커밋에서의 재고정 없는 셰이더 편집이나 호스트 편집은 시작 시 실패합니다. 잔여 핫스팟:
wsum과 m0(k 차원 스테이징).

### C6 실측 하드 데이터(WGSL/wgpu 0.20 · Vulkan/4090, 2026-11-11 실측)

> 스택 주(2026-12-03): 호스트 스택은 이후 wgpu-30 호스트 API 마이그레이션을 거쳐
> wgpu/naga **30.0.2**로 이전했습니다. 아래 수치는 0.20 시대의 실측값이며, 출하된
> 셰이더는 동일한 bit-field 계층을 그대로 따르고 wgpu 30에서 비트 정확 재검증을
> 마쳤습니다.

1. **naga 0.20 시대: f64 곱셈은 비트 정확, f64 덧셈은 정밀도를 잃음** —
   `v=(w8·s)·GAIN`은 CPU의 비트 패턴과 비트 단위로 일치합니다. 매직 넘버 반올림
   `(m+2^52)-2^52`은 GPU에서 깨집니다(-52.88→-52). **결론: WGSL 내부의 f64
   의미론은 덧셈에 의존해서는 안 됩니다**.
2. **수정 = round-half-even을 갖춘 u64 비트필드 분해**(IEEE-double 비트 조작, 순수
   정수, f64 덧셈 의존 제로, 백엔드 간 이식 가능) — P1에서 엔드투엔드로 입증.
3. **naga 내장 f64→f32 변환은 절사**합니다(올바르게 반올림하는 `cvt_f64_f32`는
   비트필드 구현이어야 함). **Vulkan FDiv 허용오차 약 2.5ulp**(f32 나눗셈에는
   `div_f32` 비트필드 구현 필요: 가수의 i64 정수 나눗셈 + guard/sticky
   round-half-even + 두 갈래 지수).
4. **naga 정수 함정**: i64 `%`는 음수 피연산자를 잘못 처리합니다(나머지는 절사
   나눗셈으로 구축). u64 나눗셈/곱셈은 신뢰할 수 없습니다(비음 영역에서는 i64 사용).
   시프트 수가 비트 폭 이상이면 되감깁니다(rne에는 폭 가드 필요).
5. naga 0.20 시대 구문 함정(naga 0.20 기준 기록. 출하 셰이더도 따름): `enable`
   디렉티브 없음. 64비트 리터럴 없음(u64 상수는 `u64(0x80000000u)<<32`로 조립).
   u64 시프트 수는 u32 필수. uniform 주소 공간은 f64 거부(storage 사용). 내장
   min/max는 추상 리터럴 변환을 하지 않음.
6. 백엔드 행렬: Vulkan=INT64+F64+TIMESTAMP ✓. Dx12=INT64/F64 없음.
   OpenGL=storage buffer 상한 16.

### C6 교차 검증: CUDA 측(nvcc 13.4 · 4090, 2026-11-11 실측)

1. `--fmad=false`에 기본값 `--prec-div=true --ftz=false`를 더하면 CUDA 부동소수점은
   IEEE 754를 따릅니다: `rint()`은 round-half-even이고 f32 나눗셈과 f64→f32 변환은
   올바르게 반올림합니다 — **위의 여섯 naga 함정 중 어느 것도 비트필드 에뮬레이션이
   필요 없습니다**. WGSL 측 rne/div/cvt 비트필드 사중주는 CUDA 측에서 제로로
   떨어지며, 디바이스 코드는 네이티브 산술을 직접 쓰고도 비트 정확을 유지할 수
   있습니다(두 경로의 핵심 비용 격차).
2. 공학적 함정 네 가지(상세는 spec-hash 레지스트리 P2 절): ① `cmd /C`에는 `raw_arg`
   필요(`args()`의 따옴표 이스케이프는 조용히 실패함). ② CUDA 13.x `cuda.lib`에는
   `__imp_cu*`가 없음(shim 라이브러리) → FFI는 `kind="raw-dylib"`으로 nvcuda.dll
   직결. ③ `-cubin`은 복수의 `-gencode` 플래그를 금지 → 아키텍처당 cubin 하나,
   호스트가 compute capability로 fail-closed 선택. ④ nvcc는 .cu 파일을 코드페이지
   936으로 읽고, 마지막 바이트가 0x5C인 UTF-8 주석은 개행을 삼킴 → **`.cu` 소스는
   순수 ASCII여야 함**.
3. 로컬 build.rs는 Windows 분기(vcvars/raw_arg). Linux 호스트 빌드 경로는 P3에서
   함께 출하되었습니다.

## 9. 의미론 함정 빠른 참조(구현자 필독. 상세는 spec §3/§4.2)

1. q16 동적 스텝 나눗셈은 실제로 **fp32**에서 돕니다
   (`round_f32(f32(t)/f32(step))`) — f64가 아님.
2. GAIN 상쇄 표: down_proj **나눗셈 없음** / o_proj는 `/GAIN` 한 번 / lm은
   `/GAIN` 한 번.
3. `round`는 언제나 half-to-even(f64/f32 각각 별도의 매직 넘버 구현, `quant.rs`
   참조).
4. freqs / sqrt_hd는 빌드 시점에 벡터 매니페스트에 구워집니다. 런타임 pow 의존 제로.
5. 구조적 오버플로(블록 경계) = 거부. 값 범위 포화 = 클램프(계수하여 보고).

## 라이선스

Apache-2.0 — [`LICENSE`](LICENSE) 참조.

**이 코드를 사용한다면**, Apache-2.0은 사용·수정·재배포를 허용합니다 — 클로즈드
소스 및 상용 제품 포함 — 자신의 변경을 공개하지 않고도. 그 대가로 귀속을 보이는
상태로 유지하십시오: 코드에 [`LICENSE`](LICENSE)를 함께 실고, 소스 파일의
저작권/SPDX 표기를 유지하며, `NOTICE` 내용을 유지하고, 수정한 파일을 표시합니다.
제품 UI나 마케팅에서 VIDI를 크레딧할 필요는 없습니다. 의무는 배포되는 코드 자체에
붙습니다. 자신의 제품이 공식인 것처럼 VIDI 이름이나 로고를 사용할 수는 없습니다.
