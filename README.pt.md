<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <strong>Português</strong> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Tradução sincronizada com `README.md` (cânone em inglês), em vigor em 2026-12-12.

# vidi-kernels — os kernels da matemática de mineração da cadeia VIDI

`vidi-kernels` responde a exatamente uma pergunta, e a responde para todos da mesma maneira: **o que uma unidade de mineração VIDI realmente calcula?** Todo o resto do ecossistema — o miner, o verificador do node, o auditor independente — deriva da definição que vive neste repositório.

## 1. Conceito central

VIDI é uma moeda de lançamento justo cuja prova de trabalho é **inferência de IA real**: uma unidade de mineração executa um forward pass int8 real de um modelo de linguagem em uma GPU, e um acerto é um forward pass cujo digest cai abaixo do alvo de dificuldade da rede.

Esse design só permanece *justo* se o cálculo for **bit a bit**: as mesmas entradas precisam produzir os mesmos bits na GPU de cada miner, na CPU do verificador e em uma reimplementação de um auditor — até o último bit. A matemática comum de ponto flutuante em GPU não pode prometer isso (duas GPUs podem arredondar a mesma soma de forma diferente). Por isso o caminho de consenso aqui é **apenas inteiros**: os pesos são int8, as ativações int16 com escala dinâmica por tensor, o acúmulo roda em blocos int32 descarregados em int64, os scores de atenção são int64, e as funções transcendentes vêm de tabelas de lookup inteiras que são **assadas em tempo de build** e verificadas por uma impressão digital sha256 a cada inicialização — uma divergência se recusa a iniciar em vez de adivinhar.

Este repositório é a fonte única dessa verdade semântica, autossuficiente: o gate da impressão digital (`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), o oráculo Python congelado (`tools/repro/`; o digest do original congelado `a413eb14ae7e6a51` é a proveniência do texto anterior à exportação, e os arquivos de export distribuídos são fixados byte a byte pelo `tools/repro/SHA256SUMS`), os vetores KAT que cravam as primitivas de inteiros, e os recibos de reconciliação em `tools/repro/report.json`.

## 2. Como uma unidade de mineração é calculada

```
seed do bloco ──► pow2-pcg64 (PCG64 + SeedSequence, port inteiro)
                   │
                   ▼
        tokens do prompt (determinísticos a partir do seed)
                   │
                   ▼
   forward pass int8 pelos layers do modelo         ◄── uma de três
   (embed → [norm → GEMM → rope → attention →         implementações:
    softmax → GEMM → residual] × N layers →           referência CPU /
    final norm → lm head)                             referência WGSL /
                   │                                  backend CUDA
                   ▼
        logits int64 ──► amostragem + digest
                   │
                   ▼
        digest ≤ alvo de dificuldade ? ── acerto : sem acerto
```

Cada seta é aritmética de inteiros com arredondamento documentado. Um verificador pega o mesmo seed, percorre as mesmas setas e precisa reproduzir cada bit intermediário — a tape por layer (uma cadeia sha256) e os logits finais são comparados byte a byte.

## 3. Quatro implementações, uma resposta

O mesmo forward pass existe em quatro versões, e elas são mantidas **idênticas de propósito**:

| implementação | papel | por que existe |
|---|---|---|
| `tools/repro/` (oráculo Python) | verdade de referência congelada | a cadeia de spec original, congelada como árbitro; também regenera todos os vetores de teste a partir dos pesos públicos |
| `crates/vidi-kernels-ref/` (Rust CPU) | referência portável | verifica a matemática sem GPU nenhuma (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implementação de referência em GPU | roda o cálculo real em hardware de muitos fabricantes; o árbitro para claims de GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend de mineração de desempenho | o que os miners realmente rodam em hardware NVIDIA, caminhos rápidos de tensor-core |

A "reconciliação em três vias" é a disciplina permanente: oráculo ↔ WGSL ↔ CUDA precisam concordar bit a bit nas mesmas entradas, e os recibos vivem em `tools/repro/report.json`. Um backend que deriva é um bug, não uma otimização. WGSL permanece a implementação de referência e o fallback; CUDA é sancionado como backend de desempenho em hardware NVIDIA (2026-11-17).

## 4. De onde vem o miner

O miner de produção **não é escrito à mão contra este repositório**: um gerador (`tools/gen_mine_8b_net.py` no repositório `vidi-mine`) monta mecanicamente o `mine_8b_net` a partir do loop de julgamento de mineração congelado deste repositório mais uma cauda de segmentos de rede. Este repositório mantém as bibliotecas de kernels e o conjunto completo dos binários `mine_8b` / `decode` / `recon`; as ferramentas de node, consenso e wallet vivem no seu próprio workspace.

## 5. Estrutura do repositório

| caminho | conteúdos |
|---|---|
| `crates/pow2-pcg64/` | port Rust bit a bit de numpy PCG64 + SeedSequence (o caminho de derivação do seed do prompt do genesis); apenas inteiros, verificado por KAT (`POW2_KAT`, 110 casos) |
| `crates/vidi-kernels-ref/` | **P0: implementação de referência em CPU (Rust)** — um port 1:1 da semântica do oráculo congelado (digest que fixa: `tools/repro/`); `tests/conformance.rs` reconcilia bit a bit o caminho público de regeneração 8B e, quando o pack gerado está ausente, imprime exatamente o arquivo que falta mais o comando público de regeneração, em vez de entrar em panic (**PASS 2026-11-11** no pack de referência tied) |
| `crates/kernels-wgsl/` | **P1: protótipo WGSL/wgpu (Vulkan) → stack de produção finalizada** — **PASS de ponta a ponta: tape 28/28 bit a bit + logits idênticos byte a byte, 1s (referência CPU 76.5s)**; `P1_TRACE=1` rastreamento por estágio; `P1_PROFILE=1` profiling por kernel no clock do dispositivo; **otimização de produção gemm2 habilitada por padrão (2026-11-12, A/B 7.7×, PASS bit a bit; `P1_GEMM2=0` volta para a baseline de comparação v1)** |
| `crates/wgpu-probe/` | sonda de pré-requisito do P1: capacidades do adaptador RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL excluídos — sem int64) |
| `crates/kernels-cuda/` | **backend de desempenho CUDA (GPUs NVIDIA; descongelamento 2026-11-17)** — WGSL permanece a implementação de referência e o fallback; CUDA é o backend de mineração de desempenho em hardware NVIDIA, apenas caminhos de inteiros/tensor-core, chunking de 512 elementos, overflow fail-closed, reconciliação em três vias contra oráculo/WGSL, versão do toolkit cravada por release. Registro de origem: PASS de ponta a ponta 2026-11-11 — tape 28/28 bit a bit + logits idênticos byte a byte, 1.07s (4090, cubin sm_89); `P2_TRACE=1` rastreamento por estágio; requisitos de ambiente no comentário de cabeçalho de `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib direto para nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | âncora compartilhada de ids de prompt (384 tokens, 3 KB) usada por todo pack; o pack 0.6B em si foi aposentado da árvore pública, então a âncora de conformidade pública é `vectors/p0-8b/` |
| `vectors/p0-8b/` | **âncora de conformidade pública (8B untied)** — regenere com `tools/repro/gen_vectors_8b.py` a partir dos pesos públicos `Qwen/Qwen3-8B-Base` (~33 GB de pesos, ~42 GB de pack no total, não commitados); `cargo test --release -p vidi-kernels-ref` o reconcilia bit a bit |
| `vectors/p0-8b-n388/` | vetores da classe 8B, variante de forma de miner `n=388` (os mesmos pesos de `p0-8b`; só os parâmetros do conjunto de vetores diferem) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vetores de conformidade 14B (caminho untied, 2026-11-12)** — gerados por `gen_vectors_14b.py` (alargamento sem perda safetensors bf16→f32); **tape oráculo↔Rust 40/40 + logits idênticos a nível de byte: PASS** (exemplo `p14b_route1`; ~74.3GB, não commitados) |
| `tools/repro/` | **pacote de reprodutibilidade (export público da cadeia Python congelada)** — oráculo + 4 geradores de vetores + tabelas de constantes + `report.json` (o artefato de evidências medido W1/W2) + `SHA256SUMS`; regenere vetores a partir dos pesos HF públicos e reconcilie bit a bit |

## 6. Início rápido

**Verificar a matemática (sem GPU necessária)** — regenere o pack 8B público e depois execute o gate de conformidade:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Critérios de aprovação: pack de pesos idêntico byte a byte por tensor + tape x_i por layer (cadeia sha256[:16]) bit a bit + logits int64 idênticos byte a byte. Aviso sobre recursos: uma vez que o material está em disco, a reconciliação carrega o blob f32 completo de ~33 GB E constrói sua cópia alargada para f64 — a memória chega a um pico de cerca de ~100 GB, então rode em uma máquina com essa quantidade de RAM livre. Se o material estiver ausente, o teste imprime exatamente qual arquivo falta e o comando público de regeneração, em vez de entrar em panic; se o diretório do pack existe mas está incompleto, ele falha ruidosamente (um pack parcial jamais deve passar). As variáveis de ambiente completas e as instruções passo a passo, incluindo uma reprodução da forma de mineração sem modelo, estão em `tools/repro/README.md`.

**Conferir um backend de GPU (offline, sem rede)** — a crate CUDA traz pequenos binários de verificação fail-closed:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

O próprio `Forward::load` executa um KAT de inicialização (âncoras da tape + digest dos logits) a cada load, no modo que o ambiente selecionar — um pack ou tabela corrompidos não podem passar em silêncio.

**Minerar** — o miner é montado no repositório `vidi-mine` a partir do loop de julgamento congelado deste repositório; para o setup do pool veja aquele repositório. Em hardware NVIDIA o backend CUDA é o caminho de mineração; o modo de streaming por layer (`VRAM_LAYER_STREAM=1`, com os opcionais `VRAM_LOGITS_I32=1` e `VRAM_LAYER_HOST=pread`) traz o working set de mineração para poucos GiB de VRAM (medido: 2,576 MiB por processo, stream+pread, no pack de produção) a um custo de tempo modesto por unidade, enquanto o modo residente padrão precisa de ~10.4 GiB.

**Aprender rastreando** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (rastreamento por estágio WGSL/CUDA) imprimem valores sha256[:16] por estágio que dá para comparar entre implementações; `P1_PROFILE=1` / `P3_PROFILE=1` reportam o tempo de device por kernel.

## 7. Invariantes chave (leia antes de tocar em qualquer coisa)

1. **Cálculo de consenso apenas inteiros.** fp/f64 aparece só nas fronteiras documentadas de quantização e rescale, espelhado pelo oráculo e cravado por âncoras — nunca dentro da aritmética dos layers.
2. **Tabelas assadas + impressão digital fail-closed.** Os operadores não lineares leem tabelas de inteiros; `verify_tables` rederiva a impressão digital da tabela em cada face de entrada e se recusa a iniciar em caso de divergência.
3. **Overflow estrutural = rejeitar; saturação de faixa de valores = clamp** (contado e reportado). Overflow nunca se degrada em silêncio.
4. **A exatidão bit a bit não é negociável.** Qualquer backend que diverge do oráculo em um único bit está quebrado, não importa a velocidade.

## 8. Resultados medidos

**Status do P0 (madrugada de 2026-11-11): PASS** — 197 tensores + gains idênticos byte a byte / tape de 28 layers bit a bit / logits idênticos byte a byte (76.5s release). A referência CPU é um port 1:1 do oráculo congelado em `tools/repro/` (o arquivo de export distribuído é fixado pelo `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` é o digest de proveniência do original congelado anterior à exportação). Ajuda de depuração: `P0_TRACE=1` imprime os sha256[:16] por estágio do layer 0 (compare com o rastro de estágios do lado do oráculo, do mesmo oráculo).

**Status do P2 (madrugada de 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (host Windows: nvcc ≥12.8 + vcvars64; a 4090 roda um cubin sm_89). tape 28/28 bit a bit / logits idênticos byte a byte (1.07s); `P2_TRACE=1` imprime os hashes de estágio L0/L10 (a mesma tabela das âncoras do P1).

**Status do P3 (madrugada de 2026-11-11): PASS (encerrado nas duas GPUs)** — 4090 (Ada/sm_89) sustentada em 153 tok/s (parede de potência de 150W) contra 5070 (Blackwell/sm_120) sustentada em 150 tok/s (sem parede), Δ1.7%; ponta a ponta + âncoras idênticas dos dois lados (o host GPU Linux: nvcc 12.9 montado sem sudo). O build.rs agora é multiplataforma (spawn_nvcc dividido por `#[cfg]`; o Linux chama o nvcc diretamente e linka os stubs). Todos os quatro passos do C6 estão fechados, e **a ligação do stack de kernels é definitiva: WGSL, wgpu Rust puro** (esta crate fica congelada como verificador cruzado da ancoragem cruzada em três vias; superada em 2026-11-17 — o CUDA é agora o backend de desempenho NVIDIA sancionado ao lado de WGSL, que permanece a implementação de referência e o fallback). **Profiling do P3_PROFILE (a ferramenta de aceitação do verificador cruzado)**: `P3_BENCH=1 P3_PROFILE=1` mostra gemm dominando o tempo de device com uma pequena bolha de lançamento (hipótese de launch-bound descartada; um gargalo puramente de computação); a variação de estado de energia entre execuções cobre uma faixa ampla de tok/s. **A otimização de produção WGSL = otimizar só o GEMM.** Artefato medido da rota-1: `cargo run --release -p vidi-kernels-ref --example route1_bench` (curva de replay da cauda comparada ponto a ponto em modo bit a bit; pontos de entrada do engine `replay_tail`/`forward_snapshots`, guardados pela regressão de conformidade).

**Otimização de produção gemm2 (2026-11-12, primeiro alvo do W2): PASS bit a bit + A/B 7.7×** — habilitada por padrão; `P1_GEMM2=0` volta para a baseline de comparação v1 (o caminho semântico v1 fica intacto). Design: ① pesos empacotados k-major como 4×i8 (amplificação de setor de 32× + a amplificação de bytes de 4× zerada; uploads ÷4); ② multiply-accumulate i32 dentro do domínio do contrato com descarga de janela i64 (modo 0: todos os 512 blocos permanecem i32 com zero overflow = prova de fronteira de bloco §4.1 da spec; modo 3: WIN=8 + gate amax, na janela em-domínio / i64 fora-do-domínio, a união = §4.2 domínio completo zero fronteira semântica; modos 1/2: ativações i64 mantêm produtos i64); ③ mapeamento de grade rb-major / t-minor (as palavras de pesos do lm ganham reuso de L2 através de t). A/B na mesma sessão (clock de device): gemm 7.7×, kernel_sum da pipeline completa 4.0×.

**Segundo alvo (2026-11-12): norm2/softmax2/q16amax2 + janela scores i32, tudo PASS bit a bit** — norm 25× / softmax 14× / q16amax 19×; a janela scores ganhou só −7% (multiplicação não é o gargalo; leituras dispersas de q/k dominam → próximo alvo: uma reescrita em tiles). Os tempos absolutos por rodada das rodadas saturadas de slots de profiling são anulados conforme `report.json`; as razões permanecem válidas.

**Mergulho profundo do gemm2 v3 (2026-11-12): 4 outputs/lane + janela desenrolada sem contador, PASS bit a bit** — m0 2.17×, lm 3.10× (o contador por produto WIN=8 confirmado como o culpado do lm); os caminhos i64 (m1/m2) mantêm seus produtos em i64.

**Número de escopo completo (depois da correção dos slots de profiling): v1 1947 ms → 82 ms = 23.7×** (gemm total 1826→63ms = 29×). ⚠ Correção: o antigo `PROF_SLOTS=1024` por acaso era igual a 512 dispatches e descartava silenciosamente a cauda (incluindo lm) — os números anteriores eram somas truncadas no prefixo; as razões ainda valem, os valores absolutos seguem o número de escopo completo. **Peças de encerramento da fase de otimização**: `scores2` (tiles de 16×16 na memória compartilhada + ILP de 4 vias, 27.4→4.48ms) + `gemm2i` (entrada dedicada para os modos 1/2: a variante i64 de 4 outputs tinha elevado a pressão de registradores do kernel inteiro do gemm2 e empurrado o lm para uma regressão de +40%; pego na medição, as entradas foram divididas para isolá-la → lm 14.44ms; contrato rígido de HD==128 volta para v1). O pin dos shaders é mecânico: `tests/shader_pins.rs` crava os literais COMMON/SHADERS por arquivo (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), e cada binário recon crava o sha16 completo do arquivo host (`PINNED_MAINRS_FP`) — uma edição de shader ou de host sem um re-pin no mesmo commit falha na inicialização. Pontos quentes restantes: wsum e m0 (staging na dimensão k).

### Dados concretos do C6 (WGSL/wgpu 0.20 · Vulkan/4090, medidos em 2026-11-11)

> Nota sobre o stack (2026-12-03): o stack hospedeiro desde então migrou para wgpu/naga **30.0.2** depois da migração host-API wgpu-30; os números abaixo são as medições da era 0.20, e os shaders distribuídos ainda seguem a mesma camada de campos de bits, revalidada bit a bit no wgpu 30.

1. **Era naga 0.20: a multiplicação f64 é bit a bit, a adição f64 perde precisão** — `v=(w8·s)·GAIN` casa com os padrões de bits da CPU bit a bit; o arredondamento magic-number `(m+2^52)-2^52` quebra na GPU (-52.88→-52). **Conclusão: a semântica f64 dentro do WGSL não deve depender de adição**.
2. A **correção = decomposição em campos de bits u64 com round-half-even** (manipulação de bits IEEE-double, puramente inteira, zero dependência de adição f64, portável entre backends) — provada de ponta a ponta no P1.
3. **A conversão f64→f32 embutida do naga trunca** (o `cvt_f64_f32` corretamente arredondado precisa ser uma implementação em campos de bits); **tolerância de FDiv do Vulkan ~2.5ulp** (a divisão f32 precisa da implementação em campos de bits `div_f32`: divisão inteira i64 dos significandos + guard/sticky round-half-even + expoente de dois ramos).
4. **Armadilhas de inteiros do naga**: i64 `%` lida mal com operandos negativos (construa o resto a partir da divisão truncante); divisão/multiplicação u64 não são confiáveis (use i64 no domínio não negativo); contagens de shift ≥ a largura de bits dão wrap (rne precisa de uma guarda de largura).
5. Armadilhas de sintaxe da era naga 0.20 (registradas sob naga 0.20; os shaders distribuídos ainda as seguem): nenhuma diretiva `enable`; nenhum literal de 64 bits (constantes u64 são montadas como `u64(0x80000000u)<<32`); contagens de shift u64 precisam ser u32; o espaço de endereçamento uniform rejeita f64 (use storage); o min/max embutido não faz conversão de literal abstrato.
6. Matriz de backends: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=sem INT64/F64; OpenGL=storage buffer limitado a 16.

### Contraprova do C6: o lado CUDA (nvcc 13.4 · 4090, medido em 2026-11-11)

1. Com `--fmad=false` mais os padrões `--prec-div=true --ftz=false`, o ponto flutuante do CUDA segue IEEE 754: `rint()` é round-half-even, e a divisão f32 e a conversão f64→f32 arredondam corretamente — **nenhuma das seis armadilhas naga acima precisa de emulação em campos de bits**; o quarteto de campos de bits rne/div/cvt do lado WGSL cai a zero no lado CUDA, e o código de device pode usar aritmética nativa diretamente e continuar bit a bit (a lacuna central de custo entre as duas rotas).
2. Quatro armadilhas de engenharia (detalhes no registro de hashes da spec, seção P2): ① `cmd /C` precisa de `raw_arg` (o escape de aspas em `args()` falha silenciosamente); ② o `cuda.lib` do CUDA 13.x não traz `__imp_cu*` (biblioteca shim) → a FFI usa `kind="raw-dylib"` direto para nvcuda.dll; ③ `-cubin` proíbe múltiplas flags `-gencode` → um cubin por arquitetura, o host seleciona por compute capability fail-closed; ④ o nvcc lê arquivos .cu como codepage 936, e um comentário UTF-8 cujo último byte é 0x5C engole a quebra de linha → **os fontes `.cu` precisam ser ASCII puro**.
3. O build.rs local é o ramo Windows (vcvars/raw_arg); o caminho de build em host Linux foi entregue com o P3.

## 9. Referência rápida de armadilhas semânticas (leitura obrigatória para implementadores; detalhes na spec §3/§4.2)

1. A divisão de passo dinâmico do q16 na verdade roda em **fp32** (`round_f32(f32(t)/f32(step))`) — não f64;
2. Tabela de cancelamento de GAIN: down_proj **nenhuma divisão** / o_proj um único `/GAIN` / lm um único `/GAIN`;
3. `round` é sempre half-to-even (implementações magic-number separadas para f64/f32, veja `quant.rs`);
4. freqs / sqrt_hd são assados no manifest de vetores em tempo de build; zero dependência de pow em runtime;
5. Overflow estrutural (fronteira de bloco) = rejeitar; saturação de faixa de valores = clamp (contada e reportada).

## Licença

Apache-2.0 — veja [`LICENSE`](LICENSE).

**Se você usa este código**, o Apache-2.0 permite usar, modificar e redistribuir — inclusive em produtos closed-source e comerciais — sem publicar suas próprias alterações. Em troca, mantenha a atribuição visível: distribua a [`LICENSE`](LICENSE) junto com o código, mantenha os avisos de copyright/SPDX nos arquivos-fonte, mantenha o conteúdo de `NOTICE`, e marque os arquivos que você alterou. Você não precisa creditar a VIDI na interface do seu produto ou no marketing; a obrigação recai sobre o código distribuído. Você não pode usar o nome ou o logo VIDI como se o seu produto fosse oficial.
