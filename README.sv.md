<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <strong>Svenska</strong> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Översättning synkroniserad med `README.md` (engelsk kanon), status 2026-12-12.

# vidi-kernels — gruvdriftsmatematikens kärnor i VIDI-kedjan

`vidi-kernels` svarar på exakt en fråga — och ger alla samma svar:
**vad beräknar en enhet VIDI-gruvdrift egentligen?** Allt annat i
ekosystemet — minern, nodens verifierare, den oberoende granskaren —
härleds ur den definition som bor i det här repot.

## 1. Kärnbegreppet

VIDI är ett coin med rättvis lansering vars proof-of-work är **riktig
AI-inferens**: en gruvdriftsenhet kör ett verkligt int8-forward pass av en
språkmodell på en GPU, och en träff är ett forward pass vars digest landar
under nätverkets svårighetsmål.

Den designen förblir bara *rättvis* om beräkningen är **bit-exakt**: samma
indata måste ge samma bitar på varje miners GPU, på verifierarens CPU och i
en granskares återimplementation — ner till sista biten. Vanlig
flyttalsmatematik på GPU kan inte lova det (två GPU:er kan avrunda samma
summa olika). Därför är konsensusvägen här **heltalsren**: vikterna är
int8, aktiveringarna int16 med en per-tensor dynamisk skala, ackumuleringen
går i int32-block som spolas till int64, attention-poängen är int64, och de
transcendenta funktionerna kommer från heltalsuppslagstabeller som
**bränns in vid byggtiden** och verifieras mot ett sha256-fingeravtryck vid
varje upstart — en avvikelse vägrar starta i stället för att gissa.

Det här repot är den enda källan till den semantiska sanningen,
självbärande: fingeravtrycksspärren (`tables::verify_tables`, `fx_tables`
sha16 `c4ca085b62e6de28`), det frusna Python-oraklet (`tools/repro/`;
den frusna original-digesten `a413eb14ae7e6a51` är proveniens för texten
före exporten, och de levererade exportfilerna är naglade byte för byte
av `tools/repro/SHA256SUMS`), KAT-vektorerna som naglar fast
heltalsprimitiverna, och avstämningskvittona i `tools/repro/report.json`.

## 2. Hur en gruvdriftsenhet beräknas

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

Varje pil är heltalsaritmetik med dokumenterad avrundning. En verifierare
tar samma seed, går samma pilar och måste reproducera varje mellanliggande
bit — per-lager-tapen (en sha256-kedja) och de slutliga logitsen jämförs
byte för byte.

## 3. Fyra implementationer, ett svar

Samma forward pass finns i fyra exemplar, och de hålls **identiska med
vilje**:

| implementation | roll | varför den finns |
|---|---|---|
| `tools/repro/` (Python-orakel) | fryst referenssanning | den ursprungliga spec-kedjan, fryst som domare; regenererar också alla testvektorer från publika vikter |
| `crates/vidi-kernels-ref/` (Rust CPU) | portabel referens | verifierar matematiken helt utan GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | GPU-referensimplementation | kör den riktiga beräkningen på många leverantörer; domaren för GPU-påståenden |
| `crates/kernels-cuda/` (NVIDIA) | prestanda-backend för gruvdrift | det minern faktiskt kör på NVIDIA-hårdvara, tensor-core-snabbspår |

”Trevägsavstämning” är den stående disciplinen: orakel ↔ WGSL ↔ CUDA
måste överensstämma bit för bit på samma indata, och kvittona bor i
`tools/repro/report.json`. En backend som driver är en bugg, inte en
optimering. WGSL förblir referensimplementationen och reserven; CUDA är
sanktionerad som prestanda-backend på NVIDIA-hårdvara (2026-11-17).

## 4. Var minern kommer ifrån

Produktionsminern är **inte handskriven mot det här repot**: en generator
(`tools/gen_mine_8b_net.py` i `vidi-mine`-repot) monterar mekaniskt
`mine_8b_net` av det här repots frusna mining-bedömningsloop plus en
nätverkssegmentsvans. Det här repot håller kärnbiblioteken och hela
uppsättningen `mine_8b` / `decode` / `recon`-binärer; nod-, konsensus- och
plånboksverktyg bor i sina egna workspaces.

## 5. Repots layout

| sökväg | innehåll |
|---|---|
| `crates/pow2-pcg64/` | bit-exakt Rust-port av numpy PCG64 + SeedSequence (genesis härledningsvägen för prompt-seed); endast heltal, KAT-verifierad (`POW2_KAT`, 110 fall) |
| `crates/vidi-kernels-ref/` | **P0: CPU-referensimplementation (Rust)** — en 1:1-port av oraklets semantik (digest pins: `tools/repro/`); `tests/conformance.rs` stämmer av den publika 8B-regenereringsvägen bit för bit och, när det genererade paketet saknas, skriver ut exakt vilken fil som fattas plus det publika regenereringskommandot i stället för att panikera (**PASS 2026-11-11** på det tied referenspaketet) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu-prototyp (Vulkan) → färdig produktionsstack** — **end-to-end PASS: tape 28/28 bit-exakt + logits byte-identiska, 1s (CPU-referens 76.5s)**; `P1_TRACE=1` stegspårning; `P1_PROFILE=1` per-kernel-profilering på enhetsklockan; **gemm2-produktionsoptimering påslagen som default (2026-11-12, A/B 7.7×, bit-exakt PASS; `P1_GEMM2=0` faller tillbaka till v1-jämförelsebasen)** |
| `crates/wgpu-probe/` | P1-förutsättningsprob: RTX 4090-adapterförmågor (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL uteslutna — ingen int64) |
| `crates/kernels-cuda/` | **CUDA-prestanda-backend (NVIDIA-GPU:er; upptining 2026-11-17)** — WGSL förblir referensimplementationen och reserven; CUDA är prestanda-backenden för gruvdrift på NVIDIA-hårdvara, endast heltals-/tensor-core-vägar, 512-element-chunkning, spill fail-closed, trevägsavstämning mot oraklet/WGSL, toolkit-versionen låst per release. Ursprungskvitto: end-to-end PASS 2026-11-11 — tape 28/28 bit-exakt + logits byte-identiska, 1.07s (4090, sm_89-cubin); `P2_TRACE=1` stegspårning; miljökraven står i rubrikkommentaren i `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib rakt mot nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | gemensamt prompt-id-ankare (384 tokens, 3 KB) som alla paket använder; 0.6B-paketet i sig är pensionerat från det publika trädet, så det publika konformitetsankaret är `vectors/p0-8b/` |
| `vectors/p0-8b/` | **publikt konformitetsankare (8B untied)** — regenerera med `tools/repro/gen_vectors_8b.py` från publika `Qwen/Qwen3-8B-Base`-vikter (~33 GB vikter, ~42 GB paket totalt, inte committade); `cargo test --release -p vidi-kernels-ref` stämmer av den bit för bit |
| `vectors/p0-8b-n388/` | vektorer i 8B-klass, `n=388` miner-form-variant (samma vikter som `p0-8b`; bara vektoruppsättningens parametrar skiljer) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B-konformitetsvektorer (untied-vägen, 2026-11-12)** — genererade av `gen_vectors_14b.py` (safetensors bf16→f32 förlustfri breddning); **oracle↔Rust tape 40/40 + logits byte-nivå PASS** (`p14b_route1`-exempel; ~74.3GB, inte committade) |
| `tools/repro/` | **Reproducerbarhetspaket (publik export av den frusna Python-kedjan)** — orakel + 4 vektorgeneratorer + konstanttabeller + `report.json` (den uppmätta W1/W2-bevisartefakten) + `SHA256SUMS`; regenerera vektorer från publika HF-vikter och stäm av bit-exakt |

## 6. Snabbstart

**Verifiera matematiken (ingen GPU behövs)** — regenerera det publika
8B-paketet och kör sedan konformitetspärren:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Pass-kriterier: per-tensor byte-identiskt viktpaket + per-lager x_i-tape
(sha256[:16]-kedjan) bit-exakt + int64-logitsen byte-identiska. Obs om
resurser: när materialet väl ligger på disk laddar avstämningen hela
~33 GB-f32-blobben OCH bygger dess f64-breddade kopia — minnet toppar
runt ~100 GB, så kör det på en maskin med lika mycket ledigt RAM. Saknas
materialet skriver testet ut exakt vilken fil som fattas och det publika
regenereringskommandot i stället för att panikera; finns paketkatalogen men
är den ofullständig failar det högljutt (ett partiellt paket får aldrig
passera). Fullständiga env-var- och steg-för-steg-instruktioner, inklusive
en modellfri reproduktion i gruvformen, finns i `tools/repro/README.md`.

**Kolla en GPU-backend (offline, inget nätverk)** — CUDA-crate:n levererar
små fail-closed-kontrollbinärer:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` kör själv en upstarts-KAT (tape-ankare + logits-digest) vid
varje laddning, i vilket läge miljön än väljer — ett korrupt paket eller en
korrupt tabell kan inte passera tyst.

**Minera** — minern monteras i `vidi-mine`-repot av det här repots frusna
bedömningsloop; se det repot för pool-uppsättning. På NVIDIA-hårdvara är
CUDA-backenden gruvdriftsvägen; läget med lagerströmning
(`VRAM_LAYER_STREAM=1`, med valfria `VRAM_LOGITS_I32=1` och
`VRAM_LAYER_HOST=pread`) får gruvdriftens arbetsmängd ner till några GiB
VRAM (uppmätt: 2,576 MiB per process, stream+pread, på produktionspaketet)
till en blygsam tidskostnad per enhet, medan default-residentläget behöver
~10.4 GiB.

**Lär genom att spåra** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(WGSL/CUDA-stegspårning) skriver ut per-steg sha256[:16]-värden som du kan
jämföra över implementationerna; `P1_PROFILE=1` / `P3_PROFILE=1` rapporterar
per-kernel-enhetstid.

## 7. Nyckelinvarianter (läs innan du rör något)

1. **Heltalsren konsensusberäkning.** fp/f64 dyker bara upp vid
   dokumenterade kvantiserings- och omskalningsgränser, speglad av oraklet
   och naglad av ankare — aldrig inne i lageraritmetiken.
2. **Inbrända tabeller + fingeravtryck fail-closed.** De icke-linjära
   operatorerna läser heltalstabeller; `verify_tables` härleder
   tabellfingeravtrycket om igen vid varje ingångsyta och vägrar starta
   vid avvikelse.
3. **Strukturellt spill = avvisa; värdeområde-mättnad = clamp** (räknat
   och rapporterat). Spill degraderar aldrig tyst.
4. **Bitexakthet är inte förhandlingsbar.** En backend som avviker från oraklet med en bit
   är trasig, hur snabb den än är.

## 8. Uppmätta resultat

**P0-status (sen natt 2026-11-11): PASS** — 197 tensorer + gains
byte-identiska / 28-lager-tape bit-exakt / logits byte-identiska (76.5s
release). CPU-referensen är en 1:1-port av det frusna oraklet i
`tools/repro/` (den levererade exportfilen är naglad fast av
`tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` är proveniens-digesten för
det frusna originalet före exporten). Felsökningshjälp: `P0_TRACE=1`
skriver ut per-steg sha256[:16] för lager 0 (jämför med orakelsidans
stegspår från samma orakel).

**P2-status (sen natt 2026-11-11): PASS** — `cargo run --release -p
kernels-cuda` (Windows-värd: nvcc ≥12.8 + vcvars64; 4090:an kör en
sm_89-cubin). tape 28/28 bit-exakt / logits byte-identiska (1.07s);
`P2_TRACE=1` skriver ut L0/L10-steghashar (samma tabell som P1-ankarena).

**P3-status (sen natt 2026-11-11): PASS (avslutad på båda GPU:erna)** —
4090 (Ada/sm_89) höll 153 tok/s (150W-effektvägg) mot 5070
(Blackwell/sm_120) som höll 150 tok/s (ingen vägg), Δ1.7%; end-to-end +
ankare identiska på båda sidor (Linux-GPU-värden: nvcc 12.9 byggde utan
sudo). build.rs är nu plattformsoberoende (`#[cfg]`-delad spawn_nvcc;
Linux spawnar nvcc direkt och länkar stubbarna). Alla fyra C6-stegen är
stängda, och **kärnstack-bindningen är slutgiltig: WGSL, pure Rust wgpu**
(denna crate är frusen som korskontrollverifierare för trevägs-korsankaret;
ersatt 2026-11-17 — CUDA är nu den sanktionerade NVIDIA-prestanda-backend
bredvid WGSL, som förblir referensimplementationen och reserven).
**P3_PROFILE-profilering (korskontrollerns acceptansverktyg)**:
`P3_BENCH=1 P3_PROFILE=1` visar gemm som dominerar enhetstiden med en
liten startbubbla (launch-bound uteslutet; en ren beräkningsflaskhals);
variation i effektläge mellan körningar spänner över ett brett tok/s-band.
**WGSL-produktionsoptimeringen = optimera bara GEMM.** Route-1-uppmätt
artefakt: `cargo run --release -p vidi-kernels-ref --example route1_bench`
(svansreplay-kurvan jämförd punkt för punkt bit-exakt; motorns
ingångspunkter `replay_tail`/`forward_snapshots`, bevakade av
konformitetsregressionen).

**gemm2-produktionsoptimering (2026-11-12, första W2-målet): PASS
bit-exakt + A/B 7.7×** — påslagen som default; `P1_GEMM2=0` faller tillbaka
till v1-jämförelsebasen (v1-semantikvägen är orörd). Design:
① vikterna packade k-major som 4×i8 (32×-sektorförstärkning +
4×-byteförstärkningen nollställd; uppladdningar ÷4); ② i32
multiply-accumulate inne i kontraktsdomänen med i64-fönsterspolning
(mode 0: alla 512 block stannar i32 med noll spill = spec §4.1:s
blockgränsbevis; mode 3: WIN=8 + amax-grind, fönstrat inom domänen /
i64 utanför domänen, unionen = §4.2 hel-domän noll-semantisk-gräns;
mode 1/2: i64-aktiveringar behåller i64-produkter); ③ rb-major / t-minor
grid-mappning (lm-viktorden får L2-återanvändning över t). Samma-session
A/B (enhetsklockan): gemm 7.7×, full-pipeline kernel_sum 4.0×.

**Andra målet (2026-11-12): norm2/softmax2/q16amax2 + scores i32-fönster,
allt bit-exakt PASS** — norm 25× / softmax 14× / q16amax 19×;
scores-fönstret gav bara −7% (multiplikationen är inte flaskhalsen;
utspridda q/k-läsningar dominerar → nästa mål: en tilead omskrivning).
Per-runda absoluta tider från de profilering-slot-mättade rundorna är
ogiltiga enligt `report.json`; kvoterna gäller fortfarande.

**gemm2 v3-djupdykning (2026-11-12): 4 utdata/lane + räknarfri utrullat
fönster, bit-exakt PASS** — m0 2.17×, lm 3.10× (WIN=8-räknaren per produkt
bekräftad som lm-syndaren); i64-vägarna (m1/m2) behåller sina produkter i
i64.

**Helomfångssiffra (efter profilering-slot-fixen): v1 1947 ms → 82 ms =
23.7×** (gemm totalt 1826→63ms = 29×). ⚠ Korrigering: den gamla
`PROF_SLOTS=1024` råkade motsvara 512 dispatchar och tappade tyst svansen
(inklusive lm) — tidigare siffror var prefix-trunkerade summor; kvoterna
gäller fortfarande, absolutvärdena följer helomfångssiffran.
**Optimeringsfasens avslutande bitar**: `scores2` (16×16-tiles i shared
memory + 4-vägs ILP, 27.4→4.48ms) + `gemm2i` (egen ingång för mode 1/2:
i64-4-out-varianten hade höjt gemm2:s registertryck över hela kerneln och
tryckt lm i en +40%-regression; fångad i mätningen, ingångarna delades
för att isolera den → lm 14.44ms; HD==128-hårda kontrakt faller tillbaka
till v1). Shader-pinning är mekaniskt: `tests/shader_pins.rs` naglar fast
COMMON/SHADERS-literalerna per fil (`fc9696216f6697cc` / `361d59584e6581ab`
/ `8a5a71cb5d47d34e`), och varje recon-binär naglar fast värdfilens
fullständiga sha16 (`PINNED_MAINRS_FP`) — en shader- eller värdredigering
utan om-pin i samma commit failar vid uppstart. Kvarvarande heta fläckar:
wsum och m0 (k-dim-staging).

### C6-hårddata (WGSL/wgpu 0.20 · Vulkan/4090, uppmätt 2026-11-11)

> Stack-not (2026-12-03): värdstacken har sedan migrerat till wgpu/naga
> **30.0.2** efter wgpu-30 host-API-migreringen; siffrorna nedan är
> 0.20-erans mätningar och de levererade shaderna följer fortfarande samma
> bit-fält-lager, omvaliderat bit-exakt på wgpu 30.

1. **naga 0.20-eran: f64-multiplikation är bit-exakt, f64-addition
   förlorar precision** — `v=(w8·s)·GAIN` matchar CPU:ns bitmönster bit
   för bit; magic-number-avrundningen `(m+2^52)-2^52` går sönder på GPU:n
   (-52.88→-52). **Slutsats: f64-semantiken inuti WGSL får inte lita på
   addition**.
2. **Fixen = u64 bit-fält-dekomposition med round-half-even**
   (IEEE-double-bitmanipulation, rent heltal, noll beroende av
   f64-addition, portabelt över backends) — beprövad end-to-end i P1.
3. **nagas inbyggda f64→f32-konvertering trunkerar** (den korrekt
   avrundade `cvt_f64_f32` måste vara en bit-fält-implementation);
   **Vulkan FDiv-tolerans ~2.5ulp** (f32-division behöver
   `div_f32`-bit-fält-implementationen: i64-heltalsdivision av
   significanderna + guard/sticky round-half-even + tvågrenad exponent).
4. **nagas heltalsfallgropar**: i64 `%` hanterar negativa operander fel
   (bygg resten ur trunkerande division); u64-division/-multiplikation är
   opålitlig (använd i64 i den icke-negativa domänen); shift-antal ≥
   bitbredden wrapar runt (rne behöver en breddvakt).
5. naga 0.20-erans syntaxfallgropar (dokumenterade under naga 0.20; de
   levererade shaderna följer dem fortfarande): inget `enable`-direktiv;
   inga 64-bitars literaler (u64-konstanter monteras som
   `u64(0x80000000u)<<32`); u64-shift-antal måste vara u32;
   uniform-adressrymden avvisar f64 (använd storage); builtin min/max gör
   ingen abstract-literal-konvertering.
6. Backend-matris: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=ingen INT64/F64;
   OpenGL=storage buffer tak vid 16.

### C6-korskontroll: CUDA-sidan (nvcc 13.4 · 4090, uppmätt 2026-11-11)

1. Med `--fmad=false` plus defaulten `--prec-div=true --ftz=false` följer
   CUDA-flyttal IEEE 754: `rint()` är round-half-even, och f32-division
   och f64→f32-konvertering avrundar korrekt — **ingen av de sex
   naga-fallgroparna ovan behöver bit-fält-emulering**; WGSL-sidans
   rne/div/cvt bit-fält-kvartett faller till noll på CUDA-sidan, och
   enhetskod kan använda native-aritmetik direkt och stanna bit-exakt
   (kostnadsgapet i kärnan mellan de två vägarna).
2. Fyra ingenjörsfallgropar (detaljer i spec-hash-registret,
   P2-sektionen): ① `cmd /C` behöver `raw_arg` (citat-escapen i `args()`
   failar tyst); ② CUDA 13.x `cuda.lib` bär ingen `__imp_cu*`
   (shim-bibliotek) → FFI använder `kind="raw-dylib"` rakt mot nvcuda.dll;
   ③ `-cubin` förbjuder flera `-gencode`-flaggor → en cubin per
   arkitektur, värden väljer efter compute capability fail-closed;
   ④ nvcc läser .cu-filer som codepage 936, och en UTF-8-kommentar vars
   sista byte är 0x5C sväljer nyraden → **`.cu`-källor måste vara ren
   ASCII**.
3. Den lokala build.rs är Windows-grenen (vcvars/raw_arg);
   Linux-värdens byggväg levererades med P3.

## 9. Snabbreferens för semantiska fallgropar (måste-läs för implementatörer; detaljer i spec §3/§4.2)

1. q16: den dynamiska stegdivisionen går faktiskt i **fp32**
   (`round_f32(f32(t)/f32(step))`) — inte f64;
2. GAIN-kanselleringstabell: down_proj **ingen division** / o_proj en enda
   `/GAIN` / lm en enda `/GAIN`;
3. `round` är alltid half-to-even (separata magic-number-implementationer
   för f64/f32, se `quant.rs`);
4. freqs / sqrt_hd bakas in i vektormanifestet vid byggtiden; noll
   pow-beroende vid körtid;
5. Strukturellt spill (blockgräns) = avvisa; värdeområde-mättnad = clamp
   (räknat och rapporterat).

## Licens

Apache-2.0 — se [`LICENSE`](LICENSE).

**Använder du den här koden** ger Apache-2.0 dig rätt att använda, ändra
och vidaredistribuera den — också i closed-source- och kommersiella
produkter — utan att publicera dina egna ändringar. Som gengäld: håll
attribueringen synlig — skicka med [`LICENSE`](LICENSE) tillsammans med
koden, behåll copyright/SPDX-notiserna i källfilerna, behåll
`NOTICE`-innehållet och märk de filer du ändrat. Du behöver inte kreditera
VIDI i din produkt-UI eller marknadsföring; förpliktelserna gäller den
distribuerade koden. Du får inte använda VIDI-namnet eller logotypen som
om din produkt vore officiell.
