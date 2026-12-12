<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <strong>Nederlands</strong> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Vertaling gesynchroniseerd met `README.md` (Engelse canon), stand 2026-12-12.

# vidi-kernels — de kernels van de mining-wiskunde van de VIDI-keten

`vidi-kernels` beantwoordt precies één vraag, en beantwoordt die voor iedereen op dezelfde manier: **wat berekent één eenheid VIDI-mining eigenlijk?** Alles andere in het ecosysteem — de miner, de verifier van de node, de onafhankelijke auditor — is afgeleid van de definitie die in deze repository leeft.

## 1. Kernconcept

VIDI is een coin met eerlijke lancering waarvan de proof-of-work **echte AI-inferentie** is: een mining-eenheid voert een echte int8-forward-pass van een taalmodel uit op een GPU, en een hit is een forward pass waarvan de digest onder het moeilijkheidsdoel van het netwerk uitkomt.

Dit ontwerp blijft alleen *eerlijk* als de berekening **bit-exact** is: dezelfde inputs moeten op de GPU van elke miner, op de CPU van de verifier en in een herimplementatie van een auditor dezelfde bits opleveren — tot op de laatste bit. Gewone zwevendekommaberekening op GPU's kan dat niet beloven (twee GPU's kunnen dezelfde som anders afronden). Daarom is het consensuspad hier **alleen integers**: de gewichten zijn int8, de activeringen int16 met een dynamische schaal per tensor, de accumulatie draait in int32-blokken die naar int64 worden gespoeld, de attention-scores zijn int64, en de transcendente functies komen uit integer-lookuptabellen die **tijdens de build worden ingebrand** en bij elke start worden geverifieerd via een sha256-vingerafdruk — bij een mismatch wordt de start geweigerd in plaats van te gokken.

Deze repository is de enige bron van die semantische waarheid, zelfstandig: de vingerafdrukpoort (`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), het bevroren Python-oracle (`tools/repro/`; de digest van het bevroren origineel `a413eb14ae7e6a51` is de herkomst van de tekst van vóór de export, en de verscheepte exportbestanden zijn byte voor byte gepind door `tools/repro/SHA256SUMS`), de KAT-vectoren die de integer-primitieven pinnen, en de reconcilatiebewijzen in `tools/repro/report.json`.

## 2. Hoe één mining-eenheid wordt berekend

```
blok-seed ──► pow2-pcg64 (PCG64 + SeedSequence, integer-portering)
                   │
                   ▼
        prompt-tokens (deterministisch uit de seed)
                   │
                   ▼
   int8-forward-pass door de modellagen             ◄── een van drie
   (embed → [norm → GEMM → rope → attention →        implementaties:
    softmax → GEMM → residual] × N layers →          CPU-referentie /
    final norm → lm head)                            WGSL-referentie /
                   │                                 CUDA-backend
                   ▼
        int64-logits ──► sampling + digest
                   │
                   ▼
        digest ≤ moeilijkheidsdoel ? ── hit : geen hit
```

Elke pijl is integer-rekenkunde met gedocumenteerde afronding. Een verifier neemt dezelfde seed, volgt dezelfde pijlen en moet elke tussenliggende bit reproduceren — de per-layer tape (een sha256-keten) en de finale logits worden byte voor byte vergeleken.

## 3. Vier implementaties, één antwoord

Dezelfde forward pass bestaat vier keer, en ze worden **opzettelijk identiek** gehouden:

| implementatie | rol | waarom die bestaat |
|---|---|---|
| `tools/repro/` (Python-oracle) | bevroren grondwaarheid | de oorspronkelijke spec-keten, bevroren als scheidsrechter; regenereert ook alle testvectoren uit publieke gewichten |
| `crates/vidi-kernels-ref/` (Rust CPU) | draagbare referentie | verifieert de wiskunde geheel zonder GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | GPU-referentie-implementatie | voert de echte berekening uit op hardware van veel leveranciers; de scheidsrechter voor GPU-claims |
| `crates/kernels-cuda/` (NVIDIA) | performance-mining-backend | wat miners op NVIDIA-hardware daadwerkelijk draaien, tensor-core-snelpaden |

"Driedelige reconcilatie" is de staande discipline: oracle ↔ WGSL ↔ CUDA moeten bit voor bit overeenkomen op dezelfde inputs, en de bewijzen staan in `tools/repro/report.json`. Een backend die afdwaalt is een bug, geen optimalisatie. WGSL blijft de referentie-implementatie en de fallback; CUDA is gesanctioneerd als performance-backend op NVIDIA-hardware (2026-11-17).

## 4. Waar de miner vandaan komt

De productie-miner is **niet met de hand geschreven tegen deze repo**: een generator (`tools/gen_mine_8b_net.py` in de `vidi-mine`-repository) assembleert `mine_8b_net` mechanisch uit de bevroren mining-rechterloop van deze repo plus een staart van netwerksegmenten. Deze repository bewaart de kernel-bibliotheken en de volledige set `mine_8b` / `decode` / `recon`-binaries; node-, consensus- en wallet-tooling leeft in zijn eigen workspace.

## 5. Indeling van de repository

| pad | inhoud |
|---|---|
| `crates/pow2-pcg64/` | bit-exacte Rust-portering van numpy PCG64 + SeedSequence (het genesis-pad voor de prompt-seedafleiding); alleen integers, KAT-geverifieerd (`POW2_KAT`, 110 gevallen) |
| `crates/vidi-kernels-ref/` | **P0: CPU-referentie-implementatie (Rust)** — een 1:1-portering van de semantiek van het bevroren oracle (digest die pint: `tools/repro/`); `tests/conformance.rs` reconcilieert het publieke 8B-regeneratiepad bit voor bit en print, wanneer het gegenereerde pack ontbreekt, exact het ontbrekende bestand plus het publieke regeneratiecommando in plaats van te panikeren (**PASS 2026-11-11** op het tied-referentiepack) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu-prototype (Vulkan) → afgeronde productiestack** — **end-to-end PASS: tape 28/28 bit-exact + logits byte-identiek, 1s (CPU-referentie 76.5s)**; `P1_TRACE=1` staging-tracing; `P1_PROFILE=1` per-kernelprofilering op de device-klok; **gemm2-productieoptimalisatie standaard aan (2026-11-12, A/B 7.7×, bit-exact PASS; `P1_GEMM2=0` valt terug op de v1-vergelijkingsbasis)** |
| `crates/wgpu-probe/` | P1-voorwaardeprobe: adaptermogelijkheden van een RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL uitgesloten — geen int64) |
| `crates/kernels-cuda/` | **CUDA-performance-backend (NVIDIA-GPU's; dooi 2026-11-17)** — WGSL blijft de referentie-implementatie en de fallback; CUDA is het performance-mining-backend op NVIDIA-hardware, alleen integer-/tensor-core-paden, chunking van 512 elementen, overflow fail-closed, driedelige reconcilatie tegen oracle/WGSL, toolkitversie per release gepind. Oorsprongsrecord: end-to-end PASS 2026-11-11 — tape 28/28 bit-exact + logits byte-identiek, 1.07s (4090, sm_89 cubin); `P2_TRACE=1` staging-tracing; omgevingseisen in de header-commentaar van `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib rechtstreeks naar nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | gedeelde prompt-id-anker (384 tokens, 3 KB), gebruikt door elk pack; het 0.6B-pack zelf is buiten gebruik gesteld uit de publieke boom, dus het publieke conformiteitsanker is `vectors/p0-8b/` |
| `vectors/p0-8b/` | **publiek conformiteitsanker (8B untied)** — regenereren met `tools/repro/gen_vectors_8b.py` uit publieke `Qwen/Qwen3-8B-Base`-gewichten (~33 GB aan gewichten, ~42 GB pack in totaal, niet gecommit); `cargo test --release -p vidi-kernels-ref` reconcilieert het bit voor bit |
| `vectors/p0-8b-n388/` | vectoren van de 8B-klasse, `n=388`-miner-vormvariant (dezelfde gewichten als `p0-8b`; alleen de parameters van de vectorenset verschillen) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B-conformiteitsvectoren (untied-pad, 2026-11-12)** — gegenereerd door `gen_vectors_14b.py` (safetensors bf16→f32 verliesloze verbreding); **oracle↔Rust tape 40/40 + logits byte-niveau PASS** (`p14b_route1`-voorbeeld; ~74.3GB, niet gecommit) |
| `tools/repro/` | **reproduceerbaarheidsbundel (publieke export van de bevroren Python-keten)** — oracle + 4 vectorgeneratoren + constantetabellen + `report.json` (het gemeten W1/W2-bewijsartefact) + `SHA256SUMS`; regenereer vectoren uit publieke HF-gewichten en reconcilieer bit-exact |

## 6. Snelstart

**De wiskunde verifiëren (geen GPU nodig)** — regenereer het publieke 8B-pack en voer dan de conformiteitspoort uit:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Slagingscriteria: per-tensor byte-identiek gewichtspack + per-layer x_i-tape (sha256[:16]-keten) bit-exact + int64-logits byte-identiek. Let op de resources: zodra het materiaal op schijf staat, laadt de reconcilatie de volledige ~33 GB f32-blob EN bouwt zijn f64-verbrede kopie — het geheugen piekt rond ~100 GB, dus draai het op een machine met zoveel vrije RAM. Als het materiaal ontbreekt, print de test exact welk bestand er mist en het publieke regeneratiecommando in plaats van te panikeren; bestaat de pack-directory maar is incompleet, dan faalt hij luid (een partieel pack mag nooit slagen). Volledige env-variabelen en stap-voor-stap-instructies, inclusief een reproductie van de mining-vorm zonder model, staan in `tools/repro/README.md`.

**Een GPU-backend controleren (offline, geen netwerk)** — de CUDA-crate levert kleine fail-closed-controle-binaries mee:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` zelf voert bij elke load een start-KAT uit (tape-ankers + logits-digest), in welke modus de omgeving ook kiest — een gecorrumpeerd pack of tabel kan niet stilletjes slagen.

**Mining** — de miner wordt in de `vidi-mine`-repository in elkaar gezet uit de bevroren rechterloop van deze repo; zie die repository voor de pool-setup. Op NVIDIA-hardware is het CUDA-backend het mining-pad; de layer-streamingmodus (`VRAM_LAYER_STREAM=1`, met de optionele `VRAM_LOGITS_I32=1` en `VRAM_LAYER_HOST=pread`) brengt de mining-werkset naar enkele GiB aan VRAM (gemeten: 2,576 MiB per proces, stream+pread, op het productiepack) tegen bescheiden tijdkosten per eenheid, terwijl de standaard residente modus ~10.4 GiB nodig heeft.

**Leren via tracing** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (stage-tracing voor WGSL/CUDA) printen per-stage sha256[:16]-waarden die je over implementaties heen kunt vergelijken; `P1_PROFILE=1` / `P3_PROFILE=1` rapporteren de device-tijd per kernel.

## 7. Kerninvarianten (lees dit voordat je iets aanraakt)

1. **Consensusberekening alleen integers.** fp/f64 verschijnt alleen bij gedocumenteerde kwantiserings- en rescale-grenzen, gespiegeld door het oracle en vastgepind door ankers — nooit binnen de layer-rekenkunde.
2. **Ingebrande tabellen + vingerafdruk fail-closed.** De niet-lineaire operatoren lezen integer-tabellen; `verify_tables` leidt de tabellingerafdruk bij elke toegangsface opnieuw af en weigert te starten bij een mismatch.
3. **Structurele overflow = weigeren; waardebereikverzadiging = clamp** (geteld en gerapporteerd). Overflow degradeert nooit stilletjes.
4. **Bit-exactheid is niet onderhandelbaar.** Elke backend die met één bit van het oracle afwijkt is kapot, hoe snel ook.

## 8. Gemeten resultaten

**P0-status (laat in de nacht 2026-11-11): PASS** — 197 tensoren + gains byte-identiek / 28-layer-tape bit-exact / logits byte-identiek (76.5s release). De CPU-referentie is een 1:1-portering van het bevroren oracle in `tools/repro/` (het verscheepte exportbestand is gepind door `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` is de herkomst-digest van het bevroren origineel van vóór de export). Debughulp: `P0_TRACE=1` print per-stage sha256[:16] voor layer 0 (vergelijk met de stage-trace aan de oracle-kant van hetzelfde oracle).

**P2-status (laat in de nacht 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (Windows-host: nvcc ≥12.8 + vcvars64; de 4090 draait een sm_89 cubin). tape 28/28 bit-exact / logits byte-identiek (1.07s); `P2_TRACE=1` print L0/L10-stagehashes (dezelfde tabel als de P1-ankers).

**P3-status (laat in de nacht 2026-11-11): PASS (afgesloten op beide GPU's)** — 4090 (Ada/sm_89) aanhoudend 153 tok/s (150W-energiegrens) versus 5070 (Blackwell/sm_120) aanhoudend 150 tok/s (geen grens), Δ1.7%; end-to-end + ankers identiek aan beide kanten (de Linux-GPU-host: nvcc 12.9 in elkaar gezet zonder sudo). build.rs is nu platformoverstijgend (`#[cfg]`-gesplitste spawn_nvcc; Linux start nvcc direct en linkt de stubs). Alle vier de C6-stappen zijn gesloten, en **de kernelstack-binding is definitief: WGSL, zuiver Rust wgpu** (deze crate is bevroren als de kruiscontroleur van het driedelige kruisanker; vervangen op 2026-11-17 — CUDA is nu het gesanctioneerde NVIDIA-performancebackend naast WGSL, dat de referentie-implementatie en fallback blijft). **P3_PROFILE-profilering (het acceptatiewerkgereedschap van de kruiscontroleur)**: `P3_BENCH=1 P3_PROFILE=1` toont gemm dominerend op device-tijd met een kleine launch-bubble (launch-bound uitgesloten; een zuiver rekenknelpunt); de spreiding in energietoestand over runs beslaat een breed tok/s-band. **De WGSL-productieoptimalisatie = optimaliseer alleen GEMM.** Route-1-meetartefact: `cargo run --release -p vidi-kernels-ref --example route1_bench` (staart-replay-curve punt voor punt bit-exact vergeleken; engine-toegangspunten `replay_tail`/`forward_snapshots`, bewaakt door de conformiteitsregressie).

**gemm2-productieoptimalisatie (2026-11-12, eerste W2-doel): bit-exact PASS + A/B 7.7×** — standaard aan; `P1_GEMM2=0` valt terug op de v1-vergelijkingsbasis (het v1-semantiekpad is onaangeroerd). Ontwerp: ① gewichten k-major verpakt als 4×i8 (32× sectorversterking + de 4×-byteversterking op nul gezet; uploads ÷4); ② i32 multiply-accumulate binnen het contractdomein met i64-vensterspoeling (modus 0: alle 512 blokken blijven i32 met nul overflow = spec §4.1 blokgrensbewijs; modus 3: WIN=8 + amax-poort, binnen het venster in-domein / i64 buiten-domein, de vereniging = §4.2 volledig domein nul semantische grens; modi 1/2: i64-activeringen houden i64-producten); ③ rb-major / t-minor grid-mapping (lm-gewichtwoorden krijgen L2-hergebruik over t). A/B in dezelfde sessie (device-klok): gemm 7.7×, kernel_sum van de volledige pipeline 4.0×.

**Tweede doel (2026-11-12): norm2/softmax2/q16amax2 + scores-i32-venster, allemaal bit-exact PASS** — norm 25× / softmax 14× / q16amax 19×; het scores-venster won slechts −7% (vermenigvuldiging is niet het knelpunt; verspreide q/k-lezingen domineren → volgende doel: een getegelde herschrijving). Absolute tijden per ronde uit de profilering-slot-verzadigde rondes zijn ongeldig volgens `report.json`; de verhoudingen blijven geldig.

**gemm2 v3-diepgaande analyse (2026-11-12): 4 outputs/lane + tellerloos uitgerold venster, bit-exact PASS** — m0 2.17×, lm 3.10× (de WIN=8-teller per product bevestigd als de dader van lm); de i64-paden (m1/m2) houden hun producten in i64.

**Volledig-bereikcijfer (na de profilering-slot-fix): v1 1947 ms → 82 ms = 23.7×** (gemm totaal 1826→63ms = 29×). ⚠ Correctie: de oude `PROF_SLOTS=1024` viel toevallig samen met 512 dispatches en liet de staart stilzwijgend vallen (inclusief lm) — eerdere cijfers waren prefix-afgeknotte sommen; de verhoudingen houden nog steeds stand, de absolute waarden volgen het volledig-bereikcijfer. **Afsluitstukken van de optimalisatiefase**: `scores2` (16×16-tegels in gedeeld geheugen + 4-weg ILP, 27.4→4.48ms) + `gemm2i` (toegewijde ingang voor modi 1/2: de i64-4-out-variant had de registerdruk van de hele gemm2-kernel verhoogd en lm in een +40%-regressie geduwd; in de meting gevangen, de ingangen werden gesplitst om het te isoleren → lm 14.44ms; HD==128-hardcontract valt terug op v1). Shader-pinnen is mechanisch: `tests/shader_pins.rs` pint de COMMON/SHADERS-literals per bestand (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), en elke recon-binary pint de volledige sha16 van het hostbestand (`PINNED_MAINRS_FP`) — een shader- of host-bewerking zonder een re-pin in dezelfde commit faalt bij het opstarten. Resterende hotspots: wsum en m0 (k-dim staging).

### C6-harde cijfers (WGSL/wgpu 0.20 · Vulkan/4090, gemeten 2026-11-11)

> Stacknotitie (2026-12-03): de hoststack is sindsdien gemigreerd naar wgpu/naga **30.0.2** na de wgpu-30 host-API-migratie; de cijfers hieronder zijn de metingen uit het 0.20-tijdperk, en de verscheepte shaders volgen nog steeds dezelfde bitveldlaag, opnieuw bit-exact gevalideerd op wgpu 30.

1. **naga 0.20-tijdperk: f64-multiplicatie is bit-exact, f64-additie verliest precisie** — `v=(w8·s)·GAIN` komt overeen met de CPU-bitpatronen bit voor bit; de magic-number-afronding `(m+2^52)-2^52` breekt op de GPU (-52.88→-52). **Conclusie: f64-semantiek binnen WGSL mag niet op additie vertrouwen**.
2. De **fix = u64-bitveldontleding met round-half-even** (IEEE-double-bitmanipulatie, puur integer, nul afhankelijkheid van f64-additie, draagbaar over backends) — end-to-end bewezen in P1.
3. **naga's ingebouwde f64→f32-conversie truncueert** (de correct afgeronde `cvt_f64_f32` moet een bitveld-implementatie zijn); **Vulkan FDiv-tolerantie ~2.5ulp** (f32-deling heeft de `div_f32`-bitveldimplementatie nodig: i64-integerdeling van de significanden + guard/sticky round-half-even + exponent met twee vertakkingen).
4. **naga-integervalkuilen**: i64 `%` behandelt negatieve operanden verkeerd (bouw de restwaarde vanuit de afkappende deling); u64-deling/vermenigvuldiging is onbetrouwbaar (gebruik i64 in het niet-negatieve domein); shift-tellingen ≥ de bitbreedte wikkelen rond (rne heeft een breedtebewaking nodig).
5. naga-0.20-tijdperk-syntaxvalkuilen (vastgelegd onder naga 0.20; de verscheepte shaders volgen ze nog steeds): geen `enable`-directive; geen 64-bits literals (u64-constanten worden in elkaar gezet als `u64(0x80000000u)<<32`); u64-shift-tellingen moeten u32 zijn; de uniform-adresruimte wijst f64 af (gebruik storage); ingebouwde min/max doet geen abstract-literal-conversie.
6. Backend-matrix: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=geen INT64/F64; OpenGL=storage buffer geplafonneerd op 16.

### C6-kruiscontrole: de CUDA-kant (nvcc 13.4 · 4090, gemeten 2026-11-11)

1. Met `--fmad=false` plus de defaults `--prec-div=true --ftz=false` volgt CUDA floating point IEEE 754: `rint()` is round-half-even, en f32-deling en f64→f32-conversie ronden correct — **geen van de zes naga-valkuilen hierboven heeft bitveldemulatie nodig**; het rne/div/cvt-bitveldkwartet aan de WGSL-kant valt weg naar nul op de CUDA-kant, en devicecode kan directe rekenkunde gebruiken en bit-exact blijven (de centrale kostenkloof tussen de twee routes).
2. Vier valkuilen in de techniek (details in het spec-hash-register, P2-sectie): ① `cmd /C` heeft `raw_arg` nodig (het aanhalingsteken-escapen in `args()` faalt stilletjes); ② CUDA 13.x `cuda.lib` draagt geen `__imp_cu*` (shim-bibliotheek) → FFI gebruikt `kind="raw-dylib"` rechtstreeks naar nvcuda.dll; ③ `-cubin` verbiedt meerdere `-gencode`-vlaggen → één cubin per architectuur, de host selecteert op compute capability fail-closed; ④ nvcc leest .cu-bestanden als codepage 936, en een UTF-8-commentaar waarvan de laatste byte 0x5C is, slikt de newline in → **`.cu`-bronnen moeten puur ASCII zijn**.
3. De lokale build.rs is de Windows-tak (vcvars/raw_arg); het Linux-host-bouwpad kwam met P3.

## 9. Snelle referentie van semantische valkuilen (verplichte lezing voor implementeurs; details in spec §3/§4.2)

1. De q16-dynamische-stapdeling draait eigenlijk in **fp32** (`round_f32(f32(t)/f32(step))`) — niet f64;
2. GAIN-schrappingstabel: down_proj **geen deling** / o_proj één `/GAIN` / lm één `/GAIN`;
3. `round` is altijd half-to-even (aparte magic-number-implementaties voor f64/f32, zie `quant.rs`);
4. freqs / sqrt_hd zijn ingebakken in het vectormanifest op bouwtijd; nul pow-afhankelijkheid op runtime;
5. Structurele overflow (blokgrens) = weigeren; waardebereikverzadiging = clamp (geteld en gerapporteerd).

## Licentie

Apache-2.0 — zie [`LICENSE`](LICENSE).

**Als je deze code gebruikt**, staat Apache-2.0 je toe haar te gebruiken, aan te passen en te herdistribueren — ook in closed-source en commerciële producten — zonder je eigen wijzigingen te publiceren. In ruil daarvoor houd je de naamsvermelding zichtbaar: lever de [`LICENSE`](LICENSE) mee met de code, houd de copyright-/SPDX-kennisgevingen in de bronbestanden, houd de `NOTICE`-inhoud, en markeer de bestanden die je wijzigde. Je hoeft VIDI niet te crediteren in je product-UI of marketing; de verplichting zit aan de gedistribueerde code. Je mag de VIDI-naam of het logo niet gebruiken alsof jouw product officieel is.
