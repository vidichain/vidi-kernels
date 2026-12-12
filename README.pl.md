<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <strong>Polski</strong> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> tłumaczenie zsynchronizowane z `README.md` (kanon angielski), stan na 2026-12-12.

# vidi-kernels — kerneli matematyki wydobywczej łańcucha VIDI

`vidi-kernels` odpowiada dokładnie na jedno pytanie — i odpowiada na nie dla każdego tak samo: **co faktycznie liczy jedna jednostka wydobycia VIDI?** Wszystko inne w ekosystemie — miner, weryfikator node'a, niezależny audytor — wyprowadza się z definicji żyjącej w tym repozytorium.

## 1. Kluczowa koncepcja

VIDI to moneta z uczciwym uruchomieniem, której proof-of-work jest **prawdziwą inferencją AI**: jednostka wydobywcza wykonuje faktyczny int8 forward pass modelu językowego na GPU, a „trafieniem" jest forward pass, którego digest wypada poniżej sieciowego difficulty target.

Ten projekt pozostaje *uczciwy* tylko wtedy, gdy obliczenie jest **bit w bit** deterministyczne: te same wejścia muszą dawać te same bity na GPU każdego minera, na CPU weryfikatora i w ponownej implementacji audytora — aż do ostatniego bitu. Zwyczajna GPU-arytmetyka zmiennoprzecinkowa nie może tego obiecać (dwa GPU mogą zaokrąglić tę samą sumę różnie). Dlatego ścieżka konsensusowa jest tutaj **wyłącznie całkowitoliczbowa**: wagi to int8, aktywacje to int16 ze skalą dynamiczną per-tensor, akumulacja biegnie w blokach int32 przepłukiwanych do int64, wyniki attention są int64, a funkcje transcendentne pochodzą z całkowitoliczbowych tabel lookupowych, które są **wypiekane w czasie budowania** i przy każdym starcie weryfikowane odciskiem sha256 — niezgodność oznacza odmowę startu, a nie zgadywanie.

To repozytorium jest pojedynczym źródłem tej prawdy semantycznej, samowystarczalnym: bramka weryfikacji odcisku (`tables::verify_tables`, sha16 `fx_tables` `c4ca085b62e6de28`), zamrożony oracle w Pythonie (`tools/repro/`; digest zamrożonego oryginału `a413eb14ae7e6a51` jest dowodem pochodzenia tekstu sprzed eksportu, a dostarczane pliki eksportowe są przypięte bajt po bajcie przez `tools/repro/SHA256SUMS`), wektory KAT spinające prymitywy całkowitoliczbowe oraz potwierdzenia uzgodnienia w `tools/repro/report.json`.

## 2. Jak liczona jest jedna jednostka wydobywcza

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

Każda strzałka to arytmetyka całkowitoliczbowa z udokumentowanym zaokrągleniem. Weryfikator bierze ten sam seed, przechodzi te same strzałki i musi odtworzyć każdy pośredni bit — taśma per-warstwa (łańcuch sha256) i końcowe logity są porównywane bajt po bajcie.

## 3. Cztery implementacje, jedna odpowiedź

Ten sam forward pass istnieje czterokrotnie, a wszystkie cztery egzemplarze są **celowo utrzymywane jako identyczne**:

| implementacja | rola | po co istnieje |
|---|---|---|
| `tools/repro/` (oracle w Pythonie) | zamrożona prawda wzorcowa | pierwotny łańcuch specyfikacji, zamrożony jako sędzia; dodatkowo regeneruje wszystkie wektory testowe z publicznych wag |
| `crates/vidi-kernels-ref/` (Rust CPU) | przenośna referencja | weryfikuje matematykę zupełnie bez GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | referencyjna implementacja GPU | wykonuje prawdziwe obliczenia u wielu producentów; sędzia dla twierdzeń GPU |
| `crates/kernels-cuda/` (NVIDIA) | wydajnościowy backend wydobywczy | to, co minerzy faktycznie uruchamiają na sprzęcie NVIDIA, szybkie ścieżki tensor-core |

„Trójstronne uzgodnienie" to stała dyscyplina: oracle ↔ WGSL ↔ CUDA muszą zgadzać się bit w bit na tych samych wejściach, a potwierdzenia leżą w `tools/repro/report.json`. Backend, który dryfuje, jest błędem, nie optymalizacją. WGSL pozostaje implementacją referencyjną i fallbackiem; CUDA jest sankcjonowana jako wydajnościowy backend na sprzęcie NVIDIA (2026-11-17).

## 4. Skąd bierze się miner

Miner produkcyjny **nie jest pisany ręcznie pod to repozytorium**: generator (`tools/gen_mine_8b_net.py` w repozytorium `vidi-mine`) mechanicznie składa `mine_8b_net` z zamrożonej pętli osądu wydobywczego tego repozytorium plus ogon segmentu sieciowego. To repozytorium trzyma biblioteki kerneli oraz pełny zestaw binarek `mine_8b` / `decode` / `recon`; narzędzia node'a, konsensusu i portfela żyją we własnym workspace.

## 5. Układ repozytorium

| ścieżka | zawartość |
|---|---|
| `crates/pow2-pcg64/` | bit w bit zgodny port Rusta biblioteki numpy PCG64 + SeedSequence (ścieżka wyprowadzenia seeda promptu genezy); wyłącznie liczby całkowite, zweryfikowane KAT (`POW2_KAT`, 110 cases) |
| `crates/vidi-kernels-ref/` | **P0: referencyjna implementacja CPU (Rust)** — port 1:1 semantyki oracla (digest pins: `tools/repro/`); `tests/conformance.rs` uzgadnia publiczną ścieżkę regeneracji 8B bit po bicie, a gdy wygenerowany pack nieobecny, wypisuje dokładnie brakujący plik plus publiczne polecenie regeneracji zamiast paniki (**PASS 2026-11-11** na referencyjnym packu tied) |
| `crates/kernels-wgsl/` | **P1: prototyp WGSL/wgpu (Vulkan) → sfinalizowany stack produkcyjny** — **end-to-end PASS: taśma 28/28 bit w bit + logity identyczne bajt po bajcie, 1s (referencja CPU 76.5s)**; śledzenie etapów `P1_TRACE=1`; profilowanie per-kernel w zegarze urządzenia `P1_PROFILE=1`; **produkcyjna optymalizacja gemm2 włączona domyślnie (2026-11-12, A/B 7.7×, PASS bit w bit; `P1_GEMM2=0` wraca do bazy porównawczej v1)** |
| `crates/wgpu-probe/` | sonda wymagań P1: możliwości adaptera RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL wykluczone — brak int64) |
| `crates/kernels-cuda/` | **wydajnościowy backend CUDA (GPU NVIDIA; odmrożenie 2026-11-17)** — WGSL pozostaje implementacją referencyjną i fallbackiem; CUDA to wydajnościowy backend wydobywczy na sprzęcie NVIDIA, wyłącznie ścieżki integer/tensor-core, chunking po 512 elementów, przepełnienie fail-closed, trójstronne uzgodnienie wobec oracla/WGSL, wersja toolkitu przypięta per wydanie. Zapis pochodzenia: end-to-end PASS 2026-11-11 — taśma 28/28 bit w bit + logity identyczne bajt po bajcie, 1.07s (4090, cubin sm_89); śledzenie etapów `P2_TRACE=1`; wymagania środowiskowe w komentarzu nagłówka `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib wprost do nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | wspólna kotwica prompt-id (384 tokens, 3 KB) używana przez każdy pack; sam pack 0.6B został wycofany z publicznego drzewa, więc publiczną kotwicą konformancji jest `vectors/p0-8b/` |
| `vectors/p0-8b/` | **publiczna kotwica konformancji (8B untied)** — regeneruj przez `tools/repro/gen_vectors_8b.py` z publicznych wag `Qwen/Qwen3-8B-Base` (~33 GB wag, ~42 GB pack łącznie, nie jest commitowany); `cargo test --release -p vidi-kernels-ref` uzgadnia go bit po bicie |
| `vectors/p0-8b-n388/` | wektory klasy 8B, wariant kształtu minera `n=388` (te same wagi co `p0-8b`; różnią się tylko parametry zestawu wektorów) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **wektory konformancji 14B (ścieżka untied, 2026-11-12)** — wygenerowane przez `gen_vectors_14b.py` (safetensors bf16→f32 bezstratnie); **taśma oracle↔Rust 40/40 + logity PASS na poziomie bajtów** (przykład `p14b_route1`; ~74.3GB, nie jest commitowany) |
| `tools/repro/` | **pakiet reprodukowalności (publiczny eksport zamrożonego łańcucha w Pythonie)** — oracle + 4 generatory wektorów + tabele stałych + `report.json` (zmierzony artefakt dowodowy W1/W2) + `SHA256SUMS`; regeneruj wektory z publicznych wag HF i uzgodnij bit w bit |

## 6. Szybki start

**Zweryfikuj matematykę (bez GPU)** — zregeneruj publiczny pack 8B, po czym uruchom bramkę konformancji:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Kryterium zaliczenia: pack wag identyczny bajt po bajcie per tensor + taśma x_i per warstwa (łańcuch sha256[:16]) bit w bit + int64 logity identyczne bajt po bajcie. Uwaga co do zasobów: gdy materiał jest już na dysku, uzgodnienie wczytuje cały ~33 GB blob f32 ORAZ buduje jego poszerzoną kopię f64 — pamięć osiąga szczyt około ~100 GB, więc uruchamiaj to na maszynie z tyle wolnego RAM-u. Jeśli materiału brak, test wypisuje dokładnie, którego pliku brakuje, i publiczne polecenie regeneracji zamiast paniki; jeśli katalog packa istnieje, lecz jest niekompletny, test głośno zawodzi (częściowy pack nigdy nie może przejść). Pełne instrukcje env-var i krok po kroku, łącznie z reprodukcją formy wydobywczej bez modelu, są w `tools/repro/README.md`.

**Sprawdź backend GPU (offline, bez sieci)** — crate CUDA dostarcza małe fail-closed binarki kontrolne:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

Sam `Forward::load` przy każdym wczytaniu wykonuje startowy KAT (kotwice taśmy + digest logitów) w trybie wybranym przez środowisko — uszkodzony pack lub tabela nie mogą przejść po cichu.

**Kop** — miner jest składany w repozytorium `vidi-mine` z zamrożonej pętli osądu tego repozytorium; konfiguracja puli — w tamtym repozytorium. Na sprzęcie NVIDIA ścieżką wydobywczą jest backend CUDA; tryb streamingu warstw (`VRAM_LAYER_STREAM=1`, z opcjonalnymi `VRAM_LOGITS_I32=1` i `VRAM_LAYER_HOST=pread`) ściśle zbiór roboczy wydobycia do kilku GiB VRAM (zmierzone: 2,576 MiB na proces, stream+pread, na packu produkcyjnym) za umiarkowany koszt czasu na jednostkę, podczas gdy domyślny tryb rezydentny potrzebuje ~10.4 GiB.

**Ucz się przez śledzenie** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (śledzenie etapów WGSL/CUDA) wypisują wartości sha256[:16] per etap, które można porównywać między implementacjami; `P1_PROFILE=1` / `P3_PROFILE=1` raportują czas urządzenia per kernel.

## 7. Kluczowe niezmienniki (przeczytaj, zanim cokolwiek dotkniesz)

1. **Obliczenia konsensusowe wyłącznie całkowitoliczbowe.** fp/f64 pojawia się tylko na udokumentowanych granicach kwantyzacji i rescale, zwierciadlona przez oracla i przypięta kotwicami — nigdy wewnątrz arytmetyki warstw.
2. **Wypiekane tabele + odcisk fail-closed.** Operatory nieliniowe czytają tabele całkowitoliczbowe; `verify_tables` wyprowadza odcisk tabel od nowa przy każdym wejściu i odmawia startu przy niezgodności.
3. **Przepełnienie strukturalne = reject; nasycenie zakresu wartości = clamp** (liczone i raportowane). Przepełnienie nigdy nie degraduje się po cichu.
4. **Zgodność bit w bit nie podlega negocjacji.** Każdy backend, który odchodzi od oracla o jeden bit, jest zepsuty — niezależnie od swojej prędkości.

## 8. Zmierzone wyniki

**Status P0 (późna noc 2026-11-11): PASS** — 197 tensorów + gains identyczne bajt po bajcie / taśma 28 warstw bit w bit / logity identyczne bajt po bajcie (76.5s release). Referencja CPU to port 1:1 zamrożonego oracla w `tools/repro/` (dostarczany plik eksportowy jest przypięty przez `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` jest digestem pochodzenia zamrożonego oryginału sprzed eksportu). Pomoc debugowa: `P0_TRACE=1` wypisuje sha256[:16] per etap dla warstwy 0 (porównaj ze śladem etapów po stronie oracla od tego samego oracla).

**Status P2 (późna noc 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (host Windows: nvcc ≥12.8 + vcvars64; 4090 uruchamia cubin sm_89). Taśma 28/28 bit w bit / logity identyczne bajt po bajcie (1.07s); `P2_TRACE=1` wypisuje hashe etapów L0/L10 (ta sama tabela co kotwice P1).

**Status P3 (późna noc 2026-11-11): PASS (zamknięty na obu GPU)** — 4090 (Ada/sm_89) utrzymywane 153 tok/s (ściana mocy 150W) wobec 5070 (Blackwell/sm_120) utrzymywane 150 tok/s (bez ściany), Δ1.7%; end-to-end + kotwice identyczne po obu stronach (host GPU Linux: nvcc 12.9 zbudował bez sudo). build.rs jest teraz międzyplatformowy (podział `#[cfg]` w spawn_nvcc; Linux uruchamia nvcc wprost i linkuje stuby). Wszystkie cztery kroki C6 zamknięte, a **wiązanie stacków kerneli jest ostateczne: WGSL, czysty Rust wgpu** (ten crate jest zamrożony jako weryfikator sprawdzenia krzyżowego trójstronnej kotwicy krzyżowej; zastąpiony 2026-11-17 — CUDA jest teraz sankcjonowanym wydajnościowym backendem NVIDIA obok WGSL, który pozostaje implementacją referencyjną i fallbackiem). **Profilowanie P3_PROFILE (narzędzie odbioru sprawdzania krzyżowego)**: `P3_BENCH=1 P3_PROFILE=1` pokazuje gemm dominujący w czasie urządzenia z małym bąblem launchów (launch-bound wykluczony; czysto obliczeniowe wąskie gardło); międzybiegowa wariancja stanów zasilania rozpięta na szeroki pas tok/s. **Produkcyjna optymalizacja WGSL = optymalizować wyłącznie GEMM.** Zmierzony artefakt route-1: `cargo run --release -p vidi-kernels-ref --example route1_bench` (krzywa tail-replay porównywana punkt po punkcie bitowo dokładnie; punkty wejścia silnika `replay_tail`/`forward_snapshots`, bramkowane regresją konformancji).

**Produkcyjna optymalizacja gemm2 (2026-11-12, pierwszy cel W2): PASS bit w bit + A/B 7.7×** — włączona domyślnie; `P1_GEMM2=0` wraca do bazy porównawczej v1 (semantyczna ścieżka v1 nietknięta). Projekt: ① wagi pakowane k-major jako 4×i8 (32× wzmocnienie sektora + 4× wzmocnienie bajtowe wyzerowane; uploady ÷4); ② i32 multiply-accumulate wewnątrz domeny kontraktowej z flushem okna i64 (tryb 0: wszystkie 512 bloków pozostaje i32 z zerowym przepełnieniem = dowód granic bloków specyfikacji §4.1; tryb 3: WIN=8 + bramka amax, okienkowo w domenie / i64 poza domeną, suma = §4.2 pełna domena bez semantycznych granic; tryby 1/2: aktywacje i64 zachowują iloczyny i64); ③ mapowanie siatki rb-major / t-minor (słowa wag lm dostają ponowne użycie L2 w poprzek t). A/B tej samej sesji (zegar urządzenia): gemm 7.7×, kernel_sum pełnego pipeline'u 4.0×.

**Drugi cel (2026-11-12): norm2/softmax2/q16amax2 + okno scores i32, wszystko PASS bit w bit** — norm 25× / softmax 14× / q16amax 19×; okno scores zyskało tylko −7% (mnożenie nie jest wąskim gardłem; dominują rozproszone odczyty q/k → następny cel: przepisanie tiled). Bezwzględne czasy rund z rund o nasyconych slotach profilowania są nieważne według `report.json`; proporcje pozostają ważne.

**gemm2 v3 deep-dive (2026-11-12): 4 wyjścia/lane + okno rozwinięte bez liczników, PASS bit w bit** — m0 2.17×, lm 3.10× (potwierdzono licznik per-iloczyn WIN=8 jako winowajcę lm); ścieżki i64 (m1/m2) trzymają swoje iloczyny w i64.

**Liczba pełnego zakresu (po poprawce profiling-slot): v1 1947 ms → 82 ms = 23.7×** (gemm łącznie 1826→63ms = 29×). ⚠ Korekta: stary `PROF_SLOTS=1024` przypadkiem równał się 512 dispatchom i po cichu upuszczał ogon (włącznie z lm) — wcześniejsze liczby były sumami obciętymi od przodu; proporcje nadal stoją, wartości bezwzględne podążają za liczbą pełnego zakresu. **Zamykające elementy etapu optymalizacji**: `scores2` (kafle 16×16 w pamięci shared + 4-drożne ILP, 27.4→4.48ms) + `gemm2i` (dedykowane wejście dla trybów 1/2: wariant i64 4-out podniósł ciśnienie rejestrów całego kernela gemm2 i wepchnął lm w regresję +40%; złapane w pomiarze, wejścia zostały rozbite, by to odizolować → lm 14.44ms; twardy kontrakt HD==128 wraca do v1). Przypinanie shaderów jest mechaniczne: `tests/shader_pins.rs` przypina literały COMMON/SHADERS per plik (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), a każdy binarny recon przypina pełne sha16 pliku hosta (`PINNED_MAINRS_FP`) — edycja shadera lub hosta bez re-pinu w tym samym commicie zawodzi przy starcie. Pozostałe gorące punkty: wsum i m0 (staging wymiaru k).

### C6: twarde dane (WGSL/wgpu 0.20 · Vulkan/4090, zmierzone 2026-11-11)

> Nota o stacku (2026-12-03): stack hosta od tamtej pory zmigrował do wgpu/naga **30.0.2** po migracji host-API wgpu-30; poniższe liczby to pomiary epoki 0.20, a dostarczane shadery nadal trzymają tę samą warstwę bit-field, ponownie zwalidowaną bit w bit na wgpu 30.

1. **Epoka naga 0.20: mnożenie f64 jest dokładne bit w bit, dodawanie f64 traci precyzję** — `v=(w8·s)·GAIN` zgadza się z CPU bit po bicie we wzorcach bitowych; zaokrąglanie magiczną liczbą `(m+2^52)-2^52` łamie się na GPU (-52.88→-52). **Wniosek: semantyka f64 wewnątrz WGSL nie może polegać na dodawaniu**.
2. **Poprawka = dekompozycja pól bitowych u64 z round-half-even** (manipulacja bitami IEEE-double, czysty integer, zerowa zależność od dodawania f64, przenośna między backendami) — udowodniona end-to-end w P1.
3. **Wbudowana konwersja f64→f32 w naga obcina** (poprawnie zaokrąglająca `cvt_f64_f32` musi być implementacją bit-field); **tolerancja FDiv w Vulkanie ~2.5ulp** (dzielenie f32 wymaga implementacji bit-field `div_f32`: dzielenie całkowite i64 mantys + guard/sticky round-half-even + wykładnik dwugałęzny).
4. **Pułapki całkowitoliczbowe naga**: i64 `%` błędnie obsługuje ujemne operandy (buduj resztę z dzielenia obcinającego); dzielenie/mnożenie u64 jest niewiarygodne (używaj i64 w domenie nieujemnej); liczby przesunięć ≥ szerokości bitu zawijają się (rne potrzebuje width guardu).
5. Pułapki składni epoki naga 0.20 (zanotowane pod naga 0.20; dostarczane shadery ich przestrzegają): brak dyrektywy `enable`; brak literałów 64-bitowych (stałe u64 składane jako `u64(0x80000000u)<<32`); liczby przesunięć u64 muszą być u32; uniform address space odrzuca f64 (użyj storage); builtin min/max nie robi konwersji literałów abstrakcyjnych.
6. Macierz backendów: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=brak INT64/F64; OpenGL=bufor storage ograniczony do 16.

### C6: sprawdzenie krzyżowe — strona CUDA (nvcc 13.4 · 4090, zmierzone 2026-11-11)

1. Z `--fmad=false` plus domyślnymi `--prec-div=true --ftz=false` arytmetyka zmiennoprzecinkowa CUDA podąża za IEEE 754: `rint()` to round-half-even, a dzielenie f32 i konwersja f64→f32 zaokrąglają poprawnie — **żadna z sześciu pułapek naga powyżej nie wymaga emulacji bit-field**; kwartet bit-field rne/div/cvt po stronie WGSL redukuje się do zera po stronie CUDA, a kod device może używać natywnej arytmetyki wprost i pozostać dokładny bit w bit (kluczowa różnica kosztów między tymi ścieżkami).
2. Cztery pułapki inżynieryjne (szczegóły w rejestrze hashy specyfikacji, sekcja P2): ① `cmd /C` wymaga `raw_arg` (escapowanie cudzysłowów w `args()` zawodzi po cichu); ② `cuda.lib` w CUDA 13.x nie niesie `__imp_cu*` (biblioteka shim) → FFI używa `kind="raw-dylib"` wprost do nvcuda.dll; ③ `-cubin` zabrania wielu flag `-gencode` → jeden cubin na architekturę, host wybiera według compute capability fail-closed; ④ nvcc czyta pliki .cu jako stronę kodu 936, i komentarz UTF-8, którego ostatni bajt to 0x5C, połyka znak nowej linii → **źródła `.cu` muszą być czystym ASCII**.
3. Lokalny build.rs to gałąź Windows (vcvars/raw_arg); ścieżka budowania hosta Linux została dostarczona z P3.

## 9. Ściąga pułapek semantycznych (obowiązkowa dla implementatorów; szczegóły w §3/§4.2 specyfikacji)

1. Dzielenie dynamicznego kroku q16 faktycznie działa w **fp32** (`round_f32(f32(t)/f32(step))`) — nie f64;
2. Tabela znoszenia GAIN: down_proj **bez dzielenia** / o_proj jedno `/GAIN` / lm jedno `/GAIN`;
3. `round` to zawsze half-to-even (osobne implementacje magic-number dla f64/f32, zob. `quant.rs`);
4. freqs / sqrt_hd są wypiekane do manifestu wektorów w czasie budowania; zerowa zależność od pow w runtime;
5. Przepełnienie strukturalne (granica bloku) = reject; nasycenie zakresu wartości = clamp (liczone i raportowane).

## Licencja

Apache-2.0 — zob. [`LICENSE`](LICENSE).

**Jeśli używasz tego kodu**, Apache-2.0 pozwala ci go używać, modyfikować i redystrybuować — także w produktach zamkniętych i komercyjnych — bez publikowania własnych zmian. W zamian utrzymuj widoczną atrybucję: dostarczaj [`LICENSE`](LICENSE) razem z kodem, zachowuj noty copyright/SPDX w plikach źródłowych, zachowuj zawartość `NOTICE` i oznaczaj zmienione przez siebie pliki. Nie musisz wymieniać VIDI w UI ani marketingu twojego produktu; zobowiązanie dotyczy dystrybuowanego kodu. Nie możesz używać nazwy ani logo VIDI tak, jakby twój produkt był oficjalnym.
