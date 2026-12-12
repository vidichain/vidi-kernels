<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <strong>Slovenčina</strong> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> preklad synchronizovaný s `README.md` (anglický kánon), stav 2026-12-12.

# vidi-kernels — ťažobno-matematické kernele reťazca VIDI

`vidi-kernels` odpovedá na presne jednu otázku a odpovedá na ňu pre všetkých rovnako: **čo jedna ťažobná jednotka VIDI naozaj počíta?** Všetko ostatné v ekosystéme — miner, verifikátor uzla, nezávislý audítor — sa odvodzuje z definície, ktorá žije v tomto repozitári.

## 1. Základný koncept

VIDI je fair-launch coin, ktorého proof-of-work je **skutočná AI inferencia**: ťažobná jednotka spúšťa reálny int8 forward priechod jazykovým modelom na GPU a zásah je forward priechod, ktorého digest padne pod cieľ obtiažnosti siete.

Tento dizajn zostáva *spravodlivý* iba vtedy, keď je výpočet **bit-exact**: rovnaké vstupy musia dať rovnaké bity na GPU každého minera, na CPU verifikátora aj na reimplementácii audítora — po posledný bit. Bežná aritmetika s plávajúcou desatinou čiarkou na GPU to nedokáže sľúbiť (dva GPU môžu ten istý súčet zaokrúhliť odlišne). Preto je konsenzusová cesta tu **iba celočíselná**: váhy sú int8, aktivácie int16 s dynamickou skalou na tenzor, akumulácia beží v blokoch int32 splachovaných do int64, attention scores sú int64 a transcendentné funkcie pochádzajú z celočíselných vyhľadávacích tabuliek, ktoré sa **vypália v čase buildu** a pri každom štarte sa overujú odtlačkom sha256 — nesúlad odmietne štart namiesto hádania.

Tento repozitár je jediným zdrojom tej sémantickej pravdy, sebestačný: brána odtlačku tabuliek (`tables::verify_tables`, sha16 `fx_tables` je `c4ca085b62e6de28`), zmrazený Python oracle (`tools/repro/`; digest zmrazeného originálu `a413eb14ae7e6a51` je dôkazom pôvodu textu pred exportom a dodávané exportné súbory sú pribité bajt po bajte cez `tools/repro/SHA256SUMS`), KAT vektory, ktoré pribíjajú celočíselné primitívy, a potvrdenia bilancie v `tools/repro/report.json`.

## 2. Ako sa počíta jedna ťažobná jednotka

```
seed bloku ──► pow2-pcg64 (PCG64 + SeedSequence, celočíselný prenos)
                   │
                   ▼
        prompt tokeny (deterministické zo seedu)
                   │
                   ▼
   int8 forward priechod vrstvami modelu      ◄── jedna z troch
   (embed → [norm → GEMM → rope → attention →        implementácií:
    softmax → GEMM → residual] × N layers →          CPU referenca /
    final norm → lm head)                            WGSL referenca /
                   │                                 CUDA backend
                   ▼
        int64 logits ──► vzorkovanie + digest
                   │
                   ▼
        digest ≤ cieľ obtiažnosti ? ── zásah : bez zásahu
```

Každá šípka je celočíselná aritmetika s dokumentovaným zaokrúhľovaním. Verifikátor vezme ten istý seed, prejde tými istými šípkami a musí reprodukovať každý medzibit — tape po vrstve (reťaz sha256) a finálne logits sa porovnávajú bajt po bajte.

## 3. Štyri implementácie, jedna odpoveď

Ten istý forward priechod existuje štyrikrát a zámerne sa drží **identický**:

| implementácia | úloha | prečo existuje |
|---|---|---|
| `tools/repro/` (Python oracle) | zmrazená pravda, od ktorej niet odchýlky | pôvodný reťazec špecifikácie, zmrazený ako rozhodca; regeneruje aj všetky testové vektory z verejných váh |
| `crates/vidi-kernels-ref/` (Rust na CPU) | prenositeľná referencia | overí matematiku úplne bez GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | referenčná implementácia na GPU | spúšťa skutočný výpočet na mnohých výrobcov; rozhodca pri GPU tvrdeniach |
| `crates/kernels-cuda/` (NVIDIA) | ťažobný výkonnostný backend | to, čo mineri reálne bežia na hardvéri NVIDIA, rýchle cesty tensor-core |

„Trojstranná bilancia" je trvalá disciplína: oracle ↔ WGSL ↔ CUDA sa musia zhodnúť bit po bite na tých istých vstupoch a potvrdenia žijú v `tools/repro/report.json`. Backend, ktorý odchýli, je chyba, nie optimalizácia. WGSL zostáva referenčnou implementáciou a zálohou; CUDA je schválená ako výkonnostný backend na hardvéri NVIDIA (2026-11-17).

## 4. Odkiaľ prichádza miner

Produkčný miner **nie je písaný ručne proti tomuto repozitáru**: generátor (`tools/gen_mine_8b_net.py` v repozitári `vidi-mine`) mechanicky skladá `mine_8b_net` zo zmrazenej ťažobnej rozhodovacej slučky tohto repozitára plus chvost sieťového segmentu. Tento repozitár si ponecháva knižnice kernelov a úplnú sadu bináriek `mine_8b` / `decode` / `recon`; nástroje uzla, konsenzu a peňaženky žijú vo vlastnom pracovnom priestore.

## 5. Usporiadanie repozitára

| cesta | obsah |
|---|---|
| `crates/pow2-pcg64/` | bit-exact prenos numpy PCG64 + SeedSequence do Rustu (cesta odvodenia semena genesis promptu); iba celé čísla, overené cez KAT (`POW2_KAT`, 110 prípadov) |
| `crates/vidi-kernels-ref/` | **P0: referenčná implementácia na CPU (Rust)** — prenos 1:1 semantiky oracla (digest pins: `tools/repro/`); `tests/conformance.rs` zladí verejnú cestu regenerácie 8B bit po bite a, keď vygenerovaný balík chýba, vypíše presne chýbajúci súbor plus verejný príkaz na regeneráciu namiesto pádu (**PASS 2026-11-11** na referenčnom balíku s previazanými hlavami) |
| `crates/kernels-wgsl/` | **P1: prototyp WGSL/wgpu (Vulkan) → dokončená produkčná zostava** — **PASS end-to-end: tape 28/28 bit-exact + logits identické po bajt, 1s (CPU referencia 76.5s)**; trasovanie etáp `P1_TRACE=1`; profilovanie hodinami zariadenia po kernele `P1_PROFILE=1`; **produkčná optimalizácia gemm2 zapnutá predvolene (2026-11-12, A/B 7.7×, PASS bit-exact; `P1_GEMM2=0` sa vracia na porovnávací základ v1)** |
| `crates/wgpu-probe/` | prieskum predpokladov pre P1: schopnosti adaptéra RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL vylúčené — žiadne int64) |
| `crates/kernels-cuda/` | **CUDA výkonnostné backendy (NVIDIA GPU; rozmrazenie 2026-11-17)** — WGSL ostáva referenčnou implementáciou a zálohou; CUDA je ťažobný výkonnostný backend na hardvéri NVIDIA, iba celočíselné/tensor-core cesty, delenie do blokov po 512 prvkov, pretečenie zlyháva uzavretým spôsobom (fail-closed), trojstranná bilancia voči oraclu/WGSL, verzia toolkitu pribitá na vydanie. Záznam pôvodu: PASS end-to-end 2026-11-11 — tape 28/28 bit-exact + logits identické po bajt, 1.07s (4090, sm_89 cubin); trasovanie etáp `P2_TRACE=1`; požiadavky prostredia v hlavičke `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib priamo na nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | zdieľaná kotva ID promptu (384 tokenov, 3 KB), ktorú používa každý balík; samotný balík 0.6B bol z verejného stromu vyradený, takže verejnou kotvou zhody je `vectors/p0-8b/` |
| `vectors/p0-8b/` | **verejná kotva zhody (8B untied)** — regenerujte cez `tools/repro/gen_vectors_8b.py` z verejných váh `Qwen/Qwen3-8B-Base` (~33 GB váh, ~42 GB balík celkovo, neodovzdáva sa); `cargo test --release -p vidi-kernels-ref` ju zladí bit po bite |
| `vectors/p0-8b-n388/` | vektory triedy 8B vo variante `n=388` v tvare pre miner (rovnaké váhy ako `p0-8b`; líšia sa iba parametre súpravy vektorov) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vektory zhody 14B (cesta untied, 2026-11-12)** — vygenerované cez `gen_vectors_14b.py` (bezstratové rozšírenie bf16→f32 z safetensors); **tape oracle↔Rust 40/40 + logits PASS na úrovni bajtov** (príklad `p14b_route1`; ~74.3GB, neodovzdáva sa) |
| `tools/repro/` | **balík reprodukovateľnosti (verejný export zmrazenej Python reťaze)** — oracle + 4 generátory vektorov + tabuľky konštánt + `report.json` (meraný dôkazový artefakt W1/W2) + `SHA256SUMS`; regenerujte vektory z verejných váh HF a zladite bit-exact |

## 6. Rýchly štart

**Overte matematiku (bez GPU)** — regenerujte verejný balík 8B a potom spustite bránu zhody:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Kritériá prechodu: balík váh identický po bajt na tenzor + tape x_i po vrstve (reťaz sha256[:16]) bit-exact + int64
logits identické po bajt. Upozornenie na zdroje: keď je materiál už na disku, zladenie načíta celý ~33 GB f32 blob A
vybuduje jeho rozšírenú kópiu f64 — pamäť kulminuje okolo ~100 GB, takže to spúšťajte na stroji s toľkým voľným RAM.
Ak materiál chýba, test vypíše presne, ktorý súbor chýba, a verejný
príkaz na regeneráciu namiesto pádu; ak adresár balíka existuje, ale je neúplný, padá hlasno (čiastočný balík nesmie nikdy prejsť). Plné inštrukcie k premenným prostredia a krokom, vrátane reprodukcie
ťažobnej formy bez modelu, sú v `tools/repro/README.md`.

**Skontrolujte GPU backend (offline, bez siete)** — CUDA crate dodáva malé kontrolné binárky, ktoré zlyhávajú uzavreto:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` sám spúšťa štartovací KAT (kotvy tape + digest logits) pri každom načítaní, v režime, ktorý vyberie prostredie — poškodený balík či tabuľka nemôžu prejsť potichu.

**Ťažte** — miner sa skladá v repozitári `vidi-mine` zo zmrazenej rozhodovacej slučky tohto repozitára; na nastavenie poolu pozrite ten repozitár. Na hardvéri NVIDIA je ťažobnou cestou CUDA backend; režim streamovania vrstiev (`VRAM_LAYER_STREAM=1`, s voliteľnými `VRAM_LOGITS_I32=1` a
`VRAM_LAYER_HOST=pread`) znižuje ťažobný pracovný súbor na niekoľko GiB VRAM
(merané: 2,576 MiB na proces, stream+pread, na produkčnom balíku) za skromnú cenu času na jednotku, kým predvolený rezidentný režim potrebuje ~10.4 GiB.

**Učte sa trasovaním** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(trasovanie etáp WGSL/CUDA) vypisujú hodnoty sha256[:16] po etape, ktoré možno porovnávať medzi implementáciami; `P1_PROFILE=1` / `P3_PROFILE=1` hlásia čas zariadenia po kernele.

## 7. Kľúčové invarianty (čítajte predtým, než čokoľvek dotknete)

1. **Celočíselný konsenzusový výpočet.** fp/f64 sa objavuje iba na dokumentovaných hraniciach kvantizácie a
   rescale, zrkadlené v oraclu a pribité kotvami — nikdy vnútri aritmetiky vrstiev.
2. **Vypálené tabuľky + odtlačok, ktorý zlyháva uzavreto.** Nelineárne operátory čítajú celočíselné tabuľky;
   `verify_tables` znova odvodí odtlačok tabuľky pri každej vstupnej ploche a pri nesúlade odmietne štart.
3. **Štrukturálne pretečenie = odmietnutie; saturácia rozsahu hodnôt = pritlačenie** (počítané a hlásené).
   Pretečenie nikdy nespadne potichu.
4. **Bit-exactnosť nie je predmetom vyjednávania.** Každý backend, ktorý odchýli od oracla o jeden bit, je pokazený, akokoľvek rýchly.

## 8. Merané výsledky

**Stav P0 (hlboko v noci 2026-11-11): PASS** — 197 tenzorov + gains identické po bajt / tape 28 vrstiev bit-exact /
logits identické po bajt (76.5s release). CPU referencia je prenos 1:1 zmrazeného oracla v `tools/repro/`
(dodávaný exportný súbor je pribitý cez `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` je digestom pôvodu zmrazeného originálu pred exportom). Pomôcka pri ladení: `P0_TRACE=1` vypíše sha256[:16] po etape pre vrstvu 0 (porovnajte s
etapovým trasovaním na strane oracla z toho istého oracla).

**Stav P2 (hlboko v noci 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (hostiteľ Windows: nvcc ≥12.8 +
vcvars64; 4090 beží sm_89 cubin). tape 28/28 bit-exact / logits identické po bajt (1.07s); `P2_TRACE=1`
vypíše hashe etáp L0/L10 (rovnaká tabuľka ako kotvy P1).

**Stav P3 (hlboko v noci 2026-11-11): PASS (uzavreté na oboch GPU)** — 4090 (Ada/sm_89) udržaných 153 tok/s
(150W stena výkonu) proti 5070 (Blackwell/sm_120) udržaných 150 tok/s (bez steny), Δ1.7%; end-to-end + kotvy
identické na oboch stranách (hostiteľ GPU Linux: nvcc 12.9 poskladaný bez sudo). build.rs je teraz multiplatformový
(`#[cfg]`-rozdelené spawn_nvcc; Linux spúšťa nvcc priamo a linkuje stuby). Všetky štyri kroky C6 sú uzavreté a
**viazanie zostavy kernelov je konečné: WGSL, čistý Rust wgpu** (tento crate je zmrazený ako overovateľ krížovej
bilancie trojstranej kotvy; prekonané 2026-11-17 — CUDA je teraz schválený NVIDIA výkonnostný backend vedľa
WGSL, ktorý ostáva referenčnou implementáciou a zálohou). **Profilovanie P3_PROFILE (akceptačný nástroj krížového
overovateľa)**: `P3_BENCH=1 P3_PROFILE=1` ukazujú gemm ovládajúcu čas zariadenia s malou bublinou spustenia
(spúšťacia hranica vylúčená; čisté výpočtové úzke hrdlo). Variabilita stavu napájania medzi behmi sa
rozprestiera do širokého pásma tok/s.
**Produkčná optimalizácia WGSL = optimalizovať len GEMM.** Meraný artefakt Route-1:
`cargo run --release -p vidi-kernels-ref --example route1_bench` (krivka prehrávania chvosta porovnaná bod po bode
bit-exact; vstupné body motora `replay_tail`/`forward_snapshots`, strážené regresiou zhody).

**Produkčná optimalizácia gemm2 (2026-11-12, prvý cieľ W2): PASS bit-exact + A/B 7.7×** — zapnutá predvolene;
`P1_GEMM2=0` sa vracia na porovnávací základ v1 (sémantická cesta v1 je nedotknutá). Dizajn: ① váhy
pakované k-major ako 4×i8 (32× zosilnenie sektora + 4× bajtové zosilnenie vynulované; uploady ÷4); ② i32
multiply-accumulate vo vnútri kontraktného oboru s flushom okna i64 (režim 0: všetkých 512 blokov ostáva i32 s nulovým pretečením = dôkaz hranice bloku §4.1 špecifikácie; režim 3: WIN=8 + brána amax, okienkované v obore / i64 mimo oboru,
zjednotenie = §4.2 plný obor bez sémantickej hranice; režimy 1/2: i64 aktivácie držia svoje súčiny v i64); ③ rb-major /
t-minor mapovanie mrie (slová váh lm získavajú opätovné L2 využitie cez t). A/B v tej istej relácii (hodiny zariadenia): gemm 7.7×,
kernel_sum celého pipeline 4.0×.

**Druhý cieľ (2026-11-12): norm2/softmax2/q16amax2 + okno scores i32, všetko PASS bit-exact** — norm 25× /
softmax 14× / q16amax 19×; okno scores získalo len −7% (násobenie nie je úzke hrdlo; rozhadzujúce
q/k čítania dominujú → ďalší cieľ: dlaždicový prepis). Absolútne časy na kolo z kôl presýtených profilovacou štrbinou sú
neplatné podľa `report.json`; pomery ostávajú platné.

**gemm2 v3 hĺbkový rozbor (2026-11-12): 4 výstupy/lane + okno bez počítadla, PASS bit-exact** — m0 2.17×,
lm 3.10× (počítadlo na súčin WIN=8 potvrdené ako vinník lm); i64 cesty (m1/m2) nechávajú svoje
súčiny v i64.

**Číslo plného rozsahu (po oprave profilovacej štrbiny): v1 1947 ms → 82 ms = 23.7×** (gemm celkovo 1826→63ms = 29×).
⚠ Oprava: starý `PROF_SLOTS=1024` náhodou zodpovedal 512 spusteniam a potichu odhadol chvost
(vrátane lm) — skoršie čísla boli sumy odrezané po predponu; pomery stále platia, absolútne hodnoty sledujú číslo plného rozsahu. **Uzatváracie kusy optimalizačnej fázy**: `scores2` (16×16 dlaždice v zdieľanej
pamäti + 4cestné ILP, 27.4→4.48ms) + `gemm2i` (špecializovaný vstup pre režimy 1/2: varianta i64 4-out zdvihla
tlak registrov gemm2 celého kernela a tlačila lm do +40% regresie; chytené pri meraní, vstupy boli rozdelené, aby sa izolovalo → lm 14.44ms; tvrdý kontrakt HD==128 sa vracia na v1). Pribíjanie shaderov je mechanické: `tests/shader_pins.rs` pribíja literály COMMON/SHADERS po súbore
(`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`) a každá recon binárka pribíja plné sha16 hostiteľského súboru (`PINNED_MAINRS_FP`) — úprava shadera alebo hostiteľa bez opätovného pribitia v tom istom commite zlyhá pri štarte. Zostávajúce horúce miesta: wsum a m0 (staging po k-dimenzii).

### Tvrdé dáta C6 (WGSL/wgpu 0.20 · Vulkan/4090, merané 2026-11-11)

> Poznámka k zostave (2026-12-03): hostiteľská zostava sa odvtedy presunula
> na wgpu/naga **30.0.2** po migrácii host-API na wgpu-30; čísla nižšie sú
> merania éry 0.20 a odoslané shadery naďalej nasledujú tú istú
> bit-field vrstvu, znova potvrdenú bit-exact na wgpu 30.

1. **Éra naga 0.20: násobenie f64 je bit-exact, sčítanie f64 stráca presnosť** — `v=(w8·s)·GAIN` sedí na bitové
   vzory CPU bit po bite; zaokrúhľovanie magickým číslom `(m+2^52)-2^52` na GPU padá (-52.88→-52).
   **Záver: sémantika f64 vo vnútri WGSL sa nesmie opierať o sčítanie**.
2. **Oprava = dekompozícia do u64 bitových polí s round-half-even** (manipulácia bitov IEEE-double, čisto celočíselná,
   nulová závislosť na sčítaní f64, prenositeľná medzi backendmi) — dokázaná end-to-end v P1.
3. **Vstavaná konverzia naga f64→f32 orezáva** (správne zaokrúhlená `cvt_f64_f32` musí byť
   bit-field implementácia); **tolerancia Vulkan FDiv ~2.5ulp** (delenie f32 potrebuje bit-field implementáciu
   `div_f32`: i64 celočíselné delenie mantisov + guard/sticky zaokrúhlenie round-half-even + exponent na dve vetvy).
4. **Celočíselné pasce naga**: i64 `%` nesprávne obsluhuje negatívne operandy (zvyšok budujte z orezávajúceho
   delenia); u64 delenie/násobenie nespoľahlivé (používajte i64 v nezápornom obore); počty posunov ≥
   bitovej šírky sa wrapujú (rne potrebuje strážca šírky).
5. Syntaktické pasce éry naga 0.20 (zaznamenané pod naga 0.20; odoslané shadery im naďalej nasledujú): žiadna direktíva `enable`; žiadne 64-bitové literály (u64 konštanty sa skladajú ako
   `u64(0x80000000u)<<32`); počty posunov u64 musia byť u32; uniformný adresový priestor odmieta f64 (používajte storage);
   vstavané min/max nerobí konverziu abstraktného literálu.
6. Matica backendov: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=žiadne INT64/F64; OpenGL=storage buffer obmedzený na 16.

### C6 krížová kontrola: CUDA strana (nvcc 13.4 · 4090, merané 2026-11-11)

1. S `--fmad=false` plus predvolenými `--prec-div=true --ftz=false` sa plávajúca čiarka CUDA riadi podľa IEEE 754:
   `rint()` je round-half-even a delenie f32 aj konverzia f64→f32 sa zaokrúhľujú správne — **žiadna zo šiestich naga
   pasci vyššie nepotrebuje emuláciu bitových polí**; kvarteto bitových polí rne/div/cvt z WGSL strany
   na CUDA strane klesá na nulu a kód zariadenia môže používať natívnu aritmetiku priamo a zostať bit-exact (jadrný nákladový rozdiel medzi
   oboma cestami).
2. Štyri inžinierske pasce (detaily v registri hashov špecifikácie, sekcia P2): ① `cmd /C` potrebuje `raw_arg` (escapovanie
   úvodzoviek v `args()` zlyháva potichu); ② CUDA 13.x `cuda.lib` nenosí `__imp_cu*` (shim knižnica) → FFI
   používa `kind="raw-dylib"` priamo na nvcuda.dll; ③ `-cubin` zakazuje viacero príznakov `-gencode` → jeden cubin na
   architektúru, hostiteľ vyberá podľa výpočtovej schopnosti uzavrete (fail-closed); ④ nvcc číta súbory .cu ako codepage 936 a
   UTF-8 komentár, ktorého posledný bajt je 0x5C, prehltne nový riadok → **`.cu` zdroje musia byť čisté ASCII**.
3. Lokálny build.rs je vetva pre Windows (vcvars/raw_arg); cesta buildu na hostiteľovi Linux sa dodala s P3.

## 9. Rýchly prehľad sémantických pascí (povinné čítanie pre implementátorov; detaily v špecifikácii §3/§4.2)

1. Delenie q16 dynamického kroku beží v skutočnosti v **fp32** (`round_f32(f32(t)/f32(step))`) — nie f64;
2. Tabuľka skrátenia GAIN: down_proj **bez delenia** / o_proj jedno `/GAIN` / lm jedno `/GAIN`;
3. `round` je vždy half-to-even (samostatné implementácie magickým číslom pre f64/f32, pozri `quant.rs`);
4. freqs / sqrt_hd sú zapečené do manifestu vektorov pri builde; nulová závislosť na pow za behu;
5. Štrukturálne pretečenie (hranica bloku) = odmietnutie; saturácia rozsahu hodnôt = pritlačenie (počítané a hlásené).

## Licencia

Apache-2.0 — pozri [`LICENSE`](LICENSE).

**Ak tento kód používate**, Apache-2.0 vám umožňuje ho používať, upravovať a ďalej šíriť
— vrátane uzavretého softvéru a komerčných produktov — bez publikovania vlastných
zmien. Na oplátku udržujte uvedenie autora viditeľné: dodávajte
[`LICENSE`](LICENSE) spolu s kódom, udržujte copyright/SPDX upozornenia v
zdrojových súboroch, udržujte obsah `NOTICE` a označte súbory, ktoré ste zmenili. Nemusíte
uvádzať VIDI v UI alebo marketingu svojho produktu; povinnosť
sa viaže na distribúciu kódu. Nesmiete používať meno alebo logo VIDI, akoby bol
váš produkt oficiálny.
