<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <strong>Hrvatski</strong> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> prijevod sinkroniziran sa `README.md` (engleski kanon), stanje 2026-12-12.

# vidi-kernels — rudarski-matematički kerneli VIDI lanca

`vidi-kernels` odgovara na točno jedno pitanje i odgovara na njega svima na isti način: **što jedna jedinica rudarenja VIDI-ja zapravo računa?** Sve ostalo u ekosustavu — rudar, provjeritelj čvora, neovisni revizor — izvodi se iz definicije koja živi u ovom repozitoriju.

## 1. Osnovni koncept

VIDI je coin s poštenim lansiranjem čiji je proof-of-work **stvarna AI inferencija**: rudarska jedinica izvodi stvarni int8 prolaz naprijed jezičnog modela na GPU-u, i pogodak je prolaz naprijed čiji digest padne ispod cilja težine mreže.

Taj dizajn ostaje *pošten* samo ako je račun **bit-exact**: isti ulazi moraju dati iste bitove na GPU-u svakog rudara, na CPU-u provjeritelja i na ponovnoj implementaciji revizora — do posljednjeg bita. Obična aritmetika plutajuće točke na GPU-u to ne može obećati (dva GPU-a mogu isti zbroj zaokružiti različito). Zato je ovdje put konsenzusa **samo cijeli brojevi**: težine su int8, aktivacije int16 s dinamičkom skalom po tenzoru, akumulacija teče u blokovima int32 ispiranim u int64, scores pažnje su int64, a transcendentalne funkcije dolaze iz cjelobrojnih tablica pretraživanja koje se **peku u vrijeme builda** i ovjeravaju sha256 otiskom pri svakom pokretanju — nepodudaranje odbija pokretanje umjesto nagađanja.

Ovaj repozitorij je jedini izvor te semantičke istine, samodovoljan: prolaz otiska tablica (`tables::verify_tables`, sha16 od `fx_tables` je `c4ca085b62e6de28`), zamrznuti Python oracle (`tools/repro/`; digest zamrznutog izvornika `a413eb14ae7e6a51` dokaz je podrijetla teksta prije izvoza, a isporučene izvezene datoteke pribijene su bajt-po-bajt putem `tools/repro/SHA256SUMS`), KAT vektori koji pribijaju cjelobrojne primitivi, i potvrde usklađivanja u `tools/repro/report.json`.

## 2. Kako se računa jedna rudarska jedinica

```
sjeme bloka ──► pow2-pcg64 (PCG64 + SeedSequence, cjelobrojni prijenos)
                   │
                   ▼
        tokeni prompta (deterministički iz sjemena)
                   │
                   ▼
   int8 prolaz naprijed kroz slojeve modela      ◄── jedna od tri
   (embed → [norm → GEMM → rope → attention →        implementacije:
    softmax → GEMM → residual] × N layers →          CPU referenca /
    final norm → lm head)                            WGSL referenca /
                   │                                 CUDA pozadina
                   ▼
        int64 logits ──► uzorkovanje + digest
                   │
                   ▼
        digest ≤ cilj težine ? ── pogodak : nema pogotka
```

Svaka strelica je cjelobrojna aritmetika s dokumentiranim zaokruživanjem. Provjeritelj uzima isto sjeme, prolazi istim strelicama i mora reproducirati svaki međubit — tape po sloju (lanac sha256) i konačne logits uspoređuju se bajt po bajt.

## 3. Četiri implementacije, jedan odgovor

Isti prolaz naprijed postoji četiri puta, i namjerno se drže **identičnima**:

| implementacija | uloga | zašto postoji |
|---|---|---|
| `tools/repro/` (Python oracle) | zamrznuta istina od koje nema odstupanja | izvorni lanac specifikacije, zamrznut kao sudac; regenerira i sve testne vektore iz javnih težina |
| `crates/vidi-kernels-ref/` (Rust na CPU-u) | prijenosna referenca | ovjerava matematiku bez ikakva GPU-a (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | referentna implementacija na GPU-u | izvodi pravi račun na mnogim proizvođačima; sudac za GPU tvrdnje |
| `crates/kernels-cuda/` (NVIDIA) | rudarska pozadina za performanse | što rudari stvarno izvode na NVIDIA hardveru, tensor-core brzi putovi |

„Trostruko usklađivanje" je stalna disciplina: oracle ↔ WGSL ↔ CUDA moraju se slagati bit-po-bit na istim ulazima, a potvrde žive u `tools/repro/report.json`. Pozadina koja odrine je pogreška, ne optimizacija. WGSL ostaje referentna implementacija i rezerva; CUDA odobrena je kao pozadina za performanse na NVIDIA hardveru (2026-11-17).

## 4. Odakle dolazi rudar

Produkcijski rudar **nije ručno pisan protiv ovog repozitorija**: generator (`tools/gen_mine_8b_net.py` u repozitoriju `vidi-mine`) mehanički sastavlja `mine_8b_net` iz zamrznute rudarske ocjene ovog repozitorija plus rep mrežnog segmenta. Ovaj repozitorij čuva kernel biblioteke i puni skup binara `mine_8b` / `decode` / `recon`; alati za čvor, konsenzus i novčanik žive u vlastitom radnom prostoru.

## 5. Raspored repozitorija

| put | sadržaj |
|---|---|
| `crates/pow2-pcg64/` | bit-exact Rust prijenos numpy PCG64 + SeedSequence (put izvođenja sjemena genesis prompta); samo cijeli brojevi, ovjereno KAT-om (`POW2_KAT`, 110 slučajeva) |
| `crates/vidi-kernels-ref/` | **P0: referentna implementacija na CPU-u (Rust)** — prijenos 1:1 semantike zamrznutog oracla (digest pribija: `tools/repro/`); `tests/conformance.rs` usklađuje javni put regeneracije 8B bit-po-bit, a kad generirani paket nedostaje, ispisuje točno koja datoteka fali plus javnu naredbu regeneracije umjesto pada (**PASS 2026-11-11** na referentnom paketu s vezanim glavama) |
| `crates/kernels-wgsl/` | **P1: prototip WGSL/wgpu (Vulkan) → dovršena produkcijska stog** — **PASS od početka do kraja: tape 28/28 bit-exact + logits identični po bajt, 1s (CPU referenca 76.5s)**; praćenje etapa `P1_TRACE=1`; profiliranje satom uređaja po kernelu `P1_PROFILE=1`; **produkcijska optimizacija gemm2 uključena prema zadanim postavkama (2026-11-12, A/B 7.7×, PASS bit-exact; `P1_GEMM2=0` vraća se na usporednu v1 bazu)** |
| `crates/wgpu-probe/` | pretpostavka za P1: pregled mogućnosti adaptera RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL isključeni — nema int64) |
| `crates/kernels-cuda/` | **CUDA pozadina za performanse (NVIDIA GPU; odleđivanje 2026-11-17)** — WGSL ostaje referentna implementacija i rezervni put; CUDA je rudarska pozadina za performanse na NVIDIA hardveru, samo cijelo-brojne/tensor-core putove, komadanje u blokove od 512 elemenata, preljev zatajuje zatvoreno (fail-closed), trostruko usklađivanje protiv oracla/WGSL, verzija toolkita pribijena po izdanju. Zapis podrijetla: PASS od početka do kraja 2026-11-11 — tape 28/28 bit-exact + logits identični po bajt, 1.07s (4090, sm_89 cubin); praćenje etapa `P2_TRACE=1`; zahtjevi okoline u zaglavlju `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib izravno na nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | zajednički sidro ID-jeva prompta (384 tokena, 3 KB) koje koristi svaki paket; sam paket 0.6B povučen je iz javnog stabla, pa je javno sidro sukladnosti `vectors/p0-8b/` |
| `vectors/p0-8b/` | **javno sidro sukladnosti (8B untied)** — regenerirajte s `tools/repro/gen_vectors_8b.py` iz javnih težina `Qwen/Qwen3-8B-Base` (~33 GB težina, ukupno ~42 GB paket, ne predaje se); `cargo test --release -p vidi-kernels-ref` usklađuje ga bit-po-bit |
| `vectors/p0-8b-n388/` | vektori klase 8B u varijanti `n=388` rudarskog oblika (iste težine kao `p0-8b`; razlikuju se samo parametri skupa vektora) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vektori sukladnosti 14B (untied put, 2026-11-12)** — generirani s `gen_vectors_14b.py` (bezgubitno širenje bf16→f32 iz safetensors); **tape oracle↔Rust 40/40 + logits PASS na razini bajta** (primjer `p14b_route1`; ~74.3GB, ne predaje se) |
| `tools/repro/` | **paket ponovljivosti (javni izvoz zamrznutog Python lanca)** — oracle + 4 generatora vektora + tablice konstanti + `report.json` (izmjereni dokazni artefakt W1/W2) + `SHA256SUMS`; regenerirajte vektore iz javnih HF težina i uskladite bit-exact |

## 6. Brzi početak

**Ovjerite matematiku (bez GPU-a)** — regenerirajte javni 8B paket, a zatim pokrenite prolaz sukladnosti:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Mjerila prolaza: paket težina identičan po bajt po tenzoru + tape x_i po sloju (lanac sha256[:16]) bit-exact + int64
logits identične po bajt. Pažnja na resurse: jednom kad je materijal na disku, usklađivanje učitava cijelu f32 masu od ~33 GB I gradi njezinu proširenu f64 kopiju — memorija doseže vrh oko ~100 GB, pa to pokrenite na stroju s toliko slobodnog RAM-a. Ako materijal nedostaje, test ispisuje točno koja datoteka fali i javnu
naredbu regeneracije umjesto pada; ako direktorij paketa postoji ali je nepotpun, pada glasno (djelomični paket nikad ne smije proći). Puna uputstva za varijable okoline i korake, uključujući reprodukciju
rudarskog oblika bez modela, su u `tools/repro/README.md`.

**Provjerite GPU pozadinu (izvan mreže, bez mreže)** — CUDA crate dolazi s malim provjernim binarima koji zatajuju zatvoreno:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` sam pokreće startup KAT (sidra tape + digest logits) pri svakom učitavanju, u modu koji okolina odabere — oštećen paket ili tablica ne može proći u tišini.

**Rudarite** — rudar se sastavlja u repozitoriju `vidi-mine` iz zamrznute ocjene ovog repozitorija; za postavu poola vidite taj repozitorij. Na NVIDIA hardveru rudarski je put CUDA pozadina; mod strujanja slojeva (`VRAM_LAYER_STREAM=1`, uz izborne `VRAM_LOGITS_I32=1` i
`VRAM_LAYER_HOST=pread`) spušta rudarski radni skup na nekoliko GiB VRAM-a
(izmjereno: 2,576 MiB po procesu, stream+pread, na produkcijskom paketu) uz skroman trošak vremena po jedinici, dok zadani rezidentni mod treba ~10.4 GiB.

**Učite praćenjem** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(praćenje etapa WGSL/CUDA) ispisuju sha256[:16] vrijednosti po etapi koje možete usporediti među implementacijama; `P1_PROFILE=1` / `P3_PROFILE=1` izvještavaju o vremenu uređaja po kernelu.

## 7. Ključne invarijante (pročitajte prije diranja ičega)

1. **Cjelobrojni konsenzusni račun.** fp/f64 pojavljuje se samo na dokumentiranim granicama kvantizacije i
   rescale, zrcaljen u oraclu i pribijen sidrima — nikad unutar aritmetike slojeva.
2. **Pečene tablice + otisak koji zatajuje zatvoreno.** Nelinearni operatori čitaju cjelobrojne tablice;
   `verify_tables` ponovno izvodi otisak tablice na svakoj ulaznoj površini i odbija pokretanje pri nepodudaranju.
3. **Strukturalni preljev = odbijanje; saturacija raspona vrijednosti = stiskanje** (broji se i prijavljuje).
   Preljev nikad ne degradira u tišini.
4. **Bit-exactnost nije predmet pregovora.** Svaka pozadina koja odstupa od oracla za jedan bit je slomljena, koliko god bila brza.

## 8. Izmjerene rezultati

**P0 status (duboko u noć 2026-11-11): PASS** — 197 tenzora + dobiti identične po bajt / tape od 28 slojeva bit-exact /
logits identične po bajt (76.5s release). CPU referenca je prijenos 1:1 javnog oracla u `tools/repro/`
(digest zamrznutog izvornika `a413eb14ae7e6a51` dokaz je podrijetla teksta prije izvoza; isporučene izvezene datoteke pribijene su bajt-po-bajt putem `tools/repro/SHA256SUMS`). Pomagalo za ispravljanje pogrešaka: `P0_TRACE=1` ispisuje sha256[:16] po etapi za sloj 0 (usporedite s
oracle praćenjem etapa s istog javnog oracla).

**P2 status (duboko u noć 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (Windows domaćin: nvcc ≥12.8 +
vcvars64; 4090 pokreće sm_89 cubin). tape 28/28 bit-exact / logits identične po bajt (1.07s); `P2_TRACE=1`
ispisuje hashe etapa L0/L10 (ista tablica kao P1 sidra).

**P3 status (duboko u noć 2026-11-11): PASS (zatvoreno na oba GPU-a)** — 4090 (Ada/sm_89) održanih 153 tok/s
(150W zid snage) protiv 5070 (Blackwell/sm_120) održanih 150 tok/s (bez zida), Δ1.7%; od početka do kraja + sidra
identični na obje strane (Linux GPU domaćin: nvcc 12.9 sastavljen bez sudo). build.rs je sada unakrsno-platformski
(`#[cfg]`-razdvojeno spawn_nvcc; Linux pokreće nvcc izravno i povezuje stubs). Sva četiri C6 koraka zatvorena su, a
**vezanje stoga kernela konačno je: WGSL, čisti Rust wgpu** (ovaj crate zamrznut je kao provjeritelj unakrsne
usklade trostrukog sidra; prevladano 2026-11-17 — CUDA je sada odobrena NVIDIA pozadina za performanse uz
WGSL, koja ostaje referentna implementacija i rezerva). **P3_PROFILE profiliranje (prihvatni alat unakrsnog
provjeritelja)**: `P3_BENCH=1 P3_PROFILE=1` pokazuju gemm koja dominira vremenom uređaja uz mali mjehur pokretanja
(mjehur pokretanja isključen; čisto računsko usko grlo). Varijacija stanja snage između izvođenja prelazi
širok tok/s pojas.
**Produkcijska optimizacija WGSL-a = optimizirati samo GEMM.** Izmjereni artefakt Route-1:
`cargo run --release -p vidi-kernels-ref --example route1_bench` (krivulja ponovne projekcije repa uspoređena točku-po-točku
bit-exact; ulazne točke motora `replay_tail`/`forward_snapshots`, zaštićene regresijom sukladnosti).

**Produkcijska optimizacija gemm2 (2026-11-12, prvi W2 cilj): PASS bit-exact + A/B 7.7×** — uključeno prema zadanim
postavkama; `P1_GEMM2=0` vraća se na usporednu v1 bazu (v1 semantički put netaknut). Dizajn: ① težine
spakovane k-major kao 4×i8 (32× pojačanje sektora + 4× pojačanje po bajtu poništeno; prijenosi ÷4); ② i32
množenje-akumulacija unutar ugovornog domena s i64 ispiranjem prozora (režim 0: svih 512 blokova ostaje i32 s nultim preljevom = dokaz granice bloka §4.1 specifikacije; režim 3: WIN=8 + amax kapija, unutar domena u prozoru / i64 izvan domena,
unija = §4.2 puni domen bez semantičke granice; režimi 1/2: i64 aktivacije drže proizvode u i64); ③ rb-major /
t-minor mapiranje rešetke (lm težinske riječi dobivaju L2 ponovnu upotrebu preko t). A/B iste sesije (sat uređaja): gemm 7.7×,
kernel_sum punog cjevovoda 4.0×.

**Drugi cilj (2026-11-12): norm2/softmax2/q16amax2 + scores i32 prozor, sve PASS bit-exact** — norm 25× /
softmax 14× / q16amax 19×; scores prozor dobio je samo −7% (množenje nije usko grlo; raštrkana
q/k čitanja dominiraju → sljedeći cilj: popločani prepis). Apsolutna vremena po krugu iz krugova zasićenih mjerima su
ništavna po `report.json`; omjeri ostaju valjani.

**gemm2 v3 dubinska analiza (2026-11-12): 4 izlaza/lane + prozor bez brojača, PASS bit-exact** — m0 2.17×,
lm 3.10× (brojač po proizvodu WIN=8 potvrđen kao krivac lm-a); i64 putovi (m1/m2) drže svoje
proizvode u i64.

**Brojka punog obsega (nakon popravka mjernog proreza): v1 1947 ms → 82 ms = 23.7×** (ukupno gemm 1826→63ms = 29×).
⚠ Ispravak: stari `PROF_SLOTS=1024` slučajno je bio jednak 512 pokretanja i tiho odbacio je rep
(uključujući lm) — ranije brojke bile su zbroji odsječeni na predmetku; omjeri još vrijede, apsolutne vrijednosti prate brojku punog obsega. **Završni dijelovi faze optimizacije**: `scores2` (16×16 pločice u zajedničkoj
memoriji + 4-kraki ILP, 27.4→4.48ms) + `gemm2i` (posvećen ulaz za režime 1/2: i64 4-out varijanta podigla je
tlak registara gemm2 cijelog kernela i gurnula lm u +40% regresiju; uhvaćeno u mjerenju, ulazi su podijeljeni da se izolira → lm 14.44ms; tvrdi ugovor HD==128 vraća se na v1). Pribijanje shadera mehaničko je: `tests/shader_pins.rs` pribija COMMON/SHADERS literale po datoteci (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), a svaki recon binar pribiva puni sha16 datoteke domaćina (`PINNED_MAINRS_FP`) — izmjena shadera ili domaćina bez ponovnoga pribijanja u istom commitu pada pri pokretanju. Preostale vruće točke: wsum i m0 (staging po k-dimenziji).

### Tvrda C6 podaci (WGSL/wgpu 0.20 · Vulkan/4090, izmjereno 2026-11-11)

> Napomena o stogu (2026-12-03): domaćinski stog od tada preseljen je na
> wgpu/naga **30.0.2** nakon migracije host-API-ja na wgpu-30; brojke dolje
> su mjerenja iz razdoblja 0.20, a isporučeni shaderi i dalje slijede isti
> bit-field sloj, ponovno ovjeren bit-exact na wgpu 30.

1. **Razdoblje naga 0.20: množenje f64 je bit-exact, zbrajanje f64 gubi preciznost** — `v=(w8·s)·GAIN` podudara
   bit-obrazce CPU-a bit-po-bit; zaokruživanje magičnim brojem `(m+2^52)-2^52` pada na GPU (-52.88→-52).
   **Zaključak: f64 semantika unutar WGSL-a ne smije se oslanjati na zbrajanje**.
2. **Popravak = dekompozicija u u64 bit-polja s zaokruživanjem parnog pola (round-half-even)** (bit-manipulacija IEEE-double, čisto cijelobrojno,
   nulte ovisnosti o zbrajanju f64, prenosivo između pozadina) — dokazano od početka do kraja u P1.
3. **Ugrađena konverzija nage f64→f32 skraćuje** (pravilno zaokružena `cvt_f64_f32` mora biti
   bit-field implementacija); **tolerancija Vulkan FDiv-a ~2.5ulp** (dijeljenje f32 treba bit-field implementaciju
   `div_f32`: i64 cjelobrojno dijeljenje mantisa + guard/sticky zaokruživanje parnog pola + eksponent u dvije grane).
4. **Cjelobrojne zamke nage**: i64 `%` pogrešno rukuje negativnim operandima (izvodite ostatak iz odsjecajuće
   diobe); u64 dijeljenje/množenje nepouzdano (koristite i64 u nenegativnom domenu); brojači pomaka ≥
   širine bita prelamaju (rne treba čuvar širine).
5. Sintaksne zamke razdoblja nage 0.20 (zabilježene pod naga 0.20; isporučeni shaderi ih i dalje slijede): nema direktive `enable`; nema 64-bitnih literala (u64 konstante se sastavljaju kao
   `u64(0x80000000u)<<32`); brojači pomaka u64 moraju biti u32; uniformni adresni prostor odbija f64 (koristite storage);
   ugrađeni min/max ne radi pretvorbu apstraktnog literala.
6. Matrica pozadina: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=nema INT64/F64; OpenGL=storage buffer ograničen na 16.

### C6 unakrsna provjera: CUDA strana (nvcc 13.4 · 4090, izmjereno 2026-11-11)

1. S `--fmad=false` uz zadane `--prec-div=true --ftz=false`, plutajuća točka CUDA-a slijedi IEEE 754:
   `rint()` je zaokruživanje parnog pola, a dijeljenje f32 i konverzija f64→f32 pravilno zaokružuju — **nijedna od šest naga
   zamki gore ne treba bit-field emulaciju**; kvartet bit-polja rne/div/cvt s WGSL strane pada na nulu na
   CUDA strani, a kôd uređaja smije rabiti izvornu aritmetiku izravno i ostati bit-exact (glavni troškovni jaz između
   dva puta).
2. Četiri inženjerske zamke (detalji u registru hasha specifikacije, odjeljak P2): ① `cmd /C` traži `raw_arg` (izbjegavanje
   navodnika u `args()` propada u tišini); ② CUDA 13.x `cuda.lib` ne nosi `__imp_cu*` (shim biblioteka) → FFI
   koristi `kind="raw-dylib"` izravno na nvcuda.dll; ③ `-cubin` zabranjuje višestruke `-gencode` zastavice → jedan cubin po
   arhitekturi, domaćin bira po računskoj sposobnosti zatvoreno (fail-closed); ④ nvcc čita .cu datoteke kao codepage 936, a
   UTF-8 komentar čiji je zadnji bajt 0x5C proguta novi red → **`.cu` izvori moraju biti čisti ASCII**.
3. Lokalni build.rs je Windows grana (vcvars/raw_arg); put izgradnje za Linux domaćina isporučen je s P3.

## 9. Brzi pregled semantičkih zamki (obvezno čitanje za implementatore; detalji u §3/§4.2 specifikacije)

1. Dijeljenje q16 dinamičkog koraka zapravo teče u **fp32** (`round_f32(f32(t)/f32(step))`) — ne f64;
2. Tablica skraćivanja GAIN-a: down_proj **bez dijeljenja** / o_proj jedno `/GAIN` / lm jedno `/GAIN`;
3. `round` je uvijek prema parnom polu (odvojene implementacije magičnim brojem za f64/f32, vidi `quant.rs`);
4. freqs / sqrt_hd zapečeni su u manifest vektora prilikom izgradnje; nula ovisnosti o pow u vremenu izvođenja;
5. Strukturalni preljev (granica bloka) = odbijanje; zasićenje raspona vrijednosti = stiskanje (broji se i prijavljuje).

## Licenca

Apache-2.0 — vidi [`LICENSE`](LICENSE).

**Ako koristite ovaj kôd**, Apache-2.0 dopušta korištenje, izmjenu i prerozdjeljivanje
— uključujući u zatvorenom kodu i komercijalnim proizvodima — bez objave vlastitih
izmjena. Uzvrat: držite pripis vidljivim: isporučite
[`LICENSE`](LICENSE) uz kôd, držite copyright/SPDX obavijesti u
izvornim datotekama, držite sadržaj `NOTICE`-a i označite datoteke koje ste mijenjali. Ne morate
navoditi VIDI u sučelju ili marketingu svog proizvoda; obveza
veže se na distribuirani kôd. Ne smijete rabiti ime ili logo VIDI-a kao da je
vaš proizvod službeni.
