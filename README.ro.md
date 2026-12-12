<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <strong>Română</strong> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> traducerea este sincronizată cu `README.md` (canonul englez), stare la 2026-12-12.

# vidi-kernels — kernelii de matematică de minerit ai lanțului VIDI

`vidi-kernels` răspunde la exact o întrebare — și îi răspunde pentru toți în același fel: **ce calculează de fapt o unitate de minerit VIDI?** Tot ce există în ecosistem — minerul, verificatorul nodului, auditorul independent — se derivează din definiția care trăiește în acest depozit.

## 1. Conceptul de bază

VIDI este o monedă cu lansare corectă al cărei proof-of-work este **inferență AI reală**: o unitate de minerit rulează un forward pass int8 real al unui model lingvistic pe un GPU, iar o „lovire" este un forward pass al cărui digest cade sub ținta de dificultate a rețelei.

Acest design rămâne *corect* doar dacă calculul este **identic bit cu bit**: aceleași intrări trebuie să producă aceiași biți pe GPU-ul fiecărui miner, pe CPU-ul verificatorului și într-o re-implementare a auditorului — până la ultimul bit. Matematica GPU obișnuită în virgulă mobilă nu poate promite asta (două GPU-uri pot rotunji aceeași sumă diferit). De aceea calea de consens de aici este **doar cu întregi**: greutățile sunt int8, activările sunt int16 cu o scară dinamică per-tensor, acumularea rulează în blocuri int32 descărcate în int64, scorurile de attention sunt int64, iar funcțiile transcendente vin din tabele întregi de lookup care sunt **arse la timpul de construire** și verificate la fiecare pornire printr-o amprentă sha256 — la nepotrivire refuză pornirea în loc să ghicească.

Acest depozit este sursa unică a acelui adevăr semantic, autosuficientă: poarta de verificare a amprentei (`tables::verify_tables`, sha16 `fx_tables` `c4ca085b62e6de28`), oracolul Python înghețat (`tools/repro/`; digestul originalului înghețat `a413eb14ae7e6a51` este proveniența textului de dinainte de export, iar fișierele de export livrate sunt fixate octet cu octet prin `tools/repro/SHA256SUMS`), vectorii KAT care fixează primitivele întregi și confirmările de reconciliere din `tools/repro/report.json`.

## 2. Cum se calculează o unitate de minerit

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

Fiecare săgeată este aritmetică întreagă cu rotunjire documentată. Un verificator ia același seed, parcurge aceleași săgeți și trebuie să reproducă fiecare bit intermediar — banda per-strat (un lanț sha256) și logits finali sunt comparați octet cu octet.

## 3. Patru implementări, un singur răspuns

Același forward pass există de patru ori, iar cele patru exemplare sunt **ținute identice în mod intenționat**:

| implementare | rol | de ce există |
|---|---|---|
| `tools/repro/` (oracol Python) | adevărul etalon înghețat | lanțul original al specificației, înghețat ca arbitru; regenerează de asemenea toți vectorii de test din greutățile publice |
| `crates/vidi-kernels-ref/` (Rust CPU) | referință portabilă | verifică matematica complet fără GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implementarea de referință GPU | rulează calculul real la mulți furnizori; arbitru pentru afirmațiile GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend de minerit de performanță | ce rulează minerii de fapt pe hardware NVIDIA, căi rapide tensor-core |

„Reconcilierea în trei direcții" este disciplina permanentă: oracle ↔ WGSL ↔ CUDA trebuie să se potrivească identic bit cu bit pe aceleași intrări, iar confirmările stau în `tools/repro/report.json`. Un backend care derive este un bug, nu o optimizare. WGSL rămâne implementarea de referință și fallback-ul; CUDA este sancționată ca backend de performanță pe hardware NVIDIA (2026-11-17).

## 4. De unde vine minerul

Minerul de producție **nu este scris de mână împotriva acestui depozit**: un generator (`tools/gen_mine_8b_net.py` în depozitul `vidi-mine`) asamblează mecanic `mine_8b_net` din bucla înghețată de judecare a mineritului a acestui depozit plus o coadă de segment de rețea. Acest depozit păstrează bibliotecile de kernel-uri și setul complet de binare `mine_8b` / `decode` / `recon`; uneltele pentru nod, consens și portofel trăiesc în workspace-ul lor propriu.

## 5. Aranjamentul depozitului

| cale | conținut |
|---|---|
| `crates/pow2-pcg64/` | port Rust identic bit cu bit al numpy PCG64 + SeedSequence (calea de derivare a seed-ului promptului de geneză); doar întregi, verificat KAT (`POW2_KAT`, 110 cases) |
| `crates/vidi-kernels-ref/` | **P0: implementarea de referință CPU (Rust)** — un port 1:1 al semanticii oracolului (digest pins: `tools/repro/`); `tests/conformance.rs` reconciliază calea publică de regenerare 8B bit cu bit și, când pachetul generat lipsește, tipărește exact fișierul lipsă plus comanda publică de regenerare în loc de panică (**PASS 2026-11-11** pe pachetul de referință tied) |
| `crates/kernels-wgsl/` | **P1: prototip WGSL/wgpu (Vulkan) → stack-ul de producție finalizat** — **PASS end-to-end: bandă 28/28 identică bit cu bit + logits identici la nivel de octet, 1s (referința CPU 76.5s)**; trasare pe etape `P1_TRACE=1`; profilare per-kernel pe ceasul dispozitivului `P1_PROFILE=1`; **optimizarea de producție gemm2 activată implicit (2026-11-12, A/B 7.7×, PASS identic bit cu bit; `P1_GEMM2=0` revine la baza de comparație v1)** |
| `crates/wgpu-probe/` | sondă de precondiții P1: capabilitățile adaptorului RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL excluse — fără int64) |
| `crates/kernels-cuda/` | **backend CUDA de performanță (GPU NVIDIA; dezgheț 2026-11-17)** — WGSL rămâne implementarea de referință și fallback-ul; CUDA este backendul de minerit de performanță pe hardware NVIDIA, doar căi integer/tensor-core, împărțire în bucăți de 512 elemente, depășire fail-closed, reconciliere în trei direcții față de oracol/WGSL, versiunea de toolkit fixată per eliberare. Înregistrarea originii: PASS end-to-end 2026-11-11 — bandă 28/28 identică bit cu bit + logits identici la nivel de octet, 1.07s (4090, cubin sm_89); trasare pe etape `P2_TRACE=1`; cerințele de mediu în comentariul de antet `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib direct spre nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | ancora comună prompt-id (384 tokens, 3 KB) folosită de fiecare pachet; pachetul 0.6B în sine a fost retras din arborele public, deci ancora publică de conformanță este `vectors/p0-8b/` |
| `vectors/p0-8b/` | **ancora publică de conformanță (8B untied)** — regenerați cu `tools/repro/gen_vectors_8b.py` din greutățile publice `Qwen/Qwen3-8B-Base` (~33 GB de greutăți, ~42 GB pachet în total, nu este comis); `cargo test --release -p vidi-kernels-ref` îl reconciliază bit cu bit |
| `vectors/p0-8b-n388/` | vectori de clasă 8B, varianta de formă a minerului `n=388` (aceleași greutăți ca `p0-8b`; diferă doar parametrii setului de vectori) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vectori de conformanță 14B (calea untied, 2026-11-12)** — generați de `gen_vectors_14b.py` (safetensors bf16→f32 fără pierderi); **bandă oracol↔Rust 40/40 + logits PASS la nivel de octet** (exemplul `p14b_route1`; ~74.3GB, nu este comis) |
| `tools/repro/` | **pachetul de reproductibilitate (exportul public al lanțului Python înghețat)** — oracol + 4 generatoare de vectori + tabele de constante + `report.json` (artefactul de dovezi măsurat W1/W2) + `SHA256SUMS`; regenerați vectorii din greutățile publice HF și reconciliați identic bit cu bit |

## 6. Start rapid

**Verificați matematica (fără GPU)** — regenerați pachetul public 8B, apoi rulați poarta de conformanță:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Criteriul de trecere: pachet de greutăți identic la nivel de octet per tensor + bandă x_i per strat (lanț sha256[:16]) identică bit cu bit + logits int64 identici la nivel de octet. Atenție la resurse: o dată ce materialul este pe disc, reconcilierea încarcă întregul blob f32 de ~33 GB ȘI își construiește copia lărgită f64 — memoria atinge vârful în jur de ~100 GB, deci rulați pe o mașină cu atât RAM liber. Dacă materialul lipsește, testul tipărește exact care fișier lipsește și comanda publică de regenerare în loc de panică; dacă directorul pachetului există, dar este incomplet, testul eșuează zgomotos (un pachet parțial nu trebuie să treacă niciodată). Instrucțiunile complete env-var și pas cu pas, inclusiv o reproducere a formei de minerit fără model, sunt în `tools/repro/README.md`.

**Verificați un backend GPU (offline, fără rețea)** — crate-ul CUDA vine cu mici binare de control fail-closed:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` în sine rulează un KAT de pornire (ancore de bandă + digest al logits) la fiecare încărcare, în orice mod selectează mediul — un pachet sau un tabel corupt nu poate trece silențios.

**Mineriți** — minerul este asamblat în depozitul `vidi-mine` din bucla înghețată de judecare a acestui depozit; configurarea pool-ului — în acel depozit. Pe hardware NVIDIA calea de minerit este backendul CUDA; modul de streaming pe straturi (`VRAM_LAYER_STREAM=1`, cu `VRAM_LOGITS_I32=1` și `VRAM_LAYER_HOST=pread` opționale) aduce setul de lucru al mineritului la câțiva GiB de VRAM (măsurat: 2,576 MiB per proces, stream+pread, pe pachetul de producție) la un cost de timp modest per unitate, în timp ce modul rezident implicit necesită ~10.4 GiB.

**Învățați prin trasare** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (trasarea etapelor WGSL/CUDA) tipăresc valori sha256[:16] per etapă pe care le puteți compara între implementări; `P1_PROFILE=1` / `P3_PROFILE=1` raportează timpul de dispozitiv per kernel.

## 7. Invariantele cheie (citiți înainte să atingeți orice)

1. **Calcul de consens doar cu întregi.** fp/f64 apare doar la granițele documentate de cuantificare și rescale, în oglindă de oracol și fixate prin ancore — niciodată în interiorul aritmeticii straturilor.
2. **Tabele arse + amprentă fail-closed.** Operatorii neliniari citesc tabele întregi; `verify_tables` re-derivează amprenta tabelelor la fiecare față de intrare și refuză pornirea la nepotrivire.
3. **Depășire structurală = reject; saturația intervalului de valori = clamp** (numărată și raportată). Depășirea nu se degradează niciodată silențios.
4. **Exactitatea bit cu bit nu este negociabilă.** Orice backend care diverge de oracol cu un singur bit este stricat, indiferent de viteza lui.

## 8. Rezultate măsurate

**Statutul P0 (noaptea târziu 2026-11-11): PASS** — 197 tensori + gains identici la nivel de octet / bandă pe 28 straturi identică bit cu bit / logits identici la nivel de octet (76.5s release). Referința CPU este un port 1:1 al oracolului înghețat din `tools/repro/` (fișierul de export livrat este fixat prin `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` este digestul de proveniență al originalului înghețat de dinainte de export). Ajutor de depanare: `P0_TRACE=1` tipărește sha256[:16] per etapă pentru stratul 0 (comparați cu trasarea etapelor de pe partea oracolului de la același oracol).

**Statutul P2 (noaptea târziu 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (gazdă Windows: nvcc ≥12.8 + vcvars64; 4090 rulează un cubin sm_89). bandă 28/28 identică bit cu bit / logits identici la nivel de octet (1.07s); `P2_TRACE=1` tipărește hash-urile etapelor L0/L10 (același tabel ca ancorele P1).

**Statutul P3 (noaptea târziu 2026-11-11): PASS (închis pe ambele GPU-uri)** — 4090 (Ada/sm_89) susținut 153 tok/s (zid de putere 150W) față de 5070 (Blackwell/sm_120) susținut 150 tok/s (fără zid), Δ1.7%; end-to-end + ancore identice pe ambele părți (gazda GPU Linux: nvcc 12.9 asamblat fără sudo). build.rs este acum cross-platform (`#[cfg]`-split spawn_nvcc; Linux lansează nvcc direct și leagă stub-urile). Toți cei patru pași C6 sunt închiși, iar **legarea stack-urilor de kernel-uri este finală: WGSL, Rust pur wgpu** (acest crate este înghețat ca verificator de verificare încrucișată a ancorei încrucișate în trei direcții; înlocuit 2026-11-17 — CUDA este acum backendul NVIDIA de performanță sancționat, alături de WGSL, care rămâne implementarea de referință și fallback-ul). **Profilarea P3_PROFILE (unealta de acceptare a verificatorului încrucișat)**: `P3_BENCH=1 P3_PROFILE=1` arată gemm dominând timpul dispozitivului cu o mică bulă de lansări (launch-bound exclus; blocaj pur de calcul); varianța stărilor de putere între rulări acoperă o bandă largă de tok/s. **Optimizarea de producție WGSL = optimizarea doar a GEMM.** Artefactul măsurat route-1: `cargo run --release -p vidi-kernels-ref --example route1_bench` (curba tail-replay comparată punct cu punct exact bit cu bit; punctele de intrare ale motorului `replay_tail`/`forward_snapshots`, controlate de regresia de conformanță).

**Optimizarea de producție gemm2 (2026-11-12, prima țintă W2): PASS identic bit cu bit + A/B 7.7×** — activată implicit; `P1_GEMM2=0` revine la baza de comparație v1 (calea semantică v1 rămâne neatinsă). Proiectare: ① greutățile împachetate k-major ca 4×i8 (amplificare de sector 32× + amplificarea de octeți 4× anulată; încărcări ÷4); ② i32 multiply-accumulate în interiorul domeniului contractului cu flush de fereastră i64 (modul 0: toate cele 512 blocuri rămân i32 cu depășire zero = dovada limitelor de bloc §4.1 a specificației; modul 3: WIN=8 + poartă amax, pe ferestre în domeniu / i64 în afara domeniului, reuniunea = §4.2 domeniul complet fără granițe semantice; modurile 1/2: activările i64 păstrează produsele i64); ③ mapare de grilă rb-major / t-minor (cuvintele de greutăți lm capătă reutilizare L2 de-a lungul lui t). A/B în aceeași sesiune (ceas dispozitiv): gemm 7.7×, kernel_sum al întregului pipeline 4.0×.

**A doua țintă (2026-11-12): norm2/softmax2/q16amax2 + fereastră scores i32, totul PASS identic bit cu bit** — norm 25× / softmax 14× / q16amax 19×; fereastra scores a câștigat doar −7% (înmulțirea nu este blocajul; domină citirile dispersate q/k → următoarea țintă: o rescriere tiled). Duratele absolute pe rundă din rundele cu sloturi de profilare saturate sunt invalide conform `report.json`; rapoartele rămân valabile.

**gemm2 v3 deep-dive (2026-11-12): 4 ieșiri/lane + fereastră dezvoltată fără contoare, PASS identic bit cu bit** — m0 2.17×, lm 3.10× (contoarele WIN=8 per-produs confirmate drept vinovatul pentru lm); căile i64 (m1/m2) își păstrează produsele în i64.

**Cifra pe scop complet (după repararea profiling-slot): v1 1947 ms → 82 ms = 23.7×** (gemm total 1826→63ms = 29×). ⚠ Corectare: vechiul `PROF_SLOTS=1024` se potrivea întâmplător cu 512 dispatch-uri și arunca silențios coada (inclusiv lm) — cifrele anterioare erau sume trunchiate la prefix; rapoartele încă stau, valorile absolute urmează cifra pe scop complet. **Piese de închidere ale etapei de optimizare**: `scores2` (plăci 16×16 în memoria shared + ILP pe 4 căi, 27.4→4.48ms) + `gemm2i` (intrare dedicată pentru modurile 1/2: varianta i64 4-out ridicase presiunea de registre a întregului kernel gemm2 și împinsese lm într-o regresie de +40%; prinsă la măsurare, intrările au fost despărțite pentru a o izola → lm 14.44ms; contractul dur HD==128 revine la v1). Fixarea shader-elor este mecanică: `tests/shader_pins.rs` fixează literalele COMMON/SHADERS per fișier (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), iar fiecare binar de recon fixează sha16 complet al fișierului gazdă (`PINNED_MAINRS_FP`) — o editare de shader sau de gazdă fără re-fixare în același commit eșuează la pornire. Punctele fierbinți rămase: wsum și m0 (staging pe dimensiunea k).

### C6: date tari (WGSL/wgpu 0.20 · Vulkan/4090, măsurate 2026-11-11)

> Notă despre stack (2026-12-03): stack-ul gazdei a migrat de atunci la wgpu/naga **30.0.2** după migrarea host-API wgpu-30; cifrele de mai jos sunt măsurătorile din era 0.20, iar shader-ele livrate urmează în continuare același strat de bit-fields, revalidat identic bit cu bit pe wgpu 30.

1. **Era naga 0.20: înmulțirea f64 este exactă bit cu bit, adunarea f64 pierde precizie** — `v=(w8·s)·GAIN` se potrivește cu CPU bit cu bit la nivel de tipare de biți; rotunjirea cu număr magic `(m+2^52)-2^52` se rupe pe GPU (-52.88→-52). **Concluzie: semantica f64 în interiorul WGSL nu trebuie să se bizuie pe adunare**.
2. **Reparația = descompunerea în bit-fields u64 cu round-half-even** (manipulare de biți IEEE-double, întregi puri, zero dependență de adunarea f64, portabilă între backenduri) — dovedită end-to-end în P1.
3. **Conversia integrată f64→f32 din naga trunchiază** (cea corect rotunjită `cvt_f64_f32` trebuie să fie o implementare pe bit-fields); **toleranța FDiv în Vulkan ~2.5ulp** (împărțirea f32 necesită implementarea pe bit-fields `div_f32`: împărțire întreagă i64 a mantiselor + guard/sticky round-half-even + exponent pe două ramuri).
4. **Capcanele întregi ale naga**: i64 `%` tratează greșit operanzii negativi (construiți restul din împărțirea cu trunchiere); împărțirea/înmulțirea u64 nu este de încredere (folosiți i64 în domeniul nenegativ); contoarele de deplasare ≥ lățimea în biți se învârt (rne are nevoie de un width guard).
5. Capcane de sintaxă din era naga 0.20 (înregistrate sub naga 0.20; shader-ele livrate le respectă): fără directiva `enable`; fără literale pe 64 de biți (constantele u64 sunt asamblate ca `u64(0x80000000u)<<32`); contoarele de deplasare u64 trebuie să fie u32; uniform address space respinge f64 (folosiți storage); builtin min/max nu face conversia literalelor abstracte.
6. Matricea backendurilor: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=fără INT64/F64; OpenGL=buffer de storage limitat la 16.

### C6: verificare încrucișată — partea CUDA (nvcc 13.4 · 4090, măsurate 2026-11-11)

1. Cu `--fmad=false` plus valorile implicite `--prec-div=true --ftz=false`, aritmetica în virgulă mobilă CUDA urmează IEEE 754: `rint()` este round-half-even, iar împărțirea f32 și conversia f64→f32 rotunjesc corect — **niciuna dintre cele șase capcane naga de mai sus nu necesită emulare pe bit-fields**; cvartetul de bit-fields rne/div/cvt de pe partea WGSL se reduce la zero pe partea CUDA, iar codul de dispozitiv poate folosi direct aritmetica nativă și rămâne exact bit cu bit (diferența de cost centrală între cele două rute).
2. Patru capcane de inginerie (detalii în registrul de hash-uri al specificației, secțiunea P2): ① `cmd /C` are nevoie de `raw_arg` (escaparea ghilimelelor din `args()` eșuează silențios); ② `cuda.lib` din CUDA 13.x nu poartă `__imp_cu*` (bibliotecă shim) → FFI folosește `kind="raw-dylib"` direct spre nvcuda.dll; ③ `-cubin` interzice mai multe flag-uri `-gencode` → un cubin pe arhitectură, gazda alege după compute capability fail-closed; ④ nvcc citește fișierele .cu ca pagina de cod 936, și un comentariu UTF-8 al cărui ultim octet este 0x5C înghite newline-ul → **sursele `.cu` trebuie să fie ASCII pur**.
3. build.rs local este ramura Windows (vcvars/raw_arg); calea de construire pe gazda Linux a fost livrată cu P3.

## 9. Referință rapidă a capcanelor semantice (obligatorie pentru implementatori; detalii în §3/§4.2 ale specificației)

1. Împărțirea pasului dinamic q16 rulează de fapt în **fp32** (`round_f32(f32(t)/f32(step))`) — nu f64;
2. Tabela de anulare GAIN: down_proj **fără împărțire** / o_proj un singur `/GAIN` / lm un singur `/GAIN`;
3. `round` este întotdeauna half-to-even (implementări separate cu număr magic pentru f64/f32, a se vedea `quant.rs`);
4. freqs / sqrt_hd sunt înglobate în manifestul vectorului la timpul de construire; zero dependență de pow la rulare;
5. Depășire structurală (graniță de bloc) = reject; saturația intervalului de valori = clamp (numărată și raportată).

## Licență

Apache-2.0 — a se vedea [`LICENSE`](LICENSE).

**Dacă folosiți acest cod**, Apache-2.0 vă lasă să îl folosiți, modificați și redistribuiți — inclusiv în produse closed-source și comerciale — fără a publica propriile modificări. În schimb, păstrați atribuirea vizibilă: livrați [`LICENSE`](LICENSE) alături de cod, păstrați notificările copyright/SPDX în fișierele sursă, păstrați conținutul `NOTICE` și marcați fișierele pe care le-ați schimbat. Nu trebuie să creditați VIDI în UI-ul sau marketingul produsului dvs.; obligația se atașează codului distribuit. Nu puteți folosi numele sau logo-ul VIDI ca și cum produsul dvs. ar fi oficial.
