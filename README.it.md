<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <strong>Italiano</strong> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Traduzione sincronizzata con `README.md` (canone inglese), aggiornata al 2026-12-12.

# vidi-kernels — i kernel della matematica di mining della catena VIDI

`vidi-kernels` risponde a esattamente una domanda, e la risponde per tutti allo stesso modo: **cosa calcola davvero una unità di mining VIDI?** Tutto il resto dell'ecosistema — il miner, il verificatore del node, l'auditor indipendente — discende dalla definizione che vive in questo repository.

## 1. Concetto centrale

VIDI è una coin a lancio equo la cui proof of work è **vera inferenza di IA**: una unità di mining esegue un vero forward pass int8 di un modello di linguaggio su una GPU, e un hit è un forward pass il cui digest cade sotto l'obiettivo di difficoltà della rete.

Questo design resta *equo* solo se il calcolo è **bit-exact**: gli stessi input devono produrre gli stessi bit sulla GPU di ogni miner, sulla CPU del verificatore e in una reimplementazione di un auditor — fino all'ultimo bit. La normale matematica in virgola mobile su GPU non può prometterlo (due GPU possono arrotondare la stessa somma in modo diverso). Quindi il percorso di consenso qui è **solo interi**: i pesi sono int8, le attivazioni int16 con scala dinamica per tensore, l'accumulo gira in blocchi int32 scaricati in int64, gli score di attenzione sono int64, e le funzioni trascendenti arrivano da tabelle di lookup intere che vengono **cotte al momento della build** e verificate da un'impronta sha256 a ogni avvio — una discrepanza si rifiuta di partire invece di indovinare.

Questo repository è l'unica fonte di questa verità semantica, autosufficiente: il gate sull'impronta (`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), l'oracle Python congelato (`tools/repro/`; il digest dell'originale congelato `a413eb14ae7e6a51` è la provenienza del testo precedente all'export, e i file di export distribuiti sono fissati byte per byte da `tools/repro/SHA256SUMS`), i vettori KAT che fissano le primitive intere, e le ricevute di riconciliazione in `tools/repro/report.json`.

## 2. Come viene calcolata una unità di mining

```
seed del blocco ──► pow2-pcg64 (PCG64 + SeedSequence, porting intero)
                   │
                   ▼
        token del prompt (deterministici dal seed)
                   │
                   ▼
   forward pass int8 attraverso i layer del modello ◄── una delle tre
   (embed → [norm → GEMM → rope → attention →         implementazioni:
    softmax → GEMM → residual] × N layers →           riferimento CPU /
    final norm → lm head)                             riferimento WGSL /
                   │                                  backend CUDA
                   ▼
        logits int64 ──► campionamento + digest
                   │
                   ▼
        digest ≤ obiettivo di difficoltà ? ── hit : no-hit
```

Ogni freccia è aritmetica intera con arrotondamento documentato. Un verificatore prende lo stesso seed, percorre le stesse frecce e deve riprodurre ogni bit intermedio — il tape per layer (una catena sha256) e i logits finali vengono confrontati byte per byte.

## 3. Quattro implementazioni, una risposta

Lo stesso forward pass esiste in quattro versioni, e sono mantenute **identiche di proposito**:

| implementazione | ruolo | perché esiste |
|---|---|---|
| `tools/repro/` (oracle Python) | verità di riferimento congelata | la catena di spec originale, congelata come arbitro; rigenera anche tutti i vettori di test dai pesi pubblici |
| `crates/vidi-kernels-ref/` (Rust CPU) | riferimento portabile | verifica la matematica senza alcuna GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implementazione di riferimento GPU | esegue il calcolo reale su molti vendor; l'arbitro per i claim GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend di mining per performance | quello che i miner eseguono davvero su hardware NVIDIA, percorsi veloci tensor-core |

La « riconciliazione a tre vie » è la disciplina permanente: oracle ↔ WGSL ↔ CUDA devono concordare bit per bit sugli stessi input, e le ricevute vivono in `tools/repro/report.json`. Un backend che deriva è un bug, non un'ottimizzazione. WGSL resta l'implementazione di riferimento e il fallback; CUDA è sanzionato come backend di performance su hardware NVIDIA (2026-11-17).

## 4. Da dove viene il miner

Il miner di produzione **non è scritto a mano contro questo repository**: un generatore (`tools/gen_mine_8b_net.py` nel repository `vidi-mine`) assembla meccanicamente `mine_8b_net` dal loop di giudizio di mining congelato di questo repository più una coda di segmenti di rete. Questo repository conserva le librerie dei kernel e l'intero set dei binari `mine_8b` / `decode` / `recon`; node, consenso e tooling wallet vivono nel loro proprio workspace.

## 5. Struttura del repository

| percorso | contenuti |
|---|---|
| `crates/pow2-pcg64/` | porting Rust bit-exact di numpy PCG64 + SeedSequence (il percorso di derivazione del seed del prompt di genesis); solo interi, verificato via KAT (`POW2_KAT`, 110 casi) |
| `crates/vidi-kernels-ref/` | **P0: implementazione di riferimento CPU (Rust)** — un porting 1:1 della semantica dell'oracle congelato (digest che fissa: `tools/repro/`); `tests/conformance.rs` riconcilia bit per bit il percorso pubblico di rigenerazione 8B e, quando il pack generato è assente, stampa esattamente il file mancante più il comando pubblico di rigenerazione invece di andare in panic (**PASS 2026-11-11** sul pack di riferimento tied) |
| `crates/kernels-wgsl/` | **P1: prototipo WGSL/wgpu (Vulkan) → stack di produzione finalizzato** — **PASS end-to-end: tape 28/28 bit-exact + logits identici byte per byte, 1s (riferimento CPU 76.5s)**; `P1_TRACE=1` tracciamento per stadio; `P1_PROFILE=1` profilatura per kernel sull'orologio del dispositivo; **ottimizzazione di produzione gemm2 abilitata di default (2026-11-12, A/B 7.7×, PASS bit-exact; `P1_GEMM2=0` torna alla baseline di confronto v1)** |
| `crates/wgpu-probe/` | sonda prerequisito di P1: capacità dell'adattatore RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL esclusi — niente int64) |
| `crates/kernels-cuda/` | **backend di performance CUDA (GPU NVIDIA; disgelo 2026-11-17)** — WGSL resta l'implementazione di riferimento e il fallback; CUDA è il backend di mining per performance su hardware NVIDIA, solo percorsi interi/tensor-core, chunking a 512 elementi, overflow fail-closed, riconciliazione a tre vie contro oracle/WGSL, versione del toolkit fissata per release. Record di origine: PASS end-to-end 2026-11-11 — tape 28/28 bit-exact + logits identici byte per byte, 1.07s (4090, cubin sm_89); `P2_TRACE=1` tracciamento per stadio; requisiti d'ambiente nel commento di intestazione di `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib diretto a nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | ancora condivisa di id dei prompt (384 token, 3 KB) usata da ogni pack; il pack 0.6B stesso è ritirato dall'albero pubblico, quindi l'ancora di conformità pubblica è `vectors/p0-8b/` |
| `vectors/p0-8b/` | **ancora di conformità pubblica (8B untied)** — da rigenerare con `tools/repro/gen_vectors_8b.py` dai pesi pubblici `Qwen/Qwen3-8B-Base` (~33 GB di pesi, ~42 GB di pack in totale, non committati); `cargo test --release -p vidi-kernels-ref` la riconcilia bit per bit |
| `vectors/p0-8b-n388/` | vettori di classe 8B, variante a forma miner `n=388` (stessi pesi di `p0-8b`; differiscono solo i parametri del set di vettori) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vettori di conformità 14B (percorso untied, 2026-11-12)** — generati da `gen_vectors_14b.py` (ampliamento senza perdita safetensors bf16→f32); **tape oracle↔Rust 40/40 + logits identici a livello di byte: PASS** (esempio `p14b_route1`; ~74.3GB, non committati) |
| `tools/repro/` | **bundle di riproducibilità (export pubblico della catena Python congelata)** — oracle + 4 generatori di vettori + tabelle di costanti + `report.json` (l'artefatto di evidenze misurato W1/W2) + `SHA256SUMS`; rigenerate i vettori dai pesi HF pubblici e riconciliate bit-exact |

## 6. Avvio rapido

**Verificare la matematica (nessuna GPU necessaria)** — rigenerate il pack 8B pubblico, poi eseguite il gate di conformità:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Criteri di superamento: pack di pesi identico byte per byte per tensore + tape x_i per layer (catena sha256[:16]) bit-exact + logits int64 identici byte per byte. Avviso sulle risorse: una volta che il materiale è su disco, la riconciliazione carica l'intero blob f32 da ~33 GB E costruisce la sua copia allargata in f64 — la memoria arriva a un picco di circa ~100 GB, quindi eseguitelo su una macchina con altrettanta RAM libera. Se il materiale è assente il test stampa esattamente quale file manca e il comando pubblico di rigenerazione invece di andare in panic; se la directory del pack esiste ma è incompleta fallisce rumorosamente (un pack parziale non deve mai passare). Le variabili d'ambiente complete e le istruzioni passo a passo, inclusa una riproduzione della forma di mining senza modello, sono in `tools/repro/README.md`.

**Controllare un backend GPU (offline, senza rete)** — la crate CUDA include piccoli binari di controllo fail-closed:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` stesso esegue un KAT di avvio (ancore del tape + digest dei logits) a ogni caricamento, nella modalità che l'ambiente seleziona — un pack o una tabella corrotti non possono passare in silenzio.

**Minare** — il miner è assemblato nel repository `vidi-mine` dal loop di giudizio congelato di questo repository; per il setup del pool vedere quel repository. Su hardware NVIDIA il backend CUDA è il percorso di mining; la modalità di streaming per layer (`VRAM_LAYER_STREAM=1`, con gli opzionali `VRAM_LOGITS_I32=1` e `VRAM_LAYER_HOST=pread`) porta il working set di mining a pochi GiB di VRAM (misurato: 2,576 MiB per processo, stream+pread, sul pack di produzione) a un costo di tempo modesto per unità, mentre la modalità residente di default richiede ~10.4 GiB.

**Imparare tracciando** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (tracciamento per stadio WGSL/CUDA) stampano valori sha256[:16] per stadio confrontabili tra implementazioni; `P1_PROFILE=1` / `P3_PROFILE=1` riportano il tempo device per kernel.

## 7. Invarianti chiave (da leggere prima di toccare qualsiasi cosa)

1. **Calcolo di consenso solo interi.** fp/f64 appare solo ai confini documentati di quantizzazione e rescale, rispecchiato dall'oracle e fissato dalle ancore — mai dentro l'aritmetica dei layer.
2. **Tabelle cotte + impronta fail-closed.** Gli operatori non lineari leggono tabelle intere; `verify_tables` ricalcola l'impronta della tabella a ogni faccia di ingresso e si rifiuta di partire in caso di discrepanza.
3. **Overflow strutturale = rifiuto; saturazione dell'intervallo di valori = clamp** (contato e riportato). L'overflow non si degrada mai in silenzio.
4. **Il bit-exact non è negoziabile.** Qualsiasi backend che diverge dall'oracle di un solo bit è rotto, quale che sia la sua velocità.

## 8. Risultati misurati

**Stato P0 (notte fonda 2026-11-11): PASS** — 197 tensori + gains identici byte per byte / tape a 28 layer bit-exact / logits identici byte per byte (76.5s release). Il riferimento CPU è un porting 1:1 dell'oracle congelato in `tools/repro/` (il file di export distribuito è fissato da `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` è il digest di provenienza dell'originale congelato precedente all'export). Aiuto al debug: `P0_TRACE=1` stampa gli sha256[:16] per stadio del layer 0 (confrontare con il trace per stadio lato oracle dello stesso oracle).

**Stato P2 (notte fonda 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (host Windows: nvcc ≥12.8 + vcvars64; la 4090 esegue un cubin sm_89). tape 28/28 bit-exact / logits identici byte per byte (1.07s); `P2_TRACE=1` stampa gli hash per stadio L0/L10 (stessa tabella delle ancore P1).

**Stato P3 (notte fonda 2026-11-11): PASS (chiuso su entrambe le GPU)** — 4090 (Ada/sm_89) sostenuta 153 tok/s (muro di potenza a 150W) contro 5070 (Blackwell/sm_120) sostenuta 150 tok/s (nessun muro), Δ1.7%; end-to-end + ancore identiche su entrambi i lati (l'host GPU Linux: nvcc 12.9 assemblato senza sudo). build.rs è ora multipiattaforma (spawn_nvcc diviso per `#[cfg]`; Linux lancia nvcc direttamente e linka gli stub). Tutti e quattro i passi C6 sono chiusi, e **il vincolo dello stack di kernel è definitivo: WGSL, wgpu Rust puro** (questa crate è congelata come verificatore incrociato dell'ancoraggio incrociato a tre vie; superato il 2026-11-17 — CUDA è ora il backend di performance NVIDIA sanzionato accanto a WGSL, che resta l'implementazione di riferimento e il fallback). **Profilatura P3_PROFILE (lo strumento di accettazione del verificatore incrociato)**: `P3_BENCH=1 P3_PROFILE=1` mostra gemm dominante sul tempo device con una piccola bolla di lancio (ipotesi launch-bound scartata; un collo di bottiglia puramente computazionale); la variazione di stato di alimentazione tra esecuzioni copre un ampio intervallo di tok/s. **L'ottimizzazione di produzione WGSL = ottimizzare solo GEMM.** Artefatto misurato route-1: `cargo run --release -p vidi-kernels-ref --example route1_bench` (curva di replay della coda confrontata punto per punto in modo bit-exact; punti d'ingresso del motore `replay_tail`/`forward_snapshots`, custoditi dalla regressione di conformità).

**Ottimizzazione di produzione gemm2 (2026-11-12, primo obiettivo W2): PASS bit-exact + A/B 7.7×** — abilitata di default; `P1_GEMM2=0` torna alla baseline di confronto v1 (il percorso semantico v1 è intoccato). Progetto: ① pesi impacchettati k-major come 4×i8 (amplificazione di settore 32× + l'amplificazione di byte 4× azzerata; upload ÷4); ② multiply-accumulate i32 dentro il dominio del contratto con scarico della finestra i64 (modalità 0: tutti i 512 blocchi restano i32 con zero overflow = prova del confine di blocco §4.1 della spec; modalità 3: WIN=8 + gate amax, nel dominio dentro la finestra / i64 fuori dominio, l'unione = §4.2 dominio completo zero confine semantico; modalità 1/2: le attivazioni i64 mantengono i prodotti i64); ③ mappatura della griglia rb-major / t-minor (le parole dei pesi lm ottengono riuso L2 attraverso t). A/B nella stessa sessione (orologio device): gemm 7.7×, kernel_sum dell'intera pipeline 4.0×.

**Secondo obiettivo (2026-11-12): norm2/softmax2/q16amax2 + finestra scores i32, tutto PASS bit-exact** — norm 25× / softmax 14× / q16amax 19×; la finestra scores ha guadagnato solo −7% (la moltiplicazione non è il collo; le letture sparse q/k dominano → obiettivo successivo: una riscrittura a tile). I tempi assoluti per giro dei giri saturi negli slot di profilatura sono nulli secondo `report.json`; i rapporti restano validi.

**Approfondimento gemm2 v3 (2026-11-12): 4 output/lane + finestra svolta senza contatore, PASS bit-exact** — m0 2.17×, lm 3.10× (il contatore per prodotto WIN=8 confermato come il colpevole di lm); i percorsi i64 (m1/m2) mantengono i loro prodotti in i64.

**Cifra a pieno raggio (dopo la correzione degli slot di profilatura): v1 1947 ms → 82 ms = 23.7×** (gemm totale 1826→63ms = 29×). ⚠ Correzione: il vecchio `PROF_SLOTS=1024` coincideva per caso con 512 dispatch e scartava silenziosamente la coda (incluso lm) — le cifre precedenti erano somme troncate al prefisso; i rapporti restano validi, i valori assoluti seguono la cifra a pieno raggio. **Pezzi di chiusura della fase di ottimizzazione**: `scores2` (tile 16×16 nella memoria condivisa + ILP a 4 vie, 27.4→4.48ms) + `gemm2i` (ingresso dedicato per le modalità 1/2: la variante i64 a 4 output aveva alzato la pressione dei registri di tutto il kernel gemm2 e spinto lm in una regressione del +40%; colto in misurazione, gli ingressi sono stati divisi per isolarla → lm 14.44ms; il contratto rigido HD==128 torna a v1). Il pin degli shader è meccanico: `tests/shader_pins.rs` fissa i literal COMMON/SHADERS per file (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), e ogni binario recon fissa lo sha16 completo del file host (`PINNED_MAINRS_FP`) — una modifica dello shader o dell'host senza un re-pin nello stesso commit fallisce all'avvio. Punti caldi rimasti: wsum e m0 (staging sulla dimensione k).

### Dati concreti C6 (WGSL/wgpu 0.20 · Vulkan/4090, misurati 2026-11-11)

> Nota sullo stack (2026-12-03): lo stack host da allora è migrato a wgpu/naga **30.0.2** dopo la migrazione host-API wgpu-30; le cifre qui sotto sono le misure dell'era 0.20, e gli shader distribuiti seguono ancora lo stesso strato di campi di bit, validato di nuovo bit-exact su wgpu 30.

1. **Era naga 0.20: la moltiplicazione f64 è bit-exact, l'addizione f64 perde precisione** — `v=(w8·s)·GAIN` riproduce i pattern di bit della CPU bit per bit; l'arrotondamento magic-number `(m+2^52)-2^52` si rompe sulla GPU (-52.88→-52). **Conclusione: la semantica f64 dentro WGSL non deve contare sull'addizione**.
2. La **correzione = scomposizione in campi di bit u64 con round-half-even** (manipolazione di bit IEEE-double, puramente intera, zero dipendenza dall'addizione f64, portabile tra backend) — dimostrata end-to-end in P1.
3. **La conversione f64→f32 integrata in naga tronca** (il `cvt_f64_f32` correttamente arrotondato deve essere un'implementazione a campi di bit); **tolleranza FDiv Vulkan ~2.5ulp** (la divisione f32 richiede l'implementazione a campi di bit `div_f32`: divisione intera i64 dei significandi + guard/sticky round-half-even + esponente a due rami).
4. **Insidie intere di naga**: i64 `%` gestisce male gli operandi negativi (costruire il resto dalla divisione troncante); divisione/moltiplicazione u64 non affidabili (usare i64 nel dominio non negativo); i conteggi di shift ≥ la larghezza di bit vanno in wrap (rne richiede una guardia di larghezza).
5. Insidie di sintassi dell'era naga 0.20 (registrate sotto naga 0.20; gli shader distribuiti le seguono ancora): niente direttiva `enable`; niente letterali a 64 bit (le costanti u64 sono assemblate come `u64(0x80000000u)<<32`); i conteggi di shift u64 devono essere u32; lo spazio di indirizzamento uniform rifiuta f64 (usare storage); il min/max integrato non fa conversione di literal astratto.
6. Matrice dei backend: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=niente INT64/F64; OpenGL=storage buffer limitato a 16.

### Controllo incrociato C6: il lato CUDA (nvcc 13.4 · 4090, misurato 2026-11-11)

1. Con `--fmad=false` più i default `--prec-div=true --ftz=false`, il floating point CUDA segue IEEE 754: `rint()` è round-half-even, e la divisione f32 e la conversione f64→f32 arrotondano correttamente — **nessuna delle sei insidie naga qui sopra richiede emulazione a campi di bit**; il quartetto di campi di bit rne/div/cvt del lato WGSL scende a zero sul lato CUDA, e il codice device può usare direttamente l'aritmetica nativa restando bit-exact (il divario di costo centrale tra le due vie).
2. Quattro insidie ingegneristiche (dettagli nel registro degli hash della spec, sezione P2): ① `cmd /C` richiede `raw_arg` (l'escaping delle virgolette in `args()` fallisce silenziosamente); ② `cuda.lib` di CUDA 13.x non contiene `__imp_cu*` (libreria shim) → la FFI usa `kind="raw-dylib"` diretto a nvcuda.dll; ③ `-cubin` vieta più flag `-gencode` → un cubin per architettura, l'host seleziona per compute capability fail-closed; ④ nvcc legge i file .cu come codepage 936, e un commento UTF-8 il cui ultimo byte è 0x5C ingoia il newline → **i sorgenti `.cu` devono essere ASCII puro**.
3. Il build.rs locale è il ramo Windows (vcvars/raw_arg); il percorso di build host Linux è stato distribuito con P3.

## 9. Riferimento rapido alle trappole semantiche (lettura obbligatoria per gli implementatori; dettagli nella spec §3/§4.2)

1. La divisione a passo dinamico q16 gira in realtà in **fp32** (`round_f32(f32(t)/f32(step))`) — non f64;
2. Tabella di cancellazione GAIN: down_proj **nessuna divisione** / o_proj un solo `/GAIN` / lm un solo `/GAIN`;
3. `round` è sempre half-to-even (implementazioni magic-number separate per f64/f32, vedi `quant.rs`);
4. freqs / sqrt_hd sono cotte nel manifest dei vettori al momento della build; zero dipendenza da pow a runtime;
5. Overflow strutturale (confine di blocco) = rifiuto; saturazione dell'intervallo di valori = clamp (contata e riportata).

## Licenza

Apache-2.0 — vedi [`LICENSE`](LICENSE).

**Se usi questo codice**, Apache-2.0 ti permette di usarlo, modificarlo e ridistribuirlo — anche in prodotti closed-source e commerciali — senza pubblicare le tue modifiche. In cambio, mantieni visibile l'attribuzione: distribuisci la [`LICENSE`](LICENSE) insieme al codice, mantieni le note copyright/SPDX nei file sorgente, mantieni i contenuti di `NOTICE`, e segnala i file che hai modificato. Non devi citare VIDI nell'interfaccia del tuo prodotto o nel marketing; l'obbligo si lega al codice distribuito. Non puoi usare il nome o il logo VIDI come se il tuo prodotto fosse ufficiale.
