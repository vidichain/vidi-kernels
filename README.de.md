<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <strong>Deutsch</strong> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Übersetzung synchronisiert mit `README.md` (englischer Kanon), Stand 2026-12-12.

# vidi-kernels — die Mining-Mathematik-Kernels der VIDI-Blockchain

`vidi-kernels` beantwortet genau eine Frage, und beantwortet sie für alle auf dieselbe Weise: **was berechnet eine Einheit VIDI-Mining tatsächlich?** Alles andere im Ökosystem — der Miner, der Verifizierer des Nodes, der unabhängige Auditor — leitet sich von der Definition ab, die in diesem Repository lebt.

## 1. Die Idee in einfachen Worten

VIDI ist eine Fair-Launch-Coin, deren Proof-of-Work **echte KI-Inferenz** ist: eine Mining-Einheit führt einen echten int8-Forward-Pass eines Sprachmodells auf einer GPU aus, und ein Treffer ist ein Forward-Pass, dessen Digest unter dem Schwierigkeitsziel des Netzwerks landet.

Dieser Entwurf bleibt nur dann *fair*, wenn die Berechnung **bitgenau** ist: dieselben Eingaben müssen auf der GPU jedes Miners, auf der CPU des Verifizierers und in der Neuimplementierung eines Auditors dieselben Bits liefern — bis aufs letzte Bit. Gewöhnliche Gleitkomma-GPU-Mathematik kann das nicht versprechen (zwei GPUs können dieselbe Summe unterschiedlich runden). Der Konsenspfad ist hier daher **rein integerbasiert**: die Gewichte sind int8, die Aktivierungen sind int16 mit einem pro-Tensor dynamischen Scale, die Akkumulation läuft in int32-Blöcken mit Flush zu int64, die Attention-Scores sind int64, und die transzendenten Funktionen stammen aus Integer-Lookup-Tabellen, die **zur Bauzeit eingebrannt** und bei jedem Start durch einen sha256-Fingerabdruck verifiziert werden — bei Diskrepanz wird der Start verweigert, statt zu raten.

Dieses Repository ist die einzige Quelle dieser semantischen Wahrheit, in sich abgeschlossen: das Fingerprint-Gate (`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), das eingefrorene Python-Oracle (`tools/repro/`; der Digest des eingefrorenen Originals `a413eb14ae7e6a51` ist der Provenienznachweis des Textes vor dem Export, und die ausgelieferten Exportdateien sind Byte für Byte durch `tools/repro/SHA256SUMS` gepinnt), die KAT-Vektoren, die die Integer-Primitive pinnen, und die Abgleichs-Belege in `tools/repro/report.json`.

## 2. Wie eine Mining-Einheit berechnet wird

```
Block-Seed ──► pow2-pcg64 (PCG64 + SeedSequence, Integer-Portierung)
                   │
                   ▼
        Prompt-Tokens (deterministisch aus dem Seed)
                   │
                   ▼
   int8-Forward-Pass durch die Modell-Layer         ◄── eine von drei
   (embed → [norm → GEMM → rope → attention →        Implementierungen:
    softmax → GEMM → residual] × N layers →          CPU-Referenz /
    final norm → lm head)                            WGSL-Referenz /
                   │                                 CUDA-Backend
                   ▼
        int64-Logits ──► Sampling + Digest
                   │
                   ▼
        Digest ≤ Schwierigkeitsziel ? ── Treffer : kein Treffer
```

Jeder Pfeil ist Integer-Arithmetik mit dokumentiertem Rounding. Ein Verifizierer nimmt denselben Seed, geht dieselben Pfeile entlang und muss jedes Zwischen-Bit reproduzieren — das per-Layer-Tape (eine sha256-Kette) und die finalen Logits werden Byte für Byte verglichen.

## 3. Vier Implementierungen, eine Antwort

Derselbe Forward-Pass existiert vierfach, und sie werden **absichtlich identisch** gehalten:

| Implementierung | Rolle | warum es sie gibt |
|---|---|---|
| `tools/repro/` (Python-Oracle) | eingefrorene Grundwahrheit | die ursprüngliche Spec-Kette, als Schiedsrichter eingefroren; regeneriert außerdem alle Testvektoren aus öffentlichen Gewichten |
| `crates/vidi-kernels-ref/` (Rust CPU) | portable Referenz | verifiziert die Mathematik ganz ohne GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | GPU-Referenzimplementierung | führt die echte Berechnung auf vielen Vendor-Hardwaren aus; der Schiedsrichter für GPU-Claims |
| `crates/kernels-cuda/` (NVIDIA) | Performance-Mining-Backend | was Miner auf NVIDIA-Hardware tatsächlich ausführen, Tensor-Core-Schnellpfade |

„Dreiseitige Abstimmung“ ist die ständige Disziplin: Oracle ↔ WGSL ↔ CUDA müssen bei denselben Eingaben Bit für Bit übereinstimmen, und die Belege liegen in `tools/repro/report.json`. Ein Backend, das abdriftet, ist ein Bug, keine Optimierung. WGSL bleibt die Referenzimplementierung und der Fallback; CUDA ist als Performance-Backend auf NVIDIA-Hardware sanktioniert (2026-11-17).

## 4. Woher der Miner kommt

Der Produktions-Miner ist **nicht von Hand gegen dieses Repo geschrieben**: ein Generator (`tools/gen_mine_8b_net.py` im `vidi-mine`-Repository) baut `mine_8b_net` mechanisch aus dem eingefrorenen Mining-Entscheider-Loop dieses Repos plus einem Netzwerksegment-Schwanz zusammen. Dieses Repository behält die Kernel-Bibliotheken und die vollständige Menge der `mine_8b` / `decode` / `recon`-Binaries; Node-, Konsens- und Wallet-Werkzeuge leben in ihrem eigenen Workspace.

## 5. Layout des Repositorys

| Pfad | Inhalt |
|---|---|
| `crates/pow2-pcg64/` | bitgenaue Rust-Portierung von numpy PCG64 + SeedSequence (der Genesis-Pfad zur Prompt-Seed-Ableitung); rein integerbasiert, KAT-verifiziert (`POW2_KAT`, 110 Fälle) |
| `crates/vidi-kernels-ref/` | **P0: CPU-Referenzimplementierung (Rust)** — eine 1:1-Portierung der Semantik des eingefrorenen Oracle (Digest-Pin: `tools/repro/`); `tests/conformance.rs` gleicht den öffentlichen 8B-Regenerationspfad Bit für Bit ab und gibt, wenn das generierte Pack fehlt, genau die fehlende Datei plus den öffentlichen Regenerationsbefehl aus, statt zu paniken (**PASS 2026-11-11** auf dem tied-Referenzpack) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu-Prototyp (Vulkan) → finalisierter Produktionsstack** — **End-to-End-PASS: Tape 28/28 bitgenau + Logits byteidentisch, 1s (CPU-Referenz 76.5s)**; `P1_TRACE=1` Stage-Tracing; `P1_PROFILE=1` Per-Kernel-Profiling auf dem Geräte-Takt; **gemm2-Produktionsoptimierung standardmäßig aktiv (2026-11-12, A/B 7.7×, bitgenauer PASS; `P1_GEMM2=0` fällt auf die v1-Vergleichsbasis zurück)** |
| `crates/wgpu-probe/` | P1-Voraussetzungs-Probe: Adapter-Fähigkeiten einer RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL ausgeschlossen — kein int64) |
| `crates/kernels-cuda/` | **CUDA-Performance-Backend (NVIDIA-GPUs; 2026-11-17 aufgetaut)** — WGSL bleibt die Referenzimplementierung und der Fallback; CUDA ist das Performance-Mining-Backend auf NVIDIA-Hardware, nur Integer-/Tensor-Core-Pfade, 512-Element-Chunking, Overflow fail-closed, dreiseitige Abstimmung gegen Oracle/WGSL, Toolkit-Version pro Release gepinnt. Herkunftsrecord: End-to-End-PASS 2026-11-11 — Tape 28/28 bitgenau + Logits byteidentisch, 1.07s (4090, sm_89 cubin); `P2_TRACE=1` Stage-Tracing; Umgebungsvoraussetzungen im Header-Kommentar von `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib direkt auf nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | gemeinsamer Prompt-Id-Anker (384 Tokens, 3 KB), genutzt von jedem Pack; das 0.6B-Pack selbst ist aus dem öffentlichen Baum ausgemustert, der öffentliche Konformitätsanker ist daher `vectors/p0-8b/` |
| `vectors/p0-8b/` | **öffentlicher Konformitätsanker (8B untied)** — regenerieren mit `tools/repro/gen_vectors_8b.py` aus den öffentlichen `Qwen/Qwen3-8B-Base`-Gewichten (~33 GB Gewichte, ~42 GB Pack insgesamt, nicht committet); `cargo test --release -p vidi-kernels-ref` gleicht ihn Bit für Bit ab |
| `vectors/p0-8b-n388/` | 8B-Klassen-Vektoren, `n=388`-Miner-Variante (dieselben Gewichte wie `p0-8b`; nur die Parameter des Vektorsatzes unterscheiden sich) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B-Konformitätsvektoren (untied-Pfad, 2026-11-12)** — erzeugt von `gen_vectors_14b.py` (safetensors bf16→f32 verlustfreie Aufweitung); **Oracle↔Rust Tape 40/40 + Logits byteidentisch PASS** (`p14b_route1`-Beispiel; ~74.3GB, nicht committet) |
| `tools/repro/` | **Reproduzierbarkeits-Bundle (öffentlicher Export der eingefrorenen Python-Kette)** — Oracle + 4 Vektor-Generatoren + Konstanttabellen + `report.json` (das gemessene W1/W2-Evidenz-Artefakt) + `SHA256SUMS`; Vektoren aus öffentlichen HF-Gewichten regenerieren und bitgenau abgleichen |

## 6. Schnellstart

**Die Mathematik verifizieren (keine GPU nötig)** — regeneriere das öffentliche 8B-Pack und führe dann das Konformitäts-Gate aus:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Bestehenskriterien: per-Tensor byteidentisches Gewichtspack + per-Layer x_i-Tape (sha256[:16]-Kette) bitgenau + int64-Logits byteidentisch. Hinweis zu den Ressourcen: Sobald das Material auf der Platte liegt, lädt der Abgleich den gesamten f32-Blob von ~33 GB UND baut seine auf f64 aufgeweitete Kopie — der Speicher gipfelt bei rund ~100 GB, führe ihn also auf einer Maschine mit so viel freiem RAM aus. Fehlt das Material, gibt der Test exakt aus, welche Datei fehlt, und den öffentlichen Regenerationsbefehl, statt zu paniken; existiert das Pack-Verzeichnis, ist aber unvollständig, scheitert er laut (ein partielles Pack darf niemals bestehen). Vollständige Umgebungsvariablen und Schritt-für-Schritt-Anleitungen, inklusive einer modellfreien Reproduktion der Mining-Form, stehen in `tools/repro/README.md`.

**Ein GPU-Backend prüfen (offline, ohne Netzwerk)** — das CUDA-Crate liefert kleine fail-closed-Prüfbinarys mit:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` selbst führt bei jedem Laden einen Start-KAT aus (Tape-Anker + Logits-Digest), in welchem Modus die Umgebung auch immer wählt — ein korruptes Pack oder eine korrupte Tabelle kann nicht stillschweigend bestehen.

**Mining** — der Miner wird im `vidi-mine`-Repository aus dem eingefrorenen Entscheider-Loop dieses Repos zusammengebaut; das Pool-Setup siehe dort. Auf NVIDIA-Hardware ist das CUDA-Backend der Mining-Pfad; der Layer-Streaming-Modus (`VRAM_LAYER_STREAM=1`, mit optionalen `VRAM_LOGITS_I32=1` und `VRAM_LAYER_HOST=pread`) bringt das Mining-Arbeitset auf einige GiB VRAM (gemessen: 2,576 MiB pro Prozess, stream+pread, auf dem Produktionspack) bei bescheidenen Zeitkosten pro Einheit, während der Standard-Resident-Modus ~10.4 GiB braucht.

**Durch Tracing lernen** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (Stage-Tracing für WGSL/CUDA) geben per-Stage sha256[:16]-Werte aus, die man über Implementierungen hinweg vergleichen kann; `P1_PROFILE=1` / `P3_PROFILE=1` melden die Gerätezeit pro Kernel.

## 7. Kerninvarianten (lies dies, bevor du irgendetwas anfasst)

1. **Rein-Integer-Konsensberechnung.** fp/f64 erscheint nur an dokumentierten Quantisierungs- und Rescale-Grenzen, gespiegelt vom Oracle und von Ankern gepinnt — niemals innerhalb der Layer-Arithmetik.
2. **Eingebrannte Tabellen + Fingerprint fail-closed.** Die nichtlinearen Operatoren lesen Integer-Tabellen; `verify_tables` leitet den Tabellen-Fingerabdruck an jeder Eintrittsfläche neu her und verweigert bei Diskrepanz den Start.
3. **Struktureller Overflow = zurückweisen; Wertbereichs-Sättigung = clamp** (gezählt und gemeldet). Overflow degradiert nie stillschweigend.
4. **Bitgenau oder sterben.** Jedes Backend, das auch nur um ein Bit vom Oracle abweicht, ist kaputt — egal wie schnell es ist.

## 8. Gemessene Ergebnisse

**P0-Status (Spät-Nacht 2026-11-11): PASS** — 197 Tensoren + Gains byteidentisch / 28-Layer-Tape bitgenau / Logits byteidentisch (76.5s release). Die CPU-Referenz ist eine 1:1-Portierung des eingefrorenen Oracle bei `tools/repro/` (die ausgelieferte Exportdatei ist durch `tools/repro/SHA256SUMS` gepinnt; `a413eb14ae7e6a51` ist der Provenienz-Digest des vor dem Export eingefrorenen Originals). Debug-Hilfe: `P0_TRACE=1` gibt per-Stage sha256[:16] für Layer 0 aus (vergleiche mit dem Stage-Trace auf Oracle-Seite aus demselben Oracle).

**P2-Status (Spät-Nacht 2026-11-11): PASS** — `cargo run --release -p kernels-cuda` (Windows-Host: nvcc ≥12.8 + vcvars64; die 4090 läuft einen sm_89 cubin). Tape 28/28 bitgenau / Logits byteidentisch (1.07s); `P2_TRACE=1` gibt L0/L10-Stage-Hashes aus (dieselbe Tabelle wie die P1-Anker).

**P3-Status (Spät-Nacht 2026-11-11): PASS (auf beiden GPUs abgeschlossen)** — 4090 (Ada/sm_89) anhaltend 153 tok/s (150W-Leistungswand) vs 5070 (Blackwell/sm_120) anhaltend 150 tok/s (keine Wand), Δ1.7%; End-to-End + Anker auf beiden Seiten identisch (der Linux-GPU-Host: nvcc 12.9 baute ohne sudo). build.rs ist inzwischen plattformübergreifend (`#[cfg]`-geteiltes spawn_nvcc; Linux ruft nvcc direkt auf und linkt die Stubs). Alle vier C6-Schritte sind geschlossen, und **die Kernel-Stack-Bindung ist final: WGSL, reines Rust wgpu** (dieses Crate ist als Gegenprüfer des dreiseitigen Cross-Ankers eingefroren; 2026-11-17 abgelöst — CUDA ist nun das sanktionierte NVIDIA-Performance-Backend neben WGSL, das Referenzimplementierung und Fallback bleibt). **P3_PROFILE-Profilierung (das Abnahme-Werkzeug des Gegenprüfers)**: `P3_BENCH=1 P3_PROFILE=1` zeigt gemm dominierend auf dem Geräte-Takt mit einer kleinen Launch-Blase (Launch-Bound ausgeschlossen; ein reiner Rechenengpass); die Streuung der Leistungszustände über Läufe spannt ein breites tok/s-Band. **Die WGSL-Produktionsoptimierung = nur GEMM optimieren.** Route-1-Messartefakt: `cargo run --release -p vidi-kernels-ref --example route1_bench` (Tail-Replay-Kurve Punkt für Punkt bitgenau verglichen; Engine-Einstiegspunkte `replay_tail`/`forward_snapshots`, bewacht durch die Konformitätsregression).

**gemm2-Produktionsoptimierung (2026-11-12, erstes W2-Ziel): PASS bitgenau + A/B 7.7×** — standardmäßig aktiv; `P1_GEMM2=0` fällt auf die v1-Vergleichsbasis zurück (der v1-Semantikpfad ist unangetastet). Design: ① Gewichte k-major gepackt als 4×i8 (32× Sektorenamplifikation + die 4×-Byteamplifikation auf null gebracht; Uploads ÷4); ② i32 Multiply-Accumulate innerhalb der Vertragsdomäne mit i64-Fenster-Flush (Modus 0: alle 512 Blöcke bleiben i32 mit null Overflow = Spec §4.1 Blockgrenzen-Beweis; Modus 3: WIN=8 + amax-Gate, im Fenster in der Domäne / i64 außerhalb der Domäne, die Vereinigung = §4.2 Full-Domain null semantische Grenze; Modis 1/2: i64-Aktivierungen behalten i64-Produkte); ③ rb-major / t-minor Grid-Mapping (lm-Gewichtswörter bekommen L2-Wiederverwendung über t). A/B in derselben Session (Geräte-Takt): gemm 7.7×, kernel_sum der gesamten Pipeline 4.0×.

**Zweites Ziel (2026-11-12): norm2/softmax2/q16amax2 + scores-i32-Fenster, alles bitgenau PASS** — Norm 25× / Softmax 14× / q16amax 19×; das scores-Fenster brachte nur −7% (Multiplikation ist nicht der Engpass; verstreute q/k-Reads dominieren → nächstes Ziel: eine getile Umschreibung). Die absoluten Zeiten pro Runde aus den Profiling-Slot-gesättigten Runden sind gemäß `report.json` ungültig; die Verhältnisse bleiben gültig.

**gemm2 v3 Deep-Dive (2026-11-12): 4 Outputs/Lane + zählerfreies entrolltes Fenster, bitgenau PASS** — m0 2.17×, lm 3.10× (der WIN=8-Zähler pro Produkt bestätigte sich als der lm-Übeltäter); die i64-Pfade (m1/m2) behalten ihre Produkte in i64.

**Gesamtumfang-Zahl (nach dem Profiling-Slot-Fix): v1 1947 ms → 82 ms = 23.7×** (gemm gesamt 1826→63ms = 29×). ⚠ Korrektur: das alte `PROF_SLOTS=1024` traf zufällig mit 512 Dispatches überein und ließ den Schwanz (inklusive lm) stillschweigend fallen — frühere Zahlen waren präfix-abgeschnittene Summen; die Verhältnisse halten weiterhin, die absoluten Werte folgen der Gesamtumfang-Zahl. **Abschlussstücke der Optimierungsphase**: `scores2` (16×16-Tiles im Shared Memory + 4-fach ILP, 27.4→4.48ms) + `gemm2i` (eigener Eintritt für die Modis 1/2: die i64-4-out-Variante hatte gemm2s gesamten Kernel-Registerdruck erhöht und lm in eine +40%-Regression gedrückt; in der Messung erkannt, die Eintritte wurden getrennt, um es zu isolieren → lm 14.44ms; HD==128-Hard-Contract fällt auf v1 zurück). Shader-Pinning ist mechanisch: `tests/shader_pins.rs` pinnt die COMMON/SHADERS-Literale pro Datei (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), und jedes recon-Binary pinnt die vollständige sha16 der Host-Datei (`PINNED_MAINRS_FP`) — eine Shader- oder Host-Änderung ohne Re-Pin im selben Commit scheitert beim Start. Verbleibende heiße Stellen: wsum und m0 (k-dim Staging).

### C6-Harddaten (WGSL/wgpu 0.20 · Vulkan/4090, gemessen 2026-11-11)

> Stack-Notiz (2026-12-03): der Host-Stack ist seitdem nach der wgpu-30-Host-API-Migration auf wgpu/naga **30.0.2** umgezogen; die Zahlen unten sind die Messwerte der 0.20-Ära, und die ausgelieferten Shader folgen weiterhin derselben Bitfeld-Schicht, auf wgpu 30 erneut bitgenau validiert.

1. **naga 0.20-Ära: f64-Multiplikation ist bitgenau, f64-Addition verliert Präzision** — `v=(w8·s)·GAIN` trifft die CPU-Bitmuster Bit für Bit; die Magic-Number-Rundung `(m+2^52)-2^52` bricht auf der GPU (-52.88→-52). **Fazit: f64-Semantik in WGSL darf sich nicht auf Addition stützen**.
2. Der **Fix = u64-Bitfeld-Zerlegung mit round-half-even** (IEEE-Double-Bitmanipulation, rein integerbasiert, null Abhängigkeit von f64-Addition, portabel über Backends) — in P1 End-to-End bewiesen.
3. **nagas eingebaute f64→f32-Konvertierung schneidet ab** (das korrekt rundende `cvt_f64_f32` muss eine Bitfeld-Implementierung sein); **Vulkan-FDiv-Toleranz ~2.5ulp** (f32-Division braucht die `div_f32`-Bitfeld-Implementierung: i64-Integerdivision der Signifikanden + guard/sticky round-half-even + zweigeteilter Exponent).
4. **naga-Integer-Fallstricke**: i64 `%` behandelt negative Operanden falsch (den Rest aus der abschneidenden Division bauen); u64-Division/Multiplikation ist unvertrauenswürdig (i64 im nichtnegativen Bereich nutzen); Shift-Zählwerte ≥ der Bitbreite wrappen (rne braucht einen Breiten-Guard).
5. naga-0.20-Ära-Syntaxfallstricke (vermerkt unter naga 0.20; die ausgelieferten Shader folgen ihnen weiterhin): keine `enable`-Direktive; keine 64-Bit-Literale (u64-Konstanten werden zusammengesetzt als `u64(0x80000000u)<<32`); u64-Shift-Zählwerte müssen u32 sein; der uniform-Adressraum lehnt f64 ab (storage nutzen); das eingebaute min/max macht keine Abstract-Literal-Konvertierung.
6. Backend-Matrix: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=kein INT64/F64; OpenGL=Storage-Buffer gedeckelt auf 16.

### C6-Gegenprobe: die CUDA-Seite (nvcc 13.4 · 4090, gemessen 2026-11-11)

1. Mit `--fmad=false` plus den Defaults `--prec-div=true --ftz=false` folgt CUDA-Gleitkommarechnung IEEE 754: `rint()` ist round-half-even, und f32-Division sowie f64→f32-Konvertierung runden korrekt — **keiner der sechs naga-Fallstricke oben braucht Bitfeld-Emulation**; das rne/div/cvt-Bitfeld-Quartett der WGSL-Seite fällt auf der CUDA-Seite auf null, und Device-Code kann direkt native Arithmetik nutzen und bitgenau bleiben (die zentrale Kostenlücke zwischen den beiden Routen).
2. Vier Engineering-Fallstricke (Details im Spec-Hash-Register, P2-Abschnitt): ① `cmd /C` braucht `raw_arg` (das Quote-Escaping in `args()` scheitert stillschweigend); ② CUDA 13.x `cuda.lib` trägt kein `__imp_cu*` (Shim-Bibliothek) → FFI nutzt `kind="raw-dylib"` direkt auf nvcuda.dll; ③ `-cubin` verbietet mehrere `-gencode`-Flags → ein cubin pro Architektur, der Host wählt nach Compute Capability fail-closed; ④ nvcc liest .cu-Dateien als Codepage 936, und ein UTF-8-Kommentar, dessen letztes Byte 0x5C ist, verschluckt den Zeilenumbruch → **`.cu`-Quellen müssen reines ASCII sein**.
3. Das lokale build.rs ist der Windows-Zweig (vcvars/raw_arg); der Linux-Host-Build-Pfad kam mit P3.

## 9. Schnellreferenz semantischer Fallen (Pflichtlektüre für Implementierer; Details in Spec §3/§4.2)

1. Die q16-Dynamischschritt-Division läuft tatsächlich in **fp32** (`round_f32(f32(t)/f32(step))`) — nicht f64;
2. GAIN-Kürzungstabelle: down_proj **keine Division** / o_proj ein einziges `/GAIN` / lm ein einziges `/GAIN`;
3. `round` ist immer half-to-even (separate Magic-Number-Implementierungen für f64/f32, siehe `quant.rs`);
4. freqs / sqrt_hd sind zur Bauzeit in das Vektor-Manifest eingebrannt; null pow-Abhängigkeit zur Laufzeit;
5. Struktureller Overflow (Blockgrenze) = zurückweisen; Wertbereichs-Sättigung = clamp (gezählt und gemeldet).

## Lizenz

Apache-2.0 — siehe [`LICENSE`](LICENSE).

**Wenn du diesen Code nutzt**, erlaubt dir Apache-2.0, ihn zu verwenden, zu modifizieren und weiterzuverteilen — auch in Closed-Source- und kommerziellen Produkten — ohne deine eigenen Änderungen zu veröffentlichen. Im Gegenzug halte die Zuschreibung sichtbar: liefere die [`LICENSE`](LICENSE) zusammen mit dem Code aus, halte die Copyright-/SPDX-Hinweise in den Quelldateien, halte die `NOTICE`-Inhalte, und markiere die Dateien, die du geändert hast. Du musst VIDI nicht in deiner Produkt-UI oder deinem Marketing nennen; die Pflicht hängt am verteilten Code. Du darfst den VIDI-Namen oder das Logo nicht so verwenden, als wäre dein Produkt offiziell.
