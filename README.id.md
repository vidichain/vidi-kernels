<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <strong>Bahasa Indonesia</strong> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Terjemahan ini disinkronkan dengan `README.md` (kanonik bahasa Inggris), status 2026-12-12.

# vidi-kernels — kernel matematika penambangan dari rantai VIDI

`vidi-kernels` menjawab tepat satu pertanyaan, dan menjawabnya dengan cara yang
sama untuk semua orang: **apa yang sebenarnya dihitung oleh satu unit penambangan
VIDI?** Segala hal lain di ekosistem — miner, verifikator node, auditor independen
— diturunkan dari definisi yang hidup di repositori ini.

## 1. Ide dalam kata-kata sederhana

VIDI adalah koin fair launch yang bukti kerjanya adalah **inferensi AI
sungguhan**: satu unit penambangan menjalankan satu forward pass int8 model
bahasa yang nyata pada GPU, dan sebuah hit adalah forward pass yang digest-nya
mendarat di bawah target kesulitan jaringan.

Desain itu hanya tetap *adil* jika komputasinya **bit-exact**: masukan yang sama
harus menghasilkan bit yang sama di GPU setiap miner, di CPU verifikator, dan di
implementasi-ulang auditor — hingga bit terakhir. Matematika GPU titik-mengambang
biasa tidak dapat menjanjikan itu (dua GPU bisa membulatkan jumlah yang sama
secara berbeda). Maka jalur konsensus di sini adalah **hanya-integer**: bobot
int8, aktivasi int16 dengan skala dinamis per-tensor, akumulasi berjalan dalam
blok int32 yang dibilas ke int64, skor attention int64, dan fungsi transendental
berasal dari tabel pencarian integer yang **dibakar pada saat build** dan
diverifikasi lewat sidik jari sha256 pada setiap startup — ketidakcocokan menolak
untuk berjalan alih-alih menebak.

Repositori ini adalah satu-satunya sumber kebenaran semantik itu, mandiri:
gerbang sidik jari (`tables::verify_tables`, sha16 `fx_tables`
`c4ca085b62e6de28`), oracle Python yang dibekukan (`tools/repro/`; digest
original-yang-dibekukan `a413eb14ae7e6a51` adalah bukti asal-usul teks
pra-ekspor, dan berkas ekspor yang dikirim disematkan byte demi byte oleh
`tools/repro/SHA256SUMS`), vektor KAT yang mengunci primitif-integer, dan
resitasi rekonsiliasi di `tools/repro/report.json`.

## 2. Bagaimana satu unit penambangan dihitung

```
seed blok ──► pow2-pcg64 (PCG64 + SeedSequence, port integer)
                   │
                   ▼
        prompt tokens (deterministik dari seed)
                   │
                   ▼
   forward pass int8 melewati lapisan model         ◄── satu dari tiga
   (embed → [norm → GEMM → rope → attention →         implementasi:
    softmax → GEMM → residual] × N lapisan →          referensi CPU /
    final norm → lm head)                             referensi WGSL /
                   │                                  backend CUDA
                   ▼
        int64 logits ──► sampling + digest
                   │
                   ▼
        digest ≤ target kesulitan ?── hit : no-hit
```

Setiap panah adalah aritmetika integer dengan pembulatan yang terdokumentasi.
Verifikator mengambil seed yang sama, menempuh panah-panah yang sama, dan harus
merekproduksi setiap bit antara — tape per-layer (rantai sha256) dan logits
akhir dibandingkan byte demi byte.

## 3. Empat implementasi, satu jawaban

Forward pass yang sama ada empat kali, dan semuanya sengaja dijaga **identik**:

| implementasi | peran | mengapa ada |
|---|---|---|
| `tools/repro/` (oracle Python) | kebenaran-dasar yang dibekukan | rantai spec asli, dibekukan sebagai wasit; juga meregenerasi semua vektor uji dari bobot publik |
| `crates/vidi-kernels-ref/` (Rust CPU) | referensi portabel | memverifikasi matematika tanpa GPU sama sekali (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implementasi referensi GPU | menjalankan komputasi nyata di banyak vendor; wasit untuk klaim GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend penambangan performa | yang benar-benar dijalankan miner di perangkat keras NVIDIA, jalur cepat tensor-core |

"Rekonsiliasi tiga arah" adalah disiplin yang berdiri terus: oracle ↔ WGSL ↔
CUDA harus sepakat bit demi bit pada masukan yang sama, dan resitasinya ada di
`tools/repro/report.json`. Backend yang menyimpang adalah bug, bukan optimisasi.
WGSL tetap menjadi implementasi referensi dan fallback; CUDA disahkan sebagai
backend performa pada perangkat keras NVIDIA (2026-11-17).

## 4. Dari mana miner berasal

Miner produksi **bukan ditulis-tangan terhadap repositori ini**: sebuah
generator (`tools/gen_mine_8b_net.py` di repositori `vidi-mine`) merakit
`mine_8b_net` secara mekanis dari loop hakim penambangan yang dibekukan di
repositori ini ditambah ekor segmen-jaringan. Repositori ini menyimpan pustaka
kernel dan set lengkap binari `mine_8b` / `decode` / `recon`; tooling node,
konsensus dan wallet tinggal di workspace mereka sendiri.

## 5. Tata letak repositori

| jalur | isi |
|---|---|
| `crates/pow2-pcg64/` | port Rust bit-exact dari numpy PCG64 + SeedSequence (jalur derivasi prompt-seed genesis); hanya-integer, terverifikasi KAT (`POW2_KAT`, 110 kasus) |
| `crates/vidi-kernels-ref/` | **P0: implementasi referensi CPU (Rust)** — port 1:1 dari semantik oracle (digest pins: `tools/repro/`); `tests/conformance.rs` merekonsiliasi jalur regenerasi 8B publik bit demi bit dan, ketika pak hasil generasi absen, mencetak nama file yang hilang secara persis plus perintah regenerasi publik alih-alih panik (**PASS 2026-11-11** pada pak referensi tied) |
| `crates/kernels-wgsl/` | **P1: prototipe WGSL/wgpu (Vulkan) → dituntaskan menjadi stack produksi** — **PASS end-to-end: tape 28/28 bit-exact + logits identik-byte, 1s (referensi CPU 76.5s)**; `P1_TRACE=1` pelacakan tahap; `P1_PROFILE=1` pembuatan profil per-kernel dengan jam perangkat; **optimisasi produksi gemm2 aktif secara bawaan (2026-11-12, A/B 7.7×, PASS bit-exact; `P1_GEMM2=0` kembali ke baseline pembanding v1)** |
| `crates/wgpu-probe/` | probe prasyarat P1: kapabilitas adaptor RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL dikesampingkan — tanpa int64) |
| `crates/kernels-cuda/` | **backend performa CUDA (GPU NVIDIA; dibekukan-ulang 2026-11-17)** — WGSL tetap menjadi implementasi referensi dan fallback; CUDA adalah backend penambangan performa di perangkat keras NVIDIA, hanya jalur integer/tensor-core, chunking 512 elemen, overflow fail-closed, rekonsiliasi tiga arah terhadap oracle/WGSL, versi toolkit disematkan per rilis. Catatan asal: PASS end-to-end 2026-11-11 — tape 28/28 bit-exact + logits identik-byte, 1.07s (4090, cubin sm_89); `P2_TRACE=1` pelacakan tahap; persyaratan lingkungan di komentar kepala `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib langsung ke nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | jangkar prompt-id bersama (384 token, 3 KB) yang dipakai setiap pak; pak 0.6B sendiri telah dipensiunkan dari pohon publik, sehingga jangkar konformansi publik adalah `vectors/p0-8b/` |
| `vectors/p0-8b/` | **jangkar konformansi publik (8B untied)** — regenerasi dengan `tools/repro/gen_vectors_8b.py` dari bobot publik `Qwen/Qwen3-8B-Base` (~33 GB bobot, total pak ~42 GB, tidak di-commit); `cargo test --release -p vidi-kernels-ref` merekonsiliasinya bit demi bit |
| `vectors/p0-8b-n388/` | vektor kelas-8B, varian bentuk-miner `n=388` (bobot sama dengan `p0-8b`; hanya parameter set-vektor yang berbeda) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vektor konformansi 14B (jalur untied, 2026-11-12)** — dibuat oleh `gen_vectors_14b.py` (pelebaran lossless safetensors bf16→f32); **tape oracle↔Rust 40/40 + logits PASS level-byte** (contoh `p14b_route1`; ~74.3GB, tidak di-commit) |
| `tools/repro/` | **bundel reproduksibilitas (ekspor publik dari rantai Python yang dibekukan)** — oracle + 4 generator vektor + tabel konstanta + `report.json` (artefak bukti W1/W2 terukur) + `SHA256SUMS`; regenerasi vektor dari bobot HF publik dan rekonsiliasi bit-exact |

## 6. Mulai cepat

**Verifikasi matematika (tanpa GPU)** — regenerasi pak 8B publik, lalu jalankan
gerbang konformansi:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Kriteria lolos: pak bobot identik-byte per-tensor + tape x_i per-layer (rantai
sha256[:16]) bit-exact + logits int64 identik-byte. Perhatian soal sumber
daya: setelah materialnya ada di disk, rekonsiliasi memuat seluruh blob f32
~33 GB DAN membangun salinan pelebaran f64-nya — memori memuncak sekitar
~100 GB, jadi jalankan pada mesin dengan RAM bebas sebanyak itu. Bila
materinya absen, pengujian mencetak persis berkas mana yang hilang beserta
perintah regenerasi publik alih-alih panik; bila direktori pak ada tetapi
tidak lengkap, ia gagal keras (pak parsial tidak boleh pernah lolos).
Variabel-lingkungan lengkap dan instruksi langkah-demi-langkah, termasuk
reproduksi bentuk penambangan tanpa-model, ada di `tools/repro/README.md`.

**Periksa backend GPU (offline, tanpa jaringan)** — crate CUDA membawa binari
pemeriksa fail-closed kecil:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` sendiri menjalankan KAT saat-startup (jangkar tape + digest
logits) pada setiap pemuatan, dalam mode apa pun yang dipilih lingkungan — pak
atau tabel yang rusak tidak bisa lolos diam-diam.

**Menambang** — miner dirakit di repositori `vidi-mine` dari loop hakim repo
ini; lihat repositori itu untuk penyiapan pool. Di perangkat keras NVIDIA
backend CUDA adalah jalur penambangan; mode layer-streaming
(`VRAM_LAYER_STREAM=1`, dengan opsional `VRAM_LOGITS_I32=1` dan
`VRAM_LAYER_HOST=pread`) membawa working set penambangan ke beberapa GiB VRAM
(terukur: 2,576 MiB per proses, stream+pread, pada pak produksi) dengan biaya
waktu per-unit yang moderat, sedangkan mode resid default butuh ~10.4 GiB.

**Belajar lewat pelacakan** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(pelacakan tahap WGSL/CUDA) mencetak nilai sha256[:16] per-tahap yang bisa Anda
bandingkan lintas implementasi; `P1_PROFILE=1` / `P3_PROFILE=1` melaporkan waktu
perangkat per-kernel.

## 7. Invarian kunci (baca sebelum menyentuh apa pun)

1. **Komputasi konsensus hanya-integer.** fp/f64 hanya muncul di batas
   kuantisasi dan rescale yang terdokumentasi, dicerminkan oracle dan dikunci
   jangkar — tidak pernah di dalam aritmetika lapisan.
2. **Tabel terbakar + sidik jari fail-closed.** Operator non-linear membaca
   tabel integer; `verify_tables` menurunkan-ulang sidik jari tabel di setiap
   muka masuk dan menolak berjalan saat tidak cocok.
3. **Overflow struktural = tolak; saturasi rentang nilai = clamp** (dihitung dan
   dilaporkan). Overflow tidak pernah terdegradasi diam-diam.
4. **Bit-exact atau mati.** Backend mana pun yang menyimpang dari oracle satu
   bit pun rusak, seberapa pun cepatnya.

## 8. Hasil terukur

**Status P0 (larut malam 2026-11-11): PASS** — 197 tensor + gains identik-byte /
tape 28-layer bit-exact / logits identik-byte (76.5s release). Referensi CPU
adalah port 1:1 dari oracle yang dibekukan di `tools/repro/` (berkas ekspor
yang dikirim disematkan oleh `tools/repro/SHA256SUMS`; `a413eb14ae7e6a51`
adalah digest provenance dari original pra-ekspor yang dibekukan). Alat bantu
debug: `P0_TRACE=1` mencetak sha256[:16] per-tahap untuk layer 0 (bandingkan
dengan jejak tahap sisi-oracle dari oracle yang sama).

**Status P2 (larut malam 2026-11-11): PASS** — `cargo run --release -p
kernels-cuda` (host Windows: nvcc ≥12.8 + vcvars64; 4090 menjalankan cubin
sm_89). tape 28/28 bit-exact / logits identik-byte (1.07s); `P2_TRACE=1`
mencetak hash tahap L0/L10 (tabel yang sama dengan jangkar P1).

**Status P3 (larut malam 2026-11-11): PASS (dituntaskan di kedua GPU)** — 4090
(Ada/sm_89) berkelanjutan 153 tok/s (dinding daya 150W) vs 5070
(Blackwell/sm_120) berkelanjutan 150 tok/s (tanpa dinding), Δ1.7%; end-to-end +
jangkar identik di kedua sisi (host GPU Linux: nvcc 12.9 dirakit tanpa sudo).
build.rs kini lintas-platform (spawn_nvcc dipecah `#[cfg]`; Linux men-spawn nvcc
langsung dan menautkan stub). Keempat langkah C6 dituntaskan, dan **pengikatan
stack kernel bersifat final: WGSL, wgpu Rust murni** (crate ini dibekukan sebagai
verifikator silang dari jangkar-silang tiga arah; digantikan 2026-11-17 — CUDA
kini menjadi backend performa NVIDIA yang disahkan di samping WGSL, yang tetap
menjadi implementasi referensi dan fallback). **Pembuatan profil P3_PROFILE (alat
penerimaan pemeriksa-silang)**: `P3_BENCH=1 P3_PROFILE=1` menunjukkan gemm
mendominasi waktu perangkat dengan gelembung peluncuran kecil (terikat-peluncuran
tersingkir; hambatan komputasi murni); varians status-daya antar-lari membentang
di pita tok/s yang lebar. **Optimisasi produksi WGSL = optimisasi GEMM saja.**
Artefak terukur Route-1: `cargo run --release -p vidi-kernels-ref --example
route1_bench` (kurva replay-ekor dibandingkan titik-demi-titik secara bit-exact;
titik-masuk mesin `replay_tail`/`forward_snapshots`, dijaga oleh regresi
konformansi).

**Optimisasi produksi gemm2 (2026-11-12, target W2 pertama): PASS bit-exact +
A/B 7.7×** — aktif secara bawaan; `P1_GEMM2=0` kembali ke baseline pembanding v1
(jalur semantik v1 tak disentuh). Desain: ① bobot dikemas k-major sebagai 4×i8
(amplifikasi sektor 32× + amplifikasi byte 4× di-nol-kan; unggahan ÷4); ②
perkalian-akumulasi i32 di dalam domain kontrak dengan flush jendela i64
(mode 0: seluruh 512 blok tetap i32 dengan overflow nol = bukti batas-blok §4.1
spec; mode 3: WIN=8 + gerbang amax, berjendela di-domain / i64 di-luar-domain,
gabungannya = batas-semantik-nol domain-penuh §4.2; mode 1/2: aktivasi i64
mempertahankan produk i64); ③ pemetaan grid rb-major / t-minor (kata-kata bobot
lm mendapat penggunaan-ulang L2 lintas t). A/B sesi-yang-sama (jam perangkat):
gemm 7.7×, kernel_sum pipa-penuh 4.0×.

**Target kedua (2026-11-12): norm2/softmax2/q16amax2 + jendela scores i32,
semuanya PASS bit-exact** — norm 25× / softmax 14× / q16amax 19×; jendela scores
hanya mendapat −7% (perkalian bukan hambatan; pembacaan q/k yang tersebar
mendominasi → target berikutnya: penulisan-ulang bertile). Waktu absolut
per-ronde dari ronde yang slot-profilnya jenuh dinyatakan batal per
`report.json`; rasionya tetap valid.

**Pendalaman gemm2 v3 (2026-11-12): 4 keluaran/lane + jendela terurai tanpa
penghitung, PASS bit-exact** — m0 2.17×, lm 3.10× (penghitung per-produk WIN=8
terkonfirmasi sebagai biang keladi lm); jalur i64 (m1/m2) mempertahankan
produknya di i64.

**Angka lingkup-penuh (setelah perbaikan slot-profil): v1 1947 ms → 82 ms =
23.7×** (gemm total 1826→63ms = 29×). ⚠ Koreksi: `PROF_SLOTS=1024` yang lama
kebetulan sama dengan 512 dispatch dan diam-diam menjatuhkan ekor (termasuk lm)
— angka-angka lebih awal adalah jumlah yang terpotong-awalan; rasio tetap
berlaku, nilai absolut mengikuti angka lingkup-penuh. **Potongan penutup
tahap-optimisasi**: `scores2` (tile 16×16 di memori bersama + ILP 4-arah,
27.4→4.48ms) + `gemm2i` (titik-masuk khusus untuk mode 1/2: varian 4-keluaran i64
telah menaikkan tekanan register seluruh-kernel gemm2 dan mendorong lm ke
regresi +40%; tertangkap dalam pengukuran, titik-masuknya dipecah untuk mengisolasi
→ lm 14.44ms; kontrak keras HD==128 kembali ke v1). Pinning shader itu
mekanis: `tests/shader_pins.rs` menyematkan literal COMMON/SHADERS per
berkas (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), dan
setiap binari recon menyematkan sha16 penuh berkas host (`PINNED_MAINRS_FP`)
— suntingan shader atau host tanpa re-pin dalam commit yang sama gagal saat
startup. Titik panas tersisa: wsum dan m0 (pementasan dimensi-k).

### C6 data keras terukur (WGSL/wgpu 0.20 · Vulkan/4090, terukur 2026-11-11)

> Catatan stack (2026-12-03): stack host sejak itu dimigrasikan ke wgpu/naga
> **30.0.2** setelah migrasi host-API wgpu-30; angka-angka di bawah adalah
> pengukuran era 0.20 dan shader yang dikirim masih mengikuti lapisan bit-field
> yang sama, divalidasi ulang bit-exact di wgpu 30.

1. **Era naga 0.20: perkalian f64 bit-exact, penjumlahan f64 kehilangan
   presisi** — `v=(w8·s)·GAIN` cocok dengan pola bit CPU bit demi bit;
   pembulatan magic-number `(m+2^52)-2^52` rusak di GPU (-52.88→-52).
   **Kesimpulan: semantik f64 di dalam WGSL tidak boleh bergantung pada
   penjumlahan**.
2. **Perbaikan = dekomposisi bit-field u64 dengan round-half-even** (manipulasi
   bit IEEE-double, integer murni, nol ketergantungan pada penjumlahan f64,
   portabel antar backend) — terbukti end-to-end di P1.
3. **Konversi bawaan f64→f32 milik naga memotong** (pakai `cvt_f64_f32` yang
   dibulatkan dengan benar, harus berupa implementasi bit-field); **toleransi
   FDiv Vulkan ~2.5ulp** (divisi f32 butuh implementasi bit-field `div_f32`:
   pembagian integer i64 dari signifikand + guard/sticky round-half-even +
   eksponen dua cabang).
4. **Jebakan integer naga**: i64 `%` salah menangani operand negatif (bangun
   sisa dari pembagian truncating); pembagian/perkalian u64 tidak dapat
   dipercaya (gunakan i64 di domain non-negatif); hitungan geser ≥ lebar bit
   melingkar (rne butuh penjaga lebar).
5. Jebakan sintaksis era naga 0.20 (dicatat pada naga 0.20; shader yang dikirim
   masih mengikutinya): tanpa direktif `enable`; tanpa literal 64-bit (konstanta
   u64 dirakit sebagai `u64(0x80000000u)<<32`); hitungan geser u64 harus u32;
   ruang alamat uniform menolak f64 (pakai storage); min/max bawaan tidak
   melakukan konversi literal-abstrak.
6. Matriks backend: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=tanpa INT64/F64;
   OpenGL=storage buffer terbatas 16.

### C6 silang-periksa: sisi CUDA (nvcc 13.4 · 4090, terukur 2026-11-11)

1. Dengan `--fmad=false` plus bawaan `--prec-div=true --ftz=false`,
   titik-mengambang CUDA mengikuti IEEE 754: `rint()` adalah round-half-even,
   dan pembagian f32 serta konversi f64→f32 membulatkan dengan benar — **tidak
   ada satu pun dari enam jebakan naga di atas yang membutuhkan emulasi
   bit-field**; kuartet bit-field rne/div/cvt sisi WGSL turun ke nol di sisi
   CUDA, dan kode perangkat dapat memakai aritmetika natif secara langsung dan
   tetap bit-exact (inti kesenjangan biaya antara kedua jalur).
2. Empat jebakan rekayasa (rincian di registri spec-hash, bagian P2): ① `cmd /C`
   butuh `raw_arg` (pelolosan kutip di `args()` gagal diam-diam); ② CUDA 13.x
   `cuda.lib` tidak membawa `__imp_cu*` (pustaka shim) → FFI memakai
   `kind="raw-dylib"` langsung ke nvcuda.dll; ③ `-cubin` melarang banyak flag
   `-gencode` → satu cubin per arsitektur, host memilih berdasar compute
   capability secara fail-closed; ④ nvcc membaca berkas .cu sebagai codepage
   936, dan komentar UTF-8 yang byte terakhirnya 0x5C menelan baris-baru →
   **sumber `.cu` harus ASCII murni**.
3. build.rs lokal adalah cabang Windows (vcvars/raw_arg); jalur build host Linux
   dikirim bersama P3.

## 9. Rujukan cepat jebakan-semantik (wajib dibaca bagi pengimplementasi; rincian di spec §3/§4.2)

1. Pembagian langkah-dinamis q16 sesungguhnya berjalan di **fp32**
   (`round_f32(f32(t)/f32(step))`) — bukan f64;
2. Tabel eliminasi GAIN: down_proj **tanpa pembagian** / o_proj satu `/GAIN` /
   lm satu `/GAIN`;
3. `round` selalu half-to-even (implementasi magic-number terpisah untuk
   f64/f32, lihat `quant.rs`);
4. freqs / sqrt_hd dipanggang ke dalam manifest vektor saat build; nol
   ketergantungan pow pada runtime;
5. Overflow struktural (batas blok) = tolak; saturasi rentang nilai = clamp
   (dihitung dan dilaporkan).

## Lisensi

Apache-2.0 — lihat [`LICENSE`](LICENSE).

**Jika Anda memakai kode ini**, Apache-2.0 mengizinkan Anda memakai, mengubah,
dan mendistribusikan-ulangnya — termasuk dalam produk tertutup dan komersial —
tanpa mempublikasikan perubahan Anda sendiri. Sebagai imbalannya, pertahankan
atribusi tetap terlihat: sertakan [`LICENSE`](LICENSE) bersama kode, pertahankan
pemberitahuan hak-cipta/SPDX di berkas sumber, pertahankan isi `NOTICE`, dan
tandai berkas yang Anda ubah. Anda tidak wajib mengredit VIDI di UI atau
pemasaran produk Anda; kewajiban itu menempel pada kode yang didistribusikan.
Anda tidak boleh memakai nama atau logo VIDI seolah-olah produk Anda resmi.
