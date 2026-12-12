<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <strong>Türkçe</strong> · <a href="README.sv.md">Svenska</a> · <a href="README.zh.md">中文</a></p>
> çeviri, `README.md` (İngilizce kanon) ile eşitlenmiş durumda, 2026-12-12.

# vidi-kernels — VIDI zincirinin madencilik-matematiği çekirdekleri

`vidi-kernels` tam olarak tek bir soruyu yanıtlar ve herkese aynı şekilde yanıt verir: **VIDI'de bir madencilik birimi gerçekte neyi hesaplar?** Ekosistemdeki geri kalan her şey — madenci, düğümün doğrulayıcısı, bağımsız denetçi — bu depoda yaşayan tanımdan türetilir.

## 1. Temel kavram

VIDI, iş ispatı **gerçek AI çıkarımı** olan adil lansmanlı bir coindir: madencilik birimi bir GPU üzerinde bir dil modelinin gerçek bir int8 ileri geçişini çalıştırır ve isabet, özeti ağ zorluk hedefinin altına düşen ileri geçiştir.

Bu tasarım yalnızca hesap **bit-exact** olduğu sürece *adil* kalır: aynı girdiler her madencinin GPU'sunda, doğrulayıcının CPU'sunda ve bir denetçinin yeniden uygulamasında son bite kadar aynı bitleri üretmelidir. GPU'daki sıradan kayan nokta matematiği bunu vaat edemez (iki GPU aynı toplamı farklı yuvarlayabilir). Bu yüzden buradaki konsensus yolu **yalnızca tam sayılıdır**: ağırlıklar int8, aktivasyonlar tensör başına dinamik ölçekli int16, birikim int64'e boşaltılan int32 bloklarında yürür, attention scores int64'tür ve aşkın fonksiyonlar derleme zamanında **fırınlanan** ve her açılışta bir sha256 parmak iziyle doğrulanan tam sayı arama tablolarından gelir — uyuşmazlık tahmin etmek yerine başlamayı reddeder.

Bu depo, o anlamsal gerçeğin tek kaynağıdır, kendi başına yeterli: tablo parmak izi kapısı (`tables::verify_tables`, `fx_tables` sha16'sı `c4ca085b62e6de28`), donmuş Python oracle (`tools/repro/`; donmuş özgünün özeti `a413eb14ae7e6a51` ihracat-öncesi metnin köken kanıtıdır ve sevk edilen ihraç dosyaları `tools/repro/SHA256SUMS` ile bayt bayt sabitlenmiştir), tam sayı ilkelilerini sabitleyen KAT vektörleri ve `tools/repro/report.json` içindeki uzlaştırma makbuzları.

## 2. Bir madencilik birimi nasıl hesaplanır

```
blok tohumu ──► pow2-pcg64 (PCG64 + SeedSequence, tam sayı portu)
                   │
                   ▼
        istem tokenları (tohumdan deterministik)
                   │
                   ▼
   model katmanlarından int8 ileri geçiş      ◄── üç uygulamadan
   (embed → [norm → GEMM → rope → attention →        biri:
    softmax → GEMM → residual] × N layers →          CPU referansı /
    final norm → lm head)                            WGSL referansı /
                   │                                 CUDA arka ucu
                   ▼
        int64 logits ──► örnekleme + digest
                   │
                   ▼
        digest ≤ zorluk hedefi ? ── isabet : isabet yok
```

Her ok, belgelenmiş yuvarlamayla tam sayı aritmetiğidir. Doğrulayıcı aynı tohumu alır, aynı oklardan geçer ve her ara biti yeniden üretmelidir — katman başına tape (sha256 zinciri) ve son logits bayt bayt karşılaştırılır.

## 3. Dört uygulama, tek cevap

Aynı ileri geçiş dört kez mevcuttur ve bilerek **özdeş** tutulur:

| uygulama | rol | neden var |
|---|---|---|
| `tools/repro/` (Python oracle) | donmuş hakem gerçeği | özgün şartname zinciri, hakem olarak donduruldu; ayrıca tüm test vektörlerini herkese açık ağırlıklardan yeniden üretir |
| `crates/vidi-kernels-ref/` (Rust CPU) | taşınabilir referans | matematiği hiç GPU olmadan doğrular (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | GPU referans uygulaması | gerçek hesabı birçok üreticide çalıştırır; GPU iddialarının hakemi |
| `crates/kernels-cuda/` (NVIDIA) | performans madenciliği arka ucu | madencilerin NVIDIA donanımında gerçekte çalıştırdığı şey, tensor-core hızlı yolları |

„Üç yönlü uzlaştırma" süregelen disiplindir: oracle ↔ WGSL ↔ CUDA aynı girdiler üzerinde bit bit uyuşmalıdır ve makbuzlar `tools/repro/report.json` içinde yaşar. Sapan bir arka uç bir hatadır, optimizasyon değil. WGSL referans uygulama ve yedek olarak kalır; CUDA, NVIDIA donanımında performans arka ucu olarak onaylandı (2026-11-17).

## 4. Madenci nereden geliyor

Üretim madencisi **bu depoya el yazısıyla yazılmadı**: bir üretici (`vidi-mine` deposundaki `tools/gen_mine_8b_net.py`), `mine_8b_net`'i bu deponun donmuş madencilik yargı döngüsünden artı bir ağ-segmenti kuyruğundan mekanik olarak kurar. Bu depo çekirdek kütüphanelerini ve `mine_8b` / `decode` / `recon` ikili dosyalarının tam setini elinde tutar; düğüm, konsensus ve cüzdan araçları kendi çalışma alanında yaşar.

## 5. Depo yerleşimi

| yol | içerik |
|---|---|
| `crates/pow2-pcg64/` | numpy PCG64 + SeedSequence'in bit-exact Rust portu (genesis istem-tohum türetme yolu); yalnızca tam sayı, KAT ile doğrulanmış (`POW2_KAT`, 110 durum) |
| `crates/vidi-kernels-ref/` | **P0: CPU referans uygulaması (Rust)** — donmuş oracle'ın semantiğinin 1:1 portu (özet sabitler: `tools/repro/`); `tests/conformance.rs` herkese açık 8B yeniden üretim yolunu bit bit uzlaştırır ve üretilen paket yoksa panik yapmak yerine eksik dosyanın tam adını ve herkese açık yeniden üretim komutunu yazdırır (**PASS 2026-11-11**, bağlı referans paketinde) |
| `crates/kernels-wgsl/` | **P1: WGSL/wgpu prototipi (Vulkan) → tamamlanmış üretim yığını** — **uçtan uca PASS: tape 28/28 bit-exact + logits bayt düzeyinde özdeş, 1s (CPU referansı 76.5s)**; aşama izleme `P1_TRACE=1`; çekirdek başına aygıt saati profilleme `P1_PROFILE=1`; **gemm2 üretim optimizasyonu varsayılan olarak açık (2026-11-12, A/B 7.7×, bit-exact PASS; `P1_GEMM2=0` v1 karşılaştırma temeline döner)** |
| `crates/wgpu-probe/` | P1 ön koşul araştırması: RTX 4090 adaptör yetenekleri (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL elenmiştir — int64 yok) |
| `crates/kernels-cuda/` | **CUDA performans arka ucu (NVIDIA GPU'lar; 2026-11-17 çözülme)** — WGSL referans uygulama ve yedek olarak kalır; CUDA, NVIDIA donanımında performans madenciliği arka ucudur, yalnızca tam sayı/tensor-core yolları, 512 elemanlı parçalama, taşma fail-closed, oracle/WGSL'e karşı üç yönlü uzlaştırma, araç takımı sürümü her sürüm için sabitlenir. Köken kaydı: uçtan uca PASS 2026-11-11 — tape 28/28 bit-exact + logits bayt düzeyinde özdeş, 1.07s (4090, sm_89 cubin); aşama izleme `P2_TRACE=1`; ortam gereksinimleri `crates/kernels-cuda/build.rs` başlık yorumundadır (nvcc ≥12.8 + vcvars, FFI raw-dylib doğrudan nvcuda.dll'e) |
| `vectors/p0-06b/ids.i64.bin` | her paketin kullandığı paylaşılan istem-kimlik çapası (384 token, 3 KB); 0.6B paketinin kendisi genel ağaçtan emekliye ayrıldı, bu yüzden herkese açık uygunluk çapası `vectors/p0-8b/` |
| `vectors/p0-8b/` | **herkese açık uygunluk çapası (8B untied)** — herkese açık `Qwen/Qwen3-8B-Base` ağırlıklarından `tools/repro/gen_vectors_8b.py` ile yeniden üretin (~33 GB ağırlık, ~42 GB toplam paket, depoya gönderilmez); `cargo test --release -p vidi-kernels-ref` onu bit bit uzlaştırır |
| `vectors/p0-8b-n388/` | 8B sınıfı vektörler, madenci biçimli `n=388` varyantı (`p0-8b` ile aynı ağırlıklar; yalnızca vektör kümesi parametreleri farklı) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **14B uygunluk vektörleri (untied yol, 2026-11-12)** — `gen_vectors_14b.py` ile üretilmiştir (safetensors'tan kayıpsız bf16→f32 genişletmesi); **oracle↔Rust tape 40/40 + logits bayt düzeyinde PASS** (`p14b_route1` örneği; ~74.3GB, depoya gönderilmez) |
| `tools/repro/` | **yeniden üretilebilirlik paketi (donmuş Python zincirinin herkese açık ihracı)** — oracle + 4 vektör üreteci + sabit tablolar + `report.json` (ölçülmüş W1/W2 kanıt artefaktı) + `SHA256SUMS`; vektörleri herkese açık HF ağırlıklarından yeniden üretin ve bit-exact karşılaştırın |

## 6. Hızlı başlangıç

**Matematiği doğrulayın (GPU gerekmez)** — herkese açık 8B paketini yeniden üretin, sonra uygunluk kapısını çalıştırın:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Geçiş ölçütleri: tensör başına bayt düzeyinde özdeş ağırlık paketi + katman başına x_i tape'i (sha256[:16] zinciri)
bit-exact + int64 logits bayt düzeyinde özdeş. Kaynak uyarısı: malzeme diske indikten sonra uzlaştırma, ~33 GB'lık f32 kütlesinin tamamını yükler VE f64'e genişletilmiş kopyasını da oluşturur — bellek ~100 GB civarında zirve yapar; bu kadar boş RAM'i olan bir makinede çalıştırın. Malzeme yoksa test, hangi dosyanın eksik olduğunu ve herkese açık
yeniden üretim komutunu tam olarak yazdırır, panik yapmaz; paket dizini var ama eksikse yüksek sesle başarısız olur (kısmi bir paket asla geçmemelidir). Ortam değişkenleri ve adım adım yönergelerin
tamamı, modelsiz madencilik-formu yeniden üretimi de dahil, `tools/repro/README.md` içindedir.

**GPU arka ucunu denetleyin (çevrimdışı, ağ yok)** — CUDA crate, fail-closed küçük kontrol ikili dosyalarıyla gelir:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` kendisi her yüklemede bir açılış KAT'ı çalıştırır (tape çapaları + logits özeti), ortamın seçtiği modda ne olursa olsun — bozuk bir paket ya da tablo sessizce geçemez.

**Madencilik yapın** — madenci, `vidi-mine` deposunda bu deponun donmuş yargı döngüsünden kurulur; havuz kurulumu için o depoya bakın. NVIDIA donanımında madencilik yolu CUDA arka ucudur; katman-akışı modu
(`VRAM_LAYER_STREAM=1`, isteğe bağlı `VRAM_LOGITS_I32=1` ve
`VRAM_LAYER_HOST=pread` ile) madencilik çalışma setini birkaç GiB VRAM'e
indirir (ölçüldü: süreç başına 2,576 MiB, stream+pread, üretim paketinde), birim başına mütevazı bir zaman maliyetiyle; varsayılan yerleşik mod ise ~10.4 GiB ister.

**İzleyerek öğrenin** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1`
(WGSL/CUDA aşama izleme), uygulamalar arasında karşılaştırabileceğiniz aşama başına sha256[:16] değerleri yazdırır; `P1_PROFILE=1` / `P3_PROFILE=1` çekirdek başına aygıt süresini raporlar.

## 7. Ana değişmezler (herhangi bir şeye dokunmadan önce okuyun)

1. **Yalnızca tam sayılı konsensus hesabı.** fp/f64 yalnızca belgelenmiş nicemleme ve
   yeniden ölçekleme sınırlarında görünür; oracle'da yansıtılır ve çapalarla sabitlenir — asla katman aritmetiğinin içinde değil.
2. **Fırınlanmış tablolar + fail-closed parmak izi.** Doğrusal olmayan işleçler tam sayı tabloları okur;
   `verify_tables` tablo parmak izini her giriş yüzünde yeniden türetir ve uyuşmazlıkta başlamayı reddeder.
3. **Yapısal taşma = reddet; değer aralığı doygunluğu = sınırla** (sayılır ve raporlanır).
   Taşma asla sessizce bozulmaz.
4. **Bit-exact özelliği pazarlığa açık değildir.** Oracle'dan tek bit sapan her arka uç, ne kadar hızlı olursa olsun bozuktur.

## 8. Ölçülmüş sonuçlar

**P0 durumu (2026-11-11 gece yarısından sonra): PASS** — 197 tensör + gains bayt düzeyinde özdeş / 28 katmanlı tape
bit-exact / logits bayt düzeyinde özdeş (76.5s release). CPU referansı, `tools/repro/` altındaki herkese açık
oracle'ın 1:1 portudur (özeti `a413eb14ae7e6a51` olan donmuş özgün, ihracat-öncesi metnin köken kanıtıdır; sevk edilen ihraç dosyaları `tools/repro/SHA256SUMS` ile bayt bayt sabitlenmiştir). Hata ayıklama yardımcısı: `P0_TRACE=1`, katman 0 için aşama
başına sha256[:16] yazdırır (aynı herkese açık oracle'ın oracle tarafı aşama izlemesiyle karşılaştırın).

**P2 durumu (2026-11-11 gece yarısından sonra): PASS** — `cargo run --release -p kernels-cuda` (Windows ana
makinesi: nvcc ≥12.8 + vcvars64; 4090, sm_89 cubin çalıştırır). tape 28/28 bit-exact / logits bayt düzeyinde
özdeş (1.07s); `P2_TRACE=1`, L0/L10 aşama karmalarını yazdırır (P1 çapalarıyla aynı tablo).

**P3 durumu (2026-11-11 gece yarısından sonra): PASS (her iki GPU'da da kapatıldı)** — 4090 (Ada/sm_89) sürekli
153 tok/s (150W güç duvarı), buna karşılık 5070 (Blackwell/sm_120) sürekli 150 tok/s (duvar yok), Δ1.7%; uçtan
uca + çapalar her iki tarafta da özdeş (Linux GPU ana makinesi: nvcc 12.9 sudo olmadan kuruldu). build.rs artık
platformlar arası (`#[cfg]`-bölümlü spawn_nvcc; Linux nvcc'yi doğrudan çalıştırır ve stubları bağlar). Dört C6
adımının tamamı kapandı ve **çekirdek yığını bağlamı kesindir: WGSL, saf Rust wgpu** (bu crate, üç yönlü çapraz
çapanın çapraz kontrol doğrulayıcısı olarak dondurulmuştur; 2026-11-17'de geçersiz kılındı — CUDA artık WGSL'in
yanında onaylı NVIDIA performans arka ucudur; WGSL referans uygulama ve yedek olmayı sürdürür). **P3_PROFILE
profilleme (çapraz doğrulayıcının kabul aracı)**: `P3_BENCH=1 P3_PROFILE=1`, gemm'in küçük bir fırlatma kabarcığıyla
aygıt zamanına hükmettiğini gösterir (fırlatma sınırlı olduğu elendi; tamamen hesaplama darboğazı). Koşular
arası güç durumu değişkenliği geniş bir tok/s bandına yayılır.
**WGSL üretim optimizasyonu = yalnızca GEMM'i optimize et.** Route-1 ölçülmüş artefaktı:
`cargo run --release -p vidi-kernels-ref --example route1_bench` (kuyruk-yeniden oynatma eğrisi nokta nokta bit-exact
karşılaştırıldı; motor giriş noktaları `replay_tail`/`forward_snapshots`, uygunluk regresyonuyla korunan).

**gemm2 üretim optimizasyonu (2026-11-12, ilk W2 hedefi): bit-exact PASS + A/B 7.7×** — varsayılan olarak açık;
`P1_GEMM2=0` v1 karşılaştırma temeline döner (v1 semantik yolu dokunulmamıştır). Tasarım: ① ağırlıklar 4×i8
olarak k-major paketlenir (32× sektör güçlendirmesi + 4× bayt güçlendirmesi sıfırlanır; yüklemeler ÷4); ② sözleşme
alanı içinde i64 pencere boşaltmalı i32 çarp-akümüle (mod 0: 512 bloğun tamamı i32 kalır, sıfır taşma = şartname
§4.1 blok-sınır kanıtı; mod 3: WIN=8 + amax kapısı, alan içinde pencereli / alan dışında i64, birleşim = §4.2 tam
alanda sıfır semantik sınır; modlar 1/2: i64 aktivasyonlar çarpımlarını i64'te tutar); ③ rb-major / t-minor ızgara
eşleme (lm ağırlık sözcükleri t boyunca L2 yeniden kullanımı kazanır). Aynı oturumda A/B (aygıt saati): gemm 7.7×,
tam boru hattı kernel_sum 4.0×.

**İkinci hedef (2026-11-12): norm2/softmax2/q16amax2 + scores i32 penceresi, tamamı bit-exact PASS** — norm 25× /
softmax 14× / q16amax 19×; scores penceresi yalnızca −7% kazandı (çarpma darboğaz değildir; dağınık q/k
okumaları egemendir → sonraki hedef: karo biçimli yeniden yazım). Profil-yuvası-doyumu turlarından gelen tur başına
mutlak zamanlar `report.json` uyarınca geçersizdir; oranlar geçerliliğini korur.

**gemm2 v3 derin dalış (2026-11-12): lane başına 4 çıkış + sayacsız açılmış pencere, bit-exact PASS** — m0 2.17×,
lm 3.10× (WIN=8 ürün başına sayacın lm suçlusu olduğu doğrulandı); i64 yolları (m1/m2) çarpımlarını i64'te
tutar.

**Tam kapsam rakamı (profil-yuvası düzeltmesinden sonra): v1 1947 ms → 82 ms = 23.7×** (gemm toplamı 1826→63ms = 29×).
⚠ Düzeltme: eski `PROF_SLOTS=1024` rastlantısal olarak 512 fırlatmaya eşitti ve kuyruğu (lm dahil) sessizce
düşürdü — önceki rakamlar önek-kesilmiş toplamlardı; oranlar hâlâ geçerlidir, mutlak değerler tam kapsam
rakamını izler. **Optimizasyon aşamasının kapanış parçaları**: `scores2` (paylaşılan bellekte 16×16 karolar +
4 yönlü ILP, 27.4→4.48ms) + `gemm2i` (modlar 1/2 için ayrılmış giriş: i64 4-out varyantı gemm2'nin tüm-çekirdek
kayıt baskısını yükseltti ve lm'i +40% regresyona itti; ölçümde yakalandı, izole etmek için girişler bölündü → lm 14.44ms; katı HD==128 sözleşmesi v1'e döner). Shader sabitleme mekaniktir: `tests/shader_pins.rs`, COMMON/SHADERS literallerini dosya başına sabitler (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`) ve her recon ikili dosyası ana dosyanın tam sha16 değerini sabitler (`PINNED_MAINRS_FP`) — aynı commit içinde yeniden sabitleme yapılmadan yapılan bir shader ya da ana dosya değişikliği başlangıçta başarısız olur.
Kalan sıcak noktalar: wsum ve m0 (k-boyutu aşamalaması).

### C6 somut verileri (WGSL/wgpu 0.20 · Vulkan/4090, 2026-11-11 tarihinde ölçüldü)

> Yığın notu (2026-12-03): ana makine yığını bu arada wgpu-30 host-API
> göçünün ardından wgpu/naga **30.0.2**'ye taşındı; aşağıdaki sayılar
> 0.20 dönemine ait ölçümlerdir ve gönderilen shaderlar aynı bit-field
> katmanını izlemeye devam eder, wgpu 30 üzerinde bit-exact olarak yeniden
> doğrulanmıştır.

1. **naga 0.20 dönemi: f64 çarpımı bit-exact, f64 toplaması hassasiyet kaybeder** — `v=(w8·s)·GAIN`, CPU'nun bit
   desenlerini bit bit eşler; sihirli sayı yuvarlaması `(m+2^52)-2^52` GPU'da bozulur (-52.88→-52).
   **Sonuç: WGSL içindeki f64 semantiği toplamaya dayanmamalıdır**.
2. **Düzeltme = round-half-even ile u64 bit-alanı ayrıştırması** (IEEE-double bit işleme, tam sayısal,
   f64 toplamasına sıfır bağımlılık, arka uçlar arasında taşınabilir) — P1'de uçtan uca kanıtlandı.
3. **naga'nın gömülü f64→f32 dönüşümü keser** (doğru yuvarlanmış `cvt_f64_f32` bir bit-alanı
   uygulaması olmalıdır); **Vulkan FDiv toleransı ~2.5ulp** (f32 bölme, `div_f32` bit-alanı uygulamasını
   gerektirir: anlamlı basamakların i64 tam sayı bölmesi + guard/sticky round-half-even yuvarlaması + iki dallı üs).
4. **naga tam sayı tuzakları**: i64 `%` negatif işlenenleri yanlış işler (kalanı kesen
   bölmeden kurun); u64 bölme/çarpma güvenilmez (negatif olmayan alanda i64 kullanın); kaydırma sayıları bit
   genişliğinden büyükse sarmalanır (rne'nin genişlik koruması gerekir).
5. naga 0.20 dönemi sözdizimi tuzakları (naga 0.20 altında kaydedildi; gönderilen shaderlar bunları izlemeye devam eder): `enable` yönergesi yok; 64 bitlik sabit yok (u64 sabitleri şöyle kurulur:
   `u64(0x80000000u)<<32`); u64 kaydırma sayıları u32 olmalı; uniform adres alanı f64'ü reddeder (storage kullanın);
   gömülü min/max soyut-sabit dönüşümü yapmaz.
6. Arka uç matrisi: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=INT64/F64 yok; OpenGL=storage buffer 16 ile sınırlı.

### C6 çapraz kontrol: CUDA tarafı (nvcc 13.4 · 4090, 2026-11-11 tarihinde ölçüldü)

1. `--fmad=false` artı varsayılanlar `--prec-div=true --ftz=false` ile CUDA kayan noktası IEEE 754'ü izler:
   `rint()` round-half-even'dir ve f32 bölme ile f64→f32 dönüşümü doğru yuvarlar — **yukarıdaki altı naga
   tuzağının hiçbiri bit-alanı öykünmesi gerektirmez**; WGSL tarafındaki rne/div/cvt bit-alanı dörtlüsü CUDA
   tarafında sıfıra düşer ve aygıt kodu doğal aritmetiği doğrudan kullanıp bit-exact kalabilir (iki yol arasındaki
   asıl maliyet farkı budur).
2. Dört mühendislik tuzağı (ayrıntılar şartname hash kayıt defterinde, P2 bölümü): ① `cmd /C` `raw_arg` gerektirir
   (`args()` içindeki tırnak kaçışlaması sessizce başarısız olur); ② CUDA 13.x `cuda.lib` `__imp_cu*` taşımaz
   (shim kütüphanesi) → FFI, nvcuda.dll'e doğrudan `kind="raw-dylib"` kullanır; ③ `-cubin` birden çok `-gencode`
   bayrağını yasaklar → mimari başına bir cubin, ana makine hesaplama yeteneğine göre fail-closed seçer; ④ nvcc
   .cu dosyalarını codepage 936 olarak okur ve son baytı 0x5C olan bir UTF-8 yorum satırsonunu yutar → **`.cu`
   kaynakları saf ASCII olmalıdır**.
3. Yerel build.rs Windows dalıdır (vcvars/raw_arg); Linux ana makine derleme yolu P3 ile geldi.

## 9. Anlamsal tuzak hızlı başvurusu (uygulayıcılar için zorunlu okuma; ayrıntılar şartname §3/§4.2)

1. q16 dinamik adım bölmesi aslında **fp32** içinde çalışır (`round_f32(f32(t)/f32(step))`) — f64 değil;
2. GAIN sadeleşme tablosu: down_proj **bölme yok** / o_proj tek `/GAIN` / lm tek `/GAIN`;
3. `round` her zaman half-to-even'dir (f64/f32 için ayrı sihirli sayı uygulamaları, bkz. `quant.rs`);
4. freqs / sqrt_hd derleme zamanında vektör manifestına gömülüdür; çalışma zamanında sıfır pow bağımlılığı;
5. Yapısal taşma (blok sınırı) = reddet; değer aralığı doygunluğu = sınırla (sayılır ve raporlanır).

## Lisans

Apache-2.0 — bkz. [`LICENSE`](LICENSE).

**Bu kodu kullanıyorsanız**, Apache-2.0, kendi değişikliklerinizi yayımlamaksızın
— kapalı kaynaklı ve ticari ürünler dahil — kullanmanıza, değiştirmenize ve yeniden
dağıtmanıza izin verir. Karşılığında, atfı görünür tutun: kodun yanında
[`LICENSE`](LICENSE) dosyasını gönderin, kaynak dosyalardaki telif/SPDX bildirimlerini
koruyun, `NOTICE` içeriğini koruyun ve değiştirdiğiniz dosyaları işaretleyin. Ürününüzün
arayüzünde veya pazarlamasında VIDI'yi anmak zorunda değilsiniz; yükümlülük dağıtılan
koda bağlıdır. Ürününüz resmiymiş gibi VIDI adını veya logosunu kullanamazsınız.
