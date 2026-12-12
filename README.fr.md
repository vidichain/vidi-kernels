<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <a href="README.es.md">Español</a> · <strong>Français</strong> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> Traduction synchronisée avec `README.md` (canon anglais), en date du 2026-12-12.

# vidi-kernels — les kernels des mathématiques de minage de la chaîne VIDI

`vidi-kernels` répond à exactement une question, et y répond pour tous de la même manière : **que calcule réellement une unité de minage VIDI ?** Tout le reste de l'écosystème — le miner, le vérificateur du nœud, l'auditeur indépendant — découle de la définition qui vit dans ce dépôt.

## 1. Concept central

VIDI est une pièce à lancement équitable dont la preuve de travail est une **véritable inférence d'IA** : une unité de minage exécute une véritable passe forward int8 d'un modèle de langage sur un GPU, et un hit est une passe forward dont le digest atterrit sous la cible de difficulté du réseau.

Ce dessin ne reste *équitable* que si le calcul est **bit-exact** : les mêmes entrées doivent produire les mêmes bits sur le GPU de chaque miner, sur le CPU du vérificateur et dans la réimplémentation d'un auditeur — jusqu'au dernier bit. Les mathématiques GPU en virgule flottante ordinaires ne peuvent pas le promettre (deux GPU peuvent arrondir une même somme différemment). Le chemin de consensus ici est donc **entiers uniquement** : les poids sont int8, les activations int16 avec une échelle dynamique par tenseur, l'accumulation s'exécute en blocs int32 vidés en int64, les scores d'attention sont int64, et les fonctions transcendantes proviennent de tables de correspondance entières qui sont **gravées à la construction** et vérifiées par une empreinte sha256 à chaque démarrage — une divergence refuse de démarrer plutôt que de deviner.

Ce dépôt est la source unique de cette vérité sémantique, autonome : le garde-fou d'empreinte (`tables::verify_tables`, `fx_tables` sha16 `c4ca085b62e6de28`), l'oracle Python figé (`tools/repro/` ; le digest de l'original figé `a413eb14ae7e6a51` est la provenance du texte d'avant export, et les fichiers d'export livrés sont épinglés octet par octet par `tools/repro/SHA256SUMS`), les vecteurs KAT qui épinglent les primitives entières, et les reçus de réconciliation dans `tools/repro/report.json`.

## 2. Comment une unité de minage est calculée

```
graine de bloc ──► pow2-pcg64 (PCG64 + SeedSequence, portage entier)
                   │
                   ▼
        tokens du prompt (déterminés par la graine)
                   │
                   ▼
   passe forward int8 dans les couches du modèle ◄── l'une des trois
   (embed → [norm → GEMM → rope → attention →      implémentations :
    softmax → GEMM → residual] × N layers →        référence CPU /
    final norm → lm head)                          référence WGSL /
                   │                               backend CUDA
                   ▼
        logits int64 ──► échantillonnage + digest
                   │
                   ▼
        digest ≤ cible de difficulté ? ── hit : no-hit
```

Chaque flèche est de l'arithmétique entière avec arrondi documenté. Un vérificateur prend la même graine, suit les mêmes flèches et doit reproduire chaque bit intermédiaire — la bande par couche (une chaîne sha256) et les logits finaux sont comparés octet par octet.

## 3. Quatre implémentations, une réponse

La même passe forward existe en quatre exemplaires, et ils sont maintenus **identiques à dessein** :

| implémentation | rôle | pourquoi elle existe |
|---|---|---|
| `tools/repro/` (oracle Python) | vérité de terrain figée | la chaîne de spec originale, figée en tant qu'arbitre ; régénère aussi tous les vecteurs de test à partir des poids publics |
| `crates/vidi-kernels-ref/` (Rust CPU) | référence portable | vérifie les mathématiques sans aucun GPU (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implémentation de référence GPU | exécute le calcul réel chez de nombreux fabricants ; l'arbitre des claims GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend de minage de performance | ce que les miners exécutent réellement sur matériel NVIDIA, chemins rapides tensor-core |

La « réconciliation à trois voies » est la discipline permanente : oracle ↔ WGSL ↔ CUDA doivent concorder bit à bit sur les mêmes entrées, et les reçus vivent dans `tools/repro/report.json`. Un backend qui dérive est un bug, pas une optimisation. WGSL reste l'implémentation de référence et le repli ; CUDA est sanctionné comme backend de performance sur matériel NVIDIA (2026-11-17).

## 4. D'où vient le miner

Le miner de production n'est **pas écrit à la main contre ce dépôt** : un générateur (`tools/gen_mine_8b_net.py` dans le dépôt `vidi-mine`) assemble mécaniquement `mine_8b_net` à partir de la boucle de jugement de minage figée de ce dépôt plus une queue de segments réseau. Ce dépôt conserve les bibliothèques de kernels et l'ensemble complet des binaires `mine_8b` / `decode` / `recon` ; les outils node, consensus et wallet vivent dans leur propre espace de travail.

## 5. Organisation du dépôt

| chemin | contenus |
|---|---|
| `crates/pow2-pcg64/` | portage Rust bit-exact de numpy PCG64 + SeedSequence (le chemin de dérivation de la graine de prompt du genesis) ; entiers uniquement, vérifié par KAT (`POW2_KAT`, 110 cas) |
| `crates/vidi-kernels-ref/` | **P0 : implémentation de référence CPU (Rust)** — un portage 1:1 de la sémantique de l'oracle figé (digest épinglant : `tools/repro/`) ; `tests/conformance.rs` réconcilie bit à bit le chemin public de régénération 8B et, lorsque le pack généré est absent, affiche exactement le fichier manquant plus la commande publique de régénération au lieu de paniquer (**PASS 2026-11-11** sur le pack de référence tied) |
| `crates/kernels-wgsl/` | **P1 : prototype WGSL/wgpu (Vulkan) → pile de production finalisée** — **PASS de bout en bout : bande 28/28 bit-exact + logits identiques à l'octet près, 1s (référence CPU 76.5s)** ; `P1_TRACE=1` traçage par étape ; `P1_PROFILE=1` profilage par kernel sur l'horloge du périphérique ; **optimisation de production gemm2 activée par défaut (2026-11-12, A/B 7.7×, PASS bit-exact ; `P1_GEMM2=0` retombe sur la base de comparaison v1)** |
| `crates/wgpu-probe/` | sonde préalable à P1 : capacités de l'adaptateur RTX 4090 (Vulkan : SHADER_F64+INT64 ✓ ; Dx12/OpenGL exclus — pas d'int64) |
| `crates/kernels-cuda/` | **backend de performance CUDA (GPU NVIDIA ; dégel 2026-11-17)** — WGSL reste l'implémentation de référence et le repli ; CUDA est le backend de minage de performance sur matériel NVIDIA, chemins entiers/tensor-core uniquement, découpage en blocs de 512 éléments, débordement fail-closed, réconciliation à trois voies contre oracle/WGSL, version du toolkit épinglée par release. Registre d'origine : PASS de bout en bout 2026-11-11 — bande 28/28 bit-exact + logits identiques à l'octet près, 1.07s (4090, cubin sm_89) ; `P2_TRACE=1` traçage par étape ; exigences d'environnement dans le commentaire d'en-tête de `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib directement vers nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | ancre d'identifiants de prompt partagée (384 tokens, 3 KB) utilisée par chaque pack ; le pack 0.6B lui-même est retiré de l'arbre public, l'ancre de conformance publique est donc `vectors/p0-8b/` |
| `vectors/p0-8b/` | **ancre de conformance publique (8B untied)** — à régénérer avec `tools/repro/gen_vectors_8b.py` à partir des poids publics `Qwen/Qwen3-8B-Base` (~33 GB de poids, ~42 GB de pack au total, non committés) ; `cargo test --release -p vidi-kernels-ref` la réconcilie bit à bit |
| `vectors/p0-8b-n388/` | vecteurs de classe 8B, variante de forme miner `n=388` (mêmes poids que `p0-8b` ; seuls les paramètres du jeu de vecteurs diffèrent) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vecteurs de conformance 14B (chemin untied, 2026-11-12)** — générés par `gen_vectors_14b.py` (élargissement sans perte safetensors bf16→f32) ; **bande oracle↔Rust 40/40 + logits identiques à l'octet près : PASS** (exemple `p14b_route1` ; ~74.3GB, non committés) |
| `tools/repro/` | **paquet de reproductibilité (export public de la chaîne Python figée)** — oracle + 4 générateurs de vecteurs + tables de constantes + `report.json` (l'artefact de preuve mesuré W1/W2) + `SHA256SUMS` ; régénérez les vecteurs à partir des poids HF publics et réconciliez bit-exact |

## 6. Démarrage rapide

**Vérifier les mathématiques (aucun GPU requis)** — régénérez le pack 8B public, puis exécutez le garde-fou de conformance :

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Critères de réussite : pack de poids identique à l'octet près par tenseur + bande x_i par couche (chaîne sha256[:16]) bit-exact + logits int64 identiques à l'octet près. Attention aux ressources : une fois le matériau sur disque, la réconciliation charge l'intégralité du blob f32 de ~33 GB ET construit sa copie élargie en f64 — la mémoire culmine autour de ~100 GB, exécutez donc le test sur une machine avec autant de RAM libre. Si le matériau est absent, le test affiche exactement quel fichier manque et la commande publique de régénération au lieu de paniquer ; si le répertoire du pack existe mais est incomplet, il échoue bruyamment (un pack partiel ne doit jamais passer). Les variables d'environnement complètes et les instructions pas à pas, y compris une reproduction de la forme de minage sans modèle, sont dans `tools/repro/README.md`.

**Vérifier un backend GPU (hors ligne, sans réseau)** — le crate CUDA embarque de petits binaires de vérification fail-closed :

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` lui-même exécute un KAT de démarrage (ancres de bande + digest des logits) à chaque chargement, dans le mode que l'environnement sélectionne — un pack ou une table corrompus ne peuvent pas passer en silence.

**Miner** — le miner est assemblé dans le dépôt `vidi-mine` à partir de la boucle de jugement figée de ce dépôt ; voir ce dépôt pour la configuration du pool. Sur matériel NVIDIA, le backend CUDA est le chemin de minage ; le mode de streaming par couche (`VRAM_LAYER_STREAM=1`, avec les `VRAM_LOGITS_I32=1` et `VRAM_LAYER_HOST=pread` optionnels) ramène l'ensemble de travail de minage à quelques GiB de VRAM (mesuré : 2,576 MiB par processus, stream+pread, sur le pack de production) pour un coût de temps modeste par unité, tandis que le mode résident par défaut nécessite ~10.4 GiB.

**Apprendre par traçage** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (traçage d'étapes WGSL/CUDA) affichent des valeurs sha256[:16] par étape comparables entre implémentations ; `P1_PROFILE=1` / `P3_PROFILE=1` rapportent le temps device par kernel.

## 7. Invariants clés (à lire avant de toucher à quoi que ce soit)

1. **Calcul de consensus entiers uniquement.** fp/f64 n'apparaît qu'aux frontières documentées de quantification et de remise à l'échelle, reflété par l'oracle et épinglé par des ancres — jamais dans l'arithmétique des couches.
2. **Tables gravées + empreinte fail-closed.** Les opérateurs non linéaires lisent des tables entières ; `verify_tables` recalcule l'empreinte de la table à chaque face d'entrée et refuse de démarrer en cas de divergence.
3. **Débordement structurel = rejet ; saturation de plage de valeurs = clamp** (compté et signalé). Un débordement ne se dégrade jamais en silence.
4. **L'exactitude bit-exact n'est pas négociable.** Tout backend qui diverge de l'oracle d'un seul bit est cassé, quelle que soit sa vitesse.

## 8. Résultats mesurés

**Statut P0 (fin de nuit 2026-11-11) : PASS** — 197 tenseurs + gains identiques à l'octet près / bande 28 couches bit-exact / logits identiques à l'octet près (76.5s release). La référence CPU est un portage 1:1 de l'oracle figé dans `tools/repro/` (le fichier d'export livré est épinglé par `tools/repro/SHA256SUMS` ; `a413eb14ae7e6a51` est le digest de provenance de l'original figé d'avant export). Aide au débogage : `P0_TRACE=1` affiche les sha256[:16] par étape pour la couche 0 (à comparer au traçage d'étapes côté oracle du même oracle).

**Statut P2 (fin de nuit 2026-11-11) : PASS** — `cargo run --release -p kernels-cuda` (hôte Windows : nvcc ≥12.8 + vcvars64 ; la 4090 exécute un cubin sm_89). Bande 28/28 bit-exact / logits identiques à l'octet près (1.07s) ; `P2_TRACE=1` affiche les hachages d'étapes L0/L10 (même table que les ancres P1).

**Statut P3 (fin de nuit 2026-11-11) : PASS (soldé sur les deux GPU)** — 4090 (Ada/sm_89) soutenue 153 tok/s (mur de puissance à 150W) contre 5070 (Blackwell/sm_120) soutenue 150 tok/s (pas de mur), Δ1.7% ; bout-en-bout + ancres identiques des deux côtés (l'hôte GPU Linux : nvcc 12.9 assemblé sans sudo). build.rs est désormais multiplateforme (spawn_nvcc scindé par `#[cfg]` ; Linux invoque nvcc directement et lie les stubs). Les quatre étapes C6 sont closes, et **la liaison de la pile de kernels est finale : WGSL, wgpu Rust pur** (ce crate est gelé en tant que vérificateur croisé de l'ancrage croisé à trois voies ; remplacé le 2026-11-17 — CUDA est désormais le backend de performance NVIDIA sanctionné aux côtés de WGSL, qui reste l'implémentation de référence et le repli). **Profilage P3_PROFILE (l'outil d'acceptation du vérificateur croisé)** : `P3_BENCH=1 P3_PROFILE=1` montre gemm dominant le temps device avec une petite bulle de lancement (hypothèse launch-bound écartée ; un pur goulot de calcul) ; la variance d'état d'alimentation entre exécutions couvre une large bande de tok/s. **L'optimisation de production WGSL = optimiser uniquement GEMM.** Artefact mesuré route-1 : `cargo run --release -p vidi-kernels-ref --example route1_bench` (courbe de rejeu de queue comparée point par point bit-exactement ; points d'entrée du moteur `replay_tail`/`forward_snapshots`, gardés par la régression de conformance).

**Optimisation de production gemm2 (2026-11-12, première cible W2) : PASS bit-exact + A/B 7.7×** — activée par défaut ; `P1_GEMM2=0` retombe sur la base de comparaison v1 (le chemin sémantique v1 est intact). Conception : ① poids empilés k-major en 4×i8 (amplification de secteur 32× + l'amplification d'octets 4× annulée ; uploads ÷4) ; ② multiplication-accumulation i32 dans le domaine du contrat avec vidage de fenêtre i64 (mode 0 : les 512 blocs restent i32 avec zéro débordement = preuve de frontière de bloc §4.1 de la spec ; mode 3 : WIN=8 + porte amax, dans le domaine dans la fenêtre / i64 hors domaine, l'union = §4.2 plein domaine zéro frontière sémantique ; modes 1/2 : les activations i64 gardent leurs produits i64) ; ③ mapping de grille rb-major / t-minor (les mots de poids lm obtiennent de la réutilisation L2 à travers t). A/B en même session (horloge device) : gemm 7.7×, kernel_sum de la pipeline complète 4.0×.

**Deuxième cible (2026-11-12) : norm2/softmax2/q16amax2 + fenêtre scores i32, tout PASS bit-exact** — norme 25× / softmax 14× / q16amax 19× ; la fenêtre scores n'a gagné que −7% (la multiplication n'est pas le goulot ; les lectures dispersées q/k dominent → cible suivante : une réécriture en tuiles). Les temps absolus par tour issus des tours saturées en slots de profilage sont annulés selon `report.json` ; les rapports restent valables.

**Plongée gemm2 v3 (2026-11-12) : 4 sorties/lane + fenêtre déroulée sans compteur, PASS bit-exact** — m0 2.17×, lm 3.10× (le compteur par produit WIN=8 confirmé comme le coupable de lm) ; les chemins i64 (m1/m2) gardent leurs produits en i64.

**Chiffre pleine portée (après la correction des slots de profilage) : v1 1947 ms → 82 ms = 23.7×** (gemm total 1826→63ms = 29×). ⚠ Correction : l'ancien `PROF_SLOTS=1024` tombait par coïncidence sur 512 dispatches et abandonnait silencieusement la queue (y compris lm) — les chiffres antérieurs étaient des sommes tronquées en préfixe ; les rapports tiennent toujours, les valeurs absolues suivent le chiffre pleine portée. **Pièces de clôture de la phase d'optimisation** : `scores2` (tuiles 16×16 en mémoire partagée + ILP à 4 voies, 27.4→4.48ms) + `gemm2i` (entrée dédiée pour les modes 1/2 : la variante i64 à 4 sorties avait fait monter la pression de registres de tout le kernel gemm2 et poussé lm dans une régression de +40% ; attrapé à la mesure, les entrées ont été scindées pour l'isoler → lm 14.44ms ; le contrat dur HD==128 retombe sur v1). L'épinglage des shaders est mécanique : `tests/shader_pins.rs` épingle les littéraux COMMON/SHADERS par fichier (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), et chaque binaire recon épingle le sha16 complet du fichier hôte (`PINNED_MAINRS_FP`) — une modification du shader ou de l'hôte sans ré-épinglage dans le même commit échoue au démarrage. Points chauds restants : wsum et m0 (staging sur la dimension k).

### Données concrètes C6 (WGSL/wgpu 0.20 · Vulkan/4090, mesuré 2026-11-11)

> Note sur la pile (2026-12-03) : la pile hôte a depuis migré vers wgpu/naga **30.0.2** après la migration host-API wgpu-30 ; les chiffres ci-dessous sont les mesures de l'ère 0.20, et les shaders livrés suivent toujours la même couche de champs de bits, revalidée bit-exact sur wgpu 30.

1. **Ère naga 0.20 : la multiplication f64 est bit-exact, l'addition f64 perd en précision** — `v=(w8·s)·GAIN` retombe sur les motifs de bits du CPU bit pour bit ; l'arrondi à nombre magique `(m+2^52)-2^52` casse sur le GPU (-52.88→-52). **Conclusion : la sémantique f64 à l'intérieur de WGSL ne doit pas s'appuyer sur l'addition**.
2. Le **correctif = décomposition en champs de bits u64 avec round-half-even** (manipulation de bits IEEE-double, purement entière, zéro dépendance à l'addition f64, portable entre backends) — prouvée de bout en bout dans P1.
3. **La conversion f64→f32 intégrée de naga tronque** (le `cvt_f64_f32` correctement arrondi doit être une implémentation en champs de bits) ; **tolérance FDiv Vulkan ~2.5ulp** (la division f32 exige l'implémentation en champs de bits `div_f32` : division entière i64 des significandes + garde/sticky round-half-even + exposant à deux branches).
4. **Pièges entiers de naga** : i64 `%` gère mal les opérandes négatifs (construire le reste à partir de la division tronquée) ; la division/multiplication u64 n'est pas fiable (utiliser i64 dans le domaine non négatif) ; les comptes de décalage ≥ la largeur de bits bouclent (rne exige une garde de largeur).
5. Pièges de syntaxe de l'ère naga 0.20 (consignés sous naga 0.20 ; les shaders livrés les suivent toujours) : pas de directive `enable` ; pas de littéraux 64 bits (les constantes u64 sont assemblées en `u64(0x80000000u)<<32`) ; les comptes de décalage u64 doivent être u32 ; l'espace d'adressage uniform rejette f64 (utiliser storage) ; le min/max intégré ne fait pas de conversion de littéral abstrait.
6. Matrice des backends : Vulkan=INT64+F64+TIMESTAMP ✓ ; Dx12=pas de INT64/F64 ; OpenGL=buffer storage plafonné à 16.

### Contre-vérification C6 : le côté CUDA (nvcc 13.4 · 4090, mesuré 2026-11-11)

1. Avec `--fmad=false` plus les défauts `--prec-div=true --ftz=false`, le flottant CUDA suit IEEE 754 : `rint()` est round-half-even, et la division f32 comme la conversion f64→f32 arrondissent correctement — **aucun des six pièges naga ci-dessus n'exige d'émulation en champs de bits** ; le quatuor de champs de bits rne/div/cvt du côté WGSL tombe à zéro côté CUDA, et le code device peut utiliser l'arithmétique native directement tout en restant bit-exact (l'écart de coût central entre les deux routes).
2. Quatre pièges d'ingénierie (détails dans le registre des hachages de spec, section P2) : ① `cmd /C` exige `raw_arg` (l'échappement des guillemets dans `args()` échoue silencieusement) ; ② `cuda.lib` de CUDA 13.x ne porte pas de `__imp_cu*` (bibliothèque shim) → la FFI utilise `kind="raw-dylib"` directement vers nvcuda.dll ; ③ `-cubin` interdit plusieurs drapeaux `-gencode` → un cubin par architecture, l'hôte sélectionne par compute capability fail-closed ; ④ nvcc lit les fichiers .cu en page de codes 936, et un commentaire UTF-8 dont le dernier octet est 0x5C avale le saut de ligne → **les sources `.cu` doivent être en ASCII pur**.
3. Le build.rs local est la branche Windows (vcvars/raw_arg) ; le chemin de build hôte Linux a été livré avec P3.

## 9. Aide-mémoire des pièges sémantiques (lecture obligatoire pour les implémenteurs ; détails dans la spec §3/§4.2)

1. La division à pas dynamique q16 s'exécute en réalité en **fp32** (`round_f32(f32(t)/f32(step))`) — pas f64 ;
2. Table d'annulation GAIN : down_proj **aucune division** / o_proj un seul `/GAIN` / lm un seul `/GAIN` ;
3. `round` est toujours half-to-even (implémentations à nombre magique séparées pour f64/f32, voir `quant.rs`) ;
4. freqs / sqrt_hd sont cuits dans le manifeste de vecteurs au moment de la construction ; zéro dépendance à pow à l'exécution ;
5. Débordement structurel (frontière de bloc) = rejet ; saturation de plage de valeurs = clamp (compté et signalé).

## Licence

Apache-2.0 — voir [`LICENSE`](LICENSE).

**Si vous utilisez ce code**, Apache-2.0 vous permet de l'utiliser, de le modifier et de le redistribuer — y compris dans des produits propriétaires et commerciaux — sans publier vos propres modifications. En contrepartie, gardez l'attribution visible : livrez la [`LICENSE`](LICENSE) avec le code, conservez les mentions copyright/SPDX dans les fichiers sources, conservez le contenu de `NOTICE`, et marquez les fichiers que vous avez modifiés. Vous n'êtes pas obligé de créditer VIDI dans l'interface de votre produit ou votre marketing ; l'obligation s'attache au code distribué. Vous ne pouvez pas utiliser le nom ou le logo VIDI comme si votre produit était officiel.
