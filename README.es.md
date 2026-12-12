<p><a href="README.md">English</a> · <a href="README.ar.md">العربية</a> · <a href="README.de.md">Deutsch</a> · <a href="README.el.md">Ελληνικά</a> · <strong>Español</strong> · <a href="README.fr.md">Français</a> · <a href="README.he.md">עברית</a> · <a href="README.hr.md">Hrvatski</a> · <a href="README.id.md">Bahasa Indonesia</a> · <a href="README.it.md">Italiano</a> · <a href="README.ja.md">日本語</a> · <a href="README.ko.md">한국어</a> · <a href="README.nl.md">Nederlands</a> · <a href="README.pl.md">Polski</a> · <a href="README.pt.md">Português</a> · <a href="README.ro.md">Română</a> · <a href="README.ru.md">Русский</a> · <a href="README.sk.md">Slovenčina</a> · <a href="README.sv.md">Svenska</a> · <a href="README.tr.md">Türkçe</a> · <a href="README.zh.md">中文</a></p>
> traducción sincronizada con `README.md` (canónico en inglés), estado 2026-12-12.

# vidi-kernels — los kernels de matemática de minería de la cadena VIDI

`vidi-kernels` responde exactamente a una pregunta, y se la responde a todos por
igual: **¿qué calcula en realidad una unidad de minería VIDI?** Todo lo demás del
ecosistema — el minero, el verificador del nodo, el auditor independiente — se
deriva de la definición que vive en este repositorio.

## 1. Concepto central

VIDI es una moneda de lanzamiento justo cuya prueba de trabajo es **inferencia de
IA real**: una unidad de minería ejecuta un pase hacia adelante int8 de un modelo
de lenguaje real en una GPU, y un acierto es un pase hacia adelante cuyo digest
cae bajo el objetivo de dificultad de la red.

Ese diseño solo permanece *justo* si el cálculo es **bit-exact**: las mismas
entradas deben producir los mismos bits en la GPU de cada minero, en la CPU del
verificador y en la reimplementación de un auditor — hasta el último bit. La
matemática de punto flotante habitual de GPU no puede prometerlo (dos GPU pueden
redondear la misma suma de forma distinta). Así que la ruta de consenso aquí es
**solo enteros**: los pesos son int8, las activaciones int16 con escala dinámica
por tensor, la acumulación corre en bloques int32 volcados a int64, las
puntuaciones de attention son int64, y las funciones trascendentes vienen de
tablas de búsqueda enteras que se **hornean en tiempo de compilación** y se
verifican con una huella sha256 en cada arranque — una discrepancia se niega a
arrancar en lugar de adivinar.

Este repositorio es la fuente única de esa verdad semántica, autocontenida: la
puerta de huella (`tables::verify_tables`, sha16 de `fx_tables`
`c4ca085b62e6de28`), el oráculo Python congelado (`tools/repro/`; el digest del
original congelado `a413eb14ae7e6a51` es la procedencia del texto previo a la
exportación, y los archivos de exportación distribuidos están fijados byte a
byte por `tools/repro/SHA256SUMS`), los vectores KAT
que fijan las primitivas enteras, y los recibos de reconciliación en
`tools/repro/report.json`.

## 2. Cómo se calcula una unidad de minería

```
semilla de bloque ──► pow2-pcg64 (PCG64 + SeedSequence, port entero)
                   │
                   ▼
        tokens del prompt (deterministas desde la semilla)
                   │
                   ▼
   pase int8 hacia adelante por las capas del modelo    ◄── una de tres
   (embed → [norm → GEMM → rope → attention →             implementaciones:
    softmax → GEMM → residual] × N capas →                referencia CPU /
    final norm → lm head)                                 referencia WGSL /
                   │                                      backend CUDA
                   ▼
        int64 logits ──► muestreo + digest
                   │
                   ▼
        digest ≤ objetivo de dificultad ?── acierto : sin acierto
```

Cada flecha es aritmética entera con redondeo documentado. Un verificador toma
la misma semilla, recorre las mismas flechas y debe reproducir cada bit
intermedio — el tape por capa (una cadena sha256) y los logits finales se
comparan byte a byte.

## 3. Cuatro implementaciones, una respuesta

El mismo pase hacia adelante existe cuatro veces, y se mantienen **idénticos a
propósito**:

| implementación | papel | por qué existe |
|---|---|---|
| `tools/repro/` (oráculo Python) | verdad de terreno congelada | la cadena spec original, congelada como árbitro; también regenera todos los vectores de prueba desde pesos públicos |
| `crates/vidi-kernels-ref/` (Rust CPU) | referencia portable | verifica la matemática sin GPU alguna (`cargo test`) |
| `crates/kernels-wgsl/` (WGSL/wgpu, Vulkan) | implementación de referencia en GPU | ejecuta el cómputo real en muchos fabricantes; el árbitro de las afirmaciones sobre GPU |
| `crates/kernels-cuda/` (NVIDIA) | backend de minería de rendimiento | lo que los mineros ejecutan realmente en hardware NVIDIA, rutas rápidas de tensor-core |

La «reconciliación de tres vías» es la disciplina permanente: oracle ↔ WGSL ↔
CUDA deben coincidir bit a bit sobre las mismas entradas, y los recibos viven en
`tools/repro/report.json`. Un backend que diverge es un bug, no una optimización.
WGSL sigue siendo la implementación de referencia y el fallback; CUDA está
sancionado como backend de rendimiento en hardware NVIDIA (2026-11-17).

## 4. De dónde sale el minero

El minero de producción **no está escrito a mano contra este repositorio**: un
generador (`tools/gen_mine_8b_net.py` en el repositorio `vidi-mine`) ensambla
mecánicamente `mine_8b_net` a partir del bucle juez de minería congelado de este
repositorio más una cola de segmento de red. Este repositorio conserva las
librerías de kernels y el juego completo de binarios `mine_8b` / `decode` /
`recon`; el tooling de nodo, consenso y wallet vive en su propio workspace.

## 5. Estructura del repositorio

| ruta | contenido |
|---|---|
| `crates/pow2-pcg64/` | port bit a bit a Rust de numpy PCG64 + SeedSequence (la ruta de derivación del prompt-seed del génesis); solo enteros, verificado por KAT (`POW2_KAT`, 110 casos) |
| `crates/vidi-kernels-ref/` | **P0: implementación de referencia en CPU (Rust)** — un port 1:1 de la semántica del oráculo congelado (digest que fija: `tools/repro/`); `tests/conformance.rs` reconcilia la ruta pública de regeneración 8B bit a bit y, cuando falta el paquete generado, imprime el archivo faltante exacto más el comando público de regeneración en lugar de entrar en pánico (**PASS 2026-11-11** sobre el paquete de referencia tied) |
| `crates/kernels-wgsl/` | **P1: prototipo WGSL/wgpu (Vulkan) → stack de producción finalizado** — **PASS de extremo a extremo: tape 28/28 bit a bit + logits idénticos byte a byte, 1s (referencia CPU 76.5s)**; `P1_TRACE=1` trazado por etapas; `P1_PROFILE=1` perfilado por kernel con reloj del dispositivo; **optimización de producción gemm2 activada por defecto (2026-11-12, A/B 7.7×, PASS bit a bit; `P1_GEMM2=0` vuelve a la línea base de comparación v1)** |
| `crates/wgpu-probe/` | sonda de prerrequisitos de P1: capacidades del adaptador RTX 4090 (Vulkan: SHADER_F64+INT64 ✓; Dx12/OpenGL descartados — sin int64) |
| `crates/kernels-cuda/` | **backend de rendimiento CUDA (GPU NVIDIA; descongelado 2026-11-17)** — WGSL sigue siendo la implementación de referencia y el fallback; CUDA es el backend de minería de rendimiento en hardware NVIDIA, solo rutas enteras/tensor-core, fragmentación en bloques de 512, overflow fail-closed, reconciliación de tres vías contra el oráculo/WGSL, versión del toolkit fijada por lanzamiento. Registro de origen: PASS de extremo a extremo 2026-11-11 — tape 28/28 bit a bit + logits idénticos byte a byte, 1.07s (4090, cubin sm_89); `P2_TRACE=1` trazado por etapas; requisitos de entorno en el comentario de cabecera de `crates/kernels-cuda/build.rs` (nvcc ≥12.8 + vcvars, FFI raw-dylib directo a nvcuda.dll) |
| `vectors/p0-06b/ids.i64.bin` | ancla prompt-id compartida (384 tokens, 3 KB) usada por todos los paquetes; el paquete 0.6B en sí está retirado del árbol público, así que el ancla pública de conformidad es `vectors/p0-8b/` |
| `vectors/p0-8b/` | **ancla pública de conformidad (8B untied)** — regenera con `tools/repro/gen_vectors_8b.py` desde pesos públicos `Qwen/Qwen3-8B-Base` (~33 GB de pesos, ~42 GB de paquete en total, no se sube al repositorio); `cargo test --release -p vidi-kernels-ref` lo reconcilia bit a bit |
| `vectors/p0-8b-n388/` | vectores de clase 8B, variante en forma de minero con `n=388` (mismos pesos que `p0-8b`; solo difieren los parámetros del conjunto de vectores) — `tools/repro/gen_vectors_8b_n388.py` |
| `vectors/p0-14b/` | **vectores de conformidad 14B (ruta untied, 2026-11-12)** — generados por `gen_vectors_14b.py` (ensanchamiento sin pérdida safetensors bf16→f32); **tape oráculo↔Rust 40/40 + logits PASS a nivel de byte** (ejemplo `p14b_route1`; ~74.3GB, no se sube al repositorio) |
| `tools/repro/` | **paquete de reproducibilidad (exportación pública de la cadena Python congelada)** — oráculo + 4 generadores de vectores + tablas de constantes + `report.json` (el artefacto de evidencia W1/W2 medido) + `SHA256SUMS`; regenera vectores desde pesos HF públicos y reconcilia bit a bit |

## 6. Inicio rápido

**Verifica la matemática (sin GPU)** — regenera el paquete público 8B y ejecuta
la puerta de conformidad:

```powershell
cd vidi-kernels
python -I tools/repro/gen_vectors_8b.py   # needs the public Qwen/Qwen3-8B-Base weights (~33 GB weights, ~42 GB pack)
cargo test --release -p vidi-kernels-ref
```

Criterios de paso: paquete de pesos idéntico byte a byte por tensor + tape x_i
por capa (cadena sha256[:16]) bit a bit + logits int64 idénticos byte a byte.
Aviso sobre recursos: una vez que el material está en disco, la reconciliación
carga el blob f32 completo de ~33 GB Y construye su copia ensanchada a f64 — la
memoria llega a un pico de unos ~100 GB, así que ejecútalo en una máquina con
esa cantidad de RAM libre. Si el material falta, el test imprime exactamente
qué archivo falta y el comando
público de regeneración en lugar de entrar en pánico; si el directorio del
paquete existe pero está incompleto, falla estruendosamente (un paquete parcial
nunca debe pasar). Las variables de entorno completas y las instrucciones paso a
paso, incluida una reproducción de forma de minería sin modelo, están en
`tools/repro/README.md`.

**Comprueba un backend de GPU (sin conexión, sin red)** — el crate CUDA trae
pequeños binarios de comprobación fail-closed:

```
cargo run --release -p kernels-cuda --bin check_set_ids -- vectors/p0-8b-n388   # input-path round-trip
cargo run --release -p kernels-cuda --bin b2c_tape     -- vectors/p0-8b-n388   # per-layer tape vs pack oracle
```

`Forward::load` por sí mismo ejecuta un KAT de arranque (anclas de tape + digest
de logits) en cada carga, en el modo que el entorno elija — un paquete o tabla
corruptos no pueden pasar en silencio.

**Minar** — el minero se ensambla en el repositorio `vidi-mine` a partir del
bucle juez congelado de este repo; consulta ese repositorio para la
configuración del pool. En hardware NVIDIA el backend CUDA es la ruta de
minería; el modo de streaming por capas (`VRAM_LAYER_STREAM=1`, con
`VRAM_LOGITS_I32=1` y `VRAM_LAYER_HOST=pread` opcionales) lleva el conjunto de
trabajo de minería a unos pocos GiB de VRAM (medido: 2,576 MiB por proceso,
stream+pread, sobre el paquete de producción) a un coste modesto de tiempo por
unidad, mientras que el modo residente por defecto necesita ~10.4 GiB.

**Aprende trazando** — `P0_TRACE=1` (CPU), `P1_TRACE=1` / `P2_TRACE=1` (trazado
por etapas WGSL/CUDA) imprimen valores sha256[:16] por etapa que puedes comparar
entre implementaciones; `P1_PROFILE=1` / `P3_PROFILE=1` informan del tiempo de
dispositivo por kernel.

## 7. Invariantes clave (lee antes de tocar nada)

1. **Cómputo de consenso solo enteros.** fp/f64 aparece solo en fronteras de
   cuantización y reescalado documentadas, reflejadas por el oráculo y fijadas
   por anclas — nunca dentro de la aritmética de capas.
2. **Tablas horneadas + huella fail-closed.** Los operadores no lineales leen
   tablas enteras; `verify_tables` re-deriva la huella de la tabla en cada cara
   de entrada y se niega a arrancar ante una discrepancia.
3. **Desbordamiento estructural = rechazo; saturación de rango de valores =
   clamp** (contada y reportada). El desbordamiento nunca se degrada en silencio.
4. **La exactitud bit-exact no es negociable.** Cualquier backend que diverja del oráculo en un solo
   bit está roto, sea cual sea su velocidad.

## 8. Resultados medidos

**Estado P0 (madrugada del 2026-11-11): PASS** — 197 tensores + gains idénticos
byte a byte / tape de 28 capas bit a bit / logits idénticos byte a byte (76.5s
en release). La referencia CPU es un port 1:1 del oráculo congelado en
`tools/repro/` (el archivo de exportación distribuido está fijado por
`tools/repro/SHA256SUMS`; `a413eb14ae7e6a51` es el digest de procedencia del
original congelado previo a la exportación). Ayuda de depuración: `P0_TRACE=1`
imprime los sha256[:16] por etapa de la capa 0 (compáralos con el trazado de
etapas del lado del oráculo, del mismo oráculo).

**Estado P2 (madrugada del 2026-11-11): PASS** — `cargo run --release -p
kernels-cuda` (host Windows: nvcc ≥12.8 + vcvars64; la 4090 ejecuta un cubin
sm_89). tape 28/28 bit a bit / logits idénticos byte a byte (1.07s);
`P2_TRACE=1` imprime los hashes de etapa L0/L10 (la misma tabla que los anclas
de P1).

**Estado P3 (madrugada del 2026-11-11): PASS (cerrado en ambas GPU)** — 4090
(Ada/sm_89) sostenidos 153 tok/s (muro de potencia de 150W) frente a 5070
(Blackwell/sm_120) sostenidos 150 tok/s (sin muro), Δ1.7%; extremo a extremo +
anclas idénticos en ambos lados (el host GPU Linux: nvcc 12.9 ensambló sin
sudo). build.rs ya es multiplataforma (spawn_nvcc dividido con `#[cfg]`; Linux
lanza nvcc directamente y enlaza los stubs). Los cuatro pasos de C6 están
cerrados, y **la unión del stack de kernels es final: WGSL, wgpu Rust puro**
(este crate queda congelado como verificador de contraste de los anclas cruzados
de tres vías; reemplazado el 2026-11-17 — CUDA es ahora el backend de rendimiento
NVIDIA sancionado junto a WGSL, que sigue siendo la implementación de referencia
y el fallback). **Perfilado P3_PROFILE (la herramienta de aceptación del
contraste cruzado)**: `P3_BENCH=1 P3_PROFILE=1` muestra a gemm dominando el
tiempo del dispositivo con una pequeña burbuja de lanzamiento (descartado cuello
de botella de lanzamiento; cuello de botella puro de cómputo); la varianza de
estado de energía entre ejecuciones abarca una banda amplia de tok/s. **La
optimización de producción WGSL = optimizar solo GEMM.** Artefacto medido de
Route-1: `cargo run --release -p vidi-kernels-ref --example route1_bench` (curva
de replay de la cola comparada punto por punto bit a bit; puntos de entrada del
motor `replay_tail`/`forward_snapshots`, custodiados por la regresión de
conformidad).

**Optimización de producción gemm2 (2026-11-12, primer objetivo W2): PASS bit a
bit + A/B 7.7×** — activada por defecto; `P1_GEMM2=0` vuelve a la línea base de
comparación v1 (la ruta semántica v1 está intacta). Diseño: ① pesos empaquetados
k-major como 4×i8 (amplificación de sector 32× + la amplificación de bytes 4×
anulada; subidas ÷4); ② multiplicación-acumulación i32 dentro del dominio del
contrato con vaciado de ventana i64 (modo 0: los 512 bloques enteros se quedan
en i32 con desbordamiento cero = prueba de frontera de bloque §4.1 de la spec;
modo 3: WIN=8 + compuerta amax, con ventana en dominio / i64 fuera de dominio,
la unión = frontera-semántica-cero de dominio completo §4.2; modos 1/2: las
activaciones i64 mantienen sus productos en i64); ③ mapeo de grid rb-major /
t-minor (las palabras de pesos de lm obtienen reúso de L2 a lo largo de t). A/B
en la misma sesión (reloj del dispositivo): gemm 7.7×, kernel_sum de pipeline
completo 4.0×.

**Segundo objetivo (2026-11-12): norm2/softmax2/q16amax2 + ventana scores i32,
todo PASS bit a bit** — norm 25× / softmax 14× / q16amax 19×; la ventana scores
ganó solo −7% (la multiplicación no es el cuello de botella; las lecturas
dispersas de q/k dominan → siguiente objetivo: una reescritura en mosaicos). Los
tiempos absolutos por ronda de las rondas con ranuras de perfilado saturadas
quedan anulados según `report.json`; las ratios siguen siendo válidas.

**Profundización gemm2 v3 (2026-11-12): 4 salidas/lane + ventana desenrollada
sin contadores, PASS bit a bit** — m0 2.17×, lm 3.10× (el contador por producto
WIN=8 confirmado como culpable de lm); las rutas i64 (m1/m2) mantienen sus
productos en i64.

**Cifra de alcance completo (tras la corrección de ranuras de perfilado): v1
1947 ms → 82 ms = 23.7×** (gemm total 1826→63ms = 29×). ⚠ Corrección: el viejo
`PROF_SLOTS=1024` resultaba ser exactamente 512 dispatchs y descartaba en
silencio la cola (incluido lm) — las cifras anteriores eran sumas truncadas por
el prefijo; las ratios siguen en pie, los valores absolutos siguen la cifra de
alcance completo. **Piezas de cierre de la etapa de optimización**: `scores2`
(mosaicos de 16×16 en memoria compartida + ILP de 4 vías, 27.4→4.48ms) +
`gemm2i` (entrada dedicada para los modos 1/2: la variante de 4 salidas i64 había
elevado la presión de registros de todo el kernel gemm2 y empujado a lm a una
regresión de +40%; atrapada en la medición, se separaron las entradas para
aislarla → lm 14.44ms; el contrato duro HD==128 vuelve a v1). El pin de shaders
es mecánico: `tests/shader_pins.rs` fija los literales COMMON/SHADERS por
archivo (`fc9696216f6697cc` / `361d59584e6581ab` / `8a5a71cb5d47d34e`), y cada
binario recon fija el sha16 completo del archivo host (`PINNED_MAINRS_FP`) —
una edición del shader o del host sin una re-fijación en el mismo commit falla
al arrancar. Puntos calientes restantes: wsum y m0 (escenificación de la dimensión k).

### C6 datos duros (WGSL/wgpu 0.20 · Vulkan/4090, medido 2026-11-11)

> Nota de stack (2026-12-03): el stack del host se migró después a wgpu/naga
> **30.0.2** tras la migración host-API de wgpu-30; las cifras de abajo son las
> mediciones de la era 0.20 y los shaders enviados siguen la misma capa de
> bit-fields, revalidados bit a bit en wgpu 30.

1. **Era naga 0.20: la multiplicación f64 es bit a bit, la suma f64 pierde
   precisión** — `v=(w8·s)·GAIN` coincide con los patrones de bits de la CPU bit
   a bit; el redondeo por número mágico `(m+2^52)-2^52` se rompe en la GPU
   (-52.88→-52). **Conclusión: la semántica f64 dentro de WGSL no debe apoyarse
   en la suma**.
2. **La corrección = descomposición en bit-fields u64 con round-half-even**
   (manipulación de bits IEEE-double, enteros puros, cero dependencia de la suma
   f64, portable entre backends) — probada de extremo a extremo en P1.
3. **La conversión f64→f32 incorporada de naga trunca** (la `cvt_f64_f32`
   correctamente redondeada debe ser una implementación por bit-fields);
   **tolerancia FDiv de Vulkan ~2.5ulp** (la división f32 necesita la
   implementación por bit-fields `div_f32`: división entera i64 de los
   significandos + guard/sticky round-half-even + exponente de dos ramas).
4. **Trampas enteras de naga**: i64 `%` maneja mal los operandos negativos
   (construye el resto a partir de la división con truncamiento); la
   división/multiplicación u64 no es de fiar (usa i64 en el dominio no negativo);
   los conteos de desplazamiento ≥ el ancho de bit envuelven (rne necesita un
   guardia de ancho).
5. Trampas de sintaxis de la era naga 0.20 (registradas en naga 0.20; los
   shaders enviados las siguen): sin directiva `enable`; sin literales de 64
   bits (las constantes u64 se ensamblan como `u64(0x80000000u)<<32`); los
   conteos de desplazamiento u64 deben ser u32; el espacio de direcciones uniform
   rechaza f64 (usa storage); el min/max incorporado no hace conversión de
   literales abstractos.
6. Matriz de backends: Vulkan=INT64+F64+TIMESTAMP ✓; Dx12=sin INT64/F64;
   OpenGL=storage buffer limitado a 16.

### C6 contraste cruzado: el lado CUDA (nvcc 13.4 · 4090, medido 2026-11-11)

1. Con `--fmad=false` más los valores por defecto `--prec-div=true --ftz=false`,
   el punto flotante de CUDA sigue IEEE 754: `rint()` es round-half-even, y la
   división f32 y la conversión f64→f32 redondean correctamente — **ninguna de
   las seis trampas de naga anteriores necesita emulación por bit-fields**; el
   cuarteto de bit-fields rne/div/cvt del lado WGSL cae a cero en el lado CUDA,
   y el código del dispositivo puede usar aritmética nativa directamente y
   seguir siendo bit a bit (la brecha de coste central entre ambas rutas).
2. Cuatro trampas de ingeniería (detalles en el registro de hashes de spec,
   sección P2): ① `cmd /C` necesita `raw_arg` (el escapado de comillas en
   `args()` falla en silencio); ② CUDA 13.x `cuda.lib` no trae `__imp_cu*`
   (librería shim) → FFI usa `kind="raw-dylib"` directo a nvcuda.dll; ③ `-cubin`
   prohíbe múltiples flags `-gencode` → un cubin por arquitectura, el host elige
   por compute capability de forma fail-closed; ④ nvcc lee los .cu como
   codepage 936, y un comentario UTF-8 cuyo último byte es 0x5C se traga el
   salto de línea → **los fuentes `.cu` deben ser ASCII puro**.
3. El build.rs local es la rama Windows (vcvars/raw_arg); la ruta de construcción
   en host Linux se envió con P3.

## 9. Referencia rápida de trampas semánticas (lectura obligada para implementadores; detalles en spec §3/§4.2)

1. La división de paso dinámico de q16 en realidad corre en **fp32**
   (`round_f32(f32(t)/f32(step))`) — no f64;
2. Tabla de cancelación de GAIN: down_proj **sin división** / o_proj un único
   `/GAIN` / lm un único `/GAIN`;
3. `round` es siempre half-to-even (implementaciones separadas por número mágico
   para f64/f32, ver `quant.rs`);
4. freqs / sqrt_hd se hornean en el manifiesto de vectores en tiempo de
   compilación; cero dependencia de pow en runtime;
5. Desbordamiento estructural (frontera de bloque) = rechazo; saturación de
   rango de valores = clamp (contada y reportada).

## Licencia

Apache-2.0 — ver [`LICENSE`](LICENSE).

**Si usas este código**, Apache-2.0 te permite usarlo, modificarlo y
redistribuirlo — incluidos productos cerrados y comerciales — sin publicar tus
propios cambios. A cambio, mantén la atribución visible: envía el
[`LICENSE`](LICENSE) junto con el código, conserva los avisos de copyright/SPDX
en los archivos fuente, conserva el contenido de `NOTICE`, y marca los archivos
que cambies. No tienes que acreditar a VIDI en la interfaz o el marketing de tu
producto; la obligación se adhiere al código distribuido. No puedes usar el
nombre o el logo de VIDI como si tu producto fuera oficial.
