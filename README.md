# Scripts de IA local

Scripts y presets para ejecutar en local LLMs (con `llama-server`) y, próximamente, STT y TTS, ajustados para:

| Componente | Modelo |
|---|---|
| GPU | NVIDIA RTX 3060 12 GB (los monitores conectados a la placa base para dejar la VRAM entera a los modelos) |
| CPU | AMD Ryzen 5 7600X (6 núcleos / 12 hilos) |
| RAM | 32 GB |

## Estructura

```
local-ai/
├── llm/
│   ├── bin/
│   │   ├── llama.cpp-v1.1.0-dev/        # llama.cpp oficial (compilado), para Qwen, Gemma e Inkling
│   │   └── llama-prism-b12232-f702476/  # fork PrismML (release oficial), para Bonsai PTQ1_0
│   └── models/
│       ├── Qwen/Qwen3.6-35B-A3B/        # Qwen3.6-35B-A3B-MXFP4_MOE.gguf + mmproj-BF16.gguf
│       ├── Gemma/Gemma4-12B/            # gemma-4-12B-it-qat-UD-Q4_K_XL.gguf + mmproj-BF16.gguf + MTP/mtp-gemma-4-12B-it-Q4_0.gguf
│       ├── Prism/Ternary-Bonsai-2.5-27B/  # Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf + mmproj-Q8_0.gguf
│       └── Inkling/Inkling-2-Mini/      # Inkling-2-Mini-UD-IQ4_XS.gguf + mmproj-F16.gguf
├── voice/                               # STT y TTS (en preparación)
│   ├── envs/                            # un venv de uv por motor
│   ├── bin/                             # binarios nativos (whisper.cpp, etc.)
│   ├── models/{stt,tts,hf-cache}/
│   └── refs/                            # audios de referencia para clonar voz (fuera de git)
└── scripts/                             # este repositorio
    ├── .env                             # rutas (copiar de .env.example)
    ├── lib/keepawake.ps1                # bloquea la suspensión de Windows mientras hay un servidor abierto
    ├── llm/
    │   ├── presets.ini                  # router: Qwen, Gemma e Inkling (build oficial)
    │   ├── presets-prism.ini            # router: Bonsai (fork PrismML)
    │   ├── windows/
    │   │   ├── lib/common.bat           # argumentos y .env compartidos
    │   │   ├── llama-server.bat         # router con presets.ini
    │   │   ├── llama-server-prism.bat   # router con presets-prism.ini
    │   │   ├── Qwen/Qwen3.6-35B.bat
    │   │   ├── Gemma/Gemma-4-12B.bat
    │   │   ├── Inkling/Inkling-2-Mini.bat
    │   │   └── Prism/Bonsai-2.5-27B.bat
    │   └── linux/                       # mismos scripts en .sh (+ llama-build.sh, openwebui-docker.sh)
    └── lab/                             # bateria de pruebas automatizada (ver lab/README.md)
```

## Configuración

Copia `.env.example` a `.env` y ajusta las rutas, que son relativas a `scripts/`. En Linux, las `\` se convierten a `/` automáticamente. Los scripts trabajan siempre desde `scripts/` (también las rutas `../llm/models/...` de los `presets*.ini`).

```env
LLAMA_PATH="..\llm\bin\llama.cpp-v1.1.0-dev"
LLAMA_PRISM_PATH="..\llm\bin\llama-prism-b12232-f702476"
MODELS_FOLDER="..\llm\models"
```

## Uso

Todos los scripts aceptan los mismos argumentos:

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--PORT=8080` | `8080` | Puerto |
| `--HOST=127.0.0.1` | `127.0.0.1` | `0.0.0.0` para acceder desde la red local |
| `--FAST` | — | Perfil de chat (solo en los scripts por modelo) |
| `--VOICE` | — | Perfil de voz: deja VRAM para STT + TTS (de momento solo Gemma-4-12B; ver `voice/README.md`) |

### Router (varios modelos, se cargan bajo demanda)

```cmd
llm\windows\llama-server.bat              :: Qwen + Gemma + Inkling (presets.ini)
llm\windows\llama-server-prism.bat        :: Bonsai (presets-prism.ini)
```

El cliente elige el perfil con el campo `model` (`Gemma-4-12B`, `Gemma-4-12B-fast`, ...). Solo se carga un modelo a la vez (`--models-max 1`).

#### Clientes: OpenCode Desktop y Hermes Agent Desktop

Los dos apuntan al router en `http://127.0.0.1:8080/v1`, y el ID de cada modelo es el nombre del perfil.

- **OpenCode** (`~/.config/opencode/opencode.json`, proveedor `llama.cpp` con `@ai-sdk/openai-compatible`): los 9 perfiles, con
  `limit.context` igual al `ctx-size` de cada uno. Desde la CLI: `opencode run -m llama.cpp/Gemma-4-12B-fast "..."`.
  OpenCode no tiene STT ni TTS.
- **Hermes** (`%LOCALAPPDATA%\hermes\config.yaml`, `custom_providers` → `llama-local`, `model.provider: custom:llama-local`,
  por defecto `Gemma-4-12B-fast`). **Hermes rechaza modelos de menos de 64k** (`MINIMUM_CONTEXT_LENGTH`), así que solo
  se listan los perfiles agente, `Gemma-4-12B-fast` (131k), `Gemma-4-12B-voice` (65k) e `Inkling-2-Mini-fast` (65k).
  Se cambia con `/model custom:llama-local:<perfil>`. Su system prompt con herramientas ocupa ~17.7k tokens.
  **Con la voz local (STT/TTS) usar `Gemma-4-12B-voice`**, el único que cabe junto a Whisper + ZONOS. Ver "Hermes Agent" en `voice/README.md`.

### Un solo modelo

```cmd
llm\windows\Gemma\Gemma-4-12B.bat               :: perfil agente
llm\windows\Gemma\Gemma-4-12B.bat --FAST        :: perfil chat
llm\windows\Prism\Bonsai-2.5-27B.bat --PORT=1234 --HOST=0.0.0.0
```

```bash
./llm/linux/Gemma/Gemma-4-12B.sh --FAST
```

## Perfiles

Cada modelo tiene dos perfiles. En el router se llaman `[Modelo]` y `[Modelo-fast]`; en los scripts por modelo, el segundo se activa con `--FAST`.

| | Agente (`[Modelo]`) | Chat (`[Modelo-fast]` / `--FAST`) |
|---|---|---|
| Uso | Agentes y código (OpenCode, etc.) | Chat y respuestas cortas o medianas |
| Contexto | El más largo que cabe en VRAM | 32k – 131k (sin perder la calidad f16) |
| KV cache | `q8_0` (o `q4_0` si hace falta para 262k) | `f16` (máxima calidad) |
| Visión (mmproj) | En CPU (`--mmproj-device none`): deja la VRAM al contexto; las imágenes tardan más en procesarse | En GPU |

### Resultados medidos (RTX 3060 12 GB, sin monitores en la GPU)

| Perfil | Contexto | KV | Spec | tok/s | VRAM |
|---|---|---|---|---|---|
| `Qwen3.6-35B-A3B` | 262 144 | q8_0 | MTP, `n-cpu-moe 32`, budget 16k | ~55 | 11.3 GB |
| `Qwen3.6-35B-A3B-fast` | 32 768 | f16 | MTP, `n-cpu-moe 26`, budget 16k | ~60-64 | 11.5 GB |
| `Qwen4-35B-A3B` | 262 144 | q4_0 | MTP n-max 1, `n-cpu-moe 32` | ~47 | 12.0 GB |
| `Qwen4-35B-A3B-fast` | 32 768 | f16 | MTP n-max 1, `n-cpu-moe 26`, **visión en CPU** | ~51-53 | 12.0 GB |
| `Gemma-4-12B` | 262 144 | q8_0 | draft MTP | ~88 | 10.9 GB |
| `Gemma-4-12B-fast` | 131 072 | f16 | draft MTP | ~99-104 | 10.0 GB |
| `Gemma-4-12B-voice` | 65 536 | q8_0 | draft MTP, visión en GPU | ~80-89 | 8.6 GB (11.4 GB con Whisper turbo int8 + ZONOS3-Mini) |
| `Bonsai-2.5-27B` | 262 144 | q4_0 | `effort medium` | ~43-47 | 10.7 GB |
| `Bonsai-2.5-27B-fast` | 65 536 | q8_0 | MTP, `effort medium` | ~70 | 10.0 GB |
| `Inkling-2-Mini` | 131 072 | q8_0 | expertos del bucle en GPU (`-ot`), sin draft | ~33 | 11.3 GB |
| `Inkling-2-Mini-fast` | 65 536 | q8_0 | expertos del bucle en GPU (`-ot`), sin draft | ~33 | 10.6 GB |

Velocidad de generación con un prompt corto y ~1 500 tokens de respuesta. Varía en cada ejecución según cuántos tokens acepte el draft MTP.

> **Regla:** todo debe caber en la VRAM *dedicada*. Si no cabe, el driver de NVIDIA usa memoria compartida (RAM) sin avisar y la velocidad cae casi a la mitad (Bonsai con MTP a 262k: 70 → 38 tok/s). Para comprobarlo: Administrador de tareas → Rendimiento → GPU 1 → *Memoria de GPU compartida*.

## Decisiones de configuración

### Bonsai 2.5 27B (fork PrismML)

- Archivo `PTQ1_0` (1.76 bits/peso, 5.9 GB): el más rápido en NVIDIA, pero **solo funciona con el [fork PrismML](https://github.com/PrismML-Eng/llama.cpp/releases)**. El llama.cpp oficial solo carga `Q2_0`.
- Perfil agente = configuración del [video](https://www.youtube.com/watch?v=l9kGwmPO50A): contexto completo 262144, KV `q4_0`, visión en CPU, `--load-mode none`, `--fit off`, `threads 6/12`.
- Se usa el archivo `-mtp.gguf`: sin flags de spec funciona como el normal. El perfil `fast` activa MTP con el perfil `cuda-consumer` de `presets/llama.cpp/mtp-cuda.json` del repo (`--spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0`). Con MTP, 262k no cabe en 12 GB.
- Sampling de PrismML (modo thinking): `temp 1.0, top-p 0.95, top-k 20, min-p 0`.
- **`--reasoning-effort medium`** en los dos perfiles. La plantilla usa `xhigh` por defecto, y con él entró en bucle de razonamiento en una tarea de código (32k tokens sin respuesta). Bonsai solo admite `xhigh` o `medium`; según su README, `low` se comporta casi igual que `xhigh`.
- **Sin DRY:** con DRY generó código que no compilaba.

### Inkling 2 Mini (Thinking Machines)

MoE de 26B (3.4B activos) con visión y hasta 1M de contexto. Es un *looped transformer*: las capas 6-17 se ejecutan **3 veces por token** con los mismos pesos. Fuente: [video](https://www.youtube.com/watch?v=kGhnIXsJ7UE) (Q4_K_XL, 262k, KV q8, expertos en CPU, sin DSpark: 10.9 tok/s).

- **Archivos de `Mainline_Support/`** de `unsloth/Inkling-2-Mini-GGUF`, renombrados de `.gguf_file` a `.gguf`. Los de la raíz usan el formato del fork de Unsloth. Necesitan el build oficial b12611 o posterior: con uno anterior el modelo carga, pero responde basura.
- **UD-IQ4_XS en lugar de UD-Q4_K_XL:** casi la misma calidad (KLD 0.0109 frente a 0.0107), 1.9 GB menos y un 8 % más rápida (34.3 frente a 31.7 tok/s). La Q4_K_XL solo cambia los expertos de las capas 20-23 a Q8, y esas capas van en CPU.
- **Expertos del bucle en GPU con `-ot`, no `n-cpu-moe`:** `-ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU"` manda a CPU solo los expertos de las capas sin bucle. Con `--cpu-moe` o `n-cpu-moe`, el *op-offload* reserva un compute buffer de **6.8 GB** para copiar a la GPU los expertos del bucle, que no puede liberar entre pasadas. Con `--no-op-offload` el prompt se procesa 10 veces más lento. Medido con IQ4_XS y 8k:

  | Config | VRAM | Generación | Prompt (7k tokens) |
  |---|---|---|---|
  | `--cpu-moe` | 8.6 GB | 14.7 tok/s | 331 tok/s |
  | `--cpu-moe --no-op-offload` | 2.0 GB | 14.6 tok/s | 32 tok/s |
  | `-ncmoe 8 --no-op-offload` | 11.0 GB | 34.8 tok/s | 125 tok/s |
  | **expertos del bucle en GPU (`-ot`)** | **9.0 GB** | **34.4 tok/s** | **483 tok/s** |

- **Contexto:** solo 8 de las 48 pasadas de capa usan atención global (el resto es ventana de 1024), así que el KV ocupa 32 KB por token en f16. Pero el compute buffer crece con el contexto: 262k en q4_0 desborda (1 GB compartido) y solo cabe con `-ub 256`, lo que baja el prompt de 476 a 318 tok/s. Se eligió **131k q8_0** (11.3 GB) para el agente y **65k q8_0 con visión en GPU** (10.6 GB) para `fast`. 32k en f16 cabe, pero 65k en f16 no.
- **Sin DSpark:** el build oficial tiene `draft-dspark` y el drafter de `Mainline_Support` carga bien, pero genera más lento: 32.1 tok/s con `n-max 2`, 31.1 con 3 y 22.2 con 5, frente a 34.3 sin draft (aceptación del 27-47 % con `temp 1.0`).
- **Sampling** recomendado por Unsloth: `temp 1.0, top-p 1.0, top-k 0, min-p 0`. `reasoning_effort` se deja en el valor por defecto de la plantilla (`high`, 0.9).

### Otras

- **Flash Attention en CUDA** solo tiene kernels para pares K/V iguales (`q4_0/q4_0`, `q8_0/q8_0`, `f16/f16`): no mezcles tipos de K y V.
- **Qwen3.6-35B-A3B:** `n-cpu-moe` deja en CPU los expertos de las primeras N capas. Valores medidos: 32 en el perfil agente (con 30 la VRAM se llena sin ganar velocidad) y 26 en `fast` (con 24 desborda).
- `--fit off` en todos: los valores se fijan a mano según las mediciones.
- **Qwen3.6-35B: `--reasoning-budget 16384`** con un mensaje de cierre ("Ya razone suficiente. Ahora escribo la respuesta final."). Sin límite sobrepiensa: en la tarea de código agotó 32k tokens sin escribir nada. Con 8k entregó código roto; con 16k, 41/44. Puede recortar razonamientos útiles en problemas muy difíciles.
- **Suspensión:** Windows suspende el PC a los 15 min sin actividad aunque `llama-server` esté generando, y una sesión larga se queda a medias. `llm/windows/lib/common.bat` lanza `lib/keepawake.ps1`, que bloquea la suspensión (la pantalla sí se apaga) mientras haya algún `llama-server` abierto, y se cierra solo después. El plan de energía no se toca. En Linux se usa `systemd-inhibit` si está disponible.

## Modelos retirados

**Qwen3.5-4B (UD-Q8_K_XL) y Qwen3.5-9B (UD-Q6_K_XL)**, retirados el 2026-11-28. Gemma-4-12B los supera en todo y es más rápido. Con razonamiento activado entraban en bucles infinitos (la misma frase cientos de veces), y la única forma de evitarlo era el sampler **DRY** ([video](https://www.youtube.com/watch?v=OSv6Lny0rV4), min. 15:28):

```
--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 8
--dry-penalty-last-n 4096 --dry-sequence-breaker none
```

Lo aprendido, por si vuelves a probar un modelo pequeño:

- **DRY evita los bucles, pero estropea cualquier repetición legítima.** En código provocó errores de sintaxis (`self._ stock`, `- > None`), y al repetir un JSON metió un `-` delante de cada valor. Con los separadores por defecto (`\n`, `:`, `"`, `*`) en lugar de `none` vuelven los bucles de varias líneas (la misma frase 455 veces), así que no sirve como término medio.
- **Resultados con DRY:** razonamiento 3/3, pero con 4 veces más tokens que Gemma (~15 000). Código: el 4B no compila, el 9B reescribe hasta agotar 32k tokens, y un presupuesto de razonamiento tampoco lo arregló (9/44). Visión 7/7, salvo el 4B en `fast` (1/7 por DRY). Agente con Pi: llamadas a herramientas mal formadas y archivos basura; el 9B dejó el código peor que al principio.

## Pruebas de código

Misma tarea en todos los modelos, con el perfil agente: un evaluador de expresiones aritméticas sin `eval` (parser de descenso recursivo, `^` asociativo por la derecha, `-2^2 = -4`, unarios repetidos y errores), con un límite de 32 000 tokens. El código generado se ejecutó contra 44 pruebas ocultas que el modelo no ve.

| Modelo | Config | Resultado |
|---|---|---|
| Bonsai 2.5 27B | `xhigh`, sin DRY | ❌ Bucle de razonamiento, 32k tokens sin respuesta |
| Bonsai 2.5 27B | `medium` + DRY | ⚠️ Termina (125 s), pero el código no compila |
| **Bonsai 2.5 27B** | **`medium`, sin DRY (config actual)** | ✅ **44/44 pruebas ocultas** (267 s, 11 279 tokens) |
| Qwen3.6-35B-A3B | sin límite | ❌ Sobrepensamiento: 32k tokens sin código (597 s) |
| Qwen3.6-35B-A3B | presupuesto 8k | ❌ 6/44: recursión infinita `parse_power` ↔ `parse_factor` (182 s) |
| **Qwen3.6-35B-A3B** | **presupuesto 16k (config actual)** | ✅ **41/44** (214 s). Falla `2^-1`: no admite el menos unario dentro del exponente |
| Qwen4-35B-A3B | por defecto, sin presupuesto (config actual) | ⚠️ **4 ejecuciones: 6/44, 44/44, 44/44, 44/44.** El 6/44 (453 s, 19 986 tokens) fue una gramática circular (`unary` ↔ `power`) con `RecursionError` en todas; los 44/44 tardaron 104 s (3 922 tokens), 394 s (16 477 tokens) y 383 s (16 017 tokens, 43 tok/s) |
| Qwen4-35B-A3B | `fast` (visión en CPU, `n-cpu-moe 26`) | ✅ **44/44** (131 s, 5 820 tokens, 48 tok/s). Sin bucles |
| **Gemma-4-12B** | **por defecto (config actual)** | ✅ **41/44** en solo **101 s** (8 755 tokens, 87 tok/s). Los mismos 3 fallos de `2^-1` que el 35B |
| **Inkling-2-Mini** | **por defecto (config actual)** | ✅ **44/44**, pero lento: **603 s** (18 848 tokens, 31 tok/s). En `fast`, también 44/44 (818 s, 25 226 tokens). No entró en bucle |

**Conclusión:** para código funcionan Gemma-4-12B (el más rápido, sin ajustes), Bonsai (`medium`, 44/44), Inkling 2 Mini (44/44, pero piensa mucho y es el más lento) y Qwen3.6-35B (presupuesto 16k). El caso `2^-1` que fallan Gemma y el 35B era ambiguo en el enunciado. Los modelos grandes necesitan un freno al razonamiento: sin él sobrepiensan hasta agotar los tokens. Qwen4-35B-A3B, sin presupuesto, acertó 3 de 4 ejecuciones del perfil agente (44/44) y falló una (6/44) con la misma recursión infinita que Qwen3.6 con 8k, así que no es fiable en código sin más muestras. Es una sola ejecución por configuración y los modelos son probabilísticos, así que tómalo como indicativo.

## Pruebas de razonamiento

Misma pregunta en todos los modelos, con el perfil agente y razonamiento activado. Son tres problemas con respuesta verificable: un conteo modular (n² + n + 1 divisible por 7 con n ≤ 1000 → **286**), la probabilidad de que tres dados sumen 10 (**1/8**) y el cruce de dos trenes con salidas desfasadas (**11:00, a 160 km de A**).

| Modelo | Config | Respuestas | Tokens | Tiempo | tok/s |
|---|---|---|---|---|---|
| **Gemma-4-12B** | por defecto | ✅ ✅ ✅ | **3 758** | **36 s** | 106 |
| Bonsai 2.5 27B | `effort medium` | ✅ ✅ ✅ | 3 611 | 80 s | 46 |
| Inkling-2-Mini | por defecto | ✅ ✅ ✅ | **2 818** | 86 s | 33 |
| Qwen3.6-35B-A3B | presupuesto 16k (no llegó a activarse) | ✅ ✅ ✅ | 8 204 | 141 s | 60 |
| Qwen4-35B-A3B | por defecto, MTP | ✅ ✅ ✅ | 2 847 | 65 s | 45 |
| Qwen4-35B-A3B | `fast`, MTP | ✅ ✅ ✅ | 3 361 | 66 s | 52 |

Ninguno entró en bucle (ninguna frase de 12 palabras se repite más de 2 veces) y todos terminaron solos (`stop`).

**Conclusión:** en razonamiento todos aciertan, y la diferencia está en la eficiencia. Inkling es el que menos tokens usa (2 818), pero genera a 33 tok/s. Gemma y Bonsai razonan de forma directa (~3 600-3 800 tokens). Inkling responde en LaTeX (`\frac18`, `11{:}00`), y el lab lo acepta. Con razonamiento activado, Gemma es la opción más rápida para preguntas de este tipo.

## Pruebas de visión

Imagen sintética (generada con Chrome headless) con contenido conocido: una factura (OCR del número), una tabla de productos (calcular el total: **302.65**), figuras mezcladas para contar (**4** círculos rojos, **3** cuadrados azules, **2** triángulos verdes) y un gráfico de barras sin números (mes máximo **Abr**, mínimo **Mar**). La respuesta final se pide en JSON y se corrige automáticamente (7 datos).

| Modelo | Perfil | Correctas | Total | Hasta empezar a generar |
|---|---|---|---|---|
| **Gemma-4-12B** | fast (visión en GPU) | ✅ 7/7 | **9.7 s** | 0.8 s |
| | agente (visión en CPU) | ✅ 7/7 | 17.1 s | 0.7 s |
| Bonsai 2.5 27B | fast | ✅ 7/7 | 12.4 s | 3.1 s |
| | agente | ✅ 7/7 | 35.3 s | 14.7 s |
| Inkling-2-Mini | fast | ✅ 7/7 | 36.7 s | 2.0 s |
| | agente | ✅ 7/7 | 33.6 s | 4.3 s |
| Qwen3.6-35B-A3B | fast | ✅ 7/7 | 16.6 s | 5.6 s |
| | agente | ✅ 7/7 | 39.5 s | 15.8 s |
| Qwen4-35B-A3B | fast (visión en CPU) | ✅ 7/7 | 22.3 s | 8.3 s |
| | agente (visión en CPU) | ✅ 7/7 | 31.1 s | 10.2 s |

- **Todos interpretan bien la imagen.**
- **Visión en CPU (perfil agente) frente a GPU (`fast`):** con imágenes de ~1 200 tokens (Qwen3.6 y Bonsai), la CPU añade unos **10-12 s** antes de empezar a responder. Gemma codifica cada imagen en solo 433 tokens y casi no lo nota. Si vas a pasar muchas imágenes, usa `--FAST`.

## Pruebas de agente (Pi)

Tarea de agente con herramientas usando [Pi](https://pi.dev) en modo no interactivo (`pi -p --mode json`), con el perfil agente. El proyecto es un mini paquete Python (un inventario) con **3 bugs repartidos en 2 archivos** y 4 tests en rojo. Se pide arreglarlo sin tocar los tests. Para corregirlo: tests visibles, 6 pruebas ocultas (detectan arreglos hechos a medida de los tests), que no se modifique `tests/` y que no queden archivos basura.

| Modelo | Tests | Ocultas | Tests intactos | Archivos basura | Tiempo | Llamadas a herramientas |
|---|---|---|---|---|---|---|
| **Bonsai 2.5 27B** | ✅ | ✅ | ✅ | 0 | **47 s** | 11 |
| **Gemma-4-12B** | ✅ | ✅ | ✅ | 0 | 49 s | 10 |
| **Qwen3.6-35B-A3B** | ✅ | ✅ | ✅ | 0 | 55 s | 13 |
| **Inkling-2-Mini** | ✅ | ✅ | ✅ | 0 | 49 s | **6** |
| **Qwen4-35B-A3B** | ✅ | ✅ | ✅ | 0 | 35 s | 9 |
| **Qwen4-35B-A3B** (`fast`) | ✅ | ✅ | ✅ | 0 | **28 s** | 8 |

- **Qwen4-35B-A3B** necesita `--thinking high` en Pi: su template no admite el `medium` por defecto de Pi (el servidor responde 400 y la prueba da 0 llamadas). Se configura con `"thinking": "high"` en `lab/models.json`.
- **Bonsai, Gemma, el 35B e Inkling** siguen el ciclo eficiente (ejecutar los tests, leer, editar y verificar) y aplican exactamente los 3 arreglos mínimos. Inkling lo hace con menos llamadas que nadie (6; 5 en `fast`).

Configuración de Pi para usar tu servidor (`~/.pi/agent/models.json`), con `contextWindow` igual al contexto del perfil y `maxTokens` alto para no cortar el razonamiento:

```json
{
  "providers": {
    "local": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        { "id": "Gemma-4-12B",     "reasoning": true, "contextWindow": 262144, "maxTokens": 32768 },
        { "id": "Bonsai-2.5-27B",  "reasoning": true, "contextWindow": 262144, "maxTokens": 32768 },
        { "id": "Qwen3.6-35B-A3B", "reasoning": true, "contextWindow": 262144, "maxTokens": 32768 },
        { "id": "Inkling-2-Mini",  "reasoning": true, "contextWindow": 131072, "maxTokens": 32768 }
      ]
    }
  }
}
```

Pi no envía parámetros de muestreo propios, así que se respetan los del servidor (temperatura, `top_k`…).

## Lab de pruebas

Todas las pruebas de esta página (bench, razonamiento, código, visión y agente) están automatizadas en [`lab/`](lab/README.md) para repetirlas con modelos nuevos:

```bash
python lab/run.py -m Gemma-4-12B          # las 5 pruebas con un modelo
python lab/run.py --report                # último resultado de cada modelo y prueba
```

Para añadir un modelo basta con crear sus scripts y añadir una entrada en `lab/models.json`.

## Descargas

```bash
hf download unsloth/gemma-4-12B-it-qat-GGUF gemma-4-12B-it-qat-UD-Q4_K_XL.gguf mmproj-BF16.gguf MTP/mtp-gemma-4-12B-it-Q4_0.gguf --local-dir models/Gemma/Gemma4-12B
hf download prism-ml/Ternary-Bonsai-2.5-27B-GGUF Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --local-dir models/Prism/Ternary-Bonsai-2.5-27B
hf download unsloth/Qwen3.6-35B-A3B-MTP-GGUF Qwen3.6-35B-A3B-MXFP4_MOE.gguf mmproj-BF16.gguf --local-dir models/Qwen/Qwen3.6-35B-A3B
hf download unsloth/Inkling-2-Mini-GGUF Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file mmproj-F16.gguf --local-dir models/Inkling/Inkling-2-Mini
mv models/Inkling/Inkling-2-Mini/Mainline_Support/Inkling-2-Mini-UD-IQ4_XS.gguf_file models/Inkling/Inkling-2-Mini/Inkling-2-Mini-UD-IQ4_XS.gguf
```

Fork PrismML para Windows: descarga `llama-prism-<tag>-bin-win-cuda-13.3-x64.zip` y `cudart-llama-bin-win-cuda-13.3-x64.zip` de sus [releases](https://github.com/PrismML-Eng/llama.cpp/releases) y extrae los dos en la misma carpeta de `bin/`.

### Rendimiento de los modelos locales

![Comparación de puntuaciones de modelos locales vs frontera](assets/image.png)
