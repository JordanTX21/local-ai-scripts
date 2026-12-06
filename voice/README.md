# Voz local: STT y TTS

Entornos, modelos y mediciones de voz para la misma RTX 3060 12 GB. Los archivos pesados viven fuera del repo, en `C:\local-ai\voice\`:

```
voice/
├── envs/          # un venv por motor (faster-whisper, nemo, ...)
├── models/hf-cache/   # HF_HOME: aquí descarga Hugging Face (no en C:\Users\...\.cache)
├── refs/          # voces de referencia para clonar (ref_01.wav, ref_02.wav) + original/ (.m4a)
└── samples/stt/   # audios de prueba stt_01..08.wav + original/ (.m4a); textos en samples/TEXTOS-PARA-GRABAR.md
```

## Crear un entorno (Windows con Smart App Control activado)

Smart App Control bloquea los ejecutables y DLL sin firma ni reputación. Lo que se encontró al montar STT:

- **No usar `uv venv`:** su `python.exe` (un trampolín propio) queda bloqueado. Crear el venv con el `venv` estándar del Python que gestiona uv, y usar uv solo para instalar paquetes:
  ```powershell
  $py = uv python find 3.12
  & $py -m venv C:\local-ai\voice\envs\<motor>
  uv pip install --python C:\local-ai\voice\envs\<motor>\Scripts\python.exe <paquetes>
  ```
- **PyTorch** (`torch 2.11.0+cu128`, índice `https://download.pytorch.org/whl/cu128`): sus DLL cargan bien.
- **NeMo:** `cuda-bindings` (`cuda-python`) queda bloqueado (`DLL load failed while importing cydriver`). Es opcional: hay que desinstalarlo y NeMo decodifica sin CUDA graphs.
- Los ejecutables que pip instala en `Scripts\` (entry points) probablemente también queden bloqueados: usar siempre `python -m ...`.

## Entornos actuales

| Venv | Paquetes clave | Notas |
|---|---|---|
| `faster-whisper` | faster-whisper 1.2.1, ctranslate2 4.9.1, nvidia-cublas-cu12, nvidia-cudnn-cu12 9.x, **av<16** | PyAV 19 rompe `decode_audio` (`metadata_errors`). Las DLL de cuBLAS y cuDNN se añaden al PATH desde `site-packages/nvidia/*/bin` (lo hace `bench_stt.py`). |
| `nemo` | torch 2.11 cu128, nemo_toolkit[asr] desde `main` (3.1.0), sin `cuda-bindings` | Parakeet v3 y Nemotron 3.5 ASR Streaming. Cargar con `map_location="cpu"` y luego `.cuda()`: con `"cuda"` queda una segunda copia de los pesos (4.9 GB asignados para 2.4 GB de pesos). |

## Medición de STT

```powershell
cd C:\local-ai\scripts
..\voice\envs\faster-whisper\Scripts\python.exe voice\stt\bench_stt.py --engine faster-whisper --model large-v3-turbo --compute-type int8
..\voice\envs\nemo\Scripts\python.exe voice\stt\bench_stt.py --engine nemo --model nvidia/parakeet-tdt-0.6b-v3 --dtype bf16
..\voice\envs\nemo\Scripts\python.exe voice\stt\bench_stt.py --engine nemo --model nvidia/nemotron-3.5-asr-streaming-0.6b --target-lang es-US --dtype bf16
..\voice\envs\faster-whisper\Scripts\python.exe voice\stt\bench_stt.py --report
```

Mide la VRAM de toda la GPU con NVML (base, tras cargar, pico), el tiempo de carga, el RTF por audio (después de un calentamiento) y el WER contra `stt/references.json`. El WER se normaliza: minúsculas, sin puntuación y cifras convertidas a palabras. Los resultados se guardan en `stt/results/`.

Con 8 audios y 240 palabras, cada palabra mal transcrita mueve el WER total unos 0.4 puntos. En la columna de audios cortos (133 palabras), unos 0.75 puntos.

### Resultados (2026-11-29, sin LLM cargado)

| Modelo | WER | WER cortos (<15 s) | RTF | VRAM neta pico | Carga |
|---|---|---|---|---|---|
| Whisper large-v3-turbo int8, beam 5 | 5.8 % | 6.8 % | 0.038 | 1.3 GB | 3-4 s |
| Whisper large-v3-turbo float16, beam 5 | 5.0 % | 6.8 % | 0.041 | 2.3 GB | 2 s |
| Whisper large-v3-turbo int8, beam 1 | 6.7 % | 8.3 % | 0.032 | 1.3 GB | 3 s |
| Nemotron 3.5 ASR Streaming bf16, es-US (offline) | 8.8 % | 11.3 % | 0.039 | 1.7 GB | 36 s |
| Parakeet TDT 0.6B v3 bf16 | 36.2 % | 12.0 % | 0.008 | 1.6 GB | 17 s |

- **Parakeet v3** detecta el idioma solo y no deja fijarlo. En el párrafo de 36 s se pasó al inglés a mitad ("in my computador… The idea is sencilla"), de ahí su WER total.
- **Nemotron** necesita `target_lang` (con `en-US`, la transcripción en español se rompe). Con estos audios, `es-US` y `es-ES` dan el mismo resultado. Aquí se midió en modo offline (audio completo). Su ventaja es el streaming por fragmentos, que falta medir.
- `int8_float16` da lo mismo que `int8` en esta GPU.
- **Whisper con `--initial-prompt`** (vocabulario técnico: "llama.cpp, Gemma, Qwen… caché KV, f16…", sin los nombres propios de las pruebas): escribe bien "llama.cpp", "Gemma" y "f16". El WER no baja (5.8 %) porque las referencias están escritas como se pronuncian ("llama punto cpp", "efe dieciséis"), y en `stt_04` se perdió "dólares".

### Streaming de Nemotron (`bench_stream.py`)

```powershell
..\voice\envs\nemo\Scripts\python.exe voice\stt\bench_stream.py --target-lang es-US
```

Reproduce el bucle `conformer_stream_step` del script oficial de NeMo y mide el cómputo de cada fragmento. **El streaming cache-aware solo funciona en float32**: ocupa 2.8 GB, frente a 1.7 GB en bf16 offline.

| att_context_size | Fragmento | WER | Cómputo por paso (media / p95 / máx.) | Uso del tiempo real |
|---|---|---|---|---|
| [56,0] | 80 ms | 12.5 % | 38 / 55 / 66 ms | 47 % |
| [56,1] | 160 ms | 10.8 % | 33 / 44 / 62 ms | 21 % |
| [56,3] | 320 ms | 9.6 % | 33 / 44 / 57 ms | 10 % |
| [56,6] | 560 ms | 9.2 % | 34 / 41 / 48 ms | 6 % |
| [56,13] | 1120 ms | 7.5 % | 41 / 51 / 60 ms | 4 % |

Cada palabra se conoce, como mucho, a "fragmento + cómputo" de haberla dicho.

## Medición de TTS (`tts/bench_tts.py`)

```powershell
..\voice\envs\chatterbox\Scripts\python.exe voice\tts\bench_tts.py --engine chatterbox --model es-mx-latam
..\voice\envs\qwen3-tts\Scripts\python.exe voice\tts\bench_tts.py --engine qwen3-tts --model Qwen/Qwen3-TTS-12Hz-1.7B-Base
..\voice\envs\faster-whisper\Scripts\python.exe voice\tts\bench_tts.py --intelligibility   # WER de Whisper sobre los WAV generados
..\voice\envs\faster-whisper\Scripts\python.exe voice\tts\bench_tts.py --report
```

Genera las 6 frases de `tts/sentences.json` clonando `voice/refs/ref_01.wav`. Mide la VRAM (NVML), la carga, el tiempo por frase y el RTF (tiempo de generación / duración del audio; menos de 1 es más rápido que tiempo real). Guarda los WAV en `voice/outputs/tts/<fecha>_<motor>_<modelo>/` para escucharlos.

| Venv | Paquetes clave | Notas |
|---|---|---|
| `chatterbox` (Python 3.11) | torch 2.6.0 cu124 (índice cu124: el de PyPI es solo CPU), chatterbox-tts 0.1.7 **desde GitHub `master`** | El paquete de PyPI no tiene V3 ni `t3_model`. Para es-mx-latam: `from_local` con el T3 del paquete + `ve.pt`/`conds.pt` del repo base. Al `s3gen_v3.pt` le faltan `tokenizer._mel_filters` y `tokenizer.window` (buffers, no pesos), que se completan con un `S3Gen()` nuevo (`prepare_latam_dir()`). |
| `qwen3-tts` (Python 3.12) | torch 2.11 cu128, qwen-tts | Sin flash-attn (difícil en Windows): `attn_implementation="sdpa"`. |
| ZONOS3-Mini (`voice/src/ZONOS3-Mini`, ggml) | Compilado con VS 2026 + CUDA 13.2, `-DCMAKE_CUDA_ARCHITECTURES=86` (por defecto 90, H100) | Su librería Rust de normalización necesita el toolchain MSVC (`RUSTUP_TOOLCHAIN=stable-x86_64-pc-windows-msvc`); con GNU genera `.a` y el enlace falla. **Smart App Control bloquea los `.exe` compilados en local**: no se pudo ejecutar en Windows. |

### Resultados (2026-11-29, sin LLM cargado, CPU libre)

| Modelo | RTF | Frase corta (2 s de audio) | VRAM neta pico | Inteligibilidad (WER de Whisper) |
|---|---|---|---|---|
| Chatterbox Multilingual V3 | 0.74 | 2.1 s | 4.3 GB | 0.9 % |
| Chatterbox es-mx-latam | 0.75 | 2.1 s | 4.3 GB | 0.9 % |
| Qwen3-TTS 1.7B Base (sdpa) | 2.15 | 4.1 s | 5.7 GB | 0.9 % |
| Qwen3-TTS 0.6B Base (sdpa) | 2.05 | 4.9 s | 3.6 GB | 0.9 % |

- Qwen3-TTS 0.6B tarda lo mismo que 1.7B: el límite es el coste fijo de cada paso de generación, no el cálculo en la GPU. Una primera medición mientras se compilaba ZONOS (CPU al 100 %) dio RTF 3.7 y se descartó.
- La inteligibilidad no los distingue (el único fallo es el mismo en todos: "a la primera" → "la primera"). El acento y la naturalidad hay que juzgarlos escuchando.
- **ZONOS3-Mini** (servidor ggml, modo `embedding`, después de desactivar Smart App Control): RTF 0.06, primer audio en streaming 30-70 ms, 2.2 GB, carga 1.2 s, inteligibilidad 0.0 %. Hay que registrar la voz una vez con `POST /v2/speakers` y generar con `speaker_embedding_id`. Si se manda `speaker_audio_base64` en cada petición, se vuelve a codificar y añade ~2.6 s fijos. Para ejecutarlo hacen falta en el PATH `build-cuda\bin\Release` (DLL de ggml) y `CUDA\v13.2\bin\x64`.
- **Volumen de ZONOS:** el modelo recibe la sonoridad como condición (`condition_values: {"loudness": LUFS}`). Sin ella, imita la referencia: clonando `ref_01` (grabada a ~-31 dB) salía a -36/-41 dB, muy bajo. Con `--zonos-loudness -18` sale a -15/-22 dB de media, sin saturar (el servidor aplica un limitador a -1 dBFS).
- **Voces predefinidas de ZONOS en español:** `Ximena` (mujer) y `Rodrigo` (hombre), en `assets/default_voices/Spanish` (el servidor las carga con `--tts-default-voices-dir`). Se eligen con `--zonos-voice Ximena`. Inteligibilidad 0.0 %.
- Valoración de escucha (usuario peruano): Qwen3-TTS suena lo más natural, sin diferencia apreciable entre 0.6B y 1.7B. Chatterbox suena más robótico, y es-mx-latam dio acento argentino en `tts_02`.

## Agente de voz (`agent/agent.py`)

```cmd
voice\agent\run.bat                     :: Rodrigo, sin razonamiento, mic Yeti, salida HAYLOU
voice\agent\run.bat --think             :: con razonamiento de Gemma
voice\agent\run.bat --voice Ximena      :: u otra voz; o --voice ruta\a\voz.wav para clonar
voice\agent\run.bat --simulate ..\voice\samples\stt\stt_01.wav ..\voice\samples\stt\stt_02.wav --no-play   :: medir sin hablar
```

Arranca `llm\windows\Gemma\Gemma-4-12B.bat --VOICE` (puerto 8080) y el servidor de ZONOS (1919), y los cierra al salir (Ctrl+C). Usa el venv `voice-agent` (faster-whisper, sounddevice).

1. **VAD**: Silero v6 (el ONNX que trae faster-whisper, sin PyTorch), en pasos de 32 ms. Un turno empieza con 96 ms de voz (probabilidad ≥ 0.5) y termina con 500 ms de silencio (< 0.35). Incluye 320 ms de audio previo.
2. **STT**: Whisper large-v3-turbo int8, calentado con un audio real (con silencio, la primera frase tardaba 2.2 s). Sin `initial_prompt` por defecto (`--whisper-prompt` lo activa): con audio corto o ruido repetía el prompt ("Términos e Inkling"). Se descartan los segmentos de no-voz (`no_speech_prob > 0.6` con `avg_logprob < -1`, o compresión > 2.4) y las alucinaciones típicas de subtítulos ("Gracias por ver el video", "Subtítulos por…", Amara.org). Lo descartado se guarda en `ignored.jsonl`.
3. **LLM**: Gemma-4-12B-voice en streaming, con un system prompt de respuestas breves y sin markdown. Sin `--think` envía `chat_template_kwargs: {"enable_thinking": false}`. `reasoning_budget: 0` no desactiva el razonamiento.
4. **Troceo**: el texto se corta en frases (`. ! ? … ; :` o salto de línea). La primera frase también se corta en una coma pasados 40 caracteres.
5. **TTS**: ZONOS3-Mini en streaming (Rodrigo, -18 LUFS). El PCM se reproduce según llega.
6. **Interrupción en dos pasos**: si el VAD detecta voz mientras responde (250 ms con probabilidad ≥ 0.6), **pausa** la reproducción. Cuando terminas, Whisper decide. Si dijiste algo, se corta la respuesta y en el historial queda solo lo que llegó a sonar. Si era ruido o una alucinación, **la respuesta continúa** donde se pausó. Con altavoces el micrófono oiría la respuesta: usar auriculares.
7. **Pausas** (`--merge-window-s 3`): si vuelves a hablar menos de 3 s después de haber terminado, era una pausa. Se descarta la respuesta en curso y el texto se une al anterior. Sin esto, cualquier pausa de más de 500 ms partía la frase en varios turnos que se interrumpían entre sí.

Cada turno se guarda en `voice/outputs/agent/turns.jsonl`, con las latencias desde que dejaste de hablar. Con `--save-audio`, cada intervención se guarda también en `voice/outputs/agent/utterances/` (local), para revisar qué disparó el VAD.

### Primera prueba en vivo (2026-11-29, Yeti + HAYLOU S40, 12 turnos)

- **Fin de habla → empieza a sonar, incluida la latencia de los auriculares (186 ms según el driver): 1.35-1.93 s**, normalmente ~1.75 s. Whisper tardó ~0.5 s por turno.
- La unión tras una pausa funcionó: "Puedes decirme tres ejemplos de…" + "Verbos en diferentes tiempos" llegó como una sola pregunta.
- **Problemas, ya corregidos:**
  - Cinco "Gracias por ver el video." que el usuario no dijo (Whisper sobre un sonido que disparó el VAD). Cuatro cortaron la respuesta que sonaba.
  - Un "Términos e Inkling." (el `initial_prompt` repetido).
  - La primera transcripción tardó 2.2 s.
- Prueba de integración tras los cambios (alucinación sintetizada mientras sonaba la respuesta, y luego una interrupción real): la alucinación se ignoró y la respuesta continuó. La interrupción real la cortó.

### Latencia (simulación con stt_01..07, sin reproducir, 2026-11-29)

| | Fin de habla → 1er audio | Desglose típico |
|---|---|---|
| **Sin razonamiento** | **1.4-1.8 s** | 0.5 s de silencio + Whisper 0.5-0.8 s + 1er token 0.15-0.3 s + 1a frase 0.1-0.3 s + 1er audio de ZONOS 0.1-0.2 s |
| Con razonamiento (`--think`) | 4.1-10.8 s | el razonamiento retrasa el primer token del texto 3-10 s |

- Whisper tarda 0.5-0.8 s en el agente, frente a 0.25-0.3 s con la GPU libre: comparte la GPU con Gemma y ZONOS.
- A esto se suma la latencia de los auriculares Bluetooth (no medida; el driver MME no la informa).

## Narrar con tu voz clonada (`narrate/narrate.py`)

```cmd
voice\narrate\narrate.bat --file C:\ruta\texto.md
voice\narrate\narrate.bat --clipboard
voice\narrate\narrate.bat --text "Hola, esto es una prueba."
voice\narrate\narrate.bat --ask "Cuéntame en dos párrafos la historia del ceviche"
:: opciones: --no-play, --title nombre, --batch 4, --model Qwen/Qwen3-TTS-12Hz-1.7B-Base, --ref otra.wav --ref-text "..."
```

Qwen3-TTS 0.6B Base (venv `qwen3-tts`) clona `voice/refs/ref_01.wav`. El narrador:

1. Limpia el markdown (títulos, viñetas, enlaces, tablas, bloques de código; el código en línea se lee). Cada título, viñeta y párrafo lleva su pausa (0.6 s; 0.25 s entre fragmentos).
2. Trocea en fragmentos de hasta 220 caracteres, respetando frases. Si el texto da para menos fragmentos que el lote, lo trocea más fino para generarlos en paralelo.
3. Genera **en lotes de 4**. Lo eligió el usuario porque no oyó diferencia con 1.7B.
4. Reproduce por los auriculares HAYLOU desde que termina el primer lote. Ajusta el volumen de cada fragmento hacia -20 dB RMS, porque la referencia está grabada baja.
5. Guarda `voice/outputs/narrations/<fecha>_<título>.mp3` y `.wav`, normalizados con ffmpeg `loudnorm` a -16 LUFS, y el `.txt` de lo narrado.

Con `--ask`, Gemma-4-12B (`--FAST`, con razonamiento) escribe un texto pensado para leerse en voz alta, se cierra y después se carga Qwen. En lote 4 no caben en la GPU a la vez. Si ya hay un llama-server en `--llm-port` (8090), se usa y no se cierra. Antes de cargar Qwen se mira la VRAM libre y se baja el lote si no cabe.

**Rendimiento del lote** (Qwen3-TTS 0.6B, frases de prueba, RTX 3060). El límite es el coste fijo de cada paso de generación, así que generar varias frases a la vez sale casi gratis:

| Lote | RTF | VRAM |
|---|---|---|
| 1 | 1.96 | 3.7 GB |
| 2 | 1.48 | 5.3 GB |
| **4** | **0.67** | **8.1 GB** |
| 8 | 0.65 | 12.3 GB (llena la GPU) |

Pruebas del 2026-11-29:

| Prueba | Resultado |
|---|---|
| Markdown de 697 caracteres | 46 s de audio en 37 s. -16.2 LUFS, picos de -1.9 dB. Inteligibilidad (WER de Whisper) 1.6 %. |
| `--ask` (ceviche) | Gemma escribió en 11 s y se cerró. 60 s de audio en 35 s (RTF 0.58). |
| Texto corto de 89 caracteres | Suena a los 6 s; antes del troceo fino, 10.5 s. |

Nota: desde Git Bash, las comillas de `--ask "..."` se rompen al pasar por `cmd`. Lánzalo desde cmd o PowerShell.

## LLM + voz a la vez (`bench_coexist.py`)

```powershell
..\voice\envs\qwen3-tts\Scripts\python.exe voice\bench_coexist.py --ctx 131072 65536 32768 --tts zonos3
..\voice\envs\qwen3-tts\Scripts\python.exe voice\bench_coexist.py --ctx 65536 --no-mmproj --tts zonos3
```

Arranca Gemma-4-12B con los argumentos del perfil fast (KV f16, draft MTP) y el `-c` indicado, mide el LLM solo y luego con Whisper turbo int8 y el TTS cargados al lado. Mide la VRAM (NVML), la "Shared Usage" del adaptador NVIDIA (el desborde), los tok/s del LLM (mediana de 3) y la velocidad de STT y TTS. El venv `qwen3-tts` tiene también faster-whisper para esto.

Resultados con Whisper turbo int8 + ZONOS3-Mini (2026-11-29):

| Gemma-4-12B (KV f16) | VRAM con todo | Compartida: base → con todo | Whisper RTF | Primer audio de ZONOS (tts_01) |
|---|---|---|---|---|
| 131k, visión en GPU (perfil fast actual) | 12.2 GB | 398 → 618 MiB (**desborda**) | 0.055 | 0.85 s |
| 65k, visión en GPU | 12.2 GB | 346 → 552-608 MiB (**desborda**) | 0.048 | 0.05 s |
| **32k, visión en GPU** | **11.7 GB** | 338 → 360 MiB (cabe) | 0.048 | 0.05 s |
| 131k sin visión | 12.2 GB | 398 → 746 MiB (**desborda**) | 0.054 | 0.04 s |
| **65k sin visión** | **12.0 GB** | 346 → 424 MiB (justo) | 0.047 | 0.05 s |

- Los tok/s del LLM varían mucho entre repeticiones (72-100 con la misma configuración, por la aceptación del draft MTP). Con la voz cargada pero en reposo no hay una pérdida medible.
- La visión (mmproj BF16) ocupa unos 330 MiB.
- **KV q8_0 con visión** (`--kv q8_0`): 131k desborda (398 → 660 MiB), 98k desborda (410 → 552 MiB), **65k cabe justo** (11.8 GB, 346 → 424 MiB). Con la voz cargada da el mismo contexto que f16 sin visión, pero conserva la visión.
- **Elección (2026-11-29, reemplazada el 2026-12-06, ver abajo): perfil `Gemma-4-12B-voice`** (`llm\windows\Gemma\Gemma-4-12B.bat --VOICE`, preset `[Gemma-4-12B-voice]`): 32k f16 con visión en GPU, junto a Whisper turbo int8 y ZONOS3-Mini con la voz `Rodrigo` a -18 LUFS.
- Con **Qwen3-TTS 0.6B** en lugar de ZONOS (32k sin visión) desborda (204 → 484 MiB) y tarda 5 s en una frase de 2 s. No sirve para conversar, pero sí para narrar con tu voz clonada sin el LLM cargado. Con 1120 ms el WER es mejor que en modo offline (8.8 %). Para saber cuándo el usuario terminó de hablar sigue haciendo falta un VAD.

## Hermes Agent (`hermes/`)

Hermes Agent Desktop usa el STT y el TTS locales como proveedores `type: command` (`%LOCALAPPDATA%\hermes\config.yaml`,
`stt.providers.whisper-turbo` y `tts.providers.zonos`). Los dos scripts corren con el venv `voice-agent`.

| Script | Qué hace | Tiempo medido (2026-12-06) |
|---|---|---|
| `hermes/stt.py ENTRADA SALIDA.txt --language es` | Whisper large-v3-turbo int8 en la GPU, con `vad_filter` (si descarta todo, reintenta sin VAD filtrando alucinaciones). Sin voz sale con error y guarda el audio en `voice/outputs/hermes/stt-empty/`. Carga el modelo en cada nota de voz y lo libera al salir. | 4.8 s para `stt_01` (incluye la carga) |
| `hermes/tts.py TEXTO.txt SALIDA.{wav,mp3,ogg} --voice Rodrigo` | ZONOS3-Mini (`/v2/generate`, -18 LUFS), quita el markdown y convierte con ffmpeg si no es WAV. | 0.5-0.65 s por frase corta |
| `hermes/zonos-server.bat [puerto]` | Arranca el servidor de ZONOS en el 1919 (mismos argumentos que el agente de voz). Debe estar abierto para el TTS. | carga ~1 s, 2.2 GB de VRAM |

- **Salida en WAV** (`output_format: wav`, `voice_compatible: false`): Hermes Desktop es una app MSIX y no puede lanzar el `ffmpeg` de WinGet (enlace simbólico en `WinGet\Links`: `WinError 5`, acceso denegado). Si se pide mp3/ogg, `tts.py` usa el `.exe` real.
- No se usa el proveedor `openai` de Hermes contra el `/v1/audio/speech` de ZONOS: Hermes pide `mp3`/`opus` y ZONOS solo entrega `pcm`/`wav` (422).
- En la prueba de ida y vuelta por el código de Hermes (`text_to_speech_tool` → `.ogg` → `transcribe_audio`), la frase volvió idéntica.
- **VRAM:** ZONOS (2.2 GB) más Whisper (1.3 GB mientras transcribe) no caben al lado de los perfiles de 131k-262k. Con voz,
  usar `Gemma-4-12B-voice` (`/model custom:llama-local:Gemma-4-12B-voice`).

### Perfil voice a 65k (2026-12-06)

Hermes exige 64k de contexto, así que el perfil voice pasó de 32k f16 a **65k q8_0 con visión en GPU**. Medido con
`bench_coexist.py` (Whisper turbo int8 + ZONOS Rodrigo a -18 LUFS cargados; base de memoria compartida: 268 MiB):

| Gemma-4-12B | VRAM con todo | Compartida | LLM solo → con voz |
|---|---|---|---|
| 32k f16 con visión (perfil anterior) | 11.3 GB | 360 MiB (+92) | 87 tok/s con voz |
| **65k q8_0 con visión (perfil actual)** | **11.4 GB** | **424 MiB (+156)** | **80 → 83 tok/s** |
| 65k f16 sin visión | 11.5 GB | 424 MiB (+156) | 88 → 82 tok/s |

- A 65k pasan unos 64 MiB más a memoria compartida que a 32k, pero la generación no baja (un desborde real la parte a la mitad).
- Agente de voz (`--simulate` con stt_01..07): fin de habla → primer audio en 1.29-1.87 s, igual que con 32k.
- Hermes con `Gemma-4-12B-voice` + ZONOS: llamada a la terminal bien, 83 tok/s con la voz cargada, TTS → STT idéntico.
- `bench_coexist.py` se arregló: no pasaba `zonos_voice`/`zonos_loudness` que `bench_tts.py` añadió después.
