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
