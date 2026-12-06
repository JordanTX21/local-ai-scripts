# Lab de pruebas de modelos

Batería de pruebas reproducible para comparar los modelos locales. Es la misma que se usó para elegir la configuración de este repo. El runner levanta cada modelo con **sus propios scripts** (`llm/windows/*.bat` o `llm/linux/*.sh`), ejecuta las pruebas, las corrige automáticamente y guarda un JSON por ejecución.

Solo necesita Python 3.9+ (biblioteca estándar). La prueba `agent` necesita además [Pi](https://pi.dev) y `git`.

## Uso

```bash
# desde la carpeta scripts/
python lab/run.py --list                              # modelos y pruebas disponibles
python lab/run.py                                     # todos los modelos, todas las pruebas, perfil agente
python lab/run.py -m Gemma-4-12B                      # un modelo
python lab/run.py -m Gemma-4-12B,Bonsai-2.5-27B -t code,agent
python lab/run.py -m Gemma-4-12B -t vision -p both     # perfil agente y fast
python lab/run.py --report                            # tabla con el último resultado de cada modelo y prueba
```

| Opción | Por defecto | Descripción |
|---|---|---|
| `-m`, `--models` | todos | Modelos de `models.json`, separados por coma |
| `-t`, `--tests` | `bench,reasoning,code,vision,agent` | Pruebas, separadas por coma |
| `-p`, `--profile` | `agent` | `agent`, `fast` o `both` |
| `--port` | `8091` | Puerto del servidor de pruebas (no choca con el 8080 habitual) |

El runner arranca y detiene el servidor por su cuenta (mata su árbol de procesos al terminar), así que **no tengas otro modelo cargado en la GPU** mientras se ejecuta: la VRAM no alcanzaría. Los scripts ya impiden que Windows se suspenda durante las pruebas largas.

## Pruebas

| Prueba | Qué mide | Cómo se corrige | Aprobado |
|---|---|---|---|
| `bench` | Velocidad, MTP, VRAM y desbordamiento a memoria compartida | `timings` del servidor, `nvidia-smi` y, en Windows, el contador *GPU Adapter Memory → Shared Usage* | Genera y no desborda (memoria compartida < 1 000 MiB) |
| `reasoning` | Razonamiento: conteo modular, probabilidad y cruce de trenes | Respuestas 286, 1/8 y 11:00 a 160 km en el resumen final (acepta LaTeX: `\frac18`, `11{:}00`); detecta bucles | 3/3 y termina solo |
| `code` | Escribir un evaluador de expresiones sin `eval` (precedencia, `^` por la derecha, `-2^2 = -4`, errores) | El código se ejecuta contra 44 pruebas ocultas (`code/hidden_tests.py`) en un subproceso | ≥ 41/44 (los 3 casos de `2^-1` son ambiguos en el enunciado) |
| `vision` | Leer una imagen: OCR, tabla con cálculo, contar figuras y comparar barras | JSON final con 7 datos | 7/7 |
| `agent` | Agente con herramientas (Pi): arreglar 3 bugs en un repo con tests | Tests visibles, pruebas ocultas, no tocar `tests/` y no dejar archivos basura | 4/4 |

Cada prueba vive en `tests/<nombre>/`: `test.py` con la lógica y la corrección, y al lado sus archivos (prompt, imagen, proyecto, pruebas ocultas).

> **Aviso:** `code` y `agent` ejecutan en tu máquina código y comandos generados por el modelo (en subprocesos, sin aislamiento).

## Resultados

- `results/<fecha>_<modelo>_<perfil>.json`: resumen de cada ejecución, con puntuación y métricas por prueba. Se puede subir al repo.
- `results/work/…`: respuestas crudas, log del servidor, código generado, eventos y diff del agente. Lo ignora git.

## Añadir un modelo nuevo

1. Crea sus scripts como los demás (`llm/windows/<Familia>/<Modelo>.bat` y `llm/linux/<Familia>/<Modelo>.sh`), con `--FAST` y el alias `-a`.
2. Añade una entrada en `lab/models.json`:
   ```json
   "Mi-Modelo-8B": { "script": "MiFamilia/Mi-Modelo-8B", "alias": "Mi-Modelo-8B", "ctx_agent": 131072, "ctx_fast": 32768 }
   ```
   - `script`: ruta sin extensión relativa a `llm/windows/` o `llm/linux/`.
   - `alias`: el nombre que sirve llama-server (`-a`). El perfil fast usa `alias-fast`.
   - `ctx_agent` / `ctx_fast`: contexto de cada perfil (Pi lo usa para saber cuándo compactar).
   - `thinking` (opcional): nivel que Pi pide al servidor (`--thinking`). Por defecto Pi usa `medium`; Qwen4 solo admite `low`, `high` y `xhigh`, y con `medium` el servidor responde 400.
3. Ejecuta primero `python lab/run.py -m Mi-Modelo-8B -t bench -p both` para comprobar que cabe en la VRAM sin desbordar. Después, el resto de pruebas.

## Añadir una prueba nueva

Crea `tests/<nombre>/test.py` con una función `run(lab)` que devuelva un diccionario:

```python
def run(lab):
    data, secs = lab.chat({"messages": [{"role": "user", "content": "..."}], "max_tokens": 16000})
    lab.save("response.json", data)                      # artefactos en results/work/
    return {"ok": True, "score": "3/3", "metrics": {"seconds": secs}}
```

`lab` ofrece: `chat(payload)`, `save(nombre, contenido)`, `base_url`, `alias`, `ctx`, `profile`, `testdir` (assets de la prueba), `workdir` (carpeta de trabajo propia), `python` e `is_windows`. Las utilidades comunes (extraer código, detectar bucles, métricas) están en `tests/_common.py`. La prueba aparece sola en `--list`.

## Resultados de referencia (2026-11-28, RTX 3060 12 GB, perfil agente)

| Modelo | bench | reasoning | code | vision | agent |
|---|---|---|---|---|---|
| Gemma-4-12B | ~88 tok/s | ✅ 3/3 · 36 s | ✅ 41/44 · 101 s | ✅ 7/7 · 17 s | ✅ 4/4 · 49 s |
| Bonsai-2.5-27B | ~47 tok/s | ✅ 3/3 · 80 s | ✅ 44/44 · 267 s | ✅ 7/7 · 35 s | ✅ 4/4 · 47 s |
| Qwen3.6-35B-A3B | ~55 tok/s | ✅ 3/3 · 141 s | ✅ 41/44 · 214 s | ✅ 7/7 · 40 s | ✅ 4/4 · 55 s |
| Inkling-2-Mini | ~33 tok/s | ✅ 3/3 · 86 s | ✅ 44/44 · 603 s | ✅ 7/7 · 34 s | ✅ 4/4 · 49 s |
| Qwen4-35B-A3B (2026-12-06) | 40 tok/s en frío; ~43-45 en uso | ✅ 3/3 · 65 s | ⚠️ 6/44 · 453 s; repetido: 44/44 · 104 s, 394 s y 383 s | ✅ 7/7 · 31 s | ✅ 4/4 · 35 s (`thinking: high`) |
| Qwen4-35B-A3B **fast** (2026-12-06, visión en CPU, `n-cpu-moe 26`) | 41 tok/s en frío; ~52 en uso | ✅ 3/3 · 66 s | ✅ 44/44 · 131 s | ✅ 7/7 · 22 s | ✅ 4/4 · 28 s |

Una ejecución por modelo: los modelos son probabilísticos, así que repite una prueba si un resultado sorprende. Los detalles y el análisis de cada prueba están en el [README principal](../README.md).
