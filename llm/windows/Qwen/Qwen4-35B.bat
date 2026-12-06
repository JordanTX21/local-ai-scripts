@echo off
setlocal
:: Qwen4-35B-A3B UD-Q4_K_M (MoE) + vision. Parte de los expertos en CPU (n-cpu-moe).
:: La tabla n-gram (per_layer_token_embd, 11.5 GB) se queda en CPU y se lee del SSD bajo demanda.
:: MTP interno (la cabeza viene en el GGUF, sin --model-draft) con profundidad 1: n-max 2/3 y el archivo MTP/ son peores
:: (2026-12-06: n-max 1 = 46.9 tok/s, 2 = 45.7, 3 = 40.7).
:: Fast: vision en CPU para liberar VRAM y bajar n-cpu-moe a 26 (~52 tok/s, +10%; 25 o menos desborda).
:: Uso: Qwen4-35B.bat [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
call "%~dp0..\lib\common.bat" %*

set "MODEL_DIR=%MODELS_FOLDER%\Qwen\Qwen4-35B-A3B"
if "%FAST%"=="1" (
    set "CTX=32768"
    set "KV=f16"
    set "NCMOE=26"
    set "MMPROJ_DEV=--mmproj-device none"
    set "ALIAS=Qwen4-35B-A3B-fast"
) else (
    set "CTX=262144"
    set "KV=q4_0"
    set "NCMOE=32"
    set "MMPROJ_DEV=--mmproj-device none"
    set "ALIAS=Qwen4-35B-A3B"
)

"%LLAMA_PATH%\llama-server.exe" ^
    -m "%MODEL_DIR%\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf" ^
    --mmproj "%MODEL_DIR%\mmproj-BF16.gguf" %MMPROJ_DEV% ^
    --load-mode mmap ^
    --lazy-mode on ^
    -ot "per_layer_token_embd=CPU" ^
    -ngl 999 ^
    -ncmoe %NCMOE% ^
    --fit off ^
    -fa on ^
    -c %CTX% ^
    --cache-type-k %KV% ^
    --cache-type-v %KV% ^
    --cache-type-k-draft %KV% ^
    --cache-type-v-draft %KV% ^
    --spec-type draft-mtp ^
    --spec-draft-n-max 1 ^
    --reasoning on ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 20 ^
    --min-p 0.0 ^
    --presence-penalty 0.0 ^
    --repeat-penalty 1.0 ^
    -np 1 ^
    --kv-unified ^
    --cache-idle-slots ^
    --threads 6 ^
    --threads-batch 12 ^
    -lv 4 ^
    --host %HOST_ARG% ^
    --port %PORT_ARG% ^
    -a %ALIAS%
