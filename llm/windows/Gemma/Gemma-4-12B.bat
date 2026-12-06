@echo off
setlocal
:: Gemma-4-12B QAT UD-Q4_K_XL + draft MTP + vision.
:: Uso: Gemma-4-12B.bat [--PORT=8080] [--HOST=127.0.0.1] [--FAST | --VOICE]
:: --VOICE = 65k q8_0 con vision en GPU: deja ~3 GB para Whisper turbo int8 + ZONOS3-Mini (voice\README.md).
call "%~dp0..\lib\common.bat" %*

set "MODEL_DIR=%MODELS_FOLDER%\Gemma\Gemma4-12B"
if "%VOICE%"=="1" (
    set "CTX=65536"
    set "KV=q8_0"
    set "MMPROJ_DEV="
    set "ALIAS=Gemma-4-12B-voice"
) else if "%FAST%"=="1" (
    set "CTX=131072"
    set "KV=f16"
    set "MMPROJ_DEV="
    set "ALIAS=Gemma-4-12B-fast"
) else (
    set "CTX=262144"
    set "KV=q8_0"
    set "MMPROJ_DEV=--mmproj-device none"
    set "ALIAS=Gemma-4-12B"
)

"%LLAMA_PATH%\llama-server.exe" ^
    -m "%MODEL_DIR%\gemma-4-12B-it-qat-UD-Q4_K_XL.gguf" ^
    --mmproj "%MODEL_DIR%\mmproj-BF16.gguf" %MMPROJ_DEV% ^
    --model-draft "%MODEL_DIR%\MTP\mtp-gemma-4-12B-it-Q4_0.gguf" ^
    -ngl 999 ^
    --fit off ^
    -fa on ^
    -c %CTX% ^
    --cache-type-k %KV% ^
    --cache-type-v %KV% ^
    --cache-type-k-draft %KV% ^
    --cache-type-v-draft %KV% ^
    --spec-type draft-mtp ^
    --spec-draft-n-max 4 ^
    --reasoning on ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 64 ^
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
