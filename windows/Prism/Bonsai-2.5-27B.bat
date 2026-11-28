@echo off
setlocal
:: Ternary-Bonsai-2.5-27B PTQ1_0 + MTP + vision (fork PrismML).
:: Perfil normal = configuracion del video https://www.youtube.com/watch?v=l9kGwmPO50A
:: --FAST = contexto 65536 + draft MTP (perfil cuda-consumer de presets/llama.cpp/mtp-cuda.json).
:: Uso: Bonsai-2.5-27B.bat [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
call "%~dp0..\lib\common.bat" %*

set "MODEL_DIR=%MODELS_FOLDER%\Prism\Ternary-Bonsai-2.5-27B"
if "%FAST%"=="1" (
    set "CTX=65536"
    set "KV=q8_0"
    set "MMPROJ_DEV="
    set "SPEC=--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0"
    set "ALIAS=Bonsai-2.5-27B-fast"
) else (
    set "CTX=262144"
    set "KV=q4_0"
    set "MMPROJ_DEV=--mmproj-device none"
    set "SPEC="
    set "ALIAS=Bonsai-2.5-27B"
)

"%LLAMA_PRISM_PATH%\llama-server.exe" ^
    --model "%MODEL_DIR%\Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf" ^
    --mmproj "%MODEL_DIR%\Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf" %MMPROJ_DEV% ^
    --image-min-tokens 1024 ^
    -ngl 999 ^
    --fit off ^
    -fa on ^
    --load-mode none ^
    --threads 6 ^
    --threads-batch 12 ^
    --ctx-size %CTX% ^
    --cache-type-k %KV% ^
    --cache-type-v %KV% ^
    %SPEC% ^
    --parallel 1 ^
    --temp 1.0 ^
    --top-p 0.95 ^
    --top-k 20 ^
    --min-p 0.0 ^
    --presence-penalty 0.0 ^
    --repeat-penalty 1.0 ^
    --reasoning on ^
    --reasoning-effort medium ^
    --log-verbosity 4 ^
    --host %HOST_ARG% ^
    --port %PORT_ARG% ^
    --alias %ALIAS%
