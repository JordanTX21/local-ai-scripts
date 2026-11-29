@echo off
setlocal
:: Router server: carga los modelos de presets.ini bajo demanda (1 a la vez).
:: Uso: llama-server.bat [--PORT=8080] [--HOST=127.0.0.1]
call "%~dp0lib\common.bat" %*

"%LLAMA_PATH%\llama-server.exe" ^
    --models-preset "%SCRIPT_DIR%llm\presets.ini" ^
    --models-max 1 ^
    --host %HOST_ARG% ^
    --port %PORT_ARG%
