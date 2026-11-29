@echo off
setlocal
:: Router server con el fork PrismML: carga los modelos de presets-prism.ini.
:: Uso: llama-server-prism.bat [--PORT=8080] [--HOST=127.0.0.1]
call "%~dp0lib\common.bat" %*

"%LLAMA_PRISM_PATH%\llama-server.exe" ^
    --models-preset "%SCRIPT_DIR%llm\presets-prism.ini" ^
    --models-max 1 ^
    --host %HOST_ARG% ^
    --port %PORT_ARG%
