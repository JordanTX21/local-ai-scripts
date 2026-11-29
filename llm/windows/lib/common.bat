:: Helper compartido por todos los scripts de Windows.
:: Uso (desde un script con setlocal):  call "%~dp0..\lib\common.bat" %*
::
:: Argumentos:
::   --PORT=8080        puerto (por defecto 8080)
::   --HOST=127.0.0.1   host (por defecto 127.0.0.1; 0.0.0.0 para la red local)
::   --FAST             perfil de chat (contexto corto, KV f16, vision en GPU)
::   --VOICE            perfil de voz: deja VRAM libre para STT + TTS (solo los modelos que lo tienen)
::
:: Deja definidas: PORT_ARG, HOST_ARG, FAST, VOICE, SCRIPT_DIR, LLAMA_PATH,
::                 LLAMA_PRISM_PATH, MODELS_FOLDER

:: Carpeta scripts\ (este archivo esta en scripts\llm\windows\lib\).
:: Se calcula ANTES de parsear: "shift" tambien desplaza %0.
for %%i in ("%~dp0..\..\..") do set "SCRIPT_DIR=%%~fi\"

set "PORT_ARG=8080"
set "HOST_ARG=127.0.0.1"
set "FAST=0"
set "VOICE=0"

:: cmd trata "=" como separador, asi que --PORT=8080 llega como "--PORT" "8080".
:: Se aceptan ambas formas: --PORT=8080, "--PORT=8080" y --PORT 8080.
:parse_args
if "%~1"=="" goto end_parse_args
set "ARG_NAME="
set "ARG_VAL="
for /f "tokens=1,2 delims==" %%a in ("%~1") do (
    set "ARG_NAME=%%a"
    set "ARG_VAL=%%b"
)
if /i "%ARG_NAME%"=="--FAST" set "FAST=1"
if /i "%ARG_NAME%"=="--VOICE" set "VOICE=1"
if /i "%ARG_NAME%"=="--PORT" (
    if defined ARG_VAL (set "PORT_ARG=%ARG_VAL%") else (set "PORT_ARG=%~2" & shift)
)
if /i "%ARG_NAME%"=="--HOST" (
    if defined ARG_VAL (set "HOST_ARG=%ARG_VAL%") else (set "HOST_ARG=%~2" & shift)
)
shift
goto parse_args
:end_parse_args
set "ARG_NAME="
set "ARG_VAL="
cd /d "%SCRIPT_DIR%"

if exist "%SCRIPT_DIR%.env" (
    for /f "usebackq eol=# tokens=1,* delims==" %%A in ("%SCRIPT_DIR%.env") do (
        set "%%A=%%~B"
    )
)

if "%LLAMA_PATH%"=="" set "LLAMA_PATH=..\llm\bin\llama.cpp-v1.1.0-dev"
if "%LLAMA_PRISM_PATH%"=="" set "LLAMA_PRISM_PATH=..\llm\bin\llama-prism-b12232-f702476"
if "%MODELS_FOLDER%"=="" set "MODELS_FOLDER=..\llm\models"

:: Impedir la suspension de Windows mientras llama-server este abierto
start "" /b powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "%SCRIPT_DIR%lib\keepawake.ps1"
exit /b 0
