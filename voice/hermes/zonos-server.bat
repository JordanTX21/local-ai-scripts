@echo off
setlocal
:: Servidor de ZONOS3-Mini (TTS) en el puerto 1919, para Hermes Agent (voice\hermes\tts.py).
:: Mismos argumentos que voice\agent\agent.py. Ocupa ~2.2 GB de VRAM: con un LLM cargado, usar un perfil
:: que deje sitio (Gemma-4-12B-voice cabe con Whisper + ZONOS; ver voice\README.md).
:: Uso: zonos-server.bat [puerto]
set "PORT=%~1"
if "%PORT%"=="" set "PORT=1919"
for %%i in ("%~dp0..\..\..") do set "ROOT=%%~fi"
set "BUILD=%ROOT%\voice\src\ZONOS3-Mini\servers\ggml\build-cuda"
if "%CUDA_PATH%"=="" set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2"
set "PATH=%BUILD%\bin\Release;%CUDA_PATH%\bin\x64;%PATH%"
cd /d "%ROOT%\voice\models\tts\zonos3-mini"
"%BUILD%\Release\zonos3-server.exe" gguf/backbone-ptq.gguf --gpu --port %PORT% --batch 1 ^
    --tts-default-voices-dir "%ROOT%\voice\src\ZONOS3-Mini\assets\default_voices"
