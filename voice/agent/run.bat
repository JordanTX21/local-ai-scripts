@echo off
setlocal
:: Agente de voz: Gemma-4-12B --VOICE + Whisper turbo int8 + ZONOS3-Mini (ver voice\README.md).
:: Uso: run.bat [--think] [--voice Rodrigo^|Ximena^|ruta.wav] [--input-device Yeti] [--output-device HAYLOU] [--no-barge-in]
"%~dp0..\..\..\voice\envs\voice-agent\Scripts\python.exe" "%~dp0agent.py" %*
