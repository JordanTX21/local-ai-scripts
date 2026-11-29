@echo off
setlocal
:: Narrar con tu voz clonada (Qwen3-TTS 0.6B + voice\refs\ref_01.wav). Ver voice\README.md.
:: Uso: narrate.bat --file texto.md ^| --clipboard ^| --text "..." ^| --ask "pedido para Gemma"  [--no-play] [--batch 4]
"%~dp0..\..\..\voice\envs\qwen3-tts\Scripts\python.exe" "%~dp0narrate.py" %*
