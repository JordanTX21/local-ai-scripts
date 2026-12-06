#!/usr/bin/env python3
"""STT para Hermes Agent (proveedor `type: command`): Whisper large-v3-turbo int8 en la GPU.

  ..\\voice\\envs\\voice-agent\\Scripts\\python.exe voice\\hermes\\stt.py ENTRADA.ogg SALIDA.txt [--language es]

Hermes guarda la nota de voz, ejecuta este script y lee el texto de SALIDA.txt. El modelo se carga en cada
llamada (3-4 s) y se libera al salir, para no dejar 1.3 GB de VRAM ocupados junto al LLM.
"""

import argparse
import glob
import os
import sys
from pathlib import Path

VOICE = Path(__file__).resolve().parents[3] / "voice"
os.environ.setdefault("HF_HOME", str(VOICE / "models" / "hf-cache"))


def add_nvidia_dll_dirs():
    """En Windows, las DLL de los paquetes pip nvidia-* (cuBLAS, cuDNN) no estan en el PATH."""
    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--language", default="es", help="codigo de idioma; 'auto' para detectarlo")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--beam-size", type=int, default=5)
    args = ap.parse_args()

    add_nvidia_dll_dirs()
    from faster_whisper import WhisperModel

    model = WhisperModel(args.model or "large-v3-turbo", device="cuda", compute_type=args.compute_type)
    lang = None if args.language in ("", "auto") else args.language
    segments, _ = model.transcribe(args.input, language=lang, beam_size=args.beam_size, vad_filter=True)
    text = " ".join(s.text.strip() for s in segments).strip()
    Path(args.output).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
