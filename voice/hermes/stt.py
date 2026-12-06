#!/usr/bin/env python3
"""STT para Hermes Agent (proveedor `type: command`): Whisper large-v3-turbo int8 en la GPU.

  ..\\voice\\envs\\voice-agent\\Scripts\\python.exe voice\\hermes\\stt.py ENTRADA.ogg SALIDA.txt [--language es]

Hermes guarda la nota de voz, ejecuta este script y lee el texto de SALIDA.txt. Si no hay voz, sale con error
(Hermes muestra el mensaje) y guarda el audio en voice/outputs/hermes/stt-empty/. El modelo se carga en cada
llamada (3-4 s) y se libera al salir, para no dejar 1.3 GB de VRAM ocupados junto al LLM.
"""

import argparse
import glob
import os
import re
import shutil
import sys
import time
from pathlib import Path

VOICE = Path(__file__).resolve().parents[3] / "voice"
EMPTY = VOICE / "outputs" / "hermes" / "stt-empty"  # audios sin texto, para revisar por que fallaron
os.environ.setdefault("HF_HOME", str(VOICE / "models" / "hf-cache"))

# Frases que Whisper inventa con ruido o silencio (subtitulos de videos), igual que en voice/agent/agent.py.
HALLUCINATIONS = re.compile(
    r"(gracias por ver( el v[ií]deo)?( hasta la pr[oó]xima)?|suscr[ií]bete( al canal)?|"
    r"subt[ií]tulos? (realizados? )?por .*|.*amara org.*)")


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

    # Primero con VAD (evita alucinaciones en los silencios). Si el VAD descarta todo (voz baja o muy corta),
    # se reintenta sin VAD, quitando los segmentos de no-voz y las frases que Whisper inventa con ruido.
    text, duration = transcribe(model, args.input, lang, args.beam_size, vad=True)
    if not text:
        text, duration = transcribe(model, args.input, lang, args.beam_size, vad=False)
    if not text:
        EMPTY.mkdir(parents=True, exist_ok=True)
        keep = EMPTY / f"{time.strftime('%Y%m%d-%H%M%S')}{Path(args.input).suffix}"
        shutil.copy(args.input, keep)
        sys.exit(f"No se detecto voz en el audio ({duration:.1f} s). Copia en {keep}")
    Path(args.output).write_text(text, encoding="utf-8")


def transcribe(model, path, lang, beam_size, vad):
    segments, info = model.transcribe(path, language=lang, beam_size=beam_size, vad_filter=vad)
    keep = []
    for s in segments:
        if not vad and (s.no_speech_prob > 0.6 and s.avg_logprob < -1 or s.compression_ratio > 2.4):
            continue
        keep.append(s.text.strip())
    text = " ".join(keep).strip()
    if HALLUCINATIONS.fullmatch(re.sub(r"[^\w ]", "", text.lower()).strip()):
        text = ""
    return text, info.duration


if __name__ == "__main__":
    main()
