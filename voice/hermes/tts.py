#!/usr/bin/env python3
"""TTS para Hermes Agent (proveedor `type: command`): ZONOS3-Mini por HTTP.

  ..\\voice\\envs\\voice-agent\\Scripts\\python.exe voice\\hermes\\tts.py TEXTO.txt SALIDA.wav [--voice Rodrigo]

Necesita el servidor de ZONOS corriendo (voice\\hermes\\zonos-server.bat, puerto 1919). Se usa /v2/generate y no
/v1/audio/speech porque Hermes pide mp3/opus a los proveedores OpenAI y ZONOS solo entrega pcm/wav. Si SALIDA
no es .wav, se convierte con ffmpeg.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

HEADERS = {"Content-Type": "application/json", "X-TTS-Session-ID": "hermes"}


def call(url, path, body=None, timeout=60):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode() if body else None, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def find_speaker(url, voice):
    data = json.loads(call(url, "/v2/speakers"))
    speakers = data.get("speakers", data) if isinstance(data, dict) else data
    match = [s for s in speakers if voice.lower() in ((s.get("label") or "") + (s.get("original_name") or "")).lower()]
    if not match:
        sys.exit(f"No hay voz '{voice}' en ZONOS: {[s.get('label') for s in speakers]}")
    return match[0]["id"]


def clean(text):
    """Quita el markdown que no se debe leer en voz alta."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_#`>|]", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--voice", default="Rodrigo", help="voz de ZONOS (Rodrigo, Ximena)")
    ap.add_argument("--loudness", type=float, default=-18.0, help="LUFS (sin esto imita el volumen de la voz)")
    ap.add_argument("--port", type=int, default=1919)
    args = ap.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    text = clean(Path(args.input).read_text(encoding="utf-8"))
    if not text:
        sys.exit("Texto vacio")
    try:
        speaker = find_speaker(url, args.voice or "Rodrigo")
    except urllib.error.URLError:
        sys.exit(f"El servidor de ZONOS no responde en {url}: arrancalo con voice\\hermes\\zonos-server.bat")

    body = {"text": text, "stream": False, "format": "wav", "seed": 0, "speaker_mode": "embedding",
            "speaker_embedding_id": speaker, "condition_values": {"loudness": args.loudness}}
    wav = call(url, "/v2/generate", body, timeout=300)

    out = Path(args.output)
    if out.suffix.lower() == ".wav":
        out.write_bytes(wav)
        return
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit(f"Hace falta ffmpeg para convertir a {out.suffix}")
    # El ffmpeg de WinGet es un enlace simbolico (WinGet\Links): Hermes Desktop (app MSIX) no puede ejecutarlo
    # (WinError 5, acceso denegado). Se usa el .exe real.
    ffmpeg = str(Path(ffmpeg).resolve())
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "zonos.wav"
        src.write_bytes(wav)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), str(out)], check=True)


if __name__ == "__main__":
    main()
