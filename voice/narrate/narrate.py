#!/usr/bin/env python3
"""Narrar texto con tu voz clonada (Qwen3-TTS 0.6B Base + voice/refs/ref_01.wav).

  voice\\narrate\\narrate.bat --file C:\\ruta\\texto.md
  voice\\narrate\\narrate.bat --clipboard
  voice\\narrate\\narrate.bat --text "Hola, esto es una prueba."
  voice\\narrate\\narrate.bat --ask "Explícame en tres párrafos qué es un modelo de difusión"
  (opciones: --no-play, --batch 4, --model Qwen/Qwen3-TTS-12Hz-1.7B-Base, --ref otra.wav --ref-text "...")

- El texto se limpia (markdown, enlaces, codigo) y se trocea en fragmentos de hasta --max-chars caracteres,
  respetando frases y parrafos.
- Qwen3-TTS genera en lotes (--batch, 4 por defecto): en la RTX 3060, lote 1 = RTF 1.96, lote 4 = RTF 0.67 (8.1 GB).
  Empieza a sonar al terminar el primer lote y el resto se genera mientras suena.
- Guarda voice/outputs/narrations/<fecha>_<titulo>.mp3 y .wav (normalizados a -16 LUFS con ffmpeg) y el .txt.
- --ask: pide el texto a Gemma-4-12B (perfil --FAST, con razonamiento), cierra Gemma y luego narra: Qwen3-TTS en
  lote 4 no cabe en la GPU junto al LLM. Si ya hay un llama-server en --llm-port, lo usa y no lo cierra.
"""

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
VOICE = SCRIPTS.parent / "voice"
OUT = VOICE / "outputs" / "narrations"
os.environ.setdefault("HF_HOME", str(VOICE / "models" / "hf-cache"))

# VRAM total medida (Qwen3-TTS 0.6B, bf16, sdpa) por tamano de lote, en MiB
VRAM_BY_BATCH = {1: 3700, 2: 5300, 4: 8100}
NARRATION_PROMPT = (
    "Escribe en español un texto pensado para ser narrado en voz alta: prosa continua en párrafos, sin markdown, "
    "sin listas, sin títulos, sin emojis ni tablas. Usa frases claras de longitud media."
)


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- texto

def clean_markdown(t):
    t = re.sub(r"```.*?```", " ", t, flags=re.S)              # bloques de codigo
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)                # imagenes
    t = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", t)            # enlaces -> texto
    t = re.sub(r"https?://\S+", " ", t)
    # [ \t] y no \s: \s tambien come saltos de linea y une parrafos (se perdian las pausas largas)
    t = re.sub(r"^[ \t]*\|.*\|[ \t]*$", " ", t, flags=re.M)                       # tablas
    t = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]*(.+?)[ \t]*#*[ \t]*$", r"\1.\n", t, flags=re.M)  # titulo -> frase y pausa
    t = re.sub(r"^[ \t]*[-*+•][ \t]+(.+?)[ \t]*$", r"\1\n", t, flags=re.M)          # cada vineta, su pausa
    t = re.sub(r"^[ \t]*\d+[.)][ \t]+(.+?)[ \t]*$", r"\1\n", t, flags=re.M)
    t = re.sub(r"[*_~>#]+", "", t)
    t = re.sub(r"\.\.(?=\s|$)", ".", t)
    return t


def chunk_text(text, max_chars):
    """Fragmentos de hasta max_chars, cortando en frases; marca fin de parrafo para una pausa mayor."""
    chunks = []
    for para in re.split(r"\n\s*\n", text):
        para = " ".join(para.split())
        if not para:
            continue
        sentences = re.split(r"(?<=[.!?…;:])\s+", para)
        cur = ""
        for s in sentences:
            while len(s) > max_chars:                         # frase demasiado larga: cortar en comas o espacios
                cut = s.rfind(", ", 0, max_chars)
                cut = cut + 1 if cut > max_chars // 3 else s.rfind(" ", 0, max_chars)
                if cur:
                    chunks.append((cur, False))
                    cur = ""
                chunks.append((s[:cut].strip(), False))
                s = s[cut:].strip()
            if cur and len(cur) + 1 + len(s) > max_chars:
                chunks.append((cur, False))
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            chunks.append((cur, True))
    return chunks


def read_clipboard():
    ps = "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-Clipboard -Raw"
    return subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, encoding="utf-8").stdout


# ---------------------------------------------------------------- LLM (--ask)

def ask_llm(prompt, port):
    url = f"http://127.0.0.1:{port}"
    proc = None
    try:
        urllib.request.urlopen(url + "/health", timeout=2)
        log(f"usando el llama-server que ya corre en el puerto {port}")
    except Exception:
        log("arrancando Gemma-4-12B --FAST para escribir el texto...")
        bat = SCRIPTS / "llm" / "windows" / "Gemma" / "Gemma-4-12B.bat"
        OUT.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(["cmd", "/c", str(bat), "--FAST", f"--PORT={port}"],
                                stdout=open(OUT / "llama-server.log", "w"), stderr=subprocess.STDOUT)
        for _ in range(300):
            try:
                if b"ok" in urllib.request.urlopen(url + "/health", timeout=2).read():
                    break
            except Exception:
                time.sleep(1)
    try:
        body = {"model": "x", "max_tokens": 6000,
                "messages": [{"role": "system", "content": NARRATION_PROMPT}, {"role": "user", "content": prompt}]}
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        t = time.perf_counter()
        r = json.loads(urllib.request.urlopen(req, timeout=1800).read())
        text = r["choices"][0]["message"]["content"]
        log(f"texto del LLM en {time.perf_counter() - t:.0f} s ({len(text)} caracteres)")
        return text
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True)
            time.sleep(3)  # que el driver libere la VRAM


# ---------------------------------------------------------------- audio

class Player:
    def __init__(self, device, sr):
        import sounddevice as sd
        self.buf, self.lock, self.done = [], threading.Lock(), threading.Event()
        self.stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32", device=device, callback=self._cb, blocksize=2048)
        self.stream.start()

    def _cb(self, out, frames, _t, _s):
        out.fill(0)
        n = 0
        with self.lock:
            while n < frames and self.buf:
                a = self.buf[0]
                k = min(len(a), frames - n)
                out[n:n + k, 0] = a[:k]
                self.buf[0] = a[k:]
                if not len(self.buf[0]):
                    self.buf.pop(0)
                n += k

    def push(self, a):
        with self.lock:
            self.buf.append(a.astype(np.float32))

    def buffered_s(self, sr):
        with self.lock:
            return sum(len(a) for a in self.buf) / sr

    def wait(self, sr):
        while self.buffered_s(sr) > 0:
            time.sleep(0.1)
        time.sleep(self.stream.latency + 0.2)
        self.stream.stop()


def level(a, target_db=-20.0):
    """Ganancia por fragmento hacia un RMS objetivo (la referencia esta grabada baja, ~-31 dB), con techo de pico."""
    rms = float(np.sqrt(np.mean(a ** 2))) + 1e-9
    g = min(10 ** (target_db / 20) / rms, 0.95 / (float(np.abs(a).max()) + 1e-9))
    return a * g


def find_output(name):
    import sounddevice as sd
    mme = [i for i, h in enumerate(sd.query_hostapis()) if "MME" in h["name"]]
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d["hostapi"] in mme and d["max_output_channels"] > 0:
            return i
    raise ValueError(f"No encuentro la salida '{name}'")


def free_vram_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(out.stdout.strip().splitlines()[0])


def ffmpeg():
    """ffmpeg de winget (Gyan.FFmpeg); si no esta, el del PATH."""
    winget = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "ffmpeg.exe"
    return str(winget) if winget.exists() else "ffmpeg"


# ---------------------------------------------------------------- main

def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file", help=".txt o .md")
    src.add_argument("--clipboard", action="store_true")
    src.add_argument("--text")
    src.add_argument("--ask", help="pedirle el texto a Gemma-4-12B")
    ap.add_argument("--model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    ap.add_argument("--ref", default=str(VOICE / "refs" / "ref_01.wav"))
    ap.add_argument("--ref-text", default=None, help="transcripcion de --ref (por defecto la de ref_01)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--max-chars", type=int, default=220)
    ap.add_argument("--output-device", default="HAYLOU")
    ap.add_argument("--no-play", action="store_true")
    ap.add_argument("--title", help="nombre del archivo (por defecto, las primeras palabras)")
    ap.add_argument("--llm-port", type=int, default=8090)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    elif args.clipboard:
        text = read_clipboard()
    elif args.ask:
        text = ask_llm(args.ask, args.llm_port)
    else:
        text = args.text
    text = clean_markdown(text or "")
    chunks = chunk_text(text, args.max_chars)
    if 0 < len(chunks) < args.batch:
        # Texto corto: trocear mas fino (por frases) para que el lote genere en paralelo en vez de un solo fragmento.
        total = sum(len(c) for c, _ in chunks)
        chunks = chunk_text(text, max(60, -(-total // args.batch)))
    if not chunks:
        sys.exit("No hay texto que narrar")
    n_chars = sum(len(c) for c, _ in chunks)
    log(f"{len(chunks)} fragmentos, {n_chars} caracteres")

    if args.ref_text is None:
        cfg = json.loads((SCRIPTS / "voice" / "tts" / "sentences.json").read_text(encoding="utf-8"))
        if Path(args.ref).name != "ref_01.wav":
            sys.exit("Con --ref distinto de ref_01.wav hay que dar --ref-text (su transcripcion exacta)")
        args.ref_text = cfg["ref_text"]

    free = free_vram_mib()
    fits = [b for b, need in VRAM_BY_BATCH.items() if need <= free - 300] if "0.6B" in args.model else [1]
    if args.batch > max(fits, default=1):
        log(f"aviso: solo hay {free} MiB libres; lote {args.batch} no cabe, uso lote {max(fits, default=1)}")
        args.batch = max(fits, default=1)

    import torch
    from qwen_tts import Qwen3TTSModel
    log(f"cargando {args.model} (lote {args.batch})...")
    model = Qwen3TTSModel.from_pretrained(args.model, device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa")
    prompt = model.create_voice_clone_prompt(ref_audio=args.ref, ref_text=args.ref_text, x_vector_only_mode=False)
    prompt_one = prompt[0] if isinstance(prompt, list) else prompt

    player, sr = None, None
    pieces, t0 = [], time.perf_counter()
    for i in range(0, len(chunks), args.batch):
        batch = chunks[i:i + args.batch]
        torch.manual_seed(args.seed + i)
        t = time.perf_counter()
        wavs, sr = model.generate_voice_clone(text=[c for c, _ in batch], language=["Spanish"] * len(batch),
                                              voice_clone_prompt=[prompt_one] * len(batch))
        gen = time.perf_counter() - t
        audio_s = sum(len(w) for w in wavs) / sr
        if player is None and not args.no_play:
            player = Player(find_output(args.output_device), sr)
            log(f"empieza a sonar tras {time.perf_counter() - t0:.1f} s")
        for (txt, para_end), w in zip(batch, wavs):
            a = np.concatenate([level(np.asarray(w, np.float32)), np.zeros(int(sr * (0.6 if para_end else 0.25)), np.float32)])
            pieces.append(a)
            if player:
                player.push(a)
        log(f"fragmentos {i + 1}-{i + len(batch)} de {len(chunks)}: {audio_s:.1f} s de audio en {gen:.1f} s (RTF {gen / audio_s:.2f})"
            + (f" | en cola {player.buffered_s(sr):.1f} s" if player else ""))

    # guardar: WAV crudo -> ffmpeg loudnorm -16 LUFS -> .wav y .mp3
    OUT.mkdir(parents=True, exist_ok=True)
    title = args.title or "_".join(re.findall(r"\w+", chunks[0][0].lower())[:6]) or "narracion"
    base = OUT / f"{dt.datetime.now():%Y%m%d-%H%M%S}_{title[:60]}"
    raw = base.with_suffix(".raw.wav")
    audio = np.concatenate(pieces)
    with wave.open(str(raw), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    ff = ffmpeg()
    norm = "loudnorm=I=-16:TP=-1.5:LRA=11"
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-af", norm, "-ar", str(sr), str(base.with_suffix(".wav"))])
    subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-i", str(raw), "-af", norm, "-ar", str(sr),
                    "-b:a", "128k", str(base.with_suffix(".mp3"))])
    raw.unlink()
    base.with_suffix(".txt").write_text("\n\n".join(c for c, _ in chunks), encoding="utf-8")
    total = time.perf_counter() - t0
    log(f"{len(audio) / sr:.0f} s de audio generados en {total:.0f} s (RTF {total / (len(audio) / sr):.2f})")
    log(f"guardado: {base.with_suffix('.mp3')}")
    if player:
        player.wait(sr)


if __name__ == "__main__":
    main()
