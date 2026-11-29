#!/usr/bin/env python3
"""Medicion de STT en la RTX 3060: VRAM, carga, velocidad (RTF) y WER sobre tus audios.

Se ejecuta con el python del venv de cada motor (voice/envs/<motor>):

  ..\\voice\\envs\\faster-whisper\\Scripts\\python.exe voice\\stt\\bench_stt.py --engine faster-whisper --model large-v3-turbo --compute-type int8
  ..\\voice\\envs\\nemo\\Scripts\\python.exe voice\\stt\\bench_stt.py --engine nemo --model nvidia/parakeet-tdt-0.6b-v3
  ..\\voice\\envs\\faster-whisper\\Scripts\\python.exe voice\\stt\\bench_stt.py --report   (tabla con todos los resultados;
                                                  necesita jiwer y num2words, que estan en cualquiera de los venvs)

Que mide:
  - vram_base / vram_loaded / vram_peak: memoria usada en TODA la GPU (NVML), antes de cargar, tras cargar
    y el pico durante la transcripcion. El neto (peak - base) es lo que el motor necesita.
  - load_s: tiempo de carga del modelo (con los pesos ya descargados).
  - Por audio: segundos de transcripcion (tras un calentamiento que no cuenta), RTF = tiempo / duracion del audio.
  - WER: con normalizacion (minusculas, sin puntuacion, cifras -> palabras con num2words). Tambien sin tildes.
"""

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys
import threading
import time
import unicodedata
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
VOICE = Path(os.environ.get("VOICE_FOLDER", SCRIPTS.parent / "voice")).resolve()
SAMPLES = VOICE / "samples" / "stt"
RESULTS = HERE / "results"

# Cache de Hugging Face dentro de voice/ (no en C:\Users\...\.cache)
os.environ.setdefault("HF_HOME", str(VOICE / "models" / "hf-cache"))


def add_nvidia_dll_dirs():
    """En Windows, las DLL de los paquetes pip nvidia-* (cuBLAS, cuDNN) no estan en el PATH."""
    if os.name != "nt":
        return
    for bin_dir in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(bin_dir)
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ["PATH"]


# ---------------------------------------------------------------- VRAM (NVML)

class VramMonitor:
    def __init__(self, interval=0.05):
        import pynvml
        pynvml.nvmlInit()
        self.nvml = pynvml
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def used_mib(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20

    def start(self):
        self.peak = self.used_mib()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self.used_mib())
            time.sleep(self.interval)

    def stop(self):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self.used_mib())
        return self.peak


# ---------------------------------------------------------------- WER

def digits_to_words(text):
    from num2words import num2words
    text = re.sub(r"(\d)[.,](\d{3})(?!\d)", r"\1\2", text)  # 8.080 / 8,080 -> 8080
    return re.sub(r"\d+", lambda m: " " + num2words(int(m.group()), lang="es") + " ", text)


def normalize(text, accents=True):
    text = digits_to_words(text.lower())
    text = re.sub(r"[^\w\s]", " ", text)
    if not accents:
        text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    return " ".join(text.split())


def wer_stats(ref, hyp):
    import jiwer
    o = jiwer.process_words(ref, hyp)
    return {"wer": o.wer, "sub": o.substitutions, "del": o.deletions, "ins": o.insertions, "n": len(ref.split())}


# ---------------------------------------------------------------- motores

class FasterWhisper:
    def __init__(self, args):
        add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel
        self.model = WhisperModel(args.model, device="cuda", compute_type=args.compute_type)
        self.beam = args.beam_size
        self.prompt = args.initial_prompt

    def transcribe(self, path):
        segments, _ = self.model.transcribe(str(path), language="es", beam_size=self.beam, vad_filter=False,
                                            initial_prompt=self.prompt)
        return " ".join(s.text.strip() for s in segments)  # el generador hace el trabajo al iterarlo


class Nemo:
    def __init__(self, args):
        import torch
        import nemo.collections.asr as nemo_asr
        self.torch = torch
        # Cargar en CPU y luego mover: con map_location="cuda" queda una segunda copia de los pesos en la GPU
        # (4.9 GB asignados para 2.4 GB de pesos) hasta que el GC la libera.
        self.model = nemo_asr.models.ASRModel.from_pretrained(args.model, map_location="cpu")
        if args.dtype == "bf16":
            self.model = self.model.to(torch.bfloat16)
        self.model = self.model.cuda().eval()
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        self.target_lang = args.target_lang

    def transcribe(self, path):
        kwargs = {"batch_size": 1, "verbose": False}
        if self.target_lang:
            kwargs["target_lang"] = self.target_lang
        with self.torch.inference_mode():
            out = self.model.transcribe([str(path)], **kwargs)
        if isinstance(out, tuple):  # algunas versiones devuelven (best, all)
            out = out[0]
        item = out[0]
        text = item.text if hasattr(item, "text") else str(item)
        return " ".join(re.sub(r"<[a-z]{2,3}-[A-Z]{2}>", " ", text).split())  # Nemotron añade <es-US>, etc.


ENGINES = {"faster-whisper": FasterWhisper, "nemo": Nemo}


# ---------------------------------------------------------------- run / report

def audio_seconds(path):
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def run(args):
    refs = {k: v for k, v in json.loads((HERE / "references.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
    files = sorted(p for p in SAMPLES.glob("*.wav") if p.stem in refs)
    if args.only:
        files = [p for p in files if p.stem in args.only]
    if not files:
        sys.exit(f"No hay audios con transcripcion en {SAMPLES}")

    mon = VramMonitor()
    base = mon.used_mib()
    mon.start()
    t0 = time.perf_counter()
    engine = ENGINES[args.engine](args)
    load_s = time.perf_counter() - t0
    load_peak = mon.stop()
    loaded = mon.used_mib()
    print(f"cargado en {load_s:.1f} s | VRAM base {base:.0f} MiB, tras cargar {loaded:.0f} MiB (pico de carga {load_peak:.0f})")

    engine.transcribe(files[0])  # calentamiento (kernels, cuDNN autotune); no cuenta

    mon.start()
    rows, tot = [], {"sub": 0, "del": 0, "ins": 0, "n": 0}
    tot_na = dict(tot)
    for p in files:
        dur = audio_seconds(p)
        t = time.perf_counter()
        hyp = engine.transcribe(p)
        secs = time.perf_counter() - t
        w = wer_stats(normalize(refs[p.stem]), normalize(hyp))
        w_na = wer_stats(normalize(refs[p.stem], False), normalize(hyp, False))
        for k in tot:
            tot[k] += w[k]
            tot_na[k] += w_na[k]
        rows.append({"id": p.stem, "audio_s": round(dur, 2), "secs": round(secs, 3), "rtf": round(secs / dur, 4),
                     "wer": round(w["wer"], 4), "wer_no_accents": round(w_na["wer"], 4), "hyp": hyp})
        print(f"  {p.stem}  {dur:5.1f} s audio  {secs:6.3f} s  RTF {secs / dur:.3f}  WER {w['wer']:6.1%}  | {hyp}")
    peak = mon.stop()

    corpus = lambda t: (t["sub"] + t["del"] + t["ins"]) / t["n"]
    result = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "engine": args.engine, "model": args.model,
        "options": {k: v for k, v in vars(args).items() if k not in ("engine", "model", "report", "only") and v is not None},
        "vram_base_mib": round(base), "vram_loaded_mib": round(loaded), "vram_peak_mib": round(max(peak, load_peak)),
        "vram_net_peak_mib": round(max(peak, load_peak) - base),
        "load_s": round(load_s, 2),
        "audio_total_s": round(sum(r["audio_s"] for r in rows), 2),
        "transcribe_total_s": round(sum(r["secs"] for r in rows), 3),
        "rtf_total": round(sum(r["secs"] for r in rows) / sum(r["audio_s"] for r in rows), 4),
        "max_secs_short": max((r["secs"] for r in rows if r["audio_s"] < 15), default=None),
        "wer": round(corpus(tot), 4), "wer_no_accents": round(corpus(tot_na), 4),
        "files": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    tag = re.sub(r"[^\w.-]+", "_", f"{args.engine}_{args.model}_{args.compute_type or ''}".strip("_"))
    out = RESULTS / f"{dt.datetime.now():%Y%m%d-%H%M%S}_{tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWER {result['wer']:.1%} (sin tildes {result['wer_no_accents']:.1%}) | RTF {result['rtf_total']:.3f} | "
          f"VRAM neta pico {result['vram_net_peak_mib']} MiB | carga {load_s:.1f} s\nresultados: {out.relative_to(SCRIPTS)}")


def short_wer(r, refs, limit=15):
    """WER de los audios de menos de `limit` s (intervenciones normales en una conversacion)."""
    errors = words = 0
    for row in r["files"]:
        if row["audio_s"] < limit:
            w = wer_stats(normalize(refs[row["id"]]), normalize(row["hyp"]))
            errors += w["sub"] + w["del"] + w["ins"]
            words += w["n"]
    return errors / words if words else float("nan")


def report():
    refs = json.loads((HERE / "references.json").read_text(encoding="utf-8"))
    rows = []
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "engine" not in r:  # resultados de bench_stream.py (otro formato)
            continue
        opts = ", ".join(f"{k}={v}" for k, v in r["options"].items())
        rows.append(f"| {r['engine']} | {r['model']} | {opts} | {r['wer']:.1%} | {short_wer(r, refs):.1%} | {r['wer_no_accents']:.1%} | "
                    f"{r['rtf_total']:.3f} | {r['max_secs_short']:.2f} s | {r['vram_net_peak_mib']} MiB | {r['load_s']:.1f} s | {r['date'][:16]} |")
    print("| Motor | Modelo | Opciones | WER | WER cortos (<15 s) | WER sin tildes | RTF | Max. audio corto | VRAM neta pico | Carga | Fecha |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    print("\n".join(rows) if rows else "(sin resultados)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows usa cp1252 y rompe las tildes
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=ENGINES)
    ap.add_argument("--model")
    ap.add_argument("--compute-type", help="faster-whisper: int8, int8_float16, float16")
    ap.add_argument("--beam-size", type=int, default=None, help="faster-whisper (por defecto 5)")
    ap.add_argument("--initial-prompt", help="faster-whisper: texto de contexto con vocabulario (p. ej. nombres de modelos)")
    ap.add_argument("--target-lang", help="nemo: codigo de idioma si el modelo lo pide (p. ej. es-ES)")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], help="nemo: precision de los pesos (por defecto fp32)")
    ap.add_argument("--only", nargs="*", help="solo estos ids (stt_01 ...)")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.report:
        return report()
    if not args.engine or not args.model:
        ap.error("--engine y --model son obligatorios (o usa --report)")
    if args.engine == "faster-whisper":
        args.compute_type = args.compute_type or "int8"
        args.beam_size = args.beam_size or 5
    run(args)


if __name__ == "__main__":
    main()
