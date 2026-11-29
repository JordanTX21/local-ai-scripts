#!/usr/bin/env python3
"""Medicion de TTS con clonacion de voz en la RTX 3060: VRAM, carga, tiempo por frase y RTF.

Se ejecuta con el python del venv de cada motor (voice/envs/<motor>):

  ..\\voice\\envs\\chatterbox\\Scripts\\python.exe voice\\tts\\bench_tts.py --engine chatterbox --model v3
  ..\\voice\\envs\\chatterbox\\Scripts\\python.exe voice\\tts\\bench_tts.py --engine chatterbox --model es-mx-latam
  ..\\voice\\envs\\qwen3-tts\\Scripts\\python.exe voice\\tts\\bench_tts.py --engine qwen3-tts --model Qwen/Qwen3-TTS-12Hz-1.7B-Base
  ..\\voice\\envs\\qwen3-tts\\Scripts\\python.exe voice\\tts\\bench_tts.py --engine zonos3 --model ..\\voice\\src\\ZONOS3-Mini   (servidor ggml)
  ..\\voice\\envs\\faster-whisper\\Scripts\\python.exe voice\\tts\\bench_tts.py --report

Que mide (frases de tts/sentences.json, voz de referencia voice/refs/ref_01.wav):
  - VRAM de toda la GPU (NVML): base, tras cargar y pico al generar. Incluye subprocesos (servidor ZONOS).
  - load_s, y por frase: segundos de generacion (tras un calentamiento), duracion del audio y RTF = tiempo / duracion.
    Ninguno de estos motores hace streaming aqui: el "tiempo al primer audio" de una respuesta troceada por
    frases es el tiempo de generar la primera frase (tts_01 es una respuesta corta tipica).
  - Guarda los WAV en voice/outputs/tts/<fecha>_<motor>_<modelo>/ para escucharlos (acento, naturalidad).
  - La inteligibilidad (WER de Whisper large-v3-turbo int8 sobre los WAV generados, contra el texto pedido) se
    calcula aparte, en el venv de faster-whisper, y se guarda en cada resultado que aun no la tenga:
    ..\\voice\\envs\\faster-whisper\\Scripts\\python.exe voice\\tts\\bench_tts.py --intelligibility
"""

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent.parent
sys.path.insert(0, str(HERE.parent / "stt"))
import bench_stt as b  # noqa: E402  (VramMonitor, VOICE, HF_HOME)

VOICE = b.VOICE
OUTPUTS = VOICE / "outputs" / "tts"
RESULTS = HERE / "results"
REF_WAV = VOICE / "refs" / "ref_01.wav"


def write_wav(path, audio, sr):
    import numpy as np
    a = np.asarray(audio, dtype=np.float32).reshape(-1)
    pcm = (np.clip(a, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())
    return len(a) / sr


# ---------------------------------------------------------------- motores

class Chatterbox:
    """Chatterbox Multilingual (archivado por Resemble en 2026-08). --model v3 | v2 | es-mx-latam."""

    def __init__(self, args, ref_text):
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS
        self.torch = torch
        if args.model == "es-mx-latam":
            ckpt = prepare_latam_dir()
            self.model = ChatterboxMultilingualTTS.from_local(str(ckpt), device="cuda", t3_model="t3_es_mx_latam.safetensors")
        else:
            self.model = ChatterboxMultilingualTTS.from_pretrained(device="cuda", t3_model=args.model)
        self.sr = self.model.sr
        self.kw = {"exaggeration": args.exaggeration, "cfg_weight": args.cfg_weight}
        # La voz de referencia se procesa una vez (como haria un servidor); generate() reutiliza self.model.conds.
        self.model.prepare_conditionals(str(REF_WAV), exaggeration=args.exaggeration)

    def generate(self, text, seed):
        self.torch.manual_seed(seed)
        wav = self.model.generate(text, language_id="es", **self.kw)
        return wav.squeeze(0).cpu().numpy(), self.sr


def prepare_latam_dir():
    """Junta en una carpeta lo que from_local espera: el T3 del paquete es-mx-latam + ve/s3gen/grapheme/conds del repo base."""
    from huggingface_hub import hf_hub_download
    import shutil
    d = VOICE / "models" / "tts" / "chatterbox-es-mx-latam"
    d.mkdir(parents=True, exist_ok=True)
    latam = "ResembleAI/Chatterbox-Multilingual-es-mx-latam"
    base = "ResembleAI/chatterbox"
    need = {"t3_es_mx_latam.safetensors": latam, "grapheme_mtl_merged_expanded_v1.json": latam,
            "ve.pt": base, "conds.pt": base}
    for name, repo in need.items():
        if not (d / name).exists():
            shutil.copy(hf_hub_download(repo, name), d / name)
    if not (d / "s3gen.pt").exists():
        # from_local busca s3gen.pt; el paquete trae s3gen_v3.pt, al que le faltan dos buffers del tokenizador
        # (tokenizer._mel_filters y tokenizer.window). No son pesos entrenados: se toman de un S3Gen() recien creado.
        import torch
        from chatterbox.models.s3gen import S3Gen
        state = torch.load(hf_hub_download(latam, "s3gen_v3.pt"), map_location="cpu", weights_only=True)
        fresh = S3Gen().state_dict()
        missing = [k for k in fresh if k not in state]
        print(f"s3gen_v3.pt: se completan {len(missing)} claves que faltan: {missing}")
        for k in missing:
            state[k] = fresh[k]
        torch.save(state, d / "s3gen.pt")
    return d


class Qwen3TTS:
    def __init__(self, args, ref_text):
        import torch
        from qwen_tts import Qwen3TTSModel
        self.torch = torch
        self.model = Qwen3TTSModel.from_pretrained(args.model, device_map="cuda:0", dtype=torch.bfloat16,
                                                   attn_implementation=args.attn)
        self.prompt = self.model.create_voice_clone_prompt(ref_audio=str(REF_WAV), ref_text=ref_text, x_vector_only_mode=False)

    def generate(self, text, seed):
        self.torch.manual_seed(seed)
        wavs, sr = self.model.generate_voice_clone(text=text, language="Spanish", voice_clone_prompt=self.prompt)
        return wavs[0], sr


class Zonos3:
    """Servidor C++/ggml de ZONOS3-Mini (servers/ggml), compilado en voice/src/ZONOS3-Mini/servers/ggml/build-cuda.

    --model = carpeta con gguf/ (voice/models/tts/zonos3-mini). Clonacion en modo "embedding" (spk-encoder.gguf);
    el modo "reference" (por defecto del checkpoint) necesita zac-encoder.gguf + ssl-teacher.gguf (5.5 GB).
    Pide cada frase en streaming (PCM float32 a 44.1 kHz) y guarda el tiempo hasta el primer audio (ttfa_s).
    """

    BUILD = VOICE / "src" / "ZONOS3-Mini" / "servers" / "ggml" / "build-cuda"
    CUDA_BIN = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2")) / "bin" / "x64"
    URL = "http://127.0.0.1:1919"

    def __init__(self, args, ref_text):
        import atexit
        import base64
        import subprocess
        import urllib.request
        self.urllib = urllib.request
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([str(self.BUILD / "bin" / "Release"), str(self.CUDA_BIN), env["PATH"]])
        voices_dir = VOICE / "src" / "ZONOS3-Mini" / "assets" / "default_voices"
        cmd = [str(self.BUILD / "Release" / "zonos3-server.exe"), "gguf/backbone-ptq.gguf", "--gpu",
               "--port", "1919", "--batch", str(args.zonos_batch), "--tts-default-voices-dir", str(voices_dir)]
        OUTPUTS.mkdir(parents=True, exist_ok=True)
        self.log = open(OUTPUTS / "zonos3-server.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, cwd=str(VOICE / "models" / "tts" / "zonos3-mini"), env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT)
        atexit.register(self.proc.kill)
        for _ in range(120):
            try:
                self.urllib.urlopen(self.URL + "/v2/capabilities", timeout=2).read()
                break
            except Exception:
                if self.proc.poll() is not None:
                    raise RuntimeError(f"zonos3-server salio con codigo {self.proc.returncode}; ver {self.log.name}")
                time.sleep(0.5)
        # La voz se registra una vez (POST /v2/speakers, cache de la sesion). Mandarla en base64 en cada peticion
        # anade ~2.6 s fijos antes del primer audio (se vuelve a codificar).
        self.headers = {"Content-Type": "application/json", "X-TTS-Session-ID": "bench-tts"}
        if args.zonos_voice:  # voz predefinida (assets/default_voices), p. ej. "Ximena" o "Rodrigo"
            req = self.urllib.Request(self.URL + "/v2/speakers", headers=self.headers)
            data = json.loads(self.urllib.urlopen(req, timeout=30).read())
            speakers = data.get("speakers", data) if isinstance(data, dict) else data
            match = [s for s in speakers
                     if args.zonos_voice.lower() in ((s.get("label") or "") + (s.get("original_name") or "")).lower()]
            if not match:
                raise ValueError(f"No hay voz '{args.zonos_voice}'. Disponibles: {[s.get('label') for s in speakers]}")
            self.speaker_id = match[0]["id"]
            print(f"voz predefinida: {match[0].get('label')} ({self.speaker_id})")
        else:
            body = json.dumps({"label": "ref_01", "speaker_audio_name": REF_WAV.name,
                               "speaker_audio_base64": base64.b64encode(REF_WAV.read_bytes()).decode()}).encode()
            req = self.urllib.Request(self.URL + "/v2/speakers", data=body, headers=self.headers)
            self.speaker_id = json.loads(self.urllib.urlopen(req, timeout=120).read())["id"]
        # Volumen: el modelo recibe la sonoridad como condicion (LUFS). Sin ella imita la de la referencia,
        # y las grabaciones de referencia (~-31 dB de media) salen bajas.
        self.conditions = {"condition_values": {"loudness": args.zonos_loudness}} if args.zonos_loudness is not None else {}
        self.last_ttfa = None

    def generate(self, text, seed):
        import numpy as np
        body = json.dumps({"text": text, "stream": True, "seed": seed, "speaker_mode": "embedding",
                           "speaker_embedding_id": self.speaker_id, **self.conditions}).encode()
        req = self.urllib.Request(self.URL + "/v2/generate", data=body, headers=self.headers)
        t = time.perf_counter()
        chunks, self.last_ttfa = [], None
        with self.urllib.urlopen(req, timeout=300) as resp:
            while True:
                c = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                if not c:
                    break
                if self.last_ttfa is None:
                    self.last_ttfa = time.perf_counter() - t
                chunks.append(c)
        raw = b"".join(chunks)
        return np.frombuffer(raw[: len(raw) // 4 * 4], dtype=np.float32), 44100


ENGINES = {"chatterbox": Chatterbox, "qwen3-tts": Qwen3TTS, "zonos3": Zonos3}


# ---------------------------------------------------------------- run / report

def run(args):
    cfg = json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))
    sentences = cfg["sentences"]
    if args.only:
        sentences = {k: v for k, v in sentences.items() if k in args.only}

    mon = b.VramMonitor()
    base = mon.used_mib()
    mon.start()
    t0 = time.perf_counter()
    engine = ENGINES[args.engine](args, cfg["ref_text"])
    load_s = time.perf_counter() - t0
    load_peak = mon.stop()
    loaded = mon.used_mib()
    print(f"cargado en {load_s:.1f} s | VRAM base {base:.0f} MiB, tras cargar {loaded:.0f} MiB (pico de carga {load_peak:.0f})")

    engine.generate("Hola, esto es un calentamiento.", args.seed)  # no cuenta

    tag = re.sub(r"[^\w.-]+", "_", f"{args.engine}_{Path(args.model).name}{'_' + args.tag if args.tag else ''}")
    stamp = f"{dt.datetime.now():%Y%m%d-%H%M%S}"
    out_dir = OUTPUTS / f"{stamp}_{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    mon.start()
    rows = []
    for sid, text in sentences.items():
        t = time.perf_counter()
        audio, sr = engine.generate(text, args.seed)
        secs = time.perf_counter() - t
        dur = write_wav(out_dir / f"{sid}.wav", audio, sr)
        ttfa = getattr(engine, "last_ttfa", None)
        rows.append({"id": sid, "secs": round(secs, 3), "audio_s": round(dur, 2), "rtf": round(secs / dur, 3) if dur else None,
                     **({"ttfa_s": round(ttfa, 3)} if ttfa is not None else {})})
        print(f"  {sid}  {secs:6.2f} s  -> {dur:5.1f} s de audio  RTF {secs / dur if dur else float('nan'):.2f}"
              + (f"  primer audio {ttfa:.3f} s" if ttfa is not None else ""))
    peak = mon.stop()

    result = {
        "date": dt.datetime.now().isoformat(timespec="seconds"), "engine": args.engine, "model": args.model,
        "options": {k: v for k, v in vars(args).items() if k not in ("engine", "model", "report", "only") and v is not None},
        "sample_rate": int(sr),
        "vram_base_mib": round(base), "vram_loaded_mib": round(loaded), "vram_peak_mib": round(max(peak, load_peak)),
        "vram_net_peak_mib": round(max(peak, load_peak) - base), "load_s": round(load_s, 2),
        "gen_total_s": round(sum(r["secs"] for r in rows), 2), "audio_total_s": round(sum(r["audio_s"] for r in rows), 2),
        "rtf_total": round(sum(r["secs"] for r in rows) / sum(r["audio_s"] for r in rows), 3),
        "first_short_s": next((r["secs"] for r in rows if r["id"] == "tts_01"), None),
        "outputs": str(out_dir), "files": rows,
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{stamp}_{tag}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRTF {result['rtf_total']:.2f} | frase corta (tts_01) {result['first_short_s']} s | VRAM neta pico "
          f"{result['vram_net_peak_mib']} MiB | carga {load_s:.1f} s | {int(sr)} Hz\naudios: {out_dir}\nresultados: {out.relative_to(SCRIPTS)}")


def intelligibility():
    sentences = json.loads((HERE / "sentences.json").read_text(encoding="utf-8"))["sentences"]
    stt = None
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if "intelligibility_wer" in r:
            continue
        if stt is None:
            stt = b.FasterWhisper(argparse.Namespace(model="large-v3-turbo", compute_type="int8", beam_size=5, initial_prompt=None))
        tot = {"sub": 0, "del": 0, "ins": 0, "n": 0}
        for row in r["files"]:
            hyp = stt.transcribe(Path(r["outputs"]) / f"{row['id']}.wav")
            w = b.wer_stats(b.normalize(sentences[row["id"]]), b.normalize(hyp))
            for k in tot:
                tot[k] += w[k]
            row["stt_hyp"], row["stt_wer"] = hyp, round(w["wer"], 4)
        r["intelligibility_wer"] = round((tot["sub"] + tot["del"] + tot["ins"]) / tot["n"], 4)
        f.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{f.name}: WER de Whisper sobre el audio generado {r['intelligibility_wer']:.1%}")
        for row in r["files"]:
            if row["stt_wer"] > 0:
                print(f"    {row['id']} {row['stt_wer']:.0%}: {row['stt_hyp']}")


def report():
    print("| Motor | Modelo | Opciones | RTF | Frase corta (tts_01) | Audio generado | VRAM neta pico | Carga | Hz | Inteligibilidad (WER) | Fecha |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in sorted(RESULTS.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        opts = ", ".join(f"{k}={v}" for k, v in r["options"].items() if k != "seed")
        wer = f"{r['intelligibility_wer']:.1%}" if "intelligibility_wer" in r else "-"
        print(f"| {r['engine']} | {Path(r['model']).name} | {opts} | {r['rtf_total']:.2f} | {r['first_short_s']:.2f} s | "
              f"{r['audio_total_s']:.0f} s | {r['vram_net_peak_mib']} MiB | {r['load_s']:.0f} s | {r['sample_rate']} | {wer} | {r['date'][:16]} |")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=ENGINES)
    ap.add_argument("--model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", help="sufijo para distinguir ejecuciones")
    ap.add_argument("--exaggeration", type=float, default=None, help="chatterbox (por defecto 0.5)")
    ap.add_argument("--cfg-weight", type=float, default=None, help="chatterbox (por defecto 0.5)")
    ap.add_argument("--attn", default=None, help="qwen3-tts: sdpa (por defecto) | eager | flash_attention_2")
    ap.add_argument("--zonos-batch", type=int, default=None, help="zonos3: slots del servidor (por defecto 1; el servidor usa 8)")
    ap.add_argument("--zonos-voice", help="zonos3: voz predefinida (Ximena, Rodrigo, ...) en vez de clonar ref_01")
    ap.add_argument("--zonos-loudness", type=float, help="zonos3: sonoridad objetivo en LUFS (p. ej. -18)")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--intelligibility", action="store_true", help="transcribe con Whisper los audios de los resultados")
    args = ap.parse_args()
    if args.report:
        return report()
    if args.intelligibility:
        return intelligibility()
    if not args.engine or not args.model:
        ap.error("--engine y --model son obligatorios (o usa --report)")
    if args.engine == "chatterbox":
        args.exaggeration = 0.5 if args.exaggeration is None else args.exaggeration
        args.cfg_weight = 0.5 if args.cfg_weight is None else args.cfg_weight
    if args.engine == "qwen3-tts":
        args.attn = args.attn or "sdpa"
    if args.engine == "zonos3":
        args.zonos_batch = args.zonos_batch or 1
    run(args)


if __name__ == "__main__":
    main()
