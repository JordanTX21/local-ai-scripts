#!/usr/bin/env python3
"""LLM + STT + TTS a la vez en la RTX 3060: VRAM, desborde a memoria compartida y velocidad de cada pieza.

  ..\\voice\\envs\\qwen3-tts\\Scripts\\python.exe voice\\bench_coexist.py --ctx 131072 32768 --tts zonos3
  ..\\voice\\envs\\qwen3-tts\\Scripts\\python.exe voice\\bench_coexist.py --ctx 32768 --no-mmproj --tts zonos3

Para cada contexto: arranca llama-server con Gemma-4-12B (los mismos argumentos que el perfil fast de
llm/windows/Gemma/Gemma-4-12B.bat: KV f16, draft MTP, salvo -c y, con --no-mmproj, sin vision), mide el LLM solo,
carga al lado Whisper large-v3-turbo int8 (en este proceso, venv con faster-whisper) y el TTS, y vuelve a medir:
  - VRAM dedicada (NVML) y "Shared Usage" del adaptador NVIDIA (desborde: la linea base es ~200-650 MiB).
  - LLM: tok/s de generacion (timings de llama-server) solo y con la voz cargada.
  - STT: RTF en stt_01..07. TTS: tiempo total y primer audio en 3 frases.
El venv debe tener faster-whisper ademas del TTS: se usa el de qwen3-tts y se le instala faster-whisper.
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "stt"))
sys.path.insert(0, str(HERE / "tts"))
import bench_stt as b  # noqa: E402
import bench_tts as t  # noqa: E402

SCRIPTS = HERE.parent
ROOT = SCRIPTS.parent
LLAMA = ROOT / "llm" / "bin" / "llama.cpp-v1.1.0-dev" / "llama-server.exe"
GEMMA = ROOT / "llm" / "models" / "Gemma" / "Gemma4-12B"
PORT = 8097


def shared_usage_mib():
    """Shared Usage del adaptador con mas memoria dedicada en uso (la NVIDIA). Clases CIM: no dependen del idioma."""
    ps = ("Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory | "
          "Select-Object Name,DedicatedUsage,SharedUsage | ConvertTo-Json")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True).stdout
    rows = json.loads(out)
    rows = rows if isinstance(rows, list) else [rows]
    nv = max(rows, key=lambda r: int(r["DedicatedUsage"]))
    return int(nv["SharedUsage"]) / 2**20


def llm_cmd(ctx, mmproj, kv="f16"):
    cmd = [str(LLAMA), "-m", str(GEMMA / "gemma-4-12B-it-qat-UD-Q4_K_XL.gguf"),
           "--model-draft", str(GEMMA / "MTP" / "mtp-gemma-4-12B-it-Q4_0.gguf"),
           "-ngl", "999", "--fit", "off", "-fa", "on", "-c", str(ctx),
           "--cache-type-k", kv, "--cache-type-v", kv, "--cache-type-k-draft", kv, "--cache-type-v-draft", kv,
           "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "--reasoning", "on",
           "--temp", "1.0", "--top-p", "0.95", "--top-k", "64", "--min-p", "0.0",
           "-np", "1", "--kv-unified", "--cache-idle-slots", "--threads", "6", "--threads-batch", "12",
           "--host", "127.0.0.1", "--port", str(PORT), "-a", "Gemma-4-12B-voice"]
    if mmproj:
        cmd[3:3] = ["--mmproj", str(GEMMA / "mmproj-BF16.gguf")]
    return cmd


def llm_tps(prompt="Explica en un párrafo de unas 150 palabras qué es un servidor de inferencia local.", max_tokens=600, runs=3):
    """Mediana de `runs` generaciones: con draft MTP la velocidad varia entre ejecuciones segun la aceptacion."""
    import statistics
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).encode()
    speeds = []
    for _ in range(runs):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=600).read())
        speeds.append(round(r["timings"]["predicted_per_second"], 1))
    return statistics.median(speeds), speeds


def wait_llm(proc):
    for _ in range(240):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server salio con codigo {proc.returncode}")
        try:
            if json.loads(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).read()).get("status") == "ok":
                return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server no arranco")


def measure_voice(stt, tts, refs, sentences):
    stt_rtf = []
    for p in sorted(b.SAMPLES.glob("stt_0[1-7].wav")):
        t0 = time.perf_counter()
        stt.transcribe(p)
        stt_rtf.append((time.perf_counter() - t0) / b.audio_seconds(p))
    tts_rows = []
    for sid in ("tts_01", "tts_02", "tts_03"):
        t0 = time.perf_counter()
        audio, sr = tts.generate(sentences[sid], 0)
        secs = time.perf_counter() - t0
        dur = len(audio) / sr
        tts_rows.append({"id": sid, "secs": round(secs, 3), "rtf": round(secs / dur, 3),
                         "ttfa_s": round(getattr(tts, "last_ttfa", None) or secs, 3)})
    return {"stt_rtf_mean": round(sum(stt_rtf) / len(stt_rtf), 4), "tts": tts_rows}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ctx", type=int, nargs="+", default=[131072, 32768])
    ap.add_argument("--no-mmproj", action="store_true", help="sin vision (no carga el mmproj en la GPU)")
    ap.add_argument("--kv", default="f16", choices=["f16", "q8_0", "q4_0"], help="tipo de KV cache (K y V iguales, tambien el draft)")
    ap.add_argument("--tts", default="zonos3", choices=["zonos3", "qwen3-tts"])
    ap.add_argument("--tts-model", default=None)
    args = ap.parse_args()

    refs = json.loads((b.HERE / "references.json").read_text(encoding="utf-8"))
    tts_cfg = json.loads((t.HERE / "sentences.json").read_text(encoding="utf-8"))
    sentences = tts_cfg["sentences"]
    tts_model = args.tts_model or {"zonos3": str(ROOT / "voice" / "models" / "tts" / "zonos3-mini"),
                                   "qwen3-tts": "Qwen/Qwen3-TTS-12Hz-0.6B-Base"}[args.tts]
    mon = b.VramMonitor()
    results = []
    for ctx in args.ctx:
        print(f"\n=== Gemma-4-12B ctx {ctx} {args.kv}{' sin vision' if args.no_mmproj else ' con vision en GPU'} + Whisper turbo int8 + {args.tts}")
        base_vram, base_shared = mon.used_mib(), shared_usage_mib()
        log = open(t.OUTPUTS / f"coexist-llama-{ctx}.log", "w", encoding="utf-8")
        llm = subprocess.Popen(llm_cmd(ctx, not args.no_mmproj, args.kv), cwd=str(SCRIPTS), stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_llm(llm)
            llm_tps()  # calentamiento
            r = {"ctx": ctx, "kv": args.kv, "mmproj": not args.no_mmproj, "tts": args.tts, "tts_model": tts_model,
                 "base_vram_mib": round(base_vram), "base_shared_mib": round(base_shared)}
            r["llm_vram_mib"], r["llm_shared_mib"] = round(mon.used_mib()), round(shared_usage_mib())
            r["llm_alone_tps"], r["llm_alone_runs"] = llm_tps()
            print(f"LLM solo: VRAM {r['llm_vram_mib']} MiB, compartida {r['llm_shared_mib']} MiB, {r['llm_alone_tps']} tok/s {r['llm_alone_runs']}")

            stt = b.FasterWhisper(argparse.Namespace(model="large-v3-turbo", compute_type="int8", beam_size=5, initial_prompt=None))
            targs = argparse.Namespace(model=tts_model, zonos_batch=1, zonos_voice="Rodrigo", zonos_loudness=-18.0,
                                       attn="sdpa", exaggeration=0.5, cfg_weight=0.5)
            tts = t.ENGINES[args.tts](targs, tts_cfg["ref_text"])
            stt.transcribe(b.SAMPLES / "stt_01.wav")
            tts.generate("Hola, esto es un calentamiento.", 0)
            r["all_vram_mib"], r["all_shared_mib"] = round(mon.used_mib()), round(shared_usage_mib())
            r["llm_with_voice_tps"], r["llm_with_voice_runs"] = llm_tps()
            r.update(measure_voice(stt, tts, refs, sentences))
            r["after_voice_shared_mib"] = round(shared_usage_mib())
            print(f"Todo cargado: VRAM {r['all_vram_mib']} MiB, compartida {r['all_shared_mib']} MiB "
                  f"(tras medir {r['after_voice_shared_mib']}) | LLM {r['llm_with_voice_tps']} tok/s {r['llm_with_voice_runs']} | "
                  f"STT RTF {r['stt_rtf_mean']} | TTS " + ", ".join(f"{x['id']} {x['secs']} s (1er audio {x['ttfa_s']} s)" for x in r["tts"]))
            results.append(r)
            del stt
            if hasattr(tts, "proc"):
                tts.proc.kill()
                tts.proc.wait()
            del tts
        finally:
            llm.kill()
            llm.wait()
            log.close()
            import gc
            gc.collect()
            try:  # sin esto, un TTS de PyTorch (Qwen3-TTS) sigue ocupando la VRAM en la vuelta siguiente
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass
            time.sleep(3)

    out = HERE / "coexist-results" / f"{dt.datetime.now():%Y%m%d-%H%M%S}_gemma_{args.kv}_{args.tts}{'_novision' if args.no_mmproj else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nresultados: {out.relative_to(SCRIPTS)}")


if __name__ == "__main__":
    main()
