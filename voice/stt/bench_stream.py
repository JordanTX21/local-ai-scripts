#!/usr/bin/env python3
"""Streaming cache-aware de Nemotron 3.5 ASR: WER y coste por fragmento para cada lookahead.

  ..\\voice\\envs\\nemo\\Scripts\\python.exe voice\\stt\\bench_stream.py --target-lang es-US
  ..\\voice\\envs\\nemo\\Scripts\\python.exe voice\\stt\\bench_stream.py --target-lang es-US --right 0 3 13

Reproduce el bucle de examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py
(NeMo main): conformer_stream_step fragmento a fragmento, con la cache del encoder. Solo funciona en float32
(el propio script lo exige para modelos cache-aware).

att_context_size = [56, right], en tramas de 80 ms: el fragmento dura (right + 1) x 80 ms.
Latencia aproximada de cada palabra = duracion del fragmento (hay que esperar a que llegue) + computo del paso.
El audio se lee del archivo, no del microfono: si el computo por paso es menor que la duracion del fragmento,
el modelo va por delante del tiempo real.
"""

import argparse
import datetime as dt
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_stt as b  # noqa: E402  (normalize, wer_stats, VramMonitor, rutas, HF_HOME)


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(0.95 * (len(xs) - 1))))]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="nvidia/nemotron-3.5-asr-streaming-0.6b")
    ap.add_argument("--target-lang", default="es-US")
    ap.add_argument("--right", type=int, nargs="*", default=[0, 1, 3, 6, 13], help="right context (0,1,3,6,13)")
    ap.add_argument("--left", type=int, default=56)
    args = ap.parse_args()

    import gc
    import torch
    import nemo.collections.asr as nemo_asr
    from nemo.collections.asr.parts.utils.streaming_utils import CacheAwareStreamingAudioBuffer
    from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

    torch.set_grad_enabled(False)
    refs = {k: v for k, v in json.loads((b.HERE / "references.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
    files = sorted(p for p in b.SAMPLES.glob("*.wav") if p.stem in refs)

    mon = b.VramMonitor()
    base = mon.used_mib()
    t0 = time.perf_counter()
    model = nemo_asr.models.ASRModel.from_pretrained(args.model, map_location="cpu")
    if hasattr(model, "change_decoding_strategy") and hasattr(model, "joint"):
        from omegaconf import open_dict
        cfg = model.cfg.decoding
        with open_dict(cfg):
            cfg.fused_batch_size = -1  # igual que el script oficial
        model.change_decoding_strategy(cfg)
    if hasattr(model, "set_inference_prompt"):
        model.set_inference_prompt(args.target_lang)
        model.decoding.set_strip_lang_tags(True)
    model = model.cuda().eval()
    gc.collect()
    torch.cuda.empty_cache()
    load_s = time.perf_counter() - t0
    print(f"cargado en {load_s:.1f} s | VRAM base {base:.0f} MiB, tras cargar {mon.used_mib():.0f} MiB")

    def text_of(hyps):
        h = hyps[0]
        return h.text if isinstance(h, Hypothesis) else str(h)

    def stream_file(path):
        buf = CacheAwareStreamingAudioBuffer(model=model, online_normalization=False, pad_and_drop_preencoded=False)
        buf.append_audio_file(str(path), stream_id=-1)
        cache_ch, cache_t, cache_len = model.encoder.get_initial_cache_state(batch_size=1)
        prev_hyp, pred_out, texts, step_ms, first_text_step = None, None, None, [], None
        for step, (chunk, lengths) in enumerate(iter(buf)):
            torch.cuda.synchronize()
            t = time.perf_counter()
            (pred_out, texts, cache_ch, cache_t, cache_len, prev_hyp) = model.conformer_stream_step(
                processed_signal=chunk, processed_signal_length=lengths,
                cache_last_channel=cache_ch, cache_last_time=cache_t, cache_last_channel_len=cache_len,
                keep_all_outputs=buf.is_buffer_empty(), previous_hypotheses=prev_hyp, previous_pred_out=pred_out,
                drop_extra_pre_encoded=0 if step == 0 else model.encoder.streaming_cfg.drop_extra_pre_encoded,
                return_transcription=True)
            torch.cuda.synchronize()
            step_ms.append((time.perf_counter() - t) * 1000)
            if first_text_step is None and text_of(texts).strip():
                first_text_step = step
        return text_of(texts), step_ms, first_text_step

    results = []
    for right in args.right:
        model.encoder.set_default_att_context_size(att_context_size=[args.left, right])
        chunk_ms = (right + 1) * 80
        stream_file(files[0])  # calentamiento
        mon.start()
        tot = {"sub": 0, "del": 0, "ins": 0, "n": 0}
        all_steps, rows = [], []
        for p in files:
            hyp, steps, first = stream_file(p)
            w = b.wer_stats(b.normalize(refs[p.stem]), b.normalize(hyp))
            for k in tot:
                tot[k] += w[k]
            all_steps += steps[1:]  # el primer paso procesa mas audio (pre-encode) y no es representativo
            rows.append({"id": p.stem, "wer": round(w["wer"], 4), "steps": len(steps), "first_step_ms": round(steps[0], 1),
                         "hyp": hyp})
        peak = mon.stop()
        wer = (tot["sub"] + tot["del"] + tot["ins"]) / tot["n"]
        r = {"right": right, "chunk_ms": chunk_ms, "wer": round(wer, 4),
             "step_ms_mean": round(statistics.mean(all_steps), 1), "step_ms_p95": round(p95(all_steps), 1),
             "step_ms_max": round(max(all_steps), 1), "load_bound_ratio": round(statistics.mean(all_steps) / chunk_ms, 3),
             "vram_net_peak_mib": round(peak - base), "files": rows}
        results.append(r)
        print(f"[56,{right:>2}] fragmento {chunk_ms:5d} ms | WER {wer:6.1%} | computo/paso media {r['step_ms_mean']:6.1f} ms, "
              f"p95 {r['step_ms_p95']:6.1f}, max {r['step_ms_max']:6.1f} | uso {r['load_bound_ratio']:.0%} del tiempo real | "
              f"VRAM neta {r['vram_net_peak_mib']} MiB")

    out = b.RESULTS / f"{dt.datetime.now():%Y%m%d-%H%M%S}_stream_{args.model.split('/')[-1]}_{args.target_lang}.json"
    b.RESULTS.mkdir(exist_ok=True)
    out.write_text(json.dumps({"date": dt.datetime.now().isoformat(timespec="seconds"), "model": args.model,
                               "target_lang": args.target_lang, "load_s": round(load_s, 1), "dtype": "fp32",
                               "configs": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"resultados: {out.relative_to(b.SCRIPTS)}")


if __name__ == "__main__":
    main()
