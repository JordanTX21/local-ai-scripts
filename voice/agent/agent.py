#!/usr/bin/env python3
"""Agente de voz local: VAD (Silero) -> STT (Whisper turbo) -> LLM (Gemma-4-12B-voice) -> TTS (ZONOS3-Mini).

  voice\\agent\\run.bat                         (o ..\\voice\\envs\\voice-agent\\Scripts\\python.exe voice\\agent\\agent.py)
  voice\\agent\\run.bat --think                 razonamiento de Gemma activado (mas lento antes de la primera frase)
  voice\\agent\\run.bat --simulate ..\\voice\\samples\\stt\\stt_0[1-7].wav --no-play     medir latencias sin hablar

Arranca llama-server con llm\\windows\\Gemma\\Gemma-4-12B.bat --VOICE y el servidor de ZONOS, y los cierra al salir.
- Escucha siempre: Silero VAD decide cuando empiezas y terminas de hablar (--silence-ms de silencio).
- Mientras el asistente habla, si empiezas a hablar (--barge-ms seguidos), se calla y te escucha. En el historial
  queda solo lo que llego a sonar.
- El texto del LLM se trocea por frases y cada frase se sintetiza en cuanto esta completa (ZONOS en streaming).
- Por turno imprime y guarda (voice/outputs/agent/turns.jsonl) las latencias desde que dejaste de hablar.
"""

import argparse
import base64
import collections
import datetime as dt
import json
import os
import queue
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
ROOT = SCRIPTS.parent
VOICE = ROOT / "voice"
OUT = VOICE / "outputs" / "agent"
os.environ.setdefault("HF_HOME", str(VOICE / "models" / "hf-cache"))

SR_IN = 16000            # Silero y Whisper trabajan a 16 kHz
CHUNK = 512              # 32 ms por paso de VAD
SR_OUT = 44100           # ZONOS devuelve PCM float32 a 44.1 kHz

SYSTEM_PROMPT = (
    "Eres un asistente de voz que conversa en español con un usuario de Perú. Tus respuestas se leen en voz alta: "
    "responde de forma breve y natural, normalmente en una a tres frases. No uses markdown, listas, emojis, "
    "tablas ni bloques de código. Si te piden algo largo, resume lo esencial y ofrece ampliar."
)
# Frases que Whisper inventa con ruido o silencio (subtitulos de videos). Si la transcripcion es solo eso, se descarta.
HALLUCINATIONS = re.compile(
    r"(gracias por ver( el v[ií]deo)?( hasta la pr[oó]xima)?|suscr[ií]bete( al canal)?|"
    r"subt[ií]tulos? (realizados? )?por .*|.*amara org.*)")


def log(msg):
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- VAD

class SileroVAD:
    """Silero VAD v6 (el ONNX que trae faster-whisper), paso a paso: 512 muestras + 64 de contexto, estado h/c."""

    def __init__(self):
        import faster_whisper
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        path = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset()

    def reset(self):
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.ctx = np.zeros(64, np.float32)

    def __call__(self, chunk):
        x = np.concatenate([self.ctx, chunk]).reshape(1, -1).astype(np.float32)
        out, self.h, self.c = self.sess.run(None, {"input": x, "h": self.h, "c": self.c})
        self.ctx = chunk[-64:]
        return float(out.reshape(-1)[0])


# ---------------------------------------------------------------- audio de salida

class Player:
    """Reproduce PCM float32 a 44.1 kHz. Lleva la cuenta de muestras reproducidas para saber que se llego a oir."""

    def __init__(self, device, enabled=True):
        self.buf = collections.deque()
        self.lock = threading.Lock()
        self.played = 0          # muestras ya entregadas a la tarjeta (contador global)
        self.queued = 0          # muestras encoladas (contador global)
        self.first_play_cb = None
        self.paused = False      # pausa durante una posible interrupcion (hasta que Whisper confirme que hablaste)
        self.enabled = enabled
        self.latency = 0.0
        if enabled:
            import sounddevice as sd
            self.stream = sd.OutputStream(samplerate=SR_OUT, channels=1, dtype="float32", device=device,
                                          callback=self._cb, blocksize=1024)
            self.stream.start()
            self.latency = float(self.stream.latency)

    def _cb(self, outdata, frames, _time, _status):
        out = outdata[:, 0]
        out.fill(0)
        n = 0
        with self.lock:
            while not self.paused and n < frames and self.buf:
                a = self.buf[0]
                take = min(len(a), frames - n)
                out[n:n + take] = a[:take]
                if take == len(a):
                    self.buf.popleft()
                else:
                    self.buf[0] = a[take:]
                n += take
            if n and self.first_play_cb:
                cb, self.first_play_cb = self.first_play_cb, None
                cb()
            self.played += n

    def push(self, pcm):
        with self.lock:
            if not self.enabled:   # sin dispositivo: se da por reproducido al instante
                if self.first_play_cb:
                    cb, self.first_play_cb = self.first_play_cb, None
                    cb()
                self.queued += len(pcm)
                self.played = self.queued
                return
            self.buf.append(pcm)
            self.queued += len(pcm)

    def clear(self):
        with self.lock:
            dropped = sum(len(a) for a in self.buf)
            self.buf.clear()
            self.queued -= dropped
            self.first_play_cb = None
            self.paused = False

    def pause(self):
        with self.lock:
            self.paused = True

    def resume(self):
        with self.lock:
            self.paused = False

    def busy(self):
        with self.lock:
            return bool(self.buf)


# ---------------------------------------------------------------- servidores

class Servers:
    def __init__(self, args):
        self.args = args
        self.llm_proc = self.tts_proc = None
        OUT.mkdir(parents=True, exist_ok=True)

    def start(self):
        if not self.args.no_start_llm:
            bat = SCRIPTS / "llm" / "windows" / "Gemma" / "Gemma-4-12B.bat"
            self.llm_log = open(OUT / "llama-server.log", "w", encoding="utf-8")
            self.llm_proc = subprocess.Popen(["cmd", "/c", str(bat), "--VOICE", f"--PORT={self.args.llm_port}"],
                                             stdout=self.llm_log, stderr=subprocess.STDOUT)
        build = VOICE / "src" / "ZONOS3-Mini" / "servers" / "ggml" / "build-cuda"
        cuda_bin = Path(os.environ.get("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2")) / "bin" / "x64"
        env = dict(os.environ)
        env["PATH"] = os.pathsep.join([str(build / "bin" / "Release"), str(cuda_bin), env["PATH"]])
        self.tts_log = open(OUT / "zonos3-server.log", "w", encoding="utf-8")
        self.tts_proc = subprocess.Popen(
            [str(build / "Release" / "zonos3-server.exe"), "gguf/backbone-ptq.gguf", "--gpu", "--port", str(self.args.tts_port),
             "--batch", "1", "--tts-default-voices-dir", str(VOICE / "src" / "ZONOS3-Mini" / "assets" / "default_voices")],
            cwd=str(VOICE / "models" / "tts" / "zonos3-mini"), env=env, stdout=self.tts_log, stderr=subprocess.STDOUT)
        self._wait(f"http://127.0.0.1:{self.args.tts_port}/v2/capabilities", self.tts_proc, "ZONOS")
        self._wait(f"http://127.0.0.1:{self.args.llm_port}/health", self.llm_proc, "llama-server", ok=lambda b: b"ok" in b)

    @staticmethod
    def _wait(url, proc, name, ok=lambda b: True, timeout=300):
        t0 = time.time()
        while time.time() - t0 < timeout:
            if proc is not None and proc.poll() is not None:
                raise RuntimeError(f"{name} salio con codigo {proc.returncode} (log en {OUT})")
            try:
                if ok(urllib.request.urlopen(url, timeout=2).read()):
                    return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"{name} no respondio en {timeout} s")

    def stop(self):
        if self.tts_proc:
            self.tts_proc.kill()
        if self.llm_proc:  # cmd /c Gemma.bat -> llama-server: hay que matar el arbol
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.llm_proc.pid)], capture_output=True)


class Zonos:
    def __init__(self, port, voice, loudness):
        self.url = f"http://127.0.0.1:{port}"
        self.headers = {"Content-Type": "application/json", "X-TTS-Session-ID": "voice-agent"}
        if Path(voice).suffix.lower() in (".wav", ".mp3", ".flac"):
            body = {"label": Path(voice).stem, "speaker_audio_name": Path(voice).name,
                    "speaker_audio_base64": base64.b64encode(Path(voice).read_bytes()).decode()}
            self.speaker_id = self._json("/v2/speakers", body)["id"]
        else:
            data = self._json("/v2/speakers")
            speakers = data.get("speakers", data) if isinstance(data, dict) else data
            match = [s for s in speakers if voice.lower() in ((s.get("label") or "") + (s.get("original_name") or "")).lower()]
            if not match:
                raise ValueError(f"No hay voz '{voice}' en ZONOS: {[s.get('label') for s in speakers]}")
            self.speaker_id = match[0]["id"]
        self.loudness = loudness

    def _json(self, path, body=None):
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body else None, headers=self.headers)
        return json.loads(urllib.request.urlopen(req, timeout=60).read())

    def stream(self, text, cancel):
        body = {"text": text, "stream": True, "seed": 0, "speaker_mode": "embedding", "speaker_embedding_id": self.speaker_id,
                "condition_values": {"loudness": self.loudness}}
        req = urllib.request.Request(self.url + "/v2/generate", data=json.dumps(body).encode(), headers=self.headers)
        rest = b""
        with urllib.request.urlopen(req, timeout=120) as resp:
            while not cancel.is_set():
                c = resp.read1(16384)
                if not c:
                    break
                c = rest + c
                n = len(c) // 4 * 4
                rest = c[n:]
                if n:
                    yield np.frombuffer(c[:n], dtype=np.float32).copy()


# ---------------------------------------------------------------- un turno de respuesta

SENT_END = re.compile(r"[.!?…;:](?=\s)|\n")


def clean_for_tts(s):
    s = re.sub(r"[*_#`>|]", "", s)
    s = re.sub(r"^\s*[-•]\s+", "", s, flags=re.M)
    return " ".join(s.split())


class Turn:
    """LLM en streaming -> frases -> TTS en streaming -> reproductor. Cancelable (interrupcion)."""

    def __init__(self, agent, user_text, metrics):
        self.a, self.user_text, self.m = agent, user_text, metrics
        self.cancel = threading.Event()
        self.sentences = queue.Queue()
        self.spoken = []             # (texto, muestra_inicio, muestra_fin) en el contador global del reproductor
        self.full_text = ""
        self.done = threading.Event()
        self.llm_thread = threading.Thread(target=self._llm, daemon=True)
        self.tts_thread = threading.Thread(target=self._tts, daemon=True)

    def start(self):
        self.a.player.first_play_cb = lambda: self.m.setdefault("t_play", time.perf_counter())
        self.llm_thread.start()
        self.tts_thread.start()

    def _llm(self):
        a = self.a
        body = {"model": "x", "stream": True, "messages": a.history + [{"role": "user", "content": self.user_text}],
                "max_tokens": 2048 if a.args.think else 512}
        if not a.args.think:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(f"http://127.0.0.1:{a.args.llm_port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        buf, first = "", True
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                for line in resp:
                    if self.cancel.is_set():
                        break  # cerrar la conexion hace que llama-server deje de generar
                    line = line.strip()
                    if not line.startswith(b"data:") or line == b"data: [DONE]":
                        continue
                    delta = json.loads(line[5:])["choices"][0].get("delta", {})
                    if delta.get("reasoning_content"):
                        self.m.setdefault("t_llm_first_reasoning", time.perf_counter())
                    piece = delta.get("content") or ""
                    if not piece:
                        continue
                    self.m.setdefault("t_llm_first_token", time.perf_counter())
                    buf += piece
                    self.full_text += piece
                    while True:
                        m = SENT_END.search(buf)
                        if not m and first and len(buf) >= 40 and "," in buf[20:]:
                            idx = buf.index(",", 20) + 1     # primera frase: tambien se corta en una coma
                        elif m and len(buf[:m.end()].strip()) >= 12:
                            idx = m.end()
                        else:
                            break
                        sent, buf = clean_for_tts(buf[:idx]), buf[idx:]
                        if sent:
                            if first:
                                self.m["t_first_sentence"] = time.perf_counter()
                                first = False
                            self.sentences.put(sent)
            if buf.strip() and not self.cancel.is_set():
                self.m.setdefault("t_first_sentence", time.perf_counter())
                self.sentences.put(clean_for_tts(buf))
        except Exception as e:
            log(f"error del LLM: {e}")
        finally:
            self.sentences.put(None)

    def _tts(self):
        a = self.a
        while True:
            sent = self.sentences.get()
            if sent is None or self.cancel.is_set():
                break
            start = a.player.queued
            try:
                for pcm in a.tts.stream(sent, self.cancel):
                    self.m.setdefault("t_tts_first_audio", time.perf_counter())
                    a.player.push(pcm)
            except Exception as e:
                log(f"error de TTS: {e}")
            self.spoken.append((sent, start, a.player.queued))
        self.done.set()

    def interrupt(self):
        """Cancela y devuelve lo que llego a sonar."""
        self.cancel.set()
        played = self.a.player.played
        self.a.player.clear()
        heard = []
        for text, s, e in self.spoken:
            if e <= played:
                heard.append(text)
            elif s < played:
                words = text.split()
                heard.append(" ".join(words[: max(1, int(len(words) * (played - s) / max(1, e - s)))]) + "…")
        return " ".join(heard)

    def finished(self):
        return self.done.is_set() and not self.a.player.busy()


# ---------------------------------------------------------------- agente

class Agent:
    def __init__(self, args):
        self.args = args
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.turn = None
        self.pending_prefix = ""     # texto del turno anterior cuando el usuario solo hizo una pausa
        self.barge = None            # posible interrupcion pendiente de confirmar por Whisper
        self.metrics_file = open(OUT / "turns.jsonl", "a", encoding="utf-8")
        self.ignored_file = open(OUT / "ignored.jsonl", "a", encoding="utf-8")   # lo descartado como ruido

    def setup(self):
        add_nvidia_dll_dirs()
        from faster_whisper import WhisperModel
        log("cargando Whisper large-v3-turbo int8...")
        self.stt = WhisperModel("large-v3-turbo", device="cuda", compute_type="int8")
        # Calentamiento con voz real: con silencio Whisper apenas decodifica y la primera frase real tardaba 2.2 s.
        warm = VOICE / "samples" / "stt" / "stt_01.wav"
        self.stt.transcribe(str(warm) if warm.exists() else np.zeros(SR_IN, np.float32), language="es")
        self.vad = SileroVAD()
        self.player = Player(self.args.output_device, enabled=not self.args.no_play)
        self.tts = Zonos(self.args.tts_port, self.args.voice, self.args.loudness)
        for _ in self.tts.stream("Hola.", threading.Event()):
            pass
        log(f"listo. Salida con latencia de {self.player.latency * 1000:.0f} ms (estimada por el driver). Habla cuando quieras; Ctrl+C para salir.")

    def transcribe(self, audio):
        """Devuelve (texto, motivo_descarte). Descarta segmentos de probable no-voz y alucinaciones tipicas."""
        segs, _ = self.stt.transcribe(audio, language="es", beam_size=5, vad_filter=False,
                                      initial_prompt=self.args.whisper_prompt)
        kept, dropped = [], []
        for s in segs:
            # Umbrales de Whisper: no_speech_prob > 0.6 con avg_logprob < -1 = silencio/ruido; compresion > 2.4 = bucle.
            if (s.no_speech_prob > 0.6 and s.avg_logprob < -1.0) or s.compression_ratio > 2.4:
                dropped.append(f"{s.text.strip()} (no_speech {s.no_speech_prob:.2f}, logprob {s.avg_logprob:.2f})")
            else:
                kept.append(s.text.strip())
        text = " ".join(kept).strip()
        norm = " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())
        if norm and HALLUCINATIONS.fullmatch(norm):
            return "", f"alucinación típica: \"{text}\""
        if not text:
            return "", ("segmentos de no-voz: " + "; ".join(dropped)) if dropped else "sin texto"
        return text, None

    def speaking(self):
        return self.turn is not None and not self.turn.finished()

    def on_utterance(self, audio, t_speech_end):
        m = {"t_speech_end": t_speech_end, "audio_s": round(len(audio) / SR_IN, 2), "think": self.args.think}
        if self.args.save_audio:  # para revisar falsos disparos del VAD (se queda en disco local)
            d = OUT / "utterances"
            d.mkdir(exist_ok=True)
            m["wav"] = str(d / f"{dt.datetime.now():%Y%m%d-%H%M%S-%f}.wav")
            with wave.open(m["wav"], "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(SR_IN)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
        t0 = time.perf_counter()
        text, why = self.transcribe(audio)
        m["t_stt_done"] = time.perf_counter()
        m["stt_s"] = round(m["t_stt_done"] - t0, 3)
        if not text or len(text) < 2:
            log(f"(ignorado: {why or 'texto vacío'})" + (" - la respuesta continúa" if self.barge else ""))
            self.ignored_file.write(json.dumps({"date": dt.datetime.now().isoformat(timespec="seconds"),
                                                "audio_s": m["audio_s"], "reason": why, "during_reply": bool(self.barge),
                                                "wav": m.get("wav")},
                                               ensure_ascii=False) + "\n")
            self.ignored_file.flush()
            self.cancel_barge()
            return
        self.confirm_barge()
        if self.pending_prefix:
            text = f"{self.pending_prefix} {text}"
            self.pending_prefix = ""
            m["merged"] = True
        log(f"tú: {text}")
        m["user"] = text
        self.finish_turn()
        self.turn = Turn(self, text, m)
        self.turn.start()

    def confirm_barge(self):
        """Whisper confirmo que hablaste durante la respuesta: cortarla (o unir el texto si solo fue una pausa)."""
        if not self.barge or self.turn is None:
            self.barge = None
            return
        heard = self.turn.interrupt()
        since_end = self.barge["since_end"]
        self.barge = None
        if since_end <= self.args.merge_window_s:
            log(f"(continúas tras {since_end:.1f} s de pausa: se descarta la respuesta y se une el texto)")
            self.finish_turn(interrupted_text=heard, continuation=True)
        else:
            log(f"(interrumpido; llegó a sonar: \"{heard}\")")
            self.finish_turn(interrupted_text=heard)

    def cancel_barge(self):
        """Era ruido: la respuesta sigue donde se pauso."""
        if self.barge:
            self.player.resume()
            self.barge = None

    def finish_turn(self, interrupted_text=None, continuation=False):
        """Cierra el turno anterior: guarda en el historial lo que se dijo (o se llego a oir) y las metricas.
        continuation=True: el usuario solo hizo una pausa; el turno no entra en el historial y su texto se une al siguiente."""
        t = self.turn
        if t is None:
            return
        said = interrupted_text if interrupted_text is not None else t.full_text.strip()
        if continuation:
            self.pending_prefix = t.user_text
        else:
            self.history += [{"role": "user", "content": t.user_text}, {"role": "assistant", "content": said or "…"}]
            self.history = self.history[:1] + self.history[1:][-20:]
        m = t.m
        base = m["t_speech_end"]
        rel = {k[2:] + "_ms": round((v - base) * 1000) for k, v in m.items() if k.startswith("t_") and k != "t_speech_end"}
        if "t_play" in m:
            rel["play_plus_device_ms"] = round((m["t_play"] - base + self.player.latency) * 1000)
        rec = {"date": dt.datetime.now().isoformat(timespec="seconds"), "user": m.get("user"), "assistant": said, "wav": m.get("wav"),
               "interrupted": interrupted_text is not None, "continuation": continuation, "merged": m.get("merged", False),
               "think": m["think"], "audio_s": m["audio_s"], "stt_s": m["stt_s"], **rel}
        self.metrics_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.metrics_file.flush()
        self.turn = None

    def report_turn(self, t):
        m, base = t.m, t.m["t_speech_end"]
        f = lambda k: f"{(m[k] - base) * 1000:5.0f}" if k in m else "    -"
        log(f"asistente: {t.full_text.strip()}")
        log(f"latencia desde que dejaste de hablar (ms): STT {f('t_stt_done')} | LLM 1er token {f('t_llm_first_token')} | "
            f"1a frase {f('t_first_sentence')} | 1er audio TTS {f('t_tts_first_audio')} | suena {f('t_play')} "
            f"(+{self.player.latency * 1000:.0f} del dispositivo)")

    # ---- bucle principal: VAD sobre el microfono (o archivos en --simulate)

    def run(self, chunks):
        a = self.args
        start_n = max(1, a.start_ms // 32)
        end_n = max(1, a.silence_ms // 32)
        barge_n = max(1, a.barge_ms // 32)
        preroll = collections.deque(maxlen=max(1, a.preroll_ms // 32))
        speech, voiced, silent, in_speech = [], 0, 0, False
        for chunk in chunks:
            p = self.vad(chunk)
            if self.turn is not None and self.turn.finished() and not self.turn.cancel.is_set() and "reported" not in self.turn.m:
                self.turn.m["reported"] = True
                self.report_turn(self.turn)
            if not in_speech:
                preroll.append(chunk)
                busy = self.speaking()
                thr, need = (a.barge_threshold, barge_n) if busy else (a.threshold, start_n)
                voiced = voiced + 1 if p >= thr else 0
                if voiced >= need:
                    if busy:
                        if a.no_barge_in:
                            voiced = 0
                            continue
                        # Posible interrupcion: pausar y esperar a que Whisper confirme que hablaste (confirm_barge)
                        # o que era ruido (cancel_barge, la respuesta continua).
                        self.player.pause()
                        self.barge = {"since_end": time.perf_counter() - self.turn.m["t_speech_end"]}
                    in_speech, speech, silent = True, list(preroll), 0
            else:
                speech.append(chunk)
                silent = silent + 1 if p < a.neg_threshold else 0
                if silent >= end_n or len(speech) * CHUNK / SR_IN > a.max_utterance_s:
                    t_end = time.perf_counter() - silent * CHUNK / SR_IN   # fin real del habla, antes del silencio
                    audio = np.concatenate(speech[: len(speech) - silent] if silent < len(speech) else speech)
                    in_speech, voiced, silent = False, 0, 0
                    preroll.clear()
                    if len(audio) / SR_IN >= a.min_utterance_s:
                        self.on_utterance(audio, t_end)
                    else:
                        self.cancel_barge()
        # fin de --simulate: esperar a que termine la ultima respuesta
        while self.turn is not None and not self.turn.finished():
            time.sleep(0.05)
        if self.turn is not None and "reported" not in self.turn.m:
            self.report_turn(self.turn)
        self.finish_turn()


def add_nvidia_dll_dirs():
    if os.name != "nt":
        return
    import glob
    for d in glob.glob(os.path.join(sys.prefix, "Lib", "site-packages", "nvidia", "*", "bin")):
        os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


def find_device(name, kind):
    """Primer dispositivo MME cuyo nombre contiene `name` (MME acepta 16 kHz / 44.1 kHz y remuestrea)."""
    if name is None:
        return None
    import sounddevice as sd
    if name.isdigit():
        return int(name)
    mme = [i for i, h in enumerate(sd.query_hostapis()) if "MME" in h["name"]]
    for i, d in enumerate(sd.query_devices()):
        if name.lower() in d["name"].lower() and d["hostapi"] in mme and d[f"max_{kind}_channels"] > 0:
            return i
    raise ValueError(f"No encuentro el dispositivo de {kind} '{name}'")


def mic_chunks(device):
    import sounddevice as sd
    q = queue.Queue()
    stream = sd.InputStream(samplerate=SR_IN, channels=1, dtype="float32", blocksize=CHUNK, device=device,
                            callback=lambda indata, frames, t, status: q.put(indata[:, 0].copy()))
    with stream:
        while True:
            yield q.get()


def file_chunks(paths, gap_s=2.5):
    """Simula el microfono con archivos WAV (a tiempo real), con silencio entre uno y otro."""
    for p in paths:
        with wave.open(str(p)) as w:
            sr, n, ch = w.getframerate(), w.getnframes(), w.getnchannels()
            a = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
        if ch > 1:
            a = a.reshape(-1, ch).mean(1)
        if sr != SR_IN:
            a = np.interp(np.arange(0, len(a), sr / SR_IN), np.arange(len(a)), a).astype(np.float32)
        a = np.concatenate([np.zeros(int(0.5 * SR_IN), np.float32), a, np.zeros(int(gap_s * SR_IN), np.float32)])
        log(f"(simulando {Path(p).name})")
        for i in range(0, len(a) - CHUNK + 1, CHUNK):
            time.sleep(CHUNK / SR_IN)
            yield a[i:i + CHUNK]
        yield from silence_until_idle()


AGENT = None


def silence_until_idle():
    """En --simulate, mantener silencio mientras el asistente responde (para no pisarlo con el siguiente audio)."""
    while AGENT is not None and AGENT.speaking():
        time.sleep(CHUNK / SR_IN)
        yield np.zeros(CHUNK, np.float32)


def main():
    global AGENT
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-device", default="Yeti", help="nombre (o indice) del microfono; por defecto Yeti")
    ap.add_argument("--output-device", default="HAYLOU", help="nombre (o indice) de la salida; por defecto HAYLOU")
    ap.add_argument("--voice", default="Rodrigo", help="voz de ZONOS (Rodrigo, Ximena) o ruta a un WAV para clonar")
    ap.add_argument("--loudness", type=float, default=-18.0, help="sonoridad del TTS en LUFS")
    ap.add_argument("--think", action="store_true", help="razonamiento de Gemma activado")
    ap.add_argument("--threshold", type=float, default=0.5, help="VAD: probabilidad para empezar a hablar")
    ap.add_argument("--neg-threshold", type=float, default=0.35, help="VAD: por debajo cuenta como silencio")
    ap.add_argument("--start-ms", type=int, default=96, help="VAD: habla seguida para empezar un turno")
    ap.add_argument("--silence-ms", type=int, default=500, help="VAD: silencio para dar el turno por terminado")
    ap.add_argument("--preroll-ms", type=int, default=320, help="audio previo al inicio que se incluye")
    ap.add_argument("--barge-threshold", type=float, default=0.6, help="VAD mientras habla el asistente")
    ap.add_argument("--barge-ms", type=int, default=250, help="habla seguida para interrumpir")
    ap.add_argument("--no-barge-in", action="store_true", help="no permitir interrupciones")
    ap.add_argument("--merge-window-s", type=float, default=3.0,
                    help="si vuelves a hablar antes de estos segundos desde que terminaste, se une al turno anterior")
    ap.add_argument("--whisper-prompt", default=None,
                    help="initial_prompt de Whisper (vocabulario). Desactivado por defecto: con audio corto o ruido lo repetia")
    ap.add_argument("--min-utterance-s", type=float, default=0.3)
    ap.add_argument("--max-utterance-s", type=float, default=30.0)
    ap.add_argument("--llm-port", type=int, default=8080)
    ap.add_argument("--tts-port", type=int, default=1919)
    ap.add_argument("--no-start-llm", action="store_true", help="no arrancar Gemma (ya esta corriendo en --llm-port)")
    ap.add_argument("--simulate", nargs="+", help="WAV que sustituyen al microfono (para medir)")
    ap.add_argument("--no-play", action="store_true", help="no reproducir (con --simulate)")
    ap.add_argument("--save-audio", action="store_true", help="guardar cada intervencion en voice/outputs/agent/utterances/")
    args = ap.parse_args()

    args.input_device = None if args.simulate else find_device(args.input_device, "input")
    args.output_device = None if args.no_play else find_device(args.output_device, "output")

    servers = Servers(args)
    try:
        log("arrancando Gemma-4-12B --VOICE y ZONOS3-Mini...")
        servers.start()
        AGENT = Agent(args)
        AGENT.setup()
        chunks = file_chunks(args.simulate) if args.simulate else mic_chunks(args.input_device)
        AGENT.run(chunks)
    except KeyboardInterrupt:
        pass
    finally:
        if AGENT is not None and AGENT.turn is not None:  # guardar el ultimo turno (Ctrl+C a mitad de respuesta)
            try:
                AGENT.finish_turn(interrupted_text=AGENT.turn.full_text.strip() if not AGENT.turn.finished() else None)
            except Exception as e:
                log(f"no se pudo guardar el ultimo turno: {e}")
        servers.stop()
        log("servidores cerrados")


if __name__ == "__main__":
    main()
