#!/usr/bin/env python3
"""Lab de pruebas para los modelos locales de llama-server.

Levanta cada modelo con su script (llm/windows/*.bat o llm/linux/*.sh), ejecuta las
pruebas de lab/tests/, las corrige automaticamente y guarda un JSON por
ejecucion en lab/results/.

Uso:
  python lab/run.py                                   # todos los modelos, todas las pruebas, perfil agente
  python lab/run.py -m Gemma-4-12B -t reasoning,code
  python lab/run.py -m Gemma-4-12B,Bonsai-2.5-27B -p both
  python lab/run.py --list                            # modelos y pruebas disponibles
  python lab/run.py --report                          # tabla con el ultimo resultado de cada modelo y prueba

Solo usa la biblioteca estandar de Python (3.9+).
"""
import argparse
import datetime as dt
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

LAB = Path(__file__).resolve().parent
SCRIPTS = LAB.parent
TESTS_DIR = LAB / "tests"
RESULTS = LAB / "results"
WORK = RESULTS / "work"
IS_WINDOWS = platform.system() == "Windows"
DEFAULT_TESTS = ["bench", "reasoning", "code", "vision", "agent"]


# --------------------------------------------------------------------------- servidor
class Server:
    """Arranca el script de un modelo y lo detiene (con todo su arbol de procesos)."""

    def __init__(self, model: dict, fast: bool, port: int, log_path: Path):
        self.model, self.fast, self.port, self.log_path = model, fast, port, log_path
        self.proc = None
        self.log = None

    def start(self, timeout: int = 300) -> None:
        if IS_WINDOWS:
            script = SCRIPTS / "llm" / "windows" / (self.model["script"].replace("/", "\\") + ".bat")
            cmd = ["cmd", "/c", str(script), f"--PORT={self.port}"] + (["--FAST"] if self.fast else [])
            kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        else:
            script = SCRIPTS / "llm" / "linux" / (self.model["script"] + ".sh")
            cmd = ["bash", str(script), f"--PORT={self.port}"] + (["--FAST"] if self.fast else [])
            kwargs = {"start_new_session": True}
        if not script.exists():
            raise FileNotFoundError(f"no existe el script {script}")
        self.log = open(self.log_path, "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(cmd, cwd=SCRIPTS, stdout=self.log, stderr=subprocess.STDOUT, **kwargs)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"el servidor termino al arrancar (ver {self.log_path})")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3) as r:
                    if b"ok" in r.read():
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(1)
        raise TimeoutError(f"el servidor no respondio en {timeout}s (ver {self.log_path})")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            if IS_WINDOWS:
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                try:
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        if self.log:
            self.log.close()
        time.sleep(3)  # dar tiempo a que se libere la VRAM antes del siguiente modelo


# --------------------------------------------------------------------------- contexto de prueba
class Lab:
    """Lo que recibe cada prueba en run(lab)."""

    def __init__(self, name, model, profile, port, workdir, testdir, server_log):
        self.model_name = name
        self.model = model
        self.profile = profile                      # "agent" o "fast"
        self.fast = profile == "fast"
        self.alias = model["alias"] + ("-fast" if self.fast else "")
        self.ctx = model["ctx_fast"] if self.fast else model["ctx_agent"]
        self.thinking = model.get("thinking")        # nivel de razonamiento de Pi (opcional)
        self.port = port
        self.base_url = f"http://127.0.0.1:{port}/v1"
        self.workdir = workdir                      # carpeta de trabajo propia de esta prueba
        self.testdir = testdir                      # carpeta de la prueba (assets)
        self.server_log = server_log
        self.python = sys.executable
        self.is_windows = IS_WINDOWS

    def chat(self, payload: dict, timeout: int = 1800):
        """POST /v1/chat/completions. Devuelve (respuesta_dict, segundos)."""
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data, time.time() - t0

    def save(self, name: str, content) -> Path:
        """Guarda un artefacto (respuesta cruda, codigo generado...) en la carpeta de trabajo."""
        p = self.workdir / name
        if isinstance(content, (dict, list)):
            p.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            p.write_text(str(content), encoding="utf-8")
        return p


def load_test(name: str):
    if str(TESTS_DIR) not in sys.path:
        sys.path.insert(0, str(TESTS_DIR))  # para "from _common import ..."
    path = TESTS_DIR / name / "test.py"
    spec = importlib.util.spec_from_file_location(f"labtest_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def available_tests():
    return sorted(p.name for p in TESTS_DIR.iterdir() if (p / "test.py").exists())


# --------------------------------------------------------------------------- informe
def report() -> None:
    latest = {}
    for f in sorted(RESULTS.glob("*.json")):
        try:
            run = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        for r in run.get("results", []):
            latest[(run["model"], run["profile"], r["test"])] = (run["started"], r)
    if not latest:
        print("No hay resultados todavia. Ejecuta: python lab/run.py")
        return
    print("| Modelo | Perfil | Prueba | Resultado | Puntuacion | Tiempo | Fecha |")
    print("|---|---|---|---|---|---|---|")
    for (model, profile, test), (when, r) in sorted(latest.items()):
        mark = "OK" if r.get("ok") else ("ERROR" if r.get("error") else "FALLO")
        secs = r.get("metrics", {}).get("seconds")
        print(f"| {model} | {profile} | {test} | {mark} | {r.get('score', '')} | "
              f"{'' if secs is None else f'{secs:.0f} s'} | {when[:16]} |")


# --------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="Lab de pruebas de modelos locales")
    ap.add_argument("-m", "--models", help="modelos separados por coma (por defecto todos)")
    ap.add_argument("-t", "--tests", help=f"pruebas separadas por coma (por defecto {','.join(DEFAULT_TESTS)})")
    ap.add_argument("-p", "--profile", choices=["agent", "fast", "both"], default="agent")
    ap.add_argument("--port", type=int, default=8091, help="puerto del servidor de pruebas (por defecto 8091)")
    ap.add_argument("--list", action="store_true", help="lista modelos y pruebas")
    ap.add_argument("--report", action="store_true", help="muestra el ultimo resultado de cada modelo y prueba")
    args = ap.parse_args()

    registry = json.loads((LAB / "models.json").read_text(encoding="utf-8"))["models"]
    if args.list:
        print("Modelos:", ", ".join(registry))
        print("Pruebas:", ", ".join(available_tests()))
        return 0
    if args.report:
        report()
        return 0

    models = args.models.split(",") if args.models else list(registry)
    tests = args.tests.split(",") if args.tests else DEFAULT_TESTS
    profiles = ["agent", "fast"] if args.profile == "both" else [args.profile]
    unknown = [m for m in models if m not in registry] + [t for t in tests if t not in available_tests()]
    if unknown:
        print("Desconocido:", ", ".join(unknown), "- usa --list")
        return 2

    RESULTS.mkdir(exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    summary = []
    for name in models:
        for profile in profiles:
            started = dt.datetime.now()
            stamp = started.strftime("%Y%m%d-%H%M%S")
            run_dir = WORK / f"{stamp}_{name}_{profile}"
            run_dir.mkdir(parents=True)
            server_log = run_dir / "server.log"
            print(f"\n=== {name} [{profile}] ===")
            server = Server(registry[name], profile == "fast", args.port, server_log)
            results = []
            try:
                server.start()
                for test in tests:
                    workdir = run_dir / test
                    workdir.mkdir()
                    lab = Lab(name, registry[name], profile, args.port, workdir, TESTS_DIR / test, server_log)
                    print(f"  - {test} ...", end="", flush=True)
                    try:
                        r = load_test(test).run(lab)
                    except Exception as e:  # una prueba rota no debe tumbar las demas
                        r = {"ok": False, "error": f"{type(e).__name__}: {e}",
                             "traceback": traceback.format_exc()}
                    r["test"] = test
                    results.append(r)
                    mark = "OK" if r.get("ok") else ("ERROR" if r.get("error") else "FALLO")
                    secs = r.get("metrics", {}).get("seconds")
                    print(f" {mark} {r.get('score', '')}" + (f" ({secs:.0f} s)" if secs else "")
                          + (f" - {r['error']}" if r.get("error") else ""))
            except Exception as e:
                print(f"  ERROR al arrancar el servidor: {e}")
                results.append({"test": "server", "ok": False, "error": str(e)})
            finally:
                server.stop()
            out = {"model": name, "profile": profile, "started": started.isoformat(timespec="seconds"),
                   "host": platform.node(), "results": results}
            out_path = RESULTS / f"{stamp}_{name}_{profile}.json"
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            summary.append((name, profile, results))
            print(f"  resultados: {out_path.relative_to(SCRIPTS)}")

    print("\nResumen:")
    for name, profile, results in summary:
        cells = [f"{r['test']}={'OK' if r.get('ok') else 'X'}{(' ' + r['score']) if r.get('score') else ''}"
                 for r in results]
        print(f"  {name} [{profile}]: " + ", ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
