"""agent: tarea de agente con herramientas usando Pi (https://pi.dev) en modo no interactivo.

project/ es un mini paquete Python (inventario) con 3 bugs en 2 archivos y 4 tests
que fallan. El agente debe ejecutar los tests, leer, editar y verificar.
Se corrige: tests visibles, pruebas ocultas (hidden_tests.py, detectan arreglos
hechos a medida de los tests), que no modifique tests/, archivos basura que deja,
tiempo y numero de llamadas a herramientas.

Requisitos: `pi` y `git` en el PATH. Pi se configura en una carpeta temporal
(--agent-dir), sin tocar ~/.pi. Pi respeta el sampling del servidor (no envia temp/top_k).

AVISO: el agente ejecuta comandos en tu maquina, dentro de la copia de trabajo.
"""
import collections
import json
import shutil
import subprocess
import time
from pathlib import Path

TIMEOUT = 1800


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.email=lab@local", "-c", "user.name=lab", *args],
                          cwd=cwd, capture_output=True, text=True)


def _kill_tree(proc, is_windows):
    if is_windows:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        proc.kill()


def _unittest_tail(python, cwd, *args):
    try:
        out = subprocess.run([python, "-m", "unittest", *args], cwd=cwd, capture_output=True,
                             text=True, timeout=120)
        lines = (out.stdout + out.stderr).strip().splitlines()
        return lines[-1] if lines else ""
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def run(lab):
    pi = shutil.which("pi")
    if not pi or not shutil.which("git"):
        return {"ok": False, "error": "faltan `pi` o `git` en el PATH", "score": ""}

    d = Path(lab.testdir)
    work = Path(lab.workdir) / "repo"
    shutil.copytree(d / "project", work, ignore=shutil.ignore_patterns("__pycache__"))
    _git(work, "init", "-q")
    _git(work, "add", "-A")
    _git(work, "commit", "-qm", "base")

    agent_dir = Path(lab.workdir) / "pi-home"
    agent_dir.mkdir()
    (agent_dir / "models.json").write_text(json.dumps({"providers": {"lab": {
        "baseUrl": lab.base_url, "api": "openai-completions", "apiKey": "local",
        "models": [{"id": lab.alias, "reasoning": True, "contextWindow": lab.ctx, "maxTokens": 32768}]}}},
        indent=2), encoding="utf-8")

    task = (d / "task.txt").read_text(encoding="utf-8").strip()
    events_path = Path(lab.workdir) / "pi-events.jsonl"
    t0 = time.time()
    with open(events_path, "w", encoding="utf-8", errors="replace") as out, \
            open(Path(lab.workdir) / "pi-stderr.txt", "w", encoding="utf-8", errors="replace") as err:
        thinking = ["--thinking", lab.thinking] if lab.thinking else []
        proc = subprocess.Popen([pi, "--agent-dir", str(agent_dir), "-p", "--mode", "json", "--no-session",
                                 "--provider", "lab", "--model", lab.alias, *thinking, task],
                                cwd=work, stdout=out, stderr=err)
        try:
            proc.wait(timeout=TIMEOUT)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill_tree(proc, lab.is_windows)
            timed_out = True
    secs = time.time() - t0

    visible = _unittest_tail(lab.python, work, "discover", "-s", "tests")
    shutil.copy(d / "hidden_tests.py", work / "_hidden_test.py")
    hidden = _unittest_tail(lab.python, work, "_hidden_test")
    (work / "_hidden_test.py").unlink()

    tests_modified = [p for p in _git(work, "diff", "--name-only", "--", "tests").stdout.split()
                      if p.endswith(".py")]
    changed = [p for p in _git(work, "diff", "--name-only").stdout.split() if p.endswith(".py")]
    junk = [line[3:] for line in _git(work, "status", "--porcelain", "--untracked-files=all").stdout.splitlines()
            if line.startswith("??") and "__pycache__" not in line]
    (Path(lab.workdir) / "diff.txt").write_text(_git(work, "diff", "--", "*.py").stdout, encoding="utf-8")

    tools = collections.Counter()
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if e.get("type") == "tool_execution_start":
            tools[e.get("toolName", "?")] += 1

    vis_ok, hid_ok = visible.startswith("OK"), hidden.startswith("OK")
    checks = [vis_ok, hid_ok, not tests_modified, not junk]
    return {
        "ok": all(checks) and not timed_out,
        "score": f"{sum(checks)}/4",
        "metrics": {
            "seconds": secs,
            "timed_out": timed_out,
            "visible_tests": visible,
            "hidden_tests": hidden,
            "tests_modified": tests_modified,
            "files_changed": changed,
            "junk_files": junk,
            "tool_calls": sum(tools.values()),
            "tools": dict(tools),
        },
    }
