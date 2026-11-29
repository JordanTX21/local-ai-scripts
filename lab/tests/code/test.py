"""code: evaluador de expresiones aritmeticas sin eval + 44 pruebas ocultas.

El modelo debe escribir evaluate(expr) con un parser de descenso recursivo
(precedencia, ^ asociativo por la derecha, -2^2 = -4, unarios repetidos, errores).
Se extrae el bloque de codigo, se comprueba que compila y se ejecuta contra
hidden_tests.py en un subproceso con limite de tiempo.

AVISO: ejecuta codigo generado por el modelo en tu maquina (en un subproceso, sin aislamiento).
"""
import re
import subprocess
from pathlib import Path

from _common import extract_python, gen_metrics, message

TOTAL_HIDDEN = 44


def run(lab):
    prompt = (Path(lab.testdir) / "prompt.txt").read_text(encoding="utf-8")
    data, secs = lab.chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": 32000})
    lab.save("response.json", data)
    _, content, finish = message(data)
    metrics = gen_metrics(data, secs)
    code = extract_python(content)
    if not code.strip():
        metrics["problem"] = "sin bloque de codigo" + (" (agoto los tokens)" if finish == "length" else "")
        return {"ok": False, "score": f"0/{TOTAL_HIDDEN}", "metrics": metrics}

    module = lab.save("generated.py", code)
    try:
        compile(code, str(module), "exec")
    except SyntaxError as e:
        metrics["problem"] = f"SyntaxError linea {e.lineno}: {(e.text or '').strip()[:80]}"
        return {"ok": False, "score": f"0/{TOTAL_HIDDEN}", "metrics": metrics}
    if re.search(r"\beval\(|\bexec\(|import ast", code):
        metrics["warning"] = "usa eval/exec/ast"

    hidden = Path(lab.testdir) / "hidden_tests.py"
    try:
        out = subprocess.run([lab.python, "-I", str(hidden), str(module)], capture_output=True,
                             text=True, timeout=60, cwd=lab.workdir)
        text = out.stdout + out.stderr
    except subprocess.TimeoutExpired:
        text = "TIMEOUT"
    lab.save("hidden_tests.txt", text)
    m = re.search(r"OCULTAS: (\d+)/(\d+)", text)
    passed = int(m.group(1)) if m else 0
    metrics["hidden_output_tail"] = text.strip().splitlines()[-1] if text.strip() else ""

    try:
        own = subprocess.run([lab.python, "-I", str(module)], capture_output=True, text=True,
                             timeout=60, cwd=lab.workdir)
        metrics["own_tests"] = (own.stdout + own.stderr).strip().splitlines()[-1] if (own.stdout + own.stderr).strip() else ""
    except subprocess.TimeoutExpired:
        metrics["own_tests"] = "TIMEOUT"
    # 41/44 cuenta como OK: los 3 casos de "menos unario dentro del exponente" (2^-1) son ambiguos en el enunciado
    return {"ok": passed >= TOTAL_HIDDEN - 3, "score": f"{passed}/{TOTAL_HIDDEN}", "metrics": metrics}
