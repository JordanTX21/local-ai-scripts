"""vision: imagen sintetica con contenido conocido (image.png, generada desde image.html).

Respuestas esperadas: factura 4827, total 302.65 (2x45.50 + 1x189.90 + 3x7.25),
4 circulos rojos, 3 cuadrados azules, 2 triangulos verdes, mes maximo Abr, minimo Mar.
Se corrige el ultimo JSON de la respuesta (7 datos). Con el perfil agente la vision
corre en CPU; con fast, en GPU: compara "seconds_to_first_token" entre perfiles.

Para regenerar la imagen tras editar image.html (Chrome headless):
  chrome --headless=new --hide-scrollbars --window-size=900,640 --screenshot=image.png image.html
"""
import base64
import json
import re
from pathlib import Path

from _common import gen_metrics, message

EXPECTED = {"factura": "4827", "total": 302.65, "circulos_rojos": 4, "cuadrados_azules": 3,
            "triangulos_verdes": 2, "mes_max": "abr", "mes_min": "mar"}


def _grade(js: dict) -> dict:
    res = {"factura": re.sub(r"\D", "", str(js.get("factura", ""))) == EXPECTED["factura"]}
    try:
        res["total"] = abs(float(str(js.get("total")).replace(",", ".")) - EXPECTED["total"]) < 0.01
    except (TypeError, ValueError):
        res["total"] = False
    for k in ("circulos_rojos", "cuadrados_azules", "triangulos_verdes"):
        try:
            res[k] = int(js.get(k)) == EXPECTED[k]
        except (TypeError, ValueError):
            res[k] = False
    for k in ("mes_max", "mes_min"):
        res[k] = str(js.get(k, "")).strip().lower()[:3] == EXPECTED[k]
    return res


def run(lab):
    d = Path(lab.testdir)
    b64 = base64.b64encode((d / "image.png").read_bytes()).decode()
    prompt = (d / "prompt.txt").read_text(encoding="utf-8")
    payload = {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
        {"type": "text", "text": prompt}]}], "max_tokens": 16000}
    data, secs = lab.chat(payload)
    lab.save("response.json", data)
    _, content, _ = message(data)
    metrics = gen_metrics(data, secs)
    t = data.get("timings", {})
    metrics["prompt_tokens"] = t.get("prompt_n")
    metrics["seconds_to_first_token"] = secs - (t.get("predicted_ms", 0) / 1000)

    js = None
    for m in reversed(list(re.finditer(r'\{[^{}]*"factura"[^{}]*\}', content))):
        try:
            js = json.loads(m.group(0))
            break
        except json.JSONDecodeError:
            continue
    if js is None:
        metrics["problem"] = "no hay JSON valido en la respuesta"
        return {"ok": False, "score": "0/7", "metrics": metrics}
    res = _grade(js)
    metrics["answer"] = js
    metrics["wrong"] = [k for k, v in res.items() if not v]
    n = sum(res.values())
    return {"ok": n == 7, "score": f"{n}/7", "metrics": metrics}
