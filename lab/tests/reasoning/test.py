"""reasoning: tres problemas con respuesta verificable.

1) n^2+n+1 divisible por 7, 1<=n<=1000  -> 286
2) tres dados suman 10                  -> 1/8
3) cruce de trenes                      -> 11:00, a 160 km de A

Solo se corrige el ultimo tercio de la respuesta (el resumen final), para no
premiar valores intermedios que el modelo descarto. Tambien detecta bucles.
"""
import re
from pathlib import Path

from _common import gen_metrics, message


def run(lab):
    prompt = (Path(lab.testdir) / "prompt.txt").read_text(encoding="utf-8")
    data, secs = lab.chat({"messages": [{"role": "user", "content": prompt}], "max_tokens": 32000})
    lab.save("response.json", data)
    _, content, finish = message(data)
    tail = content[-max(1200, len(content) // 3):]
    checks = {
        "286": bool(re.search(r"\b286\b", tail)),
        "1/8": bool(re.search(r"1\s*/\s*8|\\[dt]?frac\s*(?:\{\s*1\s*\}\s*\{\s*8\s*\}|18(?!\d))|0[.,]125|12[.,]5\s*%", tail)),
        "11:00 y 160 km": bool(re.search(r"11\s*(?:[:h]|\{:\})\s*00", tail)) and bool(re.search(r"\b160\b", tail)),
    }
    ok_count = sum(checks.values())
    metrics = gen_metrics(data, secs)
    metrics["checks"] = checks
    return {"ok": ok_count == 3 and finish == "stop", "score": f"{ok_count}/3", "metrics": metrics}
