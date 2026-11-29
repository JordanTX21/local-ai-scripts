"""Utilidades compartidas por las pruebas del lab."""
import collections
import re


def message(data: dict):
    """(reasoning, content, finish_reason) de una respuesta de /v1/chat/completions."""
    choice = data["choices"][0]
    m = choice.get("message", {})
    return m.get("reasoning_content") or "", m.get("content") or "", choice.get("finish_reason")


def max_ngram_repeats(text: str, n: int = 12) -> int:
    """Veces que se repite la secuencia de n palabras mas frecuente (deteccion de bucles)."""
    w = text.split()
    if len(w) <= n:
        return 0
    return collections.Counter(" ".join(w[i:i + n]) for i in range(len(w) - n)).most_common(1)[0][1]


def gen_metrics(data: dict, seconds: float) -> dict:
    t = data.get("timings", {})
    reasoning, content, finish = message(data)
    return {
        "seconds": seconds,
        "finish": finish,
        "gen_tokens": t.get("predicted_n"),
        "tok_s": t.get("predicted_per_second"),
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "max_12gram_repeats": max_ngram_repeats(reasoning + "\n" + content),
    }


def extract_python(content: str) -> str:
    """El bloque de codigo python mas largo de la respuesta (tolera bloques sin cerrar)."""
    parts = re.split(r"```(?:python|py)?[ \t]*\n", content)
    if len(parts) < 2:
        return ""
    return max((p.split("```")[0] for p in parts[1:]), key=len)
