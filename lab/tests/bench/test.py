"""bench: velocidad de generacion, VRAM y desbordamiento a memoria compartida.

Envia un prompt corto (~1500 tokens de respuesta) y mide tok/s, MTP y la VRAM.
En Windows tambien mide la memoria compartida del adaptador NVIDIA: si supera
SPILL_MIB, el modelo no cabe en la VRAM dedicada y el driver esta usando RAM
(la velocidad cae casi a la mitad). La referencia normal es ~200-650 MiB.
"""
import subprocess

SPILL_MIB = 1000
PROMPT = ("Escribe una funcion en Python que calcule los numeros primos hasta N con la criba "
          "de Eratostenes y explica su complejidad.")


def _nvidia_vram_mib():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10)
        used, total = [int(x) for x in out.stdout.strip().splitlines()[0].split(",")]
        return used, total
    except Exception:
        return None, None


def _windows_gpu_memory_mib():
    """(dedicada, compartida) del adaptador con mas memoria dedicada en uso (la GPU del modelo)."""
    ps = ("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage').CounterSamples;"
          "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage').CounterSamples;"
          "$g=$d|Sort-Object CookedValue -Descending|Select-Object -First 1;"
          "$sh=($s|Where-Object InstanceName -eq $g.InstanceName).CookedValue;"
          "'{0},{1}' -f [math]::Round($g.CookedValue/1MB),[math]::Round($sh/1MB)")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30)
        ded, sh = [int(x) for x in out.stdout.strip().split(",")]
        return ded, sh
    except Exception:
        return None, None


def run(lab):
    vram_used, vram_total = _nvidia_vram_mib()
    dedicated, shared = _windows_gpu_memory_mib() if lab.is_windows else (None, None)

    data, secs = lab.chat({"messages": [{"role": "user", "content": PROMPT}], "max_tokens": 1500})
    lab.save("response.json", data)
    t = data.get("timings", {})
    spill = shared is not None and shared > SPILL_MIB
    tok_s = t.get("predicted_per_second", 0)
    return {
        "ok": not spill and t.get("predicted_n", 0) > 0,
        "score": f"{tok_s:.1f} tok/s" + (" (DESBORDA a RAM)" if spill else ""),
        "metrics": {
            "seconds": secs,
            "gen_tokens": t.get("predicted_n"),
            "tok_s": tok_s,
            "prompt_tok_s": t.get("prompt_per_second"),
            "draft_accepted": t.get("draft_n_accepted"),
            "draft_total": t.get("draft_n"),
            "vram_used_mib": vram_used,
            "vram_total_mib": vram_total,
            "gpu_dedicated_mib": dedicated,
            "gpu_shared_mib": shared,
            "spill": spill,
        },
    }
