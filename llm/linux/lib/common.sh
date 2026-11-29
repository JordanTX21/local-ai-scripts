#!/bin/bash
# Helper compartido por todos los scripts de Linux.
# Uso (desde un script):  source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh" "$@"
#
# Argumentos:
#   --PORT=8080        puerto (por defecto 8080)
#   --HOST=127.0.0.1   host (por defecto 127.0.0.1; 0.0.0.0 para la red local)
#   --FAST             perfil de chat (contexto corto, KV f16, vision en GPU)
#   --VOICE            perfil de voz: deja VRAM libre para STT + TTS (solo los modelos que lo tienen)
#
# Deja definidas: PORT_ARG, HOST_ARG, FAST, VOICE, SCRIPT_DIR, LLAMA_PATH,
#                 LLAMA_PRISM_PATH, MODELS_FOLDER

PORT_ARG="8080"
HOST_ARG="127.0.0.1"
FAST=0
VOICE=0

for arg in "$@"; do
    case "$arg" in
        --PORT=*) PORT_ARG="${arg#*=}" ;;
        --HOST=*) HOST_ARG="${arg#*=}" ;;
        --FAST)   FAST=1 ;;
        --VOICE)  VOICE=1 ;;
    esac
done

# Carpeta scripts/ (este archivo esta en scripts/llm/linux/lib/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$SCRIPT_DIR" || exit 1

# Cargar .env (las rutas con \ de Windows se convierten a /)
if [ -f "$SCRIPT_DIR/.env" ]; then
    while IFS='=' read -r key value; do
        [[ -z "$key" || "$key" == \#* ]] && continue
        value="${value%$'\r'}"
        value="${value%\"}"; value="${value#\"}"
        export "$key=${value//\\//}"
    done < "$SCRIPT_DIR/.env"
fi

LLAMA_PATH="${LLAMA_PATH:-../llm/bin/llama.cpp-v1.1.0-dev}"
LLAMA_PRISM_PATH="${LLAMA_PRISM_PATH:-../llm/bin/llama-prism-b12232-f702476}"
MODELS_FOLDER="${MODELS_FOLDER:-../llm/models}"

# Impedir la suspension mientras llama-server este abierto (si hay systemd)
INHIBIT=()
if command -v systemd-inhibit >/dev/null 2>&1; then
    INHIBIT=(systemd-inhibit --what=sleep:idle --who=llama-scripts --why="llama-server en ejecucion")
fi
