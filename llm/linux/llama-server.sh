#!/bin/bash
# Router server: carga los modelos de presets.ini bajo demanda (1 a la vez).
# Uso: ./llama-server.sh [--PORT=8080] [--HOST=127.0.0.1]
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh" "$@"

"${INHIBIT[@]}" "$LLAMA_PATH/llama-server" \
    --models-preset "$SCRIPT_DIR/llm/presets.ini" \
    --models-max 1 \
    --host "$HOST_ARG" \
    --port "$PORT_ARG"
