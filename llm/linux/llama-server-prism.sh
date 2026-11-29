#!/bin/bash
# Router server con el fork PrismML: carga los modelos de presets-prism.ini.
# Uso: ./llama-server-prism.sh [--PORT=8080] [--HOST=127.0.0.1]
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh" "$@"

"${INHIBIT[@]}" "$LLAMA_PRISM_PATH/llama-server" \
    --models-preset "$SCRIPT_DIR/llm/presets-prism.ini" \
    --models-max 1 \
    --host "$HOST_ARG" \
    --port "$PORT_ARG"
