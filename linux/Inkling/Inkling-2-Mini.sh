#!/bin/bash
# Inkling-2-Mini UD-IQ4_XS (MoE en bucle, 26B / 3.4B activos) + vision.
# Expertos de las capas en bucle (6-17, se ejecutan 3 veces por token) en GPU; los de
# las capas 0-5 y 18-23 en CPU. Sin DSpark: con draft genera mas lento (medido).
# Uso: ./Inkling-2-Mini.sh [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh" "$@"

MODEL_DIR="$MODELS_FOLDER/Inkling/Inkling-2-Mini"
if [ "$FAST" = 1 ]; then
    CTX=65536;  MMPROJ_DEV=();                      ALIAS=Inkling-2-Mini-fast
else
    CTX=131072; MMPROJ_DEV=(--mmproj-device none); ALIAS=Inkling-2-Mini
fi

"${INHIBIT[@]}" "$LLAMA_PATH/llama-server" \
    -m "$MODEL_DIR/Inkling-2-Mini-UD-IQ4_XS.gguf" \
    --mmproj "$MODEL_DIR/mmproj-F16.gguf" "${MMPROJ_DEV[@]}" \
    -ngl 999 \
    -ot 'blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU' \
    --fit off \
    -fa on \
    -c "$CTX" \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    --reasoning on \
    --temp 1.0 \
    --top-p 1.0 \
    --top-k 0 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    -np 1 \
    --kv-unified \
    --cache-idle-slots \
    --threads 6 \
    --threads-batch 12 \
    -lv 4 \
    --host "$HOST_ARG" \
    --port "$PORT_ARG" \
    -a "$ALIAS"
