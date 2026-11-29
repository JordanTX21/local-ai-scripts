#!/bin/bash
# Qwen3.6-35B-A3B MXFP4 (MoE) + MTP + vision. Parte de los expertos en CPU (n-cpu-moe).
# Uso: ./Qwen3.6-35B.sh [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh" "$@"

MODEL_DIR="$MODELS_FOLDER/Qwen/Qwen3.6-35B-A3B"
if [ "$FAST" = 1 ]; then
    CTX=32768;  KV=f16;  NCMOE=26; MMPROJ_DEV=();                      ALIAS=Qwen3.6-35B-A3B-fast
else
    CTX=262144; KV=q8_0; NCMOE=32; MMPROJ_DEV=(--mmproj-device none); ALIAS=Qwen3.6-35B-A3B
fi

"${INHIBIT[@]}" "$LLAMA_PATH/llama-server" \
    -m "$MODEL_DIR/Qwen3.6-35B-A3B-MXFP4_MOE.gguf" \
    --mmproj "$MODEL_DIR/mmproj-BF16.gguf" "${MMPROJ_DEV[@]}" \
    --image-min-tokens 1024 \
    -ngl 999 \
    -ncmoe "$NCMOE" \
    --fit off \
    -fa on \
    -c "$CTX" \
    --cache-type-k "$KV" \
    --cache-type-v "$KV" \
    --cache-type-k-draft "$KV" \
    --cache-type-v-draft "$KV" \
    --spec-type draft-mtp \
    --spec-draft-n-max 2 \
    --reasoning on \
    --reasoning-budget 16384 \
    --reasoning-budget-message "Ya razone suficiente. Ahora escribo la respuesta final." \
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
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
