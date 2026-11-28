#!/bin/bash
# Qwen3.5-4B UD-Q8_K_XL + MTP + vision, con anti-bucles DRY.
# Uso: ./Qwen3.5-4B.sh [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh" "$@"

MODEL_DIR="$MODELS_FOLDER/Qwen/Qwen3.5-4B"
if [ "$FAST" = 1 ]; then
    CTX=65536;  KV=f16;  MMPROJ_DEV=();                      ALIAS=Qwen3.5-4B-fast
else
    CTX=262144; KV=q4_0; MMPROJ_DEV=(--mmproj-device none); ALIAS=Qwen3.5-4B
fi

"${INHIBIT[@]}" "$LLAMA_PATH/llama-server" \
    -m "$MODEL_DIR/Qwen3.5-4B-UD-Q8_K_XL.gguf" \
    --mmproj "$MODEL_DIR/mmproj-BF16.gguf" "${MMPROJ_DEV[@]}" \
    --image-min-tokens 1024 \
    -ngl 999 \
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
    --temp 0.6 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --dry-multiplier 0.8 \
    --dry-base 1.75 \
    --dry-allowed-length 8 \
    --dry-penalty-last-n 4096 \
    --dry-sequence-breaker none \
    -np 1 \
    --kv-unified \
    --cache-idle-slots \
    --threads 6 \
    --threads-batch 12 \
    -lv 4 \
    --host "$HOST_ARG" \
    --port "$PORT_ARG" \
    -a "$ALIAS"
