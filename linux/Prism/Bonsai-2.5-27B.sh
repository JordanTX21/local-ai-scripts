#!/bin/bash
# Ternary-Bonsai-2.5-27B PTQ1_0 + MTP + vision (fork PrismML).
# Perfil normal = configuracion del video https://www.youtube.com/watch?v=l9kGwmPO50A
# --FAST = contexto 65536 + draft MTP (perfil cuda-consumer de presets/llama.cpp/mtp-cuda.json).
# Uso: ./Bonsai-2.5-27B.sh [--PORT=8080] [--HOST=127.0.0.1] [--FAST]
source "$(dirname "${BASH_SOURCE[0]}")/../lib/common.sh" "$@"

MODEL_DIR="$MODELS_FOLDER/Prism/Ternary-Bonsai-2.5-27B"
if [ "$FAST" = 1 ]; then
    CTX=65536;  KV=q8_0; MMPROJ_DEV=();                      ALIAS=Bonsai-2.5-27B-fast
    SPEC=(--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-n-max 3 --spec-draft-p-min 0)
else
    CTX=262144; KV=q4_0; MMPROJ_DEV=(--mmproj-device none); ALIAS=Bonsai-2.5-27B
    SPEC=()
fi

"${INHIBIT[@]}" "$LLAMA_PRISM_PATH/llama-server" \
    --model "$MODEL_DIR/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf" \
    --mmproj "$MODEL_DIR/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf" "${MMPROJ_DEV[@]}" \
    --image-min-tokens 1024 \
    -ngl 999 \
    --fit off \
    -fa on \
    --load-mode none \
    --threads 6 \
    --threads-batch 12 \
    --ctx-size "$CTX" \
    --cache-type-k "$KV" \
    --cache-type-v "$KV" \
    --spec-type draft-mtp \
    --spec-draft-n-min 0 \
    --spec-draft-n-max 3 \
    --spec-draft-p-min 0 \
    --parallel 1 \
    --temp 1.0 \
    --top-p 0.95 \
    --top-k 20 \
    --min-p 0.0 \
    --presence-penalty 0.0 \
    --repeat-penalty 1.0 \
    --reasoning on \
    --reasoning-effort medium \
    --log-verbosity 4 \
    --host "$HOST_ARG" \
    --port "$PORT_ARG" \
    --alias "$ALIAS"
