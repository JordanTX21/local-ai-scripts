# AGENTS.md

## Project Overview

Launch scripts and INI presets for running local LLMs with `llama-server` (and, in progress, local STT/TTS under
`voice/`), tuned for an
RTX 3060 12 GB + Ryzen 5 7600X (6c/12t) + 32 GB RAM. The monitors are connected to the
motherboard (iGPU), so the full 12 GB of VRAM is available to models.

Two llama.cpp builds are used:

| Build | Path (`.env`) | Used for |
|---|---|---|
| Official llama.cpp 1.1.1-dev `2ed8d09` (self-compiled, DLLs) | `LLAMA_PATH` | Qwen, Gemma, Inkling (`presets.ini`); Qwen4 needs >= PR #33626 |
| PrismML fork, release `prism-b12232-f702476` | `LLAMA_PRISM_PATH` | Bonsai 2.5 27B `PTQ1_0` (`presets-prism.ini`) |

## Layout

```
local-ai/                        # root (was C:\llama.cpp)
├── llm/bin/, llm/models/        # llama.cpp builds and GGUF models
├── voice/                       # STT/TTS: envs/ (one uv venv per engine), bin/, models/{stt,tts,hf-cache}, refs/
└── scripts/                     # this repo; every script cd's here, so all relative paths start from scripts/
    ├── .env / .env.example      # LLAMA_PATH, LLAMA_PRISM_PATH, MODELS_FOLDER (relative to scripts/)
    ├── lib/keepawake.ps1        # shared: blocks Windows sleep while a server runs
    ├── llm/
    │   ├── presets.ini          # router presets, official build (model paths ../llm/models/...)
    │   ├── presets-prism.ini    # router presets, PrismML fork
    │   ├── windows/
    │   │   ├── lib/common.bat   # shared arg parsing (--PORT, --HOST, --FAST) + .env loading
    │   │   ├── llama-server.bat # router: llm/presets.ini
    │   │   ├── llama-server-prism.bat
    │   │   └── Qwen/  Gemma/  Inkling/  Prism/    # one script per model
    │   └── linux/               # same structure in bash (lib/common.sh)
    └── lab/                     # test lab
```

## Profiles

Every model has two profiles, which must be kept in sync in three places:
`llm/presets*.ini`, `llm/windows/<Family>/<Model>.bat` and `llm/linux/<Family>/<Model>.sh`.

- `[Model]` (default script run): agent/coding. Longest context that fits in dedicated VRAM, KV `q8_0`
  (`q4_0` where needed to reach 262k), `--mmproj-device none` (vision on CPU).
- `[Model-fast]` (`--FAST`): chat. KV `f16`, vision on GPU, and the largest context that still fits with ~2 GB to spare (32k-131k).
  The context size does not affect speed with short conversations; it only reserves VRAM.
- `[Model-voice]` (`--VOICE`, currently Gemma-4-12B only): 65k q8_0 with vision on GPU, so Whisper large-v3-turbo int8 +
  ZONOS3-Mini fit beside it (11.4 GB total, no speed loss; 65k f16 with vision spills). 65k is also the minimum for
  Hermes Agent (64k), which uses this profile with the local STT/TTS (`voice/hermes/`). Measured with
  `voice/bench_coexist.py`; see `voice/README.md`.
  `--VOICE` is parsed in `lib/common.bat` / `lib/common.sh` (variable `VOICE`) and takes precedence over `--FAST`.

| Model | Agent profile | Fast profile |
|---|---|---|
| Qwen3.6-35B-A3B MXFP4 | 262k q8_0, `n-cpu-moe 32`, MTP | 32k f16, `n-cpu-moe 26`, MTP |
| Qwen4-35B-A3B UD-Q4_K_M | 262k q4_0, `n-cpu-moe 32`, MTP (n-max 1) | 32k f16, `n-cpu-moe 26`, vision on CPU (frees VRAM for experts; 25 spills), MTP (n-max 1) |
| Gemma-4-12B QAT UD-Q4_K_XL | 262k q8_0, draft MTP | 131k f16, draft MTP |
| Bonsai-2.5-27B PTQ1_0-mtp | 262k q4_0, no MTP | 65k q8_0, MTP |
| Inkling-2-Mini UD-IQ4_XS (Mainline_Support) | 131k q8_0, loop-layer experts on GPU (`-ot`), no DSpark | 65k q8_0, same |

## Rules when changing configs

1. **Everything must fit in dedicated VRAM.** If it doesn't, the NVIDIA driver silently spills into
   shared memory and decode speed drops to about half. Check the "Shared Usage" counter for the NVIDIA adapter
   (`\GPU Adapter Memory(*)\Shared Usage`). Baseline is ~200-650 MiB; anything well above that is a spill.
   The KV cache is allocated in full at load time, so a profile that fits at startup also fits with a full context.
2. **Flash Attention CUDA kernels only exist for matching K/V types** (`q4_0/q4_0`, `q8_0/q8_0`, `f16/f16`, `bf16/bf16`).
3. **Reasoning limits.** Bonsai uses `--reasoning-effort medium` and NO DRY. With the template default `xhigh`, it looped
   on a coding task (32k reasoning tokens, no answer). With DRY, its code had syntax errors, because DRY penalizes the
   legitimate repetition in code. With `medium` and no DRY, it passed 44/44 hidden tests. Bonsai only supports `xhigh` or `medium`.
   Qwen3.6-35B uses `--reasoning-budget 16384` plus a closing message. Without a limit it overthinks
   (32k tokens with no code); with 8k it delivers broken code; with 16k it passed 41/44 hidden tests.
4. **Bonsai `PTQ1_0` needs the PrismML fork.** Stock llama.cpp only loads `Q2_0`.
5. Sampling: Qwen `temp 0.6 top-p 0.95 top-k 20 min-p 0`; Gemma `temp 1.0 top-k 64`; Bonsai `temp 1.0 top-p 0.95 top-k 20 min-p 0`;
   Inkling `temp 1.0 top-p 1.0 top-k 0 min-p 0`.
6. `.bat` files use CRLF and `.sh` files use LF (enforced by `.gitattributes`).
7. In `cmd`, `=` is an argument separator (`--PORT=8080` arrives as `--PORT` `8080`), and `shift` also
   shifts `%0`. `llm/windows/lib/common.bat` handles both; don't reimplement argument parsing in individual scripts.
8. **Sleep:** Windows suspends after 15 min idle, even while `llama-server` is generating. `common.bat` starts
   `lib/keepawake.ps1`, which blocks system sleep (not display-off) while any `llama-server` is running.
   On Linux, `common.sh` wraps `llama-server` in `systemd-inhibit` when it is available.
9. **Inkling-2-Mini is a looped MoE** (layers 6-17 run 3 times per token). Do NOT use `--cpu-moe`/`--n-cpu-moe`:
   op-offload then reserves a ~6.8 GB compute buffer to copy the looped experts to the GPU (gen ~15 tok/s).
   Keep the looped layers' experts on GPU and send the others to CPU with
   `-ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU"` (~34 tok/s, prompt ~480 tok/s). Its compute buffer grows with
   context: 262k q4_0 spills unless `-ub 256` (prompt drops to ~318 tok/s). DSpark (`draft-dspark`) loads but is slower.
   It needs the `Mainline_Support/` GGUFs (renamed from `.gguf_file`) and an official build >= b12611.

## Retired models

Qwen3.5-4B and Qwen3.5-9B were removed on 2026-11-28 (Gemma-4-12B beats them on every lab test). They needed the
DRY sampler to avoid reasoning loops, and DRY broke code and JSON. See "Modelos retirados" in README.md before adding
DRY to any model.

## Test lab

`lab/` automates every benchmark used to tune this repo: bench (speed, VRAM, spill), reasoning, code (44 hidden
tests), vision (synthetic image, JSON answer) and agent (Pi fixing a buggy repo). Before changing a model's
settings, or when adding a model, run `python lab/run.py -m <Model>` and compare it with `python lab/run.py --report`.
To add a model, add an entry to `lab/models.json`. See `lab/README.md`.

## Running

```cmd
llm\windows\llama-server.bat [--PORT=8080] [--HOST=127.0.0.1]
llm\windows\Gemma\Gemma-4-12B.bat [--FAST] [--PORT=8080] [--HOST=0.0.0.0]
```
