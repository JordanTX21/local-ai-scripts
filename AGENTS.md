# AGENTS.md

## Project Overview

Launch scripts and INI presets for running local LLMs with `llama-server`, tuned for an
RTX 3060 12 GB + Ryzen 5 7600X (6c/12t) + 32 GB RAM. The monitors are connected to the
motherboard (iGPU), so the full 12 GB of VRAM is available to models.

Two llama.cpp builds are used:

| Build | Path (`.env`) | Used for |
|---|---|---|
| Official llama.cpp v1.1.0 (self-compiled) | `LLAMA_PATH` | Qwen, Gemma, Inkling (`presets.ini`) |
| PrismML fork, release `prism-b12232-f702476` | `LLAMA_PRISM_PATH` | Bonsai 2.5 27B `PTQ1_0` (`presets-prism.ini`) |

## Layout

```
scripts/
├── .env / .env.example          # LLAMA_PATH, LLAMA_PRISM_PATH, MODELS_FOLDER (relative to scripts/)
├── presets.ini                  # router presets, official build
├── presets-prism.ini            # router presets, PrismML fork
├── windows/
│   ├── lib/common.bat           # shared arg parsing (--PORT, --HOST, --FAST) + .env loading
│   ├── llama-server.bat         # router: presets.ini
│   ├── llama-server-prism.bat   # router: presets-prism.ini
│   ├── Qwen/  Gemma/  Inkling/  Prism/    # one script per model
└── linux/                       # same structure in bash (lib/common.sh)
```

## Profiles

Every model has two profiles, which must be kept in sync in three places:
`presets*.ini`, `windows/<Family>/<Model>.bat` and `linux/<Family>/<Model>.sh`.

- `[Model]` (default script run): agent/coding. Longest context that fits in dedicated VRAM, KV `q8_0`
  (`q4_0` where needed to reach 262k), `--mmproj-device none` (vision on CPU).
- `[Model-fast]` (`--FAST`): chat. KV `f16`, vision on GPU, and the largest context that still fits with ~2 GB to spare (32k-131k).
  The context size does not affect speed with short conversations; it only reserves VRAM.

| Model | Agent profile | Fast profile |
|---|---|---|
| Qwen3.6-35B-A3B MXFP4 | 262k q8_0, `n-cpu-moe 32`, MTP | 32k f16, `n-cpu-moe 26`, MTP |
| Qwen3.5-9B UD-Q6_K_XL | 131k q8_0, MTP, DRY | 32k f16, MTP, DRY |
| Qwen3.5-4B UD-Q8_K_XL | 262k q4_0, MTP, DRY | 65k f16, MTP, DRY |
| Gemma-4-12B QAT UD-Q4_K_XL | 262k q8_0, draft MTP | 131k f16, draft MTP |
| Bonsai-2.5-27B PTQ1_0-mtp | 262k q4_0, no MTP | 65k q8_0, MTP |
| Inkling-2-Mini UD-IQ4_XS (Mainline_Support) | 131k q8_0, loop-layer experts on GPU (`-ot`), no DSpark | 65k q8_0, same |

## Rules when changing configs

1. **Everything must fit in dedicated VRAM.** If it doesn't, the NVIDIA driver silently spills into
   shared memory and decode speed drops to about half. Check the "Shared Usage" counter for the NVIDIA adapter
   (`\GPU Adapter Memory(*)\Shared Usage`). Baseline is ~200-650 MiB; anything well above that is a spill.
   The KV cache is allocated in full at load time, so a profile that fits at startup also fits with a full context.
2. **Flash Attention CUDA kernels only exist for matching K/V types** (`q4_0/q4_0`, `q8_0/q8_0`, `f16/f16`, `bf16/bf16`).
3. **DRY anti-loop sampler** (Qwen3.5-4B/9B only):
   `--dry-multiplier 0.8 --dry-base 1.75 --dry-allowed-length 8 --dry-penalty-last-n 4096 --dry-sequence-breaker none`.
   Bonsai uses `--reasoning-effort medium` and NO DRY. With the template default `xhigh`, it looped on a coding
   task (32k reasoning tokens, no answer). With DRY, its code had syntax errors, because DRY penalizes the
   legitimate repetition in code. With `medium` and no DRY, it passed 44/44 hidden tests. Bonsai only supports `xhigh` or `medium`.
   Qwen3.6-35B uses `--reasoning-budget 16384` plus a closing message. Without a limit it overthinks
   (32k tokens with no code); with 8k it delivers broken code; with 16k it passed 41/44 hidden tests.
   A budget did not help Qwen3.5-9B on code.
4. **Bonsai `PTQ1_0` needs the PrismML fork.** Stock llama.cpp only loads `Q2_0`.
5. Sampling: Qwen `temp 0.6 top-p 0.95 top-k 20 min-p 0`; Gemma `temp 1.0 top-k 64`; Bonsai `temp 1.0 top-p 0.95 top-k 20 min-p 0`;
   Inkling `temp 1.0 top-p 1.0 top-k 0 min-p 0`.
6. `.bat` files use CRLF and `.sh` files use LF (enforced by `.gitattributes`).
7. In `cmd`, `=` is an argument separator (`--PORT=8080` arrives as `--PORT` `8080`), and `shift` also
   shifts `%0`. `windows/lib/common.bat` handles both; don't reimplement argument parsing in individual scripts.
8. **Sleep:** Windows suspends after 15 min idle, even while `llama-server` is generating. `common.bat` starts
   `lib/keepawake.ps1`, which blocks system sleep (not display-off) while any `llama-server` is running.
   On Linux, `common.sh` wraps `llama-server` in `systemd-inhibit` when it is available.
9. **Inkling-2-Mini is a looped MoE** (layers 6-17 run 3 times per token). Do NOT use `--cpu-moe`/`--n-cpu-moe`:
   op-offload then reserves a ~6.8 GB compute buffer to copy the looped experts to the GPU (gen ~15 tok/s).
   Keep the looped layers' experts on GPU and send the others to CPU with
   `-ot "blk\.([0-5]|1[89]|2[0-3])\.ffn_.*_exps\.=CPU"` (~34 tok/s, prompt ~480 tok/s). Its compute buffer grows with
   context: 262k q4_0 spills unless `-ub 256` (prompt drops to ~318 tok/s). DSpark (`draft-dspark`) loads but is slower.
   It needs the `Mainline_Support/` GGUFs (renamed from `.gguf_file`) and an official build >= b12611.

## Test lab

`lab/` automates every benchmark used to tune this repo: bench (speed, VRAM, spill), reasoning, code (44 hidden
tests), vision (synthetic image, JSON answer) and agent (Pi fixing a buggy repo). Before changing a model's
settings, or when adding a model, run `python lab/run.py -m <Model>` and compare it with `python lab/run.py --report`.
To add a model, add an entry to `lab/models.json`. See `lab/README.md`.

## Running

```cmd
windows\llama-server.bat [--PORT=8080] [--HOST=127.0.0.1]
windows\Qwen\Qwen3.5-9B.bat [--FAST] [--PORT=8080] [--HOST=0.0.0.0]
```
