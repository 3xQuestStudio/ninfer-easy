# ninfer-easy

Run **Qwen 4 35B-A3B** on one NVIDIA card with [NInfer](https://github.com/iamwavecut/ninfer-all) using one command, and convert your own Qwen 4 35B-A3B GGUF (a fine-tune, an uncensored version and so on) into NInfer files.

This is a small helper. NInfer itself is by its author (Apache-2.0). The script downloads the latest NInfer release, the ready model files from Hugging Face and the converter. Then it calls them.

## Linux

```bash
curl -LO https://raw.githubusercontent.com/3xQuestStudio/ninfer-easy/main/ninfer-easy.sh
chmod +x ninfer-easy.sh
./ninfer-easy.sh run
```

The chat opens at http://localhost:8080 (if your NInfer build has one; the Windows build does not). The API is at http://localhost:8080/v1 and works with OpenAI and Anthropic clients.

## Windows (PowerShell)

```powershell
curl.exe -LO https://raw.githubusercontent.com/3xQuestStudio/ninfer-easy/main/ninfer-easy.ps1
powershell -ExecutionPolicy Bypass -File .\ninfer-easy.ps1 run
```

## Commands

| Command | What it does |
|---|---|
| `check` | Checks the driver, the card, free VRAM and disk (and the VC++ runtime on Windows) |
| `run` | Downloads the latest NInfer build and Qwen 4 35B-A3B IQ4_XS with its n-gram table (about 33 GB, once). Then it starts the server and opens the chat. `--table-format bf16` takes the author's recommended 41 GB table instead of the 11.5 GB one |
| `run --model X.ninfer --table T.ninfer` | Starts a model you converted |
| `convert my-qwen4.gguf` | Converts a Qwen 4 35B-A3B GGUF into a model file and its n-gram table. Downloads are done once: CPU PyTorch (about 1 GB), the converter source and the Qwen 4 config. On our box the first run took about 4.5 minutes (91 s for the model itself); later runs skip the downloads |

Options: `--dir`, `--port`, `--ctx`, `--gpu`, `--release`, `--id` (model name for apps), `--table-format iq4_nl|q8_0|bf16` (run), `--vision`, `--mmproj` (convert), `--no-browser`. On Windows the same options start with one dash: `-Dir`, `-Port`, `-Gpu`, `-Model`, `-Table` and so on. Anything after `--` goes straight to `ninfer-serve`.

## Requirements

- An NVIDIA card with 24 GB (RTX 3090 or 4090). It must be Volta or newer. RTX 50 cards get the CUDA 13 build automatically.
- An NVIDIA driver for CUDA 12 or newer. No CUDA Toolkit is needed.
- About 35 GB of disk.
- On Windows, the Microsoft Visual C++ 2015–2022 runtime. If it is missing, `check` tells you.
- For `convert` you also need Python 3.11+ and git. The GGUF must be a Qwen 4 35B-A3B (architecture `qwen4exp`). It can be one file that contains the n-gram table, or two parts (`-00001-of-00002`, `-00002-of-00002`). For other model families see [docs/weight-conversion.md](https://github.com/iamwavecut/ninfer-all/blob/master/docs/weight-conversion.md).

## What can `convert` turn into NInfer?

Checked against NInfer's converter in release 2026-12-08.1 (`tools/convert/sources/gguf.py`) and llama.cpp's quant names (`src/llama-quant.cpp`).

**Model:** Qwen 4 35B-A3B and its fine-tunes (uncensored, roleplay and so on) as a llama.cpp GGUF with architecture `qwen4exp`. It can be one file with the n-gram table inside (bartowski style) or Unsloth's two parts (`-00001-of-00002` model, `-00002-of-00002` table).

**Quants that convert** (every tensor must use a block type the converter reads):

| Quant name on Hugging Face | Block types inside | Converts |
|---|---|---|
| Q2_K, Q2_K_S, Q3_K_S/M/L, Q4_K_S/M, Q5_K_S/M, Q6_K | Q2_K…Q6_K (+ Q8_0, Q4_K… in mixes) | ✅ |
| Q8_0, Q4_0, Q5_0 | Q8_0, Q4_0, Q5_0 | ✅ |
| IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ2_M | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S | ✅ |
| IQ3_XXS, IQ3_XS, IQ3_S, IQ3_M, IQ4_XS, IQ4_NL | IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL | ✅ |
| Unsloth UD-… (UD-IQ1_S … UD-Q8_K_XL) | mixes of the above | ✅ |
| Q4_1, Q5_1, TQ1_0, TQ2_0, Q1_0 | the same | ❌ the converter can't read them |
| a file with even ONE tensor in an unreadable type | e.g. **bartowski's Q5_K_M keeps its n-gram table in Q5_1** | ❌ take his IQ4_XS or any Unsloth quant |

The script reads the GGUF header first. If something won't convert, it says so in a second, before it downloads anything.

**n-gram table:** NInfer reads tables stored as BF16, Q8_0 or IQ4_NL. For `run` the author publishes all three: BF16 41 GB (his recommendation), Q8_0 21.8 GB and IQ4_NL 11.5 GB (the default here, the smallest download). By the author's measurement the quality difference is tiny and the speed is the same.

**Fits one 24 GB card:** we ran IQ4_XS (about 20 GB of model; the table stays on disk and in RAM). Q5_K_M (about 29 GB) and Q8_0 (about 37 GB) are bigger than one card.

**Tested by us:** bartowski's OpenUncensored Qwen4-35B-A3B IQ4_XS (converted and ran, 256 t/s in the chat); Unsloth UD-IQ4_XS (two parts). The author also publishes ready NInfer files for UD-IQ1_S, UD-IQ4_XS, UD-Q4_K_M and Q8_0, so those need no conversion.

**Other model families:** NInfer's own converter (not this helper) also takes Qwen 3.8 27B GGUF, Gemma 4 26B-A4B / 31B GGUF, DeepSeek-V4.1-Flash (ISTA-DASLab's GGUF), Inkling 2 Mini, Flint, Ternary Bonsai 27B and safetensors checkpoints of Qwen 3.6 / 3.8 / Qwen 4. See [docs/weight-conversion.md](https://github.com/iamwavecut/ninfer-all/blob/master/docs/weight-conversion.md). Llama, Mistral, Phi and other families are not supported by NInfer.

## Tested

- Linux: Ubuntu 24.04 with an RTX 3090.
- Windows 11 with an RTX 4090 (driver 610, PowerShell 5.1, NInfer 2026-12-08.3): `check`, download, checksums, unpacking (also without 7-Zip, with the built-in `tar`) and `run` with the default 32K context. Loaded in 17 s, 270-370 tok/s in chat, OpenAI and Anthropic API both answered. The Windows build has **no chat page in the browser**: use any OpenAI-compatible chat app with `http://localhost:8080/v1`. The script needs about 22 GB of free VRAM, so close games and other GPU programs first; if the speed is far lower than this, check that nothing else uses the card.
