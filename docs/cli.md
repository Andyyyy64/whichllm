# CLI reference

This page describes the commands exposed by `whichllm`. It is based on the
Typer entrypoint in `src/whichllm/cli.py`.

## Main command

```bash
whichllm [OPTIONS]
```

Detects the current machine, loads model and benchmark data, ranks compatible
models, and prints a table.

Common options:

| Option | Meaning |
| --- | --- |
| `--top`, `-n` | Number of ranked models to show. Default: `10` |
| `--context-length`, `-c` | Context length used for KV cache estimation. Accepts integers or `k` shorthand such as `64k`. Default: `4096` |
| `--quant`, `-q` | Keep only a quantization type such as `Q4_K_M` |
| `--min-speed` | Keep only models above an exact tok/s estimate |
| `--speed` | Named speed floor: `any`, `usable` (`8 tok/s`, the speed the ranking holds every placement to), or `fast` (`30 tok/s`) |
| `--fit` | Runtime fit filter: `any`, `gpu`, or `full-gpu` |
| `--gpu-only` | Alias for `--fit full-gpu`; excludes partial offload and CPU-only candidates |
| `--profile` | Ranking profile: `general`, `coding`, `vision`, `math`, `any` |
| `--evidence` | Benchmark evidence filter: `strict`, `base`, `any` |
| `--direct` | Alias for `--evidence strict` |
| `--uncensored` | List only uncensored / abliterated / heretic models, without their score penalty (see [Uncensored models](#uncensored-models)) |
| `--include-uncensored` | Rank uncensored models next to the originals, without their score penalty |
| `--status` | Compatibility option. Runtime columns are now shown by default |
| `--details` | Show download metadata instead of runtime columns |
| `--min-params` | Minimum model knowledge capacity in billions of parameters |
| `--json` | Print machine-readable JSON |
| `--markdown`, `-m` | Print a pasteable GitHub-Flavored Markdown table |
| `--refresh` | Revalidate the whichllm index now; with `--live`, ignore caches and fetch models/benchmarks again |
| `--live` | Fetch from HuggingFace and the benchmark sources instead of the daily whichllm index |
| `--cpu-only` | Ignore GPUs and rank for CPU-only use |
| `--gpu` | Simulate GPU(s) by name. Accepts repeated flags, comma-separated values, and count shorthand |
| `--vram` | Override simulated GPU VRAM or detected GPU usable VRAM in GB |
| `--bandwidth` | Override the selected GPU's memory bandwidth in GB/s |
| `--ram-bandwidth` | Override system RAM bandwidth in GB/s. It bounds CPU-only runs, MoE experts in RAM and offloaded layers; for an iGPU or unified memory it also sets the GPU's bandwidth |
| `--gpu-index` | Detected GPU index to override when multiple GPUs are present |
| `--vram-headroom` | Reserve per-GPU memory for runtime overhead. Default: `auto`. Accepts `none`, byte values like `1.5GB`, or percentages like `10%` |
| `--ram-budget` | Cap RAM available for partial offload. Accepts `available`, byte values like `8GB`, or percentages like `50%` |
| `--lm-studio-path` | Scan an additional LM Studio model library. Repeat the option for legacy or multiple custom locations |
| `--version` | Print the installed package version |

Environment variables:

| Variable | Meaning |
| --- | --- |
| `WHICHLLM_INDEX_URL` | Location of the whichllm index (default: GitHub Pages). Set to `off` to always fetch live |
| `HF_TOKEN` | Hugging Face token for higher rate limits and gated configs on the live path. Sent to huggingface.co over https; a mirror in `HF_ENDPOINT` gets it only with `WHICHLLM_HF_TOKEN_TO_ENDPOINT=1`, never over http |
| `WHICHLLM_HF_TOKEN_TO_ENDPOINT` | `1` sends `HF_TOKEN` to the `HF_ENDPOINT` mirror (https only) |
| `HF_ENDPOINT` | Hugging Face endpoint root used for whichllm's own model metadata API calls. Example: `https://huggingface.co` or a compatible mirror root |

`--fit any` is the default. It can include full-GPU, partial-offload, and
CPU-only candidates when they are runnable. `--fit gpu`, `--fit full-gpu`, and
`--gpu-only` keep only rows whose `fit_type` is `full_gpu`.

The default table shows memory required, estimated generation speed, fit type,
and published date. Use `--details` when you want download counts instead.
Speed colors are absolute usability hints: red is under `4 tok/s`, yellow is
`4-8 tok/s`, green is `8-30 tok/s`, and bright green is `30+ tok/s`. The `~`
and `?` markers still refer to estimate confidence, not speed quality.

Context shows the model's own limit and, after the arrow, the longest
context that keeps the row's fit on your hardware: `256k→127k` stays fully on
the GPU up to 127k tokens. One number means the whole limit fits. The limit
comes from the Hub metadata or the model's `config.json`; where neither has
it, `?→18k` gives the edge alone and `128k+` says only that 128k fits. A
terminal narrower than 105 columns leaves the column out, since Rich would
otherwise squeeze the model name away. JSON rows carry the two numbers as
`context_length` and `max_context_tokens`.

`--vram-headroom auto` subtracts a small budget from each GPU before fit
checks, so near-edge recommendations are less likely to overflow in tools such
as LM Studio. Use `--vram-headroom none` to restore the raw detected VRAM.
`--ram-budget available` caps offload planning to current available RAM.
For detected iGPU or unified-memory systems, use `--vram` and
`--ram-bandwidth` to override the automatically detected usable memory and
bandwidth. If multiple GPUs are detected, add `--gpu-index`
with the GPU number from `whichllm hardware`.

whichllm scans `~/.lmstudio/models` for GGUF files. A recommendation is marked
`Installed` only when its resolved Hugging Face repository and exact artifact
path match a readable local file. Every part of a split GGUF must be present
beside the entry file in the same library, because that is where llama.cpp
looks for it. Libraries are only read; whichllm does not move, modify, or
delete LM Studio files. Use `--lm-studio-path` for legacy or custom model
libraries; an explicit path that cannot be read is reported as an error.

Examples:

```bash
whichllm
whichllm --gpu "RTX 4090"
whichllm --gpu "RTX 5060 Ti" --vram 16
whichllm --vram 8 --ram-bandwidth 68
whichllm --gpu-index 1 --vram 8 --bandwidth 68
whichllm --gpu "2x RTX 4090"
whichllm --gpu "RTX 4090" --gpu "RTX 3090"
whichllm --gpu "RTX 4090, RTX 3090"
whichllm --profile coding --top 5
whichllm --context-length 64k
whichllm --gpu-only
whichllm --fit gpu
whichllm --speed usable
whichllm --speed fast
whichllm --min-speed 4
whichllm --markdown
whichllm --vram-headroom 1.5GB
whichllm --ram-budget available
whichllm --lm-studio-path /mnt/models/lm-studio
whichllm --details
whichllm --evidence strict
whichllm --uncensored
whichllm --include-uncensored --gpu "RTX 4090"
whichllm --json | jq '.models[0]'
```

`--json` output has a `data` object that says where the scores came from:
`{"source": "index", "built_at": ..., "benchmark_sources": [...]}`, or
`{"source": "live"}` with `--live`.

`--markdown` is mutually exclusive with `--json`. It prints a plain Markdown
table without the Rich hardware panel, colors, or box-drawing characters.

Below the table, whichllm prints how to run the top pick the way it was
estimated, when a GGUF build of it is known:

```text
  Run #1 with llama.cpp:
    llama-server -hf ggml-org/gpt-oss-120b-GGUF:MXFP4 -c 4096 -ngl 99 --n-cpu-moe 29 -fa on
  LM Studio: GPU Offload: max, Number of layers for which to force MoE weights onto CPU: 29
```

The flags follow the placement: `-ngl 99` for a full-GPU fit,
`--n-cpu-moe N` (or `--cpu-moe`) when MoE experts stay in RAM, `-ngl N` for
layer offload and `-ngl 0` for CPU-only. `--markdown` prints the command as a
code block, and `--json` adds a `recipe` object to every row.

The LM Studio line names the settings in its model loader (checked against
LM Studio 0.4.26). When every expert stays in RAM, the MoE layer count is set
to the model's layer count. Ollama picks its own GPU/CPU split, so for a split
model the recipe says its speed can differ from the estimate. On an RTX 5080,
Ollama 0.40 ran Qwen3.6-35B-A3B at about 100 tok/s, against 88 for
llama-server with `--n-cpu-moe 12`.

When a fixed-model engine can run a model here that llama.cpp cannot place,
that model takes its rank in the list like any other, with the engine and its
pack named under it. On a 16 GB GPU with 56 GB of RAM:

```text
│   1 │ Qwen/Qwen3.8-27B                 │ Q3_K_M │  12.5 GB │ Full GPU │     59.0 tok/s │  86.2 │
│   2 │ Qwen/Qwen3.8-Flash-Next          │ IQ3_X… │  70.6 GB │ GPU+RAM  │   26.6 tok/s ? │  83.7 │
│     │ with Strata, ISTA-DASLab IQ3_XXS │        │          │ 12.0 GB  │        docs 62 │       │
│   3 │ google/gemma-4-31B-it            │ Q3_K_M │  13.7 GB │ Full GPU │     54.4 tok/s │  74.5 │

  Run #2 with Strata:
    strata launch --family qwen --model iq3_xxs
```

A fixed-model engine runs a short list of large MoE models from its own packs
and needs less memory for them than llama.cpp, for example by keeping a lookup
table or the coldest experts on the SSD. The row comes from the engine's card.
A pack fits in GPU and RAM, or runs while it reads experts from the SSD (Fit
says `GPU+RAM +SSD`, and the docs call it much slower). It is scored like the
other rows, from the base model's benchmarks and the quant of the pack's
experts, and enters only when it outscores the last row llama.cpp could place
and the list has no row of its family. It then counts toward `--top` like any
row. Each engine adds its best pack per model, and at most three such rows are
added.

The speed of a pack held in memory is what llama.cpp would reach with the same
file and its experts in RAM. That is a floor: the engines report faster runs
(Strata puts itself at about three times llama.cpp on its packs), and `docs`
under it is the engine's own measurement where the card has one. A pack that
reads experts from the SSD shows `?` and is scored as if it ran at the 8 tok/s
usable bar, with the factor for half its layers in RAM. `--min-speed` applies
to the floor and leaves untimed packs out, and `--gpu-only` leaves these rows
out.

When llama.cpp already ranks the model, the engine is named under the run
lines instead, for the top three rows:

```text
  #2 also runs with Strata (ISTA-DASLab IQ3_S, 53 tok/s in its docs on RTX 5070 12 GB, Ryzen 5 7600, 64 GB RAM):
    strata launch --family qwen --model iq3_s
```

When an engine row is the top pick, the run line is the engine's command. In
`--json` such a row carries `pack` (`name`, `tier` as `memory` or `ssd`, and
`docs_tok_per_sec` with `docs_hardware`), and its `recipe` holds the engine
and its `command`. Every row lists `engine_alternatives` with the `engine`,
`pack`, `command` and docs speed. `--markdown` names the engine and pack in the
Model cell and prints the commands.

Ranking JSON model rows include:

| Field | Meaning |
| --- | --- |
| `fit_type` | Runtime fit classification: `full_gpu`, `partial_offload`, or `cpu_only` |
| `placement` | Where the weights live: `kind` (`gpu`, `expert_offload`, `layer_offload`, `cpu`), `gpu_weight_bytes`, `cpu_weight_bytes`, `n_cpu_moe` (llama.cpp `--n-cpu-moe`; `null` with expert offload means every expert, `--cpu-moe`), `n_gpu_layers`, `num_layers`, and `devices` — the per-device share of the GPU-resident part on a pooled multi-GPU fit: `name`, `available_bytes`, `budget_bytes` (after that device's runtime buffer), `weight_bytes`, `kv_bytes`, `nonsplittable_bytes` (activation buffers and framework overhead, reserved on one device), `required_bytes`, `fits` |
| `vram_required_bytes` | Estimated runtime memory requirement for the candidate |
| `vram_available_bytes` | GPU memory budget used for the fit check |
| `uses_multi_gpu` | Whether the fit check used more than one GPU |
| `multi_gpu_effective_vram_bytes` | Conservative effective VRAM budget for multi-GPU fits, when applicable |
| `estimated_tok_per_sec` | Point estimate used by ranking |
| `speed_confidence` | `high`, `medium`, or `low` |
| `speed_range_tok_per_sec` | Estimated lower/upper tok/s range, when available |
| `speed_notes` | Short reasons for the confidence level |
| `benchmark_status` | Display marker category for benchmark evidence |
| `benchmark_source` | How benchmark evidence was matched: `direct`, `variant`, `base_model`, `line_interp`, `self_reported`, or `none` |
| `benchmark_confidence` | Confidence in the benchmark match, `0.0`–`1.0` |
| `local_match` | Whether a matching GGUF was found in an LM Studio library |
| `local_path` | Absolute path to the matching local GGUF, or `null` |
| `recipe` | How to run this row: `gguf_repo`, `quant`, `llama_cpp` (a `llama-server` command), `lm_studio` (load settings), `ollama` (command) and `notes`; `null` when no GGUF build is known |

The top-level `hardware` object also includes `usable_vram_bytes` per GPU,
`ram_budget_bytes`, and `budget_notes` when memory budgets are active, plus
`ram_bandwidth_gbps` and `ram_bandwidth_source` (`detected`, `unified`,
`estimated`, `override` or `default`), `ram_available_bytes` (RAM free at
start), `disk_free_bytes`, and per GPU `pcie_generation` and `pcie_lanes`
when NVML reports them and `detected_by` (`nvml`, `nvidia-smi` or
`device-tree`) for NVIDIA GPUs.

## `engines`

```bash
whichllm engines [OPTIONS]
```

Lists the inference engines whichllm knows and whether each runs on this
machine, through which accelerator, or why not:

```bash
whichllm engines
whichllm engines --gpu "GTX 1060"      # older cards fall back, and it says why
whichllm engines --gpu "Apple M3 Max"  # a simulated Apple GPU is treated as a Mac
whichllm engines --json
```

Each engine has a card in `src/whichllm/data/engines/`, written from the
engine's own repository and docs, with the sources and the date they were
checked. The evidence column says how much stands behind it. `verified` means
whichllm's own `bench` runs match the estimates, `community` means public
benchmarks exist, and `documented` means only the engine's docs. The cards
cover llama.cpp, ik_llama.cpp, Ollama, LM Studio, KoboldCpp, Jan, Lemonade and
llama-modchip, the GPU servers vLLM and SGLang, and the fixed-model engines
Strata, Project Maya, Abyss, colibri, DwarfStar (ds4), WARP and TurboFieldfare.

A fixed-model engine's card also lists the models it runs and its packs for
each, with the download and what the pack needs in GPU memory, RAM, or RAM
and VRAM together, and how little RAM the engine runs with while it reads
experts from the SSD. A GPU that shares system RAM counts once, and a pack
can need one (DwarfStar's all do). For these engines the Runs here column
counts the packs that fit, and says no when none does, with the reason most
packs give. A card can also say the engine does not run under WSL, and
`engines` then says so on a WSL machine.

The Installed column says which engines are already on this machine, with
their version and whether a server answers on the engine's default port.
whichllm looks for each engine's binaries on PATH and where its installer puts
them (`~/.local/bin/llama`, `~/.lmstudio/bin/lms`, Ollama's app folder), and a
port only counts when the reply carries that engine's fingerprint, since
engines share ports. llama.cpp and ik_llama.cpp both ship `llama-server`, so
`--help` tells them apart. With `--gpu` the column is left out, because a
simulated machine has nothing installed. Under WSL, engines installed on the
Windows side are not looked for.

The ranking uses the same cards. Under the table, the run line names an
engine that can run the top pick here, reads its quant and holds its
placement, preferring one that is already running, then one that is
installed, then llama.cpp. An engine that runs here only on its CPU build,
such as ik_llama.cpp on an AMD or Intel GPU, counts only for a row held in
RAM. A row of a repository's own Hugging Face weights
(AWQ, FP8, NVFP4 and so on) runs with vLLM, or SGLang when only it is
installed, and the run line serves the repo with `vllm serve <repo>
--max-model-len auto`, which fits the context to the GPU. Weights too big
for one card split evenly over 2, 4 or 8 GPUs with tensor parallelism
(`--tensor-parallel-size N`, SGLang's `--tp-size N`). An MoE past one card's
VRAM, in a format SGLang pages, runs with its Paged Experts on one GPU, and
the run line adds `--enable-paged-experts --paged-experts-num-resident K
--mem-fraction-static 0.88`, K being how many of each layer's experts stay
on the GPU. It finds installed engines with file lookups only,
so a ranking never runs a binary or asks a port. `--json` rows carry the
chosen `engine`, every engine that can run the row in `engines`, and
`engine_installed` (`null` with `--gpu`).

`--json` prints the `hardware` object plus one row per engine with `runs`,
`accel`, `reason`, `installed`, `installed_path`, `installed_version`,
`running`, `evidence`, the upstream `version`, the default `port`, the `serve`
command, `install` hints and `sources`.

## `hardware`

```bash
whichllm hardware [OPTIONS]
```

Prints detected hardware without ranking models, with the RAM free now, each
NVIDIA card's PCIe link, and a measured RAM bandwidth beside the figure the
estimates use. The same simulation flags are available here:

```bash
whichllm hardware
whichllm hardware --cpu-only
whichllm hardware --gpu "Apple M3 Max"
whichllm hardware --gpu "RTX 3060" --vram 12
whichllm hardware --vram 8 --bandwidth 68
whichllm hardware --gpu "4x RTX 4090"
```

`whichllm hardware --json` prints the same `hardware` object as the ranking's
JSON, with `ram_bandwidth_measured_gbps` filled in. Output flags belong after
the command: `whichllm --json hardware` stops with an error instead of
printing the panel.

## `plan`

```bash
whichllm plan MODEL_NAME [OPTIONS]
```

Searches for a model by HuggingFace repo ID or fuzzy terms, then estimates the
VRAM required for several quantization levels and common GPUs.

Options:

| Option | Meaning |
| --- | --- |
| `--context-length`, `-c` | Context length for the memory estimate. Accepts integers or `k` shorthand such as `128k`. Default: `4096` |
| `--quant`, `-q` | Target quantization. Default: `Q4_K_M` |
| `--json` | Print the plan as JSON |
| `--refresh` | Ignore model cache and fetch again |

Examples:

```bash
whichllm plan "llama 3 70b"
whichllm plan "Qwen2.5-72B" --quant Q8_0
whichllm plan "mistral 7b" --context-length 32768
whichllm plan "mistral 7b" --context-length 32k
```

## `upgrade`

```bash
whichllm upgrade TARGET_GPUS... [OPTIONS]
```

Compares the current machine against one or more simulated GPUs. The CPU, RAM,
disk, and OS come from the current machine; only the GPU changes.

Options:

| Option | Meaning |
| --- | --- |
| `--context-length`, `-c` | Context length used for ranking. Accepts integers or `k` shorthand such as `64k`. Default: `8192` |
| `--top`, `-n` | Best-N models to compare per GPU. Default: `3` |
| `--profile` | Ranking profile. Default: `general` |
| `--cpu-only` | Use CPU-only as the current baseline |
| `--json` | Print comparison JSON |
| `--refresh` | Ignore caches and fetch again |

Examples:

```bash
whichllm upgrade "RTX 4090" "RTX 5090" "H100"
whichllm upgrade "Apple M4 Max" --top 5
whichllm upgrade "RX 7900 XTX" --profile coding
whichllm upgrade "RTX 4090" --context-length 128k
```

## `run`

```bash
whichllm run [MODEL_NAME] [OPTIONS]
```

Downloads a model and starts an interactive chat. A GGUF model runs in
llama.cpp's `llama-cli` when it is in `PATH`; otherwise `run` creates a
temporary Python script, launches it through `uv run --no-project` and
installs the needed inference packages into that isolated run.

If `MODEL_NAME` is omitted, whichllm ranks models for the current hardware and
uses the top result.

Options:

| Option | Meaning |
| --- | --- |
| `--context-length`, `-c` | Context length for the generated chat script. Accepts integers or `k` shorthand such as `64k` |
| `--quant`, `-q` | Preferred GGUF quantization |
| `--refresh` | Ignore model cache and fetch again |
| `--cpu-only` | Force CPU-only execution (`-ngl 0` for llama-cli) |
| `--lm-studio-path` | Scan an additional LM Studio model library. Repeat the option for legacy or multiple custom locations |

Examples:

```bash
whichllm run
whichllm run "qwen 2.5 1.5b gguf"
whichllm run "phi 3 mini gguf" --cpu-only
whichllm run "mistral 7b gguf" --context-length 64k
whichllm run "qwen 2.5 1.5b gguf" --lm-studio-path /mnt/models/lm-studio
```

If the resolved model has an exact local match in an LM Studio library, `run`
opens that file instead of downloading a second copy from Hugging Face. A match
requires the resolved repository, the exact artifact path, and every part of a
split GGUF beside the entry file; for a split artifact `run` opens the first
part. With llama-cli installed the recipe's `-hf <repo>:<quant>` becomes
`-m <entry part>` and the flags stay the same. Otherwise the generated script
opens the local files and keeps `huggingface-hub` only as the fallback below.

The files are checked again when they are actually opened: with llama-cli right
before the process starts, and on the isolated path inside the generated script,
because the `uv` build runs first and can take minutes. If a file disappeared in
between, `run` prints a warning and downloads the artifact instead. A local set
that was already incomplete names the missing part, including a set whose first
part is gone; a library without the artifact stays quiet. LM Studio libraries
are only read.

`run` needs llama.cpp's `llama-cli` (GGUF models) or `uv` in `PATH`.

With llama-cli, a pick that `run` makes itself runs with the flags of the
printed recipe (`-ngl`, `--n-cpu-moe`, `-fa`), and a named model is left to
llama.cpp's `--fit`, which sizes the GPU layers to the free memory.

Without it, GGUF models run on llama-cpp-python. PyPI ships it only as source,
so the first run compiles it (22 minutes on a Core Ultra 9) into a CPU-only
build, and `run` says so before it starts. The generated script asks for as
many layers on the GPU as the ranking's fit allows (`n_gpu_layers`), which
only matters for a GPU build you installed yourself. llama-cpp-python cannot
keep only MoE experts in RAM, so for an expert-offload pick `run` uses the
equivalent layer split and prints the `llama-server` command that matches the
estimate.

## `bench`

```bash
whichllm bench [MODEL_NAME] [OPTIONS]
```

Measures a model's real decode speed, prints it next to the estimate and saves
the result under `~/.cache/whichllm/reports/`. Nothing leaves your machine.

If `MODEL_NAME` is omitted, `bench` measures the top pick for this hardware.
Whichever model it measures runs with the placement the estimate assumed. Each
run generates from the same fixed text, after one warm-up that is not counted.

Options:

| Option | Meaning |
| --- | --- |
| `--backend` | `auto` (default), `llama-server`, `ollama`, `lm-studio` or `openai` |
| `--url` | Base URL of the server for `--backend openai` |
| `--model` | The name that server knows the model by |
| `--engine` | The engine behind that server, such as `vllm` or `sglang` |
| `--runs` | Measured runs (default 3) |
| `--tokens` | Tokens to generate per run (default 128) |
| `--context-length`, `-c` | Context length |
| `--quant`, `-q` | Preferred GGUF quantization |
| `--yes`, `-y` | Skip the download prompt |
| `--refresh` | Ignore model cache and fetch again |
| `--cpu-only` | Force CPU-only execution |
| `--lm-studio-path` | Scan an additional LM Studio model library |

Examples:

```bash
whichllm bench
whichllm bench "qwen 3.5 2b gguf"
whichllm bench --backend ollama
whichllm bench --backend lm-studio
whichllm bench --backend openai --url http://localhost:8000/v1 --engine vllm --model my-model
```

`auto` uses `llama-server` when it is in `PATH`, then a running Ollama, then
LM Studio's `lms`. Each runtime reports the speed it measured itself, except
`openai`, which is timed from the first to the last token of the stream.

| Backend | What `bench` does | Speed comes from |
| --- | --- | --- |
| `llama-server` | Starts it on a free local port with the flags of the recipe, and stops it afterwards | `timings.predicted_per_second` |
| `ollama` | Uses the running server and unloads the model afterwards | `eval_count / eval_duration` |
| `lm-studio` | Loads the model with `lms load` and unloads it afterwards | `stats.tokens_per_second` |
| `openai` | Uses a server you started | Stream timing |

`bench` asks before a download and names the file and its size. `lm-studio` only
measures a model that is already in LM Studio's library. The estimate describes
llama.cpp, so Ollama and LM Studio can land elsewhere with their own GPU/CPU
split. GPU memory use is recorded on NVIDIA GPUs.

A saved report holds your hardware, the runtime, the model file, the placement,
the measured speeds and the estimate. It holds no username, hostname, file path,
serial number, IP address or generated text.

## `report`

```bash
whichllm report [OPTIONS]
```

Shares a measurement. `report` prints the whole report, asks, and then opens a
prefilled GitHub issue in your browser. whichllm sends nothing itself: you read
the issue and submit it there, and it is public from then on.

There is no option to skip the question. A report that holds a field whichllm
does not know, as an edited file might, is refused.

Options:

| Option | Meaning |
| --- | --- |
| `--file` | Report to share (default: the latest from `bench`) |
| `--print` | Show the text and open nothing |
| `--manual` | Report a speed you measured yourself |
| `--engine` | Engine for `--manual`, such as `mlx` or `vllm` |
| `--model` | Model for `--manual` |
| `--tok-per-sec` | Measured speed for `--manual` |
| `--quant`, `-q` | Quantization for `--manual` |
| `--context-length`, `-c` | Context length for `--manual` |

Examples:

```bash
whichllm report
whichllm report --print
whichllm report --file ~/.cache/whichllm/reports/20261101-123000.json
whichllm report --manual --engine mlx --model mlx-community/Qwen3.5-9B-4bit --tok-per-sec 42
```

A maintainer checks each issue. Once three verified `bench` runs on plain
llama.cpp agree with the estimate for a GPU, that GPU's estimates count as high
confidence. Results from Ollama, LM Studio, MLX and vLLM are kept as reference
values for that runtime, and `--manual` results stay reference values too.

## `snippet`

```bash
whichllm snippet [MODEL_NAME] [OPTIONS]
```

Prints a ready-to-run Python snippet for the selected model. GGUF models use
`llama-cpp-python`; non-GGUF models use `transformers`.

Options:

| Option | Meaning |
| --- | --- |
| `--quant`, `-q` | Preferred GGUF quantization |
| `--refresh` | Ignore model cache and fetch again |

Examples:

```bash
whichllm snippet "qwen 7b"
whichllm snippet "llama 3 8b gguf" --quant Q5_K_M
```

## Evidence filters

`--evidence` controls which benchmark matches are allowed into the ranking.

| Mode | Allows |
| --- | --- |
| `strict` | Exact independent benchmark matches only |
| `base` | Exact, variant, and `cardData.base_model` matches |
| `any` | All evidence levels, including line interpolation and self-reported values |

`--direct` is kept as a shorter alias for `--evidence strict`.

## Uncensored models

Hugging Face has no field for "refusals removed", so whichllm recognises an
uncensored upload by its name (`uncensored`, `abliterated`, `heretic`,
`obliterated`, `unfiltered`, `Dolphin`, `Lexi`, `Josiefied`), by a matching tag,
or by the repository a quantized upload converts. Rows that match show an
`uncensored` line under the model name, and `--json` carries
`"uncensored": true`.

| Flag | Effect |
| --- | --- |
| (none) | Unchanged: uncensored models compete with a 10-point score penalty, because they ride on the base model's benchmark line without being benchmarked themselves |
| `--include-uncensored` | No penalty: uncensored models rank next to the originals |
| `--uncensored` | Only uncensored models, without the penalty |

The two flags exclude each other. Roleplay and NSFW fine-tunes keep their
penalty in every mode, since they are not general-purpose models.

An abliterated model has no benchmark run of its own, so its score is the one
of the model it derives from (shown as `estimated`), and abliteration usually
costs some quality. Treat the rank as an upper bound.

The prebuilt index lists the most downloaded and trending repositories, and an
abliterated fine-tune is rarely one of them. With either flag whichllm
therefore searches Hugging Face by name (`uncensored`, `abliterated`,
`heretic`, `dolphin`) and adds what it finds to the catalog before ranking. If
the search fails it ranks the catalog it has. `--live` and index builds run
the same search.

`whichllm bench` and `whichllm run` run the same search when the model name
is an uncensored one, so `whichllm bench huihui-ai/Qwen3-8B-abliterated` works
although the index does not list it. `scripts/bench_uncensored.py` ranks the
uncensored models for this machine and measures each one with `whichllm bench`
(`--dry-run` shows the plan, `--yes` allows the downloads). It writes a table
plus JSON and CSV files of estimated and measured tok/s.

## Profiles

The ranker detects specialization from repository names, and image support
from the Hub's `image-text-to-text` tag. A profile decides which models are
eligible, and `coding`, `math` and `vision` also rank on benchmarks for that
task: Artificial Analysis's SciCode, Terminal-Bench, LiveCodeBench and
FrontierCode for coding, AIME 2025 for math, and MMMU-Pro plus a curated
vision index for vision. Those results are put on the same 0-100 scale as the
general score, so a model without them keeps its general score. JSON rows
say which one was used in `benchmark_basis`.

| Profile | Behavior |
| --- | --- |
| `general` | Excludes coding, vision, and math-specialized names |
| `coding` | General models plus coding-specialized names (excludes vision and math names), ranked on coding benchmarks where they exist. A code-tuned model without coding results gets a 2-point edge over an otherwise equal general one |
| `vision` | Models that accept images: vision or multimodal names, and natively multimodal models tagged `image-text-to-text` (Gemma 3/4, Qwen3.5/3.6) |
| `math` | General reasoning models plus math-specialized names (excludes coding and vision names) |
| `any` | Keeps all recognized model types and includes VLM candidates |

Pretrain-only (base) checkpoints are never recommended in any profile: names
ending in `-Base` or `-pt`, checkpoints whose publisher ships an instruct
version derived from them (`Qwen2.5-7B` for `Qwen2.5-7B-Instruct`), and
quantized uploads of those. Neither are speculative-decoding draft heads
(DFlash, `-draft` uploads), which only run next to their target model, or
diffusion language models such as DiffusionGemma, which llama.cpp, LM Studio
and Ollama do not run as chat models.

Non-GGUF checkpoints are only considered on Linux with an NVIDIA GPU, and
only where the weights fit in GPU memory, on one card or split evenly over
several, since vLLM and SGLang serve them from there. An MoE past one card's
VRAM also counts when SGLang can page its experts in from RAM, which takes
BF16, FP16, FP8, AWQ, GPTQ, NVFP4 or MXFP4 experts and room to pin every
expert in RAM (about half the RAM under WSL). NVFP4
and FP8 checkpoints also need compute capability 8.0 or newer (Ampere), since
vLLM serves them through its Marlin kernels there. An NVFP4 pick on a GPU
older than Blackwell carries a note that it runs through weight-only FP4
kernels rather than native FP4.
