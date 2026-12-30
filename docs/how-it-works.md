# How it works

whichllm has one main job: start with the user's hardware, collect candidate
models, estimate what can run, and rank the results.

The implementation is intentionally split into small packages:

```text
src/whichllm/
├── cli.py
├── constants.py
├── data/
├── hardware/
├── models/
├── engine/
└── output/
```

## Request flow

The default `whichllm` command follows this path:

1. Validate CLI flags.
2. Detect hardware.
3. Load the whichllm index: models, shapes and benchmark scores in one file.
   With `--live`, or when no index is reachable or cached, load the model and
   benchmark caches or fetch from HuggingFace and the benchmark sources.
4. Group related model repos into families.
5. Flatten families back into rankable candidates.
6. Rank every candidate variant. On the live path, read `config.json` for the
   top families and rank again.
7. On the live path, backfill missing published dates for top results.
8. Print a Rich table or JSON.

The `plan`, `upgrade`, `run`, `snippet`, and `hardware` subcommands reuse parts
of the same pipeline.

## The whichllm index

A scheduled GitHub Actions job builds the index once a day and publishes it at
`https://andyyyy64.github.io/whichllm/index/v1/index.json.gz` (about 300 KB).
The build runs the same fetchers as a live run, plus `config.json` for every
family and published dates for every repo. It refuses to publish when a
quality gate fails: failed catalog requests, too few models or benchmark ids,
missing curated recent models, low shape coverage, or a large drop from the
previous index. A failed build leaves the last good index online.

The build also asks for base models that have a benchmark score and uploads in
the catalog but appear in none of the Hub's lists themselves, up to 60 per
build. Uploads inherit their base's score at a discount, so without the base
the model would rank too low.

GGUF repositories and pre-quantized checkpoints get their real file sizes.
The Hub's model list names the files but not their sizes, so a live run
estimates them from the parameter count, at the median bytes per parameter of
each quant across the real files in the index. One repo can still be far off:
up to 2.8x for mixed-precision quants (UD-Q8_K_XL) and small models with large
vocabularies. NVFP4 repos ran 2x low, because they report only part of their
parameters.
The build reads the sizes from each repository's detail page. It reuses the
previous index's sizes while the repository's commit is unchanged, and asks
about at most 300 repositories per build, stopping at the Hub's rate limit.
Models with a lookup table go first, then the most downloaded. A variant's size counts its own file, or the parts of
one split file. Vision projectors, draft models and files too small to hold
the model are not variants.

Each index records its benchmark sources (name, the version or snapshot read,
entry count) and the popular releases of the last 45 days that have no
benchmark score. Original releases are listed by id; a finetune or
abliteration is listed by its base, and only when nothing up its lineage has a
score. The build log prints both, so a source that silently fell
back to its snapshot, or a new model the sources do not cover yet, is visible
the day it happens. `--json` output carries the build time and sources in its
`data` object.

The client revalidates the index with its ETag every 6 hours. Offline, it
uses the cached copy of any age, and says how old it is when that is more than
three days. `--refresh` revalidates immediately. `WHICHLLM_INDEX_URL` points
at a mirror, and `WHICHLLM_INDEX_URL=off` always uses the live path.

## Hardware detection

`hardware/detector.py` orchestrates detection. Each detector is fail-safe and
returns an empty result on failure.

| Module | Role |
| --- | --- |
| `hardware/nvidia.py` | Uses `nvidia-ml-py`; falls back to `nvidia-smi`, including optional memory-clock data |
| `hardware/amd.py` | Uses `rocm-smi`; falls back to `lspci` and `/sys/class/drm` |
| `hardware/intel.py` | Detects Linux Intel iGPUs through `lspci` or sysfs |
| `hardware/windows.py` | Detects Windows AMD and Intel fallback GPUs through WMI and registry memory fields |
| `hardware/apple.py` | Uses `system_profiler` on macOS |
| `hardware/cpu.py` | Reads CPU name, physical cores, AVX2, and AVX-512 |
| `hardware/memory.py` | Reads RAM and disk free space |
| `hardware/gpu_simulator.py` | Builds synthetic GPUs for `--gpu` |

The result is a `HardwareInfo` dataclass. GPUs are represented by `GPUInfo`.

## Model fetching

`models/fetcher.py` reads the HuggingFace API and turns responses into
`ModelInfo` objects.

The fetcher combines several queries:

1. Popular `text-generation` models sorted by downloads.
2. Popular GGUF repos.
3. Recently modified GGUF repos.
4. Trending text-generation repos, with and without the GGUF filter.
5. A curated list of frontier and hard-to-find model IDs.
6. Vision candidates from `image-text-to-text` when the active profile needs
   them.

For each repository, the parser extracts:

- repo ID and display name
- parameter count
- active parameter count for known or config-detected MoE models
- architecture and context length
- license, downloads, likes, published date
- GGUF variants and file sizes
- `cardData.base_model`
- conservative HuggingFace `evalResults` values

Parameter counts can come from safetensors metadata, GGUF metadata, config
estimation, name hints, or a curated fallback table for important models with
missing metadata.

## Model shapes and KV cache

The Hub API's model listing only includes `architectures` and `model_type`
from each config, not layer counts or attention heads. After a first ranking
pass, whichllm reads `config.json` for the families near the top (up to 25 per
run), then ranks again. A quantized upload uses its base model's config, and a
gated official repository borrows the shape of a same-size upload in its
family. `plan` reads the config of the model it shows.

With a shape, the KV cache is computed per layer, as llama.cpp allocates it by
default:

- FP16 K/V for attention layers: layers × KV heads × head dim × 2 × context
- sliding-window layers sized to their window, for architectures that honour
  it (Gemma 2/3/4, gpt-oss, Cohere 2, and configs that declare sliding layers)
- the compressed latent for multi-head latent attention (DeepSeek, GLM)
- a fixed per-sequence state for recurrent layers (Gated DeltaNet in
  Qwen3-Next and Qwen3.5/3.6, LFM2 convolution, Mamba2 in Granite 4.0),
  counted for llama-server's 4 default slots: they share one K/V pool but
  each keeps its own state

On top of the K/V cache come a compute buffer (150 MB plus 0.01 byte per
parameter and 10 MB per 4K tokens) and 500 MB for the runtime. Against
llama-server on an RTX 5080 at 4K tokens, that is two to three times the
compute buffer it allocated (56 MiB for Qwen3.5-2B, 146 MiB for Qwen3.8-27B,
316 MiB for Qwen3.6-35B-A3B). The weights also count the token embeddings,
which llama.cpp keeps in system RAM (682 MiB for Qwen3.8-27B), so the estimate
stays on the safe side: Qwen3.8-27B at Q3_K_M is estimated at 14.2 GiB and
used 12.8 GiB.

Some models carry a lookup table that each token reads only a few rows of:
Qwen3.8-Flash-Next's n-gram table (`ngram_vocab_size_base` x `ple_embed_dim`,
51.2B parameters) and DeepSeek V4.1's Engram tables (`engram_num_embeddings` x
`engram_head_dim`, 196.6B). llama.cpp leaves such a tensor memory-mapped on
disk and reads the rows it needs (`--lazy-mode`, on by default for tensors over
4 GiB). whichllm counts the table toward the download but not toward VRAM, RAM
or what a token reads, so Qwen3.8-Flash-Next is about 10B active instead of
61.6B, and ISTA-DASLab's IQ3_S needs its 54.8 GB of other weights in memory,
not 83.6 GB. Only engines whose card says they read tables from disk (llama.cpp)
are offered for such a model.

Without a shape (no readable config, or a layout whichllm does not
recognise) the estimate falls back to a parameter-count heuristic. That
heuristic undercounts GQA models at long context, so use `whichllm plan` for
the exact figure.

## Caches

These caches normally live under `~/.cache/whichllm/`. If `XDG_CACHE_HOME` is
set to an absolute path, whichllm uses `$XDG_CACHE_HOME/whichllm/` instead.

| File | TTL | Contents |
| --- | --- | --- |
| `index.json.gz`, `index-state.json` | Revalidated every 6 hours | The whichllm index and its ETag |
| `models.json` | 6 hours (30 minutes if the fetch was incomplete) | Serialized `ModelInfo` data |
| `benchmark.json` | 24 hours | Combined benchmark score map |
| `shapes.json` | 7 days (1 day for missing configs) | Model shapes parsed from `config.json` |

`--refresh` bypasses the relevant cache and writes a new one after fetching.

## Benchmark sources

`models/benchmark.py` builds one score map from multiple sources. Scores are
normalized to a 0-100 scale before ranking.

whichllm separates sources into two tiers:

| Tier | Sources | Treatment |
| --- | --- | --- |
| Current | LiveBench, Artificial Analysis | Overrides frozen scores for the same model |
| Frozen | Open LLM Leaderboard v2, Chatbot Arena ELO | Kept for older coverage, capped and recency-demoted |

Current sources can use live scrapes when reachable and curated snapshots when
the upstream page shape changes. The snapshots are JSON files in
`src/whichllm/data/`, each with the date it was read:

- `aa_index.json`: the pinned AA index. Each entry is either read from an AA
  model page (its slug is recorded) or a hand estimate for a model AA does not
  track.
- `aa_names.json`: AA display names and the Hugging Face repos that carry
  their score.
- `livebench.json`: LiveBench averages, refreshed with
  `scripts/import_livebench_csv.py`, plus hand-estimated carryovers.
- `vision.json`: the curated vision index.

The month printed below rankings is the newest of their read dates.

LiveBench and Artificial Analysis both measure general ability, so they are
combined, not ranked against each other. LiveBench is mapped onto AA's
normalized scale with a fit over the models both sources measured (residual
spread about 3 points), and a model's score is the mean of the values that
measured it. Hand-estimated entries (LiveBench carryovers for models it no
longer lists, AA "peer" entries for models AA does not track) count only when
neither source measured the model.

AA's leaderboard also lists, for each model, its results on the individual
benchmarks AA runs. Each benchmark is mapped onto the general scale by
matching its mean and spread over the models it shares with the general
index. Two things come out of that:

- **Task scores** for `--profile coding` (SciCode, Terminal-Bench,
  LiveCodeBench, FrontierCode), `math` (AIME 2025) and `vision` (MMMU-Pro and
  a curated vision index for older VLMs). A model with one such benchmark has
  it averaged with its general score.
- **A general score for new releases** that neither LiveBench nor the pinned
  AA index covers yet, from at least three broad benchmarks (GPQA Diamond,
  Humanity's Last Exam, IFBench, AA-LCR, tau2-bench, Terminal-Bench, SciCode).
  On the models that have both, it lands within about 4 points of the general
  score on average and runs a few points low on the strongest models.

The per-benchmark results are read live and fall back to a committed
snapshot, `src/whichllm/data/aa_evals.json` (refresh it with
`scripts/update_aa_evals.py`).

Within Artificial Analysis, mapped live scores replace stored AA scores even
when lower or zero. The stored snapshot supplies models absent from the live
response. This does not change how scores from different benchmark sources
are combined. Use `--refresh` to bypass the 24-hour benchmark cache.

Frozen-only scores are demoted by model lineage. This prevents an older model
with a stale leaderboard score from outranking a newer generation simply because
the newer model was never added to that frozen leaderboard.

## Benchmark evidence

A model can receive benchmark evidence through several paths:

| Evidence | Meaning |
| --- | --- |
| `direct` | Exact independent benchmark match |
| `variant` | Suffix-stripped or `-Instruct` variant match |
| `base_model` | Match through HuggingFace `cardData.base_model` |
| `line_interp` | Size-aware interpolation within the same model line |
| `self_reported` | Uploader-provided `evalResults` only |
| `none` | No usable evidence |

Inheritance is rejected when the actual model size differs too much from the
reference. This catches small draft heads, MTP heads, and unrelated forks that
would otherwise borrow a larger base model's score.

## Family grouping

`models/grouper.py` groups related repos by:

1. `cardData.base_model`, when the relationship is explicitly `quantized`.
2. Normalized repository names.

The normalizer removes packaging and quantization suffixes such as `-GGUF`,
`-AWQ`, `-GPTQ`, and `-FP16`. It preserves organization namespaces, minor versions, checkpoint dates,
and instruction/chat suffixes. Models that reference a base without an explicit
quantization relationship keep their own repository identity. Quantizations of
those derived models stay with the derived checkpoint rather than its ancestor.

`family_id` reflects these checkpoint distinctions and is recomputed during
grouping, including for models loaded from an existing cache.

Within a family, the ranker evaluates all members and variants but keeps only
the best result for the final table.

## Candidate variants

For each `ModelInfo`, `engine/ranker.py` builds candidate variants:

- Existing GGUF files are evaluated by quantization.
- Extreme low-bit GGUF variants are skipped unless explicitly requested with
  `--quant`, or unless a measurement in `data/quant_quality.json` rates the
  file as a better type.
- Official safetensors-only repos can receive synthetic GGUF estimates for
  common community conversions such as `Q4_K_M`, `Q5_K_M`, `Q6_K`, and `Q8_0`.
  When the catalog has a GGUF upload of the repo that the recipe would
  download, and the index knows that file's real size, the variant takes it:
  unsloth's Qwen3.6-35B-A3B at Q4_K_M is 22.1 GB, not the 20.2 GB the
  parameter count gives. When uploads exist, only the quants they carry are
  ranked, so a pick has a file behind it. A repo with no upload in the catalog
  keeps the estimates, and its row has no recipe. An upload's file with a
  measured rating is offered too, bound to that upload, so the rating and the
  recipe are that file's and not another upload's of the same quant.
- Pre-quantized repos such as AWQ, GPTQ, FP8, and BF16 are not given synthetic
  GGUF variants.
- MLX repos, which the Hub tags `mlx`, are never ranked. MLX runs on Apple
  Silicon only, and a Mac's ranking takes GGUF files.

Apple Silicon and CPU-only rankings are restricted to GGUF candidates for
runtime stability. Linux with NVIDIA can also rank non-GGUF AWQ/GPTQ/FP16/BF16
repos. vLLM and SGLang serve those weights and keep them in VRAM, so such a
row counts in three cases.

- The weights fit on one GPU.
- They fit split evenly over 2, 4 or 8 GPUs with tensor parallelism. Every
  card holds the same share and keeps its own buffers, so the smallest card
  in the group bounds the split. The speed estimate stays at a layer split's
  and leaves out what reading the shares at once gains.
- An MoE in a format SGLang pages fits with its Paged Experts on one GPU. K
  of each layer's experts stay on the GPU, K taking what SGLang's static
  budget (0.88 of the GPU's memory) leaves after the rest of the weights,
  the KV cache and the CUDA context. Every expert stays in pinned RAM, which
  WSL caps at about half the RAM. The speed is llama.cpp's for the same
  split, which SGLang's measurements match or beat at one request.

Their RAM offload streams the weights on every token, far slower than
llama.cpp's split of the model's GGUF, which covers every other case.

## Ranking

For each candidate variant:

1. Estimate memory.
2. Check whether it can run.
3. Estimate tok/s and attach speed confidence/range metadata.
4. Resolve benchmark evidence.
5. Compute a quality score.
6. Keep the best variant for the model family.

The final sorting key stays close to the displayed quality score, with a small
direct-benchmark bonus and a CPU-only penalty. Full-GPU candidates are already
favored inside the score through the runtime-fit and speed adjustments, so the
sort key does not add a second full-GPU bonus.

See [Scoring](scoring.md) for the score details.

## Output

Output is split by surface:

- `output/ranking.py` renders hardware panels and recommendation tables.
- `output/json_output.py` renders ranking, `plan`, and `upgrade` JSON.
- `output/plan.py` renders `plan` tables.
- `output/upgrade.py` renders upgrade comparison tables.
- `output/display.py` re-exports those functions for older imports.

Normal ranking tables show memory required, estimated generation speed, fit
type, and published date. `--details` switches to download-oriented metadata.
Speed color is based on absolute usability, while `~` marks estimates with a
range and `?` marks low-confidence, backend-sensitive estimates.
