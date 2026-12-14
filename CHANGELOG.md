# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/), and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- Seven engine cards re-read against the releases out by December 30, Ollama
  0.40.26, Lemonade 2026.52.0, vLLM 0.36.0, TurboFieldfare 0.11.0, Strata
  0.2.46, and the current main of ds4 and ik_llama.cpp.
  - Strata runs DeepSeek V4.1 Flash again, from a 12 GB GPU and 64 GB of RAM,
    in three sizes from ISTA-DASLab.
  - Strata replaced Hy4-Flash with Hy4.1-Flash, in eleven sizes from
    ISTA-DASLab, AngelSlim and Xylolabs. Its Hy4.0 packs can no longer be
    downloaded and are gone from the card.
  - Strata has five more packs of Qwen4-35B-A3B and five more of Mistral 5
    Nano, all from ISTA-DASLab. The Qwen4 GGUF packs count RAM and VRAM
    together and leave the n-gram table on the SSD, as Strata's setup now does,
    so a 24 GB GPU no longer needs 37 GB of RAM for UD-Q4_K_XL.
  - ds4 has a Qwen4-35B-A3B pack for machines with 64 GB of shared memory. It
    no longer downloads Qwen3.8-Flash-Next, so those packs are gone. DeepSeek
    V4.1 Flash and the smallest Mistral 5 Flash now use its TQ2 files, which
    are the same size and scored better.

## [0.6.12] - 2026-12-30

### Fixed

- An AMD APU can keep the layers its GPU has no room for on the CPU, as a Mac
  already could. With the GTT known, as on Strix Halo, every model larger than
  the GPU's memory counted as CPU only, although llama.cpp splits those between
  the GPU and the CPU. `--vram` on such an APU now changes how much RAM is left
  for the CPU as well. (#357)
- A pack of an engine that brings its own models no longer counts a Mac's
  memory twice. Strata's SQ-15 of Inkling-2-Mini takes 4 GB of a GPU and 15 GB
  of RAM, so a 16 GB Mac was told it fits and got it as the first pick. It
  needs a 24 GB Mac. Strata's packs now go by the Mac sizes in its docs, or by
  its own memory rule where the docs give none, and the Qwen3.8-Flash-Next
  packs that do not stay in memory there are listed as read from the SSD. On
  other GPUs that share the system RAM the two figures are added up, and the
  memory a Strix Halo's BIOS sets aside for the GPU is counted. (#370)
- `--top` no longer changes which model comes first. A model another engine
  runs, such as Inkling-2-Mini with Strata on a 6 GB GPU, was first with ten
  rows and gone with 25, because a weak llama.cpp row of the same family further
  down kept it out. It now gets its row when it outscores that one, and the
  llama.cpp row stays below it. (#371)
- An AMD APU that gets its name from `lspci` has its GTT read too. sysfs
  names only Strix Halo, so a Radeon 680M, 780M, 880M or 890M without
  `rocm-smi` still got all of system RAM as GPU memory. On a 32 GB machine
  whose GPU can map 15.8 GB, Qwen3.6-35B-A3B at Q5_K_M (25.9 GB) was a
  full-GPU fit. (#353)
- An APU next to a card with VRAM of its own no longer takes the fit over.
  Counting the GTT made the APU the larger pool, so on a laptop with an
  RTX 4060 every model was placed and timed on the Radeon iGPU and the
  card was ignored. The APU is left out of the fit when its carve-out is no
  larger than the card's VRAM and the card's memory is faster, so Strix
  Halo still keeps the fit next to a GT 1030. (#353)
- Models from ten more makers are ranked by their GGUF files. Meta's
  Muse-Glimmer-1.5-30B, Inkling-2-Mini, Ling-3.2-air, Nanbeige4.3-33B,
  Hy4-flash, K2-Horizon, LFM3, MiniCPM5, Beam and Cohere's models were sized as
  FP16 because their makers were missing from the official list, so on most
  machines they dropped out or showed up only as a derivative. (#372)
- A DSpark or DSpine2 draft head is no longer ranked as the model it speeds up,
  such as tencent/Qwen4-35B-A3B-DSpine2-b8. (#372)
- Map Muse Glimmer 1.5's AA leaderboard score to its own model repository and
  fetch that base explicitly, so compatible quantized variants can inherit
  the score instead of being unscored. (#361)
- Qwen3.8-Flash-Next dropped out of the rankings when it left the Hub's lists,
  while uploads based on it stayed. The index build now fetches base models
  that have a benchmark score when only their uploads are listed. This also
  adds Ling-3.2-air, Nanbeige4.3-33B and gemma-4-E4B-it. (#368)
- Qwen4 uploads whose file sizes the index had not read yet could rank first
  on machines they do not fit. Their sizes were estimated without the 20.5B
  lookup table, and the ranking then took the table off anyway, so
  Qwen4-35B-Alembic-v2 was booked at 10 GB instead of 22 GB. (#368)
- An MTP head published as `mtphead-<model>.gguf` was offered as the model.
  (#368)
- `whichllm plan --json` and `whichllm upgrade --json` print only the JSON.
  Progress text came before it on stdout, so the output did not parse. (#366)
- `nan%`, `inf%` and numbers too large to hold end in a clear error for
  `--ram-budget` and `--vram-headroom`. They crashed with a traceback. (#369)
- Paged Experts no longer counts as an option on GPUs SGLang does not run on,
  such as the P40, GTX 1080 Ti and V100. FP16 rows that nothing could run
  appeared there. (#367)
- A cached index with a valid gzip header and damaged data after it no longer
  stops whichllm. Even `--refresh` could fail on it before it asked for a new
  one. (#358)
- `whichllm bench` reaches the llama-server it starts itself when `HTTP_PROXY`
  is set. Its health checks went through the proxy, so the server never counted
  as ready. A server you configure yourself still goes through the proxy. (#360)

### Changed

- The tests no longer pass a generator to `parametrize`, which pytest 10
  rejects. (#362)

## [0.6.11] - 2026-12-24

### Added

- `--ignore-disk` and `--disk-path` for `whichllm` and `whichllm hardware`.
  The disk-space fit check only read the home directory's volume, so a model
  library on another drive was ranked against the wrong free space.
  `--disk-path` measures the volume holding a given path, `--ignore-disk`
  skips the check while the RAM and VRAM checks still run, and the hardware
  panel names the volume it measured. (#339, #340)
- 59 more packs on the cards of four engines that bring their own models.
  (#352)
  - Project Maya gets DeepSeek-V4.1-Flash-1214, Hy4-Flash, Ling-3.2-air,
    Mistral 5 Nano, Inkling 2 Mini and Small, Qwen4-35B-A3B and a smaller
    GLM-5.3.
  - Abyss gets DeepSeek-V4.1-Flash-1214, Hydra-1-Flash, Hy4-Flash,
    Xing4.1-Preview, MemT-1.0-Flash, Mistral 5 Nano and a 16 GB GPU build of
    Ornith-1.5-397B.
  - Strata gets Qwen4-35B-A3B, Ornith-1.5-35B-A3B, Mistral 5 Nano, Hy4-Flash,
    Ling 3.2 Air, Inkling 2 Mini, Muse-Glimmer 1.5 30B and Swift 1.5.
  - ds4 gets Mistral 5 Nano and Flash.
  - Inkling 2 Mini now ranks on 12 and 16 GB GPUs through Strata and Project
    Maya, and Qwen4-35B-A3B's row names the engines that also run it. Several
    of the other models are not in the daily index yet, and their packs can
    only rank once they are.

### Changed

- Twelve engine cards re-read against the releases out by December 22, SGLang
  1.0.1, vLLM 0.35.0, llama.cpp 1.2.0, Ollama 0.40.25, KoboldCpp 1.127,
  Lemonade 2026.51.5, llama-modchip 4.2.0, Strata 0.2.38, Project Maya 1.2.35,
  Abyss 1.3.288, and the current ik_llama.cpp and ds4. (#350)
  - The SGLang command is now `sglang serve --model-path <repo>`. Since 1.0,
    `sglang serve <repo>` can run SGLang's own Cookbook command instead. Its
    install line takes PyTorch's CUDA 13.4 build, the one SGLang is tested on.
  - ds4's DeepSeek V4.1 Flash pack is the 1214 checkpoint, the one its script
    downloads now, and its Qwen3.8-Flash-Next packs run on Strix Halo.
  - Project Maya's GLM-5.3-Flash Maya-XS is listed for Intel Arc, as an
    experiment.
  - Abyss's GLM-5.3-Flash speeds are the ones its model cards give now, 47.4
    and 34.6 tok/s.
  - llama.cpp's release archives for macOS are for Apple silicon only since
    v1.2.0, so its card says an Intel Mac needs a source build.

### Fixed

- A GGUF whose n-gram table is in another repository no longer looks smaller
  than it is. whichllm took the table out of the memory Yanyun233's 19.6 GB
  Qwen4 Q4_K_M needs, although the file never had it, and ranked it first on
  a 16 GB M5 at 9.4 GB. The parameter count on the Hub now decides whether
  the table is inside, or the file's size when only the name gives a count.
  (#345)
- A whole Qwen4 file next to a spare copy of its table, as AtomicChat,
  dealignai and Xylolabs publish them, leaves the table on disk again. It
  counted as fully resident, and its llama.cpp command loaded the table
  twice. (#345)
- Artificial Analysis scores survive AA's move to index v5.1. v5.1 left
  most releases without an index while AA re-runs them, so since December
  19 whichllm read 15 mapped scores live instead of 48 and fell back to the
  October snapshot for the rest. Qwen3.8-Flash-Next dropped from 91.7 to
  79.3. A release with no v5.1 value now keeps its value from the last v5.0.2
  leaderboard, archived on December 18, and v5.1 values go through a line
  fitted on 19 open releases on both versions. DeepSeek V4.1 Flash 1214 and
  Nanbeige4.3-3B are mapped too. (#343)
- An index build is refused when the number of AA scores read live drops by
  more than half, so a fetch that quietly falls back shows up the same day.
  (#343)
- A layer split's speed is taken relative to the card the estimate is made
  on, the one with the most memory. It was taken relative to the fastest
  card, so when the larger card is the slower one the split was shown far too
  slow: an RTX 4060 Ti 16 GB next to an RTX 3080 got 0.47x the 4060 Ti's own
  speed for a split that reads 1.25x as fast. Qwen3.8-27B then ranked at
  Q3_K_M on the 4060 Ti alone instead of Q5_K_M across both. Two cards with
  the same memory, such as an RTX 3090 and an RTX 4090, also gave the same
  split a different speed depending on which one was listed first. (#338)
- The Context column no longer stops one step short when a model's limit is
  not a multiple of 1,024. With room for 63,488 of a 64,000-token limit it
  showed 62,464. (#336)
- GPU names match the built-in tables on whole words. An A800 SXM4 matched
  Apple's M4 and read 120 GB/s instead of 2,040, a Quadro P1000 matched the
  P100 and read 732 instead of 96, and a GTX 1650 SUPER could get the plain
  1650's bandwidth. Cards the tables leave out now get their CUDA compute
  capability from the bundled GPU database, as their bandwidth already did.
  (#341, #346, #356)
- More cards are recognized by the name their driver gives. An A40, an RTX PRO
  6000 Blackwell Workstation Edition and the 6 GB RTX 3050 laptop GPU had no
  bandwidth or compute capability, so their rows had no speed and vLLM and
  SGLang were never suggested. (#356)
- Mistral-Large-4-1T-A52B is a 1T model with 52B active. whichllm read the
  52B as its whole size and ranked it on 24 GB cards. (#356)
- LoRAs, steering vectors and weights in formats no listed engine reads, such
  as EXL3, Basalt and kaiPTQ, are left out of the index. Their size came from
  the name, so a 100 MB LoRA for Qwen4-35B-A3B ranked as the 35B model, and an
  EXL3 build was first on 6 GB cards. (#356)
- An MTP head published as "mtp-<model>.gguf" is no longer offered as the
  model when its real size isn't known yet. (#356)
- VRAM headroom can no longer give an integrated GPU more memory. One with
  2 GB of its own fell under the 2 GB cutoff once the headroom was taken out
  and was handed the system RAM, so a laptop with an 8 GB card showed 20 GB
  models as running fully on the GPU. (#342)
- SGLang is no longer suggested for MXFP4 weights, such as gpt-oss, on RTX 40
  and older cards. Since 1.0 it unpacks the experts to BF16 there, about four
  times the size whichllm estimated, and the runner that keeps them packed
  refuses those cards. vLLM is still suggested when the model fits in VRAM.
  (#351)
- MXFP4 weights are no longer ranked on RTX 20 and older cards. Both vLLM and
  SGLang need Ampere or newer for them. (#351)

### Fixed

- Two cards of the same model are detected as two GPUs on Windows (AMD and
  Intel) and on Linux for AMD cards found without `rocm-smi`. They were
  merged into one because they share a name and a memory size, so two
  RX 7900 XTX or two Arc B580 ranked as a single card. Windows now tells
  devices apart by their PnP device ID.

## [0.6.10] - 2026-12-07

### Added

- Qwen4 35B A3B and fifteen other open releases on the Artificial Analysis
  leaderboard map to their Hugging Face repos, so their live index scores
  reach the ranking. Qwen4 reads 85.2, Tencent Hy4 Flash 84.5, Ling-3.2-air
  83.0 and Inkling 2 Mini 77.3. Qwen4 had no score at all and ranked on its
  parameter count. Its official repo is always fetched now, and it shares
  Qwen3.8's lineage step, so no older Qwen's generation bonus moves. (#330)

### Changed

- Engine cards re-read for colibri 2.4.0, Strata 0.2.28, llama.cpp 1.1.1,
  Ollama 0.40.21, llama-modchip 3.4.0, KoboldCpp 1.126.2, Lemonade 2026.50.7
  and TurboFieldfare 0.10.1. (#325, #332)
  - Strata's SYCL build runs on Windows too.
  - The llama.cpp and Ollama cards give the versions Qwen4 needs, v1.1.1
    (build b12969) and 0.40.21.
  - colibri ships a linux-aarch64 archive.

### Fixed

- Artificial Analysis scores are read live again. The leaderboard page
  started listing AA's articles, whose titles name every index version from
  v4.1 to v5, so the version check saw five versions and every fetch fell
  back to the 2026-10-27 snapshot, 87 scores instead of 132. The version now
  comes from the index record, which says v5.0.2. (#331)
- `--vram`, `--bandwidth`, `--ram-bandwidth`, `--min-speed` and
  `--min-params` refuse `nan` and `inf`. `--vram nan` crashed with a
  traceback, and `--bandwidth nan` printed `nan GB/s`. (#323)
- A downloaded index that decodes but cannot be turned into models is no
  longer cached. It used to be saved first, so every later run, offline ones
  too, failed on the same file until it was deleted by hand. Such a cached
  file is now skipped. (#324)

- A GGUF that leaves Qwen3.8-Flash-Next's n-gram table out is no longer
  estimated as if the table were in it. whichllm took the table's 28.8 GB
  out of every file, up to 90% of it, so agentionai's 29.7 GB Gyro-S
  `-noPLE` file needed 3.0 GB of VRAM, and the 28.8 GB file that holds the
  table alone ranked as a model at 888 tok/s on a 16 GB GPU. A file named
  `noPLE`, or one the table would nearly fill, now counts in full, and a
  file of the table alone (`-PLE-`, a split part in an `ngram/` folder) is
  no longer a quant of the model. (#321)
- Qwen4 files whose n-gram table ships apart are counted in full (#328).
  ISTA-DASLab publishes part 1 of each split with the 20.5B table in an
  `ngram/` folder, and whichllm took a table out of its 13.4 GB IQ2_S and
  booked 1.9 GB, as it did anik-jha's 13.4 GB REAP50 file. A split file
  whose other parts are not published under its name, or a file next to a
  table file (`ngram`, `engram`, `-PLE`, a `.gguf_file`, or a shared table
  part), now stays resident whole, unless the repository marks its builds
  without the table `noPLE` as agentionai does. A split file whose part is
  the size of the table alone has exactly that part left on disk, which
  corrects Unsloth's Qwen4, Flash-Next and DeepSeek V4.1 files by up to
  50 GB. The index keeps these split parts and table files for models with a
  lookup table. (#329, #333)
- A row whose file needs a separate table file says so. The llama.cpp
  command gains `--ple` with the smallest table file at 4.25 bits or more,
  with a note on downloading it, since `-hf` fetches only the model file, and
  `whichllm run` stops with that download command instead of starting
  llama.cpp without the table. (#329)
- A parameter count read from a name like `Qwen4-35B-A3B` no longer loses
  the table a second time. Qwen counts Qwen4 at 35B next to its 20.5B table,
  while GGUF metadata counts 56.4B with it, and whichllm took the table out
  of both. The 35B uploads read 14.5B resident and 1.0B active, so a token
  read 7% of the file instead of 11%. The size in a name decides whether the
  count includes the table, and without one the routed experts do, which
  also puts agentionai's Gyro back at Flash-Next's 7.3B active. (#329)

## [0.6.9] - 2026-11-19

### Added

- An engine card for llama-modchip, a llama.cpp fork built for large MoE models
  on the CPU. Its own quant types, `FRACTAL_64` and `VQ3_64`, have type IDs
  mainline llama.cpp does not register, and standard GGUFs load too. It ships
  CPU builds for Linux and Windows and a Metal build on a Mac, and Windows has
  an opt-in CUDA build.
  `whichllm engines` now names it beside the other runners, and a ranked row
  lists it among the engines that can run that row.

### Changed

- Artificial Analysis Intelligence Index scores are read live again. AA moved
  to index v5, on another scale, and since then every fetch fell back to the
  2026-10-27 snapshot, so no new release got a live index score. v5 values are
  now converted onto the v4.3.2 scale by a line through five releases read on
  both versions, and 31 more open-weights releases on the v5 leaderboard map
  to their Hugging Face repos. Qwen3.8-Flash-Next goes from 75.4 to 91.9 and
  ranks first on a 16, 24 or 32 GB GPU with 64 GB of RAM, ahead of
  Qwen3.8-27B. Kimi K3.1 Pro converts past the top of the scale and is held at
  100. A score held at either end no longer helps put AA's per-benchmark
  results on the general scale. (#309)

- Engine cards re-read for llama.cpp 1.0.0, vLLM 0.34.0, Lemonade 2026.47.1,
  llama-modchip 3.0, Strata 0.2.16, TurboFieldfare 0.10.0, WARP 0.8.2 and
  ik_llama.cpp.
  - Strata no longer runs DeepSeek V4.1 Flash, so its three DeepSeek packs are
    gone, and its install lines carry timeouts.
  - llama-modchip 3.0 gives its own quant types their own IDs, `FRACTAL_64`
    and `VQ3_64`, and VQ3_64 no longer needs AVX-512.
  - ik_llama.cpp loads mainline FP8 (`F8_E4M3`) GGUFs and adds
    `F8_E4M3_KS` and `F8_E4M3_B128`.
  - vLLM's release wheels are ROCm 10.0 only, and Lemonade's CUDA build needs
    driver 525.60.13 on Linux or 528.33 on Windows.

### Fixed

- A row placed on the GPU no longer lists an engine that runs only on the
  CPU on that machine. ik_llama.cpp has no ROCm or SYCL build and needs
  CUDA compute capability 7.5, so on an AMD or Intel GPU, or an NVIDIA one
  older than Turing, it was listed for every GGUF row, and when installed
  the run line could name it for a row it would run on the CPU. It still
  counts for a row held in RAM. The same goes for llama-modchip, whose
  Linux install builds only for the CPU.

- A Jetson AGX Thor is detected as a GPU instead of CPU-only. Its driver names
  the GPU `NVIDIA Thor`, without the `(nvgpu)` suffix of Orin and Xavier, so
  the board matched no unified-memory marker. The T5000 module (`p3834-0008`)
  now reads as Jetson AGX Thor with 273 GB/s and compute capability 11.0, and
  another Thor module is still detected as a shared-memory GPU. (#316)

## [0.6.8] - 2026-11-13

### Added

- vLLM and SGLang have engine cards. A row of a repository's own Hugging
  Face weights (AWQ, GPTQ, FP8, NVFP4, MXFP4, INT8, BF16 and so on), which
  whichllm ranks on Linux with an NVIDIA GPU and under WSL, now names one of
  them with its command, `vllm serve <repo> --max-model-len auto` or
  `sglang serve <repo>`. vLLM comes first unless only SGLang is installed.
  Such a row had no run line before.

- A row of Hugging Face weights too big for one GPU now splits evenly over
  2, 4 or 8 GPUs with tensor parallelism, and the run line adds
  `--tensor-parallel-size N` for vLLM or `--tp-size N` for SGLang. Every card
  holds the same share and keeps its own buffers, so the smallest card in
  the group bounds the split. The speed estimate stays at a layer split's.
  (#110)

- An MoE in Hugging Face weights past one GPU's VRAM can now run with
  SGLang's Paged Experts, which keeps K of each layer's experts on the GPU
  and pages the rest in from RAM. The row shows as GPU+RAM and its run line
  adds `--enable-paged-experts --paged-experts-num-resident K
  --mem-fraction-static 0.88`. It takes BF16, FP16, FP8, AWQ, GPTQ, NVFP4 or
  MXFP4 experts and room to pin every expert in RAM, which WSL caps at about
  half the RAM. The speed is llama.cpp's for the same split, which SGLang's
  measurements match or beat at one request.

### Fixed

- A row of Hugging Face weights no longer counts as fitting with part of it
  in RAM. Its fit and speed were llama.cpp's, with experts or layers in RAM,
  though no engine whichllm names runs those weights that way. vLLM and
  SGLang keep them in VRAM, and their RAM offload streams the weights on
  every token, 2.9 to 16.6 tok/s on a 16 GB card in SGLang's own
  measurements. Such a row now shows only where vLLM or SGLang hold it, on
  the GPUs or with Paged Experts, and the model's GGUF covers the rest.

- whichllm on Windows no longer takes itself for WSL when it runs from a
  folder on a WSL share, `\\wsl.localhost\...`. There Windows resolves
  `/proc/version` to the distro's own file, which says "microsoft". So
  `whichllm engines` said Abyss and Project Maya do not run under WSL, the
  ranking left out their packs, and install hints for engines were hidden.
  Only Linux is checked for WSL now.

## [0.6.7] - 2026-11-12

### Fixed

- A pack no longer counts as fitting a PC one size too small. On a 16 GB GPU
  with 64 GB of RAM and enough free disk, the ranking named Abyss's 24G64G
  pack of Qwen3.8-Flash-Next, built for a 24 GB GPU, with the 69.9 tok/s its
  docs measured on one, and `whichllm engines` counted 8 of Abyss's 15 packs
  where 6 fit. Two things added up. Abyss's card gave each pack's memory as
  the GPU plus the memory limit the author tests with, 58 GB for a 64 GB PC,
  while whichllm counts all of a PC's RAM. And the 4% allowance for a PC that
  reports under the size it is sold as was taken off what a pack needs, also
  where the need was a measured figure and no PC size. The allowance is now
  on the machine's side. RAM or VRAM within 4% under a size PCs are sold with
  counts as that size, and a pack's need is compared as written. Abyss's
  packs give the GPU and RAM of the PC they are named for, together. Strata's
  Coder pack, which needs 33 GB of RAM, no longer counts as in memory on a
  32 GB PC that reports 31.9 GB, and reads from the SSD there as its docs say.
  Its DeepSeek V4.1 packs of 121 and 155 GB no longer count as in memory on a
  24 GB GPU with 96 and 128 GB of RAM.

## [0.6.6] - 2026-11-12

### Fixed

- whichllm starts again on a fresh install. typer 0.29.0, released on
  2026-11-09, removed the `click_type` argument that `--context-length` used,
  so `pip install whichllm` or `uvx whichllm` since then stopped at import
  with "TypeError: Option() got an unexpected keyword argument 'click_type'".
  That hit every release, 0.6.5 included. Homebrew installs, which pin their
  dependencies, were not affected. The option now uses typer's `parser`, and
  behaves the same from typer 0.15 to 0.29.1. The lower bound moves from
  typer 0.9, which no longer works with current click, to 0.15.
- The tests run every day against the newest release of every dependency,
  not only the locked ones, and a failure opens an issue.

## [0.6.5] - 2026-11-11

### Added

- An engine card for Abyss, a fork of Project Maya that runs DeepSeek V4 and
  V4.1 Flash, GLM-5.3-Flash, Qwen3.8-Flash-Next, Ornith-1.5 and
  Qwen3.5-122B-A10B on one GPU with the experts spread over VRAM, RAM and the
  SSD. It lists the 15 packs its setup installs with one command. Each of the
  author's packs is named for the PC it targets, such as 16G64G, and fits in
  memory on a machine of that size, except the two of DeepSeek V4.1, whose
  experts are partly read from the SSD there. On a 16 GB GPU with 64 GB of
  RAM outside WSL, the ranking names Abyss under Qwen3.8-Flash-Next with the
  70.7 tok/s its docs measured. Abyss ships several patch releases a day, so
  its card sets `"track": "minor"`, and the weekly upstream check lists it
  for a new minor version or once it was last checked 30 days ago.
- Project Maya's card lists GLM-5.3, the 744B model Maya runs since 1.1.57,
  with Unsloth's UD-IQ2_M pack (238.6 GB, 256 GB of RAM and VRAM together).
  MiniMax-M3.1-Flash gets its experimental Mac build.

### Changed

- The engine cards the first weekly upstream check listed are re-read against
  their sources. llama.cpp is at b12247, Ollama at 0.40.16, Lemonade at
  2026.45.3, Strata at 0.2.13 and Project Maya at 1.1.57.
- Project Maya's packs take the memory its new docs/MEMORY.md recommends for
  keeping the whole model in memory, VRAM and RAM together. Maya-S of
  GLM-5.3-Flash needs 128 GB, not the 96.5 GB of its file, and Maya-S of
  DeepSeek V4.1 needs 224 GB, not 340 GB, since the Engram tables stay on the
  SSD. Windows and AMD are no longer marked experimental. Its card tracks
  minor versions, as Abyss's does.
- ik_llama.cpp loads mainline NVFP4 GGUFs now, and Pascal and Volta GPUs work
  with some flash-attention steps on the CPU. Strata's DeepSeek V4.1 on a Mac
  reads pictures too.

### Fixed

- A PC that reports a little under the size it is sold as meets a pack that
  names that size. An RTX 5070 "12 GB" reports 11.9 GiB of VRAM, so Strata's
  packs, which need a 12 GB GPU, were refused on it with "needs a GPU with
  12 GB, the largest here has 12 GB". A "32 GB" PC reports about 31.2 GiB of
  RAM, so packs that run from 32 GB of RAM, as all of Project Maya's do, were
  refused with "needs 32 GB of RAM, this machine has 31 GB". An amount within
  4% of the size now counts, for VRAM, RAM and the two together.

## [0.6.4] - 2026-11-05

### Fixed

- A file a measurement rates as a better quant type is now a candidate even
  when its own type is below 3 bits. ISTA-DASLab's IQ3_XXS of
  Qwen3.8-Flash-Next, rated as IQ4_XS, was dropped before it was scored. On
  a 16 GB GPU with 39 GB of RAM, where it is the best of their builds that
  fits, the model only showed up through a repo that cannot run there.
- An official repo's row can take an upload's file that a measurement rates
  above its type, as that very file, with the file's rating and recipe. That
  file used to count only as its uploader's repo, whose benchmark evidence is
  inherited and weighs less. On a 16 GB GPU with 39 GB of RAM,
  Qwen3.8-Flash-Next now ranks second with ISTA-DASLab's IQ3_XXS at about
  30 tok/s, behind Qwen3.8-27B, and first with `--profile coding`.
- MLX weights no longer rank as FP16 safetensors on Linux or Windows. MLX
  runs on Apple Silicon only, and a Mac's ranking takes GGUF files, so an MLX
  repo is not a candidate anywhere. It is recognized by the Hub's `mlx` tag,
  whatever the repo is called.
- A Strata pack whose GGUFs are Strata's own pieces (its n-gram table, dense
  weights and token embeddings) no longer passes for a model. Its GGUFs
  carry Strata's own architecture, which llama.cpp does not load.

## [0.6.3] - 2026-11-04

### Added

- Engine cards describe fixed-model engines too, which run a short list of
  large MoE models from their own packs. The first are Strata, Project Maya,
  colibri, DwarfStar (ds4), WARP and TurboFieldfare. Each pack lists its
  download and what it needs in GPU memory, RAM, or RAM and VRAM together, how
  little RAM the engine gets by with while it reads experts from the SSD, and
  whether it needs a GPU that shares system RAM. `whichllm engines` lists them
  with how many of each engine's packs fit here, and says when one does not
  run under WSL, as Project Maya does not.
- The ranking includes models a fixed-model engine runs here when llama.cpp
  cannot place them. On a 16 GB GPU with 56 GB of RAM, Qwen3.8-Flash-Next with
  Strata ranks second. Such a row is scored like the others and takes its rank
  by score, with the engine and its pack named under the model. Its speed is
  what llama.cpp would reach with the same file, a floor, with the engine's own
  measurement beside it where its docs have one, and the run line gives the
  engine's launch command. When llama.cpp already ranks the model, the engine
  is named under the run lines with its command instead. `--json` rows carry a
  `pack` object, `engine_alternatives`, and the engine's command in the recipe.

### Changed

- A quant file an independent measurement placed at or above a better-known
  type takes that type's quality penalty. ISTA-DASLab's GSQ-RCO IQ3_S and
  IQ3_XXS of Qwen3.8-Flash-Next beat Unsloth's UD-IQ4_XS on perplexity in
  Strata's measurement, so they carry the IQ4_XS penalty (5%) instead of 17%
  and 18%.

### Fixed

- A model with a large lookup table, Qwen3.8-Flash-Next's n-gram table or
  DeepSeek V4.1's Engram, was counted as if every token read the table and it
  had to stay in memory. That put Qwen3.8-Flash-Next at 61.6B active
  parameters instead of about 10B, so llama.cpp's row did not fit 63 GB of RAM
  and was estimated at about 1 tok/s. The table now stays on disk the way
  llama.cpp's `--lazy-mode` reads it, needing only disk space, and only
  engines documented to do that are offered for such a model. DeepSeek V4.1's
  separate Engram GGUF no longer passes for a build of the model.
- Repos whose weights only one engine reads no longer show up as ordinary
  models in the ranking. That covers a Strata pack with no GGUF next to it,
  which ranked as a generic NVFP4 checkpoint, and a GGUF cut into
  `.gguf.part` pieces, whose small MTP draft passed for the model.

## [0.6.2] - 2026-11-04

### Added

- `whichllm engines` lists the inference engines whichllm knows, whether each
  runs on this machine and through which accelerator, and why not when it does
  not (an old GPU below an engine's CUDA build, no macOS build, no AVX2). Each
  engine has a card written from its own docs with the sources and the date
  they were checked, starting with llama.cpp, ik_llama.cpp, Ollama, LM Studio,
  KoboldCpp, Jan and Lemonade. It also shows which engines are installed,
  their version, and whether a server already answers on the engine's port.
- The run line under the ranking uses an engine that can run the top pick
  here and is already installed: a running one first, then an installed one,
  then llama.cpp. `Run #1 with Ollama (installed)` prints the Ollama command,
  with the llama.cpp command below it. When nothing suitable is installed the
  line says how to install llama.cpp. The llama.cpp installer's single
  `llama` binary gets `llama serve`, and a GGUF in one of ik_llama.cpp's own
  quants gets an ik_llama.cpp command, since mainline cannot load it.
  `--json` rows carry `engine`, `engines` and `engine_installed`, and the
  recipe gains `engine` and `command`.

### Changed

- Simulating only Apple GPUs (`--gpu "Apple M3 Max"`) treats the machine as
  macOS, so Metal and the macOS builds apply instead of the host's OS.

### Fixed

- `whichllm hardware --json` prints the hardware object as JSON, the same
  one the ranking's JSON carries, with the measured RAM bandwidth. A
  `--json` or `--markdown` given before a command such as `hardware` used
  to be ignored without a word; it now stops with an error that says where
  the flag goes. (#190)
- Jetson AGX Xavier and Xavier NX boards are detected on JetPack 5, which ships
  neither NVML nor `nvidia-smi`. When no NVIDIA tool lists a GPU, a module
  identified from the device tree becomes the GPU while its driver's device
  node exists, with system RAM (`MemTotal`, not swap) as its memory, compute
  capability 7.2, and 136.5 or 59.7 GB/s. The hardware panel says when a
  GPU came from the device tree or `nvidia-smi` instead of NVML, and
  `--json` carries `detected_by` per GPU. (#190)

## [0.6.0] - 2026-11-03

### Added

- A Context column shows the model's own limit and the longest context that
  keeps the row's fit on your hardware, such as `256k→127k` for a model that
  stays fully on the GPU up to 127k tokens. The limit comes from the Hub or
  `config.json`, and `?` marks a limit neither gives. Terminals narrower
  than 105 columns leave the column out. JSON rows carry `context_length`
  and `max_context_tokens`. (#34)
- `whichllm bench` measures a model's real decode speed, prints it next to the
  estimate and saves the result in `~/.cache/whichllm/reports/`. It runs on
  `llama-server`, Ollama, LM Studio or any OpenAI-compatible server through
  `--backend`, with the placement the estimate assumed. It asks before a
  download, stops what it started even after Ctrl+C, and saves nothing that
  identifies you.
- `whichllm report` shares a measurement. It prints the whole report, asks, and
  opens a prefilled GitHub issue that you submit yourself; whichllm sends nothing.
  `--manual` covers runtimes `bench` cannot drive, and `--print` opens nothing.
- Verified measurements raise confidence. `scripts/collect_measurements.py` turns
  issues labeled `measurement-verified` into `data/measurements.json`, and three
  `bench` runs on plain llama.cpp that agree with the estimate make that GPU
  `high` confidence. Other runtimes and `--manual` results stay reference values.
- `whichllm run` opens a verified local LM Studio GGUF artifact instead of
  downloading a second copy, with the repeatable `--lm-studio-path` option. A
  match needs the resolved repository, the exact artifact path, and every part
  of a split GGUF beside the entry file in the same library. With llama-cli
  installed the recipe's `-hf` source becomes `-m <entry part>`, and the printed
  offload hint shows the same command; otherwise the generated script opens the
  local files and keeps `huggingface-hub` only as the fallback. The files are
  checked again when they are opened — right before llama-cli starts, and inside
  the generated script after the isolated build — so a set that disappeared is
  reported and downloaded instead of crashing. A set that was already incomplete
  names the missing part, including a set whose first part is the one that is
  gone. (#20, #186)
- The whichllm index: a daily prebuilt file with the model catalog,
  `config.json` shapes for every family, published dates and merged
  benchmark scores, published on GitHub Pages. Recommendations, `plan`,
  `upgrade`, `run` and `snippet` read it instead of making hundreds of
  Hugging Face requests and scraping leaderboards, so a cold start takes
  about a second and is unaffected by rate limits. The build refuses to
  publish when quality gates fail. `--live` keeps the direct fetch, and
  `WHICHLLM_INDEX_URL` points at a mirror or turns the index off.
  GGUF repositories in the index carry their real file sizes instead of
  estimates from the parameter count (unsloth's Qwen3.5-2B Q4_K_M is
  1.28 GB, not the estimated 1.06), reused while a repository's commit is
  unchanged and fetched for up to 300 repositories a day.
- `HF_TOKEN` is sent to huggingface.co when set. A mirror in `HF_ENDPOINT`
  (hf-mirror.com and the like) gets it only over https and only with
  `WHICHLLM_HF_TOKEN_TO_ENDPOINT=1`, so a token is not handed to a third
  party by default.
- MoE expert offload. When a mixture-of-experts model does not fit in VRAM
  but its attention, shared weights and KV cache do, whichllm keeps the
  routed experts of the first N layers in system RAM, as llama.cpp's
  `--n-cpu-moe N` does, and estimates speed from what each token actually
  reads: its few active experts from RAM, the rest from VRAM. On an 8 GB
  RTX 4060 with 32 GB of DDR4, Qwen3.6-35B-A3B is the top pick at an estimated
  16 tok/s, and a 16 GB card with 64 GB of DDR5 runs gpt-oss-120b at 16 tok/s.
  On an RTX 5080 with DDR5-5600, Qwen3.6-35B-A3B at `--n-cpu-moe 15` measured
  79 tok/s against an estimate of 70. The table
  shows these fits as `GPU+RAM`, the warning names the `--n-cpu-moe` value,
  and JSON rows carry a `placement` object.
- Run recipes. Below the ranking, whichllm prints the `llama-server`
  command and LM Studio settings that run the top pick the way it was
  estimated (`--n-cpu-moe N` when experts stay in RAM, `-ngl N` for layer
  offload). `--markdown` prints it as a code block and `--json` adds a
  `recipe` object to every row. `run` and `snippet` use the ranking's layer
  split instead of always asking for every layer on the GPU.
  The LM Studio settings match LM Studio 0.4.26's model loader, and the
  Ollama note says only that Ollama picks its own split: Ollama 0.40 keeps
  MoE experts in RAM by itself and ran Qwen3.6-35B-A3B on an RTX 5080 at
  about 100 tok/s.
- `run` chats through llama.cpp's `llama-cli` when it is installed, with
  the same flags as the printed recipe, so it uses the GPU and keeps MoE
  experts in RAM. A named model is left to llama.cpp's `--fit`. Without
  llama-cli, `run` keeps using llama-cpp-python and first says that PyPI
  only ships its source: it compiles for 20 minutes or more and runs on the
  CPU only (on an RTX 5080, 22.7 minutes to the first reply).
- System RAM bandwidth is detected (Windows memory modules), estimated from
  the CPU family, or taken from Apple's unified memory, and shown by
  `whichllm hardware`.
- The index records where its scores came from: each benchmark source with
  the version or snapshot it read (live or the committed snapshot) and how
  many entries it gave. It also lists popular releases from the last 45 days
  (5,000+ downloads) that have no benchmark score: original releases by id,
  and finetunes by their base when nothing up the lineage has a score. A gap
  in the sources then shows up in the daily build log instead of in a user's
  ranking. `--json` output gains a
  `data` object with the index build time and these sources, or
  `"source": "live"`.
- The hardware panel shows the RAM free now and each NVIDIA card's PCIe link
  (`PCIe 5.0 x16`), and `whichllm hardware` measures RAM bandwidth with a
  multithreaded copy and prints it beside the figure the estimates use. All
  three are shown only; estimates do not change. `--json` gains
  `ram_available_bytes` and `pcie_generation` / `pcie_lanes` per GPU.

### Changed

- Multi-GPU fit now plans a layer split per device instead of comparing one
  combined budget. Each device pays its own runtime buffer first, the weights
  and KV cache that stay on the GPUs are assigned in proportion to what is
  left, and the part a split cannot divide (activation buffers and framework
  overhead) is reserved on the device with the most capacity. A device that
  cannot pay its own buffer stays out of the pool, so it no longer changes the
  homogeneous budget or the split speed, and one remaining card is a plain
  single-GPU fit at its full memory. Because the shares are proportional, the
  only failing case is the runtime-only part: when it does not fit any device
  after that device's runtime buffer, the split is rejected even when the pooled
  budget would have covered the estimate, the GPU part runs on the largest card
  alone, and an oversized model keeps its pooled partial offload.
  `--json` reports the per-device share under `placement.devices`. This is the
  estimator part of #189; the per-device comparison on real hardware is still
  open. (#104, #189)
- **Breaking:** `--ram-bandwidth` is now system RAM bandwidth, no longer an
  alias of `--bandwidth`. It bounds CPU-only runs, experts in RAM and
  offloaded layers; for an iGPU or unified memory it still sets the GPU's
  bandwidth, so `--vram 8 --ram-bandwidth 68` keeps working. Use
  `--bandwidth` to override a discrete GPU's VRAM bandwidth. With a
  discrete GPU present, the hardware panel says so when the flag is used.
- CPU-only speed and layers offloaded from a discrete GPU are estimated from
  RAM bandwidth instead of a size heuristic and a fixed 0.45x factor. Dense
  models spilling layers on a fast GPU are slower than before, and CPU-only
  MoE models are faster.
- `--profile coding` is no longer limited to repositories with "coder" in
  their names: strong general models such as gpt-oss, Devstral and
  Qwen3.6-27B are eligible, and a code-tuned model gets a 2-point edge over
  an otherwise equal general one. `--profile vision` includes natively
  multimodal models (Gemma 3/4, Qwen3.5/3.6) through the Hub's
  `image-text-to-text` tag, not only names with "VL".
- `--profile coding`, `math` and `vision` rank on benchmarks for that task
  instead of the general score: Artificial Analysis's SciCode,
  Terminal-Bench, LiveCodeBench and FrontierCode for coding, AIME 2025 for
  math, and MMMU-Pro plus the curated vision index for vision. Each result is
  mapped onto the general 0-100 scale through the models it shares with the
  general index, so a model without task results keeps its general score.
  The name-based 2-point edge only applies to code-tuned models with no coding
  results. JSON rows gain `benchmark_basis`, and the index gains an optional
  `task_scores` map.
- Every placement is held to one usable speed, 8 tok/s (layer offload and
  CPU-only used 4). Below it a model's quality is scaled by
  `(speed / 8) ** 0.5`, where it used to lose at most 8 points, which a
  benchmark lead easily outweighed. On a 16 GB M4 the #1 is now gemma-4-12b
  at 12 tok/s instead of Qwen3.8-27B at 4. The golden constraint for a #1
  that needs offload is replaced by one for the whole top 3.
- `--speed usable` hides models under 8 tok/s, the same speed the ranking
  holds every placement to (it was 10), and the speed column turns green
  from 8 tok/s.
- A model that fits on the largest GPU alone is no longer treated as a
  multi-GPU run, and a split's speed follows each card's bandwidth instead
  of a flat 0.7x. On two RTX 3090s, Qwen3.8-27B at Q5_K_M runs on one card at
  39 tok/s, and at Q8_0 it splits across both at 28 tok/s.
- When a newer generation of a model line ranks above an older one of the
  same size, the older one is left out and named under the table
  (`older_generations` in JSON). The 4090 top 3 was Qwen3.8-27B, Qwen3.6-27B
  and Qwen3.5-27B; it is now Qwen3.8-27B, gemma-4-31B and gemma-4-26B-A4B.
  Gemma ids such as `diffusiongemma-26B` are no longer read as Gemma 2.
- New releases that neither LiveBench nor the pinned AA index covers get a
  general score from at least three of AA's broad benchmarks, mapped the same
  way, so models such as GLM-5.3-Flash, Qwen3.8-Flash-Next and Gemma 4 12B
  are no longer unscored. On models that have both, the two agree within
  about 4 points on average.
- Aider polyglot is no longer used. Its leaderboard stopped at 2025-10 and its
  display names no longer matched any model, so it contributed nothing. The
  curated vision index no longer raises general scores (it made
  Qwen3-VL-235B's general score its vision value).
- Pretrain-only checkpoints are never recommended: `-Base`/`-pt` names,
  checkpoints whose publisher ships an instruct version derived from them
  (`Qwen2.5-7B`, `Qwen2.5-Coder-7B`, `Llama-3.1-8B`) and their quantized
  uploads. The coding top 10 used to include the base `Qwen2.5-Coder-7B`.
- The KV cache is computed per layer from each model's `config.json` instead
  of from its parameter count. whichllm reads the config for the families
  near the top of a ranking (and for the model `plan` shows), caches it for a
  week, and ranks again. GQA models were undercounted by 4-5x at long context
  (Qwen3-8B at 32K: 4.5 GiB, not 0.9 GiB), so at `-c 32k` and above some
  models no longer claim a full-GPU fit. Hybrid models such as Qwen3.6, whose
  linear-attention layers keep no K/V, now get their smaller cache. Sliding
  windows, multi-head latent attention and recurrent state are handled; an
  unrecognised layout keeps the old estimate.
- The curated benchmark snapshots (the pinned AA index, AA's name map,
  LiveBench and the vision index) moved out of Python into JSON files in
  `src/whichllm/data/`. Each records the date it was read, and every AA
  entry says whether it came from an AA model page or is a hand estimate.
  `scripts/import_livebench_csv.py` now writes the LiveBench file itself.
  Scores are unchanged.

### Fixed

- On Windows, the llama.cpp commands `whichllm run` prints quote a path the
  way cmd.exe and PowerShell read it. A local LM Studio file used to show as
  `-m 'C:\...\model.gguf'`, which cmd.exe passes on with the quotes.
- Output redirected to a file or a pipe on Windows no longer stops with a
  `UnicodeEncodeError` in a code page such as cp932 or cp1252. Characters the
  code page lacks print as `?`.
- `--quant` with a pattern or a bare family (`Q5*`, `Q5`) is refused with the
  labels that exist. It used to match nothing and print "No compatible models
  found".
- A program named `nvidia-smi` that ignores `--query-gpu`, such as a wrapper on
  a Jetson, no longer turns into a 1 MB GPU. Only rows shaped like the requested
  CSV count. (#190)
- RTX 50 cards show CUDA compute capability 12.0, as the driver reports, instead
  of 10.0.
- `--gpu "RTX 5090 Laptop"` works, and so does the name a driver reports.
  `Laptop` was unknown, `GeForce RTX 5090 Laptop GPU` silently simulated the
  desktop card at twice the bandwidth, and `RTX 5090 Max-Q` became an RTX A5000.
- Speed estimates for dense GGUF models on a GPU are fitted to 379 published
  llama.cpp results on 194 GPUs, from 2 to 131 GiB. They ran about 30% low. With
  each GPU held out of the fit, the median error is 9% and 90% of runs land
  within a third, against 33% and 50% before. Decode time is the file read at
  96% of memory bandwidth plus 2.4 ms per token, with a factor per vendor, lower
  factors for older designs and Apple's Ultra chips, and a 1,100 GB/s ceiling on
  HBM cards. The quant makes no measurable difference. MoE and CPU estimates
  keep their own calibration.
- The 36 GB M4 Max and M5 Max and the 36 and 96 GB M3 Max use the bandwidth of
  their cut-down memory bus. They were listed a third too high.
- Speed confidence follows the published runs instead of being `medium` almost
  everywhere. A dense GGUF with a known file size, all on an NVIDIA GPU from
  Pascal on, a desktop RDNA Radeon or Apple Silicon is `high`, with a range of
  0.75x to 1.30x. On Intel, GCN Radeon, NVIDIA before Pascal, HBM and laptop GPUs
  it is `low`. A dense GGUF split across identical cards moves from `low` to
  `medium`. At least 90% of the runs at each level fall inside its range.
- CPU speed estimates for dense GGUF models are fitted to 255 LocalScore results
  on 138 CPUs. They ran at about half the real speed. On desktop CPUs the median
  error is now 12%, with 97% of runs inside the `medium` range. The CPU share of
  a layer split uses the same rate, which a published `-ngl` sweep backs. Without
  a GPU, Xeon, EPYC and Threadripper are `low` confidence. MoE estimates on the
  CPU keep their own calibration.
- An older generation keeps its own row only when it outscores the newer one by
  more than 2 points. Any lead at all used to keep it listed.
- A derivative that claims under a tenth of its base model's parameters no longer
  ranks. No quant shrinks a model that far, so these are heads, broken counts or
  misread names, and one listed at 14,000 tok/s on an 8 GB Mac.
- GGUF files too small for the quant on their label no longer count as the model.
  A 4.7 GB LoRA named `F16` passed for a 27B model at 7 tok/s on the CPU. Files
  with `MTP` in the name stay, since most are whole models.
- `8bit` and `2.9bpw` in a repo name no longer read as a size of 8B and 2.9B.
- Recipes for unsloth's dynamic quants and Bartowski's XL files work. A label
  like `UD-Q4_K_XL` lost its suffix, and the Hub answers 400 to
  `llama-server -hf repo:Q4_K`.
- Quant rates come from 5,000 real GGUF files instead of nominal bits. A repo
  the index has not sized yet was estimated too small: Q4_K_M by 9%, Q3_K_M by
  13%, Q2_K by 22%.
- Labels with no rate no longer rate as a 4-bit file. IQ2_XS, Q2_K_L and the
  1-bit IQ1_M_XL lost 5% of their quality like Q4_K_M, which let a much
  smaller file win. A suffix an uploader adds now rates as its format.
- Real models with "tiny" in their name are no longer hidden: Ling-3.0-tiny,
  Granite 4.0 H-Tiny and DeepSeek-VL2-tiny. The rule was meant for CI fixtures,
  which `tiny-random` and the `-internal-testing` orgs still exclude.
- `--gpu "DGX Spark"`, `--gpu "Jetson AGX Orin"` and other simulated NVIDIA
  unified-memory GPUs no longer count as dedicated VRAM with the same amount of
  system RAM next to it.
- Pretrain-only checkpoints that the naming rules missed are no longer
  recommended: Olmo-3-1025-7B, Mistral-7B-v0.1, Gemma 2B and 7B, Gemma 2 2B,
  Llama-2-7b-hf and PaliGemma's `pt` release. Their chat release has another
  name or is not in the catalog. They ranked from #13 down on the machines
  in the golden set.
- `run`, `snippet` and `upgrade` rank the way `whichllm` does. `run` and
  `snippet` skipped the VRAM headroom, the size floor and the rule that
  prefers models with direct benchmarks, so they could pick another model
  than the one at the top of the table. `upgrade` skipped the headroom and
  ranked simulated GPUs with the default RAM bandwidth.
- An official repo is only ranked at quants its GGUF uploads carry. It could
  be recommended at a quant nobody published: Qwen3.8-Flash-Next at Q3_K_M
  was #2 on an RTX 5090 and on a 128 GB Mac, with no file to download and no
  recipe. A repo with no upload in the catalog keeps its estimates.
- Pre-quantized checkpoints are sized from their real files. NVFP4 repos
  report only part of their parameters, so they were counted at under half
  their size: Muse-Glimmer-NVFP4 is 19.7 GB and showed as a 9.5 GB full-GPU
  fit on a 16 GB card. The index now carries the real size of NVFP4, FP8,
  AWQ, GPTQ and BNB repos, and the fallback rates for `--live` and repos it
  has not reached yet are corrected.
- Fit and speed of an official repo use the real size of the GGUF file its
  recipe downloads. On a 16 GB RTX 5080, Qwen3.6-35B-A3B at Q4_K_M was
  sized at 20.2 GB and given `--n-cpu-moe 12`, but unsloth's file is
  22.1 GB; it now gets `--n-cpu-moe 15`.
- The runtime memory beyond the weights is closer to what llama-server
  allocates. The compute buffer was counted at 0.08 byte per parameter
  (2.6 GB for a 27B); llama-server used 146 MiB. With the real 13.4 GB
  file, that would have split Qwen3.8-27B at Q3_K_M across a 16 GB card,
  where it runs fully on the GPU at 55 tok/s using 12.8 GiB. Recurrent
  state (Qwen3.5 and later, Qwen3-Next, Granite 4.0, LFM2) is counted for
  llama-server's 4 default slots. Dense models now fit one quant higher
  in a few places (Qwen3.8-27B at Q5_K_M on a 24 GB card).
- GGUF variants: `run` downloads part 1 of a split file (it could pick a
  later part), and vision projectors (`mmproj`) and draft models are no
  longer listed as a model's F16, BF16 or Q8_0 variant. With real sizes, a
  variant counts only its own file or split parts: an MTP build next to the
  plain one, or Q4_0's ARM repacks, would otherwise add up (a 27B Q4_K_M at
  121 GB).
- Apple Silicon is budgeted at Metal's default GPU working set, about two
  thirds of unified memory up to 32 GB and three quarters above, not all of
  it. On a 16 GB Mac the GPU got 15.2 GB, so the #1 was a 15 GB gemma-4-26B
  build that llama.cpp would not keep on the GPU; it is now gemma-4-12b. A
  model past the working set can spill layers to the CPU within unified
  memory, and a raised `iogpu.wired_limit_mb` is detected.
- RAM bandwidth is detected on Linux from systemd's udev DMI properties,
  which need no root, and on WSL by asking Windows through
  `powershell.exe`; both fell back to a CPU-name estimate. Windows and WSL
  cache the module list for a week instead of starting PowerShell on every
  run.
- AMD shared-memory APUs on Linux (Strix Halo and others) get their BIOS
  carve-out plus the GTT the driver lets the GPU map, instead of all of
  system RAM.
- `--gpu "RTX 3060"` means the 12 GB card (360 GB/s), and `--vram` picks the
  memory variant it names. The 8 GB card's 240 GB/s was used for both, so
  the RTX 3060 archetype was a third slower than the real card.
- `run` without a model name ranks with the index's benchmark scores, as
  `snippet` does. It read only the `--live` benchmark cache, which the index
  path never writes, so its pick was ranked without any benchmarks.
- Speculative-decoding draft heads (DFlash, `-draft`) and diffusion LMs are
  never ranked. A draft's size is read from its name, so it passed for the
  full model; `google/diffusiongemma-26B-A4B-it` was recommended at Q3_K_M
  on CPU-only machines because official repos get assumed GGUF builds,
  although llama.cpp does not run it.
- NVFP4 and FP8 checkpoints need an Ampere or newer NVIDIA GPU. vLLM serves
  them through Marlin kernels there, so a Turing card no longer gets them;
  an NVFP4 pick before Blackwell notes that it runs weight-only.
- Models whose config.json keeps the expert counts under `text_config`
  are recognised as mixture-of-experts. The Hub parser only read the top
  level, so Qwen3.8-Flash-Next (180B, 10 of 512 experts per token) was
  estimated as a dense 180B at 2.4 tok/s on an M4 Max and never got its
  experts placed in RAM. Active parameters come from the config shape.
- `run`, `snippet` and `plan` resolve a model name to the model you meant.
  Among repos with the same size label the one whose parameter count was
  closest to the query used to win, and that count is often parsed from the
  label itself, so obscure uploads came first: `qwen3 8b` picked a DFlash
  draft head, `qwen 7b` CodeQwen1.5 and `gemma 3 12b` a Gemma 4 fine-tune.
  Ties now go to the closest name (a VL, Coder or `-FP8` the query does not
  mention counts against a repo), then the original over a quantized
  upload, then downloads. Draft heads and pretrain-only checkpoints come
  last unless the query names them.
- LiveBench and Artificial Analysis are combined on one scale. They used to
  be merged by taking the higher value, but LiveBench's normalization runs
  about 17 points above AA for the same models, so any model with a
  LiveBench entry outranked models only AA measures (Qwen3.6-27B scored
  83.5 from LiveBench against 61.0 on AA, while Qwen3.8-27B kept its AA
  77.8). LiveBench is now fitted onto AA's scale, the two are averaged, and
  hand-estimated entries only count for models neither source measured.
  Qwen3.8-27B now leads on 12 GB+ GPUs at default context, and
  Qwen3.6-35B-A3B with its experts in RAM is the top pick on 6-8 GB GPUs.
- Artificial Analysis scores are on one scale again. The snapshot mixed
  values from before and after AA rescaled its Intelligence Index, and
  models AA has deprecated (Kimi K2, GLM-5, ...) kept their old, roughly
  a third higher values even when the live fetch worked, so they outranked
  newer models. Every entry is re-read from AA's index v4.3.2 with new
  normalization bounds, DeepSeek V4's dated checkpoints map to their own
  repositories, and while AA reports another index version (v5.0 today)
  whichllm uses the v4.3.2 snapshot instead of mixing scales. Thanks to
  devangpratap (#195).

## [0.5.23] - 2026-10-29

### Fixed

- Trending models are fetched again. The Hugging Face API rejects
  `sort=trending` with HTTP 400, so the two trending lists were always
  skipped and newly popular repositories only appeared once they ranked by
  downloads. They now use `sort=trendingScore`. Since 0.5.22 the failing
  lists also marked every model list as incomplete, which cached it for 30
  minutes instead of 6 hours.

## [0.5.22] - 2026-10-28

### Added

- A golden ranking test set ranks a frozen catalog for 15 hardware
  archetypes and checks the results against constraints, with a
  reviewable top-pick snapshot. See CONTRIBUTING.md for updating it.

### Changed

- Ranking is about three times faster. Matching a community repo to a
  benchmark entry with the same model name used to scan every benchmark id
  for each candidate model; a name index built once per ranking replaces the
  scan. Matches and their order are unchanged.

### Fixed

- Curated recent models that still fail to load after retries (rate limits,
  server or network errors) are now reported on stderr with a count, and the
  partial model list is cached for 30 minutes instead of 6 hours. Missing or
  gated curated repositories do not shorten the cache.
- `--profile vision` and `--profile any` no longer reuse a cached model list
  that was fetched without vision candidates. Backfilling publish dates no
  longer extends the age of the model cache.
- The ranking footer shows the current benchmark snapshot month (2026-09)
  instead of 2026-05. A test keeps it equal to the newest curated fallback.
- `whichllm snippet` without a model name now prints code for the best ranked
  model that has a runnable GGUF build, as the help text promised, instead of
  the most-downloaded GGUF repository.
- `--bandwidth` / `--ram-bandwidth` help and docs now say that both set the
  selected GPU's memory bandwidth. On an iGPU or unified memory that is system
  RAM bandwidth; on a discrete GPU it does not change CPU offload estimates.
- `CONTRIBUTING.md` points at `src/whichllm/data/gpu.py` for GPU entries, the
  pre-commit Ruff hook matches the locked Ruff version, and the README
  development setup uses `uv sync --locked --dev`.

## [0.5.21] - 2026-10-19

### Fixed

- Artificial Analysis maps Kimi K2 only to Kimi-K2-Instruct and the April
  Command R+ row only to c4ai-command-r-plus. Kimi-K2-Base and the August
  Command R+ release no longer inherit their sibling's live AA score.
  Fallback snapshot values are unchanged. (#184, #188)

## [0.5.20] - 2026-10-03

### Added

- Recommendations now detect exact GGUF artifacts in the current LM Studio
  library, with repeatable `--lm-studio-path` overrides for legacy or custom
  locations. Local libraries remain read-only. (#20)

### Fixed

- Live Artificial Analysis scores replace stored AA scores even when lower or
  zero. Models absent from the live response retain their stored AA scores.
  Use `--refresh` to bypass an existing benchmark cache. (#101)
- DeepSeek V3 and V3-0324, and GLM-4.5 and GLM-4.5-Air, have separate
  Artificial Analysis mappings. (#181)
- Archived leaderboard requests honor valid `Retry-After` values with bounded
  retries. A later page's exhausted 429 retains earlier pages and warns on
  stderr. Partial results use the existing 24-hour cache; `--refresh` retries
  collection. A first-page failure still fails the source. (#180, #182)
- AMD PCI ID `1002:1586` maps to the SKU-neutral Strix Halo family name in
  sysfs and lspci fallbacks, with shared-memory classification. (#36, #154)
- Xavier names from NVML and nvidia-smi use the NVIDIA shared-memory path.
  This does not resolve a failure to enumerate any GPU. (#146)

### Changed

- Rich ranking tables show known GGUF file sizes and mark estimates.
  Estimates retain their origin through cache serialization. Missing size
  metadata for a split part makes the whole variant an estimate. (#168)
- Model cache schema 4 invalidates older caches that lack size provenance.
- CLI execution and helpers move out of the Typer facade while retaining
  command options, exact repository lookup, and help behavior. (#41, #162)

## [0.5.19] - 2026-09-20

### Added

- `-v` as a short alias for `--version`. (#159)

## [0.5.18] - 2026-09-19

### Fixed

- `plan owner/repo` fetches exact Hugging Face repository IDs outside the cached
  catalog, with errors for inaccessible repositories and insufficient metadata.
  (#163, #164)
- Model grouping preserves organization namespaces, minor versions, checkpoint
  dates, and instruction/chat variants. Only explicit quantizations follow a referenced base model; other
  derivatives keep their own identity. Ranking and JSON `family_id` values now
  distinguish these checkpoints, including when loading an existing cache. (#171)
- AMD shared-memory detection uses a recognized ROCm product SKU even when
  `Card Series` contains a generic name, preserving the reported display name
  and avoiding a 512 MB aperture being treated as dedicated VRAM. (#36)


### Changed

- Document the limits of multi-GPU weight and KV-cache placement estimates.
  (#104, #175)

## [0.5.17] - 2026-09-19

### Added

- Fetch the Qwen3.5 / Qwen3.6 / Qwen3.8 releases and the current coder line
  (`Qwen3-Coder-Next`, `Qwen3-Coder-480B-A35B-Instruct`), map them to their
  Artificial Analysis leaderboard names, and add curated index entries so they
  rank with real benchmark evidence instead of dropping out. (#24)
### Changed

- `--profile math` now keeps general reasoning models alongside math-specialized
  repos, instead of only repos with "math" in the name. (#24)
- Split ranking orchestration, scoring, filters, and variant selection into
  focused modules. (#41, #145)
- Keep cache-directory tests portable across platforms. (#149)

### Fixed

- `Qwen/Qwen3-Coder-Next` no longer reports ~33B active parameters: its 512
  expert / top-10 config fell through to the generic expert-fraction estimate,
  so VRAM and speed were computed for a much denser model than the 3B-active
  one the model card describes. (#24)
- Qwen3.8 repositories are no longer demoted as an older generation: they had no
  lineage entry, so they fell through to the generic `qwen3` pattern and scored
  a smaller generation bonus than Qwen3.5 and Qwen3.6. (#24)
- Replaced the hand-estimated curated index values for `Qwen/Qwen3.6-27B` and
  `Qwen/Qwen3-Coder-30B-A3B-Instruct` with their measured ones. Both were off by
  enough to reorder neighbouring models offline. (#24)
- Non-UTF-8 model and benchmark caches are treated as cache misses instead of
  crashing during decoding. (#160, #161)
- Apple Silicon GPU memory budgets respect the configured
  `iogpu.wired_limit_mb` value. (#152, #153)
- RTX Ada Generation laptop workstation GPUs resolve bandwidth from the GPU
  catalog without confusing mobile and desktop variants. (#144)
- Restore the README star-history chart. (#166)

## [0.5.16] - 2026-08-14

### Changed

- Split benchmark caching, fetching, indexing, lineage, lookup, and shared types
  into focused modules while preserving the existing
  `whichllm.models.benchmark` import surface. (#41, #143)
- Locked the uv and Ruff versions used by contributors and required CI checks,
  so unchanged commits are validated with the same development tools. (#150,
  #151)

### Fixed

- Generated `whichllm run` and `whichllm snippet` scripts now encode model IDs,
  GGUF filenames, and quantization types as Python literals, preventing crafted
  Hugging Face metadata from changing the generated code structure. (#147)
- Synthetic GGUF recommendations now resolve only to direct quantizations of
  the selected checkpoint, rejecting fine-tunes, merges, conflicting lineage,
  and artifacts without explicit provenance. (#155, #156)

## [0.5.15] - 2026-07-03

### Changed

- Split the oversized Hugging Face model fetcher into focused modules while
  keeping the existing `whichllm.models.fetcher` import surface. (#41, #140)

### Fixed

- Output now resolves ranked GGUF recommendations to the actual downloadable
  artifact repo and filename when the ranked base model and runnable GGUF live
  in different Hugging Face repos. (#137, #138)
- AA index scoring now uses retuned normalization bounds and a refreshed
  fallback snapshot for the reworked Artificial Analysis scale. (#101, #139)
- Invalid ranking filters such as `--top 0`, negative `--min-speed`, and
  negative `--min-params` now fail with clear errors instead of silently
  producing wrong output. (#142)

## [0.5.14] - 2026-06-29

### Added

- Added sliding-window attention metadata to model fetching and KV cache
  estimation, improving VRAM estimates for models that use SWA. (#124)
- Added curated Intel Arc Pro B70 / Battlemage G31 detection and simulation,
  including the `0xe223` PCI device ID and 32 GB VRAM / 608 GB/s bandwidth
  defaults. (#93, #136)

### Fixed

- Model and benchmark metadata fetches now request `gzip, deflate` instead of
  brotli, avoiding broken `br` responses from mirrors or intermediate servers.
  (#128, #136)

## [0.5.13] - 2026-06-25

### Added

- Added `HF_ENDPOINT` support for Hugging Face model metadata fetches, so users
  behind a mirror can point whichllm at a compatible Hub endpoint. (#128, #131)
- Added manual detected-GPU overrides for usable VRAM and bandwidth, which helps
  iGPU and unified-memory systems where automatic detection is too conservative.
  (#132, #133)
- README now points users toward safer first-run flags when they want
  full-GPU, usable-speed recommendations with extra VRAM headroom.

### Fixed

- Search terms such as `7B`, `0.5B`, and `500M` now match model parameter size
  instead of plain substrings, so `qwen 7b` no longer returns `1.7B` or
  `30B-A3B` models by accident. (#107, #126)
- GGUF sizing now treats FP16 and ternary `TQ1_0` / `TQ2_0` quant types
  correctly, avoiding underestimates for those files. (#125)

## [0.5.12] - 2026-06-18

### Added

- Default ranking tables now show memory required, estimated generation speed,
  fit type, and published date. Download counts are still available with
  `--details`.
- Added `--speed any|usable|fast` as named generation-speed filters while
  keeping `--min-speed` for exact tok/s thresholds.
- Added `--fit gpu` as a natural alias for full-GPU-only recommendations.
- Added `--markdown` / `-m` for pasteable GitHub-Flavored Markdown ranking
  tables. (#111)
- Added `--vram-headroom` and `--ram-budget` so users can avoid edge VRAM fits
  and cap partial-offload planning to available or fixed system RAM.

### Changed

- Speed color now reflects practical generation speed. `~` and `?` remain
  estimate-confidence markers instead of being the primary speed color.

## [0.5.11] - 2026-06-18

### Added

- Multi-GPU simulation for repeated `--gpu` flags, comma-separated GPU specs,
  and count shorthand such as `2x RTX 4090`. The fit model uses a conservative
  effective VRAM budget and keeps speed confidence low for split-device
  recommendations. (#113)
- `python -m whichllm` now runs the CLI entrypoint. (#116)
- `--gpu-only` and `--fit full-gpu` now filter recommendations to models that
  fit fully in GPU VRAM. `--fit any` keeps the existing behavior. (#119, #122)
- T5 lineage support so T5-family models get version-aware benchmark handling.

### Fixed

- Fixed UTF-8 decoding for cached model and benchmark data on systems whose
  default filesystem encoding is not UTF-8. (#121)
- GTX 1650 simulation now distinguishes GDDR5 and GDDR6 variants by memory
  clock instead of treating every card as the slower 128 GB/s model. (#115)
- RAM reserve logic now uses a bounded reserve formula instead of a fixed 80%
  usable-RAM cap, which avoids underestimating machines with more system
  memory. (#103)

## [0.5.10] - 2026-06-11

### Fixed

- Strong partial-offload candidates are no longer buried below weaker full-GPU
  models because the final ranking sort no longer counts full-GPU fit a second
  time after runtime-fit and speed penalties have already been applied. Light
  partial offload is penalized less aggressively, while heavy dense offload
  remains strongly discounted. (#105, #108)
- MoE partial-offload scoring now uses the active parameter working set when it
  can plausibly stay on GPU, so active-small MoE models are not penalized like
  dense models with the same total parameter count. (#105, #108)

## [0.5.9] - 2026-06-10

### Added

- MXFP4 and NVFP4 4-bit quantization support across ID/filename parsing, VRAM
  estimation, quality penalties, speed efficiency, and family grouping.
  Repos shipping these formats were previously labeled FP16 and their VRAM
  requirement overestimated about 3.5x. (#99)
- Apple M5-family entries for `--gpu` simulation. (#92)
- Kepler-era Quadro bandwidth and compute capability entries. (#75)

### Fixed

- AMD discrete GPU detection on Linux: rocm-smi names are read from the
  correct `Card Series` key, compound lspci names such as
  `Navi 22 [Radeon RX 6700/6700 XT/6750 XT ...]` resolve bandwidth, sysfs VRAM
  enriches the fallback path, and discrete cards are no longer mislabeled
  `shared memory`. Adds RX 6750 XT / RX 6700 / RX 6650 XT / RX 6600 series and
  Radeon AI PRO R9700 to the bandwidth catalog. (#61, #68)
- Community GGUF repos without `base_model` metadata (for example
  `unsloth/...-GGUF`) now inherit the official model's benchmark score by
  name matching instead of falling through to no evidence. (#94)
- GPU bandwidth detection no longer depends solely on the hand-curated
  catalog. When a detected card is missing from `GPU_BANDWIDTH`, bandwidth is
  now resolved from the bundled TechPowerUp database (dbgpu, 2824 GPUs) using
  strict name matching only: an exact normalized hit or a name plus VRAM-size
  bin, never fuzzy. Laptop / Mobile / Max-Q names can no longer inherit a
  desktop card's bandwidth, and VRAM bins written without a space
  (`RTX A2000 12GB`) are recognized. This fixes the cluster of reports where
  an uncatalogued GPU showed `BW: N/A`, was estimated at `0.0 tok/s`, and
  received oversized recommendations (#74, #98).
- Artificial Analysis Intelligence Index is fetched live again. The
  artificialanalysis.ai leaderboard migrated to the Next.js App Router and no
  longer ships a `__NEXT_DATA__` blob, so every run logged
  `AA Index fetch failed ... __NEXT_DATA__ payload not found` and silently used
  the frozen snapshot. The scraper now parses the App Router RSC stream
  (`self.__next_f.push(...)`), canonicalizes AA's variant-suffixed display
  names (`(Reasoning)`, `(high)`, ...) for mapping, and overlays live scores on
  top of the curated fallback so a successful fetch can only add coverage. The
  legacy `__NEXT_DATA__` path is kept as a secondary fallback.

## [0.5.8] - 2026-06-05

### Added

- `--context-length` now accepts shorthand values such as `64k` and `128k`.
- JSON ranking output now includes benchmark source and confidence metadata.
- Asahi Linux / Apple Silicon detection now recognizes Apple CPU and GPU names.
- Added GPU catalog coverage for `NVIDIA RTX A3000 Laptop GPU`, `RTX 3050`,
  `RTX 5060`, `RTX 5070 Ti`, `RX 9070`, and `RX 9070 XT`.

### Fixed

- A3000 Laptop 6GB systems no longer get `0.0 tok/s` / heavy partial-offload
  recommendations at the top just because bandwidth was missing.
- Windows CPU detection now falls back through PowerShell/CIM when `wmic` does
  not return a useful CPU name.
- Models that cannot hold the requested context are demoted instead of staying
  near the top of the ranking.
- Hugging Face and benchmark fetches now retry transient failures such as 429s
  before falling back or failing.
- `Error fetching models:` now includes useful detail even when the underlying
  network exception message is empty.
- Upgrade tables now show `0 GB` VRAM instead of treating zero as missing.

### Changed

- Curated registry data was split out of `constants.py` into
  `whichllm.data.*` modules.
- Troubleshooting and cache documentation now better explain disk-cache paths
  and stale fetch behavior.

## [0.5.7] - 2026-05-20

### Added

- LiveBench fallback data is now kept inline so benchmark scoring remains
  available without relying on a generated sidecar file.

### Fixed

- DGX Spark / NVIDIA GB10 is now detected as a shared-memory NVIDIA GPU when
  NVIDIA reports `memory.total` as unavailable.
- `whichllm run` now provides a Transformers `offload_folder`, avoiding crashes
  when large models need disk offload.
- Cache paths now respect `XDG_CACHE_HOME`, including ignoring relative values
  per the XDG base directory specification.
- Apple Silicon is now treated as shared memory in fit detection.
- Benchmark score fetching now runs concurrently.

## [0.5.6] - 2026-05-18

### Added

- Speed estimates now include confidence metadata and an estimated tok/s range
  in table and JSON output, so uncertain backend/model predictions are visible.
- Windows now has an AMD/Intel GPU detection fallback via
  `Win32_VideoController`, including 64-bit registry memory reads for GPUs
  where `AdapterRAM` is capped around 4 GB.

### Fixed

- MoE speed estimates now use active-parameter metadata and a
  bandwidth-scaled read floor, improving shared-memory APU estimates without
  over-promoting sparse models on high-bandwidth GPUs.
- Newer MoE model metadata now recognizes A3B-style active-parameter names.
- Ryzen AI / Radeon 890M-class Windows iGPUs are modeled as shared-memory AMD
  GPUs instead of CPU-only or tiny-VRAM discrete GPUs.
- Mixed dedicated-GPU plus shared-memory-iGPU systems no longer sum unrelated
  memory pools as one full-GPU target.
- Windows AMD GPUs no longer receive a misleading ROCm-only warning when
  Vulkan or DirectML backends may be valid.

## [0.5.5] - 2026-05-17

### Fixed

- `whichllm run` now resolves auto-picked GGUF recommendations to a real
  GGUF repository and file before launch, instead of falling back to the
  official Transformers repository. This fixes the accidental Transformers path
  for models such as `Qwen/Qwen3.6-27B`.

## [0.5.4] - 2026-05-17

### Fixed

- Strix Halo / Ryzen AI MAX systems are now modeled as AMD shared-memory APUs
  instead of tiny-VRAM discrete GPUs. `STRXLGEN`, `Radeon 8050S`,
  `Radeon 8060S`, and related names get a 256 GB/s bandwidth estimate and use
  the system shared-memory pool for fit checks, avoiding false CPU-only,
  99%-offload, and `0 tok/s` recommendations.

## [0.5.3] - 2026-05-17

### Added

- Linux Intel integrated GPU detection via `/sys/class/drm`, so Intel iGPU
  systems are no longer always treated as CPU-only.
- NVIDIA `nvidia-smi` fallback detection when pynvml is missing, NVML init
  fails, or NVML reports no devices.
- Apple-prefixed Apple Silicon simulator aliases, so `--gpu "Apple M3 Max"`
  resolves the same way as `--gpu "M3 Max"`.

### Fixed

- `whichllm run` transformers chat generation now passes tokenizer mappings
  into `model.generate(**inputs)`, fixing the `KeyError: 'shape'` crash path.
- RTX 5060 Ti bandwidth lookup now reports 448 GB/s instead of `N/A`.

### Changed

- README install guidance now prefers `uvx` / `uv tool install`.
- Removed the old marketing note from the repository and added sponsor metadata.

## [0.5.2] - 2026-05-15

### Added

- Curated vision-language benchmark source (`benchmark_sources/vision.py`):
  a 0-100 multimodal capability index (MMMU-Pro / MMBench / general
  multimodal, 2026-05) covering the Qwen3-VL / Qwen2.5-VL / Qwen2-VL /
  Llama-Vision / Phi-vision / Gemma-3 / Pixtral / InternVL3 lines.
- Benchmark snapshot date is now shown under every ranking so a stale
  recommendation is self-evident instead of silently trusted.
- Round 3 regression suite (`tests/test_r3_regressions.py`, 20 tests),
  each verified to fail when its fix is reverted.

### Fixed

- `--profile vision` generation inversion: text leaderboards do not
  score VLMs, so the only model with a direct hit was a
  two-generations-old Qwen2-VL-7B, which outranked the current
  Qwen3-VL-32B even on an 80 GB GPU. Vision models now score from the
  curated multimodal index (Qwen3-VL-32B leads at 73-76).
- Apple Silicon partial-offload speed was estimated ~3x too low: the
  flat 0.45x PCIe penalty was applied to unified memory, where spilled
  weights stay in the same high-bandwidth pool. DeepSeek-R1-class
  models on M2/M3 Ultra now report a realistic 4-15 t/s instead of
  ~1.7. Discrete GPUs keep the 0.45x penalty.
- Duplicate `Qwen/Qwen3-Coder-30B-A3B-Instruct` key in the LiveBench
  fallback (silently scored 62 instead of the intended 58, and broke
  CI lint via ruff F601).
- `ruff format` / `ruff check` are now clean across the codebase, so
  the Lint CI job passes (it was red for the entire 0.5.1 release).

### CI

- GitHub Actions updated to the Node 24 runtime (`checkout@v5`,
  `setup-python@v6`); the Node 20 actions are deprecated from 2026-06.

## [0.5.1] - 2026-05-14

### Added

- `whichllm upgrade` subcommand: side-by-side comparison of the current
  machine against potential GPU upgrades, with a verdict (worth it /
  meaningful / marginal / flat / downgrade).
- Apple Silicon support in `--gpu` flag (M1-M4 base / Pro / Max / Ultra)
  so simulator runs no longer fuzzy-match to ATI Rage Mobility-M1 and
  emit spurious AMD ROCm warnings.
- Curated LiveBench, Arena AA, and Aider benchmark source modules with
  frozen 2026-Q2 fallbacks for offline operation.
- Curated entries for reasoning / thinking lines: `Qwen/QwQ-32B`,
  `Qwen3-4B-Thinking-2507`, `DeepSeek-R1-Distill-Qwen-32B/14B` and
  `Llama-8B`.
- Frontier-model surfacing for 2026-Q2 releases that do not auto-surface
  via cardinality (Kimi-K2, MiMo, DeepSeek-V4, GLM-5, Qwen3.6/Next,
  gpt-oss, Llama-4, Mistral Small/Large, Devstral, Codestral, MiniMax,
  Granite 3.3/4.0, Olmo-3, Nemotron-3).
- VRAM-aware auto floor for `--profile general` so tiny GPUs surface
  full-GPU 3-4B picks instead of partial-offload-only 7B+.

### Changed

- VRAM estimation: KV cache scaled to 3.5 MB / billion-param / Kctx (was
  0.5 MB) so 128K contexts are realistic; MoE KV uses active*4 to model
  attention head sharing; activation overhead refined.
- Speed estimation: per-quant efficiency table, per-backend multiplier
  (CUDA 1.0, Apple 0.82, AMD 0.78, Intel 0.65), MoE active-ratio floor,
  partial-offload penalty.
- Ranking: composite family selection key replaces tier dominance;
  size_score cap 20 → 35; MoE size_score uses total params;
  `_knowledge_capacity_b` so `--min-params` no longer hides
  Qwen3-Next-80B-A3B on its 3B active.
- Benchmark merging splits frozen (OLLB v2, Arena ELO) from current
  (AA, LiveBench, Aider) with separate caps and lineage-aware recency
  demotion so stale 2024-era leaderboards stop over-rewarding older
  generations.
- httpx `AsyncClient` uses `follow_redirects=True` so case-mismatch HF
  URLs (307) no longer silently drop frontier IDs.

### Fixed

- Reject benchmark inheritance when actual params differ by more than
  2x from the family's dominant member, catching draft/MTP/abliterated
  forks that share a `family_id` with their much larger base
  (e.g. a 6.6B "imatrix-aligned" inheriting from a 158B base).
- Family grouping prefers the upstream-referenced model as the family
  base instead of the highest-downloads member, so a popular fork no
  longer overrides the official base for `family_id` assignment.
- MoE active-parameter registry corrected (gpt-oss-20b 3.6B,
  gpt-oss-120b 5.1B, MiniMax-M2 10B).
- Quality floor (≥ 20) and speed floor (≥ 1.5 t/s) drop junk Q1_0 /
  Bonsai-class attack vectors.
- 11 non-existent HF IDs removed from curated fallbacks (Kimi K2.5/K2.6,
  GLM-5-Turbo, OLMo-3-32B, Llama-3.2-8B, Codestral-25.08, Mistral-Large-3
  etc.).

## [0.4.0] - 2026-03-09

### Added

- `whichllm plan` subcommand — reverse lookup to find what GPU you need for a model
- Ollama integration examples and shell alias
- Homebrew formula for `brew install whichllm`
- VHS tape file for recording CLI demo GIF
- GitHub Actions CI/CD (tests, lint, PyPI publish)
- CONTRIBUTING.md, CODE_OF_CONDUCT.md
- Issue and PR templates
- PyPI metadata (classifiers, keywords, URLs)

## [0.3.0] - 2026-03-09

### Added

- Evidence filtering options (`--evidence`, `--direct`) in CLI and ranking logic
- A100/H100 80GB aliases to GPU simulator
- Eval benchmark integration with confidence-based score dampening
- BenchmarkEvidence with confidence-aware size interpolation
- HuggingFace evalResults as supplementary benchmark source

## [0.2.2]

### Added

- `--version` option to display package version

### Changed

- Updated demo image asset

## [0.2.1]

### Added

- Vision model support based on task profile (`--profile vision`)

## [0.2.0]

### Added

- `--status` flag to show Speed/Fit columns in output
- Published date and download count columns in display
- `published_at` backfill for ranking display
- GGUF-only backend filtering for model ranking
- Task profile support (`--profile`) for general, coding, vision, math
- GPU simulation (`--gpu`, `--vram`) for testing different hardware
- JSON output mode (`--json`)
- Rich table output with color-coded scores
- GPU detection for NVIDIA, AMD, and Apple Silicon
- HuggingFace API integration for model fetching
- Quantization-aware VRAM calculation
- Cache system with TTL (6h models, 24h benchmarks)

## [0.1.0]

### Added

- Initial release
- Basic hardware detection
- Simple model ranking with Typer CLI
