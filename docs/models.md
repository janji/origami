# Models

Origami runs four families of mixture-of-experts models, all with one engine and all from GGUF files. All measurements on this page come from one Mac: an M2 Pro with
32 GB of memory on macOS 26. No other Mac has run Origami yet.

| Model | What Origami reads | Status |
|---|---|---|
| Qwen3.8-Flash-Next | GGUF files as they are (n-gram table included); the build's vision projector for images | Text, and images with the projector beside the files. New engine in 3.7.0: until 3.6 it ran from MLX 4-bit folders. |
| GLM-5.3-Flash | GGUF files as they are; FP8 or BF16 safetensors after a one-time conversion to GGUF | Newer. Text only. Slow on 32 GB. |
| DeepSeek-V4.1-Flash (1017 and 1214) | GGUF files as they are (Engram included); the build's vision projector for images | Newer. Text, and images with the projector beside the files. Slow on 32 GB. |
| NemoChonk (Mistral 5 Nano 95B and Flash 422B) | GGUF files as they are; the build's vision projector for images | Newer. Text, and images with the projector beside the files. |

Every file linked on this page is published under its publisher's license; the README lists them
([Model licenses](model-licenses.md)).

`origami inspect <folder or file>` shows what a model folder or GGUF holds and what Origami would do with it.

A model's identity is its files on this Mac: their path, size and dates, and its tokenizer and chat template files.
Moving, renaming or rewriting the files, or editing `chat_template.jinja` or `tokenizer*.json`, makes it a new model to
Origami, whose usage counts, hot copy, tuning and saved prompts start over. A hard link made to a file or removed, or a
change of its permissions, keeps the identity, and so does a drive macOS numbers anew when it is attached again: Origami
keeps the change time and drive number it first saw while the file's size and modification and creation times stay
(`file-stamps.json` in the data folder).
`origami inspect --family <file, folder or owner/repo>` does the same from the file headers
alone: whether the checkpoint runs, converts or is refused, and why.

## What each published format becomes

From the file headers alone (`origami inspect --family`, the same function `origami model add` and the dashboard's
Add use), every published build of the three models falls into one of four classes:

- **native**: read as stored, nothing converted;
- **quantized once**: full-precision weights (BF16, F16, F32) quantized the way the format's own reference
  conversion does it (GLM: DwarfStar's GGUF plan), and already quantized weights kept as stored. No weight is
  quantized twice;
- **lossy**: some already-quantized weights are quantized a second time onto another grid. `origami model add`
  names what goes onto what and its measured cost, and converts only with `--lossy` (or a yes at its question); the
  dashboard's Add shows the same line and asks;
- **refused**, with the reason.

| Model | Format | Class | What happens |
|---|---|---|---|
| Qwen3.8-Flash-Next | GGUF, any type the ggml kernels read, whole or pruned to fewer experts | native | |
| | GGUF with Hadamard rotations folded in, or a type no kernel reads (TQ, I8) | refused | rotations not undone; no kernel |
| | any safetensors (MLX, NVFP4, FP8, BF16, GPTQ, AWQ, EXL3, …) | refused | since 3.7.0 Qwen runs from GGUFs only; the message names the build to download |
| GLM-5.3-Flash | GGUF, any type the ggml kernels read | native | |
| | BF16 safetensors | quantized once | to a GGUF: Q2_K experts (`--expert-bits 4` or `8`: Q4_K, Q8_0), Q8_0 dense |
| | FP8 E4M3 with block scales (official) | lossy | FP8 re-quantized: experts to Q2_K (or Q4_K, Q8_0), dense matrices to Q8_0 |
| | GGUF in NVFP4 or raw I8, split by layer, missing parts | refused | no kernel; incomplete |
| | MLX, NVFP4, compressed-tensors, MXFP8, quark, EXL3 safetensors | refused | the converter reads FP8, BF16, F16 and F32 only |
| DeepSeek-V4.1-Flash | GGUF, any type the ggml kernels read (Engram table included) | native | |
| | GGUF of forks' own types (104, 107, 143, 1010–1012), without an Engram table, or a LoRA adapter | refused | no kernel; incomplete; not a model |
| | any safetensors (FP8, BF16, compressed-tensors, EXL3) | refused | no DeepSeek safetensors converter; its GGUFs run as stored |

So every popular build that runs at all runs native, except GLM's safetensors checkpoints. On the Hub survey of 2026-11-25 (180
repos, headers only), 22 of Qwen's 196 GGUF models are refused (16 with Hadamard rotations); GLM's 144 readable GGUF models and
DeepSeek's 58 are native, GLM's BF16 checkpoints (3) are quantized once and its FP8 ones (2) lossy.

## The builds `origami setup` offers

`origami setup` offers, for each model, the builds below (`Sources/origami/VettedBuilds.swift`, the one list a release
updates). Only builds Origami has loaded and scored are listed. Speeds are not: they depend on the Mac and its drive
([What to expect](performance.md#what-to-expect) has measured ones). "Pinned" means setup checks each file
against the SHA-256 recorded when it was first downloaded; the others are checked against the Hub's own SHA-256.

| Model | Build | Download | Score (Origami version) | Recommended |
|---|---|---|---|---|
| Qwen | GSQ-RCO IQ3_S (ISTA-DASLab), all 512 experts, with its vision projector, native, pinned | 84.5 GB | B2: 11 of 12 (3.7.0, exact, high effort), with a larger n-gram table than this download's; with its own only the levels that take shortcuts were scored ([Quality dial](#quality-dial)) | yes, from 32 GB |
| GLM | UD-IQ3_XXS (Unsloth), native, pinned | 120.4 GB | B2: 12 of 12 (3.1.8.3, exact, high effort) | yes, from 32 GB; offered, not downloaded by default |
| | UD-Q4_K_XL (Unsloth), native | 199.7 GB | 10 of 14 checkable tasks (3.1 development build, exact) | |
| DeepSeek | GSQ-RCO IQ2_XXS (ISTA-DASLab), the 1017 release, native, pinned | 248.8 GB | B2: 10 of 12 (3.1.8.3, at the dynamic level) | yes, from 32 GB; offered, not downloaded by default |
| | GSQ-RCO IQ2_XXS with a Q3_K Engram (AtomicChat), the 1214 release, with its vision projector, native, pinned | 223.9 GB | B2: 12 of 12 (3.3.8, exact) | yes, from 32 GB (DeepSeek's newer release; reads images); offered, not downloaded by default |
| Mistral 5 Nano | GSQ-RCO IQ3_S (ISTA-DASLab), with its vision projector, native, pinned | 43.3 GB | B2: 11 of 12 (3.7.1, exact, high effort) | yes, from 32 GB; offered, not downloaded by default |

B2 is the 12-task set of `Tools/bench/quality_tasks.py`; the 14 checkable tasks are the earlier set of 2026-11-14.
None of these builds was scored beside a higher-precision build of the same model (ROADMAP D1), so the
recommendation rests on these scores alone: the build with the best score recorded. "From 32 GB": none has run on a
smaller Mac. Memory: DeepSeek's IQ2_XXS keeps 6.2 GB in memory; the others are not measured. Sizes of the GLM and DeepSeek builds
are the Hub survey's (2026-11-25).

**Another build**, a Hugging Face repo or a file or folder, is judged from its headers by the same check as
`origami model add` ([What each published format becomes](#what-each-published-format-becomes)) before anything is
downloaded: native, quantized once, lossy (agreed to first) or refused. A repo of several GGUF builds lists them; on a terminal
you pick one by number, in a script you give it as `owner/name/<folder>/<name>` as the list names it. It is marked "not vetted" from then on.

## Qwen3.8-Flash-Next

Origami runs Qwen from a whole GGUF, as the file stores it: every tensor in its own type (Q2_K to Q8_0, the IQ types, F16,
BF16, F32), with the file's own tokenizer and chat template. Nothing is converted. `origami setup` downloads the build
above; by hand:

```sh
hf download ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF --include "IQ3_S/*.gguf" \
  --include "mmproj-Qwen3.8-Flash-Next-BF16.gguf" --local-dir /Volumes/MySSD/qwen3.8-flash-next
origami model add /Volumes/MySSD/qwen3.8-flash-next/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf --name qwen
```

- [Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) picks a type per tensor
  under a size budget; IQ3_S is 54.8 GB and its table 28.8. The second part of a build is the n-gram (PLE) table: keep both parts side by side. The table is read from
  the drive as tokens need it and takes almost no memory.
- [Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF) keeps 256 of the
  512 experts per layer (code, tool use and vision); Origami routes only to those.
- **Images** need the build's vision projector (`mmproj-…gguf`) in the model's folder or the folder above it, as for DeepSeek
  ([Serving](#serving)). Without it Qwen reads text only.
- Files with Hadamard rotations folded in are refused, with the reason.

### Coming from an MLX or NVFP4 build

Until 3.6 Origami ran Qwen from MLX 4-bit folders and converted other checkpoints to that layout. 3.7.0 runs neither: such a model
stays in `origami model list` and can be removed or deleted, and starting it says what to download instead. A low-bit variant
made with `--base <MLX model>` read its experts from a GGUF and the rest from the MLX folder; add the whole GGUF (both parts)
as a model of its own.

- `origami model replace <name> <first .gguf file>` puts the GGUF under the old name, with its settings.
- Replies are the new build's own, so they differ from the MLX build's.
- Saved prompts, usage counts and hot copies of the old folder are not used by the new build.
- Packs of experts an earlier version wrote to other drives are listed as unused in the dashboard's **Models** tab, which deletes them.

## Qwen4-35B-A3B (compatible)

Compatible, not a supported model: Origami is built and measured for the models in the table at the top. This one has the same
architecture as Qwen3.8-Flash-Next in a smaller size (40 layers, 256 experts, 8 per token), so it runs too;
`origami setup` does not offer it and its speed and answers are not measured for each release.

```sh
origami model add Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --name qwen4-35b
```

Keep both parts of the GGUF side by side, and the projector beside them for images. The whole model fits in 32 GB of memory, so
an engine that holds it there answers faster; choose Origami for it when memory is short. Its speed on 3.7.0's engine is not
measured. Its context goes up to 1,048,576 tokens ([settings](settings.md)).

## Mistral 5 Nano (NemoChonk 95B)

```sh
hf download ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF --include "*IQ3_S.gguf" --include "mmproj-*BF16.gguf" \
  --local-dir /Volumes/MySSD/nemochonk-nano
origami model add /Volumes/MySSD/nemochonk-nano/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --name nano
```

43.3 GB with its vision projector; it has no n-gram table. LM Studio's MXFP4_MOE build (55 GB) runs too, added the same way. `origami setup`
offers the IQ3_S build.

## GLM-5.3-Flash and DeepSeek-V4.1-Flash

### Get the files

Origami has run unsloth's UD-Q4_K_XL builds and, for DeepSeek, ISTA-DASLab's GSQ-RCO IQ2_XXS build (about 2 bits
per expert weight, half the size; see [Serving](#serving) for its layout). Download one with the Hugging Face CLI (`pip install -U huggingface_hub`
gives `hf`) to a drive with room, then register it under a name:

| Model | Repository | Files | Size |
|---|---|---|---|
| GLM-5.3-Flash | [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | `UD-Q4_K_XL/*` (6 files) | 199.7 GB |
| DeepSeek-V4.1-Flash | [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | `UD-Q4_K_XL/*` (9 files) | 500.7 GB |
| DeepSeek-V4.1-Flash, 2-bit | [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) | `*IQ2_XXS-0000?-of-00006.gguf` (5 files) and `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` | 248.8 GB |
| DeepSeek-V4.1-Flash-1214, 2-bit, with images | [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) | `IQ2_XXS-Engram-Q3_K/*.gguf` (7 files) and `mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf` | 223.9 GB |

```sh
hf download unsloth/GLM-5.3-Flash-GGUF --include "UD-Q4_K_XL/*" --local-dir /Volumes/MySSD/glm-5.3-flash
origami model add /Volumes/MySSD/glm-5.3-flash/UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf --name glm

hf download unsloth/DeepSeek-V4.1-Flash-1017-GGUF --include "UD-Q4_K_XL/*" --local-dir /Volumes/MySSD/deepseek-v4.1-flash
origami model add /Volumes/MySSD/deepseek-v4.1-flash/UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017-UD-Q4_K_XL-00001-of-00009.gguf --name deepseek

hf download ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF --include "*IQ2_XXS-0000?-of-00006.gguf" \
  --include "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf" --local-dir /Volumes/MySSD/deepseek-v4.1-flash-iq2xxs
origami model add /Volumes/MySSD/deepseek-v4.1-flash-iq2xxs/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf --name deepseek-2bit

hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS-Engram-Q3_K/*.gguf" \
  --include "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf" --local-dir /Volumes/MySSD/deepseek-v4.1-flash-1214
origami model add /Volumes/MySSD/deepseek-v4.1-flash-1214/IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf --name deepseek-1214
```

**DeepSeek-V4.1-Flash-1214** (DeepSeek's release of 2026-12-14) is the same model with new weights: its GGUF files load
as 1017's do, with the chat template they carry. It calls several tools in one reply and reads images (below).
ISTA-DASLab's own [1214 files](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) keep the Engram table in a
separate file that their headers do not count (5 parts, not 6), so Origami does not find it and refuses them as published;
AtomicChat's build of the same type has it inside.

The 2-bit build's replies are its own, not the UD-Q4_K_XL build's. Its card scores it equal to the original model on
AIME25, GPQA-Diamond and LiveCodeBench; Origami has not scored it. On one 32 GB Mac it needs 6.2 GB of fixed memory
(UD-Q4_K_XL: 9.2 GB), each expert takes 7–9 MiB in memory (17 MiB), and its first two replies wrote 5.6 and 5.9 tok/s
at the `dynamic` level with no hot copy yet. Its chat template takes the thinking levels `low`, `high` and `max`;
Origami gives it `medium` as 62 on the same scale.

The drive needs the files' size free, and the hot copy 20–40 GB more to start on its drive (best another one; see
Hot copy below). Then `origami serve --model glm` (or `origami model default glm`). Leave the files where they are: Origami reads
them in place.

### Serving

Serve a GGUF as it is:

```sh
origami serve --model /path/to/model.gguf     # for a split GGUF, any one of its files, or its folder
origami model add /path/to/model.gguf         # or keep it under a name (see below)
```

Origami recognises the model from the file's own metadata and uses every tensor in the type the file stores (the
GGUF types listed above), with the file's own tokenizer and chat template.

Other builds than unsloth's load the same way, including these layouts:

- **A last part named on its own.** ISTA-DASLab's GSQ-RCO DeepSeek builds share one
  `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` as the sixth part of every build. Keep it beside the parts or in the
  folder above them: Origami finds it by the split keys in its header (no link needed). `origami inspect --family
  <owner/repo>` does the same on the Hub. A file whose name in its header carries another release's number than the
  build's (`…-1017 Engram tables` beside a 1214 build) is passed over: a release changes every weight and no tensor's
  name or size, so the wrong tables would load and the model would write nonsense.
- **`split.count` 0 in a single file**, as some converters write: read as one file, as llama.cpp does.
- **A chat template that refuses a thinking level's name.** ISTA-DASLab's DeepSeek template takes `low`, `high`, `max`
  or a number from 1 to 100, and no `medium`. Such a template gets the level's number on DeepSeek's scale (low 50,
  medium 62, high 75, max 100), else the nearest name it takes, instead of failing the request.

- **Images (Qwen, DeepSeek, NemoChonk).** Keep the build's vision projector (`mmproj-…gguf`, BF16 or F32; 1 to 3.4 GB) in the model's folder or the folder above it: Origami finds it there at load ("images: read through …"
  in the log) and the model then takes images (`image_url` parts; the `vision` capability in the model
  list). For DeepSeek an image becomes up to 1,024 tokens (a 1920 x 1080 screenshot: 968); the tower runs on the GPU for a few
  seconds an image, in memory borrowed from the experts for that time. Without the projector, and for GLM, an image
  becomes the line `[an image was left out: this model reads text only]`. Asked to point at something, DeepSeek
  answers in its own markers, such as `<｜point｜>[[348,513]]<｜/point｜>` (thousandths of the picture's width and
  height), which arrive in the reply's text.
- **GLM-5.3 safetensors** (FP8 or BF16) convert once into a GGUF with 2-bit experts:
  `origami model add <folder>`; add `--expert-bits 4` or `8` for Q4_K or Q8_0 experts.
- **Context in memory or on disk.** The context stays in memory when all of it fits beside the model (with room for
  the copy a growing conversation makes), else it goes to files on the context drive (`context_dir`), which macOS pages
  like any file.
  `context_on_disk` `true` or `false` decides it instead. Replies are the same either way.
- **Hot copy.** A copy of the most-used experts (counted while serving) on a second drive, read alongside the
  model's drive. It is automatic (20–40 GB to start, grown while it pays) when the GGUF is on another drive than the data folder, built in the
  background after the first reply, attached between replies (no restart) and kept up to date as the counts change.
  `hot_copy_more` adds places on more drives.
- **Mixed-format experts.** When a model's experts come in several record sizes, the expert cache moves memory
  between the size pools based on observed reuse and read cost, at safe points. Replies are unchanged in exact mode.
- **Shared features.** Saved prompts (the end of each system prompt and of each whole prompt, so a new chat or a
  restart starts from there), `origami save`, `forget`, `prompts` and `X-Origami-Keep`, the dashboard's memory plan
  and dials (context up to the model's own maximum, quality, memory), `/v1/status`, `/v1/plan` and the quality dial
  are the same for every model. `memory_limit` sizes their expert slots.

### Low-bit experts on an exact GGUF (opt-in)

A GGUF you already serve exactly, with its routed experts read from a published low-bit
GGUF and everything else (attention, dense weights, routers, shared experts, tokenizer, DeepSeek's Engram table) from
your GGUF. Decode on these models mostly waits for expert reads, and 2- to 3-bit experts move fewer bytes per token.

```sh
origami model add <low-bit.gguf> --base <your GGUF's name> --name glm-q2
origami serve --model glm-q2
```

- The file can be a whole low-bit model (for a split one, its first part; parts without experts, such as a separate
  Engram file, are not needed) or a file of experts only. A file that covers only some layers is fine: the other
  layers keep your GGUF's experts.
- `model add` checks the pairing from headers and a few MB: the same model and geometry, every expert bank in your
  GGUF's shape and in a type Origami's kernels run, and, where the file has them, the same tokens and the same router
  values in three layers. It refuses a mismatch and says what differs. An experts-only file names no model and has no
  tokenizer or routers to compare, so `model add` says so and adds it only with `--yes`: pass it once the publisher
  says the file holds experts of the same checkpoint.
- Nothing is copied or converted: the models.json entry points at both files, and `origami model remove` removes
  only that entry. Your GGUF and its default stay exact.
- It changes replies: `status`, `doctor`, the dashboard, the server log and the request log say the model uses low-bit
  experts and from which file. The variant has its own usage counts, hot copy and saved
  prompts; your GGUF's are left as they are. Its usage counts start as a copy of your GGUF's (the router is the same),
  so its hot copy can be built from its first reply; from then on each keeps its own.
- On synthetic models the variant gives bit for bit what one GGUF with those experts in place gives.
- **GLM-5.3-Flash, measured** on one 32 GB Mac with lte-ai's experts-only `experts-q23-fp8.gguf` from
  [lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts](https://huggingface.co/lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts) (Q2_K
  gate and up, Q3_K down, layers 3–44; 110 GB) beside unsloth's UD-Q4_K_XL: 12 of 14 checkable tasks solved (exact:
  10), 92% of exact's next tokens, 1.73–1.88 tok/s with a 20 GB hot copy and 39 s to the first token.
- **DeepSeek-V4.1-Flash: no real file has been run yet**, and Origami makes no quality claim for one. Files whose
  headers pass the check include ISTA-DASLab's GSQ-RCO IQ1_M and IQ2_XXS, antirez's `DeepSeek-V4.1-Flash-Q2.gguf` and
  ggml-org's Q2_K; for GLM-5.3-Flash also antirez's `GLM-5.3-Flash-Q2.gguf` and unsloth's UD-IQ2_XXS and UD-Q2_K_XL
  (not measured). A file split into `.partNofM` pieces must be joined first.
- `origami refresh --model <variant>` rewrites the variant's experts file as well as carrying its copies and counts
  ([troubleshooting.md](troubleshooting.md#the-model-drive-got-slow)).

### Speed

These models are large, and on a 32 GB Mac most of every token's experts come from the drive, so
the time goes to reading experts, not to the GPU. The measured figures are in the
page [What to expect](performance.md#what-to-expect). Other Macs and drives will differ; a drive that has slowed down on the
model's files makes them much slower ([The model drive got slow](troubleshooting.md#the-model-drive-got-slow)). In earlier short benchmarks with Origami 2.x, `fast` (then called `faster`) kept the answers (90% and 99% of exact's
next tokens for GLM and DeepSeek) and `fastest` did not (62% and 83%, 1 of 4 answers right); neither model offers
`fastest` now (see [Quality dial](#quality-dial)).

### What is checked

- The GLM and DeepSeek kernels are checked bit-for-bit against a CPU reference computed from the dequantized
  weights, in the model-free `engine-checks`.
- An opt-in check compares the engine's logits with a reference run on a real model:
  `engine-checks --only family_reference_logits`, with `ORIGAMI_FAMILY_GGUF` (the model) and
  `ORIGAMI_FAMILY_REFERENCE` (a folder of token ids and reference logits) set. See [switches.md](switches.md).
- No stored end-to-end comparison with the models' reference implementations ships with this repository.

For DeepSeek, `exact` means Origami's own F32/GGUF execution, using every selected expert. DeepSeek's official
reference rounds activations to FP8/FP4 and uses BF16 in places, so its outputs can differ from Origami's.

## Quality dial

One setting trades replies for decode speed. `exact` (the default) gives the model's own replies. The other levels
take shortcuts: they leave out parts of the model (experts) that a reply would otherwise wait for (a lightly weighted
one that is not in memory, or one still being read), so they decode faster and reply differently. Prompts are always
read exactly, so saved prompts serve every level.

The ladder, from the model's own replies to the most shortcuts:

| Level | What it does |
|---|---|
| `exact` (default) | the model's own replies; the slowest |
| `close` | nearly the model's own replies: where the choice of an expert is close, one already in memory is used. DeepSeek only |
| `dynamic` | takes shortcuts only where the model is sure of the next word; between exact and fast |
| `fast` | takes the shortcut everywhere; replies differ slightly |
| `fastest` | the most shortcuts; replies differ most. Only where it stayed usable: Qwen and NemoChonk |

| Model | Levels offered | Measured effect |
|---|---|---|
| Qwen3.8-Flash-Next | `exact`, `dynamic`, `fast`, `fastest` | `fast` and `fastest` took 62–71% less time than exact; on the most recent 14-task check exact solved 12, `fast` 10 and `fastest` 9 |
| GLM-5.3-Flash | `exact`, `dynamic`, `fast` | `fast` took 34–42% less time, every task right (`fastest` rambled and wrote reasoning after `</think>`, so GLM does not offer it) |
| DeepSeek-V4.1-Flash | `exact`, `close`, `dynamic`, `fast` | `close` gave 98.0% of exact's next tokens (`dynamic` 93.8%, `fast` 89–91%) for 35% fewer bytes read, wrote 4.1 tokens a second against 2.8 on a drive that stalled at times, and solved 11 of B2's 12 tasks (one run); `dynamic` took about 30% less time, every task right, one reply of 14 with reasoning after `</think>`; `fast` is faster still, but got one task of 14 wrong and wrote reasoning after `</think>` twice |
| NemoChonk (Mistral 5 Nano and Flash) | `exact`, `dynamic`, `fast`, `fastest` | on Nano, `fast` and `fastest` took about 44% less time a token than exact (103 and 102 ms against 183), with no flipped word where exact was sure; of the 12-task check exact solved 12, `fast` 11 and `fastest` 12. Flash not yet measured |

On Qwen and GLM, `dynamic` stayed right on every task and was slower than `fast`; its speed against exact is not yet
published here. The evidence is short checkable tasks (answers scored right or wrong: ten short tasks and four coding
and long-form ones per model) on one Mac, an M2 Pro with 32 GB reading the models from an external SSD. Treat it as a
guide, not a guarantee.

`close` lowers the router's score of an expert that is not in memory by 0.1 before the experts are picked; the picked ones keep
their own weights. The margin is measured on DeepSeek only, so the other models run `exact` when asked for `close`.

What the shortcuts are, on Qwen, GLM and NemoChonk:

- `fast`: an expert under 10% of the routing weight is left out when it is not in memory;
- `fastest`: the `fast` skip, and an expert still being read is left out;
- `dynamic`: the `fast` skip, but only after a token the model gave at least 0.9 probability; other tokens decode
  exactly.

DeepSeek takes bigger shortcuts at the same names, because the ones above saved it no time: its `dynamic` is the
`fastest` skips after a token of at least 0.9 probability (exact after any other), and its `fast` is the `fastest`
skips everywhere.

Qwen's figures here were measured on the MLX 4-bit build that Origami ran until 3.6, not yet on a GGUF of 3.7.0. An earlier run of eight benchmark replies at 8K, without a pack, measured `fast` at 1.7× exact's decode speed
(94.8% of exact's next tokens) and `fastest` at 2.1× (90.0%, 3 of 4 answers right). On the GGUF (3.7.1 and 3.7.2, B2's 12 tasks at
high effort, one run each, on a drive that stalled at times): `dynamic` solved 9 at 8.8 tokens a second, `fast` 10 at 11.7. Four of
their five misses called another tool instead of answering from the output they had, as exact's one miss did; the fifth, on `dynamic`,
was wrong code. Exact writes 8.9 to 10.0 tokens a second on this Mac (other prompts), so `dynamic` showed no gain on Qwen.

A level a model does not offer is never refused: a request, setting or chat command naming `fastest` on GLM or
DeepSeek runs their `fast`. Usage, `X-Origami-Mode`, `/v1/status` and the request record always name the level on
the serving model's ladder.

- Levels other than exact can reply differently from run to run, since what is in memory decides which experts count.
- At every level a tool call decodes exactly from its opening marker on, so the call's name and arguments are the
  model's own.
- GLM and DeepSeek read every expert a layer routes before the layer runs, so for them every expert not in memory
  counts as late: the `late_miss skip` knob, and with it `fastest` (and DeepSeek's `dynamic` and `fast`), leaves out
  all of them but the heaviest.
- `faster`, the name of `fast` before 3.1.8, still means `fast`; `dynamic-fastest`, which DeepSeek offered before
  3.1.8, still works and runs as `dynamic`.

Choose a level:

- per request: `"origami_mode": "<level>"`, or the model name `<model>-<level>` (such as `qwen3.8-flash-next-fast`
  or `deepseek-v4.1-flash-dynamic`);
- per chat: the chat command `origami quality <level>`;
- for every request that names none: `origami config set quality <level>`.

`origami config set allow_fast false` forbids every level but exact. The dashboard, `/v1/models`, `/v1/status` and
`/v1/plan` list only the served model's levels; `/v1/status` and `/v1/plan` also report the level and the knobs that
model runs.

### Knobs

Each knob is also a setting of its own, applied on top of the level:

| Knob | What it does |
|---|---|
| `experts_per_token` 1–10 or `all` | each token uses only its heaviest experts of the ten the router picks, weights renormalised (5: 1.5× decode, 89% as exact; 7: 1.4×, 94%) |
| `tail_skip` share or `off` | drops routed experts below this share of the routing weight (the heaviest is kept); 0.1 always: 1.7×, 85% as exact |
| `tail_skip_misses_only` true/false | the tail skip drops only experts not in memory, saving the reads and keeping the free ones (with 0.1: `fast`) |
| `late_miss` `wait`, `skip` or `substitute` | an expert still being read when its layer needs it: wait (exact), leave it out (1.x's fast mode: 1.3×, 91.6% as exact), or use the in-memory expert the router scored highest instead (1.3×, 93%, but two of four answers broke) |
| `confident_above` probability or `off` | the other knobs apply only after a token the model gave at least this probability; other steps decode exactly (`dynamic`: 0.9) |

### Measuring a level yourself

Two request fields compare a level with exact:

- `"origami_return_tokens": true` puts the reply's token IDs in `usage.origami_tokens`.
- `"origami_teacher_tokens": [ids…]` forces the reply along those tokens (for example exact's reply). At each
  position the decode scores its own greedy pick against the given token, then continues from the given one.
  `usage.origami_teacher` reports `positions`, `agreed` and `first_difference`; top-1 agreement is
  agreed / positions.

The IDs are the model's raw vocabulary IDs, special tokens included, so they bypass the chat template; an ID outside
the vocabulary is refused. A teacher-forced reply is never saved to the prompt cache.

## Keeping several models

```sh
origami model add ~/Models/my-fine-tune --name tuned          # a folder, a GGUF, or a Hugging Face repo id
origami model list
origami serve --model tuned                                    # or: origami model default tuned
origami model replace tuned ~/Models/my-fine-tune-v2           # another build under the same name
```

`origami model replace <name> <folder|file.gguf|owner/repo>` (with `--base <model>` for low-bit experts, as `model add`
takes them) puts another build under a name already listed: its settings (context, quality, reasoning effort, memory
limit, hot copy size and folder), the presets and the default that name it stay. A running server keeps answering: if
it has that model loaded, it loads the new build after the current reply, else at the next request for it. What
Origami kept for the old build's files cannot serve the new one (its hot copy, saved prompts and usage counts are
keyed by those files), so `replace` lists each with its size and how to remove it: the dashboard's Models view, or
`origami cache prune` for saved prompts. A conversion is never written over the files of the model it replaces.

`--to <folder>` writes a download
or conversion there instead of `<data_dir>/models`. Removing a name never touches its files. `origami model move <name>
<folder>` moves a model's files with the server quit, as the dashboard's **Move…** does (its hot copy, counts and saved
prompts follow it); `origami relink` follows a drive that was renamed or mounted under another name. `model list` says
when a model's drive is not connected. Only `owner/repo` is taken for a Hugging Face repo, and not when `owner` is a
folder where you run the command: then both readings are printed and nothing is downloaded. A Hugging Face repo is
checked before anything is downloaded: a repo of GGUF files is refused (download the GGUF you want, then add the file),
and the drive must hold the download and, for a checkpoint Origami converts, the conversion beside it. A name already
registered for another folder is refused unless you pass `--name`. `origami setup --model <file>.gguf` makes that
GGUF the default model.

By default the server lists one model, `origami`: the setup chosen in the dashboard (its model, context, quality and
memory). Every request gets it, whatever model name the client sends, so apps that name the model their own way keep
working; a request can still ask for a quality level.

With `origami config set list_models true` the server lists every model instead, as Ollama does: the configured one
and each name from `origami model list`, with their `-<level>` ids, at `/v1/models` and `/api/tags`. A request that
names another listed model loads it in place of the running one: running requests finish, the old model's process
stops (all its memory comes back), and the new one starts, which takes as long as starting that model. One model is
loaded at a time either way. `origami serve --single-model` serves just the configured model in one process.

A request may also name a family instead of a model: `qwen`, `glm` or `deepseek` (with `-<level>` too, such as
`qwen-fast`). It goes to the default model if that is of the family, else to the model of that family added last, so a
client keeps working when the model behind it is replaced. A model registered under one of those names keeps it: an
exact name always wins. `origami model list`, the dashboard's Models view and `/v1/models` (`origami.alias` on the
model it names now) show where each alias points.

[INTERNALS.md](../INTERNALS.md) explains how the engine works.
