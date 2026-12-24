# Origami

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo-light.png">
    <img src="docs/images/logo-light.png" width="660" alt="Origami: a paper crane over the name, drawn in characters">
  </picture>
</p>

Origami runs mixture-of-experts language models that are much larger than your Mac's memory, on Apple Silicon.
The idea: in these models each token uses only a few "experts" out of hundreds. Origami keeps the always-used
weights in memory and reads each token's experts from the SSD as they are needed, with a cache, read-ahead and
fused Metal kernels to make that fast. Qwen3.8-Flash-Next's 105 GB checkpoint runs on a 32 GB Mac: about 13 tokens a
second, and a 1,800-token prompt answered from nothing in about 11 seconds ([what to expect](#what-to-expect)).

It is one native binary (Swift and Metal, no Python, no MLX) with a local server that speaks the OpenAI, Anthropic
and Ollama APIs, and a dashboard in the browser.

**New here?** Start with [the guide](docs/guide.md): install, first run, every feature in short, and what is planned.
The current release is 3.6.0 ([what changed](CHANGELOG.md)).

![The dashboard's Now tab: the paper crane drawn in characters, the model, its writing speed with a bar for each of the last replies, where the last request's time went, where experts were read from, memory, health and the requests](docs/images/dashboard-now.png)

*The dashboard's Now tab for Qwen3.8-Flash-Next on an M2 Pro with 32 GB (Origami 3.3.4.1), in the middle of an agent's
working day: a 61K-token conversation, every turn reusing its saved prompt. The page is the real one, filled from the
server's status as recorded on 2 December 2026. More pictures
[below](#the-dashboard).*

## What it does

- **Runs models larger than memory.** The always-used weights stay in memory; each token's experts are read from
  the SSD as they are needed, with a cache, read-ahead and fused Metal kernels.
- **Reads prompts fast.** A prompt uses nearly every expert once: Origami reads whole layers ahead while the GPU
  works, from the hot copy and the model's own file at once, and runs every row of the prompt through the same
  fused kernels. From 3.3.1 some of those kernels follow [Splash](https://github.com/paperniuk/splash)'s
  ([next to other engines](#next-to-other-engines)).
- **Sets itself up.** `origami setup` walks a new Mac through everything, one question at a time: vetted builds of
  each model with their size, memory and score, the drives, the hot copy, memory and context, starting at login,
  and a first test request. Return at each step gives a working server.
- **Exact by default.** At `quality exact` replies are the model's own. Faster levels and low-bit experts are
  opt-in, measured on checkable tasks, and named in the status, the dashboard and the logs. Speculative decoding
  (NemoChonk, DeepSeek, Qwen) is opt-in too, and exact: the same tokens as plain decoding.
- **A hot copy.** While it serves, Origami copies the experts it misses most to the fastest drive with room and
  keeps that copy following what you use.
- **Shorter long texts, when a request asks.** A small second model picks the parts of a long tool result or document that
  matter for the question, and the model you chose reads only those: on an M2 Pro a 16K-token prompt got its first word
  after 34 s instead of 91 on Qwen. Not exact, off by default ([how](docs/integration.md#shorter-long-texts)).
- **Saved prompts.** Follow-ups and repeated prompts reuse the model's saved state, also after a restart, so only
  the first read of a long prompt is slow.
- **Three APIs, one server.** OpenAI (chat completions and Responses), Anthropic and Ollama, with streaming, tool
  calls, JSON mode with a schema, images (Qwen, DeepSeek, NemoChonk) and thinking controls.
- **A dashboard in the browser.** Live speed and why a request was slow, memory, drives, models and files, the
  settings as dials that show what this Mac's memory makes of each move, every other setting explained in its
  Advanced view, and presets to switch between sets of settings.
- **Memory that fits your Mac.** An automatic limit that gives way when macOS is short of memory and climbs back;
  `origami tune` measures this Mac's fastest limit.
- **Several models on one port.** Load and switch between them by name; requests wait in a queue.
- **Looks after the drive.** Measures each drive's speed, tells you when the model's drive reads slowly and
  rewrites its files in place (`origami refresh`), and carries on by itself when a drive is replugged.
- **Low-bit experts, opt-in.** A published 2- or 3-bit experts file can stand in for the model's own experts
  (`origami model add <experts.gguf> --base <model>`, or a choice in `origami setup`): more experts fit in memory and
  replies come faster, and the status, the dashboard and the logs say that replies differ from the model's own.
- **Tells you about updates.** Once a day it looks on GitHub for a newer release and says so on the dashboard and in
  `origami status`; `origami update` prints the commands. It installs nothing by itself.
- **Tools for the rest.** `doctor` says what to fix, `bench` and `report` measure your Mac, `verify` checks the
  copies, `refresh` rewrites a slowed drive's files, `service install` starts it at login.

## Supported models

| Model | What Origami reads | Status |
|---|---|---|
| **Qwen3.8-Flash-Next** | MLX 4-bit builds; bf16, FP8, NVFP4 and GGUF checkpoints after a one-time conversion; published low-bit expert files (GGUF) on the 4-bit model, as they are | Mature: the main, most-tested path. Text and images. |
| **GLM-5.3-Flash** | GGUF files; FP8 or BF16 safetensors after a one-time conversion | Newer. Text only. Slow on 32 GB. |
| **DeepSeek-V4.1-Flash** (1017 and 1214) | GGUF files | Newer. Text, and images with the build's vision projector beside it. Slow on 32 GB. |
| **NemoChonk** (Mistral 5 Nano 95B and Flash 422B) | GGUF files (`nemochonk`) | Newest. Text, and images with the build's vision projector beside it. Nano writes about 13 tok/s on 32 GB (LM Studio's MXFP4_MOE), and its `fast` level about 44% faster again; Flash runs, slowly. |

Details, conversions and what each format gives you: [docs/models.md](docs/models.md). Each model has its own
license ([below](#model-licenses)).

**Also compatible, not a supported model:** Qwen4-35B-A3B, a smaller model of Qwen3.8-Flash-Next's architecture, converts
and runs from 3.3.6 ([models.md](docs/models.md#qwen4-35b-a3b-compatible)). It is not offered by `origami setup` and
not measured for each release, and it fits in 32 GB of memory whole, where an engine that keeps it there is faster.

## Will it run on my Mac?

Origami has been run on three Macs so far: an M2 Pro with 32 GB of memory on macOS 26, an M1 MacBook Air with 16 GB on
macOS 27, and a Mac Studio M4 Max with 128 GB that a user built it on and reported
([issue #1](https://github.com/janji/origami/issues/1)).

| Mac | Status |
|---|---|
| M2 Pro, 32 GB | Tested. |
| M4 Max, 128 GB | Tested by a user: every one of Qwen's experts stays in memory, about 30 tok/s once warm ([its numbers](#on-an-m4-max-with-128-gb)). |
| Other M2, M3 and M4 Macs, 24 GB or more | Expected to work (same kernels). Never run. |
| M1 family, 24 GB or more | Expected to work, with slower prompt reading (no bfloat16 matrix units). Its kernels, forced on the M2 Pro, gave the same replies with prompt reading about 10% slower. Run on an M1 with 16 GB only (last row). |
| M5 family, 24 GB or more | Expected to work. Long prompts use the M5's matrix units, so replies may differ slightly from other Macs. Never run. |
| 64 GB or more | Faster: more experts stay in memory (all of Qwen's from 128 GB, as the M4 Max showed). 64 and 96 GB are planned by simulation, never run. |
| 16 GB | Not recommended: the always-resident part of Qwen needs about 11 GB, so only an 8K context fits; `origami setup` warns. Under 16 GB it refuses. Tested on an M1 MacBook Air: it works and is slow ([its numbers](#on-a-16-gb-m1-macbook-air)). |

**If you run Origami on any other Mac, please help:** start the server, run `origami report`, and paste its output
into a GitHub issue. It shows the Mac, the memory plan and a short benchmark, with home-folder paths shortened.

## Requirements

- An Apple Silicon Mac with **macOS 15** or later (tested on macOS 26).
- **24 GB of memory** or more; 32 GB recommended.
- A fast SSD with room for the model. For Qwen: about **110 GB** for the model (a 105.3 GB download; 47 GB more for
  the IQ3_XXS experts file if you choose it), plus about 18 GB for a copy of its
  most-used experts (more if it pays) and room for saved prompts. Origami keeps space free on each drive: saved prompts
  and expert copies leave 10 GB, the hot copy 20 GB, and a download needs 5 GB more than its size. GLM and DeepSeek
  are larger: the UD-Q4_K_XL files Origami runs are **199.7 GB** (GLM-5.3-Flash) and **500.7 GB**
  (DeepSeek-V4.1-Flash; ISTA-DASLab's 2-bit build is **248.8 GB**), plus 20–40 GB for their hot copy to start, best
  on another drive
  ([Get the files](docs/models.md#get-the-files)).
- Optional: a second fast drive (Thunderbolt or USB4 NVMe) for an extra copy of the experts.
- To build: **Xcode** or the **Command Line Tools**, version 26 or 27 (the macOS 26 SDK or later; built and run with
  Swift 6.3 and 6.4).

## Install

There is no prebuilt release yet; a signed binary is planned. With [Homebrew](https://brew.sh), one command builds
the latest release from source (Command Line Tools or Xcode 26 needed; about 10 minutes), and `brew upgrade origami`
updates it:

```sh
brew install janji/origami/origami
```

Or build from source yourself:

```sh
git clone https://github.com/janji/origami.git
cd origami
swift build -c release
sudo mkdir -p /usr/local/bin && sudo ln -sf "$PWD/.build/release/origami" /usr/local/bin/origami
```

The program is `.build/release/origami`; the link puts it on your `PATH` while it stays beside its
`swift-transformers_Hub.bundle` (copy the binary elsewhere only together with that bundle), and a rebuild updates
it.

If the build stops with `Could not initialize build system` (reported with the Command Line Tools 27.2), build with
`swift build -c release --build-system native` instead.

**Updating.** Origami looks on GitHub once a day for a newer release and says so on the dashboard and in
`origami status`; `origami update` prints the commands that update this checkout (fetch the release's tag, check it
out, build, restart the server), or `brew upgrade origami` for Homebrew. It installs nothing by itself; `origami config set update_check false` turns the check
off ([docs/guide.md](docs/guide.md#updating)).

## Run

The whole way from a new Mac to a model that answers:

1. `origami setup` asks its questions, downloads the model and ends with a test request.
2. `origami serve` runs the server (or setup starts it at login). The port answers at once; the model loads in the
   background.
3. `origami dashboard` shows what it is doing and holds every setting.
4. Point an app at `http://127.0.0.1:11439` ([connecting apps](#connecting-apps)).
5. When the dashboard says a newer release is out, `origami update` prints the commands.

```sh
origami setup            # sets up this Mac step by step; Return at each step takes its default
```

`origami setup` looks at this Mac's memory and drives, then asks one thing at a time: which build of each model
(a short list of vetted builds with their size, memory and score, one recommended for this Mac, or
your own), the drive for the downloads (resumable; the room is checked first), where the hot copy, saved prompts and
request records go, context, memory and quality, whether to start Origami at login, and it ends with a test request.
Qwen is downloaded by default; GLM and DeepSeek are offered. It finds a model you already have (Hugging Face cache,
LM Studio, SlotStream), and run again it keeps what is set up. `origami setup --yes` takes every default,
`--answer qwen=qwen-mlx-4bit` gives one step's choice, `--json` lists the steps. The guide walks through it:
[docs/guide.md](docs/guide.md#first-run). Without starting at login, run the server yourself:

```sh
origami serve            # http://127.0.0.1:11439/v1
```

While it serves, Origami copies the experts it misses most next to the model (about 18 GB to start, more
while it pays), so they are read in one piece. Use your own folder with `origami setup --model <folder>`. Add a second drive with `origami setup --store /Volumes/MySSD/Origami`.
To keep the download on another drive, put the data folder there before the first setup
(`origami config set data_dir /Volumes/MySSD/Origami`), or download a model to any folder with
`origami model add <owner/repo> --to /Volumes/MySSD/models`. On an exFAT drive (as most portable SSDs are
sold) the model and its hot copy work as on any other; saved prompts stay on the Mac's own drive, because exFAT cannot
keep them private.

For GLM, DeepSeek or NemoChonk, point Origami at the GGUF file (for a split GGUF, any one of its files):

```sh
origami serve --model /path/to/model.gguf
```

The port answers within a second; the model loads in the background (about 20 s for Qwen) and requests sent
meanwhile wait for it. Then use any OpenAI-compatible client:

```sh
curl http://127.0.0.1:11439/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "origami",
  "messages": [{"role": "user", "content": "Write a haiku about folding paper."}],
  "reasoning_effort": "none"
}'
```

`origami dashboard` opens the dashboard: load a model, change settings, see memory and drives, and manage files.
`origami stop` unloads the model and gives its memory back; `origami start` loads it again. If the dashboard or
`origami doctor` says the model drive reads its files far below its own speed, `origami refresh` rewrites them in
place ([troubleshooting](docs/troubleshooting.md#the-model-drive-got-slow)).

One request runs at a time; others wait in a queue.

## The dashboard

`origami dashboard` opens it. The **Now** tab is the picture at the top of this page. **Setup** has the context,
quality, thinking and memory as dials, with this Mac's memory answering each move, and tuning:

![The Setup tab: this Mac's memory across the top, dials for context, quality, thinking and the memory limit, and tuning, sampling and presets below](docs/images/dashboard-setup.png)

**Models** loads, adds and removes models, and shows where the experts are read from, each drive's share of the
reads, and every file Origami keeps:

![The Models tab: three models, where the experts are read from with each drive's share of the reads, and the drives and files](docs/images/dashboard-models.png)

The fourth tab, **Connect**, has the address and model name an app needs, who can reach Origami, and the log; the
fifth, **Advanced**, every other setting, each with what it does, its default and when a change applies. On a
Mac that is not set up yet the page offers **Set up this Mac…** (the steps of `origami setup`), and it says when a
newer release is out. The pictures show Origami 3.3.4.1's own page on the development Mac, filled from the server's
status as recorded during real agent work on 2 December 2026 instead of a live session; that Mac's network name, its
home folder and its access line are replaced in them. Every control: [docs/dashboard.md](docs/dashboard.md).

## What to expect

**Speed is not one number.** The figures below are single runs under the conditions they name, not promises: the
same model on the same Mac writes several times faster or slower from one request to the next. What decides it:

- **Cold or warm.** After a start, or after switching models, nothing is in memory: every expert a reply needs is
  read from the drive once, so the first replies are the slowest.
- **Which experts are in memory.** A reply close to what the model just did finds most of its experts in memory. A
  new topic, language or kind of task reads new ones.
- **The hot copy.** How many of the misses it holds, and how fast its drive is.
- **Saved prompts.** A follow-up or a repeated prompt skips what was read before, and its first word comes in a
  fraction of the time. A new long prompt is read in full.
- **Context and memory.** A longer context, and other apps, leave less memory for experts. When macOS is short of
  memory Origami shrinks its cache for a while, and that request is slower.
- **The drive.** Its speed, its cable and port (USB 2, USB 3, Thunderbolt), and whether it throttles or has slowed
  down on heavily read files.
- **Quality and thinking.** The faster levels read fewer experts. Thinking writes tokens before the answer starts.

The picture at the top shows it: a 7,652-token agent prompt waited 38.4 s for its first word the first time and
0.2 s when it came again, with the prompt reused; two short questions wrote 13.2 and 13.7 tok/s, the replies after
the long prompt 9 to 11. The dashboard's Now tab says for every request where its time went and, when it was slow,
why. `origami bench` measures your own Mac.

### On an M2 Pro with 32 GB

**Qwen on 3.3.1** (30 November 2026). The development Mac, macOS 26, exact mode, a 128K context, automatic memory
(24.4 GB at the start), the MLX 4-bit model with ISTA-DASLab's GSQ-RCO IQ3_XXS experts, the model on an external
NVMe drive over Thunderbolt and a hot copy of all its experts on the internal SSD:

| Request | First token | Writing |
|---|---|---|
| Short question, first replies after a load | 2.6–3.8 s | 13.4–14.0 tok/s |
| 1,100-token prompt, read from nothing | 8.4 s | |
| 1,800-token prompt | 10.8 s | |
| 3,500-token prompt | 19.8 s | |
| 6,700-token prompt | 37.2 s | |
| 14,200-token prompt | 78.9 s | |
| An 8K agent prompt with eight tools, then the same prompt again | 38.7 s, then 0.3 s | 9.5–11.2 tok/s after it |
| A real agent turn: 70.5K-token conversation, 70.1K of it saved | 7.2 s | 9.6 tok/s over 9,973 tokens |

Single runs. The prompt times are from a fresh start each and depend on the model's drive: when it slows down on
heavily read blocks a short prompt takes about 6 s longer. After a memory squeeze Origami starts lower and the first
replies write about 10.4 tok/s until its cache has grown back. 3.2.2 needed 20.1, 21.4, 30.9, 49.3 and 100.1 s for
the five prompts ([what changed](CHANGELOG.md)).

**The three models on 3.1.** Measured with Origami 3.1 on the development Mac: an M2 Pro with 32 GB on macOS 26, the models on an external NVMe
drive over Thunderbolt (its files freshly rewritten, see [the model drive got
slow](docs/troubleshooting.md#the-model-drive-got-slow)), exact mode, and the memory limit
`origami tune --memory` measured for each model (Qwen 24 GB, GLM and DeepSeek 22.5 GB). Single runs. Other Macs
will differ: speed depends mostly on the SSD and on how much memory the Mac has.

| Model (file) | Hot copy | First token, short prompt | Writing | First token, long prompt |
|---|---|---|---|---|
| Qwen3.8-Flash-Next (MLX 4-bit) | none at the start; 8 GB built during the run | 33.9–37.7 s (2,533 tokens) | 9.4 tok/s | 61.3 s (7,543 tokens) |
| GLM-5.3-Flash (UD-Q4_K_XL GGUF) | 70 GB | 46.0 s (2,471 tokens) | 1.37 tok/s | 123.6 s (7,280 tokens) |
| DeepSeek-V4.1-Flash (UD-Q4_K_XL GGUF) | 80 GB | 70.6 s (2,480 tokens) | 1.82 tok/s | 95.9 s (7,294 tokens) |

First-token times are what the client waited, from sending the request to the first content (the 2026-11-16
release runs; Qwen's short prompt over that morning's six runs); writing is a 200-token follow-up.

With experts already in memory from an earlier reply, Qwen writes at about 10 tok/s. GLM and DeepSeek are much
larger, so on a 32 GB Mac most of their experts come from the drive: the time goes to reading, not to the GPU. A
faster drive and more memory make all three faster; longer contexts make them slower
([docs/settings.md](docs/settings.md#context-what-stays-in-memory)).

Repeated prompts and chat follow-ups reuse saved prompts, also after a restart, so only the first read of a long
prompt is slow.

**Faster, opt-in: low-bit experts.** `origami model add <experts.gguf> --base <model>` serves your exact model with
its experts read from a published 2- to 3-bit file. Replies differ from the model's own, and `origami status`,
the dashboard and the logs say so. Same Mac ([docs/models.md](docs/models.md#low-bit-experts-on-the-4-bit-model-opt-in)):

| Variant | Writing | Checkable tasks solved (exact) | Next tokens equal to exact's |
|---|---|---|---|
| Qwen with ISTA-DASLab's GSQ-RCO Q2_0 experts | about 12 tok/s on a first reply, 14 warm | 12 of 14 (12) | 91% |
| GLM with lte-ai's Strata Q2_K/Q3_K experts file, 20 GB hot copy | 1.73–1.88 tok/s; 39 s to the first token | 12 of 14 (10) | 92% |

DeepSeek variants are not measured yet.

**A smaller DeepSeek build.** ISTA-DASLab's GSQ-RCO IQ2_XXS GGUF of DeepSeek-V4.1-Flash (about 2 bits per expert
weight, 248.8 GB) runs as its own model from 3.1.8.1. On the same Mac at the `dynamic` level, with no hot copy yet,
its first two replies wrote 5.6 and 5.9 tok/s (91 and 1,203 tokens) and began after 14 s on a short prompt. Origami
has not scored its answers; ISTA-DASLab's card reports it equal to the original model on AIME25, GPQA-Diamond and
LiveCodeBench ([Get the files](docs/models.md#get-the-files)).

**Low-bit builds on 3.2.1, in agent use.** Same Mac, 28 November 2026, each model with a hot copy on the internal SSD
and automatic memory. Qwen's row is a real coding-agent turn replayed (a 27.7K-token conversation, 3.1K of it new,
exact, two runs); the other two are a 4K-token prompt read from nothing and a 100-token reply, one run each:

| Model | Writing | First word |
|---|---|---|
| Qwen with ISTA-DASLab's GSQ-RCO IQ3_XXS experts (exact) | 10.1 tok/s (3.2.0: 8.4–8.9) | 31 s for 3.1K new tokens |
| DeepSeek, ISTA-DASLab's GSQ-RCO IQ2_XXS (`dynamic`) | 5.2 tok/s | 82 s |
| GLM, Unsloth's UD-IQ3_XXS (exact) | 2.0 tok/s | 63 s |

On 12 checkable tasks (`Tools/bench/quality_tasks.py`) GLM's build solved 12, DeepSeek's 10 and Qwen's 9; none was
scored beside its higher-precision build on this Mac. A token of Qwen's reply is about 60% GPU work and 30% waiting
for experts; GLM's is about 70% waiting for experts, so GLM gains most from memory and a faster drive.

**NemoChonk on 3.5** (19–20 December 2026). The same Mac, the models on an external NVMe drive. Mistral 5 Nano 95B
(LM Studio's MXFP4_MOE GGUF) at exact wrote 12.7–13.3 tok/s, answered a 9.3K-token prompt from nothing in 37 s and
solved all 12 checkable tasks; its `fast` and `fastest` levels took about 44% less time a token and solved 11 and 12.
Mistral 5 Flash 422B (IQ2_M) wrote about 2.2 tok/s with a 22 GB memory limit.

### On an M4 Max with 128 GB

A user's report ([issue #1](https://github.com/janji/origami/issues/1)), not measured by us: a Mac Studio with
Origami 3.1.3 built there (Swift 6.4.2, macOS 27.2), Qwen3.8-Flash-Next converted from Unsloth's UD-Q4_K_XL GGUF to
Origami's 4-bit format, on a Thunderbolt SSD that reads 3.3–4.4 GB/s, an 8K context, exact mode. Every expert stays in
memory once it is read (24,576 of them, 68 GB), so the drive matters only until then.

| Request | First word | Speed |
|---|---|---|
| First reply after a start | 7.3 s | 14.7 tok/s writing |
| Short question (23 tokens) | 1.0 s | 16.9–30.7 tok/s writing |
| Story (31 tokens) | 0.1 s with its prompt reused | 29.9–36.8 tok/s writing |
| 4,650-token document | 11.2–13.6 s | 343–416 tok/s reading |

The lower figures are from the first `origami bench` after the start, the higher ones from a later run. A warm-up of
four replies wrote 10, 18, 27 and 28 tok/s as the experts came into memory, and `origami tune --memory` wrote
29.6–31.6 tok/s on its repeats.

### Next to other engines

Other engines that stream Qwen3.8-Flash-Next's experts from an SSD, on this Mac (M2 Pro, 32 GB), each as it
installs and all on the same file where they can read it (ISTA-DASLab's GSQ-RCO IQ3_XXS GGUF on the Thunderbolt
drive; Slotstream runs only its own 4-bit build). Greedy, one engine loaded at a time, measured in one session on
29 November 2026 with Origami 3.2.2:

| Engine | Writing, short question | First token, 8K agent prompt | The same prompt again | Tool call | Memory |
|---|---|---|---|---|---|
| [Splash for M1/M2](https://github.com/paperniuk/splash) 1.7.3-m1.1 | 13.8–16.6 tok/s | 36–49 s | 0.45 s | yes | about 15 GB of experts |
| Origami 3.2.2 | 13.3–13.5 tok/s | 54–68 s | 0.27 s | yes | 21 GB |
| Origami 3.3.1 (measured 30 November) | 13.4–14.0 tok/s | 38.7–41.2 s | 0.29 s | yes | 21 GB |
| [Strata](https://github.com/Niko1221/Strata) 0.2.23, expert arena set to 18 GB | 12.9–13.6 tok/s | 91–102 s | not run | not run | 21 GB |
| Strata 0.2.23, as installed | 4.7–5.2 tok/s | 118 s | 0.92 s | yes | 13.5 GB |
| [Slotstream](https://github.com/carloslfu/slotstream) 0.2.30 (4-bit MLX build) | 4.3–4.7 tok/s | 129–149 s | 0.05 s | yes | 10.5 GB |
| llama.cpp b12359, CPU only | 3.3 tok/s | not run (887 tokens took 126 s) | not run | yes | 17.7 GB |

Splash writes several tokens a step with a draft model and says its greedy output can differ from run to run;
Origami writes one token a step and its output is the same every time. Origami read from its hot copy on the internal
SSD, the others from the Thunderbolt drive. Three runs for Splash and Origami, one or two for the others; answers
were not scored.

Splash read prompts 1.4 to 2 times faster than 3.2.2, and 3.3.0 and 3.3.1 went after that. The same prompts on
both, each from a fresh start, seconds to the first token (Splash on 29 November, 3.3.1 on 30 November):

| Prompt | Splash 1.7.3-m1.1 | Origami 3.2.2 | Origami 3.3.0 | Origami 3.3.1 |
|---|---|---|---|---|
| 1,132 tokens | 9.7 | 20.1 | 15.7 | **8.4** |
| 1,783 tokens | 11.2 | 21.4 | 16.6 | **10.8** |
| 3,522 tokens | **16.8** | 30.9 | 26.8 | 19.8 |
| 6,691 tokens | 38.0 | 49.3 | 45.4 | **37.2** |
| 14,200 tokens | **66.1** | 100.1 | not run | 78.9 |

Single runs, and 3.3.1's depend on the Thunderbolt drive: a prompt now reads about half of its experts from the
model's own file beside the hot copy, and when that drive slows down on heavily read blocks (about every fourth
prompt in a series here) a 1.8K-token prompt takes 16–17 s instead of 10.8. Writing is the same code in 3.2.2,
3.3.0 and 3.3.1: 3.3.1 wrote 13.4–14.0 tok/s on the short questions with its full memory, and 10.3–10.5 after a
start at the lower memory the automatic limit had learned from this Mac's squeezes of the days before (the first
replies after a load then read 2.5 times as many experts; see [Memory](docs/settings.md#memory-context-and-drives-the-trade-off)).

### On a 16 GB M1 MacBook Air

The smallest Mac Origami starts on, with Qwen3.8-Flash-Next (MLX 4-bit) on a portable exFAT SSD over USB 3 that
reads 0.6–0.7 GB/s, an 8K context, exact mode, and other apps open. Three runs of `origami bench` with Origami 3.1.0
and 3.1.1 (the last one built on that Mac), each soon after a start, with no hot copy and then 38 GB and 18 GB of it:

| Request | First word | Speed |
|---|---|---|
| Short question (23 tokens) | 15–23 s | 0.8–1.1 tok/s writing |
| Story (31 tokens) | 18–28 s | 1.0–1.3 tok/s writing |
| 4,650-token document | 142–159 s | 29–33 tok/s reading |

A follow-up that reused its conversation (627 of 657 prompt tokens) answered in 41 s where the first turn took 183 s.
The first request after a start takes about a minute there even for 20 tokens: every expert is read once at the
drive's speed.

## Settings you may need

Nothing needs configuring. The ones people change most:

```sh
origami config                        # list every setting, its value and where it comes from
origami config set context 32k        # default 8k; coding agents (Claude Code, Codex) need 32k or more
origami tune --memory                 # measure this Mac's fastest memory limit (server running); automatic memory then uses it
origami config set memory_limit 20GB  # or set Origami's memory ceiling yourself (default: fitted to this Mac)
origami config set hot_copy off       # disk for the copy of the most-used experts: a size, off, or automatic
origami store add /Volumes/MySSD/Origami --size 150GB   # a second drive for expert copies
origami config set quality fast       # faster replies that differ slightly from the model's own (default exact)
origami config set reasoning_effort medium   # thinking for requests that do not ask
origami config set api_key "$(openssl rand -hex 16)"   # require a key on every request
origami config set listen lan         # let other devices on your network in (they need a key; plain HTTP, see docs/integration.md#tls)
```

Every setting is also a flag (`--context 32k`) or an environment variable (`ORIGAMI_CONTEXT=32k`). The full list,
and how memory, context and drives trade against each other: [docs/settings.md](docs/settings.md).

**Exact by default.** At the default `quality exact`, Origami uses every expert the model picks, so replies are the
model's own. Faster levels that skip experts are opt-in, and every model offers the same ladder: `dynamic` (shortcuts only where
the model is sure of the next word), `fast` (the shortcut everywhere), and for Qwen also `fastest`, the only model on
which it stayed usable on checkable tasks (NemoChonk offers all three while they are measured) ([docs/models.md](docs/models.md#quality-dial)).
[docs/settings.md](docs/settings.md#which-settings-change-replies) lists which settings can change replies.

## Connecting apps

- **Any OpenAI client** (Open WebUI and others): base URL `http://127.0.0.1:11439/v1`, any key.
- **Anthropic clients and Claude Code**: `ANTHROPIC_BASE_URL=http://127.0.0.1:11439`.
- **Ollama clients**: `OLLAMA_HOST=127.0.0.1:11439`.
- **Model names**: `qwen`, `glm` and `deepseek` name whichever build of that model is installed, so replacing a build
  (`origami model replace`) breaks no client ([docs/models.md](docs/models.md)).
- **Codex**, **Pi**, **llama-swap**, starting at login (`origami service install`), API keys and network access:
  [docs/integration.md](docs/integration.md).

Use streaming: a long prompt can take minutes before the first word, a stream sends a keepalive every 10 s, and a
non-streamed request whose client closes its sending side is treated as gone.

Streaming, tool calls, JSON mode (`response_format`, a JSON schema), images (Qwen, DeepSeek), thinking controls and the usual
sampling fields work in every API.

## Documentation

| Page | What is in it |
|---|---|
| [docs/guide.md](docs/guide.md) | Start here: install, first run, every feature in short, what is planned |
| [docs/models.md](docs/models.md) | Models and formats, conversions, low-bit expert variants, the quality dial, MTP |
| [docs/settings.md](docs/settings.md) | Every setting; memory, context and drives; where files live |
| [docs/integration.md](docs/integration.md) | API endpoints, thinking and images, chat commands, connecting apps, security |
| [docs/dashboard.md](docs/dashboard.md) | The dashboard's four tabs, the hot copy control, files, tuning and the fastest memory limit |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Diagnostic commands and common problems |
| [docs/switches.md](docs/switches.md) | Every `ORIGAMI_*` environment variable |
| [docs/content-receipts.md](docs/content-receipts.md) | Verifying model files against known checksums |
| [INTERNALS.md](INTERNALS.md) | How Origami works inside |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Building, checking and changing the code |
| [CHANGELOG.md](CHANGELOG.md) | What changed in each release |
| [ROADMAP.md](ROADMAP.md) | What comes next |

## Credits and licenses

Origami is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)). Parts of its arithmetic are adapted from
[SlotStream](https://github.com/carloslfu/slotstream), [MLX](https://github.com/ml-explore/mlx), Ollama and ggml
(all MIT), and three of its prompt kernels from [Splash](https://github.com/paperniuk/splash) (Apache 2.0); it links Apple's and Hugging Face's Swift packages (Apache 2.0) and two MIT packages. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Origami's license covers its code, not the models.

### Model licenses

Origami ships no model. Each model, and each converted or quantised file of it, comes from its publisher under the
publisher's license: read it before you use the model or share it or its output. What each publisher's page shows
(checked on 2026-11-15):

| Files | Publisher | License shown |
|---|---|---|
| [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) | Qwen | Qwen Community License 1.0 (Copyright (c) 2026 Qwen), with conditions for very large products and for model-as-a-service and AI work assistant businesses |
| [carloslfu/Qwen3.8-Flash-Next-MLX-4bit](https://huggingface.co/carloslfu/Qwen3.8-Flash-Next-MLX-4bit), what `origami setup` downloads | a mirror of pipenetwork's MLX 4-bit conversion | Qwen Community License 1.0, included in the download |
| [mlx-community/Qwen3.8-Flash-Next-4bit](https://huggingface.co/mlx-community/Qwen3.8-Flash-Next-4bit) | mlx-community | none stated; made from Qwen/Qwen3.8-Flash-Next |
| [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | Unsloth | Qwen Community License 1.0 |
| [ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF) (low-bit experts) | ISTA DASLab | the card's text: the base model's license; its metadata and the GGUF's: apache-2.0 |
| [zai-org/GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) | Z.ai | MIT (Copyright (c) 2026 Z.AI Co., Ltd) |
| [unsloth/GLM-5.3-Flash-GGUF](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF) | Unsloth | MIT |
| [lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts](https://huggingface.co/lte-ai/GLM-5.3-Flash-Strata-Q2Q3-Experts) (low-bit experts) | lte-ai | MIT; keep the upstream notices it lists (Z.ai, Unsloth, patrickbdevaney, Strata, ggml) when redistributing |
| [deepseek-ai/DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) and [-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | DeepSeek | MIT (Copyright (c) 2023 DeepSeek) |
| [AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) (a whole model and its vision projector) | AtomicChat | MIT |
| [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF) | Unsloth | MIT |
| [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | Mistral AI | Mistral 5 Ecosystem Open Weight License |
| [lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF](https://huggingface.co/lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF), [ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF](https://huggingface.co/ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF) | LM Studio, ggml-org | the base model's |
| [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) (a whole model, or low-bit experts) | ISTA DASLab | MIT, the base model's |

Origami makes files from the weights as it runs: converted models (`origami model add`), the hot copy
and other expert copies in your stores, saved prompts (the model's state after reading
your prompts), usage counts (which experts the model picked) and tuning results. They stay on your Mac, in the data
folder, your stores and `context_dir` ([docs/settings.md](docs/settings.md#where-origami-keeps-its-files)); Origami
sends none of them anywhere. The dashboard's **Models** tab lists and deletes them.
