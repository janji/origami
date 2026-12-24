# Performance

What Origami has measured, on which Mac and with which version. The short version is in the [README](../README.md#how-fast-is-it).

- [What to expect](#what-to-expect)
- [On an M2 Pro with 32 GB](#on-an-m2-pro-with-32-gb)
- [On an M4 Max with 128 GB](#on-an-m4-max-with-128-gb)
- [Next to other engines](#next-to-other-engines)
- [On a 16 GB M1 MacBook Air](#on-a-16-gb-m1-macbook-air)
- [Which Macs](#which-macs)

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

The picture in the [README](../README.md) shows it: a 7,652-token agent prompt waited 38.4 s for its first word the first time and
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
the five prompts ([what changed](../CHANGELOG.md)).

**The three models on 3.1.** Measured with Origami 3.1 on the development Mac: an M2 Pro with 32 GB on macOS 26, the models on an external NVMe
drive over Thunderbolt (its files freshly rewritten, see [the model drive got
slow](troubleshooting.md#the-model-drive-got-slow)), exact mode, and the memory limit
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
([docs/settings.md](settings.md#context-what-stays-in-memory)).

Repeated prompts and chat follow-ups reuse saved prompts, also after a restart, so only the first read of a long
prompt is slow.

**Faster, opt-in: low-bit experts.** `origami model add <experts.gguf> --base <model>` serves your exact model with
its experts read from a published 2- to 3-bit file. Replies differ from the model's own, and `origami status`,
the dashboard and the logs say so. Same Mac ([docs/models.md](models.md#low-bit-experts-on-the-4-bit-model-opt-in)):

| Variant | Writing | Checkable tasks solved (exact) | Next tokens equal to exact's |
|---|---|---|---|
| Qwen with ISTA-DASLab's GSQ-RCO Q2_0 experts | about 12 tok/s on a first reply, 14 warm | 12 of 14 (12) | 91% |
| GLM with lte-ai's Strata Q2_K/Q3_K experts file, 20 GB hot copy | 1.73–1.88 tok/s; 39 s to the first token | 12 of 14 (10) | 92% |

DeepSeek variants are not measured yet.

**A smaller DeepSeek build.** ISTA-DASLab's GSQ-RCO IQ2_XXS GGUF of DeepSeek-V4.1-Flash (about 2 bits per expert
weight, 248.8 GB) runs as its own model from 3.1.8.1. On the same Mac at the `dynamic` level, with no hot copy yet,
its first two replies wrote 5.6 and 5.9 tok/s (91 and 1,203 tokens) and began after 14 s on a short prompt. Origami
has not scored its answers; ISTA-DASLab's card reports it equal to the original model on AIME25, GPQA-Diamond and
LiveCodeBench ([Get the files](models.md#get-the-files)).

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

### Long texts shortened by a small model (3.6.0)

24 December 2026, the same Mac: 16K-token prompts from nothing with `origami_shorten` keeping 30%
([how it works](integration.md#shorter-long-texts)). Medians; the answers were checked against known ones. The model does
not see what was left out, so this is not exact.

| Model | First word, whole prompt | First word, shortened | Right answers, whole → shortened | Cases |
|---|---|---|---|---|
| Qwen3.8-Flash-Next Coder (ISTA-DASLab, low-bit), 24 GB hot copy, 21 GB limit | 91 s | 34 s | 39 → 38 | 48 |
| DeepSeek-V4.1-Flash-1214 (ISTA-DASLab IQ1_M), 37 GB hot copy, 24 GB limit | 159 s | 72 s | 9 → 8 | 12 |
| Mistral 5 Nano (MXFP4_MOE), no hot copy, 21 GB limit | 72 s | 54 s | 22 → 21 | 24 |

Nano gains least because without a hot copy nearly all its experts are read from the external drive for any prompt.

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
replies after a load then read 2.5 times as many experts; see [Memory](settings.md#memory-context-and-drives-the-trade-off)).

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

## Which Macs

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
