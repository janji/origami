# Performance

> **Read these numbers with care.** They were recorded on different days, with different versions of Origami and different
> builds of the models, mostly during everyday use and not in one controlled test. Each table says when and with what.
> Use them to know what to expect, not to compare models or versions with each other.

- [What to expect](#what-to-expect)
- [Long texts shortened by a small model](#long-texts-shortened-by-a-small-model)
- [Which Macs](#which-macs)
- [Other Macs, older results](#other-macs-older-results)
- [Next to other engines, November 2026](#next-to-other-engines-november-2026)

## What to expect

One Mac: an M2 Pro with 32 GB, macOS 26, exact mode, the models on an external Thunderbolt SSD. December 2026.

**The wait for the first word**, by how much *new* text the model has to read. In a conversation only the new part counts:
the rest comes from the saved prompt. Typical (median) seconds, and in brackets the range that 8 in 10 requests fell in:

| New text (tokens) | Qwen3.8-Flash-Next | Mistral 5 Nano | DeepSeek-V4.1-Flash |
|---|---|---|---|
| up to 300 | 3 (2–6) | 6 (2–9) | 10 (5–24) |
| 300 to 1,000 | 8 (6–12) | 17 (6–29) | 34 (24–50) |
| 1,000 to 2,000 | 13 (10–15) | 28 (15–61) | 52 (38–69) |
| 2,000 to 4,000 | 20 (15–27) | 64 (13–82) | 80 (55–102) |
| 4,000 to 8,000 | 37 (28–53) | 38 (26–110) | 104 (76–128) |
| 8,000 to 13,000 | 70 * | 74 (49–231) | 156 (104–214) |
| 13,000 to 18,000 | 88 (76–116) | 83 * | 199 (171–231) |

\* fewer than five requests.

**Writing speed**, in tokens a second (a token is about three quarters of a word), by the length of the conversation. The same
kind of range in brackets:

| Conversation (tokens) | Qwen3.8-Flash-Next | Mistral 5 Nano | DeepSeek-V4.1-Flash |
|---|---|---|---|
| up to 8,000 | 8.8 (7.8–9.9) | not recorded | 4.4 (4.2–4.7) |
| 8,000 to 32,000 | 9.1 (8.2–11.1) | 12.5 (11.5–13.4) | 4.1 (3.1–4.7) |
| 32,000 to 64,000 | 9.4 (8.1–10.9) | 6.6 (2.1–11.4) | 3.8 (3.0–4.4) |
| over 64,000 | 8.8 (7.8–10.1) | 8.2 (5.7–9.9) | 3.8 (3.0–4.4) |

Where these come from:

| Model | Build | Origami | When | Requests |
|---|---|---|---|---|
| Qwen3.8-Flash-Next | the MLX 4-bit model with ISTA-DASLab's IQ3_XXS experts (runs only on 3.6 and earlier), all of them in the hot copy | 3.3.4 to 3.3.5 | 2–11 December | 375 |
| Mistral 5 Nano (NemoChonk 95B) | LM Studio's MXFP4_MOE, nearly always with a hot copy | 3.5.0 to 3.5.3.1 | 19–24 December | 98 |
| DeepSeek-V4.1-Flash-1214 | Unsloth's UD-IQ1_M, with a hot copy | 3.5.0 to 3.5.2.2 | 19–22 December | 402 |

Qwen runs on another engine since 3.7.0, from whole GGUFs only: its figures in the tables above are the earlier engine's.

They are an agent's and a person's real requests, with other apps open. They vary for the reasons [below](#what-decides-it).

**On 3.6.0**, 24 December 2026, in tests with nothing else running: Qwen3.8-Flash-Next Coder (ISTA-DASLab's pruned low-bit build,
24 GB hot copy, 21 GB memory limit), 154 requests. A follow-up began after 1.8 s, a 5,000-token prompt after 27 s and a
16,400-token one after 92 s; it wrote 10 to 11 tokens a second. Without a hot copy, two days before and in everyday use, the
same build wrote about 3.

**On 3.7.0**, 27 December 2026: Qwen3.8-Flash-Next (ISTA-DASLab's IQ3_S with a Q8_0 n-gram table, 110 GB; the build setup downloads has
the same weights and a smaller table), a 30 GB hot copy, automatic memory (about 19 GB, other apps open), exact, thinking off:

| | Result |
|---|---|
| Writing, 16 replies of 200 to 300 tokens | 7.8 to 12.1 tokens a second, median 10.6 |
| First word, short questions and follow-ups | 1.0 to 1.6 s |
| First word, a new 4,900-token document | 27 s (one run) |
| First word, three follow-ups on that document | 1.2 to 1.4 s |

Mistral 5 Nano (NemoChonk 95B, ISTA-DASLab's IQ3_S, 43 GB), the same day, a person's real session on 3.7.0 and 3.7.0.1: a 15 GB hot copy filling up,
automatic memory, exact, thinking at high effort, one conversation of 27,000 to 33,000 tokens:

| | Result |
|---|---|
| Writing, 10 replies of 27 to 632 tokens | 13.5 to 15.4 tokens a second, median 14.5 |
| First word, five follow-ups with under 300 new tokens | 1.1 to 7.1 s, median 1.9 |
| First word, the first message (27,081 tokens, nothing saved) | 131 s |

The README's picture is from the Qwen test, during a 500-token reply that ended at 12.2 tokens a second.

**GLM-5.3-Flash** has no recent result: on 28 November (3.2.1, Unsloth's UD-IQ3_XXS) it wrote 2.0 tokens a second and
answered a 4,000-token prompt after 63 s, one run.

### What decides it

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

The dashboard's Now page says for every reply where its time went and, when it was far slower than usual, why. `origami bench` measures your
own Mac.

## Long texts shortened by a small model

24 December 2026, the same Mac: 16K-token prompts from nothing with `origami_shorten` keeping 30%
([how it works](integration.md#shorter-long-texts)). Medians; the answers were checked against known ones. The model does
not see what was left out, so this is not exact.

| Model | First word, whole prompt | First word, shortened | Right answers, whole → shortened | Cases |
|---|---|---|---|---|
| Qwen3.8-Flash-Next Coder (ISTA-DASLab, low-bit), 24 GB hot copy, 21 GB limit | 91 s | 34 s | 39 → 38 | 48 |
| DeepSeek-V4.1-Flash-1214 (ISTA-DASLab IQ1_M), 37 GB hot copy, 24 GB limit | 159 s | 72 s | 9 → 8 | 12 |
| Mistral 5 Nano (MXFP4_MOE), no hot copy, 21 GB limit | 72 s | 54 s | 22 → 21 | 24 |

Nano gains least because without a hot copy nearly all its experts are read from the external drive for any prompt.

## Which Macs

Origami has been run on three Macs so far: an M2 Pro with 32 GB of memory on macOS 26, an M1 MacBook Air with 16 GB on
macOS 27, and a Mac Studio M4 Max with 128 GB that a user built it on and reported
([issue #1](https://github.com/janji/origami/issues/1)).

| Mac | Status |
|---|---|
| M2 Pro, 32 GB | Tested. |
| M4 Max, 128 GB | Tested by a user: every one of Qwen's experts stays in memory, about 30 tok/s once warm ([its numbers](#an-m4-max-with-128-gb)). |
| Other M2, M3 and M4 Macs, 24 GB or more | Expected to work (same kernels). Never run. |
| M1 family, 24 GB or more | Expected to work. Run on an M1 with 16 GB only (last row). |
| M5 family, 24 GB or more | Expected to work (same kernels). Never run. |
| 64 GB or more | Faster: more experts stay in memory (all of the 4-bit Qwen's from 128 GB, as the M4 Max showed). 64 and 96 GB are planned by simulation, never run. |
| 16 GB | Not recommended: until 3.6 the always-resident part of Qwen needed about 11 GB, so only an 8K context fit (not measured on 3.7.0); `origami setup` warns. Under 16 GB it refuses. Tested on an M1 MacBook Air: it works and is slow ([its numbers](#a-16-gb-m1-macbook-air)). |

**If you run Origami on any other Mac, please help:** start the server, run `origami report`, and paste its output
into a GitHub issue. It shows the Mac, the memory plan and a short benchmark, with home-folder paths shortened.

## Other Macs, older results

### An M4 Max with 128 GB

November 2026, Origami 3.1.3. A user's report ([issue #1](https://github.com/janji/origami/issues/1)), not measured by us: a Mac Studio with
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

### A 16 GB M1 MacBook Air

November 2026, Origami 3.1.0 and 3.1.1. The smallest Mac Origami starts on, with Qwen3.8-Flash-Next (MLX 4-bit) on a portable exFAT SSD over USB 3 that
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

## Next to other engines, November 2026

**Out of date:** measured on 29 and 30 November 2026, and every engine here has had new versions since. Kept as a record, not as
today's ranking.

Engines that stream Qwen3.8-Flash-Next's experts from an SSD, on the M2 Pro with 32 GB, each as it installs and on the same file
where they can read it (ISTA-DASLab's IQ3_XXS GGUF; Slotstream runs only its own 4-bit build). One to three runs each; answers were
not scored:

| Engine | Writing, short question | First word, 8K agent prompt | The same prompt again |
|---|---|---|---|
| [Splash for M1/M2](https://github.com/paperniuk/splash) 1.7.3-m1.1 | 13.8–16.6 tok/s | 36–49 s | 0.45 s |
| Origami 3.3.1 | 13.4–14.0 tok/s | 38.7–41.2 s | 0.29 s |
| [Strata](https://github.com/Niko1221/Strata) 0.2.23, expert arena set to 18 GB | 12.9–13.6 tok/s | 91–102 s | not run |
| Strata 0.2.23, as installed | 4.7–5.2 tok/s | 118 s | 0.92 s |
| [Slotstream](https://github.com/carloslfu/slotstream) 0.2.30 (4-bit MLX build) | 4.3–4.7 tok/s | 129–149 s | 0.05 s |
| llama.cpp b12359, CPU only | 3.3 tok/s | not run | not run |

Splash writes several tokens a step with a draft model and says its greedy output can differ from run to run; Origami's is the same
every time. Origami read from its hot copy on the internal SSD, the others from the Thunderbolt drive.
