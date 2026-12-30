# Origami roadmap

The single work queue. Rewritten on 2026-12-29 around one release, **3.7.1**, from four sources: two days of
production's own records on 3.7.x, a read of the engine's token and prompt paths, a read of the serving code, and the
inference papers of 2025 and 2026. Items are sorted by what they can win, largest first.

**State.** 3.7.0 (one engine for every model) shipped on 2026-12-27, 3.7.0.2 on 2026-12-28. 3.7.1 shipped on 2026-12-29
(section 2, with what it measured); what it left open is at the top of section 3. 3.7.3.5 (2026-12-30) is the new dashboard and nothing
in the engine's arithmetic: it closes no item here.

**Earlier queues and their records.** The plan of 3.4 to 3.7.0.2 (W1–W21, NC0–NC6, the small reader, N1–N4 as first
written, the memory study, the per-build token tables): `git show v3.7.0.2:ROADMAP.md`. The 3.3.9 roadmap (S1, R2, C5,
D4, N7, O1–O17, sections 0.5–0.24): `git show v3.3.9:ROADMAP.md`. Older IDs: `git log -S'R14' -- ROADMAP.md`.

## 0. Rules of the road

**Goals** (owner, 2026-12-16; ideals to aim at, not gates)

| | Exact | Not exact, comparable in intelligence |
|---|---|---|
| Qwen3.8-Flash-Next | 20 tok/s | 25 tok/s |
| Nemochonk-Nano-95B | 20 tok/s | 25 tok/s |
| GLM-5.3-Flash | 10 tok/s | 15 tok/s |
| DeepSeek-V4.1-Flash | 15 tok/s | 20 tok/s |

**AUTHOR'S NOTE:** GLM-5.3 is the least important model here. It's very big, probably impossible to be made fast enough to be used, and also GLM-5.4 just came out. Since all models run on the same engine, it would be great if GLM-5.3 still profited from work made for the other models, but don't waste time on GLM-specific work. Deepseek is THE big and very smart model that could be slow but usable. Qwen 3.8 FN and Nemochonk Nano are very intelligent models that can also aim at a decent performance.

**Rules**

1. **Exact by default.** Identical tokens, logits and state. An exact change ships when two things hold: its
   bit-for-bit check passes (a twin kernel compared with memcmp, or the fixture's logits), and it is not slower on its
   own measure. **There is no minimum gain: a small win is a win.** It is dropped only if it measures slower, changes
   bits, or adds a setting.
2. **Not exact is opt-in.** A level or a build that changes replies is offered only by name, after **B2** (the 12
   checkable tasks: 11 of 12 or more, with `agent_ci` and the four code tasks among them, and no reasoning after
   `</think>`). Its speed and its agreement with exact are measured once and written in the docs; the owner chooses
   which levels each model shows. B2 screens for breakage; it cannot prove that two levels are equally good.
3. **Order by gain per hour, then build.** A probe is used only to put work in order or to choose between two
   designs, and only when it costs under an hour. A probe never cancels a cheap item.
4. **Decide on counters, not on tok/s.** tok/s moved 6–23% between loads of one build. GPU milliseconds a token
   (`phase_counters.decode.drive_activity.wall_seconds.gpu`), misses and bytes per drive repeat within about 0.5% on
   an equal memory path. Compare A, B, A, B, with the same memory limit and the same hot-copy state in every leg.
5. **Window safety.**
   - A new binary reads the model drive only behind the launcher (the kit's `job.sh`, or a test server started by
     `ab.py`). Started from a shell it raises the Removable Volumes dialog, which hangs the drive for production too.
   - Nothing compiles during a timed run.
   - Production's data folder is never written, and production is never swapped or restarted, without the owner's yes.
6. **One release.** The arithmetic digest covers 40 files byte for byte, so any edit to one of them makes every saved
   prompt be read again once. Everything of a release lands together: one digest, one full suite, one release build,
   one deployment, one push. Merge, deployment and the push are the owner's.
7. **Experiment switches are temporary:** the default or deleted within one release (`docs/switches.md`).
8. **Do not retest what is closed** (section 5) without new evidence. Section 5 says what this plan reopens, and why.

## 1. Where the time goes (3.7.x, 27 and 28 December, M2 Pro 32 GB)

203 chat requests over 4.5 loaded hours; 63 of them from the coding agent (56 on Nano, 7 on DeepSeek), the rest tests.
Records and scripts: the kit's `research_notes/Origami 3.7.1 plan/usage/`.

| Share of the time people waited | All requests | Qwen | Nano | DeepSeek | The agent |
|---|---|---|---|---|---|
| Reading new prompt tokens | 48.6% | 39.1% | 18.4% | 83.2% | 23.3% |
| Reading tokens a saved prompt should have given | 1.7% | 3.5% | 0 | 0.3% | 0 |
| Writing: GPU | 26.3% | 24.1% | 63.2% | 3.6% | 57.5% |
| Writing: waiting for expert reads | 11.5% | 17.7% | 8.3% | 4.9% | 10.3% |
| Writing: host and the rest | 7.4% | 7.6% | 7.0% | 7.3% | 6.3% |
| Queue, set-up, model load | 4.7% | 8.4% | 3.0% | 0.8% | 2.5% |

- **A written token.** Nano: 57–66 ms of GPU in 70–77 ms; its 8 attention layers take 20 ms of that at 30K tokens
  and 29 ms at 96K; experts about 12 ms; reads 5–8 ms; 2.6–3.9 ms pass between two tokens with the GPU idle. Qwen:
  63–72 ms of GPU (the earlier engine's records say 48–56), experts 22–25 ms. DeepSeek: 0.34 s, 56% of it waiting for
  reads. Nano and Qwen do about the same arithmetic a token (5.3 and 7 billion multiply-adds), which is why a model
  less than half the size is hardly faster (N1's answer).
- **A prompt.** Read at 126 (Qwen), 208 (Nano) and 98 (DeepSeek) tokens a second. Past 10K new tokens it is the GPU
  (95% and 79% of the wait), and attention takes half of that GPU time with a tenth of the arithmetic. A turn that
  adds 200 to 2,000 tokens first reads 16–41 GB of experts: 6–9 s to the first word on Nano, 13–16 s on Qwen.
- **Saved prompts.** Cancelled requests threw away 10.1% of all waiting. A Qwen agent session restored only its
  system prompt on twelve turns running and read a growing tail again (302 → 8,542 tokens, 8 → 54 s a turn).
- **Memory.** The budget sat under the 24.1 GB ceiling 97% of the loaded time, 3.9 GB under on average, with 60 cuts.
  Qwen writes 8.6 tok/s with 8.5–11.6 GB of experts in memory and 11.1 with 12.7–15.5 GB.
- **Reads.** Records the hot copy lacks are 33% (Qwen), 68% (Nano) and 56% (DeepSeek) of the reads a token waits
  for. The copy follows usage at 1 GB an hour; Qwen's backlog is 6.4 GB. 13–23% of guessed bytes are wasted.

## 2. Origami 3.7.1

The build plan (tracks, files, windows, deployment) is the kit's `HANDOFF-3.7.1.md`. This section is the queue.
Built on 2026-12-29. "Possible win" is the estimate made before; the results are 3.7.0.2 against 3.7.1 on the real models (exact,
two rounds, replies without a drive stall, every reply identical).

**Measured.** Nano writes 17.5–20.8 tok/s against 15.0–16.7 (+15–21%); with every expert in memory a token takes 36 ms against 51
at 12K, 37 against 54 at 30K. Qwen writes 8.9–10.0 against 7.1–9.2 (+7–13%). DeepSeek 3.0–4.3 against 2.9–3.8, nearly every reply
with a stall of its drive: not proven. Prompts of 12K and 30K take 2% less time with every expert in memory. An agent
conversation of 16 turns with thinking read only each turn's own tokens again (Nano, 9K to 30K).

**Ranked, largest possible win first**

| # | Item | Who gains | Possible win | Exact | Hours |
|---|---|---|---|---|---|
| 1 | **L** · Drafting from earlier text, made cheap | Nano first, DeepSeek | up to 2× on copied spans (code edits, tool arguments); nothing on prose | yes | 10–14 |
| 2 | **G1–G3** · Nano's token: one routing, fewer command buffers, one-row indexer, fused attention step | Nano; Qwen past 100K | 15–30% of writing time, more at long contexts | yes | 17–27 |
| 3 | **P1** · Save where the next prompt still agrees; two kept points in memory | every model, Qwen most | ends the growing re-read (8 → 54 s a turn); 0.5–1.7 s less on every turn | yes | 13–17 |
| 4 | **M1–M3** · Memory that holds: cuts in proportion, a start that does not trust one low moment, the `auto` rule for a context in files | Qwen and DeepSeek | up to 25% in squeezed sessions; about 10% for Qwen at 256K | yes | 10–14 |
| 5 | **P2** · Prompt attention at long contexts | every model | 10–25% of prompts past 30K tokens | yes | 10–16 |
| 6 | **E1** · A level that prefers experts in memory | DeepSeek, the big model that matters most | 1.3–2× where reads dominate, if agreement holds | no | 4–6 |
| 7 | **H1–H3** · The hot copy follows usage at once; no start without it; guesses counted | Qwen, DeepSeek | a third of the read wait while writing (6% of Qwen's time, more of DeepSeek's) | yes | 10–14 |
| 8 | **P3** · A cancelled or stopped prompt read keeps what it read; clients are kept alive while it reads | every model | up to 10% of waiting in long-prompt use; a 69K prompt can finish at all | yes | 4–6 |
| 9 | **P4** · Saved prompts survive an upgrade that changed no arithmetic | every model | 130 s a conversation after each upgrade | yes | 3–5 |
| 10 | **F1–F12** · Twelve faults in serving | every client | no bare 503, no stream without an end, no needless full re-read | yes | 10–12 |
| 11 | **G4–G8** · The pause between two tokens, the codebook staged once, the keep-alive on a busy GPU, Qwen's lost GPU time, small host items | every model | 2–5% each; Qwen up to 15% if a cause is found | yes | 12–18 |
| 12 | **U1–U7** · Comfort: warnings that mean something, restore counts, setup, cleanup | users | no standing warning; less to explain | yes | 14–18 |
| 13 | **T1–T3** · A shorter build-and-check loop | the next releases | 2.5 min a full run; fewer forced re-reads | yes | 4–7 |

**Against the goals** (section 0; estimates, as above)

| Model | Goal, exact | 3.7.0.2 | 3.7.1 | What the rest needs |
|---|---|---|---|---|
| Nano | 20 tok/s | 13.5–15.4 | 16–19; about 30 on copied spans | G and L together are within reach of it at 30K; past 85K the indexer decides |
| Qwen | 20 tok/s | 7.8–12.2 | 9–13 | its GPU time alone (63–72 ms) is 14–16 tok/s with nothing read: G7's cause, then drafting for Qwen |
| DeepSeek | 15 tok/s | about 3.1 | 3.2–3.5 exact | 56% of its token waits for reads, and the rest alone is under 7 tok/s: no exact path is known on 32 GB. A level decides (`dynamic` 6.0 today, E1), then memory or a second machine (N3) |
| GLM-5.3 | 10 tok/s | no build on the drive | shared work only | the author's note: nothing is built for GLM alone |

### L · Drafting from earlier text (exact)

- **Why now.** Closed on the earlier engine because a checking step cost 2.5 plain steps: every checked row read its
  own experts from the drive. On Nano 94% of the experts are in memory, so a check costs GPU work only, and three
  things keep that high today: the many-row dense kernels cover Q8_0 and F32 only (`GGMLMatrixKernels.swift:84–118`),
  a block's experts run one row at a time (`FamilyRunner.swift:1553–1577`), and the lookup scans the whole history
  again on every token it does not draft (`FamilySpeculation.swift:41–49`).
- **L1.** Many-row dense kernels for the dense types the served files use (llama.cpp added the same in October 2026:
  PRs 29869 and 30065, 0.22× the matmul time at 8 rows on Metal). Each row keeps one-row decode's bits.
- **L2.** A block's experts in one batch (`encodeFewRowsBatch` already takes per-matrix offsets).
- **L3.** The lookup as an index kept up to date, over the prompt and the reply.
- **L4.** On by default for Nano and DeepSeek behind the controller that pauses it when a round does not pay
  (`FamilySpeculation.swift:140–156`); the four drafter switches (`ORIGAMI_{NEMOCHONK,DEEPSEEK}_{DRAFTER,DRAFTS}`) go.
- **L5, rider.** Tokens a grammar forces (JSON mode leaves one legal token) are fed as one block.
- **Expected.** Nano at 30K, 4 rows: about 105 ms against 4 × 62. It pays from 0.7 accepted drafts a round; a copied
  span runs at 30 ms a token. DeepSeek is read-bound, so its controller will mostly pause.
- **Check.** Each row of a block equals one-row decode (the existing `verify` checks); the bench's `verify` option
  times a block of 2, 4 and 8 rows on a clone with the real dense types. The window's agent turns and one turn that
  edits a file give the share of drafts kept (the request records hold no text, so it cannot be counted beforehand).
- **Later.** Qwen needs `verify` and `keepVerified` for its recurrent state (12–20 h). GLM gets none of its own
  (the author's note): it keeps what the shared kernels give it.

### G · A written token on the GPU (exact)

- **G1 · Nano routes once.** The early router's result is thrown away and the layer routes again; mixer, feed-forward
  read and shared expert each get their own command buffer (`NemoChonkModel.swift:400–420`,
  `FamilyRunner.swift:1393–1440`). Reuse the routing and encode three buffers a layer instead of five or six: 56
  buffers, 28 waits and 28 matmuls fewer a token. 5–12%. 6–10 h.
- **G2 · One-row indexer.** Decode scores one row with the 16-row tile, so 240 of 256 threads work on rows that do
  not exist (`NemoChonkModel.swift:709–733`, `QwenFamilyModel.swift:695–706`, `FamilyKernels.swift:635–679`). The log's
  slope is 0.13 ms per 1K tokens of context: 4% of a Nano token at 30K, 9–12% at 85–96K. 3–5 h; 8–12 h more if the
  profile blames the select.
- **G3 · A fused one-row attention step for Nano,** as Qwen's `qw_attend_step`
  (`NemoChonkModel.swift:736–766`, `FamilyKernels.swift:522–575`). About 16 ms of the attention buffers do not depend
  on the context. 5–12%. 8–12 h.
- **G4 · The pause between two tokens:** 2.6–3.9 ms on Nano, 1–3 on Qwen, with the GPU idle. Start the next pass
  before the token is sent (`FamilyBackend.swift:1355–1423`, `LocalHTTPServer.swift:1037–1053`, `Sampler.swift:64–74`).
  3–5 h.
- **G5 · The codebook staged once for more rows** in the IQ expert kernels: every threadgroup copies the 2 KB
  codebook today (`GGMLMatrixKernels.swift:3066–3072`). 2–5% on every model. 6–8 h.
- **G6 · The keep-alive on a busy GPU.** Nano keeps the GPU busy 88% of the time and the spin shares it
  (`RequestGPUKeepAlive.swift:162–190`). One A/B on the model-free bench (`decode` against `decode,keepalive`); if
  off is faster, it pauses while the GPU is busy.
- **G7 · Qwen's GPU time:** 63–72 ms against the earlier engine's 48–56 on another build. Add Qwen to
  `--bench-family-prefill` (3–4 h), profile by kernel class, and fix what stands out.
- **G8 · Small host items,** each under 1%: the embedding row read from the drive on every token
  (`FamilyWeights.swift:273–308`), an empty buffer committed and waited for at the end of a pass
  (`FamilyRunner.swift:754–758`).
- **Check.** A twin check per kernel; the fixtures' logits equal; the model-free bench before and after
  (`engine-checks --bench-family-prefill nemochonk <tokens> 0 decode`), then GPU milliseconds a token on the
  real model, with equal tokens.

### P · First word (exact)

- **P1 · Save where the next prompt still agrees.** A save is restored only where it was taken: the end of the system
  prompt and the end of the whole prompt. Qwen's prompt ends with the reply opener (`<think>`), which the next request
  renders differently, so the whole-prompt save is never a prefix of the next prompt. No family can be cut back to an
  arbitrary token: each has running state (Qwen 115.5 MB, the others under 256 MiB).
  - **(a)** Find the point B that the next prompt will still share (render the request with one placeholder reply, as
    `systemEnd` finds the system prompt's end, `FamilyBackend.swift:778–786`), stop the read there and save
    (`:1169–1177`). 5–7 h. A temperature-0 reply can differ once, because the last few prompt rows run as their own
    call: the changelog says so.
  - **(b)** Two kept points in memory, B beside the tool boundary (`ToolAnchor`, `:261–279`), so the restore reads
    nothing from disk. 6–8 h.
  - **(c)** With (a) in, a turn that continued in memory and read under 2,048 new tokens skips the whole-state save
    before its first word (`:1264–1271`): 0.5–1.7 s a turn, 8 s at worst. 2 h.
  - **Check:** turn 2 sends turn 1's reply without its reasoning and must reuse everything up to B
    (`FamilyServingRestoreChecks.swift`).
- **P2 · Prompt attention at long contexts.** Per row and layer: the tiled scores, then `index_select` (one
  threadgroup of 1,024 threads a row, four radix passes with atomics, `FamilyKernels.swift:839–907`), then kernels
  that gather each selected row again. `--bench-family-prefill <model> 30000 0 late` says which of the three it is (`fine` fails above about 2,500 tokens);
  that one is rewritten. 10–16 h. It shares its kernels with G2.
- **P3 · A cancelled read keeps what it read.** A stop or a client that gives up loses the whole read (one 69K
  prompt: 147 s and 579 s thrown away, then 621 s to read it again). Save at the last finished call when a read is
  cancelled or the model is stopped; send a keep-alive line every 2 s while a prompt is read, so a streaming client
  neither times out nor is noticed 10–20 s late when it leaves (`HTTPIngressPolicy.swift:257`). 4–6 h.
- **P4 · Saved prompts survive an upgrade.** The digest changes with any edit to its 40 files; 3.7.0.2 changed a
  counter and refused ten saved prompts. When the digest differs, check the folder's canary instead of refusing: a
  build that reproduces it keeps the saves (`PromptCanary`). 3–5 h. Moving the save and reuse logic out of
  `FamilyBackend.swift` into a file the digest leaves out waits for a later release.
- **P5 · Small ones.** `tool_choice: none` keeps the tools in the prompt, as `named` does
  (`ServingProtocol.swift:1799`), 1.5 h. Anthropic and Ollama tool arguments keep the client's key order
  (`ServingWires.swift:53`), 3–4 h. The context size leaves the saved prompts' key if no saved byte depends on it
  (`Commands.swift:263`), 1 h.
- **P6 · Counters for the prompt:** GPU, read and host time of a prompt read, as decode has them, and whether a
  refused guess was asked for later. 2–3 h. They decide P7.
- **P7 · The ordinary turn's reads** (after P6's counters). 200 to 2,000 new tokens read 16–41 GB at 2.7–3.2 GB/s,
  the speed of one drive, although two are there. If the counters show the drives taking turns, read both at once;
  if they show the pool emptied of the experts that writing uses, keep those in place while a prompt sweeps through.
  Up to half of 6–16 s on 94% of the agent's turns.

### M · Memory that holds (exact)

- **M1 · Cuts in proportion** (`MemoryBudgetPolicy.swift`). 242 MiB of swap cut the budget from 20.8 to 6.3 GB;
  1.9 MiB cut 1.2 GB; eight more swap cuts followed under 50 MiB each. The earlier closure of a swap threshold
  rested on cuts of 0.1 GB; these are new. Size a cut by what was swapped and what the others took; find why one cut
  took two thirds of the budget (the context files counted since 3.7.0.2 are the first suspect).
- **M2 · A start that does not trust one moment.** A start with 1.3 GB free took 96 expert slots; 12 s later the
  budget went from 3.9 to 22.7 GB and the owner reloaded by hand. Start at the level the Mac kept, and grow at once
  when memory is free. Also the 26 wiring failures of the same session.
- **M3 · `context_on_disk` `auto`** (`FamilyStatus.swift:125–128`). Since 3.7.0.2 a context in files costs its whole
  size: Qwen at 256K starts with 6.3 GB of experts instead of 15–20 and writes 9.9 tok/s against 10.9–12.0. Raise the
  rule from "a quarter of Origami's memory" to "does not fit beside the model". 2–3 h. The owner's call; files that
  grow with the conversation (8–12 h, medium risk) wait.
- **Check:** the governor's checks with the recorded sequences replayed (`MemoryAutomaticChecks`,
  `FamilyServingBudgetChecks`, `PlanChecks`); then a day of production's `budget` lines.

### H · Hot copy and reads (exact)

- **H1 · The copy follows usage at once.** Swaps are held to 1 GB an hour because each one reads the model's drive
  (`HotCopyKeeper.swift:89–91`). A record that a token just waited for is already in memory: write it into the copy
  from there, outside the allowance. Qwen's 6.4 GB backlog then closes in hours of use, not days.
- **H2 · No start without the copy.** After lending 7.5 GB to Nano's copy, DeepSeek served 20 requests in 27 minutes
  with no copy at all. Use the part that is there while the rest grows back.
- **H3 · Guesses.** 13–23% of guessed bytes are wasted and guesses cover 12–31% of the records not in memory, with two
  refusals for each guess issued. With P6's counter, set the bar from a route trace
  (`ORIGAMI_FAMILY_ROUTE_TRACE`), and stop guessing while a drive is saturated.
- **H4 · `family_short_read_ahead`.** One A/B on DeepSeek's short turns in the window; the faster behaviour stays
  and the switch goes (rule 7).

### F · Faults in serving

| | Fault | Where | Hours |
|---|---|---|---|
| F1 | 503 `stopped` when a request arrives during an unload, although `start_on_request` is on | `ModelFront.swift:833–836`, `:339` | 1–2 |
| F2 | A stream ends with no closing event if the model process dies in a reply | `ModelFront.swift:2207–2223` | 1.5 |
| F3 | One content block Origami does not know makes every later turn fail with 400 | `ServingWires.swift:112`, `:139` | 1 |
| F4 | `/health` keeps the old model's name when a setting is saved while a reload waits | `ModelFront.swift:259`, `ModelScheduler.swift:167–179` | 1.5–2 |
| F5 | The log said it started Qwen and loaded DeepSeek (26 December, 23:33Z) | the front's start line | 1–2 |
| F6 | A time-limit 408 is retried by the OpenAI clients | `ServingProtocol.swift:1137` | 0.5 |
| F7 | A stuck load holds requests for an hour | `ModelFront.swift:104` | 0.3 |
| F8 | A dropped request has two names: `upstream_unavailable` at the front, `cancelled by the client` in the model | the front's request rows | 0.5 |
| F9 | `load_seconds` is 0 in every row, also for requests that waited for a load | the model's request rows | 0.5 |
| F10 | An empty `arguments` string is refused with 400 | `ServingProtocol.swift:1716` | 0.5 |
| F11 | JSON schema value constraints are refused | `JSONMode.swift:111` | 0.5 |

### E · Experiments that are not exact (opt-in, rule 2)

- **E1 · A level that prefers experts in memory.** Before the top-k, the router's score of an expert that is not in memory
  is lowered by a fixed margin, so near-ties go to what is there (Prefetch-Steered Routing, arXiv 2610.34721; CECAR,
  2611.20119). Built in 3.7.1 as `origami_tune.prefer_margin`. Measured on DeepSeek on 2026-12-30, on 1,760 tokens of exact
  replies, on a drive that stalled in many of them:

  | | Same token as exact | GB read a token | tok/s |
  |---|---|---|---|
  | exact | 100% | 0.60 | 2.8 |
  | margin 0.03 | 98.6% | 0.51 | 3.1 |
  | margin 0.1 | 98.0% | 0.39 | 4.1 |
  | `dynamic` (28 December) | 93.8% | 0.21 | 6.0 |
  | `fast` (28 December) | 88.8–90.6% | 0.07–0.08 | 7.7 |
  | margin 1 | 90.5% | 0.06 | 7.2 |
  | margin 2 | 82.3% | 0.02 | 9.3 |

  Margins of 1 and more are no better than `fast`. B2 at 0.1 (one run, 3.7.2): 11 of 12, with `agent_ci` and
  the four code tasks, nothing after `</think>`, at 3.8 tok/s. It is DeepSeek's level `close` from 3.7.3. **Left:** margins
  between 0.1 and 1, and the other models, are not measured.
- **E2 · Qwen's levels, scored** (one run of B2 each): `dynamic` 9 of 12 at 8.8 tok/s, `fast` 10 at 11.7. `dynamic` showed no gain
  over exact. Decide whether Qwen should offer it, and `fastest`, which now drops every routed expert not in memory.

### U · Comfort

- **U1 (N2) · Memory warnings that mean something.** The banner compares the budget with a ceiling this Mac cannot
  reach with apps open, so it shows 85% of the time. Compare with what free memory allows now, forget a cut after
  five minutes, and say "memory was cut" only if the reply also waited for a drive (`SlowedBy.swift:135–139`,
  `MemoryGovernor.swift:64–91`, `DashboardScript.swift:574`, `:1696`, `SlowReason.swift:91`, `Commands.swift:796`,
  `:842`). **Pass:** a normal day shows no memory warning; taking 6 GB away shows one, gone within a minute of the
  memory's return; `status` and `doctor` say the same as the page. 5–6 h.
- **U2 (N4) · How often a saved prompt was restored:** a count beside `last_used` (`PromptCache.swift:18`, `:480`),
  kept across restarts. 2 h.
- **U3 · Setup.** Mistral 5 Nano is offered since 3.7.2. Left: Qwen's exact score with its own n-gram table, for `VettedBuilds.swift`.
- **U4 · Locate…** exists; two gaps: a model given by path is refused (`Storage.swift:1141`) and a variant keeps
  the old path (`:1157`). 1.5 h.
- **U5 · Load time by phase** in the log (0.5 h), then the tokenizer built beside the weight load (1–2 h).
- **U6 · Cleanup:** about 150 dead lines (`PLEHash.swift`, `lateMissSkip`, `qwenPrefillScope`, a dozen unused
  members; the list is in the kit's notes) and five names left from the earlier engine. 2 h.
- **U7 · Setup's advice for Macs with 16 GB** needs one run on the 16 GB Air first.

### T · The loop

- **T1 ·** The hammer check takes 152 of the suite's 501 s: shorten it. 1 h.
- **T2 ·** A script that makes a header-only clone of a served GGUF on the internal drive, for model-free benches.
  1 h.
- **T3 ·** The window's runner: 3.7.0.2 against 3.7.1 on each model, one table of GPU ms, read wait, first word
  and tokens equal. 2–3 h, in the kit.

## 3. After 3.7.2, largest first

- **A cheaper verify block (L).** Drafting keeps 30 of 32 drafts on copied code, and gains nothing: a block of three rows takes
  117–165 ms on the real Nano, about three plain steps, against 2.06 with every expert in memory. Tried for 3.7.2 and left out: guessing
  the next layer's experts for the block's rows, as a plain step does. The bits were the same and a block took 122–159 ms against
  125–168, but prose was written 1–2% slower in both rounds (35 → 45 MB read a token). Still open: run the block's resident
  experts while the others are read.
- **A cancelled read keeps only finished calls (P3),** of up to 32K rows: a 20K prompt cancelled half-way starts over. Smaller calls
  read the experts again.
- **A fixed `memory_limit` climbs back slowly.** After another app took 6 GB and gave it back, automatic memory was above its old
  level within a minute; a limit of 19 GB stayed at 10.3 GB for the 77 s watched after (it needs 40 s quiet and the floor and 2 GB free).
- **Small leftovers of 3.7.1:** tokens a grammar forces fed as one block (L5); JSON schema value limits are accepted and not
  enforced; the DFlash2 drafter code no server path uses.
- **Drafting for Qwen** (the recurrent state's `verify`), once L has paid on Nano.
- **Eviction by expected reuse.** Replay a route trace offline against the present policy and against the best
  possible one (reported elsewhere: 36.5% of hits with LRU, 41.4% with a reuse rule, 59.6% at best; arXiv
  2610.36564). Build only what the replay shows.
- **N3 · One model over several Origamis, and Origami-PS5: a study.** Whole requests to a free machine; layers
  split between machines (the memories add up, the machines still work in turn); experts read from the other machine
  (a trip at every layer); prompts read on the faster one. **On paper and with one small script first:** the round
  trip and throughput between the machines, wired and Wi-Fi, then a token's time predicted for each split from the
  recorded reads and GPU times. Open: Metal and Vulkan do not compute alike; one machine leaving in a reply; a key
  and encryption between them.
- **Checkpoints for deep rewinds** (14–20 h): the running state written at each call end of a prompt read, for a
  client that edits the middle of a conversation.
- **Hot experts decoded to an exact 4-bit form** (IQ3_S values are odd 1–15 with a sign): about 4% net on Nano,
  16–24 h.
- **Joined small kernels** for DeepSeek (3–6%) and Nano (2–3%): 12–20 h. Nothing is written for GLM alone.
- **The routing choice made on the GPU,** one or two syncs a token: at most 3–6 ms on Nano, 30–50 h; G1's number
  decides.
- **Saves that write only the new rows** (12–16 h); **lossless compression of the saved context** (arXiv 2610.38210:
  0.71× on disk, bit-exact).
- **Not exact:** resident experts from a higher-bit file and reads from a lower-bit one (arXiv 2612.16084); a
  low-rank stand-in for a missed expert instead of dropping it (2608.21240); reasoning effort chosen for each step by
  the small reader (2603.07915).
- **The engine as more than one module,** so a dashboard edit does not recompile 50K lines.
- **Open from the small reader:** Mistral 5 Flash not run on a real model.

## 4. How a release is made

1. `python3 -B scripts/arithmetic-digest.py`, one release build without warnings, the full suite with no model
   loaded, `Tests/cli-checks.sh`, `Tests/error-register-check.py`, and the other scripts in `Tests/` that CI skips.
2. The window: the release candidate against the running version on each model, on rule 4's counters with equal
   tokens; B2 where replies may change; a restart in a conversation; one picture a model.
3. Results into the changelog and this file. Merge, deployment and the push wait for the owner.

## 5. Closed with numbers (rule 8)

Reasons and records are in the earlier roadmaps (see the top) and in the audit folder they name.

**Reopened by this plan, and why**

- *Drafting.* Closed where each checked row read its experts from the drive. Nano holds 94% in memory: item L.
- *A threshold on swap cuts.* Closed on cuts of 0.1 GB; 3.7.0.2 shows one of 14.5 GB after 242 MiB of swap: M1.
- *Host time between tokens.* Closed on the earlier Qwen engine (a menu of 2.8 ms); the family engine idles
  2.6–3.9 ms on Nano: G4.

**Still closed**

- **Levels:** every Qwen skip level on the earlier engine (7.3–13.6 points lost for +42% at best); levels scoped to
  thinking; importance-ordered half experts; fewer experts a token; early exit; the substitute level; background
  reads for the drop level; DeepSeek's drop level (22% of exact's tokens lost at +69%); a model that only reads and
  an exact audit (skipping agrees on 89–91% of tokens, the audit needs 99.5%); a big model as reviewer of a small
  one by verdict (6 of 14 after review against 7 before).
- **Kernels:** Q6_K rows (157 GB/s, at the memory's bandwidth); Q4 dense weights made by Origami (6.85–7.35 ms,
  not exact); tree-ordered sums (1.15× and 1.01×); the z-innermost attention order (1.02×); faster prompt matmuls
  (ggml's `mul_mm` is 70% of the prompt's GPU and near the bandwidth); the late tile, the down lanes, the 65K step;
  BF16 router weights; a second pre-routing guess; experts decoded to Q8_0 or f16 (no faster per weight, 2.5–4.6× the
  memory); experts or the router on the CPU (a sync, and other bits); idle lanes of the 768- and 640-wide matrices
  (changes the order of sums); a cheaper head (every logit is needed); the Neural Engine or the CPU's matrix units
  for decode.
- **Memory:** limits near the ceiling; lossless compression of experts in memory (0.6–2.3%); cache admission by
  expert size; shrinking while idle; the measured-start margin; a learned start; a lower automatic floor than three
  quarters of free memory (real swapping starts under 1.5 GB).
- **Reads:** records split or aligned on two drives (7.1% against a cost of 6–9 h); demand-first (tried twice);
  guesses fired at demand submission (three times); more lanes, chunking, coalescing; a purgeable expert tier;
  compression of experts on disk; a full drive refresh as a speed item (`idle_refresh` rewrites the slow parts);
  a cache refill after a prompt (12 more misses a token for the first 100).
- **First word:** the split of short-turn prompts; self-speculative prefill (arXiv 2612.33266: needs trained maps).
- **Builds:** the Qwen Coder prune (0 at the same memory); lower-bit Qwen builds (owner, 2026-12-08); MLX, NVFP4,
  packs and MTP heads (removed in 3.7.0).
- **Other:** a draft model on Metal (break-even or slower in two studies of 2026 and here); exact cache policy
  changes without a trace replay; a harder task set than B2, until the owner names a margin; trained pre-routers and
  router fine-tuning (they change the reference).
