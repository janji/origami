# Origami roadmap

The single work queue. Since 2026-12-16 it holds one plan: only what is worth testing toward the owner's speed goals.
Cheap gates come first, real-model tests sit in two grouped windows, and nothing is built before its gate passes. A
failed gate closes its item in one line. With agents in parallel the plan takes about 19–23 hours of wall clock if the
gates fall as the audit expects, and up to about 31 if every gate passes. The owner allows more than 24 hours when it
pays (2026-12-16).

**3.7.0, one engine for every model, is done (2026-12-27).** First in the queue now: **3.7.1**, its leftovers.

**3.7.0.2 (2026-12-28)** fixed replies crawling at 0.1 to 1 tok/s with the context in files (Qwen at 256K): the files were not counted
in the memory plan and read as free memory between requests. It also removed `ORIGAMI_EXECUTION` and `ORIGAMI_NO_BFLOAT_MATRICES`
and brought `docs/settings.md`'s `context_on_disk` rows up to date.

- New abilities: drafting for GLM, experts queued before routing, rewinding inside a conversation.
- Qwen's `dynamic` and `fast` levels have not been measured on the family engine; only `exact` has.
- Score Qwen's vetted build with its own n-gram table (B2's 12 tasks; about 30 GB to download): setup offers it on the score
  taken with a larger table. Then put the new score in `VettedBuilds.swift` and docs/models.md.
- Offer Mistral 5 Nano (ISTA-DASLab's IQ3_S, 43 GB) in `origami setup`: the fastest model measured on 3.7 (B2's 12 tasks first).
- Locate… on the dashboard for a GGUF moved by hand.
- A setting saved while a reload waits for a reply: the reload loads the right model, but `/health` keeps the name the
  model setting had when the reload was asked for (`ModelFront.reload` fixes the id too early).
- `context_on_disk` `auto` (owner's call, open since 3.7.0.2): a context in files now counts its whole size against the experts,
  while one in memory takes only what the conversation has used. So `auto` costs Qwen at 256K on a 32 GB Mac 6.8 GB of experts
  where `false` costs about 1.9 GB at 70K tokens. Either raise the rule (a quarter of Origami's memory today) to what cannot fit,
  or let files grow with the conversation as the state in memory does. Measure both on a 70K agent turn first.
- Setup's advice for Macs with 16 GB.

**Next, on the owner's order of 2026-12-27.** N1 and N2 belong to 3.7.1; N3 is a study, and nothing is built before its gate passes.

**N1 · Why Nano is hardly faster than Qwen, and make it faster**

- **Seen (3.7.0, M2 Pro 32 GB, everyday use):** Nano, 43 GB, writes 13.5–15.4 tok/s in a 30K conversation. Qwen, 110 GB, writes 7.8–12.2
  in short ones. The owner expects much more from a model less than half the size.
- **First clue, one reply (242 tokens, 85K context, 12.9 tok/s, 77 ms a token):** GPU busy 59 ms (76%), waiting for reads 7 ms, the rest
  7 ms; 94% of the experts were in memory. So here the GPU is the limit, not the drive or the hot copy.
- **Likely reason, to prove:** the file's size does not set the work of a token. Both models run 10 of 512 experts a layer, of
  about the same size (1–2 MiB); Nano has 40 layers and Qwen 48. That alone predicts about 1.2 times Qwen's speed, not 2.5.
- **Measure first:** milliseconds a token by part (attention or recurrent, experts, dense, head, sampler, host) for both models, in the
  same run, warm, at 1K, 30K and 85K context; and Nano's no-miss floor. Compare with the records in NC4 and window 5 below: they
  are from the MXFP4 build, and the IQ3_S build uses other kernels.
- **Then try, largest part first:** the IQ3_S expert kernel, wider dispatches (NC4 d), fewer command buffers and waits between
  layers, what grows with the context. Drafting stays closed unless the floor shows that a checking step became cheaper.
- **Pass:** at least 10% faster at 30K with the same tokens. If the floor is within 10% of today's speed, close it and say so.

**N2 · The memory warnings that never go away: use the memory, or cut the warning**

- **Seen:** with ordinary apps open the dashboard says all day that Origami "holds itself to 18.8 GB of the 24.1 GB it may use": in the
  *Slowed by* banner, on the Memory card, and as "Slower than usual" on the last request. Nobody can act on it.
- **Why:** the 24.1 GB is what this Mac could give with little else open. Other apps and macOS held about 11.6 GB of 32, so it was out
  of reach. The banner shows when the budget is under 85% of that ceiling (`SlowedBy.memoryShort`, and `lower` in
  `DashboardScript.swift`), which is the normal state here. `memoryShort`'s own comment says a normal state is not to be reported.
- **Do, in this order:**
  1. *Use it.* Whatever is really free above the floor is taken (3.6.0.2 does this after 10 s). Check on a day of `budget` lines that no
     free memory is left unused, and settle W19's floor (1 GB lower).
  2. *Compare with what is reachable,* not with the ceiling: total memory less what other apps hold less the floor. At that level the
     state is normal: no banner, no mark, no "for now".
  3. *Warn only when it can be acted on and matters:* a cut in the last few minutes that made replies measurably slower, or one app that
     alone holds several GB more than usual. Say it once, in one place, and let it go away by itself.
- **Pass:** a normal working day with apps open shows no memory warning; a test that takes 6 GB away shows one, and it clears within a
  minute of the memory coming back. `origami status` and `doctor` say the same as the page.

**N3 · One model over several Origamis (and Origami-PS5): a study**

- **Question:** can two or more machines at home run one model faster, or a larger one than any of them can alone? The candidates are Macs with
  Origami and a console with Origami-PS5, the owner's engine for the PS5.
- **Ways to split, cheapest first:**
  1. *Whole requests:* each machine holds the model, and a front sends each request to a free one, a conversation always to the same
     one. No faster for one person; useful for agents that work side by side. Nearly no new engine code.
  2. *Layers:* each machine runs a part of the layers and passes on the state (some KB a token, one trip a machine). The memories add up,
     so fewer experts come from a drive. The machines still work one after the other, so it helps where reads dominate
     (DeepSeek, GLM, Qwen with little memory), and hardly where the GPU does (Nano, see N1).
  3. *Experts:* the other machine is a faster place to read or run experts than the drive. It needs a trip at every layer, 40 or more a
     token, so the network's delay decides.
  4. *Reading prompts* on the faster machine and handing over the conversation's state, which is gigabytes long at large contexts.
- **Open:** the two engines compute differently (Metal and Vulkan), so a split over both is not exact and saved prompts are not
  shared; different builds of a model; one machine leaving in the middle of a reply; an API key and encryption between them.
- **Gate, on paper and with one small script, before any engine work:** the round trip and throughput between the machines, wired and
  Wi-Fi; then a token's time predicted for each split from the recorded reads and GPU times. Go on only if one split predicts at least
  1.5 times one Mac's speed for a model we support, or runs one that no single machine here can. Otherwise only the first way stays.

**N4 · Saved prompts: how much each one is used** (owner, 2026-12-28)

- **Today:** a saved prompt shows its tokens, its size, whether it is kept and when it was last used (`last_used` in `/v1/prompts`,
  on the dashboard and in `origami prompts`). Nothing counts its uses.
- **Add:** the number of times it was restored, in the index beside `used`, shown wherever `last_used` is. Other figures (when it
  was saved, the reading time it spared) only if they cost nothing extra.
- **Pass:** two requests that restore the same saved prompt raise its count by two, and the count is still there after a restart.

**Second, since 2026-12-18, on the owner's order: NemoChonk** (Mistral 5 Nano and Flash), the section
after the rules. What is still open in sections 2 and 3 waits behind it: W14's scripts, W16b's rerun, W21's rest and
the overdue switches. W19's poll keeps running beside production.

The earlier queue and its records are the 3.3.9 roadmap: `git show e91e1ae:ROADMAP.md` (tag `v3.3.9`). The IDs that
code, docs and the changelog cite are found there: S1, R2, C5, D4, N7, O1–O17, and sections 0.5–0.24, 7 and 8. Older
IDs (R14, R19) are in earlier history: `git log -S'R14' -- ROADMAP.md`.

The audit behind this plan is in `~/origami-335-kit/audit-20261216/`; its README lists the files. It had:

- 18 analysts and 3 strategists;
- a skeptic for each of 32 candidates, and a second one for the 21 that the first kept;
- a critic;
- an independent review by Antigravity (Gemini 4 Neon). Its 47 new or conflicting findings were checked the same way,
  and 5 were kept.

On 2026-12-17 the owner asked whether all available memory is claimed and swap avoided. The answer is the memory
part of section 1, with items W18 and W19; its records are `findings/ram-study.md` in the same folder. That study was
cut short by a usage limit: it rests on measured outputs and a read of the code, and no skeptic has checked it.

Every number below comes from there.

## 0. Rules of the road

**Goals** (owner, 2026-12-16; ideals to aim at, not gates)

| | Exact | Not exact, comparable in intelligence |
|---|---|---|
| Qwen3.8-Flash-Next | 15 tok/s | 20 tok/s |
| GLM-5.3-Flash | 8 tok/s | 10 tok/s |
| DeepSeek-V4.1-Flash | 8 tok/s | 10 tok/s |

**Rules**

1. **Phases in order, tracks side by side.**
   - Inside a phase, agents work in parallel on files that do not overlap.
   - Timed runs share one slot: one bench, replay or leg at a time, and no compile while it runs (the kit's lock).
   - Each item's result goes into its State.
2. **Exact by default:** identical tokens, logits and state.
   - A change that changes replies is opt-in. It must pass the owner's bar of 2026-12-08: at least 10% faster than
     exact, and at most 1 point of exact's next tokens lost per 8% of speed.
   - The bar is measured along exact's reply, on replayed agent turns:
     - at least 2,900 scored positions over 7 turns per leg;
     - a reply cap of 2,048;
     - every position of a reference whose `reasoning_closed_by` is set left out (the think closer still forces at
       1,024 thinking tokens, or on a repeat);
     - every reference run first, then the exact agreement leg, then the own-reply speed legs as exact, level, exact,
       level;
     - at most 1% of the positions where exact was at least 0.9 sure may flip.
   - A level that passes then runs **B2**, the 12 checkable tasks. It passes at 11 of 12 or more, with `agent_ci` and
     the four code tasks among them, and no reasoning after `</think>`.
   - B2 screens for breakage; it cannot prove comparability (12/12 against 10/12 is p 0.48).
   - Another build of a model is judged on B2, and the owner chooses.
3. **Decide on counters, never on tok/s.** tok/s moved 6–23% between loads of one build.
   - These repeat within 0.5%:
     - Qwen's kernel ms, `decode_gpu_union_seconds − decode_armed_stall_seconds` (CV 0.2% with the hot copy, ~0.5%
       without);
     - misses and bytes per drive along an equal memory path (within 0.1%);
     - the Family's decode-only GPU time, `phase_counters.decode.drive_activity.wall_seconds.gpu`. The serve log's
       per-reply seconds include prompt work.
   - These are noisier:
     - Qwen's host ms: CV 6.7%, because it tracks misses. Less 0.85 ms per layer-0 miss, it is good to ~0.14 ms;
     - stall per miss: 2.3% with the copy;
     - the Family's read wait per MB per drive: 4–13%.
   - So:
     - a kernel change needs one load per arm;
     - a host change, judged as kernel + host at equal misses, needs one load to see 3% and 2–4 loads to see 1 ms;
     - a read change needs about 9 legs per arm to see 3% on Qwen, with the copy state fixed;
     - a Family read change needs a replay (W7) before any live pair.
4. **Pin what moves** (the owner's word, W1).
   - One explicit `memory_limit` per model, below what the window's Mac holds that day without a cut.
   - The same hot-copy state in every leg of a comparison, with the test folder's memory history set aside.
   - Nothing else loaded: Pi paused, llama-swap's 35B unloaded, production stopped.
   - `origami refresh --model <name>` right before each DeepSeek window (280 s or more), and each leg's model-drive slow
     share recorded.
   - A leg with a memory cut or swap is discarded. A change to memory planning gets one more leg in automatic mode.
5. **Window safety.**
   - The kit's `guard.sh` runs throughout.
   - A new binary reads the model drive only as the kit's launchd job behind the launcher. Started from a shell, it
     raises the Removable Volumes dialog, which hangs the drive for production too.
   - Nothing compiles during a timed run.
   - Production's data folder is never written without the owner's yes (W1b).
6. **Gate before build, and rank the builds.** This is the plan's own rule, derived from the audit's "about 1% of a
   token for a few hours".
   - Build an item only when its gate shows about 1% of a token or more for each 2–3 hours of build. For first word,
     the line is 1 s a turn or 5% of a long prompt.
   - Phase C builds what passed in order of gain per build hour. An item that clears the rule is built even past 24
     hours.
   - A kernel change is shown bit for bit first: a twin kernel compared with memcmp, as `--bench-gather-tiles` and
     `gguf_queued_decode_matches_joined` do.
   - Until a live counter confirms it, a bench gain counts live at 0.16–0.59 of itself on Qwen (B6; c1b925c kept 0.19)
     and at 0.5–1.0 on the Family's critical path.
   - Nothing on the non-exact path is built before the drop leg (W11) passes.
7. **One release.** A change to a file the arithmetic digest covers makes that engine's saved prompts read again once.
   `QualityDial.swift` is covered for every engine, and `GGMLMatrixKernels.swift` for Qwen's GGUF and the Family.
   - So changes ship together: the digest, one full suite, one release build, one deployment, one push (W20, W21).
   - Merge, deployment and the push are the owner's.
8. **Experiment switches** become the default or are deleted within one release (`docs/switches.md`). Three are
   overdue:
   - `origami_thinking_only`, closed by arithmetic: 85–94% of a level's loss is in thinking;
   - `origami_tune.delayed_experts`, closed by measurement: it lost 5–7 points and was slower than exact;
   - `origami_tune.family_short_read_ahead`, which W16b uses first as its A/B key.

   Deleting them (about 190 references in 20 files) is housekeeping for the release W20 makes. It is not a speed item.
9. **Do not retest without new evidence.** Each of these was closed with numbers on 2026-12-16 or before. Reasons and
   reopen lines are in the audit folder. A killed candidate had one skeptic; *contested* means one skeptic kept it and
   the other killed it.
   - **Levels:**
     - every Qwen skip level: with the copy, the read wait is 31 of 96 ms, so removing all of it is +42%. That is worth
       5.3 points, against 7.3–13.6 lost;
     - levels scoped to thinking;
     - importance-ordered half experts;
     - fewer experts per token;
     - drafting and batched forced tokens;
     - early exit;
     - the substitute level: 111–127 ms, closed by O52;
     - background reads for the drop level, which need 5.1–6.5 GB/s for 3–4%.
   - **Qwen host and kernels:**
     - host bookkeeping: memory probes, eviction scans (*contested*), hit pinning, file checks, keep-alive waits, the
       readout tail and the GDN pool drain. Each is under 1% of a token, and the whole menu is at most 2.8 of the
       8.6 ms;
     - the late tile, the down lanes and the 65K step;
     - BF16 router and index weights: 1.1–1.6 ms, counting the ~94 slots they free, for 5–8 h of build. That is under
       rule 6, though both of Antigravity's skeptics kept it;
     - the second pre-routing guess: about 1% of a token for more than 10 h.
   - **Memory:**
     - limits near the ceiling, which swap or get cut;
     - a lower automatic floor, until W19 measures it;
     - wiring the cache: already done, see section 1;
     - lossless compression of experts in memory: the quantized bytes are near random. The bound is 0.6% on the 1214
       and 2.3% on Qwen;
     - cache admission by expert size: at most 1.4% fewer misses on the 1214, and Qwen's nine size classes are in;
     - a threshold on swap cuts: the cuts after a swap increase under 64 MiB cost about 0.1 GB on average;
     - shrinking while idle: a loaded model is idle 8% of its loaded time, and an unload already returns 17 GB;
     - Qwen's planned bounds and the `max_tokens` hold (*contested*): the room join found no Qwen tokens with 2.5 GB of
       headroom on this Mac;
     - Qwen memory legs (*contested*);
     - the measured-start margin and growth gate: under 0.1%;
     - the Family overhead ratchet;
     - the phantom bounds.
   - **Reads:**
     - decode records split or aligned on Qwen: measured −4% and −8% on two drives;
     - aligned reads on the Family: at most 1.1% realistic, 2.5% bound. They reopen only through W7's variant;
     - demand-first on the Family: tried twice;
     - guesses fired at demand submission: tried three times;
     - more lanes, chunking and coalescing;
     - a purgeable expert tier;
     - a full drive refresh as a speed item. It stays maintenance: −6 to −9 ms for about an hour. Shipped in 3.6.0.1 in
       another form, on the owner's word: `idle_refresh` (off by default) rewrites 8 MiB at a time while nothing runs, once
       the drive reads the files slowly. Settled on 2026-12-26: a rewrite cures exactly the data it touches (660 to 3,216 MB/s), and 3.7.0 rewrites only the slow parts;
   - **Family kernels:**
     - the values and indexer parts of F-kernels;
     - the single-row cleanups and the guess moved off the router wait (*contested*), unless W3 reopens them.
   - **First word:**
     - the split of Qwen's short-turn prompts: 0.4–1.25 s for 6–10 h;
     - the prior save wait, whose stated mechanism does not hold.
   - **Builds:**
     - the Qwen Coder prune: about 0 (−3% to +3%) at the same memory. It reopens if the owner asks for a coding build;
     - a GLM prune download;
     - lower-bit Qwen builds (owner, 2026-12-08).
   - **Other:**
     - branch `3.5`'s items as built;
     - exact cache policy;
     - the hot copy's ranking, which already puts the most-missed experts first;
     - new counters (*contested*): the records already give what the gates read;
     - a harder task set than B2 (*contested*). It reopens only if the owner names a margin (W1g).

## First in the queue: NemoChonk (Mistral 5 Nano and Flash)

Ordered by the owner on 2026-12-18: highest priority, the shortest plan that works, as few windows as possible.

**The models** (shapes read from the repositories on 2026-12-18). llama.cpp runs both (`general.architecture`
`nemochonk`), so there are GGUF files and a reference that runs on this Mac.

| | Nano 95B (6.7B active) | Flash 422B (24.1B active) |
|---|---|---|
| Blocks | 40: 32 recurrent and 8 sparse attention; 28 with experts and 4 dense | 52: 40 and 12; 36 and 4 |
| Experts | 512 a layer, 10 a token, one shared; two matrices each, at a latent width of 768 | the same, at 1,536 |
| LM Studio's MXFP4_MOE file (the published expert weights, Q8_0 elsewhere) | 55.2 GB; a record 3.34 MB, 936 MB a token; about 4.6 GB always loaded | 240 GB; a record 11.7 MB, 4.2 GB a token; 15.7 GB always loaded |
| ggml-org's IQ2_M file (IQ2_S and IQ3_S experts, Q8_0 elsewhere) | 37 GB; a record about 2 MB, 280 a token; 4.5 GB always loaded | 158 GB; a record about 7 MB, 360 a token; 15.7 GB always loaded |
| ggml-org's MXFP4 file (the published expert weights, BF16 elsewhere) | 59.9 GB; a record 3.3 MB; 8.4 GB always loaded | 255 GB; 30 GB always loaded, so it cannot load on 32 GB |

**The route.** A third forward pass on the family engine, beside `GLMModel` and `DeepSeekModel`, with every size read
from the GGUF. One build then serves both models. All the work is done on Nano's MXFP4_MOE file (the owner's choice,
NC0b), and Flash gets one smoke run. `GGMLMatrixKernels` already runs every type these files use (IQ2_S, IQ3_S,
Q8_0, MXFP4, BF16).

**What this plan leaves out, to stay short**

- No audit, no skeptics and no per-item gate for the bring-up: its gate is the fixture (NC1). Rule 6 applies again
  only to the tuning (NC4).
- No test of anything the other models already settled. Proven work is switched on from the start, and closed work
  stays closed (the two tables under NC4).
- No quality level, no MTP speculation, no experiment switch, and no new kit beyond one script.
- B2 once. Rules 1, 3, 4, 5 and 7 apply as written.

| Step | Wall clock | What | Production |
|---|---|---|---|
| NC0 | minutes | The owner's word | serving |
| NC1, NC2 | 10–16 h, four agents side by side | The fixture, then the build. All of it is model-free | serving; compiles allowed |
| Window 1 | ~1.5 h | NC3: proof on the real file, B2, the record that ranks the tuning | stopped |
| NC4, NC5 | 1–2 days | Only the tuning that window 1's record selects; images | serving |
| Window 2 | 1.5–2 h | NC6: confirm, the IQ2_M build, one image, Flash's smoke run | stopped |

**Expected, not goals** (scaled from Qwen's token: the same 512 experts, 10 a token, and on the MXFP4_MOE file the
same bytes read a token as Qwen IQ3_XXS, which writes 9–10 tok/s): Nano 5–8 tok/s at window 1 and 8–10 after tuning;
the IQ2_M build reads 40% fewer bytes a token; Flash 1–2 tok/s.

**NC0 · The owner's word** (minutes)

- **(a) A fourth model.** AGENTS.md names three. A yes makes NemoChonk the fourth, and the docs follow at the release.
- **(b) The file.** LM Studio's MXFP4_MOE for Nano. The published expert weights are already 4-bit (MXFP4), so this
  build loses nothing on them, and the rest is Q8_0. ggml-org's IQ2_M is the second build: it requantizes a 4-bit
  source and has no quality measurement, so B2 judges it in window 2 (rule 2) and the owner chooses. Builds whose
  `general.architecture` is `mistral5` (antirez, danil-van) are another converter's layout and do not load.
- **(c) The model drive.** The DeepSeek 1017 Coder is deleted, so 273 GiB are free: both Nano files with the image
  file (96 GB) and Flash's IQ2_M (158 GB) fit.
- **(d) The internal SSD** had 13 GiB free. Nano's whole expert set is 48 GB on the MXFP4_MOE file (30 GB on the
  IQ2_M one). With a hot copy the windows run with it; without one they run with `hot_copy` off, and the copy is
  confirmed from production's counters after deployment, as W6 is.
- **(e) Window 1:** production stopped for about 1.5 h, Pi paused, the 35B unloaded. It interrupts W19's days in
  automatic mode.
- **State:** answered 2026-12-18.
  - (a) Yes.
  - (b) LM Studio's MXFP4_MOE.
  - (c) The Coder was deleted the same day through production's own storage job, and the rest of its folder by hand;
    production kept serving the 1214. W15 and the Coder's rows in section 1 are history.
  - (d) The room on the internal SSD is being handled in another session.
  - (e) Yes.

**NC1 · The fixture** (3–4 h; model-free; first, because everything else is checked against it)

- llama.cpp at a commit that runs `nemochonk`, built in a scratch folder, CPU only. It never opens the model drive.
- A tiny `nemochonk` GGUF with random weights: the real head sizes, one block of each kind, 16 experts, and a top-k
  small enough that a short prompt passes it.
- From llama.cpp on it: each block's output and the logits for three token sequences. One is longer than the top-k.
- A vocabulary-only GGUF from the real file's header (a 42 MB range request). From it, the token ids of fixed
  conversations rendered by llama.cpp: plain, system, tools, a tool result, each reasoning effort, an image.
- **State:** done 2026-12-19, in `~/nemochonk-work/` (README in `fixture/`; llama.cpp a4e65a8). Three tiny models with the
  same random weights: quantized like the real file, all F32, and with Flash's settings (`router_bias_space` logit,
  `ssm.decay_min` −20); the vocabulary GGUF and 12 rendered-conversation fixtures. No image fixture (NC5).

**NC2 · The build** (8–12 h; four tracks whose files do not overlap)

- **(a) Family plumbing.**
  - `ModelFamily.nemochonk`, and `ModelGeometry` from the GGUF with its per-block lists.
  - The 46 places that branch on the family, the wizard's vetted builds among them.
  - An expert record of two matrices at the latent width, where the family assumes three at full width
    (`FamilyWeights`' banks, `expertParameters`, the plan's sizes).
  - GLM's and DeepSeek's fixtures stay bit for bit.
- **(b) The forward pass,** `Family/Models/NemoChonkModel.swift`, with its kernels in `FamilyKernels.swift`:
  - the three residual streams with fixed read, mix and write weights, and the experts' shortcut read;
  - the recurrent mixer: three delta steps a token on a 64 × 128 state. Its scan is staged and its buffers pooled
    from the start, as Qwen's results say;
  - sparse attention with one key/value head and the per-token indexer, on the existing `index_*` and `attend_*`
    kernels;
  - squared-ReLU dense, shared and latent routed experts, and the routing;
  - written the way the family writes it: a prompt runs layer by layer over all its rows; expert runs are grouped;
    resident experts run while the others are read; the model's part of the next-layer guess; the three hooks
    (`stateParts`, `restored`, `memory`).
- **(c) Tokenizer and wires:** the `tekken-num3` pre-tokenizer (refused today), the GGUF's template, the reasoning
  effort, and the reasoning and tool-call markers in `ServingProtocol`. An image gets the text-only line until NC5.
- **(d) The downloads,** in the background from the start, to the model drive: Nano's MXFP4_MOE (two shards) and
  its `mmproj`, then Nano's IQ2_M, then Flash's IQ2_M.
- **Pass, which opens window 1:**
  - every block's output matches the fixture (cosine 0.9999 or more), with the logits' first choice equal at every
    position;
  - token ids equal on every fixed conversation;
  - the full suite, a release build without warnings, cli-checks and the error-register check.

  That binary is the release candidate: nothing is rebuilt after the window.
- **State:** built 2026-12-19 on branch `nemochonk`.
  - Against llama.cpp: last-position logits cosine 1.00000 (max |diff| ≤ 0.002) on the F32 and Flash fixtures, top-1
    equal everywhere; 0.9998–0.9999 on the quantized one, which is llama.cpp's CPU quantizing activations to Q8_0. Every
    position decoded one at a time matches except where the indexer's top-k ties at exactly 0 (llama.cpp sorts with an
    unstable `partial_sort`; Origami takes the lowest position): one or two positions of 40, then the recurrent state carries
    it. `family_reference_logits` now scores every position and allows 1 in 20.
  - Token ids equal to llama.cpp's on every fixture and on the window's three real prompts
    (`nemochonk_tokenizer_matches_llama_cpp`). GLM's and DeepSeek's 160 family checks pass.
  - Release build without warnings, cli-checks, error-register check: pass. Full suite (window 2, d7616f8): 880 of 883;
    the three failures were the new refusal wording, a one-expert router the GGUF padding rule flattened (now only
    four-dimension files are unpadded) and the stale Qwen digest (regenerated). All three pass at 752c7ed. Full suite again at dcc0503 (window 6): **884 of 884**; cli-checks and the
    error-register check pass.
  - Found on the real files: LM Studio writes every tensor with four dimensions (the GGUF reader now drops trailing
    size-1 ones, as ggml does); the serving path capped vocabularies at Qwen's 248,320.
  - The setup wizard has no NemoChonk step and no vetted build: none is scored yet (`serve`/`model add` take the GGUF).

**NC3 · Window 1** (~1.5 h; the guard throughout; every binary as the kit's launchd job, rule 5; one script)

1. llama.cpp on the real file: three prompts (60 tokens; about 2.5K, past the indexer's 2,048 keys; one with tools),
   64 greedy tokens each with their probabilities.
2. Origami along llama.cpp's replies, scored as rule 2's agreement leg. **Pass:** the first token is equal on all
   three, and at most 1% of the positions flip where llama.cpp was at least 0.9 sure. A fail ends the window.
3. A three-turn conversation with a tool call and a restart in the middle: the saved prompt restores, and reasoning
   and the tool call parse.
4. The record that ranks NC4: a 200-token reply after a 60-token prompt, twice; one 8K-token prompt read from nothing.
5. B2 at exact, at the model's default effort. **Pass:** rule 2's line, 11 of 12.
6. One replayed turn of the 1214: tokens equal to 3.4.0's, because shared family code changed.

- A pass makes text-only Nano supported. Merge, deployment and the push are the owner's.
- **State:** done 2026-12-19 01:06–01:36 local (Pi paused, production stopped), binary df98961, records in
  `~/nemochonk-work/window/run-20261219-0106/`.
  1. Agreement along llama.cpp's greedy replies (64 tokens on 50, 2,998 and 165-token prompts): 188 of 192, no flip
     where llama.cpp was 0.9 sure (0 of 107). Prompt lengths equal. **Pass.**
  2. Tool calls parse (`get_weather` with its JSON), reasoning splits off, the result is used. The restart part was not
     shown: the conversation was 304 tokens, under the 512 a save needs; restore after a restart was shown on the tiny model.
  3. The record (no hot copy, 21 GB, 4,820 slots): 200-token reply 12.7 and 13.3 tok/s (12.5–12.9 in the log), first
     word 2.7–2.9 s; a 9,316-token prompt from nothing: first word 37.1 s, of which GPU about half (layer experts 27.6 s,
     reads 28 s, overlapping). Writing 3–4× the plan's expectation.
  4. B2 at exact, effort high: **12 of 12** in 12.3 min, `agent_ci` and the code tasks among them.
  5. Window 2 (01:43–02:02, `run-20261219-0143`): the 1214's reply to the long prompt is the same 96 tokens on 3.4.0
     and d7616f8. A restart with a 1,872-token conversation restored 1,914 of turn 3's 1,924 tokens, and the tool call
     stood.
  - Flash IQ2_M (NC6 item 4, run early): loads in 16.1 GB resident with 756 slots at 22 GB; its first 16 greedy tokens equal
    llama.cpp's; 2.2 tok/s.

**NC4 · Tuning, in the order of the results on the other models** (after window 1)

*On from the start.* These are shared code or NC2's shape: nothing to build and nothing to test. Window 1's record
only shows that each is active.

| | Optimization | Measured on the other models | On NemoChonk |
|---|---|---|---|
| 1 | Published low-bit experts, read natively | DeepSeek 5.0 against 1.5 tok/s; GLM 1.73–1.88 against 1.19 | the published experts are 4-bit already and are read as they are; the IQ2_M build is judged in NC6 |
| 2 | A prompt read layer by layer, with read-ahead | first content at 2.5K tokens: GLM 88.6 → 46.0 s, DeepSeek 126.2 → 70.6 s | NC2b's shape |
| 3 | The hot copy on the internal SSD | writing +46% GLM, +35% DeepSeek, +15–24% Qwen; prompts 18–21% | shared; on NC0d's word |
| 4 | Spinning through reads, and the GPU keep-alive | bench: 333–348 → 231–235 ms a token (GLM, DeepSeek) | shared |
| 5 | Resident experts run while the others are read | bench, one record a layer: 192–211 → 144–145 ms a token | shared helper |
| 6 | Uncached reads that leave nothing in the file cache | Qwen +14–20% | the family's slots are already aligned |
| 7 | Grouped expert runs and the attention-value kernel | prompt GPU time −14–19% (GLM, DeepSeek) | shared |
| 8 | The next-layer guess, with the queue-alone rule and the 0.6 bar | DeepSeek −12% of writing time; GLM about the same | NC2b supplies the model's part |
| 9 | Memory: a measured limit is a start, the kept level, cut memory leaves, the lazy workspace | the 1214 3.7 against 2.3 tok/s (one pair); +2.3 GB of slots | shared |
| 10 | The sparse sampler, 25 ms command buffers, saved prompts | a draw 1.86 → 0.35 ms; restores in seconds | shared |

*Built only if window 1's record selects it,* in this order: the gain measured on Qwen, the nearest relative. Each
one passes rule 6 on a model-free bench of Nano's real shapes (a header-only clone, as W3; under the guard while
production is idle) and has a bit-for-bit twin check.

| | Optimization | Measured on Qwen | Selected when |
|---|---|---|---|
| a | Fused prompt kernels (expert tile, sparse attention, staged scan) and the ragged tail on the device | first word −19 to −46% (15.7 → 8.5 s at 1.1K tokens, 100.1 → 81.7 s at 14K) | the GPU takes half or more of the 8K prompt read. Row 7 already gave the family 14–19%, so expect the low end |
| b | Prompt experts read as each tile routes, on both drives | first word −8 to −23% | the prompt's read wait is 1 s a turn or more, with the copy in place |
| c | The guess pauses while nothing is read | a warm turn 56 → 52.5 ms a token; DeepSeek's guess costs 3.1–3.4 ms | the warm reply has 12 demand reads a token or fewer. It goes into `FamilyPrefetchPolicy`, so GLM and DeepSeek get it too |
| d | Wider decode dispatches | kernels 57.2 → 53.9 ms a token | the bench shows 3 ms a token or more |

*Closed for NemoChonk by the other models' results.* Rule 9 holds: none of these is built or tested.

- **Quality levels.** None passed on Qwen, where reads are a third of the token, or on the 1214. They passed only
  where reads dominate (DeepSeek IQ2_XXS +41% and +69%, GLM +20% and +43%). They reopen only if window 1 shows the
  read wait above half of Nano's token, and then as their own item, with rule 2's bar and its own window.
  *State (2026-12-19):* reopened by the owner although the read wait is about 30% of Nano's token. Branch
  `nemochonk-levels` offers Qwen's ladder on NemoChonk (opt-in; delayed experts refused) and checks it on the tiny
  fixtures; its window (rule 2 on Nano, then B2 for each pass) is written, not run. The window trims the list.
- **MTP speculation and drafting,** although both models ship a 3-token head: a checking step costs about 2.5 plain
  steps on 32 GB.
- **On the family engine:**
  - demand-first and early guesses (DeepSeek 3.89 and 4.22 → 3.94 and 4.16 tok/s, first word 4–8% later);
  - queued decode, earlier prefetch, vectorized dense rows, and a batched q+k+v for the recurrent layer (DeepSeek
    1.89 against 2.06 tok/s);
  - split, two-drive or aligned-superset record reads (7.1% against a line of 12%);
  - row tiles and tree-ordered sums.
- **Q4 dense weights made by Origami** (DeepSeek 6.85–7.35 ms, under the line). A published build with smaller dense
  weights is a build choice under rule 2, after this plan.
- **Mixed exact and low-bit experts, early exit, compression, coalesced reads, a copy on a third drive.**

- **State:** window 1's record read against the rules, 2026-12-19.
  - (a) **Selected:** the 9,316-token prompt kept the GPU busy 38.9 s of its 37.7 s to the first word (layer experts 14.4 s,
    recurrent layers 10.8 s, attention 6.7 s, dense and shared 6.8 s). Its gate is the model-free bench at Nano's widths
    (`--bench-family-prefill nemochonk`, `ORIGAMI_BENCH_GGUF`, model in `~/nemochonk-work/bench/`). Qwen's fused kernels
    are for MLX's affine formats, so this is new MXFP4/Q8_0 tile kernels, not a port.
  - (b) Not judged: the copy was not in place (NC0d).
  - (c) Not selected: 23.8 demand reads a token on the warm reply (the rule wants 12 or fewer).
  - (d) Not selected (decode bench, window 5): 3.5 ms of GPU a token for four layers at Nano's widths, its matrix
    kernels near the memory's bandwidth (`attn_k`: 30 MB in 0.163 ms), the small kernels 0.3 ms; nothing near 3 ms a token.
  - (a) **Closed after its gate** (bench, windows 3 and 4, `~/nemochonk-work/window/run-20261219-0218/bench.txt`): at
    8K tokens ggml-metal's mul_mm (MXFP4 experts, Q8_0 dense: the kernels llama.cpp runs) takes about 70% of the GPU,
    the recurrent scan 1% a layer, the indexer's scores 9% of an attention layer. Scores reading each key once for four
    rows (bit-identical) measured 3.04 against 3.04 s A/B/A/B: no gain, removed. A faster MXFP4/Q8_0 tile is its own
    item, not tuning.
  - Nothing built, so NC6 item 1 has nothing to compare.

**NC5 · Images** (4–6 h; beside NC4)

- The `mmproj` tower in MPSGraph, as `DeepSeekVision.swift` does it: 30 blocks, 2-D rotary positions, a 2 × 2 merge.
- One check against llama.cpp's rows for the reference's own patches.
- **State:** built 2026-12-19 (752c7ed, `NemoChonkVision.swift`). The projector is llama.cpp's `pixtral` (30 blocks of
  2,048, 2-D rotary, a 2 × 2 merge into 3,072, `[IMG_BREAK]` between rows and `[IMG_END]` after). Its rows match
  llama.cpp's on CPU (`nemochonk_vision_matches_llama_cpp`: cosine 0.999566 or more a row) and the token layout and
  counts equal mtmd's for 15 sizes. Scaling uses Core Graphics, not OpenCV's bicubic: a scaled picture is close, not equal.

**NC6 · Window 2** (1.5–2 h)

1. NC4's items A/B/A/B on rule 3's counters, with tokens equal to window 1's replies, so B2 stands.
2. Nano's IQ2_M build: B2 and NC3's record. The owner chooses which build is served (rule 2).
3. One image request, against llama.cpp's answer.
4. Flash's IQ2_M: it loads, writes llama.cpp's first 16 greedy tokens on one prompt, and leaves one
   record. No tuning on this Mac.
5. W20's release steps, and the docs: AGENTS.md's goal line, README, INTERNALS, the changelog.

- **State:** 2026-12-19, in windows 2–5 (`~/nemochonk-work/window/run-20261219-0143` … `-0256`):
  1. Nothing from NC4 was built.
  2. Closed: ggml-org no longer publishes Nano's IQ2_M (its repository has MXFP4 and Q2_K); the owner chose the MXFP4_MOE.
  3. One image (140 × 84, no scaling) on Nano: 46 of 48 tokens along llama.cpp's reply, no sure flip. A larger photo
     was not compared (llama.cpp's projector on the CPU took over 17 minutes).
  4. Flash IQ2_M: done in window 1 (16 of 16).
  5. Docs: AGENTS.md's goal, README's models and licenses, INTERNALS' family engine, the changelog. The release steps
     (W20: version, tag, formula) are the owner's.

## Small reader (`origami_shorten`)

On the owner's order of 2026-12-23/24 ("research and implement this on all models"). A 2B model picks the parts of a long
text that matter for the question; the loaded model reads only those. Opt-in per request, not exact. Branch
`prompt-reader`; tests, data and results in `~/small-reader-kit/` (REPORT.md).

- **Measured first with an outside MLX reader (Qwen Coder, 16K, 30% kept):** first word 91.6 -> 50.0 s; on the 9 usable
  cases 8 right, as with the whole prompt, BM25 6. Needed text kept in 46 of 48 fair cases, BM25 27.
- **Why the reply was slower after it:** the reader ran outside the ledger, so macOS signalled pressure, the budget was cut
  from 20 to 13.5-17 GB and took 4 minutes to return; the wait for late experts doubled (records of the 40 runs).
- **Built:** the reader in the engine (`Reader/PromptReader.swift`), its memory lent by the expert cache through the ledger
  and back before the prompt is read; one hook in the server for every model (`PromptShortener.swift`); what is kept is
  frozen by the text's hash. No file of the arithmetic digests changed.
- **Results, 2026-12-24 (16K, 30% kept, production's files, one Mac; medians):**

  | Model | First word, whole | Shortened | | Right, whole | Shortened | BM25 |
  |---|---:|---:|---:|---:|---:|---:|
  | Qwen Coder, 21 GB | 90.7 s | 34.1 s | 2.6x | 39 of 48 | 38 | 29 |
  | DeepSeek 1214, 24 GB | 158.7 s | 71.5 s | 2.2x | 9 of 12 | 8 | 7 |
  | Nano, 21 GB, no hot copy | 72.4 s | 54.3 s | 1.35x | 22 of 24 | 21 | 13 |

  - The reader: equal to a CPU reference (0.02%); 16K in 8.2 s, 32K in 18 s, about 1.3 GB lent; keeps the evidence of 47 of 48
    fair cases at 16K and 35 of 36 at 8K and 32K.
  - The last 32 prompt rows over the first 12 of 24 layers keep as much as eight look-ahead steps over all of them, for half
    the work: that is what runs.
  - No budget cut on Qwen in six windows; it writes at 9.9 tok/s after a shortened prompt and 9.8 after the whole one.
  - Qwen as an agent, 12 tasks with a 16K tool result to the end: 10 right either way, 34 minutes whole, 17 shortened. Every
    second turn restored its saved prompt.
  - DeepSeek at 24 GB: 5 of 12 loans ended some megabytes short and the text was read whole; asked for again after the cache gave
    back 256 MB more, 4 of 4 short loans succeeded (7 cases, whole and shortened in turn).
  - Known weakness: a fact in two far places can lose its second half (the same case on all three models).
  - Nano loads nearly every expert from the model drive for any prompt (about 35 s), which shortening cannot save.
- **Owner, 2026-12-24:** the pass line stands (about 2 points lost on Qwen is acceptable); merge, release and deploy; no
  server-wide default, the client asks for it (`"tool_results"`).
- **As an agent that edits (Qwen, 6 bugs in a 16K-token file):** 6 fixed with shortened results, 4 with whole ones, no edit
  missed and no shortened copy written back; 12 minutes against 18. The model read the file again, whole, in 4 of 6.
- **Open:** GLM and Mistral 5 Flash not run on a real model; 8K and 32K prompts not timed on a big model.
- **Closed:** self-speculative prefill (arXiv 2612.33266): every token stays in the cache and each model needs trained maps;
  tested on dense models only. A cache refill after the prompt: B3 found about 12 extra misses a token for the first 100.
- **The push to GitHub is the owner's.**

## 1. Where the time goes, and what the goals need

**A written token today** (M2 Pro, 32 GB; other apps hold 8–10 GB, so Origami gets 17–24 GB).

| Build, setting | tok/s | A token | With nothing read |
|---|---|---|---|
| Qwen IQ3_XXS: agent turn at ~43K tokens, sampled, hot copy, 24.4 GB cap (3.3.9 kernels) | 10.5–10.6 | ~94.5 ms = kernels ~52 + stall ~31 + host 8.6 + sampler 2.4. The stall is 4.2 + 0.379 ms × ~70 reads (52.7 used experts, 17.3 wrong guesses) | 63.3–63.7 ms |
| Qwen IQ3_XXS: short warm prose, greedy, no copy, 13.4 GB of cache (kit, 16 Dec) | 13.25 | 75.5 ms = 48.2 + stall 22.9 on 28 misses + 3.9 + 0.4 | 54–56 ms |
| Qwen IQ3_XXS as production stands (no Qwen copy) | 7.4–9.9 | a miss costs 0.53–1.04 ms instead of 0.38 | |
| DeepSeek 1214 UD-IQ1_M: 3.3.9, 104 GB copy, 25 GB, ~50K tokens | 4.41–4.43 | ~226 ms = reads 131 + GPU wait 85 + host 8 + 1. GPU work is 108–116 ms; the shared and resident experts run under the reads | ~100 ms near 0K; ~108.5 at 48K |
| DeepSeek 1017 Coder IQ2_XXS (production 12–13 Dec, copy, 13.8 GB of experts) | 5.08 (5.39 at 16–17 GB) | ~197 ms = reads ~102 + GPU wait ~86 + host ~9. GPU work is ~111 ms | ~113 ms |
| GLM UD-IQ3_XXS (3 Dec, 70 GB copy; no GLM build is on the drive now) | 1.6–2.4 | GPU ~116 ms + reads ~300 ms | 125–129 ms (GPU 116–120 + host ~9) |

Production's 1214 copy was 97 GB on 16 Dec. At 0.40 ms a token per GB, that is about 2.9 ms more than the 104 GB base,
so window legs measure their own base.

**What bounds each build.**

- **Qwen.** The stall is the bytes of every read at the internal SSD's ~3.3 GB/s (3.2–3.4), through one drive. A
  quarter of those bytes are wrong guesses.
  - Each GB of expert cache saves 2.0–3.8 ms.
  - The kernels run at memory bandwidth for the dense weights, and are compute-bound for the IQ experts.
  - The 8.6 ms of host time has no item: its whole menu is bounded at ~2.8 ms.
- **DeepSeek.** The GPU work on the critical path (77 ms: attention, mixes, routers, missed experts) and the reads run
  one after the other. About 107–110 ms of the 226 ms token is attacked by no item:
  - ~89 ms of drive work that both drives would need even running together. Only fewer bytes a token move it: more
    memory, or the Coder build;
  - 10–13 ms of the missed experts' IQ1_M kernels. W3's per-kind table decides whether an exact IQ1_M item enters the
    next plan;
  - 8 ms of host time.
- **The copies on the internal SSD.** Production has no Qwen copy.
  - It rebuilds at Qwen's next load by taking about 22 GB from the idle DeepSeek copy.
  - That costs DeepSeek about 8.8 ms a token until its copy regrows, and the regrowth re-reads hot blocks from the
    throttling model drive.
  - The owner's serving mix decides. The bytes are in the records (`hot_copy_expert_bytes`).

**Where the Mac's memory is** (17 Dec, production serving the 1214 at an explicit 25 GB limit)

- **Origami's memory is wired.** The expert slabs and the dense weights are locked with mlock, so macOS can neither
  compress nor swap them. When this Mac swaps, the pages are other apps'.
  - Qwen wires only on a Mac with 8 GB more than its cap: yes on 32 GB, no on 16 and 24 GB. That is a question for a
    test on the 16 GB Air, in the next plan.
- **The 32 GB:**
  - Origami's engine holds 21–23 GB.
  - Everything else has 12.8 GB of footprint, but only 3.5 GB of it is resident. The other 9.3 GB sits compressed or
    swapped.
  - Free memory is about zero. The compressor occupies 1.8–5 GB, and works at 30 MB/s while Origami serves.
  - Nothing was swapped out in a 7-minute sample; 2.4 GB of swap was in use.
- **The largest other owners:**
  - 22 Claude Code sessions: 4.6 GB, 2.7 GB of it resident;
  - macOS itself: 2.4 GB;
  - Origami's front process: 1.35 GB, nearly all compressed;
  - other services: 1.2 GB;
  - the colima VM: 1.1 GB.
- **The governor already claims what the Mac holds.**
  - The budget averaged 21.1 GB of the 25 GB limit over 16.8 hours of work.
  - Above 22 GB a squeeze begins every 17–21 minutes. At 21–22 GB one begins every two hours.
  - The explicit limit held 2.6 GB more than automatic mode would have, and speed rose with it (W19).
- **A cut takes the budget but not the memory** (W18).
  - 68 of 70 cuts freed 0.0 GB at once.
  - On average 1.47 GB of the 1214's expert slabs sat unwired but still allocated: neither cache nor free memory.
- **What a GB of expert cache is worth:**
  - Qwen: 2–4%;
  - the DeepSeek Coder: about 7% (+0.257 tok/s);
  - the 1214: 1–2.5% (+0.035 to +0.105 tok/s).

**What each goal needs on this Mac**

| Goal | Verdict | This plan, if every gate passes | Every surviving item (critic) |
|---|---|---|---|
| Qwen 15 exact, agent turns | **No path on 32 GB.** It needs 3–19 misses a token, which takes 21–34 GB of expert cache; this Mac gives 15–20 | ~11.0 tok/s (10.8–11.4) | ~11.3 (10.8–12.0) |
| Qwen 15 exact, warm repeated short prose (w339), greedy, Qwen's copy back | **Borderline.** It holds only if the no-miss floor is at most 55.3 ms (W9). This is one narrow workload: short real conversations (under 8K tokens) run 82.6 ms with the copy | ~14.7–15.1 (14.6–15.4) | 15.1–15.4 (14.7–16.1) |
| Qwen 20, comparable | **No path.** With nothing read a token takes 53–64 ms, and no Qwen level can pass the bar | exact's | exact's |
| DeepSeek 8 exact | **No path.** The 1214 would need 51–88 GB of experts in memory plus a ~15 ms GPU cut, or 153–282 GB without the cut | 1214 ~4.7 (4.5–5.1); 1017 Coder ~6.1 (5.7–6.9) | 1214 ~4.75 (4.5–5.4); Coder ~6.2 (5.7–7.2) |
| DeepSeek 10, comparable | **Reachable on speed; quality decides.** A 5–30% chance of passing: 8.1–15.7 points expected lost, against an allowance of 14.4–17.9 | drop level 9.4–9.9; with Q4 dense, 10.5–11.2 | the same |
| GLM 8 and 10 | **No path.** With nothing read a token takes 125–129 ms, and no build is on the drive | Family items measured on DeepSeek apply to GLM by shared code | |

"This plan" leaves out three things the critic counted and this plan does not build: copy-aware read-ahead (W14 hands
it to the next plan), the second pre-routing guess, and the BF16 weights (both in rule 9).

Neither column counts W18, which was found after the critic wrote. If its gate passes, it is worth about 1–4% on the
1214 and 4–5% on the Coder. Qwen is unknown until the gate.

## 2. The plan

| Phase | Wall clock | What | Production |
|---|---|---|---|
| 0 | minutes | The owner's word (W1) | serving |
| A | 0–5 h | Code in about ten parallel tracks: the kit (W2); the DeepSeek benches (W3, W4's twins, W13's pack); the sampler (W5); the replays (W6, W7); the test branch (W8, two agents); the first-word benches (W16a, W16c); the HC prototype (W17); the memory check and its fix (W18). W19's poll starts beside production | serving; compiles allowed |
| Quiet runs | 5–8.5 h | The model-free timed runs, one at a time: W3, W4, W5's timing, W6, W7, W13, W16a, W16c, W17. The model-free builds that pass are written meanwhile and compiled between runs: W5, W6, the memo (W16a) and the reorder (W16c) | stopped (W1a) |
| Window 1 | 8.5–13 h (to 14.5 h with B2 and the Coder) | DeepSeek first, right after the refresh: the drop leg (W11) and its B2 if it passes, the diagnostic load (W14), D1's legs (W16b). Then Qwen (W9). Then the Coder's tasks (W15) | stopped |
| C | from 8.5 h | Builds whose gates passed, in the four tracks below. Builds gated by the quiet runs are written during window 1 and compiled after it; builds gated by window 1 start after it | serving; release build at `nice` |
| Release | ~1 h after the last build | W20 | serving |
| Window 2 | 2.5–4 h | W21: the full suite, then DeepSeek legs after the refresh, then Qwen legs | stopped |
| End | ~19–23 h (up to ~31 h) | Results into this file and the changelog; the owner decides merge, deployment and push | |

**Phase C's tracks.** No two tracks share a file. Within a track, the items run in order of gain per build hour
(rule 6).

| Track | Items in order |
|---|---|
| **Qwen** | W10's selected parts |
| **Copy reads** | W6 (from the quiet runs), then W7. Both change `HotCopy.swift`'s read path |
| **Family kernels** | W4, then W16c's staging. If W12 runs, the staging waits for it: both touch `DeepSeekModel.swift` |
| **Family levels and first word** | W16b's D1, then W12 (both touch `FamilyRunner.swift`), then W13 once W7 has merged (both touch `FamilyWeights.swift`) |

W18's fix is built in Phase A, right after its gate, and merges before any other Family build starts. It touches
`FamilyWeights.swift` and `FamilyRunner.swift`, which W7, W12, W13 and D1 also change.

## 3. The items

Each item has a **State**: open, passed, failed (closed in one line) or built.

### Phase 0

**W1 · The owner's word** (minutes; (f) after Phase A)

- **(a) Production stopped:**
  - for the quiet runs and window 1, one block of about 8 h (up to 10 h with B2 and the Coder);
  - for window 2, 2.5–4 h;
  - Pi paused and the 35B unloaded throughout.
- **(b) Hot copies in the windows.**
  - **Qwen has no copy anywhere.** Its 43 GB copy and the 1214's 97 GB copy do not both fit on the internal SSD: 58 GiB
    was free on 16 Dec, and each copy leaves 5% of the drive free by default. So Qwen runs with `hot_copy` off in both
    windows. W9 and W21 measure kernels, host, the no-miss floor and the sampler, and none of these needs the copy. W6
    is confirmed by production's counters after deployment.
  - **The 1214, option 1: a clone** into the kit's store, `cp -cpR <production's copy folder> <kit store>`, on the same
    APFS volume.
    - A clone takes no room, but a failed clone falls back to a full copy: check free space right after.
    - Check that HotCopy attaches the clone. It keys on `index.json` identity, the record checksums and the payload's
      modified time (`HotCopy.swift:291–293`).
    - Set `hot_copy` to the copy's size and `hot_copy_keep` on, so the keeper neither grows nor shrinks it.
    - Check free space after each leg, because a swapped entry un-shares blocks.
    - Delete the clone when the windows end.
  - **The 1214, option 2: production's store,** with production stopped. This writes to production's data folder
    (rule 5), so it needs the owner's yes.
  - Either way, record the copy size for each leg.
- **(c) Memory limits.**
  - Qwen at a limit the window's Mac holds, about 20–22 GB; the owner names it.
  - The 1214 at 25 GB.
  - The Coder at 17 GB.
  - AGENTS.md's "Measuring speed" gets the same rule.
- **(d) Refresh:** `origami refresh --model <the 1214's name>` before each DeepSeek window. It takes 280 s or more, and
  refuses while a server answers.
- **(e) The DeepSeek build question,** decided before W15.
  - The 1017 Coder writes 16–24% faster than the 1214 at the 20–22 GB this Mac gives, and up to 37% faster as served.
  - That holds only with the Coder's whole 66 GB copy on the internal SSD. Production runs it with `hot_copy` off, and
    without the copy it about ties the 1214. Its copy would take room from the 1214's.
  - Against it: no images, the older weights, and half the experts (a prune). It also puts several tool calls in one
    reply 2 times in 320, against the 1214's 13 in 108.
  - If the 1214 stays, W15 is skipped.
- **(f) After Phase A, with W17's price:** may sums in a new order count as the new exact, as 3.3.1's prompt kernels
  did?
- **(g) What "comparable" means.** B2 is a breakage screen. If the owner wants a level or a build judged more finely,
  they name a margin first. Then a finer task measure reopens: M-task-set, 2–4 h of build plus 2.6–16 h of window per
  comparison.
- **(h) The other apps' memory.** Origami's cache is wired, so every GB another app keeps resident is a GB of experts
  read from the drive instead.
  - The largest owner is the Claude Code sessions: 22 of them hold 2.7 GB resident. The owner's `/free-ram` skill
    closes the idle ones.
  - A GB is worth 2–4% on Qwen, about 7% on the Coder and 1–2.5% on the 1214.
  - What to close, and when, is the owner's call.
- **(i) Two days of production in automatic mode,** for W19. It costs the 1214 about 2–7% while it runs.
- **State:** answered 2026-12-17: scope as far as the night goes; production is the owner's to stop; Qwen ~21 GB, flexible; the 1214 stays (W15 skipped); idle Claude Code sessions may be closed (`/free-ram idle` freed 0 MB); (f) answered by W17's failure; (g) not asked; (i) not understood, re-asked in the report; merge, deployment and push wait for the owner.

### Phase A, the quiet runs and Phase C

**W2 · The kit decides on counters** (2–4 h; kit only, no engine file)

- **`kit.py`:**
  - pins `memory_limit` and the copy state for each model;
  - saves `/v1/status` before and after each leg (memory, `memory_pressure_cuts`);
  - keeps one saved-prompt folder per arm.
- **`replay_tables.py` prints:**
  - for Qwen: kernel ms; host − 0.85 × layer-0 misses a token; stall per miss; misses; and bytes and latency per
    drive;
  - for the Family: `decode.drive_activity.wall_seconds.gpu` per identical turn, and read wait per MB per drive.
- **Flags:**
  - kernel ms more than 2–3% off the same binary's in the same copy state, which means another GPU user;
  - a drive whose latency per device is off the binary's other legs (`reads_*_seconds/count` on Qwen; drive bytes over
    busy seconds on the Family);
  - `model_drive_slow_reads` off the binary's other legs.
- **Runners for window 1:**
  - the levels runner: cap 2,048, references first, positions left out when `reasoning_closed_by` is set,
    `prompt_cache_entries` 8, `memory_limit` 25GB, `allow_fast` true, and the test server's dial at `late_miss drop`.
    Requests that name no `origami_mode` run that dial;
  - 4–6 DeepSeek replay turns of 439–1,000 new tokens for W16b. The kit has one now (d01, 520 new tokens);
  - a live multi-turn loop that feeds the model's own replies back, for W14.
- **Already checked on the kit's records:** kernel ms has a CV of 0.2% over six loads, and misses agree within
  0.02–0.08% along equal memory paths.
- **Live check, in W9:** the unprofiled 60/200 reply, run twice, agrees on kernel ms and misses within 0.5%, with no
  pressure cut. If misses differ by more than 1%, find what moved before deciding anything on misses.
- **State:** built 2026-12-17 in the kit (`kit.py` pins and status snapshots, `replay_tables.py` counters and flags, `window1.sh`); proven on the stub. Two kit bugs found live and fixed: the 1214's copy sits in `<store>/hot/`. W16b's runner read the whole 27.7K-token prompt in every arm (4.6 min each) instead of short calls: fix it before W16b runs again.

**W3 · DeepSeek decode bench on the 1214's real shapes** (2.5 h; it runs in the quiet runs)

- **Prepare:**
  - Python copies the 5 shards' header bytes into full-length sparse files on the internal SSD, so the binary never
    opens the model drive.
  - Fix the attention grid at `Tests/EngineChecks/DeepSeekDecodeBench.swift:691` to
    `((heads % 8 == 0 ? d / 4 : d) + 63) / 64`, as `DeepSeekModel.swift` dispatches it.
  - Add a `noguess` option that skips the guess's dispatches (`:622–631`, `:802–804`).
- **Run:**
  - `engine-checks --bench-deepseek-decode <clone shard 1> 1024,8192,32768,65536`;
  - the same again with `0 keepalive`;
  - the guess on against `noguess`, A/B/A/B, at `1024,8192,49152 0 keepalive`.
- **Calibrated** if plain GPU is 95–103 ms at 1K, 101–109 at 32K and 107–115 at 64K. If it misses by more than 10%, W4
  and W13 are decided on W14's live profile instead of the bench.
- **Decides,** from the GB/s per kind (bytes from the headers):
  - W4: it opens if the bytes-weighted Q6_K rate is under 120 GB/s, or `q_b` alone is under 100. It closes at 130 or
    more;
  - W13's GPU part;
  - W12's guess cut;
  - two reopenings, under rule 6:
    - the guess moved off the router wait, if `noguess` saves 6.5 ms a token or more (3.5 h of build);
    - the single-row cleanups, if they sum to 4.5 ms a token or more (5.5 h of build);
  - from the IQ1_M kind's rate, whether an exact IQ1_M item enters the next plan.
- **State:** passed 2026-12-18 (calibrated: 98.7 / 102.5 / 105.5 ms at 1K / 32K / 64K; with keepalive all in band). Q6_K byte-weighted 157 GB/s (`q_b` 154). `noguess` saves 3.1–3.4 ms; single-row cleanups ~1 ms: both reopenings stay closed. The file has no IQ1_M tensors: its IQ1_S runs at 37–39 GB/s against 57–73 for IQ2, ~16 ms a token, ~7.5 ms recoverable: an exact IQ1_S item for the next plan. Bench options in b43610b.

**W4 · Family matrix rows** (exact; gate ~1 h in the quiet runs, then a 3–4 h build)

- **Gate** (only if W3 opens it):
  - A scratch build adds `ORIGAMI_MV_GATHER` twins: `q6_K_r4` and `q6_K_r8`, and also `q5_K_r2` and `q5_K_r4` if the
    Coder matters.
  - Q6_K: run `engine-checks --bench-gather-tiles 14 1280 32768 2x4,2x8`, then the same tiles at `8192 5120`,
    `4096 1024` and `5120 1280`.
  - Q5_K: run `13 1280 32768 2x2,2x4`, then the same at `8192 5120` and `4096 1024`.
  - The bench always includes the default tile. It interleaves the tiles encoder by encoder, and refuses a tile that
    changes bits.
  - **Pass:** the best bit-equal tile cuts byte-weighted ms by 10% or more. That is 4 ms a token or more on the bench,
    and 2–4 ms live.
- **Build** (3–4 h):
  - the twin rows go into the table, with an old-against-new bitwise check in `GGMLMatrixChecks.swift`;
  - W3's bench runs before and after, with equal digests;
  - both GGUF digests change (Qwen's GGUF and the Family's), although Qwen's arithmetic does not.
- **Confirm** (W21): GPU wait down 3 ms a token or more, with tokens equal.
- **Expected:**
  - the 1214: 0–10 ms (median 1.5–4), bound 20 ms;
  - the Coder: 2–17 ms (median 4.5–11), bound 27 ms.
- **State:** failed 2026-12-18: W3's Q6_K rate is 157 GB/s, at or above the 130 close line. Not built.

**W5 · Sparse exact sampler** (2.5 h; all engines; built in Phase A, since `Sampler.swift` is outside the digest)

- **Gate and build:** a top-k-first branch in `ReferenceSampler.next`, for 0 < k ≤ 64 with k below the vocabulary and a
  temperature above 0. It comes with a timing and a differential check:
  - at least 2,000 draws at vocabularies of 248,320 and 129,280;
  - heavy tails, ties at the threshold, and ±inf among them;
  - the token and `random.state` compared on every draw.
- **Pass:** identical draws, and sparse minus greedy at most 0.15 ms at 248,320. Kill above 0.5 ms.
- **Confirm** (W21): `generation − decode_wall` at most 0.65 ms a token on sampled Qwen replies (2.33 today), and at
  most 0.5 ms on DeepSeek.
- **Expected:**
  - Qwen: −1.5 to −1.8 ms on sampled traffic (1.4–1.7%);
  - DeepSeek: 0.15–0.35%;
  - 0 at temperature 0.
- **State:** built 2026-12-18 (5eb00a9): sparse − greedy 0.128–0.144 ms at 248,320 (line 0.15), a draw 1.86 → 0.35 ms; `sampler_sparse_matches_full_path` equal on 2,400 draws. Confirm in W21.

**W6 · Qwen copy reads without the tail read** (exact; a 0.5–1 h replay, then a 3 h build)

- **Gate:** `python3 -B Tools/bench/split_reads.py F F --record N --rounds 300 --concurrent C`, against `--record`
  rounded up to 4 KiB (R4), interleaved N, R4, N, R4.
  - N is 1,561,616, 1,971,216 and 2,329,616. C is 1 and 2.
  - F is a file of 8 GB or more on the internal SSD that nothing else reads, outside the model drive and production's
    data folder.
  - It runs in the quiet runs, with no build or other bench running.
  - **Pass:** the median drops by 0.05 ms or more at concurrency 1, in both repeats, for 2 of the 3 sizes; and by
    0.04 ms or more at concurrency 2. Anything less is a kill.
  - If rounding to 16 KiB beats 4 KiB by 0.03 ms or more, re-plan.
- **Build** (3 h, right after the gate):
  - the copy's read length is rounded up to 4 KiB;
  - the CRC stays over the record's own bytes, and the padding memset stays;
  - one check;
  - Qwen's digests change.

  W6 goes in before W7, which changes the same read path.
- **Confirm:** production's `reads_hot_seconds / reads_hot_count` after deployment, against 3.3.9's. The windows run
  Qwen without a copy (W1b), so they cannot confirm it.
- **Expected:** −0.7 to −2.1 ms on Qwen agent turns with the copy (0.6–1.9%). Soft ceiling −3.3 ms; bound −8.0.
- **State:** built 2026-12-18 (75bc1d1): median −0.089 to −0.188 ms at concurrency 1 (all sizes, both repeats), −0.079 to −0.150 at 2; 16 KiB no better. Confirm from production's counters after deployment.

**W7 · DeepSeek two-drive split** (exact; a 3.5–4 h replay, then a 6–9 h build)

- **Gate:** an engine-faithful replay, written in Python (~3 h). It runs in the quiet runs, with the model drive's slow
  share recorded, and whether a refresh ran.
  - Record counts per waiting layer follow a negative binomial: mean 1.325, k 5, at least one.
  - Keys are weighted by production's misses, so the model drive's hot blocks are hit.
  - 54% of layers have a copy guess in flight.
  - Copy parts are read as aligned uncached reads. GGUF parts are read as serial unaligned pieces of at most 1 MiB, as
    `ExactIO.c` reads them.
  - Arm A is today's `IOScheduler.earliestSource`. Arm B splits the byte range at a point rounded to 16 KiB.
  - A variant reads a 4 KiB-aligned superset per part. It reopens Family aligned reads if it reads a record 12% faster
    or more.
  - The arms run A/B/A/B in blocks of 50 layers.
  - **Fidelity:** arm A within ±15% of production's per-record times (copy 4.24 ms, model drive 4.84 ms) and of its
    span ratio. If arm A misses, the replay cannot decide, and W7 is not built.
  - **Pass:** arm B at least 0.40 ms under arm A per waiting layer, in both halves, which is 11 ms a token or more. Arm
    B's p99 may be at most arm A's plus 1 ms.
- **Build** (6–9 h, after W6 merges):
  - a demand record held in the copy is read as two byte ranges, and published when every job ends;
  - the split point sits beside `IOScheduler.earliestSource` in `Streaming/`;
  - the model drive's latency is learned from single reads. With the latency learned today (10.07 ms on the 104 GB
    copy), the split would rarely apply to a lone record;
  - a split record's GGUF tail is hedged from the copy when it is late. Hedges rescue 0.03–0.31 slow reads a token on
    throttled nights;
  - unverified and GGUF-only records stay whole;
  - one check that the split bytes equal a whole read;
  - the Family's digest changes.
- **Confirm** (W21): at least 8 ms a token less, in both pairs. Each arm is 4 replays of 128 tokens at the window's copy
  size, with identical replies. Record the read wait per waiting layer, the time only one drive is busy, and each
  device's busy time.
- **Expected:**
  - the 1214: −5 to −20 ms (2–9%), with about one chance in three of 3 ms or less;
  - the Coder: −5 to −15 ms;
  - bound: −35 ms.
- **State:** failed 2026-12-18 on fidelity: arm A 5.43 ms on the copy (production 4.24, +28%) and 7.69 on the model drive (4.84, +59%); B − A was −0.50 / −0.38 ms anyway. The aligned variant read 7.1% faster (line 12%): Family aligned reads stay closed. Replay kept in `Tools/bench/` (22392d6).

**W8 · One test branch for window 1** (never shipped as is; 6–8 h over two agents)

- **The drop knob:** `QualityDial.LateMiss.drop`, plus a branch in `FamilyRouting.select` that keeps only resident
  chosen experts. With none resident, the shared expert runs alone. `Settings.swift:748` accepts it, and Qwen refuses
  it. One check covers three cases:
  - exact and the named levels select exactly as before;
  - drop never keeps a non-resident expert;
  - a layer with none resident runs the shared expert alone.
- **A mass line m on the drop knob** (0.5–1 h), for W14's follow-up leg.
- **D1:** the Family prompt guess extended to calls of up to 2,048 rows, through a guess threshold of 2,049 rows.
  `readAheadRows` itself does not change.
  - Guessed experts are read in wave order, capped at the wave, because calls of 439–2,000 rows run two waves.
  - Per request, `origami_tune.family_short_read_ahead: false` gives these calls 3.3.9's behaviour. That is D1's A arm.
- **The Family GPU profile in serving** (3–4 h). `FamilyGPUProfile` already hooks every dispatch for the prefill bench
  (`FamilyRunner.profile`). A load-time switch turns it on for decode, and puts the ms per kernel class into the request
  record.
- **State:** built 2026-12-18 on branch `3.4-test` (d309394, f3db08a, 1418c61; never shipped): drop knob and mass line, D1, `ORIGAMI_FAMILY_GPU_PROFILE`. Not merged: W11 failed and W16b is undecided.

**W9 · Qwen in window 1** (~1 h; 3.3.9, `hot_copy` off, the limit from W1c)

- **Load 1, profiled** (`ORIGAMI_KERNEL_PROFILE=1`):
  - a 200-token reply after a 60-token prompt;
  - kit turns q00 (42.5K tokens) and q12 (73.5K), each read once and then decoded from the restored prompt.
- **Load 2, unprofiled:**
  - the 60/200 reply twice (W2's live check);
  - the 12-09 smoke turn twice. The second run gives the no-miss floor.
- **Pre-routing,** unprofiled: the smoke turn as A, B, A, B, with the server restarted for each setting. B is
  `ORIGAMI_EXECUTION='{"decode_next_layer_prerouting":false,"decode_prerouting_slot_override":false,"decode_prerouting_read_hygiene":false}'`.
  - A leg counts only with at most 2 misses a token, identical tokens, and the same number of pre-encoded layers a
    token.
  - Record A's join wait per pre-encoded layer.
  - Record pre-routing's issued, used and wrong guesses. They price the wrong-guess bytes, a quarter of Qwen's reads.
- **Pass lines.** Each selects one part of W10. The profile's own cost comes off first: +3.3–3.9 ms of GPU and ~8.9 ms
  of host a token.
  - **Floor:** at most 55.3 ms means Qwen 15 on warm short prose is within reach. 58 ms or more closes it.
  - **Select:** the top-512 path (mask, chunk, merges, expand) at 3.5 ms a token or more at 43K selects the
    one-dispatch select. The new kernel recovers the path's time less 0.6–1.2 ms, and rule 6 needs about 2–2.8 ms for
    its 5–7 h.
  - **Injection:** 10 µs a dispatch or more selects the a+b pair, with the injection moved after the signal.
  - **Router hand-off:** the router's wait over its pre-signal span, at 75 µs or more per late pre-encoded layer,
    selects the latency probe.
    - That line is rule 6's level for 5–8 h of work.
    - The audit's own line was 40 µs, and 52–75 µs was measured on 3.2.1–3.3.0.
    - Under 40 µs closes it.
  - **Concurrency:** k, v, index, a, b and the injection together at 2.5 ms a token or more select the concurrency
    probe.
  - **Pre-routing:** turning it off makes the turn at least 3 ms faster in both pairs, which selects the pre-routing
    skip. This is expected to fail, which closes it.
- **State:** run 2026-12-18 (3.3.9, 21 GB, no copy; `~/origami-335-kit/runs/w34-window1/TABLES.md`). Floor 56.3 ms: undecided (55.3–58), 50.4–51.1 ms with pre-routing off. Select ~1.4 ms: closed. Injection ~7.7 µs a dispatch: closed. Router hand-off: not in the tables, not read. Concurrency ~2.9 ms against 2.5: borderline, on an unchecked kernel mapping; not built. Pre-routing: passed, off was 5.65 and 4.75 ms faster on the warm run, slower on the cold one (68–79 misses).

**W10 · Qwen kernels the legs select** (exact; Phase C; Qwen digests; each part with its bitwise check)

| Part | Selected by | Build | Expected |
|---|---|---|---|
| The k+v pair through the existing two-matrix kernel | always | 0.5 h | −0.22 ms |
| The a+b pair, with the MoE injection after the signal | W9's injection line | 2–3 h | −0.4 to −1.0 ms |
| A pre-routing skip: a global skip rule in `stagePrerouting`, plus a skipped-batches counter | W9's pre-routing line | 2 h | −3 ms or more |
| A one-dispatch top-512 select that reproduces `top_indices_reference`'s order bit for bit | W9's select line | 5–7 h | −0.5 to −1.5 ms at 30–110K; more on a longer path |
| A fix to the router hand-off | W9's router line, then a model-free latency probe (2–3 h) showing 75 µs or more recoverable | 3–5 h | up to 1.3–2.7 ms, late layers only |
| Concurrent dispatch of the small kernels | W9's concurrency line, then a Metal probe (1–3 h) projecting 3 ms a token or more beyond the pairs (rule 6) | 6–8 h | 0–1.3 ms expected; bound ~4 ms |

- **Confirm** (W21): each part shows in kernel ms (GPU − stall; router wait for the hand-off) as W9 predicted, at the
  live ratio, with tokens equal.
- **Expected:** the critic puts the whole menu at −0.3 to −3 ms live, central −1.2, with BF16 included. At rule 6's
  lines this plan expects the low end: the k+v pair and perhaps one more part.
- **State:** k+v pair built (0beb721, bit for bit). Pre-routing skip built (65226b6): pre-routing pauses while the last 8 tokens averaged at most 12 demand reads, and resumes inside the first token above it; exact by construction; counter `prerouting_skipped`. The other parts are closed by W9.

**W11 · The DeepSeek drop leg** (not exact; window 1, first after the refresh; W8's branch, 25 GB, the copy from W1b;
~1.1–1.4 h)

- **The leg,** under rule 2:
  - at least 2,900 positions over turns d00–d06;
  - an exact/drop/exact/drop own-reply speed pair;
  - `dynamic` and `fast` ride along by name. They sit at the bar, and stay undecided at this sample.
- **Pass:**
  - loss plus the 95% half-width (block-16 bootstrap) is at most (exact ms ÷ drop ms − 1) × 12.5 points;
  - the token takes at most 120 ms;
  - at most 1% of the positions flip where exact was at least 0.9 sure.

  Then B2 runs on the same branch at the drop level, in window 1 (~46 min). W12 and W13's build start only after B2
  passes.
- **Kill** above 1.2× the allowance. That closes the drop level, W13's build and DeepSeek 10 tok/s. In between, the
  owner decides.
- **Expected:** 8.1–15.7 points lost, against an allowance of 14.4–17.9. That gives a 5–30% chance of passing the bar
  and B2.
- **State:** failed 2026-12-18 (stopped after d00–d01 of the agreement legs, references for all 7 turns done): drop lost 22% of exact's next tokens on d00 at +69% speed (allowance ~8.6 points) and 6% on d01 at +25% (~3.1); dynamic lost 3.1 at +16% (2.0), fast 7.2 at +36% (4.5). Closes the drop level, W12, W13's build and DeepSeek 10 tok/s; W14's mass-skip leg is not selected (fast misses by more than 2 points).

**W12 · A DeepSeek level that reads nothing** (not exact; Phase C, 3–6 h; only after W11 and its B2 pass)

- **Build:**
  - the drop knob becomes a named level;
  - the guess's router and mixes are removed at the level (−2.6 to −4.6 ms; W3's `noguess` run prices it);
  - `QualityDial.swift` changes every engine's digest.
- **Confirm** (W21): its agreement leg in final form, against the bar. The level's tokens do not depend on the guess, so
  W11's B2 result stands.
- **Expected:** 9.4–9.9 tok/s (93–118 ms a token).
- **State:** closed by W11.

**W13 · Q4 dense weights for DeepSeek** (not exact; a 0.5 h bench in the quiet runs, then ~5 h of build after W12)

- **Gate:** on W3's clone, with the 203 Q6_K tensors as Q4_K.
  - **Pass:** at least 10 ms a token saved, against today's Q6_K kernel and against W4's best bit-equal twin.
  - **Kill:** under 8 ms.
- **Build:** a load setting, added after W7 merges.
- **Confirm** (W21):
  - reload with the pack, then about 9 min to read d00 again (saved prompts are not shared);
  - run the level with Q4 against the level alone. Keep Q4 only if its extra loss is at most its extra speed (in % of
    exact) ÷ 8;
  - then B2 again, since tokens change.
- **Expected:** the level goes from 9.4–9.9 to 10.5–11.2 tok/s. On its own, Q4 sits at the bar's floor (+5.4% to
  +13.7%).
- **State:** failed 2026-12-18: Q4_K dense saves 7.35 ms at 1K and 6.85 at 32K, under the 8 ms kill line (`q_b` gains least: 107 against 154 GB/s).

**W14 · Copy overlap and the heaviest experts** (window 1: one untimed diagnostic load, ~45 min; then 3–4.5 h offline)

- **The load,** with `origami_mode` exact on every request:
  - one live conversation of 3–4 turns, with the model's own replies fed back as history (W2's loop);
  - `ORIGAMI_FAMILY_ROUTE_TRACE=1` and W8's GPU profile on;
  - `/v1/status` saved after every request;
  - replies capped near 400 tokens, because the trace keeps 16,384 rows a request (about 409 decode tokens of the
    1214);
  - a request counts only when the trace's dropped count is 0.
- **The GPU profile** gives GPU ms per kernel class, and with it:
  - the live Q6_K rate;
  - the GPU per expert use (0.12–0.27 ms by today's guesses);
  - the guess's GPU time;
  - the Family's live-to-bench ratio.

  That table decides W4's and W13's GPU parts.
- **Copy overlap** (a 2–3 h script):
  - The script joins the traces by absolute position. It scores sources in earlier replies apart from sources in the
    same reply, since 63–81% of the value sits in earlier turns.
  - **Pass:** for matches of 8 tokens or more, the source names at least 0.7 of the copy's non-resident experts, with
    at most 0.43 wrong reads per right one.
  - A pass hands copy-aware read-ahead (~19 h) to the next plan, which builds it only if rule 6 holds at the measured
    share. The 1214 gains 0–11 ms at a share of 0.7, and 6.8–14.2 ms at 0.8.
  - Qwen's +3–4% needs Qwen's own overlap to pass the same line, and that needs the route dump ported first.
  - Below a share of 0.5 the item closes, and token-keyed read-ahead (F6) with it.
- **The heaviest experts** (offline, ~1–1.5 h). A mass line m in {0.55, 0.65, 0.75} passes if it skips at least 8
  missing heaviest experts a token, while dropping at most 60% of the mass the drop level drops.
  - A follow-up leg in window 2 runs only if three things hold: this count passes, W11 failed, and `fast` came within
    about 2 points of passing. It uses W8's m knob (~12 min, at least 2,000 positions over 7 turns).
  - That leg passes at 10% or more over exact with a loss of at most gain% ÷ 8, and then needs B2.
- **State:** load run 2026-12-18 (`runs/w34-window1/4-w14-loop`, route trace and GPU profile); the overlap script and the GPU table are not written yet.

**W15 · The 1017 Coder's tasks** (window 1, ~1 h; only on W1e's word)

- **Run:** w338.sh's B2 stage with the Coder's GGUF: `hot_copy` off, `memory_limit` 17GB, and the 1214's recipe (exact,
  medium effort).
- **Pass:** at least 11/12, with `agent_ci` and the four code tasks. At 10/12 the owner decides; at 9 or fewer the item
  is killed.
- **Speed:** no leg needed. Production already bounds it, with the copy condition in W1e.
- **State:** skipped: the 1214 stays (W1e).

**W16 · First word** (exact; ranked after every writing-speed item, under rule 6)

- **(a) The exact-timeline memo** (Qwen).
  - **Gate** (quiet runs, 0.5 h): a model-free timing of `FastLateMissSkip.isExactTimeline` over 20,000 decode
    segments.
    - Pass at 0.3 s or more. The fit predicts 0.48 s (`state_prepare` = 0.073 s + 24.2 µs per decode row).
    - Under 0.1 s, the cause is elsewhere: stop.
  - **Build** (1 h): the memo. Afterwards, a second call with 100 new rows takes at most 5 ms.
  - **Expected:** −0.55 s a turn at 70K or more cached tokens.
- **(b) D1** (DeepSeek, on W8's branch).
  - **Gate** (window 1, ~30–45 min, at the end of the DeepSeek legs): W2's 4–6 turns in one load, with A =
    `origami_tune.family_short_read_ahead: false` and B = true.
  - **Pass,** on the turns of 439–1,000 rows:
    - `prefill_expert_read_bytes` down by at least 10 GB a turn;
    - read-ahead used at 0.80 or more;
    - no more prompt demand records.

    Then first word, A/B/A/B on fast turns (model-drive prompt span under 0.16 s per GB), must come at least 1 s
    sooner.
  - **Build** (1–2 h, Phase C): D1 becomes the default, and the key is deleted (rule 8).
  - **Expected:** −1.7 to −2.4 s on turns of 439–1,000 rows.
- **(c) DeepSeek prompt attention** (from Antigravity's review).
  - **Gate** (2.5 h): `--bench-family-prefill deepseek`, profiling one late ~2,000-row call at positions 2K, 20K and
    50K.
    - It needs bench code, because `fine` fails above ~2,500 tokens.
    - Pass: `attend_scores_heads8` and `attend_values_heads8` together take at least 2 ms a row over all layers at
      50K.
    - Kill under 1 ms.
  - **Then the z-innermost reorder** on the same bench (~1 h): keep it at 1.3× or more on the pair, with equal digests.
  - **Full staging** of all 64 heads in one threadgroup, in the same order (3–7 h, Phase C). Build it only if both hold:
    - the pair still takes at least 1.5 ms a row after the reorder;
    - a prototype reaches 1.5× bit for bit.
  - **Confirm** (W21, ~30 min): one identical prompt of 20K tokens or more, read from nothing, A/B/A/B. It passes at
    10% less GPU or more in the attention label, with an identical digest.
  - **Expected:** about −30 s on a 51K-token prompt (708 s today) at 1.3×, and −80 to −100 s only at 2.5×. 10–30 s
    if the picks stay in cache.
- **State:** (a) built (a8d4ec7): 20,000 rows take 0.634–0.640 s; a second call with 100 new rows 3.9–4.0 ms. (b) undecided: the runner read the full prompt in every arm (see W2); rerun after the fix. (c) gate passed (the pair costs 3.5–3.85 ms a row at 2K–50K), but the z-innermost reorder gave 1.02×: reverted; full staging still meets its first condition, not built.

**W17 · Sums in a new order, priced** (2 h; Phase A, model-free; for W1f)

- **Prototype:** a tree-ordered hyper-connection up/down kernel on the model-free bench. It passes at 1.5×
  standalone.
- **The price** goes to the owner with W1f:
  - the HC rows take 10.5 ms of a Qwen token, ~4.8 ms of it paid 1:1;
  - the expert kernels take ~14 ms. A new order saves 2.7 ms on agent turns, and 5.9 ms with everything in memory.
- Reordered sums are the only lever that could bring Qwen's no-read floor (63.3–63.7 ms) toward 50 ms.
- A yes adds a build to the Qwen track, judged as the owner rules.
- **State:** failed 2026-12-18 (c99a141): down + up 1.15× and 1.01× against 1.5×. Price for W1f: at most 0.1–0.9 ms of the 6.8 ms; not worth taking up.

**W18 · Cut memory really leaves, and dead slabs return to the cache** (exact; a 2–3 h model-free gate in Phase A,
then a 2–4 h build)

- **What production shows** (the 1214, 16–17 Dec, 3.3.9):
  - 68 of 70 governor cuts retired 0.0 GB of cache at once. Of the 71.2 GB of budget they took, 1.4 GB left at the
    cut.
  - After the cuts of 17 Dec 11:15 (25.0 → 22.0 GB), owned slabs stayed at 16.7–16.8 GB for 25 minutes. The room at
    22.0 GB is 15.0 GB.
  - At reply ends, 1.47 GB of slabs (time-weighted) were unwired but still allocated. They hold their ledger
    reservations, so the cache cannot regrow into them.
  - Dense weights plus owned slabs exceeded the budget by more than 0.25 GB in 60% of writing time.
  - The dead share grows with the reply: a median of 0.67 GB under a minute, 2.34 GB past 30 minutes.
  - Speed falls with it: −0.125 tok/s per GB of dead slabs, against +0.054 per GB in use.
  - Squeezes cluster at the start of writing: 16% of them begin in its first 5 s, which is 1.1% of loaded time. The
    pool's reshuffle there is the suspect, since it may grow new slabs before the retired ones are gone.
  - The Coder showed 0.66 GB of dead slabs on 11–14 Dec.
- **What the code says:** a retired slab is unwired when its storage dies (`FamilySlabStorage.deinit`). Its bytes and
  its reservation go only when the Metal buffer dies (`FamilySlabOwner.deinit`). Something keeps those buffers alive
  for minutes; what does is not known.
- **Gate** (model-free, on the synthetic Family model):
  - A check shrinks the pool's limit in the middle of a decode. It asserts that `ownedBytes` falls to the new limit
    within one token, and that the peak of owned bytes across a reshuffle stays under the limit.
  - **Pass:** the check fails on 3.3.9 and names the holder. Suspects are an autorelease pool on the decode thread,
    retained command buffers, and `applyLimits` returning early while a guess is in flight.
  - If the check passes on 3.3.9, the cause is only on real models: read it from a live load in window 1 instead.
  - Run the same check on Qwen's cache (`ExpertCache`, `ExpertSlotCore.retireSlabsLocked`). Qwen has no production
    records with these counters since 3.3.9.
  - A half-hour look at what the front process holds in its 1.35 GB. Fix it only if the fix is a few lines.
- **Build** (2–4 h, in Phase A): the retired buffers are released at once, and the pool retires before it grows. The
  check becomes permanent. The Family's digest changes.
- **Confirm,** from production's own counters after deployment (a quiet window has no cuts to show):
  - `expert_cache_owned_bytes − expert_cache_user_wired_bytes` at most 0.25 GB at reply ends;
  - dense plus owned slabs above the budget in under 5% of writing time (60% today);
  - a cut line reports most of its budget as retired within seconds;
  - fewer squeezes in the first 5 s of writing.
- **Expected:**
  - the 1214: 1.0–1.5 GB more cache in use at the same budget, +0.04 to +0.15 tok/s (1–4%);
  - the Coder: 0.66 GB, about +0.17 tok/s (4–5%);
  - shorter squeezes, because a cut then relieves the Mac at once. Chains of four cuts inside one reply
    (20.3 → 16.1 GB on 16 Dec) should end sooner. This part is not priced.
- **State:** built 2026-12-18 (ab36387, 4d8270d): the gate failed on 3.3.9 in three places (1.3–1.7 MB of retired Family slabs still owned after a reshuffle; 4 of 8 retired Qwen slabs charged; a cut during a hung guess never applied: 5.9 MB held against 3.1). Holder: `contents()` autoreleases the slab buffer into the calling thread's pool. Fix: a small pool around each such call, the deferred cut applied after the read returns, and the front's endless threads drain their pools (the front grew to 2.0 GB). Confirm from production's counters after deployment.

**W19 · Automatic mode's floor, measured** (measurement only; 1 h to write; it runs beside production for 2–4 days;
needs W1i)

- **Why:** automatic mode is what every other Mac runs. It stops growing at the floor plus 1 GB free: 5.3 GB on a
  32 GB Mac, 4.2 GB on a 16 GB one.
  - On 16–17 Dec the explicit 25 GB limit held 21.35 GB where automatic would have held 18.8 GB.
  - Speed rose with the budget's excess over the measured room: −5 to −7 ms a token per GB.
  - The least available memory had a median of 3.15 GB, which is 1.1 GB under the floor. There were 12 swap cuts in
    36 hours, and none in the 7-minute sample.
- **Run:**
  - a read-only poll every 1–2 s beside production: available memory, the pressure level, swapouts, the compressor's
    rate, and the largest owners;
  - two days in automatic mode (W1i), against the two days of explicit 25 GB already recorded.
- **Read:** the time-weighted budget, cuts an hour, GB swapped out, the compressor's rate, and tok/s by the fits.
- **Pass:** explicit held at least 1.5 GB more than automatic, with no more than twice the GB swapped out and tok/s
  not worse at equal context. A pass puts a floor lowered by 1 GB into the next plan: a constant in
  `OrigamiPlan.swift`, then the same two-day comparison.
- **Expected,** for automatic users at +1 GB: Qwen 2–4%, the Coder about 7%, the 1214 1–2.5%. Nothing for this Mac
  while its limit is hand-set.
- **State:** running from 2026-12-18 08:12: production (3.4.0) serves the 1214 in automatic mode (the owner allowed it for less than two days); the poll is `~/origami-335-kit/tools/memory_poll.py`, writing to `~/origami-335-kit/w19/`. Compare against the explicit 25 GB days once there is enough traffic. Used on 2026-12-26 for 3.6.0.2: automatic mode follows free memory (`MemoryGovernorPolicy.automatic`), replayed on the poll's eight days (13.6 → 19.5 GB held). The floor itself was not lowered: free memory sat at 2.5–3.5 GB for about half of the loaded time with macOS warning in under 1% of it, so 3.7.0 lowered automatic mode's floor to three quarters of it (3.2 GB here); real swapping starts under 1.5 GB, so no lower.

**W20 · The release steps** (~1 h after the last build)

1. `python3 -B scripts/arithmetic-digest.py`.
2. One release build.
3. `Tests/cli-checks.sh .build/release/origami`.
4. `python3 -B Tests/error-register-check.py .build/release/origami`.
5. If the tracks left 2–3 h, delete the overdue switches (rule 8).

The full suite runs at the start of window 2, because its kept-level check fails on a squeezed Mac.

- **State:** done 2026-12-18 on branch `3.4`: digest (all three change: saved prompts are read again once), release build without warnings, cli-checks and the error-register check pass, full suite 882 / 0 failed / 5 skipped. The overdue switches are not deleted yet.
**W21 · Window 2: confirm** (2.5–4 h; the release candidate against 3.3.9)

1. The full suite.
2. `origami refresh --model <the 1214's name>`.
3. **DeepSeek,** with the copy at its W1b size, on rule 3's counters, and tokens equal at exact:
   - A/B/A/B for W7 (at least 8 ms a token less, in both pairs), W4 (at least 3 ms less GPU wait) and W5 (at most
     0.5 ms);
   - a level built in W12: its agreement leg in final form (rule 2), then W13's marginal leg and its B2;
   - W14's mass-skip leg, if it was selected;
   - W16c's prompt (at least 10% less attention GPU).
4. **Qwen,** with `hot_copy` off: A/B/A/B for W10's parts (kernel ms, host, misses), and one sampled leg for W5 (at most
   0.65 ms).

Results go into this file and the changelog. Merge, deployment and the push wait for the owner.

- **State:** partly run 2026-12-18 07:30 (Qwen only, the candidate against window 1's 3.3.9 numbers, `runs/w34-confirm`): warm smoke turn 52.3–52.7 ms a token against 55.9–56.3 (kernel 45.5–45.7 against 49.3–49.5), so the floor now passes W9's 55.3 ms line; cold turn 117–121 ms against 118–123, no loss; 60/200 reply 92.1 against 93.8 ms. Not yet confirmed: W5 on sampled replies, the k+v pair alone, and token equality from the records; W6 and W18 from production's counters after deployment. No DeepSeek leg: nothing built for it changes its speed except W18.