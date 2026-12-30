# Changelog

Origami's releases, newest first. Each entry says whether replies at temperature 0 changed.

Earlier releases (1.0.0 to 2.4.3) are in [docs/changelog-2.x.md](docs/changelog-2.x.md).

## 3.7.3.5 (2026-12-30)

Exact replies at temperature 0 are the same as 3.7.3's: compared on Qwen3.8-Flash-Next (four turns, 1,550 tokens) and
DeepSeek-V4.1-Flash (four turns, 290 tokens), at equal GPU time. The arithmetic digest is unchanged, so saved prompts are kept.

- **The dashboard is new.** Four pages, Now, Models, Saved and Settings, in four forms of folded paper: the crane is Origami's state, a
  sheet cut to true size is the room on a drive, a folded strip is time or a choice, and each reply of the day is a point of light,
  higher and brighter the faster it was written. Tokens a second is the large figure on Now; no figure of an earlier reply passes for a
  current one, and an hour after the last reply only "Ready" is left.
- **Origami warns only of what is out of the ordinary**: a drive that is gone or not allowed, a hot copy that could not be built, or two
  replies in a row under half this model's usual speed. In one set of recorded requests the old "Slowed by" was on after 77% of replies; the
  new rule would have been on after 0.5%. `slowed_by` in `/v1/status` and `/health` and the "Slowed by" lines of `origami status` follow it;
  what used to be listed there is in `speed_notes`, and the usual speed in `usual`.
- **Models shows what takes the room on each drive**, and **What can I clear?** lists what can go without losing a model.
- **A model's hot copy can be moved to another drive or a folder of your choice, and resized, also while the model is not loaded.** The
  slider says how many experts a size holds and how often they would come from memory, the copy and the drive
  (`GET /v1/hot-copy/usage`; `folder` and `model` in `POST /v1/hot-copy`).
- **Your thinking level can count whatever an app sends**: "Always use mine" in Settings, or `origami config set reasoning_override true`.
  It also sets aside an app's own limit on thinking tokens, and presets keep it.
- `GET /v1/replies` lists the replies of a day, up to 14 days back: times, tokens and speeds, kept in `replies.jsonl` in the data folder,
  never a word of a prompt or a reply.

## 3.7.3 (2026-12-30)

Exact replies at temperature 0 are the same as 3.7.2's.

- **DeepSeek has a new quality level, `close`, between `exact` and `dynamic`.** Where the choice of an expert is close, one already in
  memory is used. On DeepSeek-V4.1-Flash-1214, 98.0% of 1,760 tokens were exact's (`dynamic`: 93.8%), a third fewer bytes were read, and it
  wrote 4.1 tokens a second against 2.8 on one M2 Pro whose drive stalled at times; it solved 11 of the 12 checkable tasks, in one run.
  Choose it as any level: `origami config set quality close`, `"origami_mode": "close"`, the model name with `-close`, `origami quality
  close` in a chat, or the dashboard. Other models run `exact` when asked for it.

## 3.7.2 (2026-12-30)

Replies at temperature 0 are the same as 3.7.1's.

- A model folder whose `config.json` holds deeply nested lists where the model's type belongs no longer takes hundreds of MB to refuse.
  Found by the fuzzer; every release since 2.x had it.
- A long reply inside a tool call the model never closes no longer slows down with its length: the parser searched all of the held text
  again at every token (21 s of processor time for an 85 KB reply). Found by the fuzzer.
- Checking drafted tokens on Mistral 5 Nano takes about 1% less GPU time on M1 and M2 Macs (the IQ4_XS kernel for several rows; the same
  bits). The arithmetic digest changed: saved prompts are kept if the new build reproduces their canary.
- **Mistral 5 Nano writes 2 to 5% faster on M1 and M2 Macs**: 22.8 to 23.5 tokens a second instead of 22.0 to 22.4 in short exact turns on
  one M2 Pro with 32 GB, with 4% less GPU time. Qwen's GPU time falls by 1%, which its speed does not show; DeepSeek's does not change.
  The one-row kernels of IQ4_XS, IQ3_S, IQ2_S, IQ2_XXS, IQ1_S, IQ1_M, Q3_K and Q2_K weights loop over a fixed number of output rows, so
  their sums stay in registers (the same bits).
- `origami setup` offers Mistral 5 Nano (43 GB), which solved 11 of the 12 checkable tasks; it is downloaded only when chosen.
- Removed: `origami_tune`'s `family_short_read_ahead` (accepted and ignored; reading ahead for short prompts is faster and stays on).

## 3.7.1 (2026-12-29)

Replies at temperature 0 may change once, by rounding only: the last rows of a prompt are now read apart from the rest, so that the
saved prompt ends where the next message will still match. The arithmetic digest changed (files it covers were edited): the first start
with a model checks its saved prompts with a short fixed probe and keeps them if this build computes the same bits.

**Speed**

On one M2 Pro with 32 GB, exact, against 3.7.0.2: Mistral 5 Nano writes 17.5–20.8 tokens a second instead of 15.0–16.7, Qwen 8.9–10.0
instead of 7.1–9.2. DeepSeek's gain could not be separated from its drive's stalls. Every reply was the same.

- **Mistral 5 Nano writes with less GPU work a token.** Each block is routed once and goes to the GPU in three command buffers instead of
  five or six, the values its attention selected are read in blocks instead of one row at a time, and a written token's index is
  scored by a one-row kernel instead of one that computes sixteen rows (Qwen too). The bits are the same.
- **Long prompts take less GPU time.** Choosing which earlier tokens to attend to counts only the few entries that can qualify, for all
  models (the selection is the same, ties included). Scoring attention reads each selected row once for many heads. One slow GPU
  buffer no longer shrinks the ones after it to a few rows.
- DeepSeek and GLM read a written token's attention values with the same faster kernel as Mistral 5 Nano.
- **Every model starts reading the next layer's guessed experts while the current layer's are still being read**, behind them on each
  drive.
- Mistral 5 Nano's decode no longer sleeps at every layer, as described for Qwen below, at the same cost: most of one performance core
  while a reply is written, except in Low Power Mode.
- **Mistral 5 Nano and DeepSeek write repeated text in larger steps.** Where an exact reply repeats something from earlier in the
  conversation (its last 8 tokens at least), as when code is written again with small edits, Origami copies the likely next tokens from
  there and checks them together (two at a time on Nano, one on DeepSeek). Every token still has the bits of one-by-one writing.
  Drafting pauses where it does not pay, which is still often: a check waits for the experts of all its tokens. It stays off where
  memory is short. `ORIGAMI_NEMOCHONK_DRAFTER`, `ORIGAMI_NEMOCHONK_DRAFTS`,
  `ORIGAMI_DEEPSEEK_DRAFTER` and `ORIGAMI_DEEPSEEK_DRAFTS` are gone.
- A pass no longer commits and waits for an empty command buffer at its end, and the GPU keep-alive pauses while the engine's own work
  runs.
- The next token starts computing while the last one is being sent.
- An expert a token waited for enters the hot copy from memory, without another read of the model's drive. A hot copy that lent disk
  space is used as it is at the next start, and refills as room returns.
- Token embeddings already read are kept in memory instead of being read again for each token.

**Saved prompts**

- **A chat is saved where its next message will still match**, so the next turn starts there, also after a restart. That point also
  stays in memory beside the tool-call point.
- The first word no longer waits for a second, nearly identical save of the whole prompt.
- A prompt cancelled or stopped while it is read continues from the last 32K tokens it had finished (a shorter step where memory is
  tight). Prompts of more than 32K new tokens are read in such steps, which costs a few percent; shorter ones are still read whole,
  and start over when they are cancelled.
- Saved prompts survive an update that changes the arithmetic code when the new build reproduces their canary. They also survive a
  change of context size, except to or from 8K.
- The probe that lets a later version keep them now also works at a server's stop. It failed there after any request, so it
  was only written when the server had been idle for two minutes.
- Saved prompts show how many times they were restored.

**Memory**

- **A short swap no longer empties the expert cache.** A cut is sized by what was swapped plus 1 GB; a real shortage still cuts hard.
- A start with little free memory returns to the level this Mac kept within seconds of memory being free.
- `context_on_disk auto` keeps the context in memory whenever it fits beside the model.
- A long conversation is no longer refused because its memory cannot grow in place.
- The budget no longer rises while a long prompt is read, only to be cut when the reply starts.
- `status` and the dashboard compare memory with what the Mac allows now, and blame a cut only if the reply also waited for a drive.

**Serving**

- A request that arrives while a model unloads waits for it to start again. If the model's process dies during a reply, the stream ends
  with an error in the client's own format. A model that says nothing for 10 minutes while it loads is stopped with a clear error.
- Waiting streams get a sign of life every 2 seconds. Errors that a retry cannot fix tell clients not to retry.
- `tool_choice: none` keeps the tools in the prompt, so the saved prompt still matches, and asks for an answer in words at its end.
  Tool arguments sent back by Anthropic and Ollama clients keep their key order, and empty ones are accepted.
- Unknown content blocks become a short note instead of an error. JSON schemas may carry value limits such as `pattern` or `minimum`;
  they are not enforced.
- A reload uses the model chosen when it starts, not when it was asked for, and the start line names the model that is loaded.
- A request's record has its load time, and says when the client left. The counters show what each drive did during the prompt, apart
  from decode, and how many refused guesses were asked for later.
- A GPU failure while the next layer's experts are guessed fails the pass instead of going unnoticed.
- `ORIGAMI_NEMOCHONK_EARLY_READS` is gone: early reads are always on.

**Also**

- **Locate… on the dashboard finds a model that was never added.** When the `model` setting named a GGUF by its path and the file
  was moved, the model was missing from Drives and files, and Locate… refused it. It is now listed as missing, and Locate… points the
  setting at the new place. A model added under more than one name (a low-bit variant shares its base's file) moves under all of
  them.
- **A start says where its time went**: under `ready in N s`, the server's log has a line with each part of the load (the model's
  files, weights, tokenizer, memory and kernels, hot copy and drive speeds, server). The tokenizer now loads while the weights are
  read, not before them.
- **Qwen writes at an even speed after a long prompt.** The thread that feeds the GPU slept twice a layer, so macOS often moved it to
  the efficiency cores for the first seconds of a reply, and the GPU stood idle for about a quarter of every token. That thread
  now spins while it waits for the router (not in Low Power Mode) and prepares the next layer without waiting for the guess of its
  experts. Replies are unchanged; a reply now keeps most of one performance core busy also where no expert is read.

## 3.7.0.2 (2026-12-28)

Replies are unchanged. The arithmetic digest changed (files it covers were edited): every model's saved prompts are read again once.

- **A context kept in files no longer makes replies crawl.** With the context in files (`context_on_disk`, or automatically when it
  would take more than a quarter of Origami's memory: Qwen at 256K on a 32 GB Mac), Origami planned its memory as if the files took
  none. They do: while a reply is made the GPU holds their pages. The experts grew into that memory, macOS pushed the context out,
  and every token read it back: replies fell from about 10 tokens a second to between 0.1 and 1, then recovered when the budget
  was cut, again and again. Between requests the same pages looked like free memory, so the budget grew straight back. Now the
  files count like a context in memory (the experts get that much less, 6.8 GB for Qwen at 256K), and the memory governor no
  longer takes Origami's own file pages for free memory. A context too large to fit beside the model still starts, paged by
  macOS and slow, and the start-up line says so. `context_on_disk false` keeps a context that fits in memory, where it takes
  only what the conversation has used.
- **`process_pageins` in a reply's figures** (the log's `reply:` line and `/v1/status`): pages the model's process read back from
  disk since it started. It stays flat while replies are written unless macOS pushed out memory the model needs.
- The dashboard's "Context on disk" setting no longer says it is for GLM and DeepSeek only: it is for every model.
- `ORIGAMI_NO_BFLOAT_MATRICES` and `ORIGAMI_EXECUTION` are gone: nothing read their effect any more.

## 3.7.0.1 (2026-12-27)

Replies are unchanged.

- **The dashboard's prompt reading speed counts long prompts only** (500 new tokens or more). After a few short questions it showed about
  12 tokens a second, which was the fixed start of a reply, not reading.

## 3.7.0 (2026-12-27)

Qwen runs on another engine, so its replies at temperature 0 may change once. GLM's, DeepSeek's and Mistral 5's are unchanged. The
arithmetic digest changed (files it covers were edited): every model's saved prompts are read again once.

**Breaking.** Qwen runs from whole GGUF files only. MLX folders, NVFP4 builds and folders an earlier version converted no longer
run: they stay in `origami model list`, and starting one says which GGUF to download (`origami model replace <name> <file.gguf>`
keeps the name and its settings). `origami store`, the `stores` setting and the packs of experts they made are gone; use
`hot_copy_dir` and `hot_copy_more` for more drives. So are `speculation` (the MTP head) and `origami model standalone`. A settings
file, variable or LaunchAgent that still names them works: the value is ignored with a sentence that says so. Nothing is deleted on
its own: the dashboard's Drives and files and `origami uninstall` delete the old packs. Saved prompts are read again once.
[How to move over](docs/models.md#coming-from-an-mlx-or-nvfp4-build).

- **One engine for every model.** Qwen now runs on the one that GLM, DeepSeek and Mistral 5 use, from its GGUF as published, nothing
  converted: the n-gram table is read from the file, and images through the build's vision projector (`mmproj-….gguf`) beside it.
  `hot_copy`, `context_on_disk`, saved prompts and the quality levels mean the same for all of them.
- **`origami setup` recommends Qwen's GSQ-RCO IQ3_S build** (ISTA-DASLab, 84.5 GB with its vision projector). It solved 11 of 12
  checkable tasks with a larger n-gram table than the download's; it is not scored yet with its own, and the wizard says so.
- **Moving or deleting a hot copy on the dashboard changes its setting** when the copy is in the default place too: a moved copy
  sets `hot_copy_dir`, and a deleted one turns `hot_copy` off instead of being built again.
- **`origami uninstall` no longer deletes the logs in `~/Library/Logs/Origami` when `data_dir` is not the default folder**: another
  Origami on the same Mac may be writing them.
- **Automatic memory leaves macOS a little less**: 3.2 GB on a 32 GB Mac instead of 4.3, 2.4 on 16 GB instead of 3.2. A
  `memory_limit` and a measured limit keep the old share. On eight days of recorded memory it holds another 0.8 GB.
- **Qwen's conversation is wired too**, like the other models' since 3.6.0.2: each part once it is full, while the context is
  in memory (not when it is kept in a file, and not on Macs too small to wire the model).

- **Every model chooses a drive by the same rule.** How a drive's speed is learned and forgotten, and when a drive that was
  avoided is tried again, is now one piece of code for every model. GLM, DeepSeek and Mistral 5
  could stay away from a drive too long after a slow moment.
- **`ORIGAMI_EXECUTION` and `ORIGAMI_NO_BFLOAT_MATRICES` do nothing any more**: they chose between kernels of Qwen's earlier engine.
- **`memory_auto_measure` is removed.** Automatic memory already follows what your other apps leave; a limit measured while
  idle only held it to one level, and such a limit measured by an earlier version no longer counts. A settings file that
  still has the key works; `origami config unset memory_auto_measure` removes it. `origami tune --memory` stays.

- **`idle_refresh` finds the slow parts and rewrites only those.** Some SSDs read data slowly once it was read very often. On
  the one this was measured on, much-read parts of a model gave 660 MB/s and an unread file beside them 2,580; rewriting
  one part brought back that part alone (3,216). The idle server now times every 256 MB of the model's most-read files
  against data just written to the same drive, after about 25 full readings or when it sees slow reads, at most once a day,
  and rewrites the parts under 70% of that. Before, it rewrote everything after 15 TB. If rewriting does not help a drive,
  it stops and says so. `origami refresh` still rewrites everything.

## 3.6.0.2 (2026-12-26)

Replies at temperature 0 are unchanged. The family engines' arithmetic digest changed (a file it covers was edited): GLM's,
DeepSeek's and Mistral 5's saved prompts are read again once; Qwen's are kept.

- **Automatic memory takes what is free, and takes it back at once.** Without a `memory_limit`, Origami now starts with all
  the memory your other apps leave (but what macOS needs), gives back what another app takes and no more, and has it again
  about 10 seconds after it is free. Before, it started at a level learned from two weeks of use and, after a cut, grew by
  about 1 GB an hour. Replayed on eight days of a 32 GB Mac's recorded memory, it holds 19.5 GB on average instead of 13.6.
  It cuts more often (4.6 times an hour instead of about once), a few seconds of reading an hour. If memory it just took is
  asked back, it stays lower for five minutes. "Forget the learned start" is gone from the dashboard.
- **A `memory_limit` or a measured limit behaves as before.**
- **The conversation stays in memory** with GLM, DeepSeek and Mistral 5: it is wired like the model, so macOS no longer
  compresses parts of a long one. Qwen's is unchanged.

## 3.6.0.1 (2026-12-26)

Replies at temperature 0 are unchanged, but the arithmetic digests changed (files they cover were edited): every model's
saved prompts are read again once.

- **Mistral 5 Nano and Flash no longer slow down in the middle of a conversation.** Since 3.5.2 they start reading a
  layer's experts early, and those reads picked their drive from estimates that only a prompt's reads updated. After a
  turn with little new text, whole replies could read from the slower model drive instead of the hot copy: on an M2 Pro
  with an external SSD, 14 tok/s became 4. The early reads now keep the estimates current themselves.
- **New, off by default: `idle_refresh`.** The server rewrites the model's most-read files in place while it is idle, once
  the drive got slow at reading them (or after 15 TB of reads), at most once a day. Each 8 MB is compared with a SHA-256
  before it is written and read back after, and kept beside the file until then, so a crash or a power cut cannot lose it.
  A request waits for one 8 MB write at most. It uses the drive's write life: about twice the files' size a pass. Turn it on
  with `origami config set idle_refresh true`; it runs while a model is loaded. See
  [docs/troubleshooting.md](docs/troubleshooting.md#rewriting-while-idle).
- `origami refresh` compares each part with a checksum before it writes it back, and stops at one that differs. The first
  refresh of a file reads it once more to make them.

## 3.6.0 (2026-12-24)

Replies at temperature 0 are unchanged for every request that does not ask for the new field; saved prompts are kept.

- **A sooner first word on long texts, when a request asks for it.** With the new `prompt_reader` setting (a small Qwen3.5
  GGUF, the 2B: 1.3 GB) and `"origami_shorten": true` in a request, the small model picks the parts of a long tool result or
  document that matter for the question, and the model you chose reads only those. On an M2 Pro with 32 GB, a 16K-token
  prompt with 30% kept: Qwen 91 -> 34 s, DeepSeek 159 -> 72 s, Nano 72 -> 54 s. It is not exact: the model does not see the
  rest. Right answers went from 39 to 38 of 48 on Qwen, 9 to 8 of 12 on DeepSeek and 22 to 21 of 24 on Nano; an answer that
  needs two facts far apart is the weak spot. GLM and Mistral 5 Flash use the same code and have not been run with it.
- Later turns send the same shortened text, so saved prompts still match. The model is told that a text was shortened, and
  gets it whole when it reads it again. `"tool_results"` leaves a user's messages alone; `"origami_whole": true` protects a
  message. See [docs/integration.md](docs/integration.md#shorter-long-texts).

## 3.5.3.1 (2026-12-23)

Replies at temperature 0 are unchanged; saved prompts are kept.

- **Twelve saved system prompts instead of four**, beside the conversations, so a harness with many agents can keep (and
  pin) each one's. A slot takes disk only once it holds a prompt.

## 3.5.3 (2026-12-22)

Replies at temperature 0 are unchanged, but the arithmetic digests changed (files they cover were cleaned up): every
model's saved prompts are read again once. About 3,900 lines fewer. From an analysis of 3.5.2.2 in use.

- **Saved prompts are kept in more cases.** The conversation evicted first after a restart is the stalest, no longer the
  one in use; a read error or a drive that is away keeps the entry (only proven damage or another build's save is
  forgotten); a drive that macOS numbers anew keeps its models' saved prompts, counts and copies, and a stopped
  `origami refresh` can be resumed on it.
- **One automatic memory budget for every model.** GLM, DeepSeek and NemoChonk now start from the same formula as Qwen
  instead of a flat 70% of memory. Tested on a 32 GB Mac only. A nightly measurement that kept no limit is no longer
  repeated every night.
- **Quieter server.** The dashboard asks every 5 s when nothing runs, and looks at the drives only on Models & Storage.
  Its polls are no longer written to the record files (34–58 MB a day). When a busy model gives no report in time, the
  last one is used, and `/v1/status` says how old it is (`report_age_seconds`). Writing request texts no longer holds
  up the next request, and the log says when they stop at 200 MB.
- **Large images on slow connections** get more time to arrive.
- **Failures.** A lost GPU no longer leaves a Qwen prompt read waiting; a DeepSeek or NemoChonk drafting step that fails
  leaves the conversation as it was; a model process or dashboard job stops when the server that started it is killed,
  also while the model loads; a drive that does not answer holds one thread, not one more per check.
- **`origami uninstall` keeps every model file** inside Origami's folders and names what it keeps.
- **Settings.** The settings file and the service's plist are readable by you only from the moment they are created, and
  a linked settings file stays a link; stores added at the same time by two commands are both kept; `origami doctor`
  warns that with `lan_key off` any device on the network can also change settings, stop Origami and start jobs.
- **Clearer words.** The slow-drive advice gives the bytes `origami refresh` rewrites and an honest time; hot copy lines
  give what the copy holds, not the file's size with its empty slots; speeds measured on one M2 Pro are labelled so.
- **Removed.** Attention reporting (`origami_attention`, `ORIGAMI_ATTENTION`, new in 3.5.2). `origami_thinking_only`:
  a request that still sends it with `origami_mode: fast` gets the non-exact level for the whole answer.
  `requests.http.recent`, `front_http.recent` and `delayed_experts` in `/v1/status`. Experiments that no release
  setting turned on, with their switches and kernels, among them `ORIGAMI_FAMILY_SAME_DRIVE_HOT_COPY` and seven debug
  switches of the GLM, DeepSeek and NemoChonk engine ([docs/switches.md](docs/switches.md) lists what is left). A
  hand-written configuration that still names a retired switch loads, with a warning where the value no longer
  applies.

## 3.5.2.2 (2026-12-20)

Replies are unchanged; the family and Qwen arithmetic digests changed (saved prompts are read again once).

- Fixed: `origami_attention` no longer turns speculative decoding off. A verify step's rows are counted aside and only
  the kept ones are added, so drafting (NemoChonk, DeepSeek, Qwen's drafters and its pair step) runs as without the field.

## 3.5.2.1 (2026-12-20)

Replies are unchanged; no digest changed.

- New: the dashboard's **Advanced** view: every setting the other views did not show (chat commands, listing every
  model, the thinking cap, idle unload, start on a request, expert memory, GPU keep-awake, GLM/DeepSeek context on disk,
  NemoChonk's half-precision context, hot copy free space, Qwen's MTP head, request records, update checks, the port, a
  trusted proxy, the API key), each explained with its default and when a change applies. Presets keep them too, except
  the server's (port, proxy, API key, data folder).

## 3.5.2 (2026-12-20)

Replies at temperature 0 are unchanged at `exact` (every new kernel gives the same bits as the one it replaces, and
drafting gives plain decode's tokens), but all three arithmetic digests changed: every model's saved prompts are read
again once.

- New: **NemoChonk quality levels** `dynamic`, `fast` and `fastest` (opt-in, as on every model). On Nano `fast` and
  `fastest` took about 44% less time a token than exact, with no flipped word where exact was sure, and solved 11 and
  12 of the 12-task check (exact 12).
- New: **exact speculative decode for DeepSeek and Qwen** (`ORIGAMI_DEEPSEEK_DRAFTER=lookup`,
  `ORIGAMI_QWEN_DRAFTER=lookup|mtp`, off by default), sharing NemoChonk's controller, which pauses drafting when it
  does not pay. Tokens are plain decode's; the speed gain depends on the reply (0.6× to 1.8× in our runs), so it stays off.
- New: NemoChonk `state_precision f16` (opt-in): attention keys, values and indexer keys in half, half the memory a
  token of context. Replies differ slightly from `f32`.
- Faster: NemoChonk decode reads a block's routed experts while its mixer runs (`ORIGAMI_NEMOCHONK_EARLY_READS=0`
  turns it off), and fused decode kernels (the head, stream mixing, q/k/v convolution and norms, the recurrent scan),
  all with the same bits.
- Faster: long prompts read ahead across family layers without experts, and Qwen's selection reads its mask inside
  the radix select (same bits).

- Faster: **DeepSeek's and GLM's indexer scores in tiles** (`index_scores_tiled8`, plain and masked, 32 heads in groups
  of 8 as before): 1.4× on a 256-row chunk at 16K–64K positions. DeepSeek's masked layers past 16K compressed positions
  keep the old kernel, which was faster when the kept blocks are scattered.
- Faster: **Qwen's long prompts.** The indexer's dot products in larger tiles (each key read once per 8 query rows, the
  same matrix-multiply chain): 2.2–2.4× at 32K. The top-512 selection by a radix threshold, then a sort of the 512 (the
  same set in the same order): 3.2× at 32K, 4.5× at 128K. About 45 s less GPU time on a 128K-token prompt, more beyond.
- New: `"origami_attention": true` (chat completions) reports in the usage how much attention each prompt message got
  from the reply, in every family; replies are unchanged, and nothing runs without the field
  (`ORIGAMI_ATTENTION=1` turns it on for every request).

## 3.5.1.1 (2026-12-19)

Replies at temperature 0 are unchanged (every change gives the same bits), but the family engines' arithmetic digest
changed: GLM's, DeepSeek's and NemoChonk's saved prompts are read again once. From an analysis of NemoChonk's first
production hours.

- Faster: **NemoChonk reads long prompts much faster.** Its indexer scored each new row against every earlier
  position one score a thread; scores are now computed in tiles of 16 rows × 32 positions with each key read once per
  tile, the same operations in the same order (`index_scores_tiled4`, `family_index_scores_tiled_matches`). One
  256-row chunk at 100K positions: 220 → 26.5 ms. A 142K-token prompt took 32 minutes, most of it this scoring.
- Faster: a prompt's embedding rows are read from the model file in few large reads, each distinct row once (a 148K
  prompt spent 16 s reading them one at a time), on GLM, DeepSeek and NemoChonk.
- Fixed: the dashboard showed 0% for the whole of a long prompt on GLM, DeepSeek and NemoChonk (a 26K-token NemoChonk
  prompt read for 143 s at 0%): a prompt call reads all its rows layer by layer, and its progress moved only at the
  end. It now moves as each layer begins.

## 3.5.0 (2026-12-19)

- New: **NemoChonk** (Mistral 5 Nano 95B and Flash 422B, GGUF `nemochonk`) runs on the family engine: three residual
  streams, recurrent and indexed-attention layers, squared-ReLU latent experts read on demand, Mistral's template with
  `[THINK]` and `[TOOL_CALLS]`, efforts low, high and max. Exact only. Nano MXFP4_MOE writes about 13 tok/s on an M2 Pro
  with 32 GB; B2 12 of 12.
- Fixed: a GGUF whose tensors carry trailing size-1 dimensions (LM Studio's) is read as ggml reads it.
- New: NemoChonk reads images through its vision projector (`mmproj`, llama.cpp's `pixtral`).
- GLM's and DeepSeek's replies are unchanged (the DeepSeek 1214's tokens equal 3.4.0's on a replayed turn), but the
  arithmetic digests changed: saved prompts are read again once.

## 3.4.0 (2026-12-18)

Replies at temperature 0 are unchanged (every change is exact), but all three arithmetic digests changed, so saved
prompts are read again once. From ROADMAP's 2026-12-16 plan (W5, W6, W10, W16a, W18).

- Faster: **Qwen pauses pre-routing while nothing is being read.** Guessing the next layer's experts costs about 5 ms
  of GPU a token and pays only when experts are read. It now pauses while the last 8 tokens averaged 12 reads or
  fewer, and resumes inside the first token above that. A warm repeated turn went from 56 to 52.5 ms a token; a cold
  one is unchanged.
- Faster: Qwen's key and value projections run as one paired dispatch (bit for bit the same).
- Faster: sampling at temperature > 0 with top-k up to 64 looks only at the top candidates: about 1.5 ms less a
  token, the same draws.
- Faster: Qwen's hot-copy reads end on a 4 KiB boundary, so no tail read goes through the file cache (0.08–0.19 ms a
  read in the bench).
- Faster: the exact-timeline check remembers what it has already checked (about 0.5 s sooner first word at 70K+
  cached tokens).
- Fixed: **memory taken by a cut now really leaves.** A retired slab of expert cache stayed allocated (but no longer
  wired) until its thread's autorelease pool drained, so a cut took the budget but not the memory (1.47 GB on average
  on DeepSeek-1214 in production). A cut that arrived while a guessed read hung was never applied. The front process
  grew without bound (2.0 GB after 39 hours) for the same autorelease reason.

## 3.3.9 (2026-12-16)

Replies at temperature 0 are unchanged, and saved prompts carry over (no engine arithmetic changed; the digests are
the same). Memory that follows the Mac again after a measurement, and a dashboard that says the right thing about
it (ROADMAP 0.24).

- Changed: **a measured memory limit well under the automatic one is where Origami starts, not where it must stay.**
  The memory search measures what the Mac keeps at that hour. Made while another program held half the memory (a
  second local model), it chose 11.6 GB on a 32 GB Mac, and automatic memory then served with 4.4 GB of experts until
  the owner set a limit by hand, which held 23.5 GB the same night. A measurement 2 GB or more under the automatic
  ceiling is now the level Origami starts at and keeps against anything but real memory pressure; while memory stays
  free it takes more by itself, half the way to the ceiling a step, never more than is free, and gives it back when
  macOS asks. On unsloth's DeepSeek-V4.1-Flash-1214 UD-IQ1_M with that 11.6 GB measurement the budget was at 17.8 GB
  45 s after the load and replies ran at 3.7 tok/s against 2.3 on 3.3.8 (same prompts, no hot copy, one pair). A
  measurement near the ceiling or above it, and a `memory_limit` of yours, work as before.
- Fixed: **"Slowed by" no longer advises a memory limit far under what the Mac is holding.** With a limit of 25 GB
  held at 23.5 GB it said "Set it to 11.6 GB" (an earlier measurement) and, in the next line, that 25 GB was "the
  most this Mac kept". A measurement under what Origami holds now is not shown as a limit this Mac does not keep,
  on the page's Memory line either, and a limit is called the most this Mac kept only when a measurement says so.
- Changed: the dashboard's memory strip names its first part "Model, always loaded" (it said "Origami"): it is the
  part of the model every token needs (attention, shared experts, the output head), kept as the file stores it;
  6.9 GB for unsloth's UD-IQ1_M build of DeepSeek 1214, 5.6 GB for the 1017 Coder. Origami's own overhead beside it
  is about 0.2 GB.

## 3.3.8 (2026-12-15)

Replies at temperature 0 are unchanged (the model-free bitwise checks give the same bits; not replayed on a real
model). Every saved prompt is read again once after the upgrade (the engines' files changed; no arithmetic did).
DeepSeek-V4.1-Flash-1214, DeepSeek's release of 2026-12-14, and images for DeepSeek (ROADMAP 0.23).

- New: **DeepSeek-V4.1-Flash-1214** runs. It is the same model as 1017 with new weights, and its GGUF builds carry
  DeepSeek's own chat template, which 3.3.7 could not read (Python's `dict(a, **{k: v})`): every request to such a
  build would have failed. The template now renders DeepSeek's own test conversations to the reference's text. Run
  on AtomicChat's GSQ-RCO IQ2_XXS build (223 GB): text, thinking, a recorded agent turn with 26 tools, and two tool
  calls in one reply, which this release is trained to make; 12 of 12 scored tasks at `exact`. `origami setup` recommends
  that build beside the 1017 one, with its checksums.
- New: **DeepSeek reads images.** Keep the build's vision projector (`mmproj-…gguf`, about 1 GB) in the model's
  folder or the one above it; the model then takes images on every API as Qwen does, and lists the `vision`
  capability. A photo or a screenshot becomes up to 1,024 tokens and takes a few seconds on the GPU before the prompt
  is read; a follow-up turn continues after the image from the saved conversation. Asked to point at something, the
  model answers with its own markers (`<｜point｜>[[348,513]]<｜/point｜>`, thousandths of the picture). Without the
  projector an image is still replaced by a line of text. GLM reads text only.
- Fixed: an Engram file of another release is no longer taken as a build's missing part. ISTA-DASLab's builds share
  one Engram file named on its own; 1214 has the same tensors as 1017 and other weights, so 1017's file beside 1214's
  parts would have loaded and written nonsense. A file whose header names another release's number is passed over.
- Fixed: `max` thinking on a template that knows both `xhigh` and `max` (DeepSeek's own for 1214) asked for `xhigh`,
  which that template reads as `high`.
- Fixed: with a memory limit set by hand, an image could be refused with "Insufficient memory for this request" a few
  megabytes short of the limit (seen with DeepSeek; Qwen's images go through the same code): the experts' memory is
  now asked for slightly more than is short.

## 3.3.7 (2026-12-14)

Replies at temperature 0 are unchanged. GLM and DeepSeek read their saved prompts again once after the upgrade (their
engine's files changed; no arithmetic did). From three days of the DeepSeek Coder serving an agent (ROADMAP 0.22).

- Fixed: with a memory limit (set by hand or measured), a prompt could be refused with "Insufficient memory for this
  request", and the memory for experts could be emptied when a conversation grew. Pages the engine had just given
  back were still in the process's footprint and were counted as lasting overhead; they no longer are, and a prompt's
  working memory waits up to a second for them to leave. The same accounting kept the expert memory 1–3 GB under its
  target for whole requests.
- Fixed: a memory-pressure warning while a model had only just loaded (its expert memory still empty) dropped the
  budget to its minimum and held it there. Such a cut takes nothing, so it is no longer remembered: the budget returns
  to the limit when the pressure is over.
- Changed: a limit you set yourself climbs back after a cut as a measured one does, half way at once and about 1 GB
  an hour after that, without waiting for 6 GB of free memory.
- Changed: the memory search halves the gap between the highest limit this Mac kept and the lowest it did not, up to
  twice (it stopped after one step). Its result says "automatic mode uses it" when automatic memory does, instead of
  a command to run, and Setup's Memory limit line says which figure Automatic uses.
- Fixed: GLM's and DeepSeek's wait on drive reads was never counted (zero in every record since 3.3.4.1), so the
  dashboard could not say that a reply waited for the drive or that memory was what slowed it.
- Fixed: "Slowed by" said "The hot copy holds 65.5 GB of its 73.0 GB" for good when the copy's size was set above all
  the model's experts. The line now compares with what there is to copy.
- Changed: the last experts of a hot copy (under 1 GB together) are added after an hour instead of never, so a copy
  set to hold the whole model does.
- Changed (GLM, DeepSeek): with every slot taken, a conversation keeps its last saved end before the newest when
  another saved conversation has not been used for an hour (that one goes instead; only where more than three
  conversations are kept). A turn that failed or was stopped and comes back changed restarts from that end, not from
  the system prompt.
- Changed: after a restart, a conversation read again says why in its record and on the dashboard ("the app changed
  the start of the conversation after 2,992 tokens"), also when the app changed a single token of it, such as a date
  in its system prompt.

## 3.3.6.2 (2026-12-13)

Replies at temperature 0 are unchanged, and saved prompts are kept.

- Fixed: a model drive that macOS unmounts during a reply was not always seen as gone. Its reads can fail with errno 83
  (EDEVERR, "Device error") while the file still answers `fstat`; the request then ended with the bare 500 `Inference
  request failed`, and the status stayed `ready`. Errno 83 now counts as the drive leaving, like ENXIO and the others:
  the client gets 503 `drive_stalled` saying the model drive is not connected, `/v1/status` says `degraded`, and
  reading resumes by itself when the drive is back, with no reload. Checked on the classification only, not by
  unmounting a real drive during a reply.

## 3.3.6.1 (2026-12-12)

Replies at temperature 0 are unchanged, and saved prompts are kept. Only a request with images for a model that reads
text only is read differently: it was refused before.

- Changed: a model that reads text only (GLM, DeepSeek, a Qwen build without a vision tower) no longer refuses a
  request that holds images (`images_unsupported`, a 400 that ended an agent's session when a tool had loaded a
  picture). Each image becomes the line `[an image was left out: this model reads text only]` in its place, on every
  wire, so the model answers and can say what it did not see. Checked on the request parser only, not yet on a real
  agent session.

## 3.3.6 (2026-12-12)

Replies at temperature 0 are unchanged: the same tokens as 3.3.5 on replayed agent turns of Qwen (four turns of 42K–44K
tokens) and DeepSeek (two turns of 38K–39K). GLM was not replayed (no GLM build was at hand). Saved prompts are read
again once (the arithmetic files of all three models changed).

- New: no size of the Qwen model is fixed in the code. Layers, widths, experts, heads, the n-gram table and the longest
  context come from the checkpoint (`QwenShape`), and a shape runs when its kernels are checked against the host
  reference: Qwen3.8-Flash-Next and Qwen4-35B-A3B today. Another shape is refused with the setting that differs.
- New: **Qwen4-35B-A3B** is compatible (`origami model add <its .gguf>`; not a supported model: `origami setup` does
  not offer it and it is not measured for each release): 40 layers, 256 experts of which a token uses 8. On
  unsloth's UD-IQ4_XS build it loads in 6 s and writes 13–23 tok/s on short replies on a 32 GB M2 Pro; 8 of 14 short
  replies at temperature 0 were word for word those of another engine on the same file, the others differed in wording
  (its dense weights are re-quantized to 4-bit, as for every Qwen GGUF). Text only: images are refused. A model this
  size fits in memory whole, so an engine that keeps it there is faster; Origami's gain is for models that do not fit.
- New: a context longer than 262,144 tokens for a model that declares one (Qwen4-35B-A3B: 1,048,576). Past 262,144 the
  context is kept in a file and a wider set of attention tables is built; up to 262,144 the kernels and every stored
  byte are the ones of 3.3.5. Not yet run on a real conversation of that length.
- Changed: the hot copy leaves 5% of its drive free, at least 5 GB and at most 20 GB (20 GB before, so nothing changes
  on a drive of 400 GB or more); `hot_copy_free` states another size.
- Fixed: "Found on this Mac" offered the GGUF a model already reads its experts from as another model to add.
- Fixed: the storage map called the hot copy of the model in use "unused" and offered to remove it when a file's
  identity had changed since the model was added (a refresh, a move): it went by the fingerprint recorded then.
- Fixed: a Qwen GGUF of a size Origami cannot run was listed as "converts once" and refused only by `model add`.
- Fixed: a chat template with a variable named `call` (Qwen4-35B-A3B's) was refused by the template engine.

## 3.3.5 (2026-12-10)

Replies at temperature 0 are unchanged: the same tokens as 3.3.4.1 on replayed agent turns of Qwen, GLM and DeepSeek. Saved prompts are read again once (the decode files of all three models changed).

- Faster: Qwen writes 2–5% faster on replayed agent turns (8.2–8.4 tok/s against 7.9–8.0 in the same session, two
  interleaved rounds), with the same tokens. Its recurrent-state buffers are pooled instead of made anew for every
  layer and token, hot token embedding rows are kept, the final readout is one command buffer, pre-routing no longer
  computes an injection it throws away, experts a level skips cost no GPU work, and the top-10 selection and the
  router's matrix-vector kernel run without barriers. An audit's other changes were built, measured on the real
  models and taken out again (ROADMAP 0.20).
- Changed: GLM and DeepSeek read ahead for short prompt calls, run an expert's consecutive rows as one run and take
  token embeddings from the loaded rows. A request can turn the short read-ahead off
  (`origami_tune.family_short_read_ahead`), and the records count prompt read-ahead and embedding reads.
- Fixed: a build that never had two idle minutes with the model loaded wrote no canary, so the next build could not
  keep its saved prompts. The canary is now also written at a stop.
- Fixed: a supervisor's next request waited for its sub-agent's saves (up to 15 s). Only a request that continues the
  conversation being saved waits now.
- Fixed: saved prompts were not reused within a run when the context folder was on an exFAT drive.
- Fixed: a model whose port was taken between the front choosing it and the model listening now starts again on
  another port, instead of failing the start.
- Fixed: a hard link to a model file gave the model another identity (its counts, saved prompts and memory
  measurement were lost). `origami refresh` says when a rewrite keeps the identity.
- Fixed: a server could crash at its start while reading its settings on several threads.
- Changed: the request log no longer holds a line for every status or health poll (they were 98% of its lines), and
  a finished request carries its counters once.
- Added: the dashboard sets how many conversations are kept (`prompt_cache_entries`), under Folders Origami uses.
- Added: a Homebrew formula that builds a release from source (`Formula/origami.rb`), and `origami service install`
  makes the launcher the login item's program, so an upgrade keeps the Removable Volumes permission.
- Added: `origami verify --deep` compares hot-copy records with the model's; `doctor` advises on hot copies for GLM
  and DeepSeek as serving decides; a `--base` variant shows what it reads.
- Changed: "Slowed by" names a script by its script and two apps on the memory line; saved prompts waiting for their
  canary say so; the log says how much room an image borrowed from the expert cache; the setup wizard wraps long
  paths on a phone.
- Experiments, per request and off by default (docs/switches.md): late experts that join when their read lands
  (`origami_tune.delayed_experts` version 2, Qwen) and levels only inside thinking (`origami_thinking_only`). On
  replayed Qwen turns neither meets the quality bar yet, nor do `dynamic`, `fast` and `fastest` there; on DeepSeek and
  GLM `dynamic` (+41%, +20%) and `fast` (+69%, +43%) do.
- Removed: the experiment switch `ORIGAMI_FAMILY_RESIDENT_Q4_PACK`.
- Tools: `Tools/bench` replays recorded agent turns, decodes levels along exact's reply and makes the tables.

## 3.3.4.1 (2026-12-02)

Replies change only for requests with thinking and tools, and only inside their tool calls. Saved prompts are read
again once (the decode loop's files changed, not its arithmetic).

- Fixed: a system prompt's snapshot was lost whenever the next request arrived before it was written, which is every
  time for an agent's sub-agent. The log said "saving 1792 system", nothing reached the disk, and each new sub-agent
  read its 2,000-token prompt again (12 to 16 s). A snapshot put off is now kept until it is saved.
- Fixed: a tool call that ended inside a parameter without a value (`<parameter=wait>`, then the closing tags) was
  passed on as text, which ended an agent's turn without a word. The call now stands without that parameter, and the
  app answers the missing argument.
- Changed: a request with thinking and tools samples its tool calls with the tools values (temperature 0.2, top_p
  0.9) from the token that opens a call, and keeps the thinking values (1.0, 0.95) before it. Since 3.3.3.1 the whole
  reply used the thinking values. A request's own values still go over both. The request record says where the
  switch happened (`tool_sampling_from`).
- Fixed: `tools_sha256` and `session` in the request records changed on every request, because they were made from
  JSON with keys in no fixed order.

## 3.3.4 (2026-12-02)

Replies at temperature 0 are unchanged. Saved prompts carry over.

- Changed: when macOS takes memory back, Origami now remembers the level this Mac kept: half way between where the
  cut began and where it ended. A limit you did not set yourself (measured or automatic) starts there at the next load
  and regrows to it, then tries higher by itself, about 1 GB an hour. Before, each load started at the full limit again
  and was cut again within minutes on a busy Mac, and after a cut the budget stayed at the bottom until 2 GB more than
  the floor were free (16 minutes at 17.9 GB in one case seen). It now returns to the kept level within a few minutes
  of the squeeze ending (2 min 46 s when tested). Your own `memory_limit` still starts at itself.
- Fixed: cuts on three different days made a measured limit "stale", and every load then started at a far lower
  learned budget (15.7 GB of 25.4 GB on the development Mac, about a quarter slower) until Origami measured again
  while idle. Cuts no longer make a measurement stale; the kept level answers them within hours.
- Changed: the dashboard and `origami status` no longer list memory under "Slowed by" while the budget is within 15%
  of the limit or resting at the level this Mac kept. Other apps using part of the memory is a working Mac's normal
  state. The Memory line then says what Origami keeps to and that it tries more by itself. At the most memory this Mac
  kept, "replies wait for the drive" is listed only from 35% of the writing time (it was 20%, which a model larger
  than memory passes on almost every reply: 93% of the time in two days of agent turns).
- Docs: agent harnesses that run a supervisor with sub-agents should raise `prompt_cache_entries` (3 by default, up
  to 8), so the supervisor's saved conversation survives its sub-agents' turns.

## 3.3.3.1 (2026-12-02)

Replies at temperature 0 change for requests that declare tools, because their prompt is now the one the model expects.
Other replies are unchanged, except a think block that repeats itself word for word, which now closes.

- Fixed: tools reached the model with their keys sorted alphabetically (`description` before `name`, a schema's
  `properties` before `type`), not in the order apps send them and the model learned them. Every agent turn read a
  prompt the model was never trained on (13 tokens differed in a 5,500-token Pi turn). Tools now keep the app's order
  on every API. Saved prompts that include tools are read again once.
- Changed: a request with thinking and tools now samples with the thinking values (temperature 1.0, top_p 0.95, the
  model's recommendation) instead of the values for tools without thinking (0.2, 0.9). Near-greedy thinking looped.
- New: a think block that repeats itself word for word (512 tokens or more) closes as at a thinking budget, and the
  reply goes on to its answer (`reasoning_closed_by: repetition`). One such loop had held the server for 12 minutes.
- New: `request_texts true`, with `request_log`, keeps each request's whole body, system prompt and tools once by hash,
  so a bad reply can be sent again exactly. The documentation had promised the system prompts and tool lists, but none
  were kept.

## 3.3.3 (2026-12-01)

- Fixed: a request that added a large image to a long conversation could fail at once with "Insufficient memory for
  this request" (503), although the same request worked when sent again. The room the image encoder borrows from the
  expert cache was released too late. A refusal now logs how much was needed, reserved and released.

## 3.3.2 (2026-12-01)

Replies at temperature 0 are unchanged. Only the dashboard changed.

- **A new layout.** A left rail holds the machine on every tab: the crane as the state, the state plate, what is
  happening now, the model menu, Stop/Start and the tabs. On a phone the state and Stop/Start stay pinned at the top
  and the tabs at the bottom. The rest is panels: the speed in pixel digits beside a bar graph of the last replies,
  then the last request, the expert reads and the memory, then Health as tiles.
- **Nothing moves under the pointer.** A Setup dial's explanation opens with its **?** instead of appearing on hover.
- **One place per fact.** Health's memory line and its buttons live in the Memory panel; Setup shows this Mac's
  memory across the top with the four dials as tiles under it; Models folds each model's files.
- **A first run shows its path:** add a model, load it, connect an app, the step at hand lit.
- **Clearer actions.** A button at work names what it does ("Deleting…") and takes no second press; what an action
  said shows as a notice at the top right, and a failure stays until dismissed; questions before removing files,
  stopping a reply or a long measurement come in the page's own dialog, whose button names the action.
- The page no longer has a light theme.

## 3.3.1 (2026-11-30)

Replies at temperature 0 change on Macs with an M2 or later: the prompt kernels below sum in another order and round at
other points than before, at the same precision (FP32 sums, BF16 activations). On twelve checkable tasks 3.3.0 and
this build both solve twelve. An M1 keeps the earlier kernels and its replies.

- **Prompts start much sooner on Qwen with GGUF experts.** Seconds to the first token from a fresh start on an M2 Pro
  with 32 GB (IQ3_XXS, hot copy on the internal SSD), 3.3.0 → this build: 15.7 → 8.5 at 1.1K tokens, 16.6 → 10.8 at
  1.8K, 26.8 → 19.8 at 3.5K, 45.4 → 37.2 at 6.7K, 100.1 → 81.7 at 14K. What changed: the last, ragged 1 to 255 rows of
  a prompt took a slow reference path in every layer (about 4 s a prompt) and now run with the other rows; the routed
  experts, the block-sparse attention and the GDN recurrence use kernels ported from Splash 1.7.3-m1.1 (Apache-2.0),
  the dense kernels lost some barriers and passes, and a wave's expert tiles share their dispatches; with a hot copy
  the prompt reads ahead whole layers on both drives.
- `ORIGAMI_EXECUTION` keys for each of these (`gguf_expert_fused_tile`, `fused_sparse_prefill_attention`,
  `gdn_staged_scan`, `quantized_mma_one_barrier`, `dense_splitk_registers`, `prefill_device_tail`) turn one off.

## 3.3.0 (2026-11-29)

Replies at temperature 0 are unchanged.

- **Prompts start sooner on Qwen with GGUF experts.** A prompt of 1,000 tokens or more uses nearly every expert once,
  and until now each layer's experts were read only after the whole layer was routed, with the GPU waiting. Now a
  layer's experts start loading as each 256-row tile is routed, and with a hot copy (which is kept only off the
  model's drive) a prompt's reads go to both drives, each read to the one expected to finish it first. The first long
  prompt after a load also reads ahead without waiting for an earlier prompt to show that routing is dense. On an M2
  Pro with 32 GB (IQ3_XXS experts, hot copy on the internal SSD, model on a Thunderbolt drive), seconds to the first
  token from a fresh start, 3.2.2 → 3.3.0: 20.1 → 15.7 at 1.1K tokens, 21.4 → 16.6 at 1.8K, 30.9 → 26.8 at 3.5K,
  49.3 → 45.4 at 6.7K. Only reads change. The model's drive is read more during prompts than before (about half of
  a prompt's expert bytes), so a drive that slows on heavily read blocks is due for `origami refresh` sooner; a slow
  drive is noticed and given fewer reads.
- **A first-time setup.** `origami setup` on a terminal now goes through every step a new Mac needs, one question at
  a time, and pressing Return at each gives a working server: this Mac's memory and drives (free space, internal,
  Thunderbolt or USB, and what an external or exFAT drive cannot do); for each model a short list of vetted builds,
  each with its download size, the memory it needs, its score and the Origami version that scored it, and whether it runs as published or is
  converted (a lossy conversion says so); one recommended for this Mac; or another build (a Hugging Face repo, a file or
  a folder), checked from its headers before anything is downloaded and marked not vetted from then on. Then the drive
  for the models (the fastest with room, the room checked before the first byte), the hot copy, saved prompts and
  request records; context, memory and quality; whether to check GitHub for new releases once a day (`update_check`);
  starting at login, with the Removable Volumes permission announced
  before macOS asks; and a first test request. Qwen is downloaded by default; GLM and DeepSeek are offered.
- A build already on a connected drive is used where it is (also when given as another build); a network share is
  never offered; the hot copy step says what is copied and how big, and a copy of all experts is a choice of its own
  with its size (setup no longer builds one unasked); sizes are said as "about"; without a terminal, a progress line
  is printed only when it changes, every few seconds.
- Every step can be skipped, and on a Mac already set up every default keeps what is there, so running it again
  changes nothing. In scripts: `--yes` takes every default, `--answer <step>=<choice>` gives one, `--json` prints
  the steps and changes nothing. `origami setup --model …`, `--store …`, and `setup` without a terminal, `--yes` or
  `--answer` are the setup of one model as before.
- The dashboard's first run offers **Set up this Mac…**: the same steps from the same description (`GET v1/setup`),
  run as a job; starting at login and the test request stay in Terminal.
- The vetted list is one data file (`Sources/origami/VettedBuilds.swift`) a release updates: pinned repos and files,
  SHA-256s where the downloads recorded them, scores with the version that scored them. A figure that was never
  measured is shown as "not measured"; only builds Origami has scored are listed, and speeds are not (they depend on
  the Mac and its drive).
- Downloads of a listed GGUF build fetch exactly its pinned files, resumable, each checked against its pinned SHA-256
  (a file the Hub lists with another checksum is not downloaded). `HF_ENDPOINT` points downloads at a mirror.
- **Origami says when a newer release is out.** A running server asks GitHub's public releases API for the newest
  release (no account; the request carries only Origami's version) when it starts and then at most once a day, and
  keeps the answer in the data folder; drafts and pre-releases are ignored, and a failed, offline or rate-limited check
  says nothing. The dashboard's Now tab shows "3.x.y is available" with the release's first lines, its Replies
  paragraph and the commands to copy; `origami status` and `origami doctor` give the same line. `origami update`
  prints what is installed, what is available and the commands that update a build from source (`--check` asks
  now). Nothing installs by itself yet. `update_check false` turns it off.

## 3.2.2 (2026-11-29)

**Replies:** Qwen with GGUF experts can differ slightly from 3.2.1 at temperature 0 (the prompt read now computes small
expert groups with the same kernel as large ones); the 4-bit MLX Qwen, GLM and DeepSeek are unchanged. Saved prompts of
every model are read again once.

- **Qwen with GGUF experts: the same prompt gives the same reply whether part of it was restored from a save or all of
  it was read.** Two causes are fixed. An expert chosen by 8 rows or fewer of a read scope ran another kernel than a
  larger group, so a restore that moved the scopes changed the bits; every prompt-read group now runs the matrix
  kernel. And a prompt continued from a point that is not a multiple of 256 tokens was computed in other tiles than a
  whole read; an exact request now continues from the last multiple of 256 and reads up to 255 tokens again (about
  1 s, only on such turns). One limit stays: a turn continued after a reply is not bit-equal to the same text read
  whole, because a reply's rows are computed by the decode kernels.
- **Qwen replies are a few percent faster** (two same-prompt pairs against 3.2.1 on the IQ3_XXS build: 9.84 → 10.88
  and 9.79 → 9.91 tok/s; the replies differ, see above). A read the token is waiting for no longer shares the drive
  with the next layer's prediction reads (10.2 → 10.6 tok/s with the same tokens), and the shared expert and the
  routed GGUF experts run in fewer, wider GPU dispatches (GPU kernels 58 → 53 ms a token, same bits).
- **Qwen reads about a quarter of the bytes from the model drive during a prompt read** (12.8 → 3.6 GB for 24K
  tokens): each small per-layer embedding piece made macOS read a whole 16 KiB page; it is now read as its own 4 KiB
  blocks. Expert cache slots are rounded up to 4 KiB so an uncached read lands in its slot in one piece.
- **GLM and DeepSeek save conversations that continue a fast reply.** A save records the quality level its state was
  made with and is restored only by a request at that level; an exact request never restores a fast save. Older saves
  read as exact.
- **A request record that cannot be written says so in the log** (it was dropped silently when larger than 128 KB).
- **`ORIGAMI_KERNEL_PROFILE=1`** (debug) reports GPU time, encoders and bytes per kernel and per command label of a
  request, in its record and in the serve log; output is unchanged with it on.

## 3.2.1 (2026-11-28)

**Replies:** unchanged. Saved prompts of every model are read again once (the reading code under all three engines
changed).

- **Qwen with GGUF experts no longer fills the Mac's file cache while it reads.** macOS keeps everything past the first
  1 MiB of an uncached read whose buffer is not page-aligned, and Qwen's expert slots are not: about 0.7 MB of every
  1.7 MB expert read stayed in the file cache (2 → 14 GB during a 24K-token prompt read), macOS reported memory
  pressure, and Origami's memory budget was cut by 3–8 GB at nearly every turn. Such reads now go in pieces of at
  most 1 MiB (the same bytes). GLM and DeepSeek slots were already aligned (ROADMAP C7).
- **Qwen: the first reply after a prompt read no longer stalls about 2 s** while the expert cache is made resident for
  the GPU; that now happens on another thread as the reply begins (ROADMAP B8).
- **Qwen: a prompt read lends unused key/value room to the expert cache only while the Mac has it free** above the
  memory governor's floor and 1 GB; on a busy Mac it keeps the earlier, safer limit (ROADMAP C1').
- **GLM and DeepSeek reserve working memory for one step at load instead of 1.5 GB**, so the expert cache starts about
  2.3 GB larger (`ORIGAMI_FAMILY_LAZY_STARTUP_WORKSPACE` is now always on).
- **`origami model add` names a conversion that quantizes weights a second time** (what goes onto what, and its
  measured cost where one exists) and converts only with `--lossy` or a yes; the dashboard's Add shows the same line
  and asks. `docs/models.md` lists every published format of the three models as native, quantized once, lossy or
  refused. Every quantized Qwen GGUF is converted lossily today (about 10% added error per non-expert tensor).
- **`origami tune` is the memory measurement** (`--memory` means the same; `--tradeoffs true` still times the quality
  levels), and says in one line when a larger hot copy would help. The comparison of timing switches is gone (14
  production runs found no win), with `--recheck`, `--undo`, `--review`, the dashboard's Re-check and Undo and the
  `not_tuned` advice. Older saved results are ignored.
- **Removed:** split reads (`ORIGAMI_SPLIT_READS`, opt-in since 3.1.8: neutral on GLM's decode, and prompt reads are not
  bound by the drive) and `ORIGAMI_FAMILY_REFRESH_IDLE_OVERHEAD` (neutral), with their status fields.

## 3.2.0 (2026-11-28)

**Replies:** changed once for requests with tools (the tool list and past tool calls are written into the prompt as
Python writes JSON); otherwise unchanged. Saved prompts: GLM's and DeepSeek's carry over from 3.1.8.3; Qwen's are
read again once.

- **A turn after a tool call no longer reads part of the last reply again.** The chat templates' `tojson` wrote JSON
  with sorted keys, no spaces, `\/` and escaped non-ASCII, and tool calls were served with nested argument keys
  sorted; the models write (and were trained on) Python's form. After every call with a list or object argument (an
  agent's `edit`) the next prompt differed from the saved one. Both now keep the model's own form, so the next turn
  matches token for token (ROADMAP C2). A prompt that differs from a save is logged as `prefix_differs_at=K`, not
  `save_not_finished`.
- **Qwen keeps more experts in memory while it reads a prompt.** The prompt read's expert cache held back room for the
  whole context's key/value storage (3.6 GB at 128K); it now holds back what the conversation has and the request can
  add: about 2.5 GB more cache at 128K with a 28K conversation. GLM and DeepSeek already did this (ROADMAP C1').
- **Saved prompts are keyed per engine** (Qwen MLX, Qwen with GGUF experts, GLM/DeepSeek): a change to code only one
  engine runs no longer drops the others' saves. `origami refresh` keeps Qwen's saved prompts when every file reads
  back unchanged (ROADMAP C4).
- **Model aliases.** A request may name `qwen`, `glm` or `deepseek` and gets the default model of that family, else the
  one added last, so replacing a model breaks no client; `model list`, `/v1/models` and the dashboard show where each
  points.
- **`origami model replace <name> <source>`** swaps in another build under a name, keeping its settings, presets and
  default, while the server runs; it lists the old files' hot copy, saved prompts and counts with how to remove them.
  **`origami model standalone <name>`** gives a low-bit Qwen variant its own byte-checked copy of its base's files, so
  the base can be deleted.
- **After a power cut the model loads as soon as its drive mounts.** A start that found the drive missing used to stay
  failed until someone reloaded; the status now says it is waiting, and Stop ends the wait.
- **Every line of the server log has a time**, the model process's own included; "expert cache grew back" is one line
  per reply instead of one per token.
- **The dashboard's recent requests survive** an idle unload, a model switch, Stop and Start.
- **Now tab, memory:** the bar shows what Origami uses, what is free and what other apps and macOS hold; under it, how
  far Origami may still grow within its budget and how much of its limit is held back, and why. `/v1/status` adds
  `memory.owners`: reserved memory by owner.
- **Models view:** every row under Other files and Saved prompts names its model (a removed or replaced one by its
  last name, with the date), and an unused row says what deleting it loses. A model whose experts are read from a GGUF
  outside its folder shows what it reads; its Delete lists the files that go and those that stay, and never deletes a
  file another model reads.

## 3.1.8.3 (2026-11-26)

**Replies:** unchanged.

- **A low-bit Qwen build no longer stops after its first prompt read.** With 3.1.8.2's several expert slot sizes, the
  reply's memory preparation counted each memory slab that macOS would not lock as a full-size one; when enough of
  them were smaller, the count went below zero and the model process stopped (signal 5) as the reply began. It now
  counts each slab's own bytes.

## 3.1.8.2 (2026-11-26)

**Replies:** unchanged.

- **Low-bit Qwen builds hold about a quarter more experts in the same memory.** A GGUF whose layers' experts differ in
  size (GSQ-RCO IQ3_XXS: 1.36 to 2.33 MB by layer) kept every expert in a slot of the largest size, so 24% of the
  expert cache was padding. The cache now keeps up to three slot sizes, chosen from the file's own layer sizes (for
  IQ3_XXS: 1.56, 1.97 and 2.33 MB, 4.8% padding), and splits its memory between them by their layers' bytes, so every
  layer keeps the share of records it had. A prompt read holds its read-ahead per slot size. Models whose experts are
  all one size, the 4-bit MLX model included, are unchanged. When the memory is too small for each size to hold one
  layer's prompt read, the cache keeps one slot size as before (ROADMAP C5).

## 3.1.8.1 (2026-11-25)

**Replies:** unchanged.

- **Presets.** Setup › Presets keeps the saved settings under a name and brings them back later: the model, context,
  quality, thinking, memory limit and sampling. **Save as preset** names the settings saved now; each preset has
  **Use** (saves its values; Reload then runs them, as with Restore last working settings), **Update** (keeps the
  settings saved now instead), **Rename…** and **Delete…**. Tuning results come back with a preset's model and
  context, as they are kept per model and context. Hot copy sizes and folders are not part of a preset, so using one
  never builds or deletes a copy. Presets live in `presets.json` in the data folder; `GET /v1/presets` lists them.
- **Other builds of the three models load** where 3.1.8 refused them (found by checking 180 public repositories'
  headers with `inspect --family`):
  - A split set whose last part is a file named on its own is complete: ISTA-DASLab's GSQ-RCO DeepSeek builds share
    one `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` as their sixth part. Origami finds it beside the parts or in the
    folder above by the split keys in its header, with no link, and `inspect --family <owner/repo>` does the same on
    the Hub (it said "5 of its 6 parts").
  - A single file whose header says `split.count` 0, as some converters write, is read as one file, as llama.cpp
    does (it said "1 of its 0 parts").
  - A chat template that refuses a thinking level's name gets the level's number on DeepSeek's scale (low 50, medium
    62, high 75, max 100), else the nearest name it takes. ISTA-DASLab's DeepSeek template has no `medium`, so every
    request at the default level failed. Templates that took the name render as before.
  - A part found by its header may be other builds' part too: deleting a model keeps it, and the dashboard does not
    offer to move such a model (its note says why).

## 3.1.8 (2026-11-25)

**Replies:** unchanged at `exact`. Some level names now run other shortcuts: `dynamic` runs as itself on Qwen and GLM
(it ran as `faster`), and on DeepSeek `fast` (or `faster`) and `fastest` run `fastest`'s shortcuts (they ran as
`dynamic-fastest`, now DeepSeek's `dynamic`).

Every model offers the same quality ladder:

- **One ladder for all three models**: `exact` (the model's own replies, the slowest), `dynamic` (shortcuts only where
  the model is sure of the next word, between exact and fast), `fast` (the shortcut everywhere, replies differ
  slightly), and on Qwen `fastest` (the most shortcuts, replies differ most), the only model on which it stayed usable.
- **`fast` is the new name of `faster`.** The old name is still accepted everywhere (requests, `-faster` model ids,
  settings, chat commands), and a settings file holding it keeps working; `usage.origami_mode` and `X-Origami-Mode`
  now say `fast`.
- **`dynamic` is offered on every model.** On Qwen and GLM it stayed right on every task and was slower than `fast`.
- **DeepSeek's levels take bigger shortcuts at the same names**, as the plain ones saved it no time: its `dynamic` is
  what it offered as `dynamic-fastest` (about 30% less time than exact, every task right), and its `fast` runs
  `fastest`'s shortcuts (faster still; one task of 14 wrong, reasoning after `</think>` twice). Replies, the status
  and the dashboard say `dynamic` and `fast`; `dynamic-fastest` is still accepted and runs as `dynamic`.
- **GLM and DeepSeek asked for `fastest` run `fast`.**

Reading:

- **Split reads decide by each drive's current speed** (still an experiment, `ORIGAMI_SPLIT_READS=1`). When more than
  one connected drive holds the model, Origami reads from all of them at once, each a share that matches its measured
  speed, and stops using a drive that slows down. Each drive's speed
  comes from its own recent reads; one not read for 10 s is measured again before it is trusted. A read that is not
  worth splitting goes whole to the drive that would finish it first. Replies are unchanged (every drive holds the
  same bytes, checked as before). It stays off by default: with the whole model also on a fast internal drive it was
  about 2% slower than reading from that drive alone, and it wears the second drive.
- **`split_reads` in the status** no longer counts `read_whole.busy` (a busy drive now takes a smaller, later share),
  and adds `whole_from_other_source` and, per drive, the speed and age the last plan used (`sources`).

### Serving

- **Health and status no longer answer 503 while a few others are read.** Only two could be read at once, so with a
  dashboard open, another program's health check could get "Too many active requests". Further reads now take free
  request slots.

## 3.1.7.1 (2026-11-24)

**Replies:** unchanged.

The Now tab answers "is it slow, why, and should I do anything" by itself:

- **The big number is the writing speed a person means.** While a reply is written it is that reply's speed, the one
  the header shows. Otherwise it is all the tokens of the last five replies over the time they took to write, so two
  short tool calls no longer halve it (it was the median of the replies). Its label says which.
- **Slowed by names two more causes**, in `origami status` and `slowed_by` too (`warming_up`, `memory_full`):
  Qwen just loaded and warming up, over after the first reply (measured: its memory for the model's parts is full
  after one reply); and replies that spent a fifth or more of their writing time waiting for a drive at full memory,
  which means the conversation uses more of the model than fits. That line says whether anything can be done: nothing
  when the limit is already the most this Mac keeps, else what a higher limit costs macOS and other apps.
- **Health › Memory starts with a verdict**: the limit is not what slows it while warming up; the limit holds Origami
  back, and whether to change it; or the limit is enough right now.
- **"Nothing is slowing Origami down" no longer contradicts a slow last reply**: it adds that the reply was slower
  for a reason of its own and points to Last request.

## 3.1.7 (2026-11-24)

**Replies:** unchanged.

From two days of real agent traffic on one Mac:

- **`origami refresh --copy` rewrites the hot copy in place.** A drive that reads a much-read copy slowly was cured
  until now by deleting the copy and letting the server build it again. `origami refresh --copy` (server quit) writes
  the copy's own bytes back where they are, reads them again and compares the SHA-256 of both passes: the copy keeps
  its experts and needs no free space. The dashboard, "Slowed by" and `origami doctor` name the command.
- **`origami refresh` forgets the drive's stored speed**, so the next start measures the rewritten files instead of
  planning with a speed taken while the drive was slow.
- **The server log has one line per finished request**: how it ended, its time, prompt tokens and how many were
  restored, the time to the first word, tokens written and their speed. `/v1/status` forgets its request rows when
  the model is unloaded; the log keeps them.
- **`origami status` and `origami doctor` no longer call the Mac full while Origami's own model holds the memory.**
  With a model loaded they said "only 5.9 GB of memory is free… expect slow prefill": the plan they print for a start
  now counts the loaded model's memory as free again, as a restart would find it.
- **`origami status` lists each hot-copy size once.** A copy of about 40 GB printed "40 GB" twice in the coverage
  line.

## 3.1.6 (2026-11-22)

**Replies:** unchanged.

- **Automatic memory grows past the budget it learned.** Origami learns from this Mac's memory history how much its
  other apps leave it (the worst tenth of two weeks) and starts there. Until now that figure also capped every
  regrowth, so a Mac whose apps had since freed their memory kept Origami at its smallest cache until a Reset, a
  memory search or a `memory_limit`. The learned budget now sets only the start: once memory has stayed free for a
  minute (no pressure, no fresh swap, macOS's share and 1 GB still free after the step) the budget grows by up to
  2 GB a step, a minute apart, up to what Origami may use; a cut within ten minutes of a step doubles the next wait
  (up to four minutes; an hour of calm restores it). Cuts are recorded as before, so the learned start stays honest.
  `/v1/status` has `learned_start_bytes`, and `recovery_target_bytes` is now what the budget climbs to. "Slowed by",
  the dashboard and `origami status` say it grows by itself and which apps hold the memory.
- **The dashboard reloads itself after an upgrade.** A page left open across an upgrade kept the old page's code, so
  what the new version added (Slowed by, the saved prompts' rows) was not there until a manual reload. The page now
  reloads once when the server's version changes (not while settings are being edited).
- **The Memory line and the last request's line are in plain words.** They said, for instance, "Slow because: memory
  was cut by about 1.8 GB for this request's 13 s" and "14.9 GB of 22.6 GB · the measured limit — Chosen: 22.6 GB —
  7.5 tok/s on a repeat…". They now say how much memory Origami uses and may use, who decided that (you, a measurement
  Origami made on a date, or its own estimate), what happened ("macOS took back about 1.8 GB of Origami's memory during
  this reply, so more of the model had to be read from the drive") and what to do, if anything. The buttons and the
  legend under the memory bar use the same words; "Slowed by" and `origami status` too.
- **"Slowed by" is always on the Now tab**: when nothing slows Origami down it says so in one quiet line, instead of
  not being there.

## 3.1.5 (2026-11-22)

**Replies:** unchanged.

Three upgrades in three days showed what an upgrade cost: each emptied the saved prompts, so the next turn of a
50,000-token conversation was read again in nine minutes, on a model that had started with its smallest cache because
other apps held the memory, and nothing on the page said either.

- **Saved prompts survive upgrades.** They were keyed on the executable's hash. They are now keyed on a digest of the
  sources that can change the bits of a saved state (kernels, the forward passes, weight decoding, the state's format),
  so an upgrade of the dashboard, the command line, storage or memory code keeps reading the same folder. Trust is
  checked, not assumed: each folder keeps a canary (the logits of a short fixed probe on the real model), and a build
  that is new to the folder, or the same build after a macOS update, must reproduce it bit for bit before it restores
  anything; one that does not says so in the log and saves in a folder of its own. The probe runs at a load only when
  there are saved prompts to protect ("checking this build against the saved prompts' canary" on the loading line);
  a new folder gets its canary when the server has been idle for two minutes, and a request stops it. The first start
  of this version still begins empty, once: earlier folders have no canary to check against.
- **Slowed by.** The dashboard's Now tab, `origami status` and `slowed_by` in `/v1/status` and `/health` say what slows
  Origami down now and what to do about it: memory under its target (how much, why, and the three apps that hold the
  most), the model's drive reading slowly, the hot copy missing, building or short, saved prompts paused or a prompt
  read again (and why), heat and Low Power Mode, a drive gone or not allowed, a job running, requests waiting. It
  shows while a prompt is being read, too. The last request's "Slow because" line names prompts saved by another
  Origami build.
- **Old saved prompts are shown and removed from the dashboard.** The Models view lists, per model, the saved prompts
  in use and those no build can read any more (another arithmetic, a model file no model uses, a context left on
  disk) with size and age; the storage total says so above 1 GB; **Remove unusable…** deletes them with a model
  loaded, and pinned or named conversations go only when ticked. `origami cache` marks each folder in use, usable by
  this build or unusable with the reason; `origami cache prune` runs while a server is up and never touches a folder
  a server holds (`--all` still needs `origami stop`).
- **The permission messages name the program macOS asks about.** macOS stores the Removable Volumes permission for
  the program that started the process tree: `origami` itself as a launchd job, a launcher that starts it, or the
  terminal app. The messages now name that program. A small fixed launcher as the service's program keeps the
  permission across upgrades (docs/integration.md).
- The check script's crashing model stub ends with SIGUSR1 instead of SIGSEGV: no macOS crash dialog at each run.

## 3.1.4 (2026-11-22)

**Replies:** unchanged.

From the first report of a Mac Origami had not seen, a Mac Studio M4 Max with 128 GB
([issue #1](https://github.com/janji/origami/issues/1)): it runs, with every one of Qwen's experts in memory and about
30 tok/s once warm (the README has the numbers), and it showed three things:

- **No automatic hot copy where every expert stays in memory.** That Mac built a 57 GB copy that served 2% of its
  expert reads: each expert is read once after a start there, so a copy shortens only those first minutes. With the
  size automatic the copy is no longer built on such a Mac (state `not_needed`, "Not needed" on the dashboard, with the
  reason); one already built is not read and the Models tab deletes it; `hot_copy <size>` still builds one. New check:
  `hot_copy_not_needed_when_resident`.
- **`origami tune --memory` no longer chooses between limits that hold the same experts.** There the three limits
  tried were 1 GB apart, all held the full 67.9 GB cache, and the highest was chosen on one trial's speed each (31.6,
  29.6 and 31.2 tok/s). Among kept limits with the same expert cache the lowest is now chosen, and the result says
  that the higher ones add nothing. The search also stops there: once two limits are kept with the same cache, the
  higher ones are not loaded ("not tried: the lower limits hold every expert in memory").
- `origami report` and `/v1/status` say `null` for a learned-memory ceiling that is not set, instead of the largest
  64-bit number.
- The README says what to do when `swift build` stops with "Could not initialize build system" (reported with the
  Command Line Tools 27.2): `swift build -c release --build-system native`.

## 3.1.3 (2026-11-21)

**Replies:** unchanged.

- **Qwen: the next turn of a conversation no longer waits for the last reply's saved prompts to be written.** A
  request that arrived within seconds of the previous reply (an agent's next step, a regenerated reply, a repeated
  prompt) waited for up to three prompt-cache images to reach the drive: 1.2 to 4.0 s before its first token on an
  M2 Pro with the data folder on an external drive. A request that continues the conversation from memory now puts
  those saves off until it has answered; any other request waits as before. Measured on the 4-bit model, old and new
  build in turn: a repeated 1K or 8K prompt's first token after 0.15 s, against 1.5 to 9.8 s. New check:
  `prompt_cache_saves_deferred`.

## 3.1.2 (2026-11-20)

**Replies:** unchanged.

- **Qwen with GGUF experts gets a hot copy**: a low-bit variant (`origami model add <experts.gguf> --base <model>`) and
  a converted low-bit GGUF had none. It is built and kept while serving like the 4-bit model's, in its own folder of
  `hot_copy_dir` (else the data folder's store), with the same settings (`hot_copy`, `hot_copy_more`, `hot_copy_keep`)
  and the same dashboard control. A record in the copy is its layer's own size, so a file that mixes types per layer
  takes no padding there. It is built only on another drive than the GGUF's. Packs, further copies and MTP still do
  not apply. On a real IQ3_S experts file the reply was the same with and without the copy; its speed is not measured
  yet. New check: `gguf_experts_hot_copy_matches_gguf`.

## 3.1.1 (2026-11-20)

**Replies:** unchanged.

The first release run on a second Mac: an M1 MacBook Air with 16 GB on macOS 27, Qwen on an exFAT portable SSD, built
there with the macOS 27 tools. It fixes what that Mac showed.

- **A build made with Swift 6.4 (the macOS 27 tools) crashed on the first request.** A copy closure passed through a
  rethrowing helper was compiled to a tail call that left a buffer's address in Swift's error register, and the caller
  took it for a thrown error. That copy now goes through the non-inlined helper its neighbours already used, and a new
  check, `Tests/error-register-check.py`, reads a built binary for this fault (CI runs it on every build).
- The hot copy builds on exFAT and other drives that are not APFS: after its first gigabyte the build took such a
  drive for full ("under 10 GB free") and stopped.
- **A data folder on a drive without file ownership (exFAT, FAT):** saved prompts now default to this Mac's own data
  folder. On such a drive they were off, and a follow-up read its whole conversation again. `origami setup` says where
  they go; `origami doctor` says so when `context_dir` itself is on such a drive.
- When the model's process dies under a request, the client gets a 502 with the reason instead of an empty reply, and
  the log names the signal. The next request starts the model again.
- `origami doctor`, `origami status` and the dashboard advise `origami refresh` only once a terabyte has been read from
  the files (or a slowdown is on record for them); before that, slow reading in a first hour is reported without
  blaming the drive.
- The scan for another process holding a hot copy open is bounded at two seconds (no answer counts as open): it could
  wait for minutes while any process was blocked on a slow drive.
- Downloads: the rate shown after a resume no longer counts what was already on disk, and a drive that writes under
  60 MB/s (a USB 2 cable or hub) is named before the download starts.
- Checks: the command-line, dashboard and ingress checks pass on a 16 GB Mac, with the macOS firewall on and without
  node (those parts are skipped and say so); the hedge check that staged more records than its arena holds no longer
  depends on the Mac's drive; the ingress checks run in CI. CI ran on GitHub for the first time: its virtual Macs have
  no GPU Origami accepts, so the four scripts that need one throughout are skipped there as steps.
- Removed: the conversion scripts of the research draft model that 3.1.0 deleted (`scripts/convert_dspark.py`,
  `scripts/dspark_codec.py` and their check), and with them the checks' need for numpy.
- Docs: the README has a list of what Origami does, pictures of the dashboard and its crane, the numbers measured
  on the M1 with 16 GB, what makes speed vary from one request to the next, and the clone address.

## 3.1.0 (2026-11-18, not published)

**Replies:** these changed; everything else is unchanged and exact.

- GLM and DeepSeek replies that ran out of tokens while thinking now close the think block before the limit and
  answer, as Qwen's do.
- A turn that ended with neither text nor a tool call (inside an unclosed think block, or after an empty tool-call
  block) used to return empty content; it now answers with its reasoning. A reply cut by `max_tokens` is unchanged.
- Requests with `tool_choice` `required` or a named tool get a different prompt: the instruction now ends the last
  user message instead of the system prompt, a named choice keeps every tool listed, and the reply is made to open a
  tool call.

### Correctness
- GLM and DeepSeek: an exact request could reuse state computed in a fast mode (since at least 2.4.3). A fast turn
  that continued an earlier fast turn saved its prompt over that fast reply, and a later exact request restored it,
  in the same server or after a restart. Only exact state is saved now; `keep` on a fast turn keeps nothing, and the
  log says why.
- Qwen: with `allow_fast` off, an exact request could reuse state computed in a fast mode (since at least 2.4.3),
  from a saved prompt made while `allow_fast` was on. Every exact request now skips such state.
- GLM and DeepSeek: saved prompts made with `ORIGAMI_FAMILY_GROUPED_DECODE=0` are kept apart from the default
  path's, since no check shows the two give the same bits.
- GLM and DeepSeek: a follow-up continued live is saved even when its prompt was saved before, so a restart gives the
  same reply in exact mode. DeepSeek's saved prompt end after a cancel and reset equals a cold run's.
- JSON mode: a strict schema accepted three kinds of answer it forbids (a value of the wrong type from an `enum`
  beside `type`, a declared key spelled with an escape, a property set to `false` when extra keys were allowed). Now
  `type` narrows an `enum`, a key cannot use an escape, and a forbidden property is never taken; an `enum` with no
  value of its `type`, or beside another constraining keyword, is a 400 that names it.

### Speed

Measured against 3.0.1 on 2026-11-16 on the development Mac (M2 Pro, 32 GB, models on an external Thunderbolt NVMe
drive, freshly rewritten; exact mode; memory limits 24 GB for Qwen, 22.5 GB for GLM and DeepSeek; single runs), with
the same replies. Time the client waited for the first content:

| Prompt | GLM | DeepSeek | Qwen |
|---|---|---|---|
| 2,471 tokens | 88.6 → 46.0 s | 126.2 → 70.6 s | 34.7 → 37.7 s (33.9–37.7 over the morning's runs) |
| 7,280 tokens | 261.0 → 123.6 s | 222.5 → 95.9 s | not comparable |

Writing: GLM 1.19 → 1.37 tok/s, DeepSeek 1.52 → 1.82. Qwen's 3.1 run built an 8 GB hot copy during the run (3.0.1's
had none), so its writing and long-prompt figures are left out. Current figures: the README's "What to expect".

- GLM and DeepSeek read each layer's experts once per long prompt: the prompt borrows working memory from the expert
  cache, and DeepSeek runs its feed-only and full slices in one pass. A 7,700-token prompt reads 180 GB instead of
  356 GB on GLM, 266 GB instead of 402 GB on DeepSeek.
- GLM and DeepSeek prompts read ahead under memory pressure too (a limit close to the Mac's memory used to switch it
  off for the whole prompt), and keep reading into the slots the cache has after a cut; only a new slab waits.
  Read-ahead starts by Qwen's rule (GLM from 246 rows, DeepSeek from 439, not 1,024).
- GLM and DeepSeek prompt reading uses 14–19% less GPU time: expert runs are grouped per GPU dispatch and the
  attention-value kernel reads its inputs once per thread group.
- GLM and DeepSeek read the next layer's likely experts early whenever the read can start before the next layer's
  router. DeepSeek decodes about 12% faster than 3.0.1; on GLM the guess is now on by default (a third fewer demand
  misses, about 12% less decode time).
- GLM and DeepSeek keep the GPU at speed through decode (`gpu_keepalive` auto: on except in Low Power Mode): GPU time
  per token falls by a third, and DeepSeek decodes 6% faster.
- GLM and DeepSeek: with a hot copy attached, a decode miss costs a third of the CPU time (46 → 15 µs on a 600-slot
  pool).
- Qwen reads 12% fewer bytes per token from the model drive: a next-layer guess is read early only when it clears a
  0.1 margin.
- Qwen prompts: the read-ahead that overlaps expert reads with the GPU starts at 351 rows instead of 1,024; after a
  memory cut it keeps reading ahead inside the smaller cache and pauses only while pressure is live (2–8 s).
- Qwen prompts: the expert cache gives back only what the prompt's own new rows need (in 256-token steps), not the
  room of an 8,192-token prompt, so a 600-token turn keeps most of the decode cache. The 4,416-expert limit measured
  on one Mac is gone.
- Qwen prompt reading runs the grouped expert gate, up and SiLU product as one GPU dispatch (a 2–4% faster expert
  step).
- Greedy sampling picks the token directly (about 0.15 ms less per reply token on Qwen).
- GLM and DeepSeek requests count, per drive, how long it was busy or idle while the model waited, the guessed reads
  and their timing (`decode.*`, `family_overlap`).

### Memory

- **Automatic memory uses the measured limit.** With no `memory_limit`, a model starts at the limit
  `origami tune --memory` measured for it on this Mac and never goes above it, until the measurement goes stale
  (another Mac, model or context; cuts on three different days; or 90 days). One line in the log, `origami status`
  and the dashboard says which rule is in force.
- **New: `origami tune --memory`** reloads the model at a few limits and suggests the highest one macOS kept without
  cutting or swapping (speed overrules it only when a limit is over 15% slower on both measures, after a retry). It
  never changes the setting. About 4 minutes for Qwen, 6 for GLM, 10 for DeepSeek. Finished trials are kept, so a run
  stopped by a request, Cancel or the time limit continues within a day. When even the lowest limit is cut, it goes
  on downwards (at most three more) and names the other processes holding memory.
- **New, opt-in: `memory_auto_measure`.** With no limit set, an idle server (30 minutes without a request, on power,
  at most once a day per model and context) measures the limit itself. A request ends the trial before it is
  admitted and is answered at your saved limit. The status says why it has not run and since when.
- **An explicit `memory_limit` is a ceiling.** After a cut Origami holds the level that held, then climbs back by half
  the gap to the limit (at least 1 GB) every 40 s while memory is free (14.7 → 24 GB in 200 s instead of 360 s). A
  model always starts at its limit; a limit cut on three different days gets a suggestion of the level it kept.
- A cut for a swap increase follows its size: the budget drops by the swap plus 1 GB (0.35 GB swapped at 24 GB now
  costs 1.35 GB, not 9.3 GB).
- Memory cuts are kept per model and context, so one model's cuts no longer affect another's measured limit.
- A cut shows in automatic mode too: `/v1/status` `temporarily_reduced` and `last_cut`, and the dashboard's "held to
  18.0 GB for now (…, 5 min ago)".
- The least memory limit `/v1/status` reports (`memory_learned.minimum_bytes`) is now one the model really starts at;
  a limit too small says what is short and the smallest limit that works.
- A Mac too small for the model (8 GB, or 32K on 16 GB for Qwen) says "this model does not fit this Mac at this
  context", with the most this Mac allows and what would fit, instead of advising a higher `memory_limit`. The
  out-of-memory hint names this Mac's largest limit.
- `origami status` and the idle measurement use the measured limit the running model uses, also after a move or
  refresh.

### Hot copy and drives

- **The hot copy follows usage in place** (all three models): between requests it swaps its least-used experts for
  clearly more-used ones, at most 1 GB read from the model drive per hour, with no second copy and no free space
  needed. Usage counts halve once they cover 80,000 tokens, so the copy follows a workload that changed.
- **Qwen's hot copy is built while serving**, as GLM's and DeepSeek's are: from the first reply, attached without a
  reload, with the same format, checks and `origami verify`. `origami setup` no longer builds it.
- **The automatic size grows while it pays** (each further tenth of the experts must add 2% of uses), past 40 GB, up
  to the drive's free space less 20 GB. A size you set is never changed. GLM's and DeepSeek's first copy leaves 20 GB
  free, not 30 GB.
- **A working copy is never deleted or shrunk because free space dips**; falling space only stops it growing. A new
  size is written beside the copy in use and attached once complete; a lower size with no room beside it shrinks the
  copy in place.
- **Hot copies on several drives** (`hot_copy_more`, all three models): the fastest drive holds the most-used experts,
  the next drive the next ones, spare room the most-used again; each read goes to the drive expected to finish first.
  A drive unplugged mid-request fails nothing.
- **Several models on one drive:** the loaded model's copy grows by taking the least-used experts of idle models'
  copies on that drive (each keeps what covers half its uses), and they grow back when their model loads. The new
  per-model `hot_copy_keep` keeps a copy whole.
- **One disk budget per drive:** a saved-prompt save short of room makes the hot copy on that drive give back just the
  least-used experts it lacks (at most twice the shortfall) instead of the save being skipped.
- Drive speeds are measured on each Mac (at first start, `setup` and `tune`, about 3 s a drive), not taken from the
  development Mac; a drive off by 3x for 10 minutes, or moved to another port, is measured again, and a new copy
  place when it is added. GLM and
  DeepSeek plan copies on several drives at the sum of their speeds. The old `calibration.json` is no longer read.
- A drive avoided after it slowed is judged on its live speed again within seconds.
- GLM and DeepSeek demand reads of a record the hot copy holds are hedged to the other drive when the read fails or
  has waited 50 ms and the other drive is expected to be faster. A hot copy that fails a read is skipped for 30 s.
- A hot-copy record that fails its checksum is read from the model's drive and rewritten after the next reply
  (`repaired_records`).
- A hot copy build that failed is planned again five minutes later; each detach, re-attach and failure is logged.
- **Origami counts what it reads from each drive** since the files were last written, and how much was slow; the
  dashboard, `origami doctor` and `/v1/status` (`since_rewrite`) show it and warn ahead of the next slowdown. A
  sustained slowdown keeps counting as slow.
- **New: `origami refresh`** rewrites a model's files in place, checked, when its drive reads them far below its own
  speed, and keeps its hot copy, counts and GLM/DeepSeek saved prompts (Qwen's are deleted). It checks it can write
  every file first, and refuses to rerun after a file read back differently.
- When the model's own drive goes away, the dashboard and `origami status` say **Drive gone** (`degraded` in
  `/health` and `/v1/status`, "reconnect it, then Reload"); the dashboard offers Reload once it is back.
- Opt-in experiment `ORIGAMI_SPLIT_READS=1`: a lone expert miss that two idle drives hold is read in parts from both
  (1.09 → 0.82 ms for a 2.76 MB record). Off by default: on one fast drive it gained nothing (9.72 against 9.75
  tok/s).
- The model's drive dropping off and coming back no longer needs a Reload (all three models): while it is gone
  requests fail at once with `drive_stalled` (instead of each waiting up to a minute) and the status says `degraded`;
  once it is back and its files are the same (size, modification time, inode, 64 KiB of content), the open files are
  replaced in place within about 5 s and requests answer again with nothing reloaded. A different file at the same
  path is refused and named.

### Saved prompts

- A start or a save short of disk no longer removes another model's saved prompts. Only this model's other builds go,
  after 14 days unused or when disk runs short, and never a folder holding a kept session or a saved system prompt.
- Qwen's saved prompts of a model file no model has any more are removed after 14 days unused, and listed on their
  own.
- `origami cache prune` covers GLM and DeepSeek folders and a context left on disk, runs while a server is stopped,
  lists what it removes with sizes, and keeps a build with pinned or named conversations unless `--yes`.
- GLM and DeepSeek: `origami stop`, an unload and a model switch now save the conversation in memory, so the next
  start does not read its last turn again.
- GLM and DeepSeek: alternating conversations no longer crowd each other's saves out. When no slot is free, a
  conversation's own earlier save is the first to go; while one is free both stay.
- A second `origami serve` on the same data folder no longer overwrites the first one's usage counts.
- A data folder that is not private (saves off) no longer gets the system prompt's token IDs.
- Saved prompts are off when the data folder (`context_dir`) is on an exFAT or FAT drive: such a drive ignores
  ownership, so every user of the Mac can read the saved conversations, although its folders show as private. The
  start-up line says so and how to move it. On an external APFS or Mac OS Extended drive mounted with ownership
  ignored (macOS's default) prompts are saved as before, and the start says once who can read them.

### Models and storage

- **New, opt-in: published low-bit experts.** `origami model add <experts.gguf> --base <model>` registers a variant
  that reads its routed experts from a published 2- to 3-bit GGUF and the rest from your exact model, after checking
  both are the same checkpoint. Replies differ, and status, the dashboard and the request log say so. Measured: Qwen
  with ISTA's GSQ-RCO Q2_0 experts, 12 of 14 checkable tasks (exact: 12), 91% next-token agreement; GLM with the
  Strata Q2_K/Q3_K experts, 12 of 14 (exact: 10), 92%. Speeds: the README. DeepSeek is verified on synthetic models
  only.
- **Moving keeps what is keyed on a model:** **Move…** and **Locate…** in the dashboard, and the new
  `origami model move <name> <folder>`, carry its hot copy, counts, tuning and GLM/DeepSeek saved prompts.
  `origami move list` and `origami move recover` finish or undo a move a stop interrupted. A move counts as done only
  once every part is in place, and a move across drives flushes the copy before deleting the original.
  A failed or cancelled move leaves nothing behind; one whose model cannot be read when it ends keeps its journal,
  and the copy waits as "belongs to <model> before its move" until `origami move recover`. **Locate…** accepts a
  moved Qwen model.
- **Move…** and **Delete…** on a hot copy in a further copy place change that place; deleting a copy in a folder no
  longer used changes no setting.
- **New: `origami relink`** for a drive that was renamed or mounted under another name: Origami notes each drive's
  volume UUID; `doctor`, `model list` and the dashboard name the folders found there, and `relink` uses them once
  confirmed.
- Moves onto exFAT work (exFAT refuses an exclusive rename).
- Unfinished conversions (`*.partial`) are listed with their size; Ctrl-C deletes a GLM conversion's partial (it
  cannot resume) and keeps a Qwen one to resume.
- `model add owner/repo` and `setup --model owner/repo` refuse a repo of GGUF files before downloading, and
  `model add` checks room for the download and its conversion first.
- `setup` checks the Mac before any download: it refuses under 16 GB and warns under 24 GB.
- `model add` of a model already added under that name keeps its settings; another file under the name needs
  `--name`. `setup --model x.gguf` makes that model the default only once its setup succeeded.
- `model list` and `setup` say "drive … not connected" for a model on an unplugged drive; a GGUF shorter than its
  header says "the download is incomplete".
- A relative `owner/repo` that is also a folder here is not downloaded (both readings are printed); a mistyped
  `.gguf` path gets a GGUF message.
- A low-bit variant starts with a copy of its base's usage counts; `refresh` carries them and rewrites its experts
  file; `status`, `doctor` and `model list` show the experts file, its drive and size.
- Download resume keeps a file only when the last download recorded it at this revision and size.
- `origami uninstall` also removes the copies in every copy place and in folders used before, and names what it
  leaves.
- `origami store remove` is refused while a server runs.
- A move across drives (or of a folder with links) deleted the original even when one of its files was written during
  the copy; such a move now fails, keeps the original, removes the copy and names the file, and a file written between
  the copy and the deletion is kept.

### Settings and tuning

- New settings: `start_on_request` (a request after `origami stop` starts the model), `idle_unload_minutes` (unload
  after that long idle), `memory_auto_measure`, `hot_copy_more`, `hot_copy_keep` and `trusted_proxy`.
- The quality knobs (`experts_per_token`, `tail_skip`, `tail_skip_misses_only`, `late_miss`, `confident_above`) are
  kept per model.
- `origami config set` says when a change applies (now, at the next load, or when `serve` starts again), whether it
  was saved for one model, and when an option or variable overrides it. It no longer prints `api_key`.
- `config unset` works when config.json holds a refused value; errors name the file; `config` and `doctor` name keys
  no setting reads.
- `config set data_dir` refuses while the old folder holds models.json, unless `--yes`.
- Writers of `config.json`, `models.json` and `tuning.json` in other processes no longer lose each other's changes.
- `origami tune` sizes its time limit from its first measurement (up to 30 minutes; your `--minutes` is kept), keeps
  every finished comparison so an interrupted run continues, records "the defaults are fastest" as a result, and says
  at every ending what was measured, what was kept and what to do next.
- `origami tune` refuses a setting option (it would only mislabel the result) and bad `--review`, `--tradeoffs` or
  `--minutes` values. A faster Qwen prompt group says before Apply that it sets saved prompts aside.

### Dashboard

- **Redesigned** in four tabs (Now, Setup, Models, Connect), state and next action first, one name per state; light
  and dark, phone width, no network requests.
- Now says why the last request was slow, with its prompt read, GPU time and waits per drive (`origami status` gives
  the same line).
- `origami status` with a server running adds what runs now: model, queue, memory against its target, cuts, where
  experts were read from and the last prompt restore.
- The hot copy control: a size slider over a popularity graph, in GB or % of experts; every drive with its speed and
  free space; every model's copy on a shared drive with **Keep when idle**; the swap backlog. Drives and files shows
  each drive's disk budget.
- The memory line: the limit in force, cuts, **Find the fastest** and **Measure when idle**, in the same decimal GB as
  `memory_limit`.
- "Reload required" covers every setting a model reads once. A page open on old settings cannot overwrite newer ones
  (Keep mine / Take theirs); saved settings that differ from the running model show **Reload to apply** and
  **Discard the saved change**; only the settings you moved are saved; every disabled button says why.
- Loading shows the seconds since start and the model's last log line; a failed start offers Try again.
- Delete on a model removes only its own files; deleting a downloaded model says it would have to be downloaded
  again; Delete, Move and Locate wait for a model that is starting; deleting or unlisting a low-bit variant never
  touches its base.

### Serving and clients

- New: `POST /v1/messages/count_tokens` (Anthropic's token count).
- New: JSON mode (`response_format` `json_object` or `json_schema`, Responses `text.format`, Ollama `format`) on every
  model; unsupported schema keywords are a 400 that names them.
- New: `frequency_penalty` on all three models; Ollama's `options` carry it and `presence_penalty`.
- New: the request field `origami_time_limit`, counted from the request's arrival.
- Each model lists its distinct reasoning levels once in `/v1/models` and `/health`; every name is still accepted.
  `xhigh` on DeepSeek is now `max`. The dashboard's Thinking dial offers the running model's levels.
- Responses `reasoning` input items reach the model; a Responses `custom` tool is a 400 naming it; an Anthropic
  `tool_result`'s images reach a model that reads images; a stop-string hit is `stop_sequence` on the Anthropic wire.
- A reply that answers with its reasoning because the turn had no answer says so in usage
  (`completion_tokens_details.empty_answer`) and the request log.
- A tool choice the model does not meet is a 422 `tool_choice_unmet` naming the tool, not a 500 after the whole reply.
- A model name selects a quality level only as the model's own id (or `origami`) plus `-<level>`.
- With `list_models` on, an unlisted model name is a 404 `model_not_found`, and requests for the loaded model that
  wait together go first (up to four; none once another model's request has waited 15 minutes).
- A request for a model that cannot start no longer stops the model that serves; a failed switch brings the previous
  model back.
- A streamed request that waits on a switch, a load or the queue gets its headers and a keepalive every 10 s.
- A streamed request whose client shuts its sending side gets its whole reply. A non-streamed one is still treated as
  gone: use streaming.
- A prompt that leaves less room than the reply asks for (at most 512 tokens) is refused as "prompt is too long".
- A streamed tool call is sent once its block is read whole.
- A client that sends a reply's thinking back under both `reasoning` and `reasoning_content` is no longer refused.
- A reply the client closed right after receiving it is no longer recorded as cancelled.
- New in `/v1/status`: `disk_budget` per drive, the hot copy's `popularity` and each drive's `room_bytes`,
  `split_reads`, and per request `prompt_restore` and the memory-pressure counters.
- `origami service install|remove` writes and loads the LaunchAgent (with the setting options given, such as
  `--port`), or stops and deletes it.
- Errors on `/v1/messages` (a stopped server, a busy queue, an unknown model, a wrong key) are in Anthropic's shape.
- Safe LAN mode: header and body deadlines, a minimum upload rate and per-device connection caps; 10 wrong keys a
  minute lock a device out for that minute; new `trusted_proxy` and a TLS proxy recipe; `doctor` warns when the key
  travels in clear.

### Reliability

- A GPU that stops answering no longer hangs the server: waits are bounded and a late finish retries the request.
- A model drive that stops answering fails the request with `drive_stalled` (503) after a minute, on all three
  models, also while Qwen reads a prompt's embedding rows.
- GLM prompts no longer fail after about 70 s when another app uses the GPU: command buffers stay under 25 ms (the
  longest was 97 ms), and Qwen's prompt buffers too.
- GLM and DeepSeek: a second long conversation is no longer refused with "Insufficient memory"; a memory refusal no
  longer blocks later requests; memory a cancelled prompt borrowed goes back at once; a cancelled prompt keeps the
  conversation at the last point read whole.
- A memory search that is stopped, cancelled or killed always ends with your saved limit in force.
- Unreadable `tuning.json`, `drive-reads.json` or `memory-history.json` files are set aside, never rewritten from
  empty.
- A request holding a number beyond a double's range, a tokenizer missing symbols, a GGUF with overlapping or repeated
  tensors, a corrupt GGUF length or a template `range()` of millions no longer crash or stall the server.
- GLM's `[gMASK]`, `<sop>` and argument tags typed into a message, and chat markers in a tool's name or schema, stay
  text.
- A client that stops reading a stream can no longer block the model.
- GLM and DeepSeek reads run on Qwen's shared scheduler and slot core; a guess a fetch waited for and the scheduler
  cancelled could be returned unread, and is now read by the fetch.
- `origami start` after a failed start starts the model again.
- An unwritable or full data folder gives one line naming the folder and the fix.
- Clearer messages for a missing model, a disconnected drive, a port in use, a running server and a too-small limit;
  `origami` alone shows the three steps to get running; `tune` and `bench` name the state of a server that is not
  ready; `doctor` and `status` show the same rows for GLM and DeepSeek as for Qwen, and name a Qwen hot copy in its
  store; the log says when a client cancels and when a hot-copy record is rejected or repaired.
- Checks: `engine-checks --fuzz`, Thread Sanitizer runs, `--no-gpu`, tiny synthetic GLM and DeepSeek models end to
  end, simulated 8, 16 and 24 GB Macs, and model-free profiles (`--bench-family-prefill`, `--bench-qwen`); CI runs
  them and fails when a build piped through `tee` fails. Building with an older Swift fails with a clear message (tools
  version 6.2). The `origami` binary no longer ships the engine's self-checks (1.5 MB smaller).
- A GPU step that never ended was taken for lost only at the deadline of an earlier, longer step when the watchdog was
  already asleep toward it (up to that step's bound late); it is now taken for lost at its own.

### Removed

- `expert_bits` (smaller experts Origami made itself): published low-bit experts do better on every count measured.
  A settings file that still sets it starts with the model's own experts and says so; `--expert-bits` stays only for
  converting GLM-5.3 safetensors.
- Qwen's offline hot-expert mirror built by `setup`: the hot copy is built while serving. A 3.0 mirror is removed when
  the new copy is first built.
- `ORIGAMI_FAMILY_INCREMENTAL_HOT_COPY`: following usage in place is the default.
- `ORIGAMI_STARTUP_PREPARE`: preparing Qwen's fixed layers at load is always on.
- `ORIGAMI_FAMILY_BUFFERED_SOURCE` and `ORIGAMI_FAMILY_BUFFERED_HOT`: GLM and DeepSeek always bypass the page cache.
- `ORIGAMI_FAMILY_SOURCE_READ_LANES` and the read-worker switches: reads are fixed at 64 per drive.
- `ORIGAMI_FAMILY_ASYNC_DEMAND`: every demand read is asynchronous.
- GLM and DeepSeek experiments a real-model screen did not keep (early and allocated-slot prefetch, arriving-first,
  buffered reads, the protected cache, compact shrink, admission variants, warm-after-restore, Engram overlap and
  memo, grouped prompt gate/up, turning adaptive prefetch off); their `origami_tune` fields are accepted and ignored.
- Qwen experiments a real-model screen did not keep (`ORIGAMI_QWEN_COMPACT_SHRINK`, the `expert_admission` variants,
  `qwen_arriving_first`), the batched sparse-attention path and the `slabOriginal` expert mode.
- Early guesses and the split by drive curves, tried during 3.1: 8% slower, and no change.
- Keeping layer 0's most-used Qwen experts resident, tried during 3.1: no gain, slightly slower decode.
- The research-only DeepSeek draft model (`ORIGAMI_TEST_DSPARK_PACK`); drafting stays parked.
- `ORIGAMI_QWEN_LONGEST_SAVED_PREFIX` and `ORIGAMI_FAMILY_LONGEST_SAVED_PREFIX` (off, unmeasured, not exact) and
  `ORIGAMI_FAMILY_ACTIVATION_OBSERVATIONS` (measured for a reuse rule that is closed).

### Docs

- A guide for new users ([docs/guide.md](docs/guide.md)), the entry point from the README.
- How to download GLM and DeepSeek, install with a symlink, keep downloads on another drive, run as a service, the
  free-space rules and model identity.
- The README lists each model's and each published file's license and what Origami derives from the weights (all
  kept on your Mac); its speed numbers were measured again on a healthy drive.

## 3.0.1

**Replies:** unchanged.

- **No false "loading".** A reload (Apply, a new hot copy, `/v1/reload`) waits for the reply being written; meanwhile
  the running model keeps answering `/health`, `/v1/status` and the dashboard, which shows "The model will reload after
  the current reply" instead of a loading screen.
- **A job's outcome stays** on the dashboard and in `/v1/jobs` (state, message, end time, last lines) until the next
  job or Dismiss, and the server log gets one line as each job ends.
- **A hot copy with no room fails and says why**: what it needs, what is kept free, what is free, and what old copies
  hold there. The model reloads after a hot-copy job only if the copy changed.
- **Copies made by Origami 2.x** are listed as "made by an earlier Origami version for <model>; safe to delete".
- **Paused conversation saves are visible** (log and dashboard, with the numbers), and a save that cannot fit no
  longer deletes the saved prompts first.

## 3.0.0 (unreleased)

Origami 3.0 is the first public release and a fresh starting point. It runs three mixture-of-experts models on
Apple Silicon Macs by keeping the always-used weights in memory and reading each token's experts from the SSD:
Qwen3.8-Flash-Next (the mature path), GLM-5.3-Flash and DeepSeek-V4.1-Flash (newer, text only). It starts from the
2.4.3 sources in a new repository; the 2.x history stays in [docs/changelog-2.x.md](docs/changelog-2.x.md).

**Replies:** the engine arithmetic is the same as 2.4.3, so replies in exact mode are unchanged, except: GLM and
DeepSeek replies that a cancelled read-ahead had made wrong; prompts that type chat control markers; thinking under a
small `max_tokens`; and images, whose vision step rounds slightly differently (largest difference 1.5e-5).

### Changed

- **Each model offers only the fast modes that help it.** Besides `exact`: Qwen offers `faster` and `fastest`, GLM
  offers `faster`, DeepSeek offers the new `dynamic-fastest` (fast skipping only on confident steps). A request for a
  mode the model does not offer runs its mildest fast mode and reports which one ran.
- **Many requests at once.** Up to 64 open requests wait in the queue (the fifth used to get a 503). Request-body
  memory is still sized for 4 (2 at 256K); when it is full the reply is a 503 "Request buffers are busy; retry in a
  moment".
- **Thinking under a small output cap.** Without a thinking budget, the room kept for the answer is at most half of
  `max_tokens`, so with `max_tokens` of 1024 or less thinking no longer closes at its first token.
- **A tool call the model wrote badly** becomes reply text with the normal finish reason, instead of failing the
  reply. A streaming client has already received the start of that call.
- **More requests accepted.** `strict` and unknown keys on a tool are ignored; `top_p: 0` means greedy; a
  `max_tokens` larger than the context allows is lowered to fit instead of refused. `response_format` types that need
  constrained decoding are still refused.
- **Saved prompts are safer.** Their index is flushed to disk on every write. An unreadable index is kept as
  `index.json.unreadable` and rebuilt from the saved slots (names and pins are lost) instead of deleting every saved
  prompt. A second server on the same prompt-cache folder saves no prompts and says so at start.
- **A new repository.** Origami 3.0 starts a fresh public history. Nothing from the old development history is
  needed to build, run or check it.
- **Sources organised by subsystem.** The engine lives in `Sources/OrigamiEngine/`, one folder per subsystem:
  `Core`, `Models`, `Formats`, `Memory`, `Streaming`, `Qwen`, `Family` (GLM and DeepSeek), `Conversation`,
  `Serving`, `Planning` and `SelfChecks`. The command-line tool stays in `Sources/origami/`.
- **One code style.** All Swift sources are formatted with `swift format`; the configuration is in `.swift-format`.
- **Documentation rewritten.** The README is a short quick start. The reference material moved to `docs/`:
  [settings](docs/settings.md), [models](docs/models.md), [integration](docs/integration.md),
  [dashboard](docs/dashboard.md), [troubleshooting](docs/troubleshooting.md) and every
  [`ORIGAMI_*` switch](docs/switches.md). [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) describe
  how to work on the code; [SECURITY.md](SECURITY.md) how to report a vulnerability.
- **Benchmark evidence folder removed.** The 2.x measurement reports were tied to one development Mac and are
  not part of this repository. Generic benchmark tools live in `Tools/bench/`.

### Fixed

- **Qwen: any image request stopped the server.** Apple's graph compiler turned the vision attention into a built-in
  kernel that fails under 512 patches; it is now written so that does not happen, with the same arithmetic.
- **GLM and DeepSeek: silently wrong experts.** A read-ahead that cancelled itself could leave a slot marked as
  loaded with another expert's bytes, which then served later requests too. It is now dropped like a failed read.
- **GLM and DeepSeek: the hot copy is checked.** Each record carries a CRC32, checked on its first read; a bad one
  is read from the model file instead (counted as `rejected_records`). The copy is flushed to disk before use. Copies
  made by 2.x are read unchecked until rebuilt.
- **GLM and DeepSeek: a model file with wrong expert shapes** is refused at load with the tensor's name, instead of
  reading neighbouring memory.
- **GLM and DeepSeek: cancelling in the middle of a token lost the conversation.** That token now finishes and the
  reply stops after it, so the next turn continues the conversation.
- **Chat control markers typed into messages** stay text in every model's format, including DeepSeek's fullwidth
  markers.
- **The front** gives up on a model that has not started after an hour (it stops it and answers a 503), and a
  number JSON cannot hold no longer stops it.
- **Qwen:** a model file with an out-of-range date is refused instead of crashing; a request joining an expert read
  that had just finished no longer fails with "discarded before publication".
- **Checks:** on a machine without a usable GPU, only checks that used the GPU are skipped (every failure was).
  CI lists skipped checks, fails on unexplained ones, and also runs the Python and standalone Swift checks.

### Known limits

- Only one Mac has run Origami so far: an M2 Pro with 32 GB on macOS 26. Other Apple Silicon Macs are expected to
  work but are untested. Please send `origami report` output from yours.
- GLM-5.3-Flash and DeepSeek-V4.1-Flash are slow on a 32 GB Mac (about half a token per second when read from an
  external drive) and read text only.
- No signed binary yet: build from source.
- The plan for what comes next, and the rules for working on it, are in [ROADMAP.md](ROADMAP.md).
