# Settings

Nothing needs configuring: Origami fits itself to the Mac it runs on. This page lists every setting, explains the
memory, context and drive trade-offs, and says where Origami keeps its files.

Measurements on this page come from one Mac: an M2 Pro with 32 GB of memory on macOS 26, mostly with
Qwen3.8-Flash-Next.

## Changing a setting

```sh
origami config                        # every setting, its value and where the value comes from
origami config get context
origami config set context 32k
origami config unset context          # back to the default
```

The dashboard's **Setup** tab changes the same settings, **Connect** the access ones and **Advanced** the rest ([dashboard.md](dashboard.md)).

`config set` says when a change applies to a running server: at once (`lan_key`, `models_dirs`, `hot_copy_keep`,
`update_check`), when `origami serve` starts again (`port`, `listen`, `data_dir`, `trusted_proxy`), or, for every other
setting, when the model next loads (the dashboard's Reload, or `origami stop` then `origami start`;
the dashboard says "reload required" for each of them). It also says when the value was saved for one model, and
when an option or variable, here or the one the running server was started with, overrides it.

Most settings can also be given as a flag (not `api_key`, `lan_key`, `trusted_proxy`, the sampling settings,
`start_on_request`, `idle_unload_minutes`, `hot_copy_keep`, `update_check` or `stopped`), and every one as an environment variable:

- as a flag: `--context 32k`, `--context-dir …` (underscores become dashes);
- as an environment variable: `ORIGAMI_` plus the name in capitals, such as `ORIGAMI_CONTEXT=32k`. See [switches.md](switches.md).

A flag wins over a variable, a variable over the settings file. The settings file is
`~/Library/Application Support/Origami/config.json`; `--config <file>` or `ORIGAMI_CONFIG` names another, which is
how two llama-swap entries keep separate settings. A flag or variable that sets something keeps its dashboard
control disabled.

Some settings are kept per model when the model has a name (`origami model add … --name`): `context`, `quality`,
`reasoning_effort`, `memory_limit`, `hot_copy`, `hot_copy_dir`, `hot_copy_more`, `hot_copy_keep`, the five quality knobs, the sampling settings and `reasoning_override`. A named
model's own value beats the settings file; a flag or variable beats both.

`origami <command> --help` shows a command's options without running it. Exit status: 0 success, 1 failure,
2 usage error. Without a terminal (launchd, llama-swap), Origami never asks questions: commands that would ask fail
unless `--yes` is given.

## All settings

### Model and files

| Setting | Default | What it does |
|---|---|---|
| `model` | found automatically | model folder, GGUF, Hugging Face repo id, or a name from `origami model list` |
| `data_dir` | `~/Library/Application Support/Origami` | settings, usage counts, hot copy, saved prompts and downloads |
| `context_dir` | `<data_dir>/prompt-cache`; this Mac's own data folder when `data_dir` is on an exFAT or FAT drive | where a context kept on disk and the saved prompts go; the fastest drive with room is best |
| `hot_copy` | automatic | copy of the most-used experts, the same for every model, as a size (`20GB`) or `off`; presets `save-space` (off), `balanced` (automatic), `fastest` (as large as the drive allows). Automatic starts at half the model's expert bytes, between 20 and 40 GB, and, once replies are counted, grows while it still pays: each further tenth of the model's expert bytes must add at least 2% of the expert uses counted. It never leaves less than `hot_copy_free` free on the copy's drive and never exceeds the model's experts; a copy already built never shrinks because the counts change or free space dips (falling space only stops it growing); it follows usage by swapping experts in place. On a Mac that keeps every expert in memory once it is read (Qwen from 128 GB) the automatic copy is not built: each expert is read once after a start, so a copy would only shorten those first minutes; a size you set is still built. A size you lower by 10% (at least 1 GB) is written beside the copy in use and attached once complete. A lower size with no room for a compact copy beside the current one shrinks that copy in place (its least-used experts are given back to the drive); `off` only stops using the copy and keeps its files. The dashboard's Models tab (Where experts are read from › Change…) shows what each size would cover and why the automatic size is what it is |
| `hot_copy_dir` | automatic | folder for that copy, for every model; automatic is the data folder. No copy is kept on the model's own drive |
| `hot_copy_more` | none | more places for the hot copy, one per drive: `folder=size` pairs, comma-separated, such as `/Volumes/Fast/Origami/hot-copy=200GB` (a size as `hot_copy` takes it; `auto` when none), or `off`. Stored as a JSON list with each size in bytes. All places share one ranking: the fastest measured drive holds the most-used experts, the next drive the following ones, no expert twice until a place has room left after every expert no faster place holds, which then holds the most-used again (dropped first when its size shrinks). Each keeps `hot_copy_free` of its drive free; a second place on one drive is refused. A place whose drive is not connected, not permitted or full is skipped with its reason and used again when it is back. Adding, removing or moving a place applies when the model restarts; a size at once. `origami config set hot_copy_more … --yes` (or `unset … --yes`) also deletes the copy in each place it drops; without `--yes` the copy is kept |
| `hot_copy_free` | automatic | space every hot copy (and each `hot_copy_more` place) leaves free on its drive, as a size (`20GB`). Automatic is 5% of the drive, at least 5 GB and at most 20 GB: 20 GB on a drive of 400 GB or more, 5 GB on one of 100 GB or less. A copy that would leave less stops growing; one already larger is not cut for it |
| `hot_copy_keep` | false | with a `hot_copy` size set, this model's copy keeps that size while another model is loaded. Off, the hot copies of models not loaded share their drive with the loaded model's: its copy grows to its size (or its automatic size) by taking their least-used experts, the model used longest ago first, each keeping at least the experts that cover half of its own uses; a copy another running server has open is never touched. The copy grows back when its model is loaded again. The dashboard's Change… has it as a checkbox |
| `idle_refresh` | `false` | while the server is idle, time the parts of the model's most-read files and rewrite in place those the drive reads slowly: after about 25 full readings of the files, or when serving notices slow reads, at most once a day ([troubleshooting.md](troubleshooting.md#rewriting-while-idle)); each rewrite uses the drive's write life |
| `models_dirs` | none | more folders the dashboard's model search looks in, comma-separated (the usual download places are always searched) |

### Memory and context

| Setting | Default | What it does |
|---|---|---|
| `context` | `8k` | context length in tokens, up to the model's own (262144 for Qwen3.8-Flash-Next, 1048576 for Qwen4-35B-A3B): `8k`, `32k`, `100000`, `256k`, `1024k`… Coding agents need `32k` or more |
| `memory_limit` | fitted to this Mac | Origami's total memory ceiling, such as `20GB` (see [Memory](#memory)) |
| `start_on_request` | `false` | after `origami stop` or an idle unload, a request starts the model instead of getting 503 `stopped` ([integration.md](integration.md#stop-and-start)) |
| `idle_unload_minutes` | off | unload the model after this many minutes without a request, as `origami stop` does (saved as stopped) |
| `expert_memory` | what `memory_limit` leaves | memory for cached experts, such as `12GB`; less leaves more to other apps and makes replies slower |
| `context_on_disk` | `auto` | for every model: context in files on the context drive (`true`), in memory (`false`), or on disk only when it does not fit in memory beside the model (`auto`). Files do not save memory while replies are made: their size comes out of the experts' share ([below](#context-what-stays-in-memory)) |
| `state_precision` | `f32` | Mistral 5 Nano and Flash: `f16` keeps the context's attention keys, values and indexer keys in half (llama.cpp's default cache type): half the memory a token (about 10 KB instead of 20 KB on Nano), so more is left for cached experts at long contexts, saved prompts about half the size, and the attention's key reads halved. Replies differ slightly from `f32`'s (the model's own). Kept per model; saves of the two never mix |
| `prompt_cache_entries` | 3 | saved prompts and conversations kept on disk above an 8K context, 3 to 8 (8K always keeps 8); the dashboard sets it under Settings › Fine tuning › Folders, applied at the next reload |
| `gpu_keepalive` | `auto` (on) | A tiny spin command keeps the GPU clocked up while a reply is made, also while GLM and DeepSeek wait for expert reads (auto leaves it off for those two in Low Power Mode). Replies are the same either way; if replies are unusually slow on your Mac, try `false` (another engine's keep-alive made decode about 19 times slower on a MacBook Air M5 and a Mac Studio M1 Max) |

### Replies

| Setting | Default | What it does |
|---|---|---|
| `quality` | `exact` | quality dial for requests that choose none: `exact`, `dynamic`, `fast`, on DeepSeek also `close`, or on Qwen `fastest` (see [models.md](models.md#quality-dial); `faster` is read as `fast`); setting it resets the five knobs |
| `experts_per_token`, `tail_skip`, `tail_skip_misses_only`, `late_miss`, `confident_above` | the level's | the quality dial's knobs (see [models.md](models.md#knobs)) |
| `allow_fast` | `true` | allow levels other than exact |
| `reasoning_effort` | `none` | thinking for requests that ask for none |
| `max_thinking_tokens` | none | close the think block after this many tokens when a request sets no budget |
| `reasoning_override` | `false` | use `reasoning_effort` and `max_thinking_tokens` even when an app asks for its own thinking |
| `sampling` | `recommended` | `recommended` (the model's own values) or `custom` (the five values below on top of them); kept per model |
| `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty` | the model's | custom sampling values |
| `sampling_override` | `false` | use these values even when an app sends its own |
| `prompt_reader` | `off` | a small Qwen3.5 GGUF (the 2B at Q4_K_M: 1.3 GB) that shortens the long texts of requests with `origami_shorten` before the model reads them, for every model (see [integration.md](integration.md#shorter-long-texts)); needs about 1.3 GB for a 16K-token text, borrowed from the expert cache while it reads (about 8 s on an M2 Pro) |

**Sampling.** A request that sends no `temperature`, `top_p`, `top_k`, `min_p` or `presence_penalty` gets the
model's recommendation: its `generation_config.json`, or its GGUF's `general.sampling.*`, else Qwen's
(temperature 0.7, top_p 0.8, presence_penalty 1.5 without thinking; 1.0 and 0.95 with thinking; 0.2 and 0.9 with
tools; top_k 20). Qwen's recommendation differs between thinking and not, so a single set from its files is the
thinking one. A request with thinking and tools uses the thinking values until a tool call opens and the tools values
from there, so the call's name and arguments are written precisely. `/v1/status` and `/v1/models` show the defaults per mode. A request's `top_p: 0` means greedy. There
is no repetition penalty, so `repetition_penalty` in a model's files is not read.

### Server and access

| Setting | Default | What it does |
|---|---|---|
| `port` | 11439 | HTTP port |
| `listen` | `local` | `local`: this Mac only (127.0.0.1); `lan`: also other devices on the network (see [integration.md](integration.md#other-devices-on-your-network)) |
| `api_key` | off | a key every request must carry, 16 to 256 characters (see [integration.md](integration.md#security)) |
| `lan_key` | made when `listen lan` is set | the key other devices send when no `api_key` is set; `off` lets every device in without one, also to change settings, stop Origami and start jobs (less safe). It travels in clear over plain HTTP: for TLS, see [integration.md](integration.md#tls) |
| `trusted_proxy` | `off` | `loopback`: a TLS proxy on this Mac forwards other devices' requests, and `X-Forwarded-For` from 127.0.0.1 names each client, which then needs `api_key` (see [integration.md](integration.md#tls)); `off`: that header is ignored |
| `list_models` | `false` | list every model and switch between them by name, instead of one model called `origami` |
| `commands` | `true` | answer `origami <verb>` chat messages |
| `status_messages` | `false` | show progress of long prompts as thinking lines in streamed replies |
| `request_log` | off | a folder for one JSON line per request (see [integration.md](integration.md#request-records)) |
| `request_texts` | `false` | with `request_log`: also keep each request's whole body, system prompt and tools, once by hash, so a reply can be replayed |
| `stopped` | `false` | set by `origami stop` and `origami start`: while true, the server keeps the dashboard up but loads no model |
| `update_check` | `true` | look on GitHub for a newer release when the server starts and then at most once a day, and say so on the dashboard and in `origami status` and `origami doctor` ([guide.md](guide.md#updating)). The request goes to GitHub's public releases API with no account and carries only Origami's version (as its User-Agent); a failed or offline check says nothing. Nothing installs by itself. `false` turns it off |

`HF_TOKEN` is used for gated Hugging Face downloads.

## Memory, context and drives: the trade-off

Three things share a Mac's memory and drives:

- the experts: which file they come from (the model's own, or published low-bit ones: a quality choice) and how many
  stay in memory (a speed choice);
- the context: how long, and how much of it stays in memory;
- the drives the model is read from.

The dashboard's **Setup** tab shows these as dials, with this Mac's memory answering each move, and keeps them with
**Save** (a draft) or **Save & reload** (loads them now).

| Setting | What it trades |
|---|---|
| `memory_limit` | Origami's memory against other apps'. |
| `expert_memory` | The experts' share of that memory. About a third of a reply's time waits for experts read from a drive, so less makes replies slower. |
| `context`, `context_dir` | Context length against speed and disk: above what this Mac keeps in memory, the context goes to a file in `context_dir`, so put that on the fastest drive with room. |
| `hot_copy` | Disk space for faster first reads of the most-used experts; `off` frees that space. |
| `quality` | Replies for decode speed (see [models.md](models.md#quality-dial)). |

### Memory

Origami sizes itself from the memory that is free when it starts, leaves room for your other apps, and gives memory
back when macOS runs short: it shrinks its expert cache instead of letting the Mac swap. Without `memory_limit` it follows
your other apps both ways: it starts with all the memory that is free but what macOS needs (about a tenth of the Mac's
memory, at least 2.4 GB, and 1 GB more when it grows), gives back what another app takes, and takes it again in one step about 10 seconds after that app frees it.
If memory it just took is asked back within two minutes, it stays at the lower level for five minutes before it tries again.
The model, its experts and the conversation (GLM, DeepSeek and Mistral 5) are wired, so macOS does not compress or swap them.
With a `memory_limit` it aims for that limit and climbs back to it more slowly after a cut.

Without `memory_limit`, a limit measured by `origami tune --memory`
([dashboard.md](dashboard.md#the-fastest-memory-limit)) for this model and context on this Mac is used
as the ceiling and start, until it goes stale: another memory size, or over 90 days old. A measured limit 2 GB or
more under what Origami would use by itself is only the start: Origami keeps that much against anything but real
memory pressure and takes more while memory stays free (other apps quit since the measurement), up to its automatic ceiling. When macOS takes memory back
under it, Origami starts and regrows to the level this Mac kept (half way between where the cut began and ended), and
tries higher again by itself, about 1 GB an hour. The startup log, `origami status` and the dashboard say which is in force ("memory: automatic, using the
measured 22.5 GB", "memory: automatic, starting at the measured 11.6 GB, more while memory stays free", "memory: your limit 24.0 GB (ceiling)", or "not measured: run `origami tune --memory`").

A request from an app that arrives during a measurement ends it before it is admitted: it waits for the measurement
reply under way, the model reloads at your saved limit, and only then is the request answered, so it is never served at a
test limit and no reload lands on it afterwards; the search then stops.

The `memory_auto_measure` setting of earlier versions (an idle server measured a limit by itself) was removed in 3.7.0:
automatic memory now follows what your other apps leave, and such a limit only held it to one level. A settings file that
still has it works; `origami config unset memory_auto_measure` removes it. A limit measured that way is ignored; your own
`origami tune --memory` result counts as before.

An explicit `memory_limit` is the ceiling for the process: model state, cached experts and temporary memory,
within the machine's and the GPU's ceilings. Origami starts there and uses what the Mac can keep.

- Real memory pressure, fresh swapping or going over the target lowers the cache allowance. After such a cut it grows
  back to the level that held, then by half the remaining gap (at least 1 GB) every 40 s while there is no pressure
  and free memory stays 2 GB above macOS's share, up to the limit, so another app's squeeze does not cap it for long.
  On a Mac that never has that much free it still climbs back: to half way between the limit and what the cut left
  once the squeeze is over, then about 1 GB an hour. A cut while the model has only just loaded (its memory for
  experts still empty) takes nothing and is forgotten.
  The next start begins at the limit again: earlier cuts never lower it.
- A limit cut on three different days or more in the last 14 days (one bad evening does not count, however many cuts;
  only cuts under this limit or a lower one) gets a suggestion, in `origami status`, `/v1/status` (`memory_learned.limit_advice`)
  and the dashboard: the most this Mac kept, and the exact `origami config set memory_limit` to use it (or `unset` to let
  Origami choose). Origami never changes the setting itself.
- The maximum is derived from this Mac's RAM, leaving at least 3 GiB or one eighth for macOS.
- The dashboard's memory setting saves the target and, when needed, raises macOS's GPU memory ceiling through
  an administrator prompt. That ceiling resets on reboot; the saved limit stays and the dashboard can restore it.
  `origami config` changes never ask for administrator access.
- A loaded model needs a reload to use a changed limit.

What memory buys, for Qwen's IQ3_S build, whose experts take about 50 GB. It is worked out from
the file's size, not measured:

| Memory | Experts in memory |
|---|---|
| 16 GB | expected to start, with few experts in memory: most of every token's experts come from the drive |
| 24 GB | expected to work; fewer experts in memory than at 32 GB |
| 32 GB | about a third of the experts at a short context, the rest read from the drive as tokens need them |
| 64 GB | nearly every expert at a short context |
| 96 GB or more | every expert stays in memory once read; no hot copy needed |

### Context: what stays in memory

`context` can be any length up to the model's own: 262,144 tokens for Qwen3.8-Flash-Next, 1,048,576 for a model that
declares it (Qwen4-35B-A3B). A longer setting is refused when the model loads, in words that name its limit, and a longer
request in the client's own wording. Origami
keeps the context's key/value cache in memory up to the size `origami setup`, `origami status` and the dashboard
show for this Mac: as much as fits beside the model, unless `context_on_disk` says otherwise. To fit, there must be room
for the model's always-loaded part, its smallest set of experts and the whole context twice, because a conversation that
grows copies its cache into a larger one. The rule is the same for every model.

A context that does not fit in memory is kept in a file on disk instead, and Origami says so when it starts.

A context in files is not free memory. While a reply is made the GPU holds the files' pages, so Origami plans the
experts' memory as if the context were in memory: for Qwen at 256K that is 6.8 GB less for experts. (Until 3.7.0.2 the
files were not counted, and replies dropped from about 10 tokens a second to under 1 whenever the experts had grown into
that memory.) Only a context too large to fit beside the model at all is left to macOS's paging: Origami says so when it
starts, and replies are slow. A context in memory takes only what the conversation has used so far.

Longer contexts write more slowly, and a context kept in a file is much slower than one in memory; reading a full
256K prompt takes over an hour. The page [What to expect](performance.md#what-to-expect) gives the measured speeds
at the default context.

About the file:

- It takes what the context would take in memory: for Qwen about 26 KB a token, so 3.4 GB at 128K and 6.8 GB at 256K, and
  as much again for each saved conversation (`origami doctor` and the dashboard show the figure for your model and context).
- Follow-ups reuse a read prompt in seconds.
- Each reply's saved conversation is up to 6.8 GB at 256K; it is written after the reply, only what changed since the last
  save. A message sent sooner waits for it.

### Saved prompts

Above 8K, Origami keeps three saved prompts and conversations on disk by default (`prompt_cache_entries` 3 to 8;
8K always keeps eight), plus twelve system prompts. Each takes up to 1.0 GB at 32K, 3.5 GB at 128K and 6.8 GB at 256K
for a full Qwen context (shorter prompts take less). So three take up to 2.9, 10.4 and 20.4 GB, and eight up to 7.8, 27.7
and 54.3 GB. Saves always leave 10 GB of the drive free, dropping the oldest entries first. `origami doctor` shows
the figure for your context.

Saved prompts are kept across an update when the new build computes the same bits: their folder is keyed on the
engine's arithmetic, not on its build, and a new build checks a short fixed probe against the folder's before it reads
a save (the log says how long it took, or that the bits differ and it starts its own folder). When an
update changes the arithmetic, its first load of the model runs the same probe against the earlier build's folder and
keeps the saves if the bits are equal; if they differ, or that folder has no canary yet, it starts empty. Changing the
context keeps them too, except to or from 8K.
`origami cache` lists saved prompts per build and `origami cache prune` removes other builds' ones. A start removes
saved prompts this build cannot read (another arithmetic, a canary that differed, or an earlier version that keyed them on its build) of the same
model once unused for 14 days, and a save short of disk removes them first; another model's saved prompts, and a folder holding a kept session or a saved system prompt, are never removed
automatically (a model file no model has any more: an earlier Origami version's identity, a replaced or rewritten model
file, goes with `origami cache prune`); the storage map and `origami cache` list those as
their own items, safe to delete. GLM's and DeepSeek's saved prompts are listed by the model, context and version each
folder was made for (`origami-epoch.json` in it, written at start); a folder of another build or of a model no longer
added is its own item, and `origami cache prune` removes it. Folders an earlier build made have no such file and stay with
the current ones.

One server owns a saved-prompt folder: a second server started on the same `context_dir` (same model, context and
build) saves and reuses no prompts, keeps no usage counts (only the first one writes them) and says so at start; give
each server its own `context_dir`. If the list of
saved prompts cannot be read (a crash while it was written), it is kept as `index.json.unreadable` and rebuilt from
the saved files, without their names and pins. If the drive refuses the read, saving is off until the next start and the
files stay as they are.

### Drives and stores

Origami reads a model's experts from the model's own drive and from hot copies of the most-used ones on other drives
(`hot_copy_dir`, and `hot_copy_more` for further drives), the same way for every model. Each drive's speed is measured,
and each read goes to the drive that will finish first.

- Origami builds and updates the copies itself, while no request runs. Each drive gets one copy.
- A drive that is unplugged is skipped: reads go to the other copies, and finally to the model files. Moving the model
  folder by hand (Finder, `mv`) changes the model's identity, so its copies, usage counts, tuning and saved prompts are
  no longer found; move it with the dashboard's **Move…**, or with the server quit `origami model move <name> <folder>`
  (or point Origami at it with **Locate…**), which carries them to the new identity. A move a stop interrupted is listed
  by `origami move list` and finished or undone by `origami move recover` (the dashboard's **Recover…**); if the model
  cannot be read when a move ends, its hot copy and counts wait, listed as "belongs to <model> before its move", until
  `origami move recover` carries them over.
- A drive renamed or mounted under another name (`/Volumes/SSD 1`): Origami notes each drive's volume UUID while it
  is there, and `origami doctor`, `origami model list` and the dashboard's **Models** tab then name the folders found on
  it at their new place. `origami relink` shows them and, once confirmed, uses them: models, hot copy places
  and `context_dir`, with what is keyed on each model carried over as a move does. Nothing is relinked without asking.
- A conversion stopped part way (`<name>.partial`) is listed with its size in the **Models** view. It cannot resume:
  Ctrl-C deletes it.
- Turning the hot copy off keeps its files; delete an unwanted copy in the dashboard's **Models** tab.
- Stores (`origami store`, `--store`, the `stores` setting) were removed in 3.7.0 with the packs of experts they held.
  A settings file that still has `stores`, or `speculation`, loads as before: the value is ignored and `origami config`
  says so. The old packs are never deleted on their own: the **Models** tab lists them as unused, and
  `origami uninstall` deletes them too.

On the tested Mac a second drive added little, because its internal SSD is fast and the hot copy holds the most-used
experts. It should help more on a Mac whose internal SSD is slower or fuller.

## Where Origami keeps its files

| What | Where |
|---|---|
| Settings | `~/Library/Application Support/Origami/config.json` (or `--config`, `ORIGAMI_CONFIG`) |
| Data folder: named models (`models.json`), usage counts, tuning results, downloads | `~/Library/Application Support/Origami` (`data_dir` moves it) |
| Downloads and conversions | `<data_dir>/models` (`origami model add … --to <folder>` writes elsewhere) |
| Saved prompts, and a context kept on disk | `<data_dir>/prompt-cache`, or `~/Library/Application Support/Origami/prompt-cache` when `data_dir` is on an exFAT or FAT drive (`context_dir` moves it) |
| Expert copies | `<data_dir>`, `hot_copy_dir` and the `hot_copy_more` folders |
| The last update check | `<data_dir>/update-check.json` |
| Logs | wherever the launcher sends the output of `origami serve`; the last 50 lines are in `/v1/status` |

Saved prompts need a folder only you can write. On an exFAT or FAT drive every user of the Mac can read and write
every file (the drive ignores ownership, though its folders show as yours and private), so saved prompts are off
there, and so on a folder that is not yours or that others can write; Origami then serves without saving prompts (a
follow-up reuses its conversation only while the model stays loaded, never after a restart) and says so when it
starts. So with `data_dir` on such a
drive, saved prompts default to this Mac's own data folder, and `origami setup` says where they go. There is no setting
to save them on such a drive anyway: if you set `context_dir` yourself, use a folder of yours on APFS or Mac OS
Extended (`origami doctor` says so when it is not). An external APFS or Mac OS Extended drive is mounted with "Ignore ownership on this volume" on by
default: prompts are saved there as before, and the start says once that every user of the Mac can read and change
them until that box is turned off in the drive's Get Info window.

**Drive formats.** APFS (also case-sensitive) and exFAT were checked on macOS 26 with a model moved there and back,
hot copies and the file features Origami uses; Qwen was downloaded to, served from and given a hot copy on an exFAT drive
on macOS 27. What differs on
exFAT: no sparse files (a saved prompt and a context kept on disk take their
full size at once), no clones (each save writes a whole image instead of the changed pages), and no freeing part of a
file (the hot copy gives no room back for saves there). Files with extended attributes get `._` companions. Origami
works on it; APFS is faster for saves. Mac OS Extended (HFS+) is not checked yet.

The dashboard's **Models** page shows every file Origami knows about and can move or delete them safely;
see [dashboard.md](dashboard.md#models). `origami uninstall` deletes Origami's hot copies, caches and settings,
never the model. The logs in `~/Library/Logs/Origami` go too, unless `data_dir` is set to another folder.

## Which settings change replies

In exact mode at temperature 0 a reply is deterministic. **BITWISE** means byte-for-byte the same replies;
**NUMERIC** means replies may differ slightly.

| Setting | Replies |
|---|---|
| `memory_limit`, `expert_memory`, `hot_copy` and its drives, `context_dir`, `port`, `status_messages`, `commands`, `gpu_keepalive`, `allow_fast` | **BITWISE**, as long as the context stays in memory or stays in a file. Above 32K, a memory change that moves the context between the two changes how prompts are read: **NUMERIC** |
| `context` | **NUMERIC** between tiers (8K, 32K, 64K, 128K, 256K): each tier reads prompts in its own layout |
| `context_on_disk` | **BITWISE**: the same bytes, kept in files |
| `state_precision f16` (Mistral 5 Nano and Flash) | **NUMERIC**: attention reads keys and values rounded to half |
| `quality` other than `exact`, `experts_per_token` below 10, `tail_skip`, `late_miss` `skip` or `substitute`, `confident_above` with other knobs | **NUMERIC**: fewer or different experts per token; with `late_miss`, replies can also differ between runs |
| `quality exact`, `experts_per_token all`, `tail_skip off`, `late_miss wait`, `confident_above` alone | **BITWISE** |
| `prompt_reader` with a request's `origami_shorten` | the model reads a shorter text: replies differ, and what was left out is not known to it. A request without the field is unchanged |
| Prompt cache reuse (a saved prompt, a chat's next turn) | **NUMERIC**: the restored part was computed in other steps than a cold run, which can round differently. Replies agree until a near tie (in a test, 1 of 6 next turns was identical to a cold run and the first token matched in all 6) |
| Tuned `family_prefill_slices`, mixed-format pool sizing | **BITWISE** in exact mode: the same arithmetic in the same order |
| `reasoning_effort`, `max_thinking_tokens`, `reasoning_override`, a request's thinking fields | change what is asked, so replies differ by design |
| `sampling`, `temperature`, `top_p`, `top_k`, `min_p` | **BITWISE** at a request's temperature 0 (greedy), unless `sampling_override` replaces it |
| `presence_penalty`, `sampling_override` | change the reply at temperature 0 too: the penalty applies before the greedy pick, and the override replaces the request's values |
