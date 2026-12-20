# Dashboard

`origami dashboard` opens the running server's dashboard in your browser (normally
`http://127.0.0.1:11439/dashboard`). It works on the Mac that runs Origami and, with `listen lan`, on other devices
that have the key (see [integration.md](integration.md#other-devices-on-your-network)). Paths always refer to the Mac
that runs Origami.

The page is dark only: a console whose left rail is the machine and whose right side holds the four tabs. The rail
shows, on every tab, the paper crane drawn in characters, the state plate under it, a line saying what is happening
now, the model menu with what the model runs as, **Stop and unload** or **Start**, and the four tabs. The crane is the
state: bright and breathing when Origami is ready, amber with a band of light crossing it while a reply is written, a
line climbing it while a model loads or unloads, dim when stopped and red after a failed start. On a phone the state
plate and Stop/Start stay pinned at the top and the tabs at the bottom; the crane and the model menu show on Now.

Nothing on the page moves when the pointer passes over it: a dial's explanation opens with its **?**, a Health
tile's with its own.

The state plate always shows the state, by one name used on every tab: **Ready** (a green square), **Loading**,
**Stopping**, **Stopped**, **Failed** (red), **Reload needed** (saved settings the running model does not use yet),
**Job running**, and **Drive gone** when the model drive stops answering (also in `origami status`; `degraded` in `/health`; it clears
by itself once the drive is back); **Working** while a reply is written. Notices stand in one place, at the top of the tab, in one style: a
failed start or a stopped model, a waiting reload or paused saves, saved settings that differ from the running model
(with **Reload to apply** and **Discard the saved change**), and a job's progress. The rail also has
**Stop and unload**, which gives the model's memory back while keeping the dashboard up; **Start** loads it again,
and after a failed start the same button is **Try again**.
Under the crane, the model's name and what it runs as: its context, and whether its replies are the model's
own (**Exact**) or **differ** (a fast quality level, or low-bit experts). The model's name is the menu that switches
models; with another one chosen, **Load model** stands under it. A reload asked for while a reply is being written
waits for it, and a banner says so; the same banner says when conversation saves are paused for lack of disk. A job
(adding, converting, tuning, moving) shows its progress and **Cancel** on every tab, then its outcome until dismissed.

With no model yet, Now shows the path in three steps (add a model, load it, connect an app), the step at hand lit and
the later ones dim with what they wait for, and offers what Origami found on this Mac, **Set up this Mac…**, the download Origami is made
for and your own file. **Set up this Mac…** shows the steps `origami setup` asks, from the same description
(`GET v1/setup`), each with this Mac's default chosen: the vetted builds of each model with their one-line trade-off
and **Another build**, the drives, the hot copy, saved prompts and request records, context, memory and quality.
**Set up** runs them as a job. Starting at login and the test request are left to `origami setup` in Terminal, since
the dashboard's server already runs.

## Tabs

- **Now.** What is happening, and the one next action when something is needed.
  - **Slowed by**, shown only while something slows Origami down now, also while a request runs: one line per
    condition, what and then the fix, the costliest first and settings advice last. Memory under 85% of what Origami may
    use (and 1 GB or more under the level it climbs back to) says why (cut by macOS, started at the budget learned from this Mac's memory use, or started small), names the three
    apps that hold the most and that it grows back by itself as memory frees;
    just after Qwen loads, that it is warming up and that the first reply ends it; replies that waited on a drive for a
    fifth of their writing time or more at full memory (a third or more when the limit is already the most this Mac
    kept), that the conversation uses more of the model than fits and whether this Mac can keep more;
    the others are a drive reading slowly or due for `origami refresh`, gone or not allowed, the hot copy building, without room or failed, heat, Low Power Mode,
    conversation saves paused, a prompt read again (and why), a job, waiting requests, a memory limit this Mac does not
    keep or one under the measured limit, and never tuned. `origami status` prints the same lines; apps read
    `slowed_by` ([integration.md](integration.md)).
  - On a first run: the models Origami found on this Mac (**Add**), the download it is made for, or your own file.
    A model added but not loaded: **Load**. Stopped: **Start**. A model that did not start: why (a memory limit of
    yours that is too small is named), **Try again** and **Change the setup**.
  - **Writing speed**: the speed in large pixel digits (the reply being written; otherwise all the tokens of the last
    five replies over the time they took to write), the first-word time, how fast prompts are read and how much of them
    was reused; beside them the last replies' speeds as bars on a grid with a fine line over them, the newest at the
    right, the replies behind the large figure lit and the reply being written in amber. **Measure** sends a short test reply.
  - Three panels: where the last request's time went (a bar: waiting, setting up, reading the prompt, writing, saving),
    where the experts were read from (a field of dots: memory, hot copy, the model drive), and this Mac's memory (a bar:
    Origami's share of this Mac, free memory and other apps and macOS, with a dashed mark where Origami may grow to now
    and a mark at its limit while part of it is held back), with under it Health's memory line and its buttons (below);
    **Room to grow** opens how far it may still grow within its budget and how much of its limit it holds back, and why. Under the first, the
    verdict in one line and, under **Figures**, the last request in two lines (its
    first word: prompt tokens read and reused from a saved copy, and why fewer were reused than could have been; its
    writing: GPU time and the wait on each drive) and one line, the same `origami status` gives, in the words the
    Slowed-by box uses: "Slower than usual: macOS took back about 1.8 GB of Origami's memory during this reply, so more
    of the model had to be read from the drive", tokens of the prompt read again (and why, in a sentence), a drive the
    reply waited on, or "Nothing unusual".
  - **Health**, one tile each; a tile's **?** opens what stands behind it, and a tile that asks for a look opens by
    itself. **Memory**, in the Memory panel, says how much Origami uses of what it may use, who decided that figure (you,
    a measurement Origami made on a given day, which finds the most memory this Mac keeps for Origami without macOS
    taking any back, Origami's own estimate, or a memory search running now), and only then what to know or do: macOS
    took memory back (when and why, and that it grows back by itself), Origami started lower and grows, your limit is
    more than this Mac keeps or less than a measurement found (with **Use 25.5 GB**). Its buttons: **Measure the best
    limit** (or **Measure again**), **Measure by itself when idle** / **Stop measuring by itself**, **Change the
    limit…**. Then each model drive, what was read from it since its files were last written, with a warning and the
    `origami refresh` command when it reads far below its own speed; the hot copy (size, share of expert uses it
    holds, build progress); tuning; who can reach Origami.
  - **Update**, a quiet line when GitHub has a newer release ("3.2.3 is available", checked at the server's start and
    then at most once a day; `update_check false` turns it off): the release's first lines, its **Replies** paragraph
    (whether saved prompts are read again), a link to its release page and, under **How to update**, the commands to
    copy (`origami update` prints the same). Nothing installs by itself.
  - **Requests**: the last ten, each with its time bar. With none yet, the address and the model an app needs, each
    with **Copy**. **Saved prompts**: open, rename, keep, edit or delete.
- **Setup.** This Mac's memory first, across the tab, answering each move of the dials under it; then context,
  quality (only the levels this model offers), thinking and memory limit, each a dial in its own tile whose **?** opens
  what it means; a dial set to something that changes replies has an amber frame.
  **Tune for this Mac** (below), sampling, **Presets** and **Restore last working settings**. **Presets** keep the
  saved model, context, quality, thinking, memory limit, sampling and the Advanced view's settings (not the server's)
  under a name: **Save as preset**, then on each
  **Use** (saves its values, for the next reload), **Update** (keeps the settings saved now), **Rename…** and
  **Delete…**. Tuning results come back with a preset's model and context; hot copy sizes stay as they are. The bar at the bottom appears only
  when there is something to save: **Save** keeps a draft (the bar then offers **Reload** alone), **Save & reload**
  loads it. Settings that cannot run on this Mac (a memory limit the context does not fit in) say why and cannot be
  saved.
- **Models.** Every added model as a row: **Load** switches to it, **Remove…** unlists it (files stay). A low-bit
  variant is marked "replies differ from exact". **Add a model** takes a Hugging Face name, a folder or a `.gguf`; for
  a `.gguf` it also offers **Low-bit experts for** an exact model already added (the dashboard's
  `origami model add <experts.gguf> --base <model>`). Then where the running model's experts are read from (the hot
  copy's drive and size are changed here), and the drives and files, one folded group per model.
- **Connect.** The address (the network one once Origami listens on the network) and model an app needs, who can reach Origami (this Mac, or this network with a key and a
  QR code), and the log.
- **Advanced.** Every setting the other views do not show, in four groups (requests and replies, memory and speed,
  records and updates, the server), each with what it does, its default, whether it is set, and when a change applies
  (now, when the model next loads, or when Origami restarts, with a **Restart Origami now** button). An empty field
  puts the default back. The API key is never shown: typing one replaces it, **Remove the key** clears it. The data
  folder is shown only; `origami config set data_dir` changes it. Presets keep these settings too, except the server's.

Memory sizes on the page are the same decimal GB that `memory_limit` takes and `origami status` prints:
`memory_limit 22.5GB` shows as 22.5 GB. Only this Mac's own size is named as macOS names it (32 GB).

Background refreshes keep your edits. A draft made before the settings changed elsewhere (another dashboard,
`origami config`, or an edit of the settings file) is marked "based on older settings"; saving it is refused only
when a setting it changes was changed since, and the page then shows both values with **Keep mine** and **Take
theirs**. Values from a lost connection are marked stale. A button that cannot act now says why next to it (and in its
tooltip), with the step that frees it where there is one, such as **Reload to apply**. A button at work names what it
is doing ("Deleting…") over a moving hatch and takes no second press. What an action said (saved, deleted, failed)
shows as a notice at the top right: done fades by itself, a failure stays until dismissed. Before anything that removes
files, stops replies or takes long, the page asks in its own dialog, whose button names the action (**Delete**, **Stop
and unload**). The folder browser offers the Mac's drives, pasted paths, search, pages
and new folders. A flag or environment variable that sets a setting wins and keeps its control disabled. It works at
phone width and from the keyboard.

## The hot copy's size

**Change…** on the hot copy (Models, where the experts are read from) shows a bar graph of the experts' popularity:
one bar per group of experts in the order the copy takes them (most used at the left), its height the uses per expert
(a log scale when they span orders of magnitude). Bars inside the size you choose are solid, the rest faint; a dashed
mark shows what the copy holds now, and what the drive cannot hold (its free space less what it keeps free, `hot_copy_free`) is hatched.
The slider sets the size in GB or as a share of the experts (**GB** / **% of experts**); two lines follow it: the
share of expert uses the size covers, and how often the last expert in and the next one left out are used. **Use this**
saves it as `hot_copy` in GB; **Automatic** and **Off** stay in the menu beside it. Until a thousand tokens are counted
the second line says it is still learning.

Below it, on a drive that holds another model's copy, every model's copy there: its size and limit, what an idle one
keeps when the loaded model's copy grows (its floor, or all of it with the box ticked), what it gave or took, and a
**Keep when idle** box per model (`hot_copy_keep` of that model). The copy's own row says how many swaps wait for the
hourly allowance (records, GB and the uses they hold). Under **Drives and files**, each drive's disk budget: what it
keeps free, what copies gave back for saved prompts and the saves skipped for space.

## Models: drives and files

This view lists every file Origami knows about, with its real size on disk: full models, smaller-expert copies,
hot copies, saved prompts and leftovers it can identify, including files in folders Origami used before. A missing
disk shows as unavailable. Files Origami cannot prove it owns are never offered for deletion.

- **Move…** shows the destination and the space it needs. On the same drive a move is a rename. Across drives,
  Origami copies each file, checks its SHA-256 by reading it back, updates its records, then removes the original.
  The destination needs the item's size plus 10 GB free. A model using those files pauses and reloads afterwards.
  A moved model keeps its hot copies, usage counts, tuning and (GLM and DeepSeek) saved prompts; Qwen's saved prompts
  start again.
- **Delete…** previews the item, its size and what it affects; for a model download no model uses any more, it says the whole download would have to be fetched again. Deleting a hot copy also turns automatic hot copying
  off for that model. Smaller experts an earlier version made are listed as not used and can be deleted. Files another model
  uses, and folders holding Origami's own data, are protected. Deleting a model removes only its own files (its weights,
  config, tokenizer, template and licence, and what Origami wrote there); a folder that holds anything else stays, and
  the result names what is left.
- **Unlist…** removes a model from the library and keeps its files; a Qwen low-bit variant's small generated folder
  of links goes too, as `origami model remove` does, never the base's files or the experts file. **Locate…** checks
  and records a new location; the start-failure notice then says **Try again** loads it from there.
- A copy that Origami 2.x made shows as "made by an earlier Origami version for <model>; not used by this version;
  safe to delete". This version never reads it; **Remove** frees its space, and the hot copy is built again.
- An interrupted move stays visible. **Recover…** checks the remaining copies, then finishes the cleanup or puts the
  original back. Stop the loaded model first. If the copies differ or a disk is missing, recovery keeps every file
  and reports the problem.

- **Saved prompts** are listed per model, in the words `origami cache` uses: those the running build reads (**in use**
  or **usable by this build**) with their size, conversations and how many are pinned or named, and apart those no
  build can read any more (**unusable**: made by an earlier or another Origami build, of a model file no model uses, a
  GLM or DeepSeek context left on disk) with their size and when they were last used. Above 1 GB of those, the storage
  total says so. **Remove unusable…** lists every folder that goes with its size, and removes them, also while a model
  is loaded: a folder a running server holds is never removed. A folder with pinned or named conversations, or whose
  index cannot be read, is named with its own box and goes only when ticked. The result says what was kept and why.

- **Folders Origami uses** sets the folder for saved prompts and long contexts, how many conversations are kept there
  (**Conversations kept**, `prompt_cache_entries`, 3 to 8; a supervisor with sub-agents needs more than 3), the
  folders the model search looks in and, for Qwen's 4-bit build, the expert folders. Each applies at the next reload
  (**Reload now**), the model search at once.

Full and partial expert copies move independently, even when they share a folder. Turning a cache off keeps its
files for reuse.

## Tuning for this Mac

`origami tune` (or **Tune for this Mac** in the dashboard's Setup tab) finds this Mac's fastest memory limit for the
running model and context ([below](#the-fastest-memory-limit); `origami tune --memory` says the same). Measured on real
turns, the memory the expert cache gets and the size of the hot copy are what move a reply's speed by more than 5%;
the timing switches earlier versions compared (GPU keep-alive, next-layer guesses, spinning, prompt grouping) did not,
so 3.2 no longer compares them, and a result an older version saved for them is ignored. After the memory
measurement, when the model's hot copy does not hold every expert and its drive has room, tune says in one line that a
larger hot copy would read more of them from it.

- It starts only while the loaded model is idle, runs its saved settings and no other job runs; otherwise `origami
  tune` stops with the reason the dashboard shows, such as "Reload to apply saved settings first".
- It stops, changing nothing, when an app sends a request, memory runs short, Origami restarts or the loaded model
  changes. Every ending says what was measured, what was kept and what to do next.

The dashboard's **Tune for this Mac** finds one of two things:

- **The fastest memory limit**: see below.
- **The speed of each quality level** measures the quality levels the running model offers down to the limit you choose,
  with context, memory and thinking fixed, and reports token rate, first-token time and their
  variation. These are speed measurements, not scores of answer quality. It uses temperature 0 without changing your
  saved sampling settings or saving the test prompts; review the results before applying one. From the command line:
  `origami tune --tradeoffs true` compares exact with the model's mildest level after it (`dynamic`) without changing
  settings (`--quality-floor <level>` compares down to that level).

### The fastest memory limit

`origami tune --memory` (or **Measure the best limit** on the dashboard's Memory line, or **The fastest memory limit** in
Setup) finds the `memory_limit` that writes fastest on this
Mac for the running model and context. Too low a limit starves the expert cache; too high a one makes macOS swap.

- It measures three or four limits: your current one, the level that held after cuts (if any), the automatic budget,
  a step between that and the most macOS lets Origami have, and a step below it. For each, the model reloads at that
  limit, reads a long prompt, then writes a first reply and a repeat. Then the gap between the highest limit kept
  and the lowest one out is halved, up to twice.
- A limit that macOS cut for memory pressure, or that made the Mac swap, is out whatever its speed, and higher ones
  are not tried. Only cuts the Mac asks for count (pressure, fresh swap), the same on every model: the model holding
  itself to the limit under test is that limit working. A limit too small for the model to start at is out, and the
  next one up is still measured. The highest limit kept wins: more memory is faster unless the Mac starts cutting or
  swapping, and those are measured reliably while one trial's speed is not. Speed only guards against something
  being wrong: a kept limit loses to the next lower kept one only if both its first reply and its repeat are over 15%
  slower, and it is measured once more first (the better of its two tries counts). Where kept limits held the same
  expert cache (a Mac that keeps every expert in memory), more memory buys nothing: the lowest of them is chosen, and once two such limits are kept the higher ones are not tried. When fewer than four were
  measured, one more halfway to the next limit up is tried (from the highest kept, or with none kept, from the
  highest the model did not start at), and wins only if it is kept too.
- When even the lowest limit is cut or swapped (other apps hold the memory), it goes on downwards: next the level
  macOS's cuts left the budget at (else 1.5 GB lower), at most three more, never below the least the model runs with;
  the first kept is suggested. A cut there adds a line naming the three largest other processes and the swap in use
  ("Other apps hold memory: …; swap 8.1 of 9.2 GB used."). If none is kept, the result says so and names the lowest
  limit tried.
- It takes about 4 minutes for Qwen, 6 for GLM and 10 for DeepSeek on the tested Mac (`--minutes`, default 30, bounds it), refuses while requests run and stops when an
  app sends one. Your saved limit is reloaded at the end, also after a failure or Cancel; a limit under test is never
  saved and leaves the memory history alone.
- The result ("Chosen: 25.5GB — 10.1 tok/s on a repeat (highest limit this Mac kept); your current limit 30.0GB —
  cut 2 times; set it with `origami config set memory_limit 25.5GB`") shows in `origami status`, `/v1/status`
  (`memory_learned.limit_advice`) and the dashboard's Memory line, ahead of the unmeasured suggestion. Origami never
  changes the setting itself; the dashboard's **Use …** sets it and reloads, after asking. Without a `memory_limit`
  the automatic budget uses the result at the next start, until it goes stale (see
  [settings.md](settings.md#memory)), and the memory line says so.
- **Measure by itself when idle** on the Memory line (`memory_auto_measure`) lets the server run this search by itself after
  half an hour without requests, while no limit of yours is set and none measured is current; the line then says what
  it found or why it stopped ([settings.md](settings.md#memory)).
