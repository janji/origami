# Dashboard

`origami dashboard` opens the running server's dashboard in your browser (normally
`http://127.0.0.1:11439/dashboard`). It works on the Mac that runs Origami and, with `listen lan`, on other devices
that have the key (see [integration.md](integration.md#other-devices-on-your-network)). Paths always refer to the Mac
that runs Origami.

The page is dark only and made of folded paper. Each form means one thing on every page:

- **The crane is Origami's state.** It stands open when Origami is ready, moves while a reply is read or written, unfolds
  from a flat sheet while a model loads and lies flat when it rests. The small crane at the top right says the same on
  every page.
- **A sheet cut into pieces is space**, on a drive or in memory, each piece as large as what it stands for.
- **A folded strip is time or a choice**: each part is as wide as its share, or one fold is the one chosen.
- **A point of light is a reply.** The faster it was written, the higher and brighter it is; a longer one is larger.

The state has one name everywhere: **Ready**, **Loading**, **Reading** and **Writing** during a reply, **Unloading**, **Resting**
(no model in memory), **Did not start**, **Reload needed** (saved settings the running model does not use yet),
**Job running**, and **Drive gone** when the model's drive stops answering (also in `origami status`; `degraded` in `/health`;
it clears by itself once the drive is back).

**The page warns only of what is out of the ordinary**: a drive that is gone or not allowed, a hot copy that could not
be built, and **Much slower than usual**, when the last two replies were both written at under half the usual speed of this
model at this quality level (the usual speed is the median of its earlier replies and needs ten). Each warning says what to
do. `origami status` prints the same as "Slowed by" lines; apps read `slowed_by` ([integration.md](integration.md)). What
merely explains the speed, such as a model larger than memory, is under **Unfold** and never a warning.

A job (adding, converting, tuning, moving) shows its progress and **Cancel** on every page, then its outcome until
dismissed. A reload asked for while a reply is written waits for it, and a line at the top says so, as it does when
conversation saves are paused for lack of disk.

## Now

- **The big figure** is tokens a second: during a reply the speed right now; after it the last reply's, dimmed, with its
  age. An hour later only **Ready** is left. While a prompt is read it shows how much is read and how long is left.
- Below it, the model (a menu when there are several), what it is doing, and **Unload**, which gives the model's memory back
  while the dashboard stays up (**Stop and unload** during a reply). At rest the same button is **Load now**, after a failed start
  **Try again**.
- **Unfold** opens the crane into a sheet that shows what Origami's memory holds, with where the replies read the model from
  (memory, the hot copy, the drive) and what sets the speed.
- **The figures of one reply**, the one being written or else the last, named above them: the prompt's tokens and how many
  were remembered, how fast it was read, the tokens written and how full the context is. A figure that is not known yet is left out,
  never filled with an older one.
- **The day's replies** as points of light, by the time of day (quiet hours are folded away) and tokens a second, with a line
  at the usual speed. Click one, or use the arrow keys, for its tokens, how its time was split between reading and writing, how it
  ended and, for one far slower than usual, why. **Day before** goes back up to 14 days
  ([what is kept](integration.md#the-replies-of-a-day)). Before the first reply, the address and the model an app needs stand there.

With no model yet, Now shows the path in three steps (add a model, load it, connect an app) and offers what Origami
found on this Mac, **Set up this Mac…**, the download Origami is made for and your own file. **Set up this Mac…** shows
the steps `origami setup` asks, from the same description (`GET v1/setup`), each with this Mac's default chosen: the
vetted builds of each model with their one-line trade-off and **Another build**, the drives, the hot copy, saved prompts
and request records, context, memory and quality. **Set up** runs them as a job. Starting at login and the test request
are left to `origami setup` in Terminal, since the dashboard's server already runs. A model that did not start says why
(a memory limit of yours that is too small is named), with **Change the setup**.

## Models

What takes the room on your drives, and by what: one sheet for each drive, all to one scale, cut into the models, their hot
copies, remembered prompts, other Origami files, your other files and free space. A piece too small for its name has it
beside it, with a line. Choose a piece, or its row in the list, to open it.

- **A model's row** says where each of its parts is and how large, and offers **Load**, **Move…**, **Move or resize…** (its hot copy,
  [below](#the-hot-copy)), **Clear hot copy…** and **Delete…**. Under **Where the files are**: the paths, what was read from them
  since they were last written, **Use files elsewhere…** and **Take off the list, keep the files…**. A low-bit variant is marked
  "replies differ from exact". A drive that reads the model slowly, or is likely to soon, says so there with the `origami refresh`
  command.
- **What can I clear?** lists only what can go without losing a model, with what each would cost you.
- **Add a model** takes a Hugging Face name, a folder or a `.gguf`; for a `.gguf` it also offers **Low-bit experts for** an
  exact model already added (as `origami model add <experts.gguf> --base <model>`). Models Origami found on this Mac are the
  last row of the list, with **Add**.
- Under the sheets, what Origami keeps free on each drive, what hot copies gave back for remembered prompts and the saves
  skipped for lack of room.

### The hot copy

The hot copy holds the parts (experts) a model uses most on a second drive, so Origami reads from two drives at once.
**Move or resize…** works for every added model, also one that is not loaded; its change then waits for its next load.

- **Where it goes:** a drive, with its free space and speed, or a folder of your own (**Choose another folder…**). The model's own
  drive is refused.
- **Size:** a slider over how often each expert is used, the most used at the left, or **Automatic**. It says how many
  experts that size holds and, of 100 times an expert is needed, how many come from memory, from the hot copy and from the drive. These come
  from the counts of past replies, at the memory Origami had then. At the far left there is no copy; its files stay
  until you clear them. Before enough replies are counted it says so.
- **Keep this size when another model is loaded:** otherwise an idle copy gives room to the loaded model's, down to a floor
  (`hot_copy_keep`).
- **More drives:** a further copy on another drive.

The settings are `hot_copy_dir`, `hot_copy` and `hot_copy_free` ([settings.md](settings.md)).

### Moving, deleting and finding files

Origami lists every file it knows, also in folders it used before. A missing drive shows as not connected. Files Origami
cannot prove it owns are never offered for deletion.

- **Move…** shows the destination and the space it needs. On the same drive a move is a rename. Across drives,
  Origami copies each file, checks its SHA-256 by reading it back, updates its records, then removes the original.
  The destination needs the item's size plus 10 GB free. A model using those files pauses and reloads afterwards.
  A moved model keeps its hot copies, usage counts, tuning and saved prompts.
- **Delete…** previews the item, its size and what it affects; for a model download no model uses any more, it says the whole download would have to be fetched again. Deleting a hot copy also turns automatic hot copying
  off for that model. Smaller experts an earlier version made are listed as not used and can be deleted. Files another model
  uses, and folders holding Origami's own data, are protected. Deleting a model removes only its own files (its weights,
  config, tokenizer, template and licence, and what Origami wrote there); a folder that holds anything else stays, and
  the result names what is left.
- **Take off the list, keep the files…** removes a model from the list; the small generated folder of links
  that a Qwen low-bit variant of 3.6 or earlier has goes too, as `origami model remove` does, never the base's files or the experts file. **Locate…** checks
  and records a new location; the start-failure notice then says **Try again** loads it from there.
- A copy that Origami 2.x made shows as "made by an earlier Origami version for <model>; not used by this version;
  safe to delete". This version never reads it; **Delete…** frees its space, and the hot copy is built again.
- An interrupted move stays visible. **Recover…** checks the remaining copies, then finishes the cleanup or puts the
  original back. Unload the model first. If the copies differ or a disk is missing, recovery keeps every file
  and reports the problem.

Packs of experts that 3.6 and earlier wrote for Qwen are listed as not used and can be deleted. Turning a cache off keeps
its files for reuse.

## Saved

- **Presets** keep a model with its context, quality, thinking (and whether an app may ask for another level), memory limit,
  word choice and the other settings, except the server's, under one name. **Use** switches to it, **Update** keeps the settings saved
  now, and there are **Rename…** and **Delete…**. Tuning results come back with a preset's model and context; hot copies stay as they are.
- **Prompts Origami remembers** are what it has already read, so the next message starts at once. The loaded model's are listed one by one:
  open, name, keep (fold the corner) or forget them, or edit an app's instructions. A kept prompt stays; the others make room
  for newer ones. Other models' are given as a total. Those no build can read any more (made by an earlier or another
  Origami build, or for a model file no model uses) are named with their size: **Remove them…** lists every folder that goes and
  removes them, also while a model is loaded. A folder a running server holds is never removed, and one with
  kept or named conversations, or whose index cannot be read, goes only when ticked.

## Settings

- **How it answers:** how much it can keep in mind (context), how faithful it is (quality: only the levels this model offers, each
  saying whether replies differ), how long it may think, and how much memory it may take. Each choice says at once what it changes.
  - **Thinking** has a second choice: **Follow the app**, where a level an app asks for wins, or **Always use mine**, where yours counts
    whatever the app sends, its limit on thinking tokens included (`reasoning_override`).
  - **Memory** is **Automatic** or a limit of yours. It says how much Origami uses of what it may use now, and under **Why this much** who
    decided that (you, a measurement, or Origami's estimate) and what macOS took back. **Find the best amount…** measures it
    ([below](#the-fastest-memory-limit)); **Use 25.5 GB** takes its result.
- **Apps and devices:** the address and the model name to paste into an app, Pi's settings, and who can use Origami: this Mac
  only, or this network too, with a key and a code to scan. A network without a key is a plain line here, not a warning.
- **Fine tuning**, which nobody needs to touch: **Word choice** (sampling), **Tune for this Mac**, **Every other setting** (in four groups,
  each with what it does, its default and when a change applies; an empty field puts the default back; the API key is
  never shown; the data folder is shown only, `origami config set data_dir` changes it), **Folders** (where remembered prompts go, how many
  conversations are kept, `prompt_cache_entries`, 3 to 8, and where to look for models) and **What happened**, a diary of what Origami did by itself.
- **An update** shows as a quiet line when GitHub has a newer release (checked at the server's start and then at most once a
  day; `update_check false` turns it off): its first lines, its **Replies** paragraph (whether saved prompts are read again), a link and,
  under **How to update**, the commands to copy (`origami update` prints the same). Nothing installs by itself.

A bar at the bottom appears only when there is something to save: **Save and reload** uses the change now, **Save for later** at the
next load, **Discard** drops it. Settings that cannot run on this Mac (a memory limit the context does not fit in) say why and cannot
be saved.

## On every page

Memory sizes on the page are the same decimal GB that `memory_limit` takes and `origami status` prints:
`memory_limit 22.5GB` shows as 22.5 GB. Only this Mac's own size is named as macOS names it (32 GB).

Background refreshes keep your edits. A draft made before the settings changed elsewhere (another dashboard,
`origami config`, or an edit of the settings file) is marked "based on older settings"; saving it is refused only
when a setting it changes was changed since, and the page then shows both values with **Keep mine** and **Take
theirs**. When the page loses Origami it says so and clears the figures. A button that cannot act now says why next to it (and in its
tooltip). A button at work names what it is doing ("Deleting…") and takes no second press. What an action did shows
as a notice at the top right: done fades by itself, a failure stays until dismissed. Before anything that removes
files, stops replies or takes long, the page asks in its own dialog, whose button names the action. The folder browser
offers the Mac's drives, pasted paths, search, pages and new folders. A flag or environment variable that sets a
setting wins and keeps its control disabled. The page works at phone width, from the keyboard, and without motion when
the system asks for less of it.

## Tuning for this Mac

`origami tune` (or **Tune for this Mac** in the dashboard's Settings, under Fine tuning) finds this Mac's fastest memory limit for the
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
  `origami tune --tradeoffs true` compares exact with the model's mildest level after it (`dynamic`; on DeepSeek `close`) without changing
  settings (`--quality-floor <level>` compares down to that level).

### The fastest memory limit

`origami tune --memory` (or **Find the best amount…** at the memory setting on the dashboard, or **The fastest memory limit** under
**Tune for this Mac**) finds the `memory_limit` that writes fastest on this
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
  (`memory_learned.limit_advice`) and the dashboard's memory line, ahead of the unmeasured suggestion. Origami never
  changes the setting itself; the dashboard's **Use …** sets it and reloads, after asking. Without a `memory_limit`
  the automatic budget uses the result at the next start, until it goes stale (see
  [settings.md](settings.md#memory)), and the memory line says so.
