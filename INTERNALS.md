# Origami internals

How Origami works, for an engineer who has never seen it. It covers the model, the formats, the life of a
request, expert streaming, the Metal kernels, memory, persistence, the server, the CLI, correctness, security and
the measured numbers. Using Origami (install, settings, clients, troubleshooting) is in [README.md](README.md);
how to send a change is in [CONTRIBUTING.md](CONTRIBUTING.md). Types and files are named so you can find them with a
search; there are no line numbers.

## Contents

1. [What Origami is](#1-what-origami-is)
2. [Source map](#2-source-map)
3. [Qwen3.8-Flash-Next](#3-qwen38-flash-next)
4. [Weights and formats](#4-weights-and-formats)
5. [The life of a request](#5-the-life-of-a-request)
6. [Expert streaming](#6-expert-streaming)
7. [Metal kernels](#7-metal-kernels)
8. [Memory](#8-memory)
9. [State and persistence](#9-state-and-persistence)
10. [The server](#10-the-server)
11. [The CLI](#11-the-cli)
12. [Correctness](#12-correctness)
13. [Security model](#13-security-model)
14. [Performance, limits and open gaps](#14-performance-limits-and-open-gaps)

---

## 1. What Origami is

Origami is one native macOS binary (Swift and Metal, no Python, no MLX at run time) that serves
mixture-of-experts models through an OpenAI-compatible HTTP server on `127.0.0.1`. It serves four families, one model at
a time, all from GGUF files and all on one engine (section 4, "Family engines": the name dates from when Qwen had one of its own):
Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash and NemoChonk (Mistral 5 Nano and Flash). Qwen's own engine, which read
MLX folders, was removed in 3.7.0.

**The core idea.** Most of a model's bytes are experts, and each token uses few of them: Qwen routes 10 of 512 in each of
48 layers. The dense weights are touched by every token, so they stay in memory. Everything else is streamed: experts are read
into a cache of slots, the rows of an n-gram table (Qwen's PLE, DeepSeek's Engram) are read per token. Expert use is
skewed and repeats from token to token, so the cache, prediction of the next layer's experts and read-ahead turn most
of a token's experts into cache hits. The remaining misses are read from the drives at the rate the SSDs allow.

**Principles that shape the code.**

- **Exact by default.** In exact mode a temperature-0 reply is deterministic and byte-identical across builds that
  keep the arithmetic (section 12). Speed work that changes rounding is a separate, labelled switch.
- **One request at a time.** One generation owns the engine and the GPU. Others queue (section 10).
- **Fitted to the Mac.** The plan sizes everything from the Mac's memory, drives and GPU family at start, and the
  memory governor follows the Mac afterwards (section 8).
- **Forgiving.** Origami refuses only what it cannot run: an architecture its kernels are not specialised for, a GPU
  without the needed features, a damaged file. Everything else is ignored or worked around.

---

## 2. Source map

The package (`Package.swift`, Swift tools 6.0, macOS 15 or later at run time) has six targets. The build needs the
macOS 26 SDK.

| Target | Path | What it is |
|---|---|---|
| `CExactIO` | `Sources/CExactIO` | A small C library: exact `pread` loops, file and volume identity, APFS clones, memory counters, page wiring, one atomic store. Its functions are `origami_*` (`origami_pread_exact`, `origami_available_memory`, `origami_wire_pages`, …). |
| `OrigamiEngine` | `Sources/OrigamiEngine` | The engine library: the models, their formats, IO, caches, kernels, persistence, planning and the HTTP server (below). |
| `origami` | `Sources/origami` | The CLI and the front server: argument parsing, settings, drives, model registry and downloads, diagnostics, the dashboard's back end and the server's callbacks (below). No arithmetic. |
| `OrigamiEngineChecks` | `Sources/OrigamiEngineChecks` | Model-free checks that need the engine's `package` internals (the `*SelfChecks` types). Only `engine-checks` links it, so `origami` ships without them. |
| `EngineChecks` | `Tests/EngineChecks` | The `engine-checks` executable: model-free checks printed as JSON (section 12). |
| `CDeviceProbe` | `Tests/CDeviceProbe` | Counts the Metal device requests inside `engine-checks`, so only checks that used the GPU can be skipped for it. |

Dependencies, both pinned exactly in `Package.swift` and `Package.resolved`: `swift-transformers` (1.3.3) for the
tokenizer and chat templates, and `swift-jinja` (2.4.2), its template engine, pinned to the version swift-transformers
resolves to and used directly by `TokenizerStack` (for Python's `dict()` in templates). Parts of the arithmetic are
adapted from SlotStream and MLX (MIT), and the GGUF matrix kernels from llama.cpp's ggml-metal (MIT); see
`THIRD_PARTY_NOTICES.md`.

`Tests/cli-checks.sh` checks the CLI contract. `Tests/Fixtures` holds the synthetic models' reference replies,
sampler golden values and GGUF dequantization vectors.

### The engine by folder

Paths are under `Sources/OrigamiEngine`.

| Folder | What it is |
|---|---|
| `Core` | Low-level pieces every part uses: bf16 rounding, exact file reads, state files, the GPU-interruption retry, bounded GPU waits and the command-buffer limit, the `Host` and `Origin` rule, the GPU keep-alive, the arithmetic digest |
| `Models` | What a model is: the family and geometry read from a GGUF, Qwen's shape (`QwenShape`), the tokenizer and chat template, a prompt's images, model identity and compatibility, resumable downloads, `origami refresh`'s rewriting |
| `Formats` | GGUF parsing, dequantization and quantization, ggml-metal's matrix kernels, the FP8 decoding the GLM converter uses |
| `Memory` | Memory accounting and its policies: the ledger, the budget and the governor, the room an image borrows, wired memory |
| `Streaming` | Expert streaming's parts that know no model: the IO scheduler, the slot core, the hot copy, its keeper, places and size curve, drive speeds and estimates, the model drive's loss and return, the idle refresh, the quality dial |
| `Family` | The engine: the shared runner, its kernels and routing, the serving backend, saved-state files, tokenizer support, NemoChonk's speculative decode, the GLM converter, and opt-in observers |
| `Family/Models` | The forward passes, vision towers and n-gram table reads of each family |
| `Family/Streaming` | The resident weights and the expert pools, the hot copy's records, the guess policy, hedged reads |
| `Reader` | The small model that shortens long texts (section 10, The small reader) |
| `Conversation` | The prompt cache, its canary, prefix reuse, the prompt encoding cache |
| `Serving` | The HTTP server and a request's model-free parts: parsing and wire formats, sampling, stop strings, tool-call parsing, the model scheduler, the dashboard page, request records |
| `Planning` | The start-up plan, runtime assembly, tuning overrides and the learned memory budget |
| `SelfChecks` | What the checks need inside the engine: where their fixtures are, and the skip error |

The checks that need the engine's `package` internals are the `OrigamiEngineChecks` target; the rest are in
`Tests/EngineChecks`.

### The CLI by file

Paths are under `Sources/origami`.

| Group | Files | What they do |
|---|---|---|
| Entry and commands | `main`, `Commands`, `Diagnostics`, `ContentCommand`, `Refresh`, `Terminal` | Parsing and dispatch (`CommandSpec`); setup, serve, stop, start, status, model, config, cache, verify, refresh, uninstall; inspect, doctor, bench, report, dashboard; `origami content` (offline content receipts); console output |
| Settings, models and drives | `Settings`, `Models`, `Stores`, `Folders`, `HotCopy`, `FamilySetup`, `ObservationProvenance` | Settings resolution and the validator; the model registry and Hugging Face downloads; drives and what 3.6 and earlier left on them; the dashboard's folder browser; where a hot copy goes; start-up provenance tags (hashes of the explicit, non-secret start-up inputs) |
| The front and the dashboard's back end | `ModelFront`, `Access`, `DashboardState`, `Jobs`, `Storage`, `MoveJournal`, `WiredMemory` | The front and its model processes (section 10); `listen lan`, its QR code and the launchd restart; the `/v1/dashboard` snapshot; the dashboard's jobs; the storage map, moves and their journal; raising macOS's wired-memory ceiling |
| Status and tuning | `Status`, `FamilyStatus`, `MemoryAdmissionReport`, `ChatCommands`, `Tune`, `TuningSession`, `TuningTradeoffs`, `TuningConditions` | `/v1/status` and `/v1/plan`; a coarse memory report; chat commands and saved prompts (`PromptKeeper`); `origami tune` |

---

## 3. Qwen3.8-Flash-Next

### Architecture

`QwenShape` reads a checkpoint's dimensions from its GGUF; the kernels take them as parameters. Qwen3.8-Flash-Next's:

| | Value |
|---|---|
| `general.architecture` | `qwen4exp` |
| Layers | 48: QSA sparse attention where `layer % 4 == 3` (12 layers), gated delta net (GDN) elsewhere (36 layers) |
| Hidden size | 2,560; the residual is 4 hyper-connection streams × 2,560 = 10,240 values per token |
| Experts | 512 per layer, 10 routed per token, intermediate size 640, plus one gated shared expert |
| QSA | 24 query heads, 2 KV heads, head dim 256, sigmoid output gate; indexer of 4 heads × 128 over pooled 4-token blocks |
| GDN | 16 key heads and 48 value heads of 128; convolution width 4 |
| PLE | per-layer n-gram embeddings in layer 1: 128 shards × 2,500,012 rows |
| Vocabulary | 248,320 |
| Rotary | θ = 10⁷, partial (first 64 of 256 dims); interleaved M-RoPE sections [11, 11, 10] for images |
| Context | up to 262,144 tokens |

A smaller model of the same architecture (Qwen4-35B-A3B: 40 layers, 256 experts, 8 per token) and builds pruned to fewer experts
run the same way.

`ModelContract.validate(device:)` probes the GPU instead of matching a chip name: unified memory, Metal family Apple7
(M1) or later, 32 KiB of threadgroup memory. `ModelContract.supportsBFloatMatrices` is true from Apple8 (M2).

### The residual stream and one layer

The graph as the reference defines it, with where it rounds to bf16. The engine computes it in f32 on the family kernels
(`QwenFamilyModel`, `QwenFamilyKernels`), so its bits are its own, not the reference's.

```
residual R [T, 4 × 2560]          embedding row copied into all four streams
layer 1 only:  R += PLE(R)
(x1, g1) = HC_attn(R)          x1 [T, 2560], g1 [T, 4]
a        = QSA(x1) if layer % 4 == 3 else GDN(x1)
R[s]     = bf16(R[s] + bf16(a · g1[s]))   s = 0..3
(x2, g2) = HC_mlp(R)
m        = bf16(routed + bf16(shared · gate))                   experts + shared expert
R[s]     = bf16(R[s] + bf16(m · g2[s]))
after layer 47:  x = HC_mixer(R) (no gates) → lm_head → logits
```

**Hyper-connection (HC).** Each sublayer reads all four streams and writes back into all four. Weights per HC:
`hc_norm`, a down projection 10,240 → 320 and an up projection 320 → 10,240, and a
dense `block_inject_weight` [4, 10,240].

```
norm     = grouped RMS(bf16(R), 4 groups of 2560, ε 1e-6) · hc_norm
down     = bf16(W_down · bf16(norm))                     [320]
act      = SiLU(bf16(down / 4))
rawUp    = bf16(W_up · act)                              [4 × 2560]
mixed[c] = bf16(Σ_s bf16(sigmoid(rawUp[s,c]) · norm[s,c]) / 4)   streams summed in order 0..3
gates[s] = bf16(2 · sigmoid(bf16(bf16(W_inject · norm)[s] / 4)))
```

The sublayer input is a learned, per-token weighted mean of the four normalised streams; the gates decide how much of
the sublayer's output each stream receives.

**QSA (sparse attention).** Each query attends to at most 2,051 keys. Up to 2,048 keys of context it sees every
causal key. Beyond that, the indexer scores pooled 4-token key blocks (relu dot products of 4 index heads, summed and
divided by √128), and the query attends to the top 512 blocks (2,048 keys) plus the 0–3 keys of its own unfinished
block. Projections: q and gate 2,560 → 12,288, k and v 2,560 → 512, index 2,560 → 640, output 6,144 → 2,560.
Per-head RMS norm and RoPE on q, k, index queries and pooled keys; the output is gated by a sigmoid per element.

**GDN (gated delta net, linear attention).** `in_proj_qkv` 2,560 → 10,240 (q 16×128, k 16×128, v 48×128),
`in_proj_z` 2,560 → 6,144, dense `in_proj_a`/`in_proj_b` 2,560 → 48, a width-4 causal convolution, and a recurrent
state S of 48 × 128 × 128 FP32 (3 MiB) per layer. Per token:

```
c_t     = SiLU(bf16(Σ_tap raw[t+tap] · w[ch][tap]))      raw = [3 tail rows | new rows], taps ascending
q, k    = L2-normalised per key head (q also × bf16(128^-0.5)); v = c_v
beta    = sigmoid(bf16(b));  decay = exp(-exp(bf16(A_log)) · softplus(bf16(a + dt_bias)))
per value row:  S ·= decay;  mem = S·k;  delta = (v - mem)·beta;  S += k·delta;  o = bf16(S·q)
out     = out_proj(bf16(RMS128(o) · norm · sigmoid(z)))
```

Value head h uses key head h / 3. S is never rounded to bf16. Masked tokens leave S unchanged.

**MoE.** The router (dense 2,560 → 512, FP32 output) picks the top 10 (ties to the lower index, NaN lowest), a
softmax over those ten gives the weights, each expert computes `down(SiLU(gate·x) · up·x)`, and the ten outputs are
summed in a fixed order. The shared expert (2,560 → 640 → 2,560) is gated by
`sigmoid(shared_expert_gate · x)`.

**PLE (layer 1).** For each token, `QwenFamilyModel.ngramRows` hashes the bigram (heads 0–7) and trigram (heads 8–15) of the token
and its two predecessors into 16 rows of the 320M-row table (an EOS id resets the history). The 16 dequantized rows
become a key, value and query against the residual; a sigmoid gate, an RMS norm, a width-4 convolution over the last 9
rows and a SiLU produce a residual update. Only the two previous token IDs matter, so the state keeps two
tokens. A row is 160 values in the type the GGUF stores.

**Readout.** After layer 47 the HC mixer (no injection) reduces the four streams to one row, and the LM head
(248,320 × 2,560) gives logits for the last row only.


### Images

The language model uses interleaved M-RoPE: a text token's three positions (t, h, w) are equal, so text-only prompts
are unchanged; an image starting at position p gives its tokens (p, p + row, p + column), and the text after it
continues at p + max(rows, columns). `RoPEPositionMap` holds this per prompt. The vision pipeline is in section 5.

---

## 4. Weights and formats

### Opening a model

`GGUFSource` reads v2/v3 headers of one file or a `-0000N-of-0000M` split set (skipping `mmproj*` and `mtp*` files), keeps
scalars and arrays up to 1,024 elements (longer ones, such as the tokenizer, are read past), reverses shapes into row-major
order and rounds the data start up to `general.alignment`. Every count, length, offset and shape is bounded before allocation.
`ModelFamily` and `ModelGeometry` read the family and its numbers from the metadata. `GGUFQuant` has the ggml type table and
dequantizers bit for bit equal to llama.cpp's gguf-py (`gguf_dequantize`, fixture `Tests/Fixtures/gguf/dequantize.json`).

`ModelCompatibility.familyProblem` says why a file does not run: a missing part, a matrix type no kernel reads, Hadamard
rotations folded in (`prism.hadamard.*`), a Qwen shape the kernels are not checked for. A folder that is not a GGUF gets one
sentence everywhere (`Models.notGGUF`): MLX, NVFP4 and FP8 folders of Qwen, and what an earlier version converted, are listed
and removable but never run.

### Named models

`origami model add` writes an entry to `<data_dir>/models.json`: name (`^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$`), folder,
and a manifest (the `inspect --json` report, the fingerprint and the chat template's SHA-256). `Models.locate`
resolves a name before a path or repo id, so `--model`, the `model` setting and `model default` all take names.
Removing a name never touches its folder.

### Drives and copies

**Drive calibration** (`Streaming/DriveSpeed`). Each drive holding the model or a copy is measured with the model's record size at random 16 KiB-aligned offsets of
those files, uncached, at queue depths 1, 4 and 8 (0.75 s each, about 3 s a drive). It runs when a drive has no
measurement or one older than four weeks, before the server listens (so never during a request), and again on
`origami setup` and `origami tune`. It is skipped, and the old measurement kept, in low power mode, on battery, or when
something else moves more than 32 MB/s on the drive just before a point (IOKit's byte counters). The result is saved
in `<data_dir>/drive-speeds.json`, keyed by volume UUID. Serving compares its own view once per request (the
drive's moving average; every copy place by its lane in `HotCopySet`, `laneRates`) and forgets a measurement that
stays off by more than 3x for ten minutes (`DriveSpeedReview`), so the next start measures it again. A per-read rate is
compared with the measured range from one reader's rate down to the deepest depth's share (`perReadRatio`), so reads
in parallel do not count as a slow drive. Each measurement also keeps how the drive was connected
(`DriveSpeed.connection`: interconnect, internal or external, the registry path from the bus to the drive's controller
and the PCIe link status), and a drive found on another port or enclosure is measured again at the next start. A copy
place's drive is measured when the place is added (a 256 MiB probe written uncached in its folder, then deleted),
not only once it holds a copy, so a new place takes its place in the speed order at once. The engine starts the
copies' moving average at the sum of the places' measured rates when several places hold a copy (`seed(places:)`),
since the split reads from all of them at once; each record then goes to the place expected to finish it first.
The per-drive moving averages start (`FamilyExperts.seed`) at the measured rate at a token's experts at once; unmeasured, all
start equal. Calibration changes only which drive reads a record first and when a hedge fires: every drive holds the same bytes.

**Hot copy places** (`Streaming/HotCopyPlaces.swift`). `hot_copy_dir` is the first place and each
`hot_copy_more` entry another, one per drive, each with its own size and its drive's 20 GB reserve (the one-place rules,
`HotCopy.placeSettings`). One `HotCopyKeeper` per place; a place's `choose` ranks only the records no faster place
*holds* (its attached copy), so a record leaves a slower place only once a faster one has written, checked and
attached it; once every rank outside the faster places is in, spare room holds the top ranks again (duplicates, last in
the order, so a smaller size drops them first; `HotCopyPlaces.fit`). Places are ordered by measured drive rate
(`DriveSpeeds`; unmeasured after measured, in the given order). After a place attaches, the slower ones plan again
(the re-split). One keeper writes at a time (`claim`, through the keepers' `idle`/`withIdle`, and the keeper's read-only
`building`). The engine gets every attached copy fastest first, read through one `HotCopySet`, whose `sources(key)` is
the list of drives holding a record and whose `read` picks among them the one expected to finish first and falls over
to the next, then to the model's files, from each copy's live lookup (a slot a swap vacates is no source from then on).
Each place's keeper follows usage by swaps in place within its own ranks: its candidates leave out what faster places
hold, a record a faster place also holds is its first victim (`HotCopyKeeper.redundant`), a swap batch counts as
writing for the one-writer rule, and any change to a place's copy re-plans the slower places. Adding, removing or
moving a place takes a restart; a size applies at once.

### Digests and identity

| What | How it is checked |
|---|---|
| Model weights | the key over the parts' names, sizes and identity (`FamilySupport.key`); each file's identity is captured when it is opened and checked on reads |
| A model file reopened after its drive returned | size and modification time as at the first open, the inode when the volume UUID is unchanged, and the SHA-256 of 64 KiB from the middle of the file taken at the first open (`ModelDrive`) |
| Hot copy records | CRC32 per record in `index.json`, checked on the record's first read since the copy was opened; a mismatch drops that record (read from the model's own files from then on). A read error stops all reads from the copy for 30 s, then it is reopened off the reading thread. `origami verify` checks every record |
| Downloads | size, then SHA-256 for LFS files; a mismatch deletes the part file |
| Saved conversation states | one SHA-256 over the tokens and every byte, checked on every restore (section 9) |
| Tokenizer and template | `TokenizerStack.identity` = SHA-256 of the three files' hashes; part of every saved state's identity |

### Refreshing model files

Some SSDs read heavily read blocks far below their speed after enough reads (the development Mac's DRAM-less NVMe held
the model files at 125 MB/s 40–70% of the time while fresh copies of the same bytes read at full speed); writing a
file's own bytes back in place cures it for a while (ROADMAP R15).

**Noticing it** (`Streaming/SlowDriveReads`, shared). The engine feeds the model files' reads: each demand
batch's span on the GGUF's drive with its bytes (`FamilyExperts.modelDriveReads`, beside the hedge rule's rates). The current rate is bytes over busy seconds with a
one-second decay; the healthy rate its running maximum (once 0.1 s of busy time is in the window), decaying toward it
with a one-minute time constant; a span counts as slow while the current rate is below a third of the healthy one (the
hedge rule's stall). `share` = slow / busy seconds since start, and per minute over the last hour. `high` is a share
above 20% with at least 60 s of reading: a healthy drive stays near zero, the sick one showed 40–70%, and 20% of the
time at a third of the speed adds at least 40% to reading. It is `slow_reads` on the Experts card's model row
(`StatusSource.slowReads`, `FamilyStatus.expertsFrom`; while high, and once a terabyte has been read
(`settledBytes`: before that another writer on the drive or a throttling enclosure is more likely than worn blocks),
the row's `detail` carries `SlowDriveReads.advice`), and `origami doctor` asks the running server for it. A drive slow for minutes on end lowers
its own healthy rate and stops counting: the signal sees slow periods, not a drive that is slow throughout. Never
acted on automatically; with `idle_refresh` on it brings the next scan forward. Check: `slow_drive_reads_share`.

**Counting toward the next one** (`DriveReadHistory`, `DriveReadLog`, same file). The hot copy has its own counter
(`HotCopy.reads`, around each record read). After each request the server adds what the model files' counter and the
attached copy's counted since their last record to `<data_dir>/drive-reads.json`, keyed by folder (links resolved):
bytes, busy and slow seconds since the files were last written, and the bytes read when `high` was first seen. A
counter not seen before (a restart, a new copy) counts from zero. `origami refresh` starts the model folder's count
again (`DriveReadLog.rewritten`), `origami refresh --copy` the copy's (`HotCopy.rewriteInPlace`: the payload through
`ModelRefresh.rewrite` while no other process has the copy open; check `hot_copy_inplace_rewrite_keeps_the_copy`), and
a hot copy whose payload has another name or birth time (a rebuild on new blocks) starts its own; all keep the bytes the last slowdown began after, and the row's `since_rewrite.due` is set
once 80% of that is read again. `StatusSource.sinceRewrite` puts it on the status rows, the dashboard's Drive and Hot
copy lines show it, `origami doctor` prints every entry. Check: `drive_read_history`.

**Rewriting** (`Models/ModelRefresh.run`, `origami refresh`). The weight files are the GGUF's
parts. Per file, 8 chunks of 16 MiB at a time, `F_NOCACHE`: read,
hash (SHA-256), write the same bytes back at the same offsets; `fsync` and `F_FULLFSYNC`; read and hash again; restore
the original modification time (`utimensat`); the digests must match, else it stops naming the file, the journal kept
and nothing re-bound. Every write repeats what was just read there, so the file holds the same bytes at every moment.

**References** (`ModelRefresh.Reference`, `<data_dir>/references/<path hash>.json`). A drive that returns wrong bytes
without an error would have them stored for good by a rewrite, so each 8 MiB piece is compared with a SHA-256 before it is
written, and a rewrite stops at the first that differs. They are made by reading a file once (`ReferenceReader`) and hold
while its size, inode, birth and modification times stay. The whole file's SHA-256 is compared with what its publisher lists:
`.origami-download.json`, Hugging Face's own record (`publishedDigest`) or `VettedBuilds`; a file that differs from a record
beside it is refused. Without any, the reference says only what the file held that day, and every message says so.

**While idle** (`Streaming/IdleRefresh`, setting `idle_refresh`, off by default). The serving process looks after the files
that hold the routed experts (`Refresh.expertFiles`). A pass is due after `dueReads` (25) full readings of them since the
last one began, by `DriveReadHistory.bytes`, or after one if serving saw slow reads (`high`), one a day at most. It times
every 256 MiB stretch once (8 readers of 8 MiB, uncached, `rates` in MB/s), then goes through those below 70% (`slowShare`)
of the control: 256 MiB of random data written beside the file, unlinked at once and written again after 16 readings, as it would wear too. Fresh data
is the yardstick because it is what a rewrite can achieve (measured: rewritten stretches 98–100% of the best, an unread file
80%, worn stretches 14–53%), it needs no fast stretch in the files, and a drive slow at everything is slow at it too;
`DriveSpeeds` is measured on the files themselves. A slow moment of the whole drive (131 MB/s for seconds to tens of
seconds) must not condemn a stretch: its best timing counts, and it is slow only after the scan's timing, a second one, the
control read at speed, and a third (`judge`). While the control itself is below 70% of its best, or of the files' upper quartile, the
pass waits 30 s, 60 s, …, and after ten times ends without a verdict (`unclear`; also when more than a quarter of the files is in macOS's file cache, which times as memory). A slow stretch is rewritten slice by slice and
judged again: fast, it counts as `cured`; else it is listed in `failed`, kept from pass to pass, and left alone once it is
there twice; two failures with nothing ever cured stop the refresh (`incurable`, `since_rewrite.incurable`). Once a pass cured something the drive history starts again.
Files shorter than a stretch cannot be timed and are left out. State: `Scan` in
`<data_dir>/idle-refresh.json`. A slice is one 8 MiB piece: read, compared, kept in `.<file>.origami-slice` beside the file and
flushed; written with the modification time put back under the backend's gate (`ServingGate.whileIdle`), the only part a
request can wait for; flushed, read back uncached, compared, and the kept bytes removed. The bytes are kept, not only their
digest, as a drive without power-loss protection may lose sectors it was moving at a power cut; `recover` compares and, if
need be, writes them back at the next start. A slice changes the file's change time: the identity keeps the first one seen
(`LocalModelIdentity.stamps`) and takes the modification time from the kept slice while one is in flight (`modified`), and
open readers accept a stat this process's slice left (`rewrote`, `ExactFile.validateIdentity`). Before each slice no other
process may have the file open. `FileLocks` (`flock` on the weight files) keeps `origami refresh`, a second server, a move, a
deletion and a download off the same files. A slice that does not read back as written stops all reads of the model's
drives (`ModelDrive.condemn`) until a restart has repaired it. Checks: `idle_refresh_*`.

**Preflight.** Before the journal is written every file is opened for writing, so a read-only drive, a 0444 file
or a privacy refusal stops the refresh with nothing changed.

**Journal** (`<data_dir>/refresh.json`, written atomically after each step, removed at the end): the model's path,
whether it is a GGUF, the old identity (fingerprint or key, taken before the first write) and, once every file is
done, the new one; per file its resolved path, the stat taken before (device, inode, size, modification, change and
birth times), `started`, and when done its SHA-256 and stat after. A rerun checks each file before trusting it: done
files must match their stat after, files not started their stat before, the file that was being rewritten its device,
inode, size and birth time (its times are this refresh's own writes); anything else (a replaced, edited or missing
file) ends the refresh with the journal removed and nothing re-bound, so the earlier copies stay orphaned as for any
changed model. With the new identity recorded, a rerun only re-checks the files and that the identity still computes
the same, then re-binds. `serve` refuses the model while its journal exists.

**Lock.** Refused while a server answers on the port (`requireNoServer`) or another process holds a prompt cache
`.lock` (the flock a server holds on `<context_dir>/<epoch16>/.lock`); the refresh then holds those locks itself until it ends.

**Re-binding** (`ModelRefresh.rebind(family:old:new:places:epochs:)`, one function for ROADMAP R12 to reuse). Each step
is atomic (a rename, or a JSON file rewritten beside and renamed over with its permissions) and idempotent (a moved
folder is found at its new name and its files re-stamped again), so a stop is finished by rerunning:

| Artefact | Keyed by | Re-bound |
|---|---|---|
| Family usage counts and data-folder hot copy | `<data_dir>/family/<key>/{uses,misses}.json`, `hot*/index.json` `identity` = key + representation | folder renamed, key replaced in the index |
| Hot copy in `hot_copy_dir` | `<folder>/family-<key>/hot/index.json` `identity` | folder renamed, key replaced |
| Family support files | `<data_dir>/support/<key>` | renamed (rewritten at each start anyway) |
| Saved prompts | `<context_dir>/<epoch16>`; `index.json` and `entry-*/state.json` carry the epoch, a hash over the arithmetic digest, the key, the tensor table and the context | for the current settings: epoch replaced in both files, folder renamed. A state's own SHA-256 covers its tokens and bytes, not the epoch. Other settings' and builds' folders stay and age out as other builds' do |
| Tuning | `tuning.json`, `tuning-proposal.json`, `tuning-history.jsonl`: `<id12>@<context>` and `identity.model` | prefix replaced |

Not re-bound: copies on a drive not connected during the refresh (listed as orphans later; the command names those
folders), and content receipts (`origami content`, wherever the user wrote them: `content check` reports the change; `content
import` rehashes). Checks: `model_refresh_*` (a synthetic GGUF with a hot copy, counts and a
saved prompt; interrupted after file 1 of 3 and between rewrite and re-bind; a write fault; a held lock; a file
replaced between runs).

### `ExactFile` and `CExactIO`

`origami_pread_exact` loops `pread` in chunks of at most `INT_MAX` (Darwin's limit), retries `EINTR`, and treats EOF
or a short read as `EIO`, so a partial record is never published. A chunk whose buffer or file offset is not 4 KiB-aligned
is at most 1 MiB: Darwin serves such an `F_NOCACHE` read through the file cache and drops only its first 1 MiB after it,
so a whole Qwen GGUF expert record (about 1.7 MB) read into a cache slot at `index * recordBytes` left the rest cached
(GLM's and DeepSeek's slots are 16 KiB-aligned); measured, 768 KiB of every 1.75 MiB read, and nothing in 1 MiB pieces
(`unaligned_uncached_reads_leave_no_file_cache`). Aligned reads stay whole (direct). `ExactFile` keeps one descriptor (`O_CLOEXEC`,
optionally `F_NOCACHE`), its `FileIdentity` (device, inode, size, mtime, ctime) and the volume UUID; reads are
bounds-checked against the size at open, and `validateIdentity` refuses a file replaced underneath. A model's own file
is opened with its `ModelDrive` (below, "When a drive fails"), which may replace the descriptor in place. `clone(into:)` is
an APFS `fclonefileat`, never a copy. The C library also provides the memory probes the planner and governor use
(`origami_physical_footprint`, `origami_available_memory` = free + speculative + purgeable + file-backed pages,
`origami_swapout_bytes`), `mlock`-based slab wiring with a page-touching fallback, and a release-store into a shared
Metal flag (`RequestGPUKeepAlive`).

### Tokenizer and chat template

`TokenizerStack` loads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` through the pinned
swift-transformers. `normalizeMessages` prepares a conversation for the template:

- in user, system and tool text, every served format's single-token control strings (`TokenizerStack.typedMarkers`:
  `<|`, DeepSeek's fullwidth `<｜` and `｜DSML｜`, the think tags, the tool-call and tool-response tags) get a
  zero-width space after their first character (`<|` becomes `<​|`), so typed chat markers stay text; assistant
  history keeps them. Text parts are joined first, so split parts cannot spell a marker. Not covered yet: GLM's
  `<arg_key>`, `<arg_value>`, `[gMASK]` and `<sop>`, and names and descriptions inside `tools`;
- image parts become `<|vision_start|><|image_pad|><|vision_end|>` and their URLs are collected in order;
- leading system and developer messages merge into one system message; a later one becomes a user turn where it stands
  (the template accepts system text only first, and earlier tokens keep matching saved state);
- `reasoning` becomes `reasoning_content`, with Origami's own status lines stripped;
- tool calls need unique ids and object arguments (a JSON string is checked and kept); tool results must answer
  outstanding calls exactly once and are put in call order.

`encodeNormalized` renders with `enable_thinking` and `reasoning_effort`, and with GLM's `clear_thinking` and DeepSeek's
`drop_thinking` false, so earlier replies render with their reasoning, as generated. A tool call's arguments sent as a
JSON string reach the template as a `Jinja.Value` object in the string's key order (`templateMessage`, `orderedJSON`:
structure parsed in order, every scalar read as `TemplateValue` reads it), because swift-jinja's `Value(any:)` sorts a
Swift dictionary's keys and the templates iterate the arguments (`|items`, `.items()`). The model's next prompt then
continues the reply token for token (`template_continuation_round_trip`, on the three real templates; with
`ORIGAMI_MODEL` a model folder or a family GGUF, on its tokenizer). A number written with a point or an exponent stays a
float (`1.0` renders `1.0`). The templates' `tojson` is transformers' (`pythonToJSON` in the context, which swift-jinja
looks in before its built-ins): `json.dumps(x, ensure_ascii=False)`, keys in order, `", "` and `": "`, no `\/`, with
its `ensure_ascii`, `indent`, `separators` and `sort_keys`; swift-jinja's own sorts keys, writes compact JSON and
escapes `/` and non-ASCII, so a past call with a list or object argument never rendered as the model wrote it
(`template_tojson_matches_python` compares the three templates with jinja2's rendering). The server sends a list or
object argument as the model wrote it, compacted (`ParsedToolCall.texts`), so its keys keep their order on the way
back. Tool declarations print as `type`, then `function` with `name`, `description`, `parameters`, and each schema
keeps the client's key order (`ServingRequest.templateTools` reads it from the client's own bytes, on every wire;
`serving_tool_key_order`). Until 3.3.3 they were sorted, which changed every agent prompt (13 tokens in a 5.5K-token Pi
turn). Arguments sent as objects (the Anthropic and Ollama wires) still reach the template with sorted keys. `commonTokenPrefix` compares token IDs,
never characters, because BPE boundaries move. `systemBlockEnd` finds where a leading system block ends (for the
system-prompt cache).

### BF16

`BF16.encode` rounds to nearest, ties to even (`(bits + 0x7fff + lsb) >> 16`, which carries correctly into infinity);
a NaN keeps its sign and top payload and is made quiet. Every CPU bf16 writer uses it. GPU kernels reproduce the same
rounding with integer bit operations, so the Metal math mode cannot change it.

### Family engines (Qwen3.8-Flash-Next, GLM-5.3-Flash, DeepSeek-V4.1-Flash, NemoChonk)

#### Overview and files

Every model runs on this engine. `ModelFamily`/`ModelGeometry` read the family and every number from
the file. The parts (folders in section 2: `Family`, `Family/Models`, `Family/Streaming`):

- `FamilyRunner` (shared base) holds the resident wired weights (`FamilyWeights`), the routed-expert slots
  (`FamilyExperts`, below), the Metal kernels (`FamilyKernels`, plus ggml-metal's matrix kernels in
  `GGMLMatrixKernels`) and the command-buffer and MoE helpers.
- `QwenFamilyModel`, `GLMModel`, `DeepSeekModel` and `NemoChonkModel` are the forward passes.
- **Qwen** (`QwenFamilyModel`, the graph of section 3): its kernels are `QwenFamilyKernels` (`qw_*`); keys and values are kept in bf16,
  the rest in f32, about 26 KB of state a token. The n-gram table's rows are read from the GGUF as they are needed.
- **NemoChonk** (`NemoChonkModel`, after llama.cpp's `nemochonk` graph): three residual streams read, mixed and written
  with fixed weights (`nc_hc_*`); recurrent layers whose gated delta rule makes three updates a token on a 64 × 128
  state per head (`nc_gdp_scan`: the decay on the first, the query read on the last); attention layers with one
  key/value head and no rotary positions, each row attending to all its positions up to `index_topk`, else to the
  indexer's top `index_topk` (`index_scores`/`index_select` with a pool of one; ties go to the lowest position, where
  llama.cpp's unstable sort may pick another). Experts are two matrices (up, down) at a latent width
  (`ModelGeometry.expertParts`, `expertInput`): the router reads the block's own read of its input streams, the routed
  experts run on its latent projection and add into latent rows, which are normed and projected back beside the shared
  expert (`moe`'s `sharedInput` and `experts:`). Squared ReLU after a tanh clamp at 16 everywhere. Flash adds its
  selection bias to the router's logits (`routerBiasOnLogits`), Nano to its probabilities. Checked against llama.cpp on
  tiny random models (`family_reference_logits`) and on the real Nano (ROADMAP NC3).
- `FamilyServingBackend` serves each through the same server: one conversation state that continues when a prompt
  extends it (recurrent layers cannot rewind), the tokenizer and template written from the GGUF by `FamilySupport`.
- **Images (DeepSeek).** With the build's vision projector beside the model (`DeepSeekVisionEncoder.find`: a
  `mmproj*.gguf` of llama.cpp's type `deepseek41v`), a request's images are read as DeepSeek's reference reads them
  (`inference/image_processor.py` and `vision.py` in the model's repository):
  - `DeepSeekImage.canvas` plans the picture's canvas (sides in 14-pixel patches, at most 1,024 tokens, a small picture
    scaled up), Core Graphics fits it on grey, and the patches go through the tower in MPSGraph (`DeepSeekVisionEncoder`:
    32 RMSNorm blocks with 2-D rotary positions, then the aligner merging 3 x 3 patches). Its output for the reference's
    own patches matches the reference's rows (`deepseek_vision_reference`, cosine 1.000000 on the real projector); the
    scaling differs from PIL's, so a whole request is close to the reference, not its bits.
  - The template gets the message as text and image blocks and writes one image token per image
    (`normalizeMessages`' `imageBlocks`). `FamilyServingBackend.expandImages` replaces it by the image's span: START,
    each row of merged tokens with a NEWLINE, END. The model's tokenizer has one id for every position of every image,
    so a span gets an id above the vocabulary made from the image's sha256 (`DeepSeekImage.token`). Nothing else had to
    learn about images: the live conversation, saved prompts and tool anchors compare token ids, and Engram already
    treats an id outside its table as the end of a look-back (the reference's dead token).
  - In `DeepSeekModel.run` such a token's row is the tower's (`imageSpans`, set for the prompt's read), its Engram rows
    are zero (the gate then adds nothing), and its experts are picked with the router's image bias
    (`blk.L.exp_probs_b_vl.bias`; a file without one uses the text bias).
  - The tower's weights (about 1 GB) and working memory are borrowed from the expert slots for the encode
    (`NativeServingBackend.withImageRoom`) and given back; images within restored rows are not encoded again.
  GLM reads text only.

#### Prompt slices and waves

Prompts are cut into slices of 2,048 tokens (`FamilyRunner.promptSlice`) and run layer-major in calls of up to
`promptSlices` (m) consecutive slices, fed ones before whole ones, never past a kept point. Each slice uses nearly all
of a layer's experts, so a call reads each routed expert once, not once per slice. `moe(slice:)` still runs each
expert once per slice its rows fall in, so every expert call, kernel and sum is the slice's own (bitwise,
`family_expert_wave`; `family_serving_dial`). A DeepSeek call with fed and whole slices (`forward(_:fed:)`) runs the fed
rows up to the last key/value source as `feed` does and only the whole rows past it: one pass, so the layers up to it are not
read again for the whole slices.

The slice count:

- m = min(4, context / 2,048 rounded up, 1 + reserve / (2,048 × row bytes));
- reserve = min(2.5 GB, memory / 32);
- row bytes are the per-row working floats (GLM 4 (11h + e + 24), DeepSeek with Engram, top-k and candidate rows;
  DeepSeek's Engram key/value is per 256-row chunk); a prompt call's working memory may reach 1.5 GB + (m - 1)
  slices (GLM on 32 GB: m = 3, ~0.7 GB). At load only a one-row step's working memory is reserved (`makeExperts`), so
  the expert pool starts that much larger; each call admits its actual scratch before allocating it.

A prompt of more slices than m borrows the working memory for more (`planPrompt`, at the request's start): as many
slices as the prompt has, up to 16 (32,768 rows: a cancel loses the call it is in), while the extra working memory takes at most half of what the expert pool could hold with
none and leaves it its two-wave floor. Each call's actual scratch is admitted as before (`prepareScratch` shrinks the
pool first, the ledger's limit holds), and `beginDecode` gives the pool its bytes back. A prompt longer than that takes
the fewest calls that fit. Not with `expert_memory` (a fixed pool) or a smaller grouping chosen
(tuning). A cancel goes back to the last kept point, the end of the last whole call,
so a single call keeps none inside the prompt (`synthetic_prompt_loan`, `synthetic_prompt_cancel_resumes`): a call is
layer-major, so no slice in it has every layer until its last layer has run. A point after fed rows (a long DeepSeek
prompt's early slices) is kept with where its fed rows end, and the conversation continues from it only into a prompt
whose next kept point lies at least the model's tail past them, as the cancelled read would have; another prompt
starts over or from a saved one. A cancel during a restore from a saved prompt lets the restore finish and keeps its
state (`synthetic_restore_cancel_keeps`).

An expert runs once per slice its rows fall in (a run), each run's rows and weights at its own offset of one working
buffer per wave (`family_expert_wave`). Consecutive runs go together (`FamilyRunner.runWave`), as many as fit the
slice's working rows and the open buffer's work: one gather, gate, up and down each in one dispatch
(`encodeRowsBatch` for runs above 8 rows, `encodeFewRowsBatch` per smaller count), one SwiGLU, and
`scatter_add_ordered`, which adds each row's runs in run order: per row the kernels and adds one run at a time gave
it (`family_expert_runs_match_single`; ggml's `mul_mm` gives a row the same bits in a dispatch of any size, so 2,048 or
8,192 rows in one change nothing, but a run of 8 rows or fewer takes `mul_mv`, so slices are not merged). On the
model-free bench (`engine-checks --bench-family-prefill`, 2,500 tokens, M2 Pro) it took the experts' products from
about 6,900 dispatches to 800 for a GLM KDA and a DSA layer and GPU time 2.96 → 2.47 s (GLM, with the attention values below) and 8.2 → 6.5 s (DeepSeek). Waves are half the layer's slots. The next wave is
read on another thread while one is encoded and runs (`fetch(keepingLast:)` keeping the slots of the running wave,
after the wave before it finished); encode order, and so the sums, are unchanged.

#### Decode token pipeline

Decode reads a token's missing experts before its layer runs, then runs all of the layer's routed experts in four
dispatches (`FamilyRunner.runExperts`: gate and up of every expert in one, SwiGLU, down in one, and the weighted add
in expert order).

**Router and expert overlap** (`FamilyRunner.overlapsRouting`). Each MoE layer commits its router's buffer, then the
shared expert's, and only then waits for the router: the GPU runs the shared expert while the host wakes, picks and
reads. Decode commits the routed experts as soon as they are encoded: the GPU runs them while the host encodes the
next layer's attention and router. That makes three buffers a decode layer, with the same commands in the same order
(`family_decode_overlap` compares it on and off bit for bit). NemoChonk's router reads the block's input, so its decode commits
the router before the mixer, once a block: the host picks and reads the experts while the GPU runs the mixer (with the next
layer's guess, one buffer) and the shared expert (the next).

**Cancellation.** A forward that throws resets the conversation, so a one-row decode step does not check
cancellation: it finishes (a couple of seconds at most) and the request's check between tokens stops the reply with
the conversation kept (`family_decode_step_finishes_on_cancel`). Prompt passes still stop per layer and per wave.
A draft-verification step finishes too, but a cancel before its drafts are all emitted, or during a wait for reclaimed
memory (up to about 1 s), still loses the conversation. On the model-free `engine-checks --bench-deepseek-decode`
(M2 Pro, `[read µs]` adds the router's top-k and a spin per layer for the reads) it took the GPU's idle time from 8.2
to 0.9 ms a DeepSeek token with no reads and by 2.3-4 ms with 0.3-3 ms of reads a layer: the reads start only after
the router's wait, so only the host's encoding and wake-up are hidden.

**Spinning while the reads run** (`FamilyExperts.spins`). The bench's slept reads
(`1500s`) misled: this process's timers fire about 8 ms late (a 1.5 ms usleep or mach_wait_until takes ~9 ms), so they
were 10 ms gaps, and long GPU gaps alone slow the GPU (spun on a lane, so no timer: 4 ms gaps 100 ms a token, 8 ms 123,
12 ms 150, whether the serving thread blocks or spins). Real reads (a fifth argument, a file on the drive, opened
uncached; `<n>p` reads n expert records a layer as `fetch` does) show the cause: while every thread sleeps in the drive
and the serving thread blocks, the GPU's own time rises from ~100 to 185-208 ms a token; with the serving thread
spinning through the reads it stays at 101-104, and the reads also end sooner. So decode's `fetch` waits by spinning:

- its reads run on the family read scheduler while the serving thread spins on the count done (`FamilyExperts.perform`);
- an awaited guess still being read is spun for, each for up to twice its bytes at the slower drive's measured rate
  (2 GB/s until measured; the GGUF drive's alone without a hot copy, measured with or without one), then blocked;
- prompts block at once, and Low Power Mode blocks too (a core spinning through every read costs
  battery).

What did not help: a shorter spin (1 ms of a 3.5 ms read) keeps most of the loss, and polling the router's buffer
instead of `waitUntilCompleted` makes it worse (GPU 173-196 ms; a thread blocked on the GPU is not the slow case).
That was measured on DeepSeek, whose experts are read from drives. Qwen's and NemoChonk's router waits do spin (`spinsForRouter`, not in Low
Power Mode): Qwen's thread slept twice a layer, and macOS then moved it to the efficiency cores for stretches of a reply, where the host's
work took about three times as long and the GPU stood idle.
User-interactive QoS or a real-time policy for the serving thread and another thread spinning throughout leave it slow
(GPU 185-201 ms). The cause is the GPU's power-saving clock (`engine-checks --bench-gpu-gap`): after about 3 ms fully
idle it steps down to a half or a third and needs about 15 ms of continuous work to come back, while a layer has 1-3
ms. The request keep-alive holds it up, so family decode runs under it (`gpu_keepalive`, below); an earlier bench that
found it no help freed the keep-alive at once. Spinning the committing thread helps for the same reason: the GPU idles
less. Bench, M2 Pro, external SSD, uncached,
blocking -> spinning (same output digests): two records a layer wall 333-348 -> 231-235 ms a token (GPU 188-208
-> 101-104) at 1K-20K, four records 437-450 -> 337-339 ms (GPU 185-195 -> 101-104); the process's CPU time +25-65 ms
a token (one core spinning through the reads).

**Resident experts first** (`FamilyRunner.runsResidentFirst`). Decode also runs a layer's resident experts while the
others are read. `fetch`'s `ready` hands back, once the reads are started, the experts already resident (a guess whose
read ended among them), and `moe` encodes and commits their gate, up, SwiGLU and down into rows of their own
(`expertOutputs`), the rest after the reads into the rows after them. Then `add_weighted_rows_at` adds every expert's
row in expert order, the adds of `add_weighted_rows` (`family_resident_first`, `ggml_matrix_batch_matches_single`).
Bench `early` option, real reads, spinning, same output digests: one record a layer of six 192-211 -> 144-145 ms a
token, two 232-234 -> 205-209, four 336-342 -> 324-329 at 1K-20K; GPU +5-8 ms (a command buffer and three dispatches
more a layer); blocking (SPIN=0), two records 336-356 -> 272-302. Prompts are unchanged: their waves already read the
next while one runs (and a long prompt's first wave is read ahead), so only the first wave's read is exposed, and
where experts are read the reads, likely longer than the GPU work, set a slice's time; not measured, as the bench is
decode only.

#### Command-buffer length and GPU interruptions

Long prompt work is cut into command buffers of at most `FamilyRunner.commitLimit` multiply-adds (`CommandBudget`), committed at points
where the code takes the encoder afresh, because macOS stopped a long buffer when the display needed the GPU
(kIOGPUCommandBufferCallbackErrorImpactingInteractivity). The limit starts at 3×10¹⁰ (`commitWork`, about 17 ms of `mm`
on an M2 Pro) and follows the GPU time completed buffers measure: one longer than 25 ms (`CommandBudget.seconds`: a slower
GPU, or one another app is using) cuts it to fit but not below `commitWork / 4` (`fitted`), an abort halves it (so the retry runs smaller buffers), never below
`commitWork / 64`, and it doubles back when a prompt has been read (`beginDecode`). Buffers past the bound are counted
(`Timing.overBound`; the prefill bench prints them and the longest per run). On the bench (M2 Pro) they are a few a
prompt at 26-43 ms: GLM's four in "layer 0 KDA" whatever the limit (likely kernels the limit does not price, such as the
mixes, convolutions and scan, collect in one buffer), DeepSeek's in expert and dense feed-forward buffers. Growing back
by a quarter instead of doubling did not remove them and let the limit ratchet down on GLM (2,250 -> 4,000 buffers,
GPU 8.6 -> 9.6 s at 7.7K tokens): smaller buffers cost GPU time, not host time (about 40 µs a buffer on the host).
Commit points: between row chunks,
experts and index slices, between GLM's KDA projections and a dense FFN's matrices, and within the latent attention
(`attendWork` per row): GLM's 64-row batches and DeepSeek's chunks are dispatched in slices of rows that fit, on the
eight-heads kernels (bitwise the same as the row kernels; they keep the GPU busy on a slice's few rows). Before, a GLM
attention batch of 64 rows over 2,051 selected rows was one buffer of 95–107 ms on an M2 Pro, its time underrated 5x,
and a 2,465-token prompt failed after both retries when another app used the GPU. On a five-layer GLM-width synthetic
model (2,465 tokens, warm) the longest buffer went 97 ms → 25 ms and prompt GPU time 6.6 s → 3.9 s. Each buffer is
labelled with its step ("layer 23 DSA rows 6144+913"), which a GPU failure names and `/v1/status`-style notes report
with the longest buffer. `synthetic_glm_prompt_buffers` and `synthetic_deepseek_prompt_buffers` read the synthetic
prompt with a buffer at every commit point, at a limit of four steps (no buffer above the limit plus one step) and at
the start limit, all bitwise the same, and through a faked abort and `GPURetry`.

The indexers' scoring and selection (DeepSeek's `index`, GLM's `indexSelect`) grow with the context, so they run in
slices of rows (`FamilyRunner.sliced`), the buffer committed before a slice that would take it past the limit. Slices
are priced per row by `indexWork`: 8 `mm` multiply-adds per multiply-add of index_scores, 4 of the tiled kernels, both about
twice their time. Each kernel is one
dispatch over a slice's rows, the same arithmetic per row (`family_kernels_match_reference` compares them bit for bit
with one row at a time, `family_command_split` the slicing). Before this, DeepSeek's candidate layer ran 256 one-row
candidate_blocks dispatches a chunk and its buffer took 0.9 s at 21K tokens. To verify with a model, read a 20K-token
prompt's reply log line: `gpu_longest_buffer_seconds` should be well below 0.1 s and no longer grow with the context
(it was 0.88 s, "layer 20 attention"; GLM 0.14 s at 7K in "layer 15 DSA").

**Where a prompt's time goes.** The serving thread of a real DeepSeek-V4.1 prompt (M2 Pro, `sample`, 2.5K and 7.3K
tokens) does almost no host work: about 40-50% waits for expert reads, 20-35% for a waited buffer and 20-30% in
`makeCommandBuffer`, which blocks while Metal's queue holds 64 uncompleted buffers (the host has encoded far ahead of
a busy GPU). That last wait counts in `gpu_wait_seconds`, and `expert_wait_seconds` is the serving thread's own wait
for expert reads (`expert_read_seconds` sums every fetch, including the waves read on other threads), so wall less
the two is the host's own time.

**Interrupted buffers and retry** (`GPURetry`). An Impacting Interactivity abort still happens with short buffers when
the GPU is busy elsewhere (Screen Sharing and Safari at 50%). In both engines' command-buffer waits `EngineError.gpu`
tags it `gpu_interrupted` (IOGPU callback errors 14 Impacting Interactivity, 2 timeout, 5 innocent victim, or Metal's
timeout; a hang, a page fault or a process macOS ignores stay `gpu_execution_failed`), and `GPURetry` runs the request
again, at most twice more, after waiting 0.25 s per attempt (`backoff`):

- each attempt starts like a new request (the backend's restore), since a
  half-run slice or decode step has already written its key/value rows and running state;
- the reply tokens produced so far are replayed through the sampler (its draws stay in step; a token that came out
  differently is logged and the sent one kept), and only text past what was sent is passed on;
- replay decodes plainly, one token a step as before, so an exact reply is bitwise the uninterrupted
  one;
- a third interruption is a 503 `server_busy`/`gpu_interrupted`, recorded as the request's `finish`; a request that
  succeeded after retries carries `GenerationStatistics.gpuRetries`, `gpu_retries` in its recent-requests row.

`FamilyRunner.interruptWait` fakes the abort in a waited buffer for checks. A waited family flush checks every buffer
committed since the last one by its own status (`unchecked`; a completion handler may run late), and every forward
pass ends with a waited flush (the head's, or a fed DeepSeek slice's own), so no pass returns over a stopped buffer.
Each forward pass runs in its own autorelease pool, and a GPU failure fails the request (`gpu_execution_failed`)
instead of returning stale values.

**Bounded waits** (`GPUWait`, ROADMAP R2). Every command-buffer wait on a request's path is `waitBounded`: Metal's own
`waitUntilCompleted` (no completion handler, so a buffer and what it binds go as soon as Metal is done, as before),
with its deadline registered with one watchdog thread that sleeps until the earliest deadline it knows of (a wait
opened with an earlier deadline wakes it to look again: `gpu_watchdog_earlier_deadline`). Its bound is
`max(10 s, 20 × work × CommandBudget.seconds / limit)`: `limit` is the work the device ran in 25 ms when last
measured (never above the start), so the product is at least the expected GPU time on any Mac. Waits whose work is
not counted (decode) get the floor; the flush counts every buffer since the last
waited one. A buffer still running at its bound is waited for three bounds
more, so nothing reuses what it writes. If it ends in that time the wait throws `gpu_stalled`: `GPURetry` treats it as
an abort (the budget halves, the request runs again from saved state; three in a row are a 503 `server_busy`). If it
does not, Metal cannot cancel it and its queue cannot be trusted: the watchdog takes the device for lost (`gpu_lost`),
every later wait in the process fails at once without touching the GPU, and `GPUWait.onLost` (set by
`serve --single-model`) exits the process two seconds later, its stuck request with it (the client's connection
closes); the front's scheduler sees the child gone and
starts it again for the next request. Decode's router-signal spin waits for the signal itself, never the whole buffer
(later work in it waits for this host's expert fill): no signal within the bound and `settle` more is `gpu_lost`. No
waited buffer depends on a read in progress (armed experts are released by the waiting thread first), so a slow drive
never reads as a lost GPU. `gpu_wait_bounded` and `synthetic_gpu_hang_recovers` fake late and lost completions (`GPUWait.inject`).
A prompt-cache save refuses to publish a state read after the GPU was taken for lost (`PromptCache`, before it writes
and again before its entry is made; `prompt_cache_save_refused_after_lost_gpu`).

The other waits on a request's path that a drive which stopped answering would hold are bounded as demand reads are
(`ExpertReadStall`: 20 times the bytes' time at the measured rate, or at 1 GB/s where none is measured, at least
60 s), and fail the request with `drive_stalled` (503): the wait for the previous reply's prompt-cache saves
(`PrefixReuseController.drainSaves`; a save still running past its bound fails every waiter at once until it ends,
since the next request must not run beside it), the family start's warm-up batch and a record the hot copy's keeper
copies under the backend's lock (a request takes the lock within that bound), and the two
waits for guessed reads (a pool resize gives up and keeps the pool's size until a later one; a demand fetch
that needs their slots fails). A guess that outlived its bound is not waited for again. Checks:
`synthetic_guess_stall_bounded`, `synthetic_background_read_stall_bounded`.
Not bounded, by choice: model shutdown's joins (`IOScheduler.shutdown`), off any request's path.

#### Expert pool, heat and victims

`FamilyExperts` holds one bank per MoE layer: wired 16 KiB-aligned slots in one pool per record size, each pool
holding the same slots per layer, so DeepSeek's mixed expert types do not all pay for the largest. Missing records are
read with parallel preads, from the hot copy (`HotCopy` in `Streaming/`, below) for the records it holds. Every read runs on the
pool's own `IOScheduler` (`Streaming/`; its job metadata, 2 KiB per admitted job, is charged to a ledger of its own,
not the memory governor's): demand jobs, a hot-copy record on `internalSSD` and a GGUF part on `externalSSD`, up to 64 at
once per drive. Every job is joined before
`fetch` returns or throws, but a primary read that lost to its hedge (below). At load every expert
tensor's shape must match the geometry (gate and up expert width × hidden, down hidden × expert width), else the
model is refused (`model_incompatible`, naming the tensor and both shapes; `family_expert_shapes`).

**Slots.** The pools are one `ExpertSlotCore` (`Streaming/`), one size class per pool, with
`FamilyEviction` as its policy and observer: keys are layer × experts + expert, a pool's slabs are its own (wired,
charged to "family-experts", added and retired at the end, the first one possibly short), and every slot change runs
under the core's lock. A miss reserves its slot (`acquire`, the policy choosing the victim), reads into it, and the
record is found (`resident`, a hit) only once every part of it read (`completeRead(verified:)`); a read that fails or
is cancelled frees the slot in the same transition. Tickets carry a generation, so a read can never publish into a slot
recycled under it (`family_stale_ticket_rejected`, `family_failed_read_never_resident`). The records a fetch returns
are pinned until the next fetch begins, or the one after when that one is `keepingLast`; a guess releases all but the
last fetch's, a limit change all of them (`family_pin_lifetime`). The victim rules below are unchanged: pins and phases
only enforce them.

**Decode: the heat rule.** Within a pool the coolest slot is reused. Each slot's heat grows by one per use and halves
every four passes over the routed experts. The scan compares a cached log2 heat + stamp / half-life (plus the hot copy's
log2 cost share, kept per slot, so a miss does no hash lookup) and computes decayed heat only for slots within rounding
of the lowest, which gives the same victim as a full scan (`family_victim_choice`).

**Prompts: passed records first.** Prompt reads (fetch without `decode`, and `readAhead`, below) take victims first
from `Passed`: empty slots, then records a prompt placed (`scan`, cleared by a decode hit, fill or guess), the largest
key below the one asked (the first read, for `readAhead`), else the largest overall, then the heat rule. A sweep's
coolest record is the oldest, the next sweep's first need, so the heat rule kept nothing across super-slices and a
follow-up prompt flushed decode's records. The nearest passed one is needed last (Belady), which keeps about the pool
less two waves for the next sweep (`family_prompt_read_ahead`).

#### Hot copy and its keeper

Miss counts per record (`FamilyExperts.missed`, 4 per decode miss, 1 per prompt miss) and decode use counts are saved
in the data folder (`family/<GGUF key>/misses.json`, `uses.json`) after each reply and handed to `HotCopyKeeper`. It
copies the most-missed records, then the most used, up to the `hot_copy` size (leaving 20 GB free) to
`family/<GGUF key>/hot/` while the model serves (ranking by uses alone picked records already resident: ~10% of misses
served). Nothing is built before the server listens: a finished copy is opened and attached at start.

`HotCopyKeeper.plan`:

- builds when there is no copy;
- tops up (appends the chosen records it lacks, up to the size, once they reach 1 GB,
  `POST v1/hot-copy {"build": true}` asks, or they have waited an hour: the last experts of a model never come to
  1 GB, and without them a copy is never whole);
- rebuilds (a new payload beside the copy in use, then the index) only when the size is lowered below the copy (space it lent and
  the drive cannot give back yet is not a lowered size; by 10% and 1 GB, or
  with under 80% of its records still chosen); with no room beside it, the copy in use gives back its least-used
  records down to the new size instead (`giveBack`) and serves on; it is never deleted to make room for its rebuild;
- otherwise follows usage in place (`HotCopyKeeper.swaps`, `HotCopy.replace`): each chosen record it lacks (that no
  top-up adds) takes the slot of the same padded size (its size class) holding
  the least-used record not chosen, an empty slot first, when its counts (misses, then uses, the ranking's order) are
  above the victim's by more than a fifth (the 80% the plan once required before a re-rank: two records of similar use
  never trade places). A batch runs a record at a time inside `withIdle`, ends at a request (after the record in
  progress), and swaps read at most `topUpBytes` (1 GB) per hour from the model's drive. A record a token waited for that is
  still in memory is written from there (`copyHotCopyRecord`): no read, so it is outside that allowance. One log line per batch; the
  state's detail says "Following usage: N experts swapped today". The copy stays attached (its read share and `since`
  are not reset; the family pools pick up the new membership at the next request boundary).

**In-place write order** (`HotCopy.replace`, under the folder's `.refresh.lock`): (1) the slot leaves the lookup and
its reads in flight finish (`read` pins the slot until its pread and checksum are done; copies the keeper replaced by
another object of the same payload are `retire`d, start no read, and swaps wait for their reads in flight); (2) the
index is published with the slot empty (key -1); (3) the record is written and `F_FULLFSYNC`ed; (4) read back and
checked against its CRC32; (5) the index is published with the new key and checksum, then the lookup holds it. Every
publication is staged, flushed, renamed over and the folder flushed. A stop before (2) leaves the old key on its
intact bytes; between (2) and (5) the slot is empty (its expert read from the model's drive), so torn or unflushed
bytes are never mapped; after (5) the new key is on verified bytes. A failure after (1) leaves the slot empty, which a
later swap fills. The keeper takes (1) between requests and waits for the slot's reads with no request held, at
most the demand read bound (`ExpertReadStall`); a read that never returns abandons that swap and puts the old key back
(nothing on disk changed). One owner per slot: a slot being changed (`vacate`) belongs to the swap or the give-back
that took it, only that owner puts its key back (`restore(_:owner:)`), and once the index says the slot is empty
nothing goes back into the lookup until a swap has written and verified it; a give-back frees only slots that are
still empty and still its own. Other readers: every process that opens a copy holds its `.attached.lock` shared and
keeps the index it read, so an in-place change (a swap, a give-back) runs only with the copy to itself
(`HotCopy.alone`: its own hold turned exclusive without waiting, and no other process with the payload open, which
also finds an older build; that scan of every process's open files gets two seconds, and no answer counts as open,
since it waits for as long as any process is blocked on a slow drive); otherwise it is skipped, the state says "Another Origami process has this copy open: it is
not changed while that lasts", and a save short of disk asks the next copy. A whole-file rebuild writes a new payload
and needs neither. `origami verify` holds the copy as any reader does, so nothing is swapped under it; a move of the
copy's folder holds `.refresh.lock`; status, doctor and the storage listing read the index through `HotCopy.open`,
where an empty slot is simply not held. Format: the index gains `version: 2` at the first swap (empty slots, key -1, need it); a copy
without `version` is the original form and opens unchanged. This build refuses a newer version (and -1 without one),
so the keeper builds a new copy; an older build reads a version-2 index with no empty slot exactly as before (same
meaning) and refuses one with an empty slot (its keys must be nonnegative), then rebuilds. Checks: `hot_copy_inplace_*`.

**Checksums and durability.** Each record written carries a CRC32 in the index, checked on its first read since the
copy was opened (`HotCopy.read`). A mismatch drops the record for the rest of the run (counted as
`rejected_records` in the keeper's status) and the read takes the same bytes from the GGUF; top-ups and
rebuilds carry over only records that pass. The payload is flushed with `F_FULLFSYNC` before the index is published,
and the index is written beside, flushed, renamed over and its folder flushed, so a power cut leaves the old copy or
the new one. A copy written before checksums (2.x) opens and is read unchecked until it is rebuilt. A dropped record
still counts as held when `copyShare` splits misses between drives, so until the next rebuild the split plans it on
the copy's drive and it is then read, after the failed attempt, from the GGUF's. A read that fails (a drive gone, not a
checksum) stops every read from the copy for 30 s: they fall back at once instead
of retrying a dead drive. The first read after that reopens the payload off the reading thread (same file, first block
read) and the copy is used again; else it waits another 30 s. The store and the keeper are model-neutral
(`Streaming/HotCopy.swift`, `HotCopyKeeper.swift`): the engine gives a `HotCopySource` (a record's bytes and a read of it
from the model's own files), the identity, the ranking, `idle`, `withIdle` and `attach`.

It copies one record at a time on its own thread (writes `F_NOCACHE`), waits while a request holds the engine or the
warm-up runs (`FamilyServingBackend.idle`), and swaps the copy with `attachHotCopy` only then: reads in flight keep
the copy they captured, and a replaced file is unlinked after the swap. A server stopping mid-build waits up to 3 s for
the build to end and remove its `experts.next` (`HotCopyKeeper.stop(waiting:)`); one cut off anyway is overwritten by
the next build in that folder, and while a new place holds an `experts.next` the storage map keeps the old copy
(still read) from being removed.

**Automatic size** (`Streaming/HotCopyCurve.swift`). From the counts and the keeper's own ranking (its `choose` with
no limit), the curve gives, for a
budget, the share of counted expert uses held by the records a copy of that size would really take (the order's
records that fit, skipping the rest), and `full`, the budget where it stops growing. With `hot_copy` automatic the place
passes `auto` (the drive's room above `keepFree`, the copy's own bytes counted, and the model's expert bytes), and the
keeper grows the budget from the starting size in steps of a tenth of the expert bytes while a step adds at least 2%
(a fifth of what the step would add if all experts were used alike: relative to the model, no machine constant; a last
step shorter than a tenth, up to the room, is taken), never past the room, the expert set or `full`. Counts that shift
never shrink a copy (the budget is at least its bytes within the room); a growing budget is reached by top-ups, since a
larger budget's choice keeps the held records. Falling free space only stops it growing: every model sizes it
with `HotCopyRefreshPlan.capacity`, which never puts the budget below what the copy holds, so only a lower `hot_copy`
or a save's give-back (the disk budget, below) makes it smaller. On the
development Mac's counters the curve stops at about 195 GB for DeepSeek (98%) and 125 GB for GLM (97%), so the internal drive's
free space is what limits them. Checks: `hot_copy_curve` (a hand-computed case and
a replay of the counters on the copy each ranking builds), `hot_copy_automatic_size`.

**Status.** The keeper's state (`learning`, `building`, `paused`, `ready`, `off`, `not_needed`, `not_possible`,
`not_connected`, `not_allowed`, `failed`; `not_needed`: the size is automatic and this Mac keeps every expert in
memory once read, `HotCopyKeeper.Place.unneeded`, so each expert is read once after a start and a copy is not built), progress and drive are `/v1/status`'s `experts_from` (`FamilyStatus.expertsFrom`;
`HotCopy.place` sizes and places it, `HotCopy.choices` lists the drives the dashboard offers, one per disk, the one in
use with its own folder). Each finished request's record in `/v1/status` carries `hot_copy`: whether the copy served
reads during it (`ReadsSince` on `expert_hot_reads`), from which the card compares writing
speeds. Checks: `family_hot_copy` (write, top-up, rebuild, stop, read-back, a corrupt record, an index without
checksums), `family_hot_copy_keeper` (the plan rule; background build, pause, live attach, off, a stop mid-build).

**Where reads come from** (`FamilyExperts.Counters`). `copyBytes` and `modelBytes` count the record bytes read from the
copy and from the model's files on every path (demand, prompt read-ahead, decode guesses, warm-up; a hedge's second read
stays in `hedgeBytes`). `lookups` adds the records a guess read before they were asked for to the hits and misses, and
`split` gives memory its hit share and divides the rest by those bytes: `experts_from`'s `split` and each source's
`read_share`. (The old split set `expert_hot_reads`, which counts read-ahead, against the demand misses alone, so once
a grown copy served the read-ahead it showed nothing read from the model's drive.) The request's own thread publishes
these counters into status at most once a second while it runs (`telemetry.boundary` `request`), and the running
request's `phase_counters` split them into `prefill_` and `decode_` lookups, hits and bytes per source. Status's
`expert_cache.shrank` says in one line when and why the cache last gave records back (the governor's budget, memory
outside the model's buffers, the conversation state, or prompt reading's working memory). Checks:
`family_read_counters_after_grow` (counted bytes per source against each file's own read bytes),
`family_status_counters_during_request`.

**Which drive reads a miss** (`FamilyExperts.copyShare`). Per fetch or guess, the GGUF-only misses queue on the GGUF's
drive, and each miss the copy holds goes to the drive whose queue would finish first, latency + (queued + record) /
rate, ties to the copy: the I/O scheduler's own rule (`IOScheduler.earliestSource`), over the reads it has outstanding on each drive plus the batch's earlier records. Each drive's rate and
latency are `Streaming/DriveEstimate`s, a moving average: 1/8 of what each
call that read from it measured, more after a gap (a read stands for the time since the last one), starting from the
drive's measured rate (`DriveSpeed`, else equal) and no latency (what a call's reads took beyond their bytes at that
rate), and settling back to those once the drive has had no
reads for 0.25 s, with a one-second time constant; while a drive is stalled (its
current rate below a third of its healthy rate, below) the split plans with its current rate instead, so the next
records after a stalled read go to the other drive. After 64 demand fetches in a row with no copy-held miss read from
one drive, one is read from it once it is idle (`StarvationProbe`). Notes report
`expert_hot_read_gb` and `expert_gguf_read_gb`.

**Decode overlap counters** (always on; per request as `decode.*` phase counters, since start as status's
`family_overlap`). A: `drive_activity.<drive>.{busy,idle}_seconds.{reads,gpu,other}` and `.bytes.<state>` per drive
(`model_drive`, `copy_place_<n>`; `Streaming/DriveActivity`, from the scheduler's model-drive jobs and each copy
place's reads), by what the serving thread did then: inside a decode fetch or its join (`reads`), waiting on the GPU
(`gpu`), other; `idle_seconds.reads` is a drive idle while the host waits on the others. C: `split.*` (rates,
latencies and planned rates at the request's end) and `held_main_seconds` /
`held_main_copy_sooner_seconds` (copy-held demand records sent to the model drive, and the time the copy would have
saved after its own reads at its live rate). D: `guess.<copy|model_drive>.{issued,used,wasted_bytes,refused_*}` and
`router_to_{issue,complete}_{seconds,count}`. E: `router_to_demand_{seconds,layers}` and `router_to_demand_max_seconds`.
Checks: `family_drive_activity_partition`, `family_overlap_counters_add_up`.

**Hedged reads** (`FamilyHedges`, the race is `Streaming/ExpertReadReplica`). A demand
miss the copy holds (`HotCopy.holds`: present, not rejected, not paused after a read error) is also on the GGUF, so `fetch` races its read (the primary: one copy job, or the GGUF's three part jobs) against a replica of the
same record from the other drive. The replica is submitted, at demand priority, into a lease of the experts' arena
(`replicaArena`: a token's experts at the largest record size, 16 KiB stride, charged to the governor's ledger as
"expert-replica-staging" only at the first hedge, never before) at once when the primary failed, else only when both
hold: the primary is older than its minimum delay, max(50 ms, 2 × record / its drive's healthy rate), and the replica
is expected to end first:
`latency(other) + (outstanding(other) + record) / planned rate(other) < left / min(current rate(primary), ahead / t)`,
where `ahead` is the bytes on the primary's drive ahead of the record and its own when the batch was submitted, `left`
is that capped by what the drive still has outstanding, and `t` the time waited: a read that has not ended in t seconds
is read no faster than ahead / t, so a real stall makes the primary's remaining time grow with the wait, while a merely
late read whose other drive is busier or slower is left alone (on the real models such hedges fired 9–20 times a
session and never won). Rates: each drive's current rate is bytes over busy seconds, both decaying with a one-second
time constant (batches as measured, plus a primary's wait when its hedge fires and the rest of a losing primary's read
when it ends); its healthy rate is the EWMA's running maximum, decaying toward it with a one-minute time constant, so a
slow period of many seconds does not lengthen the minimum delay; a drive is stalled while its current rate is below a
third of its healthy rate (a healthy drive's short-window rate moves within about a factor of two). The 50 ms floor is
five Mach scheduler quanta: a small record's read on a busy machine is no stall. A suppressed hedge is asked again when
the waited-time bound alone would reach the replica's time, or at the next completion. The last 256 decisions (key,
primary, wait, both estimates, fired or held and why, winner, both end times) are in the status as `hedge_trace` under
`prefetch_observations` with `ORIGAMI_FAMILY_PREFETCH_OBSERVATIONS=1`. The wait (`perform`'s spin-then-block loop)
polls the races at every completion and replica wake, and a blocked wait times out at the earliest pending hedge, so
nothing polls when no hedge can fire. The first success publishes. When the replica wins:
- the primary already ended, or every part of it was still queued and the win cancelled them (`primaryDropped`): no
  read can write into the slot any more, so the replica's bytes are copied into it and it is verified as any read's;
- a primary part is still reading: the slot stays its writer's alone. The fetch returns the lease in place (pinned with
  the fetch's records, released when they are), and the slot becomes a demanded, begun guess on the primary's own
  completion group: it lands (verified only if every part read) at the next settle, and until then it is reading, never
  a victim; a later fetch of the key waits for it as for any guess.
A replica that loses is cancelled if queued; a running one finishes into its own lease (the lease's index is reused
only after the read's closure is released). A record whose two reads both fail, or whose failed primary finds no free
lease or a closed scheduler or cancelled generation (no replica could start), fails the fetch as today; its error path waits for every read of the batch before it frees the slots. No lease
free: the hedge waits for the primary. Guesses and read-ahead never hedge. The bytes are the record's whichever drive
wins (the copy's are CRC-checked on a key's first read, the replica's too), so output is unchanged; a hot-copy read
error still pauses the copy for 30 s. A replica-won record counts toward the drive that delivered it and toward neither
drive's rate. Notes: `expert_replicas` (`replica_records`, `replica_winners`, `primary_winners`, `replica_failures`,
`replica_read_bytes`). Checks: `family_hedged_read_*` (both stall directions, primary wins, both fail, what never
hedges, too few leases, a prompt wave with `keepingLast`, late copy reads and a busier other drive, a slow period of the
GGUF's drive); `evictionMirrorMismatch` (checks only) compares the phases
`FamilyEviction` mirrors with the core's.

#### Next-layer guess and read-ahead

**Decode guess** (`guessesNext`). Decode guesses the next MoE layer's experts, on both models
(`FamilyRunner.guessesByDefault`). GLM-5.3 had it off while the policy
counted resident hits (a third of its guesses went unused); with the policy below, 200 decode tokens on an M2 Pro with
a hot copy had a third fewer demand misses and took about 10% less time less the drive's slow seconds (two
interleaved runs each), replies identical. Its guess routes on the next layer's own mix and norm, which costs a little
GPU time (about 2 s per 200 tokens).

- `moe(next:)` runs that layer's router, in the same waited buffer (Qwen behind the shared expert and NemoChonk behind the
  mixer, in a buffer the pick does not wait for), on `next.input`: that layer's own FFN mix and
  `ffn_norm` of this layer's post-attention streams (GLM `hcPre`; DeepSeek the next attention's mixes and collapse,
  mirroring its FFN's lag), not this layer's input.
- While this layer's records are read (`fetch`'s `reading`; else once its experts are committed and the guess has ended),
  `FamilyExperts.prefetch` reads the guessed top-k that are not resident, behind the layer's own reads on each drive, as
  prefetch-priority jobs on the pool's scheduler (`reads`, the drive mapping of demand): a GGUF record's gate, up and
  down as three jobs as `fetch` reads them, at most as many running per drive as a token has experts, demand first, one
  FIFO for guesses and read-ahead (`guessDepth`, checks and tuning, reads only the best N not resident).
- The guesses' victims are never the last fetch's slots (the only ones GPU work may still use: everything earlier
  finished at the router's wait), a slot reserved, being read or pinned, or a guessed record already resident. A guess enters
  with almost no heat (first to go unless asked for).
- `fetch` cancels guesses not begun that it does not ask for (`cancelQueued` drops their queued jobs), promotes the ones
  it asks for to demand and awaits those still read (one that fails or is cancelled after the fetch adopted it is read by
  the fetch as a miss, `family_adopted_guess_cancelled`), waits for the others still read when it finds no victim (a `keepingLast` wave has no slot to
  spare), and counts a used guess as the miss it saved. A fetch that fails forgets the records it never read;
  `resident` leaves out records still read. A guess that cancels itself (deadline) after it was
  kept is forgotten like a failed read and counted as cancelled, never left marked resident over a slot it did not
  fill (`family_prefetch_self_cancelled_landing`). A guess part the scheduler cancels while queued read nothing and
  cancels its guess the same way (`family_prefetch_queued_cancel_rereads`).
- `FamilyPrefetchPolicy` (always on) decides which guessed
  reads start. Per layer it keeps each guess rank's hit rate and the time from a guess to the layer's real router
  result (running means that weigh a new observation at least 1/16). Until a layer has four such observations, at
  most two guessed records are in flight; after that, up to the experts per token, a rank whose hit rate is below 0.6
  is declined, and so is a read whose queue alone would pass that time (it would begin only after the router; a
  read that begins before it saves what it has read by then). A queued guess that has not begun by that time is
  cancelled. Measured on DeepSeek-V4.1 decode (M2 Pro, 25.77 GB limit, hot copy): the rule "queue plus read time"
  admitted about 300 guesses in 200 tokens; "queue alone" admits about 11,000, 80% used, +7% bytes a token, and
  decode took 12% less time (125 s against 142 s for 200 tokens, the external drive's slow seconds left out, three
  runs against two). A rank's hit rate counts only guesses of experts not in memory at the guess (the ones a read is
  for; resident hits made the later ranks look better than their reads were): with the 0.6 bar, 200 decode tokens
  waste 24 GB of reads on DeepSeek-V4.1 instead of 40 GB, and 27 GB on GLM-5.3 instead of 42 GB, at the same speed
  (`family_prefetch_policy_scores_absent`).
- After a memory cut (the ledger refusing optional growth) guesses and read-ahead go on, only without growth: a guess
  that would need a new slab takes a slot that already has one instead, by the same victim rules (`Passed` first for
  read-ahead), and is refused only when none is free; a queued guess keeps its slot (dropping it frees no memory). So a
  cache cut by the governor still reads ahead inside its smaller size (`synthetic_read_ahead_under_pressure`,
  `family_prefetch_allocated_fallback`). Live pressure (the ledger's `optionalReadsAllowed`) does not stop them either:
  skipping a read into a slot the pool already has frees nothing and costs a demand read later (measured on GLM at
  22.5 GB, where macOS reports pressure often: the 7.7K-token prompt took 138–151 s with them refused, 132 s without).
  A refusal for a slab is counted as `memory_refused_live` while pressure is live (`family_pressure_prefetch_floor`).

The bytes are `fetch`'s, so replies are bitwise the same (`family_expert_wave` decodes with and without the guess;
`family_expert_prefetch`). Notes: `expert_prefetches`, `_used`, `_late`, `_cancelled`, `_read_gb`, `_wasted_gb`,
`_recall`, and `_issued_by_rank` / `_used_by_rank` (also `/v1/status` `expert_cache` `prefetch_issued_by_rank` /
`prefetch_used_by_rank`): per rank in the guess (0 its best), reads begun (cancelled ones included; they sum to
`expert_prefetches`) and those the next decode fetch of the layer asked for (a used guess), so one run shows which
ranks pay for their reads.

**Prompt read-ahead** (`FamilyExperts.readAhead`). A prompt call of `FamilyRunner.readAheadRows` rows or more
is expected to use nearly every expert of the next MoE layer: `PromptReadRows.minimum`
( at most 0.1% of a layer's experts unused under evenly spread routing; GLM 8 of 288: 246
rows, DeepSeek 6 of 384: 439). It changes only which reads are issued and when, never the output. So once only its own last wave can still run (after the wave before it
finished, or right after the only wave's fetch), `moe` calls `FamilyExperts.readAhead` for the next layer's first wave
(experts 0 ..< its slots / 2): `prefetch`'s reads and GPU-safe victims, but heat 1, no decode guess or recall, and its
bytes counted in `expert_read_gb`. The drive then works through the last wave, the next attention and shared expert.
DeepSeek passes `next` only below `through` (a fed pass's last layer has no feed-forward), and neither model passes a
prompt's `next` into the last layer (it reads only its last row's experts, below), so nothing is read ahead there.
A MoE layer no MoE layer comes right before is read ahead too (`FamilyRunner.readsAcrossLayers`): a call's first one
from the call's start (`forwardPass`, beside the layers before it and its attention), and NemoChonk's after layers
without experts (8 of its 29 MoE layers) from the MoE layer before them, whose `next` then names that layer for this
read only (a long call runs no router guess). Before, each of them read its first wave while the GPU waited.
Notes: `prompt_read_ahead`, `_used`, `_late`.

**A prompt's last layer** (`moe(keepRows:)`). A prompt forward's last layer (GLM's and DeepSeek's is MoE, and its
state is written in the mixer half) feeds only the head's last row, so `moe(keepRows:)` reads and runs only the
experts that row picks, each over all its rows and per slice as before: that row's bits are the same, the other rows'
sums unspecified, and about 1/(MoE layers) of a prompt's expert reads go (`family_expert_wave`). Not in decode (one
row) and not by `promptTail`/`feed` for GLM: a fed group and a forward slice are two passes, which would read every
layer's experts again for the last slice.

#### Warm start

After the hot copy attaches, `serveFamily` has `FamilyServingBackend.warm` fill the empty slots on a utility thread
from `uses.json` (most used first, then key) with `FamilyExperts.warm`:

- `fetch`'s reads (hot share or the GGUF's parts) in batches of a token's experts, lowest slot first, never
  evicting;
- each pool keeps two waves' slots (2 × min(experts, slots / 2)) empty for the first prompt;
- records enter at heat 1, not `scan`, as no miss, the most used stamped last (the heat rule drops the least used
  first).

`prepare` and the governor's trim set `warmStop` and wait on the `warming` group (at most one batch) before touching
the model; it never resumes (`family_warm_start`).

#### State lending and the memory governor

The conversation state is allocated before the expert slots are sized from what is free, and the state lends the room
it does not hold yet to the slots:

- The per-position buffers (GLM latent, index key, gate and pools; DeepSeek compressed latent, index keys and ratio-2
  raw rows) hold `stateCapacity` positions: 4,096 for an empty conversation; the whole context on disk or with
  `expert_memory`.
- The pool is today's budget (the whole context's state counted) plus the state not held.
- `reserveState` (the serving backend before a continue or restore: prompt + min(max_tokens, 1,024); `forwardPass`
  when rows would pass the capacity) fits an empty conversation and otherwise grows to max(rows rounded to 4,096,
  twice the capacity).
- To grow, the pool gives up the added bytes first (`FamilyExperts.setLimit`: per-pool limits split as at start, at
  least two layers' experts per token; guesses cancelled or waited for, records past a limit forgotten, slabs of at
  most 64 MiB wholly past it released; raising allocates nothing). Then each buffer is reallocated (GPU buffers may be
  committed whole, so lazy pages would lend nothing) with its old bytes copied, a buffer at a time. A smaller state
  returns its bytes after. At position 0 (a new conversation or a restore) no row is live: the old buffers and their
  charge go first and nothing is copied, so a shrink needs no headroom and a growth only the difference; a refusal
  leaves capacity 0, and the next request allocates.
- The state's physical admission probes without reserving. While the charged owners fit but the footprint does not
  (released pages not reclaimed yet), it waits (`ReclamationWait`, about 1 s), then again with the pool at its floor,
  before it refuses. With live rows the wait ignores cancellation, and a refusal leaves the old state whole
  (`family_state_resize_admission`, `family_second_conversation_after_long_one`).
- A demand expert slab denied the same way (and a prompt wave left with no slot) waits once as well, then tries again,
  instead of failing the request. Every physical admission probes before it records the footprint as overhead, so a
  denial never counts released pages as lasting overhead (`family_expert_slab_waits_for_reclaim`).

Kernels touch rows below the position only and buffers are bound at encode time, so replies are bitwise the same
(`family_state_loan`; status reports the held state and the pool's limit; the plan preview counts the whole state).
`stateLock` is held while the buffers are replaced and while `stateParts` reads them: `/v1/status` reads the state's
size on its own thread while a request runs.

**The memory governor** (`MemoryGovernor`, section 8) holds the expert pool. `serveFamily` makes a ledger
(`memory_limit`, else `OrigamiPlan.automaticMemory`; floor max(3 GB, RAM/8), OrigamiPlan's) holding the dense weights and
working buffers, the held state (moved by `reserveState`) and each expert slab while allocated.

- The pool's slots are counted for its most (`poolMaximum`: `expert_memory`, else the ceiling less the whole state,
  plus the state lent), and its limit is `poolTarget` = min(that, budget − weights − working − state).
- The budget starts where free memory would sit at the floor, so a busy Mac starts small instead of being refused.
- A trim lowers the limit at once when no request holds the engine. Otherwise (the target reads state the request may
  be reallocating) it does so at the next MoE layer's start (`fitIfTrimmed`, after the router's wait: only the shared
  expert, which holds no slot, may still run, no fetch runs, and the wave size is read after it) or at the request's
  end.
- A request's start, or the next MoE layer once the target is 256 MB above the limit, regrows it to `poolTarget`
  (`fitExperts`) after the governor raised the budget, so a long reply squeezed early does not keep its few slots.

Residency only changes, so replies are bitwise the same (`family_memory_governor`, `family_expert_wave`).

#### Matrix kernels and numeric notes

Matrices use ggml's `mul_mv` kernels for up to 8 rows or widths under 64, else `kernel_mul_mm`, which stages weights
and activations as half (bfloat for BF16) where decode accumulates in f32. So a prompt row and the same row decoded
differ slightly, and an activation above 65,504 becomes infinite in a prompt, as in ggml. Both libraries compile with
safe math (ggml-metal's own default is fast math; safe math measured as fast). The converter's quantizers are
`GGUFQuantize` (Q8_0, Q2_K, Q4_K, ggml's arithmetic order). The kernels are listed in section 7 (Family engines'
kernels).

#### DeepSeek prompt tail and Engram layouts

**Prompt tail** (NUMERIC). The layers after the last key/value source (V4.1: 21-39 after 20) read earlier rows only
through its compressed rows and their own windows. So only the last `promptTail` = 1 + (layers - 1 - source)
(window - 1) rows (2,414) before a kept point (a saved mark, the prompt's end) need them: the last row needs the last
layer's window of inputs, each layer's inputs the window before, and the decode rings one row less
(`deepseek_prompt_tail` traces it row by row and finds it tight). A whole slice that ends earlier is `feed`: every
layer before the source, then the source's window and compressed rows only (`attention(kvOnly:)`). Later layers'
rings keep stale rows only outside every kept row's reach, and saved states are byte copies at their marks, so a
restore equals the run that saved it. Slices keep their places (rounding the cut down to a slice adds no expert read),
so a segment shorter than 2,048 + 2,414 rows reads bitwise as before.

**Engram layouts.** DeepSeek's Engram reads three GGUF layouts:

- Unsloth's one `per_layer_token_embd` table (`ple.*` keys, offsets running on across the layers, one `engram_gate`
  weight);
- vcruz305's `blk.N.engram_embd` per layer in a ggml type (`engram.*` keys, offsets from 0 per layer, `engram_wkv` and
  the gate's two factors `engram_q` and `engram_k`, no source-layer keys: a layer with `attn_compressor_kv` is a
  key/value source, one with `indexer.attn_q_b` an index source);
- DwarfStar's I8 rows (`e4m3_e8m0_32_row264`: 256 E4M3 codes and 8 E8M0 scales, decoded to bf16-rounded floats as its
  reader does; no offsets, so each layer's buckets are summed from its primes; `engram_q_norm` and `engram_k_norm`).

The gate weight is the product of the two factors (`DeepSeekModel.engramRowBytes`, `decodeEngramRow`).

#### Quality dial

Prompts run exact. `FamilyRouting.select` keeps the top k as it scans the scores (score descending, the lower index
first on ties, the order the normaliser sums in; the full sort only for `substitute`, which needs the whole order):
3–3.5 µs a row with the router's weights, where the full sort took 15–19 µs on an M2 Pro
(`family_routing_partial_top_k` compares it with the sort). A prompt splits its rows over the performance cores
(`FamilyRunner.performanceCores`, 64 rows a lane at least), gathered in row order. Decode applies it with the dial
(section 6): experts per token, tail skip, and, as every miss is late here, `skip` drops the experts not in memory but
the heaviest, while `substitute` runs the resident expert with the best selection score in each one's place. A
conversation continues only from exact rows or rows of its own level. GLM and DeepSeek offer `exact`,
`dynamic` and `fast` (`QualityDial.offered`): `fastest`'s late-miss skip drops every expert not in memory but the
heaviest here, which broke GLM's answers even when gated to confident tokens, so GLM runs `fastest` as `fast`. DeepSeek
gained nothing from the plain knobs, so its `dynamic` runs the `dynamic-fastest` knob set and its `fast` the `fastest`
one (`QualityDial.runs`); ungated, that slipped once in 14 tasks.

#### Checks

- Model-free: `family_kernels_match_reference`, `family_routing_dial`, `family_serving_dial` (stub model),
  `family_template_thinking`, `family_expert_pools`, `family_expert_prefetch`, `family_hot_copy`,
  `family_command_split`, `ggml_matrix_kernels_match_dequantized`, `gguf_quantize_round_trip`, `model_family_geometry`
  (hostile headers too), `deepseek_prompt_tail`.
- With a model:
  `ORIGAMI_FAMILY_GGUF=<gguf> ORIGAMI_FAMILY_REFERENCE=<folder> engine-checks --only family_reference_logits`
  (the folder holds `<name>.tokens.json` and `<name>.logits.json`, full logits or
  llama-server's top log-probabilities; `ORIGAMI_FAMILY_PROMPTS=a,b` picks prompts, `ORIGAMI_FAMILY_DECODE` the
  greedy decode after the first (default 16), `ORIGAMI_FAMILY_EXPERT_GB` the expert-slot budget).
- Converter: `ORIGAMI_CONVERT_GLM=<FP8 or BF16 folder> engine-checks --only family_converter_real` converts layers
  `ORIGAMI_CONVERT_LAYERS` (default 0,3) and checks them.

### Family engines: the features above the forward pass

#### The model's hooks

A model (`FamilyModel`) gives three hooks:

- `stateParts(at:)`: its conversation state at a position as byte ranges of its buffers: rows only ever appended up to
  the position, GLM's recurrent and conv state and DeepSeek's window ring whole;
- `restored(_:)`: the position and DeepSeek's token history;
- `memory`: dense weights and working buffers, the expert pool and its slots, the routed experts, the longest context.

#### Saved prompts

With these hooks, saved prompts go into `PromptCache` (section 9). A slot holds `FamilyStateFile`'s `state.bin` and `state.json`: the tokens and every byte under one
SHA-256 (with the level of a non-exact save), read straight into the buffers and checked before use.

`FamilyServingBackend` saves these states, each at least 512 tokens, synchronously at the slice boundary:

- the end of the system prompt, found under any template as the prefix the prompt shares with its system messages and
  a placeholder user turn (also the part a changed system prompt shares with an earlier one);
- where the chat's next prompts leave this one (`sharedEnds`), found under any template by rendering the chat with a
  placeholder reply (a tool loop's next call) and with a user message after that (kind `turn`, which stays while a tool
  loop's later ends replace each other). The point also stays in memory (`ToolAnchor.sharedEnd`), beside the tool-call one;
- the whole prompt with its last logits, unless such a point is saved within 64 tokens of its end (`fewRows`), also over an entry for the same tokens when the request read any of them: a
  turn continued live can reach a prompt another server read whole, in other steps and so other bits, and a restart
  must continue what this server replied from (`family_glm_serving_restore_matches_live`).

A read that is cancelled or stopped keeps the rows it finished as the conversation in memory, saved like any other one when a
request leaves it or the server stops.

It restores the longest saved prefix when a prompt does not extend the conversation in memory. Before that restore it
saves the conversation it leaves (prompt and reply rows, no logits; only exact rows of a request that saves). That
save, the whole-prompt save and the save at a stop name the longest regular entry the conversation extends
(`PromptCache.extended(by:)`, `writeState(replacing:)`) as their preferred victim: a free slot or the same prompt's
entry is taken first, so the earlier save stays while there is room (an edited last message still finds it); with
none free, the conversation's own earlier save goes before any other conversation's entry. It skips the save when the
new prompt also starts with that entry (a regenerated or edited turn restores it).

A save splits the prefill slice there, so prompt rows on either side may run other kernels than an unsplit prompt
(rows of 8 or fewer use the decode kernels): family replies are NUMERIC as before.

#### Status, settings and the hot copy's size

- `FamilyStatus` answers `/v1/status` and `/v1/plan` in `StatusSource`'s fields (memory split, experts held, context up
  to the model's maximum, drives, saved prompts).
- `memory_limit` sizes the expert slots (`FamilyRunner.makeExperts`, `expertBudget(within:)`).
- Chat commands reach the engine through `PromptKeeper`.
- The hot copy is automatic when the GGUF is on another drive than the data folder: it starts at half the routed
  experts' bytes, at most 40 GB and the drive's free space less the copy's 20 GB keep-free
  (`HotCopyKeeper.Auto.familyStart`), at least 20 GB, and grows from the usage curve (`HotCopyCurve`, under the hot copy above). On the model's own drive it is `not_possible`, never built. It is built and grown while serving
  (`HotCopyKeeper`, above).

#### Low-bit expert variants

`FamilyExpertVariant` pairs a family GGUF with another GGUF's routed-expert banks (`model add <experts.gguf> --base`):
`GGUFSource.withExperts` points the covered layers' `ffn_{gate,up,down}_exps` tensors at the other file (absolute paths,
`GGUFSource.url`) and records its parts in `expertFiles`, which enter `FamilySupport.key`; everything downstream (record
sizes, size-class pools, the hot copy, counts, saved prompts) follows the tensor table and that key.

#### Context on disk

`FamilyRunner.mappedBuffer` maps a file per per-position buffer (`MAP_SHARED`, unlinked at once) as a GPU buffer.
`contextFile` decides from the per-position bytes (`context_on_disk`, else more than `OrigamiPlan.contextRoom`: half of
what the budget leaves beside the dense weights, the working buffers and the smallest expert pool, since a growing state
copies its rows beside the old ones), and `FamilyStatus` reports it as a paged context.

The files count as held state (`FamilyRunner.countsFileState`, `positionStateBytes`): the GPU driver keeps a bound
buffer's pages in memory whole while it works, so slots planned as if the files took nothing push them out and every
token pages them back in (seen as `gpu_wait_seconds` far above `gpu_seconds`, and as `process_pageins` rising while a
reply is written). When the model would not start with them counted, `makeExperts` plans again without them and the
context is left to macOS's paging. Between requests, and while a prompt is read, the driver lets the pages go and macOS
shows them as reclaimable file memory: `MemoryGovernor.free` takes them off the free memory growth goes by, and between
requests off what cuts go by too.

In memory, a state that cannot grow in place (`reserveState` denied with live rows) goes through its saved state:
the conversation is saved, the buffers are allocated once at the new size and the save is restored. Only a state that does
not fit once is refused, and the refusal names `context_on_disk true`. A reply that outgrows its state while it is
written still needs both copies.

---

## 5. The life of a request

1. The network queue accepts the connection (64 request connections plus 2 for health and status) and parses it
   (`BoundedHTTPRequestDecoder`); a worker, one per connection, takes it from there and a disconnect cancels the request.
2. The worker checks the host and origin, translates the body (`WireTranslation`, `ServingRequest.parse`), answers a chat command
   without the model, and waits for the generation slot.
3. `FamilyServingBackend.prepare` waits for the previous reply's saves, encodes the prompt, decodes its images and fits the output
   budget.
4. The backend continues the conversation in memory or restores the longest saved prefix, reads the rest of the prompt in slices
   (section 4, Prompt slices and waves), then decodes a token at a time until EOS, length, a stop string or a tool call's end.
5. The final frames and usage go out, the saves are queued, the slot is released and the request record is written.

### Arrival, parsing and the queue

`LocalHTTPServer` accepts on `127.0.0.1` only. The network queue (`origami.http.network`, serial) owns every
connection and its `BoundedHTTPRequestDecoder`, an incremental HTTP/1.1 parser with fixed limits (section 10). A body
over the JSON structure bound reserves four times its length from the server's ledger reservation for large bodies,
or gets a 503. Every request also takes a share of a body pool sized for `bufferedRequests` (4, 2 at 256K): its
structure bound × 64 while it is read and parsed, four times its bytes and headers once it waits for the slot; a full
pool answers 503 "Request buffers are busy; retry in a moment". Each connection then runs one work item on
`origami.http.work`, from routing to the last byte.

The worker checks the `Host` header (loopback names only) and the `Origin` (section 13), bounds the JSON structure and
nesting before parsing, and routes. A completion request goes through `WireTranslation.chatBody` (Anthropic, Responses
and Ollama bodies become an OpenAI chat body) and `ServingRequest.parse`, which validates messages, tools, images,
thinking fields and sampling (section 10). A whole last user message `origami <verb>` is a chat command and is
answered without the model (`ChatCommands`).

Only one generation runs at a time. The slot queue is FIFO except that a person's message goes ahead of an agent's
tool turn. A streamed request whose turn has not come, or that arrives while the model loads, gets its response
headers at once and a `: keepalive` comment every 2 s.

### Prepare

`FamilyServingBackend.prepare` holds the backend lock for its steps:

1. wait up to 30 s for a predecessor still unwinding;
2. refuse fast mode where `allow_fast` is false;
3. encode the prompt (`ServingPrompt`, `TokenizerStack`);
4. decode and expand the images (`PromptImage`);
5. clamp the output budget to the room the prompt leaves (a prompt that leaves none is refused in Anthropic's
   wording);
   then wait for the previous reply's prompt-cache saves;
6. take an admission token, retired exactly once by `run` or `deinit`.

### Restore and prefill

The longest prompt-cache entry whose token ids (and images) are a prefix of the prompt is restored, unless the conversation in
memory already is one; the rest is read in slices (section 4). What a restore checks is in section 9.

### Decode, sampling and streaming

**Sampling** (`Sampler.swift`). `SamplingParameters` holds temperature, top_p, top_k, min_p and presence_penalty;
`sanitized()` maps NaN, infinite or out-of-range values to the neutral value. `ReferenceSampler.masses` works on the
CPU in Float32 over the whole vocabulary: logits minus the presence penalty for every generated token; temperature 0
returns the argmax (lowest index on ties, no random draw); otherwise divide by temperature, top-k by threshold value
(ties at the threshold kept), a softmax with the max subtracted and a sequential sum, top-p in (mass descending,
index ascending) order keeping the token that crosses the threshold, then min-p relative to the top mass. `next` draws
one uniform from `SplitMixStream` (SplitMix64, 53-bit doubles) and inverts the running CDF. The sampler is `Codable`,
so its random state is saved with the conversation. With no `seed`, the backend draws a random 64-bit seed.

**Tokens and text.** Sampled IDs are appended up to the output budget; one of the model's EOS tokens
ends the reply and is neither appended nor forwarded. The tokenizer's delta holds back an incomplete UTF-8 sequence,
and the streamed text never retracts: the decoded text must extend what was already sent. `ReplyText` gives each step
the whole reply's decode without decoding the whole reply: with a byte-level decoder and no space clean-up
(`TokenizerStack.decodesBytewise`), the text up to the last token where it
ended in a whole character is kept and only the tokens after it are decoded, which is exact because those bytes start
a fresh UTF-8 sequence and the decoder adds nothing between tokens; another decoder decodes the whole reply each time.

**Stop strings** (`StopSequenceFilter`). At most four non-empty stops of up to 128 Unicode scalars. If the reply
opens in reasoning, text passes untouched until `</think>` (holding back 7 scalars so a split tag is still seen); after
it, the earliest match of any stop wins. Otherwise the filter holds back (longest stop − 1) scalars, so no partial stop
reaches the client.

**Thinking budget** (`ThinkCloser`, all three models). When thinking would leave less than max(1024, 15% of `max_tokens`), at most half
of `max_tokens` rounded up, for the answer, or passes a requested thinking budget, the driver forces the model's own early-exit sentence and `</think>`
through as tokens, so the reply still ends with an answer (`usage.completion_tokens_details.reasoning_closed_by`:
`answer_room` or `budget`). It does the same, `repetition`, when the block repeats itself word for word: its last 512
tokens or more equal those just before them at one distance up to 4,096 (a per-distance run count, 4,096 compares a
token). A model caught in such a loop wrote it until the budget (2026-12-02: 709 s, 41% of 8,215 thinking tokens
repeated, the single generation slot held throughout).

**JSON mode** (`JSONMode.swift`). `ServingRequest.responseFormat` holds a `JSONGrammar` compiled at parse time from
`json_object` (any object) or a JSON Schema (unsupported keywords are a 400 naming them; nodes with no finite value
are pruned, so every reachable state can still finish). Each request that asks for it gets a `JSONConstraint`, which
the decode loop consults through two calls: `masked(logits)` before the sampler (refused tokens at -infinity, so
temperature, top-k/p, min-p and penalties act on the allowed tokens; greedy stays deterministic; no allowed finite
logit is a `json_mode` error) and `accept(token)` for every token the reply takes, sampled or forced. Without JSON
mode the constraint is nil and neither runs. `JSONAcceptor` is a pushdown automaton over the reply's UTF-8 bytes
(byte-level tokens can end inside a character or span several JSON tokens); strings check UTF-8, escapes and
surrogate pairs; `anyOf` branches that begin alike run side by side. It bounds what a reply can run on with: 32
levels of nesting, about 32 characters a number with at most two exponent digits (every number fits a double), and
whitespace runs of 2 + 4 x depth bytes. The mask: `TokenizerStack.jsonVocabulary` maps each token to its bytes once
per loaded model (byte symbols back to bytes; added tokens are control tokens JSON never takes) and builds a byte trie;
a mask is a depth-first walk of the trie pruned where the acceptor dies, cached per acceptor state (a state is
`Hashable`). With thinking on, the constraint waits for `</think>` (sampled or forced by `ThinkCloser`) and allows
the two newlines after it, which `ServingThinkSplitter` drops; otherwise nothing may precede the value. With tools
allowed, the reply may begin with the family's tool-call opener (`ToolCallGrammar.open`, matched byte by byte, its
control token included) and is free from there. Once the value is complete only the end-of-turn tokens are allowed.
Nothing of the constraint enters saved state.

**Output parsing** (`ServingStream`). `ServingThinkSplitter` separates reasoning from content; `ToolCallSplitter` parses
the served family's tool-call grammar (`ToolCallGrammar`, chosen by `LocalHTTPConfiguration.family`) as one state
machine: Qwen's `<tool_call><function=NAME><parameter=P>…</parameter></function></tool_call>`, GLM-5.3's
`<tool_call>NAME<arg_key>P</arg_key><arg_value>…</arg_value></tool_call>` and DeepSeek-V4.1's `<｜DSML｜ calls>` block
of `<｜DSML｜ invoke name="NAME">` elements with `<｜DSML｜ parameter name="P" string="true|false">…</｜DSML｜ parameter>`.
It streams string parameters as escaped JSON fragments, coerces other types through the declared schema
(`SchemaInference`; DeepSeek's `string=` decides for an untyped parameter: `false` is parsed as JSON) and emits a call only after its
closing tag (Qwen and GLM: the block's; DeepSeek: each invoke's, several per block). A block the grammar cannot read (a
repeated parameter, a block left open) becomes the reply's text and the reply finishes with its usual finish reason;
the splitter reads on, and streamed calls are indexed by the calls started, so a later call gets the next index. A
streaming client has already received the broken call's start and partial arguments, which cannot be taken back. The grammars' tags differ, the
events do not, so every wire carries every family's calls the same way. The family templates render a request's tools,
tool calls and results themselves (`family_tool_template_round_trip` renders the real ones and parses the call back).
DeepSeek's template writes `\n\n` between untrimmed content and its block, so the content sent leaves the model's
`\n\n` before `<｜DSML｜ calls>` out (`ToolCallGrammar.separator`, held back like a partial opener). `WireWriter` turns the resulting OpenAI-shaped deltas
into the client's wire format (section 10). A turn that ends (not by `length`) with neither text nor a call, inside a
think block never closed or after an empty tool-call block, answers with its reasoning as the content
(`ServingStream.finish`; `usage.completion_tokens_details.empty_answer` is `reasoning`, or `nothing` when there was
none, also in the request log).

**Cancellation.** `executor.shouldContinue` is the request's cancellation flag, set when the client disconnects. It is
checked at every layer, prefill tile and expert batch boundary, inside window consumption and GPU submits, in PLE row
waits and after 20 ms of waiting for the router signal. GPU joins are not cancelled (they are bounded by the
command's length and by `GPUWait`), so a cancel takes effect within one layer in decode or one 256-row tile in prefill; every `defer`
joins in-flight commands before state is dropped.

**Time limit** (`origami_time_limit`, seconds from arrival; `ServingRequest.deadline`). The engine checks it at
the token boundary where `max_tokens` ends a reply (a token sent, not yet read) and end the reply there with finish
reason `length`, the conversation kept as `max_tokens` keeps it. At a prompt slice's start it fails the request
as a cancel does (the conversation keeps what was read) with 408 `request_timeout`, the front's answer to a request
that outlives its deadline. `synthetic_time_limit_keeps_conversation` compares a cut reply and its follow-up with the
same reply cut by `max_tokens`.

### Finishing and saving

The response ends before the saves run (section 4, Saved prompts); the next request, `origami save|prompts|forget` and shutdown
wait for them.

Usage reports prompt, cached (`usage.prompt_tokens_details.cached_tokens`) and completion tokens. With `request_log`
set, `RequestRecorder` writes one JSON line for the request (section 10).

### Images

```mermaid
flowchart LR
  A["image_url part (data: or http/https)"] --> B[PromptImage: header with ImageIO, sha256]
  B --> C["smart_resize: multiples of 32, 65,536–1,048,576 pixels"]
  C --> E["PromptImage.expand: one image_pad → rows/2 × cols/2 pads; RoPEPositionMap"]
  E --> D["patches(): decode, 16 × 16 patches in 2 × 2 merge-block order, for images prefill still reads"]
  D --> F["QwenVision (MPSGraph, fp32)"]
  F --> G["the features replace the image_pad embeddings"]
```

`PromptImage` accepts a base64 `data:` URL or an http(s) link fetched with an ephemeral `URLSession` (within a minute,
at most 24 MB, non-2xx refused, no redirect from https to http); `file://` and local paths are never read, so a sandboxed
app cannot read files through the server. A link's host must be public (`PromptImage.checkHost`): every address it
resolves to is refused if loopback, private (10/8, 172.16/12, 192.168/16, fc00::/7), shared (100.64/10), link-local
(169.254/16, fe80::/10), site-local, multicast or unspecified, also inside IPv6 (IPv4-mapped and -compatible, NAT64,
6to4), before the fetch and again for every redirect target; after the fetch the address each connection reached
(`URLSessionTaskMetrics`, skipped only through a proxy, which resolves the name itself) is checked once more, since a
name can resolve differently the second time. A refusal is a 400 with code `image_link_refused`. Images are bounded
before they are decoded: as many as the context can give the smallest image's 64 tokens, formats PNG, JPEG, HEIC,
GIF, WebP and TIFF, at most 2²⁶ (about 67 million) source pixels, and their files at most 768 MB in all (32 links of
24 MB). `PromptImage(data:)` reads only the header (size, orientation) and hashes the bytes; `patches()` decodes the
pixels later, only for the images prefill still reads, and at most 32 of those a request (`checkDecoding`, code
`too_many_images`), so a long chat's earlier images, inside its restored state, do not count. Decoding applies EXIF orientation and draws over white in sRGB; the
resize follows transformers' `smart_resize` (sides to multiples of 32, scaled into 65,536 to 1,048,576 pixels; the
checkpoint would allow 16.8M, far more than an 8K context holds). An image becomes (h/32) × (w/32) tokens, 64 to
1,024. On the reference test image the patches equal transformers' bit for bit (`prompt_image_preprocessing`).

`QwenVisionEncoder` runs the tower in MPSGraph float32 from the projector's GGUF: a linear patch embedding, interpolated position
embeddings, 2-D rotary, 27 pre-norm blocks, a 2 × 2 merge and an MLP to the model's width. It is NUMERIC against the reference tower.

The tower and its working memory (about 1.1 GB at 4,096 patches) are borrowed from the expert cache for the encode:
`NativeServingBackend.withImageRoom` lowers the ledger budget, trims the cache and restores the budget afterwards if the governor did
not move it meanwhile. Only images whose tokens the prompt read
still reaches are encoded.

Every image token is the same `<|image_pad|>` ID, so token IDs do not identify an image. Each image gets an `ImageKey`
(its first token and the SHA-256 of its bytes). The timeline and the in-memory frontiers carry the keys of the images
they hold, prompt-cache entries a digest of them (nil for text, so text entries are unchanged), and reuse needs the
keys to match as well as the IDs.

---

## 6. Expert streaming

This subsystem turns "layer L needs experts E" into exact record bytes in GPU-visible memory as fast as the drives allow; section 4
describes it (Expert pool, heat and victims; Hot copy and its keeper; Next-layer guess and read-ahead). It never changes a byte:
every source of a record (the model's file, a hot copy, a hedge replica) holds the identical record. Everything but the quality
dial therefore changes timing only and is **BITWISE**.

**Scheduling.** `IOScheduler` has two queues, `internalSSD` (the hot copy's drive) and `externalSSD` (the model file's). Each
has limits on concurrent reads, admitted jobs and admitted bytes, each with a share reserved for demand: prefetch never runs on the
reserved worker and never takes the reserved jobs or bytes, and demand is dispatched first. Cancellation never makes a
destination reusable before its writer stops: a running `pread` finishes, and the completion callback (which publishes or frees
the slot) runs before the job's admission is released and before `join` returns.

**When a drive fails.**

| Event | What happens |
|---|---|
| The model's own drive leaves | `ModelDrive` (`Streaming/ModelDrive.swift`, one per model, `FamilyWeights.drive`; every `ExactFile` of the GGUF's parts is opened with it). A read or `fstat` of a model file failing because the device is gone (`fstat` on the descriptor fails, or ENXIO, ENODEV, EBADF, ENOENT, ESTALE or EDEVERR, which a drive being unmounted reads with while `fstat` still answers; a vanished device's dead vnode reads EIO, or short, and fails `fstat`; EIO with `fstat` intact is a bad block, not this) marks the drive away, with one log line. From then on every read of its files fails at once with `drive_away` (clients get `drive_stalled`, 503): no read waits for the 60 s bound again. Memory contents and the hot copies keep serving; `/v1/status` says `degraded` with the reason (`ServingStatus.driveAway`). |
| The model's own drive returns | Reads (fast-failing) and a timer every 5 s, off the reading thread, open each file again by its path. A file is accepted only if it is the one first opened: same size and modification time (s and ns), same inode when the volume UUID is the same (the device number may change on a replug, J37), and the same SHA-256 of 64 KiB from the middle of the file, taken at its first open. Once every file passes, all descriptors are swapped at once (under the drive's lock, each file's `Mutex`), the generation bumped, the status cleared, and one line logs "returned after N s". A reader still on an old descriptor sees its read fail, and reads its whole range once more on the new one; a range is never filled from two descriptors. `F_NOCACHE` is set again by the same open. An old descriptor is closed when its last holder lets go. Nothing is reloaded. A file that differs (another checkpoint mounted at the path) is refused: the drive stays away and the status says which file and what differs. The front's own `degraded` (it sees the drive unmounted, without reading it) clears when the drive is mounted again; a first reopen is tried as soon as a read finds the drive gone. Checks: `model_drive_returns_family` (full requests), `model_drive_swap_never_mixes` (six readers, 100 swaps, a reader held in flight across each). |
| The hot copy's drive fails a read | Every read skips the copy for 30 s (straight to the model's file); the first read after that reopens it off the serving thread. A record failing its CRC32 is dropped alone. |
| A demand read hangs (no second source) | After `max(60 s, 20 × bytes / the drive's measured rate)` (`ExpertReadStall`) the request fails with `drive_stalled` ("the model drive stopped answering"). The hung reads are joined on a thread of their own; their slots stay `reading` (never evicted or retired), leave the lookup, and are freed by the next fetch after the reads return. |
### Quality dial

`QualityDial` (`Sources/OrigamiEngine/Streaming/QualityDial.swift`) is family-neutral: a level name maps to five
plain knobs, `expertsPerToken: Int?` (nil = all routed), `tailSkip: Double?` (share of the routed gate mass),
`tailSkipMissesOnly: Bool`, `lateMiss: .wait | .skip | .substitute` and `confidentAbove: Double?` (nil = every decode
step uses the others). A family backend reads the request's dial
(`ServingRequest.quality`, `GenerationDriver.generate(quality:)`) and applies what it supports (`FamilyRouting.select`). `exact` must stay the unchanged path, and `validated()` refuses impossible knobs.

Decode rows of a non-exact dial carry their own timeline epoch. The named knob sets are `exact`, `dynamic`, `fast`, `fastest` and `dynamic-fastest`
(`QualityDial.levels`; `dynamic` and `dynamic-fastest` are `fast`'s and `fastest`'s knobs with `confidentAbove` 0.9);
settings files store these names. Every model offers the same ladder (`QualityDial.offered`): `exact`, `dynamic`,
`fast`, and `fastest` only on Qwen and NemoChonk; listings, `quality_levels`, the plan, the dashboard and the chat command show only
those. Every name is still accepted: `LocalHTTPServer` maps a request's dial (named, sticky or the default) with
`offered(by: configuration.family)` to the knobs the family runs (`QualityDial.runs`: `dynamic-fastest` runs as
`dynamic`, `fastest` on GLM as `fast`, DeepSeek's `dynamic` and `fast` as `dynamic-fastest` and `fastest`), and
usage, `X-Origami-Mode`, `/v1/status`, the request record and the log line name it with `name(family)`, the level on
that family's ladder; custom knobs pass unchanged. Timeline epochs come from the knobs (`signature`), not the names.
`QualityDial.aliases` maps `faster`, the name of `fast` before 3.1.8, to `fast` wherever a level is named
(`origami_mode`, a `-<level>` model id, settings, chat commands).

A dial with `confidentAbove` is dynamic: `step(after: logits)` gives one decode step's dial from the distribution the
token just produced was sampled from: the other knobs when its top-1 probability (`topProbability`, the softmax
maximum, computed in Double) is at least `confidentAbove`, else exact. The previous token's confidence stands in for
how hard the next one is, so a reply decodes fast through easy runs and exact where the model hesitated, within a
sentence too. The backend sets `routing` before each decode forward. The dial is
NUMERIC as a whole: all its decode rows carry its timeline epoch (signature `…-c<p>`), exact steps included. Teacher forcing measures it from the model's own
distribution at each step, as a free reply would.

Tool calls decode exact at every non-exact level: once a reply opens one, the decode loop switches to exact for the
rest of it (`routing = .exact`), so a call's name and
arguments are the model's own. `TokenizerStack.toolCallOpeners` holds the openers the vocabulary has as one token
(`<tool_call>` for Qwen and GLM-5.3, `｜DSML｜` for DeepSeek-V4.1, whose `<｜DSML｜ calls>` opens with it, and older
DeepSeeks' `<｜tool▁calls▁begin｜>`), so the check is one integer compare a step; a vocabulary with none of them
looks for the markers on the reply's tail (`QualityDial.opensToolCall`). The switch does not wait for the request to
declare tools and does not start at the first token: prose keeps the level's speed, and the opener itself comes from
the step before it (non-exact when the knobs applied), which the opener's fixed spelling tolerates. The rows keep the
request's timeline epoch (its earlier rows are not exact), and the statistics' `exactFrom` (the request log's
`exact_from`) is the first reply token decoded exact.

Measuring a level: record exact's replies and token IDs once (`origami_return_tokens` puts a reply's token IDs in its
usage), then per case run a free greedy reply at the level and a teacher-forced one (`origami_teacher_tokens`: the
decode scores its own greedy pick at each of exact's tokens, then continues from exact's token;
`usage.origami_teacher` reports positions, agreed and the first difference). A teacher-forced reply is not saved
(as `prompt_cache_policy: no_store`): its tokens are exact's, not the level's.

### Invariants

- One producer per key; a destination is never reused before its writer has stopped, even after cancellation.
- Prefetch never takes demand capacity (the reserved worker, jobs and bytes per drive).
- A replica never writes into a slot the primary owns; a replica win is pinned until GPU completion.
- Every source of a key returns identical bytes. All placement policies, hedges, races and copies are BITWISE.
- Lock order: race → scheduler → ticket; callbacks and wake-ups run outside the scheduler lock.

---

## 7. Metal kernels

### The engine's kernels

Two libraries, and Qwen's own kernels beside them (`QwenFamilyKernels`). `FamilyKernels` compiles with safe math and precise functions; its kernels are
f32, deterministic for a given Mac and macOS, and follow llama.cpp's glm5-next/deepseek41 graphs without being
bit-identical to them (`family_kernels_match_reference` compares each with a CPU reference to about 2e-4). Every kernel
takes a row count, so a prompt slice and a decode row run the same code.

| Kernel | What it computes |
|---|---|
| `rms_norm`, `layer_norm` | RMSNorm of each row, optionally weighted; LayerNorm with weight and bias (the DSA indexer's key norm) |
| `l2_norm_heads` | L2 normalisation of each head vector (KDA's q and k) |
| `hc_prepare` | mHC: from a row's 24 mixes, `pre`, `post` and the 4 × 4 combination made doubly stochastic by Sinkhorn (sixteen threads a row, one per element, the row and column sums read by SIMD shuffle in the one-thread order; `family_hc_prepare_matches_previous`) |
| `hc_collapse`, `hc_expand`, `hc_mean`, `hc_broadcast` | the four streams into one input (`pre`), back out with the residual (`post`, `comb`), their mean for the head, one row into all four |
| `swiglu` | `silu(min(gate, limit)) * clamp(up, -limit, limit)` (limit 0: no clamp) |
| `kda_conv`, `kda_gate`, `kda_scan`, `kda_out` | KDA: causal width-4 conv with SiLU and its carried state; the per-channel decay `lower * sigmoid(exp(A_log)(f + dt_bias))`; the gated delta rule over the tokens (256 threads per head and 32 value columns); RMSNorm of each head times the output gate |
| `kpool_pool`, `index_scores`, `index_select` | DSA's indexer: pooled keys over each `pool` cached rows, every pool's score per token (ReLU-weighted head dots, -inf where not yet visible), the top pools plus the newest tail, deterministic on ties (a radix select of the threshold, then each simdgroup counts and writes its segment of entries, read a lane an entry, at the slots the segments before it filled; `family_index_select_matches_previous` holds it to the earlier one-writer bisection's output) |
| `window_select`, `ring_select` | the last `selected` rows up to each token; DeepSeek's sliding window in its ring buffer |
| `candidate_blocks`, `apply_block_mask` | DeepSeek's two-level top-k: blocks ranked by their best visible entry (the newest block pinned in, staged in device memory so any length works), then scores outside the kept blocks set to -inf |
| `attend_scores`, `softmax_rows`, `attend_values` | latent attention over the selected rows of one shared KV row per token (two KV buffers may be joined), softmax with an optional per-head sink logit |
| `attend_scores_heads`, `attend_values_heads` | the same scores and values with one thread per head as well, for up to 8 token rows (decode: one row left the GPU mostly idle); each sum in the same order, bitwise the same as the row kernels |
| `attend_scores_heads8`, `attend_values_heads8` | the same with eight heads a thread, taken where the heads divide by 8: a cached row is read once for eight sums instead of once a head (DeepSeek decode: 0.31 ms to 0.05 and 0.16 ms a layer; `family_attention_heads8_matches_heads`); values take four columns a thread and stage 64 rows' indices and probabilities in threadgroup memory (GLM's prompt attention values 0.56 → 0.20 s a DSA layer at 2,500 tokens) |
| `rope_tail` | RoPE on the last `rope` values of each vector as adjacent pairs, forward or inverse (DeepSeek rotates its output back) |
| `engram_gate` | DeepSeek's Engram: normalised dot of a stream with its looked-up key, a signed-sqrt sigmoid gate, the value added in |
| `gather_rows`, `scatter_add_rows`, `permute3`, `copy_rows`, `copy_int_rows`, `fill_int`, `sigmoid_inplace`, `scale_inplace` | moving and scaling rows: one expert's rows in and its weighted output back, axis swaps, plain copies and fills |
| `scatter_add_ordered` | a prompt's group of expert runs: each output row's runs added in run order (the adds of one `scatter_add_rows` per run, bitwise) |
| `add_weighted_rows` | decode's routed experts: their outputs added into the row with their weights, in expert order (the adds of one `scatter_add_rows` each, bitwise) |

**Batched products.** `GGMLMatrixKernels.encodeBatch` runs up to 128 matrices of one quantized type and shape in one
dispatch: `kernel_mul_mv_batch_<type>_f32` gives each matrix a threadgroup layer that runs exactly what
`kernel_mul_mv_<type>_f32` runs for it, with its weights reached by GPU address from a table (`origami_mv_table`; the
slabs are declared with `useResource`), so the matrices may sit in different buffers. It needs argument buffers tier 2
(every Apple GPU) and up to 8 rows; otherwise `FamilyRunner.mmBatch` encodes one dispatch per matrix, the same bits
(`ggml_matrix_batch_matches_single`). Decode uses it for a layer's routed experts (8 per GLM layer: about 2,200
dispatches and 720 small buffers a token became 180 dispatches), GLM's absorbed per-head products (64 heads, twice per
DSA layer) and DeepSeek's grouped output projection. A prompt's expert runs take two twins that give each matrix its own
input and output offset: `kernel_mul_mv_rows_<type>_f32` (`encodeFewRowsBatch`, runs of one count up to 8 rows) and
`kernel_mul_mm_batch_<type>_f32` (`encodeRowsBatch`, runs above 8 rows, each its own row count; `kernel_mul_mm`'s body
as `kernel_mul_mm_impl`, a threadgroup past its run's rows does nothing).

**Profile.** `engine-checks --bench-family-prefill <glm|deepseek> [tokens] [runs] [fine|layer]` reads a prompt through
the engine's own prompt path on a few layers at the real model's widths (zero experts in a sparse file; `nemochonk` and
`qwen` read the GGUF `ORIGAMI_BENCH_GGUF` names); with a profile
argument, `FamilyGPUProfile` gives each run of one kernel class its own timed compute encoder (counter samples at
encoder boundaries), and prints GPU seconds, dispatches, host seconds and weight bytes by class. The commands and
buffers are unchanged, so the output is too.

`GGMLMatrixKernels` is ggml-metal's quantized matrix code (llama.cpp's commit in its header), for weights in any of
23 ggml types against f32 activations: `kernel_mul_mv_<type>_f32` for up to 8 input rows (the float types add `_4` and
`_short` variants by width) and `kernel_mul_mm_<type>_f32` for more, ggml's 64 × 32 simdgroup tiles with weights and
activations staged as half (bfloat for BF16). The changes from upstream are tagged `// Origami:`: rows past the matrix
are never read and partial tiles are stored a value at a time, so an exactly sized buffer is safe at any output
count. `ggml_matrix_kernels_match_dequantized` compares every type on both paths with `GGUFQuant`'s CPU dequantization
(mul_mv to 2.3e-7 relative, mul_mm to 9.2e-5 with half staging). The library compiles with safe math, not ggml-metal's
default fast math: on GLM-5.3 Q4_K (a 316-token prompt and 16 decoded tokens, two runs each) both took 23.5 s of GPU
time, and safe math came closer to the reference implementation (logit cosine 0.9976 against 0.9950).

---

## 8. Memory

### The ledger

`MemoryLedger` is reservation accounting, not an allocator. Every allocation of note (expert slabs, workspaces,
attention pages, checkpoint arrays, HTTP buffers, the vision tower) reserves first, under a category, and releases
exactly once. Reservations are bounded by `ceiling − transientMargin` (the plan's cap). The **usable budget** is a
separate, movable target below that: the expert cache sizes itself to it, and `MemoryGovernor` lowers and raises it.
Lowering it releases cache slabs; it never refuses another owner's reservation. Most Metal buffers carry their
reservation as an associated object, so the charge lives exactly as long as the GPU resource. `checkAdmission`, called
at execution boundaries, asks the governor for an early check when free memory is below the floor or the footprint is
above the budget; it never fails a request.

### Planning a start

`OrigamiHost.current` probes the GPU (`ModelContract.validate(device:)`), reads physical memory and Metal's recommended working set.
`OrigamiPlan.automaticMemory` is what Origami takes without a `memory_limit`, `OrigamiPlan.memoryCeiling` the most a limit may set. A model
that cannot start even at the largest limit this Mac allows is refused with "this model does not fit this Mac at this context", the
limit and what would fit (`FamilyRunner.beyondThisMac`). The dense weights, working buffers and conversation state come off the
budget first; the rest is expert slots (`FamilyRunner.makeExperts`, `expertBudget(within:)`).

### The governor

`MemoryGovernor` runs on its own utility queue, woken by a 2 s timer, by macOS memory-pressure events and by boundary
pokes (at most one check per 0.25 s). Each check computes an absolute target from this process's reservations and the
free memory now, so repeated checks do not compound:

- fresh swap-out by anyone: target ≤ budget − swapped − 1 GB, so a cut follows the size of the signal (memory held
  above the new budget goes back to macOS, and optional growth stops at once); a swap signal within 10 s of the last
  cut means the pressure persists, and that cut is taken from what is held: ≤ min(budget, reserved) − swapped − 1 GB.
  Persistent swapping therefore walks the budget down as before, at most one 2 s settling interval later, each later
  cut returning at least 1 GB until the minimum;
- a critical pressure event: ≤ reserved − 3 GB; a warning: ≤ reserved − 1 GB;
- free memory below the floor: the budget that leaves free memory at the floor + 0.25 GB;
- never below the minimum to run.

If the target is at least 0.25 GB below the budget and the governor is not settling (8 s after a shrink, 2 s while
swap is fresh, never on a critical event), it lowers the budget and calls the runtime's trim, which shrinks the expert
pool by what is reserved past the budget and releases (and unwires) cold slabs at once. Automatic mode
has rules of its own, below. An explicit `memory_limit` is the cap and the
start; after a cut, the cut's target is the level that held, and that 20 s regrowth stops there (a cut that takes
nothing, its target at or above what is reserved because the model has just loaded, holds no level and stays out of
the history: the budget returns to the limit once the pressure is over). Under the user's own limit the held level
lifts to the level its cuts left (`MemoryHistory.kept`, `regain`) after 40 s of calm with half the floor free.
After 40 s with no
pressure, fresh swap or overrun, while free memory is at least the floor + 2 GB, the governor raises that level by half its gap to the ceiling, at least 1 GB and at most the free memory above
the floor + 1 GB (`MemoryGovernorPolicy.raised`), full or not (caches refill slowly), and again every 40 s while that
lasts, up to the ceiling (14.7 → 24 GB: five raises, 200 s; it was nine, 360 s); a new cut starts it over from its
own level; fresh pressure
within 40 s of a growth doubles the waits (`recoveryBackoff`, at most twice), and each 120 s stable halves them again
before the next raise. A level the Mac cannot hold stays down: each raise is cut again, and short free memory stops them.

Two ledger flags gate optional work. `optionalGrowthAllowed` (new slabs: cache growth, the family pools,
startup preparation) closes on any distress and reopens after 20 s quiet (×2 per backoff step; automatic: 10 s).
`optionalReadsAllowed` closes only while pressure is live:
an elevated level, a swap relief, a hard-ceiling overrun or (automatic) short free memory at this check, or a cut still
in its 2 or 8 s settling window (`optionalReadsPaused`). In between, read-ahead and guesses run at the width the current
budget gives them: they fill slots of the cache that budget already holds, so they cannot raise reserved bytes and cannot
by themselves cause the next cut (`memory_live_pressure_reads`). Each request's counters
`memory_refused_live` and `memory_refused_below_target` (with `_seconds`: refusals of one cause under 2 s apart joined)
show what pressure still refused. It logs at most one line per 10 s; a change
held back by that limit is never lost: it merges with the next change in the same direction ("budget 24.1 GB -> 17.1 GB
in 2 steps"), prints at once before a change in the other direction, and otherwise prints at the first check 10 s on.

**Automatic mode** (`MemoryGovernorPolicy.automatic`) follows what the other apps leave: `reserved + free − floor`, which does
not move when Origami's own memory does. *Down*, to that figure, when free memory stays more than 1 GB (`dip`) under the
floor for 4 s, at once under half the floor, or when macOS warns or fresh swap appears; so a cut is as large as what the
others took. A warning with the floor still free costs 1 GB after 4 s (critical: 3 GB at once), and no such cut follows
another before that one has left the caches (30 s at most). A second swap within 10 s of a cut costs what was swapped and
1 GB of the budget, not of what is held, which is little just after a load. Its floor is three quarters of a limit's
(`WiredMemoryPolicy.automaticFloor`: 3.2 GB on a 32 GB Mac, 2.4 on 16) since 3.7.0, which on the replay below adds another
0.8 GB (20.2 held, 4.9 squeezes an hour, under 2 GB free for 0.6% of the time). *Up*, after 10 s without any of these, to all of it but 1 GB
in one step, by the least room seen in those 10 s; in the first 30 s of a load that found little free memory, after two
calm checks to the level this Mac kept lately. Otherwise the history has no say in it; only the brake does: a cut within 120 s of
a growth keeps the budget at that cut's level for 5 minutes (10, then 20 when it happens again; an hour without a cut
forgets it). Until 3.6.0.2 the start was learned from two weeks of memory use and growth after a cut was held to 1 GB an
hour. Both rules replayed on eight days of one 32 GB Mac's memory (a sample every 1.6 s, 68 h with a model loaded, other
apps as recorded): 13.6 GB held on average before, 19.5 GB now, 11.0 and 18.9 GB in a load's first five minutes; about one
squeeze an hour before, 4.6 now, each cheap (about 15 GB an hour read again); free memory under 3 GB for 0.9% of the time.
Checks: `memory_automatic_follows_free_memory`, `memory_cut_fits_the_signal`, `memory_start_regrows_at_once`. A request
reports "memory was cut by …" against the budget the cuts began at, until it is back there or for 5 minutes after the last
cut, and only when it also waited for a drive. `recovery_target_bytes` is what free memory allows now.

**The memory history.** Each check also feeds `MemoryHistory` (`<data_dir>/memory-history.json`, per Mac model and
memory size): the least `reserved + free − floor` per 10 minutes, and every trim's target. `origami tune --memory` tries the
level it gives (the 10th percentile of the minima of the last 14 days and, with three trims or more, at most the 20th
percentile of their targets), `limitAdvice` and `kept` below read the trims. The user's `memory_limit`
always starts at itself: history never lowers it, so one evening of pressure (other jobs at once) cannot slow the
next two weeks. Within a session it keeps its ceiling, the level that held after a cut and the 1 GB raises back up.
A measured limit also follows **the level this Mac kept lately**
(`MemoryHistory.kept`, `MemoryGovernor.kept`): each squeeze (cuts within 60 s of each other) leaves the level half way
between the budget it began at and the budget it ended at, which rises 1 GB an hour since, in 0.5 GB steps; the least
of them caps the start of a load and every regrowth (`MemoryGovernorPolicy.step`'s `kept`), and is what
`recovery_target_bytes` reports there. After a cut the budget returns to that level in one step once 40 s were quiet and
half the floor stays free after it, without the 2 GB to spare that a raise past it asks for. So a level macOS cut is tried again an hour or two later, not a minute later, a
squeeze is forgotten within hours, and the dashboard calls the budget short only under 85% of `recovery_target_bytes` and
1 GB below it (`SlowedBy.reduced`).
Trims are written to the file at once, each with the
ceiling in force (the limit, measured or automatic cap): a trim counts against a ceiling only if it happened under that
one or a lower one, so cuts under a higher limit tried earlier never pull a lower one down. Trims from files written
before the ceiling was recorded count only in automatic mode, never against `memory_limit` or a measured limit. The
same rule filters the advice's count and the kept level.
`MemoryHistory.limitAdvice` speaks only when the trims below a `memory_limit` fell on three calendar days or more in
the 14 days (`MemoryHistory.days`; many on fewer days are a bad evening, not this Mac): their 20th percentile, plus
the limit's margin over its budget, rounded down to 0.1 GB and never above the limit, is the suggestion, in
`origami status` and in
`memory_learned.limit_advice` (the dashboard's memory line). A file for another Mac starts over; the
dashboard's Reset deletes it.

**The measured limit.** `origami tune --memory` saves `memory@<model>@<context>` in tuning.json. Without
`memory_limit`, a serving model whose own entry is current (`Tuning.memoryAdvice`) serves with its fastest limit exactly
as if it were `memory_limit` (the ceiling and start, cut on real pressure, held and probed) when that limit is within
2 GB of the automatic ceiling or above it. A lower one is only where the budget starts (`Tuning.memoryStart`, from
3.3.9): the model loads with the automatic ceiling as its limit and the governor holds the budget at the measurement
as it holds the level a cut left (`MemoryGovernorPolicy.init`'s `start`), so it passes it only after 40 s quiet with
memory to spare (free memory at the floor plus 2 GB), half the gap a step and never more than is free, and gives it
back on pressure or swap. A search made while another app held half the Mac (a second local model: 11.6 GB chosen on
a 32 GB Mac on 2026-12-15, where a hand-set 25 GB held 23.5 GB that night) then no longer holds Origami down until
the next search. `memory.recovery_target_bytes` is the measurement, or where the budget has grown to. It is stale
(`SelfTuning.memoryStaleness`), shown but not applied, for another Mac, memory size, model or context, or past
`recheckAge` (90 days). Cuts below it do not make it stale (until 3.3.4 cuts on three days did, and loads then started
at the learned budget): the kept level above answers them. `Tuning.memoryLine` says which rule is in force: the startup
log, `origami status` and `memory_learned.in_force` (the dashboard's memory line).

**Trims during a request.** A trim can arrive at any moment. The rules that keep a request alive:

- A trim runs from any thread under the slot core's lock; busy and pinned slots stay.
- Every demand path waits for a slot (`expert_slots_busy`) instead of failing, because a trim can leave every
  remaining slot briefly busy; only 30 s in which no read lands fails it.
- Admission checks at boundaries only ask the governor to trim; they never throw.

---

## 9. State and persistence

### The prompt cache

```
<context_dir>/                                   default <data_dir>/prompt-cache; must be private to this user
    <epoch16>/                                   one per model, engine arithmetic and settings (see below)
      .lock                                      flock held by the server that owns this folder
      origami-epoch.json                         marker: model, family_key, context, version, build (the tool's);
                                                 arithmetic, canary, builds[], refused? (PromptCanary's)
      index.json                                 {epoch, entries{slot: Entry}, read}   flushed, renamed over
      system-blocks.json                         token IDs of the last 8 system blocks
      entry-0 … entry-(R+11)/                    R regular slots + 12 system slots, 0700
        state.bin, state.json                    the state's bytes; its tokens, quality level and SHA-256 (`FamilyStateFile`)
```

`PromptCache` keeps R regular entries, 8 at 8K and `prompt_cache_entries` above (3 to 8, default 3), plus 12 slots for
system prompts, so one-off chats cannot evict a harness's system prompt. One reply saves up to three regular images
beside the pins of two kept sessions; it saves where its turn starts, then its conversation, then its prompt, so with
one free slot the prompt's image survives and `keep` can pin it. An image takes up to
`PromptCache.entryDiskBytes(context)` (1.0 GB at 32K, 3.5 GB at 128K, 6.8 GB at 256K for a full context; written pages
only, so a shorter prompt takes less). Changing R moves the system slots: at start, entries outside their pool's slots
and slot folders past the last slot are removed. An
`Entry` records the token count, the SHA-256 of the little-endian Int64 IDs, the last use, its kind (`system`,
`turn` or none), an optional name and pin, how often a request started from it (`restores`), a mark of the `read` counter at its last use, and a digest of its images.

**Epoch.** The folder name is 16 hex digits of
a SHA-256 of the arithmetic digest, the model's key, the tensor table, how many slots the context keeps (8K has its own
number; every larger size shares one folder) and the state's precision (`familyEpoch`, `familySettings`). The
arithmetic digest (`ArithmeticDigest.family`) is a SHA-256 over the sources that can change a saved
state's or its logits' bits, so builds that change none of them share a folder. `scripts/arithmetic-digest.py` writes it and lists
each covered and left-out path with why.
`arithmetic_digest_current` fails, naming the command, when a covered file changed since. In: `CExactIO`, `Core` (bfloat16, exact reads, the state files), `Formats` (weight decoding, ggml matrix
kernels, record layouts), `Models` (tensor locations, layout, geometry), `Conversation` (the canary's probe), `Family` (kernels, forward passes, the state's format), `QualityDial` and `FastLateMissSkip` (which rows are exact). Out: the command-line tool, `Serving` otherwise,
`Memory`, `Planning` (sizes), the shared `Streaming` read and copy code, and in the folders above the files
that only wait for, retry or keep the GPU busy, read, cache, rank or count expert records, download, refuse or re-bind
models, turn text into token ids (saves are keyed on the ids), profile or trace, and `PromptCache` itself. A format
change cannot pass as compatible: `FamilyStateFile`'s layout lives in a covered file.

**The canary** (`PromptCanary`, `PromptCache.settle`). The digest cannot see a compiler's or macOS's changes, so a folder
is verified, not trusted: its marker (`origami-epoch.json`, beside the tool's model and build fields) holds the
arithmetic digest, the SHA-256 of the bits of a fixed probe run on the real model from a
cold state, and the builds that reproduced it: each the executable's SHA-256 and the macOS build
(`PromptCanary.build`), so a macOS update (another Metal compiler and drivers) proves the canary again once. No probe
runs at load unless it protects something: a new or empty folder (no saved entry) is this build's at once, its marker
listing only it and no canary; the build writes the canary later, while idle (`PromptCache.canaryWhenIdle`, looked at
by the server's own 200 ms loop): once something is saved there, after 120 s without a request, never while a request
or the warm-up holds the engine, a hot copy is being built or memory is under pressure. That probe runs under the
engine's lock as a request would, and a request arriving stops it at its next layer step or token (`ServingGate.waiting`
through the engine's cancellation); it runs again at the next idle spell. A build that had no such spell (an agent's
back-to-back turns) writes it at its stop instead, after the last request and save (`canaryAtStop`: SIGTERM, an
unload, Ctrl-C), so the next build can still check its saves. A build that finds saves without a canary yet
cannot check them: it saves in its own folder and says so once. Only a folder with saves and a canary that does not
list the running build keeps the cache closed (no index read, nothing written or removed, saves off) until the runtime
runs the probe, after the start-up preparation and before routing counts are kept, the warm-up or any request; the log,
the load progress and `/health`'s `note` say "checking this build against the saved prompts' canary" meanwhile
(`ORIGAMI_TEST_CANARY_AT_LOAD=1` runs it at every load, for the real-model check): it reads 8
fixed ids on a reset model (16 rows: the prompt's dense matrix kernels, above 8 rows; most experts still get fewer
than 9 rows) and 2 decode tokens, hashing each step's logits and the final state's bytes, with the decode
uses left out of the usage counts (`FamilyServingBackend.canary`). The ids are ordinary text tokens of every vocabulary
(100 to 31,999), never through the template (`PromptCanary.familySize`). Equal: the build
is added and the folder opens ("saved prompts: this build was checked against the folder's canary in N s"). Different: one WARNING line,
nothing of that folder is restored, written or removed, and the build saves in its own folder (`PromptCanary.ownFolder`:
16 hex digits of SHA-256 of the folder's name and the executable's digest, its canary naming the folder it `refused`),
which it goes to directly at its next start. The same executable on a listed folder runs no probe. A probe that throws
leaves saves off for that run. Cost: GLM's and DeepSeek's 18 tokens read at most 144
and 108 records a layer. Checks: `prompt_cache_canary_shared_by_builds`, `prompt_cache_canary_at_stop`, `prompt_cache_canary_refused_and_older_folders`,
`synthetic_family_canary` (the same bits at three expert budgets and run to run).

**Another arithmetic's folder** (`PromptCanary.adopt` with a probe). When this build's folder does not exist, one beside it with
saves, a canary, no server on it and a name that is the same settings' key under its own digest (also as builds before 3.7.1 keyed
it, with the context's size) is a candidate. The probe runs once, before any saved prompt is read; the last used folder
whose canary it reproduces is renamed to this build's key and lists this build. The others stay as they are.

Folders this build cannot read (`PromptCanary.whyUnreadable`: another arithmetic, a canary it did not reproduce,
another build's own folder, or a marker without canary fields, a folder of 3.1.4 or earlier; a folder of the same
arithmetic not checked against this build yet, with or without its canary, is not one: `notCheckedYet` words it) of the same model and context are removed after 14
days unused or, first, when a save runs short of disk; a folder without a marker (an older build's) only after
the 14 days, another model's never, nor one holding a pinned or named entry. The start names them once ("saved prompts:
N saved prompts of this model beside … cannot be used by this build (…)"). `origami cache` lists them and `origami
cache prune` removes them. The `<fingerprint12>-<context>/` folders of 3.6 and earlier's Qwen engine are listed the same way,
as unusable. An index of another epoch is discarded at start.

**The index on disk.** Every write is staged as `.index.json.staging`, flushed with `F_FULLFSYNC`, renamed over
`index.json` and the folder flushed, one writer at a time, so a crash or power cut leaves the old index or the new
one. An index the drive refuses to read turns saving off for the run (`savesOff`) and touches nothing. One that is
damaged is set aside as `index.json.unreadable` and the entries are read back from
their slots, which hold their tokens; names, pins and image digests are lost (an entry with images then serves no
request). Before 3.0 an unreadable index deleted every slot. `prompt_cache_unreadable_index_second_server` checks
this.

**What is saved.** After each response, on the save queue, for states of at least 512 tokens: the state where this
turn's reply begins (which the chat's next turn re-renders even when the client drops the reasoning), the full
conversation state and the prompt-end state, in that order. A request restores the longest saved prefix of its tokens (and images). The level is recorded with each save (`state.json`'s `quality`, the dial's signature; absent, as in saves
before it, for exact), and a save is restored only into a request of that level, an exact save into any (a save of another
level is passed over and kept); `family_<glm|deepseek|qwen>_exact_never_restores_fast_state`. The conversation in memory is saved too when the server stops, unloads or switches models
(`FamilyServingBackend.saveLiveConversation`, cancelled past the save bound).

**A saved prompt that does not restore** goes only when it is proven unusable (`PromptCache.forget(_:after:)`): damaged, incomplete or another build's (`prompt_cache_mismatch`), or its file missing from a slot folder that
is there. A read the drive refuses, or a drive that is away, keeps the entry; either way the request reads its prompt.
Check: `prompt_cache_read_error_keeps_state`.

**Which entry goes.** A save takes the same tokens' entry, else a free slot of its pool, else the unpinned entry with
the most prompt tokens read since its last use per token of its own, so a long conversation outlives many short chats.
That counter (`Index.read`) goes on over a restart; an index whose marks are ahead of it (builds before 3.5.3 restarted
it at 0, so only the conversation in use could be evicted) gets one counter in order of use again
(`PromptCache.oneCounter`).
If every slot of the pool is pinned, the save is skipped with a message that says which command frees one. Before
writing, `makeRoom` makes the save leave 10 GB free on the drive (plus the context file's room at 256K): first other
builds' folders go, then the hot copies on that drive give back what is still missing (the disk budget, below), then
this cache's oldest entries. When even evicting every unpinned entry could not make that room, it evicts none and skips
the save (counted in `disk_budget[].saves_skipped`): saves are
paused (`savesPaused`, `prompt_cache.saves_paused` in `/v1/status` with the free bytes, the floor and the image), the
server log says so once, the per-save failure lines stop, and the next save that fits resumes them, logged once.

**The disk budget** (`DiskBudget`, one per volume). The hot copies and the prompt cache
register what they hold; `/v1/status` `disk_budget` lists per volume who holds how much, the free bytes, the one reserve
(10 GB), what was given back and for which save, and the saves skipped for space (normally 0); `origami status` and
`doctor` print one line when a save was skipped or a copy gave back. A save the next request needs is worth more than the
least-used tail of a hot copy, so a save short of room never fails while a copy on its drive can give back: the copy
(`HotCopyKeeper.giveBack`) empties only as many whole records as cover the shortfall, empty slots still on the drive
first, then records a faster drive holds too, then the least used, and logs one line. `HotCopy.giveBack` takes the
slots out of the lookup, waits for their reads, publishes the index with them empty, and only then frees their blocks
(`F_PUNCHHOLE`): the file keeps its length and every other record its offset and bytes, so a stop at any point leaves a
copy that opens with every mapped key on its own bytes. It runs under the same one-owner-per-slot and copy-to-itself rules as a swap (above). The copy's swaps fill those slots again once the drive has room
above the copy's own 20 GB reserve (`HotCopyKeeper.swaps`' `fillable`, at the swaps' 1 GB per hour); the owner's size and
that reserve stay its upper bounds, and the room it counts for itself is its bytes on the drive (`HotCopy.diskBytes`).
This is the only case in which a working copy shrinks without the owner asking; a free-space dip alone still never
deletes or shrinks it. Only disk changes: the records a copy keeps are the model's bytes, so replies are unchanged.

**Copies of several models on one drive** (`IdleHotCopy`, `DiskBudget.take`). At load the server counts every other
registered model's hot copy places in the disk budget (`HotCopy.shareDrives`, off the start's path: each model's
settings from its `models.json` entry, its copy folders as its own places would name them, its counts from
`family/<key>/uses.json` and `misses.json`, and when it last served from that file's
time). The loaded model's places count what those idle copies may give as room (`spare`), so its size is its cap (the
owner's `hot_copy`) or its automatic size from its own curve (`HotCopyCurve.automatic`, unchanged), as if that room were
free; before a build, top-up or refill of empty slots writes past the drive's room above its 20 GB reserve, the idle
copies give what is missing (`HotCopyKeeper.grow`), the model used longest ago first. A save short of room asks the
idle copies first too, then the loaded model's. An idle copy gives whole records
from its least valuable end by its own model's counts (empty slots still holding blocks, records an earlier place of its
model also holds, then the least missed and used: `giveBackOrder`), never below its floor: the most valuable records it
holds (none another place holds) that reach half its counted uses (`IdleHotCopy.floorShare`; the curve has no rule that
names a share), all of it without counts. Never from a copy whose owner set a size and `hot_copy_keep`, and never from
a copy any process has open: every process holds `.attached.lock` in the copy's folder shared from before it reads the
index until the copy object is gone (`HotCopy.holdAttached`); the give-back takes it exclusive without waiting and also
skips a copy whose payload another process has open (`proc_listpidspath`: a build from before that lock). The give-back
is `HotCopy.giveBack` under the idle folder's `.refresh.lock`, the order of a save's give-back: the index is published
with the slots empty, then their blocks are freed; a stop before the index leaves the copy as it was, after it the slots
are empty (still holding blocks, freed first by the next give-back), so every mapped key stays on its own bytes and the
grower writes only after the give-back returned. A copy reduced this way is a version-2 index with empty slots: build 6
(3.1.0) and older refuse an index with key -1, find no copy and build a new one in a fresh payload. When its model is
loaded again its keeper refills the empty slots between requests, at the cost of the now-idle others; refilling is
growth, not re-ranking, so it spends none of the swaps' 1 GB per hour (`HotCopyKeeper.swaps`' `limit` counts replaced
records only) and is paced like a build: one record at a time between requests, pausing for each request, with no
hourly bound. Growth past the file's length is a top-up (appended, one flush at the end); refilling emptied slots goes through `HotCopy.replace`, with a full
flush and two index publications per record, so slower per byte (not measured). The keeper's row says what it took and from whom (`took`), the
backlog the hourly allowance holds back (`backlog_records`, `backlog_bytes`, `backlog_uses`, logged once an hour while
not zero), and each idle copy's holder row in `disk_budget` its `model`, `cap`, `keep_when_idle`, `floor_bytes`,
`spare_bytes`, `last_used` and what it `gave` to whom and when; `origami status` prints one line once a copy grew this
way. Checks: `hot_copy_share_*`, `hot_copy_keeper_backlog_counter`.

**The restore account.** For every request, `prompt_restore` in its row says the prompt tokens a save could have given
(`wanted`: the longest prefix of the request a save tried since load holds, or that the previous request's prompt
shares), those restored, and when fewer, why (`PromptCache.explainRestore`): `prefix_differs_at=K` (checked first: a
request that leaves a save's tokens at K could not have restored it, whatever the save's fate), `no_entry`,
`entry_evicted`, `save_skipped_disk`, `save_not_finished`, `save_failed`, `entry_not_used`, or a save in a folder
this build cannot read: `saved_by_other_build`, with `reason_words` saying which (`PromptCanary.otherArithmetic`,
`beforeUpgrades`);
`prompt_cache.restore_fallbacks` counts them since load and `restore_lost_tokens` the tokens read again. Each row
also carries `memory_budget_deficit_gb_seconds` (GB-seconds the memory budget spent below its target while it ran, in
automatic mode below the budget its last cuts began at; `/v1/status` has the total since load).

**System prompts.** After a request whose prompt starts with a system block, the frontier at the last 256-token
boundary inside that block is saved as a system snapshot (no extra prefill work). Origami remembers the last 8 system
blocks (`systemBlockEnd`): when one changes, the part it shares with an earlier one is saved too, so a date or other
changing text near the end costs one miss, after which only the tail is prefilled. Changing text at the top of a
system prompt defeats any prefix cache. `origami save [name]` pins the chat's system snapshot (prefilling the system
block plus a one-token user turn if it is missing); `origami forget <name|all>` unpins and removes by name, matching
the index and deleting by slot number, so a typed name never becomes a path.

**Kept sessions.** `X-Origami-Keep: <name>` (letters, digits, `.`, `_`, `-`, up to 64 characters) pins the request's
prompt-end entry under that name once the reply is saved. The prompt-end entry rather than the conversation's is kept
because a follow-up re-renders the prompt but not always the reply. Keeping the name again moves the pin to the newer
entry; at most two sessions stay pinned (the one used longest ago gives way). Prompts under 512 tokens and `no_store`
requests are not saved, so they cannot be kept.

**The dashboard's saved prompts.** `/v1/prompts` (`ChatCommands.prompts` over `PromptKeeper`) names an entry by `<slot>-<12 hex of its token hash>` (`PromptCache.id`): stable while the entry lives,
stale rather than naming another once its slot is reused. `GET /v1/prompts/<id>` reads the entry's tokens alone (`state.json`), checks them against the
entry's hash, and decodes them with the model's tokenizer; for a system prompt it adds `system_text`, the text without
what the chat template writes around a system message (found by decoding a chat of placeholders, `systemText`).
`PATCH` renames (a name
no other entry has) and keeps or releases; keeping a prompt or conversation makes it a kept session, at most two.
`DELETE` and `POST` (a system prompt's `text` saved under `name` through `saveSystemPrompt`, as `origami save` does;
with `replace`, the entry it was edited from goes once the new one is saved) take the generation slot and drain the
save queue first. Ids resolve only through the index, so a deletion only ever removes a slot's own files. The front
passes these routes to the running model only, so they never start or switch one.

**`no_store`.** `"prompt_cache_policy": "no_store"` reuses saved state but saves nothing (for title generators and
summarisers).

**Safety.** The cache trusts only a folder that this user owns and nobody else can write. On a drive without file
permissions (exFAT, FAT) or in another user's folder it saves and restores nothing and the runtime says so once at
start, with the `context_dir` to choose instead; the server still serves, without reuse across restarts. Its frontier
and context files, unlinked while open, go to a private temporary folder on the Mac's own drive when the folder's drive
does not report them unlinked (exFAT, FAT: `PromptCache.keepsUnlinkedFiles`), so reuse within a run works there. A folder on a
drive that is not connected is refused at start. Every file and folder is created 0600/0700 with `O_EXCL | O_NOFOLLOW`, and every image
is verified before it is restored.

**One owner.** The server holds an exclusive `flock` on the epoch folder's `.lock` for its lifetime (caches of one
process share it; a drive without locks serves as before). A second server finding it held reads, writes and removes
nothing there: it saves and reuses no prompts, says so in its start-up note, and keeps its per-process frontier and
context-file folders under a private folder in the system temporary folder, which it does not remove at exit.

### Save timing

The system prompt's and the whole prompt's states are saved at the slice boundary (section 4, Saved prompts); the reply's save runs after
the response has ended. The next request, `origami save|prompts|forget` and shutdown wait for it first, within
`PrefixReuseController.saveBound`, so a save never overlaps another request.

### How exact a restore is

A restored state continues in other steps than a cold run of the same prompt. A chat's last reply was decoded token by
token where a cold run reads it as prompt text, and a restored prefix splits the prefill into other scopes, which
changes how many tokens share an expert in a dispatch and with it the kernel and its rounding. So reuse is NUMERIC.
Measured on six follow-ups (greedy, 256 tokens, 112 to 5,988 tokens restored): 1 of 6 replies byte-identical to a cold
run, the first token the same in all 6, the others parting after 24 to 173 characters at near ties.

Exact requests never continue a timeline that holds fast-mode rows (their own epoch).

---

## 10. The server

### The front and its model processes

`origami serve` is a front (`Sources/origami/ModelFront.swift`) in front of one-model servers, as Ollama runs a runner
per model: it listens on the port, lists `origami` (the configured model, which every request then gets whatever name
it sends) or, with `list_models`, the configured model and every `models.json` entry (read per request), and
runs one of them at a time as a child process, `origami serve --single-model --port <free port> [--model <name>]`
with the front's other options, which is the whole one-model server this section describes. Each request is read with
`BoundedHTTPRequestDecoder` (the same limits and Host check), then passed to the child byte for byte and its response
copied back until the child closes (it answers one request per connection); a client that leaves closes the child's
connection, which cancels the request there. The copy goes through `BoundedHTTPRelay`: the child's side is read
whenever less than 1 MiB waits for the client, so the child never waits on a client that reads, and a client that
takes no byte for 30 s while bytes wait is dropped the same way (`client_stalled`). The front's own ingress
(`BoundedHTTPIngress.receive`, `HTTPConnectionBudget`, `HTTPAuthLimiter`) is in section 13.

`ModelScheduler` (engine) decides which child runs. A POST names its model in the body (`model`; `-<level>` and
Ollama's `:latest` resolve to the listed id); a request for another model than the running one waits until the
running requests finish, then the front stops that child (SIGTERM: it finishes its saves, as a one-model server does
when stopped; SIGKILL after two minutes) and starts the named one, so two models are never loaded together and a
model's memory all comes back with its process. Requests are taken in arrival order, so one model's steady stream
cannot starve another's, with one exception for alternating models: requests for the loaded model that wait together
go ahead of an earlier one for another (at most four per switch, and none once the other has waited 15 minutes:
`ModelScheduler`'s `batch`), so a switch's reload and cold cache are paid once per batch. A name not listed, or none,
uses the running model (switching by name happens only with `list_models`). A streamed request that waits (a switch,
a load, the queue) gets its headers after 10 s and then a keepalive every 2 s from the front (`StreamWait`), and a failure after
that arrives as a stream error event in its format; a client that half-closes after a streamed request still gets it,
while for a reply sent whole an end of input means the client left. `origami_time_limit` counts from the request's
arrival at the front: the wait comes off the limit the child sees, and a limit already passed is a 408. Errors the
front answers itself on `/v1/messages` are in Anthropic's shape. With `start_on_request`, a request to a stopped
server starts the model first (once a stop still under way has unloaded it); with `idle_unload_minutes`, the front's monitor thread (every 5 s at most) unloads a
model idle that long. `POST v1/reload` (the dashboard's Apply; JSON body, same-host Origin) reads the settings again and
restarts the configured model once the running requests finish (`ModelScheduler.reload`). `POST v1/restart` (the
dashboard's Access, to apply `listen`, which binds once) asks launchd to restart the front (`launchctl kickstart -k`,
offered only when `XPC_SERVICE_NAME` names a job whose pid is this process); elsewhere it is a 409. The front keeps listing the
model it started with, so a folder that was never registered stays a choice, and `v1/models?all` lists every model
whatever `list_models` says (the dashboard's picker). Health, status and the dashboard borrow the
running child (`acquireRunning`, counted apart from requests, so they never extend a drain) without queueing behind a
switch, also while a reload waits for the running reply: then `/health`, `/v1/status` and `/v1/dashboard` carry
`pending` ("reload after the current reply …", the page's banner), and `loading` starts only once the old child is
being stopped (a stop waits for the reads already lent). While none runs the front answers `/health` (`loading` or
`failed`) itself. A reload's 202 carries `pending` when a reply runs. The listings (`/v1/models`, `/api/tags`, `/api/version`, and `/api/show` for a model not running,
from `LocalHTTPServer.ollamaDescription`) are the front's, with the API key checked as the child checks it. A child
stops when its parent is gone (`Commands.stopWithParent`: `getppid` changes, also while the model loads), as a dashboard
job does, so a killed front never leaves a model loaded. A model that cannot
start leaves the front up, `failed` with the reason: the child's standard error passes through the front, which keeps
its last `origami: …` line for the page. A child that says nothing for 10 minutes while it loads (`ModelFront.startSilence`) or has
not started listening within the queue's wait (an hour, `ModelFront.startWait`) is killed and the request gets a 503 that says so, so a load stuck on a drive does not hold the
next start forever. The front's own JSON replies go through `ServingWire.json`, which refuses a value JSON cannot hold
(a NaN) instead of aborting the process. A model under /Volumes is opened first with a 10 s limit
(`Stores.answers`); a drive that does not answer (macOS waiting on removable-volume permission, a prompt a launchd
server cannot show) fails the start with `permission` (`drive`, `path`) instead of a child waiting forever.

Stop and unload (`POST v1/stop`, `origami stop`, the dashboard's header) writes `stopped: true` to the config file,
then answers at once: from then on `pass` refuses every request with `ModelFront.stoppedFailure` (503,
`server_unavailable` / `stopped`, sent with `X-Should-Retry: false`, which the OpenAI SDKs honour), also one that was waiting in `acquire`, and `start` throws it, so no model starts;
`/health` and `/v1/status` are the front's `stoppedState` (503, `stopping` then `stopped`, with `freed_bytes`, the
stopped child's physical footprint read with `proc_pid_rusage` just before its SIGTERM, and `ram_bytes` for the
dashboard's strip). A thread runs `ModelScheduler.unload(within: 30)`: it waits up to 30 s for the running requests;
if some remain, the front sets `cancelling`, and each `pipe` (which polls every 500 ms) closes its child connection,
which cancels the request there, answering `stoppedFailure`, as an error event in the reply's format when part of a
stream was forwarded already (as when the child dies mid-reply); then the child stops as
on a switch. A child still starting is terminated. `POST v1/start` (refused while unloading) removes `stopped`, reads
the settings again and starts the model that ran before the stop (else the configured one). A front started with
`stopped` starts no model. `POST v1/reload` is refused while stopped (Start reads the saved settings anyway).

The front also serves the dashboard page itself (so it shows while no model runs), saves `POST /v1/config`, and runs
the page's jobs.

**Jobs** (`Jobs`). `POST /v1/jobs` runs one job at a time, each as a child with the front's settings options (not its
port, model or width):

- `{"kind": "add", "source": …}` runs `origami model add <source> --yes`. The source is one argument, never an option,
  with no shell.

`GET` reports the state, the stage, the start time (`started`, the job's identity: the last job stays reported until
dismissed, and the page acts on a job's end, by choosing the added model or previewing the plan, only when it saw that
job run or started it), the percent from `  label  N%` and `  x / y GB` lines (stdout is line-buffered for this), the
error from an `origami: …` line and the name `model add` gave. A finished job stays with its state, message, `ended`
time and last 8 lines until the next one starts or `DELETE`, and the server log gets one line as it ends (`<title>:
<state>: <message or error>`). `DELETE` cancels a running job (SIGTERM; partial payloads are removed by the next run)
or forgets a finished one.

**Model availability.** The front is the model menu's one source of truth. Each listed model's file or folder
(`Row.target`; `locate:<setting>` for a repo id or the automatic choice) gets `origami.availability` in `/v1/models`
from `Stores.probe`, run on its own thread:

- `not_connected`: its /Volumes mount point is not its own;
- `no_permission`: EPERM/EACCES (macOS's removable-volume refusal or file modes);
- `missing`: only from a drive that answered;
- `available`;
- a check not back says `checking`, then `slow` after 3 s, and the last state answers while one runs, until it has
  waited 30 s.

One check per model runs at a time (a drive stuck on a permission prompt holds one thread, abandoned for a new one
when the dashboard asks after 30 s, the model `slow` meanwhile, as a drive allowed since answers the new one). The
models a listing shows start their first, the dashboard's `?all` one again when 15 s old, and a GGUF's size comes from
it, so no request touches a model's drive. Starting a model on /Volumes waits 30 s for the drive (`Stores.check`) and
says not connected, or which drive to allow, instead of a child taking a refused path for a missing one.

**Finding and checking models.** `GET /v1/models/found` (`Models.found`, each drive given 20 s to wake) lists models
on this Mac that Origami could add, judged by `ModelCompatibility.check(local:)`. It runs in the background when two
minutes old or on `?fresh`. Only a complete search answers (waited for up to 10 s, 20 s afresh, else the last one with
`searching: true`, which the page asks again for); a drive the search could not read keeps the models found there
before with its state, and paths added since leave at once.

`GET /v1/models/check?source=` judges one folder, file or repo, with the room a download or conversion needs on the
data folder's drive (or `&to=`, the folder the job then passes as `model add --to`):

- its size and 10 GB kept free;
- a conversion's output from `Models.conversionBytes`, the converter `model add` runs, so the page and the command
  agree;
- for a Hub checkpoint that converts, the download and the conversion both, the latter from its headers laid out as
  sparse shards in a temporary folder.

**The folder browser** (`Folders`). The page sets every path with one folder browser: `GET /v1/fs` lists the roots
(each mounted drive under /Volumes, the home folder, ~/Models and Origami's own folders: data, saved prompts,
hot copy, model search) with their free space, and the folder settings; `GET /v1/fs?path=[&models]` lists one
folder's subfolders (with `models`, its `.gguf` files, a split one by its first part, and which folders are
checkpoints, by `Models.isCheckpoint`). Paths are resolved with `realpath` before they are judged, and only what is
inside a root is listed; hidden entries and links that lead out are left out, and a hidden folder inside a root is
refused by name too; names only, never contents (the checkpoint mark reads a subfolder's names only on the same drive
and never in ~/Desktop, ~/Documents or ~/Downloads, so a listing asks macOS for nothing the user did not open). A drive
macOS has not allowed (timed out after 3 s, as `Stores.answers`; while that call is stuck, further calls on the drive
give up at once) or a folder it refuses (Desktop, Documents) answers `permission` with the steps, and a drive that
does not answer is never listed unresolved. `POST /v1/fs/mkdir {"path"}` makes one empty folder inside a root, its
name a plain visible one, guarded as the other POSTs. Both read the settings file afresh, as `/v1/models/found` does,
so a folder saved from the page is used at once by the search.

**The storage map** (`Storage`, `GET /v1/storage`) lists every item Origami keeps, found where Origami puts things,
never by searching a drive:

- registered models (a GGUF file with its split parts, by `GGUFSource.parts`) and the configured model when not
  registered;
- in the hot copies' folders, the `family-<key>` folders (`key` from the parts' names and sizes, `FamilySupport.key(folder:files:)`, no
  header read), and what 3.6 and earlier wrote for Qwen there and in the `stores` a settings file still names: packs, further copies,
  hot copies (`Settings`, `Storage`: unused, safe to delete);
- `<data_dir>/family/<key>` and `support/<key>`;
- downloads and conversions (by `.origami-download.json`, `.part` or `origami-model.json`) in the models folder and
  beside registered models;
- the saved prompts' folders; a folder whose every build is unusable (`SavedPrompts`) is an unused item of its own, and
  `saved_prompts` lists each build with its state, size, conversations and kept names (the page's Saved prompts rows;
  `POST /v1/storage/plan {"kind": "prune"}` previews and `POST /v1/jobs {"kind": "prune", "yes": [paths]}` runs
  `SavedPrompts.prune`, a pinned or named folder only when its path is in `yes`);
- what `<data_dir>/former-folders.json` remembers (the hot copy and context folders before each change, written
  by `/v1/config` and `config set`), whose leftovers nothing reads.

**Owners, orphans and unused items.** An item matches its model by key; none is an orphan while
a model's drive does not answer. An item named by a registered model's 2.x identity
(`FamilySupport.earlierKey`: part names and
sizes) is "made by an earlier Origami version for <model>; not used by this version; safe to delete (frees N GB)",
unused whatever the model search found, and never deleted by itself. The configured model is named as the front lists it (`servedID`). Nothing is
unused while the registry cannot be read, nor anything that holds or lies inside (by `realpath`) a file a model reads:
a registered or configured model's path and parts. A former folder that resolves to a current hot copy's or saved prompts' folder is not read as former, and an
unused item that holds (or is, by another spelling) a used item's file or one of Origami's folders (data, models,
settings file, hot copy, saved prompts) is kept. An item's `users` are every name sharing its folder,
fingerprint or GGUF key: a move stops any of them. Each drive answers within 3 s or is listed without its items.
`in_use`: the running model's items and the saved prompts while any model runs.
An item of no registered model carries `owner`, the model it was made for in the page's words: its last name from
`<data_dir>/former-models.json` (by fingerprint12 or GGUF key: the name, the date and the model that replaced it,
written by `ModelRegistry.retire` from `model remove`, the page's Unlist and Delete, an add under the same name and
`origami refresh`), else "from a model no longer registered · <id>"; a `saved_prompts` build of no registered model
says the same in its `owner`.

**Moving and removing.** `POST /v1/jobs` `{"kind": "move", "path", "to"}` and `{"kind": "remove", "path"}` act only
on an item the map lists (matched as written or by `realpath`); remove only on an unused one. A move (`Storage.plan`,
then `execute` as an in-process job, `Jobs.run`) checks that the destination:

- is inside a folder browser root and not inside the item;
- is free of the same name;
- holds no used item of another and none of Origami's folders;
- is not a GGUF a conversion reads its experts from;
- has the bytes plus 10 GB free (`Models.conversionNeeds`), unless every part is renamed on its own drive and holds no
  symbolic link (a Hugging Face snapshot's relative links would point nowhere after a rename; it is copied instead,
  its links becoming their files).

Renames are exclusive (`RENAME_EXCL`), never over a file that appeared since the check. Across drives, or with links,
each part is copied to `.origami-moving-<name>` beside its target (recorded in `<data_dir>/moving.json`, so a copy a
stopped server left is listed and removable; one whose drive went away mid-copy stays recorded until it is removed),
read back with `F_NOCACHE` and compared by size and SHA-256 with the source bytes read during the copy. Each source
file's size, modification time and inode, taken before the copy, are taken again after it: a file written, added or
removed meanwhile fails the move (the copies removed, the original kept, the file named), and one that differs again
just before the deletion is kept and named in the outcome (checked through `ORIGAMI_TEST_MOVE_PAUSE`). Then each copy
is renamed into place. Then the registry path, the `model` setting (every registry name for that path) or `context_dir` is written, and only then is the source deleted; any failure or cancel before that
removes the copies.

A move of what the running model reads runs inside `ModelScheduler.reload(_:between:)`: the model stops, the files
move, the model starts again (from the old place if the move failed). While no model runs, the move runs inside
`reload(nil)`, so a request arriving meanwhile waits for it instead of starting a model on files about to be deleted.
`origami model move <name> <folder>` runs the same plan and execute with the server quit.

A model's move carries what is keyed on its identity (hot copy, usage counts, tuning, saved prompts)
to the identity the files have at the new place, through `Refresh.rebind` as a refresh does; each move keeps a
`MoveJournal` record in `<data_dir>/moves/<id>.json` from before its first change until every part is in place and
re-bound (a cross-drive move flushes the copy fully before the source goes). A failed or cancelled move is undone and
leaves no record; one interrupted by a stop, or whose model cannot be read when it ends, keeps it: `origami move list`
shows it and `origami move recover` (the dashboard's Recover) finishes a move that reached its new place and puts back
one that did not, deleting only what it checked. **Locate…** accepts the same model found elsewhere by what a move
keeps (the parts' names and sizes), then re-binds. A hot copy in a `hot_copy_more` place is
moved or deleted by changing that place; `hot_copy_dir` changes rebuild the copy there while serving.

**Relink** (`Storage.relinks`, `origami relink`). `doctor`, `model list`, the storage map and `relink` note the volume (folder and UUID)
of each path a setting names in `<data_dir>/volumes.json`; a folder the settings name on a drive now mounted under another name is found by that UUID
(or, for paths noted before, by its contents: the model's path-free identity), and `relink` rewrites
models, hot copy places and `context_dir` once confirmed, re-binding what is keyed on each model as a move
does.

### Threads and the single serving thread

| Thread or queue | Owns |
|---|---|
| `origami.http.network` (serial) | every `NWListener`/`NWConnection` callback and each connection's decoder |
| `origami.http.work` (concurrent, `autoreleaseFrequency: .workItem`, 512 KiB stacks) | one work item per connection, from routing to the last byte; the work item that holds the generation slot is **the serving thread** |
| keepalive timer (per streamed request, utility queue) | `: keepalive` every 2 s of silence, status lines, progress frames |
| `origami.memory-governor` | budget checks and trims (section 8) |
| shared-event listener queue | early-demand and pre-routing callbacks (section 6) |
| IO scheduler queues, `SpanReadPool` threads, the read-ahead producer | reads |
| Metal completion handlers | lifetimes only |

**The single serving-thread invariant.** One generation runs at a time, and everything it touches belongs to the thread
that runs it: the `FamilyRunner`, its buffers and its conversation state. The other threads touch them only through narrow, locked
doors: the governor's trim (under the slot core's lock) and status snapshots (locked copies).

**Metal objects on serving threads.** A work item lives for a whole request, and its autorelease pool drains only when
it ends. Metal autoreleases command buffers, encoders and new buffers, so every forward pass runs in an `autoreleasepool`. The vision encoder allocates and runs inside its own pools.
Without this, a request's transient Metal objects (and their memory) would stay alive until it finished.

`serve` answers status at once and forwards requests once the model has loaded in a detached task,
so the port answers within a second of start and requests sent meanwhile wait (`/health` says `loading`).

### Endpoints

| Method and path | What it does |
|---|---|
| `POST /v1/chat/completions` | OpenAI chat; streaming, tools, images, thinking |
| `POST /v1/messages` | Anthropic Messages, translated onto the chat path |
| `POST /v1/responses` | OpenAI Responses, translated onto the chat path |
| `POST /api/chat`, `POST /api/generate` | Ollama chat and generate, translated onto the chat path |
| `GET /api/tags`, `/api/version`, `/api/show`, `/api/ps` | Ollama model information |
| `GET /v1/models`, `/v1/models/<id>` | the model id (`origami` from `origami serve` unless `list_models`), and its `-<level>` twins (one per fast level the model offers) when non-exact levels are allowed; each entry (`LocalHTTPServer.modelEntry`) adds what harnesses read for their thinking menus: `reasoning_efforts`, OpenRouter's `supported_parameters`, `context_length` and Ollama's `capabilities` (every family thinks; `vision` from the checkpoint's vision tower in the model's own server, by family in the front's listing) |
| `GET /health` (also `/v1/health`, and `/` for non-browser clients) | `loading`, `ready` or `failed`, the queue, the server defaults, the endpoints and the request fields understood |
| `GET /v1/status` | memory, the running request, the last 50 requests (each with `hot_copy`: whether the hot copy served reads; the front keeps those of model processes that stopped, so they outlive an idle unload, a switch or Stop), saved prompts, drives, the context plan, the last 50 log lines, and `experts_from`: each place the experts are read from with its share of reads, the drives the hot copy may go to (`choices`) and settings that do nothing for this model (`unused_settings`) |
| `GET /v1/plan?context=&memory_limit=&expert_memory=&hot_copy=&context_dir=&quality=` | the memory plan another setting would give, without applying it |
| `POST /v1/config` | saves those six settings for the next start (the dashboard's Apply); a family `hot_copy_dir` on the model's drive is refused; a retired `expert_bits` is refused unless empty (the Clear that removes it) |
| `POST /v1/hot-copy` | the Experts card: `{"build": true}` (top up or build now), `{"drive": "<drive path>"\|"auto"}` (saved as `hot_copy_dir`: none on the data folder's drive, `/Volumes/<drive>/Origami/hot-copy` elsewhere), `{"size": "40GB"\|"auto"\|"off"}` (`hot_copy`); applied while the model serves and answered with its `hot_copy` row; `{"folder": "<full path>"}` names the folder itself; with `"model"` of one not loaded, saved in its entry for its next load (`HotCopyUsage.swift` answers `GET /v1/hot-copy/usage?model=` for it from disk) |
| `GET /v1/replies?day=` | the replies of a day from the front's record (`Replies`), also while no model runs (front only) |
| `GET`, `PATCH`, `DELETE /v1/prompts/<id>`, `POST /v1/prompts` | one saved prompt's text; rename and keep; delete; save a system prompt's text (the running model only) |
| `GET`, `POST`, `DELETE /v1/jobs` | the dashboard's job: adding a model (with `"base"`: a GGUF of low-bit experts as a variant of that exact model, as `model add --base`), or moving or removing a storage item , or removing unusable saved prompts (`prune`); its progress; cancel (front only) |
| `GET /v1/storage` | the storage map: each drive with its size, free space and Origami's bytes by role, and its items (path, role, model, size, in use, unused, actions) (front only) |
| `GET /v1/models/found`, `GET /v1/models/check?source=&to=` | models on this Mac Origami could add; what adding one would do and whether there is room (front only) |
| `GET /v1/fs?path=&models`, `POST /v1/fs/mkdir` | the dashboard's folder browser: roots and folder settings, one folder's entries, a new folder (front only) |
| `GET /v1/lan`, `POST /v1/restart` | Access: `listen` saved and as listening, the port, the addresses other devices open, whether they need a key and which setting holds it, whether the front can restart itself; to loopback peers also the key and a QR code of the first address with `#key=`. The restart (launchd jobs only, else 409) applies `listen` (front only) |
| `GET /dashboard` (and `/` for browsers) | the dashboard page |
| `GET /favicon.svg`, `/favicon.ico` | the page's icon (`DashboardPage.icon`, also inlined in the page), without the key |
| `GET /manifest.webmanifest`, `/apple-touch-icon.png`, `/apple-touch-icon-precomposed.png`, `/icon-192.png`, `/icon-512.png` | the home-screen app: the manifest (relative `start_url` `./dashboard`, standalone) and the crane drawn with CoreGraphics on an opaque black square (`DashboardPage.asset`), without the key, cached a day |

Responses carry `X-Origami-Version`, `X-Origami-Context` (the tier), `X-Origami-Mode` (the quality level that ran: one the model offers, or custom) and, when the
start had to degrade, `X-Origami-Note`.

### Limits

| Limit | Default (256K tier in brackets) |
|---|---|
| Connections | 64 requests plus 2 for health and status (`maximumConnections`; further health and status reads take free request slots); a 65th request gets a 503 "Too many open requests; retry in a moment", and a connection past all 66 is closed. The front takes as many |
| Requests buffered at once | 4 [2] (`bufferedRequests`): the body pool below; when it is full, a 503 "Request buffers are busy; retry in a moment" |
| Header bytes | 32 KiB |
| Body bytes | 24 MiB (images arrive inline) |
| JSON bytes outside strings | 256 KiB [1 MiB], checked on every wire before parsing |
| JSON nesting depth | 64 (the work threads have 512 KiB stacks) |
| Messages, tools, tool calls per message | 4,096, 512, 64 |
| Names | 128 bytes |
| Output | 4 MiB of text; a serialised response at most 6 × that (507 beyond) |
| Time to receive a request, to write a frame | 30 s each; at the front, the request line and headers within 10 s, a request a second more per 128 KiB of body received, and a body at 16 KiB per 5 s at least (408), and a client that takes no byte of a reply for 30 s is dropped |
| Unclassified connections from another device | 8 per address, 32 in all (503); this Mac's are not capped below the 66 |
| Wrong keys from another device | 10 a minute per address (or trusted proxy's client), then 429 until the minute ends |
| Wait for the slot or for the model to load | 3,600 s |
| Keepalive | a comment after 2 s of silence |

The server reserves its buffers in the ledger up front:
`(buffered + 1) × (1 MiB × 64 + header × 8) + output × 16 + 2 MiB` (4 MiB bodies at 256K), about 406 MB at the
defaults, the same as when 4 connections were the cap. Every request takes a share of the body pool,
`(buffered + 1) × (structure bound × 64 + header × 8)`: its announced body up to the structure bound × 64 while it is
read and parsed, then four times its bytes and headers once it waits for the slot. A body above the structure bound
also takes four times its length from a large-body share (240 MiB, 576 MiB at 256K) or gets a 503, so text pays
nothing for images. The front's own pool (`HTTPConnectionBudget`) holds 64 MiB of announced bodies plus 48 KiB of
headers and receive buffer for each of its 66 connections (3.1 MiB, counted in `front_connections` of
`/v1/dashboard`: `header_reservation_bytes`, `maximum_reserved_bytes`). A body that does not fit takes the room of
uploads behind the pace that would finish them in 30 s (held a second at least, least done first), which are shut
for reading and answered 503; otherwise it gets the 503 itself.

### Requests

`ServingRequest.parse` validates once and fills defaults:

- **Model.** Any model id is accepted (with `list_models` on, the front answers an unlisted one with 404
  `model_not_found`); the model's own id (or `origami`) plus `-<level>` (any level name, or `-faster` for `fast`)
  selects that quality level, as does `origami_mode`, so a name that merely ends in a level's is not read as one; the
  server runs it as the model's nearest offered level.
- **Thinking.** It comes under a dozen field names (`reasoning_effort`, `think`, `reasoning.{effort, enabled,
  exclude, max_tokens}`, `thinking.{type, budget_tokens}`, `chat_template_kwargs.{enable_thinking, reasoning_effort}`,
  Anthropic's `output_config.effort`); two that disagree are a 400. With none, the server's `reasoning_effort` applies.
  Each family's template tells fewer levels apart than the seven names (`ServingDefaults.efforts`); every name is
  accepted and renders as the level it equals (Qwen: `high`, `xhigh` and `max` are its `xhigh`; GLM: `medium`,
  `xhigh` and `max` its Max; DeepSeek: `xhigh` is `max`), and `/v1/models` and `/health` list each model's distinct
  levels once. A budget comes as `max_thinking_tokens`,
  `thinking_budget` or their aliases; `max_tokens`, `max_completion_tokens` and `max_output_tokens` are the same field
  (−1 means all the room left). A limit past the context, or past the room the prompt leaves, is clamped to it.
- **Messages.** Roles system, developer, user, assistant, tool. Tool results must answer outstanding unique call ids
  exactly once. Images only in user parts, as `data:` or http(s) URLs.
- **Tools.** Functions only, at most 512; names may not contain whitespace or `<>=/` (they would break the model's tool
  grammar); `strict` and any other key a tool carries beyond `type` and `function` are ignored (the schema is shown to
  the model, not enforced). `parallel_tool_calls: false` stops after the first call. A call the model writes
  to a tool the request did not declare stays the reply's text (`ToolCallSplitter` streams the block through as it
  comes), so the reply survives. A Responses `custom` tool is a 400 naming it; Responses `reasoning` input items reach
  the model as that turn's reasoning.
- **Tool choice.** `required` or a named tool puts its instruction at the end of the last user message (the system
  prompt, and so the saved prefix, is unchanged); a named choice keeps every tool listed. Decode then lets the reply
  open only a tool call (the named tool's, also beside JSON mode), and a reply whose call still cannot be read is a
  422 `tool_choice_unmet` naming the tool (`ServingStream.finish`).
- **Sampling defaults** when a field is omitted (`SamplingDefaults`, per mode: thinking, not thinking, tools): the
  model's recommendation, read once at start (the GGUF's `general.sampling.temp`, `.top_k`, `.top_p`, `.min_p`, `.penalty_present`), over the
  fallback, which is Qwen's model card: temperature 0.7 without thinking, 1.0 with thinking, 0.2 when tools are
  declared and thinking is off (thinking takes its own set with tools too: until 3.3.3 it got 0.2, and its think
  blocks looped); top_p 0.8 / 0.95 / 0.9 in the same order; top_k 20; min_p 0; presence_penalty 1.5 for plain chat, else 0.
  A GGUF's set applies to every mode. `sampling custom` sets the saved values in every mode over that;
  `sampling_override` ignores the request's values (as `reasoning_override` does its thinking fields). The settings live in the model's models.json entry when the model
  is a named one (`Settings.modelKeys`), else in config.json. A byte-identical reply needs an
  explicit `temperature: 0` (and the same presence penalty, which acts before the greedy pick). `top_p: 0` keeps only
  the most likely token, so it is run as greedy (temperature 0, top_p 1).
- **Accepted and ignored**: `logprobs` false, an empty `logit_bias`, `response_format` text, `store` false,
  `metadata`, `user` and similar fields, so clients that send them work. A `response_format` of `json_object` or
  `json_schema` is decoded under JSON mode (section 5).
- **Chat markers** typed into a message stay text (section 4).

### Wire formats

`WireTranslation` turns an Anthropic Messages, OpenAI Responses or Ollama request into an OpenAI chat body before
`ServingRequest.parse`, so validation, tools, images and thinking behave the same on every API. `WireWriter` writes the
reply from the same OpenAI-shaped deltas; its OpenAI form produces exactly the bytes the chat path always sent.

| Wire | Request → chat | Streamed reply | Error |
|---|---|---|---|
| OpenAI chat | as is | `chat.completion.chunk` frames (`content`, `reasoning_content`, `tool_calls` deltas), a finish chunk, a usage chunk with `stream_options.include_usage`, `data: [DONE]`; optional llama.cpp-style `prompt_progress` frames | `{"error": {message, type, code}}`, mid-stream as an SSE data frame |
| Anthropic Messages | `system` (string or blocks); user text, image (base64 or URL) and `tool_result` blocks (`is_error` → an "Error: " prefix); assistant text, thinking and `tool_use`; custom tools; `tool_choice` any/tool/none/auto; `output_config.effort` | `message_start`, `content_block_start/delta/stop` per thinking, text or tool_use block, `message_delta` (stop reason and usage), `message_stop`; usage input = prompt − cached, `cache_read_input_tokens` = cached | `{"type": "error", "error": {type, message}}` |
| OpenAI Responses | `instructions`; input string or items (messages, `function_call` grouped onto the preceding assistant turn, `function_call_output`); function tools; `text.format` must be text; `previous_response_id` refused (send the whole conversation) | `response.created`, `.in_progress`, per item `output_item.added`, the text, reasoning-summary and function-argument deltas and their `.done` events, `output_item.done`, then `response.completed` or `response.incomplete`; every event has a `sequence_number` | `{"error": …}` |
| Ollama | `images` (base64) become image parts, `thinking` becomes reasoning; tool calls get ids `call_N` and tool results are matched to them in order (Ollama's calls carry no ids); `think` as a boolean or level; `options` mapped (`temperature`, `top_p`, `top_k`, `seed`, `stop`, `num_predict`, `num_ctx`); `stream` defaults to true; `format` refused | NDJSON lines `{model, created_at, message{role, content, thinking}, done: false}`, tool calls in one line at the end, a final line with `done_reason`, durations and counts | `{"error": "…"}` |

`/api/generate` becomes a chat body (its `system`, then its prompt and images as the user's message), and its lines
carry `response` instead of `message`. An empty prompt, which Ollama clients send to load a model, is answered at once
with `done_reason: "load"`. `raw` prompts and `suffix` (fill in the middle) are refused: Origami serves chat only.
Server-side tools (web search and the like) are left out of a translated request.

**Agent harnesses.** Claude Code (2.1) sends its environment as a `system` message after the user's, adaptive thinking
with `output_config.effort`, `context_management` and `max_tokens` 32,000. A system or developer message after the
conversation has begun becomes a user turn where it stands; only leading ones count as the chat's system prompt
(`systemKey`). A budget past the room the prompt leaves is clamped to it (before 3.0 it was refused with "input
length and `max_tokens` exceed context limit", which Claude Code retried); a prompt that leaves no room gets "prompt
is too long: N tokens > M maximum", the form Claude Code matches for a prompt over the window. Codex uses
the Responses wire. Client setup is in the README's Integration section.

### Chat commands, status lines and progress

`ChatCommand.parse` recognises a whole last user message `origami help | status | prompts | save [name] |
forget <name|all> | fast on|off | quality [level]`, in any case (tolerating a trailing `<memory-context>` block some harnesses append).
Anything else is an ordinary message. Replies start with `Origami ·`. Earlier commands and their marked replies are
dropped from what the model sees. `save` takes the generation slot (it may prefill); the others answer at once, even
while the model loads; `save`, `forget` and `prompts` first wait for pending saves. `quality <level>` (and `fast on|off`,
its older form: `fast` or `exact`; levels are stored by their ladder name) is stored per system prompt (keyed by the SHA-256 of the leading system and
developer text) in `fast-mode.json`; a request's own choice wins.
`commands false` turns commands off.

With `status_messages` (setting or request field), a streamed reply carries short `Origami ·` lines as reasoning
deltas while it waits or reads a long prompt: "loading the model", "waiting for the request before this one", "reusing
N saved tokens", "reading the prompt: a of b". Clients that send the thinking back get those lines dropped
(`normalizeMessages`). `return_progress` sends `prompt_progress` frames instead.

### Dashboard, status and plan

`DashboardPage`, `DashboardStyles` and `DashboardScript` assemble one self-contained page with a hashed script
CSP. Run, Models & Storage and Settings share a versioned `GET /v1/dashboard` snapshot: configuration revision,
model generation, active and configured models, saved settings, job, availability and tuning results. Polling is
serialized and bounded: every 2 s, 1 s during a reload, 5 s while the model is ready with nothing running, never for a
hidden page. A watchdog disables mutations when observations expire. Auxiliary inventories refresh each minute and
after a change, with revision guards; the storage map, which reads every drive, only for Models & Storage: when it
opens, after a change, and on Refresh. A model process that gives the front no report within 3 s is answered with its
last one for up to 15 s, marked `report_age_seconds`; that never counts as idle. Async setup and folder responses are
tied to their generation/dialog session.
Edits survive ordinary refreshes; `If-Match` rejects stale saves. The common save bar includes sampling changes
and distinguishes draft, saved and reload-required state. The host folder browser supports raw paths, filtering,
2,000-name pages and writability checks. Unknown or offline inventory items cannot be destructively guessed.

`Storage` inventories models, hot copies, saved prompts and what earlier versions left as separate items.
Moves preserve verified bytes and use `MoveJournal` records under `data_dir/moves/` before mutating files. Recovery
verifies copies before deleting either, and checks the identity of renamed sources. Model ownership and borrowed
GGUF dependencies prevent unsafe deletion or movement. Full model settings now live with registered models;
explicit JSON null values override inherited defaults. Old global settings remain fallback defaults. Last-working
settings are captured only after the matching configuration reaches ready state. No new frontend dependencies,
build toolchain, external fonts or services are required.


`StatusSource.report` (in the CLI) builds `/v1/status`. `StatusSource.preview` builds `/v1/plan` for the query's settings and returns the
memory split (fixed, experts, context, other apps), the experts held, the drives, the `config set` commands
that would apply the plan, and an impact table of M2 Pro measurements (estimate rows use misses ∝ experts^−1.085 and
about 35% of decode waiting on misses). `POST /v1/config` (`Commands.configWriter`, served by every
model's server) validates every key first (`model`, `context`, `memory_limit`, `expert_memory`,
`hot_copy`, `context_dir`, `quality`, `reasoning_effort`, and the folders `hot_copy_dir`, `models_dirs`, each
a full path; an empty model removes the setting), then writes them; they take effect when the front reloads the model.

### Configuration

**User settings** live in `config.json` in the data folder (or the file `--config` / `ORIGAMI_CONFIG` names, for
example one per port). Each key resolves in this order: a command-line flag (`--memory-limit`; underscores become
dashes), then `ORIGAMI_<KEY>` (`ORIGAMI_MEMORY_LIMIT`), then a named model's settings (source "model"), then the file, then the default. What is gone (`Settings.retired`: `stores`, `speculation`, `expert_bits`,
`memory_auto_measure`) is ignored with a sentence, as an option, a variable or a key. `origami config` shows each value with its source. Writes are an
atomic read-modify-write of the whole file, and `config set`, the dashboard and the CLI flags share one validator.

| Key | Default | Effect |
|---|---|---|
| `model` | the original 4-bit release if present | a folder, a Hugging Face repo id or a registered name |
| `data_dir` | `~/Library/Application Support/Origami` | caches, hot copies, downloads, settings |
| `memory_limit` | fitted to the Mac | the cap; above the automatic share up to Metal's working set |
| `expert_memory` | what `memory_limit` leaves | the expert cache's share |
| `context` | 8k | any length up to 262,144 |
| `context_dir` | `<data_dir>/prompt-cache` | the prompt cache and a file-backed context |
| `hot_copy` | automatic (up to 6,536 experts) | the hot copy's size, or `off` |
| `hot_copy_dir` | automatic | the hot copy's folder (`family-<GGUF key>/hot/` there); one that does not answer at start is skipped |
| `models_dirs` | none | more folders `Models.found` searches |
| `port` | 11439 | the HTTP port on 127.0.0.1 |
| `allow_fast` | true | whether requests may choose a level other than exact |
| `reasoning_effort` | none | thinking for requests that send no thinking control |
| `max_thinking_tokens` | none | a thinking budget for requests that set none |
| `commands` | true | chat commands |
| `status_messages` | false | status lines in streamed replies |
| `gpu_keepalive` | auto (on; GLM and DeepSeek: off in Low Power Mode) | the GPU keep-alive spin per reply, every model: `true`, `false` or `auto` |
| `request_log` | off | a folder for request records |
| `prompt_cache_entries` | 3 | saved prompts above 8K, 3 to 8 (8K keeps 8); each up to `PromptCache.entryDiskBytes(context)` |
| `api_key` | off | the key every request must carry; a setting or `ORIGAMI_API_KEY`, never a flag, shown only as set or off |
| `listen` | local | `lan`: the front binds every IPv4 interface at its next start; children stay on loopback and get `--listen` |
| `lan_key` | (made with `listen lan`) | the key other devices send when `api_key` is unset; `off`: none (less safe); `on`: keep or make one; never a flag |
| `trusted_proxy` | off | `loopback`: `X-Forwarded-For` from a loopback peer names a remote client (a TLS proxy on this Mac); not settable from the dashboard |

Which of these change replies is in section 12. Sizes are decimal (`20GB`, `500MB`; a bare number means GB); contexts
are tokens or `Nk` (× 1,024). Values that are not
finite, negative or out of range are refused with a message, never trapped. The settings file is written 0600 (it may
hold the API key).

### Concurrency limits

- One generation at a time; the others wait in a FIFO queue in which a person's message goes before an agent's tool
  turn, for up to an hour.
- At most 64 request connections (the running request plus those waiting) and 2 more for health and status; request
  bodies are buffered for 4 at a time (2 at 256K), and a request that finds that memory full gets a 503.
- A client that disconnects cancels its request (any byte or EOF after the request closes the connection and sets the
  cancellation flag).
- Saves run after the response, so the next request may wait for the previous one's saves.

### Request records

With `request_log` set, `RequestRecorder` writes one file per day, `requests-YYYY-MM-DD.jsonl` (0600, in a 0700
folder), with one row per request: time, duration, how it finished, the effort, mode, wire, client (the first
User-Agent token), stream, message and tool counts, whether it was an agent turn, prompt, cached and completion
tokens, time to first token, prefill and decode rates, tool calls, a 12-hex session key from the first user message,
and the SHA-256 of the system prompt and of the tool list. Each distinct system prompt and tool list is stored once
under `units/<sha256>.txt` (0600), after the generation slot is released. Day files and units older than 30 days are
deleted; at 200 MB of units new ones are not kept, which the serve log says once. No other prompt text is written; the
server log gets failure causes and cache and keep lines, not prompts.

### The small reader

`origami_shorten` (`Reader/`) runs between the queue and the backend's `prepare` (`LocalHTTPConfiguration.shorten`), so every
model gets it and no engine file knows of it. `PromptShortener` takes each tool result and text of a user's message with
4,096 tokens or more, cuts it into runs of whole lines (32 tokens, 128 in code and logs), and keeps the runs with the best
mean score until the share asked for is used; a user's last paragraph is kept whole and is the question. What was kept
(UTF-8 ranges, never text) is stored under a hash of the text, the reader and the share in `<data_dir>/shortened.json`, 4,096
texts at most, and used again on later turns, whatever they ask: a conversation's prompt must not change behind its saved
state. `no_store` requests are remembered in memory only. A read that fails, or finds no memory, leaves the text whole.

`PromptReader` runs a dense `qwen35` GGUF: recurrent layers on the family kernels (`kda_conv3`, `nc_gdp_scan` with one update
a token), full rotary attention on its own (`reader_*`: 16 x 16 tiles, half keys and values). A token's score is the
attention the prompt's last 32 rows (the question and the opened answer) pay it: smoothed over 13 tokens, the maximum over
layers and heads, the mean over the rows. Only the first half of the layers runs, the last of them for its weights alone; the
published method (arXiv 2603.02631) scores eight generated tokens over every layer and kept no more. Its weights, state and scratch (`PromptReader.bytes`) are borrowed from the expert cache with
`NativeServingBackend.withImageRoom`, reserved as `prompt-reader`, and gone before the model reads. Outside the ledger the
same reader made macOS signal pressure, and the budget it cut took 4 minutes to come back. A loan that ends some megabytes short is
asked for again after the cache gave back 256 MB more. NUMERIC: nothing it computes
enters a reply; the choice of text is the same for the same text, question and share.

---

## 11. The CLI

The `origami` executable is a thin layer over `OrigamiEngine`: it parses arguments, resolves settings, manages its
folders and wires the HTTP server's callbacks. It contains no numerics.

```
main.swift: parse(argv) → (positional, flags[name] = [values], switches)
   commands[name]: CommandSpec(usage, summary, options, arguments, settings)
   --help / --version never run the command (no disk access); unknown option or extra argument → exit 2
      │
      ▼
Commands.{setup, serve, status, power (stop, start), model, config, cache, verify, uninstall}
Diagnostics.{inspect, doctor, bench, report, dashboard}, ContentCommand.run (content), Tuning.run (tune)
      │ every command starts with Settings.load(flags:)
      ▼
errors → "origami: <description>" on stderr; exit 1 (2 for usage)
```

**Parsing.** `--key value`, `--key=value`, bare switches, and `-h`, `-V`, `-y`. A value may start with `-` but not `--`.
Every command except `help` and `version` accepts the setting options (`--model`, `--context`,
`--port`, `--memory-limit`, `--allow-fast`, `--reasoning-effort`, `--max-thinking-tokens`, `--expert-bits`,
`--data-dir`, `--config`); a command's own options come from its `CommandSpec`. Without a terminal (launchd, a model
switcher), questions are never asked: commands that would ask fail unless `--yes` is given.

### `origami tune`

A client of the running server, like `bench`. Without `--tradeoffs` (and with `--memory`) it is the memory search
(below, **The measured limit**; `TuneMemory.swift`); `--minutes` creates a deadline shared by host checks and streamed
requests. A stopped search keeps its finished trials in tuning.json as `memory-partial@<key>` and the next run within
a day, for the same build and Mac, continues from them. After a finished search, `Tuning.hotCopyAdvice` prints one
line when the first hot copy place's `experts_from` row holds fewer experts than its ranking counts and its drive has
20 GB or more above the reserve.

`--tradeoffs=true` uses discarded warm-ups and rotating rounds of the quality modes bounded by `--quality-floor`.
Context, memory, expert width and selected reasoning stay fixed; results measure speed, not quality. The result goes
to `tuning-proposal.json`, bound to the configuration revision and model/context key; `/v1/tuning/apply` revalidates
it, saves the chosen level and reloads. Low power, thermal/memory pressure, swap or another app's request stop the run
without changing settings. Tuning history records each comparison and interrupted run. Local `origami_tune: {}` marks
tune's own requests (the front ends a memory trial for any other) and pauses background cache work while they run.

Until 3.2, `tune` also compared timing switches (GPU keep-alive, next-layer guesses and their depth, spinning, Qwen's
prompt group and the family's prompt slices) request by request and applied a winner at start. On real turns they were
neutral (14 production runs, no win), so that comparison and its application are gone: tuning.json entries it saved
(`<key>` with `values`, `partial@<key>`) and a `performance` proposal are left in place and ignored. The engine's
defaults are unchanged.

### Tool boundaries and mixed-format cache allocation

`ToolCallAnchorTracker` recognizes vocabulary marker IDs directly and other markers incrementally from new decoded
bytes, once per reply. The engine copies only `stateParts(at: 0)`'s nonempty recurrent/ring regions, keeps the append-only KV prefix live,
and consumes or discards the anchor before the next request overwrites state. The anchor is capped at 256 MiB and
charged against the expert budget; trim, failure and unrelated input discard it. Captures require exact mode and
saved-state permission; teacher-forced replies create none. Prefix matching remains strict, with no suffix reuse
across an earlier edit. Anchors are in-memory only and ordinary prompt persistence is unchanged.

`FamilyExperts.rebalance` reuses existing decode-use counts and read timings. At safe boundaries, after at least
eight decode passes and 256 uses, it decays the previous profile, ranks marginal saved read time per slot byte and
distributes the bounded pool budget. Every pool retains its two-wave floor; small projected gains (5% or less) leave
the split alone. Homogeneous caches skip the policy. Slots stay lazy and prefetches settle before a changed split;
expert selection and arithmetic are unchanged in exact mode. No performance gain has been measured for these additions.

### The data folder

```
<data_dir>/                      default ~/Library/Application Support/Origami
  config.json                    settings (unless --config / ORIGAMI_CONFIG)
  models.json                    named models: {name, path, added, manifest}
  fast-mode.json                 `origami quality <level>` (or `fast on|off`) per system-prompt key
  replies.jsonl                  the finished replies of the last 14 days, numbers only (`Replies`, written by the front)
  drive-speeds.json              this Mac's drive read speeds at 1, 4 and 8 readers, keyed by volume UUID, with when
  family/<key>/                  this model's expert use and miss counts (they rank the hot copy), its record sizes (`records.json`,
                                 for `/v1/hot-copy/usage` while its drive is away), and its default hot copy
  tuning.json                    `origami tune`'s results: "memory@<model>@<context>" (and its partial and automatic entries)
  tuning-history.jsonl           one line per tuning run, for `origami report`
  refresh.json                   only while `origami refresh` is unfinished: its journal
  references/<hash>.json         each refreshed weight file's SHA-256s, one per 8 MiB
  idle-refresh.json              the idle refresh's progress, or why it stopped, per model folder
  moves/<id>.json                a model move's journal until it is finished or undone (`origami move list|recover`)
  moving.json                    copies a move is writing beside their targets
  former-folders.json            folders settings named before, for the storage map and `uninstall`
  volumes.json                   each named folder's volume UUID, for `origami relink`
  memory-history.json            the governor's 10-minute fits and trims (`MemoryHistory`), per Mac
  presets.json                   the dashboard's presets: each name's settings as `config set` takes them (`Presets.keys`)
  store/                         what 3.6 and earlier wrote for Qwen (no longer read)
  prompt-cache/                  the prompt cache unless context_dir is set (section 9)
  models/<owner>--<name>/        downloads (+ .origami-download.json {repo, revision})
  models/<name>.gguf             GLM conversions
~/Library/Logs/Origami           the log folder of the README's LaunchAgent
```

### Commands

| Command | What it does |
|---|---|
| `setup [--yes] [--answer <step>=<choice>] [--json]` | The first-time wizard (`Wizard`): this Mac, the models of `VettedBuilds`, the hot copy, context and memory, the service. Without a terminal it sets up the one model named. Safe to run again. |
| `serve` | Starts the server (below). |
| `stop`, `start` | Ask the running server to unload its model (a running request gets 30 s; the front stays up and answers 503 `stopped`; kept across restarts) or to load it again and wait until it is ready (section 10, The front). |
| `status [--json]` | The version, model, Mac, memory plan, context plan, the hot copy, the prompt cache and the server's state. |
| `store …` | Refused with what replaced it (removed in 3.7.0, as `model standalone`). |
| `model list [--json]`, `model add <folder\|file.gguf\|org/repo> [--name] [--expert-bits 2\|4\|8] [--lossy]` (the last for a GLM-5.3-Flash checkpoint), `model remove <name>`, `model default <name>` | The model registry. `add` registers a GGUF as stored, and converts a GLM-5.3-Flash safetensors checkpoint once into a GGUF (asking first); a conversion that quantizes weights a second time (`CompatibilityReport.lossy`, docs/models.md's matrix) is named first and needs `--lossy` or a yes. `remove` never touches the folder; `default` writes the name into `model`. `move <name> <folder>` moves its files as the dashboard's Move does, with the server quit. |
| `move [list]`, `move recover [<id>]` | Lists the moves a stop interrupted, or finishes or undoes them (`MoveJournal`). |
| `relink [--yes]` | Finds the folders settings name on a drive now mounted under another name and uses the new places once confirmed (`Storage.relinks`). |
| `service install\|remove [--label]` | Writes `~/Library/LaunchAgents/<label>.plist` (this binary's `serve` with the setting options given, folders made absolute, and this shell's `ORIGAMI_*` variables), prints it and loads it; or stops and deletes it. |
| `config [--json]`, `config get\|set\|unset <key> [value]` | Lists every key with its value and source, or changes one through the shared validator. |
| `cache [prune [--all] [--yes]]` | Lists the saved prompts per model, tier and build (`<context_dir>/<epoch16>`, a context left on disk, and the folders of the Qwen engine of 3.6 and earlier) with size, last use and state (`SavedPrompts`): "in use" (a server holds its `.lock`), "usable by this build" or "unusable: <reason>" (another or an earlier build, by `SavedPrompts.whyUnreadable`: epoch folders carry the `origami-epoch.json` marker naming their build; a model file no registered or configured model has; a family context file of a process gone). `prune` removes the unusable ones, also while a model is loaded: each folder is locked (its `.lock`) and renamed aside before it is deleted, so a folder a server holds is never touched; `--all` also removes this build's and is refused while a model is loaded (after `origami stop` it runs). A build with named or pinned entries, or an index that cannot be read, stays unless `--yes`; it prints what it removes with sizes and what it kept and why. It touches only Origami's own folders. |
| `verify [--deep]` | Checks every hot copy record against its CRC32; `--deep` also compares each record with the model's own. |
| `content verify\|import\|check` | Checks an explicit, ordered list of files against pinned SHA-256 digests and writes or checks a receipt bound to those files ([docs/content-receipts.md](docs/content-receipts.md)); loads no model. |
| `refresh [--model <name>] [--yes]` | Rewrites the model's weight files in place and moves what was keyed by their old identity to the new one (`ModelRefresh`, see "Refreshing model files" under Digests and identity). Refuses while a server answers on the port or holds a prompt-cache `.lock`. |
| `uninstall [--yes]` | Refuses while a server runs; lists, then deletes, Origami's folders in the hot copy places, in `<data_dir>/store` and in the `stores` a settings file still names, the `family/<key>` counts, its prompt-cache folders, `drive-speeds.json`, `calibration.json`, `models.json`, `fast-mode.json`, `former-folders.json`, `moving.json`, usage counts, the config file and, with the default data folder only, the log folder. Inside a custom `data_dir` or `context_dir` it removes only what Origami made. Model weights and `models/` stay: a registered model, or a folder with `.gguf` or `.safetensors` files, inside a folder it would delete is left out and named (`modelPlaces`). |
| `dashboard` | Runs `/usr/bin/open http://127.0.0.1:<port>/dashboard` (no shell). |
| `doctor` | Checks, without loading the model: settings, the GPU (Apple7+, unified memory, 32 KiB threadgroup memory), the model, that the chat template renders and honours `enable_thinking`, the hot copy, drive speeds, the memory plan, 10 GB free in the data folder, the server's state. Prints `ok`/`fix` lines; exits 1 on any `fix`. |
| `inspect [folder\|file.gguf] [--json]` | Groups a folder's safetensors headers (or a GGUF's tensor table) by family (experts, attention, linear attention, PLE, HC, router, …) with format, count and size, and says whether Origami runs it, converts it, or refuses it and why. |
| `bench` | Times three fixed streaming requests against the running server (temperature 0, thinking off, nothing saved): a question, a story and a 5–6K-token document with a fresh prefix; reports time to first token, prefill and decode rates. |
| `report` | Prints `origami status --json` with the home folder shortened to `~`, then `bench` when a server is ready: a block to paste into an issue. |
| `help [command]`, `--version` | Help and version. |

**What `serve` does.**

1. Loads the settings and the model; finds the drives and the hot copy places.
2. Builds `LocalHTTPConfiguration`: the port, the context limits, the defaults (`reasoning_effort`,
   `max_thinking_tokens`, `commands`, `status_messages`) and the callbacks: `statusReport` and `planReport`
   (`StatusSource`), `configWriter` (the dashboard's Apply), `stickyQuality`, `commands` (`ChatCommands.handler`) and
   `recordRequest` (`RequestRecorder`).
3. Starts the server before the model, so the port answers within a second.
4. Loads the model in a detached task (ledger, tokenizer, weights, expert pool, prompt cache, governor), then logs "ready in N s". A load failure becomes `failed`
   in `/health`.
5. On SIGINT or SIGTERM it stops the server, waits for the running request (30 s), drains the saves and flushes the
   usage counts.

Logs go to stderr with ISO-8601 stamps (the front stamps a model process's lines that have none); the last 50 lines are kept for `/v1/status` and the dashboard.

**Hugging Face downloads** (`Models.download`, `Models.fetch`, `ChunkedFetch`). The CLI asks
`https://huggingface.co/api/models/<repo>/revision/main?blobs=true` for the revision and file list, keeps the top-level
`*.safetensors`, `*.json`, `*.jinja`, `merges.txt`, `vocab.json` and `LICENSE` (no `/` allowed), checks free space plus
5 GB, and fetches four files at a time from `resolve/<sha>/<name>` (pinned to the revision) into `<name>.part`:
resumable with `Range`, up to 8 retries with backoff, size then SHA-256 checked for LFS files, then renamed into place.
`HF_TOKEN`, when set, is sent as a bearer token; `HF_HUB_CACHE`/`HF_HOME` locate an existing cache.

---

## 12. Correctness

### Exact and fast modes

**Exact** (the default) computes every routed expert of every token with arithmetic pinned to a reference. At
temperature 0 a reply is deterministic: the same build, settings and request give the same bytes, and builds that keep
the arithmetic give the same bytes as each other. The other levels (opt-in per request or as the default,
section 6, Quality dial) use fewer experts or do not wait for a late one, so their replies differ slightly.

### BITWISE and NUMERIC

- **BITWISE**: replies are byte-identical with the switch on or off (at temperature 0 in exact mode).
- **NUMERIC**: replies may differ, because the arithmetic or the inputs differ.

What makes exact replies reproducible:

1. **Fixed kernels per shape.** Which kernel a matrix takes depends on its row count, width and type only (up to 8 rows
   decode's, more the prompt's: section 4, Matrix kernels and numeric notes). Libraries compile with safe math, and each kernel
   is checked against a CPU reference (`family_kernels_match_reference`).
2. **Fixed reduction orders.** Split commands, waves and read orders write disjoint slots, and the reductions run over them in one
   order.
3. **Exact reads.** Every source of an expert record holds identical bytes; a short read is an error, never a partial
   record.
4. **Deterministic sampling.** At temperature 0 the sampler takes the argmax (lowest index on ties) and draws nothing;
   with a seed, sampling is reproducible.

Not bit-identical, by design: a prompt row and the same row decoded, the quality levels other than exact, and the vision towers (MPSGraph
float32 against the reference towers: cosine 1.000000).

### What the README's switch table means

The README labels user-facing switches. The precise statements behind those labels:

| Switch | Label and its exact scope |
|---|---|
| Drives, `hot_copy`, `context_dir`, `status_messages`, `commands`, `request_log`, `port`, `gpu_keepalive` | BITWISE: they change where bytes come from, timing or what is shown, never the model's tokens. |
| `memory_limit`, `expert_memory` | BITWISE: they size the expert pool. |
| `context_on_disk` | BITWISE: the same bytes, kept in files. |
| prompt-cache reuse (a saved prompt, a chat's next turn) | NUMERIC (section 9): replies agree until a near tie. |
| `quality` other than `exact` | NUMERIC. |
| `reasoning_effort`, thinking budgets and the request's thinking fields | change what is asked, so replies differ by design. |
| omitted `temperature` | the defaults (0.7, 1.0 with thinking, 0.2 with tools and no thinking) sample; exactness needs `temperature: 0`. |

### `engine-checks`

`Tests/EngineChecks/main.swift` registers about 500 named checks. None needs a real model; most need the GPU. They
cover:

- exact IO and file identity, the memory ledger, bf16, the safetensors and GGUF parsers (malformed headers included),
  dequantized values against gguf-py's;
- the kernels against a CPU reference, in every ggml type;
- each family on a small synthetic model: slices, waves, read-ahead, split commands, the decode pipeline;
- the expert pools, the IO scheduler, hedged reads, drive failures, the hot copy;
- conversation state, frontiers, checkpoint images (corruption and replacement detection), the prompt cache;
- the sampler, stop filter, think closer, the HTTP decoder and its limits, every wire format, chat commands, image
  preprocessing.

Run it from the package root (small fixtures are read from `Tests/Fixtures`):

```sh
swift build -c release
.build/release/engine-checks > checks.json            # all checks; exit 0 only with no failure
.build/release/engine-checks --only name1,name2        # a subset (exit 64 on an unknown name)
Tests/cli-checks.sh .build/release/origami             # the CLI contract
```

The output is JSON (`schema: origami-engine-checks-v1`): `testCount`, `availableTestCount`, `scope`,
`failureCount`, `skippedCount`, `failures`, each check's `{name, passed, skipped, milliseconds}`, shape reports
from several families, and `measurements`: speed figures some checks take beside their assertions. A check that throws `FixtureUnavailable` is skipped with its reason. On a machine whose GPU
cannot run Origami's kernels (no Metal device, or no Apple7 with unified memory, as on CI virtual machines), the
report's `gpuProblem` says why, and a failing check is reported as skipped only if it asked for a Metal device during
its run (a small C target, `CDeviceProbe`, counts `MTLCreateSystemDefaultDevice` calls); any other failure fails.
`gpu_skips_only_checks_that_use_metal` covers the rule. A few checks read optional inputs
and skip without them: `ORIGAMI_VISION_REFERENCE` (reference tensors from the transformers vision tower),
`ORIGAMI_MODEL` (a real model) and `ORIGAMI_IMAGE_LINK` (an http image to fetch).

`Tests/cli-checks.sh <binary>` is hermetic (a temporary data folder and config, `ORIGAMI_PORT=1`; its `uninstall --yes`
case is skipped where `~/Library/Logs/Origami` exists, since uninstall removes that folder). It checks that
every command's `--help` prints its usage and exits 0 without creating the data folder, usage errors (exit 2), status,
doctor, inspect, model, bench and report with no model, the `--json` outputs, `config set`/`get` round trips and their
refusals, and that what 3.7.0 removed says why.

CI (`.github/workflows/ci.yml`) runs on every push and pull request on a macOS 26 runner: debug and release builds with
no warnings in Origami's sources, `cli-checks.sh` (with the dashboard script checks; it requires node), then
`engine-checks`, uploading the JSON. It prints every skipped check with its reason and the GPU problem, and fails on a
skip for anything but a missing or unusable GPU or an optional `ORIGAMI_*` input. Then the model-free Python checks
(codec, feature screen, the `Tools/bench` unit tests, tuning flow and jobs, family status observations, front proxy
metrics) and the two standalone Swift checks (observation provenance, tuning conditions). Not in CI:
`Tests/dashboard-control-checks.py`, which starts a server. No model is downloaded.

A change that touches arithmetic must leave temperature-0 replies byte-identical on a fixed set of prompts against the
previous build, or say which switch changes them and why (CONTRIBUTING.md).

### Development helpers

The research diagnostics used while the engine was built (GPU and per-layer profilers, input captures, hidden-state
dumps, trace plans) are not part of 3.0. What remains is bounded and off unless asked for: the engine's
observers and experiments behind `ORIGAMI_FAMILY_*` variables, and the request-scoped experiments of `origami_tune`
(both listed in section 2).

---

## 13. Security model

### Trust boundaries

| Boundary | Trusted? | What protects it |
|---|---|---|
| Processes on this Mac that can open a TCP connection to the loopback port | trusted unless `api_key` is set: they control the server | the loopback bind; with `api_key`, the key on every request |
| Web pages in a browser on this Mac | not trusted | the `Host` and `Origin` checks, no CORS headers, JSON content types |
| Request bodies, headers and images | not trusted | bounds before parsing; validation |
| Image links | not trusted | public addresses only (resolved, on every redirect and as connected); time, size, redirect and format bounds |
| Model files (GGUF, safetensors), saved state | not trusted | bounded parsers; digests; identity checks |
| The data folder and `context_dir` | must be private to this user | ownership and mode checks; 0600/0700 files; a drive without file ownership (exFAT, FAT: `MNT_IGNORE_OWNERSHIP` and not APFS or Mac OS Extended) turns saves off (`PromptCache.savesOff`); an external APFS or Mac OS Extended drive mounted with ownership ignored keeps saving and says so once (`savesNote`) |
| Hugging Face | trusted over TLS | revision pinning, sizes and SHA-256 digests |

### Guarantees

**Network.**
- The server binds `127.0.0.1` only, unless `listen lan` (read when `origami serve` starts) binds the front to every
  IPv4 interface (`ModelFront.listen`); the one-model servers it starts stay on `127.0.0.1` and get `--listen` from it.
- It accepts only loopback `Host` headers (`127.0.0.1`, `localhost`, `[::1]`, with an optional numeric port), which
  defeats DNS rebinding. With `listen lan` it also accepts this Mac's own names: its current interface addresses
  (`getifaddrs`, IPv6 in brackets, read again on a miss) and `<LocalHostName>.local` and `<LocalHostName>`
  (case-insensitive, an optional trailing dot), never a `.local` suffix. `HostGuard.allows` is the one rule for the
  front and the child, which sees the original `Host` through the pipe.
- With `listen lan`, a connection whose peer is not `127.0.0.0/8` (`getpeername`; this Mac's own network address
  counts as another device), or that names a `Host` other than a loopback one (`HostGuard.isLoopback`: a proxy for
  the network, or this Mac's name rebound to 127.0.0.1), must carry `api_key`, else `lan_key` (made with `SecRandomCopyBytes` when `listen lan` is
  set without either), on every route but the page and its icons; the front reads the settings afresh for it. Loopback
  peers naming a loopback `Host` follow `api_key` as before, so a proxy on this Mac that sends a loopback `Host` is
  trusted as this Mac, unless `trusted_proxy loopback` is set and it sends `X-Forwarded-For`: then the request is
  remote, from the address the header's last entry names (`HTTPIngressPolicy.forwardedPeer`, canonical IPv4 or IPv6,
  400 when malformed), with `listen local` too (no `lan_key` then, so `api_key` is needed). The header means nothing from
  another address or without the setting. TLS is left to such a proxy (docs/integration.md#tls). Before binding every interface the front binds `127.0.0.1:<port>` once, since `SO_REUSEADDR`
  would let the wildcard socket start beside another server there. The front checks `api_key` before any route it
  answers itself. `GET /v1/lan` returns the key and a QR code (`CIQRCodeGenerator`, a `data:` PNG) to loopback peers only.
  `lan_key off` drops the key for other devices.
- Requests from web pages on other origins are refused (403): any request whose `Origin` is a web origin (`http://`,
  `https://` or `null`) other than the server's own host. Requests without an `Origin` (apps, curl, SDKs) and from
  non-web origins (browser extensions) are allowed. The server sends no CORS headers, so no other page can read a
  reply. The OpenAI, Anthropic and Responses wires require a JSON content type, which forces a browser preflight.
- `POST /v1/config` (and `POST /v1/memory/wired`, the same save with the wired-memory ceiling) takes JSON only and,
  when an `Origin` is sent, only the page's own (`HostGuard.ownPage`: `http://`
  or `https://` plus the request's `Host`, so a page served on the network, through Tailscale https or a proxy that
  rewrites both can save); the front's writes (`/v1/reload`, `/v1/restart`, `/v1/stop`, `/v1/start`, `/v1/jobs`,
  `/v1/fs/mkdir`, `/v1/hot-copy`) use the same rule; so do `POST` and `PATCH /v1/prompts` (JSON only; `DELETE` always forces a preflight).
- Authentication is optional (`api_key`, off by default). Off, anything that can reach the loopback port controls the
  server, including `POST /v1/config` from non-browser clients and chat commands and `/v1/prompts` routes that pin, rename or delete saved prompts. On,
  every request must carry the key (`Authorization: Bearer <key>` or `x-api-key`), compared through SHA-256 digests so
  every wrong key of a length takes the same time; a missing or wrong key is a 401 (`invalid_api_key`, with
  `WWW-Authenticate: Bearer`) as soon as the headers are in, before a body is buffered. At the front, 10 wrong keys
  within a minute from one remote address (`HTTPAuthLimiter`, at most 1,024 remembered) give it a 429 until that
  minute ends, whatever key it then sends; loopback peers are never counted. Only the dashboard page itself
  loads without it (it holds no data); its requests send the key, which `origami dashboard` passes in the URL's
  fragment (never sent to a server) or the user pastes when the page asks. The page removes the fragment from the
  address bar and keeps the key in the browser's `localStorage` (`origami-key`), so it outlasts the tab and stays in
  that browser until its site data is cleared. The key is never shown (`config`, `/v1/status`)
  and never taken as a flag; the settings file is created 0600 and replaced in one step, through a link
  if it is one (`StateFile.replacePrivate`).

**Requests.**
- Headers are at most 32 KiB, bodies at most 24 MB, and the JSON structure and nesting (bytes outside strings, depth 64)
  are bounded before parsing on every wire. Counts (messages, tools, tool calls), names and output size are bounded.
  Values that cannot be parsed (sizes, contexts, numbers) are refused, never trapped.
- At most 64 request connections and 2 control ones are open; request bodies share a pool sized for 4 (2 at 256K),
  and a full pool answers 503 (section 10).
- Chat control markers typed into system, user or tool text are broken with a zero-width space for every served
  format, so typed text cannot end a turn or a tool result (section 4 lists the gaps).
- Images are bounded before decoding: as many as the context gives 64 tokens each, at most 768 MB of files, formats
  PNG, JPEG, HEIC, GIF, WebP and TIFF, at most 2²⁶ source pixels; at most 32 decoded, counting only those prefill
  still reads. Links are fetched within a minute and 24 MB; redirects are followed, never from https to http.
  `file://` and local paths are never read. Links to this Mac or a private, shared, link-local or multicast network
  are refused (`image_link_refused`) before the fetch, on every redirect and by the address connected to.
- File names never come from requests: prompt-cache entries are numbered slots with names held in `index.json`;
  `origami forget` matches names in the index; request-record units are named by hash; saved-prompt and keep names are
  validated (letters, digits, `.`, `_`, `-`).
- The server log and request records hold no prompt text (request records keep each system prompt and tool list once,
  by hash, in 0600 files, only when `request_log` is set).

**Files.**
- Model files (safetensors and GGUF headers) are parsed with bounds on sizes, offsets,
  shapes and counts; allocation is never driven by an unchecked header value; what cannot be read is refused with a
  message. Expert tensors must match the model's geometry.
- The family hot copy's records carry CRC32s checked on first read; the hot copy and the prompt-cache index are
  published with `F_FULLFSYNC`, a rename and a folder flush; one server owns a prompt-cache folder (`.lock`).
- Converters never write outside their output folder; source shard names with `/` or a leading `.` are refused.
- Prompt-cache images, frontier files and the context file are created 0600 in 0700 folders with
  `O_EXCL | O_NOFOLLOW`, in folders that must belong to this user and not be group- or world-writable; every image is
  verified (manifest digest, page roots, file identity) before it is restored.
- `origami uninstall` and `cache prune` delete only Origami's own folders (recognised by their names and index files), never a user's files in a shared folder, and never the model.
- Downloads are pinned to a revision; LFS files are checked against their SHA-256.
- `origami report` shortens the home folder to `~`.
- Subprocesses are started directly (`Process`), never through a shell:
  - the front runs one child model process at a time, its own executable as `origami serve --single-model`
    (`ModelFront`, section 10);
  - the dashboard's jobs run `origami setup` and `origami model add` the same way (`Jobs`);
  - the launchd check and `POST /v1/restart` run `/bin/launchctl print` and `kickstart -k` (`Access`);
  - `origami dashboard` runs `/usr/bin/open` with the dashboard URL;
  - saving a memory budget from the dashboard (`POST /v1/memory/wired`) that needs a higher macOS wired-memory ceiling
    runs `/usr/bin/osascript` with `do shell script … with administrator privileges`: macOS asks for an
    administrator's authorization, and a fixed script sets `iogpu.wired_limit_mb` with `sysctl` until the next
    restart. Only validated integers are interpolated into the script (`WiredMemory`, `WiredMemoryPolicy`).

---

## 14. Performance, limits and open gaps

All numbers below were measured on the development Mac, an M2 Pro (6 performance + 4 efficiency cores, 16-core GPU, 32 GB, macOS 26), unless stated. Each
says where it is published. Run-to-run noise is about ±5%.

**How far these numbers reach.** Every figure here comes from that one Mac. Two other Macs have run Origami, an M1 MacBook Air with 16 GB and a user's M4 Max with 128 GB (the README's
table has what it measured). Rows marked
"expected", "simulated" or "planned only" below are inferences from it or from the planner, not runs on those Macs.

### Support matrix

| | Status | Notes |
|---|---|---|
| M2 Pro, 32 GB | **tested** | every number in this section |
| Other M2, M3, M4 chips, ≥ 24 GB | expected | the same kernels |
| M5 chips, ≥ 24 GB | expected | never run |
| M1 chips, ≥ 24 GB | expected | Apple7. An engine until 3.6 ran on an M1 with 16 GB; not run since |
| 24 GB Macs | simulated | `memory_limit 16.8GB` on the 32 GB Mac starts and serves |
| 16 GB Macs | not recommended | few experts fit in memory; not measured on 3.7.0 |
| 64 GB to 192 GB Macs | expected | more experts stay in memory; not measured on 3.7.0 |
| One drive | tested | the model file alone: no copy is kept on its own drive |
| Two drives | tested | a hot copy on the second drive, each read on the drive that finishes first, hedged reads |
| Three or more drives | checked on fixtures | `hot_copy_more` |
| Contexts 8K to 256K | tested | in memory when it fits beside the model, else in files (`context_on_disk`) |
| Qwen3.8-Flash-Next GGUFs | checked on small models | see the changelog of 3.7.0 for runs of the real build |
| GLM-5.3-Flash and DeepSeek-V4.1-Flash GGUFs | **tested** | on the M2 Pro, models on an external USB4 drive; figures under Measured figures |

"Expected" means: no known reason it fails, never run. `origami report` output from other Macs is welcome
(CONTRIBUTING.md).

### Measured figures

Today's builds on the development Mac (M2 Pro, 32 GB; models on an external drive, hot copies on the internal SSD).
The 4-bit MLX figures of 2.x (against SlotStream, per drive, release to release) are in the 2.x changelog.

Qwen's figures are of the engine it had until 3.6.

**Qwen3.8-Flash-Next, ISTA-DASLab's IQ3_XXS experts, exact, 128K** (3.3.4.1 serving an agent's real traffic on 2–3
December: 349 replies, 169K tokens written; ROADMAP 0.19):

| | Figure |
|---|---|
| Writing (median) | 8.9 tok/s before the model drive's files were rewritten (`origami refresh`), 9.9 after |
| A written token | 109 ms: 45 waiting for experts not yet read, 53 of GPU kernels, 11 of host work (108 misses); after the rewrite 97 ms: 32, 56 and 9 (73 misses) |
| First word, by new prompt tokens | 2.5 s under 100; 5–6 s for 100–500; 10 s for 500–2K; 21–27 s for 2–8K; 100–115 s from 8K (about 140 tok/s) |
| Where serving time goes | writing 77%, reading prompts 22% |

**Qwen prompt reads from a fresh start** (IQ3_XXS, hot copy on the internal SSD; CHANGELOG 3.3.1), seconds to the first
token, 3.3.0 → 3.3.1: 15.7 → 8.5 at 1.1K tokens, 16.6 → 10.8 at 1.8K, 26.8 → 19.8 at 3.5K, 45.4 → 37.2 at 6.7K, 100.1 →
81.7 at 14K. Splash 1.7.3-m1.1 on the same Mac takes 16.8 s at 3.5K and 66.1 s at 14K (3.3.1: 19.8 and 78.9; ROADMAP
0.19 item 12). Writing in 3.2.2 (CHANGELOG): GPU kernels 58 → 53 ms a token; two same-prompt pairs against 3.2.1,
9.84 → 10.88 and 9.79 → 9.91 tok/s.

The figures below were measured on 2.0.4 with the 4-bit MLX Qwen, which 3.7.0 no longer reads.

**Long contexts** (README, Context: what stays in memory; 2.x changelog, 2.0.4):

| Context, in memory | Decode |
|---|---|
| 8K | 7.1 tok/s |
| 32K | 6.3 tok/s |
| 46K, 101K, 157K-token conversations | 5.2, 4.5, 4.3 tok/s (the 157K prompt was read in 27 minutes, 96 tok/s) |

**Prompt reuse.** A 7K-token system prompt with 24 tools, on a small memory budget: cold time to first token 60.7 s;
another user message 9.5 s (14.5 s after a restart); a snapshot is about 350 MB and takes about 0.5 s to save after the
reply. A short suffix still touches most experts once, so a hit is seconds, not instant. Claude Code and Codex read a
7K–11K-token system prompt on their first request (about 100 s; README, Integration). A stream ends 0.25 s after its
last token instead of 2.1 s since saves run after the reply (2.x changelog, 2.0.4).

**Images and memory pressure.**
- Images: the vision tower takes 1 to 4 s per image and borrows about 2 GB from the expert cache (README, Run); 4 s for
  4,096 patches in fp32.
- Memory pressure: with another app taking up to 24 GB, three of three long prompts completed (2.0.2 failed one); one of
  three squeezed requests failed on 2.0.3 with "All expert slots are reading", none after the fix (2.x changelog, 2.0.4,
  Changed).

**Family engines** (same Mac and traffic, 3.3.4.1, 64K; ROADMAP 0.19). DeepSeek-V4.1-Flash, ISTA-DASLab's IQ2_XXS at
`dynamic`: 25 replies at 4.8 tok/s; first word 6.5 s under 100 new tokens, 20 s for 100–500, 36 s for 500–2K, 96 s for
2–8K, about 5 minutes for 27–29K. GLM-5.3-Flash, Unsloth's UD-IQ3_XXS, exact: 8 replies at 1.6–2.4 tok/s; first word
16–21 s even for 64–850 new tokens, 54–74 s for 3–5K, 206 s for 12K. GLM writes 1.5 tok/s without a hot copy and 2.4
with one (ROADMAP 0.13 A1). Short turns read at about 3.8 GB/s where long prompts reach 5.6 (ROADMAP 0.19 item 2).
On the Q4 build of 2.x a DeepSeek expert record was 18.8 MB (40 layers × 384 experts, 6 routed per token), and its use
only moderately skewed: the ~1,000 records that fit in memory covered about 45% of uses, ~3,500 75% and ~6,350 (about
100 GB) 90%.

### Known limits

- **One model at a time.** Each runs in its own model process, and the front runs one at a time and switches between them
  (section 10); one generation at a time. Not for video, audio, Intel Macs or Linux.
- **Expert ranking.** The hot copy holds the experts the model's own counts rank first, so it is built only after some replies.
- **Restores.** Prompt-cache reuse is NUMERIC (section 9).
- **Images.** Encoded in fp32, through the projector beside the model; video is not supported.
- **Formats refused.** Everything but GGUF (GLM-5.3's safetensors convert once); GGUF ternary, Q1_0, GGUF NVFP4 and
  Hadamard-folded files.
- **APIs.** Responses' `previous_response_id`, server-side tools and Ollama's `format` are not supported; `raw` and
  `suffix` on `/api/generate` are refused.
- **Security.** Without `api_key` (the default) there is no authentication on the loopback port (section 13).

### Open gaps

- Family engines: GLM-5.3's 316-token prompt is further from the reference (cosine 0.995) than its 5-token one;
  decode still spends most of its time waiting on expert reads (Measured figures, above), although DeepSeek guesses
  and reads the next layer's experts by default (GLM has the guess off; section 4, Next-layer guess and read-ahead).
- No Mac other than the M2 Pro has run Qwen on today's engine; M5 speed is unmeasured.
- 8-bit key/value storage for long contexts is not built.
- Distribution (a signed, notarised binary; a Homebrew tap) is not set up.
