# Environment variables (`ORIGAMI_*`)

Experiment switches are temporary: each one either becomes the default or is deleted by the release it names. The open
ones are decided in [ROADMAP.md](../ROADMAP.md), or parked with the measurement that decides them in section 7 of the
[3.3.9 roadmap](https://github.com/janji/origami/blob/v3.3.9/ROADMAP.md). Settings are permanent; use `origami config`
for them rather than variables where you can.

Status: **setting** is a supported user setting; **experiment** is an opt-in trial that may change replies or speed
and is not yet proven; **debug** is for measuring or checking the engine and should stay at its default otherwise;
**internal** is set by Origami itself; **retired** does nothing any more.
A switch that is "on" with `1` is off for any other value unless the table says otherwise.

## User settings

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_<SETTING>` | unset | Any setting that `origami config` lists, by its name in capitals: `ORIGAMI_CONTEXT=32k`, `ORIGAMI_PORT`, `ORIGAMI_MODEL`, `ORIGAMI_DATA_DIR`, `ORIGAMI_MEMORY_LIMIT`, `ORIGAMI_QUALITY`, `ORIGAMI_HOT_COPY_DIR`, `ORIGAMI_ALLOW_FAST`… A flag wins over it; it wins over a named model's own value and the settings file (`Sources/origami/Settings.swift`). See [settings.md](settings.md). | setting |
| `ORIGAMI_CONFIG` | `~/Library/Application Support/Origami/config.json` | Which settings file to read and write (same as `--config`), for example one per llama-swap entry. | setting |
| `ORIGAMI_STORES` | unset | Store folders, comma-separated; replaces the configured stores for that run (no size limits). | setting |
| `ORIGAMI_API_KEY` | unset | The API key every request must carry (the `api_key` setting); keeps it off the command line. | setting |
| `ORIGAMI_ATTENTION` | unset | `1`: every chat request reports `origami_attention` in its usage (what a request asks with `"origami_attention": true`) unless it sets the field to false. Costs a little GPU time per request, and NemoChonk and DeepSeek drafting stay off for those requests. | setting |
| `ORIGAMI_EXPERT_BITS` | unset | Retired (`expert_bits` is gone): the model's own experts run, and start, `status` and `doctor` say the variable is still set. Remove it. | retired |

`HF_TOKEN` (not an Origami variable) is used for gated Hugging Face downloads.

## Qwen and shared engine switches

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_EXECUTION` | unset | A JSON object of Qwen execution-plan overrides, such as `{"prefill_double_buffer":false}`. The text becomes part of the saved-prompt identity, so overridden runs never share saved prompts with plain ones. Keys it sets (such as `gpu_keepalive`, or `gguf_expert_fused_tile`, `fused_sparse_prefill_attention`, `gdn_staged_scan`, `quantized_mma_one_barrier`, `dense_splitk_registers` and `prefill_device_tail`, which turn off one of 3.3.1's prompt kernels) take precedence over the matching setting and over `origami tune` results. | debug |
| `ORIGAMI_NO_BFLOAT_MATRICES` | unset | Any value: run the M1 kernels (no bfloat16 matrix units) on a newer Mac, to compare or to rule them out. Same replies on M1–M4; on M5 it also turns off the matrix-unit prompt kernel. | debug |
| `ORIGAMI_SCRATCH_COMPACTION` | on | `0` gives every temporary GPU buffer its own memory instead of reusing it after its last use (the reference layout, for comparison). Applies to all three models; arithmetic is the same either way. | debug |
| `ORIGAMI_MEMORY_CALIBRATION` | unset | Set by the server on a model it loads at a limit `origami tune --memory` measures (all three models): its memory history goes to a throwaway file, so the trial neither uses nor changes what this Mac learned. Not for users. | internal |

## GLM and DeepSeek switches

These are read by the engine for GLM-5.3-Flash and DeepSeek-V4.1-Flash (`Sources/OrigamiEngine/Family/`).

Timing switches (measured neutral on real turns; `origami tune` no longer compares them):

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_FAMILY_PREFETCH` | on | `1` or `0`: during a reply, read the experts the next layer will probably need while this layer runs. | debug |
| `ORIGAMI_FAMILY_PREFETCH_DEPTH` | all | How many of those guessed reads may start, best guesses first (0 or more). | debug |
| `ORIGAMI_FAMILY_SPIN` | on | `0`: wait for expert reads by sleeping instead of spinning a CPU core (spinning keeps the GPU fed; Low Power Mode also turns it off). | debug |
| `ORIGAMI_FAMILY_PREFILL_SLICES` | fitted to memory | `1` to `4`: how many prompt slices to process per step; below the default it caps a long prompt's loan too. | debug |

Other experiments:

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_FAMILY_SAME_DRIVE_HOT_COPY` | off | `1`: allow a hot copy on the same drive as the model (single-read records). Stays an experiment until it is tested on a Mac whose models and hot copy share one drive (3.2 could not: the development Mac keeps its copy on another drive). | experiment |
| `ORIGAMI_FAMILY_GROUPED_DECODE` | on | `0`: compute each expert projection separately instead of grouped (the exact reference path); its saved prompts are kept apart from the grouped path's. | debug |
| `ORIGAMI_NEMOCHONK_DRAFTER` | unset | NemoChonk only, exact replies only: speculative decode. A DFlash2 drafter's folder (`config.json` and `model.safetensors` of TensorFold's NemoChonk-Nano-95B-A7B-DFlash2; about 2.2 GB with its 4,096-position context, taken from the expert cache), or `lookup` (drafts copied from earlier in the conversation, no weights). Each round reads the emitted token and its drafts in one verify block whose every row has one-row decode's bits, and keeps the rows the sampler then reproduces, so replies are plain decode's token for token, greedy or sampled; drafting pauses while it does not pay. Status `speculation` (rounds, drafted, accepted, paused); request counters `decode.speculation_*` (rounds, drafted, accepted, paused, draft and round seconds). Decided by the real-model window (acceptance and tok/s against plain decode): the default with a drafter path setting, or deleted, by 3.6. | experiment |
| `ORIGAMI_NEMOCHONK_EARLY_READS` | on | `0`: NemoChonk decode reads a block's missing routed experts only after its mixer, as before. On (the default), each MoE block's router runs on the block's input before the mixer, and the experts it picks are read while the GPU runs the mixer (the same bits: `moe` routes again to the same picks). Bench: hides about 1 ms of a 1 ms read a layer. Kept only for the real-model window's old arm; deleted after it, by 3.6. | experiment |
| `ORIGAMI_NEMOCHONK_DRAFTS` | `2` | With `ORIGAMI_NEMOCHONK_DRAFTER`: most drafted tokens a round (1–7). Each verified row reads its own routed experts, so on a Mac that streams experts more drafts cost reads. Goes with that switch. | experiment |
| `ORIGAMI_DEEPSEEK_DRAFTER` | unset | DeepSeek-V4.1-Flash only, exact replies only: `lookup` turns on speculative decode with drafts copied from earlier in the conversation (no weights; the GGUFs carry no MTP or DSpark tensors). The same verify blocks and pay-or-stop rounds as `ORIGAMI_NEMOCHONK_DRAFTER`, so replies are plain decode's token for token; a block reads every row's experts, so it pays only where drafts are mostly accepted (estimated from production's read-bound tokens: under +10% at prompt lookup's acceptance). Same status and counters. Decided by the real-model window (tok/s against plain decode on the 1214): the default or deleted by 3.6. GLM has no verify block. | experiment |
| `ORIGAMI_DEEPSEEK_DRAFTS` | `1` | With `ORIGAMI_DEEPSEEK_DRAFTER`: most drafted tokens a round (1–7). Goes with that switch. | experiment |
| `ORIGAMI_QWEN_DRAFTER` | unset | Qwen only, exact replies only: speculative decode with one draft a round. `mtp` (the head loaded by the `speculation` setting, which this replaces: no numeric pair step) or `lookup` (drafts copied from earlier in the conversation, no weights). The token and its draft are read in one verify step whose two rows each run the one-row decode kernels (plain decode's bits); the draft is kept only when the sampler, drawing from the first row's logits as plain decode does, picks it, else the step keeps its first row. So replies are plain decode's token for token, greedy or sampled; drafting pauses while it does not pay. Request counters `decode.speculation_*`. Decided by a real-model window (exactness and tok/s against plain decode): the default with a drafter setting, or deleted, by 3.6. | experiment |
| `ORIGAMI_FAMILY_GROUPED_GATE_UP` | on | `0`: compute the gate and up projections separately during a reply. | debug |
| `ORIGAMI_FAMILY_PHASE_TIMING` | off | `1`: time each host-side phase of a request and report it in the status; log the SHA-256 digests of the state and logits a reply starts from and of each decode step's logits and the state it ends at, to compare runs. | debug |
| `ORIGAMI_FAMILY_ROUTE_TRACE` | off | `1`: record which experts each token was routed to (bounded), with their weights, the next layer's guess and which experts were in memory, and report it in the status. | debug |
| `ORIGAMI_KERNEL_PROFILE` | off | `1`: GPU time per kernel (each compute encoder timed by counter samples at its start and end), its encoders, dispatches and the weight and state bytes it reads and writes, and GPU time per command-buffer label, in the request's phase counters (`kernel_seconds.<kernel>`, `kernel_bytes.<kernel>`, `command_seconds.<label>`, …). Output and arithmetic are unchanged; small kernels read a few microseconds slower each. | debug |
| `ORIGAMI_FAMILY_PREFETCH_OBSERVATIONS` | off | `1`: record how guessed reads turned out and report it in the status, with the last 256 hedge decisions (`hedge_trace`). | debug |
| request `origami_tune.delayed_experts` `{"version": 2, "max_experts": n, "max_layers_late": l}` | off | Qwen, with a level other than exact, from this Mac only: every late expert but the heaviest of a layer joins at the first attention boundary after its read lands, at most `n` (1–32, default 4) pending at once and at most `l` (1–8, default 2) layers late, where the token waits for it; `"early_demand": true` keeps the early expert reads the default decode path has. **Changes replies** (and between runs). Counters `delayed_*` in the request record. Decided by 3.3.5's test windows against the bar (ROADMAP 0.19 item 15): a named level or deleted. | experiment |
| request `origami_thinking_only` | `false` | `true`: a level other than exact applies only inside the think block; from the token after `</think>` (or a tool call's opener) the reply decodes exact; a reply without thinking is exact. **Changes replies** where the level does. Decided by 3.3.5's window 1 (ROADMAP 0.19 item 16): a setting or deleted. | experiment |

## Variables read only by the checks

These are read by `engine-checks` and the scripts in `Tests/`, never by the server.

| Name | What it does |
|---|---|
| `ORIGAMI_MODEL` | A model folder for the checks that can also run on a real model (tokenizer, quality dial, group-32 conversion, tool syntax, vision). In `Tests/cli-checks.sh` it is the `model` setting, like the other `ORIGAMI_<SETTING>` variables there. |
| `ORIGAMI_VISION_REFERENCE` | With `ORIGAMI_MODEL`: a folder with a reference capture of the vision part, to compare against. |
| `ORIGAMI_DEEPSEEK_MMPROJ` | DeepSeek's vision projector (`mmproj-…gguf`), for the check of its vision tower against the reference. |
| `ORIGAMI_DEEPSEEK_VISION_REFERENCE` | With `ORIGAMI_DEEPSEEK_MMPROJ`: a folder written by `scripts/deepseek-vision-reference.py` (the reference's patches and output for one image). |
| `ORIGAMI_IMAGE_LINK` | An image URL, to check fetching a real image link. |
| `ORIGAMI_FAMILY_GGUF` | A family GGUF (GLM, DeepSeek or NemoChonk) for `family_reference_logits`. |
| `ORIGAMI_BENCH_GGUF` | The real-width NemoChonk GGUF `--bench-family-prefill nemochonk` reads. |
| `ORIGAMI_NEMOCHONK_TINY` | The tiny NemoChonk GGUF for `nemochonk_verify_matches_decode`, `nemochonk_speculation_matches_decode` and `nemochonk_half_state_close_to_f32` (default `~/nemochonk-work/fixture/tiny-nemochonk.gguf`). |
| `ORIGAMI_NEMOCHONK_DRAFTER_DIR` | The DFlash2 drafter folder for `nemochonk_drafter_matches_reference` (default `~/nemochonk-work/drafters/dflash2`, its reference output in the sibling `dflash2-check`). |
| `ORIGAMI_FAMILY_REFERENCE` | A folder of `<name>.tokens.json` and `<name>.logits.json` reference logits for `family_reference_logits`. |
| `ORIGAMI_FAMILY_PROMPTS` | Comma-separated prompt names to limit `family_reference_logits` to. |
| `ORIGAMI_STATE_PRECISION` | The `state_precision` setting; `f16` also makes `family_reference_logits` load NemoChonk with its per-position state in half. |
| `ORIGAMI_FAMILY_EXPERT_GB` | Expert memory in GB for `family_reference_logits` (default: what is free). |
| `ORIGAMI_NEMOCHONK_FIXTURES` | A folder of llama.cpp's NemoChonk tokenizations (`nemochonk-vocab.gguf`, `tok-*.json`, `chat-*.json`) for `nemochonk_tokenizer_matches_llama_cpp`. |
| `ORIGAMI_NEMOCHONK_MMPROJ` | NemoChonk's vision projector (`mmproj-…gguf`), for `nemochonk_vision_matches_llama_cpp`. |
| `ORIGAMI_NEMOCHONK_VISION_REFERENCE` | With `ORIGAMI_NEMOCHONK_MMPROJ`: a folder of llama.cpp's image tokens and embeddings for one picture (`image.png`, `nemochonk-vocab.gguf`, `layout.json`, `embeddings.f32`). |
| `ORIGAMI_FAMILY_DECODE` | Tokens to decode after the first prompt in `family_reference_logits` (default 16). |
| `ORIGAMI_CONVERT_GLM` | A GLM-5.3-Flash safetensors folder, to check converting a few layers. |
| `ORIGAMI_CONVERT_LAYERS` | Which layers that check converts (default `0,3`). |
| `ORIGAMI_SYNTHETIC_WRITE_REFERENCE` | `1`: `synthetic_glm_end_to_end` and `synthetic_deepseek_end_to_end` write their reference (`Tests/Fixtures/synthetic/`) instead of comparing; only after a change meant to alter output. |
| `ORIGAMI_TUNING_HOST` | Set by `Tests/tuning-flow-checks.py` and `Tests/tune-memory-checks.py` and read by `origami tune`: a JSON object of fixed host readings (`memory_bytes`, `swapout_bytes`, `memory_pressure`, `thermal_state`, `low_power`) in place of the Mac's, so the check does not depend on the swapping of the machine running it; `minute_seconds` shortens a minute of the tuning time limit, so the time-limit checks take seconds, and `reported_timing` makes it take each reply's first-token and writing seconds from the fixture (`usage.check_timing`) instead of the clock. |
| `ORIGAMI_AUTO_MEASURE_IDLE` | Seconds without a request before `memory_auto_measure` measures (default 1800). A test aid, to see it start without waiting half an hour; `Tests/auto-measure-checks.py` sets it to 1. |
| `ORIGAMI_TEST_WORKER` | A program `origami serve` starts in place of the model process, with the same arguments. `Tests/dashboard-control-checks.py` sets it to a stub that answers as a loaded model, to check what the dashboard says about a running model without one. |
| `ORIGAMI_TEST_MOVE_PAUSE` | A file name: while that file exists, a move that copies stops after its copy (before the originals are compared) and creates `<file>.copied`, for at most 30 s. `Tests/dashboard-control-checks.py` sets it to write a source file during a move. |
| `ORIGAMI_TEST_CANARY_AT_LOAD` | `1`: the saved prompts' canary probe runs at every load, also for a new or empty folder (whose canary is otherwise written while idle once something is saved), and a folder without a canary takes this build's at once. For the real-model check that two loads give the same canary; never for serving. |
| `ORIGAMI_TEST_HOST` | A synthetic Mac for `origami setup`: a JSON object of `memory_gb`, `gpu` and `drives` (each `id`, `name`, `path`, `kind` internal, thunderbolt, usb or other, `free_gb`, `total_gb`, `ownership`) in place of this Mac's. With it, setup never installs a login service. `Tests/setup-wizard-checks.py` and `Tests/cli-checks.sh` set it. |
| `ORIGAMI_TEST_BUILDS` | A file in the shape of `Sources/origami/VettedBuilds.swift`'s list that `origami setup` offers instead, so `Tests/setup-wizard-checks.py` can download small files from its stub of the Hub. |
| `ORIGAMI_TEST_UPDATE_FEED` | A stub release feed on `http://127.0.0.1:<port>/` (any other address is ignored) that the update check asks in place of GitHub's releases API. `Tests/update-check-checks.py` serves one; `Tests/cli-checks.sh`, `Tests/dashboard-control-checks.py` and `Tests/front-ingress-checks.py` point it at a closed port so no check talks to GitHub. |
| `ORIGAMI_TEST_VOLUMES` | Folders that stand in for the mounted drives, as `folder=uuid,…`, for `origami relink`, `doctor`, `model list` and the storage map. `Tests/cli-checks.sh` sets it to check a renamed drive without one. |
| `ORIGAMI_TEST_LAUNCHCTL` | A program `origami service install` and `remove` run in place of `/bin/launchctl`. `Tests/cli-checks.sh` sets it to a stub, with a temporary `HOME`, to check the plist and the launcher copy without loading a job. |
| `ORIGAMI_JOB` | Set by the server for the commands it runs as a dashboard job. `origami tune` started by hand asks the server whether tuning may start (the dashboard's rule and words); one the server started as a job has passed that check already. |
| `ORIGAMI_UNKNOWN_CREDENTIAL` | A dummy variable set by a check to prove unknown variables are never recorded. |

Checks that need one of these report "skipped" with the reason when it is not set.

Not an `ORIGAMI_` variable, but read the same way: `HF_ENDPOINT` (as Hugging Face's own tools read it) points
downloads and header checks at a mirror of the Hub instead of huggingface.co; a token (`HF_TOKEN`) is only ever sent
to huggingface.co. `Tests/setup-wizard-checks.py` points it at its stub.

## Names that look like variables but are not

`ORIGAMI_EXACT_IO_H`, `ORIGAMI_DEVICE_PROBE_H`, `ORIGAMI_KV_ARGS`, `ORIGAMI_MM_TABLE`, `ORIGAMI_MV_BATCH`,
`ORIGAMI_MV_GATHER`, `ORIGAMI_MV_ROWS`, `ORIGAMI_MV_TABLE`, `ORIGAMI_PAGED_KV`, `ORIGAMI_FRAG` and the `ORIGAMI_PV_*`
and `ORIGAMI_QK_*` names are C and Metal macros inside the sources. `ORIGAMI_TUNING_OUTCOME`
is a marker line that a tuning run prints for the dashboard to read.
