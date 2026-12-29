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
| `ORIGAMI_API_KEY` | unset | The API key every request must carry (the `api_key` setting); keeps it off the command line. | setting |
| `ORIGAMI_STORES`, `ORIGAMI_SPECULATION` | unset | Retired in 3.7.0 with their settings: ignored, and the start says so. Remove them. | retired |
| `ORIGAMI_EXPERT_BITS` | unset | Retired (`expert_bits` is gone): the model's own experts run, and start, `status` and `doctor` say the variable is still set. Remove it. | retired |

`HF_TOKEN` (not an Origami variable) is used for gated Hugging Face downloads.

## Shared engine switches

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_MEMORY_CALIBRATION` | unset | Set by the server on a model it loads at a limit `origami tune --memory` measures (every model): its memory history goes to a throwaway file, so the trial neither uses nor changes what this Mac learned. Not for users. | internal |

## Model engine switches

These are read by the engine every model runs on (`Sources/OrigamiEngine/Family/`).

| Name | Default | What it does | Status |
|---|---|---|---|
| `ORIGAMI_FAMILY_PHASE_TIMING` | off | `1`: time each host-side phase of a request and report it in the status; log the SHA-256 digests of the state and logits a reply starts from and of each decode step's logits and the state it ends at, to compare runs. | debug |
| `ORIGAMI_FAMILY_ROUTE_TRACE` | off | `1`: record which experts each token was routed to (bounded), with their weights, the next layer's guess and which experts were in memory, and report it in the status. | debug |
| `ORIGAMI_FAMILY_PREFETCH_OBSERVATIONS` | off | `1`: record how guessed reads turned out and report it in the status, with the last 256 hedge decisions (`hedge_trace`). | debug |

## Variables read only by the checks

These are read by `engine-checks` and the scripts in `Tests/`, never by the server.

| Name | What it does |
|---|---|
| `ORIGAMI_MODEL` | A model folder for the checks that can also run on a real model (tokenizer, quality dial, tool syntax). In `Tests/cli-checks.sh` it is the `model` setting, like the other `ORIGAMI_<SETTING>` variables there. |
| `ORIGAMI_VISION_REFERENCE` | A folder with a reference capture of Qwen's image preparation (patches and positions of one image), to compare against. |
| `ORIGAMI_DEEPSEEK_MMPROJ` | DeepSeek's vision projector (`mmproj-…gguf`), for the check of its vision tower against the reference. |
| `ORIGAMI_DEEPSEEK_VISION_REFERENCE` | With `ORIGAMI_DEEPSEEK_MMPROJ`: a folder written by `scripts/deepseek-vision-reference.py` (the reference's patches and output for one image). |
| `ORIGAMI_PROMPT_READER` | The small model's GGUF (the `prompt_reader` setting's), for `prompt_reader_keeps_evidence`. |
| `ORIGAMI_READER_CASES` | With `ORIGAMI_PROMPT_READER`: a JSON file of long texts, each with its question and the lines that must be kept. |
| `ORIGAMI_READER_SHARE` | The share of each text that check keeps (default 0.3). |
| `ORIGAMI_READER_OUT` | A file where that check writes each shortened text and its timings. |
| `ORIGAMI_READER_TOKENS` | With `ORIGAMI_PROMPT_READER`: a JSON list of texts and token ids; that check then compares only the tokenizer, without the GPU. |
| `ORIGAMI_IMAGE_LINK` | An image URL, to check fetching a real image link. |
| `ORIGAMI_FAMILY_GGUF` | A GGUF (Qwen, GLM, DeepSeek or NemoChonk) for `family_reference_logits`. |
| `ORIGAMI_BENCH_GGUF` | The real-width GGUF `--bench-family-prefill nemochonk` or `qwen` reads. |
| `ORIGAMI_NEMOCHONK_TINY` | The tiny NemoChonk GGUF for `nemochonk_verify_matches_decode`, `nemochonk_speculation_matches_decode` and `nemochonk_half_state_close_to_f32` (default `~/nemochonk-work/fixture/tiny-nemochonk.gguf`). |
| `ORIGAMI_NEMOCHONK_TINY_TOKENS` | The prompt for `nemochonk_half_state_close_to_f32`, a JSON array of token ids (default `~/nemochonk-work/fixture/seq40.tokens.json`). |
| `ORIGAMI_NEMOCHONK_TINY_FLASH` | The tiny NemoChonk Flash GGUF for `nemochonk_quality_levels`, beside `ORIGAMI_NEMOCHONK_TINY` (default `~/nemochonk-work/fixture-flash/tiny-nemochonk-flash.gguf`). |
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
| `ORIGAMI_SYNTHETIC_WRITE_REFERENCE` | `1`: `synthetic_glm_end_to_end`, `synthetic_deepseek_end_to_end` and `synthetic_qwen_end_to_end` write their reference (`Tests/Fixtures/synthetic/`) instead of comparing; only after a change meant to alter output. |
| `ORIGAMI_TUNING_HOST` | Set by `Tests/tuning-flow-checks.py` and `Tests/tune-memory-checks.py` and read by `origami tune`: a JSON object of fixed host readings (`memory_bytes`, `swapout_bytes`, `memory_pressure`, `thermal_state`, `low_power`) in place of the Mac's, so the check does not depend on the swapping of the machine running it; `minute_seconds` shortens a minute of the tuning time limit, so the time-limit checks take seconds, and `reported_timing` makes it take each reply's first-token and writing seconds from the fixture (`usage.check_timing`) instead of the clock. |
| `ORIGAMI_TEST_WORKER` | A program `origami serve` starts in place of the model process, with the same arguments. `Tests/dashboard-control-checks.py` sets it to a stub that answers as a loaded model, to check what the dashboard says about a running model without one. |
| `ORIGAMI_TEST_START_SILENCE` | Seconds a starting model process may print nothing before the front gives it up (600 otherwise). `Tests/front-stream-checks.py` sets it. |
| `ORIGAMI_TEST_MOVE_PAUSE` | A file name: while that file exists, a move that copies stops after its copy (before the originals are compared) and creates `<file>.copied`, for at most 30 s. `Tests/dashboard-control-checks.py` sets it to write a source file during a move. |
| `ORIGAMI_TEST_CANARY_AT_LOAD` | `1`: the saved prompts' canary probe runs at every load, also for a new or empty folder (whose canary is otherwise written while idle once something is saved), and a folder without a canary takes this build's at once. For the real-model check that two loads give the same canary; never for serving. |
| `ORIGAMI_TEST_HOST` | A synthetic Mac for `origami setup`: a JSON object of `memory_gb`, `gpu` and `drives` (each `id`, `name`, `path`, `kind` internal, thunderbolt, usb or other, `free_gb`, `total_gb`, `ownership`) in place of this Mac's. With it, setup never installs a login service. `Tests/setup-wizard-checks.py` and `Tests/cli-checks.sh` set it. |
| `ORIGAMI_TEST_BUILDS` | A file in the shape of `Sources/origami/VettedBuilds.swift`'s list that `origami setup` offers instead, so `Tests/setup-wizard-checks.py` can download small files from its stub of the Hub. |
| `ORIGAMI_TEST_UPDATE_FEED` | A stub release feed on `http://127.0.0.1:<port>/` (any other address is ignored) that the update check asks in place of GitHub's releases API. `Tests/update-check-checks.py` serves one; `Tests/cli-checks.sh`, `Tests/dashboard-control-checks.py` and `Tests/front-ingress-checks.py` point it at a closed port so no check talks to GitHub. |
| `ORIGAMI_TEST_VOLUMES` | Folders that stand in for the mounted drives, as `folder=uuid,…`, for `origami relink`, `doctor`, `model list` and the storage map. `Tests/cli-checks.sh` sets it to check a renamed drive without one. |
| `ORIGAMI_TEST_LAUNCHCTL` | A program `origami service install` and `remove` run in place of `/bin/launchctl`. `Tests/cli-checks.sh` sets it to a stub, with a temporary `HOME`, to check the plist and the launcher copy without loading a job. |
| `ORIGAMI_JOB` | Set by the server for the commands it runs as a dashboard job. `origami tune` started by hand asks the server whether tuning may start (the dashboard's rule and words); one the server started as a job has passed that check already. A command run with it stops when the server that started it is gone. |
| `ORIGAMI_UNKNOWN_CREDENTIAL` | A dummy variable set by a check to prove unknown variables are never recorded. |

Checks that need one of these report "skipped" with the reason when it is not set.

Not an `ORIGAMI_` variable, but read the same way: `HF_ENDPOINT` (as Hugging Face's own tools read it) points
downloads and header checks at a mirror of the Hub instead of huggingface.co; a token (`HF_TOKEN`) is only ever sent
to huggingface.co. `Tests/setup-wizard-checks.py` points it at its stub.

## Names that look like variables but are not

`ORIGAMI_EXACT_IO_H`, `ORIGAMI_DEVICE_PROBE_H`, `ORIGAMI_MM_TABLE`, `ORIGAMI_MV_BATCH`, `ORIGAMI_MV_GATHER`,
`ORIGAMI_MV_MULTI`, `ORIGAMI_MV_MULTI_ALL`, `ORIGAMI_MV_ROWS`, `ORIGAMI_MV_TABLE`, `ORIGAMI_UNALIGNED_READ_PIECE` and
`ORIGAMI_UNALIGNED_PIECE_ALIGN` are C and Metal macros inside the sources. `ORIGAMI_TUNING_OUTCOME`
is a marker line that a tuning run prints for the dashboard to read.
