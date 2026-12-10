# Benchmark helpers

Scripts for measuring an Origami build on your own machine. They never change your configuration, models or
running servers; each run writes into a new output folder you name. Inputs (request bodies, launch manifests,
encoded prompts) are yours to supply: nothing here ships measurements.

- `stream_request.py`: sends one or more OpenAI-style streaming chat requests to a running server and records every frame and the server's usage.
- `origami_compare.py`: runs a "before" and a "candidate" `origami` binary one after the other, each in a fresh isolated process, on the same request.
- `family_features.py`: screens optional engine features (variants of `origami_tune` settings) in one loaded candidate process per model family.
- `monitor_origami_resources.py`: watches memory, swap, pressure, thermal state and disk while a comparison runs, and interrupts it when a limit is crossed.
- `sample_device_counters.py`: samples the storage driver's read and write counters over a test window (read-only; counters include other processes).
- `quality_tasks.py`: 12 checkable tasks (code run against hidden tests, long tool results, math, format constraints, an agent tool call), each scored right or wrong by code; runs against a running server, `--compare` two result files (exact against a fast mode or a low-bit build), `--self-test` checks every scorer offline.
- `replay_runner.py`: replays recorded chat turns (request bodies as the client sent them) against a running server: each turn at exact with its reply tokens, then each "leg" (a quality level or setting, as extra request fields) decoded along that reply (`origami_teacher_tokens`); every request's record is taken from the server's own record folder.
- `replay_tables.py`: markdown tables from those runs: levels against exact (speed, agreement, the bar of 10% faster and at most 1 point lost per 8% gained, per part of the reply), and A/B pairs of two builds (first word, tok/s, bytes per device, misses per token, tokens equal).
- `stub_origami.py`: a stand-in server (status, start/stop, streaming replies with token IDs and agreement, request records) for trying these scripts without a model.
- `prompt_lookup.py`: replays a prompt-lookup drafter over agent session logs (Pi's) with Qwen's tokenizer and template: share of reply positions with a proposal, accepted tokens, tokens per cycle and the extra-row cost each setting can afford, per part of the reply; `--self-test` runs offline.
- `native_compare.py`: shared process ownership and host-snapshot helpers the scripts above import, plus a driver for other engines given a launch manifest.

Run `--help` on any script for its arguments. Unit tests (no server, model or GPU):
`python3 -B -m unittest discover -s Tools/bench`.
