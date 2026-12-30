# Origami

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo-light.png">
    <img src="docs/images/logo-light.png" width="660" alt="Origami: a paper crane over the name, drawn in characters">
  </picture>
</p>

**Run a 300 GB AI model on a 32 GB Mac.** Origami keeps the busy part of a model in memory and streams the rest from your SSD
at the moment it is needed. You get models built for servers, private and free, on the Mac you already own.

- **Fast enough to work with.** On an M2 Pro Mac mini with 32 GB, Mistral 5 Nano writes up to 15 tokens a second, deep into a
  30,000-token conversation, and Qwen3.8-Flash-Next, a 110 GB model, up to 12. Both are faster than most people read.
- **Follow-ups start in about a second.** Origami remembers what it has read, even after a restart.
- **Works with the apps you use.** Claude Code, Codex, Open WebUI and anything made for OpenAI, Anthropic or Ollama.
- **The model's own answers.** By default Origami takes no shortcuts with the model you chose.

![Origami's dashboard while Qwen3.8-Flash-Next writes: a paper crane drawn in characters over the figure 12.4, tokens a second, right now, at its usual speed on this Mac](docs/images/dashboard-now.png)

*A real session: Qwen3.8-Flash-Next (110 GB) on an M2 Pro Mac mini with 32 GB, Origami 3.7.3.5.*

## Get started

With [Homebrew](https://brew.sh) and Apple's Command Line Tools 26 or later (`xcode-select --install`):

```sh
brew install janji/origami/origami    # builds it on your Mac, about 10 minutes
origami setup                         # asks a few questions, downloads a model, tests it
origami dashboard                     # opens the dashboard in your browser
```

In `origami setup`, pressing Return at every step is a good choice. It also offers to start Origami when you log in;
otherwise start it with `origami serve`.

The [guide](docs/guide.md) walks through all of it.

<details>
<summary>Build it without Homebrew</summary>

```sh
git clone https://github.com/janji/origami.git
cd origami
swift build -c release
sudo mkdir -p /usr/local/bin && sudo ln -sf "$PWD/.build/release/origami" /usr/local/bin/origami
```

Keep the folder: the link points into it. If the build stops with `Could not initialize build system`, add
`--build-system native`.
</details>

## Connect your apps

| App | Setting |
|---|---|
| Any OpenAI app (Open WebUI and others) | base URL `http://127.0.0.1:11439/v1`, any key |
| Claude Code and Anthropic apps | `ANTHROPIC_BASE_URL=http://127.0.0.1:11439` |
| Ollama apps | `OLLAMA_HOST=127.0.0.1:11439` |

For coding agents, allow longer conversations first: `origami config set context 32k`. Recipes for Codex, Pi, other
devices on your network and more: [Connecting apps](docs/integration.md).

## Pick a model

| Model | Choose it for | Download |
|---|---|---|
| **Qwen3.8-Flash-Next** | Everyday chat, coding and images. **Start here.** | 85 GB |
| **Mistral 5 Nano** (NemoChonk 95B) | The fastest, and the smallest download. Text and images. | 43 GB |
| **DeepSeek-V4.1-Flash** | The biggest that setup offers, for when the answer matters more than the wait. Text and images. | 224 GB |
| **GLM-5.3-Flash** | A second opinion on hard questions, at its own pace. Text only. | 120 GB |

`origami setup` offers these four. The much larger Mistral 5 Flash (422B) and other builds are added by hand: [Models](docs/models.md).

## Made for the Mac you have

You do not need a new Mac or a lot of memory. Origami is developed on an M2 Pro with 32 GB and tuned
for machines like it. In our [November 2026 comparison](docs/performance.md#next-to-other-engines-november-2026) on that Mac it read
a long prompt more than twice as fast as Strata and Slotstream.

With more memory it flies: on an M4 Max with 128 GB, a user saw about 30 tokens a second.

A long document takes a moment the first time (about 27 s for 5,000 tokens, some 7 pages); after that, questions about it start in
one to two seconds. DeepSeek and GLM are slower than Qwen. [Every measurement, model by model](docs/performance.md).

DeepSeek is quicker at `dynamic`, the [quality level](docs/models.md#quality-dial) that takes shortcuts only where the model is sure
of the next word. On that Mac in December 2026 it wrote 5.7 to 7.6 tokens a second, against 3.4 for its exact replies,
and every answer it finished was right: 14 of 14 checkable coding, tool and arithmetic tasks (exact: 15 of 15). `fast` wrote
6.9 on the first nine tasks and got two of them wrong. A small check: 16 tasks, one run each, thinking off, no hot copy.
Turn it on with `origami config set quality dynamic`. `close`, from 3.7.3, sits between the two: slower than `dynamic`, nearer to exact.

## What you get

- **A dashboard you read at a glance.** The speed right now, every reply of the day as a point of light, and each drive as a sheet of
  paper cut to true size, so you see what takes the room. It warns you only when something is really out of the ordinary.
- **A good neighbour.** Origami gives memory back when other apps need it. `origami stop` frees all of it.
- **Everything agents need.** Tool calls, images, JSON output and thinking controls work in all three APIs.
- **Even shorter waits on long texts, if you want.** A small second model picks the parts that matter for your question:
  34 s to the first word instead of 91 on a 16,000-token text. The main model does not see the rest.
  [How to turn it on](docs/integration.md#shorter-long-texts).

![The same page further down: 99% of the prompt reused, first word after 1 second, 4,467 tokens in context, and 25 replies of the day as dots, higher and brighter the faster they were written](docs/images/dashboard-day.png)

## Will it run on my Mac?

You need:

- **Apple Silicon** (M1 or later) with **macOS 15** or later;
- **32 GB of memory** recommended, 24 GB at least. 16 GB starts, but is very slow;
- **a fast SSD** with room for the model: about 120 GB free for Qwen.

Tested on an M2 Pro (32 GB), an M4 Max (128 GB, by a user) and an M1 MacBook Air (16 GB). Other Macs should work;
if you try one, please [tell us how it went](https://github.com/janji/origami/issues) with the output of `origami report`.

## Updating

Origami tells you on the dashboard when there is a new version; it installs nothing by itself. Update with
`brew upgrade origami`, or run `origami update` to see the steps. [What changed in each release](CHANGELOG.md).

## Privacy

Your prompts and replies stay on your Mac: no account, no cloud. Origami goes online only to download a model you ask for, to fetch an image a
request links to, and once a day to look for a new version (`origami config set update_check false` turns that off).

## Learn more

| | |
|---|---|
| [Guide](docs/guide.md) | Start here: every feature in short |
| [Troubleshooting](docs/troubleshooting.md) | It is slow, or something does not work |
| [Settings](docs/settings.md) | Every setting, memory and drives |
| [Dashboard](docs/dashboard.md) | Every control explained |
| [Models](docs/models.md) | Formats, smaller builds, quality levels |
| [Performance](docs/performance.md) | Measurements on each Mac |
| [How it works inside](INTERNALS.md), [contributing](CONTRIBUTING.md), [roadmap](ROADMAP.md) | For developers |

## License

Origami is free and open source under the [Apache License 2.0](LICENSE). It builds on
[SlotStream](https://github.com/carloslfu/slotstream), [MLX](https://github.com/ml-explore/mlx), Ollama, ggml and
[Splash](https://github.com/paperniuk/splash) ([notices](THIRD_PARTY_NOTICES.md)). The models are not part of it: each
has its publisher's [own license](docs/model-licenses.md).
