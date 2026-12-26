# Origami

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/images/logo-light.png">
    <img src="docs/images/logo-light.png" width="660" alt="Origami: a paper crane over the name, drawn in characters">
  </picture>
</p>

**Run AI models that are far bigger than your Mac's memory.** Origami keeps the busy part of a model in memory and reads
the rest from the SSD as it is needed. A 224 GB model runs on a 32 GB Mac.

Everything stays on your Mac. The apps you already use connect to it as they would to OpenAI, Anthropic or Ollama.

**Made for older Macs.** Origami is developed on an M2 Pro Mac mini with 32 GB and tuned first for machines like it, where it
arguably gives the best performance of any engine of its kind. In our [November 2026 comparison](docs/performance.md#next-to-other-engines-november-2026)
on that Mac it read a long prompt about as fast as Splash, which wrote a little faster, and more than twice as fast as Strata
and Slotstream.

![The dashboard's Now tab: the model, its writing speed, where the last request's time went, memory, health and the requests](docs/images/dashboard-now.png)

*The dashboard in Origami 3.6, showing an example coding session.*

## Will it run on my Mac?

You need:

- **Apple Silicon** (M1 or later) with **macOS 15** or later;
- **32 GB of memory** recommended, 24 GB at least. 16 GB starts, but is very slow;
- **a fast SSD** with room for the model: about 120 GB free for the default one.

Tested on an M2 Pro (32 GB), an M4 Max (128 GB, by a user) and an M1 MacBook Air (16 GB). Other Macs should work;
if you try one, please [tell us how it went](https://github.com/janji/origami/issues) with the output of `origami report`.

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

## Which models?

| Model | Good to know | Download | Tokens a second, M2 Pro 32 GB |
|---|---|---|---|
| **Qwen3.8-Flash-Next** | The one to start with. Text and images. | 85 GB | about 9 (without a hot copy) |
| **Mistral 5 Nano** (NemoChonk 95B) | Text and images. | 43 GB, or 55 GB (the one measured) | 7 to 12 |
| **DeepSeek-V4.1-Flash** | Text and images. | 224 GB | about 4 |
| **GLM-5.3-Flash** | Text only. | 120 GB | about 2 |

`origami setup` offers Qwen, GLM and DeepSeek. Mistral 5 Nano, the much larger Mistral 5 Flash (422B) and other builds
are added by hand: [Models](docs/models.md).

A token is about three quarters of a word: 10 a second is faster than most people read. DeepSeek and GLM are
the 2- and 3-bit builds that setup recommends.

## How fast is it?

How long Qwen takes to start answering, on an M2 Pro with 32 GB (typical times from everyday use in December 2026, with
Origami 3.3 to 3.6 and a similar build):

| New text to read | Wait for the first word |
|---|---|
| A short question or follow-up | about 3 s |
| 1,500 tokens (2 pages) | 13 s |
| 5,600 tokens (8 pages) | 37 s |
| 14,400 tokens (20 pages) | 88 s |

Only new text counts: what it has read before in a conversation comes back in seconds. The first replies after a start are the
slowest. More memory helps most: on an M4 Max with 128 GB, a user saw about 30 tokens a second.

These numbers were recorded on different days and with different versions, so take them as a guide.
[More measurements](docs/performance.md).

## What else it does

- **Remembers what it has read.** Follow-up questions and repeated prompts start fast, even after a restart.
- **True to the model by default.** Origami's shortcuts for more speed are optional and always labelled.
- **Shorter waits on long texts, if you want** (new in 3.6). A small second model picks the parts that matter for your
  question: 34 s to the first word instead of 91 on a 16,000-token text. The model does not see the rest.
  [How to turn it on](docs/integration.md#shorter-long-texts).
- **Shares your Mac.** It gives memory back when other apps need it. `origami stop` frees all of it.
- **Tells you what is wrong.** The dashboard explains why a reply was slow, and `origami doctor` says what to fix.
- **Works with tools.** Tool calls, images, JSON output and thinking controls work in all three APIs.

## Updating

Origami tells you on the dashboard when there is a new version; it installs nothing by itself. Update with
`brew upgrade origami`, or run `origami update` to see the steps. [What changed in each release](CHANGELOG.md).

## Privacy

Your prompts and replies stay on your Mac. Origami goes online only to download a model you ask for, to fetch an image a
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
