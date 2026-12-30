/// The builds `origami setup` offers for each model: the one data file a release updates. Every figure is one the
/// repository's docs (README, docs/models.md, CHANGELOG, ROADMAP) or the 2026-11 runs behind them recorded: sizes from
/// the Hub survey of 2026-11-25, the docs or a real download, SHA-256s from the downloads that matched Hugging Face, scores from B2's 12
/// tasks (`Tools/bench/quality_tasks.py`) and the 14 checkable tasks of 2026-11-14. A figure not measured is left out
/// (null): the wizard then says "not measured". Only builds Origami has scored are listed (owner, 2026-11-29); speeds
/// are not, as they depend on the Mac and its drive. `ORIGAMI_TEST_BUILDS` (a file of this shape) replaces it in the checks.
///
/// Fields: `repo` and `files` (paths in the repo with their SHA-256, null when not pinned; no `files`: the repo's
/// top-level weights, configs and tokenizer, checked against the Hub's own SHA-256); `base`: a build these files are the
/// low-bit experts of (`origami model add --base`); `class`: D5's native / quantized once / lossy; `exact`: replies
/// are the published model's own; `bytes`: the download; `needs_bytes`: download and a conversion together;
/// `min_memory_gb`: the smallest Mac it ran on.
///
/// `qwen-iq3s` was scored with a larger n-gram table (Q8_0) than its download has, and its line says so (owner,
/// 2026-12-27); ROADMAP 3.7.1 scores the download itself.
///
/// A build without a score is not offered, nor is a family without a scored build (`Wizard.families`). Docs that change with a new build:
/// the table in docs/models.md, README's "Pick a model" and `origami setup`'s help (main.swift).
enum VettedBuilds {
    static let json = #"""
        {
          "updated": "2026-12-30",
          "models": {
            "qwen": {
              "name": "Qwen3.8-Flash-Next",
              "builds": [
                {
                  "id": "qwen-iq3s", "label": "ISTA-DASLab's GSQ-RCO IQ3_S, with its vision projector", "recommended": true,
                  "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "format": "GGUF IQ3_S",
                  "files": {
                    "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf": "4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3",
                    "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf": "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113",
                    "mmproj-Qwen3.8-Flash-Next-BF16.gguf": "b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0"
                  },
                  "class": "native", "exact": true, "bytes": 84525205664, "min_memory_gb": 32,
                  "scores": [{"tasks": "B2's 12 tasks", "passed": 11, "total": 12, "origami": "3.7.0", "settings": "exact, high effort; with a larger n-gram table than this download's"}]
                }
              ]
            },
            "glm": {
              "name": "GLM-5.3-Flash",
              "builds": [
                {
                  "id": "glm-ud-iq3xxs", "label": "Unsloth's UD-IQ3_XXS", "recommended": true,
                  "repo": "unsloth/GLM-5.3-Flash-GGUF", "format": "GGUF UD-IQ3_XXS",
                  "files": {
                    "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00001-of-00004.gguf": "632f4fabe03ea73d20c299c8ef00c4a16e47dd9ab3f1750a8585b92eb70dfa74",
                    "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00002-of-00004.gguf": "a4dba331fe92ffbd71317839cc1452c57f0b5b3f971a9e96ee5107f9a615cdac",
                    "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00003-of-00004.gguf": "5b728b5b263c662201ef4a4a2b12fb509fe230d012418d0ed37c220a8a5aa230",
                    "UD-IQ3_XXS/GLM-5.3-Flash-UD-IQ3_XXS-00004-of-00004.gguf": "4b6d16e0d1381e1b4b7eeb6c9799671bf98153a995be12e75e3da93cd97981d2"
                  },
                  "class": "native", "exact": true, "bytes": 120358051192, "min_memory_gb": 32,
                  "scores": [{"tasks": "B2's 12 tasks", "passed": 12, "total": 12, "origami": "3.1.8.3", "settings": "exact, high effort"}]
                },
                {
                  "id": "glm-ud-q4kxl", "label": "Unsloth's UD-Q4_K_XL", "repo": "unsloth/GLM-5.3-Flash-GGUF", "format": "GGUF UD-Q4_K_XL",
                  "files": {
                    "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00001-of-00006.gguf": null, "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00002-of-00006.gguf": null,
                    "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00003-of-00006.gguf": null, "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00004-of-00006.gguf": null,
                    "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00005-of-00006.gguf": null, "UD-Q4_K_XL/GLM-5.3-Flash-UD-Q4_K_XL-00006-of-00006.gguf": null
                  },
                  "class": "native", "exact": true, "bytes": 199697800568, "min_memory_gb": 32,
                  "scores": [{"tasks": "14 checkable tasks", "passed": 10, "total": 14, "origami": "3.1 (development build, 2026-11-15)", "settings": "exact"}]
                }
              ]
            },
            "deepseek": {
              "name": "DeepSeek-V4.1-Flash",
              "builds": [
                {
                  "id": "deepseek-iq2xxs", "label": "ISTA-DASLab's GSQ-RCO IQ2_XXS of the 1017 release", "recommended": true,
                  "repo": "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF", "format": "GGUF IQ2_XXS",
                  "files": {
                    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf": "f356f198561f56df36f7ab92d7238a926646d76de992c34f15bcb939a5f529b9",
                    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00002-of-00006.gguf": "25af3785ccf925f54137e1ead4c481a8952315dc0b1af6519a99407f67bce8f3",
                    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00003-of-00006.gguf": "8168d0998fc494def2e1952d83c131425a108660aae9d29190f5a8670ab62b48",
                    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00004-of-00006.gguf": "9eb9b4de1968f150dfc207eb31c27be9cd9b5666a9a6246bde8a22b184b4bee0",
                    "DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00005-of-00006.gguf": "7e35f6b4e6fc46f6c4b152b593d84d683c5ece695ae6ad734f556198c041bec1",
                    "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf": "3dac4c54893ad7aa89103c0028500eadc78e74112cef3a2930a97e67dc9fb4f3"
                  },
                  "class": "native", "exact": true, "bytes": 248828409568, "min_memory_gb": 32,
                  "memory": "6.2 GB always in memory; each expert takes 7-9 MiB",
                  "scores": [{"tasks": "B2's 12 tasks", "passed": 10, "total": 12, "origami": "3.1.8.3", "settings": "the dynamic level, not exact"}]
                },
                {
                  "id": "deepseek-1214-iq2xxs", "label": "AtomicChat's GSQ-RCO IQ2_XXS of the 1214 release, with its vision projector", "recommended": true,
                  "repo": "AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "format": "GGUF IQ2_XXS, Engram Q3_K",
                  "files": {
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf": "6dc8ea53ac8d2a3db43aee954b80b13f6e43c3cc2ed6f33d0bdf8fad1c7f8fff",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00002-of-00007.gguf": "88b0e2a33ccf45dc836aeeba101f00b66af255c675dcece7e72c59fad96d0c84",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00003-of-00007.gguf": "c54e1f6e0b73d74535f59659674de9b6b142611fa8e1d28189b5c1d925c96f6b",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00004-of-00007.gguf": "fe767d9528510fe33c1b41b0580cfbb66cfdbb8c1cae5c203542ca7bcc02fc09",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00005-of-00007.gguf": "fedaafc99b59a9366ea97a25bc9bc00e5c8e117fa1f6ce939f4921e0781f9417",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00006-of-00007.gguf": "94fe94bf30a2060355cec24645aa635e69752cea93a301b1b2160b635233a0e3",
                    "IQ2_XXS-Engram-Q3_K/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00007-of-00007.gguf": "5b00bbff550918c9e641b0260678b601293c1c344ab7e3bb3cc1fe261d45f50e",
                    "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf": "f64f55130b490ef480df81e86a6cfcdc03e644e0213168428633bc1cca7d1437"
                  },
                  "class": "native", "exact": true, "bytes": 223850973948, "min_memory_gb": 32,
                  "memory": "5.9 GB always in memory; each expert takes 7-9 MiB; reads images",
                  "scores": [{"tasks": "B2's 12 tasks", "passed": 12, "total": 12, "origami": "3.3.8", "settings": "exact"}]
                }
              ]
            },
            "nemochonk": {
              "name": "Mistral 5 Nano",
              "builds": [
                {
                  "id": "nemochonk-nano-iq3s", "label": "ISTA-DASLab's GSQ-RCO IQ3_S, with its vision projector", "recommended": true,
                  "repo": "ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF", "format": "GGUF IQ3_S",
                  "files": {
                    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf": "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409",
                    "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf": "73afb1538d1e1d8a46d317aab9096f86b02ca5f00cb0146cf77f840000cd74cf"
                  },
                  "class": "native", "exact": true, "bytes": 43340600864, "min_memory_gb": 32,
                  "scores": [{"tasks": "B2's 12 tasks", "passed": 11, "total": 12, "origami": "3.7.1", "settings": "exact, high effort"}]
                }
              ]
            }
          }
        }
        """#
}
