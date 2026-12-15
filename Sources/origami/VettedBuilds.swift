/// The builds `origami setup` offers for each model: the one data file a release updates. Every figure is one the
/// repository's docs (README, docs/models.md, CHANGELOG, ROADMAP) or the 2026-11 runs behind them recorded: sizes from
/// the Hub survey of 2026-11-25, the docs or a real download (Qwen MLX 4-bit: 105.3 GB on 2026-11-29), SHA-256s from the downloads that matched Hugging Face, scores from B2's 12
/// tasks (`Tools/bench/quality_tasks.py`) and the 14 checkable tasks of 2026-11-14. A figure not measured is left out
/// (null): the wizard then says "not measured". Only builds Origami has scored are listed (owner, 2026-11-29); speeds
/// are not, as they depend on the Mac and its drive. `ORIGAMI_TEST_BUILDS` (a file of this shape) replaces it in the checks.
///
/// Fields: `repo` and `files` (paths in the repo with their SHA-256, null when not pinned; no `files`: the repo's
/// top-level weights, configs and tokenizer, checked against the Hub's own SHA-256); `base`: a build these files are the
/// low-bit experts of (`origami model add --base`); `class`: D5's native / quantized once / lossy; `exact`: replies
/// are the published model's own; `bytes`: the download; `needs_bytes`: download and a conversion together;
/// `min_memory_gb`: the smallest Mac it ran on.
enum VettedBuilds {
    static let json = #"""
        {
          "updated": "2026-12-15",
          "models": {
            "qwen": {
              "name": "Qwen3.8-Flash-Next",
              "builds": [
                {
                  "id": "qwen-mlx-4bit", "label": "MLX 4-bit (carloslfu)", "recommended": true,
                  "repo": "carloslfu/Qwen3.8-Flash-Next-MLX-4bit", "format": "MLX 4-bit group 64", "class": "native", "exact": true,
                  "bytes": 105300000000, "min_memory_gb": 16,
                  "memory": "about 11 GB always in memory; on a 16 GB Mac only an 8K context fits",
                  "scores": [
                    {"tasks": "14 checkable tasks", "passed": 12, "total": 14, "origami": "3.1 (development build, 2026-11-14)", "settings": "exact"}
                  ]
                },
                {
                  "id": "qwen-iq3xxs-experts", "label": "MLX 4-bit with ISTA-DASLab's GSQ-RCO IQ3_XXS experts", "base": "qwen-mlx-4bit",
                  "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "format": "GGUF IQ3_XXS experts on the MLX 4-bit model",
                  "files": {"IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf": "219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15"},
                  "class": "native", "exact": false, "bytes": 47028835840, "min_memory_gb": 32,
                  "memory": "each expert takes 2.33 MB in memory against 2.76 MB, so more of them fit",
                  "scores": [
                    {"tasks": "B2's 12 tasks", "passed": 9, "total": 12, "origami": "3.2.0", "settings": "exact, max effort"},
                    {"tasks": "B2's 12 tasks", "passed": 8, "total": 12, "origami": "3.1.8.3", "settings": "exact, max effort"},
                    {"tasks": "14 checkable tasks", "passed": 12, "total": 14, "origami": "3.1 (development build, 2026-11-14)", "settings": "exact; 94.9% of the 4-bit build's next tokens"}
                  ]
                },
                {
                  "id": "qwen-q2-experts", "label": "MLX 4-bit with ISTA-DASLab's GSQ-RCO Q2_0 experts", "base": "qwen-mlx-4bit",
                  "repo": "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF", "format": "GGUF Q2_0 experts on the MLX 4-bit model",
                  "files": {"Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf": null},
                  "class": "native", "exact": false, "bytes": 37612715520, "min_memory_gb": 32,
                  "scores": [
                    {"tasks": "14 checkable tasks", "passed": 12, "total": 14, "origami": "3.1 (development build, 2026-11-14)", "settings": "exact; 91% of the 4-bit build's next tokens"}
                  ]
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
            }
          }
        }
        """#
}
