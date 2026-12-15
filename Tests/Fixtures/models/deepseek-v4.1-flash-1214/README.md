From [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT), as of
2026-12-15: `chat_template.jinja` (the template its GGUF builds carry) and `encoding/tests/` (the prompts its
reference encoder `encoding/encoding.py` writes for the three of its five test conversations a request can carry). `deepseek_1214_prompts_match_reference`
renders the conversations through the template and compares.
