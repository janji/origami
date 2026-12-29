#!/usr/bin/env python3
"""CPU-only harness checks: no server, model, GPU or host-memory observation is used."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tools" / "bench"))
from family_features import validate_prompt_isolation


class FeatureIsolationChecks(unittest.TestCase):
    def test_cached_or_unobserved_prefix_is_rejected(self):
        encoded = {"prompt_tokens": 41}
        validate_prompt_isolation({"prompt_tokens": 41, "prompt_tokens_details": {"cached_tokens": 0}}, encoded)
        for details in [{"cached_tokens": 41}, {"cached_tokens": 1}, {}]:
            with self.assertRaisesRegex(ValueError, "prefix reuse"):
                validate_prompt_isolation({"prompt_tokens": 41, "prompt_tokens_details": details}, encoded)
        with self.assertRaisesRegex(ValueError, "prefix reuse"):
            validate_prompt_isolation({"prompt_tokens": 41}, encoded)
        with self.assertRaisesRegex(ValueError, "token count"):
            validate_prompt_isolation({"prompt_tokens": 40, "prompt_tokens_details": {"cached_tokens": 0}}, encoded)


if __name__ == "__main__":
    unittest.main()
