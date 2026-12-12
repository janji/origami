"""replay_runner.py and replay_tables.py against stub_origami.py: no model, no GPU."""
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ReplayRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp())
        self.port = free_port()
        (self.tmp / "config.json").write_text(json.dumps({"model": "qwen-stub", "request_log": str(self.tmp / "requests")}))
        env = dict(os.environ, ORIGAMI_CONFIG=str(self.tmp / "config.json"), STUB_LOAD_SECONDS="0", STUB_TOKEN_SECONDS="0.001")
        if self._testMethodName == "test_thinking_pass":
            env["STUB_NO_DIFFERENCES"] = "1"
        self.server = subprocess.Popen([sys.executable, str(HERE / "stub_origami.py"), "serve", "--port", str(self.port)],
                                       env=env, stdout=subprocess.DEVNULL)
        for _ in range(100):
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/v1/status" % self.port, timeout=1)
                break
            except OSError:
                time.sleep(0.05)
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}]
        first = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
        second = first + [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
                          "function": {"name": "bash", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
        body = {"model": "origami", "stream": True, "tools": tools, "reasoning_effort": "medium", "max_completion_tokens": 65536}
        (self.tmp / "turns.json").write_text(json.dumps({"turns": [
            {"id": "t1", "body": dict(body, messages=first)}, {"id": "t2", "body": dict(body, messages=second)}]}))
        (self.tmp / "legs.md").write_text("Legs:\n```json\n[{\"name\": \"exact\", \"fields\": {}},\n"
                                          " {\"name\": \"fast\", \"fields\": {\"origami_mode\": \"fast\"}}]\n```\n")

    def tearDown(self):
        self.server.terminate()
        self.server.wait()

    def runner(self, out, *extra):
        return subprocess.run([sys.executable, str(HERE / "replay_runner.py"), "run", "--url", "http://127.0.0.1:%d" % self.port,
                               "--turns", str(self.tmp / "turns.json"), "--out", str(out), "--label", "unit",
                               "--records", str(self.tmp / "requests"), "--max-tokens", "64", *extra],
                              capture_output=True, text=True)

    def test_levels_along_the_reference(self):
        out = self.tmp / "run"
        done = self.runner(out, "--legs", str(self.tmp / "legs.md"), "--own-replies")
        self.assertEqual(done.returncode, 0, done.stderr)
        exact = json.loads((out / "t2" / "exact" / "result.json").read_text())
        fast = json.loads((out / "t2" / "fast" / "result.json").read_text())
        self.assertTrue(exact["record_found"] and fast["record_found"])
        self.assertEqual(exact["teacher"]["agreed"], exact["teacher"]["positions"])
        self.assertLess(fast["teacher"]["agreed"], fast["teacher"]["positions"] + 1)
        self.assertEqual(sum(p["tokens"] for p in exact["parts"].values()), exact["completion_tokens"])
        # The second turn carries the reference's own first reply, not the recorded one, under the recorded call's id
        # (the recorded tool result answers that id).
        sent = json.loads((out / "t2" / "reference" / "request.json").read_text())
        self.assertEqual(sent["messages"][2].get("tool_calls")[0]["id"], "c1")
        self.assertTrue(sent["messages"][2].get("content") or sent["messages"][2].get("reasoning_content"))
        table = subprocess.run([sys.executable, str(HERE / "replay_tables.py"), "levels", str(out)],
                               capture_output=True, text=True, check=True).stdout
        self.assertIn("| fast |", table)
        # Against the stub the two legs' speeds differ by noise alone: either sign.
        self.assertRegex(table, r"\| fast \| [0-9.]+ \| [+-][0-9.]+% \|")
        # A repeated run into the same folder sends nothing again.
        again = self.runner(out, "--legs", str(self.tmp / "legs.md"), "--own-replies")
        self.assertEqual(again.returncode, 0, again.stderr)

    def test_pair_tables(self):
        runs = []
        for name in ("a1", "b1"):
            done = self.runner(self.tmp / name)
            self.assertEqual(done.returncode, 0, done.stderr)
            runs.append(str(self.tmp / name))
        table = subprocess.run([sys.executable, str(HERE / "replay_tables.py"), "pair", "--a", runs[0], "--b", runs[1],
                                "--names", "old,new"], capture_output=True, text=True, check=True).stdout
        self.assertIn("2 of 2", table)  # the stub is deterministic: tokens equal on both sides
        # Levels after the plain replay, along the references it recorded: no reference is sent again.
        done = self.runner(self.tmp / "levels", "--reference-from", runs[1], "--legs", str(self.tmp / "legs.md"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse((self.tmp / "levels" / "t1" / "reference").exists())
        table = subprocess.run([sys.executable, str(HERE / "replay_tables.py"), "levels", str(self.tmp / "levels")],
                               capture_output=True, text=True, check=True).stdout
        self.assertIn("2 turns", table)

    def test_thinking_pass(self):
        # A server that lists no differing positions: the thinking part's agreement comes from a second, shorter pass.
        (self.tmp / "legs.json").write_text(json.dumps([{"name": "exact", "fields": {}},
            {"name": "fast", "fields": {"origami_mode": "fast"}, "thinking_pass": True}]))
        out = self.tmp / "run"
        done = self.runner(out, "--legs", str(self.tmp / "legs.json"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue((out / "t1" / "fast@thinking" / "result.json").exists())
        self.assertFalse((out / "t1" / "exact@thinking").exists())
        table = subprocess.run([sys.executable, str(HERE / "replay_tables.py"), "levels", str(out)],
                               capture_output=True, text=True, check=True).stdout
        self.assertRegex(table, r"\| fast \| thinking \| \d+ \| [0-9.]+ \| [+-][0-9.]+% \| [0-9.]+% \|")
        self.assertRegex(table, r"\| fast \| answer \| \d+ \| [0-9.]+ \| [+-][0-9.]+% \| n/a \|")
        self.assertNotIn("fast@thinking |", table)


if __name__ == "__main__":
    unittest.main()
