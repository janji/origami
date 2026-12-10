#!/usr/bin/env python3
"""A stand-in for `origami serve`, for trying bench scripts end to end without a model, a GPU or a model drive.

    stub_origami.py serve [--port N]        reads ORIGAMI_CONFIG / ORIGAMI_DATA_DIR as Origami does
    stub_origami.py production --port N     answers /v1/status as a production server, nothing else: stopped, or
                                            STUB_PRODUCTION_STATUS (e.g. ready) to check that a script refuses

It speaks just enough of Origami's API: /health and /v1/status (503 with "status": "stopped" while stopped),
POST /v1/start and /v1/stop (JSON content type and the page's own Origin, as the real front asks; start loads the
config's `model`), and streaming /v1/chat/completions with `origami_mode`, `origami_return_tokens`,
`origami_teacher_tokens` (agreement, first difference and the positions that differ), usage with phase counters and
stage seconds, and one request record per reply in the config's `request_log` folder. Replies are deterministic:
token IDs from a hash of the prompt; a non-exact level disagrees with exact at a fixed share of positions and runs
faster by a fixed factor. Python 3.9 compatible (launchd starts it with the system's python3).
"""
import datetime
import hashlib
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LEVELS = {"exact": (0, 1.0), "dynamic": (2, 0.85), "fast": (5, 0.7), "faster": (5, 0.7), "fastest": (12, 0.6)}
TOKEN_SECONDS = float(os.environ.get("STUB_TOKEN_SECONDS", "0.002"))
PREFILL_SECONDS = float(os.environ.get("STUB_PREFILL_SECONDS", "0.00001"))
# A candidate build that is a little faster: the pair tables must show it.
SPEEDUP = float(os.environ.get("STUB_SPEEDUP", "1.0"))


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def number(text, salt):
    return int(hashlib.sha256((salt + "|" + text).encode()).hexdigest()[:8], 16)


class Stub:
    def __init__(self, port, production=False):
        self.port = port
        self.production = production
        self.config_path = os.environ.get("ORIGAMI_CONFIG") or os.path.join(
            os.environ.get("ORIGAMI_DATA_DIR", "."), "config.json")
        self.lock = threading.Lock()
        self.state = "stopped"
        self.model = None
        self.previous_prompt = ""
        self.serial = 0
        self.busy = False
        config = self.config()
        if not production and not config.get("stopped"):
            self.start()

    def config(self):
        try:
            with open(self.config_path) as handle:
                return json.load(handle)
        except (OSError, ValueError):
            return {}

    def write_config(self, **changes):
        config = self.config()
        for key, value in changes.items():
            if value is None:
                config.pop(key, None)
            else:
                config[key] = value
        with open(self.config_path, "w") as handle:
            json.dump(config, handle, indent=2)

    def start(self):
        config = self.config()
        with self.lock:
            self.state, self.model = "loading", config.get("model")
        def ready():
            time.sleep(float(os.environ.get("STUB_LOAD_SECONDS", "0.5")))
            with self.lock:
                if self.state == "loading":
                    self.state = "ready"
        threading.Thread(target=ready, daemon=True).start()

    def status(self):
        with self.lock:
            return {"status": os.environ.get("STUB_PRODUCTION_STATUS", "stopped") if self.production else self.state, "model": self.model, "version": os.environ.get("STUB_VERSION", "stub"),
                    "engine": "origami-stub", "queue": {"busy": self.busy, "queued": 0},
                    "env": {k: v for k, v in os.environ.items() if k.startswith("ORIGAMI_") or k.startswith("STUB_")}}

    def record(self, row):
        folder = self.config().get("request_log")
        if not folder:
            return
        os.makedirs(folder, exist_ok=True)
        day = datetime.date.today().isoformat()
        with open(os.path.join(folder, "requests-%s.jsonl" % day), "a") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    stub = None

    def log_message(self, *_):
        pass

    def send_json(self, value, status=200):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.split("?")[0] in ("/health", "/v1/status"):
            status = self.stub.status()
            return self.send_json(status, 503 if status["status"] == "stopped" else 200)
        self.send_json({"error": {"message": "not found"}}, 404)

    def body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_POST(self):
        path = self.path.split("?")[0]
        if self.stub.production:
            return self.send_json({"error": {"message": "production stand-in answers only status"}}, 404)
        if path in ("/v1/start", "/v1/stop"):
            own = "http://127.0.0.1:%d" % self.stub.port
            if not (self.headers.get("Content-Type", "").startswith("application/json")
                    and self.headers.get("Origin") in (own, "http://localhost:%d" % self.stub.port)):
                return self.send_json({"error": {"message": "Stop and start Origami from this server's own page"}}, 403)
            self.body()
            if path == "/v1/stop":
                with self.stub.lock:
                    self.stub.state = "stopped"
                self.stub.write_config(stopped=True)
                return self.send_json(self.stub.status(), 202)
            if self.stub.state in ("ready", "loading"):
                return self.send_json({"status": "running", "model": self.stub.model})
            self.stub.write_config(stopped=None)
            self.stub.start()
            return self.send_json({"status": "loading", "model": self.stub.model}, 202)
        if path == "/v1/chat/completions":
            if self.stub.state != "ready":
                return self.send_json({"error": {"message": "Origami is stopped"}}, 503)
            return self.chat(self.body())
        self.send_json({"error": {"message": "not found"}}, 404)

    def frame(self, value):
        data = b"data: " + json.dumps(value).encode() + b"\n\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def chat(self, body):
        stub = self.stub
        started = time.time()
        mode = body.get("origami_mode", "exact")
        if mode not in LEVELS:
            return self.send_json({"error": {"message": "origami_mode must be a level"}}, 400)
        disagree, factor = LEVELS[mode]
        # Tools first, as chat templates print them before the conversation: a new message only extends the prompt.
        prompt = json.dumps([body.get("tools"), body.get("messages")], sort_keys=True)
        teacher = body.get("origami_teacher_tokens")
        with stub.lock:
            shared = next((i for i, (x, y) in enumerate(zip(stub.previous_prompt, prompt)) if x != y),
                          min(len(stub.previous_prompt), len(prompt)))
            stub.previous_prompt = prompt
            stub.serial += 1
            serial = stub.serial
            stub.busy = True
        prompt_tokens, cached = len(prompt) // 4, shared // 4
        limit = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
        count = min(limit, len(teacher) if teacher else 20 + number(prompt, "length") % 60)
        thinking = body.get("reasoning_effort", "none") not in ("none", "minimal")
        reasoning = int(count * 0.4) if thinking else 0
        tool_from = int(count * 0.7) if body.get("tools") else count
        time.sleep((prompt_tokens - cached) * PREFILL_SECONDS)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        first = None
        tokens, own_ids = [], []
        agreed, first_difference, differences = 0, None, []
        call_id = "call_%08x" % number(prompt, "call")
        for position in range(count):
            exact_id = number(prompt, str(position)) % 1000
            own = exact_id + 1 if disagree and number(prompt, mode + str(position)) % 100 < disagree else exact_id
            token = own
            if teacher:
                if own == teacher[position]:
                    agreed += 1
                else:
                    differences.append(position)
                    if first_difference is None:
                        first_difference = position
                token = teacher[position]
            tokens.append(token)
            own_ids.append(own)
            time.sleep(TOKEN_SECONDS * factor / SPEEDUP)
            if position < reasoning:
                delta = {"reasoning_content": "r%d " % token}
            elif position < tool_from:
                delta = {"content": "a%d " % token}
            elif position == tool_from:
                delta = {"tool_calls": [{"index": 0, "id": call_id, "type": "function",
                                         "function": {"name": "bash", "arguments": "{\"command\":\"echo "}}]}
            else:
                delta = {"tool_calls": [{"index": 0, "function": {"arguments": "t%d " % token}}]}
            if position == count - 1 and position >= tool_from:
                delta["tool_calls"][0]["function"]["arguments"] += "\"}"
            if first is None:
                first = time.time()
            self.frame({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
        ended = time.time()
        finish = "tool_calls" if tool_from < count else ("length" if count == limit else "stop")
        self.frame({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
        family = any(name in (stub.model or "") for name in ("glm", "deepseek"))
        decode = max(ended - (first or ended), 1e-6)
        if family:
            counters = {"decode_expert_lookups": 30.0 * count, "decode_expert_hits": 30.0 * count - 9 * count / SPEEDUP,
                        "decode_expert_model_bytes": 2.0e6 * count / SPEEDUP, "decode_expert_copy_bytes": 1.0e6 * count,
                        "prefill_expert_model_bytes": 1.0e3 * (prompt_tokens - cached),
                        "prefill_expert_copy_bytes": 0.0, "request_serial": float(serial)}
        else:
            counters = {"generation.cache_misses": 7.0 * count / SPEEDUP,
                        "generation.original_expert_bytes": 3.0e6 * count / SPEEDUP,
                        "generation.hot_copy_expert_bytes": 9.0e6 * count,
                        "prefill_and_prepare.original_expert_bytes": 1.0e3 * (prompt_tokens - cached),
                        "prefill_and_prepare.hot_copy_expert_bytes": 0.0, "generation.request_serial": float(serial)}
        if os.environ.get("ORIGAMI_KERNEL_PROFILE") == "1":
            counters["prefill_and_prepare.kernel_seconds.moe_gemm"] = 0.001 * (prompt_tokens - cached)
        stages = {"prompt_encoding": 0.001, "prefill_execution": (first or ended) - started, "generation": decode}
        usage = {"prompt_tokens": prompt_tokens, "completion_tokens": count, "total_tokens": prompt_tokens + count,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        if reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
        if mode != "exact":
            usage["origami_mode"] = mode
        if body.get("origami_return_tokens"):
            usage["origami_tokens"] = tokens
        if body.get("origami_return_tokens") or teacher:
            usage["origami_stage_seconds"] = stages
            usage["origami_phase_counters"] = counters
        if teacher:
            usage["origami_teacher"] = {"positions": count, "agreed": agreed, "first_difference": first_difference}
            if not os.environ.get("STUB_NO_DIFFERENCES"):  # as a server that does not list them
                usage["origami_teacher"]["differences"] = differences
        self.frame({"object": "chat.completion.chunk", "choices": [], "usage": usage})
        data = b"data: [DONE]\n\n"
        self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(data), data))
        self.wfile.flush()
        with stub.lock:
            stub.busy = False
        stub.record({
            "event": "http_request_finished", "path": "/v1/chat/completions", "scope": "worker",
            "client": (self.headers.get("User-Agent") or "unknown").split("/")[0].lower(),
            "request_id": str(uuid.uuid4()), "time": now_iso(), "ended_at": now_iso(),
            "engine_version": os.environ.get("STUB_VERSION", "stub"), "model_identity": "stub-" + (stub.model or "none"),
            "mode": mode, "prompt_tokens": prompt_tokens, "cached_tokens": cached, "completion_tokens": count,
            "reasoning_tokens": reasoning, "finish": finish, "tool_calls": int(tool_from < count),
            "ttft_s": (first or ended) - started, "decode_tps": (count - 1) / decode if count > 1 else None,
            "phase_counters": counters, "stage_seconds": stages, "outcome": "completed",
            "env": {k: v for k, v in os.environ.items() if k.startswith("ORIGAMI_")},
        })


def main(argv):
    if not argv or argv[0] not in ("serve", "production"):
        sys.exit(__doc__)
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else None
    stub = Stub(port or 0, production=argv[0] == "production")
    if port is None:
        stub.port = int(stub.config().get("port") or os.environ.get("ORIGAMI_PORT") or 11439)
    Handler.stub = stub
    server = ThreadingHTTPServer(("127.0.0.1", stub.port), Handler)
    server.daemon_threads = True
    print("stub listening on 127.0.0.1:%d (%s)" % (stub.port, argv[0]), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    main(sys.argv[1:])
