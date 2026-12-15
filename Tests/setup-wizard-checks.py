#!/usr/bin/env python3
"""Model-free checks of the first-time setup (`origami setup`, `Wizard`): its steps and defaults on synthetic Macs
(ORIGAMI_TEST_HOST: a small Mac, a large one, one without a second drive, one whose drives have no room), a download
interrupted and resumed against a local stub of the Hugging Face Hub (HF_ENDPOINT, ORIGAMI_TEST_BUILDS), builds not in
the list judged native, lossy or refused before anything is downloaded, a run again on a Mac already set up that changes
nothing, the first test request, and the answers it refuses. Nothing reaches huggingface.co or launchd.
Usage: python3 -B Tests/setup-wizard-checks.py [path/to/origami]"""
import hashlib, http.server, time, json, os, socket, struct, subprocess, sys, tempfile, threading

binary = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".build/release/origami")
tmp = tempfile.mkdtemp(prefix="origami-wizard-")
failures = 0


def check(ok, what):
    global failures
    print(("ok    " if ok else "FAIL  ") + what)
    failures += 0 if ok else 1


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close(); return port


def glm_gguf(path, drop=None):
    """A GLM-5.3-Flash GGUF of headers and zeros (cli-checks' `fam_gguf`): Q8_0 experts and the tensors serving checks for."""
    out = bytearray(b"GGUF")
    u32 = lambda v: out.extend(struct.pack("<I", v)); u64 = lambda v: out.extend(struct.pack("<Q", v))
    def s(t): u64(len(t)); out.extend(t.encode())
    meta = [("general.architecture", "glm5-next"), ("glm5-next.embedding_length", 256), ("glm5-next.vocab_size", 512), ("glm5-next.expert_count", 4),
            ("glm5-next.expert_used_count", 1), ("glm5-next.expert_feed_forward_length", 256), ("glm5-next.leading_dense_block_count", 1),
            ("glm5-next.block_count", 3), ("glm5-next.attention.head_count_kv", [0, 64, 64]), ("glm5-next.hyper_connection.count", 4)]
    meta = [m for m in meta if m[0] != drop]
    experts = ["blk.%d.ffn_%s_exps.weight" % (l, p) for l in (1, 2) for p in ("gate", "up", "down")]
    small = ["token_embd.weight", "output.weight", "blk.0.ffn_norm.weight"]
    size, little = 4 * 256 * 256 // 32 * 34, 1024
    u32(3); u64(len(experts) + len(small)); u64(len(meta))
    for k, v in meta:
        s(k)
        if isinstance(v, str): u32(8); s(v)
        elif isinstance(v, list): u32(9); u32(5); u64(len(v)); [out.extend(struct.pack("<i", x)) for x in v]
        else: u32(4); u32(v)
    for i, name in enumerate(experts): s(name); u32(3); [u64(d) for d in (256, 256, 4)]; u32(8); u64(i * size)
    for i, name in enumerate(small): s(name); u32(1); u64(256); u32(0); u64(len(experts) * size + i * little)
    out.extend(bytes((32 - len(out) % 32) % 32))
    open(path, "wb").write(bytes(out) + bytes(size * len(experts) + little * len(small)))


def glm_fp8(d):
    """A GLM-5.3-Flash FP8 checkpoint of headers (a sparse file): converting it quantizes one tensor a second time."""
    os.makedirs(d)
    json.dump({"architectures": ["Glm5NextForCausalLM"], "model_type": "glm5_next", "num_hidden_layers": 1, "hidden_size": 32,
               "vocab_size": 1 << 24, "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 32,
               "layer_types": ["linear_attention"], "mlp_layer_types": ["sparse"],
               "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}, open(d + "/config.json", "w"))
    open(d + "/chat_template.jinja", "w").write("{{ messages }}")
    p = "model.layers.0."
    small = ["model.norm.weight"] + [p + n for n in ["input_layernorm.weight", "post_attention_layernorm.weight", "hc_attn_fn", "hc_attn_base",
        "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale", "mlp.gate.weight", "mlp.gate.e_score_correction_bias"]
        + ["self_attn." + n for n in ["q_proj.weight", "k_proj.weight", "v_proj.weight", "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
            "f_a_proj.weight", "f_b_proj.weight", "dt_bias", "A_log", "b_proj.weight", "g_a_proj.weight", "g_b_proj.weight", "o_norm.weight", "o_proj.weight"]]
        + ["mlp.shared_experts.%s_proj.weight" % m for m in ["gate", "up", "down"]]]
    tensors = [("model.embed_tokens.weight", "BF16", [1 << 24, 1 << 18], 2)] + [(n, "F32", [32, 32], 4) for n in small] \
        + [(p + "mlp.experts.%d.%s_proj.weight" % (e, m), "F8_E4M3" if (e, m) == (0, "up") else "F32", [32, 256], 1 if (e, m) == (0, "up") else 4)
           for e in range(2) for m in ["gate", "up", "down"]]
    header, offset = {}, 0
    for name, dtype, shape, size in tensors:
        n = shape[0] * shape[1] * size; header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}; offset += n
    blob = json.dumps(header).encode()
    with open(d + "/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob); f.truncate(8 + len(blob) + offset)


def qwen_fixture(d):
    """A Qwen 4-bit MLX checkpoint by its config and the header of its expert banks and PLE tables (a sparse file)."""
    os.makedirs(d)
    g = {"hidden_size": 2560, "num_hidden_layers": 48, "vocab_size": 248320, "num_experts": 512, "num_experts_per_tok": 10, "moe_intermediate_size": 640,
         "shared_expert_intermediate_size": 640, "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256, "full_attention_interval": 4,
         "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
         "indexer_n_heads": 4, "indexer_kv_heads": 1, "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_budget": 2048,
         "hc_count": 4, "hc_lowrank": 320, "heads_per_ngram": 8}
    json.dump(dict(g, model_type="qwen4_exp", quantization={"bits": 4, "group_size": 32}), open(d + "/config.json", "w"))
    header, offset = {}, 0
    def tensor(name, dtype, shape, size):
        nonlocal offset
        n = size
        for x in shape: n *= x
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}; offset += n
    for layer in range(48):
        for proj, out, width in [("gate", 640, 2560), ("up", 640, 2560), ("down", 2560, 640)]:
            p = "language_model.model.layers.%d.mlp.switch_mlp.%s_proj." % (layer, proj)
            tensor(p + "weight", "U32", [512, out, width // 8], 4)
            tensor(p + "scales", "BF16", [512, out, width // 32], 2); tensor(p + "biases", "BF16", [512, out, width // 32], 2)
    for shard in range(128):
        p = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_%d." % shard
        tensor(p + "weight", "U32", [2500012, 20], 4); tensor(p + "scales", "BF16", [2500012, 5], 2); tensor(p + "biases", "BF16", [2500012, 5], 2)
    blob = json.dumps(header).encode()
    with open(d + "/model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(blob)) + blob); f.truncate(8 + len(blob) + offset)


# A stub of the Hub's API and files for the repos in `REPOS`: the revision and tree listings and ranged downloads.
# `MODE["cut"]`: the next download sends half its bytes and drops the connection, then every one is refused (403).
REPOS, MODE, RANGES = {}, {"cut": False, "refuse": False}, []


class Hub(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def reply(self, status, body, kind="application/json", extra=()):
        self.send_response(status); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
        for k, v in extra: self.send_header(k, v)
        self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        for repo, files in REPOS.items():
            if path == "/api/models/%s/revision/main" % repo:
                siblings = [{"rfilename": p, "size": len(b), "lfs": {"sha256": hashlib.sha256(b).hexdigest(), "size": len(b)}} for p, b in files.items()]
                return self.reply(200, json.dumps({"sha": "0123abcd", "siblings": siblings}).encode())
            if path == "/api/models/%s/tree/main" % repo:
                return self.reply(200, json.dumps([{"type": "file", "path": p, "size": len(b), "lfs": {"size": len(b)}} for p, b in files.items()]).encode())
            for p, b in files.items():
                if path in ("/%s/resolve/0123abcd/%s" % (repo, p), "/%s/resolve/main/%s" % (repo, p)):
                    start, end = 0, len(b) - 1
                    if self.headers.get("Range"):
                        RANGES.append(self.headers["Range"])
                        first, _, last = self.headers["Range"][6:].partition("-")
                        start, end = int(first), int(last) if last else len(b) - 1
                    if MODE["refuse"] and "resolve/0123abcd" in path:
                        return self.reply(403, b"{}")
                    if MODE["cut"] and "resolve/0123abcd" in path:
                        MODE["cut"], MODE["refuse"] = False, True
                        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers()
                        self.wfile.write(b[: len(b) // 2]); self.wfile.flush()
                        time.sleep(1)  # the half reaches the client before the connection drops
                        self.connection.shutdown(socket.SHUT_RDWR); self.close_connection = True
                        return
                    part = b[start : end + 1]
                    return self.reply(206 if self.headers.get("Range") else 200, part, "application/octet-stream",
                                      [("Content-Range", "bytes %d-%d/%d" % (start, end, len(b)))] if self.headers.get("Range") else [])
        self.reply(404, b"{}")

    def log_message(self, *a): pass


class Server(http.server.BaseHTTPRequestHandler):
    """The test request's server: healthy, and one short answer."""
    def do_GET(self): self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "Hello from a stub server."}}]}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass


hub_port = free_port()
threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", hub_port), Hub).serve_forever, daemon=True).start()

internal = os.path.join(tmp, "internal"); os.makedirs(internal)
fast = os.path.join(tmp, "Fast"); os.makedirs(fast)


def host(memory, drives):
    return json.dumps({"memory_gb": memory, "gpu": "Apple M-test", "drives": drives})


def drive(id, path, kind, free, ownership=True):
    return {"id": id, "name": "internal drive" if id == "internal" else id, "path": path, "kind": kind, "free_gb": free, "total_gb": free * 2, "ownership": ownership}


def environment(data, test_host, extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ORIGAMI_") and k not in ("HF_TOKEN", "HF_HOME", "HF_HUB_CACHE")}
    env.update({"ORIGAMI_DATA_DIR": data, "ORIGAMI_CONFIG": data + "/config.json", "ORIGAMI_PORT": str(extra.pop("port", 1) if extra else 1),
                "ORIGAMI_TEST_HOST": test_host, "HF_ENDPOINT": "http://127.0.0.1:%d" % hub_port, "HF_HOME": os.path.join(tmp, "hf"), "HOME": tmp})
    env.update(extra or {})
    return env


def origami(args, data, test_host, extra=None):
    run = subprocess.run([binary, "setup"] + args, env=environment(data, test_host, extra), capture_output=True, text=True,
                         stdin=subprocess.DEVNULL, timeout=300)
    return run.returncode, run.stdout + run.stderr


def on_terminal(args, data, test_host, pick):
    """`origami setup` on a pseudo-terminal (so it asks): `pick` is typed at "Which one?", Return at every other prompt."""
    import pty, select
    master, slave = pty.openpty()
    proc = subprocess.Popen([binary, "setup"] + args, env=environment(data, test_host), stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    out, answered, deadline = b"", 0, time.time() + 300
    while time.time() < deadline:
        if not select.select([master], [], [], 1)[0]:
            if proc.poll() is not None: break
            continue
        try: chunk = os.read(master, 65536)
        except OSError: break  # the child closed the terminal
        if not chunk: break
        out += chunk
        tail = out[answered:].decode(errors="replace").rstrip(" ")
        if tail.endswith("Return for none]:") or tail.endswith("]:"):
            os.write(master, (pick if tail.endswith("Return for none]:") else "").encode() + b"\n")
            answered = len(out)
    os.close(master)
    if proc.poll() is None: proc.kill()
    return proc.wait(), out.decode(errors="replace")


def plan(data, test_host, extra=None):
    status, out = origami(["--json"], data, test_host, extra)
    try:
        return {s["id"]: s for s in json.loads(out)["steps"]}
    except ValueError:
        check(False, "setup --json printed JSON (exit %d): %s" % (status, out[:400]))
        return {}


def choice(step, id):
    return next((c for c in step.get("choices", []) if c["id"] == id), {})


# A small Mac (16 GB) with only its own drive: Qwen's 4-bit build is the default, GLM and DeepSeek are offered, not
# recommended; an 8K context; no second drive for the hot copy; starting at login asked, from Terminal only.
small = host(16, [drive("internal", internal, "internal", 300)])
steps = plan(os.path.join(tmp, "small"), small)
if steps:
    check(steps["qwen"]["default"] == "qwen-mlx-4bit" and choice(steps["qwen"], "qwen-mlx-4bit").get("recommended"), "small Mac: Qwen's MLX 4-bit build is recommended and the default")
    check("solved 12 of 14 checkable tasks (Origami 3.1 (development build, 2026-11-14), exact)" in choice(steps["qwen"], "qwen-mlx-4bit").get("detail", ""), "a vetted build's line names its score and the version that scored it")
    details = " ".join(c.get("detail") or "" for k in ("qwen", "glm", "deepseek") for c in steps[k]["choices"])
    check("tok/s" not in details and "expect" not in details and "measured on" not in details, "no speed is listed")
    check({c["id"] for k in ("qwen", "glm", "deepseek") for c in steps[k]["choices"]} >= {"qwen-iq3xxs-experts", "glm-ud-q4kxl"}
          and not any(c["id"] in ("qwen-nvfp4", "deepseek-ud-q4kxl") or "group" in c for k in ("qwen", "glm", "deepseek") for c in steps[k]["choices"]),
          "only scored builds are listed, with no group")
    check("memory it needs: not measured" in choice(steps["qwen"], "qwen-q2-experts").get("detail", ""), "a memory figure never measured says so")
    check(steps["glm"]["default"] == "skip" and not any(c.get("recommended") for c in steps["glm"]["choices"]), "small Mac: GLM is offered, not recommended or downloaded")
    check("never run on a Mac with less than 32 GB" in choice(steps["deepseek"], "deepseek-iq2xxs").get("detail", ""), "small Mac: where a build has run is said")
    check(steps["context"]["default"] == "8k", "small Mac: an 8K context")
    check(steps["drive"]["default"] == "internal", "small Mac: the models go on its own drive")
    check(choice(steps["qwen"], "qwen-mlx-4bit").get("detail", "").startswith("about 105.3 GB download"), "a build's size is the real total, said as about")
    check("full" not in [c["id"] for c in steps["hot_copy"]["choices"]] and "20-40 GB to start" in choice(steps["hot_copy"], "auto").get("detail", "")
          and any("Nothing else is copied unless you choose a full copy" in l for l in steps["hot_copy"]["lines"]),
          "no model yet: the hot copy is named with its size, and no full copy is offered")
    check("give nothing" in " ".join(steps["hot_copy"]["lines"]) and steps["hot_copy"]["default"] == "off", "no second drive: no hot copy on the models' own drive")
    check(steps["service"]["default"] == "yes" and steps["service"]["terminal_only"], "a new Mac: start at login, from Terminal")
    check(steps["updates"]["default"] == "yes" and not steps["updates"].get("terminal_only"), "a new Mac: check for new releases, asked on the dashboard too")
    check(choice(steps["deepseek"], "deepseek-iq2xxs").get("detail", "").endswith("checksums pinned"), "pinned checksums are said")

# A large Mac (128 GB) with a Thunderbolt drive: more memory than where it was measured, the hot copy on the other drive.
large = host(128, [drive("internal", internal, "internal", 2000), drive("Fast", fast, "thunderbolt", 4000)])
steps = plan(os.path.join(tmp, "large"), large)
if steps:
    check(choice(steps["glm"], "glm-ud-iq3xxs").get("recommended") and steps["glm"]["default"] == "skip", "large Mac: GLM's UD-IQ3_XXS recommended, still not downloaded by default")
    check(choice(steps["deepseek"], "deepseek-iq2xxs").get("recommended") and choice(steps["deepseek"], "deepseek-1214-iq2xxs").get("recommended")
          and steps["deepseek"]["default"] == "skip", "large Mac: DeepSeek's build of each release is recommended, neither downloaded by default")
    check(steps["context"]["default"] == "auto", "large Mac: the context the memory plan keeps")
    check(steps["hot_copy"]["default"] == "Fast", "large Mac: the hot copy proposed on the second drive")
    check(any("Removable Volumes" in l for l in steps["mac"]["lines"]), "an external drive's limits are said, the permission among them")

# Drives without room: nothing is proposed, nothing downloaded; a drive given anyway is refused before a byte is fetched.
tight = host(32, [drive("internal", internal, "internal", 50), drive("T7", fast, "usb", 60, ownership=False)])
data = os.path.join(tmp, "tight")
steps = plan(data, tight)
if steps:
    check(steps["drive"]["default"] == "skip" and any("No drive has that much room" in l for l in steps["drive"]["lines"]), "no room: no drive proposed, and said why")
    check("cannot keep saved prompts private" in " ".join(steps["mac"]["lines"]), "an exFAT drive's limit for saved prompts is said")
status, out = origami(["--yes"], data, tight)
check(status == 0 and "Nothing downloaded" in out and not os.path.exists(data + "/models"), "no room, --yes: nothing downloaded (exit %d)" % status)
status, out = origami(["--yes", "--answer", "drive=T7"], data, tight)
check(status == 1 and "nothing was downloaded" in out, "no room on the chosen drive: refused before the download (exit %d)" % status)

# A download interrupted and resumed: a listed build's file (pinned checksum) from the stub, cut halfway, then resumed by
# a second run with a range request; the model is added under the build's id and made the default.
fixture = os.path.join(tmp, "glm.gguf"); glm_gguf(fixture)
payload = open(fixture, "rb").read()
REPOS["stub/glm-GGUF"] = {"Q8/glm-00001-of-00001.gguf": payload}
builds = os.path.join(tmp, "builds.json")
json.dump({"models": {"qwen": {"name": "Qwen3.8-Flash-Next", "builds": []}, "deepseek": {"name": "DeepSeek-V4.1-Flash", "builds": []},
    "glm": {"name": "GLM-5.3-Flash", "builds": [
        {"id": "glm-stub", "label": "A stub GLM", "repo": "stub/glm-GGUF", "format": "GGUF Q8_0", "class": "native", "exact": True,
         "files": {"Q8/glm-00001-of-00001.gguf": hashlib.sha256(payload).hexdigest()}, "bytes": len(payload), "min_memory_gb": 16, "recommended": True,
         "scores": [{"tasks": "no tasks", "passed": 1, "total": 1, "origami": "test", "settings": "exact"}]},
        {"id": "glm-wrong", "label": "A pin that differs", "repo": "stub/glm-GGUF", "format": "GGUF Q8_0", "class": "native",
         "files": {"Q8/glm-00001-of-00001.gguf": "0" * 64}, "bytes": len(payload),
         "scores": [{"tasks": "no tasks", "passed": 1, "total": 1, "origami": "test", "settings": "exact"}]}]}}}, open(builds, "w"))
roomy = host(32, [drive("internal", internal, "internal", 500)])
data = os.path.join(tmp, "download")
answers = ["--answer", "qwen=skip", "--answer", "glm=glm-stub", "--answer", "deepseek=skip", "--answer", "service=no", "--answer", "test=no"]
MODE["cut"] = True
status, out = origami(answers, data, roomy, {"ORIGAMI_TEST_BUILDS": builds})
target = os.path.join(data, "models", "stub--glm-GGUF", "glm-00001-of-00001.gguf")
check(status == 1 and os.path.exists(target + ".part") and os.path.getsize(target + ".part") > 0 and not os.path.exists(target), "an interrupted download stops and keeps its part (exit %d): %s" % (status, out[-300:]))
MODE["refuse"] = False
del RANGES[:]
status, out = origami(answers, data, roomy, {"ORIGAMI_TEST_BUILDS": builds})
check(status == 0 and any(r.startswith("bytes=") and r != "bytes=0-" for r in RANGES), "run again, it resumes from where it stopped (exit %d, ranges %s): %s" % (status, RANGES, out[-400:]))
progress = [l for l in out.splitlines() if " GB  (" in l]
check(len(progress) == len(set(progress)), "without a terminal, a progress line is never printed twice")
check(os.path.exists(target) and hashlib.sha256(open(target, "rb").read()).digest() == hashlib.sha256(payload).digest(), "the resumed file matches its pinned checksum")
registry = json.load(open(data + "/models.json")) if os.path.exists(data + "/models.json") else {"models": []}
check(any(m.get("name") == "glm-stub" and m.get("build") == "glm-stub" for m in registry["models"]), "the build is added under its id")
check(json.load(open(data + "/config.json")).get("model") == "glm-stub", "and made the default on a Mac without one")
check(json.load(open(data + "/config.json")).get("update_check") is True, "the update check's answer is saved (update_check)")
# Run again on this Mac, set up now: every default keeps what is there, and nothing changes.
before = [open(data + f, "rb").read() for f in ("/config.json", "/models.json")]
status, out = origami(["--yes"], data, roomy, {"ORIGAMI_TEST_BUILDS": builds})
after = [open(data + f, "rb").read() for f in ("/config.json", "/models.json")]
check(status == 0 and before == after and "now: glm-stub (glm-stub)" in out, "run again with --yes: it shows what is there and changes nothing (exit %d)" % status)
steps = plan(data, roomy, {"ORIGAMI_TEST_BUILDS": builds})
if steps:
    check(steps["glm"]["default"] == "keep" and steps["service"]["default"] == "no" and steps["updates"]["default"] == "keep", "a set-up Mac: keep the model and the update check, no new service")
status, out = origami(["--answer", "updates=no", "--answer", "test=no"], data, roomy, {"ORIGAMI_TEST_BUILDS": builds})
check(status == 0 and json.load(open(data + "/config.json")).get("update_check") is False, "updates=no turns the update check off (exit %d)" % status)
status, out = origami(["--answer", "glm=glm-wrong", "--answer", "test=no"], os.path.join(tmp, "wrong"), roomy, {"ORIGAMI_TEST_BUILDS": builds})
check(status == 1 and "not the file Origami's list pins" in out, "a file whose checksum is not the pinned one is not downloaded (exit %d)" % status)

# Builds not in the list: judged from their headers before anything is downloaded, and marked not vetted.
fp8 = os.path.join(tmp, "glm-fp8"); glm_fp8(fp8)
nogeo = os.path.join(tmp, "nogeo.gguf"); glm_gguf(nogeo, drop="glm5-next.block_count")
data = os.path.join(tmp, "custom")
base = ["--answer", "qwen=skip", "--answer", "deepseek=skip", "--answer", "service=no", "--answer", "test=no"]
status, out = origami(base + ["--answer", "glm=custom:" + fp8], data, roomy)
check("Not vetted" in out and "Lossy: it re-quantizes" in out and "pass --lossy" in out and not os.path.exists(data + "/models.json"), "custom, lossy: named, and not converted without --lossy (exit %d)" % status)
status, out = origami(base + ["--answer", "glm=custom:" + nogeo], data, roomy)
check("Refused:" in out and not os.path.exists(data + "/models.json"), "custom, refused: said, nothing added (exit %d)" % status)
status, out = origami(base + ["--answer", "glm=custom:" + fixture], data, roomy)
check(status == 0 and "Native: Origami runs it as published" in out, "custom, native: said and added (exit %d): %s" % (status, out[-300:]))
steps = plan(data, roomy)
if steps:
    check("(custom, not vetted)" in (steps["glm"].get("now") or ""), "a custom build is marked not vetted from then on")
status, out = origami(base + ["--answer", "glm=custom:stub/glm-GGUF"], os.path.join(tmp, "custom-hub"), roomy)
check(status == 0 and "Native: Origami runs it as published" in out and os.path.exists(os.path.join(tmp, "custom-hub", "models", "stub--glm-GGUF", "glm-00001-of-00001.gguf")),
      "custom, a Hugging Face repo: judged from its headers, then downloaded (exit %d): %s" % (status, out[out.find("Not vetted"):][:800]))

# A repo of several GGUF builds: they are listed with their verdicts, and one is given by its name in the list.
REPOS["stub/two-GGUF"] = {"A/glm-a.gguf": payload, "B/glm-b.gguf": payload}
status, out = origami(base + ["--answer", "glm=custom:stub/two-GGUF"], os.path.join(tmp, "two"), roomy)
check("It holds 2 builds of this model" in out and "stub/two-GGUF/A/glm-a" in out and "Give one as" in out and not os.path.exists(os.path.join(tmp, "two", "models.json")),
      "custom, a repo of several builds: listed, none taken without a choice (exit %d)" % status)
status, out = origami(base + ["--answer", "glm=custom:stub/two-GGUF/B/glm-b"], os.path.join(tmp, "two"), roomy)
check(status == 0 and os.path.exists(os.path.join(tmp, "two", "models", "stub--two-GGUF", "glm-b.gguf")) and not os.path.exists(os.path.join(tmp, "two", "models", "stub--two-GGUF", "glm-a.gguf")),
      "custom, one build of that repo: only its files downloaded (exit %d): %s" % (status, out[out.find("Not vetted"):][:600]))
# On a terminal, the builds are offered by number and the number typed picks one.
status, out = on_terminal(base + ["--answer", "glm=custom:stub/two-GGUF"], os.path.join(tmp, "two-asked"), roomy, "1")
check(status == 0 and "Which one? [1-2, Return for none]:" in out
      and os.path.exists(os.path.join(tmp, "two-asked", "models", "stub--two-GGUF", "glm-a.gguf"))
      and not os.path.exists(os.path.join(tmp, "two-asked", "models", "stub--two-GGUF", "glm-b.gguf")),
      "custom, a repo of several builds on a terminal: the number typed picks one (exit %d): %s" % (status, out[out.find("Not vetted"):][:600]))

# A network share is named, never offered as a drive.
shared = host(32, [drive("internal", internal, "internal", 500), {"id": "macmini", "name": "macmini", "path": os.path.join(tmp, "share"), "kind": "network", "free_gb": 9000, "total_gb": 9000}])
steps = plan(os.path.join(tmp, "shared"), shared)
if steps:
    offered = {c["id"] for k in ("drive", "hot_copy", "prompts") for c in steps[k]["choices"]}
    check("macmini" not in offered and any("macmini: a network share" in l for l in steps["mac"]["lines"]), "a network share is named in This Mac and offered for nothing")

# A listed build already on a connected drive (where the drive step puts downloads) is used, not downloaded again; with
# the hot copy automatic, nothing but the hot copy is copied (the data folder is on a 64 MB volume, so a full copy could
# never be built even if it were tried); a full copy is its own choice, with its size.
t7 = os.path.join(tmp, "T7"); found = os.path.join(t7, "Origami", "models", "carloslfu--Qwen3.8-Flash-Next-MLX-4bit"); qwen_fixture(found)
small_volume = os.path.join(tmp, "smallvol"); os.makedirs(small_volume)
mounted = subprocess.run(["hdiutil", "create", "-quiet", "-size", "64m", "-fs", "APFS", "-volname", "OrigamiWizard", os.path.join(tmp, "small.dmg")]).returncode == 0 \
    and subprocess.run(["hdiutil", "attach", "-quiet", "-nobrowse", "-mountpoint", small_volume, os.path.join(tmp, "small.dmg")]).returncode == 0
with_t7 = host(32, [drive("internal", internal, "internal", 500), drive("T7", t7, "usb", 300, ownership=False)])
data = os.path.join(small_volume, "data") if mounted else os.path.join(tmp, "found")
steps = plan(data, with_t7)
if steps:
    check(steps["qwen"]["default"] == "qwen-mlx-4bit" and choice(steps["qwen"], "qwen-mlx-4bit").get("detail", "").startswith("already on T7 (" + found + "): use it"),
          "a listed build already on a drive is offered as already there, and is the default")
    check(steps["drive"]["default"] == "skip" and "Nothing to download." in steps["drive"]["lines"], "nothing to download for it")
    default = steps["hot_copy"]["default"]
    check(default not in ("T7",) and "T7" not in [c["id"] for c in steps["hot_copy"]["choices"]] and choice(steps["hot_copy"], default).get("recommended"),
          "the model is on T7: the hot copy is proposed elsewhere (%s), and the default is the recommended choice" % default)
    check("download" not in choice(steps["qwen"], "qwen-mlx-4bit").get("detail", "").split("nothing to download; ", 1)[-1], "a build already here gives no download size")
    full = choice(steps["hot_copy"], "full")
    check(full.get("label", "").startswith("All experts, ") and full.get("label", "").endswith(" GB, on internal drive") and steps["hot_copy"]["default"] != "full",
          "a full copy is its own choice, named with its size and drive, never the default (%s)" % full.get("label"))
if mounted:
    status, out = origami(["--answer", "hot_copy=auto", "--answer", "service=no", "--answer", "test=no", "--answer", "glm=skip", "--answer", "deepseek=skip"], data, with_t7)
    registry = json.load(open(data + "/models.json")) if os.path.exists(data + "/models.json") else {"models": []}
    check("using the copy in " + found in out and "downloading" not in out and any(m.get("path") == found and m.get("build") == "qwen-mlx-4bit" for m in registry["models"]),
          "it is added from where it is, without a download (exit %d): %s" % (status, out[-400:]))
    check("Copies: only the hot copy" in out and "Pack " not in out, "hot_copy=auto copies nothing but the hot copy: no full pack")
    subprocess.run(["hdiutil", "detach", "-quiet", small_volume])
else:
    print("skip  hot_copy=auto against a full pack (hdiutil could not make a small volume)")
status, out = origami(["--answer", "qwen=custom:" + found, "--answer", "hot_copy=off", "--answer", "service=no", "--answer", "test=no"], os.path.join(tmp, "listed"), roomy)
check("is the listed build MLX 4-bit (carloslfu)" in out and "Not vetted" not in out, "a folder given as another build that is a listed build is shown as that build (exit %d)" % status)

# The first test request goes to the server on the settings' port.
port = free_port()
threading.Thread(target=http.server.ThreadingHTTPServer(("127.0.0.1", port), Server).serve_forever, daemon=True).start()
status, out = origami(["--yes", "--answer", "service=no"], os.path.join(tmp, "download"), roomy, {"port": port, "ORIGAMI_TEST_BUILDS": builds})
check(status == 0 and "Hello from a stub server." in out, "a first test request is answered (exit %d)" % status)
status, out = origami(["--answer", "test=yes", "--answer", "service=no", "--answer", "glm=keep"], os.path.join(tmp, "download"), roomy, {"ORIGAMI_TEST_BUILDS": builds})
check(status == 0 and "no server answers on port 1" in out, "no server: how to start one is said")

# Answers it refuses, and the classic setup a script without answers still gets.
status, out = origami(["--answer", "nothing=x"], os.path.join(tmp, "bad"), roomy)
check(status == 2 and "--answer takes step=choice" in out, "an unknown step is a usage error")
status, out = origami(["--answer", "qwen=nope"], os.path.join(tmp, "bad"), roomy)
check(status == 2 and "is not a choice at qwen" in out, "an unknown choice is a usage error")
status, out = origami([], os.path.join(tmp, "classic"), roomy)
check(status == 1 and "pass --yes to confirm" in out and "Return takes" not in out, "a script without --yes or --answer gets the classic setup")

subprocess.run(["rm", "-rf", tmp])
print("%d failure(s)" % failures)
sys.exit(1 if failures else 0)
