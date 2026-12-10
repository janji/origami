#!/usr/bin/env python3
"""How many reply tokens a prompt-lookup drafter could propose (ROADMAP 0.19 item 11, the gate of item 19).

Reads agent session logs (Pi's `~/.pi/agent/sessions/**/*.jsonl`, read-only), renders each conversation the way Qwen's
chat template does, and for every reply of the chosen model replays a drafter: at each reply position it takes the
longest match (at least n tokens) of the stream's last tokens found earlier in the prompt or the reply so far, proposes
the k tokens that followed it, and counts how many the real reply accepts. A cycle yields accepted + 1 tokens (the
model always adds one of its own). Per part of the reply (thinking, answer text, tool call) and overall it prints the
share of cycles with a proposal, accepted tokens per proposal, tokens per cycle, and the extra-row cost c at which
tokens / (cycles + c * rows proposed) is 1.10 (the gate) and 1.00 (break-even).

Tokens: Qwen's own byte-level BPE from its `tokenizer.json` (--tokenizer); its split regex is approximated with
Python's `re` (\\p{L} as [^\\W\\d_], \\p{N} as \\d). Without --tokenizer a word/punctuation regex stands in.
Not rendered: the request's tool schemas (not in the logs) and image tokens. --records (`~/origami-requests`)
keeps only replies whose request record names Qwen's experts and checks token counts against the records.

  prompt_lookup.py [--sessions GLOB] [--records DIR] [--since 2026-12-02] [--until 2026-12-04] [--tokenizer FILE]
  prompt_lookup.py --self-test
"""
import argparse, glob, json, os, re, sys
from datetime import datetime
from collections import defaultdict

SPECIAL = re.compile(r"(<\|[a-z_]+\|>|</?think>|</?tool_call>|</?tool_response>)")
SPLIT = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|(?:_|[^\r\n\w])?[^\W\d_]+|\d| ?(?:_|[^\s\w])+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
WORDS = re.compile(r"\w+|\s+|[^\w\s]")


class Tokenizer:
    """Byte-level BPE from a tokenizer.json, or (path None) one token per word, space run or symbol."""

    def __init__(self, path=None):
        self.cache, self.ids = {}, {}
        if path is None:
            self.ranks = None
            return
        t = json.load(open(path, encoding="utf-8"))
        self.vocab = t["model"]["vocab"]
        merges = [tuple(m.split(" ", 1)) if isinstance(m, str) else tuple(m) for m in t["model"]["merges"]]
        self.ranks = {m: i for i, m in enumerate(merges)}
        self.added = {a["content"]: a["id"] for a in t["added_tokens"]}
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:] + [256 + n for n in range(256) if n not in bs]
        bs += [n for n in range(256) if n not in bs]
        self.byte = {b: chr(c) for b, c in zip(bs, cs)}

    def _bpe(self, word):
        parts = list(word)
        while len(parts) > 1:
            pairs = [(self.ranks.get((a, b), 1 << 30), i) for i, (a, b) in enumerate(zip(parts, parts[1:]))]
            rank, i = min(pairs)
            if rank == 1 << 30:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return [self.vocab.get(p, -1) for p in parts]

    def encode(self, text):
        out = []
        for piece in SPECIAL.split(text):
            if not piece:
                continue
            if self.ranks is None and SPECIAL.fullmatch(piece):
                out.append(self.ids.setdefault(piece, len(self.ids)))
                continue
            if self.ranks is not None and piece in self.added:
                out.append(self.added[piece])
                continue
            for word in (SPLIT if self.ranks is not None else WORDS).findall(piece):
                ids = self.cache.get(word)
                if ids is None:
                    if self.ranks is None:
                        ids = [self.ids.setdefault(word, len(self.ids))]
                    else:
                        ids = self._bpe("".join(self.byte[b] for b in word.encode("utf-8")))
                    self.cache[word] = ids
                out.extend(ids)
        return out


def text_of(content, kind="text"):
    if isinstance(content, str):
        return content
    return "".join(c.get(kind, "") for c in content or [] if c.get("type") == kind)


def render_calls(calls, had_text):
    out = ""
    for i, call in enumerate(calls):
        lead = ("\n\n" if had_text else "") if i == 0 else "\n"
        out += f"{lead}<tool_call>\n<function={call.get('name')}>\n"
        for key, value in (call.get("arguments") or {}).items():
            value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            out += f"<parameter={key}>\n{value}\n</parameter>\n"
        out += "</function>\n</tool_call>"
    return out


def render_reply(message):
    """The reply as the model wrote it after the prompt's '<think>\\n': [(part, text)]."""
    content = message.get("content") or []
    thinking, text = text_of(content, "thinking").strip(), text_of(content).strip()
    calls = [c for c in content if c.get("type") == "toolCall"]
    parts = [("thinking", thinking + "\n</think>\n\n"), ("text", text)]
    parts.append(("tool", render_calls(calls, bool(text)) + "<|im_end|>") if calls else ("text", "<|im_end|>"))
    return [(p, s) for p, s in parts if s]


def render_prompt(messages):
    """Qwen's chat template over Pi's messages (earlier thinking kept: preserve_thinking), as a list of text segments."""
    out, in_tools = [], False
    for m in messages:
        role = m.get("role")
        if role != "toolResult" and in_tools:
            out.append("<|im_end|>\n")
            in_tools = False
        if role == "system":
            sections = m.get("sections") or {}
            body = text_of(m.get("content")) or "\n\n".join(str(v) for v in sections.values())
            out.append("<|im_start|>system\n# Tools\n\n<tools>\n</tools>\n\n" + body.strip() + "<|im_end|>\n")
        elif role == "user":
            out.append("<|im_start|>user\n" + text_of(m.get("content")).strip() + "<|im_end|>\n")
        elif role == "assistant":
            content = m.get("content") or []
            text = text_of(content).strip()
            calls = render_calls([c for c in content if c.get("type") == "toolCall"], bool(text))
            think = text_of(content, "thinking").strip()
            out.append("<|im_start|>assistant\n<think>\n" + think + "\n</think>\n\n" + text + calls + "<|im_end|>\n")
        elif role == "toolResult":
            out.append(("" if in_tools else "<|im_start|>user") + "\n<tool_response>\n" + text_of(m.get("content")) + "\n</tool_response>")
            in_tools = True
    if in_tools:
        out.append("<|im_end|>\n")
    out.append("<|im_start|>assistant\n<think>\n")
    return out


def best_matches(stream, start, cap=256, candidates=64):
    """For each reply position j (stream index start + j): (match length, index after the match), the longest match
    of the stream's last tokens before it, the latest on ties. shortcut: only the 64 latest occurrences of each
    n-gram are tried, so a longer match further back can be missed; raise `candidates` if that matters."""
    index = {n: defaultdict(list) for n in (4, 3, 2)}

    def add(q):
        for n in (4, 3, 2):
            if q >= n - 1:
                index[n][tuple(stream[q - n + 1 : q + 1])].append(q)

    for q in range(start):
        add(q)
    found = []
    for i in range(start, len(stream)):
        best = (0, None)
        for n in (4, 3, 2):
            if i < n:
                continue
            seen = index[n].get(tuple(stream[i - n : i]), [])
            for p in (seen[c] for c in range(len(seen) - 2, max(len(seen) - 2 - candidates, -1), -1)):
                length = n
                while length < cap and p - length >= 0 and stream[p - length] == stream[i - 1 - length]:
                    length += 1
                if length > best[0]:
                    best = (length, p + 1)
            if best[0]:
                break
        found.append(best)
        add(i)
    return found


def simulate(stream, start, parts, found, n, k, stats):
    j, size = 0, len(stream) - start
    while j < size:
        i = start + j
        s = stats[parts[j]]
        length, after = found[j]
        accepted = rows = 0
        if length >= n:
            proposal = stream[after : min(after + k, i)]
            rows = len(proposal)
            while accepted < rows and j + accepted < size and proposal[accepted] == stream[i + accepted]:
                accepted += 1
            s["proposals"] += 1
            s["accepted"] += accepted
            s["rows"] += rows
        step = min(accepted + 1, size - j)
        s["cycles"] += 1
        s["tokens"] += step
        j += step


def summary(s):
    cycles, tokens, rows = s["cycles"], s["tokens"], s["rows"]
    out = {
        "tokens": tokens,
        "proposal_share": round(s["proposals"] / cycles, 3) if cycles else 0,
        "accepted_per_proposal": round(s["accepted"] / s["proposals"], 2) if s["proposals"] else 0,
        "tokens_per_cycle": round(tokens / cycles, 3) if cycles else 0,
    }
    for gate in (1.10, 1.00):
        out[f"row_cost_at_{gate:.2f}"] = round((tokens / gate - cycles) / rows, 3) if rows else None
    return out


def replies(paths, model, since, until, keep):
    """(conversation before it, reply message) for each finished reply of `model` in the window."""
    for path in sorted(paths):
        entries = {}
        for line in open(path, encoding="utf-8"):
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("id"):
                entries[e["id"]] = e
        for e in entries.values():
            m = e.get("message") or {}
            if e.get("type") != "message" or m.get("role") != "assistant" or m.get("model") != model:
                continue
            if m.get("stopReason") not in ("stop", "toolUse") or not since <= e.get("timestamp", "")[:10] < until:
                continue
            record = keep(e) if keep else None
            if keep and record is None:
                continue
            chain, at = [], entries.get(e.get("parentId"))
            while at:
                if at.get("type") == "message":
                    chain.append(at["message"])
                at = entries.get(at.get("parentId"))
            yield chain[::-1], m, record


def load_records(folder):
    """A matcher: a session entry -> the record of the completed Qwen generation it came from, or None. Pi's response
    ids are not Origami's request ids, so a reply matches the record with its output token count that ended within
    two minutes of the entry."""
    by_count = defaultdict(list)
    for path in glob.glob(os.path.join(folder, "requests-*.jsonl")):
        for line in open(path, encoding="utf-8"):
            if "chat" not in line:
                continue
            r = json.loads(line)
            if r.get("outcome") == "completed" and "Qwen" in (r.get("experts") or "") and r.get("ended_at"):
                by_count[r.get("completion_tokens")].append((epoch(r["ended_at"]), r))

    def match(entry):
        output = ((entry.get("message") or {}).get("usage") or {}).get("output")
        at = epoch(entry.get("timestamp", ""))
        near = [(abs(t - at), r) for t, r in by_count.get(output, []) if at and abs(t - at) < 120]
        return min(near, key=lambda x: x[0])[1] if near else None

    return match


def epoch(stamp):
    try:
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0


def run(pairs, tokenizer, grid):
    stats = {(n, k): defaultdict(lambda: defaultdict(int)) for n, k in grid}
    check = defaultdict(list)
    count = 0
    for chain, reply, record in pairs:
        prompt = [t for seg in render_prompt(chain) for t in tokenizer.encode(seg)]
        tokens, parts = [], []
        for part, text in render_reply(reply):
            ids = tokenizer.encode(text)
            tokens += ids
            parts += [part] * len(ids)
        if not tokens:
            continue
        count += 1
        if record:
            check["prompt"].append(len(prompt) / max(record.get("prompt_tokens") or 1, 1))
            check["reply"].append(len(tokens) / max(record.get("completion_tokens") or 1, 1))
        stream = prompt + tokens
        found = best_matches(stream, len(prompt))
        for n, k in grid:
            simulate(stream, len(prompt), parts, found, n, k, stats[(n, k)])
    table = {}
    for key, by_part in stats.items():
        overall = defaultdict(int)
        for s in by_part.values():
            for f, v in s.items():
                overall[f] += v
        table[f"n{key[0]}_k{key[1]}"] = {"all": summary(overall), **{p: summary(s) for p, s in sorted(by_part.items())}}
    ratios = {f: round(sorted(v)[len(v) // 2], 3) for f, v in check.items() if v}
    return {"replies": count, "median_tokens_over_record": ratios, "table": table}


def self_test():
    tok = Tokenizer()
    assert tok.encode("a b a") == [0, 1, 2, 1, 0] and tok.encode("<think>x") == [3, 4]
    chain = [{"role": "user", "content": [{"type": "text", "text": "edit file alpha beta gamma delta now"}]}]
    reply = {"role": "assistant", "content": [
        {"type": "thinking", "thinking": "copy alpha beta gamma delta"},
        {"type": "toolCall", "name": "edit", "arguments": {"path": "alpha beta gamma delta"}}]}
    out = run([(chain, reply, None)], tok, [(2, 4), (4, 8)])
    two, four = out["table"]["n2_k4"], out["table"]["n4_k8"]
    assert two["thinking"]["accepted_per_proposal"] > 0, two
    assert two["all"]["tokens_per_cycle"] > 1 and four["all"]["tokens_per_cycle"] >= 1, out
    assert two["all"]["tokens"] == four["all"]["tokens"] == sum(len(tok.encode(t)) for _, t in render_reply(reply))
    # Nothing to copy: every cycle is one plain step.
    plain = run([([], {"role": "assistant", "content": [{"type": "text", "text": "x y"}]}, None)], tok, [(2, 2)])
    assert plain["table"]["n2_k2"]["all"]["tokens_per_cycle"] == 1.0, plain
    print("prompt_lookup self-test passed")


def main():
    p = argparse.ArgumentParser(usage=__doc__)
    p.add_argument("--sessions", default=os.path.expanduser("~/.pi/agent/sessions/**/*.jsonl"))
    p.add_argument("--records")
    p.add_argument("--model", default="origami")
    p.add_argument("--since", default="0000")
    p.add_argument("--until", default="9999")
    p.add_argument("--tokenizer")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        return self_test()
    keep = load_records(a.records) if a.records else None
    pairs = replies(glob.glob(a.sessions, recursive=True), a.model, a.since, a.until, keep)
    grid = [(n, k) for n in (2, 3, 4) for k in (2, 4, 8)]
    json.dump(run(pairs, Tokenizer(a.tokenizer), grid), sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
