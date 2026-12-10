#!/usr/bin/env python3
"""Replays recorded chat turns against a running Origami server and measures each reply.

    replay_runner.py run --url URL --turns TURNS.json --out DIR --label NAME [--records FOLDER]
                         [--legs LEGS.json|NOTES.md ...] [--max-tokens N] [--own-replies] [--only id,id]
                         [--reference-from RUN_DIR]
    replay_runner.py legs FILE ...      print the legs a JSON file or a markdown note holds

TURNS.json is {"turns": [{"id": ..., "body": <chat request as the client sent it>, "expect": {...}}]}, in order.
For every turn the runner first sends the reference: the body at exact (`origami_mode`), greedy (temperature 0) and
with `origami_return_tokens`, so the reply's token IDs come back. Each leg then sends the same body with the leg's
extra fields and `origami_teacher_tokens` set to the reference's tokens: the server decodes along exact's reply and
reports its own agreement (`origami_teacher`). A leg is a name plus extra request fields, for example
{"name": "fast", "fields": {"origami_mode": "fast"}}; with "thinking_pass": true, a server that does not list the
positions that differ (`origami_teacher.differences`) is asked once more for the thinking part alone, so the thinking
part's agreement is known (item 16; it costs a second decode of the thinking); legs run in a rotated order from turn to turn, so none always
runs first after the reference. Without legs, a run is a plain replay (a pair's side: one run per load and binary).

Each request is streamed by stream_request.measure under a fresh User-Agent (the run label plus the start time), so
the server's request record names it; the record is then taken from the server's own request-record folder
(`--records`) by its phase counters, which equal the usage's `origami_phase_counters`. Results go to
DIR/<turn>/<leg>/: request.json, frames.jsonl, receipt.json, record.json and result.json (first word, tokens, decode
tok/s, reply split into thinking, answer text and tool call, agreement). A finished request is not sent again when the
run is repeated into the same folder.

--own-replies: from the second turn on, the assistant message that answered the previous turn is replaced by the
reference's own reply (as the agent would have stored it), so the server reuses its own reply and a turn's new
prompt tokens are only what the agent added, as in real use. Off, every body is sent as recorded (identical inputs
for every binary: what a pair needs).

--reference-from RUN_DIR: no reference is sent; the legs follow the references (request body and tokens) an earlier
run recorded, so a pair's plain replay stays the same on both builds and the levels run after it in the same load.
"""
import argparse
import copy
import datetime
import hashlib
import json
import pathlib
import re
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import stream_request  # noqa: E402

PARTS = ("thinking", "answer", "tool")


def load_legs(paths):
    """Legs from JSON files (a list of legs) or markdown notes (every ```json block that holds such a list)."""
    legs = []
    for path in paths:
        text = pathlib.Path(path).read_text()
        blocks = [text] if not str(path).endswith(".md") else re.findall(r"```json\s*\n(.*?)```", text, re.S)
        for block in blocks:
            try:
                value = json.loads(block)
            except ValueError:
                continue
            if isinstance(value, list) and all(isinstance(x, dict) and "name" in x for x in value):
                for leg in value:
                    if not re.fullmatch(r"[A-Za-z0-9_.+-]{1,40}", leg["name"]):
                        raise SystemExit("leg name %r: letters, digits and _.+- only" % leg["name"])
                    legs.append({"name": leg["name"], "fields": dict(leg.get("fields") or {}),
                                 "thinking_pass": bool(leg.get("thinking_pass"))})
    names = [leg["name"] for leg in legs]
    if len(set(names)) != len(names) or "reference" in names:
        raise SystemExit("leg names must be unique and not 'reference': %s" % names)
    return legs


def parse_frames(directory):
    """Per frame: seconds and part; the reply's text by part and its tool calls as the client assembles them."""
    marks, text = [], {"thinking": [], "answer": []}
    calls = {}
    path = directory / "frames.jsonl"
    for line in path.read_text().splitlines() if path.exists() else []:
        frame = json.loads(line)
        if frame["data"] == "[DONE]":
            continue
        event = json.loads(frame["data"])
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if thought:
                marks.append((frame["seconds"], "thinking"))
                text["thinking"].append(thought)
            if delta.get("content"):
                marks.append((frame["seconds"], "answer"))
                text["answer"].append(delta["content"])
            for call in delta.get("tool_calls") or []:
                marks.append((frame["seconds"], "tool"))
                slot = calls.setdefault(call.get("index", 0), {"id": None, "name": "", "arguments": ""})
                slot["id"] = call.get("id") or slot["id"]
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
    return marks, {k: "".join(v) for k, v in text.items()}, [calls[i] for i in sorted(calls)]


def part_split(marks, tokens, reasoning):
    """Tokens and seconds per part. Thinking is the first `reasoning` tokens (the server's count); the rest is split
    between answer text and tool call by their frames. A frame's seconds are the gap since the frame before it."""
    seconds = {p: 0.0 for p in PARTS}
    frames = {p: 0 for p in PARTS}
    previous = None
    for at, part in marks:
        if previous is not None:
            seconds[part] += at - previous
        frames[part] += 1
        previous = at
    rest = max(tokens - reasoning, 0)
    after = frames["answer"] + frames["tool"]
    answer = round(rest * frames["answer"] / after) if after else rest
    counts = {"thinking": min(reasoning, tokens), "answer": answer, "tool": rest - answer}
    return {p: {"tokens": counts[p], "seconds": seconds[p]} for p in PARTS}


def agreement_by_part(teacher, counts):
    """Agreed positions per part, when the server lists the positions that differ (`differences`); else None."""
    differences = teacher.get("differences") if teacher else None
    if differences is None:
        return None
    result, start = {}, 0
    for part in PARTS:
        end = start + counts[part]
        bad = sum(1 for p in differences if start <= p < end)
        result[part] = {"positions": counts[part], "agreed": counts[part] - bad}
        start = end
    return result


def find_record(folder, client, counters, wait=15.0):
    """The request record with this client and these phase counters (a record is written once the reply is sent)."""
    if folder is None or not counters:
        return None
    deadline = time.time() + wait
    while True:
        files = sorted(pathlib.Path(folder).glob("requests-*.jsonl"))[-2:]
        for path in files:
            for line in reversed(path.read_text(errors="replace").splitlines()):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("client") == client and row.get("phase_counters") == counters:
                    return row
        if time.time() > deadline:
            return None
        time.sleep(0.5)


def assistant_message(reply_text, calls):
    """The reply as an OpenAI-style agent stores and resends it (pi-ai's openai-completions conversion)."""
    message = {"role": "assistant", "content": reply_text["answer"] if reply_text["answer"].strip() else None}
    if reply_text["thinking"].strip():
        message["reasoning_content"] = reply_text["thinking"]
    if calls:
        def arguments(text):
            try:
                return json.dumps(json.loads(text), ensure_ascii=False, separators=(",", ":"))
            except ValueError:
                return text
        message["tool_calls"] = [{"id": c["id"] or "call_%d" % i, "type": "function",
                                  "function": {"name": c["name"], "arguments": arguments(c["arguments"])}}
                                 for i, c in enumerate(calls)]
    return message


def send(args, client, turn, leg, body, directory):
    """One request: streamed, its record pulled, result.json written. A finished one is read back instead."""
    done = directory / "result.json"
    if done.exists():
        result = json.loads(done.read_text())
        if result.get("ok"):
            return result
    directory.mkdir(parents=True, exist_ok=True)
    for name in ("frames.jsonl", "receipt.json", "record.json", "result.json"):
        (directory / name).unlink(missing_ok=True)
    receipt = stream_request.measure(args.url.rstrip("/") + "/v1/chat/completions", body, directory, args.timeout,
                                     headers={"User-Agent": client + "/1"})
    usage = receipt.get("usage") or {}
    record = find_record(args.records, client, usage.get("origami_phase_counters")) if receipt.get("complete") else None
    if record is not None:
        stream_request.write_json(directory / "record.json", record)
    marks, text, calls = parse_frames(directory)
    tokens = usage.get("completion_tokens") or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
    parts = part_split(marks, tokens, reasoning)
    teacher = usage.get("origami_teacher")
    decode_tps = (record or {}).get("decode_tps")
    if decode_tps is None and len(marks) > 1 and marks[-1][0] > marks[0][0]:
        decode_tps = (tokens - 1) / (marks[-1][0] - marks[0][0])
    prompt = usage.get("prompt_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    result = {
        "turn": turn["id"], "leg": leg["name"], "fields": leg["fields"], "client": client,
        "ok": bool(receipt.get("complete")), "error": receipt.get("error"),
        "first_word_seconds": receipt.get("first_content_seconds"), "wall_seconds": receipt.get("wall_seconds"),
        "prompt_tokens": prompt, "cached_tokens": cached,
        "new_tokens": prompt - cached if prompt is not None and cached is not None else None,
        "completion_tokens": tokens, "reasoning_tokens": reasoning, "decode_tps": decode_tps,
        "finish": receipt.get("finish_reason"), "parts": parts, "teacher": teacher,
        "teacher_parts": agreement_by_part(teacher, {p: parts[p]["tokens"] for p in PARTS}),
        "tokens_sha256": hashlib.sha256(json.dumps(usage.get("origami_tokens")).encode()).hexdigest()
        if usage.get("origami_tokens") is not None else None,
        "record_found": record is not None, "expect": turn.get("expect"),
        "reply": {"text": text, "tool_calls": calls},
    }
    if leg["name"] == "reference":
        result["tokens"] = usage.get("origami_tokens")
    stream_request.write_json(done, result)
    return result


def run(args):
    turns = json.loads(pathlib.Path(args.turns).read_text())["turns"]
    if args.only:
        wanted = set(args.only.split(","))
        turns = [t for t in turns if t["id"] in wanted]
    legs = load_legs(args.legs)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    client = re.sub(r"[^a-z0-9._-]", "-", args.label.lower()) + "-" + stamp
    manifest = {"url": args.url, "turns_file": str(args.turns), "label": args.label, "client": client,
                "legs": legs, "max_tokens": args.max_tokens, "own_replies": args.own_replies,
                "started": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "turns": [t["id"] for t in turns]}
    stream_request.write_json(out / ("manifest-%s.json" % stamp), manifest)
    previous = None  # (recorded body of the previous turn, its reference reply message)
    failures = 0
    for index, turn in enumerate(turns):
        body = copy.deepcopy(turn["body"])
        if args.own_replies and previous is not None:
            recorded, reply = previous
            n = len(recorded["messages"])
            if body["messages"][:n] == recorded["messages"] and len(body["messages"]) > n \
                    and body["messages"][n].get("role") == "assistant" and reply is not None:
                # The recorded tool results that follow answer the recorded calls' ids: the own reply takes them over.
                own, recorded_calls = copy.deepcopy(reply), body["messages"][n].get("tool_calls") or []
                if len(own.get("tool_calls") or []) == len(recorded_calls):
                    for call, was in zip(own.get("tool_calls") or [], recorded_calls):
                        call["id"] = was["id"]
                    body["messages"][n] = own
                else:
                    print("turn %s: its own reply made %d tool calls, the recorded one %d; sent as recorded"
                          % (turn["id"], len(own.get("tool_calls") or []), len(recorded_calls)), file=sys.stderr)
            else:
                print("turn %s: does not continue the previous turn; sent as recorded" % turn["id"], file=sys.stderr)
        body.update({"stream": True, "temperature": 0, "origami_return_tokens": True, "origami_mode": "exact"})
        if args.max_tokens:
            body["max_completion_tokens"] = min(int(body.get("max_completion_tokens") or args.max_tokens), args.max_tokens)
        body.pop("max_tokens", None)
        if args.reference_from:
            # Legs only, along a reference an earlier run of this load recorded (its exact request body and tokens).
            source = pathlib.Path(args.reference_from) / turn["id"] / "reference"
            if not (source / "result.json").exists():
                print("turn %s: no reference in %s, skipped" % (turn["id"], source), file=sys.stderr)
                continue
            reference = json.loads((source / "result.json").read_text())
            body = json.loads((source / "request.json").read_text())
        else:
            reference = send(args, client, turn, {"name": "reference", "fields": {}}, body, out / turn["id"] / "reference")
        print(json.dumps({k: reference.get(k) for k in ("turn", "leg", "ok", "first_word_seconds", "new_tokens",
                                                        "completion_tokens", "decode_tps", "record_found")}),
              flush=True)
        if not reference["ok"]:
            failures += 1
            previous = (turn["body"], None)
            continue
        previous = (turn["body"], assistant_message(reference["reply"]["text"], reference["reply"]["tool_calls"]))
        teacher = reference.get("tokens") or []
        if not legs:
            continue
        if len(teacher) < 2:
            print("turn %s: reference has %d tokens, legs skipped" % (turn["id"], len(teacher)), file=sys.stderr)
            continue
        for leg in legs[index % len(legs):] + legs[:index % len(legs)]:
            forced = dict(body)
            forced.update(leg["fields"])
            forced["origami_teacher_tokens"] = teacher
            forced["max_completion_tokens"] = len(teacher)
            forced.setdefault("origami_mode", "exact")
            result = send(args, client, turn, leg, forced, out / turn["id"] / leg["name"])
            failures += not result["ok"]
            reasoning = reference.get("reasoning_tokens") or 0
            if leg.get("thinking_pass") and result["ok"] and result.get("teacher_parts") is None and 1 < reasoning < len(teacher):
                # The server lists no differing positions: decode the thinking part alone along the reference, so
                # the thinking part's agreement is known (the rest is the whole reply's less this).
                alone = dict(forced, origami_teacher_tokens=teacher[:reasoning], max_completion_tokens=reasoning)
                send(args, client, turn, {"name": leg["name"] + "@thinking", "fields": leg["fields"]}, alone,
                     out / turn["id"] / (leg["name"] + "@thinking"))
            teacher_report = result.get("teacher") or {}
            print(json.dumps({"turn": turn["id"], "leg": leg["name"], "ok": result["ok"],
                              "agreed": teacher_report.get("agreed"), "positions": teacher_report.get("positions"),
                              "decode_tps": result.get("decode_tps")}), flush=True)
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True, help="the server, e.g. http://127.0.0.1:11459")
    r.add_argument("--turns", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--label", required=True, help="run label; the start time is added, so each run is new")
    r.add_argument("--records", help="the server's request_log folder")
    r.add_argument("--legs", action="append", default=[], help="legs: a JSON file or a markdown note (repeatable)")
    r.add_argument("--max-tokens", type=int, help="cap on each reference reply")
    r.add_argument("--own-replies", action="store_true")
    r.add_argument("--only", help="comma-separated turn ids")
    r.add_argument("--reference-from", help="a run folder whose references the legs follow (no reference is sent)")
    r.add_argument("--timeout", type=float, default=3600)
    l = sub.add_parser("legs")
    l.add_argument("files", nargs="+")
    args = parser.parse_args()
    if args.command == "legs":
        print(json.dumps(load_legs(args.files), indent=2))
        return 0
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
