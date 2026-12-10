#!/usr/bin/env python3
"""Markdown tables from replay_runner.py runs.

    replay_tables.py levels RUN_DIR [--exact LEG] [--model NAME]
        per leg against the exact leg of the same run (same requests, same load): decode tok/s, speed against exact,
        agreement with exact's reply, points lost, and the bar: at least 10% faster, and at most 1 point lost per 8%
        gained. Per part (thinking, answer text, tool call) when the server reports which positions differ.
    replay_tables.py pair --a RUN_DIR [--a ...] --b RUN_DIR [--b ...] [--names A,B]
        two builds on the same turns (A/B/A/B loads): first word, decode tok/s, bytes read per device and expert
        misses per token from the request records, the time split, and whether the reference tokens are equal.
    replay_tables.py window RUNS_DIR
        every stage folder under RUNS_DIR that holds a stage.json ({"kind": "levels"|"pair"|"plain", ...}).
"""
import argparse
import json
import pathlib
import statistics

PARTS = ("thinking", "answer", "tool")
GAIN_FLOOR, POINTS_PER_GAIN = 10.0, 1 / 8


def results(run, leg=None):
    """result.json of every turn in a run folder, by turn id then leg."""
    found = {}
    for path in sorted(pathlib.Path(run).glob("*/*/result.json")):
        row = json.loads(path.read_text())
        if row.get("ok") and (leg is None or row["leg"] == leg):
            found.setdefault(row["turn"], {})[row["leg"]] = row
    return found


def decode_seconds(row):
    tps = row.get("decode_tps")
    n = row.get("completion_tokens") or 0
    return (n - 1) / tps if tps and n > 1 else None


def bar(gain, lost):
    if gain is None or lost is None:
        return "n/a"
    return "pass" if gain >= GAIN_FLOOR and lost <= gain * POINTS_PER_GAIN else "fail"


def fmt(value, pattern="%.1f"):
    return "n/a" if value is None else pattern % value


def levels(run, exact="exact", model=""):
    rows = results(run)
    legs = sorted({leg for per in rows.values() for leg in per if leg != "reference" and "@" not in leg},
                  key=lambda x: (x != exact, x))
    if exact not in legs:
        return "No `%s` leg in %s: speed against exact needs exact decoded along the same reply.\n" % (exact, run)
    totals = {}
    for leg in legs:
        t = {"tokens": 0, "seconds": 0.0, "agreed": 0, "positions": 0, "turns": 0,
             "parts": {p: {"tokens": 0, "seconds": 0.0, "agreed": 0, "positions": 0, "known": True} for p in PARTS}}
        for turn, per in rows.items():
            # Only turns every leg finished count, so each leg is measured on the same tokens.
            if not all(name in per for name in legs):
                continue
            row = per[leg]
            seconds = decode_seconds(row)
            teacher = row.get("teacher") or {}
            if seconds is None or not teacher.get("positions"):
                continue
            t["turns"] += 1
            t["tokens"] += row["completion_tokens"] - 1
            t["seconds"] += seconds
            t["agreed"] += teacher["agreed"]
            t["positions"] += teacher["positions"]
            for part in PARTS:
                p = t["parts"][part]
                p["tokens"] += row["parts"][part]["tokens"]
                p["seconds"] += row["parts"][part]["seconds"]
                split = (row.get("teacher_parts") or {}).get(part)
                alone = per.get(leg + "@thinking", {}).get("teacher")
                if split is None and part == "thinking" and alone:
                    split = {"agreed": alone["agreed"], "positions": alone["positions"]}
                if split is None:
                    p["known"] = False
                else:
                    p["agreed"] += split["agreed"]
                    p["positions"] += split["positions"]
        totals[leg] = t
    base = totals[exact]
    base_tps = base["tokens"] / base["seconds"] if base["seconds"] else None
    base_agree = 100.0 * base["agreed"] / base["positions"] if base["positions"] else None
    title = "Levels along exact's reply%s (%s): %d turns, %d tokens" % (
        " for " + model if model else "", run, base["turns"], base["positions"])
    lines = [title, "", "| Leg | tok/s | Speed vs exact | Agreement | Points lost | Allowed | Bar |", "|---|---|---|---|---|---|---|"]
    for leg in legs:
        t = totals[leg]
        tps = t["tokens"] / t["seconds"] if t["seconds"] else None
        gain = 100.0 * (tps / base_tps - 1) if tps and base_tps else None
        agree = 100.0 * t["agreed"] / t["positions"] if t["positions"] else None
        lost = base_agree - agree if agree is not None and base_agree is not None else None
        allowed = gain * POINTS_PER_GAIN if gain is not None and gain > 0 else 0.0
        lines.append("| %s | %s | %s | %s | %s | %s | %s |" % (
            leg, fmt(tps, "%.2f"), fmt(gain, "%+.1f%%"), fmt(agree, "%.2f%%"), fmt(lost, "%.2f"), fmt(allowed, "%.2f"),
            "(reference)" if leg == exact else bar(gain, lost)))
    lines += ["", "Per part (speed from the stream's frames; agreement from the server's `differences` list, or for the thinking "
              "part from a leg's thinking pass):", "",
              "| Leg | Part | Tokens | tok/s | Speed vs exact | Agreement | Points lost | Bar |", "|---|---|---|---|---|---|---|---|"]
    for leg in legs:
        for part in PARTS:
            p, b = totals[leg]["parts"][part], base["parts"][part]
            if not b["tokens"]:
                continue
            tps = p["tokens"] / p["seconds"] if p["seconds"] else None
            btps = b["tokens"] / b["seconds"] if b["seconds"] else None
            gain = 100.0 * (tps / btps - 1) if tps and btps else None
            agree = 100.0 * p["agreed"] / p["positions"] if p["known"] and p["positions"] else None
            bagree = 100.0 * b["agreed"] / b["positions"] if b["known"] and b["positions"] else None
            lost = bagree - agree if agree is not None and bagree is not None else None
            lines.append("| %s | %s | %d | %s | %s | %s | %s | %s |" % (
                leg, part, p["tokens"], fmt(tps, "%.2f"), fmt(gain, "%+.1f%%"), fmt(agree, "%.2f%%"), fmt(lost, "%.2f"),
                "(reference)" if leg == exact else bar(gain, lost)))
    return "\n".join(lines) + "\n"


def device_bytes(record):
    """Expert bytes read by device (model drive, internal copy) from a request record's phase counters."""
    counters = (record or {}).get("phase_counters") or {}
    model = internal = 0.0
    for key, value in counters.items():
        name = key.split(".")[-1]
        if name in ("original_expert_bytes", "packed_expert_bytes") or key.endswith("_expert_model_bytes"):
            model += value
        elif name == "hot_copy_expert_bytes" or key.endswith("_expert_copy_bytes"):
            internal += value
    return model, internal


def misses(record):
    counters = (record or {}).get("phase_counters") or {}
    if "generation.cache_misses" in counters:
        return counters["generation.cache_misses"]
    if "decode_expert_lookups" in counters:
        return counters["decode_expert_lookups"] - counters.get("decode_expert_hits", 0)
    return None


def side(runs):
    """Per turn: the reference rows of every load of one build, with its record."""
    per = {}
    for run in runs:
        for turn, legs in results(run, "reference").items():
            row = legs["reference"]
            path = pathlib.Path(run) / turn / "reference" / "record.json"
            row["record"] = json.loads(path.read_text()) if path.exists() else None
            row["tokens_list"] = row.get("tokens")
            per.setdefault(turn, []).append(row)
    return per


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def summary(rows):
    first = mean(r.get("first_word_seconds") for r in rows)
    tps = mean(r.get("decode_tps") for r in rows)
    tokens = sum(r.get("completion_tokens") or 0 for r in rows)
    model = sum(device_bytes(r["record"])[0] for r in rows)
    internal = sum(device_bytes(r["record"])[1] for r in rows)
    miss = [misses(r["record"]) for r in rows]
    miss_rate = sum(miss) / tokens if tokens and None not in miss else None
    stages = {}
    for r in rows:
        for key, value in ((r["record"] or {}).get("stage_seconds") or {}).items():
            stages[key] = stages.get(key, 0.0) + value / len(rows)
    return first, tps, model / max(len(rows), 1), internal / max(len(rows), 1), miss_rate, stages


def pair(a_runs, b_runs, names=("A", "B")):
    a, b = side(a_runs), side(b_runs)
    turns = [t for t in a if t in b]
    lines = ["Pair %s against %s: %d turns, loads %d and %d" % (names[1], names[0], len(turns), len(a_runs), len(b_runs)),
             "", "| Turn | New tokens | First word %s / %s (s) | tok/s %s / %s | Model drive MB %s / %s | Internal MB %s / %s | Misses per token %s / %s | Tokens equal |"
             % (names * 5), "|---|---|---|---|---|---|---|---|"]
    all_a, all_b, equal = [], [], 0
    for turn in turns:
        ra, rb = a[turn], b[turn]
        all_a += ra
        all_b += rb
        sa, sb = summary(ra), summary(rb)
        ta = {json.dumps(r["tokens_list"]) for r in ra}
        tb = {json.dumps(r["tokens_list"]) for r in rb}
        same = len(ta | tb) == 1
        equal += same
        new = mean(r.get("new_tokens") for r in ra + rb)
        lines.append("| %s | %s | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %s |" % (
            turn, fmt(new, "%.0f"), fmt(sa[0]), fmt(sb[0]), fmt(sa[1], "%.2f"), fmt(sb[1], "%.2f"),
            fmt(sa[2] / 1e6, "%.0f"), fmt(sb[2] / 1e6, "%.0f"), fmt(sa[3] / 1e6, "%.0f"), fmt(sb[3] / 1e6, "%.0f"),
            fmt(sa[4], "%.1f"), fmt(sb[4], "%.1f"), "yes" if same else "NO"))
    sa, sb = summary(all_a), summary(all_b)
    lines.append("| **all** | | %s / %s | %s / %s | %s / %s | %s / %s | %s / %s | %d of %d |" % (
        fmt(sa[0]), fmt(sb[0]), fmt(sa[1], "%.2f"), fmt(sb[1], "%.2f"), fmt(sa[2] / 1e6, "%.0f"),
        fmt(sb[2] / 1e6, "%.0f"), fmt(sa[3] / 1e6, "%.0f"), fmt(sb[3] / 1e6, "%.0f"), fmt(sa[4], "%.1f"),
        fmt(sb[4], "%.1f"), equal, len(turns)))
    keys = sorted(set(sa[5]) | set(sb[5]))
    if keys:
        lines += ["", "Time split per request (s, mean): " + "; ".join(
            "%s %s / %s" % (k, fmt(sa[5].get(k), "%.2f"), fmt(sb[5].get(k), "%.2f")) for k in keys)]
    return "\n".join(lines) + "\n"


def plain(run):
    lines = ["Replay %s" % run, "", "| Turn | New tokens | First word (s) | Tokens | tok/s | Model drive MB | Internal MB | Misses per token |",
             "|---|---|---|---|---|---|---|---|"]
    for turn, legs in results(run, "reference").items():
        row = legs["reference"]
        path = pathlib.Path(run) / turn / "reference" / "record.json"
        record = json.loads(path.read_text()) if path.exists() else None
        model, internal = device_bytes(record)
        m = misses(record)
        lines.append("| %s | %s | %s | %d | %s | %.0f | %.0f | %s |" % (
            turn, row.get("new_tokens"), fmt(row.get("first_word_seconds")), row.get("completion_tokens") or 0,
            fmt(row.get("decode_tps"), "%.2f"), model / 1e6, internal / 1e6,
            fmt(m / row["completion_tokens"] if m is not None and row.get("completion_tokens") else None)))
    return "\n".join(lines) + "\n"


def window(root):
    out = []
    for stage in sorted(pathlib.Path(root).glob("*/stage.json")):
        spec = json.loads(stage.read_text())
        out.append("### %s\n" % stage.parent.name)
        if spec.get("note"):
            out.append(spec["note"] + "\n")
        try:
            if spec["kind"] == "levels":
                out.append(levels(stage.parent / spec["run"], spec.get("exact", "exact"), spec.get("model", "")))
            elif spec["kind"] == "pair":
                out.append(pair([stage.parent / r for r in spec["a"]], [stage.parent / r for r in spec["b"]],
                                tuple(spec.get("names", ["A", "B"]))))
            else:
                for run in spec.get("runs", []):
                    out.append(plain(stage.parent / run))
        except Exception as error:  # one broken stage must not hide the others
            out.append("(no table: %s)\n" % error)
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    l = sub.add_parser("levels")
    l.add_argument("run")
    l.add_argument("--exact", default="exact")
    l.add_argument("--model", default="")
    p = sub.add_parser("pair")
    p.add_argument("--a", action="append", required=True)
    p.add_argument("--b", action="append", required=True)
    p.add_argument("--names", default="A,B")
    w = sub.add_parser("window")
    w.add_argument("root")
    args = parser.parse_args()
    if args.command == "levels":
        print(levels(args.run, args.exact, args.model))
    elif args.command == "pair":
        print(pair(args.a, args.b, tuple(args.names.split(","))))
    else:
        print(window(args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
