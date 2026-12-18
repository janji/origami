"""W7 gate summary (family_split_replay.py output) over replay JSON lines (files in run order): fidelity of arm A, B against A per waiting layer in
both halves, p99, and A4's model-drive per-record time against A's."""
import json, sys

blocks = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.startswith("{")]
arms = sorted({b["arm"] for b in blocks})
for i, b in enumerate(blocks):
    b["i"] = i
half = len(blocks) // 2


def agg(sel):
    waits = [w for b in sel for w in b["wait_ms"]]
    rec = {d: [0.0, 0] for d in ("copy", "model", "split")}
    for b in sel:
        for d in rec:
            if b["per_record_ms"][d] is not None:
                rec[d][0] += b["per_record_ms"][d] * b["records"][d]
                rec[d][1] += b["records"][d]
    spans = {d: sum(b["span_ms"][d] for b in sel) for d in ("copy", "model")}
    s = sorted(waits)
    return {
        "layers": len(waits), "wait_mean": sum(waits) / len(waits), "p99": s[min(len(s) - 1, int(0.99 * len(s)))],
        "per_record": {d: (v[0] / v[1] if v[1] else None) for d, v in rec.items()}, "records": {d: v[1] for d, v in rec.items()},
        "span_ratio": spans["copy"] / spans["model"] if spans["model"] else None,
        "spans_per_layer": {d: spans[d] / len(waits) for d in spans},
        "slow_share": sum(b["slow_share"] for b in sel) / len(sel),
    }


out = {}
for arm in arms:
    sel = [b for b in blocks if b["arm"] == arm]
    out[arm] = {"all": agg(sel), "first": agg([b for b in sel if b["i"] < half]), "second": agg([b for b in sel if b["i"] >= half])}
for arm, v in out.items():
    a = v["all"]
    print(f"{arm}: layers {a['layers']} wait {a['wait_mean']:.3f} ms (halves {v['first']['wait_mean']:.3f} / {v['second']['wait_mean']:.3f}) "
          f"p99 {a['p99']:.2f}; per record {', '.join(f'{d} {x:.2f}' for d, x in a['per_record'].items() if x)} "
          f"(n {a['records']}); span ratio {a['span_ratio']:.3f}; spans/layer {a['spans_per_layer']}; slow share {a['slow_share']:.2f}")
A = out.get("A")
if A:
    pr = A["all"]["per_record"]
    print("fidelity: copy %.2f vs 4.24 (%+.0f%%), model %.2f vs 4.84 (%+.0f%%), span ratio %.3f vs 0.894 (%+.0f%%)" % (
        pr["copy"], (pr["copy"] / 4.24 - 1) * 100, pr["model"], (pr["model"] / 4.84 - 1) * 100,
        A["all"]["span_ratio"], (A["all"]["span_ratio"] / (79.0 / 88.4) - 1) * 100))
    if "B" in out:
        for h in ("first", "second", "all"):
            print("B - A %s: %+.3f ms per waiting layer" % (h, out["B"][h]["wait_mean"] - A[h]["wait_mean"]))
        print("p99 B - A: %+.2f ms" % (out["B"]["all"]["p99"] - A["all"]["p99"]))
    if "A4" in out:
        print("A4 model per record %.2f vs A %.2f: %+.1f%%; wait %+.3f ms" % (
            out["A4"]["all"]["per_record"]["model"], pr["model"], (out["A4"]["all"]["per_record"]["model"] / pr["model"] - 1) * 100,
            out["A4"]["all"]["wait_mean"] - A["all"]["wait_mean"]))
