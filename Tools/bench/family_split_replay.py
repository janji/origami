#!/usr/bin/env python3
"""W7: an engine-faithful replay of DeepSeek (1214) decode demand reads on the real files, read-only, no model loaded.

Per waiting layer: NB(mean 1.325, k 5) records given >= 1, keys of one layer weighted by production's misses; with p 0.54 a
copy guess (a whole copy-held record, prefetch) starts 2.3 ms before the layer's reads. Copy reads are aligned uncached
reads of the copy payload (`HotCopy.read`); GGUF reads are one job per part (gate, up, down) of serial pieces, at most
1 MiB while unaligned (`ExactIO.c`), on F_NOCACHE descriptors. Arms:
  A  today's rule: non-held records to the model drive, then each held one to the drive whose queue ends first,
     latency + (outstanding + pending + record) / rate, ties to the copy (`copyShare` / `IOScheduler.earliestSource`);
  B  each held record split at a 16 KiB-rounded point where both drives would end together (same estimates);
  A4 arm A with each GGUF part read as one 4 KiB-aligned superset (direct).
Estimates learn per drive per layer as `FamilyWeights.learn` (rate bytes/span, latency service/record - record/rate,
EMA 1/8), each arm its own, seeded from production's medians. Prints one JSON line per block.

  family_split_replay.py --banks banks.json (from gguf_expert_banks.py) --index index.json --misses misses.json --arms A,B --block 50 --blocks 4 --seed 1
"""
import argparse, bisect, fcntl, json, math, mmap, os, random, threading, time
from concurrent.futures import ThreadPoolExecutor

F_NOCACHE, PIECE, PAGE = 48, 1 << 20, 4096


def nb_count(rng, mean=1.325, k=5):
    while True:  # gamma-Poisson mixture, conditioned on >= 1
        lam = rng.gammavariate(k, mean / k)
        n, p = 0, rng.random()
        term = s = math.exp(-lam)
        while p > s:
            n += 1
            term *= lam / n
            s += term
        if n >= 1:
            return min(n, 20)


class Replay:
    def __init__(self, args):
        banks = json.load(open(args.banks))
        self.experts = banks["experts"]
        self.layers = {int(l): v for l, v in banks["layers"].items()}
        index = json.load(open(args.index))
        self.copy_offset = {k: o for k, o in zip(index["keys"], index["offsets"]) if k >= 0}
        payload = os.path.join(os.path.dirname(args.index), index["payload"])
        self.copy_fd = self.open(payload)
        self.files = {}
        for parts in self.layers.values():
            for path, _, _ in parts:
                if path not in self.files:
                    self.files[path] = self.open(path)
        misses = {int(k): v for k, v in json.load(open(args.misses)).items()}
        self.by_layer = {}
        for key, count in misses.items():
            layer = key // self.experts
            if layer in self.layers and count > 0:
                self.by_layer.setdefault(layer, []).append((key, count))
        self.layer_keys = sorted(self.by_layer)
        self.layer_cum = self.cumulative([sum(c for _, c in self.by_layer[l]) for l in self.layer_keys])
        self.key_cum = {l: self.cumulative([c for _, c in v]) for l, v in self.by_layer.items()}
        held = [k for k in misses if k in self.copy_offset]
        self.guess_keys, self.guess_cum = held, self.cumulative([misses[k] for k in held])
        self.pool = {"copy": ThreadPoolExecutor(64), "model": ThreadPoolExecutor(64)}
        self.slots = [mmap.mmap(-1, 11 << 20) for _ in range(24)]  # page-aligned slot buffers
        self.lock = threading.Lock()
        self.outstanding = {"copy": 0, "model": 0}
        self.slow = [0.0, 0.0]  # model-drive job seconds below 200 MB/s, all model-drive job seconds

    @staticmethod
    def open(path):
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        return fd

    @staticmethod
    def cumulative(weights):
        out, s = [], 0
        for w in weights:
            s += w
            out.append(s)
        return out

    def pick(self, rng, items, cum):
        return items[bisect.bisect_right(cum, rng.random() * cum[-1])]

    def record_bytes(self, key):
        return sum(p[2] for p in self.layers[key // self.experts])

    def copy_job(self, key, start, length, slot):
        view = memoryview(self.slots[slot])[start:start + length]
        t0 = time.perf_counter()
        assert os.preadv(self.copy_fd, [view], self.copy_offset[key] + start) == length
        return t0, time.perf_counter()

    def gguf_job(self, key, part, start, length, prefix, slot, aligned):
        path, offset, part_bytes = self.layers[key // self.experts][part]
        fd, at = self.files[path], offset + (key % self.experts) * part_bytes + start
        t0 = time.perf_counter()
        if aligned:  # one direct read of the 4 KiB-aligned superset
            lo, hi = at // PAGE * PAGE, (at + length + PAGE - 1) // PAGE * PAGE
            view = memoryview(self.slots[slot])[:hi - lo]
            assert os.preadv(fd, [view], lo) == hi - lo
        else:
            view, done = memoryview(self.slots[slot]), 0
            while done < length:
                chunk = length - done
                if ((prefix + done) | (at + done)) & (PAGE - 1):
                    chunk = min(chunk, PIECE)
                got = os.preadv(fd, [view[prefix + done:prefix + done + chunk]], at + done)
                assert got > 0
                done += got
        t1 = time.perf_counter()
        with self.lock:
            self.slow[1] += t1 - t0
            if length / (t1 - t0) < 200e6:
                self.slow[0] += t1 - t0
        return t0, t1

    def submit(self, drive, nbytes, fn, *a):
        with self.lock:
            self.outstanding[drive] += nbytes
        def run():
            try:
                return fn(*a)
            finally:
                with self.lock:
                    self.outstanding[drive] -= nbytes
        return self.pool[drive].submit(run)

    def jobs_for_model(self, key, start, end, slot, aligned):
        """GGUF jobs covering record bytes [start, end): one per part intersecting it."""
        jobs, base = [], 0
        for part, (_, _, part_bytes) in enumerate(self.layers[key // self.experts]):
            lo, hi = max(start, base), min(end, base + part_bytes)
            if lo < hi:
                jobs.append(("model", hi - lo, self.gguf_job, key, part, lo - base, hi - lo, lo, slot, aligned))
            base += part_bytes
        return jobs

    def layer(self, rng, arm, est):
        """One waiting layer; returns its wait and per-record / per-drive observations."""
        layer = self.pick(rng, self.layer_keys, self.layer_cum)
        keys, n = set(), nb_count(rng)
        while len(keys) < min(n, len(self.by_layer[layer])):
            keys.add(self.pick(rng, [k for k, _ in self.by_layer[layer]], self.key_cum[layer]))
        keys = sorted(keys)
        guess = None
        if rng.random() < 0.54:
            g = self.pick(rng, self.guess_keys, self.guess_cum)
            guess = self.submit("copy", self.record_bytes(g), self.copy_job, g, 0, self.record_bytes(g), 23)
            time.sleep(0.0023)
        start = time.perf_counter()
        with self.lock:
            queued = dict(self.outstanding)
        pending = {"copy": 0, "model": 0}
        plan = []  # per record: list of jobs
        held = [k for k in keys if k in self.copy_offset]
        for slot, key in enumerate(keys):
            if key not in self.copy_offset:
                r = self.record_bytes(key)
                pending["model"] += r
                plan.append((key, self.jobs_for_model(key, 0, r, slot, arm == "A4")))
        def finish(d, extra):
            lat, rate = est[d]
            return lat + (queued[d] + pending[d] + extra) / rate
        for key in held:
            slot, r = keys.index(key), self.record_bytes(key)
            if arm in ("A", "A4"):
                to_copy = finish("copy", r) <= finish("model", r)
                x = r if to_copy else 0
            else:
                (lc, bc), (lm, bm) = est["copy"], est["model"]
                x = (lm - lc + (queued["model"] + pending["model"] + r) / bm - (queued["copy"] + pending["copy"]) / bc) / (1 / bc + 1 / bm)
                x = min(r, max(0, round(x / 16384) * 16384))
            pending["copy"] += x
            pending["model"] += r - x
            jobs = [("copy", x, self.copy_job, key, 0, x, slot)] if x else []
            plan.append((key, jobs + self.jobs_for_model(key, x, r, slot, arm == "A4")))
        futures = [(key, [(j[0], j[1], self.submit(j[0], j[1], *j[2:])) for j in jobs]) for key, jobs in plan]
        records, drives = [], {"copy": [], "model": []}
        end = start
        for key, jobs in futures:
            times = [(d, b) + f.result() for d, b, f in jobs]
            end = max(end, max(t[3] for t in times))
            for d, b, t0, t1 in times:
                drives[d].append((b, t0, t1))
            ds = {t[0] for t in times}
            records.append((ds.pop() if len(ds) == 1 else "split", self.record_bytes(key),
                            max(t[3] for t in times) - min(t[2] for t in times)))
        wait = end - start
        if guess:
            guess.result()
        # Learning, as FamilyWeights.learn: per drive, bytes over span, latency from per-record (B: per-job) service.
        for d, js in drives.items():
            if not js:
                continue
            nbytes = sum(b for b, _, _ in js)
            span = max(t1 for _, _, t1 in js) - min(t0 for _, t0, _ in js)
            lat, rate = est[d]
            new = min(64e9, max(1e6, min(rate * 4, max(rate / 4, nbytes / span))))
            whole = [r for r in records if r[0] == d]
            if arm == "B" or not whole:
                service = sum(t1 - t0 for _, t0, t1 in js)
                latency = min(0.05, max(0, (service - nbytes / rate) / len(js)))
            else:
                latency = min(0.05, max(0, sum(r[2] for r in whole) / len(whole) - whole[0][1] / rate))
            est[d] = (lat + (latency - lat) / 8, rate + (new - rate) / 8)
        spans = {d: (max(t1 for _, _, t1 in js) - min(t0 for _, t0, _ in js)) if js else 0.0 for d, js in drives.items()}
        return wait, records, spans


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--banks", required=True)
    p.add_argument("--index", required=True)
    p.add_argument("--misses", required=True)
    p.add_argument("--arms", default="A,B")
    p.add_argument("--block", type=int, default=50)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--gap-ms", type=float, default=2.0)
    args = p.parse_args()
    replay = Replay(args)
    arms = args.arms.split(",")
    seed = {"copy": (0.72e-3, 2.78e9), "model": (0.91e-3, 2.17e9)}  # production's medians, 3.3.9 1214 replies
    est = {a: dict(seed) for a in arms}
    for block in range(args.blocks):
        for arm in arms if block % 2 == 0 else arms[::-1]:  # A, B, A4 then A4, B, A: no arm always first
            rng = random.Random(args.seed * 100003 + block)  # same layers and keys for every arm in a block
            waits, recs, spans = [], [], {"copy": 0.0, "model": 0.0}
            replay.slow = [0.0, 0.0]
            for _ in range(args.block):
                w, r, s = replay.layer(rng, arm, est[arm])
                waits.append(w * 1e3)
                recs += r
                for d in spans:
                    spans[d] += s[d] * 1e3
                time.sleep(args.gap_ms / 1e3)
            per = {d: [t * 1e3 for k, _, t in recs if k == d] for d in ("copy", "model", "split")}
            print(json.dumps({
                "block": block, "arm": arm, "layers": len(waits), "wait_ms": waits,
                "per_record_ms": {d: (sum(v) / len(v) if v else None) for d, v in per.items()},
                "records": {d: len(v) for d, v in per.items()},
                "span_ms": spans, "slow_share": replay.slow[0] / replay.slow[1] if replay.slow[1] else 0.0,
                "estimates": {d: [round(est[arm][d][0] * 1e3, 3), round(est[arm][d][1] / 1e9, 3)] for d in est[arm]},
            }), flush=True)


if __name__ == "__main__":
    main()
