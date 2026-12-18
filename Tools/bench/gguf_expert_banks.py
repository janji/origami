"""W7: the routed-expert banks of a split GGUF (read-only, headers only): per layer, the gate/up/down tensors' file, absolute
data offset and bytes per expert. Writes JSON {experts, layers: {layer: [[file, offset, part_bytes] x3]}}.

  gguf_expert_banks.py OUT.json SHARD...
"""
import json, re, struct, sys

# ggml type -> (block elements, block bytes) for the types a low-bit GGUF's experts use.
TYPES = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 10: (256, 84),
         11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 16: (256, 66), 17: (256, 74), 18: (256, 98),
         19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 29: (256, 56)}
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def header(path):
    f = open(path, "rb")
    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
    def string():
        return f.read(rd("Q")).decode("utf-8", "replace")
    def value(t):
        if t == 8:
            return string()
        if t == 9:
            it, n = rd("I"), rd("Q")
            return [value(it) for _ in range(n)]
        return rd(SCALAR[t])
    assert f.read(4) == b"GGUF"
    rd("I")
    tensors, kvs = rd("Q"), rd("Q")
    kv = {}
    for _ in range(kvs):
        k = string()
        kv[k] = value(rd("I"))
    infos = []
    for _ in range(tensors):
        name = string()
        dims = [rd("Q") for _ in range(rd("I"))]
        infos.append((name, dims, rd("I"), rd("Q")))
    align = kv.get("general.alignment", 32)
    start = (f.tell() + align - 1) // align * align
    return kv, [(n, d, t, start + o) for n, d, t, o in infos]


def main():
    out, shards = sys.argv[1], sys.argv[2:]
    experts, layers = None, {}
    for path in shards:
        kv, infos = header(path)
        for k, v in kv.items():
            if k.endswith(".expert_count") and k.count(".") == 1:
                experts = v
        for name, dims, t, offset in infos:
            m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", name)
            if not m:
                continue
            per, size = TYPES[t]
            count = 1
            for d in dims[:-1]:
                count *= d
            assert dims[-1] == experts and count % per == 0, (name, dims, t)
            layers.setdefault(int(m.group(1)), {})[m.group(2)] = [path, offset, count // per * size]
    banks = {l: [p[k] for k in ("gate", "up", "down")] for l, p in sorted(layers.items())}
    json.dump({"experts": experts, "layers": banks}, open(out, "w"))
    print(experts, len(banks), sorted({sum(b[2] for b in v) for v in banks.values()}))


if __name__ == "__main__":
    main()
