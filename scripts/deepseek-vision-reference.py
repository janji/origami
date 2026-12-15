"""Writes the files `engine-checks --only deepseek_vision_reference` compares Origami's vision tower with.

    python3 scripts/deepseek-vision-reference.py <inference folder> <mmproj.gguf> <image> <output folder>

`inference folder`: the `inference` folder of deepseek-ai/DeepSeek-V4.1-Flash-1214 (its `vision.py` is the reference;
needs torch, numpy and Pillow). The projector's tensors (llama.cpp's names) are loaded into that module, the image is
prepared as the repository's `image_processor.py` prepares it, and the span the language model reads is written:
`patches.f32`, `span.f32` (float32, little endian) and `reference.json`. Then:

    ORIGAMI_DEEPSEEK_MMPROJ=<mmproj.gguf> ORIGAMI_DEEPSEEK_VISION_REFERENCE=<output folder> \
        .build/release/engine-checks --only deepseek_vision_reference
"""
import json, math, struct, sys, types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

inference, projector, picture, out = sys.argv[1:5]
sys.path.insert(0, inference)
from vision import Aligner, ViT  # noqa: E402


def read_gguf(path):
    f = open(path, "rb")
    def rd(fmt):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    def string():
        return f.read(rd("Q")[0]).decode()
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def value(kind):
        if kind == 8:
            return string()
        if kind == 9:
            (inner,), (count,) = rd("I"), rd("Q")
            return [value(inner) for _ in range(count)]
        return rd(scalar[kind])[0]
    assert f.read(4) == b"GGUF"
    rd("I")
    tensors, keys = rd("QQ")
    meta = {}
    for _ in range(keys):
        key = string()
        meta[key] = value(rd("I")[0])
    infos = []
    for _ in range(tensors):
        name = string()
        dims = rd("Q" * rd("I")[0])
        kind, offset = rd("IQ")
        infos.append((name, dims[::-1], kind, offset))
    align = meta.get("general.alignment", 32)
    start = (f.tell() + align - 1) // align * align
    data = {}
    for name, shape, kind, offset in infos:
        count = math.prod(shape)
        f.seek(start + offset)
        if kind == 0:
            data[name] = torch.from_numpy(np.frombuffer(f.read(count * 4), dtype="<f4").copy()).reshape(shape)
        elif kind == 30:  # bf16: the high half of a float32
            raw = np.frombuffer(f.read(count * 2), dtype="<u2").astype(np.uint32) << 16
            data[name] = torch.from_numpy(raw.view(np.float32).copy()).reshape(shape)
        else:
            raise SystemExit(f"{name} is ggml type {kind}; use the BF16 projector")
    return meta, data


meta, w = read_gguf(projector)
v = "clip.vision."
args = types.SimpleNamespace(
    vision_dim=meta[v + "embedding_length"], vision_n_heads=meta[v + "attention.head_count"],
    vision_inter_dim=meta[v + "feed_forward_length"], vision_patch_size=meta[v + "patch_size"], vision_rope_theta=10000.0,
    vision_n_layers=meta[v + "block_count"], vision_downsample_ratio=meta[v + "projector.scale_factor"],
    dim=meta[v + "projection_dim"], vision_min_pixels=meta[v + "image_min_pixels"], vision_max_n_token=1024)
vit, aligner = ViT(args), Aligner(args)
state = {"patch_embed.proj.weight": w["v.patch_embd.weight"].reshape(args.vision_dim, -1), "patch_embed.proj.bias": w["v.patch_embd.bias"],
         "norm.weight": w["v.post_ln.weight"]}
for i in range(args.vision_n_layers):
    p, b = f"v.blk.{i}.", f"blocks.{i}."
    state |= {b + "norm1.weight": w[p + "ln1.weight"], b + "norm2.weight": w[p + "ln2.weight"],
              b + "attn.wqkv.weight": w[p + "attn_qkv.weight"], b + "attn.wqkv.bias": w[p + "attn_qkv.bias"],
              b + "attn.wo.weight": w[p + "attn_out.weight"], b + "attn.wo.bias": w[p + "attn_out.bias"],
              b + "mlp.w1.weight": torch.cat([w[p + "ffn_gate.weight"], w[p + "ffn_up.weight"]]), b + "mlp.w2.weight": w[p + "ffn_down.weight"]}
vit.load_state_dict(state)
aligner.load_state_dict({"w1.weight": w["mm.1.weight"], "w1.bias": w["mm.1.bias"], "w2.weight": w["mm.2.weight"], "w2.bias": w["mm.2.bias"]})

# plan_image_grid and load_image of image_processor.py (which imports the whole encoding stack), for max_wh_ratio None.
P, R, MAXT = args.vision_patch_size, args.vision_downsample_ratio, args.vision_max_n_token
image = Image.open(picture).convert("RGB")
width, height = image.size
if 0 < width * height < args.vision_min_pixels:
    ratio = (args.vision_min_pixels / (width * height)) ** 0.5
    width, height = int(width * ratio), int(height * ratio)
bw, bh = math.ceil(width / P) * P, math.ceil(height / P) * P
grid = lambda bh, bw: (math.ceil((bh // P) / R), math.ceil((bw // P) / R))  # noqa: E731
gh, gw = grid(bh, bw)
if gh * (gw + 1) + 2 > MAXT:
    r = height / width
    mw = math.sqrt((MAXT - 2) / r + 0.25) - 0.5
    mh, cell = mw * r, P * R
    if mw < 1.0:
        bh, bw = (MAXT - 2) // 2 * cell, cell
    elif mh < 1.0:
        bh, bw = cell, (MAXT - 3) * cell
    else:
        beta = min(math.floor(mw) * cell / width, math.floor(mh) * cell / height)
        bh, bw = math.floor(height * beta / P) * P, math.floor(width * beta / P) * P
    gh, gw = grid(bh, bw)
rows, columns = bh // P, bw // P
x = torch.from_numpy(np.asarray(ImageOps.pad(image, (bw, bh), color=(127, 127, 127)), dtype=np.float32)).permute(2, 0, 1) / 255
x = ((x - 0.5) / 0.5).to(torch.bfloat16).float()
patches = x.reshape(3, rows, P, columns, P).permute(1, 3, 0, 2, 4).reshape(rows * columns, 3, P, P)
with torch.inference_mode():
    merged = aligner(vit(patches, rows, columns), rows, columns)
newline = w["v.image_newline"].unsqueeze(0)
span = [w["v.token_embd.img_start"].unsqueeze(0)]
for row in range(gh):
    span += [merged[row * gw:(row + 1) * gw], newline]
span = torch.cat(span + [w["v.token_embd.img_end"].unsqueeze(0)])
assert span.shape[0] == gh * (gw + 1) + 2
Path(out).mkdir(parents=True, exist_ok=True)
patches.contiguous().numpy().astype("<f4").tofile(Path(out) / "patches.f32")
span.contiguous().numpy().astype("<f4").tofile(Path(out) / "span.f32")
(Path(out) / "reference.json").write_text(json.dumps({"rows": rows, "columns": columns, "tokens": span.shape[0], "image": [image.size[0], image.size[1]]}))
print(f"{image.size[0]} x {image.size[1]} -> {rows} x {columns} patches, {span.shape[0]} tokens")
