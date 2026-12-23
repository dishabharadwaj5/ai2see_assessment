"""Frame sampling and CLIP encoding shared by main.py and tools/."""
import hashlib
import math
import os
import urllib.request
from pathlib import Path

import av
import numpy as np
import open_clip
import torch
from PIL import Image

_BASE = "https://github.com/mlfoundations/open_clip/releases/download/v0.2-weights/"
MODELS = {
    "ViT-B-32-quickgelu": (
        "vit_b_32-quickgelu-laion400m_e32-46683a32.pt",
        "46683a32721d5c68911153698992361285d20ca690bb4f317c11e45c03d798fa",
    ),
    "ViT-B-16": (
        "vit_b_16-laion400m_e32-55e67d44.pt",
        "55e67d44b44d9e39aaf299a5c616aaf10a655879d6bd5854027b4a254aa2e7d5",
    ),
}


def fetch_weights(model_name):
    filename, sha = MODELS[model_name]
    cache = Path(os.environ.get("WEIGHTS_DIR", Path.home() / ".cache" / "clip_retrieval"))
    path = cache / filename
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"downloading {filename} ...", flush=True)
        urllib.request.urlretrieve(_BASE + filename, tmp)
        tmp.rename(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise RuntimeError(f"checksum mismatch for {path}; delete it and retry")
    return path


def bf16_supported():
    """True if this CPU has native bfloat16 maths; emulated bfloat16 would be slower."""
    check = getattr(torch.cpu, "_is_avx512_bf16_supported", None)
    return bool(check and check())


class Clip:
    def __init__(self, model_name, resize="crop", precision="fp32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=str(fetch_weights(model_name)),
            device=self.device,
            # "crop" = CLIP default center crop; "squash" keeps the whole frame but distorts it.
            image_resize_mode="squash" if resize == "squash" else "shortest",
            weights_only=False,  # safe here: the file is checksum-verified above
        )
        self.model = model.eval()
        if precision == "auto":
            precision = "bf16" if self.device == "cpu" and bf16_supported() else "fp32"
        self.precision = precision  # image encoding only; text stays fp32
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.inference_mode()
    def images(self, pil_images):
        x = torch.stack([self.preprocess(i) for i in pil_images]).to(self.device)
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.precision == "bf16"):
            f = self.model.encode_image(x)
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def texts(self, strings):
        f = self.model.encode_text(self.tokenizer(strings).to(self.device))
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy().astype(np.float32)


def tile_boxes(width, height):
    """Overlapping square tiles (side 0.6 x short edge) covering the whole frame."""
    side = int(min(width, height) * 0.6)
    cols = math.ceil(width / side) + (1 if width > side else 0)
    rows = math.ceil(height / side)
    return [(round(x), round(y), round(x) + side, round(y) + side)
            for y in np.linspace(0, height - side, rows)
            for x in np.linspace(0, width - side, cols)]


def frame_views(image, tiles):
    """The images encoded for one frame: the frame itself, then optional tiles."""
    if not tiles:
        return [image]
    return [image] + [image.crop(box) for box in tile_boxes(*image.size)]


def sample_frames(path, fps):
    """Yield (time_s, PIL image): the first frame at or after each 1/fps tick.

    time_s is the frame's own presentation timestamp minus the stream start,
    so it stays correct for variable-frame-rate files.
    """
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        start = None
        next_tick = 0.0
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            if start is None:
                start = frame.time
            t = frame.time - start
            if t + 1e-6 >= next_tick:
                yield round(t, 3), frame.to_image()
                while next_tick <= t + 1e-6:
                    next_tick += 1.0 / fps


def frame_at(path, time_s):
    """Return the decoded frame closest to time_s."""
    best, best_gap, start = None, float("inf"), None
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.time is None:
                continue
            if start is None:
                start = frame.time
            gap = abs(frame.time - start - time_s)
            if gap < best_gap:
                best, best_gap = frame, gap
            elif frame.time - start > time_s:
                break
    return best.to_image()
