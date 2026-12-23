#!/usr/bin/env python3
"""Semantic video retrieval: index once, search many times."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from rejection import THRESHOLD, answer
from retrieval import MODELS, Clip, frame_views, sample_frames

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def build_index(args):
    videos = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        sys.exit(f"no video files in {args.videos}")
    t0 = time.perf_counter()
    clip = Clip(args.model, args.resize)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    embeddings, ids, times = [], [], []
    n_views = None
    for video in videos:
        for t, image in sample_frames(video, args.fps):
            views = frame_views(image, args.tiles)
            if n_views is None:
                n_views = len(views)
            elif len(views) != n_views:
                sys.exit(f"{video.name}: with --tiles all videos need a similar aspect ratio")
            embeddings.append(clip.images(views))
            ids.append(video.stem)
            times.append(t)
    if not times:
        sys.exit("no frames could be decoded")
    index_s = time.perf_counter() - t0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "index.npz", emb=np.stack(embeddings),
             video_id=np.array(ids), time_s=np.array(times))
    meta = {
        "model": args.model,
        "weights": MODELS[args.model][0],
        "weights_sha256": MODELS[args.model][1],
        "resize": args.resize,
        "sample_fps": args.fps,
        "views_per_frame": n_views,
        "device": clip.device,
        "processor": platform.processor() or platform.machine(),
        "videos": len(videos),
        "frames": len(times),
        "model_load_s": round(load_s, 2),
        "indexing_s": round(index_s, 2),
        "index_bytes": (out / "index.npz").stat().st_size,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


def search(args):
    index = Path(args.index)
    meta = json.loads((index / "meta.json").read_text())
    data = np.load(index / "index.npz")
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    clip = Clip(meta["model"], meta["resize"])
    clip.texts(["warm up"])
    emb = data["emb"]  # (frames, views, dim); load once, outside the timed loop

    answers, latencies = [], []
    for q in queries:
        t0 = time.perf_counter()
        scores = (emb @ clip.texts([q["text"]])[0]).max(axis=1)  # best view per frame
        best = int(np.argmax(scores))
        latencies.append(time.perf_counter() - t0)
        answers.append(answer(q["id"], str(data["video_id"][best]), float(data["time_s"][best]),
                              float(scores[best]), args.threshold))
    Path(args.out).write_text(json.dumps(answers, indent=2))
    if latencies:
        print(f"{len(latencies)} queries, warm latency median "
              f"{1000 * np.median(latencies):.1f} ms, max {1000 * max(latencies):.1f} ms",
              file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    i = sub.add_parser("index")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--fps", type=float, default=1.0)
    i.add_argument("--model", default="ViT-B-16", choices=list(MODELS))
    i.add_argument("--resize", default="crop", choices=["squash", "crop"])
    i.add_argument("--tiles", action="store_true", help="also encode overlapping tiles")
    i.set_defaults(func=build_index)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--threshold", type=float, default=THRESHOLD,
                   help="NOT_FOUND below this cosine similarity; -1 disables rejection")
    s.set_defaults(func=search)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
