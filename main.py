#!/usr/bin/env python3
"""Semantic video retrieval: index once, search many times."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

import temporal
from rejection import THRESHOLD, answer
from retrieval import MODELS, Clip, frame_views, sample_frames

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def build_index(args):
    videos = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if not videos:
        sys.exit(f"no video files in {args.videos}")
    t0 = time.perf_counter()
    clip = Clip(args.model, args.resize, args.precision)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    embeddings, ids, times, pending = [], [], [], []
    n_views = None

    def flush():
        if pending:
            embeddings.extend(clip.images(pending).reshape(-1, n_views, 512))
            pending.clear()

    for video in videos:
        for t, image in sample_frames(video, args.fps):
            views = frame_views(image, args.tiles)
            if n_views is None:
                n_views = len(views)
            elif len(views) != n_views:
                sys.exit(f"{video.name}: with --tiles all videos need a similar aspect ratio")
            pending.extend(views)
            ids.append(video.stem)
            times.append(t)
            if len(pending) >= args.batch_size:
                flush()
    flush()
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
        "precision": clip.precision,
        "batch_size": args.batch_size,
        "processor": platform.processor() or platform.machine(),
        "videos": len(videos),
        "frames": len(times),
        "model_load_s": round(load_s, 2),
        "indexing_s": round(index_s, 2),
        "index_bytes": (out / "index.npz").stat().st_size,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


class Searcher:
    """Loads the model and index once; answers one query at a time."""

    def __init__(self, index_dir, threshold=THRESHOLD, use_temporal=True):
        index = Path(index_dir)
        meta = json.loads((index / "meta.json").read_text())
        data = np.load(index / "index.npz")
        self.emb, self.ids, self.times = data["emb"], data["video_id"], data["time_s"]
        self.clip = Clip(meta["model"], meta["resize"])
        self.threshold, self.use_temporal = threshold, use_temporal

    def scores(self, text):
        return (self.emb @ self.clip.texts([text])[0]).max(axis=1)  # best view per frame

    def query(self, query_id, text):
        target, anchor, relation, edge = temporal.parse(text) if self.use_temporal else (text, None, None, None)
        best = None
        if anchor:
            scores = self.scores(target)
            best = temporal.select(scores, self.scores(anchor), self.ids, self.times, relation, edge)
        if best is None:  # ordinary query, or no frame satisfies the order
            scores = self.scores(text)
            best = int(np.argmax(scores))
        return answer(query_id, str(self.ids[best]), float(self.times[best]),
                      float(scores[best]), self.threshold)


def search(args):
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    searcher = Searcher(args.index, args.threshold, not args.no_temporal)
    searcher.clip.texts(["warm up"])
    answers, latencies = [], []
    for q in queries:
        t0 = time.perf_counter()
        answers.append(searcher.query(q["id"], q["text"]))
        latencies.append(time.perf_counter() - t0)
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
    i.add_argument("--batch-size", type=int, default=16)
    i.add_argument("--precision", default="auto", choices=["auto", "fp32", "bf16"])
    i.set_defaults(func=build_index)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--threshold", type=float, default=THRESHOLD,
                   help="NOT_FOUND below this cosine similarity; -1 disables rejection")
    s.add_argument("--no-temporal", action="store_true", help="ignore before/after wording")
    s.set_defaults(func=search)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
