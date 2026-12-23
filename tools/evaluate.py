"""Rank of the first correct frame per query, against hand labels (evaluation only).

python tools/evaluate.py --index index --queries queries.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import Clip

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
p.add_argument("--queries", required=True)
a = p.parse_args()
meta = json.loads((Path(a.index) / "meta.json").read_text())
data = np.load(Path(a.index) / "index.npz")
emb = data["emb"] if data["emb"].ndim == 3 else data["emb"][:, None]
ids, times = data["video_id"], data["time_s"]
labels = json.loads((Path(__file__).parent / "eval_labels.json").read_text())
queries = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))
clip = Clip(meta["model"], meta["resize"])


def rank(text, g):
    order = np.argsort(-(emb @ clip.texts([text])[0]).max(axis=1))
    for r, i in enumerate(order, 1):
        if str(ids[i]) == g["video_id"] and any(s <= times[i] <= e for s, e in g["windows"]):
            return r


ranks = {q["id"]: rank(q["text"], labels[q["id"]]) for q in queries if labels[q["id"]]}  # absent queries have no rank
print(f"top1 {sum(r == 1 for r in ranks.values())}/{len(ranks)}  ranks {ranks}")
para = json.loads((Path(__file__).parent / "paraphrases.json").read_text())
hits = [rank(t, labels[q]) == 1 for q, texts in para.items() for t in texts]
print(f"paraphrases (Q01-Q05) top1 {sum(hits)}/{len(hits)}")
