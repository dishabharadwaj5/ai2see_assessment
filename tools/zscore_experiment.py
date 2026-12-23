"""Rejected alternative: NOT_FOUND unless the best ViT-B-32 frame stands out (z-score >= 1.7955).

python tools/zscore_experiment.py --videos videos --answers baseline.json --queries queries.json --out z.json
Takes the Stage 2 (always FOUND) answers and applies the z-score rule to them.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import Clip, sample_frames

p = argparse.ArgumentParser()
for name in ("videos", "answers", "queries", "out"):
    p.add_argument("--" + name, required=True)
a = p.parse_args()
clip = Clip("ViT-B-32-quickgelu")
emb = np.concatenate([clip.images([im])
                      for v in sorted(Path(a.videos).glob("*.mp4")) for _, im in sample_frames(v, 1.0)])
text = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))}
out = []
for r in json.loads(Path(a.answers).read_text()):
    s = emb @ clip.texts([text[r["id"]]])[0]
    z = (s.max() - s.mean()) / s.std()
    out.append(r if z >= 1.7955 else {"id": r["id"], "status": "NOT_FOUND"})
Path(a.out).write_text(json.dumps(out, indent=2))
