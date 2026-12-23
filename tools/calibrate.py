"""Re-derive the threshold from the calibration queries only.

python tools/calibrate.py --index index
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import Clip

p = argparse.ArgumentParser()
p.add_argument("--index", required=True)
a = p.parse_args()
cal = json.loads((Path(__file__).parent / "calibration_queries.json").read_text())
meta = json.loads((Path(a.index) / "meta.json").read_text())
emb = np.load(Path(a.index) / "index.npz")["emb"]
text = Clip(meta["model"], meta["resize"]).texts([c["text"] for c in cal])
x = np.array([(emb @ t).max() for t in text])
y = np.array([c["present"] for c in cal])
present = np.sort(x[y])
cut = (present[0] + present[1]) / 2  # lose exactly one present query
print(f"threshold {cut:.4f}: keeps {(x[y] >= cut).sum()}/{y.sum()} present, "
      f"rejects {(x[~y] < cut).sum()}/{(~y).sum()} absent")
