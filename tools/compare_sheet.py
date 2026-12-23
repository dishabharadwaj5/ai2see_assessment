"""Top-1 frame per query, before (left) and after (right).

python tools/compare_sheet.py --videos videos --queries queries.json --before a.json --after b.json --out sheet.jpg
"""
import argparse, json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import frame_at

p = argparse.ArgumentParser()
for name in ("videos", "queries", "before", "after", "out"):
    p.add_argument("--" + name, required=True)
a = p.parse_args()
queries = json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))
labels = json.loads((Path(__file__).parent / "eval_labels.json").read_text())
runs = [{r["id"]: r for r in json.loads(Path(f).read_text())} for f in (a.before, a.after)]
W, H, C = 640, 360, 50
sheet = Image.new("RGB", (W * 2 + 10, (H + C) * len(queries)), "white")
draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=16)
for n, q in enumerate(queries):
    y = n * (H + C)
    draw.text((8, y + 4), f"{q['id']}  {q['text']}", fill="black", font=font)
    g = labels[q["id"]]
    for side, run in enumerate(runs):
        r, x = run[q["id"]], side * (W + 10)
        if r["status"] == "NOT_FOUND":
            draw.text((x + 8, y + 26), f"{('before', 'after')[side]}: NOT_FOUND", fill="black", font=font)
            continue
        ok = g is not None and r["video_id"] == g["video_id"] and any(s <= r["time_s"] <= e for s, e in g["windows"])
        video = next(v for v in Path(a.videos).iterdir() if v.stem == r["video_id"])
        sheet.paste(frame_at(video, r["time_s"]).resize((W, H)), (x, y + C))
        draw.text((x + 8, y + 26), f"{('before', 'after')[side]}: {r['video_id']} @ {r['time_s']:.0f}s  "
                  f"cosine={r['score']:.3f}  {'correct' if ok else 'MISS'}", fill="green" if ok else "red", font=font)
sheet.save(a.out, quality=80)
