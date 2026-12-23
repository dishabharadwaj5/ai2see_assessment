"""python tools/contact_sheet.py --videos videos --queries queries.json --answers answers.json --out results/contact_sheet.jpg"""
import argparse, json, sys, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import frame_at

p = argparse.ArgumentParser()
for name in ("videos", "queries", "answers", "out"):
    p.add_argument("--" + name, required=True)
a = p.parse_args()
text = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text(encoding="utf-8-sig"))}
answers = json.loads(Path(a.answers).read_text())
W, H, C = 640, 360, 70
sheet = Image.new("RGB", (W * 2, (H + C) * ((len(answers) + 1) // 2)), "white")
draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(size=18)
for n, r in enumerate(answers):
    x, y = (n % 2) * W, (n // 2) * (H + C)
    if r["status"] == "NOT_FOUND":
        draw.text((x + 8, y + 4), f"{r['id']}  NOT_FOUND", fill="red", font=font)
        draw.multiline_text((x + 8, y + 26), textwrap.fill(text[r["id"]], 68), fill="black", font=font)
        continue
    video = next(v for v in Path(a.videos).iterdir() if v.stem == r["video_id"])
    sheet.paste(frame_at(video, r["time_s"]).resize((W, H)), (x, y + C))
    head = f"{r['id']}  {r['video_id']} @ {r['time_s']:.2f}s  cosine={r['score']:.3f}"
    draw.text((x + 8, y + 4), head, fill="black", font=font)
    draw.multiline_text((x + 8, y + 26), textwrap.fill(text[r["id"]], 68), fill="black", font=font)
sheet.save(a.out, quality=85)
