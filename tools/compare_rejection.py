"""Before/after table for rejection, against hand labels (null label = absent).

python tools/compare_rejection.py before.json after.json
"""
import json, sys
from pathlib import Path

labels = json.loads((Path(__file__).parent / "eval_labels.json").read_text())


def right(a):
    g = labels[a["id"]]
    if g is None:
        return a["status"] == "NOT_FOUND"
    return (a["status"] == "FOUND" and a["video_id"] == g["video_id"]
            and any(s <= a["time_s"] <= e for s, e in g["windows"]))


before, after = ({a["id"]: a for a in json.loads(Path(f).read_text())} for f in sys.argv[1:3])
print("id   truth    before  after")
for q in before:
    print(f"{q}  {'absent ' if labels[q] is None else 'present'}  {'ok  ' if right(before[q]) else 'MISS'}    "
          f"{'ok' if right(after[q]) else 'MISS'} ({after[q]['status']})")
present = [q for q in before if labels[q] is not None]
absent = [q for q in before if labels[q] is None]
for name, run in (("before", before), ("after", after)):
    print(f"{name}: correct evidence {sum(right(run[q]) for q in present)}/{len(present)}, "
          f"absent rejected {sum(right(run[q]) for q in absent)}/{len(absent)}, "
          f"total {sum(map(right, run.values()))}/{len(run)}")
print("genuine matches lost:", [q for q in present if right(before[q]) and after[q]["status"] == "NOT_FOUND"])
print("present but rejected:", [q for q in present if after[q]["status"] == "NOT_FOUND"])
