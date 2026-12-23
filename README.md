# Natural-language video search

## Run
Python 3.12.

    pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python -m pytest tests

The first run downloads the CLIP weights (about 600 MB) to `~/.cache/clip_retrieval` and verifies
their SHA-256. Set `WEIGHTS_DIR` to use another folder. Put videos in `videos/` (not committed).

## Design (Stage 2)
- 1 frame per second, timestamps relative to the first frame.
- OpenCLIP **ViT-B-16**, LAION-400M (`e32`), default center-crop preprocessing.
- Each frame's score is the cosine similarity with the query (a ranking value, not a probability).
- `--tiles` (off by default) also encodes overlapping tiles and uses the best view per frame.
- Stage 3: `NOT_FOUND` if the best cosine is below 0.0866 (`rejection.py`, `--threshold`).

## Results on V1-V4, 13 queries
Hand-made time windows (`tools/eval_labels.json`, used only for evaluation).

| | Stage 1: B/32 | **Stage 2: B/16** | Tried: B/32 + tiles |
|---|---|---|---|
| Top-1 correct | 7/13 | **10/13** | 8/13 |
| Paraphrases of Q01-Q05 | 14/15 | **13/15** | 12/15 |
| Views per frame | 1 | **1** | 9 |
| Indexing time, 240 frames | 73 s | **180 s** | 323 s (two halves) |
| `index.npz` size | 0.50 MB | **0.50 MB** | 4.4 MB |
| Warm query latency, median | 114 ms | **124 ms** | not measured |

CPU only, one core. Timings are from single runs on a shared sandbox.

Reproduce: `python tools/evaluate.py --index index --queries queries.json`.
`results/stage2/before_after.jpg` compares the top frame for every query.

## The investigated miss: Q12 (reaching toward the drinks)
The prediction, written before any code change, is in `results/stage2/prediction.md`:
tiles would fix Q12, because the table is partly cut off by the center crop and the people are small.

**It was wrong.** With tiles the first correct frame for Q12 fell from rank 13 to 31. Tiles did help
Q11 (84 to 8), Q13 (65 to 15) and Q01 (5 to 1), but Q10 got worse (6 to 9). Switching to ViT-B/16
was a second change, tried after tiles. It gives Q12 rank 10, so Q12 is **still not solved**.

## Regressions and limits
- No original query lost its top-1 result, but paraphrase accuracy fell from 14/15 to 13/15.
- Q11, Q12 and Q13 are still misses.
- Q05 is now correct, but nothing models "after". Do not read this as temporal reasoning.
- Q07 (fire hydrant) counts as correct, but the hydrant is outside the center crop, so the model
  never sees it. The match comes from the rest of the parking-lot scene.
- The default still cannot see the frame edges. `tests/test_views.py` demonstrates this, and that
  `--tiles` covers them. Tiles stay off because they scored lower here.
- The model was chosen using the same 13 queries it is measured on, so expect worse on unseen data.

## Stage 3: negative queries
The stage 2 results above are unchanged. On all 20 queries:

| Rule | Correct evidence (16 present) | Absent rejected (4) | Total |
|---|---|---|---|
| Stage 2, no rejection | 12 | 0 | 12/20 |
| Z-score rule (tried) | 7 | 1 | 8/20 |
| **Raw cosine 0.0866 (kept)** | 12 | 0 | **12/20** |

**This rejection rule almost never fires.** It rejects no official absent query, and even the
unrelated "quarterly tax spreadsheet formulas" scores 0.102 and is returned as `FOUND`.
The stronger rule lost more real matches than the false ones it caught. Details, calibration set and
caveats: `results/stage3/notes.md`.

    python tools/calibrate.py --index index
    python tools/compare_rejection.py results/stage3/baseline_answers.json answers.json

## Stage 4
All 24 queries: 13 correct. Indexing 92.6 s to 40.2 s (mean of 2 runs). See `REPORT.md`.
The search output is in `answers.json`.

## Credit
See `CREDIT.txt`. Libraries: OpenCLIP, PyTorch, PyAV. Code was written with an AI assistant (Claude).
