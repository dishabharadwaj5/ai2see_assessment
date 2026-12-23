# Natural-language video search (Stage 1 baseline)

## Run
Python 3.12.

    pip install -r requirements.txt
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

The first run downloads the CLIP weights (about 605 MB) to `~/.cache/clip_retrieval`
and verifies their SHA-256. Set `WEIGHTS_DIR` to use another folder. Put videos in `videos/` (not committed).

## Design
- **Sampling:** 1 frame per second, using each frame's presentation timestamp relative to the
  first frame. Events in the sample clips last several seconds; 120 frames keep CPU indexing short.
  Events shorter than 1 s can be missed.
- **Model:** OpenCLIP `ViT-B-32-quickgelu`, LAION-400M (`e32`), default center-crop preprocessing.
- **Search:** cosine similarity between the query and every frame; the best frame wins.
  `score` is that cosine similarity, a ranking value and not a probability.
- **Stage 1 limit:** `status` is always `FOUND`.

## Measurements (CPU only, 1 core, Intel Xeon 2.10 GHz)
| Item | Value |
|---|---|
| Weights | vit_b_32-quickgelu-laion400m_e32-46683a32.pt |
| Frames processed | 120 (2 videos) |
| Indexing time (excluding model load, 2.4 s) | 28.8 s |
| Index size (`index.npz`) | 248,432 bytes |
| Warm query latency, 5 queries (text encoding + search) | median 72 ms, max 90 ms |

## Experiment
`python tools/experiment.py --videos videos --queries queries.json`; output in `results/experiment.txt`.

| Model / resize | Original queries, top-1 | Paraphrases, top-1 |
|---|---|---|
| B/32 crop (chosen) | 4/5 | 15/15 |
| B/32 squash | 4/5 | 12/15 |
| B/16 crop | 5/5 | 13/15 |
| B/16 squash | 3/5 | 10/15 |

B/32 crop was most stable on paraphrases and encoded frames about 3x faster than B/16.
Caveats: labels are hand-made (`tools/eval_labels.json`, used only for evaluation); the sample is
tiny; and the model was chosen on the same videos it is measured on. These numbers do not show
how it will do on unseen videos.

## Weak result: Q05
`results/contact_sheet.jpg` shows Q05 returning the bus (V2 at 19 s), the opposite of "after the bus
and bicycle are gone". **Hypothesis:** a single-frame embedding cannot apply "after ... gone", and the
words "bus" and "bicycle" pull the match towards frames containing them.
**Test** (`results/q05_probe.txt`): with the full query the first correct frame is rank 8; with the
clause removed it is rank 1. This is one example, so it supports the hypothesis without proving it.
The planned fix is to split out the temporal condition and filter by time.

## Known risk
Center crop discards about 22% of a 16:9 frame on each side, so objects only near the left or right
edge are invisible to this index. To test next: add overlapping tiles and measure on edge and small objects.

## Data credit
MEVA (Kitware Inc. and IARPA), CC BY 4.0, https://mevadata.org/. Excerpts prepared by AI2SEE.
Libraries: OpenCLIP, PyTorch, PyAV. Code was written with an AI assistant (Claude).
