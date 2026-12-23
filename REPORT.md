# Stage 4 report

## Setup
CPU only, 1 core, Intel Xeon 2.10 GHz (has native bfloat16), 3 GB RAM. Videos V1-V4, 1 frame/s,
ViT-B-16, center crop, all 24 public queries. PyTorch **2.15.0** (conda-forge CPU build);
`requirements.txt` pins 2.16.0, which was not the version measured.

## Bottleneck: indexing
Image encoding, one frame at a time in fp32, was the largest cost. The change: encode 16 frames per
batch, in bfloat16 when the CPU supports it natively (otherwise fp32). Text encoding is unchanged.

Baseline = `index --batch-size 1 --precision fp32`. Final = defaults. Same code, device and inputs.

| | Baseline | Final |
|---|---|---|
| Indexed frames | 240 | 240 |
| Index build, excluding model load (2 runs) | 92.5 s, 92.7 s | 39.0 s, 41.3 s |
| Model load | 1.8-1.9 s | 1.9 s |
| `index.npz` | 496,112 bytes | 496,112 bytes |
| Cold start (new process, 1 query, median of 3) | 5.03 s | 5.11 s |
| Warm query median (72 samples) | 68.8 ms | 68.4 ms |
| Warm query p95 (72 samples) | 139.2 ms | 138.9 ms |

Indexing is about 2.3x faster. Search speed did not change, as expected.
Each change alone (one run each): batching 86.1 s, bfloat16 55.2 s.

Warm timings: one warm-up pass, then 3 timed passes. Only the model and frame embeddings stay
in memory; query embeddings are not cached. Before/after queries encode two texts, which is why
p95 is about twice the median. No separate verification model is used. No GPU.

**Trade-off:** bfloat16 is less precise. Cosine similarity between old and new frame embeddings is
at least 0.9998. Correct count is 13/24 for both, but some returned times differ
(Q02: 18 s to 19 s, still correct; Q23: V1 52 s in both runs, 51 s with the Stage 3 code).
On a CPU without native bfloat16, expect only the small batching gain.

## Before/after queries
The wording is split into a target and an anchor event ("before the cyclist appears"). Anchor
frames are those in the top quarter of a video's anchor scores (level fixed in advance, not tuned).
The best target frame before the first, or after the last or first, such frame is returned.

**It did not improve results:** 13/24 with and without it (`--no-temporal`). Only one returned
answer changed (Q24), from one wrong frame to another. New queries Q21-Q24: 1/4 correct, and the
correct one (Q21) has no before/after wording.

## Failure 1: Q23 (upright again, bag on shoulder)
Expected V4 45-59 s. Returned V1 52 s. The anchor "bending down over a black bag" happens at about
V4 26-35 s, but its V4 scores stay in the top quarter from 17 s to 55 s. "After the last active
frame" therefore leaves almost none of the correct window, and another video wins. Single-frame
CLIP scores do not mark when an action ends.

## Failure 2: Q24 (walking left after light blue arrives)
Expected V3 46-57 s. Returned V4 13 s. The light-blue person is very small in the gym view. The
anchor's best score in V3 is 0.073, lower than in V4 (0.127), so the wrong video is chosen.

## Other limits
- All 13 queries answered correctly by Stage 3 code are still correct. Q22 returns V2 16 s; the
  bus is in front of the lift at 18-23 s.
- Rejection is unchanged from Stage 3 and still almost never fires.
- Labels for Q21-Q24 (`tools/eval_labels.json`) were made by eye from frames before the
  before/after code was written. They are one labeller's judgement (the AI assistant's).

## AI suggestion that changed
The assistant first proposed batching alone as the speed fix. Profiling showed batching gave only
a small gain (0.31 s to 0.27 s per frame) while bfloat16 with batching gave a large one, so the
change was extended to bfloat16, with an fp32 fallback and an embedding similarity check.

## Reproduce
    python main.py index --videos <folder> --out index
    python main.py search --index index --queries queries.json --out answers.json
    python tools/benchmark.py --index index
    python -m pytest tests
