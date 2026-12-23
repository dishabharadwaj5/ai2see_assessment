# Changelog

## Stage 1
- Baseline index/search, contact sheet, model comparison and Q05 probe.

## Stage 2
- Default model changed from ViT-B-32 to ViT-B-16.
- Added optional `--tiles`; index embeddings are now (frames, views, dim).
- Added edge-coverage test, evaluation and comparison scripts, baseline and after results.
- Replaced `tools/experiment.py` with `tools/evaluate.py` (its Stage 1 output stays in `results/`).
- Added `CREDIT.txt`.

## Stage 3
- `search` can return `NOT_FOUND` (raw cosine threshold, `--threshold`).
- Added calibration set, comparison scripts, rejected z-score experiment and tests.
- Labels for Q14-Q20; `null` marks an absent query.

## Stage 4
- Batched image encoding, bfloat16 on supporting CPUs (`--batch-size`, `--precision`).
- Before/after queries (`temporal.py`, `--no-temporal`).
- Added `tools/benchmark.py`, tests, 24-query answers and `REPORT.md`.
