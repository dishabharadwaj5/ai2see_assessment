# Agent log
**Instruction:** Build the Stage 1 package (index and search over two videos) supplied as a zip.

**Check run:** The agent suspected CLIP's center crop would hurt on 16:9 footage, and compared
crop with squash on two models against hand labels and paraphrased queries.

**Decision:** The suspicion was not supported (B/32 crop 15/15, squash 12/15), so crop was kept
and the lost frame edges were recorded as a risk.

## Stage 2
**Instruction:** Run the frozen baseline on the new queries, investigate one miss, predict, then improve.

**Check run:** The agent first stated that the V3 drinks table was outside the center crop. An image
of the cropped frame showed it was only partly cut off. It then tested tiles against the prediction.

**Decision:** Corrected the claim before changing code. Tiles did not fix Q12, so the result is
reported as negative and ViT-B/16 without tiles became the default.

## Stage 3
**Instruction:** Add rejection for queries with no evidence; select it on separate calibration data.

**Check run:** Ran the frozen z-score rule once on Q01-Q20: 8/20 against 12/20 without rejection.
A unit test also showed that identical scores do not give a spread of exactly zero in floating point.

**Decision:** Did not ship the z-score rule. Kept a lenient raw-cosine cut and reported that it
rejects none of the four official absent queries.

## Stage 4
**Instruction:** Add event-order handling, improve one bottleneck and measure it against a baseline.

**Check run:** Profiled indexing before changing it; compared embeddings, answers and timings;
ran search with and without the before/after step.

**Decision:** Changed the proposed fix from batching alone to batching plus bfloat16. Kept the
before/after step but reported that it did not raise the score, and did not tune it on Q22-Q24.
