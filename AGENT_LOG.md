# Agent log
**Instruction:** Build the Stage 1 package (index and search over two videos) supplied as a zip.

**Check run:** The agent suspected CLIP's center crop would hurt on 16:9 footage, and compared
crop with squash on two models against hand labels and paraphrased queries.

**Decision:** The suspicion was not supported (B/32 crop 15/15, squash 12/15), so crop was kept
and the lost frame edges were recorded as a risk.
