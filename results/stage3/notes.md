# Rejection and calibration notes

**Calibration set:** `tools/calibration_queries.json`, 38 queries (20 present, 18 absent) written by
the AI assistant before their scores were computed. Q01-Q20 were not used to fit any threshold.
They are not fully independent: same four videos, and the writer had already seen Q01-Q20.

**Selection:** compared single scores and a small logistic regression with leave-one-out
(`calibration.txt`). None separated present from absent well. The best by balanced accuracy was the
ViT-B-32 peak z-score (keeps 15/20 present, rejects 8/18 absent).

**Evaluation of that rule on Q01-Q20, threshold frozen:** 8/20 correct against 12/20 before.
It lost 5 genuine matches (Q01, Q06, Q09, Q10, Q15) and rejected 1 of 4 absent queries
(`zscore_comparison.txt`).

**Final rule:** ViT-B-16 raw cosine below 0.0866, chosen from calibration as the cut that loses one
present query. This choice was made *after* seeing the z-score result on Q01-Q20, so the final
12/20 is not a clean held-out number. It rejects 1/18 calibration absent queries and 0/4 of the
official ones: in practice it does not solve negative queries. Even the unrelated text
"quarterly tax spreadsheet formulas" scores 0.102 and is returned as FOUND.

**Why no raw threshold works here:** on Q01-Q20 present queries score about 0.21-0.37 and absent
ones 0.21-0.32. "Yellow school bus" (absent) scores far above the real sign in Q15, because CLIP
matches the bus and parking lot and largely ignores the wrong colour.

**Next step (not built):** verify the top frames with an object detector or vision-language model
that can check colour and object identity.
