# Written before any Stage 2 code change

Baseline: Stage 1 commit 153a3c4, code unchanged, run over V1-V4.

**Miss studied:** Q12 (person in light blue reaching toward the drinks), returned V3 at 1 s.
The drinks table is at the far left of V3. Stage 1 center-crops a 1920x1080 frame to the
middle 1080 columns (x = 420 to 1500), so the table is never encoded. The people are also small.

**Change:** encode the full-frame center crop plus overlapping square tiles that cover the whole
frame, and score each frame by its best view.

**Prediction:**
1. Q12 improves, because the table enters the index at a larger scale.
2. Q05 (event order) stays wrong, and Q13 (getting up) may stay wrong: tiles add no time information.
3. Indexing time and index size grow about in proportion to the number of views.
4. Scene-level queries (Q01, Q02) may get worse, because one tile can match by chance.

**Correction, also before any code change:** `crop_blind_spot.jpg` shows the V3 table is only
partly cut off (about x = 375 to 540, crop edge at 420), not fully outside. For Q12 the small size
of the people is probably the larger factor. The V2 hydrant (about x = 140) is fully outside.
