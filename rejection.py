"""Stage 3 rule: NOT_FOUND when the best ViT-B-16 cosine similarity is below THRESHOLD.

Fitted on tools/calibration_queries.json only: the cut that loses 1 of 20 present queries.
It is deliberately lenient and almost never fires (see README).
"""
THRESHOLD = 0.0866


def answer(query_id, video_id, time_s, score, threshold=THRESHOLD):
    if score < threshold:
        return {"id": query_id, "status": "NOT_FOUND"}
    return {"id": query_id, "status": "FOUND", "video_id": video_id,
            "time_s": time_s, "score": round(score, 4)}  # cosine similarity, not a probability
