"""Before/after queries: find the anchor event, then search the target on one side of it.

Works from the wording only. A frame is "active" for the anchor when its score is in the top
quarter of that video's range (ANCHOR_LEVEL, fixed in advance and not tuned).
"""
import re

import numpy as np

ANCHOR_LEVEL = 0.75
_GONE = re.compile(r"\s+(?:is|are|has|have)\s+(?:gone|left|disappeared)$", re.I)
_EVENT_VERB = re.compile(r"\s+(?:appears?|(?:has|have)\s+(?:arrived|appeared)(?:\s+there)?|arrives?)$", re.I)


def parse(text):
    """Return (target, anchor, relation, edge). anchor is None for ordinary queries.

    edge is "first" (relative to when the anchor starts) or "last" (to when it ends).
    """
    s = text.strip().rstrip(".?!")
    lead = re.match(r"^(after|before)\s+(.+?),\s*(.+)$", s, re.I)
    if lead:
        relation, anchor, target = lead.groups()
    else:
        parts = re.split(r",?\s+\b(after|before)\b\s+", s, maxsplit=1, flags=re.I)
        if len(parts) != 3:
            return s, None, None, None
        target, relation, anchor = parts
    relation = relation.lower()
    edge = "last" if relation == "after" else "first"
    if _GONE.search(anchor):
        anchor = _GONE.sub("", anchor)
    elif _EVENT_VERB.search(anchor):
        anchor, edge = _EVENT_VERB.sub("", anchor), "first"
    return target, anchor, relation, edge


def select(target_scores, anchor_scores, video_ids, times, relation, edge):
    """Index of the best target frame on the right side of the anchor, or None."""
    best, best_value = None, -np.inf
    for video in np.unique(video_ids):
        idx = np.flatnonzero(video_ids == video)
        a = anchor_scores[idx]
        active = idx[a >= a.min() + ANCHOR_LEVEL * (a.max() - a.min())]
        cut = times[active].min() if edge == "first" else times[active].max()
        ok = idx[times[idx] > cut] if relation == "after" else idx[times[idx] < cut]
        if len(ok) == 0:
            continue
        i = ok[np.argmax(target_scores[ok])]
        value = target_scores[i] + a.max()  # both events must be likely in this video
        if value > best_value:
            best, best_value = int(i), value
    return best
