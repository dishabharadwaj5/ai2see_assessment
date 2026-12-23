import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rejection import THRESHOLD, answer


def test_below_threshold_returns_only_id_and_status():
    assert answer("q", "V1", 2.0, THRESHOLD - 0.01) == {"id": "q", "status": "NOT_FOUND"}


def test_match_keeps_the_found_format():
    got = answer("q", "V1", 2.0, 0.25)
    assert got == {"id": "q", "status": "FOUND", "video_id": "V1", "time_s": 2.0, "score": 0.25}


def test_rejection_can_be_disabled():
    assert answer("q", "V1", 2.0, -0.2, threshold=-1)["status"] == "FOUND"
