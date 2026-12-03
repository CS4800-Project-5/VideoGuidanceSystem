"""Tests for duplicate-box removal and the identity layer. No camera, ROS, GPU or model download.

    ~/yolo_ros2_env/bin/python -m pytest tests        # or: python tests/test_perception.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), ".."))

from geometry import suppress_duplicates  # noqa: E402
from identity import IdentityManager, TrackInput  # noqa: E402
from reidentifier import AppearanceExtractor, ReIdentifier  # noqa: E402


# ---------------------------------------------------------------- duplicate boxes
def test_upper_body_box_on_same_person_is_removed():
    boxes = [(100, 100, 160, 300), (102, 100, 158, 190)]      # full body + upper body
    keep = suppress_duplicates(boxes, [0.9, 0.5])
    assert list(keep) == [0]


def test_person_behind_someone_is_kept_with_depth():
    boxes = [(100, 100, 200, 400), (130, 120, 170, 230)]      # far person inside a near person's box
    assert len(suppress_duplicates(boxes, [0.9, 0.6], depths=[2.0, 6.0])) == 2
    assert len(suppress_duplicates(boxes, [0.9, 0.6], depths=[2.0, 2.1])) == 1


def test_people_side_by_side_are_kept():
    boxes = [(100, 100, 160, 300), (150, 100, 210, 300)]
    assert len(suppress_duplicates(boxes, [0.9, 0.8])) == 2


def test_bigger_box_wins_when_nearly_as_confident():
    boxes = [(102, 100, 158, 190), (100, 100, 160, 300)]      # upper body slightly more confident
    assert list(suppress_duplicates(boxes, [0.80, 0.75])) == [1]


# ---------------------------------------------------------------- identity
class Cosine(AppearanceExtractor):
    default_threshold = 0.65
    cosine = True

    def extract(self, crop):
        return None

    def similarity(self, a, b):
        return float(np.dot(a, b))


rng = np.random.default_rng(0)
LOOKS = {name: v / np.linalg.norm(v) for name, v in ((n, rng.standard_normal(64)) for n in "ABCD")}


def look(name, noise=0.15):
    v = LOOKS[name] + rng.standard_normal(64) * noise / 8
    return (v / np.linalg.norm(v)).astype(np.float32)


def manager(**kw):
    return IdentityManager(reid=ReIdentifier(Cosine()), min_hits=3, stale_timeout=1.0, sample_every=1, **kw)


def run(m, frames, start=0.0, fps=10.0):
    """frames: list of lists of (tracker_id, person_look, box). Returns ({tracker_id: person_id}, events)."""
    ids, events = {}, []
    for k, tracks in enumerate(frames):
        stamp = start + k / fps
        people, _, ev = m.update([TrackInput(t, b, 0.9, look(p), None) for t, p, b in tracks], stamp)
        events += ev
        for person in people:
            ids[person.tracker_id] = person.person_id
    return ids, events


def test_returning_person_gets_old_id():
    m = manager()
    ids, _ = run(m, [[(1, "A", (0, 0, 50, 150)), (2, "B", (200, 0, 250, 150))]] * 20)
    a, b = ids[1], ids[2]
    run(m, [[(2, "B", (200, 0, 250, 150))]] * 50, start=2.0)          # A gone for 5 s
    ids, events = run(m, [[(2, "B", (200, 0, 250, 150)), (7, "A", (400, 0, 450, 150))]] * 20, start=7.0)
    assert ids[7] == a and ids[2] == b
    assert any(e.kind == "entered" and e.person_id == a and e.how == "reidentified" for e in events)


def test_new_person_gets_new_id():
    m = manager()
    run(m, [[(1, "A", (0, 0, 50, 150))]] * 20)
    ids, _ = run(m, [[(5, "C", (300, 0, 350, 150))]] * 20, start=5.0)
    assert ids[5] == 2


def test_two_people_in_view_never_share_an_id():
    m = manager()
    run(m, [[(1, "A", (0, 0, 50, 150))]] * 20)
    # A is still in view; a second track that also looks like A must not get A's ID.
    ids, _ = run(m, [[(1, "A", (0, 0, 50, 150)), (9, "A", (300, 0, 350, 150))]] * 20, start=2.0)
    assert ids[1] != ids[9]


def test_duplicate_track_on_a_person_gets_no_id():
    m = manager()
    run(m, [[(1, "A", (0, 0, 100, 300))]] * 10)
    ids, _ = run(m, [[(1, "A", (0, 0, 100, 300)), (4, "B", (5, 5, 95, 150))]] * 20, start=1.0)
    assert 4 not in ids


def test_nearby_fallback_without_reid():
    m = IdentityManager(reid=None, min_hits=3, stale_timeout=3.0)
    ids, _ = run(m, [[(1, "A", (100, 0, 150, 150))]] * 10)
    # The tracker lost them for 0.5 s; they come back as a new track at the same place.
    run(m, [[]] * 5, start=1.0)
    ids2, _ = run(m, [[(8, "A", (104, 0, 154, 150))]] * 5, start=1.5)
    assert ids2[8] == ids[1]


def test_late_correction_merges_a_wrong_new_id():
    m = manager()
    ids, _ = run(m, [[(1, "A", (0, 0, 50, 150))]] * 20)
    a = ids[1]
    run(m, [[]] * 20, start=2.0)
    # A returns, but the first samples are unrecognizable (blurred / half hidden): a new ID first...
    m.update([TrackInput(3, (0, 0, 50, 150), 0.9, look("D", 0), None)], 4.0)
    m.update([TrackInput(3, (0, 0, 50, 150), 0.9, look("D", 0), None)], 4.1)
    m.update([TrackInput(3, (0, 0, 50, 150), 0.9, look("D", 0), None)], 4.2)
    for k in range(8):
        m.update([TrackInput(3, (0, 0, 50, 150), 0.9, look("D", 0), None)], 4.3 + k / 10)
    first = m.tracks[3].person_id
    assert first != a
    # ...then clear views of A: the new ID is merged back into A's.
    _, events = run(m, [[(3, "A", (0, 0, 50, 150))]] * 30, start=5.2)
    assert m.tracks[3].person_id == a
    assert any(e.kind == "left" and e.person_id == first and "same person" in e.reason for e in events)


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except AssertionError:
                failed += 1
                print(f"FAIL  {name}")
    sys.exit(1 if failed else 0)
