"""Identity layer: turns the tracker's short-lived track IDs into stable person IDs (1, 2, 3, ...).

The tracker (tracking.py) follows a person from frame to frame. Every time it loses someone (they
leave the view, are hidden for too long, the drone turns away, YOLO misses them for a few frames at
a low frame rate) it starts a NEW track when they come back. This module decides which person each
new track is, using several pieces of evidence, strongest first:

1. Appearance (re-identification). Each person's appearance is remembered (reidentifier.py, OSNet
   fingerprints) with no time limit. A new track that looks like a remembered person who is NOT in
   view right now gets that person's ID back. Two people in view never share an ID.
2. Where they were last seen. A track that appears right where someone was lost a moment ago
   (within `nearby_seconds`, at the predicted position and the same distance) is that person,
   unless their appearance clearly says otherwise. Covers short misses even without re-ID.
3. Late correction. A decision has to be made quickly, from the first few frames of a person,
   which may be blurry or half hidden. For a few seconds after someone gets a NEW ID, their
   appearance keeps being compared with the people who are not in view; if it now clearly matches
   one of them, the new ID is merged back into the old one ("ID 7 is ID 3 after all").
4. Drift guard. If the tracker swaps two people (it follows the wrong person after a crossing),
   that person's samples suddenly stop looking like them. Such samples are not added to their
   appearance memory (which would otherwise get polluted and cause wrong matches later), and if it
   keeps happening and someone else matches clearly, the ID is corrected.

It also never gives an ID to a track that sits on top of a person who already has one (a second
box on the same person that slipped through duplicate suppression).
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from geometry import iou_matrix, ios_matrix, max_overlap, same_distance
from reidentifier import mean_feature


@dataclass
class TrackInput:
    """One tracker output for this frame."""
    tracker_id: int
    box: tuple                # x1, y1, x2, y2 in pixels
    confidence: float
    feature: object = None    # appearance feature (np.ndarray) or None
    distance: float = None    # meters, or None
    label: str = "person"     # class name; re-identification is for people only
    world: tuple = None       # position in a fixed world frame (m), for re-ID's position check


@dataclass
class Event:
    kind: str                 # "entered" | "left"
    person_id: int
    stamp: float
    how: str = ""             # entered: new | reidentified | nearby | late | tracker
    score: float = None       # appearance similarity behind the decision
    closest: int = None       # new person: the most similar remembered person
    needed: float = None      # new person: similarity that would have been needed
    reason: str = ""          # left: why
    label: str = "person"     # class name

    def describe(self):
        if self.kind == "left":
            return self.reason
        if self.how == "reidentified":
            return f"re-identified by appearance, similarity {self.score:.2f}"
        if self.how == "late":
            return f"re-identified by appearance after a closer look, similarity {self.score:.2f}"
        if self.how == "nearby":
            return "back where they were lost a moment ago"
        if self.how == "tracker":
            return "found again by the tracker"
        if self.closest is not None and self.score is not None:
            return (f"new person; most similar remembered: ID {self.closest} at {self.score:.2f}, "
                    f"needs {self.needed:.2f}")
        return "new person"

    def short(self):
        """Plain wording for the operator's event list."""
        if self.kind == "left":
            if self.reason.startswith("unseen for"):
                return "left the view"
            if self.reason.startswith("same person as"):
                return self.reason.replace("same person as", "was the same person as")
            return f"left the view ({self.reason})"
        return {"reidentified": f"recognized ({self.score:.0%} match)" if self.score is not None else "recognized",
                "late": f"recognized after a closer look ({self.score:.0%} match)" if self.score is not None else "recognized",
                "nearby": "found again where they were lost",
                "tracker": "found again by the tracker"}.get(self.how, "new person")

    def as_dict(self):
        out = {"event": self.kind, "track_id": self.person_id, "stamp": round(self.stamp, 3),
               "class": self.label}
        if self.kind == "left":
            out["reason"] = self.reason
        else:
            out["how"] = self.how
            if self.score is not None:
                out["similarity"] = round(float(self.score), 3)
        return out


@dataclass
class Person:
    """A confirmed person, as shown and published."""
    person_id: int
    tracker_id: int
    box: tuple
    confidence: float
    distance: float = None
    position: tuple = None    # x, y, z in meters in the camera's optical frame (set by the pipeline)
    badge: str = ""           # short note for the display, e.g. "re-ID 0.82"
    trail: list = field(default_factory=list)
    label: str = "person"     # class name


class _Track:
    def __init__(self, tracker_id, stamp):
        self.tracker_id = tracker_id
        self.hits = 0
        self.first_stamp = stamp
        self.last_stamp = stamp
        self.confirm_stamp = None
        self.person_id = None
        self.features = deque(maxlen=8)   # samples while waiting for an ID
        self.since_sample = 10 ** 6
        self.suspicious = []              # recent samples that did not look like their person
        self.box = None
        self.confidence = 0.0
        self.distance = None
        self.overlap = 0.0
        self.feature = None
        self.label = "person"
        self.world = None


class _PersonState:
    def __init__(self, person_id, stamp):
        self.person_id = person_id
        self.created = stamp
        self.last_seen = stamp
        self.box = None
        self.velocity = (0.0, 0.0)        # box center, pixels per second
        self.distance = None
        self.how = "new"
        self.badge = ""
        self.badge_until = 0.0
        self.last_late_check = 0.0
        self.trail = deque(maxlen=48)     # (stamp, x, y) of the feet
        self.label = "person"


class IdentityManager:
    def __init__(self, reid=None, min_hits=3, stale_timeout=3.0, sample_every=5,
                 min_samples=3, decide_wait=0.7, late_window=4.0, nearby_seconds=1.5,
                 trail_seconds=2.0, min_sample_conf=0.5):
        self.reid = reid
        # Lowest confidence at which a new appearance sample of a person is saved. Low enough that
        # views from above or behind (where YOLO is less sure) still get remembered.
        self.min_sample_conf = float(min_sample_conf)
        self.min_hits = max(1, int(min_hits))
        self.stale_timeout = float(stale_timeout)
        self.sample_every = max(1, int(sample_every))
        self.min_samples = int(min_samples)
        self.decide_wait = float(decide_wait)
        self.late_window = float(late_window)
        self.nearby_seconds = float(nearby_seconds)
        self.trail_seconds = float(trail_seconds)
        self.reset()

    # ---------------------------------------------------------------- state
    def reset(self):
        self.tracks = {}          # tracker id -> _Track
        self.people = {}          # person id -> _PersonState
        self.in_view = set()      # person ids counted as in view (entered, not left yet)
        self.next_id = 1
        self.events = []
        if self.reid is not None:
            self.reid.reset()

    @property
    def threshold(self):
        return None if self.reid is None else self.reid.threshold

    def wants_feature(self, tracker_id):
        """Should the pipeline compute an appearance feature for this track this frame?"""
        if self.reid is None:
            return False
        track = self.tracks.get(tracker_id)
        if track is not None and track.label != "person":
            return False
        if track is None or track.person_id is None:
            return True
        return track.since_sample + 1 >= self.sample_every

    def roster(self, stamp):
        """Everyone remembered, for the display's side panel: (id, in view now, seconds since seen,
        distance, how they were identified), most recently seen first."""
        rows = []
        for pid, p in self.people.items():
            visible = any(t.person_id == pid and t.last_stamp == stamp for t in self.tracks.values())
            rows.append((pid, visible, max(0.0, stamp - p.last_seen), p.distance, p.how))
        rows.sort(key=lambda r: (not r[1], r[2], r[0]))
        return rows

    # ---------------------------------------------------------------- main
    def update(self, inputs, stamp):
        """inputs: list of TrackInput for this frame. Returns (people, pending, events):
        people: list of Person with a confirmed ID; pending: boxes of tracks still being confirmed
        (box, progress 0..1); events: list of Event (entered / left)."""
        self.events = []
        boxes = [tuple(map(float, t.box)) for t in inputs]
        seen = []
        visible = set()

        # 1. Bookkeeping for every track in this frame.
        for i, inp in enumerate(inputs):
            track = self.tracks.get(inp.tracker_id)
            if track is None:
                track = self.tracks[inp.tracker_id] = _Track(inp.tracker_id, stamp)
            track.hits += 1
            track.last_stamp = stamp
            track.box = boxes[i]
            track.confidence = float(inp.confidence)
            track.distance = inp.distance
            track.feature = inp.feature if inp.label == "person" else None
            track.label = inp.label
            track.world = inp.world
            track.overlap = max_overlap(boxes[i], boxes[:i] + boxes[i + 1:])
            seen.append(track)
            if track.person_id is not None:
                visible.add(track.person_id)
        seen_ids = {t.tracker_id for t in seen}

        # A track must be seen in consecutive frames to get an ID; forget old confirmed tracks.
        for tid, track in list(self.tracks.items()):
            if tid in seen_ids:
                continue
            if track.person_id is None or stamp - track.last_stamp > 2 * self.stale_timeout + 5:
                del self.tracks[tid]

        # 2. People already identified: follow them, and keep learning what they look like.
        for track in seen:
            if track.person_id is not None:
                self._observe(track, stamp, visible)

        # 3. Tracks waiting for an ID.
        waiting = [t for t in seen if t.person_id is None]
        for track in waiting:
            if track.feature is not None and track.overlap < 0.5:
                track.features.append(track.feature)
        ready = [t for t in waiting if t.hits >= self.min_hits]
        self._identify(ready, stamp, visible)

        # 4. Late correction of recently created IDs.
        if self.reid is not None:
            self._late_correction(stamp, visible)

        # 5. People who have been out of view for stale_timeout.
        for pid in sorted(self.in_view):
            person = self.people.get(pid)
            if person is None or stamp - person.last_seen > self.stale_timeout:
                self.in_view.discard(pid)
                gone = 0.0 if person is None else stamp - person.last_seen
                self.events.append(Event("left", pid, stamp, reason=f"unseen for {gone:.1f}s",
                                         label="person" if person is None else person.label))
        if self.reid is not None:
            self.reid.expire(stamp)

        # 6. Output.
        people, pending = [], []
        for track in seen:
            if track.person_id is None:
                if not getattr(track, "duplicate", False):
                    pending.append((track.box, min(1.0, track.hits / max(1, self.min_hits + 1))))
                continue
            p = self.people[track.person_id]
            cutoff = stamp - self.trail_seconds
            people.append(Person(
                person_id=track.person_id, tracker_id=track.tracker_id, box=track.box,
                confidence=track.confidence, distance=track.distance,
                badge=p.badge if stamp < p.badge_until else "",
                trail=[(x, y) for s, x, y in p.trail if s >= cutoff], label=p.label,
            ))
        people.sort(key=lambda person: person.person_id)
        return people, pending, self.events

    def remove_all(self, stamp, reason):
        """Everyone leaves the view at once (camera stopped). Their appearance stays remembered."""
        for pid in sorted(self.in_view):
            person = self.people.get(pid)
            self.events.append(Event("left", pid, stamp, reason=reason,
                                     label="person" if person is None else person.label))
        out = list(self.events)
        self.in_view.clear()
        self.events = []
        self.tracks.clear()
        return out

    # ---------------------------------------------------------------- steps
    def _observe(self, track, stamp, visible):
        pid = track.person_id
        person = self.people[pid]
        if person.box is not None and stamp > person.last_seen:
            dt = stamp - person.last_seen
            if dt < 1.0:
                cx0, cy0 = (person.box[0] + person.box[2]) / 2, (person.box[1] + person.box[3]) / 2
                cx1, cy1 = (track.box[0] + track.box[2]) / 2, (track.box[1] + track.box[3]) / 2
                vx, vy = (cx1 - cx0) / dt, (cy1 - cy0) / dt
                person.velocity = (0.6 * person.velocity[0] + 0.4 * vx, 0.6 * person.velocity[1] + 0.4 * vy)
        person.last_seen = stamp
        person.box = track.box
        person.distance = track.distance if track.distance is not None else person.distance
        person.trail.append((stamp, (track.box[0] + track.box[2]) / 2, track.box[3]))
        if pid not in self.in_view:
            self.in_view.add(pid)
            self.events.append(Event("entered", pid, stamp, how="tracker", label=person.label))

        if self.reid is None or track.label != "person":
            return
        if track.world is not None:
            self.reid.seen(pid, stamp, track.world)
        track.since_sample += 1
        f = track.feature
        if f is None or track.since_sample < self.sample_every:
            return
        # A clear view only: confident, and not overlapping someone else, whose clothes would end
        # up in this person's appearance memory.
        if track.confidence < self.min_sample_conf or track.overlap > 0.2:
            return
        track.since_sample = 0
        if self.reid.samples(pid) >= 3:
            # Does the sample still look like this person? Average of the 3 best matches (stricter
            # than the single best used for recognizing people), so the tracker following the
            # wrong person after a crossing isn't hidden by one lucky sample.
            own = self.reid.score(f, pid, top=3)
            if own < self.reid.threshold - 0.3:
                self._suspicious_sample(track, f, stamp, visible)
                return
        track.suspicious = []
        self.reid.add(pid, f, stamp)

    def _suspicious_sample(self, track, feature, stamp, visible):
        """The sample doesn't look like the person the tracker says it is."""
        track.suspicious.append(feature)
        if len(track.suspicious) < 3:
            return
        query = mean_feature(track.suspicious)
        track.suspicious = []
        result = self.reid.match({0: query}, exclude=visible, threshold=self.reid.threshold + 0.05)
        other, score, _ = result[0]
        if other is None:
            return
        old = track.person_id
        # The tracker drifted onto someone else: give the track their ID.
        for t in self.tracks.values():
            if t.person_id == other:
                t.person_id = None
        track.person_id = other
        visible.discard(old)
        visible.add(other)
        moved = self.people[other]
        moved.box, moved.last_seen = track.box, stamp
        moved.how, moved.badge, moved.badge_until = "reidentified", f"re-ID {score:.2f}", stamp + 2.5
        if other not in self.in_view:
            self.in_view.add(other)
            self.events.append(Event("entered", other, stamp, how="reidentified", score=score))

    def _duplicate_of_someone(self, track, stamp):
        """True if the track's box sits on a person who already has an ID in this frame."""
        for t in self.tracks.values():
            if t.person_id is None or t.last_stamp != stamp or t is track or t.label != track.label:
                continue
            if ios_matrix([track.box], [t.box])[0, 0] > 0.8 and same_distance(track.distance, t.distance):
                return True
        return False

    def _identify(self, ready, stamp, visible):
        if not ready:
            return
        candidates = []
        for track in ready:
            if track.confirm_stamp is None:
                track.confirm_stamp = stamp
            track.duplicate = self._duplicate_of_someone(track, stamp)
            if not track.duplicate:
                candidates.append(track)
        if not candidates:
            return

        matches = {}
        if self.reid is not None:
            queries = {t.tracker_id: mean_feature(t.features) for t in candidates
                       if t.features and t.label == "person"}
            if queries:
                matches = self.reid.match(queries, exclude=visible, stamp=stamp,
                                          positions={t.tracker_id: t.world for t in candidates})

        candidates.sort(key=lambda t: -t.hits)
        for track in candidates:
            pid, score, closest = matches.get(track.tracker_id, (None, None, None))
            if self.reid is None or track.label != "person":
                decided = True
            else:
                decided = (len(track.features) >= self.min_samples
                           or stamp - track.confirm_stamp >= self.decide_wait)
            if pid is not None and pid not in visible and (
                    decided or score >= self.reid.threshold + 0.1):
                self._assign(track, pid, stamp, visible, "reidentified", score)
                continue
            if not decided:
                continue   # gather a few more appearance samples before deciding
            near = self._nearby(track, stamp, visible)
            if near is not None:
                self._assign(track, near, stamp, visible, "nearby")
                continue
            new_id = self.next_id
            self.next_id += 1
            needed = None if self.reid is None else self.reid.threshold
            self._assign(track, new_id, stamp, visible, "new", score, closest, needed)

    def _nearby(self, track, stamp, visible):
        """A person lost a moment ago, right where this track appeared, at the same distance."""
        best, best_score = None, 0.0
        x1, y1, x2, y2 = track.box
        h = y2 - y1
        query = mean_feature(track.features) if self.reid is not None else None
        for pid, person in self.people.items():
            if pid in visible or person.box is None or person.label != track.label:
                continue
            gone = stamp - person.last_seen
            if gone <= 0 or gone > self.nearby_seconds:
                continue
            if not same_distance(track.distance, person.distance, abs_tol=0.8, rel_tol=0.2):
                continue
            dt = min(gone, 1.0)
            vx, vy = person.velocity
            px1, py1, px2, py2 = person.box
            predicted = (px1 + vx * dt, py1 + vy * dt, px2 + vx * dt, py2 + vy * dt)
            iou = float(iou_matrix([track.box], [predicted])[0, 0])
            ph = py2 - py1
            dist = np.hypot((x1 + x2 - predicted[0] - predicted[2]) / 2,
                            (y1 + y2 - predicted[1] - predicted[3]) / 2)
            close = dist <= 0.5 * max(h, ph) and 0.67 <= h / max(ph, 1e-6) <= 1.5
            if iou < 0.25 and not close:
                continue
            if query is not None and self.reid.has(pid):
                if self.reid.score(query, pid) < self.reid.threshold - 0.2:
                    continue   # looks clearly different
            score = max(iou, 0.25 if close else 0.0)
            if score > best_score:
                best, best_score = pid, score
        return best

    def _assign(self, track, pid, stamp, visible, how, score=None, closest=None, needed=None):
        # Any older track of this person no longer stands for them.
        for t in self.tracks.values():
            if t is not track and t.person_id == pid:
                t.person_id = None
        track.person_id = pid
        track.since_sample = 0
        visible.add(pid)
        person = self.people.get(pid)
        if person is None:
            person = self.people[pid] = _PersonState(pid, stamp)
            person.label = track.label
        person.how = how
        person.last_seen = stamp
        person.box = track.box
        person.distance = track.distance
        person.trail.append((stamp, (track.box[0] + track.box[2]) / 2, track.box[3]))
        if how == "reidentified":
            person.badge, person.badge_until = f"re-ID {score:.2f}", stamp + 2.5
        elif how == "nearby":
            person.badge, person.badge_until = "re-acquired", stamp + 1.5
        if self.reid is not None and track.label == "person":
            for feature in track.features:
                self.reid.add(pid, feature, stamp)
            self.reid.seen(pid, stamp, track.world)
        track.features.clear()
        if pid not in self.in_view:
            self.in_view.add(pid)
            self.events.append(Event("entered", pid, stamp, how=how, score=score,
                                     closest=closest, needed=needed, label=person.label))

    def _late_correction(self, stamp, visible):
        for pid, person in list(self.people.items()):
            if person.how != "new" or pid not in visible:
                continue
            if stamp - person.created > self.late_window or stamp - person.last_late_check < 0.25:
                continue
            person.last_late_check = stamp
            if self.reid.samples(pid) < 2:
                continue
            older = [p for p in self.people if p < pid]
            here = next((t.world for t in self.tracks.values() if t.person_id == pid), None)
            result = self.reid.match({pid: self.reid.bank_mean(pid)}, exclude=visible,
                                     candidates=older, threshold=self.reid.threshold + 0.03,
                                     positions={pid: here}, stamp=stamp)
            target, score, _ = result[pid]
            if target is not None:
                self._merge(pid, target, stamp, visible, score)

    def _merge(self, source, target, stamp, visible, score):
        """source (a new ID) turned out to be target (someone remembered)."""
        for t in self.tracks.values():
            if t.person_id == source:
                t.person_id = target
            elif t.person_id == target:
                t.person_id = None
        self.reid.merge(source, target, stamp)
        src, dst = self.people.pop(source), self.people[target]
        dst.box, dst.velocity, dst.distance = src.box, src.velocity, src.distance
        dst.last_seen = stamp
        dst.trail.extend(src.trail)
        dst.how, dst.badge, dst.badge_until = "late", f"re-ID {score:.2f}", stamp + 2.5
        visible.discard(source)
        visible.add(target)
        if source in self.in_view:
            self.in_view.discard(source)
            self.events.append(Event("left", source, stamp, reason=f"same person as ID {target}"))
        if target not in self.in_view:
            self.in_view.add(target)
            self.events.append(Event("entered", target, stamp, how="late", score=score))
        # Hand the number back if it was the latest one, so IDs stay 1, 2, 3, ... without gaps.
        if source == self.next_id - 1:
            self.next_id -= 1
