"""Frame-to-frame tracker: Ultralytics' BoT-SORT / ByteTrack, driven directly instead of through
model.track().

Driving it directly lets the node clean up YOLO's boxes first (geometry.suppress_duplicates) and
hand BoT-SORT an appearance feature for every detection (OSNet, from reidentifier.py). With those,
BoT-SORT matches people by how they look as well as by where its motion model expects them, so two
people crossing paths keep their own IDs instead of swapping them.
"""

import inspect

import numpy as np


class Detections:
    """The minimal "results" object the Ultralytics trackers read: conf, cls, xywh, xyxy, and boolean
    indexing. Avoids depending on ultralytics.engine.results internals."""

    def __init__(self, xyxy, conf, cls=None):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = (np.zeros(len(self.conf), dtype=np.float32) if cls is None
                    else np.asarray(cls, dtype=np.float32).reshape(-1))
        xy = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        self.xywh = np.concatenate([xy, self.xyxy[:, 2:] - self.xyxy[:, :2]], axis=1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return Detections(self.xyxy[index], self.conf[index], self.cls[index])


def load_config(path):
    try:
        from ultralytics.utils import YAML, IterableSimpleNamespace
        data = YAML.load(path)
    except ImportError:  # older Ultralytics
        from ultralytics.utils import IterableSimpleNamespace, yaml_load
        data = yaml_load(path)
    return IterableSimpleNamespace(**data)


class Tracker:
    """update(boxes, confidences, frame, features) -> rows of
    (x1, y1, x2, y2, track_id, score, cls, detection_index), one per currently tracked person."""

    def __init__(self, config_path, use_features=False, device="cpu"):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker

        self.cfg = load_config(config_path)
        self.cfg.device = device
        kind = self.cfg.tracker_type
        if kind not in ("botsort", "bytetrack"):
            raise ValueError(f"tracker_type must be botsort or bytetrack, not {kind}")
        # Appearance features only exist in BoT-SORT. "model: auto" makes it take the features we
        # pass in (instead of loading its own ReID network).
        self.use_features = bool(use_features) and kind == "botsort"
        if kind == "botsort":
            self.cfg.with_reid = self.use_features
            self.cfg.model = "auto"
        cls = BOTSORT if kind == "botsort" else BYTETracker
        if "frame_rate" in inspect.signature(cls.__init__).parameters:   # older Ultralytics
            self.tracker = cls(args=self.cfg, frame_rate=30)
        else:
            self.tracker = cls(args=self.cfg)
        self.kind = kind
        self.feature_dim = None
        self._rng = np.random.default_rng(0)

    def describe(self):
        return f"{'BoT-SORT' if self.kind == 'botsort' else 'ByteTrack'}" + \
            (" + appearance" if self.use_features else "")

    def set_max_lost(self, frames):
        """Frames a lost track is remembered (the node sets this from stale_timeout x FPS)."""
        frames = max(2, int(frames))
        for name in ("max_frames_lost", "max_time_lost"):   # name differs between versions
            if hasattr(self.tracker, name):
                setattr(self.tracker, name, frames)

    def _features_array(self, features, n):
        """N x D float32. A detection without a feature (crop too small) gets a random unit vector,
        which matches nothing, so BoT-SORT falls back to position for it."""
        dim = next((len(f) for f in features if f is not None), self.feature_dim)
        if dim is None:
            return None
        self.feature_dim = dim
        out = np.empty((n, dim), np.float32)
        for i, f in enumerate(features):
            if f is None:
                f = self._rng.standard_normal(dim).astype(np.float32)
                f /= np.linalg.norm(f)
            out[i] = f
        return out

    def update(self, boxes, confidences, frame, features=None, classes=None):
        dets = Detections(boxes, confidences, classes)
        feats = None
        if self.use_features and features is not None and len(dets):
            feats = self._features_array(features, len(dets))
        if self.use_features and feats is None and len(dets):
            # BoT-SORT with ReID needs features for every detection or it skips appearance.
            feats = self._features_array([None] * len(dets), len(dets)) if self.feature_dim else None
        if feats is not None:
            out = self.tracker.update(dets, frame, feats)
        else:
            out = self.tracker.update(dets, frame)
        return np.asarray(out, dtype=np.float32).reshape(-1, 8) if len(out) else np.zeros((0, 8), np.float32)

    def reset(self):
        self.tracker.reset()
