"""The whole perception pipeline for one camera frame, without ROS:

    YOLO (detector.py) -> duplicate boxes removed (geometry.py) -> appearance features (OSNet)
    -> BoT-SORT (tracking.py) -> stable person IDs and re-identification (identity.py)
    -> distance and 3D position from the ZED depth image

yolo_camera_node.py wraps it in ROS 2; run_video.py runs it on a video file or webcam, so the
same code can be tested and tuned without a camera, ROS or a Jetson.
"""

import os
import time
from collections import deque
from dataclasses import dataclass, field


from detector import PersonDetector, resolve_device
from geometry import clip_box, suppress_duplicates, torso_depth
from identity import IdentityManager, TrackInput
from reidentifier import ReIdentifier, default_reid_models, make_extractor
from tracking import Tracker

HERE = os.path.dirname(os.path.realpath(__file__))


@dataclass
class PipelineConfig:
    model: str = "yolo11s.pt"
    device: str = "auto"             # auto | cpu | cuda:0
    engine: str = "auto"             # TensorRT engine: auto (use if built) | true (build if missing) | false
    imgsz: int = 640
    conf: float = 0.1                # detections below this are dropped before tracking
    iou: float = 0.6                 # YOLO NMS overlap threshold
    dedup: bool = True               # remove duplicate boxes on one person (geometry.py)
    classes: tuple = ("person",)     # classes to detect (COCO names); re-ID is for people only
    tracker: str = os.path.join(HERE, "botsort_jetson.yaml")
    tracker_reid: str = "auto"       # give BoT-SORT appearance features: auto (on a GPU) | true | false
    min_hits: int = 3
    stale_timeout: float = 3.0
    reid: bool = True
    reid_model: str = ""             # OSNet weights; "" = by device (osnet_ibn_x1_0 on a GPU, x0_5 on a CPU)
    reid_threshold: float = -1.0     # -1 = the model's default (OSNet 0.65)
    reid_memory: float = 0.0         # seconds to remember someone who is gone; 0 = forever
    reid_every: int = 5
    reid_min_conf: float = 0.3       # lowest confidence at which a new appearance sample is saved
    reid_max_speed: float = 3.0      # m/s; with world positions, rules out people too far away


@dataclass
class FrameResult:
    stamp: float
    people: list                     # identity.Person, with distance and position when depth exists
    pending: list                    # (box, progress) of tracks being confirmed
    detections: list                 # (box, confidence, person_id or None, class name) after duplicate removal
    events: list                     # identity.Event
    raw_detections: int = 0          # YOLO boxes before duplicate removal
    duplicates_removed: int = 0
    timings: dict = field(default_factory=dict)   # ms per stage
    fps: float = 0.0


class Pipeline:
    def __init__(self, config=None, logger=None):
        self.cfg = cfg = config or PipelineConfig()
        self.log = logger or _PrintLogger()
        self.device = resolve_device(cfg.device)
        self.detector = PersonDetector(cfg.model, device=self.device, imgsz=cfg.imgsz, conf=cfg.conf,
                                       iou=cfg.iou, engine=cfg.engine, logger=self.log.info,
                                       classes=cfg.classes)

        self.extractor = None
        reid = None
        if cfg.reid:
            models = ([cfg.reid_model] if cfg.reid_model else []) + default_reid_models(HERE, self.device)
            self.extractor = make_extractor(models, self.log, device=self.device)
            reid = ReIdentifier(self.extractor, threshold=cfg.reid_threshold,
                                memory_seconds=cfg.reid_memory, max_speed=cfg.reid_max_speed)
        choice = str(cfg.tracker_reid).lower()
        on_gpu = self.device.startswith("cuda")
        use_features = (self.extractor is not None and getattr(self.extractor, "cosine", False)
                        and (choice in ("true", "1", "yes") or (choice == "auto" and on_gpu)))
        self.tracker = Tracker(cfg.tracker, use_features=use_features, device=self.device)
        self.identity = IdentityManager(reid=reid, min_hits=cfg.min_hits,
                                        stale_timeout=cfg.stale_timeout, sample_every=cfg.reid_every,
                                        min_sample_conf=cfg.reid_min_conf)
        self.fps = 0.0
        self.last_stamp = None
        self.frame_times = deque(maxlen=30)
        self.log.info(f"Perception: {self.detector.describe()}, {self.tracker.describe()}, "
                      f"re-ID {'off' if reid is None else self.extractor.name}")

    def describe(self):
        parts = [self.detector.describe(), self.tracker.describe()]
        if self.extractor is not None:
            parts.append(f"re-ID: {self.extractor.name}")
        return " | ".join(parts)

    def reset(self):
        self.tracker.reset()
        self.identity.reset()
        self.last_stamp = None
        self.fps = 0.0

    def remove_all(self, stamp, reason):
        return self.identity.remove_all(stamp, reason)

    def process(self, frame, stamp, depth=None, intrinsics=None, to_world=None):
        """frame: BGR image; stamp: seconds (image time); depth: meters, aligned with the frame;
        intrinsics: (fx, fy, cx, cy) of the frame, for 3D positions; to_world: function turning a
        camera-frame position into a fixed world frame (or None), for re-ID's position check."""
        t = {}
        t0 = time.perf_counter()
        height, width = frame.shape[:2]

        # Frame rate (from image time, so it is right for rosbags and videos too). Keeps the
        # tracker's memory of a hidden person equal to stale_timeout seconds at any frame rate.
        if self.last_stamp is not None:
            dt = stamp - self.last_stamp
            if 0 < dt < 5:
                self.fps = 1 / dt if self.fps == 0 else 0.85 * self.fps + 0.15 / dt
        self.last_stamp = stamp
        if self.fps > 0:
            self.tracker.set_max_lost(round(self.cfg.stale_timeout * self.fps))

        # 1. Detect.
        boxes, confs, classes = self.detector.detect(frame)
        t["detect"] = (time.perf_counter() - t0) * 1000
        raw = len(boxes)

        # 2. Distances, then duplicate removal (uses the distances).
        t1 = time.perf_counter()
        dists = [torso_depth(depth, b) for b in boxes] if depth is not None else [None] * raw
        if self.cfg.dedup and raw > 1:
            # Within each class only: a person sitting in a car is not a duplicate of the car.
            keep = []
            for c in sorted(set(classes.tolist())):
                idx = [i for i in range(raw) if classes[i] == c]
                keep += [idx[k] for k in suppress_duplicates(boxes[idx], confs[idx], [dists[i] for i in idx])]
            keep = sorted(keep)
            boxes, confs, classes, dists = boxes[keep], confs[keep], classes[keep], [dists[i] for i in keep]
        t["dedup"] = (time.perf_counter() - t1) * 1000

        # 3. Appearance features for every detection when BoT-SORT uses them.
        t2 = time.perf_counter()
        feats = None
        if self.tracker.use_features and len(boxes):
            # People only: OSNet is trained on people. Other boxes get no feature (BoT-SORT then
            # matches them by position).
            people = [i for i in range(len(boxes)) if self.detector.label(classes[i]) == "person"]
            feats = [None] * len(boxes)
            for i, f in zip(people, self._features(frame, boxes[people]) if people else []):
                feats[i] = f
        t["features"] = (time.perf_counter() - t2) * 1000

        # 4. Track.
        t3 = time.perf_counter()
        rows = self.tracker.update(boxes, confs, frame, feats, classes)
        t["track"] = (time.perf_counter() - t3) * 1000

        # 5. Identity. Features for tracks the identity layer needs them for (if not computed yet).
        t4 = time.perf_counter()
        inputs = []
        for row in rows:
            tid, idx = int(row[4]), int(row[7])
            idx = idx if 0 <= idx < len(boxes) else None
            box = clip_box(row[:4], width, height)
            distance = dists[idx] if idx is not None else torso_depth(depth, box)
            world = None
            if to_world is not None and intrinsics is not None:
                world = to_world(self._camera_point(box, distance, intrinsics))
            inputs.append(TrackInput(tid, box, float(row[5]),
                                     feature=None if feats is None or idx is None else feats[idx],
                                     distance=distance, label=self.detector.label(row[6]), world=world))
        if self.identity.reid is not None:
            need = [i for i, inp in enumerate(inputs)
                    if inp.feature is None and self.identity.wants_feature(inp.tracker_id)]
            if need:
                extra = self._features(frame, [inputs[i].box for i in need])
                for i, f in zip(need, extra):
                    inputs[i].feature = f
        people, pending, events = self.identity.update(inputs, stamp)
        t["identity"] = (time.perf_counter() - t4) * 1000

        # 6. 3D positions (camera optical frame: x right, y down, z forward).
        if intrinsics is not None:
            for p in people:
                p.position = self._camera_point(p.box, p.distance, intrinsics)

        by_tracker = {int(r[7]): int(r[4]) for r in rows}
        track_to_person = {p.tracker_id: p.person_id for p in people}
        detections = [(tuple(map(float, b)), float(c), track_to_person.get(by_tracker.get(i)),
                       self.detector.label(k))
                      for i, (b, c, k) in enumerate(zip(boxes, confs, classes))]
        t["total"] = (time.perf_counter() - t0) * 1000
        return FrameResult(stamp=stamp, people=people, pending=pending, detections=detections,
                           events=events, raw_detections=raw, duplicates_removed=raw - len(boxes),
                           timings=t, fps=self.fps)

    @staticmethod
    def _camera_point(box, distance, intrinsics):
        """Torso position (x right, y down, z forward, meters) in the camera's optical frame, or
        None without a distance."""
        fx, fy, cx, cy = intrinsics
        if distance is None or fx <= 0 or fy <= 0:
            return None
        u = (box[0] + box[2]) / 2
        v = box[1] + 0.4 * (box[3] - box[1])   # torso, where the distance was measured
        return ((u - cx) * distance / fx, (v - cy) * distance / fy, distance)

    def _features(self, frame, boxes):
        h, w = frame.shape[:2]
        crops = []
        for b in boxes:
            x1, y1, x2, y2 = (int(round(v)) for v in b)
            crops.append(frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)])
        return self.extractor.extract_batch(crops)


class _PrintLogger:
    def info(self, msg):
        print(msg)

    def warn(self, msg):
        print("WARNING:", msg)

    warning = warn
