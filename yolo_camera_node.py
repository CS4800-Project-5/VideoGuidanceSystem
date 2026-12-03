#!/usr/bin/env python3

import os
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO

from reidentifier import ReIdentifier, make_extractor, mean_feature


# Default camera: the Gazebo simulation. zed.launch.py sets camera_topic and depth_topic
# to the ZED's topics instead (same names as the ZED ROS 2 wrapper on the Jetson).
CAMERA_TOPIC = (
    "/world/default/model/x500_mono_cam_0/"
    "link/camera_link/sensor/camera/image"
)

HERE = os.path.dirname(os.path.realpath(__file__))

# The tracker config sits next to this file in the repo, so the path works on any machine.
TRACKER_CONFIG = os.path.join(HERE, "bytetrack_occlusion.yaml")


def box_overlap(box, others):
    """Largest IoU between a box and a list of other boxes (0 if none)."""
    best = 0.0
    x1, y1, x2, y2 = box
    for ox1, oy1, ox2, oy2 in others:
        iw, ih = min(x2, ox2) - max(x1, ox1), min(y2, oy2) - max(y1, oy1)
        if iw <= 0 or ih <= 0:
            continue
        inter = iw * ih
        best = max(best, inter / ((x2 - x1) * (y2 - y1) + (ox2 - ox1) * (oy2 - oy1) - inter))
    return best


def suppress_duplicates(boxes, scores, depths):
    """Indices of the boxes to keep after removing duplicate boxes on the same person.

    YOLO's own duplicate removal (NMS) only drops boxes that overlap a lot. A box on PART of a person
    (upper body above a table, legs below a sign) or one box around two people overlaps the real box
    only a little, so both survive and the tracker gives that person two IDs. Here a box that lies
    mostly inside another box (intersection over the smaller box), lines up with it like part of the
    same body (centered, sharing the top or bottom edge), and is at the same distance (when there is
    depth) is a duplicate. The distance check keeps two real people apart when one stands behind the
    other. Of a duplicate pair the more confident box stays, unless the other is bigger and nearly as
    confident: a full-body box tracks more steadily than one that jumps between body parts.
    """
    n = len(boxes)
    removed = [False] * n
    order = sorted(range(n), key=lambda i: -scores[i])
    for a, i in enumerate(order):
        for j in order[a + 1:]:
            if removed[i] or removed[j]:
                continue
            di, dj = depths[i], depths[j]
            if di is not None and dj is not None and abs(di - dj) > max(0.5, 0.15 * max(di, dj)):
                continue   # clearly different distances: two people
            (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = boxes[i], boxes[j]
            iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            area_i, area_j = (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)
            iou = inter / (area_i + area_j - inter)
            big, small = (boxes[i], boxes[j]) if area_i >= area_j else (boxes[j], boxes[i])
            bw, bh = big[2] - big[0], big[3] - big[1]
            ios = inter / min(area_i, area_j)
            lined_up = (abs((small[0] + small[2]) - (big[0] + big[2])) / 2 <= 0.25 * bw
                        and (abs(small[1] - big[1]) <= 0.15 * bh or abs(small[3] - big[3]) <= 0.15 * bh
                             or (di is not None and dj is not None)))
            if iou < 0.55 and not (ios >= (0.75 if di is not None and dj is not None else 0.85) and lined_up):
                continue
            if area_j > 1.15 * area_i and scores[j] >= 0.8 * scores[i]:
                removed[i] = True
            else:
                removed[j] = True
    return [k for k in range(n) if not removed[k]]


def box_ios(a, b):
    """Intersection over the smaller box: 1.0 when one box is fully inside the other."""
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


# One color per ID (BGR), chosen to stay apart from each other and readable over video.
ID_COLORS = [(247, 195, 79), (101, 138, 255), (129, 213, 174), (216, 147, 206), (79, 213, 255),
             (172, 182, 77), (177, 143, 244), (218, 168, 159), (156, 238, 230), (77, 183, 255)]
PANEL = (39, 29, 22)        # dark slate, BGR
TEXT = (243, 237, 231)
MUTED = (173, 155, 141)
AMBER = (68, 181, 242)


def blend_rect(image, x1, y1, x2, y2, color, alpha):
    """Filled rectangle drawn see-through (alpha 0..1)."""
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(image.shape[1], int(x2)), min(image.shape[0], int(y2))
    if x2 > x1 and y2 > y1:
        roi = image[y1:y2, x1:x2]
        roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def person_distance(depth, box):
    """Distance in meters to a person, from a depth image in meters that lines up with the color
    image. Median over the torso (middle half of the box's width, 20-60% of its height), which
    avoids the background around arms and legs. None if there is too little valid depth there
    (stereo depth has holes)."""
    rows, cols = depth.shape[:2]
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    c1, c2 = int(max(0, x1 + 0.25 * w)), int(min(cols, x2 - 0.25 * w + 1))
    r1, r2 = int(max(0, y1 + 0.2 * h)), int(min(rows, y1 + 0.6 * h + 1))
    values = depth[r1:r2, c1:c2]
    values = values[np.isfinite(values) & (values > 0)]
    if values.size < 10:
        return None
    return float(np.median(values))


# Re-identification timing (in processed frames / seconds).
REID_WAIT = 4        # extra frames a confirmed track may wait for appearance samples before deciding
LATE_WINDOW = 4.0    # seconds after getting a new ID during which a late re-ID can still merge it
NEARBY_SECONDS = 1.5  # a person lost this recently can be picked up again where they were lost


def same_distance(d1, d2):
    """True if two distances (m) could be the same person; True when either is unknown."""
    return d1 is None or d2 is None or abs(d1 - d2) <= max(0.5, 0.15 * max(d1, d2))


class YoloCameraNode(Node):
    def __init__(self):
        super().__init__("yolo_camera_node")

        self.bridge = CvBridge()
        # YOLO weights: yolov8n.pt (smallest, fastest) by default. zed.launch.py uses yolo11s.pt,
        # which finds far more small / far-away people at about twice the CPU time. A file name
        # is looked up in the working directory (the repo folder) and downloaded there if missing.
        self.model = YOLO(self.declare_parameter("model", "yolov8n.pt").value)

        # ---- Camera input ----
        self.camera_topic = self.declare_parameter("camera_topic", CAMERA_TOPIC).value
        # Depth image in meters that lines up pixel for pixel with the camera image (the ZED's
        # depth/depth_registered). Empty = no depth, no distances (the simulation camera).
        self.depth_topic = self.declare_parameter("depth_topic", "").value
        # "sensor_data" (best effort) for Gazebo; "reliable" for the ZED, whose ~1 MB images
        # get dropped whole over best effort.
        camera_qos = self.declare_parameter("camera_qos", "sensor_data").value

        # Run YOLO on one out of every `process_every` frames to reduce CPU usage.
        self.process_every = max(1, int(self.declare_parameter("process_every", 3).value))
        self.imgsz = int(self.declare_parameter("imgsz", 320).value)

        # ---- Tracking ----
        # Tracker settings file. zed.launch.py uses botsort_zed.yaml, which compensates for the
        # camera itself moving (handheld, or on the drone).
        self.tracker = self.declare_parameter("tracker", TRACKER_CONFIG).value
        # Detections below this confidence are dropped before tracking. ByteTrack/BoT-SORT are
        # designed to get weak detections too (down to track_low_thresh, 0.1): they use them only
        # to keep following people they already track (e.g. partly hidden), and start new IDs
        # only above new_track_thresh. The ZED launch passes 0.1.
        self.conf = float(self.declare_parameter(
            "conf", 0.35, ParameterDescriptor(dynamic_typing=True)).value)
        # A person gets an ID only after being tracked in this many processed frames in a row,
        # so detections that flicker for a frame or two don't use up IDs. IDs are numbered
        # 1, 2, 3, ... in the order people are confirmed (the tracker's own numbers skip
        # every short-lived candidate).
        self.min_hits = max(1, int(self.declare_parameter("min_hits", 1).value))
        # Remove duplicate boxes on one person before tracking (suppress_duplicates above).
        self.dedup = bool(self.declare_parameter("dedup", True).value)
        self.duplicates_removed = 0    # last frame, for the status line
        self.depth_now = None          # depth image of the frame being processed (for dedup)
        self.confirming_boxes = []              # boxes of tracks still being confirmed, for the display
        self.created = {}              # our id -> image time it was created as a NEW person
        self.last_merge_check = {}     # our id -> image time of its last late re-ID check
        self.suspicious = {}           # tracker id -> recent samples that didn't look like their person
        self.last_box = {}             # our id -> (box, image time, distance, velocity px/s) when last seen
        self.display_ids = {}          # tracker id -> our id
        self.hits = {}                 # tracker id -> processed frames tracked so far
        self.next_display_id = 1

        # ---- Re-identification (reidentifier.py) ----
        # Remember what each person looks like, with no time limit, so someone who leaves the view
        # (or the camera leaving the room) gets their old ID back when they are seen again.
        # Off by default; zed.launch.py and sim-demo turn it on.
        self.reid = None
        if bool(self.declare_parameter("reid", False).value):
            extractor = make_extractor(
                self.declare_parameter("reid_model", os.path.join(HERE, "osnet_x0_5_msmt17.pth")).value,
                self.get_logger(),
            )
            self.reid = ReIdentifier(
                extractor,
                # Similarity needed to count as the same person; -1 = the model's default
                # (OSNet 0.65, clothing colors 0.7). Lower = fewer new IDs for returning people,
                # but more risk of mixing up two people.
                threshold=float(self.declare_parameter(
                    "reid_threshold", -1.0, ParameterDescriptor(dynamic_typing=True)).value),
                # Seconds to remember someone who is gone; 0 = for as long as the program runs.
                memory_seconds=float(self.declare_parameter(
                    "reid_memory", 0.0, ParameterDescriptor(dynamic_typing=True)).value),
            )
            # Add a new appearance sample of each person every this many processed frames.
            self.reid_every = max(1, int(self.declare_parameter("reid_every", 5).value))
        self.track_features = {}       # tracker id -> appearance samples while being confirmed
        self.since_sample = {}         # tracker id -> processed frames since its last sample
        self.reid_events = {}          # our id -> (how, similarity, closest id), this frame

        # OpenCV window; false on the drone, which has no monitor.
        self.show_window = bool(self.declare_parameter("show_window", True).value)
        # Every this many seconds, log what each stage sees (YOLO -> tracker -> IDs), which shows
        # where a person gets lost when they are visible but get no box. 0 turns it off.
        self.status_period = float(self.declare_parameter(
            "status_period", 5.0, ParameterDescriptor(dynamic_typing=True)).value)
        self.last_status_wall = time.monotonic()
        self.detections = (0, 0, 0.0)  # YOLO, last frame: people >= 25%, weaker ones, best confidence
        # Runs right after YOLO and before the tracker (the tracker adds its own callback on the
        # first track() call, after this one), so it sees YOLO's raw detections.
        self.model.add_callback("on_predict_postprocess_end", self.count_detections)
        self.frame_count = 0

        # Entry/exit tracking state.
        # A track is stale once it has not been seen for stale_timeout seconds.
        # Time comes from the image timestamps, so it works the same in live
        # sim and in rosbag replay, regardless of frame rate or frame skipping.
        # dynamic_typing: accept "5" as well as "5.0" (ROS 2 would otherwise reject an integer).
        self.stale_timeout = float(
            self.declare_parameter(
                "stale_timeout", 3.0, ParameterDescriptor(dynamic_typing=True)
            ).value
        )
        self.last_seen = {}            # track_id -> last image time it was seen (seconds)
        self.last_stamp = None         # time of the most recent image (seconds)
        self.last_frame_wall = None    # wall clock time the most recent image arrived

        # Processed frames per second, measured from image timestamps. Used to keep ByteTrack's
        # memory equal to stale_timeout (see set_track_buffer).
        self.fps = 0.0
        self.last_processed_stamp = None

        # Depth images by timestamp, and a color image waiting for its depth image.
        self.depth_images = {}
        self.pending = None
        self.last_depth_wall = None

        if camera_qos == "reliable":
            qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             history=HistoryPolicy.KEEP_LAST)
        else:
            qos = qos_profile_sensor_data
        self.subscription = self.create_subscription(
            Image,
            self.camera_topic,
            self.image_callback,
            qos,
        )
        if self.depth_topic:
            self.create_subscription(Image, self.depth_topic, self.depth_callback, qos)

        # If the camera stops sending images, image time stops moving and
        # tracks would never go stale. This timer catches that case.
        self.create_timer(0.5, self.check_for_stopped_camera)

        self.get_logger().info(
            f"YOLO object entry/exit tracker started on {self.camera_topic} "
            f"(stale timeout {self.stale_timeout:.1f}s"
            + (f", depth from {self.depth_topic}" if self.depth_topic else "") + ")"
        )

    @staticmethod
    def stamp_of(message):
        return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9

    def image_callback(self, message):
        stamp = self.stamp_of(message)

        # Time went backwards: the rosbag restarted or the sim was reset.
        if self.last_stamp is not None and stamp < self.last_stamp - 1.0:
            self.get_logger().warn("Image time went backwards, clearing all tracks")
            self.remove_all_tracks("stream restarted")
            self.reset_tracker()

        self.last_stamp = stamp
        self.last_frame_wall = time.monotonic()

        self.frame_count += 1
        if self.frame_count % self.process_every != 0:
            return

        if not self.depth_topic:
            self.process_image(message, None)
            return

        # The color and depth images of one frame carry the same timestamp. Process the pair
        # together; if the depth image hasn't arrived yet, wait for it (depth_callback).
        key = (message.header.stamp.sec, message.header.stamp.nanosec)
        if key in self.depth_images:
            self.process_image(message, self.depth_images[key])
        elif self.last_depth_wall is None or time.monotonic() - self.last_depth_wall > 1.0:
            self.process_image(message, None)   # no depth coming: still track, no distances
        else:
            self.pending = message

    def depth_callback(self, message):
        self.last_depth_wall = time.monotonic()
        key = (message.header.stamp.sec, message.header.stamp.nanosec)
        self.depth_images[key] = message
        while len(self.depth_images) > 5:
            self.depth_images.pop(next(iter(self.depth_images)))

        pending = self.pending
        if pending is not None and (pending.header.stamp.sec, pending.header.stamp.nanosec) == key:
            self.pending = None
            self.process_image(pending, message)

    def process_image(self, message, depth_message):
        stamp = self.stamp_of(message)

        try:
            frame = self.bridge.imgmsg_to_cv2(
                message,
                desired_encoding="bgr8",
            )
            depth = None
            if depth_message is not None:
                depth = self.bridge.imgmsg_to_cv2(depth_message, desired_encoding="passthrough")

            # YOLO detects people; the tracker (ByteTrack or BoT-SORT) assigns persistent IDs.
            self.depth_now = depth
            results = self.model.track(
                frame,
                tracker=self.tracker,
                persist=True,
                imgsz=self.imgsz,
                conf=self.conf,
                classes=[0],
                device="cpu",
                verbose=False,
            )
            self.set_track_buffer(stamp)

            # (our id, box, confidence, distance in m or None) for each confirmed person
            people = self.confirmed_people(results[0].boxes, depth, frame, stamp)
            current_ids = {person[0] for person in people}
            boxes = results[0].boxes
            tracked = 0 if boxes is None or boxes.id is None else len(boxes.id)
            self.log_status(tracked, len(people))

            # A newly observed ID means that an object entered the view.
            for track_id in current_ids:
                if track_id not in self.last_seen:
                    self.get_logger().info(
                        f"Object entered camera view: ID {track_id}{self.reid_note(track_id)}"
                    )

                self.last_seen[track_id] = stamp

            # Remove tracks that have not been seen for stale_timeout seconds.
            for track_id, seen_at in list(self.last_seen.items()):
                if stamp - seen_at > self.stale_timeout:
                    self.get_logger().info(
                        f"Object left camera view: ID {track_id} "
                        f"(unseen for {stamp - seen_at:.1f}s)"
                    )
                    del self.last_seen[track_id]
                    self.forget(track_id)

            if self.show_window:
                cv2.imshow(
                    "YOLO Tracking (Ctrl+C in the terminal to stop)",
                    self.draw(frame, people, depth is not None),
                )
                cv2.waitKey(1)

        except Exception as error:
            self.get_logger().error(
                f"Image processing error: {error}"
            )

    def reid_note(self, display_id):
        """How re-identification decided an ID, for the entered log line."""
        if self.reid is None or display_id not in self.reid_events:
            return ""
        how, score, closest = self.reid_events[display_id]
        if how == "nearby":
            return " (back where they were lost a moment ago)"
        if how == "reidentified":
            return f" (re-identified by appearance, similarity {score:.2f})"
        if closest is None:
            return " (new person)"
        return (f" (new person; most similar remembered: ID {closest} at {score:.2f}, "
                f"needs {self.reid.threshold:.2f})")

    def count_detections(self, predictor):
        """Runs between YOLO and the tracker: counts YOLO's detections for the status line and
        removes duplicate boxes, so the tracker never sees them."""
        boxes = predictor.results[0].boxes
        self.duplicates_removed = 0
        if self.dedup and boxes is not None and len(boxes) > 1:
            xyxy = boxes.xyxy.cpu().tolist()
            conf = boxes.conf.cpu().tolist()
            depths = ([person_distance(self.depth_now, b) for b in xyxy] if self.depth_now is not None
                      else [None] * len(xyxy))
            keep = suppress_duplicates(xyxy, conf, depths)
            if len(keep) < len(xyxy):
                self.duplicates_removed = len(xyxy) - len(keep)
                predictor.results[0] = predictor.results[0][keep]
                boxes = predictor.results[0].boxes
        confidences = [] if boxes is None else boxes.conf.cpu().tolist()
        strong = sum(1 for c in confidences if c >= 0.25)
        self.detections = (strong, len(confidences) - strong, max(confidences, default=0.0))

    def log_status(self, tracked, with_id):
        now = time.monotonic()
        if self.status_period <= 0 or now - self.last_status_wall < self.status_period:
            return
        self.last_status_wall = now
        strong, weak, best = self.detections
        self.get_logger().info(
            f"Status: YOLO sees {strong} people"
            + (f" (+{weak} weak, under 25%)" if weak else "")
            + (f", best {best * 100:.0f}%" if strong or weak else "")
            + (f", {self.duplicates_removed} duplicate boxes removed" if self.duplicates_removed else "")
            + f" -> tracker follows {tracked} -> {with_id} with an ID, {self.fps:.1f} fps"
            + (f", remembering {len(self.reid)} people" if self.reid is not None else "")
        )

    def confirmed_people(self, boxes, depth, frame, stamp):
        """The tracker's results with our IDs: only people tracked for min_hits frames in a row.

        With re-identification, a newly confirmed track is first compared with every remembered
        person who is not in view right now, and gets their ID if the appearance matches. To decide
        well, it waits (up to REID_WAIT frames) for a few appearance samples instead of deciding from
        one blurry first frame, unless the match is already clear. For a few seconds after someone
        gets a NEW ID, their appearance keeps being compared with the people not in view, and the new
        ID is merged into the old one if it now clearly matches (late_reid).
        """
        self.reid_events = {}
        rows = []
        if boxes is not None and boxes.id is not None:
            rows = list(zip(boxes.id.int().cpu().tolist(), boxes.xyxy.cpu().tolist(),
                            boxes.conf.cpu().tolist()))
        dist = {t: person_distance(depth, b) if depth is not None else None for t, b, _ in rows}

        # 1. Which tracks already have an ID, and which reach min_hits now.
        visible, confirming = set(), []
        for tracker_id, box, _ in rows:
            self.hits[tracker_id] = self.hits.get(tracker_id, 0) + 1
            if tracker_id in self.display_ids:
                visible.add(self.display_ids[tracker_id])
            elif self.hits[tracker_id] >= self.min_hits:
                # A second box on someone who already has an ID never gets one itself.
                if not any(box_ios(box, b) > 0.8 and same_distance(dist[tracker_id], dist[t])
                           for t, b, _ in rows if t in self.display_ids):
                    confirming.append(tracker_id)

        # 2. Appearance samples, in one batch: tracks not confirmed yet (for matching), and
        #    confirmed people due for a new sample when the view of them is clear.
        if self.reid is not None and rows:
            self.sample_appearance(rows, frame, stamp)

        # 3. Give newly confirmed tracks an ID: a remembered person's, or a new one.
        if confirming:
            matches = {}
            if self.reid is not None:
                queries = {t: mean_feature(self.track_features.get(t, [])) for t in confirming}
                matches = self.reid.match(queries, exclude=visible)
            for tracker_id in confirming:
                person_id, score, closest = matches.get(tracker_id, (None, None, None))
                how = "reidentified"
                if self.reid is not None:
                    enough = (len(self.track_features.get(tracker_id, [])) >= 3
                              or self.hits[tracker_id] >= self.min_hits + REID_WAIT)
                    strong = person_id is not None and score >= self.reid.threshold + 0.1
                    if not enough and not strong:
                        continue   # a few more frames for a better look
                if person_id is None or person_id in visible:
                    box = next(b for t, b, _ in rows if t == tracker_id)
                    person_id = self.nearby(box, dist[tracker_id], tracker_id, visible, stamp)
                    how = "nearby"
                if person_id is None:
                    person_id, how = self.next_display_id, "new"
                    self.next_display_id += 1
                    self.created[person_id] = stamp
                elif how == "nearby":
                    for t in [t for t, d in self.display_ids.items() if d == person_id]:
                        del self.display_ids[t]
                else:
                    how = "reidentified"
                    # Their old track (lost earlier) no longer stands for them.
                    for t in [t for t, d in self.display_ids.items() if d == person_id]:
                        del self.display_ids[t]
                self.display_ids[tracker_id] = person_id
                visible.add(person_id)
                self.reid_events[person_id] = (how, score, closest)
                if self.reid is not None:
                    for feature in self.track_features.pop(tracker_id, []):
                        self.reid.add(person_id, feature, stamp)

        if self.reid is not None:
            self.late_reid(visible, stamp)

        # 4. The confirmed people in this frame, and the tracks still being confirmed.
        people, self.confirming_boxes = [], []
        seen = set()
        for tracker_id, box, confidence in rows:
            seen.add(tracker_id)
            if tracker_id not in self.display_ids:
                if tracker_id in confirming or self.hits.get(tracker_id, 0) < self.min_hits:
                    self.confirming_boxes.append(box)
                continue
            person_id = self.display_ids[tracker_id]
            if self.reid is not None:
                self.reid.seen(person_id, stamp)
            people.append((person_id, box, confidence, dist[tracker_id]))
            velocity = (0.0, 0.0)
            if person_id in self.last_box:
                old_box, old_stamp, _, _ = self.last_box[person_id]
                dt = stamp - old_stamp
                if 0 < dt < 1.0:
                    velocity = (((box[0] + box[2]) - (old_box[0] + old_box[2])) / 2 / dt,
                                ((box[1] + box[3]) - (old_box[1] + old_box[3])) / 2 / dt)
            self.last_box[person_id] = (box, stamp, dist[tracker_id], velocity)

        # Candidates must be seen in consecutive frames to count.
        for tracker_id in list(self.hits):
            if tracker_id not in seen and tracker_id not in self.display_ids:
                del self.hits[tracker_id]
                self.track_features.pop(tracker_id, None)
        if self.reid is not None:
            self.reid.expire(stamp)
        return people

    def nearby(self, box, distance, tracker_id, visible, stamp):
        """Someone lost shortly (NEARBY_SECONDS) before this new track appeared, right where it appeared
        (at their predicted position) and at the same distance, is that person, unless their
        appearance clearly says otherwise. Catches the tracker losing someone for a few frames
        (missed detections at a low frame rate), with or without re-identification."""
        x1, y1, x2, y2 = box
        h = y2 - y1
        query = mean_feature(self.track_features.get(tracker_id, [])) if self.reid is not None else None
        best, best_score = None, 0.0
        # When this track first appeared (it took a few frames to confirm it).
        started = stamp - (self.hits.get(tracker_id, 1) - 1) / max(self.fps, 1.0)
        for person_id, (old, seen_at, old_distance, (vx, vy)) in self.last_box.items():
            gone = stamp - seen_at
            if person_id in visible or gone <= 0 or started - seen_at > NEARBY_SECONDS:
                continue
            if not same_distance(distance, old_distance):
                continue
            dt = min(started - seen_at, 1.0) if started > seen_at else 0.0
            px1, py1, px2, py2 = old[0] + vx * dt, old[1] + vy * dt, old[2] + vx * dt, old[3] + vy * dt
            iw, ih = min(x2, px2) - max(x1, px1), min(y2, py2) - max(y1, py1)
            inter = max(0.0, iw) * max(0.0, ih)
            iou = inter / ((x2 - x1) * h + (px2 - px1) * (py2 - py1) - inter)
            ph = py2 - py1
            close = (np.hypot((x1 + x2 - px1 - px2) / 2, (y1 + y2 - py1 - py2) / 2) <= 0.5 * max(h, ph)
                     and 0.67 <= h / max(ph, 1e-6) <= 1.5)
            if iou < 0.25 and not close:
                continue
            if query is not None and self.reid.samples(person_id) and \
                    self.reid.score(query, person_id) < self.reid.threshold - 0.2:
                continue   # looks clearly different
            score = max(iou, 0.25 if close else 0.0)
            if score > best_score:
                best, best_score = person_id, score
        return best

    def late_reid(self, visible, stamp):
        """A person who got a NEW ID in the last LATE_WINDOW seconds may be someone remembered whose
        first frames were too blurry or hidden to recognize. Their appearance samples keep growing
        while they are in view; if they now clearly match a remembered person who is not in view,
        the new ID is merged into that person's ID."""
        for new_id, created in list(self.created.items()):
            if stamp - created > LATE_WINDOW:
                del self.created[new_id]
                continue
            if new_id not in visible or stamp - self.last_merge_check.get(new_id, 0.0) < 0.3:
                continue
            self.last_merge_check[new_id] = stamp
            if self.reid.samples(new_id) < 2:
                continue
            older = [p for p in self.reid.banks if p < new_id]
            match = self.reid.match({0: self.reid.bank_mean(new_id)}, exclude=visible, candidates=older,
                                    threshold=self.reid.threshold + 0.03)
            old_id, score, _ = match[0]
            if old_id is None:
                continue
            for t in [t for t, d in self.display_ids.items() if d == old_id]:
                del self.display_ids[t]          # their old, lost track
            for t in [t for t, d in self.display_ids.items() if d == new_id]:
                self.display_ids[t] = old_id
            self.reid.merge(new_id, old_id, stamp)
            del self.created[new_id]
            visible.discard(new_id)
            visible.add(old_id)
            if new_id in self.last_seen:
                del self.last_seen[new_id]
                self.get_logger().info(f"Object left camera view: ID {new_id} (same person as ID {old_id})")
            if old_id not in self.last_seen:
                self.get_logger().info(f"Object entered camera view: ID {old_id} (re-identified by appearance "
                                       f"after a closer look, similarity {score:.2f})")
            self.last_seen[old_id] = stamp
            self.reid_events[old_id] = ("reidentified", score, old_id)
            if new_id == self.next_display_id - 1:
                self.next_display_id -= 1        # keep IDs 1, 2, 3, ... without gaps

    def sample_appearance(self, rows, frame, stamp):
        img_h, img_w = frame.shape[:2]
        wanted, crops = [], []
        for i, (tracker_id, box, confidence) in enumerate(rows):
            others = [b for j, (_, b, _) in enumerate(rows) if j != i]
            if tracker_id in self.display_ids:
                self.since_sample[tracker_id] = self.since_sample.get(tracker_id, self.reid_every) + 1
                # A clear view only: confident, and not overlapping someone else (whose clothes
                # would end up in this person's sample).
                if (self.since_sample[tracker_id] < self.reid_every or confidence < 0.5
                        or box_overlap(box, others) > 0.2):
                    continue
                self.since_sample[tracker_id] = 0
            elif box_overlap(box, others) > 0.5:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            crop = frame[max(0, y1):min(img_h, y2), max(0, x1):min(img_w, x2)]
            if crop.size:
                wanted.append(tracker_id)
                crops.append(crop)
        for tracker_id, feature in zip(wanted, self.reid.extractor.extract_batch(crops)):
            if tracker_id in self.display_ids:
                person_id = self.display_ids[tracker_id]
                # A sample that doesn't look like the person at all: the tracker may have followed
                # someone else after two people crossed. Keep it out of their appearance memory,
                # which would otherwise get polluted and cause wrong matches later.
                if (feature is not None and self.reid.samples(person_id) >= 3
                        and self.reid.score(feature, person_id) < self.reid.threshold - 0.3):
                    self.suspicious[tracker_id] = self.suspicious.get(tracker_id, 0) + 1
                    continue
                self.suspicious.pop(tracker_id, None)
                self.reid.add(person_id, feature, stamp)
            elif feature is not None:
                samples = self.track_features.setdefault(tracker_id, [])
                samples.append(feature)
                del samples[:-5]   # the last 5 samples are enough

    def forget(self, display_id):
        """Drop the tracker ids behind one of our ids once it has gone stale."""
        for tracker_id in [t for t, d in self.display_ids.items() if d == display_id]:
            del self.display_ids[tracker_id]
            self.hits.pop(tracker_id, None)
            self.since_sample.pop(tracker_id, None)
        # With re-identification, their appearance stays remembered (reidentifier.py).

    def draw(self, frame, people, with_depth):
        """Boxes with our IDs (one color per ID), confidence and, with depth, the distance; a status
        bar on top; faint amber corners on people still being confirmed (no ID yet)."""
        image = frame.copy()
        h, w = image.shape[:2]
        font, aa = cv2.FONT_HERSHEY_SIMPLEX, cv2.LINE_AA
        bar = 28

        def corners(box, color, thickness, frac=0.22):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            n = int(max(6, frac * min(x2 - x1, y2 - y1)))
            for x, y, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(image, (x, y), (x + dx * n, y), color, thickness, aa)
                cv2.line(image, (x, y), (x, y + dy * n), color, thickness, aa)

        for box in self.confirming_boxes:
            corners(box, AMBER, 1, 0.15)

        placed = []   # tags already drawn, so close people's tags don't cover each other
        for display_id, box, confidence, meters in sorted(people, key=lambda p: p[1][1]):
            color = ID_COLORS[(display_id - 1) % len(ID_COLORS)]
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            outline = image.copy()
            cv2.rectangle(outline, (x1, y1), (x2, y2), color, 1, aa)
            cv2.addWeighted(outline, 0.5, image, 0.5, 0, image)
            corners(box, color, 2)

            name = f"ID {display_id}"
            detail = f"{confidence * 100:.0f}%"
            if with_depth:
                detail += f"  {meters:.1f} m" if meters is not None else "  ? m"
            (nw, th), _ = cv2.getTextSize(name, font, 0.5, 2)
            (dw, _), _ = cv2.getTextSize(detail, font, 0.45, 1)
            tw, tag_h = nw + dw + 18, th + 10
            tx = max(0, min(x1, w - tw))
            ty = y1 - tag_h - 2 if y1 - tag_h - 2 > bar else y1 + 2
            for _ in range(5):   # move up (or down) past tags it would cover
                hit = next((r for r in placed if tx < r[2] and tx + tw > r[0] and ty < r[3] and ty + tag_h > r[1]), None)
                if hit is None:
                    break
                ty = hit[1] - tag_h - 2 if hit[1] - tag_h - 2 > bar else hit[3] + 2
            placed.append((tx, ty, tx + tw, ty + tag_h))
            cv2.rectangle(image, (tx, ty), (tx + nw + 8, ty + tag_h), color, -1)
            blend_rect(image, tx + nw + 8, ty, tx + tw, ty + tag_h, PANEL, 0.8)
            cv2.putText(image, name, (tx + 4, ty + th + 4), font, 0.5, PANEL, 2, aa)
            cv2.putText(image, detail, (tx + nw + 13, ty + th + 4), font, 0.45, TEXT, 1, aa)

        # Status bar.
        blend_rect(image, 0, 0, w, bar, PANEL, 0.75)
        n = len(people)
        status = f"{n} {'person' if n == 1 else 'people'} in view"
        cv2.putText(image, status, (10, 19), font, 0.55, TEXT, 1, aa)
        x = 10 + cv2.getTextSize(status, font, 0.55, 1)[0][0] + 16
        extra = []
        if self.reid is not None:
            extra.append(f"{len(self.reid)} remembered")
        if self.confirming_boxes:
            extra.append(f"{len(self.confirming_boxes)} confirming")
        for text in extra:
            cv2.putText(image, text, (x, 19), font, 0.45, AMBER if text.endswith("confirming") else MUTED, 1, aa)
            x += cv2.getTextSize(text, font, 0.45, 1)[0][0] + 16
        fps = f"{self.fps:.1f} fps"
        cv2.putText(image, fps, (w - cv2.getTextSize(fps, font, 0.5, 1)[0][0] - 10, 19), font, 0.5, TEXT, 1, aa)
        return image

    def set_track_buffer(self, stamp):
        """Keep ByteTrack's memory of a hidden object equal to stale_timeout seconds.

        ByteTrack counts how long an object has been gone in processed frames (track_buffer),
        but the frame rate differs a lot between the sim, a laptop and the Jetson. Converting
        stale_timeout to frames from the measured rate means an object that comes back within
        stale_timeout keeps its ID on any machine.
        """
        if self.last_processed_stamp is not None:
            dt = stamp - self.last_processed_stamp
            if 0 < dt < 5.0:
                self.fps = 1.0 / dt if self.fps == 0 else 0.8 * self.fps + 0.2 / dt
        self.last_processed_stamp = stamp

        trackers = getattr(getattr(self.model, "predictor", None), "trackers", None)
        if not trackers or self.fps <= 0:
            return
        frames = max(2, round(self.stale_timeout * self.fps))
        for tracker in trackers:
            # The attribute is called max_time_lost in older Ultralytics versions.
            for name in ("max_frames_lost", "max_time_lost"):
                if hasattr(tracker, name):
                    setattr(tracker, name, frames)

    def check_for_stopped_camera(self):
        if self.last_frame_wall is None or not self.last_seen:
            return

        if time.monotonic() - self.last_frame_wall > self.stale_timeout:
            self.remove_all_tracks("no camera frames")

    def remove_all_tracks(self, reason):
        for track_id in sorted(self.last_seen):
            self.get_logger().info(
                f"Object left camera view: ID {track_id} ({reason})"
            )
        self.last_seen.clear()

    def reset_tracker(self):
        # Clear ByteTrack's memory so old IDs cannot come back. IDs restart at 1.
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()
        self.last_processed_stamp = None
        self.display_ids.clear()
        self.hits.clear()
        self.next_display_id = 1
        self.track_features.clear()
        self.since_sample.clear()
        if self.reid is not None:
            self.reid.reset()


def main(args=None):
    rclpy.init(args=args)
    node = YoloCameraNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except cv2.error:   # OpenCV built without window support (headless)
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
