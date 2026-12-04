#!/usr/bin/env python3
"""ROS 2 perception node: detects people in the camera feed, gives each one a stable ID, recognizes
people who come back, measures their distance with the ZED's depth, and publishes the results.

    camera image (+ depth, + camera_info)  ->  pipeline.py  ->  /perception/* topics
                                                            ->  OpenCV window and web dashboard

Runs the same on the Jetson Orin Nano (TensorRT on the GPU, launched by jetson.launch.py), on a
laptop with the ZED over USB (zed.launch.py) and in the Gazebo simulation (sim.launch.py). Tracking
is BoT-SORT only (the camera is always moving); the launch files set the camera and model.

Also reads the UAV's pose and state from PX4 through MAVROS (uav_state.py), and logs every
detection and event to a CSV file (tracking_logger.py) for evaluate_tracking.py and the tests.

Published topics (docs/ros_interfaces.md has the message contents):
    /perception/detections       vision_msgs/Detection2DArray  every person box after cleanup
    /perception/tracks           vision_msgs/Detection2DArray  people with an ID, 3D position if depth
    /perception/track_events     std_msgs/String (JSON)        someone entered / left the view
    /perception/image_annotated  sensor_msgs/Image             the operator display (when subscribed)
    /perception/status           std_msgs/String (JSON)        frame rate, latency, counts, once a second

Processing runs in the main thread on the newest frame only (older frames are skipped rather than
queued), so the output never lags behind the camera, however slow the computer is.
"""

import json
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from cv_bridge import CvBridge  # noqa: E402
from rcl_interfaces.msg import ParameterDescriptor  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.time import Time  # noqa: E402
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image  # noqa: E402
from std_msgs.msg import String  # noqa: E402

try:
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
    HAVE_VISION_MSGS = True
except ImportError:   # sudo apt install ros-humble-vision-msgs
    HAVE_VISION_MSGS = False

try:
    from tf2_ros import Buffer, TransformListener
except ImportError:   # no world positions without tf2 (sudo apt install ros-humble-tf2-ros-py)
    Buffer = TransformListener = None

from display import Display  # noqa: E402
from pipeline import Pipeline, PipelineConfig  # noqa: E402
from uav_state import UavState  # noqa: E402

# Default camera: the Gazebo simulation. The ZED launch files set camera_topic and depth_topic.
CAMERA_TOPIC = "/world/default/model/x500_mono_cam_0/link/camera_link/sensor/camera/image"

# camera_topic:=auto finds the ZED wrapper's color image under any camera name, for every wrapper
# version: 5.1+ names it rgb/color/rect/image, older ones rgb/image_rect_color.
COLOR_SUFFIXES = ["rgb/color/rect/image", "rgb/image_rect_color", "left/color/rect/image", "left/image_rect_color"]
DEPTH_SUFFIX = "depth/depth_registered"

TOPIC_DETECTIONS = "/perception/detections"
TOPIC_TRACKS = "/perception/tracks"
TOPIC_EVENTS = "/perception/track_events"
TOPIC_ANNOTATED = "/perception/image_annotated"
TOPIC_STATUS = "/perception/status"


def _key(stamp):
    return (stamp.sec, stamp.nanosec)


def _seconds(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class YoloCameraNode(Node):
    def __init__(self):
        super().__init__("yolo_camera_node")
        self.bridge = CvBridge()
        num = ParameterDescriptor(dynamic_typing=True)   # accept "5" as well as "5.0"
        p = lambda name, default, desc=None: (   # noqa: E731
            self.declare_parameter(name, default, desc).value if desc else self.declare_parameter(name, default).value)

        # ---- Camera input ----
        # Color image. "auto" = find the ZED wrapper's color image, whatever the camera's name and
        # the wrapper's version (for a ZED that someone else started).
        self.want_camera = p("camera_topic", CAMERA_TOPIC)
        # Depth in meters, pixel-aligned with the color image (ZED: depth/depth_registered).
        # Empty = no depth (the simulation camera): no distances. "auto" = next to the color image.
        self.want_depth = p("depth_topic", "")
        # Camera calibration for 3D positions. "auto" = the camera_info next to camera_topic.
        self.want_info = p("camera_info_topic", "auto")
        # "sensor_data" (best effort) for Gazebo; "reliable" for the ZED, whose large images get
        # dropped whole over best effort between processes.
        camera_qos = p("camera_qos", "sensor_data")
        self.camera_topic = None   # set once subscribed
        self.depth_topic = ""
        self.camera_info_topic = None
        # Process one out of every `process_every` frames. BoT-SORT follows a moving camera best
        # when it sees every frame.
        self.process_every = max(1, int(p("process_every", 1)))
        # Fixed TF frame (e.g. "map" or "odom") that TF connects to the camera's frame. With it,
        # re-identification rules out remembered people who were last seen too far away to have
        # walked to a new track (reid_max_speed). Empty = off (appearance only).
        self.world_frame = p("world_frame", "")
        self.tf_buffer = None
        self.tf_warned = False
        if self.world_frame:
            if Buffer is None:
                self.get_logger().warn("tf2_ros is not installed, so world_frame is ignored")
            else:
                self.tf_buffer = Buffer()
                self.tf_listener = TransformListener(self.tf_buffer, self)

        # ---- Perception (pipeline.py) ----
        cfg = PipelineConfig(
            model=p("model", "yolov8n.pt"),
            device=p("device", "auto"),
            engine=str(p("engine", "auto")),
            imgsz=int(p("imgsz", 320)),
            # Detections below this are dropped. BoT-SORT uses weak ones (down to its
            # track_low_thresh) only to keep following people it already tracks.
            conf=float(p("conf", 0.1, num)),
            iou=float(p("iou", 0.6, num)),
            dedup=bool(p("dedup", True)),
            # Classes to detect and track, by YOLO's (COCO) names: -p classes:="[person, car]".
            # Re-identification by appearance is for people only.
            classes=tuple(p("classes", ["person"])),
            tracker=p("tracker", os.path.join(HERE, "botsort_jetson.yaml")),
            tracker_reid=str(p("tracker_reid", "auto")),
            min_hits=int(p("min_hits", 3)),
            stale_timeout=float(p("stale_timeout", 3.0, num)),
            reid=bool(p("reid", True)),
            # OSNet weights; empty = by device: osnet_ibn_x1_0 on a GPU, osnet_x0_5 on a CPU.
            reid_model=p("reid_model", ""),
            reid_threshold=float(p("reid_threshold", -1.0, num)),
            reid_memory=float(p("reid_memory", 0.0, num)),
            reid_every=int(p("reid_every", 5)),
            reid_min_conf=float(p("reid_min_conf", 0.3, num)),
            reid_max_speed=float(p("reid_max_speed", 3.0, num)),
        )
        self.stale_timeout = cfg.stale_timeout
        self.pipeline = Pipeline(cfg, logger=self.get_logger())

        # ---- Output ----
        self.publish_annotated = bool(p("publish_annotated", True))
        self.annotated_fps = float(p("annotated_fps", 10.0, num))
        self.status_period = float(p("status_period", 5.0, num))
        self.display = Display(
            window=bool(p("show_window", True)),
            web_port=int(p("web_port", 0)),
            web_fps=float(p("web_fps", 15.0, num)),
            ui_height=int(p("ui_height", 720)),
            title="VideoGuidanceSystem (H for keys)",
            logger=self.get_logger(),
        )
        # CSV log of every detection and event, for evaluate_tracking.py and the tests.
        # Empty = off.
        log_csv = p("log_csv", "~/yolo_tracking_log.csv")
        self.csv = None
        if log_csv:
            from tracking_logger import TrackingLogger
            self.csv = TrackingLogger(log_csv)
            self.get_logger().info(f"Logging detections and events to {self.csv.log_path}")

        # ---- UAV pose and state from PX4 through MAVROS (uav_state.py) ----
        # uav:=false = don't read MAVROS (e.g. the ZED on a laptop, where there is no drone).
        self.uav = None
        mavros_ns = p("mavros_ns", "/mavros")
        if bool(p("uav", True)) and mavros_ns:
            self.uav = UavState(
                self, mavros_ns,
                # Seconds without a pose/state message before it counts as missing.
                stale_after=float(p("uav_timeout", 1.0, num)),
                # Publish the UAV pose to TF (map -> base_link). Off when something else (e.g. the
                # ZED wrapper's positional tracking) already publishes that TF.
                publish_tf=bool(p("uav_publish_tf", False)),
            )
            self.create_timer(0.5, self.uav.check)

        self.pub_detections = self.pub_tracks = None
        if HAVE_VISION_MSGS:
            self.pub_detections = self.create_publisher(Detection2DArray, TOPIC_DETECTIONS, 10)
            self.pub_tracks = self.create_publisher(Detection2DArray, TOPIC_TRACKS, 10)
        else:
            self.get_logger().warn("vision_msgs is not installed, so /perception/detections and "
                                   "/perception/tracks are off: sudo apt install ros-humble-vision-msgs")
        self.pub_events = self.create_publisher(String, TOPIC_EVENTS, 10)
        self.pub_status = self.create_publisher(String, TOPIC_STATUS, 10)
        self.pub_annotated = self.create_publisher(Image, TOPIC_ANNOTATED, qos_profile_sensor_data)

        # ---- Input state, shared with the subscription callbacks (executor thread) ----
        self.cond = threading.Condition()
        self.latest = None                # newest color message waiting to be processed
        self.depths = {}                  # stamp -> depth message (last few)
        self.last_depth_wall = None
        self.intrinsics = None            # (fx, fy, cx, cy, width, height)
        self.frame_count = 0
        self.last_stamp = None
        self.last_frame_wall = None
        self.restart = False
        self.frames_in = 0

        if camera_qos == "reliable":
            self.qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        else:
            self.qos = qos_profile_sensor_data
        self.reid_on = cfg.reid

        self.last_status_log = time.monotonic()
        self.last_status_pub = 0.0
        self.last_annotated = 0.0
        self.waiting_logged = False
        self.started = time.monotonic()
        self.last_search_log = 0.0
        if self.want_camera == "auto":
            self.get_logger().info("Looking for the ZED's color image topic...")
            self.search_timer = self.create_timer(1.0, self.find_camera)
        else:
            self.subscribe(self.want_camera, self._depth_next_to(self.want_camera, set()))

    # ------------------------------------------------------------------ camera topics
    def _depth_next_to(self, color_topic, topics):
        if self.want_depth != "auto":
            return self.want_depth
        for suffix in COLOR_SUFFIXES:
            if color_topic.endswith("/" + suffix):
                depth = color_topic[: -len(suffix)] + DEPTH_SUFFIX
                return depth if not topics or depth in topics else ""
        return ""

    def find_camera(self):
        """camera_topic:=auto: subscribe to the first ZED color image that is being published."""
        topics = {name for name, types in self.get_topic_names_and_types() if "sensor_msgs/msg/Image" in types}
        for suffix in COLOR_SUFFIXES:
            found = sorted((t for t in topics if t.endswith("/" + suffix)), key=lambda t: ("zed" not in t, t))
            if found:
                self.search_timer.cancel()
                self.subscribe(found[0], self._depth_next_to(found[0], topics))
                return
        now = time.monotonic()
        if now - self.started > 8 and now - self.last_search_log > 10:
            self.last_search_log = now
            others = sorted(t for t in topics if t != TOPIC_ANNOTATED)
            self.get_logger().warn(
                "No ZED color image topic yet. Is the camera running? "
                + (f"Image topics that exist: {', '.join(others)} (pick one with camera_topic:=...)"
                   if others else "No image topics exist at all."))

    def subscribe(self, color_topic, depth_topic):
        self.camera_topic = color_topic
        self.depth_topic = depth_topic or ""
        info = self.want_info
        if info == "auto":
            info = color_topic.rsplit("/", 1)[0] + "/camera_info"
        self.camera_info_topic = info
        self.create_subscription(Image, color_topic, self.on_color, self.qos)
        if self.depth_topic:
            self.create_subscription(Image, self.depth_topic, self.on_depth, self.qos)
        self.create_subscription(CameraInfo, info, self.on_info, qos_profile_sensor_data)
        self.get_logger().info(
            f"Perception node ready on {color_topic}"
            + (f", depth {self.depth_topic}" if self.depth_topic else ", no depth (no distances)")
            + f". {self.pipeline.describe()}. People keep their ID for {self.stale_timeout:.1f}s out of view"
            + (" (and are recognized by appearance after that)" if self.reid_on else "") + ".")

    # ------------------------------------------------------------------ callbacks
    def on_color(self, msg):
        stamp = _seconds(msg.header.stamp)
        with self.cond:
            if self.last_stamp is not None and stamp < self.last_stamp - 1.0:
                self.restart = True   # rosbag looped or the simulation was reset
            self.last_stamp = stamp
            self.last_frame_wall = time.monotonic()
            self.frames_in += 1
            self.frame_count += 1
            if self.frame_count % self.process_every:
                return
            self.latest = msg
            self.cond.notify_all()

    def on_depth(self, msg):
        with self.cond:
            self.last_depth_wall = time.monotonic()
            self.depths[_key(msg.header.stamp)] = msg
            while len(self.depths) > 6:
                self.depths.pop(next(iter(self.depths)))
            self.cond.notify_all()

    def on_info(self, msg):
        k = msg.k
        if k[0] > 0:
            self.intrinsics = (k[0], k[4], k[2], k[5], msg.width, msg.height)

    # ------------------------------------------------------------------ main loop
    def next_frame(self, timeout=0.1):
        """The newest color frame and its depth frame (same timestamp), or None."""
        with self.cond:
            if self.latest is None:
                self.cond.wait(timeout)
            if self.latest is None:
                return None
            color, self.latest = self.latest, None
            if not self.depth_topic:
                return color, None
            key = _key(color.header.stamp)
            depth_alive = self.last_depth_wall is not None and time.monotonic() - self.last_depth_wall < 1.0
            deadline = time.monotonic() + 0.1
            while depth_alive and key not in self.depths and time.monotonic() < deadline:
                self.cond.wait(0.02)
            depth = self.depths.get(key)
            if depth is None and self.depths:
                # Not the same stamp: accept the closest one if it is within 50 ms.
                t = _seconds(color.header.stamp)
                near = min(self.depths.values(), key=lambda m: abs(_seconds(m.header.stamp) - t))
                if abs(_seconds(near.header.stamp) - t) < 0.05:
                    depth = near
            return color, depth

    def run(self):
        while rclpy.ok():
            if self.restart:
                self.restart = False
                self.get_logger().warn("Image time went backwards (rosbag loop or sim reset): starting over")
                self.handle_events(self.pipeline.remove_all(self.last_stamp or 0.0, "stream restarted"), None)
                self.pipeline.reset()
            item = self.next_frame()
            if item is None:
                if self.idle() == "quit":
                    return
                continue
            if self.process(*item) == "quit":
                return

    def idle(self):
        now = time.monotonic()
        camera_ok = self.last_frame_wall is not None and now - self.last_frame_wall < 2.0
        if (self.camera_topic and self.last_frame_wall is None and not self.waiting_logged
                and now - self.last_status_log > 5):
            images = sorted(name for name, types in self.get_topic_names_and_types()
                            if "sensor_msgs/msg/Image" in types and name != TOPIC_ANNOTATED)
            self.get_logger().warn(
                f"No images on {self.camera_topic} yet. Is the camera running? "
                + (f"Image topics that exist: {', '.join(images)} (set camera_topic:=...)" if images
                   else "No image topics exist at all."))
            self.waiting_logged = True
        # Camera stopped: nobody can be seen, so everyone leaves after stale_timeout.
        if (self.last_frame_wall is not None and now - self.last_frame_wall > self.stale_timeout
                and self.pipeline.identity.in_view):
            self.handle_events(self.pipeline.remove_all(self.last_stamp, "no camera frames"), None)
        self.publish_status(camera_ok)
        return self.display.idle(camera_ok=camera_ok, camera=self.camera_text(camera_ok))

    def camera_text(self, ok=True):
        if not self.camera_topic:
            return "looking for the camera"
        if not ok:
            return "no frames"
        return f"{self.camera_topic.split('/zed_node/')[-1] if '/zed_node/' in self.camera_topic else 'sim camera'}"

    def process(self, color_msg, depth_msg):
        t0 = time.perf_counter()
        try:
            frame = self.bridge.imgmsg_to_cv2(color_msg, desired_encoding="bgr8")
            depth = None
            if depth_msg is not None:
                depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
                if depth.dtype == np.uint16:      # millimeters (openni_depth_mode) -> meters
                    depth = depth.astype(np.float32) / 1000.0
                if depth.shape[:2] != frame.shape[:2]:
                    depth = cv2.resize(depth, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            intrinsics = None
            if self.intrinsics is not None:
                fx, fy, cx, cy, w, h = self.intrinsics
                sx = frame.shape[1] / w if w else 1.0
                sy = frame.shape[0] / h if h else 1.0
                intrinsics = (fx * sx, fy * sy, cx * sx, cy * sy)

            stamp = _seconds(color_msg.header.stamp)
            to_world = (lambda pos: self.to_world(color_msg.header, pos)) if self.tf_buffer else None
            result = self.pipeline.process(frame, stamp, depth=depth, intrinsics=intrinsics,
                                           to_world=to_world)
        except Exception as error:   # keep running on a bad frame, but say why
            self.get_logger().error(f"Image processing error: {error}")
            if self.csv:
                self.csv.log_processing_error(self.frame_count, error)
            return None

        latency = (time.perf_counter() - t0) * 1000
        self.handle_events(result.events, result)
        self.publish_detections(result, color_msg.header)
        if self.csv:
            total = result.timings.get("total", 0.0)
            uav_pose = self.uav.current_pose() if self.uav is not None else None
            for person in result.people:
                self.csv.log_detection(self.frame_count, person.person_id,
                                       self.pipeline.detector.class_id(person.label), person.label,
                                       person.confidence, person.box, total, stamp=stamp,
                                       position=person.position, uav_pose=uav_pose)
            if not result.people:
                self.csv.log_frame_without_detections(self.frame_count, total, stamp=stamp,
                                                      uav_pose=uav_pose)

        want_topic = (self.publish_annotated and self.pub_annotated.get_subscription_count() > 0
                      and time.monotonic() - self.last_annotated >= 1.0 / max(0.1, self.annotated_fps))
        image, action = self.display.show(
            frame, result, self.pipeline.identity, depth=depth, backend=self.pipeline.detector.describe(),
            camera=self.camera_text(), latency_ms=latency, render=want_topic)
        if want_topic and image is not None:
            out = self.bridge.cv2_to_imgmsg(image, encoding="bgr8")
            out.header = color_msg.header
            self.pub_annotated.publish(out)
            self.last_annotated = time.monotonic()
        self.log_status(result, latency)
        self.publish_status(True, result, latency)
        return action

    # ------------------------------------------------------------------ output
    def handle_events(self, events, result):
        for event in events:
            verb = "entered" if event.kind == "entered" else "left"
            self.get_logger().info(f"Object {verb} camera view: ID {event.person_id} ({event.describe()})")
            self.pub_events.publish(String(data=json.dumps(event.as_dict())))
            self.display.event(event)
            if self.csv:
                detail = event.reason if event.kind == "left" else event.how
                if event.kind == "entered" and event.score is not None and event.how in ("reidentified", "late"):
                    detail = f"{event.how} {event.score:.3f}"
                self.csv.log_tracking_event(self.frame_count, verb, event.person_id,
                                            result.timings.get("total", 0.0) if result else "",
                                            stamp=event.stamp, detail=detail)

    def publish_detections(self, result, header):
        if not HAVE_VISION_MSGS:
            return
        detections = Detection2DArray(header=header)
        tracks = Detection2DArray(header=header)
        for box, conf, pid, label in result.detections:
            detections.detections.append(self._detection(header, box, conf, pid, label=label))
        for person in result.people:
            tracks.detections.append(self._detection(header, person.box, person.confidence, person.person_id,
                                                     person.position, person.label))
        # Published for every processed frame, even when empty, so subscribers can tell
        # "nobody in view" from "node not running".
        self.pub_detections.publish(detections)
        self.pub_tracks.publish(tracks)

    @staticmethod
    def _detection(header, box, conf, pid, position=None, label="person"):
        d = Detection2D(header=header)
        d.id = "" if pid is None else str(pid)
        x1, y1, x2, y2 = box
        center = d.bbox.center
        if hasattr(center, "position"):   # vision_msgs 4.x (Humble)
            center.position.x, center.position.y = float((x1 + x2) / 2), float((y1 + y2) / 2)
        else:                             # older vision_msgs
            center.x, center.y = float((x1 + x2) / 2), float((y1 + y2) / 2)
        d.bbox.size_x, d.bbox.size_y = float(x2 - x1), float(y2 - y1)
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = label
        hyp.hypothesis.score = float(conf)
        if position is not None:   # meters, camera optical frame (x right, y down, z forward)
            hyp.pose.pose.position.x, hyp.pose.pose.position.y, hyp.pose.pose.position.z = map(float, position)
            hyp.pose.pose.orientation.w = 1.0
        d.results.append(hyp)
        return d

    def publish_status(self, camera_ok, result=None, latency=None):
        now = time.monotonic()
        if now - self.last_status_pub < 1.0:
            return
        self.last_status_pub = now
        identity = self.pipeline.identity
        status = dict(camera_ok=camera_ok, fps=round(self.pipeline.fps, 2), in_view=len(identity.in_view),
                      remembered=len(identity.people), detector=self.pipeline.detector.describe())
        if latency is not None:
            status["latency_ms"] = round(latency, 1)
        if self.uav is not None:
            status["uav"] = self.uav.summary()
        self.pub_status.publish(String(data=json.dumps(status)))

    def log_status(self, result, latency):
        """Every status_period seconds: what each stage sees, which shows where a visible person
        gets lost (YOLO missed them, or they are still being confirmed)."""
        now = time.monotonic()
        if self.status_period <= 0 or now - self.last_status_log < self.status_period:
            return
        self.last_status_log = now
        t = result.timings
        self.get_logger().info(
            f"Status: YOLO {result.raw_detections} boxes ({result.duplicates_removed} duplicates removed) "
            f"-> {len(result.people)} people with an ID, {len(result.pending)} being confirmed; "
            f"{len(self.pipeline.identity.people)} remembered. {self.pipeline.fps:.1f} fps, {latency:.0f} ms "
            f"(detect {t.get('detect', 0):.0f}, features {t.get('features', 0):.0f}, "
            f"track {t.get('track', 0):.0f}, identity {t.get('identity', 0):.0f})"
            + (f"; {self.uav.summary()}" if self.uav is not None else ""))

    def to_world(self, header, position):
        """A camera-frame position in world_frame (via TF), or None if unknown."""
        if self.tf_buffer is None or position is None or not header.frame_id:
            return None
        try:
            try:
                t = self.tf_buffer.lookup_transform(self.world_frame, header.frame_id,
                                                    Time.from_msg(header.stamp))
            except Exception:
                # The image may be newer than the last transform: use the latest one.
                t = self.tf_buffer.lookup_transform(self.world_frame, header.frame_id, Time(),
                                                    timeout=Duration(seconds=0))
        except Exception as error:
            if not self.tf_warned:
                self.tf_warned = True
                self.get_logger().warn(f"No transform {header.frame_id} -> {self.world_frame} ({error}); "
                                       "re-ID matches on appearance only until there is one")
            return None
        q, tr = t.transform.rotation, t.transform.translation
        # Rotate the point by the quaternion (v' = v + 2w(q x v) + 2 q x (q x v)), then translate.
        v = np.array(position, float)
        u = np.array([q.x, q.y, q.z])
        c = np.cross(u, v)
        v = v + 2 * q.w * c + 2 * np.cross(u, c)
        return (v[0] + tr.x, v[1] + tr.y, v[2] + tr.z)

    def close(self):
        self.display.close()
        if self.csv:
            self.csv.close()


def main(args=None):
    rclpy.init(args=args)
    node = YoloCameraNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    def spin():
        try:
            executor.spin()
        except Exception:   # ExternalShutdownException on Ctrl+C: expected
            pass

    spinner = threading.Thread(target=spin, daemon=True)
    spinner.start()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
