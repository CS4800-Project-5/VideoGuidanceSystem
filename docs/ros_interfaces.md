# ROS 2 Interfaces

`yolo_camera_node.py` publishes its results on these topics so other teams (path planning, logging, analysis) can use them without reading the node's code.

All messages reuse the `header` of the camera image they came from, so `header.stamp` is the image time (camera time on the ZED, sim time in Gazebo, original time in rosbag replay) and `header.frame_id` is the camera frame (on the ZED, its left optical frame). Results are published for every **processed** frame (every frame, unless `process_every` is raised). The node always processes the newest frame, so on a slow computer frames are skipped rather than delayed.

## Published topics

| Topic | Type | Contents |
| --- | --- | --- |
| `/perception/detections` | `vision_msgs/msg/Detection2DArray` | Every box of the target classes (people by default) after duplicate boxes are removed, with or without an ID |
| `/perception/tracks` | `vision_msgs/msg/Detection2DArray` | Only objects with a confirmed ID, with their 3D position when depth is available |
| `/perception/track_events` | `std_msgs/msg/String` (JSON) | One message each time a person enters or leaves the view |
| `/perception/image_annotated` | `sensor_msgs/msg/Image` (`bgr8`) | The operator display (boxes, IDs, distances, status). Only published while something subscribes, at most 10 per second (`annotated_fps`) |
| `/perception/status` | `std_msgs/msg/String` (JSON) | Once a second: frame rate, latency, people in view and remembered, detector, UAV state |

### Subscribed topics

| Parameter | Default | Type |
| --- | --- | --- |
| `camera_topic` | Gazebo camera; `/zed/zed_node/rgb/color/rect/image` on the ZED launches | `sensor_msgs/msg/Image` (any encoding cv_bridge can turn into `bgr8`, e.g. the ZED's `bgra8`) |
| `depth_topic` | none; `/zed/zed_node/depth/depth_registered` on the ZED launches | `sensor_msgs/msg/Image` (`32FC1` meters, or `16UC1` millimeters), aligned with the color image |
| `camera_info_topic` | `auto`: the `camera_info` next to `camera_topic` | `sensor_msgs/msg/CameraInfo`, for 3D positions |

## `/perception/detections` and `/perception/tracks`

Each `Detection2D` in the array is filled in like this:

| Field | Meaning |
| --- | --- |
| `id` | Person ID as a string, such as `"2"`. IDs are stable: the same person keeps their ID while tracked, and gets it back when they return (re-identification by appearance). Empty string on `/perception/detections` for a box without a confirmed ID yet |
| `bbox.center.position.x`, `.y` | Box center in **pixels**, origin at the image's top-left corner |
| `bbox.size_x`, `bbox.size_y` | Box width and height in pixels |
| `results[0].hypothesis.class_id` | Class name: `"person"` by default; other COCO names (`"car"`, ...) when the node's `classes` parameter includes them |
| `results[0].hypothesis.score` | Detection confidence, 0.0 to 1.0 |
| `results[0].pose.pose.position` | `/perception/tracks` only, when depth and camera info are available: the person's torso in **meters** in the camera's optical frame (x right, y down, z forward). All zeros when unknown (e.g. a hole in the stereo depth) |

An empty array means the frame was processed and nobody was detected. If no messages arrive at all, the node is not running or not receiving images.

## `/perception/track_events`

The `data` field is a JSON object:

```json
{"event": "entered", "track_id": 2, "stamp": 412.533, "class": "person", "how": "new"}
{"event": "entered", "track_id": 2, "stamp": 455.100, "class": "person", "how": "reidentified", "similarity": 0.81}
{"event": "left", "track_id": 2, "stamp": 418.012, "class": "person", "reason": "unseen for 3.1s"}
```

| Key | Meaning |
| --- | --- |
| `event` | `"entered"` or `"left"` |
| `track_id` | Integer person ID |
| `stamp` | Image time of the event, in seconds |
| `class` | Class name (`"person"`, ...) |
| `how` | Only on `entered`. `"new"` (first time seen), `"reidentified"` (recognized by appearance), `"late"` (first got a new ID, then recognized within a few seconds: that new ID gets a `left` event with reason `same person as ID N`), `"nearby"` (found again where they were lost a moment before), `"tracker"` (the tracker found them again) |
| `similarity` | Appearance similarity, 0 to 1: for `reidentified` / `late`, to the person recognized; for `new`, to the most similar remembered person (who was not similar enough) |
| `reason` | Only on `left`. `"unseen for N s"` (stale timeout), `"no camera frames"` (camera stopped), `"stream restarted"` (sim reset or rosbag looped), or `"same person as ID N"` (merged, see `late`) |

## `/perception/status`

```json
{"camera_ok": true, "fps": 14.8, "in_view": 3, "remembered": 7, "detector": "yolo11s TensorRT FP16 on GPU", "latency_ms": 38.2,
 "uav": "UAV armed OFFBOARD, at (1.0, 2.0, 5.0) m, heading 90°"}
```

`uav` is only there when the node reads MAVROS (`uav:=true`, or `mavros:=true` in the simulation); it says `no UAV data` while MAVROS sends nothing. The UAV's own pose is not republished: subscribe to `/mavros/local_position/pose`.

## CSV log

The node also writes every detection and event to a CSV file (`log_csv`, default `~/yolo_tracking_log.csv`; on the Jetson, `yolo_tracking_log.csv` in the repo folder), one row per tracked object per frame: image time, ID, class, confidence, box, 3D position (`x_m`, `y_m`, `z_m`), the UAV pose (`uav_x`, `uav_y`, `uav_z`, `uav_yaw`), processing time, and for events the decision (`new`, `reidentified 0.812`, `unseen for 3.2s`, ...). `evaluate_tracking.py` turns it into a performance report.

## Web dashboard

With `web_port` set (8080 on the ZED launches), the node also serves a live dashboard at `http://<computer-ip>:8080`: the annotated video, who is in view and remembered, and the event log. `GET /stats.json` returns the same data as JSON, `GET /snapshot.jpg` the current frame, `GET /stream.mjpg` the video stream.

## Examples

```bash
source /opt/ros/humble/setup.bash
ros2 topic list | grep perception
ros2 topic echo /perception/tracks
ros2 topic echo /perception/track_events
ros2 run rqt_image_view rqt_image_view /perception/image_annotated
```

Minimal Python subscriber:

```python
from vision_msgs.msg import Detection2DArray

def on_tracks(msg):
    for d in msg.detections:
        c = d.bbox.center.position
        h = d.results[0].hypothesis
        p = d.results[0].pose.pose.position
        where = f", {p.z:.1f} m ahead, {p.x:+.1f} m to the side" if p.z > 0 else ""
        print(f"ID {d.id}: {h.class_id} {h.score:.2f} at pixel ({c.x:.0f}, {c.y:.0f}){where}")

node.create_subscription(Detection2DArray, "/perception/tracks", on_tracks, 10)
```
