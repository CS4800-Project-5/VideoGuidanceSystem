# VideoGuidanceSystem: UAV Perception System

**CS 4800 Software Engineering, Fall 2026, Project Team 5**

A ROS 2 perception component for a PX4 drone. It detects people in the drone's camera feed and keeps a consistent ID on each person as they move, leave the view, are hidden, or come back later (recognized by appearance). It runs on the drone's Jetson Orin Nano with a ZED stereo camera (GPU, TensorRT, distance and 3D position from depth), on a laptop with the ZED over USB, and in the PX4 + Gazebo simulation.

- **Repository:** https://github.com/CS4800-Project-5/VideoGuidanceSystem
- **Project board:** _TODO: add the GitHub Projects / Jira board link_
- **Assignment specs:** [Project #5: UAV Perception System](docs/CS_4800_proj_5.pdf) · [Assignment #3: Agile Development](docs/CS_4800_agile_development.pdf)

## Product goal

Develop a ROS 2 perception component that detects objects of interest in a simulated UAV camera feed and maintains their identities across successive observations.

## Intended users

- **UAV operators**, who need to tell individual objects apart and follow them over time.
- **Other teams on the autonomous drone project** (such as path planning), who will use the published detections and tracks.

## Team

| Role | Member |
| --- | --- |
| Product Owner | _TODO_ |
| Scrum Master | _TODO_ |
| Developers | _TODO_ |

The Product Owner and Scrum Master roles may rotate between sprints.

## Target hardware

| Component | Details |
| --- | --- |
| Onboard computer | [NVIDIA Jetson Orin Nano Super Developer Kit](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/nano-super-developer-kit/): ARM64 with an NVIDIA GPU; JetPack 6 is based on Ubuntu 22.04, which matches ROS 2 Humble |
| Camera | Stereolabs ZED stereo camera (RGB + depth): [ZED SDK](https://www.stereolabs.com/developers/release) |
| ROS 2 camera driver | [zed-ros2-wrapper](https://github.com/stereolabs/zed-ros2-wrapper) |

See [Jetson Orin Nano + ZED (the drone)](#jetson-orin-nano--zed-the-drone) for setup and use. The same node also runs in the simulation and on a laptop.

## How it works

```
camera image (+ depth + camera_info)        ZED wrapper on the Jetson / zed_usb on a laptop / Gazebo
        │
        ▼
yolo_camera_node.py  (ROS 2 wrapper; processes the newest frame, never a backlog)
  └─ pipeline.py
       ├─ detector.py      YOLO person detection: TensorRT FP16 on the Jetson, CUDA or CPU elsewhere
       ├─ geometry.py      removes duplicate boxes on one person (part-of-body boxes, merged boxes),
       │                   using depth to keep people standing behind each other apart
       ├─ reidentifier.py  OSNet appearance fingerprints (GPU, FP16)
       ├─ tracking.py      BoT-SORT: motion + camera-motion compensation + appearance
       └─ identity.py      stable person IDs 1, 2, 3...: re-identification with no time limit,
                           late correction, drift guard; entered / left events
        │
        ├─► /perception/detections, /tracks (with 3D position), /track_events, /status, /image_annotated
        ├─► CSV log (tracking_logger.py) for evaluate_tracking.py and the automated tests
        └─► display.py: OpenCV window (visualizer.py) and web dashboard (web_ui.py, port 8080)

uav_state.py: the UAV's pose and state from PX4 through MAVROS (status, CSV, optional TF)
```

The camera is always moving (handheld in tests, on the drone in flight), so tracking is BoT-SORT
only: it estimates the camera's own motion from the background and corrects for it.

| File | Purpose |
| --- | --- |
| `jetson.launch.py` | **The drone:** perception node with TensorRT on the ZED (uses a running ZED, or starts it), web dashboard, optional rosbag. |
| `setup_jetson.sh` | Prepares the repo on the (already set up) Jetson: no sudo, adds only files inside the repo folder (Python environment, TensorRT engine, OSNet weights, settings). `--check` only reports. |
| `run_jetson.sh` | Starts `jetson.launch.py` with the setup files `setup_jetson.sh` found. |
| `zed_params_vgs.yaml` | ZED wrapper settings, used only when our launch starts the ZED (640x360 color + neural depth, everything else off). |
| `yolo_camera_node.py` | ROS 2 node: subscriptions, publishers, events, status. |
| `pipeline.py` | The whole per-frame pipeline without ROS (detector, duplicate removal, tracker, identity, 3D positions). |
| `detector.py` | YOLO on TensorRT / CUDA / CPU; builds TensorRT engines. |
| `geometry.py` | Box math, torso depth, duplicate-box suppression. |
| `tracking.py` | Drives Ultralytics' BoT-SORT directly, with appearance features. |
| `identity.py` | Stable person IDs, re-identification decisions, enter / leave events. |
| `reidentifier.py` | Appearance models (OSNet, clothing colors) and the memory of what each person looks like. |
| `osnet.py` | OSNet person re-identification network, from [torchreid](https://github.com/KaiyangZhou/deep-person-reid) (MIT). |
| `visualizer.py`, `display.py`, `web_ui.py` | Operator display, OpenCV window with keyboard shortcuts, and the web dashboard. |
| `run_video.py` | Runs the pipeline on a video file or webcam, without ROS: for testing and tuning on any computer. |
| `botsort_jetson.yaml` | BoT-SORT settings for the real camera (Jetson and laptop). |
| `sim.launch.py` | Starts PX4 + Gazebo, the image bridge, the node, and optionally MAVROS, QGroundControl, a raw camera viewer, and rosbag recording. |
| `botsort_sim.yaml` | Tracker settings for the simulation. |
| `scenario.py` | Repeatable Gazebo test scenarios (entry/exit and occlusion) driven by the `gz` CLI. |
| `zed.launch.py`, `setup_zed.sh` | The real ZED on a laptop without an NVIDIA GPU, and its setup (`zed-demo` command). |
| `compare_models.py` | Compares YOLO models and input sizes on a recorded rosbag. |
| `tracking_logger.py` | CSV log of detections and events, with image time, 3D position and the UAV pose (`log_csv`). |
| `uav_state.py` | Reads the UAV's pose and state (armed, flight mode) from PX4 through MAVROS; optionally publishes the pose to TF. |
| `evaluate_tracking.py` | Performance report from the CSV log: frame rate, latency, detection rate, IDs per real person, track continuity ([Measuring performance](#measuring-performance)). |
| `scenario_test.py` | Automated simulation test: runs the Gazebo scenarios, checks the logged events and IDs, and measures detection accuracy ([Automated tests](#automated-tests)). |
| `replay_test.py` | Replays a recorded rosbag through the node and checks the performance report against limits. |
| `tests/` | Unit tests for duplicate-box removal and ID decisions. |
| `webcam_publisher.py` | Publishes a laptop webcam on `/webcam/image_raw` for quick tracking tests (`camera_topic:=/webcam/image_raw`). |
| `measuring_feature.py`, `stale_track_manager.py`, `run_camera_sim.sh` | Earlier team prototypes: accuracy measurement, stale-track handling, and a camera-simulation start script. |
| [`docs/ros_interfaces.md`](docs/ros_interfaces.md) | The published topics and message contents, for other teams. |

## Requirements status

| Core requirement | Status |
| --- | --- |
| Accept camera images through ROS 2 | ✅ Simulation, ZED on a laptop, ZED on the Jetson |
| Obtain UAV pose/state from PX4 through MAVROS | ✅ `uav_state.py` reads pose and state (`mavros:=true` in the sim, `uav:=true` on the drone); in the status log and topic, the CSV, and optionally TF. Missing or late messages only log a warning |
| Detect objects of specified target classes | ✅ `classes` parameter, by YOLO's COCO names (default `[person]`, e.g. `classes:="[person, car]"`); the class is in the topics, events and CSV. Re-identification is for people |
| Bounding box, class label, and confidence per detection | ✅ Published on `/perception/detections` and `/perception/tracks` |
| Assign persistent IDs | ✅ BoT-SORT + identity layer, IDs numbered 1, 2, 3, ... |
| Associate detections with existing tracks across frames | ✅ BoT-SORT with camera-motion compensation and appearance features |
| Handle objects entering and leaving the view | ✅ `entered` / `left` events (log and `/perception/track_events`) |
| Handle temporary loss or occlusion | ✅ Tracker memory = `stale_timeout`; after that, re-identification by appearance with no time limit |
| Remove stale tracks after a configurable period | ✅ `stale_timeout` ROS parameter (default 3.0 s) |
| Publish detections and tracks through documented ROS 2 interfaces | ✅ [`docs/ros_interfaces.md`](docs/ros_interfaces.md) |
| Visualize boxes, classes, confidences, and IDs | ✅ OpenCV window, web dashboard, `/perception/image_annotated` |
| Log detection and tracking results for analysis | ✅ CSV (`log_csv:=...`), ROS logs, rosbag (`record:=true`) |
| Measure performance (accuracy, track continuity, latency, FPS) | ✅ `scenario_test.py` measures detection accuracy against the simulation's ground truth; `evaluate_tracking.py` reports frame rate, latency, IDs per real person and track continuity; live FPS and latency on `/perception/status` |
| Automated tests with repeatable scenarios | ✅ `scenario_test.py` (Gazebo scenarios, checked automatically), `replay_test.py` (recorded rosbags, with limits), `tests/` (duplicate removal and ID decisions) |

## Setup

Runs on **Ubuntu 22.04** with **ROS 2 Humble** and **Gazebo Harmonic**. The launch file expects these in your home directory:

| Path | What it is |
| --- | --- |
| `~/PX4-Autopilot` | PX4 source, built for SITL with Gazebo |
| `~/yolo_ros2_env` | Python virtual environment with `ultralytics` and `opencv-python` |
| `~/yolo_camera_node.py` | Symlink to the node in this repo (step 4) |
| `~/Downloads/QGroundControl-4.4.3.AppImage` | Optional; run `chmod +x` on it once |

### 1. ROS 2 packages

Install ROS 2 Humble (`ros-humble-desktop`), Gazebo Harmonic, and PX4 (built with `make px4_sitl`) first by following their official guides. Then install:

```bash
sudo apt update
sudo apt install ros-humble-ros-gzharmonic ros-humble-image-tools ros-humble-rosbag2 \
                 ros-humble-mavros ros-humble-mavros-extras ros-humble-vision-msgs \
                 ros-humble-tf2-ros-py python3.10-venv
sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh   # only needed for mavros:=true
```

Use `ros-humble-ros-gzharmonic`, **not** `ros-humble-ros-gz`. The plain package is built for Gazebo Fortress and conflicts with Harmonic. It comes from the OSRF apt repo that the Gazebo Harmonic install sets up.

### 2. Python environment for YOLO

```bash
python3 -m venv --system-site-packages ~/yolo_ros2_env
~/yolo_ros2_env/bin/pip install --upgrade pip
# CPU-only PyTorch: the node runs YOLO on the CPU, and this skips a multi-GB CUDA download
~/yolo_ros2_env/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/yolo_ros2_env/bin/pip install ultralytics opencv-python "numpy<2"
```

Keep the `numpy<2` pin. Humble's `cv_bridge` is built against NumPy 1.x, and ultralytics would otherwise install NumPy 2, which breaks it. The `yolov8n.pt` weights and the `lap` package download automatically the first time the node runs.

If `venv` fails with "ensurepip is not available", install `python3.10-venv`, run `rm -rf ~/yolo_ros2_env`, and create the environment again.

### 3. Person model for the test scenarios

```bash
gz fuel download -u https://fuel.gazebosim.org/1.0/OpenRobotics/models/scrubs/2
ls ~/.gz/fuel/fuel.gazebosim.org/openrobotics/models/scrubs/2/model.sdf   # must exist
```

### 4. Link the node into your home directory

`sim.launch.py` runs `~/yolo_camera_node.py`, not the copy in this repo. Symlink it once so your edits take effect:

```bash
ln -sf ~/VideoGuidanceSystem/yolo_camera_node.py ~/yolo_camera_node.py
```

The node follows the symlink and loads its other files (the pipeline modules, tracker settings and model weights) from the repo folder, so link it rather than copying it.

### 5. Check the install

```bash
source /opt/ros/humble/setup.bash
ros2 pkg prefix ros_gz_image          # should print /opt/ros/humble
~/yolo_ros2_env/bin/python -c "import rclpy, cv_bridge, ultralytics, cv2; print('ok')"
```

### Running in a VMware (or other) virtual machine

Gazebo's 3D rendering crashes on VMware's virtual graphics adapter. The Gazebo window opens and closes within a couple of seconds, and Ubuntu shows a crash report for `ruby` or `ros2`. Always launch with software rendering:

```bash
ros2 launch ./sim.launch.py software_render:=true
```

Gazebo then renders on the CPU. It runs slower (a real-time factor around 35% is normal), but it is stable. If the window still closes on a Wayland session, also force X11 for Qt:

```bash
QT_QPA_PLATFORM=xcb ros2 launch ./sim.launch.py software_render:=true
```

Run `systemd-detect-virt` to check whether you are in a VM (it prints `vmware`, `oracle`, and so on, or `none`).

### Troubleshooting

- **`'./sim.launch.py' is not a valid package name`:** you are not in the repo folder. Run `cd ~/VideoGuidanceSystem` first, or pass the full path to the launch file.
- **`PX4 server already running for instance 0`:** a previous run is still alive. Stop it with Ctrl+C in its terminal, or run `pkill -x px4`, then launch again.
- **`Preflight Fail: No connection to the GCS`:** harmless. PX4 is reporting that QGroundControl isn't running. Add `qgc:=true` if you need it.
- **Ubuntu "application has stopped unexpectedly" popups** can be left over from an earlier failed run. Click **Don't send**.

## Usage

```bash
source /opt/ros/humble/setup.bash
cd ~/VideoGuidanceSystem   # ./sim.launch.py is a relative path

# Default: PX4 + Gazebo + image bridge + YOLO node (add software_render:=true in a VM)
ros2 launch ./sim.launch.py

# Optional extras
ros2 launch ./sim.launch.py software_render:=true mavros:=true qgc:=true

# Record the camera feed, logs and results to a rosbag
ros2 launch ./sim.launch.py record:=true bag_name:=object_occlusion_test

# Also read the UAV's pose and state from PX4 (MAVROS)
ros2 launch ./sim.launch.py mavros:=true
```

Launch arguments: `px4`, `yolo`, `mavros`, `qgc`, `viewer`, `record`, `software_render`, `show_window`, `reid` (all `true`/`false`), `bag_name`, `stale_timeout` (seconds, default 3.0) and `classes` (default `[person]`).

The simulation uses the same tracking settings as the ZED (BoT-SORT with camera motion compensation,
every frame, an ID only after 3 frames in a row, re-identification), except that tracking starts at 25%
confidence instead of 40% ([`botsort_sim.yaml`](botsort_sim.yaml)), because YOLO is less confident about
the rendered person and would otherwise never track them. With `mavros:=true` the node also reads the
UAV's pose and state and publishes the pose to TF ([UAV pose and state](#uav-pose-and-state-mavros)).

Every 5 seconds the node logs what each stage sees, for example
`Status: YOLO sees 1 people, best 37% -> tracker follows 1 -> 1 with an ID, 4.2 fps`. If a visible
person gets no box, this shows whether YOLO missed them or the tracker filtered them out
(`status_period:=0` turns it off).

`setup_zed.sh` also adds a `sim-demo` command: `ros2 launch ./sim.launch.py`, plus
`software_render:=true` when it detects a virtual machine (run it again after updating: older versions
passed a `tracker:=botsort` option that no longer exists). Options go after it, for example
`sim-demo record:=true bag_name:=sim_test`.

Ctrl+C stops everything and closes the rosbag cleanly.

## Jetson Orin Nano + ZED (the drone)

The Jetson is already set up (ROS 2, ZED SDK, ZED ROS 2 wrapper) and is also used for other work,
so our code is only **added** to it: nothing is installed system-wide, nothing needs `sudo`, and
nothing outside this repo folder is changed. `jetson.launch.py` uses the ZED if it is already
running (whoever started it), and only starts the ZED wrapper itself if not. The perception node runs
YOLO as a TensorRT FP16 engine, BoT-SORT with OSNet appearance features, and re-identification on the GPU.

**Once, on the Jetson, with internet:**

```bash
git clone https://github.com/CS4800-Project-5/VideoGuidanceSystem.git ~/VideoGuidanceSystem
cd ~/VideoGuidanceSystem
bash setup_jetson.sh --check      # only looks: what is there, what is missing (changes nothing)
bash setup_jetson.sh              # adds what is missing, inside this folder only
```

`setup_jetson.sh` finds the Jetson's ROS 2, ZED wrapper workspace (`~/zed_ws`, `~/ros2_ws`, ...; or
`ZED_WS=/path bash setup_jetson.sh`), TensorRT and PyTorch, and uses them. It adds, all inside the repo
folder: a Python environment `.venv` (it sees the Jetson's own packages and never replaces its PyTorch),
Ultralytics, the YOLO weights and their TensorRT engine (5-15 minutes of GPU time, once), the OSNet
weights (the full-size `osnet_ibn_x1_0`, used on the GPU, and the small `osnet_x0_5` as the fallback), `vision_msgs` built in `.ros_ws` only if it isn't installed, and a small settings file
`.vgs_config`. To remove everything, delete those (or the folder). If something can only be fixed by an
admin (for example PyTorch missing an NVIDIA library), it stops and says exactly what to ask for.

**Run:**

```bash
./run_jetson.sh                                # uses the running ZED, or starts it
./run_jetson.sh start_camera:=false            # never start the ZED: wait for the usual one
./run_jetson.sh record:=true bag_name:=flight1 # also record camera, depth and results
./run_jetson.sh model:=yolo11n.pt              # faster, finds fewer far-away people
./run_jetson.sh uav:=true                      # on the drone: read the UAV pose and state from MAVROS
./run_jetson.sh world_frame:=map               # with the ZED's positional tracking: position-aware re-ID
```

`run_jetson.sh` sources the right setup files (from `.vgs_config`) and runs `ros2 launch ./jetson.launch.py`
with the options you give it. On start, the node prints the web dashboard's address. Open
**http://&lt;jetson-ip&gt;:8080** on any laptop or phone on the same network: live video with IDs and
distances, who is in view, everyone it remembers, and every enter / leave event. With a monitor attached,
the OpenCV window opens too (keys: **H** help, **P** people list, **T** trails, **D** depth overlay,
**R** top-down view, **S** snapshot, **F** fullscreen, **Q** quit). Ctrl+C stops what our launch started,
never a ZED that was already running. Other teams read the results from the
[`/perception/*` topics](docs/ros_interfaces.md); `/perception/tracks` carries each person's 3D position in meters.

| Option | Default | Effect |
| --- | --- | --- |
| `start_camera` | `auto` | `auto`: use a running ZED, else start the wrapper; `false`: always wait for someone else's; `true`: always start it |
| `camera_topic` / `depth_topic` | `auto` | finds the ZED's color and depth images, whatever the camera's name (`/zed/...`, `/zed2i/...`) and wrapper version (`rgb/color/rect/image` or the older `rgb/image_rect_color`) |
| `camera_model` / `camera_fps` | saved by setup / `15` | only used when our launch starts the ZED |
| `model` / `imgsz` | `yolo11s.pt` / `640` | YOLO weights and input size; the matching TensorRT engine (`yolo11s_640_fp16.engine`) is used automatically. For another model: `MODEL=yolo11n.pt bash setup_jetson.sh` builds its engine |
| `reid` / `reid_threshold` | `true` / `-1` (0.65) | re-identification of returning people; lower the threshold if returning people get new IDs, raise it if two people get mixed up |
| `min_hits` | `3` | frames in a row before someone gets an ID |
| `stale_timeout` | `3.0` | seconds out of view before `left` is reported (they are still recognized later) |
| `show_window` | `auto` | OpenCV window if a monitor is attached |
| `web` / `web_port` | `true` / `8080` | web dashboard |
| `classes` | `[person]` | classes to detect and track (YOLO's COCO names), e.g. `classes:="[person, car]"`; re-identification is for people only |
| `uav` | `false` | read the UAV's pose and state from MAVROS (on the drone) |
| `world_frame` | empty (off) | fixed TF frame (`map`, `odom`) for re-ID's position check; needs something publishing TF (the ZED's positional tracking, which `zed_params_vgs.yaml` leaves off, or MAVROS) |
| `log_csv` | `yolo_tracking_log.csv` in the repo folder | CSV of every detection and event, for `evaluate_tracking.py`; e.g. `log_csv:=/home/$USER/flight1.csv` |

**Speed:** the node logs the time each stage takes every 5 seconds, and `/perception/status` has the frame
rate. The Jetson's power mode (`nvpmodel`, `jetson_clocks`) is the professor's setting, so we don't touch
it; if it is slow, check `jtop` and ask whether the fastest mode can be used for flights.

**Troubleshooting**

- *"Looking for the ZED's color image topic..."* and then a list of image topics: the ZED isn't publishing
  (or under an unusual name: pass it with `camera_topic:=...`).
- *"No ZED running... zed_wrapper wasn't found"*: start the ZED the way it is normally started on this
  Jetson, or tell setup where the wrapper workspace is (`ZED_WS=/path bash setup_jetson.sh`).
- *"No TensorRT engine" in the log*: it runs on PyTorch instead (slower); run `bash setup_jetson.sh` again.
- *Re-ID uses "clothing colors"*: the OSNet weights could not be downloaded (Google Drive); see the setup output.
- */perception/detections missing, "vision_msgs is not installed"*: setup couldn't build it; everything else works.

> Not yet tested on the real Jetson. Tested on an x86 Linux machine with real ROS 2 Humble: a simulated
> ZED stream (same encodings and depth format as the wrapper; under `/zed/` with the new topic names and
> under `/zed2i/` with the old ones), an already-running camera being detected, the setup script against a
> simulated "already set up" Jetson, and recorded pedestrian video.

## Detection and tracking quality

Two problems showed up with the real camera: a person who left and came back (or was missed for a few
frames) often got a **new ID**, and a partly hidden person often got **two boxes** (and two IDs).

**Duplicate boxes.** YOLO's own duplicate removal (NMS) only removes boxes that overlap a lot. A box on
part of a person (upper body above a table, legs below a sign) or one box spanning two people overlaps
the real box only a little, so both survive. `geometry.suppress_duplicates` removes a box that lies
mostly inside another one, lines up with it like part of the same body, and (with the ZED) is at the
same distance. The distance check keeps two real people apart when one stands behind the other.
A track that still sits on top of someone who already has an ID never gets an ID itself.

**Keeping IDs.** Several layers, from frame-to-frame up to "seen an hour ago":

1. BoT-SORT gets an OSNet appearance feature for every box (on the GPU), so when two people cross, it
   matches them by how they look as well as where its motion model expects them. It also compensates
   for the camera's own motion, and remembers a hidden person for `stale_timeout` seconds at any frame rate.
2. A new track is compared with everyone remembered who is not in view right now. It waits for a few
   appearance samples (up to 0.7 s) before deciding, instead of deciding from one blurry first frame.
3. A track that appears right where someone was lost a moment ago, at the same distance, is that person,
   unless their appearance clearly says otherwise.
4. Late correction: for 4 seconds after someone gets a new ID, their growing set of samples keeps being
   compared with the people not in view; if it now clearly matches one, the new ID is merged into the old one.
5. Drift guard: samples that suddenly don't look like the person (the tracker followed someone else after
   a crossing) are kept out of their appearance memory, and the ID is corrected if someone else matches.

**Other angles (from above, from behind).** A person seen from a new angle can look unlike every stored
sample. So that their memory covers all sides:

- A new appearance sample is saved at 30% confidence and up (`reid_min_conf`), not only at 50%, so the
  less confident views from above or behind get remembered too.
- When a person's 12 samples are full, the one most like the others is dropped, so the memory keeps a
  spread of angles instead of only the most recent ones.
- A person is scored by their **single most similar sample**, so a view from above matches the sample
  taken from above instead of being averaged with front views.
- On a GPU, re-ID uses the full-size `osnet_ibn_x1_0`, which copes better with new viewpoints and
  lighting (about 10x the CPU time of `osnet_x0_5`, which stays the default on a CPU).
- With `world_frame` set, a remembered person can only be matched if they could have walked from
  where they were last seen (`reid_max_speed`, 3 m/s, plus 1 m for depth noise), so a look-alike
  across the room can't take their ID.

**Measured** on OpenCV's `vtest.avi` (80 s of pedestrians crossing, partly hidden by a lamp post and a sign),
comparing the previous node code on the `zed-camera` branch (run unchanged, with ROS mocked) to the new
pipeline. Same model (`yolo11s.pt`), same settings, CPU, and clothing-color re-ID in both (the OSNet
weights could not be downloaded in the test environment; with OSNet, re-ID should be better still):

| Scenario | Previous code | New pipeline |
| --- | --- | --- |
| Normal (10 fps): different IDs given out | 30 | **24** |
| Normal: frames with two boxes on one person | 4 | **0** |
| Low frame rate (5 fps) + simulated drone shake: IDs given out | 42 | **34** |
| Camera "leaves the room" for 12 s and comes back to the same people: returning people who got their old ID back | 8% | **50%** |
| Same: new IDs given to people who had been seen before | 12 | **4** |

Try it on your own footage, no ROS needed: `~/yolo_ros2_env/bin/python run_video.py clip.mp4`.

## Real ZED camera on a laptop

`zed.launch.py` runs the node on the real Stereolabs ZED plugged into a laptop or VM, without an
NVIDIA GPU. The camera is read by `zed_usb_publisher.py` from another team's repo,
[ArnavSingh121/Proj_1](https://github.com/ArnavSingh121/Proj_1/tree/main/zed_usb) (credit to them;
it is not copied into this repo). It reads the ZED as a plain USB camera, computes depth on the CPU
and publishes the same topics as the ZED ROS 2 wrapper on the Jetson:

| Topic | What |
| --- | --- |
| `/zed/zed_node/rgb/color/rect/image` | Color image (the node's `camera_topic`) |
| `/zed/zed_node/depth/depth_registered` | Depth in meters, pixel-aligned with the color image (`depth_topic`) |

With a depth topic, the node shows each person's distance (median depth over their torso; `? m`
where stereo depth has a hole).

**Setup, once, with internet and the ZED plugged in:**

```bash
cd ~/VideoGuidanceSystem
bash setup_zed.sh
```

It clones Proj_1 to `~/Proj_1` (for the camera code), adds `lap` to `~/yolo_ros2_env` (BoT-SORT
needs it; otherwise it is downloaded on first run), saves the YOLO and both OSNet weights in the repo
folder, saves the camera's factory calibration, turns off USB autosuspend for the ZED, and adds the
`zed-demo` and `sim-demo` commands. After that, no internet is needed.

**Run** (in a new terminal; you can plug the camera in after starting):

```bash
zed-demo                                  # same as: ros2 launch ./zed.launch.py
zed-demo flip:=true                       # camera mounted upside down
zed-demo stale_timeout:=5.0               # people keep their ID for up to 5 s out of view
zed-demo record:=true bag_name:=zed_test  # also record color, depth, /rosout and the results
zed-demo classes:="[person, car]"         # also track cars (re-identification is for people only)
```

In a VM, connect the camera to the VM first (VMware: **VM → Removable Devices → Stereolabs ZED →
Connect**). `zed-demo` keeps ROS 2 on this computer (`ROS_LOCALHOST_ONLY=1`) so other groups' topics
on a shared network don't mix in; run `export ROS_LOCALHOST_ONLY=1` in other terminals to see the
topics, or launch with `localhost_only:=false`.

**IDs through short gaps:** BoT-SORT keeps a hidden person's ID for `track_buffer` processed frames.
The node now sets that from `stale_timeout` and the measured frame rate, so a person who leaves the
view and comes back within `stale_timeout` seconds keeps their ID on any machine (sim, laptop or
Jetson). After longer they are logged as left and come back with a new ID.

**Fewer duplicate IDs with a moving camera:** with a handheld camera at a few frames per second,
ByteTrack loses people every time the camera moves and gives them new IDs (in a 30 s test, 65 IDs for
about 12 people). The ZED launch therefore uses BoT-SORT with camera motion compensation
([`botsort_jetson.yaml`](botsort_jetson.yaml)), passes weak detections to the tracker (`conf:=0.1`) so
partly hidden people stay tracked, and gives a person an ID only after 3 frames in a row
(`min_hits`), so one-frame false detections don't use up IDs. IDs are numbered in order
(1, 2, 3, ...); the tracker's own numbers skip every short-lived candidate. Same test: 23 IDs.

**Recognizing people who come back (re-identification):** the tracker alone remembers someone
only for `stale_timeout` seconds. With re-identification (on in `zed-demo` and `sim-demo`), the node
also remembers what every person looks like, with no time limit, so a person who leaves the view,
or the whole camera leaving the room and coming back, gets their old ID again:

```
Object left camera view: ID 3 (unseen for 3.2s)
...
Object entered camera view: ID 3 (re-identified by appearance, similarity 0.81)
Object entered camera view: ID 7 (new person; most similar remembered: ID 2 at 0.48, needs 0.65)
```

How it works ([`reidentifier.py`](reidentifier.py), based on Angel's re-ID in `angel-branch`):

1. While a new track is being confirmed (`min_hits` frames), each crop of the person goes through
   **OSNet**, a small network trained to recognize the same person across cameras and angles
   (`osnet_x0_5`, trained on MSMT17). Each crop becomes a 512-number appearance "fingerprint".
2. When the track is confirmed, the average fingerprint is compared with every remembered person
   who is **not in view right now** (so two people in view never share an ID). The best match
   above `reid_threshold`, clearly better than the second best, gets that person's ID back;
   otherwise the person gets a new ID.
3. Every 5 frames, a new sample of each person in clear view (at least 30% confidence, not
   overlapping anyone) is added to their memory (up to 12 samples per person, keeping a spread of
   angles), so they are recognized from different angles. See
   [Other angles](#detection-and-tracking-quality).

`setup_zed.sh` downloads both OSNet models (from torchreid's model zoo on Google Drive). On a CPU the
node uses the small `osnet_x0_5` (about 60 ms for 3 people on a laptop); `reid_model:=osnet_ibn_x1_0_msmt17.pth`
forces the full-size one. Without either, re-identification falls back to clothing colors (Angel's color
histogram), which mixes up people in similar clothes. Options:

| Option | Effect |
| --- | --- |
| `reid_threshold:=0.6` | similarity needed to count as the same person (default 0.65 with OSNet). Lower if returning people get new IDs; raise if two people get mixed up. The log lines show the scores |
| `reid:=false` | turn re-identification off |
| `world_frame:=map` | position check (needs TF from the camera to that frame) |

It recognizes people by their whole appearance (mostly clothes and build), not faces, so someone
who changes clothes gets a new ID, and people dressed alike can be confused. The memory is kept
only while the program runs; nothing is saved to disk.

Tested on photos (stand-in for the camera, with the clothing-color fallback, since the OSNet weights
can't be downloaded in that test environment): people hidden for 10 s and a camera "leaving the
room" for 20 s kept their IDs, and different people got new IDs. Re-ID added about 14% CPU time.

**Detecting more people:** the ZED launch uses `yolo11s.pt` instead of the sim's `yolov8n.pt`.
On a test crowd scene with near and far people (VGA, image size 640) it found 59% of them at 25%+
confidence instead of 20%, at about twice the CPU time. Options:

| Option | Effect |
| --- | --- |
| `model:=yolov8n.pt` | fastest, finds the fewest far-away people |
| `imgsz:=960` | about 2x slower, finds many more small / far people (80% with yolo11s in the same test) |
| `resolution:=HD720` | 4x the pixels per frame (try with `imgsz:=1280`); depth takes ~4x the CPU; needs USB 3 |

To choose on real footage and on your own computer, record a bag and compare:

```bash
zed-demo record:=true bag_name:=class1
~/yolo_ros2_env/bin/python compare_models.py class1    # after: source /opt/ros/humble/setup.bash
```

It prints people found per frame, average confidence and time per frame for each model and size.

**Expect** a few frames per second: the CPU computes both the stereo depth and YOLO. Depth has holes
on plain walls and ceilings.

`zed-demo` also serves the web dashboard at http://localhost:8080 (`web_port:=0` turns it off).

Node parameters (the Jetson launch uses the ZED values too):

| Parameter | Default | ZED launch |
| --- | --- | --- |
| `camera_topic` | Gazebo camera topic | `/zed/zed_node/rgb/color/rect/image` |
| `depth_topic` | empty (no distances) | `/zed/zed_node/depth/depth_registered` |
| `camera_qos` | `sensor_data` | `reliable` (best effort drops the ZED's ~1 MB images) |
| `process_every` | `1` | `1` |
| `model` / `imgsz` | `yolov8n.pt` / `320` | `yolo11s.pt` / `640` |
| `classes` | `["person"]` | `[person]` |
| `show_window` | `true` | `true` (`false` on the drone) |
| `tracker` | `botsort_jetson.yaml` (`botsort_sim.yaml` in the sim) | `botsort_jetson.yaml` |
| `conf` | `0.1` | `0.1` |
| `min_hits` | `3` | `3` |
| `device` | `auto` (GPU if PyTorch sees one) | `auto` |
| `engine` | `auto` (TensorRT engine if built) | `auto` |
| `reid` | `true` | `true` |
| `reid_model` | empty: `osnet_ibn_x1_0` on a GPU, `osnet_x0_5` on a CPU | empty |
| `reid_min_conf` | `0.3` (lowest confidence for a new appearance sample) | `0.3` |
| `world_frame` / `reid_max_speed` | empty (off) / `3.0` m/s | `world_frame:=` option |
| `tracker_reid` | `auto` (appearance in BoT-SORT on a GPU) | `auto` |
| `dedup` | `true` (remove duplicate boxes) | `true` |
| `web_port` | `0` (off) | `8080` |
| `log_csv` | `~/yolo_tracking_log.csv` (empty = off) | same |
| `uav` / `mavros_ns` | `true` / `/mavros` | `uav:=` option, default `false` |
| `uav_timeout` / `uav_publish_tf` | `1.0` s / `false` | same |

## UAV pose and state (MAVROS)

`uav_state.py` reads the UAV's pose (`/mavros/local_position/pose`) and state (`/mavros/state`:
connected, armed, flight mode) from PX4 through MAVROS. The node shows them in its status line, for
example `UAV armed OFFBOARD, at (1.0, 2.0, 5.0) m, heading 90°`, adds them to `/perception/status` and
to every CSV row (`uav_x`, `uav_y`, `uav_z`, `uav_yaw`). Missing or late MAVROS messages never stop
tracking: the node logs one warning when they go missing and one when they are back.

- In the simulation: `mavros:=true` starts MAVROS and has the node read it. It also publishes the pose
  to TF (`map` -> `base_link`), since nothing else does there.
- On the drone: `uav:=true`. Leave `uav_publish_tf` off when the ZED wrapper's positional tracking
  already publishes that TF (a frame can only have one parent).
- On a laptop (`zed-demo`): off by default (no drone).

Other teams that need the UAV's own pose subscribe to MAVROS directly.

## Measuring performance

`evaluate_tracking.py` turns the CSV log into a report. It needs only Python, so it also runs on a log
copied to another computer.

```bash
python3 evaluate_tracking.py                     # the last run in ~/yolo_tracking_log.csv
python3 evaluate_tracking.py --list              # the runs in the file (the node appends)
python3 evaluate_tracking.py --run 2 --people 3  # run 2, in which 3 different people were filmed
python3 evaluate_tracking.py --json              # machine-readable
```

```
Run 2 of 2: 100 frames, 9.9 s
  Frame rate         10.0 fps
  Latency            mean 41.6 ms, median 42.0, 95% under 49.0, max 49.0
  Detection          people in 70.0% of frames, 0.8 per frame, mean confidence 0.8
  IDs                2 different, 1.0 per real person (1.0 is ideal)
  Entries            3: 1 re-identified, 2 new
  Track continuity   1.5 entries per ID (1 = never lost), longest stretch 2.4 s on average, ...
  UAV pose           known in 50.0% of frames
```

**IDs per real person** is the main number for identity tracking: film a known number of people
(walking around them, from above, from behind), pass `--people`, and compare runs or settings. 1.0
means everyone kept one ID; 2.0 means each person was split into two IDs on average. `--min-fps`,
`--max-latency-p95` (ms) and `--max-ids-per-person` make it exit with code 1 when a limit is missed.

## Automated tests

**Simulation scenarios, checked automatically.** With the simulation running (Terminal 1), in
Terminal 2:

```bash
python3 scenario_test.py                  # entry/exit and occlusion, about 2.5 minutes
python3 scenario_test.py entry_exit --hold 30
```

It moves the person and the box like `scenario.py`, follows the node's CSV log and checks: the person
enters and gets an ID, leaves after the stale timeout, comes back with the **same ID** (re-identified by
appearance, possibly after a closer look), only one ID is used, and a short occlusion keeps the ID with
no "left" event. Each check prints PASS or FAIL.

Because the scenario knows when the person is really in view, it also measures **detection accuracy**
against that ground truth:

```
Detection accuracy (ground truth from the scenario):
  Person in view:  detected in 412 of 450 frames (91.6%)
  No one in view:  false detections in 3 of 300 frames (1.0%)
```

"Detected" means detected and tracked with an ID. The first second after each change is skipped
(`--settle`). `--min-detection-rate 80 --max-false-rate 5` turn these into checks. Then comes the
performance report; the exit code is 1 if any check failed.

**Recorded footage.** Replays a rosbag (ZED or simulation) through the node with the matching settings
and a temporary CSV, then checks the report against limits:

```bash
source /opt/ros/humble/setup.bash
python3 replay_test.py class1 --people 3 --max-ids-per-person 1.5 --min-fps 2
python3 replay_test.py class1 --people 3 --param reid_threshold:=0.6     # compare a setting
```

Recording the same scene once (`zed-demo record:=true bag_name:=class1`) and replaying it after every
change shows whether the change helped. Use `--rate 0.5` on a slow computer.

**Unit tests** (duplicate-box removal and ID decisions; no camera, ROS or model needed):

```bash
~/yolo_ros2_env/bin/python tests/test_perception.py
```

**Manual scenarios:** `python3 scenario.py entry_exit` / `occlusion` / `all` run the same Gazebo
scenarios without checking, to watch the node's log yourself.

**On recorded video, without ROS or a camera** (any computer; the same pipeline as the node):

```bash
~/yolo_ros2_env/bin/python run_video.py clip.mp4                       # window with the operator display
~/yolo_ros2_env/bin/python run_video.py clip.mp4 --save out.mp4 --no-window
~/yolo_ros2_env/bin/python run_video.py clip.mp4 --stride 3            # every 3rd frame: low frame rate test
~/yolo_ros2_env/bin/python run_video.py 0 --web 8080                   # webcam, with the web dashboard
```

It prints every enter / leave event and, at the end, the number of different IDs and duplicate boxes removed.

For the scenarios, `--hold` must be longer than the node's `stale_timeout` for exit events to appear. The person model must be downloaded from Gazebo Fuel to `~/.gz/fuel/fuel.gazebosim.org/openrobotics/models/scrubs/2/model.sdf`.

## Agile process

The team follows Scrum with at least two sprints. The backlog, sprint goals, user stories, estimates, and assignments live on the project board. Scrum meeting notes, sprint reviews, and retrospectives are recorded each sprint. All work is done on feature branches and merged into `main` through peer-reviewed pull requests.
