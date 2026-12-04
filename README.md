# Video Guidance System

**CS 4800 Software Engineering · Fall 2026 · Project Team 5**

A ROS 2 perception system that detects people in a UAV camera feed and assigns IDs so operators can follow them across frames. It uses YOLO for detection, BoT-SORT for tracking (it compensates for the camera's own motion), and appearance-based re-identification to match a person who returns to view, including from a different angle. It reads the UAV's pose and state from PX4 through MAVROS and logs every detection to CSV for analysis. UAV operators can watch the annotated feed, and other ROS nodes can subscribe to detections and tracks.

[Quick start](#quick-start) · [Gazebo](#px4--gazebo) · [Jetson + ZED](#jetson--zed) · [Features and options](#features-and-options) · [Tests and results](#tests-and-results) · [ROS interfaces](#ros-interfaces)

| Run mode | What you can demonstrate |
| --- | --- |
| Webcam or recorded video | Detection, tracking IDs, and re-identification without ROS or Gazebo |
| PX4 + Gazebo | The simulated UAV camera, ROS image bridge, and repeatable tracking scenarios |
| Jetson Orin Nano + Stereolabs ZED | The hardware launch path, operator dashboard, and depth-based position when calibrated depth is available |

## Quick start

These commands assume Ubuntu 22.04 and a checkout at `~/VideoGuidanceSystem`. If you already have the repo, open that folder and use the branch you intend to test.

```bash
git clone --branch main https://github.com/CS4800-Project-5/VideoGuidanceSystem.git ~/VideoGuidanceSystem
cd ~/VideoGuidanceSystem
```

<details>
<summary>One-time Python setup</summary>

Reuse `~/yolo_ros2_env` if it already works. For ROS runs, install and source ROS 2 Humble before running the node.

```bash
sudo apt update
sudo apt install python3.10-venv
/usr/bin/python3.10 -m venv --system-site-packages ~/yolo_ros2_env
~/yolo_ros2_env/bin/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/yolo_ros2_env/bin/python -m pip install ultralytics opencv-python 'numpy<2'
```

Use the NumPy pin with Humble's `cv_bridge`. The first run may need internet access for model weights or tracker dependencies.

</details>

### Run a webcam or video

From the repo folder, choose a source:

```bash
# Webcam 0
~/yolo_ros2_env/bin/python run_video.py 0 --device cpu --model yolov8n.pt --imgsz 320

# Recorded clip
~/yolo_ros2_env/bin/python run_video.py /path/to/clip.mp4 --device cpu --model yolov8n.pt --imgsz 320
```

In VMware, connect the webcam through **VM → Removable Devices**. If Ubuntu cannot see it, use a locally saved clip. Watch for a box and ID when a person enters. Have the person leave the frame and return to check whether the original ID is recovered. Press **Q** in the preview to quit.

For the two-terminal ROS webcam workflow, [`webcam_publisher.py`](webcam_publisher.py) publishes the webcam to `/webcam/image_raw`, and the node subscribes to it:

```bash
# Terminal 1
source /opt/ros/humble/setup.bash
python3 webcam_publisher.py --camera-index 0

# Terminal 2
source /opt/ros/humble/setup.bash
~/yolo_ros2_env/bin/python yolo_camera_node.py --ros-args -p camera_topic:=/webcam/image_raw
```

## PX4 + Gazebo

Install [ROS 2 Humble Desktop](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html), [Gazebo Harmonic](https://gazebosim.org/docs/harmonic/install_ubuntu/), and [PX4 SITL](https://docs.px4.io/main/en/dev_setup/dev_env_linux_ubuntu.html). Keep the PX4 checkout at `~/PX4-Autopilot`. Install the ROS bridge for **Harmonic** after configuring the Gazebo package repository.

```bash
sudo apt update
sudo apt install ros-humble-ros-gzharmonic ros-humble-cv-bridge ros-humble-vision-msgs
source /opt/ros/humble/setup.bash
ros2 pkg prefix ros_gz_image
gz fuel download -u https://fuel.gazebosim.org/1.0/OpenRobotics/models/scrubs/2
```

**Terminal 1 — launch the simulation** (the command below uses CPU rendering for VMware):

```bash
cd ~/VideoGuidanceSystem
source /opt/ros/humble/setup.bash
YOLO_NODE="$PWD/yolo_camera_node.py" ros2 launch ./sim.launch.py software_render:=true
```

The simulation uses BoT-SORT with re-identification on (`reid:=false` turns it off).

**Terminal 2 — run the automated scenario test** after Gazebo and the tracking window open:

```bash
cd ~/VideoGuidanceSystem
python3 scenario_test.py
```

It moves a person in and out of view and behind a box, then checks the node's CSV log: the person enters, leaves after the stale timeout, comes back with the **same ID**, and keeps that ID through a short occlusion. It prints PASS or FAIL per check, the detection accuracy, and a performance report, and exits with code 1 if a check failed. To watch the scenarios without checks, run `python3 scenario.py entry_exit --hold 25` or `python3 scenario.py occlusion --occlude-time 2.5`. Press **Ctrl+C** in Terminal 1 to stop the simulation.

<details>
<summary>Optional simulation tools</summary>

- Add `viewer:=true` to see the raw camera feed. Install `ros-humble-image-tools` first.
- Add `record:=true bag_name:=sim_demo` to save a rosbag. Install `ros-humble-rosbag2` first.
- Add `mavros:=true` to start the MAVROS bridge; the node then reads the UAV's pose and state (see [Features and options](#features-and-options)). Install `ros-humble-mavros` and `ros-humble-mavros-extras`, then run `sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh` once.

</details>

## Jetson + ZED

Use a Jetson Orin Nano with ROS 2, the ZED SDK, the ZED ROS 2 wrapper, and the board's NVIDIA runtime already installed. From the project checkout on the Jetson:

```bash
cd ~/VideoGuidanceSystem
bash setup_jetson.sh --check
bash setup_jetson.sh
./run_jetson.sh
```

Setup discovers the installed ROS and ZED workspaces and prepares the project's environment and model files, including both re-identification models. The launcher can reuse an existing ZED stream or start the wrapper. Open the dashboard address printed in the terminal from a device on the same network. To record a session, use `./run_jetson.sh record:=true bag_name:=zed_demo`. On the drone, add `uav:=true` to read the UAV's pose and state from MAVROS. Every detection is logged to `yolo_tracking_log.csv` in the repo folder.

For a **ZED over USB on an Ubuntu computer**, run `bash setup_zed.sh` from the repo with the camera connected. Open a new terminal and run `zed-demo`. This path uses an [external ROS webcam and stereo-depth publisher](https://github.com/ArnavSingh121/Proj_1/tree/main/zed_usb).

## Features and options

Options go after the launch command (`ros2 launch ./sim.launch.py ...`, `./run_jetson.sh ...`, `zed-demo ...`).

| Feature | Option | What it does |
| --- | --- | --- |
| Target classes | `classes:="[person]"` (default) | Detects people by default. Other COCO classes can be added, e.g. `classes:="[person, car]"`; re-identification is for people only |
| UAV pose and state | `mavros:=true` (sim), `uav:=true` (drone) | Reads position, heading, armed state and flight mode from PX4 through MAVROS. Shown in the status log and `/perception/status`, saved in the CSV. If MAVROS stops sending, tracking continues and one warning is logged |
| Re-identification from other angles | on with `reid:=true` | Appearance samples are saved from 30% confidence, so less certain views from above or behind are remembered; each person keeps a spread of angles; a returning person is matched by their single most similar sample |
| Re-ID model | `reid_model:=...` (default: by device) | Full-size `osnet_ibn_x1_0` on a GPU, small `osnet_x0_5` on a CPU |
| Position check | `world_frame:=map` | With TF available (the ZED's positional tracking, or `mavros:=true` in the sim), a remembered person is only matched if they could have walked from where they were last seen |
| CSV log | `log_csv:=path` | Every detection and event with image time, 3D position and UAV pose. Default `~/yolo_tracking_log.csv` (in the repo folder on the Jetson); empty turns it off |

## Tests and results

```bash
cd ~/VideoGuidanceSystem
~/yolo_ros2_env/bin/python tests/test_perception.py     # unit tests: duplicate boxes, ID decisions
python3 scenario_test.py                                 # Gazebo scenarios, checked automatically (sim running)
python3 replay_test.py <bag_folder> --people 3           # recorded rosbag through the node, with limits
python3 evaluate_tracking.py --people 3                  # performance report from the CSV log
```

- **`scenario_test.py`** runs the Gazebo scenarios and checks the IDs and events. The scenario knows when the person is really in view, so it also measures **detection accuracy**: the share of in-view frames where the person was detected, and false detections when no one is in view. `--min-detection-rate 80 --max-false-rate 5` turn these into checks.
- **`replay_test.py`** plays a recorded rosbag (ZED or simulation) through the node and checks the report against limits such as `--max-ids-per-person 1.5 --min-fps 2`. Recording a scene once (`zed-demo record:=true bag_name:=class1`) and replaying it after each change shows whether the change helped.
- **`evaluate_tracking.py`** turns the CSV log into frame rate, latency, detection rate, **IDs per real person** (1.0 is ideal; `--people` is the number of different people filmed) and track continuity.

Use the saved-video and Gazebo demos to check the larger workflow:

| Check | Expected result |
| --- | --- |
| Entry and exit | A person gets a box and ID, and the tracker reports when the track expires after leaving view. |
| Brief occlusion | The original ID remains after the obstacle moves away. |
| Return after exit | When appearance matching succeeds, the returning person recovers the original ID. |
| ROS output | Detection and track messages arrive while the perception node processes camera frames. |

Record the input and run settings alongside observed FPS, latency, and ID changes; `evaluate_tracking.py` reports these from the CSV log.

**Verification status.** The Jetson pipeline was tested on x86 Linux with simulated ZED streams and recorded footage. The combined branch (MAVROS input, target classes, re-ID changes, CSV log, test scripts) was tested without ROS: unit tests, the full pipeline on recorded pedestrian video, and the node's output code with ROS simulated. Real Jetson validation and a first run of the MAVROS input and `scenario_test.py` under ROS 2 and Gazebo are still open.

## ROS interfaces

| Topic | Output |
| --- | --- |
| `/perception/detections` | Boxes, class names and confidence scores, including detections without a confirmed ID |
| `/perception/tracks` | Confirmed tracking IDs and classes with position in the camera frame when depth and calibration are available |
| `/perception/track_events` | Entry and exit events, with the class and how the ID was decided (new, re-identified, ...) |
| `/perception/image_annotated` | Annotated camera frames when subscribed |
| `/perception/status` | Processing FPS, latency, live tracker status, and the UAV state when MAVROS is read |

Source ROS and run `ros2 topic echo /perception/tracks` while a ROS demo is running. See the [ROS interface reference](docs/ros_interfaces.md) for message types, fields and the CSV log columns.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Webcam cannot open | In Ubuntu, install `v4l-utils` and run `v4l2-ctl --list-devices`. Reconnect it in VMware or use the camera's current index. |
| Gazebo closes or never shows a window | Keep `software_render:=true`. Try adding `QT_QPA_PLATFORM=xcb` before the launch command. |
| PX4 says instance 0 is already running | Stop the previous simulator from its terminal and check `pgrep -a -x px4` before retrying. |
| `ros_gz_image` is missing | Source Humble and check that the Gazebo Harmonic bridge is installed. |
| OSNet weights are missing | Run `bash setup_zed.sh` or `bash setup_jetson.sh` again with internet; they download both models. Without them, the pipeline falls back to clothing-color matching, which is less reliable for similar-looking people. |
| `UAV pose from MAVROS: never received` | MAVROS isn't running or isn't connected to PX4. Tracking still works. In the sim, launch with `mavros:=true`; on a laptop without a drone, leave `uav` off. |
| `scenario_test.py` says the node isn't logging | The node writes its CSV to `~/yolo_tracking_log.csv` by default; pass the same file with `--csv` if `log_csv` was changed. |
