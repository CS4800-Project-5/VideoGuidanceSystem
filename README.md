# Video Guidance System

**CS 4800 Software Engineering · Fall 2026 · Project Team 5**

A ROS 2 perception system that detects people in a UAV camera feed and assigns IDs so operators can follow them across frames. It uses YOLO for detection, BoT-SORT for tracking in the recommended demo configuration, and appearance-based re-identification to match a person who returns to view. UAV operators can watch the annotated feed, and other ROS nodes can subscribe to detections and tracks.

[Quick start](#quick-start) · [Gazebo](#px4--gazebo) · [Jetson + ZED](#jetson--zed) · [Tests and results](#tests-and-results) · [ROS interfaces](#ros-interfaces)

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

For the two-terminal ROS webcam workflow, use the separate [webcam-test branch](https://github.com/CS4800-Project-5/VideoGuidanceSystem/tree/webcam-test) and its [webcam publisher](https://github.com/CS4800-Project-5/VideoGuidanceSystem/blob/webcam-test/webcam_publisher.py). It publishes to `/webcam/image_raw`.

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
YOLO_NODE="$PWD/yolo_camera_node.py" ros2 launch ./sim.launch.py software_render:=true tracker:=botsort reid:=true
```

**Terminal 2 — run a scenario** after Gazebo and the tracking window open:

```bash
cd ~/VideoGuidanceSystem
python3 scenario.py entry_exit --hold 25
```

Then run `python3 scenario.py occlusion --occlude-time 2.5`. Check the tracker log for the person's entry and exit, and compare IDs before and after the occlusion. Press **Ctrl+C** in Terminal 1 to stop the simulation.

<details>
<summary>Optional simulation tools</summary>

- Add `viewer:=true` to see the raw camera feed. Install `ros-humble-image-tools` first.
- Add `record:=true bag_name:=sim_demo` to save a rosbag. Install `ros-humble-rosbag2` first.
- Add `mavros:=true` to start the MAVROS bridge. Install `ros-humble-mavros` and `ros-humble-mavros-extras`, then run `sudo /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh` once. The current perception node still needs integration to consume PX4 pose and state.

</details>

## Jetson + ZED

Use a Jetson Orin Nano with ROS 2, the ZED SDK, the ZED ROS 2 wrapper, and the board's NVIDIA runtime already installed. From the project checkout on the Jetson:

```bash
cd ~/VideoGuidanceSystem
bash setup_jetson.sh --check
bash setup_jetson.sh
./run_jetson.sh
```

Setup discovers the installed ROS and ZED workspaces and prepares the project's environment and model files. The launcher can reuse an existing ZED stream or start the wrapper. Open the dashboard address printed in the terminal from a device on the same network. To record a session, use `./run_jetson.sh record:=true bag_name:=zed_demo`.

For a **ZED over USB on an Ubuntu computer**, run `bash setup_zed.sh` from the repo with the camera connected. Open a new terminal and run `zed-demo`. This path uses an [external ROS webcam and stereo-depth publisher](https://github.com/ArnavSingh121/Proj_1/tree/main/zed_usb).

## Tests and results

```bash
cd ~/VideoGuidanceSystem
~/yolo_ros2_env/bin/python tests/test_perception.py
```

The automated unit tests cover duplicate boxes and ID decisions. Use the saved-video and Gazebo demos to check the larger workflow:

| Check | Expected result |
| --- | --- |
| Entry and exit | A person gets a box and ID, and the tracker reports when the track expires after leaving view. |
| Brief occlusion | The original ID remains after the obstacle moves away. |
| Return after exit | When appearance matching succeeds, the returning person recovers the original ID. |
| ROS output | Detection and track messages arrive while the perception node processes camera frames. |

Record the input and run settings alongside observed FPS, latency, and ID changes. For a detection-accuracy result, use a scenario or clip with known ground truth.

**Verification status.** The current release documentation records testing on x86 Linux with simulated ZED streams and recorded footage. Real Jetson validation, consuming PX4 pose/state in the perception node, and an automated end-to-end scenario report are still open. The current detector is configured for people.

## ROS interfaces

| Topic | Output |
| --- | --- |
| `/perception/detections` | Person boxes and confidence scores, including detections without a confirmed ID |
| `/perception/tracks` | Confirmed tracking IDs with position in the camera frame when depth and calibration are available |
| `/perception/track_events` | Entry and exit events |
| `/perception/image_annotated` | Annotated camera frames when subscribed |
| `/perception/status` | Processing FPS, latency, and live tracker status |

Source ROS and run `ros2 topic echo /perception/tracks` while a ROS demo is running. See the [ROS interface reference](docs/ros_interfaces.md) for message types and fields.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Webcam cannot open | In Ubuntu, install `v4l-utils` and run `v4l2-ctl --list-devices`. Reconnect it in VMware or use the camera's current index. |
| Gazebo closes or never shows a window | Keep `software_render:=true`. Try adding `QT_QPA_PLATFORM=xcb` before the launch command. |
| PX4 says instance 0 is already running | Stop the previous simulator from its terminal and check `pgrep -a -x px4` before retrying. |
| `ros_gz_image` is missing | Source Humble and check that the Gazebo Harmonic bridge is installed. |
| OSNet weights are missing | The pipeline can fall back to clothing-color matching, which is less reliable for similar-looking people. |
