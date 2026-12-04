"""
Jetson Orin Nano + ZED camera: the perception node runs YOLO (TensorRT, FP16), BoT-SORT with
appearance features and re-identification on the GPU; the ZED SDK computes depth on the GPU.

Made for a Jetson that is already set up (ROS 2, ZED SDK, ZED ROS 2 wrapper) and used for other
work too: it uses the ZED if it is already running, and only starts the ZED wrapper itself if not.
Prepare once with `bash setup_jetson.sh` (no sudo, changes nothing outside this folder and the
Python environment), then start with:

    ./run_jetson.sh                                # = ros2 launch ./jetson.launch.py, with the right setup files
    ./run_jetson.sh start_camera:=false            # never start the ZED; wait for someone else's
    ./run_jetson.sh camera_fps:=30                 # when this launch starts the ZED: frames per second
    ./run_jetson.sh model:=yolo11n.pt              # faster, finds fewer far-away people
    ./run_jetson.sh record:=true bag_name:=flight1 # also record the camera and results to a rosbag
    ./run_jetson.sh show_window:=false             # headless: use the web dashboard
    ./run_jetson.sh uav:=true                      # on the drone: read the UAV pose and state from MAVROS
    ./run_jetson.sh world_frame:=map               # with the ZED's positional tracking: position-aware re-ID
    ./run_jetson.sh classes:="[person, car]"       # also track cars (re-ID is for people only)

The web dashboard is at http://<jetson-ip>:8080 (the address is printed at start).
Ctrl+C stops what this launch started (never a ZED that was already running).
"""

import os
import re
import subprocess
import tempfile

import yaml
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, Shutdown)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration

HOME = os.path.expanduser("~")
HERE = os.path.dirname(os.path.realpath(__file__))
VENV_PYTHON = os.path.join(os.environ.get("VGS_VENV", os.path.join(HOME, "yolo_ros2_env")), "bin", "python")
NODE = os.path.join(HERE, "yolo_camera_node.py")
ZED_PARAMS = os.path.join(HERE, "zed_params_vgs.yaml")

# What record:=true records: the ZED's color, depth and calibration (any camera name, any wrapper
# version), and our outputs.
RECORD_REGEX = (r".*/(rgb/color/rect/image|rgb/image_rect_color|depth/depth_registered|"
                r"rgb/color/rect/camera_info|rgb/camera_info|depth/camera_info)$|/perception/.*|/rosout")
ZED_COLOR = re.compile(r".*/(rgb/color/rect/image|rgb/image_rect_color)$")


def running_zed_topic():
    """The color image topic of a ZED wrapper that is already running, or None."""
    try:
        out = subprocess.run(["ros2", "topic", "list"], capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    return next((t for t in out.split() if ZED_COLOR.match(t)), None)


def launch_setup(context):
    arg = lambda name: LaunchConfiguration(name).perform(context)   # noqa: E731
    actions = []

    if not os.path.exists(VENV_PYTHON):
        return [LogInfo(msg=f"Python environment not found: {VENV_PYTHON}"),
                LogInfo(msg=f"Run the setup once (needs internet): bash {os.path.join(HERE, 'setup_jetson.sh')}"),
                Shutdown(reason="setup missing")]

    # ---- ZED camera (zed-ros2-wrapper) ----
    start = arg("start_camera").lower()
    if start == "auto":
        running = running_zed_topic()
        if running:
            actions.append(LogInfo(msg=f"Using the ZED that is already running ({running})."))
            start = "false"
        else:
            actions.append(LogInfo(msg="No ZED running: starting the ZED wrapper."))
            start = "true"
    if start == "true":
        try:
            from ament_index_python.packages import get_package_share_directory
            zed_share = get_package_share_directory("zed_wrapper")
        except Exception:
            return [LogInfo(msg="The ZED isn't running and zed_wrapper wasn't found, so it can't be started. "
                                "Start it the way it is normally started on this Jetson (or use "
                                "./run_jetson.sh, which sources the ZED workspace setup_jetson.sh found), "
                                "or add start_camera:=false to wait for it."),
                    Shutdown(reason="zed_wrapper missing")]
        with open(ZED_PARAMS) as f:
            params = yaml.safe_load(f)
        general = params["/**"]["ros__parameters"]["general"]
        fps = float(arg("camera_fps"))
        general["pub_frame_rate"] = min(fps, float(general["grab_frame_rate"]))
        override = os.path.join(tempfile.gettempdir(), "vgs_zed_params.yaml")
        with open(override, "w") as f:
            yaml.safe_dump(params, f)
        actions.append(IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(zed_share, "launch", "zed_camera.launch.py")),
            launch_arguments={"camera_model": arg("camera_model"),
                              "ros_params_override_path": override}.items(),
        ))

    # ---- Perception node ----
    show_window = arg("show_window")
    if show_window == "auto":
        show_window = "true" if os.environ.get("DISPLAY") else "false"
    params = {
        "camera_topic": arg("camera_topic"),
        "depth_topic": arg("depth_topic"),
        "camera_qos": "reliable",
        "process_every": "1",
        "model": arg("model"),
        "imgsz": arg("imgsz"),
        "device": arg("device"),
        "engine": arg("engine"),
        "conf": "0.1",
        "tracker": os.path.join(HERE, "botsort_jetson.yaml"),
        "tracker_reid": arg("tracker_reid"),
        "min_hits": arg("min_hits"),
        "stale_timeout": arg("stale_timeout"),
        "reid": arg("reid"),
        "reid_threshold": arg("reid_threshold"),
        "classes": arg("classes"),
        "world_frame": arg("world_frame"),
        "uav": arg("uav"),
        "show_window": show_window,
        "web_port": arg("web_port") if arg("web").lower() == "true" else "0",
        "log_csv": arg("log_csv"),
    }
    cmd = [VENV_PYTHON, NODE, "--ros-args"]
    for key, value in params.items():
        if value != "":   # an empty value is not a valid ROS parameter on the command line
            cmd += ["-p", f"{key}:={value}"]
    actions.append(ExecuteProcess(cmd=cmd, cwd=HERE, output="screen", emulate_tty=True,
                                  # Stop the whole launch if the node exits (e.g. Q in the window).
                                  on_exit=Shutdown(reason="perception node stopped")))

    actions.append(ExecuteProcess(cmd=["ros2", "bag", "record", "-e", RECORD_REGEX, "-o", arg("bag_name")],
                                  output="screen", condition=IfCondition(arg("record"))))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("camera_model", default_value=EnvironmentVariable("ZED_MODEL", default_value="zed2i"),
                              description="ZED model, only used when this launch starts the ZED: zed, zedm, zed2, "
                                          "zed2i, zedx, zedxm, ... (run_jetson.sh passes the one setup saved)"),
        DeclareLaunchArgument("start_camera", default_value="auto",
                              description="auto: use the ZED if it is already running, else start it | "
                                          "true | false (wait for someone else's)"),
        DeclareLaunchArgument("camera_fps", default_value="15",
                              description="Frames per second, when this launch starts the ZED (at most 30)"),
        DeclareLaunchArgument("camera_topic", default_value="auto",
                              description="Color image topic; auto finds the ZED's (any camera name, any wrapper version)"),
        DeclareLaunchArgument("depth_topic", default_value="auto",
                              description="Depth topic; auto = the one next to the color image"),
        DeclareLaunchArgument("model", default_value="yolo11s.pt",
                              description="YOLO weights in the repo folder; the TensorRT engine built "
                                          "by setup_jetson.sh is used automatically"),
        DeclareLaunchArgument("imgsz", default_value="640",
                              description="YOLO input size (the engine is built for one size)"),
        DeclareLaunchArgument("device", default_value="auto", description="auto | cuda:0 | cpu"),
        DeclareLaunchArgument("engine", default_value="auto",
                              description="TensorRT: auto (use if built) | true (build if missing) | false"),
        DeclareLaunchArgument("tracker_reid", default_value="auto",
                              description="BoT-SORT uses appearance features: auto (on the GPU) | true | false"),
        DeclareLaunchArgument("min_hits", default_value="3",
                              description="Frames in a row before a person gets an ID"),
        DeclareLaunchArgument("stale_timeout", default_value="3.0",
                              description="Seconds out of view before 'left' is reported"),
        DeclareLaunchArgument("reid", default_value="true",
                              description="Recognize returning people by appearance, with no time limit"),
        DeclareLaunchArgument("reid_threshold", default_value="-1",
                              description="Similarity needed for the same person; -1 = model default (0.65)"),
        DeclareLaunchArgument("show_window", default_value="auto",
                              description="OpenCV window: auto (if a screen is attached) | true | false"),
        DeclareLaunchArgument("web", default_value="true", description="Serve the web dashboard"),
        DeclareLaunchArgument("web_port", default_value="8080"),
        DeclareLaunchArgument("record", default_value="false",
                              description="Record camera, depth and results with rosbag2"),
        DeclareLaunchArgument("bag_name", default_value="vgs_flight"),
        DeclareLaunchArgument("log_csv", default_value=os.path.join(HERE, "yolo_tracking_log.csv"),
                              description="Write every detection and event to this CSV file "
                                          "(for evaluate_tracking.py); kept in the repo folder"),
        DeclareLaunchArgument("classes", default_value="[person]",
                              description="Classes to detect and track (YOLO's COCO names), "
                                          "e.g. \"[person, car]\"; re-identification is for people"),
        DeclareLaunchArgument("world_frame", default_value="",
                              description="Fixed TF frame (map, odom) for position-aware re-ID; needs the "
                                          "ZED's positional tracking (or MAVROS) to publish TF. Empty = off"),
        DeclareLaunchArgument("uav", default_value="false",
                              description="Read the UAV pose and state from MAVROS (on the drone)"),
        OpaqueFunction(function=launch_setup),
    ])
